//! Provider-isolated Google Gemini API (AI Studio) model discovery.
//!
//! Discover chat models from Google's paginated native `/v1beta/models` catalog.
//! Built-in Google AI Studio endpoints default to native
//! [`ApiBackend::GoogleAiStudio`] (`x-goog-api-key`) unless the user explicitly
//! selects `/openai` or a third-party OpenAI-compatible proxy override.

use crate::agent::config::{EnvKeys, ModelEntry, ModelInfo};
use anyhow::{Context, anyhow};
use indexmap::IndexMap;
use serde::Deserialize;
use std::collections::HashSet;
use std::num::NonZeroU64;
use std::time::Duration;
use url::Url;
use xai_grok_sampler::AuthScheme;
use xai_grok_sampling_types::{
    ApiBackend, ModelProvider, ModelServiceTier, ModelWireCapabilities, ReasoningEffort,
    ReasoningEffortOption, SERVICE_TIER_FAST_REQUEST_VALUE, ToolMode, ToolSearchCapability,
};

/// Official Google AI Studio native REST base URL (default).
pub const GEMINI_NATIVE_API_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";
/// Official Gemini OpenAI-compatible base URL (used when explicitly configured).
pub const GEMINI_API_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta/openai";
pub const GEMINI_API_BASE_URL_ENV: &str = "OPENGROK_GEMINI_API_BASE_URL";
/// Official Gemini API / AI Studio environment variable.
pub const GEMINI_API_KEY_ENV: &str = "GEMINI_API_KEY";
/// Common Google-client alias accepted as a process-level BYOK choice.
pub const GOOGLE_API_KEY_ENV: &str = "GOOGLE_API_KEY";
const GEMINI_NATIVE_MODELS_URL: &str = "https://generativelanguage.googleapis.com/v1beta/models";
const GEMINI_MODELS_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const DEFAULT_CONTEXT_WINDOW: u64 = 1_048_576;
const DEFAULT_MAX_OUTPUT_TOKENS: u32 = 65_536;

#[derive(Clone, Copy, Debug)]
pub struct CuratedGeminiModel {
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
}

/// Offline defaults covering the active Gemini 4, Gemini 3, and Gemini 2.5
/// chat/coding lineup with known reasoning and service-tier controls.
pub const CURATED_GEMINI_MODELS: [CuratedGeminiModel; 9] = [
    CuratedGeminiModel {
        id: "gemini-4-hydrogen",
        name: "Gemini 4 Hydrogen",
        description: "Gemini 4 Hydrogen on Google AI Studio (everyday coding & agentic; low/medium/high/xhigh thinking)",
    },
    CuratedGeminiModel {
        id: "gemini-4-neon",
        name: "Gemini 4 Neon",
        description: "Gemini 4 Neon on Google AI Studio (fast frontier coding; low/medium/high/xhigh thinking)",
    },
    CuratedGeminiModel {
        id: "gemini-4-carbon",
        name: "Gemini 4 Carbon",
        description: "Gemini 4 Carbon on Google AI Studio (flagship reasoning; low/medium/high thinking)",
    },
    CuratedGeminiModel {
        id: "gemini-4-argon",
        name: "Gemini 4 Argon",
        description: "Gemini 4 Argon on Google AI Studio (efficient frontier; low/medium/high thinking)",
    },
    CuratedGeminiModel {
        id: "gemini-3.8-flash",
        name: "Gemini 3.8 Flash",
        description: "Gemini 3.8 Flash on Google AI Studio (low/medium/high thinking)",
    },
    CuratedGeminiModel {
        id: "gemini-3.6-flash",
        name: "Gemini 3.6 Flash",
        description: "Gemini 3.6 Flash on Google AI Studio (minimal/low/medium/high thinking)",
    },
    CuratedGeminiModel {
        id: "gemini-3.5-flash-lite",
        name: "Gemini 3.5 Flash-Lite",
        description: "Gemini 3.5 Flash-Lite on Google AI Studio (minimal thinking default)",
    },
    CuratedGeminiModel {
        id: "gemini-3.1-pro-preview",
        name: "Gemini 3.1 Pro Preview",
        description: "Gemini 3.1 Pro Preview on Google AI Studio (low/medium/high thinking)",
    },
    CuratedGeminiModel {
        id: "gemini-2.5-flash-lite",
        name: "Gemini 2.5 Flash-Lite",
        description: "Gemini 2.5 Flash-Lite on Google AI Studio (legacy thinking-budget control)",
    },
];

pub fn is_trusted_api_base_url(base_url: &str) -> bool {
    let Ok(url) = Url::parse(base_url) else {
        return false;
    };
    url.scheme() == "https" && url.host_str() == Some("generativelanguage.googleapis.com")
}

/// Whether `base_url` should use Google's native AI Studio REST protocol
/// (`ApiBackend::GoogleAiStudio` + `AuthScheme::XGoogApiKey`) rather than the
/// OpenAI-compatible `/openai` or third-party proxy Chat Completions path.
pub fn uses_native_google_ai_studio(base_url: &str) -> bool {
    let trimmed = base_url.trim().trim_end_matches('/');
    is_trusted_api_base_url(trimmed) && !trimmed.ends_with("/openai")
}

pub fn api_base_url() -> String {
    std::env::var(GEMINI_API_BASE_URL_ENV)
        .ok()
        .map(|value| value.trim().trim_end_matches('/').to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| GEMINI_NATIVE_API_BASE_URL.to_owned())
}

fn environment_api_key() -> Option<String> {
    for name in [GEMINI_API_KEY_ENV, GOOGLE_API_KEY_ENV] {
        if let Some(value) = std::env::var(name)
            .ok()
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
        {
            return Some(value);
        }
    }
    None
}

pub fn environment_api_key_is_configured() -> bool {
    environment_api_key().is_some()
}

pub fn env_keys() -> EnvKeys {
    EnvKeys::new([GEMINI_API_KEY_ENV, GOOGLE_API_KEY_ENV])
}

fn stored_api_key() -> Option<String> {
    crate::auth::read_provider_api_key(&crate::util::grok_home::grok_home(), ModelProvider::Gemini)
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

pub fn catalog_key(model_id: &str) -> String {
    format!("gemini:{model_id}")
}

fn normalized_slug(model_id: &str) -> String {
    let trimmed = model_id.trim();
    trimmed
        .strip_prefix("models/")
        .unwrap_or(trimmed)
        .to_ascii_lowercase()
}

fn is_gemini_4(slug: &str) -> bool {
    slug.starts_with("gemini-4")
}

fn is_gemini_3(slug: &str) -> bool {
    slug.starts_with("gemini-3")
}

fn is_gemini_3_or_4(slug: &str) -> bool {
    is_gemini_4(slug) || is_gemini_3(slug)
}

fn is_gemini_2_5(slug: &str) -> bool {
    slug.starts_with("gemini-2.5")
}

fn is_gemini_2_5_flash(slug: &str) -> bool {
    slug.starts_with("gemini-2.5-flash")
}

fn is_known_thinking_family(slug: &str) -> bool {
    is_gemini_4(slug) || is_gemini_3(slug) || is_gemini_2_5(slug)
}

pub fn supports_minimal_reasoning(model_id: &str) -> bool {
    let slug = normalized_slug(model_id);
    is_gemini_3(&slug)
        && !slug.starts_with("gemini-3.8-flash")
        && !slug.starts_with("gemini-3.7-flash")
        && !slug.starts_with("gemini-3.1-pro")
        && !slug.starts_with("gemini-3-pro")
}

pub fn supports_xhigh_reasoning(model_id: &str) -> bool {
    let slug = normalized_slug(model_id);
    slug.starts_with("gemini-4-neon") || slug.starts_with("gemini-4-hydrogen")
}

pub fn supports_disable_reasoning(model_id: &str) -> bool {
    let slug = normalized_slug(model_id);
    is_gemini_2_5_flash(&slug)
}

pub fn default_reasoning_effort(model_id: &str) -> ReasoningEffort {
    let slug = normalized_slug(model_id);
    if slug.starts_with("gemini-3.5-flash-lite") {
        ReasoningEffort::Minimal
    } else if slug.starts_with("gemini-4-neon")
        || slug.starts_with("gemini-4-hydrogen")
        || slug.starts_with("gemini-3.1-pro")
        || slug.starts_with("gemini-3-pro")
        || slug.starts_with("gemini-3-flash-preview")
    {
        ReasoningEffort::High
    } else {
        ReasoningEffort::Medium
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
            ReasoningEffort::None => "None",
            ReasoningEffort::Minimal => "Minimal",
            ReasoningEffort::Low => "Low",
            ReasoningEffort::Medium => "Medium",
            ReasoningEffort::High => "High",
            ReasoningEffort::Xhigh => "Xhigh",
            _ => unreachable!("Gemini menus expose only none/minimal/low/medium/high/xhigh"),
        }
        .to_owned(),
        description: Some(description.to_owned()),
        default,
    }
}

fn gemini_reasoning_efforts(model_id: &str) -> Vec<ReasoningEffortOption> {
    let default = default_reasoning_effort(model_id);
    let mut options = Vec::new();
    if supports_disable_reasoning(model_id) {
        options.push(effort_option(
            ReasoningEffort::None,
            "Disable extended thinking (thinkingBudget: 0)",
            default == ReasoningEffort::None,
        ));
    }
    if supports_minimal_reasoning(model_id) {
        options.push(effort_option(
            ReasoningEffort::Minimal,
            "Use as few thinking tokens as possible; Gemini 3 cannot fully disable thinking",
            default == ReasoningEffort::Minimal,
        ));
    }
    options.extend([
        effort_option(
            ReasoningEffort::Low,
            "Minimize latency and cost",
            default == ReasoningEffort::Low,
        ),
        effort_option(
            ReasoningEffort::Medium,
            "Balanced thinking for most tasks",
            default == ReasoningEffort::Medium,
        ),
        effort_option(
            ReasoningEffort::High,
            "Deep thinking for complex tasks",
            default == ReasoningEffort::High,
        ),
    ]);
    if supports_xhigh_reasoning(model_id) {
        options.push(effort_option(
            ReasoningEffort::Xhigh,
            "Maximum thinking depth for hard coding and agentic tasks",
            default == ReasoningEffort::Xhigh,
        ));
    }
    options
}

fn supports_service_tiers(slug: &str) -> bool {
    is_gemini_4(slug)
        || slug.starts_with("gemini-3.8-flash")
        || slug.starts_with("gemini-3.7-flash")
}

fn gemini_service_tiers(slug: &str) -> Vec<ModelServiceTier> {
    if !supports_service_tiers(slug) {
        return Vec::new();
    }
    vec![
        ModelServiceTier {
            id: SERVICE_TIER_FAST_REQUEST_VALUE.to_owned(),
            name: "Fast".to_owned(),
            description: Some("Google AI Studio priority inference tier".to_owned()),
        },
        ModelServiceTier {
            id: "flex".to_owned(),
            name: "Flex".to_owned(),
            description: Some("Google AI Studio flex tier (50% lower cost)".to_owned()),
        },
    ]
}

fn resolve_input_modalities(wire: Option<&GeminiWireModel>, native_backend: bool) -> Vec<String> {
    if let Some(raw) = wire.and_then(|m| m.input_modalities.as_deref()) {
        let mut out = Vec::new();
        for item in raw {
            let normalized = item.trim().to_ascii_lowercase();
            if !normalized.is_empty() && !out.contains(&normalized) {
                out.push(normalized);
            }
        }
        if !out.is_empty() {
            return out;
        }
    }
    if native_backend {
        vec![
            "text".to_owned(),
            "image".to_owned(),
            "pdf".to_owned(),
            "audio".to_owned(),
            "video".to_owned(),
        ]
    } else {
        vec!["text".to_owned(), "image".to_owned()]
    }
}

fn supports_thinking(slug: &str, is_curated: bool, wire: Option<&GeminiWireModel>) -> bool {
    if let Some(thinking) = wire.and_then(|m| m.thinking) {
        return thinking;
    }
    is_curated || is_known_thinking_family(slug)
}

fn assigned_context_window(wire_context: Option<u64>) -> NonZeroU64 {
    NonZeroU64::new(
        wire_context
            .filter(|&value| value > 0)
            .unwrap_or(DEFAULT_CONTEXT_WINDOW),
    )
    .unwrap_or_else(|| NonZeroU64::new(DEFAULT_CONTEXT_WINDOW).expect("non-zero Gemini fallback"))
}

fn assigned_max_output(wire_max_output: Option<u32>) -> u32 {
    wire_max_output
        .filter(|&value| value > 0)
        .unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS)
}

fn log_catalog_refreshed(entries: &IndexMap<String, ModelEntry>, live: bool) {
    let models: Vec<serde_json::Value> = entries
        .values()
        .map(|entry| {
            serde_json::json!({
                "id": entry.info.model,
                "api_backend": entry.info.api_backend,
                "context_window": entry.info.context_window.get(),
                "max_completion_tokens": entry.info.max_completion_tokens,
                "supports_reasoning_effort": entry.info.supports_reasoning_effort,
            })
        })
        .collect();
    crate::unified_log::info(
        "Gemini model catalog refreshed",
        None,
        Some(serde_json::json!({
            "count": entries.len(),
            "source": if live { "live" } else { "fallback" },
            "models": models,
        })),
    );
}

fn model_entry(id: &str, base_url: &str, wire: Option<&GeminiWireModel>) -> ModelEntry {
    let key = catalog_key(id);
    let slug = normalized_slug(id);
    let mut info = ModelInfo::fallback(&key);
    let curated = CURATED_GEMINI_MODELS.iter().find(|model| model.id == id);
    let native_backend = uses_native_google_ai_studio(base_url);

    info.id = Some(key);
    info.model = id.to_owned();
    info.base_url = base_url.trim().trim_end_matches('/').to_owned();
    info.name = Some(
        wire.and_then(|m| m.display_name.as_deref())
            .filter(|name| !name.trim().is_empty())
            .or_else(|| curated.map(|m| m.name))
            .unwrap_or(id)
            .to_owned(),
    );
    info.description = wire
        .and_then(|m| m.description.clone())
        .filter(|desc| !desc.trim().is_empty())
        .or_else(|| curated.map(|m| m.description.to_owned()));
    info.api_backend = if native_backend {
        ApiBackend::GoogleAiStudio
    } else {
        ApiBackend::ChatCompletions
    };
    info.auth_scheme = if native_backend {
        AuthScheme::XGoogApiKey
    } else {
        AuthScheme::Bearer
    };
    info.provider = ModelProvider::Gemini;
    info.tool_mode = Some(ToolMode::Direct);

    let context = wire.and_then(GeminiWireModel::context_window);
    let max_output = wire.and_then(GeminiWireModel::max_output);
    let known_family = curated.is_some() || is_known_thinking_family(&slug);
    if known_family {
        info.context_window = assigned_context_window(context);
        info.max_completion_tokens = Some(assigned_max_output(max_output));
    } else {
        if let Some(limit) = context.and_then(NonZeroU64::new) {
            info.context_window = limit;
        }
        info.max_completion_tokens = max_output;
    }

    if supports_thinking(&slug, curated.is_some(), wire) {
        info.reasoning_efforts = gemini_reasoning_efforts(id);
        info.reasoning_effort = Some(default_reasoning_effort(id));
        info.supports_reasoning_effort = true;
    } else {
        info.reasoning_efforts.clear();
        info.reasoning_effort = None;
        info.supports_reasoning_effort = false;
    }

    let input_modalities = resolve_input_modalities(wire, native_backend);
    let accepts_images = input_modalities
        .iter()
        .any(|modality| modality.eq_ignore_ascii_case("image"));
    info.input_modalities = input_modalities.clone();
    info.accepts_images = Some(accepts_images);
    info.supports_temperature = Some(true);

    let canonical_model_id = wire
        .and_then(|m| m.base_model_id.as_deref())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned);
    info.wire_capabilities = ModelWireCapabilities {
        supports_stream_options: (!native_backend).then_some(true),
        supports_temperature: Some(true),
        supports_structured_outputs: native_backend.then(|| is_gemini_3_or_4(&slug)),
        supports_prompt_cache_key: Some(false),
        tool_search: Some(ToolSearchCapability::ClientSideOnly),
        canonical_model_id,
        input_modalities,
        ..Default::default()
    };

    info.service_tiers = gemini_service_tiers(&slug);
    // Native Google Search grounding can be combined with client
    // `functionDeclarations` (via `VALIDATED` mode) on Gemini 3 & 4 over
    // Google AI Studio; Gemini 2.5 and `/v1beta/openai` do not support it.
    info.supports_backend_search = native_backend && is_gemini_3_or_4(&slug);
    info.supports_standalone_web_search = Some(false);
    info.supported_in_api = true;

    ModelEntry {
        info,
        api_key: None,
        env_key: Some(env_keys()),
        auth_provider: None,
        api_base_url: None,
    }
}

#[derive(Clone, Debug)]
pub(crate) struct GeminiModelsCatalog {
    entries: IndexMap<String, ModelEntry>,
    credential_fingerprint: String,
    live: bool,
}

impl GeminiModelsCatalog {
    fn curated(base_url: &str, api_key: &str) -> Self {
        Self {
            entries: CURATED_GEMINI_MODELS
                .iter()
                .map(|m| (catalog_key(m.id), model_entry(m.id, base_url, None)))
                .collect(),
            credential_fingerprint: credential_fingerprint(api_key),
            live: false,
        }
    }

    pub(crate) fn entries(&self) -> IndexMap<String, ModelEntry> {
        self.entries.clone()
    }

    pub(crate) fn is_live(&self) -> bool {
        self.live
    }
}

#[derive(Clone, Debug)]
pub(crate) struct GeminiModelsClient {
    base_url: String,
}

impl GeminiModelsClient {
    pub(crate) fn new() -> Self {
        Self {
            base_url: api_base_url(),
        }
    }

    #[cfg(test)]
    fn with_base_url(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
        }
    }

    pub(crate) async fn query(&self) -> anyhow::Result<Option<GeminiModelsCatalog>> {
        let Some(api_key) = api_key_for_base_url(&self.base_url) else {
            return Ok(None);
        };
        Ok(Some(self.query_with_fallback(&api_key).await))
    }

    async fn query_with_fallback(&self, api_key: &str) -> GeminiModelsCatalog {
        match self.query_with_key(api_key).await {
            Ok(catalog) => catalog,
            Err(error) => {
                tracing::warn!(
                    %error,
                    "Gemini models request failed; using curated catalog"
                );
                crate::unified_log::warn(
                    "Gemini models request failed; using curated catalog",
                    None,
                    Some(serde_json::json!({
                        "reason": "request_failed",
                        "error": error.to_string(),
                    })),
                );
                let catalog = GeminiModelsCatalog::curated(&self.base_url, api_key);
                log_catalog_refreshed(&catalog.entries, false);
                catalog
            }
        }
    }

    pub(crate) fn has_usable_api_key(&self) -> bool {
        api_key_for_base_url(&self.base_url).is_some()
    }

    pub(crate) fn catalog_matches_current_credential(&self, catalog: &GeminiModelsCatalog) -> bool {
        api_key_for_base_url(&self.base_url)
            .map(|key| credential_fingerprint(&key))
            .is_some_and(|current| current == catalog.credential_fingerprint)
    }

    async fn query_with_key(&self, api_key: &str) -> anyhow::Result<GeminiModelsCatalog> {
        let base = self.base_url.trim().trim_end_matches('/');
        let native_discovery = is_trusted_api_base_url(base);
        let url = if base == GEMINI_NATIVE_API_BASE_URL || base == GEMINI_API_BASE_URL {
            GEMINI_NATIVE_MODELS_URL.to_owned()
        } else if native_discovery {
            let native_base = base
                .strip_suffix("/openai")
                .unwrap_or(base)
                .trim_end_matches('/');
            format!("{native_base}/models")
        } else {
            format!("{base}/models")
        };
        tokio::time::timeout(
            GEMINI_MODELS_REQUEST_TIMEOUT,
            self.query_pages(&url, native_discovery, api_key),
        )
        .await
        .context("Gemini model discovery timed out")?
    }

    async fn query_pages(
        &self,
        url: &str,
        native: bool,
        api_key: &str,
    ) -> anyhow::Result<GeminiModelsCatalog> {
        // A redirect must never forward x-goog-api-key to another host.
        let http = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()?;
        let mut entries = IndexMap::new();
        let mut next_page = None;
        let mut seen_tokens = HashSet::new();
        loop {
            let request = http.get(url);
            let mut request = if native {
                request
                    .header("x-goog-api-key", api_key)
                    .query(&[("pageSize", "1000")])
            } else {
                request.bearer_auth(api_key)
            };
            if let Some(token) = next_page.take() {
                request = request.query(&[("pageToken", token)]);
            }
            let response = request
                .send()
                .await
                .with_context(|| format!("Gemini models request to {url} failed"))?;
            let status = response.status();
            if !status.is_success() {
                let body = response.text().await.unwrap_or_default();
                return Err(anyhow!(
                    "Gemini models request returned {status}: {}",
                    safe_error_excerpt(&body, api_key)
                ));
            }
            let page: GeminiModelsResponse = response
                .json()
                .await
                .context("Gemini models response was invalid")?;
            for model in page.models {
                if let Some(id) = model.chat_model_id(native) {
                    entries.insert(
                        catalog_key(id),
                        model_entry(id, &self.base_url, Some(&model)),
                    );
                }
            }
            let Some(token) = page.next_page_token.filter(|token| !token.is_empty()) else {
                break;
            };
            anyhow::ensure!(
                seen_tokens.insert(token.clone()),
                "Gemini model discovery returned a repeated page token"
            );
            next_page = Some(token);
        }
        log_catalog_refreshed(&entries, true);
        Ok(GeminiModelsCatalog {
            entries,
            credential_fingerprint: credential_fingerprint(api_key),
            live: true,
        })
    }
}

fn safe_error_excerpt(body: &str, api_key: &str) -> String {
    let sanitized = body
        .replace(api_key, "[REDACTED]")
        .replace(['\r', '\n'], " ");
    sanitized.chars().take(512).collect()
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiModelsResponse {
    #[serde(alias = "data")]
    models: Vec<GeminiWireModel>,
    #[serde(alias = "next_page_token")]
    next_page_token: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiWireModel {
    // Google returns `name: "models/<id>"`; compatible endpoints return `id`.
    id: Option<String>,
    name: Option<String>,
    #[serde(alias = "base_model_id")]
    base_model_id: Option<String>,
    display_name: Option<String>,
    description: Option<String>,
    thinking: Option<bool>,
    supported_generation_methods: Option<Vec<String>>,
    #[serde(alias = "supportedInputModalities", alias = "input_modalities")]
    input_modalities: Option<Vec<String>>,
    #[serde(alias = "supportedOutputModalities", alias = "output_modalities")]
    output_modalities: Option<Vec<String>>,
    #[serde(rename = "context_window")]
    context: Option<u64>,
    #[serde(rename = "context_length")]
    context_length: Option<u64>,
    #[serde(alias = "input_token_limit")]
    input_token_limit: Option<u64>,
    #[serde(rename = "max_output_tokens")]
    max_output_tokens: Option<u32>,
    #[serde(alias = "output_token_limit")]
    output_token_limit: Option<u32>,
}

impl GeminiWireModel {
    fn chat_model_id(&self, native: bool) -> Option<&str> {
        let name = self.id.as_deref().or(self.name.as_deref())?.trim();
        let id = name.strip_prefix("models/").unwrap_or(name);
        let lower = id.to_ascii_lowercase();
        // OpenAI-compatible lists can contain just IDs. Google's native list
        // identifies generation methods, even on specialized models (e.g. TTS).
        let can_generate = self
            .supported_generation_methods
            .as_ref()
            .map_or(!native, |methods| {
                methods.iter().any(|m| m == "generateContent")
            });
        let produces_text = self
            .output_modalities
            .as_ref()
            .is_none_or(|modes| modes.iter().any(|m| m.eq_ignore_ascii_case("text")));
        if !lower.starts_with("gemini-")
            || !can_generate
            || !produces_text
            || !id
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'.' | b'_'))
            || lower.split(['-', '_']).any(|part| {
                matches!(
                    part,
                    "tts"
                        | "audio"
                        | "live"
                        | "image"
                        | "embedding"
                        | "robotics"
                        | "computer"
                        | "transcribe"
                        | "decision"
                        | "imagen"
                        | "veo"
                )
            })
            || lower.starts_with("gemini-decision-")
            || lower.starts_with("gemini-nano-banana-")
            || lower.starts_with("gemini-omni-")
            || lower.contains("deep-research")
        {
            return None;
        }
        Some(id)
    }

    fn context_window(&self) -> Option<u64> {
        [self.input_token_limit, self.context, self.context_length]
            .into_iter()
            .flatten()
            .find(|&n| n > 0)
    }

    fn max_output(&self) -> Option<u32> {
        [self.output_token_limit, self.max_output_tokens]
            .into_iter()
            .flatten()
            .find(|&n| n > 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Json, Router, http::HeaderMap, routing::get};

    #[test]
    fn trusted_hosts_and_backend_selection_are_provider_scoped() {
        assert!(is_trusted_api_base_url(GEMINI_NATIVE_API_BASE_URL));
        assert!(is_trusted_api_base_url(GEMINI_API_BASE_URL));
        assert!(is_trusted_api_base_url(
            "https://generativelanguage.googleapis.com/v1beta/openai/models"
        ));
        assert!(!is_trusted_api_base_url(
            "http://generativelanguage.googleapis.com/v1beta"
        ));
        assert!(!is_trusted_api_base_url(
            "https://generativelanguage.googleapis.com.example/v1"
        ));
        assert!(!is_trusted_api_base_url("https://api.x.ai/v1"));
        assert!(!is_trusted_api_base_url("https://proxy.example/v1"));

        // Default Google AI Studio root uses native GoogleAiStudio; explicit
        // `/openai` or third-party proxies keep OpenAI-compat ChatCompletions.
        assert!(uses_native_google_ai_studio(GEMINI_NATIVE_API_BASE_URL));
        assert!(uses_native_google_ai_studio(
            "https://generativelanguage.googleapis.com/v1beta/"
        ));
        assert!(!uses_native_google_ai_studio(GEMINI_API_BASE_URL));
        assert!(!uses_native_google_ai_studio(
            "https://generativelanguage.googleapis.com/v1beta/openai/"
        ));
        assert!(!uses_native_google_ai_studio("https://proxy.example/v1"));
    }

    #[test]
    fn stored_keys_never_leave_owned_hosts() {
        let stored = Some("gemini-stored-secret".to_owned());
        assert_eq!(
            select_api_key(GEMINI_NATIVE_API_BASE_URL, None, stored.clone()).as_deref(),
            Some("gemini-stored-secret")
        );
        assert_eq!(
            select_api_key(GEMINI_API_BASE_URL, None, stored.clone()).as_deref(),
            Some("gemini-stored-secret")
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
    fn curated_entries_cover_gemini_4_and_3_8_on_native_google_ai_studio() {
        let catalog = GeminiModelsCatalog::curated(GEMINI_NATIVE_API_BASE_URL, "catalog-key");
        assert!(!catalog.is_live());
        let entries = catalog.entries();
        assert_eq!(entries.len(), CURATED_GEMINI_MODELS.len());
        assert!(
            !entries.contains_key("gemini:gemini-3.7-flash"),
            "deprecated gemini-3.7-flash must be replaced by gemini-3.8-flash"
        );

        for curated in &CURATED_GEMINI_MODELS {
            let entry = entries
                .get(&catalog_key(curated.id))
                .expect("curated Gemini entry");
            assert_eq!(entry.info.provider, ModelProvider::Gemini);
            assert_eq!(entry.info.api_backend, ApiBackend::GoogleAiStudio);
            assert_eq!(entry.info.auth_scheme, AuthScheme::XGoogApiKey);
            assert_eq!(entry.info.tool_mode, Some(ToolMode::Direct));
            assert_eq!(entry.info.model, curated.id);
            assert_eq!(entry.info.name.as_deref(), Some(curated.name));
            assert_eq!(entry.info.context_window.get(), DEFAULT_CONTEXT_WINDOW);
            assert_eq!(
                entry.info.max_completion_tokens,
                Some(DEFAULT_MAX_OUTPUT_TOKENS)
            );
            assert_eq!(entry.info.accepts_images, Some(true));
            assert_eq!(
                entry.info.input_modalities,
                vec!["text", "image", "pdf", "audio", "video"]
            );
            assert_eq!(entry.info.supports_temperature, Some(true));
            assert_eq!(entry.info.supports_standalone_web_search, Some(false));
            assert!(entry.info.supports_reasoning_effort);
            assert_eq!(
                entry.info.reasoning_effort,
                Some(default_reasoning_effort(curated.id))
            );
            assert_eq!(
                entry.env_key.as_ref().and_then(EnvKeys::primary),
                Some(GEMINI_API_KEY_ENV)
            );
        }

        // Gemini 4 Hydrogen & Neon: low/medium/high[default]/xhigh, search + priority/flex tiers.
        for id in ["gemini-4-hydrogen", "gemini-4-neon"] {
            let entry = &entries[&catalog_key(id)].info;
            assert_eq!(
                entry
                    .reasoning_efforts
                    .iter()
                    .map(|option| option.value)
                    .collect::<Vec<_>>(),
                vec![
                    ReasoningEffort::Low,
                    ReasoningEffort::Medium,
                    ReasoningEffort::High,
                    ReasoningEffort::Xhigh,
                ],
                "id={id}"
            );
            assert_eq!(entry.reasoning_effort, Some(ReasoningEffort::High));
            assert!(entry.supports_backend_search);
            assert_eq!(
                entry.wire_capabilities.supports_structured_outputs,
                Some(true)
            );
            assert!(entry.service_tiers.iter().any(ModelServiceTier::is_fast));
            assert!(entry.service_tiers.iter().any(|t| t.id == "flex"));
        }

        // Gemini 4 Carbon & Argon: low/medium[default]/high (no minimal, no xhigh), tiers + search.
        for id in ["gemini-4-carbon", "gemini-4-argon"] {
            let entry = &entries[&catalog_key(id)].info;
            assert_eq!(
                entry
                    .reasoning_efforts
                    .iter()
                    .map(|option| option.value)
                    .collect::<Vec<_>>(),
                vec![
                    ReasoningEffort::Low,
                    ReasoningEffort::Medium,
                    ReasoningEffort::High,
                ],
                "id={id}"
            );
            assert_eq!(entry.reasoning_effort, Some(ReasoningEffort::Medium));
            assert!(entry.supports_backend_search);
            assert!(entry.service_tiers.iter().any(ModelServiceTier::is_fast));
        }

        // Gemini 3.8 Flash: low/medium[default]/high (no minimal), search + tiers.
        let flash_38 = &entries["gemini:gemini-3.8-flash"].info;
        assert_eq!(
            flash_38
                .reasoning_efforts
                .iter()
                .map(|option| option.value)
                .collect::<Vec<_>>(),
            vec![
                ReasoningEffort::Low,
                ReasoningEffort::Medium,
                ReasoningEffort::High,
            ]
        );
        assert_eq!(flash_38.reasoning_effort, Some(ReasoningEffort::Medium));
        assert!(flash_38.supports_backend_search);
        assert!(flash_38.service_tiers.iter().any(ModelServiceTier::is_fast));

        // Gemini 3.6 Flash: minimal/low/medium[default]/high.
        let flash_36 = &entries["gemini:gemini-3.6-flash"].info;
        assert_eq!(
            flash_36
                .reasoning_efforts
                .iter()
                .map(|option| option.value)
                .collect::<Vec<_>>(),
            vec![
                ReasoningEffort::Minimal,
                ReasoningEffort::Low,
                ReasoningEffort::Medium,
                ReasoningEffort::High,
            ]
        );
        assert_eq!(flash_36.reasoning_effort, Some(ReasoningEffort::Medium));
        assert!(flash_36.supports_backend_search);

        // Gemini 3.5 Flash-Lite: minimal[default]/low/medium/high.
        let lite_35 = &entries["gemini:gemini-3.5-flash-lite"].info;
        assert_eq!(
            lite_35
                .reasoning_efforts
                .iter()
                .map(|option| option.value)
                .collect::<Vec<_>>(),
            vec![
                ReasoningEffort::Minimal,
                ReasoningEffort::Low,
                ReasoningEffort::Medium,
                ReasoningEffort::High,
            ]
        );
        assert_eq!(lite_35.reasoning_effort, Some(ReasoningEffort::Minimal));

        // Gemini 3.1 Pro Preview: low/medium/high[default].
        let pro_31 = &entries["gemini:gemini-3.1-pro-preview"].info;
        assert_eq!(
            pro_31
                .reasoning_efforts
                .iter()
                .map(|option| option.value)
                .collect::<Vec<_>>(),
            vec![
                ReasoningEffort::Low,
                ReasoningEffort::Medium,
                ReasoningEffort::High,
            ]
        );
        assert_eq!(pro_31.reasoning_effort, Some(ReasoningEffort::High));

        // Gemini 2.5 Flash-Lite: none/low/medium[default]/high, no combined backend search, no tiers.
        let lite_25 = &entries["gemini:gemini-2.5-flash-lite"].info;
        assert_eq!(
            lite_25
                .reasoning_efforts
                .iter()
                .map(|option| option.value)
                .collect::<Vec<_>>(),
            vec![
                ReasoningEffort::None,
                ReasoningEffort::Low,
                ReasoningEffort::Medium,
                ReasoningEffort::High,
            ]
        );
        assert_eq!(lite_25.reasoning_effort, Some(ReasoningEffort::Medium));
        assert!(!lite_25.supports_backend_search);
        assert_eq!(
            lite_25.wire_capabilities.supports_structured_outputs,
            Some(false)
        );
        assert!(lite_25.service_tiers.is_empty());
    }

    #[test]
    fn explicit_openai_compat_override_uses_chat_completions_and_bearer() {
        let catalog = GeminiModelsCatalog::curated(GEMINI_API_BASE_URL, "catalog-key");
        let hydrogen = &catalog.entries()["gemini:gemini-4-hydrogen"].info;
        assert_eq!(hydrogen.api_backend, ApiBackend::ChatCompletions);
        assert_eq!(hydrogen.auth_scheme, AuthScheme::Bearer);
        assert_eq!(hydrogen.base_url, GEMINI_API_BASE_URL);
        assert!(!hydrogen.supports_backend_search);
        assert_eq!(hydrogen.input_modalities, vec!["text", "image"]);
        assert_eq!(hydrogen.accepts_images, Some(true));
        assert_eq!(
            hydrogen.wire_capabilities.supports_stream_options,
            Some(true)
        );
        assert!(hydrogen.supports_reasoning_effort);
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
    async fn native_catalog_pages_parse_thinking_and_filter_non_chat_models() {
        use axum::extract::Query;
        use std::collections::HashMap;

        async fn page(
            headers: HeaderMap,
            Query(query): Query<HashMap<String, String>>,
        ) -> Json<serde_json::Value> {
            assert_eq!(headers["x-goog-api-key"], "test-key");
            assert!(!headers.contains_key("authorization"));
            assert_eq!(query["pageSize"], "1000");
            if let Some(token) = query.get("pageToken") {
                assert_eq!(token, "next+/=");
                return Json(serde_json::json!({"models": [
                    {
                        "name": "models/gemini-4-test-preview",
                        "baseModelId": "gemini-4-test",
                        "displayName": "Gemini 4 Test Preview",
                        "description": "Preview frontier model",
                        "thinking": true,
                        "inputTokenLimit": 2_000_000,
                        "outputTokenLimit": 40_000,
                        "supportedGenerationMethods": ["generateContent"]
                    },
                    {
                        "name": "models/gemini-2.0-flash",
                        "displayName": "Gemini 2.0 Flash",
                        "thinking": false,
                        "inputTokenLimit": 1_048_576,
                        "outputTokenLimit": 8_192,
                        "supportedGenerationMethods": ["generateContent"]
                    },
                    {"name":"models/gemini-decision-1","supportedGenerationMethods":["generateContent"]},
                    {"name":"models/gemini-4-test-preview-tts","supportedGenerationMethods":["generateContent"]},
                    {"name":"models/gemini-nano-banana-fixture","supportedGenerationMethods":["generateContent"]},
                    {"name":"models/gemini-omni-fixture","supportedGenerationMethods":["generateContent"]},
                    {"name":"models/gemini-test-transcribe","supportedGenerationMethods":["generateContent"]},
                    {"name":"models/gemini-embedding-001","supportedGenerationMethods":["embedContent"]},
                    {"name":"models/embedding-001","supportedGenerationMethods":["embedContent"]},
                    {"name":"models/veo-3.0-generate-001","supportedGenerationMethods":["generateContent"]},
                    {"name":"models/gemini-music","supportedGenerationMethods":["generateContent"],"outputModalities":["AUDIO"]}
                ]}));
            }
            Json(serde_json::json!({"nextPageToken":"next+/=","models":[
                {
                    "name": "models/gemini-4-neon",
                    "displayName": "Gemini 4 Neon",
                    "thinking": true,
                    "inputTokenLimit": 1_048_576,
                    "outputTokenLimit": 65_536,
                    "supportedGenerationMethods": ["generateContent"]
                },
                {
                    "name": "models/gemini-3.8-flash",
                    "thinking": true,
                    "inputTokenLimit": 12_345,
                    "outputTokenLimit": 16_384,
                    "supportedGenerationMethods": ["generateContent"]
                },
                {"name":"models/imagen-4.0-generate-001","supportedGenerationMethods":["generateContent"]},
                {"name":"models/gemini-no-methods"}
            ]}))
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1beta/models", listener.local_addr().unwrap());
        tokio::spawn(async move {
            axum::serve(listener, Router::new().route("/v1beta/models", get(page)))
                .await
                .unwrap()
        });
        let client = GeminiModelsClient::with_base_url(GEMINI_NATIVE_API_BASE_URL);
        let catalog = client.query_pages(&url, true, "test-key").await.unwrap();
        assert_eq!(catalog.entries.len(), 4);
        assert!(!catalog.entries.contains_key("gemini:gemini-decision-1"));
        assert!(!catalog.entries.contains_key("gemini:gemini-embedding-001"));
        assert!(!catalog.entries.contains_key("gemini:veo-3.0-generate-001"));
        assert!(
            !catalog
                .entries
                .contains_key("gemini:imagen-4.0-generate-001")
        );

        // Non-curated live model with `thinking: true` gets reasoning efforts and native backend.
        let preview = &catalog.entries["gemini:gemini-4-test-preview"].info;
        assert_eq!(preview.model, "gemini-4-test-preview");
        assert_eq!(preview.name.as_deref(), Some("Gemini 4 Test Preview"));
        assert_eq!(
            preview.description.as_deref(),
            Some("Preview frontier model")
        );
        assert_eq!(preview.provider, ModelProvider::Gemini);
        assert_eq!(preview.api_backend, ApiBackend::GoogleAiStudio);
        assert_eq!(preview.auth_scheme, AuthScheme::XGoogApiKey);
        assert_eq!(preview.base_url, GEMINI_NATIVE_API_BASE_URL);
        assert_eq!(preview.context_window.get(), 2_000_000);
        assert_eq!(preview.max_completion_tokens, Some(40_000));
        assert!(preview.supports_reasoning_effort);
        assert!(preview.supports_backend_search);
        assert_eq!(
            preview.wire_capabilities.canonical_model_id.as_deref(),
            Some("gemini-4-test")
        );
        assert_eq!(
            preview
                .reasoning_efforts
                .iter()
                .map(|o| o.value)
                .collect::<Vec<_>>(),
            vec![
                ReasoningEffort::Low,
                ReasoningEffort::Medium,
                ReasoningEffort::High,
            ]
        );

        // Live model with `thinking: false` explicitly disables reasoning controls.
        let non_thinking = &catalog.entries["gemini:gemini-2.0-flash"].info;
        assert!(!non_thinking.supports_reasoning_effort);
        assert!(non_thinking.reasoning_efforts.is_empty());
        assert_eq!(non_thinking.reasoning_effort, None);
        assert!(!non_thinking.supports_backend_search);
        assert_eq!(non_thinking.max_completion_tokens, Some(8_192));

        // Live `gemini-4-neon` exposes Xhigh + priority/flex tiers + native search.
        let neon = &catalog.entries["gemini:gemini-4-neon"].info;
        assert!(neon.supports_reasoning_effort);
        assert_eq!(neon.reasoning_effort, Some(ReasoningEffort::High));
        assert!(
            neon.reasoning_efforts
                .iter()
                .any(|o| o.value == ReasoningEffort::Xhigh)
        );
        assert!(neon.supports_backend_search);
        assert!(neon.service_tiers.iter().any(ModelServiceTier::is_fast));

        // Live `gemini-3.8-flash` honors wire token limits and rejects minimal.
        let flash_38 = &catalog.entries["gemini:gemini-3.8-flash"].info;
        assert!(flash_38.supports_reasoning_effort);
        assert_eq!(flash_38.context_window.get(), 12_345);
        assert_eq!(flash_38.max_completion_tokens, Some(16_384));
        assert!(
            !flash_38
                .reasoning_efforts
                .iter()
                .any(|o| o.value == ReasoningEffort::Minimal)
        );
    }

    #[tokio::test]
    async fn compatible_endpoint_discovers_ids_and_keeps_chat_completions_backend() {
        async fn models(headers: HeaderMap) -> Json<serde_json::Value> {
            assert_eq!(headers["authorization"], "Bearer test-key");
            assert!(!headers.contains_key("x-goog-api-key"));
            Json(serde_json::json!({"object": "list","data":[
                {"id":"gemini-4-neon"},
                {"id":"gemini-3.6-flash","context_length":262144},
                {"id":"gemini-decision-1"},
                {"id":"gemini-live-test"},
                {"id":"imagen-4.0-generate-001"},
                {"id":"veo-3.0-generate-001"}
            ]}))
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1beta/openai", listener.local_addr().unwrap());
        let app = Router::new().route("/v1beta/openai/models", get(models));
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = GeminiModelsClient::with_base_url(&base);
        let catalog = client.query_with_key("test-key").await.unwrap();
        assert_eq!(catalog.entries.len(), 2);
        let neon = &catalog.entries["gemini:gemini-4-neon"].info;
        assert_eq!(neon.base_url, base);
        assert_eq!(neon.api_backend, ApiBackend::ChatCompletions);
        assert_eq!(neon.auth_scheme, AuthScheme::Bearer);
        assert!(!neon.supports_backend_search);
        assert!(neon.supports_reasoning_effort);
        assert_eq!(
            catalog.entries["gemini:gemini-3.6-flash"]
                .info
                .context_window
                .get(),
            262144
        );
    }

    #[tokio::test]
    async fn native_discovery_does_not_forward_the_key_on_redirect() {
        let app = Router::new()
            .route(
                "/models",
                get(|| async { axum::response::Redirect::temporary("/elsewhere") }),
            )
            .route(
                "/elsewhere",
                get(|| async { Json(serde_json::json!({"models": []})) }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/models", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = GeminiModelsClient::with_base_url(GEMINI_NATIVE_API_BASE_URL);
        assert!(
            client
                .query_pages(&url, true, "test-key")
                .await
                .unwrap_err()
                .to_string()
                .contains("307")
        );
    }

    #[tokio::test]
    async fn repeated_page_token_does_not_publish_a_partial_catalog() {
        let page =
            Json(serde_json::json!({"models":[{"id":"gemini-4-test"}],"nextPageToken":"same"}));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let app = Router::new().route("/models", get(move || async move { page }));
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = GeminiModelsClient::with_base_url(base);
        let catalog = client.query_with_fallback("test-key").await;
        assert!(!catalog.live);
        assert_eq!(catalog.entries.len(), CURATED_GEMINI_MODELS.len());
        assert!(!catalog.entries.contains_key("gemini:gemini-4-test"));
    }
}
