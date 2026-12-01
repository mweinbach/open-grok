//! Provider-isolated RunInfra (RightNow AI) model discovery.
//!
//! RunInfra / RightNow AI exposes an OpenAI-compatible Chat Completions API at
//! `https://api.runinfra.ai/v1` and `https://api.rightnowai.co/v1`. The
//! `/models` response is authoritative when available and advertises per-model
//! display names, context/output limits, request byte caps, input modalities,
//! tool-calling support, reasoning effort menus, and lifecycle notices. When
//! `/models` is unreachable or returns no usable chat models, a credential-bound
//! curated static fallback keeps the model picker populated with the published
//! hosted lineup.

use crate::agent::config::{EnvKeys, ModelEntry, ModelInfo};
use anyhow::{Context, anyhow};
use indexmap::IndexMap;
use serde::Deserialize;
use std::num::NonZeroU64;
use std::time::Duration;
use url::Url;
use xai_grok_sampling_types::{
    ApiBackend, ModelNotice, ModelNoticeSeverity, ModelProvider, ReasoningEffort,
    ReasoningEffortOption, ToolMode, effort_label,
};

/// Default hosted Model APIs base URL.
pub const RUNINFRA_API_BASE_URL: &str = "https://api.runinfra.ai/v1";
/// Official RightNow AI companion base URL (100% equivalent gateway).
pub const RIGHTNOW_API_BASE_URL: &str = "https://api.rightnowai.co/v1";
pub const RUNINFRA_API_BASE_URL_ENV: &str = "OPENGROK_RUNINFRA_API_BASE_URL";
/// Legacy official RunInfra environment variable kept first for compatibility.
pub const RUNINFRA_GATEWAY_KEY_ENV: &str = "RUNINFRA_GATEWAY_KEY";
/// Current primary RightNow AI environment variable.
pub const RIGHTNOW_API_KEY_ENV: &str = "RIGHTNOW_API_KEY";
/// Alias accepted for consistency with other Open Grok providers.
pub const RUNINFRA_API_KEY_ENV: &str = "RUNINFRA_API_KEY";
/// Default RunInfra / RightNow AI request-body cap (32 MiB).
pub const DEFAULT_MAX_REQUEST_BYTES: u64 = 33_488_896;

const RUNINFRA_MODELS_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const DEFAULT_CONTEXT_WINDOW: u64 = 262_144;
const DEFAULT_MAX_OUTPUT_TOKENS: u32 = 32_768;

const RUNINFRA_ENV_KEYS: [&str; 3] = [
    RUNINFRA_GATEWAY_KEY_ENV,
    RIGHTNOW_API_KEY_ENV,
    RUNINFRA_API_KEY_ENV,
];

#[derive(Clone, Copy, Debug)]
struct CuratedRuninfraModel {
    id: &'static str,
    display_name: &'static str,
    context_window: u64,
    max_output_tokens: u32,
    input_modalities: &'static [&'static str],
    reasoning_efforts: &'static [ReasoningEffort],
    default_reasoning_effort: Option<ReasoningEffort>,
}

/// Published hosted Model APIs lineup (Nov 2026) used as fallback when
/// `/v1/models` fails or returns no usable tool-calling chat models.
/// `rightnow-writing-1` (`tool_calling: false`) is intentionally excluded.
const CURATED_FALLBACK_MODELS: &[CuratedRuninfraModel] = &[
    CuratedRuninfraModel {
        id: "glm-5-3",
        display_name: "GLM 5.3",
        context_window: 1_048_576,
        max_output_tokens: 65_536,
        input_modalities: &["text"],
        reasoning_efforts: &[
            ReasoningEffort::Low,
            ReasoningEffort::High,
            ReasoningEffort::Max,
        ],
        default_reasoning_effort: Some(ReasoningEffort::Max),
    },
    CuratedRuninfraModel {
        id: "glm-5-3-flash",
        display_name: "GLM 5.3 Flash",
        context_window: 1_048_576,
        max_output_tokens: 65_536,
        input_modalities: &["text", "image"],
        reasoning_efforts: &[
            ReasoningEffort::Low,
            ReasoningEffort::High,
            ReasoningEffort::Max,
        ],
        default_reasoning_effort: Some(ReasoningEffort::Max),
    },
    CuratedRuninfraModel {
        id: "deepseek-v4-1-flash-1017",
        display_name: "DeepSeek V4.1 Flash 1017",
        context_window: 1_048_576,
        max_output_tokens: 65_536,
        input_modalities: &["text", "image"],
        reasoning_efforts: &[
            ReasoningEffort::None,
            ReasoningEffort::Low,
            ReasoningEffort::High,
            ReasoningEffort::Xhigh,
            ReasoningEffort::Max,
        ],
        default_reasoning_effort: Some(ReasoningEffort::Max),
    },
    CuratedRuninfraModel {
        id: "qwen3-8-27b",
        display_name: "Qwen3.8 27B",
        context_window: 262_144,
        max_output_tokens: 65_536,
        input_modalities: &["text", "image"],
        reasoning_efforts: &[
            ReasoningEffort::None,
            ReasoningEffort::Low,
            ReasoningEffort::Medium,
            ReasoningEffort::Xhigh,
        ],
        default_reasoning_effort: Some(ReasoningEffort::Xhigh),
    },
    CuratedRuninfraModel {
        id: "ornith-1-5-35b",
        display_name: "Ornith 1.5 35B",
        context_window: 262_144,
        max_output_tokens: 65_536,
        input_modalities: &["text", "image"],
        reasoning_efforts: &[ReasoningEffort::None],
        default_reasoning_effort: None,
    },
    CuratedRuninfraModel {
        id: "nemotron-3-5-lightning-30b",
        display_name: "Nemotron 3.5 Lightning 30B",
        context_window: 262_144,
        max_output_tokens: 65_536,
        input_modalities: &["text"],
        reasoning_efforts: &[ReasoningEffort::None],
        default_reasoning_effort: None,
    },
    CuratedRuninfraModel {
        id: "kimi-k3-1-pro",
        display_name: "Kimi K3.1 Pro",
        context_window: 1_048_576,
        max_output_tokens: 32_768,
        input_modalities: &["text", "image"],
        reasoning_efforts: &[
            ReasoningEffort::Low,
            ReasoningEffort::High,
            ReasoningEffort::Max,
        ],
        default_reasoning_effort: Some(ReasoningEffort::Max),
    },
];

/// Retired hosted model metadata kept only to enrich live `/v1/models` rows
/// from older gateways that omit capability fields. Never advertised in the
/// static fallback catalog.
const LEGACY_HOSTED_MODELS: &[CuratedRuninfraModel] = &[
    CuratedRuninfraModel {
        id: "deepseek-v4-flash",
        display_name: "DeepSeek V4 Flash",
        context_window: 1_048_576,
        max_output_tokens: 32_768,
        input_modalities: &["text", "image"],
        reasoning_efforts: &[
            ReasoningEffort::None,
            ReasoningEffort::Low,
            ReasoningEffort::Medium,
            ReasoningEffort::High,
            ReasoningEffort::Max,
        ],
        default_reasoning_effort: Some(ReasoningEffort::Max),
    },
    CuratedRuninfraModel {
        id: "qwen3-8-2-4t-a95b",
        display_name: "Qwen3.8 2.4T A95B",
        context_window: 262_144,
        max_output_tokens: 32_768,
        input_modalities: &["text"],
        reasoning_efforts: &[
            ReasoningEffort::Low,
            ReasoningEffort::Medium,
            ReasoningEffort::High,
            ReasoningEffort::Max,
        ],
        default_reasoning_effort: Some(ReasoningEffort::High),
    },
];

/// Only official RunInfra / RightNow AI HTTPS hosts (without userinfo or
/// non-default ports) may receive the application-stored `runinfra::api_key`.
pub fn is_trusted_api_base_url(base_url: &str) -> bool {
    let Ok(url) = Url::parse(base_url) else {
        return false;
    };
    url.scheme() == "https"
        && url.username().is_empty()
        && url.password().is_none()
        && url.port().is_none()
        && matches!(
            url.host_str(),
            Some("api.runinfra.ai" | "api.rightnowai.co")
        )
}

pub fn api_base_url() -> String {
    std::env::var(RUNINFRA_API_BASE_URL_ENV)
        .ok()
        .map(|value| value.trim().trim_end_matches('/').to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| RUNINFRA_API_BASE_URL.to_owned())
}

fn resolve_environment_api_key_with(
    mut lookup: impl FnMut(&str) -> Option<String>,
) -> Option<String> {
    for name in RUNINFRA_ENV_KEYS {
        if let Some(value) = lookup(name)
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
        {
            return Some(value);
        }
    }
    None
}

fn environment_api_key() -> Option<String> {
    resolve_environment_api_key_with(|name| std::env::var(name).ok())
}

pub fn environment_api_key_is_configured() -> bool {
    environment_api_key().is_some()
}

pub fn env_keys() -> EnvKeys {
    EnvKeys::new(RUNINFRA_ENV_KEYS)
}

fn stored_api_key() -> Option<String> {
    crate::auth::read_provider_api_key(
        &crate::util::grok_home::grok_home(),
        ModelProvider::Runinfra,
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

fn lookup_curated_model(model_id: &str) -> Option<&'static CuratedRuninfraModel> {
    CURATED_FALLBACK_MODELS
        .iter()
        .chain(LEGACY_HOSTED_MODELS.iter())
        .find(|model| model.id.eq_ignore_ascii_case(model_id))
}

fn assigned_context_window(
    curated: Option<&CuratedRuninfraModel>,
    wire_context: Option<u64>,
) -> NonZeroU64 {
    let fallback = curated
        .map(|model| model.context_window)
        .unwrap_or(DEFAULT_CONTEXT_WINDOW);
    NonZeroU64::new(wire_context.filter(|&value| value > 0).unwrap_or(fallback)).unwrap_or_else(
        || NonZeroU64::new(DEFAULT_CONTEXT_WINDOW).expect("non-zero RunInfra fallback"),
    )
}

fn assigned_max_output(
    curated: Option<&CuratedRuninfraModel>,
    wire_max_output: Option<u32>,
) -> u32 {
    let fallback = curated
        .map(|model| model.max_output_tokens)
        .unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS);
    wire_max_output
        .filter(|&value| value > 0)
        .unwrap_or(fallback)
}

fn assigned_max_request_bytes(wire_max_request_bytes: Option<u64>) -> NonZeroU64 {
    NonZeroU64::new(
        wire_max_request_bytes
            .filter(|&value| value > 0)
            .unwrap_or(DEFAULT_MAX_REQUEST_BYTES),
    )
    .expect("non-zero RunInfra max_request_bytes")
}

fn supports_chat_completions_endpoint(endpoints: &[String]) -> bool {
    endpoints.is_empty()
        || endpoints.iter().any(|endpoint| {
            let normalized = endpoint.trim().trim_end_matches('/');
            normalized.eq_ignore_ascii_case("/v1/chat/completions")
                || normalized.eq_ignore_ascii_case("v1/chat/completions")
                || normalized.eq_ignore_ascii_case("/chat/completions")
                || normalized.eq_ignore_ascii_case("chat/completions")
        })
}

fn normalize_modality_list(raw: &[String]) -> Vec<String> {
    let mut modalities = Vec::new();
    for item in raw {
        let normalized = item.trim().to_ascii_lowercase();
        if !normalized.is_empty() && !modalities.contains(&normalized) {
            modalities.push(normalized);
        }
    }
    modalities
}

fn parse_modality_string(modality: &str) -> Vec<String> {
    let input_side = modality.split("->").next().unwrap_or(modality);
    let mut modalities = Vec::new();
    for token in input_side.split(['+', ',', '/', ' ']) {
        let normalized = token.trim().to_ascii_lowercase();
        if !normalized.is_empty() && !modalities.contains(&normalized) {
            modalities.push(normalized);
        }
    }
    if modalities.is_empty() {
        return Vec::new();
    }
    if !modalities.iter().any(|m| m == "text") {
        modalities.insert(0, "text".to_owned());
    }
    modalities
}

fn resolve_input_modalities(
    wire: Option<&RuninfraWireModel>,
    curated: Option<&CuratedRuninfraModel>,
) -> Vec<String> {
    if let Some(wire) = wire {
        let from_list = normalize_modality_list(&wire.input_modalities);
        if !from_list.is_empty() {
            return from_list;
        }
        if let Some(modality) = wire
            .modality
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let from_string = parse_modality_string(modality);
            if !from_string.is_empty() {
                return from_string;
            }
        }
    }
    if let Some(curated) = curated {
        return curated
            .input_modalities
            .iter()
            .map(|modality| (*modality).to_owned())
            .collect();
    }
    // Fail-closed for unknown workspace deployments that omit modality fields.
    vec!["text".to_owned()]
}

fn parse_wire_reasoning_efforts(raw: &[String]) -> Vec<ReasoningEffort> {
    let mut parsed = Vec::new();
    for token in raw {
        let trimmed = token.trim();
        let Ok(effort) = trimmed.parse::<ReasoningEffort>() else {
            continue;
        };
        if effort == ReasoningEffort::Ultra {
            continue;
        }
        if !parsed.contains(&effort) {
            parsed.push(effort);
        }
    }
    parsed
}

fn effort_rank(effort: ReasoningEffort) -> u8 {
    match effort {
        ReasoningEffort::None => 0,
        ReasoningEffort::Minimal => 1,
        ReasoningEffort::Low => 2,
        ReasoningEffort::Medium => 3,
        ReasoningEffort::High => 4,
        ReasoningEffort::Xhigh => 5,
        ReasoningEffort::Max => 6,
        ReasoningEffort::Ultra => 7,
    }
}

fn effort_description(value: ReasoningEffort) -> &'static str {
    match value {
        ReasoningEffort::None => "Disable extended thinking; answer directly",
        ReasoningEffort::Minimal => "Minimal reasoning depth for fast responses",
        ReasoningEffort::Low => "Faster responses with lighter reasoning",
        ReasoningEffort::Medium => "Balanced reasoning depth",
        ReasoningEffort::High => "Deep reasoning for coding and analysis",
        ReasoningEffort::Xhigh => "Extended reasoning depth",
        ReasoningEffort::Max | ReasoningEffort::Ultra => "Maximum reasoning depth",
    }
}

fn effort_option(value: ReasoningEffort, default: bool) -> ReasoningEffortOption {
    ReasoningEffortOption {
        id: value.as_str().to_owned(),
        value,
        label: effort_label(value),
        description: Some(effort_description(value).to_owned()),
        default,
    }
}

fn clear_reasoning_efforts(info: &mut ModelInfo) {
    info.supports_reasoning_effort = false;
    info.reasoning_effort = None;
    info.reasoning_efforts.clear();
}

fn apply_reasoning_efforts(
    info: &mut ModelInfo,
    efforts: &[ReasoningEffort],
    preferred_default: Option<ReasoningEffort>,
) {
    if efforts.is_empty() || (efforts.len() == 1 && efforts[0] == ReasoningEffort::None) {
        clear_reasoning_efforts(info);
        return;
    }
    let default = preferred_default
        .filter(|candidate| efforts.contains(candidate))
        .unwrap_or_else(|| {
            efforts
                .iter()
                .copied()
                .max_by_key(|effort| effort_rank(*effort))
                .expect("non-empty efforts")
        });
    info.reasoning_efforts = efforts
        .iter()
        .copied()
        .map(|value| effort_option(value, value == default))
        .collect();
    info.reasoning_effort = Some(default);
    info.supports_reasoning_effort = true;
}

fn trimmed_non_empty(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|s| !s.is_empty())
}

fn lifecycle_notice(wire: &RuninfraWireModel) -> Option<ModelNotice> {
    let paused = trimmed_non_empty(wire.availability.as_deref())
        .is_some_and(|status| status.eq_ignore_ascii_case("paused"));
    let paused_until = trimmed_non_empty(wire.paused_until.as_deref());
    let deprecated_at = trimmed_non_empty(wire.deprecated_at.as_deref());
    let end_of_life_at = trimmed_non_empty(wire.end_of_life_at.as_deref());
    let successor = trimmed_non_empty(wire.successor_model.as_deref());

    if paused {
        let mut text = match paused_until {
            Some(until) => format!("Model is currently paused until {until}."),
            None => "Model is currently paused on RunInfra.".to_owned(),
        };
        if let Some(successor) = successor {
            text.push_str(&format!(" Successor: {successor}."));
        }
        return ModelNotice {
            severity: ModelNoticeSeverity::Warning,
            text,
            label: Some("paused".to_owned()),
        }
        .normalized();
    }

    if deprecated_at.is_some() || end_of_life_at.is_some() {
        let mut parts = Vec::new();
        match (deprecated_at, end_of_life_at) {
            (Some(dep), Some(eol)) => {
                parts.push(format!("Deprecated {dep}; end-of-life {eol}."));
            }
            (Some(dep), None) => {
                parts.push(format!("Deprecated since {dep}."));
            }
            (None, Some(eol)) => {
                parts.push(format!("Scheduled for end-of-life {eol}."));
            }
            (None, None) => {}
        }
        if let Some(successor) = successor {
            parts.push(format!("Successor: {successor}."));
        }
        return ModelNotice {
            severity: ModelNoticeSeverity::Warning,
            text: parts.join(" "),
            label: Some("deprecated".to_owned()),
        }
        .normalized();
    }

    None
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
                "max_completion_tokens": entry.info.max_completion_tokens,
                "max_request_bytes": entry.info.max_request_bytes.map(NonZeroU64::get),
                "accepts_images": entry.info.accepts_images,
            })
        })
        .collect();
    crate::unified_log::info(
        "RunInfra model catalog refreshed",
        None,
        Some(serde_json::json!({
            "count": entries.len(),
            "authoritative": authoritative,
            "wire_context_present": wire_context_present,
            "models": models,
        })),
    );
}

fn model_entry_from_curated(curated: &CuratedRuninfraModel, base_url: &str) -> ModelEntry {
    build_model_entry(curated.id, base_url, None, Some(curated))
}

fn model_entry_from_wire(wire: &RuninfraWireModel, base_url: &str) -> ModelEntry {
    let model_id = wire.id.trim();
    let curated = lookup_curated_model(model_id);
    build_model_entry(model_id, base_url, Some(wire), curated)
}

fn build_model_entry(
    model_id: &str,
    base_url: &str,
    wire: Option<&RuninfraWireModel>,
    curated: Option<&CuratedRuninfraModel>,
) -> ModelEntry {
    let key = format!("runinfra:{model_id}");
    let mut info = ModelInfo::fallback(&key);
    info.id = Some(key);
    info.model = model_id.to_owned();
    info.base_url = base_url.trim_end_matches('/').to_owned();
    info.name = Some(
        wire.and_then(|model| trimmed_non_empty(model.display_name.as_deref()))
            .or_else(|| curated.map(|model| model.display_name))
            .unwrap_or(model_id)
            .to_owned(),
    );
    info.api_backend = ApiBackend::ChatCompletions;
    info.provider = ModelProvider::Runinfra;
    info.tool_mode = Some(ToolMode::Direct);

    let wire_context = wire.and_then(RuninfraWireModel::effective_context_window);
    let wire_max_output = wire.and_then(RuninfraWireModel::effective_max_output_tokens);
    let wire_max_request_bytes = wire.and_then(|model| model.max_request_bytes);

    info.context_window = assigned_context_window(curated, wire_context);
    info.max_completion_tokens = Some(assigned_max_output(curated, wire_max_output));
    info.max_request_bytes = Some(assigned_max_request_bytes(wire_max_request_bytes));

    let input_modalities = resolve_input_modalities(wire, curated);
    let accepts_images = input_modalities
        .iter()
        .any(|modality| modality.eq_ignore_ascii_case("image"));
    info.input_modalities = input_modalities;
    info.accepts_images = Some(accepts_images);

    let wire_default_effort = wire
        .and_then(|model| trimmed_non_empty(model.default_reasoning_effort.as_deref()))
        .and_then(|raw| raw.parse::<ReasoningEffort>().ok())
        .filter(|&effort| effort != ReasoningEffort::Ultra);

    if let Some(wire) = wire
        && !wire.reasoning_efforts.is_empty()
    {
        let parsed = parse_wire_reasoning_efforts(&wire.reasoning_efforts);
        apply_reasoning_efforts(
            &mut info,
            &parsed,
            wire_default_effort.or_else(|| curated.and_then(|c| c.default_reasoning_effort)),
        );
    } else if let Some(curated) = curated {
        apply_reasoning_efforts(
            &mut info,
            curated.reasoning_efforts,
            wire_default_effort.or(curated.default_reasoning_effort),
        );
    } else {
        clear_reasoning_efforts(&mut info);
    }

    info.notice = wire.and_then(lifecycle_notice);
    info.supports_backend_search = false;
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

fn fallback_entries(base_url: &str) -> IndexMap<String, ModelEntry> {
    CURATED_FALLBACK_MODELS
        .iter()
        .map(|model| {
            let key = format!("runinfra:{}", model.id);
            (key, model_entry_from_curated(model, base_url))
        })
        .collect()
}

#[derive(Clone, Debug)]
pub(crate) struct RuninfraModelsCatalog {
    entries: IndexMap<String, ModelEntry>,
    credential_fingerprint: String,
    authoritative: bool,
    wire_context_present: bool,
}

impl RuninfraModelsCatalog {
    fn dynamic(entries: IndexMap<String, ModelEntry>, api_key: &str) -> Self {
        Self {
            entries,
            credential_fingerprint: credential_fingerprint(api_key),
            authoritative: true,
            wire_context_present: false,
        }
    }

    fn fallback(base_url: &str, api_key: &str) -> Self {
        Self {
            entries: fallback_entries(base_url),
            credential_fingerprint: credential_fingerprint(api_key),
            authoritative: false,
            wire_context_present: false,
        }
    }

    pub(crate) fn entries(&self) -> IndexMap<String, ModelEntry> {
        self.entries.clone()
    }

    pub(crate) fn is_authoritative(&self) -> bool {
        self.authoritative
    }
}

#[derive(Clone, Debug)]
pub(crate) struct RuninfraModelsClient {
    http: crate::lazy_http::LazyHttpClient,
    base_url: String,
}

impl RuninfraModelsClient {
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

    pub(crate) async fn query(&self) -> anyhow::Result<Option<RuninfraModelsCatalog>> {
        let Some(api_key) = api_key_for_base_url(&self.base_url) else {
            return Ok(None);
        };
        Ok(Some(self.query_with_fallback(&api_key).await))
    }

    async fn query_with_fallback(&self, api_key: &str) -> RuninfraModelsCatalog {
        match self.query_with_key(api_key).await {
            Ok(catalog) => catalog,
            Err(error) => {
                tracing::warn!(
                    %error,
                    "RunInfra models request failed; using curated fallback catalog"
                );
                crate::unified_log::warn(
                    "RunInfra models request failed; using curated fallback catalog",
                    None,
                    Some(serde_json::json!({
                        "reason": "request_failed",
                        "error": error.to_string(),
                    })),
                );
                let catalog = RuninfraModelsCatalog::fallback(&self.base_url, api_key);
                log_catalog_refreshed(&catalog.entries, false, false);
                catalog
            }
        }
    }

    pub(crate) fn has_usable_api_key(&self) -> bool {
        api_key_for_base_url(&self.base_url).is_some()
    }

    pub(crate) fn catalog_matches_current_credential(
        &self,
        catalog: &RuninfraModelsCatalog,
    ) -> bool {
        self.catalog_matches_api_key(catalog, api_key_for_base_url(&self.base_url).as_deref())
    }

    fn catalog_matches_api_key(
        &self,
        catalog: &RuninfraModelsCatalog,
        current_api_key: Option<&str>,
    ) -> bool {
        current_api_key.map(credential_fingerprint).as_deref()
            == Some(catalog.credential_fingerprint.as_str())
    }

    async fn query_with_key(&self, api_key: &str) -> anyhow::Result<RuninfraModelsCatalog> {
        let url = format!("{}/models", self.base_url.trim_end_matches('/'));
        let response = self
            .http
            .client()
            .get(&url)
            .timeout(RUNINFRA_MODELS_REQUEST_TIMEOUT)
            .bearer_auth(api_key)
            .send()
            .await
            .with_context(|| format!("RunInfra models request to {url} failed"))?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(anyhow!(
                "RunInfra models request returned {status}: {}",
                safe_error_excerpt(&body, api_key)
            ));
        }
        let wire: RuninfraModelsResponse = response
            .json()
            .await
            .context("RunInfra models response was invalid")?;
        let catalog = self.catalog_from_wire(wire, api_key);
        if catalog.is_authoritative() {
            log_catalog_refreshed(&catalog.entries, true, catalog.wire_context_present);
        } else {
            crate::unified_log::info(
                "RunInfra model catalog using curated fallback",
                None,
                Some(serde_json::json!({
                    "reason": "empty_wire_response",
                })),
            );
            log_catalog_refreshed(&catalog.entries, false, false);
        }
        Ok(catalog)
    }

    fn catalog_from_wire(
        &self,
        wire: RuninfraModelsResponse,
        api_key: &str,
    ) -> RuninfraModelsCatalog {
        let mut wire_context_present = false;
        let entries: IndexMap<String, ModelEntry> = wire
            .data
            .into_iter()
            .filter_map(|model| {
                let id = model.id.trim().to_owned();
                if id.is_empty() {
                    return None;
                }
                if model.tool_calling == Some(false) {
                    return None;
                }
                if !supports_chat_completions_endpoint(&model.supported_endpoints) {
                    return None;
                }
                if model.effective_context_window().is_some() {
                    wire_context_present = true;
                }
                let key = format!("runinfra:{id}");
                Some((key, model_entry_from_wire(&model, &self.base_url)))
            })
            .collect();
        if entries.is_empty() {
            RuninfraModelsCatalog::fallback(&self.base_url, api_key)
        } else {
            let mut catalog = RuninfraModelsCatalog::dynamic(entries, api_key);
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

fn deserialize_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(Option::unwrap_or_default)
}

#[derive(Debug, Deserialize)]
struct RuninfraModelsResponse {
    #[serde(default, deserialize_with = "deserialize_null_default")]
    data: Vec<RuninfraWireModel>,
}

#[derive(Debug, Default, Deserialize)]
struct RuninfraWireModel {
    id: String,
    #[serde(default)]
    display_name: Option<String>,
    #[serde(default)]
    context_window: Option<u64>,
    #[serde(default)]
    context_length: Option<u64>,
    #[serde(default)]
    max_output_tokens: Option<u32>,
    #[serde(default)]
    max_completion_tokens: Option<u32>,
    #[serde(default)]
    max_request_bytes: Option<u64>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    supported_endpoints: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    input_modalities: Vec<String>,
    #[serde(default)]
    modality: Option<String>,
    #[serde(default)]
    tool_calling: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    reasoning_efforts: Vec<String>,
    #[serde(default)]
    default_reasoning_effort: Option<String>,
    #[serde(default)]
    availability: Option<String>,
    #[serde(default)]
    paused_until: Option<String>,
    #[serde(default)]
    deprecated_at: Option<String>,
    #[serde(default)]
    end_of_life_at: Option<String>,
    #[serde(default)]
    successor_model: Option<String>,
}

impl RuninfraWireModel {
    fn effective_context_window(&self) -> Option<u64> {
        self.context_window
            .filter(|&value| value > 0)
            .or_else(|| self.context_length.filter(|&value| value > 0))
    }

    fn effective_max_output_tokens(&self) -> Option<u32> {
        self.max_output_tokens
            .filter(|&value| value > 0)
            .or_else(|| self.max_completion_tokens.filter(|&value| value > 0))
    }

    #[cfg(test)]
    fn from_id(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            ..Self::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Json, Router, extract::State, http::HeaderMap, routing::get};
    use std::sync::{Arc, Mutex};

    #[test]
    fn trusted_hosts_are_provider_scoped() {
        assert!(is_trusted_api_base_url(RUNINFRA_API_BASE_URL));
        assert!(is_trusted_api_base_url("https://api.runinfra.ai/v1/models"));
        assert!(is_trusted_api_base_url(RIGHTNOW_API_BASE_URL));
        assert!(is_trusted_api_base_url(
            "https://api.rightnowai.co/v1/models"
        ));
        assert!(!is_trusted_api_base_url("http://api.runinfra.ai/v1"));
        assert!(!is_trusted_api_base_url("http://api.rightnowai.co/v1"));
        assert!(!is_trusted_api_base_url(
            "https://user:pass@api.runinfra.ai/v1"
        ));
        assert!(!is_trusted_api_base_url(
            "https://api.rightnowai.co:8443/v1"
        ));
        assert!(!is_trusted_api_base_url("https://evil.api.runinfra.ai/v1"));
        assert!(!is_trusted_api_base_url(
            "https://api.rightnowai.co.evil.com/v1"
        ));
        assert!(!is_trusted_api_base_url(
            "https://api.runinfra.ai.example/v1"
        ));
        assert!(!is_trusted_api_base_url("https://api.x.ai/v1"));
        assert!(!is_trusted_api_base_url("https://api.openai.com/v1"));
        assert!(!is_trusted_api_base_url("https://proxy.example/v1"));
    }

    #[test]
    fn stored_keys_never_leave_owned_hosts() {
        let stored = Some("runinfra-stored-secret".to_owned());
        assert_eq!(
            select_api_key(RUNINFRA_API_BASE_URL, None, stored.clone()).as_deref(),
            Some("runinfra-stored-secret")
        );
        assert_eq!(
            select_api_key(RIGHTNOW_API_BASE_URL, None, stored.clone()).as_deref(),
            Some("runinfra-stored-secret")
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
    fn env_var_precedence_includes_rightnow_api_key() {
        assert_eq!(
            env_keys().names(),
            vec![
                RUNINFRA_GATEWAY_KEY_ENV,
                RIGHTNOW_API_KEY_ENV,
                RUNINFRA_API_KEY_ENV
            ]
        );
        assert_eq!(env_keys().primary(), Some(RUNINFRA_GATEWAY_KEY_ENV));

        // RUNINFRA_GATEWAY_KEY wins over RIGHTNOW_API_KEY and RUNINFRA_API_KEY.
        let key = resolve_environment_api_key_with(|name| match name {
            RUNINFRA_GATEWAY_KEY_ENV => Some("  gw-key  ".to_owned()),
            RIGHTNOW_API_KEY_ENV => Some("rn-key".to_owned()),
            RUNINFRA_API_KEY_ENV => Some("ri-key".to_owned()),
            _ => None,
        });
        assert_eq!(key.as_deref(), Some("gw-key"));

        // RIGHTNOW_API_KEY wins over RUNINFRA_API_KEY when RUNINFRA_GATEWAY_KEY is blank/unset.
        let key = resolve_environment_api_key_with(|name| match name {
            RUNINFRA_GATEWAY_KEY_ENV => Some("   ".to_owned()),
            RIGHTNOW_API_KEY_ENV => Some("rn-key".to_owned()),
            RUNINFRA_API_KEY_ENV => Some("ri-key".to_owned()),
            _ => None,
        });
        assert_eq!(key.as_deref(), Some("rn-key"));

        // RUNINFRA_API_KEY still works as fallback alias.
        let key = resolve_environment_api_key_with(|name| match name {
            RUNINFRA_API_KEY_ENV => Some("ri-key".to_owned()),
            _ => None,
        });
        assert_eq!(key.as_deref(), Some("ri-key"));
    }

    #[test]
    fn fallback_catalog_is_credential_bound_and_matches_current_key() {
        let client = RuninfraModelsClient::with_base_url(RUNINFRA_API_BASE_URL);
        let fallback = RuninfraModelsCatalog::fallback(RUNINFRA_API_BASE_URL, "rp_active_key");
        assert!(!fallback.is_authoritative());
        assert!(
            client.catalog_matches_api_key(&fallback, Some("rp_active_key")),
            "credential-bound fallback catalog must match active key so refresh_runinfra_models keeps it"
        );
        assert!(
            !client.catalog_matches_api_key(&fallback, Some("rp_rotated_key")),
            "credential rotation must invalidate stale fallback catalogs"
        );
        assert!(
            !client.catalog_matches_api_key(&fallback, None),
            "logout must invalidate fallback catalogs"
        );
    }

    #[test]
    fn fallback_catalog_exposes_nov_2026_lineup_and_capabilities() {
        let catalog = RuninfraModelsCatalog::fallback(RUNINFRA_API_BASE_URL, "catalog-key");
        assert!(!catalog.is_authoritative());
        let entries = catalog.entries();
        assert_eq!(entries.len(), 7);
        assert!(!entries.contains_key("runinfra:rightnow-writing-1"));
        assert!(!entries.contains_key("runinfra:deepseek-v4-flash"));
        assert!(!entries.contains_key("runinfra:qwen3-8-2-4t-a95b"));

        // GLM 5.3: text-only, 1M ctx, 65k out, low/high/max (default max).
        let glm53 = &entries["runinfra:glm-5-3"];
        assert_eq!(glm53.info.name.as_deref(), Some("GLM 5.3"));
        assert_eq!(glm53.info.context_window.get(), 1_048_576);
        assert_eq!(glm53.info.max_completion_tokens, Some(65_536));
        assert_eq!(
            glm53.info.max_request_bytes.map(NonZeroU64::get),
            Some(DEFAULT_MAX_REQUEST_BYTES)
        );
        assert_eq!(glm53.info.input_modalities, vec!["text"]);
        assert_eq!(glm53.info.accepts_images, Some(false));
        assert!(!glm53.info.accepts_images("runinfra:glm-5-3"));
        assert!(glm53.info.supports_reasoning_effort);
        assert_eq!(glm53.info.reasoning_effort, Some(ReasoningEffort::Max));
        assert_eq!(
            glm53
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

        // GLM 5.3 Flash: vision-capable (`["text", "image"]`), 1M ctx, low/high/max.
        let glm53_flash = &entries["runinfra:glm-5-3-flash"];
        assert_eq!(glm53_flash.info.name.as_deref(), Some("GLM 5.3 Flash"));
        assert_eq!(glm53_flash.info.input_modalities, vec!["text", "image"]);
        assert_eq!(glm53_flash.info.accepts_images, Some(true));
        assert!(glm53_flash.info.accepts_images("runinfra:glm-5-3-flash"));
        assert_eq!(
            glm53_flash.info.reasoning_effort,
            Some(ReasoningEffort::Max)
        );

        // DeepSeek V4.1 Flash 1017: vision, none/low/high/xhigh/max, default max.
        let ds41 = &entries["runinfra:deepseek-v4-1-flash-1017"];
        assert_eq!(ds41.info.name.as_deref(), Some("DeepSeek V4.1 Flash 1017"));
        assert_eq!(ds41.info.accepts_images, Some(true));
        assert_eq!(ds41.info.reasoning_effort, Some(ReasoningEffort::Max));
        assert_eq!(
            ds41.info
                .reasoning_efforts
                .iter()
                .map(|opt| opt.value)
                .collect::<Vec<_>>(),
            vec![
                ReasoningEffort::None,
                ReasoningEffort::Low,
                ReasoningEffort::High,
                ReasoningEffort::Xhigh,
                ReasoningEffort::Max,
            ]
        );

        // Qwen3.8 27B: 262k ctx, vision, none/low/medium/xhigh, default xhigh.
        let qwen = &entries["runinfra:qwen3-8-27b"];
        assert_eq!(qwen.info.context_window.get(), 262_144);
        assert_eq!(qwen.info.max_completion_tokens, Some(65_536));
        assert_eq!(qwen.info.accepts_images, Some(true));
        assert_eq!(qwen.info.reasoning_effort, Some(ReasoningEffort::Xhigh));
        assert_eq!(
            qwen.info
                .reasoning_efforts
                .iter()
                .map(|opt| opt.value)
                .collect::<Vec<_>>(),
            vec![
                ReasoningEffort::None,
                ReasoningEffort::Low,
                ReasoningEffort::Medium,
                ReasoningEffort::Xhigh,
            ]
        );

        // Nemotron 3.5 Lightning 30B: text-only, non-reasoning.
        let nemotron = &entries["runinfra:nemotron-3-5-lightning-30b"];
        assert_eq!(nemotron.info.input_modalities, vec!["text"]);
        assert_eq!(nemotron.info.accepts_images, Some(false));
        assert!(
            !nemotron
                .info
                .accepts_images("runinfra:nemotron-3-5-lightning-30b")
        );
        assert!(!nemotron.info.supports_reasoning_effort);
        assert!(nemotron.info.reasoning_efforts.is_empty());

        // Ornith 1.5 35B: vision, non-reasoning.
        let ornith = &entries["runinfra:ornith-1-5-35b"];
        assert_eq!(ornith.info.input_modalities, vec!["text", "image"]);
        assert_eq!(ornith.info.accepts_images, Some(true));
        assert!(!ornith.info.supports_reasoning_effort);

        // Kimi K3.1 Pro: 1M ctx, 32k out, vision, low/high/max, default max.
        let kimi = &entries["runinfra:kimi-k3-1-pro"];
        assert_eq!(kimi.info.context_window.get(), 1_048_576);
        assert_eq!(kimi.info.max_completion_tokens, Some(32_768));
        assert_eq!(kimi.info.accepts_images, Some(true));
        assert_eq!(kimi.info.reasoning_effort, Some(ReasoningEffort::Max));
    }

    #[test]
    fn wire_catalog_uses_only_returned_ids_and_chat_completions() {
        let client = RuninfraModelsClient::with_base_url(RUNINFRA_API_BASE_URL);
        let catalog = client.catalog_from_wire(
            RuninfraModelsResponse {
                data: vec![
                    RuninfraWireModel::from_id(" deepseek-v4-1-flash-1017 "),
                    RuninfraWireModel::from_id(""),
                    RuninfraWireModel::from_id("workspace-deploy"),
                ],
            },
            "catalog-key",
        );
        let entries = catalog.entries();
        assert_eq!(entries.len(), 2);
        assert!(catalog.is_authoritative());
        for (key, entry) in &entries {
            assert!(key.starts_with("runinfra:"));
            assert_eq!(entry.info.provider, ModelProvider::Runinfra);
            assert_eq!(entry.info.api_backend, ApiBackend::ChatCompletions);
            assert_eq!(entry.info.tool_mode, Some(ToolMode::Direct));
            assert!(!entry.info.supports_backend_search);
            assert_eq!(entry.info.supports_standalone_web_search, Some(false));
            assert_eq!(
                entry.env_key.as_ref().and_then(EnvKeys::primary),
                Some(RUNINFRA_GATEWAY_KEY_ENV)
            );
        }
        assert!(
            entries["runinfra:deepseek-v4-1-flash-1017"]
                .info
                .supports_reasoning_effort
        );
        let deploy = &entries["runinfra:workspace-deploy"];
        assert!(!deploy.info.supports_reasoning_effort);
        assert!(deploy.info.reasoning_efforts.is_empty());
        assert_eq!(deploy.info.input_modalities, vec!["text"]);
        assert_eq!(deploy.info.accepts_images, Some(false));
    }

    #[test]
    fn wire_catalog_populates_full_capabilities_lifecycle_notices_and_filters_models() {
        let wire: RuninfraModelsResponse = serde_json::from_value(serde_json::json!({
            "object": "list",
            "data": [
                {
                    "id": "glm-5-3-flash",
                    "display_name": "GLM 5.3 Flash",
                    "supported_endpoints": ["/v1/chat/completions", "/v1/messages"],
                    "modality": "text+image->text",
                    "input_modalities": ["text", "image"],
                    "tool_calling": true,
                    "reasoning_efforts": ["low", "high", "max"],
                    "default_reasoning_effort": "max",
                    "context_window": 1048576,
                    "max_output_tokens": 65536,
                    "max_request_bytes": 33488896,
                    "availability": "available"
                },
                {
                    "id": "kimi-k3-1-pro",
                    "display_name": "Kimi K3.1 Pro",
                    "supported_endpoints": ["/v1/chat/completions"],
                    "input_modalities": ["text", "image"],
                    "tool_calling": true,
                    "reasoning_efforts": ["low", "high", "max"],
                    "default_reasoning_effort": "max",
                    "context_length": 1048576,
                    "max_completion_tokens": 32768,
                    "availability": "paused",
                    "paused_until": "2026-11-30T22:00:00Z"
                },
                {
                    "id": "legacy-model",
                    "display_name": "Legacy Model",
                    "modality": "text+image->text",
                    "input_modalities": null,
                    "reasoning_efforts": ["none", "low", "xhigh"],
                    "default_reasoning_effort": null,
                    "context_length": 131072,
                    "max_completion_tokens": 16384,
                    "deprecated_at": "2026-11-01",
                    "end_of_life_at": "2026-12-31",
                    "successor_model": "glm-5-3"
                },
                {
                    "id": "rightnow-writing-1",
                    "display_name": "RightNow Writing 1",
                    "supported_endpoints": ["/v1/chat/completions"],
                    "input_modalities": ["text"],
                    "tool_calling": false,
                    "reasoning_efforts": ["none", "low", "high", "xhigh", "max"],
                    "context_window": 1048576,
                    "max_output_tokens": 65536
                },
                {
                    "id": "embed-only-model",
                    "supported_endpoints": ["/v1/embeddings"],
                    "tool_calling": true
                },
                {
                    "id": "ornith-1-5-35b",
                    "display_name": "Ornith 1.5 35B",
                    "input_modalities": ["text", "image"],
                    "tool_calling": true,
                    "reasoning_efforts": ["none"],
                    "default_reasoning_effort": "none",
                    "context_window": 262144,
                    "max_output_tokens": 65536
                }
            ]
        }))
        .expect("live RunInfra /v1/models shape");

        let client = RuninfraModelsClient::with_base_url(RIGHTNOW_API_BASE_URL);
        let catalog = client.catalog_from_wire(wire, "catalog-key");
        assert!(catalog.is_authoritative());
        assert!(catalog.wire_context_present);

        let entries = catalog.entries();
        assert!(
            !entries.contains_key("runinfra:rightnow-writing-1"),
            "tool_calling: false models must be filtered out"
        );
        assert!(
            !entries.contains_key("runinfra:embed-only-model"),
            "non-chat endpoint models must be filtered out"
        );
        assert_eq!(entries.len(), 4);

        let flash = &entries["runinfra:glm-5-3-flash"];
        assert_eq!(flash.info.name.as_deref(), Some("GLM 5.3 Flash"));
        assert_eq!(flash.info.input_modalities, vec!["text", "image"]);
        assert_eq!(flash.info.accepts_images, Some(true));
        assert_eq!(
            flash.info.max_request_bytes.map(NonZeroU64::get),
            Some(33_488_896)
        );
        assert!(flash.info.supports_reasoning_effort);
        assert_eq!(flash.info.reasoning_effort, Some(ReasoningEffort::Max));
        assert!(flash.info.notice.is_none());

        let kimi = &entries["runinfra:kimi-k3-1-pro"];
        assert_eq!(kimi.info.context_window.get(), 1_048_576);
        assert_eq!(kimi.info.max_completion_tokens, Some(32_768));
        let paused_notice = kimi.info.notice.as_ref().expect("paused notice");
        assert_eq!(paused_notice.severity, ModelNoticeSeverity::Warning);
        assert_eq!(paused_notice.label.as_deref(), Some("paused"));
        assert!(paused_notice.text.contains("2026-11-30T22:00:00Z"));

        let legacy = &entries["runinfra:legacy-model"];
        assert_eq!(legacy.info.name.as_deref(), Some("Legacy Model"));
        assert_eq!(legacy.info.context_window.get(), 131_072);
        assert_eq!(legacy.info.max_completion_tokens, Some(16_384));
        assert_eq!(legacy.info.input_modalities, vec!["text", "image"]);
        assert_eq!(legacy.info.accepts_images, Some(true));
        assert_eq!(
            legacy.info.reasoning_effort,
            Some(ReasoningEffort::Xhigh),
            "omitted default_reasoning_effort should pick highest listed effort"
        );
        let dep_notice = legacy.info.notice.as_ref().expect("deprecation notice");
        assert_eq!(dep_notice.severity, ModelNoticeSeverity::Warning);
        assert_eq!(dep_notice.label.as_deref(), Some("deprecated"));
        assert!(dep_notice.text.contains("2026-11-01"));
        assert!(dep_notice.text.contains("2026-12-31"));
        assert!(dep_notice.text.contains("glm-5-3"));

        let ornith = &entries["runinfra:ornith-1-5-35b"];
        assert!(
            !ornith.info.supports_reasoning_effort,
            "reasoning_efforts: [\"none\"] must not enable effort controls"
        );
        assert!(ornith.info.reasoning_efforts.is_empty());
        assert_eq!(ornith.info.accepts_images, Some(true));
    }

    #[test]
    fn empty_or_all_filtered_wire_response_falls_back_with_bound_credential() {
        let client = RuninfraModelsClient::with_base_url(RUNINFRA_API_BASE_URL);
        let empty_catalog =
            client.catalog_from_wire(RuninfraModelsResponse { data: Vec::new() }, "catalog-key");
        assert!(!empty_catalog.is_authoritative());
        assert!(client.catalog_matches_api_key(&empty_catalog, Some("catalog-key")));
        assert!(empty_catalog.entries().contains_key("runinfra:glm-5-3"));

        let filtered_catalog = client.catalog_from_wire(
            RuninfraModelsResponse {
                data: vec![RuninfraWireModel {
                    id: "rightnow-writing-1".to_owned(),
                    tool_calling: Some(false),
                    ..RuninfraWireModel::default()
                }],
            },
            "catalog-key",
        );
        assert!(!filtered_catalog.is_authoritative());
        assert!(client.catalog_matches_api_key(&filtered_catalog, Some("catalog-key")));
        assert!(filtered_catalog.entries().contains_key("runinfra:glm-5-3"));
    }

    #[test]
    fn wire_context_and_max_output_win_over_curated() {
        let client = RuninfraModelsClient::with_base_url(RUNINFRA_API_BASE_URL);
        let catalog = client.catalog_from_wire(
            RuninfraModelsResponse {
                data: vec![RuninfraWireModel {
                    id: "glm-5-3".to_owned(),
                    context_window: Some(500_000),
                    max_output_tokens: Some(16_384),
                    max_request_bytes: Some(8_388_608),
                    ..RuninfraWireModel::default()
                }],
            },
            "catalog-key",
        );
        let glm = &catalog.entries()["runinfra:glm-5-3"];
        assert_eq!(glm.info.context_window.get(), 500_000);
        assert_eq!(glm.info.max_completion_tokens, Some(16_384));
        assert_eq!(
            glm.info.max_request_bytes.map(NonZeroU64::get),
            Some(8_388_608)
        );
    }

    #[test]
    fn live_models_payload_uses_published_shape() {
        let wire: RuninfraModelsResponse = serde_json::from_value(serde_json::json!({
            "object": "list",
            "data": [{
                "id": "deepseek-v4-flash",
                "object": "model",
                "owned_by": "runinfra",
                "created": 1785679270,
                "availability": "available",
                "max_request_bytes": 3670016,
                "max_output_tokens": 32768,
                "context_window": 1048576,
                "max_concurrent_requests_per_api_key": 16,
                "max_tokens_per_minute_per_workspace": 4000000
            }]
        }))
        .expect("live RunInfra /models shape");
        let client = RuninfraModelsClient::with_base_url(RUNINFRA_API_BASE_URL);
        let catalog = client.catalog_from_wire(wire, "catalog-key");
        let flash = &catalog.entries()["runinfra:deepseek-v4-flash"];
        assert_eq!(flash.info.name.as_deref(), Some("DeepSeek V4 Flash"));
        assert_eq!(flash.info.context_window.get(), 1_048_576);
        assert_eq!(flash.info.max_completion_tokens, Some(32_768));
        assert_eq!(
            flash.info.max_request_bytes.map(NonZeroU64::get),
            Some(3_670_016)
        );
        assert!(flash.info.supports_reasoning_effort);
        assert_eq!(flash.info.reasoning_effort, Some(ReasoningEffort::Max));
    }

    #[test]
    fn errors_redact_credentials() {
        assert_eq!(
            safe_error_excerpt("invalid runinfra-secret\nretry", "runinfra-secret"),
            "invalid [REDACTED] retry"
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
                "data": [{
                    "id": "glm-5-3-flash",
                    "display_name": "GLM 5.3 Flash",
                    "context_window": 1048576,
                    "max_output_tokens": 65536,
                    "input_modalities": ["text", "image"],
                    "tool_calling": true,
                    "reasoning_efforts": ["low", "high", "max"],
                    "default_reasoning_effort": "max"
                }]
            }))
        }

        let capture = RequestCapture::default();
        let app = Router::new()
            .route("/v1/models", get(models))
            .with_state(capture.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let client = RuninfraModelsClient::with_base_url(format!("http://{address}/v1"));
        let catalog = client
            .query_with_key("test-runinfra-key")
            .await
            .expect("model query");
        assert_eq!(
            capture.0.lock().expect("capture lock").as_deref(),
            Some("Bearer test-runinfra-key")
        );
        assert!(catalog.entries().contains_key("runinfra:glm-5-3-flash"));
        assert!(catalog.is_authoritative());
        assert!(client.catalog_matches_api_key(&catalog, Some("test-runinfra-key")));
    }

    #[tokio::test]
    async fn query_falls_back_when_models_endpoint_unavailable() {
        let client = RuninfraModelsClient::with_base_url("http://127.0.0.1:1/v1");
        let catalog = client.query_with_fallback("test-key").await;
        assert!(!catalog.is_authoritative());
        assert!(client.catalog_matches_api_key(&catalog, Some("test-key")));
        assert!(catalog.entries().contains_key("runinfra:glm-5-3"));
        assert!(catalog.entries().contains_key("runinfra:glm-5-3-flash"));
    }
}
