//! In-memory cache for shell-owned disk settings and provider API-key statuses.
//!
//! Keeping `app/dispatch/` pure means dispatch handlers never perform synchronous
//! filesystem reads (`config.toml` / `auth.json`). Instead:
//! - Dispatch reads only from this in-memory [`DiskSettingsSnapshot`] cache.
//! - Optimistic setters and rollbacks update the cache immediately.
//! - `Effect::RefreshDiskSettingsSnapshot` reloads the snapshot off-thread in
//!   `app/effects/` and feeds `TaskResult::DiskSettingsSnapshotLoaded` back into
//!   dispatch.

use std::collections::BTreeMap;
use std::sync::{LazyLock, Mutex};

use crate::settings::SecretStatus;
use xai_grok_shell::kimi_models::KimiApiEndpoint;
use xai_grok_shell::sampling::types::ModelProvider;
use xai_grok_shell::tools::config::{
    WebSearchSource, WebSearchSourceConfig, WebSearchSourceTarget,
};
use xai_grok_shell::util::config::{LOCAL_FEATURE_FLAG_SPECS, local_feature_flag_default};

/// Snapshot of shell-owned disk config & stored API-key flags hydrated off-thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DiskSettingsSnapshot {
    pub web_search_source: WebSearchSourceConfig,
    pub x_search_enabled: bool,
    pub local_feature_flags: BTreeMap<&'static str, bool>,
    pub kimi_api_key_stored: bool,
    pub kimi_code_api_key_stored: bool,
    pub fireworks_api_key_stored: bool,
    pub deepseek_api_key_stored: bool,
    pub meta_api_key_stored: bool,
    pub opencode_go_api_key_stored: bool,
    pub openrouter_api_key_stored: bool,
    pub wafer_api_key_stored: bool,
    pub zai_api_key_stored: bool,
    pub runinfra_api_key_stored: bool,
    pub gemini_api_key_stored: bool,
    pub perplexity_api_key_stored: bool,
}

impl Default for DiskSettingsSnapshot {
    fn default() -> Self {
        let local_feature_flags = LOCAL_FEATURE_FLAG_SPECS
            .iter()
            .map(|spec| (spec.key, spec.default))
            .collect();
        Self {
            web_search_source: WebSearchSourceConfig::default(),
            x_search_enabled: xai_grok_shell::tools::config::XSearchToolConfig::default().enabled,
            local_feature_flags,
            kimi_api_key_stored: false,
            kimi_code_api_key_stored: false,
            fireworks_api_key_stored: false,
            deepseek_api_key_stored: false,
            meta_api_key_stored: false,
            opencode_go_api_key_stored: false,
            openrouter_api_key_stored: false,
            wafer_api_key_stored: false,
            zai_api_key_stored: false,
            runinfra_api_key_stored: false,
            gemini_api_key_stored: false,
            perplexity_api_key_stored: false,
        }
    }
}

static DISK_SETTINGS_CACHE: LazyLock<Mutex<DiskSettingsSnapshot>> =
    LazyLock::new(|| Mutex::new(DiskSettingsSnapshot::default()));

/// Load a fresh [`DiskSettingsSnapshot`] from disk.
///
/// MUST ONLY be called from `app/effects/` (off the dispatch thread) or tests
/// hydrating state into `TaskResult::DiskSettingsSnapshotLoaded`.
pub(crate) fn load_disk_settings_snapshot_from_disk() -> DiskSettingsSnapshot {
    let grok_home = xai_grok_tools::util::grok_home::grok_home();
    DiskSettingsSnapshot {
        web_search_source: xai_grok_shell::util::config::load_web_search_source_sync(),
        x_search_enabled: xai_grok_shell::util::config::load_x_search_config_sync().enabled,
        local_feature_flags: xai_grok_shell::util::config::load_local_feature_flags_sync(),
        kimi_api_key_stored: xai_grok_shell::auth::kimi_api_key_is_configured(
            &grok_home,
            KimiApiEndpoint::Platform,
        ),
        kimi_code_api_key_stored: xai_grok_shell::auth::kimi_api_key_is_configured(
            &grok_home,
            KimiApiEndpoint::Code,
        ),
        fireworks_api_key_stored: xai_grok_shell::auth::provider_api_key_is_configured(
            &grok_home,
            ModelProvider::Fireworks,
        ),
        deepseek_api_key_stored: xai_grok_shell::auth::provider_api_key_is_configured(
            &grok_home,
            ModelProvider::DeepSeek,
        ),
        meta_api_key_stored: xai_grok_shell::auth::provider_api_key_is_configured(
            &grok_home,
            ModelProvider::Meta,
        ),
        opencode_go_api_key_stored: xai_grok_shell::auth::provider_api_key_is_configured(
            &grok_home,
            ModelProvider::OpenCodeGo,
        ),
        openrouter_api_key_stored: xai_grok_shell::auth::provider_api_key_is_configured(
            &grok_home,
            ModelProvider::OpenRouter,
        ),
        wafer_api_key_stored: xai_grok_shell::auth::provider_api_key_is_configured(
            &grok_home,
            ModelProvider::Wafer,
        ),
        zai_api_key_stored: xai_grok_shell::auth::provider_api_key_is_configured(
            &grok_home,
            ModelProvider::Zai,
        ),
        runinfra_api_key_stored: xai_grok_shell::auth::provider_api_key_is_configured(
            &grok_home,
            ModelProvider::Runinfra,
        ),
        gemini_api_key_stored: xai_grok_shell::auth::provider_api_key_is_configured(
            &grok_home,
            ModelProvider::Gemini,
        ),
        perplexity_api_key_stored: xai_grok_shell::auth::perplexity_api_key_is_configured(
            &grok_home,
        ),
    }
}

pub(crate) fn apply_disk_settings_snapshot(snapshot: DiskSettingsSnapshot) {
    *DISK_SETTINGS_CACHE.lock().expect("disk settings cache") = snapshot;
}

pub(crate) fn cached_web_search_source() -> WebSearchSourceConfig {
    DISK_SETTINGS_CACHE
        .lock()
        .expect("disk settings cache")
        .web_search_source
        .clone()
}

pub(crate) fn cached_x_search_enabled() -> bool {
    DISK_SETTINGS_CACHE
        .lock()
        .expect("disk settings cache")
        .x_search_enabled
}

pub(crate) fn cached_local_feature_flags() -> BTreeMap<&'static str, bool> {
    DISK_SETTINGS_CACHE
        .lock()
        .expect("disk settings cache")
        .local_feature_flags
        .clone()
}

pub(crate) fn set_cached_web_search_source(
    target: WebSearchSourceTarget,
    new_source: Option<WebSearchSource>,
) -> WebSearchSource {
    let mut cache = DISK_SETTINGS_CACHE.lock().expect("disk settings cache");
    let prev = cache.web_search_source.source_for(target);
    let slot = match target {
        WebSearchSourceTarget::Xai => &mut cache.web_search_source.xai,
        WebSearchSourceTarget::Codex => &mut cache.web_search_source.codex,
        WebSearchSourceTarget::KimiPlatform => &mut cache.web_search_source.kimi_platform,
        WebSearchSourceTarget::KimiCode => &mut cache.web_search_source.kimi_code,
        WebSearchSourceTarget::Fireworks => &mut cache.web_search_source.fireworks,
        WebSearchSourceTarget::DeepSeek => &mut cache.web_search_source.deepseek,
        WebSearchSourceTarget::Meta => &mut cache.web_search_source.meta,
        WebSearchSourceTarget::Wafer => &mut cache.web_search_source.wafer,
        WebSearchSourceTarget::Zai => &mut cache.web_search_source.zai,
        WebSearchSourceTarget::Runinfra => &mut cache.web_search_source.runinfra,
        WebSearchSourceTarget::Gemini => &mut cache.web_search_source.gemini,
        WebSearchSourceTarget::OpenCodeGo => &mut cache.web_search_source.opencode_go,
        WebSearchSourceTarget::OpenRouter => &mut cache.web_search_source.openrouter,
        WebSearchSourceTarget::Custom => &mut cache.web_search_source.custom,
    };
    *slot = new_source;
    prev
}

pub(crate) fn set_cached_x_search_enabled(enabled: bool) -> bool {
    let mut cache = DISK_SETTINGS_CACHE.lock().expect("disk settings cache");
    std::mem::replace(&mut cache.x_search_enabled, enabled)
}

pub(crate) fn set_cached_local_feature_flag(key: &'static str, enabled: bool) -> Option<bool> {
    let default = local_feature_flag_default(key)?;
    let mut cache = DISK_SETTINGS_CACHE.lock().expect("disk settings cache");
    let prev = cache
        .local_feature_flags
        .insert(key, enabled)
        .unwrap_or(default);
    Some(prev)
}

pub(crate) fn cached_provider_api_key_stored(provider: ModelProvider) -> bool {
    let cache = DISK_SETTINGS_CACHE.lock().expect("disk settings cache");
    match provider {
        ModelProvider::Fireworks => cache.fireworks_api_key_stored,
        ModelProvider::DeepSeek => cache.deepseek_api_key_stored,
        ModelProvider::Meta => cache.meta_api_key_stored,
        ModelProvider::OpenCodeGo => cache.opencode_go_api_key_stored,
        ModelProvider::OpenRouter => cache.openrouter_api_key_stored,
        ModelProvider::Wafer => cache.wafer_api_key_stored,
        ModelProvider::Zai => cache.zai_api_key_stored,
        ModelProvider::Runinfra => cache.runinfra_api_key_stored,
        ModelProvider::Gemini => cache.gemini_api_key_stored,
        _ => false,
    }
}

pub(crate) fn set_cached_provider_api_key_stored(provider: ModelProvider, stored: bool) {
    let mut cache = DISK_SETTINGS_CACHE.lock().expect("disk settings cache");
    match provider {
        ModelProvider::Fireworks => cache.fireworks_api_key_stored = stored,
        ModelProvider::DeepSeek => cache.deepseek_api_key_stored = stored,
        ModelProvider::Meta => cache.meta_api_key_stored = stored,
        ModelProvider::OpenCodeGo => cache.opencode_go_api_key_stored = stored,
        ModelProvider::OpenRouter => cache.openrouter_api_key_stored = stored,
        ModelProvider::Wafer => cache.wafer_api_key_stored = stored,
        ModelProvider::Zai => cache.zai_api_key_stored = stored,
        ModelProvider::Runinfra => cache.runinfra_api_key_stored = stored,
        ModelProvider::Gemini => cache.gemini_api_key_stored = stored,
        _ => {}
    }
}

pub(crate) fn cached_kimi_api_key_stored(endpoint: KimiApiEndpoint) -> bool {
    let cache = DISK_SETTINGS_CACHE.lock().expect("disk settings cache");
    match endpoint {
        KimiApiEndpoint::Platform => cache.kimi_api_key_stored,
        KimiApiEndpoint::Code => cache.kimi_code_api_key_stored,
    }
}

pub(crate) fn set_cached_kimi_api_key_stored(endpoint: KimiApiEndpoint, stored: bool) {
    let mut cache = DISK_SETTINGS_CACHE.lock().expect("disk settings cache");
    match endpoint {
        KimiApiEndpoint::Platform => cache.kimi_api_key_stored = stored,
        KimiApiEndpoint::Code => cache.kimi_code_api_key_stored = stored,
    }
}

pub(crate) fn cached_perplexity_api_key_status() -> SecretStatus {
    if DISK_SETTINGS_CACHE
        .lock()
        .expect("disk settings cache")
        .perplexity_api_key_stored
    {
        SecretStatus::Stored
    } else {
        SecretStatus::Missing
    }
}

pub(crate) fn set_cached_perplexity_api_key_stored(stored: bool) {
    DISK_SETTINGS_CACHE
        .lock()
        .expect("disk settings cache")
        .perplexity_api_key_stored = stored;
}
