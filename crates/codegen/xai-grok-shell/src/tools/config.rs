use crate::models;
use serde::{Deserialize, Serialize};
use xai_grok_sampler::SamplerConfig;
use xai_grok_tools::implementations::grok_build;
use xai_grok_tools::registry::types::ToolConfig;

/// Production grok-build foreground command-timeout ceiling (seconds). The
/// tool-server binary defaults to a 5-minute foreground ceiling
/// (`DEFAULT_MAX_TIMEOUT_MS`); production opts *up* to 10h by sending this
/// explicitly (overridable via config.toml). Bounds only foreground commands —
/// background tasks are always unbounded.
pub const PRODUCTION_MAX_TIMEOUT_SECS: f64 = 36_000.0; // 10 hours

/// User configurable settings for the built-in bash tool (`[toolset.bash]`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct BashToolConfig {
    pub timeout_secs: Option<f64>,
    /// Foreground ceiling for model-provided command timeouts (seconds). When
    /// `None`, `to_bash_params_json` emits the production default
    /// ([`PRODUCTION_MAX_TIMEOUT_SECS`], 10h), opting up from the tool-server
    /// binary's 5-minute built-in default. Set it lower to cap foreground
    /// commands further. Bounds foreground only; background tasks are always
    /// unbounded. Tools run in-process so this is always honored — no server
    /// version gate needed.
    pub max_timeout_secs: Option<f64>,
    pub output_byte_limit: Option<usize>,
    pub cmd_prefix: Option<String>,
    /// Whether to auto-background a command when it times out (default: `true`).
    pub auto_background_on_timeout: Option<bool>,
    /// Max FG block before auto-bg when `auto_background_on_timeout` is on
    /// (milliseconds). `None` → server default 15s; `Some(0)` → no short budget
    /// (auto-bg only at model/default timeout).
    pub foreground_block_budget_ms: Option<u64>,
    /// Whether to allow a background `&` operator in foreground commands
    /// (default: `true`). Resolution: config.toml (this) > remote settings > `true`.
    pub allow_background_operator: Option<bool>,
    pub login_shell_capture: Option<bool>,
}

impl BashToolConfig {
    /// Build the JSON params map for the bash tool.
    ///
    /// `remote_auto_bg` is the remote settings fallback for `auto_background_on_timeout`
    /// and `remote_allow_background_operator` for `allow_background_operator`.
    /// Resolution: local config.toml > remote fallback > `true`.
    pub(crate) fn to_bash_params_json(
        &self,
        remote_auto_bg: Option<bool>,
        remote_allow_background_operator: Option<bool>,
    ) -> serde_json::Map<String, serde_json::Value> {
        let mut map = serde_json::Map::new();
        if let Some(t) = self.timeout_secs {
            map.insert("timeout_secs".into(), t.into());
        }
        // The tool-server binary defaults the foreground ceiling to 5 min;
        // production grok-build opts up to 10h by sending it explicitly
        // (overridable via config.toml). Foreground-only; background stays unbounded.
        let max_timeout_secs = self.max_timeout_secs.unwrap_or(PRODUCTION_MAX_TIMEOUT_SECS);
        map.insert("max_timeout_secs".into(), max_timeout_secs.into());
        if let Some(limit) = self.output_byte_limit {
            map.insert("output_byte_limit".into(), limit.into());
        }
        if let Some(ref p) = self.cmd_prefix {
            map.insert("cmd_prefix".into(), p.clone().into());
        }
        let auto_bg = self
            .auto_background_on_timeout
            .or(remote_auto_bg)
            .unwrap_or(true);
        map.insert("auto_background_on_timeout".into(), auto_bg.into());
        if let Some(ms) = self.foreground_block_budget_ms {
            map.insert("foreground_block_budget_ms".into(), ms.into());
        }
        let allow_bg_op = self
            .allow_background_operator
            .or(remote_allow_background_operator)
            .unwrap_or(true);
        map.insert("allow_background_operator".into(), allow_bg_op.into());
        map
    }
}

/// User configurable settings for the ask_user_question tool
/// (`[toolset.ask_user_question]`).
///
/// Consumed out-of-band by
/// `crate::util::config::resolve_ask_user_question_params_from_disk`, which
/// reads the raw config layers so the documented precedence (requirements >
/// env > user > managed > remote) holds — this struct exists so the keys are
/// recognized in `config.toml` and round-trip through `AgentConfig`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AskUserQuestionToolConfig {
    /// Whether the questionnaire timeout is armed (default: `true`).
    /// `false` waits forever for answers.
    pub timeout_enabled: Option<bool>,
    /// Wait budget in seconds when the timer is armed (positive integer;
    /// default: 1800 / 30 minutes).
    pub timeout_secs: Option<u64>,
}

/// User configurable settings for the web_fetch tool (`[toolset.web_fetch]`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct WebFetchToolConfig {
    /// Egress proxy endpoint. When set, all HTTP requests are routed through
    /// this URL. Resolution: TOML > `GROK_WEB_FETCH_PROXY` env > remote settings > None.
    pub proxy_endpoint: Option<String>,
    /// Domains the tool is allowed to fetch. When set, overrides the built-in
    /// default allowlist. An explicit empty list blocks all fetches.
    /// Resolution: TOML > remote settings > built-in defaults.
    pub allowed_domains: Option<Vec<String>>,
    /// Allow fetches to explicit loopback hosts only (`localhost` / `127.0.0.0/8`
    /// / `::1`). Private and metadata ranges stay blocked. Default off.
    /// Resolution: TOML > `GROK_WEB_FETCH_ALLOW_LOCAL` env > false.
    pub allow_local: Option<bool>,
}

impl WebFetchToolConfig {
    /// Resolve `WebFetchParams` by merging TOML > env > remote settings layers.
    ///
    /// `remote_proxy` and `remote_domains` are the remote settings fallback values
    /// from `RemoteSettings`. `context_window` comes from the session's
    /// SamplingConfig (model-provided).
    pub(crate) fn resolve_params(
        &self,
        remote_proxy: Option<&str>,
        remote_domains: Option<&[String]>,
        context_window_tokens: Option<u64>,
    ) -> xai_grok_tools::implementations::grok_build::web_fetch::WebFetchParams {
        use crate::agent::config::env_string;

        let proxy_endpoint = self
            .proxy_endpoint
            .as_ref()
            .cloned()
            .or_else(|| env_string("GROK_WEB_FETCH_PROXY"))
            .or_else(|| remote_proxy.map(|s| s.to_owned()));

        let allowed_domains = self
            .allowed_domains
            .as_ref()
            .cloned()
            .or_else(|| remote_domains.map(|d| d.to_vec()));

        let allow_local = self
            .allow_local
            .or_else(|| xai_grok_config::env_bool("GROK_WEB_FETCH_ALLOW_LOCAL"));

        xai_grok_tools::implementations::grok_build::web_fetch::WebFetchParams {
            proxy_endpoint,
            allowed_domains,
            context_window_tokens,
            allow_local,
            ..Default::default()
        }
    }
}

/// Top-level toolset configuration for the shell layer.
///
/// This is the *shell-side* config that holds sampling-level settings
/// (e.g., web search API key from the sampling client). It is distinct
/// from `xai_grok_tools::registry::types::ToolsetConfig` which holds
/// tool-implementation-level config (bash limits, web search mode).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ShellToolsetConfig {
    pub bash: BashToolConfig,
    /// Runtime-only sampler configuration. This is resolved from the active
    /// model and credentials and must never be written to config.toml.
    #[serde(skip)]
    pub web_search: SamplerConfig,
    /// Opt-in Perplexity fallback for providers without native web search.
    #[serde(default)]
    pub perplexity_web_search: PerplexityWebSearchToolConfig,
    /// Per-provider web search source selection (`[toolset.web_search_source]`).
    #[serde(default)]
    pub web_search_source: WebSearchSourceConfig,
    /// Client-executed X search toggle (`[toolset.x_search]`).
    #[serde(default)]
    pub x_search: XSearchToolConfig,
    /// Web fetch tool parameters (`[toolset.web_fetch]`).
    #[serde(default)]
    pub web_fetch: WebFetchToolConfig,
    /// Ask-user-question tool parameters (`[toolset.ask_user_question]`).
    #[serde(default)]
    pub ask_user_question: AskUserQuestionToolConfig,
    /// Which file-operation toolset to use: `"standard"` (default) or `"hashline"`.
    #[serde(default)]
    pub file_toolset: FileToolset,
    /// Hashline scheme parameters. Only used when `file_toolset = "hashline"`.
    #[serde(default)]
    pub hashline: HashlineSchemeConfig,
}

impl Default for ShellToolsetConfig {
    fn default() -> Self {
        Self::new(None, None)
    }
}

/// Web-search-specific sampling overrides applied on top of a base `SamplerConfig`.
pub(crate) fn web_search_sampling_config(base: SamplerConfig) -> SamplerConfig {
    let model = if base.model.is_empty() {
        models::default_web_search_model().to_string()
    } else {
        base.model.clone()
    };
    SamplerConfig {
        model,
        max_completion_tokens: Some(8192),
        temperature: Some(0.1),
        top_p: Some(0.95),
        force_http1: false,
        max_retries: None,
        ..base
    }
}

impl ShellToolsetConfig {
    /// Optionally layers sampling credentials onto the web search config.
    pub fn new(base: Option<Self>, sampling_config: Option<SamplerConfig>) -> Self {
        let default_base = SamplerConfig {
            api_key: None,
            base_url: "https://api.x.ai/v1".to_string(),
            model: String::new(),
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            api_backend: Default::default(),
            provider: Default::default(),
            auth_scheme: Default::default(),
            extra_headers: indexmap::IndexMap::new(),
            query_params: indexmap::IndexMap::new(),
            env_http_headers: indexmap::IndexMap::new(),
            context_window: 256_000,
            max_request_bytes: None,
            client_version: None,
            reasoning_effort: None,
            service_tier: None,
            reasoning_summary: None,
            force_http1: false,
            max_retries: None,
            stream_tool_calls: false,
            idle_timeout_secs: None,
            client_identifier: None,
            deployment_id: None,
            user_id: None,
            origin_client: None,
            // Default base for the in-process web-search tool config.
            // Real `SamplerConfig`s (e.g. from `sampling_config_for_model`)
            // overwrite this entire struct via the `..base` pattern in
            // `web_search_sampling_config`, so leaving the callback
            // `None` here is fine -- it is only the placeholder for the
            // "no base provided" path. The live attribution
            // wiring lives at the production SamplerConfig sites in
            // agent/config.rs and acp_session.rs.
            attribution_callback: None,
            bearer_resolver: None,
            supports_backend_search: false,
            supports_standalone_web_search: false,
            codex_multi_agent_v2: false,
            codex_model: Default::default(),
            use_responses_lite: false,
            experimental_supported_tools: Vec::new(),
            codex_permissions: None,
            compactions_remaining: None,
            compaction_at_tokens: None,
            doom_loop_recovery: None,
            header_injector: None,
        };
        let mut toolset = base.unwrap_or_else(|| Self {
            bash: BashToolConfig::default(),
            web_search: web_search_sampling_config(default_base),
            perplexity_web_search: PerplexityWebSearchToolConfig::default(),
            web_search_source: WebSearchSourceConfig::default(),
            x_search: XSearchToolConfig::default(),
            web_fetch: WebFetchToolConfig::default(),
            ask_user_question: AskUserQuestionToolConfig::default(),
            file_toolset: FileToolset::default(),
            hashline: HashlineSchemeConfig::default(),
        });
        if let Some(sc) = sampling_config {
            toolset.web_search = web_search_sampling_config(sc);
        }
        toolset
    }

    /// Resolve the effective file toolset. Local config takes precedence;
    /// remote `/v1/settings` is used as fallback when local is the default.
    pub(crate) fn resolve_file_toolset(
        &self,
        remote: Option<&crate::util::config::RemoteSettings>,
    ) -> FileToolset {
        if self.file_toolset != FileToolset::Standard {
            return self.file_toolset;
        }
        if let Some(remote) = remote
            && remote.file_toolset.as_deref() == Some("hashline")
        {
            return FileToolset::Hashline;
        }
        self.file_toolset
    }
}

/// Persisted configuration for the Perplexity-backed local web search tool.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PerplexityWebSearchToolConfig {
    pub enabled: bool,
}

/// Which backend powers the model-visible web search for one provider target.
///
/// `Native` means the provider's own server-side search declaration (OpenAI
/// native web search for Codex; for xAI, "native" and `Xai` are the same
/// thing). `Xai` is the client-executed `web_search` tool backed by the xAI
/// Responses API — it is NOT a provider-server tool, so it can be handed to
/// any model. `Perplexity` is the client tool backed by the Perplexity
/// Search API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WebSearchSource {
    Native,
    Xai,
    Perplexity,
}

impl WebSearchSource {
    /// Canonical config string (`native` / `xai` / `perplexity`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Xai => "xai",
            Self::Perplexity => "perplexity",
        }
    }

    /// Parse the canonical config string; `None` for unknown values.
    pub fn from_str_opt(value: &str) -> Option<Self> {
        match value {
            "native" => Some(Self::Native),
            "xai" => Some(Self::Xai),
            "perplexity" => Some(Self::Perplexity),
            _ => None,
        }
    }
}

/// A provider, split by Kimi service, as a web-search-source target.
///
/// Kimi Platform and Kimi Code are one `ModelProvider` but distinct services
/// with separate credentials, so they get independent source selections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WebSearchSourceTarget {
    Xai,
    Codex,
    KimiPlatform,
    KimiCode,
    Fireworks,
    DeepSeek,
    Meta,
    Wafer,
    Zai,
    Runinfra,
    Gemini,
    OpenCodeGo,
    OpenRouter,
    /// A user-supplied server address. Kept as its own target so a BYO
    /// endpoint can select a search source without borrowing another
    /// provider's setting.
    Custom,
}

impl WebSearchSourceTarget {
    /// Resolve the target for an active provider + Kimi endpoint.
    pub fn for_provider(
        provider: xai_grok_sampling_types::ModelProvider,
        kimi_endpoint: crate::kimi_models::KimiApiEndpoint,
    ) -> Self {
        use xai_grok_sampling_types::ModelProvider;
        match provider {
            ModelProvider::Xai => Self::Xai,
            ModelProvider::Codex => Self::Codex,
            ModelProvider::Kimi => match kimi_endpoint {
                crate::kimi_models::KimiApiEndpoint::Platform => Self::KimiPlatform,
                crate::kimi_models::KimiApiEndpoint::Code => Self::KimiCode,
            },
            ModelProvider::Fireworks => Self::Fireworks,
            ModelProvider::DeepSeek => Self::DeepSeek,
            ModelProvider::Meta => Self::Meta,
            ModelProvider::Wafer => Self::Wafer,
            ModelProvider::Zai => Self::Zai,
            ModelProvider::Runinfra => Self::Runinfra,
            ModelProvider::Gemini => Self::Gemini,
            ModelProvider::OpenCodeGo => Self::OpenCodeGo,
            ModelProvider::OpenRouter => Self::OpenRouter,
            ModelProvider::Custom => Self::Custom,
        }
    }
}

/// Persisted per-provider web search source selection
/// (`[toolset.web_search_source]`). `None` fields use the per-target
/// default from [`WebSearchSourceConfig::default_for`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct WebSearchSourceConfig {
    pub xai: Option<WebSearchSource>,
    pub codex: Option<WebSearchSource>,
    pub kimi_platform: Option<WebSearchSource>,
    pub kimi_code: Option<WebSearchSource>,
    pub fireworks: Option<WebSearchSource>,
    pub deepseek: Option<WebSearchSource>,
    pub meta: Option<WebSearchSource>,
    pub wafer: Option<WebSearchSource>,
    pub zai: Option<WebSearchSource>,
    pub runinfra: Option<WebSearchSource>,
    pub gemini: Option<WebSearchSource>,
    pub opencode_go: Option<WebSearchSource>,
    pub openrouter: Option<WebSearchSource>,
    #[serde(default)]
    pub custom: Option<WebSearchSource>,
}

impl WebSearchSourceConfig {
    /// The explicit selection for `target`, if the user has set one.
    pub fn explicit_for(&self, target: WebSearchSourceTarget) -> Option<WebSearchSource> {
        match target {
            WebSearchSourceTarget::Xai => self.xai,
            WebSearchSourceTarget::Codex => self.codex,
            WebSearchSourceTarget::KimiPlatform => self.kimi_platform,
            WebSearchSourceTarget::KimiCode => self.kimi_code,
            WebSearchSourceTarget::Fireworks => self.fireworks,
            WebSearchSourceTarget::DeepSeek => self.deepseek,
            WebSearchSourceTarget::Meta => self.meta,
            WebSearchSourceTarget::Wafer => self.wafer,
            WebSearchSourceTarget::Zai => self.zai,
            WebSearchSourceTarget::Runinfra => self.runinfra,
            WebSearchSourceTarget::Gemini => self.gemini,
            WebSearchSourceTarget::OpenCodeGo => self.opencode_go,
            WebSearchSourceTarget::OpenRouter => self.openrouter,
            WebSearchSourceTarget::Custom => self.custom,
        }
    }

    /// The default source for `target` when nothing is selected: providers
    /// with a hosted search dialect keep native search, while others use
    /// xAI web search.
    pub fn default_for(target: WebSearchSourceTarget) -> WebSearchSource {
        match target {
            WebSearchSourceTarget::Codex
            | WebSearchSourceTarget::Meta
            | WebSearchSourceTarget::DeepSeek
            | WebSearchSourceTarget::Gemini
            | WebSearchSourceTarget::OpenRouter => WebSearchSource::Native,
            WebSearchSourceTarget::Xai
            | WebSearchSourceTarget::KimiPlatform
            | WebSearchSourceTarget::KimiCode
            | WebSearchSourceTarget::Fireworks
            | WebSearchSourceTarget::Wafer
            | WebSearchSourceTarget::Zai
            | WebSearchSourceTarget::Runinfra
            | WebSearchSourceTarget::OpenCodeGo
            | WebSearchSourceTarget::Custom => WebSearchSource::Xai,
        }
    }

    /// Effective source for `target` (explicit selection or default).
    pub fn source_for(&self, target: WebSearchSourceTarget) -> WebSearchSource {
        self.explicit_for(target)
            .unwrap_or_else(|| Self::default_for(target))
    }

    /// Set the selection for `target` (used by the settings writers).
    pub fn set_for(&mut self, target: WebSearchSourceTarget, source: Option<WebSearchSource>) {
        match target {
            WebSearchSourceTarget::Xai => self.xai = source,
            WebSearchSourceTarget::Codex => self.codex = source,
            WebSearchSourceTarget::KimiPlatform => self.kimi_platform = source,
            WebSearchSourceTarget::KimiCode => self.kimi_code = source,
            WebSearchSourceTarget::Fireworks => self.fireworks = source,
            WebSearchSourceTarget::DeepSeek => self.deepseek = source,
            WebSearchSourceTarget::Meta => self.meta = source,
            WebSearchSourceTarget::Wafer => self.wafer = source,
            WebSearchSourceTarget::Zai => self.zai = source,
            WebSearchSourceTarget::Runinfra => self.runinfra = source,
            WebSearchSourceTarget::Gemini => self.gemini = source,
            WebSearchSourceTarget::OpenCodeGo => self.opencode_go = source,
            WebSearchSourceTarget::OpenRouter => self.openrouter = source,
            WebSearchSourceTarget::Custom => self.custom = source,
        }
    }
}

/// Persisted configuration for the client-executed X search tool
/// (`[toolset.x_search]`). Enabled by default; the tool is only registered
/// when xAI credentials resolve, since it is backed by the xAI API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct XSearchToolConfig {
    pub enabled: bool,
}

impl Default for XSearchToolConfig {
    fn default() -> Self {
        Self { enabled: true }
    }
}

/// Candidate web-search backends plus the selection inputs needed to resolve
/// the effective backend for any provider.
///
/// The xAI-backed client `web_search` tool is not a provider-server tool, so
/// it can serve any model; which backend a session actually gets is decided
/// per provider by [`Self::resolved_config_for`] using the persisted
/// `[toolset.web_search_source]` selection.
#[derive(Clone)]
pub struct WebSearchCandidates {
    /// Master web-search enablement. Native standalone search must not bypass
    /// the process/session-level disable switch.
    pub enabled: bool,
    /// xAI Responses-backed client config (`Disabled` when no xAI
    /// credentials resolve).
    pub xai: xai_grok_tools::implementations::web_search::WebSearchConfig,
    /// Perplexity-backed client config (`None` when no API key is stored).
    pub perplexity: Option<xai_grok_tools::implementations::web_search::WebSearchConfig>,
    /// Persisted per-provider source selection.
    pub source: WebSearchSourceConfig,
    /// Legacy `[toolset.perplexity_web_search].enabled` toggle — kept as a
    /// Kimi-default alias so existing configs behave unchanged.
    pub legacy_perplexity_enabled: bool,
    /// Active Kimi service, for target resolution.
    pub kimi_endpoint: crate::kimi_models::KimiApiEndpoint,
    /// The xAI candidate came from the implicit default web-search model
    /// (nothing user-configured). Preserves the legacy rule that the
    /// implicit xAI declaration does not ride along to Codex unless the
    /// user opted in.
    pub implicit_xai_default: bool,
}

impl WebSearchCandidates {
    /// All-disabled candidates (master `disable_web_search`, or tests).
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            xai: xai_grok_tools::implementations::web_search::WebSearchConfig::Disabled,
            perplexity: None,
            source: WebSearchSourceConfig::default(),
            legacy_perplexity_enabled: false,
            kimi_endpoint: crate::kimi_models::KimiApiEndpoint::default(),
            implicit_xai_default: false,
        }
    }

    /// The effective source for `target`, folding in the legacy Perplexity
    /// toggle (Kimi default) and the legacy explicit-web-search-model rule
    /// (an explicitly configured xAI model used to opt Codex in).
    ///
    /// Callers that know the current model's hosted-search capability should
    /// prefer [`Self::effective_source_for_model`].
    pub fn effective_source_for(&self, target: WebSearchSourceTarget) -> WebSearchSource {
        self.effective_source_for_model(target, true)
    }

    /// Like [`Self::effective_source_for`], but Native without hosted search
    /// falls back to the xAI client tool when that candidate is available.
    /// DeepSeek V4 Pro and Gemini Chat Completions are the canonical cases:
    /// Native would otherwise mean no hosted tools and no client search.
    pub fn effective_source_for_model(
        &self,
        target: WebSearchSourceTarget,
        supports_backend_search: bool,
    ) -> WebSearchSource {
        let source = if let Some(explicit) = self.source.explicit_for(target) {
            explicit
        } else {
            match target {
                WebSearchSourceTarget::KimiPlatform | WebSearchSourceTarget::KimiCode => {
                    if self.legacy_perplexity_enabled && self.perplexity.is_some() {
                        WebSearchSource::Perplexity
                    } else {
                        WebSearchSource::Xai
                    }
                }
                WebSearchSourceTarget::Codex => {
                    if !self.implicit_xai_default && self.xai_available() {
                        WebSearchSource::Xai
                    } else {
                        WebSearchSource::Native
                    }
                }
                WebSearchSourceTarget::Meta
                | WebSearchSourceTarget::DeepSeek
                | WebSearchSourceTarget::Gemini
                | WebSearchSourceTarget::OpenRouter => WebSearchSource::Native,
                // The legacy Perplexity toggle is a Kimi-only alias; Fireworks
                // requires an explicit Perplexity selection.
                WebSearchSourceTarget::Xai
                | WebSearchSourceTarget::Fireworks
                | WebSearchSourceTarget::Wafer
                | WebSearchSourceTarget::Zai
                | WebSearchSourceTarget::Runinfra
                | WebSearchSourceTarget::OpenCodeGo
                | WebSearchSourceTarget::Custom => WebSearchSource::Xai,
            }
        };
        if source == WebSearchSource::Native && !supports_backend_search && self.xai_available() {
            WebSearchSource::Xai
        } else {
            source
        }
    }

    fn xai_available(&self) -> bool {
        !matches!(
            self.xai,
            xai_grok_tools::implementations::web_search::WebSearchConfig::Disabled
        )
    }

    /// Resolve the client `web_search` backend a session on `provider`
    /// should register. `Disabled` means no client search tool (the
    /// provider's native declaration, if any, still applies).
    ///
    /// Assumes the selected model can host Native search. Use
    /// [`Self::resolved_config_for_model`] when the catalog flag is known.
    pub fn resolved_config_for(
        &self,
        provider: xai_grok_sampling_types::ModelProvider,
    ) -> xai_grok_tools::implementations::web_search::WebSearchConfig {
        self.resolved_config_for_model(provider, true)
    }

    /// Like [`Self::resolved_config_for`], using the current model's
    /// `supports_backend_search` flag so Native-without-hosted-search can
    /// fall back to the xAI client tool.
    pub fn resolved_config_for_model(
        &self,
        provider: xai_grok_sampling_types::ModelProvider,
        supports_backend_search: bool,
    ) -> xai_grok_tools::implementations::web_search::WebSearchConfig {
        use xai_grok_sampling_types::ModelProvider;
        use xai_grok_tools::implementations::web_search::WebSearchConfig;
        let target = WebSearchSourceTarget::for_provider(provider, self.kimi_endpoint);
        match self.effective_source_for_model(target, supports_backend_search) {
            WebSearchSource::Native => match provider {
                // Native hosted search is a server-side declaration, not a
                // client tool. Providers without it still resolve disabled.
                ModelProvider::Codex
                | ModelProvider::Meta
                | ModelProvider::Kimi
                | ModelProvider::Fireworks
                | ModelProvider::DeepSeek
                | ModelProvider::Wafer
                | ModelProvider::Zai
                | ModelProvider::Runinfra
                | ModelProvider::Gemini
                | ModelProvider::OpenCodeGo
                | ModelProvider::OpenRouter
                // A user endpoint never declares hosted search; the client
                // tool is the only source it can use.
                | ModelProvider::Custom => WebSearchConfig::Disabled,
                // For xAI, "native" and the xAI client tool are the same
                // service — keep the client declaration as today.
                ModelProvider::Xai => self.xai.clone(),
            },
            WebSearchSource::Xai => {
                if self.xai_available() {
                    self.xai.clone()
                } else {
                    WebSearchConfig::Disabled
                }
            }
            WebSearchSource::Perplexity => {
                self.perplexity.clone().unwrap_or(WebSearchConfig::Disabled)
            }
        }
    }

    /// Whether a provider's native hosted web-search declaration should be
    /// suppressed: an alternative source was selected AND actually resolved.
    /// If the chosen source is unavailable (missing credentials), the native
    /// declaration stays so the model keeps some search capability.
    pub fn native_hosted_web_search_suppressed(
        &self,
        provider: xai_grok_sampling_types::ModelProvider,
    ) -> bool {
        self.native_hosted_web_search_suppressed_for_model(provider, true)
    }

    pub fn native_hosted_web_search_suppressed_for_model(
        &self,
        provider: xai_grok_sampling_types::ModelProvider,
        supports_backend_search: bool,
    ) -> bool {
        matches!(
            provider,
            xai_grok_sampling_types::ModelProvider::Codex
                | xai_grok_sampling_types::ModelProvider::DeepSeek
                | xai_grok_sampling_types::ModelProvider::Meta
                | xai_grok_sampling_types::ModelProvider::Gemini
                | xai_grok_sampling_types::ModelProvider::OpenRouter
        ) && !matches!(
            self.resolved_config_for_model(provider, supports_backend_search),
            xai_grok_tools::implementations::web_search::WebSearchConfig::Disabled
        )
    }
}

impl std::fmt::Debug for WebSearchCandidates {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WebSearchCandidates")
            .field("enabled", &self.enabled)
            .field("xai_available", &self.xai_available())
            .field("perplexity_available", &self.perplexity.is_some())
            .field("source", &self.source)
            .field("legacy_perplexity_enabled", &self.legacy_perplexity_enabled)
            .field("kimi_endpoint", &self.kimi_endpoint)
            .field("implicit_xai_default", &self.implicit_xai_default)
            .finish()
    }
}

// ---------------------------------------------------------------------------
// File toolset selection
// ---------------------------------------------------------------------------

/// Configuration for hashline anchor scheme parameters.
///
/// Configurable in `config.toml` under `[toolset.hashline]`:
/// ```toml
/// [toolset]
/// file_toolset = "hashline"
///
/// [toolset.hashline]
/// scheme = "chunk"       # "chunk" (default) or "content_only"
/// hash_len = 3           # anchor hash length (1-4, default 3)
/// chunk_size = 8         # chunk size for chunk scheme (default 8)
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct HashlineSchemeConfig {
    /// Active scheme: `"chunk"` (default) or `"content_only"`.
    pub scheme: String,
    /// Anchor hash length in characters (1-4).
    pub hash_len: usize,
    /// Chunk size for the chunk scheme.
    pub chunk_size: usize,
}

impl Default for HashlineSchemeConfig {
    fn default() -> Self {
        Self {
            scheme: "chunk".to_owned(),
            hash_len: 3,
            chunk_size: 8,
        }
    }
}

impl HashlineSchemeConfig {
    /// Validate the config. Returns an error message if invalid.
    pub fn validate(&self) -> Result<(), String> {
        match self.scheme.as_str() {
            "chunk" | "content_only" => {}
            other => {
                return Err(format!(
                    "unknown hashline scheme \"{other}\": expected \"chunk\" or \"content_only\""
                ));
            }
        }
        if self.hash_len == 0 || self.hash_len > 4 {
            return Err(format!(
                "hashline hash_len must be 1..=4, got {}",
                self.hash_len
            ));
        }
        if self.scheme == "chunk" && self.chunk_size == 0 {
            return Err("hashline chunk_size must be > 0".to_owned());
        }
        Ok(())
    }
}

/// Which set of read/edit/search tools to use for file operations.
///
/// Selects between the standard `GrokBuild` toolset (`read_file`,
/// `search_replace`, `grep`) and the anchor-based `GrokBuildHashline`
/// toolset (`hashline_read`, `hashline_edit`, `hashline_grep`).
/// The two are mutually exclusive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileToolset {
    /// Standard toolset: read_file, search_replace, grep.
    #[default]
    Standard,
    /// Hashline toolset: hashline_read, hashline_edit, hashline_grep.
    Hashline,
}

impl FileToolset {
    /// Return the `ToolConfig` entries for the read/edit/search tools
    /// belonging to this toolset. For hashline, the scheme params are
    /// threaded into each tool's params.
    /// Returns an error if hashline config is invalid (upfront validation).
    pub fn tool_configs(
        self,
        hashline_config: &HashlineSchemeConfig,
    ) -> Result<Vec<ToolConfig>, String> {
        match self {
            Self::Standard => Ok(vec![
                ToolConfig::for_tool::<grok_build::ReadFileTool>(),
                ToolConfig::for_tool::<grok_build::SearchReplaceTool>(),
                ToolConfig::for_tool::<grok_build::GrepTool>(),
            ]),
            Self::Hashline => {
                hashline_config.validate()?;
                let params_json = serde_json::json!({
                    "scheme": hashline_config.scheme,
                    "hash_len": hashline_config.hash_len,
                    "chunk_size": hashline_config.chunk_size,
                });
                let params_map = match params_json {
                    serde_json::Value::Object(m) => Some(m),
                    _ => None,
                };
                Ok(vec![
                    ToolConfig {
                        id: "GrokBuildHashline:hashline_read".to_owned(),
                        params: params_map.clone(),
                        name_override: None,
                        params_name_overrides: None,
                        description_override: None,
                        behavior_version: None,
                        kind: None,
                    },
                    ToolConfig {
                        id: "GrokBuildHashline:hashline_edit".to_owned(),
                        params: params_map.clone(),
                        name_override: None,
                        params_name_overrides: None,
                        description_override: None,
                        behavior_version: None,
                        kind: None,
                    },
                    ToolConfig {
                        id: "GrokBuildHashline:hashline_grep".to_owned(),
                        params: params_map,
                        name_override: None,
                        params_name_overrides: None,
                        description_override: None,
                        behavior_version: None,
                        kind: None,
                    },
                ])
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perplexity_web_search_defaults_disabled_and_serializes_without_runtime_sampler() {
        let mut config = ShellToolsetConfig::default();
        config.web_search.api_key = Some("runtime-secret".to_owned());
        config.perplexity_web_search.enabled = true;

        let serialized = toml::to_string(&config).expect("toolset config serializes");

        assert!(serialized.contains("[perplexity_web_search]"));
        assert!(serialized.contains("enabled = true"));
        assert!(!serialized.contains("runtime-secret"));
        assert!(!serialized.contains("api.x.ai"));

        let parsed: ShellToolsetConfig =
            toml::from_str("[perplexity_web_search]\nenabled = true\n")
                .expect("persisted Perplexity config parses");
        assert!(parsed.perplexity_web_search.enabled);
        assert!(parsed.web_search.api_key.is_none());
    }

    #[test]
    fn file_toolset_default_is_standard() {
        assert_eq!(FileToolset::default(), FileToolset::Standard);
    }

    #[test]
    fn standard_toolset_configs() {
        let configs = FileToolset::Standard
            .tool_configs(&HashlineSchemeConfig::default())
            .unwrap();
        assert_eq!(configs.len(), 3);
        let ids: Vec<&str> = configs.iter().map(|c| c.id.as_str()).collect();
        assert!(ids.contains(&"GrokBuild:read_file"));
        assert!(ids.contains(&"GrokBuild:search_replace"));
        assert!(ids.contains(&"GrokBuild:grep"));
    }

    #[test]
    fn hashline_toolset_configs() {
        let configs = FileToolset::Hashline
            .tool_configs(&HashlineSchemeConfig::default())
            .unwrap();
        assert_eq!(configs.len(), 3);
        let ids: Vec<&str> = configs.iter().map(|c| c.id.as_str()).collect();
        assert!(ids.contains(&"GrokBuildHashline:hashline_read"));
        assert!(ids.contains(&"GrokBuildHashline:hashline_edit"));
        assert!(ids.contains(&"GrokBuildHashline:hashline_grep"));
    }

    /// Plan/explore omit `search_replace` by contract ("no Write/Edit/
    /// MultiEdit"); the hashline override must not hand it back as
    /// `hashline_edit`.
    #[test]
    fn file_toolset_override_never_grants_edit_to_read_only_toolsets() {
        let file_tools = FileToolset::Hashline
            .tool_configs(&HashlineSchemeConfig::default())
            .unwrap();

        for mut def in [
            xai_grok_agent::config::AgentDefinition::plan(),
            xai_grok_agent::config::AgentDefinition::explore(),
        ] {
            let name = def.name.clone();
            assert!(
                !def.tool_config
                    .tools
                    .iter()
                    .any(|t| t.id == "GrokBuild:search_replace"),
                "{name}: fixture must be read-only before the override"
            );
            def.override_file_tools(file_tools.clone());
            let ids: Vec<&str> = def
                .tool_config
                .tools
                .iter()
                .map(|t| t.id.as_str())
                .collect();
            // The swap engages (read moves to hashline)...
            assert!(
                ids.contains(&"GrokBuildHashline:hashline_read"),
                "{name}: {ids:?}"
            );
            assert!(!ids.contains(&"GrokBuild:read_file"), "{name}: {ids:?}");
            // ...but never grants the edit slot.
            assert!(
                !ids.contains(&"GrokBuildHashline:hashline_edit"),
                "{name}: override granted an edit tool to a no-edit toolset: {ids:?}"
            );
        }
    }

    #[test]
    fn hashline_configs_carry_scheme_params() {
        let cfg = HashlineSchemeConfig {
            scheme: "content_only".to_owned(),
            hash_len: 2,
            chunk_size: 16,
        };
        let configs = FileToolset::Hashline.tool_configs(&cfg).unwrap();
        for tc in &configs {
            let params = tc
                .params
                .as_ref()
                .expect("hashline tools should have params");
            assert_eq!(
                params.get("scheme").and_then(|v| v.as_str()),
                Some("content_only")
            );
            assert_eq!(params.get("hash_len").and_then(|v| v.as_u64()), Some(2));
            assert_eq!(params.get("chunk_size").and_then(|v| v.as_u64()), Some(16));
        }
    }

    #[test]
    fn file_toolset_deserializes_from_string() {
        let standard: FileToolset = serde_json::from_str("\"standard\"").unwrap();
        assert_eq!(standard, FileToolset::Standard);
        let hashline: FileToolset = serde_json::from_str("\"hashline\"").unwrap();
        assert_eq!(hashline, FileToolset::Hashline);
    }

    // -- resolve_file_toolset precedence tests ---

    #[test]
    fn resolve_local_hashline_wins_over_remote() {
        let cfg = ShellToolsetConfig {
            file_toolset: FileToolset::Hashline,
            ..ShellToolsetConfig::default()
        };
        // Local says hashline — remote is irrelevant.
        assert_eq!(cfg.resolve_file_toolset(None), FileToolset::Hashline,);
    }

    #[test]
    fn resolve_remote_used_when_local_default() {
        let cfg = ShellToolsetConfig::default(); // Standard (default)
        let remote = crate::util::config::RemoteSettings {
            file_toolset: Some("hashline".to_owned()),
            ..Default::default()
        };
        assert_eq!(
            cfg.resolve_file_toolset(Some(&remote)),
            FileToolset::Hashline,
        );
    }

    #[test]
    fn resolve_default_when_no_remote() {
        let cfg = ShellToolsetConfig::default();
        assert_eq!(cfg.resolve_file_toolset(None), FileToolset::Standard,);
    }

    #[test]
    fn invalid_hashline_config_rejected_upfront() {
        let bad = HashlineSchemeConfig {
            scheme: "bogus".to_owned(),
            hash_len: 3,
            chunk_size: 8,
        };
        let err = FileToolset::Hashline.tool_configs(&bad);
        assert!(err.is_err(), "unknown scheme should be rejected upfront");
        assert!(err.unwrap_err().contains("unknown"));
    }

    #[test]
    fn invalid_hash_len_rejected_upfront() {
        let bad = HashlineSchemeConfig {
            scheme: "chunk".to_owned(),
            hash_len: 0,
            chunk_size: 8,
        };
        assert!(FileToolset::Hashline.tool_configs(&bad).is_err());
    }

    // -- resolve_params precedence tests ---

    #[test]
    fn resolve_params_toml_wins_over_remote() {
        let local = WebFetchToolConfig {
            proxy_endpoint: Some("https://toml-proxy.example.com".to_owned()),
            allowed_domains: Some(vec!["toml.example.com".to_owned()]),
            allow_local: Some(true),
        };
        let params = local.resolve_params(
            Some("https://remote-proxy.example.com"),
            Some(&["remote.example.com".to_owned()]),
            None,
        );
        assert_eq!(
            params.proxy_endpoint.as_deref(),
            Some("https://toml-proxy.example.com")
        );
        assert_eq!(
            params.allowed_domains,
            Some(vec!["toml.example.com".to_owned()])
        );
        assert_eq!(params.allow_local, Some(true));
        assert!(params.allow_local());
    }

    #[test]
    fn resolve_params_remote_used_when_toml_absent() {
        let local = WebFetchToolConfig::default();
        let params = local.resolve_params(
            Some("https://remote-proxy.example.com"),
            Some(&["remote.example.com".to_owned()]),
            None,
        );
        assert_eq!(
            params.proxy_endpoint.as_deref(),
            Some("https://remote-proxy.example.com")
        );
        assert_eq!(
            params.allowed_domains,
            Some(vec!["remote.example.com".to_owned()])
        );
        assert!(!params.allow_local());
    }

    #[test]
    fn resolve_params_defaults_when_nothing_set() {
        let local = WebFetchToolConfig::default();
        let params = local.resolve_params(None, None, None);
        assert!(params.proxy_endpoint.is_none());
        assert!(params.allowed_domains.is_none());
        assert!(!params.allow_local());
    }

    #[test]
    fn resolve_params_toml_empty_domains_blocks_all() {
        let local = WebFetchToolConfig {
            proxy_endpoint: None,
            allowed_domains: Some(vec![]),
            allow_local: None,
        };
        let params = local.resolve_params(None, Some(&["remote.example.com".to_owned()]), None);
        assert_eq!(params.allowed_domains, Some(vec![]));
    }

    // -- to_bash_params_json allow_background_operator precedence (local > remote > true) --

    fn allow_bg_op(map: &serde_json::Map<String, serde_json::Value>) -> Option<bool> {
        map.get("allow_background_operator")
            .and_then(|v| v.as_bool())
    }

    #[test]
    fn allow_background_operator_local_wins_over_remote() {
        let local = BashToolConfig {
            allow_background_operator: Some(false),
            ..BashToolConfig::default()
        };
        assert_eq!(
            allow_bg_op(&local.to_bash_params_json(None, Some(true))),
            Some(false)
        );
    }

    #[test]
    fn allow_background_operator_remote_used_when_local_absent() {
        let local = BashToolConfig::default();
        assert_eq!(
            allow_bg_op(&local.to_bash_params_json(None, Some(false))),
            Some(false)
        );
    }

    #[test]
    fn allow_background_operator_defaults_true_when_unset() {
        let local = BashToolConfig::default();
        assert_eq!(
            allow_bg_op(&local.to_bash_params_json(None, None)),
            Some(true)
        );
    }

    // -- max_timeout_secs: production sets the 10h foreground ceiling explicitly
    //    (also the binary default); overridable via config.toml --

    fn max_timeout(map: &serde_json::Map<String, serde_json::Value>) -> Option<f64> {
        map.get("max_timeout_secs").and_then(|v| v.as_f64())
    }

    #[test]
    fn max_timeout_secs_defaults_to_production_10h() {
        let local = BashToolConfig::default();
        assert_eq!(
            max_timeout(&local.to_bash_params_json(None, None)),
            Some(PRODUCTION_MAX_TIMEOUT_SECS),
            "production grok-build must set the 10h foreground ceiling"
        );
    }

    #[test]
    fn max_timeout_secs_local_override_wins() {
        let local = BashToolConfig {
            max_timeout_secs: Some(300.0),
            ..BashToolConfig::default()
        };
        assert_eq!(
            max_timeout(&local.to_bash_params_json(None, None)),
            Some(300.0),
        );
    }

    // -- foreground_block_budget_ms: only emitted when set (server defaults to 15s) --

    fn fg_budget(map: &serde_json::Map<String, serde_json::Value>) -> Option<u64> {
        map.get("foreground_block_budget_ms")
            .and_then(|v| v.as_u64())
    }

    #[test]
    fn foreground_block_budget_ms_omitted_by_default() {
        let local = BashToolConfig::default();
        assert!(
            fg_budget(&local.to_bash_params_json(None, None)).is_none(),
            "unset budget must not be sent (server keeps 15s default)"
        );
    }

    #[test]
    fn foreground_block_budget_ms_local_override_emitted() {
        let local = BashToolConfig {
            foreground_block_budget_ms: Some(0),
            ..BashToolConfig::default()
        };
        assert_eq!(fg_budget(&local.to_bash_params_json(None, None)), Some(0),);
        let local = BashToolConfig {
            foreground_block_budget_ms: Some(30_000),
            ..BashToolConfig::default()
        };
        assert_eq!(
            fg_budget(&local.to_bash_params_json(None, None)),
            Some(30_000),
        );
    }

    #[test]
    fn native_search_providers_default_to_hosted_search() {
        for target in [
            WebSearchSourceTarget::Codex,
            WebSearchSourceTarget::Meta,
            WebSearchSourceTarget::DeepSeek,
            WebSearchSourceTarget::Gemini,
            WebSearchSourceTarget::OpenRouter,
        ] {
            assert_eq!(
                WebSearchSourceConfig::default_for(target),
                WebSearchSource::Native,
                "{target:?}"
            );
        }
        assert_eq!(
            WebSearchSourceConfig::default_for(WebSearchSourceTarget::Fireworks),
            WebSearchSource::Xai
        );
        assert_eq!(
            WebSearchSourceConfig::default_for(WebSearchSourceTarget::Custom),
            WebSearchSource::Xai
        );
    }
}
