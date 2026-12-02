//! Provider-owned cache, tool-search, and remote-compaction policy.
//!
//! These types live on [`crate::ProviderProfile`] so a live model switch cannot
//! copy Codex session headers, `x-grok-*` affinity, or an OpenAI body key onto
//! a vendor that would 400. Adapters stay credential-free; they only read the
//! profile they already own.

use serde::{Deserialize, Serialize};

use crate::ApiBackend;

/// How a provider participates in prompt caching.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheMode {
    /// Do not advertise or emit cache controls. Custom endpoints default here.
    #[default]
    None,
    /// Automatic prefix cache keyed by identical prefix + optional affinity.
    Implicit,
    /// Explicit Anthropic-style `cache_control` breakpoints on blocks/tools.
    Explicit,
    /// Top-level automatic `cache_control` (Anthropic / Kimi-compat Messages).
    Automatic,
    /// Combine implicit prefix cache with explicit breakpoints.
    ImplicitAndExplicit,
}

/// Legal affinity channels for one profile. Flags, never an exclusive enum:
/// xAI sends both a body key and `x-grok-conv-id`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct CacheAffinityChannels {
    /// OpenAI/xAI/Fireworks/Meta/OpenRouter body `prompt_cache_key`.
    pub prompt_cache_key: bool,
    /// xAI request-metadata header `x-grok-conv-id` (already gated by
    /// [`crate::RequestMetadataPolicy::XGrokHeaders`]).
    pub x_grok_conv_id: bool,
    /// Codex `session-id` / `thread-id` / `x-client-request-id`.
    pub codex_session_headers: bool,
    /// Fireworks header `x-session-affinity`.
    pub fireworks_session: bool,
    /// OpenRouter body `session_id` (preferred) or header `x-session-id`.
    pub openrouter_session: bool,
    /// RunInfra header `x-session-id`.
    pub runinfra_session: bool,
    /// OpenCode Go header `x-opencode-session`.
    pub opencode_go_session: bool,
}

/// Optional TTL / retention field the vendor accepts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheRetention {
    #[default]
    None,
    /// OpenAI/Meta `prompt_cache_retention` (`in_memory` / `24h`).
    PromptCacheRetention,
    /// OpenAI `prompt_cache_options.ttl`.
    PromptCacheOptionsTtl,
    /// Anthropic `cache_control.ttl` (`5m` / `1h`).
    CacheControlTtl,
}

/// Complete cache contract for one [`crate::ProviderProfile`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct CachePolicy {
    pub mode: CacheMode,
    pub affinity: CacheAffinityChannels,
    pub retention: CacheRetention,
    pub reports_reads: bool,
    pub reports_writes: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_cacheable_tokens: Option<u32>,
}

impl CachePolicy {
    pub const NONE: Self = Self {
        mode: CacheMode::None,
        affinity: CacheAffinityChannels {
            prompt_cache_key: false,
            x_grok_conv_id: false,
            codex_session_headers: false,
            fireworks_session: false,
            openrouter_session: false,
            runinfra_session: false,
            opencode_go_session: false,
        },
        retention: CacheRetention::None,
        reports_reads: false,
        reports_writes: false,
        min_cacheable_tokens: None,
    };

    pub const XAI: Self = Self {
        mode: CacheMode::Implicit,
        affinity: CacheAffinityChannels {
            prompt_cache_key: true,
            x_grok_conv_id: true,
            ..CacheAffinityChannels::NONE
        },
        reports_reads: true,
        reports_writes: true,
        ..Self::NONE
    };

    pub const CODEX: Self = Self {
        mode: CacheMode::Implicit,
        affinity: CacheAffinityChannels {
            prompt_cache_key: true,
            codex_session_headers: true,
            ..CacheAffinityChannels::NONE
        },
        retention: CacheRetention::PromptCacheRetention,
        reports_reads: true,
        reports_writes: true,
        ..Self::NONE
    };

    pub const KIMI: Self = Self {
        mode: CacheMode::Implicit,
        reports_reads: true,
        reports_writes: true,
        ..Self::NONE
    };

    pub const FIREWORKS: Self = Self {
        mode: CacheMode::Implicit,
        affinity: CacheAffinityChannels {
            prompt_cache_key: true,
            fireworks_session: true,
            ..CacheAffinityChannels::NONE
        },
        reports_reads: true,
        reports_writes: true,
        ..Self::NONE
    };

    pub const DEEPSEEK: Self = Self {
        mode: CacheMode::Implicit,
        reports_reads: true,
        reports_writes: true,
        ..Self::NONE
    };

    pub const META: Self = Self {
        mode: CacheMode::Implicit,
        affinity: CacheAffinityChannels {
            prompt_cache_key: true,
            ..CacheAffinityChannels::NONE
        },
        retention: CacheRetention::PromptCacheRetention,
        reports_reads: true,
        reports_writes: true,
        ..Self::NONE
    };

    pub const OPEN_CODE_GO: Self = Self {
        mode: CacheMode::Automatic,
        affinity: CacheAffinityChannels {
            opencode_go_session: true,
            ..CacheAffinityChannels::NONE
        },
        retention: CacheRetention::CacheControlTtl,
        reports_reads: true,
        reports_writes: true,
        ..Self::NONE
    };

    pub const WAFER: Self = Self {
        mode: CacheMode::Implicit,
        reports_reads: true,
        ..Self::NONE
    };

    pub const ZAI: Self = Self {
        mode: CacheMode::Implicit,
        reports_reads: true,
        ..Self::NONE
    };

    pub const RUNINFRA: Self = Self {
        mode: CacheMode::Implicit,
        affinity: CacheAffinityChannels {
            runinfra_session: true,
            ..CacheAffinityChannels::NONE
        },
        reports_reads: true,
        ..Self::NONE
    };

    pub const GEMINI: Self = Self {
        mode: CacheMode::ImplicitAndExplicit,
        reports_reads: true,
        ..Self::NONE
    };

    pub const OPENROUTER: Self = Self {
        mode: CacheMode::Implicit,
        affinity: CacheAffinityChannels {
            prompt_cache_key: true,
            openrouter_session: true,
            ..CacheAffinityChannels::NONE
        },
        reports_reads: true,
        reports_writes: true,
        ..Self::NONE
    };

    /// Whether this policy copies `prompt_cache_key` onto the given backend.
    ///
    /// Messages and Google AI Studio have no such body field. Chat Completions
    /// and Responses do, but only when `affinity.prompt_cache_key` is set —
    /// Wafer, Z AI, Kimi, DeepSeek, and Custom stay false.
    pub const fn forwards_key(self, backend: ApiBackend) -> bool {
        self.affinity.prompt_cache_key
            && matches!(backend, ApiBackend::ChatCompletions | ApiBackend::Responses)
    }
}

impl CacheAffinityChannels {
    pub const NONE: Self = Self {
        prompt_cache_key: false,
        x_grok_conv_id: false,
        codex_session_headers: false,
        fireworks_session: false,
        openrouter_session: false,
        runinfra_session: false,
        opencode_go_session: false,
    };
}

/// Native / deferred tool-search surface a provider advertises.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolSearchCapability {
    #[default]
    None,
    /// OpenAI Responses `tool_search` / deferred function tools.
    OpenAiDeferred,
    /// Anthropic Messages `defer_loading` + tool-search.
    AnthropicDeferLoading,
    /// OpenRouter `{ "type": "openrouter:tool_search" }` plus Chat
    /// Completions `tools[].function.defer_loading`.
    OpenRouter,
    /// Name is reserved on the vendor (xAI `tool_search`); never emit it.
    ReservedName,
}

/// How this profile auto-compacts when the window fills.
///
/// Distinct from [`xai_grok_compaction::CompactionStrategy`] (local summary
/// algorithms). This enum selects **whether** the session uses Codex remote
/// compact versus the local summarizer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderCompaction {
    /// Existing local full-replace / two-pass summarizer.
    #[default]
    LocalSummary,
    /// Codex streaming `/responses` compact (Remote Compaction V2).
    RemoteResponsesV2,
    /// Codex unary `/responses/compact`.
    RemoteResponsesUnary,
    /// Do not auto-compact; surface overflow.
    Disabled,
}

impl ProviderCompaction {
    pub const fn is_codex_remote(self) -> bool {
        matches!(self, Self::RemoteResponsesV2 | Self::RemoteResponsesUnary)
    }
}

/// Portable model capability flags folded from live catalogs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelCapability {
    pub images: bool,
    pub audio: bool,
    pub video: bool,
    pub pdf: bool,
    pub reasoning: bool,
    pub structured_output: bool,
    pub tool_search: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_and_kimi_never_forward_a_body_cache_key() {
        for backend in [
            ApiBackend::ChatCompletions,
            ApiBackend::Responses,
            ApiBackend::Messages,
            ApiBackend::GoogleAiStudio,
            ApiBackend::GeminiInteractions,
        ] {
            assert!(!CachePolicy::NONE.forwards_key(backend));
            assert!(!CachePolicy::KIMI.forwards_key(backend));
            assert!(!CachePolicy::WAFER.forwards_key(backend));
            assert!(!CachePolicy::ZAI.forwards_key(backend));
            assert!(!CachePolicy::DEEPSEEK.forwards_key(backend));
            assert!(!CachePolicy::GEMINI.forwards_key(backend));
        }
    }

    #[test]
    fn gemini_cache_policy_is_implicit_and_explicit() {
        assert_eq!(CachePolicy::GEMINI.mode, CacheMode::ImplicitAndExplicit);
        assert!(CachePolicy::GEMINI.reports_reads);
        assert!(!CachePolicy::GEMINI.affinity.prompt_cache_key);
    }

    #[test]
    fn profiles_with_a_body_key_forward_it_on_chat_and_responses_only() {
        for policy in [
            CachePolicy::XAI,
            CachePolicy::FIREWORKS,
            CachePolicy::META,
            CachePolicy::OPENROUTER,
            CachePolicy::CODEX,
        ] {
            assert!(policy.forwards_key(ApiBackend::ChatCompletions));
            assert!(policy.forwards_key(ApiBackend::Responses));
            assert!(!policy.forwards_key(ApiBackend::Messages));
            assert!(!policy.forwards_key(ApiBackend::GoogleAiStudio));
            assert!(!policy.forwards_key(ApiBackend::GeminiInteractions));
        }
    }

    #[test]
    fn serde_default_is_fail_closed() {
        let policy: CachePolicy = serde_json::from_value(serde_json::json!({})).unwrap();
        assert_eq!(policy, CachePolicy::NONE);
    }
}
