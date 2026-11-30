//! xAI transport policy (`api.x.ai`).

use xai_grok_sampling_types::ModelProvider;

use super::ProviderAdapter;

#[derive(Debug)]
pub struct XaiProvider;

impl ProviderAdapter for XaiProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Xai
    }

    fn prompt_cache_key(&self, _session_id: Option<&str>) -> Option<String> {
        // xAI routes prompt caching via `x-grok-conv-id`; callers that want an
        // explicit body `prompt_cache_key` (e.g. `/btw`) set it directly, while
        // display-only side calls (e.g. recap) intentionally leave it omitted.
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{AuthScheme, SamplerConfig};
    use crate::provider::provider_adapter;
    use reqwest::header::HeaderMap;
    use xai_grok_sampling_types::ApiBackend;

    #[test]
    fn xai_client_version_header_always_present_and_base_semver() {
        fn config_with_version(client_version: Option<&str>) -> SamplerConfig {
            SamplerConfig {
                max_request_bytes: None,
                api_key: Some("test-key".to_string()),
                base_url: "https://api.x.ai".to_string(),
                model: "grok-4.5".to_string(),
                max_completion_tokens: None,
                temperature: None,
                top_p: None,
                api_backend: ApiBackend::ChatCompletions,
                provider: ModelProvider::Xai,
                auth_scheme: AuthScheme::Bearer,
                extra_headers: indexmap::IndexMap::new(),
                query_params: indexmap::IndexMap::new(),
                env_http_headers: indexmap::IndexMap::new(),
                context_window: 8192,
                force_http1: false,
                max_retries: None,
                stream_tool_calls: false,
                idle_timeout_secs: None,
                reasoning_effort: None,
                service_tier: None,
                reasoning_summary: None,
                origin_client: None,
                client_identifier: None,
                deployment_id: None,
                user_id: None,
                client_version: client_version.map(str::to_string),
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
            }
        }
        let header_for = |client_version: Option<&str>| {
            let mut headers = HeaderMap::new();
            provider_adapter(ModelProvider::Xai)
                .apply_default_headers(&mut headers, &config_with_version(client_version));
            headers
                .get("x-grok-client-version")
                .expect("xAI requests must always carry a client version (426 gate)")
                .to_str()
                .expect("ascii")
                .to_string()
        };

        // Cross-provider paths (Codex parent -> Grok child) resolve no session
        // client_version; the build's own version must be sent, not nothing.
        let fallback = header_for(None);
        assert!(!fallback.is_empty());
        assert!(
            !fallback.contains('-'),
            "fork pre-release suffix must be stripped for the gate parser: {fallback}"
        );

        assert_eq!(header_for(Some("0.1.220-open-grok.23")), "0.1.220");
        assert_eq!(header_for(Some("0.1.230")), "0.1.230");
    }
}
