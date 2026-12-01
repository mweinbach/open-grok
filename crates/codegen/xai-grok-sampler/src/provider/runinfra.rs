//! RunInfra (RightNow AI) transport policy (`api.runinfra.ai` / `api.rightnowai.co`).
//!
//! Covers RunInfra's OpenAI-compatible Chat Completions endpoint
//! (`/v1/chat/completions`) and Anthropic-compatible Messages endpoint
//! (`/v1/messages`). Strictly credential-free.

use reqwest::RequestBuilder;
use reqwest::header::{HeaderMap, HeaderValue};
use xai_grok_sampling_types::messages::{MessagesRequest, ThinkingConfig, ToolChoiceParam};
use xai_grok_sampling_types::rs::ResponseFormat;
use xai_grok_sampling_types::{
    ApiBackend, ChatCompletionRequest, ModelProvider, ReasoningEffort, ToolChoice,
};

use crate::config::SamplerConfig;

use super::{
    ANTHROPIC_VERSION, ProviderAdapter, ProviderRequestHeaders, backfill_missing_reasoning_content,
    strip_foreign_chat_extensions, strip_unsigned_anthropic_thinking_blocks,
};

/// Highest-priority RunInfra prompt-cache routing header.
pub(crate) const RUNINFRA_SESSION_ID_HEADER: &str = "x-session-id";
/// Parent-session prompt-cache lineage / fallback routing header for
/// non-verbatim subagents.
pub(crate) const RUNINFRA_PARENT_SESSION_ID_HEADER: &str = "x-parent-session-id";

/// RunInfra (RightNow AI) transport adapter.
///
/// Routes prompt-cache affinity via `x-session-id`, `x-parent-session-id`, and
/// `prompt_cache_key` (never `x-grok-*` headers), strips foreign provider
/// extensions and empty tool arrays, normalizes per-model `reasoning_effort`
/// values, guards Nemotron/GLM-5.3 tool-choice and structured-output
/// constraints, and backfills missing `reasoning_content` on thinking tool
/// loops after cross-provider switches.
#[derive(Debug)]
pub struct RuninfraProvider;

impl ProviderAdapter for RuninfraProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Runinfra
    }

    fn apply_default_headers(&self, headers: &mut HeaderMap, config: &SamplerConfig) {
        self.sanitize_headers(headers);
        if config.api_backend != ApiBackend::Messages {
            return;
        }
        headers
            .entry("anthropic-version")
            .or_insert_with(|| HeaderValue::from_static(ANTHROPIC_VERSION));
    }

    fn apply_request_headers(
        &self,
        builder: RequestBuilder,
        headers: ProviderRequestHeaders<'_>,
    ) -> RequestBuilder {
        let affinity_id = headers
            .cache_affinity_id
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .or_else(|| {
                let trimmed = headers.session_id.trim();
                (!trimmed.is_empty()).then_some(trimmed)
            });
        self.apply_parent_session_affinity_headers(builder, affinity_id, headers.parent_session_id)
    }

    fn apply_session_affinity_headers(
        &self,
        builder: RequestBuilder,
        session_id: Option<&str>,
    ) -> RequestBuilder {
        let Some(value) = session_id
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .and_then(|value| HeaderValue::from_str(value).ok())
        else {
            return builder;
        };
        builder.header(RUNINFRA_SESSION_ID_HEADER, value)
    }

    /// Emit `x-session-id` (primary prompt-cache routing key) and, when
    /// distinct and non-empty, `x-parent-session-id` (subagent lineage and
    /// fallback routing) without emitting any `x-grok-*` headers.
    fn apply_parent_session_affinity_headers(
        &self,
        builder: RequestBuilder,
        session_id: Option<&str>,
        parent_session_id: Option<&str>,
    ) -> RequestBuilder {
        let session = session_id.map(str::trim).filter(|value| !value.is_empty());
        let parent = parent_session_id
            .map(str::trim)
            .filter(|value| !value.is_empty());
        let mut builder = self.apply_session_affinity_headers(builder, session);
        if let Some(parent_str) = parent
            && Some(parent_str) != session
            && let Ok(parent_value) = HeaderValue::from_str(parent_str)
        {
            builder = builder.header(RUNINFRA_PARENT_SESSION_ID_HEADER, parent_value);
        }
        builder
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        strip_foreign_chat_extensions(request, ModelProvider::Runinfra);
        request.service_tier = None;
        request.search_parameters = None;

        // Preserve non-empty `prompt_cache_key`, falling back to session or
        // cache-affinity metadata so direct callers also benefit from prefix
        // caching alongside `x-session-id`.
        request.prompt_cache_key = request
            .prompt_cache_key
            .take()
            .map(|key| key.trim().to_owned())
            .filter(|key| !key.is_empty())
            .or_else(|| {
                request
                    .x_grok_cache_affinity_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
                    .or_else(|| {
                        request
                            .x_grok_session_id
                            .as_deref()
                            .map(str::trim)
                            .filter(|value| !value.is_empty())
                    })
                    .map(str::to_owned)
            });

        for message in &mut request.messages {
            message.model_id = None;
        }

        // RunInfra rejects empty `tools: []` with `400 hosted_parameter_not_supported`.
        if request.tools.as_ref().is_some_and(Vec::is_empty) {
            request.tools = None;
            request.tool_choice = None;
        }

        let model_slug = runinfra_model_slug(request.model.as_deref());
        request.reasoning_effort = request
            .reasoning_effort
            .and_then(|effort| normalize_runinfra_reasoning_effort(model_slug.as_deref(), effort));

        // On models that support disabling reasoning, an explicit non-`none`
        // `reasoning_effort` paired with `response_format` (`json_object` /
        // `json_schema`) can trigger `400 hosted_parameter_not_supported`.
        // Explicitly send `"none"` so the gateway does not apply a reasoning
        // default; always-reasoning models (`glm-5-3`, `glm-5-3-flash`,
        // `kimi-k3-1-pro`) keep their normalized supported effort.
        if matches!(
            request.response_format,
            Some(ResponseFormat::JsonObject | ResponseFormat::JsonSchema { .. })
        ) && is_runinfra_none_effort_capable_model(model_slug.as_deref())
            && matches!(
                request.reasoning_effort,
                Some(effort) if effort != ReasoningEffort::None
            )
        {
            request.reasoning_effort = Some(ReasoningEffort::None);
        }

        // Nemotron models reject `tool_choice: "required"` with
        // `400 hosted_parameter_not_supported`.
        if is_runinfra_nemotron_model(model_slug.as_deref())
            && is_required_tool_choice(request.tool_choice.as_ref())
        {
            request.tool_choice = Some(ToolChoice::auto());
        }

        // GLM 5.3 requires `function.strict: true` on every tool whenever
        // `tool_choice` is forced (`"required"` or a named function). Because
        // `FunctionTool` does not currently serialize `strict`, downgrade
        // forced `tool_choice` to `"auto"` to avoid guaranteed HTTP 400s.
        if is_runinfra_glm_5_3_strict_tool_model(model_slug.as_deref())
            && is_forced_tool_choice(request.tool_choice.as_ref())
        {
            request.tool_choice = Some(ToolChoice::auto());
        }

        // Preserve replayed `reasoning_content` and backfill `""` on assistant
        // tool-call turns missing it (e.g. after switching mid-session from a
        // non-reasoning provider) when thinking is active on thinking-loop
        // families.
        let reasoning_active = is_runinfra_always_reasoning_model(model_slug.as_deref())
            || matches!(
                request.reasoning_effort,
                Some(effort) if effort != ReasoningEffort::None
            );
        if reasoning_active
            && (is_runinfra_deepseek_model(model_slug.as_deref())
                || is_runinfra_kimi_model(model_slug.as_deref())
                || is_runinfra_glm_model(model_slug.as_deref()))
        {
            backfill_missing_reasoning_content(request);
        }
    }

    fn sanitize_messages_request(&self, request: &mut MessagesRequest) {
        strip_unsigned_anthropic_thinking_blocks(request);

        // RunInfra Messages uses automatic prefix caching routed via
        // `x-session-id` rather than Anthropic `cache_control` /
        // `context_management`.
        request.cache_control = None;
        request.context_management = None;

        let model_slug = runinfra_model_slug(Some(&request.model));

        if let Some(output_config) = request.output_config.as_mut()
            && let Some(raw_effort) = output_config.effort.as_deref()
            && let Ok(parsed) = raw_effort.parse::<ReasoningEffort>()
        {
            match normalize_runinfra_reasoning_effort(model_slug.as_deref(), parsed) {
                Some(ReasoningEffort::None) => {
                    output_config.effort = None;
                    if !is_runinfra_always_reasoning_model(model_slug.as_deref()) {
                        request.thinking = Some(ThinkingConfig::Disabled);
                    }
                }
                Some(normalized) => {
                    output_config.effort = Some(normalized.as_str().to_owned());
                }
                None => {
                    output_config.effort = None;
                }
            }
        }
        if request
            .output_config
            .as_ref()
            .is_some_and(|cfg| cfg.effort.is_none() && cfg.format.is_none())
        {
            request.output_config = None;
        }

        if is_runinfra_always_reasoning_model(model_slug.as_deref())
            && matches!(request.thinking, Some(ThinkingConfig::Disabled))
        {
            request.thinking = None;
        }

        // RunInfra `/v1/messages` rejects Anthropic server tools (`bash`,
        // `text_editor`, `web_search`, `computer_use`) and ignores
        // `defer_loading`.
        if let Some(tools) = request.tools.as_mut() {
            tools.retain(|tool| tool.tool_type.is_none());
            for tool in tools.iter_mut() {
                tool.defer_loading = None;
                tool.cache_control = None;
            }
        }
        if request.tools.as_ref().is_some_and(Vec::is_empty) {
            request.tools = None;
            request.tool_choice = None;
        }

        if is_runinfra_nemotron_model(model_slug.as_deref())
            && matches!(request.tool_choice, Some(ToolChoiceParam::Any))
        {
            request.tool_choice = Some(ToolChoiceParam::Auto);
        }
    }
}

pub(crate) fn normalize_runinfra_deepseek_v4_flash_effort(
    effort: ReasoningEffort,
) -> ReasoningEffort {
    match effort {
        ReasoningEffort::High
        | ReasoningEffort::Xhigh
        | ReasoningEffort::Max
        | ReasoningEffort::Ultra => ReasoningEffort::Max,
        other => other,
    }
}

fn runinfra_model_slug(model: Option<&str>) -> Option<String> {
    let trimmed = model?.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    let slug = lower.rsplit(['/', ':']).next().unwrap_or(lower.as_str());
    (!slug.is_empty()).then(|| slug.to_owned())
}

fn is_runinfra_always_reasoning_model(slug: Option<&str>) -> bool {
    slug.is_some_and(|slug| {
        slug == "glm-5-3"
            || slug == "glm-5-3-flash"
            || slug == "kimi-k3-1-pro"
            || slug == "qwen3-8-2-4t-a95b"
    })
}

fn is_runinfra_non_reasoning_model(slug: Option<&str>) -> bool {
    slug.is_some_and(|slug| {
        slug == "nemotron-3-5-lightning-30b"
            || slug.starts_with("nemotron-")
            || slug == "ornith-1-5-35b"
            || slug.starts_with("ornith-")
    })
}

fn is_runinfra_none_effort_capable_model(slug: Option<&str>) -> bool {
    slug.is_some_and(|slug| {
        slug == "deepseek-v4-1-flash-1017"
            || slug.starts_with("deepseek-v4-1-flash-")
            || slug == "deepseek-v4-flash"
            || slug == "qwen3-8-27b"
            || is_runinfra_non_reasoning_model(Some(slug))
    })
}

fn is_runinfra_nemotron_model(slug: Option<&str>) -> bool {
    slug.is_some_and(|slug| slug == "nemotron" || slug.starts_with("nemotron-"))
}

fn is_runinfra_glm_5_3_strict_tool_model(slug: Option<&str>) -> bool {
    slug == Some("glm-5-3")
}

fn is_runinfra_deepseek_model(slug: Option<&str>) -> bool {
    slug.is_some_and(|slug| slug.starts_with("deepseek-"))
}

fn is_runinfra_kimi_model(slug: Option<&str>) -> bool {
    slug.is_some_and(|slug| slug.starts_with("kimi-"))
}

fn is_runinfra_glm_model(slug: Option<&str>) -> bool {
    slug.is_some_and(|slug| slug.starts_with("glm-"))
}

fn is_required_tool_choice(tool_choice: Option<&ToolChoice>) -> bool {
    matches!(
        tool_choice,
        Some(ToolChoice::Preset(preset)) if preset.eq_ignore_ascii_case("required")
    )
}

fn is_forced_tool_choice(tool_choice: Option<&ToolChoice>) -> bool {
    matches!(tool_choice, Some(ToolChoice::Function { .. })) || is_required_tool_choice(tool_choice)
}

/// Normalize `reasoning_effort` to the target RunInfra model's wire effort
/// set, preventing HTTP 400s after cross-provider model switches (for example
/// from Grok `ultra` or Codex `medium`).
fn normalize_runinfra_reasoning_effort(
    slug: Option<&str>,
    effort: ReasoningEffort,
) -> Option<ReasoningEffort> {
    match slug {
        Some("deepseek-v4-flash") => Some(normalize_runinfra_deepseek_v4_flash_effort(effort)),
        Some(s) if s == "deepseek-v4-1-flash-1017" || s.starts_with("deepseek-v4-1-flash-") => {
            Some(match effort {
                ReasoningEffort::None => ReasoningEffort::None,
                ReasoningEffort::Low => ReasoningEffort::Low,
                ReasoningEffort::Minimal | ReasoningEffort::Medium | ReasoningEffort::High => {
                    ReasoningEffort::High
                }
                ReasoningEffort::Xhigh => ReasoningEffort::Xhigh,
                ReasoningEffort::Max | ReasoningEffort::Ultra => ReasoningEffort::Max,
            })
        }
        Some(s) if is_runinfra_always_reasoning_model(Some(s)) => match effort {
            ReasoningEffort::None => None,
            ReasoningEffort::Minimal | ReasoningEffort::Low => Some(ReasoningEffort::Low),
            ReasoningEffort::Medium | ReasoningEffort::High => Some(ReasoningEffort::High),
            ReasoningEffort::Xhigh | ReasoningEffort::Max | ReasoningEffort::Ultra => {
                Some(ReasoningEffort::Max)
            }
        },
        Some("qwen3-8-27b") => Some(match effort {
            ReasoningEffort::None => ReasoningEffort::None,
            ReasoningEffort::Minimal | ReasoningEffort::Low => ReasoningEffort::Low,
            ReasoningEffort::Medium => ReasoningEffort::Medium,
            ReasoningEffort::High
            | ReasoningEffort::Xhigh
            | ReasoningEffort::Max
            | ReasoningEffort::Ultra => ReasoningEffort::Xhigh,
        }),
        Some(s) if is_runinfra_non_reasoning_model(Some(s)) => match effort {
            ReasoningEffort::None => Some(ReasoningEffort::None),
            _ => None,
        },
        _ => Some(match effort {
            ReasoningEffort::Ultra => ReasoningEffort::Max,
            other => other,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::provider_adapter;
    use xai_grok_sampling_types::messages::{
        CacheControl, ContentBlock, Message, MessageContent, MessageRole, OutputConfig, ToolParam,
    };
    use xai_grok_sampling_types::types::{ChatRequestMessage, ToolCallRequest, ToolDefinition};
    use xai_grok_sampling_types::{ChatReasoningConfig, ChatThinkingMode, rs};

    fn sample_tool() -> ToolDefinition {
        ToolDefinition::function(
            "lookup",
            Some("Look up a value"),
            serde_json::json!({
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"]
            }),
        )
    }

    #[test]
    fn runinfra_headers_emit_session_and_parent_affinity_without_x_grok_headers() {
        let http = reqwest::Client::new();
        let base_headers = ProviderRequestHeaders {
            conv_id: "conv-1",
            req_id: "req-1",
            model_id: "glm-5-3",
            session_id: "sess-root",
            turn_idx: Some("2"),
            transient_retry: Some("1"),
            agent_id: "agent-1",
            deployment_id: Some("dep-1"),
            user_id: Some("user-1"),
            cache_affinity_id: Some("affinity-root"),
            parent_session_id: None,
        };

        // Root turn: `x-session-id` from `cache_affinity_id`, no `x-parent-session-id`, no `x-grok-*`.
        let root_req = base_headers
            .apply_for_provider(
                http.post("https://api.runinfra.ai/v1/chat/completions"),
                ModelProvider::Runinfra,
            )
            .build()
            .expect("root request builds");
        assert_eq!(
            root_req
                .headers()
                .get(RUNINFRA_SESSION_ID_HEADER)
                .and_then(|value| value.to_str().ok()),
            Some("affinity-root")
        );
        assert!(
            root_req
                .headers()
                .get(RUNINFRA_PARENT_SESSION_ID_HEADER)
                .is_none()
        );
        assert!(
            root_req
                .headers()
                .keys()
                .all(|name| !name.as_str().starts_with("x-grok-")),
            "RunInfra must never receive x-grok-* headers"
        );

        // Verbatim mirror subagent (`cache_affinity_id == parent_session_id`):
        // emits `x-session-id` and omits redundant `x-parent-session-id`.
        let mirror_req = ProviderRequestHeaders {
            session_id: "child-session",
            cache_affinity_id: Some("  parent-session  "),
            parent_session_id: Some("parent-session"),
            ..base_headers
        }
        .apply_for_provider(
            http.post("https://api.rightnowai.co/v1/chat/completions"),
            ModelProvider::Runinfra,
        )
        .build()
        .expect("mirror subagent request builds");
        assert_eq!(
            mirror_req
                .headers()
                .get(RUNINFRA_SESSION_ID_HEADER)
                .and_then(|value| value.to_str().ok()),
            Some("parent-session")
        );
        assert!(
            mirror_req
                .headers()
                .get(RUNINFRA_PARENT_SESSION_ID_HEADER)
                .is_none(),
            "redundant x-parent-session-id should be omitted when equal to x-session-id"
        );

        // Non-verbatim subagent (`session_id != parent_session_id`):
        // emits both `x-session-id` and `x-parent-session-id`.
        let child_req = ProviderRequestHeaders {
            session_id: " child-session ",
            cache_affinity_id: Some("   "),
            parent_session_id: Some(" parent-session "),
            ..base_headers
        }
        .apply_for_provider(
            http.post("https://api.runinfra.ai/v1/chat/completions"),
            ModelProvider::Runinfra,
        )
        .build()
        .expect("non-verbatim subagent request builds");
        assert_eq!(
            child_req
                .headers()
                .get(RUNINFRA_SESSION_ID_HEADER)
                .and_then(|value| value.to_str().ok()),
            Some("child-session")
        );
        assert_eq!(
            child_req
                .headers()
                .get(RUNINFRA_PARENT_SESSION_ID_HEADER)
                .and_then(|value| value.to_str().ok()),
            Some("parent-session")
        );

        // Anonymous or invalid header values are omitted cleanly.
        let invalid_req = ProviderRequestHeaders {
            session_id: "bad\r\nvalue",
            cache_affinity_id: None,
            parent_session_id: Some("also\nbad"),
            ..base_headers
        }
        .apply_for_provider(
            http.post("https://api.runinfra.ai/v1/chat/completions"),
            ModelProvider::Runinfra,
        )
        .build()
        .expect("invalid header values skipped cleanly");
        assert!(
            invalid_req
                .headers()
                .get(RUNINFRA_SESSION_ID_HEADER)
                .is_none()
        );
        assert!(
            invalid_req
                .headers()
                .get(RUNINFRA_PARENT_SESSION_ID_HEADER)
                .is_none()
        );

        assert_eq!(
            provider_adapter(ModelProvider::Runinfra)
                .prompt_cache_key_for_backend(Some("affinity-root"), ApiBackend::ChatCompletions),
            Some("affinity-root".to_owned())
        );
    }

    #[test]
    fn runinfra_keeps_reasoning_and_rewrites_deepseek_v4_flash_effort() {
        let assistant = ChatRequestMessage::assistant(
            "previous turn",
            "deepseek-v4-flash",
            Some("prior thoughts".to_owned()),
        );
        let mut request = ChatCompletionRequest::new("deepseek-v4-flash", vec![assistant]);
        request.temperature = Some(0.7);
        request.reasoning_effort = Some(ReasoningEffort::High);
        request.service_tier = Some("priority".to_owned());
        request.tools = Some(vec![sample_tool()]);
        request.x_grok_cache_affinity_id = Some("sess-affinity".to_owned());

        provider_adapter(ModelProvider::Runinfra).sanitize_chat_request(&mut request);

        assert!(
            request
                .messages
                .iter()
                .all(|message| message.model_id.is_none())
        );
        assert_eq!(
            request.messages[0].reasoning_content.as_deref(),
            Some("prior thoughts")
        );
        assert_eq!(request.service_tier, None);
        assert_eq!(request.reasoning_effort, Some(ReasoningEffort::Max));
        assert!(request.thinking.is_none());
        assert_eq!(request.temperature, Some(0.7));
        assert_eq!(request.prompt_cache_key.as_deref(), Some("sess-affinity"));
        let wire = serde_json::to_value(&request).expect("serializes");
        assert_eq!(wire["reasoning_effort"], "max");
        assert_eq!(wire["prompt_cache_key"], "sess-affinity");
        assert!(wire.get("thinking").is_none());
        assert_eq!(wire["tools"][0]["function"]["name"], "lookup");

        assert_eq!(
            normalize_runinfra_deepseek_v4_flash_effort(ReasoningEffort::None),
            ReasoningEffort::None
        );
        assert_eq!(
            normalize_runinfra_deepseek_v4_flash_effort(ReasoningEffort::Xhigh),
            ReasoningEffort::Max
        );
    }

    #[test]
    fn runinfra_strips_foreign_extensions_and_empty_tools() {
        let mut assistant = ChatRequestMessage::assistant("ok", "glm-5-3", None);
        assistant.reasoning = Some("openrouter reasoning".to_owned());
        assistant.reasoning_details = Some(vec![serde_json::json!({"type": "text"})]);

        let mut request = ChatCompletionRequest::new("glm-5-3", vec![assistant]);
        request.service_tier = Some("priority".to_owned());
        request.thinking = Some(ChatThinkingMode::enabled());
        request.reasoning = Some(ChatReasoningConfig::effort(ReasoningEffort::High));
        request.prompt_cache_options = Some(serde_json::json!({"mode": "implicit", "ttl": "5m"}));
        request.prompt_cache_retention = Some("24h".to_owned());
        request.cache_control = Some(CacheControl::ephemeral());
        request.session_id = Some("or-sess".to_owned());
        request.reasoning_history = Some("preserved".to_owned());
        request.context_length_exceeded_behavior = Some("error".to_owned());
        request.tool_stream = Some(true);
        request.plugins = Some(vec![serde_json::json!({"id": "web"})]);
        request.provider = Some(serde_json::json!({"require_parameters": true}));
        request.prompt_cache_key = Some("runinfra-cache-key".to_owned());
        request.tools = Some(Vec::new());
        request.tool_choice = Some(ToolChoice::auto());

        provider_adapter(ModelProvider::Runinfra).sanitize_chat_request(&mut request);

        assert_eq!(request.service_tier, None);
        assert!(request.thinking.is_none());
        assert!(request.reasoning.is_none());
        assert!(request.prompt_cache_options.is_none());
        assert!(request.prompt_cache_retention.is_none());
        assert!(request.cache_control.is_none());
        assert!(request.session_id.is_none());
        assert!(request.reasoning_history.is_none());
        assert!(request.context_length_exceeded_behavior.is_none());
        assert!(request.tool_stream.is_none());
        assert!(request.plugins.is_none());
        assert!(request.provider.is_none());
        assert!(request.messages[0].model_id.is_none());
        assert!(request.messages[0].reasoning.is_none());
        assert!(request.messages[0].reasoning_details.is_none());
        assert!(
            request.tools.is_none(),
            "empty tools: [] triggers 400 hosted_parameter_not_supported on RunInfra"
        );
        assert!(request.tool_choice.is_none());
        assert_eq!(
            request.prompt_cache_key.as_deref(),
            Some("runinfra-cache-key")
        );
    }

    #[test]
    fn runinfra_normalizes_reasoning_effort_per_model_family() {
        let cases: &[(&str, ReasoningEffort, Option<ReasoningEffort>)] = &[
            // Always-reasoning models (`low` / `high` / `max`):
            ("glm-5-3", ReasoningEffort::None, None),
            (
                "glm-5-3",
                ReasoningEffort::Minimal,
                Some(ReasoningEffort::Low),
            ),
            (
                "glm-5-3",
                ReasoningEffort::Medium,
                Some(ReasoningEffort::High),
            ),
            (
                "glm-5-3",
                ReasoningEffort::Xhigh,
                Some(ReasoningEffort::Max),
            ),
            (
                "glm-5-3",
                ReasoningEffort::Ultra,
                Some(ReasoningEffort::Max),
            ),
            (
                "glm-5-3-flash",
                ReasoningEffort::Ultra,
                Some(ReasoningEffort::Max),
            ),
            ("kimi-k3-1-pro", ReasoningEffort::None, None),
            (
                "kimi-k3-1-pro",
                ReasoningEffort::Ultra,
                Some(ReasoningEffort::Max),
            ),
            // DeepSeek V4.1 Flash 1017 (`none` / `low` / `high` / `xhigh` / `max`):
            (
                "deepseek-v4-1-flash-1017",
                ReasoningEffort::None,
                Some(ReasoningEffort::None),
            ),
            (
                "deepseek-v4-1-flash-1017",
                ReasoningEffort::Minimal,
                Some(ReasoningEffort::High),
            ),
            (
                "deepseek-v4-1-flash-1017",
                ReasoningEffort::Low,
                Some(ReasoningEffort::Low),
            ),
            (
                "deepseek-v4-1-flash-1017",
                ReasoningEffort::Medium,
                Some(ReasoningEffort::High),
            ),
            (
                "deepseek-v4-1-flash-1017",
                ReasoningEffort::Xhigh,
                Some(ReasoningEffort::Xhigh),
            ),
            (
                "deepseek-v4-1-flash-1017",
                ReasoningEffort::Ultra,
                Some(ReasoningEffort::Max),
            ),
            // Qwen3.8 27B (`none` / `low` / `medium` / `xhigh`):
            (
                "qwen3-8-27b",
                ReasoningEffort::None,
                Some(ReasoningEffort::None),
            ),
            (
                "qwen3-8-27b",
                ReasoningEffort::Minimal,
                Some(ReasoningEffort::Low),
            ),
            (
                "qwen3-8-27b",
                ReasoningEffort::Medium,
                Some(ReasoningEffort::Medium),
            ),
            (
                "qwen3-8-27b",
                ReasoningEffort::High,
                Some(ReasoningEffort::Xhigh),
            ),
            (
                "qwen3-8-27b",
                ReasoningEffort::Max,
                Some(ReasoningEffort::Xhigh),
            ),
            (
                "qwen3-8-27b",
                ReasoningEffort::Ultra,
                Some(ReasoningEffort::Xhigh),
            ),
            // Non-reasoning models (`["none"]` only):
            (
                "nemotron-3-5-lightning-30b",
                ReasoningEffort::None,
                Some(ReasoningEffort::None),
            ),
            ("nemotron-3-5-lightning-30b", ReasoningEffort::High, None),
            (
                "ornith-1-5-35b",
                ReasoningEffort::None,
                Some(ReasoningEffort::None),
            ),
            ("ornith-1-5-35b", ReasoningEffort::Ultra, None),
            // Unknown workspace deployment: clamps `Ultra -> Max`, passes others through:
            (
                "workspace-custom-model",
                ReasoningEffort::Ultra,
                Some(ReasoningEffort::Max),
            ),
            (
                "workspace-custom-model",
                ReasoningEffort::High,
                Some(ReasoningEffort::High),
            ),
        ];

        for &(model, input, expected) in cases {
            let mut request =
                ChatCompletionRequest::new(model, vec![ChatRequestMessage::user("hi")]);
            request.reasoning_effort = Some(input);
            provider_adapter(ModelProvider::Runinfra).sanitize_chat_request(&mut request);
            assert_eq!(
                request.reasoning_effort, expected,
                "model={model} input={input:?}"
            );
        }
    }

    #[test]
    fn runinfra_guards_nemotron_and_glm_5_3_tool_choice_and_response_format() {
        // Nemotron downgrades `tool_choice: "required"` -> `"auto"`, but keeps named function choices.
        let mut nemotron_req = ChatCompletionRequest::new(
            "nemotron-3-5-lightning-30b",
            vec![ChatRequestMessage::user("hi")],
        )
        .with_tools(vec![sample_tool()])
        .with_tool_choice(ToolChoice::required());
        provider_adapter(ModelProvider::Runinfra).sanitize_chat_request(&mut nemotron_req);
        let wire = serde_json::to_value(&nemotron_req).expect("serializes");
        assert_eq!(wire["tool_choice"], "auto");

        let mut nemotron_fn = ChatCompletionRequest::new(
            "nemotron-3-5-lightning-30b",
            vec![ChatRequestMessage::user("hi")],
        )
        .with_tools(vec![sample_tool()])
        .with_tool_choice(ToolChoice::function("lookup"));
        provider_adapter(ModelProvider::Runinfra).sanitize_chat_request(&mut nemotron_fn);
        let wire = serde_json::to_value(&nemotron_fn).expect("serializes");
        assert_eq!(wire["tool_choice"]["function"]["name"], "lookup");

        // GLM 5.3 downgrades forced `tool_choice` (`required` and named function) to `auto`
        // until `FunctionTool` supports `strict: true`; GLM 5.3 Flash keeps forced tool choice.
        for choice in [ToolChoice::required(), ToolChoice::function("lookup")] {
            let mut glm =
                ChatCompletionRequest::new("glm-5-3", vec![ChatRequestMessage::user("hi")])
                    .with_tools(vec![sample_tool()])
                    .with_tool_choice(choice);
            provider_adapter(ModelProvider::Runinfra).sanitize_chat_request(&mut glm);
            let wire = serde_json::to_value(&glm).expect("serializes");
            assert_eq!(wire["tool_choice"], "auto");
        }

        let mut glm_flash =
            ChatCompletionRequest::new("glm-5-3-flash", vec![ChatRequestMessage::user("hi")])
                .with_tools(vec![sample_tool()])
                .with_tool_choice(ToolChoice::required());
        provider_adapter(ModelProvider::Runinfra).sanitize_chat_request(&mut glm_flash);
        let wire = serde_json::to_value(&glm_flash).expect("serializes");
        assert_eq!(wire["tool_choice"], "required");

        // Structured output (`json_schema` / `json_object`) sets `reasoning_effort: none`
        // on `none`-capable models, while keeping normalized supported effort on always-reasoning models.
        let mut ds_structured = ChatCompletionRequest::new(
            "deepseek-v4-1-flash-1017",
            vec![ChatRequestMessage::user("return json")],
        );
        ds_structured.reasoning_effort = Some(ReasoningEffort::Max);
        ds_structured.response_format = Some(ResponseFormat::JsonSchema {
            json_schema: rs::ResponseFormatJsonSchema {
                description: None,
                name: "result".to_owned(),
                schema: Some(serde_json::json!({"type": "object"})),
                strict: Some(true),
            },
        });
        provider_adapter(ModelProvider::Runinfra).sanitize_chat_request(&mut ds_structured);
        assert_eq!(ds_structured.reasoning_effort, Some(ReasoningEffort::None));

        let mut glm_structured =
            ChatCompletionRequest::new("glm-5-3", vec![ChatRequestMessage::user("return json")]);
        glm_structured.reasoning_effort = Some(ReasoningEffort::Ultra);
        glm_structured.response_format = Some(ResponseFormat::JsonObject);
        provider_adapter(ModelProvider::Runinfra).sanitize_chat_request(&mut glm_structured);
        assert_eq!(glm_structured.reasoning_effort, Some(ReasoningEffort::Max));
    }

    #[test]
    fn runinfra_backfills_missing_reasoning_content_on_thinking_tool_loops() {
        let mut missing_turn = ChatRequestMessage::assistant("", "gpt-5.4", None);
        missing_turn
            .tool_calls
            .push(ToolCallRequest::function("read_file", "{}").with_id("call_1"));

        let mut existing_turn = ChatRequestMessage::assistant(
            "",
            "deepseek-v4-1-flash-1017",
            Some("existing thought".to_owned()),
        );
        existing_turn
            .tool_calls
            .push(ToolCallRequest::function("read_file", "{}").with_id("call_2"));

        let plain_turn = ChatRequestMessage::assistant("done", "gpt-5.4", None);

        let mut req = ChatCompletionRequest::new(
            "deepseek-v4-1-flash-1017",
            vec![
                ChatRequestMessage::user("hi"),
                missing_turn.clone(),
                ChatRequestMessage::tool("call_1", "ok"),
                existing_turn.clone(),
                ChatRequestMessage::tool("call_2", "ok"),
                plain_turn.clone(),
            ],
        );
        req.reasoning_effort = Some(ReasoningEffort::Max);

        provider_adapter(ModelProvider::Runinfra).sanitize_chat_request(&mut req);

        assert_eq!(req.messages[1].reasoning_content.as_deref(), Some(""));
        assert_eq!(
            req.messages[3].reasoning_content.as_deref(),
            Some("existing thought")
        );
        assert_eq!(req.messages[5].reasoning_content, None);

        // When reasoning is disabled (`none`), no backfill occurs.
        let mut disabled = ChatCompletionRequest::new(
            "deepseek-v4-1-flash-1017",
            vec![
                ChatRequestMessage::user("hi"),
                missing_turn,
                ChatRequestMessage::tool("call_1", "ok"),
            ],
        );
        disabled.reasoning_effort = Some(ReasoningEffort::None);
        provider_adapter(ModelProvider::Runinfra).sanitize_chat_request(&mut disabled);
        assert_eq!(disabled.messages[1].reasoning_content, None);
    }

    #[test]
    fn runinfra_messages_default_headers_and_sanitization() {
        let mut chat_headers = HeaderMap::new();
        let chat_cfg = SamplerConfig {
            provider: ModelProvider::Runinfra,
            api_backend: ApiBackend::ChatCompletions,
            ..Default::default()
        };
        provider_adapter(ModelProvider::Runinfra)
            .apply_default_headers(&mut chat_headers, &chat_cfg);
        assert!(chat_headers.get("anthropic-version").is_none());

        let mut msg_headers = HeaderMap::new();
        msg_headers.insert("x-grok-session-id", HeaderValue::from_static("leak"));
        let msg_cfg = SamplerConfig {
            provider: ModelProvider::Runinfra,
            api_backend: ApiBackend::Messages,
            ..Default::default()
        };
        provider_adapter(ModelProvider::Runinfra).apply_default_headers(&mut msg_headers, &msg_cfg);
        assert!(msg_headers.get("x-grok-session-id").is_none());
        assert_eq!(
            msg_headers
                .get("anthropic-version")
                .and_then(|value| value.to_str().ok()),
            Some(ANTHROPIC_VERSION)
        );

        let mut request = MessagesRequest {
            model: "glm-5-3".to_owned(),
            max_tokens: 4096,
            messages: vec![Message {
                role: MessageRole::Assistant,
                content: MessageContent::Blocks(vec![
                    ContentBlock::Thinking {
                        thinking: "unsigned".to_owned(),
                        signature: String::new(),
                    },
                    ContentBlock::Text {
                        text: "answer".to_owned(),
                        cache_control: None,
                    },
                ]),
            }],
            tools: Some(vec![
                ToolParam::server("web_search_20250305", "web_search"),
                ToolParam {
                    defer_loading: Some(true),
                    cache_control: Some(CacheControl::ephemeral()),
                    ..ToolParam::client(
                        "read_file".to_owned(),
                        None,
                        serde_json::json!({"type": "object"}),
                    )
                },
            ]),
            thinking: Some(ThinkingConfig::Disabled),
            output_config: Some(OutputConfig {
                effort: Some("ultra".to_owned()),
                format: None,
            }),
            cache_control: Some(CacheControl::ephemeral()),
            context_management: Some(serde_json::json!({"edits": []})),
            ..Default::default()
        };

        provider_adapter(ModelProvider::Runinfra).sanitize_messages_request(&mut request);

        assert!(request.cache_control.is_none());
        assert!(request.context_management.is_none());
        assert!(
            request.thinking.is_none(),
            "glm-5-3 cannot disable thinking"
        );
        assert_eq!(
            request
                .output_config
                .as_ref()
                .and_then(|cfg| cfg.effort.as_deref()),
            Some("max")
        );
        let tools = request.tools.as_ref().expect("client tool preserved");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "read_file");
        assert!(tools[0].defer_loading.is_none());
        assert!(tools[0].cache_control.is_none());
        let MessageContent::Blocks(blocks) = &request.messages[0].content else {
            panic!("expected blocks");
        };
        assert_eq!(blocks.len(), 1, "unsigned thinking block must be stripped");

        // Nemotron Messages downgrades `tool_choice: any` to `auto`.
        let mut nemotron_msg = MessagesRequest {
            model: "nemotron-3-5-lightning-30b".to_owned(),
            max_tokens: 4096,
            tools: Some(vec![ToolParam::client(
                "read_file".to_owned(),
                None,
                serde_json::json!({"type": "object"}),
            )]),
            tool_choice: Some(ToolChoiceParam::Any),
            ..Default::default()
        };
        provider_adapter(ModelProvider::Runinfra).sanitize_messages_request(&mut nemotron_msg);
        assert!(matches!(
            nemotron_msg.tool_choice,
            Some(ToolChoiceParam::Auto)
        ));
    }
}
