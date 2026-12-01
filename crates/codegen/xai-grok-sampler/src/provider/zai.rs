//! Z AI (Zhipu GLM) transport policy.
//!
//! Covers Z AI's OpenAI-compatible Chat Completions endpoints
//! (`/api/coding/paas/v4` and `/api/paas/v4`) and Anthropic-compatible
//! Messages endpoint (`/api/anthropic`). Strictly credential-free.

use reqwest::header::{HeaderMap, HeaderValue};
use xai_grok_sampling_types::messages::{MessagesRequest, ThinkingConfig};
use xai_grok_sampling_types::rs::ResponseFormat;
use xai_grok_sampling_types::{
    ApiBackend, ChatCompletionRequest, ChatThinkingMode, ChatThinkingType, ModelProvider,
    ReasoningEffort, ToolChoice,
};

use crate::config::SamplerConfig;

use super::{
    ANTHROPIC_VERSION, ProviderAdapter, strip_foreign_chat_extensions,
    strip_unsigned_anthropic_thinking_blocks,
};

/// Z AI GLM transport adapter (Chat Completions and Anthropic Messages).
///
/// Enforces GLM model-family thinking and `reasoning_effort` contracts,
/// Preserved Thinking (`clear_thinking: false`) for KV cache reuse,
/// `tool_stream: true` on tool-streaming GLM models, Z AI sampling and
/// `max_tokens` bounds, `tool_choice` / `response_format` compatibility,
/// cross-provider `reasoning_content` hygiene, and Anthropic Messages
/// header/thinking invariants.
#[derive(Debug)]
pub struct ZaiProvider;

impl ProviderAdapter for ZaiProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Zai
    }

    /// Pin `anthropic-version` on Z AI's Anthropic-compatible Messages
    /// endpoint (`/api/anthropic`) without overriding an explicit model
    /// `extra_headers` pin, and always strip xAI-private `x-grok-*` headers.
    fn apply_default_headers(&self, headers: &mut HeaderMap, config: &SamplerConfig) {
        self.sanitize_headers(headers);
        if config.api_backend != ApiBackend::Messages {
            return;
        }
        headers
            .entry("anthropic-version")
            .or_insert_with(|| HeaderValue::from_static(ANTHROPIC_VERSION));
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        strip_foreign_chat_extensions(request, ModelProvider::Zai);
        request.service_tier = None;

        // Cross-provider `reasoning_content` hygiene BEFORE clearing internal
        // per-message `model_id` metadata: when targeting a GLM model, keep
        // same-family GLM `reasoning_content` byte-for-byte intact for
        // Preserved Thinking & KV cache hits, and strip foreign-model
        // `reasoning_content` from mid-session provider switches.
        let request_is_glm = request.model.as_deref().is_some_and(is_glm_model_slug);
        for message in &mut request.messages {
            if request_is_glm
                && let Some(msg_model) = message.model_id.as_deref()
                && !msg_model.trim().is_empty()
                && !is_glm_model_slug(msg_model)
            {
                message.reasoning_content = None;
            }
            message.model_id = None;
        }

        let caps = ZaiModelCapabilities::for_model(request.model.as_deref());
        let explicitly_disabled_thinking = matches!(
            request.thinking,
            Some(ChatThinkingMode {
                thinking_type: ChatThinkingType::Disabled,
                ..
            })
        );

        match caps.thinking_family {
            ZaiThinkingFamily::ForcedThreeTier => {
                // GLM-5.3, GLM-5.3-Flash/FlashX, and GLM-5.4 enforce thinking
                // (`thinking.type: "disabled"` returns HTTP 400). Always emit
                // preserved thinking (`clear_thinking: false`) and clamp any
                // explicit effort onto Standard API's strict `low`/`high`/`max`
                // set (never sending `"medium"` or `"none"`).
                request.thinking = Some(ChatThinkingMode::enabled());
                request.reasoning_effort = request
                    .reasoning_effort
                    .map(normalize_strict_three_tier_effort);
            }
            ZaiThinkingFamily::ToggleableWithEffort => {
                if matches!(
                    request.reasoning_effort,
                    Some(ReasoningEffort::None | ReasoningEffort::Minimal)
                ) || (request.reasoning_effort.is_none() && explicitly_disabled_thinking)
                {
                    request.thinking = Some(chat_thinking_disabled());
                    request.reasoning_effort = None;
                } else {
                    // Always emit `clear_thinking: false` when thinking is
                    // active so Standard API (`/api/paas/v4`) preserves KV
                    // cache even when `reasoning_effort` is omitted.
                    request.thinking = Some(ChatThinkingMode::enabled());
                    request.reasoning_effort = request.reasoning_effort.map(normalize_glm52_effort);
                }
            }
            ZaiThinkingFamily::ToggleableBinary => {
                if matches!(
                    request.reasoning_effort,
                    Some(ReasoningEffort::None | ReasoningEffort::Minimal)
                ) || (request.reasoning_effort.is_none() && explicitly_disabled_thinking)
                {
                    request.thinking = Some(chat_thinking_disabled());
                } else {
                    request.thinking = Some(ChatThinkingMode::enabled());
                }
                // `reasoning_effort` is unsupported before GLM-5.2.
                request.reasoning_effort = None;
            }
            ZaiThinkingFamily::NonThinking => {
                request.thinking = None;
                request.reasoning_effort = None;
            }
        }

        let has_tools = request
            .tools
            .as_ref()
            .is_some_and(|tools| !tools.is_empty());

        // Enable incremental tool-argument streaming (`tool_stream: true`) on
        // supported GLM-4.6+/GLM-5+ models whenever tools are attached, unless
        // a caller explicitly disabled it (`Some(false)`).
        request.tool_stream = if has_tools && caps.supports_tool_stream {
            match request.tool_stream {
                Some(false) => None,
                _ => Some(true),
            }
        } else {
            None
        };

        // Z AI Chat Completions only documents `tool_choice: "auto"`.
        // Compaction and similar callers may pass `"none"` with tools present;
        // omit `tool_choice` while keeping `tools` intact to preserve the KV
        // prefix cache. Normalize unsupported forced choices to `"auto"`.
        if !has_tools {
            request.tool_choice = None;
        } else if let Some(choice) = request.tool_choice.as_ref() {
            match choice {
                ToolChoice::Preset(preset) if preset.eq_ignore_ascii_case("auto") => {}
                ToolChoice::Preset(preset) if preset.eq_ignore_ascii_case("none") => {
                    request.tool_choice = None;
                }
                other => {
                    tracing::debug!(
                        ?other,
                        model = request.model.as_deref().unwrap_or(""),
                        "normalizing unsupported Z AI tool_choice to auto"
                    );
                    request.tool_choice = Some(ToolChoice::auto());
                }
            }
        }

        // Z AI Chat Completions supports only `text` and `json_object`, never
        // `json_schema` (HTTP 400). Shell turns already route structured output
        // through the `StructuredOutput` tool; strip here as defense-in-depth.
        if matches!(
            request.response_format,
            Some(ResponseFormat::JsonSchema { .. })
        ) {
            request.response_format = None;
        }

        // Enforce Z AI documented sampling bounds (`temperature` in [0.0, 1.0],
        // `top_p` in [0.01, 1.0]) and per-model `max_tokens` ceiling.
        if let Some(temp) = request.temperature {
            request.temperature = temp.is_finite().then(|| temp.clamp(0.0, 1.0));
        }
        if let Some(top_p) = request.top_p {
            request.top_p = top_p.is_finite().then(|| top_p.clamp(0.01, 1.0));
        }
        if let Some(cap) = caps.max_output_tokens
            && let Some(max_tokens) = request.max_tokens.as_mut()
        {
            *max_tokens = (*max_tokens).min(cap);
        }
    }

    fn sanitize_messages_request(&self, request: &mut MessagesRequest) {
        // Strict Anthropic-compatible bridges reject unsigned thinking blocks
        // (for example after switching mid-session from Chat Completions).
        strip_unsigned_anthropic_thinking_blocks(request);

        // Z AI's Anthropic-compatible endpoint does not support Anthropic's
        // server-side `context_management` compaction beta.
        request.context_management = None;

        if let Some(temp) = request.temperature {
            request.temperature = temp.is_finite().then(|| temp.clamp(0.0, 1.0));
        }
        if let Some(top_p) = request.top_p {
            request.top_p = top_p.is_finite().then(|| top_p.clamp(0.01, 1.0));
        }

        let caps = ZaiModelCapabilities::for_model(Some(&request.model));
        if let Some(cap) = caps.max_output_tokens
            && request.max_tokens > cap
        {
            request.max_tokens = cap;
        }

        match caps.thinking_family {
            ZaiThinkingFamily::NonThinking => {
                request.thinking = None;
                if let Some(output_config) = request.output_config.as_mut() {
                    output_config.effort = None;
                    if output_config.format.is_none() {
                        request.output_config = None;
                    }
                }
            }
            ZaiThinkingFamily::ForcedThreeTier => {
                // Forced-thinking models (`glm-5.3*`, `glm-5.4*`) reject
                // disabled thinking; drop explicit `Disabled` so thinking stays on.
                if matches!(request.thinking, Some(ThinkingConfig::Disabled)) {
                    request.thinking = None;
                }
                if let Some(output_config) = request.output_config.as_mut() {
                    if let Some(raw_effort) = output_config.effort.as_deref() {
                        output_config.effort =
                            raw_effort.parse::<ReasoningEffort>().ok().map(|effort| {
                                normalize_strict_three_tier_effort(effort)
                                    .as_str()
                                    .to_owned()
                            });
                    }
                    if output_config.effort.is_none() && output_config.format.is_none() {
                        request.output_config = None;
                    }
                }
            }
            ZaiThinkingFamily::ToggleableWithEffort => {
                if let Some(output_config) = request.output_config.as_mut() {
                    if let Some(raw_effort) = output_config.effort.as_deref() {
                        match raw_effort.parse::<ReasoningEffort>().ok() {
                            Some(ReasoningEffort::None | ReasoningEffort::Minimal) => {
                                output_config.effort = None;
                                request.thinking = Some(ThinkingConfig::Disabled);
                            }
                            Some(effort) => {
                                output_config.effort =
                                    Some(normalize_glm52_effort(effort).as_str().to_owned());
                            }
                            None => {
                                output_config.effort = None;
                            }
                        }
                    }
                    if output_config.effort.is_none() && output_config.format.is_none() {
                        request.output_config = None;
                    }
                }
            }
            ZaiThinkingFamily::ToggleableBinary => {
                if let Some(output_config) = request.output_config.as_mut() {
                    if let Some(raw_effort) = output_config.effort.as_deref()
                        && matches!(
                            raw_effort.parse::<ReasoningEffort>().ok(),
                            Some(ReasoningEffort::None | ReasoningEffort::Minimal)
                        )
                    {
                        request.thinking = Some(ThinkingConfig::Disabled);
                    }
                    output_config.effort = None;
                    if output_config.format.is_none() {
                        request.output_config = None;
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ZaiThinkingFamily {
    /// `glm-5.3*`, `glm-5.4*`, and future `glm-5.5+`/`glm-6+`: forced thinking
    /// with strict 3-tier effort (`low` | `high` | `max`).
    ForcedThreeTier,
    /// `glm-5.2*`: toggleable thinking + `reasoning_effort`.
    ToggleableWithEffort,
    /// `glm-5.1*`, `glm-5`, `glm-5-turbo`, `glm-5v-turbo`, `glm-4.7*`,
    /// `glm-4.6*`, `glm-4.5*`: binary thinking toggle only (`reasoning_effort`
    /// omitted).
    ToggleableBinary,
    /// `glm-4-32b*`, `glm-ocr*`, or non-thinking / unknown models.
    NonThinking,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ZaiModelCapabilities {
    thinking_family: ZaiThinkingFamily,
    supports_tool_stream: bool,
    max_output_tokens: Option<u32>,
}

impl ZaiModelCapabilities {
    fn for_model(model: Option<&str>) -> Self {
        let Some(model) = model else {
            return Self {
                thinking_family: ZaiThinkingFamily::NonThinking,
                supports_tool_stream: false,
                max_output_tokens: None,
            };
        };
        let slug = normalize_glm_slug(model);

        if is_glm6_plus(&slug) {
            return Self {
                thinking_family: ZaiThinkingFamily::ForcedThreeTier,
                supports_tool_stream: true,
                max_output_tokens: Some(131_072),
            };
        }

        if let Some(minor) = parse_glm5_minor(&slug) {
            let thinking_family = if minor >= 3 {
                ZaiThinkingFamily::ForcedThreeTier
            } else if minor == 2 {
                ZaiThinkingFamily::ToggleableWithEffort
            } else {
                ZaiThinkingFamily::ToggleableBinary
            };
            return Self {
                thinking_family,
                supports_tool_stream: true,
                max_output_tokens: Some(131_072),
            };
        }

        if slug == "glm-5"
            || slug.starts_with("glm-5-")
            || slug.starts_with("glm-5_")
            || slug.starts_with("glm-5v")
        {
            return Self {
                thinking_family: ZaiThinkingFamily::ToggleableBinary,
                supports_tool_stream: true,
                max_output_tokens: Some(131_072),
            };
        }

        if slug.starts_with("glm-4.7") {
            return Self {
                thinking_family: ZaiThinkingFamily::ToggleableBinary,
                supports_tool_stream: true,
                max_output_tokens: Some(131_072),
            };
        }

        if slug.starts_with("glm-4.6v") {
            return Self {
                thinking_family: ZaiThinkingFamily::ToggleableBinary,
                supports_tool_stream: false,
                max_output_tokens: None,
            };
        }

        if slug.starts_with("glm-4.6") {
            return Self {
                thinking_family: ZaiThinkingFamily::ToggleableBinary,
                supports_tool_stream: true,
                max_output_tokens: Some(131_072),
            };
        }

        if slug.starts_with("glm-4.5v") {
            return Self {
                thinking_family: ZaiThinkingFamily::ToggleableBinary,
                supports_tool_stream: false,
                max_output_tokens: Some(16_384),
            };
        }

        if slug.starts_with("glm-4.5") {
            return Self {
                thinking_family: ZaiThinkingFamily::ToggleableBinary,
                supports_tool_stream: false,
                max_output_tokens: Some(98_304),
            };
        }

        if slug.starts_with("glm-4-32b") {
            return Self {
                thinking_family: ZaiThinkingFamily::NonThinking,
                supports_tool_stream: false,
                max_output_tokens: Some(16_384),
            };
        }

        Self {
            thinking_family: ZaiThinkingFamily::NonThinking,
            supports_tool_stream: false,
            max_output_tokens: None,
        }
    }
}

fn normalize_glm_slug(model: &str) -> String {
    let lower = model.trim().to_ascii_lowercase();
    let slug = lower.rsplit(['/', ':']).next().unwrap_or(lower.as_str());
    if let Some(rest) = slug.strip_prefix("glm-5p")
        && rest.starts_with(|c: char| c.is_ascii_digit())
    {
        return format!("glm-5.{rest}");
    }
    if let Some(rest) = slug.strip_prefix("glm-5-")
        && let Some(digit) = rest.chars().next()
        && matches!(digit, '1' | '2' | '3' | '4')
        && rest
            .as_bytes()
            .get(1)
            .is_none_or(|b| matches!(b, b'-' | b'_' | b'v'))
    {
        return format!("glm-5.{rest}");
    }
    slug.to_owned()
}

fn is_glm_model_slug(model: &str) -> bool {
    normalize_glm_slug(model).starts_with("glm-")
}

fn parse_glm5_minor(slug: &str) -> Option<u32> {
    let after_dot = slug.strip_prefix("glm-5.")?;
    let digits_len = after_dot
        .bytes()
        .take_while(|byte| byte.is_ascii_digit())
        .count();
    if digits_len == 0 {
        return None;
    }
    after_dot[..digits_len].parse::<u32>().ok()
}

fn is_glm6_plus(slug: &str) -> bool {
    let Some(rest) = slug.strip_prefix("glm-") else {
        return false;
    };
    let digits_len = rest
        .bytes()
        .take_while(|byte| byte.is_ascii_digit())
        .count();
    if digits_len == 0 {
        return false;
    }
    rest[..digits_len]
        .parse::<u32>()
        .is_ok_and(|major| major >= 6)
}

fn chat_thinking_disabled() -> ChatThinkingMode {
    ChatThinkingMode {
        thinking_type: ChatThinkingType::Disabled,
        clear_thinking: None,
    }
}

/// Normalize `reasoning_effort` onto GLM-5.3 / GLM-5.4's strict Standard API
/// set (`low` | `high` | `max`), avoiding HTTP 400 on `"medium"` / `"none"` /
/// `"minimal"` / `"xhigh"` / `"ultra"`.
fn normalize_strict_three_tier_effort(effort: ReasoningEffort) -> ReasoningEffort {
    match effort {
        ReasoningEffort::None | ReasoningEffort::Minimal | ReasoningEffort::Low => {
            ReasoningEffort::Low
        }
        ReasoningEffort::Medium | ReasoningEffort::High => ReasoningEffort::High,
        ReasoningEffort::Xhigh | ReasoningEffort::Max | ReasoningEffort::Ultra => {
            ReasoningEffort::Max
        }
    }
}

/// Normalize enabled `reasoning_effort` on GLM-5.2 (keeps wire tiers while
/// folding Open Grok-internal `ultra` onto `max`).
fn normalize_glm52_effort(effort: ReasoningEffort) -> ReasoningEffort {
    match effort {
        ReasoningEffort::Ultra => ReasoningEffort::Max,
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::provider_adapter;
    use xai_grok_sampling_types::ChatReasoningConfig;
    use xai_grok_sampling_types::messages::{
        ContentBlock, Message, MessageContent, MessageRole, OutputConfig, OutputFormat,
    };
    use xai_grok_sampling_types::rs::ResponseFormatJsonSchema;
    use xai_grok_sampling_types::types::{ChatRequestMessage, ToolDefinition};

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
    fn zai_sanitizes_internal_metadata_but_keeps_reasoning_and_function_tools() {
        let assistant = ChatRequestMessage::assistant("previous turn", "glm-5.2", None);
        let mut request = ChatCompletionRequest::new("glm-5.2", vec![assistant]);
        request.temperature = Some(0.7);
        request.top_p = Some(0.95);
        request.reasoning_effort = Some(ReasoningEffort::High);
        request.service_tier = Some("priority".to_owned());
        request.tools = Some(vec![sample_tool()]);

        provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut request);

        assert!(
            request
                .messages
                .iter()
                .all(|message| message.model_id.is_none())
        );
        assert_eq!(request.service_tier, None);
        assert_eq!(request.reasoning_effort, Some(ReasoningEffort::High));
        assert_eq!(request.thinking, Some(ChatThinkingMode::enabled()));
        assert_eq!(request.tool_stream, Some(true));
        assert_eq!(request.temperature, Some(0.7));
        assert_eq!(request.top_p, Some(0.95));
        let wire = serde_json::to_value(&request).expect("serializes");
        assert!(wire["messages"][0].get("model_id").is_none());
        assert_eq!(wire["reasoning_effort"], "high");
        assert_eq!(
            wire["thinking"],
            serde_json::json!({"type": "enabled", "clear_thinking": false})
        );
        assert_eq!(wire["tool_stream"], true);
        assert_eq!(wire["tools"][0]["type"], "function");
        assert_eq!(wire["tools"][0]["function"]["name"], "lookup");
    }

    #[test]
    fn zai_forced_thinking_models_never_disable_or_send_medium_effort() {
        for model in [
            "glm-5.4",
            "glm-5.3",
            "glm-5.3-flash",
            "glm-5.3-flashx",
            "glm-5.3-flashx-legal",
            "GLM-5.4-preview",
        ] {
            for (input, expected) in [
                (ReasoningEffort::None, ReasoningEffort::Low),
                (ReasoningEffort::Minimal, ReasoningEffort::Low),
                (ReasoningEffort::Low, ReasoningEffort::Low),
                (ReasoningEffort::Medium, ReasoningEffort::High),
                (ReasoningEffort::High, ReasoningEffort::High),
                (ReasoningEffort::Xhigh, ReasoningEffort::Max),
                (ReasoningEffort::Max, ReasoningEffort::Max),
                (ReasoningEffort::Ultra, ReasoningEffort::Max),
            ] {
                let mut request =
                    ChatCompletionRequest::new(model, vec![ChatRequestMessage::user("hi")]);
                request.thinking = Some(chat_thinking_disabled());
                request.reasoning_effort = Some(input);

                provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut request);

                assert_eq!(
                    request.thinking,
                    Some(ChatThinkingMode::enabled()),
                    "{model} must keep preserved thinking enabled for {input:?}"
                );
                assert_eq!(
                    request.reasoning_effort,
                    Some(expected),
                    "{model} effort normalization for {input:?}"
                );
            }

            // Unspecified effort keeps `reasoning_effort` omitted while still
            // sending explicit `clear_thinking: false` for KV cache safety.
            let mut unset = ChatCompletionRequest::new(model, vec![ChatRequestMessage::user("hi")]);
            unset.thinking = Some(chat_thinking_disabled());
            provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut unset);
            assert_eq!(unset.thinking, Some(ChatThinkingMode::enabled()));
            assert_eq!(unset.reasoning_effort, None);
        }
    }

    #[test]
    fn zai_glm52_and_pre52_and_non_thinking_follow_family_rules() {
        // GLM-5.2: None/Minimal disable thinking and omit reasoning_effort.
        for off in [ReasoningEffort::None, ReasoningEffort::Minimal] {
            let mut request =
                ChatCompletionRequest::new("glm-5.2", vec![ChatRequestMessage::user("hi")]);
            request.reasoning_effort = Some(off);
            provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut request);
            let wire = serde_json::to_value(&request).expect("serializes");
            assert_eq!(wire["thinking"], serde_json::json!({"type": "disabled"}));
            assert!(wire.get("reasoning_effort").is_none());
        }

        // GLM-5.2 with unset effort still sends `clear_thinking: false` so
        // Standard API preserves KV cache.
        let mut unset_52 =
            ChatCompletionRequest::new("glm-5.2", vec![ChatRequestMessage::user("hi")]);
        provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut unset_52);
        assert_eq!(unset_52.thinking, Some(ChatThinkingMode::enabled()));
        assert_eq!(unset_52.reasoning_effort, None);

        // GLM-5.2 maps Ultra -> Max while preserving High/Max.
        let mut ultra_52 =
            ChatCompletionRequest::new("glm-5.2", vec![ChatRequestMessage::user("hi")]);
        ultra_52.reasoning_effort = Some(ReasoningEffort::Ultra);
        provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut ultra_52);
        assert_eq!(ultra_52.thinking, Some(ChatThinkingMode::enabled()));
        assert_eq!(ultra_52.reasoning_effort, Some(ReasoningEffort::Max));

        // Pre-GLM-5.2 thinking models: always omit `reasoning_effort`, toggle
        // `thinking` cleanly.
        for model in [
            "glm-5.1",
            "glm-5",
            "glm-5-turbo",
            "glm-5v-turbo",
            "glm-4.7",
            "glm-4.7-flash",
            "glm-4.6",
            "glm-4.6v",
            "glm-4.5",
            "glm-4.5-air",
            "glm-4.5v",
        ] {
            let mut enabled =
                ChatCompletionRequest::new(model, vec![ChatRequestMessage::user("hi")]);
            enabled.reasoning_effort = Some(ReasoningEffort::High);
            provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut enabled);
            assert_eq!(
                enabled.thinking,
                Some(ChatThinkingMode::enabled()),
                "{model}"
            );
            assert_eq!(enabled.reasoning_effort, None, "{model}");

            let mut unset = ChatCompletionRequest::new(model, vec![ChatRequestMessage::user("hi")]);
            provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut unset);
            assert_eq!(unset.thinking, Some(ChatThinkingMode::enabled()), "{model}");
            assert_eq!(unset.reasoning_effort, None, "{model}");

            let mut disabled =
                ChatCompletionRequest::new(model, vec![ChatRequestMessage::user("hi")]);
            disabled.reasoning_effort = Some(ReasoningEffort::None);
            provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut disabled);
            assert_eq!(disabled.thinking, Some(chat_thinking_disabled()), "{model}");
            assert_eq!(disabled.reasoning_effort, None, "{model}");
        }

        // Non-thinking models omit both `thinking` and `reasoning_effort`.
        for model in ["glm-4-32b-0414-128k", "glm-ocr", "mystery-model"] {
            let mut request =
                ChatCompletionRequest::new(model, vec![ChatRequestMessage::user("hi")]);
            request.reasoning_effort = Some(ReasoningEffort::High);
            request.thinking = Some(ChatThinkingMode::enabled());
            provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut request);
            assert_eq!(request.thinking, None, "{model}");
            assert_eq!(request.reasoning_effort, None, "{model}");
        }
    }

    #[test]
    fn zai_tool_stream_requires_supported_model_and_non_empty_tools() {
        for supported in [
            "glm-5.4",
            "glm-5.3-flash",
            "glm-5v-turbo",
            "glm-4.7",
            "glm-4.6",
        ] {
            let mut with_tools =
                ChatCompletionRequest::new(supported, vec![ChatRequestMessage::user("hi")])
                    .with_tools(vec![sample_tool()]);
            provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut with_tools);
            assert_eq!(with_tools.tool_stream, Some(true), "{supported}");

            let mut no_tools =
                ChatCompletionRequest::new(supported, vec![ChatRequestMessage::user("hi")]);
            provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut no_tools);
            assert_eq!(no_tools.tool_stream, None, "{supported}");

            let mut opted_out =
                ChatCompletionRequest::new(supported, vec![ChatRequestMessage::user("hi")])
                    .with_tools(vec![sample_tool()]);
            opted_out.tool_stream = Some(false);
            provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut opted_out);
            assert_eq!(opted_out.tool_stream, None, "{supported}");
        }

        for unsupported in ["glm-4.6v", "glm-4.5", "glm-4.5v", "glm-4-32b-0414-128k"] {
            let mut with_tools =
                ChatCompletionRequest::new(unsupported, vec![ChatRequestMessage::user("hi")])
                    .with_tools(vec![sample_tool()]);
            provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut with_tools);
            assert_eq!(with_tools.tool_stream, None, "{unsupported}");
        }
    }

    #[test]
    fn zai_sanitizes_tool_choice_response_format_sampling_max_tokens_and_foreign_fields() {
        // `tool_choice: "none"` with tools present is stripped while keeping
        // `tools` intact for KV prefix cache reuse.
        let mut none_choice =
            ChatCompletionRequest::new("glm-5.4", vec![ChatRequestMessage::user("compact")])
                .with_tools(vec![sample_tool()])
                .with_tool_choice(ToolChoice::none());
        none_choice.temperature = Some(1.6);
        none_choice.top_p = Some(0.0);
        none_choice.max_tokens = Some(200_000);
        none_choice.reasoning = Some(ChatReasoningConfig::effort(ReasoningEffort::High));
        none_choice.prompt_cache_key = Some("foreign-key".to_owned());
        none_choice.reasoning_history = Some("preserved".to_owned());
        none_choice.response_format = Some(ResponseFormat::JsonSchema {
            json_schema: ResponseFormatJsonSchema {
                description: None,
                name: "structured".to_owned(),
                schema: Some(serde_json::json!({"type": "object"})),
                strict: Some(true),
            },
        });

        provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut none_choice);

        assert!(none_choice.tool_choice.is_none());
        assert!(none_choice.tools.as_ref().is_some_and(|t| t.len() == 1));
        assert_eq!(none_choice.temperature, Some(1.0));
        assert_eq!(none_choice.top_p, Some(0.01));
        assert_eq!(none_choice.max_tokens, Some(131_072));
        assert!(none_choice.response_format.is_none());
        assert!(none_choice.reasoning.is_none());
        assert!(none_choice.prompt_cache_key.is_none());
        assert!(none_choice.reasoning_history.is_none());

        // Forced tool choices normalize to `auto`, while `json_object` stays.
        let mut required =
            ChatCompletionRequest::new("glm-4.5", vec![ChatRequestMessage::user("hi")])
                .with_tools(vec![sample_tool()])
                .with_tool_choice(ToolChoice::required());
        required.temperature = Some(-0.5);
        required.top_p = Some(1.5);
        required.max_tokens = Some(150_000);
        required.response_format = Some(ResponseFormat::JsonObject);

        provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut required);

        assert!(matches!(
            required.tool_choice,
            Some(ToolChoice::Preset(ref preset)) if preset == "auto"
        ));
        assert_eq!(required.temperature, Some(0.0));
        assert_eq!(required.top_p, Some(1.0));
        assert_eq!(required.max_tokens, Some(98_304));
        assert!(matches!(
            required.response_format,
            Some(ResponseFormat::JsonObject)
        ));

        // 16K output ceilings on glm-4.5v and glm-4-32b-0414-128k, and
        // specific-function `tool_choice` normalized to `auto`.
        for model in ["glm-4.5v", "glm-4-32b-0414-128k"] {
            let mut capped =
                ChatCompletionRequest::new(model, vec![ChatRequestMessage::user("hi")])
                    .with_tools(vec![sample_tool()])
                    .with_tool_choice(ToolChoice::function("lookup"));
            capped.max_tokens = Some(65_536);
            capped.temperature = Some(f32::NAN);
            provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut capped);
            assert_eq!(capped.max_tokens, Some(16_384), "{model}");
            assert_eq!(capped.temperature, None, "{model}");
            assert!(matches!(
                capped.tool_choice,
                Some(ToolChoice::Preset(ref preset)) if preset == "auto"
            ));
        }

        // `tool_choice` without tools is omitted.
        let mut orphan_choice =
            ChatCompletionRequest::new("glm-5.4", vec![ChatRequestMessage::user("hi")])
                .with_tool_choice(ToolChoice::auto());
        provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut orphan_choice);
        assert!(orphan_choice.tool_choice.is_none());
    }

    #[test]
    fn zai_cross_provider_reasoning_hygiene_preserves_glm_and_strips_foreign() {
        let glm_turn = ChatRequestMessage::assistant(
            "glm answer",
            "glm-5.3",
            Some("exact glm reasoning".to_owned()),
        );
        let zai_prefixed_glm = ChatRequestMessage::assistant(
            "glm prefixed answer",
            "zai:glm-5.2",
            Some("preserved prefixed glm reasoning".to_owned()),
        );
        let foreign_codex = ChatRequestMessage::assistant(
            "codex answer",
            "gpt-5.4",
            Some("foreign codex reasoning".to_owned()),
        );
        let foreign_xai = ChatRequestMessage::assistant(
            "grok answer",
            "grok-4.6",
            Some("foreign grok reasoning".to_owned()),
        );
        let mut legacy_unattributed =
            ChatRequestMessage::assistant("legacy answer", "", Some("legacy thoughts".to_owned()));
        legacy_unattributed.model_id = None;

        let mut request = ChatCompletionRequest::new(
            "glm-5.4",
            vec![
                glm_turn,
                zai_prefixed_glm,
                foreign_codex,
                foreign_xai,
                legacy_unattributed,
            ],
        );

        provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut request);

        assert!(request.messages.iter().all(|m| m.model_id.is_none()));
        assert_eq!(
            request.messages[0].reasoning_content.as_deref(),
            Some("exact glm reasoning")
        );
        assert_eq!(
            request.messages[1].reasoning_content.as_deref(),
            Some("preserved prefixed glm reasoning")
        );
        assert_eq!(request.messages[2].reasoning_content, None);
        assert_eq!(request.messages[3].reasoning_content, None);
        assert_eq!(
            request.messages[4].reasoning_content.as_deref(),
            Some("legacy thoughts")
        );
    }

    #[test]
    fn zai_default_headers_pin_anthropic_version_only_on_messages() {
        fn headers_for(backend: ApiBackend, pinned: Option<&str>) -> HeaderMap {
            let mut headers = HeaderMap::new();
            headers.insert("x-grok-session-id", HeaderValue::from_static("private"));
            if let Some(pinned) = pinned {
                headers.insert(
                    "anthropic-version",
                    HeaderValue::from_str(pinned).expect("valid header"),
                );
            }
            provider_adapter(ModelProvider::Zai).apply_default_headers(
                &mut headers,
                &SamplerConfig {
                    max_request_bytes: None,
                    api_key: Some("test-key".to_owned()),
                    base_url: "https://api.z.ai/api/anthropic".to_owned(),
                    model: "glm-5.4".to_owned(),
                    max_completion_tokens: None,
                    temperature: None,
                    top_p: None,
                    api_backend: backend,
                    provider: ModelProvider::Zai,
                    auth_scheme: crate::config::AuthScheme::Bearer,
                    extra_headers: indexmap::IndexMap::new(),
                    query_params: indexmap::IndexMap::new(),
                    env_http_headers: indexmap::IndexMap::new(),
                    context_window: 1_000_000,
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
                    client_version: None,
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
                },
            );
            headers
        }

        let messages = headers_for(ApiBackend::Messages, None);
        assert_eq!(
            messages
                .get("anthropic-version")
                .and_then(|v| v.to_str().ok()),
            Some(ANTHROPIC_VERSION)
        );
        assert!(messages.get("x-grok-session-id").is_none());

        let pinned = headers_for(ApiBackend::Messages, Some("2024-10-22"));
        assert_eq!(
            pinned
                .get("anthropic-version")
                .and_then(|v| v.to_str().ok()),
            Some("2024-10-22")
        );

        let chat = headers_for(ApiBackend::ChatCompletions, None);
        assert!(chat.get("anthropic-version").is_none());
        assert!(chat.get("x-grok-session-id").is_none());
    }

    #[test]
    fn zai_sanitize_messages_request_strips_unsigned_thinking_and_guards_families() {
        let mut forced = MessagesRequest {
            model: "glm-5.3".to_owned(),
            max_tokens: 200_000,
            temperature: Some(1.4),
            top_p: Some(0.0),
            thinking: Some(ThinkingConfig::Disabled),
            context_management: Some(serde_json::json!({"edits": []})),
            output_config: Some(OutputConfig {
                effort: Some("medium".to_owned()),
                format: None,
            }),
            messages: vec![Message {
                role: MessageRole::Assistant,
                content: MessageContent::Blocks(vec![
                    ContentBlock::Thinking {
                        thinking: "unsigned chat thought".to_owned(),
                        signature: String::new(),
                    },
                    ContentBlock::Thinking {
                        thinking: "signed thought".to_owned(),
                        signature: "sig_valid".to_owned(),
                    },
                    ContentBlock::Text {
                        text: "answer".to_owned(),
                        cache_control: None,
                    },
                ]),
            }],
            ..Default::default()
        };

        provider_adapter(ModelProvider::Zai).sanitize_messages_request(&mut forced);

        let MessageContent::Blocks(blocks) = &forced.messages[0].content else {
            panic!("expected blocks");
        };
        assert_eq!(blocks.len(), 2);
        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking { signature, .. } if signature == "sig_valid"
        ));
        assert!(forced.context_management.is_none());
        assert_eq!(forced.max_tokens, 131_072);
        assert_eq!(forced.temperature, Some(1.0));
        assert_eq!(forced.top_p, Some(0.01));
        assert!(
            forced.thinking.is_none(),
            "forced-thinking GLM-5.3 must drop explicit ThinkingConfig::Disabled"
        );
        assert_eq!(
            forced
                .output_config
                .as_ref()
                .and_then(|c| c.effort.as_deref()),
            Some("high")
        );

        // Pre-5.2 binary toggle model: `none` disables thinking and drops effort.
        let mut binary = MessagesRequest {
            model: "glm-4.7".to_owned(),
            max_tokens: 8_192,
            output_config: Some(OutputConfig {
                effort: Some("none".to_owned()),
                format: Some(OutputFormat::JsonSchema {
                    schema: serde_json::json!({"type": "object"}),
                }),
            }),
            ..Default::default()
        };
        provider_adapter(ModelProvider::Zai).sanitize_messages_request(&mut binary);
        assert!(matches!(binary.thinking, Some(ThinkingConfig::Disabled)));
        assert!(
            binary
                .output_config
                .as_ref()
                .and_then(|c| c.effort.as_deref())
                .is_none()
        );
        assert!(
            binary
                .output_config
                .as_ref()
                .and_then(|c| c.format.as_ref())
                .is_some()
        );

        // GLM-5.2 Messages: `none` disables thinking; `ultra` maps to `max`.
        let mut glm52_off = MessagesRequest {
            model: "glm-5.2".to_owned(),
            max_tokens: 16_384,
            output_config: Some(OutputConfig {
                effort: Some("none".to_owned()),
                format: None,
            }),
            ..Default::default()
        };
        provider_adapter(ModelProvider::Zai).sanitize_messages_request(&mut glm52_off);
        assert!(matches!(glm52_off.thinking, Some(ThinkingConfig::Disabled)));
        assert!(glm52_off.output_config.is_none());

        let mut glm52_ultra = MessagesRequest {
            model: "glm-5.2".to_owned(),
            max_tokens: 16_384,
            output_config: Some(OutputConfig {
                effort: Some("ultra".to_owned()),
                format: None,
            }),
            ..Default::default()
        };
        provider_adapter(ModelProvider::Zai).sanitize_messages_request(&mut glm52_ultra);
        assert_eq!(
            glm52_ultra
                .output_config
                .as_ref()
                .and_then(|c| c.effort.as_deref()),
            Some("max")
        );

        // Non-thinking model clears both thinking and effort and clamps max_tokens.
        let mut non_thinking = MessagesRequest {
            model: "glm-4-32b-0414-128k".to_owned(),
            max_tokens: 65_536,
            thinking: Some(ThinkingConfig::Enabled {
                budget_tokens: 2048,
            }),
            output_config: Some(OutputConfig {
                effort: Some("high".to_owned()),
                format: None,
            }),
            ..Default::default()
        };
        provider_adapter(ModelProvider::Zai).sanitize_messages_request(&mut non_thinking);
        assert!(non_thinking.thinking.is_none());
        assert!(non_thinking.output_config.is_none());
        assert_eq!(non_thinking.max_tokens, 16_384);
    }
}
