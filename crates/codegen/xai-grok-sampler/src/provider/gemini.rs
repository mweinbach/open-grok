//! Google Gemini API / AI Studio transport policy.

use xai_grok_sampling_types::google_ai_studio::{
    FunctionCallingConfig, FunctionCallingMode, GenerateContentRequest, GenerationConfig,
    ThinkingConfig, ToolConfig,
};
use xai_grok_sampling_types::{
    ChatCompletionRequest, ModelProvider, ReasoningEffort, Role, ToolCallRequest,
};

use super::{ProviderAdapter, strip_foreign_chat_extensions};

/// Canonical Google AI Studio bypass sentinel for replaying historical function
/// calls that did not originate from Gemini (for example after a mid-session
/// cross-provider switch into Gemini 3 or Gemini 4).
const SKIP_THOUGHT_SIGNATURE_VALIDATOR: &str = "skip_thought_signature_validator";

/// Google Gemini API / AI Studio transport adapter (native Google AI Studio
/// REST and OpenAI-compatible Chat Completions).
#[derive(Debug)]
pub struct GeminiProvider;

impl ProviderAdapter for GeminiProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Gemini
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        strip_foreign_chat_extensions(request, ModelProvider::Gemini);

        request.service_tier = request
            .service_tier
            .as_deref()
            .and_then(normalize_chat_service_tier);

        let needs_thought_signature = request
            .model
            .as_deref()
            .map(normalized_gemini_slug)
            .is_some_and(|slug| is_gemini_3_or_4(&slug));

        for message in &mut request.messages {
            message.model_id = None;
            if needs_thought_signature
                && message.role == Role::Assistant
                && !message.tool_calls.is_empty()
            {
                ensure_chat_tool_call_thought_signature(&mut message.tool_calls);
            }
        }

        request.reasoning_effort = request
            .reasoning_effort
            .and_then(|effort| normalize_gemini_reasoning_effort(request.model.as_deref(), effort));
    }

    fn sanitize_google_ai_studio_request(&self, request: &mut GenerateContentRequest, model: &str) {
        let slug = normalized_gemini_slug(model);

        // 1. Explicit context cache (`cachedContent`) guards:
        //    - Gemini 4 supports implicit prefix caching only and rejects
        //      `cachedContent` with HTTP 400.
        //    - Gemini 2.5 / 3.x require `cachedContent` to be mutually
        //      exclusive with `systemInstruction`, `tools`, and `toolConfig`.
        request.cached_content = request
            .cached_content
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned);
        if is_gemini_4(&slug) {
            request.cached_content = None;
        }
        if request.cached_content.is_some() {
            request.system_instruction = None;
            request.tools = None;
            request.tool_config = None;
        }

        // 2. Service tier (`PRIORITY` / `FLEX`; strip standard/default/unknown).
        request.service_tier = request
            .service_tier
            .as_deref()
            .and_then(normalize_native_service_tier);

        // 3. Contents: preserve genuine `thoughtSignature`, inject the
        //    documented bypass sentinel on unsigned Gemini 3/4 function-call
        //    turns (cross-provider replay), and lift `functionResponse.parts`
        //    on Gemini 2.5 where nested multimodal tool parts are unsupported.
        let gemini_3_or_4 = is_gemini_3_or_4(&slug);
        for content in &mut request.contents {
            for part in &mut content.parts {
                if let Some(sig) = part.thought_signature.as_deref()
                    && sig.trim().is_empty()
                {
                    part.thought_signature = None;
                }
                if let Some(fr) = part.function_response.as_mut()
                    && fr.parts.as_ref().is_some_and(Vec::is_empty)
                {
                    fr.parts = None;
                }
            }

            if gemini_3_or_4 && content.role.as_deref() == Some("model") {
                let has_fc = content
                    .parts
                    .iter()
                    .any(|part| part.function_call.is_some());
                let has_fc_sig = content
                    .parts
                    .iter()
                    .any(|part| part.function_call.is_some() && part.thought_signature.is_some());
                if has_fc
                    && !has_fc_sig
                    && let Some(first_fc) = content
                        .parts
                        .iter_mut()
                        .find(|part| part.function_call.is_some())
                {
                    first_fc.thought_signature = Some(SKIP_THOUGHT_SIGNATURE_VALIDATOR.to_owned());
                }
            } else if !gemini_3_or_4 && content.role.as_deref() == Some("user") {
                let has_nested = content.parts.iter().any(|part| {
                    part.function_response
                        .as_ref()
                        .is_some_and(|fr| fr.parts.as_ref().is_some_and(|p| !p.is_empty()))
                });
                if has_nested {
                    let old_parts = std::mem::take(&mut content.parts);
                    for mut part in old_parts {
                        let nested = part
                            .function_response
                            .as_mut()
                            .and_then(|fr| fr.parts.take())
                            .unwrap_or_default();
                        content.parts.push(part);
                        content.parts.extend(nested);
                    }
                }
            }
        }

        // 4. Tools & `toolConfig`:
        //    - Never emit legacy `parameters` alongside `parametersJsonSchema`.
        //    - Gemini 2.5 rejects combining built-in tools (`googleSearch`,
        //      `urlContext`, `codeExecution`) with `functionDeclarations`.
        //    - Gemini 3 & 4 require `FunctionCallingMode::Validated` when
        //      combining built-in tools with `functionDeclarations`.
        if let Some(mut tools) = request.tools.take() {
            for tool in &mut tools {
                if let Some(decls) = tool.function_declarations.as_mut() {
                    if decls.is_empty() {
                        tool.function_declarations = None;
                    } else {
                        for decl in decls {
                            if decl.parameters_json_schema.is_some() {
                                decl.parameters = None;
                            }
                        }
                    }
                }
            }

            let has_function_declarations = tools.iter().any(|tool| {
                tool.function_declarations
                    .as_ref()
                    .is_some_and(|decls| !decls.is_empty())
            });
            let mut has_built_in_tools = tools.iter().any(|tool| {
                tool.google_search.is_some()
                    || tool.url_context.is_some()
                    || tool.code_execution.is_some()
            });

            if !gemini_3_or_4 && has_function_declarations && has_built_in_tools {
                for tool in &mut tools {
                    tool.google_search = None;
                    tool.url_context = None;
                    tool.code_execution = None;
                }
                has_built_in_tools = false;
            }

            tools.retain(|tool| {
                tool.function_declarations.is_some()
                    || tool.google_search.is_some()
                    || tool.url_context.is_some()
                    || tool.code_execution.is_some()
            });

            if !tools.is_empty() {
                request.tools = Some(tools);
                if gemini_3_or_4 && has_function_declarations && has_built_in_tools {
                    let tool_config = request.tool_config.get_or_insert_with(ToolConfig::default);
                    let fcc =
                        tool_config
                            .function_calling_config
                            .get_or_insert(FunctionCallingConfig {
                                mode: Some(FunctionCallingMode::Validated),
                                allowed_function_names: None,
                            });
                    if matches!(
                        fcc.mode,
                        None | Some(
                            FunctionCallingMode::ModeUnspecified | FunctionCallingMode::Auto
                        )
                    ) {
                        fcc.mode = Some(FunctionCallingMode::Validated);
                    }
                }
            } else {
                request.tool_config = None;
            }
        } else {
            request.tool_config = None;
        }

        // 5. GenerationConfig: structured-output schema exclusivity, finite
        //    sampling parameters, and model-generation-safe `thinkingConfig`.
        if let Some(generation_config) = request.generation_config.as_mut() {
            if generation_config.response_json_schema.is_some() {
                if generation_config.response_mime_type.is_none() {
                    generation_config.response_mime_type = Some("application/json".to_owned());
                }
                generation_config.response_schema = None;
            }

            if generation_config
                .temperature
                .is_some_and(|t| !t.is_finite())
            {
                generation_config.temperature = None;
            }
            if generation_config.top_p.is_some_and(|p| !p.is_finite()) {
                generation_config.top_p = None;
            }

            if let Some(thinking) = generation_config.thinking_config.take() {
                generation_config.thinking_config =
                    sanitize_native_thinking_config(&slug, thinking);
            }

            if *generation_config == GenerationConfig::default() {
                request.generation_config = None;
            }
        }
    }
}

fn normalized_gemini_slug(model: &str) -> String {
    let trimmed = model.trim();
    let without_prefix = trimmed
        .strip_prefix("models/")
        .or_else(|| trimmed.strip_prefix("gemini:"))
        .unwrap_or(trimmed);
    without_prefix.to_ascii_lowercase()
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

fn is_gemini_2_5_pro(slug: &str) -> bool {
    slug.starts_with("gemini-2.5-pro")
}

fn is_gemini_2_5_flash(slug: &str) -> bool {
    slug.starts_with("gemini-2.5-flash")
}

fn gemini_supports_xhigh(model: Option<&str>) -> bool {
    let Some(slug) = model.map(normalized_gemini_slug) else {
        return false;
    };
    slug.starts_with("gemini-4-neon") || slug.starts_with("gemini-4-hydrogen")
}

fn gemini_rejects_minimal(model: Option<&str>) -> bool {
    let Some(slug) = model.map(normalized_gemini_slug) else {
        return false;
    };
    slug.starts_with("gemini-4")
        || slug.starts_with("gemini-3.8-flash")
        || slug.starts_with("gemini-3.7-flash")
        || slug.starts_with("gemini-3.1-pro")
        || slug.starts_with("gemini-3-pro")
}

fn normalize_native_service_tier(raw: &str) -> Option<String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "priority" | "fast" => Some("PRIORITY".to_owned()),
        "flex" => Some("FLEX".to_owned()),
        _ => None,
    }
}

fn normalize_chat_service_tier(raw: &str) -> Option<String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "priority" | "fast" => Some("priority".to_owned()),
        "flex" => Some("flex".to_owned()),
        _ => None,
    }
}

fn normalize_native_thinking_level(slug: &str, raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "minimal" => {
            if gemini_rejects_minimal(Some(slug)) {
                Some("LOW")
            } else {
                Some("MINIMAL")
            }
        }
        "low" => Some("LOW"),
        "medium" => Some("MEDIUM"),
        "high" => Some("HIGH"),
        "xhigh" | "max" | "ultra" => {
            if gemini_supports_xhigh(Some(slug)) {
                Some("XHIGH")
            } else {
                Some("HIGH")
            }
        }
        _ => None,
    }
}

fn thinking_budget_to_native_level(slug: &str, budget: i32) -> Option<&'static str> {
    if budget <= 0 {
        return None;
    }
    if budget <= 1024 {
        normalize_native_thinking_level(slug, "minimal")
    } else if budget <= 2048 {
        Some("LOW")
    } else if budget <= 8192 {
        Some("MEDIUM")
    } else {
        Some("HIGH")
    }
}

fn normalize_gemini_2_5_thinking_budget(slug: &str, budget: i32) -> Option<i32> {
    if is_gemini_2_5_pro(slug) {
        if budget == 0 {
            // Gemini 2.5 Pro cannot disable thinking with budget 0; omit so the
            // model dynamic default applies.
            return None;
        }
        if budget < 0 {
            return Some(-1);
        }
        Some(budget.clamp(128, 32_768))
    } else {
        if budget == 0 {
            return Some(0);
        }
        if budget < 0 {
            return Some(-1);
        }
        Some(budget.min(24_576))
    }
}

fn native_level_to_gemini_2_5_budget(slug: &str, raw: &str) -> Option<i32> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "none" | "off" | "disabled" => (!is_gemini_2_5_pro(slug)).then_some(0),
        "minimal" => Some(1024),
        "low" => Some(2048),
        "medium" => Some(8192),
        "high" | "xhigh" | "max" | "ultra" => Some(24_576),
        _ => None,
    }
}

fn sanitize_native_thinking_config(
    slug: &str,
    mut thinking: ThinkingConfig,
) -> Option<ThinkingConfig> {
    if is_gemini_3_or_4(slug) {
        let raw_level = thinking.thinking_level.take();
        let raw_budget = thinking.thinking_budget.take();

        let normalized = if let Some(level) = raw_level.as_deref() {
            normalize_native_thinking_level(slug, level)
        } else if let Some(budget) = raw_budget {
            thinking_budget_to_native_level(slug, budget)
        } else {
            return thinking.include_thoughts.is_some().then_some(thinking);
        };

        let level = normalized?;
        thinking.thinking_level = Some(level.to_owned());
        thinking.thinking_budget = None;
        Some(thinking)
    } else {
        let raw_level = thinking.thinking_level.take();
        let raw_budget = thinking.thinking_budget.take();

        let budget = if let Some(budget) = raw_budget {
            normalize_gemini_2_5_thinking_budget(slug, budget)?
        } else if let Some(level) = raw_level.as_deref() {
            native_level_to_gemini_2_5_budget(slug, level)?
        } else {
            return thinking.include_thoughts.is_some().then_some(thinking);
        };

        if budget == 0 {
            thinking.include_thoughts = None;
        }
        thinking.thinking_budget = Some(budget);
        thinking.thinking_level = None;
        Some(thinking)
    }
}

fn tool_call_has_google_thought_signature(tc: &ToolCallRequest) -> bool {
    tc.extra_content
        .as_ref()
        .and_then(|value| value.pointer("/google/thought_signature"))
        .and_then(serde_json::Value::as_str)
        .is_some_and(|sig| !sig.trim().is_empty())
}

fn ensure_chat_tool_call_thought_signature(tool_calls: &mut [ToolCallRequest]) {
    if tool_calls
        .iter()
        .any(tool_call_has_google_thought_signature)
    {
        return;
    }
    let Some(first) = tool_calls.first_mut() else {
        return;
    };
    let sentinel = serde_json::Value::String(SKIP_THOUGHT_SIGNATURE_VALIDATOR.to_owned());
    match first
        .extra_content
        .as_mut()
        .and_then(serde_json::Value::as_object_mut)
    {
        Some(extra) => {
            let google = extra
                .entry("google")
                .or_insert_with(|| serde_json::json!({}));
            if let Some(google_obj) = google.as_object_mut() {
                google_obj.insert("thought_signature".to_owned(), sentinel);
            } else {
                *google = serde_json::json!({
                    "thought_signature": SKIP_THOUGHT_SIGNATURE_VALIDATOR
                });
            }
        }
        None => {
            first.extra_content = Some(serde_json::json!({
                "google": {
                    "thought_signature": SKIP_THOUGHT_SIGNATURE_VALIDATOR
                }
            }));
        }
    }
}

pub(crate) fn normalize_gemini_reasoning_effort(
    model: Option<&str>,
    effort: ReasoningEffort,
) -> Option<ReasoningEffort> {
    match effort {
        // Only Gemini 2.5 Flash can disable thinking via `none`; Gemini 3,
        // Gemini 4, and Gemini 2.5 Pro omit it so the model default applies.
        ReasoningEffort::None => {
            let is_2_5_flash = model
                .map(normalized_gemini_slug)
                .is_some_and(|slug| is_gemini_2_5_flash(&slug));
            is_2_5_flash.then_some(ReasoningEffort::None)
        }
        ReasoningEffort::Minimal if gemini_rejects_minimal(model) => Some(ReasoningEffort::Low),
        ReasoningEffort::Xhigh | ReasoningEffort::Max | ReasoningEffort::Ultra => {
            if gemini_supports_xhigh(model) {
                Some(ReasoningEffort::Xhigh)
            } else {
                Some(ReasoningEffort::High)
            }
        }
        other => Some(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::provider_adapter;
    use xai_grok_sampling_types::ChatThinkingMode;
    use xai_grok_sampling_types::google_ai_studio::{
        Blob, Content, FunctionCall, FunctionDeclaration, FunctionResponse, Part, Tool,
    };
    use xai_grok_sampling_types::types::{ChatRequestMessage, ToolDefinition};

    #[test]
    fn chat_sanitize_normalizes_efforts_tiers_and_strips_foreign_extensions() {
        let mut assistant =
            ChatRequestMessage::assistant("previous turn", "gemini-3.8-flash", None);
        assistant.reasoning_details =
            Some(vec![serde_json::json!({"type": "reasoning.encrypted"})]);
        let mut request = ChatCompletionRequest::new("gemini-3.8-flash", vec![assistant]);
        request.temperature = Some(0.7);
        request.reasoning_effort = Some(ReasoningEffort::Minimal);
        request.service_tier = Some("priority".to_owned());
        request.thinking = Some(ChatThinkingMode::enabled());
        request.tool_stream = Some(true);
        request.prompt_cache_key = Some("sess-123".to_owned());
        request.reasoning_history = Some("interleaved".to_owned());
        request.prompt_cache_retention = Some("24h".to_owned());
        request.session_id = Some("openrouter-sess".to_owned());
        request.tools = Some(vec![ToolDefinition::function(
            "lookup",
            Some("Look up a value"),
            serde_json::json!({
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"]
            }),
        )]);

        provider_adapter(ModelProvider::Gemini).sanitize_chat_request(&mut request);

        assert!(
            request
                .messages
                .iter()
                .all(|message| message.model_id.is_none() && message.reasoning_details.is_none())
        );
        assert_eq!(request.service_tier.as_deref(), Some("priority"));
        assert!(request.thinking.is_none());
        assert!(request.tool_stream.is_none());
        assert!(request.prompt_cache_key.is_none());
        assert!(request.reasoning_history.is_none());
        assert!(request.prompt_cache_retention.is_none());
        assert!(request.session_id.is_none());
        assert_eq!(request.reasoning_effort, Some(ReasoningEffort::Low));
        assert_eq!(request.temperature, Some(0.7));
        let wire = serde_json::to_value(&request).expect("serializes");
        assert_eq!(wire["reasoning_effort"], "low");
        assert_eq!(wire["service_tier"], "priority");
        assert!(wire.get("thinking").is_none());
        assert_eq!(wire["tools"][0]["function"]["name"], "lookup");

        // Service tier normalization: fast -> priority, flex -> flex, default/unknown -> None.
        let mut flex =
            ChatCompletionRequest::new("gemini-4-hydrogen", vec![ChatRequestMessage::user("hi")]);
        flex.service_tier = Some("FLEX".to_owned());
        provider_adapter(ModelProvider::Gemini).sanitize_chat_request(&mut flex);
        assert_eq!(flex.service_tier.as_deref(), Some("flex"));

        let mut fast =
            ChatCompletionRequest::new("gemini-4-neon", vec![ChatRequestMessage::user("hi")]);
        fast.service_tier = Some("fast".to_owned());
        provider_adapter(ModelProvider::Gemini).sanitize_chat_request(&mut fast);
        assert_eq!(fast.service_tier.as_deref(), Some("priority"));

        let mut unknown_tier =
            ChatCompletionRequest::new("gemini-4-carbon", vec![ChatRequestMessage::user("hi")]);
        unknown_tier.service_tier = Some("standard".to_owned());
        provider_adapter(ModelProvider::Gemini).sanitize_chat_request(&mut unknown_tier);
        assert_eq!(unknown_tier.service_tier, None);
    }

    #[test]
    fn chat_reasoning_effort_matrix_covers_gemini_4_3_and_2_5() {
        // Gemini 4 Neon & Hydrogen support Xhigh (and reject Minimal / None).
        for model in ["gemini-4-neon", "gemini-4-hydrogen", "models/gemini-4-neon"] {
            assert_eq!(
                normalize_gemini_reasoning_effort(Some(model), ReasoningEffort::Xhigh),
                Some(ReasoningEffort::Xhigh),
                "model={model}"
            );
            assert_eq!(
                normalize_gemini_reasoning_effort(Some(model), ReasoningEffort::Max),
                Some(ReasoningEffort::Xhigh),
                "model={model}"
            );
            assert_eq!(
                normalize_gemini_reasoning_effort(Some(model), ReasoningEffort::Ultra),
                Some(ReasoningEffort::Xhigh),
                "model={model}"
            );
            assert_eq!(
                normalize_gemini_reasoning_effort(Some(model), ReasoningEffort::Minimal),
                Some(ReasoningEffort::Low),
                "model={model}"
            );
            assert_eq!(
                normalize_gemini_reasoning_effort(Some(model), ReasoningEffort::None),
                None,
                "model={model}"
            );
        }

        // Gemini 4 Carbon & Argon clamp Xhigh/Max/Ultra -> High and Minimal -> Low.
        for model in ["gemini-4-carbon", "gemini-4-argon"] {
            assert_eq!(
                normalize_gemini_reasoning_effort(Some(model), ReasoningEffort::Xhigh),
                Some(ReasoningEffort::High),
                "model={model}"
            );
            assert_eq!(
                normalize_gemini_reasoning_effort(Some(model), ReasoningEffort::Ultra),
                Some(ReasoningEffort::High),
                "model={model}"
            );
            assert_eq!(
                normalize_gemini_reasoning_effort(Some(model), ReasoningEffort::Minimal),
                Some(ReasoningEffort::Low),
                "model={model}"
            );
        }

        // Gemini 3.8 Flash, deprecated 3.7 Flash, and 3.1 Pro reject Minimal and Xhigh.
        for model in [
            "gemini-3.8-flash",
            "gemini-3.7-flash",
            "gemini-3.1-pro-preview",
        ] {
            assert_eq!(
                normalize_gemini_reasoning_effort(Some(model), ReasoningEffort::Minimal),
                Some(ReasoningEffort::Low),
                "model={model}"
            );
            assert_eq!(
                normalize_gemini_reasoning_effort(Some(model), ReasoningEffort::Ultra),
                Some(ReasoningEffort::High),
                "model={model}"
            );
            assert_eq!(
                normalize_gemini_reasoning_effort(Some(model), ReasoningEffort::None),
                None,
                "model={model}"
            );
        }

        // Gemini 3.6 Flash and 3.5 Flash-Lite allow Minimal, reject None, clamp Xhigh -> High.
        for model in ["gemini-3.6-flash", "gemini-3.5-flash-lite"] {
            assert_eq!(
                normalize_gemini_reasoning_effort(Some(model), ReasoningEffort::Minimal),
                Some(ReasoningEffort::Minimal),
                "model={model}"
            );
            assert_eq!(
                normalize_gemini_reasoning_effort(Some(model), ReasoningEffort::None),
                None,
                "model={model}"
            );
            assert_eq!(
                normalize_gemini_reasoning_effort(Some(model), ReasoningEffort::Xhigh),
                Some(ReasoningEffort::High),
                "model={model}"
            );
        }

        // Gemini 2.5 Flash can disable thinking with None; 2.5 Pro cannot.
        assert_eq!(
            normalize_gemini_reasoning_effort(Some("gemini-2.5-flash-lite"), ReasoningEffort::None),
            Some(ReasoningEffort::None)
        );
        assert_eq!(
            normalize_gemini_reasoning_effort(Some("gemini-2.5-pro"), ReasoningEffort::None),
            None
        );
    }

    #[test]
    fn chat_sanitize_preserves_genuine_signature_and_backfills_unsigned_cross_provider_calls() {
        // Turn 1: genuine Gemini signature on first parallel tool call must be kept verbatim.
        let mut genuine_assistant = ChatRequestMessage::assistant("", "gemini-4-hydrogen", None);
        genuine_assistant.tool_calls = vec![
            ToolCallRequest::function("read_file", r#"{"path":"Cargo.toml"}"#)
                .with_id("call_1")
                .with_extra_content(serde_json::json!({
                    "google": { "thought_signature": "sig-genuine-turn-1" }
                })),
            ToolCallRequest::function("read_file", r#"{"path":"README.md"}"#).with_id("call_2"),
        ];

        // Turn 2: foreign tool calls (e.g. switched from xAI/Codex/Claude) lacking signature.
        let mut foreign_assistant = ChatRequestMessage::assistant("", "grok-4", None);
        foreign_assistant.tool_calls = vec![
            ToolCallRequest::function("search", r#"{"q":"foo"}"#).with_id("call_3"),
            ToolCallRequest::function("search", r#"{"q":"bar"}"#).with_id("call_4"),
        ];

        let mut request = ChatCompletionRequest::new(
            "gemini-4-hydrogen",
            vec![
                ChatRequestMessage::user("start"),
                genuine_assistant,
                ChatRequestMessage::tool("call_1", "ok"),
                ChatRequestMessage::tool("call_2", "ok"),
                foreign_assistant,
                ChatRequestMessage::tool("call_3", "ok"),
                ChatRequestMessage::tool("call_4", "ok"),
            ],
        );

        provider_adapter(ModelProvider::Gemini).sanitize_chat_request(&mut request);

        assert_eq!(
            request.messages[1].tool_calls[0]
                .extra_content
                .as_ref()
                .and_then(|v| v.pointer("/google/thought_signature"))
                .and_then(serde_json::Value::as_str),
            Some("sig-genuine-turn-1"),
            "genuine Gemini thought_signature must never be overwritten"
        );
        assert!(
            request.messages[1].tool_calls[1].extra_content.is_none(),
            "parallel sibling call must not receive a duplicate sentinel"
        );
        assert_eq!(
            request.messages[4].tool_calls[0]
                .extra_content
                .as_ref()
                .and_then(|v| v.pointer("/google/thought_signature"))
                .and_then(serde_json::Value::as_str),
            Some(SKIP_THOUGHT_SIGNATURE_VALIDATOR),
            "unsigned foreign tool turn must get the bypass sentinel on the first call"
        );
        assert!(
            request.messages[4].tool_calls[1].extra_content.is_none(),
            "only the first tool call of an unsigned turn should carry the sentinel"
        );

        // Gemini 2.5 does not inject the Gemini 3/4 sentinel.
        let mut legacy_assistant = ChatRequestMessage::assistant("", "grok-4", None);
        legacy_assistant.tool_calls =
            vec![ToolCallRequest::function("search", r#"{"q":"foo"}"#).with_id("call_9")];
        let mut legacy_req = ChatCompletionRequest::new(
            "gemini-2.5-flash-lite",
            vec![ChatRequestMessage::user("start"), legacy_assistant],
        );
        provider_adapter(ModelProvider::Gemini).sanitize_chat_request(&mut legacy_req);
        assert!(legacy_req.messages[1].tool_calls[0].extra_content.is_none());
    }

    #[test]
    fn native_sanitize_enforces_thinking_config_per_generation() {
        let adapter = provider_adapter(ModelProvider::Gemini);

        // Gemini 4 Neon preserves XHIGH, clears simultaneous thinkingBudget, upgrades MINIMAL -> LOW.
        let mut neon = GenerateContentRequest {
            generation_config: Some(GenerationConfig {
                thinking_config: Some(ThinkingConfig {
                    thinking_level: Some("xhigh".to_owned()),
                    thinking_budget: Some(16384),
                    include_thoughts: Some(true),
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        adapter.sanitize_google_ai_studio_request(&mut neon, "gemini-4-neon");
        let tc = neon
            .generation_config
            .as_ref()
            .and_then(|g| g.thinking_config.as_ref())
            .expect("thinkingConfig present");
        assert_eq!(tc.thinking_level.as_deref(), Some("XHIGH"));
        assert_eq!(tc.thinking_budget, None);
        assert_eq!(tc.include_thoughts, Some(true));

        // Gemini 4 Hydrogen clamps MINIMAL -> LOW and never emits thinkingBudget.
        let mut hydrogen_min = GenerateContentRequest {
            generation_config: Some(GenerationConfig {
                thinking_config: Some(ThinkingConfig {
                    thinking_level: Some("MINIMAL".to_owned()),
                    thinking_budget: Some(1024),
                    include_thoughts: Some(true),
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        adapter.sanitize_google_ai_studio_request(&mut hydrogen_min, "gemini-4-hydrogen");
        let tc = hydrogen_min
            .generation_config
            .as_ref()
            .and_then(|g| g.thinking_config.as_ref())
            .expect("thinkingConfig present");
        assert_eq!(tc.thinking_level.as_deref(), Some("LOW"));
        assert_eq!(tc.thinking_budget, None);

        // Gemini 4 Carbon clamps XHIGH -> HIGH and converts budget-only input to level.
        let mut carbon = GenerateContentRequest {
            generation_config: Some(GenerationConfig {
                thinking_config: Some(ThinkingConfig {
                    thinking_level: Some("XHIGH".to_owned()),
                    thinking_budget: None,
                    include_thoughts: Some(true),
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        adapter.sanitize_google_ai_studio_request(&mut carbon, "gemini-4-carbon");
        assert_eq!(
            carbon
                .generation_config
                .as_ref()
                .and_then(|g| g.thinking_config.as_ref())
                .and_then(|t| t.thinking_level.as_deref()),
            Some("HIGH")
        );

        let mut argon_budget = GenerateContentRequest {
            generation_config: Some(GenerationConfig {
                thinking_config: Some(ThinkingConfig {
                    thinking_level: None,
                    thinking_budget: Some(8192),
                    include_thoughts: Some(true),
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        adapter.sanitize_google_ai_studio_request(&mut argon_budget, "gemini-4-argon");
        let tc = argon_budget
            .generation_config
            .as_ref()
            .and_then(|g| g.thinking_config.as_ref())
            .expect("converted budget to level");
        assert_eq!(tc.thinking_level.as_deref(), Some("MEDIUM"));
        assert_eq!(tc.thinking_budget, None);

        // Budget <= 0 on Gemini 4 drops thinking_config (and empty generation_config).
        let mut argon_off = GenerateContentRequest {
            generation_config: Some(GenerationConfig {
                thinking_config: Some(ThinkingConfig {
                    thinking_level: None,
                    thinking_budget: Some(0),
                    include_thoughts: Some(true),
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        adapter.sanitize_google_ai_studio_request(&mut argon_off, "gemini-4-argon");
        assert!(argon_off.generation_config.is_none());

        // Gemini 3.8 Flash clamps MINIMAL -> LOW, Gemini 3.6 Flash keeps MINIMAL.
        let mut flash_38 = GenerateContentRequest {
            generation_config: Some(GenerationConfig {
                thinking_config: Some(ThinkingConfig {
                    thinking_level: Some("MINIMAL".to_owned()),
                    thinking_budget: None,
                    include_thoughts: Some(true),
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        adapter.sanitize_google_ai_studio_request(&mut flash_38, "gemini-3.8-flash");
        assert_eq!(
            flash_38
                .generation_config
                .as_ref()
                .and_then(|g| g.thinking_config.as_ref())
                .and_then(|t| t.thinking_level.as_deref()),
            Some("LOW")
        );

        let mut flash_36 = GenerateContentRequest {
            generation_config: Some(GenerationConfig {
                thinking_config: Some(ThinkingConfig {
                    thinking_level: Some("MINIMAL".to_owned()),
                    thinking_budget: None,
                    include_thoughts: Some(true),
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        adapter.sanitize_google_ai_studio_request(&mut flash_36, "gemini-3.6-flash");
        assert_eq!(
            flash_36
                .generation_config
                .as_ref()
                .and_then(|g| g.thinking_config.as_ref())
                .and_then(|t| t.thinking_level.as_deref()),
            Some("MINIMAL")
        );

        // Gemini 2.5 uses thinkingBudget exclusively (never thinkingLevel); 2.5 Pro drops 0.
        let mut lite_25 = GenerateContentRequest {
            generation_config: Some(GenerationConfig {
                thinking_config: Some(ThinkingConfig {
                    thinking_level: Some("HIGH".to_owned()),
                    thinking_budget: None,
                    include_thoughts: Some(true),
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        adapter.sanitize_google_ai_studio_request(&mut lite_25, "gemini-2.5-flash-lite");
        let tc = lite_25
            .generation_config
            .as_ref()
            .and_then(|g| g.thinking_config.as_ref())
            .expect("2.5 budget present");
        assert_eq!(tc.thinking_level, None);
        assert_eq!(tc.thinking_budget, Some(24_576));

        let mut lite_25_off = GenerateContentRequest {
            generation_config: Some(GenerationConfig {
                thinking_config: Some(ThinkingConfig {
                    thinking_level: None,
                    thinking_budget: Some(0),
                    include_thoughts: Some(true),
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        adapter.sanitize_google_ai_studio_request(&mut lite_25_off, "gemini-2.5-flash-lite");
        let tc = lite_25_off
            .generation_config
            .as_ref()
            .and_then(|g| g.thinking_config.as_ref())
            .expect("2.5 flash off budget");
        assert_eq!(tc.thinking_budget, Some(0));
        assert_eq!(tc.include_thoughts, None);

        let mut pro_25_off = GenerateContentRequest {
            generation_config: Some(GenerationConfig {
                thinking_config: Some(ThinkingConfig {
                    thinking_level: None,
                    thinking_budget: Some(0),
                    include_thoughts: Some(true),
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        adapter.sanitize_google_ai_studio_request(&mut pro_25_off, "gemini-2.5-pro");
        assert!(pro_25_off.generation_config.is_none());
    }

    #[test]
    fn native_sanitize_normalizes_service_tier_and_thought_signatures() {
        let adapter = provider_adapter(ModelProvider::Gemini);

        let mut req = GenerateContentRequest {
            contents: vec![
                Content::user(vec![Part::text("inspect repo")]),
                // Genuine Gemini turn: preserve existing signature, leave parallel sibling alone.
                Content::model(vec![
                    Part {
                        function_call: Some(FunctionCall {
                            name: "read_file".to_owned(),
                            args: serde_json::json!({"path": "Cargo.toml"}),
                            id: Some("call_1".to_owned()),
                        }),
                        thought_signature: Some("sig-real-gemini".to_owned()),
                        ..Default::default()
                    },
                    Part {
                        function_call: Some(FunctionCall {
                            name: "read_file".to_owned(),
                            args: serde_json::json!({"path": "AGENTS.md"}),
                            id: Some("call_2".to_owned()),
                        }),
                        ..Default::default()
                    },
                ]),
                Content::user(vec![Part::function_response(
                    "read_file",
                    serde_json::json!({"output": "ok"}),
                )]),
                // Foreign unsigned tool turn (switched from xAI/Codex/Claude).
                Content::model(vec![
                    Part::text("Checking tests"),
                    Part::function_call("run_command", serde_json::json!({"cmd": "ls"})),
                    Part::function_call("read_file", serde_json::json!({"path": "src/lib.rs"})),
                ]),
            ],
            service_tier: Some("priority".to_owned()),
            ..Default::default()
        };

        adapter.sanitize_google_ai_studio_request(&mut req, "gemini-4-hydrogen");

        assert_eq!(req.service_tier.as_deref(), Some("PRIORITY"));
        assert_eq!(
            req.contents[1].parts[0].thought_signature.as_deref(),
            Some("sig-real-gemini")
        );
        assert_eq!(req.contents[1].parts[1].thought_signature, None);
        assert_eq!(req.contents[3].parts[0].thought_signature, None);
        assert_eq!(
            req.contents[3].parts[1].thought_signature.as_deref(),
            Some(SKIP_THOUGHT_SIGNATURE_VALIDATOR)
        );
        assert_eq!(req.contents[3].parts[2].thought_signature, None);

        let mut flex = GenerateContentRequest {
            service_tier: Some("flex".to_owned()),
            ..Default::default()
        };
        adapter.sanitize_google_ai_studio_request(&mut flex, "gemini-3.8-flash");
        assert_eq!(flex.service_tier.as_deref(), Some("FLEX"));

        let mut default_tier = GenerateContentRequest {
            service_tier: Some("default".to_owned()),
            ..Default::default()
        };
        adapter.sanitize_google_ai_studio_request(&mut default_tier, "gemini-4-carbon");
        assert_eq!(default_tier.service_tier, None);
    }

    #[test]
    fn native_sanitize_enforces_tools_validated_mode_schemas_and_cache_rules() {
        let adapter = provider_adapter(ModelProvider::Gemini);

        // Combining functionDeclarations + googleSearch on Gemini 4 forces VALIDATED mode,
        // clears legacy `parameters`/`responseSchema`, and strips unsupported `cachedContent`.
        let mut req = GenerateContentRequest {
            system_instruction: Some(Content::system("You are Open Grok")),
            tools: Some(vec![
                Tool {
                    function_declarations: Some(vec![FunctionDeclaration {
                        name: "read_file".to_owned(),
                        description: Some("Read file".to_owned()),
                        parameters: Some(serde_json::json!({"type": "OBJECT"})),
                        parameters_json_schema: Some(serde_json::json!({
                            "type": "object",
                            "additionalProperties": false
                        })),
                    }]),
                    ..Default::default()
                },
                Tool {
                    google_search: Some(serde_json::json!({})),
                    ..Default::default()
                },
                Tool {
                    url_context: Some(serde_json::json!({})),
                    ..Default::default()
                },
            ]),
            tool_config: Some(ToolConfig {
                function_calling_config: Some(FunctionCallingConfig {
                    mode: Some(FunctionCallingMode::Auto),
                    allowed_function_names: None,
                }),
            }),
            generation_config: Some(GenerationConfig {
                response_schema: Some(serde_json::json!({"type": "OBJECT"})),
                response_json_schema: Some(serde_json::json!({"type": "object"})),
                ..Default::default()
            }),
            cached_content: Some("cachedContents/invalid-on-gemini-4".to_owned()),
            ..Default::default()
        };

        adapter.sanitize_google_ai_studio_request(&mut req, "gemini-4-neon");

        assert!(
            req.cached_content.is_none(),
            "Gemini 4 must strip explicit cachedContent"
        );
        assert!(req.system_instruction.is_some());
        let tools = req.tools.as_ref().expect("tools preserved");
        assert_eq!(tools.len(), 3);
        let decl = &tools[0].function_declarations.as_ref().unwrap()[0];
        assert!(decl.parameters.is_none());
        assert!(decl.parameters_json_schema.is_some());
        assert_eq!(
            req.tool_config
                .as_ref()
                .and_then(|tc| tc.function_calling_config.as_ref())
                .and_then(|fcc| fcc.mode),
            Some(FunctionCallingMode::Validated)
        );
        let gen_cfg = req.generation_config.as_ref().expect("gen config");
        assert_eq!(
            gen_cfg.response_mime_type.as_deref(),
            Some("application/json")
        );
        assert!(gen_cfg.response_schema.is_none());
        assert!(gen_cfg.response_json_schema.is_some());

        // On Gemini 3.x, explicit cachedContent is preserved and enforces mutual exclusion.
        let mut cached_38 = GenerateContentRequest {
            system_instruction: Some(Content::system("cached in resource")),
            tools: Some(vec![Tool {
                google_search: Some(serde_json::json!({})),
                ..Default::default()
            }]),
            tool_config: Some(ToolConfig::default()),
            cached_content: Some("cachedContents/abc123".to_owned()),
            ..Default::default()
        };
        adapter.sanitize_google_ai_studio_request(&mut cached_38, "gemini-3.8-flash");
        assert_eq!(
            cached_38.cached_content.as_deref(),
            Some("cachedContents/abc123")
        );
        assert!(cached_38.system_instruction.is_none());
        assert!(cached_38.tools.is_none());
        assert!(cached_38.tool_config.is_none());

        // On Gemini 2.5, built-in tools cannot be combined with functionDeclarations,
        // and nested `functionResponse.parts` are lifted to sibling parts in the user turn.
        let mut req_25 = GenerateContentRequest {
            contents: vec![Content::user(vec![Part {
                function_response: Some(FunctionResponse {
                    name: "read_file".to_owned(),
                    response: serde_json::json!({"output": "image"}),
                    id: Some("call_1".to_owned()),
                    parts: Some(vec![Part {
                        inline_data: Some(Blob {
                            mime_type: "image/png".to_owned(),
                            data: "AAAA".to_owned(),
                        }),
                        ..Default::default()
                    }]),
                }),
                ..Default::default()
            }])],
            tools: Some(vec![
                Tool {
                    function_declarations: Some(vec![FunctionDeclaration {
                        name: "read_file".to_owned(),
                        ..Default::default()
                    }]),
                    ..Default::default()
                },
                Tool {
                    google_search: Some(serde_json::json!({})),
                    ..Default::default()
                },
            ]),
            ..Default::default()
        };
        adapter.sanitize_google_ai_studio_request(&mut req_25, "gemini-2.5-flash-lite");
        let tools_25 = req_25.tools.as_ref().expect("function declarations kept");
        assert_eq!(tools_25.len(), 1);
        assert!(tools_25[0].function_declarations.is_some());
        assert!(tools_25[0].google_search.is_none());
        assert_eq!(req_25.contents[0].parts.len(), 2);
        assert!(
            req_25.contents[0].parts[0]
                .function_response
                .as_ref()
                .unwrap()
                .parts
                .is_none()
        );
        assert_eq!(
            req_25.contents[0].parts[1]
                .inline_data
                .as_ref()
                .map(|b| b.mime_type.as_str()),
            Some("image/png")
        );
    }
}
