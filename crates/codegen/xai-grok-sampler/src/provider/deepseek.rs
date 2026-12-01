//! DeepSeek direct transport policy (`api.deepseek.com`).

use reqwest::header::{HeaderMap, HeaderValue};
use serde_json::Value;
use xai_grok_sampling_types::messages::{MessagesRequest, ThinkingConfig, ToolChoiceParam};
use xai_grok_sampling_types::rs::ResponseFormat;
use xai_grok_sampling_types::{
    ApiBackend, ChatCompletionRequest, ChatThinkingMode, ChatThinkingType, ModelProvider,
    ReasoningEffort, Role, ToolChoice, decode_reasoning_origin_id,
};

use crate::config::SamplerConfig;

use super::{
    ANTHROPIC_VERSION, ProviderAdapter, ResponsesRequestPolicy, backfill_missing_reasoning_content,
    strip_unsigned_anthropic_thinking_blocks,
};

#[derive(Debug)]
pub struct DeepSeekProvider;

impl ProviderAdapter for DeepSeekProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::DeepSeek
    }

    /// DeepSeek's Anthropic-compatible endpoint (`/anthropic/v1/messages`)
    /// expects `anthropic-version`. Pin the stable default only on Messages
    /// without overriding an explicit model `extra_headers` pin, and always
    /// strip xAI-private `x-grok-*` headers.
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
        for message in &mut request.messages {
            message.model_id = None;
        }
        request.service_tier = None;
        request.thinking = None;

        // DeepSeek Chat Completions supports only `text` and `json_object`,
        // never `json_schema` (HTTP 400). The shell routes Chat structured
        // output through the `StructuredOutput` tool; strip here as
        // defense-in-depth.
        if matches!(
            request.response_format,
            Some(ResponseFormat::JsonSchema { .. })
        ) {
            request.response_format = None;
        }

        // DeepSeek's documented reasoning effort set is none/low/high/max.
        request.reasoning_effort = request.reasoning_effort.map(normalize_deepseek_effort);

        // Forced tool_choice (`required` or a specific function) returns HTTP
        // 400 when thinking mode is active on DeepSeek Chat Completions.
        // Disable thinking explicitly (both `reasoning_effort` and `thinking`,
        // since `thinking` takes precedence on DeepSeek).
        let forced_tool_choice = match request.tool_choice.as_ref() {
            Some(ToolChoice::Function { .. }) => true,
            Some(ToolChoice::Preset(preset)) => preset.eq_ignore_ascii_case("required"),
            None => false,
        };
        if forced_tool_choice && request.reasoning_effort != Some(ReasoningEffort::None) {
            request.reasoning_effort = Some(ReasoningEffort::None);
            request.thinking = Some(deepseek_thinking_disabled());
        }

        let thinking_enabled = request.reasoning_effort != Some(ReasoningEffort::None);
        if thinking_enabled {
            // In thinking mode, temperature and deprecated penalties have no
            // effect, and top_p is ignored (V4 Pro) or floor-clamped to
            // [0.95, 1.0] (V4.1 Flash). Omit them to avoid invalid values.
            request.temperature = None;
            request.top_p = None;
            request.frequency_penalty = None;
            request.presence_penalty = None;

            // When `tools` is present in thinking mode, DeepSeek requires
            // `reasoning_content` on every prior assistant turn across the
            // conversation (including non-tool-call assistant turns), or it
            // returns HTTP 400. Preserve existing `reasoning_content` intact
            // and backfill `""` only where missing (e.g. after cross-provider
            // switches or synthetic backend-tool summaries).
            let has_tools = request
                .tools
                .as_ref()
                .is_some_and(|tools| !tools.is_empty());
            if has_tools {
                backfill_missing_reasoning_content(request);
                for message in &mut request.messages {
                    if message.role == Role::Assistant && message.reasoning_content.is_none() {
                        message.reasoning_content = Some(String::new());
                    }
                }
            }
        }
    }

    fn sanitize_messages_request(&self, request: &mut MessagesRequest) {
        // Strict Anthropic-compatible servers reject unsigned thinking blocks
        // (for example after switching from Chat Completions or Gemini).
        strip_unsigned_anthropic_thinking_blocks(request);

        // DeepSeek disk KV caching is automatic and stateless; drop top-level
        // Anthropic-only cache/compaction controls that DeepSeek does not use.
        request.cache_control = None;
        request.context_management = None;

        // Normalize `output_config.effort` to DeepSeek's supported Messages
        // effort set (`low` / `high` / `max`). `none` disables thinking.
        let drop_normalized_output_config =
            if let Some(output_config) = request.output_config.as_mut() {
                let parsed = output_config
                    .effort
                    .as_deref()
                    .and_then(|raw| raw.parse::<ReasoningEffort>().ok());
                if let Some(parsed) = parsed {
                    match normalize_deepseek_effort(parsed) {
                        ReasoningEffort::None => {
                            output_config.effort = None;
                            request.thinking = Some(ThinkingConfig::Disabled);
                        }
                        normalized => {
                            output_config.effort = Some(normalized.as_str().to_owned());
                        }
                    }
                }
                output_config.effort.is_none() && output_config.format.is_none()
            } else {
                false
            };
        if drop_normalized_output_config {
            request.output_config = None;
        }

        // DeepSeek Messages returns HTTP 400 when forcing a client tool choice
        // (`any` or specific `tool`) while thinking mode is active.
        let forced_tool_choice = matches!(
            request.tool_choice,
            Some(ToolChoiceParam::Any | ToolChoiceParam::Tool { .. })
        );
        if forced_tool_choice && !matches!(request.thinking, Some(ThinkingConfig::Disabled)) {
            request.thinking = Some(ThinkingConfig::Disabled);
            let drop_forced_output_config =
                if let Some(output_config) = request.output_config.as_mut() {
                    output_config.effort = None;
                    output_config.format.is_none()
                } else {
                    false
                };
            if drop_forced_output_config {
                request.output_config = None;
            }
        }

        // Thinking is enabled by default on DeepSeek V4 unless explicitly
        // disabled; strip incompatible/no-op sampling controls in thinking mode.
        let thinking_enabled = !matches!(request.thinking, Some(ThinkingConfig::Disabled));
        if thinking_enabled {
            request.temperature = None;
            request.top_p = None;
            request.top_k = None;
        }
    }

    fn patch_responses_request(&self, request_body: &mut Value, policy: ResponsesRequestPolicy) {
        patch_deepseek_responses_request(request_body, policy);
    }
}

fn normalize_deepseek_effort(effort: ReasoningEffort) -> ReasoningEffort {
    match effort {
        ReasoningEffort::None => ReasoningEffort::None,
        ReasoningEffort::Minimal | ReasoningEffort::Low => ReasoningEffort::Low,
        ReasoningEffort::Medium | ReasoningEffort::High | ReasoningEffort::Xhigh => {
            ReasoningEffort::High
        }
        ReasoningEffort::Max | ReasoningEffort::Ultra => ReasoningEffort::Max,
    }
}

fn deepseek_thinking_disabled() -> ChatThinkingMode {
    ChatThinkingMode {
        thinking_type: ChatThinkingType::Disabled,
        clear_thinking: None,
    }
}

fn is_deepseek_flash_model(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    let slug = lower.rsplit(['/', ':']).next().unwrap_or(lower.as_str());
    slug == "deepseek-flash"
        || slug.starts_with("deepseek-flash-")
        || slug == "deepseek-v4-flash"
        || slug.starts_with("deepseek-v4-flash-")
        || slug == "deepseek-v4p1-flash"
        || slug.starts_with("deepseek-v4p1-flash-")
}

pub(crate) fn patch_deepseek_responses_request(
    request_body: &mut Value,
    policy: ResponsesRequestPolicy,
) {
    let Some(body) = request_body.as_object_mut() else {
        return;
    };

    // DeepSeek's Responses endpoint is stateless. These OpenAI fields are
    // unsupported (and silently ignored), so omit them rather than implying
    // continuity, storage, or provider-side cache controls that do not exist.
    for field in [
        "background",
        "conversation",
        "context_management",
        "include",
        "metadata",
        "previous_response_id",
        "prompt",
        "prompt_cache_key",
        "prompt_cache_retention",
        "safety_identifier",
        "service_tier",
        "store",
        "stream_options",
        "truncation",
    ] {
        body.remove(field);
    }

    // DeepSeek accepts `reasoning.summary` for compatibility but does not
    // generate one. Its documented Responses effort set is
    // none/low/high/max, so normalize Open Grok's broader menu explicitly
    // (both from `policy.local_effort` and any already-serialized effort).
    let effort = policy
        .local_effort
        .map(|effort| normalize_deepseek_effort(effort).as_str());
    if let Some(reasoning) = body.get_mut("reasoning").and_then(Value::as_object_mut) {
        reasoning.remove("summary");
        if let Some(effort) = effort {
            reasoning.insert("effort".to_owned(), Value::String(effort.to_owned()));
        } else if let Some(existing) = reasoning
            .get("effort")
            .and_then(Value::as_str)
            .and_then(|raw| raw.parse::<ReasoningEffort>().ok())
        {
            reasoning.insert(
                "effort".to_owned(),
                Value::String(normalize_deepseek_effort(existing).as_str().to_owned()),
            );
        }
    } else if let Some(effort) = effort {
        body.insert(
            "reasoning".to_owned(),
            serde_json::json!({ "effort": effort }),
        );
    }
    if body
        .get("reasoning")
        .and_then(Value::as_object)
        .is_some_and(serde_json::Map::is_empty)
    {
        body.remove("reasoning");
    }

    sanitize_deepseek_responses_input(body);
    sanitize_deepseek_responses_tools(body);
}

fn sanitize_deepseek_responses_input(body: &mut serde_json::Map<String, Value>) {
    let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) else {
        return;
    };
    let mut sanitized = Vec::with_capacity(input.len());
    for mut item in std::mem::take(input) {
        let is_reasoning = item.get("type").and_then(Value::as_str) == Some("reasoning");
        if is_reasoning {
            if sanitize_deepseek_reasoning_item(&mut item) {
                sanitized.push(item);
            }
            continue;
        }
        // DeepSeek Responses maps `role: "developer"` to `user` on
        // `deepseek-v4-pro`, downgrading instruction privilege. Rewrite to
        // `system`, which both Flash and Pro accept natively.
        if let Some(obj) = item.as_object_mut()
            && obj.get("role").and_then(Value::as_str) == Some("developer")
        {
            obj.insert("role".to_owned(), Value::String("system".to_owned()));
        }
        sanitized.push(item);
    }
    *input = sanitized;
}

fn sanitize_deepseek_reasoning_item(item: &mut Value) -> bool {
    let Some(obj) = item.as_object_mut() else {
        return false;
    };

    // Strip internal origin provenance prefix if still attached, and clear
    // foreign or empty IDs so xAI/Codex IDs never leak to `api.deepseek.com`.
    if let Some(id_str) = obj.get("id").and_then(Value::as_str).map(str::to_owned) {
        let (origin_provider, origin_backend, raw_id) = decode_reasoning_origin_id(&id_str);
        let foreign = origin_provider.is_some_and(|p| p != ModelProvider::DeepSeek)
            || origin_backend.is_some_and(|b| b != ApiBackend::Responses)
            || (origin_provider.is_none() && raw_id.starts_with("tco_"));
        if foreign || raw_id.is_empty() {
            obj.remove("id");
        } else if raw_id != id_str {
            obj.insert("id".to_owned(), Value::String(raw_id.to_owned()));
        }
    }

    // DeepSeek Responses uses plain-text `content: [reasoning_text]` only;
    // never forward foreign `encrypted_content`, `summary`, or output-only
    // `status` fields.
    obj.remove("encrypted_content");
    obj.remove("status");
    let summary = obj.remove("summary");

    let mut content_parts = extract_reasoning_text_parts(obj.get("content"));
    if content_parts.is_empty() {
        content_parts = extract_reasoning_text_parts(summary.as_ref());
    }
    if content_parts.is_empty() {
        return false;
    }

    obj.insert("content".to_owned(), Value::Array(content_parts));
    true
}

fn extract_reasoning_text_parts(value: Option<&Value>) -> Vec<Value> {
    let Some(parts) = value.and_then(Value::as_array) else {
        return Vec::new();
    };
    parts
        .iter()
        .filter_map(|part| part.get("text").and_then(Value::as_str))
        .filter(|text| !text.is_empty())
        .map(|text| {
            serde_json::json!({
                "type": "reasoning_text",
                "text": text,
            })
        })
        .collect()
}

fn sanitize_deepseek_responses_tools(body: &mut serde_json::Map<String, Value>) {
    let is_flash = body
        .get("model")
        .and_then(Value::as_str)
        .is_some_and(is_deepseek_flash_model);
    let tools_empty = {
        let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) else {
            return;
        };
        tools.retain_mut(|tool| {
            let kind = tool.get("type").and_then(Value::as_str);
            match kind {
                // xAI-only hosted search must never cross into DeepSeek.
                Some("x_search") => false,
                // OpenAI-shaped `web_search` is supported on `deepseek-v4-pro`
                // only; DeepSeek silently ignores it on `deepseek-flash` and
                // legacy Flash aliases, so strip it defensively there.
                Some("web_search") if is_flash => false,
                Some("web_search") => {
                    if let Some(obj) = tool.as_object_mut() {
                        obj.remove("external_web_access");
                    }
                    true
                }
                // Preserve `function` (including `defer_loading`), `custom`
                // (`apply_patch`), and `tool_search` declarations intact.
                _ => true,
            }
        });
        tools.is_empty()
    };
    if tools_empty {
        body.remove("tools");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::provider_adapter;
    use xai_grok_sampling_types::encode_reasoning_origin_id;
    use xai_grok_sampling_types::messages::{
        CacheControl, ContentBlock, Message, MessageContent, MessageRole, OutputConfig,
        OutputFormat, ThinkingDisplay,
    };
    use xai_grok_sampling_types::rs::ResponseFormatJsonSchema;
    use xai_grok_sampling_types::types::{ChatRequestMessage, ToolCallRequest, ToolDefinition};

    fn sample_tool() -> ToolDefinition {
        ToolDefinition::function(
            "read_file",
            Some("Read a file"),
            serde_json::json!({
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"]
            }),
        )
    }

    #[test]
    fn deepseek_strips_internal_message_model_ids_and_unsupported_json_schema() {
        let assistant = ChatRequestMessage::assistant("previous turn", "deepseek-v4-pro", None);
        assert!(assistant.model_id.is_some(), "constructor stamps model_id");
        let mut request = ChatCompletionRequest::new("deepseek-v4-pro", vec![assistant]);
        request.service_tier = Some("priority".to_owned());
        request.response_format = Some(ResponseFormat::JsonSchema {
            json_schema: ResponseFormatJsonSchema {
                description: None,
                name: "structured_output".to_owned(),
                schema: Some(serde_json::json!({"type": "object"})),
                strict: Some(true),
            },
        });

        provider_adapter(ModelProvider::DeepSeek).sanitize_chat_request(&mut request);

        assert!(request.messages[0].model_id.is_none());
        assert_eq!(request.service_tier, None);
        assert!(
            request.response_format.is_none(),
            "DeepSeek Chat Completions rejects response_format.type == json_schema"
        );

        let mut json_obj = ChatCompletionRequest::new("deepseek-v4-pro", Vec::new());
        json_obj.response_format = Some(ResponseFormat::JsonObject);
        provider_adapter(ModelProvider::DeepSeek).sanitize_chat_request(&mut json_obj);
        assert!(matches!(
            json_obj.response_format,
            Some(ResponseFormat::JsonObject)
        ));
    }

    #[test]
    fn deepseek_chat_normalizes_effort_guards_tool_choice_and_backfills_reasoning() {
        for (input, expected) in [
            (ReasoningEffort::None, ReasoningEffort::None),
            (ReasoningEffort::Minimal, ReasoningEffort::Low),
            (ReasoningEffort::Low, ReasoningEffort::Low),
            (ReasoningEffort::Medium, ReasoningEffort::High),
            (ReasoningEffort::High, ReasoningEffort::High),
            (ReasoningEffort::Xhigh, ReasoningEffort::High),
            (ReasoningEffort::Max, ReasoningEffort::Max),
            (ReasoningEffort::Ultra, ReasoningEffort::Max),
        ] {
            let mut request =
                ChatCompletionRequest::new("deepseek-flash", vec![ChatRequestMessage::user("hi")]);
            request.reasoning_effort = Some(input);
            request.temperature = Some(0.6);
            request.top_p = Some(0.9);
            request.frequency_penalty = Some(0.1);
            request.presence_penalty = Some(0.2);

            provider_adapter(ModelProvider::DeepSeek).sanitize_chat_request(&mut request);

            assert_eq!(request.reasoning_effort, Some(expected));
            if expected == ReasoningEffort::None {
                assert_eq!(request.temperature, Some(0.6));
                assert_eq!(request.top_p, Some(0.9));
            } else {
                assert_eq!(request.temperature, None);
                assert_eq!(request.top_p, None);
                assert_eq!(request.frequency_penalty, None);
                assert_eq!(request.presence_penalty, None);
            }
        }

        // Forced tool_choice (`required` or named function) disables thinking
        // so DeepSeek Chat Completions does not return HTTP 400.
        for forced in [ToolChoice::required(), ToolChoice::function("read_file")] {
            let mut request =
                ChatCompletionRequest::new("deepseek-flash", vec![ChatRequestMessage::user("go")])
                    .with_tools(vec![sample_tool()])
                    .with_tool_choice(forced);
            request.reasoning_effort = Some(ReasoningEffort::High);
            request.temperature = Some(0.2);

            provider_adapter(ModelProvider::DeepSeek).sanitize_chat_request(&mut request);

            assert_eq!(request.reasoning_effort, Some(ReasoningEffort::None));
            assert_eq!(
                request.thinking,
                Some(ChatThinkingMode {
                    thinking_type: ChatThinkingType::Disabled,
                    clear_thinking: None,
                })
            );
            assert_eq!(request.temperature, Some(0.2));
            let wire = serde_json::to_value(&request).expect("serializes");
            assert_eq!(wire["thinking"], serde_json::json!({"type": "disabled"}));
        }

        // Multi-turn thinking request with tools: preserves existing
        // `reasoning_content` across turns AND backfills `""` on any assistant
        // turn missing `reasoning_content` (both tool-calling and plain turns).
        let mut tool_assistant = ChatRequestMessage::assistant("", "gpt-5.4", None);
        tool_assistant.tool_calls =
            vec![ToolCallRequest::function("read_file", r#"{"path":"a"}"#).with_id("call_1")];
        let existing_reasoning = ChatRequestMessage::assistant(
            "first answer",
            "deepseek-flash",
            Some("preserved deepseek thoughts".to_owned()),
        );
        let plain_cross_provider =
            ChatRequestMessage::assistant("switched turn without thoughts", "gpt-5.4", None);
        let mut with_tools = ChatCompletionRequest::new(
            "deepseek-flash",
            vec![
                ChatRequestMessage::user("turn 1"),
                tool_assistant,
                ChatRequestMessage::tool("call_1", "contents"),
                existing_reasoning,
                ChatRequestMessage::user("turn 2"),
                plain_cross_provider,
                ChatRequestMessage::user("turn 3"),
            ],
        )
        .with_tools(vec![sample_tool()])
        .with_tool_choice(ToolChoice::auto());
        with_tools.reasoning_effort = Some(ReasoningEffort::High);

        provider_adapter(ModelProvider::DeepSeek).sanitize_chat_request(&mut with_tools);

        assert_eq!(with_tools.reasoning_effort, Some(ReasoningEffort::High));
        assert_eq!(with_tools.thinking, None);
        assert_eq!(
            with_tools.messages[1].reasoning_content.as_deref(),
            Some(""),
            "tool-call assistant turn from cross-provider switch must be backfilled"
        );
        assert_eq!(
            with_tools.messages[3].reasoning_content.as_deref(),
            Some("preserved deepseek thoughts"),
            "existing reasoning_content must survive across user turns"
        );
        assert_eq!(
            with_tools.messages[5].reasoning_content.as_deref(),
            Some(""),
            "non-tool-call assistant turn must also be backfilled when tools are active"
        );

        // Without tools, missing reasoning_content stays absent.
        let mut no_tools = ChatCompletionRequest::new(
            "deepseek-flash",
            vec![ChatRequestMessage::assistant(
                "answer",
                "deepseek-flash",
                None,
            )],
        );
        no_tools.reasoning_effort = Some(ReasoningEffort::High);
        provider_adapter(ModelProvider::DeepSeek).sanitize_chat_request(&mut no_tools);
        assert_eq!(no_tools.messages[0].reasoning_content, None);
    }

    #[test]
    fn deepseek_responses_normalizes_effort_and_drops_unsupported_state() {
        for (effort, expected) in [
            (ReasoningEffort::None, "none"),
            (ReasoningEffort::Minimal, "low"),
            (ReasoningEffort::Low, "low"),
            (ReasoningEffort::Medium, "high"),
            (ReasoningEffort::High, "high"),
            (ReasoningEffort::Xhigh, "high"),
            (ReasoningEffort::Max, "max"),
            (ReasoningEffort::Ultra, "max"),
        ] {
            let mut request = serde_json::json!({
                "input": [],
                "include": ["reasoning.encrypted_content"],
                "prompt_cache_key": "must-not-send",
                "reasoning": {"effort": "xhigh", "summary": "concise"},
                "store": true,
            });
            provider_adapter(ModelProvider::DeepSeek).patch_responses_request(
                &mut request,
                ResponsesRequestPolicy {
                    local_effort: Some(effort),
                    ..Default::default()
                },
            );
            assert_eq!(request["reasoning"]["effort"], expected);
            assert!(request["reasoning"].get("summary").is_none());
            assert!(request.get("include").is_none());
            assert!(request.get("prompt_cache_key").is_none());
            assert!(request.get("store").is_none());
        }

        // Also normalizes pre-serialized effort when `policy.local_effort` is None.
        let mut fallback = serde_json::json!({
            "input": [],
            "reasoning": {"effort": "ultra", "summary": "concise"},
        });
        provider_adapter(ModelProvider::DeepSeek)
            .patch_responses_request(&mut fallback, ResponsesRequestPolicy::default());
        assert_eq!(fallback["reasoning"]["effort"], "max");
        assert!(fallback["reasoning"].get("summary").is_none());
    }

    #[test]
    fn deepseek_responses_sanitizes_foreign_reasoning_projects_summary_and_rewrites_developer() {
        let codex_encrypted_only_id =
            encode_reasoning_origin_id(ModelProvider::Codex, ApiBackend::Responses, "rs_codex_1");
        let codex_with_summary_id =
            encode_reasoning_origin_id(ModelProvider::Codex, ApiBackend::Responses, "rs_codex_2");
        let deepseek_native_id =
            encode_reasoning_origin_id(ModelProvider::DeepSeek, ApiBackend::Responses, "rs_ds_1");

        let mut request = serde_json::json!({
            "model": "deepseek-v4-pro",
            "input": [
                {"type": "message", "role": "developer", "content": "System policy"},
                {
                    "type": "reasoning",
                    "id": codex_encrypted_only_id,
                    "summary": [],
                    "encrypted_content": "opaque-codex-blob"
                },
                {
                    "type": "reasoning",
                    "id": "tco_legacy_xai",
                    "summary": [],
                    "encrypted_content": "opaque-xai-blob"
                },
                {
                    "type": "reasoning",
                    "id": codex_with_summary_id,
                    "summary": [{"type": "summary_text", "text": "Promoted foreign summary"}],
                    "encrypted_content": "must-not-leak"
                },
                {
                    "type": "reasoning",
                    "id": "",
                    "summary": [{"type": "summary_text", "text": "Synthesized chat reasoning"}]
                },
                {
                    "type": "reasoning",
                    "id": deepseek_native_id,
                    "status": "completed",
                    "summary": [],
                    "content": [{"text": "Native DeepSeek thought"}]
                },
                {
                    "type": "custom_tool_call",
                    "call_id": "call_patch_1",
                    "name": "apply_patch",
                    "input": "*** Begin Patch\n*** End Patch"
                },
                {
                    "type": "custom_tool_call_output",
                    "call_id": "call_patch_1",
                    "output": "Success"
                }
            ]
        });

        provider_adapter(ModelProvider::DeepSeek).patch_responses_request(
            &mut request,
            ResponsesRequestPolicy {
                local_effort: Some(ReasoningEffort::High),
                ..Default::default()
            },
        );

        let serialized = request.to_string();
        assert!(!serialized.contains("opaque-codex-blob"));
        assert!(!serialized.contains("opaque-xai-blob"));
        assert!(!serialized.contains("must-not-leak"));
        assert!(!serialized.contains("tco_legacy_xai"));
        assert!(!serialized.contains("__og_origin__"));

        let input = request["input"].as_array().expect("input array");
        assert_eq!(input.len(), 6);
        assert_eq!(input[0]["role"], "system");

        assert_eq!(input[1]["type"], "reasoning");
        assert!(input[1].get("id").is_none());
        assert!(input[1].get("summary").is_none());
        assert!(input[1].get("encrypted_content").is_none());
        assert_eq!(
            input[1]["content"],
            serde_json::json!([{"type": "reasoning_text", "text": "Promoted foreign summary"}])
        );

        assert_eq!(input[2]["type"], "reasoning");
        assert!(input[2].get("id").is_none());
        assert_eq!(
            input[2]["content"],
            serde_json::json!([{"type": "reasoning_text", "text": "Synthesized chat reasoning"}])
        );

        assert_eq!(input[3]["type"], "reasoning");
        assert_eq!(input[3]["id"], "rs_ds_1");
        assert!(input[3].get("status").is_none());
        assert!(input[3].get("summary").is_none());
        assert_eq!(
            input[3]["content"],
            serde_json::json!([{"type": "reasoning_text", "text": "Native DeepSeek thought"}])
        );

        assert_eq!(input[4]["type"], "custom_tool_call");
        assert_eq!(input[4]["name"], "apply_patch");
        assert_eq!(input[5]["type"], "custom_tool_call_output");
    }

    #[test]
    fn deepseek_responses_gates_web_search_by_model_and_preserves_apply_patch_and_tool_search() {
        for flash_slug in [
            "deepseek-flash",
            "deepseek-v4-flash",
            "deepseek-v4-flash-vision-exp",
        ] {
            let mut flash_req = serde_json::json!({
                "model": flash_slug,
                "input": [],
                "tools": [
                    {"type": "function", "name": "read_file", "defer_loading": true},
                    {"type": "web_search"},
                    {"type": "x_search"},
                    {"type": "custom", "name": "apply_patch"},
                    {"type": "tool_search", "execution": "client", "description": "Search tools"}
                ]
            });

            provider_adapter(ModelProvider::DeepSeek)
                .patch_responses_request(&mut flash_req, ResponsesRequestPolicy::default());

            let tools = flash_req["tools"].as_array().expect("tools array");
            assert_eq!(
                tools.len(),
                3,
                "only web_search and x_search stripped on {flash_slug}"
            );
            assert!(
                tools
                    .iter()
                    .all(|t| t["type"] != "web_search" && t["type"] != "x_search")
            );
            assert_eq!(tools[0]["defer_loading"], true);
            assert_eq!(tools[1]["type"], "custom");
            assert_eq!(tools[1]["name"], "apply_patch");
            assert_eq!(tools[2]["type"], "tool_search");
            assert_eq!(tools[2]["execution"], "client");
        }

        // On `deepseek-v4-pro`, bare `web_search` survives (without
        // `external_web_access`), while `x_search` is still stripped.
        let mut pro_req = serde_json::json!({
            "model": "deepseek-v4-pro",
            "input": [],
            "tools": [
                {"type": "web_search", "external_web_access": true},
                {"type": "x_search"},
                {"type": "custom", "name": "apply_patch"}
            ]
        });
        provider_adapter(ModelProvider::DeepSeek)
            .patch_responses_request(&mut pro_req, ResponsesRequestPolicy::default());

        let pro_tools = pro_req["tools"].as_array().expect("pro tools");
        assert_eq!(pro_tools.len(), 2);
        assert_eq!(pro_tools[0]["type"], "web_search");
        assert!(pro_tools[0].get("external_web_access").is_none());
        assert_eq!(pro_tools[1]["type"], "custom");
        assert_eq!(pro_tools[1]["name"], "apply_patch");
    }

    #[test]
    fn deepseek_messages_sanitizes_unsigned_thinking_effort_tool_choice_and_sampling() {
        let mut request = MessagesRequest {
            model: "deepseek-flash".to_owned(),
            messages: vec![Message {
                role: MessageRole::Assistant,
                content: MessageContent::Blocks(vec![
                    ContentBlock::Thinking {
                        thinking: "unsigned foreign thought".to_owned(),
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
            max_tokens: 4096,
            temperature: Some(0.7),
            top_p: Some(0.9),
            top_k: Some(40),
            thinking: Some(ThinkingConfig::Adaptive {
                display: Some(ThinkingDisplay::Summarized),
            }),
            output_config: Some(OutputConfig {
                effort: Some("xhigh".to_owned()),
                format: None,
            }),
            cache_control: Some(CacheControl::ephemeral()),
            context_management: Some(serde_json::json!({"edits": []})),
            ..Default::default()
        };

        provider_adapter(ModelProvider::DeepSeek).sanitize_messages_request(&mut request);

        let MessageContent::Blocks(blocks) = &request.messages[0].content else {
            panic!("expected block content");
        };
        assert_eq!(blocks.len(), 2);
        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking { signature, .. } if signature == "sig_valid"
        ));
        assert_eq!(request.cache_control, None);
        assert_eq!(request.context_management, None);
        assert_eq!(
            request
                .output_config
                .as_ref()
                .and_then(|c| c.effort.as_deref()),
            Some("high")
        );
        assert_eq!(request.temperature, None);
        assert_eq!(request.top_p, None);
        assert_eq!(request.top_k, None);

        // Forced tool_choice disables thinking and preserves temperature.
        let mut forced = MessagesRequest {
            model: "deepseek-v4-pro".to_owned(),
            max_tokens: 1024,
            temperature: Some(0.3),
            tool_choice: Some(ToolChoiceParam::Tool {
                name: "read_file".to_owned(),
            }),
            thinking: Some(ThinkingConfig::Adaptive { display: None }),
            output_config: Some(OutputConfig {
                effort: Some("high".to_owned()),
                format: Some(OutputFormat::JsonSchema {
                    schema: serde_json::json!({"type": "object"}),
                }),
            }),
            ..Default::default()
        };
        provider_adapter(ModelProvider::DeepSeek).sanitize_messages_request(&mut forced);

        assert!(matches!(forced.thinking, Some(ThinkingConfig::Disabled)));
        assert_eq!(forced.temperature, Some(0.3));
        assert!(
            forced
                .output_config
                .as_ref()
                .and_then(|c| c.effort.as_deref())
                .is_none()
        );
        assert!(
            forced
                .output_config
                .as_ref()
                .and_then(|c| c.format.as_ref())
                .is_some()
        );
    }

    #[test]
    fn deepseek_default_headers_pin_anthropic_version_only_on_messages() {
        fn headers_for(backend: ApiBackend, pinned: Option<&str>) -> HeaderMap {
            let mut headers = HeaderMap::new();
            headers.insert("x-grok-session-id", HeaderValue::from_static("private"));
            if let Some(pinned) = pinned {
                headers.insert(
                    "anthropic-version",
                    HeaderValue::from_str(pinned).expect("valid header"),
                );
            }
            provider_adapter(ModelProvider::DeepSeek).apply_default_headers(
                &mut headers,
                &SamplerConfig {
                    max_request_bytes: None,
                    api_key: Some("test-key".to_owned()),
                    base_url: "https://api.deepseek.com".to_owned(),
                    model: "deepseek-flash".to_owned(),
                    max_completion_tokens: None,
                    temperature: None,
                    top_p: None,
                    api_backend: backend,
                    provider: ModelProvider::DeepSeek,
                    auth_scheme: crate::config::AuthScheme::Bearer,
                    extra_headers: indexmap::IndexMap::new(),
                    query_params: indexmap::IndexMap::new(),
                    env_http_headers: indexmap::IndexMap::new(),
                    context_window: 1_048_576,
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

        for backend in [ApiBackend::ChatCompletions, ApiBackend::Responses] {
            let other = headers_for(backend, None);
            assert!(other.get("anthropic-version").is_none());
            assert!(other.get("x-grok-session-id").is_none());
        }
    }
}
