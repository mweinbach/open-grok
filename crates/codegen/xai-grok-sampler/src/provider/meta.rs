//! Meta Superintelligence / `dev.meta.ai` transport policy.

use reqwest::header::{HeaderMap, HeaderValue};
use serde_json::Value;
use xai_grok_sampling_types::conversation::decode_reasoning_origin_id;
use xai_grok_sampling_types::messages::{
    ContentBlock, MessageContent, MessagesRequest, ToolChoiceParam,
};
use xai_grok_sampling_types::{
    ApiBackend, ChatCompletionRequest, ModelProvider, ReasoningEffort, ToolChoice,
};

use crate::config::SamplerConfig;

use super::{
    ANTHROPIC_VERSION, ProviderAdapter, ResponsesRequestPolicy, ensure_reasoning_object,
    strip_unsigned_anthropic_thinking_blocks,
};

#[derive(Debug)]
pub struct MetaProvider;

impl ProviderAdapter for MetaProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Meta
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

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        request.service_tier = None;
        request.thinking = None;
        request.reasoning = None;
        request.search_parameters = None;
        request.prompt_cache_options = None;
        request.cache_control = None;
        request.session_id = None;
        request.reasoning_history = None;
        request.context_length_exceeded_behavior = None;
        request.tool_stream = None;
        request.plugins = None;
        request.provider = None;

        if request
            .prompt_cache_key
            .as_deref()
            .is_some_and(|key| key.trim().is_empty())
        {
            request.prompt_cache_key = None;
        }
        if !request
            .prompt_cache_retention
            .as_deref()
            .is_some_and(is_valid_meta_cache_retention)
        {
            request.prompt_cache_retention = None;
        }

        let model = request.model.as_deref();
        if let Some(effort) = request.reasoning_effort {
            request.reasoning_effort = Some(normalize_meta_reasoning_effort(effort, model));
        }

        sanitize_sampling_pair(&mut request.temperature, &mut request.top_p);

        for message in &mut request.messages {
            message.model_id = None;
            message.reasoning = None;
            message.reasoning_details = None;
            for tool_call in &mut message.tool_calls {
                tool_call.extra_content = None;
                tool_call.function.name = sanitize_meta_tool_name(&tool_call.function.name);
            }
        }
        if let Some(tools) = &mut request.tools {
            for tool in tools {
                tool.function.name = sanitize_meta_tool_name(&tool.function.name);
            }
        }
        if let Some(ToolChoice::Function { function, .. }) = &mut request.tool_choice {
            function.name = sanitize_meta_tool_name(&function.name);
        }
    }

    fn sanitize_messages_request(&self, request: &mut MessagesRequest) {
        strip_unsigned_anthropic_thinking_blocks(request);
        sanitize_sampling_pair(&mut request.temperature, &mut request.top_p);

        if let Some(output_config) = &mut request.output_config
            && let Some(effort_str) = output_config.effort.take()
            && let Ok(effort) = effort_str.parse::<ReasoningEffort>()
        {
            let normalized = normalize_meta_reasoning_effort(effort, Some(&request.model));
            output_config.effort = Some(normalized.as_str().to_owned());
        }

        if let Some(tools) = &mut request.tools {
            for tool in tools {
                let is_web_search = tool
                    .tool_type
                    .as_deref()
                    .is_some_and(|tool_type| tool_type.starts_with("web_search"))
                    || tool.name == "web_search";
                if is_web_search {
                    // Meta's Messages endpoint accepts `user_location` on
                    // `web_search` but rejects domain filters and `max_uses`
                    // with HTTP 400.
                    if let Some(extra) = &mut tool.extra {
                        extra.remove("allowed_domains");
                        extra.remove("blocked_domains");
                        extra.remove("max_uses");
                        if extra.is_empty() {
                            tool.extra = None;
                        }
                    }
                } else if tool.tool_type.is_none() {
                    tool.name = sanitize_meta_tool_name(&tool.name);
                }
            }
        }

        for message in &mut request.messages {
            if let MessageContent::Blocks(blocks) = &mut message.content {
                for block in blocks {
                    if let ContentBlock::ToolUse { name, .. } = block {
                        *name = sanitize_meta_tool_name(name);
                    }
                }
            }
        }
        if let Some(ToolChoiceParam::Tool { name }) = &mut request.tool_choice {
            *name = sanitize_meta_tool_name(name);
        }
    }

    fn patch_responses_request(&self, request_body: &mut Value, policy: ResponsesRequestPolicy) {
        patch_meta_responses_request(request_body, policy);
    }
}

/// Whether a Meta model slug supports `reasoning.effort = "max"`.
///
/// Per `dev.meta.ai/docs/reasoning`:
/// - `muse-wonder-*` and `muse-ember-*` (non-contributor) support `max`.
/// - `muse-spark-1.3` and newer non-contributor Spark versions support `max`.
/// - `muse-spark-1.1`, `muse-spark-1.2`, any `*-contributor` variant, and
///   unknown/missing model IDs cap at `xhigh` (fail-closed so legacy models
///   never receive HTTP 400).
pub(crate) fn meta_model_supports_max_effort(model: Option<&str>) -> bool {
    let Some(raw) = model.map(str::trim).filter(|model| !model.is_empty()) else {
        return false;
    };
    let normalized = raw
        .strip_prefix("meta:")
        .unwrap_or(raw)
        .to_ascii_lowercase();
    if normalized.contains("contributor") {
        return false;
    }
    if normalized.starts_with("muse-wonder-") || normalized.starts_with("muse-ember-") {
        return true;
    }
    if let Some(version) = normalized.strip_prefix("muse-spark-") {
        return parse_major_minor(version)
            .is_some_and(|(major, minor)| major > 1 || (major == 1 && minor >= 3));
    }
    false
}

fn parse_major_minor(version: &str) -> Option<(u32, u32)> {
    let mut parts = version.split('.');
    let major_digits: String = parts
        .next()?
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    if major_digits.is_empty() {
        return None;
    }
    let major: u32 = major_digits.parse().ok()?;
    let minor = match parts.next() {
        Some(minor_raw) => {
            let minor_digits: String = minor_raw.chars().take_while(char::is_ascii_digit).collect();
            if minor_digits.is_empty() {
                0
            } else {
                minor_digits.parse().ok()?
            }
        }
        None => 0,
    };
    Some((major, minor))
}

/// Normalize Open Grok's reasoning-effort menu onto Meta's accepted values.
///
/// All Muse Wonder / Spark / Ember models reject `"none"` and `"ultra"` with
/// HTTP 400, and legacy/contributor Spark models reject `"max"` with HTTP 400.
pub(crate) fn normalize_meta_reasoning_effort(
    effort: ReasoningEffort,
    model: Option<&str>,
) -> ReasoningEffort {
    match effort {
        ReasoningEffort::None | ReasoningEffort::Minimal => ReasoningEffort::Minimal,
        ReasoningEffort::Low => ReasoningEffort::Low,
        ReasoningEffort::Medium => ReasoningEffort::Medium,
        ReasoningEffort::High => ReasoningEffort::High,
        ReasoningEffort::Xhigh => ReasoningEffort::Xhigh,
        ReasoningEffort::Max | ReasoningEffort::Ultra => {
            if meta_model_supports_max_effort(model) {
                ReasoningEffort::Max
            } else {
                ReasoningEffort::Xhigh
            }
        }
    }
}

/// Sanitize a tool name to Meta's wire constraint: `^[a-zA-Z0-9_. -]+$` with
/// at most one dot (`>= 2` dots returns HTTP 400).
pub(crate) fn sanitize_meta_tool_name(name: &str) -> String {
    let mut sanitized: String = name
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | ' ' | '-') {
                ch
            } else {
                '_'
            }
        })
        .collect();
    if sanitized.bytes().filter(|&b| b == b'.').count() >= 2 {
        sanitized = sanitized.replace('.', "_");
    }
    sanitized
}

fn is_valid_meta_cache_retention(value: &str) -> bool {
    matches!(value, "in_memory" | "24h")
}

fn sanitize_sampling_pair(temperature: &mut Option<f32>, top_p: &mut Option<f32>) {
    if temperature.is_some_and(|value| !value.is_finite()) {
        *temperature = None;
    }
    if top_p.is_some_and(|value| !value.is_finite() || value <= 0.0) {
        *top_p = None;
    }
    if temperature.is_some() && top_p.is_some() {
        *top_p = None;
    }
}

fn sanitize_json_sampling_pair(body: &mut serde_json::Map<String, Value>) {
    if body
        .get("temperature")
        .is_some_and(|value| value.as_f64().is_none_or(|n| !n.is_finite()))
    {
        body.remove("temperature");
    }
    if body
        .get("top_p")
        .is_some_and(|value| value.as_f64().is_none_or(|n| !n.is_finite() || n <= 0.0))
    {
        body.remove("top_p");
    }
    if body.contains_key("temperature") && body.contains_key("top_p") {
        body.remove("top_p");
    }
}

fn ensure_include_contains(body: &mut serde_json::Map<String, Value>, entry: &str) {
    let include = body
        .entry("include".to_owned())
        .or_insert_with(|| Value::Array(Vec::new()));
    if !include.is_array() {
        *include = Value::Array(Vec::new());
    }
    if let Some(items) = include.as_array_mut()
        && !items.iter().any(|item| item.as_str() == Some(entry))
    {
        items.push(Value::String(entry.to_owned()));
    }
}

fn remove_include_entry(body: &mut serde_json::Map<String, Value>, entry: &str) {
    let should_remove = if let Some(items) = body.get_mut("include").and_then(Value::as_array_mut) {
        items.retain(|item| item.as_str() != Some(entry));
        items.is_empty()
    } else {
        false
    };
    if should_remove {
        body.remove("include");
    }
}

fn is_valid_reasoning_successor(item: &Value) -> bool {
    if item.get("role").and_then(Value::as_str) == Some("assistant") {
        return true;
    }
    matches!(
        item.get("type").and_then(Value::as_str),
        Some(
            "function_call"
                | "custom_tool_call"
                | "web_search_call"
                | "code_interpreter_call"
                | "tool_search_call"
                | "mcp_call"
        )
    )
}

/// Validate and normalize one Responses `type: "reasoning"` input item for Meta.
///
/// Returns `true` when the item carries non-empty Meta-compatible
/// `encrypted_content` and is safe to replay; returns `false` when it originated
/// from a foreign provider/backend or lacks encrypted content (which Meta
/// rejects with HTTP 400).
fn sanitize_meta_reasoning_item(item: &mut Value) -> bool {
    let Some(obj) = item.as_object_mut() else {
        return false;
    };

    let has_encrypted = obj
        .get("encrypted_content")
        .and_then(Value::as_str)
        .is_some_and(|blob| !blob.trim().is_empty());
    if !has_encrypted {
        return false;
    }

    if let Some(id_str) = obj.get("id").and_then(Value::as_str).map(str::to_owned) {
        let (origin_provider, origin_backend, raw_id) = decode_reasoning_origin_id(&id_str);
        if origin_provider.is_some_and(|provider| provider != ModelProvider::Meta)
            || origin_backend.is_some_and(|backend| backend != ApiBackend::Responses)
            || (origin_provider.is_none() && raw_id.starts_with("tco_"))
        {
            return false;
        }
        let cleaned_id = raw_id.trim();
        if cleaned_id.is_empty() {
            obj.remove("id");
        } else if origin_provider.is_some() || cleaned_id != id_str {
            obj.insert("id".to_owned(), Value::String(cleaned_id.to_owned()));
        }
    } else if obj.contains_key("id") {
        obj.remove("id");
    }

    // `status` is output-only on Responses reasoning items.
    obj.remove("status");
    true
}

fn sanitize_json_name_field(obj: &mut serde_json::Map<String, Value>) {
    let sanitized = obj.get("name").and_then(Value::as_str).and_then(|name| {
        let next = sanitize_meta_tool_name(name);
        (next != name).then_some(next)
    });
    if let Some(sanitized) = sanitized {
        obj.insert("name".to_owned(), Value::String(sanitized));
    }
}

fn sanitize_meta_responses_input(input: &mut Vec<Value>) {
    // Pass 1: drop foreign/bare reasoning items and sanitize tool-call names.
    let mut filtered = Vec::with_capacity(input.len());
    for mut item in std::mem::take(input) {
        match item.get("type").and_then(Value::as_str) {
            Some("reasoning") => {
                if sanitize_meta_reasoning_item(&mut item) {
                    filtered.push(item);
                }
            }
            Some("function_call" | "custom_tool_call") => {
                if let Some(obj) = item.as_object_mut() {
                    sanitize_json_name_field(obj);
                }
                filtered.push(item);
            }
            _ => filtered.push(item),
        }
    }

    // Pass 2: Meta returns HTTP 400 when a `reasoning` item is trailing or
    // directly precedes `user` / `system` / `developer` / tool-output items
    // without an intervening assistant message or model tool call.
    let mut keep = vec![true; filtered.len()];
    let mut next_non_reasoning_valid = false;
    for index in (0..filtered.len()).rev() {
        let item = &filtered[index];
        if item.get("type").and_then(Value::as_str) == Some("reasoning") {
            keep[index] = next_non_reasoning_valid;
        } else {
            next_non_reasoning_valid = is_valid_reasoning_successor(item);
        }
    }

    let mut index = 0;
    filtered.retain(|_| {
        let retain = keep[index];
        index += 1;
        retain
    });
    *input = filtered;
}

fn sanitize_meta_responses_tool(tool: &mut Value) {
    let Some(obj) = tool.as_object_mut() else {
        return;
    };
    match obj.get("type").and_then(Value::as_str) {
        Some("function" | "custom") => {
            sanitize_json_name_field(obj);
            obj.remove("cache_control");
            obj.remove("input_schema");
            if obj.get("parameters").is_some_and(Value::is_null) {
                obj.remove("parameters");
            }
            if obj.get("strict").is_some_and(Value::is_null) {
                obj.remove("strict");
            }
        }
        Some("namespace") => {
            sanitize_json_name_field(obj);
            if let Some(nested) = obj.get_mut("tools").and_then(Value::as_array_mut) {
                for entry in nested {
                    sanitize_meta_responses_tool(entry);
                }
            }
        }
        Some("web_search") => {
            // `external_web_access` is a Codex-only `web_search` flag.
            obj.remove("external_web_access");
        }
        _ => {}
    }
}

pub(crate) fn patch_meta_responses_request(
    request_body: &mut Value,
    policy: ResponsesRequestPolicy,
) {
    let model = request_body
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_owned);

    let Some(body) = request_body.as_object_mut() else {
        return;
    };

    for field in [
        "background",
        "client_metadata",
        "context_management",
        "conversation",
        "logprobs",
        "prompt",
        "safety_identifier",
        "service_tier",
        "stream_options",
        "stream_tool_calls",
        "top_logprobs",
    ] {
        body.remove(field);
    }

    // Meta rejects `truncation: "auto"` with HTTP 400; only `"disabled"` or
    // omitted is accepted.
    if body
        .get("truncation")
        .is_some_and(|value| value.as_str() != Some("disabled"))
    {
        body.remove("truncation");
    }

    if body
        .get("previous_response_id")
        .is_some_and(|value| value.is_null() || value.as_str().is_some_and(|s| s.trim().is_empty()))
    {
        body.remove("previous_response_id");
    }
    let has_previous_response_id = body
        .get("previous_response_id")
        .and_then(Value::as_str)
        .is_some_and(|id| !id.trim().is_empty());

    // Stateless ZDR contract: `store: false` + `include: ["reasoning.encrypted_content"]`.
    // Never combine `include: ["reasoning.encrypted_content"]` with `previous_response_id` (400).
    if has_previous_response_id {
        remove_include_entry(body, "reasoning.encrypted_content");
    } else {
        body.insert("store".to_owned(), Value::Bool(false));
        ensure_include_contains(body, "reasoning.encrypted_content");
    }

    // Preserve `prompt_cache_key` and default `prompt_cache_retention: "24h"`
    // when a cache key is present (omitting both on unkeyed auxiliary calls).
    let has_cache_key = body
        .get("prompt_cache_key")
        .and_then(Value::as_str)
        .is_some_and(|key| !key.trim().is_empty());
    if !has_cache_key {
        body.remove("prompt_cache_key");
    }
    if body
        .get("prompt_cache_retention")
        .is_some_and(|value| !value.as_str().is_some_and(is_valid_meta_cache_retention))
    {
        body.remove("prompt_cache_retention");
    }
    if has_cache_key && !body.contains_key("prompt_cache_retention") {
        body.insert(
            "prompt_cache_retention".to_owned(),
            Value::String("24h".to_owned()),
        );
    }

    sanitize_json_sampling_pair(body);

    if let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) {
        sanitize_meta_responses_input(input);
    }

    if let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) {
        for tool in tools {
            sanitize_meta_responses_tool(tool);
        }
    }

    if let Some(tool_choice) = body.get_mut("tool_choice").and_then(Value::as_object_mut)
        && matches!(
            tool_choice.get("type").and_then(Value::as_str),
            Some("function" | "custom")
        )
    {
        sanitize_json_name_field(tool_choice);
    }

    let resolved_effort = policy.local_effort.or_else(|| {
        body.get("reasoning")
            .and_then(|reasoning| reasoning.get("effort"))
            .and_then(Value::as_str)
            .and_then(|effort| effort.parse::<ReasoningEffort>().ok())
    });

    if let Some(effort) = resolved_effort {
        let normalized = normalize_meta_reasoning_effort(effort, model.as_deref());
        ensure_reasoning_object(request_body);
        request_body["reasoning"]["effort"] = Value::String(normalized.as_str().to_owned());
    } else if let Some(reasoning) = request_body
        .get_mut("reasoning")
        .and_then(Value::as_object_mut)
    {
        reasoning.remove("effort");
    }

    match policy
        .reasoning_summary
        .and_then(|summary| summary.wire_value())
    {
        Some(summary) => {
            ensure_reasoning_object(request_body);
            request_body["reasoning"]["summary"] = Value::String(summary.to_owned());
        }
        None => {
            if let Some(reasoning) = request_body
                .get_mut("reasoning")
                .and_then(Value::as_object_mut)
            {
                reasoning.remove("summary");
            }
        }
    }

    if request_body
        .get("reasoning")
        .and_then(Value::as_object)
        .is_some_and(serde_json::Map::is_empty)
        && let Some(body) = request_body.as_object_mut()
    {
        body.remove("reasoning");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::provider_adapter;
    use xai_grok_sampling_types::conversation::encode_reasoning_origin_id;
    use xai_grok_sampling_types::messages::{Message, MessageRole, OutputConfig, ToolParam};
    use xai_grok_sampling_types::types::{ChatRequestMessage, ToolCallRequest, ToolDefinition};
    use xai_grok_sampling_types::{
        ChatReasoningConfig, ChatThinkingMode, ReasoningSummary, SamplingError,
    };

    #[test]
    fn meta_responses_preserves_stateless_contract_cache_and_meta_reasoning() {
        let meta_reasoning_id =
            encode_reasoning_origin_id(ModelProvider::Meta, ApiBackend::Responses, "rs_meta_1");
        let mut request = serde_json::json!({
            "model": "muse-spark-1.3",
            "input": [
                {"type": "message", "role": "user", "content": "first question"},
                {
                    "type": "reasoning",
                    "id": meta_reasoning_id,
                    "status": "completed",
                    "encrypted_content": "meta-cipher-1"
                },
                {"type": "function_call", "call_id": "call_1", "name": "read_file", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "ok"},
                {"type": "message", "role": "assistant", "content": "first answer"},
                {"type": "message", "role": "user", "content": "follow-up"}
            ],
            "include": ["web_search_call.action.sources"],
            "prompt_cache_key": "sess-affinity-42",
            "reasoning": {"effort": "high", "summary": "concise"},
            "store": true,
        });

        provider_adapter(ModelProvider::Meta).patch_responses_request(
            &mut request,
            ResponsesRequestPolicy {
                local_effort: Some(ReasoningEffort::Max),
                reasoning_summary: Some(ReasoningSummary::Auto),
                ..Default::default()
            },
        );

        assert_eq!(request["store"], false);
        assert_eq!(
            request["include"],
            serde_json::json!([
                "web_search_call.action.sources",
                "reasoning.encrypted_content"
            ])
        );
        assert_eq!(request["prompt_cache_key"], "sess-affinity-42");
        assert_eq!(request["prompt_cache_retention"], "24h");
        assert_eq!(request["reasoning"]["effort"], "max");
        assert_eq!(request["reasoning"]["summary"], "auto");

        let input = request["input"].as_array().expect("input array");
        assert_eq!(input.len(), 6);
        assert_eq!(input[1]["type"], "reasoning");
        assert_eq!(input[1]["id"], "rs_meta_1");
        assert_eq!(input[1]["encrypted_content"], "meta-cipher-1");
        assert!(input[1].get("status").is_none());
    }

    #[test]
    fn meta_responses_preserves_explicit_retention_and_guards_auxiliary_and_previous_id() {
        let mut explicit_in_memory = serde_json::json!({
            "model": "muse-wonder-1.0",
            "input": [{"type": "message", "role": "user", "content": "hi"}],
            "prompt_cache_key": "sess-1",
            "prompt_cache_retention": "in_memory",
        });
        provider_adapter(ModelProvider::Meta)
            .patch_responses_request(&mut explicit_in_memory, ResponsesRequestPolicy::default());
        assert_eq!(explicit_in_memory["prompt_cache_key"], "sess-1");
        assert_eq!(explicit_in_memory["prompt_cache_retention"], "in_memory");

        let mut auxiliary = serde_json::json!({
            "model": "muse-ember-1.0",
            "input": [{"type": "message", "role": "user", "content": "summarize"}],
        });
        provider_adapter(ModelProvider::Meta)
            .patch_responses_request(&mut auxiliary, ResponsesRequestPolicy::default());
        assert_eq!(auxiliary["store"], false);
        assert!(auxiliary.get("prompt_cache_key").is_none());
        assert!(auxiliary.get("prompt_cache_retention").is_none());

        let mut with_prev = serde_json::json!({
            "model": "muse-spark-1.3",
            "previous_response_id": "resp_prev_1",
            "include": ["reasoning.encrypted_content", "web_search_call.action.sources"],
            "input": [{"type": "message", "role": "user", "content": "continue"}],
        });
        provider_adapter(ModelProvider::Meta)
            .patch_responses_request(&mut with_prev, ResponsesRequestPolicy::default());
        assert_eq!(
            with_prev["include"],
            serde_json::json!(["web_search_call.action.sources"])
        );
    }

    #[test]
    fn meta_responses_clamps_reasoning_effort_per_model_family() {
        let cases = [
            ("muse-wonder-1.0", ReasoningEffort::None, "minimal"),
            ("muse-wonder-1.0", ReasoningEffort::Minimal, "minimal"),
            ("muse-wonder-1.0", ReasoningEffort::Max, "max"),
            ("muse-wonder-1.0", ReasoningEffort::Ultra, "max"),
            ("muse-spark-1.3", ReasoningEffort::None, "minimal"),
            ("muse-spark-1.3", ReasoningEffort::Max, "max"),
            ("muse-spark-1.3", ReasoningEffort::Ultra, "max"),
            ("muse-ember-1.0", ReasoningEffort::Max, "max"),
            ("muse-ember-1.0", ReasoningEffort::Ultra, "max"),
            ("muse-spark-1.3-contributor", ReasoningEffort::Max, "xhigh"),
            (
                "muse-spark-1.3-contributor",
                ReasoningEffort::Ultra,
                "xhigh",
            ),
            ("muse-spark-1.2", ReasoningEffort::None, "minimal"),
            ("muse-spark-1.2", ReasoningEffort::High, "high"),
            ("muse-spark-1.2", ReasoningEffort::Max, "xhigh"),
            ("muse-spark-1.2", ReasoningEffort::Ultra, "xhigh"),
            ("muse-spark-1.2-contributor", ReasoningEffort::Max, "xhigh"),
            ("muse-spark-1.1", ReasoningEffort::Max, "xhigh"),
            ("muse-spark-1.4", ReasoningEffort::Max, "max"),
        ];

        for (model, effort, expected) in cases {
            let mut request = serde_json::json!({
                "model": model,
                "input": [{"type": "message", "role": "user", "content": "hello"}],
                "reasoning": {"effort": effort.as_str(), "summary": "concise"},
            });
            provider_adapter(ModelProvider::Meta).patch_responses_request(
                &mut request,
                ResponsesRequestPolicy {
                    local_effort: Some(effort),
                    reasoning_summary: None,
                    ..Default::default()
                },
            );
            assert_eq!(
                request["reasoning"]["effort"], expected,
                "model={model} effort={effort:?}"
            );
            assert!(request["reasoning"].get("summary").is_none());
        }
    }

    #[test]
    fn meta_responses_strips_foreign_bare_and_misplaced_reasoning_items() {
        let codex_id =
            encode_reasoning_origin_id(ModelProvider::Codex, ApiBackend::Responses, "rs_codex");
        let xai_id =
            encode_reasoning_origin_id(ModelProvider::Xai, ApiBackend::Responses, "rs_xai");
        let meta_chat_id =
            encode_reasoning_origin_id(ModelProvider::Meta, ApiBackend::ChatCompletions, "");
        let meta_ok_1 =
            encode_reasoning_origin_id(ModelProvider::Meta, ApiBackend::Responses, "rs_meta_ok");
        let meta_ok_2 = encode_reasoning_origin_id(ModelProvider::Meta, ApiBackend::Responses, "");
        let meta_bad_pos =
            encode_reasoning_origin_id(ModelProvider::Meta, ApiBackend::Responses, "rs_dangling");

        let mut request = serde_json::json!({
            "model": "muse-wonder-1.0",
            "input": [
                {"type": "message", "role": "developer", "content": "rules"},
                {"type": "message", "role": "user", "content": "turn 1"},
                // Foreign providers & wrong backend -> must be dropped
                {"type": "reasoning", "id": codex_id, "encrypted_content": "codex-blob"},
                {"type": "reasoning", "id": xai_id, "encrypted_content": "xai-blob"},
                {"type": "reasoning", "id": "tco_legacy_xai", "encrypted_content": "legacy-blob"},
                {"type": "reasoning", "id": meta_chat_id, "encrypted_content": "chat-blob"},
                // Bare reasoning without encrypted_content -> must be dropped
                {"type": "reasoning", "id": "rs_bare", "summary": [{"type": "summary_text", "text": "only summary"}]},
                // Valid Meta reasoning before assistant -> kept
                {"type": "reasoning", "id": meta_ok_1, "encrypted_content": "meta-blob-1"},
                {"type": "message", "role": "assistant", "content": "answer 1"},
                // Misplaced Meta reasoning directly before user -> dropped
                {"type": "reasoning", "id": meta_bad_pos, "encrypted_content": "meta-dangling-1"},
                {"type": "reasoning", "id": "rs_dangling_2", "encrypted_content": "meta-dangling-2"},
                {"type": "message", "role": "user", "content": "turn 2"},
                // Valid Meta reasoning with empty raw id before custom_tool_call -> kept without empty id
                {"type": "reasoning", "id": meta_ok_2, "encrypted_content": "meta-blob-2"},
                {"type": "custom_tool_call", "call_id": "call_patch", "name": "apply_patch", "input": "*** Begin Patch"},
                {"type": "custom_tool_call_output", "call_id": "call_patch", "output": "patched"},
                // Trailing Meta reasoning at end of input -> dropped
                {"type": "reasoning", "id": "rs_trailing", "encrypted_content": "meta-trailing"}
            ],
        });

        provider_adapter(ModelProvider::Meta)
            .patch_responses_request(&mut request, ResponsesRequestPolicy::default());

        let input = request["input"].as_array().expect("input array");
        let reasoning_blobs: Vec<&str> = input
            .iter()
            .filter(|item| item.get("type").and_then(Value::as_str) == Some("reasoning"))
            .filter_map(|item| item.get("encrypted_content").and_then(Value::as_str))
            .collect();
        assert_eq!(reasoning_blobs, vec!["meta-blob-1", "meta-blob-2"]);

        let first_reasoning = input
            .iter()
            .find(|item| {
                item.get("encrypted_content").and_then(Value::as_str) == Some("meta-blob-1")
            })
            .expect("first Meta reasoning item");
        assert_eq!(first_reasoning["id"], "rs_meta_ok");

        let second_reasoning = input
            .iter()
            .find(|item| {
                item.get("encrypted_content").and_then(Value::as_str) == Some("meta-blob-2")
            })
            .expect("second Meta reasoning item");
        assert!(second_reasoning.get("id").is_none());
    }

    #[test]
    fn meta_responses_sanitizes_unsupported_fields_and_multi_dot_tool_names() {
        let mut request = serde_json::json!({
            "model": "muse-spark-1.3",
            "truncation": "auto",
            "logprobs": true,
            "top_logprobs": 5,
            "service_tier": "priority",
            "stream_tool_calls": true,
            "client_metadata": {"sandbox": "seatbelt"},
            "temperature": 0.7,
            "top_p": 0.9,
            "tools": [
                {"type": "web_search", "external_web_access": true},
                {
                    "type": "function",
                    "name": "org.service.list_items",
                    "parameters": {"type": "object", "properties": {}},
                    "cache_control": {"type": "ephemeral"},
                    "strict": null
                },
                {
                    "type": "function",
                    "name": "mcp.search",
                    "parameters": {"type": "object", "properties": {}}
                },
                {
                    "type": "namespace",
                    "name": "a.b.ns",
                    "tools": [
                        {"type": "function", "name": "ns.v1.run", "parameters": null}
                    ]
                }
            ],
            "tool_choice": {"type": "function", "name": "org.service.list_items"},
            "input": [
                {"type": "message", "role": "user", "content": "run"},
                {"type": "function_call", "call_id": "c1", "name": "org.service.list_items", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "done"}
            ]
        });

        provider_adapter(ModelProvider::Meta)
            .patch_responses_request(&mut request, ResponsesRequestPolicy::default());

        assert!(request.get("truncation").is_none());
        assert!(request.get("logprobs").is_none());
        assert!(request.get("top_logprobs").is_none());
        assert!(request.get("service_tier").is_none());
        assert!(request.get("stream_tool_calls").is_none());
        assert!(request.get("client_metadata").is_none());
        assert_eq!(request["temperature"], 0.7);
        assert!(request.get("top_p").is_none());

        assert!(request["tools"][0].get("external_web_access").is_none());
        assert_eq!(request["tools"][1]["name"], "org_service_list_items");
        assert!(request["tools"][1].get("cache_control").is_none());
        assert!(request["tools"][1].get("strict").is_none());
        assert_eq!(request["tools"][2]["name"], "mcp.search");
        assert_eq!(request["tools"][3]["name"], "a_b_ns");
        assert_eq!(request["tools"][3]["tools"][0]["name"], "ns_v1_run");
        assert!(request["tools"][3]["tools"][0].get("parameters").is_none());
        assert_eq!(request["tool_choice"]["name"], "org_service_list_items");
        assert_eq!(request["input"][1]["name"], "org_service_list_items");

        let mut disabled_trunc = serde_json::json!({
            "model": "muse-spark-1.3",
            "truncation": "disabled",
            "top_p": 0.0,
            "input": [{"type": "message", "role": "user", "content": "ok"}]
        });
        provider_adapter(ModelProvider::Meta)
            .patch_responses_request(&mut disabled_trunc, ResponsesRequestPolicy::default());
        assert_eq!(disabled_trunc["truncation"], "disabled");
        assert!(disabled_trunc.get("top_p").is_none());
    }

    #[test]
    fn meta_tolerates_unknown_responses_sse_events() {
        let data = r#"{"type":"response.meta_future_event","seq":1}"#;
        let error = serde_json::from_str::<xai_grok_sampling_types::rs::ResponseStreamEvent>(data)
            .expect_err("unknown top-level SSE event should fail typed parse");
        assert!(
            provider_adapter(ModelProvider::Meta)
                .ignores_unknown_response_event(&SamplingError::Serialization(error), data)
        );
    }

    #[test]
    fn meta_chat_request_clamps_effort_preserves_cache_and_strips_foreign_fields() {
        let mut assistant = ChatRequestMessage::assistant(
            "previous turn",
            "muse-spark-1.2",
            Some("thoughts".to_owned()),
        );
        assistant.reasoning = Some("openrouter thoughts".to_owned());
        assistant.reasoning_details = Some(vec![serde_json::json!({"type": "reasoning.text"})]);
        assistant.tool_calls = vec![
            ToolCallRequest::function("org.v1.lookup", "{}")
                .with_id("call_1")
                .with_extra_content(serde_json::json!({"google": {"thought_signature": "sig"}})),
        ];

        let mut request = ChatCompletionRequest::new("muse-spark-1.2", vec![assistant]);
        request.reasoning_effort = Some(ReasoningEffort::Max);
        request.prompt_cache_key = Some("meta-session-1".to_owned());
        request.prompt_cache_retention = Some("24h".to_owned());
        request.service_tier = Some("priority".to_owned());
        request.thinking = Some(ChatThinkingMode::enabled());
        request.reasoning = Some(ChatReasoningConfig::effort(ReasoningEffort::High));
        request.top_p = Some(0.0);
        request.tools = Some(vec![ToolDefinition::function(
            "org.v1.lookup",
            Some("Lookup"),
            serde_json::json!({"type": "object", "properties": {}}),
        )]);
        request.tool_choice = Some(ToolChoice::function("org.v1.lookup"));

        provider_adapter(ModelProvider::Meta).sanitize_chat_request(&mut request);

        assert_eq!(request.reasoning_effort, Some(ReasoningEffort::Xhigh));
        assert_eq!(request.prompt_cache_key.as_deref(), Some("meta-session-1"));
        assert_eq!(request.prompt_cache_retention.as_deref(), Some("24h"));
        assert!(request.service_tier.is_none());
        assert!(request.thinking.is_none());
        assert!(request.reasoning.is_none());
        assert!(request.top_p.is_none());
        assert!(request.messages[0].model_id.is_none());
        assert!(request.messages[0].reasoning.is_none());
        assert!(request.messages[0].reasoning_details.is_none());
        assert!(request.messages[0].tool_calls[0].extra_content.is_none());
        assert_eq!(
            request.messages[0].tool_calls[0].function.name,
            "org_v1_lookup"
        );
        assert_eq!(
            request.tools.as_ref().unwrap()[0].function.name,
            "org_v1_lookup"
        );
        match &request.tool_choice {
            Some(ToolChoice::Function { function, .. }) => {
                assert_eq!(function.name, "org_v1_lookup");
            }
            other => panic!("expected sanitized ToolChoice::Function, got {other:?}"),
        }

        let mut wonder =
            ChatCompletionRequest::new("muse-wonder-1.0", vec![ChatRequestMessage::user("hi")]);
        wonder.reasoning_effort = Some(ReasoningEffort::None);
        provider_adapter(ModelProvider::Meta).sanitize_chat_request(&mut wonder);
        assert_eq!(wonder.reasoning_effort, Some(ReasoningEffort::Minimal));

        wonder.reasoning_effort = Some(ReasoningEffort::Ultra);
        provider_adapter(ModelProvider::Meta).sanitize_chat_request(&mut wonder);
        assert_eq!(wonder.reasoning_effort, Some(ReasoningEffort::Max));
    }

    #[test]
    fn meta_messages_request_sanitizes_web_search_thinking_and_headers() {
        let mut web_search = ToolParam::server("web_search_20250305", "web_search");
        web_search.extra = Some(serde_json::Map::from_iter([
            ("allowed_domains".to_owned(), serde_json::json!(["meta.ai"])),
            (
                "blocked_domains".to_owned(),
                serde_json::json!(["bad.example"]),
            ),
            ("max_uses".to_owned(), serde_json::json!(3)),
            (
                "user_location".to_owned(),
                serde_json::json!({"type": "approximate", "country": "US"}),
            ),
        ]));
        let client_tool = ToolParam::client(
            "a.b.c".to_owned(),
            Some("multi-dot".to_owned()),
            serde_json::json!({"type": "object", "properties": {}}),
        );

        let mut request = MessagesRequest {
            model: "muse-spark-1.2".to_owned(),
            messages: vec![Message {
                role: MessageRole::Assistant,
                content: MessageContent::Blocks(vec![
                    ContentBlock::Thinking {
                        thinking: "unsigned".to_owned(),
                        signature: String::new(),
                    },
                    ContentBlock::ToolUse {
                        id: "tu_1".to_owned(),
                        name: "a.b.c".to_owned(),
                        input: serde_json::json!({}),
                        cache_control: None,
                    },
                ]),
            }],
            max_tokens: 1024,
            tools: Some(vec![web_search, client_tool]),
            tool_choice: Some(ToolChoiceParam::Tool {
                name: "a.b.c".to_owned(),
            }),
            temperature: Some(0.5),
            top_p: Some(0.8),
            output_config: Some(OutputConfig {
                effort: Some("max".to_owned()),
                format: None,
            }),
            ..Default::default()
        };

        provider_adapter(ModelProvider::Meta).sanitize_messages_request(&mut request);

        assert_eq!(request.temperature, Some(0.5));
        assert!(request.top_p.is_none());
        assert_eq!(
            request
                .output_config
                .as_ref()
                .and_then(|c| c.effort.as_deref()),
            Some("xhigh")
        );
        let tools = request.tools.as_ref().expect("tools");
        let ws_extra = tools[0].extra.as_ref().expect("user_location retained");
        assert!(ws_extra.get("allowed_domains").is_none());
        assert!(ws_extra.get("blocked_domains").is_none());
        assert!(ws_extra.get("max_uses").is_none());
        assert!(ws_extra.get("user_location").is_some());
        assert_eq!(tools[1].name, "a_b_c");

        let MessageContent::Blocks(blocks) = &request.messages[0].content else {
            panic!("expected blocks");
        };
        assert_eq!(blocks.len(), 1);
        match &blocks[0] {
            ContentBlock::ToolUse { name, .. } => assert_eq!(name, "a_b_c"),
            other => panic!("expected ToolUse, got {other:?}"),
        }
        match &request.tool_choice {
            Some(ToolChoiceParam::Tool { name }) => assert_eq!(name, "a_b_c"),
            other => panic!("expected sanitized ToolChoiceParam::Tool, got {other:?}"),
        }

        let mut messages_headers = HeaderMap::new();
        messages_headers.insert("x-grok-conv-id", HeaderValue::from_static("leak"));
        provider_adapter(ModelProvider::Meta).apply_default_headers(
            &mut messages_headers,
            &SamplerConfig {
                provider: ModelProvider::Meta,
                api_backend: ApiBackend::Messages,
                ..Default::default()
            },
        );
        assert!(!messages_headers.contains_key("x-grok-conv-id"));
        assert_eq!(
            messages_headers
                .get("anthropic-version")
                .and_then(|v| v.to_str().ok()),
            Some(ANTHROPIC_VERSION)
        );

        let mut responses_headers = HeaderMap::new();
        provider_adapter(ModelProvider::Meta).apply_default_headers(
            &mut responses_headers,
            &SamplerConfig {
                provider: ModelProvider::Meta,
                api_backend: ApiBackend::Responses,
                ..Default::default()
            },
        );
        assert!(!responses_headers.contains_key("anthropic-version"));
    }
}
