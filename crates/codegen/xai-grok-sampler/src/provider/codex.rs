//! OpenAI / ChatGPT Codex transport policy.

use std::collections::HashSet;
use std::fmt::Write as _;

use reqwest::RequestBuilder;
use serde_json::Value;
use xai_grok_sampling_types::{
    ApiBackend, ModelProvider, ReasoningEffort, decode_reasoning_origin_id,
};

use crate::config::{CodexApprovalPolicy, CodexPermissions};

use super::{
    CODEX_CLIENT_REQUEST_ID_HEADER, CODEX_SESSION_ID_HEADER, CODEX_THREAD_ID_HEADER,
    EXPLICIT_REQUEST_ONLY_MULTI_AGENT_MODE_TEXT, MULTI_AGENT_MODE_CLOSE_TAG,
    MULTI_AGENT_MODE_OPEN_TAG, PROACTIVE_MULTI_AGENT_MODE_TEXT, ProviderAdapter,
    ResponsesRequestPolicy, X_CODEX_TURN_METADATA_HEADER, ensure_reasoning_object,
    responses_message_text,
};

#[derive(Debug)]
pub struct CodexProvider;

impl ProviderAdapter for CodexProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Codex
    }

    /// codex-rs sends `session-id`, `thread-id`, and `x-client-request-id`
    /// (all derived from the stable thread id) on every Responses request.
    /// The backend requires one of the session identity headers before it
    /// serves the per-conversation prompt cache keyed by `prompt_cache_key`,
    /// so Open Grok maps its stable session id onto all three.
    fn apply_session_affinity_headers(
        &self,
        builder: RequestBuilder,
        session_id: Option<&str>,
    ) -> RequestBuilder {
        let Some(session_id) = session_id.filter(|value| !value.is_empty()) else {
            return builder;
        };
        builder
            .header(CODEX_SESSION_ID_HEADER, session_id)
            .header(CODEX_THREAD_ID_HEADER, session_id)
            .header(CODEX_CLIENT_REQUEST_ID_HEADER, session_id)
    }

    fn patch_responses_request(&self, request_body: &mut Value, policy: ResponsesRequestPolicy) {
        patch_codex_responses_request(request_body, policy);
    }
}

/// Whether `base_url` explicitly targets the public OpenAI Responses API
/// (`api.openai.com` / regional OpenAI API / Azure OpenAI) rather than the
/// ChatGPT Codex backend (`chatgpt.com/backend-api/codex`).
///
/// `None` defaults to the ChatGPT Codex backend contract so unit tests and
/// proxy overrides keep existing Codex dialect defaults without reading
/// credentials.
fn is_public_openai_api_base_url(base_url: Option<&str>) -> bool {
    let Some(base_url) = base_url.map(str::trim).filter(|url| !url.is_empty()) else {
        return false;
    };
    let Ok(parsed) = reqwest::Url::parse(base_url) else {
        return false;
    };
    let Some(host) = parsed.host_str() else {
        return false;
    };
    let host = host.to_ascii_lowercase();
    host == "api.openai.com"
        || host.ends_with(".api.openai.com")
        || host.ends_with(".openai.azure.com")
}

pub(crate) fn patch_codex_responses_request(
    request_body: &mut Value,
    policy: ResponsesRequestPolicy,
) {
    let is_public_openai_api = is_public_openai_api_base_url(policy.base_url.as_deref());

    patch_codex_agent_message_ids(request_body);
    sanitize_codex_reasoning_items(request_body);
    deduplicate_tool_search_output_namespaces(request_body);
    patch_codex_instruction_roles(request_body, is_public_openai_api);

    if let Some(permissions) = policy.codex_permissions.as_ref() {
        patch_codex_permissions(request_body, permissions, &policy, is_public_openai_api);
    }

    if let Some(tools) = request_body.get_mut("tools").and_then(Value::as_array_mut) {
        for tool in tools.iter_mut() {
            normalize_deferred_tool_schemas(tool);
        }
    }

    if is_public_openai_api {
        strip_chatgpt_only_fields(request_body);
    } else if policy.use_responses_lite {
        patch_codex_responses_lite(request_body);
    }

    // Codex sandboxes `web_search` unless the request opts into live access.
    // async-openai's native tool serializes the bare `{"type":"web_search"}`
    // shape, so grant live sources here — the fork's long-standing Codex
    // dialect behavior — while leaving any explicit override untouched.
    if let Some(tools) = request_body.get_mut("tools").and_then(Value::as_array_mut) {
        for tool in tools.iter_mut() {
            if tool.get("type").and_then(Value::as_str) == Some("web_search")
                && let Some(object) = tool.as_object_mut()
                && !object.contains_key("external_web_access")
            {
                object.insert("external_web_access".into(), true.into());
            }
        }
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

    if matches!(
        policy.local_effort,
        Some(ReasoningEffort::Max | ReasoningEffort::Ultra)
    ) {
        ensure_reasoning_object(request_body);
        let effort = if policy.local_effort == Some(ReasoningEffort::Ultra) {
            policy.ultra_effort.unwrap_or(ReasoningEffort::Max)
        } else {
            ReasoningEffort::Max
        };
        request_body["reasoning"]["effort"] = Value::String(effort.as_str().to_owned());
    }

    if let Some(verbosity @ ("low" | "medium" | "high")) = policy.verbosity.as_deref() {
        if request_body.get("text").is_none_or(Value::is_null) {
            request_body["text"] = serde_json::json!({});
        }
        if let Some(text) = request_body.get_mut("text").and_then(Value::as_object_mut) {
            text.entry("verbosity")
                .or_insert_with(|| Value::String(verbosity.to_owned()));
        }
    }

    if policy.multi_agent_v2 {
        let mode_text = if policy.local_effort == Some(ReasoningEffort::Ultra)
            && policy.persistent_instructions.is_none()
        {
            PROACTIVE_MULTI_AGENT_MODE_TEXT
        } else {
            EXPLICIT_REQUEST_ONLY_MULTI_AGENT_MODE_TEXT
        };
        let rendered =
            format!("{MULTI_AGENT_MODE_OPEN_TAG}{mode_text}{MULTI_AGENT_MODE_CLOSE_TAG}");
        if let Some(input) = request_body.get_mut("input").and_then(Value::as_array_mut) {
            upsert_cache_stable_developer_block(input, &rendered, is_multi_agent_mode_item);
        }
    }

    patch_codex_persistent_mode(request_body, policy.persistent_instructions.as_deref());
    patch_codex_prompt_cache_controls(request_body, &policy, is_public_openai_api);
    strip_unsupported_codex_sampling_params(request_body, &policy);
}

fn patch_codex_persistent_mode(body: &mut Value, instructions: Option<&str>) {
    let Some(instructions) = instructions.filter(|text| !text.trim().is_empty()) else {
        if let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) {
            input.retain(|item| !is_persistent_mode_item(item));
        }
        return;
    };
    // codex-rs 0.153.1 maps the local persistent effort to `disabled`.
    ensure_reasoning_object(body);
    body["reasoning"]["effort"] = "disabled".into();
    let rendered = format!("<persistent_mode>\n{instructions}\n</persistent_mode>");
    if let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) {
        upsert_cache_stable_developer_block(input, &rendered, is_persistent_mode_item);
    }
}

/// Insert or update a developer policy block without shifting its position
/// across tool loops or later turns (preserving the KV prompt-cache prefix and
/// preventing GPT-6.2 `prefix_mismatch` reasoning drops).
///
/// - When absent, anchors the block at the end of the leading developer prefix
///   (before the first conversational item).
/// - When the last existing matching block already matches `rendered`, leaves
///   `input` untouched (idempotent across retries).
/// - When a multi-turn conversation already carries an earlier differing block,
///   leaves the cached leading prefix untouched and appends the update
///   immediately before any trailing `user` message (or at the tail).
fn upsert_cache_stable_developer_block(
    input: &mut Vec<Value>,
    rendered: &str,
    matches_block: fn(&Value) -> bool,
) {
    let existing_last_text = input
        .iter()
        .rev()
        .find(|item| matches_block(item))
        .and_then(responses_message_text);
    if existing_last_text.as_deref() == Some(rendered) {
        return;
    }
    let item = serde_json::json!({
        "type": "message",
        "role": "developer",
        "content": [{ "type": "input_text", "text": rendered }],
    });
    if existing_last_text.is_some() && has_prior_turn_history(input) {
        let insert_at = input
            .last()
            .filter(|candidate| candidate.get("role").and_then(Value::as_str) == Some("user"))
            .map_or(input.len(), |_| input.len() - 1);
        input.insert(insert_at, item);
        return;
    }
    input.retain(|candidate| !matches_block(candidate));
    let insert_at = leading_developer_prefix_insert_index(input);
    input.insert(insert_at, item);
}

fn leading_developer_prefix_insert_index(input: &[Value]) -> usize {
    input
        .iter()
        .position(|item| {
            let is_additional_tools =
                item.get("type").and_then(Value::as_str) == Some("additional_tools");
            let is_developer = item.get("role").and_then(Value::as_str) == Some("developer");
            !is_additional_tools && !is_developer
        })
        .unwrap_or(input.len())
}

fn has_prior_turn_history(input: &[Value]) -> bool {
    input.iter().any(|item| {
        let role = item.get("role").and_then(Value::as_str);
        let item_type = item.get("type").and_then(Value::as_str);
        role == Some("assistant")
            || matches!(
                item_type,
                Some(
                    "reasoning"
                        | "function_call"
                        | "function_call_output"
                        | "custom_tool_call"
                        | "custom_tool_call_output"
                        | "compaction"
                        | "web_search_call"
                        | "code_interpreter_call"
                        | "tool_search_call"
                        | "tool_search_output"
                )
            )
    })
}

/// Strip foreign-origin `encrypted_content` and foreign reasoning items at the
/// Codex Responses wire boundary while preserving Codex-origin encrypted
/// reasoning items (unwrapping any internal `__og_origin__` provenance stamp).
fn sanitize_codex_reasoning_items(request_body: &mut Value) {
    let Some(input) = request_body.get_mut("input").and_then(Value::as_array_mut) else {
        return;
    };
    let mut sanitized = Vec::with_capacity(input.len());
    for mut item in std::mem::take(input) {
        if item.get("type").and_then(Value::as_str) != Some("reasoning") {
            sanitized.push(item);
            continue;
        }
        let (origin_provider, origin_backend, raw_id) = item
            .get("id")
            .and_then(Value::as_str)
            .map(|id| {
                let (provider, backend, raw) = decode_reasoning_origin_id(id);
                (provider, backend, raw.to_owned())
            })
            .unwrap_or_default();

        let foreign_provider = origin_provider.is_some_and(|p| p != ModelProvider::Codex);
        let foreign_backend = origin_backend.is_some_and(|b| b != ApiBackend::Responses);
        let legacy_xai_tco = origin_provider.is_none() && raw_id.starts_with("tco_");

        if foreign_provider || foreign_backend || legacy_xai_tco {
            if let Some(obj) = item.as_object_mut() {
                obj.remove("encrypted_content");
                obj.remove("id");
            }
            let has_summary = item
                .get("summary")
                .and_then(Value::as_array)
                .is_some_and(|arr| !arr.is_empty());
            let has_content = item
                .get("content")
                .and_then(Value::as_array)
                .is_some_and(|arr| !arr.is_empty());
            if !has_summary && !has_content {
                continue;
            }
        } else if origin_provider.is_some()
            && let Some(obj) = item.as_object_mut()
        {
            if raw_id.is_empty() {
                obj.remove("id");
            } else {
                obj.insert("id".to_owned(), Value::String(raw_id));
            }
        }
        sanitized.push(item);
    }
    *input = sanitized;
}

/// Remove duplicate namespace declarations across multiple `tool_search_output`
/// items in one conversation (prevents hard thread failure per openai/codex#44378).
fn deduplicate_tool_search_output_namespaces(request_body: &mut Value) {
    let Some(input) = request_body.get_mut("input").and_then(Value::as_array_mut) else {
        return;
    };
    let mut seen_namespaces = HashSet::new();
    for item in input.iter_mut() {
        if item.get("type").and_then(Value::as_str) != Some("tool_search_output") {
            continue;
        }
        let Some(tools) = item.get_mut("tools").and_then(Value::as_array_mut) else {
            continue;
        };
        tools.retain(|tool| {
            if tool.get("type").and_then(Value::as_str) == Some("namespace")
                && let Some(name) = tool.get("name").and_then(Value::as_str)
                && !name.is_empty()
            {
                return seen_namespaces.insert(name.to_owned());
            }
            true
        });
    }
}

/// Ensure deferred function tool parameter schemas always carry a root
/// `"type": "object"` so strict OpenAI validators accept materialized schemas
/// (openai/codex#45585).
fn normalize_deferred_tool_schemas(tool: &mut Value) {
    match tool.get("type").and_then(Value::as_str) {
        Some("namespace") => {
            if let Some(nested) = tool.get_mut("tools").and_then(Value::as_array_mut) {
                for child in nested.iter_mut() {
                    normalize_deferred_tool_schemas(child);
                }
            }
        }
        Some("function") if tool.get("defer_loading") == Some(&Value::Bool(true)) => {
            if let Some(params) = tool.get_mut("parameters").and_then(Value::as_object_mut)
                && !params.contains_key("type")
            {
                params.insert("type".to_owned(), Value::String("object".to_owned()));
            }
        }
        _ => {}
    }
}

/// Strip ChatGPT Codex backend-only JSON fields that the public OpenAI
/// Responses API (`api.openai.com`) rejects with HTTP 400.
fn strip_chatgpt_only_fields(request_body: &mut Value) {
    let Some(body) = request_body.as_object_mut() else {
        return;
    };
    body.remove("client_metadata");
    if let Some(reasoning) = body.get_mut("reasoning").and_then(Value::as_object_mut) {
        reasoning.remove("context");
    }
    if let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) {
        for item in input.iter_mut() {
            if let Some(obj) = item.as_object_mut() {
                obj.remove("internal_chat_message_metadata_passthrough");
            }
        }
    }
}

/// Whether the wire model belongs to the GPT-5.6+ / GPT-6+ generation that
/// replaces legacy `prompt_cache_retention` with `prompt_cache_options`
/// (openai/codex#39392, #39442).
fn model_uses_prompt_cache_options(model: Option<&str>) -> bool {
    let Some(model) = model.map(str::trim).filter(|m| !m.is_empty()) else {
        return false;
    };
    let lower = model.to_ascii_lowercase();
    let slug = lower.rsplit(['/', ':']).next().unwrap_or(lower.as_str());
    if slug == "vega-alpha" || slug.starts_with("vega-") {
        return true;
    }
    let Some(rest) = slug.strip_prefix("gpt-") else {
        return false;
    };
    let Some(major) = rest
        .split(|ch: char| !ch.is_ascii_digit())
        .next()
        .and_then(|digits| digits.parse::<u32>().ok())
    else {
        return false;
    };
    if major >= 6 {
        return true;
    }
    if major == 5 {
        let minor = rest
            .strip_prefix("5.")
            .and_then(|after_dot| {
                after_dot
                    .split(|ch: char| !ch.is_ascii_digit())
                    .next()
                    .and_then(|digits| digits.parse::<u32>().ok())
            })
            .unwrap_or(0);
        return minor >= 6;
    }
    false
}

fn normalize_legacy_cache_retention(ttl: Option<&str>) -> Option<&'static str> {
    match ttl?.trim().to_ascii_lowercase().as_str() {
        "24h" => Some("24h"),
        "in_memory" | "in-memory" | "inmemory" => Some("in_memory"),
        _ => None,
    }
}

fn normalize_cache_options_ttl(ttl: Option<&str>) -> Option<&'static str> {
    match ttl?.trim().to_ascii_lowercase().as_str() {
        "30m" => Some("30m"),
        "12h" | "24h" => Some("12h"),
        _ => None,
    }
}

/// Gate `prompt_cache_retention` vs GPT-5.6+ `prompt_cache_options` by endpoint
/// and model generation so the two controls never conflict or trigger 400s.
fn patch_codex_prompt_cache_controls(
    request_body: &mut Value,
    policy: &ResponsesRequestPolicy,
    is_public_openai_api: bool,
) {
    let Some(body) = request_body.as_object_mut() else {
        return;
    };
    let model = body.get("model").and_then(Value::as_str).map(str::to_owned);
    let uses_cache_options = model_uses_prompt_cache_options(model.as_deref());
    let has_explicit_cache_options = body
        .get("prompt_cache_options")
        .is_some_and(|value| !value.is_null());

    if !is_public_openai_api {
        // ChatGPT Codex backend rejects `prompt_cache_options` (openai/codex#44716).
        body.remove("prompt_cache_options");
        if uses_cache_options {
            // GPT-5.6+ rejects legacy `prompt_cache_retention` (openai/codex#39392).
            body.remove("prompt_cache_retention");
        } else if body
            .get("prompt_cache_retention")
            .is_none_or(Value::is_null)
            && let Some(retention) = normalize_legacy_cache_retention(
                policy.wire_capabilities.prompt_cache_ttl.as_deref(),
            )
        {
            body.insert(
                "prompt_cache_retention".to_owned(),
                Value::String(retention.to_owned()),
            );
        }
        return;
    }

    if uses_cache_options {
        body.remove("prompt_cache_retention");
        if !has_explicit_cache_options
            && let Some(ttl) =
                normalize_cache_options_ttl(policy.wire_capabilities.prompt_cache_ttl.as_deref())
        {
            body.insert(
                "prompt_cache_options".to_owned(),
                serde_json::json!({
                    "mode": "implicit",
                    "ttl": ttl,
                }),
            );
        }
    } else {
        body.remove("prompt_cache_options");
        if body
            .get("prompt_cache_retention")
            .is_none_or(Value::is_null)
            && let Some(retention) = normalize_legacy_cache_retention(
                policy.wire_capabilities.prompt_cache_ttl.as_deref(),
            )
        {
            body.insert(
                "prompt_cache_retention".to_owned(),
                Value::String(retention.to_owned()),
            );
        }
    }
}

/// Remove `temperature`, `top_p`, `top_logprobs`, and logprobs includes when
/// reasoning is active (`effort != "none"`) or the model metadata explicitly
/// marks temperature unsupported.
fn strip_unsupported_codex_sampling_params(
    request_body: &mut Value,
    policy: &ResponsesRequestPolicy,
) {
    let explicitly_unsupported = policy.wire_capabilities.supports_temperature == Some(false);
    let reasoning_active = request_body
        .pointer("/reasoning/effort")
        .and_then(Value::as_str)
        .is_some_and(|effort| !effort.eq_ignore_ascii_case("none"))
        || policy
            .local_effort
            .is_some_and(|effort| effort != ReasoningEffort::None);

    if !explicitly_unsupported && !reasoning_active {
        return;
    }

    if let Some(body) = request_body.as_object_mut() {
        body.remove("temperature");
        body.remove("top_p");
        body.remove("top_logprobs");
        if let Some(include) = body.get_mut("include").and_then(Value::as_array_mut) {
            include.retain(|entry| entry.as_str() != Some("message.output_text.logprobs"));
        }
    }
}

/// Serialize a JSON value into pure ASCII by escaping non-ASCII code points as
/// `\uXXXX` (with UTF-16 surrogate pairs above U+FFFF) so HTTP header builders
/// (`x-codex-turn-metadata`) never reject non-ASCII workspace paths or profiles
/// (openai/codex#13232, #15463).
fn to_ascii_json_string(value: &Value) -> String {
    let raw = value.to_string();
    if raw.is_ascii() {
        return raw;
    }
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii() {
            out.push(ch);
        } else {
            let mut buf = [0u16; 2];
            for unit in ch.encode_utf16(&mut buf) {
                let _ = write!(out, "\\u{unit:04x}");
            }
        }
    }
    out
}

fn patch_codex_agent_message_ids(request_body: &mut Value) {
    let Some(input) = request_body.get_mut("input").and_then(Value::as_array_mut) else {
        return;
    };
    for item in input {
        // Older native mailboxes persisted local UUIDs as Responses item IDs.
        // Repair only that shape so resume works without changing opaque history.
        if item.get("type").and_then(Value::as_str) == Some("agent_message")
            && let Some(id) = item.get("id").and_then(Value::as_str)
            && let Ok(id) = uuid::Uuid::parse_str(id)
        {
            item["id"] = Value::String(format!("amsg_{id}"));
        }
    }
}

fn patch_codex_responses_lite(request_body: &mut Value) {
    let Some(body) = request_body.as_object_mut() else {
        return;
    };
    let already_prepared = !body.contains_key("tools")
        && !body.contains_key("instructions")
        && body
            .get("input")
            .and_then(Value::as_array)
            .and_then(|input| input.first())
            .and_then(|item| item.get("type"))
            .and_then(Value::as_str)
            == Some("additional_tools");
    let tools = body
        .remove("tools")
        .and_then(|tools| tools.as_array().cloned())
        .unwrap_or_default();
    let instructions = body.remove("instructions");
    body.insert("parallel_tool_calls".into(), Value::Bool(false));
    let input = body
        .entry("input")
        .or_insert_with(|| Value::Array(Vec::new()));
    if let Value::String(text) = input {
        *input = serde_json::json!([{
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": std::mem::take(text)}],
        }]);
    }
    let Some(input) = input.as_array_mut() else {
        return;
    };
    for item in input.iter_mut() {
        let item_type = item.get("type").and_then(Value::as_str);
        let content_key = match item_type {
            Some("function_call" | "custom_tool_call") => {
                if let Some(item) = item.as_object_mut() {
                    item.entry("namespace")
                        .or_insert_with(|| Value::String("functions".into()));
                }
                continue;
            }
            Some("function_call_output" | "custom_tool_call_output") => "output",
            Some("message") | None => "content",
            _ => continue,
        };
        if let Some(content) = item.get_mut(content_key).and_then(Value::as_array_mut) {
            for part in content {
                if part.get("type").and_then(Value::as_str) == Some("input_image")
                    && let Some(part) = part.as_object_mut()
                {
                    part.remove("detail");
                }
            }
        }
    }
    let mut prefix = vec![serde_json::json!({
        "type": "additional_tools",
        "role": "developer",
        "tools": responses_lite_tools(tools),
    })];
    if let Some(instructions) = instructions.and_then(|value| value.as_str().map(str::to_owned))
        && !instructions.is_empty()
    {
        prefix.push(serde_json::json!({
            "type": "message",
            "role": "developer",
            "content": [{"type": "input_text", "text": instructions}],
            "internal_chat_message_metadata_passthrough": {
                "content_item_kinds": ["model.base_instructions"],
            },
        }));
    }
    if !already_prepared {
        input.splice(0..0, prefix);
    }
    ensure_reasoning_object(request_body);
    request_body["reasoning"]["context"] = Value::String("all_turns".into());
}

fn responses_lite_tools(tools: Vec<Value>) -> Vec<Value> {
    let mut functions = Vec::new();
    let mut namespaces = Vec::new();
    let mut functions_index = None;
    let mut description = Value::String(String::new());
    for mut tool in tools {
        match tool.get("type").and_then(Value::as_str) {
            Some("function" | "custom") => functions.push(tool),
            Some("namespace") if tool.get("name").and_then(Value::as_str) == Some("functions") => {
                if let Some(value) = tool.get("description")
                    && value.as_str().is_some_and(|text| !text.trim().is_empty())
                {
                    description = value.clone();
                }
                if let Some(tools) = tool.get_mut("tools").and_then(Value::as_array_mut) {
                    functions.append(tools);
                }
            }
            Some("namespace") => {
                namespaces.push(tool);
                continue;
            }
            _ => continue,
        }
        functions_index.get_or_insert(namespaces.len());
    }
    if let Some(index) = functions_index
        && !functions.is_empty()
    {
        namespaces.insert(
            index,
            serde_json::json!({
                "type": "namespace",
                "name": "functions",
                "description": description,
                "tools": functions,
            }),
        );
    }
    namespaces
}

fn patch_codex_permissions(
    request_body: &mut Value,
    permissions: &CodexPermissions,
    policy: &ResponsesRequestPolicy,
    is_public_openai_api: bool,
) {
    if !is_public_openai_api {
        let mut metadata = serde_json::json!({
            "sandbox": permissions.sandbox,
            "sandbox_mode": permissions.sandbox_mode,
            "auto_review_enabled": permissions.auto_review_enabled,
        });
        if let Some(session_id) = policy.session_id.as_ref() {
            metadata["session_id"] = Value::String(session_id.clone());
            metadata["thread_id"] = Value::String(session_id.clone());
        }
        if let Some(turn_id) = policy.turn_id.as_ref() {
            metadata["turn_id"] = Value::String(turn_id.clone());
        }
        if let Some(profile) = permissions.sandbox_profile.as_ref() {
            metadata["open_grok_sandbox_profile"] = Value::String(profile.clone());
        }
        let client_metadata = request_body
            .as_object_mut()
            .expect("Responses request must be an object")
            .entry("client_metadata")
            .or_insert_with(|| serde_json::json!({}));
        if let Some(client_metadata) = client_metadata.as_object_mut() {
            client_metadata.insert(
                X_CODEX_TURN_METADATA_HEADER.to_owned(),
                Value::String(to_ascii_json_string(&metadata)),
            );
        }
    }

    let network = if permissions.network_access {
        "enabled"
    } else {
        "restricted"
    };
    let sandbox = match permissions.sandbox_mode.as_str() {
        "read-only" => {
            "The filesystem sandbox permits reading files; workspace files cannot be modified."
        }
        "workspace-write" => {
            "The filesystem sandbox permits reading files and writing only within its allowed roots."
        }
        _ => {
            "No filesystem sandbox is active; commands have unrestricted filesystem access subject to local permission rules."
        }
    };
    let approval = match permissions.approval_policy {
        CodexApprovalPolicy::Never => {
            "Approval policy is `never`: Open Grok automatically permits tool executions unless a hard deny rule or plan-mode restriction applies. Do not claim that approval is required."
        }
        CodexApprovalPolicy::OnRequest if permissions.auto_review_enabled => {
            "Approval policy is `on-request` and `approvals_reviewer` is `auto_review`: Open Grok's permission classifier reviews tool actions automatically; hard deny rules and the actual sandbox remain enforced."
        }
        CodexApprovalPolicy::OnRequest => {
            "Approval policy is `on-request`: Open Grok requests user approval when its local permission policy requires it. Permission prompts are managed by the tool runtime."
        }
    };
    let roots = if permissions.writable_roots.is_empty() {
        String::new()
    } else {
        format!(
            "\nThe writable roots are {}.",
            permissions
                .writable_roots
                .iter()
                .map(|root| format!("`{root}`"))
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let rendered = format!(
        "<permissions instructions>\nFilesystem sandboxing: `sandbox_mode` is `{}`. {sandbox} Network access is {network}.\n{approval}{roots}\n</permissions instructions>",
        permissions.sandbox_mode,
    );
    let Some(input) = request_body.get_mut("input").and_then(Value::as_array_mut) else {
        return;
    };
    upsert_cache_stable_developer_block(input, &rendered, is_permissions_item);
}

fn patch_codex_instruction_roles(request_body: &mut Value, is_public_openai_api: bool) {
    let has_explicit_instructions = request_body
        .get("instructions")
        .and_then(Value::as_str)
        .is_some_and(|text| !text.trim().is_empty());

    // On public OpenAI Responses API (`api.openai.com`), GPT-6.2+ appends
    // top-level `instructions` *after* `input` (uncached). Keeping reusable
    // system prompts as leading `role: "developer"` messages in `input[0]`
    // preserves KV prefix caching while leaving explicit compaction
    // `instructions` untouched.
    if is_public_openai_api && !has_explicit_instructions {
        if let Some(body) = request_body.as_object_mut() {
            body.remove("instructions");
        }
        if let Some(input) = request_body.get_mut("input").and_then(Value::as_array_mut) {
            for item in input.iter_mut() {
                if item.get("role").and_then(Value::as_str) == Some("system") {
                    item["role"] = Value::String("developer".to_owned());
                }
            }
        }
        return;
    }

    let Some(input) = request_body.get_mut("input").and_then(Value::as_array_mut) else {
        return;
    };

    let mut leading_instructions = Vec::new();
    let mut in_leading_prefix = true;
    let mut projected = Vec::with_capacity(input.len());
    for mut item in std::mem::take(input) {
        let is_system = item.get("role").and_then(Value::as_str) == Some("system");
        if !is_system {
            in_leading_prefix = false;
            projected.push(item);
            continue;
        }

        if in_leading_prefix
            && let Some(text) = responses_message_text(&item).filter(|text| !text.trim().is_empty())
        {
            leading_instructions.push(text);
            continue;
        }
        item["role"] = Value::String("developer".to_owned());
        projected.push(item);
    }
    *input = projected;

    if leading_instructions.is_empty() {
        return;
    }
    let leading = leading_instructions.join("\n\n");
    let instructions = request_body
        .get("instructions")
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
        .map_or(leading, str::to_owned);
    request_body["instructions"] = Value::String(instructions);
}

fn is_permissions_item(item: &Value) -> bool {
    item.get("role").and_then(Value::as_str) == Some("developer")
        && responses_message_text(item)
            .is_some_and(|text| text.contains("<permissions instructions>"))
}

fn is_persistent_mode_item(item: &Value) -> bool {
    if item.get("role").and_then(Value::as_str) != Some("developer") {
        return false;
    }
    let owned = |text: &str| {
        text.starts_with("<persistent_mode>\n") && text.ends_with("\n</persistent_mode>")
    };
    match item.get("content") {
        Some(Value::String(text)) => owned(text),
        Some(Value::Array(parts)) if parts.len() == 1 => parts[0]
            .get("text")
            .and_then(Value::as_str)
            .is_some_and(owned),
        _ => false,
    }
}

fn is_multi_agent_mode_item(item: &Value) -> bool {
    if item.get("role").and_then(Value::as_str) != Some("developer") {
        return false;
    }
    match item.get("content") {
        Some(Value::String(text)) => text.contains(MULTI_AGENT_MODE_OPEN_TAG),
        Some(Value::Array(content)) => content.iter().any(|part| {
            part.get("text")
                .and_then(Value::as_str)
                .is_some_and(|text| text.contains(MULTI_AGENT_MODE_OPEN_TAG))
        }),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::{RESPONSES_LITE_HEADER, provider_adapter};
    use reqwest::header::{HeaderMap, HeaderValue};
    use xai_grok_sampling_types::ReasoningSummary;

    fn base_request() -> Value {
        serde_json::json!({
            "input": [
                {"type": "message", "role": "system", "content": [{"type": "input_text", "text": "base prompt"}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello"}]}
            ],
            "reasoning": {"effort": "xhigh", "summary": "concise"}
        })
    }

    fn sandboxed_permissions(auto_review_enabled: bool) -> CodexPermissions {
        CodexPermissions {
            sandbox: "seatbelt".to_owned(),
            sandbox_mode: "workspace-write".to_owned(),
            sandbox_profile: Some("workspace".to_owned()),
            network_access: true,
            writable_roots: vec!["/tmp/project".to_owned()],
            approval_policy: CodexApprovalPolicy::OnRequest,
            auto_review_enabled,
        }
    }

    #[test]
    fn ultra_uses_catalog_effort_but_max_does_not() {
        for (local, expected) in [
            (ReasoningEffort::Ultra, "xhigh"),
            (ReasoningEffort::Max, "max"),
        ] {
            let mut body = serde_json::json!({"input":[{"role":"user","content":"work"}],"text":{"format":{"type":"text"}}});
            patch_codex_responses_request(
                &mut body,
                ResponsesRequestPolicy {
                    local_effort: Some(local),
                    ultra_effort: Some(ReasoningEffort::Xhigh),
                    multi_agent_v2: true,
                    verbosity: Some("low".into()),
                    ..Default::default()
                },
            );
            assert_eq!(body["reasoning"]["effort"], expected);
            assert_eq!(body["text"]["verbosity"], "low");
            assert_eq!(body["text"]["format"]["type"], "text");
            assert_eq!(
                body["input"][0]["content"][0]["text"]
                    .as_str()
                    .unwrap()
                    .contains(PROACTIVE_MULTI_AGENT_MODE_TEXT),
                local == ReasoningEffort::Ultra
            );
        }
    }

    #[test]
    fn persistent_mode_is_request_local_and_provider_scoped() {
        let original = serde_json::json!({"input":[{"role":"user","content":"work"}],"reasoning":{"effort":"medium"}});
        let mut codex = original.clone();
        provider_adapter(ModelProvider::Codex).patch_responses_request(
            &mut codex,
            ResponsesRequestPolicy {
                persistent_instructions: Some("Continue the authorized task.".into()),
                ..Default::default()
            },
        );
        assert_eq!(codex["reasoning"]["effort"], "disabled");
        assert_eq!(codex["input"].as_array().unwrap().len(), 2);
        provider_adapter(ModelProvider::Codex).patch_responses_request(
            &mut codex,
            ResponsesRequestPolicy {
                persistent_instructions: Some("Updated instructions.".into()),
                ..Default::default()
            },
        );
        assert_eq!(codex["input"].as_array().unwrap().len(), 2);
        assert!(!codex.to_string().contains("Continue the authorized task."));
        for provider in [ModelProvider::Xai, ModelProvider::Custom] {
            let mut body = original.clone();
            provider_adapter(provider).patch_responses_request(
                &mut body,
                ResponsesRequestPolicy {
                    persistent_instructions: Some("must not leak".into()),
                    ..Default::default()
                },
            );
            assert!(!body.to_string().contains("must not leak"));
        }
        let mut disabled = original.clone();
        provider_adapter(ModelProvider::Codex)
            .patch_responses_request(&mut disabled, Default::default());
        assert!(!disabled.to_string().contains("persistent_mode"));
    }

    #[test]
    fn responses_lite_moves_tools_and_instructions_into_the_input_prefix() {
        let mut request = base_request();
        request["tools"] = serde_json::json!([
            {"type": "function", "name": "lookup", "parameters": {"type": "object"}},
            {"type": "custom", "name": "exec", "format": {"type": "text"}},
            {"type": "web_search"},
            {"type": "image_generation"},
        ]);
        request["parallel_tool_calls"] = Value::Bool(true);
        let policy = ResponsesRequestPolicy {
            use_responses_lite: true,
            reasoning_summary: Some(ReasoningSummary::Detailed),
            ..Default::default()
        };
        provider_adapter(ModelProvider::Codex)
            .patch_responses_request(&mut request, policy.clone());
        assert!(request.get("instructions").is_none());
        assert!(request.get("tools").is_none());
        assert_eq!(request["parallel_tool_calls"], false);
        assert_eq!(request["reasoning"]["context"], "all_turns");
        assert_eq!(request["reasoning"]["summary"], "detailed");
        assert_eq!(request["input"][0]["type"], "additional_tools");
        assert_eq!(request["input"][0]["role"], "developer");
        let tools = &request["input"][0]["tools"];
        assert_eq!(tools.as_array().unwrap().len(), 1);
        assert_eq!(tools[0]["type"], "namespace");
        assert_eq!(tools[0]["name"], "functions");
        assert_eq!(tools[0]["tools"].as_array().unwrap().len(), 2);
        assert_eq!(request["input"][1]["role"], "developer");
        assert_eq!(request["input"][1]["content"][0]["text"], "base prompt");
        assert_eq!(
            request["input"][1]["internal_chat_message_metadata_passthrough"]["content_item_kinds"],
            serde_json::json!(["model.base_instructions"])
        );
        assert_eq!(request["input"][2]["role"], "user");
        let prepared = request.clone();
        provider_adapter(ModelProvider::Codex).patch_responses_request(&mut request, policy);
        assert_eq!(request, prepared);
    }

    #[test]
    fn responses_lite_preserves_namespaces_and_removes_only_image_detail_fields() {
        let mut request = serde_json::json!({
            "tools": [
                {"type": "namespace", "name": "remote", "tools": []},
                {"type": "function", "name": "lookup"},
                {"type": "namespace", "name": "functions", "description": "Local tools", "tools": [{"type": "custom", "name": "exec"}]},
            ],
            "input": [
                {"type": "message", "role": "user", "content": [
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "original"},
                    {"type": "input_text", "text": "Describe this", "detail": "preserve"},
                ]},
                {"type": "function_call_output", "call_id": "lookup-call", "output": [{"type": "input_image", "image_url": "image", "detail": "high"}]},
                {"type": "custom_tool_call_output", "call_id": "exec-call", "output": [{"type": "input_image", "image_url": "image", "detail": "low"}]},
                {"type": "reasoning", "encrypted_content": "opaque"},
                {"type": "function_call", "name": "lookup", "call_id": "lookup-call", "arguments": "{}"},
                {"type": "custom_tool_call", "name": "exec", "call_id": "exec-call", "input": "text(1)"},
            ],
        });
        provider_adapter(ModelProvider::Codex).patch_responses_request(
            &mut request,
            ResponsesRequestPolicy {
                use_responses_lite: true,
                ..Default::default()
            },
        );
        assert_eq!(request["input"][0]["tools"][0]["name"], "remote");
        assert_eq!(
            request["input"][0]["tools"][1]["description"],
            "Local tools"
        );
        assert_eq!(
            request["input"][0]["tools"][1]["tools"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert!(request["input"][1]["content"][0].get("detail").is_none());
        assert_eq!(request["input"][1]["content"][1]["detail"], "preserve");
        assert!(request["input"][2]["output"][0].get("detail").is_none());
        assert!(request["input"][3]["output"][0].get("detail").is_none());
        assert_eq!(request["input"][4]["encrypted_content"], "opaque");
        assert_eq!(request["input"][5]["namespace"], "functions");
        assert_eq!(request["input"][6]["namespace"], "functions");
    }

    #[test]
    fn responses_lite_body_and_headers_require_codex_model_opt_in() {
        for (provider, enabled) in [
            (ModelProvider::Codex, false),
            (ModelProvider::Codex, true),
            (ModelProvider::Xai, true),
            (ModelProvider::DeepSeek, true),
            (ModelProvider::Meta, true),
        ] {
            let opted_in = provider == ModelProvider::Codex && enabled;
            let mut request = base_request();
            request["tools"] = serde_json::json!([{"type": "function", "name": "lookup"}]);
            provider_adapter(provider).patch_responses_request(
                &mut request,
                ResponsesRequestPolicy {
                    use_responses_lite: enabled,
                    ..Default::default()
                },
            );
            assert_eq!(request["input"][0]["type"] == "additional_tools", opted_in);
            assert_eq!(request.get("tools").is_none(), opted_in);
            assert_eq!(request["reasoning"]["context"] == "all_turns", opted_in);
            let mut headers = HeaderMap::new();
            headers.insert(RESPONSES_LITE_HEADER, HeaderValue::from_static("forged"));
            provider_adapter(provider).apply_responses_lite_header(&mut headers, enabled);
            assert_eq!(headers.contains_key(RESPONSES_LITE_HEADER), opted_in);
            if opted_in {
                assert_eq!(headers[RESPONSES_LITE_HEADER], "true");
            }
        }
    }

    #[test]
    fn codex_repairs_legacy_agent_message_ids_without_changing_opaque_history() {
        let legacy_id = "00000000-0000-7000-8000-000000000001";
        let legacy_message = serde_json::json!({
            "type": "agent_message", "id": legacy_id,
            "author": "/root", "recipient": "/root/worker",
            "content": [{"type": "encrypted_content", "encrypted_content": "opaque-test-content"}],
            "internal_chat_message_metadata_passthrough": {"test_marker": "retained"},
        });
        let mut repaired_message = legacy_message.clone();
        repaired_message["id"] = format!("amsg_{legacy_id}").into();
        let mut public_message = legacy_message.clone();
        public_message["content"] =
            serde_json::json!([{"type": "input_text", "text": "  task text\n"}]);
        let mut repaired_public_message = public_message.clone();
        repaired_public_message["id"] = repaired_message["id"].clone();
        let mut idless_message = legacy_message.clone();
        idless_message.as_object_mut().unwrap().remove("id");
        let mut opaque_id_message = legacy_message.clone();
        opaque_id_message["id"] = "amsg_provider-owned-id".into();
        let mut unknown_id_message = legacy_message.clone();
        unknown_id_message["id"] = "unknown-provider-id".into();
        let other_item = serde_json::json!({
            "type": "compaction", "id": legacy_id, "encrypted_content": "opaque-test-summary",
        });
        let input = serde_json::json!([
            legacy_message,
            public_message,
            repaired_message,
            idless_message,
            opaque_id_message,
            unknown_id_message,
            other_item,
        ]);

        for provider in [ModelProvider::Codex, ModelProvider::Xai] {
            for use_responses_lite in [false, true] {
                let mut request = serde_json::json!({"input": input});
                let policy = ResponsesRequestPolicy {
                    use_responses_lite,
                    ..Default::default()
                };
                provider_adapter(provider).patch_responses_request(&mut request, policy.clone());
                let offset = usize::from(provider == ModelProvider::Codex && use_responses_lite);
                let mut expected = input.as_array().unwrap().clone();
                if provider == ModelProvider::Codex {
                    expected[0] = repaired_message.clone();
                    expected[1] = repaired_public_message.clone();
                }
                assert_eq!(&request["input"].as_array().unwrap()[offset..], expected);
                let prepared = request.clone();
                provider_adapter(provider).patch_responses_request(&mut request, policy);
                assert_eq!(
                    request, prepared,
                    "retry preparation must preserve stable IDs"
                );
            }
        }
    }

    #[test]
    fn native_agent_and_freeform_patch_wire_survive_responses_lite() {
        let agent_message = serde_json::json!({
            "type":"agent_message","id":"amsg_test","author":"/root","recipient":"/root/worker",
            "content":[{"type":"encrypted_content","encrypted_content":"opaque-test-content"}],
        });
        let function_call = serde_json::json!({
            "type":"function_call","name":"send_message","namespace":"collaboration","call_id":"message-call",
            "arguments":"{\"message\":\"opaque-test-content\"}","encrypted_function_args":["message"],
        });
        let mut request = serde_json::json!({
            "tools":[
                {"type":"namespace","name":"collaboration","tools":[{"type":"function","name":"send_message"}]},
                {"type":"custom","name":"apply_patch","format":{"type":"grammar","syntax":"lark","definition":"start: /patch/"}},
            ],
            "input":[agent_message.clone(), function_call.clone(),
                {"type":"custom_tool_call","name":"apply_patch","call_id":"patch-call","input":"raw patch"},
                {"type":"custom_tool_call_output","call_id":"patch-call","output":"success"}],
        });
        provider_adapter(ModelProvider::Codex).patch_responses_request(
            &mut request,
            ResponsesRequestPolicy {
                use_responses_lite: true,
                ..Default::default()
            },
        );
        assert_eq!(request["input"][1], agent_message);
        assert_eq!(request["input"][2], function_call);
        assert_eq!(request["input"][3]["namespace"], "functions");
        assert_eq!(request["input"][4]["type"], "custom_tool_call_output");
        assert_eq!(
            request["input"][0]["tools"][1]["tools"][0]["name"],
            "apply_patch"
        );
        assert_eq!(
            request["input"][0]["tools"][1]["tools"][0]["format"]["syntax"],
            "lark"
        );
    }

    #[test]
    fn responses_lite_normalizes_string_input_without_losing_instructions() {
        let mut request =
            serde_json::json!({"input": "Hello", "instructions": "Base instructions"});
        provider_adapter(ModelProvider::Codex).patch_responses_request(
            &mut request,
            ResponsesRequestPolicy {
                use_responses_lite: true,
                ..Default::default()
            },
        );
        assert_eq!(request["input"][0]["type"], "additional_tools");
        assert_eq!(
            request["input"][1]["content"][0]["text"],
            "Base instructions"
        );
        assert_eq!(request["input"][2]["content"][0]["text"], "Hello");
    }

    #[test]
    fn codex_permissions_report_applied_sandbox_and_auto_review() {
        let mut request = base_request();
        let policy = ResponsesRequestPolicy {
            codex_permissions: Some(sandboxed_permissions(true)),
            session_id: Some("session-123".to_owned()),
            turn_id: Some("7".to_owned()),
            ..Default::default()
        };
        provider_adapter(ModelProvider::Codex)
            .patch_responses_request(&mut request, policy.clone());
        provider_adapter(ModelProvider::Codex).patch_responses_request(&mut request, policy);

        let metadata: Value = serde_json::from_str(
            request["client_metadata"][X_CODEX_TURN_METADATA_HEADER]
                .as_str()
                .expect("Codex metadata must be JSON-encoded"),
        )
        .unwrap();
        assert_eq!(metadata["sandbox"], "seatbelt");
        assert_eq!(metadata["sandbox_mode"], "workspace-write");
        assert_eq!(metadata["auto_review_enabled"], true);
        assert_eq!(metadata["session_id"], "session-123");
        assert_eq!(metadata["turn_id"], "7");
        let permission_items = request["input"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|item| {
                item["role"] == "developer"
                    && responses_message_text(item)
                        .is_some_and(|text| text.contains("<permissions instructions>"))
            })
            .collect::<Vec<_>>();
        assert_eq!(permission_items.len(), 1);
        let text = responses_message_text(permission_items[0]).unwrap();
        assert!(text.contains("`workspace-write`"));
        assert!(text.contains("`auto_review`"));
        assert!(text.contains("`/tmp/project`"));
    }

    #[test]
    fn codex_permissions_never_claim_an_unsandboxed_yolo_session_is_confined() {
        let mut request = base_request();
        provider_adapter(ModelProvider::Codex).patch_responses_request(
            &mut request,
            ResponsesRequestPolicy {
                codex_permissions: Some(CodexPermissions {
                    sandbox: "none".to_owned(),
                    sandbox_mode: "danger-full-access".to_owned(),
                    sandbox_profile: None,
                    network_access: true,
                    writable_roots: vec![],
                    approval_policy: CodexApprovalPolicy::Never,
                    auto_review_enabled: false,
                }),
                ..Default::default()
            },
        );
        let metadata: Value = serde_json::from_str(
            request["client_metadata"][X_CODEX_TURN_METADATA_HEADER]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(metadata["sandbox"], "none");
        assert_eq!(metadata["sandbox_mode"], "danger-full-access");
        let text = responses_message_text(&request["input"][0]).unwrap();
        assert!(text.contains("No filesystem sandbox is active"));
        assert!(text.contains("Approval policy is `never`"));
    }

    #[test]
    fn codex_permissions_report_read_only_network_restricted_manual_approval() {
        let mut request = base_request();
        provider_adapter(ModelProvider::Codex).patch_responses_request(
            &mut request,
            ResponsesRequestPolicy {
                codex_permissions: Some(CodexPermissions {
                    sandbox: "seatbelt".to_owned(),
                    sandbox_mode: "read-only".to_owned(),
                    sandbox_profile: Some("read-only".to_owned()),
                    network_access: false,
                    writable_roots: vec![],
                    approval_policy: CodexApprovalPolicy::OnRequest,
                    auto_review_enabled: false,
                }),
                ..Default::default()
            },
        );
        let metadata: Value = serde_json::from_str(
            request["client_metadata"][X_CODEX_TURN_METADATA_HEADER]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(metadata["sandbox_mode"], "read-only");
        assert_eq!(metadata["auto_review_enabled"], false);
        let text = responses_message_text(&request["input"][0]).unwrap();
        assert!(text.contains("workspace files cannot be modified"));
        assert!(text.contains("Network access is restricted"));
        assert!(text.contains("Approval policy is `on-request`"));
        assert!(!text.contains("`auto_review`"));
    }

    #[test]
    fn execution_permissions_never_cross_to_non_codex_providers() {
        let mut request = base_request();
        let original = request.clone();
        provider_adapter(ModelProvider::Xai).patch_responses_request(
            &mut request,
            ResponsesRequestPolicy {
                codex_permissions: Some(sandboxed_permissions(true)),
                ..Default::default()
            },
        );
        assert_eq!(request, original);
    }

    #[test]
    fn codex_v2_and_persistent_prefix_are_byte_stable_across_tool_loops() {
        for use_responses_lite in [false, true] {
            let policy = ResponsesRequestPolicy {
                multi_agent_v2: true,
                use_responses_lite,
                local_effort: Some(ReasoningEffort::Ultra),
                ultra_effort: Some(ReasoningEffort::Xhigh),
                persistent_instructions: Some("Keep working until done.".to_owned()),
                codex_permissions: Some(sandboxed_permissions(true)),
                session_id: Some("sess-prefix".to_owned()),
                ..Default::default()
            };
            let tools = serde_json::json!([
                {"type": "function", "name": "read_file", "parameters": {"type": "object"}}
            ]);
            let sys = serde_json::json!({"type": "message", "role": "system", "content": [{"type": "input_text", "text": "base prompt"}]});
            let user_1 = serde_json::json!({"type": "message", "role": "user", "content": [{"type": "input_text", "text": "audit repo"}]});
            let reasoning = serde_json::json!({"type": "reasoning", "id": "rs_1", "encrypted_content": "enc_1", "summary": []});
            let call_1 = serde_json::json!({"type": "function_call", "call_id": "c1", "name": "read_file", "arguments": "{}"});
            let out_1 = serde_json::json!({"type": "function_call_output", "call_id": "c1", "output": "ok"});
            let assistant_1 = serde_json::json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]});
            let user_2 = serde_json::json!({"type": "message", "role": "user", "content": [{"type": "input_text", "text": "next"}]});

            let mut loop_1 =
                serde_json::json!({"tools": tools.clone(), "input": [sys.clone(), user_1.clone()]});
            let mut loop_2 = serde_json::json!({"tools": tools.clone(), "input": [sys.clone(), user_1.clone(), reasoning.clone(), call_1.clone(), out_1.clone()]});
            let mut turn_2 = serde_json::json!({"tools": tools, "input": [sys, user_1, reasoning, call_1, out_1, assistant_1, user_2]});

            let adapter = provider_adapter(ModelProvider::Codex);
            adapter.patch_responses_request(&mut loop_1, policy.clone());
            adapter.patch_responses_request(&mut loop_2, policy.clone());
            adapter.patch_responses_request(&mut turn_2, policy.clone());

            let i1 = loop_1["input"].as_array().unwrap();
            let i2 = loop_2["input"].as_array().unwrap();
            let i3 = turn_2["input"].as_array().unwrap();

            // Leading prefix (including developer policy blocks and first user
            // message) must stay byte-identical across tool loops and turns.
            assert_eq!(
                &i2[..i1.len()],
                i1.as_slice(),
                "tool loop must not move developer policy blocks (lite={use_responses_lite})"
            );
            assert_eq!(
                &i3[..i2.len()],
                i2.as_slice(),
                "turn 2 must keep the entire turn 1 prefix byte-identical (lite={use_responses_lite})"
            );

            // Retrying on an already-patched body must be idempotent.
            let before_retry = turn_2.clone();
            adapter.patch_responses_request(&mut turn_2, policy);
            assert_eq!(turn_2, before_retry);
        }
    }

    #[test]
    fn codex_mid_session_permission_and_mode_changes_append_without_mutating_prefix() {
        let adapter = provider_adapter(ModelProvider::Codex);
        let turn_1_policy = ResponsesRequestPolicy {
            multi_agent_v2: true,
            local_effort: Some(ReasoningEffort::High),
            codex_permissions: Some(sandboxed_permissions(false)),
            ..Default::default()
        };
        let mut req = serde_json::json!({
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "turn 1"}]}
            ]
        });
        adapter.patch_responses_request(&mut req, turn_1_policy);
        let turn_1_prefix = req["input"].as_array().unwrap().clone();

        // Simulate Turn 2 carrying Turn 1's prefix + assistant reply + Turn 2 user message.
        let input = req["input"].as_array_mut().unwrap();
        input.push(serde_json::json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "reply 1"}]}));
        input.push(serde_json::json!({"type": "message", "role": "user", "content": [{"type": "input_text", "text": "turn 2"}]}));

        let turn_2_policy = ResponsesRequestPolicy {
            multi_agent_v2: true,
            local_effort: Some(ReasoningEffort::Ultra),
            ultra_effort: Some(ReasoningEffort::Xhigh),
            codex_permissions: Some(sandboxed_permissions(true)),
            ..Default::default()
        };
        adapter.patch_responses_request(&mut req, turn_2_policy.clone());

        let patched = req["input"].as_array().unwrap();
        assert_eq!(
            &patched[..turn_1_prefix.len()],
            turn_1_prefix.as_slice(),
            "mid-session policy updates must not mutate the cached leading prefix"
        );
        assert_eq!(patched.last().unwrap()["role"], "user");
        assert!(
            patched[turn_1_prefix.len()..]
                .iter()
                .any(is_permissions_item),
            "updated permissions must be appended after prior turn history"
        );
        assert!(
            patched[turn_1_prefix.len()..]
                .iter()
                .any(is_multi_agent_mode_item),
            "updated multi-agent mode must be appended after prior turn history"
        );

        // Retrying Turn 2 with the same updated policy must be idempotent.
        let snapshot = req.clone();
        adapter.patch_responses_request(&mut req, turn_2_policy);
        assert_eq!(req, snapshot);
    }

    #[test]
    fn byok_openai_api_strips_chatgpt_only_fields_and_caches_system_in_developer_prefix() {
        let mut byok = serde_json::json!({
            "model": "gpt-6.2-astra",
            "instructions": null,
            "client_metadata": {"x-codex-turn-metadata": "stale"},
            "tools": [{"type": "function", "name": "lookup"}],
            "reasoning": {"effort": "high", "context": "all_turns"},
            "input": [
                {"type": "message", "role": "system", "content": [{"type": "input_text", "text": "reusable system prompt"}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello"}], "internal_chat_message_metadata_passthrough": {"k": "v"}}
            ]
        });
        let policy = ResponsesRequestPolicy {
            base_url: Some("https://api.openai.com/v1".to_owned()),
            use_responses_lite: true,
            codex_permissions: Some(sandboxed_permissions(true)),
            session_id: Some("sess-byok".to_owned()),
            ..Default::default()
        };
        provider_adapter(ModelProvider::Codex).patch_responses_request(&mut byok, policy);

        assert!(
            byok.get("client_metadata").is_none(),
            "BYOK api.openai.com must never receive client_metadata"
        );
        assert!(
            byok.get("instructions").is_none(),
            "BYOK api.openai.com must place reusable system prompt in input[0] for GPT-6.2 caching"
        );
        assert!(
            byok["reasoning"].get("context").is_none(),
            "BYOK api.openai.com must not receive ChatGPT Responses Lite reasoning.context"
        );
        assert!(
            byok.get("tools").is_some(),
            "BYOK api.openai.com must not rewrite tools into Responses Lite additional_tools"
        );
        assert_eq!(byok["input"][0]["role"], "developer");
        assert_eq!(
            byok["input"][0]["content"][0]["text"],
            "reusable system prompt"
        );
        assert!(is_permissions_item(&byok["input"][1]));
        assert_eq!(byok["input"][2]["role"], "user");
        assert!(
            byok["input"][2]
                .get("internal_chat_message_metadata_passthrough")
                .is_none()
        );

        // Explicit compaction instructions on BYOK still survive.
        let mut compact = serde_json::json!({
            "model": "gpt-6.2-astra",
            "instructions": "authoritative compact instructions",
            "input": [
                {"type": "message", "role": "system", "content": [{"type": "input_text", "text": "duplicate base"}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello"}]}
            ]
        });
        provider_adapter(ModelProvider::Codex).patch_responses_request(
            &mut compact,
            ResponsesRequestPolicy {
                base_url: Some("https://api.openai.com/v1".to_owned()),
                ..Default::default()
            },
        );
        assert_eq!(
            compact["instructions"],
            "authoritative compact instructions"
        );
        assert_eq!(compact["input"].as_array().unwrap().len(), 1);

        // ChatGPT Codex backend retains client_metadata and top-level instructions.
        let mut chatgpt = base_request();
        provider_adapter(ModelProvider::Codex).patch_responses_request(
            &mut chatgpt,
            ResponsesRequestPolicy {
                base_url: Some("https://chatgpt.com/backend-api/codex".to_owned()),
                codex_permissions: Some(sandboxed_permissions(true)),
                ..Default::default()
            },
        );
        assert_eq!(chatgpt["instructions"], "base prompt");
        assert!(
            chatgpt["client_metadata"][X_CODEX_TURN_METADATA_HEADER]
                .as_str()
                .is_some()
        );
    }

    #[test]
    fn codex_turn_metadata_escapes_non_ascii_to_valid_header_value() {
        let mut request = base_request();
        let mut perms = sandboxed_permissions(true);
        perms.sandbox_profile = Some("ワークスペース-🚀-профиль".to_owned());
        provider_adapter(ModelProvider::Codex).patch_responses_request(
            &mut request,
            ResponsesRequestPolicy {
                base_url: Some("https://chatgpt.com/backend-api/codex".to_owned()),
                codex_permissions: Some(perms),
                session_id: Some("sess-日本語".to_owned()),
                ..Default::default()
            },
        );
        let raw_header = request["client_metadata"][X_CODEX_TURN_METADATA_HEADER]
            .as_str()
            .expect("metadata string");
        assert!(
            raw_header.is_ascii(),
            "x-codex-turn-metadata must be pure ASCII: {raw_header}"
        );
        assert!(
            HeaderValue::from_str(raw_header).is_ok(),
            "encoded metadata must be a valid HTTP HeaderValue"
        );
        let decoded: Value = serde_json::from_str(raw_header).unwrap();
        assert_eq!(
            decoded["open_grok_sandbox_profile"],
            "ワークスペース-🚀-профиль"
        );
        assert_eq!(decoded["session_id"], "sess-日本語");
    }

    #[test]
    fn codex_strips_temperature_top_p_and_logprobs_when_reasoning_active_or_unsupported() {
        let mut active = serde_json::json!({
            "model": "gpt-6.1-sol",
            "temperature": 0.7,
            "top_p": 0.9,
            "top_logprobs": 5,
            "include": ["reasoning.encrypted_content", "message.output_text.logprobs"],
            "reasoning": {"effort": "high"},
            "input": [{"type": "message", "role": "user", "content": "hi"}]
        });
        provider_adapter(ModelProvider::Codex).patch_responses_request(
            &mut active,
            ResponsesRequestPolicy {
                local_effort: Some(ReasoningEffort::High),
                ..Default::default()
            },
        );
        assert!(active.get("temperature").is_none());
        assert!(active.get("top_p").is_none());
        assert!(active.get("top_logprobs").is_none());
        assert_eq!(
            active["include"],
            serde_json::json!(["reasoning.encrypted_content"])
        );

        // When reasoning effort is explicitly `none` and temperature is not marked unsupported, keep them.
        let mut none_effort = serde_json::json!({
            "model": "gpt-5.4",
            "temperature": 0.4,
            "top_p": 0.95,
            "reasoning": {"effort": "none"},
            "input": [{"type": "message", "role": "user", "content": "hi"}]
        });
        provider_adapter(ModelProvider::Codex).patch_responses_request(
            &mut none_effort,
            ResponsesRequestPolicy {
                local_effort: Some(ReasoningEffort::None),
                ..Default::default()
            },
        );
        assert_eq!(none_effort["temperature"], 0.4);
        assert_eq!(none_effort["top_p"], 0.95);

        // Explicit wire_capabilities.supports_temperature = Some(false) always strips them.
        let mut explicit_false = serde_json::json!({
            "model": "gpt-5.4",
            "temperature": 0.4,
            "top_p": 0.95,
            "reasoning": {"effort": "none"},
            "input": [{"type": "message", "role": "user", "content": "hi"}]
        });
        provider_adapter(ModelProvider::Codex).patch_responses_request(
            &mut explicit_false,
            ResponsesRequestPolicy {
                local_effort: Some(ReasoningEffort::None),
                wire_capabilities: xai_grok_sampling_types::ModelWireCapabilities {
                    supports_temperature: Some(false),
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        assert!(explicit_false.get("temperature").is_none());
        assert!(explicit_false.get("top_p").is_none());
    }

    #[test]
    fn codex_prompt_cache_controls_respect_endpoint_and_model_generation() {
        let adapter = provider_adapter(ModelProvider::Codex);
        let ttl_24h = xai_grok_sampling_types::ModelWireCapabilities {
            prompt_cache_ttl: Some("24h".to_owned()),
            ..Default::default()
        };

        // Pre-5.6 BYOK public OpenAI API: emits prompt_cache_retention, omits prompt_cache_options.
        let mut pre_56_byok = serde_json::json!({
            "model": "gpt-5.4",
            "prompt_cache_options": {"mode": "implicit", "ttl": "12h"},
            "input": [{"type": "message", "role": "user", "content": "hi"}]
        });
        adapter.patch_responses_request(
            &mut pre_56_byok,
            ResponsesRequestPolicy {
                base_url: Some("https://api.openai.com/v1".to_owned()),
                wire_capabilities: ttl_24h.clone(),
                ..Default::default()
            },
        );
        assert_eq!(pre_56_byok["prompt_cache_retention"], "24h");
        assert!(pre_56_byok.get("prompt_cache_options").is_none());

        // GPT-5.6+ / GPT-6.2+ BYOK public OpenAI API: strips prompt_cache_retention, emits prompt_cache_options.
        for model in ["gpt-5.6-sol", "gpt-6.2-astra", "vega-alpha"] {
            let mut modern_byok = serde_json::json!({
                "model": model,
                "prompt_cache_retention": "24h",
                "input": [{"type": "message", "role": "user", "content": "hi"}]
            });
            adapter.patch_responses_request(
                &mut modern_byok,
                ResponsesRequestPolicy {
                    base_url: Some("https://api.openai.com/v1".to_owned()),
                    wire_capabilities: ttl_24h.clone(),
                    ..Default::default()
                },
            );
            assert!(
                modern_byok.get("prompt_cache_retention").is_none(),
                "{model} must never send prompt_cache_retention"
            );
            assert_eq!(
                modern_byok["prompt_cache_options"],
                serde_json::json!({"mode": "implicit", "ttl": "12h"})
            );
        }

        // ChatGPT Codex backend: strips prompt_cache_options always, and strips prompt_cache_retention on GPT-5.6+.
        let mut modern_chatgpt = serde_json::json!({
            "model": "gpt-6.1-sol",
            "prompt_cache_retention": "24h",
            "prompt_cache_options": {"mode": "implicit", "ttl": "12h"},
            "input": [{"type": "message", "role": "user", "content": "hi"}]
        });
        adapter.patch_responses_request(
            &mut modern_chatgpt,
            ResponsesRequestPolicy {
                base_url: Some("https://chatgpt.com/backend-api/codex".to_owned()),
                wire_capabilities: ttl_24h,
                ..Default::default()
            },
        );
        assert!(modern_chatgpt.get("prompt_cache_retention").is_none());
        assert!(modern_chatgpt.get("prompt_cache_options").is_none());
    }

    #[test]
    fn codex_strips_foreign_reasoning_encrypted_content_and_preserves_codex_origin() {
        let codex_id = xai_grok_sampling_types::encode_reasoning_origin_id(
            ModelProvider::Codex,
            ApiBackend::Responses,
            "rs_codex_1",
        );
        let xai_id = xai_grok_sampling_types::encode_reasoning_origin_id(
            ModelProvider::Xai,
            ApiBackend::Responses,
            "tco_xai_1",
        );
        let deepseek_id = xai_grok_sampling_types::encode_reasoning_origin_id(
            ModelProvider::DeepSeek,
            ApiBackend::Responses,
            "rs_ds_1",
        );
        let foreign_backend_id = xai_grok_sampling_types::encode_reasoning_origin_id(
            ModelProvider::Codex,
            ApiBackend::ChatCompletions,
            "chat_1",
        );

        let mut request = serde_json::json!({
            "input": [
                {"type": "message", "role": "user", "content": "hi"},
                {"type": "reasoning", "id": codex_id, "encrypted_content": "codex_enc", "summary": []},
                {"type": "reasoning", "id": "rs_legacy_codex", "encrypted_content": "legacy_codex_enc", "summary": []},
                {"type": "reasoning", "id": xai_id, "encrypted_content": "xai_enc", "summary": []},
                {"type": "reasoning", "id": deepseek_id, "encrypted_content": "ds_enc", "summary": [{"type": "summary_text", "text": "visible thought"}]},
                {"type": "reasoning", "id": "tco_legacy_xai", "encrypted_content": "legacy_xai_enc", "summary": []},
                {"type": "reasoning", "id": foreign_backend_id, "encrypted_content": "chat_enc", "summary": []}
            ]
        });

        provider_adapter(ModelProvider::Codex)
            .patch_responses_request(&mut request, ResponsesRequestPolicy::default());

        let input = request["input"].as_array().unwrap();
        assert_eq!(input.len(), 4);
        assert_eq!(input[0]["role"], "user");
        // Codex-origin reasoning unwraps internal prefix and keeps encrypted_content.
        assert_eq!(input[1]["id"], "rs_codex_1");
        assert_eq!(input[1]["encrypted_content"], "codex_enc");
        // Legacy unprefixed Codex reasoning survives untouched.
        assert_eq!(input[2]["id"], "rs_legacy_codex");
        assert_eq!(input[2]["encrypted_content"], "legacy_codex_enc");
        // Foreign reasoning with visible summary drops encrypted_content and id, keeps summary.
        assert!(input[3].get("encrypted_content").is_none());
        assert!(input[3].get("id").is_none());
        assert_eq!(input[3]["summary"][0]["text"], "visible thought");
    }

    #[test]
    fn codex_deduplicates_tool_search_namespaces_and_normalizes_deferred_schemas() {
        let mut request = serde_json::json!({
            "tools": [
                {
                    "type": "namespace",
                    "name": "mcp__github",
                    "tools": [
                        {
                            "type": "function",
                            "name": "list_prs",
                            "defer_loading": true,
                            "parameters": { "oneOf": [{"properties": {"repo": {"type": "string"}}}] }
                        }
                    ]
                },
                {
                    "type": "function",
                    "name": "eager_tool",
                    "parameters": { "oneOf": [] }
                }
            ],
            "input": [
                {"type": "message", "role": "user", "content": "check PRs"},
                {
                    "type": "tool_search_output",
                    "execution": "server",
                    "tools": [
                        {"type": "namespace", "name": "mcp__github", "tools": []},
                        {"type": "namespace", "name": "mcp__linear", "tools": []}
                    ]
                },
                {
                    "type": "tool_search_output",
                    "execution": "server",
                    "tools": [
                        {"type": "namespace", "name": "mcp__github", "tools": []},
                        {"type": "namespace", "name": "mcp__slack", "tools": []}
                    ]
                }
            ]
        });

        provider_adapter(ModelProvider::Codex)
            .patch_responses_request(&mut request, ResponsesRequestPolicy::default());

        assert_eq!(
            request["tools"][0]["tools"][0]["parameters"]["type"],
            "object"
        );
        assert!(
            request["tools"][1]["parameters"].get("type").is_none(),
            "non-deferred tools remain untouched"
        );
        let second_output_tools = request["input"][2]["tools"].as_array().unwrap();
        assert_eq!(second_output_tools.len(), 1);
        assert_eq!(second_output_tools[0]["name"], "mcp__slack");
    }
}
