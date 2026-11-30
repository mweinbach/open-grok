//! OpenAI / ChatGPT Codex transport policy.

use reqwest::RequestBuilder;
use serde_json::Value;
use xai_grok_sampling_types::{ModelProvider, ReasoningEffort};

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

pub(crate) fn patch_codex_responses_request(
    request_body: &mut Value,
    policy: ResponsesRequestPolicy,
) {
    patch_codex_agent_message_ids(request_body);
    patch_codex_instruction_roles(request_body);

    if let Some(permissions) = policy.codex_permissions.as_ref() {
        patch_codex_permissions(request_body, permissions, &policy);
    }

    if policy.use_responses_lite {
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

    if !policy.multi_agent_v2 {
        patch_codex_persistent_mode(request_body, policy.persistent_instructions.as_deref());
        return;
    }
    let mode_text = if policy.local_effort == Some(ReasoningEffort::Ultra)
        && policy.persistent_instructions.is_none()
    {
        PROACTIVE_MULTI_AGENT_MODE_TEXT
    } else {
        EXPLICIT_REQUEST_ONLY_MULTI_AGENT_MODE_TEXT
    };
    let rendered = format!("{MULTI_AGENT_MODE_OPEN_TAG}{mode_text}{MULTI_AGENT_MODE_CLOSE_TAG}");
    let Some(input) = request_body.get_mut("input").and_then(Value::as_array_mut) else {
        return;
    };

    input.retain(|item| !is_multi_agent_mode_item(item));
    let mode_item = serde_json::json!({
        "type": "message",
        "role": "developer",
        "content": [{ "type": "input_text", "text": rendered }],
    });
    let insert_at = input
        .last()
        .filter(|item| item.get("role").and_then(Value::as_str) == Some("user"))
        .map_or(input.len(), |_| input.len() - 1);
    input.insert(insert_at, mode_item);
    patch_codex_persistent_mode(request_body, policy.persistent_instructions.as_deref());
}

fn patch_codex_persistent_mode(body: &mut Value, instructions: Option<&str>) {
    if let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) {
        input.retain(|item| {
            if item.get("role").and_then(Value::as_str) != Some("developer") {
                return true;
            }
            let owned = |text: &str| {
                text.starts_with("<persistent_mode>\n") && text.ends_with("\n</persistent_mode>")
            };
            match item.get("content") {
                Some(Value::String(text)) => !owned(text),
                Some(Value::Array(parts)) if parts.len() == 1 => !parts[0]
                    .get("text")
                    .and_then(Value::as_str)
                    .is_some_and(owned),
                _ => true,
            }
        });
    }
    let Some(instructions) = instructions.filter(|text| !text.trim().is_empty()) else {
        return;
    };
    // codex-rs 0.153.1 maps the local persistent effort to `disabled`.
    ensure_reasoning_object(body);
    body["reasoning"]["effort"] = "disabled".into();
    if let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) {
        let insert_at = input
            .last()
            .filter(|item| item["role"] == "user")
            .map_or(input.len(), |_| input.len() - 1);
        input.insert(insert_at, serde_json::json!({
            "type": "message", "role": "developer",
            "content": [{"type": "input_text", "text": format!("<persistent_mode>\n{instructions}\n</persistent_mode>")}]
        }));
    }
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
) {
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
            Value::String(metadata.to_string()),
        );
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
    input.retain(|item| {
        !(item.get("role").and_then(Value::as_str) == Some("developer")
            && responses_message_text(item)
                .is_some_and(|text| text.contains("<permissions instructions>")))
    });
    let insert_at = input
        .iter()
        .position(|item| item.get("role").and_then(Value::as_str) == Some("user"))
        .unwrap_or(input.len());
    input.insert(
        insert_at,
        serde_json::json!({
            "type": "message",
            "role": "developer",
            "content": [{ "type": "input_text", "text": rendered }],
        }),
    );
}

fn patch_codex_instruction_roles(request_body: &mut Value) {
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
}
