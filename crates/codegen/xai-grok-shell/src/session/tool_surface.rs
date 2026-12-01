//! Provider-aware construction of the model-visible tool surface.
//!
//! Turns, compaction, context accounting, and verbatim forks must derive their
//! tool prefix from the same policy. Keeping that policy here prevents Code
//! Mode transport declarations (notably `exec`) from being omitted or sent in
//! a wire shape the selected Responses dialect does not support.

use xai_grok_sampling_types::{
    ApiBackend, ClientTool, CodeModeTransport, CustomToolSpec, HostedTool, ModelProvider, ToolMode,
    ToolSpec,
};
use xai_grok_tools::types::definition::ToolDefinition;

/// Session-persisted result of tool-mode precedence plus its exact provider,
/// backend, and transport route. Keeping the route makes cold resume
/// deterministic without applying a stale pin to a catalog entry that was
/// rebound after the session was created.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct ResolvedToolPolicy {
    pub resolved: crate::agent::config::ResolvedToolMode,
    pub transport: Option<CodeModeTransport>,
    /// Exact route on which this policy was resolved. `None` is accepted only
    /// for legacy summaries; new pins always persist both fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route_provider: Option<ModelProvider>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route_backend: Option<ApiBackend>,
}

impl ResolvedToolPolicy {
    pub(crate) fn for_route(
        resolved: crate::agent::config::ResolvedToolMode,
        provider: ModelProvider,
        backend: &ApiBackend,
    ) -> Result<Self, String> {
        let transport = resolve_code_mode_transport(resolved.mode, provider, backend)?;
        Ok(Self {
            resolved,
            transport,
            route_provider: Some(provider),
            route_backend: Some(*backend),
        })
    }

    pub(crate) fn is_exact_route(self, provider: ModelProvider, backend: &ApiBackend) -> bool {
        self.route_provider == Some(provider)
            && self.route_backend == Some(*backend)
            && Self::for_route(self.resolved, provider, backend)
                .is_ok_and(|current| current.transport == self.transport)
    }

    pub(crate) fn validate_route(
        self,
        provider: ModelProvider,
        backend: &ApiBackend,
    ) -> Result<Self, String> {
        if let Some(route_provider) = self.route_provider
            && route_provider != provider
        {
            return Err(format!(
                "persisted tool policy provider {} is incompatible with {}",
                route_provider.name(),
                provider.name(),
            ));
        }
        if let Some(route_backend) = self.route_backend
            && route_backend != *backend
        {
            return Err(format!(
                "persisted tool policy backend {route_backend:?} is incompatible with {backend:?}"
            ));
        }
        let current = Self::for_route(self.resolved, provider, backend)?;
        if current.transport != self.transport {
            return Err(format!(
                "persisted Code Mode transport {:?} is incompatible with {} {backend:?} (current {:?})",
                self.transport,
                provider.name(),
                current.transport,
            ));
        }
        Ok(self)
    }

    /// Select a route policy at spawn/switch/fork boundaries. A current hard
    /// model requirement wins; otherwise a persisted or parent pin keeps the
    /// existing session presentation after Settings/catalog drift.
    pub(crate) fn select_for_route(
        current: crate::agent::config::ResolvedToolMode,
        pinned: Option<Self>,
        provider: ModelProvider,
        backend: &ApiBackend,
    ) -> Result<Self, String> {
        if current.source == crate::agent::config::ToolModeSource::ModelRequirement {
            Self::for_route(current, provider, backend)
        } else if let Some(pinned) = pinned {
            pinned.validate_route(provider, backend)
        } else {
            Self::for_route(current, provider, backend)
        }
    }

    /// Select a policy for a verbatim child fork. A pin remains valid while
    /// the child stays on the parent's route, but a provider/backend change
    /// must resolve the child's effective mode against its own transport.
    /// This also lets a non-Responses child fall back to Direct instead of
    /// rejecting a parent Responses transport.
    pub(crate) fn select_for_fork_route(
        current: crate::agent::config::ResolvedToolMode,
        pinned: Option<Self>,
        provider: ModelProvider,
        backend: &ApiBackend,
    ) -> Result<Self, String> {
        if current.source == crate::agent::config::ToolModeSource::ModelRequirement {
            return Self::for_route(current, provider, backend);
        }
        if let Some(pinned) = pinned
            && pinned.is_exact_route(provider, backend)
        {
            return Ok(pinned);
        }
        Self::for_route(current, provider, backend)
    }
}

/// Parent snapshot used by verbatim forks. Ordinary tools are rebuilt through
/// [`EffectiveToolSurface`] in the child while the resolved policy pins the
/// parent's current mixed/only presentation across restart-scoped Settings
/// drift.
#[derive(Clone, Debug, Default)]
pub struct ToolSurfaceSnapshot {
    pub function_tools: Vec<ToolSpec>,
    pub resolved_policy: Option<ResolvedToolPolicy>,
}

pub(crate) fn resolve_code_mode_transport(
    tool_mode: ToolMode,
    provider: ModelProvider,
    backend: &ApiBackend,
) -> Result<Option<CodeModeTransport>, String> {
    if tool_mode == ToolMode::Direct {
        return Ok(None);
    }
    if backend != &ApiBackend::Responses {
        return Err(format!(
            "Code Mode requires a Responses-backed model; active backend: {backend:?}"
        ));
    }
    match provider.profile().code_mode_transport {
        CodeModeTransport::NativeCustomGrammar => Ok(Some(CodeModeTransport::NativeCustomGrammar)),
        CodeModeTransport::FunctionEnvelope => Ok(Some(CodeModeTransport::FunctionEnvelope)),
        CodeModeTransport::Unsupported => Err(format!(
            "{} does not provide a Code Mode transport for {backend:?}",
            provider.name()
        )),
    }
}

/// Decode an `exec` call only when its wire kind matches the active provider
/// transport. `Ok(None)` means the call is not an exec control call.
pub(crate) fn code_mode_exec_source(
    call: &xai_grok_sampling_types::ToolCall,
    transport: Option<CodeModeTransport>,
) -> Result<Option<String>, String> {
    if call.name != xai_grok_code_mode_protocol::PUBLIC_TOOL_NAME {
        return Ok(None);
    }
    match transport {
        Some(CodeModeTransport::NativeCustomGrammar) if call.is_custom() => {
            Ok(Some(call.custom_input().unwrap_or_default().to_string()))
        }
        Some(CodeModeTransport::FunctionEnvelope) if !call.is_custom() => {
            let arguments = serde_json::from_str::<serde_json::Value>(call.arguments.as_ref())
                .map_err(|error| format!("exec arguments must be valid JSON: {error}"))?;
            let source = arguments
                .get("source")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| "exec arguments must contain a string `source` field".to_string())?;
            Ok(Some(source.to_string()))
        }
        Some(active) => Err(format!(
            "Code Mode received an incompatible `exec` call for the active {active:?} transport"
        )),
        None => Err("received an `exec` call while Code Mode is inactive".to_string()),
    }
}

/// Fully resolved model-facing tools for one provider/backend/mode route.
#[derive(Clone, Debug)]
pub(crate) struct EffectiveToolSurface {
    pub(crate) function_tools: Vec<ToolSpec>,
    pub(crate) hosted_tools: Vec<HostedTool>,
    pub(crate) code_mode_transport: Option<CodeModeTransport>,
    /// Ordinary tool names displaced by the reserved Code Mode controls.
    pub(crate) reserved_name_collisions: Vec<String>,
}

impl EffectiveToolSurface {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        mut function_tools: Vec<ToolSpec>,
        nested_definitions: &[ToolDefinition],
        hosted_tools: &[HostedTool],
        tool_mode: ToolMode,
        provider: ModelProvider,
        backend: &ApiBackend,
        suppress_native_web_search: bool,
    ) -> Result<Self, String> {
        let code_mode_transport = resolve_code_mode_transport(tool_mode, provider, backend)?;
        let code_mode_only = tool_mode == ToolMode::CodeModeOnly;
        let mut hosted_tools = crate::session::code_mode::hosted_tools_for_code_mode(
            hosted_tools,
            tool_mode,
            provider,
        );
        let replacement_search_registered = if code_mode_only {
            nested_definitions
                .iter()
                .any(|tool| is_client_web_search_name(&tool.function.name))
        } else {
            function_tools
                .iter()
                .any(|tool| is_client_web_search_name(&tool.name))
                || nested_definitions
                    .iter()
                    .any(|tool| is_client_web_search_name(&tool.function.name))
        };
        // Suppress hosted search only after the finalized tool surface proves
        // that the selected client replacement survived registration and
        // allowlist filtering. Otherwise fail open to hosted search.
        if suppress_native_web_search && replacement_search_registered {
            hosted_tools.retain(|tool| {
                !matches!(tool, xai_grok_sampling_types::HostedTool::WebSearch { .. })
            });
        }
        let mut reserved_name_collisions = Vec::new();

        if let Some(transport) = code_mode_transport {
            function_tools.retain(|tool| {
                let reserved = crate::session::code_mode::is_code_mode_transport_tool(&tool.name);
                if reserved {
                    reserved_name_collisions.push(tool.name.clone());
                }
                !reserved
            });
            reserved_name_collisions.sort();
            reserved_name_collisions.dedup();

            if code_mode_only {
                function_tools.retain(|tool| {
                    crate::session::code_mode::is_code_mode_direct_only_tool(&tool.name)
                });
            }

            let nested_definitions =
                crate::session::code_mode::nested_tool_definitions_for_provider(
                    nested_definitions,
                    provider,
                    &hosted_tools,
                );
            match transport {
                CodeModeTransport::NativeCustomGrammar => {
                    let exec_tool = crate::session::code_mode::create_exec_tool(
                        &nested_definitions,
                        code_mode_only,
                    );
                    let ClientTool::Custom {
                        name,
                        description,
                        format,
                    } = exec_tool
                    else {
                        unreachable!("Code Mode exec helper must create a custom tool")
                    };
                    hosted_tools.push(HostedTool::ClientCustom(CustomToolSpec {
                        name,
                        description,
                        format,
                    }));
                }
                CodeModeTransport::FunctionEnvelope => {
                    function_tools.push(crate::session::code_mode::create_exec_function_tool(
                        &nested_definitions,
                        code_mode_only,
                    ));
                }
                CodeModeTransport::Unsupported => {
                    unreachable!("unsupported transport rejected during resolution")
                }
            }
            function_tools.push(crate::session::code_mode::create_wait_tool());
        }

        if provider == ModelProvider::OpenRouter
            && function_tools.len() > 8
            && !hosted_tools
                .iter()
                .any(|tool| matches!(tool, HostedTool::OpenRouterToolSearch))
        {
            hosted_tools.push(HostedTool::OpenRouterToolSearch);
        }

        Ok(Self {
            function_tools,
            hosted_tools,
            code_mode_transport,
            reserved_name_collisions,
        })
    }

    pub(crate) fn with_freeform_apply_patch(mut self, enabled: bool) -> Self {
        if enabled
            && let Some(index) = self
                .function_tools
                .iter()
                .position(|tool| tool.name == "apply_patch")
        {
            let tool = self.function_tools.remove(index);
            self.hosted_tools
                .push(HostedTool::ClientCustom(CustomToolSpec {
                name: tool.name,
                description: tool.description,
                format: crate::sampling::rs::CustomToolParamFormat::Grammar(
                    crate::sampling::rs::CustomGrammarFormatParam {
                        definition:
                            xai_grok_tools::implementations::codex::apply_patch::FREEFORM_GRAMMAR
                                .to_owned(),
                        syntax: crate::sampling::rs::GrammarSyntax::Lark,
                    },
                ),
            }));
        }
        self
    }

    pub(crate) fn freeform_apply_patch_call(
        &self,
        call: &xai_grok_sampling_types::ToolCall,
    ) -> Option<crate::sampling::types::ToolCallResponse> {
        if !call.is_custom()
            || call.name != "apply_patch"
            || !self.hosted_tools.iter().any(
                |tool| matches!(tool, HostedTool::ClientCustom(tool) if tool.name == "apply_patch"),
            )
        {
            return None;
        }
        Some(crate::sampling::types::ToolCallResponse {
            id: call.id.to_string(),
            kind: "function".to_owned(),
            function: crate::sampling::types::ToolCallFunction {
                name: call.name.clone(),
                arguments: serde_json::json!({"patch": call.arguments.as_ref()}).to_string(),
            },
            extra_content: None,
        })
    }

    /// Tool-prefix estimate including native custom declarations. Hosted
    /// provider tools are intentionally excluded, matching the existing
    /// context accounting, but client custom tools occupy the same prefix as
    /// function definitions and must be counted.
    pub(crate) fn estimated_definition_tokens(&self) -> u64 {
        let function_tokens = self
            .function_tools
            .iter()
            .map(|tool| {
                let definition = ToolDefinition::function(
                    tool.name.clone(),
                    tool.description.clone(),
                    tool.parameters.clone(),
                );
                xai_chat_state::estimate_tool_definition_tokens(&definition)
            })
            .sum::<u64>();
        let custom_tokens = self
            .hosted_tools
            .iter()
            .filter_map(|tool| match tool {
                HostedTool::ClientCustom(tool) => Some(tool),
                _ => None,
            })
            .map(|tool| {
                let bytes = tool.name.len()
                    + tool.description.as_deref().map_or(0, str::len)
                    + serde_json::to_string(&tool.format).map_or(0, |value| value.len());
                (bytes as u64) / xai_token_estimation::BYTES_PER_TOKEN
            })
            .sum::<u64>();
        function_tokens.saturating_add(custom_tokens)
    }
}

fn is_client_web_search_name(name: &str) -> bool {
    name == "web_search" || name == xai_grok_tools::implementations::grok_build::WEB_RUN_TOOL_NAME
}

pub(crate) fn tool_specs_as_definitions(tools: &[ToolSpec]) -> Vec<ToolDefinition> {
    tools
        .iter()
        .map(|tool| {
            ToolDefinition::function(
                tool.name.clone(),
                tool.description.clone(),
                tool.parameters.clone(),
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tool(name: &str) -> ToolSpec {
        ToolSpec {
            name: name.to_string(),
            description: Some(format!("{name} description")),
            parameters: json!({"type": "object"}),
        }
    }

    fn definitions(tools: &[ToolSpec]) -> Vec<ToolDefinition> {
        tool_specs_as_definitions(tools)
    }

    #[test]
    fn freeform_apply_patch_is_opt_in_and_stays_nested_in_code_mode_only() {
        for mode in [ToolMode::Direct, ToolMode::CodeMode, ToolMode::CodeModeOnly] {
            for enabled in [false, true] {
                let tools = vec![tool("apply_patch"), tool("read_file")];
                let surface = EffectiveToolSurface::build(
                    tools.clone(),
                    &definitions(&tools),
                    &[],
                    mode,
                    ModelProvider::Codex,
                    &ApiBackend::Responses,
                    false,
                )
                .unwrap()
                .with_freeform_apply_patch(enabled);
                let native = surface.hosted_tools.iter().filter(|tool| {
                    matches!(tool, HostedTool::ClientCustom(tool) if tool.name == "apply_patch")
                }).count();
                assert_eq!(
                    native,
                    usize::from(enabled && mode != ToolMode::CodeModeOnly)
                );
                assert_eq!(
                    surface
                        .function_tools
                        .iter()
                        .any(|tool| tool.name == "apply_patch"),
                    !enabled && mode != ToolMode::CodeModeOnly,
                );
                let call = xai_grok_sampling_types::ToolCall::custom(
                    "call_patch",
                    "patch_item",
                    "apply_patch",
                    "*** Begin Patch\n*** Delete File: old.txt\n*** End Patch\n",
                );
                let dispatch = surface.freeform_apply_patch_call(&call);
                assert_eq!(dispatch.is_some(), native == 1);
                if let Some(dispatch) = dispatch {
                    assert_eq!(dispatch.id, call.id.as_ref());
                    assert_eq!(
                        xai_grok_sampling_types::conversation::provider_tool_call_id(&dispatch.id),
                        "call_patch"
                    );
                    assert_eq!(
                        serde_json::from_str::<serde_json::Value>(&dispatch.function.arguments)
                            .unwrap()["patch"],
                        call.arguments.as_ref()
                    );
                    for result in [
                        "Success",
                        "Permission denied",
                        "Hook denied",
                        "Cancelled",
                        "Invalid patch",
                    ] {
                        let request =
                            xai_grok_sampling_types::ConversationRequest::from_items(vec![
                                xai_grok_sampling_types::ConversationItem::tool_result(
                                    dispatch.id.clone(),
                                    result,
                                ),
                            ]);
                        let wire: crate::sampling::rs::CreateResponse = (&request).into();
                        let wire = serde_json::to_value(wire).unwrap();
                        assert_eq!(wire["input"][0]["type"], "custom_tool_call_output");
                        assert_eq!(wire["input"][0]["call_id"], "call_patch");
                        assert_eq!(wire["input"][0]["output"], result);
                    }
                }
            }
        }
    }

    #[test]
    fn freeform_apply_patch_does_not_restore_filtered_tools() {
        let surface = EffectiveToolSurface::build(
            Vec::new(),
            &[],
            &[],
            ToolMode::Direct,
            ModelProvider::Codex,
            &ApiBackend::Responses,
            false,
        )
        .unwrap()
        .with_freeform_apply_patch(true);
        assert!(surface.hosted_tools.is_empty());
        assert!(
            surface
                .freeform_apply_patch_call(&xai_grok_sampling_types::ToolCall::custom(
                    "call_patch",
                    "patch_item",
                    "apply_patch",
                    "unavailable",
                ))
                .is_none()
        );
    }

    #[test]
    fn direct_mode_preserves_ordinary_exec_and_wait_tools() {
        let tools = vec![tool("exec"), tool("wait"), tool("read_file")];
        let surface = EffectiveToolSurface::build(
            tools.clone(),
            &definitions(&tools),
            &[],
            ToolMode::Direct,
            ModelProvider::Xai,
            &ApiBackend::Responses,
            false,
        )
        .unwrap();
        assert_eq!(
            surface
                .function_tools
                .iter()
                .map(|tool| tool.name.as_str())
                .collect::<Vec<_>>(),
            vec!["exec", "wait", "read_file"]
        );
        assert!(surface.reserved_name_collisions.is_empty());
    }

    #[test]
    fn xai_mixed_mode_uses_function_exec_and_keeps_ordinary_tools() {
        let tools = vec![tool("read_file")];
        let surface = EffectiveToolSurface::build(
            tools.clone(),
            &definitions(&tools),
            &[],
            ToolMode::CodeMode,
            ModelProvider::Xai,
            &ApiBackend::Responses,
            false,
        )
        .unwrap();
        assert_eq!(
            surface.code_mode_transport,
            Some(CodeModeTransport::FunctionEnvelope)
        );
        assert!(
            surface
                .hosted_tools
                .iter()
                .all(|tool| !matches!(tool, HostedTool::ClientCustom(_)))
        );
        assert_eq!(
            surface
                .function_tools
                .iter()
                .map(|tool| tool.name.as_str())
                .collect::<Vec<_>>(),
            vec!["read_file", "exec", "wait"]
        );
        let exec = surface
            .function_tools
            .iter()
            .find(|tool| tool.name == "exec")
            .unwrap();
        assert_eq!(exec.parameters["required"], json!(["source"]));
        let description = exec.description.as_deref().unwrap();
        assert!(description.contains(r#"`{"source":"<raw JavaScript>"}`"#));
        assert!(!description.contains("Accepts raw JavaScript source text, not JSON"));
    }

    #[test]
    fn deepseek_mixed_mode_uses_function_exec_and_native_deepseek_search() {
        let tools = vec![tool("read_file")];
        let surface = EffectiveToolSurface::build(
            tools.clone(),
            &definitions(&tools),
            &[
                HostedTool::web_search(None),
                HostedTool::XSearch { options: None },
            ],
            ToolMode::CodeMode,
            ModelProvider::DeepSeek,
            &ApiBackend::Responses,
            false,
        )
        .unwrap();

        assert_eq!(
            surface.code_mode_transport,
            Some(CodeModeTransport::FunctionEnvelope)
        );
        assert_eq!(
            surface
                .function_tools
                .iter()
                .map(|tool| tool.name.as_str())
                .collect::<Vec<_>>(),
            vec!["read_file", "exec", "wait"]
        );
        // DeepSeek ignores OpenAI `web_search` on Flash; hosted search maps
        // to DeepSeek's own `deepseek_web_search` + `deepseek_read_url`, and
        // xAI-only `x_search` is dropped.
        assert_eq!(surface.hosted_tools.len(), 1);
        assert!(matches!(
            surface.hosted_tools[0],
            HostedTool::DeepSeekSearch
        ));
    }

    #[test]
    fn xai_only_uses_function_exec_and_direct_only_functions() {
        let tools = vec![tool("read_file"), tool("request_user_input")];
        let surface = EffectiveToolSurface::build(
            tools.clone(),
            &definitions(&tools),
            &[],
            ToolMode::CodeModeOnly,
            ModelProvider::Xai,
            &ApiBackend::Responses,
            false,
        )
        .unwrap();
        assert_eq!(
            surface.code_mode_transport,
            Some(CodeModeTransport::FunctionEnvelope)
        );
        assert!(
            surface
                .hosted_tools
                .iter()
                .all(|tool| !matches!(tool, HostedTool::ClientCustom(_)))
        );
        assert_eq!(
            surface
                .function_tools
                .iter()
                .map(|tool| tool.name.as_str())
                .collect::<Vec<_>>(),
            vec!["request_user_input", "exec", "wait"]
        );
        let exec = surface
            .function_tools
            .iter()
            .find(|tool| tool.name == "exec")
            .unwrap();
        assert_eq!(exec.parameters["required"], json!(["source"]));
        let description = exec.description.as_deref().unwrap();
        assert!(description.contains(r#"`{"source":"<raw JavaScript>"}`"#));
        assert!(!description.contains("Accepts raw JavaScript source text, not JSON"));
    }

    #[test]
    fn codex_mixed_uses_native_custom_exec_and_keeps_ordinary_tools() {
        let tools = vec![tool("read_file")];
        let surface = EffectiveToolSurface::build(
            tools.clone(),
            &definitions(&tools),
            &[],
            ToolMode::CodeMode,
            ModelProvider::Codex,
            &ApiBackend::Responses,
            false,
        )
        .unwrap();
        assert_eq!(
            surface.code_mode_transport,
            Some(CodeModeTransport::NativeCustomGrammar)
        );
        assert_eq!(
            surface
                .function_tools
                .iter()
                .map(|tool| tool.name.as_str())
                .collect::<Vec<_>>(),
            vec!["read_file", "wait"]
        );
        let exec = surface
            .hosted_tools
            .iter()
            .find_map(|tool| match tool {
                HostedTool::ClientCustom(tool) if tool.name == "exec" => Some(tool),
                HostedTool::ClientCustom(_) => None,
                _ => None,
            })
            .expect("Codex mixed Code Mode must expose native custom exec");
        let description = exec.description.as_deref().unwrap();
        assert!(description.contains("Accepts raw JavaScript source text, not JSON"));
        assert!(!description.contains(r#"`{"source":"<raw JavaScript>"}`"#));
    }

    #[test]
    fn codex_only_uses_native_custom_exec_and_direct_only_functions() {
        let tools = vec![tool("read_file"), tool("request_user_input")];
        let surface = EffectiveToolSurface::build(
            tools.clone(),
            &definitions(&tools),
            &[],
            ToolMode::CodeModeOnly,
            ModelProvider::Codex,
            &ApiBackend::Responses,
            false,
        )
        .unwrap();
        assert_eq!(
            surface.code_mode_transport,
            Some(CodeModeTransport::NativeCustomGrammar)
        );
        assert_eq!(
            surface
                .function_tools
                .iter()
                .map(|tool| tool.name.as_str())
                .collect::<Vec<_>>(),
            vec!["request_user_input", "wait"]
        );
        assert!(surface.hosted_tools.iter().any(|tool| matches!(
            tool,
            HostedTool::ClientCustom(tool) if tool.name == "exec"
        )));
        assert!(surface.estimated_definition_tokens() > 0);
    }

    #[test]
    fn agent_swarm_stays_direct_and_outside_exec_in_code_mode_only() {
        for provider in [ModelProvider::Codex, ModelProvider::Xai] {
            let tools = vec![tool("agent_swarm"), tool("read_file")];
            let surface = EffectiveToolSurface::build(
                tools.clone(),
                &definitions(&tools),
                &[],
                ToolMode::CodeModeOnly,
                provider,
                &ApiBackend::Responses,
                false,
            )
            .unwrap();

            assert!(
                surface
                    .function_tools
                    .iter()
                    .any(|tool| tool.name == "agent_swarm"),
                "{provider:?} must expose agent_swarm directly"
            );
            assert!(
                surface
                    .function_tools
                    .iter()
                    .all(|tool| tool.name != "read_file"),
                "{provider:?} must keep ordinary tools nested"
            );
            let exec_description = surface
                .function_tools
                .iter()
                .find(|tool| tool.name == "exec")
                .and_then(|tool| tool.description.as_deref())
                .or_else(|| {
                    surface.hosted_tools.iter().find_map(|tool| match tool {
                        HostedTool::ClientCustom(tool) if tool.name == "exec" => {
                            tool.description.as_deref()
                        }
                        _ => None,
                    })
                })
                .expect("Code Mode Only must expose exec");
            assert!(
                !exec_description.contains("agent_swarm"),
                "{provider:?} must not expose agent_swarm through tools.*"
            );
        }
    }

    #[test]
    fn agent_swarm_is_not_duplicated_inside_exec_in_mixed_code_mode() {
        for provider in [
            ModelProvider::Codex,
            ModelProvider::Xai,
            ModelProvider::DeepSeek,
        ] {
            let tools = vec![tool("agent_swarm"), tool("read_file")];
            let surface = EffectiveToolSurface::build(
                tools.clone(),
                &definitions(&tools),
                &[],
                ToolMode::CodeMode,
                provider,
                &ApiBackend::Responses,
                false,
            )
            .unwrap();

            assert!(
                surface
                    .function_tools
                    .iter()
                    .any(|tool| tool.name == "agent_swarm"),
                "{provider:?} must keep agent_swarm top-level"
            );
            assert!(
                surface
                    .function_tools
                    .iter()
                    .any(|tool| tool.name == "read_file"),
                "{provider:?} mixed Code Mode must keep ordinary tools top-level"
            );
            let exec_description = surface
                .function_tools
                .iter()
                .find(|tool| tool.name == "exec")
                .and_then(|tool| tool.description.as_deref())
                .or_else(|| {
                    surface.hosted_tools.iter().find_map(|tool| match tool {
                        HostedTool::ClientCustom(tool) if tool.name == "exec" => {
                            tool.description.as_deref()
                        }
                        _ => None,
                    })
                })
                .expect("mixed Code Mode must expose exec");
            assert!(
                !exec_description.contains("agent_swarm"),
                "{provider:?} must not duplicate agent_swarm through tools.*"
            );
        }
    }

    #[test]
    fn hosted_search_survives_when_client_replacement_was_filtered_out() {
        let tools = vec![tool("read_file")];
        let surface = EffectiveToolSurface::build(
            tools.clone(),
            &definitions(&tools),
            &[HostedTool::web_search(None)],
            ToolMode::CodeModeOnly,
            ModelProvider::Codex,
            &ApiBackend::Responses,
            true,
        )
        .unwrap();

        assert!(
            surface
                .hosted_tools
                .iter()
                .any(|tool| matches!(tool, HostedTool::WebSearch { .. }))
        );
    }

    #[test]
    fn registered_standalone_search_replaces_hosted_search() {
        let tools = vec![tool("web__run"), tool("read_file")];
        let surface = EffectiveToolSurface::build(
            tools.clone(),
            &definitions(&tools),
            &[HostedTool::web_search(None)],
            ToolMode::CodeModeOnly,
            ModelProvider::Codex,
            &ApiBackend::Responses,
            true,
        )
        .unwrap();

        assert!(
            surface
                .hosted_tools
                .iter()
                .all(|tool| !matches!(tool, HostedTool::WebSearch { .. }))
        );
        let exec_description = surface
            .hosted_tools
            .iter()
            .find_map(|tool| match tool {
                HostedTool::ClientCustom(tool) if tool.name == "exec" => {
                    tool.description.as_deref()
                }
                HostedTool::ClientCustom(_) => None,
                _ => None,
            })
            .expect("Codex Code Mode Only must expose native custom exec");
        assert!(exec_description.contains("web__run"));
    }

    #[test]
    fn code_mode_reserves_exec_and_wait_without_duplicate_names() {
        let tools = vec![tool("exec"), tool("wait"), tool("read_file")];
        let surface = EffectiveToolSurface::build(
            tools.clone(),
            &definitions(&tools),
            &[],
            ToolMode::CodeMode,
            ModelProvider::Xai,
            &ApiBackend::Responses,
            false,
        )
        .unwrap();
        assert_eq!(
            surface.reserved_name_collisions,
            vec!["exec".to_string(), "wait".to_string()]
        );
        for reserved in ["exec", "wait"] {
            assert_eq!(
                surface
                    .function_tools
                    .iter()
                    .filter(|tool| tool.name == reserved)
                    .count(),
                1
            );
        }
    }

    #[test]
    fn code_mode_fails_closed_without_responses_transport() {
        let error = EffectiveToolSurface::build(
            vec![tool("read_file")],
            &[],
            &[],
            ToolMode::CodeMode,
            ModelProvider::Kimi,
            &ApiBackend::ChatCompletions,
            false,
        )
        .unwrap_err();
        assert!(error.contains("Responses-backed"));
    }

    #[test]
    fn persisted_policy_rejects_transport_drift() {
        let policy = ResolvedToolPolicy::for_route(
            crate::agent::config::ResolvedToolMode {
                mode: ToolMode::CodeMode,
                source: crate::agent::config::ToolModeSource::UserPreference,
            },
            ModelProvider::Xai,
            &ApiBackend::Responses,
        )
        .unwrap();
        assert_eq!(policy.transport, Some(CodeModeTransport::FunctionEnvelope));
        assert!(
            policy
                .validate_route(ModelProvider::Codex, &ApiBackend::Responses)
                .is_err()
        );
    }

    #[test]
    fn fork_policy_rebinds_codex_native_transport_to_xai_function_envelope() {
        let current = crate::agent::config::ResolvedToolMode {
            mode: ToolMode::CodeMode,
            source: crate::agent::config::ToolModeSource::UserPreference,
        };
        let parent =
            ResolvedToolPolicy::for_route(current, ModelProvider::Codex, &ApiBackend::Responses)
                .unwrap();

        let child = ResolvedToolPolicy::select_for_fork_route(
            current,
            Some(parent),
            ModelProvider::Xai,
            &ApiBackend::Responses,
        )
        .unwrap();

        assert_eq!(child.resolved.mode, ToolMode::CodeMode);
        assert_eq!(child.transport, Some(CodeModeTransport::FunctionEnvelope));
    }

    #[test]
    fn fork_policy_rebinds_xai_function_envelope_to_codex_native_transport() {
        let current = crate::agent::config::ResolvedToolMode {
            mode: ToolMode::CodeMode,
            source: crate::agent::config::ToolModeSource::UserPreference,
        };
        let parent =
            ResolvedToolPolicy::for_route(current, ModelProvider::Xai, &ApiBackend::Responses)
                .unwrap();

        let child = ResolvedToolPolicy::select_for_fork_route(
            current,
            Some(parent),
            ModelProvider::Codex,
            &ApiBackend::Responses,
        )
        .unwrap();

        assert_eq!(child.resolved.mode, ToolMode::CodeMode);
        assert_eq!(
            child.transport,
            Some(CodeModeTransport::NativeCustomGrammar)
        );
    }

    #[test]
    fn fork_policy_rebinds_responses_parent_to_direct_kimi_route() {
        let parent = ResolvedToolPolicy::for_route(
            crate::agent::config::ResolvedToolMode {
                mode: ToolMode::CodeMode,
                source: crate::agent::config::ToolModeSource::UserPreference,
            },
            ModelProvider::Xai,
            &ApiBackend::Responses,
        )
        .unwrap();
        let current = crate::agent::config::ResolvedToolMode {
            mode: ToolMode::Direct,
            source: crate::agent::config::ToolModeSource::Default,
        };

        let child = ResolvedToolPolicy::select_for_fork_route(
            current,
            Some(parent),
            ModelProvider::Kimi,
            &ApiBackend::ChatCompletions,
        )
        .unwrap();

        assert_eq!(child.resolved.mode, ToolMode::Direct);
        assert_eq!(child.transport, None);
    }

    #[test]
    fn fork_policy_child_model_requirement_overrides_parent_pin() {
        let parent = ResolvedToolPolicy::for_route(
            crate::agent::config::ResolvedToolMode {
                mode: ToolMode::CodeMode,
                source: crate::agent::config::ToolModeSource::UserPreference,
            },
            ModelProvider::Xai,
            &ApiBackend::Responses,
        )
        .unwrap();
        let required = crate::agent::config::ResolvedToolMode {
            mode: ToolMode::CodeModeOnly,
            source: crate::agent::config::ToolModeSource::ModelRequirement,
        };

        let child = ResolvedToolPolicy::select_for_fork_route(
            required,
            Some(parent),
            ModelProvider::Codex,
            &ApiBackend::Responses,
        )
        .unwrap();

        assert_eq!(child.resolved, required);
        assert_eq!(
            child.transport,
            Some(CodeModeTransport::NativeCustomGrammar)
        );
    }

    #[test]
    fn exec_source_decodes_only_the_active_transport_shape() {
        let native = xai_grok_sampling_types::ToolCall::custom(
            "call-native",
            "item-native",
            "exec",
            "text('native')",
        );
        assert_eq!(
            code_mode_exec_source(&native, Some(CodeModeTransport::NativeCustomGrammar)).unwrap(),
            Some("text('native')".to_string())
        );
        assert!(code_mode_exec_source(&native, Some(CodeModeTransport::FunctionEnvelope)).is_err());

        let function = xai_grok_sampling_types::ToolCall {
            id: std::sync::Arc::from("call-function"),
            name: "exec".to_string(),
            arguments: std::sync::Arc::from(r#"{"source":"text('function')"}"#),
            thought_signature: None,
        };
        assert_eq!(
            code_mode_exec_source(&function, Some(CodeModeTransport::FunctionEnvelope)).unwrap(),
            Some("text('function')".to_string())
        );
        assert!(
            code_mode_exec_source(&function, Some(CodeModeTransport::NativeCustomGrammar)).is_err()
        );
    }

    #[test]
    fn openrouter_advertises_tool_search_only_when_the_function_surface_is_large() {
        let few = vec![tool("bash"), tool("read"), tool("grep")];
        let small = EffectiveToolSurface::build(
            few.clone(),
            &definitions(&few),
            &[],
            ToolMode::Direct,
            ModelProvider::OpenRouter,
            &ApiBackend::ChatCompletions,
            false,
        )
        .unwrap();
        assert!(
            small
                .hosted_tools
                .iter()
                .all(|tool| { !matches!(tool, HostedTool::OpenRouterToolSearch) })
        );

        let many: Vec<ToolSpec> = (0..9)
            .map(|i| tool(&format!("extra_{i}")))
            .chain([tool("bash")])
            .collect();
        let large = EffectiveToolSurface::build(
            many.clone(),
            &definitions(&many),
            &[],
            ToolMode::Direct,
            ModelProvider::OpenRouter,
            &ApiBackend::ChatCompletions,
            false,
        )
        .unwrap();
        assert!(
            large
                .hosted_tools
                .iter()
                .any(|tool| { matches!(tool, HostedTool::OpenRouterToolSearch) })
        );
        let xai = EffectiveToolSurface::build(
            many.clone(),
            &definitions(&many),
            &[],
            ToolMode::Direct,
            ModelProvider::Xai,
            &ApiBackend::Responses,
            false,
        )
        .unwrap();
        assert!(
            xai.hosted_tools
                .iter()
                .all(|tool| { !matches!(tool, HostedTool::OpenRouterToolSearch) })
        );
    }
}
