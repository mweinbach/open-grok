//! Fireworks AI transport policy.

use serde_json::Value;
use xai_grok_sampling_types::{ChatCompletionRequest, ModelProvider};

use super::ProviderAdapter;

/// Fireworks AI is an OpenAI-compatible Chat Completions provider.
#[derive(Debug)]
pub struct FireworksProvider;

impl ProviderAdapter for FireworksProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Fireworks
    }

    fn default_max_concurrent_requests(&self) -> Option<usize> {
        Some(2)
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        request.reasoning_effort = None;
        // Fireworks validates the chat schema strictly and rejects the whole
        // request with 400 "Extra inputs are not permitted" when a replayed
        // assistant message still carries Open Grok's internal per-message
        // `model_id` attribution.
        for message in &mut request.messages {
            message.model_id = None;
        }
        if let Some(tools) = &mut request.tools {
            for tool in tools {
                normalize_fireworks_schema(&mut tool.function.parameters);
            }
        }
    }
}

pub(crate) fn normalize_fireworks_schema(schema: &mut Value) {
    match schema {
        Value::Bool(true) => {
            *schema = fireworks_unconstrained_schema();
        }
        Value::Array(items) => {
            for item in items {
                normalize_fireworks_schema(item);
            }
        }
        Value::Object(object) => {
            for keyword in [
                "additionalProperties",
                "contains",
                "else",
                "if",
                "items",
                "not",
                "propertyNames",
                "then",
                "unevaluatedItems",
                "unevaluatedProperties",
            ] {
                if let Some(child) = object.get_mut(keyword) {
                    normalize_fireworks_schema(child);
                }
            }
            for keyword in ["allOf", "anyOf", "oneOf", "prefixItems"] {
                if let Some(Value::Array(children)) = object.get_mut(keyword) {
                    for child in children {
                        normalize_fireworks_schema(child);
                    }
                }
            }
            for keyword in [
                "$defs",
                "definitions",
                "dependentSchemas",
                "patternProperties",
                "properties",
            ] {
                if let Some(Value::Object(children)) = object.get_mut(keyword) {
                    for child in children.values_mut() {
                        normalize_fireworks_schema(child);
                    }
                }
            }

            if object.keys().all(|key| is_schema_annotation(key)) {
                object.insert(
                    "anyOf".to_owned(),
                    fireworks_unconstrained_schema()["anyOf"].clone(),
                );
            }
        }
        _ => {}
    }
}

fn is_schema_annotation(keyword: &str) -> bool {
    matches!(
        keyword,
        "$anchor"
            | "$comment"
            | "$id"
            | "$schema"
            | "default"
            | "deprecated"
            | "description"
            | "examples"
            | "readOnly"
            | "title"
            | "writeOnly"
    )
}

fn fireworks_unconstrained_schema() -> Value {
    serde_json::json!({
        "anyOf": [
            {"type": "null"},
            {"type": "boolean"},
            {"type": "integer"},
            {"type": "number"},
            {"type": "string"},
            {"type": "array"},
            {"type": "object"}
        ]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::provider_adapter;
    use xai_grok_sampling_types::ReasoningEffort;
    use xai_grok_sampling_types::types::{ChatRequestMessage, ToolDefinition};

    #[test]
    fn fireworks_forwards_standard_sampling_parameters_unchanged() {
        let mut request =
            ChatCompletionRequest::new("accounts/fireworks/models/glm-5p2", Vec::new());
        request.temperature = Some(0.7);
        request.top_p = Some(0.95);
        request.reasoning_effort = Some(ReasoningEffort::High);
        request.service_tier = Some("priority".to_owned());
        provider_adapter(ModelProvider::Fireworks).sanitize_chat_request(&mut request);
        assert_eq!(request.temperature, Some(0.7));
        assert_eq!(request.top_p, Some(0.95));
        assert_eq!(request.reasoning_effort, None);
        assert_eq!(request.service_tier.as_deref(), Some("priority"));
    }

    #[test]
    fn fireworks_expands_annotation_only_tool_schemas() {
        let mut request =
            ChatCompletionRequest::new("accounts/fireworks/models/glm-5p2", Vec::new()).with_tools(
                vec![ToolDefinition::function(
                    "workflow",
                    Some("Launch a workflow"),
                    serde_json::json!({
                        "type": "object",
                        "properties": {
                            "args": {
                                "description": "JSON value bound to the script's args global.",
                                "default": null
                            },
                            "name": {"type": "string"}
                        }
                    }),
                )],
            );

        provider_adapter(ModelProvider::Fireworks).sanitize_chat_request(&mut request);

        let parameters = &request.tools.as_ref().unwrap()[0].function.parameters;
        let args = &parameters["properties"]["args"];
        assert_eq!(args["default"], Value::Null);
        assert_eq!(
            args["description"],
            "JSON value bound to the script's args global."
        );
        assert_eq!(args["anyOf"].as_array().unwrap().len(), 7);
        assert_eq!(parameters["properties"]["name"]["type"], "string");
    }

    #[test]
    fn fireworks_strips_internal_model_id_from_replayed_messages() {
        let assistant = ChatRequestMessage::assistant(
            "previous turn",
            "accounts/fireworks/models/glm-5p2",
            None,
        );
        assert!(assistant.model_id.is_some(), "constructor stamps model_id");
        let mut request = ChatCompletionRequest::new(
            "accounts/fireworks/models/glm-5p2",
            vec![
                ChatRequestMessage::system("s"),
                ChatRequestMessage::user("u"),
                assistant,
                ChatRequestMessage::user("follow-up"),
            ],
        );

        provider_adapter(ModelProvider::Fireworks).sanitize_chat_request(&mut request);

        assert!(request.messages.iter().all(|m| m.model_id.is_none()));
        let wire = serde_json::to_string(&request).expect("serializes");
        assert!(
            !wire.contains("model_id"),
            "Fireworks rejects extra per-message fields with 400: {wire}"
        );
    }
}
