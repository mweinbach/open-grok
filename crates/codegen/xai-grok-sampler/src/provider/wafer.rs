//! Wafer AI transport policy.

use xai_grok_sampling_types::{ChatCompletionRequest, ModelProvider};

use super::ProviderAdapter;

/// Wafer AI is an OpenAI-compatible Chat Completions provider.
#[derive(Debug)]
pub struct WaferProvider;

impl ProviderAdapter for WaferProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Wafer
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        request.reasoning_effort = None;
        request.service_tier = None;
        for message in &mut request.messages {
            message.model_id = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::provider_adapter;
    use xai_grok_sampling_types::ReasoningEffort;
    use xai_grok_sampling_types::types::{ChatRequestMessage, ToolDefinition};

    #[test]
    fn wafer_sanitizes_internal_message_metadata_and_keeps_function_tools() {
        let assistant = ChatRequestMessage::assistant("previous turn", "wafer-model", None);
        let mut request = ChatCompletionRequest::new("wafer-model", vec![assistant]);
        request.temperature = Some(0.7);
        request.top_p = Some(0.95);
        request.reasoning_effort = Some(ReasoningEffort::High);
        request.service_tier = Some("priority".to_owned());
        request.tools = Some(vec![ToolDefinition::function(
            "lookup",
            Some("Look up a value"),
            serde_json::json!({
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"]
            }),
        )]);

        provider_adapter(ModelProvider::Wafer).sanitize_chat_request(&mut request);

        assert!(
            request
                .messages
                .iter()
                .all(|message| message.model_id.is_none())
        );
        assert_eq!(request.temperature, Some(0.7));
        assert_eq!(request.top_p, Some(0.95));
        assert_eq!(request.reasoning_effort, None);
        assert_eq!(request.service_tier, None);
        let wire = serde_json::to_value(&request).expect("serializes");
        assert!(wire["messages"][0].get("model_id").is_none());
        assert_eq!(wire["tools"][0]["type"], "function");
        assert_eq!(wire["tools"][0]["function"]["name"], "lookup");
    }
}
