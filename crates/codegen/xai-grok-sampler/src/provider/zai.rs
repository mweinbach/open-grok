//! Z AI (Zhipu GLM) transport policy.

use xai_grok_sampling_types::{ChatCompletionRequest, ChatThinkingMode, ModelProvider};

use super::ProviderAdapter;

/// Z AI is an OpenAI-compatible Chat Completions provider (GLM models).
/// Unlike Wafer, Z AI keeps `reasoning_effort` so callers can drive its
/// "thinking mode", and a requested effort turns on the explicit `thinking`
/// object Z AI expects alongside it; it still drops Grok-internal
/// `service_tier` and per-message `model_id` metadata.
#[derive(Debug)]
pub struct ZaiProvider;

impl ProviderAdapter for ZaiProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Zai
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        request.service_tier = None;
        for message in &mut request.messages {
            message.model_id = None;
        }
        // Z AI gates GLM thinking with an explicit `thinking` object; a
        // requested reasoning_effort implies thinking enabled.
        request.thinking = request
            .reasoning_effort
            .is_some()
            .then(ChatThinkingMode::enabled);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::provider_adapter;
    use xai_grok_sampling_types::ReasoningEffort;
    use xai_grok_sampling_types::types::{ChatRequestMessage, ToolDefinition};

    #[test]
    fn zai_sanitizes_internal_metadata_but_keeps_reasoning_and_function_tools() {
        let assistant = ChatRequestMessage::assistant("previous turn", "glm-5.2", None);
        let mut request = ChatCompletionRequest::new("glm-5.2", vec![assistant]);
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

        provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut request);

        assert!(
            request
                .messages
                .iter()
                .all(|message| message.model_id.is_none())
        );
        assert_eq!(request.service_tier, None);
        assert_eq!(request.reasoning_effort, Some(ReasoningEffort::High));
        assert_eq!(
            request.thinking,
            Some(xai_grok_sampling_types::ChatThinkingMode::enabled())
        );
        assert_eq!(request.temperature, Some(0.7));
        assert_eq!(request.top_p, Some(0.95));
        let wire = serde_json::to_value(&request).expect("serializes");
        assert!(wire["messages"][0].get("model_id").is_none());
        assert_eq!(wire["reasoning_effort"], "high");
        assert_eq!(
            wire["thinking"],
            serde_json::json!({"type": "enabled", "clear_thinking": false})
        );
        assert_eq!(wire["tools"][0]["type"], "function");
        assert_eq!(wire["tools"][0]["function"]["name"], "lookup");
    }

    #[test]
    fn zai_thinking_follows_reasoning_effort() {
        let mut request =
            ChatCompletionRequest::new("glm-5.2", vec![ChatRequestMessage::user("hi")]);
        provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut request);
        let wire = serde_json::to_value(&request).expect("serializes");
        assert!(wire.get("thinking").is_none());
        assert!(wire.get("reasoning_effort").is_none());

        request.reasoning_effort = Some(ReasoningEffort::Max);
        provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut request);
        let wire = serde_json::to_value(&request).expect("serializes");
        assert_eq!(wire["reasoning_effort"], "max");
        assert_eq!(
            wire["thinking"],
            serde_json::json!({"type": "enabled", "clear_thinking": false})
        );
    }
}
