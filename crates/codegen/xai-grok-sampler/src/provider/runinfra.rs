//! RunInfra transport policy.

use xai_grok_sampling_types::{ChatCompletionRequest, ModelProvider, ReasoningEffort};

use super::ProviderAdapter;

/// RunInfra is an OpenAI-compatible Chat Completions provider. It keeps
/// `reasoning_effort` (hosted models reason by default) and remaps DeepSeek
/// V4 Flash's high/xhigh/max values to the `max` token the gateway honors.
/// It still drops Grok-internal `service_tier` and per-message `model_id`.
#[derive(Debug)]
pub struct RuninfraProvider;

impl ProviderAdapter for RuninfraProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Runinfra
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        request.service_tier = None;
        for message in &mut request.messages {
            message.model_id = None;
        }
        if request.model.as_deref() == Some("deepseek-v4-flash")
            && let Some(effort) = request.reasoning_effort
        {
            request.reasoning_effort = Some(normalize_runinfra_deepseek_v4_flash_effort(effort));
        }
    }
}

pub(crate) fn normalize_runinfra_deepseek_v4_flash_effort(
    effort: ReasoningEffort,
) -> ReasoningEffort {
    match effort {
        ReasoningEffort::High
        | ReasoningEffort::Xhigh
        | ReasoningEffort::Max
        | ReasoningEffort::Ultra => ReasoningEffort::Max,
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::provider_adapter;
    use xai_grok_sampling_types::types::{ChatRequestMessage, ToolDefinition};

    #[test]
    fn runinfra_keeps_reasoning_and_rewrites_deepseek_v4_flash_effort() {
        let assistant = ChatRequestMessage::assistant("previous turn", "deepseek-v4-flash", None);
        let mut request = ChatCompletionRequest::new("deepseek-v4-flash", vec![assistant]);
        request.temperature = Some(0.7);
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

        provider_adapter(ModelProvider::Runinfra).sanitize_chat_request(&mut request);

        assert!(
            request
                .messages
                .iter()
                .all(|message| message.model_id.is_none())
        );
        assert_eq!(request.service_tier, None);
        assert_eq!(request.reasoning_effort, Some(ReasoningEffort::Max));
        assert!(request.thinking.is_none());
        assert_eq!(request.temperature, Some(0.7));
        let wire = serde_json::to_value(&request).expect("serializes");
        assert_eq!(wire["reasoning_effort"], "max");
        assert!(wire.get("thinking").is_none());
        assert_eq!(wire["tools"][0]["function"]["name"], "lookup");

        let mut other =
            ChatCompletionRequest::new("qwen3-8-27b", vec![ChatRequestMessage::user("hi")]);
        other.reasoning_effort = Some(ReasoningEffort::High);
        provider_adapter(ModelProvider::Runinfra).sanitize_chat_request(&mut other);
        assert_eq!(other.reasoning_effort, Some(ReasoningEffort::High));
        assert_eq!(
            normalize_runinfra_deepseek_v4_flash_effort(ReasoningEffort::None),
            ReasoningEffort::None
        );
        assert_eq!(
            normalize_runinfra_deepseek_v4_flash_effort(ReasoningEffort::Xhigh),
            ReasoningEffort::Max
        );
    }
}
