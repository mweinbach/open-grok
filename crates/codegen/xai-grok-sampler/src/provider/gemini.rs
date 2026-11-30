//! Google Gemini API / AI Studio transport policy.

use xai_grok_sampling_types::{ChatCompletionRequest, ModelProvider, ReasoningEffort};

use super::ProviderAdapter;

/// Google Gemini API / AI Studio transport adapter (OpenAI-compatible Chat
/// Completions and native Google AI Studio REST).
#[derive(Debug)]
pub struct GeminiProvider;

impl ProviderAdapter for GeminiProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Gemini
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        request.service_tier = None;
        request.thinking = None;
        for message in &mut request.messages {
            message.model_id = None;
        }
        request.reasoning_effort = request
            .reasoning_effort
            .and_then(|effort| normalize_gemini_reasoning_effort(request.model.as_deref(), effort));
    }
}

fn gemini_rejects_minimal(model: Option<&str>) -> bool {
    matches!(model, Some("gemini-3.7-flash" | "gemini-3.1-pro-preview"))
}

pub(crate) fn normalize_gemini_reasoning_effort(
    model: Option<&str>,
    effort: ReasoningEffort,
) -> Option<ReasoningEffort> {
    match effort {
        // Gemini 3 cannot turn thinking fully off; omit so the model default applies.
        ReasoningEffort::None => None,
        ReasoningEffort::Minimal if gemini_rejects_minimal(model) => Some(ReasoningEffort::Low),
        ReasoningEffort::Xhigh | ReasoningEffort::Max | ReasoningEffort::Ultra => {
            Some(ReasoningEffort::High)
        }
        other => Some(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::provider_adapter;
    use xai_grok_sampling_types::ChatThinkingMode;
    use xai_grok_sampling_types::types::{ChatRequestMessage, ToolDefinition};

    #[test]
    fn gemini_keeps_reasoning_and_rewrites_unsupported_efforts() {
        let assistant = ChatRequestMessage::assistant("previous turn", "gemini-3.7-flash", None);
        let mut request = ChatCompletionRequest::new("gemini-3.7-flash", vec![assistant]);
        request.temperature = Some(0.7);
        request.reasoning_effort = Some(ReasoningEffort::Minimal);
        request.service_tier = Some("priority".to_owned());
        request.thinking = Some(ChatThinkingMode::enabled());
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
                .all(|message| message.model_id.is_none())
        );
        assert_eq!(request.service_tier, None);
        assert!(request.thinking.is_none());
        assert_eq!(request.reasoning_effort, Some(ReasoningEffort::Low));
        assert_eq!(request.temperature, Some(0.7));
        let wire = serde_json::to_value(&request).expect("serializes");
        assert_eq!(wire["reasoning_effort"], "low");
        assert!(wire.get("thinking").is_none());
        assert_eq!(wire["tools"][0]["function"]["name"], "lookup");

        let mut none_off =
            ChatCompletionRequest::new("gemini-3.6-flash", vec![ChatRequestMessage::user("hi")]);
        none_off.reasoning_effort = Some(ReasoningEffort::None);
        provider_adapter(ModelProvider::Gemini).sanitize_chat_request(&mut none_off);
        assert_eq!(none_off.reasoning_effort, None);

        let mut lite = ChatCompletionRequest::new(
            "gemini-3.5-flash-lite",
            vec![ChatRequestMessage::user("hi")],
        );
        lite.reasoning_effort = Some(ReasoningEffort::Minimal);
        provider_adapter(ModelProvider::Gemini).sanitize_chat_request(&mut lite);
        assert_eq!(lite.reasoning_effort, Some(ReasoningEffort::Minimal));

        let mut pro = ChatCompletionRequest::new(
            "gemini-3.1-pro-preview",
            vec![ChatRequestMessage::user("hi")],
        );
        pro.reasoning_effort = Some(ReasoningEffort::Ultra);
        provider_adapter(ModelProvider::Gemini).sanitize_chat_request(&mut pro);
        assert_eq!(pro.reasoning_effort, Some(ReasoningEffort::High));

        assert_eq!(
            normalize_gemini_reasoning_effort(Some("gemini-3.7-flash"), ReasoningEffort::Minimal),
            Some(ReasoningEffort::Low)
        );
        assert_eq!(
            normalize_gemini_reasoning_effort(Some("gemini-3.6-flash"), ReasoningEffort::Minimal),
            Some(ReasoningEffort::Minimal)
        );
    }
}
