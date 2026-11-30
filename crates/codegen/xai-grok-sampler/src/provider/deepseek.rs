//! DeepSeek direct transport policy (`api.deepseek.com`).

use serde_json::Value;
use xai_grok_sampling_types::{ChatCompletionRequest, ModelProvider, ReasoningEffort};

use super::{ProviderAdapter, ResponsesRequestPolicy};

#[derive(Debug)]
pub struct DeepSeekProvider;

impl ProviderAdapter for DeepSeekProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::DeepSeek
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        for message in &mut request.messages {
            message.model_id = None;
        }
        request.service_tier = None;
    }

    fn patch_responses_request(&self, request_body: &mut Value, policy: ResponsesRequestPolicy) {
        patch_deepseek_responses_request(request_body, policy);
    }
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
    // none/low/high/max, so normalize Open Grok's broader menu explicitly.
    let effort = policy.local_effort.map(|effort| match effort {
        ReasoningEffort::None => "none",
        ReasoningEffort::Minimal | ReasoningEffort::Low => "low",
        ReasoningEffort::Medium | ReasoningEffort::High | ReasoningEffort::Xhigh => "high",
        ReasoningEffort::Max | ReasoningEffort::Ultra => "max",
    });
    if let Some(reasoning) = body.get_mut("reasoning").and_then(Value::as_object_mut) {
        reasoning.remove("summary");
        if let Some(effort) = effort {
            reasoning.insert("effort".to_owned(), Value::String(effort.to_owned()));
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::provider_adapter;
    use xai_grok_sampling_types::types::ChatRequestMessage;

    #[test]
    fn deepseek_strips_internal_message_model_ids() {
        let assistant = ChatRequestMessage::assistant("previous turn", "deepseek-v4-pro", None);
        assert!(assistant.model_id.is_some(), "constructor stamps model_id");
        let mut request = ChatCompletionRequest::new("deepseek-v4-pro", vec![assistant]);

        provider_adapter(ModelProvider::DeepSeek).sanitize_chat_request(&mut request);

        assert!(request.messages[0].model_id.is_none());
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
    }
}
