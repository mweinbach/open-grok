//! Meta Superintelligence / dev.meta.ai transport policy.

use serde_json::Value;
use xai_grok_sampling_types::ModelProvider;

use super::{ProviderAdapter, ResponsesRequestPolicy};

#[derive(Debug)]
pub struct MetaProvider;

impl ProviderAdapter for MetaProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Meta
    }

    fn patch_responses_request(&self, request_body: &mut Value, _policy: ResponsesRequestPolicy) {
        patch_meta_responses_request(request_body);
    }
}

pub(crate) fn patch_meta_responses_request(request_body: &mut Value) {
    if let Some(body) = request_body.as_object_mut() {
        body.remove("include");
        body.remove("prompt_cache_key");
        body.remove("prompt_cache_retention");
        body.remove("store");
        if let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) {
            input.retain(|item| item.get("type").and_then(Value::as_str) != Some("reasoning"));
        }
    }
    if let Some(reasoning) = request_body
        .get_mut("reasoning")
        .and_then(Value::as_object_mut)
    {
        reasoning.remove("summary");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::provider_adapter;

    #[test]
    fn meta_responses_preserves_supported_effort_and_drops_unsupported_state() {
        for effort in ["low", "medium", "high", "xhigh"] {
            let mut request = serde_json::json!({
                "input": [
                    {"type": "message", "role": "user", "content": "first question"},
                    {"type": "reasoning", "id": "reasoning_1", "summary": [{"type": "summary_text", "text": "transient"}]},
                    {"type": "message", "role": "assistant", "content": "first answer"},
                    {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{\"key\":\"value\"}"},
                    {"type": "function_call_output", "call_id": "call_1", "output": "result"},
                    {"type": "message", "role": "user", "content": "follow-up"}
                ],
                "include": ["reasoning.encrypted_content"],
                "prompt_cache_key": "must-not-send",
                "prompt_cache_retention": "24h",
                "reasoning": {"effort": effort, "summary": "concise"},
                "store": true,
            });
            provider_adapter(ModelProvider::Meta)
                .patch_responses_request(&mut request, ResponsesRequestPolicy::default());
            assert_eq!(request["reasoning"]["effort"], effort);
            assert!(request["reasoning"].get("summary").is_none());
            assert!(request.get("include").is_none());
            assert!(request.get("prompt_cache_key").is_none());
            assert!(request.get("prompt_cache_retention").is_none());
            assert!(request.get("store").is_none());
            let input = request["input"].as_array().expect("input array");
            assert_eq!(input.len(), 5);
            assert!(
                input
                    .iter()
                    .all(|item| item.get("type").and_then(Value::as_str) != Some("reasoning"))
            );
            assert_eq!(input[0]["role"], "user");
            assert_eq!(input[1]["role"], "assistant");
            assert_eq!(input[2]["type"], "function_call");
            assert_eq!(input[3]["type"], "function_call_output");
            assert_eq!(input[4]["role"], "user");
        }
    }
}
