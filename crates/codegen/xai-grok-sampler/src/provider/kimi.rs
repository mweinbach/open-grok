//! Kimi Platform and Kimi Code transport policy.

use xai_grok_sampling_types::{ChatCompletionRequest, ModelProvider};

use super::ProviderAdapter;

#[derive(Debug)]
pub struct KimiProvider;

impl ProviderAdapter for KimiProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Kimi
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        // Kimi's coding models own their sampling policy. Moonshot documents
        // temperature/top_p as fixed for this lane, so do not forward either
        // user or global defaults. Penalty tuning is likewise provider-owned
        // for the coding models.
        request.temperature = None;
        request.top_p = None;
        request.frequency_penalty = None;
        request.presence_penalty = None;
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

    #[test]
    fn kimi_omits_sampling_parameters_owned_by_the_model() {
        let mut request = ChatCompletionRequest::new("kimi-k3", Vec::new());
        request.temperature = Some(0.7);
        request.top_p = Some(0.95);
        request.frequency_penalty = Some(0.2);
        request.presence_penalty = Some(0.3);
        provider_adapter(ModelProvider::Kimi).sanitize_chat_request(&mut request);
        assert_eq!(request.temperature, None);
        assert_eq!(request.top_p, None);
        assert_eq!(request.frequency_penalty, None);
        assert_eq!(request.presence_penalty, None);
    }
}
