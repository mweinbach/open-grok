//! OpenCode Go transport policy (`opencode.ai/zen/go/v1`).

use xai_grok_sampling_types::{ChatCompletionRequest, ModelProvider};

use super::ProviderAdapter;

#[derive(Debug)]
pub struct OpenCodeGoProvider;

impl ProviderAdapter for OpenCodeGoProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::OpenCodeGo
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        for message in &mut request.messages {
            message.model_id = None;
        }
        request.service_tier = None;
    }
}
