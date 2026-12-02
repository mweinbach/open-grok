//! Layer-2 stream transforms: turn raw HTTP chunk streams into
//! [`SamplingEvent`](crate::events::SamplingEvent) streams.
//!
//! Each backend has its own transform because the raw chunk types
//! differ; backend dispatch happens in M4's
//! [`actor::request_task`](crate::actor::request_task), which knows
//! the API backend from `SamplerConfig.api_backend` and calls the
//! matching `SamplingClient::conversation_stream*` method before
//! handing the result to the corresponding transform here.

pub mod chat_completions;
pub mod collect;
pub mod display_citations;
pub mod gemini_interactions;
pub mod google_ai_studio;
pub mod messages;
pub mod responses;

pub use chat_completions::{stream_chat_completions, stream_chat_completions_for_provider};
pub use collect::collect_response;
pub use gemini_interactions::{stream_gemini_interactions, stream_gemini_interactions_for_provider};
pub use google_ai_studio::{stream_google_ai_studio, stream_google_ai_studio_for_provider};
pub use messages::stream_messages;
pub use responses::{stream_responses, stream_responses_with_client_custom_tools};
