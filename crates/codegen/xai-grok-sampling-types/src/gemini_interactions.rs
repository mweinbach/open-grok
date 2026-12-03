//! Google Gemini Interactions API (`POST /v1/interactions` and `/v1beta/interactions`) wire types.
//!
//! Matches the GA Gemini Interactions API (`v1`) steps schema, including
//! stateless `Step` history replay, native multimodal `image` / `document`
//! content blocks in both `user_input` and `function_result`, first-class
//! `thought` steps with encrypted signatures, and step-based SSE streaming events.

use serde::{Deserialize, Serialize};

// ============================================================================
// Request Types
// ============================================================================

/// `POST /{api_version}/interactions` request body for model interactions.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct CreateInteractionRequest {
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_instruction: Option<String>,
    pub input: InteractionInput,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<InteractionTool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generation_config: Option<GenerationConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_interaction_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub background: Option<bool>,
}

/// Polymorphic `input` accepted by `POST /{api_version}/interactions`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum InteractionInput {
    Text(String),
    Steps(Vec<Step>),
}

impl Default for InteractionInput {
    fn default() -> Self {
        Self::Steps(Vec::new())
    }
}

/// A single chronological step in an interaction timeline.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Step {
    UserInput {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        content: Vec<InteractionContent>,
    },
    ModelOutput {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        content: Vec<InteractionContent>,
    },
    Thought {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summary: Option<Vec<InteractionContent>>,
    },
    FunctionCall {
        #[serde(default)]
        id: String,
        #[serde(default)]
        name: String,
        #[serde(default)]
        arguments: serde_json::Value,
        /// Thought signature attached to the call itself, as Gemini does for
        /// `functionCall` parts when no separate signed `thought` step carries
        /// it. Read from responses so it is never dropped; requests replay it
        /// as a preceding `thought` step and leave this unset.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    FunctionResult {
        call_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        result: FunctionResultValue,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        is_error: Option<bool>,
    },
    /// Forward-compatible catch-all for server-side tool steps (e.g.
    /// `google_search_call`, `url_context_result`) or future step kinds.
    #[serde(other)]
    Unknown,
}

/// Multimodal content item inside `user_input`, `model_output`, `thought.summary`,
/// and `function_result.result`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum InteractionContent {
    Text {
        #[serde(default)]
        text: String,
    },
    Image {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        data: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        uri: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mime_type: Option<String>,
    },
    Document {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        data: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        uri: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mime_type: Option<String>,
    },
    Audio {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        data: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        uri: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mime_type: Option<String>,
    },
    Video {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        data: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        uri: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mime_type: Option<String>,
    },
    #[serde(other)]
    Unknown,
}

impl InteractionContent {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    pub fn image_data(mime_type: impl Into<String>, data: impl Into<String>) -> Self {
        Self::Image {
            data: Some(data.into()),
            uri: None,
            mime_type: Some(mime_type.into()),
        }
    }

    pub fn image_uri(uri: impl Into<String>, mime_type: Option<String>) -> Self {
        Self::Image {
            data: None,
            uri: Some(uri.into()),
            mime_type,
        }
    }

    pub fn document_data(mime_type: impl Into<String>, data: impl Into<String>) -> Self {
        Self::Document {
            data: Some(data.into()),
            uri: None,
            mime_type: Some(mime_type.into()),
        }
    }

    pub fn document_uri(uri: impl Into<String>, mime_type: Option<String>) -> Self {
        Self::Document {
            data: None,
            uri: Some(uri.into()),
            mime_type,
        }
    }

    pub fn audio_data(mime_type: impl Into<String>, data: impl Into<String>) -> Self {
        Self::Audio {
            data: Some(data.into()),
            uri: None,
            mime_type: Some(mime_type.into()),
        }
    }

    pub fn audio_uri(uri: impl Into<String>, mime_type: Option<String>) -> Self {
        Self::Audio {
            data: None,
            uri: Some(uri.into()),
            mime_type,
        }
    }

    pub fn video_data(mime_type: impl Into<String>, data: impl Into<String>) -> Self {
        Self::Video {
            data: Some(data.into()),
            uri: None,
            mime_type: Some(mime_type.into()),
        }
    }

    pub fn video_uri(uri: impl Into<String>, mime_type: Option<String>) -> Self {
        Self::Video {
            data: None,
            uri: Some(uri.into()),
            mime_type,
        }
    }

    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text { text } => Some(text.as_str()),
            _ => None,
        }
    }
}

/// Payload carried by [`Step::FunctionResult`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum FunctionResultValue {
    Parts(Vec<InteractionContent>),
    Text(String),
    Json(serde_json::Value),
}

/// Tool declaration for the Interactions API.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum InteractionTool {
    Function {
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        parameters: Option<serde_json::Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        defer_loading: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        short_description: Option<String>,
    },
    GoogleSearch {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        search_types: Option<Vec<String>>,
    },
    UrlContext {},
}

/// Generation parameters for Interactions API model requests.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct GenerationConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<InteractionToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_level: Option<ThinkingLevel>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_summaries: Option<ThinkingSummaries>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
}

/// Tool choice mode enum for `generation_config.tool_choice`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoiceMode {
    Auto,
    Any,
    None,
    Validated,
}

/// Restricted tool allowlist for `generation_config.tool_choice`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AllowedTools {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<ToolChoiceMode>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<String>,
}

/// Structured tool choice wrapper (`{"allowed_tools": ...}`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolChoiceConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed_tools: Option<AllowedTools>,
}

/// Polymorphic `generation_config.tool_choice` value.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum InteractionToolChoice {
    Mode(ToolChoiceMode),
    Config(ToolChoiceConfig),
}

/// Thinking effort level supported by Interactions API models.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingLevel {
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
}

/// Whether thought summaries are emitted alongside `thought` steps.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingSummaries {
    Auto,
    None,
}

/// Top-level `response_format` for structured JSON output.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    Text {
        #[serde(skip_serializing_if = "Option::is_none")]
        mime_type: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        schema: Option<serde_json::Value>,
    },
}

// ============================================================================
// Response & Streaming Types
// ============================================================================

/// Lifecycle status of an Interaction.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum InteractionStatus {
    InProgress,
    RequiresAction,
    Completed,
    Failed,
    Cancelled,
    Incomplete,
    BudgetExceeded,
    RequiresContinuation,
    #[serde(other)]
    Unknown,
}

/// Token usage statistics returned by an Interaction or SSE completion event.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct InteractionUsage {
    #[serde(default)]
    pub total_input_tokens: Option<u32>,
    #[serde(default)]
    pub initial_input_tokens: Option<u32>,
    #[serde(default)]
    pub total_cached_tokens: Option<u32>,
    #[serde(default)]
    pub total_output_tokens: Option<u32>,
    #[serde(default)]
    pub total_tool_use_tokens: Option<u32>,
    #[serde(default)]
    pub total_thought_tokens: Option<u32>,
    #[serde(default)]
    pub total_tokens: Option<u32>,
}

/// Error object emitted inside an Interaction or SSE `error` event.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct InteractionError {
    #[serde(default)]
    pub code: Option<String>,
    #[serde(default)]
    pub message: Option<String>,
}

/// Full non-streaming Interaction response resource.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Interaction {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub status: Option<InteractionStatus>,
    #[serde(default)]
    pub steps: Vec<Step>,
    #[serde(default)]
    pub usage: Option<InteractionUsage>,
    #[serde(default)]
    pub errors: Vec<InteractionError>,
}

/// Partial Interaction metadata carried by `interaction.created` and
/// `interaction.completed` SSE events.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct PartialInteraction {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub status: Option<InteractionStatus>,
    #[serde(default)]
    pub usage: Option<InteractionUsage>,
}

/// Incremental delta payload inside a `step.delta` SSE event.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StepDeltaData {
    Text {
        #[serde(default)]
        text: String,
    },
    ArgumentsDelta {
        #[serde(default)]
        arguments: String,
    },
    ThoughtSummary {
        #[serde(default)]
        content: Option<InteractionContent>,
    },
    ThoughtSignature {
        #[serde(default)]
        signature: String,
    },
    #[serde(other)]
    Unknown,
}

/// Server-sent event payload emitted by `POST /{api_version}/interactions`
/// when `stream: true`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "event_type")]
pub enum InteractionSseEvent {
    #[serde(rename = "interaction.created")]
    InteractionCreated {
        interaction: PartialInteraction,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_id: Option<String>,
    },
    #[serde(rename = "interaction.status_update")]
    InteractionStatusUpdate {
        #[serde(default)]
        interaction_id: Option<String>,
        status: InteractionStatus,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        usage: Option<InteractionUsage>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_id: Option<String>,
    },
    #[serde(rename = "step.start")]
    StepStart {
        index: u32,
        step: Step,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_id: Option<String>,
    },
    #[serde(rename = "step.delta")]
    StepDelta {
        index: u32,
        delta: StepDeltaData,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_id: Option<String>,
    },
    #[serde(rename = "step.stop")]
    StepStop {
        index: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        usage: Option<InteractionUsage>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        step_usage: Option<InteractionUsage>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_id: Option<String>,
    },
    #[serde(rename = "interaction.completed")]
    InteractionCompleted {
        interaction: PartialInteraction,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_id: Option<String>,
    },
    #[serde(rename = "error")]
    Error {
        #[serde(default)]
        error: Option<InteractionError>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_id: Option<String>,
    },
    #[serde(other)]
    Unknown,
}
