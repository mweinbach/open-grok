use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::borrow::Cow;
use std::num::NonZeroU64;

mod model_notice;

pub use self::model_notice::{
    MODEL_NOTICE_META_KEY, ModelNotice, ModelNoticeSeverity, parse_model_notice_meta,
};

// ============================================================================
// TraceContext — cloneable, type-erased context for request tracing
// ============================================================================

/// Object-safe trait for opaque tracing context attached to requests.
///
/// `Clone` is not object-safe, so we use a `clone_box` method instead.
/// Any concrete type that is `Clone + Send + Sync + Debug + 'static` gets a
/// blanket impl, so callers just do:
///
/// ```ignore
/// request.trace = Some(Box::new(my_concrete_trace));
/// ```
pub trait TraceContext: std::any::Any + Send + Sync + std::fmt::Debug {
    /// Clone this trace context into a new `Box`.
    fn clone_box(&self) -> Box<dyn TraceContext>;

    /// Upcast to `&dyn Any` for downcasting back to the concrete type.
    fn as_any(&self) -> &dyn std::any::Any;
}

/// Blanket impl: any `T: Clone + Send + Sync + Debug + 'static` is a `TraceContext`.
impl<T> TraceContext for T
where
    T: Clone + Send + Sync + std::fmt::Debug + 'static,
{
    fn clone_box(&self) -> Box<dyn TraceContext> {
        Box::new(self.clone())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Clone for Box<dyn TraceContext> {
    fn clone(&self) -> Self {
        // Explicitly dereference to `&dyn TraceContext` so `clone_box()` dispatches
        // through the vtable to the concrete type's implementation.
        //
        // Without this, `self.clone_box()` resolves via auto-deref to
        // `<Box<dyn TraceContext> as TraceContext>::clone_box()` (from the blanket impl),
        // which calls `self.clone()` → `self.clone_box()` → infinite recursion.
        let inner: &dyn TraceContext = &**self;
        inner.clone_box()
    }
}

/// Deserialize a field that may be `null` as the default value.
/// This is useful for fields like `Vec<T>` where `null` should become `vec![]`.
fn deserialize_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(|opt| opt.unwrap_or_default())
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ChatCompletionRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub messages: Vec<ChatRequestMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Modern OpenAI / Kimi / Meta token-cap field (required by o-series / GPT-5+ / GPT-6+).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ToolDefinition>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search_parameters: Option<SearchParameters>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<crate::rs::ResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    /// OpenRouter nested reasoning control. Mutually exclusive with
    /// top-level `reasoning_effort` on that gateway.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ChatReasoningConfig>,
    /// Z AI GLM "thinking mode" switch; unset for every other provider.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<ChatThinkingMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    /// Sticky prompt-cache routing key (xAI, Kimi, Fireworks, RunInfra, Meta, opt-in OpenAI).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
    /// Extended prompt-cache retention (`"in_memory"` | `"24h"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_retention: Option<String>,
    /// Structured prompt-cache options (e.g. Kimi `{"mode":"implicit","ttl":"5m"|"1h"}`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_options: Option<serde_json::Value>,
    /// Top-level prompt-cache breakpoint (OpenRouter automatic caching).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<crate::messages::CacheControl>,
    /// OpenRouter sticky-routing session id (<=256 chars).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Fireworks reasoning history mode (`"disabled"` | `"interleaved"` | `"preserved"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_history: Option<String>,
    /// Fireworks context overflow behavior (`"error"` vs `"truncate"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length_exceeded_behavior: Option<String>,
    /// Parallel tool-call opt-in/out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    /// Z AI GLM incremental tool-call streaming flag (`tool_stream: true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_stream: Option<bool>,
    /// OpenRouter plugins array (e.g. disabling `context-compression` / enabling `web`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plugins: Option<Vec<serde_json::Value>>,
    /// OpenRouter provider routing preferences (e.g. `{"require_parameters": true}`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<serde_json::Value>,

    /// custom headers
    #[serde(skip)]
    pub x_grok_conv_id: Option<String>,
    #[serde(skip)]
    pub x_grok_req_id: Option<String>,
    #[serde(skip)]
    pub x_grok_session_id: Option<String>,
    #[serde(skip)]
    pub x_grok_turn_idx: Option<String>,
    #[serde(skip)]
    pub x_grok_transient_retry: Option<String>,
    #[serde(skip)]
    pub x_grok_agent_id: Option<String>,
    #[serde(skip)]
    pub x_grok_deployment_id: Option<String>,
    #[serde(skip)]
    pub x_grok_user_id: Option<String>,
    /// Prompt-cache session affinity override (verbatim forks inherit parent's).
    #[serde(skip)]
    pub x_grok_cache_affinity_id: Option<String>,
    /// Parent session ID for subagent/side-call prefix cache affinity (`x-parent-session-id`).
    #[serde(skip)]
    pub x_grok_parent_session_id: Option<String>,

    /// Optional opaque tracing context (e.g., where to persist the finalized request payload).
    /// This is intentionally not serialized or deserialized.
    /// Consumers downcast via `trace.as_ref().unwrap().as_any().downcast_ref::<T>()`.
    #[serde(skip)]
    pub trace: Option<Box<dyn TraceContext>>,
}

impl ChatCompletionRequest {
    pub fn new(model: impl Into<String>, messages: Vec<ChatRequestMessage>) -> Self {
        Self {
            model: Some(model.into()),
            messages,
            temperature: None,
            max_tokens: None,
            max_completion_tokens: None,
            top_p: None,
            frequency_penalty: None,
            presence_penalty: None,
            user: None,
            tools: None,
            tool_choice: None,
            search_parameters: None,
            response_format: None,
            reasoning_effort: None,
            reasoning: None,
            thinking: None,
            service_tier: None,
            prompt_cache_key: None,
            prompt_cache_retention: None,
            prompt_cache_options: None,
            cache_control: None,
            session_id: None,
            reasoning_history: None,
            context_length_exceeded_behavior: None,
            parallel_tool_calls: None,
            tool_stream: None,
            plugins: None,
            provider: None,
            x_grok_conv_id: None,
            x_grok_req_id: None,
            x_grok_session_id: None,
            x_grok_turn_idx: None,
            x_grok_transient_retry: None,
            x_grok_agent_id: None,
            x_grok_deployment_id: None,
            x_grok_user_id: None,
            x_grok_cache_affinity_id: None,
            x_grok_parent_session_id: None,
            trace: None,
        }
    }

    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = Some(tools);
        self
    }

    pub fn with_tool_choice(mut self, tool_choice: ToolChoice) -> Self {
        self.tool_choice = Some(tool_choice);
        self
    }

    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
pub struct ImageUrl {
    pub url: String,
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[serde(tag = "type")]
pub enum ChatContentBlock {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "image_url")]
    ImageUrl { image_url: ImageUrl },
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Blocks(Vec<ChatContentBlock>),
}

impl MessageContent {
    pub fn blocks(&self) -> Vec<ChatContentBlock> {
        match self {
            MessageContent::Blocks(blocks) => blocks.clone(),
            MessageContent::Text(text) => vec![ChatContentBlock::Text { text: text.clone() }],
        }
    }
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ChatRequestMessage {
    pub role: Role,
    pub content: MessageContent,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCallRequest>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// The model used for this message (typically set on assistant responses)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    /// The reasoning/thinking content from the model (for models that support extended thinking)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// OpenRouter's assistant-message thinking field. Unset for other
    /// Chat Completions providers, which keep `reasoning_content`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    /// OpenRouter structured `reasoning_details` replay array (preserves
    /// signatures, encrypted blocks, and Gemini thought signatures through
    /// OpenRouter). Cleared for all non-OpenRouter providers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_details: Option<Vec<serde_json::Value>>,
}

impl ChatRequestMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: MessageContent::Text(content.into()),
            name: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            model_id: None,
            reasoning_content: None,
            reasoning: None,
            reasoning_details: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: MessageContent::Text(content.into()),
            name: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            model_id: None,
            reasoning_content: None,
            reasoning: None,
            reasoning_details: None,
        }
    }

    pub fn assistant(
        content: impl Into<String>,
        model_id: impl Into<String>,
        reasoning_content: Option<String>,
    ) -> Self {
        Self {
            role: Role::Assistant,
            content: MessageContent::Text(content.into()),
            name: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            model_id: Some(model_id.into()),
            reasoning_content,
            reasoning: None,
            reasoning_details: None,
        }
    }

    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: MessageContent::Text(content.into()),
            name: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
            model_id: None,
            reasoning_content: None,
            reasoning: None,
            reasoning_details: None,
        }
    }

    /// Extract text content from the message content blocks
    pub fn text_content(&self) -> String {
        self.content
            .blocks()
            .iter()
            .filter_map(|block| match block {
                ChatContentBlock::Text { text } => Some(text.clone()),
                ChatContentBlock::ImageUrl { .. } => None,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

#[derive(Debug, Serialize, Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Serialize, Deserialize, Clone, Copy)]
#[serde(rename_all = "lowercase")]
pub enum ToolType {
    Function,
}

// Re-export ToolDefinition and FunctionTool from xai-grok-tools.
// The canonical definitions now live there; this re-export keeps
// all existing `crate::sampling::types::ToolDefinition` imports working.
pub use xai_grok_tools::types::definition::{FunctionTool, ToolDefinition};

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(untagged)]
pub enum ToolChoice {
    Preset(String),
    Function {
        #[serde(rename = "type")]
        kind: ToolType,
        function: ToolChoiceFunction,
    },
}

impl ToolChoice {
    pub fn auto() -> Self {
        Self::Preset("auto".to_string())
    }

    pub fn none() -> Self {
        Self::Preset("none".to_string())
    }

    pub fn required() -> Self {
        Self::Preset("required".to_string())
    }

    pub fn function(name: impl Into<String>) -> Self {
        Self::Function {
            kind: ToolType::Function,
            function: ToolChoiceFunction { name: name.into() },
        }
    }
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ToolChoiceFunction {
    pub name: String,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ToolCallRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type")]
    pub kind: ToolType,
    pub function: ToolCallFunction,
    /// Provider-specific tool-call metadata (e.g. Gemini OpenAI-compat
    /// `extra_content.google.thought_signature`). Stripped for all other providers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_content: Option<serde_json::Value>,
}

impl ToolCallRequest {
    pub fn function(name: impl Into<String>, arguments: impl Into<String>) -> Self {
        Self {
            id: None,
            kind: ToolType::Function,
            function: ToolCallFunction::new(name, arguments),
            extra_content: None,
        }
    }

    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    pub fn with_extra_content(mut self, extra_content: serde_json::Value) -> Self {
        self.extra_content = Some(extra_content);
        self
    }
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub citations: Option<Vec<String>>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatResponseMessage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<FinishReason>,
}

#[derive(Debug, Serialize, Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    ContentFilter,
    FunctionCall,
    /// OpenRouter mid-stream / terminal error finish reason.
    Error,
    /// Z AI safety / sensitive content finish reason.
    Sensitive,
    /// Z AI / Anthropic-compat context-window overflow finish reason.
    ModelContextWindowExceeded,
    /// Z AI upstream network drop finish reason.
    NetworkError,
    /// DeepSeek resource exhaustion finish reason.
    InsufficientSystemResource,
    /// DeepSeek server-aborted generation finish reason.
    Aborted,
    /// Forward-compatible catch-all for any future provider finish reason.
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(from = "ChatResponseMessageWire")]
pub struct ChatResponseMessage {
    pub role: Role,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasoning_details: Vec<OpenRouterReasoningDetail>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCallResponse>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub citations: Option<Vec<String>>,
}

// Gateways can emit both names, including `reasoning_content: null` beside
// `reasoning`. A serde alias treats that as a duplicate field and rejects the
// entire response. Decode independently and apply the same nonempty-field
// precedence used by ChatChunkDelta::reasoning_text.
#[derive(Deserialize)]
struct ChatResponseMessageWire {
    role: Role,
    content: Option<String>,
    reasoning_content: Option<String>,
    reasoning: Option<String>,
    #[serde(default)]
    reasoning_details: Vec<OpenRouterReasoningDetail>,
    #[serde(default)]
    tool_calls: Vec<ToolCallResponse>,
    tool_call_id: Option<String>,
    citations: Option<Vec<String>>,
}

impl From<ChatResponseMessageWire> for ChatResponseMessage {
    fn from(message: ChatResponseMessageWire) -> Self {
        Self {
            role: message.role,
            content: message.content,
            reasoning_content: message
                .reasoning_content
                .filter(|text| !text.is_empty())
                .or(message.reasoning),
            reasoning_details: message.reasoning_details,
            tool_calls: message.tool_calls,
            tool_call_id: message.tool_call_id,
            citations: message.citations,
        }
    }
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ToolCallResponse {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

impl ToolCallFunction {
    pub fn new(name: impl Into<String>, arguments: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            arguments: arguments.into(),
        }
    }
}

/// RunInfra-specific usage block (`usage.runinfra`).
#[derive(Debug, Serialize, Deserialize, Clone, Default)]
pub struct RuninfraUsage {
    #[serde(default)]
    pub cost_microcents: Option<i64>,
    #[serde(default)]
    pub cached_input_tokens: Option<u32>,
}

/// RunInfra-specific choice status block (`choices[].runinfra`).
/// Accepts either a plain status string or an object `{"code": "..."}`.
#[derive(Debug, Serialize, Deserialize, Clone, Default)]
pub struct RuninfraChoiceMeta {
    #[serde(default, deserialize_with = "deserialize_runinfra_output_status")]
    pub output_status: Option<String>,
}

fn deserialize_runinfra_output_status<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum WireOutputStatus {
        Text(String),
        Object {
            #[serde(default)]
            code: Option<String>,
        },
    }
    Ok(
        match Option::<WireOutputStatus>::deserialize(deserializer)? {
            Some(WireOutputStatus::Text(code)) if !code.is_empty() => Some(code),
            Some(WireOutputStatus::Object { code }) => code.filter(|value| !value.is_empty()),
            _ => None,
        },
    )
}

#[derive(Debug, Serialize, Deserialize, Clone, Default)]
pub struct Usage {
    #[serde(default)]
    pub prompt_tokens: u32,
    #[serde(default)]
    pub completion_tokens: u32,
    #[serde(default)]
    pub total_tokens: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_tokens_details: Option<CompletionTokensDetails>,
    /// Fireworks fallback alias for `completion_tokens_details`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_tokens_details: Option<CompletionTokensDetails>,
    /// DeepSeek / Moonshot / Wafer top-level disk KV cache hit count fallback.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_hit_tokens: Option<u32>,
    /// DeepSeek / Moonshot top-level cache miss count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_miss_tokens: Option<u32>,
    /// xAI extension: request price in USD ticks (1 USD = 1e10 ticks).
    /// The REST mapper backfills `0` for unbilled requests; capture sites
    /// normalize `0` to "unreported" (see `stream/chat_completions.rs`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_in_usd_ticks: Option<i64>,
    /// OpenRouter / RunInfra USD floating-point request cost.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    /// RunInfra nested usage block (`cost_microcents`, `cached_input_tokens`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runinfra: Option<RuninfraUsage>,
}

impl Usage {
    /// Resolve reported request cost into xAI USD ticks (`1 USD = 1e10 ticks`),
    /// preferring `cost_in_usd_ticks`, then `runinfra.cost_microcents` (`* 100`),
    /// then floating-point USD `cost` (`* 1e10`).
    pub fn resolved_cost_usd_ticks(&self) -> Option<i64> {
        if let Some(ticks) = crate::reported_cost_ticks(self.cost_in_usd_ticks) {
            return Some(ticks);
        }
        if let Some(microcents) = self
            .runinfra
            .as_ref()
            .and_then(|r| r.cost_microcents)
            .filter(|&c| c > 0)
        {
            return microcents.checked_mul(100);
        }
        if let Some(usd) = self.cost.filter(|c| c.is_finite() && *c > 0.0) {
            let ticks = (usd * 1e10_f64).round();
            if ticks >= 1.0 && ticks < (i64::MAX as f64) {
                return Some(ticks as i64);
            }
        }
        None
    }
}

#[derive(Debug, Serialize, Deserialize, Clone, Default)]
pub struct PromptTokensDetails {
    #[serde(default)]
    pub cached_tokens: u32,
    #[serde(default)]
    pub audio_tokens: u32,
    /// Prompt tokens written to cache (Kimi / OpenRouter / OpenAI GPT-5.6+).
    #[serde(default)]
    pub cache_write_tokens: u32,
}

#[derive(Debug, Serialize, Deserialize, Clone, Default)]
pub struct CompletionTokensDetails {
    #[serde(default)]
    pub reasoning_tokens: u32,
    #[serde(default)]
    pub audio_tokens: u32,
    #[serde(default)]
    pub accepted_prediction_tokens: u32,
    #[serde(default)]
    pub rejected_prediction_tokens: u32,
}
// ============ Streaming types ============

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ChatCompletionChunk {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub object: String,
    #[serde(default)]
    pub created: u64,
    #[serde(default)]
    pub model: String,
    pub choices: Vec<ChatChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::serde_helpers::empty_string_as_none"
    )]
    pub system_fingerprint: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ChatChunkChoice {
    pub index: u32,
    pub delta: ChatChunkDelta,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<FinishReason>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runinfra: Option<RuninfraChoiceMeta>,
}

/// Streaming delta for a tool call.
///
/// In OpenAI-compatible streaming, tool calls arrive across multiple chunks:
/// - The first chunk carries `id`, `type`, `index`, and the `function.name` + start of `arguments`.
/// - Subsequent chunks only carry `index` and a `function.arguments` fragment (no `id`, no `name`).
///
/// All fields except `index` are therefore optional so we can deserialize every chunk.
#[derive(Debug, Serialize, Deserialize, Clone, Default)]
pub struct ToolCallDelta {
    /// The positional index of the tool call being streamed.
    /// Used to correlate delta chunks belonging to the same tool call.
    #[serde(default)]
    pub index: u32,
    /// Only present in the first chunk for this tool call.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Only present in the first chunk (usually "function").
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// The function name and/or argument fragment.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function: Option<ToolCallFunctionDelta>,
    /// Provider-specific delta metadata (e.g. Gemini OpenAI-compat
    /// `extra_content.google.thought_signature`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_content: Option<serde_json::Value>,
}

/// Streaming delta for function name/arguments within a tool call.
///
/// `name` is only present in the first chunk; `arguments` may arrive across many chunks.
#[derive(Debug, Serialize, Deserialize, Clone, Default)]
pub struct ToolCallFunctionDelta {
    /// Only present in the first chunk for this tool call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Argument fragment (may be empty or partial JSON).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, Clone, Default)]
pub struct ChatChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<Role>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// DeepSeek/Kimi thinking tokens. Kept separate from OpenRouter's
    /// `reasoning` so responses containing both fields remain valid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// OpenRouter's normalized reasoning delta field. OpenRouter streams
    /// thinking text as `delta.reasoning` (a plain string); `reasoning_content`
    /// is the DeepSeek-style alias some endpoints emit instead. Both are kept
    /// so either wire shape deserializes; consumers should prefer
    /// `reasoning_content` and fall back to `reasoning`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    /// OpenRouter structured reasoning details (`delta.reasoning_details`).
    /// The text variants carry incremental reasoning text; encrypted/summary
    /// variants are accepted but ignored by the stream parser.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasoning_details: Vec<OpenRouterReasoningDetail>,
    /// Tool call deltas. Handles `null` in JSON as empty vec.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "deserialize_null_default"
    )]
    pub tool_calls: Vec<ToolCallDelta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatChunkDelta {
    /// Reasoning text carried by this delta. Prefers the DeepSeek-style
    /// `reasoning_content` field, then OpenRouter's `reasoning`, then any
    /// text-bearing `reasoning_details` entries joined together.
    pub fn reasoning_text(&self) -> Cow<'_, str> {
        if let Some(text) = self
            .reasoning_content
            .as_deref()
            .filter(|s| !s.is_empty())
            .or_else(|| self.reasoning.as_deref().filter(|s| !s.is_empty()))
        {
            return Cow::Borrowed(text);
        }
        let mut joined = String::new();
        for detail in &self.reasoning_details {
            if let Some(text) = detail.text() {
                joined.push_str(text);
            }
        }
        Cow::Owned(joined)
    }
}

/// One entry of OpenRouter's structured `reasoning_details` array. Only the
/// text-bearing variants contribute displayable reasoning; other shapes
/// (`reasoning.encrypted`, `reasoning.summary`, unknown types) deserialize
/// with their extra fields collapsed into `extra` and are ignored.
#[derive(Debug, Serialize, Deserialize, Clone, Default)]
pub struct OpenRouterReasoningDetail {
    #[serde(default)]
    pub r#type: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub summary: Option<String>,
    /// Preserve unknown/variant-specific fields without failing deserialization.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl OpenRouterReasoningDetail {
    /// Displayable incremental text for this detail, if any.
    pub fn text(&self) -> Option<&str> {
        match self.r#type.as_str() {
            "reasoning.text" => self.text.as_deref(),
            // `reasoning.summary` entries stream their text in `summary`.
            "reasoning.summary" => self.summary.as_deref().or(self.text.as_deref()),
            _ => None,
        }
    }
}

/// Parameters to control realtime data.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SearchParameters {
    /// Choose the mode to query realtime data:
    /// * `off`: no search performed and no external will be considered.
    /// * `on` (default): the model will search in every source for relevant data.
    /// * `auto`: the model chooses whether to search data or not and where to search the data.
    pub mode: Option<String>,
    /// List of sources to search in. If no sources are specified, the model will look over the web and X by default.
    pub sources: Option<Vec<SearchSource>>,
    /// Date from which to consider the results in ISO-8601 YYYY-MM-DD.
    pub from_date: Option<String>,
    /// Date up to which to consider the results in ISO-8601 YYYY-MM-DD.
    pub to_date: Option<String>,
    /// Whether to return citations in the response or not.
    pub return_citations: Option<bool>,
    /// Maximum number of search results to use.
    pub max_search_results: Option<i32>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "type")]
pub enum SearchSource {
    #[serde(rename = "x")]
    X {
        /// X Handles of the users from whom to consider the posts.
        included_x_handles: Option<Vec<String>>,
        /// DEPRECATED in favor of `included_x_handles`. Use `included_x_handles` instead.
        x_handles: Option<Vec<String>>,
        /// List of X handles to exclude from the search results.
        excluded_x_handles: Option<Vec<String>>,
        /// The minimum favorite count of the X posts to consider.
        post_favorite_count: Option<i32>,
        /// The minimum view count of the X posts to consider.
        post_view_count: Option<i32>,
    },
    #[serde(rename = "web")]
    Web {
        /// List of website to exclude from the search results.
        excluded_websites: Option<Vec<String>>,
        /// List of website to allow in the search results.
        allowed_websites: Option<Vec<String>>,
        /// ISO alpha-2 code of the country.
        country: Option<String>,
        /// If set to true, mature content won't be considered during the search.
        safe_search: Option<bool>,
    },
    #[serde(rename = "news")]
    News {
        /// List of website to exclude from the search results.
        excluded_websites: Option<Vec<String>>,
        /// ISO alpha-2 code of the country.
        country: Option<String>,
        /// If set to true, mature content won't be considered during the search.
        safe_search: Option<bool>,
    },
    #[serde(rename = "rss")]
    Rss {
        /// Links of the RSS feeds.
        links: Vec<String>,
    },
}

/// Per-model config for the `x-compaction-at` request header (a token count).
///
/// Deserialized from a polymorphic remote-config value: `true` enables the
/// header with a value computed as `context_window * auto_compact_threshold_percent / 100`;
/// `false` (or absent) disables it; an integer `N` sends the constant `N`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
pub enum CompactionAtTokens {
    Enabled(bool),
    Fixed(u64),
}

impl CompactionAtTokens {
    /// Resolve the absolute token count to send, or `None` when disabled.
    pub fn resolve(self, context_window: u64, threshold_percent: u8) -> Option<u64> {
        match self {
            CompactionAtTokens::Enabled(false) => None,
            CompactionAtTokens::Enabled(true) => {
                Some(context_window * u64::from(threshold_percent) / 100)
            }
            CompactionAtTokens::Fixed(n) => Some(n),
        }
    }
}

/// Per-model config for the `x-compactions-remaining` request header.
///
/// `true` sends the dynamic value (1 on the uncompacted prefix, 0 once the session compacts);
/// `false`/absent disables the header; an integer `N` sends the constant `N`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
pub enum CompactionsRemaining {
    Dynamic(bool),
    Fixed(u8),
}

impl CompactionsRemaining {
    /// Resolve the header value to send, or `None` when disabled.
    pub fn resolve(self, has_compaction_summary: bool) -> Option<u8> {
        match self {
            CompactionsRemaining::Dynamic(false) => None,
            CompactionsRemaining::Dynamic(true) => Some(u8::from(!has_compaction_summary)),
            CompactionsRemaining::Fixed(n) => Some(n),
        }
    }
}

/// Reasoning effort level. `None`/`Minimal` are omitted on the Anthropic Messages API.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    #[default]
    Medium,
    High,
    Xhigh,
    Max,
    Ultra,
}

/// OpenRouter nested reasoning control (`reasoning.effort` body parameter).
///
/// OpenRouter rejects a request that sends both this object and a differing
/// top-level `reasoning_effort`, so the OpenRouter adapter copies effort
/// here and clears the shorthand.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ChatReasoningConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort: Option<ReasoningEffort>,
}

impl ChatReasoningConfig {
    pub fn effort(effort: ReasoningEffort) -> Self {
        Self {
            effort: Some(effort),
        }
    }
}

/// Z AI GLM "thinking mode" selector (`thinking.type` body parameter).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatThinkingType {
    Enabled,
    Disabled,
}

/// Z AI GLM "thinking mode" switch sent alongside `reasoning_effort`. Z AI
/// requires the explicit object to turn thinking on; no other Chat
/// Completions provider sends it.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ChatThinkingMode {
    #[serde(rename = "type")]
    pub thinking_type: ChatThinkingType,
    /// Keep the thinking content in the response when `false`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clear_thinking: Option<bool>,
}

impl ChatThinkingMode {
    /// Thinking on with the content preserved, matching Z AI's quickstart.
    pub fn enabled() -> Self {
        Self {
            thinking_type: ChatThinkingType::Enabled,
            clear_thinking: Some(false),
        }
    }
}

/// Reasoning-summary detail requested from a Responses API model.
///
/// This mirrors the Codex model-catalog contract. `None` is a local sentinel:
/// callers omit `reasoning.summary` rather than serializing the string
/// `"none"` on the wire.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningSummary {
    Auto,
    Concise,
    #[default]
    Detailed,
    None,
}

impl ReasoningSummary {
    /// Responses API wire value, or `None` when summaries are disabled.
    pub const fn wire_value(self) -> Option<&'static str> {
        match self {
            Self::Auto => Some("auto"),
            Self::Concise => Some("concise"),
            Self::Detailed => Some("detailed"),
            Self::None => None,
        }
    }
}

impl ReasoningEffort {
    /// Convert to the newest effort variant modeled by async-openai 0.33.1.
    ///
    /// `Max` and `Ultra` are retained separately by [`CreateResponseWrapper`]
    /// and patched onto Codex Responses request JSON at the transport boundary.
    pub fn to_responses_api(self) -> crate::rs::ReasoningEffort {
        match self {
            Self::None => crate::rs::ReasoningEffort::None,
            Self::Minimal => crate::rs::ReasoningEffort::Minimal,
            Self::Low => crate::rs::ReasoningEffort::Low,
            Self::Medium => crate::rs::ReasoningEffort::Medium,
            Self::High => crate::rs::ReasoningEffort::High,
            Self::Xhigh | Self::Max | Self::Ultra => crate::rs::ReasoningEffort::Xhigh,
        }
    }

    /// Inverse of [`to_responses_api`](Self::to_responses_api): the effort the
    /// Responses API echoes back on `response.reasoning.effort`.
    pub fn from_responses_api(effort: crate::rs::ReasoningEffort) -> Self {
        match effort {
            crate::rs::ReasoningEffort::None => Self::None,
            crate::rs::ReasoningEffort::Minimal => Self::Minimal,
            crate::rs::ReasoningEffort::Low => Self::Low,
            crate::rs::ReasoningEffort::Medium => Self::Medium,
            crate::rs::ReasoningEffort::High => Self::High,
            crate::rs::ReasoningEffort::Xhigh => Self::Xhigh,
            crate::rs::ReasoningEffort::Max => Self::Max,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
            Self::Ultra => "ultra",
        }
    }

    pub fn to_messages_api(self) -> Option<&'static str> {
        match self {
            Self::None | Self::Minimal => None,
            Self::Low => Some("low"),
            Self::Medium => Some("medium"),
            Self::High => Some("high"),
            Self::Xhigh => Some("xhigh"),
            Self::Max | Self::Ultra => Some("max"),
        }
    }
}

impl std::fmt::Display for ReasoningEffort {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for ReasoningEffort {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "none" => Ok(Self::None),
            "minimal" => Ok(Self::Minimal),
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::Xhigh),
            "max" => Ok(Self::Max),
            "ultra" => Ok(Self::Ultra),
            _ => Err(format!(
                "invalid reasoning effort: {s:?} (expected one of: none, minimal, low, medium, high, xhigh, max, ultra)"
            )),
        }
    }
}

impl<'de> serde::Deserialize<'de> for ReasoningEffort {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        raw.parse().map_err(serde::de::Error::custom)
    }
}

/// Canonical effort parse only; remapped menu ids need a model catalog.
pub fn parse_canonical_effort_token(token: &str) -> Option<ReasoningEffort> {
    token.parse().ok()
}

pub const REASONING_EFFORT_META_KEY: &str = "reasoningEffort";
pub const SUPPORTS_REASONING_EFFORT_META_KEY: &str = "supportsReasoningEffort";

pub fn supports_reasoning_effort_meta(
    meta: Option<&serde_json::Map<String, serde_json::Value>>,
) -> bool {
    meta.and_then(|m| m.get(SUPPORTS_REASONING_EFFORT_META_KEY))
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

/// Returns `None` on type-mismatch or unknown variant (logs a warn so we don't
/// overwrite the user's persisted pref on the next save).
pub fn parse_reasoning_effort_meta(
    meta: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Option<ReasoningEffort> {
    let raw = meta?.get(REASONING_EFFORT_META_KEY)?;
    let s = match raw.as_str() {
        Some(s) => s,
        None => {
            tracing::warn!(value = %raw, "meta.reasoningEffort: expected string, ignoring");
            return None;
        }
    };
    match s.parse() {
        Ok(eff) => Some(eff),
        Err(err) => {
            tracing::warn!(value = %s, error = %err, "meta.reasoningEffort: parse failed, ignoring");
            None
        }
    }
}

pub fn reasoning_effort_meta_value(effort: ReasoningEffort) -> serde_json::Value {
    serde_json::Value::String(effort.as_str().to_string())
}

pub const REASONING_EFFORTS_META_KEY: &str = "reasoningEfforts";

/// A single selectable reasoning-effort option for a model. `id`/`label` are
/// presentation and input; `value` is the canonical value sent on the wire.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct ReasoningEffortOption {
    pub id: String,
    pub value: ReasoningEffort,
    pub label: String,
    pub description: Option<String>,
    pub default: bool,
}

/// Deserialization shape accepting either a bare canonical value string
/// (`"xhigh"`) or a table with `value` required and everything else optional.
#[derive(serde::Deserialize)]
#[serde(untagged)]
enum RawReasoningEffortOption {
    Bare(String),
    Full {
        value: ReasoningEffort,
        id: Option<String>,
        label: Option<String>,
        description: Option<String>,
        #[serde(default)]
        default: bool,
    },
}

/// Display label for a known level; the bare-string menu shorthand and the shell's built-in effort picker share it.
pub fn effort_label(effort: ReasoningEffort) -> String {
    match effort {
        ReasoningEffort::None => "None",
        ReasoningEffort::Minimal => "Minimal",
        ReasoningEffort::Low => "Low",
        ReasoningEffort::Medium => "Medium",
        ReasoningEffort::High => "High",
        ReasoningEffort::Xhigh => "X-High",
        ReasoningEffort::Max => "Max",
        ReasoningEffort::Ultra => "Ultra",
    }
    .to_string()
}

/// Uppercase the first character of a custom id for a default label; `"deep"` becomes `"Deep"`.
fn humanize_effort_id(id: &str) -> String {
    let mut chars = id.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

impl<'de> serde::Deserialize<'de> for ReasoningEffortOption {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Ok(match RawReasoningEffortOption::deserialize(deserializer)? {
            RawReasoningEffortOption::Bare(s) => {
                let value = s
                    .parse::<ReasoningEffort>()
                    .map_err(serde::de::Error::custom)?;
                ReasoningEffortOption {
                    id: value.as_str().to_string(),
                    value,
                    label: effort_label(value),
                    description: None,
                    default: false,
                }
            }
            RawReasoningEffortOption::Full {
                value,
                id,
                label,
                description,
                default,
            } => {
                let label = label.unwrap_or_else(|| match &id {
                    Some(id) => humanize_effort_id(id),
                    None => effort_label(value),
                });
                let id = id.unwrap_or_else(|| value.as_str().to_string());
                ReasoningEffortOption {
                    id,
                    value,
                    label,
                    description,
                    default,
                }
            }
        })
    }
}

/// Parse a JSON array of reasoning-effort options element-by-element, skipping
/// (and warning on) any entry whose `value` fails to parse (forward-compat for
/// tiers a newer server introduces). The single home for the skip-invalid rule,
/// shared by the meta reader and the remote `/models` parser; `field` names the source key in the warn.
pub fn parse_reasoning_effort_options(
    arr: &[serde_json::Value],
    field: &str,
) -> Vec<ReasoningEffortOption> {
    arr.iter()
        .filter_map(
            |el| match serde_json::from_value::<ReasoningEffortOption>(el.clone()) {
                Ok(opt) => Some(opt),
                Err(err) => {
                    tracing::warn!(value = %el, error = %err, "{field}: skipping invalid entry");
                    None
                }
            },
        )
        .collect()
}

/// Parse the per-model reasoning-effort menu from a model's ACP `meta`. Returns
/// `None` when the key is absent, is not an array, or yields no usable options
/// after skip-invalid — so "absent" and "present-but-unusable" collapse to the
/// same fallback path in every consumer.
pub fn parse_reasoning_efforts_meta(
    meta: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Option<Vec<ReasoningEffortOption>> {
    let raw = meta?.get(REASONING_EFFORTS_META_KEY)?;
    let arr = match raw.as_array() {
        Some(arr) => arr,
        None => {
            tracing::warn!(value = %raw, "meta.reasoningEfforts: expected array, ignoring");
            return None;
        }
    };
    let options = parse_reasoning_effort_options(arr, REASONING_EFFORTS_META_KEY);
    (!options.is_empty()).then_some(options)
}

pub fn reasoning_efforts_meta_value(opts: &[ReasoningEffortOption]) -> serde_json::Value {
    serde_json::to_value(opts).unwrap_or_else(|_| serde_json::Value::Array(Vec::new()))
}

/// The `session/set_model` `_meta` key for the context window size, in tokens, that the client selected.
pub const CONTEXT_WINDOW_META_KEY: &str = "contextWindow";
/// The model `meta` key that lists the context window sizes a client can select.
pub const CONTEXT_WINDOWS_META_KEY: &str = "contextWindows";

/// Returns the selected context window, or `None` with a warning when the value is not a positive integer.
pub fn parse_context_window_meta(
    meta: Option<&serde_json::Map<String, Value>>,
) -> Option<NonZeroU64> {
    let raw = meta?.get(CONTEXT_WINDOW_META_KEY)?;
    match parse_context_window_value(raw) {
        Some(window) => Some(window),
        None => {
            tracing::warn!(value = %raw, "meta.contextWindow: expected a positive integer, ignoring");
            None
        }
    }
}

/// Returns the context windows a client can select from a model's ACP `meta`, or `None` when there are none.
pub fn parse_context_windows_meta(
    meta: Option<&serde_json::Map<String, Value>>,
) -> Option<Vec<NonZeroU64>> {
    let raw = meta?.get(CONTEXT_WINDOWS_META_KEY)?;
    let arr = match raw.as_array() {
        Some(arr) => arr,
        None => {
            tracing::warn!(value = %raw, "meta.contextWindows: expected array, ignoring");
            return None;
        }
    };
    let windows: Vec<NonZeroU64> = arr.iter().filter_map(parse_context_window_value).collect();
    (!windows.is_empty()).then_some(windows)
}

fn parse_context_window_value(value: &Value) -> Option<NonZeroU64> {
    value.as_u64().and_then(NonZeroU64::new)
}

pub fn context_windows_meta_value(windows: &[NonZeroU64]) -> Value {
    Value::Array(
        windows
            .iter()
            .map(|w| context_window_meta_value(*w))
            .collect(),
    )
}

pub fn context_window_meta_value(window: NonZeroU64) -> Value {
    Value::Number(window.get().into())
}

#[cfg(test)]
mod context_window_meta_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn selected_window_requires_a_positive_integer() {
        for invalid in [
            json!(0),
            json!(-1),
            json!(1.5),
            json!("1024"),
            json!(null),
            json!(true),
        ] {
            let meta = serde_json::Map::from_iter([(CONTEXT_WINDOW_META_KEY.into(), invalid)]);
            assert_eq!(parse_context_window_meta(Some(&meta)), None);
        }
        let selected = NonZeroU64::new(128_000).unwrap();
        let meta = serde_json::Map::from_iter([(
            CONTEXT_WINDOW_META_KEY.into(),
            context_window_meta_value(selected),
        )]);
        assert_eq!(parse_context_window_meta(Some(&meta)), Some(selected));
        assert_eq!(parse_context_window_meta(None), None);
    }

    #[test]
    fn available_windows_ignore_invalid_entries_and_empty_lists() {
        let meta = serde_json::Map::from_iter([(
            CONTEXT_WINDOWS_META_KEY.into(),
            json!([0, 128000, null, -1, "256000", 256000]),
        )]);
        let windows = [
            NonZeroU64::new(128_000).unwrap(),
            NonZeroU64::new(256_000).unwrap(),
        ];
        assert_eq!(
            parse_context_windows_meta(Some(&meta)),
            Some(windows.to_vec())
        );
        assert_eq!(
            context_windows_meta_value(&windows),
            json!([128000, 256000])
        );
        for invalid in [json!([]), json!([0, null]), json!({}), json!(100)] {
            let meta = serde_json::Map::from_iter([(CONTEXT_WINDOWS_META_KEY.into(), invalid)]);
            assert_eq!(parse_context_windows_meta(Some(&meta)), None);
        }
    }
}

// ============================================================================
// Service tiers (Codex Fast / Flex routing)
// ============================================================================

/// Selected service-tier id in ACP model meta (`priority`, `flex`, …).
pub const SERVICE_TIER_META_KEY: &str = "serviceTier";
/// Catalog of service tiers available for a model.
pub const SERVICE_TIERS_META_KEY: &str = "serviceTiers";
/// Explicit standard routing — not a catalog id. Omits `service_tier` on the wire.
pub const SERVICE_TIER_DEFAULT_REQUEST_VALUE: &str = "default";
/// Wire/request value for Fast mode (Codex `ServiceTier::Fast`).
pub const SERVICE_TIER_FAST_REQUEST_VALUE: &str = "priority";
/// Slash-command / catalog display name for Fast mode.
pub const SERVICE_TIER_FAST_NAME: &str = "fast";

/// One selectable service tier advertised by a model catalog entry.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ModelServiceTier {
    pub id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

impl ModelServiceTier {
    pub fn is_fast(&self) -> bool {
        self.id == SERVICE_TIER_FAST_REQUEST_VALUE
            || self.name.eq_ignore_ascii_case(SERVICE_TIER_FAST_NAME)
            || self.id.eq_ignore_ascii_case(SERVICE_TIER_FAST_NAME)
    }
}

/// Whether the model meta advertises at least one Fast / priority service tier.
pub fn supports_fast_service_tier_meta(
    meta: Option<&serde_json::Map<String, serde_json::Value>>,
) -> bool {
    parse_service_tiers_meta(meta)
        .unwrap_or_default()
        .iter()
        .any(ModelServiceTier::is_fast)
}

/// Parse the current session service-tier selection from model meta.
///
/// Returns:
/// - `None` when the key is absent (caller may preserve prior selection)
/// - `Some(None)` for explicit `"default"` / empty (standard routing)
/// - `Some(Some(id))` for a concrete tier id such as `"priority"`
pub fn parse_service_tier_meta(
    meta: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Option<Option<String>> {
    let raw = meta?.get(SERVICE_TIER_META_KEY)?;
    let s = match raw.as_str() {
        Some(s) => s.trim(),
        None => {
            tracing::warn!(value = %raw, "meta.serviceTier: expected string, ignoring");
            return None;
        }
    };
    if s.is_empty() || s.eq_ignore_ascii_case(SERVICE_TIER_DEFAULT_REQUEST_VALUE) {
        return Some(None);
    }
    Some(Some(s.to_owned()))
}

pub fn service_tier_meta_value(tier: Option<&str>) -> serde_json::Value {
    serde_json::Value::String(
        tier.unwrap_or(SERVICE_TIER_DEFAULT_REQUEST_VALUE)
            .to_owned(),
    )
}

/// Parse the per-model service-tier menu from ACP `meta`.
pub fn parse_service_tiers_meta(
    meta: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Option<Vec<ModelServiceTier>> {
    let raw = meta?.get(SERVICE_TIERS_META_KEY)?;
    let arr = match raw.as_array() {
        Some(arr) => arr,
        None => {
            tracing::warn!(value = %raw, "meta.serviceTiers: expected array, ignoring");
            return None;
        }
    };
    let tiers: Vec<ModelServiceTier> = arr
        .iter()
        .filter_map(|el| match serde_json::from_value::<ModelServiceTier>(el.clone()) {
            Ok(tier) if !tier.id.trim().is_empty() => Some(ModelServiceTier {
                id: tier.id.trim().to_owned(),
                name: if tier.name.trim().is_empty() {
                    tier.id.trim().to_owned()
                } else {
                    tier.name.trim().to_owned()
                },
                description: tier
                    .description
                    .map(|d| d.trim().to_owned())
                    .filter(|d| !d.is_empty()),
            }),
            Ok(_) => None,
            Err(err) => {
                tracing::warn!(value = %el, error = %err, "serviceTiers: skipping invalid entry");
                None
            }
        })
        .collect();
    (!tiers.is_empty()).then_some(tiers)
}

pub fn service_tiers_meta_value(tiers: &[ModelServiceTier]) -> serde_json::Value {
    serde_json::to_value(tiers).unwrap_or_else(|_| serde_json::Value::Array(Vec::new()))
}

/// Map a catalog/request service-tier id to the Responses API enum.
pub fn service_tier_to_responses_api(tier: &str) -> Option<crate::rs::ServiceTier> {
    match tier.trim().to_ascii_lowercase().as_str() {
        "auto" => Some(crate::rs::ServiceTier::Auto),
        "default" => Some(crate::rs::ServiceTier::Default),
        "flex" => Some(crate::rs::ServiceTier::Flex),
        "scale" => Some(crate::rs::ServiceTier::Scale),
        // Codex Fast mode uses the wire value `priority` (alias `fast`).
        "priority" | "fast" => Some(crate::rs::ServiceTier::Priority),
        _ => None,
    }
}

/// Which API backend to use for model inference.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ApiBackend {
    /// Use the Chat Completions API (/v1/chat/completions)
    #[default]
    ChatCompletions,
    /// Use the Responses API (/v1/responses)
    Responses,
    /// Use the Anthropic Messages API (/v1/messages)
    Messages,
    /// Use Google's AI Studio API (models/{model}:generateContent and :streamGenerateContent)
    #[serde(alias = "ai_studio", alias = "gemini", alias = "google")]
    GoogleAiStudio,
}

/// First-party provider contract selected by a model catalog entry.
///
/// This is deliberately explicit rather than inferred from a model slug or
/// URL: the provider controls both credential resolution and which hosted
/// tools are valid on the wire.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelProvider {
    #[default]
    Xai,
    #[serde(alias = "openai", alias = "openai_codex")]
    Codex,
    #[serde(alias = "moonshot", alias = "moonshot_ai")]
    Kimi,
    #[serde(alias = "fireworks_ai")]
    Fireworks,
    #[serde(rename = "deepseek", alias = "deep_seek", alias = "deepseek_api")]
    DeepSeek,
    #[serde(alias = "meta_ai", alias = "meta_api")]
    Meta,
    #[serde(alias = "opencode-go", alias = "opencode_go")]
    OpenCodeGo,
    #[serde(alias = "wafer_ai")]
    Wafer,
    #[serde(alias = "z_ai", alias = "z-ai")]
    Zai,
    #[serde(alias = "run_infra", alias = "run-infra")]
    Runinfra,
    /// Google Gemini API / AI Studio OpenAI-compatible Chat Completions
    /// (`https://generativelanguage.googleapis.com/v1beta/openai/`).
    #[serde(
        rename = "gemini",
        alias = "google",
        alias = "google_gemini",
        alias = "ai_studio",
        alias = "aistudio",
        alias = "gemini_api"
    )]
    Gemini,
    /// OpenRouter's OpenAI-compatible Chat Completions gateway
    /// (`https://openrouter.ai/api/v1`). Models are opt-in from the live
    /// catalog, matching OpenCode Go.
    #[serde(alias = "open_router", alias = "open-router")]
    OpenRouter,
    /// A user-supplied server address speaking one of the three supported wire
    /// protocols (OpenAI Responses, OpenAI Chat Completions, or Anthropic
    /// Messages). Selected by the custom-provider wizard, never inferred from
    /// a model slug or host: the model entry carries the endpoint, so the
    /// policy below is the only thing that can attach to the wire.
    #[serde(alias = "custom_endpoint", alias = "byok", alias = "byo")]
    Custom,
}

/// Provider-specific wire contract used by the Responses API.
///
/// This remains separate from [`ApiBackend`]: multiple providers use the
/// Responses endpoint, but they require different request and replay shapes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponsesDialect {
    Xai,
    Codex,
    /// DeepSeek's native OpenAI-compatible Responses API (Flash & V4 Pro).
    /// Stateless (`store: false`), with DeepSeek-owned reasoning-effort mapping.
    DeepSeek,
    /// Meta Model API's OpenAI-compatible, stateless Responses contract
    /// (Muse Wonder / Muse Spark / Muse Ember).
    Meta,
    /// Kimi / Moonshot AI's stateless Responses API (Platform & Kimi Code).
    Kimi,
    /// OpenCode Go's stateless OpenAI Responses route (`/openai/v1/responses`).
    OpenCodeGo,
    /// OpenRouter's stateless OpenAI Responses route (`/api/v1/responses`).
    OpenRouter,
    /// Vanilla OpenAI Responses contract, used by user-supplied endpoints that
    /// speak it (`https://api.openai.com/v1` and OpenAI-compatible gateways).
    /// Stateless like DeepSeek/Meta: the full input is replayed every turn, no
    /// provider-side continuity or cache-routing metadata is sent unless opted
    /// in, and no opaque provider-native history carriers are replayed.
    OpenAi,
}

/// Wire representation used for Code Mode's client-executed `exec` tool.
///
/// This capability is independent from [`ToolMode`]: the mode controls which
/// tools the model can see, while this value controls how the selected
/// provider can represent the Code Mode transport on its Responses wire.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodeModeTransport {
    /// Native Responses `type: "custom"` with a free-form grammar.
    NativeCustomGrammar,
    /// Ordinary Responses function call with `{ "source": <javascript> }`.
    FunctionEnvelope,
    /// The provider cannot carry Code Mode on its supported API backends.
    Unsupported,
}

/// Wire protocols accepted by one provider.
///
/// Responses carries its dialect inline so a Messages-only or Chat-only
/// provider does not have to claim an unrelated Responses contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ProviderBackends {
    pub chat_completions: bool,
    pub responses: Option<ResponsesDialect>,
    pub messages: bool,
    #[serde(default)]
    pub google_ai_studio: bool,
}

impl ProviderBackends {
    pub const fn supports(self, backend: &ApiBackend) -> bool {
        match backend {
            ApiBackend::ChatCompletions => self.chat_completions,
            ApiBackend::Responses => self.responses.is_some(),
            ApiBackend::Messages => self.messages,
            ApiBackend::GoogleAiStudio => self.google_ai_studio,
        }
    }
}

/// Hosted-tool schema accepted by the selected provider.
///
/// `OpenAi` is intentionally broader than the built-in Codex provider: a
/// provider may share OpenAI's hosted-tool wire contract without using
/// the Codex Responses dialect or Codex session authentication.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HostedToolDialect {
    Xai,
    OpenAi,
    /// Google AI Studio native tools (`googleSearch`, `urlContext`, `codeExecution`).
    Google,
    /// Anthropic Messages server tools (`web_search_20250305`, `tool_search_tool_*`).
    Anthropic,
    /// OpenRouter server tools (`openrouter:web_search`, `openrouter:tool_search`).
    OpenRouter,
}

/// How a provider routes or tags requests for prompt-cache affinity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptCacheKeyMode {
    /// Do not inject `prompt_cache_key` or `session_id` into request bodies.
    #[default]
    None,
    /// Emit `prompt_cache_key` on Responses requests only.
    ResponsesOnly,
    /// Emit `prompt_cache_key` on both Responses and Chat Completions requests.
    ResponsesAndChat,
    /// Emit OpenRouter `session_id` on Chat Completions (and `prompt_cache_key` on Responses).
    ChatSessionIdAndResponses,
}

/// Standardized prompt-caching policy for a provider profile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PromptCachePolicy {
    /// Automatic/implicit server-side prefix caching is active.
    pub implicit_prefix_cache: bool,
    /// Whether Anthropic-style `cache_control` breakpoints should be injected on Messages.
    pub explicit_messages_cache_control: bool,
    /// Whether top-level `cache_control` is supported on Chat Completions (OpenRouter).
    pub explicit_chat_cache_control: bool,
    /// Where body-level cache keys (`prompt_cache_key` / `session_id`) are emitted.
    pub cache_key_mode: PromptCacheKeyMode,
    /// Whether the provider reads HTTP session-affinity headers (`session-id`, `x-session-affinity`,
    /// `x-opencode-session`, `x-session-id`, `x-grok-conv-id`).
    pub uses_session_affinity_headers: bool,
    /// Whether the provider accepts `prompt_cache_retention: "24h"` on Responses.
    pub supports_cache_retention_24h: bool,
}

/// Whether the provider natively supports deferred tool discovery (`tool_search` + `defer_loading`)
/// or relies on Open Grok's client-side `search_tool`/`use_tool`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolSearchCapability {
    #[default]
    ClientSideOnly,
    /// OpenAI / Codex / Meta / DeepSeek Flash Responses native `tool_search` + `defer_loading`.
    OpenAiResponsesToolSearch,
    /// Anthropic Messages `tool_search_tool_bm25_20251119` / `regex` + `defer_loading`.
    AnthropicMessagesToolSearch,
    /// OpenRouter `openrouter:tool_search` + `defer_loading`.
    OpenRouterToolSearch,
}

/// Native server-side compaction endpoint / mechanism supported by a provider.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RemoteCompactionKind {
    #[default]
    None,
    /// ChatGPT Codex streaming V2 + `/responses/compact` with local fallback.
    CodexResponses,
    /// xAI `POST /v1/responses/compact` (`type: "compaction"` items).
    XaiResponsesCompact,
    /// Vanilla OpenAI `POST /v1/responses/compact` / `context_management` (opt-in on Custom).
    OpenAiResponsesCompact,
    /// Anthropic Messages `context_management` (`compact_20260112`, opt-in on Custom).
    AnthropicCompact,
}

/// Per-model fail-closed wire capability overrides (especially for `Custom` / BYOK
/// endpoints and discovered provider metadata). All fields default to `None`/empty
/// so unknown servers never receive undocumented vendor parameters.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModelWireCapabilities {
    /// Emit `max_completion_tokens` instead of legacy `max_tokens` on Chat Completions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub use_max_completion_tokens: Option<bool>,
    /// Whether streaming Chat Completions accepts `stream_options: { include_usage: true }`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_stream_options: Option<bool>,
    /// Whether Responses accepts `include: ["reasoning.encrypted_content"]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_encrypted_reasoning: Option<bool>,
    /// Whether the model accepts `temperature` / `top_p` parameters (`Some(false)` strips them).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_temperature: Option<bool>,
    /// Whether the model supports native `response_format: { type: "json_schema" }`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_structured_outputs: Option<bool>,
    /// Opt-in prompt-cache key forwarding on Custom endpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_prompt_cache_key: Option<bool>,
    /// Opt-in cache TTL (`"5m"`, `"1h"`, `"24h"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_ttl: Option<String>,
    /// Opt-in native tool search capability override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_search: Option<ToolSearchCapability>,
    /// Opt-in remote compaction kind override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_compaction: Option<RemoteCompactionKind>,
    /// Canonical upstream model ID (e.g. `"anthropic/claude-haiku-5-5"` on OpenCode Go).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical_model_id: Option<String>,
    /// Discovered input modalities (e.g. `["text", "image", "pdf"]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub input_modalities: Vec<String>,
}

/// Policy for provider-private request metadata and identity headers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestMetadataPolicy {
    /// Send the `x-grok-*` request metadata used by xAI services.
    XGrokHeaders,
    /// Send only provider-standard metadata; never forward `x-grok-*` fields.
    StandardHeadersOnly,
}

impl RequestMetadataPolicy {
    pub const fn sends_x_grok_headers(self) -> bool {
        matches!(self, Self::XGrokHeaders)
    }
}

/// Built-in session credential source associated with a provider.
///
/// API-key authentication remains independently configurable. This policy
/// identifies which first-party login/session store may satisfy a model that
/// uses session authentication.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BuiltInSessionAuthKind {
    /// This provider has no application-managed login. Models must supply
    /// their own `api_key` / `env_key` credentials.
    ApiKeyOnly,
    XaiSession,
    CodexOAuth,
}

impl BuiltInSessionAuthKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ApiKeyOnly => "api_key_only",
            Self::XaiSession => "xai_session",
            Self::CodexOAuth => "codex_oauth",
        }
    }

    pub const fn is_api_key_only(self) -> bool {
        matches!(self, Self::ApiKeyOnly)
    }

    pub const fn is_xai(self) -> bool {
        matches!(self, Self::XaiSession)
    }

    pub const fn is_codex(self) -> bool {
        matches!(self, Self::CodexOAuth)
    }
}

/// Whether data from this provider may enter xAI-only export and service
/// paths such as feedback, persistence relay, and trace upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum XaiServicePolicy {
    Allowed,
    Denied,
}

impl XaiServicePolicy {
    pub const fn allows(self) -> bool {
        matches!(self, Self::Allowed)
    }
}

/// Complete behavior policy for one built-in model provider.
///
/// Keeping these axes explicit lets transports and session services select a
/// capability without matching [`ModelProvider`] directly. Adding another
/// provider later therefore does not imply that every policy needs a third
/// wire format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ProviderProfile {
    /// Stable provider identifier. Use [`ModelProvider::as_str`] for its wire
    /// value and [`ModelProvider::name`] for its display name.
    pub provider: ModelProvider,
    pub backends: ProviderBackends,
    /// Preferred default wire backend for newly discovered catalog entries.
    #[serde(default)]
    pub preferred_backend: ApiBackend,
    /// Provider-native wire representation for Code Mode's `exec` transport.
    pub code_mode_transport: CodeModeTransport,
    /// Whether this provider's Responses wire permits a single native freeform
    /// `type: "custom", name: "apply_patch"` tool even when Code Mode `exec`
    /// uses `FunctionEnvelope` (e.g. DeepSeek, Kimi, Meta, Codex).
    #[serde(default)]
    pub allows_custom_apply_patch: bool,
    /// `None` means the provider accepts no hosted tools.
    pub hosted_tool_dialect: Option<HostedToolDialect>,
    /// Whether this provider supplies its own model-facing web search.
    /// Client-side fallback search must only be declared when this is false.
    pub native_web_search: bool,
    /// Standardized prompt-caching policy for this provider.
    #[serde(default)]
    pub prompt_cache: PromptCachePolicy,
    /// Native deferred tool search capability for this provider.
    #[serde(default)]
    pub tool_search: ToolSearchCapability,
    /// Native server-side compaction capability for this provider.
    #[serde(default)]
    pub remote_compaction: RemoteCompactionKind,
    /// Whether remote HTTP image URLs / SVGs must be materialized into inline
    /// raster data URLs before sending to this provider (Codex, Kimi).
    #[serde(default)]
    pub requires_inline_data_url_images: bool,
    pub request_metadata: RequestMetadataPolicy,
    pub session_auth: BuiltInSessionAuthKind,
    pub xai_services: XaiServicePolicy,
}

impl ProviderProfile {
    pub const XAI: Self = Self {
        provider: ModelProvider::Xai,
        backends: ProviderBackends {
            chat_completions: true,
            responses: Some(ResponsesDialect::Xai),
            messages: true,
            google_ai_studio: false,
        },
        preferred_backend: ApiBackend::Responses,
        code_mode_transport: CodeModeTransport::FunctionEnvelope,
        allows_custom_apply_patch: false,
        hosted_tool_dialect: Some(HostedToolDialect::Xai),
        native_web_search: true,
        prompt_cache: PromptCachePolicy {
            implicit_prefix_cache: true,
            explicit_messages_cache_control: false,
            explicit_chat_cache_control: false,
            cache_key_mode: PromptCacheKeyMode::ResponsesOnly,
            uses_session_affinity_headers: true,
            supports_cache_retention_24h: false,
        },
        tool_search: ToolSearchCapability::ClientSideOnly,
        remote_compaction: RemoteCompactionKind::XaiResponsesCompact,
        requires_inline_data_url_images: false,
        request_metadata: RequestMetadataPolicy::XGrokHeaders,
        session_auth: BuiltInSessionAuthKind::XaiSession,
        xai_services: XaiServicePolicy::Allowed,
    };

    pub const CODEX: Self = Self {
        provider: ModelProvider::Codex,
        backends: ProviderBackends {
            chat_completions: false,
            responses: Some(ResponsesDialect::Codex),
            messages: false,
            google_ai_studio: false,
        },
        preferred_backend: ApiBackend::Responses,
        code_mode_transport: CodeModeTransport::NativeCustomGrammar,
        allows_custom_apply_patch: true,
        hosted_tool_dialect: Some(HostedToolDialect::OpenAi),
        native_web_search: true,
        prompt_cache: PromptCachePolicy {
            implicit_prefix_cache: true,
            explicit_messages_cache_control: false,
            explicit_chat_cache_control: false,
            cache_key_mode: PromptCacheKeyMode::ResponsesOnly,
            uses_session_affinity_headers: true,
            supports_cache_retention_24h: false,
        },
        tool_search: ToolSearchCapability::OpenAiResponsesToolSearch,
        remote_compaction: RemoteCompactionKind::CodexResponses,
        requires_inline_data_url_images: true,
        request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
        session_auth: BuiltInSessionAuthKind::CodexOAuth,
        xai_services: XaiServicePolicy::Denied,
    };

    /// Moonshot AI / Kimi (Platform & Kimi Code). Supports Chat Completions,
    /// stateless Responses (with native `web_search` and freeform `apply_patch`),
    /// and Anthropic-compatible Messages, with `prompt_cache_key` routing and
    /// implicit TTL caching.
    pub const KIMI: Self = Self {
        provider: ModelProvider::Kimi,
        backends: ProviderBackends {
            chat_completions: true,
            responses: Some(ResponsesDialect::Kimi),
            messages: true,
            google_ai_studio: false,
        },
        preferred_backend: ApiBackend::ChatCompletions,
        code_mode_transport: CodeModeTransport::FunctionEnvelope,
        allows_custom_apply_patch: true,
        hosted_tool_dialect: Some(HostedToolDialect::OpenAi),
        native_web_search: false,
        prompt_cache: PromptCachePolicy {
            implicit_prefix_cache: true,
            explicit_messages_cache_control: true,
            explicit_chat_cache_control: false,
            cache_key_mode: PromptCacheKeyMode::ResponsesAndChat,
            uses_session_affinity_headers: false,
            supports_cache_retention_24h: false,
        },
        tool_search: ToolSearchCapability::ClientSideOnly,
        remote_compaction: RemoteCompactionKind::None,
        requires_inline_data_url_images: true,
        request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
        session_auth: BuiltInSessionAuthKind::ApiKeyOnly,
        xai_services: XaiServicePolicy::Denied,
    };

    /// Fireworks AI inference API. Chat Completions with replica-local prompt
    /// caching via `x-session-affinity` and `prompt_cache_key`.
    pub const FIREWORKS: Self = Self {
        provider: ModelProvider::Fireworks,
        backends: ProviderBackends {
            chat_completions: true,
            responses: None,
            messages: true,
            google_ai_studio: false,
        },
        preferred_backend: ApiBackend::ChatCompletions,
        code_mode_transport: CodeModeTransport::Unsupported,
        allows_custom_apply_patch: false,
        hosted_tool_dialect: None,
        native_web_search: false,
        prompt_cache: PromptCachePolicy {
            implicit_prefix_cache: true,
            explicit_messages_cache_control: false,
            explicit_chat_cache_control: false,
            cache_key_mode: PromptCacheKeyMode::ResponsesAndChat,
            uses_session_affinity_headers: true,
            supports_cache_retention_24h: false,
        },
        tool_search: ToolSearchCapability::ClientSideOnly,
        remote_compaction: RemoteCompactionKind::None,
        requires_inline_data_url_images: false,
        request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
        session_auth: BuiltInSessionAuthKind::ApiKeyOnly,
        xai_services: XaiServicePolicy::Denied,
    };

    /// DeepSeek's direct inference API. Both `deepseek-flash` and
    /// `deepseek-v4-pro` support stateless Responses (with freeform
    /// `apply_patch`), disk KV prefix caching, and OpenAI-shaped hosted
    /// `web_search` on `deepseek-v4-pro`.
    pub const DEEPSEEK: Self = Self {
        provider: ModelProvider::DeepSeek,
        backends: ProviderBackends {
            chat_completions: true,
            responses: Some(ResponsesDialect::DeepSeek),
            messages: true,
            google_ai_studio: false,
        },
        preferred_backend: ApiBackend::Responses,
        code_mode_transport: CodeModeTransport::FunctionEnvelope,
        allows_custom_apply_patch: true,
        hosted_tool_dialect: Some(HostedToolDialect::OpenAi),
        native_web_search: true,
        prompt_cache: PromptCachePolicy {
            implicit_prefix_cache: true,
            explicit_messages_cache_control: false,
            explicit_chat_cache_control: false,
            cache_key_mode: PromptCacheKeyMode::None,
            uses_session_affinity_headers: false,
            supports_cache_retention_24h: false,
        },
        tool_search: ToolSearchCapability::OpenAiResponsesToolSearch,
        remote_compaction: RemoteCompactionKind::None,
        requires_inline_data_url_images: false,
        request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
        session_auth: BuiltInSessionAuthKind::ApiKeyOnly,
        xai_services: XaiServicePolicy::Denied,
    };

    /// Meta Model API (Muse Wonder / Muse Spark / Muse Ember). Stateless
    /// Responses (recommended) plus Chat Completions & Messages, with encrypted
    /// reasoning replay, `prompt_cache_key`, `24h` retention, native
    /// `web_search`, and native `tool_search`.
    pub const META: Self = Self {
        provider: ModelProvider::Meta,
        backends: ProviderBackends {
            chat_completions: true,
            responses: Some(ResponsesDialect::Meta),
            messages: true,
            google_ai_studio: false,
        },
        preferred_backend: ApiBackend::Responses,
        code_mode_transport: CodeModeTransport::FunctionEnvelope,
        allows_custom_apply_patch: true,
        hosted_tool_dialect: Some(HostedToolDialect::OpenAi),
        native_web_search: true,
        prompt_cache: PromptCachePolicy {
            implicit_prefix_cache: true,
            explicit_messages_cache_control: true,
            explicit_chat_cache_control: false,
            cache_key_mode: PromptCacheKeyMode::ResponsesAndChat,
            uses_session_affinity_headers: false,
            supports_cache_retention_24h: true,
        },
        tool_search: ToolSearchCapability::OpenAiResponsesToolSearch,
        remote_compaction: RemoteCompactionKind::None,
        requires_inline_data_url_images: false,
        request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
        session_auth: BuiltInSessionAuthKind::ApiKeyOnly,
        xai_services: XaiServicePolicy::Denied,
    };

    /// OpenCode Go routes individual models over protocol-partitioned
    /// Chat Completions, OpenAI Responses, Anthropic Messages, or Google AI
    /// Studio endpoints while sharing one provider API key and requiring
    /// `x-opencode-session`.
    pub const OPEN_CODE_GO: Self = Self {
        provider: ModelProvider::OpenCodeGo,
        backends: ProviderBackends {
            chat_completions: true,
            responses: Some(ResponsesDialect::OpenCodeGo),
            messages: true,
            google_ai_studio: true,
        },
        preferred_backend: ApiBackend::ChatCompletions,
        code_mode_transport: CodeModeTransport::FunctionEnvelope,
        allows_custom_apply_patch: false,
        hosted_tool_dialect: None,
        native_web_search: false,
        prompt_cache: PromptCachePolicy {
            implicit_prefix_cache: true,
            explicit_messages_cache_control: true,
            explicit_chat_cache_control: false,
            cache_key_mode: PromptCacheKeyMode::ResponsesOnly,
            uses_session_affinity_headers: true,
            supports_cache_retention_24h: false,
        },
        tool_search: ToolSearchCapability::AnthropicMessagesToolSearch,
        remote_compaction: RemoteCompactionKind::None,
        requires_inline_data_url_images: false,
        request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
        session_auth: BuiltInSessionAuthKind::ApiKeyOnly,
        xai_services: XaiServicePolicy::Denied,
    };

    /// Wafer AI's OpenAI-compatible Chat Completions API with automatic GPU
    /// prefix caching and zero data retention by default.
    pub const WAFER: Self = Self {
        provider: ModelProvider::Wafer,
        backends: ProviderBackends {
            chat_completions: true,
            responses: None,
            messages: false,
            google_ai_studio: false,
        },
        preferred_backend: ApiBackend::ChatCompletions,
        code_mode_transport: CodeModeTransport::Unsupported,
        allows_custom_apply_patch: false,
        hosted_tool_dialect: None,
        native_web_search: false,
        prompt_cache: PromptCachePolicy {
            implicit_prefix_cache: true,
            explicit_messages_cache_control: false,
            explicit_chat_cache_control: false,
            cache_key_mode: PromptCacheKeyMode::None,
            uses_session_affinity_headers: false,
            supports_cache_retention_24h: false,
        },
        tool_search: ToolSearchCapability::ClientSideOnly,
        remote_compaction: RemoteCompactionKind::None,
        requires_inline_data_url_images: false,
        request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
        session_auth: BuiltInSessionAuthKind::ApiKeyOnly,
        xai_services: XaiServicePolicy::Denied,
    };

    /// Z AI's OpenAI-compatible Chat Completions API (GLM Coding Plan
    /// endpoint by default) with automatic prefix caching, preserved thinking
    /// (`clear_thinking: false`), and `tool_stream: true`.
    pub const ZAI: Self = Self {
        provider: ModelProvider::Zai,
        backends: ProviderBackends {
            chat_completions: true,
            responses: None,
            messages: false,
            google_ai_studio: false,
        },
        preferred_backend: ApiBackend::ChatCompletions,
        code_mode_transport: CodeModeTransport::Unsupported,
        allows_custom_apply_patch: false,
        hosted_tool_dialect: None,
        native_web_search: false,
        prompt_cache: PromptCachePolicy {
            implicit_prefix_cache: true,
            explicit_messages_cache_control: false,
            explicit_chat_cache_control: false,
            cache_key_mode: PromptCacheKeyMode::None,
            uses_session_affinity_headers: false,
            supports_cache_retention_24h: false,
        },
        tool_search: ToolSearchCapability::ClientSideOnly,
        remote_compaction: RemoteCompactionKind::None,
        requires_inline_data_url_images: false,
        request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
        session_auth: BuiltInSessionAuthKind::ApiKeyOnly,
        xai_services: XaiServicePolicy::Denied,
    };

    /// RunInfra / RightNow AI OpenAI-compatible Chat Completions (+ optional
    /// Anthropic Messages) with GPU + host_ram prefix caching routed via
    /// `x-session-id` / `x-parent-session-id` / `prompt_cache_key`.
    pub const RUNINFRA: Self = Self {
        provider: ModelProvider::Runinfra,
        backends: ProviderBackends {
            chat_completions: true,
            responses: None,
            messages: true,
            google_ai_studio: false,
        },
        preferred_backend: ApiBackend::ChatCompletions,
        code_mode_transport: CodeModeTransport::Unsupported,
        allows_custom_apply_patch: false,
        hosted_tool_dialect: None,
        native_web_search: false,
        prompt_cache: PromptCachePolicy {
            implicit_prefix_cache: true,
            explicit_messages_cache_control: false,
            explicit_chat_cache_control: false,
            cache_key_mode: PromptCacheKeyMode::ResponsesAndChat,
            uses_session_affinity_headers: true,
            supports_cache_retention_24h: false,
        },
        tool_search: ToolSearchCapability::ClientSideOnly,
        remote_compaction: RemoteCompactionKind::None,
        requires_inline_data_url_images: false,
        request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
        session_auth: BuiltInSessionAuthKind::ApiKeyOnly,
        xai_services: XaiServicePolicy::Denied,
    };

    /// Google Gemini API / AI Studio native REST (`GoogleAiStudio`, preferred)
    /// and OpenAI-compatible Chat Completions. Supports implicit prefix caching,
    /// `thoughtSignature` replay, `thinkingLevel`, and native `googleSearch` /
    /// `urlContext` grounding on `GoogleAiStudio`.
    pub const GEMINI: Self = Self {
        provider: ModelProvider::Gemini,
        backends: ProviderBackends {
            chat_completions: true,
            responses: None,
            messages: false,
            google_ai_studio: true,
        },
        preferred_backend: ApiBackend::GoogleAiStudio,
        code_mode_transport: CodeModeTransport::Unsupported,
        allows_custom_apply_patch: false,
        hosted_tool_dialect: Some(HostedToolDialect::Google),
        native_web_search: true,
        prompt_cache: PromptCachePolicy {
            implicit_prefix_cache: true,
            explicit_messages_cache_control: false,
            explicit_chat_cache_control: false,
            cache_key_mode: PromptCacheKeyMode::None,
            uses_session_affinity_headers: false,
            supports_cache_retention_24h: false,
        },
        tool_search: ToolSearchCapability::ClientSideOnly,
        remote_compaction: RemoteCompactionKind::None,
        requires_inline_data_url_images: false,
        request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
        session_auth: BuiltInSessionAuthKind::ApiKeyOnly,
        xai_services: XaiServicePolicy::Denied,
    };

    /// OpenRouter gateway: Chat Completions, stateless Responses (`/api/v1/responses`),
    /// and Anthropic Messages, with sticky session routing (`session_id` +
    /// `x-session-id`), top-level automatic `cache_control`, `reasoning_details`
    /// round-tripping, and native `openrouter:web_search` / `openrouter:tool_search`.
    pub const OPENROUTER: Self = Self {
        provider: ModelProvider::OpenRouter,
        backends: ProviderBackends {
            chat_completions: true,
            responses: Some(ResponsesDialect::OpenRouter),
            messages: true,
            google_ai_studio: false,
        },
        preferred_backend: ApiBackend::ChatCompletions,
        code_mode_transport: CodeModeTransport::FunctionEnvelope,
        allows_custom_apply_patch: false,
        hosted_tool_dialect: Some(HostedToolDialect::OpenRouter),
        native_web_search: false,
        prompt_cache: PromptCachePolicy {
            implicit_prefix_cache: true,
            explicit_messages_cache_control: true,
            explicit_chat_cache_control: true,
            cache_key_mode: PromptCacheKeyMode::ChatSessionIdAndResponses,
            uses_session_affinity_headers: true,
            supports_cache_retention_24h: false,
        },
        tool_search: ToolSearchCapability::OpenRouterToolSearch,
        remote_compaction: RemoteCompactionKind::None,
        requires_inline_data_url_images: false,
        request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
        session_auth: BuiltInSessionAuthKind::ApiKeyOnly,
        xai_services: XaiServicePolicy::Denied,
    };

    /// A user-supplied server address reached with the model's own API key.
    ///
    /// Fail-closed by default: no first-party credentials, no `x-grok-*`
    /// metadata, no redirects, and vendor extensions are strictly opt-in via
    /// per-model [`ModelWireCapabilities`].
    pub const CUSTOM: Self = Self {
        provider: ModelProvider::Custom,
        backends: ProviderBackends {
            chat_completions: true,
            responses: Some(ResponsesDialect::OpenAi),
            messages: true,
            google_ai_studio: true,
        },
        preferred_backend: ApiBackend::ChatCompletions,
        code_mode_transport: CodeModeTransport::Unsupported,
        allows_custom_apply_patch: false,
        hosted_tool_dialect: None,
        native_web_search: false,
        prompt_cache: PromptCachePolicy {
            implicit_prefix_cache: false,
            explicit_messages_cache_control: true,
            explicit_chat_cache_control: false,
            cache_key_mode: PromptCacheKeyMode::None,
            uses_session_affinity_headers: false,
            supports_cache_retention_24h: false,
        },
        tool_search: ToolSearchCapability::ClientSideOnly,
        remote_compaction: RemoteCompactionKind::None,
        requires_inline_data_url_images: false,
        request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
        session_auth: BuiltInSessionAuthKind::ApiKeyOnly,
        xai_services: XaiServicePolicy::Denied,
    };

    pub const fn id(self) -> &'static str {
        self.provider.as_str()
    }

    pub const fn name(self) -> &'static str {
        self.provider.name()
    }

    pub const fn is_xai(self) -> bool {
        self.provider.is_xai()
    }

    pub const fn is_codex(self) -> bool {
        self.provider.is_codex()
    }

    pub const fn is_kimi(self) -> bool {
        self.provider.is_kimi()
    }

    pub const fn is_fireworks(self) -> bool {
        self.provider.is_fireworks()
    }

    pub const fn is_deepseek(self) -> bool {
        self.provider.is_deepseek()
    }

    pub const fn is_meta(self) -> bool {
        self.provider.is_meta()
    }

    pub const fn is_open_code_go(self) -> bool {
        self.provider.is_open_code_go()
    }

    pub const fn is_wafer(self) -> bool {
        self.provider.is_wafer()
    }

    pub const fn is_zai(self) -> bool {
        self.provider.is_zai()
    }

    pub const fn is_runinfra(self) -> bool {
        self.provider.is_runinfra()
    }

    pub const fn is_gemini(self) -> bool {
        self.provider.is_gemini()
    }

    pub const fn is_open_router(self) -> bool {
        self.provider.is_open_router()
    }

    pub const fn is_custom(self) -> bool {
        self.provider.is_custom()
    }

    pub const fn allows_xai_services(self) -> bool {
        self.xai_services.allows()
    }

    pub const fn has_native_web_search(self) -> bool {
        self.native_web_search
    }

    pub const fn supports_backend(self, backend: &ApiBackend) -> bool {
        self.backends.supports(backend)
    }

    pub const fn responses_dialect(self) -> Option<ResponsesDialect> {
        self.backends.responses
    }

    /// Whether this provider + backend supports native JSON Schema structured
    /// output alongside tools without returning HTTP 400.
    ///
    /// DeepSeek Chat Completions and Z AI Chat Completions only support
    /// `json_object`, not `json_schema`, so callers must fall back to the
    /// `StructuredOutput` tool there (while DeepSeek Responses and Google AI
    /// Studio support native JSON schemas).
    pub const fn supports_native_json_schema(self, backend: &ApiBackend) -> bool {
        match backend {
            ApiBackend::Messages => false,
            ApiBackend::Responses | ApiBackend::GoogleAiStudio => true,
            ApiBackend::ChatCompletions => {
                !matches!(self.provider, ModelProvider::DeepSeek | ModelProvider::Zai)
            }
        }
    }

    /// Whether `ConversationRequest::prompt_cache_key` reaches the wire on
    /// this `(provider, backend)` route.
    pub const fn forwards_prompt_cache_key(self, backend: &ApiBackend) -> bool {
        match (self.prompt_cache.cache_key_mode, backend) {
            (PromptCacheKeyMode::ResponsesOnly, ApiBackend::Responses) => true,
            (
                PromptCacheKeyMode::ResponsesAndChat
                | PromptCacheKeyMode::ChatSessionIdAndResponses,
                ApiBackend::Responses | ApiBackend::ChatCompletions,
            ) => true,
            _ => false,
        }
    }

    /// Provider-aware request-body byte cap when a model sets no explicit
    /// `max_request_bytes`.
    pub const fn default_max_request_bytes(self, backend: &ApiBackend) -> NonZeroU64 {
        match (self.provider, backend) {
            (_, ApiBackend::GoogleAiStudio) => NonZeroU64::new(20 * 1024 * 1024).unwrap(),
            (_, ApiBackend::Messages) => NonZeroU64::new(30_000_000).unwrap(),
            (ModelProvider::DeepSeek, _) => NonZeroU64::new(48 * 1024 * 1024).unwrap(),
            (ModelProvider::Runinfra, _) => NonZeroU64::new(33_488_896).unwrap(),
            _ => backend.default_max_request_bytes(),
        }
    }

    /// Whether this provider's Responses stream parser should ignore unknown
    /// future top-level `response.*` SSE events rather than aborting the turn.
    pub const fn tolerates_unknown_response_events(self) -> bool {
        self.backends.responses.is_some()
    }
}

impl ModelProvider {
    /// Stable provider identifier used in configuration and persistence.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Xai => "xai",
            Self::Codex => "codex",
            Self::Kimi => "kimi",
            Self::Fireworks => "fireworks",
            Self::DeepSeek => "deepseek",
            Self::Meta => "meta",
            Self::OpenCodeGo => "opencode_go",
            Self::Wafer => "wafer",
            Self::Zai => "zai",
            Self::Runinfra => "runinfra",
            Self::Gemini => "gemini",
            Self::OpenRouter => "openrouter",
            Self::Custom => "custom",
        }
    }

    /// Human-readable provider name for UI and diagnostics.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Xai => "xAI",
            Self::Codex => "OpenAI Codex",
            Self::Kimi => "Kimi",
            Self::Fireworks => "Fireworks AI",
            Self::DeepSeek => "DeepSeek",
            Self::Meta => "Meta API",
            Self::OpenCodeGo => "OpenCode Go",
            Self::Wafer => "Wafer AI",
            Self::Zai => "Z AI",
            Self::Runinfra => "RunInfra",
            Self::Gemini => "Google Gemini",
            Self::OpenRouter => "OpenRouter",
            Self::Custom => "Custom endpoint",
        }
    }

    pub const fn is_xai(self) -> bool {
        matches!(self, Self::Xai)
    }

    /// Whether this provider's Responses dialect accepts the xAI-only
    /// `stream_tool_calls: true` request field.
    ///
    /// Codex, DeepSeek, Meta, Kimi, OpenCode Go, and OpenRouter already stream
    /// `function_call_arguments.delta` without a flag. Chat Completions and
    /// Messages stream argument fragments as part of their native protocols.
    /// Injecting the xAI field on those hosts can 400.
    pub const fn supports_stream_tool_calls_request(self, backend: ApiBackend) -> bool {
        matches!(self, Self::Xai) && matches!(backend, ApiBackend::Responses)
    }

    pub const fn is_codex(self) -> bool {
        matches!(self, Self::Codex)
    }

    pub const fn is_kimi(self) -> bool {
        matches!(self, Self::Kimi)
    }

    pub const fn is_fireworks(self) -> bool {
        matches!(self, Self::Fireworks)
    }

    pub const fn is_deepseek(self) -> bool {
        matches!(self, Self::DeepSeek)
    }

    pub const fn is_meta(self) -> bool {
        matches!(self, Self::Meta)
    }

    pub const fn is_open_code_go(self) -> bool {
        matches!(self, Self::OpenCodeGo)
    }

    pub const fn is_wafer(self) -> bool {
        matches!(self, Self::Wafer)
    }

    pub const fn is_zai(self) -> bool {
        matches!(self, Self::Zai)
    }

    pub const fn is_runinfra(self) -> bool {
        matches!(self, Self::Runinfra)
    }

    pub const fn is_gemini(self) -> bool {
        matches!(self, Self::Gemini)
    }

    pub const fn is_open_router(self) -> bool {
        matches!(self, Self::OpenRouter)
    }

    /// Whether this provider is a user-supplied server address with
    /// user-supplied credentials, and therefore must never receive
    /// first-party credentials, hosted tools, or xAI request metadata.
    pub const fn is_custom(self) -> bool {
        matches!(self, Self::Custom)
    }

    /// Return the built-in provider's complete behavior policy.
    pub const fn profile(self) -> ProviderProfile {
        match self {
            Self::Xai => ProviderProfile::XAI,
            Self::Codex => ProviderProfile::CODEX,
            Self::Kimi => ProviderProfile::KIMI,
            Self::Fireworks => ProviderProfile::FIREWORKS,
            Self::DeepSeek => ProviderProfile::DEEPSEEK,
            Self::Meta => ProviderProfile::META,
            Self::OpenCodeGo => ProviderProfile::OPEN_CODE_GO,
            Self::Wafer => ProviderProfile::WAFER,
            Self::Zai => ProviderProfile::ZAI,
            Self::Runinfra => ProviderProfile::RUNINFRA,
            Self::Gemini => ProviderProfile::GEMINI,
            Self::OpenRouter => ProviderProfile::OPENROUTER,
            Self::Custom => ProviderProfile::CUSTOM,
        }
    }
}

/// How client-executed tools are exposed to the model.
///
/// This selector is shared by model metadata, session resolution, and the
/// sampling transport. `Direct` exposes ordinary tools only; code-mode
/// variants add the Code Mode control surface. The provider's
/// [`CodeModeTransport`] independently selects its native wire representation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolMode {
    #[default]
    Direct,
    CodeMode,
    CodeModeOnly,
}

impl ApiBackend {
    /// Whether the backend enforces a response JSON schema natively alongside
    /// tool calls. Prefer [`ProviderProfile::supports_native_json_schema`] when
    /// the active provider is known (DeepSeek and Z AI Chat Completions do not
    /// accept `json_schema`).
    pub fn supports_native_schema(&self) -> bool {
        matches!(
            self,
            Self::ChatCompletions | Self::Responses | Self::GoogleAiStudio
        )
    }

    pub fn requires_reasoning_strip(&self) -> bool {
        matches!(self, Self::Messages)
    }

    /// Whether [`ConversationRequest::prompt_cache_key`] reaches the wire at
    /// the protocol level (Chat Completions & Responses both carry the field,
    /// gated by each provider's [`PromptCachePolicy`]).
    pub fn forwards_prompt_cache_key(&self) -> bool {
        matches!(self, Self::Responses | Self::ChatCompletions)
    }

    /// Request-body cap the hosts speaking this protocol enforce; the budget when a model sets no `max_request_bytes`.
    /// The xAI inference proxy rejects bodies over 50 MiB (nginx `proxy-body-size`); Messages API hosts reject bodies over 30 MB; Google AI Studio rejects inline payloads over 20 MB.
    pub const fn default_max_request_bytes(&self) -> NonZeroU64 {
        match self {
            Self::ChatCompletions | Self::Responses => NonZeroU64::new(50 * 1024 * 1024).unwrap(),
            Self::Messages => NonZeroU64::new(30_000_000).unwrap(),
            Self::GoogleAiStudio => NonZeroU64::new(20 * 1024 * 1024).unwrap(),
        }
    }
}

/// Sampling client configuration (API key excluded — that stays in the client).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SamplingConfig {
    pub base_url: String,
    pub model: String,
    pub max_completion_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    /// Which API backend to use for this model
    #[serde(default)]
    pub api_backend: ApiBackend,
    /// First-party provider contract used for hosted-tool filtering.
    #[serde(default)]
    pub provider: ModelProvider,
    /// Extra headers to send with requests (e.g., for BYOK scenarios).
    #[serde(default, skip_serializing_if = "indexmap::IndexMap::is_empty")]
    pub extra_headers: indexmap::IndexMap<String, String>,
    /// Query parameters folded into every request URL (percent-encoded).
    #[serde(default, skip_serializing_if = "indexmap::IndexMap::is_empty")]
    pub query_params: indexmap::IndexMap<String, String>,
    /// Header name to environment variable; only the mapping persists, not the
    /// resolved secret.
    #[serde(default, skip_serializing_if = "indexmap::IndexMap::is_empty")]
    pub env_http_headers: indexmap::IndexMap<String, String>,
    /// Total context window size in tokens. Used for auto-compact thresholds.
    pub context_window: NonZeroU64,
    /// Provider request-body cap, already defaulted from `api_backend` by model resolution; `None` budgets to 50 MiB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_request_bytes: Option<NonZeroU64>,
    /// Reasoning effort level for reasoning models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Responses API `service_tier` request value (`priority`, `flex`, …).
    /// `None` omits the field (standard routing).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    /// When `Some`, an explicit per-model override for requesting incremental
    /// tool-call argument deltas. `None` inherits the live UI preference.
    /// The sampler still injects the xAI-only `stream_tool_calls` request
    /// field only for providers that advertise support.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_tool_calls: Option<bool>,
}

/// Whether a Responses request should include `stream_tool_calls: true`.
pub fn should_inject_stream_tool_calls(
    requested: bool,
    provider: ModelProvider,
    backend: ApiBackend,
) -> bool {
    requested && provider.supports_stream_tool_calls_request(backend)
}

// ============ Responses API wrapper ============

/// Wrapper around `async_openai::types::responses::CreateResponse` that adds
/// custom header fields for xAI request tracking, similar to
/// `ChatCompletionRequest`.
#[derive(Debug, Clone, Default)]
pub struct CreateResponseWrapper {
    /// The inner Responses API request.
    pub inner: crate::rs::CreateResponse,

    /// Locally selected effort retained across the async-openai typed boundary.
    /// The transport uses this to encode Codex-only effort variants that the
    /// dependency does not yet model and to select request-scoped policy text.
    pub local_reasoning_effort: Option<ReasoningEffort>,

    /// Custom header: conversation ID for tracking.
    pub x_grok_conv_id: Option<String>,

    /// Custom header: request ID for tracking.
    pub x_grok_req_id: Option<String>,

    pub x_grok_session_id: Option<String>,
    pub x_grok_turn_idx: Option<String>,
    pub x_grok_transient_retry: Option<String>,
    pub x_grok_agent_id: Option<String>,
    pub x_grok_deployment_id: Option<String>,
    pub x_grok_user_id: Option<String>,

    /// Prompt-cache identity override (see
    /// `ConversationRequest::x_grok_cache_affinity_id`). Used for
    /// `prompt_cache_key` and session-affinity headers instead of
    /// `x_grok_session_id` when set.
    pub x_grok_cache_affinity_id: Option<String>,

    /// Optional parent session ID for subagent/side-call cache affinity.
    pub x_grok_parent_session_id: Option<String>,

    /// Optional tracing context (e.g., where to persist the finalized request payload).
    pub trace: Option<Box<dyn TraceContext>>,

    /// Provider-specific tool definitions that can't be expressed via
    /// `async_openai`'s `rs::Tool` enum (e.g., `x_search`, `tool_search`). Injected
    /// as raw JSON into the serialized request body's `tools` array.
    pub extra_tool_entries: Vec<serde_json::Value>,

    /// Named custom-output items whose optional `name` field is not modeled by
    /// async-openai 0.33.1. The sampler patches these exact flattened input
    /// positions after typed request serialization.
    pub named_custom_tool_outputs: Vec<crate::NamedCustomToolOutputOccurrence>,

    /// Custom-output images requesting Responses `detail: "original"`, which
    /// async-openai 0.33.1 does not yet model. The sampler restores these exact
    /// content positions after typed request serialization.
    pub original_detail_custom_output_images: Vec<crate::OriginalDetailCustomOutputImageOccurrence>,

    /// Provider-native replacement-history items (Codex/xAI compaction,
    /// `x_search_call`, assistant `phase` patches). The typed request carries
    /// placeholders at these positions; the transport restores the exact raw
    /// items after serialization for the matching provider only.
    pub raw_input_replacements: Vec<crate::RawInputItemReplacement>,
}

impl CreateResponseWrapper {
    /// Create a new wrapper from an existing `CreateResponse`.
    pub fn new(inner: crate::rs::CreateResponse) -> Self {
        Self {
            inner,
            local_reasoning_effort: None,
            x_grok_conv_id: None,
            x_grok_req_id: None,
            x_grok_session_id: None,
            x_grok_turn_idx: None,
            x_grok_transient_retry: None,
            x_grok_agent_id: None,
            x_grok_deployment_id: None,
            x_grok_user_id: None,
            x_grok_cache_affinity_id: None,
            x_grok_parent_session_id: None,
            trace: None,
            extra_tool_entries: vec![],
            named_custom_tool_outputs: vec![],
            original_detail_custom_output_images: vec![],
            raw_input_replacements: vec![],
        }
    }
}

impl From<crate::rs::CreateResponse> for CreateResponseWrapper {
    fn from(inner: crate::rs::CreateResponse) -> Self {
        Self::new(inner)
    }
}

// ============ Messages API wrapper ============

/// Wrapper around `MessagesRequest` that adds custom header fields for xAI
/// request tracking and provider session-affinity routing, analogous to
/// `CreateResponseWrapper`.
#[derive(Debug, Clone, Default)]
pub struct MessagesRequestWrapper {
    /// The inner Messages API request.
    pub inner: crate::messages::MessagesRequest,

    /// Custom header: conversation ID for tracking.
    pub x_grok_conv_id: Option<String>,

    /// Custom header: request ID for tracking.
    pub x_grok_req_id: Option<String>,

    pub x_grok_session_id: Option<String>,
    pub x_grok_turn_idx: Option<String>,
    pub x_grok_transient_retry: Option<String>,
    pub x_grok_agent_id: Option<String>,
    pub x_grok_deployment_id: Option<String>,
    pub x_grok_user_id: Option<String>,
    /// Prompt-cache session affinity override (e.g. `x-opencode-session`, `x-session-affinity`).
    pub x_grok_cache_affinity_id: Option<String>,
    /// Optional parent session ID for subagent/side-call cache affinity.
    pub x_grok_parent_session_id: Option<String>,

    /// Optional tracing context (e.g., where to persist the finalized request payload).
    pub trace: Option<Box<dyn TraceContext>>,
}

impl MessagesRequestWrapper {
    /// Create a new wrapper from an existing `MessagesRequest`.
    pub fn new(inner: crate::messages::MessagesRequest) -> Self {
        Self {
            inner,
            x_grok_conv_id: None,
            x_grok_req_id: None,
            x_grok_session_id: None,
            x_grok_turn_idx: None,
            x_grok_transient_retry: None,
            x_grok_agent_id: None,
            x_grok_deployment_id: None,
            x_grok_user_id: None,
            x_grok_cache_affinity_id: None,
            x_grok_parent_session_id: None,
            trace: None,
        }
    }
}

impl From<crate::messages::MessagesRequest> for MessagesRequestWrapper {
    fn from(inner: crate::messages::MessagesRequest) -> Self {
        Self::new(inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn built_in_provider_profiles_are_complete_and_serde_capable() {
        struct Case {
            provider: ModelProvider,
            id: &'static str,
            name: &'static str,
            backends: ProviderBackends,
            code_mode_transport: CodeModeTransport,
            hosted_tools: Option<HostedToolDialect>,
            native_web_search: bool,
            request_metadata: RequestMetadataPolicy,
            session_auth: BuiltInSessionAuthKind,
            xai_services: XaiServicePolicy,
        }

        let cases = [
            Case {
                provider: ModelProvider::Xai,
                id: "xai",
                name: "xAI",
                backends: ProviderBackends {
                    chat_completions: true,
                    responses: Some(ResponsesDialect::Xai),
                    messages: true,
                    google_ai_studio: false,
                },
                code_mode_transport: CodeModeTransport::FunctionEnvelope,
                hosted_tools: Some(HostedToolDialect::Xai),
                native_web_search: true,
                request_metadata: RequestMetadataPolicy::XGrokHeaders,
                session_auth: BuiltInSessionAuthKind::XaiSession,
                xai_services: XaiServicePolicy::Allowed,
            },
            Case {
                provider: ModelProvider::Codex,
                id: "codex",
                name: "OpenAI Codex",
                backends: ProviderBackends {
                    chat_completions: false,
                    responses: Some(ResponsesDialect::Codex),
                    messages: false,
                    google_ai_studio: false,
                },
                code_mode_transport: CodeModeTransport::NativeCustomGrammar,
                hosted_tools: Some(HostedToolDialect::OpenAi),
                native_web_search: true,
                request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
                session_auth: BuiltInSessionAuthKind::CodexOAuth,
                xai_services: XaiServicePolicy::Denied,
            },
            Case {
                provider: ModelProvider::Kimi,
                id: "kimi",
                name: "Kimi",
                backends: ProviderBackends {
                    chat_completions: true,
                    responses: Some(ResponsesDialect::Kimi),
                    messages: true,
                    google_ai_studio: false,
                },
                code_mode_transport: CodeModeTransport::FunctionEnvelope,
                hosted_tools: Some(HostedToolDialect::OpenAi),
                native_web_search: false,
                request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
                session_auth: BuiltInSessionAuthKind::ApiKeyOnly,
                xai_services: XaiServicePolicy::Denied,
            },
            Case {
                provider: ModelProvider::Fireworks,
                id: "fireworks",
                name: "Fireworks AI",
                backends: ProviderBackends {
                    chat_completions: true,
                    responses: None,
                    messages: true,
                    google_ai_studio: false,
                },
                code_mode_transport: CodeModeTransport::Unsupported,
                hosted_tools: None,
                native_web_search: false,
                request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
                session_auth: BuiltInSessionAuthKind::ApiKeyOnly,
                xai_services: XaiServicePolicy::Denied,
            },
            Case {
                provider: ModelProvider::DeepSeek,
                id: "deepseek",
                name: "DeepSeek",
                backends: ProviderBackends {
                    chat_completions: true,
                    responses: Some(ResponsesDialect::DeepSeek),
                    messages: true,
                    google_ai_studio: false,
                },
                code_mode_transport: CodeModeTransport::FunctionEnvelope,
                hosted_tools: Some(HostedToolDialect::OpenAi),
                native_web_search: true,
                request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
                session_auth: BuiltInSessionAuthKind::ApiKeyOnly,
                xai_services: XaiServicePolicy::Denied,
            },
            Case {
                provider: ModelProvider::Meta,
                id: "meta",
                name: "Meta API",
                backends: ProviderBackends {
                    chat_completions: true,
                    responses: Some(ResponsesDialect::Meta),
                    messages: true,
                    google_ai_studio: false,
                },
                code_mode_transport: CodeModeTransport::FunctionEnvelope,
                hosted_tools: Some(HostedToolDialect::OpenAi),
                native_web_search: true,
                request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
                session_auth: BuiltInSessionAuthKind::ApiKeyOnly,
                xai_services: XaiServicePolicy::Denied,
            },
            Case {
                provider: ModelProvider::OpenCodeGo,
                id: "opencode_go",
                name: "OpenCode Go",
                backends: ProviderBackends {
                    chat_completions: true,
                    responses: Some(ResponsesDialect::OpenCodeGo),
                    messages: true,
                    google_ai_studio: true,
                },
                code_mode_transport: CodeModeTransport::FunctionEnvelope,
                hosted_tools: None,
                native_web_search: false,
                request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
                session_auth: BuiltInSessionAuthKind::ApiKeyOnly,
                xai_services: XaiServicePolicy::Denied,
            },
            Case {
                provider: ModelProvider::Wafer,
                id: "wafer",
                name: "Wafer AI",
                backends: ProviderBackends {
                    chat_completions: true,
                    responses: None,
                    messages: false,
                    google_ai_studio: false,
                },
                code_mode_transport: CodeModeTransport::Unsupported,
                hosted_tools: None,
                native_web_search: false,
                request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
                session_auth: BuiltInSessionAuthKind::ApiKeyOnly,
                xai_services: XaiServicePolicy::Denied,
            },
            Case {
                provider: ModelProvider::Zai,
                id: "zai",
                name: "Z AI",
                backends: ProviderBackends {
                    chat_completions: true,
                    responses: None,
                    messages: false,
                    google_ai_studio: false,
                },
                code_mode_transport: CodeModeTransport::Unsupported,
                hosted_tools: None,
                native_web_search: false,
                request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
                session_auth: BuiltInSessionAuthKind::ApiKeyOnly,
                xai_services: XaiServicePolicy::Denied,
            },
            Case {
                provider: ModelProvider::Runinfra,
                id: "runinfra",
                name: "RunInfra",
                backends: ProviderBackends {
                    chat_completions: true,
                    responses: None,
                    messages: true,
                    google_ai_studio: false,
                },
                code_mode_transport: CodeModeTransport::Unsupported,
                hosted_tools: None,
                native_web_search: false,
                request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
                session_auth: BuiltInSessionAuthKind::ApiKeyOnly,
                xai_services: XaiServicePolicy::Denied,
            },
            Case {
                provider: ModelProvider::Gemini,
                id: "gemini",
                name: "Google Gemini",
                backends: ProviderBackends {
                    chat_completions: true,
                    responses: None,
                    messages: false,
                    google_ai_studio: true,
                },
                code_mode_transport: CodeModeTransport::Unsupported,
                hosted_tools: Some(HostedToolDialect::Google),
                native_web_search: true,
                request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
                session_auth: BuiltInSessionAuthKind::ApiKeyOnly,
                xai_services: XaiServicePolicy::Denied,
            },
            Case {
                provider: ModelProvider::OpenRouter,
                id: "openrouter",
                name: "OpenRouter",
                backends: ProviderBackends {
                    chat_completions: true,
                    responses: Some(ResponsesDialect::OpenRouter),
                    messages: true,
                    google_ai_studio: false,
                },
                code_mode_transport: CodeModeTransport::FunctionEnvelope,
                hosted_tools: Some(HostedToolDialect::OpenRouter),
                native_web_search: false,
                request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
                session_auth: BuiltInSessionAuthKind::ApiKeyOnly,
                xai_services: XaiServicePolicy::Denied,
            },
            // The BYO endpoint profile: every supported wire protocol, and
            // nothing first-party. Adding a capability here means sending it to
            // infrastructure the user, not Open Grok, operates.
            Case {
                provider: ModelProvider::Custom,
                id: "custom",
                name: "Custom endpoint",
                backends: ProviderBackends {
                    chat_completions: true,
                    responses: Some(ResponsesDialect::OpenAi),
                    messages: true,
                    google_ai_studio: true,
                },
                code_mode_transport: CodeModeTransport::Unsupported,
                hosted_tools: None,
                native_web_search: false,
                request_metadata: RequestMetadataPolicy::StandardHeadersOnly,
                session_auth: BuiltInSessionAuthKind::ApiKeyOnly,
                xai_services: XaiServicePolicy::Denied,
            },
        ];

        for case in cases {
            let profile = case.provider.profile();
            assert_eq!(profile.provider, case.provider);
            assert_eq!(profile.id(), case.id);
            assert_eq!(profile.name(), case.name);
            assert_eq!(profile.backends, case.backends);
            assert_eq!(profile.code_mode_transport, case.code_mode_transport);
            assert_eq!(profile.responses_dialect(), case.backends.responses);
            assert_eq!(profile.hosted_tool_dialect, case.hosted_tools);
            assert_eq!(profile.has_native_web_search(), case.native_web_search);
            assert_eq!(profile.request_metadata, case.request_metadata);
            assert_eq!(profile.session_auth, case.session_auth);
            assert_eq!(profile.xai_services, case.xai_services);
            assert_eq!(profile.is_xai(), case.provider.is_xai());
            assert_eq!(profile.is_codex(), case.provider.is_codex());
            assert_eq!(profile.is_kimi(), case.provider.is_kimi());
            assert_eq!(profile.is_fireworks(), case.provider.is_fireworks());
            assert_eq!(profile.is_deepseek(), case.provider.is_deepseek());
            assert_eq!(profile.is_meta(), case.provider.is_meta());
            assert_eq!(profile.is_open_code_go(), case.provider.is_open_code_go());
            assert_eq!(profile.is_wafer(), case.provider.is_wafer());
            assert_eq!(profile.is_zai(), case.provider.is_zai());
            assert_eq!(profile.is_runinfra(), case.provider.is_runinfra());
            assert_eq!(profile.is_gemini(), case.provider.is_gemini());
            assert_eq!(profile.is_open_router(), case.provider.is_open_router());
            assert_eq!(profile.is_custom(), case.provider.is_custom());
            assert_eq!(profile.allows_xai_services(), case.xai_services.allows());
            assert!(profile.supports_backend(&profile.preferred_backend));
            for backend in [
                ApiBackend::ChatCompletions,
                ApiBackend::Responses,
                ApiBackend::Messages,
                ApiBackend::GoogleAiStudio,
            ] {
                assert_eq!(
                    profile.supports_backend(&backend),
                    case.backends.supports(&backend),
                    "{profile:?} backend {backend:?}"
                );
            }

            let serialized = serde_json::to_value(profile).unwrap();
            let round_trip: ProviderProfile = serde_json::from_value(serialized).unwrap();
            assert_eq!(round_trip, profile);
        }
    }

    #[test]
    fn provider_profile_native_schema_cache_key_and_request_caps() {
        assert!(
            !ModelProvider::DeepSeek
                .profile()
                .supports_native_json_schema(&ApiBackend::ChatCompletions)
        );
        assert!(
            ModelProvider::DeepSeek
                .profile()
                .supports_native_json_schema(&ApiBackend::Responses)
        );
        assert!(
            !ModelProvider::Zai
                .profile()
                .supports_native_json_schema(&ApiBackend::ChatCompletions)
        );
        assert!(
            ModelProvider::Gemini
                .profile()
                .supports_native_json_schema(&ApiBackend::GoogleAiStudio)
        );

        assert!(
            ModelProvider::Xai
                .profile()
                .forwards_prompt_cache_key(&ApiBackend::Responses)
        );
        assert!(
            !ModelProvider::Xai
                .profile()
                .forwards_prompt_cache_key(&ApiBackend::ChatCompletions)
        );
        assert!(
            ModelProvider::Kimi
                .profile()
                .forwards_prompt_cache_key(&ApiBackend::ChatCompletions)
        );
        assert!(
            ModelProvider::Fireworks
                .profile()
                .forwards_prompt_cache_key(&ApiBackend::ChatCompletions)
        );
        assert!(
            ModelProvider::Runinfra
                .profile()
                .forwards_prompt_cache_key(&ApiBackend::ChatCompletions)
        );
        assert!(
            ModelProvider::OpenRouter
                .profile()
                .forwards_prompt_cache_key(&ApiBackend::ChatCompletions)
        );
        assert!(
            !ModelProvider::Zai
                .profile()
                .forwards_prompt_cache_key(&ApiBackend::ChatCompletions)
        );
        assert!(
            !ModelProvider::Custom
                .profile()
                .forwards_prompt_cache_key(&ApiBackend::ChatCompletions)
        );

        assert_eq!(
            ModelProvider::Runinfra
                .profile()
                .default_max_request_bytes(&ApiBackend::ChatCompletions)
                .get(),
            33_488_896
        );
        assert_eq!(
            ModelProvider::DeepSeek
                .profile()
                .default_max_request_bytes(&ApiBackend::ChatCompletions)
                .get(),
            48 * 1024 * 1024
        );
        assert_eq!(
            ModelProvider::Gemini
                .profile()
                .default_max_request_bytes(&ApiBackend::GoogleAiStudio)
                .get(),
            20 * 1024 * 1024
        );
    }

    #[test]
    fn usage_resolved_cost_and_finish_reason_unknown() {
        let mut usage = Usage {
            cost: Some(0.0125),
            ..Default::default()
        };
        assert_eq!(usage.resolved_cost_usd_ticks(), Some(125_000_000));

        usage.cost = None;
        usage.runinfra = Some(RuninfraUsage {
            cost_microcents: Some(500),
            cached_input_tokens: Some(1200),
        });
        // 1 microcent = 1e-8 USD = 100 ticks (1e-10 USD)
        assert_eq!(usage.resolved_cost_usd_ticks(), Some(50_000));

        usage.cost_in_usd_ticks = Some(999);
        assert_eq!(usage.resolved_cost_usd_ticks(), Some(999));

        assert_eq!(
            serde_json::from_str::<FinishReason>("\"error\"").unwrap(),
            FinishReason::Error
        );
        assert_eq!(
            serde_json::from_str::<FinishReason>("\"sensitive\"").unwrap(),
            FinishReason::Sensitive
        );
        assert_eq!(
            serde_json::from_str::<FinishReason>("\"model_context_window_exceeded\"").unwrap(),
            FinishReason::ModelContextWindowExceeded
        );
        assert_eq!(
            serde_json::from_str::<FinishReason>("\"future_provider_reason\"").unwrap(),
            FinishReason::Unknown
        );
    }

    #[test]
    fn stream_tool_calls_request_flag_is_xai_responses_only() {
        for provider in [
            ModelProvider::Xai,
            ModelProvider::Codex,
            ModelProvider::Kimi,
            ModelProvider::Fireworks,
            ModelProvider::DeepSeek,
            ModelProvider::Meta,
            ModelProvider::OpenCodeGo,
            ModelProvider::Wafer,
            ModelProvider::Zai,
            ModelProvider::Runinfra,
            ModelProvider::Gemini,
            ModelProvider::OpenRouter,
            ModelProvider::Custom,
        ] {
            for backend in [
                ApiBackend::ChatCompletions,
                ApiBackend::Responses,
                ApiBackend::Messages,
                ApiBackend::GoogleAiStudio,
            ] {
                let supported = provider == ModelProvider::Xai && backend == ApiBackend::Responses;
                assert_eq!(
                    provider.supports_stream_tool_calls_request(backend),
                    supported,
                    "provider {provider:?}, backend {backend:?}"
                );
                assert_eq!(
                    should_inject_stream_tool_calls(true, provider, backend),
                    supported,
                    "provider {provider:?}, backend {backend:?}"
                );
                assert!(!should_inject_stream_tool_calls(false, provider, backend));
            }
        }
    }

    #[test]
    fn api_key_only_auth_kind_has_no_built_in_session_identity() {
        let kind = BuiltInSessionAuthKind::ApiKeyOnly;
        assert!(kind.is_api_key_only());
        assert!(!kind.is_xai());
        assert!(!kind.is_codex());
        assert_eq!(kind.as_str(), "api_key_only");
        assert_eq!(serde_json::to_value(kind).unwrap(), json!("api_key_only"));
    }

    #[test]
    fn reasoning_effort_serde_lowercase_round_trip() {
        for v in [
            ReasoningEffort::None,
            ReasoningEffort::Minimal,
            ReasoningEffort::Low,
            ReasoningEffort::Medium,
            ReasoningEffort::High,
            ReasoningEffort::Xhigh,
            ReasoningEffort::Max,
            ReasoningEffort::Ultra,
        ] {
            let json = serde_json::to_string(&v).unwrap();
            assert_eq!(json, format!("\"{}\"", v.as_str()), "serialize {v:?}");
            let back: ReasoningEffort = serde_json::from_str(&json).unwrap();
            assert_eq!(back, v, "round-trip {v:?}");
        }
        assert!(serde_json::from_str::<ReasoningEffort>("\"BOGUS\"").is_err());
    }

    #[test]
    fn openrouter_reasoning_fields_deserialize_without_alias_collisions() {
        let delta: ChatChunkDelta = serde_json::from_value(json!({
            "role": "assistant",
            "reasoning": "gateway thoughts"
        }))
        .expect("OpenRouter delta.reasoning deserializes");
        assert!(delta.reasoning_content.is_none());
        assert_eq!(delta.reasoning.as_deref(), Some("gateway thoughts"));
        assert_eq!(delta.reasoning_text(), "gateway thoughts");

        let message: ChatResponseMessage = serde_json::from_value(json!({
            "role": "assistant",
            "content": "answer",
            "reasoning": "non-stream thoughts",
            "tool_calls": [{
                "id": "call_lookup",
                "type": "function",
                "function": {"name": "lookup", "arguments": "{}"}
            }],
            "citations": ["https://example.test/reference"]
        }))
        .expect("OpenRouter message.reasoning deserializes");
        assert_eq!(message.content.as_deref(), Some("answer"));
        assert_eq!(
            message.reasoning_content.as_deref(),
            Some("non-stream thoughts")
        );
        assert_eq!(message.tool_calls[0].function.name, "lookup");
        assert_eq!(
            message.citations.as_ref().unwrap()[0],
            "https://example.test/reference"
        );

        for (content, expected) in [
            (Some("preferred thoughts"), "preferred thoughts"),
            (Some(""), "gateway thoughts"),
            (None, "gateway thoughts"),
        ] {
            let wire = json!({
                "role": "assistant",
                "reasoning_content": content,
                "reasoning": "gateway thoughts"
            });
            let delta: ChatChunkDelta = serde_json::from_value(wire.clone())
                .expect("both delta reasoning fields deserialize");
            assert_eq!(delta.reasoning_text(), expected);
            let message: ChatResponseMessage =
                serde_json::from_value(wire).expect("both message reasoning fields deserialize");
            assert_eq!(message.reasoning_content.as_deref(), Some(expected));
        }
    }

    #[test]
    fn reasoning_effort_from_str_keeps_max_and_ultra_distinct() {
        assert_eq!(
            "max".parse::<ReasoningEffort>().unwrap(),
            ReasoningEffort::Max
        );
        assert_eq!(
            "MAX".parse::<ReasoningEffort>().unwrap(),
            ReasoningEffort::Max
        );
        assert_eq!(
            "xhigh".parse::<ReasoningEffort>().unwrap(),
            ReasoningEffort::Xhigh
        );
        assert_eq!(
            "ultra".parse::<ReasoningEffort>().unwrap(),
            ReasoningEffort::Ultra
        );
        assert_eq!(ReasoningEffort::Xhigh.as_str(), "xhigh");
        assert_eq!(ReasoningEffort::Max.as_str(), "max");
        assert_eq!(ReasoningEffort::Ultra.as_str(), "ultra");
    }

    #[test]
    fn parse_canonical_effort_token_helper() {
        assert_eq!(
            parse_canonical_effort_token("max"),
            Some(ReasoningEffort::Max)
        );
        assert_eq!(
            parse_canonical_effort_token("ultra"),
            Some(ReasoningEffort::Ultra)
        );
        assert_eq!(
            parse_canonical_effort_token("high"),
            Some(ReasoningEffort::High)
        );
        assert!(parse_canonical_effort_token("deep").is_none());
        assert!(parse_canonical_effort_token("bogus").is_none());
    }

    #[test]
    fn reasoning_effort_option_deserializes_bare_string() {
        let opt: ReasoningEffortOption = serde_json::from_value(json!("xhigh")).unwrap();
        assert_eq!(
            opt,
            ReasoningEffortOption {
                id: "xhigh".to_string(),
                value: ReasoningEffort::Xhigh,
                label: "X-High".to_string(),
                description: None,
                default: false,
            }
        );
    }

    #[test]
    fn reasoning_effort_option_table_defaults_id_and_label_from_value() {
        let opt: ReasoningEffortOption =
            serde_json::from_value(json!({ "value": "high" })).unwrap();
        assert_eq!(opt.id, "high");
        assert_eq!(opt.label, "High");
        assert_eq!(opt.value, ReasoningEffort::High);
        assert!(!opt.default);
    }

    #[test]
    fn reasoning_effort_option_table_honors_explicit_fields() {
        let opt: ReasoningEffortOption = serde_json::from_value(json!({
            "id": "deep",
            "value": "xhigh",
            "label": "Deep",
            "description": "Maximum reasoning",
            "default": true,
        }))
        .unwrap();
        assert_eq!(opt.id, "deep");
        assert_eq!(opt.value, ReasoningEffort::Xhigh);
        assert_eq!(opt.label, "Deep");
        assert_eq!(opt.description.as_deref(), Some("Maximum reasoning"));
        assert!(opt.default);
    }

    #[test]
    fn parse_reasoning_efforts_meta_absent_is_none() {
        assert!(parse_reasoning_efforts_meta(None).is_none());
        assert!(
            parse_reasoning_efforts_meta(Some(json!({ "agentType": "grok" }).as_object().unwrap()))
                .is_none()
        );
    }

    #[test]
    fn parse_reasoning_efforts_meta_skips_invalid_value() {
        let meta = json!({
            REASONING_EFFORTS_META_KEY: [
                { "value": "high" },
                { "value": "quantum" },
                "low",
            ]
        })
        .as_object()
        .cloned()
        .unwrap();
        let parsed = parse_reasoning_efforts_meta(Some(&meta)).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].value, ReasoningEffort::High);
        assert_eq!(parsed[1].value, ReasoningEffort::Low);
    }

    #[test]
    fn parse_reasoning_efforts_meta_present_but_unusable_is_none() {
        // Explicit empty, non-array, and all-entries-skip-invalidated all collapse
        // to `None` so consumers fall back exactly as they do for an absent key.
        for meta in [
            json!({ REASONING_EFFORTS_META_KEY: [] }),
            json!({ REASONING_EFFORTS_META_KEY: "nope" }),
            json!({ REASONING_EFFORTS_META_KEY: [{ "value": "quantum" }] }),
        ] {
            let meta = meta.as_object().cloned().unwrap();
            assert!(
                parse_reasoning_efforts_meta(Some(&meta)).is_none(),
                "expected None for {meta:?}"
            );
        }
    }

    #[test]
    fn reasoning_efforts_meta_value_round_trips() {
        let opts = vec![
            ReasoningEffortOption {
                id: "deep".to_string(),
                value: ReasoningEffort::Xhigh,
                label: "Deep".to_string(),
                description: Some("Maximum reasoning".to_string()),
                default: true,
            },
            ReasoningEffortOption {
                id: "balanced".to_string(),
                value: ReasoningEffort::Medium,
                label: "Balanced".to_string(),
                description: None,
                default: false,
            },
        ];
        let meta = json!({ REASONING_EFFORTS_META_KEY: reasoning_efforts_meta_value(&opts) })
            .as_object()
            .cloned()
            .unwrap();
        assert_eq!(parse_reasoning_efforts_meta(Some(&meta)).unwrap(), opts);
    }

    #[test]
    fn compactions_remaining_resolve_covers_all_variants() {
        assert_eq!(CompactionsRemaining::Dynamic(false).resolve(false), None);
        assert_eq!(CompactionsRemaining::Dynamic(false).resolve(true), None);
        assert_eq!(CompactionsRemaining::Dynamic(true).resolve(false), Some(1));
        assert_eq!(CompactionsRemaining::Dynamic(true).resolve(true), Some(0));
        assert_eq!(CompactionsRemaining::Fixed(1).resolve(false), Some(1));
        assert_eq!(CompactionsRemaining::Fixed(1).resolve(true), Some(1));
    }

    #[test]
    fn compactions_remaining_untagged_serde_prefers_dynamic_for_bools() {
        assert_eq!(
            serde_json::from_str::<CompactionsRemaining>("true").unwrap(),
            CompactionsRemaining::Dynamic(true)
        );
        assert_eq!(
            serde_json::from_str::<CompactionsRemaining>("false").unwrap(),
            CompactionsRemaining::Dynamic(false)
        );
        assert_eq!(
            serde_json::from_str::<CompactionsRemaining>("1").unwrap(),
            CompactionsRemaining::Fixed(1)
        );
    }

    #[test]
    fn parse_reasoning_effort_meta_handles_all_inputs() {
        let as_map = |v: serde_json::Value| v.as_object().cloned().unwrap();
        assert_eq!(parse_reasoning_effort_meta(None), None);
        let empty = as_map(serde_json::json!({}));
        assert_eq!(parse_reasoning_effort_meta(Some(&empty)), None);
        let ok = as_map(serde_json::json!({"reasoningEffort": "xhigh"}));
        assert_eq!(
            parse_reasoning_effort_meta(Some(&ok)),
            Some(ReasoningEffort::Xhigh)
        );
        let bad_type = as_map(serde_json::json!({"reasoningEffort": 3}));
        assert_eq!(parse_reasoning_effort_meta(Some(&bad_type)), None);
        let ultra = as_map(serde_json::json!({"reasoningEffort": "ULTRA"}));
        assert_eq!(
            parse_reasoning_effort_meta(Some(&ultra)),
            Some(ReasoningEffort::Ultra)
        );
    }

    #[test]
    fn test_chat_text_content_serialization() {
        let test = vec![ChatContentBlock::Text {
            text: "Hello World!".to_string(),
        }];

        let json = serde_json::to_string(&test).unwrap();
        assert_eq!(json, r#"[{"type":"text","text":"Hello World!"}]"#);
    }

    #[test]
    fn test_chat_all_content_serialization() {
        let test = vec![
            ChatContentBlock::ImageUrl {
                image_url: ImageUrl {
                    url: "https://www.test.com".to_string(),
                },
            },
            ChatContentBlock::Text {
                text: "Hello".to_string(),
            },
        ];

        let json = serde_json::to_string(&test).unwrap();
        assert_eq!(
            json,
            r#"[{"type":"image_url","image_url":{"url":"https://www.test.com"}},{"type":"text","text":"Hello"}]"#
        );
    }

    #[test]
    fn test_content_string_deserialization() {
        let expected_contents = vec!["", "Hello world!"];

        for expected_content in expected_contents {
            let json = format!(r#"{{"content":"{}","role":"assistant"}}"#, expected_content);

            let msg: ChatRequestMessage = serde_json::from_str(&json)
                .unwrap_or_else(|_| panic!("Should deserialize {}", expected_content));

            let blocks = msg.content.blocks();
            assert_eq!(blocks.len(), 1);
            match &blocks[0] {
                ChatContentBlock::Text { text } => assert_eq!(text, expected_content),
                _ => panic!("Expected empty Text block"),
            }
        }
    }

    #[test]
    fn test_chat_chunk_delta_deserialize_with_null_tool_calls() {
        let delta_json = r#"{
            "reasoning": null,
            "reasoning_details": [],
            "content": "",
            "function_call": null,
            "refusal": null,
            "role": "assistant",
            "tool_calls": null
        }"#;

        let result = serde_json::from_str::<ChatChunkDelta>(delta_json);
        assert!(result.is_ok(), "Failed to deserialize: {:?}", result.err());

        let delta = result.unwrap();
        assert_eq!(delta.role, Some(Role::Assistant));
        assert_eq!(delta.content, Some("".to_string()));
        assert!(delta.tool_calls.is_empty());
    }

    #[test]
    fn test_chat_completion_chunk_deserializes_without_unused_metadata() {
        let chunk: ChatCompletionChunk = serde_json::from_str(
            r#"{
                "choices": [{
                    "index": 0,
                    "delta": {"role": "assistant", "content": "hello"},
                    "finish_reason": null
                }]
            }"#,
        )
        .expect("OpenAI-compatible streams may omit unused chunk metadata");

        assert!(chunk.id.is_empty());
        assert!(chunk.object.is_empty());
        assert_eq!(chunk.created, 0);
        assert!(chunk.model.is_empty());
        assert_eq!(chunk.choices.len(), 1);
    }

    /// Regression test: cloning `Box<dyn TraceContext>` must not infinitely recurse.
    ///
    /// The blanket `impl<T: Clone + ...> TraceContext for T` applies to
    /// `Box<dyn TraceContext>` itself. Without the explicit dereference in
    /// `Clone for Box<dyn TraceContext>`, `self.clone_box()` resolves to the
    /// blanket impl's method (via auto-deref) instead of dispatching through
    /// the vtable, causing `clone()` → `clone_box()` → `clone()` → stack overflow.
    #[test]
    fn clone_box_dyn_trace_context_does_not_recurse() {
        #[derive(Debug, Clone)]
        struct TestTrace(String);

        let trace: Box<dyn TraceContext> = Box::new(TestTrace("hello".into()));
        let cloned = trace.clone();

        // Verify the clone produced a valid TraceContext with the same data.
        // Note: `as_any()` must be called through `&dyn TraceContext` (not on the Box
        // directly) to use vtable dispatch rather than the blanket impl.
        let inner: &dyn TraceContext = &*trace;
        let original = inner.as_any().downcast_ref::<TestTrace>().unwrap();

        let cloned_inner_ref: &dyn TraceContext = &*cloned;
        let cloned_inner = cloned_inner_ref
            .as_any()
            .downcast_ref::<TestTrace>()
            .unwrap();
        assert_eq!(original.0, cloned_inner.0);
    }

    /// Verify that cloning a `ChatCompletionRequest` with a trace does not recurse.
    #[test]
    fn clone_chat_completion_request_with_trace() {
        #[derive(Debug, Clone)]
        struct TestTrace(String);

        let mut request = ChatCompletionRequest::new("test-model", vec![]);
        request.trace = Some(Box::new(TestTrace("trace-data".into())));

        let cloned = request.clone();
        assert!(cloned.trace.is_some());

        let cloned_trace = cloned.trace.unwrap();
        let inner: &dyn TraceContext = &*cloned_trace;
        let downcast = inner.as_any().downcast_ref::<TestTrace>().unwrap();
        assert_eq!(downcast.0, "trace-data");
    }

    #[test]
    fn tool_mode_serde_and_default_are_stable() {
        assert_eq!(ToolMode::default(), ToolMode::Direct);
        for (mode, wire) in [
            (ToolMode::Direct, r#""direct""#),
            (ToolMode::CodeMode, r#""code_mode""#),
            (ToolMode::CodeModeOnly, r#""code_mode_only""#),
        ] {
            assert_eq!(serde_json::to_string(&mode).unwrap(), wire);
            assert_eq!(serde_json::from_str::<ToolMode>(wire).unwrap(), mode);
        }
    }

    #[test]
    fn reasoning_summary_serde_default_and_wire_omission_are_stable() {
        assert_eq!(ReasoningSummary::default(), ReasoningSummary::Detailed);
        for (summary, wire, value) in [
            (ReasoningSummary::Auto, r#""auto""#, Some("auto")),
            (ReasoningSummary::Concise, r#""concise""#, Some("concise")),
            (
                ReasoningSummary::Detailed,
                r#""detailed""#,
                Some("detailed"),
            ),
            (ReasoningSummary::None, r#""none""#, None),
        ] {
            assert_eq!(serde_json::to_string(&summary).unwrap(), wire);
            assert_eq!(
                serde_json::from_str::<ReasoningSummary>(wire).unwrap(),
                summary
            );
            assert_eq!(summary.wire_value(), value);
        }
    }

    #[test]
    fn runinfra_choice_meta_accepts_string_and_object_output_status() {
        let string_meta: RuninfraChoiceMeta =
            serde_json::from_str(r#"{"output_status":"generation_limit_reached_before_answer"}"#)
                .unwrap();
        assert_eq!(
            string_meta.output_status.as_deref(),
            Some("generation_limit_reached_before_answer")
        );

        let object_meta: RuninfraChoiceMeta = serde_json::from_str(
            r#"{"output_status":{"code":"generation_limit_reached_before_answer"}}"#,
        )
        .unwrap();
        assert_eq!(
            object_meta.output_status.as_deref(),
            Some("generation_limit_reached_before_answer")
        );

        let empty_meta: RuninfraChoiceMeta =
            serde_json::from_str(r#"{"output_status":null}"#).unwrap();
        assert_eq!(empty_meta.output_status, None);
    }
}
