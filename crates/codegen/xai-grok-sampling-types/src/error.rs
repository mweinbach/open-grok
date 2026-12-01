//! Sampling error types.
//!
//! TODO: Move from xai-grok-shell/src/sampling/error.rs

use std::fmt;

use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use xai_circuit_breaker::RetryPolicy;

use crate::provider_error::{parse_provider_error, parse_provider_error_str};

pub type Result<T> = std::result::Result<T, SamplingError>;

/// Why the model's response was classified as "empty" by [`ConversationResponse::empty_reason`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmptyReason {
    /// The model emitted reasoning tokens but produced no visible content
    /// and no tool calls. The stream completed normally (has `finish_reason`).
    ReasoningOnly,
    /// The stream carried at least one `choice` but the final assistant
    /// message has empty `content` and no tool calls (and no reasoning).
    NoVisibleContent,
}

impl EmptyReason {
    pub fn as_str(self) -> &'static str {
        match self {
            EmptyReason::ReasoningOnly => "reasoning_only",
            EmptyReason::NoVisibleContent => "no_visible_content",
        }
    }
}

impl fmt::Display for EmptyReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured context captured at L2 stream completion time when the
/// response is classified as empty. Carries everything needed to
/// root-cause the issue from a single log line or error payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmptyResponseContext {
    pub reason: EmptyReason,
    /// Whether the response contained reasoning tokens.
    pub had_reasoning: bool,
    /// Byte length of the accumulated `content` string (0 for truly empty).
    pub content_len: usize,
    /// Number of tool calls in the final response.
    pub tool_call_count: usize,
    /// The `finish_reason` from the stream, if any.
    pub finish_reason: Option<String>,
    /// Token usage from the response (when available).
    pub completion_tokens: Option<u32>,
    pub reasoning_tokens: Option<u32>,
    pub prompt_tokens: Option<u32>,
    /// Model that produced the response.
    pub model: String,
    /// Whether at least one `choice` was seen in the stream.
    pub first_choice_seen: bool,
}

impl EmptyResponseContext {
    pub fn finish_reason_str(&self) -> &str {
        self.finish_reason.as_deref().unwrap_or("none")
    }
}

/// Model metadata from response headers.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ResponseModelMetadata {
    pub context_window: Option<u64>,
    pub max_completion_tokens: Option<u32>,
    /// `x-models-etag` — triggers model catalog refresh when changed.
    pub models_etag: Option<String>,
}

/// Wire-credential provenance of a request that failed authentication.
///
/// A 401 for a request that went out with **no** credential header (a
/// fail-closed send while the bearer resolver had nothing wire-valid) is
/// not evidence against the credential itself; retry policies use this to
/// avoid charging credential-rejection budgets for such sends.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SentCredential {
    /// The request carried a credential; the server rejected it.
    Sent,
    /// The request went out with no credential header at all.
    Missing,
    /// Provenance unknown (synthesized or legacy errors). Retry policies
    /// treat this like [`SentCredential::Sent`] — fail closed toward
    /// terminating rather than retrying forever.
    #[default]
    Unknown,
}

/// Hand-written so an unrecognized value from a newer peer degrades to
/// `Unknown` instead of failing the whole containing payload
/// (`#[serde(other)]` is not available on externally-tagged enums).
impl<'de> Deserialize<'de> for SentCredential {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        Ok(
            match std::borrow::Cow::<str>::deserialize(deserializer)?.as_ref() {
                "sent" => Self::Sent,
                "missing" => Self::Missing,
                _ => Self::Unknown,
            },
        )
    }
}

impl SentCredential {
    /// Classify from the credential fragment captured when the request was
    /// built (`None` = no credential header was stamped on the wire).
    pub fn from_sent_fragment(fragment: Option<&str>) -> Self {
        if fragment.is_some() {
            Self::Sent
        } else {
            Self::Missing
        }
    }

    pub fn is_missing(self) -> bool {
        matches!(self, Self::Missing)
    }

    /// By reference so it can serve as a serde `skip_serializing_if`.
    pub fn is_unknown(&self) -> bool {
        matches!(self, Self::Unknown)
    }
}

/// Display prefix of [`SamplingError::Serialization`]. Shared with the
/// variant's `#[error(...)]` template so [`SamplingError::serialization_from_rendered`]
/// can never drift from what Display actually emits.
const SERIALIZATION_DISPLAY_PREFIX: &str = "serialization error: ";

/// Display text of [`SamplingError::MaxTokensTruncation`].
/// Public: the pager sniffs it to recover the kind from rails predating the typed `errorKind` field.
/// Sharing the const with the `#[error(...)]` template prevents drift.
pub const MAX_TOKENS_TRUNCATION_MESSAGE: &str = "response truncated by max_tokens";

#[derive(Debug, Error)]
pub enum SamplingError {
    #[error("{message}")]
    Auth {
        message: String,
        /// Whether the rejected request actually carried a credential.
        credential: SentCredential,
    },
    #[error("invalid client configuration: {0}")]
    InvalidConfiguration(&'static str),
    #[error("request error: {0}")]
    Http(reqwest::Error),
    #[error("{prefix}{0}", prefix = SERIALIZATION_DISPLAY_PREFIX)]
    Serialization(serde_json::Error),
    #[error("API error (status {status}): {message}")]
    Api {
        status: StatusCode,
        message: String,
        model_metadata: Option<ResponseModelMetadata>,
        /// Parsed from the `Retry-After` response header (seconds).
        retry_after_secs: Option<u64>,
        /// Parsed from the `x-should-retry` response header.
        /// `Some(true)` = transient, retry may help.
        /// `Some(false)` = request-content error, don't retry.
        /// `None` = header absent (old server or non-proxy origin).
        should_retry: Option<bool>,
        /// The error envelope's `code` slot, parsed via [`ApiErrorCode`].
        /// Dedicated code slots — nested envelopes, Responses-stream error
        /// events — pass through verbatim; the flat envelope's overloaded
        /// slot surfaces only semantic values. `None` when the body has no
        /// envelope or carries no code.
        error_code: Option<ApiErrorCode>,
    },
    #[error("reqwest error stream: {0}")]
    EventStreamError(String),
    /// Server-side stream error (sent as JSON within the SSE stream)
    #[error("stream error ({error_type}): {message}")]
    StreamError {
        error_type: String,
        message: String,
        /// The stream error envelope's `code` slot, when present.
        code: Option<ApiErrorCode>,
    },
    /// Per-chunk idle timeout — no SSE chunk received from the model within the
    /// configured deadline. NOT retryable: the model (or network path) is stuck,
    /// and replaying the same request would likely stall again.
    #[error("inference idle timeout after {elapsed_secs}s with no chunks")]
    IdleTimeout { elapsed_secs: u64 },
    #[error("empty response from model ({})", context.reason)]
    EmptyResponse { context: EmptyResponseContext },
    #[error("{text}", text = MAX_TOKENS_TRUNCATION_MESSAGE)]
    MaxTokensTruncation,
    /// A confident server-reported doom loop on the attempt (mid-stream or
    /// on the completed response). Retryable on the recovery loop's own
    /// budget, separate from the transport budget. Carries the raw trigger
    /// labels (never generation content) plus, for telemetry only, the
    /// stream chunk index the mid-stream abort fired at (`None` when the
    /// signal was only seen on the completed response).
    #[error("doom loop detected: {}", triggers.join(", "))]
    DoomLoopDetected {
        triggers: Vec<String>,
        aborted_at_chunk: Option<u64>,
    },
}

/// Semantic `error.code` the server stamps on invalid-image rejections, on
/// both non-stream error bodies and mid-stream SSE error events.
pub const INVALID_IMAGE_ERROR_CODE: &str = "invalid_image";

/// Content path some upstream providers key codeless image rejections on (`.image.source.base64.data`/`.url`).
/// Those arrive as `invalid_request_error` with no `error.code`, so [`INVALID_IMAGE_ERROR_CODE`] misses them.
/// The fragment appears only when the request carried an image, so stripping is safe recovery.
/// Fragile to the provider renaming the wire path.
const IMAGE_CONTENT_PATH_MARKER: &str = ".image.source.";

/// True when a wire `code` slot means the request exceeded a size limit: the 413 status as a numeric string, or a provider size slug.
/// Structured counterpart of [`is_context_length_error`] for backends that stamp a code but an opaque message.
///
/// Size-error decision map for callers choosing a remedy:
/// - 413 status or byte-size code: strip inline images and retry once.
///   Detected by [`SamplingError::is_payload_too_large`] and [`SamplingError::is_byte_size_overflow_coded`].
/// - Token-tier code or token/size text: fail fast via [`SamplingError::is_retry_vetoed`].
///   Detected by [`SamplingError::is_context_length_error`]; the compaction host steps its input ladder down instead.
pub fn is_size_overflow_error_code(code: &str) -> bool {
    is_byte_size_overflow_error_code(code)
        || code.eq_ignore_ascii_case("exceed_context_size_error")
        || code.eq_ignore_ascii_case("context_length_exceeded")
        || code.eq_ignore_ascii_case("model_context_window_exceeded")
        || code.eq_ignore_ascii_case("hosted_request_unprocessable")
        || code == "1261"
}

/// 413-style subset of [`is_size_overflow_error_code`]: byte-or-count caps where stripping inline images may shrink the request under the limit.
/// Token-tier codes are excluded: images barely move token counts.
fn is_byte_size_overflow_error_code(code: &str) -> bool {
    code.parse::<u16>() == Ok(StatusCode::PAYLOAD_TOO_LARGE.as_u16())
        || code.eq_ignore_ascii_case("payload_too_large")
        || code.eq_ignore_ascii_case("request_too_large")
}

/// Deterministic provider quota / billing / paused-model error codes that must
/// fail fast rather than burning retry backoff.
pub fn is_non_retryable_quota_or_pause_code(code: &str) -> bool {
    code.eq_ignore_ascii_case("exceeded_current_quota_error")
        || code.eq_ignore_ascii_case("hosted_model_paused")
        || matches!(
            code,
            "1113"
                | "1308"
                | "1309"
                | "1310"
                | "1311"
                | "1312"
                | "1313"
                | "1314"
                | "1315"
                | "1316"
                | "1317"
                | "1318"
                | "1319"
                | "1320"
                | "1321"
        )
}

/// A wire `error.code`, parsed once at the boundary so classification compares variants instead of strings.
/// `#[non_exhaustive]`: the next semantic code is a new variant, not another const and `||` chain.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ApiErrorCode {
    /// The server rejected an image ([`INVALID_IMAGE_ERROR_CODE`]).
    InvalidImage,
    /// A size-overflow code ([`is_size_overflow_error_code`]).
    /// Carries the verbatim wire code so serialization stays byte-identical.
    ContextOverflow(String),
    /// Any other wire code, preserved verbatim (Responses-stream error events pass arbitrary codes through).
    Other(String),
}

impl ApiErrorCode {
    pub fn parse(code: &str) -> Self {
        match code {
            INVALID_IMAGE_ERROR_CODE => Self::InvalidImage,
            c if c.eq_ignore_ascii_case("invalid_image_url") => Self::InvalidImage,
            c if is_size_overflow_error_code(c) => Self::ContextOverflow(c.to_string()),
            _ => Self::Other(code.to_string()),
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Self::InvalidImage => INVALID_IMAGE_ERROR_CODE,
            Self::ContextOverflow(code) | Self::Other(code) => code,
        }
    }

    /// `true` for deterministic quota/billing/paused-model wire codes.
    pub fn is_non_retryable_quota_or_pause(&self) -> bool {
        match self {
            Self::Other(code) => is_non_retryable_quota_or_pause_code(code),
            Self::InvalidImage | Self::ContextOverflow(_) => false,
        }
    }

    /// `true` for size-overflow codes; see [`is_size_overflow_error_code`].
    pub fn is_size_overflow(&self) -> bool {
        matches!(self, Self::ContextOverflow(_))
    }

    /// `true` for the byte-size subset of size-overflow codes; see `is_byte_size_overflow_error_code`.
    pub fn is_byte_size_overflow(&self) -> bool {
        matches!(self, Self::ContextOverflow(code) if is_byte_size_overflow_error_code(code))
    }
}

/// Serializes as the plain wire string, so `Option<ApiErrorCode>` fields are
/// byte-identical on the wire to the `Option<String>` they replaced.
impl Serialize for ApiErrorCode {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for ApiErrorCode {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        Ok(Self::parse(&String::deserialize(d)?))
    }
}

impl SamplingError {
    /// Auth error of unknown wire provenance — for paths that never sent a
    /// request (config validation, cancellation, actor teardown) or that
    /// lost the provenance (legacy round trips).
    pub fn auth_unknown(message: impl Into<String>) -> Self {
        Self::Auth {
            message: message.into(),
            credential: SentCredential::Unknown,
        }
    }

    /// Display plus the hidden source() chain.
    ///
    /// reqwest Error Display hides DNS/connect causes on source().
    pub fn detail_with_causes(&self) -> String {
        match self {
            Self::Http(err) => {
                let mut msg = self.to_string();
                let mut source = std::error::Error::source(err);
                while let Some(cause) = source {
                    msg.push_str(": ");
                    msg.push_str(&cause.to_string());
                    source = cause.source();
                }
                msg
            }
            _ => self.to_string(),
        }
    }

    /// Rebuild a `Serialization` error from a rendered message for non-`Clone` contexts; it must stay `Serialization` so it remains non-retryable.
    pub fn serialization_message(msg: impl fmt::Display) -> Self {
        Self::Serialization(serde::de::Error::custom(msg))
    }

    /// Rebuild from this variant's full rendered Display (e.g. a round-tripped
    /// `SamplingErrorInfo` message), stripping the Display prefix so the
    /// rebuilt error does not render it twice.
    pub fn serialization_from_rendered(rendered: &str) -> Self {
        Self::serialization_message(
            rendered
                .strip_prefix(SERIALIZATION_DISPLAY_PREFIX)
                .unwrap_or(rendered),
        )
    }

    pub fn is_auth_error(&self) -> bool {
        // Only 401 Unauthorized means the credentials themselves were rejected
        // and warrant a token refresh / re-auth. 403 Forbidden means the
        // request was authenticated successfully but the action is not
        // permitted (e.g. content-safety blocks, ZDR-blocked operations,
        // or other policy denials unrelated to credentials). Treating 403
        // as an auth error triggers a pointless
        // OIDC refresh and then surfaces as acp::Error::auth_required on
        // the client, which in the desktop app tears down the session and
        // can race with invalid_grant_threshold to wipe auth.json.
        matches!(
            self,
            SamplingError::Auth { .. }
                | SamplingError::Api {
                    status: StatusCode::UNAUTHORIZED,
                    ..
                }
        )
    }

    pub fn is_rate_limited(&self) -> bool {
        matches!(
            self,
            SamplingError::Api {
                status: StatusCode::TOO_MANY_REQUESTS,
                ..
            }
        )
    }

    pub fn is_payload_too_large(&self) -> bool {
        matches!(
            self,
            SamplingError::Api {
                status: StatusCode::PAYLOAD_TOO_LARGE,
                ..
            }
        )
    }

    /// `true` when the error looks like a connection reset or broken pipe
    /// during request upload — the pattern nginx produces when it rejects an
    /// oversized payload by closing the connection instead of responding 413.
    ///
    /// Timeouts and connect failures are excluded: those are unrelated to
    /// payload size and stripping images on them would lose context for no
    /// reason.
    pub fn is_likely_body_rejected(&self) -> bool {
        match self {
            SamplingError::Http(err) => {
                // `is_request()` covers broken-pipe / connection-reset during
                // body upload.  `is_body()` covers stream-write failures.
                // Exclude timeouts and connect errors — those are unrelated.
                (err.is_request() || err.is_body()) && !err.is_timeout() && !err.is_connect()
            }
            _ => false,
        }
    }

    /// The server rejected the request because the conversation history
    /// contains `encrypted_content` from a different model family that the
    /// current model cannot decrypt. Never retryable — the user must start
    /// a new session.
    pub fn is_encrypted_content_error(&self) -> bool {
        matches!(
            self,
            SamplingError::Api {
                status: StatusCode::BAD_REQUEST,
                message,
                ..
            } if message.contains("encrypted_content")
        )
    }

    /// The server rejected the request because an image could not be
    /// processed. [`INVALID_IMAGE_ERROR_CODE`] is the signal; the legacy
    /// phrase match covers pre-code servers and relayed provider messages
    /// that carry the same wording (they arrive as `Api` errors, so the
    /// phrase arm applies to them too). Providers emitting neither the code
    /// nor the phrase get no recovery. The `400 | 500` gate is deliberate
    /// insurance against a mis-stamping server: recovery destroys request
    /// images, so unexpected statuses (422, 415, ...) fail closed.
    ///
    /// Also matches Codex/OpenAI Responses rejections of the form
    /// `Invalid 'input[N].output[M].image_url' … invalid base64-encoded value`
    /// (and user-message `input_image` variants) so the sampler can strip
    /// images and retry once instead of hard-failing the turn.
    pub fn is_image_processing_error(&self) -> bool {
        match self {
            SamplingError::Api {
                status,
                message,
                error_code,
                ..
            } if matches!(status.as_u16(), 400 | 500) => {
                *error_code == Some(ApiErrorCode::InvalidImage)
                    || message.contains("Could not process image")
                    || message
                        .to_ascii_lowercase()
                        .contains("unsupported image url")
                    || is_codex_invalid_image_url_error(message)
                    || message.contains(IMAGE_CONTENT_PATH_MARKER)
            }
            SamplingError::StreamError { code, .. } => *code == Some(ApiErrorCode::InvalidImage),
            // Explicit like `is_retryable`: a new variant must state its
            // image classification instead of silently defaulting to false.
            SamplingError::Api { .. }
            | SamplingError::Auth { .. }
            | SamplingError::InvalidConfiguration(_)
            | SamplingError::Http(_)
            | SamplingError::Serialization(_)
            | SamplingError::EventStreamError(_)
            | SamplingError::IdleTimeout { .. }
            | SamplingError::EmptyResponse { .. }
            | SamplingError::MaxTokensTruncation
            | SamplingError::DoomLoopDetected { .. } => false,
        }
    }

    pub fn is_retryable(&self) -> bool {
        match self {
            SamplingError::Auth { .. } => false,
            SamplingError::InvalidConfiguration(_) => false,
            SamplingError::Http(err) => is_retryable_reqwest(err),
            SamplingError::Serialization(_) => false,
            SamplingError::Api {
                status,
                message,
                error_code,
                retry_after_secs,
                ..
            } => {
                if error_code
                    .as_ref()
                    .is_some_and(ApiErrorCode::is_non_retryable_quota_or_pause)
                {
                    return false;
                }
                // OpenCode Go reports transient upstream pool outages as 403
                // "Upstream request failed: Endpoint is unavailable.".
                if *status == StatusCode::FORBIDDEN
                    && message.contains("Upstream request failed: Endpoint is unavailable.")
                {
                    return true;
                }
                // OpenRouter returns HTTP 402 with Retry-After for temporary
                // in-flight budget contention.
                if *status == StatusCode::PAYMENT_REQUIRED && retry_after_secs.is_some() {
                    return true;
                }
                is_retryable_api_status(*status)
            }
            SamplingError::EventStreamError(_) => true,
            SamplingError::StreamError { code, .. } => !code
                .as_ref()
                .is_some_and(ApiErrorCode::is_non_retryable_quota_or_pause),
            SamplingError::IdleTimeout { .. } => false,
            SamplingError::EmptyResponse { .. } => true,
            SamplingError::MaxTokensTruncation => false,
            SamplingError::DoomLoopDetected { .. } => true,
        }
    }

    pub fn model_metadata(&self) -> Option<&ResponseModelMetadata> {
        match self {
            SamplingError::Api { model_metadata, .. } => model_metadata.as_ref(),
            _ => None,
        }
    }

    pub fn retry_after(&self) -> Option<u64> {
        match self {
            SamplingError::Api {
                retry_after_secs, ..
            } => *retry_after_secs,
            _ => None,
        }
    }

    /// Server hint on whether this error is worth retrying.
    pub fn should_retry_header(&self) -> Option<bool> {
        match self {
            SamplingError::Api { should_retry, .. } => *should_retry,
            _ => None,
        }
    }

    /// True when this error is a context-window/size overflow — deterministic,
    /// so retrying the same payload can't help. See [`is_context_length_error`].
    pub fn is_context_length_error(&self) -> bool {
        match self {
            SamplingError::Api {
                status,
                message,
                retry_after_secs,
                error_code,
                ..
            } => {
                let size_coded = error_code
                    .as_ref()
                    .is_some_and(ApiErrorCode::is_size_overflow);
                if *status == StatusCode::TOO_MANY_REQUESTS
                    && retry_after_secs.is_some()
                    && !size_coded
                {
                    return false;
                }
                size_coded || is_context_length_error(message)
            }
            SamplingError::StreamError { message, code, .. } => {
                code.as_ref().is_some_and(ApiErrorCode::is_size_overflow)
                    || is_context_length_error(message)
            }
            SamplingError::Auth { .. }
            | SamplingError::InvalidConfiguration(_)
            | SamplingError::Http(_)
            | SamplingError::Serialization(_)
            | SamplingError::EventStreamError(_)
            | SamplingError::IdleTimeout { .. }
            | SamplingError::EmptyResponse { .. }
            | SamplingError::MaxTokensTruncation
            | SamplingError::DoomLoopDetected { .. } => false,
        }
    }

    /// Structured 413-style rejection on the envelope or stream event: a byte-tier cap, so image stripping may fix it (unlike token overflows).
    pub fn is_byte_size_overflow_coded(&self) -> bool {
        match self {
            SamplingError::Api { error_code, .. } => error_code
                .as_ref()
                .is_some_and(ApiErrorCode::is_byte_size_overflow),
            SamplingError::StreamError { code, .. } => code
                .as_ref()
                .is_some_and(ApiErrorCode::is_byte_size_overflow),
            SamplingError::Auth { .. }
            | SamplingError::InvalidConfiguration(_)
            | SamplingError::Http(_)
            | SamplingError::Serialization(_)
            | SamplingError::EventStreamError(_)
            | SamplingError::IdleTimeout { .. }
            | SamplingError::EmptyResponse { .. }
            | SamplingError::MaxTokensTruncation
            | SamplingError::DoomLoopDetected { .. } => false,
        }
    }

    /// Capacity / overload: HTTP 529, a 5xx whose message clearly says overloaded, or a stream error whose parsed `error_type` is a capacity type.
    /// Proxies wrap stream overloads in a 500; the capacity types are `overloaded_error` and `service_unavailable_error`.
    /// Never reachable from a 4xx or a request-shaped stream error, whatever the message text.
    /// Transient: worth a short, bounded retry at the call site.
    pub fn is_overloaded(&self) -> bool {
        match self {
            SamplingError::Api {
                status, message, ..
            } => {
                status.as_u16() == 529
                    || (status.is_server_error() && message_looks_overloaded(message))
            }
            // `error_type` is already parsed from the stream payload — trust
            // it alone; matching message text here would let a request-shaped
            // error that merely mentions "overloaded" retry.
            SamplingError::StreamError { error_type, .. } => {
                error_type.eq_ignore_ascii_case("overloaded_error")
                    || error_type.eq_ignore_ascii_case("service_unavailable_error")
            }
            _ => false,
        }
    }

    /// Retry vetoes shared by every retry loop — the sampler actor's
    /// `classify_error` and one-shot callers like `/btw`. One definition so
    /// a new veto lands everywhere at once:
    /// - `x-should-retry: false` — the server says the failure is
    ///   request-content-caused, not transient.
    /// - Context-length overflow — deterministic; re-sending the same
    ///   payload always fails.
    /// - Deterministic provider quota / billing / paused-model wire codes.
    pub fn is_retry_vetoed(&self) -> bool {
        let non_retryable_code = match self {
            SamplingError::Api { error_code, .. } => error_code
                .as_ref()
                .is_some_and(ApiErrorCode::is_non_retryable_quota_or_pause),
            SamplingError::StreamError { code, .. } => code
                .as_ref()
                .is_some_and(ApiErrorCode::is_non_retryable_quota_or_pause),
            _ => false,
        };
        self.should_retry_header() == Some(false)
            || self.is_context_length_error()
            || non_retryable_code
    }
}

/// Codex/OpenAI Responses: `Invalid '…image_url'. Expected a base64-encoded data URL…`
/// (invalid base64, missing image MIME, or similar).
fn is_codex_invalid_image_url_error(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    // Wire path: input[N].output[M].image_url or content parts with image_url.
    let mentions_image_url = lower.contains("image_url") || lower.contains("input_image");
    let invalid = lower.contains("invalid")
        && (lower.contains("base64")
            || lower.contains("data url")
            || lower.contains("data-url")
            || lower.contains("mime"));
    mentions_image_url && invalid
}

impl From<reqwest::Error> for SamplingError {
    fn from(value: reqwest::Error) -> Self {
        Self::Http(value)
    }
}

impl From<serde_json::Error> for SamplingError {
    fn from(value: serde_json::Error) -> Self {
        tracing::debug!("Serde deserialization error: {:?}", &value);
        Self::Serialization(value)
    }
}

/// Wire `error.code` accepted as either a JSON string or integer (OpenRouter
/// and Z AI emit numeric codes such as `402`, `502`, `1261`).
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ErrorCodeWire {
    Str(String),
    Int(i64),
}

impl ErrorCodeWire {
    fn into_string(self) -> String {
        match self {
            Self::Str(s) => s,
            Self::Int(n) => n.to_string(),
        }
    }
}

/// OpenAI-standard provider error format: `{"error": {"message": "...", "type": "...", "code": "..."}}`.
#[derive(Debug, Deserialize)]
struct ErrorResponse {
    error: ErrorBody,
}

#[derive(Debug, Deserialize)]
struct ErrorBody {
    message: Option<String>,
    #[serde(rename = "type")]
    kind: Option<String>,
    #[serde(default)]
    code: Option<ErrorCodeWire>,
}

/// Flat error from the Grok proxy/gateway: `{"code": "...", "error": "..."}`.
#[derive(Debug, Deserialize)]
struct FlatErrorResponse {
    error: String,
    #[serde(default)]
    code: Option<ErrorCodeWire>,
}

/// Fields extracted from an error payload by [`try_parse_error`].
struct ParsedError {
    error_type: String,
    message: String,
    /// The envelope's `code` slot: nested envelopes pass through verbatim;
    /// the flat envelope's slot is overloaded (gRPC kebab codes, type slots),
    /// so only semantic values surface from it.
    code: Option<ApiErrorCode>,
}

/// Extract the error fields from either error format.
fn try_parse_error(data: &str) -> Option<ParsedError> {
    if let Ok(resp) = serde_json::from_str::<ErrorResponse>(data) {
        let raw_code = resp.error.code.map(ErrorCodeWire::into_string);
        return Some(ParsedError {
            error_type: resp.error.kind.unwrap_or_else(|| "unknown".to_string()),
            message: resp
                .error
                .message
                .unwrap_or_else(|| "unknown error".to_string()),
            code: raw_code.as_deref().map(ApiErrorCode::parse),
        });
    }
    if let Ok(flat) = serde_json::from_str::<FlatErrorResponse>(data) {
        let raw_code = flat.code.map(ErrorCodeWire::into_string);
        let code = raw_code
            .as_deref()
            .map(ApiErrorCode::parse)
            .filter(|c| !matches!(c, ApiErrorCode::Other(_)));
        return Some(ParsedError {
            code,
            error_type: raw_code.unwrap_or_else(|| "server_error".to_string()),
            message: flat.error,
        });
    }
    None
}

pub fn parse_error_code(bytes: &[u8]) -> Option<ApiErrorCode> {
    std::str::from_utf8(bytes)
        .ok()
        .and_then(try_parse_error)?
        .code
}

/// Max chars of a structured (JSON) error message shown to users.
pub const MAX_USER_ERROR_BODY_CHARS: usize = 280;

/// Short status-based copy when the body is not a structured JSON error.
///
/// Edge proxies (Cloudflare 52x, 502/503/504) return HTML pages; we never
/// sniff body text — only the HTTP status drives this fallback.
pub fn status_user_message(status: StatusCode) -> String {
    match status.as_u16() {
        code @ 502..=504 => {
            format!("Grok is temporarily unavailable. Please try again in a moment. (HTTP {code}).")
        }
        // Upstream capacity, not an edge failure — see [`SamplingError::is_overloaded`].
        code @ 529 => {
            format!("Grok is temporarily overloaded. Please try again in a moment. (HTTP {code}).")
        }
        // Cloudflare edge: origin unreachable or timed out (520–524), or an
        // edge-side 1xxx failure (530).
        code @ 520..=524 | code @ 530 => {
            format!(
                "Connection to Grok timed out or was interrupted. Please try again. (HTTP {code})."
            )
        }
        // Cloudflare origin TLS (handshake / invalid certificate) — not transient.
        code @ 525 | code @ 526 => {
            format!("Secure connection to Grok failed. (HTTP {code}).")
        }
        code if status.is_server_error() => {
            format!("Something went wrong on the server (HTTP {code}).")
        }
        code => format!("Request failed (HTTP {code})."),
    }
}

fn truncate_user_error(s: &str) -> String {
    let s = s.trim();
    let count = s.chars().count();
    if count <= MAX_USER_ERROR_BODY_CHARS {
        return s.to_owned();
    }
    let mut out: String = s.chars().take(MAX_USER_ERROR_BODY_CHARS).collect();
    out.push('\u{2026}');
    out
}

/// Format a known JSON error envelope; `None` if the body is not structured.
fn structured_error_message(bytes: &[u8]) -> Option<String> {
    let rigid = std::str::from_utf8(bytes).ok().and_then(try_parse_error);
    if let Some(ParsedError {
        error_type,
        message,
        ..
    }) = &rigid
        && message != "unknown error"
    {
        if let Some(inner) = parse_provider_error_str(message)
            && inner.message != *message
            && !inner.message_is_markup()
        {
            return Some(inner.display_message());
        }
        let msg = if error_type == "unknown" || error_type == "server_error" {
            message.clone()
        } else {
            format!("{error_type}: {message}")
        };
        return Some(truncate_user_error(&msg));
    }
    if let Some(parsed) = parse_provider_error(bytes)
        && !parsed.message_is_markup()
    {
        return Some(parsed.display_message());
    }
    rigid.map(|parsed| truncate_user_error(&parsed.message))
}

/// Parse an API error body into a short string.
///
/// Only structured JSON error envelopes are surfaced. Non-JSON bodies
/// (HTML edge pages, plain text dumps) return a fixed placeholder — never
/// the raw bytes. Prefer [`user_facing_api_error_message`] when a status
/// code is available.
pub fn parse_error_bytes(bytes: &[u8]) -> String {
    structured_error_message(bytes).unwrap_or_else(|| "upstream error".into())
}

/// User-facing message for a failed API call.
///
/// Structured JSON error envelopes keep their message. Everything else
/// (including Cloudflare HTML) maps to a status-based string — no body
/// content matching.
pub fn user_facing_api_error_message(status: StatusCode, bytes: &[u8]) -> String {
    structured_error_message(bytes).unwrap_or_else(|| status_user_message(status))
}

pub fn try_parse_stream_error(data: &str) -> Option<SamplingError> {
    let ParsedError {
        error_type,
        message,
        code,
    } = try_parse_error(data)?;
    tracing::warn!(error_type, message, "Server-side stream error");
    Some(SamplingError::StreamError {
        error_type,
        message,
        code,
    })
}

/// Shared size-overflow text detector: a single definition (in the compaction engine) so the turn path and compaction loops can't drift.
pub use xai_grok_compaction::is_context_length_error;

/// Whether an HTTP status is worth retrying: the same 429 + any 5xx rule CCP
/// publishes in `x-should-retry`, minus Cloudflare's origin-TLS 525/526
/// (requests reach CCP through the Cloudflare edge, which answers with its
/// own 52x pages when the origin is unreachable).
pub fn is_retryable_api_status(status: StatusCode) -> bool {
    RetryPolicy::edge_client().should_retry(status.as_u16())
}

/// Decide whether a [`reqwest::Error`] is worth retrying.
pub fn is_retryable_reqwest(err: &reqwest::Error) -> bool {
    if err.is_timeout() || err.is_connect() {
        return true;
    }

    if err.is_status() {
        return err.status().is_some_and(is_retryable_api_status);
    }

    if err.is_request() || err.is_body() {
        return true;
    }

    false
}

/// Capacity-style provider text: "Overloaded" / `overloaded_error` (possibly
/// proxy-wrapped) or `service_unavailable_error` (503-shaped capacity).
fn message_looks_overloaded(message: &str) -> bool {
    let m = message.to_ascii_lowercase();
    m.contains("overloaded") || m.contains("service_unavailable_error")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overloaded_detects_stream_and_api_shapes() {
        assert!(
            SamplingError::StreamError {
                error_type: "overloaded_error".into(),
                message: "Overloaded".into(),
                code: None,
            }
            .is_overloaded()
        );
        assert!(
            SamplingError::Api {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                message: "stream error (overloaded_error): Overloaded".into(),
                model_metadata: None,
                retry_after_secs: None,
                should_retry: None,
                error_code: None,
            }
            .is_overloaded()
        );
        assert!(
            SamplingError::Api {
                status: StatusCode::from_u16(529).unwrap(),
                message: "capacity".into(),
                model_metadata: None,
                retry_after_secs: None,
                should_retry: None,
                error_code: None,
            }
            .is_overloaded()
        );
        assert!(
            SamplingError::Api {
                status: StatusCode::from_u16(529).unwrap(),
                message: "capacity".into(),
                model_metadata: None,
                retry_after_secs: None,
                should_retry: None,
                error_code: None,
            }
            .is_retryable()
        );
        assert!(!SamplingError::auth_unknown("nope").is_overloaded());
        assert!(
            !SamplingError::Api {
                status: StatusCode::BAD_REQUEST,
                message: "invalid json".into(),
                model_metadata: None,
                retry_after_secs: None,
                should_retry: None,
                error_code: None,
            }
            .is_overloaded()
        );
        // Only server errors classify on message text — a 4xx that merely
        // mentions "overloaded" is a request error, not capacity.
        assert!(
            !SamplingError::Api {
                status: StatusCode::BAD_REQUEST,
                message: "field `overloaded` is not a valid parameter".into(),
                model_metadata: None,
                retry_after_secs: None,
                should_retry: None,
                error_code: None,
            }
            .is_overloaded()
        );
        // Stream errors classify on the parsed error_type only — a
        // request-shaped stream error mentioning "overloaded" is not capacity.
        assert!(
            !SamplingError::StreamError {
                error_type: "invalid_request_error".into(),
                message: "tool result mentions overloaded".into(),
                code: None,
            }
            .is_overloaded()
        );
        assert!(
            SamplingError::StreamError {
                error_type: "service_unavailable_error".into(),
                message: "upstream capacity".into(),
                code: None,
            }
            .is_overloaded()
        );
    }

    #[test]
    fn overloaded_message_matches_backend_variants() {
        // 5xx messages that classify as capacity.
        for msg in [
            "Overloaded",
            "stream error (overloaded_error): Overloaded",
            "overloaded_error",
            "service_unavailable_error: try again",
        ] {
            assert!(
                SamplingError::Api {
                    status: StatusCode::INTERNAL_SERVER_ERROR,
                    message: msg.into(),
                    model_metadata: None,
                    retry_after_secs: None,
                    should_retry: None,
                    error_code: None,
                }
                .is_overloaded(),
                "expected overloaded for message: {msg}"
            );
        }
        // 5xx messages that do not.
        for msg in ["upstream connect timeout", "internal error"] {
            assert!(
                !SamplingError::Api {
                    status: StatusCode::INTERNAL_SERVER_ERROR,
                    message: msg.into(),
                    model_metadata: None,
                    retry_after_secs: None,
                    should_retry: None,
                    error_code: None,
                }
                .is_overloaded(),
                "expected not overloaded for message: {msg}"
            );
        }
    }

    #[test]
    fn retry_veto_covers_header_and_context_length() {
        let vetoed_by_header = SamplingError::Api {
            status: StatusCode::from_u16(529).unwrap(),
            message: "capacity".into(),
            model_metadata: None,
            retry_after_secs: None,
            should_retry: Some(false),
            error_code: None,
        };
        assert!(vetoed_by_header.is_retry_vetoed());

        let vetoed_by_context = SamplingError::Api {
            status: StatusCode::from_u16(529).unwrap(),
            message: "prompt is too long: 300000 tokens > 200000 maximum".into(),
            model_metadata: None,
            retry_after_secs: None,
            should_retry: None,
            error_code: None,
        };
        assert!(vetoed_by_context.is_retry_vetoed());

        let not_vetoed = SamplingError::Api {
            status: StatusCode::from_u16(529).unwrap(),
            message: "capacity".into(),
            model_metadata: None,
            retry_after_secs: None,
            should_retry: None,
            error_code: None,
        };
        assert!(!not_vetoed.is_retry_vetoed());
    }

    #[test]
    fn tpm_429_with_retry_after_escapes_the_size_text_veto() {
        let tpm =
            |retry_after_secs: Option<u64>, error_code: Option<ApiErrorCode>| SamplingError::Api {
                status: StatusCode::TOO_MANY_REQUESTS,
                message: "Request too large for model: Limit 30000, Requested 50000 \
                          tokens per min"
                    .into(),
                model_metadata: None,
                retry_after_secs,
                should_retry: None,
                error_code,
            };
        let backs_off = tpm(Some(7), None);
        assert!(!backs_off.is_context_length_error());
        assert!(!backs_off.is_retry_vetoed());
        let no_retry_after = tpm(None, None);
        assert!(no_retry_after.is_context_length_error());
        assert!(no_retry_after.is_retry_vetoed());
        let coded = tpm(Some(7), Some(ApiErrorCode::parse("request_too_large")));
        assert!(coded.is_context_length_error());
        assert!(coded.is_retry_vetoed());
    }

    #[test]
    fn context_length_error_method_delegates_to_shared_detector() {
        let api = SamplingError::Api {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: "none: The prompt is too long for this model's context window.".into(),
            model_metadata: None,
            retry_after_secs: None,
            should_retry: None,
            error_code: None,
        };
        assert!(api.is_context_length_error());
        assert!(
            SamplingError::StreamError {
                error_type: "overloaded_error".into(),
                message: "prompt is too long".into(),
                code: None,
            }
            .is_context_length_error()
        );
        assert!(!SamplingError::auth_unknown("nope").is_context_length_error());
    }

    #[test]
    fn size_overflow_error_codes_parse_structurally() {
        for code in [
            "413",
            "payload_too_large",
            "exceed_context_size_error",
            "request_too_large",
            "context_length_exceeded",
        ] {
            assert!(is_size_overflow_error_code(code), "should match: {code}");
            let parsed = ApiErrorCode::parse(code);
            assert!(parsed.is_size_overflow(), "should be overflow: {code}");
            assert_eq!(parsed.as_str(), code);
        }
        for code in ["400", "429", "invalid_request_error", "overloaded_error"] {
            assert!(
                !is_size_overflow_error_code(code),
                "should not match: {code}"
            );
            assert!(!ApiErrorCode::parse(code).is_size_overflow());
        }
        for code in ["413", "payload_too_large", "request_too_large"] {
            assert!(is_byte_size_overflow_error_code(code), "byte-size: {code}");
            assert!(ApiErrorCode::parse(code).is_byte_size_overflow());
        }
        for code in ["exceed_context_size_error", "context_length_exceeded"] {
            assert!(
                !is_byte_size_overflow_error_code(code),
                "token slug must not be byte-size: {code}"
            );
            assert!(!ApiErrorCode::parse(code).is_byte_size_overflow());
        }
    }

    #[test]
    fn flat_envelope_size_slug_survives_semantic_code_filter() {
        assert_eq!(
            parse_error_code(
                br#"{"code":"payload_too_large","error":"Chat history exceeds the limit"}"#
            ),
            Some(ApiErrorCode::ContextOverflow("payload_too_large".into())),
        );
        assert_eq!(
            parse_error_code(br#"{"code":"invalid-argument","error":"boom"}"#),
            None,
        );
    }

    #[test]
    fn structured_size_code_with_opaque_message_is_context_length_error() {
        let stream = SamplingError::StreamError {
            error_type: "BAD_REQUEST".into(),
            message: "request rejected".into(),
            code: Some(ApiErrorCode::parse("request_too_large")),
        };
        assert!(stream.is_context_length_error());

        let api = SamplingError::Api {
            status: StatusCode::BAD_REQUEST,
            message: "request rejected".into(),
            model_metadata: None,
            retry_after_secs: None,
            should_retry: None,
            error_code: Some(ApiErrorCode::parse("413")),
        };
        assert!(api.is_context_length_error());

        let opaque = SamplingError::StreamError {
            error_type: "server_error".into(),
            message: "internal error".into(),
            code: Some(ApiErrorCode::parse("overloaded_error")),
        };
        assert!(!opaque.is_context_length_error());
    }

    #[test]
    fn serialization_message_stays_serialization_and_non_retryable() {
        let err = SamplingError::serialization_message("bad payload at line 1 column 7");
        assert!(matches!(err, SamplingError::Serialization(_)));
        assert!(!err.is_retryable());
        assert!(err.to_string().contains("bad payload at line 1 column 7"));
    }

    #[test]
    fn serialization_from_rendered_round_trips_display() {
        // Derived from a REAL error's Display so a template rewording cannot
        // silently desynchronize the strip from the prefix it mirrors.
        let original =
            SamplingError::Serialization(serde_json::from_str::<i32>("not a number").unwrap_err());
        let rendered = original.to_string();
        let rebuilt = SamplingError::serialization_from_rendered(&rendered);
        assert!(matches!(rebuilt, SamplingError::Serialization(_)));
        assert!(!rebuilt.is_retryable());
        assert_eq!(
            rebuilt.to_string(),
            rendered,
            "rendered Display must round-trip without double-prefixing"
        );
        // Bare (non-rendered) input gains the prefix exactly once.
        assert_eq!(
            SamplingError::serialization_from_rendered("bare message").to_string(),
            format!("{SERIALIZATION_DISPLAY_PREFIX}bare message"),
        );
    }

    #[test]
    fn idle_timeout_is_not_retryable() {
        let err = SamplingError::IdleTimeout { elapsed_secs: 300 };
        assert!(
            !err.is_retryable(),
            "IdleTimeout must not be retried — would cause 3× amplification"
        );
    }

    #[test]
    fn event_stream_error_is_retryable() {
        // Verify the existing contract hasn't changed — EventStreamError is retryable.
        let err = SamplingError::EventStreamError("connection reset".into());
        assert!(err.is_retryable());
    }

    #[test]
    fn idle_timeout_display() {
        let err = SamplingError::IdleTimeout { elapsed_secs: 120 };
        let msg = err.to_string();
        assert!(
            msg.contains("120s"),
            "Display should include elapsed_secs: {msg}"
        );
    }

    #[test]
    fn try_parse_stream_error_flat_format() {
        let data = r#"{"code":"The service is currently unavailable","error":"Service temporarily unavailable. The model did not respond to this request."}"#;
        let err = try_parse_stream_error(data).expect("should parse flat error");
        match err {
            SamplingError::StreamError {
                error_type,
                message,
                ..
            } => {
                assert_eq!(error_type, "The service is currently unavailable");
                assert_eq!(
                    message,
                    "Service temporarily unavailable. The model did not respond to this request."
                );
            }
            other => panic!("expected StreamError, got {other:?}"),
        }
    }

    #[test]
    fn try_parse_stream_error_valid_chunk_returns_none() {
        let data = r#"{"id":"abc","object":"chat.completion.chunk","created":0,"model":"test","choices":[]}"#;
        assert!(
            try_parse_stream_error(data).is_none(),
            "valid chunk should not be parsed as error"
        );
    }

    #[test]
    fn parse_error_bytes_flat_format() {
        let bytes =
            br#"{"code":"The service is currently unavailable","error":"Service temporarily unavailable."}"#;
        let msg = parse_error_bytes(bytes);
        assert_eq!(
            msg,
            "The service is currently unavailable: Service temporarily unavailable."
        );
    }

    #[test]
    fn parse_error_bytes_rejects_non_json_body() {
        let html = br#"<!DOCTYPE html>
<html lang="en-US">
<head><title>grok.com | 524: A timeout occurred</title></head>
<body><h1>A timeout occurred Error code 524</h1></body>
</html>"#;
        let msg = parse_error_bytes(html);
        assert_eq!(msg, "upstream error");
        // Plain non-JSON text is also rejected (no body sniffing).
        assert_eq!(
            parse_error_bytes(b"some random gateway text"),
            "upstream error"
        );
    }

    #[test]
    fn user_facing_api_error_message_maps_non_json_by_status() {
        let html = br#"<!DOCTYPE html><html><body>timeout</body></html>"#;
        let msg = user_facing_api_error_message(StatusCode::from_u16(524).unwrap(), html);
        assert_eq!(msg, status_user_message(StatusCode::from_u16(524).unwrap()));

        let msg_503 =
            user_facing_api_error_message(StatusCode::SERVICE_UNAVAILABLE, b"not json either");
        assert_eq!(
            msg_503,
            status_user_message(StatusCode::SERVICE_UNAVAILABLE)
        );
    }

    #[test]
    fn user_facing_keeps_json_error_message() {
        let bytes = br#"{"error":{"message":"rate limit exceeded","type":"rate_limit_error"}}"#;
        let msg = user_facing_api_error_message(StatusCode::TOO_MANY_REQUESTS, bytes);
        assert_eq!(msg, "rate_limit_error: rate limit exceeded");
    }

    #[test]
    fn user_facing_surfaces_dialects_the_rigid_parse_rejects() {
        let bytes = br#"{"error":{"message":"Provider returned error","code":429}}"#;
        let msg = user_facing_api_error_message(StatusCode::TOO_MANY_REQUESTS, bytes);
        assert_eq!(msg, "Provider returned error");

        let bytes = br#"{"message":"The model is not ready for inference"}"#;
        let msg = user_facing_api_error_message(StatusCode::TOO_MANY_REQUESTS, bytes);
        assert_eq!(msg, "The model is not ready for inference");

        let bytes =
            br#"[{"error":{"code":429,"message":"Quota exceeded","status":"RESOURCE_EXHAUSTED"}}]"#;
        let msg = user_facing_api_error_message(StatusCode::TOO_MANY_REQUESTS, bytes);
        assert_eq!(msg, "Quota exceeded");

        let bytes = br#""A request may either be streaming or deferred, but not both.""#;
        let msg = user_facing_api_error_message(StatusCode::BAD_REQUEST, bytes);
        assert_eq!(
            msg,
            "A request may either be streaming or deferred, but not both."
        );
    }

    #[test]
    fn user_facing_unwraps_double_encoded_relay_bodies() {
        let bytes = br#"{"error":"{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"Values detected in request that violate rules: JWT Token\"}}"}"#;
        let msg = user_facing_api_error_message(StatusCode::BAD_REQUEST, bytes);
        assert_eq!(
            msg,
            "invalid_request_error: Values detected in request that violate rules: JWT Token"
        );
    }

    #[test]
    fn user_facing_never_surfaces_double_encoded_html() {
        let bytes = br#"{"error":"<html><body>502 Bad Gateway</body></html>"}"#;
        let msg = user_facing_api_error_message(StatusCode::BAD_GATEWAY, bytes);
        assert_eq!(msg, "<html><body>502 Bad Gateway</body></html>");
    }

    #[test]
    fn user_facing_rigid_shapes_are_unchanged_by_the_fallback() {
        for (body, expected) in [
            (
                r#"{"error":{"message":"rate limit exceeded","type":"rate_limit_error"}}"#,
                "rate_limit_error: rate limit exceeded",
            ),
            (
                r#"{"code":"The service is currently unavailable","error":"Service temporarily unavailable."}"#,
                "The service is currently unavailable: Service temporarily unavailable.",
            ),
            (
                r#"{"error":{"message":"Overloaded","type":"overloaded_error"}}"#,
                "overloaded_error: Overloaded",
            ),
            (r#"{"error":{"message":"boom","type":"unknown"}}"#, "boom"),
        ] {
            assert_eq!(
                user_facing_api_error_message(StatusCode::INTERNAL_SERVER_ERROR, body.as_bytes()),
                expected,
                "body: {body}"
            );
        }
    }

    #[test]
    fn structured_error_message_is_length_capped() {
        let long_msg = "x".repeat(MAX_USER_ERROR_BODY_CHARS + 50);
        let bytes = format!(r#"{{"error":{{"message":"{long_msg}","type":"server_error"}}}}"#);
        let msg = parse_error_bytes(bytes.as_bytes());
        assert!(msg.chars().count() <= MAX_USER_ERROR_BODY_CHARS + 1);
        assert!(msg.ends_with('\u{2026}'));
    }

    /// Regression test: 403 Forbidden must NOT be classified as an auth
    /// error. The proxy returns 403 for policy denials that are unrelated
    /// to the caller's credentials (content-safety blocks, ZDR-gated
    /// operations, or other usage-policy blocks). Misclassifying these as
    /// auth errors triggers a pointless OIDC
    /// refresh and surfaces as acp::Error::auth_required on the client,
    /// tearing down the session and risking an
    /// `invalid_grant_threshold`-triggered wipe of auth.json.
    #[test]
    fn forbidden_is_not_auth_error() {
        let err = SamplingError::Api {
            status: StatusCode::FORBIDDEN,
            message: "Content violates usage guidelines.".into(),
            model_metadata: None,
            retry_after_secs: None,
            should_retry: None,
            error_code: None,
        };
        assert!(
            !err.is_auth_error(),
            "403 Forbidden must not be treated as an auth error"
        );
    }

    #[test]
    fn unauthorized_is_auth_error() {
        let err = SamplingError::Api {
            status: StatusCode::UNAUTHORIZED,
            message: "Invalid or expired credentials".into(),
            model_metadata: None,
            retry_after_secs: None,
            should_retry: None,
            error_code: None,
        };
        assert!(
            err.is_auth_error(),
            "401 Unauthorized must be an auth error"
        );
    }

    #[test]
    fn auth_variant_is_auth_error() {
        let err = SamplingError::auth_unknown("bad key");
        assert!(err.is_auth_error());
    }

    /// Known values round-trip; an unrecognized value from a newer peer
    /// degrades to `Unknown` instead of failing the containing payload.
    #[test]
    fn sent_credential_wire_compat() {
        for (json, expected) in [
            ("\"sent\"", SentCredential::Sent),
            ("\"missing\"", SentCredential::Missing),
            ("\"unknown\"", SentCredential::Unknown),
            ("\"some-future-variant\"", SentCredential::Unknown),
        ] {
            assert_eq!(
                serde_json::from_str::<SentCredential>(json).unwrap(),
                expected
            );
        }
        assert_eq!(
            serde_json::to_string(&SentCredential::Missing).unwrap(),
            "\"missing\""
        );
    }

    #[test]
    fn rate_limited_api_error_is_detected() {
        let err = SamplingError::Api {
            status: StatusCode::TOO_MANY_REQUESTS,
            message: "Rate limit exceeded".into(),
            model_metadata: None,
            retry_after_secs: None,
            should_retry: None,
            error_code: None,
        };
        assert!(err.is_rate_limited());
        assert!(err.is_retryable(), "429 should be retryable");
        assert!(!err.is_auth_error());
        assert!(!err.is_payload_too_large());
    }

    #[test]
    fn non_rate_limit_errors_are_not_rate_limited() {
        let server_error = SamplingError::Api {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: "internal".into(),
            model_metadata: None,
            retry_after_secs: None,
            should_retry: None,
            error_code: None,
        };
        assert!(!server_error.is_rate_limited());

        let auth_error = SamplingError::auth_unknown("bad key");
        assert!(!auth_error.is_rate_limited());

        let timeout = SamplingError::IdleTimeout { elapsed_secs: 30 };
        assert!(!timeout.is_rate_limited());
    }

    #[test]
    fn retry_after_returns_header_value() {
        let err = SamplingError::Api {
            status: StatusCode::TOO_MANY_REQUESTS,
            message: "slow down".into(),
            model_metadata: None,
            retry_after_secs: Some(42),
            should_retry: None,
            error_code: None,
        };
        assert_eq!(err.retry_after(), Some(42));
    }

    #[test]
    fn retry_after_returns_none_when_absent() {
        let err = SamplingError::Api {
            status: StatusCode::TOO_MANY_REQUESTS,
            message: "slow down".into(),
            model_metadata: None,
            retry_after_secs: None,
            should_retry: None,
            error_code: None,
        };
        assert_eq!(err.retry_after(), None);
    }

    #[test]
    fn retry_after_returns_none_for_non_api_errors() {
        assert_eq!(SamplingError::auth_unknown("x").retry_after(), None);
        assert_eq!(
            SamplingError::IdleTimeout { elapsed_secs: 10 }.retry_after(),
            None
        );
    }

    #[test]
    fn encrypted_content_400_is_detected() {
        let err = SamplingError::Api {
            status: StatusCode::BAD_REQUEST,
            message: "Could not decrypt the provided encrypted_content. Ensure the value is the unmodified encrypted_content from a previous response.".into(),
            model_metadata: None,
            retry_after_secs: None,
            should_retry: None,
            error_code: None,
        };
        assert!(err.is_encrypted_content_error());
        assert!(
            !err.is_retryable(),
            "encrypted_content errors must not be retried"
        );
    }

    #[test]
    fn encrypted_content_wrong_status_not_detected() {
        let err = SamplingError::Api {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: "encrypted_content decryption failed".into(),
            model_metadata: None,
            retry_after_secs: None,
            should_retry: None,
            error_code: None,
        };
        assert!(
            !err.is_encrypted_content_error(),
            "only 400 should match, not 500"
        );
    }

    #[test]
    fn encrypted_content_unrelated_400_not_detected() {
        let err = SamplingError::Api {
            status: StatusCode::BAD_REQUEST,
            message: "Invalid model parameter".into(),
            model_metadata: None,
            retry_after_secs: None,
            should_retry: None,
            error_code: None,
        };
        assert!(
            !err.is_encrypted_content_error(),
            "unrelated 400 errors must not match"
        );
    }

    #[test]
    fn image_processing_error_direct_400_detected() {
        let err = SamplingError::Api {
            status: StatusCode::BAD_REQUEST,
            message: "Could not process image: unsupported format".into(),
            model_metadata: None,
            retry_after_secs: None,
            should_retry: None,
            error_code: None,
        };
        assert!(err.is_image_processing_error());
        assert!(!err.is_encrypted_content_error());
    }

    #[test]
    fn image_processing_error_codex_invalid_image_url_detected() {
        let err = SamplingError::Api {
            status: StatusCode::BAD_REQUEST,
            message: "API error (status 400 Bad Request): invalid_request_error: Invalid \
                      'input[20].output[2].image_url'. Expected a base64-encoded data URL with \
                      an image MIME type (e.g. 'data:image/png;base64,aW1nIGJ5dGVzIGhlcmU='), \
                      but got an invalid base64-encoded value."
                .into(),
            model_metadata: None,
            retry_after_secs: None,
            should_retry: None,
            error_code: None,
        };
        assert!(
            err.is_image_processing_error(),
            "Codex invalid image_url 400 must strip-and-retry"
        );
    }

    #[test]
    fn image_processing_error_500_wrapped_detected() {
        let err = SamplingError::Api {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: "upstream error: 400 Bad Request: Could not process image".into(),
            model_metadata: None,
            retry_after_secs: None,
            should_retry: None,
            error_code: None,
        };
        assert!(err.is_image_processing_error());
    }

    #[test]
    fn image_processing_error_unrelated_400_not_detected() {
        let err = SamplingError::Api {
            status: StatusCode::BAD_REQUEST,
            message: "Invalid model parameter".into(),
            model_metadata: None,
            retry_after_secs: None,
            should_retry: None,
            error_code: None,
        };
        assert!(!err.is_image_processing_error());
    }

    #[test]
    fn image_processing_error_unrelated_500_not_detected() {
        let err = SamplingError::Api {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: "internal server error".into(),
            model_metadata: None,
            retry_after_secs: None,
            should_retry: None,
            error_code: None,
        };
        assert!(!err.is_image_processing_error());
    }

    #[test]
    fn image_processing_error_wrong_status_not_detected() {
        let err = SamplingError::Api {
            status: StatusCode::BAD_GATEWAY,
            message: "Could not process image".into(),
            model_metadata: None,
            retry_after_secs: None,
            should_retry: None,
            error_code: None,
        };
        assert!(
            !err.is_image_processing_error(),
            "only 400 and 500 should match"
        );
    }

    #[test]
    fn image_processing_error_400_is_not_retryable_standalone() {
        let err = SamplingError::Api {
            status: StatusCode::BAD_REQUEST,
            message: "Could not process image".into(),
            model_metadata: None,
            retry_after_secs: None,
            should_retry: None,
            error_code: None,
        };
        assert!(
            !err.is_retryable(),
            "direct 400 must not be retryable by is_retryable()"
        );
    }

    #[test]
    fn numeric_wire_error_codes_parse_and_classify() {
        // OpenRouter / Z AI send integer `error.code`; it used to fail the
        // string deserializer and leave the error unclassified.
        assert_eq!(
            parse_error_code(br#"{"error":{"message":"too long","code":1261}}"#),
            Some(ApiErrorCode::ContextOverflow("1261".into()))
        );
        assert_eq!(
            parse_error_code(br#"{"error":{"message":"no credits","code":402}}"#),
            Some(ApiErrorCode::Other("402".into()))
        );
        assert_eq!(
            parse_error_code(br#"{"error":{"message":"bad","code":"invalid_image_url"}}"#),
            Some(ApiErrorCode::InvalidImage)
        );
    }

    #[test]
    fn quota_and_paused_codes_veto_retry() {
        for code in [
            "1113",
            "1310",
            "exceeded_current_quota_error",
            "hosted_model_paused",
        ] {
            let err = SamplingError::Api {
                status: StatusCode::TOO_MANY_REQUESTS,
                message: "quota".into(),
                model_metadata: None,
                retry_after_secs: None,
                should_retry: None,
                error_code: Some(ApiErrorCode::parse(code)),
            };
            assert!(!err.is_retryable(), "{code} must fail fast");
            assert!(err.is_retry_vetoed(), "{code} must veto retry");
        }
    }

    #[test]
    fn payment_required_retries_only_with_retry_after() {
        let mut err = api_status_err(402);
        assert!(!err.is_retryable());
        if let SamplingError::Api {
            retry_after_secs, ..
        } = &mut err
        {
            *retry_after_secs = Some(3);
        }
        assert!(err.is_retryable());
    }

    fn api_status_err(code: u16) -> SamplingError {
        SamplingError::Api {
            status: StatusCode::from_u16(code).unwrap(),
            message: status_user_message(StatusCode::from_u16(code).unwrap()),
            model_metadata: None,
            retry_after_secs: None,
            should_retry: None,
            error_code: None,
        }
    }

    #[test]
    fn transient_5xx_is_retryable_but_origin_tls_is_not() {
        // Cloudflare edge pages (520-524, 530), upstream overload (529), and
        // non-CF 5xx like 501/507 — the rule is any 5xx, not a code list.
        for code in [501u16, 507, 520, 521, 522, 523, 524, 529, 530] {
            assert!(
                api_status_err(code).is_retryable(),
                "{code} must be retried"
            );
        }
        // Origin TLS: a broken certificate never clears on its own.
        for code in [525u16, 526] {
            assert!(
                !api_status_err(code).is_retryable(),
                "origin-TLS {code} must not be retried"
            );
        }
    }

    #[test]
    fn context_length_error_matches_backend_variants() {
        for msg in [
            "This model's maximum prompt length is 256000 but the request contains 1500000",
            "The prompt is too long for this model's context window.",
            "none: The prompt is too long for this model's context window.",
            "This model's maximum context length is 200000 tokens",
            "invalid_request_error: prompt is too long: 300000 tokens > 200000 maximum",
            "error type: context_length_exceeded",
            "Failed to start sampling: [conversation] Current message (1000000 tokens) exceeds budget (500000 tokens)",
            "API error (status 400 Bad Request): invalid-argument: Failed to start sampling: [conversation] Current message (1000000 tokens) exceeds budget (500000 tokens)",
            "compact failed: API error (status 400 Bad Request): invalid-argument: Failed to start sampling: [conversation] Current message (1000000 tokens) exceeds budget (500000 tokens)",
            "Current message (600000) exceeds budget (500000)",
        ] {
            assert!(is_context_length_error(msg), "should match: {msg}");
        }
        for msg in [
            "rate limited",
            "internal server error",
            "connection reset",
            "Attached file content (300000 tokens) causes message to exceed budget",
            "compact index estimate 2.0 GB exceeds budget 1.0 GB",
        ] {
            assert!(!is_context_length_error(msg), "should not match: {msg}");
        }
        // The method delegates for the Api/StreamError variants.
        let api = SamplingError::Api {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: "none: The prompt is too long for this model's context window.".into(),
            model_metadata: None,
            retry_after_secs: None,
            should_retry: None,
            error_code: None,
        };
        assert!(api.is_context_length_error());
        assert!(
            SamplingError::StreamError {
                error_type: "overloaded_error".into(),
                message: "prompt is too long".into(),
                code: None,
            }
            .is_context_length_error()
        );
        assert!(!SamplingError::auth_unknown("nope").is_context_length_error());
    }
}
