# Cross-cutting seams — gap analysis

Shared `ProviderProfile` / `ProviderAdapter` / `ConversationRequest` glue
that every Open Grok inference provider must plug into. This slice does
**not** own a vendor. Sibling per-provider reports under
`docs/agents/provider-parity/research/` were empty at first write; a
later pass reconciled CacheAffinity channels against those reports
(Fireworks, Meta, RunInfra, OpenCode Go, OpenRouter, Wafer, Z AI, Kimi).
The coordinating lead still owns the type land.

## 1. Scope

| Axis | Value |
| --- | --- |
| Identity | Not a `ModelProvider`. Policy lives on `ProviderProfile` and credential-free `ProviderAdapter` so vendors swap at `ConversationRequest` / `ConversationResponse`. |
| Backends | `ApiBackend::{ChatCompletions, Responses, Messages, GoogleAiStudio}` |
| Dialects | `ResponsesDialect::{Xai, Codex, DeepSeek, Meta, OpenAi}` |
| Hosted tools today | `HostedToolDialect::{Xai, OpenAi}` or `None` |
| Auth | Out of this slice except the invariant that adapters stay credential-free (`AuthScheme` / `BearerResolver` remain the third axis). |
| Trusted hosts | Provider-private. Never a shared header or cache key. |

`ModelProvider` variants today: `Xai`, `Codex`, `Kimi`, `Fireworks`,
`DeepSeek`, `Meta`, `OpenCodeGo`, `Wafer`, `Zai`, `Runinfra`, `Gemini`,
`OpenRouter`, `Custom`. Kimi Platform vs Kimi Code share
`ModelProvider::Kimi` and therefore one `ProviderProfile::KIMI`; they
**must not** share keys, catalogs, or trusted hosts.

The three independent axes stay load-bearing: `ApiBackend` ×
`ProviderProfile` × `AuthScheme`/`BearerResolver`. Selecting Responses
must not select Codex OAuth. Selecting Chat Completions must not imply
“no prompt cache”. Provider identity comes from model metadata, never a
slug or URL.

## 2. Code map

| Concern | Symbol / file |
| --- | --- |
| Profile | `ProviderProfile` in `crates/codegen/xai-grok-sampling-types/src/types.rs` — backends, `code_mode_transport`, `hosted_tool_dialect`, `native_web_search`, `request_metadata`, `session_auth`, `xai_services`. **No cache, compaction, tool-search, or modality fields.** |
| Adapter | `ProviderAdapter` in `crates/codegen/xai-grok-sampler/src/provider.rs`. Defaults: `sanitize_headers`, `apply_request_headers`, `sanitize_chat_request` (no-op), `patch_responses_request` (dialect match), `prompt_cache_key` (**Codex-only Some**), `supports_turn_state`, `ignores_unknown_response_event`. **No `sanitize_messages_request`, no usage mapper, no compaction hook.** Registry: `PROVIDER_REGISTRY` (13 entries). |
| Neutral conversation | `ConversationRequest` / `ConversationResponse` / `TokenUsage` in `crates/codegen/xai-grok-sampling-types/src/conversation.rs`. Request already has `prompt_cache_key` and `x_grok_cache_affinity_id`. |
| Chat wire | `ChatCompletionRequest` in `types.rs` — **no `prompt_cache_key` / `prompt_cache_retention` / `prompt_cache_options`**. `From<ConversationRequest>` drops the cache key. |
| Responses wire | `rs::CreateResponse::from(&ConversationRequest)` copies `prompt_cache_key` and always sets `prompt_cache_retention: None`. |
| Messages wire | `messages::MessagesRequest` / `CacheControl` / `ToolParam` in `messages.rs`. `CacheControl` is `{ type: "ephemeral" }` with **no `ttl`**. `MessagesRequest` has **no top-level `cache_control`**. `ToolParam` has **no `cache_control` / `defer_loading`**. `apply_cache_breakpoints` in `conversation.rs` stamps 2–3 block-level ephemeral breakpoints. |
| Google AI Studio | `google_ai_studio::GenerateContentRequest` has **no `cachedContents`**. Response `cached_content_token_count` maps into `TokenUsage.cached_prompt_tokens`. |
| Cache-key claim | `ApiBackend::forwards_prompt_cache_key()` is `matches!(self, Responses)` — Chat / Messages / Google AI Studio claim false. Test `prompt_cache_key_reaches_the_wire_only_where_the_backend_claims` locks this. |
| Adapter cache key | `ProviderAdapter::prompt_cache_key` returns `Some(session_id)` only for `ResponsesDialect::Codex`. xAI/DeepSeek/Meta/OpenAi/Chat-only profiles return `None`. Test `prompt_cache_and_event_policy_follow_provider_profile`. |
| Sampler fill | `SamplingClient` fills `inner.prompt_cache_key` from the adapter when empty (`client.rs` Responses path and Codex compact path). Chat Completions never has a field to fill. |
| Affinity | Session `cache_affinity_id` in `session/persistence.rs`; forks inherit. `x_grok_cache_affinity_id` on the request drives Codex headers; telemetry headers keep the real session id. |
| Hosted tools | `HostedTool::{WebSearch, XSearch, ClientCustom}`. `HostedToolDialect::hosted_tools` drops `XSearch` on OpenAI. `extra_tool_entries` emits raw JSON for web/X search. Response `BackendToolKind` already has `WebSearch`, `XSearch`, `CodeInterpreter`, `CodexRawInput` — request enum is narrower than response enum. |
| Tool surface | `EffectiveToolSurface` in `session/tool_surface.rs`. Code Mode transport from `ProviderProfile.code_mode_transport`. Client MCP discovery is `search_tool` + `use_tool` (BM25 in `session/tool_index.rs`), not a profile capability. |
| Code Mode deferred | `is_code_mode_deferred_tool` is a **name check for `"x_search"` only** (`session/code_mode.rs`). Unrelated to OpenAI `defer_loading` / Anthropic tool search. |
| Compaction host | `session/compaction.rs` branches `if provider == Codex && backend == Responses` into remote compact; everyone else uses `xai_grok_compaction::FullReplaceConfig`. `CompactionPolicy.remote_compaction_v2` is a session bool (default true) with **no profile field**. Crate `crates/common/xai-grok-compaction` is correctly provider-neutral. |
| Opaque replay | `ConversationRequest::raw_responses_input_replacements` projects `CodexRawInput` only on `ResponsesDialect::Codex` and `XSearch` only on `Xai`. DeepSeek/Meta/OpenAi fail closed (`None`). `CodexRawInput.cross_provider_fallback` is plaintext for a later non-Codex switch. |
| Catalog | `ModelEntryConfig` (`agent/config.rs`) has efforts, context window, `supports_backend_search`, Codex `input_modalities`. **No shared image/pdf/audio/pdf/cache/tool-search fields.** ACP meta `acceptsImages` / `inputModalities` is Codex catalog or `model_image_input::acp_accepts_images` (GLM-5 slug denylist; everyone else defaults true). |
| Telemetry | `TokenUsage.{cached_prompt_tokens, cache_creation_prompt_tokens}`. Chat Completions: `Usage.prompt_tokens_details.cached_tokens` (`From<Usage>`). Responses: `input_tokens_details.cached_tokens` (writes forced 0). Messages: `cache_read_input_tokens` / `cache_creation_input_tokens`. Google: `cached_content_token_count`. `/cache` reads `CacheTracker` (`session/cache_tracker.rs`). OTLP maps `cache_read` / `cache_creation`. **No `prompt_cache_hit_tokens` (DeepSeek), no `cache_write_tokens` (OpenAI GPT-5.6+).** |

## 3. Public contract (2026)

Fetched 2026-11-30. Each bullet is a vendor fact the shared layer must
represent, not a per-provider implementation.

### Caching

- **OpenAI Responses + Chat Completions** — Prompt caching is on by default. GPT-5.6+ supports implicit and explicit breakpoints (`prompt_cache_options.mode` = `implicit`\|`explicit`, `ttl` `30m`\|`12h` on Responses; Chat Completions documents `ttl` `30m` only). Earlier models: implicit only + `prompt_cache_key` for routing + `prompt_cache_retention` `in_memory`\|`24h`. Chat Completions create **does** accept `prompt_cache_key` and `prompt_cache_retention`. Measure `usage.input_tokens_details.cached_tokens` and `cache_write_tokens` (plus `cache_write_tokens_details.ttl_30m_tokens` / `ttl_12h_tokens`). Docs: [Prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching), [Chat Completions create](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create), [Responses create](https://developers.openai.com/api/reference/resources/responses/methods/create).
- **xAI Grok** — Automatic prefix caching on **both** Responses and Chat Completions. Recommends `prompt_cache_key` **or** header `x-grok-conv-id` (functionally identical; body key wins if both set). Report `input_tokens_details.cached_tokens` / `prompt_tokens_details.cached_tokens`. Docs: [Prompt Caching](https://docs.x.ai/developers/advanced-api-usage/prompt-caching), [Maximizing Cache Hits](https://docs.x.ai/developers/advanced-api-usage/prompt-caching/maximizing-cache-hits) (updated 2026-11-23).
- **Anthropic Messages** — Opt-in. **Automatic**: top-level `cache_control: {type: ephemeral, ttl?: 5m\|1h}` moves the breakpoint to the last cacheable block. **Explicit**: per-block `cache_control` (max 4). Tools → system → messages prefix order. Report `cache_read_input_tokens` / `cache_creation_input_tokens`. Docs: [Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching), [Messages create](https://platform.claude.com/docs/en/api/messages/create) (`anthropic-version: 2026-10-21` in examples).
- **Moonshot / Kimi Messages** — Top-level `cache_control` only; **markers inside `messages` are ignored**. TTL `5m`\|`1h`. Docs: [Kimi Messages API](https://platform.kimi.ai/docs/api/messages).
- **Google Gemini** — Implicit caching default for Gemini 2.5+. Min tokens 2048 (2.5) / 4096 (3/4). Gemini 4 / Interactions API: implicit only (no explicit `cachedContents`). Report `usageMetadata.cachedContentTokenCount` (`generateContent`) or `usage.total_cached_tokens` (Interactions). Docs: [Context caching](https://ai.google.dev/gemini-api/docs/caching) (updated 2026-10-13).
- **Fireworks** — Implicit, default on. Session affinity via `x-session-affinity` **or** `prompt_cache_key` **or** `user`. Headers `fireworks-cached-prompt-tokens` on dedicated. Docs: [Prompt caching](https://docs.fireworks.ai/guides/prompt-caching).
- **DeepSeek** — Automatic disk KV cache. No client breakpoint. Report `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens` (not OpenAI `cached_tokens`). Docs: [Context Caching](https://api-docs.deepseek.com/guides/kv_cache/).
- **OpenRouter** — Mix of implicit (OpenAI/DeepSeek/Gemini) and explicit Anthropic `cache_control`. Gateway sticky routing is automatic (60 min). Usage: `prompt_tokens_details.cached_tokens` and `cache_write_tokens`. Docs: [Prompt Caching](https://openrouter.ai/docs/guides/best-practices/prompt-caching).

### Tools / tool-search

- **OpenAI Responses** — Hosted: `web_search`, `file_search`, `code_interpreter`, computer use, image generation, remote MCP, shell, Skills. **Tool search** (`type: tool_search`) + `defer_loading: true` on functions/namespaces/MCP; `gpt-5.4+` only. Hosted vs `execution: client`. Loaded tools append at context end so the prefix cache survives. Docs: [Tool search](https://developers.openai.com/api/docs/guides/tools-tool-search), [Using tools](https://developers.openai.com/api/docs/guides/tools).
- **Anthropic** — `tool_search_tool_regex_20251119` / `tool_search_tool_bm25_20251119` plus `defer_loading: true`. Deferred tools are omitted from the cached prefix and injected as `tool_reference`. A deferred tool cannot also carry `cache_control`. Docs: [Tool search tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool), [Tool use with prompt caching](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-use-with-prompt-caching).

### Compaction

- **OpenAI / Codex** — Remote compact (`/responses/compact` and streaming compact-v2) returns opaque replacement items (`encrypted_content`). Must not replay on another dialect. `prompt_cache_key` is accepted on compact. Docs: compact CLI/reference on developers.openai.com.
- **Everyone else in this matrix** — No public remote-compact carrier equivalent to Codex V2. Local summary (Open Grok full-replace / two-pass) is the portable strategy.

## 4. Capability matrix

Score is of the **shared abstraction**, not of any one vendor. Cells:
Supported / Partial / Missing / N/A.

| Axis | Score | Code evidence | Doc evidence |
| --- | --- | --- | --- |
| **A. Implicit prefix caching** | Partial | Prefix-stable history is a session concern (`CacheTracker`). No profile flag. xAI sticky is `x-grok-*` headers, not a cache policy. | OpenAI/xAI/Gemini/DeepSeek/Fireworks document automatic prefix reuse. |
| **A. Explicit `cache_control`** | Partial | Messages block-level `CacheControl::ephemeral()` via `apply_cache_breakpoints`. No TTL. No tool-definition breakpoint. No OpenAI `prompt_cache_breakpoint`. | Anthropic explicit + automatic; Moonshot ignores in-message markers; OpenAI GPT-5.6+ explicit breakpoints. |
| **A. Automatic (top-level) caching** | Missing | `MessagesRequest` has no top-level `cache_control`. | Anthropic 2026 automatic caching; Kimi Messages top-level only. |
| **A. Session affinity / `prompt_cache_key`** | Partial | Request field exists; **Responses mapping only**; adapter fills it **only for Codex**. Chat Completions struct has no field. Fireworks `x-session-affinity` unused. | OpenAI Chat + Responses accept the key. xAI Chat + Responses accept key or `x-grok-conv-id`. Fireworks wants key or `x-session-affinity`. |
| **A. Retention / TTL** | Missing | `prompt_cache_retention` always `None`. `CacheControl` has no `ttl`. No `prompt_cache_options`. | OpenAI `30m`/`12h` and `in_memory`/`24h`; Anthropic `5m`/`1h`. |
| **A. `cached_tokens` telemetry** | Partial | `TokenUsage` + `CacheTracker` + `/cache` + OTLP `cache_read`. Responses writes forced 0. DeepSeek hit field unmapped. | OpenAI writes + TTL split; DeepSeek `prompt_cache_hit_tokens`; Gemini `cachedContentTokenCount`. |
| **A. Compaction vs warm prefix** | Partial | Remote Codex path preserves opaque items. Local full-replace **replaces** history (cache break by design). No profile warning. | OpenAI: keep prefix unchanged. Anthropic: tool-definition changes bust the whole cache. |
| **B. Client function tools** | Supported | `ToolSpec` + Chat/Responses/Messages mappings; `sanitize_chat_request` per adapter. | All listed vendors accept JSON function tools on at least one backend. |
| **B. Hosted / native tools** | Partial | `HostedTool` is web/X/custom only. OpenAI dialect drops X search. No file_search, computer, MCP hosted, Gemini google_search, Anthropic computer_use. | OpenAI/xAI/Anthropic/Gemini document richer hosted sets. |
| **B. Native tool-search / deferred** | Missing as profile | Client `search_tool`/`use_tool` is MCP-only BM25. Code Mode “deferred” is `x_search` name. No `defer_loading`, no `type: tool_search`. | OpenAI tool_search; Anthropic tool_search_tool_*. |
| **B. Strict schemas / parallel / streaming** | Partial | Fireworks schema rewrite in adapter. `stream_tool_calls` is xAI Responses-only (`supports_stream_tool_calls_request`). `ToolSpec` has no `strict` / `defer_loading`. | OpenAI strict + defer_loading; xAI `stream_tool_calls`. |
| **C. Live catalog capabilities** | Partial | Efforts + context window are populated. Image is Codex modalities or GLM-5 slug denylist. No pdf/audio/video/cache/tool-search fields on `ModelEntryConfig`. | OpenRouter `architecture.input_modalities`; Gemini `/models`; OpenAI model docs. |
| **C. Structured output** | Partial | `json_schema` on Chat + Responses; Messages uses StructuredOutput tool (`supports_native_schema`). Not a catalog capability. | OpenAI json_schema; Anthropic output_config.format. |
| **D. Local vs remote compact** | Partial | Host special-cases `ModelProvider::Codex`. `CompactionPolicy.remote_compaction_v2` is a bool, not a strategy enum. | Codex remote compact; others: local summary. |
| **D. Opaque-item isolation** | Supported | Dialect-gated replay + plaintext `cross_provider_fallback`. DeepSeek/Meta/custom never replay foreign items. | Architecture contract. |
| **E. Auth / isolation / live switch** | Supported | Three-axis split; adapters credential-free; export boundary on `xai_services`. | Keep; do not fold into cache/tool types. |
| **F. Wire sanitization / unknown events** | Partial | Chat sanitizers exist. No `sanitize_messages_request`. Unknown Responses events ignored only for Codex. | Codex forward-compat; Anthropic unknown stop reasons already caught. |

## 5. Gaps and issues

1. **P0 — `prompt_cache_key` is treated as Responses-only, and only Codex fills it.**
   - Current: `ApiBackend::forwards_prompt_cache_key` + `ChatCompletionRequest` omit the field. `ProviderAdapter::prompt_cache_key` is `None` except Codex. Auxiliary calls even document “only Responses sends the key” (`parent_cached_request`).
   - Documented: OpenAI Chat Completions, xAI Chat Completions, and Fireworks Chat Completions all accept `prompt_cache_key`. xAI documents body key **or** `x-grok-conv-id`.
   - Direction: make forwarding a **profile `CachePolicy`**, not a backend boolean. Chat Completions must grow the field. xAI adapter should return the affinity id (body key) **in addition to** existing `x-grok-conv-id` headers. Custom stays `None`.
   - Files: `types.rs` (`ApiBackend`, `ChatCompletionRequest`, `ProviderProfile`), `conversation.rs` (`From<ConversationRequest> for ChatCompletionRequest`), `provider.rs` (`prompt_cache_key` default), `client.rs` Chat send path, tests in sampling-types + `test_actor`.

2. **P1 — Messages caching is explicit-block-only and wrong for Kimi.**
   - Current: `apply_cache_breakpoints` stamps ephemeral on system last + two history positions. No top-level field, no TTL, no tool `cache_control`.
   - Documented: Anthropic automatic top-level `cache_control` is the multi-turn default; Kimi **ignores** in-message markers.
   - Direction: `CachePolicy.mode` of `Automatic` emits top-level `cache_control` (Kimi Messages / OpenCode Go Anthropic lane, and Anthropic-compatible custom). `Explicit` keeps/extends block markers + last-tool breakpoint. `AutomaticPlusExplicit` for Anthropic combining both (counts toward the 4-breakpoint cap).
   - Files: `messages.rs`, `conversation.rs` (`build_messages_request`), `ProviderProfile`, OpenCode Go / Custom profiles.

3. **P1 — Native tool-search / `defer_loading` is a Codex/OpenAI special case that does not exist.**
   - Current: MCP discovery is client `search_tool` + `use_tool`. Code Mode deferred = hide `x_search` from the exec description. No wire `tool_search` / `defer_loading`.
   - Documented: OpenAI hosted/client tool_search; Anthropic regex/BM25 tool search. Both exist specifically to **preserve the prompt cache** while shrinking tool schemas.
   - Direction: `ToolSearchCapability` on the profile. Values: `ClientMetaTools` (today’s search_tool/use_tool, every provider), `OpenAiHosted`, `OpenAiClientExecuted`, `AnthropicRegex`, `AnthropicBm25`, `None`. `ToolSpec.defer_loading` + optional `namespace`. Shell enables native search when the **profile + model capability** allow it; MCP meta-tools remain the fallback, not a Codex fork.
   - Files: `types.rs`, `conversation.rs` (`ClientTool` / `ToolSpec` / Responses tool JSON), `session/tool_surface.rs`, `session/code_mode.rs` (stop using a string equality for “deferred”).

4. **P1 — `HostedTool` / `HostedToolDialect` cannot describe non-web hosted tools.**
   - Current: request-side `HostedTool` is WebSearch / XSearch / ClientCustom. OpenAI dialect = web_search only. `native_web_search: bool` is the only other gate. Client Perplexity fallback is already correctly profile-gated.
   - Documented: OpenAI file_search, code_interpreter, computer, image_gen, MCP, tool_search; Anthropic computer/bash/web_search; Gemini google_search / code_execution.
   - Direction: extend `HostedTool` with variants that default to “drop unless dialect accepts”. Add `HostedToolDialect::{Anthropic, Google}` later; **do not** invent dialects in Custom. Client-tool fallbacks (`web_search`, `web_fetch`, `search_tool`) stay declared only when `native_web_search` is false **or** the specific hosted variant is absent.
   - Files: `conversation.rs` (`HostedTool`, `HostedToolDialect::hosted_tools`, `extra_tool_entries`), `tool_surface.rs`, `code_mode.rs` `hosted_tools_for_code_mode`.

5. **P1 — Compaction strategy is `if Codex` in the host, not a profile policy.**
   - Current: `session/compaction.rs` hard-matches `ModelProvider::Codex` + Responses. `CompactionPolicy.remote_compaction_v2` is a session bool. `xai-grok-compaction` is correctly dumb.
   - Documented: only Codex/OpenAI expose a remote compact carrier. Local summary is the portable path.
   - Direction: `CompactionStrategy::{LocalSummary, RemoteResponsesV2, RemoteResponsesUnary, None}` on `ProviderProfile`. Host matches the enum. Opaque replay stays dialect-scoped (`OpaqueHistoryKind` on `ResponsesDialect`, not on `ModelProvider`).
   - Files: `types.rs`, `xai-grok-agent/src/compaction.rs`, `session/compaction.rs`, `session/acp_session_impl/spawn.rs`.

6. **P2 — Catalog capabilities are effort/window-only; image defaults true.**
   - Current: `ModelEntryConfig` has no `ModelCapability`. ACP `acceptsImages` is Codex `input_modalities` or “not GLM-5”. PDF/audio/video absent. Cache/tool-search absent. Structured output not catalogued.
   - Documented: live `/models` often carries modalities, tools, and reasoning menus (OpenRouter, Gemini, OpenAI).
   - Direction: add `ModelCapability` populated by every `*_models.rs`. Fail closed for unknown modalities when the catalog actually sent an empty list; keep the GLM-5 denylist only as a **fallback** until Z AI/Fireworks catalogs grow a field.
   - Files: `ModelEntryConfig`, each `*_models.rs`, `agent/config.rs` ACP meta, `model_image_input.rs` (shrink toward catalog).

7. **P2 — Cache write / DeepSeek hit fields never reach `/cache`.**
   - Current: `PromptTokensDetails` has `cached_tokens` only. Responses mapper sets `cache_creation_prompt_tokens: 0`. DeepSeek `prompt_cache_hit_tokens` has zero references in-tree. `CacheStatus::NoCacheSupport` cannot distinguish “provider does not report” vs “missed a supported cache”.
   - Documented: OpenAI cache writes (and TTL split); DeepSeek hit/miss pair; Gemini cached content count (already mapped).
   - Direction: extend `TokenUsage` with optional `cache_write_prompt_tokens` (alias of creation, or keep creation as the portable write signal and map OpenAI writes into it). Adapter or backend mapper translates vendor keys. `CachePolicy.reports_cached_tokens` feeds `CacheTracker` so xAI/OpenAI/Gemini/DeepSeek/Fireworks/Anthropic are “supported” even at 0 on turn 1.
   - Files: `types.rs` `PromptTokensDetails`, `TokenUsage`, `stream/{chat_completions,responses,messages,google_ai_studio}.rs`, `cache_tracker.rs`.

8. **P2 — GPT-5.6+ `prompt_cache_options` / `prompt_cache_breakpoint` have no type.**
   - Current: nothing.
   - Documented: OpenAI 2026 Responses + Chat Completions.
   - Direction: optional `CacheOptions` on `ConversationRequest`, serialized only when `CachePolicy` says so. Default omit (implicit) so older models do not 400.
   - Files: `conversation.rs`, Responses/Chat mappings, Codex/xAI/Custom profiles.

9. **P3 — `ProviderAdapter` Chat-only sanitizer; Messages has none.**
   - Current: `sanitize_chat_request` only. Custom Messages only injects `anthropic-version`.
   - Direction: `sanitize_messages_request(&mut MessagesRequest)` default no-op; OpenCode Go / Custom can strip unsupported thinking/output_config. Keeps sanitization on the adapter, not in `build_messages_request`.
   - Files: `provider.rs`, `client.rs` Messages send.

10. **P3 — Code Mode “deferred tools” is a string fork.**
    - Current: `is_code_mode_deferred_tool(name) == name == "x_search"`.
    - Direction: hosted-tool dialect + `ToolSearchCapability` decide what is omitted from the exec description. `x_search` is Xai-dialect-only, not a Code Mode special.
    - Files: `session/code_mode.rs`.

## 6. Cache strategy recommendation

Introduce **`CachePolicy` on `ProviderProfile`** (Copy, defaultable). The
session always stamps `ConversationRequest.prompt_cache_key` /
`x_grok_cache_affinity_id` from `cache_affinity_id`. **Whether that key
reaches a given backend is a policy + mapping question**, not
`ApiBackend == Responses`.

Recommended policy shape:

```text
CachePolicy {
  mode: CacheMode,                  // None | Implicit | Explicit | Automatic | ImplicitAndExplicit
  affinity: CacheAffinityChannels,  // flags — never a single exclusive enum
  retention: CacheRetention,        // None | PromptCacheRetention | PromptCacheOptionsTtl | CacheControlTtl
  reports_reads: bool,
  reports_writes: bool,
  min_cacheable_tokens: Option<u32>, // advisory for /cache diagnostics
}

CacheAffinityChannels {             // all default false; Copy
  prompt_cache_key: bool,           // OpenAI/xAI/Fireworks/Meta body field
  x_grok_conv_id: bool,             // xAI only — RequestMetadataPolicy already sends it
  codex_session_headers: bool,      // Codex only: session-id / thread-id / x-client-request-id
  fireworks_session: bool,          // header x-session-affinity
  openrouter_session: bool,         // body session_id (preferred) or header x-session-id
  runinfra_session: bool,           // header x-session-id (+ x-parent-session-id for fan-out)
  opencode_go_session: bool,        // header x-opencode-session
}
```

Header **application** stays on `ProviderAdapter::apply_session_affinity_headers`
(adapter override). The flags only declare which channels are **legal** for
that profile so a live model switch cannot copy `x-grok-*` or Codex
`session-id` onto Fireworks/Go/RunInfra. Do **not** flip
`ApiBackend::forwards_prompt_cache_key()` to true for every Chat Completions
caller — Wafer, Z AI, and Kimi Chat must keep the body key omitted.

Per built-in profile (defaults the lead should land; vendors may refine):

| Profile | mode | affinity flags | retention | notes |
| --- | --- | --- | --- | --- |
| XAI | Implicit | `prompt_cache_key` + `x_grok_conv_id` | None | Docs: key or `x-grok-conv-id`; send both, key wins. Today: headers only, key not generated. Forks must stamp affinity id, not child session id. |
| CODEX | Implicit (plus options when catalog says GPT-5.6+) | `prompt_cache_key` + `codex_session_headers` | PromptCacheRetention / OptionsTtl by model | Keep `session-id`/`thread-id`; they are empirically required. |
| KIMI (Chat) | Implicit | none | None | Platform + Code share the profile. Do not send `prompt_cache_key` / in-message `cache_control` on Chat. |
| FIREWORKS | Implicit | `prompt_cache_key` + `fireworks_session` | None | Prefer body key; header is the local fallback if Chat mapping is not ready. |
| DEEPSEEK | Implicit | none | None | Map `prompt_cache_hit_tokens` → `cached_prompt_tokens`. Never send Codex key. |
| META | Implicit | `prompt_cache_key` | PromptCacheRetention (`24h` optional) | Sibling Meta research: stop stripping the body key. No Codex headers. |
| OPEN_CODE_GO | Automatic on Messages; Implicit on Chat | `opencode_go_session` | CacheControlTtl on Messages (`5m`) | Header `x-opencode-session` on every Go request. Messages: sibling currently uses in-message markers; prefer Automatic top-level for Kimi-compat models. |
| WAFER | Implicit | none | None | Sibling: no client cache-key field. Omit body key. |
| ZAI | Implicit | none | None | Sibling: implicit only; sending `prompt_cache_key` is a 400 risk. |
| RUNINFRA | Implicit | `runinfra_session` (+ optional `prompt_cache_key` later) | None | Header `x-session-id` first. Retention/options fields **400**. Never `x-grok-session-id`. |
| GEMINI | Implicit | none | None | Chat Completions + AI Studio; do not send `cachedContents` on Gemini 4. |
| OPENROUTER | Implicit; Explicit when routed model is Anthropic | `openrouter_session` (+ `prompt_cache_key` when OpenAI-shaped) | CacheControlTtl when Anthropic | Body `session_id` preferred; `x-session-id` fallback. Sticky 60 min. |
| CUSTOM | None | none | None | Least privilege. Optional later row `prompt_cache_key = "session"` — off by default. |

**Chat Completions participation (today the key is inert):**

1. Add `prompt_cache_key`, optional `prompt_cache_retention`, optional
   `prompt_cache_options` to `ChatCompletionRequest` with
   `skip_serializing_if`.
2. `From<ConversationRequest>` copies them.
3. `ApiBackend::forwards_prompt_cache_key` becomes
   `profile.cache_policy.forwards_key(backend)` — **true only when
   `affinity.prompt_cache_key` is set and the backend has a body field**
   (Chat + Responses for XAI/CODEX/FIREWORKS/META/OPENROUTER as listed;
   Chat-only Fireworks; Messages false; Google AI Studio false; Wafer /
   Z AI / Kimi / DeepSeek / Custom stay false).
4. `SamplingClient` Chat path calls `adapter.prompt_cache_key(...)` the
   same way Responses already does.
5. xAI: generate the key from affinity id (stop returning `None`).
   Keep `x-grok-conv-id` via existing `RequestMetadataPolicy::XGrokHeaders`.

**Messages participation:**

1. `CacheControl { type, ttl: Option<CacheTtl> }` with `5m`/`1h`.
2. `MessagesRequest.cache_control: Option<CacheControl>` (top-level automatic).
3. `ToolParam.cache_control` + `defer_loading`.
4. `apply_cache_breakpoints` becomes policy-driven: Automatic → top-level
   only; Explicit → current markers + last tool; both → automatic + tool
   breakpoint (leave one slot free).
5. Never send `prompt_cache_key` on Messages (not in the Anthropic grammar).

**How to measure hits:** keep `/cache` on `CacheTracker`. Classify
`NoCacheSupport` only when `reports_reads == false`. When
`reports_reads` and `cached_prompt_tokens == 0` on an intact prefix after
turn 1, that is a real miss (routing/TTL/compaction). Surface
`cache_creation_prompt_tokens` / OpenAI writes as a separate line so a
first-turn write is not a “miss”. Hit rate stays
`cached_prompt_tokens / prompt_tokens` with `prompt_tokens` = full
prompt (already the Open Grok convention).

Compaction: LocalSummary **will** break the prefix; that is expected.
Remote compact must keep the same `prompt_cache_key` (Codex compact
already does). After local compact, `/cache` should tag the next turn as
a planned break, not a mystery miss.

## 7. Tool strategy recommendation

Three layers, selected from **profile + model capability**, never from
slug:

1. **Client function tools** — always available (`ToolSpec`). Portable.
2. **Hosted tools** — `HostedToolDialect` + `HostedTool` variants.
   Emit only what the dialect serializes. Missing hosted search ⇒
   client `web_search` / Perplexity **only if** `native_web_search` is
   false (existing invariant).
3. **Tool search / deferred** — `ToolSearchCapability`:
   - `ClientMetaTools` — today’s `search_tool` + `use_tool` over BM25
     (`session/tool_index.rs`). Default for every profile, including
     Custom. Preserves cache by **not** putting every MCP schema in the
     prefix (already the point of the meta-tools).
   - `OpenAiHosted` / `OpenAiClientExecuted` — Responses `type:
     tool_search` + `defer_loading`. Enable when catalog
     `ModelCapability.tool_search` is true (gpt-5.4+). Prefer hosted
     when the inventory is known at request time.
   - `AnthropicBm25` / `AnthropicRegex` — Messages tool-search tools +
     `defer_loading`. Enable on Messages backends whose catalog says so
     (OpenCode Go Anthropic models, Custom Messages opt-in later — not
     by default).
   - Native deferred tools **append after** the cached prefix (OpenAI
     and Anthropic both document this). Client meta-tools already behave
     that way if we do not splice discovered schemas into the system
     prompt.

Code Mode: nested `tools.*` stay client-executed. Do not conflate
`is_code_mode_deferred_tool("x_search")` with native tool-search.
`x_search` is an Xai hosted tool; omit it from the exec description via
dialect filter.

Fallbacks: if native tool-search is unsupported, keep MCP
`search_tool`/`use_tool`. Never ship OpenAI `tool_search` JSON to xAI,
Kimi, Fireworks, or Custom.

## 8. Catalog / capability recommendation

Add a **provider-neutral** `ModelCapability` on `ModelEntryConfig`
(and therefore on live catalog rows). Every `*_models.rs` fills it;
ACP meta is a projection, not a second source of truth.

```text
ModelCapability {
  input_modalities: Vec<Modality>,   // Text, Image, Pdf, Audio, Video
  output_modalities: Vec<Modality>,
  reasoning_efforts: Vec<ReasoningEffortOption>,  // already exists; nest here over time
  structured_output: StructuredOutputSupport,     // NativeJsonSchema | Tool | None
  cache: ModelCacheCapability,                    // reports_reads, min_tokens, explicit_breakpoints
  tools: ModelToolCapability,                     // function, hosted: Vec<HostedToolKind>, tool_search
  context_window / max_output / max_request_bytes // already on the entry
}
```

Population rules:

- Live `/models` field wins when present and parseable.
- Curated fallback when the endpoint is id-only (Wafer, Z AI).
- Intersection policy stays per-provider (Fireworks enrich-only,
  DeepSeek/Meta intersect, OpenRouter/OpenCode Go opt-in).
- **Do not** infer provider from slug. **Do not** default image=true
  once a catalog row has an explicit empty modality list.
- GLM-5 denylist remains a curated overlay until those catalogs send
  modalities.

`CodexModelMetadata.input_modalities` folds into this struct so Codex
is not a parallel world.

## 9. Compaction recommendation

`CompactionStrategy` on `ProviderProfile` (not on `ApiBackend`, not
`if provider == Codex`):

| Strategy | Who | Behavior |
| --- | --- | --- |
| `LocalSummary` | Default (xAI, Kimi, Fireworks, DeepSeek, Meta, Gemini, OpenRouter, Wafer, Z AI, RunInfra, OpenCode Go, Custom) | Existing full-replace / optional two-pass in `xai-grok-compaction`. Auxiliary summarizer must keep using `prepare_conversation_for_verbatim_summarization` (strip reasoning, tool outputs, `BackendToolCall`). |
| `RemoteResponsesV2` | Codex (default) | Streaming compact over `/responses` with opaque items. Same `prompt_cache_key` / session headers. |
| `RemoteResponsesUnary` | Codex when `remote_compaction_v2` feature is off | Legacy `/responses/compact`. |
| `None` | Emergency / tiny-window Custom | Do not auto-compact; surface the overflow. |

Opaque isolation (keep, name it):

- `OpaqueHistoryKind::{None, CodexEncrypted, CodexCompactItems, XaiXSearch, AnthropicThinkingSignature, AnthropicRedactedThinking}`.
- Projection only by matching `ResponsesDialect` / Messages thinking blocks.
- Cross-provider switch: plaintext `cross_provider_fallback` only.
- Custom OpenAi dialect: **no** opaque replay (already true).
- Compaction crate stays free of `ModelProvider`.

## 10. Non-goals / do-not-copy

These remain **provider-private**. Shared types must not grow fields that
smuggle them across a live model switch:

- `x-grok-*` headers, doom-loop opt-in, xAI client-version gate
  (`RequestMetadataPolicy::XGrokHeaders` only).
- Codex `session-id` / `thread-id` / `x-client-request-id` /
  `x-codex-turn-state` / `x-codex-turn-metadata` /
  `x-openai-internal-codex-responses-lite`.
- OAuth stores (`codex-auth.json` vs `auth.json` scopes), 401 refresh,
  trusted hosts, `GROK_CODEX_INFERENCE_BASE_URL`.
- Kimi Platform vs Kimi Code keys, catalogs, hosts
  (`kimi::api_key` vs `kimi_code::api_key`).
- Opaque history JSON (`encrypted_content`, Codex compact items, xAI
  `x_search` call payloads).
- xAI-only exports / monotonic `ever_used_codex` field name.
- Image/video generation credentials (xAI Imagine vs explicit Codex
  Images opt-in).
- Per-provider Chat sanitizers that exist because a gateway 400s
  (Fireworks schema, Z AI `thinking` object, OpenRouter nested
  `reasoning`, Gemini effort remap). Those stay **adapter overrides**,
  not profile booleans copied onto other vendors.
- Inferring dialect, cache mode, or hosted tools from a model slug,
  base URL, or “OpenAI-compatible”.

## Recommended shared type / field list

Land these **first**, with default no-ops, before any per-provider slice
touches catalogs or adapters beyond filling the new fields.

### `xai-grok-sampling-types`

| Type / field | Location | Default |
| --- | --- | --- |
| `CacheMode` | `types.rs` | `None` |
| `CacheAffinityChannels` (flags, not exclusive enum) | `types.rs` | all false |
| `CacheRetention` | `types.rs` | `None` |
| `CachePolicy` | `types.rs`; field on `ProviderProfile` | `CachePolicy::NONE` |
| `CacheTtl` (`5m`/`1h`/`30m`/`12h`/`24h`/`in_memory`) | `types.rs` | n/a |
| `CacheOptions` `{ mode, ttl }` | `conversation.rs` on `ConversationRequest` | `None` (omit wire) |
| `ConversationRequest.prompt_cache_retention` | `conversation.rs` | `None` |
| `ChatCompletionRequest.{prompt_cache_key, prompt_cache_retention, prompt_cache_options}` | `types.rs` | omitted |
| `ApiBackend::forwards_prompt_cache_key(self, policy)` | `types.rs` | policy-driven |
| `CacheControl.ttl` | `messages.rs` | `None` → vendor 5m |
| `MessagesRequest.cache_control` | `messages.rs` | `None` |
| `ToolParam.{cache_control, defer_loading}` | `messages.rs` | omitted |
| `ToolSpec.{strict, defer_loading, namespace}` | `conversation.rs` | omitted / false |
| `ClientTool` function variant: same flags | `conversation.rs` | omitted |
| `ToolSearchCapability` | `types.rs`; on `ProviderProfile` | `ClientMetaTools` for built-ins, `None` for Custom |
| `HostedToolKind` + extra `HostedTool` variants (`FileSearch`, `CodeInterpreter`, `ComputerUse`, `ImageGeneration`, `Mcp`, `ToolSearch`, `GoogleSearch`, `CodeExecution`) | `conversation.rs` | dialect filter drops unknown |
| `HostedToolDialect::{Anthropic, Google}` (additive) | `types.rs` | unused until a profile sets them |
| `CompactionStrategy` | `types.rs`; on `ProviderProfile` | `LocalSummary`; Codex `RemoteResponsesV2`; Custom `LocalSummary` |
| `OpaqueHistoryKind` | `types.rs`; on `ResponsesDialect` helper | `None` except Codex/Xai |
| `Modality` | `types.rs` | n/a |
| `ModelCapability` | `types.rs`; on `ModelEntryConfig` | empty modalities + existing efforts |
| `StructuredOutputSupport` | `types.rs` | from `ApiBackend::supports_native_schema` until catalog overrides |
| `TokenUsage` keep `cached_prompt_tokens` / `cache_creation_prompt_tokens`; map OpenAI `cache_write_tokens` into creation/writes | `conversation.rs` | 0 |
| `PromptTokensDetails.cache_write_tokens` | `types.rs` | 0 |
| DeepSeek mapper: `prompt_cache_hit_tokens` → `cached_prompt_tokens` | Chat stream | 0 if absent |

### `xai-grok-sampler` `ProviderAdapter` (defaults no-op / profile-driven)

| Method | Default |
| --- | --- |
| `fn cache_policy(&self) -> CachePolicy` | `self.profile().cache_policy` |
| `fn prompt_cache_key(&self, session_id)` | Some(id) iff `affinity.prompt_cache_key`; XAI + CODEX + FIREWORKS + META (+ OPENROUTER when Chat mapping forwards the key) |
| `fn apply_session_affinity_headers` | Codex: `session-id`/`thread-id`/`x-client-request-id` only. Fireworks: `x-session-affinity`. OpenRouter: `x-session-id` (or Chat sanitizer injects body `session_id` — **not** a `ConversationRequest` field). RunInfra: `x-session-id` (+ `x-parent-session-id` for fan-out). OpenCode Go: `x-opencode-session`. Never `x-grok-*` except XAI. |
| `fn sanitize_messages_request(&mut MessagesRequest)` | no-op |
| `fn compaction_strategy(&self)` | `self.profile().compaction_strategy` |
| `fn tool_search_capability(&self)` | `self.profile().tool_search` |
| `fn map_prompt_cache_usage(...)` only if stream mappers cannot stay backend-generic | prefer backend mappers + small vendor aliases |

### Shell (after types exist)

| Field / hook | Where |
| --- | --- |
| `CacheTracker` consults `CachePolicy.reports_reads` | `session/cache_tracker.rs` |
| Compaction host matches `CompactionStrategy` | `session/compaction.rs` |
| `EffectiveToolSurface` reads `ToolSearchCapability` + hosted dialect | `session/tool_surface.rs` |
| Stop `is_code_mode_deferred_tool == "x_search"` | `session/code_mode.rs` |
| Every `*_models.rs` fills `ModelCapability` | catalogs |
| ACP meta projects `ModelCapability` | `agent/config.rs` |

Custom / fail-closed defaults: `CachePolicy::NONE`,
`ToolSearchCapability::None` (or ClientMetaTools if MCP is already on
for that session — MCP meta-tools are client-side and safe),
`hosted_tool_dialect: None`, `CompactionStrategy::LocalSummary`,
`OpaqueHistoryKind::None`.

Do **not** add OpenRouter `session_id`, Fireworks `user`, RunInfra
`x-parent-session-id`, or OpenCode Go `x-opencode-session` onto
`ConversationRequest`. Those are adapter header/sanitize hooks keyed
off `CacheAffinityChannels`.
