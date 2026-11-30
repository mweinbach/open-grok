# OpenCode Go — provider parity research

Fetched 2026-11-30. Code citations are this checkout. Public pages were
read with Exa (`web_search_exa` / `web_fetch_exa`) and re-fetched live
(`GET https://opencode.ai/inference/go/v1/models`,
`GET https://models.dev/api.json` `opencode-go` slice).

## 1. Scope

| Axis | Value |
| --- | --- |
| Identity | `ModelProvider::OpenCodeGo` (`serde` aliases `opencode-go`, `opencode_go`; `as_str()` = `opencode_go`) |
| Profile | `ProviderProfile::OPEN_CODE_GO` |
| Adapter | `OpenCodeGoProvider` in `xai-grok-sampler/src/provider.rs` |
| Backends (profile) | Chat Completions **and** Messages. `responses: None`. `google_ai_studio: false`. |
| Transport rule | **Model-owned.** Catalog maps each models.dev `provider.npm` (else provider-level `npm`) through `protocol_for_sdk`. Never infer protocol from `ModelProvider` or the base URL. |
| Auth store | `$OPENGROK_HOME/auth.json` scope `opencode_go::api_key`. Env `OPENCODE_API_KEY` wins. |
| Auth schemes | Chat Completions / `@ai-sdk/openai*`: `AuthScheme::Bearer`. Messages / `@ai-sdk/anthropic`: `AuthScheme::XApiKey`. |
| Trusted host | HTTPS host `opencode.ai` only (`opencode_go_models::is_trusted_api_base_url`). Stored keys are not sent to any other host. |
| Default base | `https://opencode.ai/zen/go/v1` (`OPENGROK_OPENCODE_GO_API_BASE_URL` override). |
| Catalog | Live `GET {base}/models` (ids) ∩ models.dev `opencode-go` metadata. Opt-in: `models.opencode_go_enabled_models` defaults **empty**. |
| Hosted tools | `hosted_tool_dialect: None`. Client function tools only. |
| Native web search | `false`. Settings `toolset.web_search_source.opencode_go` cannot resolve Native. |
| Code Mode | `CodeModeTransport::Unsupported`. |
| Request metadata | `StandardHeadersOnly` — `x-grok-*` stripped. |
| Session auth | `BuiltInSessionAuthKind::ApiKeyOnly`. No OAuth, no 401 refresh. |
| xAI services | `XaiServicePolicy::Denied` (monotonic export boundary, field still `ever_used_codex`). |

OpenCode Go is **not** xAI, Codex, Kimi, or OpenRouter. One Console API key
(`OPENCODE_API_KEY`) covers every Go model; the **wire protocol is per model**.

## 2. Code map

| Layer | Path | Symbols |
| --- | --- | --- |
| Identity / profile | `crates/codegen/xai-grok-sampling-types/src/types.rs` | `ModelProvider::OpenCodeGo`, `ProviderProfile::OPEN_CODE_GO`, `is_open_code_go()` |
| Messages + `cache_control` | `crates/codegen/xai-grok-sampling-types/src/messages.rs` | `CacheControl::ephemeral()`, `TextBlock.cache_control`, `ContentBlock::{Text,Image,ToolUse,ToolResult}` `cache_control`. `ToolParam` has **no** `cache_control`. `CacheControl` has **no** `ttl`. `MessagesRequest` has **no** top-level `cache_control`. |
| Messages conversion | `crates/codegen/xai-grok-sampling-types/src/conversation.rs` | `apply_cache_breakpoints`, `mark_message_cache_breakpoint`, `build_messages_request` |
| Adapter | `crates/codegen/xai-grok-sampler/src/provider.rs` | `OpenCodeGoProvider`: `sanitize_chat_request` only (clears `service_tier` + per-message `model_id`). Default `apply_session_affinity_headers` is a **no-op**. Does **not** pin `anthropic-version` (that is `CustomProvider` only). |
| HTTP | `crates/codegen/xai-grok-sampler/src/client.rs` | Chat: `endpoint("chat/completions")`. Messages: `endpoint("messages")`. Auth header from `SamplerConfig.auth_scheme`. Streams set `stream_options.include_usage: true` on Chat Completions. |
| Session affinity seam | `ProviderAdapter::apply_session_affinity_headers` | Codex fills `session-id` / `thread-id` / `x-client-request-id`. OpenCode Go inherits the empty default. `apply_request_headers` already passes `cache_affinity_id`/`session_id`. |
| Catalog | `crates/codegen/xai-grok-shell/src/opencode_go_models.rs` | `OPENCODE_GO_API_BASE_URL`, `OpenCodeGoModelsClient::query`, `protocol_for_sdk`, `reasoning_efforts_from_metadata`, `catalog_from_wire` |
| Catalog merge | `crates/codegen/xai-grok-shell/src/agent/models/resolution.rs` | Enabled-list retain: empty ⇒ no Go models in the picker |
| Auth | `crates/codegen/xai-grok-shell/src/auth/storage.rs` | `provider_api_key_scope` → `opencode_go::api_key` |
| Session rebuild / 401 | `session/acp_session_impl/sampler_turn.rs`, `turn.rs` | API-key 401 is not refreshable |
| Live Settings | pager `settings/defs.rs` (`opencode_go_api_key`, `opencode_go_models`), `dispatch/settings/setters.rs`, `app/effects/mod.rs` (`OPENCODE_GO_MUTATION_LOCK` FIFO) | `/login opencode-go` |
| Tests | `opencode_go_models.rs` `#[cfg(test)]` (protocol map, intersection, fail-closed enabled list, effort parse). Sampler registry/isolation tests mention `OpenCodeGo` as a peer, not a dedicated cache/header suite. Pager `settings_e2e.rs` / `login_e2e.rs`. |

`protocol_for_sdk` (authoritative in this checkout):

```text
@ai-sdk/anthropic            → (ApiBackend::Messages,         AuthScheme::XApiKey)
@ai-sdk/openai-compatible    → (ApiBackend::ChatCompletions,  AuthScheme::Bearer)
@ai-sdk/openai               → (ApiBackend::ChatCompletions,  AuthScheme::Bearer)
anything else                → omitted (warning)
```

Catalog fields **not** copied from models.dev / live `/models`: `limit.output`
(`max_completion_tokens` stays `None`), `modalities`, `tool_call`,
`structured_output`, `type` (`chat`/`embedding`/`decision`), live `api` /
`recommended_api` / `capabilities.cache`, `status: deprecated`.

`build_messages_request` always calls `apply_cache_breakpoints`: last system
block, latest cacheable message block, and the previous user turn (3 of 4
Anthropic slots). Thinking blocks are skipped. Tools are never marked.

## 3. Public contract (2026)

Official pages (verified 2026-11-30):

| Topic | What the page says | URL |
| --- | --- | --- |
| Product / plans | Go / Go Plus / Go Teams. Coding-agent traffic. Identify with a **product** User-Agent (`my-coding-agent/1.0`, not a generic SDK/HTTP library). Send a stable session id in **`x-opencode-session`**. | https://opencode.ai/docs/console/go/ (models.dev `doc` also lists https://opencode.ai/v2/docs/console/go/) |
| Harness base URLs | Pay-as-you-go `https://opencode.ai/inference`. **Go `https://opencode.ai/inference/go`**. Paths: `/openai/v1/chat/completions`, `/openai/v1/responses`, `/anthropic/v1/messages`, `/google/v1beta/models/:generateContent`. “Every API serves every paid and Go text model: Console sends a request to the model's own endpoint when it speaks that API, and **translates it otherwise**.” **“Go requires”** `x-opencode-session`. | https://opencode.ai/docs/console/harnesses/ |
| Inference API | Chat Completions for open models (kimi-k3, glm-5.3, minimax-m3, …). **Responses for GPT models.** **Messages for Claude and Qwen** (`max_tokens` required). Gemini native `generateContent`. Auth examples use `Authorization: Bearer`. Usage includes `opencode.tokens.{cache_read,cache_write_5m,cache_write_1h}` and Go `opencode.allowance`. | https://opencode.ai/docs/console/api/inference/ |
| Model list | `GET /inference/go/v1/models` (optional key). Items carry models.dev v2 fields plus `api` (one native protocol), `capabilities`, `modalities`, `go` limits. Auth: Bearer **or** `x-api-key`. | https://opencode.ai/docs/console/api/models/ |
| Prompt cache (OpenCode client) | Anthropic-shaped routes get automatic breakpoints: last tool, system, latest message, `cache_control: { "type": "ephemeral" }` (default 5m). Optional `settings.cache.ttl` (`5m` / `1h` on Messages; OpenAI `prompt_cache_retention` / `prompt_cache_options.ttl`). | https://opencode.ai/docs/models/ |
| models.dev | Canonical metadata for `opencode-go`. Provider `npm` `@ai-sdk/openai-compatible`, `api` **`https://opencode.ai/inference/go/openai/v1`**, `env` `OPENCODE_API_KEY`. Per-model `provider.npm` overrides the SDK. | https://models.dev/ · https://models.dev/api.json · https://github.com/anomalyco/models.dev |
| Anthropic caching | Explicit `cache_control` on blocks; optional top-level automatic `cache_control`; TTL `5m` / `1h`; usage `cache_read_input_tokens` / `cache_creation_input_tokens`; max 4 breakpoints; tools → system → messages. | https://platform.claude.com/docs/en/build-with-claude/prompt-caching |
| OpenAI caching | Implicit prefix cache; `prompt_cache_key` (Chat Completions / Responses); `usage.prompt_tokens_details.cached_tokens`. | https://developers.openai.com/api/docs/guides/prompt-caching |
| Legacy zen proxy | Docs PR #54777 moved examples from `/zen/go/v1` to `/inference/go`. Review: zen still **proxies** chat/responses/messages/models/usage. Native Gemini `generateContent` **404s on zen**; `inference/go` returns `MissingSessionID` without `x-opencode-session`. | https://github.com/anomalyco/opencode/pull/54777 · senpi#3377 |
| Cache affinity | Go sticky routing hashes `x-opencode-session`. Without it, upstream hops drop the prefix cache (historical DeepSeek/Qwen reports; later closed as “caching works when session is stable”). | https://github.com/anomalyco/opencode/issues/48116 |

Live `GET https://opencode.ai/inference/go/v1/models` (35 rows, 2026-11-30):

| Native `recommended_api` | SDK | Example ids |
| --- | --- | --- |
| `chat-completions` | `@ai-sdk/openai-compatible` | `glm-5.3`, `kimi-k3`, `deepseek-v4.1-flash`, `hy4`, `beam-free`, … |
| `messages` | `@ai-sdk/anthropic` | `claude-haiku-5-5`, `qwen3.8-max`, `qwen4-max`, `minimax-m3` |
| `responses` | `@ai-sdk/openai` | `gpt-6-luna`, `gpt-5.6-luna`, `grok-4.7`, `muse-spark-1.3-contributor` |
| `generate-content` / `interactions` | `@ai-sdk/google` | `gemini-4-argon` |
| `systemone` | `@ai-sdk/typesafe-ai` | `jev-1.14`, `gemini-decision-1`, `gpt-6-luna-decision` |
| `embeddings` | openai / openai-compatible | `text-embedding-3-small`, `qwen3-embedding-8b` |

`qwen4-max` advertises `capabilities.cache.explicit.ttl: ["5m","1h"]`.
`gemini-4-argon` / `hy4-flash` advertise implicit cache.

## 4. Capability matrix

Legend: **Supported** / **Partial** / **Missing** / **N/A**.

### A. Prompt caching

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Implicit prefix (Chat Completions) | **Partial** | Stable system/tools/history via local conversation; no `x-opencode-session`, so Go cannot pin the cache replica. `prompt_cache_key` does not reach Chat Completions (`ApiBackend::forwards_prompt_cache_key` is Responses-only). | Go caches by session header + implicit prefix. OpenAI `cached_tokens`. |
| Explicit `cache_control` (Messages) | **Partial** | `apply_cache_breakpoints` marks system + 2 message sites with `{type: ephemeral}`. No tool breakpoint, no `ttl`, no top-level automatic `cache_control`. | Anthropic + OpenCode: last tool, system, latest message; TTL 5m/1h. |
| Automatic provider-side (OpenAI/Gemini) | **Partial** | Chat Completions streams `include_usage`; `TokenUsage.cached_prompt_tokens` maps `prompt_tokens_details.cached_tokens`. Gemini native wire unused. | Gemini implicit; GPT native Responses unused. |
| Session affinity / `prompt_cache_key` / `x-opencode-session` | **Missing** | `OpenCodeGoProvider::apply_session_affinity_headers` is the trait default no-op. | Harnesses: **Go requires** `x-opencode-session`. |
| Sticky routing | **Missing** | No Go header; `x-grok-*` must not be sent. | Gateway sticky id = session header. |
| Cache TTL / retention | **Missing** | `CacheControl` has no `ttl`; Chat has no `prompt_cache_retention`. | 5m/1h Messages; OpenAI retention/options. |
| Reporting `/cache` | **Partial** | Messages stream maps `cache_read_input_tokens` + `cache_creation_input_tokens`. Chat maps `cached_tokens` only (writes 0). Ignores `usage.opencode.tokens.cache_read`. | Inference usage documents `opencode.tokens.cache_*`. |
| Compaction vs warm prefix | **Partial** | Local summary compaction (shared). No Go-specific prefix preservation. | N/A (no remote compact). |

### B. Tools

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Client function tools | **Supported** | `ToolMode::Direct`; Chat functions + Messages `tools`/`tool_choice`. | Live `capabilities.tools.supported: true` on chat models. |
| Native / hosted / cloud tools | **N/A** | `hosted_tool_dialect: None`. | No Go hosted web-search / computer-use dialect. |
| Tool search / deferred tools | **N/A** | Not in Go public API. | — |
| Strict schemas / parallel | **Partial** | Shared JSON-schema tools; no Go-specific `strict` / `parallel_tool_calls` rewrite. | Not documented as a Go extra. |
| Streaming tool deltas | **Supported** | Shared Chat + Messages stream parsers. | Standard SSE. |
| Tool result caps vs cache prefix | **Partial** | Shared truncation; Messages breakpoints skip thinking. Tools unmarked. | Anthropic: tools are the first cache layer. |

### C. Models and capabilities

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Live `/models` vs curated | **Partial** | Live ids ∩ models.dev. Fail-closed on missing metadata / unknown SDK. Enabled list empty. Does not read live `api` / `type` / `status`. | Live list is authoritative and richer than id-only. |
| Context / max output | **Partial** | `limit.context` → `context_window` (fallback 200_000). `limit.output` discarded; Messages then default `max_tokens=128_000`. | Live `limit.output` ranges 65536–1048576. 128k exceeds `hy4` / `qwen3.7-plus` (65536). |
| Multimodality | **Missing** | Catalog ignores `modalities`. | Many models: image/pdf/video/audio. |
| Reasoning efforts | **Partial** | `reasoning_options` `type=effort` only; no default; toggle/budget ignored. Chat keeps `reasoning_effort`. Messages maps effort → `thinking: adaptive` + `output_config.effort`. | Live effort menus; Qwen also has toggle + `budget_tokens`. |
| Structured output | **Partial** | Chat native schema; Messages uses StructuredOutput tool (`supports_native_schema` false). Catalog ignores `structured_output`. | Several models.dev rows `structured_output: true`. |
| Streaming + reasoning deltas | **Supported** | Shared Chat `reasoning_content` + Messages thinking stream. | Interleaved `reasoning_content` on many openai-compatible rows. |
| Service tiers / `/fast` | **N/A** | `service_tier` stripped. | No Go priority router. |
| Default / coding model | **N/A** | Nothing enabled until the user checks models. | Console estimates per-model request budgets; no single default. |

### D. Compaction and history

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Local summary compaction | **Supported** | Shared compaction host. | — |
| Provider remote compact | **N/A** | Profile has no Responses dialect / Codex turn state. | No Go remote-compact API. |
| Opaque history | **Supported** (isolation) | Denied xAI services; no Codex opaque replay. Messages thinking signatures stay on Messages. | Do not replay foreign encrypted items. |
| Cross-provider switch | **Supported** | Plaintext fallback. | — |
| Auxiliary summarizer routing | **Partial** | Shared “inherit unless explicit” policy. Go key must not leak to xAI/Codex aux routes. | — |

### E. Auth, isolation, live switch

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Credential store / env / trusted hosts | **Supported** | `opencode_go::api_key`, `OPENCODE_API_KEY`, host `opencode.ai`. Env key may follow `OPENGROK_OPENCODE_GO_API_BASE_URL`. | Key from Console; `oc_sk_…`. |
| 401 refresh | **N/A** | Explicit fail: cannot refresh API keys. | — |
| FIFO live mutation / fail-closed | **Supported** | Pager `OPENCODE_GO_MUTATION_LOCK` + generation; queued prompts held; session rebind. | — |
| Export boundary | **Supported** | `xai_services: Denied`. | — |
| Hosted search / image/video routing | **N/A** | Native search false; Imagine stays xAI. | — |

### F. Wire protocol

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Chat vs Messages vs Responses vs Gemini | **Partial** | Chat + Messages from models.dev npm. `@ai-sdk/openai` forced to Chat Completions though live `recommended_api` is **responses**. `@ai-sdk/google` dropped. Profile forbids Responses and Google AI Studio. Default base is legacy **zen** (`…/zen/go/v1/chat/completions` or `…/messages`), not `…/inference/go/{openai,anthropic,google}/…`. | Native protocols listed on live `api`. Translation exists, but Gemini generate-content is **not** on zen. |
| SSE unknown-event policy | **Supported** | Chat/Messages shared parsers (strict on known; not Codex ignore-side-channel). | — |
| Request sanitization | **Partial** | Drops `service_tier` + `model_id`. Keeps `reasoning_effort`. No Messages sanitizer. | Reject unknown GPT Responses-only fields if we ever send Responses. |
| Code Mode transport | **N/A** | `Unsupported` matches profile. | Go is not a Codex custom-grammar host. |

## 5. Gaps and issues

1. **P0 — no `x-opencode-session`.**
   - Current: `OpenCodeGoProvider` does not implement `apply_session_affinity_headers`. Sampling requests send User-Agent + auth only.
   - Documented: harnesses “Go requires” a stable `x-opencode-session` so Console can sticky-route and reuse the prompt cache. Gemini `generateContent` on `inference/go` already 400s `MissingSessionID` without it. Historical Go cache misses tracked hops when the session id was missing or unstable.
   - Direction: override `apply_session_affinity_headers` to set `x-opencode-session` from `cache_affinity_id`/`session_id` (same input Codex already receives). Do **not** send `x-grok-*`.
   - Files: `xai-grok-sampler/src/provider.rs` (`OpenCodeGoProvider`); tests in `provider.rs` / `client.rs`.

2. **P1 — `@ai-sdk/openai` models are Chat Completions, native API is Responses.**
   - Current: `protocol_for_sdk("@ai-sdk/openai")` → Chat Completions. Live ids `gpt-6-luna`, `gpt-5.6-luna`, `grok-4.7`, `muse-spark-1.*-contributor` have `recommended_api: responses` and **no** `api.chat-completions` entry. Profile `responses: None`.
   - Documented: “GPT models use the Responses API.” Console **can** translate Chat → native, but translation is the compatibility path, not the cache/reasoning-native path.
   - Direction: keep transport **model-owned**. Prefer live `api` / `recommended_api` (fallback models.dev npm). If native is `responses`, set `ApiBackend::Responses` with a **vanilla OpenAI** dialect (stateless, `store: false`, no Codex OAuth/turn-state/`prompt_cache_key` Codex headers). That needs `ProviderProfile::OPEN_CODE_GO.backends.responses` — **coordinating-lead glue**.
   - Files: `opencode_go_models.rs`; lead: `types.rs` profile, maybe a tiny `sanitize`/`patch_responses_request` on the adapter (OpenAI dialect, not Codex).

3. **P1 — `@ai-sdk/google` (Gemini 4 Argon) omitted; zen has no generate-content route.**
   - Current: unknown SDK → warning + drop. Default base `zen/go/v1` 404s native Gemini even if we mapped it.
   - Documented: Gemini uses `/inference/go/google/v1beta/models/:generateContent`. Requires session header.
   - Direction: either (a) map to `ApiBackend::GoogleAiStudio` with per-model base `https://opencode.ai/inference/go/google/v1beta` (profile currently `google_ai_studio: false` — lead glue), or (b) keep fail-closed and document that Gemini-on-Go is out of scope until the shared Gemini backend is allowed on this profile. Do not pretend Chat Completions on zen is the native Gemini wire.
   - Files: `opencode_go_models.rs`; lead: `OPEN_CODE_GO` backends.

4. **P1 — default base URL is the legacy zen proxy.**
   - Current: `OPENCODE_GO_API_BASE_URL = "https://opencode.ai/zen/go/v1"`. All models share that one base; sampler appends `/chat/completions` or `/messages`.
   - Documented: `https://opencode.ai/inference/go` + protocol path. models.dev `provider.api` is already `https://opencode.ai/inference/go/openai/v1`. Live per-model `api.*.base_url` differs by protocol. Zen still proxies Chat/Responses/Messages; Gemini does not.
   - Direction: discovery `GET https://opencode.ai/inference/go/v1/models`. Inference `base_url` **per model** from live `api[native].base_url` (Chat `…/openai/v1`, Messages `…/anthropic/v1`). Keep `OPENGROK_OPENCODE_GO_API_BASE_URL` as an override for the **Go plane**, not a reason to ignore per-model `api`. Trusted-host check stays `opencode.ai`.
   - Files: `opencode_go_models.rs` (`ModelInfo.base_url`); tests for per-model bases.

5. **P1 — Messages requests omit `anthropic-version`.**
   - Current: only `CustomProvider::apply_default_headers` inserts `anthropic-version: 2023-06-01`. OpenCode Go Messages uses `x-api-key` and no version header.
   - Documented: Anthropic Messages requires `anthropic-version`. Console CORS lists `Anthropic-Version`. Inference curl samples use Bearer without the version (gateway may inject). Native Anthropic-shaped Go models should still send it.
   - Direction: `OpenCodeGoProvider::apply_default_headers`: if `config.api_backend == Messages`, `entry().or_insert` the same `ANTHROPIC_VERSION` Custom uses. Do not overwrite extra_headers.
   - Files: `provider.rs`.

6. **P1 — `limit.output` ignored; Messages default 128k can exceed the model cap.**
   - Current: tests assert `max_completion_tokens` is `None`. `apply_message_defaults` then uses `ANTHROPIC_DEFAULT_MAX_TOKENS` (128_000). Live `hy4` / `hy4-flash` / `qwen3.7-plus` output = 65536.
   - Documented: `limit.output` caps the response.
   - Direction: copy positive `limit.output` into `ModelInfo.max_completion_tokens`. Still let user `[model.*]` overrides win.
   - Files: `opencode_go_models.rs`.

7. **P1 — non-chat live rows are not typed out.**
   - Current: any id with models.dev metadata and a known npm is offered (once enabled), including embeddings/decision if they appeared with `@ai-sdk/openai`. Live decision/embedding use unsupported SDKs today so they drop — fragile.
   - Documented: `type: chat | embedding | decision | image`. Coding agent should only enable `type=chat` (and `tools.supported`).
   - Direction: parse live `type` (and models.dev `type` when present). Skip non-chat. Prefer live `api` over npm when both exist.
   - Files: `opencode_go_models.rs` (`OpenCodeGoWireModel` currently `{id}` only — **must** deserialize the rest of the live object).

8. **P2 — Messages cache markers incomplete vs OpenCode/Anthropic.**
   - Current: system + 2 message breakpoints; no last-tool `cache_control`; no `ttl`; no top-level automatic `cache_control`.
   - Documented: OpenCode marks last tool, system, latest message; optional 1h TTL; Anthropic also documents request-level automatic caching.
   - Direction: add `cache_control` on `ToolParam` (shared type — lead) and mark the last tool in `apply_cache_breakpoints` **or** a Go-specific hook that still uses the shared Messages types. Optional `ttl: "5m"|"1h"` later; default omit (provider 5m).
   - Files: lead `messages.rs` / `conversation.rs`; Go tests that the wire JSON contains the markers.

9. **P2 — Chat Completions cache telemetry / `prompt_cache_key`.**
   - Current: `cached_tokens` mapped; `usage.opencode.tokens` ignored; no `prompt_cache_key` on Chat.
   - Documented: cache reads in `opencode.tokens.cache_read`; OpenAI `prompt_cache_key` helps routing on some stacks. Go’s documented affinity header is `x-opencode-session`, not `prompt_cache_key`.
   - Direction: session header first (gap 1). Optionally fold `opencode.tokens.cache_read` into `cached_prompt_tokens` when `cached_tokens` is 0. Do **not** send Codex session headers.
   - Files: Chat Completions usage parse (shared stream — lead if schema is global); adapter-only if it stays Go-shaped.

10. **P2 — reasoning toggle / `budget_tokens` unused.**
    - Current: fail-closed (no menu) when only toggle/budget exist (`qwen3.7-plus`, `minimax-m3`, `longcat-2.5`).
    - Documented: Qwen lists toggle + budget + effort.
    - Direction: keep fail-closed for budget_tokens (no shared wire yet). If toggle-only, expose None vs default-on via existing `ReasoningEffort::None` only when the vendor documents a `none` token — do not invent.

11. **P3 — User-Agent product token is `grok-shell`.**
    - Current: sampler `AGENT_PRODUCT = "grok-shell"`.
    - Documented: use a product UA, not `reqwest/…`.
    - Direction: existing product UA is already non-generic; optional later rename is branding, not a Go blocker. Do not send a fake `opencode/` UA.

12. **P3 — modalities / image input not catalogued.**
    - Current: no `modalities` on `ModelInfo`.
    - Direction: follow whatever shared catalog field the cross-cut slice adds; until then image `read_file` may still be sent and rejected by text-only models (`glm-5.3` text-only vs `glm-5.3-flash` multimodal).

## 6. Cache strategy recommendation

**Do not copy xAI `x-grok-*` or Codex `session-id`/`thread-id`/`prompt_cache_key` headers onto Go.**

1. **All Go chat requests (Chat, Messages, and any future Responses/Gemini):** send `x-opencode-session: <stable session id>` via `apply_session_affinity_headers`, using `cache_affinity_id` when a same-model fork should share the parent cache (same seam Codex uses). Decision/embedding (if ever called) may omit it per Go docs.
2. **Messages (`@ai-sdk/anthropic`):** keep shared `apply_cache_breakpoints` (implicit-style explicit markers). Add last-tool `cache_control` when `ToolParam` grows the field. Default TTL omitted (5m). Do not enable 1h until `/cache` shows 5m expiry is the limiter and the user/settings opt in.
3. **Chat Completions (`@ai-sdk/openai-compatible`):** rely on **implicit** prefix caching. Stabilize the prefix (tools, system, history). Session header is the hit-rate control. Do not invent Chat `cache_control`.
4. **Native Responses GPT (after profile glue):** vanilla OpenAI Responses, `store: false`, no Codex affinity headers. Optional `prompt_cache_key` only if Go’s OpenAI Responses path documents it **and** `forwards_prompt_cache_key` is true for that backend — still send `x-opencode-session`.
5. **Measure:** `/cache` `cached_prompt_tokens` / `cache_creation_prompt_tokens`, plus Go `usage.opencode.tokens.cache_read` when present. A 0% hit rate after the session header lands is a routing bug, not “Go has no cache.”

## 7. Tool strategy recommendation

- **Client function tools only.** Do not declare hosted `web_search`, computer use, or file search for this profile (`native_web_search: false` is correct).
- Keep `ToolMode::Direct`. Code Mode stays `Unsupported` (Go is not a Codex custom-grammar host).
- No deferred / `tool_search` API on Go.
- Preserve cache prefixes: truncation and compaction should append after tools+system, not rewrite them every turn.

## 8. Catalog / capability recommendation

- **Availability:** live `GET https://opencode.ai/inference/go/v1/models` (Bearer or `x-api-key`). Fallback: current zen URL still lists the same payload today; treat zen as legacy.
- **Protocol:** live `recommended_api` / `api` keys first; models.dev `provider.npm` fallback. Unknown native protocols (embeddings, systemone) stay omitted.
- **Enablement:** keep empty-by-default checklist. Do not auto-enable new live ids.
- **Limits:** `limit.context` and `limit.output` from live or models.dev; user `[model.*]` wins.
- **Efforts:** continue parsing `reasoning_options` `type=effort` with **no invented default** (gateway default).
- **Filter:** `type=chat` (or missing type + tool_call) only. Hide `status: deprecated` if live still returns them.
- **Modalities:** record when a shared `ModelInfo` field exists; until then, do not enable image tools against text-only ids.

## 9. Compaction recommendation

- **Local summary compaction only.** Go has no remote compact / encrypted history carrier.
- After compact, the Messages/Chat prefix changes — expect a cold cache; the session header still keeps routing sticky for the *new* prefix.
- Never replay Codex compact items or xAI X-Search history on a Go session.
- Auxiliary compact/recap models: explicit route + Go key only when the user selected a Go summarizer; otherwise do not inherit the chat Go key onto xAI.

## 10. Non-goals / do-not-copy

- Do **not** send `x-grok-*`, Codex `session-id`/`thread-id`/`x-codex-turn-state`, or Codex OAuth.
- Do **not** infer provider or protocol from slugs (`gpt-*`, `claude-*`, `gemini-*`) or from `opencode.ai` in the URL.
- Do **not** enable Responses by copying `ResponsesDialect::Codex` / `DeepSeek` / `Meta`. If Responses is added, use **vanilla OpenAI** (`store: false`, no `previous_response_id`).
- Do **not** share `opencode_go::api_key` with OpenRouter, xAI, or custom endpoints.
- Do **not** treat Console translation (“every API serves every model”) as permission to ignore native `api` metadata for Gemini or to skip `x-opencode-session`.
- Do **not** turn on hosted web search or xAI Imagine because a Go model name contains `grok`.
- Decision / embedding / System One are out of scope for the coding-agent loop.
