# DeepSeek direct — provider parity gap analysis

Research date: 2026-11-30. Public pages fetched via Exa from
[https://api-docs.deepseek.com](https://api-docs.deepseek.com). No live
`GET /models` call was made (no DeepSeek credentials in this environment).
This file is research only; it does not change Rust.

## 1. Scope

| Axis | Value in Open Grok today |
| --- | --- |
| Identity | `ModelProvider::DeepSeek` (`"deepseek"`). Never inferred from a slug or URL. |
| Profile | `ProviderProfile::DEEPSEEK` |
| Backends | Chat Completions **and** Responses (`ResponsesDialect::DeepSeek`). Messages is **off**. |
| Catalog split | Curated `deepseek-v4-pro` → `ApiBackend::ChatCompletions`. Curated `deepseek-v4-flash` → `ApiBackend::Responses`. |
| Hosted tools | `HostedToolDialect::OpenAi` (OpenAI-shaped `web_search`). `native_web_search: true`. |
| Code Mode | `CodeModeTransport::FunctionEnvelope` (`exec` is a function with required `source`). |
| Auth | API-key only. Store `$OPENGROK_HOME/auth.json` scope `deepseek::api_key`. Env `DEEPSEEK_API_KEY`. |
| Trusted host | `https` + host `api.deepseek.com` (`is_trusted_api_base_url`). Stored keys never leave that host. Env key may follow `OPENGROK_DEEPSEEK_API_BASE_URL`. |
| Request metadata | `RequestMetadataPolicy::StandardHeadersOnly` — no `x-grok-*`. |
| Session auth | `BuiltInSessionAuthKind::ApiKeyOnly` — no Codex OAuth, no xAI session. |
| xAI services | `XaiServicePolicy::Denied` (monotonic `ever_used_codex` export boundary). |
| Reasoning menu | Catalog: `low` / `high` (default) / `max`. Adapter also maps `none` / `minimal` / `medium` / `xhigh` / `ultra`. |
| Isolation | Must never inherit Codex cache keys, turn-state, OAuth, remote compaction, or xAI private headers. |

Official vendor identity (fetched 2026-11-30):

- Canonical model ids: **`deepseek-flash`** (DeepSeek-V4.1-Flash-1017) and **`deepseek-v4-pro`** (DeepSeek-V4-Pro-0813).
- Legacy ids `deepseek-v4-flash` and `deepseek-v4-flash-vision-exp` are still *accepted* but the models are retired; traffic is served by V4.1-Flash and billed at Flash rates.
- Both models document Chat Completions, Responses, and Anthropic Messages.
- Base URL (OpenAI format): `https://api.deepseek.com`. Anthropic format: `https://api.deepseek.com/anthropic`.

## 2. Code map

### Identity and profile

- `crates/codegen/xai-grok-sampling-types/src/types.rs`
  - `ModelProvider::DeepSeek`
  - `ResponsesDialect::DeepSeek` — “stateless (`store: false`), DeepSeek-owned reasoning-effort mapping”
  - `ProviderProfile::DEEPSEEK` — Chat + Responses, `FunctionEnvelope`, `HostedToolDialect::OpenAi`, `native_web_search: true`, `ApiKeyOnly`, `Denied`
  - `ProviderProfile` registry lookup `ModelProvider::DeepSeek => ProviderProfile::DEEPSEEK`
- `crates/codegen/xai-grok-models/default_models.json` — embedded rows `deepseek:deepseek-v4-pro` and `deepseek:deepseek-v4-flash`

### Adapter (credential-free)

- `crates/codegen/xai-grok-sampler/src/provider.rs`
  - `DeepSeekProvider` / `static DEEPSEEK_PROVIDER`
  - `sanitize_chat_request`: clears per-message `model_id`, `service_tier = None`
  - `patch_responses_request` → `patch_deepseek_responses_request`
  - `prompt_cache_key` → `None` (DeepSeek dialect)
  - `supports_turn_state` → false
  - `sends_doom_loop_opt_in` → false
  - `normalizes_response_events` → true
  - `ignores_unknown_response_event` → false (strict; Codex-only ignore)
- `patch_deepseek_responses_request` strips: `background`, `conversation`, `context_management`, `include`, `metadata`, `previous_response_id`, `prompt`, `prompt_cache_key`, `prompt_cache_retention`, `safety_identifier`, `service_tier`, `store`, `stream_options`, `truncation`. Removes `reasoning.summary`. Maps effort to `none`/`low`/`high`/`max`.

### Neutral conversation / tools

- `crates/codegen/xai-grok-sampling-types/src/conversation.rs`
  - `hosted_tools_for_provider`: OpenAI dialect keeps `WebSearch`, drops `XSearch`
  - `extra_tool_entries` emits `{ "type": "web_search", ... }` — **not** `deepseek_web_search`
  - `raw_responses_input_replacements(DeepSeek)` is empty (no xAI/Codex opaque replay) — tested
  - Chat path folds `ConversationItem::Reasoning` into assistant `reasoning_content`
  - Structured output maps to Chat `response_format.type = json_schema` and Responses `text.format` json_schema

### Catalog / auth / live switch

- `crates/codegen/xai-grok-shell/src/deepseek_models.rs`
  - `CURATED_DEEPSEEK_MODELS` (two entries), `DeepSeekModelsClient::query` → `GET {base}/models`
  - Intersection: live `data[].id` **exact-match** against curated `slug`
  - Ignores live `context_window`, `max_output_tokens`, `input_modalities`, `effort`, `api_capabilities`
  - `deepseek_reasoning_efforts()` omits `none`
- `crates/codegen/xai-grok-shell/src/auth/storage.rs` — `provider_api_key_scope` → `"deepseek::api_key"`
- `crates/codegen/xai-grok-shell/src/agent/models.rs`, `agent/models/resolution.rs`, `agent/config.rs` — catalog merge + env/base rewrite
- `crates/codegen/xai-grok-shell/src/agent/mvp_agent/acp_agent.rs` — `deepseek_models_apply_payload`
- Pager FIFO live mutation: `xai-grok-pager/src/app/effects/mod.rs` (`DEEPSEEK_MUTATION_LOCK` / `UpdateDeepSeekApiKey` / `apply_deepseek_models`)
- Rebind: `dispatch/task_result.rs` (`DeepSeekApiKeyUpdated`, `RebindDeepSeekModel`), `dispatch/settings/setters.rs`
- Settings: `settings/defs.rs` keys `deepseek_api_key`, `toolset.web_search_source.deepseek`
- Login: `slash/commands/login.rs` (`/login deepseek` → `OpenDeepSeekApiKeyEditor`)

### Tools / search source

- `crates/codegen/xai-grok-shell/src/session/tool_surface.rs` — DeepSeek Code Mode mixed: function `exec`/`wait` + OpenAI hosted `web_search`; strips `XSearch`
- `crates/codegen/xai-grok-shell/src/tools/config.rs` — DeepSeek default `WebSearchSource::Xai` (not Native). Native hosted search is suppressed only when an alternate client source actually resolves.

### Streams / HTTP

- `crates/codegen/xai-grok-sampler/src/stream/{chat_completions,responses}.rs`
- `crates/codegen/xai-grok-sampler/src/client.rs` — DeepSeek accepts Chat **and** Responses clients; no Codex turn-state / lite headers
- Chat Completions `Usage` maps cache via `prompt_tokens_details.cached_tokens` only. DeepSeek Chat documents top-level `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens` (not wired).
- Responses usage maps `input_tokens_details.cached_tokens` (covered by actor test).

### Tests (owned behavior)

- `deepseek_models.rs` unit tests: trusted hosts, stored-key scoping, curated capabilities, Bearer catalog query
- `provider.rs`: `deepseek_strips_internal_message_model_ids`, `deepseek_responses_normalizes_effort_and_drops_unsupported_state`, dialect isolation vs Codex lite
- `xai-grok-sampler --test test_actor`: `deepseek_flash_responses_uses_stateless_wire_and_provider_key` (no `x-grok-*`, no `store`/`prompt_cache_key`, system role kept, OpenAI `web_search` declared, xAI `x_search` absent, cached_tokens + reasoning_tokens)
- `tool_surface.rs`: `deepseek_mixed_mode_uses_function_exec_and_openai_hosted_search`
- `conversation.rs`: DeepSeek Responses must not replay xAI/Codex opaque history
- `agent_rebuild.rs`: DeepSeek search-source suppression

## 3. Public contract (2026)

Fetched pages (canonical):

| Topic | URL | What the page actually says |
| --- | --- | --- |
| Models & pricing | https://api-docs.deepseek.com/quick_start/pricing/ | Ids `deepseek-flash` and `deepseek-v4-pro`. 1M context, 384K max output. Thinking default on. JSON output, tool calls, Responses, Anthropic, Chat Prefix (beta), FIM (non-thinking only). Vision **yes** on Flash, **no** on Pro. Cache-hit vs miss pricing, peak/off-peak. Legacy `deepseek-v4-flash` still accepted, retired. |
| V4.1-Flash announcement | https://api-docs.deepseek.com/news/news260910/ | Use `deepseek-flash`. V4-Flash retired. V4-Pro being phased out; from 2026-09-14 04:00 UTC `deepseek-v4-pro` requests route to V4.1-Flash at Flash rates until V4.1-Pro launches. Pricing page still lists Pro as V4-Pro-0813 — treat both as current until `/models` drops an id. |
| App-experience tools | https://api-docs.deepseek.com/news/news261113/ | Flash: web search, deep-thinking search, file input, URL reading, safety checks across Messages / Responses / Chat Completions. Enable with `deepseek_web_search` and `deepseek_read_url`. |
| List models | https://api-docs.deepseek.com/api/list-models/ | `GET /models` returns `id`, `name`, `context_window`, `max_output_tokens`, `input_modalities` (`text`/`image`), `effort.supported_levels` / `default_level` (`none` not included), `api_capabilities.anthropic_messages.{system_prompt_update, tool_update}`. |
| Chat Completions | https://api-docs.deepseek.com/api/create-chat-completion/ | Models `deepseek-flash` \| `deepseek-v4-pro`. `thinking.type` enabled/disabled (wins over effort). `reasoning_effort` `none`/`low`/`high`/`max` (`minimal`→low, `medium`/`xhigh`→high). `response_format.type` **only** `text` \| `json_object`. Tools: `function`, `deepseek_web_search`, `deepseek_read_url`. `tool_choice` `required` / named **400 in thinking mode**. Assistant `reasoning_content` + `server_tool_calls`. `user_id` (not OpenAI `user`) for KV-cache isolation. |
| Thinking mode | https://api-docs.deepseek.com/guides/thinking_mode/ | Default thinking on, default effort `high`. Chat: `thinking` object + `reasoning_effort`. Responses: `reasoning.effort` `none/low/high/max` (`none` disables). With tools, replay **all** prior `reasoning_content` or the API returns **400**. Without tools, CoT need not be replayed. |
| Responses API | https://api-docs.deepseek.com/guides/responses_api/ | Stateless. `deepseek-flash` and `deepseek-v4-pro`. `web_search` **supported on Pro, ignored on Flash**. Client `tool_search` (`execution: client`) on Flash. `deepseek_web_search` / `deepseek_read_url` supported; cannot combine with `web_search`. Custom tools: **only** `{"type":"custom","name":"apply_patch"}`; other custom names **400**. `prompt_cache_key` / `prompt_cache_retention` not supported; context cache is automatic. `store` always false. Reasoning `summary` accepted, never generated. Image input on Flash. SSE events listed (no `[DONE]`). Unknown top-level params silently ignored. |
| Web tools | https://api-docs.deepseek.com/guides/web_tools/ | Flash-oriented server tools. `deepseek_web_search` (search / deep-thinking search) + `deepseek_read_url`. Available on Messages, Responses, and Chat Completions. Model decides; naming them in `tool_choice` is **400**. Replay `kind`/`signature` / `server_tool_calls` unchanged. Server-side search+fetch no longer billed as tool units after 2026-11-18 (UTC+8); results billed as tokens. |
| Tool calls / deferred | https://api-docs.deepseek.com/guides/tool_calls/ | Deferred loading: Messages `defer_loading` + `tool_reference` / `tool_addition`; Responses `tool_search` + `tool_search_output`; **Chat Completions: not supported**. Flash only; Pro ignores deferred loading. Deferred tools preserve the cache prefix. |
| Context caching | https://api-docs.deepseek.com/guides/kv_cache/ | Automatic on-disk prefix cache. Hit requires a **full match** of a persisted prefix unit (request boundary, common-prefix detection, or fixed token intervals). Chat usage: `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens`. TTL hours–days, best-effort. No client breakpoints. |
| JSON output | https://api-docs.deepseek.com/guides/json_mode/ | `response_format: { "type": "json_object" }` plus the word `json` in the prompt. Not JSON Schema. Non-JSON output is replaced with spaces. |
| Anthropic Messages | https://api-docs.deepseek.com/guides/anthropic_api/ and https://api-docs.deepseek.com/api/create-message/ | `https://api.deepseek.com/anthropic`. `cache_control` **ignored**. `defer_loading` on Flash. Web tools + Anthropic `web_search`. Images on Flash only; Pro replaces images with `[Unsupported Image]`. |
| FIM (beta) | https://api-docs.deepseek.com/guides/fim_completion/ | `https://api.deepseek.com/beta` completions, max 4K, non-thinking. Not an agent turn protocol. |
| Rate limit | https://api-docs.deepseek.com/quick_start/rate_limit/ | Flash 2500 concurrent, Pro 500. `user_id` isolates KV cache and concurrency. Keep-alive: empty lines / `: keep-alive`. |
| Errors | https://api-docs.deepseek.com/quick_start/error_codes/ | 400/401/402/408/413/422/429/500/503/504. 401 is bad key (no refresh). |

## 4. Capability matrix

Legend: **Supported** / **Partial** / **Missing** / **N/A**.

### A. Prompt caching

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Implicit prefix caching | **Partial** | Full history replay on both backends; no explicit prefix-stability policy. Compaction can rewrite the leading prefix. | Automatic disk cache; hit iff the new request **fully matches** a persisted prefix unit. |
| Explicit `cache_control` | **N/A** | Messages types exist globally; DeepSeek profile has `messages: false`. | Anthropic `cache_control` is **ignored**. |
| Automatic provider-side caching | **Supported** (happens without client fields) | Adapter correctly omits `prompt_cache_key` / `prompt_cache_retention`. | Automatic; those fields “Not supported”. |
| Session affinity / `prompt_cache_key` / `session_id` | **N/A** (vendor has no API) | `prompt_cache_key()` is `None`; fields stripped. | Not supported. Isolation knob is Chat `user_id` / Responses `user`. |
| Sticky routing / replica headers | **N/A** | No DeepSeek sticky headers. Must not send `x-grok-*` or Codex session ids. | No such headers documented. |
| Cache TTL / retention knobs | **N/A** | Stripped. | No client TTL. Server clears unused entries in hours–days. |
| Reporting `cached_tokens` | **Partial** | Responses: `input_tokens_details.cached_tokens` → `TokenUsage.cached_prompt_tokens` (tested). Chat: only `prompt_tokens_details.cached_tokens`; DeepSeek’s `prompt_cache_hit_tokens` is not mapped. | Chat: `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens`. Responses: `input_tokens_details.cached_tokens`. |
| Compaction vs warm prefix | **Partial** | Local Grok Build compaction (not DeepSeek-specific). | Any rewrite of the leading system/tools/history prefix misses the cache until a new prefix unit is persisted. Deferred tools are the documented way to grow tools without busting the prefix. |

### B. Tools

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Client function tools | **Supported** | Shared JSON-schema functions, parallel calls, `tool_choice`. Chat sanitizer does not touch tools. | Function tools on all three APIs. Parallel always on in Responses (`parallel_tool_calls` ignored). Chat: `required`/named choice **400 while thinking**. |
| Native / hosted web search | **Partial** (wrong shape on Flash; inverted model flag) | Flash `supports_backend_search: true` emits OpenAI `{type: web_search}`. Pro flag is **false**. Default search source is **xAI client**, not Native. | Responses OpenAI `web_search`: **Pro only; ignored on Flash**. Flash native tools are `deepseek_web_search` + `deepseek_read_url` on **all** backends. Cannot combine with `web_search`. |
| Native URL read / deep search | **Missing** | No `deepseek_read_url` declaration; no replay of `server_tool_calls` / encrypted signatures. | First-class on Flash. Deep-thinking search when thinking is on. |
| Native tool search / deferred | **Missing** | No `tool_search` / `defer_loading`. Code Mode `described_tools` is not this API. | Flash Responses: client `tool_search`. Flash Messages: `defer_loading`. Chat: not supported. Pro: ignored. |
| Strict schemas / name length | **Partial** | Shared JSON schema. Fireworks-style additionalProperties normalization is **not** applied. | Function `strict` is beta on Chat. Names ≤128, `[a-zA-Z0-9_-]`. |
| Streaming tool-call deltas | **Supported** (Responses + Chat) | Responses `function_call_arguments.delta`; Chat native fragments. `supports_stream_tool_calls_request` is xAI-only (correct — do not send that flag). | Responses lists those events. Chat streams tool_call fragments. |
| Hosted custom `apply_patch` | **Missing** (intentionally using function `exec`) | Code Mode sends function envelope `exec`, not `type: custom`. | Only custom name allowed is `apply_patch`; any other custom **400**. Function `exec` is the safe transport. |
| Result caps vs cache prefix | **Partial** | Shared output caps. | Changing the leading `tools` array busts the prefix; deferred load appends after history. |

### C. Models and capabilities

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Live `/models` vs curated | **Partial** | Live ∩ curated by **exact slug**. Unknown ids fail closed. Live metadata unused. | `/models` is now a capability catalog (windows, modalities, efforts, per-protocol flags). Canonical id is `deepseek-flash`, not `deepseek-v4-flash`. |
| Context / max output | **Supported** (hard-coded) | 1_000_000 / 384_000 on both curated rows. | Same numbers. Default max_tokens: 8K non-thinking, 64K thinking, 128K at `max`. |
| Multimodality | **Partial** | `model_image_input` defaults **true** for unknown slugs, so **Pro would accept images**. Catalog has no `input_modalities`. | Flash: images (JPEG/PNG/GIF/WebP, URL or base64, also tool outputs). Pro: **not supported**. File/PDF parsing via `file_id` on Flash. No audio/video generation in the chat models. |
| Reasoning efforts | **Partial** | Picker: low/high/max (high default). Adapter maps the full Open Grok menu onto none/low/high/max. **`none` is not in the picker.** Chat does not send a `thinking` object (OK: omitted thinking follows `reasoning_effort`). | `none` disables thinking. Default thinking **on**, effort `high`. Aliases match the adapter. |
| Structured output | **Partial** | Shared `json_schema` on Chat and Responses. | Chat: **`json_object` only**. Responses: `text.format` “fully supported” (likely includes json_schema — verify before relying). Prompt must contain `json`. |
| Streaming + reasoning deltas | **Supported** | Chat `delta.reasoning_content`; Responses `response.reasoning_text.delta` (actor test). | Documented. |
| Service tiers / `/fast` | **N/A** | `service_tier` stripped. | `service_tier` not supported (Responses) / ignored (Messages). Peak/off-peak is account billing, not a request field. |
| Default / coding model | **Partial** | Two curated rows; Flash is the Responses/Code Mode route. UI still labels “V4 Flash 0731”. | Vendor default for new work is `deepseek-flash` (V4.1-Flash-1017). |

### D. Compaction and history

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Local summary compaction | **Supported** | Shared Grok Build local/summary path. | Stateless API; client must send full history. Local compact is the only option. |
| Provider remote compact | **N/A** | Must not use Codex `/responses/compact`. | No compact endpoint. `previous_response_id` / `conversation` not supported. |
| Opaque history items | **Supported** (fail-closed) | DeepSeek dialect does not replay xAI `x_search` or Codex compaction carriers. Reasoning `encrypted_content` stripped (`include` removed). | Reasoning: plaintext `content` merged; `summary` / `encrypted_content` unsupported. Web-tool `signature` / `server_tool_calls` **are** opaque and **must** be replayed for URL-read restore — Open Grok does not model them. |
| Cross-provider switch | **Supported** (policy) | Denied xAI exports; plaintext fallback. | n/a |
| Auxiliary summarizer routing | **Partial** (shared) | Must use explicit DeepSeek credentials when the chat route is DeepSeek; no DeepSeek-specific test named in this slice. | n/a |

### E. Auth, isolation, live switch

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Credential store / env / trusted hosts | **Supported** | `deepseek::api_key`, `DEEPSEEK_API_KEY`, host-scope tests. | Bearer on OpenAI paths; `x-api-key` or Bearer on Anthropic. |
| 401 refresh | **Supported** (fail-closed) | Sampler turn: DeepSeek 401 cannot refresh; surface error. | 401 = bad key. |
| Logout | **Supported** | `clear_provider_api_key`; `/login deepseek` editor. | n/a |
| FIFO live mutation / fail-closed | **Supported** | Pager `DEEPSEEK_MUTATION_LOCK` + generation tokens; queued prompts pause until rebind. | n/a |
| Export boundary | **Supported** | `xai_services: Denied`. | n/a |
| Hosted-search source | **Partial** | Default source **xAI**, not Native. Native OpenAI `web_search` only appears when client search is Disabled **and** Flash `supports_backend_search`. | Native tools are DeepSeek-typed on Flash; OpenAI `web_search` on Pro Responses. |
| Image/video routing | **N/A** / **Partial** | Imagine/video stay xAI. Flash vision is in-band `input_image`, not Imagine. | No image-generation model in this API. |

### F. Wire protocol

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Chat Completions | **Supported** (Pro) | Sanitizer + reasoning_content fold. | Full Chat API including web tools and thinking. |
| Responses | **Supported** (Flash) | Dialect patch + stateless strip. Pro **not** routed here despite vendor support. | Both model ids. |
| Messages | **Missing** | `backends.messages: false`; `validate_backend(Messages)` errs. | First-class `/anthropic/v1/messages`. Best deferred-tool story. |
| SSE unknown-event policy | **Partial** | DeepSeek **strict** (does not ignore unknown `response.*`). | Flash web tools / `tool_search_call` introduce events the Codex ignore-list would swallow; strict is safer until those items are typed. |
| Request sanitization | **Supported** | Chat: drop `model_id`/`service_tier`. Responses: drop unsupported OpenAI state fields. | Unsupported Responses params are ignored by the server; Open Grok omits them anyway (correct). |
| Code Mode transport | **Supported** | `FunctionEnvelope`. Tests forbid native custom `exec`. | Custom tools other than `apply_patch` **400**. Function envelope is the correct choice. |

## 5. Gaps and issues

### P0 — break

1. **Flash native web search is a silent no-op.**
   - **Current:** Flash `supports_backend_search: true` declares OpenAI `{ "type": "web_search" }`. When the user has no xAI/Perplexity client search, that hosted declaration is **not** suppressed.
   - **Documented:** Responses `web_search` is **ignored with `deepseek-flash`**. Flash search is `deepseek_web_search` (+ optional `deepseek_read_url`). Combining them with `web_search` is invalid.
   - **Direction:** Stop emitting OpenAI `web_search` on Flash. Emit DeepSeek server tools. Keep OpenAI `web_search` as a Pro-Responses option. Default `toolset.web_search_source.deepseek` to **Native** once the declaration works.
   - **Files:** `deepseek_models.rs` (per-model search kind), `conversation.rs` `extra_tool_entries` / `HostedToolDialect` (lead glue), `tool_surface.rs`, `tools/config.rs` default, `test_actor.rs` (today **asserts** the wrong `web_search` shape).

2. **Live catalog intersection keys on a retired slug.**
   - **Current:** Curated slug `deepseek-v4-flash`. `catalog_from_wire` keeps a row only if live `data[].id` equals that slug. Unknown ids are dropped.
   - **Documented:** Canonical id is `deepseek-flash`. Legacy `deepseek-v4-flash` is still accepted on inference but `/models` is described as listing current identifiers. If live `/models` returns only `deepseek-flash`, **Flash disappears from the picker** (fail-closed empty catalog partition).
   - **Direction:** Treat `deepseek-flash`, `deepseek-v4-flash`, and `deepseek-v4-flash-vision-exp` as aliases of one curated Flash row. Wire the **canonical** id `deepseek-flash`. Keep the catalog key `deepseek:deepseek-v4-flash` (or add a stable alias) so existing sessions do not break. Confirm with a recorded `/models` fixture.
   - **Files:** `deepseek_models.rs`, `default_models.json`, user-guide 11-custom-models.md (lead/docs follow-up), sampler tests still sending `deepseek-v4-flash`.

### P1 — missing capability

3. **Hosted-search capability is inverted across models.**
   - **Current:** Flash = backend search on; Pro = off (client `web_search` function or xAI fallback).
   - **Documented:** OpenAI `web_search` works on **Pro** Responses; it is ignored on Flash. Flash wants DeepSeek web tools on every backend, including Chat Completions.
   - **Direction:** Per-model `hosted_search_kind`: Flash → DeepSeek web tools; Pro Responses → OpenAI `web_search`; Pro Chat → DeepSeek web tools or move Pro to Responses (gap 4).
   - **Files:** `deepseek_models.rs`, hosted-tool mapping (lead), `tool_surface.rs`.

4. **V4 Pro is still Chat-only even though Responses is documented for both ids.**
   - **Current:** Comments and user-guide: “until the provider exposes Responses support for it.”
   - **Documented:** Responses `model` supports `deepseek-flash` **and** `deepseek-v4-pro`. Pricing table: Responses API ✓ for both.
   - **Direction:** Optionally route Pro through `ResponsesDialect::DeepSeek` so it shares Code Mode + OpenAI `web_search`. Keep Chat as a fallback. Do **not** inherit Codex turn-state when flipping the backend.
   - **Files:** `deepseek_models.rs`, `default_models.json`, `ProviderProfile` already allows both backends.

5. **Flash client `tool_search` / deferred tool loading is unimplemented.**
   - **Current:** All client tools go in the leading `tools` array (cache-hostile for large catalogs).
   - **Documented:** Flash Responses `tool_search` with `execution: "client"`; reply `tool_search_output` with definitions. Messages `defer_loading`. Chat has no deferred API. Pro ignores it.
   - **Direction:** Map Open Grok deferred/described tools onto Responses `tool_search` for Flash only. Do not send `execution: "server"`.
   - **Files:** `session/code_mode.rs` / tool surface (lead glue for a `ToolDiscovery` profile flag), Responses stream (`tool_search_call` items), tests.

6. **Anthropic Messages backend is documented and disabled.**
   - **Current:** `backends.messages: false`.
   - **Documented:** Full Messages API, including the richest deferred-tool and web-tool replay.
   - **Direction:** Optional later: set `messages: true` for DeepSeek **without** stealing OpenCode Go credentials. Code Mode stays Responses-only, so Messages is not required for the coding loop. Prefer Responses `tool_search` first.
   - **Files:** `ProviderProfile::DEEPSEEK` (lead), Messages mapping tests.

7. **Vision is not modeled; Pro can be sent images.**
   - **Current:** `model_accepts_images` only special-cases GLM-5; Pro slug would accept images. Catalog does not read `input_modalities`.
   - **Documented:** Flash processes `input_image`. Pro does not (Messages: replaced with `[Unsupported Image]`; pricing: Vision not supported).
   - **Direction:** Mark Pro text-only; Flash image-capable. Prefer live `input_modalities` when present.
   - **Files:** `model_image_input.rs` or catalog flags, `deepseek_models.rs`.

8. **Chat structured output sends `json_schema`; DeepSeek Chat only allows `json_object`.**
   - **Current:** Shared mapper emits `response_format.type = json_schema`.
   - **Documented:** Chat `type` enum is `text` \| `json_object`. Invalid params → 400/422.
   - **Direction:** DeepSeek Chat sanitizer: coerce structured output to `json_object` (and keep the schema in the prompt). Leave Responses `text.format` as json_schema until a live 400 proves otherwise.
   - **Files:** `DeepSeekProvider::sanitize_chat_request`, sampling-types default no-op for other providers.

9. **Users cannot turn thinking off (`none` missing from the picker).**
   - **Current:** Efforts low/high/max; default high. Adapter *can* send `none`.
   - **Documented:** `none` disables thinking. Thinking is the default. `required` tool_choice needs thinking off on Chat.
   - **Direction:** Add `ReasoningEffort::None` to `deepseek_reasoning_efforts()` (docs: `/models` omits `none` from `supported_levels` — still expose it in the UI as “Off”, matching vendor Chat/Responses).
   - **Files:** `deepseek_models.rs`, `default_models.json`.

10. **Live `/models` metadata is discarded.**
    - **Current:** Wire struct is `{ id }` only.
    - **Documented:** windows, modalities, effort levels, `api_capabilities`.
    - **Direction:** Enrich curated rows from live fields when > 0 / present; still fail-closed on unknown ids (after alias map in gap 2).
    - **Files:** `deepseek_models.rs`.

11. **Chat Completions cache telemetry is dropped.**
    - **Current:** `Usage` has no `prompt_cache_hit_tokens`.
    - **Documented:** that field is how Chat reports hits.
    - **Direction:** Alias or custom deserialize into `prompt_tokens_details.cached_tokens` **only in the DeepSeek Chat sanitizer/parser**, or a shared optional alias if other vendors emit the same key. Do not invent `prompt_cache_key`.
    - **Files:** `types.rs` `Usage` (lead; default ignore), chat completions stream tests.

12. **`user_id` / Responses `user` not sent for KV-cache isolation.**
    - **Current:** No DeepSeek session affinity. Chat field is OpenAI `user`, vendor Chat wants `user_id`.
    - **Documented:** `user_id` isolates KV cache per end-user under one API key. Do not put PII in it.
    - **Direction:** Optional: map Open Grok session id (or a hash) onto Chat `user_id` and Responses `user`. Never send Codex session headers.
    - **Files:** `DeepSeekProvider` (Chat extra field — lead if it needs a `ConversationRequest` hook), `patch_deepseek_responses_request`.

13. **Stale product copy and tests freeze the 0731 / Chat-only-Pro story.**
    - **Current:** Names “DeepSeek V4 Flash 0731”; tests require `model: deepseek-v4-flash` and OpenAI `web_search` on Flash.
    - **Documented:** V4.1-Flash-1017 as `deepseek-flash`; Pro has Responses.
    - **Direction:** Update catalog names/descriptions with the alias work in gap 2. Rewrite the actor test to the canonical id and the correct hosted tool type.

### P2 — cache / perf

14. **Local compaction rewrites the leading prefix** and will miss the disk cache until a new prefix unit is learned. Prefer tail-only compact; keep system + tool declarations stable; use deferred tools for large catalogs.
15. **Always-on thinking + large tool arrays** inflate cache-miss bytes. Offering `none` (gap 9) and deferred tools (gap 5) is the vendor’s stated cache strategy.
16. **Chat `reasoning_content` replay with tools** is required or the API 400s. The fold path exists; add a DeepSeek-specific regression that a tool-using Chat turn replays `reasoning_content` on the next request.
17. **Web-tool signatures / `server_tool_calls`** must be replayed unchanged for URL-read restore. Until those items are typed, URL reading cannot survive multi-turn (blocks gap 1’s `deepseek_read_url`).

### P3 — polish

18. FIM and Chat Prefix Completion (`/beta`) are out of scope for the agent loop (non-thinking, 4K FIM).
19. Standalone Search & Fetch, OCR, ASR, TTS, Files API, `safety_check`, conversation `title`, `latest_reminder` metadata marker.
20. Native custom `apply_patch` (Codex-shaped) could replace function-level patching on Responses; do **not** send custom `exec`.
21. Peak/off-peak billing is account-side; surface in `/cache` or usage copy later, not on the wire.

## 6. Cache strategy recommendation

DeepSeek has **automatic implicit prefix caching only**. There is no `cache_control`, no `prompt_cache_key`, no retention knob. Open Grok must **not** send Codex affinity headers or `prompt_cache_key`.

What to send:

1. **Stable leading prefix:** system instructions, then the **non-deferred** tool list, then history in order. Do not reshuffle tools or inject a new system block in the middle (Flash Messages `in-history` system updates are a different protocol).
2. **Replay full assistant messages** including `reasoning_content` whenever `tools` is present (Chat). Responses: replay plaintext reasoning items the dialect already keeps; never encrypted Codex/xAI blobs.
3. **Grow tools by appending** (Responses `tool_search_output` / Messages `tool_reference`), not by rewriting the leading `tools` array.
4. **Optional isolation:** Chat `user_id` / Responses `user` = opaque session hash (PII-free) so one API key’s cache is not shared across Open Grok sessions.
5. **Compaction:** local summary of the **tail** only. After compact, expect a miss, then a new prefix unit on the compacted transcript.

How to measure:

- Responses: `usage.input_tokens_details.cached_tokens` (already in `/cache` via `cached_prompt_tokens`).
- Chat: map `prompt_cache_hit_tokens` the same way (gap 11). Hit rate = cached / prompt tokens. Do not subtract cached from prompt (shared `TokenUsage` contract).
- A first turn after a tool-list change should miss; the next turn with identical prefix should hit (best-effort, seconds to persist, hours–days TTL).

## 7. Tool strategy recommendation

| Model / backend | Client functions | Hosted search | Deferred / tool-search |
| --- | --- | --- | --- |
| Flash Responses (coding default) | Yes | `{type: deepseek_web_search}` + `{type: deepseek_read_url}`. **Never** OpenAI `web_search`. | Yes — client `tool_search` for large catalogs / Code Mode described tools. |
| Flash Chat | Yes | Same DeepSeek web tools. | **No** (vendor). |
| Pro Responses (if enabled) | Yes | OpenAI `{type: web_search}` (server-side, unbilled as of 2026-11-18 UTC+8). | No (ignored). |
| Pro Chat (today) | Yes | DeepSeek web tools if staying on Chat; otherwise move to Responses. | No. |

Code Mode: keep **FunctionEnvelope** `exec`/`wait`. Never declare `type: custom` except a future opt-in `apply_patch`. Custom `exec` 400s.

`tool_choice`: stay on `auto` while thinking is on. Do not name `deepseek_web_search` / `deepseek_read_url`.

Client xAI/Perplexity search remains a **fallback** when Native is off or credentials for Native tools are irrelevant (they use the DeepSeek key). Once Native DeepSeek tools work, default `web_search_source.deepseek` to Native so DeepSeek-only users get search without an xAI login.

Replay: pass back `web_search_call` items (Pro OpenAI search) and DeepSeek `server_tool_calls` / signatures (Flash web tools) unchanged. Do not forward those blobs to a non-DeepSeek summarizer.

## 8. Catalog / capability recommendation

- **Policy:** keep **live ∩ curated** fail-closed, but curated slugs must include **aliases**.
- **Canonical wire ids:** `deepseek-flash` (Flash row), `deepseek-v4-pro` (Pro row). Accept live ids `deepseek-flash`, `deepseek-v4-flash`, `deepseek-v4-flash-vision-exp` → Flash.
- **Enrich** from `/models`: `name`, `context_window`, `max_output_tokens`, `input_modalities`, `effort.supported_levels` + `default_level`. Still overlay Open Grok `none` as Off.
- **Backends:** Flash stays Responses (Code Mode). Pro may stay Chat or move to Responses; both are documented.
- **Modalities:** Flash image in; Pro text-only.
- **Default coding model:** Flash (`deepseek-flash`), effort `high`, thinking on, Native DeepSeek web tools.
- **Do not** auto-add unknown live ids (FIM-only, TTS, etc.).

## 9. Compaction recommendation

- **Local summary only.** DeepSeek is stateless; there is no remote compact. Never call Codex compact or send `previous_response_id`.
- **Opaque items:** do not replay foreign carriers. **Do** replay DeepSeek-owned web-tool signatures / `server_tool_calls` when those tools are enabled, or URL-read context is lost.
- **Cross-provider:** plaintext only. Drop DeepSeek reasoning_content and server-tool blobs before an xAI/Codex/aux summarizer that is not on this provider’s credentials.
- **Auxiliary routes** (title, recap, memory): explicit DeepSeek API key + same isolation; do not inherit Codex OAuth or xAI session.

## 10. Non-goals / do-not-copy

- `x-grok-*` headers, doom-loop opt-in, xAI `x_search`, Imagine/video credentials.
- Codex `session-id` / `thread-id` / `x-client-request-id`, `prompt_cache_key`, `x-codex-turn-state`, Responses Lite, remote compaction V2, Codex OAuth, `codex_models_cache.json`.
- Anthropic `cache_control` breakpoints (ignored by this vendor).
- Inferring DeepSeek from slugs like `deepseek-*` on Fireworks, RunInfra, OpenRouter, or OpenCode Go — those are **other** `ModelProvider`s.
- Sending UI-stored `deepseek::api_key` to a non-`api.deepseek.com` host.
- Declaring Responses `type: custom` for Code Mode `exec`.
- Mixing Kimi/Fireworks/xAI keys into DeepSeek catalog refresh.
- Enabling Messages solely to “look like Claude”; identity stays `ModelProvider::DeepSeek`.
