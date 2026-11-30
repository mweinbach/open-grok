# OpenRouter — provider parity research

Research date: 2026-11-30. Public docs fetched via Exa from `openrouter.ai/docs` the same day.
Slice: `slice-13-openrouter`. No Rust edits.

## 1. Scope

| Axis | Value |
| --- | --- |
| Identity | `ModelProvider::OpenRouter` (`"openrouter"` / display `"OpenRouter"`) |
| Profile | `ProviderProfile::OPENROUTER` |
| Adapter | `OpenRouterProvider` in `xai-grok-sampler/src/provider.rs` |
| Backends | Chat Completions only (`ApiBackend::ChatCompletions`). `responses: None`, `messages: false`, `google_ai_studio: false` |
| Dialect | none (no Responses dialect, no hosted-tool dialect) |
| Auth | `BuiltInSessionAuthKind::ApiKeyOnly` + `AuthScheme::Bearer` |
| Credential store | `$OPENGROK_HOME/auth.json` scope `openrouter::api_key` |
| Env key | `OPENROUTER_API_KEY` |
| Trusted host | `https://openrouter.ai` only (`openrouter_models::is_trusted_api_base_url`) |
| Default base | `https://openrouter.ai/api/v1` (`OPENROUTER_API_BASE_URL`); override `OPENGROK_OPENROUTER_API_BASE_URL` |
| Catalog | Live `GET {base}/models`. Opt-in enable list `models.openrouter_enabled_models` (default **empty** = enable none) |
| Filter | text input **and** text output **and** `supported_parameters` contains `tools` (empty parameter list fail-opens) |
| Reasoning | nested `reasoning: { effort }` from live `reasoning.supported_efforts`; stream `delta.reasoning` / `reasoning_details` |
| Attribution | `HTTP-Referer: https://github.com/mweinbach/open-grok`, `X-Title: Open Grok` |
| Hosted tools | `hosted_tool_dialect: None` |
| Native web search | `native_web_search: false` |
| Code Mode | `CodeModeTransport::Unsupported` |
| xAI services | `XaiServicePolicy::Denied` (monotonic export boundary; serialized field still `ever_used_codex`) |
| Metadata | `RequestMetadataPolicy::StandardHeadersOnly` — never `x-grok-*` |

Provider identity comes from catalog `ModelInfo.provider = ModelProvider::OpenRouter`, never from a slug such as `anthropic/claude-sonnet-4` or from `openrouter.ai` in a URL.

## 2. Code map

| Layer | Path | Symbols |
| --- | --- | --- |
| Identity | `crates/codegen/xai-grok-sampling-types/src/types.rs` | `ModelProvider::OpenRouter`, `ProviderProfile::OPENROUTER`, `ChatReasoningConfig`, `ChatChunkDelta::{reasoning, reasoning_details}`, `OpenRouterReasoningDetail`, `ChatRequestMessage.reasoning` |
| Neutral model | `crates/codegen/xai-grok-sampling-types/src/conversation.rs` | `From<ConversationRequest> for ChatCompletionRequest` (effort stays on `reasoning_effort`; adapter rewrites), `From<Usage> for TokenUsage` (`cached_prompt_tokens` from `prompt_tokens_details.cached_tokens`; `cache_creation_prompt_tokens` always `0`), `conversation_to_chat_messages` (folds `Reasoning` siblings into `reasoning_content`) |
| Adapter | `crates/codegen/xai-grok-sampler/src/provider.rs` | `OpenRouterProvider`, `sanitize_chat_request`, `normalize_openrouter_reasoning_effort` (`Ultra` → `Max`), registry slot `OPENROUTER_PROVIDER` |
| HTTP | `crates/codegen/xai-grok-sampler/src/client.rs` | Chat Completions stream with `stream_options.include_usage: true`; extra headers from `ModelInfo.extra_headers`; 401 is not retried |
| Stream | `crates/codegen/xai-grok-sampler/src/stream/chat_completions.rs` | `delta.reasoning_text()` prefers `reasoning_content` then `reasoning` then text/summary `reasoning_details`; estimates `reasoning_tokens` when the usage chunk omits them |
| Catalog | `crates/codegen/xai-grok-shell/src/openrouter_models.rs` | `OpenRouterModelsClient::query`, `catalog_from_wire`, `skip_reason`, `reasoning_efforts_from_wire`, `attribution_headers`, `OPENROUTER_GATEWAY_EFFORTS` |
| Resolution | `crates/codegen/xai-grok-shell/src/agent/models/resolution.rs` | live catalog **replaces** the OpenRouter partition, then `[model.*]` overrides, then retain only `openrouter_enabled_models` |
| Auth | `crates/codegen/xai-grok-shell/src/auth/storage.rs` | `provider_api_key_scope` → `openrouter::api_key`; `read_provider_api_key` / `store_provider_api_key` |
| 401 | `crates/codegen/xai-grok-shell/src/session/acp_session_impl/sampler_turn.rs` | OpenRouter API key **cannot** be refreshed; surface 401 |
| Live switch | `crates/codegen/xai-grok-pager/src/app/effects/mod.rs` | `Effect::UpdateOpenRouterApiKey` / `UpdateOpenRouterEnabledModels` / `QueryOpenRouterModels` / `RebindOpenRouterModel`; FIFO `OPENROUTER_MUTATION_QUEUE` |
| Settings | pager `settings/`, slash `/login openrouter` → `Action::OpenOpenRouterApiKeyEditor` | |
| Web search | `crates/codegen/xai-grok-shell/src/tools/config.rs` | `WebSearchSourceTarget::OpenRouter`; **default source is `WebSearchSource::Xai`** (client xAI `web_search`, not OpenRouter native) |
| Tests | sampler `openrouter_uses_nested_reasoning_and_message_field`; stream `delta.reasoning` / `reasoning_details`; `openrouter_models.rs` catalog suite; `agent/models/tests.rs` `openrouter_catalog_requires_explicit_enabled_models`; pager settings sheet tests | |

### Adapter contract (what the wire actually gets)

`OpenRouterProvider::sanitize_chat_request`:

1. Clears Grok-internal `service_tier`.
2. Clears Z AI `thinking`.
3. Takes `reasoning_effort` (authoritative if both forms are set) or existing `reasoning.effort`.
4. Writes nested `reasoning: { "effort": <normalized> }` and **clears** top-level `reasoning_effort` (OpenRouter 400s if they differ).
5. Maps `Ultra` → `Max`.
6. Strips per-message `model_id`.
7. Copies `reasoning_content` onto `messages[].reasoning` (OpenRouter field) and drops the DeepSeek-style alias.

It does **not** send `plugins`, `provider`, `session_id`, `prompt_cache_key`, `cache_control`, `prompt_cache_breakpoint`, `prompt_cache_options`, `transforms`, `user`, or any `openrouter:*` server tool.

`prompt_cache_key` is inert on Chat Completions: `ApiBackend::forwards_prompt_cache_key()` is Responses-only.

### Catalog contract

Live `GET /models` is authoritative (`OpenRouterModelsCatalog::is_authoritative() == true`). Each kept row becomes `openrouter:{id}` with `tool_mode: Direct`, `env_key: OPENROUTER_API_KEY`, and attribution headers. Context window prefers `context_length` then `top_provider.context_length`, else `200_000`. Max completion tokens come from `top_provider.max_completion_tokens` when `> 0`.

Reasoning menu:

- no `reasoning` object → no selector
- `supported_efforts` omitted → no selector (thinking may still happen; `max_tokens` is the documented alternative)
- `supported_efforts: null` → full gateway set `max/xhigh/high/medium/low/minimal/none`
- array → parsed tokens, `Ultra` filtered out
- `mandatory: true` strips `none`
- default is applied only when `default_enabled` / `default_effort` is advertised **and** present in the menu; catalog order never invents a default

`supports_max_tokens` from the live object is **not deserialized**.

## 3. Public contract (2026)

Fetched 2026-11-30. Prefer these URLs over blogs.

### Identity, auth, headers

- Quickstart / primary API is now **Responses** `POST /api/v1/responses`, with Chat Completions still supported: [https://openrouter.ai/docs/quickstart](https://openrouter.ai/docs/quickstart)
- Chat Completions: [https://openrouter.ai/docs/api/api-reference/chat/create-a-chat-completion](https://openrouter.ai/docs/api/api-reference/chat/create-a-chat-completion)
- Responses (stateless; `store: true` / `previous_response_id` rejected with 400): [https://openrouter.ai/docs/api_reference/responses/overview](https://openrouter.ai/docs/api_reference/responses/overview)
- Auth: Bearer `OPENROUTER_API_KEY` (`sk-or-v1-` + 64 hex). Also documents short-lived access tokens / OIDC — Open Grok does not use those. 401 is not refreshable. [https://openrouter.ai/docs/api_reference/authentication](https://openrouter.ai/docs/api_reference/authentication)
- Attribution headers: `HTTP-Referer`, `X-OpenRouter-Title` (`X-Title` still accepted). [https://openrouter.ai/docs/api_reference/overview](https://openrouter.ai/docs/api_reference/overview)
- In-region: `https://eu.openrouter.ai` / `https://us.openrouter.ai` (Business/Enterprise). [https://openrouter.ai/docs/guides/routing/provider-selection](https://openrouter.ai/docs/guides/routing/provider-selection)

### Catalog

- `GET /api/v1/models` (docs example uses `?limit=500`): [https://openrouter.ai/docs/api/api-reference/models/get-models](https://openrouter.ai/docs/api/api-reference/models/get-models)
- Per-model `reasoning.supported_efforts` / `default_effort` / `default_enabled` / `mandatory` / `supports_max_tokens`: [https://openrouter.ai/docs/guides/best-practices/reasoning-tokens](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens)
- Tool-capable filter: `openrouter.ai/models?supported_parameters=tools`

### Prompt caching (A)

- Guide: [https://openrouter.ai/docs/guides/best-practices/prompt-caching](https://openrouter.ai/docs/guides/best-practices/prompt-caching)
- Most providers auto-cache (OpenAI ≥1024 tokens; DeepSeek; Gemini). Anthropic/Alibaba need `cache_control`.
- Anthropic automatic: top-level `cache_control` on the request; breakpoint advances as the conversation grows. Explicit: per-block `cache_control: { type: "ephemeral", ttl?: "1h" }` (max four breakpoints). TTL 5m default / 1h.
- OpenAI explicit (GPT-5.6+): `prompt_cache_breakpoint` on text blocks + request `prompt_cache_options: { mode: "explicit", ttl: "30m"|"12h" }`. Block-level `cache_control` is converted to `prompt_cache_breakpoint` when routed to OpenAI, and the reverse toward Anthropic/Google (TTLs are **not** translated).
- Sticky provider routing after a cache hit; 60 minutes inactivity. Key is hash of first system/developer + first non-system message **unless** `session_id` (body) or `x-session-id` (header) is set (max 256 chars). Fallback sticky key: `prompt_cache_key`. With `session_id`, sticky routing activates before a cache hit is observed.
- Usage: Chat Completions `usage.prompt_tokens_details.{cached_tokens, cache_write_tokens}`; Responses `usage.input_tokens_details`. Also `cache_discount` and `GET /api/v1/generation`.
- Cancelled streams usually lose the cache discount (usage arrives only at stream end).

### Tools (B)

- Client function tools (OpenAI shape; transformed per upstream): [https://openrouter.ai/docs/guides/features/tool-calling](https://openrouter.ai/docs/guides/features/tool-calling)
- `tool_choice`: `none` / `auto` / `required` / named function. Tools must be resent every turn.
- Server tools (beta, `tools[].type` prefix `openrouter:*`): [https://openrouter.ai/docs/guides/features/server-tools](https://openrouter.ai/docs/guides/features/server-tools) — `web_search`, `datetime`, `image_generation`, `web_fetch`, `apply_patch` (Responses only), `shell` (Responses + Messages), `bash` (Messages), `fusion`, `advisor`, `subagent`, `experimental__search_models`, `tool_search` (Responses + Messages), `files`. Catalog: `GET /api/v1/tools`.
- Web search **plugin** `plugins: [{ id: "web" }]` and `:online` suffix are **deprecated**. Replacement: `{ "type": "openrouter:web_search" }` with engines `auto|native|exa|firecrawl|parallel|perplexity`. Works on Chat Completions **and** Responses. [https://openrouter.ai/docs/guides/features/server-tools/web-search](https://openrouter.ai/docs/guides/features/server-tools/web-search)
- Tool search / `defer_loading`: [https://openrouter.ai/docs/guides/features/server-tools/tool-search](https://openrouter.ai/docs/guides/features/server-tools/tool-search). Chat Completions uses `tools[].function.defer_loading`. Native deferral is Anthropic-family; elsewhere OpenRouter withholds until reveal so the cached prefix does not move.
- Structured outputs: Chat `response_format.json_schema`; Responses `text.format`. Pin routing with `provider.require_parameters: true`. [https://openrouter.ai/docs/guides/features/structured-outputs](https://openrouter.ai/docs/guides/features/structured-outputs)

### Plugins / transforms / PDF

- Plugins always run once; server tools are model-invoked 0–N times. [https://openrouter.ai/docs/guides/features/plugins](https://openrouter.ai/docs/guides/features/plugins)
- IDs: `web` (deprecated), `file-parser` (PDF), `response-healing`, `alignment`, `armor`, Pareto Router, `context-compression`.
- PDF: Chat Completions `file` content part; Responses `input_file`. Engines `mistral-ocr` / `cloudflare-ai` / `native`. [https://openrouter.ai/docs/guides/overview/multimodal/pdfs](https://openrouter.ai/docs/guides/overview/multimodal/pdfs)
- Context compression (middle-out): `plugins: [{ id: "context-compression" }]`. Default-on for endpoints with ≤8k context. [https://openrouter.ai/docs/guides/features/message-transforms](https://openrouter.ai/docs/guides/features/message-transforms)

### Reasoning (C)

- [https://openrouter.ai/docs/guides/best-practices/reasoning-tokens](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens)
- Nested object: `effort` **xor** `max_tokens`; optional `enabled`; Chat-only `exclude`; GPT-5.6+ `context` (`auto` / `all_turns` / `current_turn`). Combining `effort` and `max_tokens` 400s.
- Efforts: `max` / `xhigh` / `high` / `medium` / `low` / `minimal` / `none`. Approx. 95/95/80/50/20/10/0 % of `max_tokens`.
- Chat Completions stream: `delta.reasoning` (string) and `delta.reasoning_details[]` (`reasoning.text`, `reasoning.summary`, `reasoning.encrypted`).
- Replay: assistant `message.reasoning` plus structured `reasoning_details` (encrypted/signature variants matter for Anthropic interleaved thinking).
- `max_tokens` / `max_output_tokens` includes reasoning; a small cap yields `finish_reason: length` and empty content.

### Routing

- Provider object: `order`, `allow_fallbacks`, `require_parameters`, `data_collection`, `zdr`, `only`, `ignore`, `quantizations`, `sort`, throughput/latency prefs, `max_price`. [https://openrouter.ai/docs/guides/routing/provider-selection](https://openrouter.ai/docs/guides/routing/provider-selection)
- Model routing: request `models[]` + `route: "fallback"` (overview schema).
- Follow-up turns stay on the sticky cache provider while the cache is warm.

### What OpenRouter is **not**

- Not an xAI / Codex / OpenAI OAuth product. No `x-grok-*`, no Codex `x-codex-turn-state`, no `previous_response_id` continuity on their Responses API.
- `openrouter:shell` is a **hosted sandbox server tool**, not Open Grok Code Mode (`exec`/`wait` + persistent V8). Do not conflate them.

## 4. Capability matrix

Legend: **Supported** / **Partial** / **Missing** / **N/A**. Code and doc columns cite evidence.

### A. Prompt caching

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Implicit prefix caching | **Partial** | Stable system/tools/history is sent as ordinary Chat Completions messages. No session pin, so OpenRouter sticky routing only starts after a cache hit (hash of first messages). Compaction rewrites the prefix. | Auto-cache on OpenAI/DeepSeek/Gemini; sticky after cache use |
| Explicit `cache_control` | **Missing** | `ChatContentBlock` is `text` / `image_url` only. Messages mapping never emits `cache_control`. Anthropic `cache_control` exists only on the Messages backend. | Anthropic/Alibaba require per-message or top-level `cache_control` |
| OpenAI `prompt_cache_breakpoint` / `prompt_cache_options` | **Missing** | No fields on `ChatCompletionRequest` | GPT-5.6+ explicit caching |
| `session_id` / `x-session-id` / `prompt_cache_key` | **Missing** | `prompt_cache_key` not forwarded on Chat Completions. `apply_session_affinity_headers` is a no-op. `user` is always `None` in the Chat mapping. | Body `session_id` or header `x-session-id`; else `prompt_cache_key` |
| Sticky routing / provider object | **Missing** | Adapter does not send `provider` | Sticky 60m; `provider.order` disables sticky |
| TTL knobs | **Missing** | No `ttl` on Chat blocks | Anthropic `1h`; OpenAI `30m`/`12h` |
| Reporting `cached_tokens` | **Partial** | `TokenUsage.cached_prompt_tokens` from `prompt_tokens_details.cached_tokens` when the usage chunk arrives (`include_usage: true`). `cache_write_tokens` is **dropped** (`cache_creation_prompt_tokens` stays 0). | `cached_tokens` + `cache_write_tokens` |
| Compaction vs warm prefix | **Partial** | Local summary compaction (Grok Build). No OpenRouter-aware prefix preservation. | Sticky key hashes opening messages — a compacted system prompt is a new conversation |

### B. Tools

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Client function tools | **Supported** | Standard `tools` / `tool_choice` (`auto`/`none`/`required`/named). Parallel deltas keyed by index. Invalid MCP names already filtered (Anthropic/OpenRouter 400). | OpenAI-shaped tools, transformed per upstream |
| Native / hosted / server tools | **Missing** | `hosted_tool_dialect: None`. Default client search is **xAI** `web_search` when xAI creds exist (`WebSearchSource::Xai`). | `openrouter:web_search` and a dozen other `openrouter:*` tools; web plugin deprecated |
| Tool search / deferred loading | **Missing** | No `defer_loading`, no `openrouter:tool_search` | Chat Completions + Responses + Messages |
| Strict schemas / `additionalProperties` | **Partial** | `response_format.json_schema` with `strict: true` when `ConversationRequest.json_schema` is set. No `provider.require_parameters` to pin supporting endpoints. | Strictness varies by upstream; pin with `require_parameters` |
| Streaming tool-call deltas | **Supported** | Chat Completions stream parser; arguments complete only after `finish_reason` | SSE chunks |
| Result caps preserving cache prefix | **Partial** | Shared tool-output caps. No OpenRouter-specific cache-breakpoint placement on large tool results. | Anthropic recommends breakpoints on large bodies |

### C. Models and capabilities

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Live `/models` vs curated | **Supported** (opt-in) | Live list is authoritative; empty enable list shows none. No curated fallback. | `GET /api/v1/models` |
| Context / max output | **Supported** | `context_length` / `top_provider.max_completion_tokens` | model objects |
| Text | **Supported** | Skip unless text in **and** text out | architecture modalities |
| Image input | **Partial** | Vision+tools models are kept; `input_modalities` is not stored on `ModelInfo`. `model_accepts_images` defaults true except GLM-5 text family. | image_url content parts |
| PDF | **Missing** | No `file` content part; no `file-parser` plugin | PDF plugin + native file input |
| Audio / video / image generation | **Missing** / **N/A** as agent models | Image-only / embedding models omitted from catalog. `openrouter:image_generation` unused. | image gen server tool; other modalities exist on the gateway |
| Reasoning efforts | **Partial** | Nested `reasoning.effort` + live menu. No `max_tokens` / `exclude` / `enabled` / `context`. Models with omitted `supported_efforts` (token-budget only) get **no** control. | effort xor max_tokens; `supports_max_tokens` |
| Structured output | **Partial** | Chat `json_schema` strict. No response-healing plugin. | json_object / json_schema; healing plugin non-streaming |
| Streaming + reasoning deltas | **Supported** | `delta.reasoning`, `reasoning_details` text/summary | documented Chat shape |
| Service tiers / `/fast` | **N/A** | `service_tier` stripped (Grok-internal). OpenRouter uses `provider.sort` / `:nitro` / `:floor`, not xAI tiers. | provider routing |
| Default / coding model | **N/A** | No default OpenRouter model; user must enable one | user default on the OpenRouter account is unused |

### D. Compaction and history

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Local summary compaction | **Supported** | Grok Build local/summary path (Chat Completions providers) | n/a (client concern) |
| Remote compact | **N/A** | OpenRouter Responses is stateless and rejects `previous_response_id` | Responses overview |
| Opaque history | **Partial** | Plain `messages[].reasoning` is replayed. Encrypted `reasoning.encrypted` details are deserialized then **ignored** (not stored, not replayed). | Encrypted details / signatures required for some Anthropic thinking continuity |
| Cross-provider switch | **Supported** | Denied profile closes export boundary; no OpenRouter opaque items exist to leak. Never replay Codex/xAI carriers. | n/a |
| Auxiliary summarizer | **Supported** (pattern) | Auxiliary routes are explicit; OpenRouter 401 is not recovered; denying auxiliary still closes the boundary | n/a |

### E. Auth, isolation, live switch

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Credential store / env / trusted host | **Supported** | `openrouter::api_key` + `OPENROUTER_API_KEY`; stored key only if host is `https://openrouter.ai`. Env key may follow `OPENGROK_OPENROUTER_API_BASE_URL`. | Bearer `sk-or-v1-…` |
| 401 refresh | **N/A** (API key) | Explicitly not refreshed; surface error | 401 troubleshooting; no refresh token for API keys |
| Logout | **Supported** | `clear_provider_api_key` / Settings clear; does not touch xAI/Codex | n/a |
| FIFO live mutation | **Supported** | `OPENROUTER_MUTATION_QUEUE` + generation/stale tokens; rebind pauses queued prompts fail-closed | n/a |
| Export boundary | **Supported** | `xai_services: Denied`; `boundary.observe(OpenRouter)` | n/a |
| Hosted-search source | **Partial** | Settings key `toolset.web_search_source.openrouter` exists; default **xAI client search**, not OpenRouter server tool | `openrouter:web_search` |
| Image/video gen routing | **N/A** / isolated | Grok Imagine hidden (`allows_xai_services` false). No OpenRouter image-gen server tool wired. | `openrouter:image_generation` |

### F. Wire protocol

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Chat Completions | **Supported** | Only backend | still fully documented |
| Responses | **Missing** | Profile `responses: None` | current quickstart; stateless OpenAI-compatible |
| Messages | **Missing** | `messages: false` | provider routing mentions Messages |
| SSE unknown-event policy | **Supported** (Chat) | Chat Completions parser is schema-driven; extra fields flatten on `OpenRouterReasoningDetail.extra` | SSE comments must be ignored (overview) |
| Request sanitization | **Supported** | Strips `service_tier`, `thinking`, `model_id`, top-level `reasoning_effort` | dual effort fields 400 if they differ |
| Code Mode transport | **N/A** today | `Unsupported` — Open Grok Code Mode requires a Responses-backed model. Do **not** map `openrouter:shell` to Code Mode. | Code Mode is an Open Grok/Codex contract; OpenRouter `shell` is a hosted sandbox |

## 5. Gaps and issues

No **P0** break of the advertised Open Grok contract (Chat Completions, opt-in catalog, nested effort, `delta.reasoning`, API-key isolation, no xAI metadata). The list below is missing capability / cache / polish versus the 2026 OpenRouter docs.

1. **P1 — Hosted `openrouter:web_search` (and other server tools) are unused.**
   - Current: `native_web_search: false`, `hosted_tool_dialect: None`. Client search defaults to **xAI** `web_search` when xAI credentials resolve (`WebSearchSourceTarget::OpenRouter` → `WebSearchSource::Xai`).
   - Documented: `{ "type": "openrouter:web_search" }` in `tools` on Chat Completions; web **plugin** deprecated. Native engines exist for OpenAI/Anthropic/Gemini/xAI/Perplexity upstreams.
   - Direction: new hosted-tool dialect (do **not** reuse `HostedToolDialect::OpenAi` — that emits OpenAI `web_search`, not `openrouter:web_search`). Default OpenRouter search source to Native once declared. Keep xAI search as an explicit opt-in only.
   - Files: `types.rs` (`HostedToolDialect`, `native_web_search`), `conversation.rs` tool mapping, `OpenRouterProvider`, `tools/config.rs` default, `tool_surface.rs`. **Glue for the lead.**

2. **P1 — `reasoning.max_tokens` / `exclude` / `enabled` / `context` are not representable.**
   - Current: `ChatReasoningConfig { effort }`. Catalog hides the selector when `supported_efforts` is omitted — those models are documented as token-budget (`supports_max_tokens`) only, so Open Grok cannot control their thinking at all.
   - Documented: effort **xor** max_tokens; Chat `exclude`; GPT-5.6 `reasoning.context`.
   - Direction: extend `ChatReasoningConfig` (default no-op for other Chat providers). Parse `supports_max_tokens` in `openrouter_models.rs`. UI: token-budget control when effort menu is empty but max_tokens is supported.
   - Files: `types.rs`, `openrouter_models.rs`, `OpenRouterProvider`, pager effort UI. Config struct is **lead glue**.

3. **P1 — Responses API is undocumented in the profile while OpenRouter now leads with it.**
   - Current: Chat-only. Code Mode stays `Unsupported` for that reason.
   - Documented: stateless `POST /api/v1/responses`; rejects `store` / `previous_response_id`; carries `openrouter:*` server tools, `apply_patch`, `tool_search`, `plugins`.
   - Direction: if added, use a **vanilla OpenAI** dialect (`ResponsesDialect::OpenAi`) plus OpenRouter sanitizers (`store: false`, no `previous_response_id`, no Codex cache/turn-state, no `x-grok-*`). Do **not** copy Codex or xAI Responses behavior. Code Mode, if ever enabled, would be `FunctionEnvelope` like DeepSeek — never `NativeCustomGrammar`, never `openrouter:shell`.
   - Files: `ProviderProfile::OPENROUTER.backends`, new adapter hooks, catalog `api_backend` policy. **Lead glue.** Not required to keep Chat Completions as the agent default.

4. **P1 — Tool search / deferred tools.**
   - Current: every client tool is sent every turn.
   - Documented: `openrouter:tool_search` + `defer_loading` preserves the cached tools prefix.
   - Direction: shared `ConversationRequest` flag / tool metadata (`defer_loading`) with OpenRouter adapter projection. Default no-op elsewhere.
   - Files: sampling-types tools, `OpenRouterProvider`, tool surface. **Lead glue.**

5. **P1 — PDF / file-parser plugin.**
   - Current: no `file` part; images only via `image_url`.
   - Documented: PDF on Chat Completions + Responses; `plugins: [{ id: "file-parser", pdf: { engine } }]`.
   - Direction: only if agent file-read of PDFs should go native instead of client-side extraction. Prefer client extraction unless we also send the plugin. Do not enable account-default plugins implicitly.

6. **P1 (isolation) — OpenRouter sessions inherit xAI client web search by default.**
   - Current: same default as Fireworks/Wafer/Gemini. Uses xAI credentials on a **separate** client tool, not on the OpenRouter inference request. Still a cross-provider search fallback on a `Denied` profile.
   - Documented isolation: never silently fall back across providers for search.
   - Direction: default OpenRouter source to `Native` (disabled until gap 1) or `Disabled`, not `Xai`. Perplexity remains an explicit Settings choice.

7. **P2 — No sticky session / cache-control / OpenAI breakpoints.**
   - Current: no `session_id`, `x-session-id`, `prompt_cache_key`, `cache_control`, `prompt_cache_breakpoint`, `prompt_cache_options`.
   - Documented: required for Anthropic/Alibaba cache; strongly recommended for agentic sticky routing (sticky does not start until a cache hit without `session_id`).
   - Direction: map Open Grok session id → OpenRouter `session_id` (body) **or** `x-session-id` header from `ProviderAdapter::apply_session_affinity_headers`. Optionally forward `prompt_cache_key` on Chat Completions (`ApiBackend::forwards_prompt_cache_key` today is Responses-only — lead glue). Anthropic-style `cache_control` on last cacheable system/tools block for Claude-via-OpenRouter. OpenAI explicit breakpoints only when the live model is GPT-5.6+ **from metadata**, never from slug heuristics alone.

8. **P2 — `cache_write_tokens` not mapped; `/cache` under-reports writes.**
   - Current: `From<Usage> for TokenUsage` copies `cached_tokens` only.
   - Direction: add `cache_write_tokens` on `PromptTokensDetails` → `TokenUsage.cache_creation_prompt_tokens`. Default 0 for providers that omit it.

9. **P2 — Encrypted `reasoning_details` dropped on replay.**
   - Current: stream concatenates text/summary for display; conversation stores a synthesized plaintext `Reasoning` item; replay uses `messages[].reasoning` string only.
   - Documented: `reasoning.encrypted` + signatures for Anthropic interleaved thinking.
   - Direction: optionally persist OpenRouter-scoped `reasoning_details` on the assistant item and replay only on `ModelProvider::OpenRouter`. Never attach them to xAI/Codex/Kimi requests.

10. **P2 — No `provider` routing object (`require_parameters`, ZDR, `sort`).**
    - Structured-output and tools requests can land on an upstream that lacks the parameter. Direction: optional profile-level `require_parameters: true` when tools or json_schema are present. Do not send `provider.order` (it disables sticky cache routing).

11. **P2 — Catalog does not persist modalities or `supports_max_tokens`; `GET /models` is a single unpaginated call.**
    - Docs example uses `limit=500`. Confirm whether the default page truncates. Store `input_modalities` so text-only tool models do not advertise vision.

12. **P2 — Context compression plugin unused.**
    - Open Grok already locally compact. Do **not** enable `context-compression` by default (it mutates the middle of the prompt and fights prefix cache). Optional escape hatch only when the live context would 400.

13. **P3 — Attribution header name.**
    - We send `X-Title` (still accepted). Docs now prefer `X-OpenRouter-Title`. Dual-send is safe polish.

14. **P3 — In-region hosts are not trusted for stored keys.**
    - `eu.openrouter.ai` / `us.openrouter.ai` fail `is_trusted_api_base_url`. Env key + `OPENGROK_OPENROUTER_API_BASE_URL` still works. Extend the allowlist only for those two HTTPS hosts if product wants stored-key IRR.

15. **P3 — OpenRouter OAuth/OIDC access tokens.**
    - Documented; out of scope. Stay API-key-only.

## 6. Cache strategy recommendation

**Goal:** maximize hits on whatever upstream OpenRouter picks, without inventing a second cache protocol.

1. **Always send a stable sticky key** for OpenRouter Chat Completions: `session_id` = Open Grok session id (≤256 chars). This activates sticky routing before the first cache hit and groups retries in OpenRouter logs. Prefer body `session_id`; header `x-session-id` is the fallback. Do **not** send `x-grok-session-id`.
2. **Implicit prefix:** keep system instructions, tool JSON, and early history byte-stable. Compaction must replace a suffix, not reshuffle the system/tool prefix. This is the only lever for OpenAI/DeepSeek/Gemini automatic caches.
3. **Anthropic-via-OpenRouter:** emit top-level **or** last-block `cache_control: { "type": "ephemeral" }` on the system+tools prefix (automatic advancing breakpoint is enough for multi-turn agents). Use `"ttl": "1h"` only for long sessions. Cap at four explicit breakpoints.
4. **OpenAI GPT-5.6+ via OpenRouter (from live model metadata, not the `openai/` slug):** optional `prompt_cache_key` (same session id) plus a system-block `prompt_cache_breakpoint`. Do not set `prompt_cache_options.mode=explicit` until we place breakpoints; automatic OpenAI caching already runs.
5. **Never** set `provider.order` if we care about sticky cache.
6. **Measure:** `/cache` already reads `cached_prompt_tokens`. Map `cache_write_tokens` → `cache_creation_prompt_tokens`. A cancelled stream will look like 0% — that is an OpenRouter billing fact, not a client bug.
7. **Do not** enable `context-compression` for cache-sensitive agent turns.

## 7. Tool strategy recommendation

| Surface | Recommendation |
| --- | --- |
| Client function tools | Keep as the default. They already work. Continue filtering illegal MCP names. |
| `openrouter:web_search` | **Add** as the native hosted search for this profile. Default engine `auto`. This is OpenRouter's replacement for the deprecated web plugin. |
| Other `openrouter:*` server tools | Do **not** bulk-enable. `shell` / `apply_patch` / `subagent` / `fusion` collide with Open Grok's own tools and Code Mode. `web_fetch` / `datetime` are optional later. |
| Tool search | **Add** once client tool lists are large (MCP). Mark rarely used MCP tools `defer_loading: true` and include `openrouter:tool_search`. Keep bash/read/edit loaded. |
| Plugins | PDF `file-parser` only if native PDF beats client extraction. Response-healing only for non-streaming structured-output. Never account-default plugins. |
| Code Mode | Remain `Unsupported` on Chat Completions. If Responses is added, `FunctionEnvelope` only. Never treat `openrouter:shell` as `exec`/`wait`. |
| Client xAI / Perplexity search | Explicit Settings opt-in only; not the OpenRouter default. |

## 8. Catalog / capability recommendation

Keep **live `/models` + empty-by-default enable list**. That isolation is correct.

Add to `OpenRouterWireModel` / `ModelInfo`:

- `architecture.input_modalities` / `output_modalities` (already parsed for skip; **persist** on the entry for ACP `acceptsImages`)
- `reasoning.supports_max_tokens`
- optionally `supported_parameters` flags for `response_format` / `structured_outputs`

If `GET /models` paginates, follow `limit` / cursor until complete; the current client is one 30s GET with no query string (OpenRouter defaults the list to text output — keep an explicit `output_modalities=text` if the default ever changes).

Do **not** infer vision, reasoning, or provider from the `openai/` / `anthropic/` / `google/` slug. The live object is the source of truth.

No bundled default model. Recommended coding model stays a user enablement (Claude / GPT / Gemini rows from the live list).

## 9. Compaction recommendation

- Stay on **local Grok Build summary compaction**. OpenRouter has no remote compact; Responses is stateless.
- After compaction, the sticky `session_id` still pins the provider; the **token** cache prefix is cold until rebuilt. Place `cache_control` / breakpoints on the new summary+tools prefix immediately.
- Never replay Codex/xAI opaque items into OpenRouter. Never replay OpenRouter `reasoning.encrypted` into another provider.
- Auxiliary compact/recap/title: explicit OpenRouter route + `openrouter::api_key` only, or a user-picked model. Do not inherit xAI.

## 10. Non-goals / do-not-copy

- Do **not** send `x-grok-*`, Codex `x-codex-turn-state`, Codex `prompt_cache_key` headers, or xAI doom-loop fields.
- Do **not** use xAI `AuthManager`, Codex OAuth, or another provider's `auth.json` scope.
- Do **not** infer `ModelProvider` from `gpt-*`, `claude-*`, `gemini-*`, or `openrouter.ai`.
- Do **not** copy `HostedToolDialect::OpenAi` (OpenAI `web_search` / `web_search_preview`) onto OpenRouter.
- Do **not** enable Code Mode by wrapping `openrouter:shell` or `openrouter:apply_patch`.
- Do **not** set `store: true` / `previous_response_id` if Responses is added.
- Do **not** write credentials, generation dumps, or live `/models` payloads into git.
- Do **not** use `~/.grok`. State is `$OPENGROK_HOME` / `~/.opengrok`.
- Do **not** treat OpenRouter account-level plugin defaults as consent; send an explicit `plugins` array or omit it.
- Do **not** share OpenRouter opaque reasoning details with xAI services after the export boundary closes.

## P0 / P1 summary (handoff)

| Sev | Gap |
| --- | --- |
| **P0** | None vs the advertised Chat Completions + opt-in catalog contract. |
| **P1** | Native `openrouter:web_search` (and hosted dialect) unused; default search is xAI client. |
| **P1** | `reasoning.max_tokens` / exclude / enabled / context; token-budget models have no UI or wire control. |
| **P1** | Responses API (and therefore Code Mode / several server tools) not in the profile. |
| **P1** | Tool search / `defer_loading` unused. |
| **P1** | PDF / `file-parser` unused. |
| **P1** | OpenRouter default web-search source is xAI (cross-provider fallback on a Denied profile). |
