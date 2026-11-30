# Meta API — provider parity research

**Slice:** `slice-07-meta`  
**Date:** 2026-11-30  
**Vendor docs fetched:** `https://dev.meta.ai/docs/*` (canonical 2026 host). Older Llama-branded portals (`llama.developer.meta.com`, `docs.llama.meta.com`) redirect away; first-party inference is **Meta Model API** at `https://api.meta.ai/v1`.  
**Code pin:** this checkout’s `ModelProvider::Meta` / `MetaProvider` / `meta_models.rs`.

---

## 1. Scope

| Axis | Open Grok value |
| --- | --- |
| Identity | `ModelProvider::Meta` (`as_str()` = `meta`; serde aliases `meta_ai`, `meta_api`) |
| Display | “Meta API” |
| Adapter | `MetaProvider` in `crates/codegen/xai-grok-sampler/src/provider.rs` (credential-free; only `fn provider()` is overridden) |
| Profile | `ProviderProfile::META` |
| Backend | Responses **only** (`chat_completions: false`, `messages: false`) |
| Responses dialect | `ResponsesDialect::Meta` |
| Hosted tools | `HostedToolDialect::OpenAi` + `native_web_search: true` (OpenAI-shaped `web_search`) |
| Code Mode | `CodeModeTransport::FunctionEnvelope` |
| Request metadata | `RequestMetadataPolicy::StandardHeadersOnly` (strip `x-grok-*`) |
| Session auth | `BuiltInSessionAuthKind::ApiKeyOnly` |
| xAI services | `XaiServicePolicy::Denied` (closes monotonic export boundary; field name still `ever_used_codex`) |
| Auth store | `$OPENGROK_HOME/auth.json` scope `meta::api_key` via `provider_api_key_scope(Meta)` |
| Env key | `META_API_KEY` (vendor docs use `MODEL_API_KEY`; never send vendor’s env name as a second credential) |
| Trusted host | `https://api.meta.ai` (`is_trusted_api_base_url`) |
| Default base | `https://api.meta.ai/v1` (`META_API_BASE_URL`) |
| Base override | process-level `OPENGROK_META_API_BASE_URL` (environment key may follow; **stored** keys stay on `api.meta.ai`) |
| Catalog | curated Muse Spark ∩ live `GET /v1/models` |
| Reasoning menu (code) | `low` / `medium` / `high` / `xhigh`; default `medium` |
| Isolation | no xAI headers, no Codex OAuth, no `prompt_cache_key` on the wire today, no sticky turn state |

Vendor identity today is **Muse** (Wonder / Spark / Ember / Image / Voice / SAM), not Llama chat. Open Grok’s catalog is Spark-only and one generation behind.

---

## 2. Code map

### Identity and profile

- `crates/codegen/xai-grok-sampling-types/src/types.rs`
  - `ModelProvider::Meta`
  - `ProviderProfile::META` (`code_mode_transport: FunctionEnvelope`, `hosted_tool_dialect: Some(OpenAi)`, `native_web_search: true`, `xai_services: Denied`, Responses-only)
  - table-driven profile test `Case { id: "meta", name: "Meta API", ... }`
- `crates/codegen/xai-grok-sampling-types/src/conversation.rs`
  - `From<&ConversationRequest> for CreateResponse` always sets `store: None`, `prompt_cache_retention: None`, `reasoning.summary = Concise`, `include` only when hosted `WebSearch` (`WebSearchCallActionSources`), `prompt_cache_key` from the request
  - `raw_responses_input_replacements`: Meta has **no** opaque native history carriers (`ResponsesDialect::Meta` → `None`)
- `ReasoningEffort::to_responses_api`: `Max` / `Ultra` collapse to **`Xhigh`** (so even a catalog `max` would wire as `xhigh` unless `patch_meta_responses_request` remaps)

### Adapter (credential-free)

- `crates/codegen/xai-grok-sampler/src/provider.rs`
  - `pub struct MetaProvider` — empty impl besides `provider()`
  - Default trait methods: `patch_responses_request` → `patch_meta_responses_request`
  - `prompt_cache_key` → `None` for `ResponsesDialect::Meta`
  - `supports_turn_state` → false
  - `normalizes_response_events` → true (strict unknown `response.*`)
  - `ignores_unknown_response_event` → false (Codex-only)
  - `sends_doom_loop_opt_in` → false
- `patch_meta_responses_request` (same file) currently:
  1. `body.remove("include")`
  2. `body.remove("prompt_cache_key")`
  3. `body.remove("prompt_cache_retention")`
  4. `body.remove("store")`
  5. drop every `input[]` item with `"type": "reasoning"`
  6. `reasoning.remove("summary")`
  7. **does not** normalize effort; preserves whatever `low|medium|high|xhigh` is already in the body
- Registry: `PROVIDER_REGISTRY[5]`, `provider_adapter(ModelProvider::Meta)`
- Tests in the same file:
  - `meta_responses_preserves_supported_effort_and_drops_unsupported_state`
  - `request_patching_is_selected_only_by_provider_adapter` (Meta keeps `xhigh`, drops `summary`)
  - `prompt_cache_and_event_policy_follow_provider_profile` (Responses ok, Chat/Messages err, cache key None)
  - `responses_lite_body_and_headers_require_codex_model_opt_in` (Meta never gets Codex lite)

### Catalog

- `crates/codegen/xai-grok-shell/src/meta_models.rs`
  - `CURATED_META_MODELS`: `muse-spark-1.2`, `muse-spark-1.1`, `muse-spark-1.2-contributor`
  - keys `meta:muse-spark-*`, `ApiBackend::Responses`, `ToolMode::Direct`, `context_window = 1_000_000`, `supports_backend_search = true`
  - `MetaModelsClient::query` → `GET {base}/models` with Bearer, 10s timeout
  - `catalog_from_wire`: **intersect** live ids with curated slugs only (unknown live ids discarded)
  - `is_authoritative()` = `!entries.is_empty()` — empty intersection is treated as non-authoritative, so stale embedded defaults remain
  - stored key used only when `is_trusted_api_base_url`; env key may follow `OPENGROK_META_API_BASE_URL`
- `crates/codegen/xai-grok-models/default_models.json` — duplicated Spark 1.2 / 1.1 / 1.2-contributor rows
- Merge: `resolve_model_list_with_provider_catalogs` → `merge_remote_provider_partition(..., ModelProvider::Meta, meta_authoritative)`
- Refresh: `ModelManager::refresh_meta_models` / `apply_meta_credential_change` / pager `apply_meta_models`

### Auth, login, live switch

- `crates/codegen/xai-grok-shell/src/auth/storage.rs` — `format!("{}::api_key", provider.as_str())` → `meta::api_key`
- Pager: Settings row `"Meta API key"`, `/login meta`, toasts in `dispatch/task_result.rs`
- 401: `sampler_turn.rs` Meta arm logs and **does not refresh** (API-key-only)
- Subagent spawn: `task_model_credential_error` rejects Meta children without a usable key
- Host scoping test: `stored_meta_and_wafer_keys_resolve_only_on_trusted_hosts`

### Tools / Code Mode / search

- `shell/src/session/tool_surface.rs` — Code Mode `FunctionEnvelope` (`exec` + `wait` as functions with required `source`)
- `shell/src/tools/config.rs` — `WebSearchSourceTarget::Meta` defaults to `WebSearchSource::Native`; native hosted search suppressed only if an alternate client source actually resolves
- Hosted `web_search` is OpenAI-shaped (`HostedTool::web_search(None)`)
- Conversation builder does **not** replay Meta `web_search_call` as opaque dialect items

### Streams / usage

- Shared Responses SSE: `xai-grok-sampler/src/stream/responses.rs`
- `client.rs` test `deserialize_response_created_normalizes_integral_float_timestamp` (Meta `created_at` as float)
- `usage.input_tokens_details.cached_tokens` already maps into Open Grok telemetry when the Responses usage object is present

### Docs already in-tree (product claims)

- `docs/provider-architecture.md`: “stateless OpenAI-compatible Responses”; strips storage and prompt-cache fields; three curated Spark entries
- `docs/agents/providers.md` isolation rule 7: host-scoped `META_API_KEY`, native hosted search, curated catalog
- User guide `05-configuration.md`: picker lists 1.2 / 1.1 / 1.2-contributor, efforts `low/medium/high/xhigh`, default `medium`

---

## 3. Public contract (2026)

Canonical portal: [https://dev.meta.ai/docs](https://dev.meta.ai/docs). Index: [https://dev.meta.ai/llms.txt](https://dev.meta.ai/llms.txt). Auth header `Authorization: Bearer $MODEL_API_KEY`. Keys look like `LLM_<id>_<secret>`.

### Wire / protocols

- [Choosing an API](https://dev.meta.ai/docs/protocols) — three formats, same models/auth/price:
  - **Responses** `POST /v1/responses` — recommended for agents; CoT across turns; search; tool search; files; background
  - **Chat Completions** `POST /v1/chat/completions` — no cross-turn reasoning for external keys; no `web_search` / `tool_search`
  - **Messages** `POST /v1/messages` (Anthropic SDK at `https://api.meta.ai`) — thinking replay; `web_search` + `tool_search`
- [Responses API](https://dev.meta.ai/docs/protocols/responses) — `input` is string or typed items (`developer`/`system`/`user`/`assistant`, `input_text`/`input_image`/`input_file`/`input_video`, `reasoning`, `function_call` / `function_call_output`). Two context modes:
  1. **Stateless encrypted replay (recommended):** `store: false` + `include: ["reasoning.encrypted_content"]`; replay `reasoning` items with `encrypted_content` and `summary` (send `summary: []` if empty). `id` optional on input.
  2. **Server-managed:** `previous_response_id` (default `store: true`). Cannot combine with `include: ["reasoning.encrypted_content"]` (`HTTP 400`).
  - Reasoning item must be followed by an assistant message or `function_call` before the next user/system/developer message (`HTTP 400` otherwise).
  - `instructions` / `tools` / `reasoning.effort` do **not** persist across `previous_response_id`; resend every turn.
  - Streaming: `response.output_text.delta`, `response.function_call_arguments.delta` / `.done`. **No** `response.reasoning_text.*`. Summaries stream as `response.reasoning_summary_text.delta` if `reasoning.summary` is set. Non-stream requests can `HTTP 504`; stream or `background` for long work.
  - Structured output on Responses is `text.format`, not `response_format`.
- [API reference](https://dev.meta.ai/docs/api-reference) — also Files, Models `GET /v1/models`, Status `GET /v1/status`, Images, ASR.

### Caching

- [Prompt caching](https://dev.meta.ai/docs/prompt-caching)
  - **Automatic prefix KV cache.** No breakpoint API. Stable prefix first (system / instructions / tools / history), variable last.
  - Reporting: Responses `usage.input_tokens_details.cached_tokens`; Chat `usage.prompt_tokens_details.cached_tokens`. Cached tokens are a **subset** of input, billed cheaper.
  - Independent of `store`. `store: false` still caches.
  - Optional **`prompt_cache_key`** on Responses **and** Chat Completions — replica affinity; replace deprecated `user`. Use a stable app/session identifier, not a per-request nonce.
  - Optional Responses **`prompt_cache_retention`**: `"in_memory"` (default) or `"24h"` (**hint**, not a guarantee).
  - Cookbook: [prompt-caching](https://dev.meta.ai/docs/cookbook/prompt-caching).

### Tools

- [Tool calling](https://dev.meta.ai/docs/tool-calling)
  - Client `function` tools, flat on Responses (`type/name/description/parameters/strict/defer_loading`).
  - Parallel calls default `true`; `tool_choice` auto/none/required/function.
  - **`custom` tools** (Responses-only): freeform text, no `parameters`. Names exempt from the single-dot rule.
  - Function names: `^[a-zA-Z0-9_.-]+$`, **at most one dot** (`HTTP 400` for two+). Use `type: namespace` for MCP-style grouping.
  - **`tool_search`** (Responses + Messages only): add `{"type":"tool_search"}` and `defer_loading: true` on tools. Hosted (`execution: server`) or client-executed. Namespace grouping. Deferred tools keep name+description in context; schemas load on demand (cache-prefix friendly). Constraints: one `tool_search` per request; hosted search needs ≥1 deferred tool; cannot combine with `text.format` json_schema; cannot use `reasoning.effort: none`.
  - `strict` defaults **false** on tools; `true` validates the OpenAI-like strict subset (`additionalProperties: false`, all properties required).
- [Search grounding](https://dev.meta.ai/docs/search-grounding)
  - Hosted `tools: [{"type":"web_search"}]`. Model decides whether to search.
  - Output: `web_search_call`; `url_citation` on `output_text`; opt-in `include: ["web_search_call.results"]`.
  - `search_context_size`: `low|medium|high`.
  - Combine with function tools, but **reserved names** `browser.search`, `browser.open`, `browser.find` 400 if `web_search` is present.
  - Replay: `web_search_call` ids optional on input (server auto-assigns).
  - Chat Completions: **not available**. Messages: `web_search` as `server_tool_use`; `allowed_domains` / `blocked_domains` / `max_uses` 400.
- [Computer use](https://dev.meta.ai/docs/computer-use) — native `{"type":"computer"}` on Responses (no server VM). `computer_call` / `computer_call_output` with screenshots. Aimed at Muse Wonder; Spark/Ember also listed as cheaper CUA options.

### Models and reasoning

- [Models](https://dev.meta.ai/docs/models), [Choose a model](https://dev.meta.ai/docs/choose-a-model), [Muse Spark](https://dev.meta.ai/docs/muse-spark), [Muse Wonder](https://dev.meta.ai/docs/muse-wonder), [Muse Ember](https://dev.meta.ai/docs/muse-ember)
  - Spark: `muse-spark-1.3` (**recommended**), `1.2`, `1.1`; contributor `muse-spark-1.3-contributor`, `1.2-contributor`. Context **1,048,576**. Input text/image/video/audio/PDF; output text. Default effort **`high`**. `max` on 1.3 standard only (not contributor).
  - Wonder: `muse-wonder-1.0` (preview). Default effort **`max`**. Computer use. Standard mode only on pay-as-you-go.
  - Ember: `muse-ember-1.0` (sub-agents / high volume). Default **`max`**. Max output 524,288. Long-context rates >200K input.
  - Image: `muse-image-1.0` (Responses + `/v1/images/generations`). Built-in search; passing `web_search` **errors**.
  - Voice: `muse-voice-transcribe-1.0` (`/v1/asr/*`).
  - SAM: `sam-3.1`.
- [Reasoning](https://dev.meta.ai/docs/reasoning)
  - Efforts: `none` (400 on reasoning models), `minimal`, `low`, `medium`, `high`, `xhigh`, `max`.
  - Responses: `reasoning.effort`. Chat: top-level `reasoning_effort`.
  - Raw CoT is **private**; replay only via encrypted items. Reasoning tokens count toward `max_output_tokens` and billed output (`output_tokens_details.reasoning_tokens`).
  - Summaries optional via `reasoning.summary`.
- [Structured output](https://dev.meta.ai/docs/structured-output) — constrained decoding; schema limits (depth 10, 5000 properties, no recursion). Responses: `text.format`.
- [File handling](https://dev.meta.ai/docs/file-handling) — inline ≤50 MB or Files API ≤1 GiB; images/video/audio/PDF.
- [Authentication](https://dev.meta.ai/docs/authentication) — Bearer; dashboard keys; no OAuth for Model API.
- [Image generation](https://dev.meta.ai/docs/image-generation) — conversational Responses for Muse Image.
- Product blog (not the contract, but dates the stack): [Build with Muse Spark](https://dev.meta.ai/resources/blog/build-with-muse-spark) (2026-07-08), [Introducing Muse Spark](https://ai.meta.com/blog/introducing-muse-spark-msl/) (2026-04-08).

**Not documented by Meta:** Anthropic-style `cache_control` breakpoints, xAI `x-grok-*` headers, Codex `session-id`/`thread-id`/`x-codex-turn-state`, remote `/responses/compact`. Compaction is local-client.

---

## 4. Capability matrix

Legend: **Supported** / **Partial** / **Missing** / **N/A**. “Code” = this checkout. “Docs” = `dev.meta.ai` as of 2026-11-30.

### A. Prompt caching

| Capability | Score | Code evidence | Doc evidence |
| --- | --- | --- | --- |
| Implicit prefix caching | **Partial** | Full `input` replayed each turn (good for prefix). Compaction can rewrite history. No explicit prefix-stability tests for Meta. | Automatic prefix KV cache. [prompt-caching](https://dev.meta.ai/docs/prompt-caching) |
| Explicit `cache_control` breakpoints | **N/A** | none | Not documented (Messages `cache_control` appears only as an Anthropic param on Messages tools, not as Open Grok’s Anthropic-style breakpoints) |
| Automatic provider-side caching | **Partial** | Usage `cached_tokens` parsed on Responses streams. Open Grok **strips** the knobs that raise hit rate. | Automatic; `cached_tokens` reported |
| `prompt_cache_key` / session affinity | **Missing** | `MetaProvider::prompt_cache_key` → `None`; `patch_meta_responses_request` **removes** `prompt_cache_key`. Test asserts `"must-not-send"`. | Optional `prompt_cache_key` on Responses **and** Chat for replica stickiness |
| Sticky routing headers | **N/A** (no Meta session headers) | Codex-only `session-id` / `thread-id`; Meta strips `x-grok-*` | Use body `prompt_cache_key`, not Codex headers |
| `prompt_cache_retention` | **Missing** | Field removed | `"in_memory"` / `"24h"` hint on Responses |
| `cached_tokens` telemetry | **Supported** | Shared Responses usage mapping (`input_tokens_details.cached_tokens`) | Same JSON path |
| Compaction vs warm prefix | **Partial** | Local summary compaction (non-Codex). No Meta-specific prefix-preserving compact tests. | Prefix match ends at first token difference |

### B. Tools

| Capability | Score | Code evidence | Doc evidence |
| --- | --- | --- | --- |
| Client function tools | **Supported** | Shared Responses function tools + `function_call` / `function_call_output` | [tool-calling](https://dev.meta.ai/docs/tool-calling) |
| Parallel + `tool_choice` | **Supported** | Shared conversation mapping | `parallel_tool_calls` default true |
| Hosted `web_search` | **Partial** | Profile `native_web_search`; OpenAI dialect. `include` (action sources / results) **stripped** by Meta patch. `web_search_call` not replayed as Meta-native opaque items. | `tools: [{type: web_search}]`; citations; `include: ["web_search_call.results"]` |
| Hosted `tool_search` / `defer_loading` / namespaces | **Missing** | No `tool_search` hosted tool; no `defer_loading` | First-class on Responses + Messages |
| Native `computer` | **Missing** | Not in hosted-tool dialect | [computer-use](https://dev.meta.ai/docs/computer-use) |
| `custom` freeform tools | **Partial** | Code Mode uses **function** `exec` (`FunctionEnvelope`), not Meta `type: custom` | Responses `custom` tools documented |
| Strict schemas | **Partial** | Shared JSON schema; Meta-specific `strict` not set | `strict` default false; true enforces subset |
| Streaming tool-call deltas | **Supported** | Shared Responses `function_call_arguments.delta` | Documented |
| Tool result caps / prefix | **Partial** | Shared output caps | Deferred schemas help prefix; Open Grok always sends full tool list |
| Function name one-dot rule | **Missing** | No Meta-specific name sanitizer | Two+ dots → 400; reserved `browser.*` with `web_search` |
| Files / `input_file` | **Missing** | No Meta Files client | [file-handling](https://dev.meta.ai/docs/file-handling) |

### C. Models and capabilities

| Capability | Score | Code evidence | Doc evidence |
| --- | --- | --- | --- |
| Live `/models` ∩ curated | **Partial** | Intersection with **stale** three-id list; empty ∩ is non-authoritative (stale defaults remain) | `GET /v1/models`; current default `muse-spark-1.3` |
| Spark 1.3 / Wonder / Ember | **Missing** | Not in `CURATED_META_MODELS` or `default_models.json` | [choose-a-model](https://dev.meta.ai/docs/choose-a-model) |
| Context window | **Partial** | `1_000_000` | `1,048,576` |
| Multimodal in | **Partial** | Shared image path may work if the pager attaches images; no video/audio/PDF Meta wiring | text/image/video/audio/PDF |
| Image **generation** | **Missing** | Image gen is xAI / explicit Codex opt-in | `muse-image-1.0` |
| Reasoning efforts | **Partial** | Menu `low/medium/high/xhigh`, default **medium**. No `minimal`/`max`. `to_responses_api` maps `max`→`xhigh`. | `minimal`…`max`; Spark default **high**; Wonder/Ember default **max** |
| Reasoning summaries | **Missing** | Meta patch **deletes** `reasoning.summary` | Summaries stream if requested |
| Encrypted CoT replay | **Missing** | `include` stripped; all `reasoning` input items dropped | Recommended stateless path |
| Structured output | **Partial** | Shared `text.format` JSON schema on Responses | Documented; recursive schemas 400 |
| Streaming | **Supported** | Shared Responses SSE; float `created_at` normalized | SSE events listed |
| Service tiers / `/fast` | **N/A** | none | Not documented as Grok-style tiers |
| Default coding model | **Missing** | Picker default is Spark 1.2 | Vendor default Spark **1.3**; Wonder for long-horizon |

### D. Compaction and history

| Capability | Score | Code evidence | Doc evidence |
| --- | --- | --- | --- |
| Local summary compaction | **Supported** | Non-Codex path (`session/compaction.rs`) | No remote compact API |
| Provider remote compact | **N/A** | — | Not documented |
| Opaque history | **Missing** (intentionally dropped) | Reasoning items stripped; no Meta `BackendToolKind` | Encrypted `reasoning` items **are** the opaque carrier |
| Cross-provider | **Supported** (fail-closed) | Denied xAI exports; Meta items not replayed to other dialects | Do not send Meta encrypted blobs to xAI/Codex |
| Auxiliary summarizer routing | **Partial** | Explicit route required by architecture; Meta not special-cased | Same auth as chat if inherited — must not |

### E. Auth, isolation, live switch

| Capability | Score | Code evidence | Doc evidence |
| --- | --- | --- | --- |
| Credential store / env | **Supported** | `meta::api_key`, `META_API_KEY`, host-scoped stored keys | Bearer `MODEL_API_KEY` |
| Trusted hosts | **Supported** | `api.meta.ai` HTTPS only | `https://api.meta.ai/v1` |
| 401 refresh | **N/A** (API key) | Fail-closed, no refresh | Key rotation is dashboard-side |
| Logout / live rebind | **Supported** | `apply_meta_credential_change`; pager save/clear pauses queued Meta prompts | — |
| Export boundary | **Supported** | `xai_services: Denied` | — |
| Server-side `store` default | **Missing / inverted** | Omitting `store` → vendor default **true** | Default `store: true`; recommended agent path is `store: false` |
| Contributor training warning | **Missing** | Contributor 1.2 is a normal catalog row | Contributor content **may train** Meta models |

### F. Wire protocol

| Capability | Score | Code evidence | Doc evidence |
| --- | --- | --- | --- |
| Responses dialect | **Partial** | Dedicated `Meta` dialect, but sanitizer assumes OpenAI storage/cache/CoT are **unsupported** — that is now false | Full OpenAI-compatible Responses + Meta extras |
| Chat Completions | **N/A (disabled)** | `validate_backend(ChatCompletions)` err | Supported; worse for agents (no CoT / search) |
| Messages | **N/A (disabled)** | err | Supported for Claude-format harnesses |
| SSE unknown-event policy | **Partial** | Strict (not Codex ignore-side-channel) | Extra events exist (`reasoning_summary_text`, `web_search_call`, `tool_search_*`, `image_generation_call`) |
| Request sanitization | **Partial / stale** | Strips fields the vendor **now documents as required/optional** | `store`, `include`, `prompt_cache_*`, encrypted reasoning are first-class |
| Code Mode transport | **Partial** | `FunctionEnvelope` works as JSON `exec` | Meta also has Responses `custom` freeform tools; not grammar/lark |

---

## 5. Gaps and issues

### P0

1. **Claimed-stateless Meta requests are not stateless, and CoT replay is disabled.**
   - **Current:** `CreateResponse.store = None` and `patch_meta_responses_request` **deletes** `store`, `include`, and every `type: reasoning` input item. Vendor default is `store: true`, so conversations are **stored on Meta** (retrievable via `GET /v1/responses/{id}`) contrary to `docs/provider-architecture.md` (“stateless”). Simultaneously, the recommended encrypted replay path is impossible: `include: ["reasoning.encrypted_content"]` never leaves the client, and any reasoning item the shared builder would replay is dropped. Tool loops therefore lose chain-of-thought (vendor: “Without replay, the model loses chain-of-thought context across turns”) **and** leak history to server storage.
   - **Documented:** Stateless encrypted replay is the **recommended** agent path: `store: false` + `include: ["reasoning.encrypted_content"]` + replay `reasoning` items (`summary` required, `id` optional). Do not pair `include` encrypted with `previous_response_id`.
   - **Direction:** Keep **client-managed history** (do **not** adopt `previous_response_id` as default — that is a second storage mode and fights Open Grok’s local transcript). Send `store: false`. Request encrypted content. Stop stripping `reasoning` items that carry `encrypted_content`. Preserve `include` entries Open Grok actually needs (`reasoning.encrypted_content`, and `web_search_call.results` / action sources when hosted search is on). Insert a dummy assistant message if a reasoning-only turn would violate ordering.
   - **Files:** `xai-grok-sampler/src/provider.rs` (`patch_meta_responses_request` + tests), shared `conversation.rs` `include` list (**glue**), maybe a `ProviderProfile` / dialect flag so Custom/DeepSeek stay unchanged.

2. **Curated catalog cannot see the vendor’s current models; empty intersection fail-opens to withdrawn slugs.**
   - **Current:** Only `muse-spark-1.2`, `1.1`, `1.2-contributor`. Live `GET /v1/models` ids outside that set are discarded. `is_authoritative()` is false when the intersection is empty, so embedded 1.2 rows **remain in the picker** even if Meta no longer serves them → user-visible 4xx after login. Spark **1.3** (vendor default), `1.3-contributor`, `muse-wonder-1.0`, `muse-ember-1.0` can never appear.
   - **Documented:** Spark 1.3 is the default in every official example; Wonder for long-horizon; Ember for sub-agents. Context 1,048,576.
   - **Direction:** Extend `CURATED_META_MODELS` + `default_models.json` with 1.3 / contributor 1.3 / Wonder / Ember (chat/agent models only — not Image/ASR/SAM unless a later slice owns media). Per-model effort menus (`max` only where documented). Treat “live returned models but intersection empty” as a hard miss (surface a warning; do not keep dead slugs). Keep intersection (do not auto-add unknown ids — identity stays metadata-driven).
   - **Files:** `xai-grok-shell/src/meta_models.rs`, `xai-grok-models/default_models.json`, pager/user-guide copy (**lead glue** for user-guide).

### P1

3. **`prompt_cache_key` and `prompt_cache_retention` are stripped even though Meta documents them.**
   - **Current:** Dialect returns `None` for cache key; patch deletes both fields. Tests lock this in.
   - **Documented:** Optional replica-affinity key; `24h` retention hint; automatic cache still works without them but hit rate drops across replicas.
   - **Direction:** Forward Open Grok’s existing session/affinity id as `prompt_cache_key` (same `ConversationRequest` field Codex uses). Optional `prompt_cache_retention: "24h"` for long Meta sessions. Never send Codex `session-id` / `thread-id` / `x-codex-turn-state` or `x-grok-*`. Measure `/cache` via `cached_tokens`.
   - **Files:** `patch_meta_responses_request`; `ProviderAdapter::prompt_cache_key` match arm for Meta; tests that currently assert strips. **Glue:** if other dialects need a profile flag `forwards_prompt_cache_key` instead of hard-coding Codex-only.

4. **Reasoning effort menu and wire mapping are behind the vendor.**
   - **Current:** `low/medium/high/xhigh`, default **medium**. `ReasoningEffort::to_responses_api` maps `Max`/`Ultra` → `Xhigh`. Patch does not remap.
   - **Documented:** `minimal`…`max`; Spark default **high**; 1.3/Wonder/Ember accept `max`; `none` 400s.
   - **Direction:** Spark 1.1/1.2: `minimal/low/medium/high/xhigh` (no `max`). Spark 1.3 / Wonder / Ember: add `max`. Default Spark to `high`. Patch `max` through as `"max"` (do not rely on `to_responses_api`). Never send `none`. Do not expose Open Grok `ultra` on Meta.
   - **Files:** `meta_models.rs` `meta_reasoning_efforts` (per-slug), `patch_meta_responses_request`, `default_models.json`.

5. **Hosted `tool_search` / `defer_loading` / namespace tools are unimplemented.**
   - **Current:** Full client tool list every turn (hurts prefix cache as the toolset grows / MCP).
   - **Documented:** Built-in `tool_search`; deferred schemas; namespaces for multi-dot names.
   - **Direction:** Shared hosted-tool + conversation fields (lead). Meta adapter should pass `{"type":"tool_search"}` when deferred tools exist; set `defer_loading: true` on non-hot tools; group MCP/dotty names under `type: namespace`. Do not combine with structured-output `text.format`.
   - **Files:** `tool_surface.rs`, sampling-types hosted tools, Meta request patch. **Glue.**

6. **Reasoning summaries stripped.**
   - **Current:** `reasoning.summary` removed (copied from DeepSeek “unsupported”).
   - **Documented:** Summaries stream; raw CoT stays encrypted.
   - **Direction:** Allow `auto`/`concise` through for Meta; keep stripping only if a live 400 is proven. UI already knows summary deltas.
   - **Files:** `patch_meta_responses_request`; keep DeepSeek strip.

7. **Contributor variants lack a training-data warning; 1.3-contributor missing.**
   - **Current:** `muse-spark-1.2-contributor` looks like any other model.
   - **Documented:** Contributor **may train** on prompts/responses; Standard does not.
   - **Direction:** Keep contributor in catalog but label it; Settings/model picker copy. Do not make contributor the default.

8. **Code Mode stays FunctionEnvelope (OK) but Meta `custom` tools are unused.**
   - **Current:** `exec` is a JSON function with required `source` (same as xAI/DeepSeek).
   - **Documented:** Responses `custom` freeform tools exist (no lark grammar).
   - **Direction:** **Do not** switch to `NativeCustomGrammar` (that is Codex grammar). Optionally map Code Mode `exec` to Meta `type: custom` later if FunctionEnvelope 400s; default keep envelope. Verify `custom` vs function with a live call before changing transport.

9. **Multimodal / Files / computer / Muse Image not wired.**
   - Image **understanding** may already ride shared `input_image`. PDF/video/audio/Files API/computer/image **generation** are absent.
   - **Direction:** P1 for PDF/`input_file` if Open Grok already attaches files on other Responses providers; otherwise P2. Computer and Muse Image are later slices (Wonder-first; Image must **not** send `web_search`).

10. **Hosted search `include` wiped; `web_search_call` not replayed.**
    - Shared builder sets `include: [WebSearchCallActionSources]` when hosted search is on; Meta patch deletes all `include`. `raw_responses_input_replacements` ignores Meta backend tool calls.
    - **Direction:** After fixing `include` merge (P0), keep search includes. Replay `web_search_call` items in `input` (ids optional). Sanitize client function names away from `browser.search|open|find` when hosted search is present.

### P2

11. Context window `1_000_000` vs `1_048_576`.
12. Chat Completions / Messages backends disabled — **keep disabled** for the agent (Responses is the only format that carries CoT + search). Document as intentional, not a bug.
13. Strict unknown-event policy may fail closed on new `tool_search_*` / `image_generation_call` events if those start appearing on Spark (today search/computer are unused). Prefer allow-listing Meta side-channels like Codex, without swallowing errors that matter.
14. `search_context_size` not exposed.
15. User-guide still documents Spark 1.2 as the Meta story.

### P3

16. Vendor env name `MODEL_API_KEY` vs Open Grok `META_API_KEY` — keep Open Grok’s name; mention the alias in the user guide only.
17. `created_at` float normalization already handled.

---

## 6. Cache strategy recommendation

Meta is **automatic prefix cache + optional affinity key + optional 24h retention**. There is no Anthropic `cache_control`.

**Send**

1. Stable prefix: system / `instructions` / tool definitions / compacted-but-stable history, then the new user turn last.
2. `store: false` (privacy + still caches).
3. `prompt_cache_key` = Open Grok session affinity id (stable across turns and same-model forks; **not** a per-turn nonce; **not** an xAI conv id leaked as a Meta key).
4. `prompt_cache_retention: "24h"` on long-lived Meta sessions (hint only).
5. Encrypted reasoning replay **after** the assistant/tool items they belong to, so the token prefix of “tools + system + earlier user/assistant text” stays aligned. Do not shuffle tools mid-session (tool_search deferred load appends at the **end**, which the vendor designed for cache).

**Do not send**

- Codex `session-id` / `thread-id` / `x-client-request-id` / `x-codex-turn-state`
- `x-grok-*`
- `previous_response_id` as the default history mechanism (hides full-prefix `cached_tokens` accounting and stores data)
- Per-user random cache keys

**Measure**

- `usage.input_tokens_details.cached_tokens` / `input_tokens` on every Meta Responses completed event (already in telemetry). First turn of a new prefix: 0. Subsequent turns: cached ≈ prior prefix. Compaction that rewrites the system prompt or tool list should show a **drop** — that is the regression test.

---

## 7. Tool strategy recommendation

| Layer | What Open Grok should do |
| --- | --- |
| Client functions | Keep as the primary agent surface (bash, edit, read, MCP). Flat Responses `type: function`. Sanitize names to the one-dot rule; put MCP multi-segment names in `type: namespace`. Avoid `browser.search|open|find` when hosted search is on; never name a function `tool_search` or `web_search`. |
| Hosted `web_search` | Keep as **default** Meta search (`WebSearchSource::Native`). Combine with client functions. Request `include: ["web_search_call.results"]` (and keep action sources if the shared builder needs them). Replay `web_search_call` in `input`. |
| `tool_search` / defer | Adopt as the scaling path for large MCP / Code Mode nested catalogs: mark cold tools `defer_loading: true`, add one `{"type":"tool_search"}`. Preserves the cached prefix. Shared abstraction — Meta is the first consumer besides maybe Codex. |
| `custom` / Code Mode | Keep **FunctionEnvelope** (`exec`/`wait` JSON) unless live 400s prove Meta wants `type: custom`. Do not copy Codex lark grammar. |
| `computer` | Out of scope until Wonder is in the catalog and a driver exists. Do not fake it with xAI computer tools. |
| Chat Completions tools | Do not switch the agent to Chat Completions just for tools — search and CoT would disappear. |

---

## 8. Catalog / capability recommendation

**Policy:** keep **curated ∩ live** (do not ingest Image/ASR/SAM/unknown ids). Expand the curated set:

| key | slug | role | efforts | default effort | notes |
| --- | --- | --- | --- | --- | --- |
| `meta:muse-spark-1.3` | `muse-spark-1.3` | **default** coding/agent | minimal…max | high | current vendor default |
| `meta:muse-spark-1.2` | `muse-spark-1.2` | previous | minimal…xhigh | high | keep while live |
| `meta:muse-spark-1.1` | `muse-spark-1.1` | original | minimal…xhigh | high | audio quality better than 1.3 per vendor |
| `meta:muse-spark-1.3-contributor` | `muse-spark-1.3-contributor` | discounted, trains | minimal…xhigh (**no max**) | high | warn in UI |
| `meta:muse-spark-1.2-contributor` | existing | same | same | high | warn |
| `meta:muse-wonder-1.0` | `muse-wonder-1.0` | recommended long-horizon | minimal…max | high (UI) / vendor max | preview; capability default |
| `meta:muse-ember-1.0` | `muse-ember-1.0` | sub-agent / high volume | minimal…max | high | pair with Spark/Wonder |

- `context_window = 1_048_576` for all of the above.
- `supports_backend_search = true` on reasoning models; **false** on Image if ever added.
- Intersection: if live lists none of the curated slugs, **do not** fail-open to stale embedded rows; show “Meta catalog empty / refresh failed” and keep last **successful** non-empty catalog if any.
- Do not enable Chat Completions or Messages on `ProviderProfile::META`.
- Do not infer Meta from slug `muse-*` on a custom URL.

---

## 9. Compaction recommendation

- **Local summary compaction only.** Meta has no `/responses/compact`.
- Do **not** use `previous_response_id` as a compact carrier (opaque server history, export-boundary hazard, fights rewind).
- Encrypted `reasoning` items are Meta-local opaque data: persist in the Meta session transcript for replay; **strip** before any cross-provider send, auxiliary summarizer, or xAI export. Preparation already strips reasoning/tool payloads for summarizers — keep that.
- After compact, rebuild a stable prefix (system + tools + summary + tail). Expect `cached_tokens` to reset once, then climb.
- Auxiliary recap/memory/title: explicit Meta route + `meta::api_key` / `META_API_KEY`; never inherit a Codex OAuth or xAI session.

---

## 10. Non-goals / do-not-copy

- **xAI** `x-grok-*`, doom-loop opt-in, xAI hosted X-search, Imagine credentials.
- **Codex** OAuth, `codex-auth.json`, `session-id`/`thread-id`, `x-codex-turn-state`, Responses lite, Max/Ultra instruction projection, remote Compaction V2, `NativeCustomGrammar` lark `exec`.
- **DeepSeek** effort collapse to `none/low/high/max` and “strip all OpenAI state because unsupported” — that was the template for `patch_meta_responses_request` and is now **wrong** for Meta.
- **Llama** open-weight / Llama API preview hosts. First-party inference is Muse on `api.meta.ai`.
- **Muse Image / Voice / SAM** as silent add-ons in this slice (different products, Image **rejects** `web_search`).
- **Contributor mode as default.**
- Inferring `ModelProvider::Meta` from `muse-*` slugs or from `api.meta.ai` on a Custom row.
- Sending `META_API_KEY` to any host other than `api.meta.ai` unless the user set `OPENGROK_META_API_BASE_URL` **and** the key is the process env key (stored keys stay host-scoped).
- Enabling Chat Completions “because OpenAI-compatible” for the interactive agent.
- Replaying Meta encrypted reasoning into xAI/Codex/Custom.
