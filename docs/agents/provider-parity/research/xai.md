# xAI provider — gap analysis

**Slice:** `slice-01-xai`  
**Date:** 2026-11-30  
**Public docs fetched:** 2026-11-30 via Exa (`docs.x.ai` / `docs.grok.com`; vendor currently brands as SpaceXSI).  
**Code inventory:** Open Grok checkout at `/workspace` (no Rust edits in this slice).

---

## 1. Scope

| Axis | Value |
| --- | --- |
| Identity | `ModelProvider::Xai` (`as_str()` = `xai`) |
| Profile | `ProviderProfile::XAI` |
| Adapter | `XaiProvider` in `crates/codegen/xai-grok-sampler/src/provider.rs` (credential-free; only `provider()` is overridden — all other `ProviderAdapter` methods use trait defaults) |
| Backends | Chat Completions **and** Responses (`ResponsesDialect::Xai`) **and** Messages (`ProviderBackends.messages = true`) |
| Hosted tools | `HostedToolDialect::Xai` |
| Native web search | `true` |
| Code Mode | `CodeModeTransport::FunctionEnvelope` |
| Request metadata | `RequestMetadataPolicy::XGrokHeaders` (`x-grok-*`) |
| Session auth | `BuiltInSessionAuthKind::XaiSession` |
| xAI services | `XaiServicePolicy::Allowed` |
| Auth store | `$OPENGROK_HOME/auth.json` — OIDC/OAuth2 session keyed by `{issuer}::{client_id}`, plus scoped API key `xai::api_key` |
| Env key | `XAI_API_KEY` (legacy alias `GROK_CODE_XAI_API_KEY` still consulted in tests) |
| Trusted hosts | Any `https` host that is `x.ai` or ends with `.x.ai` (`is_xai_api_url` / `is_xai_api_bearer_url` in `xai-grok-shell-base`); includes `api.x.ai`, `us.api.x.ai`, grok.com, cli-chat-proxy. Loopback/cleartext never receive a session bearer. |
| Inference default | `https://api.x.ai/v1` |
| Catalog | Live `GET /v1/models` via `fetch_models_blocking` (`shell/src/remote/` + `agent/models.rs`); cache `$OPENGROK_HOME/models_cache.json`; offline fallback `crates/codegen/xai-grok-models/default_models.json` (`grok-4.6` default, `api_backend = responses`) |
| Chat-product modes | Separate `POST /rest/modes` on grok.com (`remote/chat_models_client.rs`) — not the inference catalog |

Public xAI (SpaceXSI) API as of 2026-11-30: **Responses is the primary interface**; Chat Completions is **deprecated**. Official docs do **not** document an Anthropic Messages endpoint on `api.x.ai`. Open Grok still advertises Messages on the xAI profile for catalog/proxy flexibility.

---

## 2. Code map

### Identity and profile

- `ProviderProfile::XAI` — `crates/codegen/xai-grok-sampling-types/src/types.rs`
- `HostedToolDialect::Xai`, `ResponsesDialect::Xai`, `RequestMetadataPolicy::XGrokHeaders`, `BuiltInSessionAuthKind::XaiSession`
- `ModelProvider::supports_stream_tool_calls_request` is **xAI Responses only** (`stream_tool_calls: true`)

### Adapter / HTTP

| Symbol | Path | Role |
| --- | --- | --- |
| `XaiProvider` | `sampler/src/provider.rs` | Empty impl besides `provider()` |
| `ProviderAdapter::apply_default_headers` | same | Inserts `x-grok-client-version` (base semver; strips `-open-grok.N`), `x-grok-client-identifier` (`grok-shell` fallback), optional `x-grok-deployment-id` / `x-grok-user-id`. Absent version → 426. |
| `ProviderRequestHeaders::apply_x_grok` | same | Per-request: `x-grok-conv-id`, `x-grok-req-id`, `x-grok-model-override`, `x-grok-session-id`, `x-grok-agent-id`, optional `x-grok-turn-idx`, `x-grok-transient-retry`, `x-grok-deployment-id`, `x-grok-user-id` |
| `ProviderAdapter::prompt_cache_key` | same | **`None` for `ResponsesDialect::Xai`** (Codex-only body key) |
| `ProviderAdapter::apply_session_affinity_headers` | same | **no-op for xAI** |
| `ProviderAdapter::sends_doom_loop_opt_in` | same | `true` when `XGrokHeaders` |
| `ProviderAdapter::ignores_unknown_response_event` | same | **false** for xAI (strict) |
| `SamplingClient::apply_response_defaults` | `sampler/src/client.rs` | `store: false`; always `include: ["reasoning.encrypted_content"]`; fills `prompt_cache_key` only from the adapter (so **unset for xAI**) |
| `SamplingClient::compact_codex_conversation` | same | **Rejects** any dialect other than Codex: `"responses/compact is available only for the Codex Responses provider"` |
| `stream/responses.rs` | sampler | Parses xAI hosted `web_search_call`, `x_search` custom-tool items, and **latent** `code_interpreter` events (comment: no `HostedTool::CodeInterpreter`) |
| `actor/request_metadata.rs` | sampler | Doom-loop signal collection — **not** the `x-grok-*` header builder |

### Neutral conversation / hosted tools

- `HostedTool::{WebSearch, XSearch, ClientCustom}` — `sampling-types/src/conversation.rs`. **No** `CodeInterpreter`, `FileSearch`, `ImageGeneration`, `Mcp`, `ToolSearch`.
- `WebSearchOptions`: `allowed_domains` / `excluded_domains` only (cap 5, mutually exclusive). Wire: `{"type":"web_search","filters":{...}}`.
- `XSearchOptions`: `date_bound` (`from_date` / `to_date`) only. Wire: `{"type":"x_search","from_date","to_date"}`.
- `hosted_tools_for_provider` / `HostedToolDialect::hosted_tools`: Xai keeps `x_search`; OpenAI dialect **drops** it.
- `CreateResponse::from(&ConversationRequest)`: `previous_response_id: None`, `store: None` (client later sets `false`), `include` only `web_search_call.action.sources` when web search is present; encrypted reasoning is added later in `apply_response_defaults`. `parallel_tool_calls: None`.
- `ConversationRequest.prompt_cache_key` is serialized on Responses only (`ApiBackend::forwards_prompt_cache_key`).

### Session / tools / compaction / Code Mode

| Path | Role |
| --- | --- |
| `shell/src/session/acp_session_impl/turn.rs` | Main turn: `build_request(..., session_id, req_id)` → `x_grok_conv_id = session_id`; then stamps `x_grok_session_id`, `x_grok_cache_affinity_id`, turn idx, agent id. **Does not copy affinity into `prompt_cache_key` or `x_grok_conv-id`.** |
| `xai-chat-state/.../request_builder.rs` | Assembles `ConversationRequest` with `prompt_cache_key: None`, `hosted_tools: []` (shell fills hosted tools after). Explicitly **does not prune tool results** on the hot path (would bust prefix cache). |
| `shell/src/session/tool_surface.rs` | Code Mode FunctionEnvelope `exec.source`; hosted web/X search; suppress hosted web search only when a client replacement is actually registered. |
| `shell/src/session/code_mode.rs` | Persistent V8; nested `tools.*`; FunctionEnvelope `exec`/`wait`. |
| `shell/src/agent/builder.rs` | If `use_backend_search`: push `HostedTool::WebSearch` / `XSearch` when the tool definition allows them. |
| `shell/src/session/compaction.rs` + `helpers/session_compact.rs` | **Local / two-pass Grok Build summary compaction**. Remote compact is Codex-only. |
| `shell/src/session/cache_tracker.rs` | Prefix fingerprints + `/cache` telemetry from `usage.input_tokens_details.cached_tokens`. |
| `shell/src/session/persistence.rs` | `cache_affinity_id` on `summary.json`; comment still describes xAI sticky routing as `x-grok-session-id` fallback (public docs now say `x-grok-conv-id` / `prompt_cache_key`). |
| `shell/src/session/tool_index.rs` | Client BM25 tool search — **not** vendor `tool_search`. |

### Auth / catalog / images

- `shell/src/auth/{manager,storage,config,model}.rs` — session + `xai::api_key`. Explicit model `api_key` / `env_key` wins over session.
- `shell/src/agent/models.rs` — `ModelFetchAuth`: custom endpoint > session > deployment key > `XAI_API_KEY`.
- `shell/src/remote/chat_models_client.rs` — grok.com `POST /rest/modes` (chat picker), gated on grok.com bearer, **not** `is_xai_auth()`.
- Image generation: **client** `xai-grok-tools/.../image_gen` (`ImageGenerationProvider::Grok`) against Imagine HTTP APIs — not Responses hosted `{"type":"image_generation"}`.
- X search: dual path — hosted `HostedTool::XSearch` on xAI Responses, plus client `XSearchTool` when enabled.

### Tests (existing, xAI-relevant)

- `sampling-types` profile/backend/stream-tool-calls table tests (`types.rs`)
- `sampler` `prompt_cache_and_event_policy_follow_provider_profile` asserts `xai.prompt_cache_key(...) == None`
- `sampler --test test_actor` Responses include/encrypted content, x-grok isolation from Codex
- `shell/tests/test_sampling_client.rs` `x-grok-conv-id` / doom-loop header
- `shell/tests/test_built_binary_e2e.rs` hosted vs function `web_search`
- Pager `/cache` status-block tests

---

## 3. Public contract (2026)

Canonical index: [https://docs.x.ai/llms.txt](https://docs.x.ai/llms.txt) (also published as `docs.grok.com`). Pages below were fetched 2026-11-30. Prefer **guides** over the thinner REST reference when they disagree.

### Wire / migration

- Responses vs Chat Completions — [Migrating to the Responses API](https://docs.x.ai/developers/model-capabilities/text/comparison) (updated 2026-11-24): Responses is recommended; Chat Completions is **deprecated** and “strictly worse”. Chat Completions has **no encrypted reasoning field**. Stateful `previous_response_id`, 30-day server storage, agentic hosted tools, and new features land on Responses first.
- [Chat Completions (legacy)](https://docs.x.ai/developers/model-capabilities/legacy/chat-completions)
- REST: [POST /v1/responses](https://docs.x.ai/developers/rest-api-reference/inference/responses), [POST /v1/chat/completions](https://docs.x.ai/developers/rest-api-reference/inference/chat-completions) (REST “tools” blurb still says “only functions and web search” — **stale vs guides**).
- Generate text / `store` / 30-day retention — [Generate Text](https://docs.x.ai/developers/model-capabilities/text/generate-text)
- Best practices — [Best Practices Guide](https://docs.x.ai/developers/model-capabilities/text/best-practices) (updated 2026-11): Responses; send encrypted reasoning every turn; `prompt_cache_key`; explicit `reasoning.effort`; stream; timeout ≥ 900s (1800s+ for long evals); `max_output_tokens` default 128000; sampling `temperature` 0.7 / `top_p` 0.95 (API caps temperature at 1 and `top_p` at the model default).

### Prompt caching (automatic)

- [Prompt Caching](https://docs.x.ai/developers/advanced-api-usage/prompt-caching) (2026-11-23): automatic prefix cache on **both** APIs; recommend `prompt_cache_key` **or** HTTP `x-grok-conv-id`. When both are set, **`prompt_cache_key` wins**.
- [How it works](https://docs.x.ai/developers/advanced-api-usage/prompt-caching/how-it-works): exact prefix match from the start of `input` / `messages`.
- [Maximizing hits](https://docs.x.ai/developers/advanced-api-usage/prompt-caching/maximizing-cache-hits): sticky routing to the server that holds the KV; UUID or app session id.
- [What breaks caching](https://docs.x.ai/developers/advanced-api-usage/prompt-caching/multi-turn): edit / remove / reorder earlier items; drop encrypted reasoning on reasoning models.
- No Anthropic-style `cache_control` breakpoints. No documented `prompt_cache_retention` TTL knob (entries evict under load).
- Reporting: `usage.input_tokens_details.cached_tokens` (Responses) / `prompt_tokens_details.cached_tokens` (Chat).

### Tools

- [Tools overview](https://docs.x.ai/developers/tools/overview): built-in (server-side) vs function calling. Built-in: Web Search, X Search, Code Interpreter, Image Generation, Collections Search; plus Remote MCP.
- [Function calling](https://docs.x.ai/developers/tools/function-calling): JSON schema, `tool_choice` auto/required/none/named; parallel on by default (`parallel_tool_calls: false` to disable); max **1000** tools; **streaming function calls arrive whole in one chunk** (not argument deltas) on the documented Chat/SDK path. Tool `parameters` root must be an object (or object-only `oneOf`/`anyOf`). Mixing hosted + client tools is supported. `strict` is implicitly always true for tool arguments.
- [Web Search](https://docs.x.ai/developers/tools/web-search) (`type: web_search`): `filters.allowed_domains` / `excluded_domains` (max 5, exclusive); `enable_image_understanding`; `enable_image_search`; `user_location` (`type: approximate`, country/city/region/timezone).
- [X Search](https://docs.x.ai/developers/tools/x-search) (`type: x_search`): `allowed_x_handles` / `excluded_x_handles` (max 20); `from_date`/`to_date` (`YYYY-MM-DD`); `enable_image_understanding`; `enable_video_understanding`. Usage: `x_posts_fetched` / `x_users_fetched`.
- [Code execution](https://docs.x.ai/developers/tools/code-execution): Responses `{"type":"code_interpreter"}` (xAI SDK name `code_execution`).
- [Collections / file_search](https://docs.x.ai/developers/tools/collections-search): Responses `{"type":"file_search","vector_store_ids":[...],"max_num_results"}`.
- [Image generation tool](https://docs.x.ai/developers/tools/image-generation): Responses `{"type":"image_generation"}` optional `action`: auto/generate/edit; model `grok-imagine-image-2.0`.
- [Remote MCP](https://docs.x.ai/developers/tools/remote-mcp): `{"type":"mcp","server_url","server_label",...}`. `require_approval` / `connector_id` **not** supported.
- [Streaming & include](https://docs.x.ai/developers/tools/streaming-and-sync): opt-in hosted outputs via `include` (`web_search_call.action.sources`, `code_interpreter_call.outputs`, `file_search_call.results`, …). X Search outputs are **not** returned on Responses (appear as `custom_tool_call`).
- **Deferred Chat Completions** — [Deferred](https://docs.x.ai/developers/advanced-api-usage/deferred-chat-completions): `deferred: true` on Chat Completions only; Responses **ignores** `deferred: true`. This is async completion polling, **not** deferred **tool** loading.
- **Native `tool_search` / `defer_loading`:** **not documented** on `docs.x.ai` as of this fetch. Third-party report (Hermes, 2026-08): xAI **reserves** the function name `tool_search` and 400s client tools with that name. Treat as a reserved native slot, not a documented OpenAI-style deferred-tools API.

### Models / reasoning / modality

- [Models](https://docs.x.ai/developers/models) (2026-11-25): flagship **`grok-4.7`**, 500k context, $2 / $6 per 1M in/out, cached input $0.50 (and 2× above 200k prompt). Knowledge cutoff May 2026. Text+image in, text out. Image input: 25 MiB, JPEG/PNG/WebP/ICO, https URLs. `logprobs` ignored on `grok-4.20`+.
- [Grok 4.7 guide](https://docs.x.ai/developers/grok-4-7): effort `low`/`medium`/`high` (default)/`xhigh`; always returns `reasoning.encrypted_content` on Responses even without `include`. Fast variant is **Cursor / Grok Build only**, not public API.
- [Reasoning](https://docs.x.ai/developers/model-capabilities/text/reasoning) (2026-11-25): effort table per model (`grok-4.3` uniquely accepts `none`; `grok-4.5` maps `xhigh`→`high`; `grok-4.20-multi-agent` uses effort as agent-count). Encrypted reasoning is **team-scoped**; foreign-team ciphertext is silently ignored (200).
- [Structured outputs](https://docs.x.ai/developers/model-capabilities/text/structured-outputs): Responses `text.format` json_schema / json_object; tool args always strict.
- [Image understanding](https://docs.x.ai/developers/model-capabilities/images/understanding): `input_image` + `input_text`.
- [Priority processing](https://docs.x.ai/developers/advanced-api-usage/priority-processing): `service_tier`: `default` | `priority`. Chat Completions REST also lists `fast` as interchangeable with priority.
- [Regional endpoints](https://docs.x.ai/developers/advanced-api-usage/regions): `https://us.api.x.ai/v1` (+10% token price).
- [Context compaction](https://docs.x.ai/developers/advanced-api-usage/context-compaction) (May 2026, page still current): `POST /v1/responses/compact` → `{type:"compaction", encrypted_content}` opaque item. At most one compaction per call; must already fit context; re-compact allowed. REST also lists Compact under [Responses](https://docs.x.ai/developers/rest-api-reference/inference/responses).

### Auth

- Bearer `XAI_API_KEY` on `https://api.x.ai/v1`. Console keys. No OAuth documented for the public inference API (Open Grok’s grok.com OIDC session is a **product** credential that the proxy/session auth stack maps onto xAI inference).

---

## 4. Capability matrix

Legend: **Supported** / **Partial** / **Missing** / **N/A**.

| Axis | Score | Code evidence | Doc evidence |
| --- | --- | --- | --- |
| **A. Implicit prefix caching** | **Supported** | Stable system/tools/history; `request_builder` refuses hot-path tool-result rewrite; `cache_tracker.rs` | Automatic prefix cache |
| **A. Explicit `cache_control` breakpoints** | **N/A** | Messages `cache_control` exists for Anthropic; xAI adapter does not send it on Chat/Responses | Not documented for xAI |
| **A. Automatic provider-side caching** | **Supported** | Usage `cached_tokens` mapped into `/cache` | Automatic on both APIs |
| **A. `prompt_cache_key` body field** | **Missing** (header used instead) | `XaiProvider::prompt_cache_key` → `None`; `apply_response_defaults` therefore leaves body key unset | Docs: set `prompt_cache_key` **or** `x-grok-conv-id`; body key wins if both set |
| **A. Sticky routing (`x-grok-conv-id`)** | **Partial** | Main turn sets `x_grok_conv_id = session_id` and sends header. Forks stamp `x_grok_cache_affinity_id` but xAI **does not** route on it (`apply_session_affinity_headers` no-op; conv-id stays **child** session id). Aux recap/dream often use **fresh UUIDs** as conv-id (intentional cold prefix for those calls except `parent_cached_request`). | Same key every turn of a conversation |
| **A. `x-grok-session-id` / telemetry headers** | **Supported** | `apply_x_grok` | Session header is telemetry; sticky cache key is conv-id / prompt_cache_key |
| **A. Cache TTL / `prompt_cache_retention`** | **N/A** | Field exists on `CreateResponse` but xAI path leaves `None` | No TTL knob documented |
| **A. Reporting `cached_tokens`** | **Supported** | `cache_tracker` + pager `/cache` | `usage.input_tokens_details.cached_tokens` |
| **A. Compaction vs warm prefix** | **Partial** | Local summary rewrite is an explicit cold prefix (`prune_for_fresh_input` only then). No xAI remote compact item to preserve server-side prefix. | Remote compact produces opaque `compaction` item that **is** the new prefix |
| **B. Client function tools** | **Supported** | JSON `ToolSpec`; parallel default; `tool_choice`; 1000 cap is provider-side | Function calling guide |
| **B. Hosted web_search** | **Partial** | Declared; domain filters only | Also image search/understanding + `user_location` |
| **B. Hosted x_search** | **Partial** | Declared; date bounds only; dialect-scoped | Handles, image/video understanding, fetch counts |
| **B. Hosted code_interpreter** | **Missing** (stream latent) | Stream handles `ResponseCodeInterpreterCall*`; `HostedTool` has no variant; builder never sends `{"type":"code_interpreter"}` | Documented built-in |
| **B. Hosted file_search / collections** | **Missing** | No variant / no wire | `file_search` / `collections_search` |
| **B. Hosted image_generation** | **Missing** | Client Imagine tool instead | Responses `image_generation` tool |
| **B. Hosted remote MCP** | **Missing** | Local MCP only | `type: mcp` |
| **B. Native tool_search / deferred tools** | **Missing** | Client BM25 `tool_index.rs` only; no `{"type":"tool_search"}` / `defer_loading` | Not in official guides; name reserved (third-party 400) |
| **B. Strict schemas** | **Supported** (implicit) | Structured output `strict: true`; tool params as JSON schema | Tool args always strict |
| **B. Streaming tool-call deltas** | **Partial** | xAI Responses may send `stream_tool_calls: true` (xAI-only flag). Docs say function calls arrive **whole** on the Chat/SDK path. Codex/DeepSeek/Meta stream deltas without the flag. | Function-calling: “returned in whole in a single chunk” |
| **B. Tool result caps vs cache** | **Supported** | Hot path does not trim; compaction/model-swap only | Prefix must stay byte-identical |
| **C. Live `/models`** | **Supported** | `fetch_models_blocking` + cache + `default_models.json` fallback | REST Models |
| **C. Embedded catalog freshness** | **Partial** | Default `grok-4.6` Responses 500k; **no `grok-4.7`**. `grok-4.5` has `supports_backend_search: false`. Live catalog can replace. | Flagship is `grok-4.7` |
| **C. Context / max output** | **Partial** | Catalog `context_window`; `max_output_tokens` from config (not always 128k default) | 500k context; 128k default max output; grok-4.7 “no text output limit” |
| **C. Image input** | **Supported** | Multimodal items; strip if model text-only | Image understanding |
| **C. PDF / audio / video input** | **Partial / N/A** | Files/attachments exist as product tools; not xAI `attachment_search` hosted tool. Voice is a separate xAI API, not the agent turn. | Files, Voice, Video APIs |
| **C. Image generation** | **Partial** | Client Imagine HTTP (`ImageGenerationProvider::Grok`) | Hosted Responses tool **and** Image API |
| **C. Reasoning efforts** | **Partial** | Catalog menus; `reasoning.effort` on Responses. grok-4.7 always-on encrypted reasoning is handled via `include`. grok-4.3 `none` and 4.20-multi-agent semantics depend on live catalog. | Per-model effort tables |
| **C. Structured output** | **Supported** | `json_schema` → `text.format` json_schema strict | Structured outputs |
| **C. Streaming + reasoning deltas** | **Supported** | `response.reasoning_summary_text.delta` / `reasoning_text.delta` | Reasoning streaming |
| **C. Service tiers** | **Partial** | `ConversationRequest.service_tier` forwarded on Responses | `default` / `priority` (+ Chat `fast`) |
| **C. Default / coding model** | **Partial** | Embedded default `grok-4.6`; live catalog may differ | Docs: use `grok-4.7` for code and chat |
| **D. Local summary compaction** | **Supported** | Grok Build two-pass / `/compact` | Complementary, not a substitute for remote compact |
| **D. Provider remote compact** | **Missing** | `compact_codex_conversation` Codex-gated | `POST /v1/responses/compact` |
| **D. Opaque history items** | **Partial** | Encrypted reasoning items replayed on xAI Responses; compaction `encrypted_content` type unused for xAI | Reasoning + compaction blobs are xAI-only |
| **D. Cross-provider plaintext fallback** | **Supported** | Dialect projection; `ever_used_codex` export boundary; memory capture strips `encrypted_content` | Do not send foreign ciphertext |
| **D. Auxiliary summarizer routing** | **Partial** | Side calls can inherit parent tools/effort via `parent_cached_request`; recap/dream often new conv-ids | Must not inherit wrong credentials (invariant already) |
| **E. Credential store / 401 refresh / logout** | **Supported** | `auth.json` session + `xai::api_key`; OIDC refresh; `/login` `/logout` | Bearer key |
| **E. FIFO live mutation / fail-closed** | **Supported** | Shell live-switch (shared, not xAI-specific) | n/a |
| **E. Export boundary** | **Supported** | xAI **allows** xAI services; other profiles deny | n/a |
| **E. Hosted-search source / image routing** | **Supported** | Native search from profile; Imagine vs Codex Images explicit | n/a |
| **F. Chat Completions** | **Partial** | First-class backend; vendor deprecated; no encrypted reasoning | Legacy |
| **F. Responses (`Xai` dialect)** | **Supported** | Default for grok-4.5/4.6; `store:false`; full input replay | Primary API |
| **F. Messages** | **Partial** (profile yes, public API no) | Profile `messages: true` | Not on docs.x.ai |
| **F. SSE unknown-event policy** | **Supported** (strict) | xAI does not ignore unknown `response.*` | Forward-compat swallow is Codex-opt-in |
| **F. Request sanitization** | **Supported** | xAI sends xAI fields; other adapters strip `x-grok-*` | Do not send x-grok to other hosts |
| **F. Code Mode FunctionEnvelope** | **Supported** | `exec` `{source}` JSON function + `wait` | Open Grok contract, not an xAI public tool |

---

## 5. Gaps and issues

### P0

1. **Chat Completions cannot carry encrypted reasoning for current Grok reasoning models.**  
   - **Current:** `ProviderProfile::XAI` still enables Chat Completions. Catalog rows and `[model.*]` can select `api_backend = chat_completions`. Chat Completions has no encrypted-reasoning field; multi-turn and tool loops **discard thinking**.  
   - **Documented:** Chat Completions is deprecated; “results understate what Grok reasoning models can do”; new capabilities are Responses-first.  
   - **Direction:** Treat xAI reasoning models as Responses-only. Fail-closed (or auto-remap with a user-visible warning) if a grok-4.3+ / grok-4.5+ / grok-4.6 / grok-4.7 catalog row is Chat Completions. Keep Chat Completions only for explicitly legacy non-reasoning ids if the live catalog still has them.  
   - **Files:** `xai-grok-models/default_models.json` (already Responses for 4.5/4.6), `shell/src/agent/models.rs` (live catalog ingest), `sampling-types` profile comments, session rebuild validation. Glue: coordinating lead if a shared `ProviderProfile` flag is added (`requires_responses_for_reasoning`).

### P1

2. **No xAI `prompt_cache_key` on the Responses body; fork affinity unused.**  
   - **Current:** Sticky routing is `x-grok-conv-id = session_id`. `prompt_cache_key` stays `None`. Verbatim same-model forks persist `cache_affinity_id` but xAI still sends the **child** conv-id, so the warmed parent prefix is not targeted. Persistence comments still say “x-grok-session-id fallback”.  
   - **Documented:** Set `prompt_cache_key` (preferred) or `x-grok-conv-id`; reuse one key per conversation; body key wins.  
   - **Direction:** `XaiProvider::prompt_cache_key` should return the affinity id (same as Codex, still credential-free). Also set `x-grok-conv-id` from `cache_affinity_id` when present so Chat Completions (no body key) stays sticky. Do **not** send `prompt_cache_key` to non-xAI / non-Codex dialects.  
   - **Files:** `sampler/src/provider.rs` (`prompt_cache_key` default for `ResponsesDialect::Xai`), `client.rs` `apply_response_defaults` (already consumes the adapter), `turn.rs` conv-id vs affinity, `persistence.rs` comment. Tests: `prompt_cache_and_event_policy_follow_provider_profile`, `test_actor` xAI Responses body.

3. **xAI remote context compaction is implemented only for Codex.**  
   - **Current:** Local Grok Build summary compaction. `compact_codex_conversation` returns InvalidConfiguration for xAI.  
   - **Documented:** `POST /v1/responses/compact` returns a `type: compaction` opaque item; recommended for long agent loops.  
   - **Direction:** Shared `SamplingClient::compact_responses_conversation` gated by dialect ∈ {Codex, Xai} with **separate** item types (do not replay Codex compact blobs on xAI or vice versa). Prefer remote compact for xAI Responses when the window is large but still in-context; keep local summary as fallback.  
   - **Files:** `sampler/src/client.rs`, `shell/src/session/compaction.rs`, `sampling-types` compact item enum if xAI’s `compaction` shape differs from Codex V2. Glue: lead owns a dialect-neutral compact hook on `ProviderAdapter`.

4. **Hosted `code_interpreter` is not declared.**  
   - **Current:** Stream already surfaces `code_interpreter` backend events; `HostedTool` cannot represent the tool; builder never sends it. Open Grok uses **client** bash/code tools instead.  
   - **Documented:** Built-in `{"type":"code_interpreter"}` (SDK `code_execution`).  
   - **Direction:** Add `HostedTool::CodeInterpreter` (xAI dialect only). Default **off** (client sandbox remains the product code tool); optional Settings/toolset flag to enable server-side Python. Parse `code_interpreter_call` items already in `stream/responses.rs`.  
   - **Files:** `conversation.rs` `HostedTool`, `extra_tool_entries`, `tool_surface.rs`, `agent/builder.rs`, stream tests.

5. **Hosted Collections `file_search` is absent.**  
   - **Current:** No vector-store / collection ids in the agent tool surface.  
   - **Documented:** `{"type":"file_search","vector_store_ids":[...]}`.  
   - **Direction:** Optional `[toolset.collections]` list of collection ids → `HostedTool::FileSearch`. Skip if empty. Do not invent IDs.  
   - **Files:** `HostedTool`, config, builder.

6. **Hosted Responses `image_generation` tool is absent** (client Imagine API is a different path).  
   - **Current:** `image_gen` HTTP tool with xAI Imagine credentials.  
   - **Documented:** Conversational `{"type":"image_generation"}` with generate/edit chaining and `image_generation_call` output items.  
   - **Direction:** Separate workstream. Do not replace the client Imagine tool in this wave without UI for `image_generation_call` blobs. Track as P1 capability, implement after compact/cache.  
   - **Files:** `HostedTool`, stream `image_generation_call`, pager rendering.

7. **Hosted remote MCP (`type: mcp`) is absent.**  
   - **Current:** Local MCP servers in-process.  
   - **Documented:** Server-side MCP with `server_url` / `server_label`.  
   - **Direction:** Do **not** silently proxy user MCP configs to xAI (credentials would leave the machine). If added, it must be an explicit opt-in hosted-MCP list, never the local MCP allowlist.  
   - **Files:** new config surface; `HostedTool::Mcp`.

8. **Native tool-search / deferred tool loading is absent.**  
   - **Current:** Full client tool list every turn; BM25 `tool_index` is local. Sending a **function** named `tool_search` may 400.  
   - **Documented:** No official guide. Name is reserved.  
   - **Direction:** (a) Never emit a client function named `tool_search` / `tool_describe` on xAI. (b) Probe `{"type":"tool_search"}` against a dedicated test key before productizing; if 400/ignored, keep Missing. (c) If it works, add `HostedTool::ToolSearch` + `defer_loading` on large MCP/function catalogs — shared field, no-op on other providers.  
   - **Files:** tool name denylist in `tool_surface.rs`; optional `HostedTool`.

9. **Embedded catalog lags grok-4.7; grok-4.5 hosted search off.**  
   - **Current:** `default_models.json` default `grok-4.6`; no `grok-4.7`; `grok-4.5.supports_backend_search = false`.  
   - **Documented:** Flagship `grok-4.7` with web/X/code tools.  
   - **Direction:** After live `/v1/models` confirmation, add `grok-4.7` fallback row (Responses, backend search, efforts low/medium/high/xhigh, default high, 500k). Revisit grok-4.5 search flag against live metadata — do not infer from slug.  
   - **Files:** `xai-grok-models/default_models.json` (this slice may own it in a later wave).

10. **Web/X search option coverage is incomplete.**  
    - **Current:** domains + X dates only.  
    - **Documented:** image search/understanding, user_location, X handle filters, X video understanding.  
    - **Direction:** Extend `WebSearchOptions` / `XSearchOptions` with the documented fields (compile-fail destructure already used). Config `[toolset.web_search]` / `[toolset.x_search]`.  
    - **Files:** `tool_overrides.rs`, config resolve, tests.

### P2

11. **Sampling / timeout defaults vs vendor best practices.** Docs: temperature 0.7, top_p 0.95, client timeout ≥ 900s. Open Grok uses config/catalog defaults and a lower idle timeout (tests show 600s). Long grok-4.7 `xhigh` turns can idle-out.  
12. **Local compaction destroys the warm prefix** (expected) without offering xAI remote compact as the cache-preserving alternative (see P1-3).  
13. **`parallel_tool_calls` omitted** (API default true). Fine unless we need to force false.  
14. **WebSocket Responses mode** for long agent loops is undocumented in Open Grok.  
15. **Deferred Chat Completions** (`deferred: true`) unused — N/A for the interactive agent; do not pollute Responses with it.  
16. **REST reference stale** (“only functions and web search”) — product should follow guides, not the short REST blurb.

### P3

17. Profile `messages: true` for xAI vs no public Messages API — keep for cli-chat-proxy catalog rows; never send Anthropic headers to `api.x.ai` unless the **model metadata** backend is Messages.  
18. `grok-4.7` Fast is not a public API id — do not add it to the public catalog.  
19. Presence/frequency penalty / `stop` on reasoning models: Chat Completions 400s; Responses ignores. xAI adapter currently does not strip them on Chat — **staleness risk** if a Chat Completions reasoning row exists (ties to P0-1).

---

## 6. Cache strategy recommendation

xAI caching is **automatic prefix matching** plus **sticky routing**. There are no explicit breakpoints.

**Send on every xAI Chat and Responses request:**

1. **`prompt_cache_key`** (Responses body) = `cache_affinity_id` (session id, or inherited fork id).  
2. **`x-grok-conv-id`** = the same string (Chat Completions has no body key; Responses: body wins if both present — sending both identically is safe).  
3. Keep **`store: false`** and **`include: ["reasoning.encrypted_content"]`** (already in `apply_response_defaults`). Replay **entire** `output` arrays including `reasoning` items; never flatten to `output_text`.  
4. Append-only history. Do not prune, reorder, or inject mid-prefix on the hot path (already true). Put static system + tool defs first.  
5. Measure: `usage.input_tokens_details.cached_tokens` via existing `CacheTracker` / `/cache`. Expect cached tokens to grow each turn; 0 after turn 1 with an intact prefix ⇒ sticky-key or reasoning-drop bug.

**Do not** send `x-grok-*` or xAI cache keys to Codex, Custom, or any `StandardHeadersOnly` profile.

---

## 7. Tool strategy recommendation

| Layer | Use |
| --- | --- |
| Client JSON functions | Default Grok Build pack (bash, edit, grep, …). Code Mode `exec`/`wait` as FunctionEnvelope on xAI Responses. |
| Hosted `web_search` / `x_search` | Keep as the native search surface when `ProviderProfile.native_web_search` and catalog `supports_backend_search`. Extend option structs. |
| Hosted `code_interpreter` | Opt-in; do not replace client bash. |
| Hosted `file_search` | Opt-in when the user configured collection ids. |
| Hosted `image_generation` / `mcp` | Later; keep client Imagine + local MCP. Never upload local MCP auth to xAI by default. |
| Native `tool_search` | Probe first; meanwhile **deny-list** the function name `tool_search` on xAI. |
| Client BM25 `tool_index` | Keep as local UX; it is not the vendor deferred-tools API. |

---

## 8. Catalog / capability recommendation

- Live `GET /v1/models` remains authoritative.  
- Offline fallback: add **`grok-4.7`** (Responses, 500k, backend search, efforts `low`/`medium`/`high`/`xhigh`, default `high`) once confirmed in a live payload; keep `grok-4.6` until then.  
- Default coding model: follow live `default` then docs (`grok-4.7`). Do not hard-code Fast (not public).  
- Reasoning menus from catalog `reasoning_efforts`, not slugs.  
- `supports_backend_search` from metadata, not “looks like grok-*”. Re-check grok-4.5’s `false` against live.  
- Modality: text+image in for current Grok text models; strip images for text-only ids.  
- Service tier: keep forwarding `priority` / `fast` when the catalog exposes them.

---

## 9. Compaction recommendation

| Mode | xAI action |
| --- | --- |
| In-context, growing cost | Prefer **`POST /v1/responses/compact`** once implemented; pass `output[0]` (`type: compaction`) as the new head; append new user turns after it; keep `prompt_cache_key`. |
| Over-limit | Remote compact **cannot** rescue; trim tool outputs then local summary (existing Grok Build path). |
| Opaque items | xAI `compaction.encrypted_content` and `reasoning.encrypted_content` are **xAI-only**. Never replay on Codex/Custom. Cross-provider switch → plaintext fallback (existing). |
| Auxiliary summarizer | Existing strip of reasoning + backend tool payloads before a possibly different route. Do not send compact blobs to a non-xAI summarizer. |

Until remote compact lands, local summary remains correct but is a **guaranteed cache break** at the compact boundary.

---

## 10. Non-goals / do-not-copy

- Do not send `x-grok-*`, doom-loop headers, or xAI session tokens to Codex, Custom, or any denying profile.  
- Do not infer xAI from `grok-*` slugs on other providers (OpenRouter, Fireworks, …).  
- Do not copy Codex `prompt_cache_key` + `session-id`/`thread-id` headers onto xAI (different contract).  
- Do not copy Codex Remote Compaction V2 streaming/`x-codex-beta-features` onto xAI; xAI compact is unary `POST /v1/responses/compact` with a `compaction` item.  
- Do not enable hosted remote MCP with local MCP credentials.  
- Do not add `grok-4.7` Fast to the public catalog.  
- Do not fall back to `~/.grok`.  
- Do not treat Code Mode `exec`/`wait` as user-visible tool cards.  
- Do not use Chat Completions `deferred: true` on Responses.  
- `ever_used_codex` field name stays frozen; xAI sessions **allow** xAI services and must not close that boundary.
