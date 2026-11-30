# Kimi Platform (Moonshot) — provider parity research

**Slice:** `slice-03-kimi-plat`  
**Date:** 2026-11-30  
**Scope of this file:** Moonshot **Kimi Platform** only (`api.moonshot.ai` / `api.moonshot.cn`).  
**Do not mix** with Kimi Code (`api.kimi.com/coding/v1`, `kimi_code::api_key`, slugs `k3` / `k3-256k` / `kimi-for-coding*`).

---

## 1. Scope

| Axis | Value |
| --- | --- |
| Identity | `ModelProvider::Kimi` (serde aliases `moonshot`, `moonshot_ai`) |
| Service partition | `KimiApiEndpoint::Platform` (`[models].kimi_endpoint = "platform"`) |
| Profile | `ProviderProfile::KIMI` |
| Backends (code today) | Chat Completions **only** (`responses: None`, `messages: false`) |
| Dialect | none (`hosted_tool_dialect: None`) |
| Code Mode | `CodeModeTransport::Unsupported` |
| Hosted tools | none — client JSON-schema function tools |
| Native web search | `false` (optional Perplexity client fallback; Settings default can also pick xAI **client** search) |
| Private metadata | `RequestMetadataPolicy::StandardHeadersOnly` (no `x-grok-*`) |
| Session auth | `BuiltInSessionAuthKind::ApiKeyOnly` |
| xAI services | `XaiServicePolicy::Denied` (closes monotonic export boundary; field name still `ever_used_codex`) |
| Auth store | `$OPENGROK_HOME/auth.json` scope **`kimi::api_key`** |
| Env key | `MOONSHOT_API_KEY` (`KIMI_PLATFORM_API_KEY_ENV`) |
| Default base URL | `https://api.moonshot.ai/v1` |
| Trusted Platform hosts | `https://api.moonshot.ai` and `https://api.moonshot.cn` (HTTPS only) |
| Override | `OPENGROK_KIMI_API_BASE_URL` (shared env with Code; host classifier rebinds the service) |
| Embedded catalog | `kimi-k3` only (1_048_576 context, Chat Completions, `tool_mode = direct`) |
| Live catalog | `GET {base}/models` Bearer; authoritative replace of the **Kimi partition for the selected service** |
| Isolation invariant | Platform keys, catalogs, and trusted hosts **must not** authenticate or populate Code (`kimi_code::api_key`, `api.kimi.com/coding/v1`) |

Public docs (2026, fetched 2026-11-30):

- International console/docs: `https://platform.kimi.ai/docs` (historical `https://platform.moonshot.ai/docs` redirects here).
- China console/docs: `https://platform.kimi.com/docs` (historical `https://platform.moonshot.cn/docs` redirects here).
- International inference: `https://api.moonshot.ai/v1`.
- China inference: `https://api.moonshot.cn/v1`.
- List-models warning: keys from `platform.kimi.ai` and `platform.kimi.com` **are not interchangeable**.

---

## 2. Code map

### Identity and profile

- `crates/codegen/xai-grok-sampling-types/src/types.rs`
  - `ModelProvider::Kimi`
  - `ProviderProfile::KIMI` — Chat Completions only, Code Mode Unsupported, no hosted dialect, `native_web_search: false`, `ApiKeyOnly`, `Denied`
- One sampler adapter for **both** Platform and Code: `KimiProvider` in `crates/codegen/xai-grok-sampler/src/provider.rs` (`PROVIDER_REGISTRY[2]`). Adapter is credential-free. Service isolation is **not** in the adapter; it lives in shell catalog/auth.

### Adapter behavior (`KimiProvider::sanitize_chat_request`)

Strips `temperature`, `top_p`, `frequency_penalty`, `presence_penalty`, `service_tier`. Comment mentions “coding models”; Moonshot’s **K3 series** (Platform) also fixes those fields and **400s** if they are sent (`https://platform.kimi.ai/docs/api/models-overview`). Does **not** strip per-message `model_id` (Fireworks does). Does **not** inject `thinking` (Z AI does). Forwards top-level `reasoning_effort` when the catalog gates it on.

Covered by:

- `kimi_omits_sampling_parameters_owned_by_the_model` (`provider.rs` tests)
- `kimi_chat_completions_request_uses_function_tools_and_omits_xai_headers` in `crates/codegen/xai-grok-sampler/tests/test_actor.rs` (asserts `reasoning_effort = "max"`, no temperature/top_p, Bearer, no `x-grok-*`, `tools[].type = function`)

### Catalog and endpoints

- `crates/codegen/xai-grok-shell/src/kimi_models.rs`
  - `KimiApiEndpoint::{Platform, Code}`
  - `KIMI_PLATFORM_API_BASE_URL`, `KIMI_PLATFORM_API_KEY_ENV`
  - `endpoint_for_base_url` / `is_trusted_api_base_url`
  - `is_code_model_slug` — Platform slug `kimi-k3` is **not** a Code slug
  - `KimiModelsClient::query` → `GET {base}/models` with Bearer; 10s timeout; redacts keys in error excerpts
  - `convert_model` — Chat Completions, `ToolMode::Direct`, `context_length` or fallback **256_000**, **forces** `supports_reasoning_effort = false` and clears the effort menu (donor metadata from the embedded row restores it **only on exact catalog key match**)
  - Wire fields parsed: `id`, `context_length`, `supports_reasoning`. **Ignored:** `supports_image_in`, `supports_video_in` (documented on List Models)
- `crates/codegen/xai-grok-models/default_models.json` — Platform row `kimi-k3`
- `crates/codegen/xai-grok-shell/src/agent/config.rs`
  - `default_models()` drops Kimi rows whose embedded `base_url` is not the selected endpoint
  - `merge_remote_provider_partition(..., ModelProvider::Kimi, kimi_authoritative)` — live non-empty catalog **replaces only the Kimi partition** (`authoritative_kimi_catalog_replaces_only_kimi_partition`)
  - Same-key donor copies reasoning menu from embedded `kimi-k3` (`live_kimi_k3_inherits_only_same_provider_execution_metadata`)
- `crates/codegen/xai-grok-shell/src/agent/models.rs` — `KimiModelsClient`, `refresh_kimi_models`, `apply_kimi_endpoint`, credential-fingerprint match before applying a live catalog

### Auth

- `crates/codegen/xai-grok-shell/src/auth/storage.rs`
  - `kimi_api_key_scope(Platform) → "kimi::api_key"` (historical; existing users migrate without re-entry)
  - `kimi_api_key_scope(Code) → "kimi_code::api_key"`
  - `read_kimi_api_key` / `store_kimi_api_key` / `clear_kimi_api_key`
  - Stored Platform key is sent **only** when `endpoint_for_base_url(base_url) == Some(Platform)`; env `MOONSHOT_API_KEY` is explicit process-level BYOK and may follow `OPENGROK_KIMI_API_BASE_URL`
- Tests: `kimi_platform_migrates_existing_scope_and_code_is_fully_isolated`, `stored_keys_are_isolated_by_service_and_never_leave_owned_hosts`
- 401: API-key providers never inherit xAI session refresh (`turn_auth_refresh_route` for `ModelProvider::Kimi` → `ConfigApiKey` in `auth_error_no_retry_tests.rs`). Sampler does not retry 401.

### Login / Settings

- Pager `kimi_api_endpoint` enum (`platform` / `code`) — `crates/codegen/xai-grok-pager/src/settings/defs.rs`
- Secret `kimi_api_key` = Platform; `kimi_code_api_key` = Code
- `/login kimi` → `Action::OpenKimiApiKeyEditor` then service selector (`advance_kimi_provider_login_to_secret("platform"|"code")`)
- Slash aliases: `kimi`, `moonshot` (`slash/commands/login.rs`)

### Tools, search, Code Mode, export

- `WebSearchSourceTarget::KimiPlatform` independent of `KimiCode` (`tools/config.rs`)
- Default source for Platform is **xAI client search**, with legacy Perplexity alias when `[toolset.perplexity_web_search].enabled` and a Perplexity key exist
- `EffectiveToolSurface` rejects Code Mode on Chat Completions (`code_mode_fails_closed_without_responses_transport`)
- Export boundary: `boundary.observe(ModelProvider::Kimi)` is true (`session/persistence.rs`)
- Subagent spawn rebinds live Platform/Code credentials (`refresh_kimi_sampling_config_for_spawn`)

### Neutral conversation / cache telemetry

- `ChatCompletionRequest` has **no** `prompt_cache_options`
- `PromptTokensDetails` has `cached_tokens` only — **no** `cache_write_tokens`
- `TokenUsage::from(Usage)` sets `cached_prompt_tokens` from `cached_tokens` and **always** `cache_creation_prompt_tokens = 0`
- Chat Completions stream already sends `stream_options.include_usage = true` (`sampler/src/client.rs`) — required by Moonshot for the final-chunk cache breakdown
- `ChatContentBlock` is `text` | `image_url` only — **no** `video_url`
- `ChatRequestMessage` has `reasoning_content` (replayed) but **no** per-message `tools` (dynamic tool loading)

### Tests to treat as Platform contract

| Crate | Filter / test |
| --- | --- |
| `xai-grok-shell` | `kimi_models::tests::*` (trusted hosts, conversion, isolation, live query) |
| `xai-grok-shell` | `embedded_kimi_model_uses_chat_and_provider_owned_credentials` |
| `xai-grok-shell` | `xai_prefetch_cannot_publish_or_replace_kimi_models` |
| `xai-grok-shell` | `authoritative_kimi_catalog_replaces_only_kimi_partition` |
| `xai-grok-shell` | `live_kimi_k3_inherits_only_same_provider_execution_metadata` |
| `xai-grok-shell` | `kimi_endpoint_switch_rebuilds_only_the_selected_partition` |
| `xai-grok-shell` | `kimi_platform_migrates_existing_scope_and_code_is_fully_isolated` |
| `xai-grok-sampler` | `kimi_omits_sampling_parameters_owned_by_the_model` |
| `xai-grok-sampler --test test_actor` | `kimi_chat_completions_request_uses_function_tools_and_omits_xai_headers` |
| `xai-grok-pager` | login picker / `kimi_api_key` secure-save tests |

---

## 3. Public contract (2026)

Canonical index: `https://platform.kimi.ai/docs/llms.txt`. China mirror uses `api.moonshot.cn` and `MOONSHOT_API_KEY` against `https://platform.kimi.com`.

### Identity, hosts, protocols

- API overview — `https://platform.kimi.ai/docs/api/overview`
  - Chat Completions: `https://api.moonshot.ai/v1` + `/chat/completions`, Bearer `MOONSHOT_API_KEY`
  - Responses: `https://api.moonshot.ai/v1` + `/responses`
  - Anthropic Messages: `https://api.moonshot.ai/anthropic` + `/messages` (`x-api-key` / Anthropic SDK `base_url`)
  - `GET /v1/models`, files, batches, token estimate, balance
  - Standalone tools: `POST /v1/tools/search`, `/v1/tools/search_pro`, `/v1/tools/fetch`
- China quickstart — `https://platform.moonshot.cn/docs` (now `platform.kimi.com`): same models, `base_url = https://api.moonshot.cn/v1`

### Models

- Model list — `https://platform.kimi.ai/docs/models`
  - **Current multimodal:** `kimi-k3.1-pro` (flagship), `kimi-k3.1-pro-highspeed` (~2–3×), `kimi-k3` (previous flagship). All 1M context, native vision.
  - **Deprecated / new-user-blocked:** `kimi-k2.7-code`, `kimi-k2.7-code-highspeed`, `kimi-k2.6` (late-December 2026), plus moonshot-v1 / kimi-k2 / kimi-latest / thinking-preview
- List Models wire — `https://platform.kimi.ai/docs/api/list-models`
  - `id`, `context_length`, `supports_image_in`, `supports_video_in`, `supports_reasoning`
- Parameter reference — `https://platform.kimi.ai/docs/api/models-overview`
  - K3 series (`kimi-k3`, `kimi-k3.1-pro`, `kimi-k3.1-pro-highspeed`): 1M context; **`thinking` not supported**; `reasoning_effort` = `low` / `high` / `max` (default **`max`**); `tool_choice` `auto` / `none` / `required`; `temperature` fixed `1.0`, `top_p` fixed `0.95`, penalties fixed `0`, `n` fixed `1` — **do not send** (other values → `invalid_request_error`)
  - Switching `reasoning_effort` **invalidates prefix-cache hits** — pin effort for the session
- K3.1 Pro quickstart — `https://platform.kimi.ai/docs/guide/kimi-k3-1-pro-quickstart` (paywall: unlocked after ≥ $1 top-up)
- K3 quickstart — `https://platform.kimi.ai/docs/guide/kimi-k3-quickstart`

### Caching

- Context caching guide — `https://platform.kimi.ai/docs/guide/context-caching`
  - **Automatic implicit prefix cache** for `kimi-k3.1-pro`, `kimi-k3.1-pro-highspeed`, `kimi-k3`
  - Chat Completions / Responses: `prompt_cache_options: { "mode": "implicit", "ttl": "5m"|"1h" }`; omit → **5m write enabled by default**
  - Messages: **top-level** `cache_control: { "type": "ephemeral", "ttl": "5m"|"1h" }`; markers **inside** `messages` are ignored
  - **Explicit breakpoints are not supported** — `prompt_cache_breakpoint` in content → **HTTP 400**
  - Org-isolated; 5m and 1h are **separate** caches; no manual clear; hit renews original TTL
  - Block-sized: partial block = miss
  - Usage: Chat `usage.prompt_tokens_details.{cached_tokens, cache_write_tokens}`; Responses `input_tokens_details.*`; Messages `cache_read_input_tokens` / `cache_creation_input_tokens`
  - Streaming Chat: full breakdown only on the **final** chunk with `stream_options.include_usage=true`
  - Headers: `Msh-Usage-Cache-Write-Tokens-5m` / `Msh-Usage-Cache-Write-Tokens-1h`
- Legacy `POST /v1/caching` + `X-Msh-Context-Cache` / `role=cache` (`moonshot-ai.gitbook.io`) applies to **deprecated** `moonshot-v1` models. Not the K3 contract.

### Tools

- Chat tool use — `https://platform.kimi.ai/docs/api/chat` and `https://platform.kimi.ai/docs/guide/use-kimi-api-to-complete-tool-calls`
  - OpenAI `tools[].type=function` + JSON Schema; `finish_reason=tool_calls`; replay full assistant message including `reasoning_content` + `tool_calls`; `role=tool` + matching `tool_call_id`
  - Parallel calls supported (array of `tool_calls`)
- Tool choice — `https://platform.kimi.ai/docs/guide/use-tool-choice`: `auto` / `none` / `required` / `{type:function,function:{name}}`. Forcing a **named** function is **incompatible with thinking** (400). `tool_choice` changes **do not** bust prefix cache.
- Dynamic tool loading — `https://platform.kimi.ai/docs/guide/use-dynamic-tool-loading`
  - Inject complete tool defs via a `system` message with a `tools` field (no `content`)
  - Append-only to preserve prefix cache; no dedicated `tool_search` API — implement search as a client function then inject
- K3 tool-calling best practices — `https://platform.kimi.ai/docs/guide/kimi-k3-tool-calling-best-practice` (`search_tools` + first-turn `tool_choice=required` + dynamic inject + pinned effort)
- Official tools (Formula) — `https://platform.kimi.ai/docs/guide/use-official-tools`
  - Not a hosted-tool dialect on Chat Completions. Client flow: `GET /v1/formulas/{uri}/tools` → Chat Completions `tools` → `POST /v1/formulas/{uri}/fibers` → tool result
  - URIs: `moonshot/web-search:latest`, `convert`, `rethink`, `random-choice`, `mew`, `memory`, `excel`, `date`, `base64`, `fetch`
  - `web-search` billed per call; some outputs are `encrypted_output` (opaque to replay, org-local)
- Responses tools — `https://platform.kimi.ai/docs/api/responses`
  - `function`, `namespace`, `custom` (`apply_patch` only), **server-side `web_search`**
- Standalone search/fetch — `/v1/tools/search`, `/search_pro`, `/fetch` (not in-band hosted tools)

### Thinking / vision / structured output / streaming

- Thinking — `https://platform.kimi.ai/docs/guide/use-thinking-models`, `https://platform.kimi.ai/docs/guide/use-reasoning-effort`
  - K3 always thinks + **Preserved Thinking**; do **not** send `thinking`
  - Stream: `delta.reasoning_content` before `delta.content`; tokens count against `max_tokens`; recommend `max_tokens >= 16000` and streaming
- Vision — `https://platform.kimi.ai/docs/guide/use-kimi-vision-model`, Chat Completions content blocks
  - `image_url` and **`video_url`** as objects or URL strings; `data:` base64 or `ms://<file_id>`
- JSON Mode / Structured Output — `https://platform.kimi.ai/docs/guide/use-json-mode-feature-of-kimi-api`, `https://platform.kimi.ai/docs/guide/response_format`
  - `response_format.type = json_object | json_schema`; K3 supports MFJS including `anyOf` / `oneOf` / `$ref` / `additionalProperties: true`
  - Parse `message.content` only, not `reasoning_content`
- Features overview — `https://platform.kimi.ai/docs/features` (Partial Mode, files Q&A, Batch, ZDR enterprise)

### Compaction

- API is **stateless**. No remote compact endpoint. Docs tell clients to keep recent turns or compress locally (`https://platform.kimi.ai/docs/guide/engage-in-multi-turn-conversations-using-kimi-api`).
- Preserved Thinking: dropping historical `reasoning_content` is a quality/cache miss, not a protocol error.

---

## 4. Capability matrix

Legend: **Supported** = Open Grok implements what the vendor documents. **Partial** = some of the contract. **Missing** = vendor has it, we do not. **N/A** = vendor has no API.

| Axis | Score | Code evidence | Doc evidence |
| --- | --- | --- | --- |
| **A. Implicit prefix cache** | **Partial** | Stable system+tools prefix via ordinary Chat history; no TTL control; compaction can rewrite the prefix | Automatic for K3; omit `prompt_cache_options` → 5m write |
| **A. Explicit `cache_control` breakpoints** | **N/A** (Chat) / **Missing** (Messages) | Nothing sent. Correct for Chat: vendor **400s** `prompt_cache_breakpoint` | Chat/Responses: no breakpoints. Messages: top-level `cache_control` only |
| **A. Automatic provider-side cache** | **Partial** | Relies on vendor default 5m; does not send `prompt_cache_options` | Default 5m; 1h is opt-in |
| **A. Session affinity / `prompt_cache_key`** | **N/A** | `KimiProvider::prompt_cache_key` is None; Chat mapping does not forward `prompt_cache_key` | Prefix hash, not session-id keys. Do **not** copy Codex `session-id` / `prompt_cache_key` |
| **A. Sticky routing / `x-grok-*`** | **N/A** | Headers stripped (`StandardHeadersOnly`) | No xAI sticky headers |
| **A. Cache TTL knobs** | **Missing** | No `prompt_cache_options` on `ChatCompletionRequest` | `ttl` `5m` \| `1h` |
| **A. Reporting `cached_tokens` / writes** | **Partial** | Reads `prompt_tokens_details.cached_tokens`; ignores `cache_write_tokens`; stream include_usage already on | Chat documents both read and write fields |
| **A. Compaction vs warm prefix** | **Partial** | Local summary compaction; no Platform-specific “keep prefix” policy | Prefix must stay byte-identical; effort/tool-definition edits bust cache |
| **B. Client function tools** | **Supported** | OpenAI function tools, parallel `tool_calls`, `tool_choice` auto/none/required/function; sampler test | Chat tool-calling guide |
| **B. Native / hosted / cloud tools** | **Missing** | `hosted_tool_dialect: None`; Formula unused; Responses `web_search` unused | Formula official tools; Responses server-side `web_search`; `/v1/tools/*` |
| **B. Native tool-search / deferred tools** | **Missing** | No `system` message `tools` field; no `search_tools` orchestration | Dynamic loading + client `search_tools` pattern |
| **B. Strict schemas / parallel flags** | **Partial** | Standard JSON Schema function tools; no Kimi-specific name-length policy | Function JSON Schema; unique `function.name` per request |
| **B. Streaming tool-call deltas** | **Supported** | Shared Chat Completions SSE parser | Streaming tool-call docs on Chat page |
| **B. Tool result caps vs cache prefix** | **Partial** | Generic output caps; no Platform “append tools at end” policy | Append-only dynamic tools preserve cache |
| **C. Live `/models` vs curated** | **Partial** | Live authoritative replace of Kimi partition; embedded fallback `kimi-k3` only; live converter drops vision flags and effort menus | Current models: k3.1-pro, k3.1-pro-highspeed, k3 |
| **C. Context / max output** | **Partial** | Embedded 1_048_576; live uses `context_length` else **256_000** (wrong for K3 if field omitted) | 1M for K3 series |
| **C. Multimodality** | **Partial** | Image `image_url` blocks exist; **no** `video_url`; catalog ignores `supports_image_in` / `supports_video_in` | K3 image + video; `ms://` file ids |
| **C. Reasoning efforts** | **Partial** | Embedded `kimi-k3` menu is **`max` only**; live new slugs get **no** menu (`convert_model` clears it) | `low` / `high` / `max`, default `max` |
| **C. Structured output** | **Partial** | Shared `response_format.json_schema` strict mapping | JSON Mode + Structured Output (MFJS) |
| **C. Streaming + reasoning deltas** | **Supported** | Chat SSE reads `delta.reasoning_content` | Stream thinking before content |
| **C. Service tiers / `/fast`** | **N/A** (as xAI/Codex tiers) | `service_tier` stripped | Highspeed is a **model id**, not a service_tier |
| **C. Default + coding model** | **Partial** | Offline default Platform model is `kimi-k3`; vendor flagship is `kimi-k3.1-pro` | Flagship k3.1-pro / highspeed |
| **D. Local vs remote compact** | **Supported** (local) / **N/A** (remote) | Grok Build local/summary compaction | Stateless; no remote compact |
| **D. Opaque history** | **N/A** / **Partial** | No encrypted compact carriers. Formula `encrypted_output` not used | Formula web-search may return encrypted blobs (org-local) |
| **D. Cross-provider plaintext** | **Supported** | Denied xAI exports; no Codex opaque replay onto Kimi | Do not send foreign opaque items |
| **D. Auxiliary summarizer routing** | **Partial** | Auxiliary effort helper knows Kimi `Max`; must not inherit xAI/Codex creds | Keep Platform key on auxiliary if the route is Kimi |
| **E. Credential store / env / trusted hosts** | **Supported** | `kimi::api_key`, `MOONSHOT_API_KEY`, moonshot.ai/cn hosts, stored keys fail-closed off-host | Bearer on official hosts; CN vs global keys not interchangeable |
| **E. 401 refresh / logout** | **Supported** | No OAuth refresh; 401 fail-closed; clear Platform scope leaves Code | API key only |
| **E. FIFO live mutation / subagent revoke** | **Supported** | `apply_kimi_endpoint`, catalog generation, `refresh_kimi_sampling_config_for_spawn` | Service switch must not leak the other key |
| **E. Export boundary / search / media routing** | **Partial** | Export denied. Search is **not** Moonshot-native (xAI client or Perplexity). No image/video gen on Platform | Native search is Formula/Responses/standalone |
| **F. Wire protocol** | **Partial** | Chat Completions only | Chat + Responses + Messages documented |
| **F. SSE unknown-event policy** | **Supported** (Chat) | Shared Chat Completions parser | Chat SSE |
| **F. Request sanitization** | **Supported** for K3 sampling fields | Drops temp/top_p/penalties/service_tier | K3 fixed sampling; `thinking` must stay absent |
| **F. Code Mode transport** | **N/A** (correct) | `Unsupported`; surface fails closed without Responses | No Kimi `exec`/`wait` Code Mode contract. Responses `custom.apply_patch` is **not** Open Grok Code Mode |

---

## 5. Gaps and issues

No **P0** (request-breaking / credential-crossing) defect was found on the current **Chat Completions + `kimi-k3` + `kimi::api_key`** path. Isolation tests hold. Temperature stripping matches the K3 400 contract.

### P1 — missing capability

1. **Embedded / live catalog missing the 2026 flagship Platform models**  
   - **Current:** offline Platform catalog is only `kimi-k3`. Live `/models` can add `kimi-k3.1-pro` / `kimi-k3.1-pro-highspeed`, but `convert_model` clears reasoning menus and ignores vision flags; donor restore is **exact key** `kimi-k3` only. Authoritative live lists **drop** `kimi-k3` if the account’s `/models` omits it.  
   - **Documented:** current models are k3.1-pro, k3.1-pro-highspeed, k3.  
   - **Direction:** embed all three Platform ids; map `supports_image_in` / `supports_video_in`; apply K3 effort menu by **Platform family** (`kimi-k3`, `kimi-k3.1-pro`, `kimi-k3.1-pro-highspeed`), never by Code slugs.  
   - **Files:** `default_models.json` (Platform rows only — shared file, lead coordinates vs Code slice), `kimi_models.rs::convert_model`, `agent/config.rs` donor merge.

2. **K3 reasoning menu is `max`-only (or empty on new live slugs)**  
   - **Current:** `kimi-k3` advertises a single `max` option; `sampling_config_for_model` omits `reasoning_effort` when `supports_reasoning_effort` is false.  
   - **Documented:** `low` / `high` / `max`, default `max`.  
   - **Direction:** curated Platform K3 menu `low|high|max` (default max). Do not send `thinking`. Pin effort for a session (cache).  
   - **Files:** `default_models.json` Platform row(s), `kimi_models.rs`, sampler tests.

3. **No `prompt_cache_options` (1h TTL) on Chat Completions**  
   - **Current:** vendor default 5m implicit write. Agent turns with >5 minute pauses rewrite the prefix.  
   - **Documented:** `{mode:"implicit", ttl:"5m"|"1h"}`.  
   - **Direction:** shared optional field, Kimi adapter sets ttl (recommend 1h for interactive agents). Never send `prompt_cache_key` or `prompt_cache_breakpoint`.  
   - **Files:** `sampling-types` `ChatCompletionRequest` / `ConversationRequest` (lead glue), `KimiProvider::sanitize_chat_request`.

4. **Moonshot-native search unused**  
   - **Current:** `native_web_search: false`; Platform search source defaults to **xAI client** web search, Perplexity as opt-in/legacy.  
   - **Documented:** Formula `moonshot/web-search:latest`, Responses hosted `web_search`, standalone `/v1/tools/search`.  
   - **Direction (Chat-first):** client tool that fetches Formula declarations with the **Platform** key and executes `/fibers`. Do **not** set `native_web_search: true` unless a later wave enables Moonshot Responses hosted search. Do **not** use Code credentials.  
   - **Files:** new tool under `xai-grok-tools` (lead/tools owner) + `WebSearchSource` variant or Platform-only Formula wrapper; `tools/config.rs` defaults.

5. **Dynamic tool loading / deferred tools not implemented**  
   - **Current:** all client tools go in top-level `tools` every turn (cache-stable if the list is frozen, expensive if huge).  
   - **Documented:** `system` messages with `tools`; client `search_tools` + `tool_choice=required` on turn 1.  
   - **Direction:** shared message shape for per-message `tools`, used only by Kimi adapter; keep core Open Grok tools in the top-level list (stable prefix).  
   - **Files:** `ChatRequestMessage` / conversation items (lead glue), Kimi request projection.

6. **Video input not on the wire**  
   - **Current:** `ChatContentBlock` has no `video_url`.  
   - **Documented:** K3 `video_url` (base64 or `ms://`).  
   - **Direction:** add a content-block variant; default no-op for other Chat providers (omit/reject).  
   - **Files:** `sampling-types` `ChatContentBlock` (lead glue), image/video read path.

7. **Responses and Messages backends not enabled**  
   - **Current:** `ProviderProfile::KIMI` Chat-only.  
   - **Documented:** `/v1/responses` (incl. server `web_search`, `apply_patch` custom) and `/anthropic/v1/messages`.  
   - **Direction:** **not** required to make Platform usable. If added later: new dialect that **strips** Codex `prompt_cache_key` / `prompt_cache_breakpoint` / turn-state, sends `prompt_cache_options` (Responses) or top-level `cache_control` (Messages). Do not enable Code Mode just because Responses exists.  
   - **Files:** `ProviderProfile::KIMI` backends (lead glue), new adapter hooks.

8. **Preserved Thinking vs local compaction**  
   - **Current:** local summary compaction; no guarantee that remaining K3 turns keep `reasoning_content`.  
   - **Documented:** always replay full assistant message including `reasoning_content`.  
   - **Direction:** when the active route is Platform K3, keep reasoning on retained turns; compact older **user/tool** text first; never forward Formula `encrypted_output` to another provider.  
   - **Files:** compaction host / conversation projection (lead + shell).

### P2 — cache / perf / telemetry

9. **`cache_write_tokens` dropped**  
   - `PromptTokensDetails` has no write field → `/cache` cannot show write vs hit amortization.  
   - Map `cache_write_tokens` → `TokenUsage.cache_creation_prompt_tokens` (already defined).  
   - **Files:** `types.rs` `PromptTokensDetails`, `TokenUsage::from(Usage)`.

10. **Live `context_length` fallback 256_000**  
    - Wrong for K3 if `/models` omits the field. Prefer 1_048_576 for Platform K3 family.

11. **`OPENGROK_KIMI_API_BASE_URL` is shared with Code**  
    - A coding URL silently reclassifies Platform sessions to Code. Prefer `OPENGROK_KIMI_PLATFORM_API_BASE_URL` (keep the old name as fallback).

12. **Global vs CN keys treated as one Platform family**  
    - Stored `kimi::api_key` may be sent to either `api.moonshot.ai` or `api.moonshot.cn`. Vendor: keys are not interchangeable. Document the override; fail closed if 401 + region mismatch is detected (optional later).

13. **Per-message `model_id` not stripped**  
    - Fireworks 400s on this. Moonshot docs do not mention it; strip in `KimiProvider` to match other OpenAI-compatible adapters.

### P3 — polish

14. Adapter comment still says “coding models” own sampling — update to “K3 series and coding lane”.  
15. Partial Mode / auto-reconnect / Files API / Batch / Admin API / ZDR — out of scope for the agent turn loop.  
16. Legacy `POST /v1/caching` / `role=cache` — do **not** port; moonshot-v1 is deprecated.  
17. Pager copy still describes Platform as “`kimi-k3` on Moonshot” without k3.1-pro.

---

## 6. Cache strategy recommendation

Moonshot K3 cache is **automatic implicit prefix matching**, not Codex-style `prompt_cache_key` and not Anthropic per-block breakpoints on Chat Completions.

**Send**

1. Keep a **byte-stable prefix**: system prompt, then the frozen top-level `tools` list, then history. Put the user turn and new tool results at the **end**.
2. Do **not** put clocks, random ids, or per-turn effort in the prefix.
3. Pin `reasoning_effort` for the session (changing it busts the cache).
4. Omit sampling fields (already done).
5. Add `prompt_cache_options: {"mode":"implicit","ttl":"1h"}` for interactive Open Grok sessions (human gaps often exceed 5m). Use `5m` only for tight unattended loops.
6. Keep `stream_options.include_usage=true` (already on).
7. Never send `prompt_cache_breakpoint`, `prompt_cache_key`, `X-Msh-Context-Cache`, or `role=cache` on K3 Chat Completions.

**Measure**

- Hit: `usage.prompt_tokens_details.cached_tokens` → `TokenUsage.cached_prompt_tokens` (already).
- Write: map `cache_write_tokens` → `cache_creation_prompt_tokens`; optional headers `Msh-Usage-Cache-Write-Tokens-5m|1h`.
- `/cache` should show hit / write / miss where miss = `prompt_tokens - cached - write`.
- After compaction, expect a **new** write (prefix changed); that is success, not a bug — warn if a session never reports hits on turn 2+ with an unchanged prefix.

**Do not** copy xAI `x-grok-session-id` or Codex `session-id` / `thread-id` onto Moonshot.

---

## 7. Tool strategy recommendation

**Keep (Chat Completions, now)**

- Open Grok client function tools (bash, edit, read, …) as top-level `tools` — this **is** the vendor contract.
- Replay assistant `reasoning_content` + `tool_calls` unchanged (already via `ChatRequestMessage.reasoning_content`).
- `tool_choice` auto/none/required as today. Do not force a **named** function while K3 thinking is on.

**Add (implementation wave, still Chat)**

1. Optional **Formula `web-search`** client wrapper using the **Platform** Bearer key (`GET /formulas/moonshot/web-search:latest/tools` + `POST .../fibers`). Treat `encrypted_output` as opaque tool text; never export it to xAI/Codex.
2. Optional deferred loading: core tools stay top-level (cache prefix); large MCP inventories inject via `system.tools` messages **appended** at the end.

**Do not (this provider)**

- Enable OpenAI/xAI hosted-tool dialects.
- Set `native_web_search: true` on `ProviderProfile::KIMI` until a Moonshot Responses hosted-search dialect exists.
- Mix Code membership tools/hosts.
- Treat Formula as Code Mode `exec`.
- Send Responses `web_search` on Chat Completions.

Perplexity remains a valid **opt-in client** fallback. Prefer Moonshot Formula search when a Platform key exists so Kimi sessions do not depend on xAI credentials (profile denies xAI services).

---

## 8. Catalog / capability recommendation

| Model id | Role | Context | Efforts | Vision | Backend |
| --- | --- | --- | --- | --- | --- |
| `kimi-k3.1-pro` | **Recommended default / coding** | 1_048_576 | low, high, **max** (default) | image + video | Chat Completions |
| `kimi-k3.1-pro-highspeed` | Fast twin (not a service_tier) | 1_048_576 | same | same | Chat Completions |
| `kimi-k3` | Previous flagship, keep as fallback | 1_048_576 | same | same | Chat Completions |

Policy:

- Live `GET /v1/models` stays **authoritative for availability** (account unlock / k3.1-pro top-up).
- Curated metadata (window, efforts, vision) fills gaps; live `context_length` > 0 wins.
- `supports_reasoning` on the wire means “thinks”, **not** “has an Open Grok effort menu”. Still attach the K3 menu by **Platform family**, not by that flag alone (avoid resurrecting deprecated thinking-preview).
- Do **not** embed Code slugs in the Platform partition; `is_code_model_slug("kimi-k3") == false` stays.
- Highspeed is a **separate model id**, never `service_tier`.

---

## 9. Compaction recommendation

- **Local summary compaction only.** No Moonshot remote compact.
- After compact, the new summary becomes the prefix: expect a cache **write**, then hits if the summary is reused.
- For Platform K3: retain `reasoning_content` on any **unsummarized** assistant turns (Preserved Thinking). Do not strip it in `conversation_to_chat_messages` for this provider.
- Cross-provider: plaintext summary only. Never replay Formula `encrypted_output`, Codex compact carriers, or xAI X-Search items onto Moonshot.
- Auxiliary summarizer must use an **explicit** Kimi Platform route + `MOONSHOT_API_KEY` / `kimi::api_key`, not the parent Codex/xAI resolver.

---

## 10. Non-goals / do-not-copy

- **Kimi Code:** `api.kimi.com/coding/v1`, `kimi_code::api_key`, `KIMI_CODE_API_KEY`, slugs `k3`, `k3-256k`, `kimi-for-coding*`. Different catalog, key, and often different effort defaults (Code k3 menu is low/high/max with **high** default in our embed).
- **xAI** `x-grok-*` headers, doom-loop, Imagine, native xAI search dialect.
- **Codex** OAuth, `codex-auth.json`, `prompt_cache_key`, `session-id` / `thread-id`, `x-codex-turn-state`, Remote Compaction V2, Code Mode `exec`/`wait`.
- **Legacy Moonshot** `POST /v1/caching`, `X-Msh-Context-Cache`, `role=cache`, `moonshot-v1-*`.
- Inferring Platform vs Code (or vs Fireworks `accounts/fireworks/models/kimi-k3`) from a **slug or URL alone**. Identity stays on catalog `provider` + `KimiApiEndpoint`.
- Enabling Code Mode because Moonshot Responses lists `custom.apply_patch`.
- Sharing `ever_used_codex` semantics as “Codex-only”; Kimi still closes the export boundary.
- Sending a Platform stored key to a non-trusted proxy (env-key override is the only intentional BYOK).
