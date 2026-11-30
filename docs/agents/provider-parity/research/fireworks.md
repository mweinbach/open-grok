# Fireworks AI — provider parity research

**Slice:** `slice-05-fireworks`  
**Date:** 2026-11-30  
**Docs fetched:** Exa `web_search_exa` + `web_fetch_exa` against `docs.fireworks.ai` and `fireworks.ai/models/*` (not training data).

## 1. Scope

| Axis | Value |
| --- | --- |
| Identity | `ModelProvider::Fireworks` (`as_str()` = `"fireworks"`, display = `"Fireworks AI"`) |
| Profile | `ProviderProfile::FIREWORKS` |
| Adapter | `FireworksProvider` in `xai-grok-sampler/src/provider.rs` |
| `ApiBackend` | Chat Completions only (`responses: None`, `messages: false`) |
| Responses dialect | none |
| Hosted tools | none (`hosted_tool_dialect: None`) |
| Native web search | `false` (client `web_search` may still use the xAI-backed tool when xAI is signed in; default `[toolset.web_search_source].fireworks` = `Xai`) |
| Code Mode | `CodeModeTransport::Unsupported` |
| Request metadata | `RequestMetadataPolicy::StandardHeadersOnly` (strips `x-grok-*`) |
| Session auth | `BuiltInSessionAuthKind::ApiKeyOnly` |
| Credential store | `$OPENGROK_HOME/auth.json` scope `fireworks::api_key` (`provider_api_key_scope`) |
| Env key | `FIREWORKS_API_KEY` (wins over the stored key) |
| Trusted host | `https` + host `api.fireworks.ai` only (`is_trusted_api_base_url`) |
| Default base URL | `https://api.fireworks.ai/inference/v1` (`OPENGROK_FIREWORKS_API_BASE_URL` override) |
| xAI services | `XaiServicePolicy::Denied` (monotonic `ever_used_codex` export boundary) |
| Catalog policy | Curated list of 6; live `GET {base}/models` may enrich `context_length` only |

Fireworks is an isolated OpenAI-compatible Chat Completions provider. Provider identity comes from model metadata (`info.provider`), never from a slug such as `glm-5p2` or the `api.fireworks.ai` host.

## 2. Code map

### Identity / profile

- `crates/codegen/xai-grok-sampling-types/src/types.rs`
  - `ModelProvider::Fireworks`
  - `ProviderProfile::FIREWORKS` (Chat Completions, no Responses, no Messages, no hosted dialect, Code Mode unsupported, API-key-only, xAI denied)
  - `SERVICE_TIER_FAST_REQUEST_VALUE = "priority"` (UI “Fast” serializes as Fireworks **Priority**)
- `crates/codegen/xai-grok-sampling-types/src/conversation.rs`
  - `From<ConversationRequest> for ChatCompletionRequest`: copies `reasoning_effort` / `service_tier` / tools / `response_format` JSON schema; **always sets `user: None`**; **does not emit `prompt_cache_key`** (`ApiBackend::forwards_prompt_cache_key()` is Responses-only)
  - `TokenUsage::from(Usage)` maps `prompt_tokens_details.cached_tokens`

### Adapter (credential-free)

- `FireworksProvider` / `impl ProviderAdapter for FireworksProvider`
  - `sanitize_chat_request`:
    1. `request.reasoning_effort = None` (restored later — see client)
    2. strip per-message `model_id` (Fireworks 400: “Extra inputs are not permitted”)
    3. `normalize_fireworks_schema` on every tool `function.parameters` (annotation-only nodes → unconstrained `anyOf` of JSON types; `true` schema → same)
  - `prompt_cache_key()` default: `None`
  - `apply_session_affinity_headers()` default: no-op
  - `validate_backend(Responses|Messages)`: error
- Registry: `PROVIDER_REGISTRY` entry `ModelProvider::Fireworks` → `&FIREWORKS_PROVIDER`

### HTTP client

- `crates/codegen/xai-grok-sampler/src/client.rs`
  - `apply_defaults`: captures Fireworks `reasoning_effort` **before** sanitize (`request` value else `SamplerConfig.reasoning_effort`), sanitizes, then writes it back. If `SamplerConfig.reasoning_effort` is `None`, a request-level effort is dropped (`fireworks_reasoning_requires_explicit_model_support`).
  - `FIREWORKS_MAX_CONCURRENT_REQUESTS = 2` process-wide semaphore (`fireworks_request_gate`)
  - Endpoint: `{base}/chat/completions`
- Stream: `stream/chat_completions.rs` (OpenAI chunks; last-chunk `usage`; `delta.reasoning_content`)

### Catalog / auth / session

- `crates/codegen/xai-grok-shell/src/fireworks_models.rs` — `CURATED_FIREWORKS_MODELS`, `FireworksModelsClient`, trusted-host key selection
- `crates/codegen/xai-grok-models/default_models.json` — same six ids, **without** `supports_reasoning_effort` (live curated rebuild adds it)
- `crates/codegen/xai-grok-shell/src/agent/models.rs` — `refresh_fireworks_models` / `clear_fireworks_models` / `apply_fireworks_credential_change`
- `crates/codegen/xai-grok-shell/src/agent/config.rs` — `merge_remote_provider_partition(..., ModelProvider::Fireworks, fireworks_authoritative)`
- `crates/codegen/xai-grok-shell/src/auth/storage.rs` — `read_provider_api_key` / `store_provider_api_key` / `clear_provider_api_key`
- `crates/codegen/xai-grok-shell/src/agent/mvp_agent/acp_agent.rs` — ACP ext `open-grok/fireworks/models/apply`
- `crates/codegen/xai-grok-shell/src/model_image_input.rs` — GLM-5 / Fireworks `glm-5p2` text-only; **unknown slugs default vision-capable**
- `crates/codegen/xai-grok-shell/src/session/acp_session_impl/sampler_turn.rs` — Fireworks 401 is not refreshable
- `crates/codegen/xai-grok-shell/src/tools/config.rs` — `WebSearchSourceTarget::Fireworks` default `WebSearchSource::Xai`
- Pager: `settings/defs.rs` `fireworks_api_key`; `/login fireworks` → `Action::OpenFireworksApiKeyEditor`; FIFO mutation lock in `app/effects/mod.rs`; fail-closed rebind in `dispatch/task_result.rs`

### Curated catalog (code, 2026-11-30)

| Catalog key | Wire slug | Fallback context | Notes in code |
| --- | --- | --- | --- |
| `glm-5.2` | `accounts/fireworks/models/glm-5p2` | 1_040_000 | text-only (`model_image_input`) |
| `glm-5.2-fast` | `accounts/fireworks/routers/glm-5p2-fast` | 1_040_000 | text-only; Fast **router** slug |
| `deepseek-v4-pro` | `accounts/fireworks/models/deepseek-v4-pro` | 1_040_000 | vision default **true** (not GLM) |
| `kimi-k2.7-code` | `accounts/fireworks/models/kimi-k2p7-code` | 262_144 | vision default true |
| `fireworks:kimi-k3` | `accounts/fireworks/models/kimi-k3` | 1_040_000 | prefixed so it does not collide with Moonshot `kimi-k3` |
| `fireworks:kimi-k3-fast` | `accounts/fireworks/routers/kimi-k3-fast` | 1_040_000 | Fast router slug |

Every live curated entry sets `supports_reasoning_effort = true`, menu `low`/`medium`/`high` (default `medium`), and one service tier `{id: "priority", name: "Fast", description: "Fireworks priority processing"}`.

### Tests (existing)

- `xai-grok-shell` `fireworks_models::tests` — trusted hosts, env vs stored key, curated Chat-only, Fast router slugs, enrich-only `/models`, Bearer catalog query
- `xai-grok-shell` `agent/config.rs` `embedded_fireworks_models_are_curated_chat_only_with_provider_owned_credentials`
- `xai-grok-sampler` `provider.rs` `fireworks_forwards_standard_sampling_parameters_unchanged`, `fireworks_expands_annotation_only_tool_schemas`, `fireworks_strips_internal_model_id_from_replayed_messages`, `prompt_cache_and_event_policy_follow_provider_profile`
- `xai-grok-sampler` `client.rs` `fireworks_request_gate_is_provider_local_and_bounded`, `fireworks_reasoning_requires_explicit_model_support`

## 3. Public contract (2026)

Fetched 2026-11-30. Each bullet is what the **page currently says**.

### Endpoints and auth

- OpenAI Chat Completions: `https://api.fireworks.ai/inference/v1/chat/completions`, Bearer `FIREWORKS_API_KEY`. [OpenAI compatibility](https://docs.fireworks.ai/tools-sdks/openai-compatibility) · [Create Chat Completion](https://docs.fireworks.ai/api-reference/post-chatcompletions)
- OpenAI Responses: `https://api.fireworks.ai/inference/v1/responses`. [Responses API](https://docs.fireworks.ai/guides/response-api)
- Anthropic Messages: `POST /v1/messages` with SDK base `https://api.fireworks.ai/inference` (SDK appends `/v1/messages`). [Anthropic compatibility](https://docs.fireworks.ai/tools-sdks/anthropic-compatibility)
- Nexus Auto also lists those three wires. [APIs and SDKs](https://docs.fireworks.ai/nexus/apis-and-sdks)
- Quickstart default model is now `accounts/fireworks/models/glm-5p3-flash`. [Serverless quickstart](https://docs.fireworks.ai/getting-started/quickstart)

### Prompt / context caching (automatic prefix cache; no Anthropic breakpoints)

- Enabled by default for all models/deployments. Exact prefix match; tools are part of the prompt. Static prefix first. [Prompt caching](https://docs.fireworks.ai/guides/prompt-caching)
- Sticky routing (highest hit rate): header `x-session-affinity` **or** body `prompt_cache_key` **or** body `user`. Same id per conversation. Optional `x-multi-turn-session-id` for RL. Isolation: `x-prompt-cache-isolation-key` / `prompt_cache_isolation_key`. TTL: “at least several minutes”, up to hours; LRU eviction. No explicit TTL knob like OpenAI `prompt_cache_retention`.
- Chat Completions field `prompt_cache_key`: “preferred field for session affinity (takes priority over the `user` field)”. [Create Chat Completion](https://docs.fireworks.ai/api-reference/post-chatcompletions)
- Serverless cached input is discounted (default 50%). Billing source of truth is `usage`. [Serverless overview](https://docs.fireworks.ai/serverless/overview)
- Reporting: response headers `fireworks-prompt-tokens` / `fireworks-cached-prompt-tokens` (docs originally say dedicated deployments; serverless overview also lists them). Body `usage.prompt_tokens_details.cached_tokens` (integer **or null**). Optional `perf_metrics_in_response` → `perf_metrics.cached-prompt-tokens`.
- There is **no** documented Anthropic-style `cache_control` breakpoint on Chat Completions.

### Tools

- Chat Completions: client function tools only (`type: function`, JSON Schema parameters). `tool_choice`: `auto` / `none` / `required` (alias `any`) / specific function / `allowed_tools` (subset while keeping the full tool list in the prompt to preserve cache). Name: `[a-zA-Z0-9_-]`, max **64**. Parallel calls: “some models”; check capabilities. Low temperature (0.0–0.3) recommended. [Tool calling](https://docs.fireworks.ai/guides/function-calling)
- Responses hosted/server-executed: `mcp`, `sse`, `web_search`, `python`. Client-executed: `function`, Codex `namespace`. `web_search` requires account enablement (403 otherwise). No `code_interpreter` / `file_search` / `image_generation`. `defer_loading` has **no effect** on Responses (no tool-search protocol there). [Responses API](https://docs.fireworks.ai/guides/response-api)
- Messages: `defer_loading` / tool search **is** supported. [Anthropic compatibility](https://docs.fireworks.ai/tools-sdks/anthropic-compatibility) · Responses note on deferred tools

### Reasoning

- Chat Completions: `reasoning_content` separate from `content`. Control via `reasoning_effort` **or** Anthropic-shaped `thinking` (not both — 400). [Reasoning](https://docs.fireworks.ai/guides/reasoning)
- `reasoning_effort` enum: `low` / `medium` / `high` / `xhigh` / `max` / `none` / `adaptive` (MiniMax M3 only); also boolean (`true`→`medium`, `false`→`none`) and integer token budget. [Create Chat Completion](https://docs.fireworks.ai/api-reference/post-chatcompletions)
- Model-specific maps (same page):
  - **DeepSeek V4**: Low / High / Max; default on at vendor `low`; `medium`→`high`; `xhigh`→`max`; `none` disables.
  - **GLM 5.2**: High / Max only; `low`+`medium` collapse to `high`; omitted → **Max**; `none` disables.
  - **Kimi K3**: Low / High / Max; omitted → vendor **Max**; `medium`→`high`; `xhigh`→`max`; `none` disables.
  - **GLM 4.5–5.1**: binary on/off; effort levels ignored.
- Responses: `reasoning.effort`; summaries always on when reasoning exists (`reasoning.summary` not configurable).
- `response_format.json_schema` **disables reasoning output**. [Structured outputs](https://docs.fireworks.ai/structured-responses/structured-response-formatting)

### Vision / structured output / streaming

- Vision: OpenAI `image_url` (URL or base64). Limits: 120 images/request, base64 total <10 MB, URL <5 MB / 1.5 s, formats png/jpg/gif/bmp/tiff/ppm. **No native PDF/DOCX** — render pages to images. Images participate in prefix cache. [Vision models](https://docs.fireworks.ai/guides/querying-vision-language-models)
- GLM 5.2 / 5.3: **text-only**. Kimi K3: native vision, 1040k context. Kimi K2.7 Code: vision (Fireworks model page + blog). DeepSeek V4 Pro: **Supporting image input Not Supported**.
- Structured output: `response_format` `json_object` or `json_schema`; also BNF grammar mode. Schema 2020-12 + Draft-7 `definitions`. External `$ref` unsupported. [Structured outputs](https://docs.fireworks.ai/structured-responses/structured-response-formatting)
- Streaming: SSE; Fireworks **does** return `usage` on the last streaming chunk (`finish_reason` set). [OpenAI compatibility](https://docs.fireworks.ai/tools-sdks/openai-compatibility)

### Service tiers

[Serverless modes](https://docs.fireworks.ai/serverless/serverless-modes) (examples use `glm-5p3`, not `glm-5p2`):

| Mode | How to select | Current documented IDs |
| --- | --- | --- |
| Standard | omit `service_tier` | e.g. `accounts/fireworks/models/glm-5p3` |
| Priority | `service_tier: "priority"` | same model id, +reliability, higher price |
| Fast | **different model id** | `accounts/fireworks/routers/kimi-k3-fast`, `accounts/fireworks/routers/glm-5p3-fast` |
| Ultra-fast | different model id | `deepseek-v4p1-flash-1017-ultrafast`, `kimi-k3p1-pro-ultrafast` |
| Flex | different model id | `glm-5p3-flex`, `glm-5p3-flash-flex`, `deepseek-v4p1-flash-1017-flex` |
| Spot | `service_tier: "spot"` or `glm-5p3-spot` | GLM 5.3; Tier 3+/Enterprise |

### Current serverless catalog vs Open Grok (model library pages)

| Open Grok entry | Fireworks model page (2026-11-30) |
| --- | --- |
| `glm-5.2` / `glm-5p2` | [GLM 5.2](https://fireworks.ai/models/fireworks/glm-5p2): **Serverless Not Supported**. FAQ: serverless deprecated **2026-09-25**; migrate to GLM-5.3. On-demand remains. |
| `glm-5.2-fast` / `glm-5p2-fast` | Fast table now lists **GLM 5.3 Fast** `glm-5p3-fast` only — `glm-5p2-fast` is gone from serverless-modes. |
| `deepseek-v4-pro` | [DeepSeek-V4-Pro](https://fireworks.ai/models/fireworks/deepseek-v4-pro): **Serverless Not Supported**. Text-only. 1040k. Function calling yes. |
| `kimi-k2.7-code` | [Kimi K2.7 Code](https://fireworks.ai/models/fireworks/kimi-k2p7-code): **Serverless Not Supported**. FAQ: serverless deprecated **2026-09-25**; migrate to GLM-5.3 or Kimi K3. Thinking **mandatory**. Vision yes. 262k. |
| `fireworks:kimi-k3` | [Kimi K3](https://fireworks.ai/models/fireworks/kimi-k3): **Serverless Supported**. 1040k. Function calling. Fast via `kimi-k3-fast`. Priority via `service_tier`. US-only router `kimi-k3-us` exists (not in Open Grok). |
| `fireworks:kimi-k3-fast` | Documented Fast id. Serverless. |

Replacement serverless models Fireworks currently recommends: **GLM 5.3** `accounts/fireworks/models/glm-5p3` ([page](https://fireworks.ai/models/fireworks/glm-5p3) — serverless, 1040k, function calling, **no image input**), Fast `glm-5p3-fast`, Flash `glm-5p3-flash` (vision per Nexus aliases). Coding recs: DeepSeek V4.1 Flash 1017, Kimi K3.1 Pro, GLM 5.3. [Recommended models](https://docs.fireworks.ai/guides/recommended-models)

### Compaction / history

- Chat Completions is stateless; caller resends history.
- Responses can `store` + `previous_response_id` (kept up to 30 days but often evicted within ~1 hour; 404 → resend history). Not a compact endpoint. [Responses API](https://docs.fireworks.ai/guides/response-api)
- Messages: `context_management` thinking-history edits (`keep`: all/none/interleaved/last N). Not Open Grok remote compact.

## 4. Capability matrix

Scoring: **Supported** / **Partial** / **Missing** / **N/A**. Code vs docs.

| Axis | Status | Code evidence | Doc evidence |
| --- | --- | --- | --- |
| **A. Implicit prefix cache** | Partial | Stable system/tools/history are sent in order; no Fireworks-specific prefix freeze. Compaction rewrites history (local summary) and will break a warm prefix. | Automatic longest-prefix cache. [Prompt caching](https://docs.fireworks.ai/guides/prompt-caching) |
| **A. Explicit `cache_control`** | N/A | No Anthropic `cache_control` on Chat Completions path. | Not documented for Chat Completions. |
| **A. Automatic vendor cache** | Partial | Cache runs without Open Grok sending keys; routing is best-effort. | On by default. Sticky key **recommended** for high hit rate. |
| **A. Session affinity / `prompt_cache_key` / `user` / `x-session-affinity`** | Missing | `FireworksProvider.prompt_cache_key` = `None`; `apply_session_affinity_headers` no-op; Chat mapping `user: None`; `ChatCompletionRequest` has **no** `prompt_cache_key` field; `ApiBackend::ChatCompletions.forwards_prompt_cache_key() == false`. | Preferred: `prompt_cache_key`; also `x-session-affinity` / `user`. |
| **A. Sticky replica / isolation key** | Missing | No `x-prompt-cache-isolation-key`, no `prompt_cache_isolation_key`. | Documented. |
| **A. TTL / retention knobs** | N/A | — | No user TTL; vendor LRU minutes→hours. |
| **A. Cache telemetry (`/cache`)** | Partial | `TokenUsage` maps `usage.prompt_tokens_details.cached_tokens` (`u32`, null not accepted). Headers `fireworks-cached-prompt-tokens` ignored. `perf_metrics` unused. | Headers + `usage.prompt_tokens_details.cached_tokens` (nullable) + optional `perf_metrics`. |
| **A. Compaction vs warm prefix** | Partial | Local compaction is the only path (no Fireworks remote compact). | Prefix must stay byte-identical; summary compaction invalidates from the first changed token. |
| **B. Client function tools** | Supported | Direct `ToolMode`; `tool_choice` auto/none/required/function; schema normalizer for annotation-only params (workflow tool 400 fix). Streaming tool-call deltas accumulated by index. | OpenAI function tools + `allowed_tools`. |
| **B. Hosted / cloud tools** | Missing | `hosted_tool_dialect: None`; `native_web_search: false`. Client search may use **xAI** credentials via `WebSearchSource::Xai`. | Responses: `web_search`, `mcp`, `sse`, `python`. Chat Completions: functions only. |
| **B. Tool search / deferred / MCP meta-tool** | Missing | Code Mode unsupported; no Messages `defer_loading`. | Messages: deferred tool loading. Responses: `defer_loading` ignored. |
| **B. Strict schema / name length / parallel flag** | Partial | Schema expanded rather than strict-enforced; no 64-char name clamp; Chat Completions mapping does not set `parallel_tool_calls`. | Name max 64; `allowed_tools` for cache-friendly restriction; parallel is model-dependent. |
| **B. Streaming tool deltas** | Supported | `stream/chat_completions.rs` index-keyed argument buffers. | Standard OpenAI chunks. |
| **B. Tool-result caps preserving prefix** | Partial | Shared truncation, not Fireworks-specific. | Tools are in the cached prefix; mutating tool JSON kills hits. |
| **C. Live `/models` vs curated** | Partial | Enrich `context_length` by wire `id` == curated **slug**; cannot add/remove. Parses snake_case `context_length`. Failures keep embedded catalog. | Account List Models is a different API (`contextLength` camelCase, `/v1/accounts/{id}/models`). Inference OpenAI `/models` field set is not fully documented. |
| **C. Context / max output / request bytes** | Partial | Fallback windows 1_040_000 or 262_144; no `max_completion_tokens` on Fireworks rows; Chat default max body 50 MiB. | Model pages: 1040k / 262k. `max_tokens` auto-truncated unless `context_length_exceeded_behavior=error`. |
| **C. Multimodality** | Partial | GLM-5.x Fireworks slugs text-only. Kimi K3 / K2.7 Code default vision-on. **DeepSeek V4 Pro default vision-on** (wrong). No PDF native. | K3 vision; GLM 5.2/5.3 text-only; V4 Pro no image; PDF must be pre-rendered. |
| **C. Reasoning efforts** | Partial | Live catalog: low/medium/high, default medium, always advertised. Wire restore only if `SamplerConfig.reasoning_effort` is set. Embedded `default_models.json` has **no** reasoning menu until live rebuild. Missing `none`/`max`/`xhigh`. GLM 5.2 / K3 maps not applied (`medium` silently becomes `high` vendor-side; omitted vendor default is **Max**). | Per-model maps above. |
| **C. Structured output** | Supported | Chat `response_format.json_schema` (`strict: true`) when `ConversationRequest.json_schema` is set. | `json_object` / `json_schema`; json_schema disables reasoning stream. |
| **C. Streaming + reasoning deltas** | Supported | `reasoning_content` deltas → `SamplingChannel::Reasoning`; replay via `conversation_to_chat_messages`. | `reasoning_content` on message/delta. |
| **C. Service tiers / `/fast`** | Partial | UI Fast → wire `service_tier: "priority"` on **every** curated model, including already-Fast routers. Fast throughput is a **separate catalog slug**, not this toggle. No `spot` / Flex / Ultra-fast. | Priority = `service_tier`. Fast = router id (`glm-5p3-fast`, `kimi-k3-fast`). |
| **C. Default + coding model** | Missing (stale) | Defaults still GLM 5.2 / K2.7 Code / V4 Pro. | Recs: GLM 5.3, Kimi K3 / K3.1 Pro, DeepSeek V4.1 Flash. Quickstart: `glm-5p3-flash`. |
| **D. Local vs remote compact** | Supported (local) | Shared Grok local/summary compaction. No Fireworks compact endpoint. | No compact API. Responses `store` is not compact. |
| **D. Opaque history** | N/A | Chat Completions plaintext + `reasoning_content`. | No encrypted reasoning items on Chat. Responses stored ids are not used. |
| **D. Cross-provider plaintext** | Supported | Denied xAI profile closes export; Codex opaque items are not replayed onto Chat. | n/a |
| **D. Auxiliary summarizer routing** | Supported | Persistence tests use an explicit Fireworks title client; auxiliaries must not inherit the wrong provider. | n/a |
| **E. Credential store / env / trusted hosts** | Supported | `fireworks::api_key`; env wins; stored key only to `api.fireworks.ai`; `OPENGROK_FIREWORKS_API_BASE_URL` for env BYOK. | Bearer to `api.fireworks.ai`. |
| **E. 401 refresh** | N/A (API key) | `sampler_turn.rs`: Fireworks 401 is not reminted. | API keys do not refresh. |
| **E. FIFO live mutation / fail-closed / subagent revoke** | Supported | Pager `FIREWORKS_MUTATION_LOCK` + generation; rebind loaded sessions; pause queues on failure. | n/a |
| **E. Export boundary / hosted-search source / image gen** | Supported | `xai_services: Denied`; Fireworks search source defaults to client xAI web search, not Fireworks hosted; image gen not Fireworks-routed. | Hosted search is Responses `web_search`, unused. |
| **F. Wire protocol** | Partial | Chat Completions only. Fireworks also documents Responses + Messages. | Three official wires. |
| **F. SSE / unknown events** | Supported | Chat Completions typed chunks; no Responses `response.*` grammar. | Chat SSE; Responses has OpenAI event vocabulary (unused). |
| **F. Sanitization** | Supported | Strip `model_id`; schema normalize; keep temperature/top_p/penalties; keep `service_tier`; restore effort from sampler config. | Extra fields 400. |
| **F. Code Mode transport** | N/A (by profile) | `Unsupported`. Nested `tools.*` not offered. | No Fireworks-native Code Mode. Responses Codex `namespace` is a different product. |

## 5. Gaps and issues

### P0 — break

1. **Four of six curated models are not on Fireworks Serverless anymore.**  
   - **Current:** picker offers `glm-5.2`, `glm-5.2-fast`, `deepseek-v4-pro`, `kimi-k2.7-code` as first-class Fireworks models.  
   - **Documented:** GLM 5.2 and Kimi K2.7 Code serverless deprecated **2026-09-25** (today is 2026-11-30); DeepSeek V4 Pro **Serverless Not Supported**; Fast table replaced `glm-5p2-fast` with `glm-5p3-fast`. Typical `FIREWORKS_API_KEY` users hit serverless and will 404/403.  
   - **Direction:** replace GLM 5.2(+fast) with GLM 5.3(+fast); drop or mark on-demand-only V4 Pro and K2.7 Code; keep `fireworks:kimi-k3` / `kimi-k3-fast`. Optional adds: `glm-5p3-flash` (vision GLM), `deepseek-v4p1-flash` (coding rec).  
   - **Files:** `fireworks_models.rs` `CURATED_FIREWORKS_MODELS`; `default_models.json` Fireworks objects; `model_image_input` tests; user-guide `05-configuration.md` (lead/docs); pager copy.

### P1 — missing capability

2. **No cache affinity on the Chat Completions wire.**  
   - **Current:** neither `x-session-affinity` nor `prompt_cache_key` nor `user` is sent. `ConversationRequest.prompt_cache_key` is inert on Chat Completions.  
   - **Documented:** those three are how Fireworks pins a conversation to a replica for prefix-cache hits.  
   - **Direction:** shared Chat Completions field `prompt_cache_key` **or** Fireworks-only `apply_session_affinity_headers` sending `x-session-affinity: {session_id}` (do **not** send `x-grok-*`). Prefer the documented preferred body field if the shared mapping grows; otherwise the header is provider-local and does not require other adapters to change. Measure `/cache` `cached_prompt_tokens` with vs without the key.  
   - **Files (glue):** `ChatCompletionRequest`, `ApiBackend::forwards_prompt_cache_key`, `conversation.rs` Chat mapping; **Fireworks:** `FireworksProvider::apply_session_affinity_headers` / `prompt_cache_key`.

3. **Reasoning menu does not match Fireworks per-model maps.**  
   - **Current:** all live curated models expose low/medium/high, default medium. `none`/`max`/`xhigh` absent. GLM 5.2 `medium` is collapsed to `high` vendor-side; omitting effort would be Max. Kimi K3 same (`medium`→`high`, omit→Max). Embedded catalog has **no** reasoning until `/models` rebuild.  
   - **Documented:** per-model enums above; integer budgets; `thinking` mutually exclusive with `reasoning_effort`.  
   - **Direction:** per-row `reasoning_efforts` on `CURATED_FIREWORKS_MODELS` (do not infer from slug in the adapter). GLM 5.3: confirm High/Max vs 5.2 map after catalog swap; K3: low/high/max; include `none` where disable is legal; K2.7 Code (if kept): no disable. Keep sending top-level `reasoning_effort` strings, not `thinking`, on Chat Completions.  
   - **Files:** `fireworks_models.rs` `curated_model_entry`; `client.rs` restore path; sampler tests.

4. **UI “Fast” is Fireworks Priority, not Fireworks Fast.**  
   - **Current:** `SERVICE_TIER_FAST_REQUEST_VALUE = "priority"` advertised on every Fireworks model as name `"Fast"`. Fast **throughput** models are separate slugs. Toggling Fast on `glm-5.2` sends `service_tier: "priority"` and does not switch to a `/fast` router.  
   - **Documented:** Priority = `service_tier`; Fast = model id.  
   - **Direction:** rename Fireworks tier to “Priority”; keep Fast as distinct catalog rows (`*-fast` routers). Optionally add `spot` as a second `ModelServiceTier` on GLM 5.3. Do not send `service_tier` on Fast router ids unless product wants Priority+Fast stacking (undocumented).  
   - **Files:** `fireworks_models.rs` service_tiers; glue if the global Fast constant cannot be relabeled per provider.

5. **DeepSeek V4 Pro (and any non-GLM text-only Fireworks model) is treated as vision-capable.**  
   - **Current:** `model_accepts_images` defaults true; only GLM-5 text family is false.  
   - **Documented:** V4 Pro “Supporting image input Not Supported”.  
   - **Direction:** curated flag `accepts_images` on `CuratedFireworksModel`, or extend `model_image_input` with Fireworks V4 Pro slugs. After GLM 5.3 swap, keep GLM text-only (`glm-5p3` should already match `is_glm5_text_family`).  
   - **Files:** `model_image_input.rs` and/or `fireworks_models.rs`; `fast_variants_use_distinct_fireworks_router_paths_with_priority_tier`.

6. **Hosted tools on Fireworks Responses are unused.**  
   - **Current:** Chat-only, `hosted_tool_dialect: None`. Users get client xAI web search if xAI is logged in, which **exports Fireworks conversation text to xAI** unless they switch the Fireworks search source off/native (native is disabled → no search).  
   - **Documented:** Responses `tools: [{type: "web_search"}]` (account flag), plus MCP/python.  
   - **Direction:** do **not** flip `native_web_search` on the Chat profile. If product wants Fireworks-hosted search, that is a **new backend** (`ApiBackend::Responses` + a Fireworks-scoped hosted dialect), never xAI headers/credentials. Treat as a follow-up after catalog+cache P0/P1; keep Chat Completions as the default wire.  
   - **Files (glue):** `ProviderProfile::FIREWORKS` backends/dialect; new sanitizer in `FireworksProvider::patch_responses_request`; tool surface. Out of scope for a Chat-only hotfix.

7. **Messages API tool-search / `defer_loading` unused.**  
   - **Current:** `messages: false`, Code Mode unsupported.  
   - **Documented:** Anthropic Messages + deferred tools.  
   - **Direction:** leave Code Mode `Unsupported`. Do not enable Messages just to copy Anthropic cache breakpoints (Fireworks Messages still maps thinking to `reasoning_effort`). Revisit only if Open Grok standardizes deferred tools on Messages for multiple providers.

8. **`usage.prompt_tokens_details.cached_tokens: null` can fail deserialize.**  
   - **Current:** `PromptTokensDetails.cached_tokens: u32` with `#[serde(default)]` (missing → 0, **null → error**).  
   - **Documented:** field is integer or null.  
   - **Direction:** shared `deserialize_null_default` on that field (lead glue). Fallback: parse `fireworks-cached-prompt-tokens` when body details are absent.  
   - **Files (glue):** `xai-grok-sampling-types` `PromptTokensDetails`; optional sampler header extract.

### P2 — cache / perf / catalog polish

9. **Live `/models` enrichment may never apply.** Client expects `{id, context_length}`; official account List Models uses `contextLength` / `name` and a different path. Confirm the OpenAI-compat `GET /inference/v1/models` payload; accept both snake and camel; optionally read `supportsImageInput` / `supportsTools` for curated rows **without adding models**.  
10. **`json_schema` structured output disables Fireworks reasoning.** Document or omit schema when the user still wants thinking.  
11. **No `allowed_tools` mapping** — Fireworks’ cache-preserving tool restriction. Shared `tool_choice` would need a new variant.  
12. **Process-wide 2-request Fireworks gate** (`FIREWORKS_MAX_CONCURRENT_REQUESTS`) — undocumented vendor limit; keep unless rate-limit evidence says otherwise.  
13. **US-only / Flex / Ultra-fast / Spot / `kimi-k3-us` / GLM 5.3 Flash** not in catalog.  
14. **Embedded `default_models.json` omits reasoning/service-tier** so a failed live query yields a weaker menu than `catalog_from_wire`.

### P3 — polish

15. `FireworksProvider::sanitize_chat_request` clearing `reasoning_effort` then `apply_defaults` restoring it is a footgun (`00-provider-map.md` currently says Fireworks “drops” effort). Fold restore into the adapter so tests of `sanitize_chat_request` alone match the wire.  
16. User-guide `05-configuration.md` still lists GLM 5.2 / K2.7 Code as the Fireworks catalog.  
17. Grammar/BNF structured output unused (Chat `response_format` JSON is enough).  
18. Responses `previous_response_id` / `store` unused — **do not** enable; it is opaque-ish server state with short eviction, not compaction.

## 6. Cache strategy recommendation

Fireworks is **automatic prefix cache** plus **optional sticky routing**. There are no Anthropic breakpoints and no OpenAI `prompt_cache_retention`.

**What Open Grok should send (Chat Completions, Fireworks profile only):**

1. Keep the existing stable prefix (system + tool JSON + history). Compaction remains the only prefix-breaker; prefer appending over rewriting the system blob.  
2. Set session affinity on every Fireworks Chat request:
   - Header `x-session-affinity: {session_id}` from `ProviderRequestHeaders.cache_affinity_id ?? session_id` (fork-safe, already plumbed for Codex).  
   - And/or body `prompt_cache_key` once Chat Completions mapping forwards it (preferred per vendor; takes priority over `user`).  
   - Do **not** also set `user` to the session id (duplicate keys; `user` is the fallback).  
3. Do **not** send `x-grok-*`, Codex `session-id`/`thread-id`, or another provider’s cache key.  
4. Isolation: only if a product need appears (`x-prompt-cache-isolation-key` per workspace). Default off.  
5. Do not send `reset_prompt_cache` (deployment snapshot API).

**How to measure hits:**

- Prefer `usage.prompt_tokens_details.cached_tokens` (already in `TokenUsage.cached_prompt_tokens` → `/cache`) once null-safe.  
- Cross-check headers `fireworks-cached-prompt-tokens` / `fireworks-prompt-tokens` in tests against a mock.  
- Acceptance: two consecutive identical-prefix Fireworks turns with the same affinity id report `cached_prompt_tokens > 0` (or header > 0) on the second turn; without the id, hits may be 0 under load (best-effort routing).

## 7. Tool strategy recommendation

- **Stay on client function tools over Chat Completions** for the default Fireworks profile. Schema normalization must remain (annotation-only `{}` / `true` → unconstrained `anyOf`).  
- Do **not** advertise a hosted-tool dialect on Chat Completions — Fireworks Chat does not execute `web_search`/`mcp`/`python`.  
- Keep Code Mode `Unsupported`. Do not treat Responses Codex `namespace` as Open Grok Code Mode.  
- Client web search: keep the explicit Fireworks source setting. Defaulting to xAI search is an **export** of Fireworks-session text to xAI when xAI is signed in; that is existing policy (`xai_services: Denied` still closes xAI-only *services*, but the client search tool is a separate opt). Do not silently turn on Fireworks Responses `web_search` without a Responses dialect and account-flag handling (403).  
- Later: `allowed_tools` for cache-stable tool restriction; 64-char function name clamp; optional Responses hosted search as a separate backend row, not a Chat flag.

## 8. Catalog / capability recommendation

Keep **curated ∩ enrich-only**. Do not let `/models` add rows.

**Serverless-first curated set (proposed):**

| Keep/add | Slug | Context | Vision | Reasoning menu (initial) | Fast? |
| --- | --- | --- | --- | --- | --- |
| add `glm-5.3` | `accounts/fireworks/models/glm-5p3` | 1040k | no | none/high/max (confirm 5.3 vs 5.2 map) default max or high | Priority `service_tier` |
| add `glm-5.3-fast` | `accounts/fireworks/routers/glm-5p3-fast` | 1040k | no | same | Fast **id**, not `service_tier` |
| keep `fireworks:kimi-k3` | `.../models/kimi-k3` | 1040k | yes | none/low/high/max (medium→high vendor-side; do not offer medium) | Priority optional |
| keep `fireworks:kimi-k3-fast` | `.../routers/kimi-k3-fast` | 1040k | yes | same | Fast id |
| drop or on-demand badge | `glm-5p2`, `glm-5p2-fast`, `kimi-k2p7-code`, `deepseek-v4-pro` | — | — | — | serverless gone |

Optional P2: `glm-5p3-flash` (vision GLM), `deepseek-v4p1-flash` / ultrafast router.

Live `/models`: keep enrich-only; accept `context_length` **or** `contextLength`; never add ids.

Default coding model: `glm-5.3` or `fireworks:kimi-k3` (K3 is the remaining working coding-class serverless model in the *current* tree).

## 9. Compaction recommendation

- **Local/summary compaction only.** Fireworks has no compact endpoint.  
- Do **not** enable Responses `store` / `previous_response_id` (short eviction, 404, retention policy differs from Chat).  
- Opaque items: none on Chat; never replay Codex compact carriers or xAI private items onto Fireworks.  
- After compaction, cache affinity id stays the same but the prefix is new — expect a compulsory miss, then hits on subsequent turns.  
- Auxiliary summarizer: explicit Fireworks (or user-selected) route; never borrow xAI/Codex credentials.

## 10. Non-goals / do-not-copy

- Do not send `x-grok-*`, doom-loop headers, or xAI session tokens to `api.fireworks.ai`.  
- Do not use xAI `AuthManager` / Codex `codex-auth.json` for Fireworks.  
- Do not infer `ModelProvider::Fireworks` from `glm-*`, `kimi-k3`, or `accounts/fireworks/` slugs (Moonshot and Z AI own colliding names; Fireworks K3 is already `fireworks:kimi-k3`).  
- Do not enable Codex OAuth because Responses exists.  
- Do not copy Codex `prompt_cache_key` + `session-id`/`thread-id` headers; Fireworks wants `x-session-affinity` / body `prompt_cache_key`.  
- Do not set `ProviderProfile` hosted dialect to OpenAI just to reuse Codex web search.  
- Do not write stored `fireworks::api_key` to a non-`api.fireworks.ai` `OPENGROK_FIREWORKS_API_BASE_URL` (env key only).  
- Do not fall back to `~/.grok`.  
- Do not treat Fireworks Chat `thinking` and `reasoning_effort` as both-settable (vendor 400).  
- Do not turn on Messages solely to inherit Anthropic `cache_control` — Fireworks Messages is not documented as Anthropic prompt-cache breakpoints.
