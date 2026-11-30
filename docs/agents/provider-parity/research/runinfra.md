# RunInfra — provider parity gap analysis

**Slice:** `slice-10-runinfra`  
**Date:** 2026-11-30  
**Code pin:** this checkout (`RuninfraProvider`, `runinfra_models.rs`)  
**Public docs pin:** RightNow / RunInfra open-models pages updated **2026-11-23**, plus model pages fetched the same day.

RunInfra is the earlier product name for RightNow AI hosted open models. Request and usage JSON still uses `runinfra` keys. Canonical docs now live under `rightnowai.co`; `runinfra.ai` remains the product homepage and still aliases the API.

---

## 1. Scope

| Axis | Value |
| --- | --- |
| Identity | `ModelProvider::Runinfra` (`as_str()` = `runinfra`, display **RunInfra**) |
| Profile | `ProviderProfile::RUNINFRA` |
| Adapter | `RuninfraProvider` in `xai-grok-sampler/src/provider.rs` |
| Catalog | `xai-grok-shell/src/runinfra_models.rs` |
| Dialects Open Grok uses | **Chat Completions only** (`ApiBackend::ChatCompletions`) |
| Default base | `https://api.runinfra.ai/v1` (`RUNINFRA_API_BASE_URL`) |
| Override | `OPENGROK_RUNINFRA_API_BASE_URL` (env key may follow; **stored** keys do not) |
| Auth store | `$OPENGROK_HOME/auth.json` scope `runinfra::api_key` (`RUNINFRA_API_KEY_SCOPE`) |
| Env keys | `RUNINFRA_GATEWAY_KEY` (primary), `RUNINFRA_API_KEY` (alias). Vendor also documents `RIGHTNOW_API_KEY` — **not read**. |
| Key format (docs) | `rp_` + 40 lowercase letters/digits |
| Trusted host for stored keys | `https` + host `api.runinfra.ai` only (`is_trusted_api_base_url`) |
| Session auth | `BuiltInSessionAuthKind::ApiKeyOnly` — no OAuth, no 401 refresh |
| Hosted tools | none (`hosted_tool_dialect: None`) |
| Native web search | `false` |
| Code Mode | `CodeModeTransport::Unsupported` |
| Request metadata | `RequestMetadataPolicy::StandardHeadersOnly` (strips `x-grok-*`) |
| xAI services | `XaiServicePolicy::Denied` (closes monotonic export boundary; field still named `ever_used_codex`) |
| Vendor Responses | `POST /v1/responses` is a **stateless Chat Completions adapter** — not a Responses dialect |
| Vendor Messages | `POST /v1/messages` is a real Anthropic-compatible route; Open Grok profile has `messages: false` |

Open Grok must not infer this provider from a slug (`deepseek-v4-*`, `glm-5-3*`, `qwen3-8-*`) or from `api.runinfra.ai` / `api.rightnowai.co` alone. Identity stays on `ModelInfo.provider`.

---

## 2. Code map

### Types and profile

- `ModelProvider::Runinfra` — `crates/codegen/xai-grok-sampling-types/src/types.rs` (serde aliases `run_infra`, `run-infra`).
- `ProviderProfile::RUNINFRA` — same file: Chat Completions only, `responses: None`, `messages: false`, Code Mode unsupported, no hosted tools, standard headers, API-key session, xAI denied.
- `ModelProvider::profile()` maps `Runinfra` → `RUNINFRA`.
- `ApiBackend::forwards_prompt_cache_key()` is **true only for Responses**. Chat Completions never puts `prompt_cache_key` on the wire, so a RunInfra adapter `prompt_cache_key()` return value would be inert today.

### Adapter (credential-free)

`RuninfraProvider` implements `ProviderAdapter`:

- `sanitize_chat_request`: clears `service_tier`; clears per-message `model_id`; if `request.model == Some("deepseek-v4-flash")`, remaps `High | Xhigh | Max | Ultra` → `Max` via `normalize_runinfra_deepseek_v4_flash_effort`.
- Does **not** override `apply_session_affinity_headers` (default no-op).
- Does **not** override `prompt_cache_key` (default `None` for non-Codex).
- Does **not** send `thinking`, nested `reasoning`, `x-session-id`, `x-parent-session-id`, `Idempotency-Key`, or `X-Client-Request-Id`.
- Registry: `PROVIDER_REGISTRY` entry `adapter: &RUNINFRA_PROVIDER`.

Focused adapter test: `runinfra_keeps_reasoning_and_rewrites_deepseek_v4_flash_effort` in `provider.rs`. Policy test: `prompt_cache_and_event_policy_follow_provider_profile` asserts Chat OK, Responses/Messages `Err`, `prompt_cache_key(Some("session")) == None`.

### Catalog

`runinfra_models.rs`:

| Symbol | Role |
| --- | --- |
| `FALLBACK_MODEL_IDS` | `deepseek-v4-flash`, `nemotron-3-5-lightning-30b`, `qwen3-8-2-4t-a95b`, `qwen3-8-27b` |
| `KNOWN_REASONING_MODEL_IDS` | **same four ids** — live ids not in this list get **no** effort menu |
| `ALWAYS_REASONING_MODEL_IDS` | `qwen3-8-2-4t-a95b` only (hides `none`) |
| `RuninfraWireModel` | deserializes `id`, `context_window`, `max_output_tokens` — **ignores** `reasoning_efforts`, `default_reasoning_effort`, `input_modalities`, `tool_calling`, `json_mode`, `availability`, `display_name`, cache fields, `max_request_bytes` |
| `RuninfraModelsClient::query` | `GET {base}/models` Bearer; 10s timeout; empty/error → curated fallback |
| `select_api_key` | env first; stored key only if trusted host |
| Catalog key | `runinfra:{id}` |
| `tool_mode` | `Direct` |
| `supports_backend_search` | `false` |
| `supports_standalone_web_search` | `Some(false)` |
| Curated windows | Flash 1_048_576 / 32_768; others 262_144 / 32_768 |

`runinfra_reasoning_efforts`: none (unless always-on) + low/medium/high/max. Default **Max** for exact `deepseek-v4-flash`, **High** otherwise. Intermediate efforts are documented in code as “accepted; no measured change”.

### Auth, live switch, tools, compaction

- Store: `auth/storage.rs` `store_provider_api_key` / `clear_scoped_api_key` on `runinfra::api_key`. Isolation test: `runinfra_key_round_trip_and_clear_preserve_unrelated_scopes`.
- 401: `sampler_turn.rs` logs “cannot be refreshed; surfacing 401”; `turn.rs` maps `RefreshAuthAndResubmit { Runinfra }` to an internal ACP error.
- Catalog merge: `agent/models/resolution.rs` replaces every `provider == Runinfra` row when live entries exist. User `[model.runinfra:*]` overrides survive (`config_models_survive_and_override_runinfra_catalog_replace`).
- Subagent spawn: `refresh_kimi_sampling_config_for_spawn` includes `Runinfra`; `task_model_credential_error` rejects spawn without a usable key.
- Pager: FIFO `RUNINFRA_MUTATION_QUEUE` / `RUNINFRA_MUTATION_LOCK`; `Effect::UpdateRuninfraApiKey`, `RebindRuninfraModel`; `/login runinfra`; Settings `runinfra_api_key`.
- Client web search default: `WebSearchSourceConfig::default_for(Runinfra)` → **`WebSearchSource::Xai`**. Native hosted search resolves to `Disabled`.
- Compaction: local summary only. No remote compact, no opaque items. Export boundary: `!boundary.observe(ModelProvider::Runinfra)`.
- Image gate: `model_image_input.rs` `is_text_only_glm5_model` matches any `glm-5*` slug that is not `glm-5v*`. That includes RunInfra `glm-5-3` (text-only, correct) **and** `glm-5-3-flash` (vision, **incorrectly blocked**).
- Streams: shared `stream/chat_completions.rs`. `stream_options.include_usage: true` is injected. `Usage` → `TokenUsage.cached_prompt_tokens` from `prompt_tokens_details.cached_tokens`. Deltas read `reasoning_content` then `reasoning`.

### Tests (owned / focused)

| Crate | Filter / location |
| --- | --- |
| `xai-grok-shell` | `runinfra_models.rs` `mod tests` (trusted host, wire catalog, fallback, effort menus, Bearer query, redaction) |
| `xai-grok-shell` | `agent/config.rs` stored-key host scoping; `agent/models/tests.rs` catalog replace |
| `xai-grok-sampler` | `runinfra_keeps_reasoning_and_rewrites_deepseek_v4_flash_effort`; profile backend matrix |
| `xai-grok-pager` | `/login` provider list includes `runinfra`; Settings secret id `runinfra_api_key` |

No pager live-rebind test named for RunInfra; mutation code exists in `effects/mod.rs` + `dispatch/task_result.rs`.

---

## 3. Public contract (2026)

Vendor docs fetched 2026-11-30. Index: [https://runinfra.ai/docs/llms.txt](https://runinfra.ai/docs/llms.txt) (points at RightNow). Homepage: [https://runinfra.ai](https://runinfra.ai). API examples use `https://api.rightnowai.co/v1`; `api.runinfra.ai` is still documented as an alias (glossary, older SDKs). “Some names in requests and replies start with `runinfra`, from the platform's earlier name. They stay as they are.”

### Identity, hosts, auth

- Open models overview — [https://www.rightnowai.co/docs/open-models](https://www.rightnowai.co/docs/open-models) (updated 2026-11-23). One workspace key; Chat Completions + Messages; Responses listed as a third route.
- Authentication — [https://www.rightnowai.co/docs/open-models/authentication](https://www.rightnowai.co/docs/open-models/authentication). Bearer on every route; `x-api-key` also accepted on `/v1/models` and Messages. Keys `rp_` + 40 `[a-z0-9]`. Env: `RIGHTNOW_API_KEY`, `RUNINFRA_API_KEY=$RIGHTNOW_API_KEY`. `runinfra login` internal keys **403** (“cannot be used for customer inference”). 401 invalid/expired; 403 revoked; 402 spend cap.
- Dual base: Chat clients `https://api.rightnowai.co/v1`; Messages SDKs bare host `https://api.rightnowai.co`.

### Models / catalog

- Models discovery — [https://www.rightnowai.co/docs/open-models/models](https://www.rightnowai.co/docs/open-models/models). **Never hard-code a guessed list.** `GET /v1/models` is authoritative. Fields include `id`, `display_name`, `supported_endpoints`, `tool_calling`, `json_mode`, `input_modalities`, `reasoning_efforts`, `default_reasoning_effort`, `availability` (`available` \| `paused`), `context_window` / `context_length`, `max_output_tokens` / `max_completion_tokens`, `max_request_bytes` (32 MB, same for every model), `cache_isolation`, `cache_tiers`, `cache_retention`, `session_affinity_idle_ttl_seconds`, prices, `deprecated_at` / `end_of_life_at` / `successor_model`.
- Retired ids **404** `model_not_found` with `retired: true` — never redirected.
- Homepage library (2026-11-30): RightNow Writing 1.0, DeepSeek V4.1 Flash 1017, GLM 5.3, GLM 5.3 Flash, Kimi K3.1 Pro, Nemotron 3.5 Lightning 30B, Qwen3.8 27B, Ornith 1.5 35B, DeepSeek V4.1 Flash.
- Model pages (short ids to send as `model`):
  - GLM 5.3 Flash `glm-5-3-flash` — text **and images**; tools; JSON; streaming; reasoning **low, high, max**; ctx 1_048_576; max out 65_536; cached input $0.03/M. [model page](https://www.rightnowai.co/models/glm-5-3-flash)
  - DeepSeek V4.1 Flash `deepseek-v4-1-flash` — text; reasoning **none, low, high, xhigh, max**; ctx 1_048_576; max out 32_768. [model page](https://www.rightnowai.co/models/deepseek-v4-1-flash)
  - Qwen3.8 27B `qwen3-8-27b` — text **and images**; reasoning **none, low, medium, xhigh**; ctx 262_144. [model page](https://www.rightnowai.co/models/qwen3-8-27b)

### Caching (automatic prefix + session affinity)

- Prompt caching guide — [https://www.rightnowai.co/docs/open-models/guides/prompt-caching](https://www.rightnowai.co/docs/open-models/guides/prompt-caching). **Automatic.** Byte-identical prefix from the start of the prompt. Tools and documents are part of the prefix. Timestamps at the top of system, unstable tool order, non-deterministic JSON, session ids in the prompt, and **compaction that rewrites the middle** all miss. Sampling params and streaming do **not** affect the prefix.
- Hits: `usage.prompt_tokens_details.cached_tokens` and `usage.runinfra.cached_input_tokens`. `0` rather than absent. Shared-cache models disclose `0` even if a hidden hit occurred (`cache_isolation`). Isolated caches are workspace-scoped.
- `prompt_cache_options` and `prompt_cache_retention` → **400** `hosted_parameter_not_supported`. `prompt_cache_key` is **accepted** as a cache-affinity hint, consumed at the gateway, stripped before the model. No retention control.
- Sessions — [https://www.rightnowai.co/docs/open-models/session-affinity](https://www.rightnowai.co/docs/open-models/session-affinity). Preferred header **`x-session-id`**. Also reads (in order) `runinfra.sessionId`, `x-runinfra-session`, `x-session-id`, coding-agent headers including **`x-grok-session-id`** (Grok Build), `x-parent-session-id` (fan-out), then body `prompt_cache_key`, then opening messages, then workspace. Idle placement TTL from `/models` (`session_affinity_idle_ttl_seconds`, documented 15 minutes). Retention is always best effort (`best_effort` or `tiered_host_memory`).
- Homepage: session-aware routing; cache hits billed at cached input; hits best effort.

### Tools

- Tool-calling guide — [https://www.rightnowai.co/docs/open-models/guides/tool-calling](https://www.rightnowai.co/docs/open-models/guides/tool-calling). Client function tools (`type: function`). Keep `tools` on every follow-up whose history has `tool_calls`. Prefer `tool_choice: "auto"`. Empty `tools` array → 400 `hosted_parameter_not_supported`. `tool_choice: "required"` refused on Nemotron 3.5 Lightning 30B. GLM 5.3: `required` / named choice needs `function.strict: true` on every tool or the model may answer without a call.
- Chat Completions contract — [https://www.rightnowai.co/docs/open-models/chat-completions](https://www.rightnowai.co/docs/open-models/chat-completions). Hosted tools (web search, file search) **are not implemented** on `/v1/responses`. `web_search_options` is on the forwarding allowlist but does not create native search. Anthropic server tools are rejected on Messages ([glossary](https://runinfra.ai/glossary/anthropic-compatible-api): `cache_control` and `anthropic-beta` **accepted but ignored**).
- No vendor `tool_search` / deferred tools.

### Reasoning / thinking

- Chat Completions “Turning reasoning off” (same chat-completions page). `reasoning_effort: "none"` turns thinking off **where the model allows**. GLM 5.3 Flash and GLM 5.3 **refuse** `"none"` on Chat with 400 `hosted_parameter_not_supported` (smallest accepted: `low`). Omitting effort uses `default_reasoning_effort` from `/models` (`null` ≠ off). Tool-capable requests with no named effort and no JSON `response_format` may run **lower** than the published default; header `X-RunInfra-Reasoning-Effort-Applied` (also `X-RightNow-Reasoning-Effort-Applied`) reports the applied value.
- Vendor switches `enable_thinking`, `chat_template_kwargs.enable_thinking`, `thinking_budget`, `thinking` are accepted for shape compatibility and **have no effect**. Send `reasoning_effort` or the unified `reasoning` object.
- Reasoning object maps efforts per model (DeepSeek V4.1 Flash: `minimal`/`medium` → `high`; Qwen3.8 27B: `high`/`max` → `xhigh`; GLM 5.3: `none` → `low` hidden on Responses only).
- Reasoning tokens count toward `max_tokens` **before** the answer. Docs recommend starting at **16384** (min of 16384 and live `max_output_tokens`). Too-small budgets yield empty `content` with `finish_reason: length` and `runinfra.output_status.code = generation_limit_reached_before_answer`.
- Non-stream assistant message carries `reasoning` (thinking) and `content` (answer).

### Streaming, structured output, retries

- Streaming — [https://www.rightnowai.co/docs/open-models/streaming](https://www.rightnowai.co/docs/open-models/streaming). SSE; usage frame only with `stream_options.include_usage: true` (Open Grok already injects this). Keep-alive comments after 10s. First token up to 180s; whole stream up to 740s. Incomplete without `[DONE]`.
- Structured output — [https://www.rightnowai.co/docs/open-models/guides/structured-output](https://www.rightnowai.co/docs/open-models/guides/structured-output). `response_format` json_object / json_schema. Pair with `reasoning_effort: "none"` on models that allow it; otherwise 400 `param: response_format`. Schema applies **after** reasoning, so `max_tokens` must cover both.
- Idempotent retries — [https://www.rightnowai.co/docs/open-models/idempotent-retries](https://www.rightnowai.co/docs/open-models/idempotent-retries). Optional `Idempotency-Key`. Stream retries return a receipt, not token replay (`X-RightNow-Idempotent-Replay` / `X-RunInfra-Idempotent-Replay`).
- Qwen3.8 27B and Ornith 1.5 35B: gateway **repairs** system-message placement (merge leading system; later system → user) so prompt cache still hits.

### What the vendor does **not** offer Open Grok

- Native hosted web search / file search / computer use / image generation.
- Explicit Anthropic `cache_control` (ignored).
- Controllable cache TTL (`prompt_cache_retention` rejected).
- Stateful Responses (`previous_response_id`, conversation store, background jobs).
- Code Mode / custom grammar.

---

## 4. Capability matrix

Legend: **Supported** = Open Grok implements and vendor documents. **Partial** = some path works. **Missing** = vendor documents, Open Grok does not send/read. **N/A** = vendor has no API.

### A. Prompt caching

| Item | Score | Code | Docs (2026-11-23) |
| --- | --- | --- | --- |
| Implicit prefix caching | **Partial** | Stable tool/history prefix is the default Chat mapping; no RunInfra-specific prefix hygiene. Compaction can rewrite the middle. | Automatic byte-identical prefix; tools included. |
| Explicit `cache_control` | **N/A** | Messages path unused. | Messages `cache_control` accepted **and ignored**. |
| Automatic provider-side caching | **Supported** (vendor) / **Partial** (Open Grok) | No request field required. Hits map via `prompt_tokens_details.cached_tokens` → `TokenUsage.cached_prompt_tokens` when usage frame arrives. | Automatic; isolated vs shared per `/models`. |
| Session affinity / `prompt_cache_key` / `x-session-id` | **Missing** | `apply_session_affinity_headers` no-op; `prompt_cache_key()` None; Chat mapping does not forward body key; `x-grok-*` stripped (so vendor’s Grok Build header is **not** sent — correct isolation). | `x-session-id` preferred; `prompt_cache_key` consumed as routing hint; `x-parent-session-id` for workers. |
| Sticky routing | **Missing** | No replica pin. | Header pins placement for `session_affinity_idle_ttl_seconds` (~15 min idle). |
| Cache TTL / retention knobs | **N/A** | Must not send. | `prompt_cache_retention` / `prompt_cache_options` → 400. Retention is `cache_retention` on `/models` only. |
| Reporting `cached_tokens` | **Supported** | `From<Usage> for TokenUsage`. Stream injects `include_usage`. | `prompt_tokens_details.cached_tokens` + `usage.runinfra.cached_input_tokens`. |
| Compaction vs warm prefix | **Partial** | Local summary compaction. | Rewriting the middle of history **breaks** the prefix from the summary onward. |

### B. Tools

| Item | Score | Code | Docs |
| --- | --- | --- | --- |
| Client function tools | **Supported** | Standard Chat `tools` / `tool_choice`; adapter keeps tools. | OpenAI function tools; keep `tools` on follow-ups. |
| Native / hosted / cloud tools | **N/A** | `hosted_tool_dialect: None`; `supports_backend_search: false`. | No hosted web/file search; Responses adapter is not a dialect. |
| Native tool-search / deferred | **N/A** | Client BM25 only (`tool_index.rs`). | Not documented. |
| Strict vs non-strict schemas | **Partial** | Shared JSON schema; no GLM `function.strict: true` for required/named choice. | GLM 5.3 requires `strict: true` for forced/named tools. Empty `tools` 400. Unsatisfiable bounds stripped by gateway. |
| Streaming tool-call deltas | **Supported** | Shared Chat Completions stream. | Standard `delta.tool_calls`. |
| Tool result caps / prefix preservation | **Partial** | Shared output caps. | Tool defs are prefix; unstable order misses cache. |

### C. Models and capabilities

| Item | Score | Code | Docs |
| --- | --- | --- | --- |
| Live `/models` vs curated | **Partial** | Live ids + `context_window` / `max_output_tokens` win; empty/error → **stale** four-id fallback. Extra capability fields dropped. | Authoritative list; do not hard-code. |
| Context / max output / max request bytes | **Partial** | Wire window/output when > 0; `max_request_bytes` ignored (Chat default 50 MiB vs gateway **32 MB**). Curated max out 32_768 vs GLM Flash **65_536**. | Per-row fields; oversized output clamped (`X-RightNow-Output-Clamped`). |
| Multimodality | **Partial / wrong for GLM Flash** | Default `model_accepts_images` true except GLM-5 text family — which **also matches** `glm-5-3-flash`. Catalog does not read `input_modalities`. | Flash, Kimi K3.1 Pro, Qwen3.8 27B, Ornith, DeepSeek V4.1 Flash 1017: image. GLM 5.3, DeepSeek V4.1 Flash, Nemotron, Writing: text. No audio/video/image-gen. |
| Reasoning efforts | **Partial / stale** | Menus only for `KNOWN_REASONING_MODEL_IDS`. Always-on only `qwen3-8-2-4t-a95b`. Remap only exact `deepseek-v4-flash`. Live GLM / V4.1 / Ornith / Kimi / Writing: **fail-closed, no menu**. | Per-model `reasoning_efforts` + `default_reasoning_effort` on `/models`. GLM 5.3/Flash cannot send `none`. Qwen3.8 27B menu is none/low/medium/xhigh. |
| Structured output | **Partial** | Shared Chat `response_format`. No RunInfra pairing with `reasoning_effort: none`. | json_object / json_schema; some models 400 unless effort is `none`. |
| Streaming + reasoning deltas | **Supported** | `include_usage`; `delta.reasoning_content` / `delta.reasoning`. | `reasoning` on message; stream deltas; usage on final frame. |
| Service tiers / `/fast` | **N/A / stripped** | Adapter clears `service_tier` (avoids accidental `flex` = batch price). | `service_tier` allowlisted; `flex` is batch price. Not a `/fast` router. |
| Default / coding model | **Missing** | Fallback first id is retired-era `deepseek-v4-flash`. | GLM 5.3 Flash is the homepage coding/speed hero; V4.1 Flash 1017 is cheapest cached coding. |

### D. Compaction and history

| Item | Score | Code | Docs |
| --- | --- | --- | --- |
| Local summary compaction | **Supported** | Shared compaction host. | Recommended, but compact at a **stable boundary**; prefer append. |
| Provider remote compact | **N/A** | None. | None. |
| Opaque history items | **N/A** | Profile has no encrypted reasoning store. | Stateless Chat; send full history. `exclude`/hidden reasoning still bills. |
| Cross-provider switch | **Supported** | Denied xAI export; plaintext only. | N/A vendor. |
| Auxiliary summarizer routing | **Partial** | Must use explicit RunInfra credentials; no RunInfra-specific auxiliary test. | Same Chat endpoint. |

### E. Auth, isolation, live switch

| Item | Score | Code | Docs |
| --- | --- | --- | --- |
| Credential store / env / trusted hosts | **Partial** | Scope isolated; env `GATEWAY_KEY` then `API_KEY`; stored keys only `api.runinfra.ai`. Missing `RIGHTNOW_API_KEY`. Documented host `api.rightnowai.co` **not trusted**. | Workspace `rp_` keys; both hosts appear in 2026 docs. |
| 401 refresh | **N/A** | Fail-closed, no refresh. | Rotate/replace keys; 401 expired/invalid. |
| Logout | **Supported** | `clear_scoped_api_key`. | Revoke in dashboard. |
| FIFO live mutation | **Supported** | Pager `RUNINFRA_MUTATION_*`, generation tokens, rebind pending agents. | N/A. |
| Export boundary / hosted-search / image-gen | **Supported** (boundary) / **Partial** (search default) | `xai_services: Denied`. Default **client** web search source is still **xAI**. Image-gen Grok route gated by `allows_xai_services()`. | No native search/image-gen. |

### F. Wire protocol

| Item | Score | Code | Docs |
| --- | --- | --- | --- |
| Chat Completions | **Supported** | Only advertised backend. | Primary route. |
| Responses dialect | **N/A (correctly omitted)** | `responses: None`; `validate_backend(Responses)` Err. | Compatibility adapter: no state, no hosted tools, no background jobs. **Do not enable.** |
| Messages | **Missing** (optional) | `messages: false`. | First-class Anthropic-compatible Chat; tools, images, thinking; `cache_control` ignored. |
| SSE unknown-event policy | **Supported** | Shared Chat stream (ignore keep-alive comments). | `: keep-alive` comments; error frames without `[DONE]`. |
| Request sanitization | **Partial** | Drops `service_tier` + `model_id`; keeps `reasoning_effort`. Does not clamp GLM `none`, Qwen `high`/`max`, or empty `tools`. | Gateway strips unknown fields; checked fields 400 on range errors. |
| Code Mode transport | **N/A** | `Unsupported`. | No custom grammar / `exec`. |

---

## 5. Gaps and issues

**P0:** none confirmed on the live-catalog Chat Completions happy path. Live `GET /v1/models` returns current ids; the adapter does not send rejected retention fields or `x-grok-*`. Fail-closed reasoning on unknown live ids avoids GLM `none` 400s today.

Numbered issues (implement in this order):

1. **P1 — Live catalog ignores capability fields; reasoning menus bound to four hardcoded ids.**  
   **Current:** `RuninfraWireModel` keeps `id` / `context_window` / `max_output_tokens`. `is_known_reasoning_model` is exact match on `FALLBACK_MODEL_IDS`. Live `glm-5-3`, `glm-5-3-flash`, `deepseek-v4-1-flash`, `deepseek-v4-1-flash-1017`, `ornith-1-5-35b`, `kimi-k3-1-pro`, `rightnow-writing-1` ship with `supports_reasoning_effort = false`. Users cannot set `low` on GLM Flash (homepage default is max) or `none` on DeepSeek V4.1.  
   **Documented:** `/models` publishes `reasoning_efforts`, `default_reasoning_effort`, `input_modalities`, `tool_calling`, `json_mode`, `availability`.  
   **Direction:** Parse those fields; build menus from the wire (OpenRouter pattern). Use `reasoning_effort_server_default` when default is null. Fail-closed only when the array is empty.  
   **Files:** `runinfra_models.rs` (owned); optional `ModelInfo` flags (glue).

2. **P1 — Curated fallback is stale and can 404.**  
   **Current:** Fallback ids `deepseek-v4-flash`, `qwen3-8-2-4t-a95b`, `nemotron-3-5-lightning-30b`, `qwen3-8-27b`. Third-party notes (pi-runinfra) say DeepSeek V4 Flash retired 2026-09-29 and Qwen3.8 2.4T is no longer served. Vendor: retired ids 404, never redirected.  
   **Documented homepage (2026-11-30):** GLM 5.3 / Flash, DeepSeek V4.1 Flash ± 1017, Kimi K3.1 Pro, Nemotron 3.5 Lightning 30B, Qwen3.8 27B, Ornith 1.5 35B, RightNow Writing 1.0.  
   **Direction:** Replace `FALLBACK_MODEL_IDS` with current short ids from `/models` + model pages. Treat fallback as last-known hosted lineup, not a guessed list. Prefer live.  
   **Files:** `runinfra_models.rs` + its unit tests.

3. **P1 — Always-on / remap tables target retired ids.**  
   **Current:** `ALWAYS_REASONING_MODEL_IDS = ["qwen3-8-2-4t-a95b"]`. Adapter remaps High→Max only when `model == "deepseek-v4-flash"`.  
   **Documented:** GLM 5.3 and GLM 5.3 Flash refuse Chat `reasoning_effort: "none"` (minimum `low`). Qwen3.8 27B **can** send `none`; its distinct tiers are none/low/medium/xhigh. DeepSeek V4.1 Flash honors `high` as sent; `minimal`/`medium` run at `high`.  
   **Direction:** Derive “cannot disable” from live list (empty `none`, or documented GLM ids). Stop exact-slug remaps; if remap remains, key off `/models` efforts. Never send `none` to GLM 5.3/Flash.  
   **Files:** `runinfra_models.rs`, `RuninfraProvider::sanitize_chat_request` (+ tests in `provider.rs` — glue).

4. **P1 — No session-affinity identity, so prefix cache miss rate is left to chance.**  
   **Current:** Standard headers only; no `x-session-id`, no Chat `prompt_cache_key`, no `x-parent-session-id`. Vendor would honor `x-grok-session-id` if sent; Open Grok correctly strips it.  
   **Documented:** Without a session identity, placement may use opening messages or workspace; documented hit-rate story is “one session, one replica” via `x-session-id`. `prompt_cache_key` is a weaker grouping hint. Workers should send `x-parent-session-id` only.  
   **Direction:** Override `apply_session_affinity_headers` to set `x-session-id` from `cache_affinity_id` / session id. Do **not** send `x-grok-*`. Optionally opt Chat Completions into forwarding `prompt_cache_key` (shared flag, default off). Subagents: `x-parent-session-id` when they should share the parent prefix.  
   **Files:** `RuninfraProvider` (owned); `ProviderAdapter` / Chat mapping (glue); subagent header (glue).

5. **P1 — GLM-5 text-only image gate blocks RunInfra `glm-5-3-flash` vision.**  
   **Current:** `is_text_only_glm5_model("glm-5-3-flash")` is true (`glm-5` + `-3-flash`). `acp_accepts_images("runinfra:glm-5-3-flash", …)` is false.  
   **Documented:** GLM 5.3 Flash accepted input is **text and images**. GLM 5.3 is text-only.  
   **Direction:** Drive image accept from live `input_modalities` on RunInfra rows. Do not apply the Z.AI GLM-5 family matcher to `ModelProvider::Runinfra` (or special-case `glm-5-3-flash`).  
   **Files:** `model_image_input.rs` (glue); `runinfra_models.rs` (owned: persist modalities).

6. **P1 — Stored keys cannot follow the currently documented API host.**  
   **Current:** `is_trusted_api_base_url` requires host `api.runinfra.ai`. `OPENGROK_RUNINFRA_API_BASE_URL=https://api.rightnowai.co/v1` sends **env** keys only.  
   **Documented:** Primary examples use `api.rightnowai.co`; `api.runinfra.ai` still appears (glossary, SDKs). Same workspace `rp_` key.  
   **Direction:** Trust **both** `api.runinfra.ai` and `api.rightnowai.co` (https only). Keep default base `api.runinfra.ai` until the vendor drops it. Never send stored keys to arbitrary override hosts.  
   **Files:** `runinfra_models.rs`.

7. **P1 — Client web search defaults to xAI on a profile that denies xAI services.**  
   **Current:** `WebSearchSourceConfig::default_for(Runinfra) = Xai`. After the export boundary closes, xAI search is not allowed.  
   **Documented:** No native hosted search.  
   **Direction:** Default RunInfra (with other denied Chat providers) to a non-xAI client source or Disabled unless the user opts in. Do not “fix” by forwarding RunInfra transcripts to xAI.  
   **Files:** `tools/config.rs` (glue / lead). Cross-cut with Wafer, Z AI, Gemini, OpenRouter.

8. **P2 — Output budget and gateway clamps.**  
   Curated `max_completion_tokens` 32_768; docs start at 16_384; GLM Flash live max out 65_536. Too-small budgets burn tokens on reasoning with empty answers. Prefer live `max_output_tokens` and a session default ≤ min(16384, live max) unless the user raises it.  
   **Files:** `runinfra_models.rs`.

9. **P2 — Chat `max_request_bytes` 32 MB vs sampler default 50 MiB.**  
   Gateway enforces 32 MB for every hosted model. Read `max_request_bytes` from `/models` onto `ModelInfo`.  
   **Files:** `runinfra_models.rs`.

10. **P2 — Idempotency and request tracing unused.**  
    Vendor: `Idempotency-Key` (optional, 24h); `X-Client-Request-Id` in community clients. Open Grok retries can double-charge streams.  
    **Files:** sampler client headers (glue); RunInfra adapter may set a per-turn UUID.

11. **P2 — Compaction vs prefix cache.**  
    Local summaries that replace mid-history destroy the warm prefix. Prefer appending a summary turn and keeping a stable system+tools head.  
    **Files:** compaction host (glue); document in user-facing cache notes.

12. **P2 — GLM 5.3 forced tools need `function.strict: true`.**  
    Open Grok typically uses `tool_choice: auto` (OK). If a future path sends `required` / named choice on `glm-5-3`, set `strict: true` or expect silent non-calls.  
    **Files:** tool surface (glue) or adapter sanitize.

13. **P3 — Env alias `RIGHTNOW_API_KEY` not read; UI still says RunInfra / `RUNINFRA_GATEWAY_KEY`.**  
    Docs: set both. Open Grok: gateway then API key only.  
    **Files:** `env_keys()` in `runinfra_models.rs`; pager copy (glue).

14. **P3 — Messages dialect not enabled.**  
    Vendor Messages is real; `cache_control` is ignored; hosted Anthropic tools rejected. Enabling it is a large shared-backend change and is **not** required for Chat agents. Stay Chat-only unless a later wave needs Anthropic SDK parity.  
    **Files:** `ProviderProfile::RUNINFRA` (glue) — do not flip in this slice.

---

## 6. Cache strategy recommendation

Vendor caching is **automatic prefix + optional session identity**. There is no explicit breakpoint API that does anything (`cache_control` ignored; retention fields 400).

Open Grok should:

1. **Keep a stable prefix.** System, tools (sorted once per session), and early documents unchanged. No timestamps/session ids at the top of system. Tool JSON serialized deterministically. This is the hit-rate floor.
2. **Send `x-session-id: <Open Grok session id>`** (or fork `cache_affinity_id`) on every Chat Completions request via `apply_session_affinity_headers`. Never `x-grok-session-id` / other `x-grok-*`.
3. **Fan-out subagents** that should reuse the parent prefix: `x-parent-session-id` and **no** own `x-session-id`. Once a child has its own multi-turn tail, give it its own `x-session-id`.
4. **Do not send** `prompt_cache_retention`, `prompt_cache_options`, or Anthropic `cache_control`.
5. **Optional body `prompt_cache_key`** only after Chat Completions is allowed to forward it (shared flag). Weaker than the header (groups by value, does not pin an established session). Header first.
6. **Measure hits** from `usage.prompt_tokens_details.cached_tokens` (already mapped). Surface in `/cache` / token UI. Treat `0` as “no billed cached discount”, not “cache did nothing”, when `cache_isolation != isolated`.
7. **Compact by appending**, not by rewriting the head. A rewritten middle is a guaranteed miss from that offset.

---

## 7. Tool strategy recommendation

- **Client function tools only.** Keep sending OpenAI `tools` + `tool_choice: auto` on every turn that has tool history. Do not send an empty `tools` array.
- **No hosted / cloud tools** and **no native web search.** Do not invent `web_search` hosted tools from `web_search_options` allowlisting.
- **No vendor tool-search / deferred tools.** Keep client BM25.
- **GLM 5.3:** if Open Grok ever forces a tool, set `function.strict: true` on every tool. Nemotron 3.5 Lightning: never `tool_choice: required`.
- **Client web search:** do not default to xAI. Perplexity or Disabled until the user opts in.
- Code Mode stays `Unsupported`. Nested `tools.*` is out of scope.

---

## 8. Catalog / capability recommendation

- **Live `GET /v1/models` remains authoritative** when the key works. Parse the published capability object, not just id/window/output.
- **Fallback** = last-known **hosted** short ids (2026-11-30):  
  `glm-5-3-flash`, `glm-5-3`, `deepseek-v4-1-flash-1017`, `deepseek-v4-1-flash`, `qwen3-8-27b`, `nemotron-3-5-lightning-30b`, `ornith-1-5-35b`, `kimi-k3-1-pro`, `rightnow-writing-1`.  
  Drop `deepseek-v4-flash` and `qwen3-8-2-4t-a95b` unless live still returns them.
- **Reasoning:** copy `reasoning_efforts` in listed order; mark `default_reasoning_effort`; omit `none` when absent. Do not attach a generic none/low/medium/high/max menu to unknown ids.
- **Images:** `input_modalities` contains `image` → accept; else text-only. Do not reuse the Z.AI GLM-5 matcher.
- **Paused:** keep the id but do not recommend it (`availability: paused` → 503).
- **Recommended coding model:** `glm-5-3-flash` (speed + tools + vision + cache). Cheap long-context coding: `deepseek-v4-1-flash-1017`.
- **Default effort:** prefer omitting the field (`reasoning_effort_server_default`) so the gateway can apply its tool-call lower-effort exception, **except** when the user picked a value. For GLM Flash, never persist `none`.
- **Output:** prefer live `max_output_tokens`; session default 16384 when live max ≥ 16384.

Workspace-owned dedicated deployments should continue to appear only in the live catalog (already true).

---

## 9. Compaction recommendation

- **Local summary only.** No remote compact, no encrypted reasoning items, no `/v1/responses` previous-id state.
- **Preserve the cache prefix:** do not replace the leading system + tool definitions. Append a summary as a new user/assistant pair (or a trailing system note) so earlier tokens stay byte-identical.
- **Cross-provider:** plaintext fallback only. Never replay another provider’s opaque items into RunInfra. RunInfra has none to export.
- **Auxiliary summarizer:** explicit RunInfra route + `runinfra::api_key` / env keys. Do not inherit xAI or Codex credentials.

---

## 10. Non-goals / do-not-copy

- Do **not** send `x-grok-*` headers. The gateway would treat `x-grok-session-id` as Grok Build identity; that is still xAI metadata leakage from Open Grok’s point of view. Use `x-session-id`.
- Do **not** enable `ResponsesDialect` because `/v1/responses` exists. It is a Chat adapter without hosted tools, state, or background jobs.
- Do **not** copy Codex OAuth, `prompt_cache_retention`, turn-state headers, or remote compact.
- Do **not** copy DeepSeek direct’s Responses + hosted `web_search` onto RunInfra DeepSeek slugs. Provider identity is metadata, not `deepseek-*`.
- Do **not** copy Z AI `thinking: {type: enabled}` — vendor thinking switches are no-ops; `reasoning_effort` is the control.
- Do **not** send stored `runinfra::api_key` to non-trusted hosts (including random `OPENGROK_RUNINFRA_API_BASE_URL` values).
- Do **not** infer provider from `rp_` keys, `glm-5-3-flash`, or `api.rightnowai.co`.
- Do **not** treat `usage.runinfra` cost fields as a reason to share credentials or catalogs with other providers.
- Do **not** enable Code Mode transport.
- Do **not** open the xAI export boundary for RunInfra sessions.
