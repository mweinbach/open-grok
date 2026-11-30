# Wafer AI — provider parity research

**Slice:** `slice-08-wafer`  
**Date:** 2026-11-30  
**Public docs fetched:** 2026-11-30 via Exa (`docs.wafer.ai`, `www.wafer.ai`, `app.wafer.ai/pricing`) plus an unauthenticated live `GET https://pass.wafer.ai/v1/models`.

## 1. Scope

| Axis | Value |
| --- | --- |
| Identity | `ModelProvider::Wafer` (`as_str()` = `wafer`, serde alias `wafer_ai`) |
| Display name | `Wafer AI` |
| Adapter | `WaferProvider` in `xai-grok-sampler/src/provider.rs` |
| Profile | `ProviderProfile::WAFER` |
| `ApiBackend` | Chat Completions only (`chat_completions: true`, `responses: None`, `messages: false`) |
| Dialect | none (`hosted_tool_dialect: None`) |
| Code Mode | `CodeModeTransport::Unsupported` |
| Hosted tools | none (client function tools only) |
| Native web search | `false` |
| Request metadata | `RequestMetadataPolicy::StandardHeadersOnly` (strip `x-grok-*`) |
| Session auth | `BuiltInSessionAuthKind::ApiKeyOnly` |
| xAI services | `XaiServicePolicy::Denied` (closes monotonic export boundary; field name remains `ever_used_codex`) |
| Auth store | `$OPENGROK_HOME/auth.json` scope `wafer::api_key` (`WAFER_API_KEY_SCOPE`) |
| Env key | `WAFER_API_KEY` |
| Default base URL | `https://pass.wafer.ai/v1` (`WAFER_API_BASE_URL`) |
| Base URL override | `OPENGROK_WAFER_API_BASE_URL` |
| Trusted host for stored keys | HTTPS host exactly `pass.wafer.ai` (`is_trusted_api_base_url`) |
| Catalog | Live `GET {base}/models` only. Authoritative. No curated fallback list. |
| Login | Settings / `/login wafer` → `Action::OpenWaferApiKeyEditor` |

Wafer is an isolated API-key provider. Identity comes from model metadata (`info.provider = ModelProvider::Wafer`, catalog keys `wafer:{id}`), never from a slug or URL.

Vendor-documented extra APIs that Open Grok does **not** enable: `POST /v1/responses` (stateless OpenAI Responses compatibility) and `POST /v1/messages` (Anthropic Messages compatibility). Vendor docs say Chat Completions is the primary API with the widest feature set; staying on Chat Completions is the correct Open Grok choice (see §5.8).

## 2. Code map

### Types / profile

- `crates/codegen/xai-grok-sampling-types/src/types.rs`
  - `ModelProvider::Wafer`
  - `ProviderProfile::WAFER`
  - `ChatCompletionRequest` fields used on the wire: `model`, `messages`, `temperature`, `top_p`, `frequency_penalty`, `presence_penalty`, `tools`, `tool_choice`, `response_format`, `reasoning_effort` (currently stripped), `service_tier` (stripped)
  - `ChatRequestMessage.reasoning_content` (Chat Completions thinking replay)
  - `Usage.prompt_tokens_details.cached_tokens` / `completion_tokens_details.reasoning_tokens`
  - `TokenUsage::from(Usage)` maps both into `/cache` telemetry
  - `ReasoningEffort` tokens: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, `ultra` — **no `xlow`**
  - `ApiBackend::ChatCompletions.default_max_request_bytes()` = 50 MiB (matches Wafer’s 50 MiB body cap)

### Adapter (credential-free)

- `crates/codegen/xai-grok-sampler/src/provider.rs`
  - `pub struct WaferProvider`
  - `impl ProviderAdapter for WaferProvider`
  - `sanitize_chat_request`: sets `request.reasoning_effort = None`, `request.service_tier = None`, clears per-message `model_id`
  - Registry index 7: `PROVIDER_REGISTRY` / `provider_adapter(ModelProvider::Wafer)`
  - Defaults: `prompt_cache_key` → `None`; `supports_turn_state` → false; `sends_doom_loop_opt_in` → false; `normalizes_response_events` → false; Chat Completions ok, Responses/Messages rejected
  - Test: `wafer_sanitizes_internal_message_metadata_and_keeps_function_tools` **asserts** `reasoning_effort` is stripped

### HTTP / stream

- `crates/codegen/xai-grok-sampler/src/client.rs` — Bearer Chat Completions client; Wafer appears in provider-isolation tests
- `crates/codegen/xai-grok-sampler/src/stream/chat_completions.rs` — SSE `chat.completion.chunk`; `delta.content`, `delta.reasoning_content`, incremental `tool_calls`; final empty-`choices` usage chunk via `TokenUsage::from`

### Catalog

- `crates/codegen/xai-grok-shell/src/wafer_models.rs`
  - `WAFER_API_BASE_URL`, `WAFER_API_BASE_URL_ENV`, `WAFER_API_KEY_ENV`
  - `is_trusted_api_base_url`, `api_base_url`, `select_api_key` (env key wins; stored key only on trusted host)
  - `WaferModelsClient::query` → `GET {base}/models` with `Authorization: Bearer`, 10 s timeout
  - `WaferWireModel { id: String }` — **only `id` is deserialized**
  - `model_entry` hard-sets `ApiBackend::ChatCompletions`, `ToolMode::Direct`, `supports_reasoning_effort = false`, `reasoning_efforts.clear()`, `supports_backend_search = false`, `supports_standalone_web_search = Some(false)`
  - `curated_context_window`: alphanumeric lowercased contains-match: `kimik3` / `deepseekv4flash` / `glm52` → 1_000_000; `kimik26` → 262_144; `glm51` → 203_000; else `ModelInfo::fallback` 200_000
  - `WaferModelsCatalog::is_authoritative()` → `true` (live replace drops stale Wafer rows, then `[model.*]` overrides re-apply)
  - Tests: trusted hosts, stored-key host scoping, ids-only catalog, curated windows, credential redaction, Bearer query

### Catalog merge / live rebind

- `crates/codegen/xai-grok-shell/src/agent/models.rs` — `refresh_wafer_models`, `clear_wafer_models`, `wafer_catalog`
- `crates/codegen/xai-grok-shell/src/agent/models/resolution.rs` — live Wafer replace then user `[model.*]` / `cfg.config_models`
- `crates/codegen/xai-grok-shell/src/agent/models/tests.rs` — `config_models_survive_and_override_wafer_catalog_replace`
- `crates/codegen/xai-grok-shell/src/agent/config.rs` — Wafer `[model.*]` rows forced to Wafer base URL + `WAFER_API_KEY`; ACP `acceptsImages` uses `model_image_input::acp_accepts_images` (GLM-5 slug heuristic, not Wafer catalog flags)
- `crates/codegen/xai-grok-shell/src/custom_models.rs` — `provider = "wafer"` / `"wafer_ai"` parse; default `env_key = WAFER_API_KEY`
- `crates/codegen/xai-grok-shell/src/model_image_input.rs` — `is_text_only_glm5_model` treats `glm-5` / `5.1` / `5.2` / `5.3` (including `-flash`) as text-only unless a `v`/`vl`/`vision` suffix

### Auth / 401 / subagents / tools

- `crates/codegen/xai-grok-shell/src/auth/storage.rs` — `WAFER_API_KEY_SCOPE`, `read_wafer_api_key` / `store_wafer_api_key` / `clear_wafer_api_key`, generic `read_provider_api_key(ModelProvider::Wafer)`
- `crates/codegen/xai-grok-shell/src/agent/auth_method.rs` — `WAFER_API_KEY_ENV_VAR`
- `crates/codegen/xai-grok-shell/src/session/acp_session_impl/sampler_turn.rs` — Wafer 401 is not refreshable; `auxiliary_reasoning_effort(Wafer, …)` would pass the model default **if** `supports_reasoning_effort` were true (catalog currently forces false)
- `crates/codegen/xai-grok-shell/src/session/acp_session_impl/turn.rs` — Wafer `RefreshAuthAndResubmit` → internal error “cannot be refreshed automatically”
- `crates/codegen/xai-grok-shell/src/agent/subagent/mod.rs` — spawn credential refresh includes Wafer
- `crates/codegen/xai-grok-shell/src/session/persistence.rs` — export boundary: `!boundary.observe(ModelProvider::Wafer)`
- `crates/codegen/xai-grok-shell/src/tools/config.rs` — `WebSearchSourceTarget::Wafer`; default client search source is xAI client tool when available, **not** a Wafer hosted search (none exists). `Native` resolves to `Disabled` for Wafer.

### Pager

- `crates/codegen/xai-grok-pager/src/slash/commands/login.rs` — `/login wafer`
- `crates/codegen/xai-grok-pager/src/settings/defs.rs` — Settings enum “pass.wafer.ai Chat Completions (WAFER_API_KEY).”
- `crates/codegen/xai-grok-pager/src/app/actions.rs` — `SetWaferApiKey`, `ClearWaferApiKey`, `UpdateWaferApiKey`, `RebindWaferModel`, `WaferApiKeyUpdated`, `WaferModelRebindComplete`
- `crates/codegen/xai-grok-pager/src/app/effects/mod.rs` — `apply_wafer_models`, credential update + catalog refresh
- `crates/codegen/xai-grok-pager/src/app/dispatch/{settings/setters.rs,task_result.rs}` — FIFO live mutation, fail-closed queued prompts while Wafer rebind is unresolved

### Compaction / cache tracker

- Local Grok Build summary compaction (Chat Completions has no remote compact). No opaque history items.
- `crates/codegen/xai-grok-shell/src/session/cache_tracker.rs` — not a Wafer denylist; `NoCacheSupport` is the generic “prefix intact + 0 `cached_prompt_tokens`” bucket. A Wafer usage object with `prompt_tokens_details.cached_tokens > 0` is counted as a hit.

### User-guide staleness (do not edit in this wave)

- `crates/codegen/xai-grok-pager/docs/user-guide/11-custom-models.md` still says Wafer `/models` “lists ids only” and “has no … Responses API”. Both are stale versus 2026 vendor docs (catalog cards include `wafer.*`; Responses exists as a compatibility API). Implementation comments in `wafer_models.rs` repeat the “ids only” claim.

## 3. Public contract (2026)

Canonical docs portal: [https://docs.wafer.ai/llms.txt](https://docs.wafer.ai/llms.txt) (fetched 2026-11-30). Marketing/company: [https://www.wafer.ai](https://www.wafer.ai), AI-crawler facts [https://www.wafer.ai/ai-info](https://www.wafer.ai/ai-info) (updated 2026-10-31). App + keys: [https://app.wafer.ai](https://app.wafer.ai). List prices: [https://app.wafer.ai/pricing](https://app.wafer.ai/pricing).

### Identity, auth, endpoints

- Base URL `https://pass.wafer.ai/v1`; Bearer `Authorization: Bearer <WAFER_API_KEY>`; Anthropic-style `x-api-key` also accepted. ([Serverless](https://docs.wafer.ai/serverless))
- Keys created at `app.wafer.ai` after adding prepaid credits.
- US-only serving: `https://us.pass.wafer.ai` (Cloudflare Regional Services). BAA accounts use a provisioned direct URL, not Cloudflare ingress. ([Zero Data Retention](https://docs.wafer.ai/serverless/zero-data-retention))
- Every Serverless request is Zero Data Retention by default; **no header required**. `Wafer-ZDR: required` is accepted; any other value → `400` `invalid_zdr_header`. Models without ZDR → `422` `model_zdr_not_supported`. No fallback to other providers.

### Catalog

- `GET https://pass.wafer.ai/v1/models` is **the source of truth**. “Read capabilities from the catalog at runtime instead of hard-coding them.” ([Models](https://docs.wafer.ai/serverless/models))
- The list is **public** (key optional). Invalid key → `401`. No `GET /v1/models/{id}`.
- Each card includes OpenAI fields plus `max_model_len`, `zdr_supported`, `supports_vision`, and a `wafer` object: `display_name`, `context_length` (= `max_model_len`), `max_output_tokens`, `capabilities.{vision,tools,reasoning,chat_completions.*,responses.*,messages.*,reasoning_effort.{efforts,default}}`, `pricing`.
- Model ids are **case-insensitive**. Unknown model → `404` `model_not_found`.
- `created` is request time, not a release date. Ignore unrecognized fields.

Live catalog snapshot, unauthenticated `GET /v1/models` on 2026-11-30 (13 models):

| `id` | `max_model_len` | `max_output_tokens` | vision | tools | `reasoning_effort.efforts` | default |
| --- | ---: | ---: | --- | --- | --- | --- |
| `MiniMax-M3.1-Flash` | 1_048_576 | null | true | true | *(object omitted)* | *(omit field)* |
| `DeepSeek-V4-Flash-0423` | 1_048_576 | null | false | true | none, low, high, max | none |
| `DeepSeek-V4-Flash-0731-Fast` | 1_048_576 | null | false | true | none, low, high, max | **low** |
| `DeepSeek-V4-Pro` | 1_048_576 | null | false | true | none, low, high, max | none |
| `DeepSeek-V4.1-Flash` | 1_048_576 | null | true | true | none, **minimal**, **xlow**, low, high, max | none |
| `DeepSeek-V4.1-Flash-1017` | 1_048_576 | null | true | true | none, minimal, xlow, low, high, max | none |
| `GLM-5.2` | 1_048_576 | null | false | true | none, low, high, max | **low** |
| `GLM-5.3` | 1_048_576 | 1_048_576 | false | true | none, low, high, max | **low** |
| `GLM-5.3-Flash` | 1_048_576 | 196_608 | **true** | true | none, low, high, max | **low** |
| `Kimi-K3` | 1_048_576 | 131_072 | true | true | none, high, max | none |
| `Kimi-K3.1-Pro` | 1_048_576 | 131_072 | true | true | none, high, max | none |
| `Kimi-K3.1-Pro-US` | 1_048_576 | 131_072 | true | true | none, high, max | none |
| `Qwen3.8-27B` | 262_144 | null | true | true | none, low, medium, high, max | **high** |

Kimi K2.6 and GLM-5.1 (still in Open Grok heuristics) are **absent**. Pricing page context column agrees: MiniMax / DeepSeek / GLM / Kimi families 1.0M, Qwen 262K. Cached-input prices are first-class.

### Chat Completions (primary)

[Chat Completions](https://docs.wafer.ai/serverless/chat-completions) — `POST /v1/chat/completions`

- Fields: `model`, `messages` (system/user/assistant/tool; string or `text`+`image_url` parts), `max_tokens` (also `max_completion_tokens`; `max_tokens` wins), sampling (`temperature`, `top_p`, `top_k`, `min_p`, penalties, `seed`, `stop` ≤16×512 chars), `n` (if `chat_completions.n`), `logprobs`, `stream`, `tools`, `tool_choice` (`auto`/`none`/`required`/named), `parallel_tool_calls`, `response_format`, `reasoning_effort`.
- Unrecognized fields are **not rejected** (may no-op).
- GLM sampling caveats: `GLM-5.3` / `GLM-5.3-Flash` ignore `frequency_penalty`. `GLM-5.2` ignores `temperature`, `top_p`, `presence_penalty`, `frequency_penalty`.
- Default `max_tokens` when omitted: `wafer.max_output_tokens` if set, else min(65_536, half context). Over-cap values are lowered; over-window values ignored. If prompt+`max_tokens` exceeds context, Chat Completions **retries once without `max_tokens`**.
- `DeepSeek-V4-Flash-0731-Fast` and `DeepSeek-V4-Pro` may emit `completion_tokens` above `max_tokens` (up to +24_576 reasoning room).
- Streaming: `delta.content`, `delta.reasoning_content`, tool-call argument fragments; **usage chunk with empty `choices` is always sent** — `stream_options` not required.
- Tools: JSON Schema `parameters` must be `"type": "object"`. Parallel calls allowed. Stream: first delta has `id`/`type`/`function.name`, later deltas same `index` with `function.arguments` fragments, `finish_reason: tool_calls`.
- Structured outputs: `response_format: {type: json_object}` or JSON Schema. `tools` + `response_format` together with `tool_choice: auto` constrain the **reply** (no tool call); use `required`/named to force a tool (`response_format` then ignored). Some keywords (`if`/`then`/`else`, `not`, `uniqueItems`, `multipleOf`, `format`) are dropped from constraints.
- Vision: only when `wafer.capabilities.vision` / `supports_vision`. Prefer `data:image/png;base64,…`. HTTPS URLs are fetched by Wafer; fetch failure → `400` `model_request_rejected`; private/local URLs → `400` `unsupported_value`. Images to non-vision models are **stripped silently**. Video/audio to a vision model that doesn’t accept them fail `model_request_rejected`. Whole body including base64 < 50 MiB.
- Reasoning: equivalent controls `reasoning_effort` (`none|low|medium|high|xhigh|max`), nested `reasoning: {effort}`, or `thinking: {type: enabled|disabled}`. Unlisted listed-tier values snap to a nearby listed tier; **unknown values including `minimal` on Chat Completions → `400` `unsupported_value`** (even though DeepSeek-V4.1 lists `minimal` on the card). When the field is omitted, **the catalog default applies** (some models reason by default). **Warning:** on `GLM-5.3` and `GLM-5.3-Flash`, `none` does not fully stop reasoning: hidden tokens still count toward `max_tokens` / `completion_tokens` but not `reasoning_tokens`; small `max_tokens` can yield empty answers. Reasoning tokens bill as output.

### Prompt caching / billing

[Usage](https://docs.wafer.ai/serverless/usage) + [ZDR prompt-cache section](https://docs.wafer.ai/serverless/zero-data-retention)

- Prompt caching is **automatic**. Do **not** send `cache_control` (Messages: accepted and ignored). No cache-write charge (`cache_creation_input_tokens` always 0).
- Hits: `usage.prompt_tokens_details.cached_tokens` (Chat), `input_tokens_details.cached_tokens` (Responses), `cache_read_input_tokens` (Messages).
- Router keeps recent prefixes in GPU/server **memory** and pins retries to the replica that already holds the KV cache. TTL is eviction-based, not a client knob. Hits are not guaranteed.
- Advice: keep system prompt, tool definitions, and long documents at the **start**; put changing content at the end.
- Billing: uncached input, cached input, output (incl. reasoning). Prepaid credits; `402` `insufficient_credits` if the **max_tokens estimate** exceeds balance (omitting `max_tokens` uses the large default, which can over-estimate).

### Responses / Messages (compatibility only)

- [Responses](https://docs.wafer.ai/serverless/responses): stateless; `previous_response_id` → `400` `unsupported_parameter`; `store`/`background` no-op. **Reasoning text is not returned.** Image `input_image` parts stripped silently. `web_search` is exposed as a **client-executed function**, not a hosted tool; other hosted tools → `400` `invalid_tool`.
- [Messages](https://docs.wafer.ai/serverless/messages): Anthropic SDK / Claude Code. `cache_control` ignored. Anthropic **server** tools (web search, bash, text editor, computer use) are regular client tools. `anthropic-version` / `anthropic-beta` accepted and ignored.

### Errors / limits

[Errors](https://docs.wafer.ai/serverless/errors)

- Body 50 MiB uncompressed (32 MiB gzip). `429` with `Retry-After` is Wafer’s usual transient (including server-side failures). `402` credits. `x-request-id` is Wafer’s 12-hex id (do not put PHI in a client `x-request-id`).

### What vendor does **not** document

- No native hosted web search, code execution, computer use, file search, image generation, or tool-search / deferred tools on Chat Completions.
- No `prompt_cache_key` / session affinity **request** field (sticky routing is server-side).
- No remote compact / encrypted reasoning items.
- No OAuth. No Code Mode / `exec` / `wait`. Grammar/regex constrained decoding is a **per-model catalog flag** (`chat_completions.grammar` / `regex`) — Kimi-K3 family true, GLM/DeepSeek/MiniMax/Qwen false — and is **not** Open Grok Code Mode.

## 4. Capability matrix

Legend: **Supported** / **Partial** / **Missing** / **N/A**. Code evidence is Open Grok; doc evidence is Wafer 2026 docs + live catalog.

### A. Prompt caching

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Implicit prefix caching | **Partial** | Chat Completions replay is prefix-stable if local compaction / tool truncation do not rewrite the head. No Wafer-specific prefix pinning. | Automatic prefix cache; keep tools/system first. |
| Explicit `cache_control` | **N/A** | Not sent. | Ignored on Messages; Chat does not document it. |
| Automatic provider-side caching | **Supported** (server) / **Partial** (client awareness) | `TokenUsage` maps `prompt_tokens_details.cached_tokens`; stream parser copies usage. Catalog/UI do not mention cache. | Automatic; `cached_tokens` billed at cache-read rate. |
| Session affinity / `prompt_cache_key` | **N/A** | `WaferProvider.prompt_cache_key` → `None`. | No client cache-key field; router affinity is internal. |
| Sticky routing headers | **N/A** | Standard headers only. | Internal GPU/memory router. |
| Cache TTL / retention knobs | **N/A** | None. | Eviction-based, no client TTL. |
| Reporting `cached_tokens` → `/cache` | **Supported** when the stream includes details; **Partial** in practice | `TokenUsage::from`; `CacheTracker` treats 0 cached + intact prefix as `NoCacheSupport` (generic, not a Wafer denylist). | Usage always includes `prompt_tokens_details` on success, including streams. |
| Compaction vs warm prefix | **Partial** | Local summary compaction rewrites history (same as other Chat providers). | Compacted prefix is a new prefix; cache will miss until it warms. |

### B. Tools

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Client function tools | **Supported** | `ToolMode::Direct`; sanitizer keeps `tools[]` function entries; `tool_choice` from shared Chat mapping. | Function tools, `auto`/`none`/`required`/named, `parallel_tool_calls`. |
| Native / hosted / cloud tools | **N/A** | `hosted_tool_dialect: None`, `supports_backend_search = false`. | No hosted Chat tools. Responses `web_search` is client-executed. |
| Native tool search / deferred tools | **N/A** | None. | Not documented. |
| Strict schemas / `additionalProperties` / name length | **Partial** | Shared JSON Schema; no Wafer-specific `type: object` enforcement before send. | `parameters` must be `"type": "object"` or `tool_schema_invalid`. |
| Streaming tool-call deltas | **Supported** | `stream/chat_completions.rs` concatenates `index` fragments. | First delta id/name, later argument fragments. |
| Tool result caps / prefix-preserving truncation | **Partial** | Shared chat-state trim; not Wafer-specific. | Unspecified beyond 50 MiB body. |

### C. Models and capabilities

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Live `/models` vs curated vs intersection | **Partial** | Live ids are authoritative, but **capabilities are invented locally**. No fallback list when fetch fails (empty Wafer picker). Public list is unused without a key. | Catalog is source of truth including `wafer.*`. Key optional for listing. |
| Context window | **Missing** (wrong values) | Heuristics + 200k fallback; ignores `max_model_len` / `wafer.context_length`. See §5.1. | Cards publish exact windows (1_048_576 / 262_144). |
| Max output | **Missing** | `max_completion_tokens` left `None`. | `wafer.max_output_tokens` on Kimi (131072), GLM-5.3-Flash (196608), GLM-5.3 (1048576). |
| Max request bytes | **Supported** | Chat Completions default 50 MiB. | 50 MiB uncompressed. |
| Multimodality | **Partial / wrong on GLM-5.3-Flash** | Default `model_accepts_images` true except GLM-5 text-family heuristic. `GLM-5.3-Flash` is treated as text-only; non-vision DeepSeek V4 Flash is treated as vision. Catalog `supports_vision` unused. | Per-model `wafer.capabilities.vision`. Silent strip on non-vision. |
| Reasoning efforts | **Missing** | Catalog clears efforts; adapter **strips** `reasoning_effort`. | First-class; per-model menu + default. |
| Verbosity / summaries | **N/A** | `supports_reasoning_summary_parameter = false`. | Chat returns `reasoning_content`, not summaries. Responses hides reasoning text. |
| Structured output | **Partial** | Shared `response_format` / `json_schema` on `ConversationRequest` is not Wafer-blocked, but there is no catalog gate on `json_schema` / `json_object`. | All current cards advertise Chat `json_object` + `json_schema`. |
| Streaming + reasoning deltas | **Supported** | `delta.reasoning_content` → `SamplingChannel::Reasoning`; usage `reasoning_tokens`. | Same field names. |
| Service tiers / `/fast` | **N/A** | `service_tier` stripped (correct). | No service-tier field. Fast variants are **model ids** (`…-Fast`, `GLM-5.3-Flash`). |
| Default / coding model | **Missing** | No recommended default; picker is whatever live `/models` returned. | Docs examples use `GLM-5.3`. No official “coding default”. |

### D. Compaction and history

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Local summary compaction | **Supported** | Shared Grok Build compaction. | No remote compact API. |
| Provider remote compact | **N/A** | — | Not documented. |
| Opaque history items | **N/A** | Denied profile; Chat `reasoning_content` is plaintext replay. | No encrypted reasoning / stored responses. |
| Cross-provider switch | **Supported** | Export boundary denied; plaintext only. | N/A |
| Auxiliary summarizer routing | **Supported** | Explicit route; Wafer key not inherited by xAI/Codex auxiliaries. Effort gated off by catalog today. | N/A |

### E. Auth, isolation, live switch

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Credential store / env / trusted hosts | **Supported** with a US-host gap | `wafer::api_key`, `WAFER_API_KEY`, stored keys only to `pass.wafer.ai`. Env key may follow `OPENGROK_WAFER_API_BASE_URL`. | Also documents `us.pass.wafer.ai` and BAA URLs. |
| 401 refresh | **Supported** (fail closed) | No refresh; surface 401. | API-key only; `invalid_api_key`. |
| Logout | **Supported** | Clear `wafer::api_key` only. | N/A |
| FIFO live mutation | **Supported** | Pager `UpdateWaferApiKey` / `RebindWaferModel`; queued prompts paused. | N/A |
| Export boundary | **Supported** | Denied + tests. | ZDR; no cross-provider fallback. |
| Hosted-search / image-gen routing | **Supported** (off) | No native search; image gen stays xAI/Codex explicit routes. | No Wafer image-gen API. |

### F. Wire protocol

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Chat Completions | **Supported** | Only enabled backend. | Primary API. |
| Responses / Messages | **N/A (intentionally unused)** | Profile disables both. | Compatibility APIs; Chat has the widest feature set (vision + visible reasoning). |
| SSE / unknown events | **Supported** | Chat chunk parser; extra fields ignored via serde. | Extra response fields: “ignore fields you don't use.” |
| Request sanitization | **Partial / stale** | Strips `service_tier` + `model_id` (good) **and** `reasoning_effort` (stale vs 2026 docs). Does not strip `search_parameters` / `x-grok-*` body (headers already stripped). | Does not reject unknown fields; `reasoning_effort` is documented. |
| Code Mode transport | **N/A** | `Unsupported`. | No `exec`/`wait`. Grammar/regex are constrained-decoding flags, not Code Mode. |

## 5. Gaps and issues

### P0

1. **Live catalog windows and limits are ignored — auto-compact fires on a fake 200k/1.00M window.**
   - **Current:** `WaferWireModel` deserializes only `id`. `curated_context_window` uses contains-match heuristics that miss the 2026 lineup (`GLM-5.3`, `GLM-5.3-Flash`, `MiniMax-M3.1-Flash`, `DeepSeek-V4-Pro`, `DeepSeek-V4.1-Flash*`, `Qwen3.8-27B`) and still encode **removed** ids (`Kimi-K2.6`, `GLM-5.1`). Tests lock `MiniMax-M3` and unknown ids at 200_000. Heuristic 1_000_000 also under-counts the published 1_048_576.
   - **Documented:** `max_model_len` / `wafer.context_length` / `wafer.max_output_tokens` on every card; “do not hard-code.”
   - **Effect:** GLM-5.3 coding sessions compact at ~200k tokens while the API still has ~1M left. Qwen is compacted 62k too early. This is a user-visible break, not a missing nicety.
   - **Direction:** Deserialize `max_model_len` (fallback `wafer.context_length`) and `wafer.max_output_tokens`; prefer a positive wire value over heuristics. Keep heuristics only as last-resort when both fields are missing. User `[model.*] context_window` still wins.
   - **Files:** `xai-grok-shell/src/wafer_models.rs` (and tests that currently assert 200k for unknown/MiniMax). Glue: none required if `ModelInfo.context_window` / `max_completion_tokens` already exist.

### P1

2. **`reasoning_effort` is stripped and the picker has no menu, while most live models reason by default.**
   - **Current:** `model_entry` sets `supports_reasoning_effort = false` and clears menus. `WaferProvider::sanitize_chat_request` sets `reasoning_effort = None`. Sampler test **requires** the strip. Auxiliary path would pass effort if the flag were true, then the adapter would still drop it.
   - **Documented:** First-class `reasoning_effort` / `reasoning.effort` / `thinking`. Catalog publishes `efforts` + `default`. Omitting the field applies the default (`GLM-5.3` **low**, `Qwen3.8-27B` **high**, `DeepSeek-V4-Flash-0731-Fast` **low`). GLM-5.3/`Flash` still spend hidden tokens at `none`. Chat Completions `400 unsupported_value` for unknown tokens (docs explicitly name `minimal` as an example — yet DeepSeek-V4.1 **lists** `minimal` and `xlow`).
   - **Direction:** Stop stripping `reasoning_effort` (still strip `service_tier` + `model_id`). Populate `reasoning_efforts` from `wafer.capabilities.reasoning_effort.efforts`. If `default` is present, set `reasoning_effort` to that value **or** leave unset with `reasoning_effort_server_default = true` so the server default applies (prefer unset + server default so Wafer can change defaults without a client cut). Filter the menu to parseable tokens; map `xlow` → `Low` until a shared `Xlow` exists (do **not** send the raw `xlow` string unless `ReasoningEffort` grows). Never send `thinking` (Z AI’s object) or OpenRouter nested `reasoning` on Wafer. Surface the GLM-5.3 `none` warning in model notice copy if cheap.
   - **Files:** `wafer_models.rs`, `WaferProvider::sanitize_chat_request`, sampler test `wafer_sanitizes_internal_message_metadata_and_keeps_function_tools`. Glue: optional `ReasoningEffort::Xlow` in `types.rs` (lead-owned).

3. **Vision is not catalog-driven; GLM-5.3-Flash is blocked and some non-vision models look multimodal.**
   - **Current:** ACP `acceptsImages` uses `model_image_input::acp_accepts_images`. `is_text_only_glm5_model("GLM-5.3-Flash")` is **true** (5.3 + `-flash` is still the text family). Live card: `supports_vision: true`. Conversely `DeepSeek-V4-Flash-0731-Fast` has `vision: false` but is not in the GLM denylist, so ACP defaults to images-on; Wafer **silently strips** those parts.
   - **Documented:** Branch on `wafer.capabilities.vision` / `supports_vision`. Silent drop on non-vision; hard fail for video/audio on non-accepting vision models.
   - **Direction:** Prefer a catalog-owned vision flag on Wafer entries (and teach ACP/session image gates to honor it for `ModelProvider::Wafer` before the GLM slug heuristic). Do not weaken the Z AI/Fireworks GLM-5 text-only heuristic globally.
   - **Files:** `wafer_models.rs`; `model_image_input.rs` and/or `agent/config.rs` ACP meta (image gate is shared — **lead glue** if a `ModelInfo` vision field is added). Session `current_model_accepts_images` currently keys only on slug.

4. **US regional host is documented but not trusted for stored keys.**
   - **Current:** `is_trusted_api_base_url` allows only `https` + host `pass.wafer.ai`. `OPENGROK_WAFER_API_BASE_URL=https://us.pass.wafer.ai/v1` with a Settings-stored key sends **no** credential (env key still works).
   - **Documented:** `https://us.pass.wafer.ai` for US-only serving.
   - **Direction:** Trust `us.pass.wafer.ai` the same way (HTTPS only). Do **not** trust arbitrary `*.wafer.ai` or BAA hostnames. BAA URLs stay env-key + explicit base URL.
   - **Files:** `wafer_models.rs` (`is_trusted_api_base_url` + tests).

### P2

5. **No last-known / curated fallback when `/models` fails.** Z AI/RunInfra keep a hosted fallback; Wafer returns `Ok(None)` without a key and errors on HTTP failure, leaving an empty picker. Direction: optional stale-catalog cache keyed by credential fingerprint (not a hardcoded id list). Files: `wafer_models.rs` / `models.rs`.

6. **Cache hit rate is not optimized or documented for Wafer.** Automatic cache works, but there is no Wafer-specific guidance in compaction to keep tool JSON + system prompt byte-stable, and `/cache` will show `NoCacheSupport` whenever Wafer reports 0 (eviction, first replica, or missing details). Direction: no new wire fields; keep prefix stable (shared compaction policy) and rely on `cached_tokens`. Measure via `/cache` after a two-turn Wafer session.

7. **`max_tokens` omitted → Wafer’s large default can 402 prepaid accounts and starve GLM-5.3 answers.** Docs: omitted `max_tokens` uses up to 65_536 or half window; credit check uses that estimate. GLM-5.3 hidden reasoning needs headroom. Direction: once `wafer.max_output_tokens` is ingested, set `ModelInfo.max_completion_tokens` when present; consider a conservative default for GLM-5.3 if still unset. Shared `max_tokens` mapping already exists.

8. **Fork comments/user-guide still say “ids only” / “no Responses API”.** Implementation comments and `11-custom-models.md` are stale. Direction: later docs wave; not a runtime bug.

### P3

9. `wafer.display_name` unused (picker shows raw id).  
10. Catalog fetch requires a key even though the list is public (acceptable; invalid key 401s).  
11. `parallel_tool_calls` not a `ChatCompletionRequest` field (Wafer default is fine).  
12. Kimi-K3 `grammar`/`regex` flags are unused — **do not** map them to Code Mode.  
13. GLM-5.2 ignores temperature/top_p/penalties; sending them is harmless.  
14. Do not send `Wafer-ZDR` (wrong value 400s).  
15. Compatibility Responses/Messages backends are unused by design.

## 6. Cache strategy recommendation

Wafer is **automatic implicit prefix caching**. There is no explicit breakpoint, no `prompt_cache_key`, and no TTL API.

Open Grok should:

1. Send ordinary Chat Completions with a **stable prefix**: system instructions, then tool JSON (same order/bytes), then history, then the new user turn.
2. **Never** emit `cache_control`, Codex `prompt_cache_key`, or `x-grok-*` affinity headers.
3. Rely on `usage.prompt_tokens_details.cached_tokens` (already mapped by `TokenUsage::from`). Confirm a hit in `/cache` after turn 2 of a Wafer session.
4. Treat local compaction as a deliberate cache break; after compact, the new summary becomes the prefix to keep stable.
5. Prefer data-URI images on vision models (URL fetch failures 400; processed media may sit in the same in-memory cache).
6. Sticky replica routing is entirely server-side; do not invent a session header.

Measure: `/cache` overall hit rate on a Wafer-only session with unchanged tools; expect `cached_tokens` close to system+tools+prior turns when the gap is short. Long idle → eviction → `NoCacheSupport` or `PartialHit` is expected, not a client bug.

## 7. Tool strategy recommendation

- **Keep client function tools only** (`ToolMode::Direct`). This matches every current card (`capabilities.tools: true`, `chat_completions.tools` / `tool_streaming: true`).
- **Do not** declare a hosted-tool dialect. Responses `web_search` is a client function the app must execute; Chat Completions has no hosted search. Open Grok’s existing client `web_search` (xAI/Perplexity selection via `WebSearchSourceTarget::Wafer`) is the right opt-in, not a Wafer native tool.
- **Do not** add tool-search / deferred tools.
- Ensure tool `parameters` are JSON Schema objects with `"type": "object"` (shared sanitizer if missing).
- Keep streaming tool-call assembly as-is.
- Code Mode stays `Unsupported`. Kimi-K3 `grammar: true` is constrained decoding, not V8 `exec`/`wait`.

## 8. Catalog / capability recommendation

1. **Live `/models` remains authoritative for the id set** (no static allowlist that can hide a new MiniMax/Qwen).
2. **Parse the `wafer` object** (and top-level `max_model_len` / `supports_vision` / `zdr_supported`):
   - `context_window` ← first positive of `max_model_len`, `wafer.context_length`, else heuristic, else 200_000.
   - `max_completion_tokens` ← positive `wafer.max_output_tokens`.
   - `name` ← `wafer.display_name` if non-empty.
   - `supports_reasoning_effort` / `reasoning_efforts` ← `wafer.capabilities.reasoning_effort` (skip unknown tokens; do not fail the whole card).
   - Vision ← `supports_vision == true` or `wafer.capabilities.vision == true`.
3. **Stop hard-coding 2025 ids.** Heuristics become fallback only.
4. **Do not enable Responses or Messages** for Wafer in Open Grok. Chat Completions is the only backend that returns vision + `reasoning_content`. Adding Responses would drop visible reasoning and silently drop images.
5. **Do not infer provider from slugs** (`GLM-5.3` is also a Z AI model). Catalog keys stay `wafer:{id}` with `provider = Wafer`.
6. Recommended picker default (if one is needed later): live `GLM-5.3` or `GLM-5.3-Flash` for coding cost/latency; `Kimi-K3` when grammar/tools+vision matter. Do not freeze a default in code until product asks — the live list churns.
7. `xlow`: map to `Low` in the Wafer catalog mapper **or** add a shared effort token (lead). Never send an unparsed string.
8. `minimal`: only offer it when the **Wafer card lists it** (DeepSeek-V4.1). Docs’ Chat Completions warning about `minimal` → 400 applies to models that do **not** list it.

## 9. Compaction recommendation

- **Local summary compaction only.** Wafer has no remote compact and no opaque carriers.
- After compact, the summary is the new stable prefix (cache miss once, then warm).
- Cross-provider: plaintext fallback; never replay another provider’s encrypted reasoning / `previous_response_id`.
- Auxiliary summarizer must keep the Wafer API key and Chat Completions backend; do not inherit xAI/Codex credentials. Once reasoning menus exist, auxiliary can use `auxiliary_reasoning_effort` (Low default for non-xAI/Codex).
- Context-window correctness (gap #1) is a compaction prerequisite: the compact threshold is derived from `ModelInfo.context_window`.

## 10. Non-goals / do-not-copy

- Do **not** send `x-grok-*` headers, doom-loop opt-in, xAI session tokens, or Codex OAuth.
- Do **not** send Codex `prompt_cache_key`, `x-codex-turn-state`, `previous_response_id`, or `store: true`.
- Do **not** send Z AI `thinking: {type, clear_thinking}` on Wafer (even though Wafer accepts a simpler `thinking` object). Use `reasoning_effort`.
- Do **not** send OpenRouter nested `reasoning: {effort}` **in addition to** `reasoning_effort` (Wafer treats them as equivalent; one field is enough and matches Chat Completions docs).
- Do **not** enable Code Mode because Kimi-K3 advertises `grammar`.
- Do **not** treat Responses `web_search` as hosted search.
- Do **not** use Wafer as an xAI export path (`XaiServicePolicy::Denied`).
- Do **not** infer `ModelProvider::Wafer` from `pass.wafer.ai` on a custom `[model.*]` row that the user marked `provider = "custom"`.
- Do **not** send stored `wafer::api_key` to non-trusted hosts (including user-typed proxies). Env override is the escape hatch.
- Do **not** send `Wafer-ZDR` unless it is exactly `required`; omitting it is the documented default.
)
