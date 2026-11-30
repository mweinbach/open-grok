# Z AI / GLM — gap analysis

Research date: 2026-11-30. Public docs fetched from [docs.z.ai](https://docs.z.ai) via Exa (`web_search_exa` + `web_fetch_exa`). No live `GET /models` call was made (no Z AI credential in this environment). Dedicated OpenAPI page `https://docs.z.ai/api-reference/models/list` returned 404.

## 1. Scope

| Axis | Open Grok value |
| --- | --- |
| Identity | `ModelProvider::Zai` (`"zai"` / display `"Z AI"`). Never inferred from a `glm-*` slug or `api.z.ai` URL. |
| Profile | `ProviderProfile::ZAI` |
| Backend | `ApiBackend::ChatCompletions` only (`responses: None`, `messages: false`, `google_ai_studio: false`) |
| Dialect | none (plain OpenAI-compatible Chat Completions) |
| Adapter | `ZaiProvider` in `crates/codegen/xai-grok-sampler/src/provider.rs` (credential-free) |
| Catalog | `crates/codegen/xai-grok-shell/src/zai_models.rs` — live `GET {base}/models` is authoritative when non-empty; curated fallback otherwise |
| Default base URL | `https://api.z.ai/api/coding/paas/v4` (`ZAI_API_BASE_URL`). Override: `OPENGROK_ZAI_API_BASE_URL` |
| Also trusted | `https://api.z.ai/api/paas/v4` (standard API). Host check is `https` + `api.z.ai` only |
| Auth store | `$OPENGROK_HOME/auth.json` scope `zai::api_key` (`ZAI_API_KEY_SCOPE`). Env: `ZAI_API_KEY` (wins over stored). Stored keys are sent **only** when `is_trusted_api_base_url` is true |
| Session auth | `BuiltInSessionAuthKind::ApiKeyOnly`. No OAuth, no 401 refresh |
| Hosted tools | `hosted_tool_dialect: None` |
| Native web search | `false` |
| Code Mode | `CodeModeTransport::Unsupported` |
| Request metadata | `RequestMetadataPolicy::StandardHeadersOnly` (strips `x-grok-*`) |
| xAI services | `XaiServicePolicy::Denied` (closes monotonic `ever_used_codex` export boundary) |
| Login | `/login zai`, Settings → Z AI API key (`set_zai_api_key` / `clear_zai_api_key`) |

Vendor also documents two extra protocols Open Grok does **not** use:

| Protocol | Base URL | Coding Plan note |
| --- | --- | --- |
| OpenAI Chat Completions (Coding Plan) | `https://api.z.ai/api/coding/paas/v4` | Default Open Grok route. Correct for plan quota. |
| OpenAI Chat Completions (standard) | `https://api.z.ai/api/paas/v4` | Pay-as-you-go / usage bundles. Trusted host. |
| OpenAI Responses | `https://api.z.ai/api/v1` | Documented, but Coding Plan subscribers (including expired) are currently Chat Completions only. |
| Anthropic Messages | `https://api.z.ai/api/anthropic` | Same Coding Plan restriction. |

Sources: [GLM-5.3 How to Use](https://docs.z.ai/guides/llm/glm-5.3), [Coding Plan Quick Start](https://docs.z.ai/devpack/quick-start), [API Key Management](https://docs.z.ai/devpack/notice/api-key-management) (2026-10-16).

## 2. Code map

| Layer | Symbol / path |
| --- | --- |
| Provider enum | `ModelProvider::Zai` — `xai-grok-sampling-types/src/types.rs` |
| Profile | `ProviderProfile::ZAI` (`code_mode_transport: Unsupported`, `hosted_tool_dialect: None`, `native_web_search: false`, `StandardHeadersOnly`, `ApiKeyOnly`, `XaiServicePolicy::Denied`) |
| Adapter | `ZaiProvider::sanitize_chat_request` — drops `service_tier` and per-message `model_id`; if `reasoning_effort` is `Some`, sets `thinking = ChatThinkingMode::enabled()` (`type: enabled`, `clear_thinking: false`) |
| Registry | `PROVIDER_REGISTRY[8]`, `provider_adapter(ModelProvider::Zai)` |
| Thinking wire type | `ChatThinkingMode` / `ChatThinkingType` — only Z AI serializes `thinking` on Chat Completions |
| Catalog | `ZaiModelsClient::query` → `GET {base}/models` Bearer, 10s timeout. Empty/error → `FALLBACK_MODEL_IDS`. Credential fingerprint (blake3) invalidates stale catalogs |
| Catalog merge | `ModelManager::refresh_zai_models` / `apply_zai_credential_change` / `clear_zai_models`; `resolve_model_catalog_with_provider_catalogs_and_wafer` |
| Reasoning menu | `zai_reasoning_efforts()` — Low/Medium/High/Max, High default, for any id matching `KNOWN_REASONING_MODEL_PREFIXES` (`glm-4.5`, `glm-4.6`, `glm-4.7`, `glm-4-32b`, `glm-5`) |
| Windows | `curated_limits`: `glm-5.3`/`glm-5.2` → 1_000_000 + max 131_072; `glm-4-32b` or `128k` → 128_000; other `glm-5`/`glm-4.7`/`glm-4.6`/`glm-4.5`/`glm-4` → 200_000; unknown → 200_000. Positive wire `context_window` / `context_length` / `max_model_len` wins |
| Vision gate | `model_image_input::is_text_only_glm5_model` — `glm-5`, `glm-5.1`, `glm-5.2`, `glm-5.3` (+ suffixes, Fireworks `glm-5p2`) are text-only; `glm-5v` / `*v*` / `*vl*` / `*vision*` stay multimodal |
| Auth | `read_zai_api_key` / `store_zai_api_key` / `clear_zai_api_key`; `select_api_key` (env then trusted stored); `ZaiModelsClient::has_usable_api_key` |
| 401 | `sampler_turn.rs` `ModelProvider::Zai` arm: log and return `false` (no refresh) |
| Tools | Client `ToolDefinition::function` only. `supports_backend_search = false`, `supports_standalone_web_search = Some(false)`, `tool_mode = Direct` |
| Cache reporting | Shared Chat Completions `Usage.prompt_tokens_details.cached_tokens` → `TokenUsage.cached_prompt_tokens`. Client injects `stream_options.include_usage: true` |
| Reasoning replay | `conversation_to_chat_messages` folds Reasoning siblings into the following assistant's `reasoning_content` |
| Tests | `zai_models.rs` `mod tests`; `provider.rs` `zai_sanitizes_internal_metadata_but_keeps_reasoning_and_function_tools`, `zai_thinking_follows_reasoning_effort`; `model_image_input.rs` GLM-5 family tests; `agent/models/tests.rs` Z AI merge |

`ZaiProvider` does **not** remap `reasoning_effort` per model, clamp `tool_choice`, rewrite `response_format`, set `tool_stream`, or send `Accept-Language`.

Fallback ids today: `glm-5.3`, `glm-5.2`, `glm-5-turbo`, `glm-5.1`, `glm-5`, `glm-4.7`, `glm-4.6`, `glm-4.5`, `glm-4-32b-0414-128k`. Missing from fallback: `glm-5.4`, `glm-5.3-flash`, `glm-5.3-flashx`, `glm-5v` / `glm-5v-turbo`.

## 3. Public contract (2026)

Fetched pages (canonical URLs; content as of fetch):

- **Auth / endpoints.** Bearer `Authorization: Bearer <key>`. Optional `Accept-Language: en-US,en`. Standard API base `https://api.z.ai/api/paas/v4`. Coding Plan Chat Completions `https://api.z.ai/api/coding/paas/v4`. [Introduction](https://docs.z.ai/api-reference/introduction), [HTTP calls](https://docs.z.ai/guides/develop/http/introduction), [Key management (2026-10-16)](https://docs.z.ai/devpack/notice/api-key-management).
- **Key types.** Standard API keys bill account balance; Personal/Team Coding Plan keys bill plan quota **regardless of endpoint** for keys created 2026-10-16 onward. Legacy Compatible keys still bill by endpoint. Using a Standard key in a coding tool does **not** consume plan quota. [Key management](https://docs.z.ai/devpack/notice/api-key-management).
- **Chat Completions.** `POST /paas/v4/chat/completions` (or Coding Plan `/api/coding/paas/v4/chat/completions`). Text vs vision request schemas. Streaming SSE + `data: [DONE]`. [Chat Completion](https://docs.z.ai/api-reference/llm/chat-completion).
- **Thinking.** `thinking.type`: `enabled` \| `disabled`. GLM-5.3 / GLM-5.3-Flash: thinking **cannot** be disabled (400 if `disabled`). GLM-5.2/5.1/5/4.6: auto-decide when enabled. GLM-4.7: forced thinking when enabled. [Thinking Mode](https://docs.z.ai/guides/capabilities/thinking-mode), [Deep Thinking](https://docs.z.ai/guides/capabilities/thinking), [GLM-5.3](https://docs.z.ai/guides/llm/glm-5.3).
- **`reasoning_effort`.** GLM-5.2+: `max` (vendor default), `xhigh`, `high`, `medium`, `low`, `minimal`, `none`. **GLM-5.3 / Flash on standard API:** only `low` / `high` / `max`; any other value errors. **Coding Plan:** GLM-5.3/Flash map `none`/`minimal`/`low` → `low`; `medium`/`high` → `high`; `xhigh`/`max` → `max`. GLM-5.2: `none`/`minimal` skip thinking; `low`/`medium` → `high`; `xhigh` → `max`. [Chat Completion schema](https://docs.z.ai/api-reference/llm/chat-completion), [Deep Thinking](https://docs.z.ai/guides/capabilities/thinking).
- **Preserved / interleaved thinking.** Replay unmodified, ordered `messages[].reasoning_content`. `thinking.clear_thinking`: `false` keeps prior thinking (default GLM-5.4+ everywhere; default on Coding Plan for earlier models). `true` drops historical thinking. Interleaved thinking between tool calls is on by default. [Thinking Mode](https://docs.z.ai/guides/capabilities/thinking-mode).
- **Context cache.** Automatic / implicit. No `cache_control`, no `prompt_cache_key`, no TTL knob. Hits reported as `usage.prompt_tokens_details.cached_tokens`. Cached input billed cheaper (Coding Plan cached-input multiplier; guide says typically ~50% of standard input). Identical prefix + preserved `reasoning_content` raise hit rate. [Context Caching](https://docs.z.ai/guides/capabilities/cache).
- **Client tools.** `tools[].type = function`, max 128, name `^[a-zA-Z0-9_-]{1,64}$`. `tool_choice` **only `auto`**. [Function Calling](https://docs.z.ai/guides/capabilities/function-calling).
- **Hosted tools (Chat Completions).** OpenAPI also lists `retrieval` and `web_search` tool schemas (`search_engine: search_pro_jina`, count 1–50, domain/recency filters). Response may include `web_search[]`. Standalone `POST /paas/v4/web_search`. [Chat Completion](https://docs.z.ai/api-reference/llm/chat-completion), [Web Search](https://docs.z.ai/guides/tools/web-search), [Web Search API](https://docs.z.ai/api-reference/tools/web-search).
- **Stream tool calls.** `stream=true` + `tool_stream=true` streams function-call argument deltas. Supported GLM-5.3/5.2/5.1/5/4.7/4.6 (OpenAPI); stream-tool guide still mentions 4.6/4.7/5. [Stream Tool Call](https://docs.z.ai/guides/tools/stream-tool), [Migrate to GLM-5.3](https://docs.z.ai/guides/overview/migrate-to-glm-new).
- **Structured output.** `response_format.type` ∈ `text` \| `json_object` only. Schema is described in the system prompt, not `json_schema`. [Structured Output](https://docs.z.ai/guides/capabilities/struct-output), Chat Completion OpenAPI.
- **Sampling.** `temperature` ∈ `[0.0, 1.0]` default `1.0`; `top_p` ∈ `[0.01, 1.0]` default `0.95`; `max_tokens` max `131072` for the 5.x/4.7/4.6 series; `do_sample`; `stop` (OpenAPI says max 4 items, text says one stop word).
- **Models (Coding Plan, 2026-11).** Plans support **GLM-5.4, GLM-5.3, GLM-5.3-Flash**. FlashX is **not** on the plan. [Coding Plan overview](https://docs.z.ai/devpack/overview), [FAQ](https://docs.z.ai/devpack/faq).
- **GLM-5.4.** Loop Transformer; **video / image / text / file** in; text out; **1M** context; **128K** max out. Coding Plan live; “Model API will be made available upon completion of the security assessment.” [GLM-5.4](https://docs.z.ai/guides/llm/glm-5.4).
- **GLM-5.3.** Text-only; 1M / 128K; forced thinking; efforts `low`/`high`/`max`, vendor default **`max`**, coding recommendation **`max`**. [GLM-5.3](https://docs.z.ai/guides/llm/glm-5.3).
- **GLM-5.3-Flash / FlashX.** Native multimodal (video/image/text/file); 1M / 128K; forced thinking; recommended `temperature: 1`, `top_p: 0.95`, `reasoning_effort: max`, `thinking.clear_thinking: false`, `stream` + `tool_stream`. Image via `content[].type = image_url`. [GLM-5.3-Flash](https://docs.z.ai/guides/vlm/glm-5.3-flash).
- **GLM-5.2.** Text-only; 1M / 128K. [GLM-5.2](https://docs.z.ai/guides/llm/glm-5.2).
- **GLM-5.1 / GLM-5 / GLM-4.7 / GLM-4.6.** 200K context (overview table). [Models overview](https://docs.z.ai/guides/overview/overview).
- **GLM-5V-Turbo.** Vision coding VLM; 200K / 128K; image/video/file. [GLM-5V-Turbo](https://docs.z.ai/guides/vlm/glm-5v-turbo).
- **Coding Plan MCP (exclusive, not Chat Completions hosted tools).** Remote MCP: Web Search (`webSearchPrime` at `https://api.z.ai/api/mcp/web_search_prime/mcp`), Web Reader, Zread, Vision Understanding. Billed in plan credits. [Quick Start](https://docs.z.ai/devpack/quick-start), [Web Search MCP](https://docs.z.ai/devpack/mcp/search-mcp-server).
- **Responses / Messages.** Documented for GLM-5.3, but: “If you have previously subscribed to a GLM Coding Plan, including an expired subscription, you can currently access the model API only through the OpenAI Chat Completion-compatible protocol.” [GLM-5.3](https://docs.z.ai/guides/llm/glm-5.3).
- **No Code Mode / exec / wait** grammar in public Chat Completions docs.
- **No explicit prompt cache API** (no Anthropic `cache_control`, no OpenAI `prompt_cache_key`).
- **GET /models.** No current dedicated docs page (404). Open Grok’s tests encode live shape `{id, object, created, owned_by}` with no window fields.

## 4. Capability matrix

Legend: **Supported** / **Partial** / **Missing** / **N/A**.

### A. Prompt caching

| Capability | Score | Code | Docs |
| --- | --- | --- | --- |
| Implicit prefix caching | **Partial** | Stable system/tools/history is accidental (local compaction can rewrite prefix). `clear_thinking: false` helps. No Z AI-specific prefix pinning | Automatic recognition of identical/similar prefix. [cache](https://docs.z.ai/guides/capabilities/cache) |
| Explicit `cache_control` | **N/A** | Not sent | Not documented |
| Automatic provider-side cache | **Supported** (vendor) / **Partial** (Open Grok) | Hits flow through shared `cached_tokens` if the stream usage chunk includes `prompt_tokens_details` | Automatic; `usage.prompt_tokens_details.cached_tokens` |
| Session affinity / `prompt_cache_key` | **N/A** | `ZaiProvider.prompt_cache_key` is default `None` (Chat, no Responses dialect) | No session-id cache key |
| Sticky routing / `x-grok-*` | **N/A** | Standard headers only; `x-grok-*` stripped | Must not send xAI headers |
| Cache TTL / retention knobs | **N/A** | — | “Reasonable time limits”; no client TTL |
| Reporting `cached_tokens` | **Supported** | `Usage` → `TokenUsage.cached_prompt_tokens`; `/cache` UI consumes it | `prompt_tokens_details.cached_tokens` |
| Compaction vs warm prefix | **Partial** | Local summary compaction rewrites history | Cache needs identical prefix + unmodified `reasoning_content` |

### B. Tools

| Capability | Score | Code | Docs |
| --- | --- | --- | --- |
| Client function tools | **Supported** | `ToolDefinition::function`; adapter keeps `tools` | Function tools, max 128, name ≤ 64 |
| Parallel tool calls | **Partial** | Stream assembler handles multiple `tool_calls` | Arrays of tool calls; no explicit `parallel_tool_calls` flag |
| `tool_choice` | **Partial** | Maps Auto/None/Required/Function; adapter does not clamp | **Only `auto`** |
| Hosted `web_search` / `retrieval` | **Missing** | `hosted_tool_dialect: None`, `supports_backend_search: false` | OpenAPI `WebSearchToolSchema` / `RetrievalToolSchema`; Chat `web_search` results |
| Standalone Web Search API | **Missing** | Not called | `POST /paas/v4/web_search` |
| Coding Plan MCP search/reader | **N/A** (user MCP) | Generic MCP path can attach them if the user configures | Exclusive remote MCP; not a Chat Completions tool |
| Native tool-search / deferred tools | **N/A** | — | Not documented |
| Strict JSON Schema tools | **Partial** | Parameters passed through | JSON Schema object; no `strict` / `additionalProperties` policy documented |
| Streaming tool-call deltas | **Partial** | Parser already concatenates `delta.tool_calls` | Default `tool_stream: false`; enable for incremental args |
| Result size caps | **Partial** | Shared tool output caps | Not Z AI-specific |

### C. Models and capabilities

| Capability | Score | Code | Docs |
| --- | --- | --- | --- |
| Live `/models` | **Supported** | Authoritative replace of ids | Endpoint exists; field list undocumented (404 on models OpenAPI) |
| Curated fallback | **Partial** | Nine GLM ids; no 5.4 / 5.3-flash | Coding Plan flagship set is 5.4 / 5.3 / 5.3-Flash |
| Intersection policy | **N/A** | Live **replaces** fallback (not intersect) | — |
| Context / max out | **Partial** | 5.3/5.2 = 1M/128K; 5.1/5/4.7/4.6 = 200K and **no** max-out; **5.4 → 200K** (wrong) | 5.4/5.3/5.3-Flash/5.2 = 1M/128K; 5.1/5/4.7/4.6 = 200K |
| Text vs vision | **Partial / bug** | `is_text_only_glm5_model` treats **all `glm-5.3*`** as text-only | 5.3 text-only; **5.3-Flash and 5.4 are multimodal** |
| Image / PDF / audio / video | **Partial** | Image path exists for non-text-only slugs; video/file not first-class | Flash/5.4/5V: image, video, file |
| Reasoning efforts | **Partial** | One menu (low/medium/high/max, default high) for all `glm-5*` | 5.3: low/high/max only, default **max**; 5.2 maps low/medium |
| Structured output | **Partial / hazardous** | `json_schema` → `response_format.type = json_schema` | Only `json_object` |
| Streaming + reasoning deltas | **Supported** | `delta.reasoning_content` → Reasoning channel | `reasoning_content` in stream |
| Service tiers / `/fast` | **N/A** | `service_tier` stripped | No Grok-style tier. FlashX is a separate model id (not on Coding Plan) |
| Default / coding model | **Partial** | Fallback lists 5.3 first; effort default high | Vendor coding default: 5.3/5.4 + `reasoning_effort: max` |

### D. Compaction and history

| Capability | Score | Code | Docs |
| --- | --- | --- | --- |
| Local summary compaction | **Supported** | Shared compaction host | N/A |
| Provider remote compact | **N/A** | — | Not documented |
| Opaque history | **N/A** | Plaintext `reasoning_content` | Must replay **unmodified** thinking text, not encrypted items |
| Cross-provider | **Supported** | Denied xAI export; adapters drop `thinking`; no Z AI opaque items | Never replay Z AI thinking blobs as another vendor’s encrypted reasoning |
| Auxiliary summarizer routing | **Partial** | Inherits active provider unless user picks otherwise; json_schema on Z AI is unsafe | json_object only |

### E. Auth, isolation, live switch

| Capability | Score | Code | Docs |
| --- | --- | --- | --- |
| Credential store / env | **Supported** | `zai::api_key`, `ZAI_API_KEY`, env wins | Bearer API key |
| Trusted hosts | **Supported** | `https` + `api.z.ai` only | `api.z.ai` Chat / (if enabled) anthropic + `/api/v1` |
| Standard vs Coding Plan keys | **Missing** | Single scope; default Coding Plan URL | Keys are **not** interchangeable after 2026-10-16 |
| 401 refresh | **N/A** | Fail closed, no refresh | API keys do not rotate via OAuth |
| Logout | **Supported** | `clear_zai_api_key` + catalog clear | — |
| FIFO live mutation | **Supported** | Shared session rebuild / `apply_zai_credential_change` | — |
| Export boundary | **Supported** | `XaiServicePolicy::Denied` | Must not leak to xAI Imagine/relay |
| Hosted-search / image-gen routing | **Supported** (off) | Native search false; image gen not Z AI | GLM-Image is a separate vendor product; do not bind xAI Imagine |

### F. Wire protocol

| Capability | Score | Code | Docs |
| --- | --- | --- | --- |
| Chat Completions | **Supported** | Only advertised backend | Primary Coding Plan protocol |
| Responses | **Missing** (intentionally for plan) | `responses: None` | `https://api.z.ai/api/v1` — **blocked for Coding Plan subscribers** |
| Messages | **Missing** (intentionally for plan) | `messages: false` | `https://api.z.ai/api/anthropic` — same restriction |
| SSE unknown-event policy | **Supported** | Chat Completions stream (ignore extra fields via serde defaults) | Standard Event Stream + `[DONE]` |
| Sanitization | **Partial** | Drops `service_tier` / `model_id`; adds `thinking`; does not clamp effort, `tool_choice`, or `response_format` | 5.3 rejects illegal effort on standard API; `tool_choice` only auto; `json_object` only |
| Code Mode transport | **N/A** | `Unsupported` | No exec/wait |

## 5. Gaps and issues

### P0 — breaks

1. **`glm-5.3-flash` / `glm-5.3-flashx` classified as text-only.**
   - Current: `is_text_only_glm5_model` matches any `glm-5.3*` that is not `*v*`/`*vl*`/`*vision*`. Image reads return `TEXT_ONLY_MODEL_IMAGE_ERROR`. ACP `acceptsImages` is false.
   - Documented: GLM-5.3-Flash is the first native multimodal GLM-5 model (image/video/file). [GLM-5.3-Flash](https://docs.z.ai/guides/vlm/glm-5.3-flash).
   - Direction: Treat Flash/FlashX (and `glm-5.4`) as vision; keep `glm-5.3` (no flash suffix) text-only. Prefer catalog modality over a 5.3 prefix.
   - Files: `xai-grok-shell/src/model_image_input.rs`, tests there and in `zai_models.rs`; ACP meta in `agent/config.rs`.

2. **`response_format.type = json_schema` on Z AI.**
   - Current: `ConversationRequest.json_schema` → Chat Completions `ResponseFormat::JsonSchema`. Memory v2 capture and other structured-output callers inherit the active provider.
   - Documented: only `text` and `json_object`. Schema goes in the system prompt. [Structured Output](https://docs.z.ai/guides/capabilities/struct-output).
   - Direction: In `ZaiProvider::sanitize_chat_request`, map json_schema → `json_object` (and/or fold the schema into a system message). Do not send `json_schema`. Shared hook with a default no-op is better than a one-off if other Chat gateways share this limit.
   - Files: `ZaiProvider` (or shared sanitizer); tests in `xai-grok-sampler`; memory/auxiliary paths if they need a Z AI-safe format.

3. **GLM-5.3 family `reasoning_effort: "medium"` (and `none`/`minimal`/`xhigh`) on the standard API.**
   - Current: every reasoning GLM exposes Medium; adapter forwards the token unchanged. Default base is Coding Plan (vendor **maps** medium→high). `OPENGROK_ZAI_API_BASE_URL=https://api.z.ai/api/paas/v4` uses the standard API, which **errors** on anything but `low`/`high`/`max` for 5.3/Flash.
   - Documented: [Deep Thinking](https://docs.z.ai/guides/capabilities/thinking) (API vs Coding Plan mapping).
   - Direction: Per-model menus: 5.3/Flash → `low`/`high`/`max` only, default **`max`**. Never send illegal tokens. Do not rely on Coding Plan remapping.
   - Files: `zai_models.rs` (`zai_reasoning_efforts` → per-id menus); optional remap in `ZaiProvider::sanitize_chat_request`.

### P1 — missing capability

4. **Fallback catalog omits Coding Plan flagships `glm-5.4` and `glm-5.3-flash`.**
   - Current: fallback has 5.3/5.2/5.1/5/4.7/… Live `/models` can add them when the key works.
   - Documented: all plans support 5.4, 5.3, 5.3-Flash. [Coding Plan FAQ](https://docs.z.ai/devpack/faq).
   - Direction: Add those ids to `FALLBACK_MODEL_IDS`; keep live replace.
   - Files: `zai_models.rs`.

5. **`glm-5.4` curated window is 200_000 with no max-out.**
   - Current: `curated_limits` special-cases only 5.3/5.2 for 1M/128K; other `glm-5*` → 200K.
   - Documented: 5.4 is 1M / 128K and multimodal. [GLM-5.4](https://docs.z.ai/guides/llm/glm-5.4).
   - Direction: Prefix `glm-5.4` (and Flash) like 5.3/5.2. Most-specific-first.
   - Files: `zai_models.rs` `curated_limits`.

6. **Hosted `web_search` / `retrieval` and standalone Web Search API unused.**
   - Current: client functions only; `native_web_search: false`.
   - Documented: Chat Completions hosted `web_search` + `POST /paas/v4/web_search`. Coding Plan also has **separate** MCP servers (do not conflate).
   - Direction: If product wants native search on Z AI, add a Z AI hosted-tool dialect (not OpenAI’s, not xAI’s) behind profile flags. Default remains client tools. Do not send xAI/Codex search tools. MCP search stays user-configured.
   - Files: `ProviderProfile` (lead glue), `tool_surface.rs`, adapter; **not** a silent `native_web_search = true` copy of OpenAI.

7. **`tool_choice` not clamped to `auto`.**
   - Current: Required/None/Function can reach the wire.
   - Documented: only `auto`. [Function Calling](https://docs.z.ai/guides/capabilities/function-calling).
   - Direction: `ZaiProvider` forces `auto` when tools are present; drop `tool_choice` when no tools.
   - Files: `provider.rs` Z AI sanitizer + tests.

8. **`tool_stream` never sent.**
   - Current: no field on `ChatCompletionRequest`.
   - Documented: `tool_stream=true` with `stream=true` for incremental tool args on GLM-5.x/4.7/4.6.
   - Direction: Shared optional `tool_stream` on Chat Completions (default false / no-op). Z AI sets true when streaming with tools.
   - Files: `ChatCompletionRequest` (lead glue), `ZaiProvider` or client wrapper, stream tests.

9. **Video / file input for Flash / 5.4 / 5V.**
   - Current: image_url path for models that pass the vision gate; no first-class video/file parts.
   - Documented: `image_url` plus video/file modalities. [GLM-5.3-Flash](https://docs.z.ai/guides/vlm/glm-5.3-flash).
   - Direction: After fixing the text-only matcher, map existing image reads; file/video is a later multimodal item (shared conversation parts).
   - Files: `model_image_input.rs` first; multimodal parts only with lead-owned conversation types.

10. **Standard vs Coding Plan API keys undistinguished.**
    - Current: one `zai::api_key` scope; default Coding Plan URL. A Standard key on that URL bills **standard**, not plan quota (2026-10-16+).
    - Documented: [Key management](https://docs.z.ai/devpack/notice/api-key-management).
    - Direction: User-guide + login copy: which console tab the key must come from. Do not auto-detect billing. Optional later: separate scopes only if product requires both keys at once (isolation invariant still one provider).
    - Files: pager login copy (lead/UI); this wave: guide only.

11. **Responses / Messages backends.**
    - Current: Chat-only profile.
    - Documented: exist, but Coding Plan (Open Grok’s default customer) is Chat Completions only until Z.AI lifts that restriction.
    - Direction: **Do not** enable Responses/Messages for the default Coding Plan profile. Revisit only for Standard keys with an explicit backend, after vendor documents plan support.
    - Files: none until the vendor restriction lifts.

### P2 — cache / perf

12. **Effort default `high` vs vendor coding default `max`.** Adapter comment and catalog label call High “Z AI's recommended reasoning level for coding”; GLM-5.3 docs recommend `max` for coding. Stale.
13. **No cache-aware compaction policy.** Summaries rewrite the prefix and can strip/edit `reasoning_content`, which Z.AI says lowers cache hits and degrades Preserved Thinking.
14. **`tool_stream` default false** increases tool-call latency (see P1 #8).
15. **GLM-5.1 / GLM-5 / 4.7 / 4.6 max output 128K not set** (`max_completion_tokens: None`) even though Chat Completions OpenAPI lists 128K for that series.

### P3 — polish

16. Optional `Accept-Language: en-US,en` not sent.
17. `do_sample` not exposed (vendor default true).
18. Fallback still lists older `glm-4.5` / `glm-4-32b-0414-128k` that Coding Plan FAQ no longer highlights.
19. OpenAPI enum on Chat Completions text models does not yet list `glm-5.4` (guide does). Prefer live `/models` over the OpenAPI enum.
20. Stream-tool guide text still says “unique feature of GLM-4.6”; OpenAPI extends it to 5.x — treat OpenAPI + migrate-to-5.3 as newer.

## 6. Cache strategy recommendation

Z.AI cache is **automatic implicit prefix cache**. There is no explicit breakpoint and no session-affinity header.

Open Grok should:

1. Keep a **byte-stable** prefix: system prompt, tool JSON (order + names), and leading history.
2. Keep sending `thinking: { "type": "enabled", "clear_thinking": false }` on Coding Plan / agent turns so Preserved Thinking stays on and historical `reasoning_content` remains in the prefix (vendor: this **increases** cache hits).
3. Replay **unmodified, in-order** `reasoning_content` on assistant messages (`conversation_to_chat_messages` already folds siblings). Do not rewrite thinking in compaction.
4. Measure hits via existing `usage.prompt_tokens_details.cached_tokens` → `TokenUsage.cached_prompt_tokens` → `/cache`. First turn after a cold prefix may show 0; subsequent identical-prefix turns should climb.
5. Do **not** send Codex `prompt_cache_key`, `session-id` / `thread-id`, or `x-grok-*` cache headers.
6. Prefer local compaction that **appends** a summary after a frozen prefix rather than rewriting the whole transcript.

No new `ConversationRequest` cache field is required for Z AI.

## 7. Tool strategy recommendation

- **Keep client function tools as the default.** They match Z.AI’s documented `function` tools and Open Grok’s Direct `tool_mode`. Clamp `tool_choice` to `auto`. Cap remains 128 functions; names already match `[A-Za-z0-9_-]{1,64}`.
- **Enable `tool_stream: true` when `stream` and tools are set** so argument deltas match the parser Open Grok already has.
- **Do not enable native tool-search / deferred tools** — vendor has none.
- **Hosted `web_search` / `retrieval`:** optional follow-up dialect, Z AI-specific JSON (`web_search.enable`, `search_engine: search_pro_jina`, …). Must not reuse OpenAI or xAI hosted-tool schemas. Profile stays `native_web_search: false` until that dialect exists.
- **Coding Plan MCP** (Web Search / Web Reader / Zread / Vision) is a **user-configured remote MCP**, billed in plan credits. Document how to attach; do not auto-inject, and do not treat MCP as hosted Chat Completions tools.
- Interleaved thinking: keep reasoning blocks with tool calls (already required by Preserved Thinking).

## 8. Catalog / capability recommendation

| Model id | Role | Context / max out | Modality | Efforts (wire) | Default effort |
| --- | --- | --- | --- | --- | --- |
| `glm-5.4` | Coding Plan flagship | 1M / 128K | vision+file+video | treat as 5.3-class until vendor publishes a distinct menu (`low`/`high`/`max` safe) | `max` |
| `glm-5.3` | Flagship text coding | 1M / 128K | **text-only** | `low`/`high`/`max` only | `max` |
| `glm-5.3-flash` | Flagship multimodal; 3× plan quota vs 5.3 | 1M / 128K | **vision+file+video** | same as 5.3 | `max` |
| `glm-5.2` | Text 1M | 1M / 128K | text-only | UI may keep low/medium/high/max; wire may send them (vendor maps) | `max` or keep `high` |
| `glm-5.1`, `glm-5`, `glm-4.7`, `glm-4.6` | Fallback text | 200K / 128K | text | low/medium/high/max (4.6 hybrid default) | `high` is OK |
| `glm-5v` / `glm-5v-turbo` | VLM | 200K / 128K | vision | reasoning prefixes include `glm-5` | high/max |

Live `/models` stays **authoritative for ids**. Curated tables own windows, modality, and effort menus because the wire listing has no capability flags.

Recommended coding model: `glm-5.3` or `glm-5.4` when present; Flash when the user needs screenshots/GUI. Do not pick by slug in the sampler — catalog metadata only.

## 9. Compaction recommendation

- **Local summary compaction only.** Z.AI has no remote compact / encrypted-history carrier.
- Preserve a frozen prefix (system + tools + early turns) and **do not edit** `reasoning_content` when `clear_thinking` is false.
- Cross-provider switch: plaintext only. Drop `thinking`. Do not project Z AI reasoning into Codex/xAI opaque items.
- Auxiliary recap/memory/title: explicit Z AI route + credentials; if json_schema is required, convert per gap #2 before send.

## 10. Non-goals / do-not-copy

- Do **not** send `x-grok-*`, Codex `session-id` / `thread-id` / `prompt_cache_key`, or xAI search/Imagine credentials.
- Do **not** infer `ModelProvider::Zai` from `glm-*` (Fireworks serves `glm-5p2`; Wafer may list GLM ids).
- Do **not** enable Responses (`https://api.z.ai/api/v1`) or Messages (`https://api.z.ai/api/anthropic`) for Coding Plan keys until Z.AI documents plan support.
- Do **not** copy OpenAI hosted `web_search` or xAI web/X search onto this profile.
- Do **not** implement Code Mode `exec`/`wait` here (`Unsupported` is correct).
- Do **not** write to `~/.grok` or reuse xAI `auth.json` primary scope.
- Do **not** treat Coding Plan MCP servers as Chat Completions hosted tools.
- Do **not** send another provider’s opaque history to `api.z.ai`.
- Adapter stays **credential-free**; keys stay in shell `zai::api_key` / `ZAI_API_KEY`.
