# Google Gemini / AI Studio — parity gap analysis

Research date: 2026-11-30. Slice: `slice-11-gemini`. No Rust edits.

Public pages were fetched with Exa (`web_search_exa` + `web_fetch_exa`) from
`https://ai.google.dev/gemini-api/docs` and `https://ai.google.dev/api/`. Forum
threads are cited only as corroboration, never as the contract.

## 1. Scope

| Axis | Value |
| --- | --- |
| Identity | `ModelProvider::Gemini` (`"gemini"`, aliases `google_gemini`, `google-gemini`, `ai_studio`, `aistudio`, `gemini_api`) |
| Profile | `ProviderProfile::GEMINI` |
| Adapter | `GeminiProvider` in `xai-grok-sampler/src/provider.rs` |
| Backends | `ApiBackend::ChatCompletions` (catalog default) and `ApiBackend::GoogleAiStudio` (custom `[model.*]` / wizard) |
| Responses dialect | none |
| Hosted-tool dialect | none (`hosted_tool_dialect: None`) |
| Native web search flag | `false` |
| Code Mode | `CodeModeTransport::Unsupported` |
| Request metadata | `RequestMetadataPolicy::StandardHeadersOnly` (strips `x-grok-*`) |
| Session auth | `BuiltInSessionAuthKind::ApiKeyOnly` |
| xAI services | `XaiServicePolicy::Denied` (monotonic export boundary `ever_used_codex`) |
| Auth store | `$OPENGROK_HOME/auth.json` scope `gemini::api_key` |
| Env keys | `GEMINI_API_KEY`, alias `GOOGLE_API_KEY` |
| Auth schemes | Chat Completions: `AuthScheme::Bearer` (OpenAI-compat). Google AI Studio: `AuthScheme::XGoogApiKey` (`x-goog-api-key`) |
| Default base | `https://generativelanguage.googleapis.com/v1beta/openai` (`GEMINI_API_BASE_URL`) |
| Native REST base | `https://generativelanguage.googleapis.com/v1beta/` (`GET /v1beta/models`, `:generateContent` / `:streamGenerateContent?alt=sse`) |
| Override | `OPENGROK_GEMINI_API_BASE_URL` |
| Trusted host | HTTPS `generativelanguage.googleapis.com` only (`is_trusted_api_base_url`) |
| Login | `/login gemini` (also `google`, `ai-studio`, `aistudio`, `google-gemini`); Settings `gemini_api_key`; CLI `run_cli_gemini_login` / `run_cli_gemini_logout` |

Catalog keys are `gemini:{id}` (example `gemini:gemini-3.6-flash`). Provider
identity is on `ModelInfo.provider`, never inferred from a `gemini-*` slug.

## 2. Code map

### Identity and profile

- `crates/codegen/xai-grok-sampling-types/src/types.rs` — `ModelProvider::Gemini`, `ApiBackend::GoogleAiStudio`, `ProviderProfile::GEMINI` (`code_mode_transport: Unsupported`, `native_web_search: false`, `xai_services: Denied`).
- `ApiBackend::forwards_prompt_cache_key()` is **Responses-only**. Google AI Studio never sends `prompt_cache_key`.

### Adapter (credential-free)

- `GeminiProvider::sanitize_chat_request`:
  - `service_tier = None`
  - `thinking = None` (Z AI object; Gemini uses `reasoning_effort`)
  - per-message `model_id = None`
  - `reasoning_effort` through `normalize_gemini_reasoning_effort`
- `normalize_gemini_reasoning_effort`: `None` omitted (Gemini 3 cannot turn thinking off); `Minimal` rewritten to `Low` for `gemini-3.7-flash` and `gemini-3.1-pro-preview`; `Xhigh`/`Max`/`Ultra` → `High`.
- `gemini_rejects_minimal` is a **hardcoded two-id list**, not a live capability.
- Default `sanitize_headers` strips `x-grok-*`. No session-affinity headers. `prompt_cache_key()` returns `None`.

### Wire types and mapping

- `crates/codegen/xai-grok-sampling-types/src/google_ai_studio.rs` — `GenerateContentRequest` / `Content` / `Part` / `Tool` / `GenerationConfig` / `ThinkingConfig` / `UsageMetadata` / `FinishReason`.
- `Part` has `text`, `inline_data`, `function_call`, `function_response`, `thought: Option<bool>`. **No `thoughtSignature`.**
- `ThinkingConfig` has `thinking_budget` + `include_thoughts`. **No `thinkingLevel`.**
- `Tool` has only `function_declarations`. **No `googleSearch`, `codeExecution`, `urlContext`, `fileSearch`, `computerUse`, `googleMaps`.**
- `UsageMetadata` has `prompt_token_count`, `candidates_token_count`, `total_token_count`, `cached_content_token_count`. **No `thoughts_token_count`.**
- `build_google_ai_studio_request` (`conversation.rs`):
  - system → `systemInstruction`
  - images: `data:` URLs → `inlineData`; remote URLs become placeholder text `[image: …]`
  - tools → one `Tool { functionDeclarations }`
  - `tool_choice` → `functionCallingConfig.mode` (`AUTO`/`ANY`/`NONE`)
  - `ReasoningEffort::None` → `thinkingBudget: 0`; Minimal `1024`; Low `2048`; Medium `8192`; High+ `16384`; `includeThoughts: true`
  - **does not map `json_schema`** despite `GenerationConfig.response_mime_type` / `response_schema`
  - **does not map `prompt_cache_key` or `cachedContent`**
- Chat Completions conversion **does** map `json_schema` → `response_format.json_schema` (`strict: true`).
- `ChatChunkDelta` has no `extra_content` / `thought_signature`. `ChatRequestMessage` has no Gemini extra body.

### HTTP client and stream

- `SamplingClient::google_ai_studio_endpoint` strips a trailing `/openai` and posts `models/{model}:streamGenerateContent?alt=sse`.
- Auth: `AuthScheme::XGoogApiKey` → `x-goog-api-key`; Chat Completions uses Bearer.
- `create_google_ai_studio_stream` parses SSE into `GenerateContentResponse`; unknown JSON is a serialization error (strict).
- `stream_google_ai_studio`: `thought: true` → `SamplingChannel::Reasoning`; text → Text; function calls emit complete-only deltas (full args in one event). Cached tokens from `cachedContentTokenCount`. `reasoning_tokens` hard-coded `0`. Reasoning is stored as plaintext `ReasoningItem` with **empty `encrypted_content`**.

### Catalog

- `crates/codegen/xai-grok-shell/src/gemini_models.rs`
- Live: paginated `GET https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000` with `x-goog-api-key`, no redirects.
- Compatible override: `GET {base}/models` with Bearer.
- Filter: id starts with `gemini-`, `generateContent`, text output; drop `tts`/`audio`/`live`/`image`/`embedding`/`robotics`/`computer`/`transcribe`, `gemini-nano-banana-*`, `gemini-omni-*`, `deep-research`.
- **Every live entry is `ApiBackend::ChatCompletions`**, even when discovered from the native list.
- Reasoning menus **only** if the id is in `CURATED_GEMINI_MODELS` (four ids). Unknown live ids get no `supports_reasoning_effort`.
- Offline fallback: `gemini-3.7-flash` (low/medium/high, default Medium), `gemini-3.6-flash` (minimal…high, Medium), `gemini-3.5-flash-lite` (minimal…high, Minimal), `gemini-3.1-pro-preview` (low/medium/high, High).
- Stored keys never leave the trusted host; env keys may follow `OPENGROK_GEMINI_API_BASE_URL`.

### Auth, login, live switch

- `auth/storage.rs`: `GEMINI_API_KEY_SCOPE = "gemini::api_key"`.
- Pager FIFO rebind: `gemini_operation_generation`, `pending_gemini_rebind_agents`, `apply_gemini_models`.
- 401: recorded (`GoogleAiStudioStream`); API-key-only, **no refresh**.
- Logout: `run_cli_gemini_logout` / `clear_gemini_api_key` — Gemini scope only.

### Tools, search, Code Mode, compaction

- `tool_surface.rs`: Gemini is Direct client functions. Code Mode `Unsupported` errors if the user forces it.
- `WebSearchSourceConfig::default_for(Gemini) = Xai`. `Native` for Gemini resolves to **Disabled** (profile has no hosted search). If an xAI client search config is available, Gemini sessions register **xAI `web_search`**, which collides with `XaiServicePolicy::Denied`.
- Compaction: local summary via `session_compact.rs` Google AI Studio / Chat Completions streams. No remote compact. Opaque Gemini signatures are not persisted, so they cannot leak to xAI/Codex — they are simply **dropped**.

### Tests (owned / adjacent)

- `gemini_models.rs` `#[cfg(test)]` — trusted host, pagination, filter, effort menus, redirect key isolation.
- `provider.rs` `gemini_keeps_reasoning_and_rewrites_unsupported_efforts`.
- `conversation.rs` `google_ai_studio_tests` — request mapping, usage `cached_content_token_count`.
- `stream/google_ai_studio_tests.rs` — thinking channel, function-call events, cached tokens.
- `client.rs` endpoint + `x-goog-api-key` header tests.
- Shell `test_sampling_client.rs` `test_google_ai_studio_backend_routing`.
- Pager login e2e lists `"Google Gemini"` / `"gemini"`.
- Auth storage `provider_api_key_tests` for the Gemini scope.

## 3. Public contract (2026)

Fetched 2026-11-30 unless noted.

### Endpoints and auth

- OpenAI-compat Chat Completions: `https://generativelanguage.googleapis.com/v1beta/openai/` with `Authorization: Bearer $GEMINI_API_KEY`. [openai](https://ai.google.dev/gemini-api/docs/openai)
- Native: `POST /v1beta/models/{model}:generateContent` and `:streamGenerateContent` with `x-goog-api-key`. [generateContent](https://ai.google.dev/api/generate-content)
- Recommended new primitive: Interactions API `POST /v1beta/interactions` (`previous_interaction_id`, `store`). Not implemented in Open Grok. [get-started](https://ai.google.dev/gemini-api/docs/get-started)
- Catalog: `GET /v1beta/models` (paginated). [models](https://ai.google.dev/gemini-api/docs/models)

### Caching

- Implicit cache on all Gemini 2.5+; no client config. Min tokens: Gemini 4 / 3.8 / 3.6 / 3.1 Pro = **4,096**; Gemini 2.5 Flash/Pro = **2,048**. Discount 90% (Gemini 3) / 95% (Gemini 4). Best-effort TTL up to 24h, RAM-only. [caching](https://ai.google.dev/gemini-api/docs/caching)
- Prefix order (Gemini 4 Interactions): `thinking_level` first (changing it busts 100%), then built-in tools, then function declarations (before `system_instruction`), then system, then history. Volatile timestamps belong in the last user turn.
- Explicit `cachedContents` (`POST /v1beta/cachedContents`, request field `cachedContent: "cachedContents/{id}"`) for **Gemini 3 and 2.5 generateContent only**. **Not** on Interactions. **Not** on Gemini 4 Argon onward. [api/caching](https://ai.google.dev/api/caching)
- Hits: generateContent `usageMetadata.cachedContentTokenCount`; Interactions `usage.total_cached_tokens`; Chat Completions sometimes `usage.prompt_tokens_details.cached_tokens` (forum-reproduced; official OpenAI page does not document the field name).
- Gemini 4 multi-turn: full previous request cached only if the new request adds ≥ 2,050 tokens; otherwise the tail is reprocessed.
- No Anthropic-style `cache_control` breakpoints. A Nov 2026 forum request still asks for them.

### Thinking

- Gemini 3/4: `thinking_level` (`minimal`/`low`/`medium`/`high`; Gemini 4 Neon/Hydrogen also `xhigh`). Default if omitted: Gemini 3 → **high** (3.5 Flash **medium**; 3.5 Flash-Lite **minimal**). `thinking_budget` still accepted for compatibility; **do not send both**. [gemini-3](https://ai.google.dev/gemini-api/docs/gemini-3) [thinking](https://ai.google.dev/gemini-api/docs/thinking)
- Gemini 3 cannot use effort `none`. `minimal` is not “off”. 3.1 Pro does not support `minimal`.
- OpenAI-compat maps `reasoning_effort` → `thinking_level` / `thinking_budget` (table on the OpenAI page: high = 24,576 budget on 2.5; `xhigh` only on `gemini-4-neon` / `gemini-4-hydrogen`).
- Thought signatures: encrypted reasoning. Function-calling turns are **strict 400** without them on generateContent. Parallel calls: signature on the first `functionCall` only; replay in order. [gemini-3](https://ai.google.dev/gemini-api/docs/gemini-3)
- Chat Completions streams `delta.extra_content.google.thought_signature` (forum 2026-02; OpenAI page does not document the key). Interactions isolates signatures in `thought` steps.

### Tools

- Client function calling, parallel + compositional, modes `auto`/`any`/`none`/`validated`. [function-calling](https://ai.google.dev/gemini-api/docs/function-calling)
- Built-in: `google_search` (Grounding with Google Search), `google_maps`, `url_context`, `file_search`, `code_execution` (Python sandbox), `computer_use`. Gemini 3 can combine built-ins with custom functions (`include_server_side_tool_invocations`, then `VALIDATED` not `AUTO`). [google-search](https://ai.google.dev/gemini-api/docs/google-search) [tool-combination](https://ai.google.dev/gemini-api/docs/tool-combination) [code-execution](https://ai.google.dev/gemini-api/docs/code-execution)
- OpenAI-compat: `extra_body` can enable Google Search on Gemini 3+.
- Gemini 4 Interactions cache doc names `tool_search` + `defer_loading: true` in the prefix. No dedicated generateContent tool-search page was found; a 2026-11-20 forum post still treats deferred loading as missing on generateContent. Treat as **Interactions/Gemini 4 documented, Chat Completions/generateContent unverified**.

### Models (current picker, 2026-11-30)

From [models](https://ai.google.dev/gemini-api/docs/models) and [deprecations](https://ai.google.dev/gemini-api/docs/deprecations):

| Id | Notes |
| --- | --- |
| `gemini-4-carbon` / `neon` / `hydrogen` / `argon` | 1M shared context; Hydrogen is the everyday coding default in current docs |
| `gemini-3.8-flash` | current Flash; 3.7-flash **deprecated**, API auto-routes to 3.8 |
| `gemini-3.6-flash`, `gemini-3.5-flash-lite`, `gemini-3.1-pro-preview`, `gemini-3-flash-preview` | still listed |
| `gemini-2.5-flash` | 2026-12-01 auto-route to `gemini-3.5-flash-lite` |

Context: Gemini 3/2.5 = 1,048,576 in / 65,536 out. Gemini 4 = 1M shared; sync default 65,536 out. [tokens](https://ai.google.dev/gemini-api/docs/tokens)

Gemini 3.6+ / 3.5 Flash-Lite+: `temperature` / `top_p` / `top_k` **deprecated (ignored now, 400 later)**; last non-empty `model` turn **400**. [gemini-3](https://ai.google.dev/gemini-api/docs/gemini-3)

### Multimodal / structured output / tiers

- Text, image, PDF, audio, video on Gemini 3/4. Chat Completions: `image_url` data URLs; `input_audio`. Image gen via `/images` (`gemini-2.5-flash-image`, Nano Banana family) — catalog correctly drops `image` ids.
- Structured output: Chat Completions `response_format` JSON schema; generateContent `responseMimeType` + `responseSchema`. [structured-output](https://ai.google.dev/gemini-api/docs/structured-output) [openai](https://ai.google.dev/gemini-api/docs/openai)
- `service_tier` Flex / Priority on the OpenAI-compat endpoint (Open Grok strips it).

## 4. Capability matrix

Legend: **Supported** / **Partial** / **Missing** / **N/A**.

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| **A. Implicit prefix cache** | Partial | Stable system+tools+history on Chat Completions / generateContent; no Gemini-4 prefix ordering (tools-before-system is Google’s order, Open Grok emits OpenAI order). No keep-alive. | Automatic for 2.5+; 4k/2k floors; tools serialize **before** system on Gemini 4 |
| **A. Explicit `cache_control`** | N/A | none | Google has no Anthropic breakpoints |
| **A. Automatic vendor cache** | Partial | Relies on implicit hits | Enabled by default |
| **A. Session affinity / `prompt_cache_key`** | Missing | `forwards_prompt_cache_key` is Responses-only; Gemini adapter `prompt_cache_key()` is `None` | Gemini 4 uses `previous_interaction_id` (Interactions), not OpenAI `prompt_cache_key` |
| **A. Sticky routing** | N/A | must not send `x-grok-*` | no Gemini sticky replica header documented |
| **A. TTL / retention knobs** | Missing | no `cachedContents` / TTL | Explicit TTL on Gemini 3/2.5 generateContent; implicit ≤24h best-effort |
| **A. `cached_tokens` telemetry** | Partial | Chat Completions `prompt_tokens_details.cached_tokens`; Google AI Studio `cachedContentTokenCount` → `cached_prompt_tokens`. Chat Completions usage-every-chunk inflation is a known Gemini quirk | generateContent `cachedContentTokenCount`; Interactions `total_cached_tokens` |
| **A. Compaction vs warm prefix** | Partial | Local summary replaces history (busts prefix); no Gemini-aware preserve-tools-and-system | Changing history below tools/system busts the tail |
| **B. Client function tools** | Partial | JSON functions, `tool_choice`, parallel complete-only on Google AI Studio | Parallel + compositional; Gemini 3 **requires thought signatures** |
| **B. Hosted / cloud tools** | Missing | `hosted_tool_dialect: None`; `Tool` has only `functionDeclarations` | `google_search`, maps, URL context, file search, code execution, computer use |
| **B. Native tool search / deferred** | Missing | no `tool_search` / `defer_loading` | Named in Gemini 4 Interactions cache prefix; generateContent dedicated page not found |
| **B. Strict schemas / additionalProperties** | Partial | Chat Completions `strict: true` on `response_format`; function parameters passed through | Gemini JSON schema subset; function-calling `validated` mode |
| **B. Streaming tool deltas** | Partial | Chat Completions incremental; Google AI Studio one-shot full args | generateContent often delivers whole `functionCall` parts |
| **B. Tool-result caps vs cache** | Partial | generic caps; mutating the tools array busts Gemini 4 prefix | Keep non-deferred tools fixed |
| **C. Live `/models`** | Partial | Paginated native list, full replace + curated fallback | `GET /v1beta/models`; current Flash is 3.8 / Gemini 4 Hydrogen |
| **C. Context / max out** | Partial | Wire `inputTokenLimit` when present; curated fallback 1_048_576 / 65_536 | Gemini 4 shared 1M; 3.x split 1M/64k |
| **C. Multimodal** | Partial | Image `data:` URLs; remote URLs not fetched; PDF/audio/video not mapped; image-gen ids filtered | Text/image/PDF/audio/video; Files API |
| **C. Reasoning efforts** | Partial | Curated four ids only; Gemini 4 `xhigh` collapsed to `High`; Google AI Studio uses **budgets**, not `thinking_level`; `None`→0 on native | Per-model `thinking_level` menus; 3.1 Pro no `minimal`; 4 Neon/Hydrogen `xhigh` |
| **C. Structured output** | Partial | Chat Completions `response_format`; Google AI Studio **drops** `json_schema` | Both APIs support JSON schema |
| **C. Streaming + reasoning deltas** | Partial | Google AI Studio `thought` parts; Chat Completions `reasoning_content`/`reasoning` (Gemini often uses `extra_content` instead) | Interactions `thought_summary` / `thought_signature` SSE |
| **C. Service tiers / `/fast`** | Missing | Gemini adapter **strips** `service_tier` | OpenAI-compat Flex/Priority `service_tier` |
| **C. Default + coding model** | Partial | Fallback default `gemini-3.7-flash` (routes to 3.8) | Docs push Gemini 4 Hydrogen / 3.8 Flash |
| **D. Local vs remote compact** | Partial | Local only (correct: Gemini has no Codex-style compact) | Interactions stateful history is not remote compact |
| **D. Opaque history** | Missing | Signatures dropped; plaintext thought summaries only | Must replay `thoughtSignature` |
| **D. Cross-provider** | Supported | Denied export; no opaque Gemini items to leak | n/a |
| **D. Auxiliary routing** | Supported | Recap/dream Google AI Studio uses the session client, not xAI | n/a |
| **E. Credential store / env / trusted host** | Supported | Isolated scope, dual env, HTTPS host pin, env-key may follow override | API key `x-goog-api-key` / Bearer |
| **E. 401 refresh** | N/A | API key, no OAuth refresh | no Gemini OAuth in AI Studio API keys |
| **E. FIFO live switch** | Supported | Gemini generation + pending rebind | n/a |
| **E. Export / hosted-search / image-gen routing** | Partial | Export denied; `native_web_search: false`; search default **xAI client tool**; Gemini image models filtered | Native `google_search`; image via `/images` |
| **F. Chat Completions** | Partial | Default catalog path; effort remap; no extra_body search; no thought signatures | Documented compat layer |
| **F. Google AI Studio REST** | Partial | Custom-model path; thinking budgets; no signatures, no hosted tools, no `thinking_level` | `:generateContent` / SSE |
| **F. Interactions / Responses** | Missing / N/A | No Interactions; no Responses dialect (correct vs OpenAI-compat 404) | Interactions recommended; Responses not on Gemini OpenAI endpoint |
| **F. SSE unknown-event policy** | Partial | Google AI Studio: JSON parse failure = stream fail (strict). Chat Completions: ignore unknown delta fields | Side-channel `extra_content` must not be dropped |
| **F. Request sanitization** | Partial | Strips `thinking` + `service_tier` + `None` effort; **does not strip deprecated `temperature`/`top_p`** | 3.6+ deprecates sampling params |
| **F. Code Mode transport** | N/A (product) | `Unsupported` | Gemini has JSON functions, not Codex custom grammar. Do not invent a native grammar |

## 5. Gaps and issues

### P0

1. **Thought signatures are dropped, so Gemini 3+ tool loops 400**
   - **Current:** `Part` has no `thoughtSignature`. Stream/response mapping skips thought parts for the assistant item and stores reasoning as plaintext with `encrypted_content: None`. Chat Completions `ChatChunkDelta` ignores `extra_content.google.thought_signature`. Next turn replays function calls **without** signatures.
   - **Documented:** generateContent function-calling turns **strictly 400** if signatures are missing. Parallel: first `functionCall` carries the signature; replay in order. Chat Completions emits the signature in `extra_content`.
   - **Direction:** Persist signatures on `ConversationItem` (opaque, Gemini-only), round-trip on both backends, never export to xAI/Codex. Prefer `encrypted_content` / a typed Gemini extra rather than stuffing into plaintext summary.
   - **Files:** `google_ai_studio.rs` `Part`; `build_google_ai_studio_request`; `stream/google_ai_studio.rs`; Chat Completions delta + `ChatRequestMessage`; conversation history fold; tests in sampling-types + sampler.

### P1

2. **Native Google Search / grounding not exposed**
   - **Current:** `native_web_search: false`, `supports_backend_search: false`. Default `WebSearchSource` for Gemini is **xAI**. Native resolves to Disabled. If xAI search is configured, Gemini registers the xAI client tool despite `XaiServicePolicy::Denied`.
   - **Documented:** `tools: [{ googleSearch: {} }]` / Interactions `{ "type": "google_search" }` / OpenAI-compat `extra_body`. Gemini 3 bills per search query.
   - **Direction:** Set `native_web_search: true` (or a Gemini hosted-tool dialect). Default Gemini search source to `Native`. Client `web_search` stays Open Grok bash-adjacent; hosted grounding is a **server tool**, citations in annotations. Do not send xAI search credentials on this profile.
   - **Files:** `ProviderProfile::GEMINI`; `gemini_models.rs` flags; `tools/config.rs` `default_for(Gemini)`; `build_google_ai_studio_request` `Tool.google_search`; Chat Completions extra_body (shared seam); tool_surface.

3. **Thinking control is stale vs Gemini 3/4**
   - **Current:** Chat Completions sends OpenAI `reasoning_effort` (good for compat). Native maps to **token budgets** including `None → 0` (Gemini 3 rejects off). Menus only for four curated ids. `Xhigh`→`High` hides Gemini 4 `xhigh`. `includeThoughts: true` always on native.
   - **Documented:** `generationConfig.thinkingConfig.thinkingLevel`; OpenAI table; 3.1 Pro no `minimal`; 4 Neon/Hydrogen `xhigh`.
   - **Direction:** Add `thinking_level` to `ThinkingConfig`; map effort→level by **model family**, not two hardcoded ids. Never send `thinking_budget: 0` on Gemini 3/4. Never send both level and budget. Prefix-match `gemini-4-*` for `xhigh`. Apply the same menu to live catalog ids, not only curated.
   - **Files:** `google_ai_studio.rs`; `build_google_ai_studio_request`; `gemini_models.rs` `gemini_reasoning_efforts`; `normalize_gemini_reasoning_effort`; `GeminiProvider`.

4. **Live catalog / curated defaults lag Gemini 4 and 3.8**
   - **Current:** Fallback still leads with `gemini-3.7-flash` (deprecated 2026-10-08, auto-routes to 3.8). Live ids such as `gemini-3.8-flash` / `gemini-4-hydrogen` appear **without** reasoning menus (`supports_reasoning_effort` false unless curated).
   - **Documented:** Current coding default is Gemini 4 Hydrogen / 3.8 Flash.
   - **Direction:** Curated fallback: `gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite` (keep 3.1 Pro if still needed). Assign reasoning menus by **id prefix** (`gemini-4-`, `gemini-3.8-`, `gemini-3.1-pro`, `flash-lite`, …). Live list stays authoritative.
   - **Files:** `CURATED_GEMINI_MODELS`; `gemini_reasoning_efforts`; tests; user-guide copy is lead-owned.

5. **Google AI Studio drops structured output; Chat Completions keeps it**
   - **Current:** `ConversationRequest.json_schema` → Chat Completions `response_format`; native mapper ignores it even though `GenerationConfig` has the fields.
   - **Documented:** `responseMimeType: "application/json"` + `responseSchema`.
   - **Direction:** Map `json_schema` in `build_google_ai_studio_request`.
   - **Files:** `conversation.rs` `build_google_ai_studio_request` + tests (extend `json_schema_converts_to_all_three_api_wire_formats` **or** add a fourth-backend test — coordinating lead owns the shared test name).

6. **Gemini 3.6+ sampling-parameter and prefilled-turn 400s**
   - **Current:** `apply_conversation_defaults` fills `temperature`/`top_p`; Gemini sanitizer **keeps** them (test asserts `temperature: 0.7`). Histories can end on a model turn.
   - **Documented:** those params deprecated; future 400. Last non-empty model turn 400.
   - **Direction:** `GeminiProvider::sanitize_chat_request` (and native mapper) strip `temperature`/`top_p`/`top_k` for Gemini 3.6+ / 4. Guarantee the last content turn is `user` (tool results already are).
   - **Files:** `GeminiProvider`; `build_google_ai_studio_request`; conversation assembly.

7. **`thoughts_token_count` / reasoning usage always 0 on native**
   - **Current:** `UsageMetadata` has no thoughts field; stream sets `reasoning_tokens: 0`.
   - **Documented:** `thoughtsTokenCount` / Interactions `total_thought_tokens`.
   - **Direction:** Add field; map into `TokenUsage.reasoning_tokens`.
   - **Files:** `google_ai_studio.rs`; stream + `From<GenerateContentResponse>`.

8. **Hosted code execution / URL context / file search / computer use not mapped**
   - **Current:** client tools only.
   - **Documented:** first-class `Tool` messages.
   - **Direction:** Do **not** enable Google `code_execution` by default (conflicts with Open Grok bash). Optional later: URL context for `web_fetch`-like grounding, file search as a separate hosted dialect. Computer use is a different product surface.
   - **Files:** later wave; `Tool` struct + profile dialect. Coordinating lead owns hosted-tool enum.

9. **Explicit `cachedContents` unused (Gemini 3/2.5 generateContent)**
   - **Current:** no cache create/list/TTL; no `cachedContent` request field.
   - **Documented:** `POST /v1beta/cachedContents`, TTL/`expireTime`; cannot also set `system_instruction`/`tools` on the generate call.
   - **Direction:** Second-wave only; implicit cache first. Explicit cache freezes tools — hostile to Open Grok’s dynamic tool surface. Gemini 4 cannot use it.
   - **Files:** out of wave-1 unless implicit hits stay ~0.

10. **Gemini 4 `xhigh` and Flex/Priority `service_tier` stripped**
    - **Current:** Xhigh→High; `service_tier = None`.
    - **Documented:** `xhigh` on 4 Neon/Hydrogen; OpenAI-compat Flex/Priority.
    - **Direction:** Keep `service_tier` when the user selected `/fast` **and** the model is Gemini 4/3 on the OpenAI endpoint. Do not send xAI `priority` strings blindly — map Open Grok’s fast tier onto Gemini’s documented values.
    - **Files:** `GeminiProvider::sanitize_chat_request`; catalog `service_tiers`.

11. **PDF / audio / video inputs missing**
    - **Current:** image data URLs only; remote URLs become text placeholders.
    - **Documented:** inline blobs + Files API; Chat Completions `input_audio`.
    - **Direction:** Map PDF/audio/video `inlineData` (and Chat Completions audio blocks) when the session already has bytes. Do not add a Gemini Files-API uploader in the first fix wave unless image/PDF read already has a seam.
    - **Files:** `ContentPart` mapping in `build_google_ai_studio_request`; Chat Completions `ChatContentBlock`.

12. **Code Mode stays Unsupported (intentional)**
    - Gemini has no Codex custom-grammar `exec`. FunctionEnvelope could wrap `exec`/`wait` as JSON functions (DeepSeek-style) but that is a product choice, not a vendor gap. **Do not** flip this without pager/Code Mode lead.

### P2

13. Chat Completions usage in **every SSE chunk** (Gemini quirk) can inflate `/cache` if the stream sums usage instead of taking the last chunk — verify `stream/chat_completions.rs` last-chunk-wins (likely already true; add a Gemini-named test).
14. Native thinking **budget numbers** (High=16384) disagree with OpenAI-compat table (High=24576). Prefer `thinking_level`.
15. Interactions API (`/v1beta/interactions`) is Google’s 2026 recommended agent protocol. Large new backend; **out of wave 1**.
16. `gemini-2.5-flash` auto-routes to 3.5 Flash-Lite on 2026-12-01 — live catalog will show it; consider hiding or notice.

### P3

17. User-guide 02-authentication says live `/models` “enrich those entries only”; code **replaces** with the full chat list. Lead-owned docs.
18. OpenAI-compat implicit cache was historically denied by staff, later observed in the wild — do not document as guaranteed on Chat Completions.

## 6. Cache strategy recommendation

**Primary: implicit prefix cache. Do not build explicit `cachedContents` in the next implementation wave.**

Why:

- Gemini 4 (the models we should default to) **cannot** use explicit caches.
- Explicit caches freeze `system_instruction` + `tools`; Open Grok mutates the tool list (plan mode, Code Mode, subagent filter).
- Implicit is on by default and already surfaces as `cached_prompt_tokens` when the vendor reports it.

What Open Grok should send:

1. **Stable prefix:** tools (fixed order) + system + skills + AGENTS.md, then history, then the volatile user turn last.
2. **Do not** put timestamps, session UUIDs, or per-turn reminder noise in `systemInstruction`.
3. **Do not** change `thinking_level` mid-session (100% bust on Gemini 4).
4. **Do not** add/remove client tools mid-turn; subagent vs parent tool filters should be a **different cache lane** (separate session), not a mutated prefix.
5. Chat Completions: keep using the OpenAI-compat body; measure `prompt_tokens_details.cached_tokens`. Native: `cachedContentTokenCount`.
6. Compaction: compact **only the conversation tail**; keep tools + system byte-identical. A full-history rewrite is a guaranteed miss.
7. Never send `x-grok-*`, Codex `session-id`/`thread-id`, or another provider’s `prompt_cache_key`. Gemini 4 affinity is `previous_interaction_id` on Interactions (not in this wave).

How to measure:

- `/cache` already uses `cached_prompt_tokens`. Add a Gemini route label.
- Synthetic test: two Chat Completions calls, identical ≥4k-token prefix, assert second `cached_tokens > 0` against a mock **and** an optional ignored live test.
- Watch Gemini’s every-chunk usage: last chunk only.

## 7. Tool strategy recommendation

| Tool class | Recommendation |
| --- | --- |
| Client JSON functions | Keep as the agent’s source of truth (bash, edit, read, …). |
| Thought signatures | **Required** to make those functions work on Gemini 3+. |
| `google_search` grounding | **Expose** as native hosted search. Default Gemini `WebSearchSource` to `Native`. Citations are annotations, not Open Grok `web_search` tool cards unless we synthesize one. |
| Google `code_execution` | **Do not enable** by default — Open Grok already has a host bash tool; a hidden Python sandbox is confusing and billed. |
| URL context / file search / maps / computer use | Later; not required to make Gemini a viable coding provider. |
| Tool search / `defer_loading` | Track for Gemini 4 Interactions; **do not** fake Anthropic `defer_loading` on Chat Completions. If Gemini 4 generateContent later documents it, map through a shared `ConversationRequest` deferred-tools field (cross-cutting). |
| xAI client search on Gemini | **Stop.** Default-to-xAI plus Denied export is a footgun. |

## 8. Catalog / capability recommendation

- Live `GET /v1beta/models` remains authoritative for the picker.
- Curated fallback (offline / error): replace 3.7 with **3.8 Flash + 4 Hydrogen** (plus 3.6 / 3.5-lite as cheap options).
- Reasoning menus by **normalized id prefix**, not an allowlist of four strings. Gemini 4 Hydrogen/Neon: include `xhigh`. 3.1 Pro: no `minimal`. Flash-Lite: default `minimal`.
- Keep filtering image/TTS/live/omni/deep-research.
- Default coding model: `gemini-4-hydrogen` if present in live, else `gemini-3.8-flash`.
- Native Google AI Studio stays opt-in via `api_backend = "google_ai_studio"`; catalog default stays Chat Completions until signatures + thinking_level land on native.
- Multimodal: image data URLs work; add PDF as `application/pdf` inline when the read tool already produced bytes.

## 9. Compaction recommendation

- **Local summary compaction only.** Gemini has no Codex remote compact and no encrypted compaction carrier we should invent.
- Preserve tools + `systemInstruction` verbatim so implicit cache can still hit the prefix.
- Compacted history must **not** end on a `model` turn (Gemini 3.6+ 400).
- Thought signatures on compacted-away turns cannot be replayed — that is acceptable if those turns are replaced by a user/system summary. Do **not** copy signatures onto the summary.
- Cross-provider switch: plaintext only. Never attach Gemini `thoughtSignature` to an xAI/Codex request.

## 10. Non-goals / do-not-copy

- Do not send `x-grok-*`, Codex OAuth, `session-id` / `thread-id`, or `x-codex-turn-state`.
- Do not infer Gemini from a `gemini-*` slug on a custom URL.
- Do not use xAI `AuthManager` or `~/.grok`.
- Do not replay Gemini signatures, Google Search `toolCall` parts, or `cachedContent` names on any other profile.
- Do not enable Interactions `store: true` server-side history in this wave (opaque host state + export-boundary risk).
- Do not treat Google’s Python `code_execution` as Open Grok Code Mode.
- Do not implement a Responses dialect for Gemini (vendor 404).
- Do not copy xAI Imagine / video routing onto Gemini image models without an explicit image-gen route.

## P0 / P1 summary (handoff)

**P0:** Gemini 3+ function-calling thought signatures are not captured or replayed → 400 on the first tool follow-up.

**P1:** Native Google Search not wired (and Gemini default search points at xAI); thinking_level vs budget / live-catalog menus / Gemini 4 `xhigh`; curated 3.7 staleness; native structured-output drop; 3.6+ temperature and model-last-turn 400s; thoughts token usage; hosted-tool dialect; Flex `service_tier`; PDF/audio/video.
