# Wave 0 / slice-00 — Raw inference provider map

**Date:** 2026-11-30  
**Scope:** Code inventory only (no public-doc gap scoring).  
**Source of truth:** `ModelProvider` / `ProviderProfile` in
`crates/codegen/xai-grok-sampling-types/src/types.rs`, adapters in
`crates/codegen/xai-grok-sampler/src/provider.rs`, catalogs under
`crates/codegen/xai-grok-shell/src/*_models.rs`.

Kimi Platform and Kimi Code share `ModelProvider::Kimi` but are listed as
**two logical providers** (isolated keys, hosts, catalogs). Antigravity appears
in `/login` but is **not** a `ModelProvider` (OAuth/ACP side channel only).

---

## 1. Identity enums and axes

| Type | Path | Variants / notes |
| --- | --- | --- |
| `ApiBackend` | `xai-grok-sampling-types/src/types.rs` | `ChatCompletions`, `Responses`, `Messages`, `GoogleAiStudio` |
| `ModelProvider` | same | `Xai`, `Codex`, `Kimi`, `Fireworks`, `DeepSeek`, `Meta`, `OpenCodeGo`, `Wafer`, `Zai`, `Runinfra`, `Gemini`, `OpenRouter`, `Custom` (13) |
| `ResponsesDialect` | same | `Xai`, `Codex`, `DeepSeek`, `Meta`, `OpenAi` |
| `CodeModeTransport` | same | `NativeCustomGrammar`, `FunctionEnvelope`, `Unsupported` |
| `HostedToolDialect` | same | `Xai`, `OpenAi` |
| `RequestMetadataPolicy` | same | `XGrokHeaders`, `StandardHeadersOnly` |
| `BuiltInSessionAuthKind` | same | `ApiKeyOnly`, `XaiSession`, `CodexOAuth` |
| `XaiServicePolicy` | same | `Allowed`, `Denied` |
| `ProviderProfile` | same | One `pub const` per provider (`XAI`, `CODEX`, `KIMI`, … `CUSTOM`); `OPEN_CODE_GO` for OpenCode Go |
| `AuthScheme` | `xai-grok-sampler/src/config.rs` | `Bearer`, `XApiKey`, `XGoogApiKey` |
| `KimiApiEndpoint` | `xai-grok-shell/src/kimi_models.rs` | `Platform`, `Code` (partition under `ModelProvider::Kimi`) |

`ModelProvider::as_str()` wire ids: `xai`, `codex`, `kimi`, `fireworks`,
`deepseek`, `meta`, `opencode_go`, `wafer`, `zai`, `runinfra`, `gemini`,
`openrouter`, `custom`.

`ApiBackend::forwards_prompt_cache_key()` is **true only for `Responses`**.
Messages mapping applies Anthropic-style `cache_control` via
`apply_cache_breakpoints` in `conversation.rs`.

---

## 2. Provider → files

| Logical provider | Profile / enum | Adapter | Catalog / discovery | Auth | UI login / settings |
| --- | --- | --- | --- | --- | --- |
| xAI | `ProviderProfile::XAI` / `ModelProvider::Xai` | `XaiProvider` | Live `/v1/models` via `remote/client.rs` `fetch_models_blocking`; cache `$OPENGROK_HOME/models_cache.json`; defaults in `xai-grok-models/default_models.json` | `auth/` + `xai::api_key` in `auth/storage.rs` / `auth/model.rs` | `/login xai`; OIDC session |
| OpenAI Codex | `CODEX` / `Codex` | `CodexProvider` | `codex_models.rs`; cache `codex_models_cache.json` | `codex_auth.rs` → `$OPENGROK_HOME/codex-auth.json` | `/login codex` |
| Kimi Platform | `KIMI` / `Kimi` + `KimiApiEndpoint::Platform` | `KimiProvider` (shared) | `kimi_models.rs` + embedded `kimi-k3` in `default_models.json` | `kimi::api_key` (`provider_api_key_scope(Kimi)`); env `MOONSHOT_API_KEY` | `/login kimi` → Settings (`kimi_api_key`); `models.kimi_endpoint` |
| Kimi Code | same profile/enum + `KimiApiEndpoint::Code` | same | same module; embedded `k3`, `k3-256k`, `kimi-for-coding*` | `kimi_code::api_key`; env `KIMI_CODE_API_KEY` | same login entry; Settings `kimi_code_api_key` |
| Fireworks AI | `FIREWORKS` / `Fireworks` | `FireworksProvider` | `fireworks_models.rs` (`CURATED_FIREWORKS_MODELS`) | `fireworks::api_key`; `FIREWORKS_API_KEY` | `/login fireworks`; `fireworks_api_key` |
| DeepSeek direct | `DEEPSEEK` / `DeepSeek` | `DeepSeekProvider` | `deepseek_models.rs` (`CURATED_DEEPSEEK_MODELS`) | `deepseek::api_key`; `DEEPSEEK_API_KEY` | `/login deepseek`; `deepseek_api_key` |
| Meta API | `META` / `Meta` | `MetaProvider` | `meta_models.rs` (`CURATED_META_MODELS`) | `meta::api_key`; `META_API_KEY` | `/login meta`; `meta_api_key` |
| OpenCode Go | `OPEN_CODE_GO` / `OpenCodeGo` | `OpenCodeGoProvider` | `opencode_go_models.rs` (+ models.dev metadata) | `opencode_go::api_key`; `OPENCODE_API_KEY` | `/login opencode-go`; `opencode_go_api_key` + `opencode_go_models` checklist |
| Wafer AI | `WAFER` / `Wafer` | `WaferProvider` | `wafer_models.rs` | `wafer::api_key` (`WAFER_API_KEY_SCOPE`); `WAFER_API_KEY` | `/login wafer`; `wafer_api_key` |
| Z AI | `ZAI` / `Zai` | `ZaiProvider` | `zai_models.rs` | `zai::api_key` (`ZAI_API_KEY_SCOPE`); `ZAI_API_KEY` | `/login zai`; `zai_api_key` |
| RunInfra | `RUNINFRA` / `Runinfra` | `RuninfraProvider` | `runinfra_models.rs` | `runinfra::api_key` (`RUNINFRA_API_KEY_SCOPE`); `RUNINFRA_GATEWAY_KEY` / `RUNINFRA_API_KEY` | `/login runinfra`; `runinfra_api_key` |
| Google Gemini | `GEMINI` / `Gemini` | `GeminiProvider` | `gemini_models.rs` | `gemini::api_key` (`GEMINI_API_KEY_SCOPE`); `GEMINI_API_KEY` / `GOOGLE_API_KEY` | `/login gemini`; `gemini_api_key` |
| OpenRouter | `OPENROUTER` / `OpenRouter` | `OpenRouterProvider` | `openrouter_models.rs` | `openrouter::api_key`; `OPENROUTER_API_KEY` | `/login openrouter`; `openrouter_api_key` + `openrouter_models` checklist |
| Custom endpoint | `CUSTOM` / `Custom` | `CustomProvider` | `custom_providers.rs` + `custom_models.rs` (no curated catalog) | Per `[model.<key>]` `api_key` / `env_key` only — **no auth.json scope** | Settings custom-model wizard / `custom_provider_wizard` (not `/login`) |

**Shared glue (all providers):**

- Registry: `PROVIDER_REGISTRY` / `provider_adapter()` in `provider.rs` (13 entries).
- Catalog merge / live refresh orchestration: `xai-grok-shell/src/agent/models.rs`.
- Embedded non-xAI defaults: `crates/codegen/xai-grok-models/default_models.json`.
- Compaction: `xai-grok-shell/src/session/compaction.rs` + `crates/common/xai-grok-compaction/`.
- Code Mode: `session/code_mode.rs` + `xai-grok-code-mode*`.
- Tool surface / hosted tools: `session/tool_surface.rs`.
- Client tool-search (BM25, not vendor `tool_search`): `session/tool_index.rs`.
- Multimodality gate (GLM-5 text-only): `model_image_input.rs`.
- Streams: `sampler/src/stream/{chat_completions,responses,messages,google_ai_studio}.rs`.
- Login slash: `pager/src/slash/commands/login.rs` (`provider_items`, `provider_action`).
- Settings secrets: `pager/src/settings/defs.rs`, `settings/registry.rs`.

---

## 3. Provider → backends / dialect / auth / Code Mode / search

| Logical provider | Backends (`ProviderBackends`) | Responses dialect | Hosted tools | Native web search | Code Mode transport | Session auth | Request metadata | xAI services | Trusted host(s) for stored keys |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xAI | Chat + Responses + Messages | `Xai` | `HostedToolDialect::Xai` (`web_search`, `x_search`) | yes | `FunctionEnvelope` | `XaiSession` | `XGrokHeaders` (`x-grok-*`) | Allowed | xAI inference / proxy endpoints (session + `xai::api_key`) |
| Codex | Responses only | `Codex` | `OpenAi` (`web_search`) | yes | `NativeCustomGrammar` | `CodexOAuth` | Standard only | Denied | `https://chatgpt.com/backend-api/codex` (+ `GROK_CODEX_INFERENCE_BASE_URL` override via `is_trusted_inference_base_url`) |
| Kimi Platform | Chat only | none | none (client functions) | no (Perplexity fallback opt-in) | `Unsupported` | `ApiKeyOnly` | Standard | Denied | `api.moonshot.ai`, `api.moonshot.cn` (`endpoint_for_base_url`) |
| Kimi Code | Chat only | none | none | no (Perplexity fallback opt-in) | `Unsupported` | `ApiKeyOnly` | Standard | Denied | `api.kimi.com` / `api.kimi.ai` path `/coding/v1` |
| Fireworks | Chat only | none | none | no | `Unsupported` | `ApiKeyOnly` | Standard | Denied | `api.fireworks.ai` |
| DeepSeek | Chat + Responses (V4 Flash) | `DeepSeek` | `OpenAi` (Flash `supports_backend_search`) | yes (Flash) | `FunctionEnvelope` | `ApiKeyOnly` | Standard | Denied | `api.deepseek.com` |
| Meta | Responses only | `Meta` | `OpenAi` | yes | `FunctionEnvelope` | `ApiKeyOnly` | Standard | Denied | `api.meta.ai` |
| OpenCode Go | Chat + Messages (per model SDK) | none | none | no | `Unsupported` | `ApiKeyOnly` | Standard | Denied | `opencode.ai` |
| Wafer | Chat only | none | none | no | `Unsupported` | `ApiKeyOnly` | Standard | Denied | `pass.wafer.ai` |
| Z AI | Chat only | none | none | no | `Unsupported` | `ApiKeyOnly` | Standard | Denied | `api.z.ai` (Coding Plan + `/api/paas/v4`) |
| RunInfra | Chat only (`/v1/responses` treated as chat compat, not dialect) | none | none | no | `Unsupported` | `ApiKeyOnly` | Standard | Denied | `api.runinfra.ai` |
| Gemini | Chat + `GoogleAiStudio` | none | none | no | `Unsupported` | `ApiKeyOnly` | Standard | Denied | `generativelanguage.googleapis.com` |
| OpenRouter | Chat only | none | none | no | `Unsupported` | `ApiKeyOnly` | Standard | Denied | `openrouter.ai` |
| Custom | Chat + Responses + Messages + `google_ai_studio` | `OpenAi` (vanilla) | none | no | `Unsupported` | `ApiKeyOnly` | Standard | Denied | **none** — only model-row credential; discovery never follows redirects |

**Auth schemes on the wire:**

- Default for OpenAI-compatible Chat/Responses: `AuthScheme::Bearer`.
- OpenCode Go Anthropic SDK models: `AuthScheme::XApiKey` (`protocol_for_sdk("@ai-sdk/anthropic")`).
- Gemini native catalog / Google AI Studio: `x-goog-api-key` (`AuthScheme::XGoogApiKey`).
- Custom Messages discovery: `x-api-key` + `anthropic-version`; Custom adapter injects `anthropic-version: 2023-06-01` when missing.

**Env / base-URL overrides (process-level):**

| Provider | Base URL const / default | Override env | Key env(s) |
| --- | --- | --- | --- |
| Kimi (both) | Platform `https://api.moonshot.ai/v1`; Code `https://api.kimi.com/coding/v1` | `OPENGROK_KIMI_API_BASE_URL` | `MOONSHOT_API_KEY` / `KIMI_CODE_API_KEY` |
| Fireworks | `https://api.fireworks.ai/inference/v1` | `OPENGROK_FIREWORKS_API_BASE_URL` | `FIREWORKS_API_KEY` |
| DeepSeek | `https://api.deepseek.com` | `OPENGROK_DEEPSEEK_API_BASE_URL` | `DEEPSEEK_API_KEY` |
| Meta | `https://api.meta.ai/v1` | `OPENGROK_META_API_BASE_URL` | `META_API_KEY` |
| OpenCode Go | `https://opencode.ai/zen/go/v1` | `OPENGROK_OPENCODE_GO_API_BASE_URL` (+ `OPENGROK_OPENCODE_GO_MODELS_DEV_URL`) | `OPENCODE_API_KEY` |
| Wafer | `https://pass.wafer.ai/v1` | `OPENGROK_WAFER_API_BASE_URL` | `WAFER_API_KEY` |
| Z AI | `https://api.z.ai/api/coding/paas/v4` | `OPENGROK_ZAI_API_BASE_URL` | `ZAI_API_KEY` |
| RunInfra | `https://api.runinfra.ai/v1` | `OPENGROK_RUNINFRA_API_BASE_URL` | `RUNINFRA_GATEWAY_KEY`, `RUNINFRA_API_KEY` |
| Gemini | OpenAI compat `…/v1beta/openai`; native models `…/v1beta/models` | `OPENGROK_GEMINI_API_BASE_URL` | `GEMINI_API_KEY`, `GOOGLE_API_KEY` |
| OpenRouter | `https://openrouter.ai/api/v1` | `OPENGROK_OPENROUTER_API_BASE_URL` | `OPENROUTER_API_KEY` |
| Codex | `https://chatgpt.com/backend-api/codex` | `GROK_CODEX_INFERENCE_BASE_URL` | OAuth store (not Bearer API key scope) |

Stored UI keys fail closed off trusted hosts; env keys may accompany an
explicit process base-URL override (documented pattern in each `*_models.rs`
`select_api_key`).

---

## 4. Provider → cache / tools / compaction / catalog

| Logical provider | Prompt cache / affinity | `cache_control` | Hosted / native tools | Tool-search / deferred | Compaction | Catalog policy | Reasoning effort mapping | Multimodality notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xAI | `x-grok-session-id` etc.; `prompt_cache_key()` → `None` | Messages path only (if Messages used) | xAI hosted web + X search; client tools | Client BM25 `Bm25ToolSearchIndex`; Code Mode deferred names (`is_code_mode_deferred_tool`) — **not** vendor `tool_search` | Local / Grok Build summary (+ two-pass prefire); **not** Codex remote | Live xAI `/v1/models` + `models_cache.json`; remote can enrich | Model metadata menus (embedded grok efforts) | Default accept images (`model_accepts_images` true unless GLM-5 text family) |
| Codex | `prompt_cache_key(session_id)`; headers `session-id`, `thread-id`, `x-client-request-id`; sticky `x-codex-turn-state`; optional `prompt_cache_retention` on Codex patch path | N/A (Responses) | OpenAI `web_search`; standalone `/alpha/search` on OAuth routes; Code Mode `exec`/`wait`/`web__run` | Same client BM25; Code Mode deferred | **Remote Compaction V2** streaming `/responses` (legacy unary `/responses/compact`); no two-pass prefire | Live Codex models API + `codex_models_cache.json` | Max/Ultra / summary / permissions via `patch_codex_responses_request` | Codex `input_modalities` when present; else `acp_accepts_images` |
| Kimi Platform | none (`prompt_cache_key` None; no session affinity) | N/A (Chat) | Client functions only; optional Perplexity client search (`perplexity::api_key`, `web_search_source.kimi_platform`) | Client BM25 only | Local summary | Embedded `kimi-k3` (1M, effort `max`); live `/models` enrich/replace under Platform client; `supports_models_query = true` | Live catalog clears adjustable effort (`supports_reasoning_effort = false`); embedded donor can supply `max` | Default accept images |
| Kimi Code | same | N/A | same + `web_search_source.kimi_code` | same | Local | Embedded `k3` (1M, low/high/max), `k3-256k`, `kimi-for-coding`, `kimi-for-coding-highspeed`; `is_code_model_slug` | Embedded Code K3 has 3-level menu; coding family may omit | Default accept images |
| Fireworks | none | N/A | Client functions; schema `normalize_fireworks_schema` | Client BM25 | Local | **Curated-only** 6 models; `/models` enrich context only (cannot add/remove) | Catalog low/medium/high (default medium); adapter **strips** `reasoning_effort` from wire Chat body | GLM-5.2 / `glm-5p2` **text-only** via `is_text_only_glm5_model` |
| DeepSeek | none; Responses strip `prompt_cache_key` / `prompt_cache_retention` / `store` / `previous_response_id` | N/A | OpenAI hosted search on Flash; client functions | Client BM25 | Local | Curated ∩ live `/models` (Pro Chat, Flash Responses) | Chat menu low/high/max (default high); Responses `patch_deepseek_responses_request` maps broader menu → none/low/high/max | Default accept images |
| Meta | strips `prompt_cache_key` / retention / `store`; drops reasoning input items | N/A | OpenAI hosted search; client functions | Client BM25 | Local | Curated ∩ live (3 Muse Spark ids) | low/medium/high/xhigh (default medium) | Default accept images |
| OpenCode Go | none | Messages: ephemeral breakpoints when backend is Messages | Client functions | Client BM25 | Local | Live `/models` ∩ models.dev; **opt-in enabled list** (default empty) | From models.dev `reasoning_options` type `effort` only; no default marked | Per models.dev / default accept |
| Wafer | none | N/A | Client functions | Client BM25 | Local | Live `/models` authoritative (ids); curated context windows by id | Adapter clears `reasoning_effort` | Default accept images |
| Z AI | none | N/A | Client functions | Client BM25 | Local | Live `/models` replace; curated `FALLBACK_MODEL_IDS` when empty/fail | Prefix-known models: low/medium/high/max (default high); adapter sets `thinking: enabled` when effort set | GLM-5 / 5.1 / 5.2 / 5.3 text-only; `glm-5v*` multimodal |
| RunInfra | none | N/A | Client functions | Client BM25 | Local | Live authoritative + curated hosted fallback | Known hosted: none/low/medium/high/max (High default); Flash high/xhigh/max/ultra → `max`; `qwen3-8-2-4t-a95b` always-on; unknown live ids fail-closed | Default accept images |
| Gemini | none; Google AI Studio stream maps cached prompt tokens | N/A for Chat; Studio has own cache metrics | Client functions | Client BM25 | Local | Paginated native `GET /v1beta/models` (enrich); 4 curated offline; discovered Chat Completions | Curated menus: reject `none`; some reject `minimal`; xhigh/max/ultra → high (`normalize_gemini_reasoning_effort`) | Gemini vision models accept images by default |
| OpenRouter | none | N/A | Client functions; attribution `HTTP-Referer` / `X-Title` | Client BM25 | Local | Live `/models` opt-in checklist (text+tools only); empty enabled = all disabled | Nested `reasoning: { effort }`; Ultra→Max; `supported_efforts` null = full gateway set | Filter skips non-text / non-tool models |
| Custom | explicitly strips cache keys / affinity | Messages: breakpoints when Messages backend | Client functions only | Client BM25 | Local | Wizard `GET {base}/models` discovery; user selects rows | No provider remap beyond portable Chat sanitization | User-dependent; GLM-5 slug gate still applies |

**Compaction cross-provider:** Codex → other uses `codex_cross_provider_fallback` (plaintext only; never replay opaque Codex items). Export boundary field remains `ever_used_codex` for any `XaiServicePolicy::Denied` profile.

**Tool-search / deferred tools (cross-cutting):** No provider adapter advertises vendor-native `tool_search` / `deferred_tools` wire types. Open Grok’s deferred loading is client-side (BM25 index + Code Mode deferred tool partitioning).

---

## 5. Adapter registry detail (`provider.rs`)

| Adapter struct | Notable overrides |
| --- | --- |
| `XaiProvider` | Defaults only (x-grok headers via trait defaults + doom-loop opt-in elsewhere) |
| `CodexProvider` | `apply_session_affinity_headers` (`session-id`, `thread-id`, `x-client-request-id`) |
| `KimiProvider` | `sanitize_chat_request`: clear temp/top_p/penalties/`service_tier` |
| `FireworksProvider` | Clear `reasoning_effort`; strip per-message `model_id`; normalize tool JSON Schema |
| `DeepSeekProvider` | Strip `model_id`; clear `service_tier` |
| `MetaProvider` | Defaults; Responses patch via dialect |
| `OpenCodeGoProvider` | Strip `model_id`; clear `service_tier` |
| `WaferProvider` | Clear `reasoning_effort` + `service_tier`; strip `model_id` |
| `ZaiProvider` | Keep effort; set `ChatThinkingMode::enabled` when effort present |
| `RuninfraProvider` | Remap Flash effort via `normalize_runinfra_deepseek_v4_flash_effort` |
| `GeminiProvider` | Clear `thinking` / `service_tier`; `normalize_gemini_reasoning_effort` |
| `OpenRouterProvider` | Map effort → nested `reasoning`; copy `reasoning_content` → `reasoning` |
| `CustomProvider` | Strip thinking/reasoning/service_tier/`model_id`; Messages `anthropic-version` default header |

Dialect patch helpers: `patch_codex_responses_request`, `patch_deepseek_responses_request`,
`patch_meta_responses_request`, `patch_openai_responses_request`.

---

## 6. Catalog strategies (summary)

| Strategy | Providers |
| --- | --- |
| Live primary + disk cache | xAI (`models_cache.json`), Codex (`codex_models_cache.json`) |
| Embedded partition + optional live enrich | Kimi Platform / Code (`default_models.json` filtered by `KimiApiEndpoint`) |
| Curated fixed set; live enrich only | Fireworks |
| Curated ∩ live availability | DeepSeek, Meta |
| Live replace + curated fallback | Z AI, RunInfra |
| Live ids + curated context windows | Wafer |
| Live paginated + curated offline defaults | Gemini |
| Live ∩ external metadata; opt-in enable list | OpenCode Go (models.dev), OpenRouter |
| User discovery / BYO rows only | Custom |

Orchestration entry points in `ModelsManager` (`agent/models.rs`):
`start_*_models_query` / `refresh_*_models` for each provider above.

---

## 7. Login / settings UI surface

`/login` picker (`LoginCommand::provider_items`) — 13 entries:

`xai`, `codex`, `kimi`, `fireworks`, `deepseek`, `meta`, `opencode-go`,
`wafer`, `zai`, `runinfra`, `gemini`, `openrouter`, **`antigravity`**
(not a `ModelProvider`).

Settings secret keys: `kimi_api_key`, `kimi_code_api_key`,
`fireworks_api_key`, `deepseek_api_key`, `meta_api_key`,
`opencode_go_api_key`, `wafer_api_key`, `zai_api_key`, `runinfra_api_key`,
`gemini_api_key`, `openrouter_api_key`; plus opt-in model checklists
`opencode_go_models`, `openrouter_models`. Custom endpoint via
`custom_provider_wizard` / `custom_models.*` (no `/login custom`).

Web-search source settings include per-provider keys such as
`toolset.web_search_source.kimi_code`, `….opencode_go`, `….openrouter`
(`settings/defs.rs`).

---

## 8. Tests (provider-related anchors)

| Area | Commands / locations |
| --- | --- |
| Profile / backend matrix | `cargo test --locked -p xai-grok-sampling-types` (`types.rs` provider profile tests) |
| Adapter registry / cache policy | `xai-grok-sampler/src/provider.rs` `#[cfg(test)]` (`PROVIDER_REGISTRY` parity, `prompt_cache_and_event_policy_follow_provider_profile`, dialect patch tests) |
| Actor / stream | `cargo test --locked -p xai-grok-sampler --test test_actor` |
| Messages `cache_control` | `conversation.rs` + `stream/messages_tests.rs` |
| Per-catalog unit tests | `mod tests` inside each `*_models.rs`; `model_image_input.rs` GLM-5 tests |
| Auth scopes | `auth/storage.rs` `provider_api_key_tests` (Kimi Platform vs Code isolation) |
| Codex auth | `cargo test --locked -p xai-grok-shell --test codex_auth_contract` |
| Auxiliary routing | `--test auxiliary_provider_routing` |
| Custom discovery | `--lib custom_providers` / `custom_models` |
| Login picker | `pager/.../dispatch/tests/auth.rs` (13 providers incl. antigravity) |
| Code Mode | `-p xai-grok-code-mode`, `-p xai-grok-code-mode-protocol` |
| Compaction / export | `session/compaction.rs`, `session/storage/jsonl/tests.rs` (`mark_ever_used_codex`) |
| Session ACP | `session/acp_session_tests/` (auth isolation, model switch, compaction flows) |

---

## 9. Surprises / load-bearing quirks (for later slices)

1. **One enum, two Kimi worlds:** `ModelProvider::Kimi` + `KimiApiEndpoint` partition; scopes `kimi::api_key` vs `kimi_code::api_key`; hosts Moonshot vs `api.kimi.com/coding/v1`; incompatible slugs (`kimi-k3` vs `k3` / `kimi-for-coding*`).
2. **Fireworks clears `reasoning_effort` on the wire** even though the curated catalog advertises a low/medium/high menu and `/fast` service tiers.
3. **Only Codex** sets `prompt_cache_key` + session-affinity headers; DeepSeek/Meta/Custom Responses dialects **strip** cache keys.
4. **Anthropic `cache_control` ephemeral breakpoints** apply on any Messages backend (xAI Messages, OpenCode Go Anthropic models, Custom Messages) via `apply_cache_breakpoints` — not provider-specific adapters.
5. **Custom profile enables `google_ai_studio`** in `ProviderBackends` even though built-in Gemini is the primary Google path; Custom remains least-privilege (no hosted tools / Code Mode / session OAuth).
6. **RunInfra `/v1/responses` is intentionally not a `ResponsesDialect`** — profile stays Chat-only.
7. **No vendor-native tool-search dialect** in Open Grok today; deferred tools are local BM25 + Code Mode.
8. **Antigravity** logs in via `/login` but has no `ModelProvider` / adapter / catalog.
9. **Export boundary** still serializes as `ever_used_codex` for every denying profile (Wafer, Z AI, Gemini, …), not just Codex.
10. **GLM-5 text-only image gate** is slug-based and spans Z AI + Fireworks (`model_image_input.rs`), independent of `ProviderProfile`.

---

## 10. Count

| Bucket | Count |
| --- | --- |
| `ModelProvider` variants | 13 |
| `ProviderAdapter` / `PROVIDER_REGISTRY` entries | 13 |
| Logical inference providers in this map (Kimi×2) | 14 |
| `/login` picker entries (incl. Antigravity) | 13 |
| Auth.json API-key scopes for inference (excl. Perplexity, Codex OAuth file) | `xai::api_key`, `kimi::api_key`, `kimi_code::api_key`, `fireworks::api_key`, `deepseek::api_key`, `meta::api_key`, `opencode_go::api_key`, `wafer::api_key`, `zai::api_key`, `runinfra::api_key`, `gemini::api_key`, `openrouter::api_key` |
