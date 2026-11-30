# Open Grok inference provider map

Lead-owned inventory of every built-in inference provider as of this checkout.
Vendor-doc gaps and executable fix guides live beside this file under
`research/` and `guides/`. The research rubric is
[`_research-rubric.md`](_research-rubric.md).

Kimi Platform and Kimi Code share `ModelProvider::Kimi` but are **two
credential/catalog/host identities**. They are listed separately below.

## Axes (every route is a triple)

1. **`ApiBackend`**: Chat Completions, Responses, Messages, or Google AI Studio.
2. **`ProviderProfile`**: dialect, hosted tools, native search, metadata, session auth, xAI export.
3. **`AuthScheme` / `BearerResolver`**: API key vs OAuth. Adapters never see secrets.

Identity is on **model metadata** (`ModelInfo.provider` + `api_backend`), never
a slug or URL. Types: `crates/codegen/xai-grok-sampling-types/src/types.rs`.

## Registry

| Wire id | Display | Adapter | Profile | Backends | Responses dialect | Hosted tools | Code Mode | Native search | Session auth | xAI exports |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `xai` | xAI | `XaiProvider` | `XAI` | Chat, Responses, Messages | `Xai` | `Xai` | FunctionEnvelope | yes | xAI session | allowed |
| `codex` | OpenAI Codex | `CodexProvider` | `CODEX` | Responses | `Codex` | `OpenAi` | NativeCustomGrammar | yes | Codex OAuth | denied |
| `kimi` (Platform) | Kimi | `KimiProvider` | `KIMI` | Chat | — | client functions | Unsupported | no | `kimi::api_key` | denied |
| `kimi` (Code) | Kimi | `KimiProvider` | `KIMI` | Chat | — | client functions | Unsupported | no | `kimi_code::api_key` | denied |
| `fireworks` | Fireworks AI | `FireworksProvider` | `FIREWORKS` | Chat | — | client functions | Unsupported | no | `fireworks::api_key` | denied |
| `deepseek` | DeepSeek | `DeepSeekProvider` | `DEEPSEEK` | Chat + Responses (V4 Flash) | `DeepSeek` | `OpenAi` | FunctionEnvelope | yes (V4 Flash) | `deepseek::api_key` | denied |
| `meta` | Meta API | `MetaProvider` | `META` | Responses | `Meta` | `OpenAi` | FunctionEnvelope | yes | `meta::api_key` | denied |
| `wafer` | Wafer AI | `WaferProvider` | `WAFER` | Chat | — | client functions | Unsupported | no | `wafer::api_key` | denied |
| `zai` | Z AI | `ZaiProvider` | `ZAI` | Chat | — | client functions | Unsupported | no | `zai::api_key` | denied |
| `runinfra` | RunInfra | `RuninfraProvider` | `RUNINFRA` | Chat | — | client functions | Unsupported | no | `runinfra::api_key` | denied |
| `gemini` | Google Gemini | `GeminiProvider` | `GEMINI` | Chat + Google AI Studio | — | client functions | Unsupported | no | `gemini::api_key` | denied |
| `opencode_go` | OpenCode Go | `OpenCodeGoProvider` | `OPEN_CODE_GO` | Chat **or** Messages per model | — | client functions | Unsupported | no | `opencode_go::api_key` | denied |
| `openrouter` | OpenRouter | `OpenRouterProvider` | `OPENROUTER` | Chat | — | client functions | Unsupported | no | `openrouter::api_key` | denied |
| `custom` | Custom endpoint | `CustomProvider` | `CUSTOM` | Chat, Responses (`OpenAi`), Messages, Google AI Studio | `OpenAi` (vanilla) | none | Unsupported | no | per-row key only | denied |

Adapter registry: `crates/codegen/xai-grok-sampler/src/provider.rs`.

## Files per provider

| Provider | Catalog / discovery | Auth | Adapter hooks of note |
| --- | --- | --- | --- |
| xAI | remote `chat_models_client.rs`, `$OPENGROK_HOME/models_cache.json` | `shell/src/auth/` → `auth.json` | `x-grok-*` headers, doom-loop opt-in |
| Codex | `codex_models.rs`, `codex_models_cache.json` | `codex_auth.rs` → `codex-auth.json` | session/thread/request-id headers, `prompt_cache_key`, `x-codex-turn-state`, Max/Ultra mapping |
| Kimi Platform | `kimi_models.rs` (`KimiApiEndpoint::Platform`) | `kimi::api_key`, `MOONSHOT_API_KEY` | strips temp/top_p/penalties/service_tier |
| Kimi Code | `kimi_models.rs` (`KimiApiEndpoint::Code`) | `kimi_code::api_key`, `KIMI_CODE_API_KEY` | same adapter as Platform |
| Fireworks | `fireworks_models.rs` (curated, enrich-only live) | `fireworks::api_key` | schema normalize, drop `reasoning_effort` + per-message `model_id` |
| DeepSeek | `deepseek_models.rs` | `deepseek::api_key` | Chat sanitization; Responses `DeepSeek` dialect, hosted `web_search` |
| Meta | `meta_models.rs` (curated Muse Spark ∩ live) | `meta::api_key`, `META_API_KEY` | stateless Responses; strips OpenAI storage/cache fields |
| Wafer | `wafer_models.rs` (live `/models`) | `wafer::api_key`, `WAFER_API_KEY` | drop `reasoning_effort` + `service_tier` |
| Z AI | `zai_models.rs` (live + curated) | `zai::api_key`, `ZAI_API_KEY` | `thinking` object from effort |
| RunInfra | `runinfra_models.rs` (live + curated) | `runinfra::api_key`, `RUNINFRA_GATEWAY_KEY` | DeepSeek V4 Flash effort remap to `max` |
| Gemini | `gemini_models.rs` (paginated `/v1beta/models`) | `gemini::api_key`, `GEMINI_API_KEY` / `GOOGLE_API_KEY` | effort remap; `x-goog-api-key`; native Google AI Studio stream |
| OpenCode Go | `opencode_go_models.rs` (opt-in ∩ models.dev) | `opencode_go::api_key` | protocol is **model-owned** |
| OpenRouter | `openrouter_models.rs` (opt-in live) | `openrouter::api_key` | nested `reasoning.effort`; `delta.reasoning` |
| Custom | `custom_providers.rs` + `custom_models.rs` | row `api_key` / `env_key` only | least privilege; no redirect on discover |

Shared streams: `xai-grok-sampler/src/stream/{chat_completions,responses,messages,google_ai_studio}.rs`.

## Default endpoints and env overrides

| Provider | Default base | Override env | Key env |
| --- | --- | --- | --- |
| xAI | session / catalog | (xAI config) | xAI session / `XAI_API_KEY` |
| Codex | Codex Responses | `GROK_CODEX_INFERENCE_BASE_URL` (trust override) | OAuth store |
| Kimi Platform | `https://api.moonshot.ai/v1` | `OPENGROK_KIMI_API_BASE_URL` | `MOONSHOT_API_KEY` |
| Kimi Code | `https://api.kimi.com/coding/v1` | same env, host-selected | `KIMI_CODE_API_KEY` |
| Fireworks | curated host in `fireworks_models.rs` | provider env | `FIREWORKS_API_KEY` (typical) |
| DeepSeek | official DeepSeek API | process-level base override | `DEEPSEEK_API_KEY` |
| Meta | `https://api.meta.ai/v1` | `OPENGROK_META_API_BASE_URL` | `META_API_KEY` |
| Wafer | `https://pass.wafer.ai/v1` | `OPENGROK_WAFER_API_BASE_URL` | `WAFER_API_KEY` |
| Z AI | `https://api.z.ai/api/coding/paas/v4` | `OPENGROK_ZAI_API_BASE_URL` | `ZAI_API_KEY` |
| RunInfra | `https://api.runinfra.ai/v1` | `OPENGROK_RUNINFRA_API_BASE_URL` | `RUNINFRA_GATEWAY_KEY` / `RUNINFRA_API_KEY` |
| Gemini | `https://generativelanguage.googleapis.com/v1beta/openai/` | `OPENGROK_GEMINI_API_BASE_URL` | `GEMINI_API_KEY` / `GOOGLE_API_KEY` |
| OpenCode Go | catalog per model | — | stored `opencode_go::api_key` |
| OpenRouter | `https://openrouter.ai/api/v1` | `OPENGROK_OPENROUTER_API_BASE_URL` | `OPENROUTER_API_KEY` |
| Custom | user-typed | n/a | row credential |

Stored keys are sent only to **trusted hosts** for that provider. BYOK on a
custom `base_url` is an intentional exception.

## Cache surface today (code)

| Mechanism | Where it lives | Who uses it |
| --- | --- | --- |
| `ConversationRequest.prompt_cache_key` | `sampling-types` conversation model | **Forwarded only on Responses** (`ApiBackend::forwards_prompt_cache_key`) |
| `ProviderAdapter::prompt_cache_key` | sampler trait | **Codex only** (session id). xAI/DeepSeek/Meta/OpenAI dialects return `None` |
| Session affinity headers | `apply_session_affinity_headers` | **Codex only** (`session-id`, `thread-id`, `x-client-request-id`) |
| `x-grok-session-id` | `RequestMetadataPolicy::XGrokHeaders` | **xAI only** (telemetry + implicit cache affinity on their proxy) |
| `cache_control: { type: ephemeral }` | `sampling-types/src/messages.rs` | Messages wire types exist; need audit of whether OpenCode Go / custom Messages actually emit breakpoints |
| `cached_tokens` telemetry | pager `/cache`, shell upload trace | reported when the stream includes it |
| Automatic prefix caching | none as an explicit policy | Chat Completions providers rely on implicit prefix stability only |

**Gap already visible in code:** Chat Completions and Google AI Studio cannot
forward `prompt_cache_key`. Most API-key providers have **no** adapter-level
cache policy. Messages `cache_control` is typed but not a `ProviderProfile` capability.

## Tools surface today (code)

| Kind | Mechanism | Providers |
| --- | --- | --- |
| Client JSON function tools | shared `ConversationRequest.tools` | all except when a profile/tool mode hides them |
| Hosted / cloud tools | `HostedToolDialect::{Xai, OpenAi}` | xAI; Codex/DeepSeek/Meta (OpenAI-shaped `web_search`) |
| Native web search flag | `ProviderProfile.native_web_search` | xAI, Codex, DeepSeek, Meta |
| Client search fallback | Perplexity, Kimi-gated | Kimi only when native is false |
| Code Mode `exec`/`wait` | `CodeModeTransport` | Codex native custom grammar; xAI + DeepSeek + Meta function envelope |
| Tool search / deferred tools | Code Mode `described_tools` / `deferred_tools` in `session/code_mode.rs`; client `tool_search` permission name | **not** a `ProviderProfile` capability; not mapped to Anthropic/OpenAI/Gemini native deferred-tool APIs |
| Parallel tool calls / `tool_choice` | conversation + backend mappings | shared; provider sanitizers may strip extras |

`ModelInfo` has `experimental_supported_tools`, `supports_backend_search`,
`supports_standalone_web_search`, `tool_mode`, `apply_patch_tool_type`.
There is **no** first-class `supports_tool_search` or `supports_hosted_code_execution`.

## Catalog / capability surface today (`ModelInfo`)

Present: `context_window`, `max_completion_tokens`, `api_backend`, `provider`,
`reasoning_effort(s)`, `supports_reasoning_effort`, `service_tiers`,
`supports_reasoning_summary_parameter`, `supports_backend_search`,
`auto_compact_threshold_percent`, `codex_model` / `codex_multi_agent_v2`.

**Missing as a shared field:** input modalities (image/audio/pdf/video),
output modalities, explicit vs implicit cache, native tool-search, structured
output support, thinking budget vs effort. Image acceptance is a **side table**
(`model_image_input`) rather than catalog metadata — GLM-5 text-only is one
example.

Catalog policies:

| Provider | Live `/models` | Curated | Picker default |
| --- | --- | --- | --- |
| xAI | yes (cache file) | remote catalog | xAI defaults |
| Codex | live Codex catalog | cache file | Codex defaults |
| Kimi | per-endpoint discover | embedded families | endpoint-specific |
| Fireworks | enrich only | curated list is source of truth | curated |
| DeepSeek | intersect live ∩ curated | curated direct | curated |
| Meta | intersect live ∩ curated Muse Spark | three Muse Spark entries | curated |
| Wafer | live authoritative (ids) | window heuristics by id | live |
| Z AI | live + curated fallback | prefix windows | live then fallback |
| RunInfra | live + curated hosted fallback | known reasoning menus | live then fallback |
| Gemini | paginated AI Studio | four bundled defaults | live then fallback |
| OpenCode Go | opt-in ∩ models.dev | empty enabled list | nothing until enabled |
| OpenRouter | opt-in live, text+tools | empty enabled list | nothing until enabled |
| Custom | `GET {base}/models` discover (no persist) | user-selected rows | wizard |

## Compaction today

| Path | Who |
| --- | --- |
| Local / summary compaction (Grok Build) | default for xAI and most Chat providers |
| Remote Compaction V2 over streaming `/responses` | Codex |
| Legacy unary `/responses/compact` | Codex feature-flag off |
| Opaque history projection | dialect-scoped; Codex → xAI uses **plaintext fallback only** |
| Auxiliary summarizer | must not inherit the wrong provider credentials or opaque tool payloads |
| Prefire two-pass | `session/two_pass.rs` (shell-only builders) |

There is **no** `CompactionStrategy` on `ProviderProfile`. Chat providers do
not declare whether the vendor has a native compact endpoint.

## Adapter sanitization (swap hazards)

These are the one-off rewrites a later standardization wave should turn into
named profile hooks instead of copy-paste in `sanitize_chat_request`:

- Drop per-message `model_id` (Fireworks, DeepSeek, OpenCode Go, Wafer, Z AI, RunInfra, Gemini, OpenRouter, Custom).
- Drop `service_tier` (almost everyone except xAI/Codex/Fireworks priority).
- Drop `reasoning_effort` (Fireworks, Wafer) vs keep and remap (Z AI, RunInfra, Gemini, OpenRouter).
- Nested `reasoning` object (OpenRouter) vs top-level effort vs Z AI `thinking` object.
- Fireworks JSON-schema normalization.
- Kimi sampling-field strip (coding-lane policy applied to **both** Kimi endpoints).
- Custom: also drop nested `reasoning` and message `reasoning`.

## Shared types that should grow (preview)

See `guides/cross-cutting.md` (wave 0 output) for the executable version. The
map-level intent:

1. `CachePolicy` on `ProviderProfile` (implicit / explicit / automatic + wire keys, including Chat Completions and Messages).
2. `ToolDiscovery` on `ProviderProfile` (all-tools / native tool-search / client deferred / none).
3. `CompactionStrategy` on `ProviderProfile` (local summary / remote compact / none) with opaque-item isolation unchanged.
4. `ModelCapabilities` on catalog entries (modalities, structured output, cache, hosted tools) filled from live `/models` when the vendor sends them.
5. Trait defaults on `ProviderAdapter` so a new Chat Completions provider inherits prefix-stable implicit cache + client tools without a custom sanitizer fork.

## Tests (starting set)

```sh
cargo test --locked -p xai-grok-sampling-types
cargo test --locked -p xai-grok-sampler --test test_actor
cargo test --locked -p xai-grok-shell --test codex_auth_contract
cargo test --locked -p xai-grok-shell --test auxiliary_provider_routing
cargo test --locked -p xai-grok-shell --lib custom_providers
cargo test --locked -p xai-grok-shell --lib custom_models
cargo test --locked -p xai-grok-code-mode
```

Plus each `*_models.rs` module tests and pager login/settings tests for the
touched provider.
