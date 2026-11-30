# Custom endpoint — gap analysis

Wave 0 research for `ModelProvider::Custom` / `ProviderProfile::CUSTOM` /
`CustomProvider`. Research date: 2026-11-30. Public-doc fetches via Exa
(`web_search_exa` + `web_fetch_exa`) against OpenAI Chat Completions,
OpenAI Responses, Anthropic Messages, and Google AI Studio REST.

**Product stance:** Custom is **not a service**. It is the least-privileged
profile for a server address the user typed. A later wave must not turn it
into a fourth first-party provider (no hosted tools, no OAuth, no Code Mode,
no `x-grok-*`, no hostname-inferred protocol).

## 1. Scope

| Axis | Value |
| --- | --- |
| Identity | `ModelProvider::Custom` (`"custom"` / aliases `custom_endpoint`, `byok`, `byo`). Display name **Custom endpoint**. Identity lives on each wizard-saved `[model.<key>]` row (`provider = "custom"`). **Never** inferred from hostname, model slug, or URL path. |
| Profile | `ProviderProfile::CUSTOM` in `crates/codegen/xai-grok-sampling-types/src/types.rs` |
| Adapter | `CustomProvider` in `crates/codegen/xai-grok-sampler/src/provider.rs` (credential-free) |
| Backends (profile) | Chat Completions **yes**; Responses `Some(ResponsesDialect::OpenAi)`; Messages **yes**; Google AI Studio **yes** |
| Backends (wizard UI) | Chat Completions, Responses, Messages only (`WIRE_FORMATS` is length 3) |
| Responses dialect | Vanilla `OpenAi`: stateless full-input replay, `store: false`, no `previous_response_id`, no cache-key affinity, no service tier, no opaque-history replay |
| Code Mode | `CodeModeTransport::Unsupported` |
| Hosted tools | `hosted_tool_dialect: None` |
| Native web search | `false` |
| Request metadata | `RequestMetadataPolicy::StandardHeadersOnly` (strip `x-grok-*`) |
| Session auth | `BuiltInSessionAuthKind::ApiKeyOnly` |
| xAI services | `XaiServicePolicy::Denied` (closes monotonic export boundary; serialized field still named `ever_used_codex`) |
| Auth store | **None.** No `auth.json` scope, no trusted hosts, no curated catalog. Credential is the row's `api_key`, `env_key`, or a trusted-layer `[auth_provider.<name>]` helper. |
| Discovery | `GET {base}/models`, no redirect follow, 20 s timeout, key-redacted errors. ACP `open-grok/custom-providers/discover` is read-only. |

`ApiBackend` × `ProviderProfile` × `AuthScheme` stay independent: choosing
Responses does not grant Codex OAuth; choosing Messages does not grant
Anthropic-hosted tools; a hostname never selects a protocol.

## 2. Code map

### Types / profile

- `ModelProvider::Custom` — `crates/codegen/xai-grok-sampling-types/src/types.rs` (`as_str` = `"custom"`, `name` = `"Custom endpoint"`).
- `ProviderProfile::CUSTOM` — same file. `backends.google_ai_studio: true` even though the pager wizard does not offer that format.
- `ResponsesDialect::OpenAi` — vanilla OpenAI Responses contract used only by Custom.
- `ApiBackend::{ChatCompletions, Responses, Messages, GoogleAiStudio}`.
- `AuthScheme::{Bearer, XApiKey, XGoogApiKey}`.

### Adapter (credential-free)

`CustomProvider` implements:

| Method | Behavior |
| --- | --- |
| `sanitize_chat_request` | Drop `service_tier`, `thinking`, nested `reasoning`, per-message `model_id` and `reasoning`. **Keep** `reasoning_effort`, `temperature`, `tools` (function only). |
| `apply_default_headers` | `sanitize_headers` (strip `x-grok-*`). On Messages only, `entry().or_insert()` `anthropic-version: 2023-06-01` — never overwrite an explicit header. |
| `patch_responses_request` | Trait default → `patch_openai_responses_request` |
| `prompt_cache_key` | Trait default → `None` for `ResponsesDialect::OpenAi` |
| `supports_turn_state` | `false` (Codex-only) |
| `sends_doom_loop_opt_in` | `false` |
| `normalizes_response_events` | `true` (OpenAi dialect) |
| `ignores_unknown_response_event` | `false` (strict; Codex-only ignore) |

`patch_openai_responses_request` removes: `background`, `client_metadata`,
`conversation`, `metadata`, `previous_response_id`, `prompt`,
`prompt_cache_key`, `prompt_cache_retention`, `safety_identifier`,
`service_tier`, `stream_options`, `truncation`. It **keeps** `store` (client
layer already defaulted it to `false`), clamps `reasoning.effort` to OpenAI's
`minimal|low|medium|high` (`xhigh`/`max`/`ultra` → `high`; `none` omits
effort), drops `reasoning.summary`, and drops empty `include` arrays.

Registry slot: `PROVIDER_REGISTRY[12]`, `provider_adapter(ModelProvider::Custom)`.

### Discovery / catalog

- `crates/codegen/xai-grok-shell/src/custom_providers.rs`
  - `CustomWireFormat` — **four** values: `ChatCompletions`, `Responses`,
    `Messages`, `GoogleAiStudio`.
  - `normalize_server_address` — https default, http allowed (flagged), reject
    userinfo/query/fragment/non-http, strip operation suffixes
    (`/chat/completions`, `/completions`, `/responses`, `/messages`,
    `/models`), add `/v1` when path empty.
  - `discover_models` / `list_models` — `GET {base}/models`,
    `redirect::Policy::none()`, 20 s, 32 MiB cap. Auth: Bearer (Chat/Responses),
    `x-api-key` + `anthropic-version` (Messages), `x-goog-api-key` (Google AI
    Studio).
  - `parse_model_entries` — `{data:[…]}`, `{models:[…]}`, or bare array. Id
    from `id`/`model`/`name`; window from `context_window` / `context_length`
    / `max_model_len` / `max_input_tokens` / `inputTokenLimit`; default
    `DEFAULT_CONTEXT_WINDOW = 200_000`.
  - `catalog_key` = `{host-slug}:{sanitized-id}` (TOML-legal).
  - `safe_error_excerpt` / `redact` — 300 chars, key replaced with
    `[redacted]`.
- `crates/codegen/xai-grok-shell/src/custom_models.rs`
  - `CustomModelRecord` / `CustomModelPublicRecord` — public JSON never
    echoes `api_key`.
  - `resolved_auth_scheme` — explicit `auth_scheme` wins; else only
    `provider = "custom"` + `api_backend = messages` → `x_api_key`; Google AI
    Studio → `x_goog_api_key`. Built-in providers never get a derived header.
  - Still carries Codex-shaped `use_responses_lite` /
    `experimental_supported_tools` (consumed only on Codex routes).
- Persistence: `crates/codegen/xai-grok-shell/src/util/config/persist.rs`
  (`open-grok/custom-models/upsert` / `upsert-many`).
- ACP: `crates/codegen/xai-grok-shell/src/agent/mvp_agent/acp_agent.rs`
  methods `open-grok/custom-providers/discover`,
  `open-grok/custom-models/{list,upsert,upsert-many,delete}`.

### Pager wizard

- UI state: `crates/codegen/xai-grok-pager/src/views/custom_provider_modal.rs`
  (`WIRE_FORMATS: [WireFormatChoice; 3]` — **no Google AI Studio radio**).
- Dispatch: `crates/codegen/xai-grok-pager/src/app/dispatch/custom_provider.rs`
  (pure `Action` → `Effect`; discovery/save I/O in effects).
- Tests: `crates/codegen/xai-grok-pager/src/app/dispatch/tests/custom_provider.rs`.

### Auth / isolation

- `resolve_credentials` (`shell/src/agent/config.rs`): own `api_key`/`env_key`
  → `[auth_provider]` cached token → `ApiKeyOnly` stored-key path.
- `trusted_built_in_session_endpoint` lists Kimi/Fireworks/DeepSeek/Meta/
  OpenCode Go/Wafer/Z AI/RunInfra/Gemini/OpenRouter. **Custom is not listed**,
  so a Custom row with no own credential never receives `auth.json` keys,
  Codex OAuth, or the xAI session / `XAI_API_KEY` fallback.
- 401: `SamplerTurnOutcome::RefreshAuthAndResubmit` for Custom is a hard
  error — *"cannot be refreshed automatically"* (`turn.rs`).
- Web search source: `WebSearchConfig::Disabled` for Custom
  (`tools/config.rs`). Client bash/read tools still exist; hosted search does
  not.

### Shared mappings that Custom inherits

- Chat: `From<ConversationRequest> for ChatCompletionRequest` — function
  tools, `tool_choice`, JSON-schema `response_format`, `reasoning_effort`.
  `search_parameters: None`. No `prompt_cache_key` field on
  `ChatCompletionRequest`.
- Responses: `CreateResponse` mapping sets `previous_response_id: None`,
  copies `prompt_cache_key` from the conversation (Custom adapter then
  **deletes** it), `store: None` then client `apply_response_defaults` forces
  `store: Some(false)` and always appends
  `include: reasoning.encrypted_content`.
- Messages: `build_messages_request` **unconditionally** calls
  `apply_cache_breakpoints` (system last block + transcript tip + previous
  assistant, ≤4 ephemeral markers). `CacheControl` is `{type: "ephemeral"}`
  with **no TTL**. `MessagesRequest` has **no** top-level `cache_control`.
  `ToolParam` has **no** `cache_control`. If `reasoning_effort` maps,
  thinking is `Adaptive { display: Summarized }` plus `output_config.effort`.
- Google AI Studio: `build_google_ai_studio_request` — Custom has no extra
  sanitizer on this path.

### Tests (owned / adjacent)

| Crate | Filter |
| --- | --- |
| `xai-grok-shell --lib` | `custom_providers`, `custom_models` |
| `xai-grok-sampler` | `custom_provider_policy_is_fail_closed_for_untrusted_endpoints`, `custom_chat_request_keeps_only_the_portable_openai_surface`, `custom_messages_pins_anthropic_version_without_overriding_an_explicit_one`, `custom_responses_sends_only_the_vanilla_openai_surface` |
| `xai-grok-pager` | `app/dispatch/tests/custom_provider.rs`, settings e2e `custom_provider_wizard` |

## 3. Public contract (2026)

Fetched 2026-11-30. Custom has **no vendor of its own**; the contract is
"what a BYO server *could* speak" vs "what Open Grok strips."

### OpenAI Chat Completions

- Create: <https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create>
- Prompt caching: <https://developers.openai.com/api/docs/guides/prompt-caching>
- Migrate / Responses vs Chat: <https://developers.openai.com/api/docs/guides/migrate-to-responses>
- List models: <https://developers.openai.com/api/reference/resources/models/methods/list>

Documented request fields a BYO OpenAI-compatible host **might** accept:

- `tools` / `tool_choice` — function tools and (on OpenAI itself) `type: custom` grammar tools.
- `prompt_cache_key` — routing / accounting; replaces `user` for cache bucketing. On GPT-5.6+ OpenAI routes automatically; the key is optional.
- `prompt_cache_options` `{mode: implicit|explicit, ttl}` — GPT-5.6+; explicit breakpoints via `prompt_cache_breakpoint` on content blocks (up to four writes).
- `prompt_cache_retention` — **deprecated**; use `prompt_cache_options.ttl`.
- `store` — Chat Completions default `false` in the reference; used for distillation/evals, not conversation continuity.
- `reasoning_effort` — reasoning models; Chat Completions tool-calling with effort other than `none` is restricted on GPT-5.4+.
- Hosted tools are **not** a Chat Completions feature (guide: write your own integration).

List models: `GET /models`, `Authorization: Bearer`, envelope
`{"object":"list","data":[{id,object,created,owned_by,…}]}`. No context window
on the official object.

### OpenAI Responses

- Create: <https://developers.openai.com/api/reference/resources/responses/methods/create>
- Prompt caching (Responses mode): <https://developers.openai.com/api/docs/guides/prompt-caching?prompt-cache-api=responses>
- Hosted tools: <https://developers.openai.com/api/docs/guides/tools>, web search <https://developers.openai.com/api/docs/guides/tools-web-search?api-mode=responses>
- Python params (store / previous_response_id): <https://raw.githubusercontent.com/openai/openai-python/main/src/openai/types/responses/response_create_params.py>

Documented and **intentionally stripped** by Custom:

| Field | Vendor default / role | Custom |
| --- | --- | --- |
| `store` | Defaults **true** when omitted; ZDR uses `store: false` + encrypted reasoning replay | Client forces `false`; adapter keeps it |
| `previous_response_id` | Server-side chain; billed as input | **Removed** |
| `conversation` | Persistent conversation object | **Removed** |
| `prompt_cache_key` | Cache routing / accounting | **Removed** |
| `prompt_cache_retention` / `prompt_cache_options` | TTL / explicit breakpoints | **Removed** / not modeled |
| Hosted `web_search`, `file_search`, `code_interpreter`, `computer_use`, remote MCP | Built-in tools | Profile `hosted_tool_dialect: None` |
| `background` | Async run | **Removed** |
| `include: reasoning.encrypted_content` | Required for stateless reasoning with `store: false` | Client **always injects** |
| `context_management` compaction | Remote compact threshold | Not sent |

### Anthropic Messages

- Create: <https://platform.claude.com/docs/en/api/messages>
- Prompt caching: <https://platform.claude.com/docs/en/build-with-claude/prompt-caching>
- Tool use + caching: <https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-use-with-prompt-caching>
- Tool reference (server vs client, `tool_search`, `defer_loading`): <https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-reference>
- Working with messages: <https://platform.claude.com/docs/en/build-with-claude/working-with-messages>

Documented:

- Headers: `x-api-key`, `anthropic-version` (current examples use **`2026-10-21`**).
- Explicit `cache_control` on blocks: `{type: "ephemeral", ttl?: "5m"|"1h"}`. Up to 4 breakpoints. Prefix order `tools` → `system` → `messages`. 20-block lookback.
- **Automatic** caching: top-level request `cache_control` (not on Bedrock).
- Usage: `cache_read_input_tokens`, `cache_creation_input_tokens`.
- Client JSON tools: `name` + `input_schema`. Optional `cache_control` on the last tool, `strict`, `defer_loading`.
- Server/hosted tools we must **not** send on Custom: `web_search_*`, `web_fetch_*`, `code_execution_*`, `tool_search_tool_*`, `mcp_toolset`.
- Messages API is **stateless**; replay full history. Thinking blocks must round-trip.

### Google AI Studio (profile-supported, wizard-hidden)

- List: `GET https://generativelanguage.googleapis.com/v1beta/models` — <https://aistudio.google.com/api-reference/models/list-models>
- Generate: `POST /v1beta/models/{model}:generateContent` / `:streamGenerateContent` — <https://aistudio.google.com/api-reference/generate-content>
- Auth: `x-goog-api-key` — <https://ai.google.dev/api>
- Envelope `{models: [...]}` with `name` (`models/{id}`), `displayName`, `inputTokenLimit`, pagination `pageToken`. Not OpenAI `{data:[{id}]}`.

## 4. Capability matrix

Legend: **Supported** / **Partial** / **Missing** / **N/A**. Custom has no
API of its own; "documented" means the protocol a BYO server *could* speak.

### A. Prompt caching

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Implicit prefix caching (stable system/tools/history) | **Partial** | Full-input replay on all backends; local compaction can break a warm prefix. No Custom-specific prefix policy. | OpenAI automatic prefix cache; Anthropic requires `cache_control` to opt in. |
| Explicit `cache_control` / breakpoints | **Partial** (Messages always-on) | `apply_cache_breakpoints` in `build_messages_request` for **every** Messages caller, including Custom. No TTL. No top-level automatic field. No tool-definition breakpoint. | Anthropic 2026: block-level + top-level automatic; `ttl` `5m`/`1h`. |
| Automatic provider-side caching (OpenAI) | **Partial** | Relies on prefix stability only. Chat has no `prompt_cache_key` / `prompt_cache_options`. Responses **strips** `prompt_cache_key`. | OpenAI GPT-5.6+ implicit breakpoints; older models want `prompt_cache_key` for routing. |
| Session affinity / `prompt_cache_key` | **Missing** (deliberate default) | `CustomProvider::prompt_cache_key` → `None`; adapter deletes body key. | OpenAI documents the field on Chat + Responses. |
| Sticky routing / `x-grok-*` | **N/A** | StandardHeadersOnly strips `x-grok-*`. | Must never send first-party routing headers to a user host. |
| Cache TTL / retention | **Missing** | `prompt_cache_retention` stripped on Responses; `CacheControl` has no `ttl`. | OpenAI `prompt_cache_options.ttl`; Anthropic `ttl`. |
| Reporting `cached_tokens` | **Supported** | Shared `TokenUsage.cached_prompt_tokens` from OpenAI `cached_tokens` and Anthropic `cache_read_input_tokens`; `/cache` UI. | Both vendors report cache reads. |
| Compaction vs warm prefix | **Partial** | Local/summary compaction (not remote). Compacted history is a new prefix. | OpenAI: `context_management` compaction invalidates prefix from first change. |

### B. Tools

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Client function tools | **Supported** | Shared `ConversationRequest.tools` → Chat function tools / Messages `ToolParam` / Google function declarations. Parallel `tool_choice`. | OpenAI function tools; Anthropic user-defined tools. |
| Native / hosted / cloud tools | **Missing** (deliberate) | `hosted_tool_dialect: None`; `hosted_tools_for_provider` returns `[]`; web-search source Disabled. | OpenAI Responses hosted `web_search` etc.; Anthropic server tools. **Do not enable on Custom.** |
| Native tool search / deferred tools | **Missing** (deliberate) | Not a `ProviderProfile` flag; Code Mode deferred tools require Responses + Code Mode transport. | Anthropic `tool_search_*` + `defer_loading`; OpenAI custom tools are not this. **Do not enable on Custom.** |
| Strict schemas / additionalProperties | **Partial** | Chat JSON schema `strict: true` when `json_schema` set. Messages native schema blocked when tools present (`supports_native_schema` false). No Custom schema rewrite. | OpenAI strict subset; Anthropic `strict` on tools. |
| Streaming tool-call deltas | **Supported** (shared streams) | Chat/Responses/Messages stream parsers. `stream_tool_calls` is an xAI Responses body flag; Custom Responses does not need it. | Vendors stream argument fragments. |
| Tool result size caps | **Supported** (shared) | Shared truncation; Messages breakpoints skip `Thinking` blocks. | Anthropic: changing tools invalidates the whole cache prefix. |

### C. Models and capabilities

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Live `/models` | **Partial** | Discover-only; user picks rows. No pagination. OpenAI `{data}` + Google `{models}` + bare array. Window fields opportunistic; else 200k. | OpenAI list has no window. Google list is paginated with `inputTokenLimit`. Anthropic Models API is a different shape. |
| Curated fallback | **N/A** | No curated catalog by design. | — |
| Context / max output / max request bytes | **Partial** | `context_window` per row; `max_request_bytes` inherited from backend default (50 MiB Chat/Responses/GAS, 30 MB Messages) or `[model.*]` / `[model_providers.*]`. Discovery does not capture `max_output`. | Google `inputTokenLimit`/`outputTokenLimit` exist but Custom parser only reads `inputTokenLimit` among Google-ish names. |
| Multimodality | **Partial** | Shared image parts on all three (four) backends. No catalog `supports_image`. | All three vendors accept images; Custom cannot advertise it per row from discovery. |
| Reasoning efforts | **Partial** | Chat: `reasoning_effort` forwarded (not stripped). Responses: clamped to OpenAI set. Messages: maps to `output_config.effort` + Adaptive thinking when effort is set. No per-row menu from discovery. | OpenAI `reasoning.effort`; Anthropic thinking / `output_config.effort`. Many local clones 400 on these fields. |
| Structured output | **Supported** (shared) | Chat/Responses native JSON schema; Messages via StructuredOutput tool. | OpenAI json_schema; Anthropic output format vs tools mutually constrained. |
| Streaming + reasoning deltas | **Partial** | Shared SSE. Custom Chat **strips** nested `reasoning` on the way out; assistant `reasoning_content` still serializes from history. | OpenAI `delta.reasoning`; Anthropic thinking blocks. |
| Service tiers / `/fast` | **Missing** (deliberate) | `service_tier` stripped on Chat and Responses. | OpenAI `service_tier`. Must not leak Grok-internal routing. |
| Default / recommended coding model | **N/A** | User-selected rows only. | — |

### D. Compaction and history

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Local summary compaction | **Supported** | Shared Grok Build compaction host. Custom is not Codex remote compact. | OpenAI Responses `context_management` is a **different** remote compact; we do not send it. |
| Provider remote compact | **Missing** (deliberate) | No `/responses/compact`, no `context_management`. | OpenAI documents it. Enabling it would store/compact on the user host. |
| Opaque history | **Partial** | OpenAi dialect does not replay xAI X Search or Codex raw compact items (`raw_responses_input_replacements`). Encrypted reasoning items in `input` are left in place; `include` asks for more. | OpenAI ZDR: replay `encrypted_content` with `store: false`. |
| Cross-provider switch | **Supported** | Denied xAI services → monotonic `ever_used_codex`. Opaque foreign items not projected. | Architecture contract. |
| Auxiliary summarizer routing | **Supported** (shared) | Must not inherit wrong credentials; Custom row key stays on the row. | — |

### E. Auth, isolation, live switch

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Credential store | **Supported** | Per-row `api_key`/`env_key`; public records use `has_api_key`. No `auth.json` scope. | User guide 11 still lists session/`XAI_API_KEY` as fallbacks 3–4; **code does not** for Custom. |
| Trusted hosts | **N/A** | Custom has none; that is the isolation. | Architecture: first-party session creds only to trusted inference hosts. |
| 401 refresh | **N/A** | Hard fail, no refresh. | API-key-only. |
| Logout | **N/A** | Delete/edit the `[model.*]` row. | — |
| FIFO live mutation | **Partial** (shared settings path) | Wizard save uses the custom-models mutation generation. | Shared live-switch contract. |
| Export boundary | **Supported** | `xai_services: Denied`. | Frozen field name `ever_used_codex`. |
| Hosted-search / image-video routing | **Supported** | Native search off; image_gen stays explicit xAI/Codex routes, not Custom. | Architecture § isolation. |

### F. Wire protocol

| Axis | Score | Code | Docs |
| --- | --- | --- | --- |
| Chat Completions | **Supported** | Wizard + profile + adapter sanitizer. | OpenAI create Chat Completions. |
| Responses (vanilla OpenAI) | **Partial** | Dialect OpenAi + `patch_openai_responses_request`. Body is **not** the portable subset: client still injects `include: reasoning.encrypted_content` and `parallel_tool_calls: true`. | OpenAI create Responses. |
| Messages | **Partial** | Wizard + `anthropic-version` default **`2023-06-01`**. Always-on `cache_control` + optional Adaptive thinking. | Anthropic examples pin **`2026-10-21`**. |
| Google AI Studio | **Partial** | Profile + `CustomWireFormat` + `auth_scheme` derivation. **Wizard omits it.** Discovery is unpaginated `GET {base}/models`. | Official list is paginated `GET /v1beta/models`. |
| SSE unknown-event policy | **Supported** | OpenAi dialect normalizes known events; does **not** ignore unknown `response.*` (strict). | Forward-compatible ignore is Codex-only. |
| Request sanitization | **Partial** | Chat/Responses sanitizers exist; Messages/Google inherit shared builders (cache_control / thinking leak onto clones). | Strict clones reject unknown fields. |
| Code Mode transport | **N/A** | `Unsupported`. | Code Mode requires a Responses dialect that owns `exec`. |

## 5. Gaps and issues

Numbered. Proposed fixes stay **per-row opt-in** or **fail-closed portable
surface**. They must not grow Custom into a hosted-tool / OAuth provider.

### P0 — protocol surface the wizard advertises is not portable

1. **Responses `include: reasoning.encrypted_content` is injected for Custom.**
   - Current: `SamplingClient::apply_response_defaults` always appends
     `IncludeEnum::ReasoningEncryptedContent`. `patch_openai_responses_request`
     only drops **empty** `include` arrays, so a Custom Responses request
     still asks a user host for encrypted reasoning. Tests seed `"store": false`
     and then assert `include[0] == reasoning.encrypted_content`.
   - Documented: OpenAI lists that include as the ZDR/stateless reasoning
     hook. Local OpenAI-compatible `/responses` servers (vLLM, proxies) often
     400 on unknown `include` values.
   - Direction: default Custom Responses to **omit** `include` unless the row
     opts into `encrypted_reasoning = true` (OpenAI ZDR replay). Keep
     `store: false`. Do not send `previous_response_id` either way.
   - Files: `xai-grok-sampler/src/client.rs` (`apply_response_defaults` must
     become provider-aware **or** Custom's patch must strip the include);
     `provider.rs` `patch_openai_responses_request`; Custom adapter tests.

2. **No confirmed credential-isolation P0.** Redirect-follow is off, first-party
   session keys cannot attach (`ApiKeyOnly` + no trusted host), `x-grok-*`
   headers are stripped twice, hosted tools are empty, Code Mode is
   Unsupported. Do not "fix" isolation by adding a Custom auth store.

### P1 — missing capability or compatibility that a BYO row should be able to opt into

3. **Messages `cache_control` is always-on, not a row knob.**
   - Current: `apply_cache_breakpoints` runs for every Messages request,
     including Custom. `CacheControl` has no `ttl`. Top-level automatic
     `cache_control` is unmodeled. `ToolParam` cannot carry a breakpoint, so
     the `tools` prefix is never explicitly cached.
   - Documented: Anthropic opt-in (block or top-level). Bedrock rejects
     top-level. Clones that echo Anthropic JSON but ignore `cache_control`
     may 400.
   - Direction: default Custom Messages to **strip** `cache_control` (portable
     clone surface). Per-row opt-in `cache_control = "ephemeral"` (and
     optional `ttl = "5m"|"1h"`) for native Anthropic. Shared
     `MessagesRequest.cache_control` + `CacheControl.ttl` belong in
     sampling-types with a default no-op for other Messages users until they
     opt in. Do **not** send Anthropic server tools.
   - Files: `sampling-types/src/messages.rs`, `conversation.rs`
     `build_messages_request` / `apply_cache_breakpoints`; Custom adapter or
     a `ProviderProfile` messages-cache flag; `custom_models.rs` row field.

4. **Chat Completions forwards `reasoning_effort` and has no `prompt_cache_key`.**
   - Current: Custom Chat sanitizer keeps `reasoning_effort`; nested
     `reasoning` is stripped. `ChatCompletionRequest` has no
     `prompt_cache_key` / `prompt_cache_options` / `prompt_cache_breakpoint`.
   - Documented: OpenAI Chat documents all of those. Many Ollama/vLLM/LiteLLM
     Chat servers 400 on `reasoning_effort`.
   - Direction: default-strip `reasoning_effort` on Custom Chat (portable).
     Per-row `passthrough_reasoning_effort = true`. Do **not** auto-send
     `prompt_cache_key`; optional row `prompt_cache_key = "session"` may send
     a **local opaque session id** (never a hostname, never `x-grok-session-id`
     verbatim as a first-party header). `prompt_cache_options` stays out of
     Custom until a shared Chat field exists and other Chat providers get a
     default skip.
   - Files: `CustomProvider::sanitize_chat_request`; optionally
     `ChatCompletionRequest` + conversation mapping (lead-owned glue).

5. **Pinned `anthropic-version: 2023-06-01` is stale vs 2026 docs.**
   - Current: `ANTHROPIC_VERSION` in both `provider.rs` and
     `custom_providers.rs` is `2023-06-01`. Extra headers can override on
     inference; discovery always sends the constant.
   - Documented: Anthropic examples use `2026-10-21`. Thinking /
     `output_config` / automatic cache may require a current version.
   - Direction: keep fail-closed default for clones (old version is safer
     than a too-new one). Per-row / extra_headers already wins on inference
     (`or_insert`). Discovery should send the **same** version the saved row
     will use (today discovery cannot know a future extra header). Document
     that native Anthropic users should set `extra_headers.anthropic-version`.
     Optionally bump the default only behind a row knob
     `anthropic_version = "2026-10-21"`.
   - Files: `custom_providers.rs`, `provider.rs` `ANTHROPIC_VERSION`.

6. **Wizard / profile / docs disagree on Google AI Studio.**
   - Current: `ProviderProfile::CUSTOM.google_ai_studio = true` and
     `CustomWireFormat::GoogleAiStudio` exist; pager `WIRE_FORMATS` has three
     entries; user-guide wizard table lists three; `ModelProvider::Custom`
     comment still says "three supported wire protocols."
   - Documented: Google list/generate are first-class REST, not OpenAI Chat.
   - Direction: **either** add a fourth wizard radio (hand-written config
     already works) **or** drop `google_ai_studio` from `CUSTOM` and tell
     users to use `provider = "gemini"` for AI Studio. Do not infer GAS from
     `generativelanguage.googleapis.com`. If the fourth radio ships, discovery
     must paginate and parse `name` / `displayName` / `inputTokenLimit`.
   - Files: pager `custom_provider_modal.rs`; optionally
     `custom_providers.rs` pagination; types comment; user-guide (not this
     wave unless lead asks).

7. **Discovery does not capture capabilities the later standardization wave wants.**
   - Current: id, display name, one window integer. No reasoning menu,
     modality, max output, tool-calling flag.
   - Documented: OpenAI list is id-only; Google list has token limits and
     `thinking`; Anthropic Models API is separate.
   - Direction: keep discover conservative. Persist only what the user
     selected. Optional later: copy Google `inputTokenLimit` (already
     parsed if present) and allow hand-written `reasoning_efforts` /
     `supports_reasoning_effort` on the row (already on
     `ConfigModelOverride`). Do not invent capabilities from the model slug.

8. **User-guide credential fallback list is wrong for Custom.**
   - Current code: Custom + empty own credential → no session token, no
     `XAI_API_KEY`.
   - User guide `11-custom-models.md` § Credential Resolution still lists
     signed-in session and `XAI_API_KEY` as steps 3–4 for custom models.
   - Direction: lead-owned user-guide correction (this slice must not edit
     it). Implementers must not "fix" the lie by sending `XAI_API_KEY` to a
     user host.

### P2 — cache / perf

9. **No session-local `prompt_cache_key` even when the user pointed Custom at
   real `api.openai.com`.** Implicit OpenAI caching may still hit on a stable
   prefix, but pre-GPT-5.6 routing guidance wants a stable key. Opt-in only
   (see #4). Never copy Codex `session-id` / `thread-id` headers.

10. **Messages tool definitions are not cache-marked.** Anthropic documents
    `cache_control` on the last tool. Open Grok only marks system/transcript
    blocks. Opt-in with the same row knob as #3.

11. **Local compaction vs OpenAI `context_management`.** Keep local compaction.
    Do not send vendor remote compact on Custom (that is stateful storage on
    an untrusted host).

### P3 — polish

12. `CustomModelRecord` still serializes `use_responses_lite` /
    `experimental_supported_tools`. Runtime ignores them unless the row's
    `provider` is Codex. Reject those fields when `provider = "custom"` so
    the upsert API cannot look like a Codex lite opt-in.

13. `ModelProvider::Custom` rustdoc still says three protocols while the
    profile has four.

14. Wizard format step does not mention that Responses is **stateless
    `store: false`** and will not chain `previous_response_id`.

## 6. Cache strategy recommendation

**Default (least privilege, maximize hits without new identity):**

1. Keep a **stable prefix**: tools, system, then history. Local compaction is
   the only prefix reset. Do not shuffle tools mid-session.
2. **Do not** send `prompt_cache_key`, `prompt_cache_retention`,
   `prompt_cache_options`, Codex session-affinity headers, or `x-grok-*`.
3. **Do not** send `previous_response_id` / `conversation` / `store: true`.
   `store: false` stays.
4. Messages: default **off** for `cache_control` on Custom (portable). Today
   it is on; that is gap #3.
5. Measure hits via existing `TokenUsage.cached_prompt_tokens` /
   `cache_creation_prompt_tokens` and the `/cache` status block. A Custom
   Chat route that never forwards a cache key can still show OpenAI automatic
   `cached_tokens` if the host implements prefix cache.

**Per-row opt-in (allowed knobs — still Custom, not a new provider):**

| Knob | Backends | Wire | Default |
| --- | --- | --- | --- |
| `cache_control = "ephemeral"` (+ optional `ttl`) | Messages | Block markers as today; later top-level automatic if the host is native Anthropic | off for Custom |
| `prompt_cache_key = "session"` | Responses, later Chat | Body string = opaque local session id | off |
| `encrypted_reasoning = true` | Responses | `include: reasoning.encrypted_content` | off for Custom (today on) |
| `passthrough_reasoning_effort = true` | Chat / Responses / Messages | Keep effort fields | off for Chat; Responses already clamps |

**Do not add as Custom knobs:** hosted tools, `previous_response_id`,
`store: true`, Code Mode, Anthropic `tool_search` / `defer_loading` of
**server** tools, OpenAI `web_search` hosted tool, Gemini implicit-cache
headers copied from the Gemini provider.

## 7. Tool strategy recommendation

- **Keep** client JSON function tools on every Custom backend. That is the
  portable contract (OpenAI function tools / Anthropic `input_schema` /
  Google `functionDeclarations`).
- **Keep hosted tools none.** A user who needs OpenAI hosted `web_search` or
  Anthropic `web_search_20260318` is pointing at a first-party API and
  should use Codex / a future Anthropic profile — not Custom.
- **Keep tool-search / deferred server tools off.** Client-side Code Mode
  deferred tools are Unsupported because Code Mode is Unsupported. Do not
  emit Anthropic `tool_search_tool_*` or `defer_loading` on Custom.
- **Keep** `WebSearchConfig::Disabled` for Custom. The local `web_search`
  **client** tool (if the toolset includes it independently of hosted
  search) may still run in-process; it must not be declared as a native
  hosted tool on the wire.
- Strict schemas: leave shared Chat/Responses `strict: true` for structured
  output. Do not add Custom-only schema rewriting (that is Fireworks).

## 8. Catalog / capability recommendation

- Live `GET {base}/models` stays **discover-then-select**. Never persist the
  whole list. Never follow redirects.
- Window: keep 200_000 default (conservative; over-large defers compaction
  until the host 400s). Prefer a positive discovered window field when
  present. User `[model.*] context_window` still wins.
- Do not curate a Custom model list. Do not intersect with xAI/Codex
  catalogs.
- Reasoning / modality: hand-written `reasoning_efforts`,
  `supports_reasoning_effort`, `max_completion_tokens` on the row already
  exist on `ConfigModelOverride`. Wizard does not need to guess them from
  slugs.
- Google AI Studio: if the fourth format remains in the profile, parse
  `models[]` pagination and `inputTokenLimit`; if it is dropped from
  Custom, send users to `provider = "gemini"`.
- Default model: none. Recommended coding model: none.

## 9. Compaction recommendation

- **Local** Grok Build summary compaction only. Same host as other API-key
  providers.
- **Do not** enable OpenAI Responses `context_management` / remote compact
  / Codex Compaction V2 on Custom. That stores conversation state on the
  user host and is a first-party-shaped feature.
- Opaque items: continue to drop Codex raw compact carriers and xAI X Search
  items when the dialect is `OpenAi`. Encrypted reasoning replay is the
  single exception, and it should be **opt-in** (gap #1).
- Cross-provider: plaintext fallback only. Custom already denies xAI
  services; keep the monotonic export boundary.
- Auxiliary summarizer: route with the Custom row's own base URL and key, or
  an explicitly selected auxiliary model — never silently the xAI session.

## 10. Non-goals / do-not-copy

- Infer `api_backend` or `auth_scheme` from hostname, TLD, path, or model
  slug (`gpt-*`, `claude-*`, `gemini-*`, `localhost`, `openai.com`).
- Follow discovery or inference redirects.
- Send xAI session / `XAI_API_KEY` / Codex OAuth / any `auth.json` scope to
  a Custom base URL.
- Send `x-grok-*`, Codex `session-id` / `thread-id` / `x-client-request-id`
  / `x-codex-turn-state` / `x-openai-internal-codex-responses-lite`.
- Enable Code Mode `exec`/`wait` because the host "looks like" OpenAI
  Responses.
- Enable hosted `web_search`, Anthropic server tools, Gemini Google Search
  retrieval, or Perplexity fallback on Custom.
- Copy Fireworks schema normalization, OpenRouter nested `reasoning`, Z AI
  `thinking` object, Gemini effort remaps, or DeepSeek/Meta hosted-search
  dialects onto Custom.
- Treat `[model_providers.<id>]` shared blocks as a new `ModelProvider`.
  They remain hand-written config inheritance, still requiring
  `provider = "custom"` on each row that should use this profile.
- Teach Custom new tricks that belong in a compile-time first-party
  registration (`docs/provider-architecture.md`: "add a profile and adapter
  rather than teaching `custom` new tricks").
