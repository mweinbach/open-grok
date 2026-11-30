# OpenAI Codex — provider parity gap analysis

Research slice `slice-02-codex`. Date: 2026-11-30. No Rust edits.

Open Grok's Codex route is **not** the public `api.openai.com/v1` Responses
product. It is the ChatGPT Codex backend used by openai/codex
(`https://chatgpt.com/backend-api/codex`), authenticated with isolated ChatGPT
OAuth. Public Responses docs are cited as the vendor's 2026 contract; ChatGPT
plan / Sign-in-with-ChatGPT pages are cited as the closest published
restriction set. Do not copy public-API hosted tools onto this OAuth path.

## 1. Scope

| Axis | Value |
| --- | --- |
| Display | OpenAI Codex |
| Wire id | `codex` |
| `ModelProvider` | `ModelProvider::Codex` |
| Adapter | `CodexProvider` |
| Profile | `ProviderProfile::CODEX` |
| Backends | Responses only (`chat_completions: false`, `messages: false`) |
| Responses dialect | `ResponsesDialect::Codex` |
| Hosted tools | `HostedToolDialect::OpenAi` |
| Native web search | yes (`web_search`, never `x_search`) |
| Code Mode | `CodeModeTransport::NativeCustomGrammar` |
| Request metadata | `RequestMetadataPolicy::StandardHeadersOnly` (strip `x-grok-*`) |
| Session auth | `BuiltInSessionAuthKind::CodexOAuth` |
| xAI services | `XaiServicePolicy::Denied` (monotonic `ever_used_codex`) |
| Auth store | `$OPENGROK_HOME/codex-auth.json` (never `auth.json`, never `~/.grok`) |
| Catalog cache | `$OPENGROK_HOME/codex_models_cache.json` (never xAI `models_cache.json`) |
| Inference base | `https://chatgpt.com/backend-api/codex` |
| Models catalog | `GET {base}/models?client_version=<major.minor.patch>` |
| Trust override | `GROK_CODEX_INFERENCE_BASE_URL` (process-level; required for proxies) |
| Auth override | `GROK_CODEX_AUTH_BASE_URL`, `GROK_CODEX_BACKEND_BASE_URL` |
| Client version | pinned `0.167.0-alpha.3` (`OPENGROK_CODEX_CLIENT_VERSION`) |
| Originator | `codex_cli_rs` header |
| HTTP auth | Bearer + optional `ChatGPT-Account-ID` + `X-OpenAI-Fedramp` |

Identity comes from **model metadata** (`provider = "codex"`,
`api_backend = "responses"`). A `gpt-*` slug, a Responses URL, or
`use_responses_lite` on another profile must not select this dialect.

An explicit `[model.<key>].api_key` wins over Codex OAuth. Live catalog
entries force `supported_in_api = false`, so the picker is OAuth-session
gated; BYOK is an operator override, not a live-catalog entitlement.

## 2. Code map

### Identity and types

- `crates/codegen/xai-grok-sampling-types/src/types.rs` — `ProviderProfile::CODEX`, `CodeModeTransport::NativeCustomGrammar`, `HostedToolDialect::OpenAi`, `service_tier_to_responses_api`, `supports_stream_tool_calls_request` (xAI-only flag).
- `crates/codegen/xai-grok-sampling-types/src/codex_model.rs` — `CodexModelMetadata` (raw/effective context, `compact_limit`, `ultra_effort()`, verbosity, modalities, Guardian/confirmation policies). `persistent_mode` is runtime-only (`#[serde(skip)]`).
- `crates/codegen/xai-grok-sampling-types/src/conversation.rs` — `ConversationRequest` (`prompt_cache_key`, `service_tier`, `hosted_tools`), `HostedTool::{WebSearch,XSearch,ClientCustom}`, `hosted_tools_for_provider`, `prepare_images_for_codex`, `codex_cross_provider_fallback`, `codex_compact_output_to_conversation_items`, Code Mode projection.

### Adapter (credential-free)

- `crates/codegen/xai-grok-sampler/src/provider.rs`
  - `CodexProvider` implements `apply_session_affinity_headers` (`session-id`, `thread-id`, `x-client-request-id`).
  - Trait defaults: `patch_responses_request` → `patch_codex_responses_request`; `prompt_cache_key` = session/affinity id; `supports_turn_state`; `apply_turn_state_header` / `capture_turn_state` (`x-codex-turn-state`); `absorb_response_metadata`; `ignores_unknown_response_event` (unknown top-level `response.*` only).
  - `patch_codex_responses_request`: agent-message id repair (`amsg_<UUID>`), instruction roles, permissions developer message, Responses Lite, `web_search.external_web_access: true`, reasoning summary, Max/Ultra effort, verbosity, multi-agent mode tags, persistent mode (`reasoning.effort = "disabled"`).
  - `patch_codex_responses_lite`: tools → leading `additional_tools`; instructions → developer message; `parallel_tool_calls: false`; `functions` namespace; strip `input_image.detail`.
- `crates/codegen/xai-grok-sampler/src/client.rs` — `apply_response_defaults` (`store: false`, `include: reasoning.encrypted_content`, Codex `prompt_cache_key`); `compact_codex_conversation` (`POST responses/compact`); `compact_codex_conversation_v2` (`x-codex-beta-features: remote_compaction_v2` + trailing `{"type":"compaction_trigger"}`); `apply_codex_turn_metadata_header`.
- `crates/codegen/xai-grok-sampler/src/stream/responses.rs` — durable `response.output_item.done`; reasoning-summary deltas; incomplete salvage; web_search action sentinels.

### Auth, catalog, session

- `crates/codegen/xai-grok-shell/src/codex_auth.rs` — PKCE + device-code OAuth, owner-only `codex-auth.json`, `BearerResolver` with atomic bearer/account/FedRAMP snapshot, one 401 forced refresh, permanent-refresh cache keyed by refresh-token digest, `/wham/usage`, `CODEX_CLIENT_ID = app_EMoamEEZ73f0CkXaXp7hrann`, issuer `https://auth.openai.com`.
- `crates/codegen/xai-grok-shell/src/codex_models.rs` — live catalog, 5-minute ETag cache, 5s refresh budget, merge vs embedded fallback, Fast-tier withdrawal, Lite / experimental tools / freeform patch / v2 multi-agent from **catalog fields**.
- `crates/codegen/xai-grok-shell/src/session/compaction.rs` — Remote Compaction V2 default; unary compact when `[features] remote_compaction_v2 = false`; 3 attempts + one Codex auth refresh; `comp_hash` compatibility compact.
- `crates/codegen/xai-grok-shell/src/session/code_mode.rs` — persistent V8; native custom `exec`; transport hidden from TUI.
- `crates/codegen/xai-grok-shell/src/session/tool_surface.rs` — hosted `web_search` vs standalone `web__run`; native custom `exec` / freeform `apply_patch`.
- `crates/codegen/xai-grok-shell/src/agent/config.rs` — `effective_auth_scheme` forces `AuthScheme::Bearer` for Codex; `trusted_built_in_session_endpoint` uses `is_trusted_inference_base_url`.
- `crates/codegen/xai-grok-models/default_models.json` — offline Codex fallback (GPT-6.1 Sol/Terra, GPT-6 Astra/Sol/Luna, GPT-5.6 Sol/Terra/Luna).
- `crates/codegen/xai-grok-agent/src/compaction.rs` — `CompactionPolicy.remote_compaction_v2` default `true`.

### Tests (focused)

- `cargo test --locked -p xai-grok-sampler --test test_actor -- codex`
- `cargo test --locked -p xai-grok-sampler -- prompt_cache`
- `cargo test --locked -p xai-grok-sampling-types -- codex`
- `cargo test --locked -p xai-grok-shell --test codex_auth_contract`
- `cargo test --locked -p xai-grok-shell --test codex_oauth_retry_e2e`
- `cargo test --locked -p xai-grok-shell -- embedded_codex_fallback`
- `cargo test --locked -p xai-grok-shell --test auxiliary_provider_routing`
- `cargo test --locked -p xai-grok-code-mode`
- Pager: `codex_login_keeps_xai_session_active`, `codex_logout_*`

## 3. Public contract (2026)

Fetched 2026-11-30 via Exa. Canonical docs now live under
`https://developers.openai.com/…` (platform.openai.com redirects).
`https://developers.openai.com/codex` resolved to a ChatGPT Learn UI, **not**
an API reference — Codex CLI/app docs are fragmented across SIWC, code-generation,
and the openai/codex pin in `docs/codex-provider-port.md`.

### Responses API

- Create: <https://developers.openai.com/api/reference/resources/responses/methods/create>
  — `POST /responses`; `tools` include `web_search`, `file_search`, `computer` /
  `computer_use_preview`, `tool_search`, `programmatic_tool_calling`, namespaces,
  `defer_loading`; `context_management[{type:compaction, compact_threshold}]`;
  `prompt_cache_key`; `service_tier`; `reasoning.effort` / `summary`;
  `conversation`; `previous_response_id`.
- Compact: <https://developers.openai.com/api/reference/resources/responses/methods/compact>
  — `POST /responses/compact`; output includes opaque `{type:"compaction", encrypted_content}`.
- Compaction guide: <https://developers.openai.com/api/docs/guides/compaction>
  — server-side `context_management`; explicit `{"type":"compaction_trigger"}`;
  standalone `/responses/compact`; opaque compaction items; `additional_tools`
  survive automatic compaction; explicit trigger does **not** carry earlier
  `additional_tools`.
- Keep prefix unchanged: <https://developers.openai.com/api/docs/guides/keep-prefix-unchanged>
  — append-only; `configuration_update` for effort/schema; `additional_tools` /
  `allowed_tools` instead of rewriting `tools`; GPT-6.2 appends top-level
  `instructions` **after** `input` (uncached).

### Prompt caching

- <https://developers.openai.com/api/docs/guides/prompt-caching>
  - Automatic/implicit for supported models.
  - GPT-5.6+: `prompt_cache_options.mode` `implicit` | `explicit`;
    `prompt_cache_breakpoint` on content blocks; `ttl` `"30m"` (default, 1.25× write)
    or `"12h"` (2.5× write); min cacheable length 1,024 tokens; up to four writes.
  - `prompt_cache_key`: routing aid on **pre-GPT-5.6**; on GPT-5.6+ used for
    **separate cache accounting**, not required for routing.
  - Compaction changes the prefix; OpenAI compaction retains later reasoning items.
  - Tool search with `defer_loading: true` appends loaded tools at the **end**
    to preserve prefix.
  - `additional_tools` cannot currently carry `prompt_cache_breakpoint`.
  - Diagnostics: `prompt_cache_options.comparison_response_id`.
- Older `prompt_cache_retention` is distinct from `prompt_cache_options.ttl`.
  ChatGPT-plan SIWC lists `prompt_cache_retention` as **unsupported**.

### Tools

- Overview: <https://developers.openai.com/api/docs/guides/tools>
  — function calling, web search, file search, computer use, code interpreter,
  shell, image generation, MCP, skills, apply patch, tool search, programmatic
  tool calling. `tool_search` requires `gpt-5.4`+.
- Web search: <https://developers.openai.com/api/docs/guides/tools-web-search>
  — `{type:"web_search"}`; `external_web_access` default **true**;
  `filters.allowed_domains`; `search_context_size`; `user_location`.
- Tool search: <https://developers.openai.com/api/docs/guides/tools-tool-search>
  — hosted (`execution: server`) or client (`tool_search_call` /
  `tool_search_output`); namespaces; `defer_loading`.
- Programmatic tool calling: <https://developers.openai.com/api/docs/guides/tools-programmatic-tool-calling>
  — hosted `{type:"programmatic_tool_calling"}` + `allowed_callers`; **fresh**
  V8 per program (not session-persistent Code Mode).
- Function calling: <https://developers.openai.com/api/docs/guides/function-calling>
  — JSON functions + custom/freeform tools; GPT-6 Astra / GPT-6.1 Sol need
  Responses for tool calling (not Chat Completions).

### Reasoning, models, service tiers

- Reasoning: <https://developers.openai.com/api/docs/guides/reasoning>
  — efforts `none|minimal|low|medium|high|xhigh|max`; `reasoning.mode`
  `standard` | `pro` (GPT-5.6 / GPT-6); summaries `auto|concise|detailed`;
  GPT-6 Astra / GPT-6.2 reject `none`.
- Models: <https://developers.openai.com/api/docs/models>
  — flagship **GPT-6.2 Astra** (1.05M context, 128K max out) and **GPT-6.2 Sol**.
  Astra page: <https://developers.openai.com/api/docs/models/gpt-6.2-astra>
  (text+image in; hosted tools include web_search, file_search, image_generation,
  code_interpreter, hosted_shell, apply_patch, skills, computer_use, mcp,
  tool_search).
- Fast mode: <https://developers.openai.com/api/docs/guides/fast-mode>
  — `service_tier: "fast"` or `"priority"` (renamed 2026-07-30).
- Flex: <https://developers.openai.com/api/docs/guides/flex-processing>
  — `service_tier: "flex"`; **not** on GPT-6.2 Astra/Sol.
- Ultrafast: <https://developers.openai.com/api/docs/guides/ultrafast-mode>
  — `service_tier: "ultrafast"`; GPT-6.2 Astra/Sol, GPT-6 Astra, GPT-6.1 Sol;
  WebSocket recommended.

### ChatGPT plan / Codex client (closest published restriction)

- SIWC preview limitations: <https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations>
  Applies to ChatGPT plan usage on **`https://api.openai.com/v1`** (not
  necessarily identical to `chatgpt.com/backend-api/codex`):
  - HTTP: `store: false`, `stream: true`, full `input` array; omit
    `previous_response_id` over HTTP.
  - Omit: `background`, `conversation`, `max_output_tokens`, `max_tool_calls`,
    `metadata`, `moderation`, `multi_agent`, `prompt`, `prompt_cache_retention`,
    `safety_identifier`, `temperature`, `top_p`, `truncation`, `user`.
  - Supported tools: function/custom in namespaces or `additional_tools`;
    web search subject to policy.
  - **Unsupported tools:** image generation, file search, Code Interpreter,
    native computer use, hosted MCP/connectors, Responses `tool_search`
    (client execution does not make it legal), top-level
    `programmatic_tool_calling`.
- Codex app-server SIWC: <https://developers.openai.com/siwc/token-sharing-open-source/codex-app-server>
  — example posts ChatGPT OAuth to `api.openai.com/v1` Responses, not the
  chatgpt.com Codex path Open Grok uses.
- Code generation: <https://developers.openai.com/api/docs/guides/code-generation>
  — Codex product vs Responses coding models; recommends `gpt-6.1-sol` in Codex.

### Open Grok's actual backend (codex-rs pin)

Compatibility target: openai/codex, documented in
[`docs/codex-provider-port.md`](../../../codex-provider-port.md) and
[`docs/code-mode-port.md`](../../../code-mode-port.md). HTTP contract:
full input every turn, no `previous_response_id`, session/thread headers +
`prompt_cache_key`, sticky `x-codex-turn-state`, Remote Compaction V2
(`compaction_trigger` + encrypted compaction item), native custom `exec`.

## 4. Capability matrix

Legend: **Supported** / **Partial** / **Missing** / **N/A**.
"Code" is Open Grok. "Docs" is the 2026 vendor page that applies to **this**
route when the ChatGPT Codex backend and public Responses disagree.

### A. Prompt caching

| Axis | Score | Code evidence | Doc evidence |
| --- | --- | --- | --- |
| Implicit prefix caching | **Supported** | Stable tools/history; Lite `additional_tools` prefix; `store: false` + full input | Prompt caching implicit mode; SIWC full-input HTTP |
| Explicit `cache_control` / breakpoints | **Missing** | No `prompt_cache_options` / `prompt_cache_breakpoint` symbols | GPT-5.6+ explicit mode |
| Automatic provider-side caching | **Supported** | Session headers required for per-conversation hits (`CodexProvider::apply_session_affinity_headers` comment: body key alone → `cached_tokens: 0`) | Automatic caching; pre-5.6 routing via `prompt_cache_key` |
| Session affinity / `prompt_cache_key` / session-id / thread-id | **Supported** | Body `prompt_cache_key`; headers `session-id`, `thread-id`, `x-client-request-id`; fork inherits `x_grok_cache_affinity_id` | `prompt_cache_key`; Codex session headers (codex-rs, not public Responses) |
| Sticky routing | **Supported** | `x-codex-turn-state` first-wins per prompt; compaction has private value | Codex-backend; not a public Responses field |
| Cache TTL / retention | **Missing** | `prompt_cache_retention` always `None`; never `prompt_cache_options.ttl` | `"30m"` / `"12h"` TTL on GPT-5.6+; SIWC forbids old `prompt_cache_retention` |
| Reporting `cached_tokens` | **Partial** | `TokenUsage.cached_prompt_tokens` from `input_tokens_details.cached_tokens`; `/cache` UI; `cache_creation_prompt_tokens` always 0 on Responses | `cached_tokens`; GPT-5.6+ cache-write rate 1.25×/2.5× |
| Compaction vs warm prefix | **Partial** | V2 keeps newest user text + opaque carrier; plaintext fallback on provider switch | Compaction resets prefix; OpenAI compaction retains later reasoning |

### B. Tools

| Axis | Score | Code evidence | Doc evidence |
| --- | --- | --- | --- |
| Client function tools, parallel, `tool_choice` | **Supported** | `ConversationRequest.tools` + `tool_choice`; Lite sets `parallel_tool_calls: false`; compact V2 retains `tool_choice` | Function calling; Lite/parallel documented by OpenAI |
| Hosted web search | **Supported** | `HostedTool::WebSearch`; dialect drops `x_search`; patch sets `external_web_access: true`; `include: web_search_call.action.sources` | `web_search` + `external_web_access` default true |
| Hosted file_search / computer / code interpreter / image_generation / MCP | **N/A** (this auth path) | `HostedTool` has only WebSearch, XSearch, ClientCustom | Public Responses supports them; **SIWC ChatGPT plan rejects them**. Do not add on OAuth Codex. |
| Native tool search / deferred tools | **N/A** (this auth path) | No `tool_search` / `defer_loading` request types. Lite uses `additional_tools` (different contract). | Public `tool_search` on gpt-5.4+; SIWC: Responses `tool_search` **fails** on ChatGPT plan |
| Programmatic tool calling (hosted) | **N/A** | Open Grok Code Mode is **client** persistent V8 (`NativeCustomGrammar`), not `{type:programmatic_tool_calling}` | Public PTC is a fresh hosted V8; SIWC rejects top-level PTC |
| Strict schemas / additionalProperties / name length | **Partial** | JSON function schemas pass through; no Codex-specific strict/name sanitizer (Fireworks has one) | Function-calling schema rules |
| Streaming tool-call deltas | **Supported** | Codex streams `function_call_arguments.delta` without xAI `stream_tool_calls` flag | Responses streaming |
| Tool result caps vs cache prefix | **Partial** | Per-tool output caps (bash/grep); Codex image placeholders; OpenAI docs say **do not rewrite past tool results** | Keep-prefix: shorten **before first send**, not later |

### C. Models and capabilities

| Axis | Score | Code evidence | Doc evidence |
| --- | --- | --- | --- |
| Live `/models` vs curated | **Supported** | Live ChatGPT catalog authoritative when list-visible; else merge embedded fallback; user `[model.*]` last | Codex `GET …/models?client_version=`; public `/models` is a different catalog |
| Context / max output / request bytes | **Partial** | Catalog raw/effective windows; 90% compact cap; Responses default 50 MiB body; no per-model max-output from GPT-6.2's 128K | GPT-6.2 Astra: 1.05M context, 922K max in, 128K max out |
| Multimodality | **Partial** | Catalog `input_modalities` text+image; `prepare_images_for_codex`; no audio/video; PDFs as files not first-class | Astra: text+image in, text out; audio/video unsupported |
| Reasoning efforts / summaries | **Partial** | Catalog menu incl. Max/Ultra (Ultra → advertised multi-agent effort); summary `none`→`auto`; no `reasoning.mode=pro` | Efforts + `reasoning.mode` pro; GPT-6.2 rejects `none` |
| Structured output | **Supported** | `json_schema` → Responses `text.format` json_schema strict | Structured outputs |
| Streaming incl. reasoning deltas | **Supported** | Summary deltas by item/index; encrypted reasoning round-trip | Reasoning summaries |
| Service tiers / `/fast` | **Partial** | Catalog Fast → wire `priority`; `fast`/`priority` mapped; **`ultrafast` unmapped** (`service_tier_to_responses_api` → `None`) | Fast/priority, flex (not GPT-6.2), ultrafast |
| Default + coding model | **Partial** | Offline default coding: GPT-6.1 Sol (`code_mode_only`); public flagship is GPT-6.2 Astra/Sol | Models page 2026-11 |

### D. Compaction and history

| Axis | Score | Code evidence | Doc evidence |
| --- | --- | --- | --- |
| Local summary vs remote compact | **Supported** | Default Remote Compaction V2; flag off → unary `/responses/compact`; no silent V2→unary fallback | `compaction_trigger` and `/responses/compact` both documented |
| Server-side `context_management.compact_threshold` | **Missing** | Not sent. Opt-in `[features.context_management].experimental_mode` is **local** window tools, not OpenAI `context_management` | Server-side compaction in create request |
| Opaque history | **Supported** | Encrypted reasoning + compaction carriers as typed backend items; Lite/v2 collaboration encrypted args | Opaque compaction item |
| Cross-provider switch | **Supported** | `codex_cross_provider_fallback`; never replay Codex raw items to xAI; `ever_used_codex` monotonic | Keep-prefix / dialect isolation (fork invariant) |
| Auxiliary summarizer routing | **Supported** (port contract) | Implicit auxiliaries stay on active Codex model; user-configured auxiliary is explicit opt-in | Must not inherit xAI credentials |

### E. Auth, isolation, live switch

| Axis | Score | Code evidence | Doc evidence |
| --- | --- | --- | --- |
| Credential store / env / trusted hosts | **Supported** | Isolated `codex-auth.json`; trusted Codex inference URL only; `GROK_CODEX_INFERENCE_BASE_URL` override | ChatGPT OAuth / SIWC token sharing |
| 401 refresh / logout | **Supported** | One forced Codex refresh; BYOK 401 never OAuth-refreshes; `logout --codex` / `--all`; xAI AuthManager unused | Token renewal is app-owned (SIWC) |
| FIFO live mutation / fail-closed | **Supported** (port + e2e) | Mid-session account change fail-closed; subagent inherits PermissionHandle, fresh plan tracker | Isolation invariant |
| Export boundary / hosted search / image-video | **Supported** | `ever_used_codex`; hosted search provider-aware; OpenAI Images is OAuth-only client extension (`gpt-image-2`), not hosted `image_generation`; Grok Imagine/video stay xAI-only | SIWC rejects hosted image_generation |

### F. Wire protocol

| Axis | Score | Code evidence | Doc evidence |
| --- | --- | --- | --- |
| Chat vs Responses vs Messages | **Supported** | Responses only; `validate_backend` rejects others | Codex/GPT-6 tool calling is Responses |
| SSE unknown-event policy | **Supported** | Ignore unknown **top-level** `response.*`; malformed known/nested fail | Forward-compatible side channels |
| Request sanitization | **Partial** | Strips `x-grok-*`; does **not** strip SIWC-forbidden `temperature`/`top_p`/`max_output_tokens` if sampler defaults fill them (`apply_response_defaults`) | SIWC omit list (api.openai.com ChatGPT plan) |
| Code Mode transport | **Supported** | Native custom/freeform `exec`; `wait` JSON function; Code Mode Only nests tools; UI hides transport | Codex Code Mode (codex-rs); **not** public PTC |

## 5. Gaps and issues

No **P0 runtime break** was found in the current isolation/auth/opaque-history
path. P0 items below are **fail-closed contracts** for the next wave — shipping
them as "features" would break ChatGPT Codex sessions.

### P0 — do not ship (would break this provider)

1. **Do not emit public Responses `tool_search` / `defer_loading` on ChatGPT Codex OAuth.**
   - Current: client functions + hosted `web_search` + Lite `additional_tools`.
   - Documented: SIWC ChatGPT plan rejects Responses `tool_search`; client execution does not make it legal.
   - Direction: keep N/A on this profile. If a future public-API OpenAI profile needs tool search, that is a **new** profile/dialect, not `CODEX`.
   - Files: do not add to `patch_codex_responses_request` / `HostedTool`.

2. **Do not advertise hosted `file_search`, `code_interpreter`, `computer`, `image_generation`, or `programmatic_tool_calling` on this OAuth path.**
   - Current: `HostedTool` cannot even represent them; image gen is a **client** `/images/*` extension with Codex originator + `x-codex-image-turn-id`.
   - Documented: SIWC unsupported-tools list; public Astra page lists them for platform API keys.
   - Direction: leave N/A. Computer-use confirmation policies in catalog metadata are for MCP `cua_repl`, not Responses `computer`.

3. **Do not replay Codex opaque items (encrypted reasoning, compaction carriers, encrypted `agent_message`) to xAI or any non-Codex dialect.**
   - Current: `codex_cross_provider_fallback` + dialect-scoped raw replacements.
   - Direction: keep. Any shared compaction helper must call this fallback.

4. **Do not route Codex through xAI `AuthManager` or `auth.json`.**
   - Current: isolated store + BearerResolver.
   - Direction: keep. Shared "session login" UI must keep `--codex` as a separate effect.

### P1 — missing capability (implement only after catalog/backend confirms)

5. **Offline catalog lags public GPT-6.2 flagship.**
   - Current: embedded fallback is GPT-6.1 Sol/Terra, GPT-6 Astra/Sol/Luna, GPT-5.6 Sol/Terra/Luna (`default_models.json`, `embedded_codex_fallback_uses_codex_transport_and_harness`). No `gpt-6.2-*`.
   - Documented: GPT-6.2 Astra/Sol are the 2026 flagship (1.05M context).
   - Direction: **do not invent slugs**. If live `GET …/codex/models` lists GPT-6.2, projection already works. Refresh the **embedded** fallback from the pinned Codex `models.json` / live payload so offline OAuth still shows current models. Context windows and Fast/Ultrafast must come from that payload, not from the public Astra page (ChatGPT windows may differ).
   - Files: `crates/codegen/xai-grok-models/default_models.json`, `codex_models.rs` tests, `docs/codex-provider-port.md` (lead-owned port doc — glue).

6. **`service_tier: ultrafast` is dropped.**
   - Current: `service_tier_to_responses_api` maps `auto|default|flex|scale|priority|fast`. Unknown ids (including `ultrafast`) become `None` and are omitted.
   - Documented: Ultrafast is a first-class 2026 tier for GPT-6.2 / GPT-6 Astra / GPT-6.1 Sol.
   - Direction: extend the shared mapper with a default no-op for other providers; only emit when the **Codex catalog** advertises the tier. Do not enable Flex on GPT-6.2.
   - Files: `types.rs` `service_tier_to_responses_api`, catalog `service_tiers` tests, pager Fast UI if a third speed appears.

7. **`reasoning.mode` (`standard`/`pro`) is not mapped.**
   - Current: `reasoning.effort` + `reasoning.summary` only.
   - Documented: GPT-5.6 / GPT-6 Responses `reasoning.mode = pro`.
   - Direction: add an optional `ConversationRequest` / catalog field; Codex adapter sets `reasoning.mode` when metadata says so; other adapters no-op.
   - Files: `codex_model.rs`, `patch_codex_responses_request`, `CreateResponse` mapping.

8. **No `configuration_update` when effort/verbosity/schema change.**
   - Current: request-level `reasoning.effort` is rewritten in place (Max/Ultra/persistent `disabled`), which is a prefix change.
   - Documented: append `configuration_update` and keep original request-level effort to preserve cache + reasoning.
   - Direction: when the user changes effort mid-session on a GPT-5.6+ Codex model, append a `configuration_update` item instead of mutating the original request-level value. Persistent mode's `disabled` rewrite is Codex-specific and must stay request-local.
   - Files: session sampling rebuild + `patch_codex_responses_request`; tests that the original effort field is stable across a UI change.

### P2 — cache / performance

9. **No `prompt_cache_options` (explicit breakpoints / 12h TTL / diagnostics).**
   - Current: implicit cache + `prompt_cache_key` + session headers.
   - Documented: GPT-5.6+ explicit mode and `ttl`. On GPT-5.6+, `prompt_cache_key` is accounting, not routing.
   - Direction: **probe ChatGPT Codex backend** with a fixture before sending. If 400, keep implicit-only. If accepted, add profile flags `supports_prompt_cache_options` default false except Codex (and later public OpenAI). Prefer implicit mode + stable prefix first; use 12h TTL only for stable developer instructions. Do not put breakpoints on `additional_tools` (vendor: unsupported).
   - Files: `ConversationRequest`, Codex adapter, `/cache` diagnostics if `comparison_response_id` works.

10. **Responses cache-write tokens always report 0.**
    - Current: `cache_creation_prompt_tokens: 0` with comment "Responses API has no cache-write signal."
    - Documented: GPT-5.6+ bills cache writes at 1.25×/2.5×; usage may expose write counts separately from `cached_tokens`.
    - Direction: map any new usage fields into `TokenUsage` when the wire includes them; keep 0 as default for other providers.

11. **Changing tools/instructions still rewrites the prefix.**
    - Current: full tool list every turn; system → `instructions` / developer projection; Lite already uses `additional_tools` for the whole toolset.
    - Documented: keep `tools` stable; add via `additional_tools`; GPT-6.2 turn-scoped `instructions` are uncached.
    - Direction: for GPT-6.2+ Codex models, put reusable instructions in the first developer `input` message (Lite already does this) and keep top-level `instructions` turn-scoped. Avoid reshuffling tool order. Do not truncate old tool results to save tokens (prefix change).

12. **Image pipeline is checks-only.**
    - Current: replace unsendable URLs; no full re-encode/resize (`docs/codex-provider-port.md`).
    - Direction: optional later port of codex-utils-image; not required for cache correctness.

### P3 — polish

13. **`https://developers.openai.com/codex` is not an API contract page** (fetched as ChatGPT Learn). Point user-guide and agents docs at SIWC + Responses + `docs/codex-provider-port.md`.

14. **Sampler may still send `temperature` / `top_p` / `max_output_tokens` from defaults.** SIWC forbids them on `api.openai.com` ChatGPT plan. Confirm whether `chatgpt.com/backend-api/codex` 400s; if yes, strip in `patch_codex_responses_request`.

15. **V8 sandbox archives** remain unavailable for Apple Silicon / Windows (`docs/code-mode-port.md`). Hardening gap, not API parity.

16. **WebSocket `previous_response_id` prefix reuse** is intentionally unused (HTTP full-input, matching codex-rs). Do not add unless switching transport.

## 6. Cache strategy recommendation

**Stay on implicit + session affinity for ChatGPT Codex.** Do not copy Anthropic `cache_control` or xAI `x-grok-*`.

Send today (already implemented — preserve):

1. Stable `prompt_cache_key` = session id (fork affinity override when set).
2. Headers `session-id`, `thread-id`, `x-client-request-id` (all the same stable id). Codex backend does **not** hit the per-conversation cache without them.
3. Sticky `x-codex-turn-state` for the prompt (not the next prompt, not xAI).
4. `store: false`, full `input`, `include: ["reasoning.encrypted_content"]`.
5. Hosted `web_search` with `external_web_access: true` unless the user overrode it.
6. After V2 compaction, replay the opaque compaction item in order with the retained recent user turns.

Measure hits:

- Per-turn `usage.input_tokens_details.cached_tokens` already flows to `TokenUsage.cached_prompt_tokens` and the `/cache` status line.
- A/B: identical back-to-back Codex turns **with** vs **without** session headers (existing sampler comment / tests).
- After compaction, expect a dip then a new warm prefix; do not treat that dip as a regression.
- If `prompt_cache_options.comparison_response_id` is accepted, use it to explain misses; otherwise compare request hashes of the serialized prefix (tools + developer messages + history up to last tool group).

Do **not** send `prompt_cache_retention` (SIWC unsupported; superseded by `prompt_cache_options.ttl` on public GPT-5.6+).

Optional later (P2, backend-gated): `prompt_cache_options.mode = "implicit"` plus `ttl: "12h"` only for sessions whose developer/tool prefix is stable for hours (skills + AGENTS.md). Explicit breakpoints only if the backend accepts them on developer `input_text` — never on `additional_tools`.

## 7. Tool strategy recommendation

**Client tools + OpenAI hosted `web_search` + Codex native custom `exec`.** That is the ChatGPT Codex in-distribution set.

| Surface | Recommendation |
| --- | --- |
| JSON function tools | Keep. Preserve order. Do not drop tools to "save tokens"; use `tool_choice` / host filtering. |
| Hosted `web_search` | Keep on Codex Responses. Never emit `x_search`. Code Mode Only: keep hosted search top-level; `web__run` replaces the declaration when the catalog says so. |
| Lite `additional_tools` | Catalog-gated (`use_responses_lite`). Do not set this flag from a slug. |
| Freeform `apply_patch` | Catalog `apply_patch_tool_type = "freeform"` only. |
| Native v2 collaboration tools | Catalog `multi_agent_version = "v2"` only. Encrypted mail stays on Codex Responses destinations. |
| `tool_search` / deferred schemas | **Do not enable** on this provider. |
| Hosted file_search / computer / code interpreter / image_generation / MCP | **Do not enable** on this provider. Local MCP, local computer, and OpenAI Images client extension remain the substitutes. |
| Programmatic tool calling hosted tool | **Do not enable**. Code Mode `exec` is the Codex-native equivalent and is session-persistent; public PTC is a fresh V8. |

Tool-result truncation: cap **new** tool outputs before first send. Never rewrite an already-sent tool result in history (prefix + reasoning drop).

## 8. Catalog / capability recommendation

- Keep **live ChatGPT catalog authoritative** when it has list-visible models; merge hidden-only/empty with embedded fallback; user overrides last.
- Refresh embedded fallback when openai/codex's tagged `models.json` adds GPT-6.2 (or live catalog consistently lists them). Projection already copies context, efforts, summary, search, tool mode, Lite, experimental tools, `comp_hash`, service tiers.
- **Ultrafast**: if the live `service_tiers` array includes it, map the wire value; do not infer from model id.
- **Reasoning:** keep catalog menus; map Ultra locally; omit `reasoning.summary` when unsupported; map catalog `none` default to `auto` for UI summaries.
- **`reasoning.mode=pro`:** only if catalog or a dedicated metadata field advertises it.
- Modalities: honor `input_modalities`; continue image sanitization; do not claim PDF/audio/video.
- Default coding model: today GPT-6.1 Sol `code_mode_only`. If live catalog promotes GPT-6.2 Sol/Astra with `tool_mode`, follow metadata — never switch because the public docs say Astra is flagship.

## 9. Compaction recommendation

- **Keep Remote Compaction V2 as default** for Codex Responses (`compaction_trigger` on `POST /responses` + `x-codex-beta-features: remote_compaction_v2`). This matches both codex-rs and the 2026 explicit-trigger docs.
- Keep unary `/responses/compact` behind the feature flag; never fall back silently.
- Do **not** enable public `context_management.compact_threshold` on this path unless ChatGPT Codex documents it. Open Grok's experimental local context-management tools are a different feature (`alpha/history` was deliberately not ported).
- After V2 success: newest real-user messages (64k approx-token budget) + opaque compaction item. Failed/partial installs nothing.
- Auto-compact threshold: live `auto_compact_token_limit` clamped to 90% of raw window; `comp_hash` change forces compatibility compact.
- Cross-provider: plaintext `codex_cross_provider_fallback` only. Auxiliary compact/title/image-description must use the active Codex route unless the user set an explicit auxiliary model.

## 10. Non-goals / do-not-copy

- xAI `x-grok-*` headers, doom-loop opt-in, `stream_tool_calls` request flag, `x_search`, Grok Imagine, xAI video, xAI `AuthManager`, xAI `auth.json` / `models_cache.json`, xAI memory reindex.
- Inferring Codex from `gpt-*`, `o3`, `codex` in a slug, or from `api_backend = responses`.
- Replaying Codex encrypted reasoning, compaction carriers, or encrypted collaboration payloads to xAI, DeepSeek, Meta, Custom, or Chat Completions.
- Selecting Codex OAuth because the user picked Responses.
- Overriding an explicit model API key with OAuth.
- Public Responses `conversation` / `previous_response_id` HTTP chaining (codex-rs HTTP is full-input; SIWC forbids HTTP `previous_response_id`).
- Hosted `tool_search`, `file_search`, `code_interpreter`, `computer`, `image_generation`, `programmatic_tool_calling` on ChatGPT Codex OAuth.
- Agents API managed Codex harness (`beta.agents`) — different product; Open Grok is the local harness.
- Writing to `~/.grok`.
- Editing root `Cargo.toml`.
- Enabling Code Mode native custom tools on non-Codex dialects.
