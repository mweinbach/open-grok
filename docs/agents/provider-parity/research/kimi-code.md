# Kimi Code — provider parity research

Slice: `slice-04-kimi-code`. Research date: 2026-11-30.
Vendor pages fetched via Exa (`web_search_exa` + `web_fetch_exa`). Do **not**
treat Moonshot / Kimi Platform (`platform.kimi.ai`, `api.moonshot.ai`,
`api.moonshot.cn`) as this service.

## 1. Scope

| Axis | Open Grok today |
| --- | --- |
| Identity | `ModelProvider::Kimi` shared with Kimi Platform. Service partition is `KimiApiEndpoint::Code`. Provider identity still comes from model metadata, never a slug or URL. |
| Profile | `ProviderProfile::KIMI` — Chat Completions only; `hosted_tool_dialect: None`; `native_web_search: false`; `CodeModeTransport::Unsupported`; `RequestMetadataPolicy::StandardHeadersOnly`; `BuiltInSessionAuthKind::ApiKeyOnly`; `XaiServicePolicy::Denied`. |
| Adapter | One credential-free `KimiProvider` for both Kimi services. |
| Backend | `ApiBackend::ChatCompletions` on every embedded and live Code entry. |
| Dialect | None (no Responses / Messages registration). |
| Auth store | `$OPENGROK_HOME/auth.json` scope `kimi_code::api_key`. Env: `KIMI_CODE_API_KEY`. |
| Default base | `https://api.kimi.com/coding/v1` (`KIMI_CODE_API_BASE_URL`). |
| Trusted hosts | `https://api.kimi.com/coding/v1` and `https://api.kimi.ai/coding/v1` (and `/coding/v1/…` paths). `https://api.kimi.com/v1` (no `/coding`) is **not** trusted. |
| Catalog | Embedded four-model partition + optional live `GET {base}/models`. |
| Hosted tools | None declared. |
| Native web search | Profile `false`. Client search is xAI or Perplexity via `[toolset.web_search_source].kimi_code`. |
| Code Mode | Unsupported (Chat Completions cannot host `exec`/`wait`). |
| xAI services | Denied; using Code closes the monotonic export boundary (`ever_used_codex` field name frozen). |

Kimi Platform is a **different product**: pay-as-you-go Moonshot hosts, scope
`kimi::api_key` / `MOONSHOT_API_KEY`, slugs like `kimi-k3`. Keys, catalogs, and
hosts are non-interchangeable. Official Code error docs say mixing them is the
usual 401.

## 2. Code map

### Identity and profile

- `ProviderProfile::KIMI` — `crates/codegen/xai-grok-sampling-types/src/types.rs`
- `ModelProvider::Kimi` / `is_kimi()` — same file
- Registry row `adapter: &KIMI_PROVIDER` — `crates/codegen/xai-grok-sampler/src/provider.rs`

### Adapter (shared with Platform)

`KimiProvider::sanitize_chat_request` clears `temperature`, `top_p`,
`frequency_penalty`, `presence_penalty`, `service_tier`. It does **not**:

- remap `reasoning_effort` to `{low, high, max}`
- drop per-message `model_id`
- drop `search_parameters`
- send `prompt_cache_options` / `thinking`
- attach session-affinity headers or `prompt_cache_key` (`prompt_cache_key()` is `None` for this profile)

Test: `kimi_omits_sampling_parameters_owned_by_the_model`.
Request/stream test: `kimi_chat_request_uses_provider_key_and_standard_function_tools`
(Bearer, no `x-grok-*`, client `tools[].type=function`, `reasoning_effort` forwarded as `"max"`).

### Catalog / discovery

`crates/codegen/xai-grok-shell/src/kimi_models.rs`

| Symbol | Role |
| --- | --- |
| `KimiApiEndpoint::{Platform, Code}` | Canonical `"platform"` / `"code"` |
| `KIMI_CODE_API_BASE_URL` | `https://api.kimi.com/coding/v1` |
| `KIMI_CODE_API_KEY_ENV` | `KIMI_CODE_API_KEY` |
| `KIMI_API_BASE_URL_ENV` | `OPENGROK_KIMI_API_BASE_URL` — **shared** with Platform |
| `endpoint_for_base_url` | Host+path trust: Code only on `api.kimi.com` / `api.kimi.ai` with path `/coding/v1` |
| `is_code_model_slug` | `"k3"`, `"k3-256k"`, or `kimi-for-coding*` — **does not** match `k3.1-pro` |
| `KimiModelsClient::query` | `GET {base}/models` Bearer; skip network if no usable Code key |
| `convert_model` | Always Chat Completions, `ToolMode::Direct`, `supports_reasoning_effort = false`, fallback window `256_000` |
| `select_api_key` | Env key may follow process override; stored UI key only on matching trusted host |

Embedded donors: `crates/codegen/xai-grok-models/default_models.json` (Code rows
`k3`, `k3-256k`, `kimi-for-coding`, `kimi-for-coding-highspeed`). Partition
filter: `default_models()` in `agent/config.rs` keeps a Kimi row only when
`endpoint_for_base_url(base_url) == effective_endpoint`. Live merge:
`merge_remote_provider_partition(..., ModelProvider::Kimi, authoritative)` —
authoritative non-empty `/models` **replaces the whole Kimi partition** (the
selected service only, because the other service’s embedded rows were already
filtered out). Donor `reasoning_efforts` copy only when the live key matches an
embedded key.

Tests: `kimi_models.rs` (`trusted_hosts_are_provider_scoped`,
`stored_keys_are_isolated_by_service_and_never_leave_owned_hosts`,
`code_model_slug_classifier_covers_k3_and_k2_7_coding_family`,
`code_catalog_query_skips_without_usable_key`);
`agent/config.rs` (`embedded_kimi_code_catalog_is_selected_as_one_isolated_partition`);
`agent/models/tests.rs` (`kimi_endpoint_switch_rebuilds_only_the_selected_partition`).

### Auth / live switch

- `kimi_api_key_scope(Code) -> "kimi_code::api_key"` — `shell/src/auth/storage.rs`
- `read_kimi_api_key` / `store_kimi_api_key` / `clear_kimi_api_key`
- 401: `sampler_turn.rs` Kimi arm — API-key auth is not refreshable
- Settings: pager `kimi_api_endpoint`, `kimi_code_api_key` (`settings/defs.rs`)
- Login: `/login kimi` → `Action::OpenKimiApiKeyEditor`; picker then
  `SetKimiApiEndpoint("code")` then secure save (`dispatch/tests/auth.rs`
  `login_picker_kimi_code_selection_routes_through_matching_secure_save_flow`)
- ACP: `kimi_endpoint_apply_payload` / `apply_kimi_endpoint`
- FIFO key apply: pager `LATEST_KIMI_CODE_KEY` vs `LATEST_KIMI_PLATFORM_KEY`
- Rebind slugs: pager `pending_kimi_model` preferred Code list is
  `k3`, `k3-256k`, `kimi-for-coding`, `kimi-for-coding-highspeed`

### Tools / search / Code Mode

- Client function tools over Chat Completions (`ToolMode::Direct`)
- `WebSearchSourceTarget::KimiCode` independent of Platform
  (`tools/config.rs`). Default source `Xai`; legacy Perplexity toggle still
  aliases onto both Kimi targets
- Setting `toolset.web_search_source.kimi_code`
- `EffectiveToolSurface`: Code Mode on Kimi Chat Completions fails closed
  (`code_mode_fails_closed_without_responses_transport`)
- Image input: `model_image_input::model_accepts_images` defaults **true**
  except curated GLM-5 text-only ids — Code models therefore accept images
- Video: no `video_url` content part in `sampling-types`
- Compaction: local/summary only. Codex remote compact is Codex-only

### Telemetry

`Usage.prompt_tokens_details.cached_tokens` maps into
`TokenUsage.cached_prompt_tokens`. `cache_creation_prompt_tokens` stays `0`
on Chat Completions (`From<Usage> for TokenUsage`). No
`cache_write_tokens` field exists.

## 3. Public contract (2026)

Canonical site: [Kimi Code Docs](https://www.kimi.com/code/docs/en/).
Fetched 2026-11-30. Platform docs at `platform.kimi.ai` are **out of scope**
except as a negative example (different hosts, billing, slugs).

### Service and auth

- Overview: https://www.kimi.com/code/docs/en/
  - Membership programming API, not pay-as-you-go Platform
  - OpenAI Chat Completions **and** Responses: China
    `https://api.kimi.com/coding/v1`, overseas `https://api.kimi.ai/coding/v1`
    (`/chat/completions`, `/responses`)
  - Anthropic Messages: China `https://api.kimi.com/coding/`, overseas
    `https://api.kimi.ai/coding/` (`/v1/messages`)
  - Keys from Kimi Code Console (max 5; shown once)
  - “Maintain the tool's real identity identifier. Tampering with the client
    identifier (User-Agent) is considered a violation”
  - Code vs Platform table: Code = membership + `/coding/v1`; Platform =
    `api.moonshot.cn` / `api.moonshot.ai` pay-as-you-go
- Error reference: https://www.kimi.com/code/docs/en/kimi-code/error-reference.html
  - 401 mixing Platform key/URL with Code (and the reverse)
  - Code OpenAI base (overseas copy): `https://api.kimi.ai/coding/v1`
  - Official env name in several errors: `KIMI_API_KEY` (not `KIMI_CODE_API_KEY`)

### Models

- Model configuration: https://www.kimi.com/code/docs/en/kimi-code/models
- Overview model table (same six ids): https://www.kimi.com/code/docs/en/

| Model ID | Vendor version | Context | Reasoning | Vision | Notes |
| --- | --- | --- | --- | --- | --- |
| `k3.1-pro` | K3.1 Pro | up to 1_048_576 (plan-gated; Plus/Moderato often 262_144) | `low`/`high`/`max`, default **high**; thinking **cannot** be disabled (400) | image + video | Flagship; native Responses/Chat/Messages recommended |
| `k3.1-pro-highspeed` | K3.1 Pro Highspeed | same as `k3.1-pro` | same; thinking required | image + video | ~2–3× speed, ~2× quota; Pro+ |
| `k3` | K3 | up to 1_048_576 (plan-gated) | `low`/`high`/`max`, default **high** | image + video | Previous flagship |
| `k3-256k` | K3 256K | 262_144 | `low`/`high`/`max`, default **high** | **image only** (no video) | Same quality as `k3` inside 256k |
| `kimi-for-coding` | K2.8 Preview | **1_048_576** | `low`/`high`/`max`, default **max** | image + video | Andante+ / Plus+ |
| `kimi-for-coding-highspeed` | K2.7 Code Highspeed | 262_144 | thinking on; **no adjustable effort** | image + video | ~5–6× speed; Pro+ |

Vendor rules (same model page):

- Mistyped model id **silently falls back to K2.8 Preview without thinking**
- Switching model or thinking effort **invalidates the context cache**
- Start a new session when moving to K3.1 Pro from K3 / K2.8 / K2.7 Highspeed
- `k3` 1M → `k3-256k`: compact first if history > 256k; video in history fails
- `k3-256k` → `k3` 1M: cache preserved in the current vendor version
- Effort mapping for third-party tools:

  | Tool input | Result |
  | --- | --- |
  | omitted | model default (`high` for K3.1/K3, `max` for K2.8) |
  | `ultra` / `max` / `xhigh` | `max` |
  | `high` / `medium` | `high` |
  | `low` / `minimum` / `light` | `low` |
  | `off` / `none` / `disabled` | K3.1 Pro: HTTP 400; K3 / K2.8 / K2.7 Highspeed: served by K2.8 Preview **without thinking** |
  | any other value (docs do not list `minimal`) | HTTP 400 |

Plan gates (Codex / Claude Code pages, same numbers):
https://www.kimi.com/code/docs/en/third-party-tools/codex
https://www.kimi.com/code/docs/en/third-party-tools/claude-code

- Go: no coding quota
- Andante (legacy): `kimi-for-coding` @ 1_048_576
- Plus / Moderato: `k3.1-pro`, `k3`, `k3-256k`, `kimi-for-coding` — 256k on K3.1/K3, 1M on `kimi-for-coding`
- Pro / Allegretto+: all six; 1M on K3.1 Pro, K3, `kimi-for-coding`

### Wire, tools, search, cache

- Codex third-party (Responses): https://www.kimi.com/code/docs/en/third-party-tools/codex
  - “Kimi Code server natively supports the OpenAI Responses API (streaming
    and non-streaming, reasoning, and function calling all work)”
  - `wire_api = "responses"`, `web_search = "live"` — “The Kimi Code endpoint
    supports web search”
  - Responses accepts text + image, **not video** (extract frames first)
  - Example catalog: `supported_reasoning_levels` low/high/max, default high;
    `supports_parallel_tool_calls: true`; `input_modalities: ["text","image"]`
- OpenCode: https://www.kimi.com/code/docs/en/third-party-tools/opencode
  - Provider name “Kimi For Coding”; `/variants` maps Default/low/high/max
- Claude Code: Anthropic `ANTHROPIC_BASE_URL=https://api.kimi.ai/coding/`
  (or `.com`); `k3.1-pro[1m]` suffix for 1M; compact windows 262144 vs 1048576
- CLI config (managed provider, not the public HTTP schema):
  https://www.kimi.com/code/docs/en/kimi-code-cli/configuration/config-files
  - Example `[services.moonshot_search] base_url = "https://api.kimi.com/coding/v1/search"`
  - `[services.moonshot_fetch] …/coding/v1/fetch`
  - Example model caps: `k3` 1M with `thinking` / `always_thinking` /
    `image_in` / `video_in` / `tool_use`; `support_efforts = [low, high, max]`
  - These search/fetch URLs are **CLI host services**, not Open Grok hosted-tool
    dialects. Do not copy Moonshot Platform Formula `/formulas/{uri}/tools`.
- Cache behavior (model page + CLI what’s-new):
  https://www.kimi.com/code/docs/en/kimi-code/whats-new.html
  - Implicit context cache; switching model or effort invalidates it
  - Idle resume may show cache-expiry hint (CLI-only UX)
  - **No** Code-docs page for `prompt_cache_options`, `cache_control`, or
    `prompt_cache_key`. Those appear on **Platform** Chat Completions
    (`platform.kimi.ai/docs/api/chat`) and must not be assumed for `/coding/v1`
    without a Code-specific fetch.

### Errors that constrain the wire

From https://www.kimi.com/code/docs/en/kimi-code/error-reference.html :

| HTTP | Message (keywords) | Implication |
| --- | --- | --- |
| 400 | `Your model id does not exist, recognized as other:` | Unknown id (or silent K2.8 fallback in other paths) |
| 400 | `total message size N exceeds limit 2097152` | **2 MiB** total message size cap |
| 400 | `Your request exceeded model token limit: 262144` | 256k models / plan cap |
| 400 | `thinking is enabled but reasoning_content is missing` | Preserved thinking: replay assistant `reasoning_content` |
| 400 | `K3.1 Pro does not support disabled thinking mode` | Do not send `none`/`disabled` |
| 400 | `unsupported image url` | Vision URL rules (prefer data URLs; public URLs may fail) |
| 400 | `function name ... is duplicated` | Unique function names |
| 403 | no access to `k3` / `k3.1-pro` / `*-highspeed` / 1M | Plan gate; do not retry |
| 401 | Invalid Authentication | Wrong product’s key or URL |
| 429 | 5-hour / weekly / monthly / concurrent / overload | Membership quotas |

### What Code docs do **not** claim (do not import from Platform)

- Formula / official `web-search` fibers on `platform.kimi.ai`
- Chat Completions `prompt_cache_options.mode=implicit` + `ttl` `5m`/`1h`
- Explicit `cache_control` breakpoints (Platform Messages even **rejects**
  some Anthropic-style markers)
- Pay-as-you-go `kimi-k3` / `kimi-k3.1-pro` slugs on `api.moonshot.ai`

## 4. Capability matrix

Legend: **Supported** / **Partial** / **Missing** / **N/A**.

| Axis | Score | Code evidence | Doc evidence |
| --- | --- | --- | --- |
| **A. Implicit prefix cache** | Partial | Stable Chat Completions prefix (system + tools + history) is sent; no Code-specific cache headers. Compaction rewrites history. | Model page: implicit context cache; model/effort switch invalidates it. |
| **A. Explicit `cache_control`** | N/A (Code docs) | Not sent. | Not documented on kimi.com/code. Platform Chat even rejects `prompt_cache_breakpoint`. |
| **A. Automatic vendor cache** | Partial | Relies on vendor prefix matching; no TTL knob. | Implicit cache described; no Code `prompt_cache_options` page. |
| **A. Session affinity / `prompt_cache_key`** | Missing | `KimiProvider::prompt_cache_key` is `None`; Chat Completions `forwards_prompt_cache_key() == false`. | Codex guide uses Responses, not a Chat `prompt_cache_key`. Unverified on Code Chat. |
| **A. Sticky routing / replica headers** | N/A | No `x-grok-*` / `x-codex-turn-state`. | Not documented. |
| **A. Cache TTL** | Missing | No `prompt_cache_options`. | CLI cache-expiry hint only; no HTTP TTL on Code pages. |
| **A. Reporting `cached_tokens`** | Partial | Maps `prompt_tokens_details.cached_tokens`. `cache_creation_prompt_tokens` always 0. | CLI usage object includes `cache_read_tokens` / `cache_creation_tokens`. Platform Chat documents `cache_write_tokens` — not confirmed for Code. |
| **A. Compaction vs warm prefix** | Partial | Local summary compaction; no Code-specific “don’t compact a warm prefix” policy. Effort/model switch has no cache warning. | Switching model/effort busts cache; compact before `k3`→`k3-256k`. |
| **B. Client function tools** | Supported | Standard `tools[].type=function`; parallel calls allowed by OpenAI shape; streaming tool deltas via Chat Completions stream. | Codex: function calling works on Responses; Chat Completions is also advertised. |
| **B. Native / hosted tools** | Missing | `hosted_tool_dialect: None`. | Codex `web_search = "live"` on Responses. CLI `/coding/v1/search` and `/fetch` are host services, not a sampler hosted-tool dialect. |
| **B. Native tool-search / deferred tools** | N/A | None. | Not documented on Code pages. |
| **B. Strict schemas / `tool_choice`** | Partial | Client JSON Schema forwarded as-is. `tool_choice` not specialized. | Duplicate function names 400. Platform (not Code) says K2.7 `tool_choice=required` errors — treat Highspeed as fail-closed until Code confirms. |
| **B. Streaming tool-call deltas** | Supported | Shared Chat Completions SSE. | Streaming advertised. |
| **B. Tool result caps preserving prefix** | Partial | Shared truncation; not Code-tuned. | 2 MiB total message size 400. |
| **C. Live `/models` vs curated** | Partial | Live query enriches/replaces selected partition; embedded four-model fallback. Live conversion **wipes** effort menus except donor keys. | Six published ids. `/models` not documented on the Code overview but Open Grok already calls it. |
| **C. Context / max output / max bytes** | Partial | Embedded: `k3` 1_048_576, others 262_144. Default Chat `max_request_bytes` 50 MiB. | `kimi-for-coding` is **1_048_576**. Plan-gated 256k vs 1M. Message size cap **2_097_152** bytes. |
| **C. Multimodality** | Partial | Images default-on; no `video_url`; no PDF/audio. | Image+video on all except `k3-256k` (image only). Responses: no video. |
| **C. Reasoning efforts** | Partial | `k3` / `k3-256k` menus low/high/max default high. `kimi-for-coding*` have **no** menu (`supports_reasoning_effort` false → omit field). Live `k3.1-pro` would omit too. Adapter forwards raw enum if set (`minimal`/`none` not remapped). | Six-model table + mapping table. K3.1 Pro rejects disabled thinking. |
| **C. Structured output** | Partial | Chat Completions `response_format` not stripped. | Not documented on Code pages. |
| **C. Streaming + reasoning deltas** | Supported | Chat `delta.reasoning_content` → reasoning channel; replayed on next turn (`test_sampling_client`). | Preserved thinking required; missing `reasoning_content` is 400. |
| **C. Service tiers / `/fast`** | N/A | `service_tier` stripped. | Speed is **model id** (`*-highspeed`), not a tier field. |
| **C. Default / recommended coding model** | Missing | Embedded default among Code rows is `k3` (first preferred rebind slug). No `k3.1-pro`. | Flagship is `k3.1-pro`; Codex examples use it. |
| **D. Local vs remote compact** | Supported (local) | Grok local/summary compaction. | Compact is a client concern (Claude Code windows, `k3`↔`k3-256k`). No Code remote-compact API documented. |
| **D. Opaque history** | N/A | Chat Completions plaintext + `reasoning_content`. | No encrypted Codex-style items. |
| **D. Cross-provider** | Supported | Export boundary closes; plaintext fallback. | N/A. |
| **D. Auxiliary summarizer routing** | Supported | Auxiliary route uses Kimi credentials only when that model is selected; effort gated. | N/A. |
| **E. Credential store** | Supported | Isolated `kimi_code::api_key` / `KIMI_CODE_API_KEY`; stored key host-scoped. | Console keys; not interchangeable with Platform. |
| **E. Env / trusted hosts** | Partial | Trusted `api.kimi.com` + `api.kimi.ai` `/coding/v1`. Shared `OPENGROK_KIMI_API_BASE_URL`. Open Grok env is `KIMI_CODE_API_KEY`; vendor examples use `KIMI_API_KEY`. | Overseas vs China hosts. |
| **E. 401 refresh** | N/A | Fail-closed, no refresh. | 401 = fix the key. |
| **E. FIFO live mutation** | Supported | Separate Code vs Platform key transport tokens; endpoint apply rebuilds catalog. | N/A. |
| **E. Export boundary / search / media** | Partial | xAI export denied. Image gen stays xAI/Codex routes. Search is **client** xAI or Perplexity, not Code-native. | Native search claimed on Responses `web_search=live`. |
| **F. Chat vs Responses vs Messages** | Partial | Chat Completions only. | All three protocols documented. Vendor: use native Responses for K3.1 Pro; proxies degrade. |
| **F. SSE unknown-event policy** | Supported | Shared Chat Completions stream. | N/A. |
| **F. Request sanitization** | Partial | Sampling fields stripped. Extra `model_id` / unmapped efforts still possible. | Fixed temperature/top_p (also on Platform param pages). Unknown effort 400. |
| **F. Code Mode transport** | N/A | `Unsupported`. | No Code Mode `exec`/`wait` in Kimi Code docs. Enabling it would require Responses + a transport choice (lead-owned). |

## 5. Gaps and issues

### P0

None confirmed that 400s every turn against the **current four-id embedded
catalog** (`k3`, `k3-256k`, `kimi-for-coding`, `kimi-for-coding-highspeed`)
with menus/omitted effort as implemented. The items below are still
release-blocking if the next wave ships `k3.1-pro` or trusts live `/models`
without slug/effort work.

### P1 — missing capability or stale contract

1. **Embedded catalog missing `k3.1-pro` and `k3.1-pro-highspeed`.**
   - Current: `default_models.json` has four Code ids; `is_code_model_slug` and
     `pending_kimi_model` ignore `k3.1-pro*`.
   - Documented: six ids; flagship is K3.1 Pro with required thinking.
   - Direction: add curated rows (Chat Completions, `KIMI_CODE_API_KEY`,
     windows 1_048_576, efforts low/high/max default **high**, thinking
     required). Extend `is_code_model_slug` to `k3.1-pro` and
     `k3.1-pro-highspeed` (prefix `k3.1-` is enough if kept tight). Put them
     first in `pending_kimi_model` preferred list.
   - Files: `default_models.json`, `kimi_models.rs`, pager
     `dispatch/task_result.rs`, tests in `agent/config.rs` /
     `kimi_models.rs` / pager `task_result.rs`.

2. **`kimi-for-coding` context window and generation are stale.**
   - Current: `context_window: 262144`, description “K2.7 coding”.
   - Documented: K2.8 Preview, **1_048_576**, efforts low/high/max default max.
   - Direction: raise window to 1_048_576; add effort menu; rename copy to
     K2.8 Preview. Keep `kimi-for-coding-highspeed` at 262_144 with **no**
     effort menu (thinking on).
   - Files: `default_models.json` + `embedded_kimi_code_catalog_is_selected_as_one_isolated_partition`.

3. **Live `/models` conversion drops Code capability metadata.**
   - Current: `convert_model` forces `supports_reasoning_effort = false` and
     fallback 256_000. Donor restore only for keys already in the embedded
     set. Authoritative replace can introduce `k3.1-pro` **without** a menu
     and without slug classification.
   - Direction: after converting a Code wire model, apply a Code capability
     table by id (efforts, default, context, vision, thinking-required). Do
     not invent Platform `kimi-k3` rows on this endpoint.
   - Files: `kimi_models.rs` (`convert_model` or a Code overlay).

4. **`reasoning_effort` wire values are not remapped.**
   - Current: `KimiProvider` forwards Open Grok’s lowercase enum
     (`none`/`minimal`/`medium`/`xhigh`/`ultra`/…). Session config omits
     effort when `supports_reasoning_effort` is false (safe default).
   - Documented: only `low`/`high`/`max`; `minimal` is **not** in the vendor
     map → HTTP 400; `none` on K3.1 Pro → 400; `none` on K3/K2.8 reroutes to
     K2.8 without thinking (silent quality break).
   - Direction: in `KimiProvider::sanitize_chat_request`, map
     ultra/max/xhigh→`max`, high/medium→`high`, low/minimum/light/minimal→`low`.
     Drop `none`/`disabled` for K3.1 Pro (omit field so default `high` applies,
     or fail closed in the shell before send). Never send unknown strings.
   - Files: `provider.rs` (adapter; **shared with Platform** — keep mapping
     Code-safe; Platform slice owns Moonshot-specific thinking). Tests in
     `provider.rs` + `test_actor.rs`. Glue: if mapping must be endpoint-aware,
     lead adds a `ConversationRequest` / adapter hint rather than sniffing
     slugs.

5. **OpenAI Responses (and Anthropic Messages) are documented but unused.**
   - Current: `ProviderBackends { chat_completions: true, responses: None,
     messages: false }`.
   - Documented: native Responses for K3.1 Pro; Messages for Claude Code;
     Chat Completions still valid.
   - Direction: **do not** attach `ResponsesDialect::Codex`. If Code Responses
     is in a later wave, it is a new dialect or a vanilla OpenAI Responses
     mapping with `store: false`, no Codex cache headers, no OAuth. Chat
     Completions remains the safe default for this slice. Messages is optional
     and must not steal OpenCode Go’s per-model protocol story.
   - Files (later, lead-owned profile): `types.rs` `ProviderProfile::KIMI` or a
     Code-specific profile. **This slice must not flip Platform to Responses.**

6. **Native web search on the Code endpoint is not used.**
   - Current: `native_web_search: false`; client xAI/Perplexity.
   - Documented: Codex `web_search = "live"` on Responses.
   - Direction: keep client search until a Code Responses/hosted-tool dialect
     exists. Do **not** set `native_web_search: true` on shared `KIMI` (that
     would lie about Platform). Optional later: Code-only hosted `web_search`
     on Responses, still using `kimi_code::api_key`. Do not call Platform
     Formula APIs.
   - Files: lead-owned profile/tool_surface; Code catalog
     `supports_backend_search` only if the dialect is real.

7. **2 MiB vendor message-size cap vs 50 MiB Open Grok budget.**
   - Current: Chat Completions `default_max_request_bytes` = 50 MiB.
   - Documented: `total message size N exceeds limit 2097152`.
   - Direction: set Code model `max_request_bytes` to 2_097_152 (or a
     documented slightly lower reclaim target) so local compaction/truncation
     fires before the 400.
   - Files: `default_models.json` / `convert_model`; compaction uses
     `SamplerConfig.max_request_bytes`.

8. **Vision: video input undocumented in Open Grok; public image URLs may 400.**
   - Current: `image_url` parts exist; no `video_url`; `unsupported image url` not handled specially.
   - Documented: video on all Code models except `k3-256k`; Responses has no video.
   - Direction: keep image data-URL path; add `video_url` only via a shared
     content-part (lead). Until then, do not advertise video. Prefer data URLs
     / refuse http(s) image URLs if 400s appear.
   - Files: `sampling-types` messages (lead); Code catalog modality flags.

9. **Env name mismatch (`KIMI_API_KEY` vs `KIMI_CODE_API_KEY`).**
   - Current: only `KIMI_CODE_API_KEY`.
   - Documented: Codex/OpenCode examples use `KIMI_API_KEY`.
   - Direction: **do not** read `KIMI_API_KEY` for Code (Platform users and
     generic “Kimi” blogs collide). Document `KIMI_CODE_API_KEY` in Settings
     copy. Optional: accept `KIMI_CODE_API_KEY` then, only if unset, a
     Code-specific `OPENGROK_KIMI_CODE_API_KEY` alias — never `MOONSHOT_API_KEY`.

10. **Shared `OPENGROK_KIMI_API_BASE_URL`.**
    - Current: one env flips both services’ `api_base_url()`; host detection
      then retargets `effective_endpoint`.
    - Direction: add `OPENGROK_KIMI_CODE_API_BASE_URL` (Code-only). Keep
      stored keys host-scoped. Default remains `api.kimi.com`; overseas users
      set the Code env to `https://api.kimi.ai/coding/v1`.
    - Files: `kimi_models.rs` (this slice). Pager copy if the setting surface
      mentions the env.

11. **Preserved thinking is implemented but not Code-tested against the 400.**
    - Current: Chat Completions replays `reasoning_content` (shell
      `test_sampling_client`).
    - Documented: `thinking is enabled but reasoning_content is missing`.
    - Direction: add a Kimi Code–labeled regression that a tool-call follow-up
      includes the previous assistant `reasoning_content`. Do not strip
      reasoning on this profile.

### P2 — cache / perf

12. No TTL (`prompt_cache_options`) on Code — **do not copy Platform’s 5m/1h
    field until Code documents it**. Maximize hits by keeping model + effort
    stable, delaying compaction, and not rewriting the system/tool prefix.
13. No cache-bust warning in `/model` or effort UI (vendor CLI warns).
14. `cache_write_tokens` / `cache_creation_tokens` not mapped — `/cache`
    under-counts writes.
15. Compaction on `k3` (1M) → `k3-256k` is not forced; vendor says compact
    first or the switch 400s / drops video.

### P3 — polish

16. `kimi-for-coding` display still says K2.7.
17. Live fallback window `256_000` vs 262_144.
18. User-Agent is Open Grok’s real UA (correct — do **not** spoof `KimiCLI`).
19. Settings `/login kimi` is one entry for two services (already splits in
    the editor; copy could say “Kimi Code membership” more loudly).

## 6. Cache strategy recommendation

**Use implicit prefix caching. Do not send Codex `prompt_cache_key`,
Anthropic `cache_control`, or Platform `prompt_cache_options` on Code until
kimi.com/code documents them.**

What Open Grok should send (Chat Completions):

1. Stable system prompt, tool JSON, and history prefix (no per-turn jitter).
2. Constant `model` and `reasoning_effort` for the session.
3. Full assistant messages including `reasoning_content` (preserved thinking
   **and** prefix stability).
4. Omit temperature/top_p/penalties (already done).
5. After compaction, accept a cold prefix; do not pretend the old cache
   survived.

Measure: stream final `usage.prompt_tokens_details.cached_tokens` into
`TokenUsage.cached_prompt_tokens` (already). Add write tokens when the Code
payload actually includes them. Session `/cache` should stay non-zero on
multi-turn Code chats with a warm prefix; a model or effort switch should
show a miss on the next turn.

If Responses is added later: still no Codex session/thread headers and no
`x-codex-turn-state`. Affinity, if any, must be Code-documented.

## 7. Tool strategy recommendation

- **Keep client function tools** (Grok Build pack: bash, search_replace, etc.).
  Parallel tool calls are advertised by the vendor Codex catalog
  (`supports_parallel_tool_calls: true`).
- **Do not** enable xAI or OpenAI hosted-tool dialects on this profile.
- **Do not** call Platform Formula `/formulas/{uri}/tools` or `/fibers`.
- Native web search: treat Codex `web_search=live` as **Responses-hosted**
  and out of scope until a Code Responses dialect exists. Until then, Kimi
  Code continues to use the existing client `web_search_source.kimi_code`
  (xAI or Perplexity). Never inherit xAI search credentials into the Code
  Bearer request.
- CLI `/coding/v1/search` and `/fetch` are optional later **client** tools
  authenticated with `kimi_code::api_key`, analogous to Perplexity — not
  sampler hosted tools.
- No native tool-search / deferred tools in Code docs.
- Unique function names; do not send `tool_choice: required` to
  `kimi-for-coding-highspeed` until Code docs allow it.

## 8. Catalog / capability recommendation

- **Curated six-id table is source of truth** when `/models` is empty,
  unauthenticated, or schema-poor.
- Live `/models` may **add/remove by id** for the Code host only, then overlay
  the curated capability table (context, efforts, vision, thinking-required).
- Recommended default when the user is on Code: `k3.1-pro` if the key’s live
  list includes it, else `k3`, else `kimi-for-coding`.
- Efforts: low/high/max only. Defaults: high for `k3*` / `k3.1-pro*`; max for
  `kimi-for-coding`; none (omit) for `kimi-for-coding-highspeed`.
- Do not expose Grok `medium`/`xhigh`/`minimal`/`none` in the Code menu.
- Speed: separate model ids, not `service_tier`.
- Modality: image yes; video later; `k3-256k` image-only (strip video if
  video parts exist).

## 9. Compaction recommendation

- **Local summary compaction only.** No Code remote-compact API was documented.
- Trigger using the **model’s** context window (fix `kimi-for-coding` to 1M)
  and the **2 MiB** byte cap.
- Before switching `k3` → `k3-256k`, compact if estimated tokens > 262_144;
  refuse or compact if history contains video.
- Cross-provider: plaintext fallback; never replay Codex opaque items or xAI
  private metadata into Code.
- Auxiliary summarizer: explicit route; Code key only if the summarizer model
  is a Code model.

## 10. Non-goals / do-not-copy

- Do not send `kimi::api_key` / `MOONSHOT_API_KEY` to `api.kimi.com` or
  `api.kimi.ai`.
- Do not send `kimi_code::api_key` to `api.moonshot.ai` / `api.moonshot.cn`.
- Do not infer Code vs Platform from a slug alone at request time; catalog
  metadata + `KimiApiEndpoint` already selected the service. Slug helpers are
  only for ACP rebind after that selection.
- Do not attach `x-grok-*`, Codex OAuth, `prompt_cache_key`,
  `x-codex-turn-state`, or doom-loop headers.
- Do not spoof `User-Agent: KimiCLI/…`.
- Do not enable Code Mode on Chat Completions.
- Do not copy Platform Formula tools, Platform `prompt_cache_options`, or
  Platform slugs (`kimi-k3`, `kimi-k3.1-pro`) onto the coding endpoint.
- Do not set `native_web_search: true` on the shared `KIMI` profile.
- Do not treat `OPENGROK_KIMI_API_BASE_URL` pointing at Moonshot as a Code
  configuration.
- Do not implement a second `KimiProvider` that duplicates Chat sanitization;
  extend the existing adapter with capability-safe hooks.

## Sources

Official (fetched):

- https://www.kimi.com/code/docs/en/
- https://www.kimi.com/code/docs/en/kimi-code/models
- https://www.kimi.com/code/docs/en/kimi-code/error-reference.html
- https://www.kimi.com/code/docs/en/third-party-tools/codex
- https://www.kimi.com/code/docs/en/third-party-tools/claude-code
- https://www.kimi.com/code/docs/en/third-party-tools/opencode
- https://www.kimi.com/code/docs/en/kimi-code-cli/configuration/config-files
- https://www.kimi.com/code/docs/en/kimi-code/whats-new.html

Explicitly **not** used as Code contract:

- https://platform.kimi.ai/docs/api/chat
- https://platform.kimi.ai/docs/api/models-overview
- https://platform.moonshot.ai/docs
