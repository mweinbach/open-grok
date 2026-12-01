# OpenRouter — implementation fix guide

For a later implementation sub-agent. Research: [`../research/openrouter.md`](../research/openrouter.md). This wave is docs only; do not start these items until a follow-up slice assigns disjoint Rust paths.

## 1. Mission

Bring Open Grok's OpenRouter route (`ModelProvider::OpenRouter`, `OpenRouterProvider`, Chat Completions at `https://openrouter.ai/api/v1`) up to the 2026 public contract **without** inheriting xAI/Codex metadata, OAuth, hosted-tool dialects, or Code Mode transports. Keep the opt-in live catalog. Highest-value work: (1) native `openrouter:web_search` plus stop defaulting search to xAI, (2) complete nested `reasoning` (`max_tokens` / `exclude` / `enabled`) and catalog `supports_max_tokens`, (3) sticky `session_id` + Anthropic `cache_control` / OpenAI breakpoints so prefix cache actually hits, (4) map `cache_write_tokens`. Responses API, tool-search, and PDF are explicit follow-ons — do not bundle them into the first commit.

## 2. Invariants

Copy of the product invariants, plus OpenRouter-specific ones:

1. Provider identity comes from **model metadata**, never a slug (`openai/gpt-5.2`) or URL (`openrouter.ai`).
2. Three independent axes: `ApiBackend` × `ProviderProfile` × `AuthScheme`/`BearerResolver`.
3. Adapters in `xai-grok-sampler/src/provider.rs` stay **credential-free**.
4. Credentials, catalogs, caches, hosted tools, and opaque history **must not cross** providers.
5. Explicit model API key wins over built-in OAuth (OpenRouter is API-key-only; do not add OAuth in this slice).
6. `$OPENGROK_HOME` / `~/.opengrok` only — never `~/.grok`.
7. Plan-mode edit gating stays in the shell tool path, not only the permission manager.
8. Hooks fail open; they are not the security boundary.
9. Root `Cargo.toml` is generated; edit per-crate manifests only.
10. xAI-denying profiles close the monotonic export boundary (`ever_used_codex` field name is frozen).

OpenRouter-specific:

11. Stored keys (`openrouter::api_key`) are sent only to `https://openrouter.ai` unless the trusted-host helper is explicitly extended to `eu.openrouter.ai` / `us.openrouter.ai`.
12. Nested `reasoning.effort` and top-level `reasoning_effort` must never both appear with different values (gateway 400).
13. `Ultra` is not an OpenRouter effort; continue mapping it to `Max`.
14. Empty `models.openrouter_enabled_models` enables **no** OpenRouter models.
15. Never copy `HostedToolDialect::OpenAi` or `CodeModeTransport::NativeCustomGrammar` onto this profile.
16. Never send `x-grok-*`, Codex turn-state, or `previous_response_id`.
17. `openrouter:shell` is not Code Mode.

## 3. Owned paths

**This slice uniquely owns (implementation wave):**

- `crates/codegen/xai-grok-shell/src/openrouter_models.rs` (+ its `#[cfg(test)]` module)
- `crates/codegen/xai-grok-shell/src/agent/models/tests.rs` OpenRouter cases only
- OpenRouter-only tests in `crates/codegen/xai-grok-sampler/src/provider.rs` (`openrouter_uses_nested_reasoning_and_message_field` and new tests)
- OpenRouter-only tests in `crates/codegen/xai-grok-sampler/src/stream/chat_completions.rs`
- Pager OpenRouter enable/login tests that already key on `openrouter_*` settings (do not restyle the settings chrome)

**Glue for the coordinating lead** (describe the patch; do not land it in a provider-owned slice unless assigned):

- `crates/codegen/xai-grok-sampling-types/src/types.rs` — `ProviderProfile::OPENROUTER`, `ChatReasoningConfig`, `PromptTokensDetails`, `HostedToolDialect`
- `crates/codegen/xai-grok-sampling-types/src/conversation.rs` — Chat Completions mapping (`session_id`, `cache_control`, `prompt_cache_key`, hosted tools, `From<Usage>`)
- `crates/codegen/xai-grok-sampler/src/provider.rs` — `ProviderAdapter` defaults (`apply_session_affinity_headers`, hosted-tool projection)
- `crates/codegen/xai-grok-shell/src/tools/config.rs` — `WebSearchSourceConfig::default_for(OpenRouter)`
- `crates/codegen/xai-grok-shell/src/session/tool_surface.rs` — hosted dialect dispatch
- Pager settings registry keys for new search/cache toggles

Do **not** edit root `Cargo.toml`, `docs/agents/providers.md` (lead), or other providers' `*_models.rs`.

## 4. Prerequisite reading (in order)

1. `docs/agents/provider-parity/_research-rubric.md`
2. `docs/agents/provider-parity/research/openrouter.md` (this slice)
3. `docs/provider-architecture.md`
4. `docs/agents/providers.md` (OpenRouter section + isolation rules 18)
5. `.agents/skills/change-open-grok-provider/SKILL.md`
6. `crates/codegen/xai-grok-sampling-types/src/types.rs` (`OPENROUTER`, `ChatReasoningConfig`, `ChatChunkDelta`)
7. `crates/codegen/xai-grok-sampler/src/provider.rs` (`impl ProviderAdapter for OpenRouterProvider`)
8. `crates/codegen/xai-grok-shell/src/openrouter_models.rs`
9. Public: [prompt caching](https://openrouter.ai/docs/guides/best-practices/prompt-caching), [reasoning tokens](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens), [server tools / web search](https://openrouter.ai/docs/guides/features/server-tools/web-search)

## 5. Work items

Land as separate commits (behavior + tests). Suggested order: 5.1 sanitizer tests already exist → 5.2 reasoning config → 5.3 session sticky → 5.4 cache_control → 5.5 cache write tokens → 5.6 web search dialect → 5.7 catalog modalities. Stop before Responses/tool-search/PDF unless the lead expands the slice.

### 5.1 Confirm current sanitizer (no behavior change)

- **Acceptance:** `OpenRouterProvider` still emits `{ "reasoning": { "effort": "max" } }` for `Ultra`, never top-level `reasoning_effort`, never `thinking` / `service_tier` / `messages[].model_id`, and copies `reasoning_content` → `messages[].reasoning`.
- **Files:** none if tests pass.
- **Tests:**
  ```sh
  cargo test --locked -p xai-grok-sampler --lib openrouter_uses_nested_reasoning
  cargo test --locked -p xai-grok-shell --lib openrouter_models
  cargo test --locked -p xai-grok-sampler --lib openrouter_reasoning
  ```
- **Swappable:** already behind `ProviderAdapter::sanitize_chat_request`.

### 5.2 Nested `reasoning` object completeness

- **Acceptance:** For an OpenRouter request, the JSON body may contain `"reasoning": { "effort": "high" }` **or** `"reasoning": { "max_tokens": 8000 }` **or** `"reasoning": { "enabled": true }`, never effort+max_tokens together. `exclude: true` is sent only when the user hides thinking. Catalog rows with `reasoning.supports_max_tokens: true` and omitted `supported_efforts` expose a token-budget control (or a documented fallback effort mapping) instead of an empty menu.
- **Files:**
  - Glue: `ChatReasoningConfig` add `max_tokens: Option<u32>`, `enabled: Option<bool>`, `exclude: Option<bool>`, `context: Option<…>` with `skip_serializing_if`.
  - Owned: `openrouter_models.rs` deserialize `supports_max_tokens`; `OpenRouterProvider::sanitize_chat_request` choose effort vs max_tokens from `ConversationRequest` / model metadata.
- **Sketch:**
  ```json
  { "model": "anthropic/claude-sonnet-4", "reasoning": { "max_tokens": 8000 } }
  ```
  Keep clearing top-level `reasoning_effort`. If both effort and max_tokens would be set, prefer the field the live catalog says the model supports.
- **Tests:** table-driven sanitizer cases for each effort; `max_tokens` only; conflict rejected; `supports_max_tokens` catalog fixture with omitted `supported_efforts`.
  ```sh
  cargo test --locked -p xai-grok-sampler --lib openrouter_uses_nested_reasoning
  cargo test --locked -p xai-grok-shell --lib catalog_reasoning
  ```
- **Swappable:** other Chat adapters ignore the new optional fields (serde skip / sanitize wipe).

### 5.3 Sticky `session_id` for cache routing

- **Acceptance:** Every OpenRouter Chat Completions request includes `"session_id": "<opengrok session id>"` (≤256 chars) **or** header `x-session-id` with the same value. No `x-grok-session-id`. Sticky key is stable across turns of one session, including retries.
- **Files:**
  - Glue: `ProviderAdapter::apply_session_affinity_headers` override **or** Chat mapping field `session_id` on `ChatCompletionRequest`.
  - Owned: `OpenRouterProvider` implementation of that hook.
- **Sketch:** body field takes precedence per OpenRouter docs. Prefer body:
  ```json
  { "model": "anthropic/claude-sonnet-5.5", "session_id": "sess_…", "messages": [ … ] }
  ```
  Source value: existing `ConversationRequest` / sampler session id (the same id Codex would have used for `prompt_cache_key`, but **only** projected by the OpenRouter adapter).
- **Tests:** sampler request-body test: OpenRouter has `session_id`; Fireworks/Kimi/xAI Chat do not. Header test if you use the header path instead.
  ```sh
  cargo test --locked -p xai-grok-sampler --lib openrouter
  cargo test --locked -p xai-grok-sampler --test test_actor -- openrouter
  ```
- **Swappable:** default adapter remains no-op; only OpenRouter opts in. Do not flip `ApiBackend::forwards_prompt_cache_key()` globally to Chat Completions without a profile flag.

### 5.4 Anthropic `cache_control` passthrough (and OpenAI breakpoint conversion is gateway-side)

- **Acceptance:** When the **live model metadata** says the route is Anthropic-compatible cache (do **not** key off `anthropic/` in the id), the last cacheable system/developer text block (and, if space remains, the tools prefix) carries:
  ```json
  "cache_control": { "type": "ephemeral" }
  ```
  Optional later: `"ttl": "1h"` behind a setting. At most four breakpoints. OpenAI GPT-5.6+ may send `prompt_cache_breakpoint` on the same block; OpenRouter translates between the two. If metadata is missing, send **only** `session_id` (5.3) and rely on automatic caches.
- **Files:** glue `ChatContentBlock` needs an optional `cache_control` (and/or `prompt_cache_breakpoint`). Owned: OpenRouter adapter or a `sanitize_chat_request` post-pass that inserts the breakpoint on already-built messages. Prefer adapter-side mutation so xAI Chat never sees `cache_control`.
- **Tests:** serialized body for a Claude-via-OpenRouter fixture contains exactly one `cache_control`; a gpt-4o-via-OpenRouter fixture contains none unless GPT-5.6+ metadata is set; Fireworks request unchanged.
- **Swappable:** field default `None`; Messages backend already has `CacheControl` — do not confuse the two structs, but the JSON shape `{type, ttl}` should match.

### 5.5 Map `cache_write_tokens`

- **Acceptance:** A Chat Completions usage object
  ```json
  "prompt_tokens_details": { "cached_tokens": 1000, "cache_write_tokens": 200 }
  ```
  becomes `TokenUsage { cached_prompt_tokens: 1000, cache_creation_prompt_tokens: 200, … }`. `/cache` shows writes.
- **Files:** glue `PromptTokensDetails.cache_write_tokens` + `From<Usage> for TokenUsage`. Default 0.
- **Tests:** `xai-grok-sampling-types` unit test on `TokenUsage::from(Usage { … })`; optional stream test with a final usage chunk.
  ```sh
  cargo test --locked -p xai-grok-sampling-types -- cache_write
  cargo test --locked -p xai-grok-sampler --lib stream::chat_completions
  ```
- **Swappable:** other providers omit the field → 0.

### 5.6 Native OpenRouter web search (hosted dialect)

- **Acceptance:**
  1. `ProviderProfile::OPENROUTER.native_web_search == true` **after** the dialect can emit `{ "type": "openrouter:web_search" }` on Chat Completions `tools`.
  2. Default `WebSearchSourceTarget::OpenRouter` is `Native` (client xAI search **off** unless the user picks xAI/Perplexity in Settings).
  3. A request with hosted search enabled includes both client function tools **and**
     ```json
     { "type": "openrouter:web_search", "parameters": { "engine": "auto" } }
     ```
     not OpenAI `{ "type": "web_search" }`.
  4. Usage `server_tool_use_details.web_search_requests` is ignored or recorded without breaking the Chat Completions parser (unknown fields already ignored on `Usage` if not modeled — add flatten/ignore so extra fields cannot  fail deserialize).
- **Files:** glue `HostedToolDialect::OpenRouter` (new variant — lead). Owned: adapter projection, `tools/config.rs` default, tests that OpenAI dialect is **not** used.
- **Tests:**
  ```sh
  cargo test --locked -p xai-grok-sampling-types -- OpenRouter
  cargo test --locked -p xai-grok-shell --lib tools::config
  cargo test --locked -p xai-grok-sampler --lib openrouter
  ```
- **Swappable:** `HostedToolDialect` match arms need a default `None` path for every other provider. Exhaustiveness will force the lead to touch each profile match — that is expected glue.
- **Out of scope here:** `openrouter:web_fetch`, `shell`, `apply_patch`, `subagent`, `fusion`, `files`.

### 5.7 Catalog: persist modalities + `supports_max_tokens`; verify pagination

- **Acceptance:** A live row with `input_modalities: ["text"]` only does not advertise ACP images. A row with `supports_max_tokens: true` and omitted `supported_efforts` is not silently treated as "no reasoning". If `GET /models` is paginated, the client collects every page.
- **Files:** `openrouter_models.rs` only (plus ACP image helper if you thread a flag through `ModelInfo` — that field is glue).
- **Tests:** extend `catalog_checks_text_input_and_output_independently` and `catalog_reasoning_metadata_never_invents_efforts_or_defaults`.
  ```sh
  cargo test --locked -p xai-grok-shell --lib openrouter_models
  ```
- **Swappable:** `ModelInfo` optional fields default false/empty for other catalogs.

### 5.8 Follow-ons (do not start unless the lead expands the slice)

| Item | Notes |
| --- | --- |
| Responses backend | Stateless `ResponsesDialect::OpenAi` + OpenRouter sanitizer (`store: false`). Code Mode only as `FunctionEnvelope`. |
| `openrouter:tool_search` + `defer_loading` | Preserve tool-prefix cache for large MCP lists. |
| `file-parser` PDF plugin | Only if native PDF is required; client extraction already exists. |
| Dual `X-OpenRouter-Title` | Polish; `X-Title` still works. |
| IRR hosts | Add `eu.openrouter.ai` / `us.openrouter.ai` to `is_trusted_api_base_url` only with tests. |
| Encrypted `reasoning_details` replay | Store provider-scoped; never cross the export boundary. |

## 6. Shared-abstraction changes

Tell the lead to add **defaults that no-op** for every other provider:

| Addition | Why | Default for others |
| --- | --- | --- |
| `ChatReasoningConfig.{max_tokens, enabled, exclude, context}` | OpenRouter nested object is richer than effort | `None`; sanitize wipe on Kimi/Fireworks/Custom |
| `ChatCompletionRequest.session_id: Option<String>` **or** adapter header hook | Sticky routing on Chat Completions | unset |
| `ApiBackend::forwards_prompt_cache_key` remains Responses-only unless a `ProviderProfile` flag opts Chat in | Avoid sending OpenAI cache keys to Kimi/Fireworks | no change |
| `ChatContentBlock` optional `cache_control` / `prompt_cache_breakpoint` | Explicit cache | `None` |
| `PromptTokensDetails.cache_write_tokens: u32` | OpenRouter usage | `#[serde(default)]` 0 |
| `HostedToolDialect::OpenRouter` | `openrouter:*` server tools | `None` on existing profiles |
| `ProviderProfile::OPENROUTER.native_web_search: true` | Only **after** dialect emits the right JSON | keep `false` until 5.6 lands |
| Tool spec `defer_loading: bool` | Tool search | `false` |
| `WebSearchSource::default_for(OpenRouter)` → `Native` | Stop xAI fallback | other Chat providers unchanged |

Do **not** add an OpenRouter Responses dialect clone of Codex. If Responses is enabled later, reuse `ResponsesDialect::OpenAi` and adapter `patch_responses_request` to force `store: false` and strip `previous_response_id`.

## 7. Verification

Isolated home; package-scoped only. No workspace `cargo test`, no `-j` cap.

```sh
export OPENGROK_HOME=/tmp/opengrok-openrouter-parity
mkdir -p "$OPENGROK_HOME"

cargo check --locked -p xai-grok-sampling-types
cargo check --locked -p xai-grok-sampler
cargo check --locked -p xai-grok-shell
cargo check --locked -p xai-grok-pager

cargo test --locked -p xai-grok-sampling-types -- OpenRouter
cargo test --locked -p xai-grok-sampler --lib openrouter
cargo test --locked -p xai-grok-sampler --lib stream::chat_completions
cargo test --locked -p xai-grok-shell --lib openrouter_models
cargo test --locked -p xai-grok-shell --lib openrouter_catalog
cargo test --locked -p xai-grok-shell --lib tools::config
```

Pager (only if you touch settings/login):

```sh
cargo test --locked -p xai-grok-pager --lib openrouter
```

Do **not** run ignored PTY e2e unless asked. Do not call live `https://openrouter.ai` from CI. If you need a live catalog fixture, record a redacted `GET /models` snippet in the unit test as JSON, never a real key.

`git status --short --branch` before and after; stage **only** owned paths.

## 8. Out of scope

- Other providers' catalogs, Codex OAuth, xAI headers, Kimi Platform vs Code.
- Enabling Code Mode on Chat Completions.
- Bulk-enabling `openrouter:shell` / `apply_patch` / `subagent` / `fusion` / `files`.
- OpenRouter OIDC / access-token auth.
- UI chrome beyond what 5.2 / 5.6 require for effort and search source.
- Root `Cargo.toml`, user-guide tutorials (link from `docs/agents/providers.md` is the lead's job).
- Account-level OpenRouter plugin defaults.

## 9. Handoff template

Worker completion report for the coordinating lead:

```markdown
### Slice Completion: slice-13-openrouter (OpenRouter)

1. **Owned Files Modified**:
   - `docs/agents/provider-parity/research/openrouter.md`
   - `docs/agents/provider-parity/guides/openrouter.md`
   - (implementation wave:) `crates/codegen/xai-grok-shell/src/openrouter_models.rs`
   - (implementation wave:) listed sampler/shell tests

2. **Target Build & Test Evidence**:
   - Command: `cargo check --locked -p xai-grok-shell` (exit 0)
   - Tests: `cargo test --locked -p xai-grok-shell --lib openrouter_models` (pass)
   - Tests: `cargo test --locked -p xai-grok-sampler --lib openrouter` (pass)

3. **Shared File Integration / Glue Required** (if any):
   ```rust
   // types.rs — HostedToolDialect::OpenRouter
   // types.rs — ChatReasoningConfig { max_tokens, exclude, enabled }
   // tools/config.rs — default_for(OpenRouter) => WebSearchSource::Native
   // ProviderProfile::OPENROUTER.native_web_search = true  // after dialect exists
   ```

4. **Invariants Preserved**:
   - Adapter credential-free.
   - `openrouter::api_key` / `OPENROUTER_API_KEY` only; trusted host `openrouter.ai`.
   - No `x-grok-*`, no Codex OAuth, no OpenAI hosted-tool JSON.
   - Empty enabled list still enables none.
   - Export boundary remains Denied.
   - Identity from `ModelProvider::OpenRouter` metadata only.
```

Research-wave P0/P1 for the lead: **P0 none.** **P1** native `openrouter:web_search` + stop xAI default search; complete `reasoning` object / `max_tokens`; Responses (optional, not first); tool search; PDF plugin; isolation of search fallback.
