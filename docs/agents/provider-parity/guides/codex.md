# Codex implementation fix guide

For a later implementation sub-agent that has **not** seen the research chat.
Read [`../research/codex.md`](../research/codex.md) first. This wave is still
documentation; the next wave may edit the owned Rust paths below.

## 1. Mission

Close Open Grok's ChatGPT Codex (`ModelProvider::Codex`) gaps against the 2026
vendor contract **without** treating public `api.openai.com` hosted tools as
legal on this OAuth path. Preserve isolated `codex-auth.json`, credential-free
`CodexProvider`, Responses-only dialect, session/thread/`prompt_cache_key`
caching, sticky `x-codex-turn-state`, Remote Compaction V2, native custom Code
Mode, and plaintext-only cross-provider history. Add only catalog-gated
capabilities the ChatGPT Codex backend already speaks (GPT-6.2 fallback rows
if live catalog lists them, `ultrafast` mapping, optional `reasoning.mode`,
optional `configuration_update` / `prompt_cache_options` after a 400-probe).

## 2. Invariants

Copy these product invariants:

1. Provider identity comes from **model metadata**, never a slug or URL.
2. Three independent axes: `ApiBackend` × `ProviderProfile` × `AuthScheme`/`BearerResolver`.
3. Adapters in `xai-grok-sampler/src/provider.rs` stay **credential-free**.
4. Credentials, catalogs, caches, hosted tools, and opaque history **must not cross** providers.
5. Explicit model API key wins over built-in OAuth.
6. `$OPENGROK_HOME` / `~/.opengrok` only — never `~/.grok`.
7. Plan-mode edit gating stays in the shell tool path, not only the permission manager.
8. Hooks fail open; they are not the security boundary.
9. Root `Cargo.toml` is generated; edit per-crate manifests only.
10. xAI-denying profiles close the monotonic export boundary (`ever_used_codex` field name is frozen).

Codex-specific:

11. Never use xAI `AuthManager` or `auth.json` for Codex refresh/logout/billing.
12. Never send `x-grok-*` request metadata on Codex (profile is `StandardHeadersOnly`).
13. Never emit `x_search` or xAI hosted tools on Codex; hosted search is OpenAI `web_search` with `external_web_access: true` unless overridden.
14. Never replay encrypted reasoning, compaction carriers, or encrypted `agent_message` to a non-Codex dialect — `codex_cross_provider_fallback` only.
15. Never enable Responses `tool_search`, hosted `file_search`, `code_interpreter`, `computer`, `image_generation`, or `programmatic_tool_calling` on ChatGPT Codex OAuth.
16. `use_responses_lite`, `apply_patch_tool_type`, `multi_agent_version`, `experimental_supported_tools`, and Code Mode Only come from **catalog metadata**, never from a model id.
17. Built-in Codex OAuth is sent only to `https://chatgpt.com/backend-api/codex` or `GROK_CODEX_INFERENCE_BASE_URL`.
18. Sticky `x-codex-turn-state` is per logical prompt (plus compaction's private value). It must not leak into the next prompt or an xAI request.
19. BYOK 401 must not invoke Codex OAuth refresh. Codex 401 gets one forced refresh and retry.
20. Subagent Codex use sets `ever_used_codex` on the parent tree.

## 3. Owned paths

Implementer **may** edit:

- `crates/codegen/xai-grok-sampling-types/src/codex_model.rs`
- `crates/codegen/xai-grok-shell/src/codex_auth.rs`
- `crates/codegen/xai-grok-shell/src/codex_models.rs`
- `crates/codegen/xai-grok-shell/src/session/acp_session_impl/codex_catalog_policy.rs`
- `crates/codegen/xai-grok-shell/tests/codex_auth_contract.rs`
- `crates/codegen/xai-grok-shell/tests/codex_oauth_retry_e2e.rs`
- `crates/codegen/xai-grok-models/default_models.json` (Codex entries only)
- Tests that live next to the above (e.g. `codex_models.rs` `#[cfg(test)]`, `embedded_codex_fallback_*` in `agent/config.rs` **only the Codex assertions** — if that file is contended, put new tests in `codex_models.rs` instead)

**Glue for the coordinating lead** (do not edit unless the lead assigns them; describe the exact diff in the handoff):

- `crates/codegen/xai-grok-sampler/src/provider.rs` — `patch_codex_responses_request`, `CodexProvider`, `service_tier` is in types
- `crates/codegen/xai-grok-sampling-types/src/types.rs` — `service_tier_to_responses_api`, `ProviderProfile::CODEX`
- `crates/codegen/xai-grok-sampling-types/src/conversation.rs` — `ConversationRequest` fields, `CreateResponse` mapping
- `crates/codegen/xai-grok-sampler/src/client.rs` — compact V2 / defaults
- `crates/codegen/xai-grok-shell/src/session/compaction.rs`
- `crates/codegen/xai-grok-shell/src/session/code_mode.rs`
- `crates/codegen/xai-grok-shell/src/session/tool_surface.rs`
- Pager settings / slash login
- `docs/codex-provider-port.md` / `docs/code-mode-port.md` / `docs/agents/providers.md`

Do **not** edit: other providers' adapters, xAI auth, root `Cargo.toml`, sibling `research/*.md` / `guides/*.md`.

## 4. Prerequisite reading (in order)

1. `docs/agents/provider-parity/_research-rubric.md`
2. `docs/agents/provider-parity/research/codex.md`
3. `docs/provider-architecture.md`
4. `docs/codex-provider-port.md`
5. `docs/code-mode-port.md`
6. `crates/codegen/xai-grok-sampler/src/provider.rs` (`CodexProvider`, `patch_codex_responses_request`, `patch_codex_responses_lite`)
7. `crates/codegen/xai-grok-shell/src/codex_auth.rs` (header + `sampling_config_has_credentials`)
8. `crates/codegen/xai-grok-shell/src/codex_models.rs` (`convert_model`, cache rules)
9. `crates/codegen/xai-grok-sampling-types/src/codex_model.rs`
10. `.agents/skills/change-open-grok-provider/SKILL.md`

Vendor URLs (verify, do not invent):

- https://developers.openai.com/api/docs/guides/prompt-caching
- https://developers.openai.com/api/docs/guides/compaction
- https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations
- https://developers.openai.com/api/docs/guides/tools-web-search
- https://developers.openai.com/api/docs/guides/ultrafast-mode
- https://developers.openai.com/api/docs/models/gpt-6.2-astra

## 5. Work items

Skip a work item if the live ChatGPT catalog / a hermetic fixture 400s the
new field. Record the status code in the test name. Prefer catalog metadata
over slugs.

### WI-1 — Refresh embedded Codex fallback from live/pinned catalog (no slug inference)

- **Acceptance:** Offline picker still contains today's GPT-6.1/GPT-6/GPT-5.6 rows. If a captured live `GET /models` payload (or pinned openai/codex `models.json`) lists `gpt-6.2-sol` / `gpt-6.2-astra` (or ChatGPT routing slugs with those display names), the embedded fallback includes them with `provider = "codex"`, `api_backend = "responses"`, `supported_in_api = false`, and copied context/effort/search/tool_mode/Lite/service_tiers. A synthetic slug that never appeared in a catalog fixture is **not** added. Live catalog remains authoritative when list-visible.
- **Files:** `crates/codegen/xai-grok-models/default_models.json` (Codex objects only); `codex_models.rs` tests; optionally extend `embedded_codex_fallback_uses_codex_transport_and_harness` **or** add `codex_models.rs` tests to avoid `agent/config.rs` contention.
- **Sketch:** Reuse `convert_model`. Keep Astra public id mapping (`vega-alpha` → picker `gpt-6-astra` with server routing slug in `info.model`). Do not set `supported_in_api = true`.
- **Tests:** `cargo test --locked -p xai-grok-shell -- embedded_codex_fallback` and `cargo test --locked -p xai-grok-shell -- convert_model` (or the new test filter). Isolated `OPENGROK_HOME`.
- **Swappable:** New rows are `ModelInfo` with `provider: Codex`. No new adapter.

### WI-2 — Map catalog `ultrafast` (shared mapper; Codex emits only when advertised)

- **Acceptance:** `service_tier_to_responses_api("ultrafast")` returns the Responses enum variant the SDK uses (add one if async-openai 0.33.1 lacks it — then patch JSON in `patch_codex_responses_request` like Max/Ultra effort). A Codex model whose live `service_tiers` lacks ultrafast still omits the field. xAI/other providers that pass unknown ids remain omitted. Flex is still not forced onto GPT-6.2.
- **Files (glue):** `xai-grok-sampling-types/src/types.rs` `service_tier_to_responses_api`; optional JSON patch in `provider.rs`. **Owned tests:** `codex_models.rs` Fast+ultrafast conversion; sampler test if lead lands the mapper.
- **Sketch:** Wire value is `service_tier: "ultrafast"`. Catalog already copies `service_tiers[]`. Picker already lists catalog tiers; do not auto-apply `default_service_tier` (codex-rs parity).
- **Tests:** `cargo test --locked -p xai-grok-sampling-types -- service_tier`; `cargo test --locked -p xai-grok-shell -- live_codex_catalog_can_withdraw`.
- **Swappable:** Shared mapper; default `None` for unknown strings stays the other-provider no-op.

### WI-3 — Optional `reasoning.mode` from catalog (default omit)

- **Acceptance:** When `CodexModelMetadata` (or live wire) has `reasoning_mode = "pro"`, Codex Responses JSON includes `"reasoning":{"mode":"pro", ...}`. Absent metadata omits `mode`. xAI/DeepSeek/Meta/Custom patchers never copy the field. Persistent mode still sets `effort: "disabled"` and must not send `mode: pro`.
- **Files:** `codex_model.rs` field (skip-unknown serde); `convert_model` in `codex_models.rs`; glue `patch_codex_responses_request` + `ResponsesRequestPolicy`.
- **Sketch:** Do not infer pro from Ultra or from slug `astra`.
- **Tests:** `cargo test --locked -p xai-grok-sampling-types -- codex_model`; sampler unit next to `ultra_uses_catalog_effort_but_max_does_not`.
- **Swappable:** `ResponsesRequestPolicy.reasoning_mode: Option<String>` default `None`.

### WI-4 — Preserve prefix when the user changes effort (configuration_update)

- **Acceptance:** On a Codex Responses session, changing reasoning effort mid-conversation keeps the original request-level `reasoning.effort` and appends an input item `{"type":"configuration_update","reasoning":{"effort":"<new>"}}` (exact key names as the 2026 compact/keep-prefix docs). First turn of a session is unchanged. Persistent-mode `disabled` remains a request-local rewrite, not a configuration_update. Compaction V2 still sends the active effort for the compact call as today.
- **Files (glue):** session sampling rebuild + `patch_codex_responses_request`. **Owned:** tests in sampler/shell Codex filters.
- **Sketch:** Store `original_reasoning_effort` on the Codex route snapshot when the first sample is sent. Later UI changes write configuration_update into `ConversationRequest.items` as a typed `BackendToolKind`/raw input replacement so replay is byte-stable.
- **Tests:** `cargo test --locked -p xai-grok-sampler --test test_actor -- codex` plus a new `codex_configuration_update_keeps_original_effort` test.
- **Swappable:** New optional `ConversationItem` / raw input type reused by any Responses dialect; adapters that do not know it must pass it through only if the dialect is Codex.

### WI-5 — Probe-then-maybe-send `prompt_cache_options` (do not 400 the default path)

- **Acceptance:** Default Codex requests remain implicit-only (today's headers + `prompt_cache_key`). A unit test serializes `prompt_cache_options` **only** when a profile/catalog flag is true. Flag defaults false. If enabled, send `"prompt_cache_options":{"mode":"implicit","ttl":"30m"}` (or `"12h"` from an explicit setting). Never send `prompt_cache_retention`. Never attach `prompt_cache_breakpoint` to `additional_tools`.
- **Files (glue):** `ConversationRequest` + `CreateResponse` mapping + Codex adapter. **Owned:** flag on `CodexModelMetadata` or `[features]` documented as restart-required.
- **Sketch:** ChatGPT Codex may reject this (public GPT-5.6+ API). Gate with a fixture 400 test: when the mock returns 400 `unknown parameter prompt_cache_options`, Open Grok retries once without the object (optional) **or** keeps the flag off. Prefer flag-off until a live probe against chatgpt.com succeeds.
- **Tests:** `cargo test --locked -p xai-grok-sampler --test test_actor -- prompt_cache`; negative test that Custom/DeepSeek/Meta still strip cache keys as today.
- **Swappable:** `ProviderProfile` or adapter hook `fn prompt_cache_options(&self) -> Option<Value>` default `None`. Only `CodexProvider` returns Some when flagged.

### WI-6 — Strip ChatGPT-rejected sampling fields if the Codex backend 400s

- **Acceptance:** If a mock Codex `/responses` 400s on `temperature` / `top_p` / `max_output_tokens`, `patch_codex_responses_request` removes them. If today's e2e/mocks already succeed with defaults, do **not** strip blindly — add a test that the fields are omitted **only** when `ResponsesRequestPolicy` says so, defaulting to current behavior.
- **Files (glue):** `patch_codex_responses_request`. SIWC list is for `api.openai.com`, not proof that `chatgpt.com/backend-api/codex` rejects them.
- **Tests:** `cargo test --locked -p xai-grok-sampler -- patch_codex`.
- **Swappable:** Codex-only sanitizer, same pattern as DeepSeek/Meta field removal.

### WI-7 — Usage: map cache-write tokens if the wire grows them

- **Acceptance:** `TokenUsage.cache_creation_prompt_tokens` stays 0 when the Responses usage object has no write field. If `input_tokens_details` gains `cache_write_tokens` / `cache_creation_tokens` (name as on the wire), map it for Codex without changing Anthropic Messages semantics.
- **Files (glue):** `conversation.rs` `TokenUsage` From impls / Responses usage mapping in `client.rs` `normalize_codex_remote_compaction_usage`.
- **Tests:** `cargo test --locked -p xai-grok-sampling-types -- cached_prompt`; compaction usage test already asserts `cached_tokens`.
- **Swappable:** shared `TokenUsage` fields; other providers remain 0.

### WI-8 — Regression lock for isolation (no behavior change)

- **Acceptance:** Existing tests still pass: Codex 401 refresh once; BYOK 401 no OAuth; logout `--codex` does not touch xAI; `ever_used_codex` monotonic; compact V2 does not fall back to unary; `x_search` absent; session headers present; `previous_response_id` absent on HTTP.
- **Files:** none if green; fix only regressions you introduced.
- **Tests:**
  ```sh
  cargo test --locked -p xai-grok-sampler --test test_actor -- codex
  cargo test --locked -p xai-grok-shell --test codex_auth_contract
  cargo test --locked -p xai-grok-shell --test codex_oauth_retry_e2e
  cargo test --locked -p xai-grok-sampling-types -- codex
  cargo test --locked -p xai-grok-shell --test auxiliary_provider_routing
  ```

### Explicitly out of this implementer's queue

- Hosted `tool_search` / `file_search` / `computer` / `code_interpreter` / `image_generation` / `programmatic_tool_calling`.
- HTTP `previous_response_id` / `conversation` id chaining.
- Public Agents API (`beta.agents`).
- Mixing Codex compact output into xAI history.
- Enabling Code Mode native custom tools on xAI/DeepSeek (they use `FunctionEnvelope`).

## 6. Shared-abstraction changes

Lead applies these; other providers get no-ops.

| Addition | Default for non-Codex | Why |
| --- | --- | --- |
| `service_tier_to_responses_api("ultrafast")` | `None` for unknown stays; add `"ultrafast"` arm | Shared enum; Fireworks/xAI keep existing Fast mapping |
| `ResponsesRequestPolicy.reasoning_mode: Option<String>` | `None` | Only `patch_codex_responses_request` writes `reasoning.mode` |
| `ConversationRequest` optional `prompt_cache_options: Option<Value>` **or** adapter method `prompt_cache_options()` | `None` / empty | DeepSeek/Meta/OpenAI-custom already strip `prompt_cache_key`/`retention`; they must also strip `prompt_cache_options` |
| Optional `ConversationItem` for `configuration_update` | Ignored by Chat Completions / Messages / Google; stripped by DeepSeek/Meta if unsupported | Prefix-preserving effort change is a Responses concept |
| Do **not** add `HostedTool::FileSearch` / `ToolSearch` to the OpenAI dialect used by Codex **and** DeepSeek/Meta until each provider's auth path is proven. A new variant would leak onto DeepSeek/Meta `HostedToolDialect::OpenAi`. | | |

`CreateResponse` mapping today sets `prompt_cache_retention: None`, `previous_response_id: None`, `store` filled to `false` in `apply_response_defaults`. Keep that.

## 7. Verification

Package-scoped only. Isolated home:

```sh
export OPENGROK_HOME=/tmp/opengrok-codex-parity-$$
mkdir -p "$OPENGROK_HOME"

cargo check --locked -p xai-grok-sampling-types
cargo check --locked -p xai-grok-sampler
cargo check --locked -p xai-grok-shell

cargo test --locked -p xai-grok-sampling-types -- codex
cargo test --locked -p xai-grok-sampler --test test_actor -- codex
cargo test --locked -p xai-grok-sampler -- prompt_cache
cargo test --locked -p xai-grok-shell --test codex_auth_contract
cargo test --locked -p xai-grok-shell --test codex_oauth_retry_e2e
cargo test --locked -p xai-grok-shell -- embedded_codex_fallback
```

If you touch Code Mode transport: `cargo test --locked -p xai-grok-code-mode` and `cargo test --locked -p xai-grok-shell -- codex_code_mode`.

Do not run workspace-wide `cargo test`. Do not `cargo fmt --all` if unrelated diffs exist; format owned files only.

Hermetic live turns still need ChatGPT OAuth; do not use xAI keys. CLI smokes (`--version`) do not prove Codex.

## 8. Out of scope

- Kimi / Fireworks / DeepSeek / Meta / other provider slices.
- Pager chrome except a new catalog-driven service-tier label if ultrafast appears.
- User-guide tutorials (link `26-codex-model-controls.md` if a setting is added).
- Porting `codex-code-mode-host` or V8 sandbox archives.
- WebSocket Responses transport.
- Changing `ever_used_codex` field name.
- Enabling experimental local context-management as a substitute for OpenAI `context_management`.

## 9. Handoff template

```markdown
### Slice Completion: slice-02-codex (OpenAI Codex)

1. **Owned Files Modified**:
   - `docs/agents/provider-parity/research/codex.md`
   - `docs/agents/provider-parity/guides/codex.md`
   - (implementation wave: list exact Rust paths)

2. **Target Build & Test Evidence**:
   - Command: `cargo check --locked -p xai-grok-sampling-types` (research wave: N/A, docs only)
   - Tests: focused filters listed in §7

3. **Shared File Integration / Glue Required** (if any):
   ```text
   // Lead: service_tier_to_responses_api("ultrafast")
   // Lead: ResponsesRequestPolicy.reasoning_mode
   // Lead: strip prompt_cache_options on DeepSeek/Meta/Custom
   // Do NOT register tool_search on HostedToolDialect::OpenAi
   ```

4. **Invariants Preserved**:
   - Codex OAuth isolated in `$OPENGROK_HOME/codex-auth.json`
   - Adapters credential-free
   - Opaque Codex history never replayed to xAI
   - No xAI AuthManager on Codex 401
   - Provider identity from model metadata
```
