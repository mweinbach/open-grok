# Wafer AI — implementation fix guide

**Slice:** `slice-08-wafer`  
**For:** a later implementation sub-agent that has not seen the research conversation.  
**Research:** [`../research/wafer.md`](../research/wafer.md)  
**This wave:** documentation only. Do not implement until a follow-up wave assigns disjoint Rust paths.

## 1. Mission

Make Open Grok’s Wafer AI route (`ModelProvider::Wafer`, Chat Completions at `https://pass.wafer.ai/v1`) consume the **live** `GET /v1/models` card instead of id heuristics: correct context windows and max output, per-model reasoning menus forwarded as `reasoning_effort`, catalog-driven vision, and optional trust for `us.pass.wafer.ai`. Keep Wafer credential-free in the sampler, API-key-only, hosted-tool-free, Code Mode unsupported, and xAI-export denied. Do **not** add Responses or Messages backends.

## 2. Invariants

Copy of the product invariants, plus Wafer-specific rules:

1. Provider identity comes from **model metadata**, never a slug or URL (`GLM-5.3` is also a Z AI id).
2. Three independent axes: `ApiBackend` × `ProviderProfile` × `AuthScheme`/`BearerResolver`.
3. Adapters in `xai-grok-sampler/src/provider.rs` stay **credential-free**.
4. Credentials, catalogs, caches, hosted tools, and opaque history **must not cross** providers.
5. Explicit model API key wins over built-in OAuth (Wafer has no OAuth; env `WAFER_API_KEY` wins over stored `wafer::api_key` for the request, and stored keys never leave trusted hosts).
6. `$OPENGROK_HOME` / `~/.opengrok` only — never `~/.grok`.
7. Plan-mode edit gating stays in the shell tool path, not only the permission manager.
8. Hooks fail open; they are not the security boundary.
9. Root `Cargo.toml` is generated; edit per-crate manifests only.
10. xAI-denying profiles close the monotonic export boundary (`ever_used_codex` field name is frozen).

Wafer-specific:

11. Chat Completions is the only enabled backend. Do not set `ProviderProfile::WAFER.backends.responses` or `messages`.
12. Do not send `x-grok-*`, Codex `prompt_cache_key`, `x-codex-turn-state`, `previous_response_id`, Z AI `thinking`, OpenRouter nested `reasoning`, or `Wafer-ZDR` (omit; default is already ZDR).
13. Do not send stored `wafer::api_key` to a host other than `pass.wafer.ai` (and `us.pass.wafer.ai` after work item 4).
14. Prompt caching is automatic: no `cache_control`. Keep the system+tools prefix stable.
15. Hosted tools stay off. Client function tools stay on. Code Mode stays `Unsupported`.
16. Live `/models` remains the id set. Do not replace it with a hardcoded allowlist.

## 3. Owned paths

Implementer may edit:

- `crates/codegen/xai-grok-shell/src/wafer_models.rs` (catalog parse, trusted hosts, tests)
- `crates/codegen/xai-grok-shell/src/agent/models/tests.rs` **only** if a Wafer-specific catalog-replace assertion must change windows (keep the test’s override-wins contract)
- `crates/codegen/xai-grok-sampler/src/provider.rs` — **`WaferProvider` impl + `wafer_sanitizes_internal_message_metadata_and_keeps_function_tools` only**. Do not restyle neighboring adapters.
- `crates/codegen/xai-grok-pager/docs/user-guide/11-custom-models.md` Wafer subsection (ids-only / no-Responses sentences) if the wave also owns user-guide truth-up; otherwise leave a note for the lead.

**Glue for the coordinating lead** (do not land without lead approval):

- `crates/codegen/xai-grok-sampling-types/src/types.rs` — `ReasoningEffort` (`xlow` token) if you cannot map `xlow` → `Low` locally
- `crates/codegen/xai-grok-shell/src/agent/config.rs` `ModelInfo` vision field + ACP `acceptsImages`
- `crates/codegen/xai-grok-shell/src/model_image_input.rs` — shared GLM-5 heuristic; do **not** weaken it for Z AI/Fireworks. Wafer must branch on catalog flags **before** calling `is_text_only_glm5_model` for `wafer:*` keys
- `crates/codegen/xai-grok-shell/src/session/acp_session.rs` `current_model_accepts_images` (today slug-only)
- `ProviderProfile::WAFER` backends — **do not change**
- Pager settings registry — no new keys required

## 4. Prerequisite reading (in order)

1. `docs/agents/provider-parity/_research-rubric.md`
2. `docs/agents/provider-parity/research/wafer.md`
3. `docs/provider-architecture.md` (Wafer row)
4. `docs/agents/providers.md` (Wafer AI section)
5. `crates/codegen/xai-grok-shell/src/wafer_models.rs`
6. `WaferProvider` in `crates/codegen/xai-grok-sampler/src/provider.rs`
7. `crates/codegen/xai-grok-shell/src/openrouter_models.rs` (`reasoning_efforts_from_wire`, live context window) — pattern to copy, not OpenRouter headers
8. `crates/codegen/xai-grok-shell/src/model_image_input.rs`
9. Public: https://docs.wafer.ai/serverless/models , https://docs.wafer.ai/serverless/chat-completions , https://docs.wafer.ai/serverless/usage

Re-fetch `GET https://pass.wafer.ai/v1/models` (no key required) before coding; the id set churns.

## 5. Work items

### 5.1 Parse live catalog windows and output caps (P0)

**Acceptance:** A wire card with `id: "GLM-5.3"`, `max_model_len: 1048576`, `wafer.max_output_tokens: 1048576` becomes `ModelEntry.info.context_window == 1_048_576` and `max_completion_tokens == Some(1048576)`. `Qwen3.8-27B` with `max_model_len: 262144` is 262_144, not 200_000. `MiniMax-M3.1-Flash` is 1_048_576, not 200_000. User `[model.wafer:GLM-5.3] context_window = 750000` still wins (existing replace test). Missing both window fields still falls back to today’s heuristic then 200_000.

**Files:** `wafer_models.rs`

**Sketch:**

```rust
struct WaferWireModel {
    id: String,
    #[serde(default)]
    max_model_len: Option<u64>,
    #[serde(default)]
    supports_vision: Option<bool>,
    #[serde(default)]
    wafer: Option<WaferCard>,
}
struct WaferCard {
    display_name: Option<String>,
    context_length: Option<u64>,
    max_output_tokens: Option<u64>,
    capabilities: Option<WaferCapabilities>,
}
```

Window: first `NonZeroU64` among `max_model_len`, `wafer.context_length`, `curated_context_window(id)`. Keep `curated_context_window` as last-resort only; do not add new frozen ids. `max_completion_tokens`: `u32::try_from(max_output_tokens)` when `> 0`. `name`: `display_name` if non-empty else id. Ignore unknown JSON (`#[serde(default)]` + extra fields).

**Tests:**

```sh
cargo test --locked -p xai-grok-shell --lib wafer_models
```

Replace `wire_catalog_uses_only_returned_ids_and_chat_completions`’s blanket `context_window == 200_000` with: unknown id + no `max_model_len` → 200_000; card with `max_model_len` → that value. Add `live_card_windows_and_output_caps_win_over_heuristics` using GLM-5.3 / Qwen / MiniMax shapes from research §3. Keep `curated_windows_match_published_wafer_lineup` **or** retarget it as fallback-only (document in the test name). Existing `config_models_survive_and_override_wafer_catalog_replace` must still pass.

**Swappable:** writes `ModelInfo.context_window` / `max_completion_tokens` / `name` — the same fields OpenRouter/Z AI already fill. No new `ConversationRequest` field.

### 5.2 Forward `reasoning_effort` from catalog + stop stripping it (P1)

**Acceptance:**

- Catalog card `reasoning_effort: {efforts: ["none","low","high","max"], default: "low"}` → `supports_reasoning_effort == true`, menu contains those four `ReasoningEffort` values, default either unset (`reasoning_effort_server_default = true`) **or** `Some(Low)`. Prefer **server default** (leave `reasoning_effort` unset, `reasoning_effort_server_default = true`) so Wafer can change defaults without a client cut.
- MiniMax card with `capabilities.reasoning: true` but **omitted** `reasoning_effort` object → **no** menu (`supports_reasoning_effort == false`); do not send `reasoning_effort`.
- `WaferProvider::sanitize_chat_request` **keeps** `reasoning_effort: Some(High)` and still clears `service_tier` and `message.model_id`.
- Unknown effort tokens (`xlow`) are skipped or mapped (see 5.2b); they must not drop the rest of the menu.
- Do not serialize `thinking` or nested `reasoning` for Wafer.

**Files:** `wafer_models.rs`, `provider.rs` (`WaferProvider` only)

**Sketch:**

Parse `wafer.capabilities.reasoning_effort.efforts` with `parse_canonical_effort_token`. Skip failures. Map `xlow` → `ReasoningEffort::Low` in the Wafer mapper (comment: Wafer-only alias until shared enum grows). If `efforts` is non-empty after parse, set `supports_reasoning_effort = true` and `reasoning_efforts` via the same `ReasoningEffortOption` helper other catalogs use (`default` flag on the matching token if it parsed).

```rust
// WaferProvider::sanitize_chat_request
request.service_tier = None;
for message in &mut request.messages {
    message.model_id = None;
}
// keep request.reasoning_effort
```

Update `wafer_sanitizes_internal_message_metadata_and_keeps_function_tools` to `assert_eq!(request.reasoning_effort, Some(ReasoningEffort::High))`.

**Tests:**

```sh
cargo test --locked -p xai-grok-shell --lib wafer_models
cargo test --locked -p xai-grok-sampler --lib wafer_sanitizes_internal_message_metadata_and_keeps_function_tools
cargo test --locked -p xai-grok-sampler --lib prompt_cache_and_event_policy_follow_provider_profile
```

Add a catalog test that GLM-5.3 exposes none/low/high/max and MiniMax does not. Add a sanitize test that `search_parameters` is unchanged (do not start sending xAI search objects).

**Swappable:** `ChatCompletionRequest.reasoning_effort` already serializes as `"reasoning_effort": "high"`, which is the documented Wafer Chat field. `ModelInfo.reasoning_efforts` is the shared menu.

**5.2b lead glue (optional):** add `ReasoningEffort::Xlow` + `FromStr` `"xlow"` if product wants it in the UI instead of folding to Low. Default no-op for other providers: they never emit the token.

**GLM-5.3 notice (optional P2):** if `id` matches `GLM-5.3` / `GLM-5.3-Flash`, set `ModelInfo.notice` that `none` may still spend hidden tokens; leave headroom in `max_tokens`. Only if a notice type already exists for this.

### 5.3 Catalog-driven vision (P1)

**Acceptance:** `GLM-5.3-Flash` with `supports_vision: true` → ACP `acceptsImages: true` and `model_accepts_images` true for that session. `GLM-5.3` with `vision: false` → false. `DeepSeek-V4-Flash-0731-Fast` with `vision: false` → false (today it would default true). Z AI `glm-5.2` remains text-only.

**Files (owned):** `wafer_models.rs` stores the flag on the entry if `ModelInfo` already has a place; **otherwise stop after recording `supports_vision` on a Wafer-private field and hand the glue snippet to the lead.**

**Preferred glue (lead):** add `ModelInfo.supports_image_input: Option<bool>` (`None` = existing slug heuristic). ACP meta and `current_model_accepts_images` use `Some(false/true)` when set. Default `None` for every other provider.

**Wafer-only workaround if glue slips:** in `model_image_input::model_accepts_images`, if the slug/key starts with `wafer:` or the wire id is looked up… **do not** special-case raw `GLM-5.3-Flash` globally (that would mark Z AI incorrectly). Catalog key `wafer:GLM-5.3-Flash` can be an allow exception **only** when paired with a live flag cache — messy. Prefer the `ModelInfo` field.

Until glue lands, still parse and unit-test the wire flag in `wafer_models.rs` so the next slice can plumb it.

**Tests:** `cargo test --locked -p xai-grok-shell --lib wafer_models` plus, if glue lands, `model_image_input` tests that `wafer:GLM-5.3-Flash` is **not** forced text-only when the catalog said vision.

**Swappable:** shared `ModelInfo` optional bool; other providers leave `None`.

### 5.4 Trust `us.pass.wafer.ai` for stored keys (P1)

**Acceptance:** `is_trusted_api_base_url("https://us.pass.wafer.ai/v1") == true`. `http://us.pass.wafer.ai/v1` false. `https://us.pass.wafer.ai.example/v1` false. `https://baa.example.wafer.ai/v1` false. `select_api_key` on the US HTTPS URL with a stored key returns the stored key.

**Files:** `wafer_models.rs`

**Sketch:**

```rust
url.scheme() == "https" && matches!(url.host_str(), Some("pass.wafer.ai" | "us.pass.wafer.ai"))
```

**Tests:** extend `trusted_hosts_are_provider_scoped` and `stored_keys_never_leave_owned_hosts`.

```sh
cargo test --locked -p xai-grok-shell --lib wafer_models
```

**Swappable:** host allowlist stays provider-local (same pattern as Meta/DeepSeek trusted hosts).

### 5.5 Do not enable Responses / Messages / Code Mode / hosted tools

**Acceptance:** `provider_adapter(Wafer).validate_backend(&ApiBackend::Responses).is_err()` still holds. `ProviderProfile::WAFER.code_mode_transport == Unsupported`. `hosted_tool_dialect` remains `None`. `native_web_search` remains false.

**Files:** none if 5.1–5.4 are done correctly. Regression:

```sh
cargo test --locked -p xai-grok-sampler --lib prompt_cache_and_event_policy_follow_provider_profile
cargo test --locked -p xai-grok-sampling-types --lib stream_tool_calls_request_flag_is_xai_responses_only
```

### 5.6 Cache / tools / compaction (no wire change)

**Acceptance:** A Chat Completions usage object `{prompt_tokens: 4508, prompt_tokens_details: {cached_tokens: 4352}, …}` still maps to `TokenUsage.cached_prompt_tokens == 4352` (already true via `From<Usage>`). No `cache_control` on Wafer requests. Compaction remains local.

**Files:** none required. If you add a Wafer request fixture in sampler tests, assert the JSON has no `cache_control` and no `prompt_cache_key`.

**Optional P2:** once 5.1 ships, set `max_completion_tokens` from the card so prepaid `402` estimates and GLM-5.3 hidden reasoning have a bounded `max_tokens` instead of Wafer’s 65k default.

## 6. Shared-abstraction changes

| Addition | Why | Default for other providers |
| --- | --- | --- |
| Optional `ModelInfo.supports_image_input: Option<bool>` | Wafer (and later OpenRouter) publish per-id vision; GLM slug heuristic is wrong for `wafer:GLM-5.3-Flash` and for non-vision DeepSeek-on-Wafer. | `None` → keep `model_image_input` behavior. |
| Optional `ReasoningEffort::Xlow` + `"xlow"` parse | DeepSeek-V4.1 on Wafer lists `xlow`. | Unused; `FromStr` already errors on unknown tokens. |
| Do **not** add `ConversationRequest` cache fields for Wafer | Vendor: automatic cache, `cache_control` ignored. | — |
| Do **not** add Responses dialect `Wafer` | Vendor: Chat is primary; Responses hides reasoning and strips images. | — |
| Do **not** add `thinking` on Wafer | That object is Z AI’s GLM gate. Wafer’s equivalent is `reasoning_effort`. | — |

If the lead declines the vision field, Wafer still must not call `is_text_only_glm5_model` for catalog keys that the live card marked `supports_vision: true`. Implement that as a Wafer-catalog lookup in ACP meta generation (`info.provider == Wafer && wafer_vision_flag`) without changing Z AI.

## 7. Verification

Isolated home. Package-scoped only:

```sh
export OPENGROK_HOME=/tmp/opengrok-wafer-parity
mkdir -p "$OPENGROK_HOME"

cargo check --locked -p xai-grok-shell
cargo check --locked -p xai-grok-sampler

cargo test --locked -p xai-grok-shell --lib wafer_models
cargo test --locked -p xai-grok-shell --lib config_models_survive_and_override_wafer_catalog_replace
cargo test --locked -p xai-grok-sampler --lib wafer_sanitizes_internal_message_metadata_and_keeps_function_tools
cargo test --locked -p xai-grok-sampler --lib prompt_cache_and_event_policy_follow_provider_profile
cargo test --locked -p xai-grok-sampling-types --lib
```

If image glue lands:

```sh
cargo test --locked -p xai-grok-shell --lib model_image_input
```

Do **not** run workspace-wide `cargo test` or `cargo build`. Do not format files you did not edit.

Live smoke (optional, needs `WAFER_API_KEY`): `GET /v1/models` then one streamed Chat Completions turn; confirm `usage.prompt_tokens_details.cached_tokens` on turn 2 and `delta.reasoning_content` on GLM-5.3 with `reasoning_effort: "low"`. Without a key, unauthenticated `GET https://pass.wafer.ai/v1/models` is enough to refresh the fixture ids.

## 8. Out of scope

- Other providers’ catalogs and adapters
- Enabling Wafer Responses / Messages / Code Mode / hosted web search
- Pager chrome beyond what `/login wafer` already does
- Sending `Wafer-ZDR`, `x-request-id` PHI, or BAA host trust
- Hardcoding a default coding model
- User-guide rewrites outside the Wafer subsection
- Root `Cargo.toml`

## 9. Handoff template

```markdown
### Slice Completion: slice-08-wafer (Wafer AI)

1. **Owned Files Modified**:
   - `crates/codegen/xai-grok-shell/src/wafer_models.rs`
   - `crates/codegen/xai-grok-sampler/src/provider.rs` (WaferProvider + one test)
   - (optional) `crates/codegen/xai-grok-shell/src/agent/models/tests.rs`

2. **Target Build & Test Evidence**:
   - Command: `cargo check --locked -p xai-grok-shell` (exit 0)
   - Command: `cargo check --locked -p xai-grok-sampler` (exit 0)
   - Tests: `cargo test --locked -p xai-grok-shell --lib wafer_models`
   - Tests: `cargo test --locked -p xai-grok-sampler --lib wafer_sanitizes_internal_message_metadata_and_keeps_function_tools`

3. **Shared File Integration / Glue Required** (if any):
   - `ModelInfo.supports_image_input: Option<bool>` + ACP/session image gate
   - optional `ReasoningEffort::Xlow`

4. **Invariants Preserved**:
   - Adapter remains credential-free
   - `wafer::api_key` / `WAFER_API_KEY` never sent off trusted hosts
   - Chat Completions only; Code Mode Unsupported; hosted tools none; xAI denied
   - No `x-grok-*`, Codex cache keys, or Z AI `thinking` on the Wafer wire
```
