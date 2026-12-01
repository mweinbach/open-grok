# Fireworks AI — implementation fix guide

For a later agent that has **not** seen the research chat. Read this file end-to-end, then [`../research/fireworks.md`](../research/fireworks.md). Research-only wave 0 produced these docs; this guide is the executable follow-up.

## 1. Mission

Make Open Grok’s Fireworks AI route (`ModelProvider::Fireworks`) match Fireworks’ **current serverless** Chat Completions contract: a curated catalog that still exists on Serverless, per-model vision and reasoning menus, sticky prompt-cache affinity, and a Priority vs Fast distinction that matches Fireworks docs — without enabling Responses/Messages, hosted tools, Code Mode, or any xAI/Codex credentials, headers, or opaque history.

## 2. Invariants

Copy of the product invariants, plus Fireworks-specific ones.

1. Provider identity comes from **model metadata**, never a slug or URL (`glm-5p3` is not a provider; Moonshot `kimi-k3` is not Fireworks).
2. Three independent axes: `ApiBackend` × `ProviderProfile` × `AuthScheme`/`BearerResolver`.
3. Adapters in `xai-grok-sampler/src/provider.rs` stay **credential-free**.
4. Credentials, catalogs, caches, hosted tools, and opaque history **must not cross** providers. Fireworks key scope is `fireworks::api_key` only.
5. Explicit model API key / `FIREWORKS_API_KEY` wins over stored UI key; stored UI key is sent only to `https://api.fireworks.ai`.
6. `$OPENGROK_HOME` / `~/.opengrok` only — never `~/.grok`.
7. Plan-mode edit gating stays in the shell tool path, not only the permission manager.
8. Hooks fail open; they are not the security boundary.
9. Root `Cargo.toml` is generated; edit per-crate manifests only.
10. xAI-denying profiles close the monotonic export boundary (`ever_used_codex` field name is frozen). Fireworks is denied.
11. **Curated list is closed:** live `GET {base}/models` may enrich context (and, if you add it, vision/tools flags) but **cannot add or remove** picker rows.
12. Keep `ApiBackend::ChatCompletions` as the only Fireworks backend in this slice unless the coordinating lead has already landed a Fireworks Responses dialect. Do not set `hosted_tool_dialect` or `native_web_search` on Chat Completions.
13. Code Mode stays `Unsupported`.
14. Do not send `x-grok-*`, Codex `session-id`/`thread-id`, or `x-codex-*` to Fireworks. Affinity header is `x-session-affinity` only.
15. Fireworks Chat rejects extra message fields (`model_id`) with 400 — keep stripping them.
16. Do not send both `thinking` and `reasoning_effort` on the same Chat Completions request.
17. Preserve concurrent work: `git status` before/after; format and stage only owned paths.

## 3. Owned paths

**This slice may edit:**

- `crates/codegen/xai-grok-shell/src/fireworks_models.rs` (catalog, trusted host, live enrich, tests)
- Fireworks objects inside `crates/codegen/xai-grok-models/default_models.json` (the six `provider: fireworks` entries only)
- Fireworks-only tests in `crates/codegen/xai-grok-shell/src/agent/config.rs` that assert the embedded Fireworks partition (`embedded_fireworks_models_are_curated_chat_only_...` and slug tables)
- Fireworks-only tests in `crates/codegen/xai-grok-shell/src/model_image_input.rs` **if** you extend the matcher for Fireworks text-only slugs (prefer putting `accepts_images` on `CuratedFireworksModel` and threading it through `curated_model_entry` so `model_image_input` stays GLM-generic)

**Glue for the coordinating lead (do not land in a Fireworks-only PR unless the lead assigns it):**

- `crates/codegen/xai-grok-sampler/src/provider.rs` — `FireworksProvider` methods, `normalize_fireworks_schema` (already Fireworks-local functions in a shared file)
- `crates/codegen/xai-grok-sampler/src/client.rs` — `apply_defaults` Fireworks reasoning restore, `FIREWORKS_MAX_CONCURRENT_REQUESTS`
- `crates/codegen/xai-grok-sampling-types/src/types.rs` — `ProviderProfile::FIREWORKS`, `ChatCompletionRequest.prompt_cache_key`, `PromptTokensDetails` null
- `crates/codegen/xai-grok-sampling-types/src/conversation.rs` — Chat Completions `user` / `prompt_cache_key` mapping; `ApiBackend::forwards_prompt_cache_key`
- Pager Fireworks mutation/rebind (`app/effects/mod.rs`, `dispatch/task_result.rs`, `settings/defs.rs`) — already implemented; no new UI chrome in this slice
- User-guide `crates/codegen/xai-grok-pager/docs/user-guide/05-configuration.md` Fireworks paragraph
- `docs/agents/providers.md` / `docs/provider-architecture.md` catalog sentences

Propose glue diffs in the handoff; do not edit those files unless the lead’s implementation wave assigns them to you.

## 4. Prerequisite reading (in order)

1. `docs/agents/provider-parity/_research-rubric.md`
2. `docs/agents/provider-parity/research/fireworks.md` (this slice’s audit)
3. `docs/provider-architecture.md` (three axes)
4. `docs/agents/providers.md` (Fireworks isolation table)
5. `.agents/skills/change-open-grok-provider/SKILL.md`
6. `crates/codegen/xai-grok-shell/src/fireworks_models.rs`
7. `FireworksProvider` + `normalize_fireworks_schema` in `crates/codegen/xai-grok-sampler/src/provider.rs`
8. `SamplingClient::apply_defaults` Fireworks branch in `crates/codegen/xai-grok-sampler/src/client.rs`
9. Fireworks public pages (verify again; they move):  
   [Prompt caching](https://docs.fireworks.ai/guides/prompt-caching) · [Create Chat Completion](https://docs.fireworks.ai/api-reference/post-chatcompletions) · [Serverless modes](https://docs.fireworks.ai/serverless/serverless-modes) · [GLM 5.3](https://fireworks.ai/models/fireworks/glm-5p3) · [Kimi K3](https://fireworks.ai/models/fireworks/kimi-k3)

## 5. Work items

### WI-1 — Replace serverless-dead curated models (P0)

**Acceptance:** The Fireworks picker contains only Serverless-supported ids. After a simulated `/models` response that lists extra uncurated models, the catalog length equals `CURATED_FIREWORKS_MODELS.len()` and does not include `glm-5p2` / `kimi-k2p7-code` / `deepseek-v4-pro` unless you deliberately keep them as documented on-demand-only rows (default: **drop**). GLM 5.3 and GLM 5.3 Fast are present with slugs `accounts/fireworks/models/glm-5p3` and `accounts/fireworks/routers/glm-5p3-fast`. `fireworks:kimi-k3` and `fireworks:kimi-k3-fast` remain. Moonshot catalog key `kimi-k3` is still `ModelProvider::Kimi`.

**Files:** `fireworks_models.rs` (`CURATED_FIREWORKS_MODELS`, tests `curated_entries_*`, `fast_variants_*`, `wire_metadata_enriches_but_cannot_add_models`); matching objects in `default_models.json`; `agent/config.rs` embedded Fireworks table test.

**Sketch:**

```rust
// fireworks_models.rs — illustrative; confirm slugs on fireworks.ai before landing
CuratedFireworksModel {
    key: "glm-5.3",
    slug: "accounts/fireworks/models/glm-5p3",
    name: "GLM 5.3",
    description: "Zhipu's GLM 5.3 frontier model on Fireworks AI",
    fallback_context_window: 1_040_000,
    accepts_images: false,
    // plus reasoning menu fields — see WI-3
},
CuratedFireworksModel {
    key: "glm-5.3-fast",
    slug: "accounts/fireworks/routers/glm-5p3-fast",
    ...
},
```

Keep `catalog_from_wire` projecting **only** curated keys; match enrich by `curated.slug == wire.id`.

**Tests:**

```sh
cargo test --locked -p xai-grok-shell -- fireworks_models
cargo test --locked -p xai-grok-shell -- embedded_fireworks_models_are_curated
```

**Swappable:** Catalog rows stay `provider = Fireworks`, `api_backend = ChatCompletions`, `tool_mode = Direct`. No slug-based provider inference.

### WI-2 — Per-row vision flag (P1)

**Acceptance:** `acp_accepts_images("glm-5.3", "accounts/fireworks/models/glm-5p3") == false`. Kimi K3 / K3 Fast remain `true`. If any DeepSeek Fireworks row is kept, it is `false`. Image `read_file` on GLM 5.3 returns `TEXT_ONLY_MODEL_IMAGE_ERROR`.

**Files:** Prefer `CuratedFireworksModel.accepts_images` → `ModelInfo` / ACP meta via existing `acp_accepts_images` **or** an explicit `info` field if one exists. If ACP meta is derived only from `model_image_input::model_accepts_images`, extend that matcher with `glm-5p3` (already covered by GLM-5.x) and Fireworks `deepseek-v4-pro` **only if kept**.

**Tests:** extend `fast_variants_use_distinct_fireworks_router_paths_with_priority_tier` (rename) and `model_image_input` tests.

**Swappable:** Capability lives on the catalog row, not `if model.contains("fireworks")`.

### WI-3 — Per-model reasoning menus (P1)

**Acceptance:**

- GLM 5.3 row exposes a menu that matches the vendor map you re-fetch on `docs.fireworks.ai/api-reference/post-chatcompletions` (as of 2026-11-30, GLM **5.2** is none/high/max with omit=Max; confirm 5.3 — do not guess). Until confirmed, offer `none`, `high`, `max` and default `high` or `max`, **not** `medium`.
- Kimi K3 / K3 Fast offer `none`, `low`, `high`, `max` (omit `medium` — vendor silently promotes it to `high`). Default `high` or `max` (vendor omit default is Max).
- Wire still sends string `reasoning_effort` (not `thinking`) on Chat Completions when `SamplerConfig.reasoning_effort` is set.
- `SamplingClient::apply_defaults` for Fireworks still restores effort after sanitize. A model **without** `supports_reasoning_effort` still sends no effort (`fireworks_reasoning_requires_explicit_model_support`).

**Files:** `fireworks_reasoning_efforts()` becomes per-row; `curated_model_entry`; client tests.

**Sketch (wire):** `{"model":"accounts/fireworks/models/kimi-k3","reasoning_effort":"high",...}`  
Never: `{"thinking":{"type":"enabled"},"reasoning_effort":"high"}`.

**Tests:**

```sh
cargo test --locked -p xai-grok-sampler -- fireworks_reasoning_requires_explicit_model_support
cargo test --locked -p xai-grok-sampler -- fireworks_forwards_standard_sampling_parameters_unchanged
cargo test --locked -p xai-grok-shell -- fireworks_models
```

Add a client test: Fireworks config with `ReasoningEffort::Max` serializes `"max"`; `None` config + request High still drops (existing invariant) **or** change restore to honor request-level effort when config is unset *only if* catalog supports it — if you change this, update `fireworks_reasoning_requires_explicit_model_support` and document why (prefer: sampler config is the source of truth, catalog drives the UI which fills config).

**Swappable:** Use existing `ReasoningEffort` / `ReasoningEffortOption` on `ModelInfo`. No Fireworks-only effort enum.

### WI-4 — Priority vs Fast labeling (P1)

**Acceptance:** Fireworks non-router rows advertise a service tier whose **name** is `Priority` (or “Priority processing”), id still `"priority"` if you keep the shared constant. Fast **throughput** is only the `*-fast` catalog slugs, not this toggle. Selecting Priority on `glm-5.3` sends `"service_tier":"priority"` and does **not** change `model`. Selecting `glm-5.3-fast` sends model `accounts/fireworks/routers/glm-5p3-fast` and should **omit** `service_tier` unless product explicitly stacks them (default: omit on Fast routers).

**Files:** `curated_model_entry` `service_tiers`; tests asserting `is_fast()` — **warning:** `ModelServiceTier::is_fast()` is true for id `"priority"`. If the UI treats `is_fast()` as “Fast router”, you have the current bug. Coordinating lead may need a provider-aware label. Fireworks-only workaround: do **not** attach a `service_tiers` vec to Fast router rows; attach `{id:"priority", name:"Priority", ...}` only to standard slugs.

**Tests:** `curated_entries_are_chat_only_with_provider_owned_credentials` currently expects every entry `service_tiers[0].is_fast()`. Update it.

**Swappable:** Keep wire value `"priority"` (Fireworks and Codex Fast both use that token). Do not invent `"fast"` as `service_tier` — Fireworks Fast is a model id.

### WI-5 — Session affinity / prompt cache key (P1) — **glue + Fireworks adapter**

**Acceptance:** A Fireworks Chat Completions request for session `S` includes **at least one** of:

- header `x-session-affinity: S` (and fork override `cache_affinity_id` when set), or
- body `"prompt_cache_key":"S"`

and includes **neither** `x-grok-*` nor Codex `session-id`/`thread-id`. `user` stays unset unless you are not sending the other two (do not set all three).

**Fireworks-owned sketch** (no shared Chat field required):

```rust
// FireworksProvider
fn apply_session_affinity_headers(
    &self,
    builder: RequestBuilder,
    session_id: Option<&str>,
) -> RequestBuilder {
    match session_id.filter(|s| !s.is_empty()) {
        Some(id) => builder.header("x-session-affinity", id),
        None => builder,
    }
}

fn prompt_cache_key(&self, session_id: Option<&str>) -> Option<String> {
    // Only if Chat Completions mapping actually serializes this field.
    None
}
```

`apply_request_headers` already calls `apply_session_affinity_headers` with `cache_affinity_id.unwrap_or(session_id)` — implementing the method is enough for the header.

**Shared glue (lead):** add `prompt_cache_key: Option<String>` to `ChatCompletionRequest`, map it in `From<ConversationRequest>`, set `ApiBackend::ChatCompletions.forwards_prompt_cache_key() == true` **only if every Chat provider may send it**. Safer: keep `forwards_prompt_cache_key` Responses-only and let Fireworks send the **header** so Kimi/Wafer/etc. do not start emitting a field their vendors reject.

**Tests:** extend `prompt_cache_and_event_policy_follow_provider_profile` — Fireworks header path needs an HTTP test (sampler `test_actor` or `client.rs`) that captures `x-session-affinity`. Assert xAI/Kimi still have no such header.

```sh
cargo test --locked -p xai-grok-sampler -- prompt_cache_and_event_policy_follow_provider_profile
cargo test --locked -p xai-grok-sampler --test test_actor
```

**Swappable:** Use existing `ProviderAdapter::apply_session_affinity_headers` / `ProviderRequestHeaders.cache_affinity_id`. Default remains no-op for other Chat providers.

### WI-6 — Cache telemetry null-safety (P1) — **glue**

**Acceptance:** A Chat Completions final chunk with `"usage":{"prompt_tokens":100,"completion_tokens":1,"total_tokens":101,"prompt_tokens_details":{"cached_tokens":null}}` deserializes; `TokenUsage.cached_prompt_tokens == 0`. A chunk with `"cached_tokens":40` maps to 40.

**Files (lead):** `PromptTokensDetails` in `types.rs` — `#[serde(deserialize_with = "deserialize_null_default")]` or `Option<u32>` folded in `From<Usage>`.

Optional Fireworks follow-up: if body details are missing, read header `fireworks-cached-prompt-tokens` in `handle_response` / stream metadata. Do not require this for WI-6.

**Tests:** `cargo test --locked -p xai-grok-sampling-types -- TokenUsage` plus a chat stream unit test with null `cached_tokens`.

**Swappable:** Shared `TokenUsage`; no Fireworks-only usage struct.

### WI-7 — Keep sanitizers; do not regress 400s

**Acceptance:** Replayed assistant messages still have no `model_id` on the wire. Annotation-only tool parameter nodes still expand to the 7-type `anyOf`. Temperature/top_p still forwarded. `service_tier` still forwarded when set.

**Files:** existing `FireworksProvider::sanitize_chat_request` — do not remove schema normalization or `model_id` stripping when adding affinity/reasoning.

**Tests:**

```sh
cargo test --locked -p xai-grok-sampler -- fireworks_strips_internal_model_id_from_replayed_messages
cargo test --locked -p xai-grok-sampler -- fireworks_expands_annotation_only_tool_schemas
cargo test --locked -p xai-grok-sampler -- fireworks_forwards_standard_sampling_parameters_unchanged
```

Note: `fireworks_forwards_standard_sampling_parameters_unchanged` currently asserts `reasoning_effort == None` **after sanitize**. That remains true; wire restore is in `apply_defaults`. If you move restore into the adapter, update this test.

**Swappable:** Sanitization stays on `ProviderAdapter::sanitize_chat_request`.

### WI-8 — Out of this slice (do not implement unless lead expands scope)

- Fireworks Responses backend, hosted `web_search` / MCP / python
- Anthropic Messages / `defer_loading`
- Code Mode
- `allowed_tools` tool_choice variant
- Flex / Ultra-fast / Spot / `kimi-k3-us` catalog rows (P2)
- Enabling `store` / `previous_response_id`

## 6. Shared-abstraction changes

Describe these to the coordinating lead; default other providers to no-op.

| Addition | Why | Default for others |
| --- | --- | --- |
| `ProviderAdapter::apply_session_affinity_headers` already exists | Fireworks should override to set `x-session-affinity` | Current no-op |
| Optional `ChatCompletionRequest.prompt_cache_key` + Chat `From<ConversationRequest>` | Fireworks documents body `prompt_cache_key` as preferred | Skip-serialize `None`; **do not** flip `forwards_prompt_cache_key()` globally unless every Chat vendor accepts the field |
| `PromptTokensDetails.cached_tokens` null-safe | Fireworks OpenAPI `integer \| null` | Safe for all Chat providers |
| Per-catalog `accepts_images` / per-row `reasoning_efforts` | Already on `ModelInfo`; Fireworks should stop using one global menu | Other providers unchanged |
| Do **not** add `ProviderProfile.native_web_search = true` | Fireworks Chat has no hosted search | — |
| Do **not** add `ResponsesDialect::Fireworks` in this slice | Hosted tools are a later wave | — |

If Chat Completions `prompt_cache_key` is rejected by Kimi/Wafer/etc., **only** the Fireworks header path should ship.

## 7. Verification

Isolated home. Package-scoped. No workspace-wide `cargo test`.

```sh
export OPENGROK_HOME=/tmp/opengrok-fireworks-parity
mkdir -p "$OPENGROK_HOME"

cargo check --locked -p xai-grok-shell -p xai-grok-sampler -p xai-grok-sampling-types

cargo test --locked -p xai-grok-shell -- fireworks_models
cargo test --locked -p xai-grok-shell -- embedded_fireworks_models_are_curated
cargo test --locked -p xai-grok-shell -- model_image_input
cargo test --locked -p xai-grok-sampler -- fireworks_
cargo test --locked -p xai-grok-sampler -- prompt_cache_and_event_policy_follow_provider_profile
cargo test --locked -p xai-grok-sampling-types -- prompt_cache_key_reaches_the_wire
```

If you touch pager copy only, skip pager e2e. If you touch `default_models.json`, re-run the embedded Fireworks config test.

Live `/models` smoke (optional, needs `FIREWORKS_API_KEY`, do not commit the key):

```sh
curl -sS -H "Authorization: Bearer $FIREWORKS_API_KEY" \
  https://api.fireworks.ai/inference/v1/models | head
```

Confirm curated slugs exist and `glm-5p2` / `kimi-k2p7-code` serverless behavior matches the model pages before dropping them.

## 8. Out of scope

- Other providers’ catalogs, Codex OAuth, xAI `x-grok-*`, Kimi Platform vs Code keys
- Enabling Fireworks Responses or Messages
- Code Mode / nested `tools.*`
- Image/video generation routing
- UI redesign beyond catalog labels required by WI-4
- User-guide prose unless the lead assigns `05-configuration.md`
- Changing `FIREWORKS_MAX_CONCURRENT_REQUESTS` without rate-limit evidence

## 9. Handoff template

Fill this when the implementation slice is done (from `.agents/skills/coordinate-agent-teamwork/SKILL.md`):

```markdown
### Slice Completion: slice-05-fireworks (Fireworks AI)

1. **Owned Files Modified**:
   - `crates/codegen/xai-grok-shell/src/fireworks_models.rs`
   - `crates/codegen/xai-grok-models/default_models.json` (Fireworks entries)
   - …

2. **Target Build & Test Evidence**:
   - Command: `cargo check --locked -p xai-grok-shell -p xai-grok-sampler` (exit 0)
   - Tests: `cargo test --locked -p xai-grok-shell -- fireworks_models` …
   - OPENGROK_HOME: `/tmp/opengrok-fireworks-parity`

3. **Shared File Integration / Glue Required** (if any):
   ```rust
   // FireworksProvider::apply_session_affinity_headers → x-session-affinity
   // PromptTokensDetails null-safe cached_tokens
   // Do not set native_web_search or Responses on FIREWORKS
   ```

4. **Invariants Preserved**:
   - Adapter credential-free
   - `fireworks::api_key` host-scoped to api.fireworks.ai
   - No `x-grok-*` on Fireworks requests
   - Curated catalog still closed under live `/models`
   - `kimi-k3` Moonshot key not overwritten by `fireworks:kimi-k3`
   - xAI export boundary still denied
   - Code Mode still Unsupported
```
