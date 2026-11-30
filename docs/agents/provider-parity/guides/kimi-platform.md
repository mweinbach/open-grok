# Kimi Platform (Moonshot) — implementation fix guide

**Slice:** `slice-03-kimi-plat`  
**Consumes:** [`../research/kimi-platform.md`](../research/kimi-platform.md)  
**Wave:** later implementation (this file is the spec). **No Rust in the research wave.**

This guide is only for **Kimi Platform / Moonshot** (`api.moonshot.ai` / `api.moonshot.cn`, `kimi::api_key`, `MOONSHOT_API_KEY`, catalog `kimi-k3` / `kimi-k3.1-pro` / `kimi-k3.1-pro-highspeed`).  
If a task mentions `api.kimi.com/coding/v1`, `kimi_code::api_key`, `k3`, `k3-256k`, or `kimi-for-coding*`, **stop** — that is the Kimi Code slice.

---

## 1. Mission

Bring Open Grok’s Moonshot Platform route up to the 2026 Kimi API contract **without breaking Platform/Code isolation**: ship the current flagship models with the real K3 `low|high|max` effort menu, send implicit cache TTL (`prompt_cache_options`) and report cache writes, keep Chat Completions + client function tools as the wire, and leave Responses/Messages/Code Mode off unless the coordinating lead opens those backends. Do not copy Codex cache headers, xAI `x-grok-*`, or Code membership credentials.

---

## 2. Invariants

Copy of the product invariants, plus Platform-specific rules:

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

**Platform-specific**

11. `ModelProvider::Kimi` is shared with Code; **service** identity is `KimiApiEndpoint::Platform`. Keys: stored `kimi::api_key`, env `MOONSHOT_API_KEY`. Never read or write `kimi_code::api_key`.
12. Trusted Platform hosts: `https://api.moonshot.ai` and `https://api.moonshot.cn` (HTTPS). Stored Platform keys are not sent elsewhere. `https://api.kimi.com/coding/v1` is **Code**.
13. Platform model ids: `kimi-k3`, `kimi-k3.1-pro`, `kimi-k3.1-pro-highspeed`. Code ids: `k3`, `k3-256k`, `kimi-for-coding*`. `is_code_model_slug("kimi-k3")` must stay **false**.
14. K3 Chat Completions: do **not** send `temperature`, `top_p`, `n`, penalties, or `thinking` (HTTP 400). `reasoning_effort` is `low|high|max` (default `max`).
15. Do **not** send `prompt_cache_key`, `prompt_cache_breakpoint`, `X-Msh-Context-Cache`, or `role=cache` on K3. Cache is implicit prefix + optional `prompt_cache_options`.
16. Do **not** send `x-grok-*`, Codex session/turn-state headers, or another provider’s opaque history.
17. Do **not** enable Code Mode on this profile (`Unsupported`; Chat Completions fails closed).
18. Formula `encrypted_output` (if you add official tools) is org-local opaque text — never export to xAI/Codex.
19. `platform.kimi.ai` vs `platform.kimi.com` API keys are **not** interchangeable; default base URL stays `https://api.moonshot.ai/v1`; CN users override the Platform base URL, not the Code URL.

---

## 3. Owned paths

### This slice may edit (implementation wave)

- `crates/codegen/xai-grok-shell/src/kimi_models.rs` — **Platform conversion, trusted-host tests, K3 family metadata.** Code-endpoint branches in the same file are owned by the Code slice; do not retune Code slugs or `KIMI_CODE_*` constants.
- `crates/codegen/xai-grok-shell/src/auth/storage.rs` — only if a Platform-only comment/test is required; do not change `kimi_code::api_key`.
- `crates/codegen/xai-grok-sampler/src/provider.rs` — `KimiProvider` methods only (keep Code-compatible sanitization: stripping temp/top_p is correct for **both** K3 Platform and the coding lane).
- `crates/codegen/xai-grok-sampler/tests/test_actor.rs` — additional **Platform** Chat Completions cases (`kimi-k3` / `kimi-k3.1-pro`).
- `crates/codegen/xai-grok-shell/src/agent/config.rs` tests that already mention `kimi-k3` / Platform partition — extend, do not drop Code partition tests.
- `crates/codegen/xai-grok-pager/src/settings/defs.rs` — Platform setting **copy** (`kimi_api_key`, platform enum description) only.

### Glue for the coordinating lead (do not land without the lead)

| Shared file | Exact glue needed |
| --- | --- |
| `crates/codegen/xai-grok-models/default_models.json` | Insert/update **Platform** rows only (see work item 1). Code rows stay untouched. |
| `crates/codegen/xai-grok-sampling-types/src/types.rs` | `PromptTokensDetails.cache_write_tokens`; optional `ChatContentBlock::VideoUrl`; optional `ChatCompletionRequest.prompt_cache_options` |
| `crates/codegen/xai-grok-sampling-types/src/conversation.rs` | Optional `ConversationRequest` cache-TTL field; `TokenUsage::from(Usage)` mapping; Chat conversion of `prompt_cache_options` |
| `crates/codegen/xai-grok-sampling-types/src/types.rs` `ProviderProfile::KIMI` | **Do not** flip `responses` / `messages` / `native_web_search` / Code Mode in this slice unless the lead schedules a backend expansion |
| `crates/codegen/xai-grok-shell/src/agent/config.rs` `merge_remote_provider_partition` | Optional family-prefix donor for Platform K3 efforts (must not match Code `k3`) |
| `crates/codegen/xai-grok-tools` + `tools/config.rs` | Formula web-search client tool / new `WebSearchSource` — tools owner + lead |
| Pager login/settings besides copy | Lead if new settings keys are required |

---

## 4. Prerequisite reading (in order)

1. [`../_research-rubric.md`](../_research-rubric.md)
2. [`../research/kimi-platform.md`](../research/kimi-platform.md) — this slice’s gap analysis
3. [`../../providers.md`](../../providers.md) and [`../../../provider-architecture.md`](../../../provider-architecture.md)
4. [`.agents/skills/change-open-grok-provider/SKILL.md`](../../../../.agents/skills/change-open-grok-provider/SKILL.md)
5. `crates/codegen/xai-grok-sampling-types/src/types.rs` — `ProviderProfile::KIMI`, `ChatCompletionRequest`, `PromptTokensDetails`
6. `crates/codegen/xai-grok-sampler/src/provider.rs` — `KimiProvider`
7. `crates/codegen/xai-grok-shell/src/kimi_models.rs` — endpoints, conversion, tests
8. `crates/codegen/xai-grok-shell/src/auth/storage.rs` — `kimi_api_key_scope`
9. `https://platform.kimi.ai/docs/api/models-overview`, `https://platform.kimi.ai/docs/guide/context-caching`, `https://platform.kimi.ai/docs/models` (verify; `platform.moonshot.ai/docs` redirects here)
10. Neighbor **non-goals:** [`../research/kimi-code.md`](../research/kimi-code.md) if present — read only to avoid overlap

---

## 5. Work items

### 1. Embed current Platform models and K3 effort menu

**Acceptance**

- With `kimi_endpoint = platform` and no live catalog, the picker contains `kimi-k3`, `kimi-k3.1-pro`, and `kimi-k3.1-pro-highspeed`.
- It does **not** contain `k3`, `k3-256k`, or `kimi-for-coding*`.
- Each Platform K3 row: `provider=kimi`, `api_backend=chat_completions`, `base_url=https://api.moonshot.ai/v1`, `env_key=MOONSHOT_API_KEY`, `context_window=1048576`, `tool_mode=direct`, reasoning menu `low|high|max` with **max default**, `supports_reasoning_effort=true`.
- `is_code_model_slug` remains false for all three Platform ids.

**Files**

- `crates/codegen/xai-grok-models/default_models.json` (lead coordinates vs Code slice)
- `crates/codegen/xai-grok-shell/src/agent/config.rs` tests (`embedded_kimi_model_uses_chat_and_provider_owned_credentials` — extend expected keys)

**Sketch (Platform rows to add/replace)**

```json
{
  "model": "kimi-k3.1-pro",
  "name": "Kimi K3.1 Pro",
  "description": "Moonshot flagship (1M context, vision, thinking always on)",
  "base_url": "https://api.moonshot.ai/v1",
  "context_window": 1048576,
  "api_backend": "chat_completions",
  "provider": "kimi",
  "env_key": "MOONSHOT_API_KEY",
  "tool_mode": "direct",
  "supported_in_api": true,
  "reasoning_efforts": [
    { "value": "low", "description": "Faster K3 reasoning" },
    { "value": "high", "description": "Balanced K3 reasoning" },
    { "value": "max", "description": "Maximum K3 reasoning", "default": true }
  ]
}
```

Same shape for `kimi-k3.1-pro-highspeed` and an updated `kimi-k3` menu (today it is max-only).

**Tests**

```sh
cargo test --locked -p xai-grok-shell -- embedded_kimi_model_uses_chat_and_provider_owned_credentials
cargo test --locked -p xai-grok-shell -- embedded_kimi_code_catalog_is_selected_as_one_isolated_partition
```

**Swappable**

Catalog metadata only. Still `ModelProvider::Kimi` + Chat Completions. No new profile flags.

---

### 2. Live `/models` conversion: vision flags, K3 family efforts, 1M fallback

**Acceptance**

- `KimiWireModel` deserializes `supports_image_in` and `supports_video_in`.
- For Platform conversion (`KimiApiEndpoint::Platform`):
  - ids `kimi-k3`, `kimi-k3.1-pro`, `kimi-k3.1-pro-highspeed` (and prefix `kimi-k3.1-pro`) get the curated `low|high|max` menu even though `supports_reasoning` means “thinks”, not “effort API”.
  - Missing `context_length` uses **1_048_576** for that family, not 256_000.
  - Positive `context_length` still wins.
- Code conversion path **unchanged** (Code slice).
- Donor merge: a live `kimi-k3.1-pro` without a same-key embedded donor still gets the family menu (implement in `convert_model` so `merge_remote_provider_partition` exact-key donor is not required).
- xAI prefetch still cannot inject Kimi rows.

**Files**

- `crates/codegen/xai-grok-shell/src/kimi_models.rs` (`KimiWireModel`, `convert_model`, tests)

**Sketch**

```rust
fn platform_k3_family(id: &str) -> bool {
    matches!(id, "kimi-k3" | "kimi-k3.1-pro" | "kimi-k3.1-pro-highspeed")
        || id.starts_with("kimi-k3.1-pro")
}

// in convert_model, after filling ModelInfo::fallback:
if self.endpoint == KimiApiEndpoint::Platform && platform_k3_family(id) {
    info.supports_reasoning_effort = true;
    info.reasoning_efforts = k3_platform_effort_menu(); // low, high, max(default)
    info.reasoning_effort = Some(ReasoningEffort::Max);
    if wire.context_length.is_none() {
        info.context_window = NonZeroU64::new(1_048_576).unwrap();
    }
}
```

Do **not** use `is_code_model_slug` in reverse (Code `k3` is not Platform).

**Tests**

```sh
cargo test --locked -p xai-grok-shell -- model_conversion_is_chat_only
cargo test --locked -p xai-grok-shell -- model_query_uses_bearer_auth
# add: platform_k3_family_gets_effort_menu_and_1m_fallback
# add: live_kimi_k31_pro_does_not_inherit_code_slugs
```

**Swappable**

Family table lives next to the Platform endpoint, not as a slug→provider map in the sampler.

---

### 3. Keep K3 sanitization; strip `model_id`; never send `thinking`

**Acceptance**

- `KimiProvider::sanitize_chat_request` still nulls `temperature`, `top_p`, `frequency_penalty`, `presence_penalty`, `service_tier`.
- Also nulls per-message `model_id` (Fireworks-style; extra fields have 400’d other OpenAI-compat hosts).
- Does **not** set `thinking` (K3 400s it). Z AI stays the only adapter that injects `thinking`.
- `reasoning_effort` is left intact for the sampler to send `low|high|max`.
- Wire test for `kimi-k3.1-pro` plus existing `kimi-k3`.

**Files**

- `crates/codegen/xai-grok-sampler/src/provider.rs`
- `crates/codegen/xai-grok-sampler/tests/test_actor.rs`

**Tests**

```sh
cargo test --locked -p xai-grok-sampler -- kimi_omits_sampling_parameters_owned_by_the_model
cargo test --locked -p xai-grok-sampler --test test_actor -- kimi_chat_completions
```

**Swappable**

Still one `KimiProvider` for both services. Sampling strip is valid for Platform K3 **and** the coding lane (vendor: temperature fixed 1.0 on both K3 and k2.7-code).

---

### 4. `prompt_cache_options` on Chat Completions (lead glue + adapter)

**Acceptance**

- `ChatCompletionRequest` serializes optional

```json
"prompt_cache_options": { "mode": "implicit", "ttl": "1h" }
```

when the Kimi adapter sets it. Other providers omit the field.

- Default for Platform agent turns: `ttl = 1h` (interactive gaps). Do not send the object from xAI/Codex/Fireworks adapters.
- Never serialize `prompt_cache_key` on Chat Completions for Kimi.
- A unit test JSON snapshot for a Kimi request includes `prompt_cache_options` and excludes `prompt_cache_key` / `thinking` / `temperature`.

**Files (glue)**

- `ChatCompletionRequest` + `From<ConversationRequest>` in sampling-types
- Optional `ConversationRequest` field `prompt_cache_retention: Option<PromptCacheTtl>` with `5m`/`1h` — **default None** for every provider

**Files (this slice)**

- `KimiProvider::sanitize_chat_request` sets `prompt_cache_options` when the request field is None (Platform-safe default `1h`; if the lead wants 5m for unattended loops, gate on a profile/session knob later)

**Tests**

```sh
cargo test --locked -p xai-grok-sampling-types -- prompt_cache
cargo test --locked -p xai-grok-sampler --test test_actor -- kimi_chat_completions
```

**Swappable**

Shared optional request field; adapter fill is Kimi-only. Codex continues to use Responses `prompt_cache_key`.

---

### 5. Map `cache_write_tokens` into `/cache` telemetry (lead glue)

**Acceptance**

- `PromptTokensDetails` has `cache_write_tokens: u32` (default 0).
- `TokenUsage::from(Usage)` sets `cache_creation_prompt_tokens` from that field.
- `cached_prompt_tokens` remains the **read** count. `prompt_tokens` remains the **full** input (uncached + read + write).
- Stream final chunk already has `include_usage=true`; no client change required beyond deserialize.

**Files**

- `crates/codegen/xai-grok-sampling-types/src/types.rs`
- `crates/codegen/xai-grok-sampling-types/src/conversation.rs` `impl From<Usage> for TokenUsage`

**Tests**

```sh
cargo test --locked -p xai-grok-sampling-types -- cached_prompt
# add: kimi_chat_usage_maps_cache_write_tokens
```

**Swappable**

Any Chat Completions host that emits `cache_write_tokens` benefits; others stay 0.

---

### 6. Isolation regression pack (must stay green)

**Acceptance**

- Stored Platform secret is not sent to `https://api.kimi.com/coding/v1`.
- Clearing Code does not clear `kimi::api_key`.
- `apply_kimi_endpoint(Code)` drops `kimi-k3*` and shows Code slugs; switching back restores Platform.
- Subagent spawn after Platform key rotate uses the new key (`refresh_kimi_sampling_config_for_spawn`).
- Export boundary still observes Kimi as denying xAI services.

**Files**

- Existing tests in `kimi_models.rs`, `auth/storage.rs`, `agent/models/tests.rs`, `agent/subagent/tests`, `session/persistence.rs` — re-run, add cases if work items 1–2 weaken them.

**Tests**

```sh
cargo test --locked -p xai-grok-shell -- trusted_hosts_are_provider_scoped
cargo test --locked -p xai-grok-shell -- stored_keys_are_isolated_by_service
cargo test --locked -p xai-grok-shell -- kimi_platform_migrates_existing_scope
cargo test --locked -p xai-grok-shell -- kimi_endpoint_switch_rebuilds_only_the_selected_partition
cargo test --locked -p xai-grok-shell -- xai_prefetch_cannot_publish_or_replace_kimi_models
```

**Swappable**

`KimiApiEndpoint` remains the service axis; `ModelProvider::Kimi` stays shared.

---

### 7. (Optional, P1) Formula web-search client tool

Only if the lead schedules tools work. **Not** `native_web_search = true`.

**Acceptance**

- With a Platform key and the user/search source set to Moonshot (new enum or “native” that is **Formula**, not xAI), the session registers a client function whose schema comes from `GET https://api.moonshot.ai/v1/formulas/moonshot/web-search:latest/tools`.
- Execution: `POST .../formulas/moonshot/web-search:latest/fibers` with `{name, arguments}` using the **same** Platform Bearer.
- Tool result text may be `context.output` or `context.encrypted_output`; both are returned as `role=tool` content. Encrypted blobs are **not** sent to auxiliary xAI summarizers.
- Code endpoint / Code key is never used.
- If the Formula GET fails, fall back to existing Perplexity/xAI client search rather than failing the turn.

**Files**

- New implementation under `xai-grok-tools` (lead/tools)
- `crates/codegen/xai-grok-shell/src/tools/config.rs` `WebSearchSource` + `KimiPlatform` default

**Tests**

Mock Formula GET/POST; assert Authorization host is moonshot.ai; assert Code base URL never called.

**Swappable**

Client function tool, same as today. Profile `hosted_tool_dialect` stays `None`.

---

### 8. (Optional, P1) Dynamic tool loading and video blocks

Lead glue. Skip unless a cross-cutting slice adds:

- `ChatRequestMessage.tools: Option<Vec<ToolDefinition>>` for `role=system`
- `ChatContentBlock::VideoUrl`

Kimi adapter then:

- May append deferred MCP tools as extra trailing system messages **without** rewriting the top-level `tools` prefix.
- Maps video inputs when the catalog row is K3 vision.

**Do not** invent a Moonshot-only parallel conversation type.

---

### 9. (Out of this slice unless lead opens it) Responses / Messages

Do **not** set `ProviderProfile::KIMI.backends.responses` or `.messages` in a Platform-only PR.

If the lead later enables them:

- New dialect **must** strip `prompt_cache_key`, `prompt_cache_breakpoint`, Codex turn-state, `previous_response_id` sticky state.
- Responses cache field is still `prompt_cache_options`, not Codex affinity headers.
- Messages cache field is **top-level** `cache_control` only.
- `custom.apply_patch` on Moonshot Responses is **not** Open Grok Code Mode.
- Hosted `web_search` on Responses may then justify `native_web_search: true` **only** for that backend.

---

## 6. Shared-abstraction changes

Propose these to the coordinating lead; default **no-op / omit** for every other provider:

| Addition | Why | Default for others |
| --- | --- | --- |
| `ChatCompletionRequest.prompt_cache_options: Option<PromptCacheOptions { mode, ttl }>` | Moonshot K3 Chat cache TTL | `skip_serializing_if None` |
| `ConversationRequest` TTL knob (or reuse a retention enum) | Session policy → adapter | None |
| `PromptTokensDetails.cache_write_tokens` | Vendor usage split | 0 |
| `TokenUsage` already has `cache_creation_prompt_tokens` | Map the write field | stays 0 |
| `ChatContentBlock::VideoUrl` | K3 video | unused |
| `ChatRequestMessage.tools` | Dynamic tool loading | unused |
| **Not** `prompt_cache_key` on Chat Completions | Moonshot 400s breakpoints; key is Codex/Responses | unchanged |
| **Not** `ResponsesDialect::Kimi` in this slice | Chat-first | — |

Do **not** add `thinking` injection to `KimiProvider` (that is Z AI).

---

## 7. Verification

Isolated home:

```sh
export OPENGROK_HOME=/tmp/opengrok-kimi-platform-$$
```

Package-scoped (no workspace-wide test, no `cargo build` unless linking is required):

```sh
cargo check --locked -p xai-grok-sampling-types
cargo check --locked -p xai-grok-sampler
cargo check --locked -p xai-grok-shell
cargo test --locked -p xai-grok-sampling-types -- cached_prompt
cargo test --locked -p xai-grok-sampler -- kimi_omits_sampling_parameters_owned_by_the_model
cargo test --locked -p xai-grok-sampler --test test_actor -- kimi_chat_completions
cargo test --locked -p xai-grok-shell -- trusted_hosts_are_provider_scoped
cargo test --locked -p xai-grok-shell -- stored_keys_are_isolated_by_service
cargo test --locked -p xai-grok-shell -- embedded_kimi_model
cargo test --locked -p xai-grok-shell -- kimi_endpoint_switch
cargo test --locked -p xai-grok-shell -- kimi_platform_migrates
cargo test --locked -p xai-grok-shell -- xai_prefetch_cannot_publish_or_replace_kimi_models
```

Manual (only with a throwaway `MOONSHOT_API_KEY`, never commit it):

- `/login kimi` → Platform → save key → picker shows k3.1-pro when the account is unlocked.
- One Chat Completions turn; confirm no 400 on temperature; `/cache` shows cached/write after turn 2 with a stable prefix.

Do not run installer or full pager PTY unless the lead asks.

---

## 8. Out of scope

- Kimi Code keys, catalogs, `kimi-for-coding*`, Code effort defaults.
- Fireworks-hosted `accounts/fireworks/models/kimi-k3` (that is Fireworks).
- xAI / Codex / OpenRouter adapters.
- Enabling Code Mode, Responses, or Messages on `ProviderProfile::KIMI`.
- Legacy `POST /v1/caching` / gitbook `role=cache`.
- Batch, Admin API, Files API, Partial Mode, ZDR, Playground, Kimi Code CLI.
- Pager chrome beyond Platform setting copy.
- Root `Cargo.toml`.
- Writing to `~/.grok` or using xAI `AuthManager` for Moonshot tokens.

---

## 9. Handoff template

Fill this when the implementation slice completes:

```markdown
### Slice Completion: slice-03-kimi-plat (Kimi Platform)

1. **Owned Files Modified**:
   - `crates/codegen/xai-grok-shell/src/kimi_models.rs`
   - `crates/codegen/xai-grok-sampler/src/provider.rs`
   - …

2. **Target Build & Test Evidence**:
   - Command: `cargo check --locked -p xai-grok-shell` (exit 0)
   - Tests: `cargo test --locked -p xai-grok-shell -- <filters>` (N passed)
   - Sampler: `cargo test --locked -p xai-grok-sampler --test test_actor -- kimi_chat_completions`

3. **Shared File Integration / Glue Required** (if any):
   ```rust
   // sampling-types ChatCompletionRequest
   #[serde(skip_serializing_if = "Option::is_none")]
   pub prompt_cache_options: Option<PromptCacheOptions>,
   ```
   ```json
   // default_models.json Platform rows: kimi-k3.1-pro, kimi-k3.1-pro-highspeed
   ```

4. **Invariants Preserved**:
   - `kimi::api_key` never sent to `api.kimi.com/coding/v1`.
   - Code catalog slugs absent when `kimi_endpoint=platform`.
   - No `x-grok-*`, no `thinking` on K3, no Code Mode.
   - `$OPENGROK_HOME` only; no secrets in git.
```
