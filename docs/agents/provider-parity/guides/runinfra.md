# RunInfra — implementation fix guide

For a later sub-agent that has **not** seen the research chat. Research source: [`../research/runinfra.md`](../research/runinfra.md). Rubric: [`../_research-rubric.md`](../_research-rubric.md).

## 1. Mission

Bring Open Grok’s RunInfra (`ModelProvider::Runinfra`) Chat Completions path in line with RightNow / RunInfra open-models docs as of 2026-11-23: live `/models` capability fields drive reasoning menus and image input; the curated fallback matches the current hosted lineup (not retired `deepseek-v4-flash` / `qwen3-8-2-4t-a95b`); every request carries a portable `x-session-id` so automatic prefix cache can stick; GLM 5.3 / Flash never receive `reasoning_effort: "none"`; stored keys may be used on `api.runinfra.ai` **and** `api.rightnowai.co`. Stay Chat-only, credential-free in the adapter, and xAI-denied. Do not enable Responses or Messages.

## 2. Invariants

Copy of the product invariants, plus RunInfra-specific rules:

1. Provider identity comes from **model metadata**, never a slug or URL.
2. Three independent axes: `ApiBackend` × `ProviderProfile` × `AuthScheme`/`BearerResolver`.
3. Adapters in `xai-grok-sampler/src/provider.rs` stay **credential-free**.
4. Credentials, catalogs, caches, hosted tools, and opaque history **must not cross** providers.
5. Explicit model API key wins over built-in OAuth (RunInfra has no OAuth).
6. `$OPENGROK_HOME` / `~/.opengrok` only — never `~/.grok`.
7. Plan-mode edit gating stays in the shell tool path, not only the permission manager.
8. Hooks fail open; they are not the security boundary.
9. Root `Cargo.toml` is generated; edit per-crate manifests only.
10. xAI-denying profiles close the monotonic export boundary (`ever_used_codex` field name is frozen).

RunInfra-specific:

11. Default inference URL remains `https://api.runinfra.ai/v1` unless `OPENGROK_RUNINFRA_API_BASE_URL` is set.
12. Stored `runinfra::api_key` is sent only to trusted https hosts: `api.runinfra.ai` and `api.rightnowai.co`. Env keys (`RUNINFRA_GATEWAY_KEY`, `RUNINFRA_API_KEY`, optionally `RIGHTNOW_API_KEY`) may accompany an explicit base-URL override.
13. `POST /v1/responses` is a Chat Completions compatibility adapter — **not** `ResponsesDialect`. Keep `ProviderProfile::RUNINFRA.backends.responses = None`.
14. Do not send `x-grok-*`, `prompt_cache_retention`, `prompt_cache_options`, Z AI `thinking`, or empty `tools: []`.
15. Session affinity uses **`x-session-id`** / **`x-parent-session-id`**, never `x-grok-session-id`.
16. Unknown live deployments with empty `reasoning_efforts` stay fail-closed (no menu, omit the field).
17. Do not infer RunInfra from `deepseek-*`, `glm-5-*`, `qwen3-8-*`, or `rp_` key prefix.

## 3. Owned paths

This slice may edit:

- `crates/codegen/xai-grok-shell/src/runinfra_models.rs`
- `crates/codegen/xai-grok-shell/src/runinfra_models.rs` tests (in-module)
- `crates/codegen/xai-grok-shell/src/agent/models/tests.rs` — **only** the existing `config_models_survive_and_override_runinfra_catalog_replace` (and new RunInfra-only tests if you add them at the bottom)
- `crates/codegen/xai-grok-shell/src/auth/storage.rs` — **only** if a new env alias needs a comment/test next to `RUNINFRA_API_KEY_SCOPE` (prefer keeping env aliases in `runinfra_models.rs`)

**Glue for the coordinating lead** (describe the patch in the handoff; do not land unless the lead assigns the file):

- `crates/codegen/xai-grok-sampler/src/provider.rs` — `RuninfraProvider::sanitize_chat_request`, `apply_session_affinity_headers`, tests `runinfra_*`
- `crates/codegen/xai-grok-sampling-types/src/types.rs` — `ProviderProfile::RUNINFRA` only if a new **default-off** flag is added for all profiles
- `crates/codegen/xai-grok-sampling-types/src/conversation.rs` / `ApiBackend::forwards_prompt_cache_key` — Chat Completions `prompt_cache_key` opt-in
- `crates/codegen/xai-grok-shell/src/model_image_input.rs` — skip Z.AI GLM-5 text-only matcher for `ModelProvider::Runinfra`
- `crates/codegen/xai-grok-shell/src/tools/config.rs` — default web search source
- `crates/codegen/xai-grok-pager/src/app/effects/mod.rs` and `dispatch/task_result.rs` — already FIFO; add tests only
- `crates/codegen/xai-grok-pager/src/settings/defs.rs` — copy (`RIGHTNOW_API_KEY`)
- Subagent header plumbing for `x-parent-session-id`

Do **not** edit root `Cargo.toml`, `docs/agents/providers.md`, or sibling `research/` / `guides/` files.

## 4. Prerequisite reading (in order)

1. `docs/agents/provider-parity/_research-rubric.md`
2. `docs/agents/provider-parity/research/runinfra.md`
3. `docs/provider-architecture.md` (RunInfra row)
4. `docs/agents/providers.md` (RunInfra subsection)
5. `.agents/skills/change-open-grok-provider/SKILL.md`
6. `crates/codegen/xai-grok-shell/src/runinfra_models.rs` (full file)
7. `RuninfraProvider` + `normalize_runinfra_deepseek_v4_flash_effort` in `crates/codegen/xai-grok-sampler/src/provider.rs`
8. `ProviderAdapter::apply_session_affinity_headers` / `prompt_cache_key` defaults (same file, trait)
9. `crates/codegen/xai-grok-shell/src/openrouter_models.rs` — `reasoning_efforts_from_wire` as the live-menu pattern
10. Public: [Models](https://www.rightnowai.co/docs/open-models/models), [Chat completions](https://www.rightnowai.co/docs/open-models/chat-completions), [Prompt caching](https://www.rightnowai.co/docs/open-models/guides/prompt-caching), [Sessions](https://www.rightnowai.co/docs/open-models/session-affinity)

## 5. Work items

### 5.1 Parse live `/models` capability fields

**Acceptance:** A fixture matching the vendor example (models.md `data[]` object) populates effort menu, default effort, image flag, tool-calling, json_mode, availability, display name, `max_request_bytes`, and cache isolation on `ModelEntry.info`. Empty `reasoning_efforts` ⇒ `supports_reasoning_effort = false` and no field sent later.

**Files:** `runinfra_models.rs` (`RuninfraWireModel`, `catalog_from_wire`, `model_entry_with_limits`).

**Sketch:**

```rust
// Deserialize (all optional except id):
reasoning_efforts: Option<Vec<String>>,
default_reasoning_effort: Option<String>,
input_modalities: Option<Vec<String>>,
tool_calling: Option<bool>,
json_mode: Option<bool>,
availability: Option<String>,
display_name: Option<String>,
max_request_bytes: Option<u64>,
cache_isolation: Option<String>,
cache_retention: Option<String>,
```

Map effort strings with the existing `ReasoningEffort` parser (`none|low|medium|high|xhigh|max`; skip unknown; do not invent `ultra`). If `default_reasoning_effort` is missing/null, set `info.reasoning_effort_server_default = true` and `info.reasoning_effort = None`. If `input_modalities` contains `image` (case-insensitive), record that on the entry (new field or reuse whatever `ModelInfo` / ACP meta the lead provides; until glue lands, store in a `RunInfra`-local comment on `description` **only if** no field exists — prefer asking the lead to add `input_modalities` / `accepts_images` on `ModelInfo` with default “unknown”).

**Tests:**

```sh
cargo test --locked -p xai-grok-shell -- live_models_payload_uses_published_shape
cargo test --locked -p xai-grok-shell -- wire_catalog
```

Extend `live_models_payload_uses_published_shape` with `reasoning_efforts: ["low","high","max"]`, `default_reasoning_effort: "max"`, `input_modalities: ["text","image"]`.

**Swappable:** Menus live on `ModelInfo.reasoning_efforts` / `supports_reasoning_effort` — the same fields OpenRouter already fills. No per-provider UI.

### 5.2 Replace curated fallback ids

**Acceptance:** `RuninfraModelsCatalog::fallback` contains current hosted short ids; does **not** contain `deepseek-v4-flash` or `qwen3-8-2-4t-a95b`. Tests that keyed those ids are rewritten. Live query still wins when non-empty.

**Files:** `runinfra_models.rs` (`FALLBACK_MODEL_IDS`, `display_name`, `curated_limits`, tests).

**Sketch:** Fallback list (short `model` field, 2026-11-30 homepage / model pages):

| id | name | ctx fallback | max out fallback |
| --- | --- | --- | --- |
| `glm-5-3-flash` | GLM 5.3 Flash | 1_048_576 | 65_536 |
| `glm-5-3` | GLM 5.3 | 1_048_576 | 16_384 |
| `deepseek-v4-1-flash-1017` | DeepSeek V4.1 Flash 1017 | 1_048_576 | 16_384 |
| `deepseek-v4-1-flash` | DeepSeek V4.1 Flash | 1_048_576 | 32_768 |
| `qwen3-8-27b` | Qwen3.8 27B | 262_144 | 16_384 |
| `nemotron-3-5-lightning-30b` | Nemotron 3.5 Lightning 30B | 262_144 | 16_384 |
| `ornith-1-5-35b` | Ornith 1.5 35B | 262_144 | 16_384 |
| `kimi-k3-1-pro` | Kimi K3.1 Pro | 1_048_576 | 16_384 |
| `rightnow-writing-1` | RightNow Writing 1.0 | 1_048_576 | 16_384 |

Fallback reasoning (only until live fields exist): GLM 5.3 / Flash → low/high/max, default max, **no none**. DeepSeek V4.1* → none/low/high/xhigh/max, default omit or high. Qwen3.8 27B → none/low/medium/xhigh. Nemotron / Ornith → none + default omit. Writing → none/low/high/xhigh/max per llms.txt; `tool_calling: false` on Writing.

Delete `KNOWN_REASONING_MODEL_IDS = FALLBACK_MODEL_IDS`. After 5.1, live ids use wire efforts; fallback uses a small table keyed by id.

**Tests:** rewrite `deepseek_v4_flash_defaults_to_max_and_offers_none`, `qwen_2_4t_cannot_disable_reasoning`, `fallback_catalog_marks_hosted_reasoning_models` to GLM Flash / V4.1 Flash / Qwen 27B.

```sh
cargo test --locked -p xai-grok-shell -- fallback_catalog
cargo test --locked -p xai-grok-shell -- glm_5_3
cargo test --locked -p xai-grok-shell -- deepseek_v4_1
```

**Swappable:** Catalog keys stay `runinfra:{id}`.

### 5.3 Stop slug-only effort remaps in the adapter (glue)

**Acceptance:** `sanitize_chat_request` does not special-case `"deepseek-v4-flash"` unless that id is still in the live list. If the catalog says a model has no `none`, the **menu** omits it so the field is never sent. Optional adapter clamp: if `model` is `glm-5-3` or `glm-5-3-flash` and effort is `None`, rewrite to `Low` (defense in depth).

**Files (glue):** `provider.rs` `RuninfraProvider`, `normalize_runinfra_deepseek_v4_flash_effort` (delete or generalize).

**Tests (glue):**

```sh
cargo test --locked -p xai-grok-sampler -- runinfra_
```

Replace `runinfra_keeps_reasoning_and_rewrites_deepseek_v4_flash_effort` with:

- GLM Flash + `ReasoningEffort::None` → `Low` (if clamp lands)
- V4.1 Flash + `High` stays `High`
- still strips `service_tier` and `model_id`
- still keeps `tools` and `reasoning_effort` on the wire as lowercase strings

**Swappable:** Effort values remain `ReasoningEffort` on `ChatCompletionRequest`.

### 5.4 Session affinity headers

**Acceptance:** A Chat Completions request for `ModelProvider::Runinfra` includes header `x-session-id` equal to `cache_affinity_id` or `session_id` when nonempty. No `x-grok-*`. Other providers unchanged.

**Files (glue):** `RuninfraProvider::apply_session_affinity_headers`.

**Sketch:**

```rust
fn apply_session_affinity_headers(
    &self,
    builder: RequestBuilder,
    session_id: Option<&str>,
) -> RequestBuilder {
    match session_id.filter(|id| !id.is_empty() && id.len() <= 256) {
        Some(id) => builder.header("x-session-id", id),
        None => builder,
    }
}
```

Trait default already passes `cache_affinity_id.unwrap_or(session_id)` into this method. Skip control characters (vendor ignores invalid values; better not to send).

**Subagents (glue, later):** if the spawn is a worker that should share the parent prefix, send `x-parent-session-id: <parent>` and **omit** `x-session-id`. A child’s own `x-session-id` wins over parent and splits the cache.

**Do not** enable Chat Completions `prompt_cache_key` in the same patch unless the lead adds `ApiBackend::forwards_prompt_cache_key` opt-in. Header is sufficient and is what new vendor code should send.

**Tests (glue):**

```sh
cargo test --locked -p xai-grok-sampler -- prompt_cache_and_event_policy_follow_provider_profile
```

Add a RunInfra header test beside Codex `apply_session_affinity_headers` tests (search `CODEX_SESSION_ID_HEADER`).

**Swappable:** Same `ProviderAdapter` hook Codex uses; RunInfra sets a different header name.

### 5.5 Image input: do not apply Z.AI GLM-5 matcher to RunInfra

**Acceptance:** `runinfra:glm-5-3-flash` / wire `glm-5-3-flash` accepts images. `runinfra:glm-5-3` / `glm-5-3` remains text-only. Z.AI `glm-5.3` behavior unchanged.

**Files (glue):** `model_image_input.rs` — take provider (or catalog key prefix) into account, **or** consult a per-entry flag set in 5.1.

**Preferred:** `acp_accepts_images` uses `ModelInfo` modalities when `provider == Runinfra`; fall back to wire `input_modalities`. Do not parse slugs.

**Tests:**

```sh
cargo test --locked -p xai-grok-shell -- glm5
```

Add `runinfra_glm_5_3_flash_accepts_images` / `runinfra_glm_5_3_is_text_only`.

**Swappable:** ACP `meta.acceptsImages` already exists; fill it from catalog.

### 5.6 Trust `api.rightnowai.co` for stored keys

**Acceptance:** `is_trusted_api_base_url("https://api.rightnowai.co/v1")` is true. `http://` and `api.runinfra.ai.example` stay false. Stored key is selected for both official hosts; still withheld from `https://proxy.example/v1`.

**Files:** `runinfra_models.rs` `is_trusted_api_base_url` + `trusted_hosts_are_provider_scoped` / `stored_keys_never_leave_owned_hosts`.

**Sketch:** `host_str()` is `api.runinfra.ai` **or** `api.rightnowai.co`, scheme `https`.

Optional: `api_base_url()` stays `https://api.runinfra.ai/v1` (do not silently migrate users).

**Tests:**

```sh
cargo test --locked -p xai-grok-shell -- trusted_hosts_are_provider_scoped
cargo test --locked -p xai-grok-shell -- stored_keys_never_leave_owned_hosts
```

### 5.7 Env alias `RIGHTNOW_API_KEY` (optional P3)

**Acceptance:** `environment_api_key()` reads `RUNINFRA_GATEWAY_KEY`, then `RUNINFRA_API_KEY`, then `RIGHTNOW_API_KEY`. Empty/whitespace skipped. Pager status still uses `environment_api_key_is_configured()`.

**Files:** `runinfra_models.rs` `env_keys()` / `environment_api_key()`.

Do not add a new `auth.json` scope.

### 5.8 Default output budget from live max

**Acceptance:** When wire `max_output_tokens` is present, `info.max_completion_tokens` equals it. When absent, curated default is **16384** (docs’ recommended start), not 32768, unless the model page documents a higher served max (GLM Flash 65536).

**Files:** `runinfra_models.rs` `DEFAULT_MAX_OUTPUT_TOKENS`, `curated_limits`.

### 5.9 GLM / Nemotron tool_choice hygiene (only if a failing test appears)

**Acceptance:** Open Grok does not send `tools: []`. Nemotron never gets `tool_choice: "required"`. GLM 5.3 forced/named choice sets `function.strict: true`.

**Files (glue):** tool surface / `sanitize_chat_request`. Skip if the shared Chat path already omits empty tools and uses `auto`.

Verify with a unit test that serializes a RunInfra request with one function tool and `tool_choice` absent or `"auto"`.

### 5.10 Isolation regressions (must still pass)

```sh
cargo test --locked -p xai-grok-shell -- runinfra_key_round_trip
cargo test --locked -p xai-grok-shell -- stored_meta_and_wafer_keys_resolve_only_on_trusted_hosts
cargo test --locked -p xai-grok-sampling-types -- provider
```

Export boundary: RunInfra still `!allows_xai_services()`. Do not add hosted tools or Code Mode.

## 6. Shared-abstraction changes

Propose these to the lead; default **no-op** for other providers.

1. **`ProviderAdapter::apply_session_affinity_headers`** — already exists. RunInfra implements it. No trait change required.

2. **Chat Completions `prompt_cache_key` (optional, second wave).** Today `ApiBackend::forwards_prompt_cache_key()` is Responses-only. If other Chat gateways (Fireworks, OpenRouter) also consume the body field, add:

   ```rust
   // ProviderProfile or adapter method
   fn forwards_chat_prompt_cache_key(&self) -> bool { false }
   ```

   RunInfra may return true **in addition to** the header. Default false so xAI/Kimi/Wafer do not start sending a field some hosts reject.

3. **`ModelInfo` image / modality fields.** If missing, add `input_modalities: Vec<String>` default empty meaning “unspecified” (preserve current `model_accepts_images` default true for xAI/Codex). RunInfra sets it from wire. `model_image_input::acp_accepts_images` should take `ModelInfo` + provider.

4. **Parent session id on `ProviderRequestHeaders`.** Add `parent_session_id: Option<&'a str>` default None. RunInfra maps it to `x-parent-session-id` when `session_id` is empty. Codex/xAI ignore.

5. **Web search default for xAI-denied Chat providers.** `WebSearchSourceConfig::default_for(Runinfra)` should not be `Xai`. Lead decides Disabled vs Perplexity for the whole denied set.

6. **Do not** add `ResponsesDialect` or flip `messages: true` on `ProviderProfile::RUNINFRA`.

## 7. Verification

Isolated home:

```sh
export OPENGROK_HOME=/tmp/opengrok-runinfra-parity
mkdir -p "$OPENGROK_HOME"
```

Package-scoped (no workspace-wide build):

```sh
cargo check --locked -p xai-grok-shell
cargo check --locked -p xai-grok-sampler
cargo test --locked -p xai-grok-shell -- runinfra
cargo test --locked -p xai-grok-sampler -- runinfra
cargo test --locked -p xai-grok-shell -- trusted_hosts_are_provider_scoped
cargo test --locked -p xai-grok-sampling-types -- forwards_prompt_cache_key
```

If pager glue tests are added:

```sh
cargo test --locked -p xai-grok-pager -- runinfra
```

Do not run `cargo test` / `cargo build` workspace-wide. Do not format unrelated files if concurrent edits exist (`git status` before and after).

Manual (needs `rp_` key; skip if absent): `GET https://api.runinfra.ai/v1/models` with Bearer, confirm fallback ids ⊆ live ids, and that a two-turn Chat Completions request with `x-session-id` reports rising `usage.prompt_tokens_details.cached_tokens`.

## 8. Out of scope

- Enabling Messages or Responses backends
- Code Mode / `exec` / `wait`
- Hosted web search, file search, image generation
- xAI `x-grok-*` headers, Codex OAuth, remote compact
- Copying DeepSeek-direct Responses behavior onto RunInfra DeepSeek slugs
- UI chrome beyond login/settings copy required for a new env alias
- Neighboring providers’ catalogs
- Changing `ever_used_codex` field name

## 9. Handoff template

```markdown
### Slice Completion: slice-10-runinfra (RunInfra parity implementation)

1. **Owned Files Modified**:
   - `crates/codegen/xai-grok-shell/src/runinfra_models.rs`
   - …

2. **Target Build & Test Evidence**:
   - Command: `cargo check --locked -p xai-grok-shell` (exit 0)
   - Tests: `cargo test --locked -p xai-grok-shell -- runinfra` (N passed)
   - Sampler: `cargo test --locked -p xai-grok-sampler -- runinfra` (N passed)

3. **Shared File Integration / Glue Required** (if any):
   ```rust
   // provider.rs RuninfraProvider::apply_session_affinity_headers
   // header "x-session-id" from session_id; never x-grok-session-id
   ```
   - `model_image_input.rs`: RunInfra rows use `input_modalities`, not GLM-5 text-family slug match
   - `tools/config.rs`: do not default RunInfra web search to xAI
   - Optional: Chat Completions `forwards_chat_prompt_cache_key` default false

4. **Invariants Preserved**:
   - Adapter credential-free
   - Stored keys only on api.runinfra.ai and api.rightnowai.co
   - Profile still Chat-only, Code Mode Unsupported, hosted tools none, xAI Denied
   - No `prompt_cache_retention` / empty `tools` / GLM `none` on Flash
```
