# Kimi Code — implementation fix guide

For a later implementation sub-agent. Research companion:
[`../research/kimi-code.md`](../research/kimi-code.md). Do not implement
Kimi Platform in this slice.

## 1. Mission

Bring Open Grok’s **Kimi Code** membership API (`https://api.kimi.com/coding/v1`,
scope `kimi_code::api_key`) in line with the 2026 Kimi Code docs: six curated
model ids with correct windows and `low`/`high`/`max` thinking, Chat Completions
effort remapping that cannot 400, a 2 MiB request budget, live `/models`
overlays that keep Code metadata, and slug/rebind classification that includes
`k3.1-pro*`. Stay on Chat Completions. Do not mix Platform keys, hosts, or
slugs. Do not enable Codex OAuth, Code Mode, or a hosted-tool dialect in this
slice.

## 2. Invariants

Copy of the product invariants, plus Code-specific rules:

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

Code-specific:

11. `kimi_code::api_key` / `KIMI_CODE_API_KEY` never authenticate
    `api.moonshot.ai` / `api.moonshot.cn`.
12. `kimi::api_key` / `MOONSHOT_API_KEY` never authenticate `api.kimi.com` /
    `api.kimi.ai` `/coding/v1`.
13. Do not read `KIMI_API_KEY` for Code (collides with vendor Platform blogs).
14. Do not spoof `User-Agent` as `KimiCLI`.
15. Do not send `x-grok-*`, Codex session headers, or `prompt_cache_key`.
16. Do not flip `ProviderProfile::KIMI.native_web_search` or add Responses on
    the shared profile without the coordinating lead (that profile is also
    Platform).
17. Do not copy Platform Formula tools or Platform `prompt_cache_options`.
18. Code Mode stays `Unsupported` while the backend is Chat Completions.

## 3. Owned paths

This slice may edit:

- `crates/codegen/xai-grok-models/default_models.json` (Code rows only:
  `k3`, `k3-256k`, `kimi-for-coding`, `kimi-for-coding-highspeed`, plus new
  `k3.1-pro` / `k3.1-pro-highspeed`)
- `crates/codegen/xai-grok-shell/src/kimi_models.rs`
- `crates/codegen/xai-grok-shell/src/agent/config.rs` **only** the tests
  `embedded_kimi_code_catalog_is_selected_as_one_isolated_partition` and any
  new Code-partition test in that module. Do not change Platform defaults or
  `merge_remote_provider_partition` behavior for other providers.
- `crates/codegen/xai-grok-shell/src/agent/models/tests.rs` (Code endpoint
  switch / catalog tests only)
- `crates/codegen/xai-grok-shell/src/auth/storage.rs` tests that already
  isolate `KimiApiEndpoint::Code` (no scope rename)
- `crates/codegen/xai-grok-pager/src/app/dispatch/task_result.rs`
  (`pending_kimi_model` Code preferred slugs / `is_code_slug` usage)
- `crates/codegen/xai-grok-pager/src/app/dispatch/tests/task_result.rs` (Code
  rebind cases)
- `crates/codegen/xai-grok-sampler/src/provider.rs` (`KimiProvider` sanitization
  + unit tests at the bottom of that file)
- `crates/codegen/xai-grok-sampler/tests/test_actor.rs`
  (`kimi_chat_request_uses_provider_key_and_standard_function_tools` and new
  Code-labeled siblings)
- `crates/codegen/xai-grok-pager/src/settings/defs.rs` (`kimi_code_api_key`
  description only, if you mention `KIMI_CODE_API_KEY` vs vendor `KIMI_API_KEY`)

**Glue for the coordinating lead** (describe the patch, do not land unless
the lead assigns it):

- `ProviderProfile::KIMI` in `sampling-types/src/types.rs` (Responses,
  `native_web_search`, Messages)
- `PromptTokensDetails` / `TokenUsage` cache-write fields
- `video_url` content parts
- Shared `ConversationRequest` cache TTL fields
- Pager Settings registry shape beyond the Code key blurb
- `OPENGROK_KIMI_API_BASE_URL` split if it must be a new public config key
  documented in user-guide (user-guide is out of scope unless lead says so)

Do not edit root `Cargo.toml`, Platform rows in `default_models.json`,
`codex_auth.rs`, or other providers’ catalogs.

## 4. Prerequisite reading (in order)

1. `docs/agents/provider-parity/_research-rubric.md`
2. `docs/agents/provider-parity/research/kimi-code.md`
3. `docs/provider-architecture.md`
4. `docs/agents/providers.md` (Kimi Platform vs Code isolation)
5. `.agents/skills/change-open-grok-provider/SKILL.md`
6. `crates/codegen/xai-grok-shell/src/kimi_models.rs`
7. `KimiProvider` in `crates/codegen/xai-grok-sampler/src/provider.rs`
8. Code entries in `crates/codegen/xai-grok-models/default_models.json`
9. Official: https://www.kimi.com/code/docs/en/kimi-code/models and
   https://www.kimi.com/code/docs/en/kimi-code/error-reference.html

## 5. Work items

### WI-1 — Curated six-id Code catalog

**Acceptance:** With `kimi_endpoint = code` and no live catalog, the picker
partition contains exactly these ids and windows, each `provider=kimi`,
`api_backend=chat_completions`, `base_url=https://api.kimi.com/coding/v1`,
`env_key=KIMI_CODE_API_KEY`, `tool_mode=direct`, and **no** Platform
`kimi-k3`:

| id | context_window | reasoning_efforts | default effort | notes |
| --- | --- | --- | --- | --- |
| `k3.1-pro` | 1048576 | low, high, max | high | thinking required; name “Kimi K3.1 Pro” |
| `k3.1-pro-highspeed` | 1048576 | low, high, max | high | thinking required |
| `k3` | 1048576 | low, high, max | high | keep existing |
| `k3-256k` | 262144 | low, high, max | high | keep existing |
| `kimi-for-coding` | **1048576** | low, high, max | **max** | copy: K2.8 Preview, not K2.7 |
| `kimi-for-coding-highspeed` | 262144 | *(omit — `supports_reasoning_effort` false)* | omit | thinking on, not adjustable |

Optional per-row `max_request_bytes`: `2097152` (see WI-5).

**Files:** `default_models.json`; test
`embedded_kimi_code_catalog_is_selected_as_one_isolated_partition` (extend the
tuple list; assert `k3.1-pro` efforts and `kimi-for-coding` window).

**Sketch:** Same JSON shape as the existing `k3` object. Do not set
`supports_backend_search`. Do not set `api_backend` to `responses`.

**Tests:**

```sh
cargo test --locked -p xai-grok-shell --lib embedded_kimi_code_catalog_is_selected_as_one_isolated_partition
cargo test --locked -p xai-grok-shell --lib embedded_kimi_model_uses_chat_and_provider_owned_credentials
```

**Swappable:** Catalog metadata only. Downstream still reads `ModelInfo`
fields; no new provider enum.

### WI-2 — Code slug classifier and ACP rebind

**Acceptance:** `is_code_model_slug` is true for `k3`, `k3-256k`,
`k3.1-pro`, `k3.1-pro-highspeed`, `kimi-for-coding`,
`kimi-for-coding-highspeed`. False for `kimi-k3`, `kimi-k3.1-pro`, and Grok
ids. `pending_kimi_model` preferred Code list starts with `k3.1-pro`,
`k3.1-pro-highspeed`, then the four existing slugs. A live Code session on
`k3.1-pro` is kept across a Code endpoint confirm.

**Files:** `kimi_models.rs` (`is_code_model_slug` +
`code_model_slug_classifier_covers_*` test rename/extend);
`pager/.../task_result.rs` preferred slice;
`pager/.../tests/task_result.rs` (add a `k3.1-pro` keep-current case next to
existing `kimi-for-coding` cases).

**Sketch:**

```rust
pub fn is_code_model_slug(model_id: &str) -> bool {
    matches!(
        model_id,
        "k3" | "k3-256k" | "k3.1-pro" | "k3.1-pro-highspeed"
    ) || model_id.starts_with("kimi-for-coding")
}
```

Do **not** treat `kimi-k3` as Code. Do not match on `"k3"` as a prefix of
`k3.1-pro` via `starts_with("k3")` without a delimiter — `k3` as an exact
match plus explicit `k3.1-pro*` is safer.

**Tests:**

```sh
cargo test --locked -p xai-grok-shell --lib code_model_slug_classifier
cargo test --locked -p xai-grok-pager --lib pending_kimi
```

(Use the actual pager test names you add; grep `kimi-for-coding` in
`dispatch/tests/task_result.rs`.)

**Swappable:** Slug helper is already a post-selection ACP aid, not a
provider inference on the wire.

### WI-3 — Live Code `/models` overlay

**Acceptance:** A mock `GET /coding/v1/models` body with
`{id: "k3.1-pro", context_length: 1048576}` produces an entry with the
curated effort menu (low/high/max, default high), Chat Completions, Code
base URL, `KIMI_CODE_API_KEY`, and `is_code_model_slug == true`. An unknown
Code id still becomes Chat Completions + Direct tools, never Platform
`kimi-k3`. Query still skips with no Code key.

**Files:** `kimi_models.rs` — `convert_model` plus a Code capability table
(`fn code_capabilities(id: &str) -> Option<CodeCaps>`). Keep Platform
conversion unchanged (Platform slice owns `kimi-k3` menus).

**Sketch:** After filling `ModelInfo::fallback`, if `self.endpoint == Code`,
apply caps when known: context if wire `context_length` is 0/missing;
always restore `reasoning_efforts` from caps (wire has no effort array).
Unknown ids: leave `supports_reasoning_effort = false` (omit effort on
wire → vendor default) rather than inventing a Grok medium menu.

**Tests:** Extend `model_query_uses_bearer_auth_and_preserves_context_length`
with a Code-host variant, or add
`code_live_k31_pro_gets_curated_effort_menu`.

```sh
cargo test --locked -p xai-grok-shell --lib kimi_models
```

**Swappable:** Overlay is catalog-local. Sampler still sees `ModelInfo`.

### WI-4 — Effort remap in `KimiProvider`

**Acceptance:** Chat Completions JSON for `ModelProvider::Kimi` never
contains `reasoning_effort` values other than `low`, `high`, `max`, or
omission. Mapping:

| Incoming `ReasoningEffort` | Wire |
| --- | --- |
| Ultra, Max, Xhigh | `"max"` |
| High, Medium | `"high"` |
| Low, Minimal | `"low"` |
| None | omitted (vendor default). Do **not** send `"none"` |

Unknown is impossible (enum). After WI-1, K3.1 Pro menus exclude None, so
the sampler should already omit it; the adapter is the last line of defense.

**Files:** `KimiProvider::sanitize_chat_request` in `provider.rs`; unit test
beside `kimi_omits_sampling_parameters_owned_by_the_model`; actor test
sibling of `kimi_chat_request_uses_provider_key_and_standard_function_tools`
using model `"k3"` or `"k3.1-pro"` with incoming Medium → body `"high"`,
incoming None → field absent.

Also strip per-message `model_id` (Fireworks already does this; Kimi Code
400s on extra fields are unverified but cheap to prevent) and leave
`search_parameters` unset (do not copy xAI search into Code).

**Sketch:**

```rust
fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
    request.temperature = None;
    request.top_p = None;
    request.frequency_penalty = None;
    request.presence_penalty = None;
    request.service_tier = None;
    request.search_parameters = None;
    for message in &mut request.messages {
        message.model_id = None;
    }
    request.reasoning_effort = request.reasoning_effort.and_then(map_kimi_effort);
}
```

`map_kimi_effort` returns `Option<ReasoningEffort>` using only Low/High/Max.

**Tests:**

```sh
cargo test --locked -p xai-grok-sampler --lib kimi_omits
cargo test --locked -p xai-grok-sampler --lib kimi_maps_reasoning_effort
cargo test --locked -p xai-grok-sampler --test test_actor -- kimi_chat_request
```

**Swappable:** Mapping lives on `KimiProvider`, the single adapter for both
Kimi services. Platform also documents `low`/`high`/`max` for K3 — this is
compatible. If Platform later needs different mapping, the lead adds an
adapter input; **do not** parse the model slug to decide provider.

### WI-5 — 2 MiB message-size budget on Code models

**Acceptance:** Each Code `ModelInfo.max_request_bytes` is `Some(2097152)`
(or `NonZeroU64` equivalent). Compaction/`SamplerConfig` therefore reclaim
before the vendor 400 `total message size N exceeds limit 2097152`. Platform
`kimi-k3` is unchanged.

**Files:** `default_models.json` Code rows; `convert_model` for Code;
assert in the embedded Code catalog test.

**Swappable:** Existing `max_request_bytes` on `ModelInfo` /
`SamplerConfig`.

### WI-6 — Isolation and env (no Platform bleed)

**Acceptance:**

- Stored Code key still refused on Moonshot hosts and on `https://api.kimi.com/v1`.
- New `OPENGROK_KIMI_CODE_API_BASE_URL` (if you add it) overrides **only**
  Code `api_base_url(Code)`; Platform still uses `OPENGROK_KIMI_API_BASE_URL`
  / Moonshot default. If you skip the new env, document the shared-env
  footgun in a comment and leave behavior unchanged.
- `KIMI_CODE_API_KEY` remains the only env credential. Do not add
  `KIMI_API_KEY`.
- Settings blurb for `kimi_code_api_key` states membership Console key and
  `KIMI_CODE_API_KEY`.

**Files:** `kimi_models.rs` (`api_base_url`, tests
`trusted_hosts_are_provider_scoped`, `stored_keys_are_isolated_*`);
optional `settings/defs.rs` description string.

**Tests:**

```sh
cargo test --locked -p xai-grok-shell --lib trusted_hosts_are_provider_scoped
cargo test --locked -p xai-grok-shell --lib stored_keys_are_isolated_by_service
```

**Swappable:** Endpoint enum already isolates trust. A Code-only env is a
new named override, not a new `ModelProvider`.

### WI-7 — Regression: preserved thinking on Code Chat Completions

**Acceptance:** A two-step tool-call Chat Completions fixture for model `k3`
replays `choices[0].message.reasoning_content` on the next request’s
assistant message. Fails if the field is dropped (vendor 400
`thinking is enabled but reasoning_content is missing`).

**Files:** Prefer extending
`crates/codegen/xai-grok-shell/tests/test_sampling_client.rs` (already covers
generic Chat `reasoning_content`) with `provider = Kimi` and model `k3`,
**or** a sampler actor test. Do not add production branches if the generic
path already works — the test is the work.

```sh
cargo test --locked -p xai-grok-shell --test test_sampling_client -- reasoning_content
```

**Swappable:** Shared Chat Completions mapping; no Code fork.

### WI-8 — Out of this slice (record only)

Do **not** implement unless the lead opens a follow-up:

- `ApiBackend::Responses` / Messages for Code
- `native_web_search` / hosted `web_search`
- `prompt_cache_options` TTL
- `video_url` parts
- Code Mode
- Reading `KIMI_API_KEY`

If you discover a Responses-only 400 on Chat for `k3.1-pro`, stop and file
glue for the lead rather than attaching the Codex dialect.

## 6. Shared-abstraction changes

Ask the lead before landing these. Defaults for every other provider must be
no-ops.

| Addition | Why | Default elsewhere |
| --- | --- | --- |
| Optional `ProviderAdapter::map_reasoning_effort` | If WI-4 mapping should not live as Kimi-only private fn forever | Identity / None |
| `PromptTokensDetails.cache_write_tokens` + `TokenUsage.cache_creation_prompt_tokens` from Chat | Code CLI reports cache writes; Platform Chat does too | `#[serde(default)]` 0 |
| `ConversationRequest` cache TTL object | Only if Code later documents `prompt_cache_options` | omitted |
| Split `ProviderProfile` or endpoint-scoped `native_web_search` | Code Responses `web_search=live` must not mark Platform as native search | Platform stays false |
| `video_url` content part | Code models accept video on Chat; `k3-256k` must still reject | ignored by adapters that don’t serialize it |
| `OPENGROK_KIMI_CODE_API_BASE_URL` | Shared override currently retargets both services | Platform env unchanged |

Do **not** add `ModelProvider::KimiCode`. Isolation is already
`KimiApiEndpoint` + auth scope + trusted hosts.

## 7. Verification

Isolated home. Package-scoped only. No `cargo build` of the full workspace.

```sh
export OPENGROK_HOME=/tmp/opengrok-kimi-code-parity
mkdir -p "$OPENGROK_HOME"

cargo check --locked -p xai-grok-sampling-types
cargo check --locked -p xai-grok-sampler
cargo check --locked -p xai-grok-shell
cargo check --locked -p xai-grok-pager

cargo test --locked -p xai-grok-sampler --lib kimi_
cargo test --locked -p xai-grok-sampler --test test_actor -- kimi_chat_request
cargo test --locked -p xai-grok-shell --lib kimi_models
cargo test --locked -p xai-grok-shell --lib embedded_kimi_code_catalog
cargo test --locked -p xai-grok-shell --lib stored_keys_are_isolated_by_service
cargo test --locked -p xai-grok-shell --test test_sampling_client -- reasoning_content
cargo test --locked -p xai-grok-pager --lib pending_kimi
# if names differ:
cargo test --locked -p xai-grok-pager --lib kimi_code
```

Do not run workspace-wide `cargo test`. Do not hit live `api.kimi.com` in CI.
Do not write real keys into fixtures.

`cargo fmt` only on files you own if the tree is dirty with other slices.

## 8. Out of scope

- Kimi Platform (`kimi-k3`, Moonshot hosts, `MOONSHOT_API_KEY`, Formula tools)
- Codex OAuth, `prompt_cache_key`, sticky turn state
- xAI `x-grok-*` headers and xAI-only export reopen
- Code Mode `exec`/`wait`
- User-guide tutorials (unless lead assigns)
- Enabling Responses/Messages on `ProviderProfile::KIMI`
- Fireworks-hosted `kimi-k2.7-code` / `fireworks:kimi-k3` rows
- Spoofing official Kimi CLI identity

## 9. Handoff template

```markdown
### Slice Completion: slice-04-kimi-code (Kimi Code)

1. **Owned Files Modified**:
   - `docs/agents/provider-parity/research/kimi-code.md`
   - `docs/agents/provider-parity/guides/kimi-code.md`
   - (implementation wave) list every Rust path actually touched

2. **Target Build & Test Evidence**:
   - Command: `cargo check --locked -p xai-grok-shell` (exit 0)
   - Tests: paste the focused `cargo test --locked -p …` lines and pass counts

3. **Shared File Integration / Glue Required** (if any):
   - Quote the exact `ProviderProfile` / `ConversationRequest` / adapter
     default the lead must add. Do not attach Codex dialect.

4. **Invariants Preserved**:
   - `kimi_code::api_key` never sent to Moonshot hosts
   - `kimi::api_key` never sent to `api.kimi.com` / `api.kimi.ai` `/coding/v1`
   - Adapters credential-free; no `x-grok-*`; export boundary remains denied
   - Chat Completions only unless the lead landed Responses glue
```
