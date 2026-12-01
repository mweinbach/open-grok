# DeepSeek direct — implementation fix guide

For a later implementation sub-agent that has **not** seen the research chat.
Read this file end-to-end, then `docs/agents/provider-parity/research/deepseek.md`.
Do **not** edit other providers. Do **not** send Codex/xAI credentials, cache
keys, turn-state, or `x-grok-*` headers. Provider identity comes from model
metadata.

## 1. Mission

Bring Open Grok’s DeepSeek direct provider (`ModelProvider::DeepSeek`) in line
with the 2026 DeepSeek API: canonical id `deepseek-flash` (V4.1-Flash) on
stateless Responses, `deepseek-v4-pro` still valid, **automatic prefix cache**
(no `prompt_cache_key`), **Flash hosted tools** `deepseek_web_search` /
`deepseek_read_url` (OpenAI `web_search` is ignored on Flash), optional Pro
Responses + OpenAI `web_search`, Flash client `tool_search`, Chat
`json_object` coercion, vision flags, `none` reasoning, and Chat cache
telemetry — while keeping API-key isolation, FunctionEnvelope Code Mode, and
the xAI export boundary closed.

## 2. Invariants

Copy of the product invariants, plus DeepSeek-specific:

1. Provider identity comes from **model metadata**, never a slug or URL.
2. Three independent axes: `ApiBackend` × `ProviderProfile` × `AuthScheme`/`BearerResolver`.
3. Adapters in `xai-grok-sampler/src/provider.rs` stay **credential-free**.
4. Credentials, catalogs, caches, hosted tools, and opaque history **must not cross** providers.
5. Explicit model API key wins over built-in OAuth (DeepSeek has no OAuth).
6. `$OPENGROK_HOME` / `~/.opengrok` only — never `~/.grok`.
7. Plan-mode edit gating stays in the shell tool path.
8. Hooks fail open; they are not the security boundary.
9. Root `Cargo.toml` is generated; edit per-crate manifests only.
10. xAI-denying profiles close the monotonic export boundary (`ever_used_codex` field name is frozen).
11. **DeepSeek-specific:** UI-stored `deepseek::api_key` is sent only to `https://api.deepseek.com`. `DEEPSEEK_API_KEY` may follow `OPENGROK_DEEPSEEK_API_BASE_URL`.
12. **DeepSeek-specific:** never inherit Codex `prompt_cache_key`, session/thread headers, `x-codex-turn-state`, OAuth, or remote compact.
13. **DeepSeek-specific:** never emit OpenAI `{type: web_search}` on Flash; never emit `type: custom` except `apply_patch`; Code Mode `exec` stays a **function** with required `source`.
14. **DeepSeek-specific:** live `/models` stays fail-closed for unknown ids after alias mapping; do not scrape Fireworks/RunInfra DeepSeek slugs into this catalog.

## 3. Owned paths

Implementer may edit:

- `crates/codegen/xai-grok-shell/src/deepseek_models.rs`
- `crates/codegen/xai-grok-sampler/src/provider.rs` — **only** `DeepSeekProvider`, `patch_deepseek_responses_request`, and DeepSeek-named tests in that file
- `crates/codegen/xai-grok-sampler/tests/test_actor.rs` — DeepSeek cases only (`deepseek_flash_responses_uses_stateless_wire_and_provider_key` and any new DeepSeek tests)
- `crates/codegen/xai-grok-shell/src/session/tool_surface.rs` — DeepSeek tests / DeepSeek branches already gated on `ModelProvider::DeepSeek`
- `crates/codegen/xai-grok-models/default_models.json` — the two `deepseek:*` rows only

**Glue for the coordinating lead** (describe the patch in the handoff; do not
edit unless the lead assigns it):

- `crates/codegen/xai-grok-sampling-types/src/types.rs` (`ProviderProfile`, `Usage` aliases, optional `HostedToolDialect::DeepSeek`)
- `crates/codegen/xai-grok-sampling-types/src/conversation.rs` (`extra_tool_entries`, hosted-tool mapping)
- `crates/codegen/xai-grok-shell/src/tools/config.rs` (`WebSearchSourceConfig::default_for` DeepSeek → Native)
- `crates/codegen/xai-grok-shell/src/model_image_input.rs` (Pro text-only)
- `crates/codegen/xai-grok-pager/src/settings/defs.rs` (search-source help text)
- `crates/codegen/xai-grok-pager/docs/user-guide/11-custom-models.md`
- `docs/agents/providers.md` / `docs/provider-architecture.md`

Do **not** edit sibling provider catalogs, Codex auth, or root `Cargo.toml`.

## 4. Prerequisite reading (in order)

1. `docs/agents/provider-parity/research/deepseek.md`
2. `docs/provider-architecture.md`
3. `docs/agents/providers.md` (DeepSeek isolation rule 6)
4. `docs/code-mode-port.md` (FunctionEnvelope vs custom)
5. `.agents/skills/change-open-grok-provider/SKILL.md`
6. `crates/codegen/xai-grok-shell/src/deepseek_models.rs`
7. `DeepSeekProvider` + `patch_deepseek_responses_request` in `xai-grok-sampler/src/provider.rs`
8. https://api-docs.deepseek.com/guides/responses_api/ (tools table)
9. https://api-docs.deepseek.com/guides/web_tools/
10. https://api-docs.deepseek.com/quick_start/pricing/ (canonical ids)

## 5. Work items

Do these in order. Commit each tested unit. Isolated `OPENGROK_HOME`.

### WI-1 — Canonical Flash id + live aliases (P0)

**Acceptance:** A live `/models` payload that lists only `deepseek-flash` still
produces catalog key `deepseek:deepseek-v4-flash` (or the chosen stable key)
with `info.model == "deepseek-flash"`. A payload that lists only
`deepseek-v4-flash` still matches. `future-unknown` is still dropped. Pro still
matches `deepseek-v4-pro`. Trusted-host tests still pass.

**Files:** `deepseek_models.rs`, `default_models.json` (`model` field →
`deepseek-flash`; keep the namespaced key unless the lead asks to rename).

**Sketch:**

```text
const FLASH_ALIASES: &[&str] = &[
    "deepseek-flash",
    "deepseek-v4-flash",
    "deepseek-v4-flash-vision-exp",
];
// catalog_from_wire: curated Flash row if any alias ∈ available
// curated.slug (wire id) = "deepseek-flash"
```

Update display name/description off “0731” to V4.1-Flash (1017) per pricing.

**Tests:** extend `wire_catalog_preserves_curated_per_model_capabilities` with
alias-only and canonical-only fixtures.

```sh
cargo test --locked -p xai-grok-shell --lib deepseek_models
```

**Swappable:** still `ModelProvider::DeepSeek` on the `ModelEntry`; slug is
data, not identity.

### WI-2 — Flash hosted tools are DeepSeek-native, not OpenAI `web_search` (P0)

**Acceptance:** A Flash Responses request with Native search declares
`{"type":"deepseek_web_search"}` and `{"type":"deepseek_read_url"}`, and does
**not** contain `"type":"web_search"`. xAI `x_search` still absent. Pro Chat
does not declare OpenAI `web_search`. Function tools unchanged.

**Files:** `deepseek_models.rs` (search kind / `supports_backend_search`
semantics), DeepSeek branches in tool mapping. If mapping lives in
`conversation.rs` `extra_tool_entries`, **stop** and give the lead this glue:

```text
// Suggested HostedToolDialect addition (lead-owned):
// enum HostedToolDialect { Xai, OpenAi, DeepSeek }
// DeepSeek maps HostedTool::WebSearch → two JSON entries:
//   {"type":"deepseek_web_search"}
//   {"type":"deepseek_read_url"}
// and must not emit OpenAI web_search.
// ProviderProfile::DEEPSEEK.hosted_tool_dialect = Some(DeepSeek)
//   OR per-model override: Flash uses DeepSeek dialect, Pro Responses uses OpenAi.
```

Until that glue lands, a DeepSeek-only adapter hook that rewrites `request_body["tools"]`
in `patch_deepseek_responses_request` is allowed **only if** it keys off a
request field the Flash model already sets (e.g. model id / a policy flag the
lead adds). Do not rewrite tools for Meta/Codex.

**Tests:** rewrite `deepseek_flash_responses_uses_stateless_wire_and_provider_key`
to assert DeepSeek tool types; add a negative assertion for `"type":"web_search"`.

```sh
cargo test --locked -p xai-grok-sampler --test test_actor -- deepseek_flash_responses
cargo test --locked -p xai-grok-shell --lib tool_surface::tests::deepseek
```

**Swappable:** hosted tool JSON is dialect data on `HostedToolDialect` / profile,
not a slug check in the shell.

**Replay (same WI or follow-up):** when Flash web tools run, pass
`server_tool_calls` / encrypted `signature` blocks back unchanged on the next
turn (vendor URL-read restore). If `ConversationItem` cannot carry them yet,
file that as lead glue rather than stuffing Codex `encrypted_content`.

### WI-3 — Reasoning menu includes Off (`none`) (P1)

**Acceptance:** Curated Flash and Pro `reasoning_efforts` include
`ReasoningEffort::None` labeled Off, plus low/high/max; default remains high.
`patch_deepseek_responses_request` already maps `None → "none"` — keep that.
Chat Completions sends `reasoning_effort: "none"` (thinking omitted follows
effort per vendor; do **not** send Z AI `thinking` objects).

**Files:** `deepseek_reasoning_efforts()` in `deepseek_models.rs`,
`default_models.json` `reasoning_efforts` arrays.

**Tests:** existing capability test’s effort vec.

```sh
cargo test --locked -p xai-grok-shell --lib deepseek_models
cargo test --locked -p xai-grok-sampler --lib deepseek_responses_normalizes_effort
```

**Swappable:** uses existing `ReasoningEffort::None`.

### WI-4 — Chat `json_schema` → `json_object` (P1)

**Acceptance:** `DeepSeekProvider::sanitize_chat_request` on a request with
`response_format.type = json_schema` rewrites to `{ "type": "json_object" }`.
Responses path is unchanged in this WI. Other providers’ sanitizers untouched.

**Files:** `provider.rs` `DeepSeekProvider::sanitize_chat_request`.

**Sketch:** if `request.response_format` is JSON-schema, replace with json_object.
Keep `reasoning_effort`. Continue stripping `model_id` and `service_tier`.

**Tests:** new unit next to `deepseek_strips_internal_message_model_ids`.

```sh
cargo test --locked -p xai-grok-sampler --lib deepseek_strips
```

**Swappable:** sanitizer hook on `ProviderAdapter`; default no-op.

### WI-5 — Chat cache-hit telemetry (P1)

**Acceptance:** A Chat Completions usage object
`{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"prompt_cache_hit_tokens":6}`
yields `TokenUsage.cached_prompt_tokens == 6` on the DeepSeek Chat path.
Responses mapping unchanged.

**Files:** prefer lead glue on `types.rs` `Usage`:

```rust
// optional alias, default 0
#[serde(default, alias = "prompt_cache_hit_tokens")]
```

Only add the alias if it cannot mis-parse other vendors. Otherwise parse in
the Chat Completions stream when `provider == DeepSeek`.

**Tests:** sampler chat-completions usage fixture tagged DeepSeek.

```sh
cargo test --locked -p xai-grok-sampler --lib <new filter>
```

**Swappable:** `TokenUsage.cached_prompt_tokens` remains the telemetry field.

### WI-6 — Vision flags (P1)

**Acceptance:** Pro (`deepseek-v4-pro`) is text-only (`model_accepts_images == false`
or catalog `input_modalities` without `image`). Flash (`deepseek-flash`) accepts
images. A `read_file` of a PNG on Pro returns the existing text-only error
string.

**Files:** `deepseek_models.rs` if `ModelInfo` already has a modality field;
otherwise lead glue in `model_image_input.rs`:

```text
is_text_only if slug is deepseek-v4-pro
Flash aliases accept images
```

**Tests:** unit tests beside the GLM-5 matcher or DeepSeek catalog tests.

```sh
cargo test --locked -p xai-grok-shell --lib model_image_input
```

**Swappable:** catalog/modality on `ModelInfo`, not a URL check.

### WI-7 — Enrich live `/models` metadata (P1)

**Acceptance:** Wire parse includes optional `name`, `context_window`,
`max_output_tokens`, `input_modalities`, `effort.supported_levels`,
`effort.default_level`. Positive windows override curated constants. Missing
fields keep curated defaults. Unknown ids still dropped.

**Files:** `deepseek_models.rs` `DeepSeekWireModel`.

**Tests:** fixture with extra fields; fixture with ids only (today’s shape).

```sh
cargo test --locked -p xai-grok-shell --lib deepseek_models
```

### WI-8 — Optional: Pro on Responses (P1, after WI-1/WI-2)

**Acceptance:** If implemented, curated Pro `api_backend = Responses`,
`supports_backend_search = true` with **OpenAI** `web_search` (not DeepSeek
web tools). Flash still DeepSeek web tools. Code Mode FunctionEnvelope available
on Pro. Stateless patch still applied. No Codex headers.

**Files:** `CURATED_DEEPSEEK_MODELS` Pro row, `default_models.json`, actor test
for Pro Responses (effort `high`, `web_search` present, `deepseek_web_search`
absent).

**Skip** if the lead wants Pro to remain Chat until V4.1-Pro ships. Pricing
still lists Pro as a distinct model as of 2026-11-30.

### WI-9 — Flash client `tool_search` (P1, after WI-2)

**Acceptance:** When Open Grok has deferred/described tools on Flash Responses,
the request includes
`{"type":"tool_search","execution":"client"}` (or the exact vendor shape in
the current Responses guide). The model’s `tool_search_call` is answered with
`tool_search_output` containing function definitions. `execution: "server"` is
never sent. Chat Completions path does not declare `tool_search`. Pro ignores
it — do not send it there.

**Files:** tool surface / code mode (may be lead glue via a `ToolDiscovery`
profile flag). Responses stream must accept `tool_search_call` items (DeepSeek
is **strict** on unknown events).

**Tests:** sampler request capture + stream fixture.

```sh
cargo test --locked -p xai-grok-sampler --test test_actor -- deepseek
cargo test --locked -p xai-grok-shell --lib tool_surface
```

**Swappable:** `ProviderProfile` / per-model discovery flag, default none for
other providers.

### WI-10 — Default search source Native (P1, after WI-2 works)

**Acceptance:** `WebSearchSourceConfig::default_for(DeepSeek)` is `Native`.
DeepSeek-only users (no xAI key) get Flash DeepSeek web tools, not “no search”.
xAI/Perplexity remain explicit overrides.

**Files:** lead-owned `tools/config.rs`. Provide the one-line change in the
handoff. Update `agent_rebuild.rs` tests that currently expect DeepSeek default
to xAI.

### WI-11 — Isolation regressions (always on)

Keep and extend:

- Stored key rejected on non-`api.deepseek.com`
- No `x-grok-*` on the wire
- No `prompt_cache_key` / `store` / `previous_response_id` / `include`
- No Codex lite header
- 401 does not refresh
- `raw_responses_input_replacements(DeepSeek)` empty for xAI/Codex opaques
- FIFO key update still pauses queues (existing pager tests — do not rewrite
  unrelated cases)

```sh
cargo test --locked -p xai-grok-sampler --lib prompt_cache_and_event_policy_follow_provider_profile
cargo test --locked -p xai-grok-shell --lib deepseek_models
```

## 6. Shared-abstraction changes (lead)

Propose these; do not land them unless assigned.

1. **`HostedToolDialect::DeepSeek`** (or per-model `hosted_search_kind`)
   - Flash → `{type: deepseek_web_search}` + `{type: deepseek_read_url}`
   - Pro Responses → existing OpenAI `web_search`
   - Default for everyone else: unchanged
2. **`Usage` Chat alias** `prompt_cache_hit_tokens` → `cached_tokens` if safe
3. **`ToolDiscovery::ClientToolSearch`** on profile/model; DeepSeek Flash
   Responses opts in; others no-op
4. **`ModelInfo` input modalities** filled from live `/models`;
   `model_image_input` reads it
5. **Optional `user` / `user_id` session hash** via a
   `ProviderAdapter::apply_cache_isolation` hook; default no-op; DeepSeek
   implements; never reuse Codex header names
6. **`WebSearchSource::Native` default** for DeepSeek (config.rs)
7. **Do not** set `ProviderBackends.messages = true` in this slice unless a
   follow-up is scheduled; Code Mode remains Responses

## 7. Verification

Package-scoped only. Isolated home:

```sh
export OPENGROK_HOME=/tmp/opengrok-deepseek-parity
mkdir -p "$OPENGROK_HOME"

cargo check --locked -p xai-grok-sampling-types
cargo check --locked -p xai-grok-sampler
cargo check --locked -p xai-grok-shell

cargo test --locked -p xai-grok-shell --lib deepseek_models
cargo test --locked -p xai-grok-sampler --lib deepseek
cargo test --locked -p xai-grok-sampler --test test_actor -- deepseek
cargo test --locked -p xai-grok-shell --lib tool_surface::tests::deepseek
# after WI-4/WI-5:
cargo test --locked -p xai-grok-sampling-types -- json_schema
```

Do not run workspace-wide `cargo test`. Do not format unrelated dirty files.
If pager live-rebind tests are touched, run the focused filter for DeepSeek
API-key update only.

No live DeepSeek HTTP in CI without a secret. Prefer fixtures. If you do a
manual smoke: `DEEPSEEK_API_KEY` + `OPENGROK_HOME` sandbox +
`./bin/open-grok-dev -p "say hi"` on `deepseek-flash`.

## 8. Out of scope

- Kimi / Fireworks / RunInfra / OpenRouter / OpenCode Go DeepSeek-named models
- Codex OAuth, compact V2, turn-state, Responses Lite
- xAI Imagine, X search, `x-grok-*`
- FIM `/beta`, TTS/ASR/OCR, Files API productization, `safety_check`, titles
- Enabling Anthropic Messages as the default coding backend
- Renaming `ever_used_codex`
- User-guide prose unless the lead assigns `11-custom-models.md`
- Root `Cargo.toml`

## 9. Handoff template

```markdown
### Slice Completion: slice-06-deepseek (DeepSeek direct)

1. **Owned Files Modified**:
   - `crates/codegen/xai-grok-shell/src/deepseek_models.rs`
   - `crates/codegen/xai-grok-sampler/src/provider.rs`
   - `crates/codegen/xai-grok-sampler/tests/test_actor.rs`
   - `crates/codegen/xai-grok-models/default_models.json`
   - (list only files you actually changed)

2. **Target Build & Test Evidence**:
   - Command: `cargo check --locked -p xai-grok-sampler` (exit 0)
   - Command: `cargo check --locked -p xai-grok-shell` (exit 0)
   - Tests: `cargo test --locked -p xai-grok-shell --lib deepseek_models`
   - Tests: `cargo test --locked -p xai-grok-sampler --test test_actor -- deepseek`

3. **Shared File Integration / Glue Required** (if any):
   ```rust
   // Example — HostedToolDialect::DeepSeek in types.rs + extra_tool_entries
   // Example — WebSearchSourceConfig::default_for(DeepSeek) => Native
   ```

4. **Invariants Preserved**:
   - Adapter remains credential-free.
   - No `x-grok-*`, Codex cache/turn-state/OAuth, or `~/.grok`.
   - Flash does not emit OpenAI `web_search`.
   - Code Mode `exec` remains FunctionEnvelope.
   - xAI services stay Denied.
   - Stored keys stay on `api.deepseek.com`.
```
