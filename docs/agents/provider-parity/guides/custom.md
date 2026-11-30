# Custom endpoint — implementation fix guide

For a later sub-agent that has **not** seen the research wave chat. Research:
[`../research/custom.md`](../research/custom.md). Rubric:
[`../_research-rubric.md`](../_research-rubric.md).

## 1. Mission

Keep `ModelProvider::Custom` the **least-privileged BYO profile**: a
user-typed server address speaking Chat Completions, vanilla OpenAI
Responses (`store: false`), or Anthropic Messages (Google AI Studio only if
the wizard/profile contract is reconciled). Make the **default wire
surface portable** so strict clones do not 400, and add **per-row opt-in
knobs** for cache/reasoning features a *real* OpenAI or Anthropic host
could use — without hosted tools, OAuth, Code Mode, `x-grok-*`, hostname
inference, or a Custom credential store.

## 2. Invariants

Copy from the product rubric, plus Custom-specific:

1. Provider identity comes from **model metadata**, never a slug or URL.
2. Three independent axes: `ApiBackend` × `ProviderProfile` ×
   `AuthScheme`/`BearerResolver`.
3. Adapters in `xai-grok-sampler/src/provider.rs` stay **credential-free**.
4. Credentials, catalogs, caches, hosted tools, and opaque history **must
   not cross** providers.
5. Explicit model API key wins over built-in OAuth.
6. `$OPENGROK_HOME` / `~/.opengrok` only — never `~/.grok`.
7. Plan-mode edit gating stays in the shell tool path.
8. Hooks fail open; they are not the security boundary.
9. Root `Cargo.toml` is generated; edit per-crate manifests only.
10. xAI-denying profiles close the monotonic export boundary
    (`ever_used_codex` field name is frozen).
11. **Never infer protocol or auth from hostname.** Only saved
    `api_backend` / `auth_scheme`.
12. **Never follow redirects** on discovery (or inference, if a client is
    added). A key must not leave the host the user typed.
13. **No first-party credential** (xAI session, `XAI_API_KEY`, Codex
    OAuth, `auth.json` scopes) may be sent to a Custom `base_url`.
14. **No hosted tools, native web search, or Code Mode** on Custom. A
    server that needs those is a new `ProviderProfile`, not a Custom knob.
15. Responses stay **stateless**: `store: false`, no `previous_response_id`,
    no `conversation`, no remote compact.
16. Discovery writes **nothing**; `upsert-many` persists only selected rows.
17. Error excerpts are key-redacted.

## 3. Owned paths

This slice may edit:

- `crates/codegen/xai-grok-sampler/src/provider.rs` — `CustomProvider`,
  `patch_openai_responses_request`, Custom adapter tests in the same file.
- `crates/codegen/xai-grok-shell/src/custom_providers.rs`
- `crates/codegen/xai-grok-shell/src/custom_models.rs`
- `crates/codegen/xai-grok-pager/src/views/custom_provider_modal.rs`
- `crates/codegen/xai-grok-pager/src/app/dispatch/custom_provider.rs`
- `crates/codegen/xai-grok-pager/src/app/dispatch/tests/custom_provider.rs`

**Glue for the coordinating lead** (describe the exact patch in §6; do not
land it in this slice unless the lead assigns it):

- `crates/codegen/xai-grok-sampling-types/src/types.rs` (`ProviderProfile::CUSTOM`,
  optional new profile flags)
- `crates/codegen/xai-grok-sampling-types/src/messages.rs` (`CacheControl.ttl`,
  top-level `MessagesRequest.cache_control`)
- `crates/codegen/xai-grok-sampling-types/src/conversation.rs`
  (`build_messages_request` / `apply_cache_breakpoints` gating)
- `crates/codegen/xai-grok-sampling-types/src/types.rs` `ChatCompletionRequest`
  (`prompt_cache_key` if Chat ever forwards it)
- `crates/codegen/xai-grok-sampler/src/client.rs` (`apply_response_defaults`
  always injecting `reasoning.encrypted_content`)
- `crates/codegen/xai-grok-shell/src/agent/config.rs` (`ConfigModelOverride`
  new fields; `resolve_credentials` must stay fail-closed)
- `crates/codegen/xai-grok-pager/docs/user-guide/11-custom-models.md`
  (credential fallback lie; wizard format count)

Do **not** edit root `Cargo.toml`, sibling provider adapters, or
`docs/agents/provider-parity/{README,00-*,01-*,_*}`.

## 4. Prerequisite reading (in order)

1. `docs/agents/provider-parity/_research-rubric.md`
2. `docs/agents/provider-parity/research/custom.md`
3. `docs/provider-architecture.md` — Custom endpoint section
4. `docs/agents/providers.md` — Custom endpoint + pitfalls
5. `crates/codegen/xai-grok-sampling-types/src/types.rs` —
   `ProviderProfile::CUSTOM`, `ResponsesDialect::OpenAi`
6. `crates/codegen/xai-grok-sampler/src/provider.rs` — `CustomProvider`,
   `patch_openai_responses_request`, tests `custom_*`
7. `crates/codegen/xai-grok-shell/src/custom_providers.rs`
8. `crates/codegen/xai-grok-shell/src/custom_models.rs`
9. `crates/codegen/xai-grok-pager/src/views/custom_provider_modal.rs`
10. `.agents/skills/change-open-grok-provider/SKILL.md`

Public specs (do not implement from training data):

- <https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create>
- <https://developers.openai.com/api/reference/resources/responses/methods/create>
- <https://developers.openai.com/api/docs/guides/prompt-caching>
- <https://platform.claude.com/docs/en/api/messages>
- <https://platform.claude.com/docs/en/build-with-claude/prompt-caching>

## 5. Work items

### WI-1 — Portable Custom Responses body (P0)

**Acceptance:** A Custom Responses request JSON has `store: false` and
**does not** contain `include`, `previous_response_id`, `prompt_cache_key`,
`prompt_cache_retention`, `conversation`, `background`, `service_tier`,
or `client_metadata`, unless the row opted into encrypted reasoning (WI-2).
A Codex Responses request is unchanged.

**Files:** `provider.rs` `patch_openai_responses_request`; possibly lead
glue in `client.rs` `apply_response_defaults` if stripping in the patch is
not enough (the include is injected **before** the adapter patch today —
the Custom patch **can** delete `include` itself; prefer that so Codex
keeps the include).

**Sketch:**

```text
fn patch_openai_responses_request(...) {
    // existing field removals, plus:
    body.remove("include"); // default portable; WI-2 re-adds when opted in
    // keep store: false (do not remove; do not set true)
}
```

If `ResponsesRequestPolicy` needs an `include_encrypted_reasoning: bool`,
add it with default `false` and have only Custom honor the default-false;
Codex/xAI paths must keep today's include. That policy field is lead glue
if it changes the struct.

**Tests:**

```sh
cargo test --locked -p xai-grok-sampler -- custom_responses_sends_only_the_vanilla_openai_surface
```

Update that test: after patch, `request.get("include")` is `None`. Add a
sibling test that with the opt-in flag the include is present.

**Swappable:** use `ResponsesRequestPolicy` / dialect `OpenAi`, not a
Custom-only HTTP client fork.

### WI-2 — Per-row `encrypted_reasoning` (opt-in)

**Acceptance:** `[model.<key>] encrypted_reasoning = true` with
`provider = "custom"` and `api_backend = "responses"` restores
`include: ["reasoning.encrypted_content"]`. Omission/false keeps WI-1
portable body. Other providers ignore the field (default no-op).

**Files:** `custom_models.rs` record + TOML; `ConfigModelOverride` (lead);
sampler policy plumbing (lead + Custom patch).

**Sketch:** persist boolean on the row; `SamplerConfig` or
`ResponsesRequestPolicy.include_encrypted_reasoning`. Custom patch:

```json
{ "store": false, "include": ["reasoning.encrypted_content"] }
```

only when the flag is true.

**Tests:** `cargo test --locked -p xai-grok-shell --lib custom_models --
encrypted_reasoning`; sampler adapter test with policy flag true/false.

**Swappable:** `ConversationRequest` does not need a new field if policy
carries it. If a shared field is added, default `None` = provider default.

### WI-3 — Custom Chat: strip `reasoning_effort` by default

**Acceptance:** `CustomProvider::sanitize_chat_request` sets
`reasoning_effort = None` unless the row opt-in
`passthrough_reasoning_effort = true`. `temperature`, function `tools`,
and `tool_choice` still pass. Nested `reasoning` / `thinking` /
`service_tier` / `model_id` stay stripped.

**Files:** `provider.rs` `sanitize_chat_request`; opt-in field same pattern
as WI-2 (`custom_models.rs` + lead `ConfigModelOverride`).

**Sketch:** today the sanitizer **keeps** `reasoning_effort`. Change the
default to drop it. When opt-in, keep it (OpenAI Chat documents the field).

**Tests:** extend `custom_chat_request_keeps_only_the_portable_openai_surface`
to assert `reasoning_effort` is `None`. Add opt-in true case.

**Swappable:** do not add an OpenRouter-style nested `reasoning` object on
Custom.

### WI-4 — Custom Messages: `cache_control` off by default, opt-in ephemeral

**Acceptance:** Custom Messages JSON has **no** `cache_control` keys by
default. With row `cache_control = "ephemeral"` (optional `cache_control_ttl = "5m"|"1h"`),
breakpoints match today's `apply_cache_breakpoints` behavior. OpenCode Go
Messages behavior stays as it is until that slice opts in.

**Files:** lead glue `messages.rs` (`CacheControl.ttl`, optional top-level
`MessagesRequest.cache_control`); `conversation.rs` gate
`apply_cache_breakpoints` on a request/profile flag; Custom row field in
`custom_models.rs`.

**Sketch:** add `ConversationRequest` or mapping context
`messages_cache_control: Option<CacheControlMode>` defaulting to `None`.
`build_messages_request` calls `apply_cache_breakpoints` only when Some.
Custom adapter cannot see the Messages body today — **do not** fork a
Custom messages builder; use the shared flag.

Do **not** emit Anthropic server tools, `tool_search_*`, or `defer_loading`.

**Tests:**

```sh
cargo test --locked -p xai-grok-sampling-types -- apply_cache_breakpoints
cargo test --locked -p xai-grok-sampler -- custom_messages
```

Add a mapping test: Custom-equivalent flag off → no `"cache_control"` in
serde JSON; flag on → ephemeral on system last block + transcript tip.

**Swappable:** the flag is on `ConversationRequest` or `ProviderProfile`
with default "current behavior" for non-Custom Messages (OpenCode Go /
xAI Messages) so this slice does not regress them. **Recommend:** profile
field `messages_cache_control: CacheControlPolicy::{Always, Never, Request}`
with Custom = `Request` defaulting to Never; xAI/OpenCode Go keep Always
until those slices decide.

### WI-5 — Reconcile Google AI Studio on Custom

Pick **one** (lead decides; implementer does not ship both):

**A. Fourth wizard format** (if GAS stays on `CUSTOM`):

- Add `WIRE_FORMATS[3]` `{canonical: "google_ai_studio", auth_scheme: "x_goog_api_key"}`.
- Discovery: paginate `nextPageToken`; parse `name`/`displayName`/`inputTokenLimit`.
- Do not follow redirects; keep `x-goog-api-key`.
- Tests in `custom_providers.rs` + pager `custom_provider.rs`.

**B. Remove GAS from Custom** (if GAS belongs only to `ModelProvider::Gemini`):

- `ProviderProfile::CUSTOM.google_ai_studio = false`.
- Remove `CustomWireFormat::GoogleAiStudio`.
- Keep `custom_models` parsing of `google_ai_studio` **rejected** for
  `provider = "custom"` with a message to use `provider = "gemini"`.
- Wizard stays at three formats.

**Acceptance:** wizard format count matches `ProviderProfile::CUSTOM`
backends and the `ModelProvider::Custom` rustdoc. Hostname still never
selects GAS.

**Default recommendation:** **B** unless product wants a BYO Gemini-compatible
proxy that is not the first-party Gemini profile. A Gemini proxy should
still be an explicit `api_backend` the user picks, never inferred from
`generativelanguage.googleapis.com`.

### WI-6 — Reject Codex-only fields on `provider = "custom"`

**Acceptance:** `normalize_custom_model` with `provider = "custom"` and
`use_responses_lite` or `experimental_supported_tools` set returns an
error naming those fields as Codex-only. Codex upsert tests in
`custom_models.rs` still pass.

**Files:** `custom_models.rs` only.

**Tests:** `cargo test --locked -p xai-grok-shell --lib custom_models`.

### WI-7 — Isolation regression locks (no behavior change if already true)

**Acceptance:** existing tests still pass:

- Discovery: no redirect follow; Messages `x-api-key` + version; Chat/Responses Bearer; no key in error text.
- Adapter: `prompt_cache_key(Some("session")) == None`; `hosted_tool_dialect == None`; Code Mode Unsupported; `xai_services` denied; `supports_turn_state` false; `x-grok-*` stripped on Messages headers.
- Credentials: Custom + empty own key does not attach session/`XAI_API_KEY` (`resolve_credentials` / trusted-host list).

**Tests:**

```sh
cargo test --locked -p xai-grok-shell --lib custom_providers
cargo test --locked -p xai-grok-shell --lib custom_models
cargo test --locked -p xai-grok-sampler -- custom_provider
```

### WI-8 — Optional `prompt_cache_key = "session"` (P1, after WI-1)

**Acceptance:** Default still omits `prompt_cache_key`. Row
`prompt_cache_key = "session"` on Custom Responses sets the **body** key
to the local session id (same string Codex would have used internally,
**without** Codex affinity headers). Chat Completions remains without the
field unless lead adds it to `ChatCompletionRequest` (default skip for
every other Chat provider).

**Do not** send `session-id` / `thread-id` / `x-client-request-id`.

**Files:** `CustomProvider::prompt_cache_key` currently returns `None` via
dialect. Either a Custom override that reads config (adapter must stay
credential-free — pass a boolean on `ResponsesRequestPolicy`) or keep
`None` and let the client copy from `ConversationRequest.prompt_cache_key`
**without** the OpenAi dialect deleting it when the policy says keep.

Today `patch_openai_responses_request` **removes** `prompt_cache_key`.
Opt-in = skip that removal.

**Tests:** adapter test with policy `forward_prompt_cache_key: true` keeps
the key; default still strips. Codex tests unchanged.

## 6. Shared-abstraction changes (lead glue)

Exact additions other providers should default as no-ops:

1. **`ResponsesRequestPolicy`**
   - `include_encrypted_reasoning: Option<bool>` — `None` = today's
     per-dialect default (xAI/Codex keep include; OpenAi/Custom default
     false after WI-1).
   - `forward_prompt_cache_key: bool` — default `false`; Codex path
     already sets the key via `prompt_cache_key()`.

2. **`ProviderProfile` (optional, better than Custom-only ifs)**
   - `messages_cache_control: MessagesCacheControlPolicy` enum
     `{ InheritAlways, Never, RowOptIn }` with
     `CUSTOM = RowOptIn`, existing Messages users `InheritAlways`.
   - Do **not** add `hosted_tool_dialect` or Code Mode on Custom.

3. **`CacheControl`**
   - Optional `ttl: Option<String>` (`"5m"` | `"1h"`), skip_serializing if
     None. Non-Custom Messages keep omitting ttl (Anthropic default 5m).

4. **`MessagesRequest.cache_control`**
   - Optional top-level automatic cache (Anthropic 2026). Default None.
     Custom opt-in may set `{type: "ephemeral"}` **instead of** four block
     markers if we choose automatic mode later. First implementation should
     reuse block markers (already written) rather than inventing automatic
     mode.

5. **`ConfigModelOverride` / `[model.<key>]`**
   - `encrypted_reasoning: Option<bool>`
   - `passthrough_reasoning_effort: Option<bool>`
   - `cache_control: Option<String>` (`"ephemeral"`)
   - `cache_control_ttl: Option<String>`
   - `prompt_cache_key: Option<String>` (`"session"` only; reject other
     values so users cannot stuff hostnames)
   - All default None = current non-Custom behavior.

6. **`SamplingClient::apply_response_defaults`**
   - If the include injection stays global, Custom's patch must delete it
     (WI-1). Prefer **not** making `apply_response_defaults` provider-
     branched beyond what already exists; dialect patch is the right seam.

7. **User guide `11-custom-models.md`**
   - Delete session / `XAI_API_KEY` from Custom credential resolution.
   - Document the opt-in knobs. Document Responses `store: false`.
   - Align wizard format list with WI-5.

## 7. Verification

Isolated home:

```sh
export OPENGROK_HOME=/tmp/opengrok-custom-parity
mkdir -p "$OPENGROK_HOME"
```

Package-scoped only:

```sh
cargo check --locked -p xai-grok-sampling-types
cargo check --locked -p xai-grok-sampler
cargo check --locked -p xai-grok-shell
cargo check --locked -p xai-grok-pager

cargo test --locked -p xai-grok-shell --lib custom_providers
cargo test --locked -p xai-grok-shell --lib custom_models
cargo test --locked -p xai-grok-sampler -- custom_provider
cargo test --locked -p xai-grok-pager -- custom_provider
```

If sampling-types glue landed:

```sh
cargo test --locked -p xai-grok-sampling-types -- cache_control
```

Do **not** run workspace `cargo test` or `cargo build` unless the lead
asks. Format only owned files if `git status` shows sibling edits.

Manual (no provider creds required): wizard still opens via `/provider`;
discovery against a local stub still refuses redirects (existing tokio
tests). Do not send real keys.

## 8. Out of scope

- Implementing OpenAI hosted `web_search` / `code_interpreter` / MCP on
  Custom.
- Anthropic server tools, `tool_search`, `defer_loading`.
- Code Mode `exec`/`wait`.
- `previous_response_id` / `store: true` / Conversations API / remote
  compact.
- Codex OAuth, xAI session, or a `custom::api_key` `auth.json` scope.
- Inferring Chat vs Responses vs Messages from the URL.
- Fireworks schema normalization, OpenRouter nested `reasoning`, Z AI
  `thinking`, Gemini effort remaps.
- Editing user-guide unless the lead assigns `11-custom-models.md`.
- Neighbor provider adapters and Settings chrome beyond the wizard format
  list in WI-5.

## 9. Handoff template

```markdown
### Slice Completion: slice-14-custom (Custom endpoint)

1. **Owned Files Modified**:
   - `crates/codegen/xai-grok-sampler/src/provider.rs`
   - `crates/codegen/xai-grok-shell/src/custom_providers.rs`
   - `crates/codegen/xai-grok-shell/src/custom_models.rs`
   - `crates/codegen/xai-grok-pager/src/views/custom_provider_modal.rs`
   - `crates/codegen/xai-grok-pager/src/app/dispatch/custom_provider.rs`
   - `crates/codegen/xai-grok-pager/src/app/dispatch/tests/custom_provider.rs`

2. **Target Build & Test Evidence**:
   - Command: `cargo check --locked -p xai-grok-sampler` (exit 0)
   - Command: `cargo check --locked -p xai-grok-shell` (exit 0)
   - Tests: `cargo test --locked -p xai-grok-shell --lib custom_providers`
   - Tests: `cargo test --locked -p xai-grok-shell --lib custom_models`
   - Tests: `cargo test --locked -p xai-grok-sampler -- custom_provider`
   - Tests: `cargo test --locked -p xai-grok-pager -- custom_provider`

3. **Shared File Integration / Glue Required** (if any):
   ```rust
   // Suggested ProviderProfile / ConversationRequest / ConfigModelOverride fields:
   // see guides/custom.md §6. Lead applies; this slice only consumes them.
   ```

4. **Invariants Preserved**:
   - No hostname→protocol inference.
   - No redirect follow on discovery.
   - No first-party credentials to Custom base_url.
   - No hosted tools / Code Mode / x-grok-* / previous_response_id.
   - Adapters remain credential-free.
   - `ever_used_codex` monotonic export boundary still closes.
```
