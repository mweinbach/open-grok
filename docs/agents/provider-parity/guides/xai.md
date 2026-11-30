# xAI — implementation fix guide

For a later implementation sub-agent that has **not** seen the research chat.
Read this file end-to-end, then [`../research/xai.md`](../research/xai.md).
Do **not** edit other providers. Do **not** send Codex OAuth, Codex compact
blobs, or `x-grok-*` headers off the xAI profile. Provider identity comes from
model metadata (`ModelProvider::Xai` / `ProviderProfile::XAI`).

Public docs fetched 2026-11-30 (vendor currently brands as SpaceXSI):
[docs.x.ai](https://docs.x.ai/docs) / [llms.txt](https://docs.x.ai/llms.txt).

## 1. Mission

Bring Open Grok’s xAI provider (`ModelProvider::Xai`, adapter `XaiProvider`,
profile `XAI`) in line with the 2026 SpaceXSI / xAI public API:

- **Responses is the primary wire** (`ResponsesDialect::Xai`). Chat Completions
  is deprecated and **cannot carry encrypted reasoning**.
- **Automatic prefix cache** plus sticky routing via `prompt_cache_key` **and**
  `x-grok-conv-id` (same string; body wins if both set).
- **`store: false`** + replay **`reasoning.encrypted_content`** every turn
  (already in `SamplingClient::apply_response_defaults`; keep it).
- Optional **`POST /v1/responses/compact`** (xAI unary compact, **not** Codex
  Remote Compaction V2).
- Hosted tools the API actually documents: `web_search`, `x_search`,
  `code_interpreter`, `file_search` / collections, later `image_generation` /
  remote `mcp`. Native `tool_search` is **undocumented** — deny-list the
  function name, probe before productizing.
- Catalog fallback that includes **`grok-4.7`** once confirmed live; keep
  Code Mode **FunctionEnvelope**; keep xAI services **Allowed**.

Do this without leaking `x-grok-*` to other profiles, without inferring
provider from `grok-*` slugs, and without falling back to `~/.grok`.

## 2. Invariants

Copy of the product invariants, plus xAI-specific:

1. Provider identity comes from **model metadata**, never a slug or URL.
2. Three independent axes: `ApiBackend` × `ProviderProfile` × `AuthScheme`/`BearerResolver`.
3. Adapters in `xai-grok-sampler/src/provider.rs` stay **credential-free**.
4. Credentials, catalogs, caches, hosted tools, and opaque history **must not cross** providers.
5. Explicit model API key wins over built-in OAuth.
6. `$OPENGROK_HOME` / `~/.opengrok` only — never `~/.grok`.
7. Plan-mode edit gating stays in the shell tool path, not only the permission manager.
8. Hooks fail open; they are not the security boundary.
9. Root `Cargo.toml` is generated; edit per-crate manifests only.
10. xAI-denying profiles close the monotonic export boundary (`ever_used_codex` field name is frozen). xAI itself **must not** close that boundary (`XaiServicePolicy::Allowed`).
11. **xAI-specific:** `x-grok-*` request metadata (`RequestMetadataPolicy::XGrokHeaders`) is emitted **only** when the active profile uses that policy. Codex / Custom / StandardHeadersOnly stay clean.
12. **xAI-specific:** encrypted reasoning (`reasoning.encrypted_content`) and xAI `compaction` items are **xAI-only**. Never replay them on Codex, Custom, Messages, or Chat Completions.
13. **xAI-specific:** `HostedTool::XSearch` is dialect-scoped (`HostedToolDialect::Xai`). OpenAI dialect must continue to drop it.
14. **xAI-specific:** Code Mode on xAI stays `FunctionEnvelope` (`exec` JSON function with required `source`, plus `wait`). Do not switch to Codex native custom grammar.
15. **xAI-specific:** session bearer / `xai::api_key` / `XAI_API_KEY` go only to `https` hosts that are `x.ai` or `*.x.ai` (`is_xai_api_url`). Loopback and cleartext never receive the session token.
16. **xAI-specific:** do **not** send a client function named `tool_search` (or `tool_describe`) on xAI — the name is reserved and can 400.
17. **xAI-specific:** do not enable hosted remote MCP with local MCP credentials.
18. **xAI-specific:** `grok-4.7` Fast is not a public API id — do not add it to the public catalog.

## 3. Owned paths

Implementer **may** edit:

- `crates/codegen/xai-grok-sampler/src/provider.rs` — **only** `XaiProvider`, `apply_x_grok`, the `ResponsesDialect::Xai` arm of `prompt_cache_key`, `apply_session_affinity_headers` if you add an xAI branch, and tests whose names contain `xai` / `x_grok` / `XaiProvider`
- `crates/codegen/xai-grok-models/default_models.json` — **only** objects whose `id`/`model` is `grok-*` (today `grok-4.6`, `grok-4.5`; plus a new `grok-4.7` row if WI-5 lands)
- `crates/codegen/xai-grok-shell/src/session/tool_surface.rs` — xAI-gated branches and xAI tests only (`ModelProvider::Xai` / `HostedToolDialect::Xai`)
- `crates/codegen/xai-grok-shell/src/session/code_mode.rs` — only if a test proves FunctionEnvelope on xAI is broken (do not change Codex NativeCustomGrammar)
- `crates/codegen/xai-grok-shell/src/agent/builder.rs` — xAI hosted-tool insertion only
- `crates/codegen/xai-grok-shell/src/agent/models.rs` — live `/v1/models` ingest for **xAI** rows (do not retouch Codex/Kimi/etc. branches)
- New tests next to the above (`#[cfg(test)]` modules or `xai_*` filters)

**Glue for the coordinating lead** (describe the exact patch in the handoff;
do **not** edit unless the lead assigns the file):

- `crates/codegen/xai-grok-sampling-types/src/types.rs` — `ProviderProfile::XAI` comments, optional `requires_encrypted_reasoning` / `responses_only` flag
- `crates/codegen/xai-grok-sampling-types/src/conversation.rs` — `HostedTool` variants, `extra_tool_entries`, `CreateResponse` mapping
- `crates/codegen/xai-grok-sampling-types/src/tool_overrides.rs` — `WebSearchOptions` / `XSearchOptions` new fields
- `crates/codegen/xai-grok-sampler/src/client.rs` — `compact_codex_conversation` generalization, `apply_response_defaults`
- `crates/codegen/xai-grok-sampler/src/stream/responses.rs` — new hosted-tool event types beyond the latent `code_interpreter` handler
- `crates/codegen/xai-grok-shell/src/session/acp_session_impl/turn.rs` — `x_grok_conv_id` vs `cache_affinity_id`
- `crates/codegen/xai-grok-shell/src/session/compaction.rs` + `helpers/session_compact.rs`
- `crates/codegen/xai-grok-shell/src/session/persistence.rs` — `cache_affinity_id` comment
- `crates/codegen/xai-chat-state/src/request_builder.rs` — only if `prompt_cache_key` must be filled here instead of the adapter (prefer the adapter)
- Pager settings / user-guide for new hosted-tool toggles
- `docs/agents/providers.md` / `docs/provider-architecture.md`

Do **not** edit: sibling `research/*.md` / `guides/*.md`, Codex auth, other
provider catalogs, root `Cargo.toml`, `_wave-manifest.md`, `_research-rubric.md`.

## 4. Prerequisite reading (in order)

1. `docs/agents/provider-parity/_research-rubric.md`
2. `docs/agents/provider-parity/research/xai.md`
3. `docs/provider-architecture.md`
4. `docs/agents/providers.md`
5. `.agents/skills/change-open-grok-provider/SKILL.md`
6. `crates/codegen/xai-grok-sampler/src/provider.rs` (`XaiProvider`, `ProviderRequestHeaders::apply_x_grok`, `prompt_cache_key` default)
7. `crates/codegen/xai-grok-sampler/src/client.rs` (`apply_response_defaults`, `compact_codex_conversation`)
8. `crates/codegen/xai-grok-sampling-types/src/conversation.rs` (`HostedTool`, `extra_tool_entries`)
9. `crates/codegen/xai-grok-shell/src/session/acp_session_impl/turn.rs` (search `x_grok_conv_id` / `cache_affinity_id`)
10. `crates/codegen/xai-grok-shell/src/session/tool_surface.rs`

Vendor URLs (re-fetch; do not invent):

- https://docs.x.ai/developers/model-capabilities/text/comparison (Responses vs Chat Completions)
- https://docs.x.ai/developers/advanced-api-usage/prompt-caching
- https://docs.x.ai/developers/advanced-api-usage/prompt-caching/maximizing-cache-hits
- https://docs.x.ai/developers/advanced-api-usage/prompt-caching/multi-turn
- https://docs.x.ai/developers/advanced-api-usage/context-compaction
- https://docs.x.ai/developers/tools/overview
- https://docs.x.ai/developers/tools/web-search
- https://docs.x.ai/developers/tools/x-search
- https://docs.x.ai/developers/tools/code-execution
- https://docs.x.ai/developers/grok-4-7
- https://docs.x.ai/developers/models
- https://docs.x.ai/developers/model-capabilities/text/best-practices

## 5. Work items

Do these in order. Commit each tested unit. Isolated `OPENGROK_HOME`. Skip a
work item if a live probe 400s the field and record the status in the test
name. Prefer catalog metadata over slugs.

### WI-1 — Fail-closed Chat Completions for xAI reasoning models (P0)

**Acceptance:**

- A `ModelInfo` with `provider = Xai` and a reasoning-capable catalog row
  (`supports_reasoning_effort == true`, or live effort menu non-empty) **cannot**
  be sampled on `ApiBackend::ChatCompletions`. Rebuild / send path either
  remaps to `ApiBackend::Responses` with a user-visible notice **or** fails
  closed with a clear error naming encrypted reasoning.
- Embedded `grok-4.5` / `grok-4.6` (and `grok-4.7` if present) stay
  `api_backend: "responses"`.
- Non-reasoning xAI ids, if the live catalog still has any Chat Completions
  rows, continue to work on Chat Completions.
- Codex / DeepSeek / Custom Chat Completions paths are unchanged.

**Files (owned):** `agent/models.rs` (xAI ingest), `default_models.json` grok
rows (verify only). **Glue:** session rebuild validation in `turn.rs` /
`types.rs` — give the lead a `ProviderProfile` or `ModelInfo` flag such as
`requires_encrypted_reasoning: true` (default false for every other profile).

**Sketch:**

```text
// Do NOT key off "grok-4" in the slug.
if info.provider == ModelProvider::Xai
    && info.supports_reasoning_effort
    && info.api_backend == ApiBackend::ChatCompletions
{
    // fail-closed or remap to Responses
}

// SamplingClient::apply_response_defaults already:
//   store = false
//   include += ReasoningEncryptedContent
// Keep that for every Xai Responses request.
```

**Tests:**

```sh
cargo test --locked -p xai-grok-shell -- xai
cargo test --locked -p xai-grok-sampling-types -- ProviderProfile::XAI
cargo check --locked -p xai-grok-shell
```

Add a unit test that a synthetic xAI Chat Completions + reasoning-effort row
is rejected or remapped; a Custom Chat Completions reasoning row is not.

**Swappable:** gate on `ModelProvider` + catalog `supports_reasoning_effort`,
not on the string `grok`. Other providers keep Chat Completions.

---

### WI-2 — xAI `prompt_cache_key` + fork affinity on `x-grok-conv-id` (P1)

**Acceptance:**

- An xAI Responses request body includes `"prompt_cache_key":"<affinity>"`
  where `<affinity>` is `x_grok_cache_affinity_id` if set, else session id.
- The HTTP header `x-grok-conv-id` is **the same string** (body wins per
  vendor docs if they ever diverge — they must not).
- A verbatim same-model fork that inherited `cache_affinity_id` from the
  parent sends **parent** affinity, not the child session id.
- Codex still uses its existing `prompt_cache_key` path; Custom still sends
  neither xAI headers nor the xAI key.
- Existing test `prompt_cache_and_event_policy_follow_provider_profile` is
  **updated**: `xai.prompt_cache_key(...)` is `Some(id)`, not `None`.

**Files (owned):** `sampler/src/provider.rs` (`prompt_cache_key` match arm for
`ResponsesDialect::Xai` — copy the Codex arm; it is already credential-free).
**Glue:** `turn.rs` so `x_grok_conv_id` is set from `cache_affinity_id` when
present (today it is always the session id, then affinity is stamped into a
**different** field). `client.rs` `apply_response_defaults` already copies
`adapter.prompt_cache_key(id)` — no change if the adapter returns `Some`.

**Sketch:**

```rust
// ProviderAdapter::prompt_cache_key — change Xai from None to:
ResponsesDialect::Xai | ResponsesDialect::Codex => Some(conversation_id.into()),

// turn.rs (glue):
let sticky = cache_affinity_id.as_deref().unwrap_or(session_id);
build_request(..., sticky, req_id); // this becomes x-grok-conv-id
request.x_grok_cache_affinity_id = Some(sticky.into());
// prompt_cache_key filled later from adapter + sticky
```

Do **not** implement this by stuffing the key in `xai-chat-state`’s
`request_builder.rs` (`prompt_cache_key: None` is correct there; the adapter
owns the dialect policy).

**Tests:**

```sh
cargo test --locked -p xai-grok-sampler -- prompt_cache_and_event_policy_follow_provider_profile
cargo test --locked -p xai-grok-sampler --test test_actor -- xai
cargo test --locked -p xai-grok-shell -- x_grok_conv
```

Add an actor fixture: xAI Responses JSON has `prompt_cache_key` equal to the
conversation id; Codex fixture still has it; a Custom Responses fixture does
not grow `x-grok-*` headers.

**Swappable:** one adapter hook, already on `ProviderAdapter`. Other dialects
keep their match arms (`None` for OpenAi/DeepSeek/Meta).

---

### WI-3 — xAI remote compact `POST /v1/responses/compact` (P1)

**Acceptance:**

- When the active dialect is `ResponsesDialect::Xai` and compaction is
  requested while the transcript still fits the context window,
  Open Grok may call `POST {base}/responses/compact` with the current input
  items and receive `{ type: "compaction", encrypted_content }` as
  `output[0]`.
- That item is stored and replayed **only** on subsequent xAI Responses
  turns (new prefix). Codex compact blobs never appear on xAI and vice versa.
- If the payload does not fit, or the endpoint 404/400s, fall back to the
  existing local Grok Build summary compact (today’s path).
- `compact_codex_conversation` either grows a dialect argument or a sibling
  `compact_xai_conversation` — **no** `x-codex-beta-features` header on xAI.

**Files:** **Glue** — `sampler/src/client.rs` (`compact_codex_conversation` is
Codex-gated today: `"responses/compact is available only for the Codex
Responses provider"`). `shell/src/session/compaction.rs`. New item type in
`sampling-types` if xAI’s `compaction` is not the existing Codex compact
carrier.

**Sketch (for the lead):**

```text
ProviderAdapter::supports_remote_compact(self) -> bool
  Xai, Codex: true
  others: false

SamplingClient::compact_conversation(dialect, items, model, key)
  POST /v1/responses/compact
  Xai: no Codex beta headers; parse output[0].type == "compaction"
  Codex: existing V2 / beta path unchanged

// Persistent item must be tagged with ModelProvider::Xai
// Cross-provider rebuild: drop + plaintext fallback
```

Vendor: at most **one** compaction item per request; it must already fit;
re-compact of a compacted thread is allowed.

**Tests:**

```sh
cargo test --locked -p xai-grok-sampler -- compact
cargo test --locked -p xai-grok-shell -- compact
```

Hermetic: mock 200 with a `compaction` item and assert the next xAI request
starts with that item and still has `prompt_cache_key`. Mock 400 → local
summary path. Codex compact tests still pass.

**Swappable:** `ProviderAdapter` hook default `false`. Do not reuse Codex
streaming compact.

---

### WI-4 — Hosted `code_interpreter` (opt-in) (P1)

**Acceptance:**

- Default Grok Build sessions still use **client** bash/code tools; they do
  **not** emit `{"type":"code_interpreter"}`.
- When a setting / toolset flag is on **and** `HostedToolDialect::Xai`, the
  Responses `tools` array contains `{"type":"code_interpreter"}`.
- Stream events `response.code_interpreter_call.*` (already parsed in
  `stream/responses.rs`) surface as a hosted-tool card, not a dropped event.
- OpenAI / Codex dialects never emit this variant unless their own catalog
  says so (default: no).

**Files (owned):** `tool_surface.rs`, `agent/builder.rs`. **Glue:** add
`HostedTool::CodeInterpreter` to `conversation.rs` + `extra_tool_entries`:

```rust
HostedTool::CodeInterpreter => {
    entries.push(serde_json::json!({"type": "code_interpreter"}));
}
```

Compile-fail every `match tool` (including OpenAI dialect filter that should
**drop** this variant the same way it drops `XSearch`).

**Tests:**

```sh
cargo test --locked -p xai-grok-sampling-types -- extra_tool_entries
cargo test --locked -p xai-grok-sampler --test test_actor -- code_interpreter
cargo test --locked -p xai-grok-shell -- tool_surface
```

**Swappable:** new `HostedTool` variant; dialect filter is the swap point.

---

### WI-5 — Embedded catalog: `grok-4.7` fallback (P1)

**Acceptance:**

- Offline picker includes `grok-4.7` with `provider` defaulting to xAI,
  `api_backend: "responses"`, `context_window: 500000`,
  `supports_backend_search: true`, `supports_reasoning_effort: true`,
  efforts `low` / `medium` / `high` (default) / `xhigh`.
- **Only if** a captured live `GET https://api.x.ai/v1/models` payload (save
  under the test fixture, no secrets) lists `grok-4.7`. If live does not list
  it, **do not** add a synthetic row.
- Do **not** add `grok-4.7-fast` / Fast. Do not rename `grok-4.6` away until
  live `default` says otherwise.
- Re-evaluate `grok-4.5.supports_backend_search` against the same live
  payload (today embedded `false`). Change only if live metadata says search
  is supported — never because the slug looks like Grok.

**Files (owned):** `default_models.json` grok objects; `agent/models.rs` tests
for xAI fallback merge.

**Tests:**

```sh
cargo test --locked -p xai-grok-shell -- default_models
cargo test --locked -p xai-grok-shell -- grok-4
```

**Swappable:** rows are `ModelInfo` data. No slug-based `if model.starts_with("grok")` in other providers.

---

### WI-6 — Web Search / X Search option coverage (P1)

**Acceptance:**

- `WebSearchOptions` can serialize, in addition to domain filters:
  - `enable_image_understanding: bool`
  - `enable_image_search: bool`
  - `user_location: { type: "approximate", country?, city?, region?, timezone? }`
- `XSearchOptions` can serialize, in addition to `from_date` / `to_date`:
  - `allowed_x_handles` / `excluded_x_handles` (max 20, exclusive)
  - `enable_image_understanding` / `enable_video_understanding`
- Domain cap remains 5 and mutually exclusive (already tested).
- OpenAI dialect still emits only the fields it supports (drop unknown keys
  in the OpenAI mapper, not at the struct).
- Config knobs live under `[toolset.web_search]` / `[toolset.x_search]` and
  default to unset (API defaults).

**Files:** **Glue** `tool_overrides.rs` (compile-fail destructure). Owned:
xAI tests asserting JSON shape:

```json
{"type":"web_search","filters":{"allowed_domains":["x.ai"]},
 "enable_image_understanding":true}
{"type":"x_search","allowed_x_handles":["grok"],"from_date":"2026-01-01"}
```

**Tests:**

```sh
cargo test --locked -p xai-grok-sampling-types -- WebSearchOptions
cargo test --locked -p xai-grok-sampling-types -- XSearchOptions
```

**Swappable:** options structs are shared; dialect mapper chooses keys.

---

### WI-7 — Deny-list native `tool_search` function name; optional probe (P1)

**Acceptance:**

- On `ModelProvider::Xai`, the client tool list never contains a function
  named `tool_search` or `tool_describe` (rename or omit the BM25 meta-tool
  if it would collide).
- A follow-up probe (implementer-run, isolated key) of
  `{"type":"tool_search"}` on Responses is recorded:
  - 200 + useful deferred loading → file a glue request for
    `HostedTool::ToolSearch` (do **not** ship it in the same PR as the
    denylist without the lead).
  - 400 / ignored → leave Missing; denylist stays.

**Files (owned):** `tool_surface.rs`.

**Tests:**

```sh
cargo test --locked -p xai-grok-shell -- tool_search
```

Assert xAI tool names exclude `tool_search`. Assert Codex/Custom unchanged.

**Swappable:** denylist keyed on `ModelProvider::Xai` (or a profile flag
`reserved_hosted_tool_names`).

---

### WI-8 — Optional hosted `file_search` / collections (P1, after WI-4 glue)

**Acceptance:**

- Empty config → no `file_search` tool (today’s behavior).
- `[toolset.collections] ids = ["…"]` on an xAI Responses session emits
  `{"type":"file_search","vector_store_ids":["…"],"max_num_results":? }`.
- Collection ids are user-configured, never inferred. Other providers ignore
  the config.

**Files:** **Glue** `HostedTool::FileSearch { vector_store_ids, max_num_results }`.
Owned: config resolve + builder.

**Tests:** sampling-types `extra_tool_entries` + shell config test.

**Swappable:** `HostedTool` variant + dialect allowlist.

---

### WI-9 — Hosted Responses `image_generation` (P1 capability, later)

Do **not** start this until WI-1..WI-3 land. Client Imagine
(`ImageGenerationProvider::Grok`) stays the default image tool.

**Acceptance (when scheduled):** opt-in `{"type":"image_generation"}` with
optional `action` auto/generate/edit; stream `image_generation_call` items;
do not send Codex Images headers.

**Out of this first implementer pass** unless the lead explicitly adds it.

---

### WI-10 — Hosted remote MCP (explicit non-goal unless assigned)

Never copy the local MCP allowlist to `{"type":"mcp","server_url":…}`. If a
future slice adds hosted MCP, it is a **separate** allowlist of URLs the user
opted to send to xAI.

## 6. Shared-abstraction changes

Give these exact diffs to the coordinating lead. Other providers get **default
no-ops**.

| Addition | Default for non-xAI | Why |
| --- | --- | --- |
| `ProviderAdapter::prompt_cache_key` returns `Some` for `ResponsesDialect::Xai` (same as Codex) | Other dialects unchanged (`None` for OpenAi/DeepSeek/Meta) | Vendor sticky key; adapter already owns this |
| Optional `ProviderAdapter::supports_remote_compact(&self) -> bool` | `false` | Stop hard-coding Codex in `compact_codex_conversation` |
| Optional `ProviderProfile` / `ModelInfo` `requires_encrypted_reasoning: bool` | `false` | Fail-closed Chat Completions without slug matching |
| `HostedTool::CodeInterpreter` | Dialect filter drops it except `HostedToolDialect::Xai` (and later others) | Shared enum, not an xAI-only JSON fork in the shell |
| `HostedTool::FileSearch { vector_store_ids, max_num_results }` | Dropped unless dialect + config | Same |
| `WebSearchOptions` / `XSearchOptions` new fields | Serialize only on Xai dialect; OpenAI mapper ignores | Compile-fail destructure already required |
| Persistent compact item tagged `ModelProvider::Xai` | Cross-provider rebuild strips it | Opaque history isolation |
| Reserved function names on a profile (`tool_search`) | Empty list | Avoid 400s without special-casing in every tool pack |

Do **not** add xAI fields onto `ConversationRequest` that other adapters must
remember to strip; put policy on `ProviderAdapter` / dialect enums.

## 7. Verification

Package-scoped only. Isolated home. Do not run workspace-wide `cargo test`.
Do not format unrelated files if the tree is dirty.

```sh
export OPENGROK_HOME=/tmp/opengrok-xai-parity
mkdir -p "$OPENGROK_HOME"

cargo check --locked -p xai-grok-sampler
cargo check --locked -p xai-grok-sampling-types
cargo check --locked -p xai-grok-shell

cargo test --locked -p xai-grok-sampler -- prompt_cache_and_event_policy_follow_provider_profile
cargo test --locked -p xai-grok-sampler --test test_actor -- xai
cargo test --locked -p xai-grok-sampling-types -- extra_tool_entries
cargo test --locked -p xai-grok-sampling-types -- WebSearchOptions
cargo test --locked -p xai-grok-shell -- x_grok
cargo test --locked -p xai-grok-shell -- tool_surface
```

If you touch grok catalog rows:

```sh
cargo test --locked -p xai-grok-shell -- grok-4
```

CLI smoke (no live key required):

```sh
./bin/open-grok-dev --version
```

Hermetic live-key tests are **optional** and must use a throwaway
`OPENGROK_HOME`. Do not commit `auth.json`, session dumps, or API keys.

Confirm:

1. xAI Responses JSON has `store: false`, `include` contains
   `reasoning.encrypted_content`, and (after WI-2) `prompt_cache_key`.
2. Request headers include `x-grok-conv-id` equal to that key; a Codex
   fixture has **zero** `x-grok-*` headers.
3. `HostedTool::XSearch` still omitted on OpenAI dialect.
4. Code Mode on xAI is still FunctionEnvelope (`exec` + `source`).

## 8. Out of scope

- Codex OAuth, Codex Remote Compaction V2, `x-codex-turn-state`, native custom `exec`.
- Kimi / Fireworks / DeepSeek / Gemini / OpenRouter / Custom catalogs.
- Anthropic Messages cache_control (xAI public API is not Messages).
- Chat Completions `deferred: true` polling API.
- WebSocket Responses mode.
- Changing idle timeout / temperature defaults globally (P2; file a follow-up).
- Hosted remote MCP using local MCP secrets.
- Public catalog entry for grok-4.7 Fast.
- Pager chrome except a settings toggle required by WI-4/WI-8.
- User-guide tutorials (link, do not duplicate).
- Root `Cargo.toml`.
- `~/.grok`.

## 9. Handoff template

Copy this into the completion message for the coordinating lead:

```markdown
### Slice Completion: slice-01-xai (xAI provider parity)

1. **Owned Files Modified**:
   - `crates/codegen/xai-grok-sampler/src/provider.rs`
   - `crates/codegen/xai-grok-models/default_models.json` (grok-* rows only)
   - `crates/codegen/xai-grok-shell/src/session/tool_surface.rs`
   - (list every owned path actually touched)

2. **Target Build & Test Evidence**:
   - Command: `cargo check --locked -p xai-grok-sampler` (exit 0)
   - Command: `cargo check --locked -p xai-grok-shell` (exit 0)
   - Tests: `cargo test --locked -p xai-grok-sampler --test test_actor -- xai` (N passed)
   - Tests: `cargo test --locked -p xai-grok-sampler -- prompt_cache_and_event_policy_follow_provider_profile` (N passed)
   - Tests: `cargo test --locked -p xai-grok-shell -- tool_surface` (N passed)
   - `OPENGROK_HOME` used: `/tmp/opengrok-xai-parity`

3. **Shared File Integration / Glue Required** (if any):
   ```rust
   // Example — replace with the exact patch:
   // ProviderAdapter::prompt_cache_key: ResponsesDialect::Xai => Some(id.into())
   // HostedTool::CodeInterpreter => json!({"type":"code_interpreter"})
   // compact_codex_conversation: allow ResponsesDialect::Xai with a distinct item tag
   ```

4. **Invariants Preserved**:
   - Adapters remain credential-free.
   - No `x-grok-*` on Codex/Custom fixtures.
   - Encrypted reasoning / xAI compaction items not replayed off xAI.
   - `XSearch` still dropped on OpenAI dialect.
   - Code Mode FunctionEnvelope unchanged.
   - xAI services still Allowed (`ever_used_codex` not closed by xAI).
   - No `~/.grok`; no secrets in the diff.
```
