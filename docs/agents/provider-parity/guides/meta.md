# Meta API — implementation fix guide

**For:** a later implementation sub-agent that has **not** seen the research chat.  
**Research:** [`../research/meta.md`](../research/meta.md)  
**Wave:** provider parity (this file is the executable contract). **No Rust in the research wave.**

---

## 1. Mission

Bring Open Grok’s `ModelProvider::Meta` path in line with **Meta Model API 2026** (`https://api.meta.ai/v1`, docs at `https://dev.meta.ai/docs`) while keeping Meta isolated from xAI, Codex, and every other profile.

Three outcomes:

1. **Stateless Responses that actually match the vendor:** `store: false`, `include: ["reasoning.encrypted_content"]`, replay encrypted `reasoning` items, stop deleting `prompt_cache_key` / retention.
2. **Catalog that can select the models Meta ships:** curated ∩ live includes Spark **1.3** (default), contributor 1.3, Wonder, Ember; fail closed on empty intersection; effort menus include `minimal`/`max` where documented.
3. **Cache + tools:** session `prompt_cache_key`, optional `24h` retention, keep native `web_search`, leave Chat Completions/Messages/Code Mode grammar/Codex OAuth/xAI headers off.

Do not invent Llama endpoints. Do not copy `patch_deepseek_responses_request` blindly — Meta now supports the fields DeepSeek strips.

---

## 2. Invariants

Copy of the product invariants, plus Meta-specific ones:

1. Provider identity comes from **model metadata**, never a slug or URL (`muse-spark-1.3` on a custom host is still `provider = "custom"`).
2. Three independent axes: `ApiBackend` × `ProviderProfile` × `AuthScheme`/`BearerResolver`.
3. Adapters in `xai-grok-sampler/src/provider.rs` stay **credential-free**.
4. Credentials, catalogs, caches, hosted tools, and opaque history **must not cross** providers.
5. Explicit model API key wins over built-in OAuth (Meta has no OAuth).
6. `$OPENGROK_HOME` / `~/.opengrok` only — never `~/.grok`.
7. Plan-mode edit gating stays in the shell tool path.
8. Hooks fail open; they are not the security boundary.
9. Root `Cargo.toml` is generated; edit per-crate manifests only.
10. xAI-denying profiles close the monotonic export boundary (`ever_used_codex` field name is frozen).

**Meta-specific**

11. Auth scope is only `meta::api_key` + env `META_API_KEY`. Never `MODEL_API_KEY` as a second store. Never Codex/xAI tokens.
12. Stored keys leave the process only for `https://api.meta.ai`. `OPENGROK_META_API_BASE_URL` may redirect the **environment** key only.
13. Default history mode is **client replay**, not `previous_response_id`.
14. Encrypted Meta `reasoning` items are Meta-local. Strip them on cross-provider switch and before auxiliary summarizers.
15. Contributor slugs may train Meta models — never default, always labeled.
16. Code Mode stays `FunctionEnvelope` unless a live 400 proves otherwise. Do not set `NativeCustomGrammar`.
17. Do not enable Chat Completions or Messages on `ProviderProfile::META`.
18. Do not send `x-grok-*`, Codex session/thread/turn-state headers, or xAI hosted X-search on Meta.
19. Hosted Image (`muse-image-1.0`) must not receive `web_search` if added later (vendor 400). Out of scope here.
20. Function names: at most one dot; when `web_search` is present, never `browser.search|open|find`.

---

## 3. Owned paths

**This Meta implementation slice may edit:**

- `crates/codegen/xai-grok-shell/src/meta_models.rs`
- `crates/codegen/xai-grok-models/default_models.json` (Meta rows only; do not restyle unrelated models)
- `crates/codegen/xai-grok-sampler/src/provider.rs` — **only** `patch_meta_responses_request`, the Meta arm of `prompt_cache_key`, and tests named `meta_*` / Meta cases inside existing table tests
- `crates/codegen/xai-grok-shell/src/agent/config.rs` — only if a Meta catalog merge/authoritativeness test must change (`merge_remote_provider_partition` behavior for empty Meta ∩)
- Focused tests next to those files (including `meta_models.rs` `#[cfg(test)]`)

**Glue for the coordinating lead (describe the diff; do not land unless the lead assigned the file):**

- `crates/codegen/xai-grok-sampling-types/src/types.rs` — `ProviderProfile::META` flags if a shared `forwards_prompt_cache_key` / `stateless_store_false` / `encrypted_reasoning_include` field is added
- `crates/codegen/xai-grok-sampling-types/src/conversation.rs` — `CreateResponse.include` must be a **merge** of web-search includes **and** `reasoning.encrypted_content` for dialects that opt in; `store: Some(false)` for Meta
- `crates/codegen/xai-grok-shell/src/session/tool_surface.rs` — `tool_search` / `defer_loading` (cross-provider)
- `crates/codegen/xai-grok-pager/docs/user-guide/05-configuration.md` — Meta model list / env key copy
- `docs/provider-architecture.md` / `docs/agents/providers.md` — factual cache/store sentences
- Pager Settings contributor warning chrome

**Do not touch:** Codex auth, xAI adapters, other `*_models.rs`, root `Cargo.toml`.

---

## 4. Prerequisite reading (in order)

1. `docs/agents/provider-parity/research/meta.md` (this slice’s gap analysis)
2. `docs/provider-architecture.md` (Meta paragraph + axes)
3. `docs/agents/providers.md` (isolation rule 7, adapter table)
4. `crates/codegen/xai-grok-sampling-types/src/types.rs` — `ProviderProfile::META`, `ModelProvider::Meta`
5. `crates/codegen/xai-grok-sampler/src/provider.rs` — `patch_meta_responses_request`, `patch_deepseek_responses_request` (contrast), tests `meta_responses_*`
6. `crates/codegen/xai-grok-shell/src/meta_models.rs`
7. `crates/codegen/xai-grok-sampling-types/src/conversation.rs` — `From<&ConversationRequest> for CreateResponse` (`include` / `store` / `prompt_cache_key` / `reasoning.summary`)
8. Vendor: [Responses](https://dev.meta.ai/docs/protocols/responses), [Prompt caching](https://dev.meta.ai/docs/prompt-caching), [Reasoning](https://dev.meta.ai/docs/reasoning), [Tool calling](https://dev.meta.ai/docs/tool-calling) (tool_search section), [Search grounding](https://dev.meta.ai/docs/search-grounding), [Choose a model](https://dev.meta.ai/docs/choose-a-model)
9. `.agents/skills/change-open-grok-provider/SKILL.md`

---

## 5. Work items

### 5.1 Stateless Responses: `store: false` + encrypted reasoning replay

**Acceptance**

- A Meta `patch_responses_request` body contains `"store": false`.
- `include` is an array that **contains** `"reasoning.encrypted_content"` (and does not drop web-search include entries if present).
- `input` **keeps** items with `"type": "reasoning"` that have `encrypted_content`; items that are summary-only with no ciphertext may still be dropped or rewritten.
- Every kept reasoning item has `"summary"` (use `[]` if empty).
- A reasoning item is never immediately followed by `role: user|system|developer` without an assistant/`function_call` in between (insert a minimal assistant message if needed).
- `previous_response_id` is still absent.
- Test `meta_responses_preserves_supported_effort_and_drops_unsupported_state` is **rewritten** so it no longer asserts `include`/`store`/reasoning-item removal. Rename it to describe the new contract.

**Files:** `provider.rs` (`patch_meta_responses_request`); **glue** `conversation.rs` if `include` is currently “web search XOR nothing”.

**Sketch**

```text
patch_meta_responses_request(body):
  body["store"] = false
  include = body["include"] as array or []
  ensure include contains "reasoning.encrypted_content"
  # do NOT remove prompt_cache_key / retention (see 5.3)
  # do NOT retain()-drop type==reasoning
  for reasoning item in input:
    if summary missing: summary = []
  repair_reasoning_ordering(input)
  # summary: stop deleting reasoning.summary (see 5.5)
```

Shared builder today:

```rust
include: req.hosted_tools.iter().any(WebSearch).then_some(vec![WebSearchCallActionSources]),
store: None,
```

Lead glue: build `include` as `Vec<IncludeEnum>` always for Meta (encrypted content ± search). DeepSeek must continue to strip `include`.

**Tests**

```sh
cargo test --locked -p xai-grok-sampler --lib meta_responses
```

Add cases: (a) encrypted reasoning survives; (b) `store` is false; (c) `include` unions encrypted + web-search; (d) reasoning-only turn gets a dummy assistant; (e) DeepSeek still strips `include`/`store`.

**Swappable:** dialect hook `ResponsesDialect::Meta` only. Custom `OpenAi` dialect keeps `store: false` without forcing Meta’s encrypted include if the BYO host 400s — do not fold Meta into `patch_openai_responses_request`.

---

### 5.2 Catalog: Spark 1.3 / Wonder / Ember + authoritativeness

**Acceptance**

- `CURATED_META_MODELS` and matching `default_models.json` rows exist for:
  - `meta:muse-spark-1.3` (default-looking description; `supports_backend_search`; context `1048576`; efforts include `max`; default effort `high`)
  - `meta:muse-spark-1.3-contributor` (no `max`; labeled contributor)
  - keep 1.2, 1.1, 1.2-contributor (context 1048576; default effort `high`)
  - `meta:muse-wonder-1.0` (efforts include `max`; default `high` in UI)
  - `meta:muse-ember-1.0` (efforts include `max`; default `high`)
- `catalog_from_wire` still intersects on **slug**. A live list of `{muse-spark-1.3, muse-wonder-1.0}` yields exactly those curated keys, not Image/SAM.
- **Empty intersection:** `is_authoritative()` must not leave stale 1.2 rows pretending to be live. Prefer: authoritative empty → remove Meta partition from the picker (or keep last good catalog) **and** emit a warning string. Do **not** keep withdrawn slugs after a successful HTTP 200 whose ids do not intersect.
- `wire_catalog_preserves_curated_capabilities` updated; add `wire_catalog_intersects_spark_1_3_and_wonder`.
- No `muse-image-*` / `muse-voice-*` / `sam-*` in curated.

**Files:** `meta_models.rs`, `default_models.json` (Meta objects only).

**Sketch:** extend `CuratedMetaModel` with optional `reasoning_efforts` / `default_effort` / `contributor: bool` so 1.3 vs 1.2 vs contributor do not share one `meta_reasoning_efforts()`.

**Tests**

```sh
cargo test --locked -p xai-grok-shell --lib meta_models
```

If catalog merge lives in `agent/config.rs`, add a unit test next to `merge_remote_provider_partition` for “Meta remote empty after 200 → no stale defaults” — that function is shared; keep the change provider-gated (`provider == Meta`) or ask the lead to generalize.

**Swappable:** still `ModelEntry.info.provider = Meta` + `api_backend = Responses`. Identity from metadata.

---

### 5.3 Prompt cache key + retention

**Acceptance**

- `provider_adapter(Meta).prompt_cache_key(Some("sess")) == Some("sess")`.
- After patch, body has `"prompt_cache_key": "<affinity>"` when the shared request set one.
- `prompt_cache_retention` is either omitted or `"24h"`; never a Codex-only value.
- xAI/DeepSeek/Custom tests still expect **no** Meta-style key on those adapters (DeepSeek still strips).
- No `session-id` / `thread-id` / `x-codex-turn-state` / `x-grok-*` on Meta requests.

**Files:** `provider.rs` `prompt_cache_key` match arm (today Meta is grouped with DeepSeek/Xai/OpenAi → `None`). **Glue** if the lead prefers `ProviderProfile.forwards_prompt_cache_key` instead of matching dialect.

**Sketch (request JSON)**

```json
{
  "model": "muse-spark-1.3",
  "store": false,
  "include": ["reasoning.encrypted_content"],
  "prompt_cache_key": "<session affinity id>",
  "prompt_cache_retention": "24h",
  "reasoning": { "effort": "high" },
  "input": [ "...stable prefix..." ]
}
```

**Tests**

```sh
cargo test --locked -p xai-grok-sampler --lib prompt_cache_and_event_policy
cargo test --locked -p xai-grok-sampler --lib meta_responses
```

Update `prompt_cache_and_event_policy_follow_provider_profile` Meta assertions.

**Swappable:** reuse `ConversationRequest.prompt_cache_key` / session `prompt_cache_affinity_id()`. Do not add a Meta-only header.

---

### 5.4 Effort menus and `max` on the wire

**Acceptance**

- Spark 1.3 / Wonder / Ember: picker includes `minimal, low, medium, high, xhigh, max`. Default **high**.
- Spark 1.1 / 1.2 / contributor: no `max`; default **high** (not medium).
- `patch_meta_responses_request` with `ResponsesRequestPolicy.local_effort = Some(Max)` writes `"effort": "max"` (not `xhigh`).
- `Ultra` is not advertised; if it arrives, map to `max` on 1.3/Wonder/Ember and `xhigh` otherwise.
- `None` is never sent (vendor 400).

**Files:** `meta_models.rs`, `default_models.json`, `patch_meta_responses_request` (needs `ResponsesRequestPolicy` — today Meta ignores `policy`. Change the call site in `patch_responses_request` to `patch_meta_responses_request(request_body, policy)` mirroring DeepSeek).

**Tests:** table of effort → wire string; 1.2 body never contains `"max"` even if policy says Max (clamp to `xhigh`).

```sh
cargo test --locked -p xai-grok-sampler --lib meta_responses
cargo test --locked -p xai-grok-sampling-types --lib
```

**Swappable:** `ReasoningEffort` already has `Minimal`/`Max`. Do not change `to_responses_api()` globally (that would affect Codex/OpenAI). Remap only in the Meta patch.

---

### 5.5 Keep `reasoning.summary` for Meta

**Acceptance**

- Meta patch no longer `reasoning.remove("summary")`.
- DeepSeek patch still removes summary.
- If the shared builder always sets `concise`, that is acceptable; `auto` is also documented.

**Files:** `patch_meta_responses_request` only.

**Tests:** `request_patching_is_selected_only_by_provider_adapter` Meta arm currently asserts `summary` is none — **flip** that assertion.

---

### 5.6 Hosted search includes + `web_search_call` replay

**Acceptance**

- With hosted `web_search` on a Meta request, `include` contains both `reasoning.encrypted_content` and the existing web-search include enum(s).
- Client function names `browser.search`, `browser.open`, `browser.find` are renamed or rejected when Meta hosted search is in the same `tools` array (400 per vendor).
- Replaying a prior `web_search_call` in `input` does not 400 in unit tests (id optional / null).

**Files:** Meta patch + **glue** `conversation.rs` `raw_responses_input_replacements` if Meta should pass through `BackendToolKind` web search the same way xAI does for X-search — prefer reusing the shared web_search wire value, not a Meta fork.

**Tests:** sampler request snapshot with `HostedTool::web_search`.

**Swappable:** `HostedToolDialect::OpenAi` already declared.

---

### 5.7 (Lead-owned, specified here) `tool_search` / `defer_loading`

**Acceptance (once lead lands shared types)**

- When the effective tool list is large (threshold TBD by lead, e.g. MCP-heavy), Meta requests include exactly one `{"type":"tool_search"}` and `defer_loading: true` on cold tools.
- Hot tools (exec/wait, bash, edit) stay eager.
- Combining `tool_search` with `text.format` json_schema is forbidden (vendor 400).
- Namespace wrapper for names with two or more dots.

**Files:** sampling-types hosted tool enum + `tool_surface.rs` (**lead**). Meta slice only passes the fields through (no strip).

**Swappable:** new `HostedTool::ToolSearch { execution: Server }` default no-op on providers whose docs lack it.

---

### 5.8 Contributor labeling (minimal)

**Acceptance**

- Contributor model `name`/`description` contain a clear “may be used to train Meta models” phrase.
- Default picker model is Spark **1.3** standard, never contributor.

**Files:** `CURATED_META_MODELS` strings; user-guide is lead glue.

---

### 5.9 Isolation regression (must stay green)

**Acceptance**

- `validate_backend(ChatCompletions)` and `Messages` still `Err` for Meta.
- `sends_doom_loop_opt_in() == false`
- `supports_turn_state(Responses) == false`
- Stored key does not resolve on `https://proxy.example/v1`
- 401 does not call xAI or Codex refresh
- Code Mode transport remains `FunctionEnvelope`

**Tests**

```sh
cargo test --locked -p xai-grok-sampler --lib prompt_cache_and_event_policy
cargo test --locked -p xai-grok-shell --lib stored_meta_and_wafer
cargo test --locked -p xai-grok-sampling-types --lib
```

---

## 6. Shared-abstraction changes

Ask the lead to add **defaults that no-op** for other providers:

| Addition | Why | Default for others |
| --- | --- | --- |
| `CreateResponse.include` built as a **set** (encrypted reasoning ± web-search includes) gated by dialect | Today it is “web search or None”, and Meta patch deletes the whole key | DeepSeek: still strip. Codex/xAI: keep current. Custom OpenAI: optional encrypted include already used for ZDR replay |
| `store: Some(false)` when dialect is Meta (or profile flag `zero_retention_store: true`) | Omitting the field means Meta **stores** | Custom already relies on `store: false` surviving; DeepSeek strips `store` entirely — keep stripping |
| `ProviderAdapter::prompt_cache_key` true for Meta (or `ProviderProfile.forwards_prompt_cache_key`) | Avoid hard-coding Codex-only | Codex stays session id; DeepSeek/xAI stay None |
| `HostedTool::ToolSearch` + `defer_loading` on function tools | Vendor-native deferred load | Providers without docs ignore/strip |
| Per-model reasoning menus already exist on `ModelInfo` — use them; do **not** add a new effort enum | — | — |

Do **not** add Meta fields to `ConversationRequest` if `prompt_cache_key`, `reasoning_effort`, `hosted_tools`, and reasoning items already cover the wire.

---

## 7. Verification

Isolated home:

```sh
export OPENGROK_HOME=/tmp/opengrok-meta-parity
```

Package-scoped only:

```sh
cargo check --locked -p xai-grok-sampler
cargo check --locked -p xai-grok-shell
cargo check --locked -p xai-grok-sampling-types

cargo test --locked -p xai-grok-sampler --lib meta_responses
cargo test --locked -p xai-grok-sampler --lib prompt_cache_and_event_policy
cargo test --locked -p xai-grok-sampler --lib request_patching_is_selected
cargo test --locked -p xai-grok-shell --lib meta_models
cargo test --locked -p xai-grok-shell --lib stored_meta_and_wafer
cargo test --locked -p xai-grok-sampling-types --lib
```

If pager login tests are in the same change:

```sh
cargo test --locked -p xai-grok-pager -- dashboard /login meta
```

Do **not** run workspace-wide `cargo test`. Do not format unrelated files. No live `META_API_KEY` required for unit tests; do not commit keys.

Live smoke (optional, only if the user provides a key in the environment — never log it):

```sh
# GET https://api.meta.ai/v1/models should list muse-spark-1.3
# POST /v1/responses with store=false, include encrypted, prompt_cache_key set
# second turn: cached_tokens > 0 and reasoning item accepted
```

---

## 8. Out of scope

- Muse Image, Voice Transcribe, SAM, Files API uploads, native `computer` driver
- Enabling Chat Completions or Messages backends
- Switching Code Mode to `NativeCustomGrammar` or Meta `type: custom` (revisit only after a live 400 on FunctionEnvelope)
- Codex OAuth, xAI Imagine, Perplexity as Meta’s default search
- Remote compaction / `previous_response_id` session store
- User-guide prose unless the lead assigns `05-configuration.md`
- Other providers’ `patch_*_responses_request` behavior except to prove DeepSeek still strips

---

## 9. Handoff template

```markdown
### Slice Completion: slice-07-meta (Meta API)

1. **Owned Files Modified**:
   - `crates/codegen/xai-grok-shell/src/meta_models.rs`
   - `crates/codegen/xai-grok-models/default_models.json` (Meta rows)
   - `crates/codegen/xai-grok-sampler/src/provider.rs` (`patch_meta_responses_request`, Meta tests)
   - (list any other owned paths actually touched)

2. **Target Build & Test Evidence**:
   - Command: `cargo check --locked -p xai-grok-sampler` (exit 0)
   - Command: `cargo check --locked -p xai-grok-shell` (exit 0)
   - Tests: `cargo test --locked -p xai-grok-sampler --lib meta_responses` (exit 0)
   - Tests: `cargo test --locked -p xai-grok-shell --lib meta_models` (exit 0)
   - Tests: `cargo test --locked -p xai-grok-sampling-types --lib` (exit 0)

3. **Shared File Integration / Glue Required** (if any):
   - `conversation.rs`: merge `include` for `reasoning.encrypted_content` + web-search includes when dialect is Meta
   - `types.rs`: optional `forwards_prompt_cache_key` / `zero_retention_store` on `ProviderProfile` (default no-op)
   - `tool_surface.rs`: `HostedTool::ToolSearch` + `defer_loading` (default strip/ignore)
   - user-guide `05-configuration.md`: Spark 1.3 default, contributor warning
   - `docs/provider-architecture.md`: Meta is stateless via explicit `store: false` + encrypted replay, and **does** send `prompt_cache_key`

4. **Invariants Preserved**:
   - Meta adapter remains credential-free
   - `meta::api_key` / `META_API_KEY` never sent off `api.meta.ai` for stored keys
   - No `x-grok-*`, no Codex OAuth/headers, no `previous_response_id` default
   - `xai_services: Denied`; encrypted reasoning not exported
   - Code Mode still `FunctionEnvelope`
   - Chat Completions / Messages still rejected
   - Contributor is not the default model
```
