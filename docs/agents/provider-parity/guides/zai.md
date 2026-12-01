# Z AI / GLM — implementation fix guide

For a later implementation sub-agent. Research: [`../research/zai.md`](../research/zai.md). Do **not** implement from training data; the research file cites docs.z.ai as of 2026-11-30.

## 1. Mission

Make Open Grok’s Z AI (`ModelProvider::Zai`, GLM Coding Plan Chat Completions) **swappable** at `ConversationRequest` / `ConversationResponse` without breaking isolation: fix the P0 wire/catalog bugs (Flash treated as text-only, `json_schema` 400s, illegal `reasoning_effort` on GLM-5.3), then raise cache hit rate (stable prefix + preserved `reasoning_content`), clamp tools to Z.AI’s grammar (`tool_choice=auto`, optional `tool_stream`), and refresh the curated catalog (5.4, 5.3-Flash, 1M windows). Stay on Chat Completions at `https://api.z.ai/api/coding/paas/v4` unless the user overrides the base URL. Do not enable Responses, Messages, Code Mode, xAI headers, or OpenAI/xAI hosted search.

## 2. Invariants

Copy of the product invariants, plus Z AI-specific ones:

1. Provider identity comes from **model metadata**, never a `glm-*` slug or `api.z.ai` URL (Fireworks/Wafer may list GLM ids).
2. Three independent axes: `ApiBackend` × `ProviderProfile` × `AuthScheme`/`BearerResolver`.
3. `ZaiProvider` stays **credential-free**.
4. Credentials, catalogs, caches, hosted tools, and opaque history must not cross providers. Scope is `zai::api_key` / `ZAI_API_KEY` only.
5. Explicit model API key wins over any built-in OAuth (Z AI has no OAuth).
6. `$OPENGROK_HOME` / `~/.opengrok` only — never `~/.grok`.
7. Plan-mode edit gating stays in the shell tool path.
8. Hooks fail open; they are not the security boundary.
9. Root `Cargo.toml` is generated; edit per-crate manifests only.
10. xAI-denying profiles close the monotonic export boundary (`ever_used_codex` field name is frozen). `ProviderProfile::ZAI.xai_services` stays `Denied`.
11. Default inference URL remains the **GLM Coding Plan** Chat Completions endpoint `https://api.z.ai/api/coding/paas/v4`. Stored keys leave the process only for `https://api.z.ai`.
12. Coding Plan subscribers (including expired) are documented as **Chat Completions only**. Do not flip `ProviderBackends.responses` or `messages` on for this profile in this slice.
13. Do not send `x-grok-*`, Codex `prompt_cache_key` / `session-id` / `thread-id`, or another provider’s opaque history.
14. `thinking` is a Z AI Chat Completions body field. Other adapters must keep dropping it (already true for Gemini/OpenRouter/Custom).
15. Standard API keys and Coding Plan keys are different products (2026-10-16). Do not assume the default URL bills plan quota if the user pasted a Standard key.

## 3. Owned paths

Implementer may edit:

- `crates/codegen/xai-grok-shell/src/zai_models.rs`
- `crates/codegen/xai-grok-shell/src/model_image_input.rs`
- `crates/codegen/xai-grok-sampler/src/provider.rs` — **only** `ZaiProvider` / Z AI tests (`zai_sanitizes_*`, `zai_thinking_*`). Do not restyle other adapters.
- Tests colocated with those modules (`zai_models.rs` `mod tests`, `model_image_input.rs` `mod tests`, `provider.rs` Z AI tests).

**Glue for the coordinating lead** (describe the patch; do not land unless the lead assigns it):

- `crates/codegen/xai-grok-sampling-types/src/types.rs` — `ChatCompletionRequest` optional `tool_stream`; any new `ProviderProfile` flag.
- `crates/codegen/xai-grok-sampling-types/src/conversation.rs` — only if structured-output mapping needs a shared “json_object fallback” rather than adapter-local rewrite.
- `crates/codegen/xai-grok-shell/src/session/tool_surface.rs` — hosted Z AI `web_search` (P1 optional).
- `crates/codegen/xai-grok-pager/src/settings/` and slash login copy — Standard vs Coding Plan key wording.
- `docs/agents/providers.md` / user-guide auth — factual catalog/effort updates after code lands.

## 4. Prerequisite reading (in order)

1. [`../_research-rubric.md`](../_research-rubric.md)
2. [`../research/zai.md`](../research/zai.md)
3. [`../../providers.md`](../../providers.md) (Z AI section)
4. [`../../../provider-architecture.md`](../../../provider-architecture.md)
5. `.agents/skills/change-open-grok-provider/SKILL.md`
6. `crates/codegen/xai-grok-sampler/src/provider.rs` — `ZaiProvider`, `ChatThinkingMode::enabled`, tests around `zai_sanitizes_internal_metadata_but_keeps_reasoning_and_function_tools`
7. `crates/codegen/xai-grok-shell/src/zai_models.rs`
8. `crates/codegen/xai-grok-shell/src/model_image_input.rs`
9. https://docs.z.ai/guides/llm/glm-5.3 · https://docs.z.ai/guides/vlm/glm-5.3-flash · https://docs.z.ai/guides/capabilities/thinking · https://docs.z.ai/guides/capabilities/cache · https://docs.z.ai/guides/capabilities/function-calling · https://docs.z.ai/guides/capabilities/struct-output · https://docs.z.ai/devpack/notice/api-key-management

## 5. Work items

Land in this order. Each item is one commit-sized unit.

### 5.1 P0 — Flash / 5.4 are not text-only

**Acceptance:** `is_text_only_glm5_model("glm-5.3-flash")` and `glm-5.3-flashx` / `glm-5.4` are **false**. `glm-5.3`, `glm-5.2`, `glm-5.1`, `glm-5` stay **true**. `acp_accepts_images("zai:glm-5.3-flash", "glm-5.3-flash")` is true. `zai:glm-5.3` still advertises text-only.

**Files:** `model_image_input.rs` (+ tests). Optionally a catalog comment in `zai_models.rs`.

**Sketch:** Today `is_glm5_text_family` treats `after_dot.starts_with('3')` as text-only, so `glm-5.3-flash` matches. After stripping the `glm-5.` numeric series, reject text-only if the remainder starts with `flash`. Keep `is_glm5_vision` (`v` / `vl` / `vision`). `glm-5.4` already fails the `starts_with('1'|'2'|'3')` check — add an explicit vision/multimodal list or “5.4+ default multimodal” so a future `glm-5.4-text` can opt out. Do not key this off Fireworks slugs except existing `glm-5p2` (text).

**Tests:**

```sh
cargo test --locked -p xai-grok-shell -- is_text_only_glm5 named_glm5_family glm5_text_models_are_text_only
```

**Swappable:** Modality stays on `ModelInfo` / ACP meta, not on URL. Later catalogs should set an explicit `accepts_images` when `/models` grows a capability field.

### 5.2 P0 — GLM-5.3 effort menu is `low` / `high` / `max`, default `max`

**Acceptance:** Fallback + wire `glm-5.3` and `glm-5.3-flash*` expose efforts `[Low, High, Max]` with default `Max`. `glm-5.2` may keep `[Low, Medium, High, Max]`. Adapter never serializes `medium` / `none` / `minimal` / `xhigh` for 5.3/Flash. `thinking` remains `{type: enabled, clear_thinking: false}` whenever an effort is set. High is still valid on the wire.

**Files:** `zai_models.rs` (`zai_reasoning_efforts` → `zai_reasoning_efforts_for(model_id)`); tests `reasoning_models_offer_zai_effort_menu_with_max`, `curated_windows_match_published_glm_docs`. Optional remap in `ZaiProvider::sanitize_chat_request` as a fail-closed belt.

**Sketch:**

```json
{
  "model": "glm-5.3",
  "thinking": { "type": "enabled", "clear_thinking": false },
  "reasoning_effort": "max"
}
```

Illegal on standard API for 5.3: `"medium"`, `"none"`, `"minimal"`, `"xhigh"`. Coding Plan would remap some of these; still do not send them.

If `ZaiProvider` remaps, match vendor Coding Plan table only as a last resort; the catalog should not offer illegal tokens.

**Tests:**

```sh
cargo test --locked -p xai-grok-shell -- reasoning_models_offer_zai_effort_menu curated_windows_match
cargo test --locked -p xai-grok-sampler -- zai_thinking_follows_reasoning_effort zai_sanitizes
```

**Swappable:** Reuse `ModelInfo.reasoning_efforts` (already the authoritative menu). No new `ConversationRequest` field.

### 5.3 P0 — Do not send `json_schema` to Z AI

**Acceptance:** After `ZaiProvider::sanitize_chat_request`, wire `response_format` is absent or `{ "type": "json_object" }` — never `"json_schema"`. A request with `ResponseFormat::JsonSchema` is rewritten. Sampler test asserts the JSON body.

**Files:** `ZaiProvider::sanitize_chat_request` in `provider.rs` (+ test). If the lead wants a shared `ProviderAdapter::sanitize_structured_output` default no-op, propose the trait method in §6 and let the lead land it.

**Sketch:** Match on `request.response_format`. If `JsonSchema { .. }`, set `ResponseFormat` to the existing `json_object` variant (read `rs::ResponseFormat` before inventing a new one). Optionally prepend a system message with the schema text only if product still needs constrained shape; first landing is “do not 400”.

**Tests:**

```sh
cargo test --locked -p xai-grok-sampler -- zai_sanitizes
```

Add `zai_rewrites_json_schema_to_json_object`.

**Swappable:** Shared conversation type still carries `json_schema`; the adapter projects the vendor grammar. Other Chat providers keep sending `json_schema` unless they opt into the same hook.

### 5.4 P1 — Catalog: 5.4, Flash, windows

**Acceptance:** `FALLBACK_MODEL_IDS` includes `glm-5.4` and `glm-5.3-flash` (FlashX optional; **not** on Coding Plan). `curated_limits("glm-5.4")` and `curated_limits("glm-5.3-flash")` are `(1_000_000, Some(131_072))`. `glm-5.1` / `glm-5` / `glm-4.7` / `glm-4.6` get `max_completion_tokens: Some(131_072)` if you take the OpenAPI 128K series note. Live `/models` still **replaces** the fallback when non-empty.

**Files:** `zai_models.rs` only.

**Sketch:** Most-specific prefix first: `glm-5.4`, `glm-5.3`, `glm-5.2` → 1M/128K; then `glm-4-32b` / `128k`; then other `glm-5` / `glm-4.7` / `glm-4.6` / `glm-4.5` / `glm-4`. Do not infer provider from these ids.

**Tests:** extend `curated_windows_match_published_glm_docs`, `fallback_catalog_marks_known_reasoning_models`, `glm5_text_models_are_text_only` (Flash must **not** be in the text-only loop).

```sh
cargo test --locked -p xai-grok-shell -- curated_windows_match fallback_catalog glm5_text_models
```

**Swappable:** Catalog entries still set `provider: Zai`, `api_backend: ChatCompletions`, `env_key: ZAI_API_KEY`.

### 5.5 P1 — Clamp `tool_choice` to `auto`

**Acceptance:** Sanitized request with tools always has `tool_choice: "auto"` (or omitted, which the vendor treats as auto). `required` / `none` / named function never appear in the Z AI JSON body.

**Files:** `ZaiProvider::sanitize_chat_request`; extend `zai_sanitizes_internal_metadata_but_keeps_reasoning_and_function_tools`.

**Sketch:** If `request.tools` is `Some` and non-empty, `request.tool_choice = Some(ToolChoice::auto())`. If no tools, `request.tool_choice = None`.

**Tests:** `cargo test --locked -p xai-grok-sampler -- zai_sanitizes`

**Swappable:** `ConversationToolChoice` remains vendor-neutral; adapter projects.

### 5.6 P1 — `tool_stream` (needs lead glue)

**Acceptance:** Streaming Chat Completions to Z AI with tools includes `"tool_stream": true` next to `"stream": true`. Other providers omit the field (serde skip). Open Grok’s existing `delta.tool_calls` assembler still works with `tool_stream: false`.

**Files (lead):** add `pub tool_stream: Option<bool>` to `ChatCompletionRequest` with `skip_serializing_if`. **Files (this slice):** `ZaiProvider` sets `tool_stream = Some(true)` when `tools` is non-empty (the client already forces `stream: true` + `stream_options.include_usage: true` at send).

**Sketch:** Vendor: [Stream Tool Call](https://docs.z.ai/guides/tools/stream-tool), GLM-5.3 migrate guide.

**Tests:** serialize a sanitized Z AI request with tools and assert `wire["tool_stream"] == true`. Other-provider sanitizer tests must not start emitting the field.

**Swappable:** Optional Chat Completions field; default `None` is a no-op for every other adapter.

### 5.7 P1 — Hosted web search (optional, later)

**Acceptance (if product wants it):** Z AI profile can declare a **Z AI** hosted-tool dialect whose wire shape is `{"type":"web_search","web_search":{"enable":true,"search_engine":"search_pro_jina",...}}`. `native_web_search` stays false until that dialect is real. Client function tools remain. Do not send OpenAI `web_search` or xAI search.

**Files:** lead-owned `ProviderProfile` + `tool_surface.rs`; Z AI adapter only maps the dialect it owns.

**Out of this slice unless assigned.** Prefer documenting Coding Plan MCP URLs for users:

- Web Search MCP: `https://api.z.ai/api/mcp/web_search_prime/mcp` with `Authorization: Bearer <plan key>`

Do not auto-register MCP.

### 5.8 P2 — Preserve cache prefix

**Acceptance:** No Z AI-specific remote compact. Compaction policy (lead/cross-cut) must not strip `reasoning_content` on Z AI sessions while `clear_thinking` is false. Adapter keeps `ChatThinkingMode { type: enabled, clear_thinking: Some(false) }`.

**Files:** none required in Z AI-owned paths if 5.2 already sends `clear_thinking: false`. If a test is missing, add one that the thinking JSON still contains `"clear_thinking": false`.

**Measure:** `cached_prompt_tokens` from `usage.prompt_tokens_details.cached_tokens` on turn 2+ of an identical system+tools prefix.

**Swappable:** Shared `TokenUsage.cached_prompt_tokens`. No Z AI telemetry fork.

### 5.9 Do not do these

- Do not set `ProviderBackends.responses` or `messages` for `ProviderProfile::ZAI`.
- Do not implement Code Mode transport.
- Do not send `prompt_cache_key` or Codex/xAI headers.
- Do not store keys under `xai::api_key` or `~/.grok`.
- Do not infer Z AI from model id `glm-*`.

## 6. Shared-abstraction changes

Propose to the coordinating lead; default for other providers is no-op:

| Addition | Why | Default |
| --- | --- | --- |
| `ChatCompletionRequest.tool_stream: Option<bool>` | Z.AI (and only Z.AI today) documents incremental tool-arg SSE | `None`, skip serialize |
| Optional `ProviderAdapter::project_structured_output(&mut ChatCompletionRequest)` | Several Chat gateways only support `json_object` | no-op; Z AI rewrites json_schema → json_object |
| Optional per-model modality on `ModelInfo` (if not already complete) | Prefix heuristics will keep rotting (`glm-5.3` vs `glm-5.3-flash`) | unknown → current “accept images” default except curated text-only list |
| Do **not** add `prompt_cache_key` forwarding for Chat Completions | Vendor has no such field | keep `forwards_prompt_cache_key() == false` on Chat |
| Do **not** add Responses dialect `Zai` in this wave | Coding Plan cannot use `/api/v1` yet | stay `responses: None` |

`thinking` / `ChatThinkingMode` already exist and must remain Z AI-only on the Chat body.

## 7. Verification

Isolated home:

```sh
export OPENGROK_HOME=/tmp/opengrok-zai-parity
mkdir -p "$OPENGROK_HOME"
```

Package-scoped only (no workspace-wide test, no `cargo build` unless a test needs a linked binary):

```sh
cargo check --locked -p xai-grok-sampling-types
cargo check --locked -p xai-grok-sampler
cargo check --locked -p xai-grok-shell
cargo test --locked -p xai-grok-shell -- zai_models is_text_only_glm5 named_glm5_family glm5_text_models curated_windows
cargo test --locked -p xai-grok-sampler -- zai_
```

If you touch pager login copy (lead-owned): focused settings tests, not `pty_e2e`.

Do not add a fixed `-j` cap. Format only owned files if `git status` shows concurrent edits.

Live `/models` / inference smoke requires a real `ZAI_API_KEY` (Coding Plan or Standard). Without it, rely on the existing axum mock in `zai_models.rs` (`model_query_uses_bearer_auth`) and sanitizer unit tests.

## 8. Out of scope

- Other providers’ adapters and catalogs.
- Enabling Responses (`https://api.z.ai/api/v1`) or Anthropic Messages (`https://api.z.ai/api/anthropic`) for Coding Plan.
- Code Mode `exec` / `wait`.
- Auto-injecting Coding Plan MCP servers.
- xAI Imagine / hosted search / `x-grok-*`.
- UI chrome except the minimum login copy if the lead assigns key-type wording.
- Editing root `Cargo.toml`.
- User-guide tutorials beyond a factual correction the lead copies from this guide.

## 9. Handoff template

```markdown
### Slice Completion: slice-09-zai (Z AI / GLM)

1. **Owned Files Modified**:
   - `docs/agents/provider-parity/research/zai.md`
   - `docs/agents/provider-parity/guides/zai.md`
   - (implementation wave) `crates/codegen/xai-grok-shell/src/zai_models.rs`
   - (implementation wave) `crates/codegen/xai-grok-shell/src/model_image_input.rs`
   - (implementation wave) `crates/codegen/xai-grok-sampler/src/provider.rs` (ZaiProvider + tests only)

2. **Target Build & Test Evidence**:
   - Command: `cargo check --locked -p xai-grok-shell` (exit 0)
   - Tests: `cargo test --locked -p xai-grok-shell -- zai_models is_text_only_glm5`
   - Tests: `cargo test --locked -p xai-grok-sampler -- zai_`

3. **Shared File Integration / Glue Required** (if any):
   ```rust
   // ChatCompletionRequest (sampling-types): optional tool_stream
   // ProviderAdapter default: project_structured_output no-op
   // Do not enable ProviderProfile::ZAI responses/messages
   ```

4. **Invariants Preserved**:
   - Adapter credential-free; `zai::api_key` / `ZAI_API_KEY` only; trusted host `api.z.ai`.
   - No `x-grok-*`, no Codex cache headers, no Code Mode, xAI services Denied.
   - Identity from model metadata, not `glm-*` slug.
```

### Research-wave P0 / P1 (this slice)

**P0**

1. `glm-5.3-flash` / `flashx` classified as text-only — blocks documented vision. `model_image_input.rs`.
2. `response_format: json_schema` can 400 — vendor only `json_object`. `ZaiProvider`.
3. GLM-5.3 `reasoning_effort: medium` (and none/minimal/xhigh) 400s on standard API — menu must be `low`/`high`/`max`, default `max`. `zai_models.rs` ± adapter remap.

**P1**

4. Fallback missing `glm-5.4` and `glm-5.3-flash`.
5. `glm-5.4` curated window 200K instead of 1M/128K.
6. Hosted `web_search` / `retrieval` unused (keep profile false until a Z AI dialect exists).
7. `tool_choice` not clamped to `auto`.
8. `tool_stream` not sent (shared field + Z AI set-true).
9. Video/file parts for Flash/5.4/5V.
10. Standard vs Coding Plan keys undistinguished (docs/login copy).
11. Responses/Messages documented but **must stay off** for Coding Plan.
