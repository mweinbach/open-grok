# Gemini implementation fix guide

For a later sub-agent that has **not** seen the research chat. Read
[`../research/gemini.md`](../research/gemini.md) first. Research-only wave produced
this file; **do not** start Rust until a follow-up wave assigns disjoint paths.

## 1. Mission

Make Google Gemini (`ModelProvider::Gemini`) a swappable coding provider at the
`ConversationRequest` / `ConversationResponse` boundary: round-trip Gemini 3/4
thought signatures so tool loops stop 400ing, drive thinking via
`thinking_level` (Chat Completions `reasoning_effort` already exists), expose
native Google Search grounding instead of xAI client search, align the catalog
with Gemini 4 Hydrogen / 3.8 Flash, and map structured output + usage on the
Google AI Studio backend. Keep credentials, caches, hosted tools, and opaque
signatures provider-local. Do **not** add the Interactions API or explicit
`cachedContents` in the first implementation slice.

## 2. Invariants

Copy from the product list, then Gemini-specific:

1. Provider identity comes from **model metadata**, never a slug or URL.
2. Three independent axes: `ApiBackend` × `ProviderProfile` × `AuthScheme`/`BearerResolver`.
3. Adapters in `xai-grok-sampler/src/provider.rs` stay **credential-free**.
4. Credentials, catalogs, caches, hosted tools, and opaque history **must not cross** providers.
5. Explicit model API key wins over built-in OAuth (Gemini is API-key-only).
6. `$OPENGROK_HOME` / `~/.opengrok` only — never `~/.grok`.
7. Plan-mode edit gating stays in the shell tool path, not only the permission manager.
8. Hooks fail open; they are not the security boundary.
9. Root `Cargo.toml` is generated; edit per-crate manifests only.
10. xAI-denying profiles close the monotonic export boundary (`ever_used_codex` field name is frozen).

Gemini-specific:

11. Stored `gemini::api_key` is sent only to HTTPS `generativelanguage.googleapis.com`.
12. `GEMINI_API_KEY` / `GOOGLE_API_KEY` may follow `OPENGROK_GEMINI_API_BASE_URL`; stored keys must not.
13. Chat Completions uses Bearer; Google AI Studio uses `x-goog-api-key`. Do not mix.
14. Catalog default backend stays `ApiBackend::ChatCompletions` unless the user set `google_ai_studio`.
15. Gemini thought signatures are **opaque Gemini history**. Never serialize them onto xAI/Codex/Messages requests.
16. Do not enable Google’s hosted Python `code_execution` as Open Grok Code Mode.
17. Do not send `x-grok-*`, Codex session headers, or a fake `prompt_cache_key`.
18. Code Mode remains `Unsupported` unless the coordinating lead explicitly assigns FunctionEnvelope.

## 3. Owned paths

**This Gemini slice may edit:**

- `crates/codegen/xai-grok-sampling-types/src/google_ai_studio.rs`
- `crates/codegen/xai-grok-sampling-types/src/conversation.rs` (`build_google_ai_studio_request`, `From<GenerateContentResponse>`, `google_ai_studio_tests` only — do not rewrite Chat Completions/Responses/Messages mappers except where a Gemini extra must round-trip)
- `crates/codegen/xai-grok-sampler/src/stream/google_ai_studio.rs`
- `crates/codegen/xai-grok-sampler/src/stream/google_ai_studio_tests.rs`
- `crates/codegen/xai-grok-sampler/src/client.rs` (Google AI Studio endpoint/auth/stream parse only)
- `crates/codegen/xai-grok-shell/src/gemini_models.rs`
- `crates/codegen/xai-grok-shell/src/auth/storage.rs` (Gemini scope tests only; do not change other providers’ scopes)

**Glue for the coordinating lead** (describe the patch in the handoff; do not land unless the lead assigns it):

- `crates/codegen/xai-grok-sampling-types/src/types.rs` — `ProviderProfile::GEMINI.native_web_search`, `ChatChunkDelta.extra_content`, `ChatRequestMessage` signature field, `ThinkingConfig` if moved to a shared type
- `crates/codegen/xai-grok-sampler/src/provider.rs` — `GeminiProvider` + `normalize_gemini_reasoning_effort` (this file is shared; coordinate)
- `crates/codegen/xai-grok-sampler/src/stream/chat_completions.rs` — last-chunk usage + `extra_content` capture
- `crates/codegen/xai-grok-shell/src/tools/config.rs` — `WebSearchSource` default for Gemini
- `crates/codegen/xai-grok-shell/src/session/tool_surface.rs` — hosted Google Search declaration
- Pager settings / user-guide copy
- Shared `ConversationRequest` deferred-tools / hosted-tool fields

**Do not edit:** other providers’ `*_models.rs`, Codex auth, root `Cargo.toml`, `docs/agents/provider-parity/_wave-manifest.md`, sibling `research/` / `guides/` files.

## 4. Prerequisite reading (in order)

1. `docs/agents/provider-parity/_research-rubric.md`
2. `docs/agents/provider-parity/research/gemini.md`
3. `docs/provider-architecture.md`
4. `docs/agents/providers.md` (Google Gemini section)
5. `.agents/skills/change-open-grok-provider/SKILL.md`
6. `crates/codegen/xai-grok-sampling-types/src/google_ai_studio.rs`
7. `build_google_ai_studio_request` in `conversation.rs`
8. `GeminiProvider` + `normalize_gemini_reasoning_effort` in `provider.rs`
9. `crates/codegen/xai-grok-shell/src/gemini_models.rs`
10. Public: https://ai.google.dev/gemini-api/docs/thought-signatures · https://ai.google.dev/gemini-api/docs/gemini-3 · https://ai.google.dev/gemini-api/docs/openai · https://ai.google.dev/gemini-api/docs/caching · https://ai.google.dev/gemini-api/docs/google-search

## 5. Work items

### WI-1 — Round-trip thought signatures (P0)

**Acceptance:** A Google AI Studio fixture that returns a `functionCall` part with `thoughtSignature` plus a Chat Completions chunk with `delta.extra_content.google.thought_signature` both (a) surface on `ConversationResponse` as opaque Gemini state and (b) reappear on the **next** `build_google_ai_studio_request` / Chat Completions assistant message. A follow-up request **without** the signature must be covered by a negative test that shows we would have omitted it before the fix. Signatures must not appear on a Codex/xAI mapped body.

**Files:** `google_ai_studio.rs` (`Part.thought_signature: Option<String>`, serde `thoughtSignature`); `stream/google_ai_studio.rs` capture; `build_google_ai_studio_request` replay on the matching `functionCall` (first parallel call carries it; preserve part order); Chat Completions glue (lead): `ChatChunkDelta` + assistant message extra.

**Sketch:**

```json
{
  "candidates": [{
    "content": {
      "role": "model",
      "parts": [
        { "functionCall": { "name": "bash", "args": {"cmd": "ls"}, "id": "call_1" },
          "thoughtSignature": "AbC..." }
      ]
    }
  }]
}
```

Replay the same `thoughtSignature` on the model turn that contains that `functionCall`. Store it on `ToolCall` **only if** the coordinating lead adds a provider-tagged opaque field; otherwise hang it on `ConversationItem::Reasoning.encrypted_content` **tied to the same turn**, never as user-visible summary text.

**Tests:**

```sh
cargo test --locked -p xai-grok-sampling-types -- google_ai_studio
cargo test --locked -p xai-grok-sampler -- google_ai_studio
cargo test --locked -p xai-grok-sampler --test test_actor -- gemini
```

Add `stream_function_call_preserves_thought_signature` next to `stream_function_call_events`. Add `build_request_replays_thought_signature_on_function_call`.

**Swappable:** opaque blob on `ConversationItem`, projected only when `ApiBackend::GoogleAiStudio` or `ModelProvider::Gemini` Chat Completions. Other adapters ignore unknown extras.

### WI-2 — `thinking_level` on native + family-based effort menus (P1)

**Acceptance:** Native requests for Gemini 3/4 send

```json
"generationConfig": {
  "thinkingConfig": { "thinkingLevel": "low", "includeThoughts": true }
}
```

and **never** `{ "thinkingBudget": 0 }` on those families. `gemini-3.1-pro-preview` omits `minimal`. `gemini-4-hydrogen` / `gemini-4-neon` menus include `xhigh` and it is **not** rewritten to `high`. Chat Completions still sends `reasoning_effort` (vendor maps it). Live catalog id `gemini-3.8-flash` gets a menu even if it is not in `CURATED_GEMINI_MODELS`.

**Files:** `ThinkingConfig.thinking_level: Option<String>` (camelCase `thinkingLevel`); `build_google_ai_studio_request`; `gemini_models.rs` `supports_minimal_reasoning` / `default_reasoning_effort` / `gemini_reasoning_efforts` — switch from exact ids to prefixes; `normalize_gemini_reasoning_effort` (lead-owned `provider.rs`).

**Sketch:** If model matches `gemini-2.5-*`, keep budget mapping (2.5 docs). If `gemini-3*` or `gemini-4*`, send `thinkingLevel` only: none→omit (model default), minimal→`minimal` (or `low` when unsupported), low/medium/high/xhigh as-is, max/ultra→`high` except Gemini 4 neon/hydrogen max/ultra→`xhigh` if you expose max in the UI.

**Tests:**

```sh
cargo test --locked -p xai-grok-sampling-types -- build_request_maps_system_user_assistant_and_tools
cargo test --locked -p xai-grok-shell -- curated_entries_are_chat_only
cargo test --locked -p xai-grok-sampler -- gemini_keeps_reasoning
```

Replace the High=16384 assertion with `thinking_level == Some("high")` and `thinking_budget.is_none()` for a 3.x model. Add `gemini-4-hydrogen` xhigh.

**Swappable:** `ConversationRequest.reasoning_effort` stays the shared knob; only the Gemini adapter/native mapper projects it.

### WI-3 — Catalog fallback + live reasoning menus (P1)

**Acceptance:** Offline catalog contains `gemini-4-hydrogen` and `gemini-3.8-flash` (and no longer *depends* on 3.7 as the only Flash). A mocked live page with `models/gemini-3.8-flash` and `models/gemini-4-hydrogen` sets `supports_reasoning_effort == true` with the correct menus. Deprecated `gemini-3.7-flash` may remain as a live id (Google still routes it) but must not be the sole curated default.

**Files:** `CURATED_GEMINI_MODELS`; `model_entry` (apply `gemini_reasoning_efforts` by prefix, not `curated.is_some()`); tests `curated_entries_*` and `native_catalog_pages_*`.

**Tests:**

```sh
cargo test --locked -p xai-grok-shell -- native_catalog_pages_only_return_text_generation_models
cargo test --locked -p xai-grok-shell -- curated_entries_are_chat_only_with_model_specific_reasoning_menus
```

**Swappable:** `ModelInfo.reasoning_efforts` is already the shared menu type.

### WI-4 — Native Google Search grounding (P1)

**Acceptance:** When the Gemini session’s web-search source is `Native` (the new default), a **Google AI Studio** request includes `tools: [{ "googleSearch": {} }, { "functionDeclarations": [...] }]`. Chat Completions must **not** splice `{ "type": "google_search" }` into the ordinary tools array (Google OpenAI-compat only accepts function tools). Catalog `supports_backend_search` stays true for grounding-capable models, but `effective_supports_backend_search` is true only on `ApiBackend::GoogleAiStudio`. On Chat Completions, Native without hosted grounding falls back to the xAI client tool when that candidate is available (DeepSeek V4 Pro pattern). `ProviderProfile::GEMINI.native_web_search` is `true`. `WebSearchSourceConfig::default_for(Gemini)` is `Native`, **not** `Xai`. If the user explicitly selected `WebSearchSource::Xai`, the export boundary still applies — fail closed.

**Files (mostly glue):** `types.rs` profile flag; `google_ai_studio.rs` `Tool { google_search: Option<GoogleSearch> }` empty object; `build_google_ai_studio_request`; `tools/config.rs`; `gemini_models.rs` `supports_backend_search`; tool_surface hosted declaration.

**Sketch (generateContent):**

```json
"tools": [
  { "functionDeclarations": [ /* Open Grok client tools */ ] },
  { "googleSearch": {} }
]
```

Gemini 3 combination requires replaying `toolCall`/`toolResponse` parts + signatures (`tool-combination` doc). If that is too large for slice 1, ship search **without** mixing: either hosted search **or** client functions, not both, until WI-1 signatures + part replay exist. **Preferred:** signatures first (WI-1), then combination.

**Tests:**

```sh
cargo test --locked -p xai-grok-sampling-types -- google_ai_studio
cargo test --locked -p xai-grok-shell -- curated_entries
```

Add `build_request_includes_google_search_when_native` and a tools-config unit that Gemini default is Native.

**Swappable:** `ProviderProfile.native_web_search` + `WebSearchSource::Native`. Other providers keep current defaults.

### WI-5 — Strip deprecated sampling params; no model-last turn (P1)

**Acceptance:** `GeminiProvider::sanitize_chat_request` for `gemini-3.6-*` and newer (including 3.8, 4.x) sets `temperature`/`top_p` to `None`. Native mapper omits them. A conversation whose last non-empty item is `Assistant` is either dropped or followed by a synthetic user/tool turn so the wire `contents` do not end on `role: "model"` with text.

**Files:** `GeminiProvider`; `build_google_ai_studio_request`; tests currently asserting `temperature: 0.7` on Gemini.

**Tests:**

```sh
cargo test --locked -p xai-grok-sampler -- gemini_keeps_reasoning_and_rewrites_unsupported_efforts
```

**Swappable:** sanitizer is per-adapter; defaults on `ConversationRequest` can stay.

### WI-6 — Native structured output + thoughts usage (P1)

**Acceptance:** `ConversationRequest.json_schema` on Google AI Studio sets `generationConfig.responseMimeType = "application/json"` and `responseSchema`. `UsageMetadata.thoughts_token_count` maps to `TokenUsage.reasoning_tokens`. Cached tokens keep mapping to `cached_prompt_tokens`.

**Files:** `build_google_ai_studio_request`; `UsageMetadata`; `From<GenerateContentResponse> for ConversationResponse`; stream usage fold.

**Tests:** extend `response_converts_to_conversation_response`; add `build_request_maps_json_schema` (do not break `json_schema_converts_to_all_three_api_wire_formats` — add a sibling `json_schema_converts_to_google_ai_studio`).

```sh
cargo test --locked -p xai-grok-sampling-types -- json_schema
cargo test --locked -p xai-grok-sampling-types -- response_converts_to_conversation_response
```

**Swappable:** `ConversationRequest.json_schema` already shared.

### WI-7 — Implicit-cache hygiene (P2, do with WI-2/3)

**Acceptance:** Gemini requests keep tool declaration order stable across turns (no sort-by-name churn). System text does not include per-turn timestamps. `/cache` uses the last usage object, not a sum of per-chunk Gemini Chat Completions usage.

**Files:** history assembly (session, not Gemini-only — **lead** if shared); `stream/chat_completions.rs` last-chunk usage (verify + add a named test).

**Tests:**

```sh
cargo test --locked -p xai-grok-sampler -- cached_prompt_tokens
```

**Measure:** `cached_prompt_tokens` / `prompt_tokens` on Gemini Chat Completions after a 4k+ identical prefix (mock).

### WI-8 — Do not do in this slice

- Interactions API (`/v1beta/interactions`, `previous_interaction_id`).
- Explicit `POST /v1beta/cachedContents`.
- Google `code_execution`, Computer Use, File Search, Maps.
- Code Mode FunctionEnvelope.
- Gemini Files API uploader.
- Image generation `/images`.
- Changing other providers’ catalogs.

## 6. Shared-abstraction changes

Propose these to the coordinating lead; default other providers to no-op.

1. **`ChatChunkDelta.extra_content: Option<Value>`** (or a typed `google.thought_signature`) — ignore on non-Gemini adapters.
2. **Opaque per-tool-call signature** on `ToolCall` e.g. `provider_opaque: Option<ProviderOpaque>` with `GeminiThoughtSignature(String)` — Codex/xAI never serialize it.
3. **`ProviderProfile::GEMINI.native_web_search = true`** and optional `HostedToolDialect::Gemini` with `google_search` only. DeepSeek/Meta keep `OpenAi`.
4. **`ThinkingConfig.thinking_level`** lives in `google_ai_studio.rs` (Gemini-only). Do not add it to `ConversationRequest`; keep projecting from `reasoning_effort`.
5. **`WebSearchSource::Native` default for Gemini** in `tools/config.rs` — today Native means Disabled for Gemini; after the profile flag it should mean hosted `google_search`.
6. **Do not** add `prompt_cache_key` forwarding for `ApiBackend::GoogleAiStudio` (`forwards_prompt_cache_key` stays Responses-only).

## 7. Verification

Isolated home; package-scoped only:

```sh
export OPENGROK_HOME=/tmp/opengrok-gemini-parity
mkdir -p "$OPENGROK_HOME"

cargo check --locked -p xai-grok-sampling-types
cargo check --locked -p xai-grok-sampler
cargo check --locked -p xai-grok-shell

cargo test --locked -p xai-grok-sampling-types -- google_ai_studio
cargo test --locked -p xai-grok-sampling-types -- json_schema
cargo test --locked -p xai-grok-sampler -- gemini
cargo test --locked -p xai-grok-sampler -- google_ai_studio
cargo test --locked -p xai-grok-shell -- curated_entries_are_chat_only
cargo test --locked -p xai-grok-shell -- native_catalog_pages
cargo test --locked -p xai-grok-shell -- trusted_hosts_are_provider_scoped
cargo test --locked -p xai-grok-shell -- stored_keys_never_leave_owned_hosts
```

If you touch pager login/rebind:

```sh
cargo test --locked -p xai-grok-pager -- gemini
```

No workspace-wide `cargo test`. No `./bin/setup-dev` (no dotslash in Cloud). Do not write secrets into fixtures; use `test-key`.

Manual (optional, needs a real key): Chat Completions tool call then follow-up; confirm no 400 `thought_signature`; `/cache` shows non-zero cached tokens on a large stable prefix.

## 8. Out of scope

- Sibling providers (OpenRouter, custom, xAI, Codex).
- Pager chrome except Gemini login/rebind if a catalog id rename breaks the picker.
- User-guide prose (`02-authentication.md`, `11-custom-models.md`) — coordinating lead.
- Interactions API, Batch API, embeddings, Live API, TTS, Omni, Nano Banana.

## 9. Handoff template

```markdown
### Slice Completion: slice-11-gemini (Google Gemini / AI Studio)

1. **Owned Files Modified**:
   - `docs/agents/provider-parity/research/gemini.md`
   - `docs/agents/provider-parity/guides/gemini.md`
   - (implementation wave: list Rust files actually edited)

2. **Target Build & Test Evidence**:
   - Command: `cargo check --locked -p xai-grok-sampling-types` (research wave: docs only)
   - Tests: n/a this wave; implementation wave paste the focused filters above

3. **Shared File Integration / Glue Required** (if any):
   - `ProviderProfile::GEMINI.native_web_search = true`
   - `ChatChunkDelta` / `ToolCall` opaque thought-signature field
   - `GeminiProvider::sanitize_chat_request` family-based effort + strip temperature
   - `WebSearchSourceConfig::default_for(Gemini) = Native`
   - Hosted `google_search` on the Gemini tool surface
   - Do **not** register xAI client search by default on this profile

4. **Invariants Preserved**:
   - Adapter credential-free
   - `gemini::api_key` isolated; trusted host pin
   - xAI export denied; no `x-grok-*`
   - Thought signatures never leave the Gemini route
   - Code Mode remains Unsupported
   - Root `Cargo.toml` untouched
```

## Implementation order (when Rust is assigned)

1. WI-1 signatures (unblocks agent tool loops).
2. WI-2 thinking_level + WI-3 catalog (unblocks Gemini 4 / 3.8).
3. WI-5 sanitizer (prevents future 400s).
4. WI-6 native JSON schema + thoughts usage.
5. WI-4 Google Search (after signatures, so combination is legal).
6. WI-7 cache hygiene.

Stop after WI-1–WI-3 if time-boxed: that is the difference between “Gemini 3 400s on bash” and “Gemini 4 Hydrogen is selectable with thinking controls.”
