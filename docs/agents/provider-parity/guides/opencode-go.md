# OpenCode Go — implementation fix guide

Read [`../research/opencode-go.md`](../research/opencode-go.md) first. This
file is the executable slice for a later implementation agent. Wave 0 is
docs-only; do not implement from the research chat.

## 1. Mission

Make Open Grok’s OpenCode Go route a first-class coding-agent client of
Console Go: **model-owned** Chat Completions vs Messages (and, if the lead
opens the profile, native Responses / Gemini), with the **required**
`x-opencode-session` header, official `inference/go` bases, complete catalog
limits, and Anthropic `cache_control` that actually hits. Keep credentials,
headers, hosted tools, and opaque history isolated from xAI and Codex.

## 2. Invariants

Copy of the product invariants:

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

OpenCode Go–specific:

11. Transport is **per model** (`protocol_for_sdk` / live `api`), never
    `ModelProvider::OpenCodeGo` alone.
12. Anthropic-shaped ⇒ Messages + `x-api-key` (+ `anthropic-version`).
    OpenAI-compatible Chat ⇒ Chat Completions + Bearer.
13. Hosted tools remain none. `native_web_search` remains false.
14. Code Mode remains `Unsupported` unless a later wave explicitly extends it.
15. Enabled list stays opt-in and **defaults empty**.
16. Never send `x-grok-*`, Codex session headers, or Codex OAuth to Go.
17. Stored `opencode_go::api_key` only leaves the box for HTTPS `opencode.ai`.
18. `OPENCODE_API_KEY` is the only env key (not `OPENCODE_GO_API_KEY`).

## 3. Owned paths

**This implementer may edit:**

- `crates/codegen/xai-grok-sampler/src/provider.rs` — **only** `OpenCodeGoProvider` impl, constants it needs (`X_OPENCODE_SESSION_HEADER`), and tests gated on `ModelProvider::OpenCodeGo`. Do not change Codex/Custom header helpers except to call existing seams.
- `crates/codegen/xai-grok-shell/src/opencode_go_models.rs` — catalog, protocol map, limits, per-model `base_url` / `api_backend` / `auth_scheme`.
- Tests next to those files (`opencode_go_models.rs` `#[cfg(test)]`, sampler `provider.rs` tests / `client.rs` tests that construct `ModelProvider::OpenCodeGo`).

**Glue for the coordinating lead (do not land unless the lead assigns it):**

- `xai-grok-sampling-types/src/types.rs` — `ProviderProfile::OPEN_CODE_GO` backends (`responses`, `google_ai_studio`).
- `xai-grok-sampling-types/src/messages.rs` — `CacheControl.ttl`, `ToolParam.cache_control`, top-level `MessagesRequest.cache_control`.
- `xai-grok-sampling-types/src/conversation.rs` — last-tool breakpoint in `apply_cache_breakpoints` (shared Messages path; affects Custom Messages too — lead must default-safe).
- Pager settings chrome (only if a new user-visible cap appears).
- `docs/agents/providers.md` / `docs/provider-architecture.md` factual corrections.

**Do not edit:** other providers’ `*_models.rs`, Codex auth, root `Cargo.toml`, this wave’s sibling `research/` / `guides/` files.

## 4. Prerequisite reading (in order)

1. `docs/agents/provider-parity/_research-rubric.md`
2. `docs/agents/provider-parity/research/opencode-go.md`
3. `docs/provider-architecture.md` (OpenCode Go paragraph + custom vanilla Responses)
4. `docs/agents/providers.md` (isolation rules 8–9)
5. `crates/codegen/xai-grok-sampling-types/src/types.rs` (`OPEN_CODE_GO`)
6. `crates/codegen/xai-grok-sampler/src/provider.rs` (`OpenCodeGoProvider`, `CodexProvider::apply_session_affinity_headers`, `CustomProvider::apply_default_headers`)
7. `crates/codegen/xai-grok-shell/src/opencode_go_models.rs`
8. `crates/codegen/xai-grok-sampling-types/src/messages.rs` (`CacheControl`)
9. `crates/codegen/xai-grok-sampling-types/src/conversation.rs` (`apply_cache_breakpoints`, `build_messages_request`)
10. Public: https://opencode.ai/docs/console/harnesses/ · https://opencode.ai/docs/console/api/models/ · https://opencode.ai/docs/console/api/inference/

## 5. Work items

### 5.1 P0 — send `x-opencode-session`

- **Acceptance:** Every OpenCode Go sampling request (Chat Completions and Messages) includes `x-opencode-session` equal to `cache_affinity_id` if set, else `session_id`. Empty/missing id ⇒ omit the header (do not send blank). Codex/xAI requests still do not get this header. `x-grok-*` still stripped.
- **Files:** `xai-grok-sampler/src/provider.rs`
- **Sketch:**

```rust
pub(crate) const X_OPENCODE_SESSION_HEADER: &str = "x-opencode-session";

impl ProviderAdapter for OpenCodeGoProvider {
    fn apply_session_affinity_headers(
        &self,
        builder: RequestBuilder,
        session_id: Option<&str>,
    ) -> RequestBuilder {
        match session_id.filter(|value| !value.is_empty()) {
            Some(session_id) => builder.header(X_OPENCODE_SESSION_HEADER, session_id),
            None => builder,
        }
    }

    fn apply_default_headers(&self, headers: &mut HeaderMap, config: &SamplerConfig) {
        self.sanitize_headers(headers);
        if config.api_backend == ApiBackend::Messages {
            headers
                .entry("anthropic-version")
                .or_insert_with(|| HeaderValue::from_static(ANTHROPIC_VERSION));
        }
    }
    // keep existing sanitize_chat_request
}
```

  `apply_request_headers` already calls `apply_session_affinity_headers` with
  `cache_affinity_id.unwrap_or(session_id)` — do not fork that.

- **Tests:**
  - `cargo test --locked -p xai-grok-sampler -- provider::tests` (add `opencode_go_sends_session_header_without_x_grok` and `opencode_go_messages_pins_anthropic_version`).
  - Mirror `custom_messages_pins_anthropic_version_without_overriding_an_explicit_one` for Go.
  - `cargo test --locked -p xai-grok-sampler --test test_actor -- OpenCodeGo` (existing isolation still passes).
- **Swappable:** uses the existing `ProviderAdapter` session-affinity seam (Codex is the other override). Header name is Go-specific, not a new `ConversationRequest` field.

### 5.2 P1 — catalog: live `api` + `limit.output` + chat-only

- **Acceptance:**
  - `GET` default discovery URL is `https://opencode.ai/inference/go/v1/models` (zen remains accepted as a trusted `opencode.ai` override).
  - Wire model deserializes `id`, optional `type`, `api`, `recommended_api`, `limit`.
  - Protocol selection order: (1) live `recommended_api` / `api` keys, (2) models.dev per-model `provider.npm`, (3) provider `npm`.
  - Mapping table (fail-closed otherwise):

    | Native key | Backend | Auth |
    | --- | --- | --- |
    | `chat-completions` or sdk `@ai-sdk/openai-compatible` | Chat Completions | Bearer |
    | `messages` or sdk `@ai-sdk/anthropic` | Messages | XApiKey |
    | `responses` or sdk `@ai-sdk/openai` **without** chat-completions-only | **Chat Completions until lead enables Responses** (see 6.1); record a warning that native is Responses | Bearer |
    | `generate-content` / `@ai-sdk/google` | omit + warning until 6.2 | — |
    | `embeddings` / `systemone` / `decision` / `type != chat` | omit | — |

  - `limit.output > 0` → `ModelInfo.max_completion_tokens`.
  - `info.base_url` is the **protocol** base (`api[native].base_url`), not a single zen URL, when present; still `https` `opencode.ai`.
  - Enabled list still defaults empty; intersection still fail-closed without models.dev metadata.
- **Files:** `opencode_go_models.rs`
- **Sketch:** extend `OpenCodeGoWireModel`; add `protocol_for_live_api(api, recommended, sdk)`; set `info.max_completion_tokens` from `limit.output`; change `OPENCODE_GO_API_BASE_URL` to `https://opencode.ai/inference/go/v1` **or** keep zen only if tests prove inference/go/v1/models is the list URL and per-model `api.base_url` is used for inference (preferred: list at `/inference/go/v1`, infer at per-model base).
- **Tests:** `cargo test --locked -p xai-grok-shell -- opencode_go_models`
  - `protocol_metadata_maps_per_model` (keep).
  - `catalog_intersects_availability_and_fails_closed` (keep empty default).
  - **New:** live JSON fixture with `recommended_api: messages` + `api.messages.base_url` ⇒ Messages + that base + `max_completion_tokens`.
  - **New:** `type: embedding` skipped.
  - **New:** `limit.output: 65536` ⇒ `Some(65536)` (replace today’s `assert_eq!(max_completion_tokens, None)`).
  - **New:** `@ai-sdk/google` still omitted (until 6.2).
- **Swappable:** still `ModelEntry.info.{api_backend,auth_scheme,base_url}` — the session already rebuilds `SamplerConfig` from those fields.

### 5.3 P1 — Messages `anthropic-version`

Covered in 5.1 `apply_default_headers`. Separate acceptance: a Messages `SamplingClient` for `ModelProvider::OpenCodeGo` has `anthropic-version` and `x-api-key`, not only Bearer.

### 5.4 P2 — Messages cache markers (after lead types)

- **Acceptance:** When `ToolParam` grows `cache_control` (lead), Go Messages JSON includes `cache_control: {type: ephemeral}` on last tool, last system block, and latest message (OpenCode’s documented set). No 5th breakpoint. Thinking blocks unmarked.
- **Files:** if the lead lands the field on the shared converter, **no Go fork**. If not, do not duplicate a Go-only converter; file a lead note.
- **Tests:** existing `conversation.rs` cache_control counts; add a Go-tagged case only if Go injects extra markers.
- **Swappable:** shared `build_messages_request`.

### 5.5 P2 — cache telemetry

- **Acceptance:** Chat Completions Go streams still populate `cached_prompt_tokens` from `prompt_tokens_details.cached_tokens`. If the object also has `usage.opencode.tokens.cache_read` and `cached_tokens` is 0, map the Go field (only when provider is OpenCode Go — otherwise ignore unknown `opencode` object).
- **Files:** prefer adapter-neutral parse in Chat Completions usage **with default 0** so other providers ignore `opencode`. Lead-owned if the struct is shared.
- **Tests:** `cargo test --locked -p xai-grok-sampler -- stream` with a fixture usage blob.
- **Swappable:** `TokenUsage.cached_prompt_tokens`.

### 5.6 Tests that must keep passing

```sh
cargo test --locked -p xai-grok-shell -- opencode_go_models
cargo test --locked -p xai-grok-sampler -- OpenCodeGo
cargo test --locked -p xai-grok-sampling-types -- prompt_cache_key_reaches_the_wire
```

Pager login/settings only if you touch pager (you should not):

```sh
cargo test --locked -p xai-grok-pager -- login_e2e opencode
```

## 6. Shared-abstraction changes

Ask the coordinating lead before expanding `OPEN_CODE_GO` backends.

### 6.1 Responses for native GPT/Grok/Muse Spark (optional, P1)

- **Exact addition:** `ProviderProfile::OPEN_CODE_GO.backends.responses = Some(ResponsesDialect::OpenAi)` (vanilla, same as Custom). Default `patch_responses_request` for `OpenAi` already strips storage/cache-key Codex extras — verify it does **not** add Codex headers. `OpenCodeGoProvider::prompt_cache_key` stays `None` unless Go docs require `prompt_cache_key` **in addition to** `x-opencode-session`.
- **Why other providers no-op:** dialect is selected from the profile; xAI/Codex/DeepSeek/Meta unchanged.
- **Catalog:** `protocol_for_sdk("@ai-sdk/openai")` / live `responses` → `ApiBackend::Responses` + Bearer + `api.responses.base_url`.
- **Do not** set `hosted_tool_dialect` or `native_web_search`.

### 6.2 Google AI Studio for Gemini-on-Go (optional, P1)

- **Exact addition:** `google_ai_studio: true` on `OPEN_CODE_GO` **or** a per-model backend without flipping the profile’s other models. Prefer per-model `ApiBackend::GoogleAiStudio` + `AuthScheme::Bearer` (Go examples use Bearer, not `x-goog-api-key`) + base `https://opencode.ai/inference/go/google/v1beta`. Confirm auth before copying Gemini’s `x-goog-api-key`.
- **Default no-op:** other providers’ Gemini flags unchanged. Unknown events stay on the Google AI Studio parser.
- **Must** send `x-opencode-session` (already 5.1). Must **not** use zen as the Gemini base.

### 6.3 Messages `CacheControl` TTL / tool breakpoint (P2)

- Add optional `ttl: Option<String>` on `CacheControl` (`skip_serializing_if None`) so Anthropic `5m`/`1h` can serialize later. Default `ephemeral()` remains `{type: ephemeral}` only.
- Add optional `cache_control` on `ToolParam`.
- `apply_cache_breakpoints` marks last tool when tools exist. This is shared with Custom Messages — keep the 4-breakpoint budget (Open Grok already leaves the 4th slot free for gateway automatic caching).
- Other providers: extra fields omitted on the wire if `None`.

### 6.4 Do not add

- No `ConversationRequest` Go-only field for the session header (adapter headers suffice).
- No `x-grok-session-id` alias.
- No hosted-tool dialect.

## 7. Verification

Isolated home:

```sh
export OPENGROK_HOME=/tmp/opengrok-opencode-go-parity
mkdir -p "$OPENGROK_HOME"
```

Package-scoped only (no workspace `cargo test`):

```sh
cargo check --locked -p xai-grok-sampler
cargo check --locked -p xai-grok-shell
cargo test --locked -p xai-grok-shell -- opencode_go_models
cargo test --locked -p xai-grok-sampler -- OpenCodeGo
cargo fmt --all -- --check   # only if you formatted; format owned files if the tree is dirty
```

Live catalog (no secrets): `curl -A 'open-grok/…' https://opencode.ai/inference/go/v1/models` should still list `api` keys; unit fixtures freeze the 2026-11-30 shape.

Do **not** run a real Go turn in CI (needs `OPENCODE_API_KEY`). If a human smoke is available: enable one Messages model and one Chat model, confirm request logs show `x-opencode-session` and `/cache` `cached_tokens` > 0 on turn 2.

## 8. Out of scope

- OpenRouter, custom endpoints, xAI, Codex OAuth, Kimi.
- Decision / embedding / System One APIs.
- Hosted web search, image/video generation, Code Mode.
- Pager visual chrome except if Settings breaks because `OpenCodeGoModelDescriptor` gained a required field — then add serde defaults, do not redesign the checklist.
- Renaming User-Agent `grok-shell` → `open-grok` (branding; not required for Go).
- 1-hour Anthropic TTL as default.

## 9. Handoff template

```markdown
### Slice Completion: slice-12-opencode (OpenCode Go)

1. **Owned Files Modified**:
   - `docs/agents/provider-parity/research/opencode-go.md`
   - `docs/agents/provider-parity/guides/opencode-go.md`
   - (implementation wave:) `crates/codegen/xai-grok-sampler/src/provider.rs`
   - (implementation wave:) `crates/codegen/xai-grok-shell/src/opencode_go_models.rs`

2. **Target Build & Test Evidence**:
   - Command: `cargo check --locked -p xai-grok-shell` / `cargo check --locked -p xai-grok-sampler`
   - Tests: `cargo test --locked -p xai-grok-shell -- opencode_go_models`
   - Tests: `cargo test --locked -p xai-grok-sampler -- OpenCodeGo`

3. **Shared File Integration / Glue Required** (if any):
   - `ProviderProfile::OPEN_CODE_GO.backends.responses = Some(ResponsesDialect::OpenAi)` if native GPT/Grok/Muse Spark should leave Chat Completions.
   - `google_ai_studio: true` (or per-model Google AI Studio) for `gemini-4-argon`.
   - Optional `CacheControl.ttl` + `ToolParam.cache_control` + last-tool mark in `apply_cache_breakpoints`.

4. **Invariants Preserved**:
   - Transport remains model-owned (never provider-wide Chat-only).
   - `opencode_go::api_key` / `OPENCODE_API_KEY` isolated; trusted host `opencode.ai`.
   - No `x-grok-*`, no Codex OAuth/headers, hosted tools still none, Code Mode still Unsupported, xAI services still Denied.
   - Enabled models still default empty.
```
