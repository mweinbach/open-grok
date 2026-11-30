# Cross-cutting seams — implementation fix guide

For the coordinating lead. Land these shared types **before** any
per-provider slice edits catalogs or adapters beyond filling the new
fields. Research: `docs/agents/provider-parity/research/cross-cutting.md`.

## 1. Mission

Make Open Grok providers swappable at `ConversationRequest` /
`ConversationResponse` by putting cache, tool-search, hosted-tool
dialects, compaction, and catalog capabilities on `ProviderProfile` and
`ProviderAdapter` defaults — so Chat Completions and Messages can
participate in caching, native deferred tools are not a Codex fork, and
opaque history stays dialect-private. No vendor-specific product
behavior in this wave beyond filling built-in `ProviderProfile::*`
constants with safe defaults.

## 2. Invariants

1. Provider identity comes from **model metadata**, never a slug or URL.
2. Three independent axes: `ApiBackend` × `ProviderProfile` ×
   `AuthScheme`/`BearerResolver`.
3. Adapters in `xai-grok-sampler/src/provider.rs` stay **credential-free**.
4. Credentials, catalogs, caches, hosted tools, and opaque history **must
   not cross** providers.
5. Explicit model API key wins over built-in OAuth.
6. `$OPENGROK_HOME` / `~/.opengrok` only — never `~/.grok`.
7. Plan-mode edit gating stays in the shell tool path, not only the
   permission manager.
8. Hooks fail open; they are not the security boundary.
9. Root `Cargo.toml` is generated; edit per-crate manifests only.
10. xAI-denying profiles close the monotonic export boundary
    (`ever_used_codex` field name is frozen).
11. **New:** `prompt_cache_key` forwarding is a `CachePolicy` decision,
    not `ApiBackend == Responses`.
12. **New:** Native tool-search / `defer_loading` is a profile
    capability. MCP `search_tool`/`use_tool` remains the portable
    fallback.
13. **New:** Compaction host matches `CompactionStrategy`, never
    `if provider == Codex` once the enum exists.
14. **New:** Custom profile stays least-privilege: no cache keys, no
    hosted dialects, no opaque replay, no `x-grok-*`.
15. **New:** Kimi Platform vs Kimi Code keep separate stores even though
    they share `ModelProvider::Kimi` / one profile.

## 3. Owned paths

This slice is **glue for the coordinating lead**. Per-provider workers
must not edit these until the types land.

**Lead may edit:**

- `crates/codegen/xai-grok-sampling-types/src/types.rs`
- `crates/codegen/xai-grok-sampling-types/src/conversation.rs`
- `crates/codegen/xai-grok-sampling-types/src/messages.rs`
- `crates/codegen/xai-grok-sampling-types/src/google_ai_studio.rs`
  (only if adding unused optional `cachedContents`; prefer omit)
- `crates/codegen/xai-grok-sampler/src/provider.rs`
- `crates/codegen/xai-grok-sampler/src/client.rs` (Chat Completions
  `prompt_cache_key` fill; Messages top-level `cache_control` already
  via mapping)
- `crates/codegen/xai-grok-sampler/src/stream/chat_completions.rs`
- `crates/codegen/xai-grok-sampler/src/stream/responses.rs`
- `crates/codegen/xai-grok-sampler/src/stream/messages.rs`
- `crates/codegen/xai-grok-agent/src/compaction.rs`
- `crates/codegen/xai-grok-shell/src/session/compaction.rs`
- `crates/codegen/xai-grok-shell/src/session/tool_surface.rs`
- `crates/codegen/xai-grok-shell/src/session/code_mode.rs`
- `crates/codegen/xai-grok-shell/src/session/cache_tracker.rs`
- `crates/codegen/xai-grok-shell/src/agent/config.rs` (`ModelEntryConfig`
  + ACP meta projection only)

**Do not edit in this glue PR unless a type will not compile:**
individual `*_models.rs` catalogs (those fill `ModelCapability` in
per-provider waves). `xai-grok-compaction` stays provider-neutral.

## 4. Prerequisite reading

1. `docs/provider-architecture.md`
2. `docs/agents/providers.md`
3. `docs/agents/provider-parity/research/cross-cutting.md`
4. `crates/codegen/xai-grok-sampling-types/src/types.rs` (`ProviderProfile`, `ApiBackend`)
5. `crates/codegen/xai-grok-sampling-types/src/conversation.rs` (`ConversationRequest`, `HostedTool`, `TokenUsage`)
6. `crates/codegen/xai-grok-sampling-types/src/messages.rs` (`CacheControl`, `MessagesRequest`)
7. `crates/codegen/xai-grok-sampler/src/provider.rs` (`ProviderAdapter`, `prompt_cache_key`)
8. `crates/codegen/xai-grok-shell/src/session/compaction.rs` (Codex branch ~1733)
9. `crates/codegen/xai-grok-shell/src/session/tool_surface.rs`
10. OpenAI prompt-caching + tool-search docs and xAI prompt-caching docs
    (URLs in the research file §3)

## 5. Work items

### 5.1 CachePolicy on ProviderProfile

- **Acceptance:** `ProviderProfile` has `cache_policy: CachePolicy`.
  Built-in constants set the table in research §6. `Custom` is
  `CachePolicy::NONE`. Existing profile equality tests updated.
- **Files:** `types.rs`; profile table tests around the
  `has_native_web_search` cases (~2315).
- **Sketch:**

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheMode {
    None,
    Implicit,
    Explicit,
    Automatic,
    ImplicitAndExplicit,
}

/// Legal affinity channels for this profile. Header bytes are applied
/// only by `ProviderAdapter::apply_session_affinity_headers`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CacheAffinityChannels {
    pub prompt_cache_key: bool,
    pub x_grok_conv_id: bool,
    pub codex_session_headers: bool,
    pub fireworks_session: bool,     // x-session-affinity
    pub openrouter_session: bool,    // body session_id / x-session-id
    pub runinfra_session: bool,      // x-session-id (+ x-parent-session-id)
    pub opencode_go_session: bool,   // x-opencode-session
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheRetention {
    None,
    PromptCacheRetention,
    PromptCacheOptionsTtl,
    CacheControlTtl,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CachePolicy {
    pub mode: CacheMode,
    pub affinity: CacheAffinityChannels,
    pub retention: CacheRetention,
    pub reports_reads: bool,
    pub reports_writes: bool,
}

impl CachePolicy {
    pub const NONE: Self = Self {
        mode: CacheMode::None,
        affinity: CacheAffinityChannels {
            prompt_cache_key: false,
            x_grok_conv_id: false,
            codex_session_headers: false,
            fireworks_session: false,
            openrouter_session: false,
            runinfra_session: false,
            opencode_go_session: false,
        },
        retention: CacheRetention::None,
        reports_reads: false,
        reports_writes: false,
    };
    pub fn forwards_prompt_cache_key(self, backend: ApiBackend) -> bool {
        self.affinity.prompt_cache_key
            && matches!(backend, ApiBackend::ChatCompletions | ApiBackend::Responses)
    }
}
```

Do **not** make `ApiBackend::ChatCompletions.forwards_prompt_cache_key()`
unconditionally true. Wafer, Z AI, Kimi Chat, DeepSeek, Gemini, and
Custom omit the body key. Fireworks/xAI/OpenRouter/Meta opt in via
flags. RunInfra prefers `x-session-id` first.

- **Tests:** `cargo test --locked -p xai-grok-sampling-types -- profile`
- **Swappable:** new providers set a constant; no `match ModelProvider`
  in the sampler send path.

### 5.2 Chat Completions (and xAI) participate in `prompt_cache_key`

- **Acceptance:** `ChatCompletionRequest` serializes `prompt_cache_key`
  when set **and** `CachePolicy.affinity.prompt_cache_key` is true.
  `From<ConversationRequest>` copies it. Mapping **omits** the field
  when the policy flag is false (Kimi/Wafer/Z AI/DeepSeek/Custom).
  `ApiBackend::forwards_prompt_cache_key` is deprecated or delegates to
  `CachePolicy::forwards_prompt_cache_key`. xAI adapter
  `prompt_cache_key(Some("s")) == Some("s")`. Custom still `None`.
  Meta **stops stripping** the body key (`patch_meta_responses_request`).
  Existing test `prompt_cache_key_reaches_the_wire_only_where_the_backend_claims`
  is rewritten against policy, not backend-only. `test_actor` Codex
  tests still pass; add xAI Chat + Responses cases that the body key is
  present; add a Wafer/Z AI Chat fixture that the key is **absent**.
- **Files:** `types.rs`, `conversation.rs`, `provider.rs` (`XaiProvider`
  does not need an override if the **default** uses
  `profile.cache_policy`), `client.rs` Chat send (mirror the Responses
  fill at ~2738), `sampler/tests/test_actor.rs`.
- **Wire JSON (Chat Completions):**

```json
{
  "model": "grok-4.7",
  "messages": [{"role": "user", "content": "hi"}],
  "prompt_cache_key": "<cache_affinity_id>"
}
```

xAI may still send `x-grok-conv-id` (existing header path). Docs: body
key wins if both set.

- **Tests:**
  - `cargo test --locked -p xai-grok-sampling-types -- prompt_cache_key`
  - `cargo test --locked -p xai-grok-sampler --test test_actor -- prompt_cache`
- **Swappable:** `ConversationRequest.prompt_cache_key` is the shared
  field; adapters only decide whether to *generate* a default.

### 5.3 Messages automatic + TTL `cache_control`

- **Acceptance:** `CacheControl` has optional `ttl`.
  `MessagesRequest.cache_control` exists. `build_messages_request`
  consults `CachePolicy.mode` (pass policy in, or thread
  `ProviderProfile` through the builder — do **not** sniff the model
  slug). Automatic: top-level only, no in-message markers (Kimi).
  Explicit: keep `apply_cache_breakpoints` + last-tool marker.
  Default built-in Messages users (xAI Messages, OpenCode Go, Custom):
  xAI Messages → Implicit via headers/key on other backends, not
  Anthropic markers unless the profile says Automatic; OpenCode Go
  Messages → Automatic top-level `ephemeral`; Custom Messages → None
  unless we later opt in.
- **Files:** `messages.rs`, `conversation.rs` (`build_messages_request`,
  `apply_cache_breakpoints`), `provider.rs` optional
  `sanitize_messages_request`.
- **Wire JSON (Automatic):**

```json
{
  "model": "kimi-k3.1-pro",
  "max_tokens": 1024,
  "cache_control": {"type": "ephemeral", "ttl": "5m"},
  "messages": [{"role": "user", "content": "Hello"}]
}
```

- **Tests:** extend the existing `count_cache_control` tests; add
  “Automatic emits exactly one top-level key and zero in-message
  markers”. `cargo test --locked -p xai-grok-sampling-types -- cache_control`
- **Swappable:** Messages mapping is generic; policy selects shape.

### 5.4 Native tool-search as profile capability

- **Acceptance:** `ProviderProfile.tool_search: ToolSearchCapability`.
  Default `ClientMetaTools` for built-ins, `None` for Custom.
  `ToolSpec` and Messages `ToolParam` gain `defer_loading: bool` (omit
  when false) and optional `namespace`. Responses mapping emits
  `{"type":"tool_search"}` **only** when capability is
  `OpenAiHosted`/`OpenAiClientExecuted` **and** the catalog model
  capability enables it (glue may add the types and leave emission
  behind `false` until the Codex slice fills the catalog bit).
  `EffectiveToolSurface` does not special-case Codex for search.
  `is_code_mode_deferred_tool` no longer hard-codes `"x_search"`;
  dialect filter omits Xai-only hosted tools from the exec description.
- **Files:** `types.rs`, `conversation.rs`, `messages.rs`,
  `session/tool_surface.rs`, `session/code_mode.rs`.
- **Sketch:**

```rust
pub enum ToolSearchCapability {
    None,
    ClientMetaTools,
    OpenAiHosted,
    OpenAiClientExecuted,
    AnthropicBm25,
    AnthropicRegex,
}
```

MCP `search_tool`/`use_tool` stay registered whenever
`ClientMetaTools` is on. Native dialects **add** wire tools; they do
not remove the client fallback until a later wave proves parity.

- **Tests:** unit tests that OpenAI `tool_search` JSON is absent for
  Kimi/Fireworks/Custom; present for a profile fixture set to
  `OpenAiHosted`. `cargo test --locked -p xai-grok-sampling-types -- tool_search`
  `cargo test --locked -p xai-grok-shell -- tool_surface`
- **Swappable:** shell asks `profile.tool_search`, not `provider.is_codex()`.

### 5.5 HostedTool dialect extensions (types + filter, not product enablement)

- **Acceptance:** `HostedTool` can represent FileSearch, CodeInterpreter,
  ComputerUse, ImageGeneration, Mcp, ToolSearch, GoogleSearch,
  CodeExecution **in addition to** WebSearch/XSearch/ClientCustom.
  `HostedToolDialect::hosted_tools` drops anything the dialect does not
  serialize. OpenAI dialect: WebSearch + new OpenAI-shaped variants
  (still no XSearch). Xai dialect: WebSearch + XSearch only.
  `None` dialect: empty. No pager Settings in this PR.
- **Files:** `conversation.rs` (`HostedTool`, `extra_tool_entries`,
  `BackendToolKind` already has CodeInterpreter — align names).
- **Tests:** table: each dialect × each variant → kept or dropped.
  `cargo test --locked -p xai-grok-sampling-types -- hosted_tools`
- **Swappable:** session continues to pass a candidate list; dialect is
  the gate. Client web-search fallback remains
  `!profile.native_web_search`.

### 5.6 CompactionStrategy per provider

- **Acceptance:** `ProviderProfile.compaction: CompactionStrategy`.
  Codex = `RemoteResponsesV2`; all others `LocalSummary`; Custom
  `LocalSummary`. `session/compaction.rs` matches the enum (and
  Responses backend) instead of `ModelProvider::Codex`.
  `CompactionPolicy.remote_compaction_v2` becomes a **runtime toggle
  inside** the Remote* strategies (unary vs v2), not the way the host
  detects Codex. Opaque replay unchanged (dialect match).
- **Files:** `types.rs`, `xai-grok-agent/src/compaction.rs`,
  `session/compaction.rs`, `session/acp_session_impl/spawn.rs`.
- **Tests:** existing Codex remote compact actor tests still pass; add a
  unit test that a DeepSeek Responses profile does **not** enter the
  remote compact function. `cargo test --locked -p xai-grok-shell -- compact`
- **Swappable:** a future vendor with remote compact sets the enum;
  host stays generic.

### 5.7 ModelCapability on catalog entries

- **Acceptance:** `ModelCapability` exists with
  `input_modalities`/`output_modalities`/`structured_output` /
  `cache` / `tools` (function + hosted kinds + tool_search).
  `ModelEntryConfig` has `pub capability: ModelCapability` with
  serde defaults so old caches deserialize. ACP meta
  `acceptsImages` / `inputModalities` is derived from
  `capability.input_modalities` when non-empty, else existing
  Codex-or-GLM fallback. **Do not** rewrite every `*_models.rs` in
  this PR except to compile (Default).
- **Files:** `types.rs`, `agent/config.rs`, optionally
  `codex_model.rs` as a conversion source.
- **Tests:** serde default; ACP meta with explicit
  `input_modalities: [Text]` ⇒ `acceptsImages: false` without GLM
  slug matching. `cargo test --locked -p xai-grok-shell -- acceptsImages`
- **Swappable:** provider slices only fill the struct.

### 5.8 Telemetry: writes + DeepSeek hits + policy-aware `/cache`

- **Acceptance:** `PromptTokensDetails.cache_write_tokens` deserializes.
  Chat `From<Usage>` copies it into `TokenUsage.cache_creation_prompt_tokens`
  (or a new field if you must keep Anthropic creation separate — prefer
  one portable write counter). Responses mapper copies
  `input_tokens_details.cache_write_tokens` when present (async-openai
  type may need a serde flatten / raw JSON fallback; do not silently
  leave 0 if the field is on the wire). DeepSeek Chat: if
  `prompt_cache_hit_tokens` is present, map it to
  `cached_prompt_tokens`. `CacheTracker` takes `reports_reads` so
  Custom/Wafer with 0 cached tokens on an intact prefix can be
  `NoCacheSupport` while xAI 0-after-turn-1 is `Break`.
- **Files:** `types.rs`, `conversation.rs`,
  `stream/chat_completions.rs`, `stream/responses.rs`,
  `session/cache_tracker.rs`.
- **Tests:** `cargo test --locked -p xai-grok-sampling-types -- cached_prompt`
  `cargo test --locked -p xai-grok-shell -- cache_tracker`
- **Swappable:** `/cache` UI already prints `TokenUsage`; no per-vendor
  status string.

### 5.9 Adapter defaults for Messages sanitizer

- **Acceptance:** `ProviderAdapter::sanitize_messages_request` exists
  and is a no-op. Custom/OpenCode Go may strip fields later. Call it
  from the Messages send path analogously to `sanitize_chat_request`.
- **Files:** `provider.rs`, `client.rs`.
- **Tests:** `cargo test --locked -p xai-grok-sampler --test test_actor -- messages`
- **Swappable:** sanitization stays on the adapter.

## 6. Shared-abstraction changes

Exact additions (all default no-op / fail-closed for Custom):

| Addition | Why other providers get a default no-op |
| --- | --- |
| `ProviderProfile.cache_policy` | Chat-only vendors that 400 on unknown fields set `forwards_prompt_cache_key = false`. |
| `ProviderProfile.tool_search` | `ClientMetaTools` is portable; native enums emit nothing unless set. |
| `ProviderProfile.compaction` | `LocalSummary` is today’s non-Codex path. |
| `ConversationRequest.prompt_cache_retention` / `cache_options` | `skip_serializing_if = None`; older models never see them. |
| `ChatCompletionRequest.prompt_cache_key` | omitted when None **or** `affinity.prompt_cache_key` is false; Fireworks/xAI/OpenAI/Meta/OpenRouter opt in; Kimi/Wafer/Z AI/DeepSeek/Custom omit. |
| `MessagesRequest.cache_control` + `CacheControl.ttl` | omitted when policy is not Automatic/Explicit. |
| `ToolSpec.defer_loading` | omitted when false; only OpenAI/Anthropic native search set true. |
| Extra `HostedTool` variants | dialect filter drops them; Xai/OpenAI/None behavior unchanged if session does not push new variants. |
| `ModelCapability` | empty default; catalogs opt in. |
| `ProviderAdapter::sanitize_messages_request` | no-op default. |
| `ProviderAdapter::prompt_cache_key` default reads `cache_policy.affinity.prompt_cache_key` | Codex/Fireworks/OpenRouter/RunInfra/Go session **headers** stay adapter overrides. Never put those header names on `ConversationRequest`. |

Do **not** add: OAuth fields, trusted hosts, `x-grok-*` on the profile
(already `RequestMetadataPolicy`), or a `match model_id` cache switch.

## 7. Verification

Isolated home: `export OPENGROK_HOME=/tmp/opengrok-crosscut-test`.

```sh
cargo check --locked -p xai-grok-sampling-types
cargo check --locked -p xai-grok-sampler
cargo check --locked -p xai-grok-agent
cargo check --locked -p xai-grok-shell
cargo test --locked -p xai-grok-sampling-types -- prompt_cache
cargo test --locked -p xai-grok-sampling-types -- cache_control
cargo test --locked -p xai-grok-sampling-types -- hosted_tools
cargo test --locked -p xai-grok-sampler --test test_actor -- prompt_cache
cargo test --locked -p xai-grok-shell -- tool_surface
cargo test --locked -p xai-grok-shell -- cache_tracker
```

No workspace-wide `cargo test`. Format only owned files if concurrent
edits exist (`git status --short` first).

## 8. Out of scope

- Per-provider catalog live `/models` parsers (except compiling
  `ModelCapability` defaults).
- Enabling OpenAI `tool_search` on production Codex models (Codex slice
  after types exist).
- New hosted tools in the TUI (file_search UI, computer use, …).
- Changing Kimi Platform vs Code credential isolation.
- Renaming `ever_used_codex`.
- `xai-grok-compaction` algorithm changes.
- Pager chrome for `/cache` beyond consuming existing
  `CacheSummary` fields.
- Gemini explicit `cachedContents` objects (Gemini 4 docs: implicit
  only).

## 9. Handoff template

```markdown
### Slice Completion: slice-15-crosscut (shared seams)

1. **Owned Files Modified**:
   - `docs/agents/provider-parity/research/cross-cutting.md`
   - `docs/agents/provider-parity/guides/cross-cutting.md`

2. **Target Build & Test Evidence**:
   - Research-only wave: no Rust edits, no `cargo test`.
   - Public docs fetched 2026-11-30 (OpenAI prompt caching + tool
     search, Anthropic cache_control + tool search, xAI prompt
     caching, Gemini implicit cache, Fireworks, DeepSeek, OpenRouter,
     Kimi Messages top-level cache_control).

3. **Shared File Integration / Glue Required**:
   Land §5 types in this order: `CachePolicy` → Chat Completions
   `prompt_cache_key` → Messages `cache_control` →
   `ToolSearchCapability` / `ToolSpec.defer_loading` → `HostedTool`
   variants → `CompactionStrategy` → `ModelCapability` → usage
   mappers. Then per-provider slices only fill constants and catalogs.

   Recommended shared type/field list is in research §“Recommended
   shared type / field list” and guide §6.

4. **Invariants Preserved**:
   - Adapters remain credential-free.
   - Custom stays least-privilege.
   - Opaque history stays dialect-gated.
   - No `~/.grok`.
   - No provider inferred from slug.
```
