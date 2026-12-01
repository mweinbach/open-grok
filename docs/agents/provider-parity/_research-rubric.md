# Provider parity research rubric

Shared contract for every Open Grok inference-provider audit. Research
sub-agents must follow this file. Implementation sub-agents later follow the
per-provider **fix guide** produced from this rubric.

Do **not** edit Rust, tests, or user-guide prose unless your slice explicitly
owns those paths. This wave is research + documentation only.

## Product invariants (never violate in a proposed fix)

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

Canonical contracts:

- [`docs/provider-architecture.md`](../../provider-architecture.md)
- [`docs/agents/providers.md`](../providers.md)
- [`docs/codex-provider-port.md`](../../codex-provider-port.md)
- [`docs/code-mode-port.md`](../../code-mode-port.md)
- [`.agents/skills/change-open-grok-provider/SKILL.md`](../../../.agents/skills/change-open-grok-provider/SKILL.md)

## Standardization goals (every provider is scored against these)

A later implementation wave should make providers **swappable** at the
`ConversationRequest` / `ConversationResponse` boundary. Score each provider
on the following axes. Mark each cell **Supported / Partial / Missing / N/A
(provider has no API)** and cite both code and public docs.

### A. Prompt caching (maximize hit rate)

- Implicit prefix caching (stable system/tool/history prefix).
- Explicit cache control (`cache_control` / Anthropic-style breakpoints).
- Automatic provider-side caching (OpenAI/xAI/Gemini automatic).
- Session affinity headers / `prompt_cache_key` / `session_id` / `thread_id`.
- Sticky routing (same backend replica / `x-grok-*` / provider cache keys).
- Cache TTL / retention knobs (`prompt_cache_retention`, Gemini implicit cache).
- Reporting: `cached_tokens` / `cache_read` / `cache_write` mapped into Open Grok telemetry (`/cache`).
- Compaction interaction: compacted history must not silently destroy a warm prefix.

### B. Tools

- Client function tools (JSON schema, parallel calls, `tool_choice`).
- Native / hosted / cloud tools (web search, code execution, computer use, file search, image gen, X search, etc.).
- Native **tool search** / deferred tool loading / `tool_search` / `deferred_tools` / MCP meta-tool.
- Strict vs non-strict schemas, additionalProperties, name length, parallel tool call flags.
- Streaming tool-call deltas vs completed-only.
- Tool result size caps and truncation that preserve cache prefixes.

### C. Models and capabilities (from live catalog when possible)

- Live `/models` (or equivalent) vs curated fallback vs intersection policy.
- Context window, max output, max request bytes.
- Multimodality: text, image input, PDF, audio, video, image generation.
- Reasoning efforts / thinking budget / verbosity / summaries.
- Structured output / JSON schema / constrained decoding.
- Streaming, including reasoning deltas.
- Service tiers / priority / `/fast` routers.
- Default model + recommended coding model.

### D. Compaction and history

- Local summary compaction vs provider remote compact.
- Opaque history items (encrypted reasoning, server-side compact carriers).
- Cross-provider switch: plaintext fallback only; never replay foreign opaque items.
- Auxiliary summarizer routing (must not inherit the wrong credentials).

### E. Auth, isolation, live switch

- Credential store, env keys, trusted hosts, 401 refresh, logout.
- FIFO live mutation, fail-closed while unresolved, subagent credential revoke.
- Export boundary, hosted-search source, image/video generation routing.

### F. Wire protocol

- Chat Completions vs Responses vs Messages vs Google AI Studio.
- SSE event coverage; unknown-event policy (strict vs ignore side-channels).
- Request sanitization (strip fields the provider rejects).
- Code Mode transport (`NativeCustomGrammar` / `FunctionEnvelope` / `Unsupported`).

## Implementation map (where to look)

| Layer | Path |
| --- | --- |
| Identity / profile / backends | `crates/codegen/xai-grok-sampling-types/src/types.rs` |
| Neutral conversation model | `crates/codegen/xai-grok-sampling-types/src/conversation.rs` |
| Messages + `cache_control` | `crates/codegen/xai-grok-sampling-types/src/messages.rs` |
| Google AI Studio types | `crates/codegen/xai-grok-sampling-types/src/google_ai_studio.rs` |
| Adapters (no auth) | `crates/codegen/xai-grok-sampler/src/provider.rs` |
| HTTP client | `crates/codegen/xai-grok-sampler/src/client.rs` |
| Streams | `crates/codegen/xai-grok-sampler/src/stream/{chat_completions,responses,messages,google_ai_studio}.rs` |
| Request metadata | `crates/codegen/xai-grok-sampler/src/actor/request_metadata.rs` |
| Session routing / rebuild | `crates/codegen/xai-grok-shell/src/session/` |
| Compaction host | `crates/codegen/xai-grok-shell/src/session/compaction.rs`, `crates/common/xai-grok-compaction/` |
| Tool surface / hosted tools | `crates/codegen/xai-grok-shell/src/session/tool_surface.rs` |
| Code Mode | `crates/codegen/xai-grok-shell/src/session/code_mode.rs`, `crates/codegen/xai-grok-code-mode*` |
| Auth storage | `crates/codegen/xai-grok-shell/src/auth/storage.rs` |
| Codex auth | `crates/codegen/xai-grok-shell/src/codex_auth.rs` |
| Catalogs | `crates/codegen/xai-grok-shell/src/{kimi,fireworks,deepseek,meta,wafer,zai,runinfra,gemini,opencode_go,openrouter,codex,custom}_models.rs` |
| Custom discovery | `crates/codegen/xai-grok-shell/src/custom_providers.rs` |
| UI login / settings | `crates/codegen/xai-grok-pager/src/settings/`, slash login/model |
| Tests | `xai-grok-sampling-types`, `xai-grok-sampler --test test_actor`, shell catalog/auth tests |

`ModelProvider` variants today: `Xai`, `Codex`, `Kimi`, `Fireworks`, `DeepSeek`,
`Meta`, `OpenCodeGo`, `Wafer`, `Zai`, `Runinfra`, `Gemini`, `OpenRouter`, `Custom`.

Kimi Platform vs Kimi Code share `ModelProvider::Kimi` but **must not** share
keys, catalogs, or trusted hosts (`kimi::api_key` vs `kimi_code::api_key`).

## Public-doc research method

1. Use Exa `web_search_exa` to find the **current official** API docs (not blogs first).
2. Use Exa `web_fetch_exa` on the official pages for caching, tools, models, reasoning, compaction.
3. Prefer vendor docs dated or versioned as of 2026 where possible. Record the URL and what the page actually says.
4. If a vendor documents a feature our code never mentions, that is a **gap**.
5. If our code implements a feature the vendor no longer documents or has changed, that is a **staleness / bug**.
6. Do not invent provider capabilities from training data. If the fetch fails, say so.

Starting URLs (verify; follow redirects to current canonical pages):

| Provider | Start here |
| --- | --- |
| xAI | https://docs.x.ai/docs |
| OpenAI Codex / Responses | https://platform.openai.com/docs/api-reference/responses · https://developers.openai.com/codex |
| Kimi Platform (Moonshot) | https://platform.moonshot.ai/docs · https://platform.moonshot.cn/docs |
| Kimi Code | https://platform.kimi.com or coding API docs under api.kimi.com |
| Fireworks | https://docs.fireworks.ai |
| DeepSeek | https://api-docs.deepseek.com |
| Meta / Llama API | https://llama.developer.meta.com · https://docs.llama.meta.com |
| Wafer AI | https://www.wafer.ai · https://docs.wafer.ai if it exists |
| Z AI / GLM | https://docs.z.ai |
| RunInfra | https://runinfra.ai · https://docs.runinfra.ai if it exists |
| Google Gemini | https://ai.google.dev/gemini-api/docs |
| OpenCode Go | search “OpenCode Go API models” / opencode.ai |
| OpenRouter | https://openrouter.ai/docs |
| Custom | OpenAI Chat Completions + Responses + Anthropic Messages public specs |

## Required output files

Write **only** the two paths assigned in your slice. Markdown. No secrets.

### File 1 — gap analysis

Sections, in this order:

1. **Scope** — provider identity, backends, dialect, auth store, trusted hosts.
2. **Code map** — exact files, types, adapter methods, catalog functions, tests. Quote symbols, not huge dumps.
3. **Public contract (2026)** — what the vendor currently documents. Bullet each capability with a URL.
4. **Capability matrix** — table of standardization axes A–F with Supported / Partial / Missing / N/A, code evidence, doc evidence.
5. **Gaps and issues** — numbered, each with: severity (`P0` break / `P1` missing capability / `P2` cache/perf / `P3` polish), current behavior, documented behavior, proposed direction, files that would change.
6. **Cache strategy recommendation** — implicit vs explicit vs automatic; what Open Grok should send; how to measure hits.
7. **Tool strategy recommendation** — client vs hosted vs tool-search/deferred.
8. **Catalog / capability recommendation** — live vs curated, efforts, modality.
9. **Compaction recommendation** — local vs remote; opaque items; cross-provider.
10. **Non-goals / do-not-copy** — behaviors that must stay isolated (xAI headers, Codex OAuth, etc.).

### File 2 — implementation fix guide (for a later sub-agent)

Write this as if the next agent has **never** seen this chat. It must be executable:

1. **Mission** — one paragraph.
2. **Invariants** — copy the product invariants plus provider-specific ones.
3. **Owned paths** — disjoint file list the implementer may edit. Shared files (`provider.rs` registry, `types.rs` profile constants, pager settings) are listed as **glue for the coordinating lead** unless this slice uniquely owns them.
4. **Prerequisite reading** — 5–10 files, in order.
5. **Work items** — numbered, each with:
   - Acceptance criterion (testable).
   - Files to change.
   - Implementation sketch (function names, field names, request JSON shape).
   - Tests to add (`cargo test --locked -p <crate> -- <filter>`).
   - How it stays swappable (which shared type/field, not a one-off).
6. **Shared-abstraction changes** — if the gap needs a new `ConversationRequest` field, `ProviderProfile` flag, or adapter hook, describe the **exact** addition and why other providers should get a default no-op.
7. **Verification** — package-scoped `cargo check` / focused tests only. Isolated `OPENGROK_HOME`.
8. **Out of scope** — neighboring providers, UI chrome unless required for the capability.
9. **Handoff template** — the worker completion template from `.agents/skills/coordinate-agent-teamwork/SKILL.md`.

## Style

- Be specific: function names, JSON keys, header names, model ids, URLs.
- Prefer extending `ProviderAdapter` / `ProviderProfile` over per-provider forks in the shell.
- Never recommend sending another provider’s credentials, opaque history, or `x-grok-*` headers.
- Never recommend inferring provider from a model slug.
