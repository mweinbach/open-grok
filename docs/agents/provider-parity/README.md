# Inference provider parity

Wave 0 **in progress**: map every Open Grok inference provider, compare each
implementation to that vendor's public API, and write an executable fix guide
for a later implementation sub-agent.

This directory does **not** change runtime behavior. Implementation waves must
not start until `guides/cross-cutting.md` and the target provider's
`guides/<name>.md` exist on this branch.

## How to use this as a later agent

1. Read [`_research-rubric.md`](_research-rubric.md) (invariants + scoring axes).
2. Read [`00-provider-map.md`](00-provider-map.md) (code inventory).
3. If `research/00-provider-map-raw.md` is present, use it for file-level
   detail (adapters, sanitizers, tests).
4. Stop unless both `guides/cross-cutting.md` and your
   `guides/<provider>.md` are listed as **landed** below. Do not invent
   implementation work from the map alone.
5. Then open **only** those two guides plus the matching `research/<name>.md`.
   Shared glue (`ProviderProfile`, `ProviderAdapter` defaults,
   `ConversationRequest` fields, pager settings) is coordinating-lead owned
   unless the guide says otherwise.

## Landed

| Slice | Research | Fix guide |
| --- | --- | --- |
| Rubric / manifest | [`_research-rubric.md`](_research-rubric.md), [`_wave-manifest.md`](_wave-manifest.md) | — |
| Map | [research/00-provider-map-raw.md](research/00-provider-map-raw.md) | [00-provider-map.md](00-provider-map.md) |
| Z AI | [research/zai.md](research/zai.md) | [guides/zai.md](guides/zai.md) |
| OpenAI Codex | [research/codex.md](research/codex.md) | [guides/codex.md](guides/codex.md) |
| Custom endpoint | [research/custom.md](research/custom.md) | [guides/custom.md](guides/custom.md) |
| Google Gemini | [research/gemini.md](research/gemini.md) | [guides/gemini.md](guides/gemini.md) |
| OpenCode Go | [research/opencode-go.md](research/opencode-go.md) | [guides/opencode-go.md](guides/opencode-go.md) |
| Meta API | [research/meta.md](research/meta.md) | [guides/meta.md](guides/meta.md) |
| Fireworks AI | [research/fireworks.md](research/fireworks.md) | [guides/fireworks.md](guides/fireworks.md) |
| Wafer AI | [research/wafer.md](research/wafer.md) | [guides/wafer.md](guides/wafer.md) |
| Kimi Code | [research/kimi-code.md](research/kimi-code.md) | [guides/kimi-code.md](guides/kimi-code.md) |
| RunInfra | [research/runinfra.md](research/runinfra.md) | [guides/runinfra.md](guides/runinfra.md) |
| DeepSeek | [research/deepseek.md](research/deepseek.md) | [guides/deepseek.md](guides/deepseek.md) |
| Kimi Platform | [research/kimi-platform.md](research/kimi-platform.md) | [guides/kimi-platform.md](guides/kimi-platform.md) |

## Pending (not yet in tree)

These paths are the intended layout. They are **not** present until a later
commit on this branch adds them. Treat missing files as "not ready", not as
an invitation to implement.

| Slice | Research (pending) | Fix guide (pending) |
| --- | --- | --- |
| Cross-cutting | `research/cross-cutting.md` | `guides/cross-cutting.md` |
| xAI | `research/xai.md` | `guides/xai.md` |
| OpenRouter | `research/openrouter.md` | `guides/openrouter.md` |

Canonical runtime contract: [`../providers.md`](../providers.md),
[`../../provider-architecture.md`](../../provider-architecture.md).

## Scoring axes (every guide, once landed)

- **A. Caching** — implicit prefix, explicit `cache_control`, automatic vendor cache, session affinity, telemetry.
- **B. Tools** — client functions, native/cloud hosted tools, native tool-search / deferred tools.
- **C. Catalog** — live models, context, modality, reasoning efforts, structured output.
- **D. Compaction** — local vs remote, opaque history, cross-provider plaintext fallback.
- **E. Auth / isolation / live switch** — stores, trusted hosts, export boundary.
- **F. Wire** — backend, SSE, sanitization, Code Mode transport.
