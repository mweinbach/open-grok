# Inference provider parity

This directory is the **wave 0** deliverable: a map of every Open Grok
inference provider, a comparison of each implementation against that vendor's
public API docs, and an executable fix guide for a later implementation
sub-agent.

It does **not** change runtime behavior. Follow-up waves land Rust behind
[`guides/cross-cutting.md`](guides/cross-cutting.md) first, then per-provider
slices with disjoint file ownership.

## How to use this as a later agent

1. Read [`_research-rubric.md`](_research-rubric.md) (invariants + scoring axes).
2. Read [`00-provider-map.md`](00-provider-map.md) (code inventory).
3. Read [`01-standardization.md`](01-standardization.md) once the cross-cutting
   slice has landed (shared seams). Until then use the "Shared types that
   should grow" section of the map.
4. Open **only** your provider's `guides/<name>.md` and the matching
   `research/<name>.md`.
5. Do not edit another provider's files. Shared glue (`ProviderProfile`,
   `ProviderAdapter` defaults, `ConversationRequest` fields, pager settings)
   is coordinating-lead owned unless the guide says otherwise.

## Index

| Slice | Research | Fix guide |
| --- | --- | --- |
| Map | [research/00-provider-map-raw.md](research/00-provider-map-raw.md) | (lead: `00-provider-map.md`) |
| Cross-cutting | [research/cross-cutting.md](research/cross-cutting.md) | [guides/cross-cutting.md](guides/cross-cutting.md) |
| xAI | [research/xai.md](research/xai.md) | [guides/xai.md](guides/xai.md) |
| OpenAI Codex | [research/codex.md](research/codex.md) | [guides/codex.md](guides/codex.md) |
| Kimi Platform | [research/kimi-platform.md](research/kimi-platform.md) | [guides/kimi-platform.md](guides/kimi-platform.md) |
| Kimi Code | [research/kimi-code.md](research/kimi-code.md) | [guides/kimi-code.md](guides/kimi-code.md) |
| Fireworks AI | [research/fireworks.md](research/fireworks.md) | [guides/fireworks.md](guides/fireworks.md) |
| DeepSeek | [research/deepseek.md](research/deepseek.md) | [guides/deepseek.md](guides/deepseek.md) |
| Meta API | [research/meta.md](research/meta.md) | [guides/meta.md](guides/meta.md) |
| Wafer AI | [research/wafer.md](research/wafer.md) | [guides/wafer.md](guides/wafer.md) |
| Z AI | [research/zai.md](research/zai.md) | [guides/zai.md](guides/zai.md) |
| RunInfra | [research/runinfra.md](research/runinfra.md) | [guides/runinfra.md](guides/runinfra.md) |
| Google Gemini | [research/gemini.md](research/gemini.md) | [guides/gemini.md](guides/gemini.md) |
| OpenCode Go | [research/opencode-go.md](research/opencode-go.md) | [guides/opencode-go.md](guides/opencode-go.md) |
| OpenRouter | [research/openrouter.md](research/openrouter.md) | [guides/openrouter.md](guides/openrouter.md) |
| Custom endpoint | [research/custom.md](research/custom.md) | [guides/custom.md](guides/custom.md) |

Wave plan: [`_wave-manifest.md`](_wave-manifest.md).
Canonical runtime contract: [`../providers.md`](../providers.md),
[`../../provider-architecture.md`](../../provider-architecture.md).

## Scoring axes (every guide)

- **A. Caching** — implicit prefix, explicit `cache_control`, automatic vendor cache, session affinity, telemetry.
- **B. Tools** — client functions, native/cloud hosted tools, native tool-search / deferred tools.
- **C. Catalog** — live models, context, modality, reasoning efforts, structured output.
- **D. Compaction** — local vs remote, opaque history, cross-provider plaintext fallback.
- **E. Auth / isolation / live switch** — stores, trusted hosts, export boundary.
- **F. Wire** — backend, SSE, sanitization, Code Mode transport.
