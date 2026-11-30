# Inference provider parity

Wave 0 **research complete** (documentation only). Every built-in inference
provider has a public-doc gap analysis and an executable fix guide. This
directory does **not** change runtime behavior.

Implementation waves start with [`guides/cross-cutting.md`](guides/cross-cutting.md)
(`CachePolicy`, `ToolSearchCapability`, `CompactionStrategy`,
`ModelCapability`). Per-provider slices fill those fields; they must not fork
`ConversationRequest` for affinity headers.

## How to use this as a later agent

1. Read [`_research-rubric.md`](_research-rubric.md) (invariants + scoring axes).
2. Read [`00-provider-map.md`](00-provider-map.md) and
   [`research/00-provider-map-raw.md`](research/00-provider-map-raw.md).
3. Land [`guides/cross-cutting.md`](guides/cross-cutting.md) first
   (coordinating-lead owned: `ProviderProfile`, `ProviderAdapter` defaults,
   `ConversationRequest` fields).
4. Then open **only** your provider's `guides/<name>.md` plus
   `research/<name>.md`. Do not edit another provider's files.

## Index

| Slice | Research | Fix guide |
| --- | --- | --- |
| Rubric / manifest | [`_research-rubric.md`](_research-rubric.md), [`_wave-manifest.md`](_wave-manifest.md) | — |
| Map | [research/00-provider-map-raw.md](research/00-provider-map-raw.md) | [00-provider-map.md](00-provider-map.md) |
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

Canonical runtime contract: [`../providers.md`](../providers.md),
[`../../provider-architecture.md`](../../provider-architecture.md).
Shared-type order: [`01-standardization.md`](01-standardization.md).

## Scoring axes

- **A. Caching** — implicit prefix, explicit `cache_control`, automatic vendor cache, session affinity, telemetry.
- **B. Tools** — client functions, native/cloud hosted tools, native tool-search / deferred tools.
- **C. Catalog** — live models, context, modality, reasoning efforts, structured output.
- **D. Compaction** — local vs remote, opaque history, cross-provider plaintext fallback.
- **E. Auth / isolation / live switch** — stores, trusted hosts, export boundary.
- **F. Wire** — backend, SSE, sanitization, Code Mode transport.
