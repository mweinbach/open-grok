# Wave 0 — Inference provider map, doc-gap audit, and fix guides

**Coordinating lead:** parent agent on `cursor/provider-parity-audit-549f`  
**Kind:** research + documentation only (no Rust behavior change in this wave)  
**Date:** 2026-11-30 (America/New_York)

## Goal

1. Map every inference provider in Open Grok.
2. Compare each implementation to that vendor’s public API docs.
3. Produce a detailed, slice-owned **fix guide** a later sub-agent can execute
   without this conversation.

Standardization targets: swappable providers, maximized cache hit rate
(implicit / explicit / automatic), native + cloud tools, native tool-search /
deferred tools, shared compaction policy, live catalogs with modality and
reasoning capabilities.

## Shared-file owner

The coordinating lead owns:

- `docs/agents/provider-parity/README.md`
- `docs/agents/provider-parity/00-provider-map.md`
- `docs/agents/provider-parity/01-standardization.md`
- `docs/agents/provider-parity/_research-rubric.md`
- `docs/agents/provider-parity/_wave-manifest.md`
- any edits to `docs/agents/providers.md` / `docs/provider-architecture.md` (none in wave 0 unless a factual correction is required)

Workers **must not** edit those files. Workers write only their `ownedPaths`.

## DAG

```text
slice-00-map ─────────────────────────────────────────────┐
                                                          ▼
slice-01-xai ────────┐                                    │
slice-02-codex ──────┤                                    │
slice-03-kimi-plat ──┤                                    │
slice-04-kimi-code ──┤                                    │
slice-05-fireworks ──┤  (parallel, no code edits)         │
slice-06-deepseek ───┤                                    │
slice-07-meta ───────┤                                    │
slice-08-wafer ──────┤                                    │
slice-09-zai ────────┤                                    │
slice-10-runinfra ───┤                                    │
slice-11-gemini ─────┤                                    │
slice-12-opencode ───┤                                    │
slice-13-openrouter ─┤                                    │
slice-14-custom ─────┘                                    │
slice-15-crosscut ── (reads all research once present) ───┤
                                                          ▼
lead synthesizes README + map + standardization + PR
```

Wave 0 has **no file-edit contention** in Rust. Research slices may run in
parallel. `slice-15-crosscut` should still produce a draft from the code +
docs even if sibling reports are incomplete; the lead reconciles.

## Slices

| id | name | ownedPaths | dependsOn | acceptance |
| --- | --- | --- | --- | --- |
| 00 | map | `research/00-provider-map-raw.md` | — | Every `ModelProvider` variant, adapter, catalog, auth scope, backend |
| 01 | xAI | `research/xai.md`, `guides/xai.md` | rubric | Matrix + executable fix guide |
| 02 | Codex | `research/codex.md`, `guides/codex.md` | rubric | Matrix + executable fix guide |
| 03 | Kimi Platform | `research/kimi-platform.md`, `guides/kimi-platform.md` | rubric | Platform-only; do not mix Code keys |
| 04 | Kimi Code | `research/kimi-code.md`, `guides/kimi-code.md` | rubric | Code-only; do not mix Platform keys |
| 05 | Fireworks | `research/fireworks.md`, `guides/fireworks.md` | rubric | Matrix + executable fix guide |
| 06 | DeepSeek | `research/deepseek.md`, `guides/deepseek.md` | rubric | Chat + Responses V4 Flash |
| 07 | Meta | `research/meta.md`, `guides/meta.md` | rubric | Muse Spark Responses |
| 08 | Wafer | `research/wafer.md`, `guides/wafer.md` | rubric | Matrix + executable fix guide |
| 09 | Z AI | `research/zai.md`, `guides/zai.md` | rubric | GLM Coding Plan endpoint |
| 10 | RunInfra | `research/runinfra.md`, `guides/runinfra.md` | rubric | Matrix + executable fix guide |
| 11 | Gemini | `research/gemini.md`, `guides/gemini.md` | rubric | Chat Completions + Google AI Studio |
| 12 | OpenCode Go | `research/opencode-go.md`, `guides/opencode-go.md` | rubric | Chat vs Messages per model |
| 13 | OpenRouter | `research/openrouter.md`, `guides/openrouter.md` | rubric | Opt-in live catalog |
| 14 | Custom | `research/custom.md`, `guides/custom.md` | rubric | Least-privilege BYO profile |
| 15 | Cross-cutting | `research/cross-cutting.md`, `guides/cross-cutting.md` | rubric | Shared adapter/profile/conversation changes |

All `ownedPaths` are relative to `docs/agents/provider-parity/`.

## Later implementation waves (not this PR)

A follow-up wave will assign **disjoint Rust paths** per provider. Shared
integration (`provider.rs` trait defaults, `ProviderProfile` fields,
`ConversationRequest` fields, pager settings) stays with the coordinating
lead. This wave only specifies that glue in each guide’s “Shared-abstraction
changes” section.
