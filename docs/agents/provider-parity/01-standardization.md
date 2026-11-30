# Standardization seams (wave 1, coordinating lead)

Executable brief: [`guides/cross-cutting.md`](guides/cross-cutting.md).
Research: [`research/cross-cutting.md`](research/cross-cutting.md).

Land order (do not skip):

1. `CachePolicy` on `ProviderProfile` (`CacheMode` + `CacheAffinityChannels` + retention).
2. Policy-gated Chat Completions `prompt_cache_key` (never for Kimi / Wafer / Z AI / DeepSeek / Custom).
3. Messages `cache_control` + TTL (Automatic = top-level only).
4. `ToolSearchCapability` / `defer_loading` (not a Codex special case).
5. Extra `HostedTool` variants with dialect filter.
6. `CompactionStrategy` (replace `if provider == Codex`).
7. `ModelCapability` on catalog entries (modalities, structured output, cache, tools).
8. Usage mappers (`cache_write_tokens`, DeepSeek `prompt_cache_hit_tokens`).

Affinity headers stay on `ProviderAdapter` overrides, never on
`ConversationRequest`: `x-grok-*`, Codex `session-id`/`thread-id`,
Fireworks `x-session-affinity`, OpenRouter `session_id`, RunInfra
`x-session-id`, OpenCode Go `x-opencode-session`.

Then run one provider `guides/<name>.md` at a time with disjoint file
ownership.
