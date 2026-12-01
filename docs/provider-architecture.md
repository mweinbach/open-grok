# Provider and wire-format architecture

Open Grok keeps model identity, wire format, and credentials as separate
decisions. This is the extension contract for adding a provider or API shape
without accidentally inheriting xAI or Codex behavior.

## The three independent axes

1. `ApiBackend` selects the HTTP protocol: Chat Completions, Responses,
   Messages, or Google AI Studio. It owns endpoint selection and the
   protocol-level conversion to and from the shared `ConversationRequest` /
   `ConversationResponse` model.
2. `ProviderProfile` selects provider policy. It declares supported backends,
   preferred backend, an optional Responses wire dialect, an optional
   hosted-tool schema, native web-search capability, `PromptCachePolicy`,
   `ToolSearchCapability`, `RemoteCompactionKind`, `allows_custom_apply_patch`,
   private request-metadata policy, built-in session credential source, and
   whether xAI-only services may receive data from the provider.
3. `AuthScheme` and `BearerResolver` select request authentication. A model may
   use an explicit API key even when its provider also supports OAuth. A live
   OAuth resolver supplies the bearer and account-scoped headers atomically.

Selecting the Responses backend does not select Codex OAuth, and selecting the
Codex provider does not override an explicit model API key.

## Current built-in mapping

| Provider | Backends | Responses dialect | Hosted tools | Native web search | Prompt cache | Session credential | xAI-only exports |
| --- | --- | --- | --- | --- | --- | --- | --- |
| xAI | Chat, Responses, Messages | xAI | xAI | yes | `x-grok-conv-id` (Chat) / `prompt_cache_key` (Responses) | xAI session | allowed |
| OpenAI Codex | Responses | Codex | OpenAI | yes | `session-id`/`thread-id` + `prompt_cache_key` / `prompt_cache_options` | Codex OAuth | denied |
| Kimi | Chat, Responses, Messages | Kimi | OpenAI (Responses) + client functions | opt-in on Responses | `prompt_cache_key` + `prompt_cache_options` / Messages `cache_control` | provider API key | denied |
| Fireworks AI | Chat, Messages | none | client function tools | no | `x-session-affinity` + `prompt_cache_key` | provider API key | denied |
| DeepSeek direct | Chat, Responses, Messages | DeepSeek | OpenAI (Pro `web_search`, Flash `tool_search`) | yes (V4 Pro) | implicit disk prefix cache | provider API key | denied |
| Meta API | Chat, Responses, Messages | Meta | OpenAI | yes | `prompt_cache_key` + `24h` retention | provider API key | denied |
| Wafer AI | Chat | none | client function tools | no | automatic GPU KV prefix cache | provider API key | denied |
| Z AI | Chat | none | client function tools | no | preserved thinking (`clear_thinking: false`) + implicit cache | provider API key | denied |
| RunInfra | Chat, Messages | none | client function tools | no | `x-session-id` + `x-parent-session-id` + `prompt_cache_key` | provider API key | denied |
| Google Gemini | Google AI Studio (default), Chat | none | Google (`googleSearch`, `urlContext`, `codeExecution`) | yes (native REST) | implicit + `cachedContent` | provider API key | denied |
| OpenCode Go | Chat, Responses, Messages, Google AI Studio | OpenCodeGo | client functions (+ Claude Messages tool search) | no | `x-opencode-session` + `prompt_cache_key` + Messages `cache_control` | provider API key | denied |
| OpenRouter | Chat, Responses, Messages | OpenRouter | OpenRouter + client functions | opt-in | `x-session-id` + `session_id` + `prompt_cache_key` + `cache_control` | provider API key | denied |
| Custom endpoint | Chat, Responses, Messages, Google AI Studio | Custom (vanilla OpenAI) | client function tools | no | fail-closed opt-in (`ogc:` salted key) | user key on the model row | denied |

The sampler's built-in `ProviderAdapter` registry lives in
`crates/codegen/xai-grok-sampler/src/provider/mod.rs` with one strictly
disjoint, credential-free submodule per provider (`provider/<id>.rs`). Shared
cross-provider hygiene runs across all adapters:

- **Cross-provider reasoning & opaque history isolation:** Responses reasoning
  items carry provider+backend provenance (`encode_reasoning_origin_id` /
  `decode_reasoning_origin_id`). Each Responses adapter strips foreign
  `encrypted_content` and opaque blobs before sending, Messages adapters strip
  unsigned `Thinking` blocks, Chat adapters call `strip_foreign_chat_extensions`
  and backfill `reasoning_content` for strict thinking tool loops, and Gemini
  preserves `thoughtSignature` / `extra_content.google.thought_signature` while
  supplying `"skip_thought_signature_validator"` on unsigned cross-provider tool
  calls.
- **Metadata-driven model capabilities:** `ModelInfo` carries provider-neutral
  `input_modalities`, `accepts_images`, `supports_temperature`, and
  `ModelWireCapabilities`. Vision gating (`ModelInfo::accepts_images`),
  native JSON schema selection (`ProviderProfile::supports_native_json_schema`),
  freeform `apply_patch` (`ProviderProfile::allows_custom_apply_patch`), and
  authoritative effort-menu resolution derive from metadata rather than
  provider-name branches.
- **Provider-specific notes:**
  - **xAI**: merges `/v1/language-models` with `/v1/models` on direct API keys,
    filters non-chat image/video models, routes verbatim forks on
    `x-grok-conv-id` affinity, clamps efforts per model family, and strips
    penalties and deprecated `/v1/messages` `cache_control`.
  - **OpenAI Codex**: keeps `<permissions instructions>`, `<multi_agent_mode>`,
    and `<persistent_mode>` anchored in a cache-stable leading developer prefix,
    separates BYOK `api.openai.com` from ChatGPT Codex backends via
    `ResponsesRequestPolicy::base_url`, gates `prompt_cache_retention` vs
    GPT-5.6+ `prompt_cache_options`, guards remote compaction with OAuth-only
    401 refresh and local fallback on 404/5xx/stream failures, and parses rich
    catalog modalities/capabilities.
  - **Kimi**: keeps Platform (`api.moonshot.{ai,cn}`) and Kimi Code
    (`api.kimi.{com,ai}/coding`, 2 MiB request cap) strictly isolated, supports
    K3.1 Pro, migrates `max_tokens` → `max_completion_tokens`, and sanitizes
    Chat, Responses (`ResponsesDialect::Kimi`), and Messages.
  - **Fireworks AI**: curates 9 active serverless models (`glm-5.3*`,
    `deepseek-v4.1-flash*`, `kimi-k3*`, `kimi-k3.1-pro*`), trusts
    `api.fireworks.ai` and `us.api.fireworks.ai`, emits `x-session-affinity` +
    `prompt_cache_key`, excludes Priority tier from Fast/Ultra-fast routers,
    defaults `context_length_exceeded_behavior = "error"`, and raises process
    concurrency cap to 16.
  - **DeepSeek direct**: routes both `deepseek-v4-pro` (text-only, native
    `web_search`) and canonical `deepseek-flash` (multimodal, native
    `tool_search`) over Responses with 1M context, 393k max output, 48 MiB cap,
    and freeform `apply_patch`, while guarding Chat forced `tool_choice` vs
    thinking and rewriting `developer` → `system`.
  - **Meta API**: preserves stateless `store: false`, `reasoning.encrypted_content`,
    `prompt_cache_key`, and `24h` retention while filtering foreign/misplaced
    reasoning items; discovers the 7-model 1M-ctx Muse lineup with
    `META_API_KEY` / `MODEL_API_KEY` and credential-bound fallback.
  - **Wafer AI**: preserves and normalizes `reasoning_effort` (no longer
    stripped), trusts `pass.wafer.ai` and `us.pass.wafer.ai`, and parses full
    live `/v1/models` limits, vision flags, and effort menus.
  - **Z AI**: binds `credential_fingerprint` on fallback catalogs, enforces
    per-family GLM thinking and effort rules (`glm-5.4`, `glm-5.3*`, `glm-5.2`,
    pre-5.2 binary toggle), enables `tool_stream: true` on streaming tool turns,
    and distinguishes multimodal (`glm-5.4`, `glm-5.3-flash*`, `glm-5v*`) from
    text-only GLM rows.
  - **RunInfra**: binds `credential_fingerprint` on fallback catalogs, emits
    `x-session-id` + `x-parent-session-id` + `prompt_cache_key`, trusts
    `api.runinfra.ai` and `api.rightnowai.co` (`RUNINFRA_GATEWAY_KEY` /
    `RIGHTNOW_API_KEY` / `RUNINFRA_API_KEY`), parses full `/v1/models`
    metadata/lifecycle notices, and filters `tool_calling: false` rows.
  - **Google Gemini**: defaults to native `GoogleAiStudio` REST (`/v1beta`,
    `x-goog-api-key`) for Gemini 4 (`hydrogen`, `neon`, `carbon`, `argon`) and
    `3.8-flash` with generation-aware `thinkingLevel`/`thinkingBudget`,
    `serviceTier`, `thoughtSignature` preservation/fallback, and `googleSearch`
    / `urlContext` / `codeExecution` support; explicit `/v1beta/openai` or
    custom overrides stay on Chat Completions.
  - **OpenCode Go**: always sends a non-empty `x-opencode-session` header,
    discovers models via `/inference/go/v1/models` with unified Bearer auth
    across all 4 protocols (`ChatCompletions`, `Responses`, `Messages`,
    `GoogleAiStudio`), preserves `limit.output` and `modalities.input`, and
    filters non-chat/non-tool models.
  - **OpenRouter**: sends canonical `X-OpenRouter-Title` /
    `X-OpenRouter-Categories: cli-agent` + `x-session-id` / `session_id`,
    injects top-level `cache_control` on eligible automatic-caching families,
    disables silent `context-compression` via `plugins`, sets
    `provider.require_parameters = true` for `json_schema`, merges chunked
    `delta.reasoning_details`, trusts `eu.openrouter.ai` / `us.openrouter.ai`,
    prefers `/models/user`, and preserves `architecture.input_modalities`.

### Custom endpoint (user-supplied server address)

`custom` is not a service: it is the profile for a server address the user
typed. Identity still comes from model metadata — each wizard-saved
`[model.<key>]` row carries `provider = "custom"`, its own `base_url`,
`api_backend`, `auth_scheme`, optional capability overrides (`input_modalities`,
`accepts_images`, `supports_temperature`, `wire_capabilities`), and credential.
The host name never selects a protocol, a credential, or a policy; the saved
`api_backend` does.

The profile is deliberately the least privileged one in the table. Code Mode is
`Unsupported`, hosted tools are absent, native web search is off, request
metadata is standard-headers-only, session credential is `ApiKeyOnly`, xAI
services are `Denied`, and HTTP redirects are disabled (`Policy::none()`) on
both discovery and inference so user keys never leak cross-origin on 3xx
responses.

All four protocols (`chat_completions`, `responses`, `messages`,
`google_ai_studio`) are supported and exposed in the `/provider` wizard.
Responses traffic defaults fail-closed (`store: false`, no `previous_response_id`,
no unrequested `include: ["reasoning.encrypted_content"]`, no raw `session_id`
forwarding) while honoring explicit per-model `ModelWireCapabilities` opt-ins
(such as salted `ogc:` prompt-cache keys). Discovery supports paginated
OpenAI `/models`, Anthropic `/v1/models` (`after_id` + `anthropic-version`),
and Google AI Studio `/v1beta/models` (`nextPageToken`, `generateContent`
filter, `"models/"` prefix stripping), with newline-scrubbing key redaction.

`ConversationRequest` and `ConversationResponse` remain provider neutral.
Provider-native opaque history is retained with a typed backend item
(`CodexRawInput` / `ProviderRawInput`) and is projected only by the matching
provider and dialect, so xAI, Codex, Meta, and Kimi opaque history cannot cross
providers on the wire.

## Adding a built-in provider

1. Add the stable provider identity and a complete `ProviderProfile`. Reuse an
   existing dialect or hosted-tool schema when the wire contract is actually
   compatible; do not copy credential behavior merely because endpoints look
   alike.
2. Add exactly one sampler adapter and registry entry. Keep request patches,
   response normalization, unknown-event policy, private headers, cache keys,
   and turn-state behavior behind that adapter.
3. Map each catalog model to an `ApiBackend`. Add a new backend only when the
   request/stream protocol differs; a provider-specific Responses variant
   belongs in the adapter or dialect instead.
4. For API-key models, select the explicit `ApiKeyOnly` session policy,
   configure `AuthScheme`, and leave the live resolver empty. This prevents a
   model without credentials from inheriting the global xAI key. For OAuth,
   implement a provider-owned credential store and
   `BearerResolver`; keep refresh/logout/account headers isolated from every
   other provider.
5. Preserve the monotonic export boundary. Its serialized compatibility field
   is still named `ever_used_codex`, but its runtime and persistence semantics
   apply to every profile that denies xAI services. A schema rename may happen
   later without changing that safety contract.
6. Add table-driven registry coverage plus request, stream, tool, structured
   output, credential-isolation, retry, and export-boundary tests.

A server whose contract is genuinely its own (own credential flow, hosted-tool
schema, or opaque history) is still a compile-time registration: add a profile
and adapter rather than teaching `custom` new tricks. `custom` exists for
endpoints that speak one of the three supported protocols unmodified. The
advanced `[model_providers.<id>]` shared blocks remain available for hand-written
configuration that several model rows inherit.

Remote catalog entries with an explicit unknown provider or backend are
rejected; provider omission remains the legacy xAI default for old catalogs.

## Load-bearing invariants

- Provider identity comes from model metadata, never a model slug or URL.
- API backend selection never grants credentials or provider-private headers.
- Explicit model API keys remain authoritative over built-in OAuth.
- OAuth bearer and account-scoped headers come from one credential snapshot.
- Built-in session credentials are sent only to that provider's trusted
  inference endpoint. Codex development proxies require the explicit
  `GROK_CODEX_INFERENCE_BASE_URL` process-level trust override.
- A provider that denies xAI services closes the session export boundary
  monotonically.
- Hosted tools and opaque response history are serialized only for their
  declared dialect.
- Native and fallback web-search declarations are gated from
  `ProviderProfile`, never model slugs, endpoints, or URL inspection. The
  opt-in Perplexity fallback is therefore Kimi-only; xAI and Codex retain their
  native declarations.
- Unknown future events may be ignored only when the selected adapter opts in;
  malformed known events still fail loudly.
