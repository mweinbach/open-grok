//! Default settings catalog — declares every user-tunable preference
//! registered in the settings modal.
//!
//! Defaults come from `UiConfig::default()` for SHELL/SHARED settings.
//! The `defaults_match_ui_config_default` test enforces this.

use super::registry::{
    DynamicEnumSource, EnumChoice, SettingCategory, SettingKind, SettingMeta, SettingOwner,
};
use crate::appearance::ScrollMode;
use crate::appearance::TextSelection;
use crate::appearance::permission_cursor::DefaultSelectedPermission;

use xai_grok_shell::agent::config::{Feature, UiConfig};
use xai_grok_tools::implementations::grok_build::ask_user_question;

// ---------------------------------------------------------------------------
// Int bounds for `max_thoughts_width`.
//
// Stored as `u16` in `UiConfig`, exposed as `i64` for registry uniformity.
// 40 = min readable width on 80-col terminal; 500 = max before
// "obviously wrong" territory. `pub(crate)` so the dispatcher's clamp
// and the shell helper's defensive clamp share these bounds.
pub(crate) const MAX_THOUGHTS_WIDTH_MIN: i64 = 40;
pub(crate) const MAX_THOUGHTS_WIDTH_MAX: i64 = 500;

/// Registry key for `max_thoughts_width`. Shared between the registry
/// definition and the live-wrap-preview gate in the int stepper.
pub(crate) const MAX_THOUGHTS_WIDTH_KEY: &str = "max_thoughts_width";

// ---------------------------------------------------------------------------
// Theme choice catalogs.
//
// Canonical names MUST match `ThemeKind::display_name()`.
// Shared by `theme`, `auto_dark_theme`, and `auto_light_theme`;
// auto-* sub-pickers drop "auto" to avoid circular reference.
// Bounded by `MAX_PICKER_CHOICES`.
// ---------------------------------------------------------------------------

/// Full theme catalog including the "auto" meta-variant. Used by `theme` only.
const THEME_CHOICES: &[EnumChoice] = &[
    EnumChoice {
        canonical: "auto",
        display: "Auto",
        description: "Follow system dark/light appearance.",
    },
    EnumChoice {
        canonical: "groknight",
        display: "Grok Night",
        description: "Neutral dark with magenta accent.",
    },
    EnumChoice {
        canonical: "grokday",
        display: "Grok Day",
        description: "Light theme for bright environments.",
    },
    EnumChoice {
        canonical: "tokyonight",
        display: "Tokyo Night",
        description: "Dark + blue-tinted; needs truecolor.",
    },
    // ASCII "Rose Pine Moon" (not "Rosé") for cross-terminal compatibility.
    EnumChoice {
        canonical: "rosepine-moon",
        display: "Rose Pine Moon",
        description: "Muted dark with mauve accents; needs truecolor.",
    },
    EnumChoice {
        canonical: "oscura-midnight",
        display: "Oscura Midnight",
        description: "Deep dark with warm accents; needs truecolor.",
    },
];

// ---------------------------------------------------------------------------
// Permission-mode catalog.
//
// Persisted values map onto runtime flags:
//   "always-approve" ↔ yolo_mode = true  (auto-approve all)
//   "auto"           ↔ auto_mode = true  (LLM classifier; not full yolo)
//   "ask"            ↔ both false (interactive prompts)
//   "default"        ↔ both false (agent's default — currently Ask)
//
// Canonical strings match `load_permission_mode`. `supports_preview:
// false` because toggling YOLO drains the permission queue (unsafe
// for per-keystroke preview).
//
// Adding new modes requires: (1) `PermissionModeKind` variant,
// (2) `EnumChoice` here, (3) `set_yolo_mode_inner` update,
// (4) `load_permission_mode` arm, (5) tests. `Plan` is excluded —
// it lives on its own `plan_mode` setting.
// ---------------------------------------------------------------------------

// Choice order: safe → classifier → unsafe (Default → Ask → Auto → Always approve).
// "Always approve" at the end creates a speed bump against
// accidental selection.
const PERMISSION_MODE_CHOICES: &[EnumChoice] = &[
    // "default" = agent's default behavior. Same as "ask" at runtime;
    // distinct on disk and in the modal indicator.
    EnumChoice {
        canonical: "default",
        display: "Default",
        description: "Use the agent's default permission behavior (currently equivalent to Ask).",
    },
    EnumChoice {
        canonical: "ask",
        display: "Ask",
        description: "Prompt for permission before tool actions.",
    },
    EnumChoice {
        canonical: "auto",
        display: "Auto",
        description: "LLM classifier approves safe tools; dangerous actions may still prompt or deny.",
    },
    EnumChoice {
        canonical: "always-approve",
        display: "Always approve",
        description: "Auto-approve every tool action. Skips ALL permission prompts.",
    },
];

const CODE_MODE_CHOICES: &[EnumChoice] = &[
    EnumChoice {
        canonical: "direct",
        display: "Direct",
        description: "Expose ordinary tools directly; do not add the Code Mode transport.",
    },
    EnumChoice {
        canonical: "code_mode",
        display: "Code Mode",
        description: "Expose exec and wait alongside ordinary top-level tools.",
    },
    EnumChoice {
        canonical: "code_mode_only",
        display: "Code Mode Only",
        description: "Expose ordinary tools only through nested tools.* calls.",
    },
];

const IMAGE_GENERATION_PROVIDER_CHOICES: &[EnumChoice] = &[
    EnumChoice {
        canonical: "grok",
        display: "Grok Imagine",
        description: "Use xAI Imagine with isolated xAI credentials.",
    },
    EnumChoice {
        canonical: "openai",
        display: "OpenAI Images",
        description: "Use gpt-image-2 through the Codex Images API and isolated ChatGPT Codex credentials.",
    },
];

// ---------------------------------------------------------------------------
// Coding-data-sharing catalog.
//
// Persisted in auth metadata (`AuthEntry::coding_data_retention_opt_out`),
// NOT config.toml. Two choices only — the pager has no `Option`/`Unset`
// representation for this field.
//
// `supports_preview: false` — toggling fires an async ACP call that
// can fail. Commit on Enter only.
// ---------------------------------------------------------------------------

// The setting's own description carries the full explanation, so the choices
// are bare labels — an empty description collapses each to a single line.
const CODING_DATA_SHARING_CHOICES: &[EnumChoice] = &[
    EnumChoice {
        canonical: "opt-in",
        display: "Opt in",
        description: "",
    },
    EnumChoice {
        canonical: "opt-out",
        display: "Opt out",
        description: "",
    },
];

// ---------------------------------------------------------------------------
// Kimi service catalog.
//
// Kimi Platform and Kimi Code use different base URLs, model catalogs, and
// non-interchangeable credentials. The selector therefore chooses a service
// profile rather than merely rewriting one URL under a shared key.
// ---------------------------------------------------------------------------

const KIMI_API_ENDPOINT_CHOICES: &[EnumChoice] = &[
    EnumChoice {
        canonical: "platform",
        display: "Kimi Platform",
        description: "Pay-as-you-go API at api.moonshot.ai with the Platform model catalog.",
    },
    EnumChoice {
        canonical: "code",
        display: "Kimi Code",
        description: "Kimi membership coding API at api.kimi.com with coding-specific models.",
    },
];

// ---------------------------------------------------------------------------
// Plan-mode catalog.
//
// PAGER-owned, per-session, ACP-mediated via `session/set_mode`.
// NOT persisted to config.toml — resets every session start.
//
// Uses `on`/`off` canonical strings (not the shell's `plan`/`default`
// wire ids). `Ask` mode is intentionally not exposed here — it's
// only reachable via Shift+Tab.
//
// `supports_preview: false` — toggling fires an ACP request that
// gates tool dispatch. Commit on Enter only.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Default-selected-permission catalog.
//
// Persisted to `[ui].default_selected_permission` in config.toml. Controls
// which row the cursor preselects on the FIRST permission prompt of a
// session; after the user confirms any prompt, the cursor sticks to the
// last-used option kind. `always_allow_all_sessions` (the effective default)
// lands the cursor on the "Always allow on all sessions" / enable-always-approve
// row explicitly, via `is_enable_always_approve_option` — not via index 0; the
// other three map onto `acp::PermissionOptionKind::{AllowOnce, AllowAlways,
// Reject*}`.
//
// `supports_preview: false` — permission prompts aren't open in the modal
// background, so there's no live preview surface.
// ---------------------------------------------------------------------------

// Order matches the live permission prompt rendering (YOLO -> always-allow
// -> allow-once -> reject) so the picker mirrors what the user sees on the
// real prompt.
// Canonicals + display labels come from `DefaultSelectedPermission` (the
// single source of truth) so this table can never drift from the parser,
// the dispatch toast, or the cursor logic.
const DEFAULT_SELECTED_PERMISSION_CHOICES: &[EnumChoice] = &[
    EnumChoice {
        canonical: DefaultSelectedPermission::AlwaysAllowAllSessions.as_canonical(),
        display: DefaultSelectedPermission::AlwaysAllowAllSessions.display(),
        description: "",
    },
    EnumChoice {
        canonical: DefaultSelectedPermission::AllowCommandAlways.as_canonical(),
        display: DefaultSelectedPermission::AllowCommandAlways.display(),
        description: "",
    },
    EnumChoice {
        canonical: DefaultSelectedPermission::AllowOnce.as_canonical(),
        display: DefaultSelectedPermission::AllowOnce.display(),
        description: "",
    },
    EnumChoice {
        canonical: DefaultSelectedPermission::Reject.as_canonical(),
        display: DefaultSelectedPermission::Reject.display(),
        description: "",
    },
];

const PLAN_MODE_CHOICES: &[EnumChoice] = &[
    EnumChoice {
        canonical: "off",
        display: "Off",
        description: "Agent runs tools and edits files directly (default).",
    },
    EnumChoice {
        canonical: "on",
        display: "On",
        description: "Agent summarises a plan and asks for approval before running tools.",
    },
];

// Mid-turn follow-up routing. SHARED-owned, persisted to
// `[ui].follow_up_behavior`. Canonicals match `FollowUpBehavior::as_canonical`.
const FOLLOW_UP_BEHAVIOR_CHOICES: &[EnumChoice] = &[
    EnumChoice {
        canonical: "queue",
        display: "Queue",
        description: "Hold follow-ups until the current turn finishes.",
    },
    EnumChoice {
        canonical: "steer",
        display: "Steer",
        description: "Inject follow-ups mid-turn at the next tool or model step.",
    },
];

// ---------------------------------------------------------------------------
// Mermaid-rendering catalog.
//
// SHELL-owned: persisted to `[ui].render_mermaid`, with a pager-side
// process-wide cache mirror (`appearance::cache::*_render_mermaid`) for the
// render hot path. Canonicals match `RenderMermaid::as_canonical`.
// ---------------------------------------------------------------------------

const RENDER_MERMAID_CHOICES: &[EnumChoice] = &[
    EnumChoice {
        canonical: "auto",
        display: "Auto",
        description: "Show diagrams with a clickable row to open/copy the rendered image.",
    },
    EnumChoice {
        canonical: "on",
        display: "On",
        description: "Same as auto: always show the clickable affordance row.",
    },
    EnumChoice {
        canonical: "off",
        display: "Off",
        description: "Always show the raw Mermaid source as a code block.",
    },
];

// Scroll-input catalog. SHELL-owned, persisted to `[ui].scroll_mode`.
// Canonical strings match `ScrollMode::as_canonical` (pinned by test).
const SCROLL_MODE_CHOICES: &[EnumChoice] = &[
    EnumChoice {
        canonical: ScrollMode::Auto.as_canonical(),
        display: "Auto-detect",
        description: "Detect wheel vs trackpad per gesture from event timing. Default.",
    },
    EnumChoice {
        canonical: ScrollMode::Wheel.as_canonical(),
        display: "Mouse wheel",
        description: "Always treat scrolling as wheel notches (fixed lines per tick).",
    },
    EnumChoice {
        canonical: ScrollMode::Trackpad.as_canonical(),
        display: "Trackpad",
        description: "Always treat scrolling as a trackpad (fractional accumulation).",
    },
];

const TEXT_SELECTION_CHOICES: &[EnumChoice] = &[
    EnumChoice {
        canonical: TextSelection::Flash.as_canonical(),
        display: "Flash after copy",
        description: "Brief highlight on mouse-up, then clear. Double-click toggles fold. Default.",
    },
    EnumChoice {
        canonical: TextSelection::Hold.as_canonical(),
        display: "Hold until dismissed",
        description: "Keep the selection visible until Esc, click, or scroll. Double-click toggles fold.",
    },
    EnumChoice {
        canonical: TextSelection::WordSelect.as_canonical(),
        display: "Word select (terminal-like)",
        description: "Double-click selects & copies a word, triple-click a paragraph; selection stays until dismissed.",
    },
];

// Hunk-tracker-mode catalog. SHELL-owned, persisted to `[ui].hunk_tracker_mode`.
// `disabled` is accepted as an alias for `off` at parse time but not surfaced
// as a choice.
const HUNK_TRACKER_MODE_CHOICES: &[EnumChoice] = &[
    EnumChoice {
        canonical: "agent_only",
        display: "Agent only",
        description: "Track only files the agent edits (default).",
    },
    EnumChoice {
        canonical: "all_dirty",
        display: "All dirty",
        description: "Track every git-dirty file, including external edits.",
    },
    EnumChoice {
        canonical: "off",
        display: "Off",
        description: "Disable hunk tracking entirely. Also disables LOC tracking.",
    },
];

const SCREEN_MODE_CHOICES: &[EnumChoice] = &[
    EnumChoice {
        canonical: "fullscreen",
        display: "Fullscreen",
        description: "Launch Open Grok in the standard fullscreen TUI. Default when unset.",
    },
    EnumChoice {
        canonical: "minimal",
        display: "Minimal",
        description: "Launch Open Grok in scrollback-native (minimal) mode.",
    },
];

// Voice-capture-mode catalog. SHELL-owned, persisted to `[ui].voice_capture_mode`.
// `hold` is gated on `kitty_releases_reported`; `effective_enum_choices` hides it
// elsewhere, and it falls back to `toggle` at runtime. "Kitty-protocol terminal"
// in the copy below is a deliberate user-facing simplification: Alacritty <= 0.14
// negotiates the protocol yet never reports releases, so hold stays hidden there.
const VOICE_CAPTURE_MODE_CHOICES: &[EnumChoice] = &[
    EnumChoice {
        canonical: "toggle",
        display: "Toggle",
        description: "Ctrl+Space / F8 starts dictation; press again (or Esc/Enter) to stop.",
    },
    EnumChoice {
        canonical: "hold",
        display: "Hold to talk",
        description: "Hold Ctrl+Space / F8 to record, release to stop. Needs a Kitty-protocol terminal.",
    },
];

// Voice STT language choices for the settings modal.
//
// Concrete codes must match `xai_grok_voice::STT_LANGUAGES` (official Grok STT
// catalog — https://docs.x.ai/developers/model-capabilities/audio/speech-to-text).
// `auto` is client-only; the voice crate resolves it to a concrete code before
// the STT handshake. Order: English (default), System, then remaining languages
// A–Z by English name. A registry unit test locks this list to the voice crate.
const VOICE_STT_LANGUAGE_CHOICES: &[EnumChoice] = &[
    EnumChoice {
        canonical: "en",
        display: "English",
        description: "",
    },
    EnumChoice {
        canonical: "auto",
        display: "System",
        description: "Use the system locale when it is a supported STT language; otherwise English.",
    },
    EnumChoice {
        canonical: "ar",
        display: "Arabic",
        description: "",
    },
    EnumChoice {
        canonical: "cs",
        display: "Czech",
        description: "",
    },
    EnumChoice {
        canonical: "da",
        display: "Danish",
        description: "",
    },
    EnumChoice {
        canonical: "nl",
        display: "Dutch",
        description: "",
    },
    EnumChoice {
        canonical: "fil",
        display: "Filipino",
        description: "",
    },
    EnumChoice {
        canonical: "fr",
        display: "French",
        description: "",
    },
    EnumChoice {
        canonical: "de",
        display: "German",
        description: "",
    },
    EnumChoice {
        canonical: "hi",
        display: "Hindi",
        description: "",
    },
    EnumChoice {
        canonical: "id",
        display: "Indonesian",
        description: "",
    },
    EnumChoice {
        canonical: "it",
        display: "Italian",
        description: "",
    },
    EnumChoice {
        canonical: "ja",
        display: "Japanese",
        description: "",
    },
    EnumChoice {
        canonical: "ko",
        display: "Korean",
        description: "",
    },
    EnumChoice {
        canonical: "mk",
        display: "Macedonian",
        description: "",
    },
    EnumChoice {
        canonical: "ms",
        display: "Malay",
        description: "",
    },
    EnumChoice {
        canonical: "fa",
        display: "Persian",
        description: "",
    },
    EnumChoice {
        canonical: "pl",
        display: "Polish",
        description: "",
    },
    EnumChoice {
        canonical: "pt",
        display: "Portuguese",
        description: "",
    },
    EnumChoice {
        canonical: "ro",
        display: "Romanian",
        description: "",
    },
    EnumChoice {
        canonical: "ru",
        display: "Russian",
        description: "",
    },
    EnumChoice {
        canonical: "es",
        display: "Spanish",
        description: "",
    },
    EnumChoice {
        canonical: "sv",
        display: "Swedish",
        description: "",
    },
    EnumChoice {
        canonical: "th",
        display: "Thai",
        description: "",
    },
    EnumChoice {
        canonical: "tr",
        display: "Turkish",
        description: "",
    },
    EnumChoice {
        canonical: "vi",
        display: "Vietnamese",
        description: "",
    },
];

/// Concrete-only theme catalog (excludes "auto"). Used by both
/// `auto_dark_theme` and `auto_light_theme`. No dark/light filtering —
/// the user can pair any theme with any system-appearance bucket.
const CONCRETE_THEME_CHOICES: &[EnumChoice] = &[
    EnumChoice {
        canonical: "groknight",
        display: "Grok Night",
        description: "Neutral dark with magenta accent.",
    },
    EnumChoice {
        canonical: "grokday",
        display: "Grok Day",
        description: "Light theme for bright environments.",
    },
    EnumChoice {
        canonical: "tokyonight",
        display: "Tokyo Night",
        description: "Dark + blue-tinted; needs truecolor.",
    },
    EnumChoice {
        canonical: "rosepine-moon",
        display: "Rose Pine Moon",
        description: "Muted dark with mauve accents; needs truecolor.",
    },
    EnumChoice {
        canonical: "oscura-midnight",
        display: "Oscura Midnight",
        description: "Deep dark with warm accents; needs truecolor.",
    },
];

/// Child settings shown inside the "Show contextual hints" group sub-sheet.
/// Keys match the `[ui.contextual_hints]` serde fields (namespaced so they stay
/// globally unique — bare `plan_mode` collides with the plan-mode enum row).
/// They are registered as normal Bool settings but hidden from the top-level
/// list (`build_rows` skips any key that is a group child).
const CONTEXTUAL_HINTS_CHILDREN: &[&str] = &[
    "contextual_hints.undo",
    "contextual_hints.plan_mode",
    "contextual_hints.image_input",
    "contextual_hints.send_now",
    "contextual_hints.small_screen",
    "contextual_hints.word_select",
    "contextual_hints.ssh_wrap",
];

/// Settings → Models → Custom models sub-sheet: saved entries plus the add-model draft.
const CUSTOM_MODELS_CHILDREN: &[&str] = &[
    "custom_models.list",
    "custom_model_id",
    "custom_model_slug",
    "custom_model_name",
    "custom_model_provider",
    "custom_model_base_url",
    "custom_model_context_window",
    "custom_model_max_context_window",
    "custom_model_backend",
    "custom_model_env_key",
    "custom_model_save",
    "custom_provider_wizard",
];

pub(crate) const CUSTOM_MODEL_CONTEXT_WINDOW_MIN: i64 = 1_000;
pub(crate) const CUSTOM_MODEL_CONTEXT_WINDOW_MAX: i64 = 4_000_000;
pub(crate) const CUSTOM_MODEL_CONTEXT_WINDOW_DEFAULT: i64 = 200_000;

const CUSTOM_MODEL_PROVIDER_CHOICES: &[EnumChoice] = &[
    EnumChoice {
        canonical: "",
        display: "(inherit)",
        description: "Use the default provider for this catalog key.",
    },
    EnumChoice {
        canonical: "custom",
        display: "Custom endpoint",
        description: "A server address you supplied (base_url plus an explicit auth_scheme).",
    },
    EnumChoice {
        canonical: "zai",
        display: "Z AI",
        description: "api.z.ai GLM Coding Plan (ZAI_API_KEY).",
    },
    EnumChoice {
        canonical: "runinfra",
        display: "RunInfra",
        description: "api.runinfra.ai Chat Completions (RUNINFRA_GATEWAY_KEY).",
    },
    EnumChoice {
        canonical: "gemini",
        display: "Google Gemini",
        description: "Google AI Studio Chat Completions (GEMINI_API_KEY).",
    },
    EnumChoice {
        canonical: "wafer",
        display: "Wafer AI",
        description: "pass.wafer.ai Chat Completions (WAFER_API_KEY).",
    },
    EnumChoice {
        canonical: "kimi",
        display: "Kimi",
        description: "Kimi Platform / Moonshot.",
    },
    EnumChoice {
        canonical: "fireworks",
        display: "Fireworks AI",
        description: "Fireworks AI Chat Completions.",
    },
    EnumChoice {
        canonical: "deepseek",
        display: "DeepSeek",
        description: "Direct DeepSeek API.",
    },
    EnumChoice {
        canonical: "meta",
        display: "Meta",
        description: "Meta Model API.",
    },
    EnumChoice {
        canonical: "xai",
        display: "xAI",
        description: "xAI Grok.",
    },
    EnumChoice {
        canonical: "opencode_go",
        display: "OpenCode Go",
        description: "OpenCode Go catalog.",
    },
    EnumChoice {
        canonical: "openrouter",
        display: "OpenRouter",
        description: "OpenRouter catalog.",
    },
];

const CUSTOM_MODEL_BACKEND_CHOICES: &[EnumChoice] = &[
    EnumChoice {
        canonical: "chat_completions",
        display: "Chat Completions",
        description: "OpenAI-compatible /v1/chat/completions.",
    },
    EnumChoice {
        canonical: "responses",
        display: "Responses",
        description: "OpenAI-compatible /v1/responses.",
    },
    EnumChoice {
        canonical: "messages",
        display: "Messages",
        description: "Anthropic-compatible /v1/messages.",
    },
    EnumChoice {
        canonical: "google_ai_studio",
        display: "Google AI Studio",
        description: "Gemini-compatible /v1beta/models/:streamGenerateContent.",
    },
    EnumChoice {
        canonical: "gemini_interactions",
        display: "Gemini Interactions",
        description: "Gemini native /v1beta/interactions (steps + multimodal tools).",
    },
];

/// Web-search-source choices for providers whose default is xAI search.
const WEB_SEARCH_SOURCE_XAI_DEFAULT_CHOICES: &[EnumChoice] = &[
    EnumChoice {
        canonical: "xai",
        display: "xAI",
        description: "xAI web search via the client tool (requires xAI sign-in)",
    },
    EnumChoice {
        canonical: "perplexity",
        display: "Perplexity",
        description: "Perplexity Search API (requires Perplexity API key)",
    },
];

/// Web-search-source choices for Codex (native default).
const WEB_SEARCH_SOURCE_CODEX_CHOICES: &[EnumChoice] = &[
    EnumChoice {
        canonical: "native",
        display: "Native",
        description: "OpenAI's built-in web search",
    },
    EnumChoice {
        canonical: "xai",
        display: "xAI",
        description: "xAI web search via the client tool (requires xAI sign-in)",
    },
    EnumChoice {
        canonical: "perplexity",
        display: "Perplexity",
        description: "Perplexity Search API (requires Perplexity API key)",
    },
];

/// Build the catalog. Called once at process start via
/// `SettingsRegistry::defaults()`.
pub fn default_settings() -> Vec<SettingMeta> {
    // Shell schema defaults, used as registry source of truth.
    let ui_default = UiConfig::default();

    vec![
        SettingMeta {
            key: "compact_mode",
            category: SettingCategory::Appearance,
            owner: SettingOwner::Shared,
            label: "Compact mode",
            description: "Reduce padding around messages for more content density. \
                          Auto-enabled while the terminal is 20 rows or shorter.",
            keywords: &[
                "compact", "density", "padding", "tight", "small", "screen", "auto",
            ],
            kind: SettingKind::Bool {
                default: ui_default.compact_mode,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "screen_mode",
            category: SettingCategory::Appearance,
            owner: SettingOwner::Shell,
            label: "Default screen mode",
            description: "How Open Grok opens next time: Fullscreen (default when unset) or \
                          Minimal. Writes [ui] screen_mode in config.toml. Restart required. \
                          Switch this session only with /minimal or /fullscreen.",
            keywords: &[
                "screen",
                "mode",
                "minimal",
                "fullscreen",
                "full",
                "scrollback",
                "native",
                "alt-screen",
                "render",
                "default",
            ],
            kind: SettingKind::Enum {
                default: "fullscreen",
                choices: SCREEN_MODE_CHOICES,
                supports_preview: false,
            },
            restart_required: true,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "show_timestamps",
            category: SettingCategory::Appearance,
            owner: SettingOwner::Shared,
            label: "Show timestamps",
            description: "Show clock time next to user messages and agent responses.",
            keywords: &["timestamps", "time", "clock", "date"],
            kind: SettingKind::Bool {
                // `Option<bool>` — `None` treated as `true`.
                default: ui_default.show_timestamps.unwrap_or(true),
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "show_timeline",
            category: SettingCategory::Appearance,
            owner: SettingOwner::Shared,
            label: "Timeline sidebar",
            description: "Per-turn tick rail in place of the scrollbar: hover previews a turn, click jumps to it.",
            keywords: &["timeline", "sidebar", "ticks", "turns", "navigator", "rail"],
            kind: SettingKind::Bool {
                // Single source: UiConfig::SHOW_TIMELINE_DEFAULT (opt-in).
                default: ui_default.show_timeline_enabled(),
            },
            restart_required: false,
            // Minimal mode has no interactive scrollback pane for the rail.
            hidden_in_minimal: true,
        },
        SettingMeta {
            key: "dashboard_preview",
            category: SettingCategory::Appearance,
            owner: SettingOwner::Shared,
            label: "Dashboard preview",
            description: "Show the selected session's preview and reply panel in the dashboard. \
                          Turn off to give the session list more space. Open a session to reply \
                          or answer permissions when the preview is off.",
            keywords: &["dashboard", "peek", "preview", "prompt", "reply", "panel"],
            kind: SettingKind::Bool {
                default: ui_default.dashboard_preview_enabled(),
            },
            restart_required: false,
            hidden_in_minimal: true,
        },
        SettingMeta {
            key: "page_flip_on_send",
            category: SettingCategory::Appearance,
            owner: SettingOwner::Shared,
            label: "Snap prompt to top on send",
            description: "When you send a prompt, scroll it to the top of the screen so the \
                          response starts on a fresh page (default). Turn off to leave the scroll \
                          position unchanged when you send.",
            keywords: &[
                "page", "flip", "send", "prompt", "scroll", "top", "jump", "auto", "snap",
            ],
            kind: SettingKind::Bool {
                default: ui_default.page_flip_on_send_enabled(),
            },
            restart_required: false,
            hidden_in_minimal: true,
        },
        SettingMeta {
            key: "combine_queued_prompts",
            category: SettingCategory::Editor,
            owner: SettingOwner::Shared,
            label: "Combine queued prompts",
            description: "Merge consecutive plain follow-ups into one model turn \
                          (TUI shows one bubble each). Stops at bash, slash commands, \
                          cron, expanded skills, image follow-ups, or a row under edit. \
                          Default off; applies on local drain and shell promote.",
            keywords: &["queue", "combine", "batch", "follow-up", "merge", "pending"],
            kind: SettingKind::Bool {
                default: ui_default.combine_queued_prompts.unwrap_or(false),
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "follow_up_behavior",
            category: SettingCategory::Editor,
            owner: SettingOwner::Shared,
            label: "Follow-up behavior",
            description: "What to do with messages you send while a turn is \
                          running. Queue waits for the turn to finish; Steer \
                          injects them mid-turn at the next tool batch or \
                          model step. Default: Queue.",
            keywords: &[
                "queue",
                "steer",
                "interject",
                "follow-up",
                "followup",
                "send",
                "immediate",
            ],
            kind: SettingKind::Enum {
                default: ui_default.follow_up_behavior(),
                choices: FOLLOW_UP_BEHAVIOR_CHOICES,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "confirm_before_rewind",
            category: SettingCategory::Editor,
            owner: SettingOwner::Shared,
            label: "Confirm before rewind",
            description: "Ask before rewinding conversation history. Turn off to rewind \
                          immediately when you pick a turn.",
            keywords: &["rewind", "confirm", "undo", "history", "ask", "prompt"],
            kind: SettingKind::Bool {
                default: ui_default.confirm_before_rewind_enabled(),
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "enter_steers",
            category: SettingCategory::Editor,
            owner: SettingOwner::Shared,
            label: "Enter steers mid-turn",
            description: "When a turn is running, swap Enter and the send-now chord \
                          (Ctrl+Enter, or Ctrl+O / Ctrl+L on some terminals). Off \
                          (default): Enter queues a follow-up; the chord sends now \
                          (cancels the turn). On: Enter sends now; the chord queues. \
                          Matches Codex's historical steer toggle, adapted to Open \
                          Grok's Enter ↔ Ctrl+Enter pair (Codex used Enter ↔ Tab).",
            keywords: &[
                "steer",
                "enter",
                "queue",
                "send now",
                "interject",
                "ctrl+enter",
                "follow-up",
                "mid-turn",
            ],
            kind: SettingKind::Bool {
                default: ui_default.enter_steers_enabled(),
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            // Persisted key stays `simple_mode`; the user-facing label
            // distinguishes the PROMPT vim-mode (this setting) from the
            // scrollback `vim_mode` keybindings below.
            key: "simple_mode",
            category: SettingCategory::Appearance,
            owner: SettingOwner::Shared,
            label: "Disable vim input mode",
            description: "Use plain readline-style input instead of vim keys in the prompt. Experimental.",
            keywords: &[
                "simple",
                "ascii",
                "minimal",
                "plain",
                "vim",
                "readline",
                "experimental",
                "editor",
                "input",
                "prompt",
            ],
            kind: SettingKind::Bool {
                // `Option<bool>` — `None` treated as `true`.
                default: ui_default.simple_mode.unwrap_or(true),
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "swarm_mode",
            category: SettingCategory::Agent,
            owner: SettingOwner::Shared,
            label: "Swarm mode",
            description: "Enable coordinated subagent swarms by default. Active sessions update immediately; manual approvals can slow a swarm.",
            keywords: &["swarm", "subagent", "parallel", "agents", "orchestration"],
            kind: SettingKind::Bool {
                default: ui_default.swarm_mode.unwrap_or(false),
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // SHELL-owned, persisted to `[ui].vim_mode` in config.toml.
        // Defaults to the same value main's `appearance::persist::VIM_MODE_DEFAULT`
        // shipped with. Bundled next to `simple_mode` because they pair up:
        // simple_mode controls the input editor's vim behaviour,
        // vim_mode controls the scrollback's vim behaviour.
        SettingMeta {
            key: "vim_mode",
            category: SettingCategory::Appearance,
            owner: SettingOwner::Shell,
            label: "Vim scrollback navigation",
            description: "Enable vim keys (h/j/k/l, gg/G, /) for navigating the scrollback. Does not affect the input prompt.",
            keywords: &[
                "vim",
                "scrollback",
                "navigation",
                "hjkl",
                "keys",
                "keybindings",
                "scroll",
            ],
            kind: SettingKind::Bool {
                default: ui_default.vim_mode.unwrap_or(false),
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // --- theme + auto themes ---------------------------------------------
        SettingMeta {
            key: "theme",
            category: SettingCategory::Appearance,
            owner: SettingOwner::Shared,
            label: "Theme",
            description: "Color theme for the pager UI.",
            keywords: &[
                "theme",
                "color",
                "colour",
                "palette",
                "appearance",
                "dark",
                "light",
            ],
            kind: SettingKind::Enum {
                // `Option<String>` — `None` resolved to "groknight".
                default: "groknight",
                choices: THEME_CHOICES,
                supports_preview: true,
            },
            restart_required: false,
            hidden_in_minimal: true,
        },
        SettingMeta {
            key: "auto_dark_theme",
            category: SettingCategory::Appearance,
            owner: SettingOwner::Shared,
            label: "Auto dark theme",
            description: "Theme to use when the system is in dark mode (only with theme=auto).",
            keywords: &["auto", "dark", "theme", "system", "appearance", "night"],
            kind: SettingKind::Enum {
                // `Option<String>` — `None` falls back to "groknight".
                default: "groknight",
                choices: CONCRETE_THEME_CHOICES,
                supports_preview: true,
            },
            restart_required: false,
            hidden_in_minimal: true,
        },
        SettingMeta {
            key: "auto_light_theme",
            category: SettingCategory::Appearance,
            owner: SettingOwner::Shared,
            label: "Auto light theme",
            description: "Theme to use when the system is in light mode (only with theme=auto).",
            keywords: &["auto", "light", "theme", "system", "appearance", "day"],
            kind: SettingKind::Enum {
                // `Option<String>` — `None` falls back to "grokday".
                default: "grokday",
                choices: CONCRETE_THEME_CHOICES,
                supports_preview: true,
            },
            restart_required: false,
            hidden_in_minimal: true,
        },
        // SHELL-owned: persisted to `[ui].render_mermaid`, with a pager-side
        // process-wide cache mirror (like `vim_mode`). Default pinned to "auto"
        // by `defaults_match_ui_config_default`.
        SettingMeta {
            key: "render_mermaid",
            category: SettingCategory::Appearance,
            owner: SettingOwner::Shell,
            label: "Render Mermaid diagrams",
            description: "How ```mermaid code blocks are shown: auto/on add a clickable row to \
                          open the rendered diagram; off shows the raw source.",
            keywords: &[
                "mermaid",
                "diagram",
                "diagrams",
                "render",
                "flowchart",
                "graph",
                "chart",
            ],
            kind: SettingKind::Enum {
                default: "auto",
                choices: RENDER_MERMAID_CHOICES,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // Security-relevant: "always-approve" bypasses all permission prompts.
        // Modal reads live state from `PagerLocalSnapshot.yolo_mode`
        // (not `ui.permission_mode`) to reflect Ctrl+O toggles immediately.
        SettingMeta {
            key: "permission_mode",
            category: SettingCategory::Agent,
            owner: SettingOwner::Shell,
            label: "Permission mode",
            description: "Default uses the agent's built-in behavior; \
                          Ask prompts for each tool action; \
                          Auto uses an LLM classifier for risky tools; \
                          Always approve grants all permissions automatically.",
            keywords: &[
                "permission",
                "approve",
                "yolo",
                "agent",
                "always",
                "ask",
                "auto",
                "classifier",
                "tool",
                "danger",
            ],
            kind: SettingKind::Enum {
                default: "ask",
                choices: PERMISSION_MODE_CHOICES,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // SHELL-owned `[ui].remember_tool_approvals`. Gates the per-tool
        // "Always allow …" prompt options. `restart_required` — resolved at
        // permission-manager spawn (also fed by env/requirements/managed/remote settings).
        SettingMeta {
            key: "remember_tool_approvals",
            category: SettingCategory::Agent,
            owner: SettingOwner::Shell,
            label: "Remember tool approvals",
            description: "Show \"Always allow\" options in permission prompts so you can stop \
                          being re-asked about a specific command or tool. Applies in ask and \
                          auto; Always-approve still skips all prompts. Restart required.",
            keywords: &[
                "permission",
                "approve",
                "approval",
                "always",
                "allow",
                "remember",
                "tool",
                "command",
                "kubectl",
                "ask",
                "again",
                "whitelist",
            ],
            kind: SettingKind::Bool {
                default: ui_default.remember_tool_approvals.unwrap_or(false),
            },
            restart_required: true,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "codex_persistent_mode",
            category: SettingCategory::Agent,
            owner: SettingOwner::Shell,
            label: "Codex persistent work",
            description: "Continue relevant follow-ups and monitoring while sending progress messages. Uses Codex persistent mode (reasoning disabled); Escape still cancels. Requires async user messaging. Restart to apply.",
            keywords: &["codex", "persistent", "follow", "monitor", "astra"],
            kind: SettingKind::Bool { default: false },
            restart_required: true,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "codex_guardian_review",
            category: SettingCategory::Agent,
            owner: SettingOwner::Shell,
            label: "Codex browser action review",
            description: "Use the model's Guardian guidance to review browser and computer MCP actions before execution. Existing permission rules still apply. Restart to apply.",
            keywords: &["codex", "guardian", "browser", "computer", "review"],
            kind: SettingKind::Bool { default: false },
            restart_required: true,
            hidden_in_minimal: false,
        },
        // SHELL-owned `[ui].code_mode`. The running session keeps its mode;
        // this user preference is resolved only when a new session starts.
        SettingMeta {
            key: "code_mode",
            category: SettingCategory::Agent,
            owner: SettingOwner::Shell,
            label: "Code mode",
            description: "Choose direct tools, mixed Code Mode, or Code Mode Only for Responses-backed sessions. OpenAI Codex models may require Code Mode Only. Restart Open Grok to apply.",
            keywords: &[
                "code", "mode", "codex", "coding", "agent", "session", "fallback", "mixed",
                "model", "metadata", "default", "direct", "only",
            ],
            kind: SettingKind::Enum {
                default: ui_default.code_mode.unwrap_or_default().as_canonical(),
                choices: CODE_MODE_CHOICES,
                supports_preview: false,
            },
            restart_required: true,
            hidden_in_minimal: false,
        },
        // SHELL-owned `[ui].image_generation_provider`. Tool clients and auth
        // routes are fixed when the process builds its session harnesses.
        SettingMeta {
            key: "image_generation_provider",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Image generation",
            description: "Choose Grok Imagine or OpenAI Images for image generation and editing. OpenAI Images requires `open-grok login --codex` and a supported paid ChatGPT plan. Restart Open Grok to apply.",
            keywords: &[
                "image",
                "generation",
                "edit",
                "imagine",
                "grok",
                "xai",
                "openai",
                "codex",
                "gpt-image-2",
            ],
            kind: SettingKind::Enum {
                default: ui_default
                    .image_generation_provider
                    .unwrap_or_default()
                    .as_canonical(),
                choices: IMAGE_GENERATION_PROVIDER_CHOICES,
                supports_preview: false,
            },
            restart_required: true,
            hidden_in_minimal: false,
        },
        // PAGER-owned; default pinned by `defaults_match_pager_state`.
        SettingMeta {
            key: "multiline_mode",
            category: SettingCategory::Editor,
            owner: SettingOwner::Pager,
            label: "Multiline",
            description: "When on, Enter inserts a newline and Shift+Enter sends. Resets each session.",
            keywords: &["multiline", "newline", "input", "editor", "enter"],
            kind: SettingKind::Bool { default: false },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // SHELL-owned. Reads from `pager.current_model_name` (not
        // `cfg.models.default`) so the modal reflects `/model` switches.
        // Empty-string default = "no opinion" / use shell's resolution.
        SettingMeta {
            key: "default_model",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Default model",
            description: "Model used for new sessions. Changing this also switches the active session. Pick `(no override)` to clear.",
            keywords: &["model", "default", "agent", "llm", "grok", "switch"],
            kind: SettingKind::DynamicEnum {
                default: "",
                source: DynamicEnumSource::ActiveModelCatalog,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // SHELL-owned `[features].subagent_model_inheritance`, a registry feature row rather than a `[ui]` key
        // `restart_required` because each agent latches the mode when it is built; the row's value is the next-start resolution
        // Each `\n` starts a new line in the expanded detail (a Bool row never reaches the single-line sub-pane header)
        SettingMeta {
            key: "subagent_model_inheritance",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Subagent model inheritance",
            description: "On: Open Grok cannot set models for subagents\n\
                          Off: Open Grok may choose a different model for a subagent. Takes effect \
                          after restart.\n\
                          NOTE: This setting only applies when all models are xAI \
                          \"model_family\". You likely don't need to configure this setting.",
            keywords: &[
                "subagent",
                "subagents",
                "subagent model",
                "same model",
                "model",
                "parent",
                "inherit",
                "inheritance",
                "picker",
                "argument",
                "task",
                "spawn",
                "xai",
                "features",
            ],
            kind: SettingKind::Bool {
                default: Feature::SubagentModelInheritance.default_enabled(),
            },
            restart_required: true,
            hidden_in_minimal: false,
        },
        // Kimi Platform and Kimi Code are separate services with distinct,
        // non-interchangeable credentials. The active profile lives under
        // `[models].kimi_endpoint`; key material remains in owner-only
        // `auth.json` and never enters UiConfig or SettingValue.
        SettingMeta {
            key: "kimi_api_endpoint",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Kimi service",
            description: "Choose Kimi Platform (pay-as-you-go) or Kimi Code (membership). Each service keeps its own API key and model catalog.",
            keywords: &[
                "kimi", "moonshot", "platform", "code", "endpoint", "service", "api",
            ],
            kind: SettingKind::Enum {
                default: "platform",
                choices: KIMI_API_ENDPOINT_CHOICES,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "kimi_api_key",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Kimi Platform API key",
            description: "Pay-as-you-go key for Kimi Platform. Saving queries the Platform model catalog; resetting leaves the Kimi Code key untouched.",
            keywords: &[
                "kimi",
                "moonshot",
                "platform",
                "api",
                "key",
                "credential",
                "coding",
                "models",
            ],
            kind: SettingKind::Secret,
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "kimi_code_api_key",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Kimi Code API key",
            description: "Membership key from the Kimi Code console. Resetting leaves the Kimi Platform key untouched.",
            keywords: &[
                "kimi",
                "code",
                "membership",
                "api",
                "key",
                "credential",
                "coding",
                "models",
            ],
            kind: SettingKind::Secret,
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "fireworks_api_key",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Fireworks AI API key",
            description: "API key from the Fireworks AI console. Saving refreshes the curated Fireworks model catalog.",
            keywords: &[
                "fireworks",
                "api",
                "key",
                "credential",
                "glm",
                "deepseek",
                "kimi",
                "models",
            ],
            kind: SettingKind::Secret,
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "deepseek_api_key",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "DeepSeek API key",
            description: "API key from the DeepSeek platform. Saving refreshes the curated direct DeepSeek model catalog.",
            keywords: &["deepseek", "api", "key", "credential", "direct", "models"],
            kind: SettingKind::Secret,
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "meta_api_key",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Meta API key",
            description: "API key for Meta's Model API. Saving refreshes the curated Muse Spark model catalog.",
            keywords: &[
                "meta",
                "muse",
                "spark",
                "api",
                "key",
                "credential",
                "models",
            ],
            kind: SettingKind::Secret,
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "opencode_go_api_key",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "OpenCode Go API key",
            description: "API key for OpenCode Go. Saving queries its live model catalog; no models are enabled automatically.",
            keywords: &["opencode", "go", "api", "key", "credential", "models"],
            kind: SettingKind::Secret,
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "wafer_api_key",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Wafer AI API key",
            description: "API key for Wafer AI. Saving refreshes its dynamic model catalog from pass.wafer.ai.",
            keywords: &["wafer", "ai", "api", "key", "credential", "models", "chat"],
            kind: SettingKind::Secret,
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "zai_api_key",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Z AI API key",
            description: "API key for Z AI (GLM Coding Plan). Saving refreshes its dynamic model catalog from api.z.ai.",
            keywords: &[
                "z",
                "ai",
                "zai",
                "glm",
                "api",
                "key",
                "credential",
                "models",
                "chat",
                "coding",
            ],
            kind: SettingKind::Secret,
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "runinfra_api_key",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "RunInfra API key",
            description: "API key for RunInfra. Saving refreshes its dynamic model catalog from api.runinfra.ai.",
            keywords: &[
                "runinfra",
                "run",
                "infra",
                "api",
                "key",
                "credential",
                "models",
                "chat",
                "deepseek",
                "qwen",
            ],
            kind: SettingKind::Secret,
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "gemini_api_key",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Google Gemini API key",
            description: "API key for Google Gemini (AI Studio). Saving refreshes its model catalog from generativelanguage.googleapis.com.",
            keywords: &[
                "gemini",
                "google",
                "ai",
                "studio",
                "aistudio",
                "api",
                "key",
                "credential",
                "models",
                "chat",
            ],
            kind: SettingKind::Secret,
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "openrouter_api_key",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "OpenRouter API key",
            description: "API key for OpenRouter. Saving queries its live model catalog; no models are enabled automatically.",
            keywords: &[
                "openrouter",
                "open",
                "router",
                "api",
                "key",
                "credential",
                "models",
            ],
            kind: SettingKind::Secret,
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "opencode_go_models",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "OpenCode Go models",
            description: "Choose which discovered OpenCode Go models appear in model settings and are available to subagents.",
            keywords: &["opencode", "go", "models", "enable", "disable", "subagents"],
            kind: SettingKind::DynamicMultiSelect {
                source: crate::settings::DynamicMultiSelectSource::OpenCodeGoModels,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "openrouter_models",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "OpenRouter models",
            description: "Choose which discovered OpenRouter text models appear in model settings and are available to subagents. Only selected models are enabled.",
            keywords: &[
                "openrouter",
                "open",
                "router",
                "models",
                "enable",
                "disable",
                "subagents",
            ],
            kind: SettingKind::DynamicMultiSelect {
                source: crate::settings::DynamicMultiSelectSource::OpenRouterModels,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "custom_models",
            category: SettingCategory::Models,
            owner: SettingOwner::Pager,
            label: "Custom models",
            description: "Add or remove user [model.*] catalog entries without editing config.toml. Saving writes the same tables Settings already documents.",
            keywords: &[
                "custom",
                "model",
                "byok",
                "endpoint",
                "ollama",
                "zai",
                "runinfra",
                "gemini",
                "wafer",
                "openrouter",
                "catalog",
                "override",
            ],
            kind: SettingKind::Group {
                children: CUSTOM_MODELS_CHILDREN,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "custom_models.list",
            category: SettingCategory::Models,
            owner: SettingOwner::Pager,
            label: "Saved custom models",
            description: "User [model.*] entries. Deselect a row to delete that table from config.toml.",
            keywords: &["custom", "models", "saved", "delete", "remove"],
            kind: SettingKind::DynamicMultiSelect {
                source: crate::settings::DynamicMultiSelectSource::CustomModels,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "custom_model_id",
            category: SettingCategory::Models,
            owner: SettingOwner::Pager,
            label: "Catalog key",
            description: "Table name written as [model.<key>] (letters, digits, :, ., -, _). Example: zai:glm-special.",
            keywords: &["custom", "model", "key", "id", "catalog"],
            kind: SettingKind::String {
                default: "",
                validator: crate::settings::StringValidator::Any,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "custom_model_slug",
            category: SettingCategory::Models,
            owner: SettingOwner::Pager,
            label: "Model id",
            description: "Wire model id sent to the provider (the [model.<key>].model field).",
            keywords: &["custom", "model", "slug", "id", "wire"],
            kind: SettingKind::String {
                default: "",
                validator: crate::settings::StringValidator::Any,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "custom_model_name",
            category: SettingCategory::Models,
            owner: SettingOwner::Pager,
            label: "Display name",
            description: "Optional friendly name shown in the model picker.",
            keywords: &["custom", "model", "name", "label"],
            kind: SettingKind::String {
                default: "",
                validator: crate::settings::StringValidator::Any,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "custom_model_provider",
            category: SettingCategory::Models,
            owner: SettingOwner::Pager,
            label: "Provider",
            description: "Optional ModelProvider. Inherit leaves provider unset so the catalog key decides.",
            keywords: &[
                "custom", "model", "provider", "zai", "runinfra", "gemini", "wafer", "kimi", "xai",
            ],
            kind: SettingKind::Enum {
                default: "",
                choices: CUSTOM_MODEL_PROVIDER_CHOICES,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "custom_model_base_url",
            category: SettingCategory::Models,
            owner: SettingOwner::Pager,
            label: "Base URL",
            description: "Optional API base URL. Z AI / Wafer fill their default when this is left empty.",
            keywords: &["custom", "model", "base", "url", "endpoint"],
            kind: SettingKind::String {
                default: "",
                validator: crate::settings::StringValidator::Any,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "custom_model_context_window",
            category: SettingCategory::Models,
            owner: SettingOwner::Pager,
            label: "Usable context window",
            description: "Usable token budget. For Codex, this already includes context headroom. A nonzero raw context override below takes precedence when saving.",
            keywords: &["custom", "model", "context", "window", "tokens"],
            kind: SettingKind::Int {
                default: CUSTOM_MODEL_CONTEXT_WINDOW_DEFAULT,
                min: CUSTOM_MODEL_CONTEXT_WINDOW_MIN,
                max: CUSTOM_MODEL_CONTEXT_WINDOW_MAX,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "custom_model_max_context_window",
            category: SettingCategory::Models,
            owner: SettingOwner::Pager,
            label: "Codex raw context override",
            description: "Raw Codex context budget, including headroom. May exceed the catalog maximum. 1,000,000 gives 950,000 usable tokens at 95% and compacts at 900,000. Zero uses the usable context field.",
            keywords: &["codex", "context", "maximum", "override", "tokens"],
            kind: SettingKind::Int {
                default: 0,
                min: 0,
                max: 100_000_000,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "custom_model_backend",
            category: SettingCategory::Models,
            owner: SettingOwner::Pager,
            label: "API backend",
            description: "Wire protocol: chat_completions, responses, messages, google_ai_studio, or gemini_interactions.",
            keywords: &[
                "custom",
                "model",
                "backend",
                "api",
                "chat",
                "responses",
                "gemini",
            ],
            kind: SettingKind::Enum {
                default: "chat_completions",
                choices: CUSTOM_MODEL_BACKEND_CHOICES,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "custom_model_env_key",
            category: SettingCategory::Models,
            owner: SettingOwner::Pager,
            label: "Env key name",
            description: "Optional environment variable that holds the API key. Prefer this over storing a key in config.toml.",
            keywords: &["custom", "model", "env", "key", "credential"],
            kind: SettingKind::String {
                default: "",
                validator: crate::settings::StringValidator::Any,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "custom_model_save",
            category: SettingCategory::Models,
            owner: SettingOwner::Pager,
            label: "Save custom model",
            description: "Write the draft as [model.<key>] and refresh the catalog. Requires a catalog key and model id.",
            keywords: &["custom", "model", "save", "add", "upsert"],
            kind: SettingKind::Bool { default: false },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "custom_provider_wizard",
            category: SettingCategory::Models,
            owner: SettingOwner::Pager,
            label: "Add a custom provider...",
            description: "Point Open Grok at any OpenAI- or Anthropic-compatible server: enter the address, optionally a key, pick the wire format, and choose which models to keep.",
            keywords: &[
                "custom", "provider", "endpoint", "wizard", "base", "url", "add",
            ],
            kind: SettingKind::Bool { default: false },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "toolset.perplexity_web_search.enabled",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Perplexity web search",
            description: "Add the local web_search fallback to authenticated Kimi sessions. Grok and Codex keep their native search declarations.",
            keywords: &["perplexity", "web", "search", "kimi", "fallback", "tool"],
            kind: SettingKind::Bool { default: false },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "perplexity_api_key",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Perplexity API key",
            description: "API key for the Perplexity Search API. Stored only in owner-protected auth.json and applied live to Kimi sessions.",
            keywords: &["perplexity", "api", "key", "credential", "search", "kimi"],
            kind: SettingKind::Secret,
            restart_required: false,
            hidden_in_minimal: false,
        },
        // Per-provider web search source. The xAI web/X search tools are
        // client-executed (not provider server tools), so they can be handed
        // to any model. Selections are read at session spawn — they apply to
        // new sessions without a restart.
        SettingMeta {
            key: "toolset.web_search_source.xai",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Web search — xAI models",
            description: "Search backend for xAI (Grok) sessions. Applies to new sessions.",
            keywords: &["web", "search", "source", "xai", "grok", "perplexity"],
            kind: SettingKind::Enum {
                default: "xai",
                choices: WEB_SEARCH_SOURCE_XAI_DEFAULT_CHOICES,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "toolset.web_search_source.codex",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Web search — Codex models",
            description: "Search backend for OpenAI Codex sessions. Non-native choices replace the native declaration when their credentials resolve. Applies to new sessions.",
            keywords: &[
                "web",
                "search",
                "source",
                "codex",
                "openai",
                "native",
                "xai",
                "perplexity",
            ],
            kind: SettingKind::Enum {
                default: "native",
                choices: WEB_SEARCH_SOURCE_CODEX_CHOICES,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "toolset.web_search_source.kimi_platform",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Web search — Kimi Platform",
            description: "Search backend for Kimi Platform sessions. Falls back to none when neither xAI nor Perplexity is signed in. Applies to new sessions.",
            keywords: &[
                "web",
                "search",
                "source",
                "kimi",
                "platform",
                "xai",
                "perplexity",
            ],
            kind: SettingKind::Enum {
                default: "xai",
                choices: WEB_SEARCH_SOURCE_XAI_DEFAULT_CHOICES,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "toolset.web_search_source.kimi_code",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Web search — Kimi Code",
            description: "Search backend for Kimi Code sessions. Falls back to none when neither xAI nor Perplexity is signed in. Applies to new sessions.",
            keywords: &[
                "web",
                "search",
                "source",
                "kimi",
                "code",
                "xai",
                "perplexity",
            ],
            kind: SettingKind::Enum {
                default: "xai",
                choices: WEB_SEARCH_SOURCE_XAI_DEFAULT_CHOICES,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "toolset.web_search_source.fireworks",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Web search — Fireworks AI",
            description: "Search backend for Fireworks AI sessions. Falls back to none when neither xAI nor Perplexity is signed in. Applies to new sessions.",
            keywords: &["web", "search", "source", "fireworks", "xai", "perplexity"],
            kind: SettingKind::Enum {
                default: "xai",
                choices: WEB_SEARCH_SOURCE_XAI_DEFAULT_CHOICES,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "toolset.web_search_source.deepseek",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Web search — DeepSeek",
            description: "Search backend for direct DeepSeek sessions. Falls back to none when neither xAI nor Perplexity is signed in. Applies to new sessions.",
            keywords: &["web", "search", "source", "deepseek", "xai", "perplexity"],
            kind: SettingKind::Enum {
                default: "xai",
                choices: WEB_SEARCH_SOURCE_XAI_DEFAULT_CHOICES,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "toolset.web_search_source.opencode_go",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Web search — OpenCode Go",
            description: "Search backend for OpenCode Go sessions. Falls back to none when neither xAI nor Perplexity is signed in. Applies to new sessions.",
            keywords: &[
                "web",
                "search",
                "source",
                "opencode",
                "go",
                "xai",
                "perplexity",
            ],
            kind: SettingKind::Enum {
                default: "xai",
                choices: WEB_SEARCH_SOURCE_XAI_DEFAULT_CHOICES,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "toolset.web_search_source.openrouter",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Web search — OpenRouter",
            description: "Search backend for OpenRouter sessions. Falls back to none when neither xAI nor Perplexity is signed in. Applies to new sessions.",
            keywords: &[
                "web",
                "search",
                "source",
                "openrouter",
                "open",
                "router",
                "xai",
                "perplexity",
            ],
            kind: SettingKind::Enum {
                default: "xai",
                choices: WEB_SEARCH_SOURCE_XAI_DEFAULT_CHOICES,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "toolset.x_search.enabled",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "X search",
            description: "Give every model the client x_search tool for posts on X, backed by the xAI API. Only registered when xAI is signed in; xAI sessions keep their native declaration. Applies to new sessions.",
            keywords: &["x", "twitter", "search", "xai", "tool"],
            kind: SettingKind::Bool { default: true },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // SHELL-owned auxiliary model pins. Empty-string default maps to
        // provider-aware Automatic; explicit IDs may intentionally select a
        // model from another authenticated provider.
        SettingMeta {
            key: "recap_model",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Recap model",
            description: "Model used for conversation recaps. Automatic chooses an economical model for the active provider.",
            keywords: &["recap", "summary", "model", "automatic", "openai", "grok"],
            kind: SettingKind::DynamicEnum {
                default: "",
                source: DynamicEnumSource::AuxiliaryModelCatalog,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "memory_model",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Memory model",
            description: "Model used for memory generation and consolidation. Automatic chooses an economical model for the active provider.",
            keywords: &[
                "memory",
                "dream",
                "flush",
                "model",
                "automatic",
                "openai",
                "grok",
            ],
            kind: SettingKind::DynamicEnum {
                default: "",
                source: DynamicEnumSource::AuxiliaryModelCatalog,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // SHARED. `u16` in UiConfig, widened to `i64` for registry.
        // Width changes apply on the next render frame.
        SettingMeta {
            key: MAX_THOUGHTS_WIDTH_KEY,
            category: SettingCategory::Appearance,
            owner: SettingOwner::Shared,
            label: "Max thoughts width",
            description: "Column width budget for the agent's thoughts panel (40-500, default 120).",
            keywords: &[
                "thoughts",
                "width",
                "max",
                "thinking",
                "panel",
                "reasoning",
                "columns",
            ],
            kind: SettingKind::Int {
                default: ui_default.max_thoughts_width as i64,
                min: MAX_THOUGHTS_WIDTH_MIN,
                max: MAX_THOUGHTS_WIDTH_MAX,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // SHELL-owned: `[ui].show_thinking_blocks` + process-wide cache. Default ON.
        SettingMeta {
            key: "show_thinking_blocks",
            category: SettingCategory::Appearance,
            owner: SettingOwner::Shell,
            label: "Show thinking blocks",
            description: "Show agent thinking/reasoning blocks in the scrollback while streaming.",
            keywords: &[
                "thinking",
                "reasoning",
                "thoughts",
                "blocks",
                "show",
                "hide",
            ],
            kind: SettingKind::Bool {
                default: ui_default.show_thinking_blocks.unwrap_or(true),
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // SHELL-owned: `[ui].prompt_suggestions` + process-wide cache. Default ON.
        // The `GROK_PROMPT_SUGGESTIONS` env var overrides at runtime.
        SettingMeta {
            key: "prompt_suggestions",
            category: SettingCategory::Editor,
            owner: SettingOwner::Shell,
            label: "Prompt suggestions",
            description: "After each turn, predict your likely next prompt and show it as \
                          ghost text in the input (Tab to accept). Uses a small model call \
                          per turn.",
            keywords: &[
                "prompt",
                "suggestion",
                "suggestions",
                "autocomplete",
                "ghost",
                "tab",
                "predict",
                "next",
            ],
            kind: SettingKind::Bool {
                default: ui_default.prompt_suggestions.unwrap_or(true),
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // PAGER-owned, persisted to `[scrollback.scroll].respect_manual_folds`
        // in pager.toml (NOT config.toml). Live value is the appearance
        // config (`AppView::set_appearance` fans changes out to every agent);
        // the flag is read at use time, so no restart.
        SettingMeta {
            key: "respect_manual_folds",
            category: SettingCategory::Appearance,
            owner: SettingOwner::Pager,
            label: "Respect manual folds",
            description: "Keep manually folded blocks as-is while streaming and stop \
                          auto-scroll when expanding a block. Experimental.",
            keywords: &[
                "fold", "pin", "collapse", "expand", "thinking", "follow", "scroll",
            ],
            kind: SettingKind::Bool {
                default: crate::appearance::ScrollConfig::default().respect_manual_folds,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // SHELL-owned: `[ui].group_tool_verbs` + process-wide cache. Default ON.
        SettingMeta {
            key: "group_tool_verbs",
            category: SettingCategory::Appearance,
            owner: SettingOwner::Shell,
            label: "Group tool calls",
            description: "Fold consecutive read/search/list tool calls and subagent rows into \
                          one summary row; finished thoughts fold into the group too.",
            keywords: &[
                "group", "tool", "verbs", "fold", "collapse", "read", "search", "summary",
                "thinking", "subagent",
            ],
            kind: SettingKind::Bool {
                default: ui_default.group_tool_verbs.unwrap_or(true),
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // SHELL-owned: `[ui].collapsed_edit_blocks` + process-wide cache.
        // Default OFF (rollout flag; remote settings / managed config can enable).
        SettingMeta {
            key: "collapsed_edit_blocks",
            category: SettingCategory::Appearance,
            owner: SettingOwner::Shell,
            label: "Collapsed edit blocks",
            description: "Show edits as one-line +N/-M diffstat summaries and merge \
                          back-to-back edits to the same file into one block; expand a \
                          row to see the diffs.",
            keywords: &[
                "edit",
                "edits",
                "diff",
                "diffstat",
                "collapse",
                "collapsed",
                "summary",
                "expand",
                "one-line",
                "merge",
                "coalesce",
            ],
            kind: SettingKind::Bool {
                default: ui_default.collapsed_edit_blocks.unwrap_or(false),
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // SHELL-owned: `[ui.display_refresh].auto_cadence_enabled`. Restart-
        // required (cadence pinned at startup); hidden in minimal.
        SettingMeta {
            key: "display_refresh_auto_cadence",
            category: SettingCategory::Appearance,
            owner: SettingOwner::Shell,
            label: "Match display refresh rate",
            description: "On high-refresh displays, the TUI will stream/scroll faster \
                          to match the display. Off keeps the classic ~60 Hz cadence. \
                          Restart required.",
            keywords: &[
                "display", "refresh", "rate", "hz", "cadence", "fps", "smooth", "scroll", "stream",
                "high", "120", "144",
            ],
            kind: SettingKind::Bool {
                default: ui_default
                    .display_refresh
                    .auto_cadence_enabled
                    .unwrap_or(false),
            },
            restart_required: true,
            hidden_in_minimal: true,
        },
        // SHELL-owned, persisted to `[ui].scroll_speed` in config.toml.
        SettingMeta {
            key: "scroll_speed",
            category: SettingCategory::Mouse,
            owner: SettingOwner::Shell,
            label: "Scroll speed",
            description: "Mouse-wheel and trackpad scroll speed multiplier (1-100). Higher = faster.",
            keywords: &[
                "scroll", "speed", "mouse", "wheel", "trackpad", "fast", "slow",
            ],
            kind: SettingKind::Int {
                default: ui_default.scroll_speed.unwrap_or(50) as i64,
                min: 1,
                max: 100,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // SHELL-owned `auto` | `wheel` | `trackpad` on `[ui].scroll_mode`.
        SettingMeta {
            key: "scroll_mode",
            category: SettingCategory::Mouse,
            owner: SettingOwner::Shell,
            label: "Scroll input",
            description: "Force wheel or trackpad scroll behavior when auto-detection \
                          misreads your device.",
            keywords: &[
                "scroll", "mode", "wheel", "trackpad", "mouse", "detect", "force", "input",
            ],
            kind: SettingKind::Enum {
                default: ui_default
                    .scroll_mode
                    .as_deref()
                    .and_then(ScrollMode::from_canonical)
                    .unwrap_or_default()
                    .as_canonical(),
                choices: SCROLL_MODE_CHOICES,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // SHELL-owned, persisted to `[ui].scroll_lines`. One knob for BOTH
        // wheel and trackpad lines-per-tick; the registered default 3 matches
        // most terminal profiles, but until the user first commits a value
        // the per-terminal profile stays in charge (cache unset → no override).
        SettingMeta {
            key: "scroll_lines",
            category: SettingCategory::Mouse,
            owner: SettingOwner::Shell,
            label: "Scroll lines",
            description: "Lines per scroll tick for both wheel and trackpad (1-10). \
                          Until set, each terminal's own profile applies.",
            keywords: &[
                "scroll", "lines", "tick", "notch", "wheel", "trackpad", "mouse",
            ],
            kind: SettingKind::Int {
                default: ui_default.scroll_lines.map(i64::from).unwrap_or(3),
                min: 1,
                max: 10,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // SHELL-owned: `[ui].invert_scroll` + process-wide cache. Default OFF.
        SettingMeta {
            key: "invert_scroll",
            category: SettingCategory::Mouse,
            owner: SettingOwner::Shell,
            label: "Invert scroll",
            description: "Reverse vertical scroll direction (natural scrolling).",
            keywords: &[
                "invert",
                "scroll",
                "natural",
                "direction",
                "reverse",
                "mouse",
                "trackpad",
            ],
            kind: SettingKind::Bool {
                default: ui_default.invert_scroll.unwrap_or(false),
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // SHELL-owned `flash` | `hold` | `word_select` on `[ui].keep_text_selection`. Compile-time
        // default `flash`; the default can be set remotely via the `keep_text_selection_default`
        // soft-default (a staged rollout applied at startup, not in this static default).
        SettingMeta {
            key: "keep_text_selection",
            category: SettingCategory::Mouse,
            owner: SettingOwner::Shell,
            label: "Text selection",
            description: "How long in-app selection stays on screen and what double-click does (fold vs. select & copy a word). For your terminal or multiplexer's own selection, hold Shift while dragging (native copy).",
            keywords: &[
                "selection",
                "drag",
                "copy",
                "flash",
                "hold",
                "shift",
                "native",
                "mouse",
                "tmux",
                "double",
                "double-click",
                "word",
                "terminal",
            ],
            kind: SettingKind::Enum {
                default: TextSelection::Flash.as_canonical(),
                choices: TEXT_SELECTION_CHOICES,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // SHELL-owned. Persisted in auth metadata (not config.toml).
        // Reads from `PagerLocalSnapshot.coding_data_sharing_opt_out`.
        // Default "opt-out" matches `AuthEntry::coding_data_retention_opt_out = true`
        // (safer consumer default; server enrichment may still opt the user in).
        // ZDR / non-admin guards are enforced at dispatch time.
        // Do not put "telemetry" in keywords — that word is the config-file
        // analytics toggle (Monitoring / Configuration docs).
        SettingMeta {
            key: "coding_data_sharing",
            category: SettingCategory::Privacy,
            owner: SettingOwner::Shell,
            label: "Coding data, retention, and training",
            description: "Opt-in to provide SpaceXAI the ability to retain and train on \
                          coding data, e.g., prompts, traces, & metrics, for training and \
                          debugging purposes. We may still collect simple user metrics, \
                          e.g. how many times you use the product or a feature.",
            keywords: &[
                "privacy",
                "data",
                "sharing",
                "coding",
                "retention",
                "training",
                "opt-in",
                "opt-out",
            ],
            kind: SettingKind::Enum {
                default: "opt-out",
                choices: CODING_DATA_SHARING_CHOICES,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // SHELL-owned, persisted to `[ui].default_selected_permission` in
        // config.toml. Read by the pager via `appearance::permission_cursor`.
        // Canonical `always_allow_all_sessions` (the effective default) lands
        // the first prompt's cursor on the enable-always-approve row;
        // subsequent prompts stick to the last-used kind.
        SettingMeta {
            key: "default_selected_permission",
            category: SettingCategory::Agent,
            owner: SettingOwner::Shell,
            label: "Default selected permission",
            description: "Which row the cursor preselects on permission prompts.",
            keywords: &[
                "permission",
                "approval",
                "cursor",
                "preselect",
                "default",
                "sticky",
                "last",
                "used",
                "yes",
                "no",
                "reject",
                "allow",
            ],
            kind: SettingKind::Enum {
                default: DefaultSelectedPermission::AlwaysAllowAllSessions.as_canonical(),
                choices: DEFAULT_SELECTED_PERMISSION_CHOICES,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // SHELL-owned `[toolset.ask_user_question].timeout_enabled`. Surfaces
        // the user-config layer of the tiered timeout gate (requirements/env/
        // managed/remote settings feed the effective value at agent build); the
        // default is the resolver-shared const. `restart_required` — resolved
        // when an agent is built, like `remember_tool_approvals`.
        SettingMeta {
            key: "toolset.ask_user_question.timeout_enabled",
            category: SettingCategory::Agent,
            owner: SettingOwner::Shell,
            label: "Ask-Question timeout",
            description: "When on, the ask_user_question tool will time out after a set period \
                          of time instead of infinitely blocking.",
            keywords: &[
                "ask",
                "question",
                "questionnaire",
                "timeout",
                "ask_user_question",
                "block",
                "wait",
                "forever",
                "tool",
            ],
            kind: SettingKind::Bool {
                default: ask_user_question::DEFAULT_ASK_USER_QUESTION_TIMEOUT_ENABLED,
            },
            restart_required: true,
            hidden_in_minimal: false,
        },
        // PAGER-owned, ACP-mediated. Reads from
        // `PagerLocalSnapshot.plan_mode_active`. Default "off" matches
        // `AgentView::new`'s `plan_mode_active = false`.
        SettingMeta {
            key: "plan_mode",
            category: SettingCategory::Agent,
            owner: SettingOwner::Pager,
            label: "Plan mode",
            description: "When on, the agent summarises a plan before running tools or making edits.",
            keywords: &[
                "plan", "mode", "agent", "summary", "approval", "review", "session",
            ],
            kind: SettingKind::Enum {
                default: "off",
                choices: PLAN_MODE_CHOICES,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // SHELL-owned startup-time settings (restart_required: true).
        // The running pager doesn't re-read these mid-session.
        SettingMeta {
            key: "show_tips",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Show tips",
            description: "Show the tip-of-the-day banner on startup. Restart required.",
            keywords: &[
                "tips", "tip", "show", "banner", "welcome", "startup", "launch",
            ],
            kind: SettingKind::Bool { default: true },
            restart_required: true,
            hidden_in_minimal: false,
        },
        // Contextual hints: one Advanced row that opens a sub-sheet of per-tip
        // toggles. Applies live (restart_required: false); the group carries no
        // value and its children are hidden from the top-level list.
        SettingMeta {
            key: "contextual_hints",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Show contextual hints",
            description: "Show brief, in-context keyboard hints as you work; \
                          toggle each one individually.",
            keywords: &[
                "contextual",
                "hints",
                "tips",
                "undo",
                "plan",
                "nudge",
                "image",
                "clipboard",
                "ephemeral",
                "send",
                "interject",
                "queue",
                // Child-specific terms: the per-tip children are hidden from the
                // top-level list, so mirror their search words here to keep a
                // query like "ctrl+z" or "shift+tab" from dead-ending.
                "ctrl+z",
                "draft",
                "wipe",
                "mode",
                "shift+tab",
                "paste",
                "input",
                "enter",
                "follow-up",
                "small",
                "screen",
                "compact",
                "ssh",
                "wrap",
                "remote",
            ],
            kind: SettingKind::Group {
                children: CONTEXTUAL_HINTS_CHILDREN,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "auto_update",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Auto-update",
            description: "Automatically download and install pager updates on startup. \
                          Restart required.",
            keywords: &[
                "auto", "update", "updates", "upgrade", "version", "install", "channel",
            ],
            kind: SettingKind::Bool { default: true },
            restart_required: true,
            hidden_in_minimal: false,
        },
        // SHELL-owned, persisted to `[ui].hunk_tracker_mode`. Restart-required:
        // the mode is read once when the session connects.
        SettingMeta {
            key: "hunk_tracker_mode",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Hunk tracker",
            description: "Which file changes the agent tracks as hunks. \
                          Off disables tracking (and LOC stats) entirely. \
                          Restart required.",
            keywords: &[
                "hunk", "tracker", "tracking", "diff", "changes", "git", "loc", "off", "disable",
            ],
            kind: SettingKind::Enum {
                default: "agent_only",
                choices: HUNK_TRACKER_MODE_CHOICES,
                supports_preview: false,
            },
            restart_required: true,
            hidden_in_minimal: false,
        },
        // SHELL-owned, persisted to `[ui].stream_tool_calls`. Default ON.
        // Requests incremental tool-call argument deltas on hosts that have
        // a request switch (xAI Responses). Codex / Chat / Messages already
        // stream natively; the toggle also gates the TUI "Writing…" activity.
        SettingMeta {
            key: "stream_tool_calls",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Stream tool calls",
            description: "Show tool-call arguments as they stream, and ask hosts \
                          that support it (Grok Responses) for incremental deltas. \
                          Codex and other streaming hosts already send fragments \
                          without a flag. Turn off if a custom endpoint rejects \
                          the request field.",
            keywords: &[
                "stream",
                "streaming",
                "tool",
                "tools",
                "tool call",
                "arguments",
                "delta",
                "writing",
            ],
            kind: SettingKind::Bool {
                default: ui_default.stream_tool_calls_enabled(),
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // SHELL-owned, persisted to `[ui].voice_keybind_enabled`. Default ON —
        // `None` (inherit) reads as `true`. Disables only the Ctrl+Space / F8
        // chord; `/voice` (and Esc / the recording-row `[stop]`) keep working.
        SettingMeta {
            key: "voice_keybind_enabled",
            category: SettingCategory::Editor,
            owner: SettingOwner::Shell,
            label: "Voice shortcut",
            description: "Enable the Ctrl+Space / F8 shortcut for voice dictation. \
                          When off, the keys are ignored; /voice still starts \
                          dictation.",
            keywords: &[
                "voice",
                "dictation",
                "mic",
                "microphone",
                "speech",
                "stt",
                "keybinding",
                "hotkey",
                "ctrl+space",
                "f8",
                "disable",
            ],
            kind: SettingKind::Bool {
                default: ui_default.voice_keybind_enabled.unwrap_or(true),
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // SHELL-owned, persisted to `[ui].voice_capture_mode`. The `hold` choice
        // is hidden on terminals without key-release reporting (see
        // `effective_enum_choices`) and falls back to `toggle` at runtime.
        SettingMeta {
            key: "voice_capture_mode",
            category: SettingCategory::Editor,
            owner: SettingOwner::Shell,
            label: "Voice capture",
            description: "How the voice chord (Ctrl+Space / F8) behaves: Toggle \
                          (press to start/stop) or Hold to talk (hold to record, \
                          release to stop; needs a Kitty-protocol terminal).",
            keywords: &[
                "voice",
                "dictation",
                "dictate",
                "mic",
                "microphone",
                "speech",
                "stt",
                "toggle",
                "hold",
                "ctrl+space",
                "f8",
                "push-to-talk",
            ],
            kind: SettingKind::Enum {
                default: "hold",
                choices: VOICE_CAPTURE_MODE_CHOICES,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // SHELL-owned, persisted to `[ui].voice_stt_language`. Live-applied to
        // the next voice capture (no restart). Default English; System (`auto`)
        // follows the process locale when it maps to a Grok STT language.
        // Catalog = official STT languages (see xai_grok_voice::STT_LANGUAGES).
        SettingMeta {
            key: "voice_stt_language",
            category: SettingCategory::Editor,
            owner: SettingOwner::Shell,
            label: "Voice language",
            description: "Speech-to-text language for voice dictation (Grok STT). \
                          English by default; System uses your locale when supported. \
                          Sets formatting language for numbers and currencies.",
            keywords: &["voice", "language", "locale", "dictation", "stt", "speech"],
            kind: SettingKind::Enum {
                default: "en",
                choices: VOICE_STT_LANGUAGE_CHOICES,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        // Contextual-hint children (hidden from the top-level list; reached via
        // the group sub-sheet). Default ON — `None` (inherit) reads as `true`.
        SettingMeta {
            key: "contextual_hints.undo",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Undo",
            description: "Remind you that Ctrl+Z restores the prompt after you clear it.",
            keywords: &["undo", "ctrl+z", "draft", "wipe", "hint"],
            kind: SettingKind::Bool {
                default: ui_default.contextual_hints.undo.unwrap_or(true),
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "contextual_hints.plan_mode",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Plan mode",
            description: "Suggest plan mode (Shift+Tab) when your prompt looks like a \
                          planning request.",
            keywords: &["plan", "mode", "nudge", "shift+tab", "hint"],
            kind: SettingKind::Bool {
                default: ui_default.contextual_hints.plan_mode.unwrap_or(true),
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "contextual_hints.image_input",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Image input",
            description: "Offer to paste an image when one is on the clipboard and the \
                          model accepts images.",
            keywords: &["image", "clipboard", "paste", "input", "hint"],
            kind: SettingKind::Bool {
                default: ui_default.contextual_hints.image_input.unwrap_or(true),
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "contextual_hints.send_now",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Send now",
            description: "After you queue a follow-up mid-turn, remind you that Enter \
                          on an empty prompt sends the top queued item now.",
            keywords: &[
                "send",
                "now",
                "interject",
                "queue",
                "follow-up",
                "enter",
                "empty",
                "hint",
            ],
            kind: SettingKind::Bool {
                default: ui_default.contextual_hints.send_now.unwrap_or(true),
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "contextual_hints.small_screen",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Small screen",
            description: "Suggest /compact-mode once per run when the terminal \
                          is short on rows.",
            keywords: &["small", "screen", "compact", "space", "rows", "hint"],
            kind: SettingKind::Bool {
                default: ui_default.contextual_hints.small_screen.unwrap_or(true),
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "contextual_hints.word_select",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Word select",
            description: "After double-clicking conversation text while Text selection \
                          is fold/nav, remind you that Word select lives in Settings.",
            keywords: &[
                "word",
                "select",
                "double",
                "double-click",
                "click",
                "fold",
                "selection",
                "settings",
                "hint",
            ],
            kind: SettingKind::Bool {
                default: ui_default.contextual_hints.word_select.unwrap_or(true),
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "contextual_hints.ssh_wrap",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "SSH wrap",
            description: "At session load over SSH, recommend `open-grok wrap ssh` for \
                          clipboard forwarding and terminal restore.",
            keywords: &[
                "ssh",
                "wrap",
                "remote",
                "clipboard",
                "restore",
                "startup",
                "hint",
            ],
            kind: SettingKind::Bool {
                default: ui_default.contextual_hints.ssh_wrap.unwrap_or(true),
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "memory.enabled",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Memory tools",
            description: "Turn on cross-session memory so the agent can store and recall notes \
                          with /memory, /remember, and /dream. Off by default; restart after \
                          enabling so new sessions load the memory tools.",
            keywords: &["memory", "remember", "dream", "persistent", "tools", "flag"],
            kind: SettingKind::Bool { default: false },
            restart_required: true,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "memory.dream.enabled",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Automatic memory dreaming",
            description: "When Memory tools are on, periodically consolidate recent sessions \
                          into durable MEMORY.md notes in the background. Disable if you only \
                          want manual /remember and /dream.",
            keywords: &["memory", "dream", "automatic", "consolidation", "flag"],
            kind: SettingKind::Bool { default: true },
            restart_required: true,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "features.telemetry",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Product telemetry",
            description: "Send anonymous product-analytics events (feature usage counts, not \
                          your prompts or code). Separate from Privacy → coding-data sharing. \
                          Restart required.",
            keywords: &[
                "telemetry",
                "analytics",
                "metrics",
                "product",
                "usage",
                "flag",
            ],
            kind: SettingKind::Bool { default: false },
            restart_required: true,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "features.lsp_tools",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "LSP tools",
            description: "Expose language-server tools so the agent can jump to definitions, \
                          find references, and use other IDE-style code intelligence from \
                          configured LSP servers. Restart required.",
            keywords: &["lsp", "language server", "definition", "references", "flag"],
            kind: SettingKind::Bool { default: false },
            restart_required: true,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "features.web_fetch",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Web fetch tool",
            description: "Let the agent fetch a specific URL and read the page as markdown \
                          (beyond search snippets). Off by default; applies to new sessions \
                          after restart.",
            keywords: &["web", "fetch", "url", "research", "tool", "flag"],
            kind: SettingKind::Bool { default: false },
            restart_required: true,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "toolset.web_fetch.allow_local",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Web fetch allow localhost",
            description: "When Web fetch is on, also allow fetches to explicit loopback hosts \
                          (localhost, 127.0.0.0/8, ::1) — useful for local docs servers. \
                          Private LAN and cloud-metadata addresses stay blocked.",
            keywords: &[
                "web",
                "fetch",
                "localhost",
                "loopback",
                "ssrf",
                "local",
                "flag",
            ],
            kind: SettingKind::Bool { default: false },
            restart_required: true,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "features.two_pass_compaction",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Two-pass compaction",
            description: "Before context fills up, prefire a background summary of older \
                          history, then compact NOTE + recent tail when the threshold hits. \
                          Can improve long-session continuity; restart required.",
            keywords: &["two pass", "compaction", "summary", "context", "flag"],
            kind: SettingKind::Bool { default: false },
            restart_required: true,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "features.context_management.experimental_mode",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Experimental context management",
            description: "Let Codex models start fresh context windows and recover work from local session history and private notes. Preserves the running environment. Restart required.",
            keywords: &[
                "codex",
                "context",
                "history",
                "notes",
                "experimental",
                "window",
            ],
            kind: SettingKind::Bool { default: false },
            restart_required: true,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "features.non_git_warning",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Non-Git workspace warning",
            description: "Show a blocking startup warning when the working directory is not \
                          a Git repo, so you can quit before losing rewind/hunk tracking that \
                          depends on Git. Restart required.",
            keywords: &["git", "repository", "workspace", "warning", "flag"],
            kind: SettingKind::Bool { default: false },
            restart_required: true,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "features.remember_mode",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Remember-mode shortcut",
            description: "On an empty prompt, press # to enter remember mode and save the next \
                          line as a memory note (same as /remember with no args). Applies \
                          immediately; Memory tools still need to be enabled for notes to persist.",
            keywords: &[
                "remember", "memory", "hash", "#", "shortcut", "mode", "flag",
            ],
            kind: SettingKind::Bool { default: false },
            // Gated by a live config.toml read on each `#` keypress.
            restart_required: false,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "doom_loop_recovery.enabled",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Doom-loop recovery",
            description: "When the model repeats the same failing tool pattern, inject recovery \
                          guidance and retry the turn instead of spinning. On by default; turn \
                          off only if you want raw unassisted retries. Restart required.",
            keywords: &["doom loop", "repetition", "recovery", "retry", "flag"],
            kind: SettingKind::Bool { default: true },
            restart_required: true,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "features.subagent_worktree_snapshot",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Subagent worktree snapshots",
            description: "After an isolated subagent finishes, snapshot its worktree into a \
                          durable Git ref and remove the temp directory so you can resume later \
                          without keeping every worktree on disk. Restart required.",
            keywords: &[
                "subagent", "worktree", "snapshot", "git ref", "resume", "flag",
            ],
            kind: SettingKind::Bool { default: false },
            restart_required: true,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "diagnostics.crash_handler",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Crash handler",
            description: "Install a richer crash/panic handler that captures stack traces and \
                          restores the terminal more reliably after a hard failure. Off by \
                          default; restart required to install.",
            keywords: &["crash", "handler", "panic", "diagnostics", "flag"],
            kind: SettingKind::Bool { default: false },
            restart_required: true,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "ui.mouse_reporting_toggle",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Mouse reporting toggle",
            description: "Register Ctrl+R (scrollback focused) and /toggle-mouse-reporting so you \
                          can turn terminal mouse capture off for native click-drag copy/paste, \
                          then turn TUI mouse features back on. Restart required.",
            keywords: &[
                "mouse",
                "reporting",
                "toggle",
                "ctrl+r",
                "capture",
                "copy",
                "paste",
                "flag",
            ],
            kind: SettingKind::Bool { default: false },
            restart_required: true,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "suggestions.enabled",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Shell command suggestions",
            description: "While typing shell/bash-style input, show inline suggestions from \
                          command history and path completion. Distinct from Appearance → \
                          Prompt suggestions. Restart required.",
            keywords: &[
                "suggestions",
                "shell",
                "completion",
                "history",
                "path",
                "flag",
            ],
            kind: SettingKind::Bool { default: false },
            restart_required: true,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "suggestions.ai_enabled",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "AI shell suggestions",
            description: "When Shell command suggestions are on, also ask a small model for \
                          command completions. Uses extra tokens; leave off if you only want \
                          history/path matches. Restart required.",
            keywords: &["suggestions", "ai", "shell", "completion", "flag"],
            kind: SettingKind::Bool { default: false },
            restart_required: true,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "sandbox.profile",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "OS sandbox",
            description: "Off by default. Enable the workspace sandbox for new sessions: \
                          read everywhere, write only to the workspace, Open Grok state, \
                          and temporary directories. Restart Open Grok to apply. Existing \
                          sessions keep their saved profile; CLI, environment, and managed \
                          profiles take precedence over this preference.",
            keywords: &["sandbox", "workspace", "isolation", "permissions"],
            kind: SettingKind::Bool { default: false },
            restart_required: true,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "sandbox.auto_allow_bash",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Sandbox auto-allow bash",
            description: "When an OS sandbox profile is active, auto-approve bash tool calls \
                          that the sandbox already confines — fewer permission prompts, still \
                          blocked outside the sandbox. Restart required.",
            keywords: &["sandbox", "bash", "auto", "allow", "permissions", "flag"],
            kind: SettingKind::Bool { default: false },
            restart_required: true,
            hidden_in_minimal: false,
        },
        SettingMeta {
            key: "tools.respect_gitignore",
            category: SettingCategory::Advanced,
            owner: SettingOwner::Shell,
            label: "Respect .gitignore in tools",
            description: "Make search, find, and other file tools skip paths listed in \
                          .gitignore by default (build artifacts, node_modules, etc.). \
                          Restart required.",
            keywords: &["gitignore", "tools", "search", "ignore", "flag"],
            kind: SettingKind::Bool { default: false },
            restart_required: true,
            hidden_in_minimal: false,
        },
        // ── TodoGate (runtime turn-end backstop) ──────────────────────
        //
        // Only the CLI flag (`--todo-gate`) is wired. Settings-modal
        // entries for `[reminder.todo_gate]` are deferred — the modal
        // dispatcher requires per-key action arms in
        // `settings_modal.rs` + `app/dispatch.rs` + `settings/registry.rs`
        // that don't yet have a place to land.
        // SHELL-owned. `restart_required: false` — the config-reloader
        // rebroadcasts UI changes; mid-session forks pick up new values.
        // Empty-string default = "no opinion" / use shell's resolution.
        SettingMeta {
            key: "fork_secondary_model",
            category: SettingCategory::Models,
            owner: SettingOwner::Shell,
            label: "Fork secondary model",
            description: "Model used for the secondary agent when forking. Pick `(no override)` to clear.",
            keywords: &[
                "fork",
                "secondary",
                "model",
                "agent",
                "subagent",
                "branch",
                "models",
            ],
            kind: SettingKind::DynamicEnum {
                default: "",
                source: DynamicEnumSource::ActiveModelCatalog,
                supports_preview: false,
            },
            restart_required: false,
            hidden_in_minimal: false,
        },
    ]
}
