# ratatui-inline

A Rust library for building terminal applications with inline viewports - dynamic UI elements that stay at the bottom of the terminal while preserving scrollback history above them. Perfect for building chat-like interfaces, command prompts, and interactive terminal tools.

## What is this?

This crate provides tools for creating terminal applications where:
- A viewport (UI element) is pinned to the bottom of the terminal
- Content above the viewport becomes part of the terminal's native scrollback
- Users can scroll through history using their terminal's built-in scroll functionality
- Long lines wrap naturally without truncation
- The viewport remains visible and interactive while history accumulates above

Think of applications like:
- Chat interfaces with an input box at the bottom
- Interactive REPLs with command history
- Log viewers with controls at the bottom
- Any TUI that needs to preserve output history

## Key Features

- **Inline viewport** - UI stays at bottom while content flows above into scrollback
- **Natural text flow** - Content is printed normally, leveraging terminal's native behavior
- **Zero-copy text processing** - Efficient ANSI-aware text segmentation without allocations
- **Proper line wrapping** - Handles terminal width boundaries correctly with ANSI sequences
- **Unicode support** - Correct handling of emoji, CJK characters, combining characters
- **Terminal resize handling** - Robust resize support using RIS (Reset to Initial State)
- **Synchronized output** - Flicker-free rendering using DCS protocol
- **Cross-platform** - Works in all terminals and multiplexers (tmux, screen, etc.)

## Usage

See `examples/inline.rs` for a complete working example.

## References

- [anstyle-parse](https://crates.io/crates/anstyle-parse)
- [Ratatui wrapping discussion](https://github.com/ratatui/ratatui/issues/1426)


## License / attribution

This crate includes a forked `Terminal` implementation derived from [ratatui](https://github.com/ratatui/ratatui)
(MIT / Apache-2.0). See `NOTICE` in this directory and the repository root `THIRD-PARTY-NOTICES`.
