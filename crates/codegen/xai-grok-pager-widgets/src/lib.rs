//! Input, incremental search and reusable widgets shared by pager views.
//! Application state and event dispatch stay in the pager.

pub mod input;
pub mod tracing;
pub mod views;

use xai_grok_pager_render::{appearance, glyphs, modal_window_state, render, terminal, theme};
use xai_grok_pager_search as search;
