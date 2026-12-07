//! Session counters, per-turn measurements and prompt cache analysis.
//! Storage, upload queues and feedback delivery remain in the shell.

pub mod cache_tracker;
pub mod doom_loop_telemetry;
pub mod signals;

#[cfg(test)]
#[ctor::ctor]
fn redirect_unified_log_for_tests() {
    xai_grok_telemetry::unified_log::redirect_to_temp_for_tests();
}
