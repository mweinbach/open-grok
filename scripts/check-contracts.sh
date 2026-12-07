#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
export OPENGROK_HOME="$scratch/state"
mkdir "$OPENGROK_HOME"

# libtest silently succeeds with zero matches, including after a test rename.
focused() {
    local package="$1" filter
    shift
    cargo test --locked -p "$package" --lib -- --test-threads=1 --format=pretty "$@" |
        tee "$scratch/results"
    for filter in "$@"; do
        if ! grep -F -- "$filter" "$scratch/results" | grep -E ' \.\.\. ok$' >/dev/null; then
            echo "No passing $package test matched $filter" >&2
            exit 1
        fi
    done
}

# The pager lane already built the full CLI. Reuse it for the offline
# replays instead of compiling a second copy in a separate CI job.
harness() {
    local binary
    binary="$(cd "${CARGO_TARGET_DIR:-target}/debug" && pwd)/open-grok"
    GROK_BINARY="$binary" cargo run --locked -p xai-grok-test-support --example harness_quality
    GROK_BINARY="$binary" cargo run --locked -p xai-grok-test-support --example verify_final_state
}

case "${1:-}" in
    harness)
        cargo build --locked -p xai-grok-pager-bin --bin open-grok
        harness
        ;;
    core)
        cargo check --locked -p xai-grok-sampling-types -p xai-grok-code-mode
        cargo clippy --locked --no-deps --lib -p xai-grok-code-mode-protocol -p xai-grok-config -p xai-grok-sampling-types
        cargo test --locked --lib -p xai-grok-sampling-types -p xai-tool-types \
            -p xai-grok-tool-search -p xai-grok-config \
            -p xai-grok-code-mode-protocol -p xai-grok-code-mode
        ;;
    support)
        focused xai-grok-memory experience::
        focused xai-grok-test-support sandbox::tests::
        focused xai-acp-lib forward_lines_capped completion_drain_preserves_notification_ordering
        focused xai-grok-workspace default_mode_accept_edits_explicit_deny_takes_priority \
            denied_mcp_servers_beat_allowlist allow_on_a_deny_only_card_is_a_denial \
            shell_gate_merges_decisions_so_deny_beats_earlier_ask
        focused xai-grok-update test_open_grok_release_platform_selects \
            completion_destinations_keep_open_grok_and_grok_names_separate \
            legacy_checksum_verification_fails_closed_when_required_or_mismatched
        ;;
    provider)
        focused xai-grok-agent test_parse_valid_full_definition test_parse_tools_and_disallowed_together
        focused xai-grok-telemetry closed_session_export_boundary_blocks_current_and_future_xai_telemetry
        focused xai-grok-hooks fail_open_then_deny_lets_deny_win
        focused xai-hunk-tracker record_agent_write_creates_agent_edit_hunks late_record_agent_write
        focused xai-grok-sampler registry_is_complete_and_profiles_match_keys \
            provider::tests:: prompt_cache_and_event_policy_follow_provider_profile
        cargo test --locked -p xai-grok-sampler --test test_actor
        ;;
    shell)
        focused xai-grok-shell verification::tests:: turn_end_guard_tests:: \
            sampling_config_uses_model_api_key_over_fallback \
            native_agent_message_keeps_opaque_content_provider_local subagents_max_depth_defaults_to_one \
            inv_stor_09_write_compaction_segment_redacts_codex_private_tools \
            isolated_profile_preserves_existing_configuration \
            plan_mode_edit_gate_tests apply_patch_malformed_outside_or_mixed_targets_rejected \
            pre_tool_use_allow_does_not_auto_approve slash_authority_turn_tests model_authored \
            stale_completions_cannot_mutate_a_running_successor stale_completion_does_not_clear_promoted_turns \
            queue_input_send_now_during_goal_turn_merges_as_interjections_fifo \
            inv_stor_38_failed_checkpoint images_only_stub_is_not_a_session \
            matching_slug_metadata_does_not_cross_provider_boundary parse_rejects_explicit_unknown_provider_or_backend \
            resume_route_pins_overlapping_slug_to_its_provider_profile \
            session_bus::protocol:: gzip_history_resumes gzip_checkpoint_and_rewind_replay \
            copy_session_data_copies_referenced_compaction_checkpoints test_subagent_spawned_resumed_roundtrip \
            stream_replay_hides_code_mode_transport code_mode::tests:: auxiliary_sampler_reuses_live_resolver
        cargo test --locked -p xai-grok-shell --test codex_auth_contract --test auxiliary_provider_routing --test trace_replay
        ;;
    pager)
        export GROK_VERSION
        GROK_VERSION="$(cat OPEN_GROK_VERSION)"
        focused xai-grok-pager provisional_scrollback provisional_answers_publish_only_the_accepted_plain_text \
            accepted_json_keeps_earlier_wakes streaming_drafts_keep_progress terminal_errors_never_become_accepted_answers \
            protected_parent_agent_message_rows_are_immutable \
            late_kimi_session_load_rebinds failed_kimi_endpoint_persistence_rolls_back \
            kimi_rebind pending_perplexity_reload code_mode_exec_delta_renders_nested_tool \
            code_mode_concurrent_transport_state_is_bounded subagent_resume_finished_then_open
        cargo run --locked -p xai-grok-pager-bin --bin open-grok -- --version | grep -F "$(cat OPEN_GROK_VERSION)"
        cargo run --locked -p xai-grok-pager-bin --bin open-grok -- completions bash > "$scratch/completions"
        test -s "$scratch/completions"
        harness
        ;;
    *) echo "usage: $0 {core|support|provider|shell|pager|harness}" >&2; exit 2 ;;
esac
