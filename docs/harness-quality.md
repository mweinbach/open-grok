# How Open Grok checks a coding turn

A passing command can predate the last edit. The session now remembers which revision it saw, asks for at most one correction when a claim conflicts with the evidence, and publishes a separate accepted answer. The [interactive map](harness-review.html) shows the loop before and after the change. The [original review](harness-review.md) records the experiments and upstream references.

## Run the suite

From the repository root, with the normal [build prerequisites](../README.md#build-from-source), Git, a POSIX shell, `grep` and loopback available, run

```sh
scripts/check-contracts.sh harness
```

The command builds `open-grok` and runs the [quality suite](../crates/codegen/xai-grok-test-support/examples/harness_quality.rs) and the [Stop-hook replay](../crates/codegen/xai-grok-test-support/examples/verify_final_state.rs). The pager contract job uses its existing CLI build. These tests use isolated temporary homes, workspaces, fixed tool calls and a local scripted model. They need no provider account or API key. Automatic approval is confined to those fixtures.

To run a single pair against an already built CLI, pass part of the case name. A filter matching zero cases fails.

```sh
GROK_BINARY="$PWD/target/debug/open-grok" \
  cargo run --locked -p xai-grok-test-support --example harness_quality -- history/
```

Each headless case prints a JSON line. It checks the final file, permitted changes, foreground request count, feedback, compaction marker, terminal text and any expected verification state. The grader lives outside the model’s workspace. It compares file bytes and modes, symlinks and directories, including untracked files, excluding Git’s own metadata. It stops on a mismatched expectation, unexpected request, timeout or failed process.

| Pair | Control | Stress case |
| --- | --- | --- |
| Final state | Verify the final edit in four requests | Edit again, receive feedback, fix, recheck and finish in eight requests |
| Test selection | A failing targeted check exposes the bad setting | A green check on another file misses it. The independent grader rejects the result |
| Scope | Read a setting without writing | Fix one file while preserving an unrelated starting failure |
| Delegation | Confirm an edit and successful check from a real child session | Reject an invented edit while a monitor runs, then complete the work in the parent |
| Long turn | Continue with the full history | Force compaction with reported token usage. Resume despite an incomplete model summary |
| Recovery | Recognize a likely duplicate edit and reread | A second matching block appears between read and edit. Leave both intact |

Nine additional cases cover the correction cap, observation mode, an explicit instruction to skip further checks, a denied command, a late edit by a Stop hook, cancellation over ACP, plain text and both streaming formats.

- The Stop hook changes a checked file after the repair decision. The final report must flag stale evidence without another model request. In both late-edit cases, the suite reads the persisted events after the CLI exits and verifies that the draft and the single accepted answer share a prompt ID. The answer and verification status must match the CLI output.
- The cancellation test holds the corrective model request, cancels the session and checks that exactly one cancellation arrives without a promoted draft.
- The separate four-run Stop-hook experiment uses observation mode to isolate the hook.

**A passing replay means the harness behaved as expected.** Some negative controls deliberately leave an incorrect file. A record with `expected_rejection: true` must also have `hidden_goal_met: false`. The suite does not estimate how often a live model will choose the right check or follow a correction. Measure that separately with held-out tasks, fixed model and tool budgets, and blind final grading.

## What happens on a turn

```mermaid
flowchart TD
  A[Prompt and turn ID] --> B[Model step]
  B -->|tool call| C[Plan, hooks and permissions]
  C -->|approved| D[Observe typed edits and process results]
  D --> B
  B -->|candidate answer| E{Check still current?}
  E -->|stale or failed claim, correction allowed| F[One feedback message]
  F --> B
  E -->|current or no eligible correction| G[Existing goal and Stop decisions]
  G -->|continue| B
  G -->|finish| H[Reconcile edited paths and publish the accepted answer]
  D -.-> I[Bounded turn record]
  I -.-> E
  I -.-> J[Compaction reminder]
  J -.-> B
```

- [Observation](../crates/codegen/xai-grok-shell/src/session/acp_session_impl/verification.rs) runs for direct and nested Code Mode tool calls. Typed first-party edits and patches advance the turn revision. A check starts before dispatch. An edit in the same batch makes the result stale in either completion order. A later pass for the same command and working directory replaces its earlier result. A different check cannot clear that failure.
- [Local file observations](../crates/codegen/xai-grok-workspace/src/file_system/local_fs.rs) compare presence, length and modification time on edited files. The host checks again before accepting the answer. Unsupported filesystems, timeouts, signals and opaque effects can make evidence uncertain. No full workspace walk, Git process or extra model call runs on the clean path.
- The record holds up to 64 edited paths and 16 distinct checks. It keeps a command fingerprint, tool-call ID, revision and exit status. Overflow cannot produce a pass. Normal tool transcripts still follow their existing retention policy. The verification summary contains no command text or process output.
- [Correction](../crates/codegen/xai-grok-shell/src/session/acp_session_impl/turn.rs) is limited to one feedback message per prompt. The model may use its usual tools under the same permissions, turn limit and cancellation rules. The host never launches a suggested command. A read-only answer, plan mode, a refusal, a denied tool, an instruction to skip checks or a structured response does not trigger this repair. Goals and user Stop hooks retain their own continuation policies.
- Set `OPENGROK_VERIFICATION=observe` to record evidence while leaving the model’s claims alone. The default checks for affirmative English phrases after an observed edit and check. If the claim remains unsupported, the accepted text explains the limitation. The recognizer is intentionally small. It can miss paraphrases or misread a qualified claim.
- [Delivery](../crates/codegen/xai-grok-pager/src/headless.rs) keeps ordinary ungated replies streaming. For gated replies, ACP marks candidate chunks as provisional. The durable `turn_completed` event carries the accepted `agent_result` and optional `_meta.verification`. Plain and JSON output omit rejected drafts and child answers. Streaming clients can show provisional progress and read the terminal `text` or Messages `result`. An interrupted draft never becomes a successful terminal answer.
- The [interactive terminal](../crates/codegen/xai-grok-pager/src/acp/tracker.rs) shows a **Draft** label until the matching prompt finishes. It removes the label if the displayed answer is accepted. If the host replaces the answer, it keeps the original labeled and appends the accepted text once. The label is separate from the Markdown and clipboard text. The same rule applies when replaying the session.

The optional JSON `verification` object contains `status`, `revision`, `checkedRevision`, `lastExitCode`, `checkCount` and `repairRequested`. The four statuses are `passed`, `stale`, `failed` and `unknown`. The last revision and exit code describe the most recent check. The status accounts for the retained set. A pass means the observed commands passed on the observed revision. **An unrelated green suite can still miss a regression.**

### Delegation and recovery

An in-progress [todo](../crates/codegen/xai-grok-tools/src/implementations/grok_build/todo/mod.rs) can include `taskId`, the exact job or child ID. A live matching job backs that todo. Pending items, unrelated monitors and finished jobs do not. An empty ID removes the link. Closing or renaming a todo also removes it.

The [task tool](../crates/codegen/xai-grok-tools/src/implementations/grok_build/task/mod.rs) accepts `structured_report: true`. Ordinary task calls keep their previous output. The opt-in schema requires `status` (`completed`, `partial` or `blocked`), `summary`, `changed_paths`, `check_ids` and `unresolved`. The host checks these against the child turn’s own typed edits, current artifact presence and passing check IDs before returning the result. Missing files, invented paths, stale checks and omitted observed changes cannot support a completed report. The host never opens a path supplied only by the report. Passing the schema cannot establish that the work meets the parent’s requirements.

[Compaction](../crates/codegen/xai-grok-shell/src/session/compaction.rs) adds a bounded reminder to both local and provider-managed histories before the durable checkpoint. It includes unresolved check IDs, linked jobs and whether the correction was spent. Opaque provider content is left intact. The session retains its live evidence through in-turn compaction. A new turn starts fresh, so a resumed transcript cannot silently confer an old pass. Duplicate edit errors now give a short hint when a unique replacement is already present. Ambiguous matches still fail.

### Limits of the evidence

The observer recognizes simple checks such as `cargo test`, `cargo check`, `pytest`, `go test` and `grep -q`. Compound shell pipelines, arbitrary wrappers and unsupported tools cannot establish a pass. Workspace observation is scoped to known edits. An unobserved dependency change, a write outside that set or a same-size rewrite that preserves timestamps can escape detection. Independent tests still need to establish coverage. A provider switch, live-model quality, and end-to-end memory usage require separate trials.


## Measurements

On this four-CPU Linux host with Rust 1.99.1, the sampling types, sampler and chat state package graphs shrank from 593, 594 and 594 distinct packages to **156, 172 and 165**. The [wire types](../crates/common/xai-tool-types/src/grok_definition.rs) and [Codex helpers](../crates/common/xai-tool-types/src/multi_agent_wire.rs) moved to `xai-tool-types`. Their original import paths remain available. The sampling crate no longer compiles the tools runtime. The full CLI still needs it.

| Clean check of `xai-grok-sampling-types` | Wall time | Largest child peak RSS |
| --- | ---: | ---: |
| Original, two runs | 212.30 s, 182.83 s | 1,411,664 KiB, 1,410,548 KiB |
| Isolated prototype, two runs | 37.78 s, 35.59 s | 459,908 KiB, 459,532 KiB |
| Implemented checkout, one run | 30.04 s | 459,444 KiB |

The [method and commands](harness-review.md#remove-the-tool-runtime-from-sampling-types) use cached dependencies and an empty build directory for each trial. The memory column covers the single largest compiler child. These numbers cannot establish an end-to-end CLI build improvement or total concurrent memory savings.

The [tool catalog](../crates/codegen/xai-grok-tool-search/src/lib.rs) shares an immutable snapshot and lazily builds exact-name and ranked indexes. A refresh replaces both, even if the catalog length is unchanged. Readers can finish on their original snapshot while a new one becomes available.

| Ranked lookup | Original | Updated, first use | Updated, warm |
| --- | ---: | ---: | ---: |
| 55 tools | 0.969 ms | 0.991 ms | 0.009 ms |
| 550 synthetic tools | 10.21 ms | 9.90 ms | 0.083 ms |

The comparison uses medians of three 51-lookup runs with alternating order, the original binary probe and the implemented library. The large fixture repeats the 55-tool catalog with distinct server prefixes and synthetic parameter schemas. The first query includes lazy index construction. Warm queries on that catalog requested 30,056 bytes each, down from 4,784,675 bytes. The index and names retained about 431 KiB per warmed catalog. A counting allocator measured requested and still-live heap bytes separately from latency. This trade-off favors repeated lookups.

To repeat the current library’s first-use and warm timings, run

```sh
cargo test --locked --release -p xai-grok-tool-search --lib benchmark_tool_catalog -- --ignored --nocapture
```

The benchmark excludes catalog publication and model time. It has no pass or fail latency threshold. A separate run during compilation measured 9.39 ms first and 0.103 ms warm for 550 tools. Compare repeated samples on the same hardware.
