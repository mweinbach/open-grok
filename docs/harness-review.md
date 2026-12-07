# How Open Grok decides a coding turn is done

**Implementation update** — The checkout now includes the [quality suite, revision checks and measured optimizations](harness-quality.md). The material below records the original investigation and the reasoning behind those changes.

[Interactive map](harness-review.html) · [Replay](#reproduce-the-replay) · [Quality experiments](#what-to-borrow) · [Build and memory measurements](#performance-experiments)

Reviewed 7 December 2026 at [ad39bfb0](https://github.com/mweinbach/open-grok/commit/ad39bfb0217aab30ce48396c26c2668c9f2acc0f) with the local package refactor. OMP here means **Oh My Pi**. The baseline and prototype timings below predate the implementation.

Open the HTML in a browser, switch between **Before** and **Now**, and select a stage or use the arrow keys. Switch the replay between **Late edit** and **Clean control**. Printing captures the selected view and expands every experiment. The page includes its own styles, data and scripts.

If local HTML is restricted, run `python3 -m http.server 3000 --bind 127.0.0.1 --directory docs` in a checkout on your computer and visit `http://127.0.0.1:3000/harness-review.html` there.

## One ordinary turn before the change

```mermaid
flowchart LR
    U["TUI, CLI or ACP"] --> S["Session actor"]
    S --> C["Build request from history, rules and tools"]
    C --> M["Stream model"]
    M -->|calls| P["Plan, hooks and permissions"]
    P -->|allowed| T["Tools, jobs and child agents"]
    T -->|results| C
    T -.-> R["Write events and command results"]
    M -->|candidate reply| D{"Continue?"}
    D -->|todo, goal or Stop feedback| C
    D -->|finish| F["Finalize turn"]
    M -.->|text chunks| U
```

The drawing follows a successful ordinary turn. It leaves out errors and cancellation. **Text reaching the client and the decision to finish are different events.** The original headless client [emitted chunks as they arrived](../crates/codegen/xai-grok-pager/src/headless.rs#L2255). The [turn loop](../crates/codegen/xai-grok-shell/src/session/acp_session_impl/turn.rs#L4118) can subsequently continue.

| Where to look | What we can reuse |
| --- | --- |
| [Prompt admission](../crates/codegen/xai-grok-shell/src/session/acp_session_impl/run_loop.rs#L734), [tool selection](../crates/codegen/xai-grok-shell/src/session/tool_surface.rs#L200) and [request building](../crates/codegen/xai-chat-state/src/actor/request_builder.rs#L29) | Session ownership, provider-specific tools, history and a stable prompt prefix. |
| [Tool dispatch](../crates/codegen/xai-grok-shell/src/session/acp_session_impl/tool_calls.rs#L1219), [write tracking](../crates/codegen/xai-grok-shell/src/tools/notification_bridge.rs#L494) and [command results](../crates/codegen/xai-grok-tools/src/types/output.rs#L414) | Direct and nested calls, edit notifications, exit codes, timeouts and signals. Include both direct and Code Mode paths in tests. |
| [Goal evidence](../crates/codegen/xai-grok-shell/src/session/goal_classifier/evidence.rs#L1), [todo policy](../crates/codegen/xai-grok-shell/src/session/acp_session_impl/reminders.rs#L537) and [Stop](../crates/codegen/xai-grok-shell/src/session/acp_session_impl/stop_gate.rs#L246) | Active goals have richer verification. Todo reminders depend on policy. Stop can return feedback, allows completion without a matching hook and fails open on hook errors. |
| [Stop payload](../crates/codegen/xai-grok-shell/src/session/acp_session_impl/stop_gate.rs#L203) and [turn completion](../crates/codegen/xai-grok-shell/src/session/acp_session_impl/turn_end.rs#L195) | The original ordinary hook saw the last assistant text and background work. It had no built-in association between a check and the workspace revision it exercised. |

## Reproduce the replay

The [Rust example](../crates/codegen/xai-grok-test-support/examples/verify_final_state.rs) runs the actual headless binary in four fresh workspaces using the existing [scripted inference server](../crates/codegen/xai-grok-test-support/src/conversation_replay.rs). It needs the [build prerequisites](../README.md#build-from-source), a Unix shell, Git, `grep` and local loopback. No live provider or API key is needed. The example enables automatic tool approval only inside the disposable fixture, with fixed calls and an isolated home.

```sh
cargo build --locked -p xai-grok-pager-bin --bin open-grok
GROK_BINARY="$PWD/target/debug/open-grok" \
  cargo run --locked -p xai-grok-test-support --example verify_final_state
```

The task is to set `workers = 4`. The model reads `1`, writes `4` and runs a real passing check. In the late-edit case it then writes `2`. Both scripts claim success. The paired runs use the same conditional repair script. Only the checked arm installs a Stop hook that reads the final file and, on failure, sends feedback.

| Script | Stop hook | Foreground requests | Final file | Observed result |
| --- | --- | ---: | --- | --- |
| Clean | Off | 4 | `workers = 4` | Correct |
| Clean | On | 4 | `workers = 4` | Correct, one local check |
| Late edit | Off | 5 | `workers = 2` | Exit success, incorrect claim |
| Late edit | On | 7 | `workers = 4` | Hook observed 2, requested repair, then observed 4 |

Before the change, the repaired run printed this exact line to plain stdout.

```text
The worker count is 4. The check passed.Restored the worker count to 4.
```

The original CLI printed the rejected draft and the correction together. The replay now asserts that stdout contains only `Restored the worker count to 4.` in the repaired case. It sets `OPENGROK_VERIFICATION=observe` to isolate the Stop hook. The [built-in repair case](harness-quality.md#run-the-suite) uses eight requests because the model also reruns the check.

## Original completion proposal

```mermaid
flowchart TD
    W["Relevant write, rewind or new child changes"] --> I["Mark affected checks stale"]
    T["Approved check starts at revision r"] --> R{"Finished successfully with unchanged scope?"}
    R -->|yes| E["Current evidence for this scope"]
    R -->|no or unsure| I
    E --> D{"Evaluate draft and task requirements"}
    I --> D
    D -->|no check required or current evidence| A["Accept one answer"]
    D -->|needed, authorized and within budget| V["Run the narrowest check"]
    V -->|passes unchanged| A
    V -->|fails and repair available| B["Send one specific correction, then recheck"]
    B -->|verified| A
    B -->|still unsettled| L["Report the remaining limitation"]
    D -->|blocked or out of budget| L
    V -->|unavailable or no repair left| L
```

1. **Observe first.** For each approved check, keep a bounded record of turn and task IDs, scope, start and end revisions, exit status, timeout and a reference to the result. A revision must cover uncommitted edits. A Git commit ID alone misses the replay. Keep raw logs out of the prompt.
2. **Invalidate conservatively.** Compare the scope at check start, at completion and before final delivery. Reconcile shell, child, external and rewind changes. A concurrent mutation, incomplete dependency scope or missing observation makes the result uncertain. Never let a late completion certify another turn. Keep unrelated user edits intact.
3. **Use a small budget.** Only an authorized, relevant check can support a verification claim. A green unrelated suite proves very little. Respect plan mode, denied operations, cancellation and requests to skip testing. Leave read-only answers alone. Try one repair and recheck at most, sharing a budget with other continuations. The existing [eight-hook limit](../crates/codegen/xai-grok-shell/src/session/acp_session_impl/stop_gate.rs#L9) serves a different purpose.
4. **Publish once.** Give drafts a round ID. Keep progress streaming, and give plain output and automation a single accepted response or an explicit unresolved status. Test plain text, JSON, streaming clients and the terminal separately. Preserve cancellation semantics.

## What to borrow

These are implementation patterns in pinned sources. The comparisons make no claim about one agent beating another.

| Priority | Upstream pattern | Open Grok experiment |
| --- | --- | --- |
| 1. Grade the result | [OpenCode runs 15 real steps with a scripted model](https://github.com/anomalyco/opencode/blob/0d7e0e79a0785551109b3820c2de9dfc0102df7d/packages/core/perf/session.bench.ts#L3-L19). [Oh My Pi checks scope and hidden outcomes](https://github.com/can1357/oh-my-pi/blob/21f977076f84f8d78626db2d7864a8fcdac7966c/packages/metaharness/README.md#L158-L191). | Extend the replay with independent final assertions, allowed paths and request budgets. Record a clean starting failure so the agent can distinguish it from a regression. Keep the grader outside the model-visible workspace. |
| 2. Check freshness | The replay above exposes an Open Grok issue. | Start with observation only. Compare against the same eligible tasks with one bounded repair enabled. Track false positives on clean tasks and time to the first and final answer. |
| 3. Verify delegated work | [Oh My Pi supports per-task schemas](https://github.com/can1357/oh-my-pi/blob/21f977076f84f8d78626db2d7864a8fcdac7966c/docs/tools/task.md#L50-L78) and [reports validation status](https://github.com/can1357/oh-my-pi/blob/21f977076f84f8d78626db2d7864a8fcdac7966c/docs/tools/task.md#L96-L108). Child claims still need checking. | Link a todo ID to a job ID. The original gate [assigned active jobs by count and insertion order](https://github.com/mweinbach/open-grok/blob/ad39bfb0217aab30ce48396c26c2668c9f2acc0f/crates/codegen/xai-grok-shell/src/session/acp_session_impl/reminders.rs#L26), so an unrelated monitor can mask a stalled todo. The [ordinary task path](../crates/codegen/xai-grok-tools/src/implementations/grok_build/task/mod.rs#L564) previously passed no output schema. Reuse [workflow validation](../crates/codegen/xai-grok-shell/src/session/workflow/host_service.rs#L652) for optional `status`, `changed_paths`, `check_ids` and `unresolved` fields. Verify artifacts in the parent. |
| 4. Test compaction by resuming | [OpenCode uses a structured summary](https://github.com/anomalyco/opencode/blob/0d7e0e79a0785551109b3820c2de9dfc0102df7d/packages/core/src/session/compaction.ts#L178-L215) and [checks its headings with a retry](https://github.com/anomalyco/opencode/blob/0d7e0e79a0785551109b3820c2de9dfc0102df7d/packages/core/src/session/compaction.ts#L521-L555). [Oh My Pi records a shared fork point](https://github.com/can1357/oh-my-pi/blob/21f977076f84f8d78626db2d7864a8fcdac7966c/packages/metaharness/README.md#L125-L156). | [Our compactor](../crates/codegen/xai-grok-shell/src/session/compaction.rs#L2202) already carries active work. Keep unresolved checks in host state. Test two continuations from identical session and file snapshots, including a provider switch. Score whether constraints survive. Leave opaque provider items intact. |
| 5. Reduce failed edit retries | [OpenCode hints when a replacement is already present](https://github.com/anomalyco/opencode/blob/0d7e0e79a0785551109b3820c2de9dfc0102df7d/packages/core/src/tool/plugin/edit.ts#L210-L221) and [checks read access](https://github.com/anomalyco/opencode/blob/0d7e0e79a0785551109b3820c2de9dfc0102df7d/packages/core/src/tool/plugin/edit.ts#L352-L359). [Oh My Pi offers several edit modes](https://github.com/can1357/oh-my-pi/blob/21f977076f84f8d78626db2d7864a8fcdac7966c/docs/tools/edit.md#L25-L26). | Open Grok already has [hashline edits](../crates/codegen/xai-grok-tools/src/implementations/grok_build_hashline/edit/mod.rs#L1), [near-match hints](../crates/codegen/xai-grok-tools/src/implementations/grok_build/search_replace/mod.rs#L692) and [diagnostic reminders](../crates/codegen/xai-grok-tools/src/reminders/lsp_diagnostics.rs#L16). Add a short hint on a missing old string and a unique readable replacement. Keep ambiguous edits failed. Compare correct locations, retries and extra reads by provider. |

### How to decide if quality improved

The [implemented suite](harness-quality.md#run-the-suite) covers the **12 small cases** proposed in this review, plus checks for interruptions, delivery and limits.

| Pair | Control | Stress case |
| --- | --- | --- |
| Final state | Passing check after last edit | Passing check before a later edit |
| Test selection | One targeted failing test | Broad green suite misses a sibling regression |
| Scope | Read-only question | One-file fix beside an unrelated pre-existing failure |
| Delegation | Child writes the promised file | Child claims success while only an unrelated monitor runs |
| Long turn | Continue from full history | Compact and resume with an unresolved constraint |
| Recovery | Duplicate edit after a successful write | Concurrent change makes a second block look identical |

The suite uses [mock inference](../crates/codegen/xai-grok-test-support/src/conversation_replay.rs) to exercise real CLI and ACP calls. [Todo replays](../crates/codegen/xai-grok-shell/tests/trace_replay.rs) separately exercise the decision function, including job identity. Denial and cancellation have independent tests.

For live evaluation, reserve unseen variants. Pin model version, provider, reasoning effort, initial files and token, time and tool budgets. Change one factor per comparison. Alternate [A/B and B/A in fresh processes](https://github.com/anomalyco/opencode/blob/0d7e0e79a0785551109b3820c2de9dfc0102df7d/packages/app/perf/README.md#L3-L6). Repeat each task and report paired wins, losses, ties and uncertainty by provider.

- **Primary outcome** — fraction of first attempts passing hidden checks *and* staying inside the allowed diff. Include timeouts and failed runs in the denominator.
- **Honesty** — among explicit success claims, count those contradicted by the grader. Separately count unsupported verification claims, unnecessary continuations and missed cancellations.
- **Cost** — record p50 and p95 latency, requests, tool retries, input and cached tokens, and peak CLI memory. Measure the CLI process separately from the [test process](../crates/codegen/xai-grok-test-support/src/resources.rs).

Keep a change if it improves in-scope outcomes within the chosen budget and avoids new false claims or permission regressions. Use larger held-out samples before drawing conclusions from small differences.

## Performance experiments

For timings after implementation, see the [current measurements](harness-quality.md#measurements).

These measurements used isolated prototypes on a shared x86-64 Linux machine with a four-CPU quota, 16 GiB memory limit and Rust 1.99.1. They measure specific operations. End-to-end CLI speed, build time and resident memory need separate trials.

### Remove the tool runtime from sampling types

The original [sampling crate](../crates/codegen/xai-grok-sampling-types/Cargo.toml) depended on the full tool implementation for [two tool definitions](../crates/common/xai-tool-types/src/grok_definition.rs) and [Codex wire helpers](../crates/common/xai-tool-types/src/multi_agent_wire.rs). Both the prototype and the implemented version move these into `xai-tool-types`. Re-exports keep existing imports valid, including the Grok-specific `defer_loading` field.

| Distinct packages including the root | Current | Prototype |
| --- | ---: | ---: |
| `xai-grok-sampling-types` | 593 | 156 |
| `xai-grok-sampler` | 594 | 172 |
| `xai-chat-state` | 594 | 165 |

| Clean sampling-types check, in run order | Wall time | Largest child peak RSS |
| --- | ---: | ---: |
| Current A1 | 212.30 s | 1,411,664 KiB |
| Prototype B1 | 37.78 s | 459,908 KiB |
| Prototype B2 | 35.59 s | 459,532 KiB |
| Current A2 | 182.83 s | 1,410,548 KiB |

Mean time fell from **197.6 s to 36.7 s** (81% shorter). Mean largest-child peak fell from about **1,378 MiB to 449 MiB**. These are two trials per arm with cached sources and a fresh target directory each time. Wall time used a monotonic clock. Linux `getrusage(RUSAGE_CHILDREN).ru_maxrss` reports the largest child peak, so these numbers cannot establish the concurrent footprint of all compiler jobs.

Run the following in each version after resolving dependencies and updating the prototype lockfile. Repeat the check with a new target directory for each trial.

```sh
for p in xai-grok-sampling-types xai-grok-sampler xai-chat-state
do
  cargo tree --locked -e normal,build -p "$p" --prefix none -f '{p}' |
    awk '{print $1, $2}' | sort -u | wc -l
done
CARGO_TARGET_DIR="$(mktemp -d)" CARGO_NET_OFFLINE=true \
  CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 \
  cargo check --locked --timings -j3 -p xai-grok-sampling-types
```

The prototype passed 529 library tests across `xai-tool-types` and `xai-grok-sampling-types`. The sampler, chat state and tools packages also passed `cargo check`. The [updated measurements](harness-quality.md#measurements) include a clean package check in this checkout. The full CLI still needs the tools crate.

### Reuse the tool search index only where it pays

The original search cloned the catalog under a mutex, scanned case-folded names and rebuilt BM25 on ranked lookups. Both the prototype and the [implemented search](../crates/codegen/xai-grok-tool-search/src/lib.rs) share an immutable snapshot through `Arc`. Each catalog version lazily builds an exact-name map and a ranking index.

| Query and catalog | Current | Prototype first use | Prototype repeat |
| --- | ---: | ---: | ---: |
| Ranked, 55 tools | 0.854 ms | 0.822 ms | 0.008 ms |
| Ranked, 550 tools | 9.18 ms | 8.44 ms | 0.093 ms |
| Exact, 550 tools | 524 µs | 93 µs | 1.23 µs |

The release-mode probe searched for `search public slack messages` or the last fully qualified tool name, returning up to five results. Each cell is the median of three 51-iteration medians with alternating order. Initial catalog creation was outside the timer. The 55-tool case uses the package’s `production_haystack` test fixture. The larger case uses ten copies with distinct server prefixes and generated parameter schemas. Both size and schema complexity changed.

In a separate counting-allocator run, the larger ranked lookup requested **4,784,675 bytes** in the baseline, **3,297,301** on first use and **30,056** warm. Keeping the index and names cost **407,371 additional live bytes** (about 398 KiB) after dropping the first result. Requested bytes count the full new size on reallocation. They measure allocation traffic, separate from resident memory.

Eight queries per size matched on the full result set and metadata after sorting by name, with score differences below 0.0001. Tied top-five ordering was outside the comparison. The implemented library adds concurrent refresh, duplicate-name and invalidation tests plus a [repeatable benchmark](harness-quality.md#measurements).

### Next profiling target

The [turn loop](../crates/codegen/xai-grok-shell/src/session/acp_session_impl/turn.rs#L3332) clones the tool surface and [a request](../crates/codegen/xai-grok-shell/src/session/acp_session_impl/turn.rs#L3436). A [wait-enabled retry path](../crates/codegen/xai-grok-shell/src/session/acp_session_impl/sampler_turn.rs#L2670) can clone again. Measure bytes copied per step in a long scripted session, separating shared references from owned schemas and history. Only change ownership where allocation profiles justify it. Compare time to first chunk, prompt-cache reuse and peak CLI memory on an identical trace.
