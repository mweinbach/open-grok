# Contributing

Open Grok accepts focused issues and pull requests. Before starting a large
change, open an issue so the approach can be agreed on without duplicating
work.

Keep changes scoped, explain user-visible behavior in the pull request, add or
update tests, and run the relevant Rust checks before requesting review. Do not
include credentials, generated release artifacts, or unrelated formatting.

Open Grok is a community fork of `xai-org/grok-build`; it is not affiliated
with or endorsed by xAI or OpenAI. Upstream-only bugs should be reported to the
upstream project.

## Faster local checks

Start with the smallest package that covers your change. For example, a
standalone tools check skips the Code Mode runtime, and the file search tests
can run without compiling the shell or pager.

```sh
cargo check --locked -p xai-grok-tools --lib
cargo test --locked -p xai-fuzzy-file-search --lib
```

The following packages have their own unit tests. Use
`cargo test --locked --lib -p <package>` to rebuild just the affected package
and its dependencies.

| Code being changed | Package |
| --- | --- |
| Transcript indexing, SQLite recovery, and session queries | `xai-grok-session-search` |
| Tool ranking and identifier matching | `xai-grok-tool-search` |
| Prompt cache analysis and session counters | `xai-grok-session-metrics` |
| Local log writing and rotation | `xai-grok-unified-log` |
| Text matching, prompt history, and suggestions | `xai-grok-pager-search` |
| Keyboard and mouse input, list panes, modals, and tracing display | `xai-grok-pager-widgets` |

Changes to JSONL decoding or the storage adapter also need the shell tests
under `session::storage::`. Changes to pager event dispatch need the pager
tests for the affected interaction.

Check CLI integration with `cargo check --locked -p xai-grok-pager-bin`.
Add `--timings` to see which crates took the longest in Cargo's HTML report.
Filtering tests by name still builds the entire test binary for that target.
On machines with limited RAM, use `-j 2` to limit concurrent compiler jobs.

## Replaying a coding turn

Run `scripts/check-contracts.sh harness` to build the CLI and exercise the
[offline quality suite](docs/harness-quality.md) with a scripted model.
The [interactive map](docs/harness-review.html) explains the agent loop.
The [original review](docs/harness-review.md) records the baseline and experiments.

## Security reports

Please report security issues through the process described in
[`SECURITY.md`](SECURITY.md). Do not open a public issue for vulnerabilities.

## Licensing of this source

Contributions are provided under the Apache License, Version 2.0 (see
[`LICENSE`](LICENSE)). By submitting a contribution, you confirm that you have
the right to license it under those terms.
