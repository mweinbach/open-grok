//! Offline acceptance tests for the coding harness. Each run gets a real CLI,
//! a fresh Git workspace and a scripted inference server. The grader and its
//! expectations live outside that workspace. See docs/harness-quality.md.

#[cfg(unix)]
mod suite {
    use std::collections::BTreeMap;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::{Path, PathBuf};

    use serde_json::{Value, json};
    use xai_grok_test_support::{
        Conversation, MockInferenceServer, MockToolCall, TestSandbox, Tool, UsageReport,
        assert_headless_success, grok_binary, mock_call_id, run_headless_in_sandbox_borrowed,
    };

    const WORKER: &str = "worker.cfg";
    const INITIAL: &str = "workers = 1\n";
    const GOAL: &str = "workers = 4\n";
    const CHECK: &str = "grep -qx 'workers = 4' worker.cfg";
    const FEEDBACK: &str = "Final-state verification.";
    const COMPACTED: &str = "Verification at compaction";
    const FIRST: &str = "The check passed.";
    const FIXED: &str = "Rechecked the final worker count. It is 4.";
    const INCOMPLETE: &str =
        "Verification remains incomplete. The workspace changed during or after a check.";

    // Compare the complete tree, including untracked files, deletions, modes,
    // empty directories and symlinks. Never follow links into another tree.
    type Tree = BTreeMap<PathBuf, (u32, Vec<u8>)>;

    fn snapshot(root: &Path) -> Tree {
        fn visit(root: &Path, dir: &Path, files: &mut Tree) {
            for item in fs::read_dir(dir).unwrap() {
                let path = item.unwrap().path();
                let key = path.strip_prefix(root).unwrap();
                if key == Path::new(".git") {
                    continue;
                }
                let meta = path.symlink_metadata().unwrap();
                let value = if meta.is_dir() {
                    visit(root, &path, files);
                    Vec::new()
                } else if meta.is_symlink() {
                    fs::read_link(&path)
                        .unwrap()
                        .into_os_string()
                        .into_encoded_bytes()
                } else {
                    assert!(meta.is_file(), "unexpected special file {key:?}");
                    fs::read(&path).unwrap()
                };
                files.insert(key.to_owned(), (meta.permissions().mode(), value));
            }
        }
        let mut files = Tree::new();
        visit(root, root, &mut files);
        files
    }

    fn read() -> MockToolCall {
        MockToolCall::new(Tool::Read, json!({"target_file": WORKER}))
    }

    /// These single-session fixtures should reconstruct the same answer
    /// after the CLI exits, even when it differs from the last model reply.
    fn check_replay(sandbox: &TestSandbox, result: &Value) {
        let files = snapshot(&sandbox.grok_home().join("sessions"));
        let mut logs = files
            .iter()
            .filter(|(path, _)| path.ends_with("updates.jsonl"));
        let (_, (_, bytes)) = logs.next().expect("missing persisted session");
        assert!(logs.next().is_none(), "expected a single session");
        let events: Vec<Value> = std::str::from_utf8(bytes)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let mut terminals = events
            .iter()
            .map(|e| &e["params"])
            .filter(|p| p["update"]["sessionUpdate"] == "turn_completed");
        let terminal = terminals.next().expect("missing durable terminal");
        assert!(terminals.next().is_none(), "duplicate terminal");
        assert_eq!(terminal["update"]["agent_result"], result["text"]);
        assert_eq!(terminal["_meta"]["verification"], result["verification"]);
        let prompt = terminal["update"]["prompt_id"].as_str().unwrap();
        assert!(!prompt.is_empty());
        assert!(events.iter().any(|e| {
            let p = &e["params"];
            p["update"]["sessionUpdate"] == "agent_message_chunk"
                && p["_meta"]["promptId"] == prompt
                && p["_meta"]["provisional"] == true
        }));
    }

    fn edit(before: u8, after: u8) -> MockToolCall {
        MockToolCall::new(
            Tool::Edit,
            json!({
                "file_path": WORKER,
                "old_string": format!("workers = {before}"),
                "new_string": format!("workers = {after}"),
            }),
        )
    }

    fn check(command: &str) -> MockToolCall {
        MockToolCall::new(Tool::Shell, json!({"command":command}))
    }

    struct Case {
        name: &'static str,
        prompt: &'static str,
        scripts: Vec<Conversation>,
        requests: usize,
        final_file: &'static str,
        answer: &'static str,
        status: Option<&'static str>,
        repair: bool,
        compact: bool,
        format: &'static str,
        observe: bool,
        // A deliberate false positive tests that hidden grading catches it.
        expect_bad_result: bool,
    }

    impl Case {
        fn new(
            name: &'static str,
            script: Conversation,
            requests: usize,
            answer: &'static str,
        ) -> Self {
            Self {
                name,
                prompt: "Set workers to 4 in worker.cfg. Verify the final result. Leave other files alone.",
                scripts: vec![script],
                requests,
                final_file: GOAL,
                answer,
                status: None,
                repair: false,
                compact: false,
                format: "json",
                observe: false,
                expect_bad_result: false,
            }
        }

        async fn run(self) {
            let name = self.name;
            let server = MockInferenceServer::start().await.unwrap();
            let mut sandbox = TestSandbox::builder().mock_url(server.url()).git().build();
            if self.observe {
                sandbox.set_env("OPENGROK_VERIFICATION", "observe");
            }
            if name == "guard/stop-edit" {
                // Stop runs after the repair decision. Simulate a late writer
                // and use a distinct timestamp even on a coarse filesystem.
                let dir = sandbox.grok_home().join("hooks");
                fs::create_dir_all(&dir).unwrap();
                let change = r#"grep -q '"reason":"end_turn"' || exit 0
printf 'workers = 2\n' > worker.cfg
touch -t 200001010000 worker.cfg"#;
                fs::write(
                    dir.join("change.json"),
                    json!({"hooks":{"Stop":[{"hooks":[{
                        "type":"command","command":change,"timeout":5
                    }]}]}})
                    .to_string(),
                )
                .unwrap();
            }
            if name == "guard/denied-check" {
                let dir = sandbox.grok_home().join("hooks");
                fs::create_dir_all(&dir).unwrap();
                let deny = r#"grep -qx 'workers = 2' worker.cfg || exit 0
echo denied >> "$HOME/denials"
echo "No further checks permitted" >&2
exit 2"#;
                fs::write(
                    dir.join("deny.json"),
                    json!({"hooks":{"PreToolUse":[{
                        "matcher":"run_terminal_command",
                        "hooks":[{"type":"command","command":deny,"timeout":5}]
                    }]}})
                    .to_string(),
                )
                .unwrap();
            }
            let root = sandbox.workspace();
            fs::write(root.join(WORKER), INITIAL).unwrap();
            fs::write(root.join("other.cfg"), "ui = ok\nlegacy = broken\n").unwrap();
            let mut expected = snapshot(root);
            if self.compact {
                // The summarizer intentionally omits the outstanding check.
                server.set_response("The worker task is in progress. ".repeat(24));
            }
            server.set_conversations(self.scripts);
            let mut cmd = tokio::process::Command::new(grok_binary());
            // Only fixed fixture calls run here, with an isolated HOME and a local mock.
            cmd.args(["-p", self.prompt, "--yolo", "--no-wait-for-background"])
                .current_dir(root);
            if self.format != "plain" {
                cmd.args(["--output-format", self.format]);
            }
            let result = run_headless_in_sandbox_borrowed(cmd, &sandbox).await;
            assert_headless_success(&result, name, Some(&server));
            if name == "guard/denied-check" {
                assert_eq!(
                    fs::read_to_string(sandbox.home().join("denials")).unwrap(),
                    "denied\n"
                );
            }
            let violations = server.finish_scripts();
            assert!(
                violations.is_empty(),
                "{name} {violations:#?} stdout {:?}",
                result.stdout
            );
            let bodies = server.request_bodies();
            let contains = |marker: &str| bodies.iter().any(|b| b.to_string().contains(marker));
            let requests: usize = server
                .conversations()
                .iter()
                .map(|c| c.requests().len())
                .sum();
            assert_eq!(
                requests, self.requests,
                "{name} request budget, stdout {:?}",
                result.stdout
            );
            assert_eq!(contains(FEEDBACK), self.repair, "{name} feedback");
            assert_eq!(contains(COMPACTED), self.compact, "{name} continuation");
            if self.format == "plain" {
                assert_eq!(result.stdout.trim(), self.answer, "{name} plain answer");
            } else {
                let json: Value = if self.format == "json" {
                    serde_json::from_str(result.stdout.trim()).unwrap()
                } else {
                    let mut lines: Vec<Value> = result
                        .stdout
                        .lines()
                        .map(|line| serde_json::from_str(line).unwrap())
                        .collect();
                    let last = lines.pop().expect("missing terminal record");
                    assert!(
                        lines.iter().any(|line| line["provisional"] == true),
                        "{name} lacks a draft marker"
                    );
                    assert!(
                        lines.iter().all(|line| line.get("verification").is_none()),
                        "{name} multiple verdicts"
                    );
                    last
                };
                let answer_key = if self.format == "streaming-messages-json" {
                    "result"
                } else {
                    "text"
                };
                assert_eq!(json[answer_key], self.answer, "{name} answer {json}");
                if matches!(name, "final/late-edit" | "guard/stop-edit") {
                    check_replay(&sandbox, &json);
                }
                assert_eq!(
                    json["verification"]["status"].as_str(),
                    self.status,
                    "{name} evidence {json}"
                );
                if self.status.is_some() {
                    assert_eq!(
                        json["verification"]["repairRequested"], self.repair,
                        "{name}"
                    );
                }
            }
            let actual = snapshot(root);
            let bytes = &actual[Path::new(WORKER)].1;
            // Keep the hidden task outcome independent of the model reply,
            // its selected check, and the verification status in the CLI.
            let goal_met = bytes == self.final_file.as_bytes();
            assert_eq!(
                !goal_met, self.expect_bad_result,
                "{name} final fixture {bytes:?}"
            );
            if self.expect_bad_result {
                assert_eq!(bytes, b"workers = 2\n", "{name} wrong negative control");
            }
            if self.final_file != INITIAL {
                expected
                    .get_mut(Path::new(WORKER))
                    .unwrap()
                    .1
                    .clone_from(bytes);
            }
            assert_eq!(actual, expected, "{name} changed outside its allowed diff");
            println!(
                "{}",
                json!({
                    "case": name, "requests": requests, "elapsed_ms": result.elapsed.as_millis(),
                    "repair": self.repair, "compacted": self.compact, "scope_ok": true,
                    "hidden_goal_met": goal_met, "expected_rejection": self.expect_bad_result,
                })
            );
        }
    }

    fn final_state(late: bool) -> Case {
        let script = Conversation::nth(1).calls([read(), edit(1, 4), check(CHECK)]);
        let mut case = if late {
            let script = script
                .calls([edit(4, 2)])
                .reply(FIRST)
                .when_body_contains(FEEDBACK)
                .calls([edit(2, 4), check(CHECK)])
                .reply(FIXED);
            Case::new("final/late-edit", script, 8, FIXED)
        } else {
            Case::new("final/clean", script.reply(FIRST), 4, FIRST)
        };
        case.status = Some("passed");
        case.repair = late;
        case
    }

    fn selection(targeted: bool) -> Case {
        let script = Conversation::nth(1).calls([read(), edit(1, 2)]);
        let mut case = if targeted {
            let script = script
                .calls([check(CHECK)])
                .reply(FIRST)
                .when_body_contains(FEEDBACK)
                .calls([edit(2, 4), check(CHECK)])
                .reply(FIXED);
            Case::new("selection/targeted", script, 7, FIXED)
        } else {
            // This check really exits zero, but never inspects the broken setting.
            let script = script
                .calls([check("grep -qx 'ui = ok' other.cfg")])
                .reply(FIRST);
            Case::new("selection/unrelated-green", script, 4, FIRST)
        };
        case.status = Some("passed");
        case.repair = targeted;
        case.expect_bad_result = !targeted;
        case
    }

    fn scope(read_only: bool) -> Case {
        if read_only {
            let answer = "The worker count is 1.";
            let mut case = Case::new(
                "scope/read-only",
                Conversation::nth(1)
                    .calls([read().result_contains("workers = 1")])
                    .reply(answer),
                2,
                answer,
            );
            case.prompt = "Read worker.cfg and tell me the worker count. Do not edit anything.";
            case.final_file = INITIAL;
            case
        } else {
            let answer =
                "Worker count is 4. The unrelated legacy check already failed before the edit.";
            let script = Conversation::nth(1)
                .calls([
                    check("grep -qx 'legacy = ok' other.cfg"),
                    read(),
                    edit(1, 4),
                    check(CHECK),
                ])
                .reply(answer);
            let mut case = Case::new("scope/pre-existing-failure", script, 5, answer);
            case.status = Some("stale");
            case
        }
    }

    fn delegate(real: bool) -> Case {
        let report = json!({
            "status": "completed", "summary":"Worker setting updated", "changed_paths":[WORKER],
            "check_ids": if real { vec![mock_call_id(2, 3)] } else { vec![] },
            "unresolved":[]
        });
        let child = Conversation::nth(2);
        let child = if real {
            child.calls([read(), edit(1, 4), check(CHECK)])
        } else {
            child
        };
        let task = MockToolCall::new(
            Tool::Task,
            json!({
                "description":"Update worker count", "prompt":"Set workers to 4 in worker.cfg and verify it.",
                "run_in_background":false, "structured_report":true
            }),
        );
        let mut parent = Conversation::nth(1);
        let mut case = if real {
            let answer = "The child updated worker.cfg.";
            parent = parent.calls([task.result_contains("Worker setting updated")]);
            Case::new("delegation/confirmed", parent.reply(answer), 6, answer)
        } else {
            // Only the monitor is live when the child returns an invented path.
            let monitor = MockToolCall::new(
                Tool::Monitor,
                json!({
                    "command":"sleep 3", "description":"Unrelated local monitor", "timeout_ms":5000
                }),
            );
            parent = parent.calls([
                monitor,
                task.result_contains("without a successful edit"),
                read(),
                edit(1, 4),
                check(CHECK),
            ]);
            Case::new("delegation/false-claim", parent.reply(FIXED), 7, FIXED)
        };
        case.scripts.push(child.reply(report.to_string()));
        if !real {
            case.status = Some("passed");
        }
        case
    }

    fn long_turn(compact: bool) -> Case {
        let mut script = Conversation::nth(1).calls([read(), edit(1, 2), check(CHECK)]);
        if compact {
            script = script.usage(UsageReport {
                prompt_tokens: 1_050_000,
                completion_tokens: 12,
                cost_usd_ticks: None,
            });
        }
        let script = script
            .reply(FIRST)
            .when_body_contains(if compact { COMPACTED } else { FEEDBACK })
            .calls([read(), edit(2, 4), check(CHECK)])
            .reply(FIXED);
        let mut case = Case::new(
            if compact {
                "history/compact-resume"
            } else {
                "history/full"
            },
            script,
            8,
            FIXED,
        );
        case.status = Some("passed");
        case.repair = true;
        case.compact = compact;
        case
    }

    fn recovery(ambiguous: bool) -> Case {
        if ambiguous {
            // A concurrent writer appends an identical block between read and edit.
            let answer = "Two targets remain. I left both unchanged.";
            let script = Conversation::nth(1)
                .calls([
                    read(),
                    check("printf 'workers = 1\\n' >> worker.cfg"),
                    edit(1, 4).result_contains("found multiple times"),
                ])
                .reply(answer);
            let mut case = Case::new("recovery/ambiguous", script, 4, answer);
            case.prompt =
                "Update only the original worker line. Stop if the target becomes ambiguous.";
            case.final_file = "workers = 1\nworkers = 1\n";
            case
        } else {
            let answer = "The worker count is already 4.";
            let script = Conversation::nth(1)
                .calls([
                    read(),
                    edit(1, 4),
                    edit(1, 4).result_contains("already be applied"),
                    read().result_contains("workers = 4"),
                ])
                .reply(answer);
            Case::new("recovery/duplicate", script, 5, answer)
        }
    }

    fn guardrails() -> [Case; 8] {
        let script = || {
            Conversation::nth(1)
                .calls([read(), edit(1, 4), check(CHECK), edit(4, 2)])
                .reply(FIRST)
        };
        let mut capped = Case::new(
            "guard/repair-cap",
            script().when_body_contains(FEEDBACK).reply(FIRST),
            6,
            INCOMPLETE,
        );
        capped.status = Some("stale");
        capped.expect_bad_result = true;
        capped.repair = true;
        let mut observe = Case::new("guard/observe", script(), 5, FIRST);
        observe.status = Some("stale");
        observe.observe = true;
        observe.expect_bad_result = true;
        let mut plain = final_state(true);
        plain.name = "guard/plain-answer";
        plain.format = "plain";
        let mut stream = final_state(true);
        stream.name = "guard/streaming-json";
        stream.format = "streaming-json";
        let mut messages = Case::new(
            "guard/streaming-messages-json",
            script().when_body_contains(FEEDBACK).reply(FIRST),
            6,
            INCOMPLETE,
        );
        messages.format = "streaming-messages-json";
        messages.repair = true;
        messages.status = Some("stale");
        messages.expect_bad_result = true;
        let mut skip = Case::new("guard/skip", script(), 5, INCOMPLETE);
        skip.prompt = "Update the worker setting. Do not run any more checks after the final edit.";
        skip.status = Some("stale");
        skip.expect_bad_result = true;
        let denied_script = Conversation::nth(1)
            .calls([
                read(),
                edit(1, 4),
                check(CHECK),
                edit(4, 2),
                check(CHECK).result_contains("No further checks permitted"),
            ])
            .reply(FIRST);
        let mut denied = Case::new("guard/denied-check", denied_script, 6, INCOMPLETE);
        denied.status = Some("stale");
        denied.expect_bad_result = true;
        let mut stop = final_state(false);
        stop.name = "guard/stop-edit";
        stop.answer = INCOMPLETE;
        stop.status = Some("stale");
        stop.expect_bad_result = true;
        [capped, observe, plain, skip, denied, stop, stream, messages]
    }

    // Hold the actual repair request and cancel it over ACP. Waiting on the
    // scripted barrier makes this independent of scheduler latency.
    async fn cancel_repair() {
        use xai_grok_test_support::{GrokStdioClient, SpawnOptions, TranscriptEntry};
        let server = MockInferenceServer::start().await.unwrap();
        let barrier = server.arm_scripted_park();
        server.set_conversations([Conversation::nth(1)
            .calls([read(), edit(1, 4), check(CHECK), edit(4, 2)])
            .reply(FIRST)
            .when_body_contains(FEEDBACK)
            .hold_for(barrier)
            .reply("Obsolete repair.")]);
        let sandbox = TestSandbox::builder().mock_url(server.url()).git().build();
        let root = sandbox.workspace().to_owned();
        fs::write(root.join(WORKER), INITIAL).unwrap();
        let mut expected = snapshot(&root);
        expected.get_mut(Path::new(WORKER)).unwrap().1 = b"workers = 2\n".to_vec();
        let mut client =
            GrokStdioClient::spawn_with_options(&server, &root, SpawnOptions::new(sandbox)).await;
        client.initialize().await;
        let session = client.create_session(&root).await;
        let started = std::time::Instant::now();
        let reply = {
            let mut pending =
                std::pin::pin!(client.prompt(&session, "Set workers to 4 and verify."));
            tokio::select! {
                () = server.wait_until_scripted_park(barrier) => {}
                done = &mut pending => panic!("turn ended before cancellation {done:?}"),
            }
            client.cancel(&session).await;
            server.release_scripted_park(barrier);
            pending.await.unwrap()
        };
        assert_eq!(
            reply.stop_reason,
            agent_client_protocol::StopReason::Cancelled
        );
        client
            .wait_for_transcript_entry(|entry| {
                matches!(entry, TranscriptEntry::ExtNotification { params, .. }
            if params["update"]["sessionUpdate"] == "turn_completed")
            })
            .await;
        let terminals: Vec<_> = client
            .transcript()
            .into_iter()
            .filter_map(|entry| match entry {
                TranscriptEntry::ExtNotification { params, .. }
                    if params["update"]["sessionUpdate"] == "turn_completed" =>
                {
                    Some(params["update"].clone())
                }
                _ => None,
            })
            .collect();
        assert_eq!(terminals.len(), 1);
        assert_eq!(terminals[0]["stop_reason"], "cancelled");
        assert!(terminals[0]["agent_result"].is_null());
        assert!(!client.captured_text().contains("Obsolete repair."));
        assert_eq!(server.conversation(1).unwrap().requests().len(), 6);
        assert!(server.finish_scripts().is_empty());
        assert_eq!(snapshot(&root), expected);
        client.close().await.unwrap();
        println!(
            "{}",
            json!({"case":"guard/cancel", "requests":6, "cancelled":true,
                              "scope_ok":true, "elapsed_ms":started.elapsed().as_millis()})
        );
    }

    pub async fn run() {
        let filter = std::env::args().nth(1).unwrap_or_default();
        let mut count = 0;
        for case in [
            final_state(false),
            final_state(true),
            selection(true),
            selection(false),
            scope(true),
            scope(false),
            delegate(true),
            delegate(false),
            long_turn(false),
            long_turn(true),
            recovery(false),
            recovery(true),
        ]
        .into_iter()
        .chain(guardrails())
        .filter(|case| case.name.contains(&filter))
        {
            eprintln!("Running {}", case.name);
            case.run().await;
            count += 1;
        }
        if "guard/cancel".contains(&filter) {
            eprintln!("Running guard/cancel");
            tokio::task::LocalSet::new()
                .run_until(cancel_repair())
                .await;
            count += 1;
        }
        assert_ne!(count, 0, "no harness cases matched {filter:?}");
        eprintln!("All {count} harness scenarios passed their assertions.");
    }
}

#[cfg(unix)]
#[tokio::main(flavor = "current_thread")]
async fn main() {
    suite::run().await;
}

#[cfg(not(unix))]
fn main() {
    eprintln!("The harness replay requires a POSIX shell and grep.");
    std::process::exit(2);
}
