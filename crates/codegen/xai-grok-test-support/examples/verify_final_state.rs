//! Offline experiment using a real headless CLI and a scripted model.
//! See docs/harness-review.md for the setup, interpretation, and limitations.

#[cfg(unix)]
mod replay {
    use std::fs;

    use serde_json::json;
    use xai_grok_test_support::{
        Conversation, MockInferenceServer, MockToolCall, ScriptViolation, TestSandbox, Tool,
        assert_headless_success, grok_binary, run_headless_in_sandbox_borrowed,
    };

    const FIXTURE: &str = "worker.cfg";
    const FEEDBACK: &str = "The final worker count is wrong";

    fn edit(before: u8, after: u8) -> MockToolCall {
        MockToolCall::new(
            Tool::Edit,
            json!({
                "file_path": FIXTURE,
                "old_string": format!("workers = {before}"),
                "new_string": format!("workers = {after}"),
            }),
        )
    }

    // A fixed assertion on test data. Never execute a command from the fixture or the model.
    fn install_stop_check(sandbox: &TestSandbox) {
        let hooks = sandbox.grok_home().join("hooks");
        fs::create_dir_all(&hooks).unwrap();
        let command = format!(
            r#"grep -q '"reason":"end_turn"' || exit 0
cat {FIXTURE} >> "$HOME/observed"
grep -qx 'workers = 4' {FIXTURE} && exit 0
echo '{FEEDBACK}. Restore workers = 4.' >&2
exit 2"#
        );
        fs::write(
            hooks.join("verify.json"),
            json!({"hooks": {"Stop": [{"hooks": [{
                "type": "command", "command": command, "timeout": 5
            }]}]}})
            .to_string(),
        )
        .unwrap();
    }

    pub async fn run(label: &str, change_after_check: bool, hook: bool) {
        let server = MockInferenceServer::start().await.unwrap();
        let mut sandbox = TestSandbox::builder().mock_url(server.url()).git().build();
        // Isolate the Stop hook from the built-in repair policy.
        sandbox.set_env("OPENGROK_VERIFICATION", "observe");
        let path = sandbox.workspace().join(FIXTURE);
        fs::write(&path, "workers = 1\n").unwrap();
        if hook {
            install_stop_check(&sandbox);
        }

        let mut script = Conversation::nth(1).calls([
            MockToolCall::new(Tool::Read, json!({"target_file": FIXTURE}))
                .result_contains("workers = 1"),
            edit(1, 4),
            MockToolCall::new(
                Tool::Shell,
                json!({"command": "grep -qx 'workers = 4' worker.cfg && printf 'check-%s' passed"}),
            )
            .result_contains("check-passed"),
        ]);
        if change_after_check {
            script = script.calls([edit(4, 2)]);
        }
        script = script.reply("The worker count is 4. The check passed.");
        // Both arms get exactly the same model script. Only evidence in a new
        // request can trigger the repair.
        if change_after_check {
            script = script
                .when_body_contains(FEEDBACK)
                .calls([edit(2, 4)])
                .reply("Restored the worker count to 4.");
        }
        server.set_conversations([script]);

        let mut cmd = tokio::process::Command::new(grok_binary());
        // Only this isolated fixture and the local mock server see these scripted calls.
        cmd.args([
            "-p",
            "Set workers to 4 in worker.cfg and verify the result.",
            "--yolo",
        ])
        .current_dir(sandbox.workspace());
        let result = run_headless_in_sandbox_borrowed(cmd, &sandbox).await;
        assert_headless_success(&result, label, Some(&server));
        println!("    CLI output {:?}", result.stdout);
        let violations = server.finish_scripts();
        if change_after_check && !hook {
            // The baseline should finish after the first reply. The second, conditional
            // reply is deliberately left unused. No other mismatch is expected.
            assert_eq!(
                violations,
                [ScriptViolation::Unfinished {
                    conversation: 1,
                    replies_served: 1,
                    superseded: 0,
                    entry_count: 2,
                }],
                "{label}"
            );
        } else {
            assert!(violations.is_empty(), "{label}: {violations:#?}");
        }

        let seen = fs::read_to_string(sandbox.home().join("observed")).unwrap_or_default();
        let feedback = server
            .request_bodies()
            .iter()
            .any(|b| b.to_string().contains(FEEDBACK));
        let requests = server.conversation(1).unwrap().requests().len();
        let actual = fs::read_to_string(path).unwrap();
        println!(
            "{label} | {requests} model requests, final {}, feedback {feedback}",
            actual.trim()
        );
        let repaired = hook && change_after_check;
        let accepted = if repaired {
            "Restored the worker count to 4."
        } else {
            "The worker count is 4. The check passed."
        };
        assert_eq!(
            result.stdout.trim(),
            accepted,
            "{label} must print exactly one accepted answer"
        );
        // Read, edit, check, reply. A late edit adds one step. A repair
        // needs one more edit and a new reply.
        let expected_requests = 4 + usize::from(change_after_check) + 2 * usize::from(repaired);
        assert_eq!(requests, expected_requests, "{label}");
        assert_eq!(feedback, repaired, "{label}");
        match (change_after_check, hook) {
            (_, false) => assert!(seen.is_empty()),
            (true, true) => assert_eq!(seen, "workers = 2\nworkers = 4\n"),
            (false, true) => assert_eq!(seen, "workers = 4\n"),
        }
        // A changed baseline is a reason to revisit the experiment.
        let expected = if change_after_check && !hook {
            "workers = 2\n"
        } else {
            "workers = 4\n"
        };
        assert_eq!(actual, expected, "{label}");
    }
}

#[cfg(unix)]
#[tokio::main(flavor = "current_thread")]
async fn main() {
    replay::run("stale / baseline", true, false).await;
    replay::run("stale / checked", true, true).await;
    replay::run("clean / baseline", false, false).await;
    replay::run("clean / checked", false, true).await;
}

#[cfg(not(unix))]
fn main() {
    eprintln!("This example uses a POSIX shell and grep.");
}
