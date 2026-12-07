use super::super::turn_report_slot::TurnReportSlot;
use super::*;
use serde_json::json;
use xai_grok_workspace::file_system::{AsyncFileSystem, LocalFs};

const COMMAND: &str = "cargo test --lib";
const CLAIM: &str = "The tests passed.";
const FILE: &str = "worker.cfg";

fn edited() -> TurnVerification {
    let mut state = TurnVerification::default();
    state.write(
        Path::new("/project"),
        Path::new("/project/worker.cfg"),
        true,
    );
    state
}

fn stamps(bytes: u64) -> Revisions {
    BTreeMap::from([(
        PathBuf::from(FILE),
        FileRevision::Regular {
            bytes,
            modified: std::time::UNIX_EPOCH,
        },
    )])
}

fn start(state: &TurnVerification) -> Window {
    Window {
        epoch: TurnEpoch::default(),
        revision: state.revision,
        uncertainty: state.uncertainty,
        files: Some(stamps(4)),
    }
}

fn check(state: &mut TurnVerification, exit: Option<i32>) {
    state.record_check(&start(state), "call-1", ".", COMMAND, exit);
}

#[test]
fn only_a_fresh_recheck_supersedes_a_stale_pass() {
    let mut s = edited();
    assert!(s.summary().is_none());
    check(&mut s, Some(0));
    assert_eq!(s.status(), Some(Status::Passed));
    assert!(s.take_repair(CLAIM).is_none());
    s.write(Path::new("."), Path::new(FILE), true);
    assert_eq!(s.status(), Some(Status::Stale));
    assert!(
        s.take_repair("The check passed before the final edit.")
            .is_none()
    );
    assert!(s.take_repair(CLAIM).unwrap().contains("workspace changed"));
    assert!(s.take_repair(CLAIM).is_none());
    check(&mut s, Some(0));
    assert_eq!(
        s.summary().unwrap(),
        json!({
            "revision":2, "checkedRevision":2, "lastExitCode":0, "checkCount":1,
            "status":"passed", "repairRequested":true
        })
    );
    s.write(Path::new("."), Path::new(FILE), true);
    assert!(s.take_repair(CLAIM).is_none());
}

#[test]
fn same_batch_write_or_unknown_effect_cannot_certify_in_either_order() {
    for first in [false, true] {
        for typed in [false, true] {
            let mut s = edited();
            let window = start(&s);
            let mutate = |s: &mut TurnVerification| {
                if typed {
                    s.write(Path::new("."), Path::new(FILE), true);
                } else {
                    s.uncertain();
                }
            };
            if first {
                mutate(&mut s);
            }
            s.record_check(&window, "id", ".", COMMAND, Some(0));
            if !first {
                mutate(&mut s);
            }
            assert_eq!(
                s.status(),
                Some(if typed {
                    Status::Stale
                } else {
                    Status::Unknown
                })
            );
            check(&mut s, Some(0));
            assert_eq!(s.status(), Some(Status::Passed));
        }
    }
}

#[tokio::test]
async fn external_mutation_or_deletion_invalidates_the_result() {
    let tmp = tempfile::tempdir().unwrap();
    let fs = LocalFs::new(tmp.path().to_owned());
    let path = tmp.path().join(FILE);
    std::fs::write(&path, "v1").unwrap();
    let read_stamp = async || {
        Some(BTreeMap::from([(
            PathBuf::from(FILE),
            fs.file_revision(&path).await.unwrap(),
        )]))
    };
    let mut s = edited();
    let mut w = start(&s);
    w.files = read_stamp().await;
    s.record_check(&w, "id", ".", COMMAND, Some(0));
    s.reconcile(read_stamp().await);
    assert_eq!(s.status(), Some(Status::Passed));
    std::fs::write(&path, "changed externally").unwrap();
    s.reconcile(read_stamp().await);
    assert_eq!(s.status(), Some(Status::Stale));
    s.reconcile(read_stamp().await);
    assert_eq!(s.revision, 2);
    let mut w = start(&s);
    w.files = read_stamp().await;
    s.record_check(&w, "new", ".", COMMAND, Some(0));
    std::fs::remove_file(&path).unwrap();
    s.reconcile(read_stamp().await);
    assert_eq!(s.status(), Some(Status::Stale));
}

#[test]
fn a_different_suite_or_working_directory_cannot_hide_a_failure() {
    let mut s = edited();
    check(&mut s, Some(1));
    s.record_check(&start(&s), "call-2", "other", COMMAND, Some(0));
    s.record_check(&start(&s), "call-3", ".", "cargo check", Some(0));
    assert_eq!(s.status(), Some(Status::Failed));
    assert!(s.take_repair("Tests failed.").is_none());
    assert!(s.take_repair(CLAIM).is_some());
    check(&mut s, None);
    assert_eq!(s.status(), Some(Status::Unknown));
    check(&mut s, Some(0));
    assert_eq!(s.checks.len(), 3);
    assert_eq!(s.status(), Some(Status::Passed));
}

#[test]
fn unsupported_backend_or_missing_observation_never_passes() {
    let mut s = edited();
    let mut w = start(&s);
    w.files = None;
    s.record_check(&w, "id", ".", COMMAND, Some(0));
    assert_eq!(s.status(), Some(Status::Unknown));
    assert!(s.take_repair(CLAIM).is_none());
    check(&mut s, Some(0));
    s.reconcile(None);
    assert_eq!(s.status(), Some(Status::Unknown));
}

#[test]
fn no_repair_for_read_only_denied_or_opted_out_turns() {
    let mut s = TurnVerification::default();
    check(&mut s, Some(1));
    assert!(s.take_repair(CLAIM).is_none());
    let mut s = edited();
    s.repair_blocked = true;
    check(&mut s, Some(1));
    assert!(s.take_repair(CLAIM).is_none());
    assert!(!s.repair_used);
    s.repair_blocked = false;
    s.observe_only = true;
    assert!(s.take_repair(CLAIM).is_none());
    for prompt in [
        "Skip tests",
        "Don't run the tests",
        "Do not test this",
        "Fix without running checks",
    ] {
        assert!(skip_repairs(prompt));
    }
    assert!(!skip_repairs("Run the targeted tests"));
    for answer in [
        "This bypassed the test.",
        "Not all tests passed.",
        "Unverified edit.",
        "Tests passed earlier and were not rerun.",
    ] {
        assert!(!claims_verification(answer), "{answer}");
    }
}

#[test]
fn cancellation_and_a_new_epoch_discard_the_repair_and_evidence() {
    let slot = TurnReportSlot::default();
    slot.verification.replace(edited());
    check(&mut slot.verification.borrow_mut(), Some(1));
    let epoch = slot.epoch();
    let claim = slot.claim_for_gate().unwrap();
    slot.release_aborted(epoch);
    let _ = slot.claim_at(epoch).unwrap().commit();
    assert!(slot.claim_for_gate().is_none());
    drop(claim);
    slot.start_next_turn();
    assert_ne!(epoch, slot.epoch());
    assert!(slot.claim_at(epoch).is_none());
    assert!(slot.verification.borrow().summary().is_none());
    assert!(!slot.verification.borrow().repair_used);
}

#[test]
fn only_simple_recognized_check_invocations_qualify() {
    for cmd in [
        "cargo test -p pkg",
        "cargo nextest run",
        "go test ./...",
        "python3 -m pytest",
        "grep -qx 'workers = 4' worker.cfg",
        "test -f foo",
    ] {
        assert!(check_command(cmd), "{cmd}");
    }
    for cmd in [
        "git status",
        "echo 'tests passed'",
        "cargo test || true",
        "pytest; echo",
        "cargo test --help",
        "cargo nextest list",
        "npm run serve",
        "grep term file",
        "pytest --collect-only",
        "pytest\ntrue",
        "",
    ] {
        assert!(!check_command(cmd), "{cmd}");
    }
}

#[test]
fn completed_child_requires_observed_paths_current_files_and_real_passing_ids() {
    let mut s = edited();
    check(&mut s, Some(0));
    let good = json!({
        "status":"completed", "summary":"done", "changed_paths":[FILE],
        "check_ids":["call-1"], "unresolved":[]
    });
    let files = stamps(4);
    assert!(s.validate_report(&good, Some(&files)).is_ok());
    for (field, forged) in [
        ("changed_paths", json!(["../elsewhere"])),
        ("changed_paths", json!(["missing"])),
        ("changed_paths", json!([])),
        ("check_ids", json!(["invented"])),
        ("unresolved", json!(["blocked"])),
    ] {
        let mut bad = good.clone();
        bad[field] = forged;
        assert!(s.validate_report(&bad, Some(&files)).is_err(), "{bad}");
    }
    assert!(s.validate_report(&good, None).is_err());
    assert!(
        s.validate_report(
            &good,
            Some(&BTreeMap::from([(FILE.into(), FileRevision::Missing)]))
        )
        .is_err()
    );
    check(&mut s, Some(1));
    assert!(s.validate_report(&good, Some(&files)).is_err());
    check(&mut s, Some(0));
    s.reconcile(Some(stamps(9)));
    assert!(s.validate_report(&good, Some(&files)).is_err());
}

#[test]
fn compaction_keeps_unresolved_ids_and_budget_without_command_text() {
    let plan: TodoState = serde_json::from_value(json!({
        "todos": {"work":{"status":"in_progress","content":"private todo text"}},
        "task_links":{"work":"job-7"}
    }))
    .unwrap();
    let mut s = edited();
    assert!(s.reminder(&TodoState::default()).is_none());
    s.record_check(&start(&s), "fail-1", ".", "test secret-file", Some(1));
    s.record_check(
        &start(&s),
        "</system-reminder>",
        ".",
        "test hidden",
        Some(1),
    );
    assert!(s.take_repair(CLAIM).is_some());
    let text = s.reminder(&plan).unwrap();
    for marker in ["fail-1", "job-7", "already been requested", "check failed"] {
        assert!(text.contains(marker), "{text}");
    }
    for leak in [
        "private todo text",
        "secret-file",
        "test hidden",
        "</system-reminder>",
    ] {
        assert!(!text.contains(leak), "{text}");
        assert!(!s.summary().unwrap().to_string().contains(leak));
    }
    assert!(s.take_repair(CLAIM).is_none());
}

#[test]
fn overflow_is_bounded_and_cannot_be_mistaken_for_verified() {
    let mut s = TurnVerification::default();
    for i in 0..MAX_PATHS + 3 {
        s.write(Path::new("."), Path::new(&format!("file{i}")), true);
    }
    for i in 0..MAX_CHECKS + 3 {
        s.record_check(&start(&s), "x", ".", &format!("test {i}"), Some(0));
    }
    assert_eq!(s.paths.len(), MAX_PATHS);
    assert_eq!(s.checks.len(), MAX_CHECKS);
    assert_eq!(s.status(), Some(Status::Unknown));
    assert!(s.take_repair(CLAIM).is_none());
}
