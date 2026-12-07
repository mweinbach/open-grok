use super::*;
use xai_grok_session_search::build_session_doc;

#[tokio::test]
async fn index_document_uses_the_display_title_and_hashes_the_extracted_text() {
    let tmp = tempfile::tempdir().unwrap();
    let store = JsonlStorageAdapter::with_root(tmp.path().to_owned());
    let info = Info {
        id: acp::SessionId::new("s1"),
        cwd: "/ws".into(),
    };
    let mut summary = store
        .init_session(&info, acp::ModelId::new("test"))
        .await
        .unwrap();
    summary.session_summary = "session summary".into();
    summary.generated_title = Some("Generated Title".to_string());
    let session = indexable(summary.clone(), None);
    assert_eq!(session.title, "Generated Title");
    assert_eq!(session.updated_at_unix, summary.updated_at.timestamp());

    summary.generated_title = Some(String::new());
    let session = indexable(summary, None);
    assert_eq!(session.title, "session summary");
    let doc = build_session_doc(&session, "café".into());
    assert_eq!(
        doc.content_hash,
        blake3::hash("session summary\0café".as_bytes())
            .to_hex()
            .to_string()
    );
}

#[tokio::test]
async fn source_loads_the_same_transcript_as_enumeration_and_recognizes_deletion() {
    let tmp = tempfile::tempdir().unwrap();
    let store = JsonlStorageAdapter::with_root(tmp.path().to_owned());
    let source = open_source(tmp.path().to_owned());
    let info = Info {
        id: acp::SessionId::new("s1"),
        cwd: "/ws".into(),
    };
    store
        .init_session(&info, acp::ModelId::new("test"))
        .await
        .unwrap();
    let listed = source.list_sessions().await.unwrap().pop().unwrap();
    let loaded = source.load_session("s1", "/ws").await.unwrap().unwrap();
    assert_eq!(loaded.updates_path, store.updates_file_path(&info));
    assert_eq!(loaded.updates_path, listed.updates_path);
    assert_eq!(loaded.session_id, listed.session_id);
    assert_eq!(loaded.cwd, listed.cwd);
    store.delete_session(&info).await.unwrap();
    assert!(source.load_session("s1", "/ws").await.unwrap().is_none());
}

async fn bootstrap(root: &Path) -> SearchIndexStatus {
    let manager = SearchIndexManager::start_bounded(
        open_source,
        collect_all_indexable_content_bounded,
        || true,
    );
    manager.bootstrap_once(root.to_owned());
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while manager.status().bootstrapping {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("bootstrap timed out");
    manager.status()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bounded_bootstrap_indexes_and_prunes_multiple_batches() {
    use super::super::search_fts::{SessionDoc, SessionSearchIndex};

    let tmp = tempfile::TempDir::new().unwrap();
    let root = tmp.path().to_path_buf();
    let storage = JsonlStorageAdapter::with_root(root.clone());
    const SMALL: usize = 10;
    for i in 0..SMALL + 2 {
        let info = Info {
            id: acp::SessionId::new(format!("session-{i}")),
            cwd: "/ws".to_string(),
        };
        storage
            .init_session(&info, acp::ModelId::new("test"))
            .await
            .unwrap();
        let path = storage.updates_file_path(&info).unwrap();
        if i < SMALL {
            let update = serde_json::json!({
                "method": "session/update",
                "params": {
                    "sessionId": format!("session-{i}"),
                    "update": {
                        "sessionUpdate": "user_message_chunk",
                        "content": { "type": "text", "text": format!("prompt {i}") },
                    },
                },
            });
            std::fs::write(path, format!("{update}\n")).unwrap();
        } else if i == SMALL {
            // A sparse file over the 30 MiB on-disk limit.
            std::fs::File::create(path)
                .unwrap()
                .set_len(31 * 1024 * 1024)
                .unwrap();
        } else {
            // A tiny gzip on disk with more than 30 MiB of decoded data.
            // The index must retain the previously extracted full-text row.
            use flate2::{Compression, write::GzEncoder};
            use std::io::Write;
            let mut gz = GzEncoder::new(std::fs::File::create(path).unwrap(), Compression::fast());
            let chunk = [b'x'; 8192];
            for _ in 0..(31 * 1024 * 1024 / chunk.len()) {
                gz.write_all(&chunk).unwrap();
            }
            gz.finish().unwrap();
        }
    }
    let db_path = root.join("sessions/session_search.sqlite");
    let retained = SessionDoc {
        session_id: format!("session-{}", SMALL + 1),
        cwd: "/ws".into(),
        updated_at_unix: 0,
        title: "retained".into(),
        content: "previous full content".into(),
        content_hash: "retained-hash".into(),
    };
    let stale = SessionDoc {
        session_id: "stale".into(),
        ..retained.clone()
    };
    let index = SessionSearchIndex::open_or_create(&db_path).unwrap();
    index.upsert_doc(&retained).unwrap();
    index.upsert_doc(&stale).unwrap();
    drop(index);

    let sessions = open_source(root.clone()).list_sessions().await.unwrap();
    let progress = bootstrap(&root).await;
    assert_eq!(progress.total, (SMALL + 2) as u64);
    assert_eq!(progress.indexed, SMALL as u64);
    assert_eq!(progress.skipped, 2);
    let index = SessionSearchIndex::open_or_create(&db_path).unwrap();
    assert_eq!(index.get_content_hash("stale").unwrap(), None);
    for session in &sessions {
        let id = &session.session_id;
        let expected = if id == &retained.session_id {
            retained.content_hash.clone()
        } else if id == &format!("session-{SMALL}") {
            build_session_doc(session, String::new()).content_hash
        } else {
            let i: usize = id.strip_prefix("session-").unwrap().parse().unwrap();
            build_session_doc(session, format!("prompt {i}\n\n\n\n")).content_hash
        };
        assert_eq!(index.get_content_hash(id).unwrap(), Some(expected), "{id}");
    }
    drop(index);
    let second = bootstrap(&root).await;
    assert_eq!(second.indexed, SMALL as u64);
    assert_eq!(second.unchanged, SMALL as u64);
    assert_eq!(second.skipped, 2);
}
