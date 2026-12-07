//! Bind the shared session search index to the shell's JSONL store.
//! Transcript decoding and the process-wide configuration gate stay here.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use agent_client_protocol as acp;
pub(crate) use xai_grok_session_search::evict_session;
use xai_grok_session_search::{IndexableSession, SessionSource};
pub use xai_grok_session_search::{
    SearchIndexManager, SearchIndexStatus, SessionSearchRequest, SessionSearchResponse,
};

use super::search_content::collect_all_indexable_content_bounded;
use super::search_gate::is_index_enabled;
use super::{JsonlStorageAdapter, StorageAdapter};
use crate::session::info::Info;
use crate::session::persistence::Summary;

struct JsonlSource(JsonlStorageAdapter);

fn open_source(root: PathBuf) -> Box<dyn SessionSource> {
    Box::new(JsonlSource(JsonlStorageAdapter::with_root(root)))
}

fn indexable(summary: Summary, updates_path: Option<PathBuf>) -> IndexableSession {
    IndexableSession {
        title: summary.display_title().to_owned(),
        session_id: summary.info.id.to_string(),
        cwd: summary.info.cwd,
        updated_at_unix: summary.updated_at.timestamp(),
        updates_path,
    }
}

#[async_trait::async_trait]
impl SessionSource for JsonlSource {
    async fn list_sessions(&self) -> io::Result<Vec<IndexableSession>> {
        Ok(self
            .0
            .list_sessions(None)
            .await?
            .into_iter()
            .map(|summary| {
                let path = self.0.updates_file_path(&summary.info);
                indexable(summary, path)
            })
            .collect())
    }

    async fn load_session(
        &self,
        session_id: &str,
        cwd: &str,
    ) -> io::Result<Option<IndexableSession>> {
        let info = Info {
            id: acp::SessionId::new(session_id),
            cwd: cwd.to_owned(),
        };
        match self.0.load_summary(&info).await {
            Ok(summary) => Ok(Some(indexable(summary, self.0.updates_file_path(&info)))),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }
}

pub static SEARCH_INDEX_MANAGER: LazyLock<SearchIndexManager> = LazyLock::new(|| {
    SearchIndexManager::start_bounded(
        open_source,
        collect_all_indexable_content_bounded,
        is_index_enabled,
    )
});

pub fn notify_session_updated(session_id: &str, cwd: &str) {
    let root = crate::util::grok_home::grok_home();
    SEARCH_INDEX_MANAGER.enqueue(root, session_id.to_string(), cwd.to_string());
}

pub async fn execute_search(
    root_dir: &Path,
    req: &SessionSearchRequest,
) -> io::Result<SessionSearchResponse> {
    // Avoid starting a background worker for an empty or disabled search.
    if req.query.trim().is_empty() || !is_index_enabled() {
        return Ok(SessionSearchResponse::empty());
    }
    xai_grok_session_search::execute_search(&SEARCH_INDEX_MANAGER, root_dir, req).await
}

#[cfg(test)]
#[path = "search_tests.rs"]
mod tests;
