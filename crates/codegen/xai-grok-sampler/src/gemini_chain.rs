//! Stateful Gemini Interactions chaining (`store: true` +
//! `previous_interaction_id`).
//!
//! A stateless Interactions request replays the whole conversation, and
//! Gemini's implicit cache then only hits when the request happens to reach
//! the replica that served the previous turn. Chaining hands the server its
//! own stored history instead, so only the new steps travel and the stored
//! prefix stays cache-local.
//!
//! The registry is a process-wide, content-addressed record of completed
//! interactions. A record is the fingerprint of every input step sent plus a
//! fingerprint of the model output the server stored. A later request chains
//! only when its full step list begins with a record's exact input and the
//! following model steps match that record's output, so rewinds, compaction,
//! edits, model switches, and credential changes all fall back to a full
//! replay instead of continuing a stale server-side history.

use std::collections::VecDeque;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use xai_grok_sampling_types::SamplingError;
use xai_grok_sampling_types::gemini_interactions::{
    InteractionSseEvent, InteractionStatus, Step, StepDeltaData,
};

/// Upper bound on remembered interactions across every session in the process.
const MAX_CHAINS: usize = 512;
/// Records older than this are not trusted to still exist server-side. A
/// chained request against an expired interaction still recovers through the
/// client's full-replay fallback; this only avoids a predictable round trip.
const MAX_CHAIN_AGE: Duration = Duration::from_secs(6 * 60 * 60);

static UNMATCHABLE: AtomicU64 = AtomicU64::new(0);

static GLOBAL: LazyLock<Arc<GeminiChainRegistry>> =
    LazyLock::new(|| Arc::new(GeminiChainRegistry::default()));

/// The process-wide registry shared by every Gemini Interactions client.
pub(crate) fn global_registry() -> Arc<GeminiChainRegistry> {
    Arc::clone(&GLOBAL)
}

/// Fingerprint of the model output the server stored for one interaction.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ChainOutput {
    /// Function-call ids in emission order (server-generated, unique).
    pub(crate) call_ids: Vec<String>,
    /// Concatenated visible model text.
    pub(crate) text: String,
}

impl ChainOutput {
    fn is_empty(&self) -> bool {
        self.call_ids.is_empty() && self.text.trim().is_empty()
    }

    /// Whether the locally replayed model steps are this interaction's output.
    ///
    /// Function-call ids are unique per call, so they alone identify a tool
    /// turn; text is compared only for text-only answers (trimmed, because the
    /// session may normalise surrounding whitespace).
    fn matches(&self, run: &[Step]) -> bool {
        let mut call_ids = Vec::new();
        let mut text = String::new();
        for step in run {
            match step {
                Step::FunctionCall { id, .. } => call_ids.push(id.as_str()),
                Step::ModelOutput { content } => {
                    for part in content {
                        if let Some(value) = part.as_text() {
                            text.push_str(value);
                        }
                    }
                }
                _ => {}
            }
        }
        if !self.call_ids.is_empty() || !call_ids.is_empty() {
            return call_ids.len() == self.call_ids.len()
                && call_ids
                    .iter()
                    .zip(&self.call_ids)
                    .all(|(local, stored)| *local == stored);
        }
        text.trim() == self.text.trim()
    }
}

#[derive(Clone, Debug)]
struct ChainRecord {
    scope: u64,
    interaction_id: String,
    input: Vec<u64>,
    output: ChainOutput,
    recorded_at: Instant,
}

/// How to send the next request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ChainPlan {
    /// No usable stored interaction: send every step.
    Fresh,
    /// Continue `previous_interaction_id`, sending `steps[delta_start..]`.
    Continue {
        previous_interaction_id: String,
        delta_start: usize,
    },
}

/// Process-wide record of completed, stored Gemini interactions.
#[derive(Debug, Default)]
pub(crate) struct GeminiChainRegistry {
    records: Mutex<VecDeque<ChainRecord>>,
}

/// One fingerprint per step, from its exact wire serialization.
pub(crate) fn step_fingerprints(steps: &[Step]) -> Vec<u64> {
    steps
        .iter()
        .map(|step| {
            let mut hasher = DefaultHasher::new();
            match serde_json::to_vec(step) {
                Ok(bytes) => bytes.hash(&mut hasher),
                // An unserializable step gets a never-repeating fingerprint so
                // it can never match a later request.
                Err(_) => UNMATCHABLE
                    .fetch_add(1, Ordering::Relaxed)
                    .hash(&mut hasher),
            }
            hasher.finish()
        })
        .collect()
}

/// Stored interactions are only visible to the same key, endpoint, and model.
pub(crate) fn chain_scope(credential_scope: u64, model: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    credential_scope.hash(&mut hasher);
    model.hash(&mut hasher);
    hasher.finish()
}

/// Hash of the endpoint and API key, computed once per client.
pub(crate) fn credential_scope(base_url: &str, api_key: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    base_url.trim_end_matches('/').hash(&mut hasher);
    api_key.hash(&mut hasher);
    hasher.finish()
}

fn is_model_step(step: &Step) -> bool {
    matches!(
        step,
        Step::Thought { .. } | Step::ModelOutput { .. } | Step::FunctionCall { .. }
    )
}

impl GeminiChainRegistry {
    /// Pick the longest stored interaction this request extends.
    pub(crate) fn plan(&self, scope: u64, steps: &[Step], fingerprints: &[u64]) -> ChainPlan {
        debug_assert_eq!(steps.len(), fingerprints.len());
        let now = Instant::now();
        let mut records = self.records.lock().unwrap_or_else(|e| e.into_inner());
        records.retain(|record| now.duration_since(record.recorded_at) < MAX_CHAIN_AGE);

        let mut best: Option<(usize, &ChainRecord, usize)> = None;
        for record in records.iter().filter(|record| record.scope == scope) {
            let prefix = record.input.len();
            if prefix == 0
                || prefix > fingerprints.len()
                || fingerprints[..prefix] != record.input[..]
            {
                continue;
            }
            let output_end = prefix
                + steps[prefix..]
                    .iter()
                    .take_while(|step| is_model_step(step))
                    .count();
            // Nothing new to send, or the local history after the stored input
            // is not the output the server holds (rewind, edit, truncation).
            if output_end >= steps.len() || !record.output.matches(&steps[prefix..output_end]) {
                continue;
            }
            if best.is_none_or(|(best_prefix, _, _)| prefix > best_prefix) {
                best = Some((prefix, record, output_end));
            }
        }
        match best {
            Some((_, record, delta_start)) => ChainPlan::Continue {
                previous_interaction_id: record.interaction_id.clone(),
                delta_start,
            },
            None => ChainPlan::Fresh,
        }
    }

    /// Remember a completed interaction. Ancestors stay so a side call that
    /// branches off the conversation (compaction, recap) cannot evict the main
    /// line; [`Self::plan`] always prefers the longest match.
    pub(crate) fn record(
        &self,
        scope: u64,
        interaction_id: String,
        input: Vec<u64>,
        output: ChainOutput,
    ) {
        if interaction_id.is_empty() || input.is_empty() || output.is_empty() {
            return;
        }
        let mut records = self.records.lock().unwrap_or_else(|e| e.into_inner());
        records.retain(|record| record.scope != scope || record.interaction_id != interaction_id);
        records.push_back(ChainRecord {
            scope,
            interaction_id,
            input,
            output,
            recorded_at: Instant::now(),
        });
        while records.len() > MAX_CHAINS {
            records.pop_front();
        }
    }

    /// Drop an interaction the server no longer accepts.
    pub(crate) fn forget(&self, scope: u64, interaction_id: &str) {
        let mut records = self.records.lock().unwrap_or_else(|e| e.into_inner());
        records.retain(|record| record.scope != scope || record.interaction_id != interaction_id);
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.records.lock().unwrap().len()
    }
}

/// Statuses that mean the referenced interaction cannot be continued
/// (expired, deleted, stored under another key/project, or rejected as a
/// predecessor). The caller forgets the record and replays the full history
/// once; any other failure takes the normal retry path unchanged.
pub(crate) fn is_stale_chain_status(status: reqwest::StatusCode) -> bool {
    matches!(status.as_u16(), 400 | 403 | 404 | 409 | 410 | 422)
}

/// Pass `inner` through unchanged and record the interaction once the stream
/// ends cleanly. A consumer that stops early (cancel, doom-loop abort, stream
/// error) never reaches the end, so nothing partial is ever chained.
pub(crate) fn record_on_success(
    inner: BoxStream<'static, Result<InteractionSseEvent, SamplingError>>,
    registry: Arc<GeminiChainRegistry>,
    scope: u64,
    input: Vec<u64>,
) -> BoxStream<'static, Result<InteractionSseEvent, SamplingError>> {
    Box::pin(async_stream::stream! {
        let mut inner = inner;
        let mut observer = ChainObserver::default();
        let mut failed = false;
        while let Some(item) = inner.next().await {
            match &item {
                Ok(event) => observer.observe(event),
                Err(_) => failed = true,
            }
            yield item;
        }
        if !failed && let Some((interaction_id, output)) = observer.finish() {
            registry.record(scope, interaction_id, input, output);
        }
    })
}

/// Watches one interaction's SSE events and yields the record to store once
/// the stream ends successfully.
#[derive(Debug, Default)]
pub(crate) struct ChainObserver {
    interaction_id: Option<String>,
    status: Option<InteractionStatus>,
    output: ChainOutput,
    unchainable: bool,
}

impl ChainObserver {
    pub(crate) fn observe(&mut self, event: &InteractionSseEvent) {
        match event {
            InteractionSseEvent::InteractionCreated { interaction, .. }
            | InteractionSseEvent::InteractionCompleted { interaction, .. } => {
                if let Some(id) = interaction.id.as_ref().filter(|id| !id.is_empty()) {
                    self.interaction_id.get_or_insert_with(|| id.clone());
                }
                if let Some(status) = interaction.status {
                    self.status = Some(status);
                }
            }
            InteractionSseEvent::InteractionStatusUpdate {
                interaction_id,
                status,
                ..
            } => {
                if let Some(id) = interaction_id.as_ref().filter(|id| !id.is_empty()) {
                    self.interaction_id.get_or_insert_with(|| id.clone());
                }
                self.status = Some(*status);
            }
            InteractionSseEvent::StepStart { step, .. } => match step {
                Step::FunctionCall { id, .. } => {
                    // The stream synthesizes an id when the server omits one;
                    // the server could not resolve a result for it.
                    if id.is_empty() {
                        self.unchainable = true;
                    }
                    self.output.call_ids.push(id.clone());
                }
                Step::ModelOutput { content } => {
                    for part in content {
                        if let Some(text) = part.as_text() {
                            self.output.text.push_str(text);
                        }
                    }
                }
                _ => {}
            },
            InteractionSseEvent::StepDelta {
                delta: StepDeltaData::Text { text },
                ..
            } => self.output.text.push_str(text),
            InteractionSseEvent::Error { .. } => self.unchainable = true,
            _ => {}
        }
    }

    /// The stored interaction id and output, when the turn completed cleanly.
    pub(crate) fn finish(self) -> Option<(String, ChainOutput)> {
        if self.unchainable
            || !matches!(
                self.status,
                Some(InteractionStatus::Completed | InteractionStatus::RequiresAction)
            )
        {
            return None;
        }
        Some((self.interaction_id?, self.output))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xai_grok_sampling_types::gemini_interactions::{
        FunctionResultValue, InteractionContent, PartialInteraction,
    };

    fn user(text: &str) -> Step {
        Step::UserInput {
            content: vec![InteractionContent::text(text)],
        }
    }

    fn model(text: &str) -> Step {
        Step::ModelOutput {
            content: vec![InteractionContent::text(text)],
        }
    }

    fn call(id: &str) -> Step {
        Step::FunctionCall {
            id: id.to_owned(),
            name: "read_file".to_owned(),
            arguments: serde_json::json!({ "path": id }),
            signature: None,
        }
    }

    fn thought(signature: &str) -> Step {
        Step::Thought {
            signature: Some(signature.to_owned()),
            summary: None,
        }
    }

    fn result(id: &str) -> Step {
        Step::FunctionResult {
            call_id: id.to_owned(),
            name: Some("read_file".to_owned()),
            result: FunctionResultValue::Parts(vec![InteractionContent::text("ok")]),
            is_error: None,
        }
    }

    fn calls(ids: &[&str]) -> ChainOutput {
        ChainOutput {
            call_ids: ids.iter().map(|id| (*id).to_owned()).collect(),
            text: String::new(),
        }
    }

    fn plan(registry: &GeminiChainRegistry, scope: u64, steps: &[Step]) -> ChainPlan {
        registry.plan(scope, steps, &step_fingerprints(steps))
    }

    #[test]
    fn continues_after_the_stored_output_and_sends_only_new_steps() {
        let registry = GeminiChainRegistry::default();
        let first = vec![user("hi")];
        registry.record(1, "int-1".into(), step_fingerprints(&first), calls(&["c1"]));

        let next = vec![user("hi"), thought("sig"), call("c1"), result("c1")];
        assert_eq!(
            plan(&registry, 1, &next),
            ChainPlan::Continue {
                previous_interaction_id: "int-1".into(),
                delta_start: 3,
            }
        );
    }

    #[test]
    fn picks_the_newest_interaction_of_a_long_conversation() {
        let registry = GeminiChainRegistry::default();
        let turn1 = vec![user("hi")];
        registry.record(1, "int-1".into(), step_fingerprints(&turn1), calls(&["c1"]));
        let turn2 = vec![user("hi"), call("c1"), result("c1")];
        registry.record(1, "int-2".into(), step_fingerprints(&turn2), calls(&["c2"]));
        // A side call (e.g. compaction) branching off turn 2 must not evict it.
        let side = vec![
            user("hi"),
            call("c1"),
            result("c1"),
            call("c2"),
            user("summarize"),
        ];
        registry.record(
            1,
            "side".into(),
            step_fingerprints(&side),
            ChainOutput {
                call_ids: Vec::new(),
                text: "summary".into(),
            },
        );
        assert_eq!(registry.len(), 3);

        let turn3 = vec![
            user("hi"),
            call("c1"),
            result("c1"),
            call("c2"),
            result("c2"),
        ];
        assert_eq!(
            plan(&registry, 1, &turn3),
            ChainPlan::Continue {
                previous_interaction_id: "int-2".into(),
                delta_start: 4,
            }
        );
    }

    #[test]
    fn falls_back_when_history_diverges_from_the_stored_output() {
        let registry = GeminiChainRegistry::default();
        let turn1 = vec![user("hi")];
        registry.record(1, "int-1".into(), step_fingerprints(&turn1), calls(&["c1"]));

        // Rewind dropped the stored tool call and the user typed again.
        let rewound = vec![user("hi"), user("actually, do this")];
        assert_eq!(plan(&registry, 1, &rewound), ChainPlan::Fresh);

        // A different call id means a different (local) output.
        let edited = vec![user("hi"), call("other"), result("other")];
        assert_eq!(plan(&registry, 1, &edited), ChainPlan::Fresh);

        // Compaction replaced the prefix entirely.
        let compacted = vec![user("summary"), user("continue")];
        assert_eq!(plan(&registry, 1, &compacted), ChainPlan::Fresh);
    }

    #[test]
    fn text_only_turns_chain_on_matching_text() {
        let registry = GeminiChainRegistry::default();
        let turn1 = vec![user("hi")];
        let output = ChainOutput {
            call_ids: Vec::new(),
            text: "Hello!".into(),
        };
        registry.record(1, "int-1".into(), step_fingerprints(&turn1), output);

        let next = vec![user("hi"), model("Hello!\n"), user("more")];
        assert!(matches!(
            plan(&registry, 1, &next),
            ChainPlan::Continue { delta_start: 2, .. }
        ));
        let different = vec![user("hi"), model("Bye"), user("more")];
        assert_eq!(plan(&registry, 1, &different), ChainPlan::Fresh);
    }

    #[test]
    fn scopes_and_empty_deltas_never_chain() {
        let registry = GeminiChainRegistry::default();
        let turn1 = vec![user("hi")];
        registry.record(1, "int-1".into(), step_fingerprints(&turn1), calls(&["c1"]));

        let next = vec![user("hi"), call("c1"), result("c1")];
        // Another key, endpoint, or model cannot see the stored interaction.
        assert_eq!(plan(&registry, 2, &next), ChainPlan::Fresh);
        // A retry of the same input has nothing new to send.
        assert_eq!(
            plan(&registry, 1, &[user("hi"), call("c1")]),
            ChainPlan::Fresh
        );
    }

    #[test]
    fn forget_and_empty_outputs_are_not_reused() {
        let registry = GeminiChainRegistry::default();
        let turn1 = vec![user("hi")];
        registry.record(
            1,
            "empty".into(),
            step_fingerprints(&turn1),
            ChainOutput::default(),
        );
        assert_eq!(registry.len(), 0);

        registry.record(1, "int-1".into(), step_fingerprints(&turn1), calls(&["c1"]));
        registry.forget(1, "int-1");
        let next = vec![user("hi"), call("c1"), result("c1")];
        assert_eq!(plan(&registry, 1, &next), ChainPlan::Fresh);
    }

    #[test]
    fn registry_is_bounded() {
        let registry = GeminiChainRegistry::default();
        for index in 0..(MAX_CHAINS + 10) {
            let steps = vec![user(&format!("conversation {index}"))];
            registry.record(
                1,
                format!("int-{index}"),
                step_fingerprints(&steps),
                calls(&["c"]),
            );
        }
        assert_eq!(registry.len(), MAX_CHAINS);
    }

    fn created(id: &str) -> InteractionSseEvent {
        InteractionSseEvent::InteractionCreated {
            interaction: PartialInteraction {
                id: Some(id.into()),
                ..Default::default()
            },
            event_id: None,
        }
    }

    fn completed(status: InteractionStatus) -> InteractionSseEvent {
        InteractionSseEvent::InteractionCompleted {
            interaction: PartialInteraction {
                status: Some(status),
                ..Default::default()
            },
            event_id: None,
        }
    }

    #[test]
    fn observer_records_completed_turns_only() {
        let mut observer = ChainObserver::default();
        observer.observe(&created("int-9"));
        observer.observe(&InteractionSseEvent::StepStart {
            index: 0,
            step: call("c1"),
            event_id: None,
        });
        observer.observe(&completed(InteractionStatus::RequiresAction));
        assert_eq!(observer.finish(), Some(("int-9".into(), calls(&["c1"]))));

        let mut text = ChainObserver::default();
        text.observe(&created("int-10"));
        text.observe(&InteractionSseEvent::StepDelta {
            index: 0,
            delta: StepDeltaData::Text { text: "Hi".into() },
            event_id: None,
        });
        text.observe(&completed(InteractionStatus::Completed));
        let (_, output) = text.finish().expect("completed text turn records");
        assert_eq!(output.text, "Hi");

        for status in [
            InteractionStatus::Incomplete,
            InteractionStatus::Failed,
            InteractionStatus::Cancelled,
        ] {
            let mut observer = ChainObserver::default();
            observer.observe(&created("int-11"));
            observer.observe(&completed(status));
            assert_eq!(observer.finish(), None, "{status:?} must not be chained");
        }

        let mut synthesized = ChainObserver::default();
        synthesized.observe(&created("int-12"));
        synthesized.observe(&InteractionSseEvent::StepStart {
            index: 0,
            step: call(""),
            event_id: None,
        });
        synthesized.observe(&completed(InteractionStatus::RequiresAction));
        assert_eq!(synthesized.finish(), None);
    }
}
