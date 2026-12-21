use crate::config::Config;
use crate::fold::{chunk_lines, next_batch, readable};
use crate::layered::{layered_batches, ExtractionCache};
use crate::layered_link::LinkCounts;
use crate::maintenance::Maintenance;
use crate::role_reading::RoleReading;
use crate::{CallContext, ConsolidateError};
use horizon_llm::{Models, PromptSet};
use horizon_safety::{js_len, Usage};
use horizon_store::{
    advance_fact, event_threads, evidence_date, pending_for_targets, scope_key,
    source_batch_ready, valid_source_id, visible_source_heads_with_state, visible_timeline_memory,
    EmbeddingConfig, FactValue, GetRequest, Overlay, RecordValue, Scope, Store, StoreError,
    TimelineMemory,
};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::SystemTime;

fn is_false(v: &bool) -> bool {
    !*v
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ConsolidateRequest {
    #[serde(skip)]
    pub managed: Option<Maintenance>,
    #[serde(rename = "scope", default, skip_serializing_if = "is_empty_scope")]
    pub scope: Scope,
    #[serde(
        rename = "targetSourceIds",
        default,
        skip_serializing_if = "Vec::is_empty"
    )]
    pub target_source_ids: Vec<String>,
    #[serde(rename = "maxBatches", default, skip_serializing_if = "is_zero_usize")]
    pub max_batches: usize,
    #[serde(rename = "reset", default, skip_serializing_if = "is_false")]
    pub reset: bool,
    #[serde(rename = "hold", default, skip_serializing_if = "is_false")]
    pub hold: bool,
    #[serde(rename = "deferLinks", default, skip_serializing_if = "is_false")]
    pub defer_links: bool,
    #[serde(
        rename = "allowConservativeOnLinkOutage",
        default,
        skip_serializing_if = "is_false"
    )]
    pub allow_conservative_on_link_outage: bool,
    #[serde(
        rename = "allowNewEmbedding",
        default,
        skip_serializing_if = "is_false"
    )]
    pub allow_new_embedding: bool,
}

fn is_empty_scope(s: &Scope) -> bool {
    s.workspace_id.is_none() && s.session_id.is_none() && s.source_ids.is_empty()
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ConsolidateTimings {
    #[serde(rename = "loadMs")]
    pub load_ms: f64,
    #[serde(rename = "readRecordsMs")]
    pub read_records_ms: f64,
    #[serde(rename = "extractMs")]
    pub extract_ms: f64,
    #[serde(rename = "linkMs")]
    pub link_ms: f64,
    #[serde(rename = "saveMs")]
    pub save_ms: f64,
    #[serde(rename = "totalMs")]
    pub total_ms: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ConsolidateResult {
    #[serde(
        rename = "managedThreads",
        default,
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub managed_threads: BTreeMap<String, String>,
    #[serde(rename = "revision", default)]
    pub revision: String,
    #[serde(rename = "visited", default)]
    pub visited: usize,
    #[serde(rename = "added", default)]
    pub added: isize,
    #[serde(rename = "remaining", default)]
    pub remaining: usize,
    #[serde(rename = "truncated", default)]
    pub truncated: bool,
    #[serde(rename = "embeddingReady", default)]
    pub embedding_ready: bool,
    #[serde(rename = "modelMs", default)]
    pub model_ms: f64,
    #[serde(rename = "usage", default)]
    pub usage: Usage,
    #[serde(rename = "folded", default, skip_serializing_if = "is_zero_usize")]
    pub folded: usize,
    #[serde(rename = "dropped", default, skip_serializing_if = "is_zero_usize")]
    pub dropped: usize,
    #[serde(rename = "drops", default, skip_serializing_if = "Vec::is_empty")]
    pub drops: Vec<ConsolidateDrop>,
    #[serde(rename = "linkCalls", default, skip_serializing_if = "is_zero_usize")]
    pub link_calls: usize,
    #[serde(
        rename = "linkUsage",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub link_usage: Option<Usage>,
    #[serde(
        rename = "threadsLinked",
        default,
        skip_serializing_if = "is_zero_usize"
    )]
    pub threads_linked: usize,
    #[serde(rename = "threadsNew", default, skip_serializing_if = "is_zero_usize")]
    pub threads_new: usize,
    #[serde(rename = "keysLinked", default, skip_serializing_if = "is_zero_usize")]
    pub keys_linked: usize,
    #[serde(rename = "keysNew", default, skip_serializing_if = "is_zero_usize")]
    pub keys_new: usize,
    #[serde(rename = "conflicts", default, skip_serializing_if = "is_zero_usize")]
    pub conflicts: usize,
    #[serde(
        rename = "linkFallbacks",
        default,
        skip_serializing_if = "is_zero_usize"
    )]
    pub link_fallbacks: usize,
    #[serde(
        rename = "linkLexical",
        default,
        skip_serializing_if = "is_zero_usize"
    )]
    pub link_lexical: usize,
    #[serde(skip)]
    pub extract_calls: usize,
    #[serde(
        rename = "extractionsReused",
        default,
        skip_serializing_if = "is_zero_usize"
    )]
    pub extractions_reused: usize,
    #[serde(
        rename = "backfillsQueued",
        default,
        skip_serializing_if = "is_zero_usize"
    )]
    pub backfills_queued: usize,
    #[serde(rename = "deferred", default, skip_serializing_if = "is_zero_usize")]
    pub deferred: usize,
    #[serde(
        rename = "reading",
        default,
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub reading: BTreeMap<String, ReadUnits>,
    #[serde(skip)]
    pub timings: Option<ConsolidateTimings>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadUnits {
    #[serde(rename = "read")]
    pub read: usize,
    #[serde(rename = "skipped")]
    pub skipped: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsolidateDrop {
    #[serde(rename = "records")]
    pub records: usize,
    #[serde(rename = "reason")]
    pub reason: String,
}

impl ConsolidateResult {
    pub(crate) fn drop_records(&mut self, n: usize, reason: impl Into<String>) {
        self.drops.push(ConsolidateDrop {
            records: n,
            reason: reason.into(),
        });
        self.dropped += n;
    }

    pub(crate) fn keep_drops(&mut self, n: usize) {
        if n < self.drops.len() {
            for d in &self.drops[n..] {
                self.dropped = self.dropped.saturating_sub(d.records);
            }
            self.drops.truncate(n);
        }
    }

    pub(crate) fn add_links(&mut self, c: LinkCounts) {
        self.threads_linked += c.threads_linked;
        self.threads_new += c.threads_new;
        self.keys_linked += c.keys_linked;
        self.keys_new += c.keys_new;
        self.conflicts += c.conflicts;
        if c.fallback {
            self.link_fallbacks += 1;
        }
        if c.lexical {
            self.link_lexical += 1;
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Backlog {
    pub records: usize,
    pub characters: i64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Consolidation {
    pub watermark: i64,
    pub pending: usize,
    pub pending_ids: Vec<String>,
    pub threads: Vec<MemoryThread>,
    pub events: Vec<MemoryEvent>,
    pub facts: Vec<MemoryFact>,
    pub directives: Vec<MemoryDirective>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryThread {
    pub id: String,
    pub title: String,
    pub first: String,
    pub last: String,
    pub events: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryEvent {
    pub id: String,
    pub thread: String,
    pub date: String,
    pub text: String,
    pub records: Vec<String>,
    pub entities: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryFact {
    pub key: String,
    pub values: Vec<MemoryValue>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryValue {
    pub value: String,
    pub date: String,
    pub records: Vec<String>,
    pub conflict: bool,
    pub withdrawn: bool,
    pub supersedes: isize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryDirective {
    pub id: String,
    pub date: String,
    pub text: String,
    pub records: Vec<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Progress {
    pub records: usize,
    pub consolidates: bool,
    pub watermark: i64,
    pub pending: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredRecord {
    pub id: String,
    pub date: String,
    pub session: String,
    pub text: String,
    pub lines: Vec<RecordLine>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordLine {
    #[serde(rename = "role")]
    pub role: String,
    #[serde(rename = "continued", default, skip_serializing_if = "is_false")]
    pub continued: bool,
    #[serde(rename = "text")]
    pub text: String,
}

pub fn item_id(prefix: &str, position: usize) -> String {
    format!("{prefix}{position}")
}

/// Edited replaces, in order, each `old` text of `pairs` `(old, new)` that `s` holds once.
pub fn edited(s: &str, pairs: &[(&str, &str)]) -> String {
    let mut out = s.to_string();
    for &(old, new) in pairs {
        if out.matches(old).count() != 1 {
            panic!("prompt edit does not apply: {old}");
        }
        out = out.replacen(old, new, 1);
    }
    out
}

/// ThreadText renders a topic thread as JEV and the embedder read it.
pub fn thread_text(
    texts: &PromptSet,
    title: &str,
    m: &TimelineMemory,
    events: &[usize],
) -> String {
    let start = events.len().saturating_sub(3);
    let latest: Vec<String> = events[start..]
        .iter()
        .map(|&i| format!("{} {}", m.events[i].date, m.events[i].text))
        .collect();
    let count_str = events.len().to_string();
    let first = events
        .first()
        .map(|&i| m.events[i].date.as_str())
        .unwrap_or("");
    let last = events
        .last()
        .map(|&i| m.events[i].date.as_str())
        .unwrap_or("");
    let latest_joined = latest.join(" / ");
    texts.text(
        "judge.topic.text",
        &[
            ("title", title),
            ("count", count_str.as_str()),
            ("first", first),
            ("last", last),
            ("latest", latest_joined.as_str()),
        ],
    )
}

/// ValueText renders a key's fact history.
pub fn value_text(texts: Option<&PromptSet>, key: &str, values: &[FactValue]) -> String {
    let mut parts = Vec::with_capacity(values.len());
    let default_prompts = if texts.is_none() {
        Some(PromptSet::default())
    } else {
        None
    };
    for v in values {
        let mut part = format!("{} {}", v.date, v.value);
        if !v.withdrawal_target().is_empty() {
            part.push_str(" [withdrawn]");
        } else if v.conflict {
            let ps = texts.unwrap_or_else(|| default_prompts.as_ref().unwrap());
            part.push(' ');
            part.push_str(&ps.text("view.values.conflict", &[]));
        }
        parts.push(part);
    }
    format!("{key}: {}", parts.join("; "))
}

/// LayerTexts renders all non-empty topic threads and fact histories in `m`.
pub fn layer_texts(
    texts: &PromptSet,
    m: &TimelineMemory,
) -> (HashMap<String, String>, HashMap<String, String>) {
    let (ids, by) = event_threads(m);
    let mut titles = HashMap::new();
    for t in &m.threads {
        titles.insert(t.id.as_str(), t.title.as_str());
    }
    let mut thread_texts = HashMap::new();
    let mut value_texts = HashMap::new();
    for id in ids {
        let title = titles.get(id.as_str()).copied().unwrap_or("");
        if let Some(evs) = by.get(&id) {
            thread_texts.insert(id, thread_text(texts, title, m, evs));
        }
    }
    for key in &m.fact_order {
        if let Some(vals) = m.facts.get(key) {
            value_texts.insert(key.clone(), value_text(Some(texts), key, vals));
        }
    }
    (thread_texts, value_texts)
}

pub type ReadOverrideFn = Arc<dyn Fn() -> Option<RoleReading> + Send + Sync>;
pub type PromptsOverrideFn = Arc<dyn Fn() -> Option<Arc<PromptSet>> + Send + Sync>;
pub type ClockFn = Arc<dyn Fn() -> SystemTime + Send + Sync>;

/// Engine executes Horizon's paid layered consolidation organ (E).
pub struct Engine {
    pub store: Option<Arc<Store>>,
    pub overlay: Option<Arc<Overlay>>,
    pub models: Models,
    pub config: Option<Config>,
    pub policy_consolidation: bool,
    pub embedding: Option<EmbeddingConfig>,
    pub index_error: Option<String>,
    pub read_override: Option<ReadOverrideFn>,
    pub prompts_fn: Option<PromptsOverrideFn>,
    pub(crate) clock: Mutex<Option<ClockFn>>,

    pub(crate) timeline_locks:
        Mutex<HashMap<String, Arc<(parking_lot::Mutex<bool>, parking_lot::Condvar)>>>,
    pub(crate) extractions: Arc<ExtractionCache>,
}

impl Default for Engine {
    fn default() -> Self {
        Self {
            store: None,
            overlay: None,
            models: Models::default(),
            config: None,
            policy_consolidation: false,
            embedding: None,
            index_error: None,
            read_override: None,
            prompts_fn: None,
            clock: Mutex::new(None),
            timeline_locks: Mutex::new(HashMap::new()),
            extractions: Arc::new(ExtractionCache::default()),
        }
    }
}

impl Engine {
    pub fn new(
        store: Option<Arc<Store>>,
        overlay: Option<Arc<Overlay>>,
        models: Models,
        config: Option<Config>,
    ) -> Self {
        Self {
            store,
            overlay,
            models,
            config,
            ..Self::default()
        }
    }

    pub(crate) fn now(&self) -> SystemTime {
        if let Some(ref f) = *self.clock.lock() {
            return f();
        }
        SystemTime::now()
    }

    pub fn set_clock(&self, f: ClockFn) {
        *self.clock.lock() = Some(f);
    }

    pub fn kept_extractions_count(&self) -> usize {
        self.extractions.len()
    }

    pub(crate) fn prompts(&self) -> Arc<PromptSet> {
        if let Some(ref f) = self.prompts_fn {
            if let Some(p) = f() {
                return p;
            }
        }
        Arc::new(PromptSet::default())
    }

    pub(crate) fn role_reading(&self) -> RoleReading {
        if let Some(ref f) = self.read_override {
            if let Some(policy) = f() {
                return policy;
            }
        }
        Config::role_reading_opt(self.config.as_ref())
    }

    pub(crate) fn lock_timelines(
        &self,
        ctx: &CallContext,
        scope: &Scope,
    ) -> Result<TimelineLockGuard, ConsolidateError> {
        let key = scope_key(scope.clone());
        let pair = {
            let mut map = self.timeline_locks.lock();
            map.entry(key)
                .or_insert_with(|| {
                    Arc::new((parking_lot::Mutex::new(false), parking_lot::Condvar::new()))
                })
                .clone()
        };
        let mut locked = pair.0.lock();
        while *locked {
            if let Some(e) = ctx.err() {
                return Err(ConsolidateError::Llm(e));
            }
            let _ = pair
                .1
                .wait_for(&mut locked, std::time::Duration::from_millis(20));
        }
        if let Some(e) = ctx.err() {
            return Err(ConsolidateError::Llm(e));
        }
        *locked = true;
        drop(locked);
        Ok(TimelineLockGuard { pair })
    }

    pub fn consolidate(
        &self,
        ctx: &CallContext,
        req: ConsolidateRequest,
    ) -> Result<ConsolidateResult, ConsolidateError> {
        let (res, err) = self.consolidate_outcome(ctx, req);
        match err {
            Some(e) => Err(e),
            None => Ok(res),
        }
    }

    /// Executes consolidation and returns both the accumulated `ConsolidateResult`
    /// (including partial progress/usage when a multi-batch fold stops early) and
    /// any terminal `ConsolidateError`, matching Go's `(ConsolidateResult, error)`.
    pub fn consolidate_outcome(
        &self,
        ctx: &CallContext,
        req: ConsolidateRequest,
    ) -> (ConsolidateResult, Option<ConsolidateError>) {
        if !req.scope.source_ids.is_empty() {
            return (
                ConsolidateResult::default(),
                Some(ConsolidateError::from(StoreError::source_invalid())),
            );
        }
        let ctx = ctx.consolidation_calls();
        if let Some(ref idx_err) = self.index_error {
            return (
                ConsolidateResult::default(),
                Some(ConsolidateError::IndexUnavailable(idx_err.clone())),
            );
        }
        if !Config::layered_opt(self.config.as_ref()) {
            return (
                ConsolidateResult::default(),
                Some(ConsolidateError::Config(
                    "consolidation requires mode \"layered\"".to_string(),
                )),
            );
        }
        self.consolidate_layered_outcome(&ctx, req)
    }

    pub fn backlog(&self, ctx: &CallContext, scope: &Scope) -> Result<Backlog, ConsolidateError> {
        self.backlog_for_targets(ctx, scope, &[])
    }

    pub fn backlog_for_targets(
        &self,
        ctx: &CallContext,
        scope: &Scope,
        target_source_ids: &[String],
    ) -> Result<Backlog, ConsolidateError> {
        let (Some(ref cfg), Some(ref overlay), Some(ref store)) =
            (&self.config, &self.overlay, &self.store)
        else {
            return Ok(Backlog::default());
        };
        if !cfg.layered() {
            return Ok(Backlog::default());
        }
        let target_set = target_source_set(target_source_ids)?;
        let reading = self.role_reading();
        let (mut state, _) = overlay.load_timelines(scope.clone())?;
        let (revision, heads) = store.heads("", scope.clone())?;
        let work = store.source_work_for_targets(&revision, &heads, &mut state, &target_set)?;
        let pending = pending_for_targets(&state.pending, &target_set);
        let mut backlog = Backlog {
            records: pending.len(),
            characters: 0,
        };
        for record in &pending {
            backlog.characters += (js_len(&record.header) + js_len(&record.text)) as i64;
        }
        let fresh: Vec<String> = work.into_iter().map(|h| h.id).collect();
        backlog.records += fresh.len();
        for chunk in fresh.chunks(500) {
            if let Some(e) = ctx.err() {
                return Err(ConsolidateError::Llm(e));
            }
            let snapshot = store.get(GetRequest {
                revision: revision.clone(),
                ids: Some(chunk.to_vec()),
            })?;
            for raw in &snapshot.records {
                let Ok(value) = serde_json::from_str::<RecordValue>(raw) else {
                    continue;
                };
                if let Some((header, body)) =
                    readable(&reading, &value.title, &value.content, &value.data, None)
                {
                    backlog.characters += (js_len(&header) + js_len(&body)) as i64;
                }
            }
        }
        Ok(backlog)
    }

    pub fn job_window(&self) -> i64 {
        let Some(ref cfg) = self.config else {
            return 0;
        };
        if !cfg.layered() {
            return 0;
        }
        (cfg.max_batches as i64) * (cfg.batch_characters as i64)
    }

    pub fn has_pending_batch(
        &self,
        ctx: &CallContext,
        scope: &Scope,
        hold: bool,
    ) -> Result<bool, ConsolidateError> {
        self.has_pending_batch_for_targets(ctx, scope, hold, &[])
    }

    pub fn has_pending_batch_for_targets(
        &self,
        ctx: &CallContext,
        scope: &Scope,
        hold: bool,
        target_source_ids: &[String],
    ) -> Result<bool, ConsolidateError> {
        let (Some(ref cfg), Some(ref overlay)) = (&self.config, &self.overlay) else {
            return Ok(false);
        };
        if !cfg.layered() || self.index_error.is_some() {
            return Ok(false);
        }
        let target_set = target_source_set(target_source_ids)?;
        let (mut state, _) = overlay.load_timelines(scope.clone())?;
        let reading = self.role_reading();
        let (_, read, unread) = self.read_new_records(
            ctx,
            scope,
            &mut state,
            &reading,
            cfg.max_batches * cfg.batch_characters,
            None,
            &target_set,
        )?;
        let eligible = pending_for_targets(&state.pending, &target_set);
        let flush = source_batch_ready(&eligible)
            || (!hold && read == 0 && unread == 0)
            || (unread > 0 && next_batch(&eligible, cfg.batch_characters, false).is_none());
        Ok(!layered_batches(&eligible, cfg.batch_characters, 1, flush).is_empty())
    }

    pub fn consolidated(
        &self,
        _ctx: &CallContext,
        scope: &Scope,
        pending_ids: usize,
    ) -> Result<(Consolidation, bool), ConsolidateError> {
        if !Config::layered_opt(self.config.as_ref()) {
            return Ok((Consolidation::default(), false));
        }
        let (Some(ref store), Some(ref overlay)) = (&self.store, &self.overlay) else {
            return Ok((Consolidation::default(), false));
        };
        let (state, _) = overlay.load_timelines(scope.clone())?;
        let mut c = Consolidation {
            watermark: state.watermark,
            pending: 0,
            pending_ids: Vec::new(),
            threads: Vec::new(),
            events: Vec::new(),
            facts: Vec::new(),
            directives: Vec::new(),
        };
        for record in &state.pending {
            if c.pending_ids.len() < pending_ids {
                c.pending_ids.push(record.id.clone());
            }
        }
        let want_more = pending_ids.saturating_sub(c.pending_ids.len());
        let (after, ids) = store.tail(scope.clone(), state.watermark, want_more)?;
        c.pending = state.pending.len() + after;
        c.pending_ids.extend(ids);
        let (_, allowed) = visible_source_heads_with_state(
            store,
            Some(overlay),
            "",
            scope.clone(),
            Some(&state),
        )?;
        let m = visible_timeline_memory(&state.memory, &allowed);
        Ok((format_consolidation_memory(c, &m), true))
    }

    pub fn progress(&self, _ctx: &CallContext, scope: &Scope) -> Result<Progress, ConsolidateError> {
        let Some(ref store) = self.store else {
            return Ok(Progress::default());
        };
        let mut p = Progress::default();
        let mut held = 0usize;
        if Config::layered_opt(self.config.as_ref()) {
            if let Some(ref overlay) = self.overlay {
                let (wm, h) = overlay.load_progress(scope.clone())?;
                p.watermark = wm;
                held = h;
            }
            p.consolidates = true;
        }
        let (heads, after) = store.count(scope.clone(), p.watermark)?;
        p.records = heads;
        if p.consolidates {
            p.pending = held + after;
        }
        Ok(p)
    }

    pub fn warm_layer(&self, ctx: &CallContext, scope: &Scope) -> Result<(), ConsolidateError> {
        self.warm_layer_for_sources(ctx, scope, &[])
    }

    pub fn warm_layer_for_sources(
        &self,
        ctx: &CallContext,
        scope: &Scope,
        target_source_ids: &[String],
    ) -> Result<(), ConsolidateError> {
        if !Config::layered_opt(self.config.as_ref())
            || !self.policy_consolidation
            || self.embedding.is_none()
        {
            return Ok(());
        }
        let (Some(ref store), Some(ref overlay), Some(ref emb)) =
            (&self.store, &self.overlay, &self.embedding)
        else {
            return Ok(());
        };
        if let Some(e) = ctx.err() {
            return Err(ConsolidateError::Llm(e));
        }
        let (state, _) = overlay.load_timelines(scope.clone())?;
        let m = if !target_source_ids.is_empty() {
            let target_scope = Scope {
                workspace_id: scope.workspace_id.clone(),
                session_id: scope.session_id.clone(),
                source_ids: target_source_ids.to_vec(),
            };
            let (_, allowed) = visible_source_heads_with_state(
                store,
                Some(overlay),
                "",
                target_scope,
                Some(&state),
            )?;
            visible_timeline_memory(&state.memory, &allowed)
        } else {
            state.memory.clone()
        };
        let (ids, _) = event_threads(&m);
        let prompts = self.prompts();
        let (thread_texts, value_texts) = layer_texts(&prompts, &m);
        let mut texts = Vec::new();
        for id in ids {
            if let Some(t) = thread_texts.get(&id) {
                texts.push(t.clone());
            }
        }
        for key in &m.fact_order {
            if let Some(t) = value_texts.get(key) {
                texts.push(t.clone());
            }
        }
        if texts.is_empty() {
            return Ok(());
        }
        store.document_vectors(&texts, emb, true)?;
        Ok(())
    }
}

pub(crate) struct TimelineLockGuard {
    pair: Arc<(parking_lot::Mutex<bool>, parking_lot::Condvar)>,
}

impl Drop for TimelineLockGuard {
    fn drop(&mut self) {
        let mut locked = self.pair.0.lock();
        *locked = false;
        self.pair.1.notify_one();
    }
}

pub(crate) fn target_source_set(ids: &[String]) -> Result<HashMap<String, bool>, StoreError> {
    if ids.is_empty() {
        return Ok(HashMap::new());
    }
    let mut set = HashMap::with_capacity(ids.len());
    for id in ids {
        if !valid_source_id(id) {
            return Err(StoreError::source_invalid());
        }
        set.insert(id.clone(), true);
    }
    Ok(set)
}

pub(crate) fn format_consolidation_memory(
    mut c: Consolidation,
    m: &TimelineMemory,
) -> Consolidation {
    let (_, events) = event_threads(m);
    for t in &m.threads {
        let ev_idxs = events.get(&t.id).map(|v| v.as_slice()).unwrap_or(&[]);
        let mut thread = MemoryThread {
            id: t.id.clone(),
            title: t.title.clone(),
            first: String::new(),
            last: String::new(),
            events: ev_idxs.len(),
        };
        if !ev_idxs.is_empty() {
            thread.first = m.events[ev_idxs[0]].date.clone();
            thread.last = m.events[ev_idxs[ev_idxs.len() - 1]].date.clone();
        }
        c.threads.push(thread);
    }
    for (i, ev) in m.events.iter().enumerate() {
        c.events.push(MemoryEvent {
            id: item_id("e", i),
            thread: ev.thread.clone(),
            date: ev.date.clone(),
            text: ev.text.clone(),
            records: ev.records.clone(),
            entities: ev.entities.clone(),
        });
    }
    for key in &m.fact_order {
        let mut fact = MemoryFact {
            key: key.clone(),
            values: Vec::new(),
        };
        if let Some(vals) = m.facts.get(key) {
            let mut current: isize = -1;
            for (i, v) in vals.iter().enumerate() {
                let (next_cur, supersedes) = advance_fact(vals, current, i);
                current = next_cur;
                fact.values.push(MemoryValue {
                    value: v.value.clone(),
                    date: v.date.clone(),
                    records: v.records.clone(),
                    conflict: v.conflict,
                    withdrawn: !v.withdrawal_target().is_empty(),
                    supersedes,
                });
            }
        }
        c.facts.push(fact);
    }
    for (i, d) in m.directives.iter().enumerate() {
        c.directives.push(MemoryDirective {
            id: item_id("d", i),
            date: d.date.clone(),
            text: d.text.clone(),
            records: d.records.clone(),
        });
    }
    c
}

fn record_lines(content: &str, data: &BTreeMap<String, Value>) -> Vec<RecordLine> {
    let Some(owners) = chunk_lines(data) else {
        return Vec::new();
    };
    let Some((_, rest)) = content.split_once('\n') else {
        return Vec::new();
    };
    let lines: Vec<&str> = rest.split('\n').collect();
    if lines.len() != owners.len() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(lines.len());
    for (i, mut line) in lines.into_iter().enumerate() {
        let owner = &owners[i];
        if owner.offset == 0 {
            let prefix = format!("{}: ", owner.role);
            line = line.strip_prefix(&prefix).unwrap_or(line);
        }
        out.push(RecordLine {
            role: owner.role.clone(),
            continued: owner.offset > 0,
            text: line.to_string(),
        });
    }
    out
}

pub fn decode_record(raw: &str) -> Option<StoredRecord> {
    let value: RecordValue = serde_json::from_str(raw).ok()?;
    let lines = record_lines(&value.content, &value.data);
    let session = value
        .data
        .get("session")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let date = evidence_date(&value);
    Some(StoredRecord {
        id: value.id,
        date,
        session,
        text: value.content,
        lines,
    })
}
