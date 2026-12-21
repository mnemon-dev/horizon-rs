use crate::engine::{ConsolidateDrop, ConsolidateRequest, ConsolidateResult, Engine};
use crate::fold::{batch_section, is_counted_error, next_batch, FoldSpec};
use crate::interactions::{join_turn, turn_group_end};
use crate::layered_link::LinkCounts;
use crate::maintenance::apply_maintenance;
use crate::{go_escape_json_html, CallContext, ConsolidateError};
use horizon_llm::{Completer, CancelHandle};
use horizon_safety::{sha256_hex, Usage};
use horizon_store::{
    empty_timeline_state, marshal_batch_records_json, pending_for_targets, remove_pending_in_place,
    DurableExtraction, LinkBackfillRecord, PendingRecord, TimelineMemory, TimelineState,
};
use parking_lot::{Condvar, Mutex};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub(crate) struct FoldJob {
    pub defer_links: bool,
    pub allow_conservative_on_link_outage: bool,
    answered: AtomicBool,
}

impl FoldJob {
    pub fn new(defer_links: bool, allow_conservative_on_link_outage: bool) -> Self {
        Self {
            defer_links,
            allow_conservative_on_link_outage,
            answered: AtomicBool::new(false),
        }
    }

    pub fn defers_links(&self) -> bool {
        self.defer_links && !self.allow_conservative_on_link_outage
    }

    pub fn answer(&self) {
        self.answered.store(true, Ordering::SeqCst);
    }

    pub fn counts(&self, ctx: &CallContext, err: &ConsolidateError) -> bool {
        is_counted_error(ctx, err)
            || (self.timed_out(ctx, err) && self.answered.load(Ordering::SeqCst))
    }

    pub fn may_count(&self, ctx: &CallContext, err: &ConsolidateError) -> bool {
        is_counted_error(ctx, err) || self.timed_out(ctx, err)
    }

    pub fn timed_out(&self, ctx: &CallContext, err: &ConsolidateError) -> bool {
        err.is_attempt_timeout()
            && !ctx.is_cancelled()
            && !err.is_canceled()
            && !err.is_deadline_exceeded()
    }
}

fn batch_primary_source_id(batch: &[PendingRecord]) -> String {
    batch
        .iter()
        .find(|r| !r.source_id.is_empty())
        .map(|r| r.source_id.clone())
        .unwrap_or_default()
}

fn model_signature(model: Option<&dyn Completer>) -> String {
    match model {
        None => "default".to_string(),
        Some(m) => m.name().unwrap_or_else(|| "Completer".to_string()),
    }
}

pub(crate) fn layered_batches(
    mut pending: &[PendingRecord],
    chars: usize,
    max: usize,
    flush: bool,
) -> Vec<Vec<PendingRecord>> {
    let mut batches = Vec::new();
    while batches.len() < max {
        let Some(batch) = next_batch(pending, chars, flush) else {
            break;
        };
        let len = batch.len();
        batches.push(batch);
        pending = &pending[len..];
    }
    batches
}

fn apply_linked(
    s: &mut TimelineState,
    memory: TimelineMemory,
    x: &Extraction,
    counts: LinkCounts,
    batch: &[PendingRecord],
    target_set: &HashMap<String, bool>,
    result: &mut ConsolidateResult,
) {
    s.memory = memory;
    s.complete_source_batch(batch, !x.result.drops.is_empty());
    s.order_by_evidence();
    if !batch.is_empty() && !batch[0].source_id.is_empty() && x.result.drops.is_empty() {
        let mut p = s
            .source_processed
            .get(&batch[0].id)
            .cloned()
            .unwrap_or_default();
        p.batch_start = true;
        s.source_processed.insert(batch[0].id.clone(), p);
    }
    s.batches += x.state.batches;
    s.failed += x.state.failed;
    for d in &x.result.drops {
        result.drop_records(d.records, d.reason.clone());
    }
    result.add_links(counts);
    if target_set.is_empty() && !batch.is_empty() && batch[0].span.is_none() {
        s.pending.drain(..batch.len());
    } else {
        s.pending = remove_pending_in_place(&s.pending, batch);
    }
    s.model_errors = 0;
    s.first_model_error = 0;
    s.link_errors = 0;
    s.first_link_error = 0;
    result.folded += 1;
}

pub(crate) fn outage_error(err: &ConsolidateError) -> bool {
    err.is_model_unavailable() || err.is_budget_cap()
}

fn link_stopped(
    ctx: &CallContext,
    err: ConsolidateError,
    result: &mut ConsolidateResult,
) -> (ConsolidateError, bool) {
    if ctx.is_cancelled() {
        return (err, false);
    }
    result.deferred += 1;
    if outage_error(&err) {
        return (ConsolidateError::LinkDeferred(err.to_string()), false);
    }
    let counted = is_counted_error(ctx, &err);
    (ConsolidateError::LinkingFailed(err.to_string()), counted)
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Extraction {
    pub state: TimelineState,
    pub result: ConsolidateResult,
    pub reused: bool,
    pub err: Option<ConsolidateError>,
}

impl Extraction {
    pub fn unmetered(&self) -> Self {
        let mut x = self.clone();
        x.state.calls = 0;
        x.state.usage = Usage::default();
        x.result.usage = Usage::default();
        x.result.model_ms = 0.0;
        x
    }
}

fn normalize_timeline_memory_json_nulls(val: &mut serde_json::Value) {
    let Some(obj) = val.as_object_mut() else {
        return;
    };
    for arr_key in ["threads", "events", "factOrder", "directives"] {
        if obj.get(arr_key).is_some_and(|v| v.is_null()) {
            obj.insert(arr_key.to_string(), serde_json::Value::Array(Vec::new()));
        }
    }
    if let Some(events) = obj.get_mut("events").and_then(|v| v.as_array_mut()) {
        for ev in events {
            if let Some(ev_obj) = ev.as_object_mut() {
                for k in ["records", "entities"] {
                    if ev_obj.get(k).is_some_and(|v| v.is_null()) {
                        ev_obj.insert(k.to_string(), serde_json::Value::Array(Vec::new()));
                    }
                }
            }
        }
    }
    if let Some(dirs) = obj.get_mut("directives").and_then(|v| v.as_array_mut()) {
        for d in dirs {
            if let Some(d_obj) = d.as_object_mut() {
                if d_obj.get("records").is_some_and(|v| v.is_null()) {
                    d_obj.insert("records".to_string(), serde_json::Value::Array(Vec::new()));
                }
            }
        }
    }
    match obj.get_mut("facts") {
        Some(v) if v.is_null() => {
            *v = serde_json::Value::Object(serde_json::Map::new());
        }
        Some(serde_json::Value::Object(fmap)) => {
            for (_, fvals) in fmap.iter_mut() {
                if fvals.is_null() {
                    *fvals = serde_json::Value::Array(Vec::new());
                } else if let Some(arr) = fvals.as_array_mut() {
                    for fv in arr {
                        if let Some(fv_obj) = fv.as_object_mut() {
                            for k in ["records", "entities"] {
                                if fv_obj.get(k).is_some_and(|v| v.is_null()) {
                                    fv_obj
                                        .insert(k.to_string(), serde_json::Value::Array(Vec::new()));
                                }
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

pub(crate) fn parse_timeline_memory_json(raw: &str) -> serde_json::Result<TimelineMemory> {
    let mut val: serde_json::Value = serde_json::from_str(raw)?;
    normalize_timeline_memory_json_nulls(&mut val);
    serde_json::from_value(val)
}

fn parse_durable_extraction_payload(raw: &str) -> serde_json::Result<DurableExtractionPayload> {
    let mut val: serde_json::Value = serde_json::from_str(raw)?;
    if let Some(obj) = val.as_object_mut() {
        if obj.get("drops").is_some_and(|v| v.is_null()) {
            obj.insert("drops".to_string(), serde_json::Value::Array(Vec::new()));
        }
        match obj.get_mut("memory") {
            Some(m) if m.is_null() => {
                *m = serde_json::Value::Object(serde_json::Map::new());
            }
            Some(m) => normalize_timeline_memory_json_nulls(m),
            None => {}
        }
    }
    serde_json::from_value(val)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DurableExtractionPayload {
    #[serde(rename = "memory", default)]
    memory: TimelineMemory,
    #[serde(rename = "batches", default)]
    batches: usize,
    #[serde(rename = "failed", default)]
    failed: usize,
    #[serde(rename = "drops", default, skip_serializing_if = "Vec::is_empty")]
    drops: Vec<ConsolidateDrop>,
}

struct ExtractionSlot {
    done: bool,
    val: Extraction,
}

pub(crate) struct ExtractionRun {
    slots: Vec<(Mutex<ExtractionSlot>, Condvar)>,
    contexts: Vec<CallContext>,
    cancels: Vec<CancelHandle>,
    state: Mutex<RunState>,
    workers: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

struct RunState {
    next: usize,
    failed: usize,
    halted: bool,
    panicked: Option<String>,
}

fn should_abort_sibling_extractions(err: &ConsolidateError) -> bool {
    err.is_budget_cap()
        || err.is_step_aborted()
        || err.is_canceled()
        || err.is_deadline_exceeded()
}

impl ExtractionRun {
    pub fn wait(&self, i: usize) -> Extraction {
        let (lock, cvar) = &self.slots[i];
        let mut guard = lock.lock();
        while !guard.done {
            cvar.wait(&mut guard);
        }
        guard.val.clone()
    }

    pub fn get_completed(&self, i: usize) -> Extraction {
        self.slots[i].0.lock().val.clone()
    }

    pub fn extracted(&self, i: usize) -> bool {
        let guard = self.slots[i].0.lock();
        guard.done && guard.val.err.is_none()
    }

    pub fn halt(&self) {
        self.state.lock().halted = true;
    }

    pub fn drain(&self) {
        self.halt();
        let handles: Vec<_> = self.workers.lock().drain(..).collect();
        for h in handles {
            let _ = h.join();
        }
    }

    pub fn stop(&self) -> Option<String> {
        for c in &self.cancels {
            c.cancel();
        }
        let handles: Vec<_> = self.workers.lock().drain(..).collect();
        for h in handles {
            let _ = h.join();
        }
        self.state.lock().panicked.clone()
    }
}

fn start_extractions<F>(
    ctx: &CallContext,
    n: usize,
    parallel: usize,
    extract: F,
) -> Arc<ExtractionRun>
where
    F: Fn(&CallContext, usize) -> Extraction + Send + Sync + 'static,
{
    let workers_count = parallel.max(1).min(n);
    let mut slots = Vec::with_capacity(n);
    let mut contexts = Vec::with_capacity(n);
    let mut cancels = Vec::with_capacity(n);
    for _ in 0..n {
        slots.push((
            Mutex::new(ExtractionSlot {
                done: false,
                val: Extraction::default(),
            }),
            Condvar::new(),
        ));
        let (child_ctx, cancel_handle) = ctx.with_cancel();
        contexts.push(child_ctx);
        cancels.push(cancel_handle);
    }
    let run = Arc::new(ExtractionRun {
        slots,
        contexts,
        cancels,
        state: Mutex::new(RunState {
            next: 0,
            failed: n,
            halted: false,
            panicked: None,
        }),
        workers: Mutex::new(Vec::with_capacity(workers_count)),
    });
    let extract = Arc::new(extract);
    let mut handles = Vec::with_capacity(workers_count);
    for _ in 0..workers_count {
        let run_ref = run.clone();
        let extract_ref = extract.clone();
        handles.push(std::thread::spawn(move || loop {
            let i = {
                let mut st = run_ref.state.lock();
                if st.next >= st.failed || st.halted {
                    return;
                }
                let idx = st.next;
                st.next += 1;
                idx
            };
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                extract_ref(&run_ref.contexts[i], i)
            }));
            let x = match outcome {
                Ok(val) => val,
                Err(payload) => {
                    let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                        (*s).to_string()
                    } else if let Some(s) = payload.downcast_ref::<String>() {
                        s.clone()
                    } else {
                        "unknown panic".to_string()
                    };
                    let mut st = run_ref.state.lock();
                    if st.panicked.is_none() {
                        st.panicked = Some(msg);
                    }
                    Extraction {
                        err: Some(ConsolidateError::ExtractionPanic),
                        ..Extraction::default()
                    }
                }
            };
            if let Some(ref err) = x.err {
                if should_abort_sibling_extractions(err) {
                    let mut st = run_ref.state.lock();
                    if i < st.failed {
                        st.failed = i;
                        for c in &run_ref.cancels[i + 1..] {
                            c.cancel();
                        }
                    }
                }
            }
            let (lock, cvar) = &run_ref.slots[i];
            {
                let mut slot = lock.lock();
                slot.val = x;
                slot.done = true;
            }
            cvar.notify_all();
        }));
    }
    *run.workers.lock() = handles;
    run
}

const EXTRACTION_CACHE_SIZE: usize = 256;

#[derive(Default)]
pub(crate) struct ExtractionCache {
    entries: Mutex<VecDeque<(String, Extraction)>>,
}

impl ExtractionCache {
    pub fn len(&self) -> usize {
        self.entries.lock().len()
    }

    pub fn take(&self, key: &str) -> Option<Extraction> {
        let mut guard = self.entries.lock();
        let pos = guard.iter().position(|(k, _)| k == key)?;
        guard.remove(pos).map(|(_, x)| x)
    }

    pub fn put(&self, key: String, x: Extraction) {
        let mut guard = self.entries.lock();
        if let Some(pos) = guard.iter().position(|(k, _)| k == &key) {
            guard.remove(pos);
        }
        guard.push_front((key, x));
        while guard.len() > EXTRACTION_CACHE_SIZE {
            guard.pop_back();
        }
    }
}

#[allow(dead_code)]
pub(crate) fn extraction_key(spec: &FoldSpec, dropping: bool, batch: &[PendingRecord]) -> String {
    extraction_key_with_model(spec, "", dropping, batch)
}

pub(crate) fn extraction_key_with_model(
    spec: &FoldSpec,
    model_sig: &str,
    dropping: bool,
    batch: &[PendingRecord],
) -> String {
    let mut cleaned: Vec<PendingRecord> = batch.to_vec();
    for r in &mut cleaned {
        r.checkpoint = 0;
        r.batch_start = false;
    }
    #[derive(Serialize)]
    struct KeyEnvelope<'a> {
        #[serde(rename = "modelSig", skip_serializing_if = "str::is_empty")]
        model_sig: &'a str,
        #[serde(rename = "system")]
        system: &'a str,
        #[serde(rename = "prompt")]
        prompt: String,
        #[serde(rename = "untitled")]
        untitled: &'a str,
        #[serde(rename = "dropping")]
        dropping: bool,
        #[serde(rename = "records")]
        records: &'a [PendingRecord],
    }
    let empty_mem = TimelineMemory::default();
    let env = KeyEnvelope {
        model_sig,
        system: &spec.system,
        prompt: (spec.prompt)(&empty_mem, &cleaned),
        untitled: &spec.untitled,
        dropping,
        records: &cleaned,
    };
    let raw = serde_json::to_string(&env).unwrap_or_default();
    let escaped = go_escape_json_html(&raw);
    sha256_hex(&escaped)
}

impl Engine {
    pub(crate) fn extraction_fold(&self) -> FoldSpec {
        let texts = self.prompts();
        let heading = texts.text("consolidation.records.heading", &[]);
        let cut = self.role_reading().cut_short(&texts);
        let system = texts.text("consolidation.instructions", &[("cut", cut.as_str())]);
        let untitled = texts.text("consolidation.thread.untitled", &[]);
        FoldSpec {
            system,
            prompt: Arc::new(move |_, batch| batch_section(&heading, batch)),
            entities: true,
            untitled,
        }
    }

    pub(crate) fn batch_spec(&self, mut spec: FoldSpec, batch: &[PendingRecord]) -> FoldSpec {
        if !batch.is_empty() && batch[0].span.is_some() && self.role_reading().session_full {
            spec.system = self
                .prompts()
                .text("consolidation.instructions", &[("cut", "")]);
        }
        spec
    }

    pub(crate) fn plan_extractions(
        &self,
        _ctx: &CallContext,
        model: Option<&dyn Completer>,
        pending: &[PendingRecord],
        chars: usize,
        limit: usize,
        flush: bool,
    ) -> Result<Vec<Vec<PendingRecord>>, ConsolidateError> {
        let Some(ref store) = self.store else {
            return Ok(layered_batches(pending, chars, limit, flush));
        };
        let groups = store.extraction_groups(pending)?;
        if groups.is_empty() {
            return Ok(layered_batches(pending, chars, limit, flush));
        }
        let mut cached: std::collections::HashMap<String, Option<Vec<PendingRecord>>> =
            std::collections::HashMap::new();
        let spec = self.extraction_fold();
        let msig = model_signature(model);
        for (key, group) in groups {
            let bspec = self.batch_spec(spec.clone(), &group);
            if key != extraction_key_with_model(&bspec, &msig, false, &group) {
                continue;
            }
            for p in &group {
                cached.insert(p.id.clone(), Some(group.clone()));
            }
        }
        if cached.is_empty() {
            return Ok(layered_batches(pending, chars, limit, flush));
        }
        let mut batches: Vec<Vec<PendingRecord>> = Vec::new();
        let mut fresh: Vec<PendingRecord> = Vec::new();
        for p in pending {
            if cached.contains_key(&p.id) {
                let Some(group) = cached.get(&p.id).and_then(|g| g.clone()) else {
                    continue;
                };
                let rem = limit.saturating_sub(batches.len());
                batches.extend(layered_batches(&fresh, chars, rem, true));
                if batches.len() == limit {
                    return Ok(batches);
                }
                batches.push(group.clone());
                if batches.len() == limit {
                    return Ok(batches);
                }
                for r in &group {
                    cached.insert(r.id.clone(), None);
                }
                fresh.clear();
            } else {
                fresh.push(p.clone());
            }
        }
        let rem = limit.saturating_sub(batches.len());
        batches.extend(layered_batches(&fresh, chars, rem, flush));
        Ok(batches)
    }

    pub(crate) fn extract_batches(
        &self,
        ctx: &CallContext,
        job: &Arc<FoldJob>,
        model: Arc<dyn Completer>,
        head: &TimelineState,
        batches: &[Vec<PendingRecord>],
        parallel: usize,
    ) -> (Arc<ExtractionRun>, Vec<String>)
    where
        Self: Sized,
    {
        let dropping = self.drop_due(head);
        let base_spec = self.extraction_fold();
        let msig = model.name().unwrap_or_else(|| "Completer".to_string());
        let mut specs = Vec::with_capacity(batches.len());
        let mut keys = Vec::with_capacity(batches.len());
        for (i, batch) in batches.iter().enumerate() {
            let s = self.batch_spec(base_spec.clone(), batch);
            let k = extraction_key_with_model(&s, &msig, i == 0 && dropping, batch);
            specs.push(s);
            keys.push(k);
        }

        // Capture lightweight handles needed by parallel extraction threads.
        let store = self.store.clone();
        let extractions = self.extractions.clone();
        let head_model_errors = head.model_errors;
        let head_first_error = head.first_model_error;
        let clock_now = self.now();
        let batches_vec = batches.to_vec();
        let keys_clone = keys.clone();
        let job_ref = job.clone();

        let run = start_extractions(ctx, batches.len(), parallel, move |tctx, i| {
            let key = &keys_clone[i];
            if let Some(mut kept) = extractions.take(key) {
                kept.reused = true;
                return kept;
            }
            let mut x = Extraction::default();
            let spec = &specs[i];
            let batch = &batches_vec[i];
            if let Some(ref st) = store {
                if let Ok(Some(rec)) = st.load_extraction(key) {
                    if let Ok(dp) = parse_durable_extraction_payload(&rec.payload_json)
                    {
                        let mut dropped = 0usize;
                        for d in &dp.drops {
                            dropped += d.records;
                        }
                        x.state = TimelineState {
                            memory: dp.memory,
                            batches: dp.batches,
                            failed: dp.failed,
                            ..TimelineState::default()
                        };
                        x.result = ConsolidateResult {
                            drops: dp.drops,
                            dropped,
                            ..ConsolidateResult::default()
                        };
                        x.reused = true;
                        return x;
                    }
                }
            }
            x.state = TimelineState {
                memory: empty_timeline_state().memory,
                model_errors: head_model_errors,
                first_model_error: head_first_error,
                ..TimelineState::default()
            };
            let temp_engine = Engine {
                store: store.clone(),
                ..Engine::default()
            };
            let now_val = clock_now;
            temp_engine.set_clock(Arc::new(move || now_val));
            let res = if i == 0 && dropping {
                temp_engine.fold_dropping(
                    tctx,
                    &job_ref,
                    model.as_ref(),
                    spec,
                    &mut x.state,
                    batch,
                    &mut x.result,
                )
            } else {
                temp_engine.fold_timelines(
                    tctx,
                    &job_ref,
                    model.as_ref(),
                    spec,
                    &mut x.state,
                    batch,
                    true,
                    &mut x.result,
                )
            };
            if let Err(err) = res {
                x.err = Some(err);
                return x;
            }
            if x.result.drops.is_empty() && x.state.failed == 0 {
                let unm = x.unmetered();
                if let Some(ref st) = store {
                    let dp = DurableExtractionPayload {
                        memory: unm.state.memory.clone(),
                        batches: unm.state.batches,
                        failed: unm.state.failed,
                        drops: Vec::new(),
                    };
                    if let Ok(raw_dp) = serde_json::to_string(&dp) {
                        let span_ids: Vec<String> =
                            if !batch.is_empty() && batch[0].span.is_some() {
                                batch.iter().map(|p| p.id.clone()).collect()
                            } else {
                                Vec::new()
                            };
                        let has_spans = !span_ids.is_empty();
                        if let Err(save_err) = st.save_extraction(DurableExtraction {
                            span_ids,
                            cache_key: key.clone(),
                            source_id: batch_primary_source_id(batch),
                            model_sig: msig.clone(),
                            records_json: marshal_batch_records_json(batch),
                            payload_json: raw_dp,
                            created_at: String::new(),
                        }) {
                            if has_spans {
                                x.err = Some(ConsolidateError::from(save_err));
                                return x;
                            }
                        }
                    }
                }
                extractions.put(key.clone(), unm);
            }
            x
        });

        (run, keys)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fold_layered(
        &self,
        ctx: &CallContext,
        job: &Arc<FoldJob>,
        model: Option<&dyn Completer>,
        req: &ConsolidateRequest,
        state: &mut TimelineState,
        token: &mut String,
        flush: bool,
        dirty: &mut bool,
        result: &mut ConsolidateResult,
        target_set: &HashMap<String, bool>,
    ) -> Result<Option<ConsolidateError>, ConsolidateError> {
        let settings = self.config.as_ref().unwrap();
        let eligible = pending_for_targets(&state.pending, target_set);
        if let Some(ref plan) = req.managed {
            let aliases = apply_maintenance(state, &eligible, plan)?;
            *dirty = true;
            result.managed_threads = aliases;
            result.folded += 1;
            return Ok(None);
        }
        let batches = self.plan_extractions(
            ctx,
            model,
            &eligible,
            settings.batch_characters,
            req.max_batches,
            flush,
        )?;
        if batches.is_empty() {
            return Ok(None);
        }
        let model_arc = self
            .models
            .consolidator
            .clone()
            .or_else(|| self.models.planner.clone())
            .ok_or_else(|| {
                ConsolidateError::Config(
                    "timelines consolidation requires an overlay store and a completion model"
                        .to_string(),
                )
            })?;
        *dirty = true;
        let (run, keys) =
            self.extract_batches(ctx, job, model_arc, state, &batches, settings.parallel);
        let mut metered = 0usize;
        let meter = |x: &Extraction,
                     st: &mut TimelineState,
                     res: &mut ConsolidateResult,
                     metered_cnt: &mut usize| {
            st.calls += x.state.calls;
            res.extract_calls += x.state.calls;
            st.usage.add(x.state.usage);
            res.usage.add(x.result.usage);
            res.model_ms += x.result.model_ms;
            if x.reused {
                res.extractions_reused += 1;
            }
            *metered_cnt += 1;
        };

        let mut linker = self.new_linker();
        let mut linked = 0usize;
        let mut fold_err: Option<ConsolidateError> = None;
        let mut extract_err: Option<ConsolidateError> = None;
        let mut i = 0usize;
        while i < batches.len() {
            let end = turn_group_end(&batches, i);
            let wait_start = Instant::now();
            let mut group_xs = Vec::with_capacity(end - i);
            for j in i..end {
                let part = run.wait(j);
                meter(&part, state, result, &mut metered);
                if let Some(ref e) = part.err {
                    fold_err = Some(e.clone());
                    extract_err = Some(e.clone());
                    break;
                }
                group_xs.push(part);
            }
            if let Some(ref mut t) = result.timings {
                t.extract_ms += wait_start.elapsed().as_micros() as f64 / 1000.0;
            }
            if extract_err.is_some() {
                break;
            }
            let (x, batch, parts) = join_turn(&group_xs, &batches[i..end]);
            let link_start = Instant::now();
            let link_res =
                linker.link_parts(ctx, job, state, &x.state.memory, result, parts.as_ref());
            if let Some(ref mut t) = result.timings {
                t.link_ms += link_start.elapsed().as_micros() as f64 / 1000.0;
            }
            let (memory, counts) = match link_res {
                Ok(pair) => pair,
                Err(err) => {
                    let (fe, counted) = link_stopped(ctx, err, result);
                    if counted {
                        self.count_failure(&mut state.link_errors, &mut state.first_link_error);
                    }
                    fold_err = Some(fe);
                    break;
                }
            };

            let mut candidate = state.clone();
            let mut candidate_result = result.clone();
            apply_linked(
                &mut candidate,
                memory,
                &x,
                counts,
                &batch,
                target_set,
                &mut candidate_result,
            );
            for j in i..end {
                for p in &batches[j] {
                    if p.span.is_none() || p.source_id.is_empty() {
                        continue;
                    }
                    let mut prog = candidate
                        .source_processed
                        .get(&p.id)
                        .cloned()
                        .unwrap_or_default();
                    if prog.failed {
                        prog.read_status = "failed".to_string();
                    } else {
                        prog.extraction_key = keys[j].clone();
                        prog.read_status = "extracted".to_string();
                    }
                    candidate.source_processed.insert(p.id.clone(), prog);
                }
            }

            let mut pending_backfills = Vec::new();
            if counts.fallback && self.store.is_some() && i < keys.len() {
                pending_backfills.push(LinkBackfillRecord {
                    backfill_id: String::new(),
                    scope_key: String::new(),
                    scope_json: String::new(),
                    extraction_key: keys[i..end].join("/"),
                    source_id: batch_primary_source_id(&batch),
                    records_json: marshal_batch_records_json(&batch),
                    batch_memory_json: marshal_batch_records_json(&x.state.memory),
                    status: "pending".to_string(),
                    reason: "jev_conservative_fallback".to_string(),
                    created_at: String::new(),
                    verified_at: String::new(),
                });
            }

            let save_start = Instant::now();
            let save_res = if let Some(c_err) = ctx.err() {
                Err(ConsolidateError::Llm(c_err))
            } else {
                candidate
                    .bind_identities(req.scope.clone(), token)
                    .map_err(ConsolidateError::from)
                    .and_then(|()| {
                        self.overlay
                            .as_ref()
                            .unwrap()
                            .save_timelines_and_enqueue_backfills(
                                self.store.as_deref(),
                                req.scope.clone(),
                                token,
                                candidate.clone(),
                                &pending_backfills,
                            )
                            .map_err(ConsolidateError::from)
                    })
            };
            if let Some(ref mut t) = result.timings {
                t.save_ms += save_start.elapsed().as_micros() as f64 / 1000.0;
            }
            let saved = match save_res {
                Ok(tok) => tok,
                Err(err) => {
                    if ctx.is_cancelled() {
                        fold_err = Some(err);
                        break;
                    }
                    if let Some(panicked) = run.stop() {
                        panic!("{panicked}");
                    }
                    return Err(err);
                }
            };
            *state = candidate;
            *result = candidate_result;
            linked = end;
            i = end;
            if !pending_backfills.is_empty() {
                result.backfills_queued += pending_backfills.len();
            }
            *token = saved;
            *dirty = false;
        }

        let keep = !keys.is_empty()
            && fold_err.is_some()
            && !extract_err
                .as_ref()
                .is_some_and(|e| e.is_step_aborted());
        if keep {
            run.drain();
        }
        if let Some(panicked) = run.stop() {
            panic!("{panicked}");
        }
        for idx in metered..batches.len() {
            let x = run.get_completed(idx);
            meter(&x, state, result, &mut metered);
        }
        if let Some(ref ee) = extract_err {
            self.count_error(ctx, job, state, ee);
        }
        if keep {
            for idx in (linked..keys.len()).rev() {
                if run.extracted(idx) {
                    let x = run.get_completed(idx);
                    self.extractions.put(keys[idx].clone(), x.unmetered());
                }
            }
        }
        if fold_err.is_some() {
            *dirty = true;
        }
        Ok(fold_err)
    }
}
