use crate::compose::{clone_memory, compare_dates, sort_and_dedup_memory};
use crate::engine::{thread_text, ConsolidateResult, Engine};
use crate::fold::{bm25_top, lexical_tokens, same_directive, BM25Index};
use crate::interactions::turn_support;
use crate::layered::{outage_error, parse_timeline_memory_json, FoldJob};
use crate::{CallContext, ConsolidateError};
use horizon_llm::{
    jev_request_ordered, validate_answers, Decider, PromptSet, Question, MAX_JEV_REQUEST,
};
use horizon_safety::{
    author_excerpt, js_len, probability_order, stringify_json, Usage, SIMPLE_LISTING,
};
use horizon_store::{
    current_fact_index, event_threads, normalize_fact_value_chain, vector_dot, FactValue,
    PendingRecord, Scope, Thread, TimelineMemory, TimelineState,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinkItem {
    #[serde(rename = "id")]
    pub id: String,
    #[serde(rename = "text")]
    pub text: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinkState {
    #[serde(rename = "new")]
    pub new: Vec<LinkItem>,
    #[serde(rename = "candidates")]
    pub candidates: Vec<LinkItem>,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct LinkCounts {
    pub threads_linked: usize,
    pub threads_new: usize,
    pub keys_linked: usize,
    pub keys_new: usize,
    pub conflicts: usize,
    pub fallback: bool,
    pub lexical: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BackfillLinksResult {
    #[serde(rename = "verified")]
    pub verified: usize,
    #[serde(rename = "remaining")]
    pub remaining: usize,
    #[serde(rename = "threadsMerged")]
    pub threads_merged: usize,
    #[serde(rename = "keysMerged")]
    pub keys_merged: usize,
    #[serde(rename = "conflictsFound")]
    pub conflicts_found: usize,
    #[serde(rename = "linkCalls")]
    pub link_calls: usize,
    #[serde(rename = "usage")]
    pub usage: Usage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LinkKind {
    Thread,
    Key,
    Exact,
}

#[derive(Debug, Clone)]
pub(crate) struct LinkPair {
    pub kind: LinkKind,
    pub item: usize,
    pub candidate: usize,
    pub same: f64,
    pub contradicts: f64,
}

pub(crate) struct Linker<'a> {
    pub engine: &'a Engine,
    pub k: usize,
    pub texts: Arc<PromptSet>,
    pub vectors: HashMap<String, Vec<f32>>,
    pub cached_vectors_only: bool,
    pub embed_calls: usize,
}

impl Engine {
    pub(crate) fn new_linker(&self) -> Linker<'_> {
        let k = self
            .config
            .as_ref()
            .map(|c| {
                if c.link_candidates == 0 {
                    8
                } else {
                    c.link_candidates
                }
            })
            .unwrap_or(8);
        Linker {
            engine: self,
            k,
            texts: self.prompts(),
            vectors: HashMap::new(),
            cached_vectors_only: false,
            embed_calls: 0,
        }
    }

    pub fn backfill_degraded_links(
        &self,
        ctx: &CallContext,
        scope: &Scope,
    ) -> Result<BackfillLinksResult, ConsolidateError> {
        let (res, err) = self.backfill_degraded_links_outcome(ctx, scope);
        match err {
            Some(e) => Err(e),
            None => Ok(res),
        }
    }

    pub fn backfill_degraded_links_outcome(
        &self,
        ctx: &CallContext,
        scope: &Scope,
    ) -> (BackfillLinksResult, Option<ConsolidateError>) {
        let mut out = BackfillLinksResult::default();
        match self.backfill_degraded_links_inner(ctx, scope, &mut out) {
            Ok(()) => (out, None),
            Err(err) => (out, Some(err)),
        }
    }

    fn backfill_degraded_links_inner(
        &self,
        ctx: &CallContext,
        scope: &Scope,
        out: &mut BackfillLinksResult,
    ) -> Result<(), ConsolidateError> {
        let (Some(ref store), Some(ref overlay)) = (&self.store, &self.overlay) else {
            return Ok(());
        };
        if self.models.judge.is_none() || store.read_only() || overlay.read_only() {
            return Ok(());
        }
        let pending = store.list_pending_link_backfills(scope.clone())?;
        if pending.is_empty() {
            return Ok(());
        }

        let _guard = self.lock_timelines(ctx, scope)?;

        let pending = store.list_pending_link_backfills(scope.clone())?;
        if pending.is_empty() {
            return Ok(());
        }
        let (mut state, token) = overlay.load_timelines(scope.clone())?;

        let mut linker = self.new_linker();
        let job = FoldJob::new(false, false);
        let mut dirty = false;
        let mut verified_keys = Vec::with_capacity(pending.len());
        let mut link_err: Option<ConsolidateError> = None;

        for (idx, rec) in pending.iter().enumerate() {
            let key = if rec.extraction_key.is_empty() {
                rec.backfill_id.clone()
            } else {
                rec.extraction_key.clone()
            };
            let batch_mem: TimelineMemory = match parse_timeline_memory_json(&rec.batch_memory_json)
            {
                Ok(m) => m,
                Err(u_err) => {
                    let _ = store.mark_link_backfill_corrupt(
                        scope.clone(),
                        &key,
                        &format!("invalid_batch_memory_json: {u_err}"),
                    );
                    continue;
                }
            };
            let batch_rec_set = collect_memory_record_ids(&batch_mem);
            match linker.reconcile_degraded_batch(ctx, &job, &mut state, &batch_mem, &batch_rec_set)
            {
                Ok((changed, t_merged, k_merged, c_found, l_res)) => {
                    out.link_calls += l_res.link_calls;
                    out.usage.add(l_res.usage);
                    if changed {
                        dirty = true;
                        out.threads_merged += t_merged;
                        out.keys_merged += k_merged;
                        out.conflicts_found += c_found;
                    }
                    verified_keys.push(key);
                }
                Err((j_err, l_res)) => {
                    out.link_calls += l_res.link_calls;
                    out.usage.add(l_res.usage);
                    link_err = Some(j_err);
                    out.remaining = pending.len() - idx;
                    break;
                }
            }
        }

        if dirty || !verified_keys.is_empty() {
            state.order_by_evidence();
            if let Err(s_err) = overlay.save_timelines_and_verify_backfills(
                Some(store),
                scope.clone(),
                &token,
                state,
                dirty,
                &verified_keys,
            ) {
                out.verified = 0;
                out.remaining = store.count_pending_link_backfills(scope.clone());
                return Err(ConsolidateError::from(s_err));
            }
            out.verified = verified_keys.len();
        }
        out.remaining = store.count_pending_link_backfills(scope.clone());
        if let Some(err) = link_err {
            return Err(err);
        }
        Ok(())
    }
}

pub(crate) fn latest_text(key: &str, values: &[FactValue]) -> String {
    let idx = current_fact_index(values);
    if idx >= 0 {
        format!("{key}: {}", values[idx as usize].value)
    } else {
        key.to_string()
    }
}

fn normalize_key_attr_stem(key: &str) -> String {
    let mut low = key.trim().to_lowercase();
    for sep in [" · ", " - ", " — ", ": ", "："] {
        if let Some(idx) = low.rfind(sep) {
            low = low[idx + sep.len()..].trim().to_string();
            break;
        }
    }
    low
}

fn conservative_overlap_score(a: &str, b: &str) -> f64 {
    let ta = lexical_tokens(a);
    let tb = lexical_tokens(b);
    if ta.is_empty() || tb.is_empty() {
        return 0.0;
    }
    let set_b: HashSet<&str> = tb.iter().map(|s| s.as_str()).collect();
    let inter = ta.iter().filter(|tok| set_b.contains(tok.as_str())).count();
    let denom = ta.len().min(tb.len());
    if denom == 0 {
        0.0
    } else {
        (inter as f64) / (denom as f64)
    }
}

fn apply_conservative_fallback_pairs(
    pairs: &mut [LinkPair],
    new_threads: &[String],
    batch_titles: &HashMap<String, String>,
    old_threads: &[String],
    old_titles: &HashMap<String, String>,
    batch: &TimelineMemory,
    m: &TimelineMemory,
) {
    for p in pairs {
        p.same = 0.0;
        p.contradicts = 0.0;
        match p.kind {
            LinkKind::Exact => {
                if p.item >= new_threads.len() {
                    let key_idx = p.item - new_threads.len();
                    if key_idx < batch.fact_order.len() {
                        let key = &batch.fact_order[key_idx];
                        let old_vals = m.facts.get(key).map(|v| v.as_slice()).unwrap_or(&[]);
                        let new_vals = batch.facts.get(key).map(|v| v.as_slice()).unwrap_or(&[]);
                        let old_idx = current_fact_index(old_vals);
                        let new_idx = current_fact_index(new_vals);
                        if old_idx >= 0
                            && new_idx >= 0
                            && old_vals[old_idx as usize].value.trim()
                                != new_vals[new_idx as usize].value.trim()
                        {
                            p.contradicts = 1.0;
                        }
                    }
                }
            }
            LinkKind::Thread => {
                if p.item < new_threads.len() && p.candidate < old_threads.len() {
                    let nt = batch_titles
                        .get(&new_threads[p.item])
                        .map(|s| s.trim().to_lowercase())
                        .unwrap_or_default();
                    let ot = old_titles
                        .get(&old_threads[p.candidate])
                        .map(|s| s.trim().to_lowercase())
                        .unwrap_or_default();
                    if !nt.is_empty()
                        && !ot.is_empty()
                        && (nt == ot
                            || nt.contains(&ot)
                            || ot.contains(&nt)
                            || conservative_overlap_score(&nt, &ot) >= 0.65)
                    {
                        p.same = 0.75;
                    }
                }
            }
            LinkKind::Key => {
                if p.item >= new_threads.len() && p.candidate >= old_threads.len() {
                    let key_idx = p.item - new_threads.len();
                    let cand_idx = p.candidate - old_threads.len();
                    if key_idx < batch.fact_order.len() && cand_idx < m.fact_order.len() {
                        let nk = &batch.fact_order[key_idx];
                        let ok = &m.fact_order[cand_idx];
                        let n_stem = normalize_key_attr_stem(nk);
                        let o_stem = normalize_key_attr_stem(ok);
                        if !n_stem.is_empty()
                            && n_stem == o_stem
                            && conservative_overlap_score(nk, ok) >= 0.5
                        {
                            p.same = 0.75;
                            let old_vals = m.facts.get(ok).map(|v| v.as_slice()).unwrap_or(&[]);
                            let new_vals = batch.facts.get(nk).map(|v| v.as_slice()).unwrap_or(&[]);
                            let old_idx = current_fact_index(old_vals);
                            let new_idx = current_fact_index(new_vals);
                            if old_idx >= 0
                                && new_idx >= 0
                                && old_vals[old_idx as usize].value.trim()
                                    != new_vals[new_idx as usize].value.trim()
                            {
                                p.contradicts = 1.0;
                            }
                        }
                    }
                }
            }
        }
    }
}

fn best_link(answers: &[f64]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, &p) in answers.iter().enumerate() {
        if p >= 0.5 {
            match best {
                None => best = Some(i),
                Some(b) if p > answers[b] => best = Some(i),
                _ => {}
            }
        }
    }
    best
}

fn keeps_pending(job: &FoldJob, err: &ConsolidateError, due: bool) -> bool {
    job.defers_links() && (outage_error(err) || !due)
}

fn collect_memory_record_ids(m: &TimelineMemory) -> HashSet<String> {
    let mut set = HashSet::new();
    for ev in &m.events {
        for rid in &ev.records {
            set.insert(rid.clone());
        }
    }
    for key in &m.fact_order {
        if let Some(vals) = m.facts.get(key) {
            for fv in vals {
                for rid in &fv.records {
                    set.insert(rid.clone());
                }
            }
        }
    }
    for d in &m.directives {
        for rid in &d.records {
            set.insert(rid.clone());
        }
    }
    set
}

fn intersects_set(ids: &[String], set: &HashSet<String>) -> bool {
    ids.iter().any(|id| set.contains(id))
}

impl Linker<'_> {
    pub(crate) fn link_context(
        &self,
        t: &Thread,
        m: &TimelineMemory,
        events: &[usize],
        fallback: &str,
    ) -> String {
        if t.title.is_empty() || events.is_empty() || !self.texts.default_topic_text() {
            return author_excerpt(fallback, SIMPLE_LISTING);
        }
        let mut first = events[0];
        let last = events[events.len() - 1];
        if !t.origin_record.is_empty() {
            for &i in events {
                if m.events[i].records.contains(&t.origin_record) {
                    first = i;
                    break;
                }
            }
        }
        let line = |i: usize| {
            let ev = &m.events[i];
            author_excerpt(&format!("{} {}", ev.date, ev.text), 172)
        };
        let mut text = format!(
            "Thread: {}\nOpening: {}",
            author_excerpt(&t.title, 100),
            line(first)
        );
        if last != first {
            text.push_str("\nLatest: ");
            text.push_str(&line(last));
        }
        author_excerpt(&text, SIMPLE_LISTING)
    }

    #[allow(dead_code)]
    pub(crate) fn link(
        &mut self,
        ctx: &CallContext,
        job: &FoldJob,
        state: &mut TimelineState,
        batch: &TimelineMemory,
        result: &mut ConsolidateResult,
    ) -> Result<(TimelineMemory, LinkCounts), ConsolidateError> {
        self.link_parts(ctx, job, state, batch, result, None)
    }

    pub(crate) fn link_parts(
        &mut self,
        ctx: &CallContext,
        job: &FoldJob,
        state: &mut TimelineState,
        batch: &TimelineMemory,
        result: &mut ConsolidateResult,
        parts: Option<&HashMap<String, usize>>,
    ) -> Result<(TimelineMemory, LinkCounts), ConsolidateError> {
        let m = state.memory.clone();
        let (new_threads, new_events) = event_threads(batch);
        let (old_threads, old_events) = event_threads(&m);
        let mut titles = HashMap::new();
        let mut fresh_meta = HashMap::new();
        for t in &batch.threads {
            fresh_meta.insert(t.id.clone(), t.clone());
            titles.insert(t.id.clone(), t.title.clone());
        }
        let mut old_titles = HashMap::new();
        let mut old_meta = HashMap::new();
        for t in &m.threads {
            old_titles.insert(t.id.clone(), t.title.clone());
            old_meta.insert(t.id.clone(), t.clone());
        }

        let mut news = Vec::new();
        let mut cands = Vec::new();
        let mut thread_queries = Vec::new();
        let mut thread_docs = Vec::new();
        let mut key_queries = Vec::new();
        let mut key_docs = Vec::new();

        for id in &new_threads {
            let evs = new_events.get(id).map(|v| v.as_slice()).unwrap_or(&[]);
            let title = titles.get(id).map(|s| s.as_str()).unwrap_or("");
            let text = thread_text(&self.texts, title, batch, evs);
            let meta = fresh_meta.get(id).cloned().unwrap_or_default();
            news.push(LinkItem {
                id: format!("n{}", news.len() + 1),
                text: self.link_context(&meta, batch, evs, &text),
            });
            thread_queries.push(text);
        }
        for key in &batch.fact_order {
            let vals = batch.facts.get(key).map(|v| v.as_slice()).unwrap_or(&[]);
            let text = latest_text(key, vals);
            news.push(LinkItem {
                id: format!("n{}", news.len() + 1),
                text: author_excerpt(&text, SIMPLE_LISTING),
            });
        }
        for id in &old_threads {
            let evs = old_events.get(id).map(|v| v.as_slice()).unwrap_or(&[]);
            let title = old_titles.get(id).map(|s| s.as_str()).unwrap_or("");
            let text = thread_text(&self.texts, title, &m, evs);
            let meta = old_meta.get(id).cloned().unwrap_or_default();
            cands.push(LinkItem {
                id: id.clone(),
                text: self.link_context(&meta, &m, evs, &text),
            });
            thread_docs.push(text);
        }
        let mut stored = HashMap::new();
        for (i, key) in m.fact_order.iter().enumerate() {
            let vals = m.facts.get(key).map(|v| v.as_slice()).unwrap_or(&[]);
            let text = latest_text(key, vals);
            stored.insert(key.clone(), i);
            cands.push(LinkItem {
                id: format!("K{}", i + 1),
                text: author_excerpt(&text, SIMPLE_LISTING),
            });
            key_docs.push(text);
        }
        let mut query_idx_map = HashMap::new();
        for (j, key) in batch.fact_order.iter().enumerate() {
            if !stored.contains_key(key) {
                query_idx_map.insert(j, key_queries.len());
                let vals = batch.facts.get(key).map(|v| v.as_slice()).unwrap_or(&[]);
                key_queries.push(latest_text(key, vals));
            }
        }

        let (thread_ranks, threads_lexical) = self.rank(ctx, &thread_queries, &thread_docs)?;
        let (key_ranks, keys_lexical) = self.rank(ctx, &key_queries, &key_docs)?;
        let mut counts = LinkCounts {
            lexical: threads_lexical || keys_lexical,
            ..LinkCounts::default()
        };

        let mut pairs: Vec<LinkPair> = Vec::new();
        let mut thread_pair_idxs: Vec<Vec<usize>> = vec![Vec::new(); new_threads.len()];
        let mut key_pair_idxs: Vec<Vec<usize>> = vec![Vec::new(); batch.fact_order.len()];

        for (i, ranked) in thread_ranks.iter().enumerate() {
            for &c in ranked {
                let idx = pairs.len();
                pairs.push(LinkPair {
                    kind: LinkKind::Thread,
                    item: i,
                    candidate: c,
                    same: 0.0,
                    contradicts: 0.0,
                });
                thread_pair_idxs[i].push(idx);
            }
        }
        for (j, key) in batch.fact_order.iter().enumerate() {
            let item = new_threads.len() + j;
            if let Some(&at) = stored.get(key) {
                let idx = pairs.len();
                pairs.push(LinkPair {
                    kind: LinkKind::Exact,
                    item,
                    candidate: old_threads.len() + at,
                    same: 0.0,
                    contradicts: 0.0,
                });
                key_pair_idxs[j].push(idx);
            } else if let Some(&qi) = query_idx_map.get(&j) {
                for &c in &key_ranks[qi] {
                    let idx = pairs.len();
                    pairs.push(LinkPair {
                        kind: LinkKind::Key,
                        item,
                        candidate: old_threads.len() + c,
                        same: 0.0,
                        contradicts: 0.0,
                    });
                    key_pair_idxs[j].push(idx);
                }
            }
        }

        let local_start = cands.len();
        let mut local_pair_idxs: Vec<Vec<usize>> = vec![Vec::new(); new_threads.len()];
        if let Some(parts_map) = parts {
            if self.engine.models.judge.is_some() {
                for (i, id) in new_threads.iter().enumerate() {
                    for c in bm25_top(&thread_queries[..i], &thread_queries[i], self.k.min(3)) {
                        if parts_map.get(id) == parts_map.get(&new_threads[c]) {
                            continue;
                        }
                        let idx = pairs.len();
                        pairs.push(LinkPair {
                            kind: LinkKind::Thread,
                            item: i,
                            candidate: local_start + c,
                            same: 0.0,
                            contradicts: 0.0,
                        });
                        local_pair_idxs[i].push(idx);
                    }
                    cands.push(news[i].clone());
                }
            }
        }

        if !pairs.is_empty() {
            if self.engine.models.judge.is_none() {
                counts.fallback = true;
                apply_conservative_fallback_pairs(
                    &mut pairs,
                    &new_threads,
                    &titles,
                    &old_threads,
                    &old_titles,
                    batch,
                    &m,
                );
            } else if let Err(err) = self.judge(ctx, job, &news, &cands, &mut pairs, state, result)
            {
                if ctx.is_cancelled()
                    || err.is_step_aborted()
                    || keeps_pending(job, &err, self.engine.link_due(state))
                {
                    return Err(err);
                }
                counts.fallback = true;
                apply_conservative_fallback_pairs(
                    &mut pairs,
                    &new_threads,
                    &titles,
                    &old_threads,
                    &old_titles,
                    batch,
                    &m,
                );
            }
        }

        let mut out = clone_memory(&m);
        let mut thread_of: HashMap<String, String> = HashMap::new();
        let mut founders: HashMap<usize, Thread> = HashMap::new();

        for (i, id) in new_threads.iter().enumerate() {
            let mut fresh = fresh_meta.get(id).cloned().unwrap_or_default();
            if let Some(evs) = new_events.get(id) {
                if let Some(&first_ev_idx) = evs.first() {
                    if let Some(first_rec) = batch.events[first_ev_idx].records.first() {
                        fresh.origin_record = first_rec.clone();
                    }
                }
            }
            let mut continuation = Thread::default();
            let mut best_same = 0.0f64;
            let mut same_tie = false;
            for &p_idx in &thread_pair_idxs[i] {
                let p = &pairs[p_idx];
                if p.same < 0.5 {
                    continue;
                }
                let old = old_meta
                    .get(&old_threads[p.candidate])
                    .cloned()
                    .unwrap_or_default();
                if p.same > best_same {
                    continuation = old;
                    best_same = p.same;
                    same_tie = false;
                } else if p.same == best_same && continuation.id != old.id {
                    same_tie = true;
                }
            }
            if !continuation.id.is_empty() && !same_tie {
                if continuation.origin_record.is_empty() {
                    if let Some(evs) = old_events.get(&continuation.id) {
                        if let Some(&first_idx) = evs.first() {
                            if let Some(first_rec) = m.events[first_idx].records.first() {
                                continuation.origin_record = first_rec.clone();
                                for t in &mut out.threads {
                                    if t.id == continuation.id {
                                        t.origin_record = continuation.origin_record.clone();
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                thread_of.insert(id.clone(), continuation.id);
                counts.threads_linked += 1;
                continue;
            }
            if parts.is_some() && !counts.fallback && best_same == 0.0 {
                let mut prior = Thread::default();
                let mut score = 0.0f64;
                for &p_idx in &local_pair_idxs[i] {
                    let p = &pairs[p_idx];
                    let Some(founder) = founders.get(&(p.candidate - local_start)) else {
                        continue;
                    };
                    if p.kind != LinkKind::Thread || p.same < 0.5 || founder.id.is_empty() {
                        continue;
                    }
                    if p.same > score {
                        prior = founder.clone();
                        score = p.same;
                    } else if p.same == score {
                        prior = Thread::default();
                    }
                }
                if !prior.id.is_empty() {
                    thread_of.insert(id.clone(), prior.id);
                    counts.threads_linked += 1;
                    continue;
                }
            }
            fresh.id = out.allocate_thread_id();
            founders.insert(i, fresh.clone());
            thread_of.insert(id.clone(), fresh.id.clone());
            out.threads.push(fresh);
            counts.threads_new += 1;
        }

        for ev in &batch.events {
            let mut nev = ev.clone();
            nev.thread = thread_of.get(&ev.thread).cloned().unwrap_or_default();
            out.events.push(nev);
        }

        let records_map: HashMap<String, PendingRecord> = state
            .pending
            .iter()
            .map(|r| (r.id.clone(), r.clone()))
            .collect();
        let support = turn_support(&batch.events, &records_map, &thread_of);

        for (j, key) in batch.fact_order.iter().enumerate() {
            let mut values = batch.facts.get(key).cloned().unwrap_or_default();
            for v in &mut values {
                let t = support(&v.records);
                if !t.is_empty() {
                    v.thread = t;
                }
            }
            let mut target = String::new();
            let mut contradicts = 0.0f64;
            let ps = &key_pair_idxs[j];
            if !ps.is_empty() && pairs[ps[0]].kind == LinkKind::Exact {
                target = key.clone();
                contradicts = pairs[ps[0]].contradicts;
            } else {
                let answers: Vec<f64> = ps.iter().map(|&idx| pairs[idx].same).collect();
                if let Some(b) = best_link(&answers) {
                    let chosen = &pairs[ps[b]];
                    target = m.fact_order[chosen.candidate - old_threads.len()].clone();
                    contradicts = chosen.contradicts;
                }
            }
            if target.is_empty() {
                out.fact_order.push(key.clone());
                out.facts
                    .insert(key.clone(), normalize_fact_value_chain(&values));
                counts.keys_new += 1;
                continue;
            }
            counts.keys_linked += 1;
            if contradicts >= 0.5 {
                counts.conflicts += 1;
                for v in &mut values {
                    v.conflict = true;
                }
            }
            let mut combined = out.facts.remove(&target).unwrap_or_default();
            combined.extend(values);
            out.facts
                .insert(target, normalize_fact_value_chain(&combined));
        }

        for d in &batch.directives {
            let mut nd = d.clone();
            let t = support(&nd.records);
            if !t.is_empty() {
                nd.thread = t;
            }
            if !out.directives.iter().any(|old| same_directive(old, &nd)) {
                out.directives.push(nd);
            }
        }

        Ok((out, counts))
    }

    #[allow(clippy::type_complexity)]
    fn reconcile_degraded_batch(
        &mut self,
        ctx: &CallContext,
        job: &FoldJob,
        state: &mut TimelineState,
        _batch_mem: &TimelineMemory,
        batch_rec_set: &HashSet<String>,
    ) -> Result<(bool, usize, usize, usize, ConsolidateResult), (ConsolidateError, ConsolidateResult)>
    {
        let mut res = ConsolidateResult::default();
        let m = state.memory.clone();
        let (all_threads, events_by_thread) = event_threads(&m);
        let mut thread_by_id = HashMap::new();
        for t in &m.threads {
            thread_by_id.insert(t.id.clone(), t.clone());
        }
        let mut cand_thread_ids = Vec::new();
        let mut batch_thread_ids = Vec::new();
        for tid in &all_threads {
            let ev_idxs = events_by_thread
                .get(tid)
                .map(|v| v.as_slice())
                .unwrap_or(&[]);
            if ev_idxs.is_empty() {
                continue;
            }
            let first_ev = &m.events[ev_idxs[0]];
            if intersects_set(&first_ev.records, batch_rec_set) {
                batch_thread_ids.push(tid.clone());
            } else {
                cand_thread_ids.push(tid.clone());
            }
        }

        let mut cand_keys = Vec::new();
        let mut batch_keys = Vec::new();
        let mut exact_check_keys = Vec::new();
        for key in &m.fact_order {
            let vals = m.facts.get(key).map(|v| v.as_slice()).unwrap_or(&[]);
            if vals.is_empty() {
                continue;
            }
            let first_from_batch = intersects_set(&vals[0].records, batch_rec_set);
            let any_from_batch = vals
                .iter()
                .any(|fv| intersects_set(&fv.records, batch_rec_set));
            if first_from_batch {
                batch_keys.push(key.clone());
            } else {
                cand_keys.push(key.clone());
                if any_from_batch && vals.len() >= 2 {
                    exact_check_keys.push(key.clone());
                }
            }
        }

        let mut news = Vec::new();
        let mut cands = Vec::new();
        let mut thread_queries = Vec::new();
        let mut thread_docs = Vec::new();
        let mut key_queries = Vec::new();
        let mut key_docs = Vec::new();

        for tid in &batch_thread_ids {
            let evs = events_by_thread.get(tid).unwrap();
            let th = thread_by_id.get(tid).unwrap();
            let txt = thread_text(&self.texts, &th.title, &m, evs);
            news.push(LinkItem {
                id: format!("n{}", news.len() + 1),
                text: self.link_context(th, &m, evs, &txt),
            });
            thread_queries.push(txt);
        }
        for key in &batch_keys {
            let vals = m.facts.get(key).unwrap();
            let txt = latest_text(key, vals);
            news.push(LinkItem {
                id: format!("n{}", news.len() + 1),
                text: author_excerpt(&txt, SIMPLE_LISTING),
            });
            key_queries.push(txt);
        }

        let exact_item_start = news.len();
        let mut exact_cand_indices = Vec::with_capacity(exact_check_keys.len());
        for key in &exact_check_keys {
            let vals = m.facts.get(key).unwrap();
            let mut batch_val = FactValue::default();
            let mut prior_vals = Vec::new();
            for fv in vals {
                if intersects_set(&fv.records, batch_rec_set) {
                    batch_val = fv.clone();
                } else {
                    prior_vals.push(fv.clone());
                }
            }
            if prior_vals.is_empty() {
                prior_vals = vals[..vals.len() - 1].to_vec();
                batch_val = vals[vals.len() - 1].clone();
            }
            news.push(LinkItem {
                id: format!("n{}", news.len() + 1),
                text: author_excerpt(&format!("{key}: {}", batch_val.value), SIMPLE_LISTING),
            });
            let exact_cand_idx = cands.len();
            cands.push(LinkItem {
                id: format!("E{}", exact_cand_idx + 1),
                text: author_excerpt(&latest_text(key, &prior_vals), SIMPLE_LISTING),
            });
            exact_cand_indices.push(exact_cand_idx);
        }

        let cand_thread_offset = cands.len();
        for tid in &cand_thread_ids {
            let evs = events_by_thread.get(tid).unwrap();
            let th = thread_by_id.get(tid).unwrap();
            let txt = thread_text(&self.texts, &th.title, &m, evs);
            cands.push(LinkItem {
                id: tid.clone(),
                text: self.link_context(th, &m, evs, &txt),
            });
            thread_docs.push(txt);
        }
        let cand_key_offset = cands.len();
        for (i, key) in cand_keys.iter().enumerate() {
            let vals = m.facts.get(key).unwrap();
            let txt = latest_text(key, vals);
            cands.push(LinkItem {
                id: format!("K{}", i + 1),
                text: author_excerpt(&txt, SIMPLE_LISTING),
            });
            key_docs.push(txt);
        }

        let (thread_ranks, _) = self
            .rank(ctx, &thread_queries, &thread_docs)
            .map_err(|e| (e, res.clone()))?;
        let (key_ranks, _) = self
            .rank(ctx, &key_queries, &key_docs)
            .map_err(|e| (e, res.clone()))?;

        let mut pairs = Vec::new();
        let mut t_pair_idxs = vec![Vec::new(); batch_thread_ids.len()];
        for (i, ranked) in thread_ranks.iter().enumerate() {
            for &c in ranked {
                let idx = pairs.len();
                pairs.push(LinkPair {
                    kind: LinkKind::Thread,
                    item: i,
                    candidate: cand_thread_offset + c,
                    same: 0.0,
                    contradicts: 0.0,
                });
                t_pair_idxs[i].push(idx);
            }
        }
        let mut k_pair_idxs = vec![Vec::new(); batch_keys.len()];
        for (j, ranked) in key_ranks.iter().enumerate() {
            let item = batch_thread_ids.len() + j;
            for &c in ranked {
                let idx = pairs.len();
                pairs.push(LinkPair {
                    kind: LinkKind::Key,
                    item,
                    candidate: cand_key_offset + c,
                    same: 0.0,
                    contradicts: 0.0,
                });
                k_pair_idxs[j].push(idx);
            }
        }
        let mut e_pair_idxs = Vec::with_capacity(exact_check_keys.len());
        for (j, &cand_idx) in exact_cand_indices.iter().enumerate() {
            let idx = pairs.len();
            pairs.push(LinkPair {
                kind: LinkKind::Exact,
                item: exact_item_start + j,
                candidate: cand_idx,
                same: 0.0,
                contradicts: 0.0,
            });
            e_pair_idxs.push(idx);
        }

        if pairs.is_empty() {
            return Ok((false, 0, 0, 0, res));
        }
        if let Err(err) = self.judge(ctx, job, &news, &cands, &mut pairs, state, &mut res) {
            return Err((err, res));
        }

        let mut changed = false;
        let mut threads_merged = 0usize;
        let mut keys_merged = 0usize;
        let mut conflicts_found = 0usize;
        let mut next = clone_memory(&m);

        let mut merge_thread_into = HashMap::new();
        for (i, btid) in batch_thread_ids.iter().enumerate() {
            let answers: Vec<f64> = t_pair_idxs[i].iter().map(|&idx| pairs[idx].same).collect();
            if let Some(b) = best_link(&answers) {
                let target_tid =
                    cand_thread_ids[pairs[t_pair_idxs[i][b]].candidate - cand_thread_offset].clone();
                merge_thread_into.insert(btid.clone(), target_tid);
                threads_merged += 1;
                changed = true;
            }
        }
        if !merge_thread_into.is_empty() {
            for ev in &mut next.events {
                if let Some(target) = merge_thread_into.get(&ev.thread) {
                    ev.thread = target.clone();
                }
            }
            next.reserve_thread_ids();
            next.threads
                .retain(|t| !merge_thread_into.contains_key(&t.id));
        }

        let mut removed_keys = HashSet::new();
        for (j, bkey) in batch_keys.iter().enumerate() {
            let answers: Vec<f64> = k_pair_idxs[j].iter().map(|&idx| pairs[idx].same).collect();
            if let Some(b) = best_link(&answers) {
                let chosen = &pairs[k_pair_idxs[j][b]];
                let target_key = cand_keys[chosen.candidate - cand_key_offset].clone();
                let mut vals = next.facts.remove(bkey).unwrap_or_default();
                if chosen.contradicts >= 0.5 {
                    conflicts_found += 1;
                    for v in &mut vals {
                        v.conflict = true;
                    }
                }
                let mut combined = next.facts.remove(&target_key).unwrap_or_default();
                combined.extend(vals);
                combined.sort_by(|a, b| compare_dates(&a.date, &b.date));
                next.facts.insert(target_key, combined);
                removed_keys.insert(bkey.clone());
                keys_merged += 1;
                changed = true;
            }
        }
        if !removed_keys.is_empty() {
            next.fact_order.retain(|k| !removed_keys.contains(k));
        }

        for (j, ekey) in exact_check_keys.iter().enumerate() {
            if pairs[e_pair_idxs[j]].contradicts >= 0.5 {
                if let Some(vals) = next.facts.get_mut(ekey) {
                    for (idx, fv) in vals.iter_mut().enumerate() {
                        if idx > 0
                            && intersects_set(&fv.records, batch_rec_set)
                            && !fv.conflict
                        {
                            fv.conflict = true;
                            conflicts_found += 1;
                            changed = true;
                        }
                    }
                }
            }
        }

        if changed {
            state.memory = sort_and_dedup_memory(&next);
        }
        Ok((changed, threads_merged, keys_merged, conflicts_found, res))
    }

    fn rank(
        &mut self,
        ctx: &CallContext,
        queries: &[String],
        docs: &[String],
    ) -> Result<(Vec<Vec<usize>>, bool), ConsolidateError> {
        let mut out = vec![Vec::new(); queries.len()];
        if queries.is_empty() || docs.is_empty() {
            return Ok((out, false));
        }
        if let Some(query_vectors) = self.embed(queries, false) {
            if let Some(doc_vectors) = self.embed(docs, true) {
                if !query_vectors.is_empty()
                    && !doc_vectors.is_empty()
                    && query_vectors[0].len() == doc_vectors[0].len()
                {
                    for (i, qv) in query_vectors.iter().enumerate() {
                        let mut order = Vec::new();
                        let mut scores = vec![0.0f64; doc_vectors.len()];
                        for (j, dv) in doc_vectors.iter().enumerate() {
                            scores[j] = vector_dot(qv, dv);
                            if scores[j] > 0.0 {
                                order.push(j);
                            }
                        }
                        order.sort_by(|&a, &b| probability_order(scores[a], scores[b]));
                        order.truncate(self.k);
                        out[i] = order;
                    }
                    return Ok((out, false));
                }
            }
        }
        if let Some(e) = ctx.err() {
            return Err(ConsolidateError::Llm(e));
        }
        let index = BM25Index::new(docs);
        for (i, q) in queries.iter().enumerate() {
            out[i] = index.top(q, self.k);
        }
        Ok((out, self.engine.embedding.is_some()))
    }

    fn embed(&mut self, texts: &[String], persist: bool) -> Option<Vec<Vec<f32>>> {
        let (Some(ref emb), Some(ref store)) = (&self.engine.embedding, &self.engine.store) else {
            return None;
        };
        let mut missing = Vec::new();
        let mut seen = HashSet::new();
        for text in texts {
            if !self.vectors.contains_key(text) && seen.insert(text.clone()) {
                missing.push(text.clone());
            }
        }
        if !missing.is_empty() {
            let vectors = if self.cached_vectors_only {
                store.cached_document_vectors(&missing, emb).ok()?
            } else {
                let v = store.document_vectors(&missing, emb, persist).ok()?;
                self.embed_calls += 1;
                v
            };
            if vectors.len() != missing.len() {
                return None;
            }
            for (text, vec_opt) in missing.into_iter().zip(vectors) {
                if let Some(vec) = vec_opt {
                    if !vec.is_empty() {
                        self.vectors.insert(text, vec);
                    }
                }
            }
        }
        let mut out = Vec::with_capacity(texts.len());
        let first_len = self.vectors.get(&texts[0]).map(|v| v.len()).unwrap_or(0);
        if first_len == 0 {
            return None;
        }
        for text in texts {
            let v = self.vectors.get(text)?;
            if v.len() != first_len {
                return None;
            }
            out.push(v.clone());
        }
        Some(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn judge(
        &self,
        ctx: &CallContext,
        job: &FoldJob,
        news: &[LinkItem],
        cands: &[LinkItem],
        pairs: &mut [LinkPair],
        state: &mut TimelineState,
        result: &mut ConsolidateResult,
    ) -> Result<(), ConsolidateError> {
        let limit = judge_question_limit(self.engine.models.judge.as_deref());
        let calls = pack_links(&self.texts, news, cands, pairs, limit);
        for call in calls {
            let answers = self.decide(ctx, job, &call.state, &call.questions, state, result)?;
            for (j, &pair_idx) in call.pair_indices.iter().enumerate() {
                let p = &mut pairs[pair_idx];
                match p.kind {
                    LinkKind::Thread => {
                        p.same = *answers.get(&format!("t{j}")).unwrap_or(&0.0);
                    }
                    LinkKind::Key => {
                        p.same = *answers.get(&format!("i{j}")).unwrap_or(&0.0);
                        p.contradicts = *answers.get(&format!("x{j}")).unwrap_or(&0.0);
                    }
                    LinkKind::Exact => {
                        p.contradicts = *answers.get(&format!("x{j}")).unwrap_or(&0.0);
                    }
                }
            }
        }
        Ok(())
    }

    fn decide(
        &self,
        ctx: &CallContext,
        job: &FoldJob,
        s: &LinkState,
        questions: &BTreeMap<String, Question>,
        state: &mut TimelineState,
        result: &mut ConsolidateResult,
    ) -> Result<HashMap<String, f64>, ConsolidateError> {
        let judge = self.engine.models.judge.as_ref().ok_or_else(|| {
            ConsolidateError::Config("layered consolidation requires a decision model".to_string())
        })?;
        let start = Instant::now();
        let state_val = serde_json::to_value(s).unwrap_or(serde_json::Value::Null);
        let res = judge.decide_ordered(ctx, &state_val, questions);
        result.model_ms += start.elapsed().as_micros() as f64 / 1000.0;
        result.link_calls += 1;
        match res {
            Ok((answers, usage)) => {
                job.answer();
                result.usage.add(usage);
                state.usage.add(usage);
                result
                    .link_usage
                    .get_or_insert_with(Usage::default)
                    .add(usage);
                let q_map: HashMap<String, Question> =
                    questions.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
                validate_answers(&answers, &q_map).map_err(ConsolidateError::Llm)?;
                Ok(answers)
            }
            Err(err) => {
                result.link_usage.get_or_insert_with(Usage::default);
                Err(ConsolidateError::Llm(err))
            }
        }
    }
}

pub fn judge_question_limit(judge: Option<&dyn Decider>) -> usize {
    match judge {
        Some(j) => j.max_questions().min(128),
        None => 128,
    }
}

pub(crate) fn thread_alias(mut i: usize) -> String {
    let mut chars = Vec::new();
    while i > 0 {
        let rem = ((i - 1) % 26) as u8;
        chars.push((b'A' + rem) as char);
        i = (i - 1) / 26;
    }
    chars.reverse();
    let s: String = chars.into_iter().collect();
    format!("T{s}")
}

pub(crate) fn pair_questions(
    texts: &PromptSet,
    kind: LinkKind,
    n: &str,
    c: &str,
    j: usize,
) -> BTreeMap<String, Question> {
    let make_question = |id: &str, yes: &str, no: &str| -> Question {
        let mut criteria = BTreeMap::new();
        criteria.insert("true".to_string(), texts.text(yes, &[]));
        criteria.insert("false".to_string(), texts.text(no, &[]));
        Question {
            question_type: "noul".to_string(),
            instructions: texts.text(id, &[("new", n), ("candidate", c)]),
            criteria,
        }
    };
    let contradicts = make_question(
        "judge.contradicts.question",
        "judge.contradicts.yes",
        "judge.contradicts.no",
    );
    let mut out = BTreeMap::new();
    match kind {
        LinkKind::Thread => {
            out.insert(
                format!("t{j}"),
                make_question(
                    "judge.continues.question",
                    "judge.continues.yes",
                    "judge.continues.no",
                ),
            );
        }
        LinkKind::Key => {
            out.insert(
                format!("i{j}"),
                make_question(
                    "judge.samekey.question",
                    "judge.samekey.yes",
                    "judge.samekey.no",
                ),
            );
            out.insert(format!("x{j}"), contradicts);
        }
        LinkKind::Exact => {
            out.insert(format!("x{j}"), contradicts);
        }
    }
    out
}

fn json_units<T: Serialize>(v: &T) -> usize {
    stringify_json(v).map(|s| js_len(&s)).unwrap_or(0)
}

pub(crate) struct LinkRequest {
    pub state: LinkState,
    pub questions: BTreeMap<String, Question>,
    pub pair_indices: Vec<usize>,
    pub size: usize,
    pub news: HashSet<usize>,
    pub cands: HashSet<usize>,
    pub threads: HashMap<usize, String>,
}

impl LinkRequest {
    fn candidate(&self, p: &LinkPair, mut c: LinkItem) -> LinkItem {
        if p.kind == LinkKind::Thread {
            if let Some(existing) = self.threads.get(&p.candidate) {
                c.id = existing.clone();
            } else {
                c.id = thread_alias(self.threads.len() + 1);
            }
        }
        c
    }
}

pub(crate) fn pack_links(
    texts: &PromptSet,
    news: &[LinkItem],
    cands: &[LinkItem],
    pairs: &[LinkPair],
    limit: usize,
) -> Vec<LinkRequest> {
    let empty_state = serde_json::to_value(LinkState::default()).unwrap_or_default();
    let empty = jev_request_ordered(&empty_state, &BTreeMap::new()).unwrap_or_default();
    let base = js_len(&empty);

    let cost = |call: &LinkRequest, p: &LinkPair| -> (usize, BTreeMap<String, Question>) {
        let cand = call.candidate(p, cands[p.candidate].clone());
        let questions = pair_questions(
            texts,
            p.kind,
            &news[p.item].id,
            &cand.id,
            call.pair_indices.len(),
        );
        let mut units = 0usize;
        if !call.news.contains(&p.item) {
            units += json_units(&news[p.item]) + 1;
        }
        if !call.cands.contains(&p.candidate) {
            units += json_units(&cand) + 1;
        }
        for (key, q) in &questions {
            units += json_units(key) + 1 + json_units(q) + 1;
        }
        (units, questions)
    };

    let mut calls: Vec<LinkRequest> = Vec::new();
    for (pair_idx, p) in pairs.iter().enumerate() {
        let mut append_to_last = false;
        let mut units = 0usize;
        let mut questions = BTreeMap::new();
        if let Some(last) = calls.last() {
            let (u, q) = cost(last, p);
            if last.questions.len() + q.len() <= limit && last.size + u <= MAX_JEV_REQUEST {
                append_to_last = true;
                units = u;
                questions = q;
            }
        }
        if !append_to_last {
            let fresh = LinkRequest {
                state: LinkState::default(),
                questions: BTreeMap::new(),
                pair_indices: Vec::new(),
                size: base,
                news: HashSet::new(),
                cands: HashSet::new(),
                threads: HashMap::new(),
            };
            let (u, q) = cost(&fresh, p);
            units = u;
            questions = q;
            calls.push(fresh);
        }
        let call = calls.last_mut().unwrap();
        if call.news.insert(p.item) {
            call.state.new.push(news[p.item].clone());
        }
        if call.cands.insert(p.candidate) {
            let cand = call.candidate(p, cands[p.candidate].clone());
            if p.kind == LinkKind::Thread {
                call.threads.insert(p.candidate, cand.id.clone());
            }
            call.state.candidates.push(cand);
        }
        call.questions.extend(questions);
        call.pair_indices.push(pair_idx);
        call.size += units;
    }
    calls
}
