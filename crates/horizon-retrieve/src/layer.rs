use crate::agent::{Agent, Message, View};
use crate::compose::{batch_request, current, judged_order, BatchState, JUDGE_BATCH};
use crate::judge::{JudgeCandidate, JUDGE_SOURCE};
use crate::pool::{mix_cues, SIMPLE_PAGE_BUDGET, SIMPLE_PAGE_SIZE};
use crate::simple::SimpleRun;
use crate::trace::{LayerTraceInput, TRACE_CANDIDATES, TRACE_COMPOSE, TRACE_JUDGE};
use crate::{CallContext, RetrieveError};
use horizon_consolidate::{bm25_top, item_id, layer_texts, value_text, Config as ConsolidateConfig};
use horizon_llm::{PromptSet, Question};
use horizon_safety::{js_len, js_slice, probability_order};
use horizon_store::{
    event_threads, load_evidence, project_timeline_memory, vector_dot, Evidence, IndexItem,
    Reference, Scope, StoreError, TimelineMemory, TimelineState, LAYER_EMBED_TEXT,
};
use std::collections::{BTreeMap, HashMap, HashSet};

const LAYER_INSTRUCTIONS: usize = 1500;
const LAYER_DIRECTORY: usize = 1500;
const LAYER_TIMELINES: usize = 3500;
const LAYER_THREAD: usize = 1500;
const LAYER_THREAD_FLOOR: usize = 300;
const LAYER_VALUES: usize = 1500;
const LAYER_NEAR_THREADS: usize = 12;
const LAYER_NEAR_VALUES: usize = 16;
const LAYER_LINKED: usize = 24;
const LAYER_SLACK: usize = 400;
const LAYER_EXPAND: usize = 8;

const INSTRUCTIONS_BLOCK: &str = "1-instructions";

#[derive(Debug, Clone, Default)]
pub(crate) struct LitSets {
    pub threads: Vec<String>,
    pub counts: HashMap<String, usize>,
    pub events: HashSet<usize>,
    pub values: Vec<String>,
}

fn light_up(m: &TimelineMemory, anchors: &HashSet<String>) -> LitSets {
    let mut threads = Vec::new();
    let mut counts = HashMap::new();
    let mut events = HashSet::new();
    let mut values = Vec::new();

    for (i, e) in m.events.iter().enumerate() {
        let n = e.records.iter().filter(|id| anchors.contains(*id)).count();
        if n == 0 {
            continue;
        }
        if !counts.contains_key(&e.thread) {
            threads.push(e.thread.clone());
        }
        *counts.entry(e.thread.clone()).or_insert(0) += n;
        events.insert(i);
    }
    for key in &m.fact_order {
        if let Some(fvs) = m.facts.get(key) {
            if fvs
                .iter()
                .any(|v| v.records.iter().any(|id| anchors.contains(id)))
            {
                values.push(key.clone());
            }
        }
    }
    LitSets {
        threads,
        counts,
        events,
        values,
    }
}

fn layer_order(
    topics: &[String],
    values: &[String],
    lit: &LitSets,
    thread_score: &HashMap<String, f64>,
    value_score: &HashMap<String, f64>,
) -> (Vec<String>, Vec<String>) {
    let yes = |list: &[String], score: &HashMap<String, f64>| -> Vec<String> {
        let mut out: Vec<String> = list
            .iter()
            .filter(|id| score.get(*id).copied().unwrap_or(0.0) >= 0.5)
            .cloned()
            .collect();
        out.sort_by(|a, b| {
            let sa = score.get(a).copied().unwrap_or(0.0);
            let sb = score.get(b).copied().unwrap_or(0.0);
            probability_order(sa, sb)
        });
        out
    };
    let below = |list: &[String], score: &HashMap<String, f64>| -> Vec<String> {
        list.iter()
            .filter(|id| score.get(*id).copied().unwrap_or(0.0) < 0.5)
            .cloned()
            .collect()
    };

    let mut lit_threads = below(&lit.threads, thread_score);
    lit_threads.sort_by(|a, b| {
        let ca = lit.counts.get(a).copied().unwrap_or(0);
        let cb = lit.counts.get(b).copied().unwrap_or(0);
        cb.cmp(&ca)
    });
    let mut threads_out = yes(topics, thread_score);
    threads_out.extend(lit_threads);

    let mut vals_out = yes(values, value_score);
    vals_out.extend(below(&lit.values, value_score));
    (threads_out, vals_out)
}

fn layer_candidates(
    lit: &LitSets,
    thread_ids: &[String],
    keys: &[String],
    near_threads: &[usize],
    near_values: &[usize],
) -> (Vec<String>, Vec<String>) {
    let mut topics = lit.threads.clone();
    let mut topic_set: HashSet<String> = topics.iter().cloned().collect();
    let mut values = lit.values.clone();
    let mut value_set: HashSet<String> = values.iter().cloned().collect();
    for &i in near_threads {
        if let Some(tid) = thread_ids.get(i) {
            if topic_set.insert(tid.clone()) {
                topics.push(tid.clone());
            }
        }
    }
    for &i in near_values {
        if let Some(k) = keys.get(i) {
            if value_set.insert(k.clone()) {
                values.push(k.clone());
            }
        }
    }
    (topics, values)
}

fn rank_directive_indices(
    m: &TimelineMemory,
    focus_records: &HashSet<String>,
    lit_records: &HashSet<String>,
    focus_titles: &[String],
) -> Vec<usize> {
    let n = m.directives.len();
    if n <= 1 {
        return (0..n).collect();
    }
    let focus_lower: Vec<String> = focus_titles
        .iter()
        .map(|ft| ft.trim().to_lowercase())
        .filter(|ft_lower| ft_lower.chars().count() >= 3)
        .collect();
    let has_overlap = |ids: &[String], set: &HashSet<String>| ids.iter().any(|id| set.contains(id));
    struct ScoredDirective<'a> {
        idx: usize,
        priority: i32,
        date: &'a str,
    }
    let mut scored: Vec<ScoredDirective<'_>> = m
        .directives
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let mut prio = 0i32;
            if has_overlap(&d.records, focus_records) {
                prio += 20;
            } else if has_overlap(&d.records, lit_records) {
                prio += 10;
            }
            if prio < 20 && !focus_lower.is_empty() {
                let text_lower = d.text.to_lowercase();
                for ft_lower in &focus_lower {
                    if text_lower.contains(ft_lower.as_str()) {
                        prio += 15;
                        break;
                    }
                }
            }
            ScoredDirective {
                idx: i,
                priority: prio,
                date: &d.date,
            }
        })
        .collect();
    scored.sort_by(|a, b| {
        b.priority
            .cmp(&a.priority)
            .then_with(|| b.date.cmp(a.date))
            .then_with(|| a.idx.cmp(&b.idx))
    });
    scored.into_iter().map(|s| s.idx).collect()
}

fn compose_layer(
    texts: &PromptSet,
    m: &TimelineMemory,
    thread_order: &[String],
    value_order: &[String],
    lit: &LitSets,
) -> Vec<IndexItem> {
    let (_, by) = event_threads(m);
    let mut blocks: Vec<IndexItem> = Vec::new();
    let mut add = |id: &str, text: String, items: Vec<String>, linked: &[String]| {
        let mut refs = Vec::new();
        let mut seen = HashSet::new();
        for rec in linked {
            if seen.insert(rec.clone()) {
                refs.push(Reference {
                    id: rec.clone(),
                    hash: String::new(),
                });
            }
        }
        let mut sources = refs.clone();
        if id == "2-topics" {
            for topic in &items {
                if let Some(ev_idxs) = by.get(topic) {
                    for &ei in ev_idxs {
                        for src in &m.events[ei].records {
                            if seen.insert(src.clone()) {
                                sources.push(Reference {
                                    id: src.clone(),
                                    hash: String::new(),
                                });
                            }
                        }
                    }
                }
            }
        }
        blocks.push(IndexItem {
            id: id.to_string(),
            kind: id.to_string(),
            title: String::new(),
            text,
            date: String::new(),
            records: refs,
            source_records: sources,
            items,
        });
    };

    let thread_titles: HashMap<&str, &str> = m
        .threads
        .iter()
        .map(|t| (t.id.as_str(), t.title.as_str()))
        .collect();
    let mut focus_recs = HashSet::new();
    let mut lit_recs = HashSet::new();
    let mut focus_titles = Vec::new();
    for (idx, tid) in thread_order.iter().enumerate() {
        if idx < 4 {
            if let Some(&title) = thread_titles.get(tid.as_str()) {
                focus_titles.push(title.to_string());
            }
            if let Some(evs) = by.get(tid) {
                for &ei in evs {
                    for r in &m.events[ei].records {
                        focus_recs.insert(r.clone());
                    }
                }
            }
        } else if let Some(evs) = by.get(tid) {
            for &ei in evs {
                for r in &m.events[ei].records {
                    lit_recs.insert(r.clone());
                }
            }
        }
    }
    for tid in &lit.threads {
        if let Some(evs) = by.get(tid) {
            for &ei in evs {
                for r in &m.events[ei].records {
                    lit_recs.insert(r.clone());
                }
            }
        }
    }

    let mut inst_text = texts.text("view.instructions.heading", &[]);
    let mut inst_linked = Vec::new();
    let mut inst_items = Vec::new();
    let mut size = js_len(&inst_text);
    let mut shown = 0usize;
    for i in rank_directive_indices(m, &focus_recs, &lit_recs, &focus_titles) {
        let d = &m.directives[i];
        let line = format!("\n- ({}) {}", d.date, d.text);
        let llen = js_len(&line);
        if size + llen > LAYER_INSTRUCTIONS {
            continue;
        }
        inst_text.push_str(&line);
        size += llen;
        shown += 1;
        inst_linked.extend(d.records.iter().cloned());
        inst_items.push(item_id("d", i));
    }
    if shown > 0 {
        add(INSTRUCTIONS_BLOCK, inst_text, inst_items, &inst_linked);
    }

    #[derive(Clone)]
    struct Span {
        id: String,
        title: String,
        first: String,
        last: String,
    }
    let mut spans = Vec::new();
    for t in &m.threads {
        if let Some(evs) = by.get(&t.id) {
            if !evs.is_empty() {
                spans.push(Span {
                    id: t.id.clone(),
                    title: t.title.clone(),
                    first: m.events[evs[0]].date.clone(),
                    last: m.events[evs[evs.len() - 1]].date.clone(),
                });
            }
        }
    }
    let topic_line = |s: &Span| -> String {
        if s.first == s.last {
            format!("\n- {} ({})", s.title, s.first)
        } else {
            let sp = texts.text(
                "view.topics.span",
                &[("first", s.first.as_str()), ("last", s.last.as_str())],
            );
            format!("\n- {} ({sp})", s.title)
        }
    };
    let span_by_id: HashMap<String, Span> =
        spans.iter().map(|s| (s.id.clone(), s.clone())).collect();
    let head = texts.text("view.topics.heading", &[]);
    let mut keep = HashSet::new();
    size = js_len(&head);
    for id in thread_order {
        let Some(sp) = span_by_id.get(id) else {
            continue;
        };
        if keep.contains(id) {
            continue;
        }
        let line_len = js_len(&topic_line(sp));
        if size + line_len > LAYER_DIRECTORY {
            continue;
        }
        keep.insert(id.clone());
        size += line_len;
    }
    if !keep.is_empty() {
        let mut t_text = head;
        let mut t_items = Vec::new();
        for s in &spans {
            if keep.contains(&s.id) {
                t_text.push_str(&topic_line(s));
                t_items.push(s.id.clone());
            }
        }
        add("2-topics", t_text, t_items, &[]);
    }

    let event_line = |i: usize| format!("\n- {}: {}", m.events[i].date, m.events[i].text);
    let event_line_len = |i: usize| 5 + js_len(&m.events[i].date) + js_len(&m.events[i].text);
    let mut timelines = String::new();
    let mut tl_linked = Vec::new();
    let mut tl_items = Vec::new();
    size = 0;
    for id in thread_order {
        let room = LAYER_THREAD.min(LAYER_TIMELINES.saturating_sub(size));
        if room < LAYER_THREAD_FLOOR {
            break;
        }
        let name = thread_titles
            .get(id.as_str())
            .copied()
            .unwrap_or(id.as_str());
        let title = texts.text("view.thread.heading", &[("title", name)]);
        let Some(events) = by.get(id) else {
            continue;
        };
        let mut used = js_len(&title);
        for &i in events {
            used += event_line_len(i);
        }
        let chosen: Vec<usize> = if used > room {
            let mut order = Vec::with_capacity(events.len());
            for &i in events {
                if lit.events.contains(&i) {
                    order.push(i);
                }
            }
            for &i in events.iter().rev() {
                if !lit.events.contains(&i) {
                    order.push(i);
                }
            }
            used = js_len(&title);
            let mut pick = HashSet::new();
            for i in order {
                let n = event_line_len(i);
                if used + n <= room {
                    pick.insert(i);
                    used += n;
                }
            }
            events.iter().copied().filter(|i| pick.contains(i)).collect()
        } else {
            events.clone()
        };
        if chosen.is_empty() {
            continue;
        }
        let mut part = title;
        for i in chosen {
            part.push_str(&event_line(i));
            tl_linked.extend(m.events[i].records.iter().cloned());
            tl_items.push(item_id("e", i));
        }
        if !timelines.is_empty() {
            timelines.push_str("\n\n");
            size += 2;
        }
        size += js_len(&part);
        timelines.push_str(&part);
    }
    if !timelines.is_empty() {
        let heading = texts.text("view.timelines.heading", &[]);
        add(
            "3-timelines",
            format!("{heading}\n{timelines}"),
            tl_items,
            &tl_linked,
        );
    }

    let mut values_str = String::new();
    let mut val_linked = Vec::new();
    let mut val_items = Vec::new();
    size = 0;
    for key in value_order {
        let Some(list) = m.facts.get(key) else {
            continue;
        };
        let line = format!("\n- {}", value_text(Some(texts), key, list));
        let llen = js_len(&line);
        if size + llen > LAYER_VALUES {
            continue;
        }
        values_str.push_str(&line);
        size += llen;
        for v in list {
            val_linked.extend(v.records.iter().cloned());
        }
        val_items.push(key.clone());
    }
    if !values_str.is_empty() {
        let heading = texts.text("view.values.heading", &[]);
        add(
            "4-values",
            format!("{heading}{values_str}"),
            val_items,
            &val_linked,
        );
    }
    blocks
}

fn needed_request(
    texts: &PromptSet,
    dialogue: &[Message],
    candidates: &[JudgeCandidate],
) -> (BatchState, BTreeMap<String, Question>) {
    let (state, mut questions) = batch_request(texts, dialogue, candidates);
    for i in 0..candidates.len() {
        questions.remove(&format!("s{i}"));
    }
    (state, questions)
}

fn by_dot(query: &[f32], vectors: &[Vec<f32>], limit: usize) -> Vec<usize> {
    let scores: Vec<f64> = vectors.iter().map(|v| vector_dot(query, v)).collect();
    let mut order: Vec<usize> = (0..vectors.len()).collect();
    order.sort_by(|&a, &b| probability_order(scores[a], scores[b]));
    order.truncate(limit);
    order
}

impl Agent {
    pub(crate) fn layer_on(&self) -> bool {
        ConsolidateConfig::timelines_opt(self.config.consolidation.as_ref())
            && self
                .config
                .policy
                .as_ref()
                .map(|p| p.consolidation)
                .unwrap_or(true)
    }

    pub(crate) fn load_effective_timelines(
        &self,
        scope: &Scope,
    ) -> Result<(TimelineState, String), StoreError> {
        let Some(ref ov) = self.overlay else {
            return Ok((horizon_store::empty_timeline_state(), String::new()));
        };
        let (mut state, mut revision) = ov.load_timelines(scope.clone())?;
        if !scope.source_ids.is_empty()
            && (scope.workspace_id.is_some() || scope.session_id.is_some())
            && state.memory.events.is_empty()
            && state.memory.facts.is_empty()
            && state.memory.directives.is_empty()
            && state.source_processed.is_empty()
        {
            (state, revision) = ov.load_timelines(Scope::default())?;
        }
        Ok((state, revision))
    }
}

impl SimpleRun {
    pub fn layer(&mut self, ctx: &CallContext, v: View) -> Result<View, RetrieveError> {
        let reserved = self
            .agent
            .config
            .view
            .as_ref()
            .is_some_and(|vc| vc.source_candidates > 0);
        let mut anchors: HashSet<String> =
            v.records.iter().map(|r| r.reference.id.clone()).collect();
        if reserved && anchors.len() < self.req.max_items {
            let judged: Vec<String> = self
                .order
                .iter()
                .filter(|id| {
                    self.items
                        .get(*id)
                        .is_some_and(|it| it.judged && current(it))
                })
                .cloned()
                .collect();
            for id in judged_order(self, &judged) {
                anchors.insert(id);
                if anchors.len() == self.req.max_items {
                    break;
                }
            }
        }
        let (blocks, revision) = self.layer_blocks(ctx, &anchors)?;
        self.pack_layer(ctx, v, blocks, &revision)
    }

    pub fn layer_blocks(
        &mut self,
        ctx: &CallContext,
        anchors: &HashSet<String>,
    ) -> Result<(Option<Vec<IndexItem>>, String), RetrieveError> {
        if self.agent.overlay.is_none() {
            self.degrade("layer-state");
            return Ok((None, String::new()));
        }
        let (state, revision) = match self.agent.load_effective_timelines(&self.req.scope) {
            Ok(pair) => pair,
            Err(_) => {
                if let Some(c_err) = ctx.err() {
                    return Err(RetrieveError::Llm(c_err));
                }
                self.degrade("layer-state");
                return Ok((None, String::new()));
            }
        };
        if let Some(c_err) = ctx.err() {
            return Err(RetrieveError::Llm(c_err));
        }
        let (_, allowed) = match self.visible_source_heads(Some(&state)) {
            Ok(pair) => pair,
            Err(_) => {
                if let Some(c_err) = ctx.err() {
                    return Err(RetrieveError::Llm(c_err));
                }
                self.degrade("layer-sources");
                return Ok((None, revision));
            }
        };
        let rebase = !self.req.scope.source_ids.is_empty() || !state.source_processed.is_empty();
        let m = project_timeline_memory(&state.memory, &allowed, rebase);
        let src_cands = self
            .agent
            .config
            .view
            .as_ref()
            .map(|vc| vc.source_candidates)
            .unwrap_or(0);
        if src_cands == 0 && m.events.is_empty() && m.directives.is_empty() && m.facts.is_empty() {
            return Ok((None, revision));
        }
        self.stage(TRACE_CANDIDATES);
        let lit = light_up(&m, anchors);
        let (ids, _) = event_threads(&m);
        let texts = self.agent.prompts();
        let (thread_texts, value_texts) = layer_texts(&texts, &m);
        let thread_list: Vec<String> = ids
            .iter()
            .map(|id| thread_texts.get(id).cloned().unwrap_or_default())
            .collect();
        let value_list: Vec<String> = m
            .fact_order
            .iter()
            .map(|k| value_texts.get(k).cloned().unwrap_or_default())
            .collect();
        let message = self
            .dialogue
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .map(|m| m.text.clone())
            .unwrap_or_default();
        let (near_threads, near_values, _) =
            self.nearest(ctx, &message, &thread_list, &value_list);
        if let Some(c_err) = ctx.err() {
            return Err(RetrieveError::Llm(c_err));
        }
        let (topics, values) =
            layer_candidates(&lit, &ids, &m.fact_order, &near_threads, &near_values);
        let mut candidates = Vec::with_capacity(topics.len() + values.len());
        for (idx, id) in topics.iter().enumerate() {
            candidates.push(JudgeCandidate {
                id: format!("c{idx}"),
                source: "topic".to_string(),
                text: thread_texts.get(id).cloned().unwrap_or_default(),
            });
        }
        for (idx, key) in values.iter().enumerate() {
            candidates.push(JudgeCandidate {
                id: format!("c{}", topics.len() + idx),
                source: "value".to_string(),
                text: value_texts.get(key).cloned().unwrap_or_default(),
            });
        }
        self.stage(TRACE_JUDGE);
        let (scores, judge_err) = match self.judge_needed(ctx, &candidates) {
            Ok(s) => (s, None),
            Err((partial, e)) => (partial, Some(e)),
        };
        self.stage(TRACE_COMPOSE);
        if judge_err.is_some() {
            if let Some(c_err) = ctx.err() {
                return Err(RetrieveError::Llm(c_err));
            }
            self.degrade("layer");
        }
        if self.trace.is_some() {
            self.trace_layer(LayerTraceInput {
                memory: &m,
                anchors,
                lit: &lit,
                thread_ids: &ids,
                topics: &topics,
                values: &values,
                near_threads: &near_threads,
                near_values: &near_values,
                thread_texts: &thread_texts,
                value_texts: &value_texts,
                scores: &scores,
            });
        }
        self.layer_needed = scores.iter().any(|&s| s >= 0.5);
        let mut thread_score = HashMap::new();
        let mut value_score = HashMap::new();
        for (i, id) in topics.iter().enumerate() {
            thread_score.insert(id.clone(), scores[i]);
        }
        for (i, key) in values.iter().enumerate() {
            value_score.insert(key.clone(), scores[topics.len() + i]);
        }
        let route_before_pack = self
            .agent
            .config
            .view
            .as_ref()
            .is_some_and(|vc| vc.route_before_pack);
        let empty_lit = LitSets::default();
        let priority = if route_before_pack { &empty_lit } else { &lit };
        let (thread_order, value_order) =
            layer_order(&topics, &values, priority, &thread_score, &value_score);
        Ok((
            Some(compose_layer(&texts, &m, &thread_order, &value_order, &lit)),
            revision,
        ))
    }

    pub fn pack_layer(
        &mut self,
        ctx: &CallContext,
        mut v: View,
        blocks: Option<Vec<IndexItem>>,
        revision: &str,
    ) -> Result<View, RetrieveError> {
        v.index_revision = revision.to_string();
        let Some(mut blocks) = blocks else {
            v.stats = self.stats_now();
            return Ok(v);
        };
        let compact = self
            .agent
            .config
            .view
            .as_ref()
            .is_some_and(|vc| vc.compact);
        let mut used = 0usize;
        let mut kept: Vec<Evidence> = Vec::new();
        let mut cut = false;

        if compact {
            kept = v.records;
            for (i, record) in kept.iter().enumerate() {
                used += self.text_units(&record.text, i > 0);
            }
            let before = kept.len();
            kept = self.expand(ctx, &blocks, kept, used)?;
            for (idx, item) in kept.iter().enumerate().skip(before) {
                used += self.text_units(&item.text, idx > 0);
            }
            let max_chars = self.max_characters();
            let mut fit = Vec::with_capacity(blocks.len());
            for block in blocks {
                let n = self.text_units(&block.text, !(kept.is_empty() && fit.is_empty()));
                if used + n <= max_chars {
                    used += n;
                    fit.push(block);
                } else {
                    cut = true;
                }
            }
            blocks = fit;
        } else {
            for block in &blocks {
                if self.req.max_characters > 0 {
                    used += self.text_units(&block.text, false);
                } else {
                    used += js_len(&block.text);
                }
            }
            let max_chars = self.max_characters();
            for record in v.records {
                let n = if self.req.max_characters > 0 {
                    self.text_units(&record.text, false)
                } else {
                    js_len(&record.text)
                };
                if used + n <= max_chars {
                    used += n;
                    kept.push(record);
                } else {
                    cut = true;
                }
            }
            kept = self.expand(ctx, &blocks, kept, used)?;
        }

        let shown: HashMap<String, Reference> = kept
            .iter()
            .map(|r| (r.reference.id.clone(), r.reference.clone()))
            .collect();
        for block in &mut blocks {
            let refs: Vec<Reference> = block
                .records
                .iter()
                .filter_map(|r| shown.get(&r.id).cloned())
                .collect();
            block.records = refs;
        }
        v.needs = self.view_needs(&kept);
        v.index = blocks;
        v.records = kept;
        v.truncated = v.truncated || cut;
        v.stats = self.stats_now();
        Ok(v)
    }

    fn expand(
        &mut self,
        ctx: &CallContext,
        blocks: &[IndexItem],
        mut kept: Vec<Evidence>,
        mut used: usize,
    ) -> Result<Vec<Evidence>, RetrieveError> {
        let max_items = self.req.max_items;
        let max_chars = self.max_characters();
        if self.candidate_room(1, 0) == 0 {
            return Ok(kept);
        }
        let bounded = self.max_candidates() > 0;
        let reserved = self
            .agent
            .config
            .view
            .as_ref()
            .is_some_and(|vc| vc.source_candidates > 0);
        let shown: HashSet<String> = kept.iter().map(|r| r.reference.id.clone()).collect();
        let mut seen: HashSet<String> = HashSet::new();
        let mut linked: Vec<String> = Vec::new();
        let mut sources: Vec<Vec<String>> = Vec::new();

        for block in blocks {
            let mut from_block = Vec::new();
            for ref_item in &block.records {
                if bounded && self.items.contains_key(&ref_item.id) {
                    continue;
                }
                if reserved && !shown.contains(&ref_item.id) {
                    from_block.push(ref_item.id.clone());
                    continue;
                }
                if !seen.contains(&ref_item.id)
                    && !shown.contains(&ref_item.id)
                    && linked.len() < LAYER_LINKED
                {
                    linked.push(ref_item.id.clone());
                }
                seen.insert(ref_item.id.clone());
            }
            if !from_block.is_empty() {
                sources.push(from_block);
            }
        }

        if reserved {
            linked = mix_cues(&sources, LAYER_LINKED);
            let pages: Vec<Vec<String>> = self
                .searches
                .iter()
                .map(|s| s.ids[..s.offset].to_vec())
                .collect();
            linked.extend(mix_cues(&pages, SIMPLE_PAGE_BUDGET * SIMPLE_PAGE_SIZE));
        }

        if linked.is_empty() || used >= max_chars.saturating_sub(LAYER_SLACK) || kept.len() >= max_items
        {
            return Ok(kept);
        }

        let values_res: Result<Vec<Evidence>, RetrieveError> = if bounded {
            self.admit(ctx, &linked, 0).map(|admitted_ids| {
                admitted_ids
                    .into_iter()
                    .filter_map(|id| self.items.get(&id).map(|it| it.evidence.clone()))
                    .collect()
            })
        } else {
            load_evidence(
                &self.agent.store,
                &self.revision,
                self.req.scope.clone(),
                &linked,
            )
            .map_err(RetrieveError::from)
        };

        let values = match values_res {
            Ok(v) => v,
            Err(_) => {
                if let Some(c_err) = ctx.err() {
                    return Err(RetrieveError::Llm(c_err));
                }
                self.degrade("expand");
                return Ok(kept);
            }
        };

        let mut by_id: HashMap<String, Evidence> = values
            .into_iter()
            .map(|v| (v.reference.id.clone(), v))
            .collect();
        let mut found = Vec::new();
        let mut candidates = Vec::new();
        for id in &linked {
            if let Some(val) = by_id.remove(id) {
                candidates.push(JudgeCandidate {
                    id: format!("c{}", candidates.len()),
                    source: JUDGE_SOURCE.to_string(),
                    text: val.text.clone(),
                });
                found.push(val);
            }
        }
        self.stage(TRACE_JUDGE);
        let (scores, judge_err) = match self.judge_needed(ctx, &candidates) {
            Ok(s) => (s, None),
            Err((partial, e)) => (partial, Some(e)),
        };
        self.stage(TRACE_COMPOSE);
        if judge_err.is_some() {
            if let Some(c_err) = ctx.err() {
                return Err(RetrieveError::Llm(c_err));
            }
            self.degrade("expand");
        }

        let mut order: Vec<usize> = (0..found.len()).filter(|&i| scores[i] >= 0.5).collect();
        order.sort_by(|&a, &b| probability_order(scores[a], scores[b]));
        let compact = self
            .agent
            .config
            .view
            .as_ref()
            .is_some_and(|vc| vc.compact);
        let mut expanded = 0usize;
        for i in order {
            let n = if compact {
                self.text_units(&found[i].text, used > 0)
            } else if self.req.max_characters > 0 {
                self.text_units(&found[i].text, false)
            } else {
                js_len(&found[i].text)
            };
            if expanded >= LAYER_EXPAND || kept.len() >= max_items || used + n > max_chars {
                continue;
            }
            let mut ev = found[i].clone();
            ev.score = scores[i];
            kept.push(ev);
            used += n;
            expanded += 1;
        }
        if self.trace.is_some() {
            self.trace_linked(&found, &scores, &kept);
        }
        Ok(kept)
    }

    pub fn judge_needed(
        &self,
        ctx: &CallContext,
        candidates: &[JudgeCandidate],
    ) -> Result<Vec<f64>, (Vec<f64>, RetrieveError)> {
        let mut scores = vec![0.0f64; candidates.len()];
        let texts = self.agent.prompts();
        for (chunk_idx, part) in candidates.chunks(JUDGE_BATCH).enumerate() {
            let start = chunk_idx * JUDGE_BATCH;
            let (state, questions) = needed_request(&texts, &self.dialogue, part);
            match self.decide(ctx, &state, &questions) {
                Ok(answers) => {
                    for i in 0..part.len() {
                        scores[start + i] = answers.get(&format!("n{i}")).copied().unwrap_or(0.0);
                    }
                }
                Err(err) => return Err((scores, err)),
            }
        }
        Ok(scores)
    }

    fn nearest(
        &self,
        ctx: &CallContext,
        message: &str,
        thread_texts: &[String],
        value_texts: &[String],
    ) -> (Vec<usize>, Vec<usize>, bool) {
        if let Some((query, thread_vecs, value_vecs)) =
            self.layer_vectors(message, thread_texts, value_texts)
        {
            return (
                by_dot(&query, &thread_vecs, LAYER_NEAR_THREADS),
                by_dot(&query, &value_vecs, LAYER_NEAR_VALUES),
                false,
            );
        }
        if self.agent.config.embedding.is_some() && !ctx.is_cancelled() {
            self.degrade("layer-lexical");
        }
        (
            bm25_top(thread_texts, message, LAYER_NEAR_THREADS),
            bm25_top(value_texts, message, LAYER_NEAR_VALUES),
            true,
        )
    }

    fn layer_vectors(
        &self,
        message: &str,
        thread_texts: &[String],
        value_texts: &[String],
    ) -> Option<(Vec<f32>, Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let config = self.agent.config.embedding.as_ref()?;
        let query = self
            .agent
            .store
            .query_vector(js_slice(message, 0, LAYER_EMBED_TEXT), config)
            .ok()?;
        if query.is_empty() {
            return None;
        }
        let thread_vecs_opt = self
            .agent
            .store
            .document_vectors(thread_texts, config, true)
            .ok()?;
        let mut thread_vecs = Vec::with_capacity(thread_vecs_opt.len());
        for v in thread_vecs_opt {
            let v = v?;
            if v.len() != query.len() {
                return None;
            }
            thread_vecs.push(v);
        }
        let value_vecs_opt = self
            .agent
            .store
            .document_vectors(value_texts, config, true)
            .ok()?;
        let mut value_vecs = Vec::with_capacity(value_vecs_opt.len());
        for v in value_vecs_opt {
            let v = v?;
            if v.len() != query.len() {
                return None;
            }
            value_vecs.push(v);
        }
        Some((query, thread_vecs, value_vecs))
    }
}
