use crate::error::{StoreError, StoreResult};
use crate::schema::{make_reference, scope_key, Overlay, Store};
use crate::types::*;
use chrono::{SecondsFormat, Utc};
use rusqlite::{params, params_from_iter, Connection, OptionalExtension, Transaction, TransactionBehavior};
use serde_json::Value as JsonValue;
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::Ordering as AtomicOrdering;
use std::sync::Arc;

fn now_rfc3339_nano() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Nanos, true)
}

fn sql_placeholders(n: usize, start_idx: usize) -> String {
    let mut out = String::with_capacity(n * 4);
    for i in 0..n {
        if i > 0 {
            out.push(',');
        }
        out.push('?');
        out.push_str(&(start_idx + i).to_string());
    }
    out
}

pub fn empty_timeline_state() -> TimelineState {
    TimelineState {
        format: TIMELINE_FORMAT.to_string(),
        ..Default::default()
    }
}

pub fn compare_event_at(a: &str, b: &str) -> Ordering {
    if a == b {
        return Ordering::Equal;
    }
    match (
        crate::types::parse_go_rfc3339_nano(a),
        crate::types::parse_go_rfc3339_nano(b),
    ) {
        (Some(x), Some(y)) => x.utc.cmp(&y.utc),
        (Some(_), None) => Ordering::Greater,
        (None, Some(_)) => Ordering::Less,
        (None, None) => a.cmp(b),
    }
}

impl TimelineMemory {
    pub fn reserve_thread_ids(&mut self) {
        for t in &self.threads {
            if let Some(suffix) = t.id.strip_prefix('T') {
                if let Ok(n) = suffix.parse::<usize>() {
                    self.thread_sequence = self.thread_sequence.max(n);
                }
            }
        }
    }

    pub fn allocate_thread_id(&mut self) -> String {
        if self.thread_sequence == 0 {
            self.reserve_thread_ids();
        }
        self.thread_sequence += 1;
        format!("T{}", self.thread_sequence)
    }
}

impl FactValue {
    pub fn withdrawal_target(&self) -> String {
        if let Some(w) = self.withdrawn {
            return if w {
                self.value.trim().to_string()
            } else {
                String::new()
            };
        }
        let s = self.value.trim();
        for (open, close) in [("（", "）"), ("(", ")"), ("[", "]"), ("【", "】")] {
            if let Some(rest) = s.strip_suffix(close) {
                if let Some(i) = rest.rfind(open) {
                    if i > 0 {
                        let tag = crate::types::go_strings_to_lower(rest[i + open.len()..].trim());
                        if matches!(
                            tag.as_str(),
                            "已作废"
                                | "作废"
                                | "已废弃"
                                | "废弃"
                                | "已取消"
                                | "已淘汰"
                                | "已撤销"
                                | "不再采用"
                                | "不再有效"
                                | "已失效"
                                | "obsolete"
                                | "deprecated"
                                | "superseded"
                                | "retracted"
                                | "invalidated"
                                | "cancelled"
                                | "canceled"
                        ) {
                            return rest[..i].trim().to_string();
                        }
                    }
                }
                break;
            }
        }
        String::new()
    }
}

pub fn advance_fact(values: &[FactValue], current: isize, i: usize) -> (isize, isize) {
    let v = &values[i];
    let target = v.withdrawal_target();
    if !target.is_empty() {
        if current >= 0 && target == values[current as usize].value.trim() {
            return (-1, current);
        }
        return (current, -1);
    }
    if current >= 0 && values[current as usize].value != v.value {
        return (i as isize, current);
    }
    (i as isize, -1)
}

pub fn current_fact_index(values: &[FactValue]) -> isize {
    let mut current: isize = -1;
    for i in 0..values.len() {
        let (next, _) = advance_fact(values, current, i);
        current = next;
    }
    current
}

fn normalize_hz_fact_time(raw: &str) -> String {
    let s = raw.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("n/a") || s.eq_ignore_ascii_case("unknown") {
        return String::new();
    }
    let normalized = if s.contains('/') {
        s.replace('/', "-")
    } else {
        s.to_string()
    };
    if normalized.len() == 10 {
        format!("{normalized}T00:00:00Z")
    } else {
        normalized
    }
}

trait OriginClockMap {
    fn lookup_origin(&self, id: &str) -> Option<&str>;
}

impl OriginClockMap for HashMap<String, String> {
    #[inline]
    fn lookup_origin(&self, id: &str) -> Option<&str> {
        self.get(id).map(|s| s.as_str())
    }
}

impl OriginClockMap for BTreeMap<String, SourceProgress> {
    #[inline]
    fn lookup_origin(&self, id: &str) -> Option<&str> {
        self.get(id)
            .filter(|p| !p.failed)
            .map(|p| p.event_at.as_str())
    }
}

#[inline]
fn parse_event_at_nanos(s: &str) -> Option<i128> {
    if s.is_empty() {
        return None;
    }
    crate::types::parse_go_rfc3339_nano(s).map(|t| {
        (t.utc.timestamp() as i128) * 1_000_000_000 + (t.utc.timestamp_subsec_nanos() as i128)
    })
}

#[inline]
fn compare_precomputed_event_at(
    (sa, na): (&str, Option<i128>),
    (sb, nb): (&str, Option<i128>),
) -> Ordering {
    if sa == sb {
        return Ordering::Equal;
    }
    match (na, nb) {
        (Some(x), Some(y)) => x.cmp(&y),
        (Some(_), None) => Ordering::Greater,
        (None, Some(_)) => Ordering::Less,
        (None, None) => sa.cmp(sb),
    }
}

fn has_evidence_clock<M: OriginClockMap>(records: &[String], origins: Option<&M>) -> bool {
    let Some(map) = origins else {
        return false;
    };
    records.iter().any(|id| map.lookup_origin(id).is_some())
}

fn resolve_best_origin_ref<'a, M: OriginClockMap>(
    records: &[String],
    origins: &'a M,
) -> (&'a str, Option<i128>, bool) {
    let mut best_str = "";
    let mut best_nanos: Option<i128> = None;
    let mut has_clock = false;
    for rid in records {
        if let Some(ts) = origins.lookup_origin(rid) {
            has_clock = true;
            if !ts.is_empty() {
                let ts_nanos = parse_event_at_nanos(ts);
                if compare_precomputed_event_at((ts, ts_nanos), (best_str, best_nanos))
                    == Ordering::Greater
                {
                    best_str = ts;
                    best_nanos = ts_nanos;
                }
            }
        }
    }
    (best_str, best_nanos, has_clock)
}

fn resolve_fact_origin_time_refs<M: OriginClockMap>(
    records: &[String],
    date: &str,
    origins: Option<&M>,
) -> String {
    if let Some(map) = origins {
        let (best_str, _, has_clock) = resolve_best_origin_ref(records, map);
        if !best_str.is_empty() || has_clock {
            return best_str.to_string();
        }
    }
    normalize_hz_fact_time(date)
}

fn missing_clock<M: OriginClockMap>(fv: &FactValue, origins: Option<&M>) -> bool {
    let Some(map) = origins else {
        return false;
    };
    let (best_str, _, has_clock) = resolve_best_origin_ref(&fv.records, map);
    has_clock && best_str.is_empty()
}

fn legacy_composite_restatement(prev_val: &str, next_val: &str) -> bool {
    const COMPOSITE_SEPARATORS: [&str; 7] = ["，", ",", "、", "；", ";", " + ", "+"];
    let p = prev_val.trim();
    let n = next_val.trim();
    if p.is_empty() || n.is_empty() {
        return false;
    }
    let p_lower = crate::types::go_strings_to_lower(p);
    let n_lower = crate::types::go_strings_to_lower(n);
    if p_lower == n_lower {
        return false;
    }
    let p_runes = p.chars().count();
    if p_runes > 48 {
        return false;
    }
    let n_runes = n.chars().count();
    if n_runes < 36usize.max(p_runes * 3) {
        return false;
    }
    if !n_lower.contains(&p_lower) {
        return false;
    }
    let sep_count: usize = COMPOSITE_SEPARATORS
        .iter()
        .map(|sep| n.matches(sep).count())
        .sum();
    sep_count >= 2
}

fn merge_unique_strings(a: &[String], b: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let mut seen = HashSet::with_capacity(a.len() + b.len());
    for item in a.iter().chain(b.iter()) {
        if !item.is_empty() && seen.insert(item.clone()) {
            out.push(item.clone());
        }
    }
    out
}

fn ordered_fact_values<M: OriginClockMap>(
    input: &[FactValue],
    origins: Option<&M>,
) -> Vec<FactValue> {
    if input.len() <= 1 {
        let mut out = input.to_vec();
        if out.len() == 1 && missing_clock(&out[0], origins) {
            out[0].conflict = true;
        }
        return out;
    }
    struct DatedFact {
        value: FactValue,
        origin: String,
        date: String,
    }
    let mut ordered: Vec<DatedFact> = input
        .iter()
        .map(|v| DatedFact {
            value: v.clone(),
            origin: resolve_fact_origin_time_refs(&v.records, &v.date, origins),
            date: normalize_hz_fact_time(&v.date),
        })
        .collect();

    ordered.sort_by(|a, b| {
        let c = compare_event_at(&a.origin, &b.origin);
        if c != Ordering::Equal {
            return c;
        }
        if origins.is_some() {
            a.value.records.cmp(&b.value.records)
        } else {
            compare_event_at(&a.date, &b.date)
        }
    });

    if origins.is_some() {
        let mut start = 0;
        while start < ordered.len() {
            let mut end = start + 1;
            let mut ambiguous = false;
            while end < ordered.len()
                && compare_event_at(&ordered[start].origin, &ordered[end].origin)
                    == Ordering::Equal
            {
                let a = &ordered[start].value;
                let b = &ordered[end].value;
                if (a.value != b.value || a.withdrawal_target() != b.withdrawal_target())
                    && a.records != b.records
                    && has_evidence_clock(&a.records, origins)
                    && has_evidence_clock(&b.records, origins)
                {
                    ambiguous = true;
                }
                end += 1;
            }
            for item in &mut ordered[start..end] {
                if ambiguous
                    || (item.origin.is_empty() && has_evidence_clock(&item.value.records, origins))
                {
                    item.value.conflict = true;
                }
            }
            start = end;
        }
    }

    let mut out: Vec<FactValue> = Vec::with_capacity(input.len());
    for item in ordered {
        let v = item.value;
        if let Some(last) = out.last_mut() {
            if last.value == v.value
                && normalize_hz_fact_time(&last.date) == item.date
                && last.withdrawal_target() == v.withdrawal_target()
                && last.conflict == v.conflict
                && last.records == v.records
                && last.thread == v.thread
            {
                last.entities = merge_unique_strings(&last.entities, &v.entities);
                continue;
            }
            if last.withdrawn.is_none()
                && v.withdrawn.is_none()
                && !v.conflict
                && last.withdrawal_target().is_empty()
                && v.withdrawal_target().is_empty()
                && legacy_composite_restatement(&last.value, &v.value)
            {
                last.records = merge_unique_strings(&last.records, &v.records);
                continue;
            }
        }
        out.push(v);
    }
    out
}

pub fn normalize_fact_value_chain(input: &[FactValue]) -> Vec<FactValue> {
    ordered_fact_values::<HashMap<String, String>>(input, None)
}

fn order_evidence<T: Clone, M: OriginClockMap, F>(items: &mut [T], origins: &M, refs: F)
where
    F: Fn(&T) -> &[String],
{
    let len = items.len();
    if len <= 1 {
        return;
    }
    let keys: Vec<(&str, Option<i128>)> = items
        .iter()
        .map(|item| {
            let (s, nanos, _) = resolve_best_origin_ref(refs(item), origins);
            (s, nanos)
        })
        .collect();
    let cmp_idx = |a: usize, b: usize| -> Ordering {
        let c = compare_precomputed_event_at(keys[a], keys[b]);
        if c != Ordering::Equal {
            c
        } else {
            refs(&items[a]).cmp(refs(&items[b]))
        }
    };
    let is_sorted = (0..len - 1).all(|i| cmp_idx(i, i + 1) != Ordering::Greater);
    if !is_sorted {
        let mut perm: Vec<usize> = (0..len).collect();
        perm.sort_by(|&a, &b| cmp_idx(a, b));
        let orig = items.to_vec();
        for (dst_idx, &src_idx) in perm.iter().enumerate() {
            items[dst_idx] = orig[src_idx].clone();
        }
    }
}

/// Encodes a slice of strings using Go `encoding/json.Marshal` escaping rules
/// (including `\u003c`, `\u003e`, `\u0026`, `\u2028`, `\u2029`) and returns the
/// first 16 bytes (32 hex chars) of its SHA-256 digest.
fn short_identity(parts: &[&str]) -> String {
    let go_json = crate::types::go_json_marshal(&parts).unwrap_or_else(|_| "[]".to_string());
    let h = Sha256::digest(go_json.as_bytes());
    hex::encode(&h[..16])
}

struct BorrowEntryAllocator<'a> {
    scope: String,
    parent: &'a str,
    seen_existing: HashSet<&'a str>,
    seen_generated: HashSet<String>,
    slots: HashMap<&'a str, usize>,
}

impl<'a> BorrowEntryAllocator<'a> {
    fn new(scope: String, parent: &'a str, cap: usize) -> Self {
        Self {
            scope,
            parent,
            seen_existing: HashSet::with_capacity(cap),
            seen_generated: HashSet::new(),
            slots: HashMap::new(),
        }
    }

    fn validate_or_generate(
        &mut self,
        existing_id: &'a str,
        kind: &str,
        refs: &'a [String],
    ) -> StoreResult<Option<String>> {
        let prefix = format!("{}:{kind}:", self.scope);
        if existing_id.is_empty() {
            let origin = refs.first().map(|s| s.as_str()).unwrap_or("");
            let mut n = self.slots.get(origin).copied().unwrap_or(0);
            let assigned = loop {
                let cand = format!("{prefix}u{}.{n}", short_identity(&[self.parent, origin]));
                n += 1;
                if !self.seen_existing.contains(cand.as_str())
                    && !self.seen_generated.contains(cand.as_str())
                {
                    break cand;
                }
            };
            self.slots.insert(origin, n);
            self.seen_generated.insert(assigned.clone());
            Ok(Some(assigned))
        } else {
            if !existing_id.starts_with(&prefix)
                || existing_id.len() == prefix.len()
                || self.seen_generated.contains(existing_id)
                || !self.seen_existing.insert(existing_id)
            {
                return Err(StoreError::other(
                    "duplicate or out-of-scope timeline identity",
                ));
            }
            Ok(None)
        }
    }
}

fn ordered_fact_keys(mem: &TimelineMemory) -> Vec<String> {
    if !mem.fact_order.is_empty() {
        return mem.fact_order.clone();
    }
    mem.facts.keys().cloned().collect()
}

pub(crate) fn hz_workspace_id_for_scope(scope: &Scope) -> String {
    if let Some(ws) = scope.workspace_id.as_deref() {
        if !ws.is_empty() {
            return ws.to_string();
        }
    }
    scope_key(scope.clone())
}

fn marshal_timeline(
    mut scope: Scope,
    parent: &str,
    state: &mut TimelineState,
) -> StoreResult<String> {
    scope.source_ids.clear();
    state.bind_identities(scope, parent)?;
    let est_cap = 256
        + state.memory.threads.len() * 96
        + state.memory.events.len() * 160
        + state.memory.facts.len() * 160
        + state.memory.directives.len() * 128;
    let mut buf = Vec::with_capacity(est_cap);
    serde_json::to_writer(&mut buf, state)?;
    Ok(String::from_utf8(buf).expect("serde_json produces valid UTF-8"))
}

impl TimelineState {
    pub fn normalize(&mut self) -> StoreResult<()> {
        if self.format != TIMELINE_FORMAT {
            return Err(StoreError::other(format!(
                "unsupported timelines format {:?}",
                self.format
            )));
        }
        let mut seen: HashSet<&str> = HashSet::with_capacity(self.memory.fact_order.len());
        for key in &self.memory.fact_order {
            let valid = self
                .memory
                .facts
                .get(key)
                .is_some_and(|vals| !vals.is_empty());
            if !seen.insert(key.as_str()) || !valid {
                return Err(StoreError::other(
                    "timelines fact order does not match its facts",
                ));
            }
        }
        if seen.len() != self.memory.facts.len() {
            return Err(StoreError::other(
                "timelines fact order does not match its facts",
            ));
        }
        self.order_by_evidence();
        Ok(())
    }

    pub fn order_by_evidence(&mut self) {
        if self.source_processed.is_empty() {
            return;
        }
        let origins = &self.source_processed;
        for values in self.memory.facts.values_mut() {
            if values.len() > 1
                || (values.len() == 1 && missing_clock(&values[0], Some(origins)))
            {
                *values = ordered_fact_values(values, Some(origins));
            }
        }
        order_evidence(&mut self.memory.events, origins, |e| &e.records);
        order_evidence(&mut self.memory.directives, origins, |d| &d.records);
    }

    pub fn bind_identities(&mut self, mut scope: Scope, parent: &str) -> StoreResult<()> {
        scope.source_ids.clear();
        let ws = hz_workspace_id_for_scope(&scope);
        let use_fact_order = !self.memory.fact_order.is_empty();
        if use_fact_order && self.memory.facts.len() != self.memory.fact_order.len() {
            return Err(StoreError::other("invalid timeline fact order"));
        }

        let mut event_updates: Vec<(usize, String)> = Vec::new();
        let mut fact_updates: Vec<(String, usize, String)> = Vec::new();
        {
            let cap = self.memory.events.len() + self.memory.facts.len();
            let mut alloc = BorrowEntryAllocator::new(ws, parent, cap);
            for (ev_idx, ev) in self.memory.events.iter().enumerate() {
                if let Some(new_id) =
                    alloc.validate_or_generate(&ev.event_id, "ev", &ev.records)?
                {
                    event_updates.push((ev_idx, new_id));
                }
            }
            if use_fact_order {
                let mut seen_keys: HashSet<&str> =
                    HashSet::with_capacity(self.memory.fact_order.len());
                for key in &self.memory.fact_order {
                    if !seen_keys.insert(key.as_str()) {
                        return Err(StoreError::other("duplicate timeline fact key"));
                    }
                    let Some(existing_vals) = self.memory.facts.get(key) else {
                        return Err(StoreError::other("unknown timeline fact key"));
                    };
                    for (v_idx, fv) in existing_vals.iter().enumerate() {
                        if let Some(new_id) =
                            alloc.validate_or_generate(&fv.fact_id, "fact", &fv.records)?
                        {
                            fact_updates.push((key.clone(), v_idx, new_id));
                        }
                    }
                }
            } else {
                for (key, existing_vals) in &self.memory.facts {
                    for (v_idx, fv) in existing_vals.iter().enumerate() {
                        if let Some(new_id) =
                            alloc.validate_or_generate(&fv.fact_id, "fact", &fv.records)?
                        {
                            fact_updates.push((key.clone(), v_idx, new_id));
                        }
                    }
                }
            }
        }

        for (ev_idx, new_id) in event_updates {
            self.memory.events[ev_idx].event_id = new_id;
        }
        for (key, v_idx, new_id) in fact_updates {
            if let Some(vs) = self.memory.facts.get_mut(&key) {
                vs[v_idx].fact_id = new_id;
            }
        }
        Ok(())
    }

    pub fn complete_source_batch(&mut self, batch: &[PendingRecord], dropped: bool) {
        for p in batch {
            if p.source_id.is_empty() {
                continue;
            }
            self.source_processed.insert(
                p.id.clone(),
                SourceProgress {
                    extraction_key: String::new(),
                    read_status: String::new(),
                    batch_start: false,
                    version: p.version,
                    checkpoint: p.checkpoint,
                    event_at: p.event_at.clone(),
                    source_id: p.source_id.clone(),
                    failed: dropped,
                },
            );
            if !dropped && !p.event_at.is_empty() {
                let rng = self.source_ranges.entry(p.source_id.clone()).or_default();
                if rng.min_event_at.is_empty()
                    || compare_event_at(&p.event_at, &rng.min_event_at) == Ordering::Less
                {
                    rng.min_event_at = p.event_at.clone();
                }
                if rng.max_event_at.is_empty()
                    || compare_event_at(&p.event_at, &rng.max_event_at) == Ordering::Greater
                {
                    rng.max_event_at = p.event_at.clone();
                }
            }
        }
    }

    pub fn compact_retroactive_overlap(
        &mut self,
        source_id: &str,
        incoming_min_event_at: &str,
    ) -> Vec<String> {
        if source_id.is_empty() || incoming_min_event_at.is_empty() {
            return Vec::new();
        }
        let Some(rng) = self.source_ranges.get(source_id).cloned() else {
            return Vec::new();
        };
        if rng.max_event_at.is_empty()
            || compare_event_at(incoming_min_event_at, &rng.max_event_at) != Ordering::Less
        {
            return Vec::new();
        }
        let mut evicted_set = HashSet::new();
        let mut evicted_ids = Vec::new();
        let mut kept_min = String::new();
        let mut kept_max = String::new();

        for (rec_id, prog) in &self.source_processed {
            if prog.source_id != source_id {
                continue;
            }
            if !prog.event_at.is_empty()
                && compare_event_at(&prog.event_at, incoming_min_event_at) != Ordering::Less
            {
                evicted_set.insert(rec_id.clone());
                evicted_ids.push(rec_id.clone());
            } else if !prog.event_at.is_empty() {
                if kept_min.is_empty()
                    || compare_event_at(&prog.event_at, &kept_min) == Ordering::Less
                {
                    kept_min = prog.event_at.clone();
                }
                if kept_max.is_empty()
                    || compare_event_at(&prog.event_at, &kept_max) == Ordering::Greater
                {
                    kept_max = prog.event_at.clone();
                }
            }
        }
        if evicted_ids.is_empty() {
            return Vec::new();
        }
        for id in &evicted_ids {
            self.source_processed.remove(id);
        }
        evicted_ids.sort();
        if let Some(entry) = self.source_ranges.get_mut(source_id) {
            entry.min_event_at = kept_min;
            entry.max_event_at = kept_max;
            entry.compactions += 1;
        }
        self.prune_timeline_memory_for_evicted_records(&evicted_set);
        self.source_dirty = true;
        evicted_ids
    }

    fn prune_timeline_memory_for_evicted_records(&mut self, evicted_set: &HashSet<String>) {
        let retain_non_evicted = |recs: &[String]| -> (Vec<String>, bool) {
            if recs.is_empty() {
                return (Vec::new(), true);
            }
            let kept: Vec<String> = recs
                .iter()
                .filter(|rid| !evicted_set.contains(rid.as_str()))
                .cloned()
                .collect();
            let keep = !kept.is_empty();
            (kept, keep)
        };

        let mut kept_events = Vec::new();
        let mut used_threads = HashSet::new();
        for mut ev in self.memory.events.drain(..) {
            let (recs, keep) = retain_non_evicted(&ev.records);
            if keep {
                ev.records = recs;
                used_threads.insert(ev.thread.clone());
                kept_events.push(ev);
            }
        }
        self.memory.events = kept_events;

        self.memory.reserve_thread_ids();
        self.memory
            .threads
            .retain(|th| used_threads.contains(th.id.as_str()));

        let mut kept_fact_order = Vec::new();
        let mut new_facts = BTreeMap::new();
        for key in &self.memory.fact_order {
            let mut kept_vals = Vec::new();
            if let Some(vals) = self.memory.facts.get(key) {
                for fv in vals {
                    let (recs, keep) = retain_non_evicted(&fv.records);
                    if keep {
                        let mut fv_copy = fv.clone();
                        fv_copy.records = recs;
                        kept_vals.push(fv_copy);
                    }
                }
            }
            if !kept_vals.is_empty() {
                kept_fact_order.push(key.clone());
                new_facts.insert(key.clone(), kept_vals);
            }
        }
        self.memory.facts = new_facts;
        self.memory.fact_order = kept_fact_order;

        let mut kept_directives = Vec::new();
        for mut d in self.memory.directives.drain(..) {
            let (recs, keep) = retain_non_evicted(&d.records);
            if keep {
                d.records = recs;
                kept_directives.push(d);
            }
        }
        self.memory.directives = kept_directives;
    }
}

pub fn source_batch_ready(pending: &[PendingRecord]) -> bool {
    pending.iter().any(|p| !p.source_id.is_empty())
}

pub fn pending_for_targets(
    pending: &[PendingRecord],
    target_set: &HashMap<String, bool>,
) -> Vec<PendingRecord> {
    if target_set.is_empty() {
        return pending.to_vec();
    }
    pending
        .iter()
        .filter(|p| {
            !p.source_id.is_empty() && target_set.get(&p.source_id).copied().unwrap_or(false)
        })
        .cloned()
        .collect()
}

pub fn remove_pending_in_place(
    pending: &[PendingRecord],
    consumed: &[PendingRecord],
) -> Vec<PendingRecord> {
    if consumed.is_empty() {
        return pending.to_vec();
    }
    let mut rem_counts: HashMap<(String, i64, String), usize> = HashMap::new();
    for c in consumed {
        *rem_counts
            .entry((c.id.clone(), c.version, c.source_id.clone()))
            .or_insert(0) += 1;
    }
    let mut out = Vec::with_capacity(pending.len().saturating_sub(consumed.len()));
    for p in pending {
        let k = (p.id.clone(), p.version, p.source_id.clone());
        if let Some(cnt) = rem_counts.get_mut(&k) {
            if *cnt > 0 {
                *cnt -= 1;
                continue;
            }
        }
        out.push(p.clone());
    }
    out
}

pub fn memory_size(m: &TimelineMemory) -> usize {
    m.events.len() + m.directives.len() + m.facts.values().map(|v| v.len()).sum::<usize>()
}

pub fn event_threads(m: &TimelineMemory) -> (Vec<String>, HashMap<String, Vec<usize>>) {
    let mut by: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, e) in m.events.iter().enumerate() {
        by.entry(e.thread.clone()).or_default().push(i);
    }
    let mut ids = Vec::new();
    for t in &m.threads {
        if by.get(&t.id).is_some_and(|list| !list.is_empty()) {
            ids.push(t.id.clone());
        }
    }
    (ids, by)
}

pub fn visible_references(refs: &[String], allowed: &HashMap<String, bool>) -> bool {
    !refs.is_empty()
        && refs
            .iter()
            .all(|id| allowed.get(id).copied().unwrap_or(false))
}

pub fn visible_timeline_memory(
    m: &TimelineMemory,
    allowed: &HashMap<String, bool>,
) -> TimelineMemory {
    project_timeline_memory(m, allowed, false)
}

pub fn project_timeline_memory(
    m: &TimelineMemory,
    allowed: &HashMap<String, bool>,
    rebase_titles: bool,
) -> TimelineMemory {
    let changed = m
        .events
        .iter()
        .any(|e| !visible_references(&e.records, allowed))
        || m.directives
            .iter()
            .any(|d| !visible_references(&d.records, allowed))
        || m.facts
            .values()
            .any(|vals| vals.iter().any(|v| !visible_references(&v.records, allowed)));
    if !changed {
        return m.clone();
    }
    let mut m_copy = m.clone();
    m_copy.reserve_thread_ids();
    let mut out = TimelineMemory {
        thread_sequence: m_copy.thread_sequence,
        ..Default::default()
    };
    let mut threads = HashMap::new();
    let mut partial = HashMap::new();
    let mut titles: HashMap<String, String> = HashMap::new();
    for e in &m_copy.events {
        if visible_references(&e.records, allowed) {
            out.events.push(e.clone());
            threads.insert(e.thread.clone(), true);
            if titles.get(&e.thread).is_none_or(|t| t.is_empty()) {
                titles.insert(e.thread.clone(), horizon_safety::author_excerpt(&e.text, 160));
            }
        } else {
            partial.insert(e.thread.clone(), true);
        }
    }
    for mut t in m_copy.threads {
        if threads.get(&t.id).copied().unwrap_or(false) {
            if rebase_titles && partial.get(&t.id).copied().unwrap_or(false) {
                if let Some(new_title) = titles.get(&t.id) {
                    t.title = new_title.clone();
                }
            }
            out.threads.push(t);
        }
    }
    for (key, vals) in &m_copy.facts {
        let kept: Vec<FactValue> = vals
            .iter()
            .filter(|v| visible_references(&v.records, allowed))
            .cloned()
            .collect();
        if !kept.is_empty() {
            out.facts.insert(key.clone(), kept);
        }
    }
    for key in &m_copy.fact_order {
        if out.facts.get(key).is_some_and(|v| !v.is_empty()) {
            out.fact_order.push(key.clone());
        }
    }
    for d in &m_copy.directives {
        if visible_references(&d.records, allowed) {
            out.directives.push(d.clone());
        }
    }
    out
}

pub fn visible_source_heads(
    store: &Store,
    overlay: Option<&Overlay>,
    revision: &str,
    scope: Scope,
) -> StoreResult<(Vec<Head>, HashMap<String, bool>)> {
    visible_source_heads_with_state(store, overlay, revision, scope, None)
}

pub fn visible_source_heads_with_state(
    store: &Store,
    overlay: Option<&Overlay>,
    revision: &str,
    scope: Scope,
    state: Option<&TimelineState>,
) -> StoreResult<(Vec<Head>, HashMap<String, bool>)> {
    let (_, heads) = store.heads(revision, scope.clone())?;
    let (latest_rev, latest) = store.heads("", scope.clone())?;
    let mut versions = HashMap::with_capacity(latest.len());
    for h in latest {
        versions.insert(h.id, h.version);
    }
    let loaded_state;
    let state_ref = match state {
        Some(st) => st,
        None => {
            loaded_state = match overlay {
                Some(ov) => ov.load_timelines(scope)?.0,
                None => empty_timeline_state(),
            };
            &loaded_state
        }
    };
    let mut allowed = HashMap::with_capacity(heads.len());
    for h in &heads {
        let mut ok = latest_rev == revision || versions.get(&h.id) == Some(&h.version);
        if let Some(prog) = state_ref.source_processed.get(&h.id) {
            if prog.version != h.version || prog.failed {
                ok = false;
            }
        }
        allowed.insert(h.id.clone(), ok);
    }
    Ok((heads, allowed))
}

// ============================================================================
// Timeline Identity Validation & hz_* Relational Projection (hz_views.go)
// ============================================================================

fn same_witnesses(a: &[String], b: &[String]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    if a == b {
        return true;
    }
    let mut ac = a.to_vec();
    let mut bc = b.to_vec();
    ac.sort();
    bc.sort();
    ac == bc
}

fn validate_bindings(tx: &Transaction<'_>, ws: &str, m: &TimelineMemory) -> StoreResult<()> {
    let mut next: HashMap<&str, (&str, &[String])> =
        HashMap::with_capacity(m.events.len() + m.facts.len() * 2);
    for ev in &m.events {
        next.insert(ev.event_id.as_str(), (ev.text.as_str(), ev.records.as_slice()));
    }
    for vs in m.facts.values() {
        for v in vs {
            next.insert(v.fact_id.as_str(), (v.value.as_str(), v.records.as_slice()));
        }
    }
    if next.is_empty() {
        return Ok(());
    }
    let mut stmt = tx
        .prepare(
            "SELECT v.event_id, v.summary, e.chunk_id
             FROM hz_events v JOIN hz_threads t ON t.thread_id = v.thread_id
             LEFT JOIN hz_evidence e ON e.target_kind = 'event' AND e.target_id = v.event_id
             WHERE t.workspace_id = ?1
             UNION ALL
             SELECT f.fact_id, f.value, e.chunk_id
             FROM hz_facts f
             LEFT JOIN hz_evidence e ON e.target_kind = 'fact' AND e.target_id = f.fact_id
             WHERE f.workspace_id = ?2",
        )
        .map_err(|e| StoreError::other(format!("read existing identity bindings: {e}")))?;
    let mut rows = stmt
        .query(params![ws, ws])
        .map_err(|e| StoreError::other(format!("read existing identity bindings: {e}")))?;
    let mut shared: HashMap<String, bool> = HashMap::new();
    while let Some(row) = rows.next()? {
        let id: String = row.get(0)?;
        let text: String = row.get(1)?;
        let chunk: Option<String> = row.get(2)?;
        let Some((b_text, b_refs)) = next.get(id.as_str()) else {
            continue;
        };
        if text != *b_text {
            return Err(StoreError::other("timeline identity cannot be reassigned"));
        }
        if let Some(chunk_id) = chunk {
            if !shared.get(&id).copied().unwrap_or(false) {
                let has = b_refs.iter().any(|r| r == &chunk_id);
                shared.insert(id, has);
            }
        }
    }
    for ok in shared.values() {
        if !*ok {
            return Err(StoreError::other(
                "timeline identity lost its original witnesses",
            ));
        }
    }
    Ok(())
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct HzThreadRow {
    thread_id: String,
    workspace_id: String,
    title: String,
    updated_at: String,
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct HzEventRow {
    event_id: String,
    thread_id: String,
    event_date: String,
    summary: String,
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct HzFactRow {
    fact_id: String,
    workspace_id: String,
    key: String,
    value: String,
    status: String,
    supersedes: String,
    updated_at: String,
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct HzDirectiveRow {
    directive_id: String,
    workspace_id: String,
    thread_id: String,
    text: String,
    date: String,
    updated_at: String,
}

struct HzEvidenceRow {
    target_kind: &'static str,
    target_id: String,
    chunk_id: String,
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct CachedFactKeyProjection {
    pub raw_vals: Vec<FactValue>,
    pub rows: Vec<HzFactRow>,
    pub refs_by_fact: Vec<(String, Vec<String>)>,
}

#[derive(Clone, Default)]
pub(crate) struct CachedWorkspaceHzProjection {
    pub last_timeline_token: String,
    pub last_raw_rev: i64,
    pub last_max_seq: i64,
    pub raw_threads: Vec<Thread>,
    pub raw_events: Vec<Event>,
    pub raw_directives: Vec<Directive>,
    pub threads: HashMap<String, HzThreadRow>,
    pub events: HashMap<String, HzEventRow>,
    pub event_refs: HashMap<String, Vec<String>>,
    pub non_fact_evidence_counts: HashMap<(&'static str, String, String), usize>,
    pub fact_keys_map: HashMap<Arc<str>, Arc<CachedFactKeyProjection>>,
    pub directives: HashMap<String, HzDirectiveRow>,
    pub settled_source_processed_ids: Arc<HashSet<String>>,
    pub settled_ids: Arc<HashSet<String>>,
    pub origin_time_by_ref: Arc<HashMap<String, String>>,
    pub known_missing_refs: Arc<HashSet<String>>,
}

#[derive(Default)]
pub(crate) struct SlotHzProjectionCache {
    pub by_workspace: HashMap<String, Arc<CachedWorkspaceHzProjection>>,
}

impl SlotHzProjectionCache {
    pub fn clear(&mut self) {
        self.by_workspace.clear();
    }
}

pub(crate) struct PendingHzProjectionCommit {
    pub ws_id: String,
    pub state: Arc<CachedWorkspaceHzProjection>,
}

fn scoped_hz_thread_key(ws_id: &str, raw_id: &str) -> String {
    if ws_id.is_empty() || ws_id == "global" {
        raw_id.to_string()
    } else {
        format!("{ws_id}:{raw_id}")
    }
}

fn resolve_event_date(ev: &Event, origin_time_by_ref: &HashMap<String, String>) -> String {
    let mut best_origin = String::new();
    for rid in &ev.records {
        if let Some(ts) = origin_time_by_ref.get(rid) {
            if !ts.is_empty() && compare_event_at(ts, &best_origin) == Ordering::Greater {
                best_origin = ts.clone();
            }
        }
    }
    let raw = ev.date.trim();
    if raw.is_empty() && !best_origin.is_empty() {
        if best_origin.len() >= 10 {
            let mut end = 10;
            while end > 0 && !best_origin.is_char_boundary(end) {
                end -= 1;
            }
            return best_origin[..end].to_string();
        }
        return best_origin;
    }
    raw.to_string()
}

fn collect_memory_cited_refs(mem: &TimelineMemory, fact_keys: &[String]) -> Vec<String> {
    let cap_hint = mem.events.len() * 2 + fact_keys.len() * 2 + mem.directives.len() * 2;
    if cap_hint == 0 {
        return Vec::new();
    }
    let mut seen = HashSet::with_capacity(cap_hint);
    let mut refs = Vec::with_capacity(cap_hint);
    for ev in &mem.events {
        for rid in &ev.records {
            if !rid.is_empty() && seen.insert(rid.clone()) {
                refs.push(rid.clone());
            }
        }
    }
    for key in fact_keys {
        if let Some(vals) = mem.facts.get(key) {
            for fv in vals {
                for rid in &fv.records {
                    if !rid.is_empty() && seen.insert(rid.clone()) {
                        refs.push(rid.clone());
                    }
                }
            }
        }
    }
    for dir in &mem.directives {
        for rid in &dir.records {
            let trimmed = rid.trim();
            if !trimmed.is_empty() && seen.insert(trimmed.to_string()) {
                refs.push(trimmed.to_string());
            }
        }
    }
    refs
}

fn load_hz_origin_time_for_refs_tx(
    tx: &Transaction<'_>,
    refs: &[String],
) -> HashMap<String, String> {
    let mut origin_time_by_ref = HashMap::with_capacity(refs.len());
    if refs.is_empty() {
        return origin_time_by_ref;
    }
    for batch in refs.chunks(400) {
        let ph = sql_placeholders(batch.len(), 1);
        let q_rec = format!("SELECT record_id, created_at FROM hz_records WHERE record_id IN ({ph})");
        if let Ok(mut stmt) = tx.prepare(&q_rec) {
            if let Ok(mut rows) = stmt.query(params_from_iter(batch.iter())) {
                while let Ok(Some(row)) = rows.next() {
                    if let (Ok(id), Ok(created)) =
                        (row.get::<_, String>(0), row.get::<_, String>(1))
                    {
                        if !id.is_empty() {
                            origin_time_by_ref.insert(id, created);
                        }
                    }
                }
            }
        }
        let q_chunk = format!(
            "SELECT c.chunk_id, r.created_at FROM hz_chunks c JOIN hz_records r ON r.record_id = c.record_id WHERE c.chunk_id IN ({ph})"
        );
        if let Ok(mut stmt) = tx.prepare(&q_chunk) {
            if let Ok(mut rows) = stmt.query(params_from_iter(batch.iter())) {
                while let Ok(Some(row)) = rows.next() {
                    if let (Ok(cid), Ok(created)) =
                        (row.get::<_, String>(0), row.get::<_, String>(1))
                    {
                        if !cid.is_empty() {
                            origin_time_by_ref.insert(cid, created);
                        }
                    }
                }
            }
        }
    }
    origin_time_by_ref
}

fn load_hz_origin_time_by_ref_tx(tx: &Transaction<'_>) -> HashMap<String, String> {
    let mut origin_time_by_ref = HashMap::new();
    let Ok(mut stmt) = tx.prepare(
        "SELECT c.chunk_id, r.record_id, r.created_at
         FROM hz_records r
         LEFT JOIN hz_chunks c ON c.record_id = r.record_id",
    ) else {
        return origin_time_by_ref;
    };
    let Ok(mut rows) = stmt.query([]) else {
        return origin_time_by_ref;
    };
    while let Ok(Some(row)) = rows.next() {
        let chunk_id: Option<String> = row.get(0).ok().flatten();
        let rec_id: String = row.get(1).unwrap_or_default();
        let created: String = row.get(2).unwrap_or_default();
        if !rec_id.is_empty() {
            origin_time_by_ref.insert(rec_id, created.clone());
        }
        if let Some(cid) = chunk_id {
            if !cid.is_empty() {
                origin_time_by_ref.insert(cid, created);
            }
        }
    }
    origin_time_by_ref
}

fn clear_workspace_hz_timeline_tx(tx: &Transaction<'_>, ws_id: &str) -> StoreResult<()> {
    let stmts = [
        "DELETE FROM hz_evidence WHERE target_kind = 'event' AND target_id IN (SELECT e.event_id FROM hz_events e JOIN hz_threads t ON t.thread_id = e.thread_id WHERE t.workspace_id = ?1)",
        "DELETE FROM hz_evidence WHERE target_kind = 'fact' AND target_id IN (SELECT fact_id FROM hz_facts WHERE workspace_id = ?1)",
        "DELETE FROM hz_evidence WHERE target_kind = 'thread' AND target_id IN (SELECT thread_id FROM hz_threads WHERE workspace_id = ?1)",
        "DELETE FROM hz_evidence WHERE target_kind = 'directive' AND target_id IN (SELECT directive_id FROM hz_directives WHERE workspace_id = ?1)",
        "DELETE FROM hz_events WHERE thread_id IN (SELECT thread_id FROM hz_threads WHERE workspace_id = ?1)",
        "DELETE FROM hz_threads WHERE workspace_id = ?1",
        "DELETE FROM hz_facts WHERE workspace_id = ?1",
        "DELETE FROM hz_directives WHERE workspace_id = ?1",
    ];
    for q in stmts {
        tx.execute(q, params![ws_id])
            .map_err(|e| StoreError::other(format!("clear hz_* timeline projection: {e}")))?;
    }
    Ok(())
}

fn insert_hz_threads_and_events_tx(
    tx: &Transaction<'_>,
    ws_id: &str,
    now: &str,
    mem: &TimelineMemory,
    origin_time_by_ref: &HashMap<String, String>,
    evidence_rows: &mut Vec<HzEvidenceRow>,
) -> StoreResult<()> {
    let mut known_threads = HashSet::with_capacity(mem.threads.len() + 8);
    let mut thread_rows = Vec::with_capacity(mem.threads.len() + 4);
    for th in &mem.threads {
        let tid = scoped_hz_thread_key(ws_id, &th.id);
        known_threads.insert(tid.clone());
        thread_rows.push(HzThreadRow {
            thread_id: tid,
            workspace_id: ws_id.to_string(),
            title: th.title.clone(),
            updated_at: now.to_string(),
        });
    }
    let mut event_rows = Vec::with_capacity(mem.events.len());
    for ev in &mem.events {
        let tid = scoped_hz_thread_key(ws_id, &ev.thread);
        if known_threads.insert(tid.clone()) {
            thread_rows.push(HzThreadRow {
                thread_id: tid.clone(),
                workspace_id: ws_id.to_string(),
                title: ev.thread.clone(),
                updated_at: now.to_string(),
            });
        }
        let ev_id = ev.event_id.clone();
        let ev_date = resolve_event_date(ev, origin_time_by_ref);
        event_rows.push(HzEventRow {
            event_id: ev_id.clone(),
            thread_id: tid.clone(),
            event_date: ev_date,
            summary: ev.text.clone(),
        });
        for rec_id in &ev.records {
            if rec_id.is_empty() {
                continue;
            }
            evidence_rows.push(HzEvidenceRow {
                target_kind: "event",
                target_id: ev_id.clone(),
                chunk_id: rec_id.clone(),
            });
            evidence_rows.push(HzEvidenceRow {
                target_kind: "thread",
                target_id: tid.clone(),
                chunk_id: rec_id.clone(),
            });
        }
    }

    for batch in thread_rows.chunks(150) {
        let mut sql = String::from(
            "INSERT OR REPLACE INTO hz_threads(thread_id, workspace_id, title, status, updated_at) VALUES ",
        );
        let mut bind: Vec<rusqlite::types::Value> = Vec::with_capacity(batch.len() * 4);
        for (i, tr) in batch.iter().enumerate() {
            if i > 0 {
                sql.push(',');
            }
            let b = i * 4;
            sql.push_str(&format!(
                "(?{},?{},?{},'active',?{})",
                b + 1,
                b + 2,
                b + 3,
                b + 4
            ));
            bind.push(rusqlite::types::Value::Text(tr.thread_id.clone()));
            bind.push(rusqlite::types::Value::Text(tr.workspace_id.clone()));
            bind.push(rusqlite::types::Value::Text(tr.title.clone()));
            bind.push(rusqlite::types::Value::Text(tr.updated_at.clone()));
        }
        tx.execute(&sql, params_from_iter(bind))
            .map_err(|e| StoreError::other(format!("insert hz_threads: {e}")))?;
    }

    for batch in event_rows.chunks(200) {
        let mut sql = String::from(
            "INSERT OR REPLACE INTO hz_events(event_id, thread_id, event_date, summary) VALUES ",
        );
        let mut bind: Vec<rusqlite::types::Value> = Vec::with_capacity(batch.len() * 4);
        for (i, er) in batch.iter().enumerate() {
            if i > 0 {
                sql.push(',');
            }
            let b = i * 4;
            sql.push_str(&format!("(?{},?{},?{},?{})", b + 1, b + 2, b + 3, b + 4));
            bind.push(rusqlite::types::Value::Text(er.event_id.clone()));
            bind.push(rusqlite::types::Value::Text(er.thread_id.clone()));
            bind.push(rusqlite::types::Value::Text(er.event_date.clone()));
            bind.push(rusqlite::types::Value::Text(er.summary.clone()));
        }
        tx.execute(&sql, params_from_iter(bind))
            .map_err(|e| StoreError::other(format!("insert hz_events: {e}")))?;
    }
    Ok(())
}

fn insert_hz_facts_chronologically_tx(
    tx: &Transaction<'_>,
    ws_id: &str,
    now: &str,
    facts: &BTreeMap<String, Vec<FactValue>>,
    keys: &[String],
    origin_time_by_ref: &HashMap<String, String>,
    evidence_rows: &mut Vec<HzEvidenceRow>,
) -> StoreResult<()> {
    let mut fact_rows = Vec::with_capacity(keys.len() * 2);
    for key in keys {
        let raw_vals = facts.get(key).map(|v| v.as_slice()).unwrap_or(&[]);
        let mut vals = ordered_fact_values(raw_vals, Some(origin_time_by_ref));
        let mut current = current_fact_index(&vals);
        if current >= 0 && (current as usize) != vals.len() - 1 {
            let active = vals.remove(current as usize);
            vals.push(active);
            current = (vals.len() - 1) as isize;
        }
        let mut prev_fact_id = String::new();
        for (idx, fv) in vals.iter().enumerate() {
            let fact_id = fv.fact_id.clone();
            let status = if (idx as isize) != current {
                "superseded"
            } else if fv.conflict {
                "proposed"
            } else {
                "confirmed"
            };
            let supersedes = if idx > 0 {
                prev_fact_id.clone()
            } else {
                String::new()
            };
            let mut updated_at =
                resolve_fact_origin_time_refs(&fv.records, &fv.date, Some(origin_time_by_ref));
            if updated_at.is_empty() && !has_evidence_clock(&fv.records, Some(origin_time_by_ref))
            {
                updated_at = now.to_string();
            }
            fact_rows.push(HzFactRow {
                fact_id: fact_id.clone(),
                workspace_id: ws_id.to_string(),
                key: key.clone(),
                value: fv.value.clone(),
                status: status.to_string(),
                supersedes,
                updated_at,
            });
            for rec_id in &fv.records {
                if rec_id.is_empty() {
                    continue;
                }
                evidence_rows.push(HzEvidenceRow {
                    target_kind: "fact",
                    target_id: fact_id.clone(),
                    chunk_id: rec_id.clone(),
                });
            }
            prev_fact_id = fact_id;
        }
    }

    for batch in fact_rows.chunks(120) {
        let mut sql = String::from(
            "INSERT OR REPLACE INTO hz_facts(fact_id, workspace_id, key, value, status, supersedes_fact_id, updated_at) VALUES ",
        );
        let mut bind: Vec<rusqlite::types::Value> = Vec::with_capacity(batch.len() * 7);
        for (i, fr) in batch.iter().enumerate() {
            if i > 0 {
                sql.push(',');
            }
            let b = i * 7;
            sql.push_str(&format!(
                "(?{},?{},?{},?{},?{},?{},?{})",
                b + 1,
                b + 2,
                b + 3,
                b + 4,
                b + 5,
                b + 6,
                b + 7
            ));
            bind.push(rusqlite::types::Value::Text(fr.fact_id.clone()));
            bind.push(rusqlite::types::Value::Text(fr.workspace_id.clone()));
            bind.push(rusqlite::types::Value::Text(fr.key.clone()));
            bind.push(rusqlite::types::Value::Text(fr.value.clone()));
            bind.push(rusqlite::types::Value::Text(fr.status.clone()));
            bind.push(rusqlite::types::Value::Text(fr.supersedes.clone()));
            bind.push(rusqlite::types::Value::Text(fr.updated_at.clone()));
        }
        tx.execute(&sql, params_from_iter(bind))
            .map_err(|e| StoreError::other(format!("insert hz_facts: {e}")))?;
    }
    Ok(())
}

fn stable_hz_directive_id(ws_id: &str, text: &str) -> String {
    let joined = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let norm = crate::types::go_strings_to_lower(&joined);
    let mut hasher = Sha256::new();
    hasher.update(ws_id.as_bytes());
    hasher.update([0u8]);
    hasher.update(norm.as_bytes());
    let sum = hasher.finalize();
    format!("{ws_id}:dir:{}", hex::encode(&sum[..6]))
}

fn resolve_directive_origin_time(
    d: &Directive,
    origin_time_by_ref: &HashMap<String, String>,
    now: &str,
) -> String {
    let mut best = String::new();
    for rid in &d.records {
        if let Some(ts) = origin_time_by_ref.get(rid) {
            if !ts.is_empty() && compare_event_at(ts, &best) == Ordering::Greater {
                best = ts.clone();
            }
        }
    }
    if !best.is_empty() || has_evidence_clock(&d.records, Some(origin_time_by_ref)) {
        return best;
    }
    let ts = normalize_hz_fact_time(&d.date);
    if !ts.is_empty() {
        return ts;
    }
    now.to_string()
}

fn insert_hz_directives_tx(
    tx: &Transaction<'_>,
    ws_id: &str,
    now: &str,
    directives: &[Directive],
    origin_time_by_ref: &HashMap<String, String>,
    evidence_rows: &mut Vec<HzEvidenceRow>,
) -> StoreResult<()> {
    if directives.is_empty() {
        return Ok(());
    }
    let mut seen_ev: HashSet<(String, String)> = HashSet::with_capacity(directives.len() * 2);
    let mut dir_rows = Vec::with_capacity(directives.len());

    for d in directives {
        let txt = d.text.trim();
        if txt.is_empty() {
            continue;
        }
        let dir_id = stable_hz_directive_id(ws_id, txt);
        let th_trimmed = d.thread.trim();
        let thread_id = if th_trimmed.is_empty() {
            String::new()
        } else {
            scoped_hz_thread_key(ws_id, th_trimmed)
        };
        let date_str = d.date.trim().to_string();
        let updated_at = resolve_directive_origin_time(d, origin_time_by_ref, now);
        dir_rows.push(HzDirectiveRow {
            directive_id: dir_id.clone(),
            workspace_id: ws_id.to_string(),
            thread_id,
            text: txt.to_string(),
            date: date_str,
            updated_at,
        });
        for raw_rec_id in &d.records {
            let rec_id = raw_rec_id.trim();
            if rec_id.is_empty() {
                continue;
            }
            if seen_ev.insert((dir_id.clone(), rec_id.to_string())) {
                evidence_rows.push(HzEvidenceRow {
                    target_kind: "directive",
                    target_id: dir_id.clone(),
                    chunk_id: rec_id.to_string(),
                });
            }
        }
    }

    for batch in dir_rows.chunks(150) {
        let mut sql = String::from(
            "INSERT OR REPLACE INTO hz_directives(directive_id, workspace_id, thread_id, text, date, updated_at) VALUES ",
        );
        let mut bind: Vec<rusqlite::types::Value> = Vec::with_capacity(batch.len() * 6);
        for (i, dr) in batch.iter().enumerate() {
            if i > 0 {
                sql.push(',');
            }
            let b = i * 6;
            sql.push_str(&format!(
                "(?{},?{},?{},?{},?{},?{})",
                b + 1,
                b + 2,
                b + 3,
                b + 4,
                b + 5,
                b + 6
            ));
            bind.push(rusqlite::types::Value::Text(dr.directive_id.clone()));
            bind.push(rusqlite::types::Value::Text(dr.workspace_id.clone()));
            bind.push(rusqlite::types::Value::Text(dr.thread_id.clone()));
            bind.push(rusqlite::types::Value::Text(dr.text.clone()));
            bind.push(rusqlite::types::Value::Text(dr.date.clone()));
            bind.push(rusqlite::types::Value::Text(dr.updated_at.clone()));
        }
        tx.execute(&sql, params_from_iter(bind))
            .map_err(|e| StoreError::other(format!("insert hz_directives: {e}")))?;
    }
    Ok(())
}

fn batch_insert_hz_evidence_tx(tx: &Transaction<'_>, rows: &[HzEvidenceRow]) -> StoreResult<()> {
    if rows.is_empty() {
        return Ok(());
    }
    for batch in rows.chunks(300) {
        let mut sql =
            String::from("INSERT INTO hz_evidence(target_kind, target_id, chunk_id) VALUES ");
        let mut bind: Vec<rusqlite::types::Value> = Vec::with_capacity(batch.len() * 3);
        for (i, r) in batch.iter().enumerate() {
            if i > 0 {
                sql.push(',');
            }
            let b = i * 3;
            sql.push_str(&format!("(?{},?{},?{})", b + 1, b + 2, b + 3));
            bind.push(rusqlite::types::Value::Text(r.target_kind.to_string()));
            bind.push(rusqlite::types::Value::Text(r.target_id.clone()));
            bind.push(rusqlite::types::Value::Text(r.chunk_id.clone()));
        }
        tx.execute(&sql, params_from_iter(bind))
            .map_err(|e| StoreError::other(format!("insert hz_evidence batch: {e}")))?;
    }
    Ok(())
}

fn collect_settled_record_id_slice(state: &TimelineState, fact_keys: &[String]) -> Vec<String> {
    let cap_hint = state.source_processed.len()
        + state.memory.events.len() * 2
        + fact_keys.len() * 2
        + state.memory.directives.len() * 2;
    if cap_hint == 0 {
        return Vec::new();
    }
    let mut seen = HashSet::with_capacity(cap_hint);
    let mut out = Vec::with_capacity(cap_hint);
    for (id, prog) in &state.source_processed {
        if !prog.failed && !id.is_empty() && seen.insert(id.clone()) {
            out.push(id.clone());
        }
    }
    for ev in &state.memory.events {
        for rid in &ev.records {
            if !rid.is_empty() && seen.insert(rid.clone()) {
                out.push(rid.clone());
            }
        }
    }
    for key in fact_keys {
        if let Some(vals) = state.memory.facts.get(key) {
            for fv in vals {
                for rid in &fv.records {
                    if !rid.is_empty() && seen.insert(rid.clone()) {
                        out.push(rid.clone());
                    }
                }
            }
        }
    }
    for dir in &state.memory.directives {
        for rid in &dir.records {
            if !rid.is_empty() && seen.insert(rid.clone()) {
                out.push(rid.clone());
            }
        }
    }
    out
}

fn sync_hz_records_consolidated_flags_tx(
    tx: &Transaction<'_>,
    ws_id: &str,
    state: &TimelineState,
    fact_keys: &[String],
) -> StoreResult<()> {
    tx.execute(
        "UPDATE hz_records SET consolidated = 0 WHERE workspace_id = ?1",
        params![ws_id],
    )
    .map_err(|e| StoreError::other(format!("reset hz_records consolidated flags: {e}")))?;

    let settled_ids = collect_settled_record_id_slice(state, fact_keys);
    if settled_ids.is_empty() {
        return Ok(());
    }
    for batch in settled_ids.chunks(400) {
        let ph = sql_placeholders(batch.len(), 1);
        let q_direct =
            format!("UPDATE hz_records SET consolidated = 1 WHERE record_id IN ({ph})");
        tx.execute(&q_direct, params_from_iter(batch.iter()))
            .map_err(|e| StoreError::other(format!("mark hz_records consolidated direct: {e}")))?;

        let q_chunks = format!(
            "UPDATE hz_records SET consolidated = 1 WHERE record_id IN (SELECT record_id FROM hz_chunks WHERE chunk_id IN ({ph}))"
        );
        tx.execute(&q_chunks, params_from_iter(batch.iter()))
            .map_err(|e| StoreError::other(format!("mark hz_records consolidated chunks: {e}")))?;
    }
    Ok(())
}

fn read_tx_raw_rev_and_seq(tx: &Transaction<'_>) -> (i64, i64) {
    let rev = tx
        .prepare_cached("SELECT value FROM meta WHERE key='revision'")
        .ok()
        .and_then(|mut s| s.query_row([], |r| r.get::<_, String>(0)).ok())
        .and_then(|v| v.parse::<i64>().ok())
        .unwrap_or(0);
    let seq = tx
        .prepare_cached("SELECT value FROM meta WHERE key='seq'")
        .ok()
        .and_then(|mut s| s.query_row([], |r| r.get::<_, String>(0)).ok())
        .and_then(|v| v.parse::<i64>().ok())
        .unwrap_or(0);
    (rev, seq)
}

fn inspect_delta_records_since_tx(
    tx: &Transaction<'_>,
    last_raw_rev: i64,
    last_max_seq: i64,
    cur_raw_rev: i64,
) -> Option<HashSet<String>> {
    if cur_raw_rev < last_raw_rev {
        return None;
    }
    if cur_raw_rev == last_raw_rev {
        return Some(HashSet::new());
    }
    let mut stmt = tx
        .prepare_cached(
            "SELECT id, seq, rev_to FROM record_versions WHERE rev_from > ?1",
        )
        .ok()?;
    let mut rows = stmt.query(params![last_raw_rev]).ok()?;
    let mut added_ids = HashSet::new();
    while let Some(row) = rows.next().ok()? {
        let id: String = row.get(0).ok()?;
        let seq: i64 = row.get(1).ok()?;
        let rev_to: Option<i64> = row.get(2).ok()?;
        if rev_to.is_some() || seq <= last_max_seq {
            // A record was replaced or deleted between last_raw_rev and cur_raw_rev;
            // fall back to full sync so consolidated/evidence invariants stay 100% exact.
            return None;
        }
        added_ids.insert(id);
    }
    if added_ids.is_empty() {
        // Pure-delete PutRequest advanced revision without inserting new versions.
        return None;
    }
    Some(added_ids)
}

fn project_one_fact_key(
    ws_id: &str,
    now: &str,
    key: &str,
    raw_vals: &[FactValue],
    origin_time_by_ref: &HashMap<String, String>,
    prev_rows_opt: Option<&[HzFactRow]>,
) -> CachedFactKeyProjection {
    let mut vals = ordered_fact_values(raw_vals, Some(origin_time_by_ref));
    let mut current = current_fact_index(&vals);
    if current >= 0 && (current as usize) != vals.len() - 1 {
        let active = vals.remove(current as usize);
        vals.push(active);
        current = (vals.len() - 1) as isize;
    }
    let mut rows = Vec::with_capacity(vals.len());
    let mut refs_by_fact = Vec::with_capacity(vals.len());
    let mut prev_fact_id = String::new();
    for (idx, fv) in vals.iter().enumerate() {
        let fact_id = fv.fact_id.clone();
        let status = if (idx as isize) != current {
            "superseded"
        } else if fv.conflict {
            "proposed"
        } else {
            "confirmed"
        };
        let supersedes = if idx > 0 {
            prev_fact_id.clone()
        } else {
            String::new()
        };
        let mut updated_at =
            resolve_fact_origin_time_refs(&fv.records, &fv.date, Some(origin_time_by_ref));
        if updated_at.is_empty() && !has_evidence_clock(&fv.records, Some(origin_time_by_ref)) {
            updated_at = prev_rows_opt
                .and_then(|old_rows| old_rows.iter().find(|r| r.fact_id == fact_id))
                .filter(|old| {
                    old.workspace_id == ws_id
                        && old.key == key
                        && old.value == fv.value
                        && old.status == status
                        && old.supersedes == supersedes
                        && !old.updated_at.is_empty()
                })
                .map(|old| old.updated_at.clone())
                .unwrap_or_else(|| now.to_string());
        }
        rows.push(HzFactRow {
            fact_id: fact_id.clone(),
            workspace_id: ws_id.to_string(),
            key: key.to_string(),
            value: fv.value.clone(),
            status: status.to_string(),
            supersedes,
            updated_at,
        });
        let refs_non_empty: Vec<String> = fv
            .records
            .iter()
            .filter(|r| !r.is_empty())
            .cloned()
            .collect();
        refs_by_fact.push((fact_id.clone(), refs_non_empty));
        prev_fact_id = fact_id;
    }
    CachedFactKeyProjection {
        raw_vals: raw_vals.to_vec(),
        rows,
        refs_by_fact,
    }
}

#[allow(clippy::type_complexity)]
fn build_non_fact_projection(
    ws_id: &str,
    now: &str,
    mem: &TimelineMemory,
    origin_time_by_ref: &HashMap<String, String>,
    prev_opt: Option<&CachedWorkspaceHzProjection>,
) -> (
    HashMap<String, HzThreadRow>,
    HashMap<String, HzEventRow>,
    HashMap<String, Vec<String>>,
    HashMap<String, HzDirectiveRow>,
    HashMap<(&'static str, String, String), usize>,
) {
    let mut threads: HashMap<String, HzThreadRow> = HashMap::with_capacity(mem.threads.len() + 4);
    let mut known_threads: HashSet<String> = HashSet::with_capacity(mem.threads.len() + 8);
    for th in &mem.threads {
        let tid = scoped_hz_thread_key(ws_id, &th.id);
        known_threads.insert(tid.clone());
        let upd = prev_opt
            .and_then(|p| p.threads.get(&tid))
            .filter(|old| old.workspace_id == ws_id && old.title == th.title)
            .map(|old| old.updated_at.clone())
            .unwrap_or_else(|| now.to_string());
        threads.insert(
            tid.clone(),
            HzThreadRow {
                thread_id: tid,
                workspace_id: ws_id.to_string(),
                title: th.title.clone(),
                updated_at: upd,
            },
        );
    }

    let mut events: HashMap<String, HzEventRow> = HashMap::with_capacity(mem.events.len());
    let mut event_refs: HashMap<String, Vec<String>> = HashMap::with_capacity(mem.events.len());
    let ev_cap = mem.events.len() * 4 + mem.directives.len() * 2;
    let mut non_fact_evidence: HashMap<(&'static str, String, String), usize> =
        HashMap::with_capacity(ev_cap);

    for ev in &mem.events {
        let tid = scoped_hz_thread_key(ws_id, &ev.thread);
        if known_threads.insert(tid.clone()) {
            let upd = prev_opt
                .and_then(|p| p.threads.get(&tid))
                .filter(|old| old.workspace_id == ws_id && old.title == ev.thread)
                .map(|old| old.updated_at.clone())
                .unwrap_or_else(|| now.to_string());
            threads.insert(
                tid.clone(),
                HzThreadRow {
                    thread_id: tid.clone(),
                    workspace_id: ws_id.to_string(),
                    title: ev.thread.clone(),
                    updated_at: upd,
                },
            );
        }
        let ev_id = ev.event_id.clone();
        let ev_date = resolve_event_date(ev, origin_time_by_ref);
        events.insert(
            ev_id.clone(),
            HzEventRow {
                event_id: ev_id.clone(),
                thread_id: tid.clone(),
                event_date: ev_date,
                summary: ev.text.clone(),
            },
        );
        let mut refs_non_empty = Vec::with_capacity(ev.records.len());
        for rec_id in &ev.records {
            if rec_id.is_empty() {
                continue;
            }
            refs_non_empty.push(rec_id.clone());
            *non_fact_evidence
                .entry(("event", ev_id.clone(), rec_id.clone()))
                .or_insert(0) += 1;
            *non_fact_evidence
                .entry(("thread", tid.clone(), rec_id.clone()))
                .or_insert(0) += 1;
        }
        event_refs.insert(ev_id, refs_non_empty);
    }

    let mut directives: HashMap<String, HzDirectiveRow> =
        HashMap::with_capacity(mem.directives.len());
    let mut seen_dir_ev: HashSet<(String, String)> =
        HashSet::with_capacity(mem.directives.len() * 2);
    for d in &mem.directives {
        let txt = d.text.trim();
        if txt.is_empty() {
            continue;
        }
        let dir_id = stable_hz_directive_id(ws_id, txt);
        let th_trimmed = d.thread.trim();
        let thread_id = if th_trimmed.is_empty() {
            String::new()
        } else {
            scoped_hz_thread_key(ws_id, th_trimmed)
        };
        let date_str = d.date.trim().to_string();
        let mut updated_at = resolve_directive_origin_time(d, origin_time_by_ref, "");
        if updated_at.is_empty()
            && !has_evidence_clock(&d.records, Some(origin_time_by_ref))
            && normalize_hz_fact_time(&d.date).is_empty()
        {
            updated_at = prev_opt
                .and_then(|p| p.directives.get(&dir_id))
                .filter(|old| {
                    old.workspace_id == ws_id
                        && old.thread_id == thread_id
                        && old.text == txt
                        && old.date == date_str
                        && !old.updated_at.is_empty()
                })
                .map(|old| old.updated_at.clone())
                .unwrap_or_else(|| now.to_string());
        }
        directives.insert(
            dir_id.clone(),
            HzDirectiveRow {
                directive_id: dir_id.clone(),
                workspace_id: ws_id.to_string(),
                thread_id,
                text: txt.to_string(),
                date: date_str,
                updated_at,
            },
        );
        for raw_rec_id in &d.records {
            let rec_id = raw_rec_id.trim();
            if rec_id.is_empty() {
                continue;
            }
            if seen_dir_ev.insert((dir_id.clone(), rec_id.to_string())) {
                *non_fact_evidence
                    .entry(("directive", dir_id.clone(), rec_id.to_string()))
                    .or_insert(0) += 1;
            }
        }
    }

    (threads, events, event_refs, directives, non_fact_evidence)
}

fn seed_full_cached_hz_projection(
    ws_id: &str,
    now: &str,
    next_token: &str,
    cur_raw_rev: i64,
    cur_max_seq: i64,
    state: &TimelineState,
    fact_keys: &[String],
    cited_refs: &[String],
    origin_time_by_ref: HashMap<String, String>,
) -> Arc<CachedWorkspaceHzProjection> {
    let mut missing = HashSet::new();
    for r in cited_refs {
        if !origin_time_by_ref.contains_key(r) {
            missing.insert(r.clone());
        }
    }
    let (threads, events, event_refs, directives, non_fact_evidence_counts) =
        build_non_fact_projection(ws_id, now, &state.memory, &origin_time_by_ref, None);
    let mut fact_keys_map: HashMap<Arc<str>, Arc<CachedFactKeyProjection>> =
        HashMap::with_capacity(fact_keys.len());
    for key in fact_keys {
        let raw_vals = state
            .memory
            .facts
            .get(key)
            .map(|v| v.as_slice())
            .unwrap_or(&[]);
        let entry = project_one_fact_key(ws_id, now, key, raw_vals, &origin_time_by_ref, None);
        fact_keys_map.insert(Arc::<str>::from(key.as_str()), Arc::new(entry));
    }
    let sp_ids: HashSet<String> = state
        .source_processed
        .iter()
        .filter(|(id, p)| !p.failed && !id.is_empty())
        .map(|(id, _)| id.clone())
        .collect();
    let settled_ids: HashSet<String> = collect_settled_record_id_slice(state, fact_keys)
        .into_iter()
        .collect();

    Arc::new(CachedWorkspaceHzProjection {
        last_timeline_token: next_token.to_string(),
        last_raw_rev: cur_raw_rev,
        last_max_seq: cur_max_seq,
        raw_threads: state.memory.threads.clone(),
        raw_events: state.memory.events.clone(),
        raw_directives: state.memory.directives.clone(),
        threads,
        events,
        event_refs,
        non_fact_evidence_counts,
        fact_keys_map,
        directives,
        settled_source_processed_ids: Arc::new(sp_ids),
        settled_ids: Arc::new(settled_ids),
        origin_time_by_ref: Arc::new(origin_time_by_ref),
        known_missing_refs: Arc::new(missing),
    })
}

fn diff_evidence_counts_tx(
    tx: &Transaction<'_>,
    old_counts: &HashMap<(&'static str, String, String), usize>,
    new_counts: &HashMap<(&'static str, String, String), usize>,
) -> StoreResult<()> {
    if old_counts.is_empty() && new_counts.is_empty() {
        return Ok(());
    }
    let mut del_ev = tx
        .prepare_cached(
            "DELETE FROM hz_evidence WHERE target_kind = ?1 AND target_id = ?2 AND chunk_id = ?3",
        )
        .map_err(|e| StoreError::other(format!("prepare delete hz_evidence: {e}")))?;
    let mut ins_ev = tx
        .prepare_cached(
            "INSERT INTO hz_evidence(target_kind, target_id, chunk_id) VALUES (?1, ?2, ?3)",
        )
        .map_err(|e| StoreError::other(format!("prepare insert hz_evidence: {e}")))?;

    for (key, &old_cnt) in old_counts {
        let new_cnt = new_counts.get(key).copied().unwrap_or(0);
        if new_cnt < old_cnt {
            del_ev
                .execute(params![key.0, key.1, key.2])
                .map_err(|e| StoreError::other(format!("delete hz_evidence: {e}")))?;
            for _ in 0..new_cnt {
                ins_ev
                    .execute(params![key.0, key.1, key.2])
                    .map_err(|e| StoreError::other(format!("insert hz_evidence: {e}")))?;
            }
        }
    }
    for (key, &new_cnt) in new_counts {
        let old_cnt = old_counts.get(key).copied().unwrap_or(0);
        if new_cnt > old_cnt {
            for _ in 0..(new_cnt - old_cnt) {
                ins_ev
                    .execute(params![key.0, key.1, key.2])
                    .map_err(|e| StoreError::other(format!("insert hz_evidence: {e}")))?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn try_apply_per_key_incremental_hz_tx(
    tx: &Transaction<'_>,
    ws_id: &str,
    now: &str,
    next_token: &str,
    cur_raw_rev: i64,
    cur_max_seq: i64,
    state: &TimelineState,
    prev: &Arc<CachedWorkspaceHzProjection>,
    newly_appended_ids: &HashSet<String>,
) -> StoreResult<Option<Arc<CachedWorkspaceHzProjection>>> {
    for r in newly_appended_ids {
        if prev.known_missing_refs.contains(r) {
            return Ok(None);
        }
    }

    let mem = &state.memory;
    let non_fact_changed = mem.threads != prev.raw_threads
        || mem.events != prev.raw_events
        || mem.directives != prev.raw_directives;

    let mut removed_fact_keys: Vec<Arc<str>> = Vec::new();
    for old_k in prev.fact_keys_map.keys() {
        if !mem.facts.contains_key(old_k.as_ref()) {
            removed_fact_keys.push(Arc::clone(old_k));
        }
    }

    let mut dirty_fact_keys: Vec<&String> = Vec::new();
    let mut fact_records_may_have_shrunk = !removed_fact_keys.is_empty();
    for (k, vals) in &mem.facts {
        match prev.fact_keys_map.get(k.as_str()) {
            Some(old_entry) if old_entry.raw_vals == *vals => {}
            Some(old_entry) => {
                dirty_fact_keys.push(k);
                if !fact_records_may_have_shrunk {
                    for old_fv in &old_entry.raw_vals {
                        for old_r in &old_fv.records {
                            if !old_r.is_empty()
                                && !vals.iter().any(|nfv| nfv.records.contains(old_r))
                            {
                                fact_records_may_have_shrunk = true;
                                break;
                            }
                        }
                        if fact_records_may_have_shrunk {
                            break;
                        }
                    }
                }
            }
            None => {
                dirty_fact_keys.push(k);
            }
        }
    }

    // Collect only brand-new cited refs from changed components that are neither in
    // `prev.origin_time_by_ref` nor in `prev.known_missing_refs`.
    let mut to_fetch_set: HashSet<String> = HashSet::new();
    let mut to_fetch: Vec<String> = Vec::new();
    let mut maybe_queue_ref = |rid: &str| {
        if !rid.is_empty()
            && !prev.origin_time_by_ref.contains_key(rid)
            && !prev.known_missing_refs.contains(rid)
            && !to_fetch_set.contains(rid)
        {
            let owned = rid.to_string();
            to_fetch_set.insert(owned.clone());
            to_fetch.push(owned);
        }
    };
    if non_fact_changed {
        for ev in &mem.events {
            for r in &ev.records {
                maybe_queue_ref(r);
            }
        }
        for d in &mem.directives {
            for r in &d.records {
                maybe_queue_ref(r.trim());
            }
        }
    }
    for &k in &dirty_fact_keys {
        if let Some(vals) = mem.facts.get(k) {
            for fv in vals {
                for r in &fv.records {
                    maybe_queue_ref(r);
                }
            }
        }
    }

    let (next_origins_arc, next_missing_arc) = if to_fetch.is_empty() {
        (
            Arc::clone(&prev.origin_time_by_ref),
            Arc::clone(&prev.known_missing_refs),
        )
    } else {
        let fetched = load_hz_origin_time_for_refs_tx(tx, &to_fetch);
        let next_origins = if fetched.is_empty() {
            Arc::clone(&prev.origin_time_by_ref)
        } else {
            let mut m = (*prev.origin_time_by_ref).clone();
            for (k, v) in &fetched {
                m.insert(k.clone(), v.clone());
            }
            Arc::new(m)
        };
        let mut newly_missing = Vec::new();
        for r in to_fetch {
            if !fetched.contains_key(&r) {
                newly_missing.push(r);
            }
        }
        let next_missing = if newly_missing.is_empty() {
            Arc::clone(&prev.known_missing_refs)
        } else {
            let mut s = (*prev.known_missing_refs).clone();
            for r in newly_missing {
                s.insert(r);
            }
            Arc::new(s)
        };
        (next_origins, next_missing)
    };

    // Validate identity bindings on changed events & dirty/removed facts in O(Delta)!
    if mem.events != prev.raw_events {
        let mut next_ev_map: HashMap<&str, (&str, &[String])> =
            HashMap::with_capacity(mem.events.len());
        for ev in &mem.events {
            next_ev_map.insert(
                ev.event_id.as_str(),
                (ev.text.as_str(), ev.records.as_slice()),
            );
        }
        for (ev_id, old_ev) in &prev.events {
            let Some((b_text, b_refs)) = next_ev_map.get(ev_id.as_str()) else {
                continue;
            };
            if old_ev.summary != *b_text {
                return Err(StoreError::other("timeline identity cannot be reassigned"));
            }
            if let Some(old_refs) = prev.event_refs.get(ev_id) {
                if !old_refs.is_empty() && !old_refs.iter().any(|c| b_refs.contains(c)) {
                    return Err(StoreError::other(
                        "timeline identity lost its original witnesses",
                    ));
                }
            }
        }
    }

    if !removed_fact_keys.is_empty() || !dirty_fact_keys.is_empty() {
        let mut dirty_next_facts: HashMap<&str, (&str, &[String])> = HashMap::new();
        for &k in &dirty_fact_keys {
            if let Some(vs) = mem.facts.get(k) {
                for v in vs {
                    dirty_next_facts.insert(
                        v.fact_id.as_str(),
                        (v.value.as_str(), v.records.as_slice()),
                    );
                }
            }
        }
        if !dirty_next_facts.is_empty() {
            let check_old_entry = |old_entry: &CachedFactKeyProjection| -> StoreResult<()> {
                for (row_idx, old_fact) in old_entry.rows.iter().enumerate() {
                    let Some((b_text, b_refs)) = dirty_next_facts.get(old_fact.fact_id.as_str())
                    else {
                        continue;
                    };
                    if old_fact.value != *b_text {
                        return Err(StoreError::other("timeline identity cannot be reassigned"));
                    }
                    let old_refs = &old_entry.refs_by_fact[row_idx].1;
                    if !old_refs.is_empty() && !old_refs.iter().any(|c| b_refs.contains(c)) {
                        return Err(StoreError::other(
                            "timeline identity lost its original witnesses",
                        ));
                    }
                }
                Ok(())
            };
            for rem_k in &removed_fact_keys {
                if let Some(old_entry) = prev.fact_keys_map.get(rem_k) {
                    check_old_entry(old_entry)?;
                }
            }
            for &dirty_k in &dirty_fact_keys {
                if let Some(old_entry) = prev.fact_keys_map.get(dirty_k.as_str()) {
                    check_old_entry(old_entry)?;
                }
            }
        }
    }

    // Apply SQLite diffs for non-fact tables ONLY if threads/events/directives changed.
    let (next_threads, next_events, next_event_refs, next_directives, next_non_fact_ev) =
        if non_fact_changed {
            let (nt, ne, ner, nd, nnfe) =
                build_non_fact_projection(ws_id, now, mem, &next_origins_arc, Some(prev));

            // 1. hz_threads diff
            {
                let mut del_stmt = tx
                    .prepare_cached("DELETE FROM hz_threads WHERE thread_id = ?1")
                    .map_err(|e| StoreError::other(format!("prepare delete hz_threads: {e}")))?;
                for old_id in prev.threads.keys() {
                    if !nt.contains_key(old_id) {
                        del_stmt
                            .execute(params![old_id])
                            .map_err(|e| StoreError::other(format!("delete hz_threads: {e}")))?;
                    }
                }
                let mut up_stmt = tx
                    .prepare_cached(
                        "INSERT OR REPLACE INTO hz_threads(thread_id, workspace_id, title, status, updated_at)
                         VALUES (?1, ?2, ?3, 'active', ?4)",
                    )
                    .map_err(|e| StoreError::other(format!("prepare upsert hz_threads: {e}")))?;
                for (id, row) in &nt {
                    if prev.threads.get(id) != Some(row) {
                        up_stmt
                            .execute(params![
                                row.thread_id,
                                row.workspace_id,
                                row.title,
                                row.updated_at
                            ])
                            .map_err(|e| StoreError::other(format!("insert hz_threads: {e}")))?;
                    }
                }
            }

            // 2. hz_events diff
            {
                let mut del_stmt = tx
                    .prepare_cached("DELETE FROM hz_events WHERE event_id = ?1")
                    .map_err(|e| StoreError::other(format!("prepare delete hz_events: {e}")))?;
                for old_id in prev.events.keys() {
                    if !ne.contains_key(old_id) {
                        del_stmt
                            .execute(params![old_id])
                            .map_err(|e| StoreError::other(format!("delete hz_events: {e}")))?;
                    }
                }
                let mut up_stmt = tx
                    .prepare_cached(
                        "INSERT OR REPLACE INTO hz_events(event_id, thread_id, event_date, summary)
                         VALUES (?1, ?2, ?3, ?4)",
                    )
                    .map_err(|e| StoreError::other(format!("prepare upsert hz_events: {e}")))?;
                for (id, row) in &ne {
                    if prev.events.get(id) != Some(row) {
                        up_stmt
                            .execute(params![
                                row.event_id,
                                row.thread_id,
                                row.event_date,
                                row.summary
                            ])
                            .map_err(|e| StoreError::other(format!("insert hz_events: {e}")))?;
                    }
                }
            }

            // 3. hz_directives diff
            {
                let mut del_stmt = tx
                    .prepare_cached("DELETE FROM hz_directives WHERE directive_id = ?1")
                    .map_err(|e| StoreError::other(format!("prepare delete hz_directives: {e}")))?;
                for old_id in prev.directives.keys() {
                    if !nd.contains_key(old_id) {
                        del_stmt
                            .execute(params![old_id])
                            .map_err(|e| StoreError::other(format!("delete hz_directives: {e}")))?;
                    }
                }
                let mut up_stmt = tx
                    .prepare_cached(
                        "INSERT OR REPLACE INTO hz_directives(directive_id, workspace_id, thread_id, text, date, updated_at)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                    )
                    .map_err(|e| StoreError::other(format!("prepare upsert hz_directives: {e}")))?;
                for (id, row) in &nd {
                    if prev.directives.get(id) != Some(row) {
                        up_stmt
                            .execute(params![
                                row.directive_id,
                                row.workspace_id,
                                row.thread_id,
                                row.text,
                                row.date,
                                row.updated_at
                            ])
                            .map_err(|e| StoreError::other(format!("insert hz_directives: {e}")))?;
                    }
                }
            }

            diff_evidence_counts_tx(tx, &prev.non_fact_evidence_counts, &nnfe)?;
            (nt, ne, ner, nd, nnfe)
        } else {
            (
                prev.threads.clone(),
                prev.events.clone(),
                prev.event_refs.clone(),
                prev.directives.clone(),
                prev.non_fact_evidence_counts.clone(),
            )
        };

    // 4. O(Delta) per-key hz_facts & fact hz_evidence diff!
    let next_fact_keys_map = if removed_fact_keys.is_empty() && dirty_fact_keys.is_empty() {
        prev.fact_keys_map.clone()
    } else {
        let mut next_map = prev.fact_keys_map.clone();
        let mut old_dirty_rows: HashMap<String, HzFactRow> = HashMap::new();
        let mut new_dirty_rows: HashMap<String, HzFactRow> = HashMap::new();
        let mut old_dirty_ev: HashMap<(&'static str, String, String), usize> = HashMap::new();
        let mut new_dirty_ev: HashMap<(&'static str, String, String), usize> = HashMap::new();

        for rem_k in &removed_fact_keys {
            if let Some(old_entry) = next_map.remove(rem_k) {
                for r in &old_entry.rows {
                    old_dirty_rows.insert(r.fact_id.clone(), r.clone());
                }
                for (fid, refs) in &old_entry.refs_by_fact {
                    for cid in refs {
                        *old_dirty_ev
                            .entry(("fact", fid.clone(), cid.clone()))
                            .or_insert(0) += 1;
                    }
                }
            }
        }

        for &dirty_k in &dirty_fact_keys {
            let prev_entry_opt = next_map.get(dirty_k.as_str()).cloned();
            if let Some(ref old_entry) = prev_entry_opt {
                for r in &old_entry.rows {
                    old_dirty_rows.insert(r.fact_id.clone(), r.clone());
                }
                for (fid, refs) in &old_entry.refs_by_fact {
                    for cid in refs {
                        *old_dirty_ev
                            .entry(("fact", fid.clone(), cid.clone()))
                            .or_insert(0) += 1;
                    }
                }
            }
            let raw_vals = mem.facts.get(dirty_k).map(|v| v.as_slice()).unwrap_or(&[]);
            let new_entry = project_one_fact_key(
                ws_id,
                now,
                dirty_k,
                raw_vals,
                &next_origins_arc,
                prev_entry_opt.as_ref().map(|e| e.rows.as_slice()),
            );
            for r in &new_entry.rows {
                new_dirty_rows.insert(r.fact_id.clone(), r.clone());
            }
            for (fid, refs) in &new_entry.refs_by_fact {
                for cid in refs {
                    *new_dirty_ev
                        .entry(("fact", fid.clone(), cid.clone()))
                        .or_insert(0) += 1;
                }
            }
            next_map.insert(Arc::<str>::from(dirty_k.as_str()), Arc::new(new_entry));
        }

        {
            let mut del_stmt = tx
                .prepare_cached("DELETE FROM hz_facts WHERE fact_id = ?1")
                .map_err(|e| StoreError::other(format!("prepare delete hz_facts: {e}")))?;
            for old_id in old_dirty_rows.keys() {
                if !new_dirty_rows.contains_key(old_id) {
                    del_stmt
                        .execute(params![old_id])
                        .map_err(|e| StoreError::other(format!("delete hz_facts: {e}")))?;
                }
            }
            let mut up_stmt = tx
                .prepare_cached(
                    "INSERT OR REPLACE INTO hz_facts(fact_id, workspace_id, key, value, status, supersedes_fact_id, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                )
                .map_err(|e| StoreError::other(format!("prepare upsert hz_facts: {e}")))?;
            for (id, row) in &new_dirty_rows {
                if old_dirty_rows.get(id) != Some(row) {
                    up_stmt
                        .execute(params![
                            row.fact_id,
                            row.workspace_id,
                            row.key,
                            row.value,
                            row.status,
                            row.supersedes,
                            row.updated_at
                        ])
                        .map_err(|e| StoreError::other(format!("insert hz_facts: {e}")))?;
                }
            }
        }
        diff_evidence_counts_tx(tx, &old_dirty_ev, &new_dirty_ev)?;
        next_map
    };

    // 5. O(Delta) hz_records.consolidated diff!
    let sp_shrunk = !prev.settled_source_processed_ids.iter().all(|id| {
        state
            .source_processed
            .get(id)
            .is_some_and(|p| !p.failed)
    });

    let (next_sp_arc, next_settled_arc) =
        if !non_fact_changed && !fact_records_may_have_shrunk && !sp_shrunk {
            let mut new_sp_ids: Vec<String> = Vec::new();
            for (id, prog) in &state.source_processed {
                if !prog.failed && !id.is_empty() && !prev.settled_source_processed_ids.contains(id)
                {
                    new_sp_ids.push(id.clone());
                }
            }
            let next_sp = if new_sp_ids.is_empty() {
                Arc::clone(&prev.settled_source_processed_ids)
            } else {
                let mut s = (*prev.settled_source_processed_ids).clone();
                for id in &new_sp_ids {
                    s.insert(id.clone());
                }
                Arc::new(s)
            };

            let mut newly_settled_set: HashSet<String> = HashSet::new();
            for id in new_sp_ids {
                if !prev.settled_ids.contains(&id) {
                    newly_settled_set.insert(id);
                }
            }
            for &dirty_k in &dirty_fact_keys {
                if let Some(vals) = mem.facts.get(dirty_k) {
                    for fv in vals {
                        for rid in &fv.records {
                            if !rid.is_empty() && !prev.settled_ids.contains(rid) {
                                newly_settled_set.insert(rid.clone());
                            }
                        }
                    }
                }
            }

            let next_settled = if newly_settled_set.is_empty() {
                Arc::clone(&prev.settled_ids)
            } else {
                let mut s = (*prev.settled_ids).clone();
                for id in &newly_settled_set {
                    s.insert(id.clone());
                }
                Arc::new(s)
            };

            if !newly_settled_set.is_empty() || !newly_appended_ids.is_empty() {
                let mut mark_direct = tx
                    .prepare_cached("UPDATE hz_records SET consolidated = 1 WHERE record_id = ?1")
                    .map_err(|e| {
                        StoreError::other(format!("prepare mark hz_records direct: {e}"))
                    })?;
                let mut mark_chunk = tx
                    .prepare_cached(
                        "UPDATE hz_records SET consolidated = 1 WHERE record_id IN (SELECT record_id FROM hz_chunks WHERE chunk_id = ?1)",
                    )
                    .map_err(|e| {
                        StoreError::other(format!("prepare mark hz_records chunk: {e}"))
                    })?;
                for id in &newly_settled_set {
                    mark_direct.execute(params![id]).map_err(|e| {
                        StoreError::other(format!("mark hz_records consolidated direct: {e}"))
                    })?;
                    mark_chunk.execute(params![id]).map_err(|e| {
                        StoreError::other(format!("mark hz_records consolidated chunks: {e}"))
                    })?;
                }
                for id in newly_appended_ids {
                    if !newly_settled_set.contains(id) && next_settled.contains(id) {
                        mark_direct.execute(params![id]).map_err(|e| {
                            StoreError::other(format!("mark hz_records consolidated direct: {e}"))
                        })?;
                        mark_chunk.execute(params![id]).map_err(|e| {
                            StoreError::other(format!("mark hz_records consolidated chunks: {e}"))
                        })?;
                    }
                }
            }
            (next_sp, next_settled)
        } else {
            let fact_keys = ordered_fact_keys(mem);
            let next_sp: HashSet<String> = state
                .source_processed
                .iter()
                .filter(|(id, p)| !p.failed && !id.is_empty())
                .map(|(id, _)| id.clone())
                .collect();
            let next_settled: HashSet<String> = collect_settled_record_id_slice(state, &fact_keys)
                .into_iter()
                .collect();
            let has_removed_settled = prev
                .settled_ids
                .iter()
                .any(|id| !next_settled.contains(id));
            if has_removed_settled {
                tx.prepare_cached("UPDATE hz_records SET consolidated = 0 WHERE workspace_id = ?1")
                    .map_err(|e| {
                        StoreError::other(format!("reset hz_records consolidated flags: {e}"))
                    })?
                    .execute(params![ws_id])
                    .map_err(|e| {
                        StoreError::other(format!("reset hz_records consolidated flags: {e}"))
                    })?;
                let all_settled: Vec<&String> = next_settled.iter().collect();
                for batch in all_settled.chunks(400) {
                    let ph = sql_placeholders(batch.len(), 1);
                    let q_direct = format!(
                        "UPDATE hz_records SET consolidated = 1 WHERE record_id IN ({ph})"
                    );
                    tx.execute(&q_direct, params_from_iter(batch.iter()))
                        .map_err(|e| {
                            StoreError::other(format!("mark hz_records consolidated direct: {e}"))
                        })?;
                    let q_chunks = format!(
                        "UPDATE hz_records SET consolidated = 1 WHERE record_id IN (SELECT record_id FROM hz_chunks WHERE chunk_id IN ({ph}))"
                    );
                    tx.execute(&q_chunks, params_from_iter(batch.iter()))
                        .map_err(|e| {
                            StoreError::other(format!("mark hz_records consolidated chunks: {e}"))
                        })?;
                }
            } else {
                let mut mark_direct = tx
                    .prepare_cached("UPDATE hz_records SET consolidated = 1 WHERE record_id = ?1")
                    .map_err(|e| {
                        StoreError::other(format!("prepare mark hz_records direct: {e}"))
                    })?;
                let mut mark_chunk = tx
                    .prepare_cached(
                        "UPDATE hz_records SET consolidated = 1 WHERE record_id IN (SELECT record_id FROM hz_chunks WHERE chunk_id = ?1)",
                    )
                    .map_err(|e| {
                        StoreError::other(format!("prepare mark hz_records chunk: {e}"))
                    })?;
                for id in &next_settled {
                    if !prev.settled_ids.contains(id) || newly_appended_ids.contains(id) {
                        mark_direct.execute(params![id]).map_err(|e| {
                            StoreError::other(format!("mark hz_records consolidated direct: {e}"))
                        })?;
                        mark_chunk.execute(params![id]).map_err(|e| {
                            StoreError::other(format!("mark hz_records consolidated chunks: {e}"))
                        })?;
                    }
                }
            }
            (Arc::new(next_sp), Arc::new(next_settled))
        };

    Ok(Some(Arc::new(CachedWorkspaceHzProjection {
        last_timeline_token: next_token.to_string(),
        last_raw_rev: cur_raw_rev,
        last_max_seq: cur_max_seq,
        raw_threads: mem.threads.clone(),
        raw_events: mem.events.clone(),
        raw_directives: mem.directives.clone(),
        threads: next_threads,
        events: next_events,
        event_refs: next_event_refs,
        non_fact_evidence_counts: next_non_fact_ev,
        fact_keys_map: next_fact_keys_map,
        directives: next_directives,
        settled_source_processed_ids: next_sp_arc,
        settled_ids: next_settled_arc,
        origin_time_by_ref: next_origins_arc,
        known_missing_refs: next_missing_arc,
    })))
}

#[cfg(test)]
pub(crate) fn project_timeline_to_hz_in_tx(
    tx: &Transaction<'_>,
    scope: &Scope,
    state: &TimelineState,
) -> StoreResult<()> {
    let _ = project_timeline_to_hz_in_tx_with_slot(tx, None, scope, "", "", state)?;
    Ok(())
}

pub(crate) fn project_timeline_to_hz_in_tx_with_slot(
    tx: &Transaction<'_>,
    slot_opt: Option<&crate::schema::DbSlot>,
    scope: &Scope,
    prev_token: &str,
    next_token: &str,
    state: &TimelineState,
) -> StoreResult<Option<PendingHzProjectionCommit>> {
    crate::schema::ensure_hz_views_schema_cached_tx(tx, slot_opt)?;
    let ws_id = hz_workspace_id_for_scope(scope);
    let now = now_rfc3339_nano();
    let (cur_raw_rev, cur_max_seq) = read_tx_raw_rev_and_seq(tx);

    let prev_cached = if !prev_token.is_empty() {
        slot_opt.and_then(|slot| {
            slot.hz_projection_cache()
                .lock()
                .by_workspace
                .get(&ws_id)
                .filter(|c| c.last_timeline_token == prev_token)
                .cloned()
        })
    } else {
        None
    };

    if let Some(prev) = prev_cached {
        if let Some(newly_appended_ids) =
            inspect_delta_records_since_tx(tx, prev.last_raw_rev, prev.last_max_seq, cur_raw_rev)
        {
            if let Some(next_proj) = try_apply_per_key_incremental_hz_tx(
                tx,
                &ws_id,
                &now,
                next_token,
                cur_raw_rev,
                cur_max_seq,
                state,
                &prev,
                &newly_appended_ids,
            )? {
                return Ok(slot_opt.map(|_| PendingHzProjectionCommit {
                    ws_id,
                    state: next_proj,
                }));
            }
        }
    }

    // Cold cache or after record deletions/replacements: execute full projection & seed cache.
    validate_bindings(tx, &ws_id, &state.memory)?;
    clear_workspace_hz_timeline_tx(tx, &ws_id)?;

    let fact_keys = ordered_fact_keys(&state.memory);
    let cited_refs = collect_memory_cited_refs(&state.memory, &fact_keys);
    let origin_time_by_ref = load_hz_origin_time_for_refs_tx(tx, &cited_refs);

    let ev_cap = state.memory.events.len() * 4
        + fact_keys.len() * 2
        + state.memory.directives.len() * 2;
    let mut evidence_rows = Vec::with_capacity(ev_cap);

    insert_hz_threads_and_events_tx(
        tx,
        &ws_id,
        &now,
        &state.memory,
        &origin_time_by_ref,
        &mut evidence_rows,
    )?;
    insert_hz_facts_chronologically_tx(
        tx,
        &ws_id,
        &now,
        &state.memory.facts,
        &fact_keys,
        &origin_time_by_ref,
        &mut evidence_rows,
    )?;
    insert_hz_directives_tx(
        tx,
        &ws_id,
        &now,
        &state.memory.directives,
        &origin_time_by_ref,
        &mut evidence_rows,
    )?;
    batch_insert_hz_evidence_tx(tx, &evidence_rows)?;
    sync_hz_records_consolidated_flags_tx(tx, &ws_id, state, &fact_keys)?;

    if slot_opt.is_some() && !next_token.is_empty() {
        let next_proj = seed_full_cached_hz_projection(
            &ws_id,
            &now,
            next_token,
            cur_raw_rev,
            cur_max_seq,
            state,
            &fact_keys,
            &cited_refs,
            origin_time_by_ref,
        );
        return Ok(Some(PendingHzProjectionCommit {
            ws_id,
            state: next_proj,
        }));
    }
    Ok(None)
}

pub(crate) fn backfill_hz_directives_from_timelines_tx(tx: &Transaction<'_>) -> StoreResult<()> {
    crate::schema::ensure_hz_views_schema_tx(tx)?;
    let existing_dir_count: i64 = tx
        .query_row("SELECT COUNT(*) FROM hz_directives", [], |r| r.get(0))
        .unwrap_or(0);
    if existing_dir_count > 0 {
        return Ok(());
    }
    let has_timelines: i64 = tx.query_row(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='timelines'",
        [],
        |r| r.get(0),
    )?;
    if has_timelines == 0 {
        return Ok(());
    }
    let mut items: Vec<(String, String)> = Vec::new();
    {
        let mut stmt = tx.prepare("SELECT scope, payload FROM timelines")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            items.push((row.get(0)?, row.get(1)?));
        }
    }
    if items.is_empty() {
        return Ok(());
    }
    let origin_time_by_ref = load_hz_origin_time_by_ref_tx(tx);
    let now = now_rfc3339_nano();
    for (raw_scope, payload) in items {
        let Ok(state) = crate::types::decode_json_lenient::<TimelineState>(&payload) else {
            continue;
        };
        if state.memory.directives.is_empty() {
            continue;
        }
        let mut ws_id = raw_scope.trim().to_string();
        if let Some(first_th) = state.memory.threads.first() {
            if !first_th.id.is_empty() {
                if let Ok(found_ws) = tx.query_row(
                    "SELECT workspace_id FROM hz_threads WHERE thread_id LIKE '%:' || ?1 OR thread_id = ?2 LIMIT 1",
                    params![first_th.id, first_th.id],
                    |r| r.get::<_, String>(0),
                ) {
                    if !found_ws.trim().is_empty() {
                        ws_id = found_ws.trim().to_string();
                    }
                }
            }
        }
        tx.execute(
            "DELETE FROM hz_evidence WHERE target_kind = 'directive' AND target_id IN (SELECT directive_id FROM hz_directives WHERE workspace_id = ?1)",
            params![ws_id],
        )?;
        tx.execute(
            "DELETE FROM hz_directives WHERE workspace_id = ?1",
            params![ws_id],
        )?;
        let mut ev_rows = Vec::new();
        insert_hz_directives_tx(
            tx,
            &ws_id,
            &now,
            &state.memory.directives,
            &origin_time_by_ref,
            &mut ev_rows,
        )?;
        batch_insert_hz_evidence_tx(tx, &ev_rows)?;
    }
    Ok(())
}

// ============================================================================
// Overlay Timelines Store (timelines_store.go + adoptProjectionIDs)
// ============================================================================

impl Overlay {
    fn adopt_projection_ids(
        &self,
        scope: &Scope,
        token: &str,
        m: &mut TimelineMemory,
    ) -> StoreResult<()> {
        let ws = hz_workspace_id_for_scope(scope);
        for (i, ev) in m.events.iter_mut().enumerate() {
            if ev.event_id.is_empty() {
                ev.event_id = format!("{ws}:ev:{i}");
            }
        }
        let missing = m
            .facts
            .values()
            .any(|vs| vs.iter().any(|v| v.fact_id.is_empty()));
        if !missing {
            return Ok(());
        }
        let conn = self.read_conn()?;
        let mut stmt = match conn.prepare(
            "SELECT f.fact_id, f.key, f.value, coalesce(e.chunk_id, '')
             FROM hz_facts f LEFT JOIN hz_evidence e ON e.target_kind = 'fact' AND e.target_id = f.fact_id
             WHERE f.workspace_id = ?1 AND EXISTS(SELECT 1 FROM timelines WHERE scope = ?2 AND token = ?3)
             ORDER BY f.fact_id",
        ) {
            Ok(s) => s,
            Err(e) if e.to_string().contains("no such table") => return Ok(()),
            Err(e) => {
                return Err(StoreError::other(format!(
                    "read legacy claim bindings: {e}"
                )))
            }
        };
        let sk = scope_key(scope.clone());
        let mut rows = match stmt.query(params![ws, sk, token]) {
            Ok(r) => r,
            Err(e) if e.to_string().contains("no such table") => return Ok(()),
            Err(e) => {
                return Err(StoreError::other(format!(
                    "read legacy claim bindings: {e}"
                )))
            }
        };
        struct LegacyClaim {
            key: String,
            value: String,
            refs: Vec<String>,
        }
        let mut old: HashMap<String, LegacyClaim> = HashMap::new();
        let mut order: Vec<String> = Vec::new();
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            let k: String = row.get(1)?;
            let v: String = row.get(2)?;
            let r: String = row.get(3)?;
            let entry = old.entry(id.clone()).or_insert_with(|| {
                order.push(id);
                LegacyClaim {
                    key: String::new(),
                    value: String::new(),
                    refs: Vec::new(),
                }
            });
            entry.key = k;
            entry.value = v;
            if !r.is_empty() {
                entry.refs.push(r);
            }
        }
        for id in order {
            let Some(x) = old.get(&id) else {
                continue;
            };
            if let Some(vs) = m.facts.get_mut(&x.key) {
                for v in vs.iter_mut() {
                    if v.fact_id.is_empty()
                        && v.value == x.value
                        && same_witnesses(&v.records, &x.refs)
                    {
                        v.fact_id = id;
                        break;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn timelines_payload(
        &self,
        mut scope: Scope,
    ) -> StoreResult<Option<(String, String)>> {
        scope.source_ids.clear();
        let sk = scope_key(scope);
        let conn = self.read_conn()?;
        let res = conn
            .prepare_cached("SELECT token, payload FROM timelines WHERE scope=?1")?
            .query_row(params![sk], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            });
        match res {
            Ok((token, raw)) => {
                if token != make_reference("timelines", &raw).hash {
                    return Err(StoreError::other("timelines payload digest changed"));
                }
                Ok(Some((raw, token)))
            }
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) if self.readonly && e.to_string().contains("no such table") => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    pub fn load_timelines_arc(
        &self,
        mut scope: Scope,
    ) -> StoreResult<(Arc<TimelineState>, String)> {
        scope.source_ids.clear();
        let sk = scope_key(scope.clone());
        if let Some(fast_res) = self.db.try_fast_cached_timeline(&sk, self.readonly)? {
            return match fast_res {
                Some(hit) => Ok(hit),
                None => Ok((Arc::new(empty_timeline_state()), String::new())),
            };
        }
        let lookup = {
            let conn = self.read_conn()?;
            let mut stmt = match conn.prepare_cached("SELECT token, payload FROM timelines WHERE scope=?1") {
                Ok(s) => s,
                Err(e) if self.readonly && e.to_string().contains("no such table") => {
                    return Ok((Arc::new(empty_timeline_state()), String::new()))
                }
                Err(e) => return Err(e.into()),
            };
            match stmt.query_row(params![sk.as_str()], |r| {
                let tok_ref = r.get_ref(0)?.as_str()?;
                let raw_bytes = match r.get_ref(1)? {
                    rusqlite::types::ValueRef::Text(b) | rusqlite::types::ValueRef::Blob(b) => b,
                    other => {
                        return Err(rusqlite::Error::FromSqlConversionFailure(
                            1,
                            other.data_type(),
                            Box::new(std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                "timelines payload must be text or blob",
                            )),
                        ))
                    }
                };
                if let Some(cached) = self.db.get_cached_timeline_if_exact(&sk, tok_ref, raw_bytes)
                {
                    return Ok((Some((cached, tok_ref.to_string())), None));
                }
                let raw_str = std::str::from_utf8(raw_bytes).map_err(|e| {
                    rusqlite::Error::FromSqlConversionFailure(
                        1,
                        rusqlite::types::Type::Text,
                        Box::new(e),
                    )
                })?;
                Ok((None, Some((tok_ref.to_string(), raw_str.to_string()))))
            }) {
                Ok(v) => Some(v),
                Err(rusqlite::Error::QueryReturnedNoRows) => None,
                Err(e) if self.readonly && e.to_string().contains("no such table") => None,
                Err(e) => return Err(e.into()),
            }
        };
        let Some((hit_opt, miss_opt)) = lookup else {
            return Ok((Arc::new(empty_timeline_state()), String::new()));
        };
        if let Some(hit) = hit_opt {
            return Ok(hit);
        }
        let (token, raw) = miss_opt.expect("miss tuple present");
        if token != make_reference("timelines", &raw).hash {
            return Err(StoreError::other("timelines payload digest changed"));
        }
        let mut state: TimelineState = crate::types::decode_json_lenient(&raw)?;
        self.adopt_projection_ids(&scope, &token, &mut state.memory)?;
        state.normalize()?;
        let arc_state = Arc::new(state);
        self.db.put_cached_timeline(
            sk,
            token.clone(),
            raw.into_bytes().into_boxed_slice(),
            Arc::clone(&arc_state),
        );
        Ok((arc_state, token))
    }

    pub fn load_timelines(&self, scope: Scope) -> StoreResult<(TimelineState, String)> {
        let (arc_state, token) = self.load_timelines_arc(scope)?;
        if token.is_empty() {
            return Ok((empty_timeline_state(), String::new()));
        }
        let owned = Arc::try_unwrap(arc_state).unwrap_or_else(|a| (*a).clone());
        Ok((owned, token))
    }

    pub fn load_timeline_token(&self, mut scope: Scope) -> StoreResult<String> {
        scope.source_ids.clear();
        let sk = scope_key(scope);
        let conn = self.read_conn()?;
        let stmt_res = conn.prepare_cached("SELECT token FROM timelines WHERE scope=?1");
        let mut stmt = match stmt_res {
            Ok(s) => s,
            Err(e) if self.readonly && e.to_string().contains("no such table") => {
                return Ok(String::new())
            }
            Err(e) => return Err(e.into()),
        };
        match stmt.query_row(params![sk], |r| r.get(0)) {
            Ok(tok) => Ok(tok),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(String::new()),
            Err(e) if self.readonly && e.to_string().contains("no such table") => {
                Ok(String::new())
            }
            Err(e) => Err(e.into()),
        }
    }

    pub fn load_progress(&self, mut scope: Scope) -> StoreResult<(i64, usize)> {
        scope.source_ids.clear();
        let sk = scope_key(scope.clone());
        if let Some(fast_res) = self.db.try_fast_cached_timeline(&sk, self.readonly)? {
            return match fast_res {
                Some((st, _)) => Ok((st.watermark, st.pending.len())),
                None => Ok((0, 0)),
            };
        }
        let raw = {
            let conn = self.read_conn()?;
            let mut stmt = match conn.prepare_cached("SELECT token, payload FROM timelines WHERE scope=?1") {
                Ok(s) => s,
                Err(e) if self.readonly && e.to_string().contains("no such table") => {
                    return Ok((0, 0))
                }
                Err(e) => return Err(e.into()),
            };
            let lookup = match stmt.query_row(params![sk.as_str()], |r| {
                let tok_ref = r.get_ref(0)?.as_str()?;
                let raw_bytes = match r.get_ref(1)? {
                    rusqlite::types::ValueRef::Text(b) | rusqlite::types::ValueRef::Blob(b) => b,
                    other => {
                        return Err(rusqlite::Error::FromSqlConversionFailure(
                            1,
                            other.data_type(),
                            Box::new(std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                "timelines payload must be text or blob",
                            )),
                        ))
                    }
                };
                if let Some(cached) = self.db.get_cached_timeline_if_exact(&sk, tok_ref, raw_bytes)
                {
                    return Ok((Some((cached.watermark, cached.pending.len())), None));
                }
                let raw_str = std::str::from_utf8(raw_bytes).map_err(|e| {
                    rusqlite::Error::FromSqlConversionFailure(
                        1,
                        rusqlite::types::Type::Text,
                        Box::new(e),
                    )
                })?;
                Ok((None, Some((tok_ref.to_string(), raw_str.to_string()))))
            }) {
                Ok(v) => Some(v),
                Err(rusqlite::Error::QueryReturnedNoRows) => None,
                Err(e) if self.readonly && e.to_string().contains("no such table") => None,
                Err(e) => return Err(e.into()),
            };
            let Some((hit_opt, miss_opt)) = lookup else {
                return Ok((0, 0));
            };
            if let Some(progress) = hit_opt {
                return Ok(progress);
            }
            let (tok, raw_str) = miss_opt.expect("miss tuple present");
            if tok != make_reference("timelines", &raw_str).hash {
                return Err(StoreError::other("timelines payload digest changed"));
            }
            raw_str
        };
        #[derive(serde::Deserialize)]
        struct EmptyPendingObj {}
        #[derive(serde::Deserialize)]
        struct TimelineProgressHead {
            #[serde(default)]
            format: String,
            #[serde(default)]
            watermark: i64,
            #[serde(default, deserialize_with = "crate::types::null_as_default")]
            pending: Vec<EmptyPendingObj>,
        }
        let head: TimelineProgressHead = crate::types::decode_json_lenient(&raw)?;
        if head.format != TIMELINE_FORMAT {
            return Err(StoreError::other(format!(
                "unsupported timelines format {:?}",
                head.format
            )));
        }
        Ok((head.watermark, head.pending.len()))
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn stage_and_write_timelines_in_tx(
        &self,
        tx: &Transaction<'_>,
        mut scope: Scope,
        previous: &str,
        mut state: TimelineState,
        conflict_err: impl FnOnce() -> StoreError,
    ) -> StoreResult<(
        String,
        String,
        Box<[u8]>,
        Arc<TimelineState>,
        Option<PendingHzProjectionCommit>,
    )> {
        self.db.sync_external_data_version(tx);
        scope.source_ids.clear();
        let raw = marshal_timeline(scope.clone(), previous, &mut state)?;
        let token = make_reference("timelines", &raw).hash;
        let sk = scope_key(scope.clone());
        let n = if previous.is_empty() {
            tx.prepare_cached(
                "INSERT OR IGNORE INTO timelines(scope,token,payload) VALUES(?1,?2,?3)",
            )?
            .execute(params![sk, token, raw])?
        } else {
            tx.prepare_cached(
                "UPDATE timelines SET token=?1,payload=?2 WHERE scope=?3 AND token=?4",
            )?
            .execute(params![token, raw, sk, previous])?
        };
        if n != 1 {
            return Err(conflict_err());
        }
        let pending_hz = project_timeline_to_hz_in_tx_with_slot(
            tx,
            Some(&self.db),
            &scope,
            previous,
            &token,
            &state,
        )?;
        Ok((
            sk,
            token,
            raw.into_bytes().into_boxed_slice(),
            Arc::new(state),
            pending_hz,
        ))
    }

    pub(crate) fn finalize_committed_timeline_caches(
        &self,
        sk: String,
        token: &str,
        raw: Box<[u8]>,
        arc_state: Arc<TimelineState>,
        pending_hz: Option<PendingHzProjectionCommit>,
    ) {
        self.db
            .put_cached_timeline(sk, token.to_string(), raw, arc_state);
        if let Some(p) = pending_hz {
            self.db
                .hz_projection_cache()
                .lock()
                .by_workspace
                .insert(p.ws_id, p.state);
        }
    }

    pub fn save_timelines(
        &self,
        scope: Scope,
        previous: &str,
        state: TimelineState,
    ) -> StoreResult<String> {
        if self.readonly {
            return Err(StoreError::ReadOnly("overlay is readonly".to_string()));
        }
        let mut conn = self.db.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let (sk, token, raw_bytes, arc_state, pending_hz) =
            self.stage_and_write_timelines_in_tx(&tx, scope, previous, state, || {
                StoreError::other(
                    "timelines state changed concurrently; rerun the consolidation job",
                )
            })?;
        tx.commit()?;
        self.db.ack_internal_conn_changes(&conn);
        self.finalize_committed_timeline_caches(sk, &token, raw_bytes, arc_state, pending_hz);
        if self.db.should_passive_checkpoint_on_save() {
            let _ = conn.execute_batch("PRAGMA wal_checkpoint(PASSIVE);");
        }
        Ok(token)
    }

    pub fn save_timelines_and_enqueue_backfills(
        &self,
        store: Option<&Store>,
        mut scope: Scope,
        previous: &str,
        state: TimelineState,
        backfills: &[LinkBackfillRecord],
    ) -> StoreResult<String> {
        if self.readonly {
            return Err(StoreError::ReadOnly("overlay is readonly".to_string()));
        }
        let Some(st) = store else {
            return self.save_timelines(scope, previous, state);
        };
        if backfills.is_empty() || st.read_only() {
            return self.save_timelines(scope, previous, state);
        }
        scope.source_ids.clear();

        if let Some((wdb, _)) = st.aux_db(true)? {
            if Arc::ptr_eq(&wdb, &self.db) {
                st.ensure_extractions_ready_conn(&wdb)?;
                let mut conn = self.db.lock_conn()?;
                let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
                let (sk, token, raw_bytes, arc_state, pending_hz) = self
                    .stage_and_write_timelines_in_tx(
                        &tx,
                        scope.clone(),
                        previous,
                        state,
                        || {
                            StoreError::other(
                                "timelines state changed concurrently; rerun the consolidation job",
                            )
                        },
                    )?;
                for bf in backfills {
                    enqueue_link_backfill_conn(&tx, scope.clone(), bf)?;
                }
                tx.commit()?;
                self.db.ack_internal_conn_changes(&conn);
                self.finalize_committed_timeline_caches(
                    sk, &token, raw_bytes, arc_state, pending_hz,
                );
                if self.db.should_passive_checkpoint_on_save() {
                    let _ = conn.execute_batch("PRAGMA wal_checkpoint(PASSIVE);");
                }
                return Ok(token);
            }
        }
        Err(StoreError::other(
            "CompleteLayeredFoldTx requires unified horizon.db",
        ))
    }

    pub fn save_timelines_and_verify_backfills(
        &self,
        store: Option<&Store>,
        mut scope: Scope,
        previous: &str,
        state: TimelineState,
        save_timeline: bool,
        verified_keys: &[String],
    ) -> StoreResult<String> {
        if self.readonly && save_timeline {
            return Err(StoreError::ReadOnly("overlay is readonly".to_string()));
        }
        scope.source_ids.clear();

        if let Some(st) = store {
            if !self.readonly && !st.read_only() && !verified_keys.is_empty() {
                if let Some((wdb, _)) = st.aux_db(true)? {
                    if Arc::ptr_eq(&wdb, &self.db) {
                        st.ensure_extractions_ready_conn(&wdb)?;
                        let mut conn = self.db.lock_conn()?;
                        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
                        let sk = scope_key(scope.clone());
                        let mut committed_cache = None;
                        let token = if save_timeline {
                            let (c_sk, tok, raw_bytes, arc_state, pending_hz) = self
                                .stage_and_write_timelines_in_tx(
                                    &tx,
                                    scope.clone(),
                                    previous,
                                    state,
                                    || StoreError::BackfillConcurrentConflict,
                                )?;
                            committed_cache =
                                Some((c_sk, tok.clone(), raw_bytes, arc_state, pending_hz));
                            tok
                        } else {
                            if !previous.is_empty() {
                                let cur_tok: Option<String> = tx
                                    .prepare_cached("SELECT token FROM timelines WHERE scope=?1")?
                                    .query_row(params![sk], |r| r.get(0))
                                    .optional()?;
                                if cur_tok.as_deref() != Some(previous) {
                                    return Err(StoreError::BackfillConcurrentConflict);
                                }
                            }
                            previous.to_string()
                        };
                        let updated = mark_link_backfills_verified_for_scope_conn(
                            &tx,
                            scope,
                            verified_keys,
                        )?;
                        if updated == 0 {
                            return Err(StoreError::BackfillConcurrentConflict);
                        }
                        tx.commit()?;
                        self.db.ack_internal_conn_changes(&conn);
                        if let Some((c_sk, c_tok, raw_bytes, arc_state, pending_hz)) =
                            committed_cache
                        {
                            self.finalize_committed_timeline_caches(
                                c_sk,
                                &c_tok,
                                raw_bytes,
                                arc_state,
                                pending_hz,
                            );
                        }
                        if self.db.should_passive_checkpoint_on_save() {
                            let _ = conn.execute_batch("PRAGMA wal_checkpoint(PASSIVE);");
                        }
                        return Ok(token);
                    }
                }
            }
        }

        let token = if save_timeline {
            self.save_timelines(scope.clone(), previous, state)?
        } else {
            previous.to_string()
        };
        if let Some(st) = store {
            if !verified_keys.is_empty() {
                st.mark_link_backfills_verified_for_scope(scope, verified_keys)?;
            }
        }
        Ok(token)
    }
}

// ============================================================================
// Extractions, Link Backfills, View Manifests & Operations Ledger
// ============================================================================

pub fn marshal_batch_records_json<T: serde::Serialize>(v: &T) -> String {
    serde_json::to_string(v).unwrap_or_else(|_| "[]".to_string())
}

pub fn normalize_step_kind(kind: &str) -> String {
    match kind.trim() {
        "planner" => "plan".to_string(),
        "jev" => "judge".to_string(),
        other => other.to_string(),
    }
}

pub fn encode_request_digest(client_digest: &str, canonical_digest: &str) -> String {
    let c = client_digest.trim();
    if c.is_empty() {
        canonical_digest.to_string()
    } else {
        format!("{c}\x00{canonical_digest}")
    }
}

pub fn public_request_digest(stored: &str) -> &str {
    if let Some((pub_part, _)) = stored.split_once('\x00') {
        if !pub_part.is_empty() {
            return pub_part;
        }
    }
    stored
}

pub fn match_request_digest(stored: &str, incoming: &str) -> bool {
    if stored == incoming {
        return true;
    }
    let (s_client, s_canon) = stored.split_once('\x00').unwrap_or(("", stored));
    let (i_client, i_canon) = incoming.split_once('\x00').unwrap_or(("", incoming));
    if s_canon != i_canon {
        return false;
    }
    if i_client.is_empty() {
        return true;
    }
    if !s_client.is_empty() {
        return s_client == i_client;
    }
    i_client == s_canon
}

fn enqueue_link_backfill_conn(
    conn: &Connection,
    mut scope: Scope,
    rec: &LinkBackfillRecord,
) -> StoreResult<()> {
    let mut ext_key = rec.extraction_key.trim().to_string();
    if ext_key.is_empty() {
        ext_key = rec.backfill_id.trim().to_string();
    }
    if ext_key.is_empty() {
        return Ok(());
    }
    scope.source_ids.clear();
    let s_key = scope_key(scope.clone());
    let scope_raw = crate::types::go_json_marshal(&scope).unwrap_or_else(|_| "{}".to_string());
    let mut bf_id = rec.backfill_id.trim().to_string();
    if bf_id.is_empty() || bf_id == ext_key {
        let prefix_len = 16usize.min(s_key.len());
        bf_id = format!("{}:{ext_key}", &s_key[..prefix_len]);
    }
    let now = if rec.created_at.is_empty() {
        now_rfc3339_nano()
    } else {
        rec.created_at.clone()
    };
    let status = if rec.status.is_empty() {
        "pending"
    } else {
        rec.status.as_str()
    };
    conn.execute(
        "INSERT INTO horizon_link_backfills(
           scope_key, extraction_key, backfill_id, scope_json, source_id, records_json, batch_memory_json, status, reason, created_at, verified_at
         ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, '')
         ON CONFLICT(scope_key, extraction_key) DO UPDATE SET
           backfill_id = excluded.backfill_id,
           scope_json = CASE WHEN excluded.scope_json <> '' THEN excluded.scope_json ELSE horizon_link_backfills.scope_json END,
           batch_memory_json = excluded.batch_memory_json,
           status = CASE WHEN horizon_link_backfills.status = 'verified' THEN 'verified' ELSE excluded.status END,
           reason = excluded.reason",
        params![
            s_key,
            ext_key,
            bf_id,
            scope_raw,
            rec.source_id,
            rec.records_json,
            rec.batch_memory_json,
            status,
            rec.reason,
            now,
        ],
    )?;
    Ok(())
}

fn mark_link_backfills_verified_for_scope_conn(
    conn: &Connection,
    mut scope: Scope,
    keys: &[String],
) -> StoreResult<i64> {
    if keys.is_empty() {
        return Ok(0);
    }
    scope.source_ids.clear();
    let s_key = scope_key(scope);
    let now = now_rfc3339_nano();
    let mut updated: i64 = 0;
    for raw_key in keys {
        let key = raw_key.trim();
        if key.is_empty() {
            continue;
        }
        let n = conn.execute(
            "UPDATE horizon_link_backfills
             SET status = 'verified', verified_at = ?1
             WHERE scope_key = ?2 AND (extraction_key = ?3 OR backfill_id = ?3) AND status = 'pending'",
            params![now, s_key, key],
        )?;
        updated += n as i64;
    }
    Ok(updated)
}

fn max_view_generation_conn(
    conn: &Connection,
    view_id: &str,
    scope_key_str: &str,
) -> StoreResult<i64> {
    let seq_max: i64 = match conn.query_row(
        "SELECT COALESCE(MAX(max_generation), 0) FROM view_generation_seq WHERE view_id = ?1 AND (?2 = '' OR scope = ?2)",
        params![view_id, scope_key_str],
        |r| r.get(0),
    ) {
        Ok(n) => n,
        Err(e) if e.to_string().contains("no such table") => 0,
        Err(e) => return Err(e.into()),
    };
    let vv_max: i64 = match conn.query_row(
        "SELECT COALESCE(MAX(generation), 0) FROM view_versions WHERE view_id = ?1 AND (?2 = '' OR scope = ?2)",
        params![view_id, scope_key_str],
        |r| r.get(0),
    ) {
        Ok(n) => n,
        Err(e) if e.to_string().contains("no such table") => 0,
        Err(e) => return Err(e.into()),
    };
    Ok(vv_max.max(seq_max))
}

pub fn insert_view_version_tx(
    tx: &Transaction<'_>,
    mut rec: ViewVersionRecord,
    keep_limit: usize,
) -> StoreResult<()> {
    if rec.created_at.trim().is_empty() {
        rec.created_at = now_rfc3339_nano();
    }
    let mut raw_rev = rec.raw_revision.trim().to_string();
    if raw_rev.is_empty() && !rec.dependency_manifest.is_empty() {
        if let Ok(val) = serde_json::from_str::<JsonValue>(&rec.dependency_manifest) {
            if let Some(rr) = val.get("rawRevision").and_then(|v| v.as_str()) {
                raw_rev = rr.to_string();
            }
        }
    }
    let ret: i32 = if rec.retained { 1 } else { 0 };
    let existing: Option<(String, String, String)> = tx
        .query_row(
            "SELECT result_version, snapshot_json, raw_revision FROM view_versions WHERE view_id = ?1 AND scope = ?2 AND generation = ?3",
            params![rec.view_id, rec.scope_key, rec.generation],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .optional()?;
    if let Some((ex_res_ver, ex_snap, ex_raw_rev)) = existing {
        if ex_res_ver != rec.result_version
            || ex_snap != rec.snapshot_json
            || (!raw_rev.is_empty() && !ex_raw_rev.is_empty() && ex_raw_rev != raw_rev)
        {
            return Err(StoreError::ViewVersionConflict(format!(
                "view={} generation={}",
                rec.view_id, rec.generation
            )));
        }
        if ret == 1 {
            tx.execute(
                "UPDATE view_versions SET retained = 1 WHERE view_id = ?1 AND scope = ?2 AND generation = ?3",
                params![rec.view_id, rec.scope_key, rec.generation],
            )?;
        }
    } else {
        tx.execute(
            "INSERT INTO view_versions(
               view_id, scope, generation, result_version, raw_revision, spec_version,
               spec_json, snapshot_json, dependency_manifest_json, retained, published_op_id, created_at
             ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                rec.view_id,
                rec.scope_key,
                rec.generation,
                rec.result_version,
                raw_rev,
                rec.spec_version,
                rec.spec_json,
                rec.snapshot_json,
                rec.dependency_manifest,
                ret,
                rec.published_op_id,
                rec.created_at
            ],
        )?;
    }
    tx.execute(
        "INSERT INTO view_generation_seq(view_id, scope, max_generation) VALUES(?1, ?2, ?3)
         ON CONFLICT(view_id, scope) DO UPDATE SET
           max_generation = CASE WHEN excluded.max_generation > view_generation_seq.max_generation THEN excluded.max_generation ELSE view_generation_seq.max_generation END",
        params![rec.view_id, rec.scope_key, rec.generation],
    )?;
    let keep = if keep_limit == 0 { 8 } else { keep_limit };
    let mut old_unpinned = Vec::new();
    {
        let mut stmt = tx.prepare(
            "SELECT generation FROM view_versions
             WHERE view_id = ?1 AND scope = ?2 AND retained = 0 AND generation != ?3
             ORDER BY generation DESC",
        )?;
        let mut rows = stmt.query(params![rec.view_id, rec.scope_key, rec.generation])?;
        while let Some(row) = rows.next()? {
            old_unpinned.push(row.get::<_, i64>(0)?);
        }
    }
    if old_unpinned.len() > keep {
        for gen in &old_unpinned[keep..] {
            tx.execute(
                "DELETE FROM view_versions WHERE view_id = ?1 AND scope = ?2 AND generation = ?3 AND retained = 0",
                params![rec.view_id, rec.scope_key, gen],
            )?;
        }
    }
    Ok(())
}

fn scan_view_version_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<ViewVersionRecord> {
    let ret: i32 = row.get(9)?;
    Ok(ViewVersionRecord {
        view_id: row.get(0)?,
        scope_key: row.get(1)?,
        generation: row.get(2)?,
        result_version: row.get(3)?,
        raw_revision: row.get(4)?,
        spec_version: row.get(5)?,
        spec_json: row.get(6)?,
        snapshot_json: row.get(7)?,
        dependency_manifest: row.get(8)?,
        retained: ret != 0,
        published_op_id: row.get(10)?,
        created_at: row.get(11)?,
    })
}

fn recover_one_op_tx(tx: &Transaction<'_>, id: &str, now: &str) -> StoreResult<()> {
    let changed_prepared = tx.execute(
        "UPDATE ops_steps SET state = ?1, updated_at = ?2 WHERE op_id = ?3 AND state = ?4",
        params![STEP_STATE_UNKNOWN, now, id, STEP_STATE_PREPARED],
    )?;
    let unknown_count: i64 = tx.query_row(
        "SELECT count(*) FROM ops_steps WHERE op_id = ?1 AND state = ?2",
        params![id, STEP_STATE_UNKNOWN],
        |r| r.get(0),
    )?;
    if changed_prepared > 0 || unknown_count > 0 {
        tx.execute(
            "UPDATE operations
             SET state = ?1,
                 error = CASE WHEN error = '' THEN 'Operation interrupted while external step was prepared; inspect settledWatermarks and issue a new opId' ELSE error END,
                 updated_at = ?2
             WHERE op_id = ?3",
            params![OP_STATE_UNKNOWN, now, id],
        )?;
    } else {
        tx.execute(
            "UPDATE operations
             SET state = ?1,
                 error = CASE WHEN error = '' THEN 'Operation interrupted before step preparation' ELSE error END,
                 updated_at = ?2
             WHERE op_id = ?3 AND state = ?4",
            params![OP_STATE_FAILED, now, id, OP_STATE_RUNNING],
        )?;
    }
    Ok(())
}

fn load_operation_conn(conn: &Connection, op_id: &str) -> StoreResult<OperationStatus> {
    let mut out = OperationStatus::default();
    let wm_json: String;
    let raw_digest: String;

    let primary = conn.query_row(
        "SELECT op_id, target_kind, target_id, request_digest, state, result_version, result_json, settled_watermarks_json, write_receipt_id, error, created_at, updated_at
         FROM operations WHERE op_id = ?1",
        params![op_id],
        |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, String>(6)?,
                r.get::<_, String>(7)?,
                r.get::<_, String>(8)?,
                r.get::<_, String>(9)?,
                r.get::<_, String>(10)?,
                r.get::<_, String>(11)?,
            ))
        },
    );

    match primary {
        Ok((id, tk, tid, rd, st, rv, rj, wmj, wrid, err_str, cat, uat)) => {
            out.op_id = id;
            out.target_kind = tk;
            out.target_id = tid;
            raw_digest = rd;
            out.state = st;
            out.result_version = rv;
            out.result_json = rj;
            wm_json = wmj;
            out.write_receipt_id = wrid;
            out.error = err_str;
            out.created_at = cat;
            out.updated_at = uat;
        }
        Err(rusqlite::Error::QueryReturnedNoRows) => return Err(StoreError::OpNotFound),
        Err(e) if e.to_string().contains("no such table") => return Err(StoreError::OpNotFound),
        Err(e) if e.to_string().contains("no such column") => {
            let fallback = conn.query_row(
                "SELECT op_id, target_kind, target_id, request_digest, state, result_version, result_json, settled_watermarks_json, error, created_at, updated_at
                 FROM operations WHERE op_id = ?1",
                params![op_id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                        r.get::<_, String>(5)?,
                        r.get::<_, String>(6)?,
                        r.get::<_, String>(7)?,
                        r.get::<_, String>(8)?,
                        r.get::<_, String>(9)?,
                        r.get::<_, String>(10)?,
                    ))
                },
            );
            match fallback {
                Ok((id, tk, tid, rd, st, rv, rj, wmj, err_str, cat, uat)) => {
                    out.op_id = id;
                    out.target_kind = tk;
                    out.target_id = tid;
                    raw_digest = rd;
                    out.state = st;
                    out.result_version = rv;
                    out.result_json = rj;
                    wm_json = wmj;
                    out.error = err_str;
                    out.created_at = cat;
                    out.updated_at = uat;
                }
                Err(rusqlite::Error::QueryReturnedNoRows) => return Err(StoreError::OpNotFound),
                Err(fe) if fe.to_string().contains("no such table") => {
                    return Err(StoreError::OpNotFound)
                }
                Err(fe) => return Err(fe.into()),
            }
        }
        Err(e) => return Err(e.into()),
    }

    out.request_digest = public_request_digest(&raw_digest).to_string();
    out.raw_request_digest = raw_digest;
    if !wm_json.is_empty() && wm_json != "{}" {
        if let Ok(wm) = serde_json::from_str::<BTreeMap<String, String>>(&wm_json) {
            if !wm.is_empty() {
                out.settled_watermarks = wm;
            }
        }
    }

    let step_query_ext = "SELECT step_index, step_kind, provider_kind, call_type, state, reserved_cost, settled_cost, currency, budget_hold_id, watermark, updated_at
                          FROM ops_steps WHERE op_id = ?1 ORDER BY step_index ASC";
    match conn.prepare(step_query_ext) {
        Ok(mut stmt) => {
            let mut rows = stmt.query(params![op_id])?;
            while let Some(row) = rows.next()? {
                out.steps.push(OperationStep {
                    index: row.get::<_, i64>(0)?.max(0) as usize,
                    kind: row.get(1)?,
                    provider_kind: row.get(2)?,
                    call_type: row.get(3)?,
                    state: row.get(4)?,
                    reserved_cost: row.get(5)?,
                    settled_cost: row.get(6)?,
                    currency: row.get(7)?,
                    budget_hold_id: row.get(8)?,
                    watermark: row.get(9)?,
                    updated_at: row.get(10)?,
                });
            }
        }
        Err(e) if e.to_string().contains("no such column") => {
            let mut stmt = conn.prepare(
                "SELECT step_index, step_kind, state, reserved_cost, settled_cost, currency, budget_hold_id, watermark, updated_at
                 FROM ops_steps WHERE op_id = ?1 ORDER BY step_index ASC",
            )?;
            let mut rows = stmt.query(params![op_id])?;
            while let Some(row) = rows.next()? {
                out.steps.push(OperationStep {
                    index: row.get::<_, i64>(0)?.max(0) as usize,
                    kind: row.get(1)?,
                    provider_kind: String::new(),
                    call_type: String::new(),
                    state: row.get(2)?,
                    reserved_cost: row.get(3)?,
                    settled_cost: row.get(4)?,
                    currency: row.get(5)?,
                    budget_hold_id: row.get(6)?,
                    watermark: row.get(7)?,
                    updated_at: row.get(8)?,
                });
            }
        }
        Err(e) if e.to_string().contains("no such table") => {}
        Err(e) => return Err(e.into()),
    }

    Ok(out)
}

impl Store {
    fn with_aux_read<T>(
        &self,
        f: impl FnOnce(&Connection) -> StoreResult<T>,
    ) -> StoreResult<Option<T>> {
        let Some((wdb, rpool)) = self.aux_db(false)? else {
            return Ok(None);
        };
        if let Some(pool) = rpool {
            let conn = pool.acquire()?;
            Ok(Some(f(&conn)?))
        } else {
            let conn = wdb.lock_conn()?;
            Ok(Some(f(&conn)?))
        }
    }

    fn require_aux_write(&self, create: bool) -> StoreResult<Arc<crate::schema::DbSlot>> {
        if self.readonly {
            return Err(StoreError::ReadOnly("store is readonly".to_string()));
        }
        let Some((wdb, _)) = self.aux_db(create)? else {
            return Err(StoreError::other("auxiliary database is unavailable"));
        };
        Ok(wdb)
    }

    pub(crate) fn ensure_extractions_ready_conn(
        &self,
        wdb: &Arc<crate::schema::DbSlot>,
    ) -> StoreResult<()> {
        if self.extractions_ready.load(AtomicOrdering::Acquire) {
            return Ok(());
        }
        let _guard = self.extractions_mu.lock();
        if self.extractions_ready.load(AtomicOrdering::Acquire) {
            return Ok(());
        }
        {
            let mut conn = wdb.lock_conn()?;
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            crate::schema::migrate_link_backfills_schema_tx(&tx)?;
            tx.commit()?;
        }
        self.extractions_ready.store(true, AtomicOrdering::Release);
        Ok(())
    }

    pub fn consolidated_artifacts_for_source(
        &self,
        source_id: &str,
        include_all_settled: bool,
    ) -> StoreResult<ConsolidatedArtifacts> {
        let mut out = ConsolidatedArtifacts::default();
        let source_id = source_id.trim();
        if source_id.is_empty() {
            return Ok(out);
        }
        let q = if include_all_settled {
            "SELECT DISTINCT r.record_id, r.locator, r.content_hash
             FROM hz_records r
             WHERE r.source_id = ?1 AND r.consolidated = 1
             ORDER BY r.rev ASC, r.record_id ASC"
        } else {
            "SELECT DISTINCT r.record_id, r.locator, r.content_hash
             FROM hz_records r
             JOIN hz_chunks c ON c.record_id = r.record_id
             JOIN hz_evidence e ON e.chunk_id = c.chunk_id
             WHERE r.source_id = ?1
             ORDER BY r.rev ASC, r.record_id ASC"
        };
        let conn = self.read_conn()?;
        let Ok(mut stmt) = conn.prepare(q) else {
            return Ok(out);
        };
        let Ok(mut rows) = stmt.query(params![source_id]) else {
            return Ok(out);
        };
        let mut seen_rec = HashSet::new();
        let mut seen_loc = HashSet::new();
        while let Ok(Some(row)) = rows.next() {
            let (Ok(rec_id), Ok(loc), Ok(hash)) = (
                row.get::<_, String>(0),
                row.get::<_, String>(1),
                row.get::<_, String>(2),
            ) else {
                continue;
            };
            if !rec_id.is_empty() && seen_rec.insert(rec_id.clone()) {
                out.record_ids.push(rec_id);
            }
            if !loc.is_empty() && seen_loc.insert(loc.clone()) {
                out.locators.push(loc.clone());
                if !hash.is_empty() {
                    out.locator_hashes.insert(loc, hash);
                }
            }
        }
        Ok(out)
    }

    pub fn save_extraction(&self, rec: DurableExtraction) -> StoreResult<()> {
        if self.readonly || rec.cache_key.trim().is_empty() {
            return Ok(());
        }
        let Some((wdb, _)) = self.aux_db(true)? else {
            return Ok(());
        };
        self.ensure_extractions_ready_conn(&wdb)?;
        let now = if rec.created_at.is_empty() {
            now_rfc3339_nano()
        } else {
            rec.created_at
        };
        let mut conn = wdb.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT INTO horizon_extractions(cache_key, source_id, model_sig, records_json, payload_json, created_at)
             VALUES(?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(cache_key) DO UPDATE SET
               payload_json = excluded.payload_json,
               created_at = excluded.created_at",
            params![
                rec.cache_key,
                rec.source_id,
                rec.model_sig,
                rec.records_json,
                rec.payload_json,
                now,
            ],
        )?;
        if !rec.span_ids.is_empty() {
            let total = rec.span_ids.len() as i64;
            let mut stmt = tx.prepare(
                "INSERT OR REPLACE INTO horizon_extraction_spans(record_id, cache_key, ordinal, total) VALUES(?1, ?2, ?3, ?4)",
            )?;
            for (i, id) in rec.span_ids.iter().enumerate() {
                stmt.execute(params![id, rec.cache_key, i as i64, total])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn extraction_groups(
        &self,
        pending: &[PendingRecord],
    ) -> StoreResult<HashMap<String, Vec<PendingRecord>>> {
        let mut ids = Vec::new();
        let mut live = HashMap::new();
        for r in pending {
            if r.span.is_some() {
                ids.push(r.id.clone());
                live.insert(r.id.clone(), r.clone());
            }
        }
        if ids.is_empty() {
            return Ok(HashMap::new());
        }
        let res = self.with_aux_read(|conn| {
            let mut groups: HashMap<String, Vec<Option<PendingRecord>>> = HashMap::new();
            let mut counts: HashMap<String, usize> = HashMap::new();
            for batch in ids.chunks(500) {
                let ph = sql_placeholders(batch.len(), 1);
                let sql = format!(
                    "SELECT record_id, cache_key, ordinal, total FROM horizon_extraction_spans WHERE record_id IN ({ph})"
                );
                let mut stmt = match conn.prepare(&sql) {
                    Ok(s) => s,
                    Err(e) if e.to_string().contains("no such table") => {
                        return Ok(HashMap::new())
                    }
                    Err(e) => return Err(e.into()),
                };
                let mut rows = match stmt.query(params_from_iter(batch.iter())) {
                    Ok(r) => r,
                    Err(e) if e.to_string().contains("no such table") => {
                        return Ok(HashMap::new())
                    }
                    Err(e) => return Err(e.into()),
                };
                while let Some(row) = rows.next()? {
                    let id: String = row.get(0)?;
                    let key: String = row.get(1)?;
                    let ord_i64: i64 = row.get(2)?;
                    let total_i64: i64 = row.get(3)?;
                    if ord_i64 < 0 || total_i64 <= 0 {
                        continue;
                    }
                    let ord = ord_i64 as usize;
                    let total = total_i64 as usize;
                    if total > live.len() || ord >= total {
                        continue;
                    }
                    let Some(live_rec) = live.get(&id) else {
                        continue;
                    };
                    let slots = groups
                        .entry(key.clone())
                        .or_insert_with(|| vec![None; total]);
                    if slots.len() != total || slots[ord].is_some() {
                        continue;
                    }
                    slots[ord] = Some(live_rec.clone());
                    *counts.entry(key).or_insert(0) += 1;
                }
            }
            let mut out = HashMap::new();
            for (k, slots) in groups {
                if counts.get(&k).copied().unwrap_or(0) == slots.len() {
                    let complete: Vec<PendingRecord> =
                        slots.into_iter().flatten().collect();
                    if complete.len() == counts[&k] {
                        out.insert(k, complete);
                    }
                }
            }
            Ok(out)
        })?;
        Ok(res.unwrap_or_default())
    }

    pub fn load_extraction(&self, cache_key: &str) -> StoreResult<Option<DurableExtraction>> {
        if cache_key.trim().is_empty() {
            return Ok(None);
        }
        let res = self.with_aux_read(|conn| {
            let q = conn.query_row(
                "SELECT cache_key, source_id, model_sig, records_json, payload_json, created_at
                 FROM horizon_extractions WHERE cache_key = ?1",
                params![cache_key],
                |r| {
                    Ok(DurableExtraction {
                        span_ids: Vec::new(),
                        cache_key: r.get(0)?,
                        source_id: r.get(1)?,
                        model_sig: r.get(2)?,
                        records_json: r.get(3)?,
                        payload_json: r.get(4)?,
                        created_at: r.get(5)?,
                    })
                },
            );
            match q {
                Ok(ext) => Ok(Some(ext)),
                Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
                Err(e) if e.to_string().contains("no such table") => Ok(None),
                Err(e) => Err(e.into()),
            }
        })?;
        Ok(res.flatten())
    }

    pub fn count_extractions(&self) -> usize {
        self.with_aux_read(|conn| {
            let n: i64 = conn
                .query_row("SELECT COUNT(*) FROM horizon_extractions", [], |r| r.get(0))
                .unwrap_or(0);
            Ok(n.max(0) as usize)
        })
        .ok()
        .flatten()
        .unwrap_or(0)
    }

    pub fn enqueue_link_backfill(&self, scope: Scope, rec: LinkBackfillRecord) -> StoreResult<()> {
        if self.readonly
            || (rec.extraction_key.trim().is_empty() && rec.backfill_id.trim().is_empty())
        {
            return Ok(());
        }
        let Some((wdb, _)) = self.aux_db(true)? else {
            return Ok(());
        };
        self.ensure_extractions_ready_conn(&wdb)?;
        let conn = wdb.lock_conn()?;
        enqueue_link_backfill_conn(&conn, scope, &rec)
    }

    pub fn list_pending_link_backfills(
        &self,
        mut scope: Scope,
    ) -> StoreResult<Vec<LinkBackfillRecord>> {
        scope.source_ids.clear();
        let s_key = scope_key(scope);
        let res = self.with_aux_read(|conn| {
            let mut stmt = match conn.prepare(
                "SELECT backfill_id, scope_key, COALESCE(scope_json, ''), source_id, extraction_key, records_json, batch_memory_json, status, reason, created_at, verified_at
                 FROM horizon_link_backfills
                 WHERE scope_key = ?1 AND status = 'pending'
                 ORDER BY created_at ASC, extraction_key ASC",
            ) {
                Ok(s) => s,
                Err(e) if e.to_string().contains("no such table") => return Ok(Vec::new()),
                Err(e) => return Err(e.into()),
            };
            let mut rows = match stmt.query(params![s_key]) {
                Ok(r) => r,
                Err(e) if e.to_string().contains("no such table") => return Ok(Vec::new()),
                Err(e) => return Err(e.into()),
            };
            let mut out = Vec::new();
            while let Some(row) = rows.next()? {
                out.push(LinkBackfillRecord {
                    backfill_id: row.get(0)?,
                    scope_key: row.get(1)?,
                    scope_json: row.get(2)?,
                    source_id: row.get(3)?,
                    extraction_key: row.get(4)?,
                    records_json: row.get(5)?,
                    batch_memory_json: row.get(6)?,
                    status: row.get(7)?,
                    reason: row.get(8)?,
                    created_at: row.get(9)?,
                    verified_at: row.get(10)?,
                });
            }
            Ok(out)
        })?;
        Ok(res.unwrap_or_default())
    }

    pub fn mark_link_backfill_verified(&self, backfill_id: &str) -> StoreResult<()> {
        let bf_id = backfill_id.trim();
        if self.readonly || bf_id.is_empty() {
            return Ok(());
        }
        let Some((wdb, _)) = self.aux_db(true)? else {
            return Ok(());
        };
        self.ensure_extractions_ready_conn(&wdb)?;
        let now = now_rfc3339_nano();
        let conn = wdb.lock_conn()?;
        conn.execute(
            "UPDATE horizon_link_backfills SET status = 'verified', verified_at = ?1 WHERE (backfill_id = ?2 OR extraction_key = ?2) AND status = 'pending'",
            params![now, bf_id],
        )?;
        Ok(())
    }

    pub fn mark_link_backfills_verified_for_scope(
        &self,
        scope: Scope,
        extraction_keys: &[String],
    ) -> StoreResult<i64> {
        if self.readonly || extraction_keys.is_empty() {
            return Ok(0);
        }
        let Some((wdb, _)) = self.aux_db(true)? else {
            return Ok(0);
        };
        self.ensure_extractions_ready_conn(&wdb)?;
        let conn = wdb.lock_conn()?;
        mark_link_backfills_verified_for_scope_conn(&conn, scope, extraction_keys)
    }

    pub fn mark_link_backfills_verified(&self, backfill_ids: &[String]) -> StoreResult<()> {
        for id in backfill_ids {
            self.mark_link_backfill_verified(id)?;
        }
        Ok(())
    }

    pub fn mark_link_backfill_corrupt(
        &self,
        mut scope: Scope,
        extraction_key: &str,
        reason: &str,
    ) -> StoreResult<()> {
        let key = extraction_key.trim();
        if self.readonly || key.is_empty() {
            return Ok(());
        }
        let Some((wdb, _)) = self.aux_db(true)? else {
            return Ok(());
        };
        self.ensure_extractions_ready_conn(&wdb)?;
        scope.source_ids.clear();
        let s_key = scope_key(scope);
        let conn = wdb.lock_conn()?;
        conn.execute(
            "UPDATE horizon_link_backfills
             SET status = 'corrupt', reason = ?1
             WHERE scope_key = ?2 AND (extraction_key = ?3 OR backfill_id = ?3) AND status = 'pending'",
            params![reason, s_key, key],
        )?;
        Ok(())
    }

    pub fn has_pending_link_backfills(&self) -> bool {
        self.with_aux_read(|conn| {
            let one: Option<i32> = conn
                .query_row(
                    "SELECT 1 FROM horizon_link_backfills WHERE status = 'pending' LIMIT 1",
                    [],
                    |r| r.get(0),
                )
                .optional()
                .unwrap_or(None);
            Ok(one == Some(1))
        })
        .ok()
        .flatten()
        .unwrap_or(false)
    }

    pub fn list_pending_link_backfill_scopes(&self) -> StoreResult<Vec<Scope>> {
        let default_key = scope_key(Scope::default());
        let res = self.with_aux_read(|conn| {
            let stmt_res = conn.prepare(
                "SELECT DISTINCT scope_key, COALESCE(scope_json, '') FROM horizon_link_backfills WHERE status = 'pending' ORDER BY scope_key ASC",
            );
            let mut stmt = match stmt_res {
                Ok(s) => s,
                Err(e) => {
                    let low = e.to_string().to_lowercase();
                    if low.contains("no such table") {
                        return Ok(Vec::new());
                    }
                    if low.contains("no such column") {
                        let has_default: Option<i32> = conn
                            .query_row(
                                "SELECT 1 FROM horizon_link_backfills WHERE status = 'pending' AND scope_key = ?1 LIMIT 1",
                                params![default_key],
                                |r| r.get(0),
                            )
                            .optional()
                            .unwrap_or(None);
                        return if has_default == Some(1) {
                            Ok(vec![Scope::default()])
                        } else {
                            Ok(Vec::new())
                        };
                    }
                    return Err(e.into());
                }
            };
            let mut rows = stmt.query([])?;
            let mut scopes = Vec::new();
            let mut seen = HashSet::new();
            while let Some(row) = rows.next()? {
                let Ok(s_key) = row.get::<_, String>(0) else {
                    continue;
                };
                let Ok(s_json) = row.get::<_, String>(1) else {
                    continue;
                };
                if seen.contains(&s_key) {
                    continue;
                }
                let mut parsed_scope = Scope::default();
                let mut valid = false;
                if !s_json.trim().is_empty() {
                    if let Ok(mut sc) = serde_json::from_str::<Scope>(&s_json) {
                        sc.source_ids.clear();
                        if scope_key(sc.clone()) == s_key {
                            parsed_scope = sc;
                            valid = true;
                        }
                    }
                } else if s_key == default_key {
                    valid = true;
                }
                if valid {
                    seen.insert(s_key);
                    scopes.push(parsed_scope);
                }
            }
            Ok(scopes)
        })?;
        Ok(res.unwrap_or_default())
    }

    pub fn list_unresolved_link_backfills(&self) -> StoreResult<Vec<UnresolvedLinkBackfill>> {
        let default_key = scope_key(Scope::default());
        let res = self.with_aux_read(|conn| {
            let mut stmt = match conn.prepare(
                "SELECT scope_key, extraction_key, backfill_id, COALESCE(scope_json, ''), status, created_at
                 FROM horizon_link_backfills ORDER BY created_at ASC, scope_key ASC, extraction_key ASC",
            ) {
                Ok(s) => s,
                Err(e) if e.to_string().to_lowercase().contains("no such table") => {
                    return Ok(Vec::new())
                }
                Err(e) => return Err(e.into()),
            };
            let mut rows = stmt.query([])?;
            let mut out = Vec::new();
            while let Some(row) = rows.next()? {
                let u = UnresolvedLinkBackfill {
                    scope_key: row.get(0)?,
                    extraction_key: row.get(1)?,
                    backfill_id: row.get(2)?,
                    scope_json: row.get(3)?,
                    status: row.get(4)?,
                    created_at: row.get(5)?,
                };
                let mut valid = false;
                if !u.scope_json.trim().is_empty() {
                    if let Ok(mut parsed) = serde_json::from_str::<Scope>(&u.scope_json) {
                        parsed.source_ids.clear();
                        if scope_key(parsed) == u.scope_key {
                            valid = true;
                        }
                    }
                } else if u.scope_key == default_key {
                    valid = true;
                }
                if !valid {
                    out.push(u);
                }
            }
            Ok(out)
        })?;
        Ok(res.unwrap_or_default())
    }

    pub fn count_pending_link_backfills(&self, mut scope: Scope) -> usize {
        scope.source_ids.clear();
        let s_key = scope_key(scope);
        self.with_aux_read(|conn| {
            let n: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM horizon_link_backfills WHERE scope_key = ?1 AND status = 'pending'",
                    params![s_key],
                    |r| r.get(0),
                )
                .unwrap_or(0);
            Ok(n.max(0) as usize)
        })
        .ok()
        .flatten()
        .unwrap_or(0)
    }

    pub fn max_view_generation(&self, view_id: &str, scope_key_str: &str) -> StoreResult<i64> {
        if view_id.trim().is_empty() {
            return Ok(0);
        }
        let res = self.with_aux_read(|conn| max_view_generation_conn(conn, view_id, scope_key_str))?;
        Ok(res.unwrap_or(0))
    }

    pub fn set_view_version_retained_by_generation(
        &self,
        view_id: &str,
        scope_key_str: &str,
        generation: i64,
        retained: bool,
    ) -> StoreResult<()> {
        let wdb = self.require_aux_write(true)?;
        let ret: i32 = if retained { 1 } else { 0 };
        let conn = wdb.lock_conn()?;
        let n = conn.execute(
            "UPDATE view_versions SET retained = ?1 WHERE view_id = ?2 AND (?3 = '' OR scope = ?3) AND generation = ?4",
            params![ret, view_id, scope_key_str, generation],
        )?;
        if n == 0 {
            return Err(StoreError::ViewVersionNotFound);
        }
        Ok(())
    }

    pub fn get_view_version_by_generation(
        &self,
        view_id: &str,
        scope_key_str: &str,
        generation: i64,
    ) -> StoreResult<ViewVersionRecord> {
        if view_id.trim().is_empty() || generation <= 0 {
            return Err(StoreError::ViewVersionNotFound);
        }
        let res = self.with_aux_read(|conn| {
            let q = if !scope_key_str.is_empty() {
                conn.query_row(
                    "SELECT view_id, scope, generation, result_version, raw_revision, spec_version, spec_json, snapshot_json, dependency_manifest_json, retained, published_op_id, created_at
                     FROM view_versions WHERE view_id = ?1 AND scope = ?2 AND generation = ?3 LIMIT 1",
                    params![view_id, scope_key_str, generation],
                    scan_view_version_row,
                )
            } else {
                conn.query_row(
                    "SELECT view_id, scope, generation, result_version, raw_revision, spec_version, spec_json, snapshot_json, dependency_manifest_json, retained, published_op_id, created_at
                     FROM view_versions WHERE view_id = ?1 AND generation = ?2 ORDER BY rowid DESC LIMIT 1",
                    params![view_id, generation],
                    scan_view_version_row,
                )
            };
            match q {
                Ok(rec) => Ok(rec),
                Err(rusqlite::Error::QueryReturnedNoRows) => Err(StoreError::ViewVersionNotFound),
                Err(e) if e.to_string().contains("no such table") => {
                    Err(StoreError::ViewVersionNotFound)
                }
                Err(e) => Err(e.into()),
            }
        })?;
        res.ok_or(StoreError::ViewVersionNotFound)
    }

    pub fn list_view_versions_by_result_version(
        &self,
        view_id: &str,
        scope_key_str: &str,
        result_version: &str,
    ) -> StoreResult<Vec<ViewVersionRecord>> {
        if view_id.trim().is_empty() || result_version.trim().is_empty() {
            return Ok(Vec::new());
        }
        let res = self.with_aux_read(|conn| {
            let mut stmt = match conn.prepare(
                "SELECT view_id, scope, generation, result_version, raw_revision, spec_version, spec_json, snapshot_json, dependency_manifest_json, retained, published_op_id, created_at
                 FROM view_versions
                 WHERE view_id = ?1 AND (?2 = '' OR scope = ?2) AND result_version = ?3
                 ORDER BY generation DESC",
            ) {
                Ok(s) => s,
                Err(e) if e.to_string().contains("no such table") => return Ok(Vec::new()),
                Err(e) => return Err(e.into()),
            };
            let mut rows = stmt.query(params![view_id, scope_key_str, result_version])?;
            let mut out = Vec::new();
            while let Some(row) = rows.next()? {
                out.push(scan_view_version_row(row)?);
            }
            Ok(out)
        })?;
        Ok(res.unwrap_or_default())
    }

    pub fn get_view_version(
        &self,
        view_id: &str,
        scope_key_str: &str,
        result_version: &str,
    ) -> StoreResult<ViewVersionRecord> {
        if view_id.trim().is_empty() || result_version.trim().is_empty() {
            return Err(StoreError::ViewVersionNotFound);
        }
        let res = self.with_aux_read(|conn| {
            let q = if !scope_key_str.is_empty() {
                conn.query_row(
                    "SELECT view_id, scope, generation, result_version, raw_revision, spec_version, spec_json, snapshot_json, dependency_manifest_json, retained, published_op_id, created_at
                     FROM view_versions WHERE view_id = ?1 AND scope = ?2 AND result_version = ?3 ORDER BY generation DESC LIMIT 1",
                    params![view_id, scope_key_str, result_version],
                    scan_view_version_row,
                )
            } else {
                conn.query_row(
                    "SELECT view_id, scope, generation, result_version, raw_revision, spec_version, spec_json, snapshot_json, dependency_manifest_json, retained, published_op_id, created_at
                     FROM view_versions WHERE view_id = ?1 AND result_version = ?2 ORDER BY generation DESC LIMIT 1",
                    params![view_id, result_version],
                    scan_view_version_row,
                )
            };
            match q {
                Ok(rec) => Ok(rec),
                Err(rusqlite::Error::QueryReturnedNoRows) => Err(StoreError::ViewVersionNotFound),
                Err(e) if e.to_string().contains("no such table") => {
                    Err(StoreError::ViewVersionNotFound)
                }
                Err(e) => Err(e.into()),
            }
        })?;
        res.ok_or(StoreError::ViewVersionNotFound)
    }

    pub fn list_view_versions(
        &self,
        view_id: &str,
        scope_key_str: &str,
    ) -> StoreResult<Vec<ViewVersionRecord>> {
        if view_id.trim().is_empty() {
            return Err(StoreError::ViewVersionNotFound);
        }
        let res = self.with_aux_read(|conn| {
            let mut stmt = match conn.prepare(
                "SELECT view_id, scope, generation, result_version, raw_revision, spec_version, spec_json, snapshot_json, dependency_manifest_json, retained, published_op_id, created_at
                 FROM view_versions WHERE view_id = ?1 AND (?2 = '' OR scope = ?2) ORDER BY generation DESC",
            ) {
                Ok(s) => s,
                Err(e) if e.to_string().contains("no such table") => return Ok(Vec::new()),
                Err(e) => return Err(e.into()),
            };
            let mut rows = stmt.query(params![view_id, scope_key_str])?;
            let mut out = Vec::new();
            while let Some(row) = rows.next()? {
                out.push(scan_view_version_row(row)?);
            }
            Ok(out)
        })?;
        Ok(res.unwrap_or_default())
    }

    pub fn set_view_version_retained(
        &self,
        view_id: &str,
        scope_key_str: &str,
        result_version: &str,
        retained: bool,
    ) -> StoreResult<()> {
        let wdb = self.require_aux_write(true)?;
        let ret: i32 = if retained { 1 } else { 0 };
        let conn = wdb.lock_conn()?;
        let n = conn.execute(
            "UPDATE view_versions SET retained = ?1 WHERE view_id = ?2 AND (?3 = '' OR scope = ?3) AND result_version = ?4",
            params![ret, view_id, scope_key_str, result_version],
        )?;
        if n == 0 {
            return Err(StoreError::ViewVersionNotFound);
        }
        Ok(())
    }

    pub fn redact_operation_cache_payloads(
        &self,
        reason: &str,
        source_ids: &[String],
        mask_upgraded: bool,
    ) -> StoreResult<()> {
        if self.readonly {
            return Ok(());
        }
        let Some((wdb, _)) = self.aux_db(false)? else {
            return Ok(());
        };
        let src_set: HashSet<&str> = source_ids
            .iter()
            .map(|s| s.as_str())
            .filter(|s| !s.is_empty())
            .collect();
        let mut conn = wdb.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = now_rfc3339_nano();

        struct PendingRedact {
            op_id: String,
            source_ids: Vec<String>,
            res_ver: String,
        }
        let mut to_redact = Vec::new();
        {
            let mut stmt = match tx.prepare(
                "SELECT op_id, target_id, result_version, result_json FROM operations
                 WHERE target_kind IN (?1, ?2) AND state = ?3 AND result_json != ''",
            ) {
                Ok(s) => s,
                Err(e) if e.to_string().contains("no such table") => return Ok(()),
                Err(e) => return Err(e.into()),
            };
            let mut rows = stmt.query(params![
                TARGET_SOURCE_SEARCH,
                TARGET_LITE_SEARCH,
                OP_STATE_SUCCEEDED
            ])?;
            while let Some(row) = rows.next()? {
                let op_id: String = row.get(0)?;
                let target_id: String = row.get(1)?;
                let res_ver: String = row.get(2)?;
                let res_json: String = row.get(3)?;

                if let Ok(val) = serde_json::from_str::<JsonValue>(&res_json) {
                    if val
                        .get("_redacted")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false)
                    {
                        continue;
                    }
                    let op_srcs: Vec<String> =
                        target_id.split(',').map(|s| s.to_string()).collect();
                    let matched = if !src_set.is_empty() {
                        op_srcs.iter().any(|sid| src_set.contains(sid.trim()))
                    } else if mask_upgraded {
                        !val.get("builtMask")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false)
                    } else {
                        false
                    };
                    if matched {
                        to_redact.push(PendingRedact {
                            op_id,
                            source_ids: op_srcs,
                            res_ver,
                        });
                    }
                } else if !src_set.is_empty() || mask_upgraded {
                    let op_srcs: Vec<String> =
                        target_id.split(',').map(|s| s.to_string()).collect();
                    let matched = if !src_set.is_empty() {
                        op_srcs.iter().any(|sid| src_set.contains(sid.trim()))
                    } else {
                        mask_upgraded
                    };
                    if matched {
                        to_redact.push(PendingRedact {
                            op_id,
                            source_ids: op_srcs,
                            res_ver,
                        });
                    }
                }
            }
        }

        for item in to_redact {
            let env = RedactedResultEnvelope {
                redacted: true,
                reason: reason.to_string(),
                op_id: item.op_id.clone(),
                result_version: item.res_ver,
                source_ids: item.source_ids,
                redacted_at: now.clone(),
            };
            let raw = serde_json::to_string(&env)?;
            tx.execute(
                "UPDATE operations SET result_json = ?1, updated_at = ?2 WHERE op_id = ?3",
                params![raw, now, item.op_id],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn recover_operations(&self, active_op_ids: &HashMap<String, bool>) -> StoreResult<()> {
        if self.readonly {
            return Ok(());
        }
        // Fast read-only precheck via reader pool: skip writer mutex & IMMEDIATE tx when 0 orphan ops exist.
        let needs_write = self.with_aux_read(|conn| {
            let has_running = match conn
                .prepare_cached("SELECT op_id FROM operations WHERE state = ?1")
            {
                Ok(mut stmt) => {
                    let mut rows = stmt.query(params![OP_STATE_RUNNING])?;
                    let mut found = false;
                    while let Some(row) = rows.next()? {
                        let id: String = row.get(0)?;
                        if !active_op_ids.get(&id).copied().unwrap_or(false) {
                            found = true;
                            break;
                        }
                    }
                    found
                }
                Err(e) if e.to_string().contains("no such table") => return Ok(false),
                Err(e) => return Err(e.into()),
            };
            if has_running {
                return Ok(true);
            }
            let has_prepared = match conn
                .prepare_cached("SELECT DISTINCT op_id FROM ops_steps WHERE state = ?1")
            {
                Ok(mut stmt) => {
                    let mut rows = stmt.query(params![STEP_STATE_PREPARED])?;
                    let mut found = false;
                    while let Some(row) = rows.next()? {
                        let id: String = row.get(0)?;
                        if !active_op_ids.get(&id).copied().unwrap_or(false) {
                            found = true;
                            break;
                        }
                    }
                    found
                }
                Err(e) if e.to_string().contains("no such table") => false,
                Err(e) => return Err(e.into()),
            };
            Ok(has_prepared)
        })?;
        if !needs_write.unwrap_or(false) {
            return Ok(());
        }

        let Some((wdb, _)) = self.aux_db(false)? else {
            return Ok(());
        };
        let mut conn = wdb.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let table_exists: i64 = tx.query_row(
            "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='operations'",
            [],
            |r| r.get(0),
        )?;
        if table_exists == 0 {
            return Ok(());
        }
        let mut running = Vec::new();
        let mut seen = HashSet::new();
        {
            let mut stmt = tx.prepare_cached("SELECT op_id FROM operations WHERE state = ?1")?;
            let mut rows = stmt.query(params![OP_STATE_RUNNING])?;
            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                if !active_op_ids.get(&id).copied().unwrap_or(false) && seen.insert(id.clone()) {
                    running.push(id);
                }
            }
        }
        {
            let mut stmt =
                tx.prepare_cached("SELECT DISTINCT op_id FROM ops_steps WHERE state = ?1")?;
            let mut rows = stmt.query(params![STEP_STATE_PREPARED])?;
            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                if !active_op_ids.get(&id).copied().unwrap_or(false) && seen.insert(id.clone()) {
                    running.push(id);
                }
            }
        }
        if running.is_empty() {
            return Ok(());
        }
        let now = now_rfc3339_nano();
        for id in running {
            recover_one_op_tx(&tx, &id, &now)?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn recover_single_operation(&self, op_id: &str) -> StoreResult<()> {
        if self.readonly || op_id.trim().is_empty() {
            return Ok(());
        }
        let Some((wdb, _)) = self.aux_db(false)? else {
            return Ok(());
        };
        let mut conn = wdb.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let table_exists: i64 = tx.query_row(
            "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='operations'",
            [],
            |r| r.get(0),
        )?;
        if table_exists == 0 {
            return Ok(());
        }
        let now = now_rfc3339_nano();
        recover_one_op_tx(&tx, op_id, &now)?;
        tx.commit()?;
        Ok(())
    }

    /// Read-only pooled check for an existing operation by `op_id`, validating `target_kind` and
    /// `request_digest` without acquiring the writer mutex.
    pub fn check_operation_replay(
        &self,
        op_id: &str,
        target_kind: &str,
        request_digest: &str,
    ) -> StoreResult<Option<OperationStatus>> {
        if op_id.trim().is_empty() {
            return Ok(None);
        }
        if let Some(res) = self.with_aux_read(|conn| match load_operation_conn(conn, op_id) {
            Ok(existing) => Ok(Some(existing)),
            Err(StoreError::OpNotFound) => Ok(None),
            Err(e) => Err(e),
        })? {
            if let Some(existing) = res {
                let raw_existing = existing.raw_request_digest();
                if existing.target_kind != target_kind
                    || !match_request_digest(raw_existing, request_digest)
                {
                    return Err(StoreError::OpDigestMismatch);
                }
                return Ok(Some(existing));
            }
        }
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_or_replay_instant_operation_in_tx<B>(
        &self,
        tx: &Transaction<'_>,
        mut op: OperationStatus,
        split_receipt: Option<WriteReceipt>,
        enforce_target_lock: bool,
        result_version: &str,
        settled_watermarks: Option<&BTreeMap<String, String>>,
        build_result: B,
    ) -> StoreResult<(OperationStatus, bool)>
    where
        B: FnOnce(&OperationStatus) -> StoreResult<String>,
    {
        match load_operation_conn(tx, &op.op_id) {
            Ok(existing) => {
                let raw_existing = existing.raw_request_digest();
                if existing.target_kind != op.target_kind
                    || !match_request_digest(raw_existing, &op.request_digest)
                {
                    return Err(StoreError::OpDigestMismatch);
                }
                return Ok((existing, false));
            }
            Err(StoreError::OpNotFound) => {}
            Err(e) => return Err(e),
        }

        let found_receipt = match crate::sources_records::lookup_write_receipt_row(tx, &op.op_id)? {
            Some(r) => Some(r),
            None => split_receipt,
        };
        if let Some(rec) = found_receipt {
            if rec.action == TARGET_LITE_ADD
                && op.target_kind == TARGET_LITE_ADD
                && match_request_digest(&rec.request_digest, &op.request_digest)
            {
                if op.write_receipt_id.is_empty() {
                    op.write_receipt_id = rec.receipt_id;
                }
            } else {
                return Err(StoreError::OpDigestMismatch);
            }
        }

        if enforce_target_lock && !op.target_id.is_empty() {
            let running_op_id: Option<String> = tx
                .prepare_cached(
                    "SELECT op_id FROM operations WHERE target_kind = ?1 AND target_id = ?2 AND state = ?3 LIMIT 1",
                )?
                .query_row(
                    params![op.target_kind, op.target_id, OP_STATE_RUNNING],
                    |r| r.get(0),
                )
                .optional()?;
            if let Some(running) = running_op_id {
                if !running.is_empty() && running != op.op_id {
                    return Err(StoreError::TargetOperationInProgress);
                }
            }
        }

        let now = now_rfc3339_nano();
        if op.created_at.is_empty() {
            op.created_at = now.clone();
        }
        op.updated_at = now;
        op.state = OP_STATE_SUCCEEDED.to_string();
        if !result_version.is_empty() {
            op.result_version = result_version.to_string();
        }
        op.error.clear();
        if let Some(wm) = settled_watermarks {
            op.settled_watermarks = wm.clone();
        }
        let wm_json = if op.settled_watermarks.is_empty() {
            "{}".to_string()
        } else {
            serde_json::to_string(&op.settled_watermarks)?
        };
        let stored_digest = op.request_digest.clone();
        op.raw_request_digest = stored_digest.clone();
        op.request_digest = public_request_digest(&stored_digest).to_string();

        let result_str = build_result(&op)?;
        if result_str.trim().is_empty() {
            return Err(StoreError::other(
                "complete operation produced empty resultJSON",
            ));
        }

        let ins = tx
            .prepare_cached(
                "INSERT INTO operations(op_id, target_kind, target_id, request_digest, state, result_version, result_json, settled_watermarks_json, write_receipt_id, error, created_at, updated_at)
                 VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, '', ?10, ?11)",
            )
            .and_then(|mut stmt| {
                stmt.execute(params![
                    op.op_id,
                    op.target_kind,
                    op.target_id,
                    stored_digest,
                    OP_STATE_SUCCEEDED,
                    op.result_version,
                    result_str,
                    wm_json,
                    op.write_receipt_id,
                    op.created_at,
                    op.updated_at,
                ])
            });
        if let Err(e) = ins {
            if e.to_string().contains("no such column") {
                tx.execute(
                    "INSERT INTO operations(op_id, target_kind, target_id, request_digest, state, result_version, result_json, settled_watermarks_json, error, created_at, updated_at)
                     VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, '', ?9, ?10)",
                    params![
                        op.op_id,
                        op.target_kind,
                        op.target_id,
                        stored_digest,
                        OP_STATE_SUCCEEDED,
                        op.result_version,
                        result_str,
                        wm_json,
                        op.created_at,
                        op.updated_at,
                    ],
                )?;
            } else {
                return Err(e.into());
            }
        }
        op.result_json = result_str;
        Ok((op, true))
    }

    /// Atomically checks for operation replay or inserts an already-completed (`OP_STATE_SUCCEEDED`)
    /// operation in a single SQLite `IMMEDIATE` transaction (1 WAL commit instead of 2).
    pub fn create_or_complete_operation_instant<B>(
        &self,
        op: OperationStatus,
        enforce_target_lock: bool,
        result_version: &str,
        settled_watermarks: Option<&BTreeMap<String, String>>,
        build_result: B,
    ) -> StoreResult<(OperationStatus, bool)>
    where
        B: FnOnce(&OperationStatus) -> StoreResult<String>,
    {
        if self.readonly {
            if let Some(existing) =
                self.check_operation_replay(&op.op_id, &op.target_kind, &op.request_digest)?
            {
                return Ok((existing, false));
            }
            return Err(StoreError::ReadOnly("store is readonly".to_string()));
        }
        let wdb = self.require_aux_write(true)?;
        let split_receipt = if !self.unified {
            self.lookup_write_receipt(&op.op_id)?
        } else {
            None
        };
        let mut conn = wdb.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let (out, created) = self.insert_or_replay_instant_operation_in_tx(
            &tx,
            op,
            split_receipt,
            enforce_target_lock,
            result_version,
            settled_watermarks,
            build_result,
        )?;
        if created {
            tx.commit()?;
        }
        Ok((out, created))
    }

    /// Group-commits a batch of already-computed zero-step operations in a single SQLite `IMMEDIATE`
    /// transaction (1 WAL fsync for the entire batch). Per-item validation errors (`OpDigestMismatch`,
    /// `TargetOperationInProgress`, etc.) are isolated to that item's `StoreResult` without aborting
    /// valid sibling items in the batch.
    pub fn complete_operations_batch(
        &self,
        reqs: Vec<InstantOperationRequest>,
    ) -> StoreResult<Vec<StoreResult<(OperationStatus, bool)>>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        if self.readonly {
            let mut results = Vec::with_capacity(reqs.len());
            for req in reqs {
                let res = match self.check_operation_replay(
                    &req.op.op_id,
                    &req.op.target_kind,
                    &req.op.request_digest,
                ) {
                    Ok(Some(existing)) => Ok((existing, false)),
                    Ok(None) => Err(StoreError::ReadOnly("store is readonly".to_string())),
                    Err(e) => Err(e),
                };
                results.push(res);
            }
            return Ok(results);
        }
        let wdb = self.require_aux_write(true)?;
        let mut split_receipts = Vec::with_capacity(if self.unified { 0 } else { reqs.len() });
        if !self.unified {
            for r in &reqs {
                split_receipts.push(self.lookup_write_receipt(&r.op.op_id)?);
            }
        }
        let mut conn = wdb.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut results = Vec::with_capacity(reqs.len());
        let mut any_created = false;
        for (idx, req) in reqs.into_iter().enumerate() {
            let split_rcpt = if self.unified {
                None
            } else {
                split_receipts[idx].take()
            };
            let res = self.insert_or_replay_instant_operation_in_tx(
                &tx,
                req.op,
                split_rcpt,
                req.enforce_target_lock,
                &req.result_version,
                req.settled_watermarks.as_ref(),
                req.build_result,
            );
            if matches!(res, Ok((_, true))) {
                any_created = true;
            }
            results.push(res);
        }
        if any_created {
            tx.commit()?;
        }
        Ok(results)
    }

    /// Commits a model-free maintenance / consolidation plan atomically in **1 single SQLite WAL commit**
    /// on unified `horizon.db` (automatically falling back to sequential commits on legacy split 3-DB):
    /// 1. Checks operation replay / target lock (when `!already_running_op`)
    /// 2. Applies optional `source_upserts` (`plan_request_source_consolidations`) via `put_in_tx`
    /// 3. Saves `timeline_state` + incremental $O(\Delta)$ `hz_*` table diff
    /// 4. Inserts or updates `operations` to `OP_STATE_SUCCEEDED`
    ///
    /// Returns `Ok((new_raw_revision, new_timeline_token, final_op_status, created_or_executed))`.
    /// When `!already_running_op` and `op.op_id` replays an existing operation, returns `created_or_executed = false`
    /// without mutating sources or timelines.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_maintenance_atomic<B>(
        &self,
        overlay: &Overlay,
        expected_raw_revision: Option<&str>,
        source_upserts: Vec<Upsert>,
        scope: Scope,
        prev_timeline_token: &str,
        timeline_state: TimelineState,
        op: OperationStatus,
        enforce_target_lock: bool,
        already_running_op: bool,
        result_version: &str,
        settled_watermarks: Option<&BTreeMap<String, String>>,
        build_result: B,
    ) -> StoreResult<(String, String, OperationStatus, bool)>
    where
        B: FnOnce(&OperationStatus) -> StoreResult<String>,
    {
        if self.readonly || overlay.readonly {
            return Err(StoreError::ReadOnly("store is readonly".to_string()));
        }
        if self.unified && Arc::ptr_eq(&self.db, &overlay.db) {
            let mut conn = self.db.lock_conn()?;
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

            if !already_running_op {
                match load_operation_conn(&tx, &op.op_id) {
                    Ok(existing) => {
                        let raw_existing = existing.raw_request_digest();
                        if existing.target_kind != op.target_kind
                            || !match_request_digest(raw_existing, &op.request_digest)
                        {
                            return Err(StoreError::OpDigestMismatch);
                        }
                        let (_, cur_hash) = crate::schema::resolve_revision(&tx, "")?;
                        return Ok((
                            cur_hash,
                            prev_timeline_token.to_string(),
                            existing,
                            false,
                        ));
                    }
                    Err(StoreError::OpNotFound) => {}
                    Err(e) => return Err(e),
                }
            }

            let corpus_guard = crate::query_index::StagedCorpusGuard::new(self);
            let did_put = !source_upserts.is_empty();
            let new_raw_rev = if did_put {
                let put_req = PutRequest {
                    expected_revision: expected_raw_revision.map(|s| s.to_string()),
                    upsert: source_upserts,
                    ..Default::default()
                };
                self.put_in_tx(&tx, &put_req)?
            } else {
                crate::schema::resolve_revision(&tx, "")?.1
            };

            let (sk, new_tl_tok, raw_bytes, arc_state, pending_hz) = overlay
                .stage_and_write_timelines_in_tx(
                    &tx,
                    scope,
                    prev_timeline_token,
                    timeline_state,
                    || {
                        StoreError::other(
                            "timelines state changed concurrently; rerun the consolidation job",
                        )
                    },
                )?;

            let final_op = if already_running_op {
                let mut st = load_operation_conn(&tx, &op.op_id)?;
                let now = now_rfc3339_nano();
                st.state = OP_STATE_SUCCEEDED.to_string();
                if !result_version.is_empty() {
                    st.result_version = result_version.to_string();
                }
                st.error.clear();
                st.updated_at = now.clone();
                if let Some(wm) = settled_watermarks {
                    st.settled_watermarks = wm.clone();
                }
                let result_str = build_result(&st)?;
                if result_str.trim().is_empty() {
                    return Err(StoreError::other(
                        "complete operation produced empty resultJSON",
                    ));
                }
                let rows_affected = if let Some(wm) = settled_watermarks {
                    let wm_json = serde_json::to_string(wm)?;
                    tx.prepare_cached(
                        "UPDATE operations
                         SET state = ?1, result_version = ?2, result_json = ?3, settled_watermarks_json = ?4, error = '', updated_at = ?5
                         WHERE op_id = ?6",
                    )?
                    .execute(params![
                        OP_STATE_SUCCEEDED,
                        st.result_version,
                        result_str,
                        wm_json,
                        now,
                        op.op_id
                    ])?
                } else {
                    tx.prepare_cached(
                        "UPDATE operations
                         SET state = ?1, result_version = ?2, result_json = ?3, error = '', updated_at = ?4
                         WHERE op_id = ?5",
                    )?
                    .execute(params![
                        OP_STATE_SUCCEEDED,
                        st.result_version,
                        result_str,
                        now,
                        op.op_id
                    ])?
                };
                if rows_affected != 1 {
                    return Err(StoreError::OpNotFound);
                }
                st.result_json = result_str;
                st
            } else {
                let (inserted, _) = self.insert_or_replay_instant_operation_in_tx(
                    &tx,
                    op,
                    None,
                    enforce_target_lock,
                    result_version,
                    settled_watermarks,
                    build_result,
                )?;
                inserted
            };

            tx.commit()?;
            corpus_guard.commit();
            overlay.finalize_committed_timeline_caches(
                sk,
                &new_tl_tok,
                raw_bytes,
                arc_state,
                pending_hz,
            );
            if overlay.db.should_passive_checkpoint_on_save() {
                let _ = conn.execute_batch("PRAGMA wal_checkpoint(PASSIVE);");
            }
            drop(conn);
            if did_put {
                self.on_after_put();
            }
            return Ok((new_raw_rev, new_tl_tok, final_op, true));
        }

        // Fallback for legacy split 3-DB layout
        if !already_running_op {
            if let Some(existing) =
                self.check_operation_replay(&op.op_id, &op.target_kind, &op.request_digest)?
            {
                let cur_rev = self.current_revision()?;
                return Ok((cur_rev, prev_timeline_token.to_string(), existing, false));
            }
        }
        let new_raw_rev = if !source_upserts.is_empty() {
            self.put(PutRequest {
                expected_revision: expected_raw_revision.map(|s| s.to_string()),
                upsert: source_upserts,
                ..Default::default()
            })?
        } else {
            self.current_revision()?
        };
        let new_tl_tok = overlay.save_timelines(scope, prev_timeline_token, timeline_state)?;
        let final_op = if already_running_op {
            let (st, _) = self.complete_operation_with_builder(
                &op.op_id,
                result_version,
                settled_watermarks,
                build_result,
            )?;
            st
        } else {
            let (st, _) = self.create_or_complete_operation_instant(
                op,
                enforce_target_lock,
                result_version,
                settled_watermarks,
                build_result,
            )?;
            st
        };
        Ok((new_raw_rev, new_tl_tok, final_op, true))
    }

    pub fn create_or_get_operation(
        &self,
        mut op: OperationStatus,
        enforce_target_lock: bool,
    ) -> StoreResult<(OperationStatus, bool)> {
        if self.readonly {
            if let Some(res) = self.with_aux_read(|conn| match load_operation_conn(conn, &op.op_id)
            {
                Ok(existing) => Ok(Some(existing)),
                Err(StoreError::OpNotFound) => Ok(None),
                Err(e) => Err(e),
            })? {
                if let Some(existing) = res {
                    let raw_existing = existing.raw_request_digest();
                    if existing.target_kind != op.target_kind
                        || !match_request_digest(raw_existing, &op.request_digest)
                    {
                        return Err(StoreError::OpDigestMismatch);
                    }
                    return Ok((existing, false));
                }
            }
            return Err(StoreError::ReadOnly("store is readonly".to_string()));
        }
        let wdb = self.require_aux_write(true)?;
        // In split layout, check write_receipts on records.db before locking aux_db if needed.
        let split_receipt = if !self.unified {
            self.lookup_write_receipt(&op.op_id)?
        } else {
            None
        };

        let mut conn = wdb.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        match load_operation_conn(&tx, &op.op_id) {
            Ok(existing) => {
                let raw_existing = existing.raw_request_digest();
                if existing.target_kind != op.target_kind
                    || !match_request_digest(raw_existing, &op.request_digest)
                {
                    return Err(StoreError::OpDigestMismatch);
                }
                return Ok((existing, false));
            }
            Err(StoreError::OpNotFound) => {}
            Err(e) => return Err(e),
        }

        let found_receipt = match crate::sources_records::lookup_write_receipt_row(&tx, &op.op_id)?
        {
            Some(r) => Some(r),
            None => split_receipt,
        };
        if let Some(rec) = found_receipt {
            if rec.action == TARGET_LITE_ADD
                && op.target_kind == TARGET_LITE_ADD
                && match_request_digest(&rec.request_digest, &op.request_digest)
            {
                if op.write_receipt_id.is_empty() {
                    op.write_receipt_id = rec.receipt_id;
                }
            } else {
                return Err(StoreError::OpDigestMismatch);
            }
        }

        if enforce_target_lock && !op.target_id.is_empty() {
            let running_op_id: Option<String> = tx
                .query_row(
                    "SELECT op_id FROM operations WHERE target_kind = ?1 AND target_id = ?2 AND state = ?3 LIMIT 1",
                    params![op.target_kind, op.target_id, OP_STATE_RUNNING],
                    |r| r.get(0),
                )
                .optional()?;
            if let Some(running) = running_op_id {
                if !running.is_empty() && running != op.op_id {
                    return Err(StoreError::TargetOperationInProgress);
                }
            }
        }

        let now = now_rfc3339_nano();
        if op.created_at.is_empty() {
            op.created_at = now.clone();
        }
        op.updated_at = now;
        op.state = OP_STATE_RUNNING.to_string();
        let wm_json = if op.settled_watermarks.is_empty() {
            "{}".to_string()
        } else {
            serde_json::to_string(&op.settled_watermarks)?
        };
        let stored_digest = op.request_digest.clone();
        op.raw_request_digest = stored_digest.clone();
        op.request_digest = public_request_digest(&stored_digest).to_string();

        let ins = tx.execute(
            "INSERT INTO operations(op_id, target_kind, target_id, request_digest, state, result_version, result_json, settled_watermarks_json, write_receipt_id, error, created_at, updated_at)
             VALUES(?1, ?2, ?3, ?4, ?5, '', '', ?6, ?7, '', ?8, ?9)",
            params![
                op.op_id,
                op.target_kind,
                op.target_id,
                stored_digest,
                OP_STATE_RUNNING,
                wm_json,
                op.write_receipt_id,
                op.created_at,
                op.updated_at,
            ],
        );
        if let Err(e) = ins {
            if e.to_string().contains("no such column") {
                tx.execute(
                    "INSERT INTO operations(op_id, target_kind, target_id, request_digest, state, result_version, result_json, settled_watermarks_json, error, created_at, updated_at)
                     VALUES(?1, ?2, ?3, ?4, ?5, '', '', ?6, '', ?7, ?8)",
                    params![
                        op.op_id,
                        op.target_kind,
                        op.target_id,
                        stored_digest,
                        OP_STATE_RUNNING,
                        wm_json,
                        op.created_at,
                        op.updated_at,
                    ],
                )?;
            } else {
                return Err(e.into());
            }
        }
        tx.commit()?;
        Ok((op, true))
    }

    pub fn get_operation(&self, op_id: &str) -> StoreResult<OperationStatus> {
        if op_id.trim().is_empty() {
            return Err(StoreError::OpNotFound);
        }
        let res = self.with_aux_read(|conn| load_operation_conn(conn, op_id))?;
        res.ok_or(StoreError::OpNotFound)
    }

    pub fn prepare_operation_step(&self, op_id: &str, step: OperationStep) -> StoreResult<()> {
        let wdb = self.require_aux_write(true)?;
        let now = now_rfc3339_nano();
        let mut conn = wdb.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT INTO ops_steps(op_id, step_index, step_kind, provider_kind, call_type, state, reserved_cost, settled_cost, currency, budget_hold_id, watermark, updated_at)
             VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, 0, ?8, ?9, ?10, ?11)
             ON CONFLICT(op_id, step_index) DO UPDATE SET
               step_kind = excluded.step_kind,
               provider_kind = excluded.provider_kind,
               call_type = excluded.call_type,
               state = excluded.state,
               reserved_cost = excluded.reserved_cost,
               settled_cost = 0,
               currency = excluded.currency,
               budget_hold_id = excluded.budget_hold_id,
               watermark = excluded.watermark,
               updated_at = excluded.updated_at",
            params![
                op_id,
                step.index as i64,
                step.kind,
                step.provider_kind,
                step.call_type,
                STEP_STATE_PREPARED,
                step.reserved_cost,
                step.currency,
                step.budget_hold_id,
                step.watermark,
                now,
            ],
        )?;
        tx.execute(
            "UPDATE operations SET updated_at = ?1 WHERE op_id = ?2",
            params![now, op_id],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn settle_operation_step(
        &self,
        op_id: &str,
        step_index: usize,
        settled_cost: f64,
        currency: &str,
        watermark: &str,
        settled_watermarks: Option<&BTreeMap<String, String>>,
    ) -> StoreResult<()> {
        self.settle_operation_step_with_ledger(
            op_id,
            step_index,
            settled_cost,
            0.0,
            "",
            currency,
            watermark,
            settled_watermarks,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn settle_operation_step_with_ledger(
        &self,
        op_id: &str,
        step_index: usize,
        settled_cost: f64,
        reserved_cost: f64,
        budget_hold_id: &str,
        currency: &str,
        watermark: &str,
        settled_watermarks: Option<&BTreeMap<String, String>>,
    ) -> StoreResult<()> {
        let wdb = self.require_aux_write(true)?;
        let now = now_rfc3339_nano();
        let mut conn = wdb.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "UPDATE ops_steps
             SET state = ?1,
                 settled_cost = ?2,
                 reserved_cost = CASE WHEN ?3 > reserved_cost THEN ?3 ELSE reserved_cost END,
                 budget_hold_id = CASE WHEN ?4 != '' THEN ?4 ELSE budget_hold_id END,
                 currency = CASE WHEN ?5 != '' THEN ?5 ELSE currency END,
                 watermark = CASE WHEN ?6 != '' THEN ?6 ELSE watermark END,
                 updated_at = ?7
             WHERE op_id = ?8 AND step_index = ?9",
            params![
                STEP_STATE_SUCCEEDED,
                settled_cost,
                reserved_cost,
                budget_hold_id,
                currency,
                watermark,
                now,
                op_id,
                step_index as i64,
            ],
        )?;
        if let Some(wm) = settled_watermarks {
            let wm_json = serde_json::to_string(wm)?;
            tx.execute(
                "UPDATE operations SET settled_watermarks_json = ?1, updated_at = ?2 WHERE op_id = ?3",
                params![wm_json, now, op_id],
            )?;
        } else {
            tx.execute(
                "UPDATE operations SET updated_at = ?1 WHERE op_id = ?2",
                params![now, op_id],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn fail_operation_step(
        &self,
        op_id: &str,
        step_index: usize,
        unknown: bool,
    ) -> StoreResult<()> {
        self.fail_operation_step_with_cost(op_id, step_index, unknown, 0.0)
    }

    pub fn fail_operation_step_with_cost(
        &self,
        op_id: &str,
        step_index: usize,
        unknown: bool,
        settled_cost: f64,
    ) -> StoreResult<()> {
        self.fail_operation_step_with_ledger(op_id, step_index, unknown, settled_cost, 0.0, "")
    }

    pub fn fail_operation_step_with_ledger(
        &self,
        op_id: &str,
        step_index: usize,
        unknown: bool,
        settled_cost: f64,
        reserved_cost: f64,
        budget_hold_id: &str,
    ) -> StoreResult<()> {
        let wdb = self.require_aux_write(true)?;
        let state = if unknown {
            STEP_STATE_UNKNOWN
        } else {
            STEP_STATE_FAILED
        };
        let now = now_rfc3339_nano();
        let conn = wdb.lock_conn()?;
        conn.execute(
            "UPDATE ops_steps
             SET state = ?1,
                 settled_cost = CASE WHEN ?2 > 0 THEN ?2 ELSE settled_cost END,
                 reserved_cost = CASE WHEN ?3 > reserved_cost THEN ?3 ELSE reserved_cost END,
                 budget_hold_id = CASE WHEN ?4 != '' THEN ?4 ELSE budget_hold_id END,
                 updated_at = ?5
             WHERE op_id = ?6 AND step_index = ?7",
            params![
                state,
                settled_cost,
                reserved_cost,
                budget_hold_id,
                now,
                op_id,
                step_index as i64,
            ],
        )?;
        Ok(())
    }

    pub fn update_settled_watermarks(
        &self,
        op_id: &str,
        settled_watermarks: &BTreeMap<String, String>,
    ) -> StoreResult<()> {
        let wdb = self.require_aux_write(true)?;
        let raw = serde_json::to_string(settled_watermarks)?;
        let now = now_rfc3339_nano();
        let conn = wdb.lock_conn()?;
        conn.execute(
            "UPDATE operations SET settled_watermarks_json = ?1, updated_at = ?2 WHERE op_id = ?3",
            params![raw, now, op_id],
        )?;
        Ok(())
    }

    pub fn complete_operation(
        &self,
        op_id: &str,
        result_version: &str,
        result_json: &str,
        settled_watermarks: Option<&BTreeMap<String, String>>,
    ) -> StoreResult<()> {
        if result_json.trim().is_empty() {
            return Err(StoreError::other(
                "complete operation requires non-empty resultJSON",
            ));
        }
        let wdb = self.require_aux_write(true)?;
        let now = now_rfc3339_nano();
        let conn = wdb.lock_conn()?;
        if let Some(wm) = settled_watermarks {
            let wm_json = serde_json::to_string(wm)?;
            conn.execute(
                "UPDATE operations
                 SET state = ?1, result_version = ?2, result_json = ?3, settled_watermarks_json = ?4, error = '', updated_at = ?5
                 WHERE op_id = ?6",
                params![
                    OP_STATE_SUCCEEDED,
                    result_version,
                    result_json,
                    wm_json,
                    now,
                    op_id
                ],
            )?;
        } else {
            conn.execute(
                "UPDATE operations
                 SET state = ?1, result_version = ?2, result_json = ?3, error = '', updated_at = ?4
                 WHERE op_id = ?5",
                params![OP_STATE_SUCCEEDED, result_version, result_json, now, op_id],
            )?;
        }
        Ok(())
    }

    pub fn complete_operation_with_builder(
        &self,
        op_id: &str,
        result_version: &str,
        settled_watermarks: Option<&BTreeMap<String, String>>,
        build_result: impl FnOnce(&OperationStatus) -> StoreResult<String>,
    ) -> StoreResult<(OperationStatus, String)> {
        self.complete_operation_tx(
            op_id,
            result_version,
            settled_watermarks,
            None::<fn(&Transaction<'_>) -> StoreResult<()>>,
            build_result,
        )
    }

    pub fn complete_operation_tx<F, B>(
        &self,
        op_id: &str,
        result_version: &str,
        settled_watermarks: Option<&BTreeMap<String, String>>,
        before_commit: Option<F>,
        build_result: B,
    ) -> StoreResult<(OperationStatus, String)>
    where
        F: FnOnce(&Transaction<'_>) -> StoreResult<()>,
        B: FnOnce(&OperationStatus) -> StoreResult<String>,
    {
        let wdb = self.require_aux_write(true)?;
        let mut conn = wdb.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        if let Some(hook) = before_commit {
            hook(&tx)?;
        }

        let mut st = load_operation_conn(&tx, op_id)?;
        let now = now_rfc3339_nano();
        st.state = OP_STATE_SUCCEEDED.to_string();
        if !result_version.is_empty() {
            st.result_version = result_version.to_string();
        }
        st.error.clear();
        st.updated_at = now.clone();
        if let Some(wm) = settled_watermarks {
            st.settled_watermarks = wm.clone();
        }

        let result_str = build_result(&st)?;
        if result_str.trim().is_empty() {
            return Err(StoreError::other(
                "complete operation produced empty resultJSON",
            ));
        }

        let rows_affected = if let Some(wm) = settled_watermarks {
            let wm_json = serde_json::to_string(wm)?;
            tx.execute(
                "UPDATE operations
                 SET state = ?1, result_version = ?2, result_json = ?3, settled_watermarks_json = ?4, error = '', updated_at = ?5
                 WHERE op_id = ?6",
                params![
                    OP_STATE_SUCCEEDED,
                    st.result_version,
                    result_str,
                    wm_json,
                    now,
                    op_id
                ],
            )?
        } else {
            tx.execute(
                "UPDATE operations
                 SET state = ?1, result_version = ?2, result_json = ?3, error = '', updated_at = ?4
                 WHERE op_id = ?5",
                params![
                    OP_STATE_SUCCEEDED,
                    st.result_version,
                    result_str,
                    now,
                    op_id
                ],
            )?
        };
        if rows_affected != 1 {
            return Err(StoreError::OpNotFound);
        }
        tx.commit()?;
        st.result_json = result_str.clone();
        Ok((st, result_str))
    }

    pub fn finish_operation_failed_or_unknown(
        &self,
        op_id: &str,
        unknown: bool,
        err_msg: &str,
    ) -> StoreResult<()> {
        let wdb = self.require_aux_write(true)?;
        let state = if unknown {
            OP_STATE_UNKNOWN
        } else {
            OP_STATE_FAILED
        };
        let now = now_rfc3339_nano();
        let conn = wdb.lock_conn()?;
        conn.execute(
            "UPDATE operations SET state = ?1, error = ?2, updated_at = ?3 WHERE op_id = ?4",
            params![state, err_msg, now, op_id],
        )?;
        Ok(())
    }

    pub fn latest_target_operation(
        &self,
        target_kind: &str,
        target_id: &str,
    ) -> StoreResult<Option<OperationSummary>> {
        if target_id.is_empty() {
            return Ok(None);
        }
        let res = self.with_aux_read(|conn| {
            let q = conn.query_row(
                "SELECT op_id, state, result_version, settled_watermarks_json, error, updated_at
                 FROM operations
                 WHERE target_kind = ?1 AND target_id = ?2
                 ORDER BY updated_at DESC, rowid DESC LIMIT 1",
                params![target_kind, target_id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                        r.get::<_, String>(5)?,
                    ))
                },
            );
            match q {
                Ok((op_id, state, result_version, wm_json, error, updated_at)) => {
                    let mut settled_watermarks = BTreeMap::new();
                    if !wm_json.is_empty() && wm_json != "{}" {
                        if let Ok(wm) = serde_json::from_str::<BTreeMap<String, String>>(&wm_json) {
                            settled_watermarks = wm;
                        }
                    }
                    Ok(Some(OperationSummary {
                        op_id,
                        state,
                        result_version,
                        settled_watermarks,
                        error,
                        updated_at,
                    }))
                }
                Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
                Err(e) if e.to_string().contains("no such table") => Ok(None),
                Err(e) => Err(e.into()),
            }
        })?;
        Ok(res.flatten())
    }

    pub fn latest_target_operations(
        &self,
        target_kind: &str,
    ) -> StoreResult<HashMap<String, OperationSummary>> {
        let res = self.with_aux_read(|conn| {
            let mut stmt = match conn.prepare(
                "SELECT target_id, op_id, state, result_version, settled_watermarks_json, error, updated_at
                 FROM operations
                 WHERE target_kind = ?1
                 ORDER BY updated_at DESC, rowid DESC",
            ) {
                Ok(s) => s,
                Err(e) if e.to_string().contains("no such table") => return Ok(HashMap::new()),
                Err(e) => return Err(e.into()),
            };
            let mut rows = stmt.query(params![target_kind])?;
            let mut out: HashMap<String, OperationSummary> = HashMap::new();
            while let Some(row) = rows.next()? {
                let target_id: String = row.get(0)?;
                if out.contains_key(&target_id) {
                    continue;
                }
                let op_id: String = row.get(1)?;
                let state: String = row.get(2)?;
                let result_version: String = row.get(3)?;
                let wm_json: String = row.get(4)?;
                let error: String = row.get(5)?;
                let updated_at: String = row.get(6)?;
                let mut settled_watermarks = BTreeMap::new();
                if !wm_json.is_empty() && wm_json != "{}" {
                    if let Ok(wm) = serde_json::from_str::<BTreeMap<String, String>>(&wm_json) {
                        settled_watermarks = wm;
                    }
                }
                out.insert(
                    target_id,
                    OperationSummary {
                        op_id,
                        state,
                        result_version,
                        settled_watermarks,
                        error,
                        updated_at,
                    },
                );
            }
            Ok(out)
        })?;
        Ok(res.unwrap_or_default())
    }

    pub fn set_logger(&self, logger: Option<Arc<dyn Fn(&str) + Send + Sync>>) {
        *self.logger.lock() = logger;
    }

    pub fn dispatch(&self, raw: &[u8]) -> StoreResult<JsonValue> {
        self.dispatch_with_cancel(None, raw)
    }

    pub fn dispatch_with_cancel(
        &self,
        cancel: Option<&localrpc::CancelToken>,
        raw: &[u8],
    ) -> StoreResult<JsonValue> {
        if cancel.is_some_and(|c| c.is_cancelled()) {
            return Err(StoreError::other("context canceled"));
        }
        let req_str = std::str::from_utf8(raw)
            .map_err(|_| StoreError::other("Invalid records request JSON"))?;
        let req_val: JsonValue = crate::types::decode_json_lenient(req_str)
            .map_err(|_| StoreError::other("Invalid records request JSON"))?;
        let op = req_val
            .get("operation")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        match op {
            "get" => {
                let req: GetRequest = crate::types::decode_json_lenient(req_str)?;
                let res = self.get(req)?;
                if cancel.is_some_and(|c| c.is_cancelled()) {
                    return Err(StoreError::other("context canceled"));
                }
                Ok(serde_json::to_value(res)?)
            }
            "put" => {
                let req: PutRequest<'_> = crate::types::decode_json_lenient(req_str)?;
                let rev = self.put(req)?;
                Ok(serde_json::json!({ "revision": rev }))
            }
            "query" => {
                let req: QueryRequest = crate::types::decode_json_lenient(req_str)?;
                let res = self.query(req)?;
                if cancel.is_some_and(|c| c.is_cancelled()) {
                    return Err(StoreError::other("context canceled"));
                }
                Ok(serde_json::to_value(res)?)
            }
            "embed" => {
                let status_only = req_val
                    .get("status")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let req: EmbedRequest = crate::types::decode_json_lenient(req_str)?;
                let res = self.embed(req, status_only)?;
                if cancel.is_some_and(|c| c.is_cancelled()) {
                    return Err(StoreError::other("context canceled"));
                }
                Ok(serde_json::to_value(res)?)
            }
            _ => Err(StoreError::other("Unknown records operation")),
        }
    }

    pub fn serve(&self, cancel: &localrpc::CancelToken, path: impl AsRef<Path>) -> StoreResult<()> {
        if path.as_ref().as_os_str().is_empty() {
            return Err(StoreError::other("records serve requires --socket"));
        }
        let server =
            localrpc::listen(path.as_ref()).map_err(|e| StoreError::other(e.to_string()))?;
        let _rt = match self.start_runtime() {
            Ok(rt) => rt,
            Err(e) => {
                let _ = server.close();
                return Err(e);
            }
        };
        let store_clone = self.clone();
        server
            .serve(cancel, move |tok, raw| {
                store_clone
                    .dispatch_with_cancel(Some(tok), raw)
                    .map_err(|e| anyhow::anyhow!(e.to_string()))
            })
            .map_err(|e| StoreError::other(e.to_string()))
    }

    pub fn serve_using<H>(
        &self,
        cancel: &localrpc::CancelToken,
        path: impl AsRef<Path>,
        handler: H,
    ) -> StoreResult<()>
    where
        H: Fn(&localrpc::CancelToken, &[u8]) -> anyhow::Result<JsonValue> + Send + Sync + 'static,
    {
        if path.as_ref().as_os_str().is_empty() {
            return Err(StoreError::other("records serve requires --socket"));
        }
        let server =
            localrpc::listen(path.as_ref()).map_err(|e| StoreError::other(e.to_string()))?;
        let _rt = match self.start_runtime() {
            Ok(rt) => rt,
            Err(e) => {
                let _ = server.close();
                return Err(e);
            }
        };
        server
            .serve(cancel, handler)
            .map_err(|e| StoreError::other(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{open_overlay_for_store, open_unified};
    use serde_json::json;

    fn dump_hz_tables(conn: &Connection) -> serde_json::Value {
        let mut threads = Vec::new();
        {
            let mut st = conn
                .prepare("SELECT thread_id, workspace_id, title, status, (updated_at != '') FROM hz_threads ORDER BY thread_id")
                .unwrap();
            let mut rows = st.query([]).unwrap();
            while let Some(r) = rows.next().unwrap() {
                threads.push((
                    r.get::<_, String>(0).unwrap(),
                    r.get::<_, String>(1).unwrap(),
                    r.get::<_, String>(2).unwrap(),
                    r.get::<_, String>(3).unwrap(),
                    r.get::<_, bool>(4).unwrap(),
                ));
            }
        }
        let mut events = Vec::new();
        {
            let mut st = conn
                .prepare("SELECT event_id, thread_id, event_date, summary FROM hz_events ORDER BY event_id")
                .unwrap();
            let mut rows = st.query([]).unwrap();
            while let Some(r) = rows.next().unwrap() {
                events.push((
                    r.get::<_, String>(0).unwrap(),
                    r.get::<_, String>(1).unwrap(),
                    r.get::<_, String>(2).unwrap(),
                    r.get::<_, String>(3).unwrap(),
                ));
            }
        }
        let mut facts = Vec::new();
        {
            let mut st = conn
                .prepare("SELECT fact_id, workspace_id, key, value, status, supersedes_fact_id, updated_at FROM hz_facts ORDER BY fact_id")
                .unwrap();
            let mut rows = st.query([]).unwrap();
            while let Some(r) = rows.next().unwrap() {
                facts.push((
                    r.get::<_, String>(0).unwrap(),
                    r.get::<_, String>(1).unwrap(),
                    r.get::<_, String>(2).unwrap(),
                    r.get::<_, String>(3).unwrap(),
                    r.get::<_, String>(4).unwrap(),
                    r.get::<_, String>(5).unwrap(),
                    r.get::<_, String>(6).unwrap(),
                ));
            }
        }
        let mut directives = Vec::new();
        {
            let mut st = conn
                .prepare("SELECT directive_id, workspace_id, thread_id, text, date, updated_at FROM hz_directives ORDER BY directive_id")
                .unwrap();
            let mut rows = st.query([]).unwrap();
            while let Some(r) = rows.next().unwrap() {
                directives.push((
                    r.get::<_, String>(0).unwrap(),
                    r.get::<_, String>(1).unwrap(),
                    r.get::<_, String>(2).unwrap(),
                    r.get::<_, String>(3).unwrap(),
                    r.get::<_, String>(4).unwrap(),
                    r.get::<_, String>(5).unwrap(),
                ));
            }
        }
        let mut evidence = Vec::new();
        {
            let mut st = conn
                .prepare("SELECT target_kind, target_id, chunk_id, COUNT(*) FROM hz_evidence GROUP BY 1,2,3 ORDER BY 1,2,3")
                .unwrap();
            let mut rows = st.query([]).unwrap();
            while let Some(r) = rows.next().unwrap() {
                evidence.push((
                    r.get::<_, String>(0).unwrap(),
                    r.get::<_, String>(1).unwrap(),
                    r.get::<_, String>(2).unwrap(),
                    r.get::<_, i64>(3).unwrap(),
                ));
            }
        }
        let mut consolidated = Vec::new();
        {
            let mut st = conn
                .prepare("SELECT record_id, consolidated FROM hz_records ORDER BY record_id")
                .unwrap();
            let mut rows = st.query([]).unwrap();
            while let Some(r) = rows.next().unwrap() {
                consolidated.push((
                    r.get::<_, String>(0).unwrap(),
                    r.get::<_, i64>(1).unwrap(),
                ));
            }
        }
        json!({
            "threads": threads,
            "events": events,
            "facts": facts,
            "directives": directives,
            "evidence": evidence,
            "consolidated": consolidated,
        })
    }

    #[test]
    fn test_incremental_hz_projection_matches_full_rebuild_and_atomic_ops() {
        let dir_inc =
            std::env::temp_dir().join(format!("hz-inc-proj-{}", uuid::Uuid::new_v4()));
        let dir_ref =
            std::env::temp_dir().join(format!("hz-ref-proj-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir_inc).unwrap();
        std::fs::create_dir_all(&dir_ref).unwrap();

        let st_inc = open_unified(&dir_inc, false).unwrap();
        let ov_inc = open_overlay_for_store(&st_inc, &dir_inc, false).unwrap();
        let st_ref = open_unified(&dir_ref, false).unwrap();

        for st in [&st_inc, &st_ref] {
            st.register_source(
                None,
                RegisterSourceRequest {
                    spec: SourceSpec {
                        id: "src-a".to_string(),
                        writes: "replace".to_string(),
                        consolidation: "manual".to_string(),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .unwrap();
        }

        let mut chunk_ids = Vec::new();
        for i in 0..12 {
            let mut req_a = PutSourceDocumentRequest {
                source_id: "src-a".to_string(),
                id: format!("doc-{i}"),
                content: format!("Document body {i} with concrete facts and events."),
                event_at: format!("2026-10-{:02}T10:00:00Z", 10 + i),
                ..Default::default()
            };
            let d_inc = st_inc.put_source_document(&mut req_a.clone()).unwrap();
            let d_ref = st_ref.put_source_document(&mut req_a).unwrap();
            assert_eq!(d_inc.records[0].id, d_ref.records[0].id);
            chunk_ids.push(d_inc.records[0].id.clone());
        }

        let mut tl = empty_timeline_state();
        let mut prev_tok = String::new();
        for step in 0..8 {
            let cid = chunk_ids[step].clone();
            tl.source_processed.insert(
                cid.clone(),
                SourceProgress {
                    version: (step + 1) as i64,
                    checkpoint: 1,
                    ..Default::default()
                },
            );
            let tid = format!("T{}", (step % 3) + 1);
            if !tl.memory.threads.iter().any(|t| t.id == tid) {
                tl.memory.threads.push(Thread {
                    id: tid.clone(),
                    title: format!("Thread {tid}"),
                    origin_record: cid.clone(),
                });
            }
            tl.memory.events.push(Event {
                event_id: String::new(),
                thread: tid.clone(),
                date: format!("2026-10-{:02}", 10 + step),
                text: format!("Event summary step {step}"),
                records: vec![cid.clone()],
                entities: Vec::new(),
            });
            let fkey = format!("metric_{}", step % 2);
            if !tl.memory.facts.contains_key(&fkey) {
                tl.memory.fact_order.push(fkey.clone());
            }
            tl.memory.facts.entry(fkey).or_default().push(FactValue {
                fact_id: String::new(),
                value: format!("val-{step}"),
                date: format!("2026-10-{:02}", 10 + step),
                records: vec![cid.clone()],
                conflict: step == 3,
                ..Default::default()
            });
            tl.memory.directives.push(Directive {
                text: format!("Directive rule {}", step % 4),
                date: format!("2026-10-{:02}", 10 + step),
                thread: tid,
                records: vec![cid],
            });
            if step == 5 {
                // Evict an earlier event & directive and retitle T1 to test incremental DELETE + UPDATE.
                tl.memory.threads[0].title = "Retitled T1".to_string();
                tl.memory.directives.remove(0);
                tl.source_processed.remove(&chunk_ids[0]);
            }

            let (raw_rev, src_upserts) = st_inc
                .plan_request_source_consolidations(&["src-a".to_string()], "")
                .unwrap();
            let op = OperationStatus {
                op_id: format!("op-maint-{step}"),
                target_kind: TARGET_SOURCE_CONSOLIDATE.to_string(),
                target_id: "src-a".to_string(),
                request_digest: format!("sha256:maint-{step}"),
                ..Default::default()
            };
            let (_, next_tok, committed_op, created) = st_inc
                .commit_maintenance_atomic(
                    &ov_inc,
                    Some(&raw_rev),
                    src_upserts,
                    Scope::default(),
                    &prev_tok,
                    tl.clone(),
                    op,
                    true,
                    false,
                    &format!("v{step}"),
                    None,
                    |st| Ok(json!({ "opId": st.op_id, "step": step }).to_string()),
                )
                .unwrap();
            assert!(created);
            assert_eq!(committed_op.state, OP_STATE_SUCCEEDED);
            prev_tok = next_tok;

            let (loaded_tl, _) = ov_inc.load_timelines(Scope::default()).unwrap();
            tl = loaded_tl.clone();

            // Full reference projection on st_ref
            {
                let mut ref_conn = st_ref.write_db().lock_conn().unwrap();
                let tx = ref_conn
                    .transaction_with_behavior(TransactionBehavior::Immediate)
                    .unwrap();
                project_timeline_to_hz_in_tx(&tx, &Scope::default(), &loaded_tl).unwrap();
                tx.commit().unwrap();
            }

            let dump_inc = dump_hz_tables(&st_inc.write_db().lock_conn().unwrap());
            let dump_ref = dump_hz_tables(&st_ref.write_db().lock_conn().unwrap());
            assert_eq!(
                dump_inc, dump_ref,
                "incremental hz_* diff diverged from full projection at step {step}"
            );
        }

        // Batch instant operations group-commit + per-item OpDigestMismatch isolation
        let batch_res = st_inc
            .complete_operations_batch(vec![
                InstantOperationRequest {
                    op: OperationStatus {
                        op_id: "op-search-1".to_string(),
                        target_kind: TARGET_LITE_SEARCH.to_string(),
                        target_id: "src-a".to_string(),
                        request_digest: "sha256:s1".to_string(),
                        ..Default::default()
                    },
                    enforce_target_lock: false,
                    result_version: "rv1".to_string(),
                    settled_watermarks: None,
                    build_result: Box::new(|st: &OperationStatus| {
                        Ok(json!({ "id": st.op_id }).to_string())
                    }),
                },
                InstantOperationRequest {
                    op: OperationStatus {
                        op_id: "op-maint-0".to_string(),
                        target_kind: TARGET_SOURCE_CONSOLIDATE.to_string(),
                        target_id: "src-a".to_string(),
                        request_digest: "sha256:wrong-digest".to_string(),
                        ..Default::default()
                    },
                    enforce_target_lock: false,
                    result_version: "rv-bad".to_string(),
                    settled_watermarks: None,
                    build_result: Box::new(|st: &OperationStatus| {
                        Ok(json!({ "id": st.op_id }).to_string())
                    }),
                },
            ])
            .unwrap();
        assert_eq!(batch_res.len(), 2);
        assert!(matches!(batch_res[0], Ok((_, true))));
        assert!(matches!(batch_res[1], Err(StoreError::OpDigestMismatch)));

        ov_inc.close().unwrap();
        st_inc.close().unwrap();
        st_ref.close().unwrap();
        let _ = std::fs::remove_dir_all(&dir_inc);
        let _ = std::fs::remove_dir_all(&dir_ref);
    }
}
