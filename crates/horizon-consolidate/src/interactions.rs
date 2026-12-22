use crate::engine::{ConsolidateResult, Engine};
use crate::fold::format_pending_record_header;
use crate::layered::Extraction;
use crate::role_reading::{RoleReading, READ_FULL};
use horizon_safety::js_len;
use horizon_store::{
    empty_timeline_state, Event, MessageSpan, PendingRecord, RecordValue, SessionPosition,
    TimelineMemory,
};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;

impl RoleReading {
    /// A positioned assistant message may contain the actual work product.
    /// Preserve a configured read/ignore/excerpt policy, including overrides.
    pub(crate) fn for_session(&self) -> RoleReading {
        if self.session_full {
            RoleReading {
                session_full: false,
                default: READ_FULL.to_string(),
                excerpt: 0,
                roles: BTreeMap::new(),
            }
        } else {
            self.clone()
        }
    }
}

impl Engine {
    pub(crate) fn message_reading(&self, p: &RoleReading, v: &RecordValue) -> RoleReading {
        if v.data.get("position").is_some_and(|val| !val.is_null()) {
            p.for_session()
        } else {
            p.clone()
        }
    }
}

fn map_val_str(m: &serde_json::Map<String, Value>, key: &str) -> String {
    m.get(key)
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

fn map_val_isize(m: &serde_json::Map<String, Value>, key: &str) -> isize {
    m.get(key)
        .and_then(|v| {
            v.as_i64()
                .map(|n| n as isize)
                .or_else(|| v.as_f64().map(|f| f as isize))
        })
        .unwrap_or(0)
}

fn btree_val_str(m: &BTreeMap<String, Value>, key: &str) -> String {
    m.get(key)
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

fn btree_val_isize(m: &BTreeMap<String, Value>, key: &str) -> isize {
    m.get(key)
        .and_then(|v| {
            v.as_i64()
                .map(|n| n as isize)
                .or_else(|| v.as_f64().map(|f| f as isize))
        })
        .unwrap_or(0)
}

pub(crate) fn message_span(v: &RecordValue, body: &str) -> Option<MessageSpan> {
    let pos = v.data.get("position")?.as_object()?;
    let session = map_val_str(pos, "session");
    let turn = map_val_str(pos, "turn");
    let ordinal = map_val_isize(pos, "ordinal") as i32;
    let message = btree_val_str(&v.data, "documentID");
    let sha256 = btree_val_str(&v.data, "messageSHA256");
    let role = btree_val_str(&v.data, "role");
    let start = btree_val_isize(&v.data, "start");
    let end = btree_val_isize(&v.data, "end");
    let part = btree_val_isize(&v.data, "part");
    let parts = btree_val_isize(&v.data, "parts");

    if session.is_empty() || message.is_empty() || part < 1 || start < 0 || end <= start {
        return None;
    }
    let start_u = start as usize;
    let mut end_u = end as usize;
    let prefix = format!("{role}: ");
    let text = body.strip_prefix(&prefix).unwrap_or(body);
    if text != v.content {
        let without_ellipsis = text.strip_suffix(" …").unwrap_or(text);
        end_u = end_u.min(start_u + without_ellipsis.len());
    }

    Some(MessageSpan {
        position: SessionPosition {
            session,
            turn,
            ordinal,
        },
        message,
        sha256,
        role,
        start: start_u,
        end: end_u,
        part: part as usize,
        parts: parts.max(0) as usize,
    })
}

pub(crate) fn same_turn(a: &PendingRecord, b: &PendingRecord) -> bool {
    let (Some(ref x), Some(ref y)) = (&a.span, &b.span) else {
        return false;
    };
    a.source_id == b.source_id
        && x.position.session == y.position.session
        && ((!x.position.turn.is_empty() && x.position.turn == y.position.turn)
            || x.message == y.message)
}

/// Prefer complete turns. Only an individually oversized interaction may
/// exceed the normal packing target. Explicit smaller budgets stay hard.
pub(crate) fn interaction_batch(
    rows: &[PendingRecord],
    target: usize,
    flush: bool,
) -> Option<Vec<PendingRecord>> {
    let limit = if target == 10000 { 50000 } else { target };
    let mut used = 0usize;
    let mut i = 0usize;
    while i < rows.len() {
        if rows[i].span.is_none() || (i > 0 && rows[i].batch_start) {
            return if i == 0 { None } else { Some(rows[..i].to_vec()) };
        }
        let mut units = 0usize;
        let mut j = i;
        while j < rows.len() && same_turn(&rows[i], &rows[j]) && (j == i || !rows[j].batch_start) {
            units += js_len(&rows[j].text);
            j += 1;
            if units > limit {
                break;
            }
        }
        let first_span = rows[0].span.as_ref().unwrap();
        if i > 0
            && (used + units > target
                || first_span.part > 1
                || (first_span.role == "assistant" && !first_span.position.turn.is_empty()))
        {
            return Some(rows[..i].to_vec());
        }
        if units > limit {
            let mut end = 1usize.max(j.saturating_sub(1));
            let mut msg = 0usize;
            let mut para = 0usize;
            for k in 1..=end.min(rows.len().saturating_sub(1)) {
                if rows[k - 1].span.as_ref().unwrap().message
                    != rows[k].span.as_ref().unwrap().message
                {
                    msg = k;
                }
                if rows[k - 1].text.ends_with('\n') {
                    para = k;
                }
            }
            if msg > 0 {
                end = msg;
            } else if para > 0 {
                end = para;
            }
            return Some(rows[..end].to_vec());
        }
        used += units;
        if used >= target {
            return Some(rows[..j].to_vec());
        }
        i = j;
    }
    if flush && !rows.is_empty() {
        Some(rows.to_vec())
    } else {
        None
    }
}

pub(crate) fn interaction_section(heading: &str, rows: &[PendingRecord]) -> String {
    let mut b = String::from(heading);
    let mut prev: Option<&MessageSpan> = None;
    for (i, r) in rows.iter().enumerate() {
        let s = r.span.as_ref().unwrap();
        if i == 0 || !same_turn(&rows[i - 1], r) {
            let turn = if s.position.turn.is_empty() {
                "unknown"
            } else {
                s.position.turn.as_str()
            };
            let _ = write!(&mut b, "\n\nSession {} · Turn {}", s.position.session, turn);
        }
        let is_cont = prev.is_some_and(|p| p.message == s.message && p.part + 1 == s.part);
        if !is_cont {
            let _ = write!(
                &mut b,
                "\n{} · Message {} · {}",
                s.role,
                s.position.ordinal,
                format_pending_record_header(r)
            );
            if s.part > 1 {
                let _ = write!(&mut b, " · continued ({}/{})", s.part, s.parts);
            }
        }
        let role_prefix = format!("{}: ", s.role);
        let text = r.text.strip_prefix(&role_prefix).unwrap_or(&r.text);
        let _ = write!(&mut b, "\n[r{i}] {text}");
        if s.part < s.parts
            && (i + 1 == rows.len()
                || rows[i + 1]
                    .span
                    .as_ref()
                    .map(|ns| ns.message != s.message)
                    .unwrap_or(true))
        {
            let _ = write!(&mut b, "\n(through part {}/{})", s.part, s.parts);
        }
        prev = Some(s);
    }
    b
}

pub(crate) fn turn_group_end(batches: &[Vec<PendingRecord>], start: usize) -> usize {
    let mut end = start + 1;
    while end < batches.len() {
        let prev = &batches[end - 1];
        let next = &batches[end];
        if prev.is_empty() || next.is_empty() || !same_turn(prev.last().unwrap(), &next[0]) {
            break;
        }
        end += 1;
    }
    end
}

pub(crate) fn join_turn(
    xs: &[Extraction],
    batches: &[Vec<PendingRecord>],
) -> (
    Extraction,
    Vec<PendingRecord>,
    Option<HashMap<String, usize>>,
) {
    if xs.len() == 1 {
        return (xs[0].clone(), batches[0].clone(), None);
    }
    let mut x = Extraction {
        state: empty_timeline_state(),
        result: ConsolidateResult::default(),
        reused: false,
        err: None,
    };
    let mut parts = HashMap::new();
    let mut records = Vec::new();
    for (i, a) in xs.iter().enumerate() {
        records.extend(batches[i].iter().cloned());
        x.state.batches += a.state.batches;
        x.state.failed += a.state.failed;
        x.result.drops.extend(a.result.drops.iter().cloned());
        let local = &a.state.memory;
        let mut ids = HashMap::new();
        for t in &local.threads {
            let key = x.state.memory.allocate_thread_id();
            ids.insert(t.id.clone(), key.clone());
            parts.insert(key.clone(), i);
            let mut nt = t.clone();
            nt.id = key;
            x.state.memory.threads.push(nt);
        }
        for ev in &local.events {
            let mut nev = ev.clone();
            nev.thread = ids.get(&ev.thread).cloned().unwrap_or_default();
            x.state.memory.events.push(nev);
        }
        for k in &local.fact_order {
            if !x.state.memory.facts.contains_key(k) {
                x.state.memory.fact_order.push(k.clone());
            }
            if let Some(vals) = local.facts.get(k) {
                let entry = x.state.memory.facts.entry(k.clone()).or_default();
                for v in vals {
                    let mut nv = v.clone();
                    nv.thread = ids.get(&v.thread).cloned().unwrap_or_default();
                    entry.push(nv);
                }
            }
        }
        for d in &local.directives {
            let mut nd = d.clone();
            nd.thread = ids.get(&d.thread).cloned().unwrap_or_default();
            x.state.memory.directives.push(nd);
        }
    }
    (x, records, Some(parts))
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
struct TurnKey {
    source: String,
    session: String,
    turn: String,
}

fn key_of(r: &PendingRecord) -> TurnKey {
    let Some(ref sp) = r.span else {
        return TurnKey::default();
    };
    TurnKey {
        source: r.source_id.clone(),
        session: sp.position.session.clone(),
        turn: sp.position.turn.clone(),
    }
}

pub(crate) fn group_turns(rows: &mut [PendingRecord]) {
    let mut groups: HashMap<TurnKey, Vec<PendingRecord>> = HashMap::new();
    for r in rows.iter() {
        let k = key_of(r);
        if !k.turn.is_empty() {
            groups.entry(k).or_default().push(r.clone());
        }
    }
    if groups.is_empty() {
        return;
    }
    let mut out = Vec::with_capacity(rows.len());
    for r in rows.iter() {
        let k = key_of(r);
        if k.turn.is_empty() {
            out.push(r.clone());
            continue;
        }
        if let Some(mut g) = groups.remove(&k) {
            g.sort_by(|a, b| {
                let sa = a.span.as_ref().unwrap();
                let sb = b.span.as_ref().unwrap();
                sa.position
                    .ordinal
                    .cmp(&sb.position.ordinal)
                    .then_with(|| sa.message.cmp(&sb.message))
                    .then_with(|| sa.start.cmp(&sb.start))
            });
            out.extend(g);
        }
    }
    rows.clone_from_slice(&out);
}

#[allow(dead_code)]
pub(crate) fn turn_support<'a>(
    events: &[Event],
    records: &'a HashMap<String, PendingRecord>,
    thread_of: &HashMap<String, String>,
) -> impl Fn(&[String]) -> String + 'a {
    let mut owner: HashMap<TurnKey, String> = HashMap::new();
    for e in events {
        for id in &e.records {
            let Some(rec) = records.get(id) else {
                continue;
            };
            let k = key_of(rec);
            if k.turn.is_empty() {
                continue;
            }
            let t = thread_of.get(&e.thread).cloned().unwrap_or_default();
            if let Some(prev) = owner.get(&k) {
                if prev != &t {
                    owner.insert(k, String::new());
                }
            } else {
                owner.insert(k, t);
            }
        }
    }
    move |ids: &[String]| -> String {
        let mut t = String::new();
        for id in ids {
            let k = records.get(id).map(key_of).unwrap_or_default();
            let candidate = owner.get(&k).map(|s| s.as_str()).unwrap_or("");
            if candidate.is_empty() || (!t.is_empty() && t != candidate) {
                return String::new();
            }
            t = candidate.to_string();
        }
        t
    }
}

pub(crate) fn turn_support_for_batch(
    batch: &TimelineMemory,
    pending: &[PendingRecord],
    thread_of: &HashMap<String, String>,
) -> impl Fn(&[String]) -> String {
    let mut record_turns: HashMap<String, TurnKey> = HashMap::new();
    let mut owner: HashMap<TurnKey, String> = HashMap::new();

    if !batch.events.is_empty() && (!batch.fact_order.is_empty() || !batch.directives.is_empty()) {
        let mut wanted_ids: HashSet<&str> = HashSet::new();
        for e in &batch.events {
            for id in &e.records {
                wanted_ids.insert(id.as_str());
            }
        }
        let mut has_queries = false;
        for key in &batch.fact_order {
            if let Some(vals) = batch.facts.get(key) {
                for v in vals {
                    for id in &v.records {
                        wanted_ids.insert(id.as_str());
                        has_queries = true;
                    }
                }
            }
        }
        for d in &batch.directives {
            for id in &d.records {
                wanted_ids.insert(id.as_str());
                has_queries = true;
            }
        }

        if has_queries && !wanted_ids.is_empty() {
            for r in pending {
                if !wanted_ids.contains(r.id.as_str()) {
                    continue;
                }
                if let Some(ref sp) = r.span {
                    if !sp.position.turn.is_empty() {
                        record_turns.insert(
                            r.id.clone(),
                            TurnKey {
                                source: r.source_id.clone(),
                                session: sp.position.session.clone(),
                                turn: sp.position.turn.clone(),
                            },
                        );
                        continue;
                    }
                }
                record_turns.remove(&r.id);
            }

            for e in &batch.events {
                for id in &e.records {
                    let Some(k) = record_turns.get(id) else {
                        continue;
                    };
                    let t = thread_of.get(&e.thread).cloned().unwrap_or_default();
                    if let Some(prev) = owner.get(k) {
                        if prev != &t {
                            owner.insert(k.clone(), String::new());
                        }
                    } else {
                        owner.insert(k.clone(), t);
                    }
                }
            }
        }
    }

    move |ids: &[String]| -> String {
        let mut t = String::new();
        for id in ids {
            let candidate = record_turns
                .get(id)
                .and_then(|k| owner.get(k))
                .map(|s| s.as_str())
                .unwrap_or("");
            if candidate.is_empty() || (!t.is_empty() && t != candidate) {
                return String::new();
            }
            t = candidate.to_string();
        }
        t
    }
}

pub(crate) fn standing_evidence(records: &[PendingRecord], quote: &str) -> bool {
    if quote.is_empty() {
        return false;
    }
    let mut rows: Vec<&PendingRecord> = records.iter().filter(|r| r.span.is_some()).collect();
    rows.sort_by(|a, b| {
        let sa = a.span.as_ref().unwrap();
        let sb = b.span.as_ref().unwrap();
        sa.message
            .cmp(&sb.message)
            .then_with(|| sa.start.cmp(&sb.start))
    });
    let mut text = String::new();
    let mut prev: Option<&MessageSpan> = None;
    for r in rows {
        let s = r.span.as_ref().unwrap();
        if s.role != "user" {
            continue;
        }
        if let Some(p) = prev {
            if p.message != s.message || p.end != s.start {
                if text.contains(quote) {
                    return true;
                }
                text.clear();
            }
        }
        let raw = r.text.strip_prefix("user: ").unwrap_or(&r.text);
        let take = raw.len().min(s.end.saturating_sub(s.start));
        let mut safe_end = take;
        while safe_end > 0 && !raw.is_char_boundary(safe_end) {
            safe_end -= 1;
        }
        text.push_str(&raw[..safe_end]);
        prev = Some(s);
    }
    text.contains(quote)
}
