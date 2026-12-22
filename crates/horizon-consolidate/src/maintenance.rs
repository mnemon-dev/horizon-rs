use horizon_store::{
    compare_event_at, remove_pending_in_place, source_document_identity, Directive, Event,
    FactValue, PendingRecord, StoreError, Thread, TimelineMemory, TimelineState,
};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};

/// Maintenance carries a grounded batch produced outside the standard model
/// fold. The engine alone allocates identities, timestamps and evidence edges.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Maintenance {
    #[serde(rename = "evidence", alias = "Evidence", default)]
    pub evidence: Vec<Witness>,
    #[serde(rename = "changes", alias = "Changes", default)]
    pub changes: Vec<Change>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Witness {
    #[serde(rename = "source", alias = "Source", default)]
    pub source: String,
    #[serde(rename = "document", alias = "Document", default)]
    pub document: String,
    #[serde(rename = "hash", alias = "Hash", default)]
    pub hash: String,
    #[serde(rename = "start", alias = "Start", default)]
    pub start: isize,
    #[serde(rename = "end", alias = "End", default)]
    pub end: isize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Change {
    #[serde(rename = "kind", alias = "Kind", default)]
    pub kind: String,
    #[serde(rename = "thread", alias = "Thread", default)]
    pub thread: String,
    #[serde(rename = "title", alias = "Title", default)]
    pub title: String,
    #[serde(rename = "key", alias = "Key", default)]
    pub key: String,
    #[serde(rename = "text", alias = "Text", default)]
    pub text: String,
    #[serde(rename = "evidence", alias = "Evidence", default)]
    pub evidence: Vec<isize>,
    #[serde(rename = "conflict", alias = "Conflict", default)]
    pub conflict: bool,
    #[serde(rename = "withdrawn", alias = "Withdrawn", default)]
    pub withdrawn: bool,
}

fn resolve_witness_indexed(
    w: &Witness,
    by_doc: &HashMap<(&str, &str), Vec<&PendingRecord>>,
) -> Result<Vec<PendingRecord>, StoreError> {
    if w.document.is_empty() || w.hash.len() != 64 || w.start < 0 || w.end <= w.start {
        return Err(StoreError::source_invalid());
    }
    let w_start = w.start as usize;
    let w_end = w.end as usize;
    let parent = source_document_identity(&w.source, &w.document);
    let Some(candidates) = by_doc.get(&(w.source.as_str(), parent.as_str())) else {
        return Err(StoreError::SourceConflict);
    };
    let mut rows = Vec::new();
    for &r in candidates {
        let Some(ref p) = r.span else {
            continue;
        };
        if p.sha256 != w.hash || p.start >= w_end || p.end <= w_start {
            continue;
        }
        rows.push(r.clone());
    }
    if rows.is_empty() {
        return Err(StoreError::SourceConflict);
    }
    rows.sort_by(|a, b| {
        a.span
            .as_ref()
            .unwrap()
            .start
            .cmp(&b.span.as_ref().unwrap().start)
    });
    let mut at = w_start;
    for r in &rows {
        let sp = r.span.as_ref().unwrap();
        if sp.start > at {
            return Err(StoreError::source_invalid());
        }
        at = at.max(sp.end);
    }
    if at < w_end {
        return Err(StoreError::source_invalid());
    }
    Ok(rows)
}

struct ManagedBatch {
    rows: Vec<Vec<PendingRecord>>,
    used: HashSet<String>,
    aliases: BTreeMap<String, String>,
    titles: HashMap<String, String>,
    used_witness: Vec<bool>,
}

impl ManagedBatch {
    fn support(&mut self, refs: &[isize]) -> Result<(Vec<String>, String), StoreError> {
        if refs.is_empty() || refs.len() > 64 {
            return Err(StoreError::source_invalid());
        }
        let mut ids = Vec::new();
        let mut seen_ids: HashSet<&str> = HashSet::with_capacity(refs.len() * 2);
        let mut date = String::new();
        for &i in refs {
            if i < 0 || (i as usize) >= self.rows.len() {
                return Err(StoreError::source_invalid());
            }
            let idx = i as usize;
            self.used_witness[idx] = true;
            for r in &self.rows[idx] {
                if seen_ids.insert(r.id.as_str()) {
                    ids.push(r.id.clone());
                }
                self.used.insert(r.id.clone());
                if r.explicit_event_at && compare_event_at(&r.event_at, &date) == Ordering::Greater {
                    date = r.event_at.clone();
                }
            }
        }
        Ok((ids, date))
    }

    fn add(&mut self, m: &mut TimelineMemory, c: &Change) -> Result<(), StoreError> {
        if c.thread.len() > 128
            || c.thread.is_empty()
            || c.title.len() > 512
            || c.key.len() > 512
            || c.text.len() > 4096
            || c.text.trim().is_empty()
        {
            return Err(StoreError::source_invalid());
        }
        let (ids, date) = self.support(&c.evidence)?;
        let t = if let Some(existing) = self.aliases.get(&c.thread) {
            existing.clone()
        } else {
            let allocated = if c.thread.starts_with("new:") {
                if c.title.trim().is_empty() || c.kind != "event" {
                    return Err(StoreError::source_invalid());
                }
                let tid = m.allocate_thread_id();
                m.threads.push(Thread {
                    origin_record: ids[0].clone(),
                    id: tid.clone(),
                    title: c.title.clone(),
                });
                tid
            } else {
                let Some(known_title) = self.titles.get(&c.thread) else {
                    return Err(StoreError::SourceConflict);
                };
                if known_title.is_empty() || known_title != &c.title {
                    return Err(StoreError::SourceConflict);
                }
                c.thread.clone()
            };
            self.aliases.insert(c.thread.clone(), allocated.clone());
            allocated
        };

        match c.kind.as_str() {
            "event" => {
                m.events.push(Event {
                    event_id: String::new(),
                    thread: t,
                    date,
                    text: c.text.clone(),
                    records: ids,
                    entities: Vec::new(),
                });
            }
            "fact" => {
                if c.key.trim().is_empty() {
                    return Err(StoreError::source_invalid());
                }
                if !m.facts.contains_key(&c.key) {
                    m.fact_order.push(c.key.clone());
                }
                let v = FactValue {
                    fact_id: String::new(),
                    value: c.text.clone(),
                    date,
                    records: ids,
                    conflict: c.conflict,
                    withdrawn: if c.withdrawn { Some(true) } else { None },
                    entities: Vec::new(),
                    thread: t,
                };
                m.facts.entry(c.key.clone()).or_default().push(v);
            }
            "directive" => {
                m.directives.push(Directive {
                    text: c.text.clone(),
                    date,
                    records: ids,
                    thread: t,
                });
            }
            _ => return Err(StoreError::source_invalid()),
        }
        Ok(())
    }
}

pub fn apply_maintenance(
    s: &mut TimelineState,
    pending: &[PendingRecord],
    plan: &Maintenance,
) -> Result<BTreeMap<String, String>, StoreError> {
    if plan.evidence.is_empty()
        || plan.evidence.len() > 128
        || plan.changes.is_empty()
        || plan.changes.len() > 128
    {
        return Err(StoreError::source_invalid());
    }
    let mut by_doc: HashMap<(&str, &str), Vec<&PendingRecord>> =
        HashMap::with_capacity(pending.len());
    for r in pending {
        if let Some(ref p) = r.span {
            by_doc
                .entry((r.source_id.as_str(), p.message.as_str()))
                .or_default()
                .push(r);
        }
    }
    let mut needed_threads: HashSet<&str> = HashSet::new();
    for c in &plan.changes {
        if !c.thread.is_empty() && !c.thread.starts_with("new:") {
            needed_threads.insert(c.thread.as_str());
        }
    }
    let mut titles = HashMap::with_capacity(needed_threads.len());
    if !needed_threads.is_empty() {
        for t in &s.memory.threads {
            if needed_threads.contains(t.id.as_str()) {
                titles.insert(t.id.clone(), t.title.clone());
                if titles.len() == needed_threads.len() {
                    break;
                }
            }
        }
    }
    let mut b = ManagedBatch {
        rows: Vec::with_capacity(plan.evidence.len()),
        used: HashSet::new(),
        aliases: BTreeMap::new(),
        titles,
        used_witness: vec![false; plan.evidence.len()],
    };
    for ref_w in &plan.evidence {
        let rows = resolve_witness_indexed(ref_w, &by_doc)?;
        b.rows.push(rows);
    }

    let orig_thread_seq = s.memory.thread_sequence;
    let orig_threads_len = s.memory.threads.len();
    let orig_events_len = s.memory.events.len();
    let orig_directives_len = s.memory.directives.len();
    let orig_fact_order_len = s.memory.fact_order.len();
    let mut orig_fact_lens: HashMap<String, Option<usize>> = HashMap::new();

    let apply_res: Result<(), StoreError> = (|| {
        for c in &plan.changes {
            if c.kind == "fact" && !c.key.trim().is_empty() {
                orig_fact_lens
                    .entry(c.key.clone())
                    .or_insert_with(|| s.memory.facts.get(&c.key).map(|v| v.len()));
            }
            b.add(&mut s.memory, c)?;
        }
        if b.used_witness.iter().any(|&u| !u) {
            return Err(StoreError::source_invalid());
        }
        Ok(())
    })();

    if let Err(err) = apply_res {
        s.memory.thread_sequence = orig_thread_seq;
        s.memory.threads.truncate(orig_threads_len);
        s.memory.events.truncate(orig_events_len);
        s.memory.directives.truncate(orig_directives_len);
        s.memory.fact_order.truncate(orig_fact_order_len);
        for (k, prev_len) in orig_fact_lens {
            match prev_len {
                Some(len) => {
                    if let Some(vec) = s.memory.facts.get_mut(&k) {
                        vec.truncate(len);
                    }
                }
                None => {
                    s.memory.facts.remove(&k);
                }
            }
        }
        return Err(err);
    }

    let batch: Vec<PendingRecord> = pending
        .iter()
        .filter(|p| b.used.contains(&p.id))
        .cloned()
        .collect();
    s.complete_source_batch(&batch, false);
    s.pending = remove_pending_in_place(&s.pending, &batch);
    s.order_by_evidence();
    s.batches += 1;
    Ok(b.aliases)
}
