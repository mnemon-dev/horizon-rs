use horizon_store::{FactValue, TimelineMemory};
use std::cmp::Ordering;

pub(crate) fn clone_memory(m: &TimelineMemory) -> TimelineMemory {
    m.clone()
}

pub(crate) fn normalize_memory(m: &TimelineMemory) -> TimelineMemory {
    clone_memory(m)
}

pub(crate) fn compare_dates(a: &str, b: &str) -> Ordering {
    if a.is_empty() && b.is_empty() {
        Ordering::Equal
    } else if a.is_empty() {
        Ordering::Greater
    } else if b.is_empty() {
        Ordering::Less
    } else {
        a.cmp(b)
    }
}

pub(crate) fn sort_and_dedup_memory(m: &TimelineMemory) -> TimelineMemory {
    let mut out = normalize_memory(m);
    out.events.sort_by(|a, b| compare_dates(&a.date, &b.date));
    for key in &out.fact_order {
        let vals = out.facts.get(key).cloned().unwrap_or_default();
        let mut deduped: Vec<FactValue> = Vec::with_capacity(vals.len());
        let mut has_distinct = false;
        let mut first_val = String::new();
        for v in vals {
            if first_val.is_empty() {
                first_val = v.value.clone();
            } else if v.value != first_val {
                has_distinct = true;
            }
            if let Some(existing) = deduped.iter_mut().find(|old| {
                old.value == v.value
                    && old.date == v.date
                    && old.withdrawal_target() == v.withdrawal_target()
                    && old.records == v.records
            }) {
                existing.conflict = existing.conflict || v.conflict;
                continue;
            }
            deduped.push(v);
        }
        if has_distinct {
            let any_conflict = deduped.iter().any(|v| v.conflict);
            if any_conflict && deduped.len() > 1 {
                for item in deduped.iter_mut().skip(1) {
                    item.conflict = true;
                }
            }
        }
        deduped.sort_by(|a, b| compare_dates(&a.date, &b.date));
        out.facts.insert(key.clone(), deduped);
    }
    out
}
