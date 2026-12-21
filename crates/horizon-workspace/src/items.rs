use std::collections::HashSet;

use horizon_safety::js_len;
use horizon_store::IndexItem;
use horizon_view::ViewSearchItem;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::intel_bridge::{RetrieveView, ViewConfig};

pub type SearchItem = ViewSearchItem;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorResponse {
    pub error: String,
}

pub fn format_question(query: &str, options: &[String]) -> String {
    if options.is_empty() {
        return query.to_string();
    }
    format!("{query}\nOptions: {}", options.join(" | "))
}

pub fn scalar_text(raw: &[u8]) -> String {
    let trimmed = std::str::from_utf8(raw).unwrap_or("").trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let first = trimmed.as_bytes()[0];
    if first == b'"' {
        serde_json::from_str::<String>(trimmed).unwrap_or_default()
    } else if first == b'-' || first.is_ascii_digit() {
        trimmed.to_string()
    } else {
        String::new()
    }
}

pub fn evidence_text_units(text: &str, after_item: bool) -> usize {
    let mut units = js_len(text);
    if after_item {
        units += 2;
    }
    units
}

pub fn block_id(block: &IndexItem) -> String {
    let sum = Sha256::digest(block.text.as_bytes());
    format!("index:{}:{}", block.id, hex::encode(&sum[..8]))
}

pub fn search_items(v: &RetrieveView, top_k: usize, compact: bool) -> Vec<SearchItem> {
    if top_k == 0 {
        return Vec::new();
    }
    let mut items = Vec::new();
    let block_limit = if compact {
        v.index.len().min(top_k.saturating_sub(v.records.len()))
    } else {
        v.index.len()
    };
    for block in &v.index[..block_limit] {
        if items.len() == top_k {
            return items;
        }
        items.push(SearchItem {
            id: block_id(block),
            content: block.text.clone(),
            score: 0.0,
            created_at: String::new(),
        });
    }
    let room = top_k.saturating_sub(items.len());
    let records_filtered;
    let records = if v.records.len() > room {
        if let Some(rank_order) = &v.rank_order {
            let kept: HashSet<&str> = rank_order
                .iter()
                .take(room)
                .map(|s| s.as_str())
                .collect();
            records_filtered = v
                .records
                .iter()
                .filter(|r| kept.contains(r.reference.id.as_str()))
                .cloned()
                .collect::<Vec<_>>();
            records_filtered.as_slice()
        } else {
            v.records.as_slice()
        }
    } else {
        v.records.as_slice()
    };
    for record in records {
        if items.len() == top_k {
            break;
        }
        items.push(SearchItem {
            id: record.reference.id.clone(),
            content: record.text.clone(),
            score: record.score,
            created_at: record.date.clone(),
        });
    }
    items
}

pub fn limit_search_evidence(items: Vec<SearchItem>, config: Option<&ViewConfig>) -> Vec<SearchItem> {
    limit_search_evidence_for_max_chars(items, config, 0).0
}

pub fn limit_search_evidence_for_max_chars(
    items: Vec<SearchItem>,
    config: Option<&ViewConfig>,
    override_max_chars: usize,
) -> (Vec<SearchItem>, bool) {
    if items.is_empty() {
        return (items, false);
    }
    if override_max_chars == 0 {
        let Some(cfg) = config else {
            return (items, false);
        };
        if !cfg.compact {
            return (items, false);
        }
        let limit = cfg.character_limit();
        let mut used = 0usize;
        let mut kept = vec![false; items.len()];
        let mut cut = false;
        for index in [false, true] {
            for (i, item) in items.iter().enumerate() {
                if item.id.starts_with("index:") != index {
                    continue;
                }
                let units = evidence_text_units(&item.content, used > 0);
                if used + units <= limit {
                    kept[i] = true;
                    used += units;
                } else {
                    cut = true;
                }
            }
        }
        let out = items
            .into_iter()
            .enumerate()
            .filter_map(|(i, it)| if kept[i] { Some(it) } else { None })
            .collect();
        return (out, cut);
    }

    let limit = override_max_chars;
    let mut used = 0usize;
    let mut kept = vec![false; items.len()];
    let mut kept_count = 0usize;
    let mut cut = false;
    for index in [false, true] {
        for (i, item) in items.iter().enumerate() {
            if item.id.starts_with("index:") != index {
                continue;
            }
            let mut units = item.content.chars().count();
            if used > 0 {
                units += 2;
            }
            if used + units <= limit {
                kept[i] = true;
                used += units;
                kept_count += 1;
            } else {
                cut = true;
            }
        }
    }
    if kept_count == 0 {
        let mut chosen = 0usize;
        for (i, item) in items.iter().enumerate() {
            if !item.id.starts_with("index:") {
                chosen = i;
                break;
            }
        }
        kept[chosen] = true;
        cut = true;
    }
    let out: Vec<SearchItem> = items
        .into_iter()
        .enumerate()
        .filter_map(|(i, it)| if kept[i] { Some(it) } else { None })
        .collect();
    if out.len() == 1 && out[0].content.chars().count() > limit {
        cut = true;
    }
    (out, cut)
}

pub fn score_by_position(items: &mut [SearchItem]) {
    for (i, item) in items.iter_mut().enumerate() {
        item.score = 1.0 / ((i + 1) as f64);
    }
}
