use crate::compose::clone_memory;
use crate::engine::{
    target_source_set, ConsolidateRequest, ConsolidateResult, ConsolidateTimings, Engine,
    ReadUnits,
};
use crate::interactions::{
    group_turns, interaction_batch, interaction_section, message_span, standing_evidence,
};
use crate::layered::FoldJob;
use crate::maintenance::{apply_maintenance, Maintenance};
use crate::role_reading::{trim_js_space, RoleReading, READ_EXCERPT, READ_FULL, READ_IGNORE};
use crate::{CallContext, ConsolidateError};
use chrono::NaiveDate;
use horizon_llm::{counted_error, Completer};
use horizon_safety::{is_js_space, js_len, js_slice};
use horizon_store::{
    compare_event_at, empty_timeline_state, js_log, memory_size, normalize_fact_value_chain,
    pending_for_targets, source_batch_ready, source_document_identity, valid_source_id, Directive,
    Event, FactValue, GetRequest, Head, PendingRecord, RecordValue, Scope, Thread, TimelineMemory,
    TimelineState,
};
use regex::Regex;
use serde_json::{Map as JsonMap, Value};
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant, UNIX_EPOCH};

pub(crate) const TIMELINE_MAX_TOKENS: usize = 8192;
pub(crate) const DROP_ERRORS: usize = 3;
pub(crate) const DROP_AFTER: Duration = Duration::from_secs(10 * 60);

static AUTHOR_SESSION_HEADING: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^Conversation #([0-9]+) on ([0-9]{4}/[0-9]{2}/[0-9]{2})[^\n]*\n?").unwrap()
});
static SESSION_HEADING: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^Conversation ([^\t\n\f\r ]+) on ([0-9]{4}/[0-9]{2}/[0-9]{2})[^\n]*\n?").unwrap()
});
static LEXICAL_LATIN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[a-z0-9]+(?:[-_:][a-z0-9]+)*").unwrap());
static LEXICAL_HAN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\p{Han}+").unwrap());
static BATCH_REF: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^r?([0-9]+)$").unwrap());

#[derive(Debug, Clone)]
pub(crate) struct LineOwner {
    pub role: String,
    pub offset: usize,
}

pub(crate) fn chunk_lines(data: &BTreeMap<String, Value>) -> Option<Vec<LineOwner>> {
    let raw = data.get("lines")?.as_array()?;
    if raw.is_empty() {
        return None;
    }
    let mut owners = Vec::with_capacity(raw.len());
    for item in raw {
        let entry = item.as_object()?;
        let role = entry.get("role")?.as_str()?.to_string();
        let offset_f = entry.get("offset")?.as_f64()?;
        if offset_f < 0.0 {
            return None;
        }
        owners.push(LineOwner {
            role,
            offset: offset_f as usize,
        });
    }
    Some(owners)
}

pub(crate) fn readable(
    reading: &RoleReading,
    title: &str,
    content: &str,
    data: &BTreeMap<String, Value>,
    mut tally: Option<&mut BTreeMap<String, ReadUnits>>,
) -> Option<(String, String)> {
    if data.get("format").and_then(|v| v.as_str()) == Some("text-v1") {
        if let Some(raw_role) = data.get("role").and_then(|v| v.as_str()) {
            let role = raw_role.trim();
            if !role.is_empty() {
                if content.trim().is_empty() {
                    return None;
                }
                let units = js_len(content);
                let mut read = 0usize;
                let mut out = String::new();
                let start_byte = data.get("start").and_then(|v| v.as_f64()).unwrap_or(0.0);
                match reading.mode_of(role) {
                    READ_IGNORE => {}
                    READ_EXCERPT => {
                        if start_byte == 0.0 {
                            read = units.min(reading.excerpt);
                            let line = if units > reading.excerpt {
                                format!("{} …", js_slice(content, 0, reading.excerpt))
                            } else {
                                content.to_string()
                            };
                            out = format!("{role}: {line}");
                        }
                    }
                    _ => {
                        read = units;
                        out = format!("{role}: {content}");
                    }
                }
                if let Some(ref mut t) = tally {
                    let bucket = reading.bucket(role);
                    let counted = t.entry(bucket).or_default();
                    counted.read += read;
                    counted.skipped += units.saturating_sub(read);
                }
                if out.is_empty() {
                    return None;
                }
                return Some((js_slice(title, 0, 40).to_string(), out));
            }
        }
        if content.trim().is_empty() {
            return None;
        }
        return Some((js_slice(title, 0, 40).to_string(), content.to_string()));
    }

    if let Some(owners) = chunk_lines(data) {
        if let Some((heading, rest)) = content.split_once('\n') {
            let lines: Vec<&str> = rest.split('\n').collect();
            if lines.len() == owners.len() {
                let body = read_lines(reading, &lines, &owners, tally)?;
                return Some((chunk_header(heading), body));
            }
        }
    }

    let mut trimmed_content: std::borrow::Cow<'_, str> = std::borrow::Cow::Borrowed(content);
    let lines: Vec<&str> = content.split('\n').collect();
    if let Some(&last) = lines.last() {
        if is_data_line(last) {
            trimmed_content = std::borrow::Cow::Owned(lines[..lines.len() - 1].join("\n"));
        }
    }

    let session_caps = AUTHOR_SESSION_HEADING
        .captures(&trimmed_content)
        .or_else(|| SESSION_HEADING.captures(&trimmed_content));
    let Some(caps) = session_caps else {
        if trim_js_space(&trimmed_content).is_empty() {
            return None;
        }
        return Some((
            js_slice(title, 0, 40).to_string(),
            js_slice(&trimmed_content, 0, 2000).to_string(),
        ));
    };
    let m0 = caps.get(0).unwrap();
    let header = format!("{} (session {})", &caps[2], &caps[1]);
    let body = &trimmed_content[m0.end()..];
    if trim_js_space(body).is_empty() {
        return None;
    }
    Some((header, body.to_string()))
}

fn read_lines(
    reading: &RoleReading,
    lines: &[&str],
    owners: &[LineOwner],
    mut tally: Option<&mut BTreeMap<String, ReadUnits>>,
) -> Option<String> {
    let mut kept = Vec::new();
    for (i, &raw_line) in lines.iter().enumerate() {
        let owner = &owners[i];
        let units = js_len(raw_line);
        let mut read = 0usize;
        match reading.mode_of(&owner.role) {
            READ_FULL => {
                kept.push(raw_line.to_string());
                read = units;
            }
            READ_EXCERPT => {
                let room = reading.excerpt as isize - owner.offset as isize;
                if room > 0 {
                    let room_u = room as usize;
                    let role_prefix = format!("{}: ", owner.role);
                    let (prefix, line_part) =
                        if owner.offset == 0 && raw_line.starts_with(&role_prefix) {
                            (role_prefix.as_str(), &raw_line[role_prefix.len()..])
                        } else {
                            ("", raw_line)
                        };
                    let line_len = js_len(line_part);
                    read = js_len(prefix) + line_len.min(room_u);
                    let formatted = if line_len > room_u {
                        format!("{}{} …", prefix, js_slice(line_part, 0, room_u))
                    } else {
                        format!("{}{}", prefix, line_part)
                    };
                    kept.push(formatted);
                }
            }
            _ => {}
        }
        if let Some(ref mut t) = tally {
            let bucket = reading.bucket(&owner.role);
            let counted = t.entry(bucket).or_default();
            counted.read += read;
            counted.skipped += units.saturating_sub(read);
        }
    }
    if kept.is_empty() {
        None
    } else {
        Some(kept.join("\n"))
    }
}

fn chunk_header(heading: &str) -> String {
    let with_nl = format!("{heading}\n");
    if let Some(caps) = SESSION_HEADING.captures(&with_nl) {
        return format!("{} (session {})", &caps[2], &caps[1]);
    }
    heading.strip_suffix(':').unwrap_or(heading).to_string()
}

fn is_data_line(line: &str) -> bool {
    let t = trim_js_space(line);
    t.len() >= 2
        && t.starts_with('{')
        && t.ends_with('}')
        && !t.contains(['\r', '\n', '\u{2028}', '\u{2029}'])
}

pub(crate) fn next_batch(
    pending: &[PendingRecord],
    chars: usize,
    flush: bool,
) -> Option<Vec<PendingRecord>> {
    if !pending.is_empty() && pending[0].span.is_some() {
        return interaction_batch(pending, chars, flush);
    }
    let mut size = 0usize;
    for (i, record) in pending.iter().enumerate() {
        if i > 0 && (record.batch_start || record.span.is_some()) {
            return Some(pending[..i].to_vec());
        }
        size += js_len(&record.text);
        if size >= chars {
            return Some(pending[..=i].to_vec());
        }
    }
    if flush && !pending.is_empty() {
        Some(pending.to_vec())
    } else {
        None
    }
}

pub(crate) fn batch_section(heading: &str, batch: &[PendingRecord]) -> String {
    if !batch.is_empty() && batch[0].span.is_some() {
        return interaction_section(heading, batch);
    }
    let shown: Vec<String> = batch
        .iter()
        .enumerate()
        .map(|(i, record)| {
            let header = format_pending_record_header(record);
            format!("[r{i}] {header}\n{}", record.text)
        })
        .collect();
    format!("{heading}\n\n{}", shown.join("\n\n"))
}

pub(crate) fn format_pending_record_header(record: &PendingRecord) -> String {
    let header = record.header.trim();
    if !record.explicit_event_at {
        return header.to_string();
    }
    let ev_at = record.event_at.trim();
    if ev_at.is_empty() {
        return header.to_string();
    }
    let date_iso = canonical_date_prefix(ev_at);
    let date_slash = date_iso.replace('-', "/");
    if header.is_empty() {
        return ev_at.to_string();
    }
    if !date_iso.is_empty() && (header.contains(&date_iso) || header.contains(&date_slash)) {
        return header.to_string();
    }
    format!("{header} | {ev_at}")
}

pub(crate) fn canonical_date_prefix(raw: &str) -> String {
    let s = raw.trim().as_bytes();
    if s.len() < 10 {
        return String::new();
    }
    let prefix = &s[..10];
    if !prefix.iter().all(|b| b.is_ascii()) {
        return String::new();
    }
    let head = std::str::from_utf8(prefix).unwrap().replace('/', "-");
    let hb = head.as_bytes();
    if hb[4] != b'-'
        || hb[7] != b'-'
        || !hb[..4].iter().all(|b| b.is_ascii_digit())
        || !hb[5..7].iter().all(|b| b.is_ascii_digit())
        || !hb[8..10].iter().all(|b| b.is_ascii_digit())
    {
        return String::new();
    }
    if &head[..4] == "0000" || NaiveDate::parse_from_str(&head, "%Y-%m-%d").is_err() {
        return String::new();
    }
    head
}

fn date_explicitly_mentioned_in_records(
    raw_date: &str,
    norm_date: &str,
    cited: &[PendingRecord],
) -> bool {
    if norm_date.is_empty() {
        return false;
    }
    let slash_date = norm_date.replace('-', "/");
    let year = &norm_date[..4];
    let month = norm_date[5..7].trim_start_matches('0');
    let day = norm_date[8..10].trim_start_matches('0');
    let zh_date = format!("{year}年{month}月{day}日");
    let zh_date_pad = format!("{}年{}月{}日", year, &norm_date[5..7], &norm_date[8..10]);
    let raw_trim = raw_date.trim();
    for rec in cited {
        let txt = &rec.text;
        if txt.contains(norm_date)
            || txt.contains(&slash_date)
            || txt.contains(&zh_date)
            || txt.contains(&zh_date_pad)
            || (!raw_trim.is_empty() && raw_trim.len() >= 8 && txt.contains(raw_trim))
        {
            return true;
        }
    }
    false
}

pub(crate) fn ground_extracted_date(raw_date: &str, cited: &[PendingRecord]) -> String {
    let mut origin_dates = HashSet::new();
    let mut best_origin = String::new();
    for rec in cited {
        if !rec.explicit_event_at {
            continue;
        }
        let d = canonical_date_prefix(&rec.event_at);
        if !d.is_empty() {
            if d > best_origin {
                best_origin = d.clone();
            }
            origin_dates.insert(d);
        }
    }
    let norm_raw = canonical_date_prefix(raw_date);
    if best_origin.is_empty() {
        if !norm_raw.is_empty() {
            for rec in cited {
                if canonical_date_prefix(&rec.header) == norm_raw {
                    return raw_date.trim()[..10].to_string();
                }
            }
        }
        if date_explicitly_mentioned_in_records(raw_date, &norm_raw, cited) {
            return norm_raw;
        }
        return String::new();
    }
    if norm_raw.is_empty() {
        return best_origin;
    }
    if origin_dates.contains(&norm_raw) {
        return norm_raw;
    }
    if date_explicitly_mentioned_in_records(raw_date, &norm_raw, cited) {
        return norm_raw;
    }
    best_origin
}

fn is_surrogate(u: u16) -> bool {
    (0xD800..=0xDFFF).contains(&u)
}

/// LexicalTokens tokenizes text as the reference LexicalIndex does.
pub fn lexical_tokens(text: &str) -> Vec<String> {
    let lowered = text.replace('\u{0130}', "i\u{0307}").to_lowercase();
    let mut out: Vec<String> = LEXICAL_LATIN
        .find_iter(&lowered)
        .map(|m| m.as_str().to_string())
        .collect();
    for m in LEXICAL_HAN.find_iter(text) {
        let run = m.as_str();
        let units: Vec<u16> = run.encode_utf16().collect();
        if units.len() == 1 {
            out.push(run.to_string());
        }
        for i in 0..units.len().saturating_sub(1) {
            let p0 = units[i];
            let p1 = units[i + 1];
            if is_surrogate(p0) != is_surrogate(p1)
                || (is_surrogate(p0) && (p0 >= 0xDC00 || p1 < 0xDC00))
            {
                out.push(format!("\x00{:04x}{:04x}", p0, p1));
            } else {
                out.push(String::from_utf16_lossy(&[p0, p1]));
            }
        }
    }
    out
}

#[inline]
fn cmp_usize_lexical(mut a: usize, mut b: usize) -> std::cmp::Ordering {
    if a == b {
        return std::cmp::Ordering::Equal;
    }
    let mut buf_a = [0u8; 20];
    let mut buf_b = [0u8; 20];
    let mut ia = 20;
    let mut ib = 20;
    if a == 0 {
        ia -= 1;
        buf_a[ia] = b'0';
    } else {
        while a > 0 {
            ia -= 1;
            buf_a[ia] = b'0' + (a % 10) as u8;
            a /= 10;
        }
    }
    if b == 0 {
        ib -= 1;
        buf_b[ib] = b'0';
    } else {
        while b > 0 {
            ib -= 1;
            buf_b[ib] = b'0' + (b % 10) as u8;
            b /= 10;
        }
    }
    buf_a[ia..].cmp(&buf_b[ib..])
}

/// BM25Top ranks texts against query using JS-rounded BM25.
pub fn bm25_top(texts: &[String], query: &str, limit: usize) -> Vec<usize> {
    if texts.is_empty() || limit == 0 {
        return Vec::new();
    }
    let mut terms = Vec::new();
    let mut term_idx: HashMap<String, usize> = HashMap::new();
    for token in lexical_tokens(query) {
        if !term_idx.contains_key(&token) {
            let idx = terms.len();
            term_idx.insert(token.clone(), idx);
            terms.push(token);
        }
    }
    if terms.is_empty() {
        return Vec::new();
    }

    let mut term_postings: Vec<Vec<(u32, u32)>> = vec![Vec::new(); terms.len()];
    let mut doc_lengths: Vec<u32> = Vec::with_capacity(texts.len());
    let mut total = 0usize;
    let mut local_tf: Vec<(usize, u32)> = Vec::with_capacity(terms.len());

    for (doc_i, text) in texts.iter().enumerate() {
        let tokens = lexical_tokens(text);
        let length = tokens.len();
        total += length;
        doc_lengths.push(length as u32);
        local_tf.clear();
        for token in tokens {
            if let Some(&t_idx) = term_idx.get(&token) {
                if let Some(entry) = local_tf.iter_mut().find(|(ti, _)| *ti == t_idx) {
                    entry.1 += 1;
                } else {
                    local_tf.push((t_idx, 1));
                }
            }
        }
        for &(t_idx, tf) in &local_tf {
            term_postings[t_idx].push((doc_i as u32, tf));
        }
    }

    if total == 0 {
        return Vec::new();
    }
    let n = texts.len() as f64;
    let average = (total as f64) / n;
    let mut hits: Vec<(usize, f64)> = Vec::new();
    let mut hit_pos: HashMap<u32, usize> = HashMap::new();

    for plist in &term_postings {
        if plist.is_empty() {
            continue;
        }
        let count = plist.len() as f64;
        let idf = js_log(1.0 + (n - count + 0.5) / (count + 0.5));
        for &(doc_u32, tf_u32) in plist {
            let doc_idx = doc_u32 as usize;
            let tf = tf_u32 as f64;
            let scaled = 1.2 * (0.25 + 0.75 * (doc_lengths[doc_idx] as f64) / average);
            let delta = (1.0 * idf) * (tf * 2.2) / (tf + scaled);
            if let Some(&pos) = hit_pos.get(&doc_u32) {
                hits[pos].1 += delta;
            } else {
                let mut score = 0.0f64;
                score += delta;
                let pos = hits.len();
                hit_pos.insert(doc_u32, pos);
                hits.push((doc_idx, score));
            }
        }
    }

    hits.retain(|h| h.1 > 0.0);
    let cmp_hit = |a: &(usize, f64), b: &(usize, f64)| {
        if a.1 != b.1 {
            b.1.total_cmp(&a.1)
        } else {
            cmp_usize_lexical(a.0, b.0)
        }
    };
    if hits.len() > limit {
        hits.select_nth_unstable_by(limit - 1, cmp_hit);
        hits.truncate(limit);
    }
    hits.sort_by(cmp_hit);
    hits.into_iter().map(|h| h.0).collect()
}

#[derive(Debug, Clone)]
pub struct BM25Index {
    doc_scaled: Vec<f64>,
    postings: HashMap<String, Vec<(u32, u32)>>,
}

impl BM25Index {
    pub fn new(texts: &[String]) -> Self {
        let mut doc_lengths = Vec::with_capacity(texts.len());
        let mut postings: HashMap<String, Vec<(u32, u32)>> = HashMap::new();
        let mut total = 0usize;
        let mut tf: HashMap<String, u32> = HashMap::new();
        for (doc_i, text) in texts.iter().enumerate() {
            let tokens = lexical_tokens(text);
            let length = tokens.len();
            total += length;
            doc_lengths.push(length);
            tf.clear();
            for token in tokens {
                *tf.entry(token).or_insert(0) += 1;
            }
            let doc_u32 = doc_i as u32;
            for (token, count) in tf.drain() {
                postings.entry(token).or_default().push((doc_u32, count));
            }
        }
        let average = if doc_lengths.is_empty() {
            0.0
        } else {
            (total as f64) / (doc_lengths.len() as f64)
        };
        let doc_scaled = if average == 0.0 {
            vec![0.0; doc_lengths.len()]
        } else {
            doc_lengths
                .into_iter()
                .map(|len| 1.2 * (0.25 + 0.75 * (len as f64) / average))
                .collect()
        };
        Self {
            doc_scaled,
            postings,
        }
    }

    pub fn top(&self, query: &str, limit: usize) -> Vec<usize> {
        if self.doc_scaled.is_empty() || limit == 0 || self.postings.is_empty() {
            return Vec::new();
        }
        let mut terms = Vec::new();
        let mut seen = HashSet::new();
        for token in lexical_tokens(query) {
            if seen.insert(token.clone()) {
                terms.push(token);
            }
        }
        if terms.is_empty() {
            return Vec::new();
        }
        let n = self.doc_scaled.len() as f64;
        let mut hits: Vec<(usize, f64)> = Vec::new();
        let mut hit_pos: HashMap<u32, usize> = HashMap::new();
        for token in &terms {
            let Some(plist) = self.postings.get(token) else {
                continue;
            };
            let count = plist.len() as f64;
            let idf = js_log(1.0 + (n - count + 0.5) / (count + 0.5));
            for &(doc_u32, tf_u32) in plist {
                let doc_idx = doc_u32 as usize;
                let tf = tf_u32 as f64;
                let scaled = self.doc_scaled[doc_idx];
                let delta = (1.0 * idf) * (tf * 2.2) / (tf + scaled);
                if let Some(&pos) = hit_pos.get(&doc_u32) {
                    hits[pos].1 += delta;
                } else {
                    let mut score = 0.0f64;
                    score += delta;
                    let pos = hits.len();
                    hit_pos.insert(doc_u32, pos);
                    hits.push((doc_idx, score));
                }
            }
        }
        hits.retain(|h| h.1 > 0.0);
        let cmp_hit = |a: &(usize, f64), b: &(usize, f64)| {
            if a.1 != b.1 {
                b.1.total_cmp(&a.1)
            } else {
                cmp_usize_lexical(a.0, b.0)
            }
        };
        if hits.len() > limit {
            hits.select_nth_unstable_by(limit - 1, cmp_hit);
            hits.truncate(limit);
        }
        hits.sort_by(cmp_hit);
        hits.into_iter().map(|h| h.0).collect()
    }
}

/// ParseTimelineReply extracts the outer JSON object from a model completion reply.
pub fn parse_timeline_reply(text: &str) -> Option<JsonMap<String, Value>> {
    let start = text.find('{')?;
    let end = text.rfind('}')?;
    if end <= start {
        return None;
    }
    serde_json::from_str::<JsonMap<String, Value>>(&text[start..=end]).ok()
}

fn json_text(val: Option<&Value>) -> String {
    match val.and_then(|v| v.as_str()) {
        Some(s) => trim_js_space(s).to_string(),
        None => String::new(),
    }
}

pub(crate) fn js_string(val: &Value) -> String {
    fn fmt_val(v: &Value, in_array: bool) -> String {
        match v {
            Value::String(s) => s.clone(),
            Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    return i.to_string();
                }
                if let Some(u) = n.as_u64() {
                    return u.to_string();
                }
                let f = n.as_f64().unwrap_or(0.0);
                if f == 0.0 {
                    "0".to_string()
                } else if f > -1e21 && f < 1e21 && f == f.trunc() {
                    format!("{f:.0}")
                } else {
                    format!("{f}")
                }
            }
            Value::Bool(b) => b.to_string(),
            Value::Null => {
                if in_array {
                    String::new()
                } else {
                    "null".to_string()
                }
            }
            Value::Array(arr) => arr
                .iter()
                .map(|item| fmt_val(item, true))
                .collect::<Vec<_>>()
                .join(","),
            Value::Object(_) => "[object Object]".to_string(),
        }
    }
    fmt_val(val, false)
}

pub(crate) fn same_directive(a: &Directive, b: &Directive) -> bool {
    if a.text != b.text || a.date != b.date {
        return false;
    }
    fn norm_refs(ids: &[String]) -> Vec<String> {
        let mut c = ids.to_vec();
        c.sort();
        c.dedup();
        c
    }
    norm_refs(&a.records) == norm_refs(&b.records)
}

pub(crate) fn apply_reply_with(
    m: &mut TimelineMemory,
    batch: &[PendingRecord],
    reply: &str,
    entities: bool,
    untitled: &str,
) -> Result<(), ConsolidateError> {
    let Some(value) = parse_timeline_reply(reply) else {
        return Err(ConsolidateError::InvalidReply(
            "consolidation reply holds no JSON object".to_string(),
        ));
    };

    let ref_indices = |raw: Option<&Value>| -> (Vec<String>, Vec<PendingRecord>, usize) {
        let Some(list) = raw.and_then(|v| v.as_array()) else {
            return (Vec::new(), Vec::new(), 0);
        };
        let mut out_ids = Vec::new();
        let mut out_recs = Vec::new();
        for item in list {
            let s = js_string(item);
            let trimmed = s.trim_matches(is_js_space);
            if let Some(caps) = BATCH_REF.captures(trimmed) {
                if let Ok(idx) = caps[1].parse::<usize>() {
                    if idx < batch.len() {
                        out_ids.push(batch[idx].id.clone());
                        out_recs.push(batch[idx].clone());
                    }
                }
            }
        }
        (out_ids, out_recs, list.len())
    };

    let names = |raw: Option<&Value>| -> Vec<String> {
        if !entities {
            return Vec::new();
        }
        let Some(list) = raw.and_then(|v| v.as_array()) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for item in list {
            let name = json_text(Some(item));
            if !name.is_empty() && !out.contains(&name) {
                out.push(name);
            }
        }
        out
    };

    if let Some(events) = value.get("events").and_then(|v| v.as_array()) {
        for raw in events {
            let Some(ev) = raw.as_object() else {
                continue;
            };
            let said = json_text(ev.get("text"));
            if said.is_empty() {
                continue;
            }
            let label = json_text(ev.get("thread"));
            let (ev_ids, ev_recs, raw_len) = ref_indices(ev.get("records"));
            if ev_ids.is_empty() || ev_ids.len() != raw_len {
                continue;
            }
            let at = if let Some(pos) = m.threads.iter().position(|t| t.id == label) {
                pos
            } else {
                let mut title = label.as_str();
                if title.len() >= 4 && title.as_bytes()[..4].eq_ignore_ascii_case(b"new:") {
                    title = &title[4..];
                }
                let trimmed = trim_js_space(title);
                let final_title = if trimmed.is_empty() {
                    untitled
                } else {
                    trimmed
                };
                let final_title_lower = final_title.to_lowercase();
                let existing = m
                    .threads
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, t)| t.title.to_lowercase() == final_title_lower)
                    .map(|(i, _)| i);
                match existing {
                    Some(i) => i,
                    None => {
                        let new_id = m.allocate_thread_id();
                        m.threads.push(Thread {
                            origin_record: String::new(),
                            id: new_id,
                            title: final_title.to_string(),
                        });
                        m.threads.len() - 1
                    }
                }
            };
            let ev_date = ground_extracted_date(&json_text(ev.get("date")), &ev_recs);
            m.events.push(Event {
                event_id: String::new(),
                thread: m.threads[at].id.clone(),
                date: ev_date,
                text: said,
                records: ev_ids,
                entities: names(ev.get("entities")),
            });
        }
    }

    if let Some(facts) = value.get("facts").and_then(|v| v.as_array()) {
        for raw in facts {
            let Some(f) = raw.as_object() else {
                continue;
            };
            let key = json_text(f.get("key")).to_lowercase();
            let said = json_text(f.get("value"));
            if key.is_empty() || said.is_empty() {
                continue;
            }
            let conflict = f
                .get("conflict")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let (f_ids, f_recs, raw_len) = ref_indices(f.get("records"));
            let withdrawn = match f.get("withdrawn") {
                None | Some(Value::Null) => false,
                Some(Value::Bool(b)) => *b,
                Some(_) => continue,
            };
            if f_ids.is_empty() || f_ids.len() != raw_len || (withdrawn && conflict) {
                continue;
            }
            if !m.facts.contains_key(&key) {
                m.fact_order.push(key.clone());
            }
            let next = FactValue {
                fact_id: String::new(),
                value: said,
                date: ground_extracted_date(&json_text(f.get("date")), &f_recs),
                records: f_ids,
                conflict,
                withdrawn: Some(withdrawn),
                entities: names(f.get("entities")),
                thread: String::new(),
            };
            let mut chain = m.facts.remove(&key).unwrap_or_default();
            chain.push(next);
            m.facts.insert(key, normalize_fact_value_chain(&chain));
        }
    }

    if let Some(directives) = value.get("directives").and_then(|v| v.as_array()) {
        for raw in directives {
            let Some(d) = raw.as_object() else {
                continue;
            };
            let said = json_text(d.get("text"));
            if said.is_empty() {
                continue;
            }
            let (d_ids, d_recs, raw_len) = ref_indices(d.get("records"));
            if !batch.is_empty()
                && batch[0].span.is_some()
                && (d_ids.len() != raw_len
                    || !standing_evidence(&d_recs, &json_text(d.get("standingQuote"))))
            {
                continue;
            }
            let d_date = ground_extracted_date(&json_text(d.get("date")), &d_recs);
            let next = Directive {
                text: said,
                date: d_date,
                records: d_ids,
                thread: String::new(),
            };
            if !m.directives.iter().any(|old| same_directive(old, &next)) {
                m.directives.push(next);
            }
        }
    }

    Ok(())
}

pub(crate) struct FoldSpec {
    pub system: String,
    pub prompt: Arc<dyn Fn(&TimelineMemory, &[PendingRecord]) -> String + Send + Sync>,
    pub entities: bool,
    pub untitled: String,
}

impl Clone for FoldSpec {
    fn clone(&self) -> Self {
        Self {
            system: self.system.clone(),
            prompt: self.prompt.clone(),
            entities: self.entities,
            untitled: self.untitled.clone(),
        }
    }
}

impl Engine {
    pub(crate) fn consolidate_layered_outcome(
        &self,
        ctx: &CallContext,
        req: ConsolidateRequest,
    ) -> (ConsolidateResult, Option<ConsolidateError>) {
        let mut partial = ConsolidateResult::default();
        match self.consolidate_layered_inner(ctx, req, &mut partial) {
            Ok(()) => (partial, None),
            Err(err) => (partial, Some(err)),
        }
    }

    pub fn consolidate_managed_with_commit<F>(
        &self,
        ctx: &CallContext,
        req: ConsolidateRequest,
        commit: F,
    ) -> Result<ConsolidateResult, ConsolidateError>
    where
        F: FnOnce(&ConsolidateResult, &str, TimelineState) -> Result<(), horizon_store::StoreError>,
    {
        let mut partial = ConsolidateResult::default();
        self.consolidate_layered_inner_with_commit(ctx, req, &mut partial, Some(commit))?;
        Ok(partial)
    }

    fn consolidate_layered_inner(
        &self,
        ctx: &CallContext,
        req: ConsolidateRequest,
        result: &mut ConsolidateResult,
    ) -> Result<(), ConsolidateError> {
        self.consolidate_layered_inner_with_commit::<
            fn(&ConsolidateResult, &str, TimelineState) -> Result<(), horizon_store::StoreError>,
        >(ctx, req, result, None)
    }

    fn consolidate_layered_inner_with_commit<F>(
        &self,
        ctx: &CallContext,
        mut req: ConsolidateRequest,
        result: &mut ConsolidateResult,
        custom_managed_commit: Option<F>,
    ) -> Result<(), ConsolidateError>
    where
        F: FnOnce(&ConsolidateResult, &str, TimelineState) -> Result<(), horizon_store::StoreError>,
    {
        let total_start = Instant::now();
        let mut timings = ConsolidateTimings::default();
        let settings = self.config.as_ref().ok_or_else(|| {
            ConsolidateError::Config("consolidation requires mode \"layered\"".to_string())
        })?;
        let model = self
            .models
            .consolidator
            .clone()
            .or_else(|| self.models.planner.clone());
        let (Some(ref store), Some(ref overlay)) = (&self.store, &self.overlay) else {
            return Err(ConsolidateError::Config(
                "timelines consolidation requires an overlay store and a completion model"
                    .to_string(),
            ));
        };
        if model.is_none() && req.managed.is_none() {
            return Err(ConsolidateError::Config(
                "timelines consolidation requires an overlay store and a completion model"
                    .to_string(),
            ));
        }
        if store.read_only() || overlay.read_only() {
            return Err(ConsolidateError::Config(
                "consolidation is unavailable with readonly storage".to_string(),
            ));
        }
        if self.models.judge.is_none()
            && req.managed.is_none()
            && !req.allow_conservative_on_link_outage
        {
            return Err(ConsolidateError::Config(
                "layered consolidation requires a decision model".to_string(),
            ));
        }
        if req.max_batches == 0 {
            req.max_batches = settings.max_batches;
        }
        if !(1..=64).contains(&req.max_batches) {
            return Err(ConsolidateError::Config(
                "maxBatches must be 1–64".to_string(),
            ));
        }
        let target_set = target_source_set(&req.target_source_ids)?;
        let _guard = self.lock_timelines(ctx, &req.scope)?;
        let load_start = Instant::now();
        let (mut state, mut token) = match overlay.load_timelines(req.scope.clone()) {
            Ok((st, tok)) => {
                if req.reset {
                    (empty_timeline_state(), tok)
                } else {
                    (st, tok)
                }
            }
            Err(err) => {
                if req.reset {
                    let tok = overlay
                        .load_timeline_token(req.scope.clone())
                        .unwrap_or_default();
                    (empty_timeline_state(), tok)
                } else {
                    return Err(err.into());
                }
            }
        };
        state.mode = settings.mode.clone();
        if !state.source_processed.is_empty() || source_batch_ready(&state.pending) {
            store.reconcile_source_memory(req.scope.clone(), &mut state)?;
        }
        timings.load_ms = load_start.elapsed().as_micros() as f64 / 1000.0;

        let read_start = Instant::now();
        let reading = self.role_reading();
        let mut tally = BTreeMap::new();
        if let Some(ref plan) = req.managed {
            let (revision, visited, total_fresh, selected_pending) = self.read_managed_records(
                ctx,
                &req.scope,
                &mut state,
                &reading,
                Some(&mut tally),
                &target_set,
                plan,
            )?;
            timings.read_records_ms = read_start.elapsed().as_micros() as f64 / 1000.0;

            *result = ConsolidateResult {
                revision,
                visited,
                timings: Some(timings),
                ..ConsolidateResult::default()
            };
            if !tally.is_empty() {
                result.reading = tally;
            }
            let before = memory_size(&state.memory) as isize;
            let mut wanted_doc_keys: HashSet<(&str, String)> =
                HashSet::with_capacity(plan.evidence.len());
            for w in &plan.evidence {
                if !w.source.is_empty() && !w.document.is_empty() {
                    wanted_doc_keys.insert((
                        w.source.as_str(),
                        source_document_identity(&w.source, &w.document),
                    ));
                }
            }
            let mut eligible: Vec<PendingRecord> = state
                .pending
                .iter()
                .filter(|p| {
                    (target_set.is_empty()
                        || (!p.source_id.is_empty()
                            && target_set.get(&p.source_id).copied().unwrap_or(false)))
                        && p.span.as_ref().is_some_and(|sp| {
                            wanted_doc_keys
                                .contains(&(p.source_id.as_str(), sp.message.clone()))
                        })
                })
                .cloned()
                .collect();
            eligible.extend(selected_pending.iter().cloned());
            let aliases = apply_maintenance(&mut state, &eligible, plan)?;
            result.managed_threads = aliases;
            result.folded += 1;

            let settled_from_fresh = selected_pending
                .iter()
                .filter(|p| {
                    state
                        .source_processed
                        .get(&p.id)
                        .is_some_and(|sp| !sp.failed && sp.version == p.version)
                })
                .count();
            let added = (memory_size(&state.memory) as isize) - before;
            let pending_matching_targets = if target_set.is_empty() {
                state.pending.len()
            } else {
                state
                    .pending
                    .iter()
                    .filter(|p| {
                        !p.source_id.is_empty()
                            && target_set.get(&p.source_id).copied().unwrap_or(false)
                    })
                    .count()
            };
            let remaining =
                pending_matching_targets + total_fresh.saturating_sub(settled_from_fresh);

            let save_start = Instant::now();
            if let Some(commit_fn) = custom_managed_commit {
                commit_fn(result, &token, state)?;
            } else {
                overlay.save_timelines(req.scope.clone(), &token, state)?;
            }
            if let Some(ref mut t) = result.timings {
                t.save_ms += save_start.elapsed().as_micros() as f64 / 1000.0;
                t.total_ms = total_start.elapsed().as_micros() as f64 / 1000.0;
            }
            result.added = added;
            result.remaining = remaining;
            return Ok(());
        }
        let (revision, read, unread) = self.read_new_records(
            ctx,
            &req.scope,
            &mut state,
            &reading,
            settings.max_batches * settings.batch_characters,
            Some(&mut tally),
            &target_set,
        )?;
        timings.read_records_ms = read_start.elapsed().as_micros() as f64 / 1000.0;

        *result = ConsolidateResult {
            revision,
            visited: read,
            timings: Some(timings),
            ..ConsolidateResult::default()
        };
        if !tally.is_empty() {
            result.reading = tally;
        }
        let before = memory_size(&state.memory) as isize;
        let eligible_pending = pending_for_targets(&state.pending, &target_set);
        let flush = source_batch_ready(&eligible_pending)
            || (!req.hold && read == 0 && unread == 0)
            || (unread > 0 && next_batch(&eligible_pending, settings.batch_characters, false).is_none());
        let mut dirty = read > 0 || req.reset || state.source_dirty;

        let job = Arc::new(FoldJob::new(
            req.defer_links,
            req.allow_conservative_on_link_outage,
        ));

        let fold_err = self.fold_layered(
            ctx,
            &job,
            model.as_deref(),
            &req,
            &mut state,
            &mut token,
            flush,
            &mut dirty,
            result,
            &target_set,
        )?;

        if let Some(ref fe) = fold_err {
            if fe.is_step_aborted() {
                return Err(fe.clone());
            }
        }

        let added = (memory_size(&state.memory) as isize) - before;
        let remaining = pending_for_targets(&state.pending, &target_set).len() + unread;
        if dirty {
            let save_start = Instant::now();
            if let Some(commit_fn) = custom_managed_commit {
                commit_fn(result, &token, state)?;
            } else {
                overlay.save_timelines(req.scope.clone(), &token, state)?;
            }
            if let Some(ref mut t) = result.timings {
                t.save_ms += save_start.elapsed().as_micros() as f64 / 1000.0;
            }
        }
        if let Some(ref mut t) = result.timings {
            t.total_ms = total_start.elapsed().as_micros() as f64 / 1000.0;
        }
        result.added = added;
        result.remaining = remaining;
        if let Some(fe) = fold_err {
            return Err(fe);
        }
        Ok(())
    }

    pub(crate) fn count_error(
        &self,
        ctx: &CallContext,
        job: &FoldJob,
        state: &mut TimelineState,
        err: &ConsolidateError,
    ) {
        if job.counts(ctx, err) {
            self.count_failure(&mut state.model_errors, &mut state.first_model_error);
        }
    }

    pub(crate) fn count_failure(&self, n: &mut usize, first: &mut i64) {
        if *n == 0 {
            *first = self
                .now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as i64;
        }
        *n += 1;
    }

    pub(crate) fn drop_due(&self, state: &TimelineState) -> bool {
        self.rule_due(state.model_errors, state.first_model_error)
    }

    pub(crate) fn link_due(&self, state: &TimelineState) -> bool {
        self.rule_due(state.link_errors, state.first_link_error)
    }

    fn rule_due(&self, n: usize, first: i64) -> bool {
        if n < DROP_ERRORS || first <= 0 {
            return false;
        }
        let first_time = UNIX_EPOCH + Duration::from_millis(first as u64);
        self.now()
            .duration_since(first_time)
            .map(|d| d >= DROP_AFTER)
            .unwrap_or(false)
    }

    pub(crate) fn fold_dropping(
        &self,
        ctx: &CallContext,
        job: &FoldJob,
        model: &dyn Completer,
        spec: &FoldSpec,
        state: &mut TimelineState,
        batch: &[PendingRecord],
        result: &mut ConsolidateResult,
    ) -> Result<(), ConsolidateError> {
        let elapsed_str = if state.first_model_error != 0 {
            let now_ms = self
                .now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as i64;
            format_go_rounded_seconds_from_ms(now_ms - state.first_model_error)
        } else {
            let now_ms = self
                .now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as i64;
            format_go_rounded_seconds_from_ms(now_ms)
        };
        let cause = format!("{} failed jobs over {}", state.model_errors, elapsed_str);
        let parts: Vec<&[PendingRecord]> = if batch.len() > 1 {
            let half = (batch.len() + 1) / 2;
            vec![&batch[..half], &batch[half..]]
        } else {
            vec![batch]
        };

        let mut failures: Vec<(usize, ConsolidateError)> = Vec::new();
        for part in parts {
            let memory_snap = clone_memory(&state.memory);
            let batches_snap = state.batches;
            let failed_snap = state.failed;
            let drops_snap = result.drops.len();
            match self.fold_timelines(ctx, job, model, spec, state, part, false, result) {
                Ok(()) => continue,
                Err(err) => {
                    state.memory = memory_snap;
                    state.batches = batches_snap;
                    state.failed = failed_snap;
                    result.keep_drops(drops_snap);
                    if !job.may_count(ctx, &err) {
                        return Err(err);
                    }
                    failures.push((part.len(), err));
                }
            }
        }
        for (_, ref f_err) in &failures {
            if !job.counts(ctx, f_err) {
                return Err(f_err.clone());
            }
        }
        for (records, f_err) in failures {
            state.failed += 1;
            result.drop_records(records, format!("model error after {cause}: {f_err}"));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn read_new_records(
        &self,
        ctx: &CallContext,
        scope: &Scope,
        state: &mut TimelineState,
        reading: &RoleReading,
        bound: usize,
        mut tally: Option<&mut BTreeMap<String, ReadUnits>>,
        target_set: &HashMap<String, bool>,
    ) -> Result<(String, usize, usize), ConsolidateError> {
        let Some(ref store) = self.store else {
            return Ok((String::new(), 0, 0));
        };
        let (revision, mut fresh) =
            store.source_work_in_scope(scope.clone(), state, target_set)?;
        fresh.sort_by(|x, y| x.version.cmp(&y.version));

        let mut size = 0usize;
        let mut target_pending_count = 0usize;
        for record in &state.pending {
            if target_set.is_empty()
                || (!record.source_id.is_empty()
                    && target_set.get(&record.source_id).copied().unwrap_or(false))
            {
                size += js_len(&record.header) + js_len(&record.text);
                target_pending_count += 1;
            }
        }
        let mut read = 0usize;
        for part in fresh.chunks(500) {
            if let Some(e) = ctx.err() {
                return Err(ConsolidateError::Llm(e));
            }
            let ids: Vec<String> = part.iter().map(|h| h.id.clone()).collect();
            let snapshot = store.get(GetRequest {
                revision: revision.clone(),
                ids: Some(ids),
            })?;
            let mut values: HashMap<String, RecordValue> = HashMap::new();
            for raw in &snapshot.records {
                if let Ok(val) = serde_json::from_str::<RecordValue>(raw) {
                    values.insert(val.id.clone(), val);
                }
            }
            for head in part {
                if let Some(value) = values.get(&head.id) {
                    let syn = value
                        .data
                        .get("syntheticOrigin")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if !syn.is_empty() {
                        if !head.source_id.is_empty() {
                            let cp = *state
                                .source_checkpoints
                                .get(&head.source_id)
                                .unwrap_or(&0);
                            state.complete_source_batch(
                                &[PendingRecord {
                                    id: head.id.clone(),
                                    version: head.version,
                                    source_id: head.source_id.clone(),
                                    checkpoint: cp,
                                    ..PendingRecord::default()
                                }],
                                false,
                            );
                        }
                    } else {
                        let msg_reading = self.message_reading(reading, value);
                        let readable_res = readable(
                            &msg_reading,
                            &value.title,
                            &value.content,
                            &value.data,
                            tally.as_deref_mut(),
                        );
                        if let Some((header, body)) = readable_res {
                            let units = js_len(&header) + js_len(&body);
                            if target_pending_count > 0 && size + units > bound {
                                interleave_sort_pending_records(&mut state.pending);
                                return Ok((revision, read, fresh.len().saturating_sub(read)));
                            }
                            let event_at = extract_record_event_at(value);
                            let explicit_event_at = has_explicit_record_event_at(value);
                            let mut pending = PendingRecord {
                                span: message_span(value, &body),
                                batch_start: false,
                                id: head.id.clone(),
                                header,
                                text: body,
                                event_at,
                                explicit_event_at,
                                version: 0,
                                source_id: String::new(),
                                checkpoint: 0,
                            };
                            if !head.source_id.is_empty() {
                                pending.version = head.version;
                                pending.source_id = head.source_id.clone();
                                pending.checkpoint = *state
                                    .source_checkpoints
                                    .get(&head.source_id)
                                    .unwrap_or(&0);
                            }
                            state.pending.push(pending);
                            size += units;
                            target_pending_count += 1;
                        } else if !head.source_id.is_empty() {
                            let cp = *state
                                .source_checkpoints
                                .get(&head.source_id)
                                .unwrap_or(&0);
                            state.complete_source_batch(
                                &[PendingRecord {
                                    id: head.id.clone(),
                                    version: head.version,
                                    source_id: head.source_id.clone(),
                                    checkpoint: cp,
                                    ..PendingRecord::default()
                                }],
                                false,
                            );
                            if value.data.get("position").is_some_and(|v| !v.is_null()) {
                                let mut prog = state
                                    .source_processed
                                    .get(&head.id)
                                    .cloned()
                                    .unwrap_or_default();
                                prog.read_status = "skipped".to_string();
                                state.source_processed.insert(head.id.clone(), prog);
                            }
                        }
                    }
                }
                if target_set.is_empty() {
                    state.watermark = state.watermark.max(head.version);
                }
                read += 1;
            }
        }
        interleave_sort_pending_records(&mut state.pending);
        Ok((revision, read, 0))
    }

    #[allow(clippy::too_many_arguments)]
    fn read_managed_records(
        &self,
        ctx: &CallContext,
        scope: &Scope,
        state: &mut TimelineState,
        reading: &RoleReading,
        mut tally: Option<&mut BTreeMap<String, ReadUnits>>,
        target_set: &HashMap<String, bool>,
        plan: &Maintenance,
    ) -> Result<(String, usize, usize, Vec<PendingRecord>), ConsolidateError> {
        let Some(ref store) = self.store else {
            return Ok((String::new(), 0, 0, Vec::new()));
        };
        let (revision, fresh) =
            store.source_work_in_scope(scope.clone(), state, target_set)?;
        let total_fresh = fresh.len();

        let mut wanted_ids = HashSet::new();
        let mut wanted_prefixes: HashMap<String, Vec<String>> = HashMap::new();
        let mut seen_docs = HashSet::new();
        for w in &plan.evidence {
            if !valid_source_id(&w.source) || w.document.is_empty() || w.document.len() > 512 {
                continue;
            }
            let doc_ident = source_document_identity(&w.source, &w.document);
            if seen_docs.insert((w.source.clone(), doc_ident.clone())) {
                if let Ok(doc) = store.get_source_document_at(&revision, &w.source, &w.document) {
                    for r in doc.records {
                        wanted_ids.insert(r.id);
                    }
                }
                wanted_prefixes
                    .entry(w.source.clone())
                    .or_default()
                    .push(format!("{doc_ident}-"));
            }
        }

        let mut selected_heads: Vec<Head> = fresh
            .into_iter()
            .filter(|h| {
                wanted_ids.contains(&h.id)
                    || wanted_prefixes
                        .get(&h.source_id)
                        .is_some_and(|pfxs| pfxs.iter().any(|pfx| h.id.starts_with(pfx)))
            })
            .collect();
        selected_heads.sort_by(|x, y| x.version.cmp(&y.version));

        let mut out = Vec::with_capacity(selected_heads.len());
        let mut visited = 0usize;
        for part in selected_heads.chunks(500) {
            if let Some(e) = ctx.err() {
                return Err(ConsolidateError::Llm(e));
            }
            let ids: Vec<String> = part.iter().map(|h| h.id.clone()).collect();
            let snapshot = store.get(GetRequest {
                revision: revision.clone(),
                ids: Some(ids),
            })?;
            let mut values: HashMap<String, RecordValue> =
                HashMap::with_capacity(snapshot.records.len());
            for raw in &snapshot.records {
                if let Ok(val) = serde_json::from_str::<RecordValue>(raw) {
                    values.insert(val.id.clone(), val);
                }
            }
            for head in part {
                if let Some(value) = values.get(&head.id) {
                    let syn = value
                        .data
                        .get("syntheticOrigin")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if syn.is_empty() {
                        let msg_reading = self.message_reading(reading, value);
                        if let Some((header, body)) = readable(
                            &msg_reading,
                            &value.title,
                            &value.content,
                            &value.data,
                            tally.as_deref_mut(),
                        ) {
                            let event_at = extract_record_event_at(value);
                            let explicit_event_at = has_explicit_record_event_at(value);
                            let mut pending = PendingRecord {
                                span: message_span(value, &body),
                                batch_start: false,
                                id: head.id.clone(),
                                header,
                                text: body,
                                event_at,
                                explicit_event_at,
                                version: 0,
                                source_id: String::new(),
                                checkpoint: 0,
                            };
                            if !head.source_id.is_empty() {
                                pending.version = head.version;
                                pending.source_id = head.source_id.clone();
                                pending.checkpoint = *state
                                    .source_checkpoints
                                    .get(&head.source_id)
                                    .unwrap_or(&0);
                            }
                            out.push(pending);
                        }
                    }
                }
                visited += 1;
            }
        }
        interleave_sort_pending_records(&mut out);
        Ok((revision, visited, total_fresh, out))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fold_timelines(
        &self,
        ctx: &CallContext,
        job: &FoldJob,
        model: &dyn Completer,
        spec: &FoldSpec,
        state: &mut TimelineState,
        batch: &[PendingRecord],
        split: bool,
        result: &mut ConsolidateResult,
    ) -> Result<(), ConsolidateError> {
        for _attempt in 0..2 {
            let prompt = (spec.prompt)(&state.memory, batch);
            match self.complete_fold(ctx, job, model, &spec.system, &prompt, state, result) {
                Err(err) if err.is_request_too_large() => {
                    if batch.len() == 1 {
                        state.failed += 1;
                        result.drop_records(1, "the fold request is too large to send");
                        return Ok(());
                    }
                    let half = (batch.len() + 1) / 2;
                    self.fold_timelines(ctx, job, model, spec, state, &batch[..half], split, result)?;
                    return self.fold_timelines(
                        ctx,
                        job,
                        model,
                        spec,
                        state,
                        &batch[half..],
                        split,
                        result,
                    );
                }
                Err(err) => return Err(err),
                Ok(reply) => {
                    if apply_reply_with(
                        &mut state.memory,
                        batch,
                        &reply,
                        spec.entities,
                        &spec.untitled,
                    )
                    .is_ok()
                    {
                        state.batches += 1;
                        return Ok(());
                    }
                }
            }
        }
        if split && batch.len() > 1 {
            let half = (batch.len() + 1) / 2;
            self.fold_timelines(ctx, job, model, spec, state, &batch[..half], false, result)?;
            return self.fold_timelines(
                ctx,
                job,
                model,
                spec,
                state,
                &batch[half..],
                false,
                result,
            );
        }
        state.failed += 1;
        result.drop_records(batch.len(), "the model's reply did not parse twice");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn complete_fold(
        &self,
        ctx: &CallContext,
        job: &FoldJob,
        model: &dyn Completer,
        system: &str,
        prompt: &str,
        state: &mut TimelineState,
        result: &mut ConsolidateResult,
    ) -> Result<String, ConsolidateError> {
        let start = Instant::now();
        let res = model.complete_with(ctx, system, prompt, TIMELINE_MAX_TOKENS);
        result.model_ms += start.elapsed().as_micros() as f64 / 1000.0;
        match res {
            Ok((reply, usage)) => {
                result.usage.add(usage);
                state.usage.add(usage);
                state.calls += 1;
                job.answer();
                Ok(reply)
            }
            Err(err) => Err(ConsolidateError::Llm(err)),
        }
    }
}

pub(crate) fn has_explicit_record_event_at(value: &RecordValue) -> bool {
    value
        .data
        .get("eventAt")
        .and_then(|v| v.as_str())
        .is_some_and(|s| !s.trim().is_empty())
}

pub(crate) fn extract_record_event_at(value: &RecordValue) -> String {
    if let Some(ev) = value.data.get("eventAt").and_then(|v| v.as_str()) {
        if !ev.trim().is_empty() {
            return ev.trim().to_string();
        }
    }
    if let Some(src) = value.data.get("source").and_then(|v| v.as_object()) {
        if src
            .get("locator")
            .and_then(|v| v.as_str())
            .is_some_and(|loc| loc.starts_with("session://"))
        {
            return String::new();
        }
    }
    if let Some(ev) = value.data.get("createdAt").and_then(|v| v.as_str()) {
        if !ev.trim().is_empty() {
            return ev.trim().to_string();
        }
    }
    if !value.created_at.trim().is_empty() {
        return value.created_at.trim().to_string();
    }
    String::new()
}

pub(crate) fn interleave_sort_pending_records(pending: &mut [PendingRecord]) {
    if pending.len() <= 1 {
        return;
    }
    let has_any_event_at = pending.iter().any(|p| !p.event_at.trim().is_empty());
    if !has_any_event_at {
        group_turns(pending);
        return;
    }
    pending.sort_by(|a, b| {
        let ea = a.event_at.trim();
        let eb = b.event_at.trim();
        if ea != eb {
            if ea.is_empty() {
                return Ordering::Less;
            }
            if eb.is_empty() {
                return Ordering::Greater;
            }
            let c = compare_event_at(ea, eb);
            if c != Ordering::Equal {
                return c;
            }
        }
        a.version.cmp(&b.version)
    });
    group_turns(pending);
}

pub(crate) fn format_go_rounded_seconds_from_ms(delta_ms: i64) -> String {
    let neg = delta_ms < 0;
    let abs_ms = delta_ms.unsigned_abs();
    let secs = (abs_ms + 500) / 1000;
    if secs == 0 {
        return "0s".to_string();
    }
    let sign = if neg { "-" } else { "" };
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    if h > 0 {
        format!("{sign}{h}h{m}m{s}s")
    } else if m > 0 {
        format!("{sign}{m}m{s}s")
    } else {
        format!("{sign}{s}s")
    }
}

pub(crate) fn is_counted_error(ctx: &CallContext, err: &ConsolidateError) -> bool {
    match err {
        ConsolidateError::Llm(e) => counted_error(ctx, e),
        ConsolidateError::Canceled | ConsolidateError::DeadlineExceeded => false,
        _ => !ctx.is_cancelled(),
    }
}
