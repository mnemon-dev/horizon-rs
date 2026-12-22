use crate::error::StoreResult;
use crate::jslog::js_log;
use crate::query_index::QuerySelection;
use crate::schema::Store;
use crate::types::{RecordLine, StoredRecord};
use rusqlite::params;
use serde_json::Value as JsonValue;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

/// Exact Go `unicode.Han` range check (`bm25.go` `isHanRune`).
pub(crate) fn is_han_rune(r: char) -> bool {
    let cp = r as u32;
    if (0x4E00..=0x9FA5).contains(&cp) {
        return true;
    }
    if cp < 0x2E80 {
        return false;
    }
    matches!(
        cp,
        0x2E80..=0x2E99
            | 0x2E9B..=0x2EF3
            | 0x2F00..=0x2FD5
            | 0x3005
            | 0x3007
            | 0x3021..=0x3029
            | 0x3038..=0x303B
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFA6D
            | 0xFA70..=0xFAD9
            | 0x16FE2..=0x16FE3
            | 0x16FF0..=0x16FF1
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B739
            | 0x2B740..=0x2B81D
            | 0x2B820..=0x2CEA1
            | 0x2CEB0..=0x2EBE0
            | 0x2F800..=0x2FA1D
            | 0x30000..=0x3134A
            | 0x31350..=0x323AF
    )
}

pub(crate) fn contains_any_han_rune(s: &str) -> bool {
    s.chars().any(is_han_rune)
}

/// Exact Go `store.go` `lower(text)`: maps `'İ'` -> `"i\u{0307}"` and applies
/// per-codepoint simple Unicode lowercasing (preventing final-sigma `'ς'` substitution).
pub(crate) fn lower_text(text: &str) -> String {
    if text.is_ascii() {
        return text.to_ascii_lowercase();
    }
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch == '\u{0130}' {
            out.push_str("i\u{0307}");
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
        }
    }
    out
}

#[inline]
fn is_latin_sep_byte(b: u8) -> bool {
    b == b'-' || b == b'_' || b == b':'
}

/// Returns `(normalized_ascii_byte, byte_advance, ends_token)`.
#[inline]
fn next_latin_byte(bytes: &[u8], i: usize) -> Option<(u8, usize, bool)> {
    let &b = bytes.get(i)?;
    if b.is_ascii_lowercase() || b.is_ascii_digit() {
        return Some((b, 1, false));
    }
    if b.is_ascii_uppercase() {
        return Some((b + (b'a' - b'A'), 1, false));
    }
    // 'İ' (U+0130, UTF-8 0xC4 0xB0) -> 'i' + combining dot above, ending token.
    if b == 0xC4 && bytes.get(i + 1) == Some(&0xB0) {
        return Some((b'i', 2, true));
    }
    // 'K' (Kelvin sign U+212A, UTF-8 0xE2 0x84 0xAA) -> 'k', continuing token.
    if b == 0xE2 && bytes.get(i + 1) == Some(&0x84) && bytes.get(i + 2) == Some(&0xAA) {
        return Some((b'k', 3, false));
    }
    None
}

fn scan_one_latin_token<'a>(
    text: &'a str,
    start: usize,
    buf: &'a mut Vec<u8>,
) -> (&'a str, usize) {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = start;
    let mut needs_norm = false;

    while i < n {
        let b = bytes[i];
        if b.is_ascii_lowercase() || b.is_ascii_digit() {
            i += 1;
            continue;
        }
        if b.is_ascii_uppercase() {
            needs_norm = true;
            i += 1;
            continue;
        }
        if is_latin_sep_byte(b) && i + 1 < n {
            let nb = bytes[i + 1];
            if nb.is_ascii_lowercase() || nb.is_ascii_digit() {
                i += 2;
                continue;
            }
            if nb.is_ascii_uppercase() {
                needs_norm = true;
                i += 2;
                continue;
            }
        }
        break;
    }

    if i < n
        && (bytes[i] == 0xC4
            || bytes[i] == 0xE2
            || (is_latin_sep_byte(bytes[i])
                && i + 1 < n
                && (bytes[i + 1] == 0xC4 || bytes[i + 1] == 0xE2)))
    {
        return scan_one_latin_token_general(bytes, start, buf);
    }

    if !needs_norm {
        return (&text[start..i], i);
    }

    buf.clear();
    buf.reserve(i - start);
    for &c in &bytes[start..i] {
        buf.push(c.to_ascii_lowercase());
    }
    // Safety: all pushed bytes are ASCII (`a..=z`, `0..=9`, `-`, `_`, `:`).
    let s = std::str::from_utf8(buf).expect("ascii token");
    (s, i)
}

fn scan_one_latin_token_general<'a>(
    bytes: &'a [u8],
    start: usize,
    buf: &'a mut Vec<u8>,
) -> (&'a str, usize) {
    buf.clear();
    let mut i = start;
    loop {
        let Some((ch, adv, ends)) = next_latin_byte(bytes, i) else {
            break;
        };
        buf.push(ch);
        i += adv;
        if ends {
            let s = std::str::from_utf8(buf).expect("ascii token");
            return (s, i);
        }
        while let Some((ch2, adv2, ends2)) = next_latin_byte(bytes, i) {
            buf.push(ch2);
            i += adv2;
            if ends2 {
                let s = std::str::from_utf8(buf).expect("ascii token");
                return (s, i);
            }
        }
        if i < bytes.len() && is_latin_sep_byte(bytes[i]) && next_latin_byte(bytes, i + 1).is_some()
        {
            buf.push(bytes[i]);
            i += 1;
            continue;
        }
        break;
    }
    let s = std::str::from_utf8(buf).expect("ascii token");
    (s, i)
}

fn append_utf16_han_run(out: &mut Vec<String>, run: &str) {
    let units: Vec<u16> = run.encode_utf16().collect();
    if units.len() == 1 {
        out.push(run.to_string());
    }
    for i in 0..units.len().saturating_sub(1) {
        let u0 = units[i];
        let u1 = units[i + 1];
        let s0 = (0xD800..=0xDFFF).contains(&u0);
        let s1 = (0xD800..=0xDFFF).contains(&u1);
        if s0 != s1 || (s0 && (u0 >= 0xDC00 || u1 < 0xDC00)) {
            out.push(format!("\x00{:04x}{:04x}", u0, u1));
        } else {
            out.push(String::from_utf16(&[u0, u1]).expect("valid utf16 pair"));
        }
    }
}

/// Scans all Latin tokens followed by all Han tokens (matching JS/Go regex two-pass order).
/// `utf16_han = true` matches `LexicalTokens` / `BM25Index`; `utf16_han = false` matches `Tokens`.
pub(crate) fn scan_all_tokens(text: &str, utf16_han: bool) -> Vec<String> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    if n == 0 {
        return Vec::new();
    }
    let mut dst = Vec::with_capacity((n / 4 + 2).min(64));
    let mut han: Vec<String> = Vec::new();
    let mut offsets: Vec<usize> = Vec::with_capacity(32);
    let mut norm_buf: Vec<u8> = Vec::new();

    let mut i = 0;
    while i < n {
        let b = bytes[i];
        if b < 0x80 {
            if b.is_ascii_alphanumeric() {
                let (tok, next_i) = scan_one_latin_token(text, i, &mut norm_buf);
                dst.push(tok.to_string());
                i = next_i;
                continue;
            }
            i += 1;
            continue;
        }
        if (b == 0xC4 && i + 1 < n && bytes[i + 1] == 0xB0)
            || (b == 0xE2 && i + 2 < n && bytes[i + 1] == 0x84 && bytes[i + 2] == 0xAA)
        {
            let (tok, next_i) = scan_one_latin_token(text, i, &mut norm_buf);
            dst.push(tok.to_string());
            i = next_i;
            continue;
        }
        if b < 0xE2 {
            let ch = text[i..].chars().next().expect("valid utf8");
            i += ch.len_utf8();
            continue;
        }
        let r = text[i..].chars().next().expect("valid utf8");
        let w = r.len_utf8();
        if !is_han_rune(r) {
            i += w;
            continue;
        }
        offsets.clear();
        offsets.push(i);
        let mut has_supp = (r as u32) >= 0x10000;
        i += w;
        while i < n {
            if bytes[i] < 0xE2 {
                break;
            }
            let nr = text[i..].chars().next().expect("valid utf8");
            if !is_han_rune(nr) {
                break;
            }
            offsets.push(i);
            if (nr as u32) >= 0x10000 {
                has_supp = true;
            }
            i += nr.len_utf8();
        }
        offsets.push(i);
        let run_len = offsets.len() - 1;
        if utf16_han && has_supp {
            append_utf16_han_run(&mut han, &text[offsets[0]..offsets[run_len]]);
        } else if run_len == 1 {
            han.push(text[offsets[0]..offsets[1]].to_string());
        } else {
            for k in 0..(run_len - 1) {
                han.push(text[offsets[k]..offsets[k + 2]].to_string());
            }
        }
    }
    if !han.is_empty() {
        dst.extend(han);
    }
    dst
}

pub(crate) fn visit_lexical_tokens_unordered(
    text: &str,
    utf16_han: bool,
    mut visit: impl FnMut(&str),
) -> usize {
    let bytes = text.as_bytes();
    let n = bytes.len();
    if n == 0 {
        return 0;
    }
    let mut offsets: Vec<usize> = Vec::with_capacity(32);
    let mut norm_buf: Vec<u8> = Vec::new();
    let mut supp_buf: Vec<String> = Vec::new();
    let mut count = 0usize;

    let mut i = 0;
    while i < n {
        let b = bytes[i];
        if b < 0x80 {
            if b.is_ascii_alphanumeric() {
                let (tok, next_i) = scan_one_latin_token(text, i, &mut norm_buf);
                visit(tok);
                count += 1;
                i = next_i;
                continue;
            }
            i += 1;
            continue;
        }
        if (b == 0xC4 && i + 1 < n && bytes[i + 1] == 0xB0)
            || (b == 0xE2 && i + 2 < n && bytes[i + 1] == 0x84 && bytes[i + 2] == 0xAA)
        {
            let (tok, next_i) = scan_one_latin_token(text, i, &mut norm_buf);
            visit(tok);
            count += 1;
            i = next_i;
            continue;
        }
        if b < 0xE2 {
            let ch = text[i..].chars().next().expect("valid utf8");
            i += ch.len_utf8();
            continue;
        }
        let r = text[i..].chars().next().expect("valid utf8");
        let w = r.len_utf8();
        if !is_han_rune(r) {
            i += w;
            continue;
        }
        offsets.clear();
        offsets.push(i);
        let mut has_supp = (r as u32) >= 0x10000;
        i += w;
        while i < n {
            if bytes[i] < 0xE2 {
                break;
            }
            let nr = text[i..].chars().next().expect("valid utf8");
            if !is_han_rune(nr) {
                break;
            }
            offsets.push(i);
            if (nr as u32) >= 0x10000 {
                has_supp = true;
            }
            i += nr.len_utf8();
        }
        offsets.push(i);
        let run_len = offsets.len() - 1;
        if utf16_han && has_supp {
            supp_buf.clear();
            append_utf16_han_run(&mut supp_buf, &text[offsets[0]..offsets[run_len]]);
            for tok in &supp_buf {
                visit(tok);
                count += 1;
            }
        } else if run_len == 1 {
            visit(&text[offsets[0]..offsets[1]]);
            count += 1;
        } else {
            for k in 0..(run_len - 1) {
                visit(&text[offsets[k]..offsets[k + 2]]);
                count += 1;
            }
        }
    }
    count
}

pub fn lexical_tokens(text: &str) -> Vec<String> {
    scan_all_tokens(text, true)
}

#[derive(Debug, Clone, Copy)]
struct Bm25Posting {
    doc: u32,
    tf: u32,
}

pub struct BM25Index {
    lengths: Vec<u32>,
    postings: HashMap<String, Vec<Bm25Posting>>,
    average: f64,
}

#[derive(Default)]
struct Bm25Scratch {
    stamp: Vec<u32>,
    scores: Vec<f64>,
    scaled: Vec<f64>,
    touched: Vec<u32>,
    gen: u32,
}

thread_local! {
    static BM25_SCRATCH: std::cell::RefCell<Bm25Scratch> =
        std::cell::RefCell::new(Bm25Scratch::default());
}

#[derive(Debug, Clone, Copy)]
struct Bm25Hit {
    i: usize,
    score: f64,
}

fn format_usize_decimal(mut n: usize, buf: &mut [u8; 20]) -> &[u8] {
    if n == 0 {
        buf[19] = b'0';
        return &buf[19..20];
    }
    let mut pos = 20;
    while n > 0 {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    &buf[pos..20]
}

fn compare_lex_decimal_usize(a: usize, b: usize) -> Ordering {
    if a == b {
        return Ordering::Equal;
    }
    let mut buf_a = [0u8; 20];
    let mut buf_b = [0u8; 20];
    let sa = format_usize_decimal(a, &mut buf_a);
    let sb = format_usize_decimal(b, &mut buf_b);
    sa.cmp(sb)
}

fn compare_bm25_hit(a: &Bm25Hit, b: &Bm25Hit) -> Ordering {
    if a.score != b.score {
        return b.score.total_cmp(&a.score);
    }
    compare_lex_decimal_usize(a.i, b.i)
}

fn bm25_hit_down(hits: &mut [Bm25Hit], mut root: usize) {
    loop {
        let mut child = 2 * root + 1;
        if child >= hits.len() {
            return;
        }
        if child + 1 < hits.len() && compare_bm25_hit(&hits[child + 1], &hits[child]).is_gt() {
            child += 1;
        }
        if compare_bm25_hit(&hits[root], &hits[child]).is_ge() {
            return;
        }
        hits.swap(root, child);
        root = child;
    }
}

fn top_bm25_hits(hits: &mut Vec<Bm25Hit>, k: usize) {
    if hits.len() <= k || k == 0 {
        return;
    }
    for i in (0..k / 2).rev() {
        bm25_hit_down(&mut hits[..k], i);
    }
    for idx in k..hits.len() {
        let hit = hits[idx];
        if compare_bm25_hit(&hit, &hits[0]).is_lt() {
            hits[0] = hit;
            bm25_hit_down(&mut hits[..k], 0);
        }
    }
    hits.truncate(k);
}

pub fn bm25_top(texts: &[String], query: &str, limit: usize) -> Vec<usize> {
    if texts.is_empty() {
        return Vec::new();
    }
    BM25Index::new(texts).top(query, limit)
}

impl BM25Index {
    pub fn new(texts: &[String]) -> Self {
        let mut lengths = vec![0u32; texts.len()];
        let mut postings: HashMap<String, Vec<Bm25Posting>> =
            HashMap::with_capacity((texts.len() * 8 + 8).min(4096));
        let mut total = 0usize;

        for (i, text) in texts.iter().enumerate() {
            let doc_id = i as u32;
            let len = visit_lexical_tokens_unordered(text, true, |token| {
                if let Some(list) = postings.get_mut(token) {
                    if let Some(last) = list.last_mut() {
                        if last.doc == doc_id {
                            last.tf += 1;
                            return;
                        }
                    }
                    list.push(Bm25Posting { doc: doc_id, tf: 1 });
                } else {
                    postings.insert(token.to_string(), vec![Bm25Posting { doc: doc_id, tf: 1 }]);
                }
            });
            lengths[i] = len.min(u32::MAX as usize) as u32;
            total += len;
        }

        let average = if !lengths.is_empty() {
            total as f64 / lengths.len() as f64
        } else {
            0.0
        };

        Self {
            lengths,
            postings,
            average,
        }
    }

    pub fn top(&self, query: &str, limit: usize) -> Vec<usize> {
        if limit == 0 || self.lengths.is_empty() {
            return Vec::new();
        }
        let num_docs = self.lengths.len();
        let n = num_docs as f64;
        let q_tokens = lexical_tokens(query);
        let mut seen = HashSet::with_capacity(q_tokens.len());
        let mut term_lists: Vec<&[Bm25Posting]> = Vec::new();
        let mut idfs: Vec<f64> = Vec::new();

        for token in q_tokens {
            if seen.insert(token.clone()) {
                if let Some(list) = self.postings.get(&token) {
                    if !list.is_empty() {
                        let count = list.len() as f64;
                        term_lists.push(list.as_slice());
                        idfs.push(js_log(1.0 + (n - count + 0.5) / (count + 0.5)));
                    }
                }
            }
        }
        if term_lists.is_empty() {
            return Vec::new();
        }

        let average = self.average;
        let mut hits: Vec<Bm25Hit> = BM25_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            if sc.stamp.len() < num_docs {
                sc.stamp.resize(num_docs, 0);
                sc.scores.resize(num_docs, 0.0);
                sc.scaled.resize(num_docs, 0.0);
            }
            sc.gen = sc.gen.wrapping_add(1);
            if sc.gen == 0 {
                sc.stamp.fill(0);
                sc.gen = 1;
            }
            let gen = sc.gen;
            sc.touched.clear();

            for (t_idx, list) in term_lists.iter().enumerate() {
                let idf = idfs[t_idx];
                for p in *list {
                    let idx = p.doc as usize;
                    let tf = p.tf as f64;
                    let doc_scaled = if sc.stamp[idx] == gen {
                        sc.scaled[idx]
                    } else {
                        sc.stamp[idx] = gen;
                        let s = 1.2 * (0.25 + 0.75 * (self.lengths[idx] as f64) / average);
                        sc.scaled[idx] = s;
                        sc.scores[idx] = 0.0;
                        sc.touched.push(p.doc);
                        s
                    };
                    sc.scores[idx] += idf * (tf * 2.2) / (tf + doc_scaled);
                }
            }

            let mut out = Vec::with_capacity(sc.touched.len());
            for &doc_u32 in &sc.touched {
                let idx = doc_u32 as usize;
                let score = sc.scores[idx];
                if score > 0.0 {
                    out.push(Bm25Hit { i: idx, score });
                }
            }
            out
        });

        if hits.len() > limit {
            top_bm25_hits(&mut hits, limit);
        }
        hits.sort_by(compare_bm25_hit);
        hits.into_iter().take(limit).map(|h| h.i).collect()
    }
}

pub fn new_bm25(texts: &[String]) -> BM25Index {
    BM25Index::new(texts)
}

pub fn shown_items(
    n: usize,
    limit: usize,
    text: impl Fn(usize) -> String,
    recency: impl Fn(usize, usize) -> Ordering,
    query: &str,
) -> Vec<bool> {
    let mut keep = vec![false; n];
    if n <= limit {
        keep.fill(true);
        return keep;
    }
    let texts: Vec<String> = (0..n).map(&text).collect();
    let mut size = 0usize;
    for i in bm25_top(&texts, query, limit.div_ceil(2)) {
        if !keep[i] {
            keep[i] = true;
            size += 1;
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| recency(b, a));
    for i in order {
        if size >= limit {
            break;
        }
        if !keep[i] {
            keep[i] = true;
            size += 1;
        }
    }
    keep
}

fn record_lines(content: &str, data: & std::collections::BTreeMap<String, JsonValue>) -> Vec<RecordLine> {
    let owners = crate::sources_records::chunk_line_owners(data);
    if owners.is_empty() {
        return Vec::new();
    }
    let Some((_, rest)) = content.split_once('\n') else {
        return Vec::new();
    };
    let lines: Vec<&str> = rest.split('\n').collect();
    if lines.len() != owners.len() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(lines.len());
    for (i, &text_raw) in lines.iter().enumerate() {
        let owner = &owners[i];
        let mut text = text_raw;
        if owner.offset() == 0 {
            let prefix = format!("{}: ", owner.role());
            text = text.strip_prefix(&prefix).unwrap_or(text);
        }
        out.push(RecordLine {
            role: owner.role().to_string(),
            continued: owner.offset() > 0,
            text: text.to_string(),
        });
    }
    out
}

pub fn decode_record(raw: &str) -> Option<StoredRecord> {
    let value: crate::types::RecordValue = crate::types::decode_json_lenient(raw).ok()?;
    let date = crate::sources_records::evidence_date(&value);
    let session = value
        .data
        .get("session")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let lines = record_lines(&value.content, &value.data);
    Some(StoredRecord {
        id: value.id,
        date,
        session,
        text: value.content,
        lines,
    })
}

impl Store {
    /// Ranks `v`'s records using SQLite FTS5's native `bm25(lexical_fts)` (`native_bm25.go`).
    /// Returns `Ok(None)` when FTS is unavailable or does not yet cover the selection.
    pub(crate) fn native_lexical(
        &self,
        v: &QuerySelection,
        query: &str,
        mut limit: usize,
    ) -> StoreResult<Option<Vec<String>>> {
        if limit == crate::types::NEG_USIZE_SENTINEL {
            limit = 0;
        }
        if !self.fts || !v.ready {
            self.wake_lexical();
            return Ok(None);
        }
        let mut terms = Vec::new();
        let mut seen = HashSet::new();
        for token in crate::lexical::tokens(query) {
            if token.len() > 32768 {
                return Ok(None);
            }
            if seen.insert(token.clone()) {
                terms.push(format!("\"{}\"", token.replace('"', "\"\"")));
            }
        }
        if terms.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let match_expr = terms.join(" OR ");
        let conn = self.read_conn()?;
        if limit > 0 {
            let mut stmt = conn.prepare_cached(
                "SELECT rowid FROM lexical_fts WHERE lexical_fts MATCH ?1 ORDER BY bm25(lexical_fts), rowid LIMIT ?2",
            )?;
            let mut sql_limit = limit.saturating_add(64).max(limit.saturating_mul(2));
            loop {
                let mut rows = stmt.query(params![&match_expr, sql_limit as i64])?;
                let mut ids = Vec::with_capacity(limit);
                let mut fetched = 0usize;
                while let Some(row) = rows.next()? {
                    fetched += 1;
                    let version: i64 = row.get(0)?;
                    if let Some(&idx) = v.wanted.get(&version) {
                        ids.push(v.docs[idx].id.clone());
                        if ids.len() == limit {
                            return Ok(Some(ids));
                        }
                    }
                }
                if fetched < sql_limit {
                    return Ok(Some(ids));
                }
                if sql_limit >= 65_536 {
                    break;
                }
                sql_limit = sql_limit.saturating_mul(8);
            }
        }
        let mut stmt = conn.prepare_cached(
            "SELECT rowid FROM lexical_fts WHERE lexical_fts MATCH ?1 ORDER BY bm25(lexical_fts), rowid",
        )?;
        let mut rows = stmt.query(params![match_expr])?;
        let mut ids = Vec::new();
        while let Some(row) = rows.next()? {
            let version: i64 = row.get(0)?;
            if let Some(&idx) = v.wanted.get(&version) {
                ids.push(v.docs[idx].id.clone());
                if limit > 0 && ids.len() == limit {
                    break;
                }
            }
        }
        Ok(Some(ids))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_han_turkish_kelvin_tokenization_and_utf16_surrogates() {
        let s1 = "İstanbul İskender WİTH foo-İbar İ-bar Kelvin AK-47";
        assert_eq!(
            lexical_tokens(s1),
            vec!["i", "stanbul", "i", "skender", "wi", "th", "foo-i", "bar", "i", "bar", "kelvin", "ak-47"]
        );
        assert_eq!(crate::lexical::tokens(s1), lexical_tokens(s1));

        let s2 = "汉字 猫 ⺀𰀀 𰀀𰀁 auth-token_v2:read";
        // UTF-8 Han bigrams (`Tokens`):
        assert_eq!(
            crate::lexical::tokens(s2),
            vec!["auth-token_v2:read", "汉字", "猫", "⺀𰀀", "𰀀𰀁"]
        );
        // UTF-16 Han bigrams (`LexicalTokens`):
        // "⺀𰀀" -> [0x2e80, 0xd880, 0xdc00] -> "\02e80d880", "𰀀"
        // "𰀀𰀁" -> [0xd880, 0xdc00, 0xd880, 0xdc01] -> "𰀀", "\0dc00d880", "𰀁"
        assert_eq!(
            lexical_tokens(s2),
            vec![
                "auth-token_v2:read",
                "汉字",
                "猫",
                "\x002e80d880",
                "𰀀",
                "𰀀",
                "\x00dc00d880",
                "𰀁"
            ]
        );

        // Check ideographic iteration marks: U+3005 ('々') and U+3007 ('〇') are Han, U+3006 ('〆') is NOT.
        assert!(is_han_rune('々'));
        assert!(!is_han_rune('〆'));
        assert!(is_han_rune('〇'));
    }

    #[test]
    fn test_bm25_lex_decimal_tie_breaking_and_shown_items() {
        // 12 identical docs: score tie breaks by decimal lexicographic index ("0", "1", "10", "11", "2", ...).
        let docs: Vec<String> = (0..12).map(|_| "alpha beta".to_string()).collect();
        let top = bm25_top(&docs, "alpha", 5);
        assert_eq!(top, vec![0, 1, 10, 11, 2]);

        // shown_items takes ceil(limit / 2) from BM25 and remaining from recency.
        let texts = [
            "unrelated zero",
            "needle match one",
            "unrelated two",
            "needle needle match three",
            "unrelated four",
        ];
        let keep = shown_items(
            texts.len(),
            3,
            |i| texts[i].to_string(),
            |a, b| a.cmp(&b),
            "needle",
        );
        // ceil(3/2) = 2 from BM25 -> indices 3 and 1; 1 from recency (highest index 4) -> [false, true, false, true, true].
        assert_eq!(keep, vec![false, true, false, true, true]);
    }

    #[test]
    fn test_decode_record() {
        let raw = r#"{"id":"r1","date":"2026-03-10","content":"Conversation s-1:\nuser: hello world\nassistant: continued reply","data":{"session":"s-1","lines":[{"role":"user","offset":0},{"role":"assistant","offset":12}]}}"#;
        let dec = decode_record(raw).expect("valid record");
        assert_eq!(dec.id, "r1");
        assert_eq!(dec.date, "2026-03-10");
        assert_eq!(
            dec.text,
            "Conversation s-1:\nuser: hello world\nassistant: continued reply"
        );
        assert_eq!(dec.session, "s-1");
        assert_eq!(
            dec.lines,
            vec![
                RecordLine {
                    role: "user".to_string(),
                    continued: false,
                    text: "hello world".to_string(),
                },
                RecordLine {
                    role: "assistant".to_string(),
                    continued: true,
                    text: "assistant: continued reply".to_string(),
                }
            ]
        );
        assert!(decode_record("not-json").is_none());
    }
}
