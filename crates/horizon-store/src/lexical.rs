use crate::bm25::{
    contains_any_han_rune, lower_text, scan_all_tokens, visit_lexical_tokens_unordered,
};
use crate::error::{StoreError, StoreResult};
use crate::jslog::js_log;
use crate::query_index::{
    candidates, search_key, ActiveRuntime, QueryCache, QueryDoc, QuerySelection, WorkerSignal,
};
use crate::schema::{
    open_records_conn, open_unified_reader_conn, resolve_revision, ConnPool, RuntimeHandle, Store,
};
use crate::types::{QueryRequest, ResolvedScope, Scope};
use parking_lot::Mutex;
use rusqlite::{params, TransactionBehavior};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering as AtomicOrdering;
use std::sync::Arc;

pub fn tokens(text: &str) -> Vec<String> {
    scan_all_tokens(text, false)
}

fn is_lexical_stop(w: &str) -> bool {
    matches!(
        w,
        "about"
            | "above"
            | "after"
            | "again"
            | "against"
            | "all"
            | "also"
            | "and"
            | "any"
            | "are"
            | "aren't"
            | "because"
            | "been"
            | "before"
            | "being"
            | "below"
            | "between"
            | "both"
            | "but"
            | "can"
            | "could"
            | "did"
            | "didn't"
            | "does"
            | "doesn't"
            | "doing"
            | "don't"
            | "down"
            | "during"
            | "each"
            | "few"
            | "for"
            | "from"
            | "further"
            | "had"
            | "has"
            | "have"
            | "having"
            | "her"
            | "here"
            | "hers"
            | "herself"
            | "him"
            | "himself"
            | "his"
            | "how"
            | "into"
            | "isn't"
            | "it's"
            | "its"
            | "itself"
            | "just"
            | "like"
            | "more"
            | "most"
            | "myself"
            | "not"
            | "now"
            | "off"
            | "once"
            | "only"
            | "other"
            | "our"
            | "ours"
            | "ourselves"
            | "out"
            | "over"
            | "own"
            | "same"
            | "she"
            | "should"
            | "some"
            | "such"
            | "than"
            | "that"
            | "that's"
            | "the"
            | "their"
            | "theirs"
            | "them"
            | "themselves"
            | "then"
            | "there"
            | "these"
            | "they"
            | "this"
            | "those"
            | "through"
            | "too"
            | "under"
            | "until"
            | "very"
            | "was"
            | "wasn't"
            | "were"
            | "weren't"
            | "what"
            | "what's"
            | "when"
            | "where"
            | "which"
            | "while"
            | "who"
            | "whom"
            | "why"
            | "will"
            | "with"
            | "would"
            | "you"
            | "your"
            | "yours"
            | "yourself"
            | "yourselves"
            | "really"
    )
}

#[derive(Debug, Clone)]
pub(crate) struct Scored {
    pub id: String,
    pub score: f64,
}

pub(crate) fn compare_score(a: &Scored, b: &Scored) -> Ordering {
    if a.score == b.score {
        return a.id.cmp(&b.id);
    }
    if a.score > b.score {
        Ordering::Less
    } else {
        Ordering::Greater
    }
}

fn score_down(hits: &mut [Scored], mut root: usize) {
    loop {
        let mut child = 2 * root + 1;
        if child >= hits.len() {
            return;
        }
        if child + 1 < hits.len() && compare_score(&hits[child + 1], &hits[child]).is_gt() {
            child += 1;
        }
        if compare_score(&hits[root], &hits[child]).is_ge() {
            return;
        }
        hits.swap(root, child);
        root = child;
    }
}

pub(crate) fn top_scores(hits: &mut Vec<Scored>, k: usize) {
    if hits.len() <= k || k == 0 {
        return;
    }
    for i in (0..k / 2).rev() {
        score_down(&mut hits[..k], i);
    }
    for idx in k..hits.len() {
        if compare_score(&hits[idx], &hits[0]).is_lt() {
            hits[0] = hits[idx].clone();
            score_down(&mut hits[..k], 0);
        }
    }
    hits.truncate(k);
}

#[inline]
fn nan_safe_less(a: &Scored, b: &Scored) -> bool {
    (a.score == b.score && a.id < b.id) || a.score > b.score
}

fn go_insertion_sort_scored(data: &mut [Scored], a: usize, b: usize) {
    for i in (a + 1)..b {
        let mut j = i;
        while j > a && nan_safe_less(&data[j], &data[j - 1]) {
            data.swap(j, j - 1);
            j -= 1;
        }
    }
}

fn go_swap_range_scored(data: &mut [Scored], a: usize, b: usize, n: usize) {
    for i in 0..n {
        data.swap(a + i, b + i);
    }
}

fn go_rotate_scored(data: &mut [Scored], a: usize, m: usize, b: usize) {
    let mut i = m - a;
    let mut j = b - m;
    while i != j {
        if i > j {
            go_swap_range_scored(data, m - i, m, j);
            i -= j;
        } else {
            go_swap_range_scored(data, m - i, m + j - i, i);
            j -= i;
        }
    }
    go_swap_range_scored(data, m - i, m, i);
}

fn go_sym_merge_scored(data: &mut [Scored], a: usize, m: usize, b: usize) {
    if m - a == 1 {
        let mut i = m;
        let mut j = b;
        while i < j {
            let h = i + (j - i) / 2;
            if nan_safe_less(&data[h], &data[a]) {
                i = h + 1;
            } else {
                j = h;
            }
        }
        for k in a..(i - 1) {
            data.swap(k, k + 1);
        }
        return;
    }
    if b - m == 1 {
        let mut i = a;
        let mut j = m;
        while i < j {
            let h = i + (j - i) / 2;
            if !nan_safe_less(&data[m], &data[h]) {
                i = h + 1;
            } else {
                j = h;
            }
        }
        let mut k = m;
        while k > i {
            data.swap(k, k - 1);
            k -= 1;
        }
        return;
    }

    let mid = a + (b - a) / 2;
    let n = mid + m;
    let (mut start, mut r) = if m > mid { (n - b, mid) } else { (a, m) };
    let p = n - 1;
    while start < r {
        let c = start + (r - start) / 2;
        if !nan_safe_less(&data[p - c], &data[c]) {
            start = c + 1;
        } else {
            r = c;
        }
    }
    let end = n - start;
    if start < m && m < end {
        go_rotate_scored(data, start, m, end);
    }
    if a < start && start < mid {
        go_sym_merge_scored(data, a, start, mid);
    }
    if mid < end && end < b {
        go_sym_merge_scored(data, mid, end, b);
    }
}

/// Exact 1:1 port of Go's `sort.SliceStable` (`stable_func` + `insertionSort_func` + `symMerge_func`)
/// so non-transitive `NaN` comparisons produce identical ordering to Go.
fn stable_sort_with_nan(hits: &mut [Scored]) {
    let n = hits.len();
    if n <= 1 {
        return;
    }
    let mut block_size = 20usize;
    let mut a = 0usize;
    let mut b = block_size;
    while b <= n {
        go_insertion_sort_scored(hits, a, b);
        a = b;
        b += block_size;
    }
    go_insertion_sort_scored(hits, a, n);

    while block_size < n {
        a = 0;
        b = 2 * block_size;
        while b <= n {
            go_sym_merge_scored(hits, a, a + block_size, b);
            a = b;
            b += 2 * block_size;
        }
        let m = a + block_size;
        if m < n {
            go_sym_merge_scored(hits, a, m, n);
        }
        block_size *= 2;
    }
}

pub(crate) fn rank(mut hits: Vec<Scored>, limit: usize) -> Vec<String> {
    let finite_order = hits.iter().all(|h| !h.score.is_nan());
    if finite_order {
        if limit > 0 && hits.len() > limit {
            top_scores(&mut hits, limit);
        }
        hits.sort_by(compare_score);
    } else {
        stable_sort_with_nan(&mut hits);
    }
    if hits.len() > limit {
        hits.truncate(limit);
    }
    hits.into_iter().map(|h| h.id).collect()
}

pub(crate) fn scored_ids(hits: &[Scored]) -> Vec<String> {
    hits.iter().map(|h| h.id.clone()).collect()
}

pub(crate) fn fused_hits(rankings: &[Vec<String>]) -> Vec<Scored> {
    let cap_hint: usize = rankings.iter().map(|r| r.len().min(200)).sum();
    let mut scores: HashMap<String, f64> = HashMap::with_capacity(cap_hint);
    let mut ids: Vec<String> = Vec::with_capacity(cap_hint);
    for ranking in rankings {
        let lim = ranking.len().min(200);
        for (i, id) in ranking[..lim].iter().enumerate() {
            if let Some(s) = scores.get_mut(id) {
                *s += 1.0 / (60.0 + i as f64);
            } else {
                ids.push(id.clone());
                scores.insert(id.clone(), 1.0 / (60.0 + i as f64));
            }
        }
    }
    ids.into_iter()
        .map(|id| {
            let score = scores[&id];
            Scored { id, score }
        })
        .collect()
}

pub(crate) fn fuse_ranked(rankings: &[Vec<String>]) -> Vec<Scored> {
    let mut hits = fused_hits(rankings);
    hits.sort_by(compare_score);
    hits
}

pub(crate) fn fuse(rankings: &[Vec<String>]) -> Vec<String> {
    scored_ids(&fuse_ranked(rankings))
}

#[derive(Debug, Clone)]
pub(crate) struct TermCount {
    pub token: String,
    pub count: usize,
}

#[derive(Debug)]
pub(crate) struct LexicalDoc {
    pub id: String,
    pub search_text: String,
    pub terms: Mutex<Vec<TermCount>>,
    pub length: usize,
}

impl Clone for LexicalDoc {
    fn clone(&self) -> Self {
        Self {
            id: self.id.clone(),
            search_text: self.search_text.clone(),
            terms: Mutex::new(self.terms.lock().clone()),
            length: self.length,
        }
    }
}

impl LexicalDoc {
    pub fn with_length(id: String, length: usize) -> Self {
        Self {
            id,
            search_text: String::new(),
            terms: Mutex::new(Vec::new()),
            length,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Posting {
    pub doc: u32,
    pub count: u32,
}

#[derive(Debug)]
pub(crate) struct LexicalIndex {
    pub docs: Vec<LexicalDoc>,
    pub df: Arc<HashMap<String, usize>>,
    pub total: usize,
    pub n: usize,
    pub postings: Option<HashMap<String, Vec<Posting>>>,
    pub parts: Vec<Arc<LexicalIndex>>,
}

impl LexicalIndex {
    pub fn new_from_docs(records: &[QueryDoc]) -> Self {
        let mut docs = Vec::with_capacity(records.len());
        let mut df: HashMap<String, usize> =
            HashMap::with_capacity((records.len() * 8 + 8).min(8192));
        let mut postings: HashMap<String, Vec<Posting>> =
            HashMap::with_capacity((records.len() * 8 + 8).min(8192));
        let mut total = 0usize;

        for (i, r) in records.iter().enumerate() {
            let doc_id = i as u32;
            let length = visit_lexical_tokens_unordered(&r.search_text, false, |token| {
                if let Some(list) = postings.get_mut(token) {
                    if let Some(last) = list.last_mut() {
                        if last.doc == doc_id {
                            last.count += 1;
                            return;
                        }
                    }
                    list.push(Posting {
                        doc: doc_id,
                        count: 1,
                    });
                    *df.entry(token.to_string()).or_insert(0) += 1;
                } else {
                    postings.insert(
                        token.to_string(),
                        vec![Posting {
                            doc: doc_id,
                            count: 1,
                        }],
                    );
                    df.insert(token.to_string(), 1);
                }
            });
            docs.push(LexicalDoc {
                id: r.id.clone(),
                search_text: r.search_text.clone(),
                terms: Mutex::new(Vec::new()),
                length,
            });
            total += length;
        }

        Self {
            docs,
            df: Arc::new(df),
            total,
            n: records.len(),
            postings: Some(postings),
            parts: Vec::new(),
        }
    }

    #[cfg(test)]
    pub fn search(&self, query: &str) -> Vec<String> {
        self.search_n(query, self.n)
    }

    pub fn search_n(&self, query: &str, limit: usize) -> Vec<String> {
        rank(self.hits(query), limit)
    }

    pub fn hits(&self, query: &str) -> Vec<Scored> {
        let q_tokens = tokens(query);
        let mut terms = Vec::with_capacity(q_tokens.len());
        let mut seen = HashSet::with_capacity(q_tokens.len());
        for t in q_tokens {
            if seen.insert(t.clone()) {
                terms.push(t);
            }
        }
        if terms.is_empty() {
            return Vec::new();
        }
        let n = self.n as f64;
        let average = if n > 0.0 {
            self.total as f64 / n
        } else {
            1.0
        };

        if self.postings.is_some() {
            let cap = self.potential_hits(&terms);
            let mut hits = Vec::with_capacity(cap);
            self.append_posting_scores(&mut hits, &terms, n, average, &self.df);
            return hits;
        }
        if !self.parts.is_empty() {
            let cap: usize = self.parts.iter().map(|p| p.potential_hits(&terms)).sum();
            let mut hits = Vec::with_capacity(cap);
            for part in &self.parts {
                part.append_posting_scores(&mut hits, &terms, n, average, &self.df);
            }
            return hits;
        }
        Vec::new()
    }

    fn potential_hits(&self, terms: &[String]) -> usize {
        let Some(postings) = &self.postings else {
            return 0;
        };
        let mut potential = 0usize;
        for token in terms {
            let len = postings.get(token).map(|l| l.len()).unwrap_or(0);
            potential += len.min(self.docs.len().saturating_sub(potential));
            if potential == self.docs.len() {
                break;
            }
        }
        potential
    }

    fn append_posting_scores(
        &self,
        hits: &mut Vec<Scored>,
        terms: &[String],
        n: f64,
        average: f64,
        df_counts: &HashMap<String, usize>,
    ) {
        let Some(postings) = &self.postings else {
            return;
        };
        let potential = self.potential_hits(terms);
        if potential == 0 {
            return;
        }
        if potential < self.docs.len() / 8 {
            self.append_sparse_scores(hits, terms, n, average, df_counts, potential, postings);
            return;
        }
        let mut scores = vec![0.0f64; self.docs.len()];
        let scaled: Vec<f64> = self
            .docs
            .iter()
            .map(|doc| 1.2 * (0.25 + 0.75 * (doc.length as f64) / average))
            .collect();
        for token in terms {
            let df = df_counts.get(token).copied().unwrap_or(0) as f64;
            let idf = js_log(1.0 + (n - df + 0.5) / (df + 0.5));
            if let Some(list) = postings.get(token) {
                for p in list {
                    let tf = p.count as f64;
                    scores[p.doc as usize] += idf * (tf * 2.2) / (tf + scaled[p.doc as usize]);
                }
            }
        }
        for (i, score) in scores.into_iter().enumerate() {
            if score > 0.0 {
                hits.push(Scored {
                    id: self.docs[i].id.clone(),
                    score,
                });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn append_sparse_scores(
        &self,
        hits: &mut Vec<Scored>,
        terms: &[String],
        n: f64,
        average: f64,
        df_counts: &HashMap<String, usize>,
        capacity: usize,
        postings: &HashMap<String, Vec<Posting>>,
    ) {
        let mut scores: HashMap<u32, f64> = HashMap::with_capacity(capacity);
        for token in terms {
            let df = df_counts.get(token).copied().unwrap_or(0) as f64;
            let idf = js_log(1.0 + (n - df + 0.5) / (df + 0.5));
            if let Some(list) = postings.get(token) {
                for p in list {
                    let tf = p.count as f64;
                    let scaled =
                        1.2 * (0.25 + 0.75 * (self.docs[p.doc as usize].length as f64) / average);
                    *scores.entry(p.doc).or_insert(0.0) += idf * (tf * 2.2) / (tf + scaled);
                }
            }
        }
        for (pos, score) in scores {
            if score > 0.0 {
                hits.push(Scored {
                    id: self.docs[pos as usize].id.clone(),
                    score,
                });
            }
        }
    }

    pub fn feedback(&self, ids: &[String], query: &str) -> Vec<String> {
        if ids.is_empty() {
            return Vec::new();
        }
        let exclude: HashSet<String> = tokens(query).into_iter().collect();
        let wanted: HashSet<&str> = ids.iter().map(|s| s.as_str()).collect();
        let mut docs_map: HashMap<&str, &LexicalDoc> = HashMap::with_capacity(ids.len());
        for doc in &self.docs {
            if wanted.contains(doc.id.as_str()) {
                docs_map.insert(doc.id.as_str(), doc);
                if docs_map.len() == wanted.len() {
                    break;
                }
            }
        }

        let mut scores: HashMap<String, f64> = HashMap::new();
        let mut order: Vec<String> = Vec::new();

        for id in ids {
            let Some(&doc) = docs_map.get(id.as_str()) else {
                continue;
            };
            let mut terms_guard = doc.terms.lock();
            if terms_guard.is_empty() && !doc.search_text.is_empty() {
                let tok_buf = scan_all_tokens(&doc.search_text, false);
                let mut tf: HashMap<String, usize> = HashMap::with_capacity(tok_buf.len());
                let mut doc_order: Vec<String> = Vec::new();
                for tok in tok_buf {
                    let entry = tf.entry(tok.clone()).or_insert(0);
                    if *entry == 0 {
                        doc_order.push(tok);
                    }
                    *entry += 1;
                }
                *terms_guard = doc_order
                    .into_iter()
                    .map(|tok| {
                        let count = tf[&tok];
                        TermCount { token: tok, count }
                    })
                    .collect();
            }
            for term in terms_guard.iter() {
                let token = &term.token;
                if !feedback_token(token, &exclude) {
                    continue;
                }
                if !scores.contains_key(token) {
                    order.push(token.clone());
                }
                let df = self.df.get(token).copied().unwrap_or(0) as f64;
                let add = (term.count as f64) * js_log(1.0 + (self.n as f64) / (df + 0.5));
                *scores.entry(token.clone()).or_insert(0.0) += add;
            }
        }

        let hits: Vec<Scored> = order
            .into_iter()
            .map(|t| {
                let s = scores[&t];
                Scored { id: t, score: s }
            })
            .collect();
        rank(hits, 10)
    }
}

fn is_ascii_all_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

fn feedback_token(token: &str, exclude: &HashSet<String>) -> bool {
    !exclude.contains(token)
        && !is_lexical_stop(token)
        && !is_ascii_all_digits(token)
        && (token.len() >= 3 || contains_any_han_rune(token))
}

#[derive(Debug)]
pub(crate) struct PreparedLexical {
    pub owner: Arc<QuerySelection>,
    pub index: Arc<LexicalIndex>,
    pub remainder: Arc<QuerySelection>,
    pub positions: Vec<isize>,
}

struct TokenStatistic {
    df: usize,
    last: i64,
    postings: Vec<Posting>,
}

#[inline]
fn bits_len(x: usize) -> usize {
    (usize::BITS - x.leading_zeros()) as usize
}

fn prepare_lexical_subset(
    v: &Arc<QuerySelection>,
) -> Option<(
    Vec<LexicalDoc>,
    Arc<QuerySelection>,
    Vec<isize>,
)> {
    let pref_lim = v.prefix_limit();
    if pref_lim == 0 || !v.ready {
        return None;
    }
    let mut order: Vec<usize> = (0..v.docs.len()).collect();
    order.sort_by(|&i, &j| {
        v.docs[j]
            .token_count
            .cmp(&v.docs[i].token_count)
            .then_with(|| i.cmp(&j))
    });
    let mut positions = vec![-1isize; v.docs.len()];
    let mut docs = Vec::with_capacity(pref_lim);
    for (pos, &original) in order[..pref_lim].iter().enumerate() {
        let r = &v.docs[original];
        positions[original] = pos as isize;
        docs.push(LexicalDoc::with_length(
            r.id.clone(),
            r.token_count.max(0) as usize,
        ));
    }
    let mut tail = Vec::with_capacity(v.docs.len().saturating_sub(pref_lim));
    for (i, r) in v.docs.iter().enumerate() {
        if positions[i] < 0 {
            tail.push(r.clone());
        }
    }
    Some((docs, Arc::new(QuerySelection::new(tail)), positions))
}

impl Store {
    pub fn start_runtime(&self) -> StoreResult<RuntimeHandle> {
        if self.unchanged.is_some() {
            return Err(StoreError::other("a reader store runs no query runtime"));
        }
        if self
            .running
            .compare_exchange(false, true, AtomicOrdering::AcqRel, AtomicOrdering::Acquire)
            .is_err()
        {
            return Err(StoreError::other("records runtime is already running"));
        }

        let path = self.path.clone();
        let unified = self.unified;
        let pool_res = if unified {
            ConnPool::new(8, move || open_unified_reader_conn(&path))
        } else {
            ConnPool::new(4, move || open_records_conn(&path, true))
        };
        let readers = match pool_res {
            Ok(p) => Arc::new(p),
            Err(e) => {
                self.running.store(false, AtomicOrdering::Release);
                return Err(e);
            }
        };

        let cache = Arc::new(QueryCache::new());
        *self.runtime_readers.lock() = Some(Arc::clone(&readers));
        *self.index_state.cache.lock() = Some(Arc::clone(&cache));

        let signal = Arc::new(WorkerSignal::new_woken());
        let signal_worker = Arc::clone(&signal);
        let store_worker = self.clone();
        let join = std::thread::Builder::new()
            .name("hz-lexical-worker".to_string())
            .spawn(move || {
                store_worker.run_lexical_worker(signal_worker);
            })
            .map_err(|e| {
                *self.runtime_readers.lock() = None;
                *self.index_state.cache.lock() = None;
                readers.close();
                self.running.store(false, AtomicOrdering::Release);
                StoreError::Io(e)
            })?;

        let id = self
            .index_state
            .next_runtime_id
            .fetch_add(1, AtomicOrdering::Relaxed)
            + 1;
        *self.index_state.runtime.lock() = Some(ActiveRuntime {
            id,
            signal,
            join: Some(join),
            readers,
            cache,
        });

        let store_stop = self.clone();
        Ok(RuntimeHandle::new(move || {
            store_stop.stop_runtime(Some(id));
        }))
    }

    fn stop_runtime(&self, expected_id: Option<u64>) {
        let taken = {
            let mut guard = self.index_state.runtime.lock();
            match (&*guard, expected_id) {
                (Some(rt), Some(id)) if rt.id != id => None,
                (Some(_), _) => guard.take(),
                (None, _) => None,
            }
        };
        let Some(mut rt) = taken else {
            return;
        };

        rt.signal.stop();
        if let Some(join) = rt.join.take() {
            if join.thread().id() != std::thread::current().id() {
                let _ = join.join();
            }
        }
        rt.readers.close();
        {
            let mut rr = self.runtime_readers.lock();
            if rr.as_ref().is_some_and(|p| Arc::ptr_eq(p, &rt.readers)) {
                *rr = None;
            }
        }
        {
            let mut cg = self.index_state.cache.lock();
            if cg.as_ref().is_some_and(|c| Arc::ptr_eq(c, &rt.cache)) {
                *cg = None;
            }
        }
        self.vector_cache.lock().clear();
        self.running.store(false, AtomicOrdering::Release);
    }

    fn run_lexical_worker(&self, signal: Arc<WorkerSignal>) {
        while signal.wait_for_wake() {
            self.prepare_queries(&signal);
        }
    }

    fn prepare_queries(&self, signal: &WorkerSignal) {
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let err = self.build_lexical().and_then(|()| self.prepare_snapshot());
            if let Err(e) = err {
                if !signal.is_stopped() {
                    self.report_runtime_error(&format!("records query preparation: {e}"));
                }
            }
        }));
        if let Err(payload) = res {
            let msg = if let Some(&s) = payload.downcast_ref::<&str>() {
                s.to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "unknown panic".to_string()
            };
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.report_runtime_error(&format!("records query preparation panicked: {msg}"));
            }));
        }
    }

    pub(crate) fn wake_lexical(&self) {
        if let Some(rt) = self.index_state.runtime.lock().as_ref() {
            rt.signal.wake();
        }
    }

    pub(crate) fn on_after_put(&self) {
        self.wake_lexical();
    }

    pub(crate) fn on_before_close(&self) {
        self.stop_runtime(None);
    }

    pub fn catch_up_lexical(&self) -> StoreResult<()> {
        if self.cache().is_none() {
            return Ok(());
        }
        self.build_lexical()
    }

    pub(crate) fn build_lexical(&self) -> StoreResult<()> {
        if !self.fts || self.readonly {
            return Ok(());
        }
        let mut changed = false;
        loop {
            let batch: Vec<(i64, String)> = {
                let conn = self.read_conn()?;
                let last: i64 = conn.query_row(
                    "SELECT COALESCE(MAX(version_id),0) FROM lexical_documents",
                    [],
                    |r| r.get(0),
                )?;
                let mut stmt = conn.prepare(
                    "SELECT rowid, search_text FROM record_versions WHERE rowid>?1 ORDER BY rowid LIMIT 512",
                )?;
                let mut rows = stmt.query(params![last])?;
                let mut out = Vec::new();
                while let Some(row) = rows.next()? {
                    out.push((row.get(0)?, row.get(1)?));
                }
                out
            };
            if batch.is_empty() {
                break;
            }
            let mut prepared_batch: Vec<(i64, String, i64)> = Vec::with_capacity(batch.len());
            for (version_id, search_text) in batch {
                let toks = tokens(&search_text);
                let mut token_count = toks.len() as i64;
                if toks.iter().any(|t| t.len() > 32768) {
                    token_count = -2;
                }
                let joined = toks.join(" ");
                prepared_batch.push((version_id, joined, token_count));
            }
            self.save_lexical(&prepared_batch)?;
            changed = true;
        }

        if changed {
            if let Some(c) = self.cache() {
                let mut st = c.mu.lock();
                st.lexical_build += 1;
                st.snapshot_hash.clear();
                st.snapshot = None;
                st.indexes.clear();
                st.order.clear();
                st.documents = 0;
                st.clear_selections();
            }
        }
        Ok(())
    }

    fn save_lexical(&self, batch: &[(i64, String, i64)]) -> StoreResult<()> {
        let mut conn = self.db.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        {
            let mut docs_stmt =
                tx.prepare("INSERT OR IGNORE INTO lexical_documents VALUES(?1,?2,?3)")?;
            let mut fts_stmt =
                tx.prepare("INSERT INTO lexical_fts(rowid,tokens) VALUES(?1,?2)")?;
            for (version_id, joined, token_count) in batch {
                let n = docs_stmt.execute(params![version_id, joined, token_count])?;
                if n == 0 {
                    continue;
                }
                if n != 1 {
                    return Err(StoreError::other(
                        "invalid lexical document insert cardinality",
                    ));
                }
                fts_stmt.execute(params![version_id, joined])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub(crate) fn selection_lexical(
        &self,
        v: &QuerySelection,
        query: &str,
        reference: Option<&PreparedLexical>,
    ) -> StoreResult<Option<Arc<LexicalIndex>>> {
        if !self.fts || !v.ready {
            self.wake_lexical();
            return Ok(None);
        }
        let mut wanted: HashSet<String> = HashSet::new();
        let mut terms: Vec<String> = Vec::new();
        for token in tokens(query) {
            if token.len() > 32768 {
                return Ok(None);
            }
            if wanted.insert(token.clone()) {
                terms.push(format!("\"{token}\""));
            }
        }
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut postings: HashMap<String, Vec<Posting>> = HashMap::new();
        if terms.is_empty() {
            return Ok(Some(Arc::new(LexicalIndex {
                docs: Vec::new(),
                df: Arc::new(df),
                total: v.total,
                n: v.docs.len(),
                postings: Some(postings),
                parts: Vec::new(),
            })));
        }

        let mut match_expr = terms.join(" OR ");
        let mut docs_cap = 0usize;
        if let Some(ref_prep) = reference {
            let frequency: usize = wanted
                .iter()
                .map(|tok| ref_prep.index.df.get(tok).copied().unwrap_or(0))
                .sum();
            docs_cap = v.docs.len().min(frequency);
            if frequency > v.docs.len() / 4
                || ref_prep.owner.last > 2 * (ref_prep.owner.docs.len() as i64)
            {
                match_expr.clear();
            }
        }

        let mut docs = Vec::with_capacity(docs_cap);
        self.selection_tokens(v, &match_expr, |version, text| {
            let mut tf: HashMap<&str, u32> = HashMap::new();
            for token in text.split(' ') {
                if !token.is_empty() && wanted.contains(token) {
                    *tf.entry(token).or_insert(0) += 1;
                }
            }
            if tf.is_empty() {
                return;
            }
            let Some(&doc_idx) = v.wanted.get(&version) else {
                return;
            };
            let r = &v.docs[doc_idx];
            let pos = docs.len() as u32;
            docs.push(LexicalDoc::with_length(
                r.id.clone(),
                r.token_count.max(0) as usize,
            ));
            for (token, count) in tf {
                *df.entry(token.to_string()).or_insert(0) += 1;
                postings
                    .entry(token.to_string())
                    .or_default()
                    .push(Posting { doc: pos, count });
            }
        })?;

        Ok(Some(Arc::new(LexicalIndex {
            docs,
            df: Arc::new(df),
            total: v.total,
            n: v.docs.len(),
            postings: Some(postings),
            parts: Vec::new(),
        })))
    }

    pub(crate) fn query_lexical(
        &self,
        hash: &str,
        req: &QueryRequest,
        derived_gen: &str,
        v: &Arc<QuerySelection>,
        query: &str,
    ) -> StoreResult<Option<Arc<LexicalIndex>>> {
        let key = format!("{}\npostings:{query}", search_key(hash, req, derived_gen));
        if let Some(c) = self.cache() {
            let (cached_idx, prepared) = {
                let st = c.mu.lock();
                (st.indexes.get(&key).cloned(), st.prepared.clone())
            };
            if let Some(idx) = cached_idx {
                return Ok(Some(idx));
            }
            if let Some(ref prep) = prepared {
                if Arc::ptr_eq(&prep.owner, v) {
                    if prep.remainder.docs.is_empty() {
                        return Ok(Some(Arc::clone(&prep.index)));
                    }
                    let Some(tail) = self.selection_lexical(&prep.remainder, query, Some(prep))?
                    else {
                        return Ok(None);
                    };
                    return Ok(Some(Arc::new(LexicalIndex {
                        docs: Vec::new(),
                        df: Arc::clone(&prep.index.df),
                        total: v.total,
                        n: v.docs.len(),
                        postings: None,
                        parts: vec![Arc::clone(&prep.index), tail],
                    })));
                }
                if v.ready {
                    return self.filtered_prepared(v, query, prep);
                }
            }
        }

        let Some(index) = self.selection_lexical(v, query, None)? else {
            return Ok(None);
        };
        if let Some(c) = self.cache() {
            if index.docs.len() <= 150_000 {
                let mut st = c.mu.lock();
                let cap = st.lexical_capacity();
                if st.snapshot_hash == hash
                    && !st.indexes.contains_key(&key)
                    && index.docs.len() <= cap
                {
                    while st.order.len() >= 256 || st.documents + index.docs.len() > cap {
                        if st.order.is_empty() {
                            break;
                        }
                        let oldest = st.order.remove(0);
                        if let Some(old_idx) = st.indexes.remove(&oldest) {
                            st.documents = st.documents.saturating_sub(old_idx.docs.len());
                        }
                    }
                    st.documents += index.docs.len();
                    st.indexes.insert(key.clone(), Arc::clone(&index));
                    st.order.push(key);
                }
            }
        }
        Ok(Some(index))
    }

    fn filtered_prepared(
        &self,
        v: &Arc<QuerySelection>,
        query: &str,
        p: &PreparedLexical,
    ) -> StoreResult<Option<Arc<LexicalIndex>>> {
        let terms = tokens(query);
        let mut seen = HashSet::new();
        let mut frequency = 0usize;
        let mut probes = 0usize;
        let p_postings = p.index.postings.as_ref();
        for token in &terms {
            if seen.insert(token.clone()) {
                frequency += p.index.df.get(token).copied().unwrap_or(0);
                let count = p_postings
                    .and_then(|m| m.get(token))
                    .map(|l| l.len())
                    .unwrap_or(0);
                probes += count.min(v.docs.len().saturating_mul(bits_len(count)));
            }
        }
        if (v.docs.len() > 2048 && frequency < v.docs.len()) || probes > v.total {
            return self.selection_lexical(v, query, Some(p));
        }

        let mut base_docs = Vec::new();
        let mut slots: HashMap<u32, u32> = HashMap::new();
        let mut slot_list: Vec<(u32, u32)> = Vec::new();
        let mut tail: Vec<QueryDoc> = Vec::new();

        for r in &v.docs {
            match p.owner.wanted.get(&r.version_id) {
                Some(&original) if p.positions[original] >= 0 => {
                    let cached = p.positions[original] as usize;
                    let local = base_docs.len() as u32;
                    slots.insert(cached as u32, local);
                    slot_list.push((cached as u32, local));
                    base_docs.push(p.index.docs[cached].clone());
                }
                _ => tail.push(r.clone()),
            }
        }
        if slots.is_empty() {
            return self.selection_lexical(v, query, Some(p));
        }

        let mut base_df: HashMap<String, usize> = HashMap::new();
        let mut base_postings: HashMap<String, Vec<Posting>> = HashMap::new();
        seen.clear();
        if let Some(p_map) = p_postings {
            for token in &terms {
                if !seen.insert(token.clone()) {
                    continue;
                }
                let Some(posts) = p_map.get(token) else {
                    continue;
                };
                if slots.len().saturating_mul(bits_len(posts.len())) < posts.len() {
                    let list = base_postings.entry(token.clone()).or_default();
                    for &(cached, local) in &slot_list {
                        if let Ok(at) = posts.binary_search_by(|a| a.doc.cmp(&cached)) {
                            list.push(Posting {
                                doc: local,
                                count: posts[at].count,
                            });
                            *base_df.entry(token.clone()).or_insert(0) += 1;
                        }
                    }
                } else {
                    let list = base_postings.entry(token.clone()).or_default();
                    for post in posts {
                        if let Some(&local) = slots.get(&post.doc) {
                            list.push(Posting {
                                doc: local,
                                count: post.count,
                            });
                            *base_df.entry(token.clone()).or_insert(0) += 1;
                        }
                    }
                }
            }
        }

        let base = Arc::new(LexicalIndex {
            docs: base_docs,
            df: Arc::new(HashMap::new()),
            total: 0,
            n: 0,
            postings: Some(base_postings),
            parts: Vec::new(),
        });
        let mut parts = vec![base];
        if !tail.is_empty() {
            let tail_sel = QuerySelection::new(tail);
            let Some(other) = self.selection_lexical(&tail_sel, query, Some(p))? else {
                return Ok(None);
            };
            for (token, &cnt) in other.df.iter() {
                *base_df.entry(token.clone()).or_insert(0) += cnt;
            }
            parts.push(other);
        }

        Ok(Some(Arc::new(LexicalIndex {
            docs: Vec::new(),
            df: Arc::new(base_df),
            total: v.total,
            n: v.docs.len(),
            postings: None,
            parts,
        })))
    }

    pub(crate) fn build_statistics(
        &self,
        v: &Arc<QuerySelection>,
    ) -> StoreResult<(Arc<HashMap<String, usize>>, Option<Arc<PreparedLexical>>)> {
        let mut subset = prepare_lexical_subset(v);
        let mut terms: HashMap<String, TokenStatistic> = HashMap::new();

        self.selection_tokens(v, "", |version, text| {
            let pos: isize = match &subset {
                Some((_, _, positions)) => v
                    .wanted
                    .get(&version)
                    .map(|&idx| positions[idx])
                    .unwrap_or(-1),
                None => -1,
            };
            for token in text.split(' ') {
                if token.is_empty() {
                    continue;
                }
                let stat = if let Some(st) = terms.get_mut(token) {
                    st
                } else {
                    terms.entry(token.to_string()).or_insert(TokenStatistic {
                        df: 0,
                        last: 0,
                        postings: Vec::new(),
                    })
                };
                if stat.last != version {
                    stat.df += 1;
                    stat.last = version;
                }
                if pos >= 0 {
                    let p_doc = pos as u32;
                    if let Some(last) = stat.postings.last_mut() {
                        if last.doc == p_doc {
                            last.count += 1;
                            continue;
                        }
                    }
                    stat.postings.push(Posting {
                        doc: p_doc,
                        count: 1,
                    });
                }
            }
        })?;

        let mut df: HashMap<String, usize> = HashMap::with_capacity(terms.len());
        let mut postings_map: HashMap<String, Vec<Posting>> = HashMap::new();
        let has_subset = subset.is_some();

        for (token, mut stat) in terms {
            df.insert(token.clone(), stat.df);
            if has_subset && !stat.postings.is_empty() {
                stat.postings.sort_by_key(|p| p.doc);
                postings_map.insert(token, stat.postings);
            }
        }

        let df_arc = Arc::new(df);
        let prepared = subset.take().map(|(docs, remainder, positions)| {
            Arc::new(PreparedLexical {
                owner: Arc::clone(v),
                index: Arc::new(LexicalIndex {
                    docs,
                    df: Arc::clone(&df_arc),
                    total: v.total,
                    n: v.docs.len(),
                    postings: Some(postings_map),
                    parts: Vec::new(),
                }),
                remainder,
                positions,
            })
        });

        Ok((df_arc, prepared))
    }

    pub(crate) fn keep_prepared(
        &self,
        v: &Arc<QuerySelection>,
        prepared: Arc<PreparedLexical>,
    ) {
        let Some(c) = self.cache() else {
            return;
        };
        let mut st = c.mu.lock();
        if !st
            .all_selection
            .as_ref()
            .is_some_and(|all| Arc::ptr_eq(all, v))
        {
            return;
        }
        while st.documents + prepared.index.docs.len() > 150_000 && !st.order.is_empty() {
            let oldest = st.order.remove(0);
            if let Some(old_idx) = st.indexes.remove(&oldest) {
                st.documents = st.documents.saturating_sub(old_idx.docs.len());
            }
        }
        st.prepared = Some(prepared);
    }

    pub(crate) fn selection_feedback(
        &self,
        v: &Arc<QuerySelection>,
        ids: &[String],
    ) -> StoreResult<Arc<LexicalIndex>> {
        let mut top = Vec::new();
        for id in ids {
            if let Some(&pos) = v.by_id.get(id) {
                top.push(v.docs[pos].clone());
            }
        }
        let mut index = LexicalIndex::new_from_docs(&top);
        index.n = v.docs.len();
        if top.is_empty() {
            return Ok(Arc::new(index));
        }
        let df = self.selection_df(v)?;
        index.df = df;
        Ok(Arc::new(index))
    }

    pub(crate) fn lexical_for_docs(
        &self,
        hash: &str,
        req: &QueryRequest,
        derived_gen: &str,
        docs: &[QueryDoc],
    ) -> StoreResult<Arc<LexicalIndex>> {
        let Some(c) = self.cache() else {
            return Ok(Arc::new(LexicalIndex::new_from_docs(docs)));
        };
        let current = {
            let conn = self.read_conn()?;
            resolve_revision(&conn, "")?.1
        };
        let key = search_key(hash, req, derived_gen);
        {
            let mut st = c.mu.lock();
            if st.current != current {
                st.current = current.clone();
                st.indexes.clear();
                st.order.clear();
                st.documents = 0;
                st.snapshot_hash.clear();
                st.snapshot = None;
                st.clear_selections();
            }
            if let Some(existing) = st.indexes.get(&key) {
                return Ok(Arc::clone(existing));
            }
        }
        let index = Arc::new(LexicalIndex::new_from_docs(docs));
        if docs.len() > 150_000 {
            return Ok(index);
        }
        let mut st = c.mu.lock();
        if st.current != current {
            return Ok(index);
        }
        let cap = st.lexical_capacity();
        if docs.len() > cap {
            return Ok(index);
        }
        if let Some(existing) = st.indexes.get(&key) {
            return Ok(Arc::clone(existing));
        }
        while st.documents + docs.len() > cap && !st.order.is_empty() {
            let oldest = st.order.remove(0);
            if let Some(old_idx) = st.indexes.remove(&oldest) {
                st.documents = st.documents.saturating_sub(old_idx.docs.len());
            }
        }
        st.documents += docs.len();
        st.indexes.insert(key.clone(), Arc::clone(&index));
        st.order.push(key);
        Ok(index)
    }

    pub fn lexical_scores(
        &self,
        revision_hash: &str,
        scope: Scope,
        queries: &[String],
        ids: &[Vec<String>],
    ) -> StoreResult<Vec<Vec<f64>>> {
        if ids.len() != queries.len() {
            return Err(StoreError::other(format!(
                "lexical scores take one id list per query: {} lists for {} queries",
                ids.len(),
                queries.len()
            )));
        }
        let (rev, hash) = {
            let conn = self.read_conn()?;
            resolve_revision(&conn, revision_hash)?
        };
        let all = self.load_query_records(rev, &hash)?;
        let req = QueryRequest {
            scope,
            ..Default::default()
        };
        let cands = candidates(&all, &req, None::<&ResolvedScope>, "", true);
        let index = LexicalIndex::new_from_docs(&cands);
        let mut out = Vec::with_capacity(queries.len());
        for (i, query) in queries.iter().enumerate() {
            let hits = index.hits(&lower_text(query));
            let mut scores: HashMap<&str, f64> = HashMap::with_capacity(hits.len());
            for hit in &hits {
                scores.insert(hit.id.as_str(), hit.score);
            }
            let row: Vec<f64> = ids[i]
                .iter()
                .map(|id| scores.get(id.as_str()).copied().unwrap_or(0.0))
                .collect();
            out.push(row);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::open_unified;
    use crate::types::{PutRequest, Upsert};
    use serde_json::{json, Map as JsonMap};
    use std::time::{Duration, Instant};

    fn sample_upsert(id: &str, text: &str) -> Upsert {
        let rec = json!({
            "id": id,
            "kind": "note",
            "scope": "global",
            "state": "active",
            "version": 1,
            "title": id,
            "content": text,
            "createdAt": "2026-10-19T00:00:00Z"
        });
        Upsert {
            record_json: rec.to_string(),
            search_text: text.to_string(),
            vector_text: text.to_string(),
        }
    }

    #[test]
    fn test_fts5_catch_up_lexical_native_bm25_and_runtime_worker() {
        let dir = std::env::temp_dir().join(format!("hz-lex-test-{}", uuid::Uuid::new_v4()));
        let store = open_unified(&dir, false).expect("open store");

        let upserts = vec![
            sample_upsert("a", "the weather was nice"),
            sample_upsert("b", "rome rome flights booked"),
            sample_upsert("c", "a hotel in rome"),
        ];
        let rev = store
            .put(PutRequest {
                upsert: upserts,
                ..Default::default()
            })
            .expect("put");

        // Without runtime, catch_up_lexical is a no-op and bm25 falls back to words.
        store.catch_up_lexical().expect("noop catchup");
        let count_before: i64 = store
            .write_db()
            .lock()
            .query_row("SELECT count(*) FROM lexical_documents", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count_before, 0);

        let mut in_bm25 = JsonMap::new();
        in_bm25.insert("query".into(), json!("rome flights"));
        in_bm25.insert("match".into(), json!("bm25"));
        let res_fallback = store
            .query(QueryRequest {
                revision: rev.clone(),
                input: in_bm25.clone(),
                ..Default::default()
            })
            .expect("fallback query");
        assert_eq!(res_fallback.ids, vec!["b", "c"]);

        // Start runtime: background worker or catch_up_lexical populates FTS5.
        let rt = store.start_runtime().expect("start runtime");
        assert!(store.start_runtime().is_err(), "second runtime must fail");

        store.catch_up_lexical().expect("catch up");
        let count_after: i64 = store
            .write_db()
            .lock()
            .query_row("SELECT count(*) FROM lexical_documents", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count_after, 3);

        let res_fts = store
            .query(QueryRequest {
                revision: rev.clone(),
                input: in_bm25,
                ..Default::default()
            })
            .expect("fts bm25 query");
        assert_eq!(res_fts.ids, vec!["b", "c"]);

        // A new put wakes background worker automatically.
        let _rev2 = store
            .put(PutRequest {
                upsert: vec![sample_upsert("d", "dog auth-token local_cache read:scope 汉字 猫 ⺀𰀀 İskender WİTH")],
                ..Default::default()
            })
            .expect("put d");
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            let cnt: i64 = store
                .write_db()
                .lock()
                .query_row("SELECT count(*) FROM lexical_documents", [], |r| r.get(0))
                .unwrap();
            if cnt == 4 {
                break;
            }
            assert!(Instant::now() < deadline, "worker did not index put");
            std::thread::sleep(Duration::from_millis(2));
        }

        // Verify lexical_scores matches words ranking.
        let scores = store
            .lexical_scores(
                &rev,
                Scope::default(),
                &["rome flights".to_string()],
                &[vec!["b".to_string(), "c".to_string(), "a".to_string(), "missing".to_string()]],
            )
            .expect("lexical_scores");
        assert_eq!(scores.len(), 1);
        assert!(scores[0][0] > scores[0][1] && scores[0][1] > 0.0);
        assert_eq!(scores[0][2], 0.0);
        assert_eq!(scores[0][3], 0.0);

        rt.stop();
        let _ = store.close();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_read_token_versions_preserves_64bit_integer_ids() {
        let dir = std::env::temp_dir().join(format!("hz-int64-test-{}", uuid::Uuid::new_v4()));
        let store = open_unified(&dir, false).expect("open store");
        let want: HashMap<i64, String> = HashMap::from([
            (1, "first".to_string()),
            ((1i64 << 53) + 1, "beyond_float64".to_string()),
            (i64::MAX, "last".to_string()),
        ]);
        let mut ids = vec![-1i64];
        {
            let conn = store.write_db().lock();
            for (&ver, text) in &want {
                conn.execute(
                    "INSERT INTO lexical_documents VALUES(?1,?2,1)",
                    params![ver, text],
                )
                .unwrap();
                ids.push(ver);
            }
        }
        let mut got = HashMap::new();
        store
            .read_token_versions(&ids, |ver, text| {
                got.insert(ver, text.to_string());
            })
            .expect("read_token_versions");
        assert_eq!(got, want);
        let _ = store.close();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_long_token_fallback_and_worker_panic_survival() {
        let dir = std::env::temp_dir().join(format!("hz-longtok-test-{}", uuid::Uuid::new_v4()));
        let store = open_unified(&dir, false).expect("open store");
        let long_tok = "a".repeat(33_000);
        let rev = store
            .put(PutRequest {
                upsert: vec![
                    sample_upsert("a", &long_tok),
                    sample_upsert("b", "short"),
                ],
                ..Default::default()
            })
            .expect("put");
        store.build_lexical().expect("build lexical");

        let mut in_map = JsonMap::new();
        in_map.insert("query".into(), json!(long_tok));
        in_map.insert("match".into(), json!("words"));
        let res = store
            .query(QueryRequest {
                revision: rev,
                input: in_map,
                ..Default::default()
            })
            .expect("query long token");
        assert_eq!(res.ids, vec!["a"]);

        // Test runtime logger & worker panic survival:
        let logged: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let logged_c = Arc::clone(&logged);
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let calls_c = Arc::clone(&calls);
        store.set_logger(Some(Arc::new(move |msg| {
            if calls_c.fetch_add(1, AtomicOrdering::SeqCst) == 0 {
                panic!("logger bug");
            }
            logged_c.lock().push(msg.to_string());
        })));

        let rt = store.start_runtime().expect("start runtime");
        // Close runtime reader pool under worker so next put triggers build error -> logger panic -> panic report!
        if let Some(pool) = store.runtime_readers.lock().as_ref() {
            pool.close();
        }
        store
            .put(PutRequest {
                upsert: vec![sample_upsert("c", "dog")],
                ..Default::default()
            })
            .expect("put c");

        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            if logged
                .lock()
                .iter()
                .any(|m| m.starts_with("records query preparation panicked: logger bug"))
            {
                break;
            }
            assert!(Instant::now() < deadline, "panic was not reported");
            std::thread::sleep(Duration::from_millis(5));
        }

        // Next put proves worker thread survived the panic!
        store
            .put(PutRequest {
                upsert: vec![sample_upsert("d", "cat")],
                ..Default::default()
            })
            .expect("put d");
        let deadline2 = Instant::now() + Duration::from_secs(3);
        loop {
            if logged
                .lock()
                .iter()
                .any(|m| m.starts_with("records query preparation: "))
            {
                break;
            }
            assert!(Instant::now() < deadline2, "worker died after panic");
            std::thread::sleep(Duration::from_millis(5));
        }

        rt.stop();
        let _ = store.close();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_nan_safe_rank_matches_go_stable_sort() {
        let hits = vec![
            Scored {
                id: "b".into(),
                score: 1.0,
            },
            Scored {
                id: "c".into(),
                score: f64::NAN,
            },
            Scored {
                id: "a".into(),
                score: 1.0,
            },
            Scored {
                id: "d".into(),
                score: -1.0,
            },
        ];
        let ranked = rank(hits, 10);
        assert_eq!(ranked, vec!["b", "c", "a", "d"]);
        assert_eq!(rank(vec![Scored { id: "x".into(), score: 1.0 }], 0), Vec::<String>::new());
    }
}
