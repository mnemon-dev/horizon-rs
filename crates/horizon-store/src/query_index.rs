use crate::bm25::{lower_text, visit_lexical_tokens_unordered};
use crate::error::{StoreError, StoreResult};
use crate::lexical::{
    compare_score, fuse, fuse_ranked, rank, scored_ids, top_scores, LexicalIndex, PreparedLexical,
    Scored,
};
use crate::retrieval_nlp::{
    add_tokens, detect_intent, extract_entities, extract_entities_indexed, intent_from_str,
    merge_entities, resolve_entities, tokenize,
};
use crate::schema::{
    resolve_revision, visible_record, ConnPool, InternalRecord, Store,
};
use crate::types::{
    DerivedMetadata, EmbeddingConfig, EntityMode, Head, IndexPolicy, IndexResult, Intent, Link,
    Nearby, QueryRequest, QueryResult, RecordValue, ResolvedScope, Scope, Source, SourceProgress,
};
use crate::vectors::vector_key;
use chrono::{DateTime, Days, FixedOffset, NaiveDate, TimeDelta};
use parking_lot::{Condvar, Mutex};
use rusqlite::{params, Connection, OptionalExtension};
use serde::Deserialize;
use serde_json::{Map as JsonMap, Value as JsonValue};
use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet, VecDeque};
use std::ops::Deref;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock};

pub(crate) struct WorkerFlags {
    woken: bool,
    stopped: bool,
}

pub(crate) struct WorkerSignal {
    mu: Mutex<WorkerFlags>,
    cv: Condvar,
}

impl WorkerSignal {
    pub fn new_woken() -> Self {
        Self {
            mu: Mutex::new(WorkerFlags {
                woken: true,
                stopped: false,
            }),
            cv: Condvar::new(),
        }
    }

    pub fn wake(&self) {
        let mut st = self.mu.lock();
        if !st.stopped {
            st.woken = true;
            self.cv.notify_one();
        }
    }

    pub fn stop(&self) {
        let mut st = self.mu.lock();
        st.stopped = true;
        self.cv.notify_all();
    }

    pub fn is_stopped(&self) -> bool {
        self.mu.lock().stopped
    }

    pub fn wait_for_wake(&self) -> bool {
        let mut st = self.mu.lock();
        while !st.woken && !st.stopped {
            self.cv.wait(&mut st);
        }
        if st.stopped {
            return false;
        }
        st.woken = false;
        true
    }
}

pub(crate) struct ActiveRuntime {
    pub id: u64,
    pub signal: Arc<WorkerSignal>,
    pub join: Option<std::thread::JoinHandle<()>>,
    pub readers: Arc<ConnPool>,
    pub cache: Arc<QueryCache>,
}

#[derive(Debug, Clone)]
pub(crate) struct CommitDelta {
    pub from_rev: i64,
    pub to_rev: i64,
    pub to_hash: String,
    pub removed_ids: Vec<String>,
    pub upserted_docs: Vec<QueryDoc>,
}

#[derive(Debug, Clone)]
pub(crate) struct StagedCorpusDelta {
    pub from_rev: i64,
    pub from_hash: String,
    pub to_rev: i64,
    pub to_hash: String,
    pub to_max_seq: i64,
    pub removed_ids: Vec<String>,
    pub upserted_docs: Vec<QueryDoc>,
}

pub(crate) struct StagedCorpusGuard<'a> {
    store: &'a Store,
    committed: bool,
}

impl<'a> StagedCorpusGuard<'a> {
    pub fn new(store: &'a Store) -> Self {
        Self {
            store,
            committed: false,
        }
    }

    pub fn commit(mut self) {
        self.store.commit_staged_live_corpus();
        self.committed = true;
    }
}

impl Drop for StagedCorpusGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.store.abort_staged_live_corpus();
        }
    }
}

const MAX_COMMIT_DELTAS: usize = 64;

#[derive(Default)]
pub(crate) struct LiveCorpusState {
    pub initialized: bool,
    pub rev: i64,
    pub hash: String,
    pub max_seq: i64,
    pub last_fts_max_version: i64,
    pub unindexed_fts_count: usize,
    pub by_seq: BTreeMap<i64, QueryDoc>,
    pub id_to_seq: HashMap<String, i64>,
    pub version_to_seq: HashMap<i64, i64>,
    pub active_docs_by_source: HashMap<String, usize>,
    pub source_record_ids: BTreeMap<i64, String>,
    pub global_heads_by_source: HashMap<String, BTreeMap<i64, Head>>,
    pub deltas: VecDeque<CommitDelta>,
    pub staged: Option<StagedCorpusDelta>,
}

impl LiveCorpusState {
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    #[inline]
    fn is_global_head_doc(doc: &QueryDoc) -> bool {
        let r = doc.record();
        r.state == "active"
            && r.scope != "project"
            && r.scope != "session"
            && !matches!(
                r.kind.as_str(),
                "memory-document" | "memory-index" | "memory-source"
            )
    }

    fn insert_doc_bookkeeping(&mut self, doc: QueryDoc, track_fts: bool) {
        let seq = doc.seq;
        let ver = doc.version_id;
        let id = doc.id.clone();
        if track_fts && ver > 0 {
            if doc.token_count == -1 {
                self.unindexed_fts_count += 1;
            } else if ver > self.last_fts_max_version {
                self.last_fts_max_version = ver;
            }
        }
        if doc.kind == "memory-document" && !doc.is_deleted_doc() {
            let sid = doc.data_source_id().to_string();
            *self.active_docs_by_source.entry(sid).or_insert(0) += 1;
        } else if doc.kind == "memory-source" {
            self.source_record_ids.insert(seq, id.clone());
        } else if Self::is_global_head_doc(&doc) {
            let sid = doc.data_source_id().to_string();
            self.global_heads_by_source
                .entry(sid.clone())
                .or_default()
                .insert(
                    seq,
                    Head {
                        id: id.clone(),
                        version: ver,
                        source_id: sid,
                        write_revision: doc.write_revision,
                    },
                );
        }
        if seq > self.max_seq {
            self.max_seq = seq;
        }
        if ver > 0 {
            self.version_to_seq.insert(ver, seq);
        }
        self.id_to_seq.insert(id, seq);
        self.by_seq.insert(seq, doc);
    }

    fn remove_doc_by_id_bookkeeping(&mut self, id: &str, track_fts: bool) {
        let Some(seq) = self.id_to_seq.remove(id) else {
            return;
        };
        let Some(old) = self.by_seq.remove(&seq) else {
            return;
        };
        if old.version_id > 0 {
            self.version_to_seq.remove(&old.version_id);
            if track_fts && old.token_count == -1 {
                self.unindexed_fts_count = self.unindexed_fts_count.saturating_sub(1);
            }
        }
        if old.kind == "memory-document" && !old.is_deleted_doc() {
            let sid = old.data_source_id();
            if let Some(cnt) = self.active_docs_by_source.get_mut(sid) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    self.active_docs_by_source.remove(sid);
                }
            }
        } else if old.kind == "memory-source" {
            self.source_record_ids.remove(&seq);
        } else if Self::is_global_head_doc(&old) {
            let sid = old.data_source_id();
            if let Some(map) = self.global_heads_by_source.get_mut(sid) {
                map.remove(&seq);
                if map.is_empty() {
                    self.global_heads_by_source.remove(sid);
                }
            }
        }
    }

    pub fn reset_from_docs(&mut self, rev: i64, hash: String, docs: Vec<QueryDoc>, track_fts: bool) {
        self.clear();
        self.initialized = true;
        self.rev = rev;
        self.hash = hash;
        self.id_to_seq.reserve(docs.len());
        self.version_to_seq.reserve(docs.len());
        for doc in docs {
            self.insert_doc_bookkeeping(doc, track_fts);
        }
    }

    pub fn apply_delta(&mut self, delta: CommitDelta, track_fts: bool) {
        for rem_id in &delta.removed_ids {
            self.remove_doc_by_id_bookkeeping(rem_id, track_fts);
        }
        for doc in &delta.upserted_docs {
            if self.id_to_seq.contains_key(&doc.id) {
                self.remove_doc_by_id_bookkeeping(&doc.id, track_fts);
            }
            self.insert_doc_bookkeeping(doc.clone(), track_fts);
        }
        self.rev = delta.to_rev;
        self.hash = delta.to_hash.clone();
        if self.deltas.len() >= MAX_COMMIT_DELTAS {
            self.deltas.pop_front();
        }
        self.deltas.push_back(delta);
    }

    pub fn apply_fts_token_counts(&mut self, indexed: &[(i64, i64)]) -> bool {
        if indexed.is_empty() {
            return false;
        }
        let mut any = false;
        let mut min_ver = i64::MAX;
        for &(ver, tok_cnt) in indexed {
            if ver < min_ver {
                min_ver = ver;
            }
            if ver > self.last_fts_max_version {
                self.last_fts_max_version = ver;
            }
            if let Some(&seq) = self.version_to_seq.get(&ver) {
                if let Some(doc) = self.by_seq.get(&seq) {
                    if doc.token_count != tok_cnt {
                        if doc.token_count == -1 && tok_cnt != -1 {
                            self.unindexed_fts_count = self.unindexed_fts_count.saturating_sub(1);
                        }
                        let updated = doc.with_token_count(tok_cnt);
                        self.by_seq.insert(seq, updated);
                        any = true;
                    }
                }
            }
        }
        if !self.deltas.is_empty() {
            if indexed.len() <= 4 {
                for d in self.deltas.iter_mut().rev() {
                    if !d.upserted_docs.is_empty()
                        && d.upserted_docs
                            .iter()
                            .all(|doc| doc.version_id > 0 && doc.version_id < min_ver)
                    {
                        break;
                    }
                    for doc in &mut d.upserted_docs {
                        if let Some(&(_, tc)) = indexed.iter().find(|&&(v, _)| v == doc.version_id)
                        {
                            if doc.token_count != tc {
                                *doc = doc.with_token_count(tc);
                            }
                        }
                    }
                }
            } else {
                let ver_map: HashMap<i64, i64> = indexed.iter().copied().collect();
                for d in self.deltas.iter_mut().rev() {
                    if !d.upserted_docs.is_empty()
                        && d.upserted_docs
                            .iter()
                            .all(|doc| doc.version_id > 0 && doc.version_id < min_ver)
                    {
                        break;
                    }
                    for doc in &mut d.upserted_docs {
                        if let Some(&tc) = ver_map.get(&doc.version_id) {
                            if doc.token_count != tc {
                                *doc = doc.with_token_count(tc);
                            }
                        }
                    }
                }
            }
        }
        any
    }

    pub fn collect_docs_vec(&self) -> Vec<QueryDoc> {
        self.by_seq.values().cloned().collect()
    }

    pub fn deltas_between(&self, from_rev: i64, to_rev: i64, to_hash: &str) -> Option<Vec<CommitDelta>> {
        if self.rev != to_rev || self.hash != to_hash || from_rev >= to_rev {
            return None;
        }
        let mut out = Vec::new();
        let mut want_rev = from_rev;
        for d in &self.deltas {
            if d.from_rev == want_rev {
                want_rev = d.to_rev;
                out.push(d.clone());
                if want_rev == to_rev {
                    return if d.to_hash == to_hash { Some(out) } else { None };
                }
            } else if !out.is_empty() {
                return None;
            }
        }
        None
    }
}

#[derive(Default)]
pub(crate) struct StoreIndexState {
    pub(crate) next_runtime_id: AtomicU64,
    pub(crate) runtime: Mutex<Option<ActiveRuntime>>,
    pub(crate) cache: Mutex<Option<Arc<QueryCache>>>,
    pub(crate) fallback_cache: Arc<QueryCache>,
    pub(crate) live_corpus: Mutex<LiveCorpusState>,
    pub(crate) session_cache: SessionCache,
    pub(crate) session_builds: AtomicI64,
}

impl StoreIndexState {
    pub fn clear_fallback_cache(&self) {
        let mut st = self.fallback_cache.mu.lock();
        *st = QueryCacheState::default();
    }

    pub fn clear_on_close(&self) {
        self.clear_fallback_cache();
        self.live_corpus.lock().clear();
        self.session_cache.clear();
    }
}

#[derive(Debug)]
pub(crate) struct PretokenizedLexical {
    pub length: u32,
    pub terms: Box<[(Box<str>, u32)]>,
}

fn build_pretokenized_lexical(text: &str) -> PretokenizedLexical {
    if text.is_empty() {
        return PretokenizedLexical {
            length: 0,
            terms: Box::new([]),
        };
    }
    let mut index_by_tok: HashMap<String, usize> = HashMap::with_capacity((text.len() / 8 + 4).min(256));
    let mut ordered: Vec<(Box<str>, u32)> = Vec::with_capacity((text.len() / 8 + 4).min(256));
    let total = visit_lexical_tokens_unordered(text, false, |tok| {
        if let Some(&pos) = index_by_tok.get(tok) {
            ordered[pos].1 = ordered[pos].1.saturating_add(1);
        } else {
            let pos = ordered.len();
            let owned = tok.to_string();
            index_by_tok.insert(owned.clone(), pos);
            ordered.push((owned.into_boxed_str(), 1));
        }
    });
    PretokenizedLexical {
        length: total.min(u32::MAX as usize) as u32,
        terms: ordered.into_boxed_slice(),
    }
}

#[derive(Debug, Clone)]
struct PreextractedRecordMeta {
    base_index_meta: Option<IndexMetadata>,
    is_deleted_doc: bool,
    session_key: Option<String>,
}

#[derive(Debug)]
pub(crate) struct QueryDocInner {
    pub rec: InternalRecord,
    pub search_lower: OnceLock<String>,
    pub lexical: OnceLock<PretokenizedLexical>,
    pub nlp_words: OnceLock<Box<[String]>>,
    pub plain_entities: OnceLock<Box<[String]>>,
    record_meta: Option<PreextractedRecordMeta>,
}

#[derive(Debug, Clone)]
pub(crate) struct QueryDoc {
    inner: Arc<QueryDocInner>,
}

impl Deref for QueryDoc {
    type Target = InternalRecord;
    fn deref(&self) -> &Self::Target {
        &self.inner.rec
    }
}

fn slim_record_for_query_doc(mut rec: InternalRecord, source_id_opt: Option<&str>) -> InternalRecord {
    let status_val = rec.data.remove("status");
    let existing_sid = rec
        .data
        .get("sourceId")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    rec.data.clear();
    if let Some(st) = status_val {
        rec.data.insert("status".to_string(), st);
    }
    if let Some(sid) = source_id_opt {
        rec.data
            .insert("sourceId".to_string(), JsonValue::String(sid.to_string()));
    } else if let Some(sid) = existing_sid {
        rec.data
            .insert("sourceId".to_string(), JsonValue::String(sid));
    }
    rec.content = String::new();
    rec.raw = String::new();
    rec.has_content = false;
    rec
}

fn extract_preextracted_meta_and_source(
    rec: &InternalRecord,
    top_val: &JsonValue,
) -> (PreextractedRecordMeta, Option<String>) {
    let base_index_meta = decode_index_metadata_from_value(top_val);
    let mut is_deleted_doc = false;
    let mut source_id_opt: Option<String> = None;
    let mut sess_str = "";
    let mut doc_str = "";
    let mut ev_str = "";

    if let Some(df) = top_val
        .as_object()
        .and_then(|o| o.get("data"))
        .and_then(|d| d.as_object())
    {
        if let Some(sid) = df.get("sourceId").and_then(|v| v.as_str()) {
            source_id_opt = Some(sid.to_string());
        }
        if rec.kind == "memory-document" {
            if let Some(del_v) = df.get("deleted") {
                is_deleted_doc = match del_v {
                    JsonValue::Bool(true) => true,
                    JsonValue::Number(n) => n.as_f64() == Some(1.0),
                    _ => false,
                };
            }
        }
        if let Some(s) = df.get("session").and_then(|v| v.as_str()) {
            sess_str = s;
        }
        if let Some(d) = df.get("documentID").and_then(|v| v.as_str()) {
            doc_str = d;
        }
        if let Some(e) = df.get("eventAt").and_then(|v| v.as_str()) {
            ev_str = e;
        }
    }

    let session_key = if rec.state == "active"
        && !matches!(
            rec.kind.as_str(),
            "memory-document" | "memory-index" | "memory-source"
        ) {
        session_of(rec, sess_str, doc_str, ev_str)
    } else {
        None
    };

    (
        PreextractedRecordMeta {
            base_index_meta,
            is_deleted_doc,
            session_key,
        },
        source_id_opt,
    )
}

#[derive(Deserialize)]
#[serde(untagged)]
enum FastDeletedValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Other(serde::de::IgnoredAny),
}

impl FastDeletedValue {
    #[inline]
    fn is_true(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            Self::Int(n) => *n == 1,
            Self::Float(f) => *f == 1.0,
            Self::Other(_) => false,
        }
    }
}

#[derive(Default, Deserialize)]
struct FastRawData {
    #[serde(rename = "sourceId", default)]
    source_id: Option<String>,
    #[serde(rename = "sourceDocumentId", default)]
    source_document_id: Option<String>,
    #[serde(rename = "deleted", default)]
    deleted: Option<FastDeletedValue>,
    #[serde(rename = "session", default)]
    session: Option<String>,
    #[serde(rename = "documentID", default)]
    document_id: Option<String>,
    #[serde(rename = "eventAt", default)]
    event_at: Option<String>,
    #[serde(rename = "entities", default)]
    entities: Option<Vec<String>>,
    #[serde(rename = "aliases", default)]
    aliases: Option<Vec<String>>,
    #[serde(rename = "links", default)]
    links: Option<Vec<Link>>,
    #[serde(rename = "supersedesDocs", default)]
    supersedes_docs: Option<Vec<String>>,
    #[serde(rename = "wikiRefs", default)]
    wiki_refs: Option<Vec<String>>,
    #[serde(rename = "mnemonSupersedes", default)]
    supersedes: Option<SupersedesClaim>,
}

#[derive(Deserialize)]
struct FastRawRecordJson {
    #[serde(rename = "version", default)]
    version: Option<i64>,
    #[serde(rename = "title", default)]
    title: Option<String>,
    #[serde(rename = "data", default)]
    data: Option<FastRawData>,
}

fn extract_preextracted_from_fast_raw(
    rec: &InternalRecord,
    fast: FastRawRecordJson,
) -> (PreextractedRecordMeta, Option<String>) {
    let mut meta = IndexMetadata {
        version: fast.version.unwrap_or(0),
        title: fast.title.unwrap_or_default(),
        ..Default::default()
    };
    let mut is_deleted_doc = false;
    let mut source_id_opt: Option<String> = None;
    let mut sess_owned = String::new();
    let mut doc_owned = String::new();

    if let Some(df) = fast.data {
        if let Some(sid) = df.source_id {
            meta.source_id = sid.clone();
            source_id_opt = Some(sid);
        }
        meta.source_document_id = df.source_document_id.unwrap_or_default();
        if rec.kind == "memory-document" {
            if let Some(del_v) = df.deleted {
                is_deleted_doc = del_v.is_true();
            }
        }
        if let Some(s) = df.session {
            sess_owned = s;
        }
        if let Some(d) = df.document_id {
            doc_owned = d;
        }
        meta.event_at = df.event_at.unwrap_or_default();
        meta.entities = df.entities.unwrap_or_default();
        meta.aliases = df.aliases.unwrap_or_default();
        meta.links = df.links.unwrap_or_default();
        meta.supersedes_docs = df.supersedes_docs.unwrap_or_default();
        meta.wiki_refs = df.wiki_refs.unwrap_or_default();
        meta.supersedes = df.supersedes;
    }

    let session_key = if rec.state == "active"
        && !matches!(
            rec.kind.as_str(),
            "memory-document" | "memory-index" | "memory-source"
        )
    {
        session_of(rec, &sess_owned, &doc_owned, &meta.event_at)
    } else {
        None
    };

    (
        PreextractedRecordMeta {
            base_index_meta: Some(meta),
            is_deleted_doc,
            session_key,
        },
        source_id_opt,
    )
}

impl QueryDoc {
    pub fn new(rec: InternalRecord) -> Self {
        Self {
            inner: Arc::new(QueryDocInner {
                rec,
                search_lower: OnceLock::new(),
                lexical: OnceLock::new(),
                nlp_words: OnceLock::new(),
                plain_entities: OnceLock::new(),
                record_meta: None,
            }),
        }
    }

    pub fn from_record_and_value(rec: InternalRecord, top_val: &JsonValue) -> Self {
        let (meta, source_id_opt) = extract_preextracted_meta_and_source(&rec, top_val);
        let slim = slim_record_for_query_doc(rec, source_id_opt.as_deref());
        Self {
            inner: Arc::new(QueryDocInner {
                rec: slim,
                search_lower: OnceLock::new(),
                lexical: OnceLock::new(),
                nlp_words: OnceLock::new(),
                plain_entities: OnceLock::new(),
                record_meta: Some(meta),
            }),
        }
    }

    pub fn from_record_and_raw(rec: InternalRecord, raw_json: &str) -> Self {
        if let Ok(fast) = serde_json::from_str::<FastRawRecordJson>(raw_json) {
            let (meta, source_id_opt) = extract_preextracted_from_fast_raw(&rec, fast);
            let slim = slim_record_for_query_doc(rec, source_id_opt.as_deref());
            return Self {
                inner: Arc::new(QueryDocInner {
                    rec: slim,
                    search_lower: OnceLock::new(),
                    lexical: OnceLock::new(),
                    nlp_words: OnceLock::new(),
                    plain_entities: OnceLock::new(),
                    record_meta: Some(meta),
                }),
            };
        }
        if let Ok(top_val) = serde_json::from_str::<JsonValue>(raw_json) {
            Self::from_record_and_value(rec, &top_val)
        } else if let Ok(top_val) = crate::types::decode_json_lenient::<JsonValue>(raw_json) {
            Self::from_record_and_value(rec, &top_val)
        } else {
            Self::new(slim_record_for_query_doc(rec, None))
        }
    }

    pub fn with_token_count(&self, token_count: i64) -> Self {
        let mut rec = self.inner.rec.clone();
        rec.token_count = token_count;
        let search_lower = OnceLock::new();
        if let Some(sl) = self.inner.search_lower.get() {
            let _ = search_lower.set(sl.clone());
        }
        let lexical = OnceLock::new();
        if let Some(pre) = self.inner.lexical.get() {
            let _ = lexical.set(PretokenizedLexical {
                length: pre.length,
                terms: pre.terms.clone(),
            });
        }
        let nlp_words = OnceLock::new();
        if let Some(w) = self.inner.nlp_words.get() {
            let _ = nlp_words.set(w.clone());
        }
        let plain_entities = OnceLock::new();
        if let Some(e) = self.inner.plain_entities.get() {
            let _ = plain_entities.set(e.clone());
        }
        Self {
            inner: Arc::new(QueryDocInner {
                rec,
                search_lower,
                lexical,
                nlp_words,
                plain_entities,
                record_meta: self.inner.record_meta.clone(),
            }),
        }
    }

    #[inline]
    pub fn record(&self) -> &InternalRecord {
        &self.inner.rec
    }

    pub fn search_lower_str(&self) -> &str {
        if self.inner.rec.search_text.is_empty() {
            return "";
        }
        self.inner
            .search_lower
            .get_or_init(|| lower_text(&self.inner.rec.search_text))
            .as_str()
    }

    pub fn search_lower_cow(&self) -> std::borrow::Cow<'_, str> {
        std::borrow::Cow::Borrowed(self.search_lower_str())
    }

    pub fn lexical_terms(&self) -> &PretokenizedLexical {
        self.inner
            .lexical
            .get_or_init(|| build_pretokenized_lexical(&self.inner.rec.search_text))
    }

    pub fn nlp_words(&self) -> &[String] {
        self.inner.nlp_words.get_or_init(|| {
            let mut set = HashSet::new();
            add_tokens(&mut set, &self.inner.rec.search_text);
            let mut list: Vec<String> = set.into_iter().collect();
            list.sort();
            list.into_boxed_slice()
        })
    }

    pub fn plain_entities(&self) -> &[String] {
        self.inner
            .plain_entities
            .get_or_init(|| extract_entities(&self.inner.rec.search_text).into_boxed_slice())
    }

    #[inline]
    pub fn is_deleted_doc(&self) -> bool {
        self.inner
            .record_meta
            .as_ref()
            .is_some_and(|m| m.is_deleted_doc)
    }

    #[inline]
    pub fn has_preextracted_meta(&self) -> bool {
        self.inner.record_meta.is_some()
    }

    #[inline]
    fn base_index_meta(&self) -> Option<&IndexMetadata> {
        self.inner
            .record_meta
            .as_ref()
            .and_then(|m| m.base_index_meta.as_ref())
    }

    #[inline]
    pub fn session_key(&self) -> Option<&str> {
        self.inner
            .record_meta
            .as_ref()
            .and_then(|m| m.session_key.as_deref())
    }
}

#[derive(Default)]
pub(crate) struct SelectionInner {
    pub(crate) df: Option<Arc<HashMap<String, usize>>>,
    pub(crate) df_loading: bool,
    pub(crate) vectors: HashMap<String, Arc<Vec<Vec<f32>>>>,
    pub(crate) vector_order: Vec<String>,
    pub(crate) vector_loading: HashSet<String>,
}

#[inline]
fn doc_is_fts_ready(r: &InternalRecord) -> bool {
    r.version_id != 0 && r.token_count >= 0 && (r.token_count as u64) <= (u32::MAX as u64)
}

#[derive(Debug)]
pub(crate) struct QuerySelection {
    pub docs: Vec<QueryDoc>,
    pub wanted: HashMap<i64, usize>,
    pub by_id: HashMap<String, usize>,
    pub total: usize,
    pub ready: bool,
    pub unready_count: usize,
    pub prefix_limit: std::sync::atomic::AtomicUsize,
    pub first: i64,
    pub last: i64,
    pub(crate) inner: Mutex<SelectionInner>,
    pub(crate) cv: Condvar,
    recent: OnceLock<Vec<usize>>,
}

impl Clone for QuerySelection {
    fn clone(&self) -> Self {
        Self {
            docs: self.docs.clone(),
            wanted: self.wanted.clone(),
            by_id: self.by_id.clone(),
            total: self.total,
            ready: self.ready,
            unready_count: self.unready_count,
            prefix_limit: std::sync::atomic::AtomicUsize::new(self.prefix_limit()),
            first: self.first,
            last: self.last,
            inner: Mutex::new(SelectionInner::default()),
            cv: Condvar::new(),
            recent: OnceLock::new(),
        }
    }
}

impl std::fmt::Debug for SelectionInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SelectionInner").finish()
    }
}

impl QuerySelection {
    pub fn new(docs: Vec<QueryDoc>) -> Self {
        Self::new_with_prefix(docs, 0)
    }

    pub fn new_with_prefix(docs: Vec<QueryDoc>, prefix_limit: usize) -> Self {
        let mut wanted = HashMap::with_capacity(docs.len());
        let mut by_id = HashMap::with_capacity(docs.len());
        let mut total = 0usize;
        let mut unready_count = 0usize;
        let mut first = 0i64;
        let mut last = 0i64;

        for (i, r) in docs.iter().enumerate() {
            wanted.insert(r.version_id, i);
            by_id.insert(r.id.clone(), i);
            if r.token_count > 0 {
                total = total.saturating_add(r.token_count as usize);
            }
            if !doc_is_fts_ready(r) {
                unready_count += 1;
            }
            if i == 0 || r.version_id < first {
                first = r.version_id;
            }
            if r.version_id > last {
                last = r.version_id;
            }
        }
        let ready = (docs.len() as u64) <= (u32::MAX as u64) && unready_count == 0;

        Self {
            docs,
            wanted,
            by_id,
            total,
            ready,
            unready_count,
            prefix_limit: std::sync::atomic::AtomicUsize::new(prefix_limit),
            first,
            last,
            inner: Mutex::new(SelectionInner::default()),
            cv: Condvar::new(),
            recent: OnceLock::new(),
        }
    }

    pub fn append_docs(&mut self, added: &[QueryDoc], bump_prefix_to_300k: bool) {
        if added.is_empty() {
            return;
        }
        let was_empty = self.docs.is_empty();
        for (k, r) in added.iter().enumerate() {
            let idx = self.docs.len();
            self.wanted.insert(r.version_id, idx);
            self.by_id.insert(r.id.clone(), idx);
            if r.token_count > 0 {
                self.total = self.total.saturating_add(r.token_count as usize);
            }
            if !doc_is_fts_ready(r) {
                self.unready_count += 1;
            }
            if (was_empty && k == 0) || r.version_id < self.first {
                self.first = r.version_id;
            }
            if r.version_id > self.last {
                self.last = r.version_id;
            }
            self.docs.push(r.clone());
        }
        self.ready = (self.docs.len() as u64) <= (u32::MAX as u64) && self.unready_count == 0;
        if bump_prefix_to_300k {
            self.prefix_limit.store(
                self.docs.len().min(300_000),
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        self.recent = OnceLock::new();
        let mut inner = self.inner.lock();
        inner.df = None;
        inner.vectors.clear();
        inner.vector_order.clear();
    }

    pub fn apply_fts_token_counts(&mut self, indexed: &[(i64, i64)]) -> bool {
        let mut changed = false;
        for &(ver, tok_cnt) in indexed {
            let Some(&idx) = self.wanted.get(&ver) else {
                continue;
            };
            let old_doc = &self.docs[idx];
            if old_doc.token_count == tok_cnt {
                continue;
            }
            let was_ready = doc_is_fts_ready(old_doc);
            if old_doc.token_count > 0 {
                self.total = self.total.saturating_sub(old_doc.token_count as usize);
            }
            let updated = old_doc.with_token_count(tok_cnt);
            if updated.token_count > 0 {
                self.total = self.total.saturating_add(updated.token_count as usize);
            }
            let now_ready = doc_is_fts_ready(&updated);
            if !was_ready && now_ready {
                self.unready_count = self.unready_count.saturating_sub(1);
            } else if was_ready && !now_ready {
                self.unready_count += 1;
            }
            self.docs[idx] = updated;
            changed = true;
        }
        if changed {
            self.ready = (self.docs.len() as u64) <= (u32::MAX as u64) && self.unready_count == 0;
            let mut inner = self.inner.lock();
            inner.df = None;
        }
        changed
    }

    pub fn prefix_limit(&self) -> usize {
        self.prefix_limit
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub fn set_prefix_limit(&self, val: usize) {
        self.prefix_limit
            .store(val, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn prepare_recent(&self) -> &[usize] {
        self.recent.get_or_init(|| {
            let mut order: Vec<usize> = (0..self.docs.len()).collect();
            order.sort_by(|&i, &j| {
                let a = &self.docs[i];
                let b = &self.docs[j];
                if a.created_at == b.created_at {
                    a.id.cmp(&b.id)
                } else {
                    b.created_at.cmp(&a.created_at)
                }
            });
            order
        })
    }

    pub fn query_ids(&self, term: &str, recent: bool) -> Vec<String> {
        let recent_order = if recent {
            Some(self.prepare_recent())
        } else {
            None
        };
        let cap = if term.is_empty() {
            self.docs.len()
        } else {
            self.docs.len().min(64)
        };
        let mut ids = Vec::with_capacity(cap);
        for i in 0..self.docs.len() {
            let pos = recent_order.map_or(i, |ord| ord[i]);
            let r = &self.docs[pos];
            if term.is_empty() || r.search_lower_cow().contains(term) {
                ids.push(r.id.clone());
            }
        }
        ids
    }

    pub fn get_or_load_vectors(
        &self,
        key: &str,
        retain: bool,
        load_fn: impl FnOnce() -> StoreResult<Arc<Vec<Vec<f32>>>>,
    ) -> StoreResult<Arc<Vec<Vec<f32>>>> {
        loop {
            {
                let mut st = self.inner.lock();
                if let Some(vals) = st.vectors.get(key) {
                    return Ok(Arc::clone(vals));
                }
                if st.vector_loading.contains(key) {
                    self.cv.wait(&mut st);
                    continue;
                }
                st.vector_loading.insert(key.to_string());
            }

            struct VecLoadGuard<'a> {
                sel: &'a QuerySelection,
                key: String,
                active: bool,
            }
            impl Drop for VecLoadGuard<'_> {
                fn drop(&mut self) {
                    if self.active {
                        let mut st = self.sel.inner.lock();
                        st.vector_loading.remove(&self.key);
                        self.sel.cv.notify_all();
                    }
                }
            }
            let mut guard = VecLoadGuard {
                sel: self,
                key: key.to_string(),
                active: true,
            };

            let values = load_fn()?;
            {
                let mut st = self.inner.lock();
                if retain && self.docs.len() <= 200_000 {
                    if st.vector_order.len() == 2 {
                        let old = st.vector_order.remove(0);
                        st.vectors.remove(&old);
                    }
                    st.vectors.insert(key.to_string(), Arc::clone(&values));
                    st.vector_order.push(key.to_string());
                }
                st.vector_loading.remove(key);
                guard.active = false;
                self.cv.notify_all();
            }
            return Ok(values);
        }
    }
}

#[derive(Default)]
pub(crate) struct QueryCacheState {
    pub derived: HashMap<String, Arc<DerivedIndex>>,
    pub derived_order: Vec<String>,
    pub derived_docs: usize,
    pub derived_loading: bool,
    pub latest_derived_by_scope: HashMap<String, (i64, String)>,
    pub current: String,
    pub indexes: HashMap<String, Arc<LexicalIndex>>,
    pub order: Vec<String>,
    pub documents: usize,
    pub latest_lexical_by_scope: HashMap<String, (i64, String)>,
    pub vectors: HashMap<String, Vec<f32>>,
    pub queries: HashMap<String, Vec<f32>>,
    pub query_order: Vec<String>,
    pub snapshot_rev: i64,
    pub snapshot_hash: String,
    pub snapshot: Option<Arc<Vec<QueryDoc>>>,
    pub snapshot_loading: bool,
    pub lexical_build: u64,
    pub selections: HashMap<String, Arc<QuerySelection>>,
    pub selection_order: Vec<String>,
    pub selection_docs: usize,
    pub latest_selection_by_scope: HashMap<String, (i64, String)>,
    pub all_selection: Option<Arc<QuerySelection>>,
    pub prepared: Option<Arc<PreparedLexical>>,
}

impl QueryCacheState {
    pub fn clear_selections(&mut self) {
        self.selections.clear();
        self.selection_order.clear();
        self.selection_docs = 0;
        self.latest_selection_by_scope.clear();
        self.all_selection = None;
        self.prepared = None;
    }

    pub fn clear_fts_postings_indexes(&mut self) {
        if self.indexes.is_empty() {
            return;
        }
        let mut keep_order = Vec::with_capacity(self.order.len());
        for k in self.order.drain(..) {
            if k.contains("\npostings:") {
                if let Some(removed) = self.indexes.remove(&k) {
                    self.documents = self.documents.saturating_sub(removed.docs.len());
                }
            } else {
                keep_order.push(k);
            }
        }
        self.order = keep_order;
    }

    pub fn lexical_capacity(&self) -> usize {
        if let Some(ref p) = self.prepared {
            150_000usize.saturating_sub(p.index.docs.len())
        } else {
            150_000
        }
    }
}

#[derive(Default)]
pub(crate) struct QueryCache {
    pub mu: Mutex<QueryCacheState>,
    pub cv: Condvar,
}

impl QueryCache {
    pub fn new() -> Self {
        Self::default()
    }
}

#[inline]
pub(crate) fn string_value(val: Option<&JsonValue>) -> &str {
    val.and_then(|v| v.as_str()).unwrap_or("")
}

#[inline]
pub(crate) fn true_value(val: Option<&JsonValue>) -> bool {
    val == Some(&JsonValue::Bool(true))
}

fn parse_string_filter(val: Option<&JsonValue>) -> (bool, bool, &str) {
    match val {
        None => (false, false, ""),
        Some(JsonValue::String(s)) => (true, true, s.as_str()),
        Some(_) => (true, false, ""),
    }
}

fn format_go_sprint_f64(f: f64) -> String {
    if !f.is_finite() {
        return f.to_string();
    }
    let abs = f.abs();
    if abs == 0.0 || (1e-4..1e6).contains(&abs) {
        f.to_string()
    } else {
        let s = format!("{f:e}");
        if let Some((mant, exp)) = s.split_once('e') {
            let (sign, digits) = if let Some(d) = exp.strip_prefix('-') {
                ('-', d)
            } else if let Some(d) = exp.strip_prefix('+') {
                ('+', d)
            } else {
                ('+', exp)
            };
            if digits.len() == 1 {
                format!("{mant}e{sign}0{digits}")
            } else {
                format!("{mant}e{sign}{digits}")
            }
        } else {
            s
        }
    }
}

fn go_fmt_sprint_val(val: &JsonValue, nested: bool) -> String {
    match val {
        JsonValue::Null => {
            if nested {
                "<nil>".to_string()
            } else {
                "null".to_string()
            }
        }
        JsonValue::String(s) => s.clone(),
        JsonValue::Bool(b) => b.to_string(),
        JsonValue::Number(n) => {
            if let Some(f) = n.as_f64() {
                format_go_sprint_f64(f)
            } else {
                n.to_string()
            }
        }
        JsonValue::Array(arr) => {
            let inner: Vec<String> = arr.iter().map(|v| go_fmt_sprint_val(v, true)).collect();
            format!("[{}]", inner.join(" "))
        }
        JsonValue::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let inner: Vec<String> = keys
                .into_iter()
                .map(|k| format!("{k}:{}", go_fmt_sprint_val(&map[k], true)))
                .collect();
            format!("map[{}]", inner.join(" "))
        }
    }
}

fn js_string(val: &JsonValue) -> String {
    go_fmt_sprint_val(val, false)
}

fn scalar_equal(a: Option<&JsonValue>, b: Option<&JsonValue>) -> bool {
    let (Some(av), Some(bv)) = (a, b) else {
        return false;
    };
    match (av, bv) {
        (JsonValue::Null, JsonValue::Null) => true,
        (JsonValue::Bool(x), JsonValue::Bool(y)) => x == y,
        (JsonValue::String(x), JsonValue::String(y)) => x == y,
        (JsonValue::Number(x), JsonValue::Number(y)) => match (x.as_f64(), y.as_f64()) {
            (Some(xf), Some(yf)) => xf == yf,
            _ => x == y,
        },
        _ => false,
    }
}

fn visible_with_source_set(
    r: &InternalRecord,
    scope: &Scope,
    source_set: Option<&HashSet<&str>>,
) -> bool {
    if !scope.source_ids.is_empty() {
        let sid = r.data_source_id();
        if let Some(set) = source_set {
            if !set.contains(sid) {
                return false;
            }
        } else if !scope.source_ids.iter().any(|s| s == sid) {
            return false;
        }
        if r.scope == "project" {
            return scope
                .workspace_id
                .as_deref()
                .is_some_and(|ws| !ws.is_empty() && r.workspace_id.as_deref() == Some(ws));
        }
        if r.scope == "session" {
            return scope.session_id.as_deref().is_some_and(|sess| {
                !sess.is_empty()
                    && r.session_id.as_deref() == Some(sess)
                    && r.workspace_id == scope.workspace_id
            });
        }
        return true;
    }
    visible_record(r, scope)
}

pub(crate) fn candidates(
    all: &[QueryDoc],
    req: &QueryRequest,
    resolved_scope: Option<&ResolvedScope>,
    term: &str,
    words: bool,
) -> Vec<QueryDoc> {
    let input = &req.input;
    let ids_set: Option<HashSet<&str>> = input.get("ids").and_then(|v| {
        v.as_array()
            .map(|arr| arr.iter().filter_map(|item| item.as_str()).collect())
    });

    let source_set: Option<HashSet<&str>> = if req.scope.source_ids.len() > 4 {
        Some(req.scope.source_ids.iter().map(|s| s.as_str()).collect())
    } else {
        None
    };

    let allow_archived = true_value(input.get("archived"));
    let (id_on, id_ok, id_want) = parse_string_filter(input.get("id"));
    let (kind_on, kind_ok, kind_want) = parse_string_filter(input.get("kind"));
    let (date_on, date_ok, date_want) = parse_string_filter(input.get("date"));
    if (id_on && !id_ok) || (kind_on && !kind_ok) || (date_on && !date_ok) {
        return Vec::new();
    }

    let status_raw = input.get("status");
    let since_bound = input.get("since").map(|v| {
        let s = js_string(v);
        let has_t = s.contains('T');
        (s, has_t)
    });
    let until_bound = input.get("until").map(|v| {
        let s = js_string(v);
        let has_t = s.contains('T');
        (s, has_t)
    });

    let mut out = Vec::with_capacity(all.len());
    for r in all {
        let mut ok = (r.state == "active" || (allow_archived && r.state == "archived"))
            && visible_with_source_set(r, &req.scope, source_set.as_ref())
            && resolved_scope.is_none_or(|rs| !rs.has_restrictions || rs.allows_internal_record(r))
            && (!id_on || r.id == id_want)
            && ids_set.as_ref().is_none_or(|set| set.contains(r.id.as_str()))
            && (!kind_on || r.kind == kind_want)
            && (!date_on || r.date.as_deref() == Some(date_want))
            && (status_raw.is_none() || scalar_equal(r.data.get("status"), status_raw));

        if ok && (since_bound.is_some() || until_bound.is_some()) {
            let day: &str = if let Some(ref d) = r.date {
                d.as_str()
            } else if r.created_at.len() > 10 && r.created_at.is_char_boundary(10) {
                &r.created_at[..10]
            } else {
                r.created_at.as_str()
            };
            if let Some((ref sb, has_t)) = since_bound {
                let actual = if has_t { r.created_at.as_str() } else { day };
                if actual < sb.as_str() {
                    ok = false;
                }
            }
            if ok {
                if let Some((ref ub, has_t)) = until_bound {
                    let actual = if has_t { r.created_at.as_str() } else { day };
                    if actual > ub.as_str() {
                        ok = false;
                    }
                }
            }
        }
        if ok && !term.is_empty() && !words && !r.search_lower_cow().contains(term) {
            ok = false;
        }
        if ok {
            out.push(r.clone());
        }
    }
    out
}

pub(crate) fn scope_filter_key(req: &QueryRequest, derived_gen: &str) -> String {
    search_key("", req, derived_gen)
}

pub(crate) fn search_key(hash: &str, req: &QueryRequest, derived_gen: &str) -> String {
    let ids: Option<Vec<String>> = req.input.get("ids").and_then(|v| {
        v.as_array().map(|arr| {
            let mut seen = HashSet::new();
            let mut list = Vec::new();
            for item in arr {
                if let Some(s) = item.as_str() {
                    if seen.insert(s.to_string()) {
                        list.push(s.to_string());
                    }
                }
            }
            list.sort();
            list
        })
    });
    let present: Vec<bool> = ["id", "kind", "date", "status", "since", "until"]
        .iter()
        .map(|f| req.input.contains_key(*f))
        .collect();
    let tuple = serde_json::json!([
        hash,
        true_value(req.input.get("archived")),
        req.input.get("id"),
        ids,
        req.input.get("kind"),
        req.input.get("date"),
        req.input.get("status"),
        req.input.get("since"),
        req.input.get("until"),
        &req.scope,
        present,
    ]);
    let mut raw = serde_json::to_string(&tuple).unwrap_or_default();
    if let Some(ref policy) = req.index {
        if policy.enabled() {
            raw = serde_json::to_string(&serde_json::json!([raw, policy])).unwrap_or_default();
            if !derived_gen.is_empty() {
                raw = serde_json::to_string(&serde_json::json!([raw, derived_gen]))
                    .unwrap_or_default();
            }
        }
    }
    raw
}

// ======================= Derived Index & Smart Recall =======================

#[derive(Debug, Clone, Deserialize)]
struct SupersedesClaim {
    #[serde(rename = "id", default)]
    id: String,
    #[serde(rename = "version", default)]
    version: i64,
}

#[derive(Debug, Clone, Default)]
struct IndexMetadata {
    version: i64,
    title: String,
    source_id: String,
    source_document_id: String,
    entities: Vec<String>,
    aliases: Vec<String>,
    links: Vec<Link>,
    supersedes_docs: Vec<String>,
    wiki_refs: Vec<String>,
    event_at: String,
    supersedes: Option<SupersedesClaim>,
    derived_entities: Vec<String>,
    derived_aliases: Vec<String>,
}

impl IndexMetadata {
    fn merge(&mut self, row: DerivedMetadata) {
        append_new(&mut self.derived_entities, &row.entities);
        append_new(&mut self.derived_aliases, &row.aliases);
        for mut link in row.links {
            link.authoritative = false;
            self.links.push(link);
        }
        if self.event_at.is_empty() {
            self.event_at = row.event_at;
        }
    }
}

fn append_new(dst: &mut Vec<String>, src: &[String]) {
    for val in src {
        if !val.is_empty() && !dst.contains(val) {
            dst.push(val.clone());
        }
    }
}

#[derive(Debug, Clone)]
struct IndexDocument {
    meta: IndexMetadata,
    at: Option<DateTime<FixedOffset>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TimeOrderKey {
    has_time: bool,
    utc_nanos: i128,
    id: String,
}

impl TimeOrderKey {
    fn from_time_and_id(at: Option<DateTime<FixedOffset>>, id: String) -> Self {
        match at {
            Some(dt) => {
                let utc = dt.to_utc();
                let nanos = (utc.timestamp() as i128) * 1_000_000_000
                    + (utc.timestamp_subsec_nanos() as i128);
                Self {
                    has_time: true,
                    utc_nanos: nanos,
                    id,
                }
            }
            None => Self {
                has_time: false,
                utc_nanos: i128::MIN,
                id,
            },
        }
    }
}

impl Ord for TimeOrderKey {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .has_time
            .cmp(&self.has_time)
            .then_with(|| other.utc_nanos.cmp(&self.utc_nanos))
            .then_with(|| self.id.cmp(&other.id))
    }
}

impl PartialOrd for TimeOrderKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Default)]
struct IntScoreScratch {
    stamp: Vec<u32>,
    scores: Vec<i64>,
    touched: Vec<u32>,
    gen: u32,
}

thread_local! {
    static INT_SCORE_SCRATCH: std::cell::RefCell<IntScoreScratch> =
        std::cell::RefCell::new(IntScoreScratch::default());
}

#[derive(Debug, Clone, Default)]
pub(crate) struct DerivedIndex {
    pub generation: String,
    pub docs: Vec<QueryDoc>,
    alive: Vec<bool>,
    pub active_count: usize,
    tombstones: usize,
    id_to_slot: HashMap<String, u32>,
    version_to_slot: HashMap<i64, u32>,
    meta: HashMap<String, IndexDocument>,
    entities: HashMap<String, Vec<u32>>,
    entity_counts: HashMap<String, usize>,
    slot_entities: Vec<Box<[String]>>,
    known: HashMap<String, bool>,
    words: HashMap<String, Vec<u32>>,
    pub links: HashMap<String, Vec<Link>>,
    pub replacements: HashMap<String, Vec<Link>>,
    pub recent: Vec<String>,
    time_set: BTreeSet<TimeOrderKey>,
    named_lower: Vec<Box<[String]>>,
    link_source_slots: Vec<u32>,
    has_doc_links: bool,
}

fn parse_time(value: &str) -> Result<DateTime<FixedOffset>, ()> {
    let utc = FixedOffset::east_opt(0).ok_or(())?;
    if value.len() == 10 {
        let b = value.as_bytes();
        if b[4] != b'-'
            || b[7] != b'-'
            || !b[0..4].iter().all(|c| c.is_ascii_digit())
            || !b[5..7].iter().all(|c| c.is_ascii_digit())
            || !b[8..10].iter().all(|c| c.is_ascii_digit())
        {
            return Err(());
        }
        let d = NaiveDate::parse_from_str(value, "%Y-%m-%d").map_err(|_| ())?;
        let dt = d.and_hms_opt(0, 0, 0).ok_or(())?;
        Ok(DateTime::from_naive_utc_and_offset(dt, utc))
    } else {
        let parsed = crate::types::parse_go_rfc3339_nano(value).ok_or(())?;
        let fo = FixedOffset::east_opt(parsed.offset_secs).unwrap_or(utc);
        Ok(DateTime::from_naive_utc_and_offset(
            parsed.utc.naive_utc(),
            fo,
        ))
    }
}

fn parse_session_day(value: &str) -> Option<String> {
    if value.len() == 10 {
        let at = parse_time(value).ok()?;
        Some(at.format("%Y-%m-%d").to_string())
    } else {
        use chrono::Datelike;
        let parsed = crate::types::parse_go_rfc3339_nano(value)?;
        let local = parsed
            .utc
            .naive_utc()
            .checked_add_signed(chrono::TimeDelta::seconds(parsed.offset_secs as i64))?;
        Some(format!(
            "{:04}-{:02}-{:02}",
            local.year(),
            local.month(),
            local.day()
        ))
    }
}

fn compare_opt_time(a: Option<DateTime<FixedOffset>>, b: Option<DateTime<FixedOffset>>) -> Ordering {
    match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
        (Some(ta), Some(tb)) => ta.cmp(&tb),
    }
}

fn index_time(r: &InternalRecord, meta: &IndexMetadata) -> Option<DateTime<FixedOffset>> {
    if let Ok(at) = parse_time(&meta.event_at) {
        return Some(at);
    }
    if let Some(ref d) = r.date {
        if let Ok(at) = parse_time(d) {
            return Some(at);
        }
    }
    parse_time(&r.created_at).ok()
}

fn time_bounds(
    input: &JsonMap<String, JsonValue>,
) -> StoreResult<(Option<DateTime<FixedOffset>>, Option<DateTime<FixedOffset>>)> {
    let mut since = None;
    let mut until = None;
    for field in ["since", "until"] {
        let Some(raw_val) = input.get(field) else {
            continue;
        };
        let value = raw_val.as_str().unwrap_or("");
        let Ok(mut at) = parse_time(value) else {
            return Err(StoreError::other(format!(
                "{field} must be an ISO date or RFC3339 timestamp"
            )));
        };
        if field == "since" {
            since = Some(at);
        } else {
            if value.len() == 10 {
                at = at
                    .checked_add_days(Days::new(1))
                    .and_then(|d| d.checked_sub_signed(TimeDelta::nanoseconds(1)))
                    .unwrap_or(at);
            }
            until = Some(at);
        }
    }
    if let (Some(s), Some(u)) = (since, until) {
        if s > u {
            return Err(StoreError::other("since exceeds until"));
        }
    }
    Ok((since, until))
}

fn valid_link_type(kind: &str) -> bool {
    matches!(
        kind,
        "entity" | "semantic" | "temporal" | "causal" | "supersedes"
    )
}

fn decode_opt_str_field(obj: &JsonMap<String, JsonValue>, key: &str) -> Option<String> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Some(String::new()),
        Some(JsonValue::String(s)) => Some(s.clone()),
        Some(_) => None,
    }
}

fn decode_vec_field<T: for<'de> Deserialize<'de>>(
    obj: &JsonMap<String, JsonValue>,
    key: &str,
) -> Option<Vec<T>> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Some(Vec::new()),
        Some(v) => serde_json::from_value::<Vec<T>>(v.clone()).ok(),
    }
}

fn decode_index_metadata_from_value(top_val: &JsonValue) -> Option<IndexMetadata> {
    let top = top_val.as_object()?;
    let mut meta = IndexMetadata::default();
    if let Some(v) = top.get("version") {
        if !v.is_null() {
            meta.version = v.as_i64()?;
        }
    }
    meta.title = decode_opt_str_field(top, "title")?;
    if let Some(d_val) = top.get("data") {
        if let Some(df) = d_val.as_object() {
            meta.source_id = decode_opt_str_field(df, "sourceId")?;
            meta.source_document_id = decode_opt_str_field(df, "sourceDocumentId")?;
            meta.event_at = decode_opt_str_field(df, "eventAt")?;
            meta.entities = decode_vec_field::<String>(df, "entities")?;
            meta.aliases = decode_vec_field::<String>(df, "aliases")?;
            meta.links = decode_vec_field::<Link>(df, "links")?;
            meta.supersedes_docs = decode_vec_field::<String>(df, "supersedesDocs")?;
            meta.wiki_refs = decode_vec_field::<String>(df, "wikiRefs")?;
            if let Some(sup_val) = df.get("mnemonSupersedes") {
                if !sup_val.is_null() {
                    meta.supersedes =
                        Some(serde_json::from_value::<SupersedesClaim>(sup_val.clone()).ok()?);
                }
            }
        }
    }
    Some(meta)
}

fn decode_index_metadata_from_record_json(raw: &str) -> Option<IndexMetadata> {
    let top_val: JsonValue = serde_json::from_str(raw).ok()?;
    decode_index_metadata_from_value(&top_val)
}

fn posix_ext(p: &str) -> &str {
    let bytes = p.as_bytes();
    let mut i = bytes.len();
    while i > 0 {
        i -= 1;
        if bytes[i] == b'/' {
            return "";
        }
        if bytes[i] == b'.' {
            return &p[i..];
        }
    }
    ""
}

fn posix_base(p: &str) -> &str {
    if p.is_empty() {
        return ".";
    }
    let trimmed = p.trim_end_matches('/');
    if trimmed.is_empty() {
        return "/";
    }
    match trimmed.rfind('/') {
        Some(idx) => &trimmed[idx + 1..],
        None => trimmed,
    }
}

fn posix_clean(p: &str) -> String {
    if p.is_empty() {
        return ".".to_string();
    }
    let rooted = p.starts_with('/');
    let mut stack: Vec<&str> = Vec::new();
    for seg in p.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if let Some(&last) = stack.last() {
                    if last != ".." {
                        stack.pop();
                        continue;
                    }
                }
                if !rooted {
                    stack.push("..");
                }
            }
            other => stack.push(other),
        }
    }
    if rooted {
        if stack.is_empty() {
            "/".to_string()
        } else {
            format!("/{}", stack.join("/"))
        }
    } else if stack.is_empty() {
        ".".to_string()
    } else {
        stack.join("/")
    }
}

fn posix_dir(p: &str) -> String {
    match p.rfind('/') {
        Some(idx) => posix_clean(&p[..idx + 1]),
        None => ".".to_string(),
    }
}

fn posix_join(a: &str, b: &str) -> String {
    if a.is_empty() {
        posix_clean(b)
    } else if b.is_empty() {
        posix_clean(a)
    } else {
        posix_clean(&format!("{a}/{b}"))
    }
}

fn ordered_scores(scores: &HashMap<String, i64>) -> Vec<String> {
    let mut ids: Vec<String> = scores.keys().cloned().collect();
    ids.sort_by(|a, b| {
        let sa = scores[a];
        let sb = scores[b];
        sb.cmp(&sa).then_with(|| a.cmp(b))
    });
    ids
}

fn relation_for_intent(kind: &str, intent: Intent) -> bool {
    match intent {
        Intent::Why => kind == "causal" || kind == "entity",
        Intent::When => kind == "temporal" || kind == "entity",
        Intent::Entity => kind == "entity" || kind == "semantic",
        Intent::General => kind == "entity" || kind == "causal",
    }
}

const RECALL_ANCHORS: usize = 20;
const TRAVERSAL_STRUCTURAL: f64 = 1.0;
const TRAVERSAL_SEMANTIC: f64 = 0.4;

#[derive(Clone, Copy)]
struct TraversalBudget {
    width: usize,
    depth: usize,
    visited: usize,
}

fn traversal_budget(intent: Intent) -> TraversalBudget {
    match intent {
        Intent::Why => TraversalBudget {
            width: 15,
            depth: 5,
            visited: 500,
        },
        Intent::When => TraversalBudget {
            width: 10,
            depth: 5,
            visited: 400,
        },
        Intent::Entity => TraversalBudget {
            width: 10,
            depth: 4,
            visited: 400,
        },
        Intent::General => TraversalBudget {
            width: 10,
            depth: 4,
            visited: 500,
        },
    }
}

fn traversal_edge_weight(intent: Intent, kind: &str) -> Option<f64> {
    match (intent, kind) {
        (Intent::Why, "causal") => Some(0.70),
        (Intent::Why, "temporal") => Some(0.20),
        (Intent::Why, "entity") | (Intent::Why, "semantic") => Some(0.05),
        (Intent::When, "temporal") => Some(0.65),
        (Intent::When, "causal") => Some(0.15),
        (Intent::When, "entity") | (Intent::When, "semantic") => Some(0.10),
        (Intent::Entity, "entity") => Some(0.55),
        (Intent::Entity, "semantic") => Some(0.30),
        (Intent::Entity, "temporal") => Some(0.05),
        (Intent::Entity, "causal") => Some(0.10),
        (Intent::General, "temporal" | "semantic" | "causal" | "entity") => Some(0.25),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct RerankWeights {
    keyword: f64,
    entity: f64,
    similarity: f64,
    graph: f64,
}

const RERANK_WITH_VECTORS: RerankWeights = RerankWeights {
    keyword: 0.30,
    entity: 0.15,
    similarity: 0.35,
    graph: 0.20,
};

const RERANK_WITHOUT_VECTORS: RerankWeights = RerankWeights {
    keyword: 0.45,
    entity: 0.25,
    similarity: 0.0,
    graph: 0.30,
};

pub(crate) struct Similarities<'a> {
    pub cosines: &'a [Scored],
    pub at: &'a HashMap<String, usize>,
}

impl Similarities<'_> {
    pub fn of(&self, id: &str) -> f64 {
        let Some(&idx) = self.at.get(id) else {
            return 0.0;
        };
        if idx >= self.cosines.len() || self.cosines[idx].id != id || !(self.cosines[idx].score > 0.0)
        {
            return 0.0;
        }
        self.cosines[idx].score
    }

    pub fn available(&self) -> bool {
        self.cosines.iter().any(|c| !c.score.is_nan())
    }
}

#[derive(Clone, Copy, Default)]
struct RecallSignals {
    keyword: f64,
    entity: f64,
    similarity: f64,
    graph: f64,
}

fn rerank_recall(candidates: &HashMap<String, RecallSignals>, with_vectors: bool) -> Vec<String> {
    let w = if with_vectors {
        RERANK_WITH_VECTORS
    } else {
        RERANK_WITHOUT_VECTORS
    };
    let mut first = true;
    let mut low = 0.0f64;
    let mut high = 0.0f64;
    for s in candidates.values() {
        if first || s.graph < low {
            low = s.graph;
        }
        if first || s.graph > high {
            high = s.graph;
        }
        first = false;
    }
    let mut span = high - low;
    if span == 0.0 {
        span = 1.0;
    }
    let mut hits = Vec::with_capacity(candidates.len());
    for (id, s) in candidates {
        let graph = (s.graph - low) / span;
        let score = w.keyword * s.keyword
            + w.entity * s.entity
            + w.similarity * s.similarity
            + w.graph * graph;
        hits.push(Scored {
            id: id.clone(),
            score,
        });
    }
    let len = hits.len();
    rank(hits, len)
}

#[derive(Clone)]
struct TraversalStep {
    id: String,
    kind: String,
    delta: f64,
}

impl DerivedIndex {
    #[inline]
    fn is_slot_alive(&self, slot: usize) -> bool {
        self.alive.get(slot).copied().unwrap_or(false)
    }

    pub fn active_docs(&self) -> Vec<QueryDoc> {
        if self.tombstones == 0 {
            return self.docs.clone();
        }
        let mut out = Vec::with_capacity(self.active_count);
        for (i, d) in self.docs.iter().enumerate() {
            if self.is_slot_alive(i) {
                out.push(d.clone());
            }
        }
        out
    }

    fn build_links(&mut self) {
        self.links.clear();
        self.replacements.clear();
        if self.link_source_slots.is_empty() {
            return;
        }
        for &src_slot_u32 in &self.link_source_slots {
            let src_slot = src_slot_u32 as usize;
            if !self.is_slot_alive(src_slot) {
                continue;
            }
            let source = &self.docs[src_slot];
            let Some(doc_entry) = self.meta.get(&source.id) else {
                continue;
            };
            let meta = &doc_entry.meta;
            if meta.links.is_empty() && meta.supersedes.is_none() {
                continue;
            }
            let mut links_buf: Vec<Link> = Vec::with_capacity(51);
            if let Some(ref sup) = meta.supersedes {
                links_buf.push(Link {
                    id: sup.id.clone(),
                    version: sup.version,
                    link_type: "supersedes".to_string(),
                    weight: 1.0,
                    authoritative: true,
                });
                let take = meta.links.len().min(50);
                links_buf.extend(meta.links[..take].iter().cloned());
            } else {
                let take = meta.links.len().min(50);
                links_buf.extend(meta.links[..take].iter().cloned());
            }
            let source_ver = meta.version;
            for link in links_buf {
                let Some(&target_slot_u32) = self.id_to_slot.get(link.id.as_str()) else {
                    continue;
                };
                let target_slot = target_slot_u32 as usize;
                if !self.is_slot_alive(target_slot) {
                    continue;
                }
                let target = &self.docs[target_slot];
                let target_ver = self.meta.get(&link.id).map(|d| d.meta.version).unwrap_or(0);
                if link.id == source.id
                    || link.version < 1
                    || link.version != target_ver
                    || !(link.weight > 0.0 && link.weight <= 1.0)
                {
                    continue;
                }
                if source.scope != target.scope
                    || source.workspace_id != target.workspace_id
                    || source.session_id != target.session_id
                {
                    continue;
                }
                if valid_link_type(&link.link_type) {
                    let target_id = link.id.clone();
                    let ltype = link.link_type.clone();
                    let lweight = link.weight;
                    self.links
                        .entry(source.id.clone())
                        .or_default()
                        .push(link);
                    let reverse = Link {
                        id: source.id.clone(),
                        version: source_ver,
                        link_type: ltype.clone(),
                        weight: lweight,
                        authoritative: false,
                    };
                    if ltype == "supersedes" {
                        self.replacements
                            .entry(target_id)
                            .or_default()
                            .push(reverse);
                    } else if ltype == "entity" || ltype == "semantic" {
                        self.links.entry(target_id).or_default().push(reverse);
                    }
                }
            }
        }
    }

    fn refresh_recent_from_time_set(&mut self, n: usize) {
        self.recent = self
            .time_set
            .iter()
            .take(n)
            .map(|k| k.id.clone())
            .collect();
    }

    fn insert_one_doc(&mut self, r: QueryDoc, meta: IndexMetadata, at: Option<DateTime<FixedOffset>>, policy: &IndexPolicy) {
        let slot = self.docs.len() as u32;
        let need_entities = policy.entities || policy.traversal;
        let need_words = policy.lexical || policy.traversal;

        let mut accepted_ents: Vec<String> = Vec::new();
        let mut lowered_ents: Vec<String> = Vec::new();
        if need_entities {
            let entities: Vec<String> = if meta.entities.is_empty()
                && meta.aliases.is_empty()
                && meta.derived_entities.is_empty()
                && meta.derived_aliases.is_empty()
            {
                r.plain_entities().to_vec()
            } else {
                let mut ents = if meta.entities.is_empty() && meta.aliases.is_empty() {
                    r.plain_entities().to_vec()
                } else {
                    let provided = merge_entities(&meta.entities, &meta.aliases);
                    resolve_entities(&r.search_text, &provided, EntityMode::Merge)
                };
                if !meta.derived_entities.is_empty() || !meta.derived_aliases.is_empty() {
                    let mut combined = meta.derived_entities.clone();
                    combined.extend(meta.derived_aliases.iter().cloned());
                    ents = merge_entities(&ents, &combined);
                }
                ents
            };
            let take = entities.len().min(64);
            let mut seen_low: HashSet<String> = HashSet::new();
            for entity in entities.into_iter().take(take) {
                if entity.len() <= 200 {
                    self.entities
                        .entry(entity.clone())
                        .or_default()
                        .push(slot);
                    *self.entity_counts.entry(entity.clone()).or_insert(0) += 1;
                    self.known.insert(entity.clone(), true);
                    if policy.traversal {
                        let low = crate::types::go_strings_to_lower(&entity);
                        if seen_low.insert(low.clone()) {
                            lowered_ents.push(low);
                        }
                    }
                    accepted_ents.push(entity);
                }
            }
        }
        if need_words {
            for word in r.nlp_words() {
                if let Some(list) = self.words.get_mut(word.as_str()) {
                    list.push(slot);
                } else {
                    self.words.insert(word.clone(), vec![slot]);
                }
            }
        }
        if !meta.links.is_empty() || meta.supersedes.is_some() {
            self.link_source_slots.push(slot);
        }
        if policy.recency {
            self.time_set
                .insert(TimeOrderKey::from_time_and_id(at, r.id.clone()));
        }
        if r.version_id > 0 {
            self.version_to_slot.insert(r.version_id, slot);
        }
        self.id_to_slot.insert(r.id.clone(), slot);
        self.meta.insert(r.id.clone(), IndexDocument { meta, at });
        self.slot_entities.push(accepted_ents.into_boxed_slice());
        self.named_lower.push(lowered_ents.into_boxed_slice());
        self.alive.push(true);
        self.docs.push(r);
        self.active_count += 1;
    }

    pub(crate) fn apply_fts_token_counts(&mut self, indexed: &[(i64, i64)]) {
        for &(ver, tok_cnt) in indexed {
            if let Some(&slot_u32) = self.version_to_slot.get(&ver) {
                let slot = slot_u32 as usize;
                if self.is_slot_alive(slot) && self.docs[slot].token_count != tok_cnt {
                    self.docs[slot] = self.docs[slot].with_token_count(tok_cnt);
                }
            }
        }
    }

    fn remove_one_doc_by_id(&mut self, id: &str, policy: &IndexPolicy) {
        let Some(slot_u32) = self.id_to_slot.remove(id) else {
            return;
        };
        let slot = slot_u32 as usize;
        if !self.is_slot_alive(slot) {
            return;
        }
        let old_ver = self.docs[slot].version_id;
        if old_ver > 0 {
            self.version_to_slot.remove(&old_ver);
        }
        self.alive[slot] = false;
        self.tombstones += 1;
        self.active_count = self.active_count.saturating_sub(1);
        if let Some(old_meta) = self.meta.remove(id) {
            if policy.recency {
                self.time_set.remove(&TimeOrderKey::from_time_and_id(
                    old_meta.at,
                    id.to_string(),
                ));
            }
        }
        for ent in self.slot_entities[slot].iter() {
            if let Some(cnt) = self.entity_counts.get_mut(ent.as_str()) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    self.entity_counts.remove(ent.as_str());
                    self.known.remove(ent.as_str());
                }
            }
        }
    }

    pub fn advance_with_deltas(
        &mut self,
        deltas: &[CommitDelta],
        req: &QueryRequest,
        derived_gen: &str,
    ) -> StoreResult<Option<(bool, Vec<QueryDoc>)>> {
        if !derived_gen.is_empty() || !self.generation.is_empty() || self.has_doc_links {
            return Ok(None);
        }
        let Some(ref policy) = req.index else {
            return Ok(None);
        };
        for d in deltas {
            for doc in &d.upserted_docs {
                if !doc.has_preextracted_meta() {
                    return Ok(None);
                }
                if let Some(m) = doc.base_index_meta() {
                    if !m.supersedes_docs.is_empty() || !m.wiki_refs.is_empty() {
                        return Ok(None);
                    }
                }
            }
        }

        let mut filter_req = req.clone();
        if policy.temporal {
            filter_req.input.remove("since");
            filter_req.input.remove("until");
        }
        let (since, until) = if policy.temporal {
            time_bounds(&req.input)?
        } else {
            (None, None)
        };

        let mut pure_append = self.tombstones == 0;
        let mut added_docs: Vec<QueryDoc> = Vec::new();
        let mut any_changed = false;

        for d in deltas {
            if !d.removed_ids.is_empty() {
                pure_append = false;
                for rem_id in &d.removed_ids {
                    if self.id_to_slot.contains_key(rem_id) {
                        self.remove_one_doc_by_id(rem_id, policy);
                        any_changed = true;
                    }
                }
            }
            let matching = candidates(&d.upserted_docs, &filter_req, None, "", true);
            for r in matching {
                if (self.docs.len() as u64) >= (u32::MAX as u64) {
                    return Ok(None);
                }
                if self.id_to_slot.contains_key(&r.id) {
                    pure_append = false;
                    self.remove_one_doc_by_id(&r.id, policy);
                }
                let meta = r.base_index_meta().cloned().unwrap_or_default();
                let at = index_time(&r, &meta);
                if policy.temporal {
                    if let Some(s) = since {
                        if compare_opt_time(at, Some(s)).is_lt() {
                            continue;
                        }
                    }
                    if let Some(u) = until {
                        if compare_opt_time(at, Some(u)).is_gt() {
                            continue;
                        }
                    }
                }
                added_docs.push(r.clone());
                self.insert_one_doc(r, meta, at, policy);
                any_changed = true;
            }
        }

        if self.tombstones > self.active_count && self.tombstones > 256 {
            return Ok(None);
        }
        if any_changed {
            if policy.relations || policy.supersedes || policy.traversal {
                self.build_links();
            }
            if policy.recency {
                self.refresh_recent_from_time_set(RECALL_ANCHORS);
            }
        }
        Ok(Some((pure_append, added_docs)))
    }

    fn rank_slot_postings_limited<'a>(
        &self,
        term_lists: impl IntoIterator<Item = &'a [u32]>,
        limit: usize,
    ) -> (Vec<String>, usize) {
        INT_SCORE_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let num_slots = self.docs.len();
            if sc.stamp.len() < num_slots {
                sc.stamp.resize(num_slots, 0);
                sc.scores.resize(num_slots, 0);
            }
            sc.gen = sc.gen.wrapping_add(1);
            if sc.gen == 0 {
                sc.stamp.fill(0);
                sc.gen = 1;
            }
            let gen = sc.gen;
            sc.touched.clear();
            let has_tombstones = self.tombstones > 0;

            for list in term_lists {
                for &slot_u32 in list {
                    let slot = slot_u32 as usize;
                    if has_tombstones && !self.alive[slot] {
                        continue;
                    }
                    if sc.stamp[slot] == gen {
                        sc.scores[slot] += 1;
                    } else {
                        sc.stamp[slot] = gen;
                        sc.scores[slot] = 1;
                        sc.touched.push(slot_u32);
                    }
                }
            }

            let total_hits = sc.touched.len();
            if total_hits == 0 {
                return (Vec::new(), 0);
            }
            let mut ranked_slots: Vec<(u32, i64)> = sc
                .touched
                .iter()
                .map(|&s| (s, sc.scores[s as usize]))
                .collect();
            let cmp_slot = |&(sa, ca): &(u32, i64), &(sb, cb): &(u32, i64)| -> Ordering {
                cb.cmp(&ca)
                    .then_with(|| self.docs[sa as usize].id.cmp(&self.docs[sb as usize].id))
            };
            if limit > 0 && ranked_slots.len() > limit {
                ranked_slots.select_nth_unstable_by(limit - 1, cmp_slot);
                ranked_slots.truncate(limit);
            }
            ranked_slots.sort_by(cmp_slot);
            let out = ranked_slots
                .into_iter()
                .map(|(s, _)| self.docs[s as usize].id.clone())
                .collect();
            (out, total_hits)
        })
    }

    fn word_rank(&self, query: &str) -> Vec<String> {
        self.word_rank_limited(query, 0).0
    }

    fn word_rank_limited(&self, query: &str, limit: usize) -> (Vec<String>, usize) {
        let terms = tokenize(query);
        if terms.is_empty() || self.docs.is_empty() {
            return (Vec::new(), 0);
        }
        let mut lists: Vec<&[u32]> = Vec::with_capacity(terms.len());
        for term in &terms {
            if let Some(slots) = self.words.get(term) {
                if !slots.is_empty() {
                    lists.push(slots.as_slice());
                }
            }
        }
        if lists.is_empty() {
            return (Vec::new(), 0);
        }
        self.rank_slot_postings_limited(lists, limit)
    }

    fn query_entities(&self, query: &str, raw: Option<&JsonValue>) -> (Vec<String>, Vec<String>) {
        let extracted = extract_entities_indexed(query, &self.known);
        let explicit: Vec<String> = raw
            .and_then(|v| serde_json::from_value::<Vec<String>>(v.clone()).ok())
            .unwrap_or_default();
        (merge_entities(&extracted, &explicit), explicit)
    }

    fn entity_rank(&self, query: &str, raw: Option<&JsonValue>) -> Vec<String> {
        self.entity_rank_limited(query, raw, 0).0
    }

    fn entity_rank_limited(
        &self,
        query: &str,
        raw: Option<&JsonValue>,
        limit: usize,
    ) -> (Vec<String>, usize) {
        if self.docs.is_empty() {
            return (Vec::new(), 0);
        }
        let (entities, explicit) = self.query_entities(query, raw);
        let hot_limit = 20usize.max(self.active_count / 5);
        let mut lists: Vec<&[u32]> = Vec::with_capacity(entities.len());
        for entity in &entities {
            let Some(slots) = self.entities.get(entity) else {
                continue;
            };
            let live_cnt = self
                .entity_counts
                .get(entity)
                .copied()
                .unwrap_or(slots.len());
            if live_cnt > hot_limit && !explicit.contains(entity) {
                continue;
            }
            if !slots.is_empty() {
                lists.push(slots.as_slice());
            }
        }
        if lists.is_empty() {
            return (Vec::new(), 0);
        }
        self.rank_slot_postings_limited(lists, limit)
    }

    fn related(
        &self,
        seeds: &[String],
        intent: Intent,
        supersedes: bool,
        limit: usize,
    ) -> Vec<String> {
        let mut scores: HashMap<String, i64> = HashMap::with_capacity(limit.min(64));
        let take = seeds.len().min(20);
        for (rank_idx, id) in seeds[..take].iter().enumerate() {
            let mut added = 0usize;
            let base_links = self.links.get(id).map(|v| v.as_slice()).unwrap_or(&[]);
            let repl_links = if supersedes {
                self.replacements.get(id).map(|v| v.as_slice()).unwrap_or(&[])
            } else {
                &[]
            };
            for link in base_links.iter().chain(repl_links.iter()) {
                if (link.link_type == "supersedes") != supersedes
                    || (!supersedes && !relation_for_intent(&link.link_type, intent))
                {
                    continue;
                }
                let delta = (link.weight * 1000.0) as i64 + 20 - (rank_idx as i64);
                *scores.entry(link.id.clone()).or_insert(0) += delta;
                added += 1;
                if added == 5 || scores.len() >= limit {
                    break;
                }
            }
            if scores.len() >= limit {
                break;
            }
        }
        ordered_scores(&scores)
    }

    fn by_time(&self, seeds: &[String], input: &JsonMap<String, JsonValue>) -> Vec<String> {
        let mut ids: Vec<String> = if seeds.is_empty()
            && (input.contains_key("since") || input.contains_key("until"))
        {
            if self.tombstones == 0 {
                self.docs.iter().map(|r| r.id.clone()).collect()
            } else {
                self.docs
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| self.is_slot_alive(i))
                    .map(|(_, r)| r.id.clone())
                    .collect()
            }
        } else {
            seeds.to_vec()
        };
        let order = string_value(input.get("timeOrder"));
        if !order.is_empty() {
            let oldest = order == "oldest";
            ids.sort_by(|a, b| {
                let ta = self.meta.get(a).and_then(|d| d.at);
                let tb = self.meta.get(b).and_then(|d| d.at);
                if oldest {
                    compare_opt_time(ta, tb)
                } else {
                    compare_opt_time(tb, ta)
                }
            });
        }
        ids
    }

    fn demote_superseded(&self, ids: &mut [String]) {
        if ids.len() <= 1 {
            return;
        }
        let mut stale: HashSet<String> = HashSet::new();
        for id in ids.iter() {
            if let Some(links) = self.links.get(id) {
                for link in links {
                    if link.link_type == "supersedes" && link.authoritative {
                        stale.insert(link.id.clone());
                    }
                }
            }
        }
        if stale.is_empty() {
            return;
        }
        ids.sort_by(|a, b| {
            let sa = stale.contains(a);
            let sb = stale.contains(b);
            sa.cmp(&sb)
        });
    }

    pub(crate) fn traverse(
        &self,
        anchors: &[Scored],
        intent: Intent,
        similar: Option<&Similarities<'_>>,
    ) -> HashMap<String, f64> {
        let budget = traversal_budget(intent);
        let mut top = 0.0f64;
        for a in anchors {
            if a.score > top {
                top = a.score;
            }
        }
        let normalize = |s: f64| -> f64 {
            if top > 0.0 {
                s / top
            } else {
                s
            }
        };

        let mut best: HashMap<String, f64> = HashMap::with_capacity(anchors.len() * 4);
        for a in anchors {
            best.insert(a.id.clone(), normalize(a.score));
        }

        let mut steps_cache: HashMap<String, Vec<TraversalStep>> =
            HashMap::with_capacity(anchors.len() * 4);
        let mut visited: HashSet<String> = HashSet::with_capacity(64);

        for anchor in anchors {
            visited.clear();
            self.beam(
                &anchor.id,
                normalize(anchor.score),
                intent,
                budget,
                similar,
                &mut steps_cache,
                &mut best,
                &mut visited,
            );
        }
        best
    }

    #[allow(clippy::too_many_arguments)]
    fn beam(
        &self,
        start: &str,
        score: f64,
        intent: Intent,
        budget: TraversalBudget,
        similar: Option<&Similarities<'_>>,
        steps_cache: &mut HashMap<String, Vec<TraversalStep>>,
        best: &mut HashMap<String, f64>,
        visited: &mut HashSet<String>,
    ) {
        visited.insert(start.to_string());
        let mut total = 1usize;
        let mut current = vec![Scored {
            id: start.to_string(),
            score,
        }];
        let mut next: Vec<Scored> = Vec::with_capacity(budget.width * 4);

        for _depth in 0..budget.depth {
            if current.is_empty() || total >= budget.visited {
                break;
            }
            next.clear();
            for node in &current {
                if total >= budget.visited {
                    break;
                }
                if !steps_cache.contains_key(&node.id) {
                    let built = self.build_steps_from(&node.id, intent, similar);
                    steps_cache.insert(node.id.clone(), built);
                }
                let steps = &steps_cache[&node.id];
                for step in steps {
                    if total >= budget.visited {
                        break;
                    }
                    let reached = node.score + step.delta;
                    match best.get_mut(&step.id) {
                        Some(old) => {
                            if reached > *old {
                                *old = reached;
                            }
                        }
                        None => {
                            best.insert(step.id.clone(), reached);
                        }
                    }
                    if visited.insert(step.id.clone()) {
                        total += 1;
                        next.push(Scored {
                            id: step.id.clone(),
                            score: reached,
                        });
                    }
                }
            }
            if next.len() > budget.width {
                top_scores(&mut next, budget.width);
            }
            next.sort_by(compare_score);
            current.clear();
            current.extend_from_slice(&next);
        }
    }

    fn build_steps_from(
        &self,
        id: &str,
        intent: Intent,
        similar: Option<&Similarities<'_>>,
    ) -> Vec<TraversalStep> {
        let Some(links) = self.links.get(id) else {
            return Vec::new();
        };
        let mut steps = Vec::with_capacity(links.len());
        for link in links {
            let Some(weight) = traversal_edge_weight(intent, &link.link_type) else {
                continue;
            };
            let mut delta = TRAVERSAL_STRUCTURAL * weight * link.weight;
            if let Some(sim) = similar {
                let s = sim.of(&link.id);
                if s > 0.0 {
                    delta += TRAVERSAL_SEMANTIC * s;
                }
            }
            steps.push(TraversalStep {
                id: link.id.clone(),
                kind: link.link_type.clone(),
                delta,
            });
        }
        steps.sort_by(|a, b| {
            if a.delta != b.delta {
                if a.delta > b.delta {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }
            } else {
                a.id.cmp(&b.id).then_with(|| a.kind.cmp(&b.kind))
            }
        });
        steps
    }

    pub(crate) fn recall(
        &self,
        anchors: &[Scored],
        intent: Intent,
        q_tokens: &HashSet<String>,
        q_entities: &[String],
        similar: Option<&Similarities<'_>>,
        limit: usize,
    ) -> (Vec<String>, usize) {
        let best = self.traverse(anchors, intent, similar);
        let mut ids: Vec<String> = best.keys().cloned().collect();
        ids.sort();

        let mut keyword_by_slot: HashMap<u32, usize> = HashMap::new();
        if !q_tokens.is_empty() && !self.docs.is_empty() {
            let mut best_slots: HashSet<u32> = HashSet::with_capacity(best.len());
            for id in best.keys() {
                if let Some(&slot) = self.id_to_slot.get(id.as_str()) {
                    if self.is_slot_alive(slot as usize) {
                        best_slots.insert(slot);
                    }
                }
            }
            if !best_slots.is_empty() {
                keyword_by_slot.reserve(best_slots.len());
                for token in q_tokens {
                    if let Some(doc_slots) = self.words.get(token) {
                        for &slot in doc_slots {
                            if best_slots.contains(&slot) {
                                *keyword_by_slot.entry(slot).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
        }

        let entities_lower: HashSet<String> = q_entities
            .iter()
            .map(|e| crate::types::go_strings_to_lower(e))
            .collect();
        let tok_denom = q_tokens.len() as f64;
        let ent_denom = (entities_lower.len().max(1)) as f64;
        let mut candidates_map: HashMap<String, RecallSignals> = HashMap::with_capacity(best.len());

        for id in &ids {
            let slot_opt = self
                .id_to_slot
                .get(id.as_str())
                .copied()
                .filter(|&s| self.is_slot_alive(s as usize));
            let mut signals = RecallSignals {
                similarity: similar.map_or(0.0, |s| s.of(id)),
                graph: best[id],
                keyword: 0.0,
                entity: 0.0,
            };
            if let Some(slot) = slot_opt {
                if !q_tokens.is_empty() {
                    signals.keyword =
                        (keyword_by_slot.get(&slot).copied().unwrap_or(0) as f64) / tok_denom;
                }
                if !entities_lower.is_empty() {
                    let named_list = &self.named_lower[slot as usize];
                    if !named_list.is_empty() {
                        let matched = named_list
                            .iter()
                            .filter(|low| entities_lower.contains(low.as_str()))
                            .count();
                        signals.entity = (matched as f64) / ent_denom;
                    }
                }
            }
            candidates_map.insert(id.clone(), signals);
        }

        let with_vectors = similar.is_some_and(|s| s.available());
        let mut ranked = rerank_recall(&candidates_map, with_vectors);
        if ranked.len() > limit {
            ranked.truncate(limit);
        }
        if intent == Intent::Why {
            ranked = self.causal_order(ranked);
        }
        let is_anchor: HashSet<&str> = anchors.iter().map(|a| a.id.as_str()).collect();
        let reached = ranked
            .iter()
            .filter(|id| !is_anchor.contains(id.as_str()))
            .count();
        (ranked, reached)
    }

    pub(crate) fn causal_order(&self, results: Vec<String>) -> Vec<String> {
        if results.len() <= 1 {
            return results;
        }
        let position: HashMap<&str, usize> = results
            .iter()
            .enumerate()
            .map(|(i, id)| (id.as_str(), i))
            .collect();
        let mut effects: Vec<Vec<usize>> = vec![Vec::new(); results.len()];
        let mut causes: Vec<usize> = vec![0; results.len()];
        for (i, id) in results.iter().enumerate() {
            if let Some(links) = self.links.get(id) {
                for link in links {
                    if link.link_type == "causal" {
                        if let Some(&at) = position.get(link.id.as_str()) {
                            effects[i].push(at);
                            causes[at] += 1;
                        }
                    }
                }
            }
        }
        let mut ready: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
        for (i, &c) in causes.iter().enumerate() {
            if c == 0 {
                ready.push(Reverse(i));
            }
        }
        let mut ordered = Vec::with_capacity(results.len());
        let mut placed = vec![false; results.len()];
        while let Some(Reverse(i)) = ready.pop() {
            ordered.push(results[i].clone());
            placed[i] = true;
            for &eff in &effects[i] {
                causes[eff] -= 1;
                if causes[eff] == 0 {
                    ready.push(Reverse(eff));
                }
            }
        }
        for (i, id) in results.into_iter().enumerate() {
            if !placed[i] {
                ordered.push(id);
            }
        }
        ordered
    }
}

// ======================= Session Neighbors Cache =======================

const MAX_SESSION_DELTA_DOCS: usize = 256;

#[derive(Debug, Default)]
struct SessionsBase {
    key: HashMap<String, String>,
    sessions: HashMap<String, Vec<String>>,
    position: HashMap<String, usize>,
}

#[derive(Debug, Default, Clone)]
pub(crate) struct Sessions {
    base: Arc<SessionsBase>,
    delta_docs: HashMap<String, (String, usize)>,
    delta_tails: HashMap<String, Vec<String>>,
}

impl Sessions {
    fn lookup_doc<'a>(&'a self, id: &str) -> Option<(&'a str, usize)> {
        if let Some((sk, pos)) = self.delta_docs.get(id) {
            return Some((sk.as_str(), *pos));
        }
        let sk = self.base.key.get(id)?;
        let pos = *self.base.position.get(id)?;
        Some((sk.as_str(), pos))
    }

    fn session_len(&self, sk: &str) -> usize {
        let base_len = self.base.sessions.get(sk).map_or(0, |v| v.len());
        let tail_len = self.delta_tails.get(sk).map_or(0, |v| v.len());
        base_len + tail_len
    }

    fn session_at<'a>(&'a self, sk: &str, idx: usize) -> &'a str {
        let base_slice = self.base.sessions.get(sk).map_or(&[][..], |v| v.as_slice());
        if idx < base_slice.len() {
            base_slice[idx].as_str()
        } else {
            self.delta_tails[sk][idx - base_slice.len()].as_str()
        }
    }

    fn try_append_deltas(&self, deltas: &[CommitDelta], scope: &Scope) -> Option<Sessions> {
        let source_set: Option<HashSet<&str>> = if scope.source_ids.len() > 4 {
            Some(scope.source_ids.iter().map(|s| s.as_str()).collect())
        } else {
            None
        };
        let mut next = self.clone();
        for d in deltas {
            if !d.removed_ids.is_empty() {
                return None;
            }
            for r in &d.upserted_docs {
                if !r.has_preextracted_meta() {
                    return None;
                }
                if r.state != "active"
                    || matches!(
                        r.kind.as_str(),
                        "memory-document" | "memory-index" | "memory-source"
                    )
                    || !visible_with_source_set(r, scope, source_set.as_ref())
                {
                    continue;
                }
                if next.lookup_doc(&r.id).is_some() {
                    return None;
                }
                if let Some(sk_str) = r.session_key() {
                    let pos = next.session_len(sk_str);
                    next.delta_tails
                        .entry(sk_str.to_string())
                        .or_default()
                        .push(r.id.clone());
                    next.delta_docs
                        .insert(r.id.clone(), (sk_str.to_string(), pos));
                    if next.delta_docs.len() > MAX_SESSION_DELTA_DOCS {
                        return None;
                    }
                }
            }
        }
        Some(next)
    }
}

const SESSION_ENTRIES: usize = 8;

#[derive(Default)]
struct SessionCacheInner {
    entries: HashMap<String, Arc<Sessions>>,
    order: Vec<String>,
    loading: HashSet<String>,
    latest_by_scope: HashMap<String, (i64, Arc<Sessions>)>,
}

#[derive(Default)]
pub(crate) struct SessionCache {
    mu: Mutex<SessionCacheInner>,
    cv: Condvar,
}

impl SessionCache {
    pub fn clear(&self) {
        let mut st = self.mu.lock();
        st.entries.clear();
        st.order.clear();
        st.latest_by_scope.clear();
    }

    pub fn latest_for_scope(&self, scope_only_key: &str) -> Option<(i64, Arc<Sessions>)> {
        self.mu.lock().latest_by_scope.get(scope_only_key).cloned()
    }

    pub fn record_latest_for_scope(&self, scope_only_key: String, rev: i64, sessions: Arc<Sessions>) {
        let mut st = self.mu.lock();
        if st
            .latest_by_scope
            .get(&scope_only_key)
            .is_none_or(|(prev_rev, _)| rev >= *prev_rev)
        {
            if st.latest_by_scope.len() >= 16 && !st.latest_by_scope.contains_key(&scope_only_key) {
                st.latest_by_scope.clear();
            }
            st.latest_by_scope.insert(scope_only_key, (rev, sessions));
        }
    }
    pub fn get(
        &self,
        key: &str,
        build: impl FnOnce() -> StoreResult<Arc<Sessions>>,
    ) -> StoreResult<Arc<Sessions>> {
        loop {
            {
                let mut st = self.mu.lock();
                if let Some(entry) = st.entries.get(key) {
                    return Ok(Arc::clone(entry));
                }
                if st.loading.contains(key) {
                    self.cv.wait(&mut st);
                    continue;
                }
                st.loading.insert(key.to_string());
            }

            struct SessionLoadGuard<'a> {
                cache: &'a SessionCache,
                key: String,
                active: bool,
            }
            impl Drop for SessionLoadGuard<'_> {
                fn drop(&mut self) {
                    if self.active {
                        let mut st = self.cache.mu.lock();
                        st.loading.remove(&self.key);
                        self.cache.cv.notify_all();
                    }
                }
            }
            let mut guard = SessionLoadGuard {
                cache: self,
                key: key.to_string(),
                active: true,
            };

            let built = build()?;
            {
                let mut st = self.mu.lock();
                while st.order.len() >= SESSION_ENTRIES {
                    let old = st.order.remove(0);
                    st.entries.remove(&old);
                }
                st.entries.insert(key.to_string(), Arc::clone(&built));
                st.order.push(key.to_string());
                st.loading.remove(key);
                guard.active = false;
                self.cv.notify_all();
            }
            return Ok(built);
        }
    }
}

fn build_session_only_scope_key(scope: &Scope) -> String {
    build_session_scope_cache_key("", scope)
}

fn build_session_scope_cache_key(hash: &str, scope: &Scope) -> String {
    let mut b = String::with_capacity(hash.len() + 64);
    b.push_str(hash);
    b.push('\x00');
    match &scope.workspace_id {
        Some(ws) => {
            b.push('1');
            b.push_str(ws);
        }
        None => b.push('0'),
    }
    b.push('\x00');
    match &scope.session_id {
        Some(sess) => {
            b.push('1');
            b.push_str(sess);
        }
        None => b.push('0'),
    }
    for sid in &scope.source_ids {
        b.push('\x00');
        b.push_str(sid);
    }
    b
}

fn write_place_key(b: &mut String, r: &InternalRecord) {
    b.push_str(&r.scope);
    b.push('\x00');
    match &r.workspace_id {
        Some(ws) => {
            b.push('1');
            b.push_str(ws);
        }
        None => b.push('0'),
    }
    b.push('\x00');
    match &r.session_id {
        Some(sess) => {
            b.push('1');
            b.push_str(sess);
        }
        None => b.push('0'),
    }
}

fn session_of(r: &InternalRecord, session: &str, document: &str, event_at: &str) -> Option<String> {
    if !session.is_empty() {
        let mut b = String::with_capacity(r.scope.len() + session.len() + 32);
        write_place_key(&mut b, r);
        b.push_str("\x00session\x00");
        b.push_str(session);
        return Some(b);
    }
    if !document.is_empty() {
        let mut b = String::with_capacity(r.scope.len() + document.len() + 32);
        write_place_key(&mut b, r);
        b.push_str("\x00document\x00");
        b.push_str(document);
        return Some(b);
    }
    for candidate in [Some(event_at), r.date.as_deref()] {
        let Some(val) = candidate else {
            continue;
        };
        if val.is_empty() {
            continue;
        }
        if let Some(day_str) = parse_session_day(val) {
            let mut b = String::with_capacity(r.scope.len() + 32);
            write_place_key(&mut b, r);
            b.push_str("\x00day\x00");
            b.push_str(&day_str);
            return Some(b);
        }
    }
    None
}

// ======================= Store Methods =======================

impl Store {
    pub(crate) fn cache(&self) -> Option<Arc<QueryCache>> {
        self.index_state.cache.lock().clone()
    }

    pub(crate) fn effective_lexical_and_derived_cache(&self) -> Arc<QueryCache> {
        self.cache()
            .unwrap_or_else(|| Arc::clone(&self.index_state.fallback_cache))
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn enable_fresh_query_cache(&self) -> Arc<QueryCache> {
        self.index_state.clear_fallback_cache();
        let c = Arc::new(QueryCache::new());
        *self.index_state.cache.lock() = Some(Arc::clone(&c));
        c
    }

    pub(crate) fn ensure_live_corpus_synced(
        &self,
        conn: &Connection,
        live_rev: i64,
        live_hash: &str,
    ) -> StoreResult<()> {
        let prev_rev_opt = {
            let mut lc = self.index_state.live_corpus.lock();
            if lc.initialized && lc.rev == live_rev && lc.hash == live_hash {
                if self.fts && lc.unindexed_fts_count > 0 {
                    let db_max: i64 = conn
                        .prepare_cached("SELECT COALESCE(MAX(version_id),0) FROM lexical_documents")?
                        .query_row([], |r| r.get(0))?;
                    if db_max > lc.last_fts_max_version {
                        let mut stmt = conn.prepare_cached(
                            "SELECT version_id, token_count FROM lexical_documents WHERE version_id > ?1",
                        )?;
                        let mut rows = stmt.query(params![lc.last_fts_max_version])?;
                        let mut pairs = Vec::new();
                        while let Some(row) = rows.next()? {
                            pairs.push((row.get(0)?, row.get(1)?));
                        }
                        if !pairs.is_empty() {
                            lc.apply_fts_token_counts(&pairs);
                        }
                    }
                }
                return Ok(());
            }
            if lc.initialized && live_rev > lc.rev && (live_rev - lc.rev) <= 256 {
                Some((lc.rev, lc.hash.clone()))
            } else {
                None
            }
        };

        if let Some((prev_rev, prev_hash)) = prev_rev_opt {
            let (removed_ids, upserted_docs) =
                self.query_records_delta_since(conn, prev_rev, live_rev)?;
            let mut lc = self.index_state.live_corpus.lock();
            if lc.initialized && lc.rev == prev_rev && lc.hash == prev_hash {
                lc.apply_delta(
                    CommitDelta {
                        from_rev: prev_rev,
                        to_rev: live_rev,
                        to_hash: live_hash.to_string(),
                        removed_ids,
                        upserted_docs,
                    },
                    self.fts,
                );
                return Ok(());
            }
            if lc.initialized && lc.rev == live_rev && lc.hash == live_hash {
                return Ok(());
            }
        }

        let docs = self.query_records_docs_at(conn, live_rev)?;
        let mut lc = self.index_state.live_corpus.lock();
        if !(lc.initialized && lc.rev == live_rev && lc.hash == live_hash) {
            lc.reset_from_docs(live_rev, live_hash.to_string(), docs, self.fts);
        }
        Ok(())
    }

    pub(crate) fn live_corpus_existing_seqs(
        &self,
        rev: i64,
        hash: &str,
        values: &[InternalRecord],
    ) -> Option<HashMap<String, i64>> {
        let lc = self.index_state.live_corpus.lock();
        if !lc.initialized || lc.rev != rev || lc.hash != hash {
            return None;
        }
        let mut out = HashMap::new();
        for r in values {
            if let Some(&seq) = lc.id_to_seq.get(&r.id) {
                out.insert(r.id.clone(), seq);
            }
        }
        Some(out)
    }

    pub(crate) fn stage_live_corpus_delta(&self, delta: StagedCorpusDelta) {
        self.index_state.live_corpus.lock().staged = Some(delta);
    }

    pub(crate) fn abort_staged_live_corpus(&self) {
        self.index_state.live_corpus.lock().staged = None;
    }

    pub(crate) fn commit_staged_live_corpus(&self) {
        let mut lc = self.index_state.live_corpus.lock();
        let Some(staged) = lc.staged.take() else {
            return;
        };
        if lc.initialized && lc.rev == staged.from_rev && lc.hash == staged.from_hash {
            if staged.to_max_seq > lc.max_seq {
                lc.max_seq = staged.to_max_seq;
            }
            lc.apply_delta(
                CommitDelta {
                    from_rev: staged.from_rev,
                    to_rev: staged.to_rev,
                    to_hash: staged.to_hash,
                    removed_ids: staged.removed_ids,
                    upserted_docs: staged.upserted_docs,
                },
                self.fts,
            );
        }
    }

    pub(crate) fn live_corpus_deltas_between(
        &self,
        from_rev: i64,
        to_rev: i64,
        to_hash: &str,
    ) -> Option<Vec<CommitDelta>> {
        self.index_state
            .live_corpus
            .lock()
            .deltas_between(from_rev, to_rev, to_hash)
    }

    pub(crate) fn on_lexical_versions_indexed(&self, indexed: &[(i64, i64)]) {
        if indexed.is_empty() {
            return;
        }
        {
            let mut lc = self.index_state.live_corpus.lock();
            if lc.initialized {
                lc.apply_fts_token_counts(indexed);
            }
        }
        if let Some(c) = self.cache() {
            let mut st = c.mu.lock();
            st.lexical_build += 1;
            st.prepared = None;
            st.clear_fts_postings_indexes();
            if let Some(mut all_sel) = st.all_selection.take() {
                Arc::make_mut(&mut all_sel).apply_fts_token_counts(indexed);
                if let Some(mut snap_arc) = st.snapshot.take() {
                    if snap_arc.len() == all_sel.docs.len() {
                        let snap_mut = Arc::make_mut(&mut snap_arc);
                        for &(ver, _) in indexed {
                            if let Some(&idx) = all_sel.wanted.get(&ver) {
                                if snap_mut.get(idx).is_some_and(|d| d.version_id == ver) {
                                    snap_mut[idx] = all_sel.docs[idx].clone();
                                }
                            }
                        }
                    }
                    st.snapshot = Some(snap_arc);
                }
                st.all_selection = Some(all_sel);
            }
            let keys: Vec<String> = st.selections.keys().cloned().collect();
            for k in keys {
                if let Some(mut sel) = st.selections.remove(&k) {
                    let shares_all = st
                        .all_selection
                        .as_ref()
                        .is_some_and(|a| Arc::ptr_eq(&sel, a));
                    if !shares_all {
                        Arc::make_mut(&mut sel).apply_fts_token_counts(indexed);
                    }
                    st.selections.insert(k, sel);
                }
            }
            for di in st.derived.values_mut() {
                Arc::make_mut(di).apply_fts_token_counts(indexed);
            }
        } else {
            let mut st = self.index_state.fallback_cache.mu.lock();
            for di in st.derived.values_mut() {
                Arc::make_mut(di).apply_fts_token_counts(indexed);
            }
        }
    }

    pub(crate) fn fast_count_active_source_documents(
        &self,
        conn: &Connection,
        rev: i64,
        source_id: &str,
    ) -> StoreResult<Option<usize>> {
        {
            let lc = self.index_state.live_corpus.lock();
            if lc.initialized {
                if lc.rev == rev {
                    return Ok(Some(
                        lc.active_docs_by_source.get(source_id).copied().unwrap_or(0),
                    ));
                }
                if let Some(ref staged) = lc.staged {
                    if staged.to_rev == rev && lc.rev == staged.from_rev {
                        let mut count = lc
                            .active_docs_by_source
                            .get(source_id)
                            .copied()
                            .unwrap_or(0);
                        let mut removed_checked: HashSet<&str> = HashSet::new();
                        for rem_id in &staged.removed_ids {
                            if removed_checked.insert(rem_id.as_str()) {
                                if let Some(&seq) = lc.id_to_seq.get(rem_id) {
                                    if let Some(old) = lc.by_seq.get(&seq) {
                                        if old.kind == "memory-document"
                                            && !old.is_deleted_doc()
                                            && old.data_source_id() == source_id
                                        {
                                            count = count.saturating_sub(1);
                                        }
                                    }
                                }
                            }
                        }
                        for doc in &staged.upserted_docs {
                            if removed_checked.insert(doc.id.as_str()) {
                                if let Some(&seq) = lc.id_to_seq.get(&doc.id) {
                                    if let Some(old) = lc.by_seq.get(&seq) {
                                        if old.kind == "memory-document"
                                            && !old.is_deleted_doc()
                                            && old.data_source_id() == source_id
                                        {
                                            count = count.saturating_sub(1);
                                        }
                                    }
                                }
                            }
                            if doc.kind == "memory-document"
                                && !doc.is_deleted_doc()
                                && doc.data_source_id() == source_id
                            {
                                count += 1;
                            }
                        }
                        return Ok(Some(count));
                    }
                }
            }
        }
        let (head_rev, head_hash) = resolve_revision(conn, "")?;
        if head_rev == rev {
            self.ensure_live_corpus_synced(conn, head_rev, &head_hash)?;
            let lc = self.index_state.live_corpus.lock();
            if lc.initialized && lc.rev == rev {
                return Ok(Some(
                    lc.active_docs_by_source.get(source_id).copied().unwrap_or(0),
                ));
            }
        }
        Ok(None)
    }

    pub(crate) fn fast_count_active_documents_by_source(
        &self,
        conn: &Connection,
        rev: i64,
    ) -> StoreResult<Option<HashMap<String, usize>>> {
        let (head_rev, head_hash) = resolve_revision(conn, "")?;
        if head_rev != rev {
            return Ok(None);
        }
        self.ensure_live_corpus_synced(conn, head_rev, &head_hash)?;
        let lc = self.index_state.live_corpus.lock();
        if lc.initialized && lc.rev == rev {
            return Ok(Some(lc.active_docs_by_source.clone()));
        }
        Ok(None)
    }

    pub(crate) fn fast_active_source_record_ids(
        &self,
        conn: &Connection,
        rev: i64,
        rev_hash: &str,
    ) -> StoreResult<Option<Vec<String>>> {
        let (head_rev, head_hash) = resolve_revision(conn, "")?;
        if head_rev != rev || head_hash != rev_hash {
            return Ok(None);
        }
        self.ensure_live_corpus_synced(conn, head_rev, &head_hash)?;
        let lc = self.index_state.live_corpus.lock();
        if lc.initialized && lc.rev == rev && lc.hash == rev_hash {
            return Ok(Some(lc.source_record_ids.values().cloned().collect()));
        }
        Ok(None)
    }

    pub(crate) fn fast_global_heads_for_sources(
        &self,
        conn: &Connection,
        rev: i64,
        rev_hash: &str,
        source_ids: &[String],
    ) -> StoreResult<Option<Vec<Head>>> {
        let (head_rev, head_hash) = resolve_revision(conn, "")?;
        if head_rev == rev && head_hash == rev_hash {
            self.ensure_live_corpus_synced(conn, head_rev, &head_hash)?;
        }
        let lc = self.index_state.live_corpus.lock();
        if !lc.initialized || lc.rev != rev || lc.hash != rev_hash {
            return Ok(None);
        }
        if source_ids.len() == 1 {
            let out = lc
                .global_heads_by_source
                .get(&source_ids[0])
                .map(|m| m.values().cloned().collect())
                .unwrap_or_default();
            return Ok(Some(out));
        }
        let mut seen = HashSet::with_capacity(source_ids.len());
        let mut pairs: Vec<(i64, Head)> = Vec::new();
        for sid in source_ids {
            if seen.insert(sid.as_str()) {
                if let Some(m) = lc.global_heads_by_source.get(sid) {
                    for (&seq, h) in m {
                        pairs.push((seq, h.clone()));
                    }
                }
            }
        }
        pairs.sort_by_key(|(seq, _)| *seq);
        Ok(Some(pairs.into_iter().map(|(_, h)| h).collect()))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fast_build_unrestricted_source_status(
        &self,
        conn: &Connection,
        rev: i64,
        rev_hash: &str,
        state: &crate::sources_records::SourceState,
        value: &RecordValue,
        completed: &BTreeMap<String, SourceProgress>,
    ) -> StoreResult<Option<Source>> {
        let source_id = state.spec.id.as_str();
        {
            let lc = self.index_state.live_corpus.lock();
            if lc.initialized {
                if lc.rev == rev && lc.hash == rev_hash {
                    let docs = lc.active_docs_by_source.get(source_id).copied().unwrap_or(0);
                    if let Some(hmap) = lc.global_heads_by_source.get(source_id) {
                        return Ok(Some(crate::sources_records::build_source_status_from_iter(
                            state,
                            value,
                            docs,
                            Some(hmap.len()),
                            hmap.values(),
                            completed,
                        )));
                    }
                    return Ok(Some(crate::sources_records::build_source_status_from_iter(
                        state,
                        value,
                        docs,
                        Some(0),
                        std::iter::empty(),
                        completed,
                    )));
                }
                if let Some(ref staged) = lc.staged {
                    if staged.to_rev == rev
                        && staged.to_hash == rev_hash
                        && lc.rev == staged.from_rev
                    {
                        let mut docs = lc.active_docs_by_source.get(source_id).copied().unwrap_or(0);
                        let mut removed_seqs: HashSet<i64> = HashSet::new();
                        let mut checked_ids: HashSet<&str> = HashSet::new();
                        for rem_id in &staged.removed_ids {
                            if checked_ids.insert(rem_id.as_str()) {
                                if let Some(&seq) = lc.id_to_seq.get(rem_id) {
                                    if let Some(old) = lc.by_seq.get(&seq) {
                                        if old.data_source_id() == source_id {
                                            if old.kind == "memory-document" && !old.is_deleted_doc()
                                            {
                                                docs = docs.saturating_sub(1);
                                            } else if LiveCorpusState::is_global_head_doc(old) {
                                                removed_seqs.insert(seq);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        let mut staged_heads: Vec<(i64, Head)> = Vec::new();
                        for doc in &staged.upserted_docs {
                            if checked_ids.insert(doc.id.as_str()) {
                                if let Some(&seq) = lc.id_to_seq.get(&doc.id) {
                                    if let Some(old) = lc.by_seq.get(&seq) {
                                        if old.data_source_id() == source_id {
                                            if old.kind == "memory-document" && !old.is_deleted_doc()
                                            {
                                                docs = docs.saturating_sub(1);
                                            } else if LiveCorpusState::is_global_head_doc(old) {
                                                removed_seqs.insert(seq);
                                            }
                                        }
                                    }
                                }
                            }
                            if doc.data_source_id() == source_id {
                                if doc.kind == "memory-document" && !doc.is_deleted_doc() {
                                    docs += 1;
                                } else if LiveCorpusState::is_global_head_doc(doc) {
                                    staged_heads.push((
                                        doc.seq,
                                        Head {
                                            id: doc.id.clone(),
                                            version: doc.version_id,
                                            source_id: source_id.to_string(),
                                            write_revision: doc.write_revision,
                                        },
                                    ));
                                }
                            }
                        }
                        let base_map = lc.global_heads_by_source.get(source_id);
                        let base_kept = base_map.map_or(0, |m| {
                            m.len().saturating_sub(
                                removed_seqs.iter().filter(|s| m.contains_key(s)).count(),
                            )
                        });
                        let total_heads = base_kept + staged_heads.len();
                        if completed.is_empty() && state.spec.consolidation != "manual" {
                            return Ok(Some(
                                crate::sources_records::build_source_status_from_iter(
                                    state,
                                    value,
                                    docs,
                                    Some(total_heads),
                                    std::iter::empty(),
                                    completed,
                                ),
                            ));
                        }
                        let mut combined: BTreeMap<i64, Head> = BTreeMap::new();
                        if let Some(m) = base_map {
                            for (&seq, h) in m {
                                if !removed_seqs.contains(&seq) {
                                    combined.insert(seq, h.clone());
                                }
                            }
                        }
                        for (seq, h) in staged_heads {
                            combined.insert(seq, h);
                        }
                        return Ok(Some(crate::sources_records::build_source_status_from_iter(
                            state,
                            value,
                            docs,
                            Some(combined.len()),
                            combined.values(),
                            completed,
                        )));
                    }
                }
            }
        }

        let (head_rev, head_hash) = resolve_revision(conn, "")?;
        if head_rev == rev && head_hash == rev_hash {
            self.ensure_live_corpus_synced(conn, head_rev, &head_hash)?;
            let lc = self.index_state.live_corpus.lock();
            if lc.initialized && lc.rev == rev && lc.hash == rev_hash {
                let docs = lc.active_docs_by_source.get(source_id).copied().unwrap_or(0);
                if let Some(hmap) = lc.global_heads_by_source.get(source_id) {
                    return Ok(Some(crate::sources_records::build_source_status_from_iter(
                        state,
                        value,
                        docs,
                        Some(hmap.len()),
                        hmap.values(),
                        completed,
                    )));
                }
                return Ok(Some(crate::sources_records::build_source_status_from_iter(
                    state,
                    value,
                    docs,
                    Some(0),
                    std::iter::empty(),
                    completed,
                )));
            }
        }
        Ok(None)
    }

    pub(crate) fn cached_vector(
        &self,
        hash: &str,
        cfg: &EmbeddingConfig,
        prefix: &str,
    ) -> Option<Vec<f32>> {
        let c = self.cache()?;
        let st = c.mu.lock();
        st.vectors.get(&vector_key(hash, cfg, prefix)).cloned()
    }

    pub(crate) fn keep_vector(
        &self,
        hash: &str,
        cfg: &EmbeddingConfig,
        prefix: &str,
        value: Vec<f32>,
    ) {
        if let Some(c) = self.cache() {
            let mut st = c.mu.lock();
            st.vectors.insert(vector_key(hash, cfg, prefix), value);
        }
    }

    pub(crate) fn cached_query_vector(&self, key: &str) -> Option<Vec<f32>> {
        let c = self.cache()?;
        let st = c.mu.lock();
        st.queries.get(key).cloned()
    }

    pub(crate) fn keep_query_vector(&self, key: String, value: Vec<f32>) {
        if let Some(c) = self.cache() {
            let mut st = c.mu.lock();
            if !st.queries.contains_key(&key) {
                st.queries.insert(key.clone(), value);
                st.query_order.push(key);
            }
            if st.query_order.len() > 256 {
                let oldest = st.query_order.remove(0);
                st.queries.remove(&oldest);
            }
        }
    }

    pub(crate) fn load_query_records(
        &self,
        rev: i64,
        hash: &str,
    ) -> StoreResult<Arc<Vec<QueryDoc>>> {
        let cache_opt = self.cache();
        let (head_rev, current) = {
            let conn = self.read_conn()?;
            let pair = resolve_revision(&conn, "")?;
            if pair.0 == rev && pair.1 == hash {
                self.ensure_live_corpus_synced(&conn, pair.0, &pair.1)?;
            }
            pair
        };

        struct SnapshotLoadGuard<'a> {
            cache: &'a QueryCache,
            active: bool,
        }
        impl Drop for SnapshotLoadGuard<'_> {
            fn drop(&mut self) {
                if self.active {
                    let mut st = self.cache.mu.lock();
                    st.snapshot_loading = false;
                    self.cache.cv.notify_all();
                }
            }
        }

        let mut lexical_build = 0u64;
        let mut load_guard: Option<SnapshotLoadGuard<'_>> = None;

        if let Some(ref c) = cache_opt {
            loop {
                let mut st = c.mu.lock();
                lexical_build = st.lexical_build;
                if st.snapshot_hash == hash {
                    if let Some(ref snap) = st.snapshot {
                        return Ok(Arc::clone(snap));
                    }
                }
                if st.snapshot_loading {
                    c.cv.wait(&mut st);
                    continue;
                }

                if rev == head_rev && hash == current && st.snapshot_rev > 0 && st.snapshot_rev < rev
                {
                    let snap_prev_rev = st.snapshot_rev;
                    if let Some(deltas) =
                        self.live_corpus_deltas_between(snap_prev_rev, rev, hash)
                    {
                        let pure_append = deltas.iter().all(|d| d.removed_ids.is_empty());
                        if pure_append {
                            if let Some(mut snap_arc) = st.snapshot.take() {
                                let snap_mut = Arc::make_mut(&mut snap_arc);
                                for d in &deltas {
                                    snap_mut.extend_from_slice(&d.upserted_docs);
                                }
                                st.current = current.clone();
                                st.snapshot_rev = rev;
                                st.snapshot_hash = hash.to_string();
                                st.snapshot = Some(Arc::clone(&snap_arc));
                                st.prepared = None;
                                st.clear_fts_postings_indexes();
                                if let Some(mut all_sel) = st.all_selection.take() {
                                    let sel_mut = Arc::make_mut(&mut all_sel);
                                    for d in &deltas {
                                        sel_mut.append_docs(&d.upserted_docs, true);
                                    }
                                    st.all_selection = Some(all_sel);
                                }
                                return Ok(snap_arc);
                            }
                        }
                    }
                }

                if st.current != current {
                    st.current = current.clone();
                    st.clear_fts_postings_indexes();
                    st.snapshot_rev = 0;
                    st.snapshot_hash.clear();
                    st.snapshot = None;
                    st.clear_selections();
                }
                st.snapshot_loading = true;
                load_guard = Some(SnapshotLoadGuard {
                    cache: c,
                    active: true,
                });
                break;
            }
        }

        let out_arc: Arc<Vec<QueryDoc>> = if rev == head_rev && hash == current {
            let lc = self.index_state.live_corpus.lock();
            if lc.initialized && lc.rev == rev && lc.hash == hash {
                Arc::new(lc.collect_docs_vec())
            } else {
                drop(lc);
                let conn = self.read_conn()?;
                Arc::new(self.query_records_docs_at(&conn, rev)?)
            }
        } else {
            let conn = self.read_conn()?;
            Arc::new(self.query_records_docs_at(&conn, rev)?)
        };

        if let Some(ref c) = cache_opt {
            let prepared = if out_arc.len() <= 500_000 {
                let pref = out_arc.len().min(300_000);
                Some(Arc::new(QuerySelection::new_with_prefix(
                    (*out_arc).clone(),
                    pref,
                )))
            } else {
                None
            };
            let mut st = c.mu.lock();
            if let Some(prep) = prepared {
                if st.current == current && st.lexical_build == lexical_build {
                    if st.snapshot_hash != hash {
                        st.prepared = None;
                    }
                    st.snapshot_rev = rev;
                    st.snapshot_hash = hash.to_string();
                    st.snapshot = Some(Arc::clone(&out_arc));
                    st.all_selection = Some(prep);
                }
            }
            st.snapshot_loading = false;
            if let Some(mut g) = load_guard {
                g.active = false;
            }
            c.cv.notify_all();
        }

        Ok(out_arc)
    }

    pub(crate) fn prepare_snapshot(&self) -> StoreResult<()> {
        let Some(c) = self.cache() else {
            return Ok(());
        };
        let (rev, hash) = {
            let conn = self.read_conn()?;
            resolve_revision(&conn, "")?
        };
        let all = self.load_query_records(rev, &hash)?;
        if all.len() > 200_000 {
            return Ok(());
        }
        let v_opt = {
            let st = c.mu.lock();
            if st.snapshot_hash != hash {
                return Ok(());
            }
            st.all_selection.clone()
        };
        if v_opt.is_none() {
            let _ = self.keep_selection(
                &format!("{hash}\nall"),
                &hash,
                rev,
                None,
                Arc::new(QuerySelection::new((*all).clone())),
                true,
            );
        }
        Ok(())
    }

    fn keep_selection(
        &self,
        key: &str,
        hash: &str,
        rev: i64,
        scope_fk: Option<&str>,
        mut v: Arc<QuerySelection>,
        full: bool,
    ) -> Arc<QuerySelection> {
        let Some(c) = self.cache() else {
            return v;
        };
        if v.docs.len() > 200_000 {
            return v;
        }
        let mut st = c.mu.lock();
        if st.snapshot_hash != hash {
            return v;
        }
        if let Some(old) = st.selections.get(key) {
            return Arc::clone(old);
        }
        if full {
            if st.all_selection.is_none() {
                st.all_selection = Some(Arc::clone(&v));
            }
            v = Arc::clone(st.all_selection.as_ref().expect("all_selection set"));
        }
        while st.selection_order.len() >= 16
            || (!full && st.selection_docs + v.docs.len() > 200_000)
        {
            if st.selection_order.is_empty() {
                break;
            }
            let oldest = st.selection_order.remove(0);
            if let Some(old) = st.selections.remove(&oldest) {
                let is_all = st
                    .all_selection
                    .as_ref()
                    .is_some_and(|all| Arc::ptr_eq(&old, all));
                if !is_all {
                    st.selection_docs = st.selection_docs.saturating_sub(old.docs.len());
                }
            }
        }
        if !full {
            st.selection_docs += v.docs.len();
        }
        st.selections.insert(key.to_string(), Arc::clone(&v));
        st.selection_order.push(key.to_string());
        if let Some(fk) = scope_fk {
            if rev == st.snapshot_rev {
                st.latest_selection_by_scope
                    .insert(fk.to_string(), (rev, key.to_string()));
            }
        }
        v
    }

    fn select_records(
        &self,
        rev: i64,
        all: &[QueryDoc],
        hash: &str,
        req: &QueryRequest,
        resolved_scope: Option<&ResolvedScope>,
        derived_gen: &str,
    ) -> Arc<QuerySelection> {
        if resolved_scope.is_some_and(|rs| rs.has_restrictions) {
            return Arc::new(QuerySelection::new(candidates(
                all,
                req,
                resolved_scope,
                "",
                true,
            )));
        }
        let key = search_key(hash, req, derived_gen);
        let scope_fk = scope_filter_key(req, derived_gen);
        if let Some(c) = self.cache() {
            let mut prev_sel_opt: Option<(i64, Arc<QuerySelection>)> = None;
            {
                let mut st = c.mu.lock();
                if let Some(v) = st.selections.get(&key).cloned() {
                    return v;
                }
                if st.snapshot_hash == hash && st.snapshot_rev == rev {
                    if let Some((prev_rev, prev_key)) =
                        st.latest_selection_by_scope.get(&scope_fk).cloned()
                    {
                        if prev_rev < rev {
                            if let Some(prev_sel) = st.selections.remove(&prev_key) {
                                let is_all = st
                                    .all_selection
                                    .as_ref()
                                    .is_some_and(|a| Arc::ptr_eq(&prev_sel, a));
                                if !is_all {
                                    st.selection_docs =
                                        st.selection_docs.saturating_sub(prev_sel.docs.len());
                                }
                                st.selection_order.retain(|k| k != &prev_key);
                                st.latest_selection_by_scope.remove(&scope_fk);
                                prev_sel_opt = Some((prev_rev, prev_sel));
                            }
                        }
                    }
                }
            }
            if let Some((prev_rev, mut prev_sel)) = prev_sel_opt {
                if let Some(deltas) = self.live_corpus_deltas_between(prev_rev, rev, hash) {
                    if deltas.iter().all(|d| d.removed_ids.is_empty()) {
                        let mut delta_docs = Vec::new();
                        for d in &deltas {
                            delta_docs.extend(candidates(&d.upserted_docs, req, None, "", true));
                        }
                        let full = prev_sel.docs.len() + delta_docs.len() == all.len();
                        if full {
                            let all_sel = {
                                let st = c.mu.lock();
                                if st.snapshot_hash == hash {
                                    st.all_selection.clone()
                                } else {
                                    None
                                }
                            };
                            if let Some(v) = all_sel {
                                return self.keep_selection(&key, hash, rev, Some(&scope_fk), v, true);
                            }
                        }
                        Arc::make_mut(&mut prev_sel).append_docs(&delta_docs, false);
                        return self.keep_selection(
                            &key,
                            hash,
                            rev,
                            Some(&scope_fk),
                            prev_sel,
                            full,
                        );
                    }
                }
            }
        }
        let docs = candidates(all, req, resolved_scope, "", true);
        let full = docs.len() == all.len();
        if full {
            if let Some(c) = self.cache() {
                let all_sel = {
                    let st = c.mu.lock();
                    if st.snapshot_hash == hash {
                        st.all_selection.clone()
                    } else {
                        None
                    }
                };
                if let Some(v) = all_sel {
                    return self.keep_selection(&key, hash, rev, Some(&scope_fk), v, true);
                }
            }
        }
        self.keep_selection(
            &key,
            hash,
            rev,
            Some(&scope_fk),
            Arc::new(QuerySelection::new(docs)),
            full,
        )
    }

    pub(crate) fn selection_df(
        &self,
        v: &Arc<QuerySelection>,
    ) -> StoreResult<Arc<HashMap<String, usize>>> {
        loop {
            {
                let mut st = v.inner.lock();
                if let Some(ref df) = st.df {
                    return Ok(Arc::clone(df));
                }
                if st.df_loading {
                    v.cv.wait(&mut st);
                    continue;
                }
                st.df_loading = true;
            }

            struct DfLoadGuard<'a> {
                sel: &'a QuerySelection,
                active: bool,
            }
            impl Drop for DfLoadGuard<'_> {
                fn drop(&mut self) {
                    if self.active {
                        let mut st = self.sel.inner.lock();
                        st.df_loading = false;
                        self.sel.cv.notify_all();
                    }
                }
            }
            let mut guard = DfLoadGuard {
                sel: v,
                active: true,
            };

            let (df, prepared) = self.build_statistics(v)?;
            if df.len() <= 150_000 {
                if let Some(prep) = prepared {
                    self.keep_prepared(v, prep);
                }
            }
            {
                let mut st = v.inner.lock();
                if df.len() <= 150_000 {
                    st.df = Some(Arc::clone(&df));
                }
                st.df_loading = false;
                guard.active = false;
                v.cv.notify_all();
            }
            return Ok(df);
        }
    }

    pub(crate) fn selection_tokens(
        &self,
        v: &QuerySelection,
        match_expr: &str,
        visit: impl FnMut(i64, &str),
    ) -> StoreResult<()> {
        let versions: Vec<i64> = if !match_expr.is_empty() && v.docs.len() > 2048 {
            let conn = self.read_conn()?;
            let mut stmt = conn.prepare_cached(
                "SELECT rowid FROM lexical_fts WHERE lexical_fts MATCH ?1 AND rowid>=?2 AND rowid<=?3",
            )?;
            let mut rows = stmt.query(params![match_expr, v.first, v.last])?;
            let mut out = Vec::new();
            while let Some(row) = rows.next()? {
                let ver: i64 = row.get(0)?;
                if v.wanted.contains_key(&ver) {
                    out.push(ver);
                }
            }
            out
        } else {
            v.docs.iter().map(|r| r.version_id).collect()
        };
        self.read_token_versions(&versions, visit)
    }

    pub(crate) fn read_token_versions(
        &self,
        versions: &[i64],
        mut visit: impl FnMut(i64, &str),
    ) -> StoreResult<()> {
        if versions.is_empty() {
            return Ok(());
        }
        let conn = self.read_conn()?;
        let mut stmt = conn.prepare_cached(
            "SELECT d.version_id, d.tokens FROM json_each(?1) AS wanted JOIN lexical_documents AS d ON d.version_id=wanted.value",
        )?;
        for part in versions.chunks(2048) {
            let json_ids = serde_json::to_string(part)?;
            let mut rows = stmt.query(params![json_ids])?;
            while let Some(row) = rows.next()? {
                let version: i64 = row.get(0)?;
                let text: String = row.get(1)?;
                visit(version, &text);
            }
        }
        Ok(())
    }

    fn rank_selection_cosines(
        &self,
        hash: &str,
        req: &QueryRequest,
        selection: &Arc<QuerySelection>,
        derived_gen: &str,
        keep_cosines: bool,
    ) -> StoreResult<(QueryResult, Option<Vec<Scored>>)> {
        let query = string_value(req.input.get("query"));
        let term = lower_text(query);
        let mut match_mode = string_value(req.input.get("match"));

        if match_mode == "bm25" && !term.is_empty() {
            if let Some(ids) = self.native_lexical(selection, &term, req.candidate_limit)? {
                return Ok((
                    QueryResult {
                        ids,
                        expansion: None,
                        index: None,
                    },
                    None,
                ));
            }
            match_mode = "words";
        }

        let words = (match_mode == "words" || match_mode == "hybrid") && !term.is_empty();
        let mut cosines: Option<Vec<Scored>> = None;
        let mut result = QueryResult {
            ids: Vec::new(),
            expansion: None,
            index: None,
        };

        if words {
            let (mut index, precomputed) =
                match self.query_lexical(hash, req, derived_gen, selection, &term)? {
                    Some(idx) => (idx, true),
                    None => (
                        self.lexical_for_docs(hash, req, derived_gen, &selection.docs)?,
                        false,
                    ),
                };
            let limit = if match_mode == "hybrid" && req.embedding.is_some() {
                200
            } else {
                index.n
            };
            result.ids = index.search_n(&term, limit);

            if match_mode == "hybrid" {
                if let Some(ref emb_cfg) = req.embedding {
                    let target = self.query_vector(query, emb_cfg)?;
                    let hits = self.selection_cosines(&target, selection, emb_cfg)?;
                    if keep_cosines {
                        cosines = Some(hits.clone());
                    }
                    let vec_ranked = rank(hits, 200);
                    result.ids = fuse(&[result.ids, vec_ranked]);
                }
            }

            if true_value(req.input.get("expand")) && !req.input.contains_key("cursor") {
                let top_len = result.ids.len().min(10);
                let top_ids = &result.ids[..top_len];
                if precomputed {
                    index = self.selection_feedback(selection, top_ids)?;
                }
                result.expansion = Some(index.feedback(top_ids, &term));
            }
        } else {
            let recent = req.input.get("recent") != Some(&JsonValue::Bool(false));
            result.ids = selection.query_ids(&term, recent);
        }

        Ok((result, cosines))
    }

    fn derived_generation(&self) -> StoreResult<String> {
        let conn = self.read_conn()?;
        let val: Option<String> = conn
            .prepare_cached("SELECT value FROM meta WHERE key='derived'")?
            .query_row([], |r| r.get(0))
            .optional()?;
        Ok(val.unwrap_or_default())
    }

    fn derived_rows(
        &self,
        wanted: &HashSet<String>,
    ) -> StoreResult<(String, HashMap<String, Vec<DerivedMetadata>>)> {
        let conn = self.read_conn()?;
        let mut stmt = conn.prepare_cached(
            "SELECT NULL, NULL, NULL, value FROM meta WHERE key='derived'
             UNION ALL
             SELECT source, id, version, meta FROM derived_metadata ORDER BY 1, 2",
        )?;
        let mut rows = stmt.query([])?;
        let mut generation = String::new();
        let mut out: HashMap<String, Vec<DerivedMetadata>> = HashMap::new();
        while let Some(row) = rows.next()? {
            let source: Option<String> = row.get(0)?;
            let id: Option<String> = row.get(1)?;
            let version: Option<i64> = row.get(2)?;
            let raw: String = row.get(3)?;
            if source.is_none() {
                generation = raw;
                continue;
            }
            let Some(rec_id) = id else {
                continue;
            };
            if !wanted.contains(&rec_id) {
                continue;
            }
            if let Ok(mut dm) = serde_json::from_str::<DerivedMetadata>(&raw) {
                if let Some(v) = version {
                    dm.version = v;
                }
                out.entry(rec_id).or_default().push(dm);
            }
        }
        Ok((generation, out))
    }

    fn load_index_metadata(
        &self,
        rev: i64,
        docs: &[QueryDoc],
        generation: &str,
    ) -> StoreResult<(HashMap<String, IndexMetadata>, String, bool)> {
        let mut wanted: HashSet<String> = HashSet::with_capacity(docs.len());
        let mut want_archived = false;
        let mut all_preextracted = true;
        for r in docs {
            wanted.insert(r.id.clone());
            if r.state != "active" {
                want_archived = true;
            }
            if !r.has_preextracted_meta() {
                all_preextracted = false;
            }
        }

        let mut out: HashMap<String, IndexMetadata> = HashMap::with_capacity(docs.len());
        let mut has_doc_links = false;
        if !docs.is_empty() {
            #[derive(Clone)]
            struct DocChunkRef {
                id: String,
                version: i64,
            }
            #[derive(Clone, PartialEq, Eq, Hash)]
            struct DocKey {
                source_id: String,
                doc_id: String,
            }

            let mut chunks_by_doc: HashMap<DocKey, Vec<DocChunkRef>> = HashMap::new();
            let mut title_by_doc: HashMap<DocKey, String> = HashMap::new();

            if all_preextracted {
                for r in docs {
                    if let Some(meta_ref) = r.base_index_meta() {
                        let meta = meta_ref.clone();
                        if !meta.supersedes_docs.is_empty() || !meta.wiki_refs.is_empty() {
                            has_doc_links = true;
                        }
                        if !meta.source_id.is_empty() && !meta.source_document_id.is_empty() {
                            let dk = DocKey {
                                source_id: meta.source_id.clone(),
                                doc_id: meta.source_document_id.clone(),
                            };
                            chunks_by_doc.entry(dk.clone()).or_default().push(DocChunkRef {
                                id: r.id.clone(),
                                version: meta.version,
                            });
                            if !meta.title.is_empty() && !title_by_doc.contains_key(&dk) {
                                title_by_doc.insert(dk, meta.title.clone());
                            }
                        }
                        out.insert(r.id.clone(), meta);
                    }
                }
            } else {
                let conn = self.read_conn()?;
                let mut sql = String::from(
                    "SELECT id, record_json FROM record_versions WHERE rev_from<=?1 AND (rev_to IS NULL OR rev_to>?1)",
                );
                if !want_archived {
                    sql.push_str(" AND state='active'");
                }
                sql.push_str(" ORDER BY seq");
                let mut stmt = conn.prepare_cached(&sql)?;
                let mut rows = stmt.query(params![rev])?;
                while let Some(row) = rows.next()? {
                    let id: String = row.get(0)?;
                    let raw: String = row.get(1)?;
                    if !wanted.contains(&id) {
                        continue;
                    }
                    if let Some(meta) = decode_index_metadata_from_record_json(&raw) {
                        if !meta.supersedes_docs.is_empty() || !meta.wiki_refs.is_empty() {
                            has_doc_links = true;
                        }
                        if !meta.source_id.is_empty() && !meta.source_document_id.is_empty() {
                            let dk = DocKey {
                                source_id: meta.source_id.clone(),
                                doc_id: meta.source_document_id.clone(),
                            };
                            chunks_by_doc.entry(dk.clone()).or_default().push(DocChunkRef {
                                id: id.clone(),
                                version: meta.version,
                            });
                            if !meta.title.is_empty() && !title_by_doc.contains_key(&dk) {
                                title_by_doc.insert(dk, meta.title.clone());
                            }
                        }
                        out.insert(id, meta);
                    }
                }
            }

            if has_doc_links {
                #[derive(Default)]
                struct SourceLookup {
                    lower_id: HashMap<String, String>,
                    no_ext_id: HashMap<String, String>,
                    base_counts: HashMap<String, usize>,
                    base_target: HashMap<String, String>,
                    title_counts: HashMap<String, usize>,
                    title_target: HashMap<String, String>,
                }
                let mut lookups: HashMap<String, SourceLookup> = HashMap::new();
                for dk in chunks_by_doc.keys() {
                    let lk = lookups.entry(dk.source_id.clone()).or_default();
                    let lower = crate::types::go_strings_to_lower(&dk.doc_id);
                    lk.lower_id.insert(lower.clone(), dk.doc_id.clone());
                    let ext = posix_ext(&lower);
                    let no_ext = lower.strip_suffix(ext).unwrap_or(&lower).to_string();
                    lk.no_ext_id.insert(no_ext, dk.doc_id.clone());
                    let base = posix_base(&lower);
                    let base_ext = posix_ext(base);
                    let base_no_ext = base.strip_suffix(base_ext).unwrap_or(base).to_string();
                    if !base_no_ext.is_empty() {
                        *lk.base_counts.entry(base_no_ext.clone()).or_insert(0) += 1;
                        lk.base_target.insert(base_no_ext, dk.doc_id.clone());
                    }
                    if let Some(t) = title_by_doc.get(dk) {
                        let t_low = crate::types::go_strings_to_lower(t.trim());
                        if !t_low.is_empty() {
                            *lk.title_counts.entry(t_low.clone()).or_insert(0) += 1;
                            lk.title_target.insert(t_low, dk.doc_id.clone());
                        }
                    }
                }

                let resolve_doc_targets =
                    |src_id: &str, from_doc_id: &str, raw_ref: &str| -> Vec<DocChunkRef> {
                        let replaced = raw_ref.replace('\\', "/");
                        let trimmed = replaced.trim();
                        let mut clean = trimmed
                            .strip_prefix("./")
                            .unwrap_or(trimmed)
                            .to_string();
                        if clean.is_empty() {
                            return Vec::new();
                        }
                        if clean.contains("../") || clean.starts_with('/') {
                            let mut from_dir = posix_dir(from_doc_id);
                            if from_dir == "." {
                                from_dir.clear();
                            }
                            let joined =
                                posix_join(&from_dir, clean.trim_start_matches('/'));
                            if !joined.starts_with("..") {
                                clean = joined;
                            }
                        }
                        if clean != from_doc_id {
                            if let Some(exact) = chunks_by_doc.get(&DocKey {
                                source_id: src_id.to_string(),
                                doc_id: clean.clone(),
                            }) {
                                if !exact.is_empty() {
                                    return exact.clone();
                                }
                            }
                        }
                        if let Some(lk) = lookups.get(src_id) {
                            let lower = crate::types::go_strings_to_lower(&clean);
                            let ext = posix_ext(&lower);
                            let lower_no_ext = lower.strip_suffix(ext).unwrap_or(&lower);
                            for cand_opt in [
                                lk.lower_id.get(&lower),
                                lk.no_ext_id.get(lower_no_ext),
                            ] {
                                if let Some(cand) = cand_opt {
                                    if !cand.is_empty() && cand != from_doc_id {
                                        return chunks_by_doc
                                            .get(&DocKey {
                                                source_id: src_id.to_string(),
                                                doc_id: cand.clone(),
                                            })
                                            .cloned()
                                            .unwrap_or_default();
                                    }
                                }
                            }
                            if lk.base_counts.get(lower_no_ext).copied() == Some(1) {
                                if let Some(cand) = lk.base_target.get(lower_no_ext) {
                                    if !cand.is_empty() && cand != from_doc_id {
                                        return chunks_by_doc
                                            .get(&DocKey {
                                                source_id: src_id.to_string(),
                                                doc_id: cand.clone(),
                                            })
                                            .cloned()
                                            .unwrap_or_default();
                                    }
                                }
                            }
                            if lk.title_counts.get(&lower).copied() == Some(1) {
                                if let Some(cand) = lk.title_target.get(&lower) {
                                    if !cand.is_empty() && cand != from_doc_id {
                                        return chunks_by_doc
                                            .get(&DocKey {
                                                source_id: src_id.to_string(),
                                                doc_id: cand.clone(),
                                            })
                                            .cloned()
                                            .unwrap_or_default();
                                    }
                                }
                            }
                        }
                        Vec::new()
                    };

                let ids_with_doc_links: Vec<String> = out
                    .iter()
                    .filter(|(_, m)| !m.supersedes_docs.is_empty() || !m.wiki_refs.is_empty())
                    .map(|(id, _)| id.clone())
                    .collect();

                for id in ids_with_doc_links {
                    let (src_id, src_doc_id, sup_docs, wiki_refs) = {
                        let m = &out[&id];
                        (
                            m.source_id.clone(),
                            m.source_document_id.clone(),
                            m.supersedes_docs.clone(),
                            m.wiki_refs.clone(),
                        )
                    };
                    let mut extra_links: Vec<Link> = Vec::new();
                    for sup_ref in &sup_docs {
                        let mut targets = resolve_doc_targets(&src_id, &src_doc_id, sup_ref);
                        if targets.is_empty() && sup_ref != &id {
                            if let Some(raw_target) = out.get(sup_ref) {
                                targets.push(DocChunkRef {
                                    id: sup_ref.clone(),
                                    version: raw_target.version,
                                });
                            }
                        }
                        for tc in targets {
                            extra_links.push(Link {
                                id: tc.id,
                                version: tc.version,
                                link_type: "supersedes".to_string(),
                                weight: 1.0,
                                authoritative: true,
                            });
                        }
                    }
                    for wiki_ref in &wiki_refs {
                        let targets = resolve_doc_targets(&src_id, &src_doc_id, wiki_ref);
                        if let Some(tc) = targets.first() {
                            extra_links.push(Link {
                                id: tc.id.clone(),
                                version: tc.version,
                                link_type: "entity".to_string(),
                                weight: 1.0,
                                authoritative: false,
                            });
                        }
                    }
                    if let Some(m) = out.get_mut(&id) {
                        m.links.extend(extra_links);
                    }
                }
            }
        }

        if generation.is_empty() {
            return Ok((out, String::new(), has_doc_links));
        }
        let (actual_gen, overlay) = self.derived_rows(&wanted)?;
        for (id, list) in overlay {
            if let Some(meta) = out.get_mut(&id) {
                for row in list {
                    if row.version >= 1 && row.version == meta.version {
                        meta.merge(row);
                    }
                }
            }
        }
        Ok((out, actual_gen, has_doc_links))
    }

    fn build_derived(
        &self,
        rev: i64,
        all: &[QueryDoc],
        req: &QueryRequest,
        resolved_scope: Option<&ResolvedScope>,
        derived_gen: &str,
    ) -> StoreResult<Arc<DerivedIndex>> {
        let policy = req.index.as_ref().expect("index policy present");
        let mut filter_req = req.clone();
        if policy.temporal {
            filter_req.input.remove("since");
            filter_req.input.remove("until");
        }
        let docs = candidates(all, &filter_req, resolved_scope, "", true);

        let (mut metadata, generation, has_doc_links) =
            self.load_index_metadata(rev, &docs, derived_gen)?;
        let (since, until) = if policy.temporal {
            time_bounds(&req.input)?
        } else {
            (None, None)
        };

        let mut index = DerivedIndex {
            generation,
            docs: Vec::with_capacity(docs.len()),
            alive: Vec::with_capacity(docs.len()),
            active_count: 0,
            tombstones: 0,
            id_to_slot: HashMap::with_capacity(docs.len()),
            version_to_slot: HashMap::with_capacity(docs.len()),
            meta: HashMap::with_capacity(docs.len()),
            entities: HashMap::with_capacity((docs.len() * 2 + 8).min(4096)),
            entity_counts: HashMap::with_capacity((docs.len() * 2 + 8).min(4096)),
            slot_entities: Vec::with_capacity(docs.len()),
            known: HashMap::with_capacity((docs.len() * 2 + 8).min(4096)),
            words: HashMap::with_capacity((docs.len() * 8 + 8).min(8192)),
            links: HashMap::new(),
            replacements: HashMap::new(),
            recent: Vec::new(),
            time_set: BTreeSet::new(),
            named_lower: Vec::with_capacity(docs.len()),
            link_source_slots: Vec::new(),
            has_doc_links,
        };

        for r in docs {
            let meta = metadata.remove(&r.id).unwrap_or_default();
            let at = index_time(&r, &meta);
            if policy.temporal {
                if let Some(s) = since {
                    if compare_opt_time(at, Some(s)).is_lt() {
                        continue;
                    }
                }
                if let Some(u) = until {
                    if compare_opt_time(at, Some(u)).is_gt() {
                        continue;
                    }
                }
            }
            index.insert_one_doc(r, meta, at, policy);
        }

        if policy.relations || policy.supersedes || policy.traversal {
            index.build_links();
        }
        if policy.recency {
            index.refresh_recent_from_time_set(RECALL_ANCHORS);
        }
        Ok(Arc::new(index))
    }

    fn derived_cached(
        &self,
        rev: i64,
        hash: &str,
        all: &[QueryDoc],
        req: &QueryRequest,
        resolved_scope: Option<&ResolvedScope>,
        derived_gen: &str,
    ) -> StoreResult<(Arc<DerivedIndex>, Option<Vec<QueryDoc>>)> {
        if resolved_scope.is_some_and(|rs| rs.has_restrictions) {
            return Ok((
                self.build_derived(rev, all, req, resolved_scope, derived_gen)?,
                None,
            ));
        }
        let c = self.effective_lexical_and_derived_cache();
        let key = search_key(hash, req, derived_gen);
        let scope_fk = scope_filter_key(req, derived_gen);

        struct DerivedLoadGuard<'a> {
            cache: &'a QueryCache,
            active: bool,
        }
        impl Drop for DerivedLoadGuard<'_> {
            fn drop(&mut self) {
                if self.active {
                    let mut st = self.cache.mu.lock();
                    st.derived_loading = false;
                    self.cache.cv.notify_all();
                }
            }
        }

        let mut prev_candidate: Option<(i64, String, Arc<DerivedIndex>)> = None;
        let mut guard = loop {
            let mut st = c.mu.lock();
            if let Some(existing) = st.derived.get(&key) {
                return Ok((Arc::clone(existing), None));
            }
            if st.derived_loading {
                c.cv.wait(&mut st);
                continue;
            }
            if let Some((prev_rev, prev_key)) = st.latest_derived_by_scope.get(&scope_fk).cloned() {
                if prev_rev < rev {
                    if let Some(prev_di) = st.derived.remove(&prev_key) {
                        st.derived_docs = st.derived_docs.saturating_sub(prev_di.docs.len());
                        st.derived_order.retain(|k| k != &prev_key);
                        st.latest_derived_by_scope.remove(&scope_fk);
                        prev_candidate = Some((prev_rev, prev_key, prev_di));
                    }
                }
            }
            st.derived_loading = true;
            break DerivedLoadGuard {
                cache: &c,
                active: true,
            };
        };

        let mut pure_append_added: Option<Vec<QueryDoc>> = None;
        let mut advanced_opt: Option<Arc<DerivedIndex>> = None;

        if let Some((prev_rev, _prev_key, mut prev_arc)) = prev_candidate {
            if let Some(deltas) = self.live_corpus_deltas_between(prev_rev, rev, hash) {
                let di_mut = Arc::make_mut(&mut prev_arc);
                if let Some((pure_append, added_docs)) =
                    di_mut.advance_with_deltas(&deltas, req, derived_gen)?
                {
                    if pure_append {
                        pure_append_added = Some(added_docs);
                    }
                    advanced_opt = Some(prev_arc);
                }
            }
        }

        let index = match advanced_opt {
            Some(di) => di,
            None => self.build_derived(rev, all, req, resolved_scope, derived_gen)?,
        };
        if index.docs.len() > 200_000 {
            return Ok((index, pure_append_added));
        }
        let pub_key = search_key(hash, req, &index.generation);
        let pub_fk = scope_filter_key(req, &index.generation);
        let mut st = c.mu.lock();
        st.derived_loading = false;
        guard.active = false;
        c.cv.notify_all();

        if let Some(existing) = st.derived.get(&pub_key) {
            return Ok((Arc::clone(existing), None));
        }
        while st.derived_order.len() >= 4 || st.derived_docs + index.docs.len() > 200_000 {
            if st.derived_order.is_empty() {
                break;
            }
            let old = st.derived_order.remove(0);
            if let Some(old_idx) = st.derived.remove(&old) {
                st.derived_docs = st.derived_docs.saturating_sub(old_idx.docs.len());
            }
        }
        st.derived_docs += index.docs.len();
        st.derived.insert(pub_key.clone(), Arc::clone(&index));
        st.derived_order.push(pub_key.clone());
        st.latest_derived_by_scope.insert(pub_fk, (rev, pub_key));
        Ok((index, pure_append_added))
    }

    fn indexed_selection(
        &self,
        req: &QueryRequest,
        resolved_scope: Option<&ResolvedScope>,
        derived_gen: &str,
    ) -> StoreResult<(String, Arc<DerivedIndex>, Arc<QuerySelection>)> {
        let (rev, hash) = {
            let conn = self.read_conn()?;
            resolve_revision(&conn, &req.revision)?
        };
        let all = self.load_query_records(rev, &hash)?;
        let (index, pure_append_added) =
            self.derived_cached(rev, &hash, &all, req, resolved_scope, derived_gen)?;
        if resolved_scope.is_some_and(|rs| rs.has_restrictions) {
            let sel = Arc::new(QuerySelection::new(index.active_docs()));
            return Ok((hash, index, sel));
        }
        let key = search_key(&hash, req, &index.generation);
        let scope_fk = scope_filter_key(req, &index.generation);
        if let Some(c) = self.cache() {
            let mut prev_sel_opt: Option<Arc<QuerySelection>> = None;
            {
                let mut st = c.mu.lock();
                if let Some(sel) = st.selections.get(&key).cloned() {
                    return Ok((hash, index, sel));
                }
                if pure_append_added.is_some() && st.snapshot_hash == hash && st.snapshot_rev == rev {
                    if let Some((_, prev_key)) = st.latest_selection_by_scope.get(&scope_fk).cloned()
                    {
                        if let Some(prev_sel) = st.selections.remove(&prev_key) {
                            let is_all = st
                                .all_selection
                                .as_ref()
                                .is_some_and(|a| Arc::ptr_eq(&prev_sel, a));
                            if !is_all {
                                st.selection_docs =
                                    st.selection_docs.saturating_sub(prev_sel.docs.len());
                            }
                            st.selection_order.retain(|k| k != &prev_key);
                            st.latest_selection_by_scope.remove(&scope_fk);
                            if !is_all {
                                prev_sel_opt = Some(prev_sel);
                            }
                        }
                    }
                }
            }
            if let (Some(mut prev_sel), Some(ref added)) = (prev_sel_opt, &pure_append_added) {
                Arc::make_mut(&mut prev_sel).append_docs(added, false);
                if prev_sel.docs.len() == index.active_count {
                    let sel = self.keep_selection(
                        &key,
                        &hash,
                        rev,
                        Some(&scope_fk),
                        prev_sel,
                        false,
                    );
                    return Ok((hash, index, sel));
                }
            }
        }
        let sel = self.keep_selection(
            &key,
            &hash,
            rev,
            Some(&scope_fk),
            Arc::new(QuerySelection::new(index.active_docs())),
            false,
        );
        Ok((hash, index, sel))
    }

    fn query_indexed(
        &self,
        req: QueryRequest,
        resolved_scope: Option<&ResolvedScope>,
    ) -> StoreResult<QueryResult> {
        if req.candidate_limit > 2000 {
            return Err(StoreError::other(
                "candidateLimit must be between 1 and 2000",
            ));
        }
        let limit = if req.candidate_limit == 0 {
            200
        } else {
            req.candidate_limit
        };
        let initial_gen = self.derived_generation()?;
        let (hash, index, selection) =
            self.indexed_selection(&req, resolved_scope, &initial_gen)?;
        let policy = req.index.as_ref().expect("enabled index policy");
        let (mut result, cosines) = self.rank_selection_cosines(
            &hash,
            &req,
            &selection,
            &index.generation,
            policy.traversal,
        )?;

        let mut info = IndexResult {
            policy: policy.identity(),
            revision: hash,
            routes: BTreeMap::from([("base".to_string(), result.ids.len())]),
            indexed: index.active_count,
            truncated: false,
        };

        let query_str = string_value(req.input.get("query"));
        if query_str.is_empty()
            || req.input.contains_key("id")
            || req.input.contains_key("ids")
        {
            result.index = Some(info);
            return Ok(result);
        }

        let base_take = limit.min(result.ids.len());
        let mut lists: Vec<Vec<String>> = vec![result.ids[..base_take].to_vec()];
        let has_restrictions = resolved_scope.is_some_and(|rs| rs.has_restrictions);

        fn record_route(
            name: &str,
            mut ids: Vec<String>,
            has_restrictions: bool,
            selection: &QuerySelection,
            limit: usize,
            info: &mut IndexResult,
            lists: &mut Vec<Vec<String>>,
        ) {
            if has_restrictions {
                ids.retain(|id| selection.by_id.contains_key(id));
            }
            info.routes.insert(name.to_string(), ids.len());
            if ids.len() > limit {
                info.truncated = true;
            }
            if !ids.is_empty() {
                let take = limit.min(ids.len());
                lists.push(ids[..take].to_vec());
            }
        }

        if policy.lexical {
            if has_restrictions {
                record_route(
                    "lexical",
                    index.word_rank(query_str),
                    true,
                    &selection,
                    limit,
                    &mut info,
                    &mut lists,
                );
            } else {
                let (top_ids, total_len) = index.word_rank_limited(query_str, limit);
                info.routes.insert("lexical".to_string(), total_len);
                if total_len > limit {
                    info.truncated = true;
                }
                if !top_ids.is_empty() {
                    lists.push(top_ids);
                }
            }
        }
        if policy.entities {
            if has_restrictions {
                record_route(
                    "entities",
                    index.entity_rank(query_str, req.input.get("entities")),
                    true,
                    &selection,
                    limit,
                    &mut info,
                    &mut lists,
                );
            } else {
                let (top_ids, total_len) =
                    index.entity_rank_limited(query_str, req.input.get("entities"), limit);
                info.routes.insert("entities".to_string(), total_len);
                if total_len > limit {
                    info.truncated = true;
                }
                if !top_ids.is_empty() {
                    lists.push(top_ids);
                }
            }
        }
        if policy.recency {
            if has_restrictions {
                record_route(
                    "recency",
                    index.recent.clone(),
                    true,
                    &selection,
                    limit,
                    &mut info,
                    &mut lists,
                );
            } else {
                let total_len = index.recent.len();
                info.routes.insert("recency".to_string(), total_len);
                if total_len > limit {
                    info.truncated = true;
                }
                if total_len > 0 {
                    let take = limit.min(total_len);
                    lists.push(index.recent[..take].to_vec());
                }
            }
        }

        let fused = fuse_ranked(&lists);
        let seeds = scored_ids(&fused);
        let mut intent = detect_intent(query_str);
        let raw_intent = string_value(req.input.get("intent"));
        if !raw_intent.is_empty() {
            intent = intent_from_str(raw_intent)?;
        }

        if policy.relations {
            record_route(
                "relations",
                index.related(&seeds, intent, false, limit),
                has_restrictions,
                &selection,
                limit,
                &mut info,
                &mut lists,
            );
        }
        if policy.traversal {
            let q_tokens = tokenize(query_str);
            let (q_entities, _) = index.query_entities(query_str, req.input.get("entities"));
            let similar = cosines.as_ref().map(|c| Similarities {
                cosines: c.as_slice(),
                at: &selection.by_id,
            });
            let anchor_slice = &fused[..RECALL_ANCHORS.min(fused.len())];
            let (route, reached) = index.recall(
                anchor_slice,
                intent,
                &q_tokens,
                &q_entities,
                similar.as_ref(),
                limit,
            );
            record_route(
                "traversal",
                route,
                has_restrictions,
                &selection,
                limit,
                &mut info,
                &mut lists,
            );
            info.routes.insert("traversal+".to_string(), reached);
        }
        if policy.supersedes
            && !true_value(req.input.get("history"))
            && !req.input.contains_key("until")
        {
            record_route(
                "supersedes",
                index.related(&seeds, intent, true, limit),
                has_restrictions,
                &selection,
                limit,
                &mut info,
                &mut lists,
            );
        }
        if policy.temporal && req.input.contains_key("timeOrder") {
            let to = string_value(req.input.get("timeOrder"));
            if to != "oldest" && to != "newest" {
                return Err(StoreError::other("timeOrder must be oldest or newest"));
            }
        }
        if policy.temporal
            && (req.input.contains_key("timeOrder")
                || req.input.contains_key("since")
                || req.input.contains_key("until"))
        {
            record_route(
                "temporal",
                index.by_time(&seeds, &req.input),
                has_restrictions,
                &selection,
                limit,
                &mut info,
                &mut lists,
            );
        }

        result.ids = fuse(&lists);
        if policy.temporal && req.input.contains_key("timeOrder") {
            result.ids = index.by_time(&result.ids, &req.input);
        } else if policy.supersedes
            && !true_value(req.input.get("history"))
            && !req.input.contains_key("until")
        {
            index.demote_superseded(&mut result.ids);
        }

        let base_len = info.routes.get("base").copied().unwrap_or(0);
        info.truncated = info.truncated || result.ids.len() > limit || base_len > limit;
        if result.ids.len() > limit {
            result.ids.truncate(limit);
        }
        result.index = Some(info);
        Ok(result)
    }

    fn try_cold_direct_bm25_query(
        &self,
        conn: &Connection,
        rev: i64,
        req: &QueryRequest,
    ) -> StoreResult<Option<QueryResult>> {
        if !self.fts
            || req.candidate_limit == 0
            || req.candidate_limit == crate::types::NEG_USIZE_SENTINEL
            || string_value(req.input.get("match")) != "bm25"
        {
            return Ok(None);
        }
        if self.index_state.live_corpus.lock().initialized {
            return Ok(None);
        }
        if self
            .cache()
            .is_some_and(|c| c.mu.lock().snapshot.is_some())
        {
            return Ok(None);
        }
        if true_value(req.input.get("archived"))
            || true_value(req.input.get("expand"))
            || req.input.contains_key("cursor")
            || req.input.contains_key("id")
            || req.input.contains_key("ids")
            || req.input.contains_key("kind")
            || req.input.contains_key("date")
            || req.input.contains_key("status")
            || req.input.contains_key("since")
            || req.input.contains_key("until")
        {
            return Ok(None);
        }
        let term = lower_text(string_value(req.input.get("query")));
        if term.is_empty() {
            return Ok(None);
        }

        let max_lex_ver: i64 = conn
            .prepare_cached("SELECT COALESCE(MAX(version_id), 0) FROM lexical_documents")?
            .query_row([], |r| r.get(0))?;
        if max_lex_ver <= 0 || (max_lex_ver as u64) > (u32::MAX as u64) {
            return Ok(None);
        }
        let has_unindexed_tail: i64 = conn
            .prepare_cached(
                "SELECT EXISTS(SELECT 1 FROM record_versions WHERE rowid > ?1 AND rev_from <= ?2 AND (rev_to IS NULL OR rev_to > ?2))",
            )?
            .query_row(params![max_lex_ver, rev], |r| r.get(0))?;
        if has_unindexed_tail != 0 {
            return Ok(None);
        }
        let has_bad_tok: i64 = conn
            .prepare_cached(
                "SELECT EXISTS(SELECT 1 FROM lexical_documents WHERE token_count < 0 OR token_count > 4294967295)",
            )?
            .query_row([], |r| r.get(0))?;
        if has_bad_tok != 0 {
            return Ok(None);
        }
        if max_lex_ver <= 256 {
            let has_gap: i64 = conn
                .prepare_cached(
                    "SELECT EXISTS(SELECT 1 FROM record_versions r LEFT JOIN lexical_documents l ON l.version_id = r.rowid WHERE r.rev_from <= ?1 AND (r.rev_to IS NULL OR r.rev_to > ?1) AND l.version_id IS NULL)",
                )?
                .query_row(params![rev], |r| r.get(0))?;
            if has_gap != 0 {
                return Ok(None);
            }
        }

        let mut terms = Vec::new();
        let mut seen = HashSet::new();
        for token in crate::lexical::tokens(&term) {
            if token.len() > 32768 {
                return Ok(None);
            }
            if seen.insert(token.clone()) {
                terms.push(format!("\"{}\"", token.replace('"', "\"\"")));
            }
        }
        if terms.is_empty() {
            return Ok(Some(QueryResult {
                ids: Vec::new(),
                expansion: None,
                index: None,
            }));
        }

        let match_expr = terms.join(" OR ");
        let limit = req.candidate_limit;
        let need_source: i64 = if req.scope.source_ids.is_empty() { 0 } else { 1 };
        let source_set: Option<HashSet<&str>> = if req.scope.source_ids.len() > 4 {
            Some(req.scope.source_ids.iter().map(|s| s.as_str()).collect())
        } else {
            None
        };

        let mut stmt = conn.prepare_cached(
            "SELECT r.id, r.rev_from, r.rev_to, r.state, r.scope, r.workspace_id, r.session_id,
                    CASE WHEN ?3 = 1 AND r.state = 'active' AND json_type(r.record_json, '$.data.sourceId') = 'text'
                         THEN json_extract(r.record_json, '$.data.sourceId')
                         ELSE '' END
             FROM (
                 SELECT rowid AS ver_id
                 FROM lexical_fts
                 WHERE lexical_fts MATCH ?1
                 ORDER BY bm25(lexical_fts), rowid
                 LIMIT ?2
             ) f
             LEFT JOIN record_versions r ON r.rowid = f.ver_id",
        )?;

        let mut sql_limit = limit.saturating_add(64).max(limit.saturating_mul(2));
        loop {
            let mut rows = stmt.query(params![&match_expr, sql_limit as i64, need_source])?;
            let mut ids = Vec::with_capacity(limit);
            let mut fetched = 0usize;
            while let Some(row) = rows.next()? {
                fetched += 1;
                let Some(id): Option<String> = row.get(0)? else {
                    continue;
                };
                let rev_from: i64 = row.get(1)?;
                let rev_to: Option<i64> = row.get(2)?;
                let state: String = row.get(3)?;
                if state != "active" || rev_from > rev || rev_to.is_some_and(|rt| rt <= rev) {
                    continue;
                }
                let r_scope: String = row.get(4)?;
                let r_ws: Option<String> = row.get(5)?;
                let r_sess: Option<String> = row.get(6)?;
                let sid: String = row.get(7)?;

                let vis = if !req.scope.source_ids.is_empty() {
                    let sid_ok = if let Some(ref set) = source_set {
                        set.contains(sid.as_str())
                    } else {
                        req.scope.source_ids.iter().any(|s| s == &sid)
                    };
                    if !sid_ok {
                        false
                    } else if r_scope == "project" {
                        req.scope
                            .workspace_id
                            .as_deref()
                            .is_some_and(|ws| !ws.is_empty() && r_ws.as_deref() == Some(ws))
                    } else if r_scope == "session" {
                        req.scope.session_id.as_deref().is_some_and(|sess| {
                            !sess.is_empty()
                                && r_sess.as_deref() == Some(sess)
                                && r_ws == req.scope.workspace_id
                        })
                    } else {
                        true
                    }
                } else if r_scope == "project" {
                    req.scope
                        .workspace_id
                        .as_deref()
                        .is_some_and(|ws| !ws.is_empty() && r_ws.as_deref() == Some(ws))
                } else if r_scope == "session" {
                    req.scope.session_id.as_deref().is_some_and(|sess| {
                        !sess.is_empty()
                            && r_sess.as_deref() == Some(sess)
                            && r_ws == req.scope.workspace_id
                    })
                } else {
                    true
                };

                if vis {
                    ids.push(id);
                    if ids.len() == limit {
                        return Ok(Some(QueryResult {
                            ids,
                            expansion: None,
                            index: None,
                        }));
                    }
                }
            }
            if fetched < sql_limit {
                return Ok(Some(QueryResult {
                    ids,
                    expansion: None,
                    index: None,
                }));
            }
            if sql_limit >= 65_536 {
                break;
            }
            sql_limit = sql_limit.saturating_mul(8);
        }
        Ok(None)
    }

    pub fn query(&self, mut req: QueryRequest) -> StoreResult<QueryResult> {
        if let Some(ref policy) = req.index {
            policy.validate()?;
        }
        let mut resolved_opt: Option<ResolvedScope> = None;
        if !req.scope.source_ids.is_empty()
            && self.has_attachments.load(AtomicOrdering::Acquire)
        {
            let resolved = self.resolve_effective_scope(&req.revision, req.scope.clone())?;
            req.scope = resolved.scope.clone();
            if resolved.has_restrictions {
                resolved_opt = Some(resolved);
            }
        }
        if req.index.as_ref().is_some_and(|p| p.enabled()) {
            return self.query_indexed(req, resolved_opt.as_ref());
        }
        let (rev, hash) = {
            let conn = self.read_conn()?;
            let pair = resolve_revision(&conn, &req.revision)?;
            if resolved_opt.is_none() {
                if let Some(fast_res) = self.try_cold_direct_bm25_query(&conn, pair.0, &req)? {
                    return Ok(fast_res);
                }
            }
            pair
        };
        let all = self.load_query_records(rev, &hash)?;
        let selection = self.select_records(rev, &all, &hash, &req, resolved_opt.as_ref(), "");
        let (result, _) =
            self.rank_selection_cosines(&hash, &req, &selection, "", false)?;
        Ok(result)
    }

    pub fn links(
        &self,
        revision_hash: &str,
        scope: Scope,
        ids: &[String],
    ) -> StoreResult<HashMap<String, Vec<Link>>> {
        let (rev, hash) = {
            let conn = self.read_conn()?;
            resolve_revision(&conn, revision_hash)?
        };
        let generation = self.derived_generation()?;
        let all = self.load_query_records(rev, &hash)?;
        let policy = IndexPolicy {
            version: 1,
            relations: true,
            ..Default::default()
        };
        let req = QueryRequest {
            revision: hash.clone(),
            input: JsonMap::new(),
            scope,
            embedding: None,
            index: Some(policy),
            candidate_limit: 0,
        };
        let (index, _) = self.derived_cached(rev, &hash, &all, &req, None, &generation)?;
        let mut out: HashMap<String, Vec<Link>> = HashMap::with_capacity(ids.len());
        for id in ids {
            if out.contains_key(id) {
                continue;
            }
            let l1 = index.links.get(id).map(|v| v.as_slice()).unwrap_or(&[]);
            let l2 = index
                .replacements
                .get(id)
                .map(|v| v.as_slice())
                .unwrap_or(&[]);
            if l1.is_empty() && l2.is_empty() {
                continue;
            }
            let mut links = Vec::with_capacity(l1.len() + l2.len());
            for link in l1.iter().chain(l2.iter()) {
                links.push(Link {
                    id: link.id.clone(),
                    version: link.version,
                    link_type: link.link_type.clone(),
                    weight: link.weight,
                    authoritative: false,
                });
            }
            out.insert(id.clone(), links);
        }
        Ok(out)
    }

    pub fn adjacent(
        &self,
        revision_hash: &str,
        scope: Scope,
        ids: &[String],
        window: usize,
    ) -> StoreResult<HashMap<String, Vec<Nearby>>> {
        if window < 1 {
            return Err(StoreError::other("adjacent window must be at least 1"));
        }
        let (rev, hash) = {
            let conn = self.read_conn()?;
            resolve_revision(&conn, revision_hash)?
        };
        let cache_key = build_session_scope_cache_key(&hash, &scope);
        let index = self.index_state.session_cache.get(&cache_key, || {
            self.build_sessions(rev, &hash, &scope)
        })?;

        let mut out: HashMap<String, Vec<Nearby>> = HashMap::with_capacity(ids.len());
        for id in ids {
            if out.contains_key(id) {
                continue;
            }
            let Some((session, at)) = index.lookup_doc(id) else {
                continue;
            };
            let list_len = index.session_len(session);
            if list_len == 0 {
                continue;
            }
            let mut near = Vec::with_capacity((window * 2).min(list_len));
            for distance in 1..=window {
                if at >= distance {
                    near.push(Nearby {
                        id: index.session_at(session, at - distance).to_string(),
                        offset: -(distance as i32),
                    });
                }
                if at + distance < list_len {
                    near.push(Nearby {
                        id: index.session_at(session, at + distance).to_string(),
                        offset: distance as i32,
                    });
                }
            }
            if !near.is_empty() {
                out.insert(id.clone(), near);
            }
        }
        Ok(out)
    }

    fn build_sessions(
        &self,
        rev: i64,
        hash: &str,
        scope: &Scope,
    ) -> StoreResult<Arc<Sessions>> {
        self.index_state
            .session_builds
            .fetch_add(1, AtomicOrdering::Relaxed);

        let scope_only_key = build_session_only_scope_key(scope);
        if let Some((prev_rev, prev_sessions)) =
            self.index_state.session_cache.latest_for_scope(&scope_only_key)
        {
            if prev_rev < rev {
                if let Some(deltas) = self.live_corpus_deltas_between(prev_rev, rev, hash) {
                    if let Some(advanced) = prev_sessions.try_append_deltas(&deltas, scope) {
                        let arc_adv = Arc::new(advanced);
                        self.index_state.session_cache.record_latest_for_scope(
                            scope_only_key,
                            rev,
                            Arc::clone(&arc_adv),
                        );
                        return Ok(arc_adv);
                    }
                }
            }
        }

        let all = self.load_query_records(rev, hash)?;
        let source_set: Option<HashSet<&str>> = if scope.source_ids.len() > 4 {
            Some(scope.source_ids.iter().map(|s| s.as_str()).collect())
        } else {
            None
        };
        let mut eligible: Vec<&QueryDoc> = Vec::with_capacity(all.len());
        let mut wanted: HashSet<&str> = HashSet::new();
        let mut all_preextracted = true;
        for r in all.iter() {
            if r.state != "active"
                || matches!(
                    r.kind.as_str(),
                    "memory-document" | "memory-index" | "memory-source"
                )
                || !visible_with_source_set(r, scope, source_set.as_ref())
            {
                continue;
            }
            if !r.has_preextracted_meta() {
                all_preextracted = false;
            }
            eligible.push(r);
        }

        let mut base = SessionsBase {
            key: HashMap::with_capacity(eligible.len()),
            sessions: HashMap::new(),
            position: HashMap::with_capacity(eligible.len()),
        };
        if eligible.is_empty() {
            let arc_empty = Arc::new(Sessions {
                base: Arc::new(base),
                delta_docs: HashMap::new(),
                delta_tails: HashMap::new(),
            });
            if self.index_state.live_corpus.lock().rev == rev {
                self.index_state.session_cache.record_latest_for_scope(
                    scope_only_key,
                    rev,
                    Arc::clone(&arc_empty),
                );
            }
            return Ok(arc_empty);
        }

        if all_preextracted {
            for r in eligible {
                if let Some(session_key_str) = r.session_key() {
                    let sk = session_key_str.to_string();
                    let list = base.sessions.entry(sk.clone()).or_default();
                    let pos = list.len();
                    list.push(r.id.clone());
                    base.position.insert(r.id.clone(), pos);
                    base.key.insert(r.id.clone(), sk);
                }
            }
        } else {
            wanted.reserve(eligible.len());
            for r in &eligible {
                wanted.insert(r.id.as_str());
            }
            let mut written: HashMap<String, (String, String, String)> =
                HashMap::with_capacity(eligible.len());
            {
                let conn = self.read_conn()?;
                let mut stmt = conn.prepare_cached(
                    "SELECT id,
                            CASE json_type(record_json,'$.data.session') WHEN 'text' THEN json_extract(record_json,'$.data.session') ELSE '' END,
                            CASE json_type(record_json,'$.data.documentID') WHEN 'text' THEN json_extract(record_json,'$.data.documentID') ELSE '' END,
                            CASE json_type(record_json,'$.data.eventAt') WHEN 'text' THEN json_extract(record_json,'$.data.eventAt') ELSE '' END
                     FROM record_versions
                     WHERE rev_from<=?1 AND (rev_to IS NULL OR rev_to>?1)
                       AND state='active'
                       AND kind NOT IN ('memory-document','memory-index','memory-source')",
                )?;
                let mut rows = stmt.query(params![rev])?;
                while let Some(row) = rows.next()? {
                    let id: String = row.get(0)?;
                    let sess: String = row.get(1)?;
                    let doc: String = row.get(2)?;
                    let ev: String = row.get(3)?;
                    if wanted.contains(id.as_str()) {
                        written.insert(id, (sess, doc, ev));
                    }
                }
            }

            for r in eligible {
                let (sess, doc, ev) = written
                    .get(&r.id)
                    .map(|(a, b, c)| (a.as_str(), b.as_str(), c.as_str()))
                    .unwrap_or(("", "", ""));
                if let Some(session_key) = session_of(r, sess, doc, ev) {
                    let list = base.sessions.entry(session_key.clone()).or_default();
                    let pos = list.len();
                    list.push(r.id.clone());
                    base.position.insert(r.id.clone(), pos);
                    base.key.insert(r.id.clone(), session_key);
                }
            }
        }

        let built = Arc::new(Sessions {
            base: Arc::new(base),
            delta_docs: HashMap::new(),
            delta_tails: HashMap::new(),
        });
        if self.index_state.live_corpus.lock().rev == rev {
            self.index_state.session_cache.record_latest_for_scope(
                scope_only_key,
                rev,
                Arc::clone(&built),
            );
        }
        Ok(built)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::open_unified;
    use crate::types::{PutRequest, Upsert};
    use serde_json::json;
    use std::path::Path;

    fn indexed_record(id: &str, text: &str, data: JsonValue) -> Upsert {
        let raw = json!({
            "id": id,
            "kind": "note",
            "scope": "global",
            "state": "active",
            "version": 1,
            "title": id,
            "content": text,
            "data": data,
            "createdAt": "2026-10-19T00:00:00Z"
        });
        Upsert {
            record_json: raw.to_string(),
            search_text: text.to_string(),
            vector_text: text.to_string(),
        }
    }

    fn write_derived_overlay_for_test(
        store: &Store,
        source: &str,
        items: &[(String, DerivedMetadata)],
    ) {
        let conn = store.write_db().lock();
        conn.execute("DELETE FROM derived_metadata WHERE source=?1", params![source])
            .unwrap();
        for (id, meta) in items {
            let raw = serde_json::to_string(meta).unwrap();
            conn.execute(
                "INSERT INTO derived_metadata(source, id, version, meta) VALUES(?1,?2,?3,?4)",
                params![source, id, meta.version, raw],
            )
            .unwrap();
        }
        conn.execute(
            "INSERT INTO meta VALUES('derived','1') ON CONFLICT(key) DO UPDATE SET value=CAST(value AS INTEGER)+1",
            [],
        )
        .unwrap();
    }

    #[test]
    fn test_smart_recall_rrf_traversal_recency_supersedes_and_links() {
        let dir = std::env::temp_dir().join(format!("hz-qidx-test-{}", uuid::Uuid::new_v4()));
        let store = open_unified(&dir, false).expect("open");

        store
            .put(PutRequest {
                upsert: vec![
                    indexed_record(
                        "anchor",
                        "Why did the outage happen at Athena",
                        json!({"links": [
                            {"id": "cause", "version": 1, "type": "causal", "weight": 1.0},
                            {"id": "athena-team", "version": 1, "type": "entity", "weight": 0.8},
                            {"id": "followup", "version": 1, "type": "temporal", "weight": 0.6}
                        ]}),
                    ),
                    indexed_record(
                        "cause",
                        "Disk filled completely on the primary",
                        json!({"links": [{"id": "root", "version": 1, "type": "causal", "weight": 0.9}]}),
                    ),
                    indexed_record("root", "A log rotation job was disabled", JsonValue::Null),
                    indexed_record(
                        "athena-team",
                        "The Athena team owns the cluster",
                        json!({"entities": ["Athena"]}),
                    ),
                    indexed_record(
                        "followup",
                        "Postmortem meeting next week",
                        json!({"eventAt": "2020-03-05"}),
                    ),
                    indexed_record("old", "alpha endpoint", JsonValue::Null),
                    indexed_record(
                        "new",
                        "beta endpoint",
                        json!({"mnemonSupersedes": {"id": "old", "version": 1}}),
                    ),
                ],
                ..Default::default()
            })
            .expect("put");

        write_derived_overlay_for_test(
            &store,
            "consolidation",
            &[(
                "root".to_string(),
                DerivedMetadata {
                    version: 1,
                    entities: vec!["LogRotate".to_string()],
                    ..Default::default()
                },
            )],
        );

        // Traversal reaches 2-hop "root" while relations stops at 1-hop "cause".
        let mut in_map = JsonMap::new();
        in_map.insert("query".into(), json!("Why outage Athena"));
        in_map.insert("match".into(), json!("words"));

        let rel_res = store
            .query(QueryRequest {
                input: in_map.clone(),
                index: Some(IndexPolicy {
                    version: 1,
                    relations: true,
                    ..Default::default()
                }),
                ..Default::default()
            })
            .expect("relations");
        assert!(rel_res.ids.contains(&"cause".to_string()));
        assert!(!rel_res.ids.contains(&"root".to_string()));

        let trav_res = store
            .query(QueryRequest {
                input: in_map,
                index: Some(IndexPolicy {
                    version: 1,
                    traversal: true,
                    ..Default::default()
                }),
                ..Default::default()
            })
            .expect("traversal");
        assert!(trav_res.ids.contains(&"cause".to_string()));
        assert!(trav_res.ids.contains(&"root".to_string()));
        let idx_info = trav_res.index.expect("index info");
        assert!(*idx_info.routes.get("traversal+").unwrap() > 0);

        // Derived overlay entity lookup:
        let mut ent_in = JsonMap::new();
        ent_in.insert("query".into(), json!("LogRotate"));
        ent_in.insert("match".into(), json!("words"));
        let ent_res = store
            .query(QueryRequest {
                input: ent_in,
                index: Some(IndexPolicy {
                    version: 1,
                    entities: true,
                    ..Default::default()
                }),
                ..Default::default()
            })
            .expect("derived entity");
        assert_eq!(ent_res.ids, vec!["root"]);

        // Supersedes promotes "new" above "old":
        let mut sup_in = JsonMap::new();
        sup_in.insert("query".into(), json!("alpha"));
        sup_in.insert("match".into(), json!("words"));
        let sup_res = store
            .query(QueryRequest {
                input: sup_in,
                index: Some(IndexPolicy {
                    version: 1,
                    supersedes: true,
                    ..Default::default()
                }),
                ..Default::default()
            })
            .expect("supersedes");
        assert_eq!(sup_res.ids[0], "new");

        // Links returns mutual entity/supersedes links:
        let links = store
            .links(
                "",
                Scope::default(),
                &["anchor".into(), "athena-team".into(), "old".into(), "new".into()],
            )
            .expect("links");
        assert_eq!(links["anchor"].len(), 3);
        assert_eq!(links["athena-team"][0].id, "anchor");
        assert_eq!(links["old"][0].id, "new");
        assert_eq!(links["new"][0].id, "old");

        let _ = store.close();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_adjacent_session_neighbors_and_panic_safe_cache() {
        let dir = std::env::temp_dir().join(format!("hz-adj-test-{}", uuid::Uuid::new_v4()));
        let store = open_unified(&dir, false).expect("open");

        store
            .put(PutRequest {
                upsert: vec![
                    indexed_record("z1", "z1", json!({"eventAt": "2023-05-08T13:56:00Z"})),
                    indexed_record("b1", "b1", json!({"eventAt": "2023-05-09T10:00:00Z"})),
                    indexed_record("m2", "m2", json!({"eventAt": "2023-05-08T14:10:00Z"})),
                    indexed_record(
                        "doc-0",
                        "doc-0",
                        json!({"eventAt": "2023-05-08T18:00:00Z", "documentID": "doc"}),
                    ),
                    indexed_record("a3", "a3", json!({"eventAt": "2023-05-08T23:59:00Z"})),
                    indexed_record("b2", "b2", json!({"eventAt": "2023-05-09T11:00:00Z"})),
                    indexed_record(
                        "doc-1",
                        "doc-1",
                        json!({"eventAt": "2023-05-08T18:00:00Z", "documentID": "doc"}),
                    ),
                    indexed_record("tz", "tz", json!({"eventAt": "2023-05-08T23:30:00-02:00"})),
                ],
                ..Default::default()
            })
            .expect("put");

        assert!(store.adjacent("", Scope::default(), &["a3".into()], 0).is_err());

        let wide = store
            .adjacent(
                "",
                Scope::default(),
                &["a3".into(), "z1".into(), "tz".into(), "doc-0".into()],
                2,
            )
            .expect("adjacent");
        assert_eq!(
            wide["a3"],
            vec![
                Nearby { id: "m2".into(), offset: -1 },
                Nearby { id: "tz".into(), offset: 1 },
                Nearby { id: "z1".into(), offset: -2 },
            ]
        );
        assert_eq!(
            wide["doc-0"],
            vec![Nearby { id: "doc-1".into(), offset: 1 }]
        );

        let builds_before = store.index_state.session_builds.load(AtomicOrdering::Relaxed);
        let _ = store
            .adjacent("", Scope::default(), &["a3".into()], 1)
            .expect("cached adjacent");
        assert_eq!(
            store.index_state.session_builds.load(AtomicOrdering::Relaxed),
            builds_before
        );

        // Panic recovery on SessionCache:
        let sc = SessionCache::default();
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = sc.get("k", || panic!("boom"));
        }));
        let ok_res = sc.get("k", || Ok(Arc::new(Sessions::default()))).expect("recovered");
        assert!(ok_res.base.key.is_empty());

        let _ = store.close();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_traversal_budgets_rerank_weights_causal_order_and_recency() {
        // 1. Anchor score normalization & order independence (A=2 -> 1.0, B=1 -> 0.5, WHY causal=0.7/hop)
        let mut links: HashMap<String, Vec<Link>> = HashMap::new();
        let edge = |id: &str, kind: &str, weight: f64| Link {
            id: id.to_string(),
            version: 1,
            link_type: kind.to_string(),
            weight,
            authoritative: false,
        };
        links.insert("A".into(), vec![edge("B", "causal", 1.0)]);
        links.insert("B".into(), vec![edge("n1", "causal", 1.0)]);
        for i in 1..5 {
            links.insert(
                format!("n{i}"),
                vec![edge(&format!("n{}", i + 1), "causal", 1.0)],
            );
        }
        let di = DerivedIndex {
            links,
            ..Default::default()
        };
        let b1 = di.traverse(
            &[
                Scored { id: "A".into(), score: 2.0 },
                Scored { id: "B".into(), score: 1.0 },
            ],
            Intent::Why,
            None,
        );
        let b2 = di.traverse(
            &[
                Scored { id: "B".into(), score: 1.0 },
                Scored { id: "A".into(), score: 2.0 },
            ],
            Intent::Why,
            None,
        );
        for (id, want) in [
            ("A", 1.0),
            ("B", 1.7),
            ("n1", 2.4),
            ("n2", 3.1),
            ("n3", 3.8),
            ("n4", 4.5),
            ("n5", 4.0),
        ] {
            assert!((b1[id] - want).abs() < 1e-9);
            assert!((b2[id] - want).abs() < 1e-9);
        }

        // 2. Rerank weights with & without vectors:
        let cands = HashMap::from([
            (
                "kw".to_string(),
                RecallSignals {
                    keyword: 1.0,
                    graph: 1.0,
                    ..Default::default()
                },
            ),
            (
                "ent".to_string(),
                RecallSignals {
                    entity: 1.0,
                    graph: 1.0,
                    ..Default::default()
                },
            ),
            (
                "sim".to_string(),
                RecallSignals {
                    similarity: 1.0,
                    graph: 1.0,
                    ..Default::default()
                },
            ),
            (
                "gr".to_string(),
                RecallSignals {
                    graph: 2.0,
                    ..Default::default()
                },
            ),
        ]);
        assert_eq!(rerank_recall(&cands, true), vec!["sim", "kw", "gr", "ent"]);
        assert_eq!(rerank_recall(&cands, false), vec!["kw", "gr", "ent", "sim"]);

        // 3. Causal topological order with cycle preservation:
        let di_causal = DerivedIndex {
            links: HashMap::from([
                ("y".into(), vec![edge("x", "causal", 1.0), edge("z", "temporal", 1.0)]),
                ("p".into(), vec![edge("q", "causal", 1.0)]),
                ("q".into(), vec![edge("p", "causal", 1.0)]),
            ]),
            ..Default::default()
        };
        assert_eq!(
            di_causal.causal_order(vec!["x".into(), "z".into(), "y".into()]),
            vec!["z", "y", "x"]
        );
        assert_eq!(
            di_causal.causal_order(vec!["q".into(), "p".into(), "r".into()]),
            vec!["r", "q", "p"]
        );

        // 4. Recency route + traversal seeding:
        let dir = std::env::temp_dir().join(format!("hz-rec-test-{}", uuid::Uuid::new_v4()));
        let store = open_unified(&dir, false).expect("open");
        let mut upserts = Vec::new();
        for i in 0..21 {
            upserts.push(indexed_record(
                &format!("r{i:02}"),
                &format!("plain note {i}"),
                json!({"eventAt": format!("2020-01-{:02}T00:00:00Z", i + 1)}),
            ));
        }
        upserts.push(indexed_record(
            "fresh",
            "plain fresh note",
            json!({
                "eventAt": "2030-01-01",
                "links": [{"id": "stale", "version": 1, "type": "causal", "weight": 1.0}]
            }),
        ));
        upserts.push(indexed_record(
            "stale",
            "plain stale note",
            json!({"eventAt": "2000-01-01"}),
        ));
        store
            .put(PutRequest {
                upsert: upserts,
                ..Default::default()
            })
            .expect("put");

        let mut q_in = JsonMap::new();
        q_in.insert("query".into(), json!("zzz"));
        q_in.insert("match".into(), json!("words"));
        let got_rec = store
            .query(QueryRequest {
                input: q_in.clone(),
                index: Some(IndexPolicy {
                    version: 1,
                    recency: true,
                    ..Default::default()
                }),
                ..Default::default()
            })
            .expect("recency");
        assert_eq!(got_rec.ids[0], "fresh");
        assert!(!got_rec.ids.contains(&"stale".to_string()));
        assert_eq!(got_rec.index.unwrap().routes["recency"], 20);

        let got_seed = store
            .query(QueryRequest {
                input: q_in,
                index: Some(IndexPolicy {
                    version: 1,
                    recency: true,
                    traversal: true,
                    ..Default::default()
                }),
                ..Default::default()
            })
            .expect("recency + traversal");
        assert!(got_seed.ids.contains(&"stale".to_string()));
        let info = got_seed.index.unwrap();
        assert_eq!(info.routes["traversal"], 21);
        assert_eq!(info.routes["traversal+"], 1);

        let _ = store.close();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_go_golden_fixtures_if_present() {
        let testdata = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata");
        let golden_path = testdata.join("golden.json");
        let rounding_path = testdata.join("bm25-rounding.json");
        if !golden_path.exists() || !rounding_path.exists() {
            return;
        }

        // 1. Verify bm25-rounding.json 1:1
        let raw_round = std::fs::read_to_string(&rounding_path).unwrap();
        let round_val: JsonValue = serde_json::from_str(&raw_round).unwrap();
        let r_query = round_val["query"].as_str().unwrap();
        let r_docs: Vec<QueryDoc> = round_val["documents"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| {
                QueryDoc::new(InternalRecord {
                    id: d["id"].as_str().unwrap().to_string(),
                    search_text: d["text"].as_str().unwrap().to_string(),
                    ..Default::default()
                })
            })
            .collect();
        let r_expected: Vec<String> = serde_json::from_value(round_val["expected"].clone()).unwrap();
        let got_round = LexicalIndex::new_from_docs(&r_docs).search(&lower_text(r_query));
        assert_eq!(got_round, r_expected, "bm25-rounding.json mismatch");

        // 2. Verify golden.json (js_log, tokens, RRF fusion, revision digest, and non-embedding queries across all 4 backends)
        let raw_golden = std::fs::read_to_string(&golden_path).unwrap();
        let g: JsonValue = serde_json::from_str(&raw_golden).unwrap();

        for lc in g["logCases"].as_array().unwrap() {
            let in_bits = u64::from_str_radix(lc["inputBits"].as_str().unwrap(), 16).unwrap();
            let exp_bits = u64::from_str_radix(lc["expectedBits"].as_str().unwrap(), 16).unwrap();
            let got_bits = crate::jslog::js_log(f64::from_bits(in_bits)).to_bits();
            assert_eq!(got_bits, exp_bits, "js_log golden mismatch");
        }
        for tc in g["tokens"].as_array().unwrap() {
            let text = tc["text"].as_str().unwrap();
            let exp: Vec<String> = serde_json::from_value(tc["expected"].clone()).unwrap();
            assert_eq!(crate::lexical::tokens(text), exp, "tokens golden mismatch");
        }
        let rankings: Vec<Vec<String>> =
            serde_json::from_value(g["fusion"]["rankings"].clone()).unwrap();
        let exp_fusion: Vec<String> =
            serde_json::from_value(g["fusion"]["expected"].clone()).unwrap();
        assert_eq!(fuse(&rankings), exp_fusion, "RRF fusion golden mismatch");

        let dir = std::env::temp_dir().join(format!("hz-golden-test-{}", uuid::Uuid::new_v4()));
        let store = open_unified(&dir, false).unwrap();
        let upserts: Vec<Upsert> = serde_json::from_value(g["upsert"].clone()).unwrap();
        let rev = store
            .put(PutRequest {
                upsert: upserts,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(rev, g["revision"].as_str().unwrap(), "revision hash mismatch");

        let vectors_map: HashMap<String, Vec<f64>> =
            serde_json::from_value(g["vectors"].clone()).unwrap();
        let (emb_url, stop_emb, join_emb) = spawn_http_embed_fn(move |inputs| {
            inputs
                .iter()
                .map(|t| {
                    let clean = t
                        .strip_prefix("search_document: ")
                        .or_else(|| t.strip_prefix("search_query: "))
                        .unwrap_or(t);
                    vectors_map[clean].clone()
                })
                .collect()
        });
        let emb_cfg = EmbeddingConfig {
            url: emb_url.clone(),
            model: "golden".to_string(),
            query_prefix: "search_query: ".to_string(),
            document_prefix: "search_document: ".to_string(),
        };

        // Run ALL queries (including hybrid!) across cli, cached, fts, and fts-cached!
        for backend in ["cli", "cached", "fts", "fts-cached"] {
            let mut rt_opt = None;
            if backend == "cached" {
                rt_opt = Some(store.start_runtime().unwrap());
            } else if backend == "fts" {
                store.build_lexical().unwrap();
            } else if backend == "fts-cached" {
                let rt = store.start_runtime().unwrap();
                store.catch_up_lexical().unwrap();
                rt_opt = Some(rt);
            }
            for (i, q_tc) in g["queries"].as_array().unwrap().iter().enumerate() {
                let input: JsonMap<String, JsonValue> =
                    serde_json::from_value(q_tc["input"].clone()).unwrap();
                let scope: Scope = serde_json::from_value(q_tc["scope"].clone()).unwrap_or_default();
                let want_ids: Vec<String> = serde_json::from_value(q_tc["ids"].clone()).unwrap();
                let want_exp: Option<Vec<String>> =
                    serde_json::from_value(q_tc.get("expansion").cloned().unwrap_or(JsonValue::Null))
                        .unwrap();
                let got = store
                    .query(QueryRequest {
                        revision: rev.clone(),
                        input,
                        scope,
                        embedding: Some(emb_cfg.clone()),
                        ..Default::default()
                    })
                    .unwrap();
                assert_eq!(got.ids, want_ids, "golden query {i} ({backend}) ids mismatch");
                assert_eq!(
                    got.expansion, want_exp,
                    "golden query {i} ({backend}) expansion mismatch"
                );
            }
            if let Some(rt) = rt_opt {
                rt.stop();
            }
        }

        stop_emb.store(true, std::sync::atomic::Ordering::Release);
        let _ = std::net::TcpStream::connect(emb_url.trim_start_matches("http://"));
        let _ = join_emb.join();
        let _ = store.close();
        let _ = std::fs::remove_dir_all(&dir);

        // 3. Verify all 368 responses of index-routes.golden (stateless, runtime cold, runtime warm)!
        let routes_golden_path = testdata.join("index-routes.golden");
        if routes_golden_path.exists() {
            verify_index_routes_golden(&routes_golden_path);
        }
    }

    fn spawn_http_embed_fn(
        compute: impl Fn(&[String]) -> Vec<Vec<f64>> + Send + 'static,
    ) -> (
        String,
        Arc<std::sync::atomic::AtomicBool>,
        std::thread::JoinHandle<()>,
    ) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_c = Arc::clone(&stop);
        let handle = std::thread::spawn(move || {
            while !stop_c.load(std::sync::atomic::Ordering::Acquire) {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                if stop_c.load(std::sync::atomic::Ordering::Acquire) {
                    break;
                }
                let mut req_buf = Vec::new();
                let mut header_end = None;
                let mut tmp = [0u8; 4096];
                loop {
                    let Ok(n) = stream.read(&mut tmp) else {
                        break;
                    };
                    if n == 0 {
                        break;
                    }
                    req_buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                        }
                    }
                    if let Some(he) = header_end {
                        let headers = String::from_utf8_lossy(&req_buf[..he]);
                        let content_len = headers
                            .lines()
                            .find_map(|l| {
                                l.to_ascii_lowercase()
                                    .strip_prefix("content-length:")
                                    .and_then(|v| v.trim().parse::<usize>().ok())
                            })
                            .unwrap_or(0);
                        if req_buf.len() >= he + content_len {
                            let parsed: JsonValue =
                                serde_json::from_slice(&req_buf[he..he + content_len]).unwrap();
                            let inputs: Vec<String> = parsed["input"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .map(|v| v.as_str().unwrap().to_string())
                                .collect();
                            let embs = compute(&inputs);
                            let reply = json!({ "embeddings": embs }).to_string();
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                reply.len(),
                                reply
                            );
                            let _ = stream.write_all(resp.as_bytes());
                            break;
                        }
                    }
                }
            }
        });
        (format!("http://{addr}"), stop, handle)
    }

    fn verify_index_routes_golden(golden_file: &Path) {
        let raw_lines = std::fs::read_to_string(golden_file).unwrap();
        let expected_lines: Vec<&str> = raw_lines.trim_end_matches('\n').split('\n').collect();

        let (url, stop, join) = spawn_http_embed_fn(|inputs| {
            inputs
                .iter()
                .map(|text| {
                    let mut v = vec![0.0f64; 27];
                    v[26] = 1.0;
                    for c in text.to_lowercase().chars() {
                        if c.is_ascii_lowercase() {
                            v[(c as u8 - b'a') as usize] += 1.0;
                        } else if c.is_alphabetic() {
                            v[26] += 1.0;
                        }
                    }
                    v
                })
                .collect()
        });
        let cfg = EmbeddingConfig {
            url: url.clone(),
            model: "letters".to_string(),
            ..Default::default()
        };

        let dated = |mut u: Upsert, date: &str| -> Upsert {
            let mut v: JsonValue = serde_json::from_str(&u.record_json).unwrap();
            v.as_object_mut()
                .unwrap()
                .insert("date".to_string(), json!(date));
            u.record_json = serde_json::to_string(&v).unwrap();
            u
        };

        let mut upserts = vec![
            indexed_record(
                "anchor",
                "Why did the outage happen at Athena",
                json!({"links": [
                    {"id": "cause", "version": 1, "type": "causal", "weight": 1},
                    {"id": "athena-team", "version": 1, "type": "entity", "weight": 0.8},
                    {"id": "followup", "version": 1, "type": "temporal", "weight": 0.6},
                    {"id": "similar", "version": 1, "type": "semantic", "weight": 0.7}
                ]}),
            ),
            indexed_record(
                "cause",
                "Disk filled completely on the primary",
                json!({"links": [{"id": "root", "version": 1, "type": "causal", "weight": 0.9}]}),
            ),
            indexed_record("root", "A log rotation job was disabled", JsonValue::Null),
            indexed_record(
                "athena-team",
                "The Athena team owns the cluster",
                json!({"entities": ["Athena"]}),
            ),
            indexed_record(
                "followup",
                "Postmortem meeting next week",
                json!({"eventAt": "2020-03-05", "links": [{"id": "later", "version": 1, "type": "temporal", "weight": 1}]}),
            ),
            indexed_record(
                "later",
                "Retrospective notes were published",
                json!({"eventAt": "2020-03-09"}),
            ),
            indexed_record(
                "similar",
                "Another outage in staging",
                json!({"links": [{"id": "similar2", "version": 1, "type": "semantic", "weight": 0.5}]}),
            ),
            indexed_record("similar2", "Staging cluster restarted", JsonValue::Null),
            indexed_record("old", "alpha endpoint", JsonValue::Null),
            indexed_record(
                "new",
                "beta endpoint alpha",
                json!({"mnemonSupersedes": {"id": "old", "version": 1}}),
            ),
            indexed_record(
                "proposal",
                "gamma endpoint",
                json!({"links": [{"id": "old", "version": 1, "type": "supersedes", "weight": 1}]}),
            ),
            indexed_record(
                "dated",
                "release shipped",
                json!({"eventAt": "2020-03-02T23:30:00-02:00"}),
            ),
            dated(indexed_record("day", "release planning", JsonValue::Null), "2020-02-01"),
        ];
        for i in 0..25 {
            upserts.push(indexed_record(
                &format!("f{i:02}"),
                &format!("filler note {i} about weather"),
                json!({"eventAt": format!("2019-12-{:02}", i + 1)}),
            ));
        }

        let dir = std::env::temp_dir().join(format!("hz-routes-golden-{}", uuid::Uuid::new_v4()));
        let store = open_unified(&dir, false).unwrap();
        store
            .put(PutRequest {
                upsert: upserts,
                ..Default::default()
            })
            .unwrap();
        write_derived_overlay_for_test(
            &store,
            "consolidation",
            &[
                (
                    "similar2".to_string(),
                    DerivedMetadata {
                        version: 1,
                        links: vec![Link {
                            id: "root".into(),
                            version: 1,
                            link_type: "entity".into(),
                            weight: 0.5,
                            authoritative: false,
                        }],
                        ..Default::default()
                    },
                ),
                (
                    "f03".to_string(),
                    DerivedMetadata {
                        version: 1,
                        entities: vec!["Athena".into()],
                        ..Default::default()
                    },
                ),
            ],
        );

        let check_all = |mode: &str| {
            for (idx, line) in expected_lines.iter().enumerate() {
                let (req_json, rest) = line.split_once(" => ").unwrap();
                let resp_json = rest.strip_suffix(" <nil>").unwrap();
                let parsed_req: JsonValue = serde_json::from_str(req_json).unwrap();
                let input: JsonMap<String, JsonValue> =
                    serde_json::from_value(parsed_req["Input"].clone()).unwrap();
                let index: Option<IndexPolicy> =
                    serde_json::from_value(parsed_req["Index"].clone()).unwrap();
                let use_emb = parsed_req["Embedding"].as_bool().unwrap();
                let cand_lim = parsed_req["CandidateLimit"].as_u64().unwrap() as usize;

                let got = store
                    .query(QueryRequest {
                        revision: String::new(),
                        input,
                        scope: Scope::default(),
                        embedding: if use_emb { Some(cfg.clone()) } else { None },
                        index,
                        candidate_limit: cand_lim,
                    })
                    .unwrap();
                let want: QueryResult = serde_json::from_str(resp_json).unwrap();
                assert_eq!(got.ids, want.ids, "{mode} route golden line {} ids mismatch", idx + 1);
                if let (Some(gi), Some(wi)) = (&got.index, &want.index) {
                    assert_eq!(gi.policy, wi.policy, "{mode} line {} policy", idx + 1);
                    assert_eq!(gi.routes, wi.routes, "{mode} line {} routes", idx + 1);
                    assert_eq!(gi.indexed, wi.indexed, "{mode} line {} indexed", idx + 1);
                    assert_eq!(gi.truncated, wi.truncated, "{mode} line {} truncated", idx + 1);
                } else {
                    assert_eq!(got.index, want.index);
                }
            }
        };

        check_all("stateless");
        let rt = store.start_runtime().unwrap();
        check_all("runtime-cold");
        check_all("runtime-warm");
        rt.stop();

        stop.store(true, std::sync::atomic::Ordering::Release);
        let _ = std::net::TcpStream::connect(url.trim_start_matches("http://"));
        let _ = join.join();
        let _ = store.close();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_derived_cache_keeps_one_entry_per_generation() {
        let dir = std::env::temp_dir().join(format!("hz-dcache-{}", uuid::Uuid::new_v4()));
        let store = open_unified(&dir, false).expect("open");
        let cache = store.enable_fresh_query_cache();

        store
            .put(PutRequest {
                upsert: vec![indexed_record("x", "x notes", JsonValue::Null)],
                ..Default::default()
            })
            .unwrap();
        let mut m1 = HashMap::new();
        m1.insert(
            "x".to_string(),
            DerivedMetadata {
                version: 1,
                entities: vec!["Pallas".to_string()],
                ..Default::default()
            },
        );
        store.replace_derived_metadata("consolidation", &m1).unwrap();
        let stale: String = {
            let conn = store.read_conn().unwrap();
            conn.query_row("SELECT value FROM meta WHERE key='derived'", [], |r| {
                r.get(0)
            })
            .unwrap()
        };

        let mut m2 = HashMap::new();
        m2.insert(
            "x".to_string(),
            DerivedMetadata {
                version: 1,
                entities: vec!["Hermes".to_string()],
                ..Default::default()
            },
        );
        store.replace_derived_metadata("consolidation", &m2).unwrap();

        let (rev, hash) = {
            let conn = store.read_conn().unwrap();
            resolve_revision(&conn, "").unwrap()
        };
        let all = store.load_query_records(rev, &hash).unwrap();

        let mut input = JsonMap::new();
        input.insert("query".to_string(), json!("x"));
        input.insert("match".to_string(), json!("words"));
        let req = QueryRequest {
            input,
            index: Some(IndexPolicy {
                version: 1,
                entities: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        for _ in 0..2 {
            let (idx, _) = store
                .derived_cached(rev, &hash, &all, &req, None, &stale)
                .unwrap();
            assert_ne!(idx.generation, stale);
        }
        {
            let st = cache.mu.lock();
            assert_eq!(st.derived_order.len(), 1);
            assert_eq!(st.derived.len(), 1);
            assert_eq!(st.derived_docs, 1);
        }

        // Eviction past 4 policies keeps max 4 entries and accurate doc count
        for pol in [
            IndexPolicy { version: 1, lexical: true, ..Default::default() },
            IndexPolicy { version: 1, relations: true, ..Default::default() },
            IndexPolicy { version: 1, temporal: true, ..Default::default() },
            IndexPolicy { version: 1, supersedes: true, ..Default::default() },
            IndexPolicy { version: 1, lexical: true, entities: true, ..Default::default() },
        ] {
            let mut r2 = req.clone();
            r2.index = Some(pol);
            store
                .derived_cached(rev, &hash, &all, &r2, None, &stale)
                .unwrap();
        }
        {
            let st = cache.mu.lock();
            assert_eq!(st.derived_order.len(), 4);
            assert_eq!(st.derived.len(), 4);
            assert_eq!(st.derived_docs, 4);
        }

        store.close().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
