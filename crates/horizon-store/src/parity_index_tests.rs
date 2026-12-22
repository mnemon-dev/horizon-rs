use crate::bm25::{is_han_rune, lexical_tokens, lower_text};
use crate::error::StoreError;
use crate::jslog::js_log;
use crate::lexical::{fuse, rank, tokens, LexicalIndex, Scored};
use crate::query_index::{
    candidates, DerivedIndex, QueryDoc, QuerySelection, SessionCache, Sessions, Similarities,
};
use crate::retrieval_nlp::{extract_entities, extract_entities_indexed, tokenize};
use crate::schema::{open, open_unified, resolve_revision, InternalRecord, Store};
use crate::types::{
    go_strings_to_lower, DerivedMetadata, EmbeddingConfig, GetRequest, IndexPolicy, Intent, Link,
    Nearby, PutRequest, QueryRequest, QueryResult, Scope, Upsert,
};
use rusqlite::params;
use serde_json::{json, Map as JsonMap, Value as JsonValue};
use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Barrier, mpsc};
use std::time::Duration;

// =============================== Test Fixtures & Helpers ===============================

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("hz-parity-ix-{tag}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn open_test_store(tag: &str) -> (Store, TempDirGuard) {
    let dir = TempDirGuard::new(tag);
    let store = open(dir.path(), false).expect("open store");
    (store, dir)
}

fn open_test_unified_store(tag: &str) -> (Store, TempDirGuard) {
    let dir = TempDirGuard::new(tag);
    let store = open_unified(dir.path(), false).expect("open unified store");
    (store, dir)
}

/// Exact 1:1 port of Go `store_test.go` `sample(id, content)`.
fn sample(id: &str, content: &str) -> Upsert {
    let content_json = serde_json::to_string(content).expect("json string");
    let raw = format!(
        r#"{{"id":"{id}","kind":"progress","title":"Title","content":{content_json},"scope":"global","state":"active","data":{{"status":null}},"createdAt":"2026-10-18T00:00:00.000Z"}}"#
    );
    Upsert {
        record_json: raw,
        search_text: format!("Title\n{content}\n{{\"status\":null}}"),
        vector_text: content.to_string(),
    }
}

/// Exact 1:1 port of Go `index_test.go` `indexedRecord(id, text, data)`.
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

/// Exact 1:1 port of Go `neighbors_test.go` `placed(record, scope, workspace, session)`.
fn placed(mut record: Upsert, scope: &str, workspace: &str, session: &str) -> Upsert {
    let mut val: JsonValue = serde_json::from_str(&record.record_json).expect("valid record json");
    let obj = val.as_object_mut().expect("object");
    obj.insert("scope".to_string(), json!(scope));
    if !workspace.is_empty() {
        obj.insert("workspaceId".to_string(), json!(workspace));
    }
    if !session.is_empty() {
        obj.insert("sessionId".to_string(), json!(session));
    }
    record.record_json = serde_json::to_string(&val).expect("serialize");
    record
}

fn dated_upsert(mut record: Upsert, date: &str) -> Upsert {
    let mut val: JsonValue = serde_json::from_str(&record.record_json).expect("valid record json");
    val.as_object_mut()
        .expect("object")
        .insert("date".to_string(), json!(date));
    record.record_json = serde_json::to_string(&val).expect("serialize");
    record
}

fn neighbor_link(id: &str, kind: &str, weight: f64) -> JsonValue {
    json!({"id": id, "version": 1, "type": kind, "weight": weight})
}

fn edge(id: &str, kind: &str, weight: f64) -> Link {
    Link {
        id: id.to_string(),
        version: 1,
        link_type: kind.to_string(),
        weight,
        authoritative: false,
    }
}

fn index_request(query: &str, policy: Option<IndexPolicy>) -> QueryRequest {
    let mut input = JsonMap::new();
    input.insert("query".to_string(), json!(query));
    input.insert("match".to_string(), json!("words"));
    QueryRequest {
        input,
        index: policy,
        ..Default::default()
    }
}

struct MockHttpEmbedServer {
    url: String,
    addr: String,
    stop: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl MockHttpEmbedServer {
    fn spawn(
        handler: impl Fn(&str, &str, &JsonValue) -> Result<Vec<Vec<f64>>, String> + Send + 'static,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock embed server");
        let local_addr = listener.local_addr().expect("local_addr");
        let addr_str = local_addr.to_string();
        let url = format!("http://{addr_str}");
        let stop = Arc::new(AtomicBool::new(false));
        let stop_worker = Arc::clone(&stop);

        let join = std::thread::spawn(move || {
            while !stop_worker.load(AtomicOrdering::Acquire) {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                if stop_worker.load(AtomicOrdering::Acquire) {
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
                        let first_line = headers.lines().next().unwrap_or("");
                        let mut parts = first_line.split_whitespace();
                        let method = parts.next().unwrap_or("");
                        let path = parts.next().unwrap_or("");
                        let content_len = headers
                            .lines()
                            .find_map(|line| {
                                line.to_ascii_lowercase()
                                    .strip_prefix("content-length:")
                                    .and_then(|v| v.trim().parse::<usize>().ok())
                            })
                            .unwrap_or(0);
                        if req_buf.len() >= he + content_len {
                            let parsed: JsonValue =
                                serde_json::from_slice(&req_buf[he..he + content_len])
                                    .unwrap_or(JsonValue::Null);
                            match handler(method, path, &parsed) {
                                Ok(embeddings) => {
                                    let reply = json!({ "embeddings": embeddings }).to_string();
                                    let resp = format!(
                                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                        reply.len(),
                                        reply
                                    );
                                    let _ = stream.write_all(resp.as_bytes());
                                }
                                Err(msg) => {
                                    let reply = json!({ "error": msg }).to_string();
                                    let resp = format!(
                                        "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                        reply.len(),
                                        reply
                                    );
                                    let _ = stream.write_all(resp.as_bytes());
                                }
                            }
                            break;
                        }
                    }
                }
            }
        });

        Self {
            url,
            addr: addr_str,
            stop,
            join: Some(join),
        }
    }
}

impl Drop for MockHttpEmbedServer {
    fn drop(&mut self) {
        self.stop.store(true, AtomicOrdering::Release);
        let _ = TcpStream::connect(&self.addr);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

fn letter_embedding_vector(text: &str) -> Vec<f64> {
    let mut v = vec![0.0f64; 27];
    v[26] = 1.0;
    for c in go_strings_to_lower(text).chars() {
        if c.is_ascii_lowercase() {
            v[(c as u8 - b'a') as usize] += 1.0;
        } else if c.is_alphabetic() {
            v[26] += 1.0;
        }
    }
    v
}

// =============================== 1. fts_test.go ===============================

#[test]
fn test_persistent_lexical_candidate_stats_and_history() {
    let (s, dir) = open_test_store("fts-history");
    let first = s
        .put(PutRequest {
            upsert: vec![
                sample(
                    "a",
                    "dog dog auth-token local_cache read:scope 汉字 猫 ⺀𰀀 İskender WİTH",
                ),
                sample("b", "dog cat auth-token 汉字 ⺀𰀀"),
                sample("c", "dog lake cat cat"),
            ],
            ..Default::default()
        })
        .expect("initial put");

    let mut queries = Vec::new();
    for query in [
        "dog cat",
        "auth-token local_cache read:scope",
        "汉字 猫 ⺀𰀀",
        "İskender WİTH",
    ] {
        for ids_filter in [None, Some(json!(["a", "c"]))] {
            let mut input = JsonMap::new();
            input.insert("query".to_string(), json!(query));
            input.insert("match".to_string(), json!("words"));
            input.insert("expand".to_string(), json!(true));
            if let Some(f) = ids_filter {
                input.insert("ids".to_string(), f);
            }
            queries.push(QueryRequest {
                revision: first.clone(),
                input,
                ..Default::default()
            });
        }
    }

    let want: Vec<QueryResult> = queries
        .iter()
        .map(|q| s.query(q.clone()).expect("baseline query"))
        .collect();

    // Concurrent, resumable builders across two Store handles on the same DB cannot
    // duplicate postings or lose rows.
    let other = open(dir.path(), false).expect("open second store");
    let barrier = Arc::new(Barrier::new(2));
    std::thread::scope(|scope| {
        for st in [&s, &other] {
            let b = Arc::clone(&barrier);
            scope.spawn(move || {
                b.wait();
                st.build_lexical().expect("concurrent build_lexical");
            });
        }
    });
    other.close().expect("close second store");

    let check = |store: &Store| {
        for (i, q) in queries.iter().enumerate() {
            let got = store.query(q.clone()).expect("query");
            assert_eq!(got, want[i], "query {i} mismatch");

            // Feedback is opt-in; omitting it and explicitly disabling it keep the same ranking.
            for expand_opt in [None, Some(JsonValue::Bool(false))] {
                let mut q2 = q.clone();
                q2.input.remove("expand");
                if let Some(exp) = expand_opt {
                    q2.input.insert("expand".to_string(), exp);
                }
                let plain = store.query(q2).expect("plain query");
                assert!(
                    plain.expansion.is_none(),
                    "query {i} unexpected expansion: {:?}",
                    plain.expansion
                );
                assert_eq!(plain.ids, want[i].ids, "query {i} plain ids mismatch");
            }
        }
    };

    s.enable_fresh_query_cache();
    check(&s);

    // Mutate head (replace "a", delete "b") and rebuild FTS.
    s.put(PutRequest {
        expected_revision: Some(first.clone()),
        upsert: vec![sample("a", "lake new")],
        delete: vec!["b".to_string()],
        ..Default::default()
    })
    .expect("second put");
    s.build_lexical().expect("rebuild lexical");

    // Historical postings/stats at `first` remain exact after replacement/deletion.
    check(&s);

    // Alternate historical and current head reads on a warm QueryCache without another write/build.
    let mut head_in = JsonMap::new();
    head_in.insert("query".to_string(), json!("lake"));
    head_in.insert("match".to_string(), json!("words"));
    head_in.insert("expand".to_string(), json!(true));
    let current = s
        .query(QueryRequest {
            input: head_in,
            ..Default::default()
        })
        .expect("head query");
    assert_eq!(current.ids, vec!["a", "c"]);
    check(&s);

    // Reopened read-only store reuses the durable FTS index without writes.
    let ro = open(dir.path(), true).expect("open readonly store");
    check(&ro);
    let (rev_num, hash) = {
        let conn = ro.read_conn().expect("ro read_conn");
        resolve_revision(&conn, &first).expect("resolve first")
    };
    assert_eq!(rev_num, 1);
    let docs = ro
        .load_query_records(rev_num, &hash)
        .expect("ro load_query_records");
    let sel = QuerySelection::new((*docs).clone());
    let fts_idx = ro
        .selection_lexical(&sel, "dog", None)
        .expect("ro selection_lexical");
    assert!(
        fts_idx.is_some(),
        "reopened readonly store did not reuse durable FTS"
    );

    ro.close().expect("close ro");
    s.close().expect("close s");
}

#[test]
fn test_read_tokens_preserves_integer_version_ids_and_long_token_fallback() {
    let (s, _dir) = open_test_store("fts-int64-long");
    let want: HashMap<i64, String> = HashMap::from([
        (1, "first".to_string()),
        ((1i64 << 53) + 1, "beyond_float64".to_string()),
        (i64::MAX, "last".to_string()),
    ]);
    let mut ids = vec![-1i64];
    {
        let conn = s.write_db().lock();
        for (&ver, text) in &want {
            conn.execute(
                "INSERT INTO lexical_documents VALUES(?1, ?2, 1)",
                params![ver, text],
            )
            .expect("insert lexical_documents");
            ids.push(ver);
        }
    }
    let mut got: HashMap<i64, String> = HashMap::new();
    s.read_token_versions(&ids, |ver, text| {
        got.insert(ver, text.to_string());
    })
    .expect("read_token_versions");
    assert_eq!(got, want, "64-bit integer version IDs altered");
    s.close().expect("close s");

    // >32768-byte token falls back to exact in-memory lexical scoring.
    let (s2, _dir2) = open_test_store("fts-long-tok");
    let long_tok = "a".repeat(33_000);
    let rev = s2
        .put(PutRequest {
            upsert: vec![sample("a", &long_tok), sample("b", "short")],
            ..Default::default()
        })
        .expect("put long token");
    s2.build_lexical().expect("build_lexical");
    let mut input = JsonMap::new();
    input.insert("query".to_string(), json!(long_tok));
    input.insert("match".to_string(), json!("words"));
    let res = s2
        .query(QueryRequest {
            revision: rev,
            input,
            ..Default::default()
        })
        .expect("long token query");
    assert_eq!(res.ids, vec!["a"]);
    s2.close().expect("close s2");
}

#[test]
fn test_prepared_statistics_and_16_thread_cold_query_cache_race() {
    let (s, _dir) = open_test_store("fts-race");
    let hash = s
        .put(PutRequest {
            upsert: vec![
                sample("a", "dog dog lake local_cache"),
                sample("b", "dog cat lake"),
                sample("c", "cat cat"),
            ],
            ..Default::default()
        })
        .expect("put");

    let mut input = JsonMap::new();
    input.insert("query".to_string(), json!("dog cat"));
    input.insert("match".to_string(), json!("words"));
    input.insert("expand".to_string(), json!(true));
    let q = QueryRequest {
        revision: hash.clone(),
        input,
        ..Default::default()
    };

    // Independent unindexed tokenizer/statistics path.
    let want = s.query(q.clone()).expect("want query");

    s.build_lexical().expect("build_lexical");
    let docs = s.load_query_records(1, &hash).expect("load_query_records");
    let v = Arc::new(QuerySelection::new((*docs).clone()));
    let df = s.selection_df(&v).expect("selection_df");
    assert_eq!(df.get("dog").copied(), Some(2));
    assert_eq!(df.get("cat").copied(), Some(2));

    // Fresh cold QueryCache raced across 16 concurrent threads.
    s.enable_fresh_query_cache();
    let barrier = Arc::new(Barrier::new(16));
    std::thread::scope(|scope| {
        for _ in 0..16 {
            let b = Arc::clone(&barrier);
            let st = &s;
            let req = q.clone();
            let expected = &want;
            scope.spawn(move || {
                b.wait();
                let got = st.query(req).expect("concurrent query");
                assert_eq!(&got, expected, "16-thread cold cache race mismatch");
            });
        }
    });

    s.close().expect("close");
}

#[test]
fn test_prepare_snapshot_leaves_words_statistics_to_queries() {
    // 1. Direct prepare_snapshot check matching Go TestPrepareSnapshotLeavesWordsStatisticsToQueries.
    let (s, _dir) = open_test_store("fts-prep-snap");
    let rev = s
        .put(PutRequest {
            upsert: vec![
                sample("a", "the weather was nice"),
                sample("b", "rome rome flights booked"),
                sample("c", "a hotel in rome"),
            ],
            ..Default::default()
        })
        .expect("put");
    s.build_lexical().expect("build_lexical");
    let cache = s.enable_fresh_query_cache();
    s.prepare_snapshot().expect("prepare_snapshot");

    let v = {
        let st = cache.mu.lock();
        assert_eq!(
            st.snapshot.as_ref().map(|d| d.len()),
            Some(3),
            "snapshot not populated"
        );
        let v = st
            .all_selection
            .as_ref()
            .expect("all_selection present")
            .clone();
        assert!(v.ready, "all_selection must be ready");
        assert!(
            st.prepared.is_none(),
            "prepare_snapshot must not build PreparedLexical"
        );
        v
    };
    assert!(
        v.inner.lock().df.is_none(),
        "prepare_snapshot must leave df statistics None until a query needs them"
    );

    // Native bm25 query uses FTS5 directly without populating words df/prepared statistics.
    let mut bm25_in = JsonMap::new();
    bm25_in.insert("query".to_string(), json!("rome flights"));
    bm25_in.insert("match".to_string(), json!("bm25"));
    let res_bm25 = s
        .query(QueryRequest {
            revision: rev.clone(),
            input: bm25_in,
            ..Default::default()
        })
        .expect("bm25 query");
    assert_eq!(res_bm25.ids, vec!["b", "c"]);
    assert!(v.inner.lock().df.is_none());
    assert!(cache.mu.lock().prepared.is_none());

    // Words query with expand=true triggers statistics preparation on demand.
    let mut words_in = JsonMap::new();
    words_in.insert("query".to_string(), json!("rome flights"));
    words_in.insert("match".to_string(), json!("words"));
    words_in.insert("expand".to_string(), json!(true));
    let res_words = s
        .query(QueryRequest {
            revision: rev,
            input: words_in,
            ..Default::default()
        })
        .expect("words query");
    assert_eq!(res_words.ids, vec!["b", "c"]);
    assert!(v.inner.lock().df.is_some());
    assert!(cache.mu.lock().prepared.is_some());
    s.close().expect("close s");

    // 2. Also verify via background runtime worker (`start_runtime` -> `prepare_queries`).
    let (s_rt, _dir_rt) = open_test_unified_store("fts-prep-rt");
    s_rt.put(PutRequest {
        upsert: vec![
            sample("a", "the weather was nice"),
            sample("b", "rome rome flights booked"),
            sample("c", "a hotel in rome"),
        ],
        ..Default::default()
    })
    .expect("put rt");
    let rt = s_rt.start_runtime().expect("start_runtime");
    let rt_cache = s_rt.cache().expect("runtime cache");
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    let rt_sel = loop {
        if let Some(sel) = rt_cache.mu.lock().all_selection.clone() {
            if sel.ready {
                break sel;
            }
        }
        assert!(
            std::time::Instant::now() < deadline,
            "runtime worker did not finish prepare_snapshot"
        );
        std::thread::sleep(Duration::from_millis(5));
    };
    assert!(rt_sel.inner.lock().df.is_none());
    assert!(rt_cache.mu.lock().prepared.is_none());
    rt.stop();
    s_rt.close().expect("close s_rt");
}

#[test]
fn test_prepared_lexical_remainder_uses_whole_candidate_statistics() {
    let (s, _dir) = open_test_store("fts-remainder-3000");
    let mut rows: Vec<Upsert> = (0..3000)
        .map(|i| {
            sample(
                &format!("{i:04}"),
                &format!("dog common lake {}", "cat ".repeat(i % 50)),
            )
        })
        .collect();
    rows[0] = sample("0000", &format!("{}rare_unique", "dog ".repeat(100)));
    rows[2999] = sample("2999", "tail_rare");

    let hash = s
        .put(PutRequest {
            upsert: rows,
            ..Default::default()
        })
        .expect("put 3000 docs");
    s.build_lexical().expect("build_lexical");
    let cache = s.enable_fresh_query_cache();
    let all = s
        .load_query_records(1, &hash)
        .expect("load_query_records 3000");

    let all_sel = cache
        .mu
        .lock()
        .all_selection
        .as_ref()
        .expect("all_selection")
        .clone();
    all_sel.set_prefix_limit(32);
    s.selection_df(&all_sel).expect("selection_df");

    {
        let st = cache.mu.lock();
        let prep = st.prepared.as_ref().expect("prepared lexical built");
        assert_eq!(prep.index.docs.len(), 32);
        assert_eq!(prep.remainder.docs.len(), 2968);
    }

    let broad_ids: Vec<String> = (0..2500).map(|i| format!("{i:04}")).collect();
    let broad = json!(broad_ids);

    for query in [
        "dog",
        "common lake",
        "rare_unique tail_rare",
        "anythingabsent",
        "cat dog rare_unique",
    ] {
        for filter in [None, Some(json!(["0000", "2999", "0042"])), Some(broad.clone())] {
            let mut input = JsonMap::new();
            input.insert("query".to_string(), json!(query));
            input.insert("match".to_string(), json!("words"));
            input.insert("expand".to_string(), json!(true));
            if let Some(ref f) = filter {
                input.insert("ids".to_string(), f.clone());
            }
            let req = QueryRequest {
                revision: hash.clone(),
                input,
                ..Default::default()
            };

            let cands = candidates(&all, &req, None, "", true);
            let oracle = LexicalIndex::new_from_docs(&cands);
            let ids = oracle.search(query);
            let top_len = ids.len().min(10);
            let expansion = oracle.feedback(&ids[..top_len], query);
            let want = QueryResult {
                ids,
                expansion: Some(expansion),
                index: None,
            };

            let got = s.query(req).expect("partitioned query");
            assert_eq!(
                got, want,
                "remainder stats mismatch for query={query:?} filter_present={}",
                filter.is_some()
            );
        }
    }

    s.close().expect("close");
}

// =============================== 2. golden_test.go ===============================

#[test]
fn test_ts_golden_and_multiterm_rounding_warm_cache_without_fts_and_prefix_1() {
    let testdata = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata");
    let golden_path = testdata.join("golden.json");
    let rounding_path = testdata.join("bm25-rounding.json");
    assert!(
        golden_path.exists() && rounding_path.exists(),
        "missing Go reference golden files at {}",
        testdata.display()
    );

    // Part A: TestTSMultiTermRoundingGolden (`bm25-rounding.json`)
    // Verify exact order and exact float64 scores across:
    // 1. Direct LexicalIndex
    // 2. Warm QueryCache WITHOUT FTS (`enable_fresh_query_cache` without `start_runtime`/`build_lexical`)
    // 3. Sparse FTS without QueryCache
    // 4. Partitioned PreparedLexical with `set_prefix_limit(1)`
    let raw_round = std::fs::read_to_string(&rounding_path).expect("read bm25-rounding.json");
    let round_fixture: JsonValue = serde_json::from_str(&raw_round).expect("parse rounding");
    let r_query = round_fixture["query"].as_str().expect("query");
    let r_expected: Vec<String> =
        serde_json::from_value(round_fixture["expected"].clone()).expect("expected");

    let mut r_docs = Vec::new();
    let mut r_upserts = Vec::new();
    for d in round_fixture["documents"].as_array().expect("documents") {
        let id = d["id"].as_str().expect("id");
        let text = d["text"].as_str().expect("text");
        r_docs.push(QueryDoc::new(InternalRecord {
            id: id.to_string(),
            search_text: text.to_string(),
            ..Default::default()
        }));
        let mut up = sample(id, "");
        up.search_text = text.to_string();
        r_upserts.push(up);
    }

    let direct_oracle = LexicalIndex::new_from_docs(&r_docs);
    let direct_q_lower = lower_text(r_query);
    assert_eq!(
        direct_oracle.search(&direct_q_lower),
        r_expected,
        "direct LexicalIndex rounding mismatch"
    );
    let oracle_hits: HashMap<String, u64> = direct_oracle
        .hits(&direct_q_lower)
        .into_iter()
        .map(|h| (h.id, h.score.to_bits()))
        .collect();

    let (rs, _rdir) = open_test_store("golden-rounding");
    let r_hash = rs
        .put(PutRequest {
            upsert: r_upserts,
            ..Default::default()
        })
        .expect("put rounding docs");

    let mut r_input = JsonMap::new();
    r_input.insert("query".to_string(), json!(r_query));
    r_input.insert("match".to_string(), json!("words"));
    let r_req = QueryRequest {
        revision: r_hash.clone(),
        input: r_input,
        ..Default::default()
    };

    // Warm QueryCache WITHOUT FTS (`enable_fresh_query_cache` before `build_lexical`):
    let cache_no_fts = rs.enable_fresh_query_cache();
    for pass in 0..2 {
        let got = rs.query(r_req.clone()).expect("cached-without-fts query");
        assert_eq!(
            got.ids, r_expected,
            "warm QueryCache without FTS pass {pass} rounding mismatch"
        );
    }
    {
        let st = cache_no_fts.mu.lock();
        assert!(
            !st.indexes.is_empty(),
            "QueryCache without FTS must cache in-memory LexicalIndex"
        );
        assert!(
            st.prepared.is_none(),
            "QueryCache without FTS must not have PreparedLexical"
        );
    }

    // Verify exact IEEE-754 float64 score bits via `lexical_scores`:
    let score_matrix = rs
        .lexical_scores(
            &r_hash,
            Scope::default(),
            &[r_query.to_string()],
            std::slice::from_ref(&r_expected),
        )
        .expect("lexical_scores");
    assert_eq!(score_matrix.len(), 1);
    for (idx, id) in r_expected.iter().enumerate() {
        let got_bits = score_matrix[0][idx].to_bits();
        let want_bits = oracle_hits.get(id).copied().unwrap_or(0.0f64.to_bits());
        assert_eq!(
            got_bits, want_bits,
            "rounding score bits mismatch for {id}: {got_bits:016x} != {want_bits:016x}"
        );
    }

    // Build FTS and verify stateless sparse FTS path:
    *rs.index_state.cache.lock() = None;
    rs.build_lexical().expect("build_lexical rounding");
    let got_sparse = rs.query(r_req.clone()).expect("sparse FTS rounding");
    assert_eq!(got_sparse.ids, r_expected, "sparse FTS rounding mismatch");

    // Partitioned PreparedLexical with `set_prefix_limit(1)`:
    let cache_part = rs.enable_fresh_query_cache();
    rs.load_query_records(1, &r_hash)
        .expect("load_query_records rounding");
    let r_all_sel = cache_part
        .mu
        .lock()
        .all_selection
        .as_ref()
        .expect("all_selection")
        .clone();
    r_all_sel.set_prefix_limit(1);
    rs.selection_df(&r_all_sel)
        .expect("selection_df prefix_limit=1");
    {
        let st = cache_part.mu.lock();
        let prep = st.prepared.as_ref().expect("prepared prefix_limit=1");
        assert_eq!(prep.index.docs.len(), 1);
        assert_eq!(prep.remainder.docs.len(), r_docs.len() - 1);
    }
    let got_part = rs.query(r_req).expect("partitioned prefix_limit=1 query");
    assert_eq!(
        got_part.ids, r_expected,
        "partitioned set_prefix_limit(1) rounding mismatch"
    );
    rs.close().expect("close rs");

    // Part B: TestTSGolden (`golden.json`) across exact Go backends:
    // - "cli" (no FTS, no QueryCache)
    // - "cached" (warm QueryCache WITHOUT FTS — no `start_runtime()` or `build_lexical()`)
    // - "fts" (FTS built, no QueryCache)
    // - "fts-cached" (FTS built + warm QueryCache)
    // - "fts-prefix-1" (FTS built + `set_prefix_limit(1)` partitioned PreparedLexical)
    let raw_golden = std::fs::read_to_string(&golden_path).expect("read golden.json");
    let g: JsonValue = serde_json::from_str(&raw_golden).expect("parse golden.json");

    for lc in g["logCases"].as_array().expect("logCases") {
        let in_bits = u64::from_str_radix(lc["inputBits"].as_str().unwrap(), 16).unwrap();
        let exp_bits = u64::from_str_radix(lc["expectedBits"].as_str().unwrap(), 16).unwrap();
        assert_eq!(js_log(f64::from_bits(in_bits)).to_bits(), exp_bits);
    }
    for tc in g["tokens"].as_array().expect("tokens") {
        let text = tc["text"].as_str().unwrap();
        let exp: Vec<String> = serde_json::from_value(tc["expected"].clone()).unwrap();
        assert_eq!(tokens(text), exp);
    }
    let rankings: Vec<Vec<String>> =
        serde_json::from_value(g["fusion"]["rankings"].clone()).unwrap();
    let exp_fusion: Vec<String> = serde_json::from_value(g["fusion"]["expected"].clone()).unwrap();
    assert_eq!(fuse(&rankings), exp_fusion);

    let vectors_map: HashMap<String, Vec<f64>> =
        serde_json::from_value(g["vectors"].clone()).expect("vectors");
    let server = MockHttpEmbedServer::spawn(move |method, path, body| {
        if method != "POST" || path != "/api/embed" {
            return Err(format!("unexpected {method} {path}"));
        }
        let model = body["model"].as_str().unwrap_or("");
        let truncate = body["truncate"].as_bool().unwrap_or(false);
        let inputs = body["input"]
            .as_array()
            .ok_or_else(|| "missing input".to_string())?;
        if model != "golden" || !truncate || inputs.len() > 64 {
            return Err("embedding request contract violated".to_string());
        }
        let mut out = Vec::with_capacity(inputs.len());
        for raw in inputs {
            let text = raw.as_str().unwrap_or("");
            if !text.starts_with("search_document: ") && !text.starts_with("search_query: ") {
                return Err(format!("missing prefix on {text:?}"));
            }
            let stripped = text
                .strip_prefix("search_document: ")
                .or_else(|| text.strip_prefix("search_query: "))
                .unwrap_or(text);
            let vec = vectors_map
                .get(stripped)
                .ok_or_else(|| format!("unknown embedding text {stripped:?}"))?;
            out.push(vec.clone());
        }
        Ok(out)
    });

    let (gs, _gdir) = open_test_store("golden-ts");
    let g_upserts: Vec<Upsert> = serde_json::from_value(g["upsert"].clone()).expect("upsert");
    let g_rev = gs
        .put(PutRequest {
            upsert: g_upserts,
            ..Default::default()
        })
        .expect("put golden");
    assert_eq!(g_rev, g["revision"].as_str().unwrap());

    let cfg = EmbeddingConfig {
        url: server.url.clone(),
        model: "golden".to_string(),
        query_prefix: "search_query: ".to_string(),
        document_prefix: "search_document: ".to_string(),
    };

    for backend in ["cli", "cached", "fts", "fts-cached", "fts-prefix-1"] {
        *gs.index_state.cache.lock() = None;
        match backend {
            "cli" => {}
            "cached" => {
                // Explicitly verify FTS table is still empty (0 rows) while QueryCache is warm.
                let fts_rows: i64 = gs
                    .write_db()
                    .lock()
                    .query_row("SELECT count(*) FROM lexical_documents", [], |r| r.get(0))
                    .unwrap();
                assert_eq!(fts_rows, 0, "cached backend must run before FTS is built");
                gs.enable_fresh_query_cache();
            }
            "fts" => {
                gs.build_lexical().expect("build_lexical golden");
            }
            "fts-cached" => {
                gs.enable_fresh_query_cache();
            }
            "fts-prefix-1" => {
                let c = gs.enable_fresh_query_cache();
                gs.load_query_records(1, &g_rev)
                    .expect("load_query_records golden");
                let sel = c
                    .mu
                    .lock()
                    .all_selection
                    .as_ref()
                    .expect("golden all_selection")
                    .clone();
                sel.set_prefix_limit(1);
                gs.selection_df(&sel)
                    .expect("golden selection_df prefix_limit=1");
            }
            _ => unreachable!(),
        }

        let passes = if backend.contains("cached") { 2 } else { 1 };
        for pass in 0..passes {
            for (i, tc) in g["queries"].as_array().unwrap().iter().enumerate() {
                let input: JsonMap<String, JsonValue> =
                    serde_json::from_value(tc["input"].clone()).unwrap();
                let scope: Scope =
                    serde_json::from_value(tc.get("scope").cloned().unwrap_or(JsonValue::Null))
                        .unwrap_or_default();
                let want_ids: Vec<String> = serde_json::from_value(tc["ids"].clone()).unwrap();
                let want_exp: Option<Vec<String>> = serde_json::from_value(
                    tc.get("expansion").cloned().unwrap_or(JsonValue::Null),
                )
                .unwrap();

                let got = gs
                    .query(QueryRequest {
                        revision: g_rev.clone(),
                        input,
                        scope,
                        embedding: Some(cfg.clone()),
                        ..Default::default()
                    })
                    .unwrap_or_else(|e| panic!("golden query {i} ({backend} pass {pass}): {e}"));
                assert_eq!(
                    got.ids, want_ids,
                    "golden query {i} ({backend} pass {pass}) ids mismatch"
                );
                assert_eq!(
                    got.expansion, want_exp,
                    "golden query {i} ({backend} pass {pass}) expansion mismatch"
                );
            }
        }
    }

    gs.close().expect("close gs");
}

// =============================== 3. index_test.go ===============================

#[test]
fn test_derived_index_independent_routes_and_date_bounds() {
    let (s, _dir) = open_test_store("idx-routes-dates");
    let link = |id: &str, kind: &str| json!({"id": id, "version": 1, "type": kind, "weight": 1});
    s.put(PutRequest {
        upsert: vec![
            indexed_record(
                "entity",
                "unrelated body",
                json!({"entities": ["Athena"], "aliases": ["starmap"]}),
            ),
            indexed_record("unicode", "Αθήνα πόλη", JsonValue::Null),
            indexed_record(
                "anchor",
                "Why outage happened",
                json!({"links": [link("cause", "causal")]}),
            ),
            indexed_record("cause", "Disk filled completely", JsonValue::Null),
            indexed_record(
                "dated",
                "release shipped",
                json!({"eventAt": "2020-03-02T23:30:00-02:00"}),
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

    let cases = [
        (
            "entities",
            "Athena",
            "entity",
            IndexPolicy {
                version: 1,
                entities: true,
                ..Default::default()
            },
        ),
        (
            "alias",
            "starmap",
            "entity",
            IndexPolicy {
                version: 1,
                entities: true,
                ..Default::default()
            },
        ),
        (
            "lexical",
            "Αθήνα",
            "unicode",
            IndexPolicy {
                version: 1,
                lexical: true,
                ..Default::default()
            },
        ),
        (
            "relations",
            "Why outage",
            "cause",
            IndexPolicy {
                version: 1,
                relations: true,
                ..Default::default()
            },
        ),
        (
            "supersedes",
            "alpha",
            "new",
            IndexPolicy {
                version: 1,
                supersedes: true,
                ..Default::default()
            },
        ),
    ];

    for (name, query, want, policy) in cases {
        let baseline = s
            .query(index_request(query, None))
            .expect("baseline query");
        assert!(
            !baseline.ids.contains(&want.to_string()),
            "{name}: baseline must not contain {want}"
        );
        let got = s
            .query(index_request(query, Some(policy)))
            .expect("indexed query");
        assert!(
            got.ids.contains(&want.to_string()),
            "{name}: missing {want} in {:?}",
            got.ids
        );
        assert!(got.index.is_some(), "{name}: missing index result");
    }

    // `-02:00` offset normalizes `2020-03-02T23:30:00-02:00` to `2020-03-03T01:30:00Z` (next UTC day).
    let mut q = index_request(
        "release",
        Some(IndexPolicy {
            version: 1,
            temporal: true,
            ..Default::default()
        }),
    );
    q.input.insert("since".to_string(), json!("2020-03-03"));
    q.input.insert("until".to_string(), json!("2020-03-03"));
    let got = s.query(q.clone()).expect("UTC next-day date filter");
    assert_eq!(got.ids, vec!["dated"]);

    // Timestamp upper bound `T01:29:59Z` excludes `01:30:00Z`.
    q.input
        .insert("until".to_string(), json!("2020-03-03T01:29:59Z"));
    let got_before = s.query(q.clone()).expect("timestamp upper bound");
    assert!(got_before.ids.is_empty());

    // Exact timestamp `T01:30:00Z` includes `dated`.
    q.input
        .insert("until".to_string(), json!("2020-03-03T01:30:00Z"));
    let got_exact = s.query(q.clone()).expect("exact timestamp bound");
    assert_eq!(got_exact.ids, vec!["dated"]);

    // Invalid date string `"nonsense"` rejected.
    q.input.insert("until".to_string(), json!("nonsense"));
    assert!(
        s.query(q.clone()).is_err(),
        "invalid until date 'nonsense' must fail"
    );

    let mut q_bad_since = index_request(
        "release",
        Some(IndexPolicy {
            version: 1,
            temporal: true,
            ..Default::default()
        }),
    );
    q_bad_since
        .input
        .insert("since".to_string(), json!("nonsense"));
    assert!(
        s.query(q_bad_since).is_err(),
        "invalid since date 'nonsense' must fail"
    );

    s.close().expect("close");
}

#[test]
fn test_derived_index_history_scope_and_version_race() {
    let (s, _dir) = open_test_store("idx-hist-scope-ver");
    s.enable_fresh_query_cache();

    let old = indexed_record("old", "alpha", JsonValue::Null);
    let newer = indexed_record(
        "new",
        "beta",
        json!({"mnemonSupersedes": {"id": "old", "version": 1}}),
    );
    let secret = placed(
        indexed_record("private", "Athena", json!({"entities": ["Athena"]})),
        "project",
        "/private",
        "",
    );

    let first = s
        .put(PutRequest {
            upsert: vec![old.clone(), newer, secret],
            ..Default::default()
        })
        .expect("put first");

    let sup_policy = IndexPolicy {
        version: 1,
        supersedes: true,
        ..Default::default()
    };
    let mut q = index_request("alpha", Some(sup_policy));
    let got = s.query(q.clone()).expect("head supersedes");
    assert_eq!(got.ids[0], "new");

    q.input.insert("history".to_string(), json!(true));
    let got_hist = s.query(q.clone()).expect("history=true");
    assert_eq!(got_hist.ids[0], "old");

    // Bump "old" to version 2 -> invalidates "new"'s version-1 mnemonSupersedes claim on head.
    let mut changed = indexed_record("old", "alpha changed", JsonValue::Null);
    let mut v: JsonValue = serde_json::from_str(&changed.record_json).unwrap();
    v.as_object_mut().unwrap().insert("version".into(), json!(2));
    changed.record_json = serde_json::to_string(&v).unwrap();
    s.put(PutRequest {
        expected_revision: Some(first.clone()),
        upsert: vec![changed],
        ..Default::default()
    })
    .expect("bump old to v2");

    q.input.remove("history");
    let got_after_bump = s.query(q.clone()).expect("head after target v2 bump");
    assert!(
        !got_after_bump.ids.contains(&"new".to_string()),
        "stale target version 1 supersession claim must be invalidated on head: {:?}",
        got_after_bump.ids
    );

    // Querying at pinned `first` historical revision preserves supersession.
    q.revision = first.clone();
    let got_pinned = s.query(q).expect("pinned historical query");
    assert_eq!(got_pinned.ids[0], "new");

    // 16-thread alternating-scope cache race.
    let barrier = Arc::new(Barrier::new(16));
    std::thread::scope(|scope| {
        for i in 0..16 {
            let b = Arc::clone(&barrier);
            let st = &s;
            scope.spawn(move || {
                let mut req = index_request(
                    "Athena",
                    Some(IndexPolicy {
                        version: 1,
                        entities: true,
                        ..Default::default()
                    }),
                );
                if i % 2 == 1 {
                    req.scope.workspace_id = Some("/private".to_string());
                }
                b.wait();
                let res = st.query(req).expect("concurrent scope query");
                assert_eq!(
                    res.ids.contains(&"private".to_string()),
                    i % 2 == 1,
                    "scope cache leak on thread {i}: {:?}",
                    res.ids
                );
            });
        }
    });

    let snap = s
        .get(GetRequest {
            revision: first,
            ids: Some(vec!["old".to_string()]),
        })
        .expect("get raw old");
    assert_eq!(snap.records, vec![old.record_json]);

    s.close().expect("close");
}

#[test]
fn test_index_policy_validation_and_default_compatibility() {
    let (s, _dir) = open_test_store("idx-policy-val");
    s.put(PutRequest {
        upsert: vec![indexed_record("x", "alpha", JsonValue::Null)],
        ..Default::default()
    })
    .expect("put");

    let base = s.query(index_request("alpha", None)).expect("base");
    let empty = s
        .query(index_request("alpha", Some(IndexPolicy::default())))
        .expect("empty");
    let a = serde_json::to_string(&base).unwrap();
    let b = serde_json::to_string(&empty).unwrap();
    assert_eq!(a, b);
    assert_eq!(a, r#"{"ids":["x"]}"#);

    // 1. Unknown JSON field `"mystery"` rejected by strict serde `deny_unknown_fields`.
    // 2. `version: 2` rejected by `IndexPolicy::validate` / `Store::query`.
    // 3. Unversioned `entities: true` rejected by `IndexPolicy::validate` / `Store::query`.
    for raw in [
        r#"{"index":{"version":1,"mystery":true}}"#,
        r#"{"index":{"version":2,"entities":true}}"#,
        r#"{"index":{"entities":true}}"#,
    ] {
        let res = serde_json::from_str::<QueryRequest>(raw).map_err(StoreError::from);
        let final_res = res.and_then(|q| s.query(q));
        assert!(final_res.is_err(), "invalid policy accepted: {raw}");
    }

    // `candidate_limit: 2001` rejected.
    let mut q_over = index_request(
        "alpha",
        Some(IndexPolicy {
            version: 1,
            lexical: true,
            ..Default::default()
        }),
    );
    q_over.candidate_limit = 2001;
    assert!(s.query(q_over).is_err(), "candidate_limit 2001 must fail");

    // Negative `candidateLimit: -1` rejected via `NEG_USIZE_SENTINEL`.
    let q_neg: QueryRequest = serde_json::from_str(
        r#"{"input":{"query":"alpha","match":"words"},"index":{"version":1,"lexical":true},"candidateLimit":-1}"#,
    )
    .expect("deserialize negative candidateLimit sentinel");
    assert!(
        s.query(q_neg).is_err(),
        "negative candidateLimit must fail validation"
    );

    // Non-positive `page` limit and `adjacent` window rejected.
    assert!(s.page(Scope::default(), 0, 0).is_err());
    assert!(s.adjacent("", Scope::default(), &["x".to_string()], 0).is_err());

    // Temporal relevance preservation unless `timeOrder` is explicit, and advisory links non-authority.
    s.put(PutRequest {
        upsert: vec![
            indexed_record("a-old", "song song song", json!({"eventAt": "2020-01-01"})),
            indexed_record("z-new", "song", json!({"eventAt": "2026-01-01"})),
            indexed_record("p-old", "gamma endpoint", JsonValue::Null),
            indexed_record(
                "z-proposal",
                "delta endpoint",
                json!({"links": [{"id": "p-old", "version": 1, "type": "supersedes", "weight": 1}]}),
            ),
        ],
        ..Default::default()
    })
    .expect("put temporal & advisory");

    let base_when = s.query(index_request("When song", None)).expect("base when");
    let mut q_temp = index_request(
        "When song",
        Some(IndexPolicy {
            version: 1,
            temporal: true,
            ..Default::default()
        }),
    );
    let got_temp = s.query(q_temp.clone()).expect("temporal without timeOrder");
    assert_eq!(got_temp.ids, base_when.ids);

    q_temp
        .input
        .insert("timeOrder".to_string(), json!("newest"));
    assert_eq!(s.query(q_temp.clone()).unwrap().ids[0], "z-new");
    q_temp
        .input
        .insert("timeOrder".to_string(), json!("oldest"));
    assert_eq!(s.query(q_temp.clone()).unwrap().ids[0], "a-old");
    q_temp.input.insert("timeOrder".to_string(), json!("bogus"));
    assert!(s.query(q_temp).is_err());

    let q_adv = index_request(
        "gamma",
        Some(IndexPolicy {
            version: 1,
            supersedes: true,
            ..Default::default()
        }),
    );
    assert_eq!(
        s.query(q_adv.clone()).unwrap().ids[0],
        "p-old",
        "advisory supersedes link must not demote original evidence"
    );
    s.put(PutRequest {
        upsert: vec![indexed_record(
            "z-proposal",
            "delta endpoint",
            json!({"mnemonSupersedes": {"id": "p-old", "version": 1}}),
        )],
        ..Default::default()
    })
    .expect("approve correction");
    assert_eq!(s.query(q_adv).unwrap().ids[0], "z-proposal");

    s.close().expect("close");
}

// =============================== 4. neighbors_test.go ===============================

#[test]
fn test_links_are_the_derived_index_links_and_concurrent_readers() {
    let (s, _dir) = open_test_store("nbr-links");
    let first = s
        .put(PutRequest {
            upsert: vec![
                indexed_record(
                    "a",
                    "alpha",
                    json!({"links": [
                        neighbor_link("b", "semantic", 0.5),
                        neighbor_link("c", "temporal", 0.7),
                        neighbor_link("d", "causal", 1.0),
                        neighbor_link("e", "entity", 0.25),
                        neighbor_link("stale", "temporal", 1.0),
                        neighbor_link("hidden", "semantic", 1.0),
                    ]}),
                ),
                indexed_record("b", "beta", JsonValue::Null),
                indexed_record("c", "gamma", JsonValue::Null),
                indexed_record("d", "delta", JsonValue::Null),
                indexed_record("e", "epsilon", JsonValue::Null),
                indexed_record("stale", "stale", JsonValue::Null),
                indexed_record("old", "old claim", JsonValue::Null),
                indexed_record(
                    "new",
                    "new claim",
                    json!({"mnemonSupersedes": {"id": "old", "version": 1}}),
                ),
                placed(
                    indexed_record("hidden", "private", JsonValue::Null),
                    "project",
                    "/private",
                    "",
                ),
            ],
            ..Default::default()
        })
        .expect("put first");

    // Bump "stale" to version 2 (link from "a" names version 1 -> omitted on head).
    let mut stale = indexed_record("stale", "stale", JsonValue::Null);
    let mut sv: JsonValue = serde_json::from_str(&stale.record_json).unwrap();
    sv.as_object_mut().unwrap().insert("version".into(), json!(2));
    stale.record_json = serde_json::to_string(&sv).unwrap();
    s.put(PutRequest {
        upsert: vec![stale],
        ..Default::default()
    })
    .expect("bump stale");

    // Overlay adds temporal c -> d (0.9) and semantic a -> b (1.0).
    let overlay = HashMap::from([
        (
            "c".to_string(),
            DerivedMetadata {
                version: 1,
                links: vec![edge("d", "temporal", 0.9)],
                ..Default::default()
            },
        ),
        (
            "a".to_string(),
            DerivedMetadata {
                version: 1,
                links: vec![edge("b", "semantic", 1.0)],
                ..Default::default()
            },
        ),
    ]);
    s.replace_derived_metadata("consolidation", &overlay)
        .expect("replace_derived_metadata");

    let want: HashMap<String, Vec<Link>> = HashMap::from([
        (
            "a".to_string(),
            vec![
                edge("b", "semantic", 0.5),
                edge("c", "temporal", 0.7),
                edge("d", "causal", 1.0),
                edge("e", "entity", 0.25),
                edge("b", "semantic", 1.0),
            ],
        ),
        (
            "b".to_string(),
            vec![edge("a", "semantic", 0.5), edge("a", "semantic", 1.0)],
        ),
        ("c".to_string(), vec![edge("d", "temporal", 0.9)]),
        ("e".to_string(), vec![edge("a", "entity", 0.25)]),
        ("new".to_string(), vec![edge("old", "supersedes", 1.0)]),
        ("old".to_string(), vec![edge("new", "supersedes", 1.0)]),
    ]);

    let ids: Vec<String> = ["a", "b", "c", "d", "e", "old", "new", "missing"]
        .into_iter()
        .map(String::from)
        .collect();
    for cached in [false, true] {
        if cached {
            s.enable_fresh_query_cache();
        }
        let got = s
            .links("", Scope::default(), &ids)
            .expect("links query");
        assert_eq!(got, want, "links mismatch (cached={cached})");
    }

    // Cross-scope link exclusion: even in Scope("/private"), no link crosses global <-> project.
    let got_priv = s
        .links(
            "",
            Scope {
                workspace_id: Some("/private".to_string()),
                ..Default::default()
            },
            &["hidden".to_string(), "a".to_string()],
        )
        .expect("private scope links");
    assert_eq!(got_priv.len(), 1);
    assert_eq!(got_priv["a"].len(), 5);

    // Pinned `first` historical revision retains link to `stale` v1 (plus current overlay link).
    let got_first = s
        .links(&first, Scope::default(), &["a".to_string()])
        .expect("pinned first links");
    assert_eq!(got_first["a"].len(), 6);
    assert_eq!(got_first["a"][4], edge("stale", "temporal", 1.0));

    // Unknown revision `"nonsense"` fails.
    assert!(
        s.links("nonsense", Scope::default(), &["a".to_string()])
            .is_err(),
        "unknown revision 'nonsense' must fail"
    );
    s.close().expect("close s");

    // 16-thread concurrent `links` race (`TestLinksConcurrentReadersShareTheIndex`).
    let (s2, _dir2) = open_test_store("nbr-links-race");
    s2.enable_fresh_query_cache();
    s2.put(PutRequest {
        upsert: vec![
            indexed_record(
                "x",
                "x",
                json!({"links": [
                    neighbor_link("p", "temporal", 1.0),
                    neighbor_link("q", "temporal", 1.0),
                    neighbor_link("r", "temporal", 1.0),
                ]}),
            ),
            indexed_record("p", "p", JsonValue::Null),
            indexed_record("q", "q", JsonValue::Null),
            indexed_record("r", "r", JsonValue::Null),
            indexed_record(
                "y",
                "y",
                json!({"mnemonSupersedes": {"id": "x", "version": 1}}),
            ),
        ],
        ..Default::default()
    })
    .expect("put race records");

    let barrier = Arc::new(Barrier::new(16));
    std::thread::scope(|scope| {
        for _ in 0..16 {
            let b = Arc::clone(&barrier);
            let st = &s2;
            scope.spawn(move || {
                b.wait();
                let got = st
                    .links("", Scope::default(), &["x".to_string()])
                    .expect("concurrent links");
                assert_eq!(got["x"].len(), 4);
                assert_eq!(got["x"][3], edge("y", "supersedes", 1.0));
            });
        }
    });
    s2.close().expect("close s2");
}

fn nearby_ids(near: HashMap<String, Vec<Nearby>>) -> HashMap<String, Vec<String>> {
    near.into_iter()
        .map(|(k, v)| (k, v.into_iter().map(|n| n.id).collect()))
        .collect()
}

#[test]
fn test_adjacent_follows_sessions_in_store_order() {
    let (s, _dir) = open_test_store("nbr-adjacent");
    let day = |id: &str, event_at: &str| indexed_record(id, id, json!({"eventAt": event_at}));
    let chunk = |id: &str, doc: &str| {
        indexed_record(
            id,
            id,
            json!({"eventAt": "2023-05-08T18:00:00Z", "documentID": doc}),
        )
    };
    let dated = |id: &str, d: &str| dated_upsert(indexed_record(id, id, JsonValue::Null), d);

    s.put(PutRequest {
        upsert: vec![
            day("z1", "2023-05-08T13:56:00Z"),
            day("b1", "2023-05-09T10:00:00Z"),
            day("m2", "2023-05-08T14:10:00Z"),
            chunk("doc-0", "doc"),
            day("a3", "2023-05-08T23:59:00Z"),
            day("b2", "2023-05-09T11:00:00Z"),
            chunk("doc-1", "doc"),
            placed(day("p1", "2023-05-08T15:00:00Z"), "project", "/w", ""),
            placed(day("s1", "2023-05-08T15:00:00Z"), "session", "", "chat"),
            dated("d1", "2023-05-08"),
            indexed_record("undated", "undated", JsonValue::Null),
            day("tz", "2023-05-08T23:30:00-02:00"),
        ],
        ..Default::default()
    })
    .expect("put");

    let ids: Vec<String> = [
        "z1", "m2", "a3", "b1", "b2", "doc-0", "doc-1", "p1", "s1", "d1", "undated", "tz",
        "missing",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    let got = nearby_ids(s.adjacent("", Scope::default(), &ids, 1).expect("adj 1"));
    let want: HashMap<String, Vec<String>> = HashMap::from([
        ("z1".into(), vec!["m2".into()]),
        ("m2".into(), vec!["z1".into(), "a3".into()]),
        ("a3".into(), vec!["m2".into(), "d1".into()]),
        ("d1".into(), vec!["a3".into(), "tz".into()]),
        ("tz".into(), vec!["d1".into()]),
        ("b1".into(), vec!["b2".into()]),
        ("b2".into(), vec!["b1".into()]),
        ("doc-0".into(), vec!["doc-1".into()]),
        ("doc-1".into(), vec!["doc-0".into()]),
    ]);
    assert_eq!(got, want);

    // Place-key isolation between project("/w"), session("chat"), and global.
    let got_isolated = nearby_ids(
        s.adjacent(
            "",
            Scope {
                workspace_id: Some("/w".into()),
                session_id: Some("chat".into()),
                ..Default::default()
            },
            &["p1".into(), "s1".into()],
            1,
        )
        .expect("isolated adj"),
    );
    assert!(got_isolated.is_empty());

    s.put(PutRequest {
        upsert: vec![placed(
            day("p2", "2023-05-08T16:00:00Z"),
            "project",
            "/w",
            "",
        )],
        ..Default::default()
    })
    .expect("put p2");

    let got_proj = nearby_ids(
        s.adjacent(
            "",
            Scope {
                workspace_id: Some("/w".into()),
                ..Default::default()
            },
            &["p1".into(), "p2".into(), "z1".into()],
            1,
        )
        .expect("proj adj"),
    );
    assert_eq!(
        got_proj,
        HashMap::from([
            ("p1".into(), vec!["p2".into()]),
            ("p2".into(), vec!["p1".into()]),
            ("z1".into(), vec!["m2".into()]),
        ])
    );

    // window = 2 boundary & offset ordering.
    let wide2 = s
        .adjacent(
            "",
            Scope::default(),
            &["a3".into(), "z1".into(), "tz".into(), "b1".into()],
            2,
        )
        .expect("window=2");
    assert_eq!(
        wide2,
        HashMap::from([
            (
                "a3".into(),
                vec![
                    Nearby { id: "m2".into(), offset: -1 },
                    Nearby { id: "d1".into(), offset: 1 },
                    Nearby { id: "z1".into(), offset: -2 },
                    Nearby { id: "tz".into(), offset: 2 },
                ]
            ),
            (
                "z1".into(),
                vec![
                    Nearby { id: "m2".into(), offset: 1 },
                    Nearby { id: "a3".into(), offset: 2 },
                ]
            ),
            (
                "tz".into(),
                vec![
                    Nearby { id: "d1".into(), offset: -1 },
                    Nearby { id: "a3".into(), offset: -2 },
                ]
            ),
            ("b1".into(), vec![Nearby { id: "b2".into(), offset: 1 }]),
        ])
    );

    // window = 5 boundary.
    let wide5 = s
        .adjacent("", Scope::default(), &["z1".into()], 5)
        .expect("window=5");
    assert_eq!(
        wide5["z1"],
        vec![
            Nearby { id: "m2".into(), offset: 1 },
            Nearby { id: "a3".into(), offset: 2 },
            Nearby { id: "d1".into(), offset: 3 },
            Nearby { id: "tz".into(), offset: 4 },
        ]
    );

    assert!(s.adjacent("", Scope::default(), &ids, 0).is_err());
    assert!(s.adjacent("nonsense", Scope::default(), &ids, 1).is_err());

    s.close().expect("close");
}

#[test]
fn test_adjacent_sessions_span_documents_and_are_cached() {
    let (s, _dir) = open_test_store("nbr-sess-cache");
    let chunk = |id: &str, doc: &str, sess: &str| {
        let mut d = json!({"eventAt": "2023-05-08T13:00:00Z", "documentID": doc});
        if !sess.is_empty() {
            d.as_object_mut()
                .unwrap()
                .insert("session".into(), json!(sess));
        }
        indexed_record(id, id, d)
    };

    let first = s
        .put(PutRequest {
            upsert: vec![
                chunk("add0-0", "add0", "chat-1"),
                chunk("add0-1", "add0", "chat-1"),
                chunk("other-0", "other", "chat-2"),
                chunk("add1-0", "add1", "chat-1"),
                chunk("plain-0", "plain", ""),
                chunk("plain-1", "plain", ""),
            ],
            ..Default::default()
        })
        .expect("put first");

    let ids: Vec<String> = ["add0-0", "add0-1", "add1-0", "other-0", "plain-0"]
        .into_iter()
        .map(String::from)
        .collect();
    let got = nearby_ids(s.adjacent("", Scope::default(), &ids, 1).expect("adj"));
    assert_eq!(
        got,
        HashMap::from([
            ("add0-0".into(), vec!["add0-1".into()]),
            ("add0-1".into(), vec!["add0-0".into(), "add1-0".into()]),
            ("add1-0".into(), vec!["add0-1".into()]),
            ("plain-0".into(), vec!["plain-1".into()]),
        ])
    );

    s.put(PutRequest {
        upsert: vec![chunk("add2-0", "add2", "chat-1")],
        ..Default::default()
    })
    .expect("put add2");

    let got_head = nearby_ids(
        s.adjacent("", Scope::default(), &["add1-0".into()], 1)
            .expect("head adj"),
    );
    assert_eq!(got_head["add1-0"], vec!["add0-1", "add2-0"]);

    let got_first = nearby_ids(
        s.adjacent(&first, Scope::default(), &["add1-0".into()], 1)
            .expect("first adj"),
    );
    assert_eq!(got_first["add1-0"], vec!["add0-1"]);

    let builds = s
        .index_state
        .session_builds
        .load(AtomicOrdering::Relaxed);
    let barrier = Arc::new(Barrier::new(16));
    std::thread::scope(|scope| {
        for _ in 0..16 {
            let b = Arc::clone(&barrier);
            let st = &s;
            scope.spawn(move || {
                b.wait();
                let res = nearby_ids(
                    st.adjacent("", Scope::default(), &["add1-0".into()], 1)
                        .expect("cached adj"),
                );
                assert_eq!(res["add1-0"], vec!["add0-1", "add2-0"]);
            });
        }
    });
    assert_eq!(
        s.index_state.session_builds.load(AtomicOrdering::Relaxed),
        builds,
        "cached revision+scope must not rebuild"
    );

    s.adjacent(
        "",
        Scope {
            workspace_id: Some("/w".into()),
            ..Default::default()
        },
        &["add1-0".into()],
        1,
    )
    .expect("other scope adj");
    assert_eq!(
        s.index_state.session_builds.load(AtomicOrdering::Relaxed),
        builds + 1,
        "distinct scope must build its own session cache entry"
    );

    s.close().expect("close");
}

#[test]
fn test_adjacent_concurrent_first_reads_build_once() {
    let (s, _dir) = open_test_store("nbr-build-once");
    let upserts: Vec<Upsert> = (0..400)
        .map(|i| {
            indexed_record(
                &format!("r{i:03}"),
                "text",
                json!({"eventAt": "2023-05-08T13:00:00Z"}),
            )
        })
        .collect();
    s.put(PutRequest {
        upsert: upserts,
        ..Default::default()
    })
    .expect("put 400");

    for round in 0..5 {
        s.put(PutRequest {
            upsert: vec![indexed_record(
                &format!("new{round}"),
                "text",
                json!({"eventAt": "2023-05-08T13:00:00Z"}),
            )],
            ..Default::default()
        })
        .expect("put round");

        let before = s.index_state.session_builds.load(AtomicOrdering::SeqCst);
        let barrier = Arc::new(Barrier::new(24));
        std::thread::scope(|scope| {
            for _ in 0..24 {
                let b = Arc::clone(&barrier);
                let st = &s;
                scope.spawn(move || {
                    b.wait();
                    let near = st
                        .adjacent("", Scope::default(), &["r001".to_string()], 1)
                        .expect("concurrent first read");
                    assert_eq!(near["r001"].len(), 2);
                });
            }
        });
        let built = s.index_state.session_builds.load(AtomicOrdering::SeqCst) - before;
        assert_eq!(built, 1, "round {round} built {built} times instead of 1");
    }

    s.close().expect("close");
}

#[test]
fn test_session_cache_survives_a_panicking_build() {
    let c = Arc::new(SessionCache::default());
    let (started_tx, started_rx) = mpsc::channel::<()>();
    let (proceed_tx, proceed_rx) = mpsc::channel::<()>();

    let c_leader = Arc::clone(&c);
    let leader = std::thread::spawn(move || {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = c_leader.get("key", || {
                let _ = started_tx.send(());
                let _ = proceed_rx.recv();
                panic!("build failed");
            });
        }))
    });

    started_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("leader entered build");

    let built = Arc::new(Sessions::default());
    let built_waiter = Arc::clone(&built);
    let c_waiter = Arc::clone(&c);
    let waiter = std::thread::spawn(move || c_waiter.get("key", || Ok(built_waiter)));

    // Give waiter 25ms to enter `cv.wait` on `"key"` while leader is still loading.
    std::thread::sleep(Duration::from_millis(25));
    let _ = proceed_tx.send(());

    let leader_res = leader.join().expect("join leader");
    let panic_payload = leader_res.expect_err("leader must panic");
    let panic_msg = panic_payload
        .downcast_ref::<&str>()
        .copied()
        .unwrap_or_default();
    assert_eq!(panic_msg, "build failed");

    let waited = waiter
        .join()
        .expect("waiter did not poison or deadlock")
        .expect("waiter build succeeded");
    assert!(
        Arc::ptr_eq(&waited, &built),
        "waiter must return its own built Sessions Arc"
    );

    // Subsequent reader hits cached `built` without re-invoking closure.
    let again = c
        .get("key", || Err(StoreError::other("built again")))
        .expect("cached get");
    assert!(Arc::ptr_eq(&again, &built));

    // A key whose first build panics with no waiting reader is also left clean and unblocked.
    let panic_other = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = c.get("other", || panic!("again"));
    }));
    assert!(panic_other.is_err());

    let other_ok = c
        .get("other", || Ok(Arc::clone(&built)))
        .expect("subsequent build on 'other' succeeded");
    assert!(Arc::ptr_eq(&other_ok, &built));
}

// =============================== 5. recall_test.go ===============================

#[test]
fn test_index_identity_keeps_existing_policies_and_recency_route() {
    // 1. Pinned SHA-256 `IndexPolicy::identity()` hashes matching Go `recall_test.go`.
    let nil_raw = serde_json::to_vec(&None::<IndexPolicy>).unwrap();
    let nil_id = format!(
        "records-index/v1/{}",
        horizon_safety::sha256_hex_bytes(&nil_raw)
    );
    assert_eq!(
        nil_id,
        "records-index/v1/74234e98afe7498fb5daf1f36ac2d78acc339464f950703b8c019892f982b90b"
    );

    let pinned_cases = [
        (
            IndexPolicy::default(),
            "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
        ),
        (
            IndexPolicy {
                version: 1,
                lexical: true,
                entities: true,
                ..Default::default()
            },
            "9585000d3bf74d10e3960ac9325fd82fdb68d5c7e78554c5eec89c63db6a7b41",
        ),
        (
            IndexPolicy {
                version: 1,
                lexical: true,
                entities: true,
                relations: true,
                temporal: true,
                supersedes: true,
                ..Default::default()
            },
            "4ed76b7eab41b5fcda7555873d254aefe43cf61b27f654e85b9184f573a3dfdf",
        ),
    ];
    for (pol, want_hex) in pinned_cases {
        assert_eq!(pol.identity(), format!("records-index/v1/{want_hex}"));
    }

    let mut seen = HashSet::new();
    for pol in [
        IndexPolicy {
            version: 1,
            lexical: true,
            ..Default::default()
        },
        IndexPolicy {
            version: 1,
            lexical: true,
            recency: true,
            ..Default::default()
        },
        IndexPolicy {
            version: 1,
            recency: true,
            ..Default::default()
        },
        IndexPolicy {
            version: 1,
            traversal: true,
            ..Default::default()
        },
        IndexPolicy {
            version: 1,
            recency: true,
            traversal: true,
            ..Default::default()
        },
    ] {
        assert!(seen.insert(pol.identity()), "identity collision: {pol:?}");
        assert!(pol.enabled());
        assert!(pol.validate().is_ok());
    }

    // Unversioned `{recency: true}` and `{traversal: true}` fail validation.
    for bad in [
        IndexPolicy {
            recency: true,
            ..Default::default()
        },
        IndexPolicy {
            traversal: true,
            ..Default::default()
        },
    ] {
        assert!(bad.validate().is_err(), "unversioned policy accepted: {bad:?}");
    }

    let decoded: QueryRequest =
        serde_json::from_str(r#"{"index":{"version":1,"traversal":true,"recency":true}}"#)
            .expect("decode recall flags");
    let dec_pol = decoded.index.expect("index present");
    assert!(dec_pol.traversal && dec_pol.recency);

    // 2. `TestRecencyRouteOrdersNewestFirst`: eventAt > date > createdAt, ID tie-break, truncated, suppression.
    let (s, _dir) = open_test_store("recall-recency");
    let mut upserts: Vec<Upsert> = (0..21)
        .map(|i| {
            indexed_record(
                &format!("r{i:02}"),
                &format!("plain note {i}"),
                json!({"eventAt": format!("2020-01-{:02}T00:00:00Z", i + 1)}),
            )
        })
        .collect();

    let day = dated_upsert(
        indexed_record("day", "plain day note", JsonValue::Null),
        "2021-05-01",
    );
    let mut created = indexed_record("created", "plain created note", JsonValue::Null);
    {
        let mut cv: JsonValue = serde_json::from_str(&created.record_json).unwrap();
        let obj = cv.as_object_mut().unwrap();
        obj.insert("date".into(), JsonValue::Null);
        obj.insert("createdAt".into(), json!("2019-01-01T00:00:00Z"));
        created.record_json = serde_json::to_string(&cv).unwrap();
    }
    upserts.push(day);
    upserts.push(created);
    upserts.push(indexed_record(
        "tie-b",
        "plain tie note",
        json!({"eventAt": "2020-06-01"}),
    ));
    upserts.push(indexed_record(
        "tie-a",
        "plain tie note",
        json!({"eventAt": "2020-06-01T00:00:00Z"}),
    ));

    s.put(PutRequest {
        upsert: upserts,
        ..Default::default()
    })
    .expect("put recencyStore");

    // Unversioned `{recency: true}` / `{traversal: true}` also rejected by `Store::query`.
    assert!(s
        .query(index_request(
            "zzz",
            Some(IndexPolicy {
                recency: true,
                ..Default::default()
            })
        ))
        .is_err());
    assert!(s
        .query(index_request(
            "zzz",
            Some(IndexPolicy {
                traversal: true,
                ..Default::default()
            })
        ))
        .is_err());

    let rec_policy = IndexPolicy {
        version: 1,
        recency: true,
        ..Default::default()
    };
    let got = s
        .query(index_request("zzz", Some(rec_policy.clone())))
        .expect("recency query");
    let mut want = vec![
        "day".to_string(),
        "tie-a".to_string(),
        "tie-b".to_string(),
    ];
    let mut idx = 20i32;
    while want.len() < 20 {
        want.push(format!("r{idx:02}"));
        idx -= 1;
    }
    assert_eq!(got.ids, want);
    let info = got.index.expect("index info");
    assert_eq!(info.routes.get("recency").copied(), Some(20));
    assert_eq!(info.routes.get("base").copied(), Some(0));
    assert!(!info.truncated);

    // Word match fuses ahead of recency anchors.
    let got_fused = s
        .query(index_request("created", Some(rec_policy.clone())))
        .expect("fused recency");
    assert_eq!(got_fused.ids.len(), 21);
    assert_eq!(&got_fused.ids[..3], &["created", "day", "tie-a"]);

    // `candidate_limit < 20` bounds the route and sets `truncated = true`.
    let mut q_lim = index_request("zzz", Some(rec_policy.clone()));
    q_lim.candidate_limit = 5;
    let got_lim = s.query(q_lim).expect("bounded recency");
    assert_eq!(got_lim.ids, want[..5]);
    assert!(got_lim.index.expect("index").truncated);

    // Suppressed when query is empty or explicit `ids` filter is set.
    let mut q_ids = index_request("zzz", Some(rec_policy.clone()));
    q_ids.input.insert("ids".to_string(), json!(["r01"]));
    for suppressed in [index_request("", Some(rec_policy)), q_ids] {
        let res = s.query(suppressed).expect("suppressed query");
        assert!(
            !res.index.expect("index").routes.contains_key("recency"),
            "recency route must be suppressed"
        );
    }

    // Without `recency: true`, no recency route runs.
    let got_no_rec = s
        .query(index_request(
            "zzz",
            Some(IndexPolicy {
                version: 1,
                lexical: true,
                ..Default::default()
            }),
        ))
        .expect("no recency");
    assert!(got_no_rec.ids.is_empty());
    assert!(!got_no_rec.index.unwrap().routes.contains_key("recency"));

    s.close().expect("close");
}

// =============================== 6. traversal_test.go ===============================

fn build_standalone_derived_index(
    upserts: Vec<Upsert>,
    override_links: Option<HashMap<String, Vec<Link>>>,
) -> Arc<DerivedIndex> {
    let (s, _dir) = open_test_store("standalone-di");
    let cache = s.enable_fresh_query_cache();
    if !upserts.is_empty() {
        s.put(PutRequest {
            upsert: upserts,
            ..Default::default()
        })
        .expect("put standalone di");
    }
    s.query(index_request(
        "probe",
        Some(IndexPolicy {
            version: 1,
            lexical: true,
            entities: true,
            relations: true,
            traversal: true,
            ..Default::default()
        }),
    ))
    .expect("build derived index into cache");

    let mut di = {
        let mut st = cache.mu.lock();
        let (_, arc_di) = st
            .derived
            .drain()
            .next()
            .expect("derived index cached");
        st.derived_order.clear();
        arc_di
    };
    s.close().expect("close standalone store");

    if let Some(links) = override_links {
        Arc::get_mut(&mut di)
            .expect("unique DerivedIndex handle")
            .links = links;
    }
    di
}

struct OwnedSimilarities {
    cosines: Vec<Scored>,
    at: HashMap<String, usize>,
}

impl OwnedSimilarities {
    fn from_map(map: &[(&str, f64)]) -> Self {
        let mut sorted: Vec<(&str, f64)> = map.to_vec();
        sorted.sort_by(|a, b| a.0.cmp(b.0));
        let mut cosines = Vec::with_capacity(sorted.len());
        let mut at = HashMap::with_capacity(sorted.len());
        for (id, score) in sorted {
            at.insert(id.to_string(), cosines.len());
            cosines.push(Scored {
                id: id.to_string(),
                score,
            });
        }
        Self { cosines, at }
    }

    fn as_ref(&self) -> Similarities<'_> {
        Similarities {
            cosines: &self.cosines,
            at: &self.at,
        }
    }
}

fn beam_only(
    di: &DerivedIndex,
    intent: Intent,
    sim: Option<&Similarities<'_>>,
    anchors: &[Scored],
) -> Vec<String> {
    let best = di.traverse(anchors, intent, sim);
    let anchor_ids: HashSet<&str> = anchors.iter().map(|a| a.id.as_str()).collect();
    let hits: Vec<Scored> = best
        .into_iter()
        .filter(|(id, _)| !anchor_ids.contains(id.as_str()))
        .map(|(id, score)| Scored { id, score })
        .collect();
    let len = hits.len();
    rank(hits, len)
}

fn traverse_only(
    di: &DerivedIndex,
    intent: Intent,
    sim: Option<&Similarities<'_>>,
    anchors: &[&str],
) -> Vec<String> {
    let seeds: Vec<Scored> = anchors
        .iter()
        .map(|&id| Scored {
            id: id.to_string(),
            score: 1.0 / 60.0,
        })
        .collect();
    beam_only(di, intent, sim, &seeds)
}

#[test]
fn test_traversal_intent_weights_semantic_tiebreak_and_anchor_invariants() {
    // 1. TestTraversalIntentWeights
    let links_equal = HashMap::from([(
        "a".to_string(),
        vec![
            edge("x-semantic", "semantic", 0.5),
            edge("y-causal", "causal", 0.5),
            edge("z-temporal", "temporal", 0.5),
            edge("w-entity", "entity", 0.5),
        ],
    )]);
    let di_equal = build_standalone_derived_index(Vec::new(), Some(links_equal));
    for (intent, want) in [
        (
            Intent::When,
            vec!["z-temporal", "y-causal", "w-entity", "x-semantic"],
        ),
        (
            Intent::Why,
            vec!["y-causal", "z-temporal", "w-entity", "x-semantic"],
        ),
        (
            Intent::Entity,
            vec!["w-entity", "x-semantic", "y-causal", "z-temporal"],
        ),
        (
            Intent::General,
            vec!["w-entity", "x-semantic", "y-causal", "z-temporal"],
        ),
    ] {
        assert_eq!(
            traverse_only(&di_equal, intent, None, &["a"]),
            want,
            "intent {intent} edge weights mismatch"
        );
    }

    // Link weight scales intent weight: semantic 1.0 (0.10*1) > temporal 0.1 (0.65*0.1) for WHEN.
    let di_scaled = build_standalone_derived_index(
        Vec::new(),
        Some(HashMap::from([(
            "a".to_string(),
            vec![edge("t", "temporal", 0.1), edge("s", "semantic", 1.0)],
        )])),
    );
    assert_eq!(
        traverse_only(&di_scaled, Intent::When, None, &["a"]),
        vec!["s", "t"]
    );

    // 2. TestTraversalSemanticBreaksTies
    let di_ties = build_standalone_derived_index(
        Vec::new(),
        Some(HashMap::from([(
            "a".to_string(),
            vec![
                edge("x", "semantic", 0.5),
                edge("y", "semantic", 0.5),
                edge("z", "semantic", 0.5),
            ],
        )])),
    );
    assert_eq!(
        traverse_only(&di_ties, Intent::General, None, &["a"]),
        vec!["x", "y", "z"]
    );
    let sim = OwnedSimilarities::from_map(&[("x", -0.5), ("y", 0.9), ("w", f64::NAN)]);
    assert_eq!(
        traverse_only(&di_ties, Intent::General, Some(&sim.as_ref()), &["a"]),
        vec!["y", "x", "z"]
    );

    assert!(!OwnedSimilarities::from_map(&[]).as_ref().available());
    assert!(!OwnedSimilarities::from_map(&[("a", f64::NAN)])
        .as_ref()
        .available());
    assert!(OwnedSimilarities::from_map(&[("a", f64::NAN), ("b", -0.2)])
        .as_ref()
        .available());

    let mut bad_at = OwnedSimilarities::from_map(&[("a", 0.5)]);
    bad_at.at.insert("b".to_string(), 0);
    let bad_ref = bad_at.as_ref();
    assert_eq!(bad_ref.of("a"), 0.5);
    assert_eq!(bad_ref.of("b"), 0.0);
    assert_eq!(bad_ref.of("c"), 0.0);

    // 3. TestTraversalStartsEachAnchorFromItsOwnScore & TestTraversalIgnoresSupersedesAndAnchors
    let mut chain_ab = HashMap::from([
        ("A".to_string(), vec![edge("B", "causal", 1.0)]),
        ("B".to_string(), vec![edge("n1", "causal", 1.0)]),
    ]);
    for i in 1..5 {
        chain_ab.insert(
            format!("n{i}"),
            vec![edge(&format!("n{}", i + 1), "causal", 1.0)],
        );
    }
    let di_ab = build_standalone_derived_index(Vec::new(), Some(chain_ab));
    let want_scores = [
        ("A", 1.0),
        ("B", 1.7),
        ("n1", 2.4),
        ("n2", 3.1),
        ("n3", 3.8),
        ("n4", 4.5),
        ("n5", 4.0),
    ];
    for anchors in [
        vec![
            Scored { id: "A".into(), score: 2.0 },
            Scored { id: "B".into(), score: 1.0 },
        ],
        vec![
            Scored { id: "B".into(), score: 1.0 },
            Scored { id: "A".into(), score: 2.0 },
        ],
    ] {
        let best = di_ab.traverse(&anchors, Intent::Why, None);
        assert_eq!(best.len(), want_scores.len());
        for (id, want) in want_scores {
            assert!((best[id] - want).abs() <= 1e-9, "{id}: {} != {want}", best[id]);
        }
    }

    let di_sup = build_standalone_derived_index(
        Vec::new(),
        Some(HashMap::from([
            (
                "a".to_string(),
                vec![edge("old", "supersedes", 1.0), edge("b", "causal", 1.0)],
            ),
            ("b".to_string(), vec![edge("c", "causal", 1.0)]),
        ])),
    );
    assert_eq!(
        traverse_only(&di_sup, Intent::Why, None, &["a", "b"]),
        vec!["c"]
    );
    assert_eq!(
        traverse_only(&di_sup, Intent::Why, None, &["a"]),
        vec!["c", "b"]
    );
    assert!(traverse_only(&di_sup, Intent::Why, None, &[]).is_empty());

    let di_norm = build_standalone_derived_index(
        Vec::new(),
        Some(HashMap::from([
            ("a".to_string(), vec![edge("y", "causal", 1.0)]),
            ("b".to_string(), vec![edge("x", "causal", 1.0)]),
        ])),
    );
    assert_eq!(
        beam_only(
            &di_norm,
            Intent::Why,
            None,
            &[
                Scored { id: "a".into(), score: 2.0 / 60.0 },
                Scored { id: "b".into(), score: 1.0 / 60.0 },
            ]
        ),
        vec!["y", "x"]
    );
}

#[test]
fn test_traversal_budgets() {
    // 1. Depth budgets: 5/5/4/4 across Why/When/Entity/General.
    let mut chain = HashMap::from([("a".to_string(), vec![edge("n1", "causal", 1.0)])]);
    for i in 1..8 {
        chain.insert(
            format!("n{i}"),
            vec![edge(&format!("n{}", i + 1), "causal", 1.0)],
        );
    }
    let di_chain = build_standalone_derived_index(Vec::new(), Some(chain));
    for (intent, depth) in [
        (Intent::Why, 5),
        (Intent::When, 5),
        (Intent::Entity, 4),
        (Intent::General, 4),
    ] {
        let got = traverse_only(&di_chain, intent, None, &["a"]);
        assert_eq!(got.len(), depth, "{intent} depth len");
        assert_eq!(got[0], format!("n{depth}"), "{intent} deepest node");
    }

    // 2. Width budgets: 15/10/10/10 across Why/When/Entity/General.
    let mut wide: HashMap<String, Vec<Link>> = HashMap::new();
    let mut a_children = Vec::with_capacity(30);
    for i in 0..30 {
        let child = format!("c{i:02}");
        a_children.push(edge(&child, "causal", 1.0 - (i as f64) / 100.0));
        wide.insert(child, vec![edge(&format!("g{i:02}"), "causal", 1.0)]);
    }
    wide.insert("a".to_string(), a_children);
    let di_wide = build_standalone_derived_index(Vec::new(), Some(wide));
    for (intent, width) in [
        (Intent::Why, 15),
        (Intent::When, 10),
        (Intent::Entity, 10),
        (Intent::General, 10),
    ] {
        let got = traverse_only(&di_wide, intent, None, &["a"]);
        let mut grandchildren: Vec<String> =
            got.iter().filter(|id| id.starts_with('g')).cloned().collect();
        grandchildren.sort();
        assert_eq!(got.len(), 30 + width, "{intent} total reached");
        assert_eq!(grandchildren.len(), width, "{intent} width grandchildren");
        assert_eq!(grandchildren[width - 1], format!("g{:02}", width - 1));
    }

    // 3. Visited budgets: 500/400/400/500 across Why/When/Entity/General (anchor counts as 1 visited).
    let star_edges: Vec<Link> = (0..600)
        .map(|i| edge(&format!("v{i:03}"), "entity", 1.0))
        .collect();
    let di_star = build_standalone_derived_index(
        Vec::new(),
        Some(HashMap::from([("a".to_string(), star_edges)])),
    );
    for (intent, visited) in [
        (Intent::Why, 500),
        (Intent::When, 400),
        (Intent::Entity, 400),
        (Intent::General, 500),
    ] {
        let got = traverse_only(&di_star, intent, None, &["a"]);
        assert_eq!(got.len(), visited - 1, "{intent} visited budget");
        assert_eq!(got[got.len() - 1], format!("v{:03}", visited - 2));
    }

    // Candidate limit bounds recall route; anchor without links yields `(["a"], 0)`.
    let empty_toks = HashSet::new();
    let (got_lim, reached_lim) = di_star.recall(
        &[Scored { id: "a".into(), score: 1.0 }],
        Intent::General,
        &empty_toks,
        &[],
        None,
        50,
    );
    assert_eq!(got_lim.len(), 50);
    assert_eq!(got_lim[0], "v000");
    assert_eq!(got_lim[49], "v049");
    assert_eq!(reached_lim, 50);

    let di_empty = build_standalone_derived_index(Vec::new(), Some(HashMap::new()));
    let (got_only, reached_only) = di_empty.recall(
        &[Scored { id: "a".into(), score: 1.0 }],
        Intent::General,
        &empty_toks,
        &[],
        None,
        50,
    );
    assert_eq!(got_only, vec!["a"]);
    assert_eq!(reached_only, 0);
}

#[test]
fn test_recall_reranks_entity_dedup_cap_and_turkish_dotted_i_parity() {
    // 1. Keyword / similarity / graph / WHY causal topological reranking (`TestRecallReranks`).
    let causal_links = HashMap::from([
        ("a".to_string(), vec![edge("b", "causal", 1.0)]),
        ("b".to_string(), vec![edge("c", "causal", 1.0)]),
    ]);
    let di_words = build_standalone_derived_index(
        vec![
            indexed_record("a", "outage", JsonValue::Null),
            indexed_record("b", "outage", JsonValue::Null),
            indexed_record("c", "unrelated", JsonValue::Null),
        ],
        Some(causal_links.clone()),
    );
    assert_eq!(
        traverse_only(&di_words, Intent::General, None, &["a"]),
        vec!["c", "b"]
    );

    let q_outage = tokenize("outage");
    let anchors = [Scored {
        id: "a".into(),
        score: 1.0 / 60.0,
    }];
    let (got_gen, _) = di_words.recall(&anchors, Intent::General, &q_outage, &[], None, 200);
    assert_eq!(got_gen, vec!["b", "a", "c"]);

    // Similarity lifts "b" over "c" when words do not match.
    let di_no_words = build_standalone_derived_index(Vec::new(), Some(causal_links));
    let sim = OwnedSimilarities::from_map(&[("b", 0.9), ("c", -0.4)]);
    let (got_sim, _) = di_no_words.recall(
        &anchors,
        Intent::General,
        &q_outage,
        &[],
        Some(&sim.as_ref()),
        200,
    );
    assert_eq!(got_sim, vec!["b", "c", "a"]);

    // WHY causal order puts causes before effects: `["b", "a", "c"]` -> `["a", "b", "c"]`.
    let (got_why, _) = di_words.recall(&anchors, Intent::Why, &q_outage, &[], None, 200);
    assert_eq!(got_why, vec!["a", "b", "c"]);

    // 2. Case-insensitive entity match + deduplication cap `<= 1.0` (`Athena` / `ATHENA` / `athena`).
    let xy_links = HashMap::from([(
        "a".to_string(),
        vec![edge("x", "entity", 1.0), edge("y", "entity", 1.0)],
    )]);
    let di_ent = build_standalone_derived_index(
        vec![
            indexed_record("a", "plain", JsonValue::Null),
            indexed_record("x", "outage", JsonValue::Null),
            indexed_record(
                "y",
                "plain",
                json!({"entities": ["Athena", "ATHENA", "athena"]}),
            ),
        ],
        Some(xy_links.clone()),
    );
    let empty_toks = HashSet::new();
    let (got_ent_only, _) = di_ent.recall(
        &[Scored { id: "a".into(), score: 1.0 }],
        Intent::Entity,
        &empty_toks,
        &["athena".to_string()],
        None,
        200,
    );
    assert_eq!(got_ent_only, vec!["y", "x", "a"]);

    // Entity signal capped at <= 1.0 across casing duplicates: y gets 0.25 + 0.30 = 0.55 < x's 0.45 + 0.30 = 0.75.
    let (got_ent_cap, _) = di_ent.recall(
        &[Scored { id: "a".into(), score: 1.0 }],
        Intent::Entity,
        &q_outage,
        &["athena".to_string(), "Athena".to_string()],
        None,
        200,
    );
    assert_eq!(got_ent_cap, vec!["x", "y", "a"]);

    // 3. Turkish `'İ'` (U+0130) / `"istanbul"` entity match & deduplication cap (`go_strings_to_lower` parity).
    // Note: Rust's `str::to_lowercase` maps `'İ'` -> `"i\u{0307}"` != `"i"`, whereas `go_strings_to_lower`
    // maps `'İ'` -> `'i'`, so `"İstanbul"`, `"İSTANBUL"`, and `"istanbul"` all normalize to `"istanbul"`!
    assert_eq!(go_strings_to_lower("İstanbul"), "istanbul");
    assert_eq!(go_strings_to_lower("WİTH"), "with");

    let di_turkish = build_standalone_derived_index(
        vec![
            indexed_record("a", "plain", JsonValue::Null),
            indexed_record("x", "outage", JsonValue::Null),
            indexed_record(
                "y",
                "plain",
                json!({"entities": ["İstanbul", "İSTANBUL", "istanbul"]}),
            ),
        ],
        Some(xy_links),
    );
    // Record has `"İstanbul"`, query asks for `"istanbul"` -> matches and lifts `y` ahead of `x`!
    let (got_tr_match, _) = di_turkish.recall(
        &[Scored { id: "a".into(), score: 1.0 }],
        Intent::Entity,
        &empty_toks,
        &["istanbul".to_string()],
        None,
        200,
    );
    assert_eq!(got_tr_match, vec!["y", "x", "a"]);

    // Reverse: query asks for `"İstanbul"` -> also matches `"istanbul"`!
    let (got_tr_rev, _) = di_turkish.recall(
        &[Scored { id: "a".into(), score: 1.0 }],
        Intent::Entity,
        &empty_toks,
        &["İstanbul".to_string()],
        None,
        200,
    );
    assert_eq!(got_tr_rev, vec!["y", "x", "a"]);

    // Casing deduplication cap <= 1.0 with `"İstanbul"`, `"İSTANBUL"`, `"istanbul"`:
    // all 3 variants collapse to 1 entity hit (0.25 + 0.30 = 0.55), so `x` with keyword `"outage"` (0.75) wins!
    let (got_tr_cap, _) = di_turkish.recall(
        &[Scored { id: "a".into(), score: 1.0 }],
        Intent::Entity,
        &q_outage,
        &["istanbul".to_string(), "İstanbul".to_string()],
        None,
        200,
    );
    assert_eq!(got_tr_cap, vec!["x", "y", "a"]);
}

#[test]
fn test_traversal_route_two_hops_causal_cycles_and_recency_seeding() {
    // 1. TestRecallCausalOrder: DAG + cycle preservation.
    let di_causal = build_standalone_derived_index(
        Vec::new(),
        Some(HashMap::from([
            (
                "y".to_string(),
                vec![edge("x", "causal", 1.0), edge("z", "temporal", 1.0)],
            ),
            ("p".to_string(), vec![edge("q", "causal", 1.0)]),
            (
                "q".to_string(),
                vec![edge("p", "causal", 1.0), edge("outside", "causal", 1.0)],
            ),
        ])),
    );
    assert_eq!(
        di_causal.causal_order(vec!["x".into(), "z".into(), "y".into()]),
        vec!["z", "y", "x"]
    );
    assert_eq!(
        di_causal.causal_order(vec!["q".into(), "p".into(), "r".into()]),
        vec!["r", "q", "p"]
    );
    assert_eq!(di_causal.causal_order(vec!["x".into()]), vec!["x"]);

    // 2. TestTraversalRouteReachesTwoHops (2-hop root, supersedes exclusion, intent override WHEN vs WHY).
    let (s, _dir) = open_test_store("trav-two-hops");
    let mut upserts = vec![
        indexed_record(
            "anchor",
            "Why did the outage happen at Athena",
            json!({"links": [
                neighbor_link("cause", "causal", 1.0),
                neighbor_link("athena-team", "entity", 0.8),
                neighbor_link("followup", "temporal", 0.6),
                neighbor_link("similar", "semantic", 0.7),
            ]}),
        ),
        indexed_record(
            "cause",
            "Disk filled completely on the primary",
            json!({"links": [neighbor_link("root", "causal", 0.9)]}),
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
            json!({"eventAt": "2020-03-05", "links": [neighbor_link("later", "temporal", 1.0)]}),
        ),
        indexed_record(
            "later",
            "Retrospective notes were published",
            json!({"eventAt": "2020-03-09"}),
        ),
        indexed_record(
            "similar",
            "Another outage in staging",
            json!({"links": [neighbor_link("similar2", "semantic", 0.5)]}),
        ),
        indexed_record("similar2", "Staging cluster restarted", JsonValue::Null),
        indexed_record("old", "alpha endpoint", JsonValue::Null),
        indexed_record(
            "new",
            "beta endpoint alpha",
            json!({"mnemonSupersedes": {"id": "old", "version": 1}}),
        ),
    ];
    for i in 0..25 {
        upserts.push(indexed_record(
            &format!("f{i:02}"),
            &format!("filler note {i} about weather"),
            json!({"eventAt": format!("2019-12-{:02}", i + 1)}),
        ));
    }
    s.put(PutRequest {
        upsert: upserts,
        ..Default::default()
    })
    .expect("put golden index fixture");

    let related = s
        .query(index_request(
            "Why outage Athena",
            Some(IndexPolicy {
                version: 1,
                relations: true,
                ..Default::default()
            }),
        ))
        .expect("relations");
    assert!(related.ids.contains(&"cause".to_string()));
    assert!(!related.ids.contains(&"root".to_string()));

    let trav = s
        .query(index_request(
            "Why outage Athena",
            Some(IndexPolicy {
                version: 1,
                traversal: true,
                ..Default::default()
            }),
        ))
        .expect("traversal");
    assert!(trav.ids.contains(&"cause".to_string()));
    assert!(trav.ids.contains(&"root".to_string()));
    let trav_info = trav.index.expect("trav index");
    assert_ne!(trav_info.policy, related.index.unwrap().policy);
    assert!(*trav_info.routes.get("traversal").unwrap() > 0);
    assert!(*trav_info.routes.get("traversal+").unwrap() > 0);

    // `new -> old` correction is NOT traversed (`traversal == 1`, `traversal+ == 0`).
    let beta_trav = s
        .query(index_request(
            "beta",
            Some(IndexPolicy {
                version: 1,
                traversal: true,
                ..Default::default()
            }),
        ))
        .expect("beta trav");
    assert_eq!(beta_trav.ids, vec!["new"]);
    let beta_info = beta_trav.index.unwrap();
    assert_eq!(beta_info.routes.get("traversal").copied(), Some(1));
    assert_eq!(beta_info.routes.get("traversal+").copied(), Some(0));

    // Intent override `"WHEN"` vs `"WHY"` flips `["followup", "cause"]` vs `["cause", "followup"]`.
    let order_for = |intent_str: &str| -> Vec<String> {
        let mut q = index_request(
            "outage Athena",
            Some(IndexPolicy {
                version: 1,
                traversal: true,
                ..Default::default()
            }),
        );
        q.input.insert("intent".to_string(), json!(intent_str));
        s.query(q)
            .expect("intent query")
            .ids
            .into_iter()
            .filter(|id| id == "followup" || id == "cause")
            .collect()
    };
    assert_eq!(order_for("WHEN"), vec!["followup", "cause"]);
    assert_eq!(order_for("WHY"), vec!["cause", "followup"]);

    // 3. TestRecencyAnchorsSeedTraversal: newest record `fresh` links to oldest `stale`.
    s.put(PutRequest {
        upsert: vec![
            indexed_record(
                "fresh",
                "plain fresh note",
                json!({"eventAt": "2030-01-01", "links": [neighbor_link("stale-old", "causal", 1.0)]}),
            ),
            indexed_record(
                "stale-old",
                "plain stale note",
                json!({"eventAt": "2000-01-01"}),
            ),
        ],
        ..Default::default()
    })
    .expect("put fresh/stale");

    let rec_only = s
        .query(index_request(
            "zzz",
            Some(IndexPolicy {
                version: 1,
                recency: true,
                ..Default::default()
            }),
        ))
        .expect("recency only");
    assert_eq!(rec_only.ids[0], "fresh");
    assert!(!rec_only.ids.contains(&"stale-old".to_string()));

    let rec_trav = s
        .query(index_request(
            "zzz",
            Some(IndexPolicy {
                version: 1,
                recency: true,
                traversal: true,
                ..Default::default()
            }),
        ))
        .expect("recency + traversal");
    assert!(rec_trav.ids.contains(&"stale-old".to_string()));
    let rt_info = rec_trav.index.unwrap();
    assert_eq!(rt_info.routes.get("traversal").copied(), Some(21));
    assert_eq!(rt_info.routes.get("traversal+").copied(), Some(1));

    s.close().expect("close");
}

#[test]
fn test_traversal_semantic_reuses_base_cosines() {
    let requests = Arc::new(AtomicUsize::new(0));
    let requests_srv = Arc::clone(&requests);
    let server = MockHttpEmbedServer::spawn(move |method, path, body| {
        if method != "POST" || path != "/api/embed" {
            return Err(format!("unexpected {method} {path}"));
        }
        requests_srv.fetch_add(1, AtomicOrdering::SeqCst);
        let inputs = body["input"]
            .as_array()
            .ok_or_else(|| "missing input".to_string())?;
        Ok(inputs
            .iter()
            .map(|v| letter_embedding_vector(v.as_str().unwrap_or("")))
            .collect())
    });

    let cfg = EmbeddingConfig {
        url: server.url.clone(),
        model: "letters".to_string(),
        ..Default::default()
    };

    let mut upserts = vec![
        indexed_record(
            "anchor",
            "outage",
            json!({"links": [
                {"id": "n-a", "version": 1, "type": "semantic", "weight": 0.5},
                {"id": "n-b", "version": 1, "type": "semantic", "weight": 0.5},
            ]}),
        ),
        indexed_record("n-a", "qqq xxx", JsonValue::Null),
        indexed_record("n-b", "tag out", JsonValue::Null),
    ];
    for i in 0..210 {
        upserts.push(indexed_record(&format!("f{i:03}"), "eguota", JsonValue::Null));
    }

    let (s, _dir) = open_test_unified_store("trav-reuse-cosines");
    s.put(PutRequest {
        upsert: upserts,
        ..Default::default()
    })
    .expect("put 213 records");

    let neighbors_of = |ids: &[String]| -> Vec<String> {
        ids.iter()
            .filter(|id| id.as_str() == "n-a" || id.as_str() == "n-b")
            .cloned()
            .collect()
    };

    for runtime in [false, true] {
        let _rt = if runtime {
            Some(s.start_runtime().expect("start_runtime"))
        } else {
            None
        };

        let mut hybrid = index_request(
            "outage",
            Some(IndexPolicy {
                version: 1,
                lexical: true,
                ..Default::default()
            }),
        );
        hybrid.input.insert("match".to_string(), json!("hybrid"));
        hybrid.embedding = Some(cfg.clone());

        for _ in 0..2 {
            let got = s.query(hybrid.clone()).expect("base hybrid");
            assert!(
                neighbors_of(&got.ids).is_empty(),
                "base route must not reach neighbors directly"
            );
        }

        let before_warm = requests.load(AtomicOrdering::SeqCst);
        s.query(hybrid.clone()).expect("warm hybrid");
        let warm = requests.load(AtomicOrdering::SeqCst) - before_warm;
        if runtime {
            assert_eq!(warm, 0, "warm runtime hybrid query must make 0 HTTP calls");
        }

        hybrid.index = Some(IndexPolicy {
            version: 1,
            lexical: true,
            traversal: true,
            ..Default::default()
        });
        let before_trav = requests.load(AtomicOrdering::SeqCst);
        let got_trav = s.query(hybrid).expect("traversal hybrid");
        let trav_calls = requests.load(AtomicOrdering::SeqCst) - before_trav;
        assert_eq!(
            trav_calls, warm,
            "traversal semantic tie-breaking made extra HTTP embed calls (runtime={runtime})"
        );
        let info = got_trav.index.expect("index info");
        assert_eq!(info.routes.get("traversal").copied(), Some(22));
        assert_eq!(info.routes.get("traversal+").copied(), Some(2));
        assert_eq!(
            neighbors_of(&got_trav.ids),
            vec!["n-b", "n-a"],
            "semantic tie-break must rank 'n-b' ('tag out') ahead of 'n-a' ('qqq xxx')"
        );

        // Without a query vector (`match: "words"`), 0 embed calls are made and IDs break ties.
        let mut words_req = index_request(
            "outage",
            Some(IndexPolicy {
                version: 1,
                lexical: true,
                traversal: true,
                ..Default::default()
            }),
        );
        words_req.embedding = Some(cfg.clone());
        let before_words = requests.load(AtomicOrdering::SeqCst);
        let got_words = s.query(words_req).expect("traversal words");
        assert_eq!(requests.load(AtomicOrdering::SeqCst) - before_words, 0);
        assert_eq!(neighbors_of(&got_words.ids), vec!["n-a", "n-b"]);
    }

    s.close().expect("close");
}

// =============================== 7. vectors_test.go ===============================

#[test]
fn test_vector_chunks_persist_duplicates_and_keep_ranks() {
    let documents = Arc::new(AtomicI64::new(0));
    let queries = Arc::new(AtomicI64::new(0));
    let docs_srv = Arc::clone(&documents);
    let queries_srv = Arc::clone(&queries);

    let server = MockHttpEmbedServer::spawn(move |method, path, body| {
        if method != "POST" || path != "/api/embed" {
            return Err(format!("unexpected {method} {path}"));
        }
        let model = body["model"].as_str().unwrap_or("");
        let truncate = body["truncate"].as_bool().unwrap_or(false);
        let inputs = body["input"]
            .as_array()
            .ok_or_else(|| "missing input".to_string())?;
        if model != "chunks" || !truncate || inputs.len() > 64 {
            return Err("embedding contract violated".to_string());
        }
        let mut values = Vec::with_capacity(inputs.len());
        for item in inputs {
            let text = item.as_str().unwrap_or("");
            if text.starts_with("q: ") {
                values.push(vec![1.0, 0.0]);
                queries_srv.fetch_add(1, AtomicOrdering::SeqCst);
            } else {
                let idx: usize = text
                    .strip_prefix("d: ")
                    .ok_or_else(|| format!("missing doc prefix: {text}"))?
                    .parse()
                    .map_err(|e| format!("bad doc index: {e}"))?;
                values.push(vec![1.0, (idx + 1) as f64]);
                docs_srv.fetch_add(1, AtomicOrdering::SeqCst);
            }
        }
        Ok(values)
    });

    let (s, _dir) = open_test_store("vec-chunks-8193");
    let cfg = EmbeddingConfig {
        url: server.url.clone(),
        model: "chunks".to_string(),
        query_prefix: "q: ".to_string(),
        document_prefix: "d: ".to_string(),
    };

    let mut rows: Vec<QueryDoc> = (0..8193)
        .map(|i| {
            QueryDoc::new(InternalRecord {
                id: format!("{i:08x}-0000-0000-0000-000000000000"),
                vector_text: i.to_string(),
                ..Default::default()
            })
        })
        .collect();
    let mut dup_rec = (*rows[8192]).clone();
    dup_rec.vector_text = rows[0].vector_text.clone();
    rows[8192] = QueryDoc::new(dup_rec);

    let mut want = vec![rows[0].id.clone(), rows[8192].id.clone()];
    for row in &rows[1..199] {
        want.push(row.id.clone());
    }

    let selection = QuerySelection::new(rows);
    for run in 0..3 {
        if run == 1 {
            s.enable_fresh_query_cache();
        }
        let got = s
            .selection_vector_rank("needle", &selection, &cfg)
            .unwrap_or_else(|e| panic!("run {run} failed: {e}"));
        assert_eq!(got, want, "run {run} ranks differ");
    }

    assert_eq!(
        documents.load(AtomicOrdering::SeqCst),
        8192,
        "8193 docs with 1 duplicate must embed exactly 8192 unique documents"
    );
    assert_eq!(
        queries.load(AtomicOrdering::SeqCst),
        2,
        "run 0 (uncached) + run 1 (cold QueryCache) = 2 query embeds; run 2 reuses QueryCache"
    );

    let stored: i64 = s
        .write_db()
        .lock()
        .query_row("SELECT count(*) FROM embeddings", [], |r| r.get(0))
        .expect("count embeddings");
    assert_eq!(stored, 8192);

    s.close().expect("close");
}

/// Independent reference implementation of Go's `sort.SliceStable` (`sort/zsortfunc.go`)
/// with Go's exact `scored` comparator `(a.score == b.score && a.id < b.id) || a.score > b.score`.
fn ref_go_slice_stable_sort(data: &mut [Scored]) {
    #[inline]
    fn less(a: &Scored, b: &Scored) -> bool {
        if a.score == b.score {
            a.id < b.id
        } else {
            a.score > b.score
        }
    }
    fn insertion_sort(d: &mut [Scored], a: usize, b: usize) {
        for i in (a + 1)..b {
            let mut j = i;
            while j > a && less(&d[j], &d[j - 1]) {
                d.swap(j, j - 1);
                j -= 1;
            }
        }
    }
    fn rotate(d: &mut [Scored], a: usize, m: usize, b: usize) {
        let mut i = m - a;
        let mut j = b - m;
        while i != j {
            if i > j {
                for k in 0..j {
                    d.swap(m - i + k, m + k);
                }
                i -= j;
            } else {
                for k in 0..i {
                    d.swap(m - i + k, m + j - i + k);
                }
                j -= i;
            }
        }
        for k in 0..i {
            d.swap(m - i + k, m + k);
        }
    }
    fn sym_merge(d: &mut [Scored], a: usize, m: usize, b: usize) {
        if m - a == 1 {
            let (mut i, mut j) = (m, b);
            while i < j {
                let h = i + (j - i) / 2;
                if less(&d[h], &d[a]) {
                    i = h + 1;
                } else {
                    j = h;
                }
            }
            for k in a..(i - 1) {
                d.swap(k, k + 1);
            }
            return;
        }
        if b - m == 1 {
            let (mut i, mut j) = (a, m);
            while i < j {
                let h = i + (j - i) / 2;
                if !less(&d[m], &d[h]) {
                    i = h + 1;
                } else {
                    j = h;
                }
            }
            let mut k = m;
            while k > i {
                d.swap(k, k - 1);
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
            if !less(&d[p - c], &d[c]) {
                start = c + 1;
            } else {
                r = c;
            }
        }
        let end = n - start;
        if start < m && m < end {
            rotate(d, start, m, end);
        }
        if a < start && start < mid {
            sym_merge(d, a, start, mid);
        }
        if mid < end && end < b {
            sym_merge(d, mid, end, b);
        }
    }

    let n = data.len();
    let mut block_size = 20usize;
    let (mut a, mut b) = (0usize, block_size);
    while b <= n {
        insertion_sort(data, a, b);
        a = b;
        b += block_size;
    }
    insertion_sort(data, a, n);
    while block_size < n {
        a = 0;
        b = 2 * block_size;
        while b <= n {
            sym_merge(data, a, a + block_size, b);
            a = b;
            b += 2 * block_size;
        }
        let m = a + block_size;
        if m < n {
            sym_merge(data, a, m, n);
        }
        block_size *= 2;
    }
}

#[test]
fn test_exact_top_scores_matches_original_stable_sort() {
    for size in [1usize, 10, 100, 2501] {
        let mut hits: Vec<Scored> = (0..size)
            .map(|i| Scored {
                id: format!("{:08}", size - i),
                score: ((i * 7919) % 53) as f64 - 26.0,
            })
            .collect();

        for exceptional in [
            f64::INFINITY,
            f64::from_bits(1),
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            hits[size / 2].score = exceptional;
            let mut want = hits.clone();
            ref_go_slice_stable_sort(&mut want);

            if !exceptional.is_nan() {
                let mut std_sorted = hits.clone();
                std_sorted.sort_by(|a, b| {
                    b.score
                        .partial_cmp(&a.score)
                        .unwrap()
                        .then_with(|| a.id.cmp(&b.id))
                });
                let want_ids_all: Vec<&str> = want.iter().map(|h| h.id.as_str()).collect();
                let std_ids_all: Vec<&str> = std_sorted.iter().map(|h| h.id.as_str()).collect();
                assert_eq!(want_ids_all, std_ids_all);
            }

            for limit in [0usize, 1, 10, 200] {
                let got = rank(hits.clone(), limit);
                let take = limit.min(want.len());
                let expected_ids: Vec<String> =
                    want[..take].iter().map(|h| h.id.clone()).collect();
                assert_eq!(
                    got, expected_ids,
                    "size={size} limit={limit} exceptional={exceptional}"
                );
            }
        }
    }
}

#[test]
fn test_prepared_vector_configuration_isolation() {
    let server = MockHttpEmbedServer::spawn(|method, path, body| {
        if method != "POST" || path != "/api/embed" {
            return Err(format!("unexpected {method} {path}"));
        }
        let model = body["model"].as_str().unwrap_or("");
        let inputs = body["input"]
            .as_array()
            .ok_or_else(|| "missing input".to_string())?;
        let mut values = Vec::with_capacity(inputs.len());
        for raw in inputs {
            let text = raw.as_str().unwrap_or("");
            let mut x = 1.0f64;
            if !text.starts_with("q:") {
                let reverse = text.starts_with("b:") != (model == "reverse");
                if text.ends_with("beta") != reverse {
                    x = -1.0;
                }
            }
            values.push(vec![x, 0.0]);
        }
        Ok(values)
    });

    let (s, _dir) = open_test_store("vec-cfg-isolation");
    s.put(PutRequest {
        upsert: vec![sample("a", "alpha"), sample("b", "beta")],
        ..Default::default()
    })
    .expect("put");
    let cache = s.enable_fresh_query_cache();

    let runs = [
        ("normal", "a:", vec!["a", "b"]),
        ("normal", "b:", vec!["b", "a"]),
        ("reverse", "a:", vec!["b", "a"]),
        ("normal", "a:", vec!["a", "b"]),
    ];

    for (step, (model, prefix, want_ids)) in runs.iter().enumerate() {
        let cfg = EmbeddingConfig {
            url: server.url.clone(),
            model: (*model).to_string(),
            query_prefix: "q:".to_string(),
            document_prefix: (*prefix).to_string(),
        };
        let mut input = JsonMap::new();
        input.insert("query".to_string(), json!("needle"));
        input.insert("match".to_string(), json!("hybrid"));
        let got = s
            .query(QueryRequest {
                input,
                embedding: Some(cfg),
                ..Default::default()
            })
            .expect("hybrid query");
        assert_eq!(&got.ids, want_ids, "step {step} model={model} prefix={prefix}");

        // Verify QuerySelection retains at most 2 prepared vector configurations (evicting oldest on step 2 & 3).
        let sel = cache
            .mu
            .lock()
            .all_selection
            .as_ref()
            .expect("all_selection")
            .clone();
        let inner = sel.inner.lock();
        let expected_slots = (step + 1).min(2);
        assert_eq!(
            inner.vector_order.len(),
            expected_slots,
            "2-slot vector_order bound violated at step {step}"
        );
        assert_eq!(inner.vectors.len(), expected_slots);
    }

    s.close().expect("close");
}

// =============================== 8. scale_horizon_bench_test.go ===============================

fn make_scale_texts(count: usize) -> Vec<String> {
    (0..count)
        .map(|i| match i % 5 {
            0 => format!(
                "HttpServer deployment batch-{i:04} local_cache auth-token read:scope enabled SQLite and PostgreSQL with gRPC canarytoken check at ./internal/horizon/store/hz_views.go by @horizon_team https://mnemon.dev/spec/{i} 《分布式记忆架构》 灰度发布比例 10% 确认 ⺀𰀀 İskender"
            ),
            1 => format!(
                "Session turn {i:04}: 核心存储引擎完成二级缓存收敛与索引扫描，批次延迟保持稳定，流水线验证正常通过，系统吞吐量满足预期基线要求。"
            ),
            2 => format!(
                "Architecture note {i:04} discussing Athena and OptMem memory consolidation over immutable timeline snapshots without regex overhead or quadratic loops."
            ),
            3 => format!(
                "Incident review {i:04}: primary cluster experienced write amplification during timeline projection; resolved by batching SQLite statements and reusing maps."
            ),
            _ => format!(
                "研发周报 {i:04}：完成 TypeScript 前端渲染与 Go 后端检索链路联调，确认回滚预案与监控告警阈值设置完毕。"
            ),
        })
        .collect()
}

#[test]
fn test_unicode_codepoint_tokenization_sweep_and_scale_bench_invariants() {
    let ref_latin = regex::Regex::new(r"[a-z0-9]+(?:[-_:][a-z0-9]+)*").expect("latin regex");

    // Independent reference port of Go `scale_horizon_bench_test.go` `refLexicalTokens`.
    let ref_lexical_tokens = |text: &str| -> Vec<String> {
        let norm = go_strings_to_lower(&text.replace('\u{0130}', "i\u{0307}"));
        let mut out: Vec<String> = ref_latin
            .find_iter(&norm)
            .map(|m| m.as_str().to_string())
            .collect();
        let chars: Vec<char> = text.chars().collect();
        let mut start = 0usize;
        while start < chars.len() {
            if !is_han_rune(chars[start]) {
                start += 1;
                continue;
            }
            let mut end = start + 1;
            while end < chars.len() && is_han_rune(chars[end]) {
                end += 1;
            }
            let run: String = chars[start..end].iter().collect();
            let units: Vec<u16> = run.encode_utf16().collect();
            if units.len() == 1 {
                out.push(run);
            }
            for i in 0..units.len().saturating_sub(1) {
                let u0 = units[i];
                let u1 = units[i + 1];
                let s0 = (0xD800..=0xDFFF).contains(&u0);
                let s1 = (0xD800..=0xDFFF).contains(&u1);
                if s0 != s1 || (s0 && (u0 >= 0xDC00 || u1 < 0xDC00)) {
                    out.push(format!("\x00{u0:04x}{u1:04x}"));
                } else {
                    out.push(String::from_utf16(&[u0, u1]).expect("valid utf16 pair"));
                }
            }
            start = end;
        }
        out
    };

    // Independent reference port of Go `scale_horizon_bench_test.go` `refStoreTokens`.
    let ref_store_tokens = |text: &str| -> Vec<String> {
        let norm = go_strings_to_lower(&text.replace('\u{0130}', "i\u{0307}"));
        let mut out: Vec<String> = ref_latin
            .find_iter(&norm)
            .map(|m| m.as_str().to_string())
            .collect();
        let chars: Vec<char> = text.chars().collect();
        let mut start = 0usize;
        while start < chars.len() {
            if !is_han_rune(chars[start]) {
                start += 1;
                continue;
            }
            let mut end = start + 1;
            while end < chars.len() && is_han_rune(chars[end]) {
                end += 1;
            }
            if end - start == 1 {
                out.push(chars[start].to_string());
            }
            for i in start..(end - 1) {
                out.push(chars[i..i + 2].iter().collect());
            }
            start = end;
        }
        out
    };

    // 1. Verify all 29 benchmark & Unicode/entity samples from `scale_horizon_bench_test.go`.
    let mut samples = make_scale_texts(25);
    samples.extend([
        String::new(),
        "İstanbul İskender WİTH foo-İbar İ-bar Kelvin AK-47".to_string(),
        "汉字 猫 ⺀𰀀 𰀀𰀁 auth-token_v2:read".to_string(),
        "École русский カタカナ 한국어 --- ___ ::: a-b_c:d-".to_string(),
        "HttpServer HTTPServer FastAPI gRPC SQL IN THE ./cmd/root.go a.go b.go /etc/config.yml https://a.co/x?y=1) @alice_1 @a 《书名》 「引用《内嵌》」".to_string(),
    ]);

    let known_sample: HashMap<String, bool> = HashMap::from([
        ("Athena".to_string(), true),
        ("OptMem".to_string(), true),
        ("canarytoken".to_string(), true),
        ("FastAPI".to_string(), true),
    ]);

    for s in &samples {
        assert_eq!(
            lexical_tokens(s),
            ref_lexical_tokens(s),
            "lexical_tokens mismatch on {s:?}"
        );
        assert_eq!(
            tokens(s),
            ref_store_tokens(s),
            "tokens mismatch on {s:?}"
        );
        let plain_ents = extract_entities(s);
        let idx_ents = extract_entities_indexed(s, &known_sample);
        for e in &plain_ents {
            assert!(
                idx_ents.contains(e),
                "ExtractEntitiesIndexed dropped plain entity {e:?} on {s:?}"
            );
        }
    }

    // 2. Full Unicode codepoint sweep `0..=0x10FFFF` (step 17, skipping surrogates `0xD800..=0xDFFF`)
    // on `"a-{cp}:z"`, plus adjacent-Han bigram probe `"a-猫{cp}:z"` for supplementary Han codepoints.
    let mut cp = 0u32;
    let mut tested = 0usize;
    let mut supp_han_tested = 0usize;
    while cp <= 0x10FFFF {
        if !(0xD800..=0xDFFF).contains(&cp) {
            let ch = char::from_u32(cp).expect("valid scalar value");
            let probe = format!("a-{ch}:z");
            let got_tok = tokens(&probe);
            let want_tok = ref_store_tokens(&probe);
            assert_eq!(
                got_tok, want_tok,
                "tokens probe U+{cp:04X} mismatch: got={got_tok:?} want={want_tok:?}"
            );

            let got_lex = lexical_tokens(&probe);
            let want_lex = ref_lexical_tokens(&probe);
            assert_eq!(
                got_lex, want_lex,
                "lexical_tokens probe U+{cp:04X} mismatch: got={got_lex:?} want={want_lex:?}"
            );

            // On single-character `"a-{cp}:z"`, `lexical_tokens` and `tokens` agree (a lone
            // supplementary Han rune encodes to 1 valid UTF-16 surrogate pair -> 1 decoded rune).
            assert_eq!(
                got_lex, got_tok,
                "single-char probe U+{cp:04X} lexical_tokens vs tokens invariant failed"
            );

            // When a supplementary Han rune follows a BMP Han rune (`"a-猫{cp}:z"`), `tokens` emits
            // 1 UTF-8 rune bigram `"猫{cp}"` while `lexical_tokens` emits 2 UTF-16 code-unit bigrams
            // (`"\0732b<hi>"` and `"{cp}"`).
            if cp >= 0x10000 && is_han_rune(ch) {
                let han_probe = format!("a-猫{ch}:z");
                let ht = tokens(&han_probe);
                let hl = lexical_tokens(&han_probe);
                assert_eq!(ht, ref_store_tokens(&han_probe));
                assert_eq!(hl, ref_lexical_tokens(&han_probe));
                assert_eq!(ht, vec!["a".to_string(), "z".to_string(), format!("猫{ch}")]);
                assert_eq!(hl.len(), 4);
                assert!(hl[2].starts_with('\x00'));
                assert_eq!(hl[3], ch.to_string());
                supp_han_tested += 1;
            }
            tested += 1;
        }
        cp += 17;
    }
    assert!(tested > 65_000, "unexpectedly small sweep count: {tested}");
    assert!(
        supp_han_tested > 4_000,
        "expected supplementary Han codepoints in sweep, got {supp_han_tested}"
    );
}

fn make_zipf_scale_texts(count: usize) -> Vec<String> {
    let topics = [
        "storage engine WAL checkpoint compaction throughput latency",
        "distributed consensus lease heartbeat failover quorum election",
        "vector embedding cosine quantization inner product recall",
        "compiler typechecker borrow lifetime monomorphization codegen",
        "kubernetes ingress envoy circuit breaker retry backoff",
        "authentication session token rotation audit policy fence",
        "observability tracing histogram percentile flamegraph allocation",
        "scheduler work-stealing park unpark futex contention queue",
    ];
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = topics[i % topics.len()];
        let extra = if i % 50 == 0 {
            "Athena OptMem canarytoken İskender 分布式记忆架构 灰度发布"
        } else if i % 15 == 0 {
            "HttpServer SQLite FastAPI Service3 İstanbul"
        } else if i % 7 == 0 {
            "SQLite Service1 memory consolidation timeline"
        } else {
            "workspace note record entry revision snapshot"
        };
        out.push(format!(
            "Record #{i:05}: {base}. Context: {extra}. Observed metric={}ms at shard-{}.",
            (i * 13) % 97,
            i % 32
        ));
    }
    out
}

#[test]
fn test_incremental_delta_differential_equivalence_across_appends_updates_deletes_and_reopen() {
    let dir = TempDirGuard::new("inc-diff-oracle");
    let store = open_unified(dir.path(), false).expect("open_unified");
    let _rt = store.start_runtime().expect("start_runtime");

    store
        .register_source(
            None,
            crate::types::RegisterSourceRequest {
                spec: crate::types::SourceSpec {
                    id: "notes".to_string(),
                    kind: "documents".to_string(),
                    name: "Notes".to_string(),
                    consolidation: "background".to_string(),
                    writes: "replace".to_string(),
                    ..Default::default()
                },
                if_version: String::new(),
            },
        )
        .expect("register source");

    let full_policy = IndexPolicy {
        version: 1,
        lexical: true,
        entities: true,
        relations: true,
        temporal: true,
        supersedes: true,
        recency: true,
        traversal: true,
    };

    let texts = make_zipf_scale_texts(60);
    // Initial seed of 40 records with sessions, timestamps, entities, and causal/supersedes links.
    let mut initial_upserts = Vec::with_capacity(40);
    for i in 0..40 {
        let mut data = json!({
            "sourceId": "notes",
            "session": format!("sess-{}", i % 4),
            "eventAt": format!("2026-01-{:02}T12:00:00Z", (i % 28) + 1),
            "entities": [format!("Service{}", i % 7), "İstanbul"],
        });
        if i >= 2 {
            data.as_object_mut().unwrap().insert(
                "links".to_string(),
                json!([{
                    "id": format!("rec-{:04}", i - 2),
                    "version": 1,
                    "type": if i % 2 == 0 { "causal" } else { "entity" },
                    "weight": 0.85
                }]),
            );
        }
        initial_upserts.push(indexed_record(&format!("rec-{i:04}"), &texts[i], data));
    }
    store
        .put(PutRequest {
            upsert: initial_upserts,
            ..Default::default()
        })
        .expect("seed put");
    store.catch_up_lexical().expect("catch up seed");

    // Warm all caches on initial corpus
    let warm_queries = [
        "Why Athena OptMem architecture",
        "HttpServer SQLite canarytoken İskender",
        "分布式记忆架构 灰度发布",
        "Service3 Incident write amplification",
    ];
    for q in warm_queries {
        let _ = store
            .query(index_request(q, Some(full_policy.clone())))
            .expect("warm words+smart-recall");
        let mut bm25_req = index_request(q, Some(full_policy.clone()));
        bm25_req.input.insert("match".to_string(), json!("bm25"));
        let _ = store.query(bm25_req).expect("warm bm25+smart-recall");
    }
    let _ = store
        .adjacent("", Scope::default(), &["rec-0004".to_string()], 2)
        .expect("warm adjacent");

    // Execute 15 mixed delta mutations: pure appends, in-place record updates (version bumps),
    // supersedes claims, source document syncs, and explicit record deletions.
    for step in 0..15usize {
        match step % 3 {
            0 => {
                // Pure append of 2 new records + 1 source document sync
                let id_a = format!("rec-{:04}", 40 + step * 2);
                let id_b = format!("rec-{:04}", 40 + step * 2 + 1);
                let up_a = indexed_record(
                    &id_a,
                    &texts[(40 + step) % texts.len()],
                    json!({
                        "sourceId": "notes",
                        "session": format!("sess-{}", step % 4),
                        "eventAt": format!("2026-03-{:02}T09:00:00Z", (step % 20) + 1),
                        "links": [{"id": "rec-0005", "version": 1, "type": "causal", "weight": 0.9}]
                    }),
                );
                let up_b = indexed_record(
                    &id_b,
                    &format!("UniqueProbe{step} needle Service{} İstanbul", step % 7),
                    json!({
                        "sourceId": "notes",
                        "session": format!("sess-{}", step % 4),
                        "eventAt": format!("2026-04-{:02}T09:00:00Z", (step % 20) + 1),
                        "mnemonSupersedes": {"id": "rec-0001", "version": 1}
                    }),
                );
                store
                    .put(PutRequest {
                        upsert: vec![up_a, up_b],
                        ..Default::default()
                    })
                    .expect("append put");
                let mut sync_req = crate::types::SyncSourceRequest {
                    source_id: "notes".to_string(),
                    upserts: vec![crate::types::PutSourceDocumentRequest {
                        id: format!("doc-{step:03}"),
                        title: format!("Doc {step}"),
                        content: format!("Synced document {step} discussing OptMem and SQLite WAL."),
                        ..Default::default()
                    }],
                    ..Default::default()
                };
                store
                    .sync_source_documents(None, &mut sync_req)
                    .expect("sync_source_documents");
            }
            1 => {
                // Replace an existing record (version bump 1 -> 2)
                let target_idx = 6 + step;
                let mut rep = indexed_record(
                    &format!("rec-{target_idx:04}"),
                    &format!("UpdatedReplacement{step} Athena FastAPI gRPC Service2"),
                    json!({
                        "sourceId": "notes",
                        "session": "sess-1",
                        "eventAt": "2026-05-15T00:00:00Z",
                        "entities": [format!("ReplacedEntity{step}")]
                    }),
                );
                let mut rv: JsonValue = serde_json::from_str(&rep.record_json).unwrap();
                rv["version"] = json!(2);
                rep.record_json = serde_json::to_string(&rv).unwrap();
                store
                    .put(PutRequest {
                        upsert: vec![rep],
                        ..Default::default()
                    })
                    .expect("replace put");
            }
            _ => {
                // Delete an existing record + append 1 new record
                let del_id = format!("rec-{:04}", 20 + step / 3);
                let add_id = format!("rec-extra-{step:03}");
                store
                    .put(PutRequest {
                        upsert: vec![indexed_record(
                            &add_id,
                            &format!("PostDeleteNote{step} 分布式记忆架构 canarytoken"),
                            json!({
                                "sourceId": "notes",
                                "session": "sess-0",
                                "eventAt": "2026-06-01T00:00:00Z"
                            }),
                        )],
                        delete: vec![del_id],
                        ..Default::default()
                    })
                    .expect("delete+append put");
            }
        }

        // Verify both pre-FTS (`match: "words"`) and post-FTS (`catch_up_lexical` + `match: "bm25"`)
        // against a brand-new cold reader/unified Store opened fresh on disk at this exact revision!
        store.catch_up_lexical().expect("catch_up_lexical");
        let cold = open_unified(dir.path(), true).expect("open cold oracle");

        assert_eq!(
            store.get_source(None, "notes").expect("inc get_source"),
            cold.get_source(None, "notes").expect("cold get_source"),
            "step {step} get_source mismatch"
        );
        assert_eq!(
            store.list_sources(None).expect("inc list_sources"),
            cold.list_sources(None).expect("cold list_sources"),
            "step {step} list_sources mismatch"
        );
        assert_eq!(
            store
                .heads(
                    "",
                    Scope {
                        source_ids: vec!["notes".to_string()],
                        ..Default::default()
                    }
                )
                .expect("inc heads"),
            cold.heads(
                "",
                Scope {
                    source_ids: vec!["notes".to_string()],
                    ..Default::default()
                }
            )
            .expect("cold heads"),
            "step {step} heads mismatch"
        );

        for q in [
            "Why Athena OptMem architecture",
            "HttpServer SQLite canarytoken İskender",
            "分布式记忆架构 灰度发布",
            &format!("UniqueProbe{}", (step / 3) * 3),
            &format!("UpdatedReplacement{step} ReplacedEntity{step}"),
            "Synced document WAL",
        ] {
            for mode in ["words", "bm25"] {
                let mut req_q = index_request(q, Some(full_policy.clone()));
                req_q.input.insert("match".to_string(), json!(mode));
                let got_inc = store.query(req_q.clone()).expect("inc query");
                let got_cold = cold.query(req_q).expect("cold query");
                assert_eq!(
                    got_inc, got_cold,
                    "step {step} mode={mode} query={q:?} incremental vs cold mismatch"
                );
            }
            // Plain non-indexed lexical query parity
            let mut plain_req = QueryRequest::default();
            plain_req.input.insert("query".to_string(), json!(q));
            plain_req.input.insert("match".to_string(), json!("words"));
            assert_eq!(
                store.query(plain_req.clone()).expect("inc plain"),
                cold.query(plain_req).expect("cold plain"),
                "step {step} plain words query={q:?} mismatch"
            );
        }

        let probe_adj_ids = vec![
            "rec-0000".to_string(),
            "rec-0004".to_string(),
            "rec-0005".to_string(),
            format!("rec-{:04}", 40 + (step / 3) * 6),
        ];
        assert_eq!(
            store
                .adjacent("", Scope::default(), &probe_adj_ids, 2)
                .expect("inc adjacent"),
            cold.adjacent("", Scope::default(), &probe_adj_ids, 2)
                .expect("cold adjacent"),
            "step {step} adjacent mismatch"
        );
        cold.close().expect("close cold");
    }

    store.close().expect("close store");
}

#[test]
fn test_n_1_10_100_scaling_and_complexity_invariants() {
    let full_policy = IndexPolicy {
        version: 1,
        lexical: true,
        entities: true,
        relations: true,
        temporal: true,
        supersedes: true,
        recency: true,
        traversal: true,
    };

    // Scale across n = 1 (100), n = 10 (1,000), and n = 100 (10,000 in release, 2,500 in debug so debug tests stay sub-second).
    let max_n = if cfg!(debug_assertions) { 2_500 } else { 10_000 };
    let sizes = [100usize, 1_000, max_n];

    for &n in &sizes {
        let texts = make_zipf_scale_texts(n + 16);
        // 1. Direct BM25Index::top & LexicalIndex::search_n equivalence + timing vs full hits()+rank()
        let bm25 = crate::bm25::BM25Index::new(&texts[..n]);
        let sparse_q = "HttpServer canarytoken 分布式记忆架构";
        let t_bm25 = std::time::Instant::now();
        let mut top20 = Vec::new();
        for _ in 0..50 {
            top20 = bm25.top(sparse_q, 20);
        }
        let bm25_top_us = t_bm25.elapsed().as_nanos() as f64 / 50_000.0;
        assert!(!top20.is_empty() && top20.len() <= 20);

        let qdocs: Vec<QueryDoc> = (0..n)
            .map(|i| {
                QueryDoc::new(InternalRecord {
                    id: format!("d-{i:05}"),
                    search_text: texts[i].clone(),
                    ..Default::default()
                })
            })
            .collect();
        let lex = LexicalIndex::new_from_docs(&qdocs);
        let q_str = lower_text("Athena OptMem 灰度发布");
        let t_lex_fast = std::time::Instant::now();
        let mut got_top = Vec::new();
        for _ in 0..50 {
            got_top = lex.search_n(&q_str, 25);
        }
        let lex_top_us = t_lex_fast.elapsed().as_nanos() as f64 / 50_000.0;

        let t_lex_full = std::time::Instant::now();
        let mut want_top = Vec::new();
        for _ in 0..50 {
            want_top = crate::lexical::rank(lex.hits(&q_str), 25);
        }
        let lex_full_us = t_lex_full.elapsed().as_nanos() as f64 / 50_000.0;
        assert_eq!(got_top, want_top, "LexicalIndex top-25 mismatch at N={n}");

        // Also verify dense query (`df == N`) exact top-25 tie-breaking parity
        let dense_q = lower_text("record context observed shard");
        assert_eq!(
            lex.search_n(&dense_q, 25),
            crate::lexical::rank(lex.hits(&dense_q), 25),
            "LexicalIndex dense top-25 mismatch at N={n}"
        );

        // 2. End-to-end Store O(Delta) read-after-write & O(Delta) save_timelines at scale n
        let dir = TempDirGuard::new(&format!("scale-{n}"));
        let store = open_unified(dir.path(), false).expect("open_unified");
        let ov = crate::schema::open_overlay_for_store(&store, dir.path(), false).expect("overlay");
        let _rt = store.start_runtime().expect("start_runtime");

        store
            .register_source(
                Some(&ov),
                crate::types::RegisterSourceRequest {
                    spec: crate::types::SourceSpec {
                        id: "src".to_string(),
                        kind: "documents".to_string(),
                        name: "Src".to_string(),
                        consolidation: "background".to_string(),
                        writes: "replace".to_string(),
                        ..Default::default()
                    },
                    if_version: String::new(),
                },
            )
            .expect("register src");

        // Seed N records in batches
        for start in (0..n).step_by(1000) {
            let end = (start + 1000).min(n);
            let batch: Vec<Upsert> = (start..end)
                .map(|i| {
                    indexed_record(
                        &format!("r-{i:05}"),
                        &texts[i],
                        json!({
                            "sourceId": "src",
                            "session": format!("s-{}", i % 16),
                            "eventAt": format!("2026-02-{:02}T10:00:00Z", (i % 28) + 1)
                        }),
                    )
                })
                .collect();
            store
                .put(PutRequest {
                    upsert: batch,
                    ..Default::default()
                })
                .expect("seed batch");
        }
        store.catch_up_lexical().expect("catch_up seed");

        // Warm query & adjacent caches at size N
        let mut sreq = index_request("Why Athena OptMem SQLite", Some(full_policy.clone()));
        sreq.input.insert("match".to_string(), json!("bm25"));
        sreq.candidate_limit = 50;
        let warm_res = store.query(sreq.clone()).expect("warm query");
        assert!(!warm_res.ids.is_empty());
        let _ = store
            .adjacent("", Scope::default(), &[format!("r-{:05}", n / 2)], 2)
            .expect("warm adjacent");

        // Seed timeline of size min(n, 500 in debug / n in release) and measure full vs O(Delta) 1-fact save
        let tl_items = if cfg!(debug_assertions) { n.min(500) } else { n };
        let mut tl = crate::timelines_ops::empty_timeline_state();
        tl.watermark = n as i64;
        tl.memory.threads.push(crate::types::Thread {
            id: "th-main".to_string(),
            title: "Architecture & Storage".to_string(),
            ..Default::default()
        });
        for i in 0..tl_items {
            let fkey = format!("fact.key.{i:05}");
            tl.memory.fact_order.push(fkey.clone());
            tl.memory.facts.insert(
                fkey,
                vec![crate::types::FactValue {
                    fact_id: String::new(),
                    value: format!("val-{i}"),
                    records: vec![format!("r-{:05}", i % n)],
                    ..Default::default()
                }],
            );
        }
        let t_tl_full = std::time::Instant::now();
        let tok1 = ov
            .save_timelines(Scope::default(), "", tl)
            .expect("initial full save_timelines");
        let tl_full_us = t_tl_full.elapsed().as_micros() as f64;
        let (mut tl_bound, tok1_loaded) = ov
            .load_timelines(Scope::default())
            .expect("load bound timelines");
        assert_eq!(tok1_loaded, tok1);

        // Benchmark O(Delta) read-after-write (5 single-record puts + catch_up + 7-route Smart Recall + adjacent + get_source)
        let t_raw_start = std::time::Instant::now();
        let mut last_qres = QueryResult::default();
        let mut last_new_id = String::new();
        for k in 0..5usize {
            let new_id = format!("r-delta-{n}-{k}");
            store
                .put(PutRequest {
                    upsert: vec![indexed_record(
                        &new_id,
                        &format!("DeltaProbe{k} Athena OptMem SQLite 分布式记忆架构"),
                        json!({
                            "sourceId": "src",
                            "session": "s-0",
                            "eventAt": "2026-07-01T00:00:00Z"
                        }),
                    )],
                    ..Default::default()
                })
                .expect("delta put");
            store.catch_up_lexical().expect("delta catch_up");
            last_qres = store.query(sreq.clone()).expect("delta query");
            assert!(!last_qres.ids.is_empty());
            let adj = store
                .adjacent("", Scope::default(), std::slice::from_ref(&new_id), 1)
                .expect("delta adjacent");
            assert!(!adj.is_empty());
            let src_st = store.get_source(Some(&ov), "src").expect("delta get_source");
            assert_eq!(src_st.records, n + k + 1);
            last_new_id = new_id;
        }
        let raw_avg_us = t_raw_start.elapsed().as_micros() as f64 / 5.0;

        // Compare against cold full-N rebuild oracle (what pre-O(Delta) cache wipe performed on every write!)
        // and simultaneously assert 100% result parity at scale N!
        let cold_oracle = open_unified(dir.path(), true).expect("open cold_oracle");
        let cold_ov =
            crate::schema::open_overlay_for_store(&cold_oracle, dir.path(), true).expect("cold_ov");
        let t_cold_raw = std::time::Instant::now();
        let cold_qres = cold_oracle.query(sreq.clone()).expect("cold query");
        let cold_adj = cold_oracle
            .adjacent("", Scope::default(), std::slice::from_ref(&last_new_id), 1)
            .expect("cold adjacent");
        let cold_src = cold_oracle
            .get_source(Some(&cold_ov), "src")
            .expect("cold get_source");
        let cold_rebuild_us = t_cold_raw.elapsed().as_micros() as f64;
        assert_eq!(last_qres, cold_qres, "7-route query mismatch vs cold at N={n}");
        assert!(!cold_adj.is_empty());
        assert_eq!(cold_src.records, n + 5);

        // Cold timelines JSON decode baseline vs warm load_timelines_arc
        let t_cold_tl_load = std::time::Instant::now();
        let (cold_tl_decoded, _) = cold_ov
            .load_timelines(Scope::default())
            .expect("cold load_timelines");
        let cold_tl_load_us = t_cold_tl_load.elapsed().as_micros() as f64;
        assert_eq!(cold_tl_decoded.memory.facts.len(), tl_items);
        cold_ov.close().expect("close cold_ov");
        cold_oracle.close().expect("close cold_oracle");

        let t_warm_q = std::time::Instant::now();
        for _ in 0..20 {
            let r = store.query(sreq.clone()).expect("warm 7-route query");
            assert!(!r.ids.is_empty());
        }
        let warm_q_us = t_warm_q.elapsed().as_micros() as f64 / 20.0;

        let delta_fkey = format!("fact.key.delta.{n}");
        tl_bound.memory.fact_order.push(delta_fkey.clone());
        tl_bound.memory.facts.insert(
            delta_fkey,
            vec![crate::types::FactValue {
                fact_id: String::new(),
                value: "delta-val".to_string(),
                records: vec!["r-00000".to_string()],
                ..Default::default()
            }],
        );
        let t_tl = std::time::Instant::now();
        let tok2 = ov
            .save_timelines(Scope::default(), &tok1, tl_bound)
            .expect("delta save_timelines");
        let tl_delta_us = t_tl.elapsed().as_micros() as f64;
        assert_ne!(tok1, tok2);

        let t_load_tl = std::time::Instant::now();
        let mut last_arc_tl = None;
        for _ in 0..50 {
            let (arc_tl, ltok) = ov
                .load_timelines_arc(Scope::default())
                .expect("load_timelines_arc");
            assert_eq!(ltok, tok2);
            assert_eq!(arc_tl.memory.facts.len(), tl_items + 1);
            last_arc_tl = Some(arc_tl);
        }
        let load_tl_us = t_load_tl.elapsed().as_nanos() as f64 / 50_000.0;

        // Measure pure hz_* SQLite table projection: O(Delta) diff vs O(N) full wipe+reinsert
        let mut tl_proj_next = (*last_arc_tl.unwrap()).clone();
        let delta2_fkey = format!("fact.key.delta2.{n}");
        tl_proj_next.memory.fact_order.push(delta2_fkey.clone());
        tl_proj_next.memory.facts.insert(
            delta2_fkey,
            vec![crate::types::FactValue {
                fact_id: String::new(),
                value: "delta2-val".to_string(),
                records: vec!["r-00001".to_string()],
                ..Default::default()
            }],
        );
        tl_proj_next
            .bind_identities(Scope::default(), &tok2)
            .expect("bind delta2");
        let (hz_diff_us, hz_full_us) = {
            let mut conn = store.write_db().lock();
            let tx = conn.transaction().expect("tx");
            let t_diff = std::time::Instant::now();
            let pending = crate::timelines_ops::project_timeline_to_hz_in_tx_with_slot(
                &tx,
                Some(store.write_db()),
                &Scope::default(),
                &tok2,
                "tok-sim-next",
                &tl_proj_next,
            )
            .expect("hz diff");
            let diff_us = t_diff.elapsed().as_nanos() as f64 / 1_000.0;
            assert!(pending.is_some());
            let fact_cnt_inc: usize = tx
                .query_row("SELECT count(*) FROM hz_facts", [], |r| r.get(0))
                .expect("count hz_facts");
            assert_eq!(fact_cnt_inc, tl_items + 2);

            let t_full = std::time::Instant::now();
            crate::timelines_ops::project_timeline_to_hz_in_tx(
                &tx,
                &Scope::default(),
                &tl_proj_next,
            )
            .expect("hz full");
            let full_us = t_full.elapsed().as_nanos() as f64 / 1_000.0;
            let fact_cnt_full: usize = tx
                .query_row("SELECT count(*) FROM hz_facts", [], |r| r.get(0))
                .expect("count hz_facts full");
            assert_eq!(fact_cnt_full, tl_items + 2);
            tx.rollback().expect("rollback sim");
            (diff_us, full_us)
        };

        eprintln!(
            "[perf-hz-store N={n:>5}] \
             BM25::top20={bm25_top_us:.1}us | \
             Lex::search25={lex_top_us:.1}us (vs full={lex_full_us:.1}us) | \
             RAW_delta={raw_avg_us:.1}us (vs cold={cold_rebuild_us:.1}us) | \
             warm_7route={warm_q_us:.1}us | \
             hz_proj_diff={hz_diff_us:.1}us (vs full_wipe={hz_full_us:.1}us) | \
             save_timelines={tl_delta_us:.1}us (vs full={tl_full_us:.1}us) | \
             load_tl_arc={load_tl_us:.2}us (vs cold={cold_tl_load_us:.1}us)"
        );

        ov.close().expect("close ov");
        store.close().expect("close store");
    }
}

#[test]
fn test_round2_progressive_fts_limit_cold_bm25_fast_raw_and_source_work_in_scope() {
    let dir = TempDirGuard::new("round2-fastpaths");
    let store = open_unified(dir.path(), false).expect("open_unified");
    let ov = crate::schema::open_overlay_for_store(&store, dir.path(), false).expect("overlay");

    for sid in ["src-a", "src-b"] {
        store
            .register_source(
                Some(&ov),
                crate::types::RegisterSourceRequest {
                    spec: crate::types::SourceSpec {
                        id: sid.to_string(),
                        kind: "documents".to_string(),
                        name: sid.to_string(),
                        consolidation: "background".to_string(),
                        writes: "replace".to_string(),
                        ..Default::default()
                    },
                    if_version: String::new(),
                },
            )
            .expect("register source");
    }

    // 1. Insert > 4,200 `memory-document` rows with empty `search_text` + 160 `memory-record` chunk rows
    // so `max_fts_ver - v.docs.len() > 4,096`, exercising progressive `LIMIT` in `native_lexical`
    // and cold direct SQLite FTS5 `try_cold_direct_bm25_query`.
    for batch_start in (0..4_200usize).step_by(1_050) {
        let docs: Vec<Upsert> = (batch_start..batch_start + 1_050)
            .map(|i| {
                let raw = json!({
                    "id": format!("doc-parent-{i:04}"),
                    "kind": "memory-document",
                    "scope": "global",
                    "state": "active",
                    "version": 1,
                    "title": format!("Doc {i}"),
                    "content": "Large raw document payload skipped by FastRawRecordJson IgnoredAny",
                    "data": {
                        "sourceId": if i % 2 == 0 { "src-a" } else { "src-b" },
                        "deleted": i % 97 == 0,
                        "lines": [1, 2, 3, 4],
                    },
                    "createdAt": "2026-10-19T00:00:00Z"
                });
                Upsert {
                    record_json: raw.to_string(),
                    search_text: String::new(),
                    vector_text: String::new(),
                }
            })
            .collect();
        store
            .put(PutRequest {
                upsert: docs,
                ..Default::default()
            })
            .expect("put memory-document batch");
    }

    let texts = make_zipf_scale_texts(180);
    let chunks_first: Vec<Upsert> = (0..120usize)
        .map(|i| {
            let sid = if i % 3 == 0 { "src-b" } else { "src-a" };
            let raw = json!({
                "id": format!("chunk-{i:04}"),
                "kind": "memory-record",
                "scope": "global",
                "state": "active",
                "version": 1,
                "title": format!("Chunk {i}"),
                "content": texts[i],
                "data": {
                    "sourceId": sid,
                    "documentID": format!("doc-parent-{i:04}"),
                    "session": format!("sess-{}", i % 8),
                    "entities": [format!("Ent{}", i % 11), "Athena"],
                    "eventAt": format!("2026-03-{:02}T12:00:00Z", (i % 28) + 1),
                },
                "createdAt": "2026-10-19T00:00:00Z"
            });
            Upsert {
                record_json: raw.to_string(),
                search_text: texts[i].clone(),
                vector_text: texts[i].clone(),
            }
        })
        .collect();
    let hist_rev = store
        .put(PutRequest {
            upsert: chunks_first,
            ..Default::default()
        })
        .expect("put first chunks");

    let chunks_second: Vec<Upsert> = (120..160usize)
        .map(|i| {
            let sid = if i % 2 == 0 { "src-a" } else { "src-b" };
            let raw = json!({
                "id": format!("chunk-{i:04}"),
                "kind": "memory-record",
                "scope": "global",
                "state": "active",
                "version": 1,
                "title": format!("Chunk {i}"),
                "content": format!("{} RareBeaconToken", texts[i]),
                "data": {
                    "sourceId": sid,
                    "session": format!("sess-{}", i % 8),
                    "eventAt": "2026-04-15T08:30:00Z",
                },
                "createdAt": "2026-10-19T00:00:00Z"
            });
            let st = format!("{} RareBeaconToken", texts[i]);
            Upsert {
                record_json: raw.to_string(),
                search_text: st.clone(),
                vector_text: st,
            }
        })
        .collect();
    let latest_rev = store
        .put(PutRequest {
            upsert: chunks_second,
            ..Default::default()
        })
        .expect("put second chunks");

    // Build FTS5 and compute exact unoptimized full-scan FTS5 oracle (`candidate_limit: 0` -> no `LIMIT`),
    // then verify BOTH warm progressive-LIMIT `native_lexical` AND cold direct SQLite FTS5 `try_cold_direct_bm25_query`!
    store.enable_fresh_query_cache();
    store.build_lexical().expect("build_lexical");
    let make_bm25_req = |q: &str, lim: usize, scope: Scope, rev: &str| {
        let mut req = QueryRequest {
            revision: rev.to_string(),
            scope,
            candidate_limit: lim,
            ..Default::default()
        };
        req.input.insert("query".to_string(), json!(q));
        req.input.insert("match".to_string(), json!("bm25"));
        req
    };

    let probes = [
        ("Athena OptMem SQLite", 15usize, Scope::default()),
        ("RareBeaconToken HttpServer", 10usize, Scope::default()),
        (
            "Athena RareBeaconToken 分布式记忆架构",
            25usize,
            Scope {
                source_ids: vec!["src-a".to_string()],
                ..Default::default()
            },
        ),
        ("record context observed shard", 50usize, Scope::default()),
    ];
    let mut unbounded_fts_expected = Vec::new();
    for (q, lim, sc) in &probes {
        let mut full_res = store
            .query(make_bm25_req(q, 0, sc.clone(), ""))
            .expect("unbounded FTS5 bm25 oracle");
        full_res.ids.truncate(*lim);
        unbounded_fts_expected.push(full_res);
    }
    let mut hist_expected = store
        .query(make_bm25_req(
            "Athena RareBeaconToken",
            0,
            Scope::default(),
            &hist_rev,
        ))
        .expect("unbounded historical FTS5 bm25 oracle");
    hist_expected.ids.truncate(20);

    for ((q, lim, sc), want) in probes.iter().zip(unbounded_fts_expected.iter()) {
        let got_warm = store
            .query(make_bm25_req(q, *lim, sc.clone(), ""))
            .expect("warm progressive-limit FTS bm25");
        assert_eq!(
            &got_warm, want,
            "warm progressive-limit FTS mismatch for query={q:?} limit={lim}"
        );
    }
    let got_warm_hist = store
        .query(make_bm25_req(
            "Athena RareBeaconToken",
            20,
            Scope::default(),
            &hist_rev,
        ))
        .expect("warm historical FTS bm25");
    assert_eq!(got_warm_hist, hist_expected);

    // Reopen completely cold store and verify `try_cold_direct_bm25_query` matches 100%
    // WITHOUT initializing `LiveCorpusState` into RAM!
    let cold_direct = open_unified(dir.path(), true).expect("open cold_direct");
    assert!(
        !cold_direct.index_state.live_corpus.lock().initialized,
        "cold_direct must start with uninitialized LiveCorpusState"
    );
    for ((q, lim, sc), want) in probes.iter().zip(unbounded_fts_expected.iter()) {
        let got_cold = cold_direct
            .query(make_bm25_req(q, *lim, sc.clone(), ""))
            .expect("cold direct FTS5 bm25");
        assert_eq!(
            &got_cold, want,
            "cold direct FTS5 bm25 mismatch for query={q:?} limit={lim}"
        );
    }
    assert!(
        !cold_direct.index_state.live_corpus.lock().initialized,
        "try_cold_direct_bm25_query must not materialize LiveCorpusState on cold bounded bm25 queries"
    );
    // Also verify historical pinned revision on cold store matches 100%
    let got_cold_hist = cold_direct
        .query(make_bm25_req(
            "Athena RareBeaconToken",
            20,
            Scope::default(),
            &hist_rev,
        ))
        .expect("cold historical bm25");
    assert_eq!(got_cold_hist, hist_expected);
    assert!(
        !cold_direct.index_state.live_corpus.lock().initialized,
        "cold historical direct FTS5 bm25 must also stay zero-corpus"
    );
    cold_direct.close().expect("close cold_direct");

    // 2. Verify `FastRawRecordJson` vs `QueryDoc::from_record_and_value` across edge cases
    for raw_payload in [
        json!({
            "id": "fr-1",
            "kind": "memory-document",
            "content": "huge ignored content ".repeat(64),
            "data": {
                "sourceId": "src-a",
                "deleted": 1,
                "session": "s-main",
                "entities": ["Athena", "SQLite"],
                "aliases": ["OptMem"],
                "eventAt": "2026-05-01T10:20:30Z",
                "links": [{"id": "chunk-0001", "version": 1, "type": "causal", "weight": 0.8}],
                "mnemonSupersedes": {"id": "chunk-0000", "version": 1}
            }
        }),
        json!({
            "id": "fr-2",
            "kind": "memory-document",
            "data": {"sourceId": "src-b", "deleted": 0, "documentID": "doc-42", "date": "2026-05-02"}
        }),
        json!({
            "id": "fr-3",
            "kind": "note",
            "data": {"deleted": true, "entities": "non-array-triggers-fallback"}
        }),
    ] {
        let raw_str = raw_payload.to_string();
        let base_rec = InternalRecord {
            seq: 999_001,
            id: raw_payload["id"].as_str().unwrap().to_string(),
            version_id: 1,
            kind: raw_payload["kind"].as_str().unwrap().to_string(),
            scope: "global".to_string(),
            state: "active".to_string(),
            content: "large content".to_string(),
            search_text: "Athena OptMem test".to_string(),
            created_at: "2026-05-01T00:00:00Z".to_string(),
            ..Default::default()
        };
        let d_fast = QueryDoc::from_record_and_raw(base_rec.clone(), &raw_str);
        let d_val = QueryDoc::from_record_and_value(base_rec, &raw_payload);
        assert_eq!(d_fast.is_deleted_doc(), d_val.is_deleted_doc());
        assert_eq!(d_fast.session_key(), d_val.session_key());
        assert_eq!(
            d_fast.record().data.get("sourceId"),
            d_val.record().data.get("sourceId")
        );
    }

    // 3. Verify `Store::source_work_in_scope`, `source_values("memory-source", "")`,
    // and `reconcile_source_memory` against reference `heads` + `source_work_for_targets` & cold store!
    let (_, fast_src_vals) = store
        .source_values("", "memory-source", "")
        .expect("fast source_values");
    assert_eq!(fast_src_vals.len(), 2);

    let mut base_tl = crate::timelines_ops::empty_timeline_state();
    // Add one valid pending item, one stale pending item, one settled processed item, and one stale processed item
    let (rev_check, all_heads) = store.heads("", Scope::default()).expect("all heads");
    assert_eq!(rev_check, latest_rev);
    let h0 = all_heads
        .iter()
        .find(|h| h.id == "chunk-0000")
        .expect("chunk-0000 head")
        .clone();
    let h1 = all_heads
        .iter()
        .find(|h| h.id == "chunk-0001")
        .expect("chunk-0001 head")
        .clone();
    base_tl.pending.push(crate::types::PendingRecord {
        id: h0.id.clone(),
        version: h0.version,
        source_id: h0.source_id.clone(),
        ..Default::default()
    });
    base_tl.pending.push(crate::types::PendingRecord {
        id: "non-existent-pending".to_string(),
        version: 1,
        source_id: "src-a".to_string(),
        ..Default::default()
    });
    base_tl.source_processed.insert(
        h1.id.clone(),
        crate::types::SourceProgress {
            version: h1.version,
            checkpoint: 0,
            event_at: "2026-03-02T12:00:00Z".to_string(),
            ..Default::default()
        },
    );
    base_tl.source_processed.insert(
        "stale-deleted-id".to_string(),
        crate::types::SourceProgress {
            version: 1,
            checkpoint: 0,
            event_at: "2026-03-01T00:00:00Z".to_string(),
            ..Default::default()
        },
    );

    for target_set in [
        HashMap::from([("src-a".to_string(), true)]),
        HashMap::from([("src-b".to_string(), true), ("src-a".to_string(), false)]),
        HashMap::new(),
    ] {
        let mut st_fast = base_tl.clone();
        let mut st_ref = base_tl.clone();
        let (got_rev, got_fresh) = store
            .source_work_in_scope(Scope::default(), &mut st_fast, &target_set)
            .expect("source_work_in_scope");
        let (ref_rev, ref_heads) = store.heads("", Scope::default()).expect("ref heads");
        let ref_fresh = store
            .source_work_for_targets(&ref_rev, &ref_heads, &mut st_ref, &target_set)
            .expect("source_work_for_targets");
        assert_eq!(got_rev, ref_rev);
        assert_eq!(got_fresh, ref_fresh, "fresh heads mismatch for {target_set:?}");
        assert_eq!(st_fast.pending, st_ref.pending);
        assert_eq!(st_fast.source_processed, st_ref.source_processed);
        assert_eq!(st_fast.source_checkpoints, st_ref.source_checkpoints);
        assert_eq!(st_fast.source_dirty, st_ref.source_dirty);
    }

    // Verify `reconcile_source_memory` on both unchanged (all cited live) and changed (deleted record) states!
    let mut mem_tl = crate::timelines_ops::empty_timeline_state();
    mem_tl.memory.threads.push(crate::types::Thread {
        id: "th-1".to_string(),
        title: "Thread 1".to_string(),
        ..Default::default()
    });
    mem_tl.memory.fact_order.push("k1".to_string());
    mem_tl.memory.facts.insert(
        "k1".to_string(),
        vec![crate::types::FactValue {
            fact_id: "f1".to_string(),
            value: "v1".to_string(),
            records: vec!["chunk-0001".to_string(), "chunk-0002".to_string()],
            ..Default::default()
        }],
    );
    let h2 = all_heads
        .iter()
        .find(|h| h.id == "chunk-0002")
        .expect("chunk-0002 head")
        .clone();
    mem_tl.source_processed.insert(
        "chunk-0001".to_string(),
        crate::types::SourceProgress {
            version: h1.version,
            checkpoint: 0,
            event_at: "2026-03-02T12:00:00Z".to_string(),
            ..Default::default()
        },
    );
    mem_tl.source_processed.insert(
        "chunk-0002".to_string(),
        crate::types::SourceProgress {
            version: h2.version,
            checkpoint: 0,
            event_at: "2026-03-03T12:00:00Z".to_string(),
            ..Default::default()
        },
    );

    let mut unchanged_tl = mem_tl.clone();
    let t_rec = std::time::Instant::now();
    for _ in 0..50 {
        store
            .reconcile_source_memory(Scope::default(), &mut unchanged_tl)
            .expect("reconcile unchanged");
    }
    let rec_unchanged_us = t_rec.elapsed().as_nanos() as f64 / 50_000.0;
    assert_eq!(unchanged_tl.memory.facts["k1"][0].records.len(), 2);

    let t_sw = std::time::Instant::now();
    let sw_targets = HashMap::from([("src-a".to_string(), true)]);
    for _ in 0..20 {
        let mut st_tmp = base_tl.clone();
        let _ = store
            .source_work_in_scope(Scope::default(), &mut st_tmp, &sw_targets)
            .expect("bench source_work_in_scope");
    }
    let sw_us = t_sw.elapsed().as_nanos() as f64 / 20_000.0;

    let cold_bench = open_unified(dir.path(), true).expect("open cold_bench");
    let t_cold_bm25 = std::time::Instant::now();
    let cold_bm25_res = cold_bench
        .query(make_bm25_req("Athena OptMem SQLite", 15, Scope::default(), ""))
        .expect("bench cold direct bm25");
    let cold_direct_bm25_us = t_cold_bm25.elapsed().as_nanos() as f64 / 1_000.0;
    assert_eq!(cold_bm25_res, unbounded_fts_expected[0]);
    assert!(!cold_bench.index_state.live_corpus.lock().initialized);
    cold_bench.close().expect("close cold_bench");

    eprintln!(
        "[perf-hz-store round2 4360-rows] cold_direct_bm25={cold_direct_bm25_us:.1}us | \
         source_work_in_scope={sw_us:.1}us | reconcile_unchanged={rec_unchanged_us:.2}us"
    );

    // Now cite a missing/deleted record and verify `reconcile_source_memory` prunes identically to a cold store
    mem_tl.memory.facts.get_mut("k1").unwrap()[0]
        .records
        .push("deleted-chunk-9999".to_string());
    let mut fast_pruned = mem_tl.clone();
    let mut cold_pruned = mem_tl;
    store
        .reconcile_source_memory(Scope::default(), &mut fast_pruned)
        .expect("fast reconcile");
    let cold_rec_store = open_unified(dir.path(), true).expect("open cold_rec_store");
    cold_rec_store
        .reconcile_source_memory(Scope::default(), &mut cold_pruned)
        .expect("cold reconcile");
    assert_eq!(fast_pruned.memory.facts, cold_pruned.memory.facts);
    cold_rec_store.close().expect("close cold_rec_store");

    ov.close().expect("close ov");
    store.close().expect("close store");
}
