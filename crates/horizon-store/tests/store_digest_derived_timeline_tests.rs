use horizon_store::digest::{finish_digest, recompute_digest_count, resume_digest, GoSha256};
    use horizon_store::{
    compare_event_at, current_fact_index, decode_conversation_archive, decode_record,
    empty_timeline_state, load_evidence, normalize_fact_value_chain, open, open_overlay,
    open_overlay_for_store, open_unified, overlay_path, pack_conversation,
    project_timeline_memory, sqlite_uri, sqlite_uri_for_host, write, AppendStreamRequest,
    AttachRecordsRequest, ConversationMessage, ConversationRequest, DerivedMetadata, Directive,
    Event, FactValue, GetRequest, IndexPolicy, Link, OperationStatus, OperationStep,
    PendingRecord, PutRequest, PutSourceDocumentRequest, QueryRequest,
    RegisterSourceRequest, Scope, SourceSpec, Store, StoreError, SyncSourceRequest, Thread,
    TimelineMemory, Upsert, WriteRequest, EMPTY_REVISION, TARGET_SOURCE_SEARCH,
};
use rusqlite::{params, Connection, OpenFlags};
use serde_json::{json, Value as JsonValue};
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let path = std::env::temp_dir().join(format!("hz-sddt-{prefix}-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn sample(id: &str, content: &str) -> Upsert {
    let raw = format!(
        r#"{{"id":"{id}","kind":"progress","title":"Title","content":{content_json},"scope":"global","state":"active","data":{{"status":null}},"createdAt":"2026-10-18T00:00:00.000Z"}}"#,
        content_json = serde_json::to_string(content).unwrap()
    );
    Upsert {
        record_json: raw,
        search_text: format!("Title\n{content}\n{{\"status\":null}}"),
        vector_text: content.to_string(),
    }
}

fn indexed_record(id: &str, text: &str, data: Option<JsonValue>) -> Upsert {
    let raw = json!({
        "id": id,
        "kind": "note",
        "scope": "global",
        "state": "active",
        "version": 1,
        "title": id,
        "content": text,
        "data": data.unwrap_or(JsonValue::Null),
        "createdAt": "2026-10-19T00:00:00Z"
    });
    Upsert {
        record_json: raw.to_string(),
        search_text: text.to_string(),
        vector_text: text.to_string(),
    }
}

fn versioned_record(id: &str, text: &str, version: i32, data: Option<JsonValue>) -> Upsert {
    let mut u = indexed_record(id, text, data);
    let mut v: JsonValue = serde_json::from_str(&u.record_json).unwrap();
    v["version"] = json!(version);
    u.record_json = serde_json::to_string(&v).unwrap();
    u
}

fn index_request(query: &str, policy: Option<IndexPolicy>) -> QueryRequest {
    let mut input = serde_json::Map::new();
    input.insert("query".to_string(), json!(query));
    input.insert("match".to_string(), json!("words"));
    QueryRequest {
        input,
        index: policy,
        ..Default::default()
    }
}

fn full_digest(raws: &[String]) -> String {
    horizon_safety::sha256_hex(&format!("[{}]", raws.join(",")))
}

fn base64_encode_std(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn state_of(prefix: &str) -> String {
    let mut h = GoSha256::new();
    h.update(prefix.as_bytes());
    base64_encode_std(&h.marshal_binary())
}

fn meta_row(store: &Store, key: &str) -> Option<String> {
    let conn = store.write_db().lock();
    conn.query_row("SELECT value FROM meta WHERE key=?1", params![key], |r| {
        r.get(0)
    })
    .ok()
}

fn set_meta_row(store: &Store, key: &str, value: &str) {
    let conn = store.write_db().lock();
    conn.execute(
        "INSERT INTO meta VALUES(?1,?2) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        params![key, value],
    )
    .expect("set meta row");
}

fn delete_meta_rows(store: &Store, keys: &[&str]) {
    let conn = store.write_db().lock();
    for k in keys {
        conn.execute("DELETE FROM meta WHERE key=?1", params![k])
            .expect("delete meta row");
    }
}

fn current_raws(store: &Store) -> Vec<String> {
    store
        .get(GetRequest::default())
        .expect("get current snapshot")
        .records
}

fn put_checked(store: &Store, req: PutRequest<'_>, want_loads: u64) -> (String, Vec<String>) {
    let before = recompute_digest_count();
    let hash = store.put(req).expect("put succeeded");
    let got_loads = recompute_digest_count() - before;
    assert_eq!(
        got_loads, want_loads,
        "Put reloaded current records {got_loads} times, want {want_loads}"
    );
    let raws = current_raws(store);
    let want = full_digest(&raws);
    assert_eq!(hash, want, "Put digest mismatch vs full recomputation");
    assert_eq!(meta_row(store, "digest").as_deref(), Some(hash.as_str()));
    let snap = store
        .get(GetRequest {
            revision: hash.clone(),
            ids: None,
        })
        .expect("get by digest");
    assert_eq!(snap.revision, hash);
    assert_eq!(snap.records, raws);
    let rev_num = meta_row(store, "revision").expect("meta revision");
    assert_eq!(
        meta_row(store, "digest/state-revision").as_deref(),
        Some(rev_num.as_str())
    );
    let want_state = state_of(&format!("[{}", raws.join(",")));
    assert_eq!(
        meta_row(store, "digest/state").as_deref(),
        Some(want_state.as_str())
    );
    (hash, raws)
}

// ============================================================================
// Suite B1: store_test.go, write_revision_test.go, sequence_test.go,
//           isolation_test.go, wal_contention_test.go, sqlite_uri_test.go
// ============================================================================

#[test]
fn test_versions_cas_and_order() {
    let tmp = TempDir::new("cas");
    let s = open(tmp.path(), false).expect("open");
    let a = sample("a", "one");
    let b = sample("b", "two");
    let first = s
        .put(PutRequest {
            upsert: vec![a.clone(), b.clone()],
            ..Default::default()
        })
        .expect("first put");
    let second = s
        .put(PutRequest {
            expected_revision: Some(first.clone()),
            upsert: vec![sample("a", "updated")],
            delete: vec!["b".to_string()],
            ..Default::default()
        })
        .expect("second put");
    let stale = s.put(PutRequest {
        expected_revision: Some(first.clone()),
        delete: vec!["a".to_string()],
        ..Default::default()
    });
    assert!(matches!(stale, Err(StoreError::Conflict)), "stale CAS: {stale:?}");

    let old = s
        .get(GetRequest {
            revision: first.clone(),
            ids: None,
        })
        .expect("old snapshot");
    assert_eq!(old.records, vec![a.record_json.clone(), b.record_json.clone()]);

    let c = sample("c", "three");
    s.put(PutRequest {
        expected_revision: Some(second),
        upsert: vec![b.clone(), c.clone()],
        ..Default::default()
    })
    .expect("third put");

    let current = s.get(GetRequest::default()).expect("current snapshot");
    let ids: Vec<String> = current
        .records
        .iter()
        .map(|raw| {
            serde_json::from_str::<JsonValue>(raw).unwrap()["id"]
                .as_str()
                .unwrap()
                .to_string()
        })
        .collect();
    assert_eq!(ids, vec!["a", "b", "c"]);
    let expected_digest = horizon_safety::sha256_hex(&format!(
        "[{},{},{}]",
        sample("a", "updated").record_json,
        b.record_json,
        c.record_json
    ));
    assert_eq!(current.revision, expected_digest);
    s.close().unwrap();
}

#[test]
fn test_rollback_and_readonly() {
    let tmp = TempDir::new("rollback");
    let s = open(tmp.path(), false).expect("open");
    let first = s
        .put(PutRequest {
            upsert: vec![sample("a", "one")],
            ..Default::default()
        })
        .expect("put a");
    let bad = s.put(PutRequest {
        delete: vec!["a".to_string()],
        upsert: vec![Upsert {
            record_json: "invalid".to_string(),
            ..Default::default()
        }],
        ..Default::default()
    });
    assert!(bad.is_err(), "malformed write must fail and rollback");
    s.close().unwrap();

    let ro = open(tmp.path(), true).expect("open readonly");
    let got = ro.get(GetRequest::default()).expect("ro get");
    assert_eq!(got.revision, first);
    assert_eq!(got.records.len(), 1);
    let ro_put = ro.put(PutRequest::default());
    assert!(matches!(ro_put, Err(StoreError::ReadOnly(_))));
    ro.close().unwrap();
}

#[test]
fn test_opaque_extra_properties_cannot_override_metadata() {
    let tmp = TempDir::new("opaque");
    let s = open(tmp.path(), false).expect("open");
    let mut value = sample("a", "one");
    value.record_json = format!(
        r#"{},"ID":"other","State":"deleted","Data":{{"status":"wrong"}},"Raw":"opaque","SearchText":"wrong","VectorText":"wrong","Seq":999}}"#,
        value.record_json.trim_end_matches('}')
    );
    let rev = s
        .put(PutRequest {
            upsert: vec![value.clone()],
            ..Default::default()
        })
        .expect("put");
    let got = s
        .get(GetRequest {
            revision: rev.clone(),
            ids: None,
        })
        .expect("get");
    assert_eq!(got.records, vec![value.record_json]);

    let mut input = serde_json::Map::new();
    input.insert("query".to_string(), json!("one"));
    input.insert("match".to_string(), json!("words"));
    input.insert("status".to_string(), JsonValue::Null);
    let res = s
        .query(QueryRequest {
            revision: rev,
            input,
            ..Default::default()
        })
        .expect("query");
    assert_eq!(res.ids, vec!["a"]);
    s.close().unwrap();
}

#[test]
fn test_heads_expose_write_revision_independently_of_version_identity_and_attachment_scope() {
    let tmp = TempDir::new("heads");
    let s = open_unified(tmp.path(), false).expect("open unified");
    let rt = s.start_runtime().expect("start runtime");

    let first = s
        .put(PutRequest {
            upsert: vec![sample("a", "one"), sample("b", "two")],
            ..Default::default()
        })
        .expect("first put");
    let (_, before) = s.heads(&first, Scope::default()).expect("heads first");
    assert_eq!(before.len(), 2);
    assert_ne!(before[0].version, before[1].version);
    assert_eq!(before[0].write_revision, before[1].write_revision);
    assert!(before[0].write_revision > 0);

    s.put(PutRequest {
        upsert: vec![sample("a", "updated")],
        ..Default::default()
    })
    .expect("second put");
    let (_, current) = s.heads("", Scope::default()).expect("heads current");
    assert_eq!(current.len(), 2);
    assert!(current[0].write_revision > current[1].write_revision);
    assert_ne!(current[0].version, before[0].version);

    let (_, pinned) = s.heads(&first, Scope::default()).expect("heads pinned");
    assert_eq!(pinned, before);

    // Part A #1 regression: Store::heads with active cross-source attachment must not deadlock
    // on single-connection stores (or unified stores with warm QueryCache) and must include
    // attached records under target source scope.
    let ov = open_overlay_for_store(&s, tmp.path(), false).expect("overlay");
    for src_id in ["origin-src", "target-src"] {
        s.register_source(
            Some(&ov),
            RegisterSourceRequest {
                spec: SourceSpec {
                    id: src_id.to_string(),
                    name: src_id.to_string(),
                    format: "text".to_string(),
                    writes: "replace".to_string(),
                    consolidation: "manual".to_string(),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .expect("register source");
    }
    let origin_doc = s
        .put_source_document(&mut PutSourceDocumentRequest {
            source_id: "origin-src".to_string(),
            id: "doc-origin".to_string(),
            content: "Attached cross-source evidence chunk".to_string(),
            ..Default::default()
        })
        .expect("put origin doc");
    let attached_chunk_id = origin_doc.records[0].id.clone();
    s.attach_source_records(&mut AttachRecordsRequest {
        target_source_id: "target-src".to_string(),
        origin_source_id: "origin-src".to_string(),
        record_ids: vec![attached_chunk_id.clone()],
        mandatory: true,
        ..Default::default()
    })
    .expect("attach record");

    let (_, target_heads) = s
        .heads(
            "",
            Scope {
                source_ids: vec!["target-src".to_string()],
                ..Default::default()
            },
        )
        .expect("heads with attachment scope");
    assert!(
        target_heads.iter().any(|h| h.id == attached_chunk_id),
        "expected attached chunk {attached_chunk_id} in target-src heads: {target_heads:?}"
    );

    // Also test on a single-connection 3-DB split Store (`open(dir, false)`) where holding
    // `read_conn()` across `resolve_effective_scope` previously self-deadlocked `parking_lot::Mutex`!
    let split_tmp = TempDir::new("heads-split");
    let split_store = open(split_tmp.path(), false).expect("open split");
    split_store
        .register_source(
            None,
            RegisterSourceRequest {
                spec: SourceSpec {
                    id: "s1".to_string(),
                    writes: "replace".to_string(),
                    consolidation: "manual".to_string(),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
    split_store
        .register_source(
            None,
            RegisterSourceRequest {
                spec: SourceSpec {
                    id: "s2".to_string(),
                    writes: "replace".to_string(),
                    consolidation: "manual".to_string(),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
    let d1 = split_store
        .put_source_document(&mut PutSourceDocumentRequest {
            source_id: "s1".to_string(),
            id: "d1".to_string(),
            content: "Split store cross-source record".to_string(),
            ..Default::default()
        })
        .unwrap();
    split_store
        .attach_source_records(&mut AttachRecordsRequest {
            target_source_id: "s2".to_string(),
            origin_source_id: "s1".to_string(),
            record_ids: vec![d1.records[0].id.clone()],
            ..Default::default()
        })
        .unwrap();
    let (_, split_heads) = split_store
        .heads(
            "",
            Scope {
                source_ids: vec!["s2".to_string()],
                ..Default::default()
            },
        )
        .expect("split store heads must not deadlock");
    assert_eq!(split_heads.len(), 1);
    assert_eq!(split_heads[0].id, d1.records[0].id);

    split_store.close().unwrap();
    rt.stop();
    s.close().unwrap();
}

#[test]
fn test_sequence_order_version_bump_large_batch_and_historical() {
    let tmp = TempDir::new("seq");
    let s = open(tmp.path(), false).expect("open");
    let first = s
        .put(PutRequest {
            upsert: vec![
                indexed_record("z", "z", None),
                indexed_record("a", "a", None),
            ],
            ..Default::default()
        })
        .expect("first put");
    s.put(PutRequest {
        upsert: vec![indexed_record("m", "m", None)],
        ..Default::default()
    })
    .expect("put m");
    s.put(PutRequest {
        upsert: vec![versioned_record("z", "z changed", 2, None)],
        ..Default::default()
    })
    .expect("update z");

    let got = s
        .sequence(
            "",
            &[
                "m".to_string(),
                "a".to_string(),
                "z".to_string(),
                "missing".to_string(),
            ],
        )
        .expect("sequence current");
    assert_eq!(got.len(), 3);
    assert!(got["z"] < got["a"] && got["a"] < got["m"]);

    let hist = s
        .sequence(&first, &["m".to_string(), "a".to_string()])
        .expect("sequence historical");
    assert_eq!(hist.len(), 1);
    assert!(hist["a"] > 0);

    assert!(s.sequence("nonsense", &["a".to_string()]).is_err());

    // >500 IDs batching check
    let mut bulk = Vec::with_capacity(620);
    let mut query_ids = Vec::with_capacity(625);
    for i in 0..620 {
        let id = format!("bulk-{i:04}");
        bulk.push(indexed_record(&id, "payload", None));
        query_ids.push(id);
    }
    query_ids.push("never-existed".to_string());
    s.put(PutRequest {
        upsert: bulk,
        ..Default::default()
    })
    .expect("bulk put");
    let bulk_seq = s.sequence("", &query_ids).expect("bulk sequence >500");
    assert_eq!(bulk_seq.len(), 620);
    assert!(bulk_seq["bulk-0000"] < bulk_seq["bulk-0619"]);
    s.close().unwrap();
}

#[test]
fn test_existing_memory_database_unchanged() {
    let tmp = TempDir::new("iso");
    let legacy_path = tmp.path().join("mnemon.db");
    {
        let uri = sqlite_uri(&legacy_path.to_string_lossy(), [] as [(&str, &str); 0]);
        let conn = Connection::open_with_flags(
            &uri,
            OpenFlags::SQLITE_OPEN_READ_WRITE
                | OpenFlags::SQLITE_OPEN_CREATE
                | OpenFlags::SQLITE_OPEN_URI,
        )
        .expect("open legacy mnemon.db");
        conn.execute_batch(
            "CREATE TABLE memories(id TEXT PRIMARY KEY, content TEXT); PRAGMA user_version = 7;",
        )
        .expect("seed legacy");
    }
    let bytes_before = fs::read(&legacy_path).expect("read before");
    let s = open(tmp.path(), false).expect("open store");
    s.get(GetRequest::default()).expect("get");
    s.close().expect("close");
    let bytes_after = fs::read(&legacy_path).expect("read after");
    assert_eq!(bytes_before, bytes_after, "legacy mnemon.db bytes changed");
    assert!(tmp.path().join("records.db").exists());
}

#[test]
fn test_unified_horizon_db_wal_contention() {
    let tmp = TempDir::new("wal");
    let st = open_unified(tmp.path(), false).expect("open unified");
    let ov = open_overlay_for_store(&st, tmp.path(), false).expect("open overlay");

    let (wdb, rdb_opt) = st.aux_db(true).expect("aux_db").expect("some aux");
    let rdb = rdb_opt.expect("unified reader pool");
    {
        let conn = wdb.lock();
        let mode: String = conn
            .query_row("PRAGMA journal_mode;", [], |r| r.get(0))
            .expect("journal_mode");
        assert_eq!(mode.to_ascii_lowercase(), "wal");
    }

    st.register_source(
        Some(&ov),
        RegisterSourceRequest {
            spec: SourceSpec {
                id: "wal-src".to_string(),
                name: "WAL Contention Source".to_string(),
                format: "text".to_string(),
                writes: "replace".to_string(),
                consolidation: "background".to_string(),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .expect("register source");

    st.sync_source_documents(
        Some(&ov),
        &mut SyncSourceRequest {
            source_id: "wal-src".to_string(),
            upserts: vec![PutSourceDocumentRequest {
                id: "doc-seed".to_string(),
                title: "Seed Doc".to_string(),
                content: "Initial deterministic WAL seed content for reader verification."
                    .to_string(),
                ..Default::default()
            }],
            ..Default::default()
        },
    )
    .expect("seed sync");

    let seed_view_payload = |gen_num: i64| -> String {
        json!({
            "id": "wal-view",
            "generation": gen_num,
            "version": format!("search:gen-{gen_num}"),
            "items": [
                {"id": "item-1", "content": format!("Coherent snapshot generation {gen_num}")}
            ]
        })
        .to_string()
    };
    {
        let conn = wdb.lock();
        conn.execute(
            "INSERT INTO views(id, scope, token, payload) VALUES (?1, ?2, ?3, ?4)",
            params!["wal-view", "src:wal-src", "rev-1", seed_view_payload(1)],
        )
        .expect("seed view");
    }

    let busy_errors = Arc::new(AtomicI64::new(0));
    let other_errors = Arc::new(AtomicI64::new(0));
    let torn_reads = Arc::new(AtomicI64::new(0));
    let read_lats = Arc::new(Mutex::new(Vec::<u128>::new()));
    let iterations = 25usize;

    let record_err = |msg: String, busy: &AtomicI64, other: &AtomicI64| {
        let lower = msg.to_ascii_lowercase();
        if lower.contains("sqlite_busy")
            || lower.contains("database is locked")
            || lower.contains("busy")
        {
            busy.fetch_add(1, AtomicOrdering::Relaxed);
        } else {
            other.fetch_add(1, AtomicOrdering::Relaxed);
        }
    };

    let mut handles = Vec::new();

    // 1. 3 concurrent /sources/sync writers
    for worker_id in 0..3 {
        let st_c = st.clone();
        let ov_c = ov.clone();
        let busy_c = Arc::clone(&busy_errors);
        let other_c = Arc::clone(&other_errors);
        handles.push(std::thread::spawn(move || {
            for i in 0..iterations {
                let doc_id = format!("doc-w{worker_id}-{}", i % 6);
                let res = st_c.sync_source_documents(
                    Some(&ov_c),
                    &mut SyncSourceRequest {
                        source_id: "wal-src".to_string(),
                        upserts: vec![PutSourceDocumentRequest {
                            id: doc_id,
                            title: format!("Worker {worker_id} Iter {i}"),
                            content: format!(
                                "Concurrent WAL sync payload worker={worker_id} iter={i} token=horizon_wal_{i}"
                            ),
                            ..Default::default()
                        }],
                        ..Default::default()
                    },
                );
                if let Err(e) = res {
                    if matches!(e, StoreError::SourceConflict | StoreError::Conflict) {
                        continue;
                    }
                    record_err(e.to_string(), &busy_c, &other_c);
                }
            }
        }));
    }

    // 2. 2 concurrent Overlay::save_timelines CAS writers
    let timeline_seq = Arc::new(AtomicI64::new(0));
    for worker_id in 0..2 {
        let ov_c = ov.clone();
        let seq_c = Arc::clone(&timeline_seq);
        let busy_c = Arc::clone(&busy_errors);
        let other_c = Arc::clone(&other_errors);
        handles.push(std::thread::spawn(move || {
            for _ in 0..iterations {
                let prev_token = match ov_c.timelines_payload(Scope::default()) {
                    Ok(Some((_, tok))) => tok,
                    Ok(None) => String::new(),
                    Err(e) => {
                        record_err(e.to_string(), &busy_c, &other_c);
                        continue;
                    }
                };
                let seq = seq_c.fetch_add(1, AtomicOrdering::Relaxed) + 1;
                let mut state = empty_timeline_state();
                state.watermark = seq;
                state.source_processed.insert(
                    "doc-seed".to_string(),
                    horizon_store::SourceProgress {
                        version: seq,
                        checkpoint: 1,
                        ..Default::default()
                    },
                );
                state.memory.threads = vec![Thread {
                    id: "T1".to_string(),
                    title: "WAL Contention".to_string(),
                    ..Default::default()
                }];
                state.memory.events = vec![Event {
                    thread: "T1".to_string(),
                    date: "2026-03-15".to_string(),
                    text: format!("Consolidated batch worker={worker_id} seq={seq}"),
                    records: vec!["doc-seed".to_string()],
                    ..Default::default()
                }];
                state.memory.facts.insert(
                    "wal_status".to_string(),
                    vec![FactValue {
                        value: format!("healthy-{seq}"),
                        date: "2026-03-15".to_string(),
                        records: vec!["doc-seed".to_string()],
                        ..Default::default()
                    }],
                );
                state.memory.fact_order = vec!["wal_status".to_string()];
                if let Err(e) = ov_c.save_timelines(Scope::default(), &prev_token, state) {
                    let msg = e.to_string();
                    if msg.contains("timelines state changed concurrently") {
                        continue;
                    }
                    record_err(msg, &busy_c, &other_c);
                }
            }
        }));
    }

    // 3. 2 concurrent View CAS writers
    for worker_id in 0..2 {
        let wdb_c = Arc::clone(&wdb);
        let busy_c = Arc::clone(&busy_errors);
        let other_c = Arc::clone(&other_errors);
        handles.push(std::thread::spawn(move || {
            for i in 0..iterations {
                let conn = wdb_c.lock();
                let row: Result<(String, String), _> = conn.query_row(
                    "SELECT token, payload FROM views WHERE id = ?1 AND scope = ?2",
                    params!["wal-view", "src:wal-src"],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                );
                let (cur_token, cur_raw) = match row {
                    Ok(v) => v,
                    Err(e) => {
                        record_err(e.to_string(), &busy_c, &other_c);
                        continue;
                    }
                };
                let cur_gen = serde_json::from_str::<JsonValue>(&cur_raw)
                    .ok()
                    .and_then(|v| v["generation"].as_i64())
                    .unwrap_or(1);
                let next_gen = cur_gen + 1;
                let next_token = format!("rev-{worker_id}-{i}-{next_gen}");
                let payload = json!({
                    "id": "wal-view",
                    "generation": next_gen,
                    "version": format!("search:gen-{next_gen}"),
                    "items": [{"id": "item-1", "content": format!("Coherent snapshot generation {next_gen}")}]
                })
                .to_string();
                if let Err(e) = conn.execute(
                    "UPDATE views SET token = ?1, payload = ?2 WHERE id = ?3 AND scope = ?4 AND token = ?5",
                    params![next_token, payload, "wal-view", "src:wal-src", cur_token],
                ) {
                    record_err(e.to_string(), &busy_c, &other_c);
                }
            }
        }));
    }

    // 4. 2 concurrent operations & ops_steps state writers
    for worker_id in 0..2 {
        let st_c = st.clone();
        let busy_c = Arc::clone(&busy_errors);
        let other_c = Arc::clone(&other_errors);
        handles.push(std::thread::spawn(move || {
            for i in 0..iterations {
                let op_id = format!("op-wal-w{worker_id}-{i}");
                match st_c.create_or_get_operation(
                    OperationStatus {
                        op_id: op_id.clone(),
                        target_kind: TARGET_SOURCE_SEARCH.to_string(),
                        target_id: "wal-src".to_string(),
                        request_digest: format!("digest-{op_id}"),
                        ..Default::default()
                    },
                    false,
                ) {
                    Ok((_, true)) => {}
                    Ok((_, false)) => {
                        record_err("unexpected existing op".to_string(), &busy_c, &other_c);
                        continue;
                    }
                    Err(e) => {
                        record_err(e.to_string(), &busy_c, &other_c);
                        continue;
                    }
                }
                if let Err(e) = st_c.prepare_operation_step(
                    &op_id,
                    OperationStep {
                        index: 0,
                        kind: "jev".to_string(),
                        reserved_cost: 0.01,
                        currency: "USD".to_string(),
                        watermark: "rev:1".to_string(),
                        ..Default::default()
                    },
                ) {
                    record_err(e.to_string(), &busy_c, &other_c);
                    continue;
                }
                let mut wm = BTreeMap::new();
                wm.insert("wal-src".to_string(), "rev:1".to_string());
                if let Err(e) =
                    st_c.settle_operation_step(&op_id, 0, 0.004, "USD", "rev:1", Some(&wm))
                {
                    record_err(e.to_string(), &busy_c, &other_c);
                    continue;
                }
                if let Err(e) = st_c.complete_operation(&op_id, "v1", r#"{"ok":true}"#, Some(&wm)) {
                    record_err(e.to_string(), &busy_c, &other_c);
                }
            }
        }));
    }

    // 5. 8 concurrent WAL pool readers
    for _ in 0..8 {
        let st_c = st.clone();
        let ov_c = ov.clone();
        let rdb_c = Arc::clone(&rdb);
        let busy_c = Arc::clone(&busy_errors);
        let other_c = Arc::clone(&other_errors);
        let torn_c = Arc::clone(&torn_reads);
        let lats_c = Arc::clone(&read_lats);
        handles.push(std::thread::spawn(move || {
            let mut local = Vec::with_capacity(iterations * 3);
            for i in 0..(iterations * 2) {
                let t0 = Instant::now();
                let res = rdb_c.acquire().and_then(|conn| {
                    conn.query_row(
                        "SELECT payload FROM views WHERE id = ?1 AND scope = ?2",
                        params!["wal-view", "src:wal-src"],
                        |r| r.get::<_, String>(0),
                    )
                    .map_err(StoreError::from)
                });
                local.push(t0.elapsed().as_nanos());
                match res {
                    Ok(raw) => {
                        let ok = serde_json::from_str::<JsonValue>(&raw)
                            .ok()
                            .is_some_and(|v| {
                                v["id"].as_str() == Some("wal-view")
                                    && v["generation"].as_i64().unwrap_or(0) >= 1
                                    && v["items"].as_array().is_some_and(|a| a.len() == 1)
                            });
                        if !ok {
                            torn_c.fetch_add(1, AtomicOrdering::Relaxed);
                        }
                    }
                    Err(e) => record_err(e.to_string(), &busy_c, &other_c),
                }
                if i % 3 == 0 {
                    let t1 = Instant::now();
                    if let Err(e) = st_c.list_sources(Some(&ov_c)) {
                        record_err(e.to_string(), &busy_c, &other_c);
                    }
                    local.push(t1.elapsed().as_nanos());
                }
                if i % 4 == 0 {
                    let t2 = Instant::now();
                    if let Err(e) = rdb_c.acquire().and_then(|conn| {
                        conn.query_row("SELECT COUNT(*) FROM hz_records", [], |r| {
                            r.get::<_, i64>(0)
                        })
                        .map_err(StoreError::from)
                    }) {
                        record_err(e.to_string(), &busy_c, &other_c);
                    }
                    local.push(t2.elapsed().as_nanos());
                }
            }
            lats_c.lock().unwrap().extend(local);
        }));
    }

    for h in handles {
        h.join().expect("worker panicked");
    }

    assert_eq!(busy_errors.load(AtomicOrdering::Relaxed), 0);
    assert_eq!(other_errors.load(AtomicOrdering::Relaxed), 0);
    assert_eq!(torn_reads.load(AtomicOrdering::Relaxed), 0);
    let mut lats = read_lats.lock().unwrap().clone();
    assert!(!lats.is_empty());
    lats.sort_unstable();
    let p99 = Duration::from_nanos(lats[lats.len() * 99 / 100] as u64);
    assert!(
        p99 <= Duration::from_millis(500),
        "read p99 exceeded 500ms: {p99:?}"
    );
    ov.close().unwrap();
    st.close().unwrap();
}

#[test]
fn test_sqlite_uri_windows_posix_and_special_path_open() {
    let uri_params = [
        ("_pragma", "busy_timeout(10000)"),
        ("mode", "ro"),
        ("immutable", "1"),
    ];
    let uri_query = "?_pragma=busy_timeout%2810000%29&immutable=1&mode=ro";

    for (path, want) in [
        (r"C:\a\b.db", "file:///C:/a/b.db"),
        (r"c:\a\b.db", "file:///c:/a/b.db"),
        (
            r"C:\Users\runneradmin\AppData\Local\Temp\TestOpen123\001\budget.db",
            "file:///C:/Users/runneradmin/AppData/Local/Temp/TestOpen123/001/budget.db",
        ),
        (
            r"D:\Program Files\100%\a b.db",
            "file:///D:/Program%20Files/100%25/a%20b.db",
        ),
        ("C:/a/b.db", "file:///C:/a/b.db"),
        (r"C:\a/b\c.db", "file:///C:/a/b/c.db"),
        (r"\\server\share\dir\a.db", "file:////server/share/dir/a.db"),
        (
            r"\\server\my share\a b.db",
            "file:////server/my%20share/a%20b.db",
        ),
        (
            r"E:\q#x&y=1+2;3\a.db",
            "file:///E:/q%23x&y=1+2;3/a.db",
        ),
        (r"C:\用户\a.db", "file:///C:/%E7%94%A8%E6%88%B7/a.db"),
    ] {
        assert_eq!(
            sqlite_uri_for_host(path, true, uri_params),
            format!("{want}{uri_query}"),
            "windows path {path}"
        );
        assert_eq!(
            sqlite_uri_for_host(path, true, [] as [(&str, &str); 0]),
            want,
            "windows path without params {path}"
        );
    }

    // POSIX paths byte-for-byte parity (including relative paths, ?, #, %, spaces, non-ASCII)
    assert_eq!(
        sqlite_uri_for_host(
            "/var/lib/mnemon-aml/1/data/users/k/records.db",
            false,
            [("_pragma", "busy_timeout(10000)"), ("_txlock", "immediate")]
        ),
        "file:///var/lib/mnemon-aml/1/data/users/k/records.db?_pragma=busy_timeout%2810000%29&_txlock=immediate"
    );
    assert_eq!(
        sqlite_uri_for_host("/var/lib/mnemon-aml/1/data/users/k/records.db", false, uri_params),
        format!("file:///var/lib/mnemon-aml/1/data/users/k/records.db{uri_query}")
    );
    assert_eq!(
        sqlite_uri_for_host(
            "/tmp/my dir/100%/model-budget.db",
            false,
            [("_pragma", "busy_timeout(10000)")]
        ),
        "file:///tmp/my%20dir/100%25/model-budget.db?_pragma=busy_timeout%2810000%29"
    );
    assert_eq!(
        sqlite_uri_for_host("/tmp/a?b#c.db", false, [] as [(&str, &str); 0]),
        "file:///tmp/a%3Fb%23c.db"
    );
    assert_eq!(
        sqlite_uri_for_host("rel/x.db", false, [] as [(&str, &str); 0]),
        "file://rel/x.db"
    );
    assert_eq!(
        sqlite_uri_for_host("", false, [] as [(&str, &str); 0]),
        "file:"
    );

    // SQLite's URI parser accepts Windows URIs and fails at file open (SQLITE_CANTOPEN = 14)
    for win_path in [
        r"C:\no-such-dir\sqlite uri\100%\a.db",
        r"\\no-such-host\share\a b.db",
    ] {
        let dsn = sqlite_uri_for_host(win_path, true, uri_params);
        let err = Connection::open_with_flags(
            &dsn,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI,
        )
        .expect_err("non-existent windows path should fail with CANTOPEN");
        match err {
            rusqlite::Error::SqliteFailure(ffi, _) => {
                assert_eq!(
                    ffi.extended_code & 0xff,
                    rusqlite::ffi::SQLITE_CANTOPEN,
                    "expected SQLITE_CANTOPEN for {dsn}, got {ffi:?}"
                );
            }
            other => panic!("unexpected error for {dsn}: {other:?}"),
        }
    }

    // Real filesystem open & immutable read-only enforcement on path containing URI special chars
    let tmp = TempDir::new("uri");
    let special_name = if cfg!(windows) {
        "a b%c#d&e=f+g;h 用户"
    } else {
        "a b%c#d&e=f+g;h 用户?i"
    };
    let sub = tmp.path().join(special_name);
    fs::create_dir_all(&sub).expect("mkdir special");
    let db_path = sub.join("x.db");
    let write_uri = sqlite_uri(&db_path.to_string_lossy(), [] as [(&str, &str); 0]);
    {
        let wconn = Connection::open_with_flags(
            &write_uri,
            OpenFlags::SQLITE_OPEN_READ_WRITE
                | OpenFlags::SQLITE_OPEN_CREATE
                | OpenFlags::SQLITE_OPEN_URI,
        )
        .expect("open write uri");
        wconn
            .execute_batch("CREATE TABLE t(x TEXT); INSERT INTO t VALUES ('kept');")
            .expect("seed table");
    }
    assert!(db_path.exists(), "URI wrote to wrong path");

    let ro_uri = sqlite_uri(
        &db_path.to_string_lossy(),
        [("mode", "ro"), ("immutable", "1")],
    );
    let rconn = Connection::open_with_flags(
        &ro_uri,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI,
    )
    .expect("open ro uri");
    let got: String = rconn
        .query_row("SELECT x FROM t", [], |r| r.get(0))
        .expect("read kept");
    assert_eq!(got, "kept");
    let write_attempt = rconn.execute("INSERT INTO t VALUES ('refused')", []);
    assert!(
        write_attempt
            .unwrap_err()
            .to_string()
            .to_ascii_lowercase()
            .contains("readonly"),
        "mode=ro connection must refuse writes"
    );
}

// ============================================================================
// Suite B2: digest_test.go & derived_test.go
// ============================================================================

#[test]
fn test_digest_matches_full_recompute_400_steps_all_64_block_offsets() {
    let tmp = TempDir::new("digest-prop");
    let s = open(tmp.path(), false).expect("open");

    // Deterministic xorshift64* PRNG so all 64 SHA-256 block offsets are hit deterministically.
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_usize = |bound: usize| -> usize {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        ((seed.wrapping_mul(0x2545_F491_4F6C_DD1D)) as usize) % bound
    };

    let mut live: Vec<String> = Vec::new();
    let mut gone: Vec<String> = Vec::new();
    let (mut fresh, mut updates, mut deletes, mut revived) = (0usize, 0usize, 0usize, 0usize);
    let mut offsets = [false; 64];
    let mut last_hash = String::new();

    for step in 0..400 {
        let mut req = PutRequest::default();
        let mut want_loads = 0u64;
        let roll = next_usize(100);
        if roll < 70 || live.is_empty() {
            let n = 1 + next_usize(5);
            for _ in 0..n {
                let id = if !gone.is_empty() && next_usize(4) == 0 {
                    let k = next_usize(gone.len());
                    revived += 1;
                    gone.remove(k)
                } else {
                    let id = format!("r{fresh:04}");
                    fresh += 1;
                    id
                };
                let rep = "é日".repeat(next_usize(40));
                live.push(id.clone());
                req.upsert.push(sample(&id, &format!("step {step} {rep}")));
            }
        } else if roll < 85 {
            let idx = next_usize(live.len());
            let rep = "é日".repeat(next_usize(40));
            req.upsert
                .push(sample(&live[idx], &format!("step {step} {rep}")));
            if next_usize(3) == 0 {
                let id = format!("r{fresh:04}");
                fresh += 1;
                let rep2 = "é日".repeat(next_usize(40));
                live.push(id.clone());
                req.upsert.push(sample(&id, &format!("step {step} {rep2}")));
            }
            want_loads = 1;
            updates += 1;
        } else {
            let k = next_usize(live.len());
            let removed = live.remove(k);
            req.delete.push(removed.clone());
            gone.push(removed);
            if next_usize(3) == 0 {
                let n = 1 + next_usize(2);
                for _ in 0..n {
                    let id = format!("r{fresh:04}");
                    fresh += 1;
                    let rep = "é日".repeat(next_usize(40));
                    live.push(id.clone());
                    req.upsert.push(sample(&id, &format!("step {step} {rep}")));
                }
            }
            want_loads = 1;
            deletes += 1;
        }
        if step == 0 {
            want_loads = 1;
        }
        let (hash, raws) = put_checked(&s, req, want_loads);
        last_hash = hash;
        let prefix_len = 1 + raws.iter().map(|r| r.len()).sum::<usize>() + raws.len().saturating_sub(1);
        offsets[prefix_len % 64] = true;
    }

    assert!(updates > 0 && deletes > 0 && revived > 0);
    let hit_offsets = offsets.iter().filter(|&&b| b).count();
    assert_eq!(
        hit_offsets, 64,
        "expected all 64 SHA-256 block offsets covered, hit {hit_offsets}"
    );
    let snap = s.get(GetRequest::default()).unwrap();
    assert_eq!(snap.revision, last_hash);
    assert_eq!(snap.records.len(), live.len());
    s.close().unwrap();
}

#[test]
fn test_append_does_not_load_all_records_and_boundary_sizes_and_rollover() {
    let tmp = TempDir::new("digest-append");
    let s = open(tmp.path(), false).expect("open");
    put_checked(
        &s,
        PutRequest {
            upsert: vec![sample("seed", "first")],
            ..Default::default()
        },
        1,
    );
    for i in 0..10 {
        put_checked(
            &s,
            PutRequest {
                upsert: vec![sample(&format!("a{i}"), "appended")],
                ..Default::default()
            },
            0,
        );
    }
    for (idx, sz) in [0usize, 1, 63, 64, 65, 127, 128, 5000].into_iter().enumerate() {
        put_checked(
            &s,
            PutRequest {
                upsert: vec![sample(&format!("bnd{idx}"), &"x".repeat(sz))],
                ..Default::default()
            },
            0,
        );
    }
    put_checked(
        &s,
        PutRequest {
            upsert: vec![sample("a3", "updated")],
            ..Default::default()
        },
        1,
    );
    put_checked(
        &s,
        PutRequest {
            delete: vec!["a4".to_string()],
            ..Default::default()
        },
        1,
    );
    put_checked(
        &s,
        PutRequest {
            delete: vec!["never-written".to_string()],
            ..Default::default()
        },
        1,
    );
    put_checked(
        &s,
        PutRequest {
            upsert: vec![sample("a4", "back")],
            ..Default::default()
        },
        0,
    );
    put_checked(
        &s,
        PutRequest {
            upsert: vec![sample("b", "appended")],
            ..Default::default()
        },
        0,
    );

    // Simulated >= (1<<61)-1 byte length state triggers safe full recompute fallback instead of wrapping!
    let mut fake = GoSha256::new();
    fake.update(b"[");
    let mut marshaled = fake.marshal_binary();
    let near_max: u64 = (1u64 << 61) - 1;
    marshaled[100..108].copy_from_slice(&near_max.to_be_bytes());
    set_meta_row(&s, "digest/state", &base64_encode_std(&marshaled));
    put_checked(
        &s,
        PutRequest {
            upsert: vec![sample("after-rollover", "recomputed safely")],
            ..Default::default()
        },
        1,
    );
    s.close().unwrap();
}

#[test]
fn test_digest_resumes_after_old_writer_and_bad_states_and_other_revisions() {
    // 1. Resumes after old writer (missing state keys & stale earlier revision keys)
    for mode in ["missing_keys", "earlier_revision_state"] {
        let tmp = TempDir::new(mode);
        let s = open(tmp.path(), false).unwrap();
        for id in ["a", "b", "c"] {
            s.put(PutRequest {
                upsert: vec![sample(id, "before")],
                ..Default::default()
            })
            .unwrap();
        }
        if mode == "missing_keys" {
            delete_meta_rows(&s, &["digest/state", "digest/state-revision"]);
        } else {
            let st_val = meta_row(&s, "digest/state").unwrap();
            let rev_val = meta_row(&s, "digest/state-revision").unwrap();
            s.put(PutRequest {
                upsert: vec![sample("older-build", "wrote this revision")],
                ..Default::default()
            })
            .unwrap();
            set_meta_row(&s, "digest/state", &st_val);
            set_meta_row(&s, "digest/state-revision", &rev_val);
        }
        put_checked(
            &s,
            PutRequest {
                upsert: vec![sample("d", "after")],
                ..Default::default()
            },
            1,
        );
        put_checked(
            &s,
            PutRequest {
                upsert: vec![sample("e", "after")],
                ..Default::default()
            },
            0,
        );
        s.close().unwrap();
    }

    // 2. Self-check rejects bad state (all 5 cases from digest_test.go)
    for bad_kind in 0..5 {
        let tmp = TempDir::new("bad-state");
        let s = open(tmp.path(), false).unwrap();
        for id in ["a", "b", "c"] {
            s.put(PutRequest {
                upsert: vec![sample(id, "before")],
                ..Default::default()
            })
            .unwrap();
        }
        let raws = current_raws(&s);
        let bad_state = match bad_kind {
            0 => state_of(r#"[{"id":"elsewhere"},{"id":"else"}"#),
            1 => state_of(&format!("[{}", raws[..raws.len() - 1].join(","))),
            2 => "!!not base64!!".to_string(),
            3 => base64_encode_std(b"short"),
            _ => String::new(),
        };
        set_meta_row(&s, "digest/state", &bad_state);
        put_checked(
            &s,
            PutRequest {
                upsert: vec![sample("d", "after")],
                ..Default::default()
            },
            1,
        );
        put_checked(
            &s,
            PutRequest {
                upsert: vec![sample("e", "after")],
                ..Default::default()
            },
            0,
        );
        s.close().unwrap();
    }

    // 3. Ignores state of another revision (current - 1, current + 1, "x")
    for delta in ["minus", "plus", "nan"] {
        let tmp = TempDir::new("other-rev");
        let s = open(tmp.path(), false).unwrap();
        for id in ["a", "b", "c"] {
            s.put(PutRequest {
                upsert: vec![sample(id, "before")],
                ..Default::default()
            })
            .unwrap();
        }
        let cur: i64 = meta_row(&s, "revision").unwrap().parse().unwrap();
        let label = match delta {
            "minus" => (cur - 1).to_string(),
            "plus" => (cur + 1).to_string(),
            _ => "x".to_string(),
        };
        set_meta_row(&s, "digest/state-revision", &label);
        put_checked(
            &s,
            PutRequest {
                upsert: vec![sample("d", "after")],
                ..Default::default()
            },
            1,
        );
        put_checked(
            &s,
            PutRequest {
                upsert: vec![sample("e", "after")],
                ..Default::default()
            },
            0,
        );
        s.close().unwrap();
    }
}

#[test]
fn test_digest_append_to_emptied_store_verbatim_ts_golden_reopen_and_errors() {
    // 1. Append to emptied store
    {
        let tmp = TempDir::new("emptied");
        let s = open(tmp.path(), false).unwrap();
        let b = sample("b", "first after empty");
        let c = sample("c", "second");
        s.put(PutRequest {
            upsert: vec![sample("a", "to be deleted")],
            ..Default::default()
        })
        .unwrap();
        let emptied = s
            .put(PutRequest {
                delete: vec!["a".to_string()],
                ..Default::default()
            })
            .unwrap();
        assert_eq!(emptied, EMPTY_REVISION);
        let (h0, _) = put_checked(&s, PutRequest::default(), 0);
        assert_eq!(h0, EMPTY_REVISION);
        let (h1, _) = put_checked(
            &s,
            PutRequest {
                upsert: vec![b.clone()],
                ..Default::default()
            },
            0,
        );
        assert_eq!(h1, horizon_safety::sha256_hex(&format!("[{}]", b.record_json)));
        let (h2, _) = put_checked(
            &s,
            PutRequest {
                upsert: vec![c.clone()],
                ..Default::default()
            },
            0,
        );
        assert_eq!(
            h2,
            horizon_safety::sha256_hex(&format!("[{},{}]", b.record_json, c.record_json))
        );
        let (h3, _) = put_checked(&s, PutRequest::default(), 0);
        assert_eq!(h3, h2);
        put_checked(
            &s,
            PutRequest {
                upsert: vec![sample("d", "after the empty Put")],
                ..Default::default()
            },
            0,
        );
        s.close().unwrap();
    }

    // 2. Verbatim RecordJSON hashing (including unpaired UTF-16 surrogate \ud800, \u2028, surrounding whitespace)
    {
        let tmp = TempDir::new("verbatim");
        let s = open(tmp.path(), false).unwrap();
        let seed = sample("seed", "first");
        s.put(PutRequest {
            upsert: vec![seed.clone()],
            ..Default::default()
        })
        .unwrap();
        let mut sent = vec![seed.record_json];

        let raw_surrogate = r#" {"id":"odd0","kind":"progress","title":"Title","content":"tab\there \u0000 \ud800","scope":"global","state":"active","data":{"status":null},"createdAt":"2026-10-18T00:00:00.000Z"} "#;
        let u0 = Upsert {
            record_json: format!(" \n\t{raw_surrogate}\r\n "),
            search_text: "Title\ntab\there".to_string(),
            vector_text: "tab\there".to_string(),
        };
        sent.push(u0.record_json.clone());
        let (got0, _) = put_checked(
            &s,
            PutRequest {
                upsert: vec![u0],
                ..Default::default()
            },
            0,
        );
        assert_eq!(got0, full_digest(&sent));

        for (i, content) in ["\u{2028} line separator", "e\u{0301} and \u{fffd}"]
            .into_iter()
            .enumerate()
        {
            let mut u = sample(&format!("odd{}", i + 1), content);
            u.record_json = format!(" \n\t{}\r\n ", u.record_json);
            sent.push(u.record_json.clone());
            let (got, _) = put_checked(
                &s,
                PutRequest {
                    upsert: vec![u],
                    ..Default::default()
                },
                0,
            );
            assert_eq!(got, full_digest(&sent));
        }
        s.close().unwrap();
    }

    // 3. TS Golden fast-path fixture (`mnemon/internal/horizon/store/testdata/golden.json`)
    {
        let golden_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../mnemon/internal/horizon/store/testdata/golden.json");
        let raw_golden = fs::read_to_string(&golden_path).expect("read golden.json");
        let fixture: JsonValue = serde_json::from_str(&raw_golden).expect("parse golden.json");
        let want_rev = fixture["revision"].as_str().unwrap();
        let upserts: Vec<Upsert> =
            serde_json::from_value(fixture["upsert"].clone()).expect("decode golden upserts");

        let tmp = TempDir::new("golden-digest");
        let s = open(tmp.path(), false).unwrap();
        let before = recompute_digest_count();
        let mut hash = String::new();
        for part in [&upserts[..2], &upserts[2..3], &upserts[3..]] {
            hash = s
                .put(PutRequest {
                    upsert: part.to_vec(),
                    ..Default::default()
                })
                .expect("put golden slice");
        }
        assert_eq!(hash, want_rev);
        assert_eq!(
            recompute_digest_count() - before,
            1,
            "expected only first Put to reload records"
        );
        s.close().unwrap();
    }

    // 4. Digest state survives reopen
    {
        let tmp = TempDir::new("reopen-digest");
        let s = open(tmp.path(), false).unwrap();
        s.put(PutRequest {
            upsert: vec![sample("a", "one"), sample("b", "two")],
            ..Default::default()
        })
        .unwrap();
        s.close().unwrap();
        let s2 = open(tmp.path(), false).unwrap();
        put_checked(
            &s2,
            PutRequest {
                upsert: vec![sample("c", "three")],
                ..Default::default()
            },
            0,
        );
        s2.close().unwrap();
    }

    // 5. Digest state errors say what failed
    let err = resume_digest(b"short")
        .err()
        .expect("short state must fail");
    assert!(
        err.to_string().starts_with("digest state: "),
        "unexpected error prefix: {err}"
    );
    let mut h = GoSha256::new();
    h.update(b"[]");
    assert_eq!(finish_digest(&GoSha256::from({
        let mut p = GoSha256::new();
        p.update(b"[");
        p
    })), EMPTY_REVISION);
}

#[test]
fn test_derived_metadata_merge_supersedes_version_binding_and_cache_invalidation() {
    // 1. Merge & supersedes expansion without demoting
    {
        let tmp = TempDir::new("derived-merge");
        let s = open(tmp.path(), false).unwrap();
        let writer_link = json!({"id": "cause", "version": 1, "type": "causal", "weight": 1});
        s.put(PutRequest {
            upsert: vec![
                indexed_record(
                    "writer",
                    "owl notes",
                    Some(json!({
                        "entities": ["Athena"],
                        "aliases": ["owl"],
                        "links": [writer_link],
                        "eventAt": "2020-01-01"
                    })),
                ),
                indexed_record("plain", "plain notes", None),
                indexed_record("cause", "cause notes", None),
                indexed_record("target", "target notes", None),
            ],
            ..Default::default()
        })
        .unwrap();

        let mut m1 = HashMap::new();
        m1.insert(
            "writer".to_string(),
            DerivedMetadata {
                version: 1,
                entities: vec!["Athena".to_string(), "Pallas".to_string()],
                aliases: vec!["Minerva".to_string(), "owl".to_string()],
                links: vec![Link {
                    id: "target".to_string(),
                    version: 1,
                    link_type: "supersedes".to_string(),
                    weight: 0.6,
                    authoritative: false,
                }],
                event_at: "2021-05-05".to_string(),
            },
        );
        m1.insert(
            "plain".to_string(),
            DerivedMetadata {
                version: 1,
                event_at: "2019-02-02".to_string(),
                entities: vec!["Plato".to_string()],
                ..Default::default()
            },
        );
        s.replace_derived_metadata("consolidation", &m1).unwrap();

        let mut m2 = HashMap::new();
        m2.insert(
            "plain".to_string(),
            DerivedMetadata {
                version: 1,
                entities: vec!["Zeno".to_string(), "Plato".to_string()],
                event_at: "2018-01-01".to_string(),
                ..Default::default()
            },
        );
        s.replace_derived_metadata("zeta", &m2).unwrap();

        for (q, want, pol) in [
            (
                "Pallas",
                "writer",
                IndexPolicy {
                    version: 1,
                    entities: true,
                    ..Default::default()
                },
            ),
            (
                "Minerva",
                "writer",
                IndexPolicy {
                    version: 1,
                    entities: true,
                    ..Default::default()
                },
            ),
            (
                "Zeno",
                "plain",
                IndexPolicy {
                    version: 1,
                    entities: true,
                    ..Default::default()
                },
            ),
            (
                "target",
                "writer",
                IndexPolicy {
                    version: 1,
                    supersedes: true,
                    ..Default::default()
                },
            ),
        ] {
            let got = s.query(index_request(q, Some(pol))).unwrap();
            assert!(got.ids.contains(&want.to_string()), "{q}: {got:?}");
        }

        let dated = |day: &str| -> Vec<String> {
            let mut req = index_request(
                "notes",
                Some(IndexPolicy {
                    version: 1,
                    temporal: true,
                    ..Default::default()
                }),
            );
            req.input.insert("since".to_string(), json!(day));
            req.input.insert("until".to_string(), json!(day));
            s.query(req).unwrap().ids
        };
        assert_eq!(dated("2019-02-02"), vec!["plain"]);
        assert!(dated("2021-05-05").is_empty(), "overlay eventAt must not override writer");
        assert_eq!(dated("2020-01-01"), vec!["writer"]);
        s.close().unwrap();
    }

    // 2. Derived supersedes expands without demoting
    {
        let tmp = TempDir::new("derived-sup");
        let s = open(tmp.path(), false).unwrap();
        s.put(PutRequest {
            upsert: vec![
                indexed_record("a-old", "alpha endpoint", None),
                indexed_record("z-new", "beta endpoint", None),
            ],
            ..Default::default()
        })
        .unwrap();
        let mut m = HashMap::new();
        m.insert(
            "z-new".to_string(),
            DerivedMetadata {
                version: 1,
                links: vec![Link {
                    id: "a-old".to_string(),
                    version: 1,
                    link_type: "supersedes".to_string(),
                    weight: 1.0,
                    authoritative: false,
                }],
                ..Default::default()
            },
        );
        s.replace_derived_metadata("consolidation", &m).unwrap();
        let got = s
            .query(index_request(
                "alpha",
                Some(IndexPolicy {
                    version: 1,
                    supersedes: true,
                    ..Default::default()
                }),
            ))
            .unwrap();
        assert_eq!(got.ids, vec!["a-old", "z-new"]);
        assert_eq!(got.index.unwrap().routes.get("supersedes"), Some(&1));
        s.close().unwrap();
    }

    // 3. Version binding & pinned historical revision + runtime cache invalidation
    {
        let tmp = TempDir::new("derived-ver");
        let s = open(tmp.path(), false).unwrap();
        let rt = s.start_runtime().unwrap();
        s.put(PutRequest {
            upsert: vec![
                indexed_record("x", "xylophone notes", None),
                indexed_record("y", "yodel notes", None),
                indexed_record("t", "tuba notes", None),
            ],
            ..Default::default()
        })
        .unwrap();
        let mut m = HashMap::new();
        m.insert(
            "x".to_string(),
            DerivedMetadata {
                version: 1,
                entities: vec!["Pallas".to_string()],
                ..Default::default()
            },
        );
        m.insert(
            "y".to_string(),
            DerivedMetadata {
                version: 2,
                entities: vec!["Hermes".to_string()],
                ..Default::default()
            },
        );
        m.insert(
            "t".to_string(),
            DerivedMetadata {
                version: 1,
                links: vec![Link {
                    id: "x".to_string(),
                    version: 1,
                    link_type: "entity".to_string(),
                    weight: 0.6,
                    authoritative: false,
                }],
                ..Default::default()
            },
        );
        s.replace_derived_metadata("consolidation", &m).unwrap();

        let ent_pol = IndexPolicy {
            version: 1,
            entities: true,
            ..Default::default()
        };
        let rel_pol = IndexPolicy {
            version: 1,
            relations: true,
            ..Default::default()
        };
        assert!(s
            .query(index_request("Pallas", Some(ent_pol.clone())))
            .unwrap()
            .ids
            .contains(&"x".to_string()));
        assert!(!s
            .query(index_request("Hermes", Some(ent_pol.clone())))
            .unwrap()
            .ids
            .contains(&"y".to_string()));
        assert!(s
            .query(index_request("tuba", Some(rel_pol.clone())))
            .unwrap()
            .ids
            .contains(&"x".to_string()));

        let first = s
            .get(GetRequest {
                ids: Some(vec![]),
                ..Default::default()
            })
            .unwrap();
        s.put(PutRequest {
            upsert: vec![versioned_record("x", "xylophone changed notes", 2, None)],
            ..Default::default()
        })
        .unwrap();
        assert!(!s
            .query(index_request("Pallas", Some(ent_pol.clone())))
            .unwrap()
            .ids
            .contains(&"x".to_string()));
        assert!(!s
            .query(index_request("tuba", Some(rel_pol)))
            .unwrap()
            .ids
            .contains(&"x".to_string()));

        let mut pinned_q = index_request("Pallas", Some(ent_pol.clone()));
        pinned_q.revision = first.revision;
        assert!(s.query(pinned_q).unwrap().ids.contains(&"x".to_string()));

        // Cache invalidation across add -> clear -> add + temporal selection cache
        for (items, want) in [
            (
                {
                    let mut h = HashMap::new();
                    h.insert(
                        "y".to_string(),
                        DerivedMetadata {
                            version: 1,
                            entities: vec!["Athena".to_string()],
                            ..Default::default()
                        },
                    );
                    h
                },
                true,
            ),
            (HashMap::new(), false),
            (
                {
                    let mut h = HashMap::new();
                    h.insert(
                        "y".to_string(),
                        DerivedMetadata {
                            version: 1,
                            entities: vec!["Athena".to_string()],
                            ..Default::default()
                        },
                    );
                    h
                },
                true,
            ),
        ] {
            s.replace_derived_metadata("consolidation", &items).unwrap();
            for _ in 0..2 {
                let ids = s
                    .query(index_request("Athena", Some(ent_pol.clone())))
                    .unwrap()
                    .ids;
                assert_eq!(ids.contains(&"y".to_string()), want);
            }
        }

        let mut tq = index_request(
            "notes",
            Some(IndexPolicy {
                version: 1,
                temporal: true,
                ..Default::default()
            }),
        );
        tq.input.insert("since".to_string(), json!("2001-01-01"));
        tq.input.insert("until".to_string(), json!("2001-01-01"));
        assert!(s.query(tq.clone()).unwrap().ids.is_empty());
        let mut tm = HashMap::new();
        tm.insert(
            "t".to_string(),
            DerivedMetadata {
                version: 1,
                event_at: "2001-01-01".to_string(),
                ..Default::default()
            },
        );
        s.replace_derived_metadata("consolidation", &tm).unwrap();
        assert_eq!(s.query(tq).unwrap().ids, vec!["t"]);
        rt.stop();
        s.close().unwrap();
    }
}

#[test]
fn test_derived_metadata_readonly_schema_bounds_byte_identical_triggers_and_64_cap() {
    // 1. Readonly & legacy schema without derived_metadata table
    {
        let tmp = TempDir::new("derived-ro");
        let s = open(tmp.path(), false).unwrap();
        s.put(PutRequest {
            upsert: vec![indexed_record("x", "x notes", None)],
            ..Default::default()
        })
        .unwrap();
        s.write_db()
            .lock()
            .execute_batch("DROP TABLE derived_metadata; DELETE FROM meta WHERE key='derived';")
            .unwrap();
        s.close().unwrap();

        let ro = open(tmp.path(), true).unwrap();
        let got = ro
            .query(index_request(
                "x",
                Some(IndexPolicy {
                    version: 1,
                    entities: true,
                    relations: true,
                    supersedes: true,
                    ..Default::default()
                }),
            ))
            .unwrap();
        assert_eq!(got.ids, vec!["x"]);
        assert!(ro
            .replace_derived_metadata("consolidation", &HashMap::new())
            .unwrap_err()
            .to_string()
            .to_ascii_lowercase()
            .contains("readonly"));
        ro.close().unwrap();

        let rw = open(tmp.path(), false).unwrap();
        let mut m = HashMap::new();
        m.insert(
            "x".to_string(),
            DerivedMetadata {
                version: 1,
                entities: vec!["Pallas".to_string()],
                ..Default::default()
            },
        );
        rw.replace_derived_metadata("consolidation", &m).unwrap();
        let ro2 = open(tmp.path(), true).unwrap();
        let got2 = ro2
            .query(index_request(
                "Pallas",
                Some(IndexPolicy {
                    version: 1,
                    entities: true,
                    ..Default::default()
                }),
            ))
            .unwrap();
        assert!(got2.ids.contains(&"x".to_string()));
        ro2.close().unwrap();
        rw.close().unwrap();
    }

    // 2. Bounds validation & atomic rejection
    {
        let tmp = TempDir::new("derived-bounds");
        let s = open(tmp.path(), false).unwrap();
        s.put(PutRequest {
            upsert: vec![indexed_record("x", "x notes", None)],
            ..Default::default()
        })
        .unwrap();
        let names = |n: usize| -> Vec<String> { (0..n).map(|i| format!("N{i}")).collect() };
        let links = |n: usize| -> Vec<Link> {
            (0..n)
                .map(|i| Link {
                    id: format!("t{i}"),
                    version: 1,
                    link_type: "entity".to_string(),
                    weight: 0.5,
                    authoritative: false,
                })
                .collect()
        };
        let good = DerivedMetadata {
            version: 1,
            entities: names(64),
            aliases: names(64),
            links: links(50),
            event_at: "2020-01-02T03:04:05Z".to_string(),
        };
        let mut map_good = HashMap::new();
        map_good.insert("x".to_string(), good.clone());
        s.replace_derived_metadata("consolidation", &map_good)
            .expect("good bounds");

        let mutators: Vec<(&str, Box<dyn Fn(&mut DerivedMetadata)>)> = vec![
            ("entities>64", Box::new(|m| m.entities = (0..65).map(|i| format!("N{i}")).collect())),
            ("aliases>64", Box::new(|m| m.aliases = (0..65).map(|i| format!("N{i}")).collect())),
            ("links>50", Box::new(|m| {
                m.links = (0..51)
                    .map(|i| Link {
                        id: format!("t{i}"),
                        version: 1,
                        link_type: "entity".to_string(),
                        weight: 0.5,
                        authoritative: false,
                    })
                    .collect();
            })),
            ("zero weight", Box::new(|m| m.links[3].weight = 0.0)),
            ("weight>1", Box::new(|m| m.links[3].weight = 1.01)),
            ("bad type", Box::new(|m| m.links[3].link_type = "mystery".to_string())),
            ("link version 0", Box::new(|m| m.links[3].version = 0)),
            ("empty link id", Box::new(|m| m.links[3].id.clear())),
            ("version 0", Box::new(|m| m.version = 0)),
            ("bad eventAt", Box::new(|m| m.event_at = "yesterday".to_string())),
            ("empty entity", Box::new(|m| m.entities[0].clear())),
        ];
        for (label, mutate) in mutators {
            let mut bad = good.clone();
            mutate(&mut bad);
            let mut bm = HashMap::new();
            bm.insert("x".to_string(), bad);
            assert!(
                s.replace_derived_metadata("consolidation", &bm).is_err(),
                "must reject {label}"
            );
        }
        assert!(s
            .replace_derived_metadata("", &HashMap::new())
            .is_err());
        assert!(s
            .replace_derived_metadata(&"s".repeat(65), &HashMap::new())
            .is_err());
        let mut empty_id = HashMap::new();
        empty_id.insert(
            String::new(),
            DerivedMetadata {
                version: 1,
                ..Default::default()
            },
        );
        assert!(s
            .replace_derived_metadata("consolidation", &empty_id)
            .is_err());
        s.close().unwrap();
    }

    // 3. Byte-identical results when no derived rows apply
    {
        let tmp_p = TempDir::new("derived-plain");
        let tmp_o = TempDir::new("derived-overlaid");
        let plain = open(tmp_p.path(), false).unwrap();
        let overlaid = open(tmp_o.path(), false).unwrap();
        let upserts = vec![
            indexed_record(
                "entity",
                "unrelated body",
                Some(json!({"entities": ["Athena"], "aliases": ["starmap"]})),
            ),
            indexed_record(
                "anchor",
                "Why outage happened",
                Some(json!({"links": [
                    {"id": "cause", "version": 1, "type": "causal", "weight": 1},
                    {"id": "entity", "version": 1, "type": "entity", "weight": 1}
                ]})),
            ),
            indexed_record("cause", "Disk filled completely", None),
            indexed_record(
                "dated",
                "release shipped",
                Some(json!({"eventAt": "2020-03-02T23:30:00-02:00"})),
            ),
            indexed_record("old", "alpha endpoint", None),
            indexed_record(
                "new",
                "beta endpoint alpha",
                Some(json!({"mnemonSupersedes": {"id": "old", "version": 1}})),
            ),
        ];
        for st in [&plain, &overlaid] {
            st.put(PutRequest {
                upsert: upserts.clone(),
                ..Default::default()
            })
            .unwrap();
        }
        let mut queries = Vec::new();
        let policies = [
            None,
            Some(IndexPolicy { version: 1, lexical: true, ..Default::default() }),
            Some(IndexPolicy { version: 1, entities: true, ..Default::default() }),
            Some(IndexPolicy { version: 1, relations: true, ..Default::default() }),
            Some(IndexPolicy { version: 1, supersedes: true, ..Default::default() }),
            Some(IndexPolicy { version: 1, temporal: true, ..Default::default() }),
            Some(IndexPolicy {
                version: 1,
                lexical: true,
                entities: true,
                relations: true,
                temporal: true,
                supersedes: true,
                ..Default::default()
            }),
        ];
        for text in ["Athena", "starmap", "Why outage", "alpha", "release", "When release", ""] {
            for pol in &policies {
                queries.push(index_request(text, pol.clone()));
                let mut q2 = index_request(text, pol.clone());
                q2.input.insert("since".to_string(), json!("2020-01-01"));
                if pol.is_some() {
                    q2.input.insert("timeOrder".to_string(), json!("newest"));
                }
                queries.push(q2);
            }
        }
        let run_all = |st: &Store| -> Vec<String> {
            queries
                .iter()
                .map(|q| match st.query(q.clone()) {
                    Ok(res) => serde_json::to_string(&res).unwrap(),
                    Err(e) => format!("ERR:{e}"),
                })
                .collect()
        };
        let want = run_all(&plain);

        overlaid
            .replace_derived_metadata("consolidation", &HashMap::new())
            .unwrap();
        assert_eq!(run_all(&overlaid), want);

        let mut wrong_ver = HashMap::new();
        wrong_ver.insert(
            "entity".to_string(),
            DerivedMetadata {
                version: 2,
                entities: vec!["Pallas".to_string()],
                event_at: "2020-03-03".to_string(),
                ..Default::default()
            },
        );
        overlaid
            .replace_derived_metadata("consolidation", &wrong_ver)
            .unwrap();
        assert_eq!(run_all(&overlaid), want);

        let mut applying = HashMap::new();
        applying.insert(
            "anchor".to_string(),
            DerivedMetadata {
                version: 1,
                links: vec![Link {
                    id: "dated".to_string(),
                    version: 1,
                    link_type: "causal".to_string(),
                    weight: 1.0,
                    authoritative: false,
                }],
                ..Default::default()
            },
        );
        overlaid
            .replace_derived_metadata("other", &applying)
            .unwrap();
        assert_ne!(run_all(&overlaid), want);

        overlaid
            .replace_derived_metadata("other", &HashMap::new())
            .unwrap();
        assert_eq!(run_all(&overlaid), want);

        let rt1 = plain.start_runtime().unwrap();
        let rt2 = overlaid.start_runtime().unwrap();
        assert_eq!(run_all(&overlaid), run_all(&plain));
        rt1.stop();
        rt2.stop();
        plain.close().unwrap();
        overlaid.close().unwrap();
    }

    // 4. SQLite triggers prove ReplaceDerivedMetadata writes only changes + 64-entity cap priority
    {
        let tmp = TempDir::new("derived-diff");
        let s = open(tmp.path(), false).unwrap();
        s.write_db()
            .lock()
            .execute_batch(
                "CREATE TABLE writes(kind TEXT, id TEXT);
                 CREATE TRIGGER derived_insert AFTER INSERT ON derived_metadata BEGIN INSERT INTO writes VALUES('insert',new.id); END;
                 CREATE TRIGGER derived_update AFTER UPDATE ON derived_metadata BEGIN INSERT INTO writes VALUES('update',new.id); END;
                 CREATE TRIGGER derived_delete AFTER DELETE ON derived_metadata BEGIN INSERT INTO writes VALUES('delete',old.id); END;",
            )
            .unwrap();

        let drain_writes = || -> Vec<String> {
            let conn = s.write_db().lock();
            let mut stmt = conn
                .prepare("SELECT kind||' '||id FROM writes ORDER BY rowid")
                .unwrap();
            let out: Vec<String> = stmt
                .query_map([], |r| r.get(0))
                .unwrap()
                .map(|r| r.unwrap())
                .collect();
            conn.execute("DELETE FROM writes", []).unwrap();
            out
        };

        let mut items = HashMap::new();
        items.insert(
            "a".to_string(),
            DerivedMetadata {
                version: 1,
                entities: vec!["Athena".to_string()],
                ..Default::default()
            },
        );
        items.insert(
            "b".to_string(),
            DerivedMetadata {
                version: 1,
                event_at: "2020-01-01".to_string(),
                ..Default::default()
            },
        );
        items.insert(
            "c".to_string(),
            DerivedMetadata {
                version: 1,
                aliases: vec!["Owl".to_string()],
                ..Default::default()
            },
        );
        s.replace_derived_metadata("consolidation", &items).unwrap();
        assert_eq!(drain_writes(), vec!["insert a", "insert b", "insert c"]);
        assert_eq!(meta_row(&s, "derived").as_deref(), Some("1"));

        // Idempotent re-apply writes 0 rows and preserves generation "1"
        s.replace_derived_metadata("consolidation", &items).unwrap();
        assert!(drain_writes().is_empty());
        assert_eq!(meta_row(&s, "derived").as_deref(), Some("1"));

        let mut other = HashMap::new();
        other.insert(
            "a".to_string(),
            DerivedMetadata {
                version: 1,
                entities: vec!["Zeus".to_string()],
                ..Default::default()
            },
        );
        s.replace_derived_metadata("other", &other).unwrap();
        let _ = drain_writes();

        let mut next_items = HashMap::new();
        next_items.insert(
            "a".to_string(),
            DerivedMetadata {
                version: 2,
                entities: vec!["Athena".to_string()],
                ..Default::default()
            },
        );
        next_items.insert(
            "b".to_string(),
            DerivedMetadata {
                version: 1,
                event_at: "2020-01-01".to_string(),
                ..Default::default()
            },
        );
        next_items.insert(
            "d".to_string(),
            DerivedMetadata {
                version: 1,
                event_at: "2021-01-01".to_string(),
                ..Default::default()
            },
        );
        s.replace_derived_metadata("consolidation", &next_items)
            .unwrap();
        assert_eq!(drain_writes(), vec!["update a", "insert d", "delete c"]);
        assert_eq!(meta_row(&s, "derived").as_deref(), Some("3"));

        s.replace_derived_metadata("consolidation", &HashMap::new())
            .unwrap();
        assert_eq!(drain_writes(), vec!["delete a", "delete b", "delete d"]);
        assert_eq!(meta_row(&s, "derived").as_deref(), Some("4"));

        // TestDerivedNamesComeAfterWriterAndExtracted (64-entity cap priority)
        let numbered = |prefix: &str, n: usize| -> Vec<String> {
            (1..=n).map(|i| format!("{prefix}{i:02}")).collect()
        };
        s.put(PutRequest {
            upsert: vec![indexed_record(
                "x",
                "HTTP",
                Some(json!({
                    "entities": numbered("E", 10),
                    "aliases": numbered("A", 10),
                })),
            )],
            ..Default::default()
        })
        .unwrap();
        let mut cap_map = HashMap::new();
        cap_map.insert(
            "x".to_string(),
            DerivedMetadata {
                version: 1,
                entities: numbered("O", 64),
                aliases: numbered("P", 64),
                ..Default::default()
            },
        );
        s.replace_derived_metadata("consolidation", &cap_map)
            .unwrap();
        let ent_pol = Some(IndexPolicy {
            version: 1,
            entities: true,
            ..Default::default()
        });
        for name in numbered("E", 10)
            .into_iter()
            .chain(numbered("A", 10))
            .chain(std::iter::once("HTTP".to_string()))
            .chain(numbered("O", 43))
        {
            let ids = s.query(index_request(&name, ent_pol.clone())).unwrap().ids;
            assert_eq!(ids, vec!["x"], "expected {name} within 64-entity cap");
        }
        for capped_out in ["O44", "P01"] {
            let ids = s
                .query(index_request(capped_out, ent_pol.clone()))
                .unwrap()
                .ids;
            assert!(
                ids.is_empty(),
                "expected {capped_out} capped out after 10+10+1+43=64 entities, got {ids:?}"
            );
        }
        s.close().unwrap();
    }
}

// ============================================================================
// Suite B3: fact_scope_test.go, evidence_order_test.go, hz_views_test.go,
//           timeline_replay_test.go + Part A Regressions
// ============================================================================

#[test]
fn test_fact_withdrawal_has_a_target_and_does_not_resurrect() {
    let base = FactValue {
        value: "周五".to_string(),
        date: "2026-12-11".to_string(),
        records: vec!["r1".to_string()],
        ..Default::default()
    };
    let thu = FactValue {
        value: "周四".to_string(),
        date: "2026-12-12".to_string(),
        records: vec!["r2".to_string()],
        withdrawn: Some(false),
        ..Default::default()
    };
    let cancel = FactValue {
        value: "周四".to_string(),
        date: "2026-12-13".to_string(),
        records: vec!["r3".to_string()],
        withdrawn: Some(true),
        ..Default::default()
    };
    let mut state = empty_timeline_state();
    let mut expect: HashMap<String, String> = HashMap::new();
    let mut add = |key: &str, want: &str, values: Vec<FactValue>| {
        state.memory.fact_order.push(key.to_string());
        state.memory.facts.insert(key.to_string(), values);
        expect.insert(key.to_string(), want.to_string());
    };

    for val in [
        "周四（原周五安排已作废）",
        "周四（未作废）",
        "已取消",
        "Order not cancelled",
        "Thursday (Friday cancelled)",
        "deprecatedCode",
    ] {
        add(
            &format!("literal {val}"),
            val,
            vec![
                base.clone(),
                FactValue {
                    value: val.to_string(),
                    date: thu.date.clone(),
                    records: thu.records.clone(),
                    ..Default::default()
                },
            ],
        );
    }
    add(
        "old exact tag",
        "周五",
        vec![
            base.clone(),
            FactValue {
                value: "周四（已作废）".to_string(),
                date: thu.date.clone(),
                records: thu.records.clone(),
                ..Default::default()
            },
        ],
    );
    add(
        "old same value",
        "",
        vec![
            base.clone(),
            FactValue {
                value: "周五（已作废）".to_string(),
                date: thu.date.clone(),
                records: thu.records.clone(),
                ..Default::default()
            },
        ],
    );
    add(
        "typed literal",
        "周四（已作废）",
        vec![
            base.clone(),
            FactValue {
                value: "周四（已作废）".to_string(),
                date: thu.date.clone(),
                records: thu.records.clone(),
                withdrawn: Some(false),
                ..Default::default()
            },
        ],
    );
    add(
        "unrelated withdrawal",
        &base.value,
        vec![base.clone(), cancel.clone()],
    );
    add(
        "withdraw current",
        "",
        vec![base.clone(), thu.clone(), cancel.clone()],
    );
    add(
        "late arrival",
        "",
        vec![cancel.clone(), base.clone(), thu.clone()],
    );
    add(
        "reschedule",
        "周四",
        vec![
            base.clone(),
            thu.clone(),
            cancel.clone(),
            FactValue {
                value: thu.value.clone(),
                date: "2026-12-14".to_string(),
                records: vec!["r4".to_string()],
                withdrawn: Some(false),
                ..Default::default()
            },
        ],
    );
    add(
        "same day",
        "",
        vec![
            base.clone(),
            thu.clone(),
            FactValue {
                value: thu.value.clone(),
                date: thu.date.clone(),
                records: vec!["r3".to_string()],
                withdrawn: Some(true),
                ..Default::default()
            },
        ],
    );
    add(
        "same evidence",
        "周四",
        vec![base.clone(), thu.clone(), thu.clone()],
    );
    let replacement =
        "由原来的 36 小时，改为 48 小时，原规格不再有效，另行公布详细参数和供货时间。";
    add(
        "whole correction",
        replacement,
        vec![
            FactValue {
                value: "36 小时".to_string(),
                date: base.date.clone(),
                records: base.records.clone(),
                ..Default::default()
            },
            FactValue {
                value: replacement.to_string(),
                date: thu.date.clone(),
                records: thu.records.clone(),
                withdrawn: Some(false),
                ..Default::default()
            },
        ],
    );

    let tmp = TempDir::new("fact-scope");
    let st = open_unified(tmp.path(), false).unwrap();
    let ov = open_overlay(overlay_path(tmp.path()), false).unwrap();
    state.bind_identities(Scope::default(), "").unwrap();
    ov.save_timelines(Scope::default(), "", state.clone())
        .unwrap();
    ov.close().unwrap();

    let ov2 = open_overlay(overlay_path(tmp.path()), false).unwrap();
    let (restored, token) = ov2.load_timelines(Scope::default()).unwrap();
    assert_eq!(state.memory.facts, restored.memory.facts);
    ov2.save_timelines(Scope::default(), &token, restored.clone())
        .unwrap();

    let conn = st.write_db().lock();
    for (key, want) in &expect {
        let facts = normalize_fact_value_chain(&restored.memory.facts[key]);
        let at = current_fact_index(&facts);
        if want.is_empty() {
            assert!(at < 0, "key {key} expected < 0, got {at}");
        } else {
            assert!(at >= 0, "key {key} expected >= 0, got {at}");
            assert_eq!(&facts[at as usize].value, want, "key {key}");
        }
        let (count, active, value): (usize, i64, String) = conn
            .query_row(
                "SELECT count(*), coalesce(sum(status='confirmed'),0), coalesce(max(CASE WHEN status='confirmed' THEN value END),'') FROM hz_facts WHERE key=?1",
                params![key],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .unwrap();
        assert_eq!(count, facts.len(), "hz_facts count for {key}");
        assert!(active <= 1, "hz_facts active>1 for {key}");
        assert_eq!(&value, want, "hz_facts confirmed value for {key}");
    }
    let evidence_cnt: i64 = conn
        .query_row(
            "SELECT count(*) FROM hz_evidence e JOIN hz_facts f ON e.target_id=f.fact_id WHERE f.key='withdraw current' AND e.chunk_id='r3' AND f.status='superseded'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(evidence_cnt, 1);
    drop(conn);
    ov2.close().unwrap();
    st.close().unwrap();
}

#[test]
fn test_evidence_order_independent_of_arrival_and_grounded_withdrawal_and_missing_clock() {
    let mut times = HashMap::new();
    times.insert("a", "2026-04-25T08:01:02.06+08:00");
    times.insert("b", "2026-04-25T00:01:02.062Z");
    times.insert("c", "2026-04-25T01:01:02.063+01:00");

    for order in ["abc", "acb", "bac", "bca", "cab", "cba"] {
        let mut s = empty_timeline_state();
        for (i, ch) in order.chars().enumerate() {
            let id = ch.to_string();
            s.complete_source_batch(
                &[PendingRecord {
                    id: id.clone(),
                    source_id: format!("source{id}"),
                    version: (i + 1) as i64,
                    event_at: times[id.as_str()].to_string(),
                    ..Default::default()
                }],
                false,
            );
            s.memory.events.push(Event {
                thread: "T1".to_string(),
                text: id.clone(),
                records: vec![id.clone()],
                ..Default::default()
            });
            s.memory.directives.push(Directive {
                text: id.clone(),
                records: vec![id.clone()],
                ..Default::default()
            });
            s.memory
                .facts
                .entry("k".to_string())
                .or_default()
                .push(FactValue {
                    value: id,
                    records: vec![ch.to_string()],
                    date: "2026-04-25".to_string(),
                    ..Default::default()
                });
            s.order_by_evidence();
        }
        let got = &s.memory.facts["k"];
        let idx = current_fact_index(got);
        assert!(idx >= 0);
        assert_eq!(got[idx as usize].value, "c");
        assert_eq!(s.memory.events[2].text, "c");
        assert_eq!(s.memory.directives[2].text, "c");
        assert_eq!(s.source_processed.len(), 3);
    }

    // Grounded withdrawal re-adoption & ambiguous clocks reverse invariance
    for rev_pass in 0..2 {
        let mut s = empty_timeline_state();
        for (id, ts) in [
            ("a", "2026-12-01T00:00:00Z"),
            ("b", "2026-12-02T00:00:00Z"),
            ("c", "2026-12-03T00:00:00Z"),
            ("d", "2026-12-03T08:00:00+08:00"),
            ("unknown", ""),
        ] {
            s.complete_source_batch(
                &[PendingRecord {
                    id: id.to_string(),
                    source_id: "src".to_string(),
                    version: 1,
                    event_at: ts.to_string(),
                    ..Default::default()
                }],
                false,
            );
        }
        s.memory.facts.insert(
            "readopt".to_string(),
            vec![
                FactValue {
                    value: "old".to_string(),
                    records: vec!["c".to_string()],
                    ..Default::default()
                },
                FactValue {
                    value: "old".to_string(),
                    records: vec!["b".to_string()],
                    withdrawn: Some(true),
                    ..Default::default()
                },
                FactValue {
                    value: "old".to_string(),
                    records: vec!["a".to_string()],
                    ..Default::default()
                },
            ],
        );
        let mut ambig = vec![
            FactValue {
                value: "different".to_string(),
                records: vec!["d".to_string()],
                ..Default::default()
            },
            FactValue {
                value: "import".to_string(),
                date: "2099-01-01".to_string(),
                records: vec!["unknown".to_string()],
                ..Default::default()
            },
            FactValue {
                value: "new".to_string(),
                records: vec!["c".to_string()],
                ..Default::default()
            },
        ];
        if rev_pass == 1 {
            ambig.reverse();
        }
        s.memory.facts.insert("ambig".to_string(), ambig);
        s.order_by_evidence();
        assert_eq!(current_fact_index(&s.memory.facts["readopt"]), 2);
        let chain = &s.memory.facts["ambig"];
        assert_eq!(chain[0].value, "import");
        assert!(chain[1].conflict && chain[2].conflict);
        assert_eq!(chain[2].value, "different");
    }

    // Missing session time & tie ordering
    let mut s = empty_timeline_state();
    s.complete_source_batch(
        &[
            PendingRecord {
                id: "u".to_string(),
                source_id: "a".to_string(),
                ..Default::default()
            },
            PendingRecord {
                id: "2".to_string(),
                source_id: "b".to_string(),
                event_at: "2026-04-25T09:00:00+08:00".to_string(),
                ..Default::default()
            },
            PendingRecord {
                id: "1".to_string(),
                source_id: "a".to_string(),
                event_at: "2026-04-25T01:00:00Z".to_string(),
                ..Default::default()
            },
        ],
        false,
    );
    s.memory.events = vec![
        Event {
            text: "second".to_string(),
            records: vec!["2".to_string()],
            ..Default::default()
        },
        Event {
            text: "first".to_string(),
            records: vec!["1".to_string()],
            ..Default::default()
        },
        Event {
            text: "unknown".to_string(),
            records: vec!["u".to_string()],
            ..Default::default()
        },
    ];
    s.memory.facts.insert(
        "k".to_string(),
        vec![FactValue {
            value: "import".to_string(),
            date: "2099-01-01".to_string(),
            records: vec!["u".to_string()],
            ..Default::default()
        }],
    );
    s.order_by_evidence();
    assert!(s.memory.facts["k"][0].conflict);
    assert_eq!(s.memory.events[0].text, "unknown");
    assert_eq!(s.memory.events[1].text, "first");
}

#[test]
fn test_hz_views_atomic_projection_retroactive_compaction_directives_backfill_and_obsolete_facts() {
    // 1. Atomic 4-table projection on record & timeline writes
    {
        let tmp = TempDir::new("hz-atomic");
        let st = open_unified(tmp.path(), false).unwrap();
        let ov = open_overlay(overlay_path(tmp.path()), false).unwrap();
        st.register_source(
            Some(&ov),
            RegisterSourceRequest {
                spec: SourceSpec {
                    id: "codex-ws".to_string(),
                    writes: "replace".to_string(),
                    consolidation: "manual".to_string(),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        let msg_text = "周五正式确认灰度比例从 5% 改为 10%，按 10% 发布。";
        let locator = "session://codex/sess-fri#user/m12";
        let doc = st
            .put_source_document(&mut PutSourceDocumentRequest {
                source_id: "codex-ws".to_string(),
                id: "doc-fri".to_string(),
                role: "user".to_string(),
                content: msg_text.to_string(),
                locator: locator.to_string(),
                event_at: "2026-12-05T10:00:00Z".to_string(),
                ..Default::default()
            })
            .unwrap();
        let chunk_id = doc.records[0].id.clone();

        {
            let conn = st.write_db().lock();
            let (got_loc, got_hash, got_role, got_sb, got_eb): (String, String, String, usize, usize) =
                conn.query_row(
                    "SELECT r.locator, r.content_hash, r.role, c.start_byte, c.end_byte
                     FROM hz_chunks c JOIN hz_records r ON r.record_id = c.record_id WHERE c.chunk_id = ?1",
                    params![chunk_id],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
                )
                .unwrap();
            assert_eq!(got_loc, locator);
            assert_eq!(got_hash, &horizon_safety::sha256_hex(msg_text)[..32]);
            assert_eq!(got_role, "user");
            assert_eq!((got_sb, got_eb), (0, msg_text.len()));
        }

        let mut state = empty_timeline_state();
        state.memory.threads = vec![Thread {
            id: "t-rollout".to_string(),
            title: "Canary Rollout".to_string(),
            ..Default::default()
        }];
        state.memory.events = vec![Event {
            thread: "t-rollout".to_string(),
            date: "2026-12-05".to_string(),
            text: "正式确认灰度比例提升至 10%".to_string(),
            records: vec![chunk_id.clone()],
            ..Default::default()
        }];
        state.memory.fact_order = vec!["canary_rollout_pct".to_string()];
        state.memory.facts.insert(
            "canary_rollout_pct".to_string(),
            vec![
                FactValue {
                    value: "5%".to_string(),
                    date: "2026-12-01".to_string(),
                    records: vec![chunk_id.clone()],
                    ..Default::default()
                },
                FactValue {
                    value: "10%".to_string(),
                    date: "2026-12-05".to_string(),
                    records: vec![chunk_id],
                    ..Default::default()
                },
            ],
        );
        ov.save_timelines(Scope::default(), "", state).unwrap();

        let conn = st.write_db().lock();
        let mut stmt = conn
            .prepare(
                "SELECT f.value, f.status, f.supersedes_fact_id, r.locator
                 FROM hz_facts f
                 JOIN hz_evidence e ON e.target_id = f.fact_id AND e.target_kind = 'fact'
                 JOIN hz_chunks c ON c.chunk_id = e.chunk_id
                 JOIN hz_records r ON r.record_id = c.record_id
                 WHERE f.key = 'canary_rollout_pct'
                 ORDER BY f.updated_at ASC, f.supersedes_fact_id ASC",
            )
            .unwrap();
        let rows: Vec<(String, String, String, String)> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(rows.len(), 2);
        assert_eq!((rows[0].0.as_str(), rows[0].1.as_str()), ("5%", "superseded"));
        assert_eq!((rows[1].0.as_str(), rows[1].1.as_str()), ("10%", "confirmed"));
        assert!(!rows[1].2.is_empty());
        assert_eq!(rows[1].3, locator);

        let ev_cnt: i64 = conn
            .query_row("SELECT COUNT(*) FROM hz_events", [], |r| r.get(0))
            .unwrap();
        assert_eq!(ev_cnt, 1);
        drop(stmt);
        drop(conn);
        ov.close().unwrap();
        st.close().unwrap();
    }

    // 2. Retroactive time-range compaction & same-day origin ordering
    {
        let mut state = empty_timeline_state();
        state.complete_source_batch(
            &[
                PendingRecord {
                    id: "rec-jan".to_string(),
                    version: 1,
                    source_id: "ws-proj".to_string(),
                    event_at: "2026-01-10T09:00:00Z".to_string(),
                    ..Default::default()
                },
                PendingRecord {
                    id: "rec-fri".to_string(),
                    version: 2,
                    source_id: "ws-proj".to_string(),
                    event_at: "2026-12-05T15:00:00Z".to_string(),
                    ..Default::default()
                },
            ],
            false,
        );
        state.memory.threads = vec![
            Thread {
                id: "t1".to_string(),
                title: "历史架构".to_string(),
                ..Default::default()
            },
            Thread {
                id: "t2".to_string(),
                title: "发布灰度".to_string(),
                ..Default::default()
            },
        ];
        state.memory.events = vec![
            Event {
                thread: "t1".to_string(),
                date: "2026-01-10".to_string(),
                text: "确定基础架构".to_string(),
                records: vec!["rec-jan".to_string()],
                ..Default::default()
            },
            Event {
                thread: "t2".to_string(),
                date: "2026-12-05".to_string(),
                text: "周五确认灰度 10%".to_string(),
                records: vec!["rec-fri".to_string()],
                ..Default::default()
            },
        ];
        state.memory.facts.insert(
            "基础架构".to_string(),
            vec![FactValue {
                value: "SQLite".to_string(),
                date: "2026-01-10".to_string(),
                records: vec!["rec-jan".to_string()],
                ..Default::default()
            }],
        );
        state.memory.facts.insert(
            "灰度比例".to_string(),
            vec![FactValue {
                value: "10%".to_string(),
                date: "2026-12-05".to_string(),
                records: vec!["rec-fri".to_string()],
                ..Default::default()
            }],
        );
        state.memory.fact_order = vec!["基础架构".to_string(), "灰度比例".to_string()];

        assert!(state
            .compact_retroactive_overlap("ws-proj", "2026-12-06T08:00:00Z")
            .is_empty());
        assert_eq!(state.source_ranges["ws-proj"].compactions, 0);

        let evicted = state.compact_retroactive_overlap("ws-proj", "2026-12-03T12:00:00Z");
        assert_eq!(evicted, vec!["rec-fri"]);
        assert!(state.source_processed.contains_key("rec-jan"));
        assert!(!state.source_processed.contains_key("rec-fri"));
        assert_eq!(state.memory.facts["基础架构"].len(), 1);
        assert!(!state.memory.facts.contains_key("灰度比例"));
        assert_eq!(
            state.source_ranges["ws-proj"].max_event_at,
            "2026-01-10T09:00:00Z"
        );
        assert_eq!(state.source_ranges["ws-proj"].compactions, 1);

        let tmp = TempDir::new("hz-sameday");
        let st = open_unified(tmp.path(), false).unwrap();
        let ov = open_overlay(overlay_path(tmp.path()), false).unwrap();
        st.register_source(
            Some(&ov),
            RegisterSourceRequest {
                spec: SourceSpec {
                    id: "ws-sameday".to_string(),
                    writes: "replace".to_string(),
                    consolidation: "manual".to_string(),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        let doc15 = st
            .put_source_document(&mut PutSourceDocumentRequest {
                source_id: "ws-sameday".to_string(),
                id: "doc-fri-15".to_string(),
                role: "user".to_string(),
                content: "周五下午拍板 10%".to_string(),
                locator: "session://codex/s-fri#user/m2".to_string(),
                event_at: "2026-12-05T15:00:00Z".to_string(),
                ..Default::default()
            })
            .unwrap();
        let doc10 = st
            .put_source_document(&mut PutSourceDocumentRequest {
                source_id: "ws-sameday".to_string(),
                id: "doc-fri-10".to_string(),
                role: "user".to_string(),
                content: "周五上午提议 5%".to_string(),
                locator: "session://codex/s-fri#user/m1".to_string(),
                event_at: "2026-12-05T10:00:00Z".to_string(),
                ..Default::default()
            })
            .unwrap();
        let mut tl = empty_timeline_state();
        tl.memory.facts.insert(
            "灰度比例".to_string(),
            vec![
                FactValue {
                    value: "10%".to_string(),
                    date: "2026-12-05".to_string(),
                    records: vec![doc15.records[0].id.clone()],
                    ..Default::default()
                },
                FactValue {
                    value: "5%".to_string(),
                    date: "2026-12-05".to_string(),
                    records: vec![doc10.records[0].id.clone()],
                    ..Default::default()
                },
            ],
        );
        tl.memory.fact_order = vec!["灰度比例".to_string()];
        ov.save_timelines(Scope::default(), "", tl).unwrap();

        let conn = st.write_db().lock();
        let mut stmt = conn
            .prepare("SELECT fact_id, value, status, supersedes_fact_id FROM hz_facts WHERE key = '灰度比例' ORDER BY updated_at ASC")
            .unwrap();
        let out: Vec<(String, String, String, String)> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(out.len(), 2);
        assert_eq!((out[0].1.as_str(), out[0].2.as_str(), out[0].3.as_str()), ("5%", "superseded", ""));
        assert_eq!((out[1].1.as_str(), out[1].2.as_str()), ("10%", "confirmed"));
        assert_eq!(out[1].3, out[0].0);
        drop(stmt);
        drop(conn);
        ov.close().unwrap();
        st.close().unwrap();
    }

    // 3. hz_directives stable ID across reorder & migration backfill on reopen
    {
        let tmp = TempDir::new("hz-dir");
        let st = open_unified(tmp.path(), false).unwrap();
        let ov = open_overlay(overlay_path(tmp.path()), false).unwrap();
        st.register_source(
            Some(&ov),
            RegisterSourceRequest {
                spec: SourceSpec {
                    id: "ws-dir".to_string(),
                    writes: "replace".to_string(),
                    consolidation: "manual".to_string(),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        let doc = st
            .put_source_document(&mut PutSourceDocumentRequest {
                source_id: "ws-dir".to_string(),
                id: "doc-dir-1".to_string(),
                role: "user".to_string(),
                content: "以后回复一律结论先行，不要附带冗余客套。".to_string(),
                locator: "session://codex/s-dir#user/m1".to_string(),
                event_at: "2026-12-06T09:30:00Z".to_string(),
                ..Default::default()
            })
            .unwrap();
        let chunk_id = doc.records[0].id.clone();

        let mut tl = empty_timeline_state();
        tl.memory.threads = vec![Thread {
            id: "t-comm".to_string(),
            title: "沟通规范".to_string(),
            ..Default::default()
        }];
        tl.memory.directives = vec![
            Directive {
                text: "回复一律结论先行，不要附带冗余客套。".to_string(),
                date: "2026-12-06".to_string(),
                thread: "t-comm".to_string(),
                records: vec![chunk_id.clone()],
            },
            Directive {
                text: "未经用户确认禁止执行 git push。".to_string(),
                date: "2026-12-06".to_string(),
                records: vec![chunk_id],
                ..Default::default()
            },
        ];
        let tok1 = ov.save_timelines(Scope::default(), "", tl.clone()).unwrap();

        let read_dir_map = |store: &Store| -> HashMap<String, (String, String, String)> {
            let conn = store.write_db().lock();
            let mut stmt = conn
                .prepare(
                    "SELECT d.directive_id, d.date, d.updated_at, COALESCE(r.locator, '')
                     FROM hz_directives d
                     LEFT JOIN hz_evidence e ON e.target_kind = 'directive' AND e.target_id = d.directive_id
                     LEFT JOIN hz_chunks c ON c.chunk_id = e.chunk_id
                     LEFT JOIN hz_records r ON r.record_id = c.record_id",
                )
                .unwrap();
            stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    (
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                    ),
                ))
            })
            .unwrap()
            .map(|r| r.unwrap())
            .collect()
        };

        let first = read_dir_map(&st);
        assert_eq!(first.len(), 2);
        for (_, (_, upd, loc)) in &first {
            assert_eq!(loc, "session://codex/s-dir#user/m1");
            assert_eq!(upd, "2026-12-06T09:30:00Z");
        }

        tl.memory.directives.reverse();
        ov.save_timelines(Scope::default(), &tok1, tl).unwrap();
        let second = read_dir_map(&st);
        assert_eq!(second.keys().collect::<HashSet<_>>(), first.keys().collect::<HashSet<_>>());

        {
            let conn = st.write_db().lock();
            conn.execute_batch(
                "DELETE FROM hz_evidence WHERE target_kind = 'directive';
                 DROP TABLE hz_directives;
                 DELETE FROM schema_migrations WHERE name LIKE '%hz_directives%';",
            )
            .unwrap();
        }
        ov.close().unwrap();
        st.close().unwrap();

        let st2 = open_unified(tmp.path(), false).unwrap();
        let backfilled = read_dir_map(&st2);
        assert_eq!(backfilled.len(), 2);
        for id in first.keys() {
            let (_, _, loc) = backfilled.get(id).expect("stable backfilled directive id");
            assert_eq!(loc, "session://codex/s-dir#user/m1");
        }
        st2.close().unwrap();
    }

    // 4. Obsolete never supersedes active & guards composite restatement
    {
        let tmp = TempDir::new("hz-obs");
        let st = open_unified(tmp.path(), false).unwrap();
        let ov = open_overlay(overlay_path(tmp.path()), false).unwrap();
        let mut tl = empty_timeline_state();
        tl.memory.fact_order = vec![
            "unit bom".to_string(),
            "old deadline".to_string(),
            "battery".to_string(),
        ];
        tl.memory.facts.insert(
            "unit bom".to_string(),
            vec![
                FactValue {
                    value: "139 元".to_string(),
                    date: "2026-12-11".to_string(),
                    records: vec!["r2".to_string()],
                    ..Default::default()
                },
                FactValue {
                    value: "148 元（已作废）".to_string(),
                    date: "2026-12-11".to_string(),
                    records: vec!["r2".to_string()],
                    ..Default::default()
                },
            ],
        );
        tl.memory.facts.insert(
            "old deadline".to_string(),
            vec![FactValue {
                value: "2026-12-18（已作废）".to_string(),
                date: "2026-12-11".to_string(),
                records: vec!["r2".to_string()],
                ..Default::default()
            }],
        );
        tl.memory.facts.insert(
            "battery".to_string(),
            vec![
                FactValue {
                    value: "36 小时".to_string(),
                    date: "2026-12-04".to_string(),
                    records: vec!["r1".to_string()],
                    ..Default::default()
                },
                FactValue {
                    value: "ESP32-S3 + MAX98357A DAC，CNC 黑胡桃木 + 喷砂阳极铝旋钮，36 小时续航，纯离线零 App/零订阅".to_string(),
                    date: "2026-12-11".to_string(),
                    records: vec!["r2".to_string()],
                    ..Default::default()
                },
            ],
        );
        ov.save_timelines(Scope::default(), "", tl).unwrap();

        let conn = st.write_db().lock();
        let mut stmt = conn
            .prepare("SELECT key, value, status, supersedes_fact_id, fact_id FROM hz_facts ORDER BY key, supersedes_fact_id")
            .unwrap();
        let mut by_key: HashMap<String, Vec<(String, String, String, String)>> = HashMap::new();
        for row in stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                ))
            })
            .unwrap()
        {
            let (k, v, s, sup, id) = row.unwrap();
            by_key.entry(k).or_default().push((v, s, sup, id));
        }
        let bom = &by_key["unit bom"];
        assert_eq!(bom.len(), 2);
        assert_eq!((bom[0].0.as_str(), bom[0].1.as_str(), bom[0].2.as_str()), ("148 元（已作废）", "superseded", ""));
        assert_eq!((bom[1].0.as_str(), bom[1].1.as_str()), ("139 元", "confirmed"));
        assert_eq!(bom[1].2, bom[0].3);

        let old = &by_key["old deadline"];
        assert_eq!(old.len(), 1);
        assert_eq!(old[0].1, "superseded");

        let bat = &by_key["battery"];
        assert_eq!(bat.len(), 1);
        assert_eq!((bat[0].0.as_str(), bat[0].1.as_str()), ("36 小时", "confirmed"));
        drop(stmt);
        drop(conn);
        ov.close().unwrap();
        st.close().unwrap();
    }
}

#[test]
fn test_replay_keeps_retired_thread_ids_across_projection_and_reload() {
    let mut s = empty_timeline_state();
    s.complete_source_batch(
        &[
            PendingRecord {
                id: "a".to_string(),
                source_id: "one".to_string(),
                version: 1,
                event_at: "2026-12-18T07:59:59.500+08:00".to_string(),
                ..Default::default()
            },
            PendingRecord {
                id: "b".to_string(),
                source_id: "one".to_string(),
                version: 2,
                event_at: "2026-12-18T00:00:00.001Z".to_string(),
                ..Default::default()
            },
            PendingRecord {
                id: "c".to_string(),
                source_id: "two".to_string(),
                version: 3,
                event_at: "2026-12-18T00:01:00Z".to_string(),
                ..Default::default()
            },
        ],
        false,
    );
    s.memory = TimelineMemory {
        threads: vec![
            Thread { id: "T9".to_string(), ..Default::default() },
            Thread { id: "T142".to_string(), ..Default::default() },
            Thread { id: "T11".to_string(), ..Default::default() },
        ],
        events: vec![
            Event { thread: "T9".to_string(), text: "ev-a".to_string(), records: vec!["a".to_string()], ..Default::default() },
            Event { thread: "T142".to_string(), text: "ev-b".to_string(), records: vec!["b".to_string()], ..Default::default() },
            Event { thread: "T11".to_string(), text: "ev-c".to_string(), records: vec!["c".to_string()], ..Default::default() },
        ],
        ..Default::default()
    };

    let mut allowed = HashMap::new();
    allowed.insert("a".to_string(), true);
    allowed.insert("c".to_string(), true);
    let mut projected = project_timeline_memory(&s.memory, &allowed, true);
    assert_eq!(projected.allocate_thread_id(), "T143");

    let got = s.compact_retroactive_overlap("one", "2026-12-18T08:00:00+08:00");
    assert_eq!(got, vec!["b"]);
    assert_eq!(s.source_processed.len(), 2);
    assert_eq!(s.memory.events.len(), 2);

    let raw = serde_json::to_string(&s.memory).unwrap();
    let mut reopened: TimelineMemory = serde_json::from_str(&raw).unwrap();
    assert_eq!(reopened.allocate_thread_id(), "T143");
    assert_eq!(
        compare_event_at("2026-12-18T08:00:00+08:00", "2026-12-18T00:00:00.000Z"),
        Ordering::Equal
    );
}

#[test]
fn test_part_a_regressions_close_null_slices_sources_archive_yaml_ops_and_streams() {
    // 1. Store::close() & Overlay::close() reject subsequent DB access with "sql: database is closed"
    {
        let tmp = TempDir::new("close-lifecycle");
        let st = open_unified(tmp.path(), false).unwrap();
        let ov = open_overlay(overlay_path(tmp.path()), false).unwrap();
        st.put(PutRequest {
            upsert: vec![sample("a", "one")],
            ..Default::default()
        })
        .unwrap();
        ov.close().unwrap();
        assert!(ov
            .load_timelines(Scope::default())
            .unwrap_err()
            .to_string()
            .contains("sql: database is closed"));
        st.close().unwrap();
        assert!(st
            .get(GetRequest::default())
            .unwrap_err()
            .to_string()
            .contains("sql: database is closed"));
    }

    // 2. JSON explicit `null` slices/maps deserialize to empty defaults
    {
        let pr: PutRequest<'_> =
            serde_json::from_str(r#"{"upsert":null,"delete":null}"#).expect("null PutRequest");
        assert!(pr.upsert.is_empty() && pr.delete.is_empty());
        let sc: Scope = serde_json::from_str(r#"{"sourceIds":null}"#).expect("null Scope");
        assert!(sc.source_ids.is_empty());
        let qr: QueryRequest =
            serde_json::from_str(r#"{"input":null,"candidateLimit":-5}"#).expect("null/neg QueryRequest");
        assert!(qr.input.is_empty());
        assert_eq!(qr.candidate_limit, horizon_store::NEG_USIZE_SENTINEL);
        let tm: TimelineMemory = serde_json::from_str(
            r#"{"threads":null,"events":null,"facts":null,"factOrder":null,"directives":null}"#,
        )
        .expect("null TimelineMemory");
        assert!(tm.threads.is_empty() && tm.facts.is_empty());
    }

    // 3. list_source_documents_page preserves write `seq` order across updates & pagination
    {
        let tmp = TempDir::new("doc-page-seq");
        let st = open_unified(tmp.path(), false).unwrap();
        let ov = open_overlay_for_store(&st, tmp.path(), false).unwrap();
        st.register_source(
            Some(&ov),
            RegisterSourceRequest {
                spec: SourceSpec {
                    id: "seq-src".to_string(),
                    writes: "replace".to_string(),
                    consolidation: "manual".to_string(),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        // Write z-doc FIRST, then a-doc, then update z-doc: seq order must remain [z-doc, a-doc]!
        let z1 = st
            .put_source_document(&mut PutSourceDocumentRequest {
                source_id: "seq-src".to_string(),
                id: "z-doc".to_string(),
                content: "first written".to_string(),
                ..Default::default()
            })
            .unwrap();
        st.put_source_document(&mut PutSourceDocumentRequest {
            source_id: "seq-src".to_string(),
            id: "a-doc".to_string(),
            content: "second written".to_string(),
            ..Default::default()
        })
        .unwrap();
        st.put_source_document(&mut PutSourceDocumentRequest {
            source_id: "seq-src".to_string(),
            id: "z-doc".to_string(),
            content: "updated first written".to_string(),
            if_version: z1.version,
            ..Default::default()
        })
        .unwrap();
        let page = st
            .list_source_documents_page("seq-src", "", 10)
            .unwrap();
        let doc_ids: Vec<&str> = page.documents.iter().map(|d| d.id.as_str()).collect();
        assert_eq!(doc_ids, vec!["z-doc", "a-doc"]);
        st.close().unwrap();
    }

    // 4. Extended archive timestamps (negative & 5-digit years) + Go zero time 0001-01-01T00:00:00Z undated
    {
        let archive = r#"{"sessionId":"sess-ext","messages":[{"role":"user","content":"bce","at":"-0044-03-15T12:00:00Z"},{"role":"assistant","content":"far future","at":"12026-01-02T03:04:05Z"}]}"#;
        let decoded = decode_conversation_archive(archive).expect("extended years archive");
        assert_eq!(decoded.messages.len(), 2);

        let zero_dt = chrono::DateTime::parse_from_rfc3339("0001-01-01T00:00:00Z")
            .unwrap()
            .with_timezone(&chrono::Utc);
        let (parent_text, _) = pack_conversation(&ConversationRequest {
            id: "conv-zero".to_string(),
            session_id: "sess-zero".to_string(),
            scope: "session".to_string(),
            messages: vec![ConversationMessage {
                role: "user".to_string(),
                content: "undated message with Go zero time".to_string(),
                at: Some(zero_dt),
            }],
            ..Default::default()
        })
        .expect("pack zero time");
        assert!(
            !parent_text.contains("0001-01-01"),
            "zero time must omit 0001-01-01 from conversation heading: {parent_text}"
        );
    }

    // 5. write() canonicalizes `at` matching Go 1.24 time.RFC3339Nano (>9 fractional digits truncated,
    //    comma decimal, 1-digit hour, +00:00 -> Z, non-zero offset preserved, lowercase t/z rejected)
    {
        let tmp = TempDir::new("write-eventat");
        let st = open(tmp.path(), false).unwrap();
        assert!(write(
            &st,
            WriteRequest {
                id: "doc-lower-t".to_string(),
                text: "Lowercase t rejected".to_string(),
                at: "2026-04-05t23:30:00Z".to_string(),
                ..Default::default()
            }
        )
        .is_err());
        let res = write(
            &st,
            WriteRequest {
                id: "doc-tz".to_string(),
                text: "Hello canonical timezone".to_string(),
                at: "2026-04-05T23:30:00,1234567899-02:00".to_string(),
                ..Default::default()
            },
        )
        .unwrap();
        let snap = st
            .get(GetRequest {
                revision: res.revision,
                ids: Some(vec!["doc-tz".to_string()]),
            })
            .unwrap();
        let v: JsonValue = serde_json::from_str(&snap.records[0]).unwrap();
        assert_eq!(v["data"]["eventAt"], "2026-04-05T23:30:00.123456789-02:00");
        assert_eq!(v["date"], "2026-04-06");

        let res_z = write(
            &st,
            WriteRequest {
                id: "doc-zero-off".to_string(),
                text: "Zero offset formats as Z".to_string(),
                at: "2026-05-01T5:04:05.1200+00:00".to_string(),
                ..Default::default()
            },
        )
        .unwrap();
        let snap_z = st
            .get(GetRequest {
                revision: res_z.revision,
                ids: Some(vec!["doc-zero-off".to_string()]),
            })
            .unwrap();
        let vz: JsonValue = serde_json::from_str(&snap_z.records[0]).unwrap();
        assert_eq!(vz["data"]["eventAt"], "2026-05-01T05:04:05.12Z");
        st.close().unwrap();
    }

    // 6. YAML frontmatter parity: invalid syntax keeps body_start=0; quoted escapes; sequence tags not comma-split
    {
        let tmp = TempDir::new("yaml-fm");
        let st = open_unified(tmp.path(), false).unwrap();
        let ov = open_overlay_for_store(&st, tmp.path(), false).unwrap();
        st.register_source(
            Some(&ov),
            RegisterSourceRequest {
                spec: SourceSpec {
                    id: "yaml-src".to_string(),
                    writes: "replace".to_string(),
                    consolidation: "manual".to_string(),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        let bad_doc = st
            .put_source_document(&mut PutSourceDocumentRequest {
                source_id: "yaml-src".to_string(),
                id: "doc-bad-yaml".to_string(),
                content: "---\nbad: [unclosed\n---\nBody text here.".to_string(),
                ..Default::default()
            })
            .unwrap();
        let bad_chunk_snap = st
            .get(GetRequest {
                ids: Some(vec![bad_doc.records[0].id.clone()]),
                ..Default::default()
            })
            .unwrap();
        let bad_chunk_val: JsonValue = serde_json::from_str(&bad_chunk_snap.records[0]).unwrap();
        assert_eq!(
            bad_chunk_val["data"]["start"].as_u64(),
            Some(0),
            "invalid YAML must keep body_start=0: {bad_chunk_val}"
        );

        let doc = st
            .put_source_document(&mut PutSourceDocumentRequest {
                source_id: "yaml-src".to_string(),
                id: "doc-yaml".to_string(),
                content: "---\ntitle: \"a \\\"b\\\" c\"\ntags:\n  - \"foo, bar\"\n---\nActual body content."
                    .to_string(),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(doc.title, "a \"b\" c");
        let chunk_snap = st
            .get(GetRequest {
                ids: Some(vec![doc.records[0].id.clone()]),
                ..Default::default()
            })
            .unwrap();
        let mut q = index_request("b", None);
        q.input.insert("query".to_string(), json!("Actual"));
        assert_eq!(st.query(q).unwrap().ids, vec![doc.records[0].id.clone()]);
        assert!(!chunk_snap.records[0].is_empty());
        st.close().unwrap();
    }

    // 7. load_evidence propagates specific parent document_projection error + readonly Overlay/Op replay + stream detail
    {
        let tmp = TempDir::new("err-prop");
        let st = open_unified(tmp.path(), false).unwrap();
        let bad_parent = json!({
            "id": "conv-bad",
            "kind": "memory-document",
            "title": "Conversation",
            "content": r#"{"sessionId":"s1","messages":[]}"#,
            "scope": "session",
            "sessionId": "s1",
            "state": "archived",
            "data": {"conversationFormat": "conversation-v99"},
            "signals": 1,
            "version": 1,
            "createdAt": "2026-10-18T00:00:00Z",
            "updatedAt": "2026-10-18T00:00:00Z",
            "history": []
        })
        .to_string();
        let child = json!({
            "id": "conv-bad-00000",
            "kind": "memory-record",
            "title": "Turn",
            "content": "hello",
            "scope": "session",
            "sessionId": "s1",
            "state": "active",
            "data": {"documentID": "conv-bad", "start": 0, "end": 5},
            "signals": 1,
            "version": 1,
            "createdAt": "2026-10-18T00:00:00Z",
            "updatedAt": "2026-10-18T00:00:00Z",
            "history": []
        });
        let child_raw = child.to_string();
        let rev = st
            .put(PutRequest {
                upsert: vec![
                    Upsert {
                        record_json: bad_parent,
                        ..Default::default()
                    },
                    Upsert {
                        record_json: child_raw,
                        search_text: "hello".to_string(),
                        vector_text: "hello".to_string(),
                    },
                ],
                ..Default::default()
            })
            .unwrap();
        let ev_err = load_evidence(
            &st,
            &rev,
            Scope {
                session_id: Some("s1".to_string()),
                ..Default::default()
            },
            &["conv-bad-00000".to_string()],
        )
        .unwrap_err();
        assert!(
            ev_err.to_string().contains("unsupported conversation format"),
            "expected specific parent projection error, got: {ev_err}"
        );

        // Stream append mismatch detail strings
        let ov = open_overlay_for_store(&st, tmp.path(), false).unwrap();
        st.register_source(
            Some(&ov),
            RegisterSourceRequest {
                spec: SourceSpec {
                    id: "stream-src".to_string(),
                    writes: "append".to_string(),
                    consolidation: "manual".to_string(),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        st.append_source_stream(
            Some(&ov),
            AppendStreamRequest {
                source_id: "stream-src".to_string(),
                stream_id: "s1".to_string(),
                expected_bytes: 0,
                data: "hello\n".to_string(),
                ..Default::default()
            },
        )
        .unwrap();
        let mismatch_bytes = st
            .append_source_stream(
                Some(&ov),
                AppendStreamRequest {
                    source_id: "stream-src".to_string(),
                    stream_id: "s1".to_string(),
                    expected_bytes: 99,
                    data: "world\n".to_string(),
                    ..Default::default()
                },
            )
            .unwrap_err();
        assert!(
            mismatch_bytes
                .to_string()
                .contains("expected byte offset 99, committed 6"),
            "got: {mismatch_bytes}"
        );

        // Seed an operation, reopen readonly, and verify readonly replay & readonly Overlay write rejection
        st.create_or_get_operation(
            OperationStatus {
                op_id: "op-ro-replay".to_string(),
                target_kind: TARGET_SOURCE_SEARCH.to_string(),
                target_id: "stream-src".to_string(),
                request_digest: "sha256:abc".to_string(),
                ..Default::default()
            },
            false,
        )
        .unwrap();
        st.complete_operation("op-ro-replay", "v1", r#"{"ok":true}"#, None)
            .unwrap();
        ov.close().unwrap();
        st.close().unwrap();

        let ro_st = open_unified(tmp.path(), true).unwrap();
        let ro_ov = open_overlay_for_store(&ro_st, tmp.path(), true).unwrap();
        assert!(matches!(
            ro_ov.save_timelines(Scope::default(), "", empty_timeline_state()),
            Err(StoreError::ReadOnly(_))
        ));
        let (replayed, created) = ro_st
            .create_or_get_operation(
                OperationStatus {
                    op_id: "op-ro-replay".to_string(),
                    target_kind: TARGET_SOURCE_SEARCH.to_string(),
                    target_id: "stream-src".to_string(),
                    request_digest: "sha256:abc".to_string(),
                    ..Default::default()
                },
                false,
            )
            .expect("readonly operation replay must succeed");
        assert!(!created);
        assert_eq!(replayed.result_version, "v1");
        assert!(matches!(
            ro_st.create_or_get_operation(
                OperationStatus {
                    op_id: "op-ro-replay".to_string(),
                    target_kind: TARGET_SOURCE_SEARCH.to_string(),
                    target_id: "stream-src".to_string(),
                    request_digest: "sha256:wrong".to_string(),
                    ..Default::default()
                },
                false,
            ),
            Err(StoreError::OpDigestMismatch)
        ));
        ro_st.close().unwrap();
    }

    // 8. decode_record StoredRecord & RecordLine parity (decodes RecordValue JSON with data.session & data.lines)
    {
        let raw_rec = json!({
            "id": "r1",
            "kind": "memory-record",
            "content": "[Conversation | session sess-1]\nuser: hi\nthere",
            "date": "2026-10-18",
            "data": {
                "session": "sess-1",
                "lines": [
                    {"role": "user", "offset": 0},
                    {"role": "assistant", "offset": 5}
                ]
            },
            "createdAt": "2026-10-18T00:00:00Z"
        })
        .to_string();
        let rec = decode_record(&raw_rec).expect("decode_record");
        assert_eq!(rec.id, "r1");
        assert_eq!(rec.date, "2026-10-18");
        assert_eq!(rec.session, "sess-1");
        assert_eq!(rec.lines.len(), 2);
        assert_eq!(rec.lines[0].role, "user");
        assert!(!rec.lines[0].continued);
        assert_eq!(rec.lines[0].text, "hi");
        assert_eq!(rec.lines[1].role, "assistant");
        assert!(rec.lines[1].continued);
        assert_eq!(rec.lines[1].text, "there");
    }
}
