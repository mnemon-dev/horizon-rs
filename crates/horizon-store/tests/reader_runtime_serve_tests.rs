#![cfg(unix)]

use horizon_store::*;
use localrpc::CancelToken;
use rusqlite::Connection;
use serde_json::{json, Map as JsonMap, Value as JsonValue};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant, SystemTime};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    /// Short temp directory under `std::env::temp_dir()` with unique UUID prefix
    /// to stay well below macOS `SUN_LEN` (~104 bytes) for Unix domain sockets.
    fn short_socket_dir(tag: &str) -> Self {
        let short_id = &uuid::Uuid::new_v4().simple().to_string()[..12];
        let path = std::env::temp_dir().join(format!("hz{tag}-{short_id}"));
        fs::create_dir_all(&path).expect("create short socket dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Ok(meta) = fs::metadata(&self.path) {
            if meta.permissions().mode() & 0o200 == 0 {
                let _ = fs::set_permissions(&self.path, fs::Permissions::from_mode(0o755));
            }
        }
        if let Ok(entries) = fs::read_dir(&self.path) {
            for entry in entries.flatten() {
                let _ = fs::set_permissions(entry.path(), fs::Permissions::from_mode(0o644));
            }
        }
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FileState {
    size: u64,
    mtime: Option<SystemTime>,
    sum: String,
    mode: u32,
}

fn dir_state(dir: &Path) -> BTreeMap<String, FileState> {
    let mut out = BTreeMap::new();
    for entry in fs::read_dir(dir).expect("read_dir") {
        let entry = entry.expect("dir entry");
        let path = entry.path();
        let meta = entry.metadata().expect("entry metadata");
        let raw = fs::read(&path).expect("read file bytes");
        let sum = hex::encode(Sha256::digest(&raw));
        out.insert(
            entry.file_name().to_string_lossy().into_owned(),
            FileState {
                size: meta.len(),
                mtime: meta.modified().ok(),
                sum,
                mode: meta.permissions().mode() & 0o777,
            },
        );
    }
    out
}

struct ReadOnlyDirGuard {
    dir: PathBuf,
    enforced: bool,
}

impl ReadOnlyDirGuard {
    fn lock(dir: &Path) -> Self {
        for entry in fs::read_dir(dir).expect("read_dir for chmod") {
            let entry = entry.expect("entry");
            fs::set_permissions(entry.path(), fs::Permissions::from_mode(0o444))
                .expect("chmod file 0444");
        }
        fs::set_permissions(dir, fs::Permissions::from_mode(0o555)).expect("chmod dir 0555");

        // Root bypasses 0555 POSIX permissions; detect via harmless probe check.
        let probe = dir.join(".ro-probe");
        let enforced = match fs::write(&probe, b"x") {
            Ok(()) => {
                let _ = fs::remove_file(&probe);
                false
            }
            Err(_) => true,
        };
        Self {
            dir: dir.to_path_buf(),
            enforced,
        }
    }

    fn restore(&mut self) {
        let _ = fs::set_permissions(&self.dir, fs::Permissions::from_mode(0o755));
        if let Ok(entries) = fs::read_dir(&self.dir) {
            for entry in entries.flatten() {
                let _ = fs::set_permissions(entry.path(), fs::Permissions::from_mode(0o644));
            }
        }
    }
}

impl Drop for ReadOnlyDirGuard {
    fn drop(&mut self) {
        self.restore();
    }
}

fn kind_record(id: &str, kind: &str, state: &str, content: &str) -> Upsert {
    let raw = format!(
        r#"{{"id":"{id}","kind":"{kind}","title":"Title","content":"{content}","scope":"global","state":"{state}","data":{{"session":"s1"}},"createdAt":"2026-10-18T00:00:00.000Z"}}"#
    );
    Upsert {
        record_json: raw,
        search_text: content.to_string(),
        vector_text: content.to_string(),
    }
}

fn sample_upsert(id: &str, text: &str) -> Upsert {
    let rec = json!({
        "id": id,
        "kind": "memory-record",
        "title": id,
        "content": text,
        "scope": "global",
        "state": "active",
        "version": 1,
        "createdAt": "2026-10-18T00:00:00.000Z"
    });
    Upsert {
        record_json: rec.to_string(),
        search_text: text.to_string(),
        vector_text: text.to_string(),
    }
}

fn store_with(prefix: &str) -> TempDir {
    let dir = TempDir::new(prefix);
    let s = open(dir.path(), false).expect("open split store");
    s.put(PutRequest {
        upsert: vec![
            kind_record(
                "doc-1",
                "memory-document",
                "archived",
                "Caroline went to the support group. The group met on Tuesday.",
            ),
            kind_record(
                "doc-1-00000",
                "memory-record",
                "active",
                "Caroline went to the support group",
            ),
            kind_record(
                "doc-1-00001",
                "memory-record",
                "active",
                "The group met on Tuesday",
            ),
        ],
        ..Default::default()
    })
    .expect("first put");
    s.put(PutRequest {
        upsert: vec![
            kind_record(
                "doc-2",
                "memory-document",
                "archived",
                "Melanie painted a sunrise over the lake.",
            ),
            kind_record(
                "doc-2-00000",
                "memory-record",
                "active",
                "Melanie painted a sunrise over the lake",
            ),
            kind_record("idx-1", "memory-index", "active", "an index item"),
            kind_record("old-1", "memory-record", "archived", "an archived record"),
        ],
        ..Default::default()
    })
    .expect("second put");
    s.close().expect("close writer store");

    for suffix in ["-wal", "-shm"] {
        let sidecar = dir.path().join(format!("records.db{suffix}"));
        assert!(
            !sidecar.exists(),
            "records.db{suffix} outlived store.close()"
        );
    }
    dir
}

fn page_ids(records: &[PageRecord]) -> Vec<String> {
    records
        .iter()
        .map(|r| {
            let v: JsonValue = serde_json::from_str(&r.json).expect("valid page JSON");
            v["id"].as_str().expect("id string").to_string()
        })
        .collect()
}

fn words_input(query: &str) -> JsonMap<String, JsonValue> {
    let mut m = JsonMap::new();
    m.insert("query".to_string(), json!(query));
    m.insert("match".to_string(), json!("words"));
    m
}

// ======================= reader_test.go =======================

#[test]
fn test_open_reader_quiescent_store_never_writes() {
    let dir = store_with("hz-ro-quiescent");
    let ro_guard = ReadOnlyDirGuard::lock(dir.path());
    if !ro_guard.enforced {
        return;
    }
    let before = dir_state(dir.path());

    let reader = open_reader(dir.path()).expect("open_reader on 0555 dir");
    assert!(reader.read_only());
    assert!(reader.is_quiescent_reader());

    let snapshot = reader
        .get(GetRequest {
            revision: String::new(),
            ids: Some(Vec::new()),
        })
        .expect("reader.get");
    assert!(!snapshot.revision.is_empty());

    let result = reader
        .query(QueryRequest {
            revision: snapshot.revision.clone(),
            input: words_input("support group"),
            ..Default::default()
        })
        .expect("reader.query");
    assert_eq!(result.ids, vec!["doc-1-00000", "doc-1-00001"]);

    let (page, more) = reader
        .page(Scope::default(), 0, 10)
        .expect("reader.page");
    assert!(!more);
    assert_eq!(
        page_ids(&page),
        vec!["doc-1-00000", "doc-1-00001", "doc-2-00000"]
    );

    let (count, ids) = reader
        .tail(Scope::default(), 0, 10)
        .expect("reader.tail");
    assert_eq!(count, 3);
    assert_eq!(ids.len(), 3);

    let scores = reader
        .lexical_scores(
            &snapshot.revision,
            Scope::default(),
            &["support group".to_string()],
            std::slice::from_ref(&result.ids),
        )
        .expect("reader.lexical_scores");
    assert_eq!(scores.len(), 1);
    assert_eq!(scores[0].len(), 2);

    // Put on a reader must be rejected as read-only without touching disk.
    let put_err = reader
        .put(PutRequest {
            upsert: vec![sample_upsert("x", "blocked")],
            ..Default::default()
        })
        .unwrap_err();
    assert!(matches!(put_err, StoreError::ReadOnly(_)));

    reader.unchanged().expect("reader.unchanged");
    reader.close().expect("reader.close");

    let after = dir_state(dir.path());
    assert_eq!(
        before, after,
        "reader changed quiescent store directory:\nbefore: {before:?}\nafter:  {after:?}"
    );
}

#[test]
fn test_open_reader_creates_no_files_even_when_it_could() {
    let dir = store_with("hz-ro-nofiles");
    let before = dir_state(dir.path());

    let reader = open_reader(dir.path()).expect("open_reader in writable dir");
    let snap = reader.get(GetRequest::default()).expect("get all");
    assert_eq!(snap.records.len(), 7);

    let cur_rev = reader.current_revision().expect("current_revision");
    assert_eq!(cur_rev, snap.revision);

    let (rev_from_heads, heads) = reader.heads("", Scope::default()).expect("heads");
    assert_eq!(rev_from_heads, snap.revision);
    assert_eq!(heads.len(), 3);

    let (page, more) = reader.page(Scope::default(), 0, 10).expect("page");
    assert!(!more);
    assert_eq!(page.len(), 3);

    let (tail_cnt, tail_ids) = reader.tail(Scope::default(), 0, 10).expect("tail");
    assert_eq!(tail_cnt, 3);
    assert_eq!(
        tail_ids,
        vec!["doc-1-00000", "doc-1-00001", "doc-2-00000"]
    );

    let rec = reader
        .record(Scope::default(), "doc-1-00000")
        .expect("record")
        .expect("found doc-1-00000");
    assert_eq!(rec, page[0]);

    let (total, after_zero) = reader.count(Scope::default(), 0).expect("count");
    assert_eq!((total, after_zero), (3, 3));

    let qres = reader
        .query(QueryRequest {
            revision: snap.revision,
            input: words_input("sunrise lake"),
            ..Default::default()
        })
        .expect("query");
    assert_eq!(qres.ids, vec!["doc-2-00000"]);

    reader.unchanged().expect("unchanged");
    reader.close().expect("close");

    let after = dir_state(dir.path());
    assert_eq!(
        before, after,
        "reader created or modified files in writable directory"
    );

    // Also confirm unified layout (`horizon.db`) quiescent open_reader creates zero sidecars.
    let udir = TempDir::new("hz-ro-unified-nofiles");
    let ustore = open_unified(udir.path(), false).expect("open_unified");
    ustore
        .put(PutRequest {
            upsert: vec![sample_upsert("u1", "unified horizon record")],
            ..Default::default()
        })
        .expect("put unified");
    ustore.close().expect("close unified");
    for suffix in ["-wal", "-shm"] {
        assert!(!udir.path().join(format!("horizon.db{suffix}")).exists());
    }
    let ubefore = dir_state(udir.path());
    let ureader = open_reader(udir.path()).expect("open_reader unified");
    assert!(ureader.is_unified());
    let (ucount, uids) = ureader.tail(Scope::default(), 0, 10).expect("unified tail");
    assert_eq!((ucount, uids), (1, vec!["u1".to_string()]));
    ureader.unchanged().expect("unified unchanged");
    ureader.close().expect("unified close");
    assert_eq!(ubefore, dir_state(udir.path()));
}

#[test]
fn test_open_reader_reads_a_live_writer() {
    let dir = store_with("hz-ro-live");
    let writer = open(dir.path(), false).expect("open live writer");
    writer
        .put(PutRequest {
            upsert: vec![kind_record(
                "doc-3-00000",
                "memory-record",
                "active",
                "Caroline adopted a dog",
            )],
            ..Default::default()
        })
        .expect("put uncheckpointed WAL frame");

    for suffix in ["-wal", "-shm"] {
        assert!(
            dir.path().join(format!("records.db{suffix}")).exists(),
            "open writer missing records.db{suffix}"
        );
    }

    let mut ro_guard = ReadOnlyDirGuard::lock(dir.path());
    if !ro_guard.enforced {
        writer.close().unwrap();
        return;
    }

    let list_names = |p: &Path| -> Vec<String> {
        let mut v: Vec<String> = fs::read_dir(p)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        v.sort();
        v
    };
    let files_before = list_names(dir.path());

    let reader = open_reader(dir.path()).expect("open_reader alongside live writer");
    for i in 0..20usize {
        let id = format!("doc-4-{i:05}");
        writer
            .put(PutRequest {
                upsert: vec![kind_record(
                    &id,
                    "memory-record",
                    "active",
                    "a walk on the beach",
                )],
                ..Default::default()
            })
            .expect("live writer put");
        let (count, _) = reader
            .tail(Scope::default(), 0, 0)
            .expect("reader.tail live");
        assert_eq!(
            count,
            4 + i + 1,
            "after commit {i} reader counted {count} instead of {}",
            4 + i + 1
        );
    }

    let q = reader
        .query(QueryRequest {
            input: words_input("beach"),
            ..Default::default()
        })
        .expect("live query");
    assert_eq!(q.ids.len(), 20);

    reader.unchanged().expect("live reader unchanged");
    assert_eq!(list_names(dir.path()), files_before);

    reader.close().expect("close reader");
    ro_guard.restore();
    writer.close().expect("close writer");
}

#[test]
fn test_open_reader_notices_a_quiescent_store_changing() {
    let dir = store_with("hz-ro-changing");
    let reader = open_reader(dir.path()).expect("open_reader");
    reader.get(GetRequest::default()).expect("initial get");
    reader.unchanged().expect("initially unchanged");

    // Ensure distinct wall-clock / file modification stamp when writer checkpoints on close.
    std::thread::sleep(Duration::from_millis(15));

    let writer = open(dir.path(), false).expect("open writer");
    writer
        .put(PutRequest {
            upsert: vec![kind_record(
                "doc-3-00000",
                "memory-record",
                "active",
                "Caroline adopted a dog",
            )],
            ..Default::default()
        })
        .expect("writer put");
    writer.close().expect("writer close checkpoints main db");

    let err = reader
        .unchanged()
        .expect_err("unchanged must fail with Changed after checkpoint");
    assert!(err.is_changed(), "expected StoreError::Changed, got {err:?}");
    assert!(retryable(&err), "Changed error must be retryable");
    reader.close().expect("close stale reader");

    // Reopening a fresh reader sees the updated quiescent store cleanly.
    let refreshed = open_reader(dir.path()).expect("reopen reader");
    let (total, _) = refreshed.count(Scope::default(), 0).expect("count");
    assert_eq!(total, 4);
    refreshed.unchanged().expect("refreshed unchanged");
    refreshed.close().expect("close refreshed");
}

#[test]
fn test_open_reader_of_no_store_and_open_reader_db_modes() {
    // 1. TestOpenReaderOfNoStore: non-existent store fails with NotFound and creates 0 files.
    let empty_dir = TempDir::new("hz-ro-nostore");
    let err = match open_reader(empty_dir.path()) {
        Ok(_) => panic!("open_reader on empty directory must fail"),
        Err(e) => e,
    };
    match err {
        StoreError::Io(io_err) => assert_eq!(io_err.kind(), ErrorKind::NotFound),
        other => panic!("expected StoreError::Io(NotFound), got {other:?}"),
    }
    assert_eq!(
        fs::read_dir(empty_dir.path()).unwrap().count(),
        0,
        "open_reader created files in empty directory"
    );

    // 2. TestOpenReaderDBModes — Rollback-journal SQLite database (`mode=ro`, non-immutable).
    let plain_dir = TempDir::new("hz-ro-plaindb");
    let plain_path = plain_dir.path().join("plain.db");
    {
        let conn = Connection::open(&plain_path).expect("create plain rollback-journal db");
        conn.execute_batch("CREATE TABLE t(x); INSERT INTO t VALUES(1);")
            .expect("seed plain db");
    }
    let ro_guard = ReadOnlyDirGuard::lock(plain_dir.path());
    if ro_guard.enforced {
        let before = dir_state(plain_dir.path());
        let (db, check) = open_reader_db(&plain_path).expect("open_reader_db plain.db");
        let n: i64 = db
            .query_row("SELECT count(*) FROM t", [], |r| r.get(0))
            .expect("count plain.db");
        assert_eq!(n, 1);
        check().expect("plain.db check");
        drop(db);
        assert_eq!(before, dir_state(plain_dir.path()));

        let missing_err = match open_reader_db(plain_dir.path().join("missing.db")) {
            Ok(_) => panic!("expected NotFound for missing.db"),
            Err(e) => e,
        };
        match missing_err {
            StoreError::Io(io_err) => assert_eq!(io_err.kind(), ErrorKind::NotFound),
            other => panic!("expected NotFound for missing.db, got {other:?}"),
        }
    }
    drop(ro_guard);

    // 3. TestOpenReaderDBModes — Quiescent WAL (`immutable=1`) vs Live WAL (`mode=ro`).
    let wal_dir = TempDir::new("hz-ro-walmodes");
    let wal_path = wal_dir.path().join("wal.db");
    {
        let conn = Connection::open(&wal_path).expect("create wal.db");
        conn.execute_batch("PRAGMA journal_mode=WAL; CREATE TABLE items(v INT); INSERT INTO items VALUES(10);")
            .expect("init wal.db");
    }
    assert!(!wal_dir.path().join("wal.db-wal").exists());

    // Quiescent WAL mode: immutable=1 creates no sidecars, and check() flags external checkpoint!
    let before_wal = dir_state(wal_dir.path());
    let (q_conn, q_check) = open_reader_db(&wal_path).expect("open_reader_db quiescent wal");
    let sum1: i64 = q_conn
        .query_row("SELECT SUM(v) FROM items", [], |r| r.get(0))
        .unwrap();
    assert_eq!(sum1, 10);
    assert_eq!(before_wal, dir_state(wal_dir.path()));
    q_check().expect("quiescent check before write");

    std::thread::sleep(Duration::from_millis(15));
    let live_writer = Connection::open(&wal_path).expect("open live wal writer");
    live_writer
        .execute("INSERT INTO items VALUES(20)", [])
        .expect("insert 20 in WAL");
    assert!(wal_dir.path().join("wal.db-wal").exists());

    // Live WAL mode: while -wal & -shm exist, open_reader_db opens mode=ro (not immutable) and sees live commits!
    let (live_conn, live_check) = open_reader_db(&wal_path).expect("open_reader_db live wal");
    live_writer
        .execute("INSERT INTO items VALUES(30)", [])
        .expect("insert 30 in live WAL");
    let live_sum: i64 = live_conn
        .query_row("SELECT SUM(v) FROM items", [], |r| r.get(0))
        .unwrap();
    assert_eq!(live_sum, 60);
    live_check().expect("live WAL check stays Ok(()) across commits");

    drop(live_conn);
    drop(live_writer); // Checkpoints into wal.db on last normal connection close!
    assert!(
        q_check().unwrap_err().is_changed(),
        "immutable reader check must detect checkpoint into main WAL file"
    );
    drop(q_conn);
}

fn make_hot_journal_db() -> (TempDir, PathBuf) {
    let build_dir = TempDir::new("hz-hotj-src");
    let src_path = build_dir.path().join("index.db");
    let src_journal = build_dir.path().join("index.db-journal");

    let conn = Connection::open(&src_path).expect("open rollback db");
    conn.execute_batch(
        "PRAGMA journal_mode=DELETE;
         PRAGMA cache_size=8;
         CREATE TABLE t(x);
         WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<400)
         INSERT INTO t SELECT randomblob(1000) FROM n;",
    )
    .expect("populate 400 rows");

    conn.execute_batch("BEGIN IMMEDIATE; UPDATE t SET x = randomblob(1000);")
        .expect("spill dirty pages into main db + hot rollback journal");
    assert!(
        src_journal.exists(),
        "cache_size=8 update of 400KB must spill hot -journal"
    );

    let crash_dir = TempDir::new("hz-hotj-crash");
    let crash_path = crash_dir.path().join("index.db");
    let crash_journal = crash_dir.path().join("index.db-journal");
    fs::copy(&src_path, &crash_path).expect("copy crashed index.db");
    fs::copy(&src_journal, &crash_journal).expect("copy crashed index.db-journal");

    let _ = conn.execute_batch("ROLLBACK;");
    (crash_dir, crash_path)
}

#[test]
fn test_open_reader_db_of_a_hot_journal() {
    let (crash_dir, crash_path) = make_hot_journal_db();
    let mut ro_guard = ReadOnlyDirGuard::lock(crash_dir.path());
    if !ro_guard.enforced {
        return;
    }
    let before = dir_state(crash_dir.path());

    let err = match open_reader_db(&crash_path) {
        Ok(_) => panic!("reader must refuse hot rollback journal when unable to roll back"),
        Err(e) => e,
    };
    match &err {
        StoreError::Sqlite(rusqlite::Error::SqliteFailure(ffi, _)) => {
            assert_eq!(
                ffi.extended_code,
                rusqlite::ffi::SQLITE_READONLY_ROLLBACK,
                "expected SQLITE_READONLY_ROLLBACK, got {ffi:?}"
            );
        }
        other => panic!("expected SQLITE_READONLY_ROLLBACK, got {other:?}"),
    }
    assert!(retryable(&err), "hot journal error must be retryable");
    assert_eq!(
        before,
        dir_state(crash_dir.path()),
        "failed reader modified hot-journal directory"
    );

    // Once permissions allow the writer to reopen, SQLite rolls back the hot journal and recovers all 400 rows.
    ro_guard.restore();
    {
        let writer = Connection::open(&crash_path).expect("writer reopens hot journal");
        let n: i64 = writer
            .query_row("SELECT count(*) FROM t", [], |r| r.get(0))
            .expect("writer rolls back journal and reads 400 rows");
        assert_eq!(n, 400);
    }
    let (recovered_db, check) =
        open_reader_db(&crash_path).expect("open_reader_db succeeds after writer rollback");
    let n: i64 = recovered_db
        .query_row("SELECT count(*) FROM t", [], |r| r.get(0))
        .unwrap();
    assert_eq!(n, 400);
    check().expect("unchanged check");
}

#[test]
fn test_page_tail_record_count_and_reader_runs_no_runtime() {
    let dir = store_with("hz-ro-pagination");
    let reader = open_reader(dir.path()).expect("open_reader");

    // TestReaderRunsNoRuntime
    let rt_err = match reader.start_runtime() {
        Ok(_) => panic!("reader store must refuse start_runtime"),
        Err(e) => e,
    };
    assert_eq!(rt_err.to_string(), "a reader store runs no query runtime");

    // TestPage (limit validation + cursor pagination + exact match with Heads)
    let zero_err = reader.page(Scope::default(), 0, 0).unwrap_err();
    assert_eq!(
        zero_err.to_string(),
        "a records page needs a positive limit"
    );

    let (first, more) = reader.page(Scope::default(), 0, 2).expect("page 1");
    assert!(more);
    assert_eq!(page_ids(&first), vec!["doc-1-00000", "doc-1-00001"]);
    assert!(first[0].seq < first[1].seq && first[0].version > 0);

    let (second, more) = reader
        .page(Scope::default(), first[1].seq, 2)
        .expect("page 2");
    assert!(!more);
    assert_eq!(page_ids(&second), vec!["doc-2-00000"]);

    let (last, more) = reader
        .page(Scope::default(), second[0].seq, 2)
        .expect("page 3");
    assert!(!more);
    assert!(last.is_empty());

    let (_, heads) = reader.heads("", Scope::default()).expect("heads");
    let (all, more_all) = reader.page(Scope::default(), 0, 100).expect("all page");
    assert!(!more_all);
    assert_eq!(all.len(), heads.len());
    for (i, head) in heads.iter().enumerate() {
        assert_eq!(all[i].version, head.version);
        assert!(all[i].json.contains(&format!(r#""id":"{}""#, head.id)));
    }

    // TestTail
    let (count1, ids1) = reader
        .tail(Scope::default(), heads[0].version, 1)
        .expect("tail after head 0");
    assert_eq!(count1, 2);
    assert_eq!(ids1, vec![heads[1].id.clone()]);

    let (count_end, ids_end) = reader
        .tail(Scope::default(), heads[2].version, 10)
        .expect("tail after last head");
    assert_eq!(count_end, 0);
    assert!(ids_end.is_empty());

    // TestRecord
    for (i, id) in page_ids(&all).iter().enumerate() {
        let got = reader
            .record(Scope::default(), id)
            .expect("record ok")
            .expect("head found");
        assert_eq!(got, all[i]);
    }
    for non_head in ["doc-1", "idx-1", "old-1", "nobody", ""] {
        assert_eq!(
            reader.record(Scope::default(), non_head).expect("record ok"),
            None,
            "expected None for {non_head:?}"
        );
    }

    // TestCount
    for version in [0, heads[0].version, heads[2].version] {
        let (total, after) = reader.count(Scope::default(), version).expect("count");
        let (tail_cnt, _) = reader.tail(Scope::default(), version, 0).expect("tail 0");
        assert_eq!(total, all.len());
        assert_eq!(after, tail_cnt);
    }
    reader.close().expect("close reader");

    // Scope filtering, deleted tombstones, version-order vs seq-order on update,
    // >256 PAGE_BATCH crossing, and `data.sourceId` on arbitrary records without `Scope.source_ids` filter!
    let sdir = TempDir::new("hz-ro-scopes-tombstones");
    let s = open(sdir.path(), false).expect("open store");
    let mk_scoped = |id: &str,
                     kind: &str,
                     scope: &str,
                     ws: Option<&str>,
                     sess: Option<&str>,
                     source_id: Option<&str>,
                     text: &str|
     -> Upsert {
        let mut obj = json!({
            "id": id,
            "kind": kind,
            "title": id,
            "content": text,
            "scope": scope,
            "state": "active",
            "createdAt": "2026-10-18T00:00:00.000Z"
        });
        let map = obj.as_object_mut().unwrap();
        if let Some(w) = ws {
            map.insert("workspaceId".into(), json!(w));
        }
        if let Some(se) = sess {
            map.insert("sessionId".into(), json!(se));
        }
        if let Some(sid) = source_id {
            map.insert("data".into(), json!({ "sourceId": sid }));
        }
        Upsert {
            record_json: obj.to_string(),
            search_text: text.to_string(),
            vector_text: text.to_string(),
        }
    };

    s.put(PutRequest {
        upsert: vec![
            mk_scoped("g-plain", "note", "global", None, None, None, "global 1"),
            mk_scoped(
                "g-with-src",
                "note",
                "global",
                None,
                None,
                Some("src-alpha"),
                "global with data.sourceId",
            ),
            mk_scoped(
                "src-meta",
                "memory-source",
                "global",
                None,
                None,
                Some("src-alpha"),
                "internal source record excluded from heads",
            ),
            mk_scoped(
                "p-ws1",
                "note",
                "project",
                Some("ws-1"),
                None,
                Some("src-beta"),
                "project ws-1 with sourceId",
            ),
            mk_scoped("p-ws2", "note", "project", Some("ws-2"), None, None, "project ws-2"),
            mk_scoped(
                "s-ws1-s1",
                "note",
                "session",
                Some("ws-1"),
                Some("sess-1"),
                Some("src-gamma"),
                "session ws-1/sess-1",
            ),
            mk_scoped(
                "s-ws1-s2",
                "note",
                "session",
                Some("ws-1"),
                Some("sess-2"),
                None,
                "session ws-1/sess-2",
            ),
            mk_scoped("to-delete", "note", "global", None, None, None, "ephemeral"),
        ],
        ..Default::default()
    })
    .expect("seed scoped records");

    // Delete `to-delete` (creating tombstone rev_to IS NOT NULL) and update `g-plain`
    // (preserving `g-plain`'s early `seq` while giving it a newer `rowid`/`version`!).
    s.put(PutRequest {
        upsert: vec![mk_scoped(
            "g-plain",
            "note",
            "global",
            None,
            None,
            None,
            "global 1 updated",
        )],
        delete: vec!["to-delete".to_string()],
        ..Default::default()
    })
    .expect("update g-plain and delete to-delete");

    // Without Scope.source_ids filter:
    // - Default Scope{} sees global records (`g-plain` and `g-with-src`), excludes `project`/`session`,
    //   excludes `memory-source`, and excludes deleted tombstone `to-delete`.
    let (def_page, _) = s.page(Scope::default(), 0, 20).expect("default page");
    assert_eq!(
        page_ids(&def_page),
        vec!["g-plain", "g-with-src"],
        "Page keeps write seq order and includes records with data.sourceId when Scope.source_ids is empty"
    );
    // Tail orders by `version` (`rowid`), so updated `g-plain` comes AFTER `g-with-src`!
    let (def_tail_cnt, def_tail_ids) = s.tail(Scope::default(), 0, 20).expect("default tail");
    assert_eq!(def_tail_cnt, 2);
    assert_eq!(def_tail_ids, vec!["g-with-src", "g-plain"]);
    assert!(s.record(Scope::default(), "g-with-src").unwrap().is_some());
    assert_eq!(s.record(Scope::default(), "to-delete").unwrap(), None);
    assert_eq!(s.record(Scope::default(), "src-meta").unwrap(), None);
    assert_eq!(s.count(Scope::default(), 0).unwrap(), (2, 2));

    // Workspace + Session scope without Scope.source_ids includes global + ws-1 project + ws-1/sess-1 session,
    // including those carrying arbitrary `data.sourceId` (`g-with-src`, `p-ws1`, `s-ws1-s1`)!
    let ws1_s1 = Scope {
        workspace_id: Some("ws-1".to_string()),
        session_id: Some("sess-1".to_string()),
        source_ids: Vec::new(),
    };
    let (ws_page, _) = s.page(ws1_s1.clone(), 0, 20).expect("ws1_s1 page");
    assert_eq!(
        page_ids(&ws_page),
        vec!["g-plain", "g-with-src", "p-ws1", "s-ws1-s1"]
    );
    let (_, ws_heads) = s.heads("", ws1_s1.clone()).expect("ws1_s1 heads");
    assert_eq!(ws_heads.len(), 4);
    assert_eq!(s.count(ws1_s1.clone(), 0).unwrap(), (4, 4));
    assert!(s.record(ws1_s1.clone(), "p-ws1").unwrap().is_some());
    assert_eq!(s.record(ws1_s1.clone(), "p-ws2").unwrap(), None);
    assert_eq!(s.record(ws1_s1, "s-ws1-s2").unwrap(), None);

    // Also confirm Go `reader.go` parity when `Scope.source_ids` IS set on `page`/`tail`/`record`/`count`:
    // Go `reader.go` scans SQL columns without decoding `record_json` into `r.Data`, so `r.data_source_id()` is `""`.
    let with_source_filter = Scope {
        source_ids: vec!["src-alpha".to_string()],
        ..Default::default()
    };
    assert!(s.page(with_source_filter.clone(), 0, 20).unwrap().0.is_empty());
    assert_eq!(s.tail(with_source_filter.clone(), 0, 20).unwrap(), (0, Vec::<String>::new()));
    assert_eq!(s.record(with_source_filter.clone(), "g-with-src").unwrap(), None);
    assert_eq!(s.count(with_source_filter, 0).unwrap(), (0, 0));

    // Multi-batch Page pagination (> 256 PAGE_BATCH rows):
    let mut bulk = Vec::with_capacity(300);
    for i in 0..300 {
        bulk.push(sample_upsert(&format!("bulk-{i:03}"), "batch item"));
    }
    s.put(PutRequest {
        upsert: bulk,
        ..Default::default()
    })
    .expect("bulk put");
    let mut cursor = 0i64;
    let mut collected = 0usize;
    loop {
        let (chunk, has_more) = s.page(Scope::default(), cursor, 130).expect("paged bulk");
        collected += chunk.len();
        if !has_more {
            break;
        }
        cursor = chunk.last().unwrap().seq;
    }
    assert_eq!(collected, 302); // 2 global + 300 bulk
    s.close().expect("close");
}

// ======================= runtime_test.go =======================

#[test]
fn test_lexical_scores_follow_the_ranking_and_pinned_revision_invariance() {
    let dir = store_with("hz-lex-scores");
    let reader = open_reader(dir.path()).expect("open_reader");

    // Argument length mismatch validation
    let mismatch = reader
        .lexical_scores("", Scope::default(), &["q1".to_string()], &[])
        .unwrap_err();
    assert!(mismatch
        .to_string()
        .contains("lexical scores take one id list per query"));

    let snapshot = reader
        .get(GetRequest {
            revision: String::new(),
            ids: Some(Vec::new()),
        })
        .expect("get revision");

    let queries = vec![
        "Caroline support group Tuesday".to_string(),
        "sunrise lake".to_string(),
    ];
    let mut ranked: Vec<Vec<String>> = Vec::new();
    for q in &queries {
        let res = reader
            .query(QueryRequest {
                revision: snapshot.revision.clone(),
                input: words_input(q),
                ..Default::default()
            })
            .expect("query words");
        assert!(!res.ids.is_empty());
        let mut ids = res.ids;
        ids.push("doc-404".to_string());
        ranked.push(ids);
    }

    let scores = reader
        .lexical_scores(&snapshot.revision, Scope::default(), &queries, &ranked)
        .expect("lexical_scores at snapshot");
    for q in 0..queries.len() {
        let got = &scores[q];
        assert_eq!(got.len(), ranked[q].len());
        assert_eq!(
            got[got.len() - 1],
            0.0,
            "unranked doc-404 must score 0.0"
        );
        for i in 0..got.len() - 1 {
            assert!(got[i] > 0.0, "ranked hit must have positive score");
            if i > 0 {
                assert!(
                    got[i] <= got[i - 1],
                    "query {:?}: scores {:?} do not follow ranking {:?}",
                    queries[q],
                    got,
                    ranked[q]
                );
            }
        }
    }
    reader.close().expect("close reader");

    // Appending a later record changes current corpus BM25 statistics,
    // while pinned historical `snapshot.revision` scores remain bit-identical!
    let writer = open(dir.path(), false).expect("open writer");
    writer
        .put(PutRequest {
            upsert: vec![kind_record(
                "doc-3-00000",
                "memory-record",
                "active",
                "the support group met by the lake on Tuesday",
            )],
            ..Default::default()
        })
        .expect("append doc-3-00000");

    let live = open_reader(dir.path()).expect("open live reader");
    let pinned = live
        .lexical_scores(&snapshot.revision, Scope::default(), &queries, &ranked)
        .expect("pinned lexical_scores");
    assert_eq!(
        pinned, scores,
        "pinned historical revision lexical scores changed after later write"
    );

    let current = live
        .lexical_scores("", Scope::default(), &queries, &ranked)
        .expect("current lexical_scores");
    assert_ne!(
        current, scores,
        "new write did not alter current corpus lexical scores"
    );

    live.close().expect("close live");
    writer.close().expect("close writer");
}

#[test]
fn test_start_runtime_builds_lexical_post_stop_fallback_and_restartability() {
    let dir = TempDir::new("hz-runtime-lifecycle");
    let s = open(dir.path(), false).expect("open store");

    let rt = s.start_runtime().expect("start_runtime 1");
    let dup_err = match s.start_runtime() {
        Ok(_) => panic!("second start_runtime while running must fail"),
        Err(e) => e,
    };
    assert_eq!(dup_err.to_string(), "records runtime is already running");

    let rev1 = s
        .put(PutRequest {
            upsert: vec![sample_upsert("a", "dog"), sample_upsert("b", "lake")],
            ..Default::default()
        })
        .expect("put a, b");

    // Put wakes the background lexical worker automatically without requiring a query first.
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let indexed: i64 = s
            .write_db()
            .lock()
            .query_row("SELECT count(*) FROM lexical_documents", [], |r| r.get(0))
            .expect("count lexical_documents");
        if indexed == 2 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "runtime did not build lexical index after put"
        );
        std::thread::sleep(Duration::from_millis(2));
    }

    let qreq = QueryRequest {
        revision: rev1,
        input: words_input("dog"),
        ..Default::default()
    };
    let first = s.query(qreq.clone()).expect("cold runtime query");
    assert_eq!(first.ids, vec!["a"]);
    let second = s.query(qreq.clone()).expect("warm cached runtime query");
    assert_eq!(second.ids, vec!["a"]);

    // Stop runtime: post-stop query fallback must still succeed!
    rt.stop();
    let third = s
        .query(qreq)
        .expect("post-stop stateless query fallback must succeed");
    assert_eq!(third.ids, vec!["a"]);

    // Restartability: calling start_runtime() again after stop() must succeed!
    let rt2 = s
        .start_runtime()
        .expect("start_runtime must succeed again after stop()");
    let rev2 = s
        .put(PutRequest {
            upsert: vec![sample_upsert("c", "dog forest")],
            ..Default::default()
        })
        .expect("put c");
    let deadline2 = Instant::now() + Duration::from_secs(3);
    loop {
        let indexed: i64 = s
            .write_db()
            .lock()
            .query_row("SELECT count(*) FROM lexical_documents", [], |r| r.get(0))
            .unwrap();
        if indexed == 3 {
            break;
        }
        assert!(
            Instant::now() < deadline2,
            "restarted runtime did not build lexical index"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    let res2 = s
        .query(QueryRequest {
            revision: rev2,
            input: words_input("forest"),
            ..Default::default()
        })
        .expect("query restarted runtime");
    assert_eq!(res2.ids, vec!["c"]);

    rt2.stop();
    s.close().expect("close store");
}

#[test]
fn test_serve_using_runs_runtime_and_closes_server_on_error() {
    let sock_dir = TempDir::short_socket_dir("su");
    let sock_path = sock_dir.path().join("s");
    assert!(sock_path.as_os_str().len() < 95);

    let store_dir = TempDir::new("hz-serve-using-store");
    let s = open(store_dir.path(), false).expect("open store");

    // 1. Error path: if start_runtime fails inside serve_using (e.g., runtime already running,
    // or reader store), serve_using must close & unlink the bound socket!
    {
        let held_rt = s.start_runtime().expect("pre-hold runtime");
        let err_sock = sock_dir.path().join("e");
        let err = s
            .serve_using(&CancelToken::new(), &err_sock, |_tok, _raw| {
                Ok(json!({"ok": true}))
            })
            .expect_err("serve_using must fail when runtime is already running");
        assert_eq!(err.to_string(), "records runtime is already running");
        assert!(
            !err_sock.exists(),
            "serve_using leaked bound socket file after start_runtime error"
        );
        // Re-listening on err_sock must immediately succeed!
        let probe_srv = localrpc::listen(&err_sock).expect("re-listen after error cleanup");
        probe_srv.close().expect("close probe server");
        held_rt.stop();
    }

    // 2. Normal path: serve_using starts runtime before serving requests and stops it upon return.
    let cancel = CancelToken::new();
    let srv_cancel = cancel.clone();
    let s_srv = s.clone();
    let s_handler = s.clone();
    let sock_srv = sock_path.clone();
    let (running_tx, running_rx) = std::sync::mpsc::sync_channel(1);

    let join = std::thread::spawn(move || {
        s_srv.serve_using(&srv_cancel, &sock_srv, move |tok, raw| {
            // Confirm runtime is active while handling the request!
            let active = matches!(
                s_handler.start_runtime(),
                Err(e) if e.to_string() == "records runtime is already running"
            );
            let _ = running_tx.try_send(active);
            s_handler
                .dispatch_with_cancel(Some(tok), raw)
                .map_err(|e| anyhow::anyhow!(e.to_string()))
        })
    });

    let mut conn = connect_with_retry(&sock_path, Duration::from_secs(3));
    conn.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    conn.set_write_timeout(Some(Duration::from_secs(3))).unwrap();

    let put_frame = serde_json::to_string(&json!({
        "operation": "put",
        "upsert": [sample_upsert("a", "dog")]
    }))
    .unwrap();
    writeln!(conn, "{put_frame}").expect("send put");
    let mut reader = BufReader::new(conn.try_clone().unwrap());
    let mut line = String::new();
    reader.read_line(&mut line).expect("read reply");
    let reply: JsonValue = serde_json::from_str(&line).expect("parse reply");
    assert!(reply["revision"].as_str().is_some_and(|r| !r.is_empty()));
    assert!(
        running_rx.recv_timeout(Duration::from_secs(2)).unwrap(),
        "serve_using handled request without running query runtime"
    );

    // Background lexical worker started by serve_using must index the put automatically.
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let indexed: i64 = s
            .write_db()
            .lock()
            .query_row("SELECT count(*) FROM lexical_documents", [], |r| r.get(0))
            .unwrap();
        if indexed == 1 {
            break;
        }
        assert!(Instant::now() < deadline, "serve_using lexical worker did not index put");
        std::thread::sleep(Duration::from_millis(2));
    }

    drop(reader);
    drop(conn);
    cancel.cancel();
    join.join().expect("join thread").expect("serve_using clean exit");
    assert!(!sock_path.exists(), "serve_using must unlink socket on exit");

    // Runtime must have been stopped when serve_using returned, so start_runtime() succeeds again!
    let after_rt = s
        .start_runtime()
        .expect("serve_using left runtime running after exit");
    after_rt.stop();
    s.close().expect("close store");
}

#[test]
fn test_runtime_reports_through_logger_and_survives_panic() {
    let dir = TempDir::new("hz-runtime-logger");
    let s = open(dir.path(), false).expect("open store");

    let (tx, rx) = std::sync::mpsc::channel::<String>();
    let tx_arc = Mutex::new(tx);
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_c = Arc::clone(&calls);

    s.set_logger(Some(Arc::new(move |line: &str| {
        if calls_c.fetch_add(1, Ordering::SeqCst) == 0 {
            panic!("logger bug");
        }
        let _ = tx_arc.lock().unwrap().send(line.to_string());
    })));

    let rt = s.start_runtime().expect("start_runtime");
    // Drop FTS virtual tables after open so `build_lexical`'s `save_lexical` fails deterministically
    // and rolls back `lexical_documents` on every wake!
    {
        let conn = s.write_db().lock();
        conn.execute_batch("DROP TABLE lexical_terms; DROP TABLE lexical_fts;")
            .expect("drop lexical_fts to inject lexical build failure");
    }

    s.put(PutRequest {
        upsert: vec![sample_upsert("a", "dog")],
        ..Default::default()
    })
    .expect("put a");

    let first_msg = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("expected panic report from lexical worker");
    assert!(
        first_msg.starts_with("records query preparation panicked: logger bug"),
        "unexpected panic message: {first_msg:?}"
    );
    assert!(
        !first_msg.ends_with('\n'),
        "logger message must not have trailing newline: {first_msg:?}"
    );

    // Worker thread survived the panic: a second write triggers a normal error report through logger!
    s.put(PutRequest {
        upsert: vec![sample_upsert("b", "cat")],
        ..Default::default()
    })
    .expect("put b");

    let second_msg = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("expected error report on next wake after panic");
    assert!(
        second_msg.starts_with("records query preparation: ") && !second_msg.ends_with('\n'),
        "unexpected logger report: {second_msg:?}"
    );

    rt.stop();
    s.close().expect("close");
}

#[test]
fn test_runtime_reports_to_stderr_without_logger() {
    if std::env::var_os("HZ_STDERR_SUBPROC").is_some() {
        let dir = TempDir::new("hz-stderr-child");
        let s = open(dir.path(), false).expect("open child store");
        s.set_logger(Some(Arc::new(|_| {
            panic!("the cleared logger was called");
        })));
        s.set_logger(None);

        {
            let conn = s.write_db().lock();
            conn.execute_batch("DROP TABLE lexical_terms; DROP TABLE lexical_fts;")
                .expect("drop fts in child");
        }
        let rt = s.start_runtime().expect("start child runtime");
        s.put(PutRequest {
            upsert: vec![sample_upsert("a", "dog")],
            ..Default::default()
        })
        .expect("child put");

        // Wait until parent reads our stderr line and closes stdin, then shut down cleanly.
        let mut buf = [0u8; 1];
        let _ = std::io::stdin().read(&mut buf);
        rt.stop();
        s.close().expect("close child store");
        return;
    }

    let exe = std::env::current_exe().expect("current test binary path");
    let mut child = Command::new(exe)
        .args([
            "--exact",
            "test_runtime_reports_to_stderr_without_logger",
            "--nocapture",
        ])
        .env("HZ_STDERR_SUBPROC", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn stderr test subprocess");

    let child_stderr = child.stderr.take().expect("piped stderr");
    let (line_tx, line_rx) = std::sync::mpsc::sync_channel::<String>(4);
    let reader_thread = std::thread::spawn(move || {
        let mut br = BufReader::new(child_stderr);
        loop {
            let mut line = String::new();
            match br.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    if line.starts_with("records query preparation: ") {
                        let _ = line_tx.send(line);
                        break;
                    }
                }
            }
        }
    });

    let got = line_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("did not receive runtime error report on stderr");
    assert!(
        got.starts_with("records query preparation: ") && got.ends_with('\n'),
        "unexpected stderr line: {got:?}"
    );

    // Close child stdin so child stops runtime and exits cleanly.
    drop(child.stdin.take());
    let status = child.wait().expect("wait child");
    assert!(status.success(), "child exited with {status}");
    let _ = reader_thread.join();
}

// ======================= serve_test.go =======================

fn connect_with_retry(path: &Path, timeout: Duration) -> UnixStream {
    let deadline = Instant::now() + timeout;
    loop {
        match UnixStream::connect(path) {
            Ok(conn) => return conn,
            Err(e) => {
                assert!(
                    Instant::now() < deadline,
                    "timed out connecting to {}: {e}",
                    path.display()
                );
                std::thread::sleep(Duration::from_millis(2));
            }
        }
    }
}

fn rpc_roundtrip(
    conn: &mut UnixStream,
    reader: &mut BufReader<UnixStream>,
    req: &JsonValue,
) -> JsonValue {
    conn.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    conn.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
    let encoded = serde_json::to_string(req).expect("encode rpc req");
    writeln!(conn, "{encoded}").expect("write rpc line");
    conn.flush().expect("flush rpc line");
    let mut line = String::new();
    let n = reader.read_line(&mut line).expect("read rpc line");
    assert!(n > 0, "unexpected EOF on rpc stream");
    serde_json::from_str(&line).expect("decode rpc response")
}

fn check_concurrent_serve_cas(sock_path: &Path, expected_hash: &str) {
    let barrier = Arc::new(Barrier::new(16));
    let mut reader_handles = Vec::with_capacity(8);
    let mut writer_handles = Vec::with_capacity(8);

    for i in 0..8 {
        let p_read = sock_path.to_path_buf();
        let h_read = expected_hash.to_string();
        let b_read = Arc::clone(&barrier);
        reader_handles.push(std::thread::spawn(move || {
            b_read.wait();
            for _ in 0..10 {
                let mut c = UnixStream::connect(&p_read).expect("reader connect");
                c.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                c.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
                let mut r = BufReader::new(c.try_clone().unwrap());
                let resp = rpc_roundtrip(
                    &mut c,
                    &mut r,
                    &json!({
                        "operation": "query",
                        "revision": h_read,
                        "input": { "query": "dog", "match": "words", "expand": true }
                    }),
                );
                let ids: Vec<String> =
                    serde_json::from_value(resp["ids"].clone()).expect("reader ids");
                assert_eq!(ids, vec!["b"], "concurrent pinned read mismatch: {resp}");
            }
        }));

        let p_write = sock_path.to_path_buf();
        let h_write = expected_hash.to_string();
        let b_write = Arc::clone(&barrier);
        writer_handles.push(std::thread::spawn(move || {
            b_write.wait();
            let req = json!({
                "operation": "put",
                "expectedRevision": h_write,
                "upsert": [sample_upsert(&format!("writer-{i}"), "dog pine")]
            });
            let mut c = UnixStream::connect(&p_write).expect("writer connect");
            c.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            c.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut r = BufReader::new(c.try_clone().unwrap());
            rpc_roundtrip(&mut c, &mut r, &req)
        }));
    }

    for rh in reader_handles {
        rh.join().expect("reader thread panicked");
    }

    let mut winners = 0usize;
    let mut conflicts = 0usize;
    for wh in writer_handles {
        let resp = wh.join().expect("writer thread panicked");
        if resp
            .get("revision")
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.is_empty())
        {
            winners += 1;
        } else if resp.get("error").and_then(|v| v.as_str())
            == Some(&StoreError::Conflict.to_string())
        {
            conflicts += 1;
        } else {
            panic!("unexpected concurrent CAS reply: {resp}");
        }
    }
    assert_eq!(
        (winners, conflicts),
        (1, 7),
        "expected exactly 1 CAS winner and 7 conflicts"
    );
}

#[test]
fn test_serve_cas_revision_malformed_frame_and_cancellation() {
    let sock_dir = TempDir::short_socket_dir("sv");
    let sock_path = sock_dir.path().join("s");
    assert!(
        sock_path.as_os_str().len() < 95,
        "socket path too long for macOS SUN_LEN: {}",
        sock_path.display()
    );

    let store_dir = TempDir::new("hz-serve-store");
    let s = open(store_dir.path(), false).expect("open store");

    let cancel = CancelToken::new();
    let srv_cancel = cancel.clone();
    let s_srv = s.clone();
    let sock_srv = sock_path.clone();
    let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
    let srv_thread = std::thread::spawn(move || {
        let res = s_srv.serve(&srv_cancel, &sock_srv);
        let _ = done_tx.send(res);
    });

    let mut conn = connect_with_retry(&sock_path, Duration::from_secs(3));
    let mut reader = BufReader::new(conn.try_clone().expect("clone unix stream"));

    let perm = fs::symlink_metadata(&sock_path)
        .expect("stat socket")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(perm, 0o600, "socket permissions must be 0600, got {perm:o}");

    let put = rpc_roundtrip(
        &mut conn,
        &mut reader,
        &json!({
            "operation": "put",
            "upsert": [sample_upsert("a", "dog"), sample_upsert("b", "lake")]
        }),
    );
    let first = put["revision"]
        .as_str()
        .expect("first revision")
        .to_string();
    assert!(!first.is_empty());

    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let indexed: i64 = s
            .write_db()
            .lock()
            .query_row("SELECT count(*) FROM lexical_documents", [], |r| r.get(0))
            .unwrap();
        if indexed == 2 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "serve did not finish background lexical build after put"
        );
        std::thread::sleep(Duration::from_millis(2));
    }

    let q = |rev: &str| {
        json!({
            "operation": "query",
            "revision": rev,
            "input": { "query": "dog", "match": "words", "expand": true }
        })
    };

    let got1 = rpc_roundtrip(&mut conn, &mut reader, &q(&first));
    assert_eq!(got1["ids"], json!(["a"]));

    // An independent external writer changes the revision; warm index cache must not leak stale results!
    let external = open(store_dir.path(), false).expect("open external writer");
    let second = external
        .put(PutRequest {
            expected_revision: Some(first.clone()),
            upsert: vec![sample_upsert("b", "dog dog")],
            delete: vec!["a".to_string()],
            ..Default::default()
        })
        .expect("external CAS put");
    external.close().expect("close external writer");

    let got2 = rpc_roundtrip(&mut conn, &mut reader, &q(&second));
    assert_eq!(got2["ids"], json!(["b"]));

    let got_hist = rpc_roundtrip(&mut conn, &mut reader, &q(&first));
    assert_eq!(
        got_hist["ids"],
        json!(["a"]),
        "lost historical snapshot after external write"
    );

    let stale_cas = rpc_roundtrip(
        &mut conn,
        &mut reader,
        &json!({
            "operation": "put",
            "expectedRevision": first,
            "delete": ["b"]
        }),
    );
    assert_eq!(
        stale_cas["error"].as_str(),
        Some(StoreError::Conflict.to_string().as_str())
    );

    let unknown_op = rpc_roundtrip(
        &mut conn,
        &mut reader,
        &json!({ "operation": "unknown" }),
    );
    assert!(unknown_op["error"]
        .as_str()
        .is_some_and(|msg| !msg.is_empty()));

    // Malformed frame "{\n" on an open connection returns JSON error and recovers cleanly without killing connection or server!
    conn.write_all(b"{\n").expect("write malformed frame");
    conn.flush().expect("flush malformed frame");
    let mut mal_line = String::new();
    reader
        .read_line(&mut mal_line)
        .expect("read malformed reply");
    let malformed: JsonValue = serde_json::from_str(&mal_line).expect("decode malformed reply");
    assert_eq!(malformed["error"], json!("Invalid records request JSON"));

    let after_mal = rpc_roundtrip(
        &mut conn,
        &mut reader,
        &json!({ "operation": "get", "ids": [] }),
    );
    assert_eq!(
        after_mal["revision"].as_str(),
        Some(second.as_str()),
        "malformed frame altered collection or broke connection"
    );

    // A reserved writer transaction must NOT monopolize the read path (served by runtime_readers pool).
    {
        let mut wconn = s.write_db().lock();
        let tx = wconn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .expect("begin immediate writer tx");
        let under_writer = rpc_roundtrip(&mut conn, &mut reader, &q(&second));
        tx.rollback().expect("rollback writer tx");
        assert_eq!(
            under_writer["ids"],
            json!(["b"]),
            "reader blocked or changed under reserved writer"
        );
    }

    // 8 concurrent RPC readers + 8 concurrent RPC CAS writers
    check_concurrent_serve_cas(&sock_path, &second);

    // Fill 15 idle connections, then cancellation must close all connections, join workers, and unlink socket.
    let mut idle = Vec::with_capacity(15);
    for _ in 0..15 {
        idle.push(UnixStream::connect(&sock_path).expect("connect idle"));
    }

    cancel.cancel();
    let serve_res = done_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("serve did not join its workers within 3s");
    serve_res.expect("serve returned error on cancellation");
    srv_thread.join().expect("join serve thread");

    assert!(
        !sock_path.exists(),
        "owned socket file was not removed upon serve exit"
    );
    drop(idle);
    s.close().expect("close store");
}

#[test]
fn test_serve_does_not_remove_existing_path() {
    let dir = TempDir::short_socket_dir("ex");
    let existing = dir.path().join("existing");
    fs::write(&existing, b"owner").expect("write pre-existing regular file");
    fs::set_permissions(&existing, fs::Permissions::from_mode(0o600)).unwrap();

    let store_dir = TempDir::new("hz-serve-existing-store");
    let s = open(store_dir.path(), false).expect("open store");

    let empty_err = s
        .serve(&CancelToken::new(), "")
        .expect_err("empty socket path must fail");
    assert_eq!(empty_err.to_string(), "records serve requires --socket");

    assert!(
        s.serve(&CancelToken::new(), &existing).is_err(),
        "pre-existing path must be rejected by Store::serve"
    );
    let data = fs::read_to_string(&existing).expect("pre-existing file must still exist");
    assert_eq!(data, "owner", "pre-existing file contents were modified");

    s.close().expect("close store");
}
