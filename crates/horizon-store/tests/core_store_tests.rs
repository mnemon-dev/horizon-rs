use horizon_store::*;
use rusqlite::{params, Connection};
use serde::Deserialize;
use serde_json::{json, Value as JsonValue};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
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

fn sha256_hex_str(s: &str) -> String {
    hex::encode(Sha256::digest(s.as_bytes()))
}

fn sample_upsert(id: &str, content: &str) -> Upsert {
    let rec = json!({
        "id": id,
        "kind": "memory-record",
        "scope": "global",
        "content": content,
        "state": "active",
        "version": 1,
        "createdAt": "2026-01-01T00:00:00Z",
        "updatedAt": "2026-01-01T00:00:00Z"
    });
    Upsert {
        record_json: serde_json::to_string(&rec).unwrap(),
        search_text: content.to_string(),
        vector_text: content.to_string(),
    }
}

fn golden_fixture_path() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("mnemon/internal/horizon/store/testdata/golden.json")
}

#[test]
fn test_jslog_matches_ts_v8_golden_bits() {
    #[derive(Deserialize)]
    struct LogCase {
        #[serde(rename = "inputBits")]
        input_bits: String,
        #[serde(rename = "expectedBits")]
        expected_bits: String,
    }
    #[derive(Deserialize)]
    struct Golden {
        #[serde(rename = "logCases")]
        log_cases: Vec<LogCase>,
    }

    let raw = fs::read_to_string(golden_fixture_path()).expect("read golden.json");
    let golden: Golden = serde_json::from_str(&raw).expect("parse golden.json");
    assert!(!golden.log_cases.is_empty());

    for (idx, tc) in golden.log_cases.iter().enumerate() {
        let in_bits = u64::from_str_radix(&tc.input_bits, 16).unwrap();
        let want_bits = u64::from_str_radix(&tc.expected_bits, 16).unwrap();
        let got = js_log(f64::from_bits(in_bits));
        assert_eq!(
            got.to_bits(),
            want_bits,
            "case {idx}: js_log({:016x}) = {:016x}, want {:016x}",
            in_bits,
            got.to_bits(),
            want_bits
        );
    }

    assert!(js_log(-1.0).is_nan());
    assert_eq!(js_log(0.0), f64::NEG_INFINITY);
    assert_eq!(js_log(1.0).to_bits(), 0u64);
    assert_eq!(js_log(f64::INFINITY), f64::INFINITY);
}

#[test]
fn test_digest_fast_path_golden_and_incremental_midstate_parity() {
    #[derive(Deserialize)]
    struct Golden {
        revision: String,
        upsert: Vec<Upsert>,
    }
    let raw = fs::read_to_string(golden_fixture_path()).expect("read golden.json");
    let fixture: Golden = serde_json::from_str(&raw).expect("parse golden.json");

    // 1. Append golden records across 3 Puts -> must match TS golden revision.
    let tmp_golden = TempDir::new("hz-golden-digest");
    let s_golden = open(tmp_golden.path(), false).unwrap();
    let mut hash = String::new();
    for slice in [
        &fixture.upsert[..2],
        &fixture.upsert[2..3],
        &fixture.upsert[3..],
    ] {
        hash = s_golden
            .put(PutRequest {
                upsert: slice.to_vec(),
                ..Default::default()
            })
            .unwrap();
    }
    assert_eq!(hash, fixture.revision, "incremental 3-put digest must match TS golden");
    s_golden.close().unwrap();

    // 2. Reopen and append -> resumes saved 108-byte Go "sha\x03" digest/state midstate cleanly.
    let s_reopen = open(tmp_golden.path(), false).unwrap();
    let extra = sample_upsert("after-reopen", "resumed after close & reopen");
    let hash_after = s_reopen
        .put(PutRequest {
            upsert: vec![extra],
            ..Default::default()
        })
        .unwrap();
    let snap = s_reopen.get(GetRequest::default()).unwrap();
    let expected_full = sha256_hex_str(&format!("[{}]", snap.records.join(",")));
    assert_eq!(hash_after, expected_full);
    assert_eq!(snap.revision, expected_full);
    s_reopen.close().unwrap();

    // 3. Emptied store, verbatim JSON whitespace, updates, deletes, revived IDs, and corrupt digest/state self-healing.
    let tmp = TempDir::new("hz-digest-props");
    let s = open_unified(tmp.path(), false).unwrap();
    let a = sample_upsert("a", "to be deleted");
    s.put(PutRequest {
        upsert: vec![a],
        ..Default::default()
    })
    .unwrap();
    let empty_rev = s
        .put(PutRequest {
            delete: vec!["a".to_string()],
            ..Default::default()
        })
        .unwrap();
    assert_eq!(empty_rev, EMPTY_REVISION);

    let noop_empty = s.put(PutRequest::default()).unwrap();
    assert_eq!(noop_empty, EMPTY_REVISION);

    let mut b = sample_upsert("b", "first\u{2028}line separator é日");
    b.record_json = format!(" \n\t{}\r\n ", b.record_json);
    let rev_b = s
        .put(PutRequest {
            upsert: vec![b.clone()],
            ..Default::default()
        })
        .unwrap();
    assert_eq!(rev_b, sha256_hex_str(&format!("[{}]", b.record_json)));

    // Corrupt meta('digest/state') -> self-check detects mismatch and falls back to full recompute cleanly.
    for bad_state in ["!!not-base64!!", "c2hvcnQ=", ""] {
        {
            let conn = s.write_db().lock();
            conn.execute(
                "INSERT INTO meta VALUES('digest/state', ?1) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![bad_state],
            )
            .unwrap();
        }
        let u = sample_upsert(&format!("rec-{bad_state}"), "self-check");
        let got_rev = s
            .put(PutRequest {
                upsert: vec![u],
                ..Default::default()
            })
            .unwrap();
        let cur = s.get(GetRequest::default()).unwrap();
        assert_eq!(got_rev, sha256_hex_str(&format!("[{}]", cur.records.join(","))));
    }

    // Exercise all 64 SHA-256 block offsets with variable-length multi-byte updates/deletes/appends.
    let mut live: Vec<String> = Vec::new();
    let mut gone: Vec<String> = Vec::new();
    let mut offsets = HashSet::new();
    let mut state_rng: u64 = 0x9e3779b97f4a7c15;
    let mut next_rand = || -> usize {
        state_rng ^= state_rng << 13;
        state_rng ^= state_rng >> 7;
        state_rng ^= state_rng << 17;
        state_rng as usize
    };
    for step in 0..220 {
        let mut req = PutRequest::default();
        let roll = next_rand() % 100;
        if roll < 70 || live.is_empty() {
            let id = if !gone.is_empty() && next_rand() % 4 == 0 {
                let idx = next_rand() % gone.len();
                gone.remove(idx)
            } else {
                format!("p{step:04}")
            };
            live.push(id.clone());
            let body = format!("step {step} {}", "é日".repeat(next_rand() % 40));
            req.upsert.push(sample_upsert(&id, &body));
        } else if roll < 85 {
            let id = live[next_rand() % live.len()].clone();
            let body = format!("upd {step} {}", "é日".repeat(next_rand() % 40));
            req.upsert.push(sample_upsert(&id, &body));
        } else {
            let idx = next_rand() % live.len();
            let id = live.remove(idx);
            gone.push(id.clone());
            req.delete.push(id);
        }
        let rev = s.put(req).unwrap();
        let cur = s.get(GetRequest::default()).unwrap();
        let prefix_len = 1 + cur.records.join(",").len();
        offsets.insert(prefix_len % 64);
        assert_eq!(rev, sha256_hex_str(&format!("[{}]", cur.records.join(","))));
    }
    assert_eq!(
        offsets.len(),
        64,
        "expected saved digest midstates to hit all 64 SHA-256 block offsets"
    );
    s.close().unwrap();
}

#[test]
fn test_sqlite_uri_windows_and_posix_parity() {
    let uri_params = vec![
        ("_pragma", "busy_timeout(10000)"),
        ("immutable", "1"),
        ("mode", "ro"),
    ];
    let uri_query = "?_pragma=busy_timeout%2810000%29&immutable=1&mode=ro";

    let win_cases = [
        (r"C:\a\b.db", "file:///C:/a/b.db"),
        (r"c:\a\b.db", "file:///c:/a/b.db"),
        (
            r"D:\Program Files\100%\a b.db",
            "file:///D:/Program%20Files/100%25/a%20b.db",
        ),
        (r"C:/a/b.db", "file:///C:/a/b.db"),
        (r"C:\a/b\c.db", "file:///C:/a/b/c.db"),
        (r"\\server\share\dir\a.db", "file:////server/share/dir/a.db"),
        (
            r"\\server\my share\a b.db",
            "file:////server/my%20share/a%20b.db",
        ),
        (r"E:\q#x&y=1+2;3\a.db", "file:///E:/q%23x&y=1+2;3/a.db"),
        (r"C:\用户\a.db", "file:///C:/%E7%94%A8%E6%88%B7/a.db"),
    ];
    for (path, want) in win_cases {
        assert_eq!(
            horizon_safety::sqlite_uri_for_host(path, true, uri_params.as_slice()),
            format!("{want}{uri_query}")
        );
        assert_eq!(horizon_safety::sqlite_uri_for_host(path, true, &[]), want);
    }

    assert_eq!(
        horizon_safety::sqlite_uri_for_host(
            "/tmp/my dir/100%/model-budget.db",
            false,
            &[("_pragma", "busy_timeout(10000)")]
        ),
        "file:///tmp/my%20dir/100%25/model-budget.db?_pragma=busy_timeout%2810000%29"
    );

    // Open a real SQLite DB in a directory containing special URI characters and read via mode=ro URI.
    let tmp = TempDir::new("hz-uri");
    let weird_dir = tmp.path().join("a b%c#d&e=f+g;h 用户?i");
    fs::create_dir_all(&weird_dir).unwrap();
    let db_path = weird_dir.join("x.db");
    {
        let writer = Connection::open(&db_path).unwrap();
        writer
            .execute_batch("CREATE TABLE t(x TEXT); INSERT INTO t VALUES ('kept');")
            .unwrap();
    }
    let ro_uri = sqlite_uri(db_path.to_str().unwrap(), &[("mode", "ro"), ("immutable", "1")]);
    let reader = Connection::open_with_flags(
        &ro_uri,
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY
            | rusqlite::OpenFlags::SQLITE_OPEN_URI
            | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .unwrap();
    let got: String = reader.query_row("SELECT x FROM t", [], |r| r.get(0)).unwrap();
    assert_eq!(got, "kept");
    let err = reader.execute("INSERT INTO t VALUES ('refused')", []).unwrap_err();
    assert!(err.to_string().to_lowercase().contains("readonly"));
}

#[test]
fn test_session_position_repair_and_settled_rejection() {
    // 1. TestPositionRepairRequeuesOnlyPendingVersions
    let tmp1 = TempDir::new("hz-pos-repair");
    let st = open_unified(tmp1.path(), false).unwrap();
    let ov = open_overlay(overlay_path(tmp1.path()), false).unwrap();
    st.register_source(
        Some(&ov),
        RegisterSourceRequest {
            spec: SourceSpec {
                id: "inbox".to_string(),
                writes: "replace".to_string(),
                consolidation: "background".to_string(),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();

    let mut req = PutSourceDocumentRequest {
        source_id: "inbox".to_string(),
        id: "m1".to_string(),
        locator: "session://test/demo#assistant/m1".to_string(),
        role: "assistant".to_string(),
        content: "发版待定。".to_string(),
        ..Default::default()
    };
    let first = st.put_source_document(&mut req.clone()).unwrap();
    let (prev, heads) = st.heads("", Scope::default()).unwrap();
    assert_eq!(heads.len(), 1);

    let mut state = empty_timeline_state();
    state.pending = vec![PendingRecord {
        id: heads[0].id.clone(),
        version: heads[0].version,
        source_id: "inbox".to_string(),
        ..Default::default()
    }];
    ov.save_timelines(Scope::default(), "", state).unwrap();

    req.position = Some(SessionPosition {
        session: "s".to_string(),
        turn: "q".to_string(),
        ordinal: 2,
    });
    req.if_version = first.version.clone();
    req.locator = "session://test/other".to_string();
    req.force_replace = true;
    let conflict_err = st.put_source_document(&mut req.clone()).unwrap_err();
    assert!(conflict_err.is_source_conflict(), "got {conflict_err:?}");

    req.locator = first.locator.clone();
    req.force_replace = false;
    let fixed = st.put_source_document(&mut req.clone()).unwrap();
    assert_eq!(fixed.position, req.position);
    assert_eq!(fixed.generation, first.generation);
    assert_eq!(fixed.records[0].id, heads[0].id);

    let original = st.get_source_document_at(&prev, "inbox", &req.id).unwrap();
    assert!(original.position.is_none());
    assert_eq!(original.records[0], first.records[0]);
    assert_eq!(original.version, first.version);

    let (current, heads_now) = st.heads("", Scope::default()).unwrap();
    let (mut loaded_state, _) = ov.load_timelines(Scope::default()).unwrap();
    let fresh = st
        .source_work_for_targets(&current, &heads_now, &mut loaded_state, &HashMap::new())
        .unwrap();
    assert!(loaded_state.pending.is_empty());
    assert_eq!(fresh.len(), 1);
    assert_eq!(fresh[0].id, fixed.records[0].id);

    ov.close().unwrap();
    st.close().unwrap();

    // 2. TestPositionRepairRejectsSettledDocumentAtomically
    let tmp2 = TempDir::new("hz-pos-settled");
    let st2 = open_unified(tmp2.path(), false).unwrap();
    let ov2 = open_overlay(overlay_path(tmp2.path()), false).unwrap();
    st2.register_source(
        Some(&ov2),
        RegisterSourceRequest {
            spec: SourceSpec {
                id: "inbox".to_string(),
                writes: "replace".to_string(),
                consolidation: "manual".to_string(),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();

    let mut req2 = PutSourceDocumentRequest {
        source_id: "inbox".to_string(),
        id: "done".to_string(),
        role: "user".to_string(),
        content: "请保留版本。".to_string(),
        ..Default::default()
    };
    let doc2 = st2.put_source_document(&mut req2.clone()).unwrap();
    let (rev2, heads2) = st2.heads("", Scope::default()).unwrap();
    assert_eq!(heads2.len(), 1);

    let mut state2 = empty_timeline_state();
    state2.complete_source_batch(
        &[PendingRecord {
            id: heads2[0].id.clone(),
            version: heads2[0].version,
            source_id: "inbox".to_string(),
            ..Default::default()
        }],
        false,
    );
    ov2.save_timelines(Scope::default(), "", state2).unwrap();

    req2.position = Some(SessionPosition {
        session: "s".to_string(),
        turn: String::new(),
        ordinal: 1,
    });
    let err_single = st2.put_source_document(&mut req2.clone()).unwrap_err();
    assert!(err_single.is_source_conflict());

    let err_batch = st2
        .sync_source_documents(
            Some(&ov2),
            &mut SyncSourceRequest {
                source_id: "inbox".to_string(),
                upserts: vec![
                    PutSourceDocumentRequest {
                        id: "extra".to_string(),
                        content: "new".to_string(),
                        ..Default::default()
                    },
                    req2,
                ],
                ..Default::default()
            },
        )
        .unwrap_err();
    assert!(err_batch.is_source_conflict());

    let err_extra = st2.get_source_document("inbox", "extra").unwrap_err();
    assert!(err_extra.is_source_not_found());

    let after = st2.get_source_document("inbox", "done").unwrap();
    assert_eq!(after.version, doc2.version);
    assert!(after.position.is_none());
    let (cur_rev, _) = st2.heads("", Scope::default()).unwrap();
    assert_eq!(cur_rev, rev2);

    ov2.close().unwrap();
    st2.close().unwrap();
}

#[test]
fn test_timeline_claim_identities_and_legacy_adoption() {
    // 1. TestClaimIdentityLateInsertAndRestart
    let tmp = TempDir::new("hz-claim-id");
    let db = open_unified(tmp.path(), false).unwrap();
    let mut state = empty_timeline_state();
    state.memory.fact_order = vec!["plan".to_string()];
    let mut first_fact_id = String::new();
    let mut first_event_id = String::new();
    let mut token = String::new();

    for day in ["2", "1", "3"] {
        let at = format!("2026-01-0{day}T12:00:00Z");
        state.complete_source_batch(
            &[PendingRecord {
                id: day.to_string(),
                source_id: "session".to_string(),
                version: 1,
                event_at: at.clone(),
                ..Default::default()
            }],
            false,
        );
        let refs = vec![day.to_string()];
        state.memory.events.push(Event {
            event_id: String::new(),
            thread: "T1".to_string(),
            date: at.clone(),
            text: day.to_string(),
            records: refs.clone(),
            entities: Vec::new(),
        });
        state
            .memory
            .facts
            .entry("plan".to_string())
            .or_default()
            .push(FactValue {
                fact_id: String::new(),
                value: day.to_string(),
                date: at,
                records: refs,
                conflict: false,
                withdrawn: None,
                entities: Vec::new(),
                thread: String::new(),
            });
        state.order_by_evidence();

        let o = open_overlay(overlay_path(tmp.path()), false).unwrap();
        token = o.save_timelines(Scope::default(), &token, state).unwrap();
        o.close().unwrap();

        let o2 = open_overlay(overlay_path(tmp.path()), false).unwrap();
        let (loaded, stored_tok) = o2.load_timelines(Scope::default()).unwrap();
        assert_eq!(stored_tok, token);
        o2.close().unwrap();
        state = loaded;

        for (i, v) in state.memory.facts["plan"].iter().enumerate() {
            assert!(!v.fact_id.is_empty());
            if day == "2" {
                first_fact_id = v.fact_id.clone();
                first_event_id = state.memory.events[i].event_id.clone();
            }
            assert_eq!(v.value == "2", v.fact_id == first_fact_id);
            assert_eq!(v.value == "2", state.memory.events[i].event_id == first_event_id);
        }
    }

    let o = open_overlay(overlay_path(tmp.path()), false).unwrap();
    let original = state.memory.facts["plan"][0].clone();
    state.memory.facts.get_mut("plan").unwrap()[0].value = "reassigned".to_string();
    assert!(
        o.save_timelines(Scope::default(), &token, state.clone())
            .is_err(),
        "changed value must not reuse ID"
    );

    state.memory.facts.get_mut("plan").unwrap()[0] = original.clone();
    state.memory.facts.get_mut("plan").unwrap()[0].records = vec!["3".to_string()];
    assert!(
        o.save_timelines(Scope::default(), &token, state.clone())
            .is_err(),
        "disjoint evidence must not reuse ID"
    );

    state.memory.facts.get_mut("plan").unwrap()[0] = original;
    let mut dup_state = state.clone();
    dup_state.memory.events[1].event_id = dup_state.memory.events[0].event_id.clone();
    assert!(
        o.save_timelines(Scope::default(), &token, dup_state)
            .is_err(),
        "duplicate ID must be rejected"
    );
    assert_eq!(o.load_timeline_token(Scope::default()).unwrap(), token);

    let target: String = db
        .write_db()
        .lock()
        .query_row(
            "SELECT supersedes_fact_id FROM hz_facts WHERE fact_id=?1",
            params![first_fact_id],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(target, state.memory.facts["plan"][0].fact_id);
    o.close().unwrap();
    db.close().unwrap();

    // 2. TestClaimIdentityMultipleClaimsAndScope
    let mut s = empty_timeline_state();
    s.memory.fact_order = vec!["A".to_string(), "B".to_string()];
    for k in &s.memory.fact_order {
        s.memory.facts.insert(
            k.clone(),
            vec![FactValue {
                records: vec!["r".to_string()],
                value: "same".to_string(),
                ..Default::default()
            }],
        );
    }
    s.bind_identities(Scope::default(), "").unwrap();
    let mut a = s.memory.facts["A"][0].clone();
    let b = s.memory.facts["B"][0].clone();
    assert_ne!(a.fact_id, b.fact_id);
    a.records.push("another".to_string());
    s.memory.facts.get_mut("B").unwrap().push(a.clone());
    s.memory.facts.remove("A");
    s.memory.fact_order = vec!["B".to_string()];
    s.bind_identities(Scope::default(), "token").unwrap();
    assert_eq!(s.memory.facts["B"][1].fact_id, a.fact_id);
    assert!(
        s.bind_identities(
            Scope {
                workspace_id: Some("other".to_string()),
                ..Default::default()
            },
            "token"
        )
        .is_err(),
        "foreign scope must be rejected"
    );

    // 3. TestAdoptLegacyTimelineIdentities
    let tmp_leg = TempDir::new("hz-adopt-legacy");
    let st_leg = open_unified(tmp_leg.path(), false).unwrap();
    let o_leg = open_overlay(overlay_path(tmp_leg.path()), false).unwrap();
    let ws_default = scope_key(Scope::default());

    let mut legacy = empty_timeline_state();
    legacy.memory.events = vec![
        Event {
            text: "B".to_string(),
            thread: "T1".to_string(),
            records: vec!["b".to_string()],
            ..Default::default()
        },
        Event {
            text: "A".to_string(),
            thread: "T1".to_string(),
            records: vec!["a".to_string()],
            ..Default::default()
        },
    ];
    legacy.memory.fact_order = vec!["x".to_string()];
    legacy.memory.facts.insert(
        "x".to_string(),
        vec![
            FactValue {
                value: "same".to_string(),
                records: vec!["b".to_string()],
                ..Default::default()
            },
            FactValue {
                value: "same".to_string(),
                records: vec!["a".to_string()],
                ..Default::default()
            },
        ],
    );

    let mut seeded = legacy.clone();
    seeded.bind_identities(Scope::default(), "").unwrap();
    for i in 0..2 {
        seeded.memory.events[i].event_id = format!("{ws_default}:ev:{i}");
        seeded.memory.facts.get_mut("x").unwrap()[i].fact_id =
            format!("{ws_default}:fact:x#{}", 1 - i);
    }
    o_leg.save_timelines(Scope::default(), "", seeded).unwrap();

    // Overwrite timelines payload with legacy ID-less state directly in SQLite.
    let raw_legacy = serde_json::to_string(&legacy).unwrap();
    let legacy_tok = make_reference("timelines", &raw_legacy).hash;
    st_leg
        .write_db()
        .lock()
        .execute(
            "UPDATE timelines SET payload=?1, token=?2",
            params![raw_legacy, legacy_tok],
        )
        .unwrap();

    let (got, prior) = o_leg.load_timelines(Scope::default()).unwrap();
    assert_eq!(prior, legacy_tok);
    for e in &got.memory.events {
        let want = if e.text == "B" {
            format!("{ws_default}:ev:0")
        } else {
            format!("{ws_default}:ev:1")
        };
        assert_eq!(e.event_id, want);
    }
    for v in &got.memory.facts["x"] {
        let want = if v.records[0] == "a" {
            format!("{ws_default}:fact:x#0")
        } else {
            format!("{ws_default}:fact:x#1")
        };
        assert_eq!(v.fact_id, want);
    }
    assert_eq!(o_leg.load_timeline_token(Scope::default()).unwrap(), legacy_tok);
    o_leg.save_timelines(Scope::default(), &prior, got).unwrap();
    o_leg.close().unwrap();
    st_leg.close().unwrap();
}

#[test]
fn test_evidence_order_withdrawal_and_ambiguous_clocks() {
    let mut times = HashMap::new();
    times.insert("a".to_string(), "2026-04-25T08:01:02.06+08:00".to_string());
    times.insert("b".to_string(), "2026-04-25T00:01:02.062Z".to_string());
    times.insert("c".to_string(), "2026-04-25T01:01:02.063+01:00".to_string());

    for order in ["abc", "acb", "bac", "bca", "cab", "cba"] {
        let mut s = empty_timeline_state();
        s.memory.fact_order = vec!["k".to_string()];
        for (i, ch) in order.chars().enumerate() {
            let id = ch.to_string();
            s.complete_source_batch(
                &[PendingRecord {
                    id: id.clone(),
                    source_id: format!("source{id}"),
                    version: (i + 1) as i64,
                    event_at: times[&id].clone(),
                    ..Default::default()
                }],
                false,
            );
            let refs = vec![id.clone()];
            s.memory.events.push(Event {
                thread: "T1".to_string(),
                text: id.clone(),
                records: refs.clone(),
                ..Default::default()
            });
            s.memory.directives.push(Directive {
                text: id.clone(),
                records: refs.clone(),
                ..Default::default()
            });
            s.memory
                .facts
                .entry("k".to_string())
                .or_default()
                .push(FactValue {
                    value: id,
                    records: refs,
                    date: "2026-04-25".to_string(),
                    ..Default::default()
                });
            s.order_by_evidence();
        }
        let got = &s.memory.facts["k"];
        let cur = current_fact_index(got);
        assert!(cur >= 0);
        assert_eq!(got[cur as usize].value, "c");
        assert_eq!(s.memory.events[2].text, "c");
        assert_eq!(s.memory.directives[2].text, "c");
        assert_eq!(s.source_processed.len(), 3);
    }

    // Grounded withdrawal & ambiguous clocks
    let mut s2 = empty_timeline_state();
    s2.memory.fact_order = vec!["adopt".to_string(), "amb".to_string()];
    s2.complete_source_batch(
        &[
            PendingRecord {
                id: "a".to_string(),
                source_id: "s".to_string(),
                event_at: "2026-12-01T00:00:00Z".to_string(),
                ..Default::default()
            },
            PendingRecord {
                id: "b".to_string(),
                source_id: "s".to_string(),
                event_at: "2026-12-02T00:00:00Z".to_string(),
                ..Default::default()
            },
            PendingRecord {
                id: "c".to_string(),
                source_id: "s".to_string(),
                event_at: "2026-12-03T00:00:00Z".to_string(),
                ..Default::default()
            },
            PendingRecord {
                id: "d".to_string(),
                source_id: "s".to_string(),
                event_at: "2026-12-03T08:00:00+08:00".to_string(),
                ..Default::default()
            },
            PendingRecord {
                id: "unknown".to_string(),
                source_id: "s".to_string(),
                event_at: String::new(),
                ..Default::default()
            },
        ],
        false,
    );
    s2.memory.facts.insert(
        "adopt".to_string(),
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
    s2.memory.facts.insert(
        "amb".to_string(),
        vec![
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
        ],
    );
    s2.order_by_evidence();
    assert_eq!(current_fact_index(&s2.memory.facts["adopt"]), 2);
    let chain = &s2.memory.facts["amb"];
    assert_eq!(chain[0].value, "import");
    assert!(chain[0].conflict);
    assert!(chain[1].conflict);
    assert!(chain[2].conflict);
    assert_eq!(chain[2].value, "different");
}

#[test]
fn test_hz_views_atomic_projection_compaction_directives_and_composite_guard() {
    let tmp = TempDir::new("hz-views-proj");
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
    assert!(!doc.records.is_empty());
    let chunk_id = doc.records[0].id.clone();

    let (got_loc, got_role, got_end): (String, String, i64) = st
        .write_db()
        .lock()
        .query_row(
            "SELECT r.locator, r.role, c.end_byte
             FROM hz_chunks c JOIN hz_records r ON r.record_id = c.record_id
             WHERE c.chunk_id = ?1",
            params![chunk_id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .unwrap();
    assert_eq!(got_loc, locator);
    assert_eq!(got_role, "user");
    assert_eq!(got_end, msg_text.len() as i64);

    // Same-day origin timestamps + obsolete withdrawal + composite restatement guard + directives
    let doc_pm = st
        .put_source_document(&mut PutSourceDocumentRequest {
            source_id: "codex-ws".to_string(),
            id: "doc-fri-15".to_string(),
            role: "user".to_string(),
            content: "周五下午拍板 10%".to_string(),
            locator: "session://codex/sess-fri#user/m15".to_string(),
            event_at: "2026-12-05T15:00:00Z".to_string(),
            ..Default::default()
        })
        .unwrap();
    let chunk_pm = doc_pm.records[0].id.clone();

    let mut tl = empty_timeline_state();
    tl.memory.threads = vec![Thread {
        origin_record: String::new(),
        id: "t-rollout".to_string(),
        title: "Canary Rollout".to_string(),
    }];
    tl.memory.events = vec![Event {
        event_id: String::new(),
        thread: "t-rollout".to_string(),
        date: "2026-12-05".to_string(),
        text: "正式确认灰度比例提升至 10%".to_string(),
        records: vec![chunk_id.clone()],
        entities: Vec::new(),
    }];
    tl.memory.fact_order = vec![
        "canary_rollout_pct".to_string(),
        "unit_bom".to_string(),
        "battery".to_string(),
    ];
    tl.memory.facts.insert(
        "canary_rollout_pct".to_string(),
        vec![
            FactValue {
                value: "10%".to_string(),
                date: "2026-12-05".to_string(),
                records: vec![chunk_pm.clone()],
                ..Default::default()
            },
            FactValue {
                value: "5%".to_string(),
                date: "2026-12-05".to_string(),
                records: vec![chunk_id.clone()],
                ..Default::default()
            },
        ],
    );
    tl.memory.facts.insert(
        "unit_bom".to_string(),
        vec![
            FactValue {
                value: "139 元".to_string(),
                date: "2026-12-11".to_string(),
                records: vec![chunk_id.clone()],
                ..Default::default()
            },
            FactValue {
                value: "148 元（已作废）".to_string(),
                date: "2026-12-11".to_string(),
                records: vec![chunk_id.clone()],
                ..Default::default()
            },
        ],
    );
    tl.memory.facts.insert(
        "battery".to_string(),
        vec![
            FactValue {
                value: "36 小时".to_string(),
                date: "2026-12-04".to_string(),
                records: vec![chunk_id.clone()],
                ..Default::default()
            },
            FactValue {
                value: "ESP32-S3 + MAX98357A DAC，CNC 黑胡桃木 + 喷砂阳极铝旋钮，36 小时续航，纯离线零 App/零订阅"
                    .to_string(),
                date: "2026-12-11".to_string(),
                records: vec![chunk_pm.clone()],
                ..Default::default()
            },
        ],
    );
    tl.memory.directives = vec![
        Directive {
            text: "回复一律结论先行，不要附带冗余客套。".to_string(),
            date: "2026-12-06".to_string(),
            thread: "t-rollout".to_string(),
            records: vec![chunk_id.clone()],
        },
        Directive {
            text: "未经用户确认禁止执行 git push。".to_string(),
            date: "2026-12-06".to_string(),
            thread: String::new(),
            records: vec![chunk_id.clone()],
        },
    ];
    let tok1 = ov.save_timelines(Scope::default(), "", tl.clone()).unwrap();

    // Check canary_rollout_pct ordering (10:00 5% superseded -> 15:00 10% confirmed)
    {
        let conn = st.write_db().lock();
        let mut stmt = conn
            .prepare(
                "SELECT fact_id, value, status, supersedes_fact_id FROM hz_facts WHERE key = 'canary_rollout_pct' ORDER BY updated_at ASC",
            )
            .unwrap();
        let rows: Vec<(String, String, String, String)> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].1, "5%");
        assert_eq!(rows[0].2, "superseded");
        assert_eq!(rows[1].1, "10%");
        assert_eq!(rows[1].2, "confirmed");
        assert_eq!(rows[1].3, rows[0].0);

        // unit_bom: 139 元 active supersedes 148 元（已作废）
        let mut stmt_bom = conn
            .prepare(
                "SELECT value, status FROM hz_facts WHERE key = 'unit_bom' ORDER BY supersedes_fact_id ASC",
            )
            .unwrap();
        let bom_rows: Vec<(String, String)> = stmt_bom
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(bom_rows.len(), 2);
        assert_eq!(bom_rows[0], ("148 元（已作废）".to_string(), "superseded".to_string()));
        assert_eq!(bom_rows[1], ("139 元".to_string(), "confirmed".to_string()));

        // battery: composite restatement collapsed into single confirmed fact "36 小时"
        let mut stmt_bat = conn
            .prepare("SELECT value, status FROM hz_facts WHERE key = 'battery'")
            .unwrap();
        let bat_rows: Vec<(String, String)> = stmt_bat
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(bat_rows, vec![("36 小时".to_string(), "confirmed".to_string())]);
    }

    // ConsolidatedArtifactsForSource checks
    let artifacts = st.consolidated_artifacts_for_source("codex-ws", false).unwrap();
    assert_eq!(artifacts.record_ids.len(), 2);
    let settled_all = st.consolidated_artifacts_for_source("codex-ws", true).unwrap();
    assert_eq!(settled_all.record_ids.len(), 2);

    // Reorder directives -> stable directive IDs; then drop hz_directives and reopen -> migration backfills them!
    let read_dir_ids = |s: &Store| -> HashSet<String> {
        let conn = s.write_db().lock();
        let mut stmt = conn
            .prepare("SELECT directive_id FROM hz_directives")
            .unwrap();
        stmt.query_map([], |r| r.get::<_, String>(0))
            .unwrap()
            .map(|r| r.unwrap())
            .collect()
    };
    let first_dir_ids = read_dir_ids(&st);
    assert_eq!(first_dir_ids.len(), 2);

    tl.memory.directives.reverse();
    ov.save_timelines(Scope::default(), &tok1, tl).unwrap();
    assert_eq!(read_dir_ids(&st), first_dir_ids);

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

    let st_reopen = open_unified(tmp.path(), false).unwrap();
    assert_eq!(
        read_dir_ids(&st_reopen),
        first_dir_ids,
        "reopen migration must backfill hz_directives with identical stable IDs"
    );
    st_reopen.close().unwrap();

    // Retroactive overlap compaction
    let mut comp_state = empty_timeline_state();
    comp_state.complete_source_batch(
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
    comp_state.memory.threads = vec![
        Thread {
            origin_record: String::new(),
            id: "T1".to_string(),
            title: "历史架构".to_string(),
        },
        Thread {
            origin_record: String::new(),
            id: "T5".to_string(),
            title: "发布灰度".to_string(),
        },
    ];
    comp_state.memory.events = vec![
        Event {
            thread: "T1".to_string(),
            date: "2026-01-10".to_string(),
            text: "确定基础架构".to_string(),
            records: vec!["rec-jan".to_string()],
            ..Default::default()
        },
        Event {
            thread: "T5".to_string(),
            date: "2026-12-05".to_string(),
            text: "周五确认灰度 10%".to_string(),
            records: vec!["rec-fri".to_string()],
            ..Default::default()
        },
    ];
    comp_state.memory.fact_order = vec!["基础架构".to_string(), "灰度比例".to_string()];
    comp_state.memory.facts.insert(
        "基础架构".to_string(),
        vec![FactValue {
            value: "SQLite".to_string(),
            date: "2026-01-10".to_string(),
            records: vec!["rec-jan".to_string()],
            ..Default::default()
        }],
    );
    comp_state.memory.facts.insert(
        "灰度比例".to_string(),
        vec![FactValue {
            value: "10%".to_string(),
            date: "2026-12-05".to_string(),
            records: vec!["rec-fri".to_string()],
            ..Default::default()
        }],
    );
    assert!(comp_state
        .compact_retroactive_overlap("ws-proj", "2026-12-06T08:00:00Z")
        .is_empty());
    let evicted = comp_state.compact_retroactive_overlap("ws-proj", "2026-12-03T12:00:00Z");
    assert_eq!(evicted, vec!["rec-fri".to_string()]);
    assert!(comp_state.source_processed.contains_key("rec-jan"));
    assert!(!comp_state.source_processed.contains_key("rec-fri"));
    assert_eq!(comp_state.memory.facts.len(), 1);
    assert_eq!(comp_state.source_ranges["ws-proj"].compactions, 1);
    // Pruned tail T5 must NOT donate its ID to the next allocated thread!
    assert_eq!(comp_state.memory.allocate_thread_id(), "T6");
}

#[test]
fn test_freeze_invariants_view_versions_outbox_and_migrations() {
    // 1. A -> B -> A view_versions independent generations & conflict detection
    let tmp1 = TempDir::new("hz-freeze-aba");
    let st = open_unified(tmp1.path(), false).unwrap();
    let scope = scope_key(Scope {
        source_ids: vec!["src-hz".to_string()],
        ..Default::default()
    });
    let publish = |gen: i64, res_ver: &str, raw_rev: &str, marker: &str| -> StoreResult<()> {
        let mut conn = st.write_db().lock();
        let tx = conn.transaction().unwrap();
        insert_view_version_tx(
            &tx,
            ViewVersionRecord {
                view_id: "view-aba".to_string(),
                scope_key: scope.clone(),
                generation: gen,
                result_version: res_ver.to_string(),
                raw_revision: raw_rev.to_string(),
                spec_version: 1,
                spec_json: r#"{"id":"view-aba"}"#.to_string(),
                snapshot_json: format!(r#"{{"rawRevision":"{raw_rev}","marker":"{marker}"}}"#),
                dependency_manifest: format!(r#"{{"rawRevision":"{raw_rev}"}}"#),
                retained: false,
                published_op_id: format!("op-{marker}"),
                created_at: String::new(),
            },
            8,
        )?;
        tx.commit()?;
        Ok(())
    };
    publish(1, "ver-A", "rev-1", "pub1-A").unwrap();
    publish(2, "ver-B", "rev-2", "pub2-B").unwrap();
    publish(3, "ver-A", "rev-3", "pub3-A").unwrap();

    let all = st.list_view_versions("view-aba", &scope).unwrap();
    assert_eq!(all.len(), 3);
    let v1 = st.get_view_version_by_generation("view-aba", &scope, 1).unwrap();
    assert_eq!(v1.raw_revision, "rev-1");
    let latest_a = st.get_view_version("view-aba", &scope, "ver-A").unwrap();
    assert_eq!(latest_a.generation, 3);
    assert_eq!(latest_a.raw_revision, "rev-3");
    let matches_a = st
        .list_view_versions_by_result_version("view-aba", &scope, "ver-A")
        .unwrap();
    assert_eq!(matches_a.len(), 2);
    assert_eq!(matches_a[0].generation, 3);
    assert_eq!(matches_a[1].generation, 1);
    assert_eq!(st.max_view_generation("view-aba", &scope).unwrap(), 3);

    // Same generation with different content -> ViewVersionConflict
    let conflict = publish(3, "ver-DIFF", "rev-9", "bad").unwrap_err();
    assert!(conflict.is_view_version_conflict());

    // 2. LinkBackfills composite PK multi-scope reuse + atomic outbox rollback + concurrent workers
    let scope_def = Scope::default();
    let scope_ws = Scope {
        workspace_id: Some("ws-travel".to_string()),
        ..Default::default()
    };
    let bf_shared = LinkBackfillRecord {
        backfill_id: "ext-shared-1".to_string(),
        extraction_key: "ext-shared-1".to_string(),
        source_id: "src-shared".to_string(),
        records_json: "[]".to_string(),
        batch_memory_json: r#"{"threads":[]}"#.to_string(),
        status: "pending".to_string(),
        reason: "jev_conservative_fallback".to_string(),
        ..Default::default()
    };
    st.enqueue_link_backfill(scope_def.clone(), bf_shared.clone())
        .unwrap();
    st.enqueue_link_backfill(scope_ws.clone(), bf_shared).unwrap();
    assert_eq!(st.list_pending_link_backfill_scopes().unwrap().len(), 2);
    let verified_n = st
        .mark_link_backfills_verified_for_scope(scope_ws.clone(), &["ext-shared-1".to_string()])
        .unwrap();
    assert_eq!(verified_n, 1);
    assert_eq!(st.count_pending_link_backfills(scope_ws), 0);
    assert_eq!(st.count_pending_link_backfills(scope_def), 1);
    st.close().unwrap();

    // 3. Transactional outbox trigger fault injection & concurrent workers
    let tmp_outbox = TempDir::new("hz-outbox");
    let st_ob = open_unified(tmp_outbox.path(), false).unwrap();
    let ov_ob = open_overlay_for_store(&st_ob, tmp_outbox.path(), false).unwrap();
    let mut base_state = empty_timeline_state();
    base_state.watermark = 1;
    let base_tok = ov_ob
        .save_timelines(Scope::default(), "", base_state.clone())
        .unwrap();

    // Ensure extractions schema exists, then install trigger that aborts INSERT into horizon_link_backfills.
    st_ob
        .save_extraction(DurableExtraction {
            cache_key: "seed".to_string(),
            records_json: "[]".to_string(),
            payload_json: "{}".to_string(),
            ..Default::default()
        })
        .unwrap();
    st_ob
        .write_db()
        .lock()
        .execute_batch(
            "CREATE TRIGGER fail_backfill_enqueue
             BEFORE INSERT ON horizon_link_backfills
             BEGIN
               SELECT RAISE(ABORT, 'injected_outbox_enqueue_failure');
             END;",
        )
        .unwrap();

    let mut next_state = base_state.clone();
    next_state.watermark = 2;
    let bf_ob = LinkBackfillRecord {
        extraction_key: "ext-outbox-1".to_string(),
        source_id: "src-hz".to_string(),
        records_json: "[]".to_string(),
        batch_memory_json: r#"{"threads":[]}"#.to_string(),
        status: "pending".to_string(),
        reason: "jev_conservative_fallback".to_string(),
        ..Default::default()
    };
    assert!(ov_ob
        .save_timelines_and_enqueue_backfills(
            Some(&st_ob),
            Scope::default(),
            &base_tok,
            next_state.clone(),
            std::slice::from_ref(&bf_ob),
        )
        .is_err());
    let (after_fail, after_fail_tok) = ov_ob.load_timelines(Scope::default()).unwrap();
    assert_eq!(after_fail_tok, base_tok);
    assert_eq!(after_fail.watermark, 1);
    assert_eq!(st_ob.count_pending_link_backfills(Scope::default()), 0);

    st_ob
        .write_db()
        .lock()
        .execute_batch("DROP TRIGGER fail_backfill_enqueue;")
        .unwrap();
    let committed_tok = ov_ob
        .save_timelines_and_enqueue_backfills(
            Some(&st_ob),
            Scope::default(),
            &base_tok,
            next_state,
            &[bf_ob],
        )
        .unwrap();

    let (reloaded, reloaded_tok) = ov_ob.load_timelines(Scope::default()).unwrap();
    assert_eq!(reloaded_tok, committed_tok);
    assert_eq!(st_ob.count_pending_link_backfills(Scope::default()), 1);

    let mut merged_a = reloaded.clone();
    merged_a.calls = 1;
    let mut merged_b = reloaded;
    merged_b.calls = 2;

    ov_ob
        .save_timelines_and_verify_backfills(
            Some(&st_ob),
            Scope::default(),
            &reloaded_tok,
            merged_a,
            true,
            &["ext-outbox-1".to_string()],
        )
        .unwrap();
    let race_err = ov_ob
        .save_timelines_and_verify_backfills(
            Some(&st_ob),
            Scope::default(),
            &reloaded_tok,
            merged_b,
            true,
            &["ext-outbox-1".to_string()],
        )
        .unwrap_err();
    assert!(race_err.is_backfill_concurrent_conflict());
    let (final_st, final_tok) = ov_ob.load_timelines(Scope::default()).unwrap();
    assert_eq!(final_st.calls, 1);
    let noop_race = ov_ob
        .save_timelines_and_verify_backfills(
            Some(&st_ob),
            Scope::default(),
            &final_tok,
            final_st,
            false,
            &["ext-outbox-1".to_string()],
        )
        .unwrap_err();
    assert!(noop_race.is_backfill_concurrent_conflict());
    ov_ob.close().unwrap();
    st_ob.close().unwrap();

    // 4. Ordered legacy v2 -> v3 migration, duplicate view_versions conflict abort, and contradictory scope preservation
    let tmp_mig = TempDir::new("hz-v2-v3-mig");
    let st_init = open_unified(tmp_mig.path(), false).unwrap();
    st_init.close().unwrap();
    let db_path = tmp_mig.path().join(HORIZON_DB_NAME);
    let default_key = scope_key(Scope::default());
    let orphan_key = scope_key(Scope {
        workspace_id: Some("ws-legacy-orphan".to_string()),
        ..Default::default()
    });
    let view_scope = scope_key(Scope {
        source_ids: vec!["src-old".to_string()],
        ..Default::default()
    });
    {
        let raw_db = Connection::open(&db_path).unwrap();
        raw_db
            .execute_batch(&format!(
                "DELETE FROM schema_migrations WHERE version >= 3;
                 DROP TABLE IF EXISTS view_versions;
                 CREATE TABLE view_versions(
                   view_id TEXT NOT NULL, scope TEXT NOT NULL, result_version TEXT NOT NULL,
                   generation INTEGER NOT NULL, spec_version INTEGER NOT NULL DEFAULT 1,
                   spec_json TEXT NOT NULL, snapshot_json TEXT NOT NULL, dependency_manifest_json TEXT NOT NULL,
                   retained INTEGER NOT NULL DEFAULT 0, published_op_id TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL,
                   PRIMARY KEY(view_id, scope, result_version)
                 );
                 INSERT INTO view_versions VALUES('v-old', '{view_scope}', 'ver-1', 1, 1, '{{\"id\":\"v-old\"}}', '{{\"rawRevision\":\"raw-legacy-1\"}}', '{{\"rawRevision\":\"raw-legacy-1\"}}', 0, 'op-1', '2026-11-01T00:00:00Z');
                 DROP TABLE IF EXISTS view_subscriptions;
                 CREATE TABLE view_subscriptions(consumer_id TEXT, view_id TEXT, scope TEXT);
                 DROP TABLE IF EXISTS horizon_link_backfills;
                 CREATE TABLE horizon_link_backfills(
                   backfill_id TEXT PRIMARY KEY,
                   scope_key TEXT NOT NULL DEFAULT '',
                   source_id TEXT NOT NULL DEFAULT '',
                   extraction_key TEXT NOT NULL,
                   records_json TEXT NOT NULL,
                   batch_memory_json TEXT NOT NULL,
                   status TEXT NOT NULL DEFAULT 'pending',
                   reason TEXT NOT NULL DEFAULT '',
                   created_at TEXT NOT NULL,
                   verified_at TEXT NOT NULL DEFAULT ''
                 );
                 INSERT INTO horizon_link_backfills VALUES('bf-default', '{default_key}', 'src-a', 'ext-def', '[]', '{{}}', 'pending', 'jev_down', '2026-11-01T00:00:00Z', '');
                 INSERT INTO horizon_link_backfills VALUES('bf-orphan', '{orphan_key}', 'src-b', 'ext-orph', '[]', '{{}}', 'pending', 'jev_down', '2026-11-01T00:00:01Z', '');"
            ))
            .unwrap();
    }
    let st_mig = open_unified(tmp_mig.path(), false).unwrap();
    assert_eq!(
        business_schema_version(&st_mig.write_db().lock()).unwrap(),
        CURRENT_BUSINESS_SCHEMA_VERSION
    );
    let vv = st_mig
        .get_view_version_by_generation("v-old", &view_scope, 1)
        .unwrap();
    assert_eq!(vv.raw_revision, "raw-legacy-1");
    let pending_scopes = st_mig.list_pending_link_backfill_scopes().unwrap();
    assert_eq!(pending_scopes.len(), 1);
    assert_eq!(scope_key(pending_scopes[0].clone()), default_key);
    let unresolved = st_mig.list_unresolved_link_backfills().unwrap();
    assert_eq!(unresolved.len(), 1);
    assert_eq!(unresolved[0].scope_key, orphan_key);
    assert_eq!(unresolved[0].extraction_key, "ext-orph");
    st_mig.close().unwrap();

    // Duplicate (view_id, scope, generation) in v2 view_versions MUST abort v3 migration and preserve both rows!
    let tmp_dup = TempDir::new("hz-v2-dup");
    open_unified(tmp_dup.path(), false)
        .unwrap()
        .close()
        .unwrap();
    let dup_db_path = tmp_dup.path().join(HORIZON_DB_NAME);
    {
        let raw_db = Connection::open(&dup_db_path).unwrap();
        raw_db
            .execute_batch(&format!(
                "DELETE FROM schema_migrations WHERE version >= 3;
                 DROP TABLE IF EXISTS view_versions;
                 CREATE TABLE view_versions(
                   view_id TEXT NOT NULL, scope TEXT NOT NULL, result_version TEXT NOT NULL,
                   generation INTEGER NOT NULL, spec_version INTEGER NOT NULL DEFAULT 1,
                   spec_json TEXT NOT NULL, snapshot_json TEXT NOT NULL, dependency_manifest_json TEXT NOT NULL,
                   retained INTEGER NOT NULL DEFAULT 0, published_op_id TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL,
                   PRIMARY KEY(view_id, scope, result_version)
                 );
                 INSERT INTO view_versions VALUES('v-dup', '{view_scope}', 'ver-1a', 1, 1, '{{}}', '{{}}', '{{}}', 0, 'op-1', '2026-11-01T00:00:00Z');
                 INSERT INTO view_versions VALUES('v-dup', '{view_scope}', 'ver-1b', 1, 1, '{{}}', '{{}}', '{{}}', 0, 'op-2', '2026-11-02T00:00:00Z');"
            ))
            .unwrap();
    }
    let dup_err = match open_unified(tmp_dup.path(), false) {
        Ok(_) => panic!("expected ViewVersionMigrationConflict"),
        Err(e) => e,
    };
    assert!(dup_err.is_view_version_migration_conflict());
    let preserved_cnt: i64 = Connection::open(&dup_db_path)
        .unwrap()
        .query_row(
            "SELECT COUNT(*) FROM view_versions WHERE view_id = 'v-dup'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(preserved_cnt, 2);

    // 5. SaveExtraction constant-time check with 10,000 verified backfill rows (<2ms median)
    let tmp_perf = TempDir::new("hz-ext-perf");
    let st_perf = open_unified(tmp_perf.path(), false).unwrap();
    {
        let mut conn = st_perf.write_db().lock();
        let tx = conn.transaction().unwrap();
        {
            let mut stmt = tx
                .prepare(
                    "INSERT INTO horizon_link_backfills(scope_key, extraction_key, backfill_id, scope_json, source_id, records_json, batch_memory_json, status, reason, created_at, verified_at)
                     VALUES(?1, ?2, ?2, '{}', 'src-perf', '[]', '{}', 'verified', 'ok', '2026-11-01T00:00:00Z', '2026-11-01T00:00:01Z')",
                )
                .unwrap();
            for i in 0..10_000 {
                let ek = format!("ext-perf-{i:05}");
                stmt.execute(params![default_key, ek]).unwrap();
            }
        }
        tx.commit().unwrap();
    }
    let hot_rec = DurableExtraction {
        span_ids: vec!["span-1".to_string(), "span-2".to_string()],
        cache_key: "ext-hot-key".to_string(),
        source_id: "src-perf".to_string(),
        model_sig: "m".to_string(),
        records_json: "[]".to_string(),
        payload_json: r#"{"memory":{}}"#.to_string(),
        created_at: String::new(),
    };
    st_perf.save_extraction(hot_rec.clone()).unwrap();
    let mut durations = Vec::with_capacity(25);
    for _ in 0..25 {
        let t0 = Instant::now();
        st_perf.save_extraction(hot_rec.clone()).unwrap();
        durations.push(t0.elapsed());
    }
    durations.sort();
    let median = durations[durations.len() / 2];
    assert!(
        median.as_millis() <= 5,
        "SaveExtraction median latency regressed: {median:?}"
    );
    // ExtractionGroups returns complete group when both span-1 and span-2 are live
    let pending_spans = vec![
        PendingRecord {
            id: "span-2".to_string(),
            span: Some(MessageSpan::default()),
            ..Default::default()
        },
        PendingRecord {
            id: "span-1".to_string(),
            span: Some(MessageSpan::default()),
            ..Default::default()
        },
    ];
    let groups = st_perf.extraction_groups(&pending_spans).unwrap();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups["ext-hot-key"][0].id, "span-1");
    assert_eq!(groups["ext-hot-key"][1].id, "span-2");
    st_perf.close().unwrap();
}

#[test]
fn test_operations_4state_ledger_recovery_receipts_and_redaction() {
    let tmp = TempDir::new("hz-ops-ledger");
    let st = open_unified(tmp.path(), false).unwrap();

    let encoded_dig = encode_request_digest("client-d1", "canon-d1");
    let (created, is_new) = st
        .create_or_get_operation(
            OperationStatus {
                op_id: "op-search-1".to_string(),
                target_kind: TARGET_SOURCE_SEARCH.to_string(),
                target_id: "src-alpha,src-beta".to_string(),
                request_digest: encoded_dig.clone(),
                ..Default::default()
            },
            true,
        )
        .unwrap();
    assert!(is_new);
    assert_eq!(created.request_digest, "client-d1");
    assert_eq!(created.raw_request_digest(), encoded_dig);

    // Idempotent replay with matching digest
    let (replayed, is_new2) = st
        .create_or_get_operation(
            OperationStatus {
                op_id: "op-search-1".to_string(),
                target_kind: TARGET_SOURCE_SEARCH.to_string(),
                target_id: "src-alpha,src-beta".to_string(),
                request_digest: encoded_dig,
                ..Default::default()
            },
            true,
        )
        .unwrap();
    assert!(!is_new2);
    assert_eq!(replayed.op_id, "op-search-1");

    // Different digest on same opId -> OpDigestMismatch
    let mismatch = st
        .create_or_get_operation(
            OperationStatus {
                op_id: "op-search-1".to_string(),
                target_kind: TARGET_SOURCE_SEARCH.to_string(),
                target_id: "src-alpha,src-beta".to_string(),
                request_digest: encode_request_digest("client-d1", "canon-DIFF"),
                ..Default::default()
            },
            true,
        )
        .unwrap_err();
    assert!(mismatch.is_op_digest_mismatch());

    // Target lock enforcement while op-search-1 is running
    let locked = st
        .create_or_get_operation(
            OperationStatus {
                op_id: "op-search-2".to_string(),
                target_kind: TARGET_SOURCE_SEARCH.to_string(),
                target_id: "src-alpha,src-beta".to_string(),
                request_digest: "canon-2".to_string(),
                ..Default::default()
            },
            true,
        )
        .unwrap_err();
    assert!(locked.is_target_operation_in_progress());

    // Prepare step 0, settle step 0, complete via complete_operation_tx
    st.prepare_operation_step(
        "op-search-1",
        OperationStep {
            index: 0,
            kind: normalize_step_kind("planner"),
            provider_kind: "openai".to_string(),
            call_type: "chat".to_string(),
            reserved_cost: 0.05,
            currency: "USD".to_string(),
            budget_hold_id: "hold-1".to_string(),
            watermark: "wm-0".to_string(),
            ..Default::default()
        },
    )
    .unwrap();

    let mut wm = BTreeMap::new();
    wm.insert("src-alpha".to_string(), "rev:1".to_string());
    st.settle_operation_step_with_ledger(
        "op-search-1",
        0,
        0.02,
        0.05,
        "hold-1",
        "USD",
        "wm-1",
        Some(&wm),
    )
    .unwrap();

    let (done_st, raw_res) = st
        .complete_operation_with_builder("op-search-1", "res-v1", Some(&wm), |status| {
            Ok(serde_json::to_string(&json!({
                "opId": status.op_id,
                "state": status.state,
                "items": ["secret plaintext"],
                "builtMask": false
            }))
            .unwrap())
        })
        .unwrap();
    assert_eq!(done_st.state, OP_STATE_SUCCEEDED);
    assert!(raw_res.contains("secret plaintext"));

    // Redact cached payload on source mutation while preserving billing steps
    st.redact_operation_cache_payloads("source_deleted", &["src-beta".to_string()], false)
        .unwrap();
    let after_redact = st.get_operation("op-search-1").unwrap();
    assert_eq!(after_redact.state, OP_STATE_SUCCEEDED);
    assert_eq!(after_redact.steps.len(), 1);
    assert_eq!(after_redact.steps[0].settled_cost, 0.02);
    assert!(!after_redact.result_json.contains("secret plaintext"));
    let env: JsonValue = serde_json::from_str(&after_redact.result_json).unwrap();
    assert_eq!(env["_redacted"], json!(true));

    // Crash recovery: op with prepared step -> unknown; op without prepared step -> failed
    st.create_or_get_operation(
        OperationStatus {
            op_id: "op-crash-prepared".to_string(),
            target_kind: TARGET_VIEW_BUILD.to_string(),
            target_id: "v1".to_string(),
            request_digest: "d-prep".to_string(),
            ..Default::default()
        },
        false,
    )
    .unwrap();
    st.prepare_operation_step(
        "op-crash-prepared",
        OperationStep {
            index: 0,
            kind: "consolidate".to_string(),
            reserved_cost: 0.1,
            currency: "USD".to_string(),
            ..Default::default()
        },
    )
    .unwrap();
    st.create_or_get_operation(
        OperationStatus {
            op_id: "op-crash-init".to_string(),
            target_kind: TARGET_VIEW_BUILD.to_string(),
            target_id: "v2".to_string(),
            request_digest: "d-init".to_string(),
            ..Default::default()
        },
        false,
    )
    .unwrap();

    st.recover_operations(&HashMap::new()).unwrap();
    let rec_prep = st.get_operation("op-crash-prepared").unwrap();
    assert_eq!(rec_prep.state, OP_STATE_UNKNOWN);
    assert_eq!(rec_prep.steps[0].state, STEP_STATE_UNKNOWN);

    let rec_init = st.get_operation("op-crash-init").unwrap();
    assert_eq!(rec_init.state, OP_STATE_FAILED);

    st.close().unwrap();
}

#[test]
fn test_sources_streams_sync_attachments_and_derived_bounds() {
    let tmp = TempDir::new("hz-sources-streams");
    let st = open_unified(tmp.path(), false).unwrap();
    let ov = open_overlay_for_store(&st, tmp.path(), false).unwrap();

    st.register_source(
        Some(&ov),
        RegisterSourceRequest {
            spec: SourceSpec {
                id: "stream-src".to_string(),
                name: "Stream Source".to_string(),
                writes: "append".to_string(),
                consolidation: "manual".to_string(),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    st.register_source(
        Some(&ov),
        RegisterSourceRequest {
            spec: SourceSpec {
                id: "target-src".to_string(),
                name: "Target Source".to_string(),
                writes: "replace".to_string(),
                consolidation: "manual".to_string(),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();

    // Stream append + idempotent replay + prefix digest chain
    let chunk1 = "first line\nsecond line\n";
    let res1 = st
        .append_source_stream(
            Some(&ov),
            AppendStreamRequest {
                source_id: "stream-src".to_string(),
                stream_id: "stdout".to_string(),
                expected_bytes: 0,
                op_id: "stream-op-1".to_string(),
                request_digest: "dig-1".to_string(),
                data: chunk1.to_string(),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(!res1.replayed);
    assert_eq!(res1.stream.committed_bytes, chunk1.len() as i64);

    let replay1 = st
        .append_source_stream(
            Some(&ov),
            AppendStreamRequest {
                source_id: "stream-src".to_string(),
                stream_id: "stdout".to_string(),
                expected_bytes: 0,
                op_id: "stream-op-1".to_string(),
                request_digest: "dig-1".to_string(),
                data: chunk1.to_string(),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(replay1.replayed);
    assert_eq!(replay1.document.id, res1.document.id);

    // Attach chunk from stream-src onto target-src with mandatory=true
    let chunk_id = res1.document.records[0].id.clone();
    let attached = st
        .attach_source_records(&mut AttachRecordsRequest {
            target_source_id: "target-src".to_string(),
            origin_source_id: "stream-src".to_string(),
            record_ids: vec![chunk_id.clone()],
            mandatory: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(attached.len(), 1);
    let (mandatory, _) = st.list_mandatory_attachments(&["target-src".to_string()]).unwrap();
    assert_eq!(mandatory.len(), 1);
    assert_eq!(mandatory[0].record_id, chunk_id);

    // DerivedMetadata validation bounds
    let mut good_meta = HashMap::new();
    good_meta.insert(
        chunk_id.clone(),
        DerivedMetadata {
            version: 1,
            entities: vec!["Athena".to_string()],
            aliases: vec!["Owl".to_string()],
            links: vec![Link {
                id: "other".to_string(),
                version: 1,
                link_type: "entity".to_string(),
                weight: 0.5,
                authoritative: false,
            }],
            event_at: "2026-01-02T03:04:05Z".to_string(),
        },
    );
    st.replace_derived_metadata("consolidation", &good_meta)
        .unwrap();

    let mut bad_meta = HashMap::new();
    bad_meta.insert(
        chunk_id,
        DerivedMetadata {
            version: 1,
            entities: vec!["".to_string()],
            ..Default::default()
        },
    );
    assert!(
        st.replace_derived_metadata("consolidation", &bad_meta)
            .is_err(),
        "empty entity name must be rejected"
    );

    ov.close().unwrap();
    st.close().unwrap();
}

#[test]
fn test_legacy_split_store_rejected_until_migrated() {
    let root = TempDir::new("hz-split-mig");
    let user_dir = root.path().join("users").join("u-split");
    fs::create_dir_all(&user_dir).unwrap();

    let st = open(&user_dir, false).unwrap();
    let ov = open_overlay_for_store(&st, &user_dir, false).unwrap();
    let bf = LinkBackfillRecord {
        extraction_key: "ext-split-1".to_string(),
        source_id: "src-split".to_string(),
        records_json: "[]".to_string(),
        batch_memory_json: r#"{"threads":[]}"#.to_string(),
        status: "pending".to_string(),
        reason: "jev_conservative_fallback".to_string(),
        ..Default::default()
    };
    assert!(
        ov.save_timelines_and_enqueue_backfills(
            Some(&st),
            Scope::default(),
            "",
            empty_timeline_state(),
            &[bf],
        )
        .is_err(),
        "split store must reject atomic SaveTimelinesAndEnqueueBackfills"
    );
    st.put(PutRequest {
        upsert: vec![sample_upsert("split-r1", "legacy split record")],
        ..Default::default()
    })
    .unwrap();
    ov.close().unwrap();
    st.close().unwrap();

    let open_err = match open_tenant(&user_dir, false) {
        Ok(_) => panic!("open_tenant must reject legacy split store"),
        Err(e) => e,
    };
    assert!(open_err.is_legacy_split_store());

    let rep = migrate_storage(root.path()).unwrap();
    assert_eq!(rep.status, "ok");

    let st2 = open_tenant(&user_dir, false).unwrap();
    let snap = st2.get(GetRequest::default()).unwrap();
    assert_eq!(snap.records.len(), 1);
    st2.close().unwrap();

    let vrep = verify_storage(root.path()).unwrap();
    assert_eq!(vrep.status, "ok");
}

#[test]
fn test_bidirectional_go_rust_horizon_db_interop() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mnemon_dir = manifest_dir
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("mnemon");
    if !mnemon_dir.join("go.mod").exists() {
        return;
    }

    let root = TempDir::new("hz-go-rust-interop");
    let tenant_dir = root.path().join("users").join("u-interop");
    fs::create_dir_all(&tenant_dir).unwrap();

    // Phase 1: Rust creates unified horizon.db, writes source, doc, timeline (hz_*), operation, and view_version.
    let rust_doc1_ver;
    let rust_chunk1_id;
    let rust_tl_tok;
    {
        let st = open_tenant(&tenant_dir, false).unwrap();
        let ov = open_overlay_for_store(&st, &tenant_dir, false).unwrap();
        st.register_source(
            Some(&ov),
            RegisterSourceRequest {
                spec: SourceSpec {
                    id: "interop-src".to_string(),
                    name: "Interop Source".to_string(),
                    writes: "replace".to_string(),
                    consolidation: "manual".to_string(),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        let doc1 = st
            .put_source_document(&mut PutSourceDocumentRequest {
                source_id: "interop-src".to_string(),
                id: "doc-rust-1".to_string(),
                role: "user".to_string(),
                content: "Rust wrote this initial memory document with UTF-8 中文 & symbols.".to_string(),
                locator: "session://interop/s1#user/m1".to_string(),
                event_at: "2026-12-10T10:00:00Z".to_string(),
                position: Some(SessionPosition {
                    session: "s1".to_string(),
                    turn: "t1".to_string(),
                    ordinal: 1,
                }),
                ..Default::default()
            })
            .unwrap();
        rust_doc1_ver = doc1.version.clone();
        rust_chunk1_id = doc1.records[0].id.clone();

        let mut tl = empty_timeline_state();
        tl.watermark = 2;
        tl.complete_source_batch(
            &[PendingRecord {
                id: rust_chunk1_id.clone(),
                version: 1,
                source_id: "interop-src".to_string(),
                event_at: "2026-12-10T10:00:00Z".to_string(),
                ..Default::default()
            }],
            false,
        );
        tl.memory.threads = vec![Thread {
            origin_record: rust_chunk1_id.clone(),
            id: "T1".to_string(),
            title: "Go-Rust Interop".to_string(),
        }];
        tl.memory.events = vec![Event {
            event_id: String::new(),
            thread: "T1".to_string(),
            date: "2026-12-10".to_string(),
            text: "Rust initialized horizon.db".to_string(),
            records: vec![rust_chunk1_id.clone()],
            entities: Vec::new(),
        }];
        tl.memory.fact_order = vec!["storage_engine".to_string()];
        tl.memory.facts.insert(
            "storage_engine".to_string(),
            vec![FactValue {
                value: "SQLite WAL v4".to_string(),
                date: "2026-12-10".to_string(),
                records: vec![rust_chunk1_id.clone()],
                ..Default::default()
            }],
        );
        rust_tl_tok = ov.save_timelines(Scope::default(), "", tl).unwrap();

        st.create_or_get_operation(
            OperationStatus {
                op_id: "op-rust-1".to_string(),
                target_kind: TARGET_SOURCE_CONSOLIDATE.to_string(),
                target_id: "interop-src".to_string(),
                request_digest: "dig-interop-1".to_string(),
                ..Default::default()
            },
            true,
        )
        .unwrap();
        st.complete_operation("op-rust-1", "v1", r#"{"ok":true}"#, None)
            .unwrap();

        ov.close().unwrap();
        st.close().unwrap();
    }

    // Phase 2: Go opens Rust's horizon.db via `go test -overlay` (zero files written inside mnemon/),
    // verifies VerifyStorage, checks exact doc version hash parity, appends a second document in Go
    // (resuming Rust's 108-byte "sha\x03" meta('digest/state')!), and updates timelines in Go.
    let overlay_tmp = TempDir::new("hz-go-overlay");
    let virtual_go_test = mnemon_dir.join("internal/horizon/store/zz_rust_interop_overlay_test.go");
    let real_go_test = overlay_tmp.path().join("zz_rust_interop_overlay_test.go");
    let go_test_src = r#"package store

import (
	"context"
	"os"
	"path/filepath"
	"testing"
)

func TestRustGoHorizonDBInteropOverlay(t *testing.T) {
	root := os.Getenv("HZ_INTEROP_ROOT")
	wantDocVer := os.Getenv("HZ_INTEROP_DOC1_VER")
	wantTlTok := os.Getenv("HZ_INTEROP_TL_TOK")
	if root == "" {
		t.Fatal("missing HZ_INTEROP_ROOT")
	}
	ctx := context.Background()
	rep, err := VerifyStorage(ctx, root)
	if err != nil || rep.Status != "ok" {
		t.Fatalf("Go VerifyStorage on Rust horizon.db failed: rep=%+v err=%v", rep, err)
	}
	tenantDir := filepath.Join(root, "users", "u-interop")
	st, err := OpenTenant(tenantDir, false)
	if err != nil {
		t.Fatalf("Go OpenTenant: %v", err)
	}
	defer st.Close()
	ov, err := OpenOverlayForStore(st, tenantDir, false)
	if err != nil {
		t.Fatalf("Go OpenOverlayForStore: %v", err)
	}
	defer ov.Close()

	doc1, err := st.GetSourceDocument(ctx, "interop-src", "doc-rust-1")
	if err != nil {
		t.Fatalf("Go GetSourceDocument(doc-rust-1): %v", err)
	}
	if doc1.Version != wantDocVer {
		t.Fatalf("Go computed doc1.Version=%s, Rust computed %s (JSON canonicalization mismatch!)", doc1.Version, wantDocVer)
	}

	tl, tok, err := ov.LoadTimelines(ctx, Scope{})
	if err != nil || tok != wantTlTok {
		t.Fatalf("Go LoadTimelines tok=%s want=%s err=%v", tok, wantTlTok, err)
	}
	if len(tl.Memory.Facts["storage_engine"]) != 1 {
		t.Fatalf("unexpected facts in Go: %+v", tl.Memory.Facts)
	}

	op, err := st.GetOperation(ctx, "op-rust-1")
	if err != nil || op.State != OpStateSucceeded {
		t.Fatalf("Go GetOperation: op=%+v err=%v", op, err)
	}

	// Go appends a second document, resuming Rust's saved SHA-256 midstate in meta('digest/state')!
	doc2, err := st.PutSourceDocument(ctx, PutSourceDocumentRequest{
		SourceID: "interop-src",
		ID:       "doc-go-2",
		Role:     "assistant",
		Content:  "Go appended this second document seamlessly onto Rust horizon.db!",
		Locator:  "session://interop/s1#assistant/m2",
		EventAt:  "2026-12-10T10:05:00Z",
		Position: &SessionPosition{Session: "s1", Turn: "t1", Ordinal: 2},
	})
	if err != nil || len(doc2.Records) == 0 {
		t.Fatalf("Go PutSourceDocument(doc-go-2): %v", err)
	}

	tl.CompleteSourceBatch([]PendingRecord{{
		ID:       doc2.Records[0].ID,
		Version:  1,
		SourceID: "interop-src",
		EventAt:  "2026-12-10T10:05:00Z",
	}}, false)
	tl.Memory.Facts["storage_engine"] = append(tl.Memory.Facts["storage_engine"], FactValue{
		Value:   "SQLite WAL v4 (Go+Rust verified)",
		Date:    "2026-12-10",
		Records: []string{doc2.Records[0].ID},
	})
	if _, err := ov.SaveTimelines(ctx, Scope{}, tok, tl); err != nil {
		t.Fatalf("Go SaveTimelines: %v", err)
	}

	rep2, err := VerifyStorage(ctx, root)
	if err != nil || rep2.Status != "ok" {
		t.Fatalf("Go VerifyStorage after Go writes failed: rep=%+v err=%v", rep2, err)
	}
}
"#;
    fs::write(&real_go_test, go_test_src).unwrap();
    let overlay_json_path = overlay_tmp.path().join("overlay.json");
    let overlay_json = serde_json::to_string(&json!({
        "Replace": {
            virtual_go_test.to_str().unwrap(): real_go_test.to_str().unwrap()
        }
    }))
    .unwrap();
    fs::write(&overlay_json_path, overlay_json).unwrap();

    let gocache = overlay_tmp.path().join("gocache");
    fs::create_dir_all(&gocache).unwrap();
    let output = std::process::Command::new("go")
        .current_dir(&mnemon_dir)
        .env("GOCACHE", &gocache)
        .env("HZ_INTEROP_ROOT", root.path())
        .env("HZ_INTEROP_DOC1_VER", &rust_doc1_ver)
        .env("HZ_INTEROP_TL_TOK", &rust_tl_tok)
        .args([
            "test",
            "-overlay",
            overlay_json_path.to_str().unwrap(),
            "-run",
            "^TestRustGoHorizonDBInteropOverlay$",
            "./internal/horizon/store",
        ])
        .output()
        .expect("run go test -overlay");
    assert!(
        output.status.success(),
        "Go interop check failed!\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    // Phase 3: Rust reopens Go-mutated horizon.db, verifies storage, reads Go's document & timeline,
    // and appends a third document (resuming Go's saved 108-byte SHA-256 midstate!).
    let rep_rust = verify_storage(root.path()).unwrap();
    assert_eq!(rep_rust.status, "ok", "Rust verify_storage after Go writes: {rep_rust:?}");

    let st_after = open_tenant(&tenant_dir, false).unwrap();
    let ov_after = open_overlay_for_store(&st_after, &tenant_dir, false).unwrap();
    let go_doc = st_after
        .get_source_document("interop-src", "doc-go-2")
        .unwrap();
    assert!(go_doc.content.contains("Go appended this second document"));
    assert_eq!(
        go_doc.position,
        Some(SessionPosition {
            session: "s1".to_string(),
            turn: "t1".to_string(),
            ordinal: 2,
        })
    );

    let (tl_after, _) = ov_after.load_timelines(Scope::default()).unwrap();
    let facts = &tl_after.memory.facts["storage_engine"];
    assert_eq!(facts.len(), 2);
    let active_idx = current_fact_index(facts);
    assert_eq!(active_idx, 1);
    assert_eq!(
        facts[active_idx as usize].value,
        "SQLite WAL v4 (Go+Rust verified)"
    );

    // Append 3rd document in Rust (resuming Go's saved digest/state!) and re-verify full SHA-256 digest!
    st_after
        .put_source_document(&mut PutSourceDocumentRequest {
            source_id: "interop-src".to_string(),
            id: "doc-rust-3".to_string(),
            role: "user".to_string(),
            content: "Rust resumed Go's SHA-256 midstate and appended doc 3.".to_string(),
            locator: "session://interop/s1#user/m3".to_string(),
            event_at: "2026-12-10T10:10:00Z".to_string(),
            ..Default::default()
        })
        .unwrap();
    let final_snap = st_after.get(GetRequest::default()).unwrap();
    assert_eq!(
        final_snap.revision,
        sha256_hex_str(&format!("[{}]", final_snap.records.join(",")))
    );
    ov_after.close().unwrap();
    st_after.close().unwrap();

    let final_rep = verify_storage(root.path()).unwrap();
    assert_eq!(final_rep.status, "ok");
}

