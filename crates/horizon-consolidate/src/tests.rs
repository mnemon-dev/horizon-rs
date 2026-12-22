use crate::engine::{format_consolidation_memory, Consolidation};
use crate::fold::{
    apply_reply_with, batch_section, canonical_date_prefix, extract_record_event_at,
    format_go_rounded_seconds_from_ms, ground_extracted_date, next_batch, readable, FoldSpec,
};
use crate::interactions::{
    group_turns, join_turn, message_span, same_turn, standing_evidence, turn_group_end,
    turn_support,
};
use crate::layered::{
    extraction_key_with_model, layered_batches, Extraction, FoldJob,
};
use crate::layered_link::{
    latest_text, pack_links, pair_questions, thread_alias, LinkItem, LinkKind, LinkPair,
};
use crate::maintenance::{apply_maintenance, Change, Maintenance, Witness};
use crate::role_reading::{RoleReading, READ_EXCERPT, READ_FULL, READ_IGNORE};
use crate::{
    bm25_top, go_escape_json_html, lexical_tokens, value_text, CallContext, Config,
    ConsolidateError, ConsolidateRequest, ConsolidateResult, Engine,
};
use horizon_llm::{Completer, Decider, LlmError, Models, PromptSet, PromptValue, Question};
use horizon_safety::{js_len, Usage};
use horizon_store::{
    current_fact_index, empty_timeline_state, marshal_batch_records_json, open, open_overlay,
    open_overlay_for_store, open_unified, source_document_identity, Event, FactValue,
    LinkBackfillRecord, MessageSpan, PendingRecord, PutSourceDocumentRequest, RecordValue,
    RegisterSourceRequest, Scope, SessionPosition, SourceSpec, Thread, TimelineMemory,
};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

struct TestDir {
    path: PathBuf,
}

impl TestDir {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("hz-consolidate-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

struct FakeCompleter {
    func: Box<dyn Fn(&str, &str) -> Result<(String, Usage), LlmError> + Send + Sync>,
}

impl Completer for FakeCompleter {
    fn complete(
        &self,
        _ctx: &CallContext,
        system: &str,
        prompt: &str,
    ) -> Result<(String, Usage), LlmError> {
        (self.func)(system, prompt)
    }
}

struct FakeDecider {
    func: Box<
        dyn Fn(&Value, &BTreeMap<String, Question>) -> Result<(HashMap<String, f64>, Usage), LlmError>
            + Send
            + Sync,
    >,
}

impl Decider for FakeDecider {
    fn decide(
        &self,
        ctx: &CallContext,
        state: &Value,
        questions: &HashMap<String, Question>,
    ) -> Result<(HashMap<String, f64>, Usage), LlmError> {
        let ordered: BTreeMap<String, Question> =
            questions.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        self.decide_ordered(ctx, state, &ordered)
    }

    fn decide_ordered(
        &self,
        _ctx: &CallContext,
        state: &Value,
        questions: &BTreeMap<String, Question>,
    ) -> Result<(HashMap<String, f64>, Usage), LlmError> {
        (self.func)(state, questions)
    }
}

struct StubLinkDecider {
    err: Option<LlmError>,
    calls: AtomicUsize,
}

impl StubLinkDecider {
    fn new() -> Self {
        Self {
            err: None,
            calls: AtomicUsize::new(0),
        }
    }
}

impl Decider for StubLinkDecider {
    fn decide(
        &self,
        ctx: &CallContext,
        state: &Value,
        questions: &HashMap<String, Question>,
    ) -> Result<(HashMap<String, f64>, Usage), LlmError> {
        let ordered: BTreeMap<String, Question> =
            questions.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        self.decide_ordered(ctx, state, &ordered)
    }

    fn decide_ordered(
        &self,
        _ctx: &CallContext,
        _state: &Value,
        questions: &BTreeMap<String, Question>,
    ) -> Result<(HashMap<String, f64>, Usage), LlmError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if let Some(ref e) = self.err {
            return Err(e.clone());
        }
        let mut out = HashMap::with_capacity(questions.len());
        for k in questions.keys() {
            out.insert(k.clone(), 0.92);
        }
        Ok((out, Usage::default()))
    }
}

fn positioned(id: &str, turn: &str, role: &str, text: &str, ordinal: i32) -> PendingRecord {
    PendingRecord {
        id: id.to_string(),
        version: (ordinal + 1) as i64,
        text: format!("{role}: {text}"),
        source_id: "one".to_string(),
        span: Some(MessageSpan {
            position: SessionPosition {
                session: "x".to_string(),
                turn: turn.to_string(),
                ordinal,
            },
            role: role.to_string(),
            message: id.to_string(),
            part: 1,
            parts: 1,
            start: 0,
            end: text.len(),
            sha256: String::new(),
        }),
        ..PendingRecord::default()
    }
}

// ---------------------------------------------------------------------------
// consolidate_test.go
// ---------------------------------------------------------------------------

#[test]
fn test_config_rejects_flat_timelines_and_normalizes_layered() {
    let mut bad = Config {
        mode: "timelines".to_string(),
        ..Config::default()
    };
    assert!(
        bad.normalize().is_err(),
        "expected retired timelines mode to be rejected"
    );

    let mut cfg = Config {
        mode: "layered".to_string(),
        ..Config::default()
    };
    cfg.normalize().expect("normalize layered");
    assert_eq!(cfg.batch_characters, 10000);
    assert_eq!(cfg.max_batches, 16);
    assert_eq!(cfg.link_candidates, 8);
    assert_eq!(cfg.parallel, 4);
}

#[test]
fn test_engine_layered_consolidation_and_conflict() {
    let ctx = CallContext::background();
    let dir = TestDir::new();
    let s = Arc::new(open(dir.path().join("records.db"), false).expect("open store"));
    let ov = Arc::new(open_overlay(dir.path().join("memory-index.db"), false).expect("open overlay"));

    s.register_source(
        Some(&ov),
        RegisterSourceRequest {
            spec: SourceSpec {
                id: "ops".to_string(),
                name: "Ops".to_string(),
                format: "text".to_string(),
                writes: "replace".to_string(),
                consolidation: "background".to_string(),
                ..SourceSpec::default()
            },
            ..RegisterSourceRequest::default()
        },
    )
    .expect("register source");

    s.put_source_document(&mut PutSourceDocumentRequest {
        source_id: "ops".to_string(),
        id: "d1".to_string(),
        title: "Doc 1".to_string(),
        content: "DB port is 5432 in production cluster alpha-01 according to the February architecture consensus document and runbook.".to_string(),
        ..PutSourceDocumentRequest::default()
    })
    .expect("put d1");

    s.put_source_document(&mut PutSourceDocumentRequest {
        source_id: "ops".to_string(),
        id: "d2".to_string(),
        title: "Doc 2".to_string(),
        content: "DB port changed to 6432 in production cluster alpha-01 after PgBouncer connection pooling cutover in March.".to_string(),
        ..PutSourceDocumentRequest::default()
    })
    .expect("put d2");

    let mut cfg = Config {
        mode: "layered".to_string(),
        batch_characters: 100,
        max_batches: 4,
        parallel: 2,
        ..Config::default()
    };
    cfg.normalize().expect("normalize");

    let consolidator = Arc::new(FakeCompleter {
        func: Box::new(|_, prompt| {
            let reply = if js_len(prompt) > 0 && prompt.contains("5432") {
                r#"{"events":[{"thread":"new: DB Port","date":"2026/02/01","text":"DB port set to 5432.","entities":["DB"],"records":["r0"]}],"facts":[{"key":"db · port","value":"5432","date":"2026/02/01","entities":["DB"],"records":["r0"],"conflict":false}],"directives":[]}"#
            } else {
                r#"{"events":[{"thread":"new: DB Port","date":"2026/02/02","text":"DB port changed to 6432.","entities":["DB"],"records":["r0"]}],"facts":[{"key":"db · port","value":"6432","date":"2026/02/02","entities":["DB"],"records":["r0"],"conflict":false}],"directives":[]}"#
            };
            Ok((
                reply.to_string(),
                Usage {
                    input_tokens: 10,
                    output_tokens: 5,
                    ..Usage::default()
                },
            ))
        }),
    });

    let judge = Arc::new(FakeDecider {
        func: Box::new(|_, questions| {
            let mut ans = HashMap::new();
            for k in questions.keys() {
                ans.insert(k.clone(), 0.9);
            }
            Ok((
                ans,
                Usage {
                    input_tokens: 4,
                    output_tokens: 1,
                    ..Usage::default()
                },
            ))
        }),
    });

    let mut eng = Engine::new(
        Some(s.clone()),
        Some(ov.clone()),
        Models {
            consolidator: Some(consolidator),
            judge: Some(judge),
            planner: None,
        },
        Some(cfg),
    );
    eng.policy_consolidation = true;

    let res = eng
        .consolidate(&ctx, ConsolidateRequest::default())
        .expect("Consolidate");
    assert_eq!(res.folded, 2, "unexpected res: {res:?}");
    assert_eq!(res.conflicts, 1, "unexpected res: {res:?}");
    assert_eq!(res.threads_linked, 1, "unexpected res: {res:?}");

    let (c, ok) = eng
        .consolidated(&ctx, &Scope::default(), 10)
        .expect("Consolidated");
    assert!(ok);
    assert_eq!(c.threads.len(), 1);
    assert_eq!(c.facts.len(), 1);
    assert_eq!(c.facts[0].values.len(), 2);
    assert!(c.facts[0].values[1].conflict);
}

// ---------------------------------------------------------------------------
// maintenance_test.go
// ---------------------------------------------------------------------------

#[test]
fn test_maintain_scoped_evidence() {
    let mut s = empty_timeline_state();
    let hash = "c".repeat(64);
    let r = |doc: &str, id: &str, a: usize, b: usize| PendingRecord {
        id: id.to_string(),
        source_id: "s".to_string(),
        explicit_event_at: true,
        event_at: "2026-12-01T01:00:00Z".to_string(),
        span: Some(MessageSpan {
            message: source_document_identity("s", doc),
            sha256: hash.clone(),
            start: a,
            end: b,
            ..MessageSpan::default()
        }),
        ..PendingRecord::default()
    };
    s.pending = vec![
        r("d", "one", 0, 5),
        r("d", "two", 5, 10),
        r("e", "other", 0, 2),
    ];
    s.memory.threads = vec![Thread {
        id: "T5".to_string(),
        title: "before".to_string(),
        origin_record: "founder".to_string(),
    }];

    let plan = Maintenance {
        evidence: vec![Witness {
            source: "s".to_string(),
            document: "d".to_string(),
            hash: hash.clone(),
            start: 2,
            end: 9,
        }],
        changes: vec![
            Change {
                kind: "event".to_string(),
                thread: "new:1".to_string(),
                title: "new".to_string(),
                text: "first".to_string(),
                evidence: vec![0],
                ..Change::default()
            },
            Change {
                kind: "event".to_string(),
                thread: "T5".to_string(),
                title: "before".to_string(),
                text: "linked".to_string(),
                evidence: vec![0],
                ..Change::default()
            },
            Change {
                kind: "fact".to_string(),
                thread: "new:1".to_string(),
                key: "topic · fact".to_string(),
                text: "result".to_string(),
                evidence: vec![0],
                ..Change::default()
            },
        ],
    };

    let mutations: Vec<(bool, Box<dyn Fn(&mut Maintenance)>)> = vec![
        // len(rows) == 0 -> 409 SourceConflict
        (true, Box::new(|p| p.evidence[0].source = "unknown".to_string())),
        (true, Box::new(|p| p.evidence[0].hash = "a".repeat(64))),
        // at < w.End (10 < 13) -> 400 SourceInvalid
        (false, Box::new(|p| p.evidence[0].end = 13)),
        // out-of-range evidence ref -> 400 SourceInvalid
        (false, Box::new(|p| p.changes[1].evidence = vec![2])),
        // existing thread title mismatch / unknown thread ID -> 409 SourceConflict
        (true, Box::new(|p| p.changes[1].title = "other".to_string())),
        (true, Box::new(|p| p.changes[1].thread = "T99".to_string())),
        // invalid change kind / negative offsets -> 400 SourceInvalid
        (false, Box::new(|p| p.changes[1].kind = "sql".to_string())),
        (false, Box::new(|p| p.evidence[0].start = -1)),
        (false, Box::new(|p| p.changes[1].evidence = vec![-1])),
    ];

    for (expect_conflict, mutate) in mutations {
        let mut x = plan.clone();
        mutate(&mut x);
        let pending_snap = s.pending.clone();
        let err = apply_maintenance(&mut s, &pending_snap, &x).expect_err("accepted invalid plan");
        if expect_conflict {
            assert!(err.is_source_conflict(), "expected SourceConflict, got {err:?}");
        } else {
            assert!(err.is_source_invalid(), "expected SourceInvalid, got {err:?}");
        }
        assert_eq!(s.memory.events.len(), 0);
        assert_eq!(s.memory.threads.len(), 1);
        assert_eq!(s.pending.len(), 3);
    }

    let pending_snap = s.pending.clone();
    let ids = apply_maintenance(&mut s, &pending_snap, &plan).expect("apply valid maintenance");
    assert_eq!(ids.get("new:1").map(|s| s.as_str()), Some("T6"));
    assert_eq!(ids.get("T5").map(|s| s.as_str()), Some("T5"));
    assert_eq!(s.pending.len(), 1);
    assert_eq!(s.pending[0].id, "other");
    assert_eq!(s.memory.threads[0].origin_record, "founder");
    assert_eq!(s.memory.events.len(), 2);
    assert_eq!(s.memory.facts.len(), 1);
    assert_eq!(s.memory.events[0].records.len(), 2);

    let pending_after = s.pending.clone();
    assert!(
        apply_maintenance(&mut s, &pending_after, &plan).is_err(),
        "already settled evidence reused as fresh"
    );

    // Verify JSON strictness (deny_unknown_fields + PascalCase aliases)
    let pascal: Result<Maintenance, _> = serde_json::from_str(
        r#"{"Evidence":[{"Source":"s","Document":"e","Hash":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc","Start":0,"End":2}],"Changes":[{"Kind":"directive","Text":"always cite","Evidence":[0]}]}"#,
    );
    assert!(pascal.is_ok());
    let unknown_field: Result<Maintenance, _> =
        serde_json::from_str(r#"{"evidence":[],"changes":[],"extra":1}"#);
    assert!(unknown_field.is_err());
}

// ---------------------------------------------------------------------------
// date_grounding_test.go
// ---------------------------------------------------------------------------

#[test]
fn test_consolidate_event_at_prompt_and_date_grounding() {
    let batch = vec![
        PendingRecord {
            id: "loc-reports-1".to_string(),
            header: String::new(),
            text: "建议保留 reports/ 目录，便于后续实验复核和横向对比。".to_string(),
            event_at: "2026-10-14T14:31:37.749Z".to_string(),
            explicit_event_at: true,
            ..PendingRecord::default()
        },
        PendingRecord {
            id: "loc-hist-2".to_string(),
            header: "release-log".to_string(),
            text: "回顾我们在 2024-03-15 发布了初代版本，当时没有自动汇总。".to_string(),
            event_at: "2026-10-14T14:35:00.000Z".to_string(),
            explicit_event_at: true,
            ..PendingRecord::default()
        },
        PendingRecord {
            id: "legacy-session-3".to_string(),
            header: "2023/05/08 (session 1)".to_string(),
            text: "User asked about hiking plans.".to_string(),
            event_at: "2026-12-05T00:00:00Z".to_string(),
            explicit_event_at: false,
            ..PendingRecord::default()
        },
    ];

    let section = batch_section("New records:", &batch);
    assert!(
        section.contains("[r0] 2026-10-14T14:31:37.749Z\n"),
        "got:\n{section}"
    );
    assert!(
        section.contains("[r1] release-log | 2026-10-14T14:35:00.000Z\n"),
        "got:\n{section}"
    );
    assert!(
        section.contains("[r2] 2023/05/08 (session 1)\n")
            && !section.contains("2026-12-05T00:00:00Z"),
        "got:\n{section}"
    );

    let reply = r#"{
        "events": [
            {"thread": "new:报告目录保留", "date": "2025/10/15", "text": "建议保留 reports/ 目录以便复核", "records": ["r0"]},
            {"thread": "new:历史版本", "date": "2024/03/15", "text": "初代版本于 2024-03-15 发布", "records": ["r1"]},
            {"thread": "new:徒步", "date": "2023/05/08", "text": "讨论徒步计划", "records": ["r2"]}
        ],
        "facts": [
            {"key": "reports_retention", "value": "keep reports/", "date": "2025/10/15", "records": ["r0"]}
        ],
        "directives": [
            {"text": "保留 reports/ 目录", "date": "2025/10/15", "records": ["r0"]}
        ]
    }"#;

    let mut mem = TimelineMemory::default();
    apply_reply_with(&mut mem, &batch, reply, false, "untitled").expect("apply_reply_with");
    assert_eq!(mem.events.len(), 3);
    assert_eq!(mem.events[0].date, "2026-10-14");
    assert_eq!(mem.events[1].date, "2024-03-15");
    assert_eq!(mem.events[2].date, "2023/05/08");
    let fvs = mem.facts.get("reports_retention").expect("fact");
    assert_eq!(fvs.len(), 1);
    assert_eq!(fvs[0].date, "2026-10-14");
    assert_eq!(mem.directives.len(), 1);
    assert_eq!(mem.directives[0].date, "2026-10-14");
}

#[test]
fn test_require_source_for_dates_without_message_time() {
    let mut batch = vec![PendingRecord {
        id: "a".to_string(),
        event_at: "2026-12-14T16:17:33Z".to_string(),
        text: "定一个小版本。".to_string(),
        ..PendingRecord::default()
    }];
    let mut mem = TimelineMemory::default();
    let reply = r#"{"events":[{"thread":"new:小版本","date":"2026/01/01","text":"定版","records":["r0"]}],"facts":[{"key":"version","value":"0.3","date":"2025/07/14","records":["r0"]}],"directives":[{"text":"收敛","date":"2026/01/01","records":["r0"]}]}"#;
    apply_reply_with(&mut mem, &batch, reply, false, "untitled").expect("apply_reply_with");
    assert_eq!(mem.events[0].date, "");
    assert_eq!(mem.facts["version"][0].date, "");
    assert_eq!(mem.directives[0].date, "");

    batch[0].text = "2026年1月1日启动。2026-02-30 不是合法日期。".to_string();
    assert_eq!(ground_extracted_date("2026/01/01", &batch), "2026-01-01");
    assert_eq!(ground_extracted_date("2026-02-30", &batch), "");
    assert_eq!(ground_extracted_date("2026/01/01", &[]), "");

    // Non-ASCII 10-byte prefix safety check
    assert_eq!(ground_extracted_date("2026年1月1日", &batch), "");

    batch[0].text = "确认定版".to_string();
    batch[0].explicit_event_at = true;
    batch[0].event_at = "2026-12-12T01:55:39.263392Z".to_string();
    assert_eq!(ground_extracted_date("2026/01/01", &batch), "2026-12-12");
}

// ---------------------------------------------------------------------------
// legacy_labels_test.go
// ---------------------------------------------------------------------------

#[test]
fn test_legacy_labels_are_ignored_and_citations_required() {
    let mut m = TimelineMemory::default();
    let batch = vec![
        PendingRecord {
            id: "a".to_string(),
            ..PendingRecord::default()
        },
        PendingRecord {
            id: "b".to_string(),
            ..PendingRecord::default()
        },
        PendingRecord {
            id: "c".to_string(),
            ..PendingRecord::default()
        },
        PendingRecord {
            id: "d".to_string(),
            ..PendingRecord::default()
        },
    ];
    let reply = r#"{"events":[{"thread":"new: copy","goal":"brochure","text":"first","records":["r0"]},{"thread":"new: copy","text":"correction","records":["r1"]},{"thread":"new: print","goal":"brochure","text":"proof","records":["r2"]},{"thread":"new: copy","goal":"poster","text":"other","records":["r3"]},{"thread":"new: invalid","goal":"bad","text":"bad","records":["r3","r99"]}]}"#;
    apply_reply_with(&mut m, &batch, reply, true, "untitled").expect("apply_reply_with");
    assert_eq!(m.threads.len(), 2);
    assert_eq!(m.events.len(), 4);
    assert_eq!(m.events[1].thread, m.events[0].thread);
    assert_eq!(m.events[3].thread, m.events[0].thread);

    let e = Engine {
        config: Some(Config {
            link_candidates: 8,
            ..Config::default()
        }),
        ..Engine::default()
    };
    let mut state = empty_timeline_state();
    let job = FoldJob::new(false, false);
    let (linked, _) = e
        .new_linker()
        .link(
            &CallContext::background(),
            &job,
            &mut state,
            &m,
            &mut ConsolidateResult::default(),
        )
        .expect("link");
    assert_eq!(linked.threads.len(), 2);
}

#[test]
fn test_session_import_clock_is_not_evidence() {
    let mut data = BTreeMap::new();
    data.insert(
        "source".to_string(),
        json!({"locator": "session://host/original"}),
    );
    let r = RecordValue {
        created_at: "2026-01-01T10:00:00Z".to_string(),
        data,
        ..RecordValue::default()
    };
    assert_eq!(extract_record_event_at(&r), "");
}

// ---------------------------------------------------------------------------
// replay_boundary_test.go
// ---------------------------------------------------------------------------

#[test]
fn test_replay_extraction_reuses_only_identical_evidence() {
    let batch = vec![
        PendingRecord {
            id: "a".to_string(),
            text: "inserted".to_string(),
            ..PendingRecord::default()
        },
        PendingRecord {
            id: "b".to_string(),
            text: "original".to_string(),
            checkpoint: 12,
            batch_start: true,
            version: 15,
            source_id: "s".to_string(),
            ..PendingRecord::default()
        },
    ];
    let got = next_batch(&batch, 2000, false).expect("next_batch");
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].id, "a");
    assert!(next_batch(&batch[1..], 2000, false).is_none());

    let spec = FoldSpec {
        system: String::new(),
        prompt: Arc::new(|_, b| batch_section("input", b)),
        entities: false,
        untitled: String::new(),
    };
    let key =
        |b: PendingRecord| extraction_key_with_model(&spec, "model", false, &[b]);
    let old = extraction_key_with_model(&spec, "model", false, &batch[1..]);
    assert_eq!(batch[1].checkpoint, 12);
    assert!(batch[1].batch_start);

    let mut base = batch[1].clone();
    base.batch_start = false;
    base.checkpoint = 200;
    assert_eq!(key(base.clone()), old);

    let changes: Vec<Box<dyn Fn(&mut PendingRecord)>> = vec![
        Box::new(|b| b.text.push('!')),
        Box::new(|b| b.version += 1),
        Box::new(|b| b.source_id = "t".to_string()),
        Box::new(|b| b.event_at = "2026-12-18".to_string()),
    ];
    for change in changes {
        let mut b = base.clone();
        change(&mut b);
        assert_ne!(key(b), old);
    }
    assert_ne!(
        old,
        extraction_key_with_model(&spec, "other", false, &batch[1..])
    );
}

// ---------------------------------------------------------------------------
// view_prompt_test.go
// ---------------------------------------------------------------------------

#[test]
fn test_view_prompt_keeps_optional_binding_and_record_contract() {
    let engine = Engine {
        config: Some(Config::default()),
        ..Engine::default()
    };
    let spec = engine.extraction_fold();
    let template = &spec.system;
    let start = template.find(r#"{"events":"#).expect("JSON contract start");
    assert!(
        serde_json::from_str::<Value>(&template[start..]).is_ok(),
        "invalid JSON contract in prompt: {}",
        &template[start..]
    );
    assert!(!template.contains("{cut}"));
    assert!(!template.contains(r#""goal""#));

    let batch = vec![
        PendingRecord {
            id: "first".to_string(),
            ..PendingRecord::default()
        },
        PendingRecord {
            id: "second".to_string(),
            ..PendingRecord::default()
        },
        PendingRecord {
            id: "third".to_string(),
            ..PendingRecord::default()
        },
    ];
    let reply = r#"{"events":[{"thread":"new: sketch","goal":"","text":"unassigned","records":["r0"]},{"thread":"new: route","goal":"Summer trip","text":"arrival","records":["r1"]},{"thread":"new: route","text":"departure","records":["r2"]}],"facts":[{"key":"city · name","value":"York","records":["r1"]}],"directives":[]}"#;
    let mut m = TimelineMemory::default();
    apply_reply_with(&mut m, &batch, reply, spec.entities, &spec.untitled)
        .expect("apply_reply_with");
    assert_eq!(m.threads.len(), 2);
    assert_eq!(m.events.len(), 3);
    assert_eq!(m.events[1].thread, m.events[2].thread);
}

#[test]
fn test_link_prompts_keep_independent_relations() {
    let texts = PromptSet::default();
    let cases = vec![
        (LinkKind::Thread, vec!["t0"]),
        (LinkKind::Key, vec!["i0", "x0"]),
        (LinkKind::Exact, vec!["x0"]),
    ];
    for (kind, keys) in cases {
        let qs = pair_questions(&texts, kind, "n11", "T77", 0);
        assert_eq!(qs.len(), keys.len());
        let mut seen = HashSet::new();
        for key in keys {
            let q = qs.get(key).expect("question key");
            assert!(seen.insert(q.instructions.clone()));
            assert!(q.instructions.contains("n11"));
            assert!(q.instructions.contains("T77"));
            assert!(!q.criteria["true"].is_empty());
            assert!(!q.criteria["false"].is_empty());
            assert_ne!(q.criteria["true"], q.criteria["false"]);
        }
    }
}

#[test]
fn test_link_context_preserves_question_and_newest_evidence() {
    let eng = Engine {
        config: Some(Config::default()),
        ..Engine::default()
    };
    let mut l = eng.new_linker();
    let mut th = Thread {
        title: "plan".to_string(),
        ..Thread::default()
    };
    let mut m = TimelineMemory {
        events: vec![
            Event {
                date: "D1".to_string(),
                text: "opening".to_string(),
                ..Event::default()
            },
            Event {
                date: "D2".to_string(),
                text: "middle".to_string(),
                ..Event::default()
            },
            Event {
                date: "D3".to_string(),
                text: "third".to_string(),
                ..Event::default()
            },
            Event {
                date: "D4".to_string(),
                text: "fourth".to_string(),
                ..Event::default()
            },
            Event {
                date: "D5".to_string(),
                text: "fifth".to_string(),
                ..Event::default()
            },
        ],
        ..TimelineMemory::default()
    };
    assert_eq!(
        l.link_context(&th, &m, &[0], "original"),
        "Thread: plan\nOpening: D1 opening"
    );
    th.title = "step".to_string();
    assert_eq!(
        l.link_context(&th, &m, &[0, 1, 2, 3, 4], "original"),
        "Thread: step\nOpening: D1 opening\nLatest: D5 fifth"
    );
    assert_eq!(
        l.link_context(&Thread::default(), &m, &[0], "legacy"),
        "legacy"
    );
    m.events[0].text = "中".repeat(800);
    let got = l.link_context(&th, &m, &[0], "");
    assert!(got.chars().count() <= 600);

    let mut overrides = BTreeMap::new();
    overrides.insert(
        "judge.topic.text".to_string(),
        PromptValue::Text("custom".to_string()),
    );
    l.texts = Arc::new(PromptSet::new(&[overrides]));
    assert_eq!(l.link_context(&th, &m, &[0], "custom"), "custom");
}

#[test]
fn test_thread_aliases_are_local_to_each_request() {
    let texts = PromptSet::default();
    let news = vec![
        LinkItem {
            id: "n1".to_string(),
            text: String::new(),
        },
        LinkItem {
            id: "n2".to_string(),
            text: String::new(),
        },
    ];
    let cands = vec![
        LinkItem {
            id: "T2".to_string(),
            text: "first".to_string(),
        },
        LinkItem {
            id: "T45".to_string(),
            text: "second".to_string(),
        },
        LinkItem {
            id: "K2".to_string(),
            text: "key".to_string(),
        },
    ];
    let pairs = vec![
        LinkPair {
            kind: LinkKind::Thread,
            item: 0,
            candidate: 0,
            same: 0.0,
            contradicts: 0.0,
        },
        LinkPair {
            kind: LinkKind::Key,
            item: 1,
            candidate: 2,
            same: 0.0,
            contradicts: 0.0,
        },
        LinkPair {
            kind: LinkKind::Thread,
            item: 0,
            candidate: 0,
            same: 0.0,
            contradicts: 0.0,
        },
        LinkPair {
            kind: LinkKind::Thread,
            item: 0,
            candidate: 1,
            same: 0.0,
            contradicts: 0.0,
        },
        LinkPair {
            kind: LinkKind::Thread,
            item: 0,
            candidate: 1,
            same: 0.0,
            contradicts: 0.0,
        },
    ];
    let calls = pack_links(&texts, &news, &cands, &pairs, 5);
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].state.candidates.len(), 3);
    assert_eq!(calls[1].state.candidates.len(), 1);

    let checks = [
        (0, 0, "t0", "TA"),
        (0, 1, "i1", "K2"),
        (0, 0, "t2", "TA"),
        (0, 2, "t3", "TB"),
        (1, 0, "t0", "TA"),
    ];
    for (call_idx, cand_idx, q_key, label) in checks {
        let c = &calls[call_idx];
        assert_eq!(c.state.candidates[cand_idx].id, label);
        assert!(c.questions[q_key].instructions.contains(label));
    }
    assert_eq!(cands[0].id, "T2");
    assert_eq!(pairs[calls[1].pair_indices[0]].candidate, 1);
    assert_eq!(thread_alias(27), "TAA");
}

// ---------------------------------------------------------------------------
// withdrawal_test.go
// ---------------------------------------------------------------------------

#[test]
fn test_withdrawn_facts_are_grounded_and_targeted() {
    let mut m = empty_timeline_state().memory;
    let batch = vec![
        PendingRecord {
            id: "r-fri".to_string(),
            text: "周五发布".to_string(),
            ..PendingRecord::default()
        },
        PendingRecord {
            id: "r-thu".to_string(),
            text: "改为周四，原周五安排已作废".to_string(),
            ..PendingRecord::default()
        },
        PendingRecord {
            id: "r-cancel".to_string(),
            text: "撤回周四的安排，新时间待定".to_string(),
            ..PendingRecord::default()
        },
    ];
    let reply = r#"{"facts":[
        {"key":"发版日","value":"周五","date":"2026/12/01","records":["r0"]},
        {"key":"发版日","value":"周四","date":"2026/12/02","records":["r1"]},
        {"key":"发版日","value":"周四","withdrawn":true,"date":"2026/12/03","records":["r2"]},
        {"key":"撤错","value":"周四","withdrawn":true,"records":["r2","r999"]},
        {"key":"未确认","value":"周四","withdrawn":true,"conflict":true,"records":["r2"]},
        {"key":"无依据","value":"周二"},
        {"key":"状态","value":"已取消","records":["r2"]}]}"#;
    apply_reply_with(&mut m, &batch, reply, true, "").expect("apply_reply_with");
    let chain = &m.facts["发版日"];
    assert_eq!(m.fact_order.len(), 2);
    assert_eq!(chain.len(), 3);
    assert_eq!(chain[2].withdrawal_target(), "周四");
    assert_eq!(chain[2].records[0], "r-cancel");
    assert_eq!(current_fact_index(chain), -1);

    assert_eq!(latest_text("发版日", chain), "发版日");
    assert_eq!(latest_text("状态", &m.facts["状态"]), "状态: 已取消");
    assert!(value_text(None, "发版日", chain).contains("[withdrawn]"));

    let out = format_consolidation_memory(Consolidation::default(), &m);
    let values = &out.facts[0].values;
    assert_eq!(values[1].supersedes, 0);
    assert_eq!(values[2].supersedes, 1);
    assert!(values[2].withdrawn);
}

// ---------------------------------------------------------------------------
// interactions_test.go
// ---------------------------------------------------------------------------

#[test]
fn test_session_packing_and_fragment_order() {
    let mut u = positioned("u", "t", "user", &"q".repeat(36000), 1);
    let a = positioned("a", "t", "assistant", &"r".repeat(7000), 2);
    let b = positioned("b", "other", "user", "another", 3);
    let mut rows = vec![a.clone(), b.clone(), u.clone()];
    group_turns(&mut rows);
    let batches = layered_batches(&rows, 10000, 16, true);
    assert_eq!(batches.len(), 2);
    assert_eq!(batches[0].len(), 2);
    assert_eq!(batches[0][0].id, "u");
    assert_eq!(batches[1][0].id, "b");

    let s = batch_section("head", &batches[0]);
    assert_eq!(s.matches(" · Turn ").count(), 1);
    assert_eq!(s.matches(" · Message ").count(), 2);
    assert!(s.contains("[r1] rrr"));

    let mut p = positioned("u2", "t", "user", &"z".repeat(25000), 1);
    {
        let sp = p.span.as_mut().unwrap();
        sp.message = "u".to_string();
        sp.part = 2;
        sp.parts = 2;
        sp.start = 36000;
        sp.end = 61000;
    }
    u.span.as_mut().unwrap().parts = 2;
    let batches = layered_batches(&[u.clone(), p, a.clone(), b.clone()], 10000, 16, true);
    assert_eq!(batches.len(), 3);
    assert_eq!(turn_group_end(&batches, 0), 2);
    assert!(batch_section("h", &batches[1]).contains("continued (2/2)"));

    let mut seen = HashSet::new();
    for batch in &batches {
        for r in batch {
            assert!(seen.insert(r.id.clone()), "duplicate {}", r.id);
        }
    }
    assert_eq!(seen.len(), 4);

    let got = next_batch(&[b, u, a], 10000, true).expect("next_batch");
    assert_eq!(got.len(), 1);
}

#[test]
fn test_session_explicit_policy_and_attribution() {
    let mut e = Engine {
        config: Some(Config::default()),
        ..Engine::default()
    };
    let mut v = RecordValue::default();
    v.data.insert("position".to_string(), json!({}));
    assert_eq!(
        e.message_reading(&e.role_reading(), &v).mode_of("assistant"),
        READ_FULL
    );
    assert_eq!(e.role_reading().mode_of("assistant"), READ_EXCERPT);

    for mode in [READ_EXCERPT, READ_IGNORE] {
        let mut roles = BTreeMap::new();
        roles.insert("assistant".to_string(), mode.to_string());
        e.config.as_mut().unwrap().read = Some(RoleReading {
            session_full: false,
            default: READ_FULL.to_string(),
            excerpt: 0,
            roles,
        });
        assert_eq!(
            e.message_reading(&e.role_reading(), &v).mode_of("assistant"),
            mode
        );
    }

    let rows = vec![
        positioned("u", "t", "user", "from now on", 1),
        positioned("a", "t", "assistant", "answer", 2),
    ];
    let mut m = empty_timeline_state().memory;
    apply_reply_with(
        &mut m,
        &rows,
        r#"{"events":[],"facts":[{"key":"policy","value":"suggested","records":["r0"]}],"directives":[{"text":"wrong","records":["r1"]},{"text":"bad","records":["r0","r9"]},{"text":"no scope","records":["r0"]},{"text":"unfounded","standingQuote":"from next month","records":["r0"]},{"text":"wrong role","standingQuote":"answer","records":["r1"]},{"text":"keep","standingQuote":"from now on","records":["r0"]}]}"#,
        true,
        "none",
    )
    .expect("apply_reply_with");
    assert_eq!(m.events.len(), 0);
    assert_eq!(m.threads.len(), 0);
    assert_eq!(m.facts.len(), 1);
    assert_eq!(m.directives.len(), 1);
    assert_eq!(m.directives[0].text, "keep");

    let mut rec = HashMap::new();
    rec.insert("u".to_string(), rows[0].clone());
    rec.insert("a".to_string(), rows[1].clone());
    let mut ev = vec![Event {
        thread: "t".to_string(),
        records: vec!["u".to_string()],
        ..Event::default()
    }];
    let mut targets = HashMap::new();
    targets.insert("t".to_string(), "T1".to_string());
    targets.insert("other".to_string(), "T2".to_string());
    assert_eq!(turn_support(&ev, &rec, &targets)(&["a".to_string()]), "T1");

    ev.push(Event {
        thread: "other".to_string(),
        records: vec!["a".to_string()],
        ..Event::default()
    });
    assert_eq!(turn_support(&ev, &rec, &targets)(&["a".to_string()]), "");
}

#[test]
fn test_span_receipt_restores_after_restart_and_late_insert() {
    struct SessionExtractor {
        calls: AtomicUsize,
    }
    impl Completer for SessionExtractor {
        fn complete(
            &self,
            _ctx: &CallContext,
            _system: &str,
            _prompt: &str,
        ) -> Result<(String, Usage), LlmError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok((
                r#"{"events":[{"thread":"new: limits","goal":"budget","records":["r0"],"text":"request"}],"facts":[],"directives":[]}"#.to_string(),
                Usage::default(),
            ))
        }
    }

    let dir = TestDir::new();
    let ctx = CallContext::background();
    let db = Arc::new(open_unified(dir.path(), false).expect("open unified"));
    let model = Arc::new(SessionExtractor {
        calls: AtomicUsize::new(0),
    });
    let e = Engine {
        config: Some(Config::default()),
        store: Some(db.clone()),
        ..Engine::default()
    };
    let mut a = positioned("a", "1", "user", "early", 1);
    let b = positioned("b", "2", "user", "late", 2);
    let mut c = positioned("c", "3", "user", "last", 3);
    let state = empty_timeline_state();
    let job = Arc::new(FoldJob::new(false, false));

    let (run, _) = e.extract_batches(
        &ctx,
        &job,
        model.clone(),
        &state,
        &[vec![a.clone(), c.clone()]],
        1,
    );
    let x = run.wait(0);
    assert!(x.err.is_none());
    assert!(!x.reused);
    run.stop();
    drop(e);
    db.close().expect("close db");

    let db2 = Arc::new(open_unified(dir.path(), false).expect("reopen unified"));
    let e2 = Engine {
        config: Some(Config::default()),
        store: Some(db2.clone()),
        ..Engine::default()
    };
    a.checkpoint += 1;
    let batches = e2
        .plan_extractions(
            &ctx,
            Some(model.as_ref()),
            &[a.clone(), b.clone(), c.clone()],
            10000,
            4,
            true,
        )
        .expect("plan_extractions");
    assert_eq!(batches.len(), 2);
    assert_eq!(batches[0].len(), 2);
    assert_eq!(batches[1][0].id, "b");

    let (run2, _) = e2.extract_batches(&ctx, &job, model.clone(), &state, &batches, 1);
    assert!(run2.wait(0).reused);
    assert!(!run2.wait(1).reused);
    assert_eq!(model.calls.load(Ordering::SeqCst), 2);
    run2.stop();

    c.version += 1;
    let batches2 = e2
        .plan_extractions(
            &ctx,
            Some(model.as_ref()),
            &[a, c],
            10000,
            4,
            true,
        )
        .expect("plan_extractions after mutation");
    assert_eq!(batches2.len(), 1);
    let (run3, _) = e2.extract_batches(&ctx, &job, model.clone(), &state, &batches2, 1);
    assert!(!run3.wait(0).reused);
    assert_eq!(model.calls.load(Ordering::SeqCst), 3);
    run3.stop();
}

#[test]
fn test_fragment_link_uses_one_history_and_keeps_focus() {
    let rows = vec![
        positioned("u", "t", "user", "budget", 1),
        positioned("a", "t", "assistant", "budget", 2),
    ];
    let mut xs = vec![Extraction::default(), Extraction::default()];
    for (i, r) in rows.iter().enumerate() {
        xs[i].state = empty_timeline_state();
        xs[i].state.memory.threads = vec![Thread {
            id: "T1".to_string(),
            title: "amount".to_string(),
            ..Thread::default()
        }];
        xs[i].state.memory.events = vec![Event {
            thread: "T1".to_string(),
            text: "amount".to_string(),
            records: vec![r.id.clone()],
            ..Event::default()
        }];
    }
    let (joined, _, parts) = join_turn(&xs, &[rows[..1].to_vec(), rows[1..].to_vec()]);
    assert_eq!(xs[1].state.memory.events[0].thread, "T1");
    assert_eq!(parts.as_ref().map(|p| p.len()), Some(2));

    let judge = Arc::new(StubLinkDecider::new());
    let e = Engine {
        models: Models {
            judge: Some(judge.clone()),
            ..Models::default()
        },
        config: Some(Config {
            link_candidates: 8,
            ..Config::default()
        }),
        ..Engine::default()
    };
    let mut l = e.new_linker();
    let mut st = empty_timeline_state();
    st.pending = rows;
    let job = FoldJob::new(false, false);
    let ctx = CallContext::background();

    let (mut m, _) = l
        .link_parts(
            &ctx,
            &job,
            &mut st,
            &joined.state.memory,
            &mut ConsolidateResult::default(),
            parts.as_ref(),
        )
        .expect("link_parts");
    assert_eq!(m.threads.len(), 1);
    assert_eq!(m.events.len(), 2);
    assert_eq!(m.events[0].thread, m.events[1].thread);
    assert_eq!(judge.calls.load(Ordering::SeqCst), 1);

    let th = m.threads[0].clone();
    m.events.insert(
        0,
        Event {
            text: "earlier".to_string(),
            records: vec!["z".to_string()],
            ..Event::default()
        },
    );
    m.events[1].text = "founding".to_string();
    m.events[2].text = "recent".to_string();
    let text = l.link_context(&th, &m, &[0, 1, 2], "");
    assert!(text.contains("founding"), "got: {text}");
    assert!(text.contains("recent"), "got: {text}");
    assert!(!text.contains("earlier"), "got: {text}");

    st.memory = m;
    st.memory.threads.push(Thread {
        id: "T2".to_string(),
        title: "amount".to_string(),
        ..Thread::default()
    });
    st.memory.thread_sequence = 2;
    st.memory.events.push(Event {
        text: "amount".to_string(),
        thread: "T2".to_string(),
        records: vec!["v".to_string()],
        ..Event::default()
    });
    let (out, _) = l
        .link(
            &ctx,
            &job,
            &mut st,
            &xs[0].state.memory,
            &mut ConsolidateResult::default(),
        )
        .expect("link tied");
    assert_eq!(
        out.threads.len(),
        3,
        "tied continuations must leave distinct threads: {:?}",
        out.threads
    );
}

#[test]
fn test_standing_quote_must_be_in_one_user_message() {
    let first = positioned("u", "t", "user", "以后都", 1);
    let mut last = positioned("v", "t", "user", "用中文", 1);
    {
        let fs = first.span.as_ref().unwrap();
        let ls = last.span.as_mut().unwrap();
        ls.message = fs.message.clone();
        ls.start = fs.end;
        ls.end += ls.start;
    }
    assert!(standing_evidence(
        &[last.clone(), first.clone()],
        "以后都用中文"
    ));

    last.span.as_mut().unwrap().start += 1;
    assert!(!standing_evidence(
        &[first.clone(), last.clone()],
        "以后都用中文"
    ));

    last.span.as_mut().unwrap().start -= 1;
    last.span.as_mut().unwrap().message = "v".to_string();
    assert!(!standing_evidence(&[first, last.clone()], "以后都用中文"));

    last.span.as_mut().unwrap().role = "assistant".to_string();
    assert!(!standing_evidence(&[last], "用中文"));
}

#[test]
fn test_positioned_fragments_respect_source_and_read_limit() {
    let a = positioned("u", "t", "user", "hello", 1);
    let mut b = positioned("a", "t", "assistant", "response", 2);
    b.source_id = "other".to_string();
    assert!(!same_turn(&a, &b));

    b.source_id = a.source_id.clone();
    let mut roles = BTreeMap::new();
    roles.insert("assistant".to_string(), READ_EXCERPT.to_string());
    let rule = RoleReading {
        session_full: false,
        default: READ_FULL.to_string(),
        roles,
        excerpt: 40,
    };
    let text = "汉".repeat(100);
    let mut data = BTreeMap::new();
    data.insert("role".to_string(), json!("assistant"));
    data.insert("format".to_string(), json!("text-v1"));
    data.insert("documentID".to_string(), json!("doc"));
    data.insert("start".to_string(), json!(0.0));
    data.insert("end".to_string(), json!(text.len() as f64));
    data.insert("part".to_string(), json!(1.0));
    data.insert("parts".to_string(), json!(2.0));
    data.insert("position".to_string(), json!({"session": "s", "turn": "t"}));

    let (_, body) = readable(&rule, "", &text, &data, None).expect("readable");
    let span = message_span(
        &RecordValue {
            content: text,
            data,
            ..RecordValue::default()
        },
        &body,
    )
    .expect("message_span");
    assert_eq!(span.end, 120);
    assert_eq!(turn_group_end(&[vec![a], vec![b]], 0), 2);
}

// ---------------------------------------------------------------------------
// backfill_durability_test.go
// ---------------------------------------------------------------------------

#[test]
fn test_backfill_degraded_links_atomic_on_timeline_save_failure() {
    let ctx = CallContext::background();
    let dir = TestDir::new();
    let st = Arc::new(open_unified(dir.path(), false).expect("open unified"));
    let ov = Arc::new(open_overlay_for_store(&st, dir.path(), false).expect("open overlay"));

    let mut facts = BTreeMap::new();
    facts.insert(
        "杭州预算".to_string(),
        vec![FactValue {
            value: "1500 元".to_string(),
            date: "2026/11/28".to_string(),
            records: vec!["r1".to_string()],
            thread: "T1".to_string(),
            ..FactValue::default()
        }],
    );
    facts.insert(
        "杭州旅行总预算".to_string(),
        vec![FactValue {
            value: "1000 元".to_string(),
            date: "2026/11/29".to_string(),
            records: vec!["r2".to_string()],
            thread: "T2".to_string(),
            ..FactValue::default()
        }],
    );
    let mut initial = empty_timeline_state();
    initial.memory = TimelineMemory {
        threads: vec![
            Thread {
                id: "T1".to_string(),
                title: "杭州周末行程".to_string(),
                ..Thread::default()
            },
            Thread {
                id: "T2".to_string(),
                title: "杭州旅行预算调整".to_string(),
                ..Thread::default()
            },
        ],
        events: vec![
            Event {
                thread: "T1".to_string(),
                date: "2026/11/28".to_string(),
                text: "确定杭州行程预算为 1500 元".to_string(),
                records: vec!["r1".to_string()],
                ..Event::default()
            },
            Event {
                thread: "T2".to_string(),
                date: "2026/11/29".to_string(),
                text: "把杭州行程预算改成 1000 元".to_string(),
                records: vec!["r2".to_string()],
                ..Event::default()
            },
        ],
        facts,
        fact_order: vec!["杭州预算".to_string(), "杭州旅行总预算".to_string()],
        ..TimelineMemory::default()
    };
    ov.save_timelines(Scope::default(), "", initial)
        .expect("seed timelines");

    let mut batch_facts = BTreeMap::new();
    batch_facts.insert(
        "杭州旅行总预算".to_string(),
        vec![FactValue {
            value: "1000 元".to_string(),
            date: "2026/11/29".to_string(),
            records: vec!["r2".to_string()],
            thread: "T2".to_string(),
            ..FactValue::default()
        }],
    );
    let batch_mem = TimelineMemory {
        threads: vec![Thread {
            id: "T2".to_string(),
            title: "杭州旅行预算调整".to_string(),
            ..Thread::default()
        }],
        events: vec![Event {
            thread: "T2".to_string(),
            date: "2026/11/29".to_string(),
            text: "把杭州行程预算改成 1000 元".to_string(),
            records: vec!["r2".to_string()],
            ..Event::default()
        }],
        facts: batch_facts,
        fact_order: vec!["杭州旅行总预算".to_string()],
        ..TimelineMemory::default()
    };
    st.enqueue_link_backfill(
        Scope::default(),
        LinkBackfillRecord {
            backfill_id: "bf-hangzhou-budget".to_string(),
            source_id: "sess-a".to_string(),
            extraction_key: "bf-hangzhou-budget".to_string(),
            records_json: r#"[{"id":"r2"}]"#.to_string(),
            batch_memory_json: marshal_batch_records_json(&batch_mem),
            status: "pending".to_string(),
            reason: "jev_conservative_fallback".to_string(),
            ..LinkBackfillRecord::default()
        },
    )
    .expect("enqueue backfill");

    let (wdb, _) = st.aux_db(true).expect("aux_db").expect("aux_db some");
    wdb.lock()
        .execute_batch(
            "CREATE TRIGGER fail_timelines_update
             BEFORE UPDATE ON timelines
             BEGIN
                 SELECT RAISE(ABORT, 'injected timelines save failure');
             END;",
        )
        .expect("create fault trigger");

    let judge = Arc::new(StubLinkDecider::new());
    let eng = Engine {
        store: Some(st.clone()),
        overlay: Some(ov.clone()),
        models: Models {
            judge: Some(judge),
            ..Models::default()
        },
        config: Some(Config {
            link_candidates: 8,
            ..Config::default()
        }),
        ..Engine::default()
    };

    let (res, bf_err) = eng.backfill_degraded_links_outcome(&ctx, &Scope::default());
    assert!(bf_err.is_some(), "expected SaveTimelines failure");
    assert_eq!(res.verified, 0);
    assert_eq!(st.count_pending_link_backfills(Scope::default()), 1);
    let (after_fail, _) = ov.load_timelines(Scope::default()).expect("reload timelines");
    assert_eq!(after_fail.memory.threads.len(), 2);

    wdb.lock()
        .execute_batch("DROP TRIGGER fail_timelines_update;")
        .expect("drop fault trigger");

    let res2 = eng
        .backfill_degraded_links(&ctx, &Scope::default())
        .expect("backfill retry");
    assert_eq!(res2.verified, 1);
    assert_eq!(res2.remaining, 0);
    assert_eq!(st.count_pending_link_backfills(Scope::default()), 0);
    let (merged, _) = ov
        .load_timelines(Scope::default())
        .expect("reload merged timelines");
    assert_eq!(merged.memory.threads.len(), 1);
    assert_eq!(merged.memory.fact_order.len(), 1);
    assert_eq!(merged.memory.facts[&merged.memory.fact_order[0]].len(), 2);
}

#[test]
fn test_fold_cancellation_does_not_commit_timeline_without_backfill_outbox() {
    let base_ctx = CallContext::background();
    let dir = TestDir::new();
    let st = Arc::new(open_unified(dir.path(), false).expect("open unified"));
    let ov = Arc::new(open_overlay_for_store(&st, dir.path(), false).expect("open overlay"));

    let mut initial = empty_timeline_state();
    let mut facts = BTreeMap::new();
    facts.insert(
        "杭州预算".to_string(),
        vec![FactValue {
            value: "1500 元".to_string(),
            date: "2026/11/28".to_string(),
            records: vec!["r1".to_string()],
            thread: "T1".to_string(),
            ..FactValue::default()
        }],
    );
    initial.memory = TimelineMemory {
        threads: vec![Thread {
            id: "T1".to_string(),
            title: "杭州周末行程".to_string(),
            ..Thread::default()
        }],
        events: vec![Event {
            thread: "T1".to_string(),
            date: "2026/11/28".to_string(),
            text: "确定杭州行程预算为 1500 元".to_string(),
            records: vec!["r1".to_string()],
            ..Event::default()
        }],
        facts,
        fact_order: vec!["杭州预算".to_string()],
        ..TimelineMemory::default()
    };
    ov.save_timelines(Scope::default(), "", initial)
        .expect("seed timelines");

    st.register_source(
        Some(&ov),
        RegisterSourceRequest {
            spec: SourceSpec {
                id: "src-hz".to_string(),
                name: "杭州行程".to_string(),
                kind: "session".to_string(),
                writes: "replace".to_string(),
                consolidation: "background".to_string(),
                ..SourceSpec::default()
            },
            ..RegisterSourceRequest::default()
        },
    )
    .expect("register source");

    let doc2 = st
        .put_source_document(&mut PutSourceDocumentRequest {
            source_id: "src-hz".to_string(),
            id: "turn-2".to_string(),
            title: "预算改口".to_string(),
            content: "把杭州行程预算改成 1000 元".to_string(),
            event_at: "2026-11-29T10:00:00Z".to_string(),
            ..PutSourceDocumentRequest::default()
        })
        .expect("put turn-2");
    assert!(!doc2.records.is_empty());
    let r2_id = doc2.records[0].id.clone();

    let extract_reply = r#"{"events":[{"thread":"new: 杭州旅行预算调整","date":"2026/11/29","text":"把杭州行程预算改成 1000 元","records":["r0"]}],"facts":[{"key":"杭州旅行总预算","value":"1000 元","date":"2026/11/29","records":["r0"]}],"directives":[]}"#.to_string();

    let (run_ctx, cancel) = base_ctx.with_cancel();
    let cancel_handle = Arc::new(cancel);
    let cancel_in_extractor = cancel_handle.clone();
    let consolidator = Arc::new(FakeCompleter {
        func: Box::new(move |_, _| {
            cancel_in_extractor.cancel();
            Ok((extract_reply.clone(), Usage::default()))
        }),
    });

    let eng = Engine {
        store: Some(st.clone()),
        overlay: Some(ov.clone()),
        models: Models {
            consolidator: Some(consolidator),
            judge: None,
            planner: None,
        },
        config: Some(Config {
            mode: "layered".to_string(),
            batch_characters: 2000,
            max_batches: 16,
            link_candidates: 8,
            parallel: 1,
            ..Config::default()
        }),
        ..Engine::default()
    };

    let (_, fold_err) = eng.consolidate_outcome(
        &run_ctx,
        ConsolidateRequest {
            max_batches: 1,
            allow_conservative_on_link_outage: true,
            ..ConsolidateRequest::default()
        },
    );
    let fold_err: ConsolidateError = fold_err.expect("expected canceled error");
    assert!(fold_err.is_canceled(), "expected Canceled, got: {fold_err:?}");

    drop(eng);
    let _ = ov.close();
    let _ = st.close();

    let st2 = open_unified(dir.path(), false).expect("reopen unified");
    let ov2 = open_overlay_for_store(&st2, dir.path(), false).expect("reopen overlay");
    let (after, _) = ov2.load_timelines(Scope::default()).expect("load timelines");
    let raw_after = serde_json::to_string(&after.memory).unwrap();
    assert!(
        !raw_after.contains("1000 元"),
        "canceled fold leaked uncommitted 1000-yuan batch: {raw_after}"
    );
    assert!(!after.source_processed.contains_key(&r2_id));
    assert_eq!(st2.count_pending_link_backfills(Scope::default()), 0);
}

#[test]
fn test_backfill_marks_corrupt_payload_and_merges_valid_batch_on_unified_horizon_db() {
    let ctx = CallContext::background();
    let dir = TestDir::new();
    let st = Arc::new(open_unified(dir.path(), false).expect("open unified"));
    let ov = Arc::new(open_overlay_for_store(&st, dir.path(), false).expect("open overlay"));

    let mut seeded = empty_timeline_state();
    seeded.memory = TimelineMemory {
        threads: vec![
            Thread {
                id: "T1".to_string(),
                title: "杭州周末行程".to_string(),
                ..Thread::default()
            },
            Thread {
                id: "T2".to_string(),
                title: "杭州旅行预算调整".to_string(),
                ..Thread::default()
            },
        ],
        events: vec![
            Event {
                thread: "T1".to_string(),
                date: "2026/11/28".to_string(),
                text: "预算 1500 元".to_string(),
                records: vec!["r1".to_string()],
                ..Event::default()
            },
            Event {
                thread: "T2".to_string(),
                date: "2026/11/29".to_string(),
                text: "预算改成 1000 元".to_string(),
                records: vec!["r2".to_string()],
                ..Event::default()
            },
        ],
        ..TimelineMemory::default()
    };
    let batch_r2 = TimelineMemory {
        threads: vec![Thread {
            id: "T2".to_string(),
            title: "杭州旅行预算调整".to_string(),
            ..Thread::default()
        }],
        events: vec![Event {
            thread: "T2".to_string(),
            date: "2026/11/29".to_string(),
            text: "预算改成 1000 元".to_string(),
            records: vec!["r2".to_string()],
            ..Event::default()
        }],
        ..TimelineMemory::default()
    };
    ov.save_timelines_and_enqueue_backfills(
        Some(&st),
        Scope::default(),
        "",
        seeded,
        &[
            LinkBackfillRecord {
                extraction_key: "ext-valid-r2".to_string(),
                source_id: "src-hz".to_string(),
                records_json: r#"[{"id":"r2"}]"#.to_string(),
                batch_memory_json: marshal_batch_records_json(&batch_r2),
                status: "pending".to_string(),
                reason: "jev_conservative_fallback".to_string(),
                ..LinkBackfillRecord::default()
            },
            LinkBackfillRecord {
                extraction_key: "ext-corrupt-json".to_string(),
                source_id: "src-hz".to_string(),
                records_json: r#"[{"id":"r-bad"}]"#.to_string(),
                batch_memory_json: "{not-valid-json".to_string(),
                status: "pending".to_string(),
                reason: "jev_conservative_fallback".to_string(),
                ..LinkBackfillRecord::default()
            },
        ],
    )
    .expect("save_timelines_and_enqueue_backfills");

    let eng = Engine {
        store: Some(st.clone()),
        overlay: Some(ov.clone()),
        models: Models {
            judge: Some(Arc::new(StubLinkDecider::new())),
            ..Models::default()
        },
        config: Some(Config {
            link_candidates: 8,
            ..Config::default()
        }),
        ..Engine::default()
    };

    let res = eng
        .backfill_degraded_links(&ctx, &Scope::default())
        .expect("BackfillDegradedLinks");
    assert_eq!(res.verified, 1);
    assert_eq!(res.remaining, 0);

    let (wdb, _) = st.aux_db(false).expect("aux_db").expect("aux_db some");
    let (corrupt_status, corrupt_payload): (String, String) = wdb
        .lock()
        .query_row(
            "SELECT status, batch_memory_json FROM horizon_link_backfills WHERE extraction_key = 'ext-corrupt-json'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .expect("query corrupt row");
    assert_eq!(corrupt_status, "corrupt");
    assert_eq!(corrupt_payload, "{not-valid-json");

    let (merged, _) = ov.load_timelines(Scope::default()).expect("load merged");
    assert_eq!(merged.memory.threads.len(), 1);
}

// ---------------------------------------------------------------------------
// Additional Rust parity & runtime safety tests
// ---------------------------------------------------------------------------

#[test]
fn test_go_escape_json_html_and_bm25_parity() {
    let raw = r#"{"prompt":"<title> & <verbatim user quote>"}"#;
    assert_eq!(
        go_escape_json_html(raw),
        r#"{"prompt":"\u003ctitle\u003e \u0026 \u003cverbatim user quote\u003e"}"#
    );

    // Supplementary Han character (U+20000, UTF-16 surrogate pair D840 DC00)
    // + V8/Go Turkish İ ("i\u{0307}stanbul" -> ["i", "stanbul"])
    let toks = lexical_tokens("İstanbul 𠀀中");
    assert_eq!(&toks[..2], &["i", "stanbul"]);
    assert!(toks.iter().any(|t| t == "𠀀"));
    assert!(toks.iter().any(|t| t.starts_with('\x00')));

    // String tie-breaking in BM25Index ("10" < "2" lexicographically in Go/JS)
    let mut docs = vec!["other".to_string(); 12];
    docs[2] = "alpha".to_string();
    docs[10] = "alpha".to_string();
    let top = bm25_top(&docs, "alpha", 2);
    assert_eq!(top, vec![10, 2]);
}

#[tokio::test]
async fn test_lock_timelines_inside_tokio_runtime() {
    let eng = Engine::default();
    let ctx = CallContext::background();
    let guard = eng
        .lock_timelines(&ctx, &Scope::default())
        .expect("lock_timelines must never panic inside tokio runtime");
    drop(guard);
}

#[test]
fn test_audit_oracle_extraction_key_sha256_parity() {
    struct OracleCompleter;
    impl Completer for OracleCompleter {
        fn name(&self) -> Option<String> {
            Some("openai:gpt-4.1-mini".to_string())
        }
        fn complete(
            &self,
            _ctx: &CallContext,
            _system: &str,
            _prompt: &str,
        ) -> Result<(String, Usage), LlmError> {
            Ok((
                r#"{"events":[{"thread":"new: 杭州预算","date":"2026/11/29","text":"预算改成 1000 元","records":["r0"]}],"facts":[],"directives":[]}"#.to_string(),
                Usage::default(),
            ))
        }
    }

    struct DeferJudge;
    impl Decider for DeferJudge {
        fn decide(
            &self,
            ctx: &CallContext,
            state: &Value,
            questions: &HashMap<String, Question>,
        ) -> Result<(HashMap<String, f64>, Usage), LlmError> {
            let ordered: BTreeMap<String, Question> =
                questions.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
            self.decide_ordered(ctx, state, &ordered)
        }
        fn decide_ordered(
            &self,
            _ctx: &CallContext,
            _state: &Value,
            _questions: &BTreeMap<String, Question>,
        ) -> Result<(HashMap<String, f64>, Usage), LlmError> {
            Err(LlmError::model_unavailable(
                "deferred for oracle extraction key check",
            ))
        }
    }

    let run_case = |cfg: Config, positioned_doc: bool, content: &str| -> String {
        let dir = TestDir::new();
        let st = Arc::new(open_unified(dir.path(), false).expect("open_unified"));
        let ov = Arc::new(open_overlay_for_store(&st, dir.path(), false).expect("open_overlay"));
        let (kind, role, pos) = if positioned_doc {
            (
                "session".to_string(),
                "user".to_string(),
                Some(SessionPosition {
                    session: "sess-1".to_string(),
                    turn: "t1".to_string(),
                    ordinal: 1,
                }),
            )
        } else {
            (String::new(), String::new(), None)
        };
        st.register_source(
            Some(&ov),
            RegisterSourceRequest {
                spec: SourceSpec {
                    id: "src-1".to_string(),
                    name: "Source 1".to_string(),
                    kind,
                    format: "text".to_string(),
                    writes: "replace".to_string(),
                    consolidation: "background".to_string(),
                    ..SourceSpec::default()
                },
                ..RegisterSourceRequest::default()
            },
        )
        .expect("register_source");
        st.put_source_document(&mut PutSourceDocumentRequest {
            position: pos,
            source_id: "src-1".to_string(),
            id: "doc-1".to_string(),
            role,
            title: "Title <A> & B".to_string(),
            content: content.to_string(),
            event_at: "2026-10-14T14:31:37Z".to_string(),
            ..PutSourceDocumentRequest::default()
        })
        .expect("put_source_document");

        let mut initial = empty_timeline_state();
        initial.memory = TimelineMemory {
            threads: vec![Thread {
                id: "T1".to_string(),
                title: "杭州周末行程".to_string(),
                ..Thread::default()
            }],
            events: vec![Event {
                thread: "T1".to_string(),
                date: "2026/11/28".to_string(),
                text: "预算 1500 元".to_string(),
                records: vec!["seed-r1".to_string()],
                ..Event::default()
            }],
            ..TimelineMemory::default()
        };
        ov.save_timelines(Scope::default(), "", initial)
            .expect("seed timelines");

        let eng = Engine::new(
            Some(st.clone()),
            Some(ov),
            Models {
                consolidator: Some(Arc::new(OracleCompleter)),
                judge: Some(Arc::new(DeferJudge)),
                planner: None,
            },
            Some(cfg),
        );
        let (_, err) = eng.consolidate_outcome(
            &CallContext::background(),
            ConsolidateRequest {
                defer_links: true,
                ..ConsolidateRequest::default()
            },
        );
        assert!(err.expect("expected deferred").is_link_deferred());
        let (wdb, _) = st.aux_db(false).expect("aux_db").expect("aux_db some");
        let key: String = wdb
            .lock()
            .query_row("SELECT cache_key FROM horizon_extractions LIMIT 1", [], |r| {
                r.get(0)
            })
            .expect("read cache_key");
        key
    };

    let mut cfg1 = Config {
        mode: "layered".to_string(),
        ..Config::default()
    };
    cfg1.normalize().unwrap();

    let mut custom_roles = BTreeMap::new();
    custom_roles.insert("user".to_string(), READ_FULL.to_string());
    custom_roles.insert("tool".to_string(), READ_IGNORE.to_string());
    let mut cfg3 = Config {
        mode: "layered".to_string(),
        read: Some(RoleReading::new(READ_EXCERPT, 120, custom_roles)),
        ..Config::default()
    };
    cfg3.normalize().unwrap();

    assert_eq!(
        run_case(cfg1.clone(), false, "Primary DB port is 5432 in production."),
        "1ad7408d43a8a8ca56377a934c35e251ddb04e86542f8d9d0eb66165cb3fdc00"
    );
    assert_eq!(
        run_case(cfg1.clone(), true, "Hello world from positioned user turn."),
        "7dc20cf276ba1753818fb4eb493878181e249475b08982ba85266916e05ba7ca"
    );
    assert_eq!(
        run_case(cfg3, true, "Hello world with custom role reading."),
        "d340ddaa413a5943b1475db4ef6188afbc4e8bf65677bc49709ac766cf21d269"
    );
    assert_eq!(
        run_case(
            cfg1,
            false,
            "HTML <tag> & > \u{2028} line-sep \u{2029} para-sep \x08 bs \x0c ff \"q\" 𠀀 中文"
        ),
        "2e198551142db57cd5e625b9cf7f5e0b6242156f739b74b6138276b6ffb7d959"
    );

    // Ensure escaped literal `\\b`, `\b`, `\f`, `\"`, and U+2028/U+2029 match Go 1.24 json.Marshal
    let raw_literal = serde_json::to_string(&json!({"s": "path\\bin\\file\x08\x0c\"<>&\u{2028}\u{2029}"})).unwrap();
    assert_eq!(
        go_escape_json_html(&raw_literal),
        r#"{"s":"path\\bin\\file\b\f\"\u003c\u003e\u0026\u2028\u2029"}"#
    );
}

#[test]
fn test_go_json_null_slices_and_maps_in_backfill_and_durable_extraction() {
    let ctx = CallContext::background();
    let dir = TestDir::new();
    let st = Arc::new(open_unified(dir.path(), false).expect("open unified"));
    let ov = Arc::new(open_overlay_for_store(&st, dir.path(), false).expect("open overlay"));

    let mut seeded = empty_timeline_state();
    seeded.memory = TimelineMemory {
        threads: vec![
            Thread {
                id: "T1".to_string(),
                title: "杭州周末行程".to_string(),
                ..Thread::default()
            },
            Thread {
                id: "T2".to_string(),
                title: "杭州旅行预算调整".to_string(),
                ..Thread::default()
            },
        ],
        events: vec![
            Event {
                thread: "T1".to_string(),
                date: "2026/11/28".to_string(),
                text: "预算 1500 元".to_string(),
                records: vec!["r1".to_string()],
                ..Event::default()
            },
            Event {
                thread: "T2".to_string(),
                date: "2026/11/29".to_string(),
                text: "预算改成 1000 元".to_string(),
                records: vec!["r2".to_string()],
                ..Event::default()
            },
        ],
        ..TimelineMemory::default()
    };

    // Exact Go json.Marshal output when Facts, FactOrder, Directives, and Entities are nil
    let go_null_batch_json = r#"{"threads":[{"id":"T2","title":"杭州旅行预算调整"}],"events":[{"thread":"T2","date":"2026/11/29","text":"预算改成 1000 元","records":["r2"],"entities":null}],"facts":null,"factOrder":null,"directives":null}"#;
    ov.save_timelines_and_enqueue_backfills(
        Some(&st),
        Scope::default(),
        "",
        seeded,
        &[LinkBackfillRecord {
            extraction_key: "ext-go-nil-fields".to_string(),
            source_id: "src-hz".to_string(),
            records_json: r#"[{"id":"r2"}]"#.to_string(),
            batch_memory_json: go_null_batch_json.to_string(),
            status: "pending".to_string(),
            reason: "jev_conservative_fallback".to_string(),
            ..LinkBackfillRecord::default()
        }],
    )
    .expect("enqueue go-style null backfill");

    let eng = Engine {
        store: Some(st.clone()),
        overlay: Some(ov.clone()),
        models: Models {
            judge: Some(Arc::new(StubLinkDecider::new())),
            ..Models::default()
        },
        config: Some(Config {
            link_candidates: 8,
            ..Config::default()
        }),
        ..Engine::default()
    };
    let res = eng
        .backfill_degraded_links(&ctx, &Scope::default())
        .expect("backfill go null batch");
    assert_eq!(res.verified, 1);
    assert_eq!(res.remaining, 0);
    let (merged, _) = ov.load_timelines(Scope::default()).expect("load merged");
    assert_eq!(merged.memory.threads.len(), 1);
}

#[test]
fn test_consolidate_reset_recovers_from_corrupt_timelines_row() {
    let ctx = CallContext::background();
    let dir = TestDir::new();
    let st = Arc::new(open_unified(dir.path(), false).expect("open unified"));
    let ov = Arc::new(open_overlay_for_store(&st, dir.path(), false).expect("open overlay"));

    ov.save_timelines(Scope::default(), "", empty_timeline_state())
        .expect("seed timelines");

    // Corrupt payload on disk so load_timelines fails digest/JSON verification
    let (wdb, _) = st.aux_db(false).expect("aux_db").expect("aux_db some");
    wdb.lock()
        .execute("UPDATE timelines SET payload = '{corrupt'", [])
        .expect("corrupt timelines row");

    let mut cfg = Config {
        mode: "layered".to_string(),
        ..Config::default()
    };
    cfg.normalize().unwrap();
    let eng = Engine::new(
        Some(st),
        Some(ov.clone()),
        Models {
            consolidator: Some(Arc::new(FakeCompleter {
                func: Box::new(|_, _| {
                    Ok((
                        r#"{"events":[],"facts":[],"directives":[]}"#.to_string(),
                        Usage::default(),
                    ))
                }),
            })),
            judge: Some(Arc::new(StubLinkDecider::new())),
            planner: None,
        },
        Some(cfg),
    );

    assert!(
        eng.consolidate(&ctx, ConsolidateRequest::default()).is_err(),
        "expected non-reset consolidate to fail on corrupt timeline"
    );

    eng.consolidate(
        &ctx,
        ConsolidateRequest {
            reset: true,
            ..ConsolidateRequest::default()
        },
    )
    .expect("reset: true must recover from corrupt timeline");

    let (recovered, tok) = ov
        .load_timelines(Scope::default())
        .expect("recovered timelines must load cleanly");
    assert!(!tok.is_empty());
    assert_eq!(recovered.mode, "layered");
}

#[test]
fn test_fold_dropping_go_duration_string_and_canonical_date_signs() {
    assert_eq!(canonical_date_prefix("+026-02-01"), "");
    assert_eq!(canonical_date_prefix("-026-02-01"), "");
    assert_eq!(canonical_date_prefix("2026-02-01"), "2026-02-01");

    assert_eq!(format_go_rounded_seconds_from_ms(0), "0s");
    assert_eq!(format_go_rounded_seconds_from_ms(499), "0s");
    assert_eq!(format_go_rounded_seconds_from_ms(500), "1s");
    assert_eq!(format_go_rounded_seconds_from_ms(45_000), "45s");
    assert_eq!(format_go_rounded_seconds_from_ms(600_000), "10m0s");
    assert_eq!(format_go_rounded_seconds_from_ms(3_723_499), "1h2m3s");
    assert_eq!(format_go_rounded_seconds_from_ms(3_723_500), "1h2m4s");

    let eng = Engine::default();
    let fixed_now = std::time::UNIX_EPOCH + std::time::Duration::from_millis(1_600_000);
    eng.set_clock(Arc::new(move || fixed_now));
    let mut state = empty_timeline_state();
    state.model_errors = 3;
    state.first_model_error = 1_000_000; // 600,000 ms = 10m0s earlier
    let mut res = ConsolidateResult::default();
    let job = FoldJob::new(false, false);
    let spec = FoldSpec {
        system: String::new(),
        prompt: Arc::new(|_, b| batch_section("h", b)),
        entities: false,
        untitled: String::new(),
    };
    let failing_model = FakeCompleter {
        func: Box::new(|_, _| Err(LlmError::plain("502 upstream"))),
    };
    eng.fold_dropping(
        &CallContext::background(),
        &job,
        &failing_model,
        &spec,
        &mut state,
        &[PendingRecord {
            id: "r1".to_string(),
            text: "hello".to_string(),
            ..PendingRecord::default()
        }],
        &mut res,
    )
    .expect("fold_dropping drops after 3 errors over 10m0s");
    assert_eq!(res.drops.len(), 1);
    assert!(
        res.drops[0]
            .reason
            .contains("model error after 3 failed jobs over 10m0s:"),
        "unexpected drop reason: {}",
        res.drops[0].reason
    );
}

#[test]
fn test_in_memory_extraction_cache_survives_early_abort_with_parallel_1() {
    let ctx = CallContext::background();
    let eng = Engine {
        config: Some(Config::default()),
        ..Engine::default()
    };
    let b0 = vec![PendingRecord {
        id: "b0".to_string(),
        text: "first batch".to_string(),
        ..PendingRecord::default()
    }];
    let b1 = vec![PendingRecord {
        id: "b1".to_string(),
        text: "second cached batch".to_string(),
        ..PendingRecord::default()
    }];
    let ok_model: Arc<dyn Completer> = Arc::new(FakeCompleter {
        func: Box::new(|_, _| {
            Ok((
                r#"{"events":[{"thread":"new: cached","text":"ok","records":["r0"]}],"facts":[],"directives":[]}"#.to_string(),
                Usage::default(),
            ))
        }),
    });
    let state = empty_timeline_state();
    let job = Arc::new(FoldJob::new(false, false));

    // Populate in-memory extraction cache for b1
    let (seed_run, _) = eng.extract_batches(&ctx, &job, ok_model, &state, &[b1.clone()], 1);
    assert!(seed_run.wait(0).err.is_none());
    seed_run.stop();
    assert_eq!(eng.kept_extractions_count(), 1);

    // Run [b0, b1] with parallel=1 where b0 fails with BudgetCap (aborts before b1 starts)
    let abort_model: Arc<dyn Completer> = Arc::new(FakeCompleter {
        func: Box::new(|_, _| Err(LlmError::budget_cap())),
    });
    let (abort_run, _) =
        eng.extract_batches(&ctx, &job, abort_model, &state, &[b0, b1], 1);
    assert!(abort_run.wait(0).err.as_ref().unwrap().is_budget_cap());
    abort_run.stop();

    assert_eq!(
        eng.kept_extractions_count(),
        1,
        "b1 must remain in ExtractionCache when worker halts on b0"
    );
}

#[test]
fn test_bm25_inverted_index_differential_parity_n_1_10_100() {
    fn reference_bm25_top(docs: &[String], query: &str, k: usize) -> Vec<usize> {
        if docs.is_empty() || k == 0 {
            return Vec::new();
        }
        let tokenized: Vec<Vec<String>> = docs.iter().map(|d| crate::fold::lexical_tokens(d)).collect();
        let mut df: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        let mut total = 0usize;
        for doc in &tokenized {
            total += doc.len();
            let mut seen = std::collections::HashSet::new();
            for tok in doc {
                if seen.insert(tok.clone()) {
                    *df.entry(tok.clone()).or_insert(0) += 1;
                }
            }
        }
        let avg = (total as f64) / ((docs.len().max(1)) as f64);
        let avg = if avg <= 0.0 { 1.0 } else { avg };

        let q_raw = crate::fold::lexical_tokens(query);
        let mut q_seen = std::collections::HashSet::new();
        let mut q_toks = Vec::new();
        for tok in q_raw {
            if q_seen.insert(tok.clone()) {
                q_toks.push(tok);
            }
        }
        if q_toks.is_empty() {
            return Vec::new();
        }
        let n_docs = docs.len() as f64;
        let mut hits: Vec<(usize, f64)> = Vec::new();
        for (idx, doc) in tokenized.iter().enumerate() {
            if doc.is_empty() {
                continue;
            }
            let mut counts: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
            for t in doc {
                *counts.entry(t.as_str()).or_insert(0) += 1;
            }
            let doc_len = doc.len() as f64;
            let mut score = 0.0f64;
            for tok in &q_toks {
                let tf = *counts.get(tok.as_str()).unwrap_or(&0);
                if tf == 0 {
                    continue;
                }
                let doc_freq = *df.get(tok.as_str()).unwrap_or(&0) as f64;
                let idf = horizon_store::js_log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5));
                let tf_f = tf as f64;
                score += idf * (tf_f * 2.2) / (tf_f + 1.2 * (0.25 + 0.75 * doc_len / avg));
            }
            if score > 0.0 {
                hits.push((idx, score));
            }
        }
        hits.sort_by(|a, b| {
            if a.1 != b.1 {
                b.1.total_cmp(&a.1)
            } else {
                a.0.to_string().cmp(&b.0.to_string())
            }
        });
        hits.truncate(k);
        hits.into_iter().map(|(i, _)| i).collect()
    }

    for n in [1usize, 10, 100, 120] {
        let mut docs = Vec::with_capacity(n);
        for i in 0..n {
            // Craft multi-digit index ties (e.g. 1, 2, 10, 11, 20, 100) + CJK + mixed lengths
            let bucket = match i {
                1 | 2 | 10 | 11 | 20 | 100 => "shared tiebreaker token 记忆检索",
                _ if i % 7 == 0 => "alpha beta gamma horizon sqlite wal",
                _ if i % 3 == 0 => "beta delta consolidation 线程归并 alpha",
                _ => "epsilon zeta unrelated filler document words",
            };
            docs.push(bucket.to_string());
        }
        let idx = crate::fold::BM25Index::new(&docs);
        for query in [
            "",
            "   ",
            "shared tiebreaker 记忆检索",
            "gamma alpha beta alpha",
            "线程归并 sqlite missing_token",
            "nonexistent_xyz",
        ] {
            for k in [0usize, 1, 3, 8, 50, 150] {
                let expected = reference_bm25_top(&docs, query, k);
                let got_idx = idx.top(query, k);
                let got_oneshot = crate::fold::bm25_top(&docs, query, k);
                assert_eq!(got_idx, expected, "BM25Index mismatch for n={n}, q={query:?}, k={k}");
                assert_eq!(got_oneshot, expected, "bm25_top mismatch for n={n}, q={query:?}, k={k}");
            }
        }
    }
}

#[test]
fn test_apply_maintenance_in_place_rollback_preserves_timeline_memory() {
    let mut state = empty_timeline_state();
    let tid = state.memory.allocate_thread_id();
    state.memory.threads.push(horizon_store::Thread {
        id: tid.clone(),
        title: "Existing thread".to_string(),
        origin_record: "src:r0".to_string(),
    });
    state.memory.events.push(horizon_store::Event {
        thread: tid.clone(),
        date: "2026-03-01".to_string(),
        text: "Initial event".to_string(),
        records: vec!["src:r0".to_string()],
        ..Default::default()
    });
    state.memory.fact_order.push("user.lang".to_string());
    state.memory.facts.insert(
        "user.lang".to_string(),
        vec![horizon_store::FactValue {
            value: "Rust".to_string(),
            date: "2026-03-01".to_string(),
            thread: tid.clone(),
            records: vec!["src:r0".to_string()],
            ..Default::default()
        }],
    );

    let raw_doc = "hello world maintenance witness";
    let sha = horizon_safety::sha256_hex(raw_doc);
    let doc_identity = horizon_store::source_document_identity("src", "doc-1");
    let pending = vec![PendingRecord {
        id: format!("{doc_identity}#p1"),
        source_id: "src".to_string(),
        event_at: "2026-03-02T00:00:00Z".to_string(),
        text: format!("user: {raw_doc}"),
        span: Some(horizon_store::MessageSpan {
            position: horizon_store::SessionPosition {
                session: "s1".to_string(),
                turn: "t1".to_string(),
                ordinal: 1,
            },
            message: doc_identity,
            sha256: sha.clone(),
            role: "user".to_string(),
            start: 0,
            end: raw_doc.len(),
            part: 1,
            parts: 1,
        }),
        ..PendingRecord::default()
    }];
    state.pending = pending.clone();
    let snapshot_before = state.clone();

    // Multi-change plan where changes 0..3 mutate threads/events/facts/directives, and change 4 fails
    let bad_plan = crate::maintenance::Maintenance {
        evidence: vec![crate::maintenance::Witness {
            source: "src".to_string(),
            document: "doc-1".to_string(),
            hash: sha,
            start: 0,
            end: raw_doc.len() as isize,
        }],
        changes: vec![
            crate::maintenance::Change {
                kind: "event".to_string(),
                thread: "new:alpha".to_string(),
                title: "New thread".to_string(),
                text: "Added event on new thread".to_string(),
                evidence: vec![0],
                ..Default::default()
            },
            crate::maintenance::Change {
                kind: "fact".to_string(),
                key: "user.lang".to_string(),
                text: "Rust 2024".to_string(),
                thread: tid,
                evidence: vec![0],
                ..Default::default()
            },
            crate::maintenance::Change {
                kind: "fact".to_string(),
                key: "user.editor".to_string(),
                text: "Neovim".to_string(),
                thread: "new:alpha".to_string(),
                evidence: vec![0],
                ..Default::default()
            },
            crate::maintenance::Change {
                kind: "directive".to_string(),
                text: "hello world".to_string(),
                evidence: vec![0],
                ..Default::default()
            },
            crate::maintenance::Change {
                kind: "event".to_string(),
                thread: "T999_NONEXISTENT".to_string(),
                text: "Fails mid-plan".to_string(),
                evidence: vec![0],
                ..Default::default()
            },
        ],
    };

    let err = crate::maintenance::apply_maintenance(&mut state, &pending, &bad_plan);
    assert!(err.is_err(), "expected invalid thread T999_NONEXISTENT to fail");
    assert_eq!(state.memory, snapshot_before.memory);
    assert_eq!(state.pending.len(), snapshot_before.pending.len());
}
