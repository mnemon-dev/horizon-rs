use crate::order::record_time;
use crate::plan::last_message;
use crate::{
    evidence_text_units, open_reader, open_with_models, with_read_trace, CallContext, Config,
    Message, ReadPolicy, ReadRequest, ReadTrace, RetrieveError, SafetyConfig, ViewConfig,
    SEARCH_MODE_GROUNDED, STRATEGY_SIMPLE,
};
use horizon_consolidate::{
    Change as MaintainChange, Config as ConsolidateConfig, ConsolidateRequest, Maintenance,
    RoleReading, Witness as MaintainWitness, MODE_LAYERED,
};
use horizon_llm::{Completer, Decider, LlmError, ModelConfig, Models, Question};
use horizon_safety::{sha256_hex, Usage};
use horizon_store::{
    open, write, EmbeddingConfig, Evidence, IndexPolicy, PutSourceDocumentRequest, Reference,
    RegisterSourceRequest, Scope, SessionPosition, SourceSpec, WriteRequest,
};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

struct TestDir {
    path: PathBuf,
}

impl TestDir {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("hz-retrieve-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn str_path(&self) -> &str {
        self.path.to_str().expect("utf8 path")
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

struct StubPlanner {
    func: Box<dyn Fn(&str, &str) -> String + Send + Sync>,
}

impl Completer for StubPlanner {
    fn complete(
        &self,
        _ctx: &CallContext,
        system: &str,
        prompt: &str,
    ) -> Result<(String, Usage), LlmError> {
        Ok((
            (self.func)(system, prompt),
            Usage {
                input_tokens: 10,
                output_tokens: 5,
                ..Usage::default()
            },
        ))
    }
}

struct StubJudge {
    func: Box<dyn Fn(&Value, &BTreeMap<String, Question>) -> HashMap<String, f64> + Send + Sync>,
}

impl Decider for StubJudge {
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
        Ok((
            (self.func)(state, questions),
            Usage {
                input_tokens: 8,
                output_tokens: 2,
                ..Usage::default()
            },
        ))
    }
}

#[test]
fn test_retrieve_rejects_retired_modes_and_runs_small_and_grounded_paths() {
    let dir = TestDir::new();
    let st = Arc::new(open(dir.path().join("records.db"), false).expect("open store"));
    let ctx = CallContext::background();

    let models = Models {
        planner: Some(Arc::new(StubPlanner {
            func: Box::new(|system, _prompt| {
                if system.contains(r#"Return JSON {"needs""#) {
                    r#"{"needs":[{"text":"release schedule","all":false,"queries":["release monday"],"anchors":["a0"]}]}"#.to_string()
                } else {
                    r#"{"events":[{"thread":"new: Release","date":"2026/03/01","text":"Release moved to Monday.","entities":["Release"],"records":["r0"]}],"facts":[],"directives":[]}"#.to_string()
                }
            }),
        })),
        judge: Some(Arc::new(StubJudge {
            func: Box::new(|_, questions| {
                let mut out = HashMap::with_capacity(questions.len());
                for k in questions.keys() {
                    if k.starts_with('s') {
                        out.insert(k.clone(), 0.05);
                    } else {
                        out.insert(k.clone(), 0.9);
                    }
                }
                out
            }),
        })),
        consolidator: None,
    };

    // Reject retired "memory-agent/v1" (strategy: "") and retired searchModes.
    assert!(
        open_with_models(
            st.clone(),
            dir.str_path(),
            Config {
                version: 1,
                strategy: String::new(),
                ..Config::default()
            },
            false,
            models.clone(),
        )
        .is_err(),
        "expected empty strategy to be rejected"
    );

    assert!(
        open_with_models(
            st.clone(),
            dir.str_path(),
            Config {
                version: 1,
                strategy: STRATEGY_SIMPLE.to_string(),
                view: Some(ViewConfig {
                    search_mode: "structured".to_string(),
                    compact: true,
                    max_candidates: 24,
                    ..ViewConfig::default()
                }),
                ..Config::default()
            },
            false,
            models.clone(),
        )
        .is_err(),
        "expected retired searchMode \"structured\" to be rejected"
    );

    let agent = open_with_models(
        st.clone(),
        dir.str_path(),
        Config {
            version: 1,
            strategy: STRATEGY_SIMPLE.to_string(),
            consolidation: Some(ConsolidateConfig {
                mode: MODE_LAYERED.to_string(),
                batch_characters: 100,
                max_batches: 4,
                ..ConsolidateConfig::default()
            }),
            view: Some(ViewConfig {
                search_mode: SEARCH_MODE_GROUNDED.to_string(),
                max_items: 8,
                max_characters: 4000,
                max_candidates: 24,
                compact: true,
                route_before_pack: true,
                ..ViewConfig::default()
            }),
            ..Config::default()
        },
        false,
        models,
    )
    .expect("open_with_models");

    // Small source fast-path -> stop_reason == "source-complete" with 0 planner_calls.
    agent
        .register_source(RegisterSourceRequest {
            spec: SourceSpec {
                id: "notes".to_string(),
                writes: "replace".to_string(),
                consolidation: "background".to_string(),
                ..SourceSpec::default()
            },
            ..RegisterSourceRequest::default()
        })
        .expect("register_source");

    agent
        .put_source_document(PutSourceDocumentRequest {
            source_id: "notes".to_string(),
            id: "doc-1".to_string(),
            content: "Release moved to Monday after QA signoff.".to_string(),
            ..PutSourceDocumentRequest::default()
        })
        .expect("put_source_document");

    let small_view = agent
        .read(
            &ctx,
            ReadRequest {
                question: "When is release?".to_string(),
                scope: Scope {
                    source_ids: vec!["notes".to_string()],
                    ..Scope::default()
                },
                ..ReadRequest::default()
            },
        )
        .expect("small source read");
    assert_eq!(small_view.stop_reason, "source-complete");
    assert_eq!(small_view.stats.planner_calls, 0);
    assert_eq!(small_view.records.len(), 1);

    // Unscoped read uses grounded JointPlan -> SourceFlow -> JEV -> RouteBeforePack.
    write(
        &st,
        WriteRequest {
            id: "conv-1".to_string(),
            text: format!("{}Release moved to Monday.", "Discussion context. ".repeat(6)),
            ..WriteRequest::default()
        },
    )
    .expect("store::write");

    agent
        .consolidate(&ctx, ConsolidateRequest::default())
        .expect("consolidate");

    let trace = Arc::new(ReadTrace::default());
    let traced_ctx = with_read_trace(&ctx, trace.clone());
    let grounded_view = agent
        .read(
            &traced_ctx,
            ReadRequest {
                question: "When is release?".to_string(),
                recent: vec![Message {
                    role: "user".to_string(),
                    text: "Checking the spring schedule.".to_string(),
                }],
                ..ReadRequest::default()
            },
        )
        .expect("grounded read");
    assert_eq!(grounded_view.stats.planner_calls, 1);
    assert!(!grounded_view.records.is_empty());
    assert!(!grounded_view.index.is_empty());
    assert!(grounded_view.policy.starts_with("memory-agent/simple/"));
    assert!(!trace.snapshot().stages.is_empty());

    agent.close().expect("agent close");
}

#[test]
fn test_allow_model_free_zero_llm_and_manual_maintain_without_llm() {
    let dir = TestDir::new();
    let st = Arc::new(open(dir.path().join("records.db"), false).expect("open store"));
    let ctx = CallContext::background();

    let mut cfg = Config {
        version: 1,
        strategy: STRATEGY_SIMPLE.to_string(),
        mode: "full".to_string(),
        allow_model_free: true,
        consolidation: Some(ConsolidateConfig {
            mode: MODE_LAYERED.to_string(),
            ..ConsolidateConfig::default()
        }),
        ..Config::default()
    };
    cfg.apply_mode_defaults();

    let agent = open_with_models(st, dir.str_path(), cfg, false, Models::default())
        .expect("open_with_models zero-LLM");
    assert!(!agent.has_models());
    assert!(agent.policy().starts_with("memory-agent/simple/"));

    // Unmanaged read & consolidate return ErrNoModelConfigured so workspace falls back to lexical search / 400
    let read_err = agent
        .read(
            &ctx,
            ReadRequest {
                question: "port?".to_string(),
                ..ReadRequest::default()
            },
        )
        .expect_err("expected NoModelConfigured on read");
    assert!(matches!(read_err, RetrieveError::NoModelConfigured));
    assert!(read_err.is_no_model_configured());

    let cons_err = agent
        .consolidate(&ctx, ConsolidateRequest::default())
        .expect_err("expected NoModelConfigured on unmanaged consolidate");
    assert!(cons_err.is_no_model_configured());

    // Manual /v1/maintain (`managed: Some(...)`) executes 100% model-free on positioned session documents!
    agent
        .register_source(RegisterSourceRequest {
            spec: SourceSpec {
                id: "runbook".to_string(),
                kind: "session".to_string(),
                writes: "replace".to_string(),
                consolidation: "manual".to_string(),
                ..SourceSpec::default()
            },
            ..RegisterSourceRequest::default()
        })
        .expect("register runbook");
    let content = "Primary PostgreSQL listens on 5432.";
    let content_hash = sha256_hex(content);
    agent
        .put_source_document(PutSourceDocumentRequest {
            source_id: "runbook".to_string(),
            id: "pg".to_string(),
            role: "user".to_string(),
            position: Some(SessionPosition {
                session: "runbook".to_string(),
                turn: "t1".to_string(),
                ordinal: 1,
            }),
            content: content.to_string(),
            event_at: "2026-12-01T00:00:00Z".to_string(),
            ..PutSourceDocumentRequest::default()
        })
        .expect("put pg");
    agent
        .request_source_consolidation("runbook", "")
        .expect("request manual source consolidation");

    let maintain_res = agent
        .consolidate(
            &ctx,
            ConsolidateRequest {
                target_source_ids: vec!["runbook".to_string()],
                managed: Some(Maintenance {
                    evidence: vec![MaintainWitness {
                        source: "runbook".to_string(),
                        document: "pg".to_string(),
                        hash: content_hash,
                        start: 0,
                        end: content.len() as isize,
                    }],
                    changes: vec![
                        MaintainChange {
                            kind: "event".to_string(),
                            thread: "new:pg".to_string(),
                            title: "PostgreSQL Port".to_string(),
                            text: "Primary PostgreSQL listens on 5432.".to_string(),
                            evidence: vec![0],
                            ..MaintainChange::default()
                        },
                        MaintainChange {
                            kind: "fact".to_string(),
                            thread: "new:pg".to_string(),
                            key: "postgres · port".to_string(),
                            text: "5432".to_string(),
                            evidence: vec![0],
                            ..MaintainChange::default()
                        },
                    ],
                }),
                ..ConsolidateRequest::default()
            },
        )
        .expect("model-free /v1/maintain");
    assert_eq!(maintain_res.folded, 1);
    assert_eq!(
        maintain_res.managed_threads.get("new:pg").map(|s| s.as_str()),
        Some("T1")
    );

    let (consolidated, ok) = agent
        .consolidated(&ctx, &Scope::default(), 10)
        .expect("consolidated");
    assert!(ok);
    assert_eq!(consolidated.threads.len(), 1);
    assert_eq!(consolidated.facts.len(), 1);
    assert_eq!(consolidated.facts[0].values[0].value, "5432");

    agent.close().expect("close");
}

#[test]
fn test_maintain_beyond_fold_budget_and_half_queued_pending_recovery() {
    let dir = TestDir::new();
    let st = Arc::new(open(dir.path().join("records.db"), false).expect("open store"));
    let ctx = CallContext::background();

    let mut cfg = Config {
        version: 1,
        strategy: STRATEGY_SIMPLE.to_string(),
        mode: "full".to_string(),
        allow_model_free: true,
        consolidation: Some(ConsolidateConfig {
            mode: MODE_LAYERED.to_string(),
            ..ConsolidateConfig::default()
        }),
        ..Config::default()
    };
    cfg.apply_mode_defaults();

    let agent = open_with_models(Arc::clone(&st), dir.str_path(), cfg, false, Models::default())
        .expect("open_with_models zero-LLM");

    agent
        .register_source(RegisterSourceRequest {
            spec: SourceSpec {
                id: "session-long".to_string(),
                kind: "session".to_string(),
                writes: "append".to_string(),
                consolidation: "manual".to_string(),
                ..SourceSpec::default()
            },
            ..RegisterSourceRequest::default()
        })
        .expect("register_source");

    for idx in 0..36usize {
        let mut text = String::new();
        for line in 0..10usize {
            text.push_str(&format!(
                "turn {idx} line {line}: {} end.\n",
                "x".repeat(480)
            ));
        }
        agent
            .put_source_document(PutSourceDocumentRequest {
                source_id: "session-long".to_string(),
                id: format!("msg-{idx:03}"),
                role: "assistant".to_string(),
                content: text,
                event_at: "2026-12-21T10:00:00Z".to_string(),
                position: Some(SessionPosition {
                    session: "sess-1".to_string(),
                    turn: format!("t-{idx:03}"),
                    ordinal: (idx + 1) as i32,
                }),
                ..PutSourceDocumentRequest::default()
            })
            .expect("put backlog doc");
    }

    let mut tail_content = String::new();
    for line in 0..24usize {
        tail_content.push_str(&format!(
            "tail segment {line}: {} verified.\n",
            "y".repeat(520)
        ));
    }
    let tail_hash = sha256_hex(&tail_content);
    agent
        .put_source_document(PutSourceDocumentRequest {
            source_id: "session-long".to_string(),
            id: "msg-tail".to_string(),
            role: "assistant".to_string(),
            content: tail_content.clone(),
            event_at: "2026-12-21T11:00:00Z".to_string(),
            position: Some(SessionPosition {
                session: "sess-1".to_string(),
                turn: "t-tail".to_string(),
                ordinal: 100,
            }),
            ..PutSourceDocumentRequest::default()
        })
        .expect("put tail doc");

    agent
        .request_source_consolidation("session-long", "")
        .expect("request consolidation");

    let res1 = agent
        .consolidate(
            &ctx,
            ConsolidateRequest {
                target_source_ids: vec!["session-long".to_string()],
                managed: Some(Maintenance {
                    evidence: vec![MaintainWitness {
                        source: "session-long".to_string(),
                        document: "msg-tail".to_string(),
                        hash: tail_hash,
                        start: 0,
                        end: tail_content.len() as isize,
                    }],
                    changes: vec![MaintainChange {
                        kind: "event".to_string(),
                        thread: "new:tail".to_string(),
                        title: "Tail Session Finding".to_string(),
                        text: "Verified tail evidence beyond 160k unconsolidated backlog.".to_string(),
                        evidence: vec![0],
                        ..MaintainChange::default()
                    }],
                }),
                ..ConsolidateRequest::default()
            },
        )
        .expect("maintain beyond 160k backlog");
    assert_eq!(res1.folded, 1);
    assert_eq!(
        res1.managed_threads.get("new:tail").map(String::as_str),
        Some("T1")
    );

    let overlay = agent.overlay().expect("overlay");
    let (state_after_1, _) = overlay
        .load_timelines(Scope::default())
        .expect("load timelines");
    assert!(
        state_after_1.pending.is_empty(),
        "targeted maintain must not bloat state.pending with unrelated backlog records, got {}",
        state_after_1.pending.len()
    );

    let mut split_content = String::new();
    for line in 0..20usize {
        split_content.push_str(&format!(
            "split segment {line}: {} detail.\n",
            "z".repeat(520)
        ));
    }
    let split_hash = sha256_hex(&split_content);
    let split_doc = agent
        .put_source_document(PutSourceDocumentRequest {
            source_id: "session-long".to_string(),
            id: "msg-split".to_string(),
            role: "assistant".to_string(),
            content: split_content.clone(),
            event_at: "2026-12-21T12:00:00Z".to_string(),
            position: Some(SessionPosition {
                session: "sess-1".to_string(),
                turn: "t-split".to_string(),
                ordinal: 101,
            }),
            ..PutSourceDocumentRequest::default()
        })
        .expect("put split doc");
    assert!(
        split_doc.records.len() >= 4,
        "expected multi-chunk doc, got {}",
        split_doc.records.len()
    );

    let (mut pre_state, tok) = overlay
        .load_timelines(Scope::default())
        .expect("load timelines for half-queued simulation");
    let (_, heads) = st.heads("", Scope::default()).expect("store heads");
    let first_chunk_id = split_doc.records[0].id.clone();
    let first_head = heads
        .iter()
        .find(|h| h.id == first_chunk_id)
        .expect("first chunk head");
    let snap = st
        .get(horizon_store::GetRequest {
            revision: String::new(),
            ids: Some(vec![first_chunk_id.clone()]),
        })
        .expect("get first chunk");
    let first_val: horizon_store::RecordValue =
        serde_json::from_str(&snap.records[0]).expect("parse first chunk");
    let first_start = first_val
        .data
        .get("start")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let first_end = first_val
        .data
        .get("end")
        .and_then(|v| v.as_u64())
        .unwrap() as usize;
    pre_state.pending.push(horizon_store::PendingRecord {
        id: first_chunk_id,
        source_id: "session-long".to_string(),
        version: first_head.version,
        checkpoint: *pre_state
            .source_checkpoints
            .get("session-long")
            .unwrap_or(&0),
        event_at: "2026-12-21T12:00:00Z".to_string(),
        explicit_event_at: true,
        text: format!("assistant: {}", first_val.content),
        span: Some(horizon_store::MessageSpan {
            position: SessionPosition {
                session: "sess-1".to_string(),
                turn: "t-split".to_string(),
                ordinal: 101,
            },
            message: horizon_store::source_document_identity("session-long", "msg-split"),
            sha256: split_hash.clone(),
            role: "assistant".to_string(),
            start: first_start,
            end: first_end,
            part: 1,
            parts: split_doc.records.len(),
        }),
        ..horizon_store::PendingRecord::default()
    });
    overlay
        .save_timelines(Scope::default(), &tok, pre_state)
        .expect("seed half-queued pending");

    agent
        .request_source_consolidation("session-long", "")
        .expect("request consolidation 2");
    let res2 = agent
        .consolidate(
            &ctx,
            ConsolidateRequest {
                target_source_ids: vec!["session-long".to_string()],
                managed: Some(Maintenance {
                    evidence: vec![MaintainWitness {
                        source: "session-long".to_string(),
                        document: "msg-split".to_string(),
                        hash: split_hash,
                        start: 0,
                        end: split_content.len() as isize,
                    }],
                    changes: vec![MaintainChange {
                        kind: "event".to_string(),
                        thread: "T1".to_string(),
                        title: "Tail Session Finding".to_string(),
                        text: "Stitched half-queued pending chunk with remaining store chunks."
                            .to_string(),
                        evidence: vec![0],
                        ..MaintainChange::default()
                    }],
                }),
                ..ConsolidateRequest::default()
            },
        )
        .expect("maintain half-queued document");
    assert_eq!(res2.folded, 1);
    assert_eq!(res2.managed_threads.get("T1").map(String::as_str), Some("T1"));
    let (state_after_2, _) = overlay
        .load_timelines(Scope::default())
        .expect("load timelines after stitch");
    assert!(
        state_after_2.pending.is_empty(),
        "consumed half-queued chunk must be cleared from pending"
    );

    agent.close().expect("close");
}

#[test]
fn test_evidence_text_units_and_time_order() {
    assert_eq!(evidence_text_units("hello", false), 5);
    assert_eq!(evidence_text_units("hello", true), 7);

    let dir = TestDir::new();
    let st = Arc::new(open(dir.path().join("records.db"), false).expect("open store"));
    let agent = open_with_models(
        st.clone(),
        dir.str_path(),
        Config {
            version: 1,
            strategy: STRATEGY_SIMPLE.to_string(),
            allow_model_free: true,
            view: Some(ViewConfig {
                order: "time".to_string(),
                ..ViewConfig::default()
            }),
            ..Config::default()
        },
        false,
        Models::default(),
    )
    .expect("open agent");

    let rev = st.current_revision().expect("current_revision");
    let records = vec![
        Evidence {
            reference: Reference {
                id: "b".to_string(),
                hash: String::new(),
            },
            date: "2026-05-02".to_string(),
            text: "second".to_string(),
            ..Evidence::default()
        },
        Evidence {
            reference: Reference {
                id: "a".to_string(),
                hash: String::new(),
            },
            date: "2026-05-01T12:00:00Z".to_string(),
            text: "first".to_string(),
            ..Evidence::default()
        },
    ];
    let ordered = agent
        .order_records(&rev, &records)
        .expect("order_records");
    assert_eq!(ordered[0].reference.id, "a");
    assert_eq!(ordered[1].reference.id, "b");
}

#[test]
fn test_non_grounded_multi_round_loop_trace_file_and_open_reader() {
    let dir = TestDir::new();
    let trace_dir = TestDir::new();
    let st = Arc::new(open(dir.path().join("records.db"), false).expect("open store"));
    let ctx = CallContext::background();

    write(
        &st,
        WriteRequest {
            id: "rec-alpha".to_string(),
            text: "Cluster alpha-01 uses Redis sentinel on port 26379.".to_string(),
            ..WriteRequest::default()
        },
    )
    .expect("write alpha");
    write(
        &st,
        WriteRequest {
            id: "rec-beta".to_string(),
            text: "Failover drill completed on Tuesday with zero packet loss.".to_string(),
            ..WriteRequest::default()
        },
    )
    .expect("write beta");

    let models = Models {
        planner: Some(Arc::new(StubPlanner {
            func: Box::new(|system, prompt| {
                if system.contains(r#"{"events":"#) {
                    r#"{"events":[{"thread":"new: Infra","date":"2026/04/01","text":"Redis sentinel on 26379 and Tuesday failover drill.","entities":["Redis"],"records":["r0"]}],"facts":[{"key":"redis · sentinel_port","value":"26379","date":"2026/04/01","records":["r0"]}],"directives":[]}"#.to_string()
                } else if prompt.contains("NOT FOUND YET:") {
                    "failover Tuesday".to_string()
                } else if prompt.contains("NEED:") {
                    "NEED: Redis sentinel port\nALL: failover drill day".to_string()
                } else {
                    "redis sentinel\nfailover drill".to_string()
                }
            }),
        })),
        judge: Some(Arc::new(StubJudge {
            func: Box::new(|_, questions| {
                let mut out = HashMap::with_capacity(questions.len());
                for k in questions.keys() {
                    if k.starts_with('s') {
                        out.insert(k.clone(), 0.05);
                    } else {
                        out.insert(k.clone(), 0.88);
                    }
                }
                out
            }),
        })),
        consolidator: None,
    };

    let base_cfg = Config {
        version: 1,
        strategy: STRATEGY_SIMPLE.to_string(),
        read_trace_directory: trace_dir.str_path().to_string(),
        policy: Some(ReadPolicy {
            consolidation: true,
            ..ReadPolicy::default()
        }),
        consolidation: Some(ConsolidateConfig {
            mode: MODE_LAYERED.to_string(),
            batch_characters: 500,
            max_batches: 4,
            ..ConsolidateConfig::default()
        }),
        view: Some(ViewConfig {
            search_mode: String::new(), // classic non-grounded Cues+Needs+Loop path
            max_items: 8,
            max_characters: 4000,
            max_candidates: 24,
            compact: false,
            route_before_pack: false,
            ..ViewConfig::default()
        }),
        ..Config::default()
    };

    let agent = open_with_models(st.clone(), dir.str_path(), base_cfg.clone(), false, models.clone())
        .expect("open_with_models non-grounded");
    // First call reads the 2 short records (110 < 500 batch_characters); second call flushes the tail.
    let c1 = agent
        .consolidate(&ctx, ConsolidateRequest::default())
        .expect("consolidate read phase");
    assert_eq!(c1.visited, 2);
    assert_eq!(c1.folded, 0);
    assert_eq!(c1.remaining, 2);
    let c2 = agent
        .consolidate(&ctx, ConsolidateRequest::default())
        .expect("consolidate tail flush phase");
    assert_eq!(c2.folded, 1);
    assert_eq!(c2.remaining, 0);

    let view = agent
        .read(
            &ctx,
            ReadRequest {
                question: "What is the Redis sentinel port and failover drill status?".to_string(),
                ..ReadRequest::default()
            },
        )
        .expect("non-grounded read");
    assert!(!view.records.is_empty());
    assert!(view.stats.planner_calls >= 2);

    // Verify JSONL trace file was written to trace_dir
    let trace_files: Vec<_> = std::fs::read_dir(trace_dir.path())
        .expect("read trace dir")
        .filter_map(|e| e.ok())
        .collect();
    assert_eq!(trace_files.len(), 1, "expected 1 read trace file");

    // Policy hash ignores `mode` and `read_trace_directory`
    let mut alt_cfg = base_cfg.clone();
    alt_cfg.mode = "full".to_string();
    alt_cfg.read_trace_directory.clear();
    let ro_agent = open_reader(st.clone(), dir.str_path(), alt_cfg, models)
        .expect("open_reader");
    assert_eq!(agent.policy(), ro_agent.policy());
    ro_agent.unchanged().expect("reader unchanged check");
    let (ro_cons, ok) = ro_agent
        .consolidated(&ctx, &Scope::default(), 5)
        .expect("ro consolidated");
    assert!(ok);
    assert!(!ro_cons.facts.is_empty());

    agent.close().expect("close writer agent");
    ro_agent.close().expect("close reader agent");
}

#[test]
fn test_custom_prompt_validation_rejects_unknown_placeholder() {
    let dir = TestDir::new();
    let st = Arc::new(open(dir.path().join("records.db"), false).expect("open store"));
    let mut bad_prompts = BTreeMap::new();
    bad_prompts.insert(
        "judge.topic.text".to_string(),
        serde_json::value::RawValue::from_string(r#""Thread {bogus_placeholder}""#.to_string())
            .unwrap(),
    );
    let res = open_with_models(
        st,
        dir.str_path(),
        Config {
            version: 1,
            strategy: STRATEGY_SIMPLE.to_string(),
            allow_model_free: true,
            prompts: bad_prompts,
            ..Config::default()
        },
        false,
        Models::default(),
    );
    assert!(res.is_err(), "expected invalid prompt placeholder to be rejected");
}

#[test]
fn test_audit_oracle_policy_hashes_and_apply_mode_defaults() {
    let dir = TestDir::new();
    let st = Arc::new(open(dir.path().join("records.db"), false).expect("open store"));

    let policy_of = |mut cfg: Config| -> String {
        let d = TestDir::new();
        cfg.allow_model_free = true;
        let ag = open_with_models(st.clone(), d.str_path(), cfg, false, Models::default())
            .expect("open_with_models");
        let p = ag.policy().to_string();
        ag.close().unwrap();
        p
    };

    // 1. Minimal valid config
    assert_eq!(
        policy_of(Config {
            version: 1,
            strategy: STRATEGY_SIMPLE.to_string(),
            ..Config::default()
        }),
        "memory-agent/simple/fe1ea209a7ec6bf6aff7263664850366f596b19de04cc4b758887640cc7d9904"
    );

    // 2. Exact workspace.DefaultMemoryConfig() AND Config::apply_mode_defaults()
    let mut def_cfg = Config::default();
    def_cfg.apply_mode_defaults();
    assert_eq!(
        policy_of(def_cfg),
        "memory-agent/simple/e9e5b1996f1f3c8f59995988e37be8f73117879377690af6a1fc22b673bd8606"
    );

    // 3. Lite mode config with ignored runtime fields
    assert_eq!(
        policy_of(Config {
            mode: "lite".to_string(),
            read_trace_directory: "/tmp/trace".to_string(),
            model_cache: "/tmp/model-cache.jsonl".to_string(),
            reserve_unknown_usage: true,
            version: 1,
            strategy: STRATEGY_SIMPLE.to_string(),
            policy: Some(ReadPolicy {
                planning: true,
                screening: true,
                judging: true,
                coverage: true,
                loop_enabled: true,
                consolidation: false,
            }),
            view: Some(ViewConfig {
                max_items: 20,
                max_characters: 12000,
                max_candidates: 48,
                compact: true,
                order: "time".to_string(),
                ..ViewConfig::default()
            }),
            ..Config::default()
        }),
        "memory-agent/simple/6ab35917fce1e06727c30b046b6f65728798507d9544019716df9db654616177"
    );

    // 4. Rich config with fractional floats (0.4, 1.6) and HTML prompts
    let mut budgets4 = BTreeMap::new();
    budgets4.insert("daily".to_string(), 2.5);
    budgets4.insert("monthly".to_string(), 25.75);
    let mut roles4 = BTreeMap::new();
    roles4.insert("user".to_string(), "full".to_string());
    roles4.insert("assistant".to_string(), "excerpt".to_string());
    let mut prompts4 = BTreeMap::new();
    prompts4.insert(
        "planner.cues.count".to_string(),
        serde_json::value::RawValue::from_string("6".to_string()).unwrap(),
    );
    prompts4.insert(
        "judge.topic.text".to_string(),
        serde_json::value::RawValue::from_string(
            r#""Thread <{title}> & {count} ({first}..{last}): {latest}""#.to_string(),
        )
        .unwrap(),
    );
    assert_eq!(
        policy_of(Config {
            mode: "full".to_string(),
            version: 1,
            strategy: STRATEGY_SIMPLE.to_string(),
            embedding: Some(EmbeddingConfig {
                url: "http://127.0.0.1:11434/v1/embeddings".to_string(),
                model: "nomic-embed-text".to_string(),
                query_prefix: "search_query: ".to_string(),
                document_prefix: "search_document: ".to_string(),
            }),
            planner: Some(ModelConfig {
                kind: "openai".to_string(),
                model: "gpt-4.1-mini".to_string(),
                base_url: "https://api.openai.com/v1".to_string(),
                key_env: "OPENAI_API_KEY".to_string(),
                price_in: 0.4,
                price_out: 1.6,
                api: "chat".to_string(),
                ..ModelConfig::default()
            }),
            judge: Some(ModelConfig {
                kind: "jev".to_string(),
                model: "jev-1.14.0".to_string(),
                key_env: "JEV_API_KEY".to_string(),
                ..ModelConfig::default()
            }),
            budget_file: "/tmp/model-budget.db".to_string(),
            budgets: budgets4,
            view: Some(ViewConfig {
                search_mode: SEARCH_MODE_GROUNDED.to_string(),
                max_items: 20,
                max_characters: 12000,
                max_candidates: 48,
                compact: true,
                route_before_pack: true,
                order: "time".to_string(),
                ..ViewConfig::default()
            }),
            consolidation: Some(ConsolidateConfig {
                mode: "layered".to_string(),
                link_candidates: 8,
                read: Some(RoleReading::new("full", 240, roles4)),
                ..ConsolidateConfig::default()
            }),
            safety: Some(SafetyConfig { mask: true }),
            prompts: prompts4,
            ..Config::default()
        }),
        "memory-agent/simple/a3f4896149c336668d9c36f7c2e1a5e93dcbd32f664cae4e62b2c2e1f2cf33b9"
    );

    // 5. Whole-number floats (5.0, 1.0, 2.0) and padded RawValue (" 6 ")
    let mut budgets5 = BTreeMap::new();
    budgets5.insert("daily".to_string(), 5.0);
    let mut prompts5 = BTreeMap::new();
    prompts5.insert(
        "planner.cues.count".to_string(),
        serde_json::value::RawValue::from_string(" 6 ".to_string()).unwrap(),
    );
    assert_eq!(
        policy_of(Config {
            version: 1,
            strategy: STRATEGY_SIMPLE.to_string(),
            planner: Some(ModelConfig {
                kind: "openai".to_string(),
                model: "custom-model".to_string(),
                base_url: "https://api.openai.com/v1".to_string(),
                key_env: "OPENAI_API_KEY".to_string(),
                price_in: 1.0,
                price_out: 2.0,
                ..ModelConfig::default()
            }),
            budgets: budgets5,
            prompts: prompts5,
            ..Config::default()
        }),
        "memory-agent/simple/ba9dc8898b8379d5b96a08f46500c7c144a9303e8476b7fbe4207f0337aa3b91"
    );
}

#[test]
fn test_plan_joint_null_tolerance_and_directory_html_escaping() {
    let dir = TestDir::new();
    let st = Arc::new(open(dir.path().join("records.db"), false).expect("open store"));
    let ctx = CallContext::background();

    write(
        &st,
        WriteRequest {
            id: "html-doc".to_string(),
            text: format!("{}Alert <tag> & > release Monday.", "Context pad. ".repeat(10)),
            ..WriteRequest::default()
        },
    )
    .expect("write html-doc");

    let seen_directory = Arc::new(parking_lot::Mutex::new(String::new()));
    let planner_mode = Arc::new(parking_lot::Mutex::new(0usize));

    let seen_dir_clone = seen_directory.clone();
    let mode_clone = planner_mode.clone();
    let models = Models {
        planner: Some(Arc::new(StubPlanner {
            func: Box::new(move |system, prompt| {
                if system.contains(r#"{"events":"#) {
                    return r#"{"events":[{"thread":"new: Release <tag> & >","date":"2026/03/01","text":"Alert <tag> & > release Monday.","records":["r0"]}],"facts":[],"directives":[]}"#.to_string();
                }
                *seen_dir_clone.lock() = prompt.to_string();
                match *mode_clone.lock() {
                    0 => r#"{"needs":null}"#.to_string(),
                    1 => r#"{"needs":[{"text":null,"all":null,"queries":null,"anchors":null},{"text":"release schedule","all":null,"queries":["release Monday",null],"anchors":null}]}"#.to_string(),
                    _ => r#"{}"#.to_string(),
                }
            }),
        })),
        judge: Some(Arc::new(StubJudge {
            func: Box::new(|_, questions| {
                questions
                    .keys()
                    .map(|k| (k.clone(), if k.starts_with('s') { 0.05 } else { 0.9 }))
                    .collect()
            }),
        })),
        consolidator: None,
    };

    let agent = open_with_models(
        st,
        dir.str_path(),
        Config {
            version: 1,
            strategy: STRATEGY_SIMPLE.to_string(),
            consolidation: Some(ConsolidateConfig {
                mode: MODE_LAYERED.to_string(),
                batch_characters: 100,
                max_batches: 4,
                ..ConsolidateConfig::default()
            }),
            view: Some(ViewConfig {
                search_mode: SEARCH_MODE_GROUNDED.to_string(),
                max_items: 8,
                max_characters: 4000,
                max_candidates: 24,
                compact: true,
                route_before_pack: true,
                ..ViewConfig::default()
            }),
            ..Config::default()
        },
        false,
        models,
    )
    .expect("open_with_models");

    agent
        .consolidate(&ctx, ConsolidateRequest::default())
        .expect("consolidate");

    // Case 0: `"needs": null` succeeds and DIRECTORY escapes `<`, `>`, `&`
    let v0 = agent
        .read(
            &ctx,
            ReadRequest {
                question: "When is release Monday?".to_string(),
                ..ReadRequest::default()
            },
        )
        .expect("needs:null must fall back to last_message");
    assert!(!v0.records.is_empty());
    let prompt_sent = seen_directory.lock().clone();
    assert!(
        prompt_sent.contains(r"\u003ctag\u003e \u0026 \u003e"),
        "expected Go HTML escaping in DIRECTORY prompt, got:\n{prompt_sent}"
    );

    // Case 1: null inner fields (`text`, `all`, `queries`, `anchors`, and null query element)
    *planner_mode.lock() = 1;
    let v1 = agent
        .read(
            &ctx,
            ReadRequest {
                question: "When is release Monday?".to_string(),
                ..ReadRequest::default()
            },
        )
        .expect("null inner JointNeed fields must succeed");
    assert!(!v1.records.is_empty());

    // Case 2: missing `"needs"` key still errors
    *planner_mode.lock() = 2;
    assert!(
        agent
            .read(
                &ctx,
                ReadRequest {
                    question: "When is release Monday?".to_string(),
                    ..ReadRequest::default()
                },
            )
            .is_err(),
        "missing needs key must return error"
    );

    agent.close().unwrap();
}

#[test]
fn test_strict_record_time_and_date_line_ascii_word_boundary() {
    assert!(record_time("2026-5-1").is_none());
    assert!(record_time("+999-05-01").is_none());
    assert!(record_time("2026-05-01t12:00:00z").is_none());
    assert!(record_time("2026-05-01 12:00:00Z").is_none());
    assert!(record_time("2026-05-01T12:00:60Z").is_none());
    assert!(record_time("2026-05-01T12:00:00.Z").is_none());
    assert!(record_time("2026-05-01T12:00:00,Z").is_none());
    assert!(record_time("2026-05-01T5:4:05Z").is_none());
    assert!(record_time("2026-05-01T5:04:5Z").is_none());
    assert!(record_time("2026-05-01T12:00:00+25:00").is_none());
    assert!(record_time("2026-05-01T12:00:00+8:00").is_none());

    assert!(record_time("2026-05-01").is_some());
    assert_eq!(
        record_time("2026-05-01T12:00:00.1234567899Z"),
        record_time("2026-05-01T12:00:00.123456789Z")
    );
    assert_eq!(
        record_time("2026-05-01T12:00:00,123Z"),
        record_time("2026-05-01T12:00:00.123Z")
    );
    assert_eq!(
        record_time("2026-05-01T12:00:00,1234567899+08:00"),
        record_time("2026-05-01T04:00:00.123456789Z")
    );
    assert_eq!(
        record_time("2026-05-01T5:04:05Z"),
        record_time("2026-05-01T05:04:05Z")
    );
    assert_eq!(
        record_time("2026-05-01T12:00:00+24:00"),
        record_time("2026-04-30T12:00:00Z")
    );
    assert_eq!(
        record_time("2026-05-01T12:00:00-24:00"),
        record_time("2026-05-02T12:00:00Z")
    );
    assert_eq!(
        record_time("2026-05-01T12:00:00+24:30"),
        record_time("2026-04-30T11:30:00Z")
    );
    assert_eq!(
        record_time("2026-05-01T12:00:00+08:60"),
        record_time("2026-05-01T03:00:00Z")
    );

    assert_eq!(
        last_message(&[Message {
            role: "user".to_string(),
            text: "date时间: 2026-01-01\nactual question".to_string(),
        }]),
        "actual question"
    );

    let dir = TestDir::new();
    let st = Arc::new(open(dir.path().join("records.db"), false).expect("open store"));
    let agent = open_with_models(
        st.clone(),
        dir.str_path(),
        Config {
            version: 1,
            strategy: STRATEGY_SIMPLE.to_string(),
            allow_model_free: true,
            view: Some(ViewConfig {
                order: "time".to_string(),
                ..ViewConfig::default()
            }),
            ..Config::default()
        },
        false,
        Models::default(),
    )
    .expect("open agent");
    let rev = st.current_revision().unwrap();
    let ordered = agent
        .order_records(
            &rev,
            &[
                Evidence {
                    reference: Reference {
                        id: "bad-single-digit".to_string(),
                        hash: String::new(),
                    },
                    date: "2026-5-1".to_string(),
                    text: "undated".to_string(),
                    ..Evidence::default()
                },
                Evidence {
                    reference: Reference {
                        id: "valid-date".to_string(),
                        hash: String::new(),
                    },
                    date: "2026-05-02".to_string(),
                    text: "dated".to_string(),
                    ..Evidence::default()
                },
            ],
        )
        .expect("order_records");
    assert_eq!(ordered[0].reference.id, "valid-date");
    assert_eq!(ordered[1].reference.id, "bad-single-digit");
    assert!(IndexPolicy::default().version == 0);
}

#[test]
fn test_genuine_multi_round_rewrite_loop_discovers_second_round_evidence() {
    let dir = TestDir::new();
    let st = Arc::new(open(dir.path().join("records.db"), false).expect("open store"));
    let ctx = CallContext::background();

    write(
        &st,
        WriteRequest {
            id: "rec-port".to_string(),
            text: "Redis sentinel listens on port 26379 in cluster alpha.".to_string(),
            ..WriteRequest::default()
        },
    )
    .expect("write port");
    for idx in 0..22 {
        write(
            &st,
            WriteRequest {
                id: format!("rec-filler-{idx:02}"),
                text: format!("Redis sentinel heartbeat ok on replica node {idx}."),
                ..WriteRequest::default()
            },
        )
        .expect("write filler");
    }
    write(
        &st,
        WriteRequest {
            id: "rec-zirkon".to_string(),
            text: "Zirkon Tuesday checkup verified zero packet loss.".to_string(),
            ..WriteRequest::default()
        },
    )
    .expect("write zirkon");

    let rewrite_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let rewrite_calls_clone = rewrite_calls.clone();

    let models = Models {
        planner: Some(Arc::new(StubPlanner {
            func: Box::new(move |_system, prompt| {
                if prompt.contains("NOT FOUND YET:") {
                    rewrite_calls_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    "Zirkon Tuesday".to_string()
                } else if prompt.contains("NEED:") {
                    "NEED: Redis sentinel port\nNEED: drill verification day".to_string()
                } else {
                    // Round 1 cue intentionally misses "Zirkon Tuesday" so Need 2 is unmet in round 1
                    "Redis sentinel 26379".to_string()
                }
            }),
        })),
        judge: Some(Arc::new(StubJudge {
            func: Box::new(|state, questions| {
                let mut cand_texts: HashMap<String, String> = HashMap::new();
                if let Some(cands) = state.get("candidates").and_then(|v| v.as_array()) {
                    for c in cands {
                        if let (Some(id), Some(txt)) = (
                            c.get("id").and_then(|v| v.as_str()),
                            c.get("text").and_then(|v| v.as_str()),
                        ) {
                            cand_texts.insert(id.to_string(), txt.to_string());
                        }
                    }
                }
                let mut out = HashMap::with_capacity(questions.len());
                for (k, q) in questions {
                    if k.starts_with('s') {
                        out.insert(k.clone(), 0.02);
                    } else if let Some((item_idx, need_idx)) =
                        k.strip_prefix('c').and_then(|rest| rest.split_once('q'))
                    {
                        // Table question `c{item}q{need}`: score high only when candidate matches that need!
                        let txt = cand_texts
                            .get(&format!("c{item_idx}"))
                            .map(|s| s.as_str())
                            .unwrap_or("");
                        let score = if (need_idx == "0" && txt.contains("26379"))
                            || (need_idx == "1" && txt.contains("Zirkon"))
                        {
                            0.95
                        } else {
                            0.05
                        };
                        out.insert(k.clone(), score);
                    } else {
                        let _ = q;
                        out.insert(k.clone(), 0.92);
                    }
                }
                out
            }),
        })),
        consolidator: None,
    };

    let agent = open_with_models(
        st,
        dir.str_path(),
        Config {
            version: 1,
            strategy: STRATEGY_SIMPLE.to_string(),
            policy: Some(ReadPolicy {
                consolidation: false,
                ..ReadPolicy::default()
            }),
            view: Some(ViewConfig {
                search_mode: String::new(),
                max_items: 8,
                max_characters: 4000,
                max_candidates: 48,
                compact: false,
                route_before_pack: false,
                ..ViewConfig::default()
            }),
            ..Config::default()
        },
        false,
        models,
    )
    .expect("open_with_models");

    let trace = ReadTrace::new();
    let traced_ctx = with_read_trace(&ctx, trace.clone());
    let view = agent
        .read(
            &traced_ctx,
            ReadRequest {
                question: "What port does Redis sentinel use and what day was the rehearsal?"
                    .to_string(),
                ..ReadRequest::default()
            },
        )
        .expect("multi-round read");

    assert!(
        rewrite_calls.load(std::sync::atomic::Ordering::SeqCst) >= 1,
        "expected loop rewrite to be invoked for unmet round-1 need"
    );
    let snap = trace.snapshot();
    assert!(
        snap.rounds.len() >= 2,
        "expected >= 2 loop rounds, got {}",
        snap.rounds.len()
    );
    assert!(view.records.iter().any(|r| r.text.contains("26379")));
    assert!(view.records.iter().any(|r| r.text.contains("Zirkon")));
    agent.close().unwrap();
}

