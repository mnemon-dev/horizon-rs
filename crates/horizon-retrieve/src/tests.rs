use crate::{
    evidence_text_units, open_reader, open_with_models, with_read_trace, CallContext, Config,
    Message, ReadPolicy, ReadRequest, ReadTrace, RetrieveError, ViewConfig, SEARCH_MODE_GROUNDED,
    STRATEGY_SIMPLE,
};
use horizon_consolidate::{
    Change as MaintainChange, Config as ConsolidateConfig, ConsolidateRequest, Maintenance,
    Witness as MaintainWitness, MODE_LAYERED,
};
use horizon_llm::{Completer, Decider, LlmError, Models, Question};
use horizon_safety::{sha256_hex, Usage};
use horizon_store::{
    open, write, Evidence, PutSourceDocumentRequest, Reference, RegisterSourceRequest, Scope,
    SessionPosition, SourceSpec, WriteRequest,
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
                } else if system.contains("NEED:") || prompt.contains("Define the information needs") {
                    "NEED: Redis sentinel port\nALL: failover drill day".to_string()
                } else if prompt.contains("Unmet needs") || system.contains("STOP") {
                    if prompt.contains("failover") && !prompt.contains("Tuesday") {
                        "MORE: failover Tuesday".to_string()
                    } else {
                        "STOP".to_string()
                    }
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

