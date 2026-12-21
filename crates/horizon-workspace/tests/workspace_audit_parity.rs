use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use axum::Router;
use horizon_llm::{
    CallContext, Completer, Decider, LlmError, Models, Question, Usage, FLAG_BUDGET_CAP,
    FLAG_MODEL_UNAVAILABLE,
};
use horizon_store::{
    empty_timeline_state, marshal_batch_records_json, Directive, Event, FactValue, GetRequest,
    LinkBackfillRecord, Scope, Store, Thread, TimelineMemory,
};
use horizon_workspace::intel_bridge::{
    ConsolidationConfig, MemoryConfig, SafetyConfig, ViewConfig, MODE_LAYERED,
};
use horizon_workspace::operations::{canonical_request_digest, go_json_marshal_bytes, OpResultValue};
use horizon_workspace::private_files::clean_lexical;
use horizon_workspace::registry::Registry;
use horizon_workspace::scheduler::tokio_util_cancel::CancelToken;
use horizon_workspace::tokens::random_bytes;
use horizon_workspace::{
    open_user_store, user_key, ConsolidationMode, EngineEvent, Server, ServerConfig, UserHold,
    ENGINE_EVENT_CONSOLIDATED, ENGINE_EVENT_SOURCE_UPDATED, ENGINE_EVENT_VIEW_PUBLISHED,
};
use parking_lot::Mutex;
use serde_json::{json, Value as JsonValue};
use tower::ServiceExt;
use uuid::Uuid;

const TEST_AUTH_KEY: &str = "ws-test-key";
const TEST_ADMIN_TOKEN: &str = "ws-admin-token-0123456789abcdef0123456789";

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("hz-ws-audit-{}", Uuid::new_v4()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct FakeWsPlanner {
    prompts: Mutex<Vec<String>>,
}

impl FakeWsPlanner {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            prompts: Mutex::new(Vec::new()),
        })
    }

    fn seen(&self) -> usize {
        self.prompts.lock().len()
    }
}

impl Completer for FakeWsPlanner {
    fn complete(
        &self,
        _ctx: &CallContext,
        system: &str,
        prompt: &str,
    ) -> Result<(String, Usage), LlmError> {
        self.prompts.lock().push(prompt.to_string());
        if system.starts_with("Plan a memory search.") {
            return Ok((
                r#"{"needs":[{"text":"release schedule","all":false,"queries":["release"],"anchors":[]}]}"#
                    .to_string(),
                Usage::default(),
            ));
        }
        Ok(("release".to_string(), Usage::default()))
    }
}

struct FakeWsJudge;

impl Decider for FakeWsJudge {
    fn decide(
        &self,
        _ctx: &CallContext,
        _state: &JsonValue,
        questions: &HashMap<String, Question>,
    ) -> Result<(HashMap<String, f64>, Usage), LlmError> {
        let mut out = HashMap::with_capacity(questions.len());
        for k in questions.keys() {
            out.insert(k.clone(), if k.starts_with('s') { 0.0 } else { 0.9 });
        }
        Ok((out, Usage::default()))
    }
}

struct SelectiveJudge {
    score_fn: Arc<dyn Fn(&str) -> f64 + Send + Sync>,
}

impl SelectiveJudge {
    fn new<F>(f: F) -> Arc<Self>
    where
        F: Fn(&str) -> f64 + Send + Sync + 'static,
    {
        Arc::new(Self {
            score_fn: Arc::new(f),
        })
    }
}

impl Decider for SelectiveJudge {
    fn decide(
        &self,
        _ctx: &CallContext,
        _state: &JsonValue,
        questions: &HashMap<String, Question>,
    ) -> Result<(HashMap<String, f64>, Usage), LlmError> {
        let mut out = HashMap::with_capacity(questions.len());
        for k in questions.keys() {
            out.insert(k.clone(), (self.score_fn)(k));
        }
        Ok((out, Usage::default()))
    }
}

struct FakeWsConsolidator {
    calls: AtomicI64,
}

impl FakeWsConsolidator {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            calls: AtomicI64::new(0),
        })
    }
}

impl Completer for FakeWsConsolidator {
    fn complete(
        &self,
        _ctx: &CallContext,
        _system: &str,
        prompt: &str,
    ) -> Result<(String, Usage), LlmError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let mut rec_id = "r0".to_string();
        for line in prompt.lines() {
            if let Some(rest) = line.strip_prefix('[') {
                if let Some((inside, _)) = rest.split_once(']') {
                    if inside.starts_with('r') {
                        rec_id = inside.to_string();
                        break;
                    }
                }
            }
        }
        Ok((
            format!(
                r#"{{"events":[{{"thread":"new: Release","date":"2026/01/01","text":"Release Friday.","records":["{rec_id}"]}}]}}"#
            ),
            Usage::default(),
        ))
    }
}

struct WsHarness {
    _tmp: TempDir,
    server: Arc<Server>,
    router: Router,
    admin_router: Router,
    planner: Arc<FakeWsPlanner>,
    consolidator: Arc<FakeWsConsolidator>,
}

fn new_ws_harness<F>(edit: F) -> WsHarness
where
    F: FnOnce(&mut ServerConfig),
{
    let tmp = TempDir::new();
    let planner = FakeWsPlanner::new();
    let consolidator = FakeWsConsolidator::new();
    let planner_in = Arc::clone(&planner);
    let consolidator_in = Arc::clone(&consolidator);

    let mut cfg = ServerConfig {
        data_root: tmp.path.clone(),
        auth_key: TEST_AUTH_KEY.to_string(),
        admin_token: TEST_ADMIN_TOKEN.to_string(),
        silent_logs: true,
        free_disk_override: Some(Arc::new(|_| Ok(100 << 30))),
        memory_config: MemoryConfig {
            version: 1,
            strategy: "simple".to_string(),
            view: Some(ViewConfig {
                max_items: 100,
                max_characters: 240_000,
                ..Default::default()
            }),
            ..Default::default()
        },
        models_builder: Some(Arc::new(move |_| {
            Ok(Models {
                planner: Some(Arc::clone(&planner_in) as Arc<dyn Completer>),
                judge: Some(Arc::new(FakeWsJudge)),
                consolidator: Some(Arc::clone(&consolidator_in) as Arc<dyn Completer>),
                ..Models::default()
            })
        })),
        ..ServerConfig::default()
    };
    edit(&mut cfg);

    let server = Server::new(cfg).expect("Server::new");
    let router = server.build_default_router();
    let admin_router = server.build_admin_router();
    WsHarness {
        _tmp: tmp,
        server,
        router,
        admin_router,
        planner,
        consolidator,
    }
}

fn build_engine_boundary_router(srv: &Arc<Server>) -> Router {
    let mut r = Router::new();
    r = srv.register_lite_routes(r);
    r = srv.register_view_routes(r, "/v1/views", false);
    r = srv.register_source_routes(r, "/v1/sources", false);
    r = srv.register_operation_routes(r, "/v1/operations", false);
    r = srv.register_workspace_routes(r);
    srv.wrap_router(r)
}

fn new_engine_boundary_server(
    data_root: PathBuf,
    judge: Arc<dyn Decider>,
) -> (Arc<Server>, Router) {
    let planner = FakeWsPlanner::new();
    let consolidator = FakeWsConsolidator::new();
    let srv = Server::new(ServerConfig {
        data_root,
        auth_key: TEST_AUTH_KEY.to_string(),
        admin_token: TEST_ADMIN_TOKEN.to_string(),
        silent_logs: true,
        free_disk_override: Some(Arc::new(|_| Ok(100 << 30))),
        memory_config: MemoryConfig {
            version: 1,
            strategy: "simple".to_string(),
            view: Some(ViewConfig {
                max_items: 32,
                max_characters: 120_000,
                ..Default::default()
            }),
            consolidation: Some(ConsolidationConfig {
                mode: MODE_LAYERED.to_string(),
                link_candidates: 8,
                ..Default::default()
            }),
            ..Default::default()
        },
        models_builder: Some(Arc::new(move |_| {
            Ok(Models {
                planner: Some(Arc::clone(&planner) as Arc<dyn Completer>),
                judge: Some(Arc::clone(&judge)),
                consolidator: Some(Arc::clone(&consolidator) as Arc<dyn Completer>),
                ..Models::default()
            })
        })),
        ..ServerConfig::default()
    })
    .expect("new_engine_boundary_server");
    let router = build_engine_boundary_router(&srv);
    (srv, router)
}

async fn send_raw(
    router: &Router,
    method: Method,
    uri: &str,
    bearer: Option<&str>,
    body: Option<Vec<u8>>,
) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
    let mut builder = Request::builder().method(method).uri(uri);
    if let Some(tok) = bearer {
        builder = builder.header(header::AUTHORIZATION, format!("Bearer {tok}"));
    }
    let req_body = match body {
        Some(b) => {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
            Body::from(b)
        }
        None => Body::empty(),
    };
    let req = builder.body(req_body).unwrap();
    let resp = router.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = axum::body::to_bytes(resp.into_body(), 8 << 20)
        .await
        .unwrap()
        .to_vec();
    (status, headers, bytes)
}

async fn send_json(
    router: &Router,
    method: Method,
    uri: &str,
    bearer: Option<&str>,
    body: Option<JsonValue>,
) -> (StatusCode, JsonValue) {
    let raw = body.map(|v| serde_json::to_vec(&v).unwrap());
    let (status, _, bytes) = send_raw(router, method, uri, bearer, raw).await;
    let parsed = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| JsonValue::String(String::from_utf8_lossy(&bytes).into_owned()));
    (status, parsed)
}

// ============================================================================
// Part B.1 — Ported from workspace_test.go
// ============================================================================

#[test]
fn test_open_user_store_closes_what_it_opened_on_panic() {
    let tmp = TempDir::new();
    let captured: Arc<Mutex<Option<Arc<Store>>>> = Arc::new(Mutex::new(None));
    let captured_in = Arc::clone(&captured);

    let res = catch_unwind(AssertUnwindSafe(|| {
        let _ = open_user_store(&tmp.path, None, |st, _dir| {
            *captured_in.lock() = Some(Arc::clone(st));
            panic!("agent bug");
        });
    }));
    assert!(res.is_err(), "expected panic from open_user_store");

    let opened = captured
        .lock()
        .take()
        .expect("store should have been opened before panic");
    let get_res = opened.get(GetRequest {
        revision: String::new(),
        ids: Some(Vec::new()),
    });
    assert!(
        get_res.is_err(),
        "store remained open after open_user_store panic"
    );
}

#[tokio::test]
async fn test_registry_open_panic_is_an_error_and_evicts_lru_and_closes_held_evicted_entry() {
    let tmp = TempDir::new();
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_in = Arc::clone(&calls);

    let reg = Registry::new(
        tmp.path.clone(),
        4,
        Arc::new(move |dir: &Path| {
            let n = calls_in.fetch_add(1, Ordering::SeqCst) + 1;
            if n == 1 {
                panic!("open bug");
            }
            open_user_store(dir, None, |st, d| {
                horizon_workspace::intel_bridge::open_agent_with_models(
                    Arc::clone(st),
                    &d.to_string_lossy(),
                    MemoryConfig {
                        version: 1,
                        strategy: "simple".to_string(),
                        allow_model_free: true,
                        ..Default::default()
                    },
                    false,
                    Models::default(),
                )
                .map_err(|e| e.to_string())
            })
        }),
    );

    let err = match reg.acquire(&CallContext::background(), "u1", true) {
        Ok(_) => panic!("expected panic converted to error"),
        Err(e) => e,
    };
    assert!(
        err.contains("open bug"),
        "expected error to mention 'open bug', got: {err}"
    );

    let (ctx, _cancel) = CallContext::background().with_timeout(Duration::from_secs(2));
    let entry = reg
        .acquire(&ctx, "u1", true)
        .expect("second acquire succeeds")
        .expect("created");
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    // Part A.4a regression: hold an extra Arc<UserEntry> clone while Registry::close() evicts it,
    // then release the UserHold; close_resources() MUST run immediately on release even with extra Arc clone!
    let extra_arc_clone = Arc::clone(&entry);
    let underlying_store = entry.store();
    reg.close();
    reg.release(&entry);
    assert!(
        underlying_store
            .get(GetRequest {
                revision: String::new(),
                ids: Some(Vec::new()),
            })
            .is_err(),
        "evicted store should be closed when its hold is released even if an Arc clone lingers"
    );
    drop(extra_arc_clone);

    // Verify LRU eviction with MaxOpenStores = 1
    let h = new_ws_harness(|c| {
        c.max_open_stores = 1;
    });
    let a = user_key("u1");
    let b = user_key("u2");
    assert!(!h.server.users.is_open(&a));

    let (st1, _) = send_json(
        &h.router,
        Method::POST,
        "/sources/register",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u1",
            "source": {"id": "notes", "writes": "replace", "consolidation": "manual"}
        })),
    )
    .await;
    assert_eq!(st1, StatusCode::OK);
    assert!(h.server.users.is_open(&a) && !h.server.users.is_open(&b));

    let (st2, _) = send_json(
        &h.router,
        Method::POST,
        "/sources/register",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u2",
            "source": {"id": "notes", "writes": "replace", "consolidation": "manual"}
        })),
    )
    .await;
    assert_eq!(st2, StatusCode::OK);
    assert!(!h.server.users.is_open(&a) && h.server.users.is_open(&b));

    h.server.close().await.unwrap();
}

#[tokio::test]
async fn test_source_and_view_lifecycle_with_manual_checkpoint_and_fences() {
    let h = new_ws_harness(|_| {});

    let (st_reg, _) = send_json(
        &h.router,
        Method::POST,
        "/sources/register",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "source-user",
            "source": {"id": "notes", "writes": "replace", "consolidation": "manual"}
        })),
    )
    .await;
    assert_eq!(st_reg, StatusCode::OK);

    let text = r#"Release Friday. Ticket {"id":"2ce73d2a-e832-497f-b65f-72820f912c2a"}."#;
    let (st_put, doc) = send_json(
        &h.router,
        Method::POST,
        "/sources/put",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "source-user",
            "document": {"sourceId": "notes", "id": "release.txt", "content": text}
        })),
    )
    .await;
    assert_eq!(st_put, StatusCode::OK, "put: {doc}");
    assert_eq!(doc["content"], text);
    assert_eq!(doc["records"].as_array().unwrap().len(), 1);
    let doc_id = doc["id"].as_str().unwrap().to_string();
    let doc_ver = doc["version"].as_str().unwrap().to_string();

    let before = h.planner.seen();
    let (st_search, search_res) = send_json(
        &h.router,
        Method::POST,
        "/sources/search",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "source-user",
            "sourceIds": ["notes"],
            "question": "When is release?"
        })),
    )
    .await;
    assert_eq!(st_search, StatusCode::OK, "search: {search_res}");
    assert_eq!(search_res["view"]["stopReason"], "source-complete");
    assert_eq!(search_res["view"]["stats"]["plannerCalls"], 0);
    assert_eq!(search_res["view"]["stats"]["decisionCalls"], 1);
    assert_eq!(h.planner.seen(), before);
    assert_eq!(h.consolidator.calls.load(Ordering::SeqCst), 0);

    let (st_vreg, reg) = send_json(
        &h.router,
        Method::POST,
        "/views/register",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "source-user",
            "id": "release-view",
            "task": "When is release?",
            "source": "search",
            "scope": {"sourceIds": ["notes"]}
        })),
    )
    .await;
    assert_eq!(st_vreg, StatusCode::OK, "views/register: {reg}");

    let (st_vread, page) = send_json(
        &h.router,
        Method::POST,
        "/views/read",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "source-user",
            "id": "release-view",
            "scope": {"sourceIds": ["notes"]}
        })),
    )
    .await;
    assert_eq!(st_vread, StatusCode::OK, "views/read: {page}");
    assert_eq!(page["stats"]["modelCalls"], 0);
    let page_rev = page["revision"].as_str().unwrap().to_string();

    let (st_upd, updated) = send_json(
        &h.router,
        Method::POST,
        "/sources/put",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "source-user",
            "document": {
                "sourceId": "notes",
                "id": doc_id,
                "content": "Release Monday.",
                "ifVersion": doc_ver
            }
        })),
    )
    .await;
    assert_eq!(st_upd, StatusCode::OK, "update: {updated}");
    assert_ne!(updated["version"].as_str().unwrap(), doc_ver);

    let (st_stale, _) = send_json(
        &h.router,
        Method::POST,
        "/views/read",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "source-user",
            "id": "release-view",
            "scope": {"sourceIds": ["notes"]}
        })),
    )
    .await;
    assert_eq!(st_stale, StatusCode::CONFLICT, "expected 409 on stale view");

    let (st_ref, ref_body) = send_json(
        &h.router,
        Method::POST,
        "/views/refresh",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "source-user",
            "id": "release-view",
            "scope": {"sourceIds": ["notes"]},
            "expectedRevision": page_rev
        })),
    )
    .await;
    assert_eq!(st_ref, StatusCode::OK, "refresh: {ref_body}");
    assert_eq!(
        h.consolidator.calls.load(Ordering::SeqCst),
        0,
        "manual checkpoint violated during refresh"
    );

    h.server.close().await.unwrap();
}

#[tokio::test]
async fn test_admin_canonical_prefix_and_auth() {
    let h = new_ws_harness(|c| {
        c.memory_config.consolidation = Some(ConsolidationConfig {
            mode: MODE_LAYERED.to_string(),
            ..Default::default()
        });
    });

    let (st_unauth, _) =
        send_json(&h.admin_router, Method::GET, "/v1/admin/status", None, None).await;
    assert_eq!(st_unauth, StatusCode::UNAUTHORIZED);

    let (st_ok, status_body) = send_json(
        &h.admin_router,
        Method::GET,
        "/v1/admin/status",
        Some(TEST_ADMIN_TOKEN),
        None,
    )
    .await;
    assert_eq!(st_ok, StatusCode::OK, "admin status: {status_body}");
    assert!(status_body["openStores"].as_i64().unwrap() >= 0);

    let (st_stores, _) = send_json(
        &h.admin_router,
        Method::GET,
        "/v1/admin/stores",
        Some(TEST_ADMIN_TOKEN),
        None,
    )
    .await;
    assert_eq!(st_stores, StatusCode::OK);

    let (st_ret1, _) = send_json(
        &h.admin_router,
        Method::GET,
        "/admin/status",
        Some(TEST_ADMIN_TOKEN),
        None,
    )
    .await;
    assert_eq!(st_ret1, StatusCode::NOT_FOUND);

    let (st_ret2, _) = send_json(
        &h.admin_router,
        Method::GET,
        "/admin/v1/stores",
        Some(TEST_ADMIN_TOKEN),
        None,
    )
    .await;
    assert_eq!(st_ret2, StatusCode::NOT_FOUND);

    let (st_ready, ready_body) = send_json(
        &h.admin_router,
        Method::GET,
        "/ready",
        Some(TEST_ADMIN_TOKEN),
        None,
    )
    .await;
    assert_eq!(st_ready, StatusCode::OK);
    assert_eq!(ready_body["ready"], true);

    h.server.close().await.unwrap();
}

#[tokio::test]
async fn test_background_scheduler_and_concurrent_workspace_race() {
    let h = new_ws_harness(|c| {
        c.memory_config.consolidation = Some(ConsolidationConfig {
            mode: MODE_LAYERED.to_string(),
            batch_characters: 100,
            ..Default::default()
        });
        c.consolidation = ConsolidationMode::Background;
        c.consolidation_workers = 2;
    });

    let mut handles = Vec::new();
    for idx in 0..4 {
        let router = h.router.clone();
        handles.push(tokio::spawn(async move {
            let uid = format!("user-{idx}");
            let (st1, b1) = send_json(
                &router,
                Method::POST,
                "/sources/register",
                Some(TEST_AUTH_KEY),
                Some(json!({
                    "userId": uid,
                    "source": {"id": "docs", "writes": "replace", "consolidation": "background"}
                })),
            )
            .await;
            assert_eq!(st1, StatusCode::OK, "register: {b1}");

            let (st2, b2) = send_json(
                &router,
                Method::POST,
                "/sources/put",
                Some(TEST_AUTH_KEY),
                Some(json!({
                    "userId": uid,
                    "document": {
                        "sourceId": "docs",
                        "id": "d1",
                        "content": "Release notes update. ".repeat(10)
                    }
                })),
            )
            .await;
            assert_eq!(st2, StatusCode::OK, "put: {b2}");

            let (st3, b3) = send_json(
                &router,
                Method::POST,
                "/views/register",
                Some(TEST_AUTH_KEY),
                Some(json!({
                    "userId": uid,
                    "id": "v1",
                    "task": "Release notes",
                    "source": "search",
                    "scope": {"sourceIds": ["docs"]}
                })),
            )
            .await;
            assert_eq!(st3, StatusCode::OK, "view register: {b3}");

            let (st4, b4) = send_json(
                &router,
                Method::POST,
                "/views/read",
                Some(TEST_AUTH_KEY),
                Some(json!({
                    "userId": uid,
                    "id": "v1",
                    "scope": {"sourceIds": ["docs"]}
                })),
            )
            .await;
            assert!(
                st4 == StatusCode::OK || st4 == StatusCode::CONFLICT,
                "unexpected view read {st4}: {b4}"
            );
        }));
    }

    for hdl in handles {
        hdl.await.unwrap();
    }
    h.server
        .settle_holds(&CallContext::background())
        .expect("settle_holds");
    h.server.close().await.unwrap();
}

// ============================================================================
// Part B.2 — Ported from backfill_restart_test.go
// ============================================================================

#[tokio::test]
async fn test_backfill_resumes_after_restart_with_no_new_writes() {
    let tmp = TempDir::new();
    let data_root = tmp.path.clone();
    let user_id = "restart-backfill-user";

    let build_server = |root: PathBuf| -> Arc<Server> {
        let planner = FakeWsPlanner::new();
        let consolidator = FakeWsConsolidator::new();
        Server::new(ServerConfig {
            data_root: root,
            auth_key: TEST_AUTH_KEY.to_string(),
            admin_token: TEST_ADMIN_TOKEN.to_string(),
            consolidation: ConsolidationMode::Background,
            silent_logs: true,
            free_disk_override: Some(Arc::new(|_| Ok(100 << 30))),
            memory_config: MemoryConfig {
                version: 1,
                strategy: "simple".to_string(),
                view: Some(ViewConfig {
                    max_items: 100,
                    max_characters: 240_000,
                    ..Default::default()
                }),
                consolidation: Some(ConsolidationConfig {
                    mode: MODE_LAYERED.to_string(),
                    link_candidates: 8,
                    ..Default::default()
                }),
                ..Default::default()
            },
            models_builder: Some(Arc::new(move |_| {
                Ok(Models {
                    planner: Some(Arc::clone(&planner) as Arc<dyn Completer>),
                    judge: Some(Arc::new(FakeWsJudge)),
                    consolidator: Some(Arc::clone(&consolidator) as Arc<dyn Completer>),
                    ..Models::default()
                })
            })),
            ..ServerConfig::default()
        })
        .expect("build_server")
    };

    // Process #1: seed conservative-fallback timeline + 1 pending backfill, then shut down.
    let srv1 = build_server(data_root.clone());
    {
        let u1 = UserHold::new(
            Arc::clone(&srv1.users),
            srv1.users
                .acquire(&CallContext::background(), user_id, true)
                .unwrap()
                .unwrap(),
        );
        let mut initial = empty_timeline_state();
        let mut facts = BTreeMap::new();
        facts.insert(
            "杭州预算".to_string(),
            vec![FactValue {
                value: "1500 元".to_string(),
                date: "2026/11/28".to_string(),
                records: vec!["r1".to_string()],
                thread: "T1".to_string(),
                ..Default::default()
            }],
        );
        facts.insert(
            "杭州旅行总预算".to_string(),
            vec![FactValue {
                value: "1000 元".to_string(),
                date: "2026/11/29".to_string(),
                records: vec!["r2".to_string()],
                thread: "T2".to_string(),
                ..Default::default()
            }],
        );
        initial.memory = TimelineMemory {
            threads: vec![
                Thread {
                    id: "T1".to_string(),
                    title: "杭州周末行程".to_string(),
                    ..Default::default()
                },
                Thread {
                    id: "T2".to_string(),
                    title: "杭州旅行预算调整".to_string(),
                    ..Default::default()
                },
            ],
            events: vec![
                Event {
                    thread: "T1".to_string(),
                    date: "2026/11/28".to_string(),
                    text: "预算定为 1500 元".to_string(),
                    records: vec!["r1".to_string()],
                    ..Default::default()
                },
                Event {
                    thread: "T2".to_string(),
                    date: "2026/11/29".to_string(),
                    text: "预算改成 1000 元".to_string(),
                    records: vec!["r2".to_string()],
                    ..Default::default()
                },
            ],
            facts,
            fact_order: vec!["杭州预算".to_string(), "杭州旅行总预算".to_string()],
            ..Default::default()
        };
        u1.agent()
            .overlay()
            .expect("overlay")
            .save_timelines(Scope::default(), "", initial)
            .expect("seed timelines");

        let mut batch_facts = BTreeMap::new();
        batch_facts.insert(
            "杭州旅行总预算".to_string(),
            vec![FactValue {
                value: "1000 元".to_string(),
                date: "2026/11/29".to_string(),
                records: vec!["r2".to_string()],
                thread: "T2".to_string(),
                ..Default::default()
            }],
        );
        let batch_mem = TimelineMemory {
            threads: vec![Thread {
                id: "T2".to_string(),
                title: "杭州旅行预算调整".to_string(),
                ..Default::default()
            }],
            events: vec![Event {
                thread: "T2".to_string(),
                date: "2026/11/29".to_string(),
                text: "预算改成 1000 元".to_string(),
                records: vec!["r2".to_string()],
                ..Default::default()
            }],
            facts: batch_facts,
            fact_order: vec!["杭州旅行总预算".to_string()],
            ..Default::default()
        };
        u1.store()
            .enqueue_link_backfill(
                Scope::default(),
                LinkBackfillRecord {
                    backfill_id: "bf-restart-1".to_string(),
                    source_id: "sess-a".to_string(),
                    extraction_key: "bf-restart-1".to_string(),
                    records_json: r#"[{"id":"r2"}]"#.to_string(),
                    batch_memory_json: marshal_batch_records_json(&batch_mem),
                    status: "pending".to_string(),
                    reason: "jev_conservative_fallback".to_string(),
                    ..Default::default()
                },
            )
            .expect("enqueue backfill");
    }
    srv1.close().await.expect("close srv1");

    // Process #2: fresh Server after restart with recovered JEV and ZERO new raw writes.
    let srv2 = build_server(data_root);
    let run_cancel = CancelToken::new();
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
    let srv2_run = Arc::clone(&srv2);
    let run_cancel_in = run_cancel.clone();
    let run_task = tokio::spawn(async move {
        srv2_run
            .run(
                run_cancel_in,
                Some(Box::new(move || {
                    let _ = ready_tx.send(());
                })),
            )
            .await
    });
    ready_rx.await.expect("srv2 ready");

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while tokio::time::Instant::now() < deadline {
        let rem = {
            let u2 = srv2
                .users
                .acquire(&CallContext::background(), user_id, false)
                .unwrap()
                .map(|e| UserHold::new(Arc::clone(&srv2.users), e));
            u2.map(|h| h.store().count_pending_link_backfills(Scope::default()))
                .unwrap_or(1)
        };
        if rem == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    {
        let u2 = UserHold::new(
            Arc::clone(&srv2.users),
            srv2.users
                .acquire(&CallContext::background(), user_id, false)
                .unwrap()
                .expect("re-acquire user"),
        );
        assert_eq!(
            u2.store().count_pending_link_backfills(Scope::default()),
            0,
            "expected 0 pending backfills after restart with no new writes"
        );
        let (state, _) = u2
            .agent()
            .overlay()
            .expect("overlay")
            .load_timelines(Scope::default())
            .expect("load timelines");
        assert_eq!(
            state.memory.threads.len(),
            1,
            "expected merged 1 thread after restart backfill, got: {:?}",
            state.memory.threads
        );
        assert_eq!(state.memory.fact_order.len(), 1);
        let key0 = &state.memory.fact_order[0];
        assert_eq!(
            state.memory.facts[key0].len(),
            2,
            "expected 1 merged fact key with 2 values (1500 -> 1000), got: {:?}",
            state.memory.facts
        );
    }

    run_cancel.cancel();
    let _ = run_task.await;
    srv2.close().await.unwrap();
}

// ============================================================================
// Part B.3 — Ported from engine_events_and_golden_scenario_test.go
// ============================================================================

struct SseTestStream {
    rx: tokio::sync::mpsc::Receiver<EngineEvent>,
    stop: CancelToken,
}

impl SseTestStream {
    async fn connect(base_url: &str, path_and_query: &str) -> Self {
        let client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("client");
        let mut resp = client
            .get(format!("{base_url}{path_and_query}"))
            .header("Authorization", format!("Bearer {TEST_AUTH_KEY}"))
            .send()
            .await
            .expect("connect sse");
        assert_eq!(resp.status(), reqwest::StatusCode::OK);

        let (tx, rx) = tokio::sync::mpsc::channel(32);
        let (conn_tx, conn_rx) = tokio::sync::oneshot::channel();
        let stop = CancelToken::new();
        let stop_in = stop.clone();

        tokio::spawn(async move {
            let mut conn_opt = Some(conn_tx);
            let mut buf = String::new();
            loop {
                tokio::select! {
                    _ = stop_in.cancelled() => break,
                    chunk_res = resp.chunk() => {
                        let Ok(Some(chunk)) = chunk_res else {
                            break;
                        };
                        buf.push_str(&String::from_utf8_lossy(&chunk));
                        while let Some(nl) = buf.find('\n') {
                            let line = buf[..nl].trim_end_matches('\r').to_string();
                            buf.drain(..=nl);
                            if line.starts_with(": connected") {
                                if let Some(c) = conn_opt.take() {
                                    let _ = c.send(());
                                }
                            } else if let Some(data_str) = line.strip_prefix("data: ") {
                                if let Ok(ev) = serde_json::from_str::<EngineEvent>(data_str) {
                                    let _ = tx.send(ev).await;
                                }
                            }
                        }
                    }
                }
            }
            if let Some(c) = conn_opt.take() {
                let _ = c.send(());
            }
        });

        tokio::time::timeout(Duration::from_secs(2), conn_rx)
            .await
            .expect("timed out waiting for : connected")
            .expect("connected channel");
        Self { rx, stop }
    }

    async fn wait_for_kind(&mut self, kind: &str) -> EngineEvent {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        loop {
            let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
            assert!(!rem.is_zero(), "timed out waiting for sse kind={kind}");
            let ev = tokio::time::timeout(rem, self.rx.recv())
                .await
                .unwrap_or_else(|_| panic!("timed out waiting for sse kind={kind}"))
                .unwrap_or_else(|| panic!("sse closed before receiving {kind}"));
            if ev.kind == kind {
                return ev;
            }
        }
    }

    fn close(self) {
        self.stop.cancel();
    }
}

#[tokio::test]
async fn test_golden_public_api_scenario_hangzhou_budget_and_read_only_sse() {
    let tmp = TempDir::new();
    let yes_judge = SelectiveJudge::new(|k| if k.starts_with('s') { 0.0 } else { 0.92 });
    let (srv, router) = new_engine_boundary_server(tmp.path.clone(), yes_judge);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");
    let shutdown = CancelToken::new();
    let shutdown_in = shutdown.clone();
    let router_bg = router.clone();
    let srv_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router_bg)
            .with_graceful_shutdown(async move {
                shutdown_in.cancelled().await;
            })
            .await;
    });

    let mut ui_ch = SseTestStream::connect(
        &base_url,
        "/v1/events?userId=u-hz&sourceId=src-hz&viewId=view-hz",
    )
    .await;
    let mut other_ch = SseTestStream::connect(&base_url, "/v1/events?userId=u-other").await;

    // Step 1: Register source and write initial 1500 budget turn.
    let (code, body) = send_json(
        &router,
        Method::POST,
        "/v1/sources/register",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-hz",
            "source": {
                "id": "src-hz",
                "name": "杭州行程讨论",
                "writes": "replace",
                "consolidation": "manual"
            }
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "register: {body}");

    let (code, put1) = send_json(
        &router,
        Method::POST,
        "/v1/sources/put",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-hz",
            "record": {
                "sourceId": "src-hz",
                "id": "turn-1",
                "role": "user",
                "title": "初定预算",
                "content": "杭州周末行程总预算先定为 1500 元，住西湖附近。",
                "eventAt": "2026-11-28T10:00:00Z"
            }
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "put1: {put1}");
    let orig_1500_rec_id = put1["chunks"][0]["id"].as_str().unwrap().to_string();

    let ev_put1 = ui_ch.wait_for_kind(ENGINE_EVENT_SOURCE_UPDATED).await;
    assert_eq!(ev_put1.source_id, "src-hz");
    assert!(!ev_put1.raw_revision.is_empty());

    // Consolidate src-hz -> emits "consolidated" SSE event.
    let (code, cons_body) = send_json(
        &router,
        Method::POST,
        "/v1/sources/consolidate",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-hz",
            "sourceId": "src-hz"
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "consolidate: {cons_body}");
    let ev_cons = ui_ch.wait_for_kind(ENGINE_EVENT_CONSOLIDATED).await;
    assert_eq!(ev_cons.source_id, "src-hz");

    // Build View -> emits "view_published".
    let (code, build_body) = send_json(
        &router,
        Method::POST,
        "/v1/views/build",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-hz",
            "id": "view-hz",
            "source": "search",
            "task": "杭州周末行程预算与安排",
            "scope": {"sourceIds": ["src-hz"]}
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "views/build: {build_body}");
    let ev_view = ui_ch.wait_for_kind(ENGINE_EVENT_VIEW_PUBLISHED).await;
    assert_eq!(ev_view.view_id, "view-hz");
    assert!(!ev_view.view_version.is_empty());

    // Read v1 (sees 1500).
    let (code, read1) = send_json(
        &router,
        Method::POST,
        "/v1/views/read",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-hz",
            "id": "view-hz",
            "scope": {"sourceIds": ["src-hz"]}
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "read1: {read1}");
    assert!(read1.to_string().contains("1500"), "expected 1500: {read1}");

    // Step 2: Revise budget 1500 -> 1000 and attach as mandatory correction.
    let (code, put2) = send_json(
        &router,
        Method::POST,
        "/v1/sources/put",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-hz",
            "record": {
                "sourceId": "src-hz",
                "id": "turn-2",
                "role": "user",
                "title": "预算改口",
                "content": "把杭州周末行程总预算从 1500 元改成 1000 元。",
                "eventAt": "2026-11-29T10:00:00Z"
            }
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "put2: {put2}");
    let corr_1000_rec_id = put2["chunks"][0]["id"].as_str().unwrap().to_string();
    let _ = ui_ch.wait_for_kind(ENGINE_EVENT_SOURCE_UPDATED).await;

    let (code, att_body) = send_json(
        &router,
        Method::POST,
        "/v1/sources/attach-records",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-hz",
            "targetSourceId": "src-hz",
            "originSourceId": "src-hz",
            "recordIds": [corr_1000_rec_id],
            "mandatory": true
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "attach-records: {att_body}");
    let _ = ui_ch.wait_for_kind(ENGINE_EVENT_SOURCE_UPDATED).await;

    // Step 3: Read View shows 1000 mandatory delta and reconnect SSE cleanly.
    let (code, ui_read) = send_json(
        &router,
        Method::POST,
        "/v1/views/read",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-hz",
            "id": "view-hz",
            "scope": {"sourceIds": ["src-hz"]}
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "ui read: {ui_read}");
    assert!(
        ui_read.to_string().contains("1000"),
        "expected UI read to show 1000 correction delta: {ui_read}"
    );

    ui_ch.close();
    let ui_ch2 = SseTestStream::connect(
        &base_url,
        "/v1/events?userId=u-hz&sourceId=src-hz&viewId=view-hz",
    )
    .await;

    // Step 4: Original 1500 quote remains traceable via /v1/citations/resolve with provenance + role.
    let (code, cite_1500) = send_json(
        &router,
        Method::POST,
        "/v1/citations/resolve",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-hz",
            "recordIds": [orig_1500_rec_id],
            "scope": {"sourceIds": ["src-hz"]}
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "citations/resolve: {cite_1500}");
    let cites = cite_1500["citations"].as_array().unwrap();
    assert_eq!(cites.len(), 1);
    assert!(cites[0]["snippet"].as_str().unwrap().contains("1500"));
    assert_eq!(cites[0]["sourceId"], "src-hz");
    assert_eq!(cites[0]["sourceRecordId"], "turn-1");
    assert_eq!(cites[0]["role"], "user");

    // Step 7: Unrelated tenant u-other received ZERO events!
    assert!(
        tokio::time::timeout(Duration::from_millis(120), other_ch.rx.recv())
            .await
            .is_err(),
        "cross-tenant SSE leak to u-other"
    );

    ui_ch2.close();
    other_ch.close();
    shutdown.cancel();
    let _ = srv_task.await;
    srv.close().await.unwrap();
}

#[tokio::test]
async fn test_add_reports_only_complete_locator_sets() {
    let tmp = TempDir::new();
    let zero_judge = SelectiveJudge::new(|_| 0.0);
    let (srv, router) = new_engine_boundary_server(tmp.path.clone(), zero_judge);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");
    let shutdown = CancelToken::new();
    let shutdown_in = shutdown.clone();
    let router_bg = router.clone();
    let srv_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router_bg)
            .with_graceful_shutdown(async move {
                shutdown_in.cancelled().await;
            })
            .await;
    });

    let mut ch =
        SseTestStream::connect(&base_url, "/v1/events?userId=u-hz&sourceId=src-hz").await;

    for (i, loc) in ["turn-1", ""].into_iter().enumerate() {
        let id = ["doc-1", "doc-2"][i];
        let (code, body) = send_json(
            &router,
            Method::POST,
            "/v1/add",
            Some(TEST_AUTH_KEY),
            Some(json!({
                "userId": "u-hz",
                "sourceId": "src-hz",
                "id": id,
                "content": format!("test {id}"),
                "role": "user",
                "locator": loc
            })),
        )
        .await;
        assert_eq!(code, StatusCode::OK, "add {id}: {body}");
        let ev = ch.wait_for_kind(ENGINE_EVENT_SOURCE_UPDATED).await;
        assert_eq!(ev.appended_locators.join(","), loc);
        assert!(ev.consolidated_locators.is_empty());
    }

    ch.close();
    shutdown.cancel();
    let _ = srv_task.await;
    srv.close().await.unwrap();
}

// ============================================================================
// Part B.4 — Ported from no_evidence_and_citations_test.go
// ============================================================================

#[tokio::test]
async fn test_no_evidence_strict_on_small_source_and_non_empty_timelines() {
    let tmp = TempDir::new();
    let zero_judge = SelectiveJudge::new(|_| 0.05);
    let (srv, router) = new_engine_boundary_server(tmp.path.clone(), zero_judge);

    let (code, body) = send_json(
        &router,
        Method::POST,
        "/v1/sources/register",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-noev",
            "source": {
                "id": "src-hangzhou",
                "name": "Hangzhou Notes",
                "writes": "replace",
                "consolidation": "manual"
            }
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "register: {body}");

    let (code, body) = send_json(
        &router,
        Method::POST,
        "/v1/sources/put",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-noev",
            "record": {
                "sourceId": "src-hangzhou",
                "id": "turn-1",
                "title": "杭州计划",
                "content": "杭州周末行程预算先定为 1500 元，住西湖附近。",
                "eventAt": "2026-11-28T10:00:00Z"
            }
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "put: {body}");

    {
        let u = UserHold::new(
            Arc::clone(&srv.users),
            srv.users
                .acquire(&CallContext::background(), "u-noev", false)
                .unwrap()
                .unwrap(),
        );
        let (_, heads) = u
            .store()
            .heads(
                "",
                Scope {
                    source_ids: vec!["src-hangzhou".to_string()],
                    ..Default::default()
                },
            )
            .expect("heads");
        assert!(!heads.is_empty());
        let rec_id = heads[0].id.clone();

        let mut tl = empty_timeline_state();
        tl.memory = TimelineMemory {
            threads: vec![Thread {
                id: "T1".to_string(),
                title: "杭州周末行程".to_string(),
                ..Default::default()
            }],
            events: vec![Event {
                thread: "T1".to_string(),
                date: "2026/11/28".to_string(),
                text: "杭州预算 1500 元".to_string(),
                records: vec![rec_id.clone()],
                ..Default::default()
            }],
            directives: vec![Directive {
                text: "回答一律先给结论，不要写废话。".to_string(),
                date: "2026/11/28".to_string(),
                records: vec![rec_id],
                ..Default::default()
            }],
            ..Default::default()
        };
        u.agent()
            .overlay()
            .expect("overlay")
            .save_timelines(Scope::default(), "", tl)
            .expect("save timelines");
    }

    let (code, build_body) = send_json(
        &router,
        Method::POST,
        "/v1/views/build",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-noev",
            "id": "view-absent",
            "source": "search",
            "task": "群晖 NAS 软路由和滑雪装备怎么选？",
            "scope": {"sourceIds": ["src-hangzhou"]}
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "views/build: {build_body}");

    let (code, read_body) = send_json(
        &router,
        Method::POST,
        "/v1/views/read",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-noev",
            "id": "view-absent",
            "scope": {"sourceIds": ["src-hangzhou"]}
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "views/read: {read_body}");
    assert_eq!(
        read_body["noEvidence"], true,
        "expected noEvidence=true on absent topic: {read_body}"
    );
    assert_eq!(
        read_body["items"].as_array().map_or(0, Vec::len),
        0,
        "expected 0 filler items when noEvidence=true: {read_body}"
    );

    srv.close().await.unwrap();
}

#[tokio::test]
async fn test_budget_correction_not_collapsed_and_scope_safe_citation_expansion() {
    let tmp = TempDir::new();
    let yes_judge = SelectiveJudge::new(|k| if k.starts_with('s') { 0.0 } else { 0.92 });
    let (srv, router) = new_engine_boundary_server(tmp.path.clone(), yes_judge);

    let (code, body) = send_json(
        &router,
        Method::POST,
        "/v1/sources/register",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-cite",
            "source": {
                "id": "src-budget",
                "name": "Budget Decisions",
                "writes": "replace",
                "consolidation": "manual"
            }
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "register src-budget: {body}");

    for doc in [
        json!({
            "sourceId": "src-budget",
            "id": "turn-1500",
            "title": "预算初版",
            "content": "杭州周末行程总预算先定为 1500 元，包含高铁票、西湖附近酒店和两天餐饮，周五晚上出发周日回。",
            "eventAt": "2026-11-28T10:00:00Z"
        }),
        json!({
            "sourceId": "src-budget",
            "id": "turn-1000",
            "title": "预算更正",
            "content": "杭州周末行程总预算改定为 1000 元，包含高铁票、西湖附近酒店和两天餐饮，周五晚上出发周日回。",
            "eventAt": "2026-11-29T10:00:00Z"
        }),
    ] {
        let (code, body) = send_json(
            &router,
            Method::POST,
            "/v1/sources/put",
            Some(TEST_AUTH_KEY),
            Some(json!({"userId": "u-cite", "record": doc})),
        )
        .await;
        assert_eq!(code, StatusCode::OK, "put: {body}");
    }

    let (code, body) = send_json(
        &router,
        Method::POST,
        "/v1/views/build",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-cite",
            "id": "view-budget",
            "source": "search",
            "task": "杭州周末行程预算分别是多少？",
            "scope": {"sourceIds": ["src-budget"]}
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "build view-budget: {body}");

    let (code, read_body) = send_json(
        &router,
        Method::POST,
        "/v1/views/read",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-cite",
            "id": "view-budget",
            "scope": {"sourceIds": ["src-budget"]}
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "read view-budget: {read_body}");
    let read_str = read_body.to_string();
    assert!(
        read_str.contains("1500") && read_str.contains("1000"),
        "expected BOTH 1500 and 1000 preserved without fuzzy folding: {read_str}"
    );

    // Put a >1300-rune multi-chunk record into src-long
    let (code, body) = send_json(
        &router,
        Method::POST,
        "/v1/sources/register",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-cite",
            "source": {
                "id": "src-long",
                "name": "Long Note",
                "writes": "replace",
                "consolidation": "manual"
            }
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "register src-long: {body}");

    let long_body = format!(
        "HEAD-MARKER-001 {} TAIL-MARKER-999",
        "这是关于杭州西湖行程与预算拆解的详细说明段落，用于触发多切块切分验证。".repeat(25)
    );
    let (code, put_resp) = send_json(
        &router,
        Method::POST,
        "/v1/sources/put",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-cite",
            "record": {
                "sourceId": "src-long",
                "id": "doc-multi",
                "title": "详细行程文档",
                "content": long_body,
                "eventAt": "2026-11-29T11:00:00Z"
            }
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "put doc-multi: {put_resp}");
    let chunks = put_resp["chunks"].as_array().unwrap();
    assert!(chunks.len() >= 2, "expected >=2 chunks, got {}", chunks.len());
    let first_chunk_id = chunks[0]["id"].as_str().unwrap().to_string();
    let second_chunk_id = chunks[1]["id"].as_str().unwrap().to_string();

    // Case A: Authorized for src-long -> expandContext stitches full doc with head + tail markers.
    let (code, cite_body) = send_json(
        &router,
        Method::POST,
        "/v1/citations/resolve",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-cite",
            "recordIds": [first_chunk_id],
            "scope": {"sourceIds": ["src-long"]},
            "expandContext": true
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "citations/resolve authorized: {cite_body}");
    let cites = cite_body["citations"].as_array().unwrap();
    assert_eq!(cites.len(), 1);
    assert!(cites[0]["expandedChunks"].as_u64().unwrap() >= 2);
    let exp_content = cites[0]["expandedContent"].as_str().unwrap();
    assert!(exp_content.contains("HEAD-MARKER-001") && exp_content.contains("TAIL-MARKER-999"));

    // Case B: Unauthorized source scope (src-budget only) -> 0 citations, zero leak.
    let (code, unauth_body) = send_json(
        &router,
        Method::POST,
        "/v1/citations/resolve",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-cite",
            "recordIds": [first_chunk_id],
            "scope": {"sourceIds": ["src-budget"]},
            "expandContext": true
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK);
    assert_eq!(unauth_body["citations"].as_array().unwrap().len(), 0);

    // Case C: Single-chunk session_id scope -> expandContext MUST NOT leak sibling chunk.
    {
        let db_path = srv.users.dir(&user_key("u-cite")).join("horizon.db");
        let conn = rusqlite::Connection::open(db_path).expect("open tenant horizon.db");
        conn.busy_timeout(Duration::from_secs(5)).unwrap();
        conn.execute(
            "UPDATE record_versions SET session_id = 'only-chunk-0', scope = 'session' WHERE id = ?1",
            rusqlite::params![first_chunk_id],
        )
        .expect("tag chunk0 session");
        conn.execute(
            "UPDATE record_versions SET session_id = 'secret-chunk-1', scope = 'session' WHERE id = ?1",
            rusqlite::params![second_chunk_id],
        )
        .expect("tag chunk1 session");
    }

    let (code, single_body) = send_json(
        &router,
        Method::POST,
        "/v1/citations/resolve",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-cite",
            "recordIds": [first_chunk_id],
            "scope": {"sessionId": "only-chunk-0"},
            "expandContext": true
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "single-chunk resolve: {single_body}");
    let sc = &single_body["citations"].as_array().unwrap()[0];
    assert_eq!(sc["expandedChunks"], 1);
    assert!(
        !sc["expandedContent"]
            .as_str()
            .unwrap()
            .contains("TAIL-MARKER-999"),
        "single-chunk scope leaked unauthorized sibling chunk: {single_body}"
    );

    srv.close().await.unwrap();
}

// ============================================================================
// Part B.5 — Ported from timeline_cache_and_directives_test.go
// ============================================================================

#[tokio::test]
async fn test_workspace_timeline_cache_invalidates_on_timeline_token_and_distinguishes_scope_and_sources()
{
    let tmp = TempDir::new();
    let (srv, router) = new_engine_boundary_server(tmp.path.clone(), Arc::new(FakeWsJudge));

    for sid in ["src-a", "src-b"] {
        let (code, body) = send_json(
            &router,
            Method::POST,
            "/v1/sources/register",
            Some(TEST_AUTH_KEY),
            Some(json!({
                "userId": "u-tl",
                "source": {
                    "id": sid,
                    "name": sid,
                    "writes": "replace",
                    "consolidation": "manual"
                }
            })),
        )
        .await;
        assert_eq!(code, StatusCode::OK, "register {sid}: {body}");
    }

    let long_a = format!(
        "CHUNK-A-START {} CHUNK-A-END",
        "季度库存清单按地区分组输出，不要省略汇总行。".repeat(35)
    );
    let (code, put_a) = send_json(
        &router,
        Method::POST,
        "/v1/sources/put",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-tl",
            "record": {
                "sourceId": "src-a",
                "id": "doc-a",
                "title": "Session A",
                "content": long_a,
                "eventAt": "2026-12-01T10:00:00Z"
            }
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "put doc-a: {put_a}");
    let chunks_a = put_a["chunks"].as_array().unwrap();
    assert!(chunks_a.len() >= 2);
    let chunk_a0 = chunks_a[0]["id"].as_str().unwrap().to_string();
    let chunk_a1 = chunks_a[1]["id"].as_str().unwrap().to_string();

    let (code, put_b) = send_json(
        &router,
        Method::POST,
        "/v1/sources/put",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-tl",
            "record": {
                "sourceId": "src-b",
                "id": "doc-b",
                "title": "Session B",
                "content": "季度库存清单按地区分组输出。",
                "eventAt": "2026-12-02T10:00:00Z"
            }
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "put doc-b: {put_b}");
    let rec_b0 = put_b["chunks"][0]["id"].as_str().unwrap().to_string();

    let directives = vec![
        Directive {
            text: "同一来源双切块指令".to_string(),
            date: "2026/12/01".to_string(),
            records: vec![chunk_a0.clone(), chunk_a1],
            ..Default::default()
        },
        Directive {
            text: "季度库存清单按地区分组。".to_string(),
            date: "2026/12/02".to_string(),
            records: vec![chunk_a0.clone(), rec_b0.clone()],
            ..Default::default()
        },
    ];

    let tok1 = {
        let u = UserHold::new(
            Arc::clone(&srv.users),
            srv.users
                .acquire(&CallContext::background(), "u-tl", false)
                .unwrap()
                .unwrap(),
        );
        let mut tl1 = empty_timeline_state();
        tl1.memory = TimelineMemory {
            threads: vec![
                Thread {
                    id: "T1".to_string(),
                    title: "旧话题".to_string(),
                    ..Default::default()
                },
                Thread {
                    id: "T2".to_string(),
                    title: "最新库存分组".to_string(),
                    ..Default::default()
                },
            ],
            events: vec![
                Event {
                    thread: "T1".to_string(),
                    date: "2026/11/01".to_string(),
                    text: "旧事件".to_string(),
                    records: vec![chunk_a0.clone()],
                    ..Default::default()
                },
                Event {
                    thread: "T2".to_string(),
                    date: "2026/12/02".to_string(),
                    text: "最新事件".to_string(),
                    records: vec![rec_b0.clone()],
                    ..Default::default()
                },
            ],
            directives: directives.clone(),
            ..Default::default()
        };
        u.agent()
            .overlay()
            .expect("overlay")
            .save_timelines(Scope::default(), "", tl1)
            .expect("save tl1")
    };

    // 1. Cold read
    let (code, r1) = send_json(
        &router,
        Method::POST,
        "/v1/workspace/timeline",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-tl",
            "summaryOnly": true,
            "sort": "recent",
            "limit": 1,
            "directivesLimit": 10
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "cold timeline: {r1}");
    assert_eq!(r1["cacheHit"].as_bool().unwrap_or(false), false);
    assert_eq!(r1["timelineToken"], tok1);
    let raw_rev1 = r1["rawRevision"].as_str().unwrap().to_string();
    assert!(!raw_rev1.is_empty());
    assert_eq!(r1["totalThreads"], 2);
    assert_eq!(r1["threads"].as_array().unwrap().len(), 1);
    assert_eq!(r1["threads"][0]["id"], "T2");
    assert_eq!(
        r1["events"].as_array().map_or(0, Vec::len),
        0,
        "summaryOnly must omit events"
    );

    let mut dir_by_text = HashMap::new();
    for d in r1["directives"].as_array().unwrap() {
        dir_by_text.insert(d["text"].as_str().unwrap().to_string(), d.clone());
    }
    let d_same = &dir_by_text["同一来源双切块指令"];
    assert_eq!(d_same["distinctSourceCount"], 1);
    assert_eq!(d_same["sourceIds"], json!(["src-a"]));
    let d_cross = &dir_by_text["季度库存清单按地区分组。"];
    assert_eq!(d_cross["distinctSourceCount"], 2);
    assert_eq!(d_cross["sourceIds"].as_array().unwrap().len(), 2);

    // 2. Warm cache hit
    let (code, r2) = send_json(
        &router,
        Method::POST,
        "/v1/workspace/timeline",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-tl",
            "summaryOnly": true,
            "sort": "recent",
            "limit": 1
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK);
    assert_eq!(r2["cacheHit"], true);

    // 3. Different Scope (src-a only) misses cache and excludes T2
    let (code, r_scoped) = send_json(
        &router,
        Method::POST,
        "/v1/workspace/timeline",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-tl",
            "scope": {"sourceIds": ["src-a"]},
            "summaryOnly": true,
            "sort": "recent",
            "limit": 5
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK);
    assert_eq!(r_scoped["cacheHit"].as_bool().unwrap_or(false), false);
    assert_eq!(r_scoped["totalThreads"], 1);
    assert_eq!(r_scoped["threads"][0]["id"], "T1");

    // 4. Timeline update with unchanged rawRevision invalidates cache immediately
    let tok2 = {
        let u = UserHold::new(
            Arc::clone(&srv.users),
            srv.users
                .acquire(&CallContext::background(), "u-tl", false)
                .unwrap()
                .unwrap(),
        );
        let mut tl2 = empty_timeline_state();
        tl2.memory = TimelineMemory {
            threads: vec![Thread {
                id: "T1".to_string(),
                title: "合并后话题".to_string(),
                ..Default::default()
            }],
            events: vec![
                Event {
                    thread: "T1".to_string(),
                    date: "2026/11/01".to_string(),
                    text: "旧事件".to_string(),
                    records: vec![chunk_a0],
                    ..Default::default()
                },
                Event {
                    thread: "T1".to_string(),
                    date: "2026/12/02".to_string(),
                    text: "最新事件".to_string(),
                    records: vec![rec_b0],
                    ..Default::default()
                },
            ],
            directives,
            ..Default::default()
        };
        u.agent()
            .overlay()
            .expect("overlay")
            .save_timelines(Scope::default(), &tok1, tl2)
            .expect("save tl2")
    };

    let (code, r3) = send_json(
        &router,
        Method::POST,
        "/v1/workspace/timeline",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "u-tl",
            "summaryOnly": true,
            "sort": "recent",
            "limit": 5
        })),
    )
    .await;
    assert_eq!(code, StatusCode::OK);
    assert_eq!(r3["cacheHit"].as_bool().unwrap_or(false), false);
    assert_eq!(r3["rawRevision"], raw_rev1);
    assert_eq!(r3["timelineToken"], tok2);
    assert_eq!(r3["totalThreads"], 1);
    assert_eq!(r3["threads"][0]["title"], "合并后话题");

    srv.close().await.unwrap();
}

// ============================================================================
// Part A 1–12 — Comprehensive Production Parity Regressions
// ============================================================================

#[tokio::test]
async fn test_part_a_regressions_query_isolation_digests_fences_singleflight_gates_and_surface() {
    // 1. Part A.6 & A.10: clean_lexical + 256-bit random_bytes
    assert_eq!(clean_lexical(Path::new("")), PathBuf::from("."));
    assert_eq!(clean_lexical(Path::new(".")), PathBuf::from("."));
    assert_eq!(clean_lexical(Path::new("/")), PathBuf::from("/"));
    assert_eq!(clean_lexical(Path::new("/..")), PathBuf::from("/"));
    assert_eq!(clean_lexical(Path::new("/../a/b/..")), PathBuf::from("/a"));
    assert_eq!(clean_lexical(Path::new("..")), PathBuf::from(".."));
    assert_eq!(clean_lexical(Path::new("../..")), PathBuf::from("../.."));
    assert_eq!(clean_lexical(Path::new("a/b/../../..")), PathBuf::from(".."));

    let r1 = random_bytes::<32>();
    let r2 = random_bytes::<32>();
    assert_ne!(r1, r2);
    assert_ne!(r1, [0u8; 32]);

    // 2. Part A.2b: Go 1.24 encoding/json.Marshal escaping (<, >, &, U+2028, U+2029, \b, \f)
    let escaped =
        String::from_utf8(go_json_marshal_bytes(&"a\x08b\x0cc<d>e&f\u{2028}g\u{2029}h")).unwrap();
    assert_eq!(
        escaped,
        r#""a\bb\fc\u003cd\u003ee\u0026f\u2028g\u2029h""#
    );

    // Build full v1 + boundary server for HTTP regressions
    let tmp = TempDir::new();
    let planner = FakeWsPlanner::new();
    let consolidator = FakeWsConsolidator::new();
    let srv = Server::new(ServerConfig {
        data_root: tmp.path.clone(),
        auth_key: TEST_AUTH_KEY.to_string(),
        admin_token: TEST_ADMIN_TOKEN.to_string(),
        consolidation: ConsolidationMode::Off,
        max_concurrent_adds: 1,
        silent_logs: true,
        free_disk_override: Some(Arc::new(|_| Ok(100 << 30))),
        memory_config: MemoryConfig {
            version: 1,
            strategy: "simple".to_string(),
            view: Some(ViewConfig {
                max_items: 32,
                max_characters: 120_000,
                ..Default::default()
            }),
            consolidation: Some(ConsolidationConfig {
                mode: MODE_LAYERED.to_string(),
                link_candidates: 8,
                ..Default::default()
            }),
            ..Default::default()
        },
        models_builder: Some(Arc::new(move |_| {
            Ok(Models {
                planner: Some(Arc::clone(&planner) as Arc<dyn Completer>),
                judge: Some(Arc::new(FakeWsJudge)),
                consolidator: Some(Arc::clone(&consolidator) as Arc<dyn Completer>),
                ..Models::default()
            })
        })),
        ..ServerConfig::default()
    })
    .expect("Server::new");

    let mut data_r = Router::new();
    data_r = srv.mount_health_routes(data_r);
    data_r = srv.register_primitive_routes(data_r);
    data_r = srv.register_view_routes(data_r, "/v1/views", false);
    data_r = srv.register_source_routes(data_r, "/v1/sources", false);
    data_r = srv.register_operation_routes(data_r, "/v1/operations", false);
    let data_router = srv.wrap_router(data_r);
    let admin_router = srv.build_admin_router();

    // 3. Part A.2a: Live Go oracle SHA-256 requestDigest check on POST /v1/write!
    // For {"userId":"alice","opId":"op-1","content":"hi"}, Go computes exact digest:
    // sha256:92523cd06e9d7bad1a0d8afb240851a022a3fc1c58613409137a18aec44303a1
    let (st_w, w_body) = send_json(
        &data_router,
        Method::POST,
        "/v1/write",
        Some(TEST_AUTH_KEY),
        Some(json!({"userId": "alice", "opId": "op-1", "content": "hi"})),
    )
    .await;
    assert_eq!(st_w, StatusCode::OK, "write: {w_body}");

    let (st_op, op_body) = send_json(
        &data_router,
        Method::GET,
        "/v1/operations/op-1?userId=alice",
        Some(TEST_AUTH_KEY),
        None,
    )
    .await;
    assert_eq!(st_op, StatusCode::OK, "get op-1: {op_body}");
    assert_eq!(
        op_body["requestDigest"],
        "sha256:92523cd06e9d7bad1a0d8afb240851a022a3fc1c58613409137a18aec44303a1",
        "Go <-> Rust requestDigest mismatch on POST /v1/write!"
    );

    // 4. Part A.1: Cross-tenant non-leak & admin query handling when another param has `;` or bad `%`!
    let (st_leak, leak_body) = send_json(
        &data_router,
        Method::GET,
        "/v1/operations/op-1?userId=bob&extra=a;b",
        Some(TEST_AUTH_KEY),
        None,
    )
    .await;
    assert_eq!(
        st_leak,
        StatusCode::NOT_FOUND,
        "CRITICAL cross-tenant leak when query contains semicolon in unrelated param: {leak_body}"
    );
    assert_eq!(leak_body["code"], "operation_not_found");

    let (st_leak_pct, _) = send_json(
        &data_router,
        Method::GET,
        "/v1/operations/op-1?userId=bob&bad=%ZZ",
        Some(TEST_AUTH_KEY),
        None,
    )
    .await;
    assert_eq!(st_leak_pct, StatusCode::NOT_FOUND);

    let (st_logs, logs_err) = send_json(
        &admin_router,
        Method::GET,
        "/v1/admin/logs?level=bogus&extra=a;b",
        Some(TEST_ADMIN_TOKEN),
        None,
    )
    .await;
    assert_eq!(st_logs, StatusCode::BAD_REQUEST, "logs: {logs_err}");
    assert_eq!(logs_err["error"], "level must be info, warn or error");

    let (st_tok_del, tok_del_body) = send_json(
        &admin_router,
        Method::DELETE,
        "/v1/admin/tokens?tokenId=missing&extra=a;b",
        Some(TEST_ADMIN_TOKEN),
        None,
    )
    .await;
    assert_eq!(st_tok_del, StatusCode::NOT_FOUND, "tokens del: {tok_del_body}");
    assert_eq!(tok_del_body["code"], "token_not_found");

    // Meanwhile GET /v1/admin/stores MUST still enforce parse_strict_query (400 on `;`)!
    let (st_stores_semi, stores_semi_body) = send_json(
        &admin_router,
        Method::GET,
        "/v1/admin/stores?limit=10;after=abc",
        Some(TEST_ADMIN_TOKEN),
        None,
    )
    .await;
    assert_eq!(st_stores_semi, StatusCode::BAD_REQUEST);
    assert!(stores_semi_body["error"]
        .as_str()
        .unwrap()
        .contains("not ';'"));

    // 5. Part A.12d + A.2a: /v1/maintain case-insensitive "opid" / "Plan" + PascalCase Go requestDigest!
    let content = "Maintain case-insensitive digest check.";
    let sha_full = {
        use sha2::{Digest, Sha256};
        hex::encode(Sha256::digest(content.as_bytes()))
    };
    let (st_mw, _) = send_json(
        &data_router,
        Method::POST,
        "/v1/write",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "alice",
            "sourceId": "maint-src",
            "record": {
                "id": "m-1",
                "role": "user",
                "position": {"session": "s1", "turn": "t1", "ordinal": 1},
                "content": content
            }
        })),
    )
    .await;
    assert_eq!(st_mw, StatusCode::OK);

    let (st_maint, maint_body) = send_json(
        &data_router,
        Method::POST,
        "/v1/maintain",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "alice",
            "opid": "op-maint-ci-1",
            "Plan": {
                "evidence": [{
                    "source": "maint-src",
                    "document": "m-1",
                    "hash": sha_full,
                    "start": 0,
                    "end": content.len()
                }],
                "changes": [{
                    "kind": "event",
                    "thread": "new:1",
                    "title": "Maint Thread",
                    "text": "Maint event text.",
                    "evidence": [0]
                }]
            }
        })),
    )
    .await;
    assert_eq!(st_maint, StatusCode::OK, "maintain: {maint_body}");

    // Compute exact Go PascalCase struct JSON digest and verify stored operation matches!
    let exact_go_maint_raw = format!(
        r#"{{"plan":{{"Evidence":[{{"Source":"maint-src","Document":"m-1","Hash":"{}","Start":0,"End":{}}}],"Changes":[{{"Kind":"event","Thread":"new:1","Title":"Maint Thread","Key":"","Text":"Maint event text.","Evidence":[0],"Conflict":false,"Withdrawn":false}}]}},"route":"maintain"}}"#,
        sha_full,
        content.len()
    );
    let expected_maint_digest = {
        use sha2::{Digest, Sha256};
        format!("sha256:{}", hex::encode(Sha256::digest(exact_go_maint_raw.as_bytes())))
    };
    let (_, maint_op_status) = send_json(
        &data_router,
        Method::GET,
        "/v1/operations/op-maint-ci-1?userId=alice",
        Some(TEST_AUTH_KEY),
        None,
    )
    .await;
    assert_eq!(
        maint_op_status["requestDigest"], expected_maint_digest,
        "maintain requestDigest must match Go PascalCase struct serialization!"
    );

    // 6. Part A.3: verify_view_operation_deliverable returns reason == "mask_upgraded" (not "safety_mask_upgraded")!
    let (st_vb, _) = send_json(
        &data_router,
        Method::POST,
        "/v1/views/build",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "alice",
            "id": "view-mask-fence",
            "opId": "op-view-mask-1",
            "source": "search",
            "task": "hi",
            "scope": {"sourceIds": ["lite-default"]}
        })),
    )
    .await;
    assert_eq!(st_vb, StatusCode::OK);
    srv.set_safety_config(Some(SafetyConfig { mask: true }));
    let (st_vfence, vfence_body) = send_json(
        &data_router,
        Method::GET,
        "/v1/operations/op-view-mask-1?userId=alice&includeResult=true",
        Some(TEST_AUTH_KEY),
        None,
    )
    .await;
    assert_eq!(st_vfence, StatusCode::CONFLICT, "vfence: {vfence_body}");
    assert_eq!(vfence_body["code"], "security_fence_blocked");
    assert_eq!(
        vfence_body["reason"], "mask_upgraded",
        "expected Go exact reason 'mask_upgraded', got: {vfence_body}"
    );
    srv.set_safety_config(None);

    // 7. Part A.5: Singleflight OpFlight preserves 404/429/503 error variants for concurrent waiters!
    {
        let u_alice = UserHold::new(
            Arc::clone(&srv.users),
            srv.users
                .acquire(&CallContext::background(), "alice", false)
                .unwrap()
                .unwrap(),
        );
        for (idx, (injected_err, check_kind)) in [
            (
                horizon_workspace::WorkspaceError::Store(horizon_store::StoreError::SourceNotFound),
                "404",
            ),
            (
                horizon_workspace::WorkspaceError::Llm(LlmError::new(
                    FLAG_BUDGET_CAP,
                    "budget cap reached",
                )),
                "429",
            ),
            (
                horizon_workspace::WorkspaceError::Llm(LlmError::new(
                    FLAG_MODEL_UNAVAILABLE,
                    "provider busy",
                )),
                "503",
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let op_id = format!("op-sf-err-{idx}");
            let barrier = Arc::new(std::sync::Barrier::new(2));
            let b_leader = Arc::clone(&barrier);
            let srv_leader = Arc::clone(&srv);
            let u_leader = Arc::clone(&u_alice.entry);
            let op_leader = op_id.clone();

            let leader = std::thread::spawn(move || {
                srv_leader.execute_operation(
                    &CallContext::background(),
                    &u_leader,
                    &op_leader,
                    "",
                    &json!({"k": idx}),
                    "source_search",
                    "s",
                    false,
                    "other",
                    None,
                    None,
                    move |_ctx, _runner| {
                        b_leader.wait();
                        std::thread::sleep(Duration::from_millis(40));
                        Err::<(OpResultValue, String), _>(injected_err)
                    },
                )
            });

            barrier.wait();
            let waiter_err = srv
                .execute_operation(
                    &CallContext::background(),
                    &u_alice.entry,
                    &op_id,
                    "",
                    &json!({"k": idx}),
                    "source_search",
                    "s",
                    false,
                    "other",
                    None,
                    None,
                    |_ctx, _runner| unreachable!("waiter must join existing OpFlight"),
                )
                .expect_err("waiter must receive leader error");
            let _ = leader.join().unwrap();

            let resp = horizon_workspace::error::source_error("search", &waiter_err);
            let expected_status = match check_kind {
                "404" => StatusCode::NOT_FOUND,
                "429" => StatusCode::TOO_MANY_REQUESTS,
                "503" => StatusCode::SERVICE_UNAVAILABLE,
                _ => unreachable!(),
            };
            assert_eq!(
                resp.status(),
                expected_status,
                "singleflight waiter collapsed {check_kind} error into {}",
                resp.status()
            );
        }
    }

    // 8. Part A.8: Admission Gate 503 error strings ("busy; retry" + Retry-After: 5, and "request canceled")!
    {
        let srv_short_wait = Server::new(ServerConfig {
            data_root: TempDir::new().path.clone(),
            auth_key: TEST_AUTH_KEY.to_string(),
            max_concurrent_adds: 1,
            silent_logs: true,
            memory_config: MemoryConfig {
                version: 1,
                strategy: "simple".to_string(),
                allow_model_free: true,
                ..Default::default()
            },
            ..ServerConfig::default()
        })
        .expect("srv_short_wait");
        let gate = srv_short_wait.add_gate.clone().expect("add_gate");

        // Hold the single slot, cancel requests -> must return 503 {"error":"request canceled"}
        let Ok(permit) = gate
            .acquire(Duration::from_secs(1), &srv_short_wait.base_cancel)
            .await
        else {
            panic!("hold slot");
        };
        srv_short_wait.cancel_requests();
        let resp_canceled = srv_short_wait
            .run_admitted("add", Some(&gate), || async {
                StatusCode::OK.into_response()
            })
            .await;
        use axum::response::IntoResponse;
        assert_eq!(resp_canceled.status(), StatusCode::SERVICE_UNAVAILABLE);
        let bytes_canceled = axum::body::to_bytes(resp_canceled.into_body(), 4096)
            .await
            .unwrap();
        let json_canceled: JsonValue = serde_json::from_slice(&bytes_canceled).unwrap();
        assert_eq!(json_canceled["error"], "request canceled");
        drop(permit);
    }

    // 9. Part A.12a: mount_lite_disabled_routes returns 404 lite_mode_disabled (and 401 for restricted user token)!
    let lite_disabled_router = srv.mount_lite_disabled_routes(Router::new());
    for path in [
        "/v1/sources",
        "/v1/sources/list",
        "/v1/views",
        "/v1/views/read",
        "/v1/workspace/timeline",
        "/v1/citations/resolve",
    ] {
        let (st_dis, dis_body) =
            send_json(&lite_disabled_router, Method::POST, path, Some(TEST_AUTH_KEY), None).await;
        assert_eq!(st_dis, StatusCode::NOT_FOUND, "path {path}: {dis_body}");
        assert_eq!(dis_body["code"], "lite_mode_disabled");
        assert_eq!(dis_body["error"], "endpoint is disabled in lite mode");
    }
    let (_, issued_tok) = send_json(
        &admin_router,
        Method::POST,
        "/v1/admin/tokens",
        Some(TEST_ADMIN_TOKEN),
        Some(json!({"userId": "alice", "scopes": ["sources", "views"]})),
    )
    .await;
    let restricted_tok = issued_tok["token"].as_str().unwrap();
    let (st_tok_rej, _) = send_json(
        &lite_disabled_router,
        Method::POST,
        "/v1/sources/list",
        Some(restricted_tok),
        None,
    )
    .await;
    assert_eq!(st_tok_rej, StatusCode::FORBIDDEN);

    // 10. Round 2 regressions:
    // (a) POST /v1/sources/sync with titleless upsert omits "title" in canonical PutSourceDocumentRequest digest
    let (st_sync, sync_body) = send_json(
        &data_router,
        Method::POST,
        "/v1/sources/sync",
        Some(TEST_AUTH_KEY),
        Some(json!({
            "userId": "alice",
            "sourceId": "lite-default",
            "opId": "op-sync-notitle-1",
            "upserts": [{
                "id": "sync-doc-1",
                "content": "titleless sync upsert"
            }]
        })),
    )
    .await;
    assert_eq!(st_sync, StatusCode::OK, "sync: {sync_body}");
    let expected_sync_raw = r#"{"deletes":null,"route":"source_sync","sourceId":"lite-default","upserts":[{"sourceId":"lite-default","id":"sync-doc-1","content":"titleless sync upsert"}]}"#;
    let expected_sync_digest = {
        use sha2::{Digest, Sha256};
        format!("sha256:{}", hex::encode(Sha256::digest(expected_sync_raw.as_bytes())))
    };
    let (_, sync_op_body) = send_json(
        &data_router,
        Method::GET,
        "/v1/operations/op-sync-notitle-1?userId=alice",
        Some(TEST_AUTH_KEY),
        None,
    )
    .await;
    assert_eq!(
        sync_op_body["requestDigest"], expected_sync_digest,
        "source_sync titleless upsert requestDigest must omit title!"
    );

    // (b) Prometheus /metrics histogram _bucket appends le="..." last after sorted base labels
    let (st_prom, prom_val) = send_json(
        &admin_router,
        Method::GET,
        "/metrics",
        Some(TEST_ADMIN_TOKEN),
        None,
    )
    .await;
    assert_eq!(st_prom, StatusCode::OK);
    let prom_text = prom_val.as_str().unwrap();
    assert!(
        prom_text.contains("mnemon_aml_request_duration_seconds_bucket{route=\"add\",le=\"+Inf\"}"),
        "expected route before le on request_duration_seconds_bucket:\n{prom_text}"
    );
    assert!(
        !prom_text.contains("mnemon_aml_request_duration_seconds_bucket{le="),
        "le must be appended last on _bucket lines:\n{prom_text}"
    );

    let _ = canonical_request_digest(&json!({"ok": true}));
    srv.close().await.unwrap();
}
