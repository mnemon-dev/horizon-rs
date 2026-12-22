use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use horizon_llm::{CallContext, Completer, Decider, LlmError, Models, Question, Usage};
use horizon_workspace::{
    default_memory_config, ConsolidationMode, Server, ServerConfig,
};
use serde_json::{json, Value as JsonValue};
use tower::ServiceExt;
use uuid::Uuid;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("hz-ws-test-{}", Uuid::new_v4()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct StubPlanner;

impl Completer for StubPlanner {
    fn complete(
        &self,
        _ctx: &CallContext,
        system: &str,
        prompt: &str,
    ) -> Result<(String, Usage), LlmError> {
        if system.contains(r#""events":[{"#) && system.contains(r#""directives":[{"#) {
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
            let reply = format!(
                r#"{{"events":[{{"thread":"new: 部署策略","date":"2026/12/01","text":"统一采用蓝绿发布","entities":["蓝绿发布"],"records":["{rec_id}"]}}],"facts":[{{"key":"发布模式","value":"蓝绿发布","date":"2026/12/01","entities":["蓝绿发布"],"records":["{rec_id}"],"conflict":false}}],"directives":[]}}"#
            );
            return Ok((reply, Usage::default()));
        }
        Ok((
            r#"{"needs":[{"text":"发布模式","all":false,"queries":["蓝绿"],"anchors":[]}]}"#
                .to_string(),
            Usage::default(),
        ))
    }

    fn supports_complete_with(&self) -> bool {
        true
    }
}

struct StubJudge;

impl Decider for StubJudge {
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

fn build_test_router(
    data_root: PathBuf,
    auth_key: &str,
    admin_token: &str,
    consolidation: ConsolidationMode,
) -> (Arc<Server>, axum::Router, axum::Router) {
    let mut mem_cfg = default_memory_config();
    mem_cfg.allow_model_free = true;
    let srv = Server::new(ServerConfig {
        data_root,
        memory_config: mem_cfg,
        auth_key: auth_key.to_string(),
        admin_token: admin_token.to_string(),
        consolidation,
        silent_logs: true,
        models_builder: Some(Arc::new(|_| {
            Ok(Models {
                planner: Some(Arc::new(StubPlanner)),
                judge: Some(Arc::new(StubJudge)),
                consolidator: Some(Arc::new(StubPlanner)),
                ..Models::default()
            })
        })),
        ..ServerConfig::default()
    })
    .expect("Server::new");

    let mut r = axum::Router::new();
    r = srv.mount_health_routes(r);
    r = srv.register_primitive_routes(r);
    r = srv.register_operation_routes(r, "/v1/operations", false);
    let data_router = srv.wrap_router(r);
    let admin_router = srv.build_admin_router();
    (srv, data_router, admin_router)
}

async fn send_json(
    router: &axum::Router,
    method: Method,
    uri: &str,
    bearer: Option<&str>,
    body: Option<JsonValue>,
) -> (StatusCode, JsonValue) {
    let mut builder = Request::builder().method(method).uri(uri);
    if let Some(tok) = bearer {
        builder = builder.header(header::AUTHORIZATION, format!("Bearer {tok}"));
    }
    let req_body = match body {
        Some(v) => {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
            Body::from(serde_json::to_vec(&v).unwrap())
        }
        None => Body::empty(),
    };
    let resp = router
        .clone()
        .oneshot(builder.body(req_body).unwrap())
        .await
        .expect("oneshot");
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 4 << 20)
        .await
        .expect("body bytes");
    let parsed = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| JsonValue::String(String::from_utf8_lossy(&bytes).into_owned()));
    (status, parsed)
}

#[tokio::test]
async fn test_auth_scoped_tokens_isolation_and_revocation() {
    let tmp = TempDir::new();
    let owner_key = "owner-secret-key-0123456789";
    let admin_tok = "admin-secret-token-0123456789abcdef0123456789";
    let (srv, data_router, admin_router) = build_test_router(
        tmp.path.clone(),
        owner_key,
        admin_tok,
        ConsolidationMode::Off,
    );

    // Unauthenticated data-plane call -> 401
    let (st_unauth, _) = send_json(
        &data_router,
        Method::POST,
        "/v1/write",
        None,
        Some(json!({"userId": "alice", "content": "hi"})),
    )
    .await;
    assert_eq!(st_unauth, StatusCode::UNAUTHORIZED);

    // Issue a sources-only restricted token for tenant "alice"
    let (st_issue, issued) = send_json(
        &admin_router,
        Method::POST,
        "/v1/admin/tokens",
        Some(admin_tok),
        Some(json!({
            "userId": "alice",
            "label": "alice-writer",
            "scopes": ["sources"]
        })),
    )
    .await;
    assert_eq!(st_issue, StatusCode::OK, "issue failed: {issued}");
    let raw_token = issued["token"].as_str().expect("issued token");
    let token_id = issued["tokenId"].as_str().expect("tokenId");
    assert!(raw_token.starts_with("hz_u1_"));

    // Restricted token must be rejected with 403 on admin plane
    let (st_adm_forbid, _) = send_json(
        &admin_router,
        Method::GET,
        "/v1/admin/status",
        Some(raw_token),
        None,
    )
    .await;
    assert_eq!(st_adm_forbid, StatusCode::FORBIDDEN);

    // Restricted token writes to bound tenant "alice" (without explicit userId) -> 200
    let (st_w_ok, w_ok) = send_json(
        &data_router,
        Method::POST,
        "/v1/write",
        Some(raw_token),
        Some(json!({"sourceId": "notes", "content": "蓝绿发布只读策略"})),
    )
    .await;
    assert_eq!(st_w_ok, StatusCode::OK, "alice write failed: {w_ok}");

    // Restricted token attempting cross-tenant access to "bob" -> 403
    let (st_cross, _) = send_json(
        &data_router,
        Method::POST,
        "/v1/write",
        Some(raw_token),
        Some(json!({"userId": "bob", "sourceId": "notes", "content": "cross tenant"})),
    )
    .await;
    assert_eq!(st_cross, StatusCode::FORBIDDEN);

    // Sources-only token calling /v1/search (requires views scope) -> 403
    let (st_no_view, _) = send_json(
        &data_router,
        Method::POST,
        "/v1/search",
        Some(raw_token),
        Some(json!({"query": "蓝绿发布"})),
    )
    .await;
    assert_eq!(st_no_view, StatusCode::FORBIDDEN);

    // Restricted token calling /v1/maintain (owner-only!) -> 403
    let (st_no_maint, _) = send_json(
        &data_router,
        Method::POST,
        "/v1/maintain",
        Some(raw_token),
        Some(json!({"opId": "m1", "plan": {}})),
    )
    .await;
    assert_eq!(st_no_maint, StatusCode::FORBIDDEN);

    // Revoke token -> subsequent calls return 401
    let (st_rev, _) = send_json(
        &admin_router,
        Method::DELETE,
        &format!("/v1/admin/tokens?tokenId={token_id}"),
        Some(admin_tok),
        None,
    )
    .await;
    assert_eq!(st_rev, StatusCode::OK);

    let (st_after_rev, _) = send_json(
        &data_router,
        Method::POST,
        "/v1/write",
        Some(raw_token),
        Some(json!({"sourceId": "notes", "content": "after revoke"})),
    )
    .await;
    assert_eq!(st_after_rev, StatusCode::UNAUTHORIZED);

    srv.close().await.expect("close");
}

#[tokio::test]
async fn test_maintain_requires_consolidation_off_and_compose_question_cas() {
    let tmp1 = TempDir::new();
    let owner_key = "maint-owner-key";
    let admin_tok = "admin-secret-token-0123456789abcdef0123456789";

    // Server with ConsolidationMode::OnAdd MUST reject /v1/maintain with 403 maintenance_disabled!
    let (srv_on_add, router_on_add, _) = build_test_router(
        tmp1.path.clone(),
        owner_key,
        admin_tok,
        ConsolidationMode::OnAdd,
    );
    let (st_disabled, body_disabled) = send_json(
        &router_on_add,
        Method::POST,
        "/v1/maintain",
        Some(owner_key),
        Some(json!({
            "userId": "u1",
            "opId": "op-maint-disabled",
            "plan": {"changes": []}
        })),
    )
    .await;
    assert_eq!(st_disabled, StatusCode::FORBIDDEN, "got {body_disabled}");
    assert_eq!(body_disabled["code"], "maintenance_disabled");
    srv_on_add.close().await.expect("close on_add");

    // Server with ConsolidationMode::Off supports /v1/compose (question-* CAS) and /metrics
    let tmp2 = TempDir::new();
    let (srv_off, router_off, admin_off) = build_test_router(
        tmp2.path.clone(),
        owner_key,
        admin_tok,
        ConsolidationMode::Off,
    );

    // Seed and consolidate a record first so thread T1 exists for /v1/compose witness verification
    let doc_text = "灰度策略统一采用蓝绿发布，保留 15 分钟观察窗口。";
    let (st_seed, seed_body) = send_json(
        &router_off,
        Method::POST,
        "/v1/write",
        Some(owner_key),
        Some(json!({
            "userId": "u1",
            "sourceId": "docs",
            "record": {
                "id": "d1",
                "role": "assistant",
                "content": doc_text,
                "position": {"session": "demo", "ordinal": 1}
            }
        })),
    )
    .await;
    assert_eq!(st_seed, StatusCode::OK, "seed write: {seed_body}");
    let chunk_id = seed_body["record"]["chunks"][0]["id"]
        .as_str()
        .expect("chunk id")
        .to_string();

    use sha2::{Digest, Sha256};
    let doc_hash_full = hex::encode(Sha256::digest(doc_text.as_bytes()));
    let doc_hash_32 = doc_hash_full[..32].to_string();

    // Maintain thread T1 against pending source evidence (exact horizon-v1-abi.md flow)
    let (st_maint, maint_body) = send_json(
        &router_off,
        Method::POST,
        "/v1/maintain",
        Some(owner_key),
        Some(json!({
            "userId": "u1",
            "opId": "maintain-u1-1",
            "plan": {
                "evidence": [{
                    "source": "docs",
                    "document": "d1",
                    "hash": doc_hash_full,
                    "start": 0,
                    "end": doc_text.len()
                }],
                "changes": [{
                    "kind": "event",
                    "thread": "new:1",
                    "title": "灰度部署策略",
                    "text": "采用蓝绿发布并保留 15 分钟观察窗口。",
                    "evidence": [0]
                }]
            }
        })),
    )
    .await;
    assert_eq!(st_maint, StatusCode::OK, "maintain: {maint_body}");
    assert_eq!(maint_body["threads"]["new:1"], "T1");
    let hz_thread_id = format!(
        "{}:T1",
        horizon_store::scope_key(horizon_store::Scope::default())
    );

    // Non-question-* ID on /v1/compose must return 400
    let (st_bad_id, _) = send_json(
        &router_off,
        Method::POST,
        "/v1/compose",
        Some(owner_key),
        Some(json!({
            "userId": "u1",
            "action": "compose",
            "id": "summary-1",
            "task": "invalid prefix",
            "evidence": [{"thread": hz_thread_id, "chunk": chunk_id, "hash": doc_hash_32}]
        })),
    )
    .await;
    assert_eq!(st_bad_id, StatusCode::BAD_REQUEST);

    // Valid question-* compose with cited consolidated thread/chunk witness
    let (st_comp, comp_body) = send_json(
        &router_off,
        Method::POST,
        "/v1/compose",
        Some(owner_key),
        Some(json!({
            "userId": "u1",
            "action": "compose",
            "id": "question-deploy",
            "task": "灰度观察窗口是多少？",
            "evidence": [{"thread": hz_thread_id, "chunk": chunk_id, "hash": doc_hash_32}]
        })),
    )
    .await;
    assert_eq!(st_comp, StatusCode::OK, "compose failed: {comp_body}");
    let rev1 = comp_body["revision"]
        .as_str()
        .expect("compose revision")
        .to_string();

    // Read composed question-* view
    let (st_read, read_body) = send_json(
        &router_off,
        Method::POST,
        "/v1/compose",
        Some(owner_key),
        Some(json!({
            "userId": "u1",
            "action": "read",
            "id": "question-deploy"
        })),
    )
    .await;
    assert_eq!(st_read, StatusCode::OK, "compose read failed: {read_body}");
    assert_eq!(read_body["revision"], rev1);

    // Stale CAS revision on compose update (with modified task) -> 409
    let (st_cas, _) = send_json(
        &router_off,
        Method::POST,
        "/v1/compose",
        Some(owner_key),
        Some(json!({
            "userId": "u1",
            "action": "compose",
            "id": "question-deploy",
            "revision": "stale-rev-000",
            "task": "更新后的问题：灰度观察窗口是几分钟？",
            "evidence": [{"thread": hz_thread_id, "chunk": chunk_id, "hash": doc_hash_32}]
        })),
    )
    .await;
    assert_eq!(st_cas, StatusCode::CONFLICT);

    // Delete composed question-* view with matching CAS revision
    let (st_del, _) = send_json(
        &router_off,
        Method::POST,
        "/v1/compose",
        Some(owner_key),
        Some(json!({
            "userId": "u1",
            "action": "delete",
            "id": "question-deploy",
            "revision": rev1
        })),
    )
    .await;
    assert_eq!(st_del, StatusCode::OK);

    // Unscoped POST /v1/search (where "lite-default" source does not exist) must trigger
    // HTTP 409 security_fence_blocked ("unauthorized") on GET /v1/operations/{opId}?includeResult=true!
    let (st_unscoped_search, unscoped_search) = send_json(
        &router_off,
        Method::POST,
        "/v1/search",
        Some(owner_key),
        Some(json!({
            "userId": "u1",
            "opId": "op-unscoped-search-1",
            "query": "观察窗口"
        })),
    )
    .await;
    assert_eq!(st_unscoped_search, StatusCode::OK, "search: {unscoped_search}");
    let (st_fence, fence_body) = send_json(
        &router_off,
        Method::GET,
        "/v1/operations/op-unscoped-search-1?userId=u1&includeResult=true",
        Some(owner_key),
        None,
    )
    .await;
    assert_eq!(st_fence, StatusCode::CONFLICT, "expected 409 fence: {fence_body}");
    assert_eq!(fence_body["code"], "security_fence_blocked");
    assert_eq!(fence_body["reason"], "unauthorized");

    // Populate all 9 dynamic Prometheus metric families and verify /metrics renders every one
    {
        let mut roles = std::collections::BTreeMap::new();
        roles.insert("user".to_string(), 3usize);
        srv_off.record_added_roles(&roles);
        srv_off.note_partly_degraded("u1", &["plan".to_string()]);
        let mut hidden = std::collections::HashMap::new();
        hidden.insert("secret".to_string(), 2usize);
        srv_off.metrics.masked(&hidden);
        srv_off.metrics.record_model_attempt(
            "openai",
            "interactive",
            "ok",
            Duration::from_millis(42),
            true,
            120,
            20,
            35,
            0.0015,
        );
        srv_off
            .metrics
            .reading
            .add("user\0read", 64);
    }

    // Admin metrics endpoint exposes Prometheus metrics
    let (st_metrics, metrics_val) = send_json(
        &admin_off,
        Method::GET,
        "/metrics",
        Some(admin_tok),
        None,
    )
    .await;
    assert_eq!(st_metrics, StatusCode::OK);
    let metrics_text = metrics_val.as_str().unwrap_or_default();
    for expected_family in [
        "mnemon_aml_requests_total{code=\"200\",route=",
        "mnemon_aml_request_duration_seconds_bucket{route=\"add\",le=\"+Inf\"}",
        "mnemon_aml_search_partial_total{stage=\"plan\"} 1",
        "mnemon_aml_search_masked_total{kind=\"secret\"} 2",
        "mnemon_aml_model_attempts_total{class=\"interactive\",kind=\"openai\",outcome=\"ok\"} 1",
        "mnemon_aml_model_attempt_seconds_bucket{class=\"interactive\",kind=\"openai\",le=\"+Inf\"} 1",
        "mnemon_aml_model_attempt_seconds_count{class=\"interactive\",kind=\"openai\"} 1",
        "mnemon_aml_model_retries_total{kind=\"openai\"} 1",
        "mnemon_aml_model_spend_total{class=\"interactive\",kind=\"openai\"}",
        "mnemon_aml_model_tokens_total{class=\"interactive\",kind=\"openai\",type=\"input\"} 120",
        "mnemon_aml_model_tokens_total{class=\"interactive\",kind=\"openai\",type=\"cached\"} 20",
        "mnemon_aml_model_tokens_total{class=\"interactive\",kind=\"openai\",type=\"output\"} 35",
        "mnemon_aml_add_messages_total{role=\"user\"} 3",
        "mnemon_aml_consolidation_read_units_total{outcome=\"read\",role=\"user\"} 64",
    ] {
        assert!(
            metrics_text.contains(expected_family),
            "expected {expected_family} in /metrics:\n{metrics_text}"
        );
    }

    srv_off.close().await.expect("close off");
}

#[tokio::test]
async fn test_sse_events_tenant_filtering() {
    let tmp = TempDir::new();
    let owner_key = "sse-owner-key";
    let admin_tok = "admin-secret-token-0123456789abcdef0123456789";
    let (srv, data_router, admin_router) = build_test_router(
        tmp.path.clone(),
        owner_key,
        admin_tok,
        ConsolidationMode::Off,
    );

    // Bind a real ephemeral TCP port to stream SSE
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().unwrap();
    let shutdown = horizon_workspace::scheduler::tokio_util_cancel::CancelToken::new();
    let shutdown_srv = shutdown.clone();
    let router_bg = data_router.clone();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router_bg)
            .with_graceful_shutdown(async move {
                shutdown_srv.cancelled().await;
            })
            .await;
    });

    // Sources-only token cannot connect to /v1/events (requires views scope) -> 403
    let (_, issued_sources_only) = send_json(
        &admin_router,
        Method::POST,
        "/v1/admin/tokens",
        Some(admin_tok),
        Some(json!({"userId": "alice", "scopes": ["sources"]})),
    )
    .await;
    let sources_only_tok = issued_sources_only["token"].as_str().unwrap().to_string();

    // Issue a restricted token for "alice" with views + sources scopes
    let (_, issued_alice) = send_json(
        &admin_router,
        Method::POST,
        "/v1/admin/tokens",
        Some(admin_tok),
        Some(json!({"userId": "alice", "scopes": ["views", "sources"]})),
    )
    .await;
    let alice_tok = issued_alice["token"].as_str().unwrap().to_string();

    let http_client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("client");

    let denied_sse = http_client
        .get(format!("http://{addr}/v1/events"))
        .header("Authorization", format!("Bearer {sources_only_tok}"))
        .send()
        .await
        .expect("connect denied SSE");
    assert_eq!(denied_sse.status(), reqwest::StatusCode::FORBIDDEN);

    let mut sse_resp = http_client
        .get(format!("http://{addr}/v1/events"))
        .header("Authorization", format!("Bearer {alice_tok}"))
        .send()
        .await
        .expect("connect SSE");
    assert_eq!(sse_resp.status(), reqwest::StatusCode::OK);

    // Read initial ": connected" comment frame
    let first_chunk = tokio::time::timeout(Duration::from_secs(3), sse_resp.chunk())
        .await
        .expect("first SSE chunk timeout")
        .expect("first SSE chunk err")
        .expect("first SSE chunk some");
    assert!(
        String::from_utf8_lossy(&first_chunk).contains("connected"),
        "expected connected preamble"
    );

    // Write to "bob" -> alice MUST NOT receive bob's event; then write to "alice" -> alice receives it!
    let _ = send_json(
        &data_router,
        Method::POST,
        "/v1/write",
        Some(owner_key),
        Some(json!({
            "userId": "bob",
            "sourceId": "bob-secret-src",
            "locator": "loc-bob-1",
            "content": "bob private data"
        })),
    )
    .await;

    let _ = send_json(
        &data_router,
        Method::POST,
        "/v1/write",
        Some(owner_key),
        Some(json!({
            "userId": "alice",
            "sourceId": "alice-notes",
            "locator": "loc-alice-1",
            "content": "alice event data"
        })),
    )
    .await;

    let mut collected = String::new();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    while tokio::time::Instant::now() < deadline {
        if let Ok(Ok(Some(ch))) =
            tokio::time::timeout(Duration::from_millis(400), sse_resp.chunk()).await
        {
            collected.push_str(&String::from_utf8_lossy(&ch));
            if collected.contains("alice-notes") {
                break;
            }
        }
    }
    assert!(
        collected.contains("source_updated") && collected.contains("alice-notes"),
        "expected alice's source_updated SSE event, got: {collected}"
    );
    assert!(
        !collected.contains("bob-secret-src"),
        "alice SSE stream leaked bob's event: {collected}"
    );

    drop(sse_resp);
    shutdown.cancel();
    let _ = server_task.await;
    srv.close().await.expect("close");
}

#[tokio::test]
async fn test_maintain_succeeds_beyond_160k_unconsolidated_source_backlog() {
    let tmp = TempDir::new();
    let owner_key = "maint-large-owner-key";
    let admin_tok = "admin-secret-token-0123456789abcdef0123456789";
    let (srv, router, _) = build_test_router(
        tmp.path.clone(),
        owner_key,
        admin_tok,
        ConsolidationMode::Off,
    );

    for idx in 0..38usize {
        let mut msg = String::new();
        for line in 0..10usize {
            msg.push_str(&format!("backlog-{idx}-{line}: {}\n", "a".repeat(500)));
        }
        let (st, body) = send_json(
            &router,
            Method::POST,
            "/v1/write",
            Some(owner_key),
            Some(json!({
                "userId": "u-large",
                "sourceId": "long-session",
                "record": {
                    "id": format!("m-{idx:03}"),
                    "role": "assistant",
                    "content": msg,
                    "eventAt": "2026-12-21T10:00:00Z",
                    "position": {"session": "s-large", "ordinal": idx + 1}
                }
            })),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "backlog write {idx}: {body}");
    }

    let mut tail_doc = String::new();
    for line in 0..24usize {
        tail_doc.push_str(&format!("target-line-{line}: {}\n", "b".repeat(530)));
    }
    let (st_tail, body_tail) = send_json(
        &router,
        Method::POST,
        "/v1/write",
        Some(owner_key),
        Some(json!({
            "userId": "u-large",
            "sourceId": "long-session",
            "record": {
                "id": "m-target",
                "role": "assistant",
                "content": tail_doc,
                "eventAt": "2026-12-21T12:00:00Z",
                "position": {"session": "s-large", "ordinal": 99}
            }
        })),
    )
    .await;
    assert_eq!(st_tail, StatusCode::OK, "tail write: {body_tail}");

    use sha2::{Digest, Sha256};
    let tail_hash = hex::encode(Sha256::digest(tail_doc.as_bytes()));
    let (st_maint, maint_body) = send_json(
        &router,
        Method::POST,
        "/v1/maintain",
        Some(owner_key),
        Some(json!({
            "userId": "u-large",
            "opId": "op-maint-beyond-160k",
            "plan": {
                "evidence": [{
                    "source": "long-session",
                    "document": "m-target",
                    "hash": tail_hash,
                    "start": 0,
                    "end": tail_doc.len()
                }],
                "changes": [{
                    "kind": "event",
                    "thread": "new:1",
                    "title": "长会话定向证据维护",
                    "text": "即使同源存在超过 160k 未整理消息，定向引用依然精确落库。",
                    "evidence": [0]
                }]
            }
        })),
    )
    .await;
    assert_eq!(st_maint, StatusCode::OK, "maintain beyond 160k failed: {maint_body}");
    assert_eq!(maint_body["threads"]["new:1"], "T1");

    srv.close().await.expect("close");
}

#[tokio::test]
async fn concurrent_v1_write_search_compose_read_and_idempotency_replay() {
    let tmp = TempDir::new();
    let data_root = tmp.path.join("data");
    fs::create_dir_all(&data_root).expect("mkdir");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&data_root, fs::Permissions::from_mode(0o700)).expect("chmod 0700");
    }

    let owner_key = "concurrent-fastpath-admin-secret";
    let mut mem_cfg = default_memory_config();
    mem_cfg.allow_model_free = true;
    let srv = Server::new(ServerConfig {
        data_root,
        memory_config: mem_cfg,
        auth_key: owner_key.to_string(),
        admin_token: "admin-token-at-least-thirty-two-bytes-long".to_string(),
        consolidation: ConsolidationMode::Off,
        silent_logs: true,
        models_builder: None,
        ..ServerConfig::default()
    })
    .expect("Server::new");

    let mut r = axum::Router::new();
    r = srv.mount_health_routes(r);
    r = srv.register_primitive_routes(r);
    r = srv.register_operation_routes(r, "/v1/operations", false);
    let router = srv.wrap_router(r);

    // Warm tenant and seed record for /v1/maintain + /v1/compose
    let seed_text = "seed document for concurrent coalesced write and search fast paths";
    let (st_seed, seed_body) = send_json(
        &router,
        Method::POST,
        "/v1/write",
        Some(owner_key),
        Some(json!({
            "userId": "u-conc",
            "sourceId": "notes",
            "record": {
                "id": "doc-seed",
                "role": "assistant",
                "content": seed_text,
                "position": {"session": "s-conc", "ordinal": 1}
            }
        })),
    )
    .await;
    assert_eq!(st_seed, StatusCode::OK, "seed write: {seed_body}");
    let seed_chunk_id = seed_body["record"]["chunks"][0]["id"]
        .as_str()
        .expect("seed chunk id")
        .to_string();

    // 1. 8-way concurrent POST /v1/write (4 with explicit opId, 4 without opId)
    let mut write_handles = Vec::with_capacity(8);
    for idx in 0..8usize {
        let r = router.clone();
        write_handles.push(tokio::spawn(async move {
            let mut body = json!({
                "userId": "u-conc",
                "sourceId": "notes",
                "record": {
                    "id": format!("doc-c-{idx}"),
                    "role": "assistant",
                    "content": format!("concurrent batch record alpha_{idx} shared_term_omega"),
                    "position": {"session": "s-conc", "ordinal": idx + 2}
                }
            });
            if idx < 4 {
                body["opId"] = json!(format!("op-write-c-{idx}"));
            }
            send_json(&r, Method::POST, "/v1/write", Some(owner_key), Some(body)).await
        }));
    }
    for (idx, h) in write_handles.into_iter().enumerate() {
        let (st, body) = h.await.expect("write task");
        assert_eq!(st, StatusCode::OK, "concurrent write {idx} failed: {body}");
        assert_eq!(body["record"]["id"], format!("doc-c-{idx}"));
    }

    // Verify receipt replay & digest mismatch on explicit write opIds
    let (st_rep, rep_body) = send_json(
        &router,
        Method::POST,
        "/v1/write",
        Some(owner_key),
        Some(json!({
            "userId": "u-conc",
            "sourceId": "notes",
            "opId": "op-write-c-0",
            "record": {
                "id": "doc-c-0",
                "role": "assistant",
                "content": "concurrent batch record alpha_0 shared_term_omega",
                "position": {"session": "s-conc", "ordinal": 2}
            }
        })),
    )
    .await;
    assert_eq!(st_rep, StatusCode::OK, "write replay failed: {rep_body}");
    assert_eq!(rep_body["opId"], "op-write-c-0");

    let (st_conflict, _) = send_json(
        &router,
        Method::POST,
        "/v1/write",
        Some(owner_key),
        Some(json!({
            "userId": "u-conc",
            "sourceId": "notes",
            "opId": "op-write-c-0",
            "record": {
                "id": "doc-c-0",
                "role": "assistant",
                "content": "MUTATED CONTENT MUST CONFLICT",
                "position": {"session": "s-conc", "ordinal": 2}
            }
        })),
    )
    .await;
    assert_eq!(st_conflict, StatusCode::CONFLICT);

    // 2. 8-way concurrent POST /v1/search (4 with explicit opId, 4 without opId)
    let mut search_handles = Vec::with_capacity(8);
    for idx in 0..8usize {
        let r = router.clone();
        search_handles.push(tokio::spawn(async move {
            let mut body = json!({
                "userId": "u-conc",
                "sourceIds": ["notes"],
                "query": format!("alpha_{idx} shared_term_omega"),
                "topK": 5
            });
            if idx < 4 {
                body["opId"] = json!(format!("op-search-c-{idx}"));
            }
            send_json(&r, Method::POST, "/v1/search", Some(owner_key), Some(body)).await
        }));
    }
    let mut search_op_ids = Vec::with_capacity(8);
    for (idx, h) in search_handles.into_iter().enumerate() {
        let (st, body) = h.await.expect("search task");
        assert_eq!(st, StatusCode::OK, "concurrent search {idx} failed: {body}");
        assert_eq!(body["mode"], "lexical-only");
        assert_eq!(body["noEvidence"], false);
        let got_op = body["opId"].as_str().expect("opId").to_string();
        if idx < 4 {
            assert_eq!(got_op, format!("op-search-c-{idx}"));
        }
        search_op_ids.push(got_op);
    }

    // Verify all 8 search operations are durable & pass deliverable verification via GET /v1/operations/{opId}
    for op_id in &search_op_ids {
        let (st_op, op_body) = send_json(
            &router,
            Method::GET,
            &format!("/v1/operations/{op_id}?userId=u-conc&includeResult=true"),
            Some(owner_key),
            None,
        )
        .await;
        assert_eq!(st_op, StatusCode::OK, "GET operation {op_id} failed: {op_body}");
        assert_eq!(op_body["state"], "succeeded");
    }

    // Verify explicit search opId replay & conflict
    let (st_srep, srep_body) = send_json(
        &router,
        Method::POST,
        "/v1/search",
        Some(owner_key),
        Some(json!({
            "userId": "u-conc",
            "sourceIds": ["notes"],
            "opId": "op-search-c-1",
            "query": "alpha_1 shared_term_omega",
            "topK": 5
        })),
    )
    .await;
    assert_eq!(st_srep, StatusCode::OK, "search replay failed: {srep_body}");
    assert_eq!(srep_body["opId"], "op-search-c-1");

    let (st_sconf, _) = send_json(
        &router,
        Method::POST,
        "/v1/search",
        Some(owner_key),
        Some(json!({
            "userId": "u-conc",
            "sourceIds": ["notes"],
            "opId": "op-search-c-1",
            "query": "DIFFERENT QUERY MUST CONFLICT",
            "topK": 5
        })),
    )
    .await;
    assert_eq!(st_sconf, StatusCode::CONFLICT);

    // 3. Atomic /v1/maintain + /v1/compose, then 8-way concurrent zero-hop compose read + resolve
    use sha2::{Digest, Sha256};
    let seed_hash_full = hex::encode(Sha256::digest(seed_text.as_bytes()));
    let seed_hash_32 = seed_hash_full[..32].to_string();
    let (st_maint, maint_body) = send_json(
        &router,
        Method::POST,
        "/v1/maintain",
        Some(owner_key),
        Some(json!({
            "userId": "u-conc",
            "opId": "op-maint-conc-1",
            "plan": {
                "evidence": [{
                    "source": "notes",
                    "document": "doc-seed",
                    "hash": seed_hash_full,
                    "start": 0,
                    "end": seed_text.len()
                }],
                "changes": [{
                    "kind": "event",
                    "thread": "new:1",
                    "title": "Concurrent Fast Path Verification",
                    "text": "Coalesced write and search fast paths verified.",
                    "evidence": [0]
                }]
            }
        })),
    )
    .await;
    assert_eq!(st_maint, StatusCode::OK, "maintain failed: {maint_body}");
    let hz_thread_id = format!(
        "{}:T1",
        horizon_store::scope_key(horizon_store::Scope::default())
    );

    let (st_comp, comp_body) = send_json(
        &router,
        Method::POST,
        "/v1/compose",
        Some(owner_key),
        Some(json!({
            "userId": "u-conc",
            "action": "compose",
            "id": "question-conc",
            "task": "Are fast paths verified?",
            "evidence": [{"thread": hz_thread_id, "chunk": seed_chunk_id.clone(), "hash": seed_hash_32}]
        })),
    )
    .await;
    assert_eq!(st_comp, StatusCode::OK, "compose failed: {comp_body}");

    let mut read_handles = Vec::with_capacity(8);
    for idx in 0..8usize {
        let r = router.clone();
        let rec_id = seed_chunk_id.clone();
        read_handles.push(tokio::spawn(async move {
            if idx % 2 == 0 {
                send_json(
                    &r,
                    Method::POST,
                    "/v1/compose",
                    Some(owner_key),
                    Some(json!({
                        "userId": "u-conc",
                        "action": "read",
                        "id": "question-conc"
                    })),
                )
                .await
            } else {
                send_json(
                    &r,
                    Method::POST,
                    "/v1/resolve",
                    Some(owner_key),
                    Some(json!({
                        "userId": "u-conc",
                        "chunkIds": [rec_id]
                    })),
                )
                .await
            }
        }));
    }
    for (idx, h) in read_handles.into_iter().enumerate() {
        let (st, body) = h.await.expect("read/resolve task");
        assert_eq!(st, StatusCode::OK, "concurrent read/resolve {idx} failed: {body}");
    }

    srv.close().await.expect("close");
}
