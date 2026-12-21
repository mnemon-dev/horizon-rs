use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use horizon_api::{Server, ServerConfig};
use horizon_llm::{CallContext, Completer, Decider, LlmError, Models, Question, Usage};
use horizon_retrieve::ViewConfig;
use horizon_store::HORIZON_DB_NAME;
use horizon_workspace::{default_memory_config, user_key};
use rusqlite::Connection;
use serde_json::{json, Value as JsonValue};
use sha2::{Digest, Sha256};
use uuid::Uuid;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("hz-api-test-{}", Uuid::new_v4()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct ApiJudge {
    calls: AtomicI64,
}

impl ApiJudge {
    fn new() -> Self {
        Self {
            calls: AtomicI64::new(0),
        }
    }
}

impl Decider for ApiJudge {
    fn decide(
        &self,
        _ctx: &CallContext,
        _state: &JsonValue,
        questions: &HashMap<String, Question>,
    ) -> Result<(HashMap<String, f64>, Usage), LlmError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let mut out = HashMap::with_capacity(questions.len());
        for k in questions.keys() {
            out.insert(k.clone(), if k.starts_with('s') { 0.0 } else { 0.9 });
        }
        Ok((out, Usage::default()))
    }
}

struct ApiPlanner {
    calls: AtomicI64,
}

impl ApiPlanner {
    fn new() -> Self {
        Self {
            calls: AtomicI64::new(0),
        }
    }
}

impl Completer for ApiPlanner {
    fn complete(
        &self,
        _ctx: &CallContext,
        system: &str,
        prompt: &str,
    ) -> Result<(String, Usage), LlmError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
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
                r#"{{"events":[{{"thread":"new: 灰度上线","date":"2026/12/05","text":"确认灰度比例为 10% 并使用只读 ed25519 Deploy Key","entities":["灰度","SSH"],"records":["{rec_id}"]}}],"facts":[{{"key":"灰度比例","value":"10%","date":"2026/12/05","entities":["灰度"],"records":["{rec_id}"],"conflict":false}}],"directives":[{{"text":"CI 自动化发版一律使用只读 Deploy Key","date":"2026/12/05","records":["{rec_id}"]}}]}}"#
            );
            return Ok((reply, Usage::default()));
        }
        Ok((
            r#"{"needs":[{"text":"灰度 SSH","all":false,"queries":["10%","ed25519"],"anchors":[]}]}"#
                .to_string(),
            Usage::default(),
        ))
    }

    fn supports_complete_with(&self) -> bool {
        true
    }
}

async fn do_req(
    srv: &Server,
    method: Method,
    path: &str,
    body: Option<JsonValue>,
    bearer: Option<&str>,
) -> (StatusCode, JsonValue) {
    let mut builder = Request::builder().method(method).uri(path);
    if let Some(tok) = bearer {
        if !tok.is_empty() {
            builder = builder.header(header::AUTHORIZATION, format!("Bearer {tok}"));
        }
    }
    let req_body = match body {
        Some(v) => {
            builder = builder
                .header(header::CONTENT_TYPE, "application/json");
            Body::from(serde_json::to_vec(&v).unwrap())
        }
        None => Body::empty(),
    };
    let resp = srv.dispatch(builder.body(req_body).unwrap()).await;
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 8 << 20)
        .await
        .unwrap();
    let val = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| JsonValue::String(String::from_utf8_lossy(&bytes).into_owned()));
    (status, val)
}

#[tokio::test]
async fn test_converged_v2_contract_and_retired_routes_in_full_and_lite_modes() {
    for runtime_mode in ["full", "lite"] {
        let tmp = TempDir::new();
        let auth_key = "converged-v2-key";
        let admin_token = "api-admin-token-0123456789abcdef0123456789";
        let planner = Arc::new(ApiPlanner::new());
        let judge = Arc::new(ApiJudge::new());

        let mut mem_cfg = default_memory_config();
        mem_cfg.view = Some(ViewConfig {
            max_items: 50,
            max_characters: 120_000,
            ..ViewConfig::default()
        });

        let p_cl = Arc::clone(&planner);
        let j_cl = Arc::clone(&judge);
        let srv = Server::new(ServerConfig {
            data_root: tmp.path.clone(),
            auth_key: auth_key.to_string(),
            admin_token: admin_token.to_string(),
            memory_config: mem_cfg,
            runtime_mode: runtime_mode.to_string(),
            silent_logs: true,
            models_builder: Some(Arc::new(move |_| {
                Ok(Models {
                    planner: Some(Arc::clone(&p_cl) as Arc<dyn Completer>),
                    judge: Some(Arc::clone(&j_cl) as Arc<dyn Decider>),
                    consolidator: Some(Arc::clone(&p_cl) as Arc<dyn Completer>),
                    ..Models::default()
                })
            })),
            ..ServerConfig::default()
        })
        .expect("Server::new");

        // All retired routes MUST return 404 in BOTH full and lite modes!
        for retired in [
            "/add",
            "/search",
            "/v1/sql",
            "/v1/query",
            "/v1/add",
            "/v1/sources/register",
            "/v1/sources/put",
            "/v1/sources/sync",
            "/v1/sources/consolidate",
            "/v1/views/subscribe",
            "/v1/views/subscriptions",
            "/v1/views/ack-delivery",
            "/v1/views/build",
            "/v1/views/read",
            "/v1/views/list",
            "/v1/workspace/timeline",
            "/v1/workspace/discover",
            "/v1/citations/resolve",
        ] {
            let (st, body) = do_req(
                &srv,
                Method::POST,
                retired,
                Some(json!({"userId": "u1"})),
                Some(auth_key),
            )
            .await;
            assert_eq!(
                st,
                StatusCode::NOT_FOUND,
                "mode={runtime_mode} route={retired} expected 404, got {st} {body}"
            );
        }

        // Health, Ready, Operations, Admin status
        let (st_h, _) = do_req(&srv, Method::GET, "/health", None, None).await;
        assert_eq!(st_h, StatusCode::OK);
        let (st_root, _) = do_req(&srv, Method::GET, "/", None, None).await;
        assert_eq!(st_root, StatusCode::OK);
        let (st_r, _) = do_req(&srv, Method::GET, "/ready", None, None).await;
        assert_eq!(st_r, StatusCode::OK);
        let (st_op404, _) =
            do_req(&srv, Method::GET, "/v1/operations/op-none", None, Some(auth_key)).await;
        assert_eq!(st_op404, StatusCode::NOT_FOUND);
        let (st_adm_ok, _) =
            do_req(&srv, Method::GET, "/v1/admin/status", None, Some(admin_token)).await;
        assert_eq!(st_adm_ok, StatusCode::OK);
        let (st_adm_401, _) =
            do_req(&srv, Method::GET, "/v1/admin/status", None, Some(auth_key)).await;
        assert_eq!(st_adm_401, StatusCode::UNAUTHORIZED);

        // Write + idempotent retry -> Consolidate -> Search -> Resolve
        let write_body = json!({
            "userId": "u1",
            "sourceId": "ws-alpha",
            "id": "canary-doc-1",
            "opId": "op-write-canary-1",
            "role": "user",
            "locator": "session://codex/s-alpha#user/m1",
            "content": "最终拍板：灰度比例确定为 10% 上线，主干切换为只读 ed25519 Deploy Key。",
            "eventAt": "2026-12-05T10:00:00Z",
        });
        let (st_w1, w1) = do_req(
            &srv,
            Method::POST,
            "/v1/write",
            Some(write_body.clone()),
            Some(auth_key),
        )
        .await;
        assert_eq!(st_w1, StatusCode::OK, "write failed: {w1}");
        let (st_w2, w2) = do_req(
            &srv,
            Method::POST,
            "/v1/write",
            Some(write_body),
            Some(auth_key),
        )
        .await;
        assert_eq!(st_w2, StatusCode::OK, "idempotent write retry failed: {w2}");

        let chunk_id = w1["records"][0]["chunks"][0]["id"]
            .as_str()
            .or_else(|| w1["records"][0]["id"].as_str())
            .expect("chunk or record id")
            .to_string();

        let (st_op, _) = do_req(
            &srv,
            Method::GET,
            "/v1/operations/op-write-canary-1",
            None,
            Some(auth_key),
        )
        .await;
        assert_eq!(st_op, StatusCode::OK);

        let (st_op_post, _) = do_req(
            &srv,
            Method::POST,
            "/v1/operations/get",
            Some(json!({"userId": "u1", "opId": "op-write-canary-1"})),
            Some(auth_key),
        )
        .await;
        assert_eq!(st_op_post, StatusCode::OK);

        let (st_c, c_resp) = do_req(
            &srv,
            Method::POST,
            "/v1/consolidate",
            Some(json!({"userId": "u1", "sourceId": "ws-alpha"})),
            Some(auth_key),
        )
        .await;
        assert_eq!(st_c, StatusCode::OK, "consolidate failed: {c_resp}");

        let (st_s, s_resp) = do_req(
            &srv,
            Method::POST,
            "/v1/search",
            Some(json!({"userId": "u1", "query": "灰度 10% ed25519"})),
            Some(auth_key),
        )
        .await;
        assert_eq!(st_s, StatusCode::OK, "search failed: {s_resp}");

        let (st_res, res_resp) = do_req(
            &srv,
            Method::POST,
            "/v1/resolve",
            Some(json!({"userId": "u1", "chunkIds": [chunk_id]})),
            Some(auth_key),
        )
        .await;
        assert_eq!(st_res, StatusCode::OK, "resolve failed: {res_resp}");

        // Verify horizon.db SQLite tables & hz_* projections
        let db_path = tmp
            .path
            .join("users")
            .join(user_key("u1"))
            .join(HORIZON_DB_NAME);
        let conn = Connection::open(&db_path).expect("open horizon.db");
        for retired_tbl in ["view_subscriptions", "view_deliveries"] {
            let cnt: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?1",
                    [retired_tbl],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(cnt, 0, "retired table {retired_tbl} must not exist");
        }
        for hz_tbl in [
            "hz_records",
            "hz_chunks",
            "hz_threads",
            "hz_events",
            "hz_facts",
            "hz_directives",
            "hz_evidence",
        ] {
            let cnt: i64 = conn
                .query_row(&format!("SELECT COUNT(*) FROM {hz_tbl}"), [], |r| r.get(0))
                .unwrap();
            assert!(cnt > 0, "expected non-empty {hz_tbl}, got {cnt}");
        }

        srv.close().await.expect("close");
    }
}

#[tokio::test]
async fn test_primitive_write_long_shared_prefix_locators_and_hash_checks() {
    let tmp = TempDir::new();
    let auth_key = "primitives-loc-key";
    let planner = Arc::new(ApiPlanner::new());
    let judge = Arc::new(ApiJudge::new());
    let srv = Server::new(ServerConfig {
        data_root: tmp.path.clone(),
        auth_key: auth_key.to_string(),
        memory_config: default_memory_config(),
        silent_logs: true,
        models_builder: Some(Arc::new(move |_| {
            Ok(Models {
                planner: Some(Arc::clone(&planner) as Arc<dyn Completer>),
                judge: Some(Arc::clone(&judge) as Arc<dyn Decider>),
                consolidator: Some(Arc::clone(&planner) as Arc<dyn Completer>),
                ..Models::default()
            })
        })),
        ..ServerConfig::default()
    })
    .expect("Server::new");

    // Content hash mismatch -> 400
    let (st_bad_hash, _) = do_req(
        &srv,
        Method::POST,
        "/v1/write",
        Some(json!({
            "userId": "u-prim",
            "sourceId": "codex-main",
            "id": "doc-1",
            "content": "主干流水线切换为只读 ed25519 Deploy Key",
            "contentHash": "00000000000000000000000000000000",
        })),
        Some(auth_key),
    )
    .await;
    assert_eq!(st_bad_hash, StatusCode::BAD_REQUEST);

    let prefix = format!(
        "session://codex/{}",
        "deeply-nested-workspace-path-prefix-".repeat(4)
    );
    assert!(prefix.len() > 120);

    let mut batch = Vec::with_capacity(11);
    for i in 0..11 {
        let mut content = format!("第 {i} 条消息：评测中途叫停后继续跑完。");
        if i < 3 {
            content = format!("\n  {content} \t\n");
        }
        let sum = Sha256::digest(content.as_bytes());
        batch.push(json!({
            "role": "user",
            "locator": format!("{prefix}#msg-{i:02}"),
            "content": content,
            "contentHash": hex::encode(sum),
            "eventAt": format!("2026-10-14T14:{i:02}:00Z"),
        }));
    }

    let (st_w, resp) = do_req(
        &srv,
        Method::POST,
        "/v1/write",
        Some(json!({
            "userId": "u-long-loc",
            "sourceId": "ws-reversal",
            "records": batch,
        })),
        Some(auth_key),
    )
    .await;
    assert_eq!(st_w, StatusCode::OK, "batch write failed: {resp}");
    assert_eq!(resp["written"], 11);
    let recs = resp["records"].as_array().expect("records array");
    assert_eq!(recs.len(), 11);
    let mut seen = std::collections::HashSet::new();
    for rec in recs {
        let id = rec["id"].as_str().expect("id");
        assert!(!id.is_empty() && seen.insert(id.to_string()));
    }

    let (st_replay, _) = do_req(
        &srv,
        Method::POST,
        "/v1/write",
        Some(json!({
            "userId": "u-long-loc",
            "sourceId": "ws-reversal",
            "records": batch,
        })),
        Some(auth_key),
    )
    .await;
    assert_eq!(st_replay, StatusCode::OK);

    srv.close().await.expect("close");
}

#[tokio::test]
async fn test_write_backfills_pending_session_position() {
    for mode in ["append", "replace"] {
        run_position_repair_case(mode).await;
    }
}

async fn run_position_repair_case(mode: &str) {
    let tmp = TempDir::new();
    let key = "session-position-test";
    let judge = Arc::new(ApiJudge::new());
    let planner = Arc::new(ApiPlanner::new());

    let open_srv = || {
        let p = Arc::clone(&planner);
        let j = Arc::clone(&judge);
        Server::new(ServerConfig {
            data_root: tmp.path.clone(),
            auth_key: key.to_string(),
            memory_config: default_memory_config(),
            silent_logs: true,
            models_builder: Some(Arc::new(move |_| {
                Ok(Models {
                    planner: Some(Arc::clone(&p) as Arc<dyn Completer>),
                    judge: Some(Arc::clone(&j) as Arc<dyn Decider>),
                    consolidator: Some(Arc::clone(&p) as Arc<dyn Completer>),
                    ..Models::default()
                })
            })),
            ..ServerConfig::default()
        })
        .expect("Server::new")
    };

    let mut srv = open_srv();

    let post = |s: Server, route: &'static str, mut body: JsonValue, want: u16| async move {
        body.as_object_mut()
            .unwrap()
            .insert("userId".to_string(), JsonValue::String("tenant".to_string()));
        let (st, out) = do_req(&s, Method::POST, &format!("/v1/{route}"), Some(body.clone()), Some(key)).await;
        assert_eq!(
            st.as_u16(),
            want,
            "mode={mode} route={route} op={:?}: got {st}, want {want}: {out}",
            body.get("opId")
        );
        out
    };

    let text = "周五验收。".repeat(3000);
    let hash = hex::encode(Sha256::digest(text.as_bytes()));
    let mut record = json!({
        "id": "m1",
        "role": "user",
        "content": text,
        "locator": "session://agent/s1#user/m1",
        "eventAt": "2026-12-01T10:00:00Z",
        "contentHash": hash,
    });

    let initial_resp = post(
        srv.clone(),
        "write",
        json!({"sourceId": "demo", "opId": "before", "writeMode": mode, "records": [record.clone()]}),
        200,
    )
    .await;
    let initial = initial_resp["record"].clone();

    srv.close().await.unwrap();
    srv = open_srv();

    let mut pos = json!({"session": "s1", "turn": "q1", "ordinal": 1});
    record["position"] = pos.clone();

    // Changed payload under existing opId -> 409
    post(
        srv.clone(),
        "write",
        json!({"sourceId": "demo", "opId": "before", "writeMode": mode, "records": [record.clone()]}),
        409,
    )
    .await;

    record["ifVersion"] = json!("stale");
    post(
        srv.clone(),
        "write",
        json!({"sourceId": "demo", "opId": "stale", "writeMode": mode, "records": [record.clone()]}),
        409,
    )
    .await;

    record.as_object_mut().unwrap().remove("ifVersion");
    record["contentHash"] = json!("0".repeat(64));
    post(
        srv.clone(),
        "write",
        json!({"sourceId": "demo", "opId": "bad-hash", "writeMode": mode, "records": [record.clone()]}),
        400,
    )
    .await;

    record["contentHash"] = json!(hash);
    record.as_object_mut().unwrap().remove("locator");
    record.as_object_mut().unwrap().remove("eventAt");
    record["ifVersion"] = initial["version"].clone();

    let fixed = post(
        srv.clone(),
        "write",
        json!({"sourceId": "demo", "opId": "repair", "writeMode": mode, "records": [record.clone()]}),
        200,
    )
    .await;
    let doc = fixed["record"].clone();
    assert_eq!(fixed["unchanged"], false);
    assert_eq!(fixed["replaced"], false);
    assert_ne!(doc["version"], initial["version"]);
    assert_eq!(doc["generation"], initial["generation"]);
    assert_eq!(doc["content"], text);
    assert_eq!(doc["locator"], initial["locator"]);
    assert_eq!(doc["eventAt"], initial["eventAt"]);

    let old_chunks = initial["chunks"].as_array().unwrap();
    let new_chunks = doc["chunks"].as_array().unwrap();
    assert!(new_chunks.len() >= 2 && new_chunks.len() == old_chunks.len());
    for (before, after) in old_chunks.iter().zip(new_chunks.iter()) {
        assert_eq!(before["id"], after["id"]);
        assert_ne!(before["hash"], after["hash"]);
    }

    srv.close().await.unwrap();
    srv = open_srv();

    let replayed = post(
        srv.clone(),
        "write",
        json!({"sourceId": "demo", "opId": "repair", "writeMode": mode, "records": [record.clone()]}),
        200,
    )
    .await;
    assert_eq!(replayed["replayed"], true);
    assert_eq!(replayed["revision"], fixed["revision"]);

    record.as_object_mut().unwrap().remove("ifVersion");
    let again = post(
        srv.clone(),
        "write",
        json!({"sourceId": "demo", "opId": "again", "writeMode": mode, "records": [record.clone()]}),
        200,
    )
    .await;
    assert_eq!(again["unchanged"], true);
    assert_eq!(again["record"]["version"], doc["version"]);

    pos["ordinal"] = json!(2);
    record["position"] = pos.clone();
    post(
        srv.clone(),
        "write",
        json!({
            "sourceId": "demo",
            "opId": "conflict",
            "writeMode": mode,
            "records": [{"id": "unrelated", "content": "do not persist"}, record.clone()]
        }),
        409,
    )
    .await;

    pos["ordinal"] = json!(1);
    record["position"] = pos.clone();
    let unch = post(
        srv.clone(),
        "write",
        json!({"sourceId": "demo", "opId": "unchanged", "writeMode": mode, "records": [record.clone()]}),
        200,
    )
    .await;
    assert_eq!(unch["revision"], fixed["revision"]);

    let witness = json!({
        "source": "demo",
        "document": "m1",
        "hash": hash,
        "start": 0,
        "end": text.len(),
    });
    let change = json!({
        "kind": "event",
        "thread": "new:1",
        "title": "验收",
        "text": "周五验收",
        "evidence": [0],
    });
    let maint = post(
        srv.clone(),
        "maintain",
        json!({"opId": "apply", "plan": {"evidence": [witness], "changes": [change]}}),
        200,
    )
    .await;
    assert_eq!(maint["threads"]["new:1"], "T1");

    srv.close().await.unwrap();
    srv = open_srv();

    record.as_object_mut().unwrap().remove("position");
    let sparse = post(
        srv.clone(),
        "write",
        json!({"sourceId": "demo", "opId": "sparse", "writeMode": mode, "records": [record.clone()]}),
        200,
    )
    .await;
    assert_eq!(sparse["unchanged"], true);

    record["position"] = pos.clone();
    let settled = post(
        srv.clone(),
        "write",
        json!({"sourceId": "demo", "opId": "settled", "writeMode": mode, "records": [record]}),
        200,
    )
    .await;
    assert_eq!(settled["unchanged"], true);

    post(
        srv.clone(),
        "maintain",
        json!({"opId": "repeat", "plan": {"evidence": [witness], "changes": [change]}}),
        409,
    )
    .await;

    assert_eq!(judge.calls.load(Ordering::SeqCst), 0);
    assert_eq!(planner.calls.load(Ordering::SeqCst), 0);

    srv.close().await.unwrap();
}
