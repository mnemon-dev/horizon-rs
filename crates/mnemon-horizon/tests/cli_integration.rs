use std::collections::HashMap;
use std::fs;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use mnemon_horizon::args::parse_cli;
use mnemon_horizon::listen_guard::{check_listen, listen_token, ADMIN_LISTENER_SPEC};
use mnemon_horizon::localstate::OPS_JOURNAL_FILE_NAME;
use mnemon_horizon::{
    default_build_version, execute_standalone_async, execute_with_hooks_async, CancelToken,
    ProcessHooks,
};
use parking_lot::Mutex;
use regex::Regex;
use serde_json::{json, Value as JsonValue};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use uuid::Uuid;

static ENV_MUTEX: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();

fn env_lock() -> &'static tokio::sync::Mutex<()> {
    ENV_MUTEX.get_or_init(|| tokio::sync::Mutex::new(()))
}

struct EnvGuard {
    saved: Vec<(String, Option<String>)>,
}

impl EnvGuard {
    fn new() -> Self {
        Self { saved: Vec::new() }
    }

    fn set(&mut self, key: &str, val: &str) {
        if !self.saved.iter().any(|(k, _)| k == key) {
            self.saved.push((key.to_string(), std::env::var(key).ok()));
        }
        if val.is_empty() {
            std::env::remove_var(key);
        } else {
            std::env::set_var(key, val);
        }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (k, v) in self.saved.drain(..).rev() {
            match v {
                Some(old) => std::env::set_var(k, old),
                None => std::env::remove_var(k),
            }
        }
    }
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("hz-cli-test-{}", Uuid::new_v4()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

async fn run_cli_in(
    args: &[&str],
    stdin_text: &str,
    version: &str,
) -> (i32, String, String) {
    let owned: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = execute_standalone_async(
        CancelToken::new(),
        &owned,
        Cursor::new(stdin_text.as_bytes().to_vec()),
        &mut stdout,
        &mut stderr,
        version,
    )
    .await;
    (
        code,
        String::from_utf8_lossy(&stdout).into_owned(),
        String::from_utf8_lossy(&stderr).into_owned(),
    )
}

#[tokio::test]
async fn test_cli_version_help_command_tree_and_bind_rules() {
    let _g = env_lock().lock().await;
    let mut env = EnvGuard::new();
    env.set("MNEMON_VERSION", "");

    // --version exact regex match from scripts/test-engine-quickstarts.py
    let re = Regex::new(r"^mnemon-horizon version (\S+)\n$").unwrap();
    let (code, stdout, stderr) = run_cli_in(&["--version"], "", "").await;
    assert_eq!(code, 0);
    assert!(stderr.is_empty());
    let caps = re
        .captures(&stdout)
        .unwrap_or_else(|| panic!("unexpected --version output: {stdout:?}"));
    assert_eq!(&caps[1], "1.0.0");

    // MNEMON_VERSION override
    env.set("MNEMON_VERSION", "2.4.0-custom");
    assert_eq!(default_build_version(), "2.4.0-custom");
    let (code_v2, stdout_v2, _) = run_cli_in(&["-v"], "", "").await;
    assert_eq!(code_v2, 0);
    assert_eq!(stdout_v2, "mnemon-horizon version 2.4.0-custom\n");
    env.set("MNEMON_VERSION", "");

    // --help
    let (code_h, stdout_h, stderr_h) = run_cli_in(&["--help"], "", "1.0.0").await;
    assert_eq!(code_h, 0);
    assert!(stderr_h.is_empty());
    assert!(stdout_h.contains("mnemon-horizon") && stdout_h.contains("serve"));

    // Bare error without "Usage:" noise
    env.set("HORIZON_API_KEY", "");
    let (code_err, stdout_err, stderr_err) = run_cli_in(
        &[
            "serve",
            "--data-root",
            "relative",
            "--memory-config",
            "relative.json",
        ],
        "",
        "1.0.0",
    )
    .await;
    assert_eq!(code_err, 1);
    assert!(stdout_err.is_empty());
    assert!(!stderr_err.contains("Usage:"), "unexpected Usage: {stderr_err}");

    // All required subcommands parse; retired subcommands reject
    for valid in [
        vec!["serve"],
        vec!["write", "hi"],
        vec!["consolidate"],
        vec!["search", "q"],
        vec!["resolve", "c1"],
        vec!["op", "get", "op1"],
        vec!["op", "last"],
        vec!["admin", "token"],
        vec!["admin", "token", "issue", "--user-id", "u1"],
        vec!["admin", "token", "list"],
        vec!["admin", "token", "revoke", "t1"],
        vec!["admin", "status"],
        vec!["storage", "verify"],
        vec!["storage", "migrate"],
    ] {
        let owned: Vec<String> = valid.iter().map(|s| (*s).to_string()).collect();
        assert!(
            parse_cli(&owned).is_ok(),
            "expected subcommand {valid:?} to parse"
        );
    }
    for retired in ["source", "view", "timeline", "cite", "add"] {
        assert!(
            parse_cli(&[retired.to_string()]).is_err(),
            "expected retired subcommand {retired} to be absent"
        );
    }

    // Bind & token security rules
    assert!(check_listen(&ADMIN_LISTENER_SPEC, "127.0.0.1:8091", false).is_ok());
    assert!(check_listen(&ADMIN_LISTENER_SPEC, "10.0.0.5:8091", false).is_err());
    assert!(check_listen(&ADMIN_LISTENER_SPEC, "10.0.0.5:8091", true).is_ok());
    assert!(check_listen(&ADMIN_LISTENER_SPEC, "0.0.0.0:8091", true).is_err());
    assert!(check_listen(&ADMIN_LISTENER_SPEC, "localhost:8091", true).is_err());

    env.set("TEST_SHORT_TOKEN", "too-short");
    assert!(listen_token(&ADMIN_LISTENER_SPEC, "TEST_SHORT_TOKEN").is_err());
    env.set("TEST_GOOD_TOKEN", "0123456789abcdef0123456789abcdef");
    let tok = listen_token(&ADMIN_LISTENER_SPEC, "TEST_GOOD_TOKEN").expect("good token");
    assert_eq!(tok.len(), 32);
}

#[tokio::test]
async fn test_serve_mode_conflicts_lifecycle_and_single_instance_lock() {
    let _g = env_lock().lock().await;
    let mut env = EnvGuard::new();
    let data_root = TempDir::new();
    let cfg_dir = TempDir::new();
    let state_dir = TempDir::new();
    env.set("MNEMON_HORIZON_STATE_DIR", &state_dir.path.to_string_lossy());
    env.set("TEST_HZ_API_KEY", "secret-user-key-0123456789");

    // Mode conflict validation against memory-config.json
    let cfg_full_path = cfg_dir.path.join("mem-full.json");
    fs::write(
        &cfg_full_path,
        r#"{"version":1,"strategy":"simple","mode":"full","planner":{"kind":"local","model":"local","baseUrl":"http://127.0.0.1:9"},"judge":{"kind":"local","model":"local","baseUrl":"http://127.0.0.1:9"}}"#,
    )
    .unwrap();
    for bad in [
        vec![
            "serve",
            "--lite",
            "--mode",
            "full",
            "--data-root",
            data_root.path.to_str().unwrap(),
            "--memory-config",
            cfg_full_path.to_str().unwrap(),
            "--auth-key-env",
            "TEST_HZ_API_KEY",
        ],
        vec![
            "serve",
            "--mode",
            "invalid-mode",
            "--data-root",
            data_root.path.to_str().unwrap(),
            "--memory-config",
            cfg_full_path.to_str().unwrap(),
            "--auth-key-env",
            "TEST_HZ_API_KEY",
        ],
        vec![
            "serve",
            "--mode",
            "lite",
            "--data-root",
            data_root.path.to_str().unwrap(),
            "--memory-config",
            cfg_full_path.to_str().unwrap(),
            "--auth-key-env",
            "TEST_HZ_API_KEY",
        ],
    ] {
        let (code, _, _) = run_cli_in(&bad, "", "1.0.0").await;
        assert_eq!(code, 1, "expected failure for {bad:?}");
    }

    // Reserve an ephemeral port then release
    let probe_ln = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = probe_ln.local_addr().unwrap().to_string();
    drop(probe_ln);

    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<()>();
    let ready_slot = Arc::new(Mutex::new(Some(ready_tx)));
    let ready_slot_cb = Arc::clone(&ready_slot);
    drop(ready_slot);

    let mut hooks = ProcessHooks::default();
    hooks.shutdown_grace = Duration::from_secs(2);
    hooks.cancel_grace = Duration::from_secs(1);
    hooks.settle_grace = Duration::from_secs(1);
    hooks.sd_notify = Arc::new(move |state: &str| {
        if state == "READY=1" {
            if let Some(tx) = ready_slot_cb.lock().take() {
                let _ = tx.send(());
            }
        }
        Ok(())
    });

    let cancel = CancelToken::new();
    let cancel_task = cancel.clone();
    let serve_args: Vec<String> = vec![
        "serve".into(),
        "--listen".into(),
        addr.clone(),
        "--data-root".into(),
        data_root.path.to_string_lossy().into_owned(),
        "--memory-config".into(),
        cfg_full_path.to_string_lossy().into_owned(),
        "--auth-key-env".into(),
        "TEST_HZ_API_KEY".into(),
    ];

    let serve_handle = tokio::spawn(async move {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = execute_with_hooks_async(
            cancel_task,
            &serve_args,
            Cursor::new(Vec::<u8>::new()),
            &mut out,
            &mut err,
            "1.0.0",
            hooks,
        )
        .await;
        (code, String::from_utf8_lossy(&err).into_owned())
    });

    tokio::time::timeout(Duration::from_secs(5), ready_rx)
        .await
        .expect("timed out waiting for READY=1")
        .expect("ready sender dropped");

    // Verify /health 200 and /add 404
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let h_resp = client
        .get(format!("http://{addr}/health"))
        .send()
        .await
        .unwrap();
    assert_eq!(h_resp.status(), reqwest::StatusCode::OK);
    let add_resp = client
        .post(format!("http://{addr}/add"))
        .send()
        .await
        .unwrap();
    assert_eq!(add_resp.status(), reqwest::StatusCode::NOT_FOUND);

    // Verify .horizon-serve.lock exists and .aml-serve.lock does not
    assert!(data_root.path.join(".horizon-serve.lock").exists());
    assert!(!data_root.path.join(".aml-serve.lock").exists());

    // Second instance on same data-root must fail with "holds"
    let (code2, _, stderr2) = run_cli_in(
        &[
            "serve",
            "--listen",
            "127.0.0.1:0",
            "--data-root",
            data_root.path.to_str().unwrap(),
            "--memory-config",
            cfg_full_path.to_str().unwrap(),
            "--auth-key-env",
            "TEST_HZ_API_KEY",
        ],
        "",
        "1.0.0",
    )
    .await;
    assert_eq!(code2, 1);
    assert!(
        stderr2.contains("holds"),
        "expected lock error 'holds', got: {stderr2}"
    );

    // CLI write against live product server (Cobra-style flags after positional text)
    let url = format!("http://{addr}");
    let (w_code, w_out, w_err) = run_cli_in(
        &[
            "write",
            "hello horizon v2",
            "--source",
            "notes",
            "--url",
            &url,
            "--auth-key-env",
            "TEST_HZ_API_KEY",
            "--user-id",
            "u1",
        ],
        "",
        "1.0.0",
    )
    .await;
    assert_eq!(w_code, 0, "write CLI failed: {w_err}");
    assert!(w_out.contains(r#""notes""#), "unexpected output: {w_out}");

    cancel.cancel();
    let (exit_code, exit_err) = serve_handle.await.unwrap();
    assert_eq!(exit_code, 0, "clean shutdown error: {exit_err}");

    // Admin token generate + storage verify & migrate
    let (tok_code, tok_out, _) = run_cli_in(&["admin", "token"], "", "1.0.0").await;
    assert_eq!(tok_code, 0);
    assert_eq!(tok_out.trim().len(), 64);

    for sub in ["verify", "migrate"] {
        let (st_code, st_out, st_err) = run_cli_in(
            &["storage", sub, "--data-dir", data_root.path.to_str().unwrap()],
            "",
            "1.0.0",
        )
        .await;
        assert_eq!(st_code, 0, "storage {sub} failed: {st_err}");
        let parsed: JsonValue = serde_json::from_str(&st_out).unwrap();
        assert_eq!(parsed["status"], "ok");
        assert_eq!(parsed["modelCalls"], 0);
    }
}

#[tokio::test]
async fn test_preflight_local_journal_recovery_on_dropped_connection() {
    let _g = env_lock().lock().await;
    let mut env = EnvGuard::new();
    let state_dir = TempDir::new();
    env.set("MNEMON_HORIZON_STATE_DIR", &state_dir.path.to_string_lossy());
    env.set("TEST_CLI_SECRET", "super-secret-bearer-token-999");

    const RAW_DOC_TEXT: &str = "TOP_SECRET_RAW_PAYLOAD_MUST_NOT_BE_IN_JOURNAL";
    let receipts: Arc<Mutex<HashMap<String, JsonValue>>> = Arc::new(Mutex::new(HashMap::new()));
    let recorded_op_id: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));

    // Raw TCP server that reads the first POST /v1/write, records opId, then drops the socket!
    // On subsequent GET /v1/operations/<opId>, responds with HTTP 200 JSON receipt.
    let ln = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let srv_addr = ln.local_addr().unwrap();
    let srv_url = format!("http://{srv_addr}");
    let receipts_srv = Arc::clone(&receipts);
    let recorded_srv = Arc::clone(&recorded_op_id);

    let srv_stop = CancelToken::new();
    let srv_stop_bg = srv_stop.clone();
    let srv_task = tokio::spawn(async move {
        loop {
            let accept_res = tokio::select! {
                _ = srv_stop_bg.cancelled() => break,
                r = ln.accept() => r,
            };
            let Ok((mut stream, _)) = accept_res else {
                break;
            };
            let receipts_conn = Arc::clone(&receipts_srv);
            let recorded_conn = Arc::clone(&recorded_srv);
            tokio::spawn(async move {
                let mut buf = vec![0u8; 65536];
                let mut total = 0usize;
                loop {
                    let Ok(n) = stream.read(&mut buf[total..]).await else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    total += n;
                    let raw = &buf[..total];
                    if let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        let hdr_str = String::from_utf8_lossy(&raw[..hdr_end]);
                        let content_len = hdr_str
                            .lines()
                            .find_map(|l| {
                                let (k, v) = l.split_once(':')?;
                                if k.eq_ignore_ascii_case("content-length") {
                                    v.trim().parse::<usize>().ok()
                                } else {
                                    None
                                }
                            })
                            .unwrap_or(0);
                        if total >= hdr_end + 4 + content_len {
                            let first_line = hdr_str.lines().next().unwrap_or("");
                            let body_slice = &raw[hdr_end + 4..hdr_end + 4 + content_len];
                            if first_line.starts_with("POST /v1/write ") {
                                if let Ok(v) = serde_json::from_slice::<JsonValue>(body_slice) {
                                    if let Some(op_id) = v["opId"].as_str() {
                                        *recorded_conn.lock() = op_id.to_string();
                                        receipts_conn.lock().insert(
                                            op_id.to_string(),
                                            json!({
                                                "opId": op_id,
                                                "targetKind": "write",
                                                "targetId": "cli-notes",
                                                "state": "succeeded",
                                                "resultVersion": "rev-42",
                                                "writeReceiptId": "wrcpt_simulated",
                                            }),
                                        );
                                    }
                                }
                                // Drop TCP connection immediately without sending HTTP response!
                                drop(stream);
                                return;
                            } else if let Some(rest) =
                                first_line.strip_prefix("GET /v1/operations/")
                            {
                                let path_part = rest.split_whitespace().next().unwrap_or("");
                                let op_id = path_part.split('?').next().unwrap_or("");
                                let found = receipts_conn.lock().get(op_id).cloned();
                                if let Some(rec) = found {
                                    let body_bytes = serde_json::to_vec(&rec).unwrap();
                                    let resp = format!(
                                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                        body_bytes.len()
                                    );
                                    let _ = stream.write_all(resp.as_bytes()).await;
                                    let _ = stream.write_all(&body_bytes).await;
                                } else {
                                    let _ = stream
                                        .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                                        .await;
                                }
                                return;
                            }
                        }
                    }
                }
            });
        }
    });

    let (w_code, _, _) = run_cli_in(
        &[
            "write",
            RAW_DOC_TEXT,
            "--url",
            &srv_url,
            "--auth-key-env",
            "TEST_CLI_SECRET",
            "--user-id",
            "u-cli",
            "--source",
            "cli-notes",
        ],
        "",
        "1.0.0",
    )
    .await;
    assert_eq!(w_code, 1, "expected TCP drop failure");

    let got_op_id = recorded_op_id.lock().clone();
    assert!(!got_op_id.is_empty(), "expected auto-generated opId");

    let j_path = state_dir.path.join(OPS_JOURNAL_FILE_NAME);
    let _meta = fs::metadata(&j_path).expect("journal exists");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(_meta.permissions().mode() & 0o777, 0o600);
    }
    let j_str = fs::read_to_string(&j_path).unwrap();
    assert!(j_str.contains(&got_op_id));
    assert!(!j_str.contains("super-secret-bearer-token-999"));
    assert!(!j_str.contains(RAW_DOC_TEXT));

    let (last_code, last_out, last_err) = run_cli_in(
        &[
            "op",
            "last",
            "--url",
            &srv_url,
            "--auth-key-env",
            "TEST_CLI_SECRET",
            "--user-id",
            "u-cli",
            "--action",
            "write",
        ],
        "",
        "1.0.0",
    )
    .await;
    assert_eq!(last_code, 0, "op last failed: {last_err}");
    assert!(
        last_out.contains(&got_op_id) && last_out.contains("wrcpt_simulated"),
        "unexpected op last output: {last_out}"
    );

    srv_stop.cancel();
    let _ = srv_task.await;
}

#[tokio::test]
async fn test_cross_process_recovery_ownership_and_exit_takeover() {
    let _g = env_lock().lock().await;
    let mut env = EnvGuard::new();

    #[derive(Clone)]
    struct StubState {
        hold_gate: Arc<Mutex<Arc<tokio::sync::Notify>>>,
        entered_tx: tokio::sync::mpsc::UnboundedSender<()>,
    }

    let gate1 = Arc::new(tokio::sync::Notify::new());
    let hold_gate = Arc::new(Mutex::new(Arc::clone(&gate1)));
    let (entered_tx, mut entered_rx) = tokio::sync::mpsc::unbounded_channel::<()>();

    let llm_app = Router::new()
        .route(
            "/v1/chat/completions",
            post(|State(st): State<StubState>| async move {
                let _ = st.entered_tx.send(());
                let notify = Arc::clone(&st.hold_gate.lock());
                notify.notified().await;
                (
                    StatusCode::OK,
                    Json(json!({
                        "id": "chatcmpl-stub",
                        "object": "chat.completion",
                        "created": 1_700_000_000,
                        "model": "local-stub",
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": r#"{"events":[],"facts":[],"directives":[]}"#,
                            },
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
                    })),
                )
                    .into_response()
            }),
        )
        .with_state(StubState {
            hold_gate: Arc::clone(&hold_gate),
            entered_tx,
        });

    let llm_ln = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let llm_addr = llm_ln.local_addr().unwrap();
    let llm_stop = CancelToken::new();
    let llm_stop_bg = llm_stop.clone();
    let llm_task = tokio::spawn(async move {
        let _ = axum::serve(llm_ln, llm_app)
            .with_graceful_shutdown(async move {
                llm_stop_bg.cancelled().await;
            })
            .await;
    });

    let data_root = TempDir::new();
    let state_dir = TempDir::new();
    env.set("MNEMON_HORIZON_STATE_DIR", &state_dir.path.to_string_lossy());
    env.set(
        "MNEMON_HORIZON_LOCAL_BASE_URL",
        &format!("http://{llm_addr}/v1"),
    );
    env.set("HORIZON_API_KEY", "ownership-secret-key");
    env.set("OPENAI_API_KEY", "");
    env.set("DEEPSEEK_API_KEY", "");

    // Start mnemon-horizon serve
    let probe_ln = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = probe_ln.local_addr().unwrap().to_string();
    drop(probe_ln);
    let base_url = format!("http://{addr}");

    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<()>();
    let ready_slot = Arc::new(Mutex::new(Some(ready_tx)));
    let ready_cb = Arc::clone(&ready_slot);
    let mut hooks = ProcessHooks::default();
    hooks.shutdown_grace = Duration::from_millis(300);
    hooks.cancel_grace = Duration::from_millis(200);
    hooks.settle_grace = Duration::from_millis(200);
    hooks.sd_notify = Arc::new(move |state: &str| {
        if state == "READY=1" {
            if let Some(tx) = ready_cb.lock().take() {
                let _ = tx.send(());
            }
        }
        Ok(())
    });

    let serve_cancel = CancelToken::new();
    let serve_cancel_bg = serve_cancel.clone();
    let serve_args: Vec<String> = vec![
        "serve".into(),
        "--listen".into(),
        addr,
        "--data-root".into(),
        data_root.path.to_string_lossy().into_owned(),
    ];
    let serve_done = tokio::spawn(async move {
        let mut out = Vec::new();
        let mut err = Vec::new();
        execute_with_hooks_async(
            serve_cancel_bg,
            &serve_args,
            Cursor::new(Vec::<u8>::new()),
            &mut out,
            &mut err,
            "1.0.0",
            hooks,
        )
        .await
    });

    tokio::time::timeout(Duration::from_secs(5), ready_rx)
        .await
        .expect("READY=1 timeout")
        .unwrap();

    // Seed record via running serve
    let (w_code, _, w_err) = run_cli_in(
        &[
            "write",
            "杭州周末预算上限 900 元",
            "--source",
            "notes",
            "--url",
            &base_url,
        ],
        "",
        "1.0.0",
    )
    .await;
    assert_eq!(w_code, 0, "seed write failed: {w_err}");

    // Start consolidation asynchronously so it blocks in llmStub with a prepared step
    let url_cons1 = base_url.clone();
    let cons1_handle = tokio::spawn(async move {
        run_cli_in(
            &[
                "consolidate",
                "--source",
                "notes",
                "--op-id",
                "op_live_1",
                "--url",
                &url_cons1,
            ],
            "",
            "1.0.0",
        )
        .await
    });

    tokio::time::timeout(Duration::from_secs(5), entered_rx.recv())
        .await
        .expect("timed out waiting for consolidation to enter LLM stub");

    // 1. Live server reports state == "running"
    let (c_http1, out_http1, _) =
        run_cli_in(&["op", "get", "op_live_1", "--url", &base_url], "", "1.0.0").await;
    assert_eq!(c_http1, 0);
    assert!(
        out_http1.contains(r#""running""#),
        "expected running on HTTP op get: {out_http1}"
    );

    // 2. Concurrent --local read-only observer MUST preserve "running" (never clobber to "unknown")!
    let (c_loc1, out_loc1, err_loc1) = run_cli_in(
        &[
            "op",
            "get",
            "op_live_1",
            "--local",
            "--data-root",
            data_root.path.to_str().unwrap(),
        ],
        "",
        "1.0.0",
    )
    .await;
    assert_eq!(c_loc1, 0, "local op get failed: {err_loc1}");
    assert!(
        out_loc1.contains(r#""running""#),
        "local observer clobbered running op: {out_loc1}"
    );

    // 3. Re-query live server: still "running"!
    let (c_http2, out_http2, _) =
        run_cli_in(&["op", "get", "op_live_1", "--url", &base_url], "", "1.0.0").await;
    assert_eq!(c_http2, 0);
    assert!(out_http2.contains(r#""running""#), "got {out_http2}");

    // 4. Mutating --local write while serve holds .horizon-serve.lock is rejected cleanly!
    let (rogue_code, _, rogue_err) = run_cli_in(
        &[
            "write",
            "不应绕过守护进程直接写库",
            "--source",
            "notes",
            "--local",
            "--data-root",
            data_root.path.to_str().unwrap(),
        ],
        "",
        "1.0.0",
    )
    .await;
    assert_eq!(rogue_code, 1);
    assert!(
        rogue_err.contains("owned by a running mnemon-horizon serve"),
        "unexpected rogue write error: {rogue_err}"
    );

    // Release LLM stub -> consolidation completes as "succeeded"
    gate1.notify_waiters();
    let (cons1_code, _, cons1_err) = cons1_handle.await.unwrap();
    assert_eq!(cons1_code, 0, "consolidation 1 failed: {cons1_err}");

    let (_, out_after, _) =
        run_cli_in(&["op", "get", "op_live_1", "--url", &base_url], "", "1.0.0").await;
    assert!(out_after.contains(r#""succeeded""#), "got {out_after}");

    // 5. Post-exit orphan recovery: hold stub again, start second consolidation, stop serve mid-flight
    let gate2 = Arc::new(tokio::sync::Notify::new());
    *hold_gate.lock() = Arc::clone(&gate2);
    while entered_rx.try_recv().is_ok() {}

    let (w2_code, _, _) = run_cli_in(
        &[
            "write",
            "第二批待整理的新增事实记录",
            "--source",
            "notes",
            "--url",
            &base_url,
        ],
        "",
        "1.0.0",
    )
    .await;
    assert_eq!(w2_code, 0);

    let url_cons2 = base_url.clone();
    let cons2_handle = tokio::spawn(async move {
        let _ = run_cli_in(
            &[
                "consolidate",
                "--source",
                "notes",
                "--op-id",
                "op_orphan_2",
                "--url",
                &url_cons2,
            ],
            "",
            "1.0.0",
        )
        .await;
    });

    tokio::time::timeout(Duration::from_secs(5), entered_rx.recv())
        .await
        .expect("second consolidation enter timeout");

    // Stop serve while op_orphan_2 is mid-flight, then unblock stub
    serve_cancel.cancel();
    let _ = serve_done.await;
    gate2.notify_waiters();
    let _ = cons2_handle.await;

    // Now that .horizon-serve.lock is free, local op get assumes recovery ownership -> "unknown"!
    let (rec_code, rec_out, rec_err) = run_cli_in(
        &[
            "op",
            "get",
            "op_orphan_2",
            "--local",
            "--data-root",
            data_root.path.to_str().unwrap(),
        ],
        "",
        "1.0.0",
    )
    .await;
    assert_eq!(rec_code, 0, "post-exit op get failed: {rec_err}");
    assert!(
        rec_out.contains(r#""unknown""#),
        "expected post-exit local op get to recover orphaned op to unknown, got: {rec_out}"
    );

    llm_stop.cancel();
    let _ = llm_task.await;
}

#[tokio::test]
async fn test_serverless_zero_config_quickstart_and_mock_llm_consolidate() {
    let _g = env_lock().lock().await;
    let mut env = EnvGuard::new();

    let fake_home = TempDir::new();
    env.set("HOME", &fake_home.path.to_string_lossy());
    env.set("USERPROFILE", &fake_home.path.to_string_lossy());
    env.set("MNEMON_HORIZON_DATA_ROOT", "");
    env.set("MNEMON_HORIZON_STATE_DIR", "");
    env.set("MNEMON_HORIZON_CONFIG", "");
    env.set("MNEMON_HORIZON_URL", "");
    env.set("MNEMON_HORIZON_LOCAL_BASE_URL", "");
    env.set("HORIZON_API_KEY", "");
    env.set("OPENAI_API_KEY", "");
    env.set("DEEPSEEK_API_KEY", "");
    env.set("JEV_API_KEY", "");

    // 1. Out-of-the-box zero-config write -> single-file horizon.db created under ~/.local/share/mnemon-horizon
    let (c1, w1_out, w1_err) = run_cli_in(
        &[
            "write",
            "杭州周末西湖酒店初定预算 1500 元/晚",
            "--source",
            "trip-notes",
            "--id",
            "d1",
        ],
        "",
        "1.0.0",
    )
    .await;
    assert_eq!(c1, 0, "zero-config write failed: {w1_err}");
    let w1_val: JsonValue = serde_json::from_str(&w1_out).unwrap();
    assert_eq!(w1_val["written"], 1);

    let default_root = fake_home
        .path
        .join(".local")
        .join("share")
        .join("mnemon-horizon");
    let users_entries: Vec<_> = fs::read_dir(default_root.join("users"))
        .unwrap()
        .filter_map(|e| e.ok())
        .collect();
    assert_eq!(users_entries.len(), 1);
    assert!(users_entries[0].path().join("horizon.db").exists());

    let (c2, w2_out, w2_err) = run_cli_in(
        &[
            "write",
            "更正：杭州周末西湖酒店预算下调为 1000 元/晚",
            "--source",
            "trip-notes",
            "--id",
            "plan.md",
            "--title",
            "预算修订",
            "--locator",
            "session://codex/s1#user/m2",
        ],
        "",
        "1.0.0",
    )
    .await;
    assert_eq!(c2, 0, "write2 failed: {w2_err}");
    let w2_val: JsonValue = serde_json::from_str(&w2_out).unwrap();
    let chunk_id = w2_val["records"][0]["chunks"][0]["id"]
        .as_str()
        .unwrap()
        .to_string();

    // 2. Natural-language query in 0-model lexical-only mode
    let (cs, s_out, s_err) = run_cli_in(
        &[
            "search",
            "请问杭州周末酒店现在的最新预算是多少？",
            "--source",
            "trip-notes",
        ],
        "",
        "1.0.0",
    )
    .await;
    assert_eq!(cs, 0, "lexical search failed: {s_err}");
    assert!(s_out.contains(r#""lexical-only""#) && s_out.contains("1000"));
    let s_val: JsonValue = serde_json::from_str(&s_out).unwrap();

    // 3. Zero-model resolve
    let (cr, r_out, r_err) = run_cli_in(&["resolve", &chunk_id], "", "1.0.0").await;
    assert_eq!(cr, 0, "resolve failed: {r_err}");
    assert!(r_out.contains("1000") && r_out.contains(r#""sourceId":"trip-notes""#));

    // 4. op last recovers the search operation receipt matching result["opId"] (quickstart oracle!)
    let (co, op_out, op_err) = run_cli_in(&["op", "last"], "", "1.0.0").await;
    assert_eq!(co, 0, "op last failed: {op_err}");
    let op_val: JsonValue = serde_json::from_str(&op_out).unwrap();
    assert_eq!(op_val["opId"], s_val["opId"]);
    assert_eq!(op_val["state"], "succeeded");

    // 5. write --file and write --jsonl - (from stdin, matching docs/horizon-README.md!)
    let md_path = fake_home.path.join("policy.md");
    fs::write(&md_path, "# Release policy\nKeep one receipt per operation.\n").unwrap();
    let (cf, f_out, f_err) = run_cli_in(
        &[
            "write",
            "--source",
            "trip-notes",
            "--role",
            "document",
            "--id",
            "policy",
            "--file",
            md_path.to_str().unwrap(),
        ],
        "",
        "1.0.0",
    )
    .await;
    assert_eq!(cf, 0, "write --file failed: {f_err}");
    let f_val: JsonValue = serde_json::from_str(&f_out).unwrap();
    assert_eq!(
        f_val["record"]["content"],
        "# Release policy\nKeep one receipt per operation.\n"
    );

    let jsonl_input = concat!(
        r#"{"id":"m1","role":"user","content":"Which database?","position":{"session":"sample","ordinal":1}}"#,
        "\n",
        r#"{"id":"m2","role":"assistant","content":"SQLite.","position":{"session":"sample","ordinal":2}}"#,
        "\n"
    );
    let (cj, j_out, j_err) = run_cli_in(
        &["write", "--source", "discussion", "--jsonl", "-"],
        jsonl_input,
        "1.0.0",
    )
    .await;
    assert_eq!(cj, 0, "write --jsonl - failed: {j_err}");
    let j_val: JsonValue = serde_json::from_str(&j_out).unwrap();
    assert_eq!(j_val["records"][0]["id"], "m1");
    assert_eq!(j_val["records"][1]["id"], "m2");

    // 6. Model-dependent consolidate without model returns model_not_configured
    let (cc_fail, _, cc_err) =
        run_cli_in(&["consolidate", "--source", "trip-notes"], "", "1.0.0").await;
    assert_eq!(cc_fail, 1);
    assert!(
        cc_err.contains("model_not_configured"),
        "expected model_not_configured, got: {cc_err}"
    );

    // 7. Wire mock local LLM via MNEMON_HORIZON_LOCAL_BASE_URL -> full serverless consolidate & search!
    let mock_app = Router::new()
        .route("/v1/models", get(|| async { Json(json!({"data": [{"id": "local"}]})) }))
        .route(
            "/v1/chat/completions",
            post(|Json(req): Json<JsonValue>| async move {
                let mut system = String::new();
                let mut prompt = String::new();
                if let Some(msgs) = req["messages"].as_array() {
                    for m in msgs {
                        let c = m["content"].as_str().unwrap_or("");
                        if m["role"] == "system" {
                            system.push_str(c);
                            system.push('\n');
                        } else {
                            prompt.push_str(c);
                            prompt.push('\n');
                        }
                    }
                }
                let mut reply =
                    r#"{"needs":[{"text":"杭州酒店预算","all":false,"queries":["杭州","预算","900"],"anchors":[]}]}"#
                        .to_string();
                if let Ok(parsed_p) = serde_json::from_str::<JsonValue>(prompt.trim()) {
                    if let Some(qs) = parsed_p["questions"].as_object() {
                        if !qs.is_empty() {
                            let mut scores = serde_json::Map::new();
                            for k in qs.keys() {
                                scores.insert(
                                    k.clone(),
                                    json!(if k.starts_with('s') { 0.05 } else { 0.95 }),
                                );
                            }
                            reply = serde_json::to_string(&scores).unwrap();
                        }
                    }
                }
                if system.contains(r#""events":[{"#) && system.contains(r#""directives":[{"#) {
                    let mut rec_id = "r0".to_string();
                    for line in prompt.lines() {
                        if let Some(rest) = line.strip_prefix('[') {
                            if let Some((inside, _)) = rest.split_once(']') {
                                rec_id = inside.to_string();
                                break;
                            }
                        }
                    }
                    reply = format!(
                        r#"{{"events":[{{"thread":"new: 杭州酒店预算","date":"2026/12/01","text":"预算调整为 900 元","entities":["杭州","预算"],"records":["{rec_id}"]}}],"facts":[{{"key":"杭州酒店预算","value":"900 元","date":"2026/12/01","entities":["杭州"],"records":["{rec_id}"],"conflict":false}}],"directives":[]}}"#
                    );
                }
                Json(json!({
                    "id": "mock-cmpl",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}
                }))
            }),
        );

    let mock_ln = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_ln.local_addr().unwrap();
    let mock_stop = CancelToken::new();
    let mock_stop_bg = mock_stop.clone();
    let mock_task = tokio::spawn(async move {
        let _ = axum::serve(mock_ln, mock_app)
            .with_graceful_shutdown(async move {
                mock_stop_bg.cancelled().await;
            })
            .await;
    });

    let llm_data_root = TempDir::new();
    env.set(
        "MNEMON_HORIZON_DATA_ROOT",
        &llm_data_root.path.to_string_lossy(),
    );
    env.set(
        "MNEMON_HORIZON_LOCAL_BASE_URL",
        &format!("http://{mock_addr}/v1"),
    );

    let (cw, _, cw_err) = run_cli_in(
        &[
            "write",
            "杭州周末西湖民宿最终锁死 900 元/晚。",
            "--source",
            "trip-notes",
            "--id",
            "d1",
        ],
        "",
        "1.0.0",
    )
    .await;
    assert_eq!(cw, 0, "llm write failed: {cw_err}");

    let (cc, cons_out, cons_err) =
        run_cli_in(&["consolidate", "--source", "trip-notes"], "", "1.0.0").await;
    assert_eq!(cc, 0, "serverless consolidate failed: {cons_err}");
    assert!(
        cons_out.contains(r#""succeeded""#),
        "unexpected consolidate output: {cons_out}"
    );

    let (cs2, search2_out, search2_err) = run_cli_in(
        &["search", "杭州酒店预算", "--source", "trip-notes"],
        "",
        "1.0.0",
    )
    .await;
    assert_eq!(cs2, 0, "serverless grounded search failed: {search2_err}");
    assert!(
        search2_out.contains("900"),
        "expected 900 in search output: {search2_out}"
    );

    mock_stop.cancel();
    let _ = mock_task.await;
}
