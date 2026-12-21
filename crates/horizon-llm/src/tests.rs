use crate::*;
use horizon_safety::{js_len, Usage};
use parking_lot::Mutex;
use rusqlite::Connection;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

pub(crate) static ENV_LOCK: Mutex<()> = Mutex::new(());

pub(crate) const DEEPSEEK_REPLY: &str = r#"{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":10}}"#;
pub(crate) const DEEPSEEK_REPLY_CNY: f64 = 100.0 * 2.0 / 1e6 + 10.0 * 8.0 / 1e6;
pub(crate) const JEV_REPLY: &str = r#"{"model":"jev-1.13.0","answers":{"a":{"type":"noul","noul":0.8}},"usage":{"input_tokens":1000,"output_tokens":1}}"#;
pub(crate) const JEV_REPLY_USD: f64 = 1000.0 * 0.042 / 1e6;

pub(crate) fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

pub(crate) fn temp_dir(prefix: &str) -> PathBuf {
    static SEQ: AtomicUsize = AtomicUsize::new(1);
    let dir = std::env::temp_dir().join(format!(
        "hz-llm-test-{}-{}-{}",
        prefix,
        std::process::id(),
        SEQ.fetch_add(1, Ordering::SeqCst)
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

pub(crate) fn binary_q(instructions: &str) -> Question {
    Question {
        question_type: "noul".to_string(),
        instructions: instructions.to_string(),
        criteria: BTreeMap::new(),
    }
}

#[derive(Debug, Clone)]
pub(crate) struct RecordedReq {
    pub(crate) method: String,
    pub(crate) path: String,
    pub(crate) version: String,
    pub(crate) auth: String,
    pub(crate) body: Vec<u8>,
    pub(crate) arrived: Instant,
}

pub(crate) enum MockReply {
    Response {
        status: u16,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    },
    DropConnection,
    ResetMidBody {
        prefix: Vec<u8>,
    },
    StallBeforeHeaders {
        hold_ms: u64,
    },
    StallMidBody {
        prefix: Vec<u8>,
        hold_ms: u64,
    },
    KeepAliveLines {
        lines: usize,
        interval_ms: u64,
        final_body: Vec<u8>,
    },
    WaitGate {
        gate: Arc<(AtomicBool, tokio::sync::Notify)>,
        drop_conn: bool,
        body: Vec<u8>,
    },
}

impl MockReply {
    pub(crate) fn ok_json(body: impl Into<String>) -> Self {
        Self::Response {
            status: 200,
            headers: vec![("Content-Type".to_string(), "application/json".to_string())],
            body: body.into().into_bytes(),
        }
    }

    pub(crate) fn status(code: u16) -> Self {
        Self::Response {
            status: code,
            headers: Vec::new(),
            body: b"{}".to_vec(),
        }
    }

    pub(crate) fn status_with_retry_after(code: u16, retry_after: &str) -> Self {
        Self::Response {
            status: code,
            headers: vec![("Retry-After".to_string(), retry_after.to_string())],
            body: b"{}".to_vec(),
        }
    }
}

pub(crate) struct MockServer {
    pub(crate) base_url: String,
    requests: Arc<Mutex<Vec<RecordedReq>>>,
    shutdown: Arc<tokio::sync::Notify>,
}

impl MockServer {
    pub(crate) fn start<F>(handler: F) -> Self
    where
        F: Fn(usize, &RecordedReq) -> MockReply + Send + Sync + 'static,
    {
        let rt = crate::resilience::llm_runtime();
        let (addr_tx, addr_rx) = std::sync::mpsc::sync_channel(1);
        let requests = Arc::new(Mutex::new(Vec::new()));
        let reqs_clone = Arc::clone(&requests);
        let shutdown = Arc::new(tokio::sync::Notify::new());
        let shutdown_clone = Arc::clone(&shutdown);
        let handler = Arc::new(handler);

        rt.spawn(async move {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let _ = addr_tx.send(addr);

            loop {
                let accepted = tokio::select! {
                    _ = shutdown_clone.notified() => break,
                    res = listener.accept() => res,
                };
                let Ok((stream, _)) = accepted else {
                    break;
                };
                let reqs = Arc::clone(&reqs_clone);
                let h = Arc::clone(&handler);
                tokio::spawn(async move {
                    handle_http1_conn(stream, reqs, h).await;
                });
            }
        });

        let addr = addr_rx.recv().unwrap();
        Self {
            base_url: format!("http://{addr}"),
            requests,
            shutdown,
        }
    }

    pub(crate) fn requests(&self) -> Vec<RecordedReq> {
        self.requests.lock().clone()
    }

    pub(crate) fn count(&self) -> usize {
        self.requests.lock().len()
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.shutdown.notify_waiters();
    }
}

async fn handle_http1_conn<F>(
    mut stream: TcpStream,
    requests: Arc<Mutex<Vec<RecordedReq>>>,
    handler: Arc<F>,
) where
    F: Fn(usize, &RecordedReq) -> MockReply + Send + Sync + 'static,
{
    let mut buf = Vec::with_capacity(8192);
    let mut tmp = [0u8; 4096];

    loop {
        // Read until \r\n\r\n
        let header_end = loop {
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
            match stream.read(&mut tmp).await {
                Ok(0) | Err(_) => return,
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
            }
        };

        let header_str = String::from_utf8_lossy(&buf[..header_end]).into_owned();
        let mut lines = header_str.split("\r\n");
        let req_line = lines.next().unwrap_or("");
        let mut parts = req_line.split_whitespace();
        let method = parts.next().unwrap_or("").to_string();
        let path = parts.next().unwrap_or("").to_string();
        let version = parts.next().unwrap_or("").to_string();

        let mut content_len = 0usize;
        let mut auth = String::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                let k_trim = k.trim();
                let v_trim = v.trim();
                if k_trim.eq_ignore_ascii_case("content-length") {
                    content_len = v_trim.parse::<usize>().unwrap_or(0);
                } else if k_trim.eq_ignore_ascii_case("authorization") {
                    auth = v_trim.to_string();
                }
            }
        }

        while buf.len() < header_end + content_len {
            match stream.read(&mut tmp).await {
                Ok(0) | Err(_) => return,
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
            }
        }

        let body = buf[header_end..header_end + content_len].to_vec();
        buf.drain(..header_end + content_len);

        let rec = RecordedReq {
            method,
            path,
            version,
            auth,
            body,
            arrived: Instant::now(),
        };
        let n = {
            let mut g = requests.lock();
            g.push(rec.clone());
            g.len()
        };

        match handler(n, &rec) {
            MockReply::Response {
                status,
                headers,
                body: resp_body,
            } => {
                let mut head = format!(
                    "HTTP/1.1 {status} OK\r\nContent-Length: {}\r\n",
                    resp_body.len()
                );
                for (hk, hv) in headers {
                    head.push_str(&format!("{hk}: {hv}\r\n"));
                }
                head.push_str("\r\n");
                if stream.write_all(head.as_bytes()).await.is_err() {
                    return;
                }
                if stream.write_all(&resp_body).await.is_err() {
                    return;
                }
                let _ = stream.flush().await;
            }
            MockReply::DropConnection => {
                return;
            }
            MockReply::ResetMidBody { prefix } => {
                let claimed_len = prefix.len() + 1024;
                let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {claimed_len}\r\n\r\n");
                let _ = stream.write_all(head.as_bytes()).await;
                let _ = stream.write_all(&prefix).await;
                let _ = stream.flush().await;
                return;
            }
            MockReply::StallBeforeHeaders { hold_ms } => {
                tokio::time::sleep(Duration::from_millis(hold_ms)).await;
                return;
            }
            MockReply::StallMidBody { prefix, hold_ms } => {
                let claimed_len = prefix.len() + 1024;
                let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {claimed_len}\r\n\r\n");
                let _ = stream.write_all(head.as_bytes()).await;
                let _ = stream.write_all(&prefix).await;
                let _ = stream.flush().await;
                tokio::time::sleep(Duration::from_millis(hold_ms)).await;
                return;
            }
            MockReply::KeepAliveLines {
                lines,
                interval_ms,
                final_body,
            } => {
                let total_len = lines + final_body.len();
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {total_len}\r\n\r\n"
                );
                if stream.write_all(head.as_bytes()).await.is_err() {
                    return;
                }
                let _ = stream.flush().await;
                for _ in 0..lines {
                    if stream.write_all(b"\n").await.is_err() {
                        return;
                    }
                    let _ = stream.flush().await;
                    tokio::time::sleep(Duration::from_millis(interval_ms)).await;
                }
                let _ = stream.write_all(&final_body).await;
                let _ = stream.flush().await;
            }
            MockReply::WaitGate {
                gate,
                drop_conn,
                body: resp_body,
            } => {
                loop {
                    let notified = gate.1.notified();
                    if gate.0.load(Ordering::SeqCst) {
                        break;
                    }
                    let _ = tokio::time::timeout(Duration::from_secs(5), notified).await;
                    if gate.0.load(Ordering::SeqCst) {
                        break;
                    }
                }
                if drop_conn {
                    return;
                }
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                    resp_body.len()
                );
                if stream.write_all(head.as_bytes()).await.is_err() {
                    return;
                }
                if stream.write_all(&resp_body).await.is_err() {
                    return;
                }
                let _ = stream.flush().await;
            }
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct AttemptRow {
    pub(crate) reserved: f64,
    pub(crate) actual: Option<f64>,
}

pub(crate) fn read_budget_attempts(path: &std::path::Path) -> Vec<AttemptRow> {
    let conn = Connection::open(path).unwrap();
    let mut stmt = conn
        .prepare("SELECT reserved, actual FROM attempts ORDER BY rowid")
        .unwrap();
    stmt.query_map([], |row| {
        Ok(AttemptRow {
            reserved: row.get(0)?,
            actual: row.get(1)?,
        })
    })
    .unwrap()
    .map(|r| r.unwrap())
    .collect()
}

pub(crate) fn read_account_held_spent(path: &std::path::Path, kind: &str) -> (f64, f64) {
    let conn = Connection::open(path).unwrap();
    conn.query_row(
        "SELECT held, spent FROM accounts WHERE kind=?1",
        rusqlite::params![kind],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )
    .unwrap_or((0.0, 0.0))
}

#[derive(Default)]
pub(crate) struct AttemptLog {
    events: Mutex<Vec<AttemptEvent>>,
}

impl AttemptLog {
    pub(crate) fn seen(&self) -> Vec<AttemptEvent> {
        self.events.lock().clone()
    }

    pub(crate) fn outcomes(&self) -> String {
        self.seen()
            .into_iter()
            .map(|e| e.outcome)
            .collect::<Vec<_>>()
            .join(" ")
    }

    pub(crate) fn counts(&self) -> HashMap<String, usize> {
        let mut m = HashMap::new();
        for e in self.seen() {
            *m.entry(e.outcome).or_insert(0) += 1;
        }
        m
    }
}

impl ModelObserver for AttemptLog {
    fn model_attempt(&self, event: AttemptEvent) {
        self.events.lock().push(event);
    }
}

// -----------------------------------------------------------------------------
// 1. PROMPTS CATALOG & VALIDATION TESTS
// -----------------------------------------------------------------------------

#[test]
fn test_prompts_catalog_set_and_validation() {
    let cat = prompt_catalog();
    assert_eq!(cat.len(), 45);

    let set = PromptSet::default();
    assert_eq!(set.changed(), 0);
    assert!(set.default_topic_text());
    assert_eq!(set.hash().len(), 64);
    assert_eq!(set.number("planner.cues.count"), 3);
    assert_eq!(set.number("planner.needs.count"), 3);

    let rendered = set.text("planner.needs.task", &[("count", &count_word(3))]);
    assert!(rendered.contains("at most three, each starting with \"NEED:\""));

    // Single-pass replacement guarantees substituted text containing `{...}` isn't re-expanded
    let topic = set.text(
        "judge.topic.text",
        &[
            ("title", "Title {count}"),
            ("count", "5"),
            ("first", "2026/01/01"),
            ("last", "2026/01/05"),
            ("latest", "ev"),
        ],
    );
    assert_eq!(topic, "Title {count}: 5 events, 2026/01/01 to 2026/01/05. Latest: ev");

    // Validation checks
    assert_eq!(
        check_prompt_bytes("planner.cues.count", b"6").unwrap(),
        PromptValue::Number(6)
    );
    assert!(check_prompt_bytes("planner.cues.count", b"0").is_err());
    assert!(check_prompt_bytes("planner.cues.count", b"13").is_err());
    assert!(check_prompt_bytes("planner.cues.count", b"3.5").is_err());

    assert!(check_prompt_bytes("planner.cues.system", b"null").is_err());
    assert!(check_prompt_bytes("planner.cues.system", b"\"   \"").is_err());
    assert!(check_prompt_bytes("planner.cues.system", b"\"hello\\u0000world\"").is_err());

    // Missing required placeholder
    let err = check_prompt_bytes("judge.ref", b"\"no placeholder here\"").unwrap_err();
    assert_eq!(err.reason, "missing placeholder {candidate}");

    // Duplicate placeholder
    let err = check_prompt_bytes("judge.ref", b"\"{candidate} and {candidate}\"").unwrap_err();
    assert_eq!(err.reason, "placeholder {candidate} repeats");

    // Unknown placeholder truncated at 32 chars
    let long_ph = format!("\"{{{}}}\"", "a".repeat(40));
    let err = check_prompt_bytes("planner.cues.system", long_ph.as_bytes()).unwrap_err();
    assert_eq!(err.reason, format!("unknown placeholder {{{}…}}", "a".repeat(32)));

    // Suspicious key pasted as prompt ID must NOT echo the key in Display
    let secret_err = check_prompt_bytes("sk-secret-key-12345", b"\"x\"").unwrap_err();
    assert_eq!(secret_err.field(), "");
    assert_eq!(secret_err.to_string(), "an id that is not a text's");

    // Overriding layer changes hash and changed count
    let mut layer = BTreeMap::new();
    layer.insert(
        "view.thread.heading".to_string(),
        PromptValue::Text("Topic: {title}".to_string()),
    );
    let custom = PromptSet::new(&[layer]);
    assert_eq!(custom.changed(), 1);
    assert_ne!(custom.hash(), set.hash());
}

// -----------------------------------------------------------------------------
// 2. BUDGET, CAPS, SCHEMA, UNKNOWN USAGE & STEPHOLD TESTS
// -----------------------------------------------------------------------------

#[test]
fn test_budget_sqlite_schema_and_set_caps_and_unlimited() {
    let dir = temp_dir("budget-caps");
    let db_path = dir.join("model-budget.db");

    let mut init_caps = HashMap::new();
    init_caps.insert("deepseek".to_string(), 1.0);
    let budget = Budget::open_with_caps(&db_path, Some(&init_caps)).unwrap();

    // Verify exact 1:1 SQLite schema with Go's model-budget.db
    {
        let conn = Connection::open(&db_path).unwrap();
        let mut stmt = conn
            .prepare("SELECT name, type, \"notnull\", pk FROM pragma_table_info('accounts') ORDER BY cid")
            .unwrap();
        let acc_cols: Vec<(String, String, i32, i32)> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(
            acc_cols,
            vec![
                ("kind".to_string(), "TEXT".to_string(), 0, 1),
                ("cap".to_string(), "REAL".to_string(), 1, 0),
                ("spent".to_string(), "REAL".to_string(), 1, 0),
                ("held".to_string(), "REAL".to_string(), 1, 0),
            ]
        );

        let mut stmt2 = conn
            .prepare("SELECT name, type, \"notnull\", pk FROM pragma_table_info('attempts') ORDER BY cid")
            .unwrap();
        let att_cols: Vec<(String, String, i32, i32)> = stmt2
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(
            att_cols,
            vec![
                ("id".to_string(), "TEXT".to_string(), 0, 1),
                ("kind".to_string(), "TEXT".to_string(), 1, 0),
                ("request_hash".to_string(), "TEXT".to_string(), 1, 0),
                ("reserved".to_string(), "REAL".to_string(), 1, 0),
                ("actual".to_string(), "REAL".to_string(), 0, 0),
                ("input_tokens".to_string(), "INTEGER".to_string(), 0, 0),
                ("output_tokens".to_string(), "INTEGER".to_string(), 0, 0),
                ("estimate".to_string(), "REAL".to_string(), 0, 0),
                ("estimate_tokens".to_string(), "INTEGER".to_string(), 0, 0),
            ]
        );
    }

    let ctx = CallContext::background();
    let held_id = budget.reserve_amount(&ctx, "deepseek", "h1", 0.25).unwrap();
    let mut lower = HashMap::new();
    lower.insert("deepseek".to_string(), 0.1);
    budget.set_caps(&lower).unwrap();

    let accounts = budget.accounts(&ctx).unwrap();
    assert_eq!(accounts.len(), 1);
    assert!(near(accounts[0].cap, 0.1));
    assert!(near(accounts[0].held, 0.25));

    let err = budget.reserve_amount(&ctx, "deepseek", "h2", 0.0).unwrap_err();
    assert!(err.is_budget_cap());

    budget
        .settle(
            &ctx,
            &held_id,
            Usage {
                input_tokens: 100,
                cny: 0.2,
                ..Usage::default()
            },
        )
        .unwrap();
    let (h, s) = read_account_held_spent(&db_path, "deepseek");
    assert!(near(h, 0.0) && near(s, 0.2));

    // Unlimited cap (+Inf) stores f64::MAX in SQLite and serializes "cap":null,"unlimited":true
    let mut unlim = HashMap::new();
    unlim.insert("deepseek".to_string(), UNLIMITED);
    budget.set_caps(&unlim).unwrap();
    let u_id = budget
        .reserve_within(&ctx, "deepseek", "h3", 0.25, BACKGROUND_SHARE, Usage::default())
        .unwrap();
    budget
        .settle(
            &ctx,
            &u_id,
            Usage {
                input_tokens: 10,
                cny: 0.2,
                ..Usage::default()
            },
        )
        .unwrap();

    let accs = budget.accounts(&ctx).unwrap();
    assert!(accs[0].unlimited && accs[0].cap.is_infinite());
    let stored_cap: f64 = Connection::open(&db_path)
        .unwrap()
        .query_row("SELECT cap FROM accounts WHERE kind='deepseek'", [], |r| r.get(0))
        .unwrap();
    assert_eq!(stored_cap, f64::MAX);

    let json_val: Value = serde_json::to_value(&accs[0]).unwrap();
    assert_eq!(json_val["cap"], Value::Null);
    assert_eq!(json_val["unlimited"], Value::Bool(true));

    let decoded: BudgetAccount = serde_json::from_str(
        r#"{"kind":"jev","cap":null,"spent":5,"held":1,"unlimited":true}"#,
    )
    .unwrap();
    assert!(decoded.unlimited && decoded.cap == 0.0);
    budget.close().unwrap();
}

#[test]
fn test_budget_legacy_migration_and_settle_holds() {
    let dir = temp_dir("budget-legacy");
    let db_path = dir.join("legacy-budget.db");
    {
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&db_path)
                .unwrap();
        }
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE accounts(kind TEXT PRIMARY KEY,cap REAL NOT NULL,spent REAL NOT NULL DEFAULT 0,held REAL NOT NULL DEFAULT 0);
             CREATE TABLE attempts(id TEXT PRIMARY KEY,kind TEXT NOT NULL,request_hash TEXT NOT NULL,reserved REAL NOT NULL,actual REAL,input_tokens INTEGER,output_tokens INTEGER);
             INSERT INTO accounts(kind,cap,spent,held) VALUES('jev',10,0.5,0.01);
             INSERT INTO attempts(id,kind,request_hash,reserved) VALUES('old','jev','h',0.01);",
        )
        .unwrap();
    }

    let b = Budget::open(&db_path).unwrap();
    let settled = b.settle_holds(&CallContext::background()).unwrap();
    assert_eq!(settled.len(), 1);
    assert_eq!(settled[0].kind, "jev");
    assert_eq!(settled[0].holds, 1);
    assert!(near(settled[0].held, 0.01) && near(settled[0].settled, 0.01));
    let (held, spent) = read_account_held_spent(&db_path, "jev");
    assert!(near(held, 0.0) && near(spent, 0.51));
    assert!(b.settle_holds(&CallContext::background()).unwrap().is_empty());
    b.close().unwrap();
}

#[test]
fn test_reserve_unknown_usage_and_step_hold() {
    let _env = ENV_LOCK.lock();
    std::env::set_var("UNIT_UNKNOWN_BUDGET_KEY", "unit-test-only");

    for strict in [false, true] {
        let calls = Arc::new(AtomicI64::new(0));
        let calls_srv = Arc::clone(&calls);
        let srv = MockServer::start(move |_, _| {
            if calls_srv.fetch_add(1, Ordering::SeqCst) == 0 {
                MockReply::ok_json(r#"{"choices":[{"message":{"content":"unmetered"}}]}"#)
            } else {
                MockReply::ok_json(DEEPSEEK_REPLY)
            }
        });

        let dir = temp_dir("unknown-budget");
        let db_path = dir.join("budget.db");
        let mut budgets = HashMap::new();
        budgets.insert("deepseek".to_string(), 0.35);

        let cfg = ModelsConfig {
            reserve_unknown_usage: strict,
            budget_file: db_path.to_string_lossy().into_owned(),
            budgets,
            planner: Some(ModelConfig {
                kind: "deepseek".to_string(),
                model: "deepseek-flash".to_string(),
                key_env: "UNIT_UNKNOWN_BUDGET_KEY".to_string(),
                test_endpoint: format!("{}/chat/completions", srv.base_url),
                max_attempts: 1,
                ..ModelConfig::default()
            }),
            ..ModelsConfig::default()
        };

        let (models, budget, _) = open_models(&cfg).unwrap();
        let planner = models.planner.as_ref().unwrap();
        let ctx = CallContext::background();

        assert!(planner.complete(&ctx, "s", "p").is_err());
        let second = planner.complete(&ctx, "s", "p");
        if !strict {
            assert!(second.is_ok());
            assert_eq!(calls.load(Ordering::SeqCst), 2);
        } else {
            let err = second.unwrap_err();
            assert!(err.is_budget_cap());
            assert_eq!(calls.load(Ordering::SeqCst), 1);
        }
        models.close().unwrap();
        close_model_files(budget.as_deref(), None);
    }

    // StepHold adoption without double-reserving
    let srv = MockServer::start(|n, _| {
        if n == 1 {
            MockReply::status(503)
        } else {
            MockReply::ok_json(DEEPSEEK_REPLY)
        }
    });
    let dir = temp_dir("step-hold");
    let db_path = dir.join("budget.db");
    let mut caps = HashMap::new();
    caps.insert("deepseek".to_string(), 0.55); // Enough for 2 attempts (0.25 + 0.25), not 3!
    let budget = Arc::new(Budget::open_with_caps(&db_path, Some(&caps)).unwrap());
    let p = Provider::new(
        ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_UNKNOWN_BUDGET_KEY".to_string(),
            test_endpoint: format!("{}/chat/completions", srv.base_url),
            ..ModelConfig::default()
        },
        Some(Arc::clone(&budget)),
    )
    .unwrap();
    p.set_quick_retries_for_test();

    let ctx = CallContext::background();
    let hold = budget.reserve_hold(&ctx, "deepseek", "step-hash", 0.25).unwrap();
    let step_ctx = ctx.with_step_hold(Some(Arc::clone(&hold)));
    let (txt, usage) = p.complete(&step_ctx, "s", "p").unwrap();
    assert_eq!(txt, "ok");
    assert!(near(usage.cny, DEEPSEEK_REPLY_CNY));
    assert_eq!(hold.ledger_hold_id().split(',').count(), 2);
    let (handled, released, settled_cost) = hold.provider_resolution();
    assert!(handled && !released && near(settled_cost, DEEPSEEK_REPLY_CNY));
    let (h, s) = read_account_held_spent(&db_path, "deepseek");
    assert!(near(h, 0.0) && near(s, DEEPSEEK_REPLY_CNY));
}

// -----------------------------------------------------------------------------
// 3. MODEL CACHE TESTS
// -----------------------------------------------------------------------------

#[test]
fn test_model_cache_replay_and_concurrent_open() {
    let _env = ENV_LOCK.lock();
    std::env::set_var("UNIT_OPENAI_CREDENTIAL", "test-only-placeholder");

    let dir = temp_dir("modelcache");
    let cache_path = dir.join("eval").join("model-cache.db");
    let budget_path = dir.join("budget.db");

    assert!(ModelCache::open("relative/cache.db").is_err());
    assert!(ModelCache::open(&dir).is_err());

    // 20 concurrent opens racing WAL mode switch
    let race_path = dir.join("race-cache.db");
    let mut handles = Vec::new();
    for _ in 0..8 {
        let rp = race_path.clone();
        handles.push(std::thread::spawn(move || ModelCache::open(&rp).unwrap()));
    }
    for h in handles {
        h.join().unwrap().close().unwrap();
    }

    let cache = Arc::new(ModelCache::open(&cache_path).unwrap());
    let budget = Arc::new(Budget::open(&budget_path).unwrap());
    let srv = MockServer::start(|_, _| {
        MockReply::ok_json(
            r#"{"choices":[{"message":{"content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1000,"completion_tokens":10}}"#,
        )
    });

    let mut p = Provider::new(
        ModelConfig {
            kind: "openai".to_string(),
            model: "test-model".to_string(),
            base_url: format!("{}/v1", srv.base_url),
            key_env: "UNIT_OPENAI_CREDENTIAL".to_string(),
            price_in: 1.0,
            price_out: 2.0,
            max_attempts: 1,
            ..ModelConfig::default()
        },
        Some(Arc::clone(&budget)),
    )
    .unwrap();
    p.set_impatient_for_test();
    p.set_cache(Some(Arc::clone(&cache)));

    let ctx = CallContext::background();
    let (text, live) = p.complete(&ctx, "system", "prompt").unwrap();
    assert_eq!(text, "hello");
    assert_eq!(live.cached, 0);
    assert!(near(live.usd, 0.00102));

    // Replayed call makes no HTTP request and no budget attempt
    let (text2, replayed) = p.complete(&ctx, "system", "prompt").unwrap();
    assert_eq!(text2, "hello");
    assert_eq!(replayed.cached, 1);
    assert_eq!(srv.count(), 1);
    assert_eq!(read_budget_attempts(&budget_path).len(), 1);

    // Closed cache degrades gracefully to live calls without failing
    cache.close().unwrap();
    let (text3, live2) = p.complete(&ctx, "system", "prompt").unwrap();
    assert_eq!(text3, "hello");
    assert_eq!(live2.cached, 0);
    assert_eq!(srv.count(), 2);
}

// -----------------------------------------------------------------------------
// 4. KEYS, BASE URL & CHECK KEY TESTS
// -----------------------------------------------------------------------------

#[test]
fn test_provider_keys_baseurl_and_check_key() {
    let _env = ENV_LOCK.lock();
    assert_eq!(fingerprint("abc"), "ba7816bf8f01");
    assert!(valid_base_url("https://api.openai.com/v1"));
    assert!(valid_base_url("http://127.0.0.1:8000/v1"));
    assert!(valid_base_url("http://localhost/v1"));
    assert!(!valid_base_url("http://api.example.com/v1"));
    assert!(!valid_base_url("https://user:secret@api.example.com/v1"));
    assert!(!valid_base_url("https://api.example.com/v1?x=1"));
    assert!(!valid_base_url("https://api.example.com/v1#x"));

    assert!(valid_key("12345678"));
    assert!(!valid_key("1234567"));
    assert!(!valid_key("has space"));

    std::env::set_var("UNIT_CHECK_DS", "host-deepseek-0001");
    std::env::set_var("UNIT_CHECK_JEV", "host-jev-0001");

    let mode = Arc::new(Mutex::new((200i32, 200i32)));
    let mode_srv = Arc::clone(&mode);
    let srv = MockServer::start(move |_, req| {
        let (m_status, c_status) = *mode_srv.lock();
        let st = if req.method == "GET" {
            m_status
        } else {
            c_status
        };
        if st == -1 {
            MockReply::DropConnection
        } else {
            MockReply::status(st as u16)
        }
    });

    let dir = temp_dir("check-key");
    let budget_path = dir.join("budget.db");
    let cfg = ModelsConfig {
        planner: Some(ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_CHECK_DS".to_string(),
            test_endpoint: format!("{}/chat/completions", srv.base_url),
            ..ModelConfig::default()
        }),
        judge: Some(ModelConfig {
            kind: "jev".to_string(),
            model: "jev-1.13.0".to_string(),
            key_env: "UNIT_CHECK_JEV".to_string(),
            test_endpoint: format!("{}/v1/systemone", srv.base_url),
            ..ModelConfig::default()
        }),
        budget_file: budget_path.to_string_lossy().into_owned(),
        ..ModelsConfig::default()
    };

    let keys = Arc::new(ProviderKeys::new(&cfg));
    let (models, budget, _) = open_models_with(&cfg, Some(Arc::clone(&keys))).unwrap();
    let log = Arc::new(AttemptLog::default());
    models.observe(Some(log.clone()));

    let ctx = CallContext::background();
    let ck = models.check_key(&ctx, "deepseek", "candidate-key-0001").unwrap();
    assert_eq!(ck.via, KEY_CHECK_MODELS);
    assert_eq!(ck.status, 200);
    assert_eq!(srv.requests().last().unwrap().path, "/models");
    assert_eq!(srv.requests().last().unwrap().version, "HTTP/1.1");

    // 404 on /models falls back to completion POST
    *mode.lock() = (404, 200);
    let ck2 = models.check_key(&ctx, "deepseek", "candidate-key-0001").unwrap();
    assert_eq!(ck2.via, KEY_CHECK_COMPLETION);
    assert_eq!(ck2.status, 200);

    // 401 -> ErrKeyRejected without leaking key in error string
    *mode.lock() = (401, 200);
    let err = models
        .check_key(&ctx, "deepseek", "candidate-key-0001")
        .unwrap_err();
    assert!(err.is_key_rejected());
    assert!(!err.to_string().contains("candidate-key-0001"));
    assert_eq!(err.key_check().unwrap().status, 401);

    // Dropped connection -> ErrKeyCheckUnavailable
    *mode.lock() = (-1, 200);
    let err2 = models
        .check_key(&ctx, "jev", "candidate-key-0001")
        .unwrap_err();
    assert!(err2.is_key_check_unavailable());

    // Zero observer, rejection, breaker, or budget side effects
    assert!(log.seen().is_empty());
    assert_eq!(models.rejections()["deepseek"], 0);
    assert!(read_budget_attempts(&budget_path).is_empty());

    models.close().unwrap();
    close_model_files(budget.as_deref(), None);
}

// -----------------------------------------------------------------------------
// 5. CHOICES, REASONING, RESPONSES & JEV UTF-16 TESTS
// -----------------------------------------------------------------------------

#[test]
fn test_choices_runtime_reasoning_responses_and_jev_utf16() {
    let _env = ENV_LOCK.lock();
    std::env::set_var("UNIT_CHOICE_OPENAI", "sk-unit-openai-0001");
    std::env::set_var("UNIT_CHOICE_DEEPSEEK", "unit-deepseek-0001");
    std::env::set_var("UNIT_CHOICE_JEV", "unit-jev-0001");

    let srv = MockServer::start(|_, req| {
        if req.path.ends_with("/responses") {
            MockReply::ok_json(
                r#"{"status":"completed","output":[{"type":"reasoning","summary":[]},{"type":"message","content":[{"type":"output_text","text":"{\"ok\":"},{"type":"output_text","text":"true}"}]}],"usage":{"input_tokens":1000,"input_tokens_details":{"cached_tokens":200},"output_tokens":2000}}"#,
            )
        } else if req.path.ends_with("/systemone") {
            let parsed: Value = serde_json::from_slice(&req.body).unwrap_or_default();
            let mut answers = serde_json::Map::new();
            if let Some(qs) = parsed.get("questions").and_then(|q| q.as_object()) {
                for k in qs.keys() {
                    answers.insert(k.clone(), json!({ "type": "noul", "noul": 0.5 }));
                }
            }
            MockReply::ok_json(
                json!({
                    "model": "jev-1.13.0",
                    "answers": answers,
                    "usage": { "input_tokens": 1000, "output_tokens": 1 }
                })
                .to_string(),
            )
        } else {
            MockReply::ok_json(
                r#"{"choices":[{"message":{"content":"{\"ok\":true}"},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":10}}"#,
            )
        }
    });

    let dir = temp_dir("choices");
    let budget_path = dir.join("budget.db");
    let mut choices = HashMap::new();
    choices.insert(
        ROLE_PLANNER.to_string(),
        vec![
            ModelConfig {
                kind: "openai".to_string(),
                model: "gpt-6-astra".to_string(),
                base_url: format!("{}/v1", srv.base_url),
                key_env: "UNIT_CHOICE_OPENAI".to_string(),
                api: "responses".to_string(),
                reasoning_effort: "high".to_string(),
                price_in: 2.0,
                price_out: 8.0,
                ..ModelConfig::default()
            },
            ModelConfig {
                kind: "local".to_string(),
                model: "local-test".to_string(),
                base_url: format!("{}/v1", srv.base_url),
                ..ModelConfig::default()
            },
        ],
    );

    let cfg = ModelsConfig {
        planner: Some(ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_CHOICE_DEEPSEEK".to_string(),
            test_endpoint: format!("{}/chat/completions", srv.base_url),
            ..ModelConfig::default()
        }),
        judge: Some(ModelConfig {
            kind: "jev".to_string(),
            model: "jev-1.13.0".to_string(),
            key_env: "UNIT_CHOICE_JEV".to_string(),
            test_endpoint: format!("{}/v1/systemone", srv.base_url),
            ..ModelConfig::default()
        }),
        choices,
        budget_file: budget_path.to_string_lossy().into_owned(),
        ..ModelsConfig::default()
    };

    let (models, budget, _) = open_models(&cfg).unwrap();
    let ctx = CallContext::background();
    let planner = models.planner.as_ref().unwrap();

    // Initially DeepSeek with thinking disabled
    let (txt, _) = planner.complete(&ctx, "a <b> & c", "p").unwrap();
    assert_eq!(txt, "{\"ok\":true}");
    let last_req = srv.requests().pop().unwrap();
    let raw_body_str = String::from_utf8(last_req.body.clone()).unwrap();
    assert!(raw_body_str.contains("\"a <b> & c\"")); // No HTML escaping!
    let sent_json: Value = serde_json::from_str(&raw_body_str).unwrap();
    assert_eq!(sent_json["thinking"]["type"], "disabled");

    // Switch planner to OpenAI Responses API at effort "low"
    models
        .use_candidate(
            ROLE_PLANNER,
            "openai:gpt-6-astra",
            Some(&Reasoning {
                thinking: true,
                effort: "low".to_string(),
            }),
        )
        .unwrap();
    let (rtxt, rusage) = planner.complete_json(&ctx, "sys", "prompt").unwrap();
    assert_eq!(rtxt, "{\"ok\":true}");
    assert_eq!(rusage.cache_hit_tokens, 200);
    assert!(near(rusage.usd, 1000.0 * 2.0 / 1e6 + 2000.0 * 8.0 / 1e6));
    let resp_req = srv.requests().pop().unwrap();
    assert_eq!(resp_req.path, "/v1/responses");
    let resp_body: Value = serde_json::from_slice(&resp_req.body).unwrap();
    assert_eq!(resp_body["reasoning"]["effort"], "low");
    assert_eq!(
        resp_body["max_output_tokens"],
        json!(2048 + DEFAULT_REASONING_TOKENS)
    );
    assert_eq!(resp_body["text"]["format"]["type"], "json_object");

    // JEV exact 96,000 UTF-16 limit check (with emoji=2 units, CJK=1 unit, <&>\u2028\u2029=1 unit)
    let judge = models.judge.as_ref().unwrap();
    let mut one_q = HashMap::new();
    one_q.insert("q0".to_string(), binary_q("Is it current?"));
    let head = r#"{"state":""#;
    let tail = r#"","questions":{"q0":{"type":"noul","instructions":"Is it current?"}}}"#;
    let prefix = "<&>\u{2028}\u{2029}";
    let room = 96_000 - js_len(&format!("{head}{prefix}{tail}"));
    let exact_state = format!(
        "{}{}{}",
        prefix,
        "😀".repeat(room / 2),
        "记".repeat(room % 2)
    );
    let (ans, _) = judge
        .decide(&ctx, &Value::String(exact_state.clone()), &one_q)
        .unwrap();
    assert_eq!(ans["q0"], 0.5);
    let jev_sent = String::from_utf8(srv.requests().pop().unwrap().body).unwrap();
    assert!(jev_sent.starts_with(r#"{"model":"jev-1.13.0","state":"#));

    let too_big_state = format!("{exact_state}记");
    let err = judge
        .decide(&ctx, &Value::String(too_big_state), &one_q)
        .unwrap_err();
    assert!(err.is_request_too_large());

    models.close().unwrap();
    close_model_files(budget.as_deref(), None);
}

// -----------------------------------------------------------------------------
// 6. RESILIENCE, THROTTLE, BREAKER, BULKHEAD, BODY IDLE, SETTLEMENT & CLOSE
// -----------------------------------------------------------------------------

#[test]
fn test_resilience_retries_throttle_rejections_and_breaker() {
    let _env = ENV_LOCK.lock();
    std::env::set_var("UNIT_RES_DS", "test-only-placeholder");

    // A) 503 twice then 200 -> 2 released reservations, 1 settled, outcomes "retryable retryable ok"
    let srv = MockServer::start(|n, _| {
        if n <= 2 {
            MockReply::status(503)
        } else {
            MockReply::ok_json(DEEPSEEK_REPLY)
        }
    });
    let dir = temp_dir("resilience");
    let bpath = dir.join("budget.db");
    let budget = Arc::new(Budget::open(&bpath).unwrap());
    let p = Provider::new_arc(
        ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_RES_DS".to_string(),
            test_endpoint: srv.base_url.clone(),
            ..ModelConfig::default()
        },
        Some(Arc::clone(&budget)),
    )
    .unwrap();
    p.set_quick_retries_for_test();
    let log = Arc::new(AttemptLog::default());
    let models = Models {
        planner: Some(p.clone()),
        ..Models::default()
    };
    models.observe(Some(log.clone()));

    let ctx = CallContext::background();
    let (txt, usage) = p.complete(&ctx, "s", "p").unwrap();
    assert_eq!(txt, "ok");
    assert_eq!(log.outcomes(), "retryable retryable ok");
    let atts = read_budget_attempts(&bpath);
    assert_eq!(atts.len(), 3);
    assert_eq!(atts[0].actual, Some(0.0));
    assert_eq!(atts[1].actual, Some(0.0));
    assert!(near(atts[2].actual.unwrap(), usage.cny));

    // B) Patient throttling on 429 without Retry-After does not consume maxAttempts or open breaker!
    let storm_srv = MockServer::start(|n, _| {
        if n <= 3 {
            MockReply::status(429) // 3 throttled retries
        } else if n <= 5 {
            MockReply::status(503) // 2 normal retries (within Interactive's 4 maxAttempts!)
        } else {
            MockReply::ok_json(DEEPSEEK_REPLY)
        }
    });
    let p_storm = Provider::new_arc(
        ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_RES_DS".to_string(),
            test_endpoint: storm_srv.base_url.clone(),
            ..ModelConfig::default()
        },
        Some(Arc::clone(&budget)),
    )
    .unwrap();
    p_storm.set_patient_scale_for_test(0.0, Duration::from_millis(10), Duration::from_secs(2));
    for _ in 0..50 {
        p_storm.retries.called();
    }
    let storm_log = Arc::new(AttemptLog::default());
    p_storm.set_observer(Some(storm_log.clone()));
    let (stxt, _) = p_storm.complete(&ctx, "s", "p").unwrap();
    assert_eq!(stxt, "ok");
    assert_eq!(
        storm_log.outcomes(),
        "throttled throttled throttled retryable retryable ok"
    );
    assert_eq!(p_storm.breaker_state(), BREAKER_CLOSED);

    // C) Rejections (401/402/403) are counted, not retried, never open breaker
    let rej_srv = MockServer::start(|_, _| MockReply::status(402));
    let p_rej = Provider::new_arc(
        ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_RES_DS".to_string(),
            test_endpoint: rej_srv.base_url.clone(),
            ..ModelConfig::default()
        },
        Some(Arc::clone(&budget)),
    )
    .unwrap();
    let m_rej = Models {
        planner: Some(p_rej.clone()),
        ..Models::default()
    };
    let r_err = p_rej.complete(&ctx, "s", "p").unwrap_err();
    assert!(r_err.is_model_unavailable());
    assert_eq!(rej_srv.count(), 1);
    assert_eq!(m_rej.rejections()["deepseek"], 1);
    assert_eq!(p_rej.breaker_state(), BREAKER_CLOSED);

    // D) 10 consecutive 503s open circuit breaker; 11th fails fast with BreakerOpen; half_open_breakers probes
    let down_srv = MockServer::start(|n, _| {
        if n <= 10 {
            MockReply::status(503)
        } else {
            MockReply::ok_json(DEEPSEEK_REPLY)
        }
    });
    let p_down = Provider::new_arc(
        ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_RES_DS".to_string(),
            test_endpoint: down_srv.base_url.clone(),
            max_attempts: 1,
            ..ModelConfig::default()
        },
        Some(Arc::clone(&budget)),
    )
    .unwrap();
    let m_down = Models {
        planner: Some(p_down.clone()),
        ..Models::default()
    };
    for _ in 0..10 {
        let e = p_down.complete(&ctx, "s", "p").unwrap_err();
        assert!(e.is_model_unavailable() && !e.is_breaker_open());
    }
    assert_eq!(p_down.breaker_state(), BREAKER_OPEN);
    assert_eq!(m_down.breaker_trips()["deepseek"], 1);
    let fast_err = p_down.complete(&ctx, "s", "p").unwrap_err();
    assert!(fast_err.is_breaker_open());
    assert_eq!(down_srv.count(), 10);

    m_down.half_open_breakers();
    assert_eq!(p_down.breaker_state(), BREAKER_HALF_OPEN);
    p_down.complete(&ctx, "s", "p").unwrap();
    p_down.complete(&ctx, "s", "p").unwrap();
    assert_eq!(p_down.breaker_state(), BREAKER_CLOSED);
}

#[test]
fn test_body_idle_keepalive_queued_release_and_close_within() {
    let _env = ENV_LOCK.lock();
    std::env::set_var("UNIT_IDLE_DS", "test-only-placeholder");

    // A) Body idle timeout cuts mid-body stall, while periodic keep-alive newlines succeed!
    let stall_srv = MockServer::start(|n, _| {
        if n == 1 {
            MockReply::StallMidBody {
                prefix: DEEPSEEK_REPLY[..20].as_bytes().to_vec(),
                hold_ms: 2_000,
            }
        } else {
            MockReply::KeepAliveLines {
                lines: 6,
                interval_ms: 40,
                final_body: DEEPSEEK_REPLY.as_bytes().to_vec(),
            }
        }
    });
    let dir = temp_dir("idle-close");
    let bpath = dir.join("budget.db");
    let budget = Arc::new(Budget::open(&bpath).unwrap());
    let p_idle = Provider::new_arc(
        ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_IDLE_DS".to_string(),
            test_endpoint: stall_srv.base_url.clone(),
            timeout_seconds: 10,
            max_attempts: 1,
            ..ModelConfig::default()
        },
        Some(Arc::clone(&budget)),
    )
    .unwrap();
    p_idle.set_body_idle_for_test(CallClass::Interactive, Duration::from_millis(120));

    let ctx = CallContext::background();
    let idle_err = p_idle.complete(&ctx, "s", "p").unwrap_err();
    assert!(idle_err.is_attempt_timeout());
    assert!(!counted_error(&ctx, &idle_err));

    // Second request sends 6 keepalive newlines every 40ms (240ms > 120ms idle) then body -> succeeds!
    let (ka_txt, _) = p_idle.complete(&ctx, "s", "p").unwrap();
    assert_eq!(ka_txt, "ok");

    // B) CloseWithin cuts abandoned in-flight request at deadline and settles at input estimate!
    let sent_len = Arc::new(AtomicUsize::new(0));
    let sent_srv = Arc::clone(&sent_len);
    let hang_srv = MockServer::start(move |_, req| {
        sent_srv.store(req.body.len(), Ordering::SeqCst);
        MockReply::StallBeforeHeaders { hold_ms: 10_000 }
    });
    let bpath2 = dir.join("close-budget.db");
    let budget2 = Arc::new(Budget::open(&bpath2).unwrap());
    let p_close = Provider::new_arc(
        ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_IDLE_DS".to_string(),
            test_endpoint: hang_srv.base_url.clone(),
            timeout_seconds: 30,
            attempt_timeout_seconds: 1,
            max_attempts: 1,
            ..ModelConfig::default()
        },
        Some(Arc::clone(&budget2)),
    )
    .unwrap();
    p_close.set_attempt_timeout_for_test(CallClass::Interactive, Duration::from_millis(150));

    let ab_err = p_close.complete(&ctx, "s", "p").unwrap_err();
    assert!(ab_err.is_attempt_timeout());
    // While abandoned request runs in background, reservation is still held
    let (held_mid, _) = read_account_held_spent(&bpath2, "deepseek");
    assert!(near(held_mid, 0.25));

    let (close_ctx, _c) = ctx.with_timeout(Duration::from_millis(150));
    let close_err = p_close.close_within(&close_ctx).unwrap_err();
    assert!(close_err
        .to_string()
        .contains("cut 1 model request still in flight"));

    let (held_after, spent_after) = read_account_held_spent(&bpath2, "deepseek");
    let expected_est = (sent_len.load(Ordering::SeqCst) as f64) * 2.0 / 1e6;
    assert!(near(held_after, 0.0));
    assert!(near(spent_after, expected_est));

    // Subsequent call after close fails immediately without network request
    let after_err = p_close.complete(&ctx, "s", "p").unwrap_err();
    assert!(after_err.is_provider_closed() && after_err.is_model_unavailable());
    assert_eq!(hang_srv.count(), 1);
}

#[test]
fn test_background_reserve_and_invalid_reply_retried_once() {
    let _env = ENV_LOCK.lock();
    std::env::set_var("UNIT_BG_DS", "test-only-placeholder");
    std::env::set_var("UNIT_BG_JEV", "test-only-placeholder");

    // A) Background 90% share vs Flush/Interactive 100% share
    let ok_srv = MockServer::start(|_, _| MockReply::ok_json(DEEPSEEK_REPLY));
    let dir = temp_dir("bg-reserve");
    let bpath = dir.join("budget.db");
    let mut caps = HashMap::new();
    caps.insert("deepseek".to_string(), 1.0);
    let budget = Arc::new(Budget::open_with_caps(&bpath, Some(&caps)).unwrap());
    Connection::open(&bpath)
        .unwrap()
        .execute("INSERT INTO accounts(kind,cap,spent,held) VALUES('deepseek',1.0,0.7,0)", [])
        .unwrap();

    let p = Provider::new_arc(
        ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_BG_DS".to_string(),
            test_endpoint: ok_srv.base_url.clone(),
            ..ModelConfig::default()
        },
        Some(Arc::clone(&budget)),
    )
    .unwrap();

    let ctx = CallContext::background();
    let bg_err = p
        .complete(&ctx.consolidation_calls(), "s", "p")
        .unwrap_err();
    assert!(bg_err.is_background_reserve() && bg_err.is_budget_cap());
    assert_eq!(ok_srv.count(), 0);

    // Flush call skips the 10% reserve and consolidation_calls preserves Flush!
    let flush_ctx = ctx.with_call_class(CallClass::Flush).consolidation_calls();
    assert_eq!(flush_ctx.call_class(), CallClass::Flush);
    let (ftxt, _) = p.complete(&flush_ctx, "s", "p").unwrap();
    assert_eq!(ftxt, "ok");

    // B) Invalid reply (JEV & DeepSeek) retried once, settled at usage when envelope parses
    let inv_srv = MockServer::start(|n, _| {
        if n == 1 {
            MockReply::ok_json(
                r#"{"model":"jev-1.13.0","answers":{},"usage":{"input_tokens":1000,"output_tokens":1}}"#,
            )
        } else {
            MockReply::ok_json(JEV_REPLY)
        }
    });
    let p_jev = Provider::new_arc(
        ModelConfig {
            kind: "jev".to_string(),
            model: "jev-1.13.0".to_string(),
            key_env: "UNIT_BG_JEV".to_string(),
            test_endpoint: inv_srv.base_url.clone(),
            ..ModelConfig::default()
        },
        Some(Arc::clone(&budget)),
    )
    .unwrap();
    p_jev.set_quick_retries_for_test();
    let mut qs = HashMap::new();
    qs.insert("a".to_string(), binary_q("Relevant?"));
    let (ans, total_u) = p_jev.decide(&ctx, &json!("evidence"), &qs).unwrap();
    assert_eq!(ans["a"], 0.8);
    assert_eq!(inv_srv.count(), 2);
    // Both the invalid metered attempt and the valid retry were settled -> total usage = 2 * JEV_REPLY_USD
    assert!(near(total_u.usd, 2.0 * JEV_REPLY_USD));
    let (jh, js) = read_account_held_spent(&bpath, "jev");
    assert!(near(jh, 0.0) && near(js, 2.0 * JEV_REPLY_USD));
}

#[test]
fn test_every_reservation_settles_matrix_and_queued_release() {
    let _env = ENV_LOCK.lock();
    std::env::set_var("UNIT_MAT_DS", "test-only-placeholder");

    // Matrix of fault modes: every single reservation must settle (either at usage, input estimate, or released at 0), leaving 0 held!
    enum Expect {
        Usage(f64),
        Estimate,
        Released,
    }

    let cases: Vec<(&str, Box<dyn Fn() -> MockReply + Send + Sync>, Expect)> = vec![
        (
            "non-envelope prose",
            Box::new(|| MockReply::ok_json("upstream degraded")),
            Expect::Estimate,
        ),
        (
            "envelope without choices",
            Box::new(|| {
                MockReply::ok_json(
                    r#"{"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":10}}"#,
                )
            }),
            Expect::Usage(DEEPSEEK_REPLY_CNY),
        ),
        (
            "missing metering",
            Box::new(|| {
                MockReply::ok_json(
                    r#"{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}"#,
                )
            }),
            Expect::Estimate,
        ),
        (
            "zero prompt tokens rejected by budget",
            Box::new(|| {
                MockReply::ok_json(
                    r#"{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":0,"completion_tokens":0}}"#,
                )
            }),
            Expect::Estimate,
        ),
        (
            "202 Accepted non-200 2xx",
            Box::new(|| MockReply::status(202)),
            Expect::Estimate,
        ),
        (
            "oversized >8MiB reply",
            Box::new(|| MockReply::ok_json(" ".repeat(MAX_REPLY_BYTES + 32))),
            Expect::Estimate,
        ),
        (
            "reset after send",
            Box::new(|| MockReply::DropConnection),
            Expect::Estimate,
        ),
        (
            "reset mid-body",
            Box::new(|| MockReply::ResetMidBody {
                prefix: DEEPSEEK_REPLY[..20].as_bytes().to_vec(),
            }),
            Expect::Estimate,
        ),
        (
            "429 throttled",
            Box::new(|| MockReply::status(429)),
            Expect::Released,
        ),
        (
            "503 unavailable",
            Box::new(|| MockReply::status(503)),
            Expect::Released,
        ),
    ];

    let ctx = CallContext::background();
    for (name, reply_fn, expect) in cases {
        let srv = MockServer::start(move |_, _| reply_fn());
        let dir = temp_dir("matrix");
        let bpath = dir.join("budget.db");
        let budget = Arc::new(Budget::open(&bpath).unwrap());
        let p = Provider::new_arc(
            ModelConfig {
                kind: "deepseek".to_string(),
                model: "deepseek-flash".to_string(),
                key_env: "UNIT_MAT_DS".to_string(),
                test_endpoint: srv.base_url.clone(),
                max_attempts: 1,
                ..ModelConfig::default()
            },
            Some(Arc::clone(&budget)),
        )
        .unwrap();
        p.set_impatient_for_test();

        let call_err = p.complete(&ctx, "s", "p").unwrap_err();
        p.close().unwrap();

        let (held, spent) = read_account_held_spent(&bpath, "deepseek");
        let atts = read_budget_attempts(&bpath);
        assert!(near(held, 0.0), "{name} left held={held} (err={call_err})");
        assert_eq!(atts.len(), 1, "{name} attempts len (err={call_err})");
        let body_len = srv.requests()[0].body.len();
        let want = match expect {
            Expect::Released => 0.0,
            Expect::Usage(u) => u,
            Expect::Estimate => (body_len as f64) * 2.0 / 1e6,
        };
        assert!(
            near(spent, want) && near(atts[0].actual.unwrap(), want),
            "{name}: spent={spent}, want={want}, err={call_err}"
        );
    }

    // Queued request waiting on full connection pool (2 connections busy) that times out is NEVER sent -> released at 0!
    let gate = Arc::new(tokio::sync::Notify::new());
    let gate_srv = Arc::clone(&gate);
    let pool_srv = MockServer::start(move |_, _| {
        // Block inside runtime? No, MockServer handler is synchronous returning MockReply, so use StallBeforeHeaders or wait!
        let _ = &gate_srv;
        MockReply::StallBeforeHeaders { hold_ms: 600 }
    });
    let dir = temp_dir("pool-queue");
    let bpath = dir.join("budget.db");
    let budget = Arc::new(Budget::open(&bpath).unwrap());
    let p_pool = Provider::new_arc(
        ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_MAT_DS".to_string(),
            test_endpoint: pool_srv.base_url.clone(),
            max_attempts: 1,
            ..ModelConfig::default()
        },
        Some(Arc::clone(&budget)),
    )
    .unwrap();
    p_pool.set_max_conns_for_test(2);

    let mut bg_threads = Vec::new();
    for _ in 0..2 {
        let p_c = Arc::clone(&p_pool);
        bg_threads.push(std::thread::spawn(move || {
            let _ = p_c.complete(&CallContext::background(), "s", "hold");
        }));
    }
    while pool_srv.count() < 2 {
        std::thread::sleep(Duration::from_millis(5));
    }
    let (short_ctx, _sc) = ctx.with_timeout(Duration::from_millis(80));
    let q_err = p_pool.complete(&short_ctx, "s", "queued").unwrap_err();
    assert!(q_err.to_string().contains("reservation released"));
    assert_eq!(pool_srv.count(), 2); // 3rd request never reached server!
    for t in bg_threads {
        let _ = t.join();
    }
    p_pool.close().unwrap();
    let atts = read_budget_attempts(&bpath);
    assert_eq!(atts.len(), 3);
    assert!(atts.iter().any(|a| a.actual == Some(0.0) && near(a.reserved, 0.25)));
}

#[test]
fn test_retry_after_header_inflight_key_swap_and_blank_env_autowire() {
    let _env = ENV_LOCK.lock();

    // A) Blank environment MUST NOT activate any LLM!
    let saved_openai = std::env::var("OPENAI_API_KEY").ok();
    let saved_ds = std::env::var("DEEPSEEK_API_KEY").ok();
    let saved_local = std::env::var(ENV_HORIZON_LOCAL_BASE_URL).ok();
    let saved_model = std::env::var(ENV_HORIZON_MODEL).ok();

    std::env::remove_var("OPENAI_API_KEY");
    std::env::remove_var("DEEPSEEK_API_KEY");
    std::env::remove_var(ENV_HORIZON_LOCAL_BASE_URL);
    std::env::set_var(ENV_HORIZON_MODEL, "some-model-name");
    assert!(
        auto_model_config_from_env().is_none(),
        "blank credentials must never activate LLM even if MNEMON_HORIZON_MODEL is set"
    );

    std::env::set_var("OPENAI_API_KEY", "   ");
    std::env::set_var("DEEPSEEK_API_KEY", "");
    assert!(auto_model_config_from_env().is_none());

    std::env::set_var("OPENAI_API_KEY", "sk-test-openai-key");
    std::env::remove_var(ENV_HORIZON_MODEL);
    let auto_oa = auto_model_config_from_env().unwrap();
    assert_eq!(auto_oa.kind, "openai");
    assert_eq!(auto_oa.model, "gpt-4.1-mini");

    std::env::remove_var("OPENAI_API_KEY");
    std::env::set_var("DEEPSEEK_API_KEY", "ds-test-key-1234");
    let auto_ds = auto_model_config_from_env().unwrap();
    assert_eq!(auto_ds.kind, "deepseek");
    assert_eq!(auto_ds.model, "deepseek-chat");

    std::env::remove_var("DEEPSEEK_API_KEY");
    std::env::set_var(ENV_HORIZON_LOCAL_BASE_URL, "http://127.0.0.1:11434/v1");
    let auto_loc = auto_model_config_from_env().unwrap();
    assert_eq!(auto_loc.kind, "local");
    assert_eq!(auto_loc.base_url, "http://127.0.0.1:11434/v1");

    // Restore saved env vars
    match saved_openai {
        Some(v) => std::env::set_var("OPENAI_API_KEY", v),
        None => std::env::remove_var("OPENAI_API_KEY"),
    }
    match saved_ds {
        Some(v) => std::env::set_var("DEEPSEEK_API_KEY", v),
        None => std::env::remove_var("DEEPSEEK_API_KEY"),
    }
    match saved_local {
        Some(v) => std::env::set_var(ENV_HORIZON_LOCAL_BASE_URL, v),
        None => std::env::remove_var(ENV_HORIZON_LOCAL_BASE_URL),
    }
    match saved_model {
        Some(v) => std::env::set_var(ENV_HORIZON_MODEL, v),
        None => std::env::remove_var(ENV_HORIZON_MODEL),
    }

    // B) Retry-After header wait + in-flight BYOK key swap preservation
    std::env::set_var("UNIT_SWAP_DS", "host-deepseek-0001");
    let srv = MockServer::start(|n, _| {
        if n == 1 {
            MockReply::status_with_retry_after(429, "1")
        } else {
            MockReply::ok_json(DEEPSEEK_REPLY)
        }
    });

    let dir = temp_dir("retry-after");
    let bpath = dir.join("budget.db");
    let cfg = ModelsConfig {
        planner: Some(ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_SWAP_DS".to_string(),
            test_endpoint: srv.base_url.clone(),
            ..ModelConfig::default()
        }),
        budget_file: bpath.to_string_lossy().into_owned(),
        ..ModelsConfig::default()
    };
    let keys = Arc::new(ProviderKeys::new(&cfg));
    let (models, budget, _) = open_models_with(&cfg, Some(Arc::clone(&keys))).unwrap();
    let log = Arc::new(AttemptLog::default());
    models.observe(Some(log.clone()));

    let planner = Arc::clone(models.planner.as_ref().unwrap());
    let keys_swap = Arc::clone(&keys);
    let srv_check_ref = &srv;

    std::thread::scope(|s| {
        let call_handle = s.spawn(|| {
            planner
                .complete(&CallContext::background(), "s", "p")
                .unwrap()
        });
        while srv_check_ref.count() < 1 {
            std::thread::sleep(Duration::from_millis(5));
        }
        // Swap account key while call 1 is waiting out Retry-After: 1s!
        let mut acc = HashMap::new();
        acc.insert("deepseek".to_string(), "account-deepseek-0001".to_string());
        keys_swap.set_account(Some(&acc)).unwrap();
        let (txt, _) = call_handle.join().unwrap();
        assert_eq!(txt, "ok");
    });

    // Next call uses the newly swapped account key
    models
        .planner
        .as_ref()
        .unwrap()
        .complete(&CallContext::background(), "s", "p2")
        .unwrap();

    let reqs = srv.requests();
    assert_eq!(reqs.len(), 3);
    // Retry-After: 1 honoured (>= 950ms gap)
    assert!(reqs[1].arrived.duration_since(reqs[0].arrived) >= Duration::from_millis(950));
    // First call's retry kept initial host key; second call used account key!
    assert_eq!(reqs[0].auth, "Bearer host-deepseek-0001");
    assert_eq!(reqs[1].auth, "Bearer host-deepseek-0001");
    assert_eq!(reqs[2].auth, "Bearer account-deepseek-0001");
    assert_eq!(log.counts()["throttled"], 1);
    assert_eq!(log.counts()["ok"], 2);

    models.close().unwrap();
    close_model_files(budget.as_deref(), None);
}

