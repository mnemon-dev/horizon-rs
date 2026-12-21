use std::collections::BTreeMap;
use std::fs;
use std::sync::Arc;
use std::time::Duration;

use axum::http::{HeaderMap, HeaderValue};

use crate::lexical_query::{
    basic_lexical_tokens, extract_recent_lexical_context, is_anaphoric_query,
    sanitize_lexical_query, RecentTurn,
};
use crate::logs::{parse_line_query, Event, LineMemory, LogLevel};
use crate::private_files::{check_state_file, read_private_file, write_private_file};
use crate::scheduler::tokio_util_cancel::CancelToken;
use crate::scheduler::{retry_delay, Scheduler};
use crate::stores::{is_user_key, parse_strict_query, stores_query, user_key, utf16_units};
use crate::tokens::{normalize_token_scopes, parse_restricted_token, TokenStore};

#[test]
fn test_sanitize_lexical_query_and_anaphora() {
    let got = sanitize_lexical_query("请问杭州周末酒店现在的最新预算是多少？");
    let toks = basic_lexical_tokens(&got);
    for want in ["杭州", "周末", "酒店", "预算"] {
        assert!(
            toks.iter().any(|t| t == want),
            "expected token {want:?} in {toks:?} (cleaned={got:?})"
        );
    }
    for unwanted in ["请问", "问杭", "现在", "是多", "多少"] {
        assert!(
            !toks.iter().any(|t| t == unwanted),
            "unexpected noise token {unwanted:?} in {toks:?} (cleaned={got:?})"
        );
    }

    let cat_toks = basic_lexical_tokens(&sanitize_lexical_query("我的猫呢？"));
    assert!(
        cat_toks.iter().any(|t| t == "猫"),
        "expected single-rune token '猫' in {cat_toks:?}"
    );

    let keep_toks = basic_lexical_tokens(&sanitize_lexical_query("项目目的和了解情况"));
    for want in ["目的", "了解"] {
        assert!(
            keep_toks.iter().any(|t| t == want),
            "expected {want:?} in {keep_toks:?}"
        );
    }

    let en_toks = basic_lexical_tokens(&sanitize_lexical_query(
        "What is the current BGP hold-timer on core-01 in 2026?",
    ));
    for want in ["bgp", "hold-timer", "core-01", "2026"] {
        assert!(
            en_toks.iter().any(|t| t == want),
            "expected {want:?} in {en_toks:?}"
        );
    }
    for unwanted in ["what", "is", "the", "current"] {
        assert!(
            !en_toks.iter().any(|t| t == unwanted),
            "unexpected stop word {unwanted:?} in {en_toks:?}"
        );
    }

    let fb = sanitize_lexical_query("what is it?");
    assert!(!fb.is_empty(), "expected non-empty fallback");

    assert!(is_anaphoric_query("那就按上次定的预算订吧"));
    assert!(is_anaphoric_query("Book it using the budget we agreed on"));
    assert!(!is_anaphoric_query("深圳南山办公室地址在哪里？"));

    let ctx_str = extract_recent_lexical_context(&[
        RecentTurn {
            role: "user".to_string(),
            text: "周末去杭州住西湖边怎么样？".to_string(),
        },
        RecentTurn {
            role: "assistant".to_string(),
            text: "西湖边有很多不错的民宿和酒店。".to_string(),
        },
    ]);
    let ctx_toks = basic_lexical_tokens(&ctx_str);
    assert!(ctx_toks.iter().any(|t| t == "杭州"));
    assert!(ctx_toks.iter().any(|t| t == "西湖"));
}

#[test]
fn test_tokens_issue_verify_revoke_and_reload() {
    let dir = std::env::temp_dir().join(format!("hz-ws-tok-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();

    let store = TokenStore::load(&dir).unwrap();
    let issued = store
        .issue(
            "demo-user",
            "ci-reader",
            Some(&["views".to_string(), "operations".to_string()]),
        )
        .unwrap();
    assert!(issued.token.starts_with("hz_u1_"));
    assert!(parse_restricted_token(&issued.token).is_some());
    assert_eq!(issued.scopes, vec!["views", "operations"]);

    let bound = store.verify_restricted(&issued.token, "views").unwrap();
    assert_eq!(bound.user_id, "demo-user");
    assert!(store.verify_restricted(&issued.token, "sources").is_err());
    assert!(store.verify_restricted(&issued.token, "").is_err());

    let reloaded = TokenStore::load(&dir).unwrap();
    assert_eq!(reloaded.list().len(), 1);
    assert!(reloaded.verify_restricted(&issued.token, "operations").is_ok());

    reloaded.revoke(&issued.token_id).unwrap();
    assert_eq!(reloaded.list().len(), 0);
    assert!(reloaded.verify_restricted(&issued.token, "views").is_err());

    let mut headers = HeaderMap::new();
    headers.insert(
        "authorization",
        HeaderValue::from_str(&format!("Bearer {}", issued.token)).unwrap(),
    );
    assert!(crate::tokens::has_restricted_user_token(&headers));
    assert_eq!(
        normalize_token_scopes(None).unwrap(),
        vec!["sources", "views", "operations"]
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_private_files_and_state_file_checks() {
    let dir = std::env::temp_dir().join(format!("hz-ws-priv-{}", uuid::Uuid::new_v4()));
    let data_root = dir.join("data");
    let outside_logs = dir.join("logs");
    let inside_logs = data_root.join("logs");
    fs::create_dir_all(&data_root).unwrap();

    assert!(check_state_file("the log directory", &outside_logs, &data_root, "outside").is_ok());
    assert!(check_state_file("the log directory", &inside_logs, &data_root, "outside").is_err());

    let p = data_root.join("secret.json");
    write_private_file(&p, br#"{"ok":true}"#).unwrap();
    let (bytes, exists) = read_private_file("secret", &p, 1024).unwrap();
    assert!(exists);
    assert_eq!(bytes, br#"{"ok":true}"#);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_stores_helpers_and_logs_query() {
    let key = user_key("demo");
    assert!(is_user_key(&key));
    assert!(!is_user_key("not-a-key"));
    assert_eq!(utf16_units("a😀b"), 4);

    assert!(parse_strict_query("limit=10;after=abc").is_err());
    let q = parse_strict_query("limit=25").unwrap();
    let (lim, after) = stores_query(&q, 100).unwrap();
    assert_eq!(lim, 25);
    assert!(after.is_empty());

    let mem = LineMemory::new();
    mem.add(
        LogLevel::Info,
        Event {
            seq: 0,
            time: chrono::Utc::now(),
            level: "INFO".to_string(),
            message: "POST /v1/write 200 4ms".to_string(),
            user: "deadbeef".to_string(),
            request_id: "req-1".to_string(),
            roles: String::new(),
            status: 200,
            ms: 4,
            evidence: String::new(),
        },
    );
    mem.add(
        LogLevel::Warn,
        Event {
            seq: 0,
            time: chrono::Utc::now(),
            level: "WARN".to_string(),
            message: "degraded search 1".to_string(),
            user: "deadbeef".to_string(),
            request_id: "req-2".to_string(),
            roles: String::new(),
            status: 0,
            ms: 0,
            evidence: String::new(),
        },
    );

    let mut params = BTreeMap::new();
    params.insert("level".to_string(), "warn".to_string());
    let lq = parse_line_query(&params).unwrap();
    let (lines, _, total) = mem.kept(lq.level);
    let (found, more, _) = lq.find(&lines);
    assert_eq!(total, 1);
    assert_eq!(found.len(), 1);
    assert!(!more);
}

#[tokio::test]
async fn test_scheduler_notify_and_drain() {
    let processed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let p_clone = Arc::clone(&processed);
    let sched = Scheduler::new(
        2,
        100,
        Arc::new(move |_key, _cancel| {
            let p = Arc::clone(&p_clone);
            Box::pin(async move {
                p.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                (0, None)
            })
        }),
        Arc::new(|_| {}),
        None,
    );

    let u1 = user_key("u1");
    sched.notify(&u1, 500);
    let cancel = CancelToken::new();
    let sched_run = Arc::clone(&sched);
    let run_cancel = cancel.clone();
    let handle = tokio::spawn(async move { sched_run.run(run_cancel).await });

    sched
        .wait_backlog(&cancel, &u1, 0)
        .await
        .expect("backlog drained");
    assert_eq!(processed.load(std::sync::atomic::Ordering::SeqCst), 1);

    sched.drain();
    let _ = handle.await;
    assert!(retry_delay(1, 0.5) >= Duration::from_secs(24));
}
