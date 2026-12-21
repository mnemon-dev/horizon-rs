use crate::modelcache::replay_key;
use crate::provider::{
    encode_go_json, parse_go_url, TestTransportReply,
};
use crate::resilience::{
    check_resilience, class_policies, format_go_duration, parse_retry_after, Breaker, RetryBudget,
};
use crate::tests::{
    binary_q, near, read_account_held_spent, read_budget_attempts, temp_dir, AttemptLog, MockReply,
    MockServer, DEEPSEEK_REPLY, DEEPSEEK_REPLY_CNY, ENV_LOCK,
};
use crate::*;
use parking_lot::Mutex;
use rusqlite::Connection;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

// =============================================================================
// 1. URL & BASEURL PARITY TESTS (`baseurl_test.go`, RFC 3986 vs WHATWG)
// =============================================================================

#[test]
fn test_valid_base_url_rfc3986_table() {
    let long_url = format!("https://a.example.com/{}", "a".repeat(600));
    let exact_512 = format!(
        "https://a.example.com/{}",
        "a".repeat(512 - "https://a.example.com/".len())
    );
    let over_513 = format!("{exact_512}a");

    let cases: Vec<(&str, bool)> = vec![
        ("https://api.openai.com/v1", true),
        ("https://relay.example.com/openai/v1/", true),
        ("http://127.0.0.1:8000/v1", true),
        ("http://localhost/v1", true),
        ("http://[::1]:8000/v1", true),
        ("http://[::1]/v1", true),
        ("http://api.example.com/v1", false),
        ("https://user:secret@api.example.com/v1", false),
        ("https://api.example.com/v1?x=1", false),
        ("https://api.example.com/v1#x", false),
        ("api.example.com/v1", false),
        ("", false),
        // 1) Empty authority ("https:///v1" from Go baseurl_test.go:46)
        ("https:///v1", false),
        // 2) Backslashes
        ("https://api.openai.com\\v1", false),
        ("https:\\\\api.openai.com/v1", false),
        // 3) ASCII control chars <= 0x1F / 0x7F
        ("\x0bhttps://api.openai.com/v1", false),
        ("https://api.openai.com/v1\x0c", false),
        ("https://api.openai.com/v1\x7f", false),
        ("https://api.openai.com/\x00v1", false),
        // 4) Uppercase LOCALHOST (case-preserved hostname -> not loopback)
        ("http://LOCALHOST:8000/v1", false),
        ("http://LocalHost/v1", false),
        // 5) '@' in path (no userinfo -> valid!)
        ("https://gateway.example.com/@org/openai/v1", true),
        // 6) Trailing empty '?' or '#' (RawQuery == "", Fragment == "" -> valid!)
        ("https://api.openai.com/v1?", true),
        ("https://api.openai.com/v1#", true),
        ("https://api.openai.com/v1?#", true),
        // 7) Space in path: rejected by valid_base_url (512B + whitespace guard)
        ("https://api.example.com/v 1", false),
        // 8) Host percent-encoding (Go net/url encodeHost vs RFC 6874 encodeZone)
        ("http://127.0.0.1%3A8000/v1", false),
        ("https://api.openai.com%3Aabc/v1", false),
        ("https://[::1%20]:8443/v1", false),
        ("https://[::1%25eth0]:8443/v1", true),
        (&long_url, false),
        (&exact_512, true),
        (&over_513, false),
    ];

    for (raw, want) in cases {
        assert_eq!(
            valid_base_url(raw),
            want,
            "valid_base_url({raw:?}) mismatch"
        );
    }

    // Verify space in path is accepted by OpenAI / local / testEndpoint (direct Go url.Parse)
    // while "https:///v1", backslashes, control chars, and "http://LOCALHOST:8000/v1" are rejected!
    let _env = ENV_LOCK.lock();
    std::env::set_var("UNIT_URL_KEY", "sk-test-0001");
    assert!(Provider::new(
        ModelConfig {
            kind: "openai".to_string(),
            model: "gpt-4.1-mini".to_string(),
            base_url: "https://api.openai.com/v 1".to_string(),
            key_env: "UNIT_URL_KEY".to_string(),
            ..ModelConfig::default()
        },
        None,
    )
    .is_ok());
    assert!(Provider::new(
        ModelConfig {
            kind: "local".to_string(),
            model: "m".to_string(),
            base_url: "http://127.0.0.1:8000/v 1".to_string(),
            ..ModelConfig::default()
        },
        None,
    )
    .is_ok());
    assert!(check_resilience(
        &ModelConfig {
            kind: "deepseek".to_string(),
            test_endpoint: "http://127.0.0.1:8000/v 1".to_string(),
            ..ModelConfig::default()
        },
        DEFAULT_MODEL_TIMEOUT,
    )
    .is_ok());

    for bad in [
        "https:///v1",
        "https://api.openai.com\\v1",
        "https:\\\\api.openai.com/v1",
        "\x0bhttps://api.openai.com/v1",
        "https://api.openai.com/v1\x0c",
        "http://LOCALHOST:8000/v1",
        "http://127.0.0.1%3A8000/v1",
        "https://api.openai.com%3Aabc/v1",
        "https://[::1%20]:8443/v1",
    ] {
        assert!(
            Provider::new(
                ModelConfig {
                    kind: "openai".to_string(),
                    model: "gpt-4.1-mini".to_string(),
                    base_url: bad.to_string(),
                    key_env: "UNIT_URL_KEY".to_string(),
                    ..ModelConfig::default()
                },
                None,
            )
            .is_err(),
            "openai should reject {bad:?}"
        );
        assert!(
            check_resilience(
                &ModelConfig {
                    kind: "deepseek".to_string(),
                    test_endpoint: bad.to_string(),
                    ..ModelConfig::default()
                },
                DEFAULT_MODEL_TIMEOUT,
            )
            .is_err(),
            "check_resilience should reject {bad:?}"
        );
    }
    assert!(Provider::new(
        ModelConfig {
            kind: "openai".to_string(),
            model: "gpt-4.1-mini".to_string(),
            base_url: "https://[::1%25eth0]:8443/v1".to_string(),
            key_env: "UNIT_URL_KEY".to_string(),
            ..ModelConfig::default()
        },
        None,
    )
    .is_ok());
    assert_eq!(
        parse_go_url("http://::1/v1").unwrap().hostname,
        ":"
    );
    assert!(!valid_base_url("http://::1/v1"));
}

#[test]
fn test_account_base_url_rules_and_routing() {
    let _env = ENV_LOCK.lock();
    let cfg = ModelsConfig {
        planner: Some(ModelConfig {
            kind: "openai".to_string(),
            model: "gpt-6-astra".to_string(),
            base_url: "https://api.openai.com/v1".to_string(),
            key_env: "UNIT_BASEURL_OPENAI".to_string(),
            ..ModelConfig::default()
        }),
        judge: Some(ModelConfig {
            kind: "jev".to_string(),
            model: "jev-1.13.0".to_string(),
            key_env: "UNIT_BASEURL_JEV".to_string(),
            ..ModelConfig::default()
        }),
        ..ModelsConfig::default()
    };
    let keys = ProviderKeys::new(&cfg);
    let mut account = HashMap::new();
    account.insert("openai".to_string(), "sk-account-0001".to_string());
    account.insert("jev".to_string(), "jev-account-0001".to_string());

    // 1) Kind without base URLs (jev) rejected
    let mut b_jev = HashMap::new();
    b_jev.insert("jev".to_string(), "https://relay.example.com/v1".to_string());
    assert!(keys.set_account_with(Some(&account), Some(&b_jev)).is_err());

    // 2) Base URL without its account key rejected
    let mut only_jev = HashMap::new();
    only_jev.insert("jev".to_string(), "jev-account-0001".to_string());
    let mut b_oa = HashMap::new();
    b_oa.insert(
        "openai".to_string(),
        "https://relay.example.com/v1".to_string(),
    );
    assert!(keys
        .set_account_with(Some(&only_jev), Some(&b_oa))
        .is_err());

    // 3) Invalid base URL rejected
    let mut b_bad = HashMap::new();
    b_bad.insert(
        "openai".to_string(),
        "http://relay.example.com/v1".to_string(),
    );
    assert!(keys
        .set_account_with(Some(&account), Some(&b_bad))
        .is_err());

    assert_eq!(
        keys.status()["openai"].base_url,
        "https://api.openai.com/v1"
    );

    keys.set_account_with(Some(&account), Some(&b_oa)).unwrap();
    let status = keys.status();
    assert_eq!(status["openai"].base_url, "https://relay.example.com/v1");
    assert_eq!(status["openai"].source, KEY_SOURCE_ACCOUNT);
    assert_eq!(status["jev"].base_url, "");
    assert_eq!(keys.account_base_urls().len(), 1);
    assert_eq!(
        keys.account_base_urls()["openai"],
        "https://relay.example.com/v1"
    );

    // Setting account keys without base URLs drops the account's base URL
    keys.set_account(Some(&account)).unwrap();
    assert!(keys.account_base_urls().is_empty());
    assert_eq!(
        keys.status()["openai"].base_url,
        "https://api.openai.com/v1"
    );

    // Routing test (`TestAccountBaseURLRoutesTheCalls`)
    const RESP_OK: &str = r#"{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}],"usage":{"input_tokens":1,"output_tokens":1}}"#;
    let configured = MockServer::start(|_, _| MockReply::ok_json(RESP_OK));
    let relay = MockServer::start(|_, _| MockReply::ok_json(RESP_OK));

    let dir = temp_dir("baseurl-route");
    let budget = Arc::new(Budget::open(dir.join("budget.db")).unwrap());
    std::env::set_var("UNIT_BASEURL_OPENAI", "sk-host-0001");

    let model = ModelConfig {
        kind: "openai".to_string(),
        model: "gpt-6-astra".to_string(),
        base_url: format!("{}/v1", configured.base_url),
        key_env: "UNIT_BASEURL_OPENAI".to_string(),
        api: "responses".to_string(),
        reasoning_effort: "high".to_string(),
        price_in: 10.0,
        price_out: 50.0,
        ..ModelConfig::default()
    };
    let route_keys = Arc::new(ProviderKeys::new(&ModelsConfig {
        planner: Some(model.clone()),
        ..ModelsConfig::default()
    }));
    let p = Provider::new_with_keys(
        model,
        Some(Arc::clone(&budget)),
        Some(Arc::clone(&route_keys)),
    )
    .unwrap();
    let ctx = CallContext::background();

    p.complete(&ctx, "system", "prompt").unwrap();
    let last_cfg = configured.requests().pop().unwrap();
    assert_eq!(
        format!("{} {} {}", last_cfg.method, last_cfg.path, last_cfg.auth),
        "POST /v1/responses Bearer sk-host-0001"
    );

    let mut acc_oa = HashMap::new();
    acc_oa.insert("openai".to_string(), "sk-account-0001".to_string());
    let mut relay_map = HashMap::new();
    relay_map.insert(
        "openai".to_string(),
        format!("{}/relay/v1/", relay.base_url),
    );
    route_keys
        .set_account_with(Some(&acc_oa), Some(&relay_map))
        .unwrap();

    p.complete(&ctx, "system", "prompt").unwrap();
    let last_rel = relay.requests().pop().unwrap();
    assert_eq!(
        format!("{} {} {}", last_rel.method, last_rel.path, last_rel.auth),
        "POST /relay/v1/responses Bearer sk-account-0001"
    );

    p.check_key_at(
        &ctx,
        "sk-candidate-0001",
        &format!("{}/other/v1", relay.base_url),
    )
    .unwrap();
    let last_chk = relay.requests().pop().unwrap();
    assert_eq!(
        format!("{} {} {}", last_chk.method, last_chk.path, last_chk.auth),
        "GET /other/v1/models Bearer sk-candidate-0001"
    );

    route_keys.set_account(Some(&acc_oa)).unwrap();
    p.complete(&ctx, "system", "prompt").unwrap();
    let last_cfg2 = configured.requests().pop().unwrap();
    assert_eq!(
        format!("{} {} {}", last_cfg2.method, last_cfg2.path, last_cfg2.auth),
        "POST /v1/responses Bearer sk-account-0001"
    );

    p.close().unwrap();
    budget.close().unwrap();
}

// =============================================================================
// 2. PROMPTS BYTE VALIDATION ORDER, SURROGATES & GO JSON ENCODING PARITY
// =============================================================================

#[test]
fn test_prompts_byte_validation_order_and_surrogates() {
    // 1) Malformed JSON with invalid UTF-8 bytes must return "not a string" (unmarshal runs first!)
    for bad_syntax in [
        &b"\"a\xff"[..],
        &b"\"\\q\xff\""[..],
        &b"123"[..],
        &b"null"[..],
        &b"  null  "[..],
        &b"\"unterminated"[..],
        &b"\"ok\" trailing"[..],
        &b"\"raw\nnewline\xff\""[..],
        &b"\"\\u12G4\""[..],
        &b"\"\\ud800\\u12G4\""[..],
    ] {
        let err = check_prompt_bytes("planner.cues.system", bad_syntax).unwrap_err();
        assert_eq!(
            err.reason, "not a string",
            "input {bad_syntax:?} should fail with 'not a string', got {:?}",
            err.reason
        );
    }

    // 2) Syntactically valid JSON string containing raw invalid UTF-8 bytes -> "not valid UTF-8"
    for invalid_utf8 in [&b"\"ok\xff\""[..], &b"\"hello \xc3\x28 world\""[..]] {
        let err = check_prompt_bytes("planner.cues.system", invalid_utf8).unwrap_err();
        assert_eq!(err.reason, "not valid UTF-8");
    }

    // 3) Valid UTF-8 JSON with lone UTF-16 surrogate escapes succeeds, replacing lone surrogates with U+FFFD
    assert_eq!(
        check_prompt_bytes("planner.cues.system", b"\"hello \\ud800 world\"").unwrap(),
        PromptValue::Text("hello \u{FFFD} world".to_string())
    );
    assert_eq!(
        check_prompt_bytes("planner.cues.system", b"\"hello \\udfff world\"").unwrap(),
        PromptValue::Text("hello \u{FFFD} world".to_string())
    );
    assert_eq!(
        check_prompt_bytes("planner.cues.system", b"\"\\ud800\\u0041\"").unwrap(),
        PromptValue::Text("\u{FFFD}A".to_string())
    );
    assert_eq!(
        check_prompt_bytes("planner.cues.system", b"\"emoji \\ud83d\\ude00 ok\"").unwrap(),
        PromptValue::Text("emoji 😀 ok".to_string())
    );
}

#[test]
fn test_encode_request_and_non_jev_decide_json_parity() {
    // 5a) encode_go_json(..., false) matches Go 1.24 encodeRequest (`SetEscapeHTML(false)`):
    // leaves <, >, & unescaped, escapes U+2028 -> \u2028, U+2029 -> \u2029, preserves \b and \f
    let val = json!({
        "a": "x < y & z > w \u{2028} \u{2029} \x08 \x0c \\b \\u2028"
    });
    let no_html = encode_go_json(&val, false).unwrap();
    assert_eq!(
        no_html,
        r#"{"a":"x < y & z > w \u2028 \u2029 \b \f \\b \\u2028"}"#
    );

    // 5b) encode_go_json(..., true) matches Go 1.24 json.Marshal (`SetEscapeHTML(true)`):
    let html_esc = encode_go_json(&val, true).unwrap();
    assert_eq!(
        html_esc,
        r#"{"a":"x \u003c y \u0026 z \u003e w \u2028 \u2029 \b \f \\b \\u2028"}"#
    );

    // Verify Provider::complete and non-JEV Provider::decide wire bytes match Go byte-for-byte
    let srv = MockServer::start(|_, _| {
        MockReply::ok_json(
            r#"{"choices":[{"message":{"content":"{\"q0\":0.75}"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5}}"#,
        )
    });
    let p = Provider::new(
        ModelConfig {
            kind: "local".to_string(),
            model: "local-test".to_string(),
            base_url: format!("{}/v1", srv.base_url),
            ..ModelConfig::default()
        },
        None,
    )
    .unwrap();

    let ctx = CallContext::background();
    p.complete_with(&ctx, "a <b> & c", "line1\u{2028}line2\u{2029}<tag>", 100)
        .unwrap();
    let comp_raw = String::from_utf8(srv.requests().pop().unwrap().body).unwrap();
    assert!(comp_raw.contains(r#""a <b> & c""#));
    assert!(comp_raw.contains(r#""line1\u2028line2\u2029<tag>""#));
    assert!(!comp_raw.contains('\u{2028}'));
    assert!(!comp_raw.contains('\u{2029}'));

    let mut qs = HashMap::new();
    let mut crit = std::collections::BTreeMap::new();
    crit.insert("yes".to_string(), "1".to_string());
    crit.insert("no".to_string(), "0".to_string());
    qs.insert(
        "q1".to_string(),
        Question {
            question_type: "noul".to_string(),
            instructions: "Is <a> & <b> valid?".to_string(),
            criteria: crit,
        },
    );
    qs.insert("q2".to_string(), binary_q("Plain question?"));
    let srv_two = MockServer::start(|_, _| {
        MockReply::ok_json(
            r#"{"choices":[{"message":{"content":"{\"q1\":0.75,\"q2\":0.25}"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5}}"#,
        )
    });
    let p_two = Provider::new(
        ModelConfig {
            kind: "local".to_string(),
            model: "local-test".to_string(),
            base_url: format!("{}/v1", srv_two.base_url),
            ..ModelConfig::default()
        },
        None,
    )
    .unwrap();
    let (ans, _) = p_two
        .decide(&ctx, &json!({"msg": "state <x> & y \u{2028}"}), &qs)
        .unwrap();
    assert_eq!(ans["q1"], 0.75);
    assert_eq!(ans["q2"], 0.25);
    let decide_req: Value = serde_json::from_slice(&srv_two.requests().pop().unwrap().body).unwrap();
    let user_prompt = decide_req["messages"][1]["content"].as_str().unwrap();
    // Exact full JSON string equality locking down Question struct field order (type, instructions, criteria)
    // and Go json.Marshal HTML + U+2028 escaping!
    assert_eq!(
        user_prompt,
        r#"{"questions":{"q1":{"type":"noul","instructions":"Is \u003ca\u003e \u0026 \u003cb\u003e valid?","criteria":{"no":"0","yes":"1"}},"q2":{"type":"noul","instructions":"Plain question?"}},"state":{"msg":"state \u003cx\u003e \u0026 y \u2028"}}"#
    );

    // Exact full JSON string equality on JEV check_body (model, questions -> Question{type, instructions}, state)
    let _env = ENV_LOCK.lock();
    std::env::set_var("UNIT_JEV_CHECK_BODY", "jev-key-0001");
    let jev_p = Provider::new(
        ModelConfig {
            kind: "jev".to_string(),
            model: "jev-1.13.0".to_string(),
            key_env: "UNIT_JEV_CHECK_BODY".to_string(),
            ..ModelConfig::default()
        },
        None,
    )
    .unwrap();
    assert_eq!(
        String::from_utf8(jev_p.check_body()).unwrap(),
        r#"{"model":"jev-1.13.0","questions":{"check":{"type":"noul","instructions":"Is this request a check of the API key?"}},"state":{}}"#
    );
}

// =============================================================================
// 3. BUDGET CAPS, UNKNOWN USAGE, ATOMIC OWNERS & PRICING TESTS
// =============================================================================

#[test]
fn test_budget_set_caps_validation_and_concurrent() {
    let dir = temp_dir("set-caps-full");
    let db_path = dir.join("budget.db");
    let mut init = HashMap::new();
    init.insert("deepseek".to_string(), 1.0);
    let budget = Arc::new(Budget::open_with_caps(&db_path, Some(&init)).unwrap());

    assert_eq!(
        budget.caps(),
        HashMap::from([
            ("deepseek".to_string(), 1.0),
            ("jev".to_string(), 10.0),
            ("openai".to_string(), 5.0),
        ])
    );

    // Refused SetCaps inputs leave existing caps untouched
    for bad in [
        HashMap::from([("bogus".to_string(), 1.0)]),
        HashMap::from([("deepseek".to_string(), -1.0)]),
        HashMap::from([("jev".to_string(), f64::NAN)]),
        HashMap::from([("jev".to_string(), f64::NEG_INFINITY)]),
        HashMap::from([("deepseek".to_string(), 2.0), ("local".to_string(), 1.0)]),
    ] {
        assert!(budget.set_caps(&bad).is_err());
    }
    assert_eq!(budget.caps()["deepseek"], 1.0);

    // Mutating returned map does not mutate internal caps
    let mut copy = budget.caps();
    copy.insert("jev".to_string(), 99.0);
    assert_eq!(budget.caps()["jev"], 10.0);

    // Concurrent SetCaps on two kinds both land cleanly
    let mut handles = Vec::new();
    for kind in ["jev", "openai"] {
        let b = Arc::clone(&budget);
        let k = kind.to_string();
        handles.push(std::thread::spawn(move || {
            for i in 1..=50 {
                b.set_caps(&HashMap::from([(k.clone(), i as f64)])).unwrap();
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(budget.caps()["jev"], 50.0);
    assert_eq!(budget.caps()["openai"], 50.0);
    assert_eq!(budget.caps()["deepseek"], 1.0);
    budget.close().unwrap();
}

#[test]
fn test_reserve_unknown_usage_strict_columns_jev_crash_and_requires_budget() {
    let _env = ENV_LOCK.lock();
    std::env::set_var("UNIT_STRICT_KEY", "unit-test-only");

    // 1) ReserveUnknownUsageRequiresBudget
    let err = match open_models(&ModelsConfig {
        reserve_unknown_usage: true,
        budget_file: String::new(),
        ..ModelsConfig::default()
    }) {
        Ok(_) => panic!("expected error when reserve_unknown_usage has no budget_file"),
        Err(e) => e,
    };
    assert!(err.to_string().contains("reserveUnknownUsage"));

    // 2) Strict unknown usage records recognizable SQLite attempt columns and survives restart
    let srv = MockServer::start(|_, _| {
        MockReply::ok_json(r#"{"choices":[{"message":{"content":"unmetered"}}]}"#)
    });
    let dir = temp_dir("strict-persist");
    let db_path = dir.join("budget.db");
    let cfg = ModelsConfig {
        reserve_unknown_usage: true,
        budget_file: db_path.to_string_lossy().into_owned(),
        budgets: HashMap::from([("deepseek".to_string(), 0.35)]),
        planner: Some(ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_STRICT_KEY".to_string(),
            test_endpoint: format!("{}/chat/completions", srv.base_url),
            max_attempts: 1,
            ..ModelConfig::default()
        }),
        ..ModelsConfig::default()
    };
    {
        let (models, budget, _) = open_models(&cfg).unwrap();
        let ctx = CallContext::background();
        assert!(models.planner.as_ref().unwrap().complete(&ctx, "s", "p").is_err());
        let cap_err = models
            .planner
            .as_ref()
            .unwrap()
            .complete(&ctx, "s", "p")
            .unwrap_err();
        assert!(cap_err.is_budget_cap());

        let conn = Connection::open(&db_path).unwrap();
        let (actual, reserved, estimate, input, est_input, output): (
            f64,
            f64,
            f64,
            i64,
            i64,
            i64,
        ) = conn
            .query_row(
                "SELECT actual, reserved, estimate, input_tokens, estimate_tokens, output_tokens FROM attempts",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)),
            )
            .unwrap();
        assert_eq!(actual, 0.25);
        assert_eq!(actual, reserved);
        assert_eq!(actual, estimate);
        assert_eq!(input, est_input);
        assert_eq!(output, 0);

        models.close().unwrap();
        close_model_files(budget.as_deref(), None);
    }
    // Reopen after restart -> unknown liability remains enforced
    {
        let (reopened, b2, _) = open_models(&cfg).unwrap();
        let cap_err = reopened
            .planner
            .as_ref()
            .unwrap()
            .complete(&CallContext::background(), "s", "p")
            .unwrap_err();
        assert!(cap_err.is_budget_cap());
        assert_eq!(srv.count(), 1);
        reopened.close().unwrap();
        close_model_files(b2.as_deref(), None);
    }

    // 3) TestReserveUnknownUsageJEVAndCrashSettlement
    let dir2 = temp_dir("jev-crash");
    let jev_db = dir2.join("budget.db");
    let jev_cfg = ModelsConfig {
        reserve_unknown_usage: true,
        budget_file: jev_db.to_string_lossy().into_owned(),
        budgets: HashMap::from([("jev".to_string(), 0.015)]),
        judge: Some(ModelConfig {
            kind: "jev".to_string(),
            model: "jev-1.13.0".to_string(),
            key_env: "UNIT_STRICT_KEY".to_string(),
            test_endpoint: "http://127.0.0.1:1/decide".to_string(),
            max_attempts: 1,
            ..ModelConfig::default()
        }),
        ..ModelsConfig::default()
    };
    {
        let (models, budget, _) = open_models(&jev_cfg).unwrap();
        let p = &models.providers()[0];
        let estimate = p.input_estimate(1000, 0.01);
        budget
            .as_ref()
            .unwrap()
            .reserve_within(
                &CallContext::background(),
                "jev",
                "simulated-crashed-request",
                0.01,
                1.0,
                estimate,
            )
            .unwrap();
        models.close().unwrap();
        close_model_files(budget.as_deref(), None);
    }
    {
        let (_, reopened, _) = open_models(&ModelsConfig {
            budget_file: jev_cfg.budget_file.clone(),
            budgets: jev_cfg.budgets.clone(),
            ..ModelsConfig::default()
        })
        .unwrap();
        let b = reopened.unwrap();
        let ctx = CallContext::background();
        b.settle_holds(&ctx).unwrap();
        let err = b.reserve_amount(&ctx, "jev", "next", 0.01).unwrap_err();
        assert!(err.is_budget_cap());
        b.close().unwrap();
    }
}

#[test]
fn test_budget_atomic_cap_concurrent_owners_operator_cap_and_overrun() {
    let _env = ENV_LOCK.lock();
    std::env::set_var("UNIT_OA_PRICE_KEY", "test-only-placeholder");
    let ctx = CallContext::background();

    // 1) TestBudgetAtomicCapAcrossOwners
    let dir = temp_dir("atomic-owners");
    let path1 = dir.join("atomic.db");
    let caps = HashMap::from([("jev".to_string(), 0.02)]);
    let a = Arc::new(Budget::open_with_caps(&path1, Some(&caps)).unwrap());
    let b = Arc::new(Budget::open_with_caps(&path1, Some(&caps)).unwrap());
    let successes = Arc::new(AtomicUsize::new(0));
    let mut workers = Vec::new();
    for i in 0..20 {
        let owner = if i % 2 == 0 {
            Arc::clone(&a)
        } else {
            Arc::clone(&b)
        };
        let succ = Arc::clone(&successes);
        workers.push(std::thread::spawn(move || {
            if owner
                .reserve(&CallContext::background(), "jev", "request-hash")
                .is_ok()
            {
                succ.fetch_add(1, Ordering::SeqCst);
            }
        }));
    }
    for w in workers {
        w.join().unwrap();
    }
    assert_eq!(successes.load(Ordering::SeqCst), 2);
    let (held, _) = read_account_held_spent(&path1, "jev");
    assert!(held <= 0.02 + 1e-9);
    a.close().unwrap();
    b.close().unwrap();

    // 2) TestBudgetConcurrentOwnersReserveAndSettle
    let path2 = dir.join("concurrent.db");
    let owners: Vec<Arc<Budget>> = (0..4)
        .map(|_| Arc::new(Budget::open(&path2).unwrap()))
        .collect();
    let mut threads = Vec::new();
    for owner in &owners {
        let o = Arc::clone(owner);
        threads.push(std::thread::spawn(move || {
            let c = CallContext::background();
            for _ in 0..30 {
                let id = o.reserve(&c, "jev", "request-hash").unwrap();
                o.settle(
                    &c,
                    &id,
                    Usage {
                        input_tokens: 1000,
                        output_tokens: 1,
                        usd: 0.000042,
                        ..Usage::default()
                    },
                )
                .unwrap();
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
    let (held2, spent2) = read_account_held_spent(&path2, "jev");
    assert!(near(held2, 0.0) && (spent2 - 0.00504).abs() < 1e-7);
    for o in owners {
        o.close().unwrap();
    }

    // 3) TestBudgetOperatorCapReplacesStoredCap
    let path3 = dir.join("operator.db");
    let reserve_count = |c_opt: Option<HashMap<String, f64>>| -> usize {
        let b_op = Budget::open_with_caps(&path3, c_opt.as_ref()).unwrap();
        let mut count = 0;
        while b_op.reserve(&ctx, "deepseek", "request-hash").is_ok() {
            count += 1;
        }
        b_op.close().unwrap();
        count
    };
    assert_eq!(
        reserve_count(Some(HashMap::from([("deepseek".to_string(), 0.5)]))),
        2
    );
    assert_eq!(
        reserve_count(Some(HashMap::from([("deepseek".to_string(), 0.75)]))),
        1
    );
    assert_eq!(
        reserve_count(Some(HashMap::from([("deepseek".to_string(), 0.25)]))),
        0
    );
    assert_eq!(reserve_count(None), 200 - 3);
    for bad in [
        HashMap::from([("deepseek".to_string(), -1.0)]),
        HashMap::from([("deepseek".to_string(), f64::NAN)]),
        HashMap::from([("deepseek".to_string(), f64::INFINITY)]),
        HashMap::from([("unknown".to_string(), 1.0)]),
    ] {
        assert!(Budget::open_with_caps(dir.join("bad.db"), Some(&bad)).is_err());
    }

    // 4) TestBudgetOverrunIsAcceptedOnlyForOpenAI
    let path4 = dir.join("overrun.db");
    let b4 = Arc::new(Budget::open(&path4).unwrap());
    let ds_id = b4.reserve(&ctx, "deepseek", "h").unwrap();
    assert!(b4
        .settle(
            &ctx,
            &ds_id,
            Usage {
                input_tokens: 1,
                cny: 1.0,
                ..Usage::default()
            }
        )
        .is_err());
    let oa_id = b4.reserve(&ctx, "openai", "h").unwrap();
    b4.settle(
        &ctx,
        &oa_id,
        Usage {
            input_tokens: 1,
            usd: 0.5,
            ..Usage::default()
        },
    )
    .unwrap();
    let (h4, s4) = read_account_held_spent(&path4, "openai");
    assert!(near(h4, 0.0) && near(s4, 0.5));
    assert!(b4.reserve(&ctx, "openai", "h").is_ok());

    // 5) TestOpenAIUnknownModelNeedsPrices
    let srv = MockServer::start(|_, _| {
        MockReply::ok_json(
            r#"{"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":1000000,"completion_tokens":500000}}"#,
        )
    });
    let mut oa_cfg = ModelConfig {
        kind: "openai".to_string(),
        model: "foo".to_string(),
        base_url: format!("{}/v1", srv.base_url),
        key_env: "UNIT_OA_PRICE_KEY".to_string(),
        ..ModelConfig::default()
    };
    assert!(Provider::new(oa_cfg.clone(), Some(Arc::clone(&b4))).is_ok());
    oa_cfg.price_in = 1.0;
    let half_err = Provider::new(oa_cfg.clone(), Some(Arc::clone(&b4)))
        .err()
        .unwrap();
    assert!(half_err.to_string().contains("priceOut"));
    oa_cfg.price_out = 3.0;
    let p_custom = Provider::new(oa_cfg.clone(), Some(Arc::clone(&b4))).unwrap();
    let (_, u_custom) = p_custom.complete(&ctx, "s", "p").unwrap();
    assert!(near(u_custom.usd, 2.5));

    // Override built-in gpt-4.1-mini prices
    let p_override = Provider::new(
        ModelConfig {
            kind: "openai".to_string(),
            model: "gpt-4.1-mini".to_string(),
            base_url: format!("{}/v1", srv.base_url),
            key_env: "UNIT_OA_PRICE_KEY".to_string(),
            price_in: 1.0,
            price_out: 2.0,
            ..ModelConfig::default()
        },
        Some(Arc::clone(&b4)),
    )
    .unwrap();
    let (_, u_ov) = p_override.complete(&ctx, "s", "p").unwrap();
    assert!(near(u_ov.usd, 2.0));

    let mut neg_cfg = oa_cfg;
    neg_cfg.price_in = -1.0;
    assert!(Provider::new(neg_cfg, Some(Arc::clone(&b4))).is_err());

    // PaidKinds copy check
    let mut pk = paid_kinds();
    assert_eq!(pk.len(), 3);
    assert_eq!(pk["deepseek"], "CNY");
    assert_eq!(pk["jev"], "USD");
    assert_eq!(pk["openai"], "USD");
    pk.insert("claude".to_string(), "USD".to_string());
    assert!(!paid_kinds().contains_key("claude"));
    b4.close().unwrap();
}

// =============================================================================
// 4. CHOICES & RUNTIME REASONING TESTS (`choices_test.go`)
// =============================================================================

#[test]
fn test_model_config_reasoning_and_efforts() {
    let responses_effs = vec![
        "minimal".to_string(),
        "low".to_string(),
        "medium".to_string(),
        "high".to_string(),
        "xhigh".to_string(),
    ];
    let ds_effs = vec!["low".to_string(), "high".to_string(), "max".to_string()];

    let cases: Vec<(ModelConfig, &str, Vec<String>, Reasoning)> = vec![
        (
            ModelConfig {
                kind: "deepseek".to_string(),
                model: "deepseek-flash".to_string(),
                ..ModelConfig::default()
            },
            "deepseek:deepseek-flash",
            ds_effs.clone(),
            Reasoning {
                thinking: false,
                effort: "high".to_string(),
            },
        ),
        (
            ModelConfig {
                kind: "deepseek".to_string(),
                model: "deepseek-flash".to_string(),
                thinking: true,
                ..ModelConfig::default()
            },
            "deepseek:deepseek-flash",
            ds_effs.clone(),
            Reasoning {
                thinking: true,
                effort: "high".to_string(),
            },
        ),
        (
            ModelConfig {
                kind: "deepseek".to_string(),
                model: "deepseek-flash".to_string(),
                thinking: true,
                reasoning_effort: "max".to_string(),
                ..ModelConfig::default()
            },
            "deepseek:deepseek-flash",
            ds_effs,
            Reasoning {
                thinking: true,
                effort: "max".to_string(),
            },
        ),
        (
            ModelConfig {
                kind: "openai".to_string(),
                model: "gpt-6-astra".to_string(),
                api: "responses".to_string(),
                reasoning_effort: "xhigh".to_string(),
                ..ModelConfig::default()
            },
            "openai:gpt-6-astra",
            responses_effs.clone(),
            Reasoning {
                thinking: true,
                effort: "xhigh".to_string(),
            },
        ),
        (
            ModelConfig {
                kind: "openai".to_string(),
                model: "gpt-6-astra".to_string(),
                api: "responses".to_string(),
                reasoning_effort: "none".to_string(),
                ..ModelConfig::default()
            },
            "openai:gpt-6-astra",
            responses_effs.clone(),
            Reasoning {
                thinking: false,
                effort: "medium".to_string(),
            },
        ),
        (
            ModelConfig {
                kind: "openai".to_string(),
                model: "gpt-6-astra".to_string(),
                api: "responses".to_string(),
                ..ModelConfig::default()
            },
            "openai:gpt-6-astra",
            responses_effs,
            Reasoning {
                thinking: false,
                effort: "medium".to_string(),
            },
        ),
        (
            ModelConfig {
                kind: "openai".to_string(),
                model: "gpt-4.1-mini".to_string(),
                ..ModelConfig::default()
            },
            "openai:gpt-4.1-mini",
            vec![],
            Reasoning::default(),
        ),
        (
            ModelConfig {
                kind: "local".to_string(),
                model: "local-test".to_string(),
                ..ModelConfig::default()
            },
            "local:local-test",
            vec![],
            Reasoning::default(),
        ),
        (
            ModelConfig {
                kind: "jev".to_string(),
                model: "jev-1.13.0".to_string(),
                ..ModelConfig::default()
            },
            "jev:jev-1.13.0",
            vec![],
            Reasoning::default(),
        ),
    ];

    for (cfg, name, efforts, want) in cases {
        assert_eq!(cfg.candidate(), name);
        assert_eq!(cfg.efforts(), efforts);
        assert_eq!(cfg.reasoning(), want);
        cfg.check_reasoning(&want).unwrap();
    }

    let ds = ModelConfig {
        kind: "deepseek".to_string(),
        model: "deepseek-flash".to_string(),
        ..ModelConfig::default()
    };
    for bad in [
        Reasoning {
            thinking: true,
            effort: "medium".to_string(),
        },
        Reasoning {
            thinking: true,
            effort: String::new(),
        },
        Reasoning {
            thinking: false,
            effort: "none".to_string(),
        },
    ] {
        assert!(ds.check_reasoning(&bad).is_err());
    }

    let astra = ModelConfig {
        kind: "openai".to_string(),
        model: "gpt-6-astra".to_string(),
        api: "responses".to_string(),
        ..ModelConfig::default()
    };
    for bad in [
        Reasoning {
            thinking: true,
            effort: "none".to_string(),
        },
        Reasoning {
            thinking: true,
            effort: "max".to_string(),
        },
        Reasoning::default(),
    ] {
        assert!(astra.check_reasoning(&bad).is_err());
    }

    let loc = ModelConfig {
        kind: "local".to_string(),
        model: "local-test".to_string(),
        ..ModelConfig::default()
    };
    for bad in [
        Reasoning {
            thinking: true,
            effort: String::new(),
        },
        Reasoning {
            thinking: false,
            effort: "high".to_string(),
        },
    ] {
        assert!(loc.check_reasoning(&bad).is_err());
    }
}

fn make_choices_config(base_url: &str, budget_file: &std::path::Path) -> ModelsConfig {
    let ds = ModelConfig {
        kind: "deepseek".to_string(),
        model: "deepseek-flash".to_string(),
        key_env: "UNIT_CH2_DEEPSEEK".to_string(),
        test_endpoint: format!("{base_url}/chat/completions"),
        ..ModelConfig::default()
    };
    let astra = ModelConfig {
        kind: "openai".to_string(),
        model: "gpt-6-astra".to_string(),
        base_url: format!("{base_url}/v1"),
        key_env: "UNIT_CH2_OPENAI".to_string(),
        api: "responses".to_string(),
        reasoning_effort: "high".to_string(),
        price_in: 10.0,
        price_out: 50.0,
        ..ModelConfig::default()
    };
    let mini = ModelConfig {
        kind: "openai".to_string(),
        model: "gpt-6-mini".to_string(),
        base_url: format!("{base_url}/v1"),
        key_env: "UNIT_CH2_OPENAI".to_string(),
        api: "responses".to_string(),
        price_in: 1.0,
        price_out: 4.0,
        ..ModelConfig::default()
    };
    let local = ModelConfig {
        kind: "local".to_string(),
        model: "local-test".to_string(),
        base_url: format!("{base_url}/v1"),
        ..ModelConfig::default()
    };
    ModelsConfig {
        planner: Some(ds.clone()),
        consolidator: Some(ds),
        judge: Some(ModelConfig {
            kind: "jev".to_string(),
            model: "jev-1.13.0".to_string(),
            key_env: "UNIT_CH2_JEV".to_string(),
            test_endpoint: format!("{base_url}/v1/systemone"),
            ..ModelConfig::default()
        }),
        choices: HashMap::from([
            (ROLE_PLANNER.to_string(), vec![astra.clone(), mini, local]),
            (ROLE_CONSOLIDATOR.to_string(), vec![astra]),
        ]),
        budget_file: budget_file.to_string_lossy().into_owned(),
        budgets: HashMap::from([
            ("openai".to_string(), 1000.0),
            ("jev".to_string(), 60.0),
            ("deepseek".to_string(), 600.0),
        ]),
        ..ModelsConfig::default()
    }
}

#[test]
fn test_choices_runtime_reasoning_rules_keyless_and_concurrent_switches() {
    let _env = ENV_LOCK.lock();
    std::env::set_var("UNIT_CH2_OPENAI", "sk-unit-openai-0001");
    std::env::set_var("UNIT_CH2_DEEPSEEK", "unit-deepseek-0001");
    std::env::set_var("UNIT_CH2_JEV", "unit-jev-0001");

    let fail_hook: Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>> = Arc::new(Mutex::new(None));
    let fail_hook_srv = Arc::clone(&fail_hook);
    let srv = MockServer::start(move |_, req| {
        if let Some(cb) = fail_hook_srv.lock().take() {
            cb();
            return MockReply::status(503);
        }
        if req.method == "GET" {
            MockReply::ok_json(r#"{"object":"list","data":[]}"#)
        } else if req.path.ends_with("/responses") {
            MockReply::ok_json(
                r#"{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"{\"ok\":true}"}]}],"usage":{"input_tokens":1000,"output_tokens":2000}}"#,
            )
        } else {
            MockReply::ok_json(
                r#"{"choices":[{"message":{"content":"{\"ok\":true}"},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":10}}"#,
            )
        }
    });

    let dir = temp_dir("choices-full");
    let cfg = make_choices_config(&srv.base_url, &dir.join("budget.db"));

    // 1) TestChoicesConfigRules: all 9 invalid choice configurations rejected with "choices"
    let bad_mutations: Vec<(&str, Box<dyn Fn(&mut ModelsConfig)>)> = vec![
        (
            "role that does not switch",
            Box::new(|c| {
                let l = c.choices[ROLE_PLANNER][2].clone();
                c.choices.insert("judge".to_string(), vec![l]);
            }),
        ),
        (
            "choices without role's model",
            Box::new(|c| {
                c.consolidator = None;
            }),
        ),
        (
            "role with no choice",
            Box::new(|c| {
                c.choices.insert(ROLE_PLANNER.to_string(), vec![]);
            }),
        ),
        (
            "JEV choice",
            Box::new(|c| {
                let j = c.judge.clone().unwrap();
                c.choices.insert(ROLE_PLANNER.to_string(), vec![j]);
            }),
        ),
        (
            "role's own model again",
            Box::new(|c| {
                let own = c.consolidator.clone().unwrap();
                c.choices.insert(ROLE_CONSOLIDATOR.to_string(), vec![own]);
            }),
        ),
        (
            "one choice twice",
            Box::new(|c| {
                let first = c.choices[ROLE_PLANNER][0].clone();
                c.choices.get_mut(ROLE_PLANNER).unwrap().push(first);
            }),
        ),
        (
            "choice that is no model",
            Box::new(|c| {
                c.choices.insert(
                    ROLE_CONSOLIDATOR.to_string(),
                    vec![ModelConfig {
                        kind: "deepseek".to_string(),
                        model: String::new(),
                        key_env: "UNIT_CH2_DEEPSEEK".to_string(),
                        ..ModelConfig::default()
                    }],
                );
            }),
        ),
        (
            "choice with unsupported effort",
            Box::new(|c| {
                let base = c.choices[ROLE_PLANNER][2].base_url.clone();
                c.choices.insert(
                    ROLE_CONSOLIDATOR.to_string(),
                    vec![ModelConfig {
                        kind: "local".to_string(),
                        model: "local-test".to_string(),
                        base_url: base,
                        reasoning_effort: "high".to_string(),
                        ..ModelConfig::default()
                    }],
                );
            }),
        ),
        (
            "choice without key variable",
            Box::new(|c| {
                c.choices.get_mut(ROLE_CONSOLIDATOR).unwrap()[0].key_env = String::new();
            }),
        ),
    ];

    for (i, (name, mutate)) in bad_mutations.into_iter().enumerate() {
        let mut bad_cfg = make_choices_config(&srv.base_url, &dir.join(format!("bad-{i}.db")));
        mutate(&mut bad_cfg);
        let err = match open_models_with(&bad_cfg, Some(Arc::new(ProviderKeys::new(&bad_cfg)))) {
            Ok(_) => panic!("{name}: expected failure"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("choices"),
            "{name}: error should mention choices, got {err}"
        );
    }

    // 2) TestRunTimeReasoningDeepSeek & TestRunTimeReasoningResponses (including mid-call retry immutability!)
    let (models, budget, _) = open_models(&cfg).unwrap();
    let ctx = CallContext::background();
    let providers = models.providers();
    // Order: planner[deepseek, astra, mini, local], judge[jev], consolidator[deepseek, astra]
    assert_eq!(
        providers
            .iter()
            .map(|p| p.config().kind.as_str())
            .collect::<Vec<_>>(),
        vec!["deepseek", "openai", "openai", "local", "jev", "deepseek", "openai"]
    );
    let ds_planner = Arc::clone(&providers[0]);
    ds_planner.set_quick_retries_for_test();
    let astra_planner = Arc::clone(&providers[1]);
    let mini_planner = Arc::clone(&providers[2]);

    ds_planner
        .set_reasoning(Some(&Reasoning {
            thinking: true,
            effort: "max".to_string(),
        }))
        .unwrap();
    assert!(ds_planner
        .set_reasoning(Some(&Reasoning {
            thinking: true,
            effort: "xhigh".to_string(),
        }))
        .is_err());

    // Fail attempt 1 with 503 and mutate reasoning to disabled ("low", thinking=false) before retry!
    let ds_for_hook = Arc::clone(&ds_planner);
    *fail_hook.lock() = Some(Box::new(move || {
        ds_for_hook
            .set_reasoning(Some(&Reasoning {
                thinking: false,
                effort: "low".to_string(),
            }))
            .unwrap();
    }));
    ds_planner.complete(&ctx, "s", "p").unwrap();
    // Retry of the in-flight call MUST have kept thinking="max" (1024 + 131072)!
    let retry_body: Value = serde_json::from_slice(&srv.requests().pop().unwrap().body).unwrap();
    assert_eq!(retry_body["reasoning_effort"], "max");
    assert_eq!(retry_body["max_tokens"], json!(1024 + 131_072));
    // Subsequent call sees the new non-thinking reasoning!
    ds_planner.complete(&ctx, "s", "p").unwrap();
    let next_body: Value = serde_json::from_slice(&srv.requests().pop().unwrap().body).unwrap();
    assert_eq!(next_body["thinking"]["type"], "disabled");
    assert_eq!(next_body["temperature"], json!(0));
    ds_planner.set_reasoning(None).unwrap();

    // Responses runtime reasoning (astra & mini)
    astra_planner.complete(&ctx, "s", "p").unwrap();
    let b1: Value = serde_json::from_slice(&srv.requests().pop().unwrap().body).unwrap();
    assert_eq!(b1["reasoning"]["effort"], "high");
    assert_eq!(
        b1["max_output_tokens"],
        json!(1024 + DEFAULT_REASONING_TOKENS)
    );

    astra_planner
        .set_reasoning(Some(&Reasoning {
            thinking: false,
            effort: "high".to_string(),
        }))
        .unwrap();
    astra_planner.complete(&ctx, "s", "p").unwrap();
    let b2: Value = serde_json::from_slice(&srv.requests().pop().unwrap().body).unwrap();
    assert_eq!(b2["reasoning"]["effort"], "none");
    assert_eq!(b2["max_output_tokens"], json!(1024));
    assert!(b2.get("temperature").is_none());

    mini_planner.complete(&ctx, "s", "p").unwrap();
    let m1: Value = serde_json::from_slice(&srv.requests().pop().unwrap().body).unwrap();
    assert!(m1.get("reasoning").is_none());
    assert_eq!(m1["temperature"], json!(0));
    mini_planner
        .set_reasoning(Some(&Reasoning {
            thinking: true,
            effort: "low".to_string(),
        }))
        .unwrap();
    mini_planner.complete(&ctx, "s", "p").unwrap();
    let m2: Value = serde_json::from_slice(&srv.requests().pop().unwrap().body).unwrap();
    assert_eq!(m2["reasoning"]["effort"], "low");
    assert!(m2.get("temperature").is_none());

    // 2b) TestModelsUseChoices: refused switches leave active candidate untouched, observer + breaker_trips + check_key on choice-only kind
    models
        .use_candidate(ROLE_PLANNER, "openai:gpt-6-mini", None)
        .unwrap();
    models
        .planner
        .as_ref()
        .unwrap()
        .complete(&ctx, "s", "p")
        .unwrap();
    let before_refuse_body: Value =
        serde_json::from_slice(&srv.requests().pop().unwrap().body).unwrap();
    assert_eq!(before_refuse_body["model"], "gpt-6-mini");

    let low_thinking = Reasoning {
        thinking: true,
        effort: String::new(),
    };
    let bad_xhigh = Reasoning {
        thinking: true,
        effort: "xhigh".to_string(),
    };
    for (role, cand, r) in [
        (ROLE_PLANNER, "openai:gpt-4.1-mini", None),
        (ROLE_CONSOLIDATOR, "local:local-test", None),
        (ROLE_PLANNER, "local:local-test", Some(&low_thinking)),
        (ROLE_PLANNER, "deepseek:deepseek-flash", Some(&bad_xhigh)),
        ("judge", "jev:jev-1.13.0", None),
    ] {
        assert!(
            models.use_candidate(role, cand, r).is_err(),
            "expected ({role}, {cand}, {r:?}) to be refused"
        );
    }
    models
        .planner
        .as_ref()
        .unwrap()
        .complete(&ctx, "s", "p")
        .unwrap();
    let after_refuse_body: Value =
        serde_json::from_slice(&srv.requests().pop().unwrap().body).unwrap();
    assert_eq!(
        after_refuse_body["model"], "gpt-6-mini",
        "a refused switch must not change the active candidate"
    );

    // Switch back to DeepSeek with effort="high"
    models
        .use_candidate(
            ROLE_PLANNER,
            "deepseek:deepseek-flash",
            Some(&Reasoning {
                thinking: true,
                effort: "high".to_string(),
            }),
        )
        .unwrap();
    models
        .planner
        .as_ref()
        .unwrap()
        .complete(&ctx, "s", "p")
        .unwrap();
    let back_req = srv.requests().pop().unwrap();
    let back_body: Value = serde_json::from_slice(&back_req.body).unwrap();
    assert_eq!(back_req.path, "/chat/completions");
    assert_eq!(back_body["reasoning_effort"], "high");

    assert_eq!(models.breaker_trips().len(), 4);
    let seen_obs = Arc::new(AttemptLog::default());
    models.observe(Some(seen_obs.clone()));
    models
        .use_candidate(ROLE_CONSOLIDATOR, "openai:gpt-6-astra", None)
        .unwrap();
    models
        .consolidator
        .as_ref()
        .unwrap()
        .complete(&ctx, "s", "observed")
        .unwrap();
    assert_eq!(seen_obs.seen().len(), 1);
    assert_eq!(seen_obs.seen()[0].kind, "openai");

    // CheckKey for a kind ("openai") that only choices have
    let kc = models
        .check_key(&ctx, "openai", "sk-candidate-openai-0001")
        .unwrap();
    assert_eq!(kc.via, KEY_CHECK_MODELS);
    let kc_req = srv.requests().pop().unwrap();
    assert_eq!(kc_req.method, "GET");
    assert_eq!(kc_req.path, "/v1/models");
    assert_eq!(kc_req.auth, "Bearer sk-candidate-openai-0001");
    models.observe(None);

    // 3) TestRoleModelSwitchesUnderCalls (8 threads x 15 calls racing 40 switches)
    let ds_r = Reasoning {
        thinking: true,
        effort: "max".to_string(),
    };
    let oa_r = Reasoning {
        thinking: true,
        effort: "low".to_string(),
    };
    models
        .use_candidate(ROLE_PLANNER, "deepseek:deepseek-flash", Some(&ds_r))
        .unwrap();
    let before_race = srv.requests().len();
    std::thread::scope(|s| {
        for _ in 0..8 {
            let pl = Arc::clone(models.planner.as_ref().unwrap());
            s.spawn(move || {
                let c = CallContext::background();
                for _ in 0..15 {
                    pl.complete(&c, "s", "p").unwrap();
                }
            });
        }
        for i in 0..40 {
            if i % 2 == 0 {
                models
                    .use_candidate(ROLE_PLANNER, "openai:gpt-6-astra", Some(&oa_r))
                    .unwrap();
            } else {
                models
                    .use_candidate(ROLE_PLANNER, "deepseek:deepseek-flash", Some(&ds_r))
                    .unwrap();
            }
        }
    });
    for req in &srv.requests()[before_race..] {
        let b: Value = serde_json::from_slice(&req.body).unwrap();
        let valid_pair = (req.path == "/chat/completions" && b["reasoning_effort"] == "max")
            || (req.path == "/v1/responses" && b["reasoning"]["effort"] == "low");
        assert!(
            valid_pair,
            "mismatched candidate/reasoning under concurrent switch: path={} body={b}",
            req.path
        );
    }

    models.close().unwrap();
    close_model_files(budget.as_deref(), None);

    // 4) TestChoiceMayLackItsKey & TestOwnModelWithoutKeyIsNotCounted & TestUseWithoutChoices & TestProviderKeysWithChoices
    std::env::remove_var("UNIT_CH2_OPENAI");
    let cfg_nokey = make_choices_config(&srv.base_url, &dir.join("nokey.db"));
    let keys_nokey = Arc::new(ProviderKeys::new(&cfg_nokey));
    assert!(!keys_nokey.keyed(&cfg_nokey.choices[ROLE_PLANNER][0]));
    assert!(keys_nokey.keyed(cfg_nokey.planner.as_ref().unwrap()));
    assert!(keys_nokey.keyed(&cfg_nokey.choices[ROLE_PLANNER][2]));

    let (m_nk, b_nk, _) = open_models_with(&cfg_nokey, Some(Arc::clone(&keys_nokey))).unwrap();
    m_nk.use_candidate(ROLE_PLANNER, "openai:gpt-6-astra", None)
        .unwrap();
    let cnt_before = srv.count();
    let nk_err = m_nk
        .planner
        .as_ref()
        .unwrap()
        .complete(&ctx, "s", "p")
        .unwrap_err();
    assert!(nk_err.is_no_credential() && nk_err.is_model_unavailable());
    assert!(!counted_error(&ctx.consolidation_calls(), &nk_err));
    assert_eq!(srv.count(), cnt_before);

    keys_nokey
        .set_account(Some(&HashMap::from([(
            "openai".to_string(),
            "sk-account-openai-0001".to_string(),
        )])))
        .unwrap();
    assert!(keys_nokey.keyed(&cfg_nokey.choices[ROLE_PLANNER][0]));
    m_nk.planner
        .as_ref()
        .unwrap()
        .complete(&ctx, "s", "p")
        .unwrap();
    assert_eq!(
        srv.requests().pop().unwrap().auth,
        "Bearer sk-account-openai-0001"
    );
    m_nk.close().unwrap();
    close_model_files(b_nk.as_deref(), None);

    // TestUseWithoutChoices
    let mut plain_cfg = make_choices_config(&srv.base_url, &dir.join("plain.db"));
    plain_cfg.choices.clear();
    let (m_plain, b_plain, _) = open_models(&plain_cfg).unwrap();
    m_plain
        .use_candidate(
            ROLE_CONSOLIDATOR,
            "deepseek:deepseek-flash",
            Some(&Reasoning {
                thinking: true,
                effort: "max".to_string(),
            }),
        )
        .unwrap();
    assert!(m_plain
        .use_candidate(ROLE_PLANNER, "openai:gpt-6-astra", None)
        .is_err());
    assert!(Models::default()
        .use_candidate(ROLE_CONSOLIDATOR, "deepseek:deepseek-flash", None)
        .is_err());
    m_plain.close().unwrap();
    close_model_files(b_plain.as_deref(), None);

    // TestProviderKeysWithChoices (planner choices precede consolidator choices for first-seen base_url/key_env)
    std::env::set_var("UNIT_PK_OPENAI_PLANNER", "sk-planner-0001");
    std::env::set_var("UNIT_PK_OPENAI_FOLDER", "sk-folder-0001");
    let pk_cfg = ModelsConfig {
        planner: Some(ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_CH2_DEEPSEEK".to_string(),
            ..ModelConfig::default()
        }),
        judge: Some(ModelConfig {
            kind: "jev".to_string(),
            model: "jev-1.13.0".to_string(),
            key_env: "UNIT_CH2_JEV".to_string(),
            ..ModelConfig::default()
        }),
        consolidator: Some(ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_CH2_DEEPSEEK".to_string(),
            ..ModelConfig::default()
        }),
        choices: HashMap::from([
            (
                ROLE_CONSOLIDATOR.to_string(),
                vec![ModelConfig {
                    kind: "openai".to_string(),
                    model: "gpt-6-astra".to_string(),
                    base_url: "https://folder.example.com/v1".to_string(),
                    key_env: "UNIT_PK_OPENAI_FOLDER".to_string(),
                    ..ModelConfig::default()
                }],
            ),
            (
                ROLE_PLANNER.to_string(),
                vec![ModelConfig {
                    kind: "openai".to_string(),
                    model: "gpt-6-astra".to_string(),
                    base_url: "https://planner.example.com/v1".to_string(),
                    key_env: "UNIT_PK_OPENAI_PLANNER".to_string(),
                    ..ModelConfig::default()
                }],
            ),
        ]),
        ..ModelsConfig::default()
    };
    let pk = ProviderKeys::new(&pk_cfg);
    assert_eq!(pk.kinds(), vec!["deepseek", "jev", "openai"]);
    assert_eq!(
        pk.status()["openai"],
        KeyStatus {
            source: KEY_SOURCE_HOST.to_string(),
            fingerprint: fingerprint("sk-planner-0001"),
            base_url: "https://planner.example.com/v1".to_string(),
        }
    );
}

// =============================================================================
// 5. KEYS, FULL 14-CASE CHECK_KEY & MODELCACHE TESTS
// =============================================================================

#[test]
fn test_provider_keys_source_status_never_echoes_secret_and_full_check_key() {
    let _env = ENV_LOCK.lock();
    std::env::set_var("UNIT_K_DS", "host-deepseek-0001");
    std::env::set_var("UNIT_K_JEV", "host-jev-0001");

    let kcfg = ModelsConfig {
        planner: Some(ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_K_DS".to_string(),
            ..ModelConfig::default()
        }),
        judge: Some(ModelConfig {
            kind: "jev".to_string(),
            model: "jev-1.13.0".to_string(),
            key_env: "UNIT_K_JEV".to_string(),
            ..ModelConfig::default()
        }),
        ..ModelsConfig::default()
    };
    let keys = ProviderKeys::new(&kcfg);
    assert_eq!(keys.kinds(), vec!["deepseek", "jev"]);
    assert!(keys.uses("deepseek") && keys.uses("jev") && !keys.uses("openai") && !keys.uses("local"));

    // All 6 invalid account key sets rejected AND error string NEVER contains the candidate secret!
    for bad in [
        HashMap::from([("openai".to_string(), "sk-0123456789".to_string())]),
        HashMap::from([("jev".to_string(), "short".to_string())]),
        HashMap::from([("jev".to_string(), "has a space in it".to_string())]),
        HashMap::from([("jev".to_string(), "k".repeat(513))]),
        HashMap::from([("jev".to_string(), "non-ascii-ключ-0001".to_string())]),
        HashMap::from([
            ("deepseek".to_string(), "account-deepseek-0002".to_string()),
            ("local".to_string(), "local-key-0001".to_string()),
        ]),
    ] {
        let err = keys.set_account(Some(&bad)).unwrap_err();
        for secret in bad.values() {
            assert!(
                !err.to_string().contains(secret),
                "error {err:?} leaked secret {secret:?}"
            );
        }
    }

    // TestOpenModelsWithAnAccountKeyAndNoHostKey
    std::env::remove_var("UNIT_K_DS");
    let dir = temp_dir("check-key-14");
    let mut open_cfg = kcfg.clone();
    open_cfg.budget_file = dir.join("nohost.db").to_string_lossy().into_owned();
    let nh_keys = Arc::new(ProviderKeys::new(&open_cfg));
    assert!(open_models_with(&open_cfg, Some(Arc::clone(&nh_keys))).is_err());
    nh_keys
        .set_account(Some(&HashMap::from([(
            "deepseek".to_string(),
            "account-deepseek-0001".to_string(),
        )])))
        .unwrap();
    let (m_nh, b_nh, _) = open_models_with(&open_cfg, Some(Arc::clone(&nh_keys))).unwrap();
    m_nh.close().unwrap();
    close_model_files(b_nh.as_deref(), None);

    // Full 14-case TestCheckKey matrix (200, 204, 401, 402, 403, 404->200, 405->200, 404->402,
    // 404->500, 500, 429, 302 redirect not followed, hang timeout, closed conn + missing kind)
    std::env::set_var("UNIT_K_DS", "host-deepseek-0001");
    let state = Arc::new(Mutex::new((200i32, 200i32)));
    let state_srv = Arc::clone(&state);
    let srv = MockServer::start(move |_, req| {
        let (m_code, c_code) = *state_srv.lock();
        let code = if req.method == "GET" { m_code } else { c_code };
        match code {
            0 => MockReply::StallBeforeHeaders { hold_ms: 2_000 },
            -1 => MockReply::DropConnection,
            302 => MockReply::Response {
                status: 302,
                headers: vec![("Location".to_string(), "/redirected".to_string())],
                body: b"{}".to_vec(),
            },
            c => MockReply::status(c as u16),
        }
    });

    let bpath = dir.join("check14.db");
    let chk_cfg = ModelsConfig {
        planner: Some(ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_K_DS".to_string(),
            test_endpoint: format!("{}/chat/completions", srv.base_url),
            ..ModelConfig::default()
        }),
        judge: Some(ModelConfig {
            kind: "jev".to_string(),
            model: "jev-1.13.0".to_string(),
            key_env: "UNIT_K_JEV".to_string(),
            test_endpoint: format!("{}/v1/systemone", srv.base_url),
            ..ModelConfig::default()
        }),
        budget_file: bpath.to_string_lossy().into_owned(),
        ..ModelsConfig::default()
    };
    let (models, budget, _) =
        open_models_with(&chk_cfg, Some(Arc::new(ProviderKeys::new(&chk_cfg)))).unwrap();
    let log = Arc::new(AttemptLog::default());
    models.observe(Some(log.clone()));
    let candidate = "candidate-key-0001";

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum WantErr {
        Ok,
        Rejected,
        Unavailable,
    }

    let cases = vec![
        ("models answers", "deepseek", 200, 200, 0u64, "models", 200u16, WantErr::Ok),
        ("JEV models 204", "jev", 204, 200, 0, "models", 204, WantErr::Ok),
        ("wrong key 401", "deepseek", 401, 200, 0, "models", 401, WantErr::Rejected),
        ("empty balance 402", "deepseek", 402, 200, 0, "models", 402, WantErr::Rejected),
        ("forbidden 403", "jev", 403, 200, 0, "models", 403, WantErr::Rejected),
        ("no models route 404", "deepseek", 404, 200, 0, "completion", 200, WantErr::Ok),
        ("no models method 405", "jev", 405, 200, 0, "completion", 200, WantErr::Ok),
        ("completion rejects 402", "deepseek", 404, 402, 0, "completion", 402, WantErr::Rejected),
        ("completion fails 500", "jev", 404, 500, 0, "completion", 500, WantErr::Unavailable),
        ("server error 500", "deepseek", 500, 200, 0, "models", 500, WantErr::Unavailable),
        ("throttled 429", "deepseek", 429, 200, 0, "models", 429, WantErr::Unavailable),
        ("redirect 302", "jev", 302, 200, 0, "models", 302, WantErr::Unavailable),
        ("hang timeout", "deepseek", 0, 200, 120, "models", 0, WantErr::Unavailable),
        ("closed connection", "jev", -1, 200, 0, "models", 0, WantErr::Unavailable),
    ];

    for (name, kind, m_st, c_st, dl_ms, want_via, want_status, want_err) in cases {
        *state.lock() = (m_st, c_st);
        let before = srv.requests().len();
        let base_ctx = CallContext::background();
        let (ctx, _cancel) = if dl_ms > 0 {
            let (c, h) = base_ctx.with_timeout(Duration::from_millis(dl_ms));
            (c, Some(h))
        } else {
            (base_ctx, None)
        };
        let res = models.check_key(&ctx, kind, candidate);
        match (want_err, res) {
            (WantErr::Ok, Ok(ck)) => {
                assert_eq!(ck.via, want_via, "{name}");
                assert_eq!(ck.status, want_status, "{name}");
            }
            (WantErr::Rejected, Err(e)) => {
                assert!(e.is_key_rejected(), "{name}: {e}");
                assert!(!e.to_string().contains(candidate), "{name}: leaked key");
                let ck = e.key_check().unwrap();
                assert_eq!((ck.via.as_str(), ck.status), (want_via, want_status), "{name}");
            }
            (WantErr::Unavailable, Err(e)) => {
                assert!(e.is_key_check_unavailable(), "{name}: {e}");
                assert!(!e.to_string().contains(candidate), "{name}: leaked key");
                if dl_ms > 0 {
                    assert!(e.to_string().contains("no answer within the check's 10s"), "{e}");
                }
                let ck = e.key_check().unwrap();
                assert_eq!((ck.via.as_str(), ck.status), (want_via, want_status), "{name}");
            }
            (w, got) => panic!("{name}: wanted {w:?}, got {got:?}"),
        }

        if want_via == "completion" && want_err == WantErr::Ok {
            let fallback_req = &srv.requests()[before + 1];
            let body: Value = serde_json::from_slice(&fallback_req.body).unwrap();
            if kind == "deepseek" {
                assert_eq!(body["model"], "deepseek-flash");
                assert_eq!(body["max_tokens"], json!(1));
            } else {
                assert_eq!(body["model"], "jev-1.13.0");
                assert_eq!(body["questions"].as_object().unwrap().len(), 1);
            }
        }
    }

    // Missing kind ("openai") -> ErrKeyCheckUnavailable
    let miss_err = models
        .check_key(&CallContext::background(), "openai", candidate)
        .unwrap_err();
    assert!(miss_err.is_key_check_unavailable());
    assert!(log.seen().is_empty());
    assert_eq!(models.rejections()["deepseek"], 0);
    assert!(read_budget_attempts(&bpath).is_empty());

    models.close().unwrap();
    close_model_files(budget.as_deref(), None);
}

#[test]
fn test_private_mode_posix_only_and_model_cache_comprehensive() {
    let _env = ENV_LOCK.lock();
    std::env::set_var("UNIT_MC_OA", "test-only-placeholder");
    std::env::set_var("UNIT_MC_JEV", "test-only-placeholder");
    let dir = temp_dir("mc-comprehensive");

    // 1) TestPrivateModeCheckIsPOSIXOnly
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for posix in [true, false] {
            let prev = set_posix_modes_for_test(posix);
            let b_file = dir.join(format!("readable-b-{posix}.db"));
            let c_file = dir.join(format!("readable-c-{posix}.db"));
            std::fs::write(&b_file, b"").unwrap();
            std::fs::write(&c_file, b"").unwrap();
            std::fs::set_permissions(&b_file, std::fs::Permissions::from_mode(0o644)).unwrap();
            std::fs::set_permissions(&c_file, std::fs::Permissions::from_mode(0o644)).unwrap();

            let b_res = Budget::open(&b_file);
            let c_res = ModelCache::open(&c_file);
            set_posix_modes_for_test(prev);

            if posix {
                assert!(b_res.is_err() && c_res.is_err());
            } else {
                b_res.unwrap().close().unwrap();
                c_res.unwrap().close().unwrap();
            }
        }
    }

    // 2) TestModelCacheLookupAndLastWriteWins (including canceled caller store)
    let cpath = dir.join("lww.db");
    let ca = ModelCache::open(&cpath).unwrap();
    let cb = ModelCache::open(&cpath).unwrap();
    let ctx = CallContext::background();
    assert!(ca.lookup(&ctx, "k").is_none());
    ca.store(&ctx, "k", b"{\"first\":1}").unwrap();
    assert_eq!(cb.lookup(&ctx, "k").unwrap(), b"{\"first\":1}");
    cb.store(&ctx, "k", b"{\"second\":2}").unwrap();
    assert_eq!(ca.lookup(&ctx, "k").unwrap(), b"{\"second\":2}");

    let (canceled_ctx, cancel_h) = ctx.with_cancel();
    cancel_h.cancel();
    ca.store(&canceled_ctx, "late", b"{}").unwrap();
    assert_eq!(cb.lookup(&ctx, "late").unwrap(), b"{}");
    ca.close().unwrap();
    cb.close().unwrap();

    // 3) TestReplayKeyCoversKindEndpointModelAndBody (including length-prefix boundary)
    let base_key = replay_key("deepseek", "https://api.example/chat/completions", "m", b"{\"a\":1}");
    assert_eq!(base_key.len(), 64);
    for other in [
        replay_key("openai", "https://api.example/chat/completions", "m", b"{\"a\":1}"),
        replay_key("deepseek", "https://api.example/v2/chat/completions", "m", b"{\"a\":1}"),
        replay_key("deepseek", "https://api.example/chat/completions", "n", b"{\"a\":1}"),
        replay_key("deepseek", "https://api.example/chat/completions", "m", b"{\"a\": 1}"),
        replay_key("deepseekh", "ttps://api.example/chat/completions", "m", b"{\"a\":1}"),
    ] {
        assert_ne!(other, base_key);
    }

    // 4) TestProviderRecordsOnlyRepliesItReturns & TestBrokenModelCacheNeverFailsACall
    let reply_mode: Arc<Mutex<(u16, String)>> = Arc::new(Mutex::new((
        200,
        r#"{"choices":[{"message":{"content":"fine"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1000,"completion_tokens":10}}"#.to_string(),
    )));
    let rm_srv = Arc::clone(&reply_mode);
    let srv = MockServer::start(move |_, _| {
        let (st, body) = rm_srv.lock().clone();
        MockReply::Response {
            status: st,
            headers: vec![("Content-Type".to_string(), "application/json".to_string())],
            body: body.into_bytes(),
        }
    });
    let rec_cache = Arc::new(ModelCache::open(dir.join("records-only.db")).unwrap());
    let rec_budget = Arc::new(Budget::open(dir.join("records-budget.db")).unwrap());
    let mut p = Provider::new(
        ModelConfig {
            kind: "openai".to_string(),
            model: "test-model".to_string(),
            base_url: format!("{}/v1", srv.base_url),
            key_env: "UNIT_MC_OA".to_string(),
            price_in: 1.0,
            price_out: 2.0,
            max_attempts: 1,
            ..ModelConfig::default()
        },
        Some(Arc::clone(&rec_budget)),
    )
    .unwrap();
    p.set_impatient_for_test();
    p.set_cache(Some(Arc::clone(&rec_cache)));

    let good_body = r#"{"choices":[{"message":{"content":"fine"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1000,"completion_tokens":10}}"#;
    for (i, (st, bad_body)) in [
        (500, good_body),
        (429, good_body),
        (400, good_body),
        (200, r#"{"choices":[]}"#),
        (200, r#"{"choices":[{"message":{"content":""}}],"usage":{"prompt_tokens":10,"completion_tokens":0}}"#),
        (200, r#"{"choices":[{"message":{"content":"partial"},"finish_reason":"length"}],"usage":{"prompt_tokens":10,"completion_tokens":1024}}"#),
        (200, r#"{"choices":[{"message":{"content":"fine"}}]}"#),
    ]
    .into_iter()
    .enumerate()
    {
        let prompt = format!("prompt {i}");
        *reply_mode.lock() = (st, bad_body.to_string());
        assert!(p.complete(&ctx, "system", &prompt).is_err());

        *reply_mode.lock() = (200, good_body.to_string());
        let before = srv.count();
        let (t1, u1) = p.complete(&ctx, "system", &prompt).unwrap();
        assert_eq!(t1, "fine");
        assert_eq!(u1.cached, 0);
        assert_eq!(srv.count(), before + 1);
        let (_, u2) = p.complete(&ctx, "system", &prompt).unwrap();
        assert_eq!(u2.cached, 1);
        assert_eq!(srv.count(), before + 1);
    }

    // CompleteWith records cut reply at 1024; Complete replaying same body rejects it as truncated!
    *reply_mode.lock() = (
        200,
        r#"{"choices":[{"message":{"content":"partial"},"finish_reason":"length"}],"usage":{"prompt_tokens":10,"completion_tokens":1024}}"#.to_string(),
    );
    let (cut_txt, cut_u) = p.complete_with(&ctx, "system", "cut", 1024).unwrap();
    assert_eq!(cut_txt, "partial");
    assert_eq!(cut_u.cached, 0);
    let before_cut = srv.count();
    let replay_cut_err = p.complete(&ctx, "system", "cut").unwrap_err();
    assert!(replay_cut_err.to_string().contains("output token budget"));
    assert_eq!(srv.count(), before_cut);

    // Corrupted SQLite entry in `replies` is treated as a miss and overwritten cleanly
    Connection::open(dir.join("records-only.db"))
        .unwrap()
        .execute("UPDATE replies SET body='not a reply'", [])
        .unwrap();
    *reply_mode.lock() = (200, good_body.to_string());
    let (live_again, u_live) = p.complete(&ctx, "system", "prompt 0").unwrap();
    assert_eq!(live_again, "fine");
    assert_eq!(u_live.cached, 0);
    let (_, u_rep) = p.complete(&ctx, "system", "prompt 0").unwrap();
    assert_eq!(u_rep.cached, 1);

    // 5) TestProviderReplaysJEVDecision & TestProviderCacheSharedByConcurrentProcesses & TestOpenModelsSharesOneModelCache
    let jev_mode = Arc::new(Mutex::new(
        r#"{"model":"jev-1.13.0","answers":{"a":{"type":"noul","noul":0.4}},"usage":{"input_tokens":1000,"output_tokens":1}}"#.to_string(),
    ));
    let jm_srv = Arc::clone(&jev_mode);
    let jev_srv = MockServer::start(move |_, _| MockReply::ok_json(jm_srv.lock().clone()));
    let jev_cache = Arc::new(ModelCache::open(dir.join("jev-cache.db")).unwrap());
    let mut p_jev = Provider::new(
        ModelConfig {
            kind: "jev".to_string(),
            model: "jev-1.13.0".to_string(),
            key_env: "UNIT_MC_JEV".to_string(),
            test_endpoint: jev_srv.base_url.clone(),
            max_attempts: 1,
            ..ModelConfig::default()
        },
        Some(Arc::clone(&rec_budget)),
    )
    .unwrap();
    p_jev.set_cache(Some(Arc::clone(&jev_cache)));
    let one_q = HashMap::from([("a".to_string(), binary_q("Relevant?"))]);
    for bad_jev in [
        r#"{"model":"jev-1.13.0","answers":{"a":{"type":"noul","noul":null}},"usage":{"input_tokens":1000,"output_tokens":1}}"#,
        r#"{"model":"jev-1.13.0","answers":{"a":{"type":"noul","noul":0.4}}}"#,
        r#"{"model":"jev-1.13.0","answers":{"b":{"type":"noul","noul":0.4}},"usage":{"input_tokens":1000,"output_tokens":1}}"#,
    ] {
        *jev_mode.lock() = bad_jev.to_string();
        assert!(p_jev.decide(&ctx, &json!("ev"), &one_q).is_err());
    }
    *jev_mode.lock() = r#"{"model":"jev-1.13.0","answers":{"a":{"type":"noul","noul":0.4}},"usage":{"input_tokens":1000,"output_tokens":1}}"#.to_string();
    let (jans, ju1) = p_jev.decide(&ctx, &json!("ev"), &one_q).unwrap();
    assert_eq!(jans["a"], 0.4);
    assert_eq!(ju1.cached, 0);
    let (jans2, ju2) = p_jev.decide(&ctx, &json!("ev"), &one_q).unwrap();
    assert_eq!(jans2["a"], 0.4);
    assert_eq!(ju2.cached, 1);
    assert_eq!(jev_srv.count(), 4);

    // Concurrent two-process shared ModelCache test
    let shared_cpath = dir.join("shared-proc-cache.db");
    let shared_bpath = dir.join("shared-proc-budget.db");
    let seq_rep = Arc::new(AtomicUsize::new(0));
    let seq_srv = Arc::clone(&seq_rep);
    let proc_srv = MockServer::start(move |_, _| {
        let n = seq_srv.fetch_add(1, Ordering::SeqCst) + 1;
        MockReply::ok_json(format!(
            r#"{{"choices":[{{"message":{{"content":"reply {n}"}},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":100,"completion_tokens":10}}}}"#
        ))
    });
    let make_proc = || {
        let mc = Arc::new(ModelCache::open(&shared_cpath).unwrap());
        let mb = Arc::new(Budget::open(&shared_bpath).unwrap());
        let mut pr = Provider::new(
            ModelConfig {
                kind: "openai".to_string(),
                model: "test-model".to_string(),
                base_url: format!("{}/v1", proc_srv.base_url),
                key_env: "UNIT_MC_OA".to_string(),
                price_in: 1.0,
                price_out: 2.0,
                max_attempts: 1,
                ..ModelConfig::default()
            },
            Some(Arc::clone(&mb)),
        )
        .unwrap();
        pr.set_cache(Some(Arc::clone(&mc)));
        (Arc::new(pr), mc, mb)
    };
    let (pa, ca1, ba1) = make_proc();
    let (pb, cb1, bb1) = make_proc();
    std::thread::scope(|s| {
        for w in 0..8 {
            let pr = if w % 2 == 0 {
                Arc::clone(&pa)
            } else {
                Arc::clone(&pb)
            };
            s.spawn(move || {
                let c = CallContext::background();
                for k in 0..6 {
                    let (txt, _) = pr
                        .complete(&c, "system", &format!("prompt {}", (w + k) % 4))
                        .unwrap();
                    assert!(txt.starts_with("reply "));
                }
            });
        }
    });
    let sent_after = proc_srv.count();
    for i in 0..4 {
        let prm = format!("prompt {i}");
        let (ra, ua) = pa.complete(&ctx, "system", &prm).unwrap();
        let (rb, ub) = pb.complete(&ctx, "system", &prm).unwrap();
        assert_eq!(ra, rb);
        assert_eq!(ua.cached, 1);
        assert_eq!(ub.cached, 1);
    }
    assert_eq!(proc_srv.count(), sent_after);
    pa.close().unwrap();
    pb.close().unwrap();
    ca1.close().unwrap();
    cb1.close().unwrap();
    ba1.close().unwrap();
    bb1.close().unwrap();

    // OpenModelsSharesOneModelCache: failed OpenModels closes opened cache!
    let leak_cache_path = dir.join("no-leak-cache.db");
    assert!(open_models(&ModelsConfig {
        judge: Some(ModelConfig {
            kind: "nope".to_string(),
            model: "m".to_string(),
            ..ModelConfig::default()
        }),
        model_cache: leak_cache_path.to_string_lossy().into_owned(),
        ..ModelsConfig::default()
    })
    .is_err());
    assert!(!dir.join("no-leak-cache.db-wal").exists());
}

// =============================================================================
// 6. DEEPSEEK REASONING, OPENAI RESPONSES & RESERVATION SCALING TESTS
// =============================================================================

#[test]
fn test_deepseek_reasoning_and_openai_responses_suites() {
    let _env = ENV_LOCK.lock();
    std::env::set_var("UNIT_DS_R", "test-only-placeholder");
    std::env::set_var("UNIT_OA_R", "test-only-placeholder");
    let dir = temp_dir("reasoning-responses");
    let ctx = CallContext::background();

    // 1) DeepSeek reasoning requests, tokens override, visible cap, empty-content failure, reservation & config guards
    let srv_ds = MockServer::start(|_, _| {
        MockReply::ok_json(
            r#"{"choices":[{"message":{"content":"{}"},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":10}}"#,
        )
    });
    let b_ds = Arc::new(Budget::open(dir.join("ds.db")).unwrap());
    for (eff, sent, room) in [
        ("", "high", 65_536usize),
        ("low", "low", 65_536),
        ("high", "high", 65_536),
        ("max", "max", 131_072),
    ] {
        let p = Provider::new(
            ModelConfig {
                kind: "deepseek".to_string(),
                model: "deepseek-flash".to_string(),
                key_env: "UNIT_DS_R".to_string(),
                test_endpoint: srv_ds.base_url.clone(),
                thinking: true,
                reasoning_effort: eff.to_string(),
                ..ModelConfig::default()
            },
            Some(Arc::clone(&b_ds)),
        )
        .unwrap();
        p.complete(&ctx, "s", "p").unwrap();
        let b1: Value = serde_json::from_slice(&srv_ds.requests().pop().unwrap().body).unwrap();
        assert_eq!(b1["thinking"]["type"], "enabled");
        assert_eq!(b1["reasoning_effort"], sent);
        assert_eq!(b1["max_tokens"], json!(1024 + room));
        assert!(b1.get("temperature").is_none());

        p.complete_json(&ctx, "s", "p").unwrap();
        let b2: Value = serde_json::from_slice(&srv_ds.requests().pop().unwrap().body).unwrap();
        assert_eq!(b2["max_tokens"], json!(2048 + room));
        assert_eq!(b2["response_format"]["type"], "json_object");

        p.complete_with(&ctx, "s", "p", 300).unwrap();
        let b3: Value = serde_json::from_slice(&srv_ds.requests().pop().unwrap().body).unwrap();
        assert_eq!(b3["max_tokens"], json!(300 + room));
    }

    // Tokens override & visible cap (16384 + 376832 = 393216)
    let p_max = Provider::new(
        ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_DS_R".to_string(),
            test_endpoint: srv_ds.base_url.clone(),
            thinking: true,
            max_tokens: MAX_DEEPSEEK_TOKENS as i64,
            reasoning_tokens: MAX_DEEPSEEK_REASONING_TOKENS as i64,
            ..ModelConfig::default()
        },
        Some(Arc::clone(&b_ds)),
    )
    .unwrap();
    p_max.complete(&ctx, "s", "p").unwrap();
    let b_max: Value = serde_json::from_slice(&srv_ds.requests().pop().unwrap().body).unwrap();
    assert_eq!(b_max["max_tokens"], json!(393_216));
    let before_cap = srv_ds.count();
    assert!(p_max
        .complete_with(&ctx, "s", "p", MAX_DEEPSEEK_TOKENS + 1)
        .is_err());
    assert_eq!(srv_ds.count(), before_cap);

    // DeepSeek reasoning without content fails after 1 retry & settles both attempts!
    let srv_empty_ds = MockServer::start(|_, req| {
        let b: Value = serde_json::from_slice(&req.body).unwrap();
        let lim = b["max_tokens"].as_u64().unwrap_or(1024);
        MockReply::ok_json(format!(
            r#"{{"choices":[{{"message":{{"content":"","reasoning_content":"thinking..."}},"finish_reason":"length"}}],"usage":{{"prompt_tokens":100,"completion_tokens":{lim}}}}}"#
        ))
    });
    let b_empty_path = dir.join("ds-empty.db");
    let b_empty = Arc::new(Budget::open(&b_empty_path).unwrap());
    let p_empty = Arc::new(
        Provider::new(
            ModelConfig {
                kind: "deepseek".to_string(),
                model: "deepseek-flash".to_string(),
                key_env: "UNIT_DS_R".to_string(),
                test_endpoint: srv_empty_ds.base_url.clone(),
                thinking: true,
                reasoning_effort: "max".to_string(),
                ..ModelConfig::default()
            },
            Some(Arc::clone(&b_empty)),
        )
        .unwrap(),
    );
    p_empty.set_quick_retries_for_test();
    let log_empty = Arc::new(AttemptLog::default());
    Models {
        planner: Some(p_empty.clone()),
        ..Models::default()
    }
    .observe(Some(log_empty.clone()));
    assert!(p_empty.complete(&ctx, "s", "p").is_err());
    assert!(p_empty.complete_with(&ctx, "s", "p", 400).is_err());
    assert_eq!(log_empty.outcomes(), "invalid invalid invalid invalid");
    let (h_emp, s_emp) = read_account_held_spent(&b_empty_path, "deepseek");
    let want_emp = 2.0 * (100.0 * 2.0 + ((1024 + 131_072) as f64) * 8.0) / 1e6
        + 2.0 * (100.0 * 2.0 + ((400 + 131_072) as f64) * 8.0) / 1e6;
    assert!(near(h_emp, 0.0) && near(s_emp, want_emp));

    // DeepSeek config guards
    for bad in [
        ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_DS_R".to_string(),
            thinking: false,
            reasoning_effort: "max".to_string(),
            ..ModelConfig::default()
        },
        ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_DS_R".to_string(),
            thinking: false,
            reasoning_tokens: 1000,
            ..ModelConfig::default()
        },
        ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_DS_R".to_string(),
            thinking: true,
            reasoning_effort: "medium".to_string(),
            ..ModelConfig::default()
        },
        ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_DS_R".to_string(),
            thinking: true,
            reasoning_effort: "none".to_string(),
            ..ModelConfig::default()
        },
        ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_DS_R".to_string(),
            thinking: true,
            reasoning_tokens: (MAX_DEEPSEEK_REASONING_TOKENS + 1) as i64,
            ..ModelConfig::default()
        },
        ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_DS_R".to_string(),
            api: "responses".to_string(),
            ..ModelConfig::default()
        },
    ] {
        assert!(Provider::new(bad, Some(Arc::clone(&b_ds))).is_err());
    }

    // 2) OpenAI Responses suite: without reasoning, reasoningTokens override, incomplete cut reply,
    // refusal without output_text, config guards, key check, reservation, flushAttemptTimeout
    let oa_mode = Arc::new(Mutex::new(
        r#"{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}],"usage":{"input_tokens":1000,"output_tokens":3000}}"#.to_string(),
    ));
    let oa_m_srv = Arc::clone(&oa_mode);
    let srv_oa = MockServer::start(move |_, _| MockReply::ok_json(oa_m_srv.lock().clone()));

    let p_oa_plain = Provider::new(
        ModelConfig {
            kind: "openai".to_string(),
            model: "gpt-4.1-mini".to_string(),
            base_url: format!("{}/v1", srv_oa.base_url),
            key_env: "UNIT_OA_R".to_string(),
            api: "responses".to_string(),
            ..ModelConfig::default()
        },
        Some(Arc::clone(&b_ds)),
    )
    .unwrap();
    p_oa_plain.complete(&ctx, "s", "p").unwrap();
    let oa_b1: Value = serde_json::from_slice(&srv_oa.requests().pop().unwrap().body).unwrap();
    assert_eq!(oa_b1["max_output_tokens"], json!(1024));
    assert_eq!(oa_b1["temperature"], json!(0));
    assert!(oa_b1.get("reasoning").is_none());

    let p_oa_tok = Provider::new(
        ModelConfig {
            kind: "openai".to_string(),
            model: "gpt-6-astra".to_string(),
            base_url: format!("{}/v1", srv_oa.base_url),
            key_env: "UNIT_OA_R".to_string(),
            api: "responses".to_string(),
            reasoning_effort: "medium".to_string(),
            reasoning_tokens: 5000,
            max_tokens: 3000,
            price_in: 2.0,
            price_out: 8.0,
            ..ModelConfig::default()
        },
        Some(Arc::clone(&b_ds)),
    )
    .unwrap();
    p_oa_tok.complete(&ctx, "s", "p").unwrap();
    let oa_b2: Value = serde_json::from_slice(&srv_oa.requests().pop().unwrap().body).unwrap();
    assert_eq!(oa_b2["max_output_tokens"], json!(8000));
    assert_eq!(
        p_oa_tok.models_url(p_oa_tok.endpoint()),
        format!("{}/v1/models", srv_oa.base_url)
    );
    let chk_b: Value = serde_json::from_slice(&p_oa_tok.check_body()).unwrap();
    assert_eq!(chk_b["input"], "ping");
    assert_eq!(chk_b["store"], json!(false));
    assert!(chk_b.get("messages").is_none());

    // Incomplete max_output_tokens -> Complete fails, CompleteWith accepts!
    *oa_mode.lock() = r#"{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"message","content":[{"type":"output_text","text":"partial"}]}],"usage":{"input_tokens":10,"output_tokens":20}}"#.to_string();
    assert!(p_oa_tok
        .complete(&ctx, "s", "p")
        .unwrap_err()
        .to_string()
        .contains("output token budget"));
    let (part, _) = p_oa_tok.complete_with(&ctx, "s", "p", 100).unwrap();
    assert_eq!(part, "partial");

    // Reply without output_text (refusal) fails & settles usage
    *oa_mode.lock() = r#"{"status":"completed","output":[{"type":"message","content":[{"type":"refusal","refusal":"no"}]}],"usage":{"input_tokens":1000,"output_tokens":50}}"#.to_string();
    assert!(p_oa_tok.complete(&ctx, "s", "p").is_err());

    // FlushAttemptTimeoutIsConfigurable
    assert_eq!(
        class_policies(&ModelConfig::default(), DEFAULT_MODEL_TIMEOUT)[CallClass::Flush.index()]
            .attempt_timeout,
        DEFAULT_MODEL_TIMEOUT
    );
    assert_eq!(
        class_policies(
            &ModelConfig {
                timeout_seconds: 900,
                ..ModelConfig::default()
            },
            Duration::from_secs(900)
        )[CallClass::Flush.index()]
        .attempt_timeout,
        FLUSH_ATTEMPT_TIMEOUT
    );
    assert_eq!(
        class_policies(
            &ModelConfig {
                timeout_seconds: 900,
                flush_attempt_timeout_seconds: 600,
                ..ModelConfig::default()
            },
            Duration::from_secs(900)
        )[CallClass::Flush.index()]
        .attempt_timeout,
        Duration::from_secs(600)
    );
    assert!(check_resilience(
        &ModelConfig {
            timeout_seconds: 300,
            flush_attempt_timeout_seconds: 301,
            ..ModelConfig::default()
        },
        Duration::from_secs(300)
    )
    .is_err());
}

#[test]
fn test_completion_reservation_scales_and_settle_release_survive_cancel() {
    let _env = ENV_LOCK.lock();
    std::env::set_var("UNIT_SC_DS", "test-only-placeholder");
    std::env::set_var("UNIT_SC_OA", "test-only-placeholder");
    std::env::set_var("UNIT_SC_JEV", "test-only-placeholder");
    let dir = temp_dir("scale-cancel");
    let ctx = CallContext::background();

    // 1) TestCompletionReservationScalesWithBody
    let srv = MockServer::start(|_, _| {
        MockReply::ok_json(
            r#"{"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":10,"completion_tokens":10}}"#,
        )
    });
    let bpath = dir.join("scale.db");
    let budget = Arc::new(
        Budget::open_with_caps(
            &bpath,
            Some(&HashMap::from([
                ("deepseek".to_string(), 100.0),
                ("openai".to_string(), 100.0),
            ])),
        )
        .unwrap(),
    );
    let ds = Provider::new(
        ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_SC_DS".to_string(),
            test_endpoint: srv.base_url.clone(),
            ..ModelConfig::default()
        },
        Some(Arc::clone(&budget)),
    )
    .unwrap();
    let oa = Provider::new(
        ModelConfig {
            kind: "openai".to_string(),
            model: "gpt-4.1-mini".to_string(),
            base_url: format!("{}/v1", srv.base_url),
            key_env: "UNIT_SC_OA".to_string(),
            ..ModelConfig::default()
        },
        Some(Arc::clone(&budget)),
    )
    .unwrap();

    let small_47k = "x".repeat(47_500);
    ds.complete(&ctx, "s", &small_47k).unwrap();
    oa.complete(&ctx, "s", &small_47k).unwrap();
    let atts_small = read_budget_attempts(&bpath);
    assert!(near(atts_small[0].reserved, 0.25));
    assert!(near(atts_small[1].reserved, 0.01));

    let big_150k = "x".repeat(150_000);
    ds.complete_with(&ctx, "s", &big_150k, 8192).unwrap();
    let ds_size = srv.requests().pop().unwrap().body.len();
    let want_ds_res = ((ds_size as f64) * 2e-6 + 8192.0 * 8e-6) * 1.2;
    assert!(want_ds_res > 0.25 && near(read_budget_attempts(&bpath)[2].reserved, want_ds_res));

    oa.complete_with(&ctx, "s", &big_150k, 8192).unwrap();
    let oa_size = srv.requests().pop().unwrap().body.len();
    let want_oa_res = ((oa_size as f64) / 4.0 * 0.40 / 1e6 + 8192.0 * 1.60 / 1e6) * 1.2;
    assert!(want_oa_res > 0.01 && near(read_budget_attempts(&bpath)[3].reserved, want_oa_res));

    // 2) TestSettleSurvivesCanceledCaller & TestReleaseSurvivesCanceledCaller
    let b_surv_path = dir.join("survive.db");
    let b_surv = Arc::new(Budget::open(&b_surv_path).unwrap());
    let p_surv = Provider::new(
        ModelConfig {
            kind: "openai".to_string(),
            model: "gpt-4.1-mini".to_string(),
            base_url: "https://openai.example/v1".to_string(),
            key_env: "UNIT_SC_OA".to_string(),
            max_attempts: 1,
            ..ModelConfig::default()
        },
        Some(Arc::clone(&b_surv)),
    )
    .unwrap();
    let (c_ctx, c_cancel) = ctx.with_cancel();
    let c_cancel_hook = c_cancel.clone();
    p_surv.set_transport_for_test(Some(Arc::new(move |_, _| {
        c_cancel_hook.cancel();
        Ok(TestTransportReply {
            status: 200,
            headers: vec![],
            body: br#"{"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":1000,"completion_tokens":10}}"#.to_vec(),
            on_close: None,
        })
    })));
    p_surv.complete(&c_ctx, "s", "p").unwrap();
    assert!(c_ctx.is_cancelled());
    let (h_s, s_s) = read_account_held_spent(&b_surv_path, "openai");
    assert!(near(h_s, 0.0) && s_s > 0.0);

    // Release survives canceled caller on 503 refusal
    let b_rel_path = dir.join("release-survive.db");
    let b_rel = Arc::new(Budget::open(&b_rel_path).unwrap());
    let p_rel = Provider::new(
        ModelConfig {
            kind: "openai".to_string(),
            model: "gpt-4.1-mini".to_string(),
            base_url: "https://openai.example/v1".to_string(),
            key_env: "UNIT_SC_OA".to_string(),
            max_attempts: 1,
            ..ModelConfig::default()
        },
        Some(Arc::clone(&b_rel)),
    )
    .unwrap();
    let (r_ctx, r_cancel) = ctx.with_cancel();
    let r_cancel_hook = r_cancel.clone();
    p_rel.set_transport_for_test(Some(Arc::new(move |_, _| {
        r_cancel_hook.cancel();
        Ok(TestTransportReply {
            status: 503,
            headers: vec![],
            body: br#"{"error":"overloaded"}"#.to_vec(),
            on_close: None,
        })
    })));
    let r_err = p_rel.complete(&r_ctx, "s", "p").unwrap_err();
    assert!(r_err.is_model_unavailable());
    assert!(r_err.to_string().contains("reservation released"));
    let (h_r, s_r) = read_account_held_spent(&b_rel_path, "openai");
    assert!(near(h_r, 0.0) && s_r == 0.0);
    assert_eq!(read_budget_attempts(&b_rel_path)[0].actual, Some(0.0));
}

// =============================================================================
// 7. RESILIENCE: RETRY-AFTER DATES, DURATION FORMAT, PROXY, PANIC PATH,
//    RAW ARC PROVIDER, RETRY BUDGET/FLOOR, BULKHEAD & HTTP/1.1 DROP ISOLATION
// =============================================================================

#[test]
fn test_retry_after_http_dates_duration_strings_and_backoff() {
    // 6a) All 3 Go http.ParseTime formats: RFC 1123 GMT, RFC 850, and ANSIC (including space-padded single-digit day!)
    // Use 2026-01-02 15:04:35 UTC vs now = 2026-01-02 15:04:05 UTC (+30_000 ms)
    let now_dt = chrono::NaiveDate::from_ymd_opt(2026, 1, 2)
        .unwrap()
        .and_hms_opt(15, 4, 5)
        .unwrap()
        .and_utc();
    let now_ms = now_dt.timestamp_millis();

    let rfc1123 = "Fri, 02 Jan 2026 15:04:35 GMT";
    let rfc850 = "Friday, 02-Jan-26 15:04:35 GMT";
    let ansic_space_day = "Fri Jan  2 15:04:35 2026";
    let ansic_two_digit = "Mon Jan 12 15:04:35 2026";

    assert_eq!(parse_retry_after("30", now_ms), Duration::from_secs(30));
    assert_eq!(parse_retry_after(rfc1123, now_ms), Duration::from_secs(30));
    assert_eq!(parse_retry_after(rfc850, now_ms), Duration::from_secs(30));
    assert_eq!(
        parse_retry_after(ansic_space_day, now_ms),
        Duration::from_secs(30)
    );
    assert!(parse_retry_after(ansic_two_digit, now_ms) > Duration::from_secs(86_400));

    // Non-GMT RFC2822 numeric offset, negative, past, or invalid strings return 0
    for zero_hdr in [
        "",
        "soon",
        "-5",
        "0",
        "Fri, 02 Jan 2026 15:04:35 +0000",
        "Fri, 02 Jan 2026 15:03:05 GMT",
    ] {
        assert_eq!(
            parse_retry_after(zero_hdr, now_ms),
            Duration::ZERO,
            "header {zero_hdr:?} should parse to 0"
        );
    }

    // 6e) Go-style Duration strings
    assert_eq!(format_go_duration(Duration::ZERO), "0s");
    assert_eq!(format_go_duration(Duration::from_nanos(500)), "500ns");
    assert_eq!(format_go_duration(Duration::from_nanos(1_500)), "1.5µs");
    assert_eq!(format_go_duration(Duration::from_micros(87_500)), "87.5ms");
    assert_eq!(format_go_duration(Duration::from_millis(120)), "120ms");
    assert_eq!(format_go_duration(Duration::from_secs(45)), "45s");
    assert_eq!(format_go_duration(Duration::from_millis(1_500)), "1.5s");
    assert_eq!(format_go_duration(Duration::from_secs(150)), "2m30s");
    assert_eq!(format_go_duration(Duration::from_secs(180)), "3m0s");
    assert_eq!(format_go_duration(Duration::from_secs(3_600)), "1h0m0s");

    // Backoff full jitter & Retry-After caps (`TestRetryDelayBacksOffWithFullJitter` & `TestHonoursRetryAfter`)
    let pols = class_policies(&ModelConfig::default(), DEFAULT_MODEL_TIMEOUT);
    let interactive = &pols[CallClass::Interactive.index()];
    let flush = &pols[CallClass::Flush.index()];
    let background = &pols[CallClass::Background.index()];

    for (pol, ceilings) in [
        (
            interactive,
            vec![
                Duration::from_millis(500),
                Duration::from_secs(1),
                Duration::from_secs(2),
                Duration::from_secs(4),
                Duration::from_secs(8),
                Duration::from_secs(8),
            ],
        ),
        (
            flush,
            vec![
                Duration::from_secs(2),
                Duration::from_secs(4),
                Duration::from_secs(8),
                Duration::from_secs(16),
                Duration::from_secs(32),
                Duration::from_secs(60),
            ],
        ),
        (
            background,
            vec![
                Duration::from_secs(2),
                Duration::from_secs(4),
                Duration::from_secs(8),
                Duration::from_secs(16),
                Duration::from_secs(32),
                Duration::from_secs(60),
            ],
        ),
    ] {
        for (idx, ceil) in ceilings.into_iter().enumerate() {
            let retry = idx + 1;
            assert_eq!(pol.retry_delay(retry, Duration::ZERO, 0.0), Duration::ZERO);
            assert_eq!(pol.retry_delay(retry, Duration::ZERO, 0.5), ceil / 2);
            let hi = pol.retry_delay(retry, Duration::ZERO, 0.999);
            assert!(hi < ceil && hi >= ceil.mul_f64(0.99));
        }
    }
    assert_eq!(
        interactive.retry_delay(1, Duration::from_secs(30), 0.5),
        Duration::from_secs(10)
    );
    assert_eq!(
        background.retry_delay(1, Duration::from_secs(30), 0.5),
        Duration::from_secs(30)
    );
    assert_eq!(
        background.retry_delay(1, Duration::from_secs(3600), 0.5),
        Duration::from_secs(300)
    );
}

#[test]
fn test_malformed_proxy_releases_unsent_request() {
    let _env = ENV_LOCK.lock();
    std::env::set_var("UNIT_PROXY_DS", "test-only-placeholder");
    std::env::set_var("UNIT_PROXY_OA", "test-only-placeholder");
    let dir = temp_dir("bad-proxy");
    let ctx = CallContext::background();

    // A) Direct proxy hook (`TestRequestFailingBeforeAConnectionIsReleased`)
    let srv = MockServer::start(|_, _| MockReply::ok_json(DEEPSEEK_REPLY));
    let bpath1 = dir.join("proxy1.db");
    let b1 = Arc::new(Budget::open(&bpath1).unwrap());
    let p1 = Provider::new(
        ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_PROXY_DS".to_string(),
            test_endpoint: srv.base_url.clone(),
            max_attempts: 1,
            ..ModelConfig::default()
        },
        Some(Arc::clone(&b1)),
    )
    .unwrap();
    p1.set_proxy_for_test(Some(Arc::new(|_| Err("malformed proxy setting".to_string()))));
    let err1 = p1.complete(&ctx, "s", "p").unwrap_err();
    assert!(err1.is_model_unavailable());
    assert!(err1.to_string().contains("reservation released"), "{err1}");
    assert_eq!(srv.count(), 0);
    assert_eq!(read_budget_attempts(&bpath1)[0].actual, Some(0.0));
    let (h1, _) = read_account_held_spent(&bpath1, "deepseek");
    assert!(near(h1, 0.0));

    // B) Malformed `HTTPS_PROXY` environment variable against a non-loopback https endpoint
    let saved_https = std::env::var("HTTPS_PROXY").ok();
    let saved_no_proxy = std::env::var("NO_PROXY").ok();
    std::env::remove_var("NO_PROXY");
    std::env::set_var("HTTPS_PROXY", "http://[::1");

    let bpath2 = dir.join("proxy2.db");
    let b2 = Arc::new(Budget::open(&bpath2).unwrap());
    let p2 = Provider::new(
        ModelConfig {
            kind: "openai".to_string(),
            model: "gpt-4.1-mini".to_string(),
            base_url: "https://openai.invalid/v1".to_string(),
            key_env: "UNIT_PROXY_OA".to_string(),
            max_attempts: 1,
            ..ModelConfig::default()
        },
        Some(Arc::clone(&b2)),
    )
    .unwrap();
    let res2 = p2.complete(&ctx, "s", "p");

    match saved_https {
        Some(v) => std::env::set_var("HTTPS_PROXY", v),
        None => std::env::remove_var("HTTPS_PROXY"),
    }
    match saved_no_proxy {
        Some(v) => std::env::set_var("NO_PROXY", v),
        None => std::env::remove_var("NO_PROXY"),
    }

    let err2 = res2.unwrap_err();
    assert!(err2.is_model_unavailable());
    assert!(err2.to_string().contains("reservation released"), "{err2}");
    assert_eq!(read_budget_attempts(&bpath2)[0].actual, Some(0.0));
    let (h2, _) = read_account_held_spent(&bpath2, "openai");
    assert!(near(h2, 0.0));
}

#[test]
fn test_panic_path_settles_all_three_subcases() {
    let _env = ENV_LOCK.lock();
    std::env::set_var("UNIT_PANIC_DS", "test-only-placeholder");
    let dir = temp_dir("panic-path");
    let ctx = CallContext::background();

    // Subcase 1: Panic BEFORE the reservation is resolved -> settled at input estimate
    {
        let bpath = dir.join("panic1.db");
        let budget = Arc::new(Budget::open(&bpath).unwrap());
        let p = Arc::new(
            Provider::new(
                ModelConfig {
                    kind: "deepseek".to_string(),
                    model: "deepseek-flash".to_string(),
                    key_env: "UNIT_PANIC_DS".to_string(),
                    test_endpoint: "http://127.0.0.1:1/chat/completions".to_string(),
                    max_attempts: 1,
                    ..ModelConfig::default()
                },
                Some(Arc::clone(&budget)),
            )
            .unwrap(),
        );
        let log = Arc::new(AttemptLog::default());
        Models {
            planner: Some(p.clone()),
            ..Models::default()
        }
        .observe(Some(log.clone()));

        let sent = Arc::new(AtomicUsize::new(0));
        let sent_h = Arc::clone(&sent);
        p.set_transport_for_test(Some(Arc::new(move |_, body| {
            sent_h.store(body.len(), Ordering::SeqCst);
            panic!("the transport broke");
        })));

        let err = p.complete(&ctx, "s", "p").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("panic: the transport broke"), "{msg}");
        assert!(
            msg.contains("; reservation settled at its input estimate"),
            "{msg}"
        );
        assert!(!msg.contains("remains held"), "{msg}");
        assert_eq!(log.outcomes(), "failed");
        // Verify settled usage was recorded on AttemptEvent (not Usage::default())!
        let ev = &log.seen()[0];
        let want_spent = (sent.load(Ordering::SeqCst) as f64) * 2.0 / 1e6;
        assert!(ev.usage.input_tokens > 0 && near(ev.usage.cny, want_spent));

        p.close().unwrap();
        let (held, spent) = read_account_held_spent(&bpath, "deepseek");
        let atts = read_budget_attempts(&bpath);
        assert!(near(held, 0.0) && near(spent, want_spent));
        assert_eq!(atts.len(), 1);
        assert!(near(atts[0].actual.unwrap(), want_spent));
    }

    // Subcase 2: Panic AFTER the reservation is settled (on body close) -> NOT settled again!
    {
        let bpath = dir.join("panic2.db");
        let budget = Arc::new(Budget::open(&bpath).unwrap());
        let p = Arc::new(
            Provider::new(
                ModelConfig {
                    kind: "deepseek".to_string(),
                    model: "deepseek-flash".to_string(),
                    key_env: "UNIT_PANIC_DS".to_string(),
                    test_endpoint: "http://127.0.0.1:1/chat/completions".to_string(),
                    max_attempts: 1,
                    ..ModelConfig::default()
                },
                Some(Arc::clone(&budget)),
            )
            .unwrap(),
        );
        let log = Arc::new(AttemptLog::default());
        Models {
            planner: Some(p.clone()),
            ..Models::default()
        }
        .observe(Some(log.clone()));

        p.set_transport_for_test(Some(Arc::new(move |_, _| {
            Ok(TestTransportReply {
                status: 200,
                headers: vec![],
                body: DEEPSEEK_REPLY.as_bytes().to_vec(),
                on_close: Some(Box::new(|| panic!("the body broke"))),
            })
        })));

        let err = p.complete(&ctx, "s", "p").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("panic: the body broke"), "{msg}");
        assert!(!msg.contains("reservation"), "{msg}");
        assert_eq!(log.outcomes(), "failed");

        p.close().unwrap();
        let (held, spent) = read_account_held_spent(&bpath, "deepseek");
        let atts = read_budget_attempts(&bpath);
        assert!(near(held, 0.0) && near(spent, DEEPSEEK_REPLY_CNY));
        assert_eq!(atts.len(), 1);
        assert!(near(atts[0].actual.unwrap(), DEEPSEEK_REPLY_CNY));
    }

    // Subcase 3: When the settlement panics too -> "; any reservation remains held" (no deadlock on Close!)
    {
        let bpath = dir.join("panic3.db");
        let budget = Arc::new(Budget::open(&bpath).unwrap());
        let p = Arc::new(
            Provider::new(
                ModelConfig {
                    kind: "deepseek".to_string(),
                    model: "deepseek-flash".to_string(),
                    key_env: "UNIT_PANIC_DS".to_string(),
                    test_endpoint: "http://127.0.0.1:1/chat/completions".to_string(),
                    max_attempts: 1,
                    ..ModelConfig::default()
                },
                Some(Arc::clone(&budget)),
            )
            .unwrap(),
        );
        p.set_transport_for_test(Some(Arc::new(move |tctx, _| {
            tctx.clear_budget();
            panic!("the transport broke");
        })));

        let err = p.complete(&ctx, "s", "p").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("panic: the transport broke"), "{msg}");
        assert!(msg.contains("; any reservation remains held"), "{msg}");
        assert!(!msg.contains("input estimate"), "{msg}");

        // Bulkhead permit returned and Close completes immediately without blocking
        p.close().unwrap();
        let (held, spent) = read_account_held_spent(&bpath, "deepseek");
        assert!(near(held, 0.25) && spent == 0.0);
    }
}

#[test]
fn test_raw_arc_provider_without_into_arc_and_breaker_states_and_trips() {
    let _env = ENV_LOCK.lock();
    std::env::set_var("UNIT_ARC_DS", "test-only-placeholder");
    std::env::set_var("UNIT_ARC_JEV", "test-only-placeholder");
    let srv = MockServer::start(|_, req| {
        if req.method == "GET" {
            MockReply::status(200)
        } else {
            MockReply::status(503)
        }
    });

    // 6d) Wrap `Arc::new(Provider::new(...))` directly WITHOUT `.into_arc()` or `Provider::new_arc(...)`!
    let ds1 = Arc::new(
        Provider::new(
            ModelConfig {
                kind: "deepseek".to_string(),
                model: "deepseek-flash".to_string(),
                key_env: "UNIT_ARC_DS".to_string(),
                test_endpoint: format!("{}/chat/completions", srv.base_url),
                max_attempts: 1,
                ..ModelConfig::default()
            },
            None,
        )
        .unwrap(),
    );
    let ds2 = Arc::new(
        Provider::new(
            ModelConfig {
                kind: "deepseek".to_string(),
                model: "deepseek-flash".to_string(),
                key_env: "UNIT_ARC_DS".to_string(),
                test_endpoint: format!("{}/chat/completions", srv.base_url),
                max_attempts: 1,
                ..ModelConfig::default()
            },
            None,
        )
        .unwrap(),
    );
    let jev = Arc::new(
        Provider::new(
            ModelConfig {
                kind: "jev".to_string(),
                model: "jev-1.13.0".to_string(),
                key_env: "UNIT_ARC_JEV".to_string(),
                test_endpoint: format!("{}/v1/systemone", srv.base_url),
                max_attempts: 1,
                ..ModelConfig::default()
            },
            None,
        )
        .unwrap(),
    );

    let shared = Models {
        planner: Some(ds1.clone()),
        judge: Some(jev.clone()),
        consolidator: Some(ds1.clone()),
    };
    let two_ds = Models {
        planner: Some(ds1.clone()),
        judge: Some(jev.clone()),
        consolidator: Some(ds2.clone()),
    };

    assert_eq!(shared.providers().len(), 2);
    assert_eq!(two_ds.providers().len(), 3);
    assert_eq!(
        shared.breakers(),
        vec![
            BreakerStatus {
                kind: "deepseek".to_string(),
                state: BREAKER_CLOSED.to_string()
            },
            BreakerStatus {
                kind: "jev".to_string(),
                state: BREAKER_CLOSED.to_string()
            },
        ]
    );
    assert_eq!(
        two_ds.breaker_trips(),
        HashMap::from([("deepseek".to_string(), 0), ("jev".to_string(), 0)])
    );
    assert_eq!(
        shared.rejections(),
        HashMap::from([("deepseek".to_string(), 0), ("jev".to_string(), 0)])
    );

    let log = Arc::new(AttemptLog::default());
    shared.observe(Some(log.clone()));
    let ctx = CallContext::background();
    shared.check_key(&ctx, "deepseek", "candidate-0001").unwrap();

    // Trip ds1 breaker (10 failures)
    for _ in 0..10 {
        let _ = ds1.complete(&ctx, "s", "p");
    }
    assert_eq!(log.seen().len(), 10);
    assert_eq!(
        shared.breakers(),
        vec![
            BreakerStatus {
                kind: "deepseek".to_string(),
                state: BREAKER_OPEN.to_string()
            },
            BreakerStatus {
                kind: "jev".to_string(),
                state: BREAKER_CLOSED.to_string()
            },
        ]
    );
    assert_eq!(shared.breaker_trips()["deepseek"], 1);
    assert_eq!(two_ds.breaker_trips()["deepseek"], 1);

    // Failed half-open probe trips ds1 a 2nd time
    shared.half_open_breakers();
    assert_eq!(ds1.breaker_state(), BREAKER_HALF_OPEN);
    let _ = ds1.complete(&ctx, "s", "p");
    assert_eq!(ds1.breaker_state(), BREAKER_OPEN);
    assert_eq!(two_ds.breaker_trips()["deepseek"], 2);

    // Trip ds2 -> kind sum becomes 2 + 1 = 3 on `two_ds`, while `shared` (deduped ds1) is 2!
    for _ in 0..10 {
        let _ = ds2.complete(&ctx, "s", "p");
    }
    assert_eq!(two_ds.breaker_trips()["deepseek"], 3);
    assert_eq!(shared.breaker_trips()["deepseek"], 2);

    // Short-delay breaker automatically transitions from open to half-open after delay expires
    let short = Breaker::with_delay_for_test(Duration::from_millis(80));
    short.open_for_test();
    assert_eq!(short.state(), BREAKER_OPEN);
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(short.state(), BREAKER_HALF_OPEN);
    assert!(!short.open());
    short.close_for_test();
    assert_eq!(short.state(), BREAKER_CLOSED);

    two_ds.close().unwrap();
}

#[test]
fn test_retry_budget_bounds_and_retry_floor_counts_as_they_start() {
    // 1) Deterministic RetryBudget window test (`TestRetryBudgetBoundsRetries`)
    let rb = RetryBudget::new();
    let t0 = 1_000_000i64;
    for _ in 0..5 {
        assert!(rb.allow_at(t0));
    }
    assert!(!rb.allow_at(t0));
    assert!(rb.allow_at(t0 + 1));

    for _ in 0..200 {
        rb.called_at(t0 + 2);
    }
    let mut allowed = 0usize;
    while rb.allow_at(t0 + 2) {
        allowed += 1;
    }
    assert_eq!(allowed, 40 - 6);

    // 61s later the window has expired -> floor of 5 per second again
    for _ in 0..5 {
        assert!(rb.allow_at(t0 + 63));
    }
    assert!(!rb.allow_at(t0 + 63));

    // 2) Live `TestRetryFloorCountsRetriesAsTheyStart`: 12 Flush calls hit 408 at once,
    // jittered waits spread across 2s -> >5 retry in total, <=5 start in any single second!
    let _env = ENV_LOCK.lock();
    std::env::set_var("UNIT_FLOOR_DS", "test-only-placeholder");
    const BURST: usize = 12;
    let srv = MockServer::start(|n, _| {
        if n <= BURST {
            MockReply::status(408)
        } else {
            MockReply::ok_json(DEEPSEEK_REPLY)
        }
    });
    let dir = temp_dir("retry-floor");
    let bpath = dir.join("floor.db");
    let budget = Arc::new(Budget::open(&bpath).unwrap());
    let p = Arc::new(
        Provider::new(
            ModelConfig {
                kind: "deepseek".to_string(),
                model: "deepseek-flash".to_string(),
                key_env: "UNIT_FLOOR_DS".to_string(),
                test_endpoint: srv.base_url.clone(),
                max_attempts: 2,
                ..ModelConfig::default()
            },
            Some(Arc::clone(&budget)),
        )
        .unwrap(),
    );
    let draws = Arc::new(AtomicUsize::new(0));
    let draws_fn = Arc::clone(&draws);
    p.set_random_for_test(Some(Arc::new(move || {
        let k = draws_fn.fetch_add(1, Ordering::SeqCst) % BURST;
        ((k as f64) + 0.5) / (BURST as f64)
    })));
    let log = Arc::new(AttemptLog::default());
    Models {
        planner: Some(p.clone()),
        ..Models::default()
    }
    .observe(Some(log.clone()));

    // Align to ~50ms after a whole Unix second boundary
    let now_dur = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap();
    let sub_ms = now_dur.subsec_millis() as u64;
    let wait_align = if sub_ms < 50 {
        50 - sub_ms
    } else {
        1050 - sub_ms
    };
    std::thread::sleep(Duration::from_millis(wait_align));

    let mut results = Vec::new();
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for _ in 0..BURST {
            let pr = Arc::clone(&p);
            handles.push(s.spawn(move || {
                pr.complete(
                    &CallContext::background().with_call_class(CallClass::Flush),
                    "s",
                    "p",
                )
            }));
        }
        for h in handles {
            results.push(h.join().unwrap());
        }
    });

    let mut succeeded = 0usize;
    let mut spent_err = 0usize;
    for r in results {
        match r {
            Ok(_) => succeeded += 1,
            Err(e) if e.to_string().contains("the provider's retry budget is spent") => {
                spent_err += 1;
            }
            Err(e) => panic!("unexpected error: {e}"),
        }
    }
    let total_reqs = srv.count();
    let retried = total_reqs - BURST;
    assert!(retried > 5, "retried={retried} should exceed single-second floor 5");
    assert_eq!(succeeded, retried);
    assert_eq!(spent_err, BURST - retried);
    assert_eq!(log.counts()["budget"], spent_err);
    let (h, _) = read_account_held_spent(&bpath, "deepseek");
    assert!(near(h, 0.0));
}

#[test]
fn test_attempt_timeout_background_hard_timeout_deadline_bulkhead_and_close_waits() {
    let _env = ENV_LOCK.lock();
    std::env::set_var("UNIT_AT_DS", "test-only-placeholder");
    let dir = temp_dir("at-bh-close");
    let ctx = CallContext::background();

    // 1) AttemptTimeout formats Go-style duration ("after 120ms; its request runs on") & retries;
    //    Background attempt waits its hard timeout without abandoning!
    let srv_slow = MockServer::start(|n, _| {
        if n == 1 {
            MockReply::StallBeforeHeaders { hold_ms: 350 }
        } else {
            MockReply::ok_json(DEEPSEEK_REPLY)
        }
    });
    let bpath1 = dir.join("at.db");
    let b1 = Arc::new(Budget::open(&bpath1).unwrap());
    let p_at = Arc::new(
        Provider::new(
            ModelConfig {
                kind: "deepseek".to_string(),
                model: "deepseek-flash".to_string(),
                key_env: "UNIT_AT_DS".to_string(),
                test_endpoint: srv_slow.base_url.clone(),
                timeout_seconds: 2,
                max_attempts: 1,
                ..ModelConfig::default()
            },
            Some(Arc::clone(&b1)),
        )
        .unwrap(),
    );
    p_at.set_attempt_timeout_for_test(CallClass::Interactive, Duration::from_millis(120));
    let at_err = p_at.complete(&ctx, "s", "p").unwrap_err();
    assert!(at_err.is_attempt_timeout());
    assert!(
        at_err
            .to_string()
            .contains("after 120ms; its request runs on"),
        "got: {at_err}"
    );
    p_at.close().unwrap();
    let (h1, _) = read_account_held_spent(&bpath1, "deepseek");
    assert!(near(h1, 0.0));

    // Background waits hard timeout (does not abandon at Interactive attempt_timeout!)
    let srv_bg = MockServer::start(|_, _| MockReply::KeepAliveLines {
        lines: 3,
        interval_ms: 80,
        final_body: DEEPSEEK_REPLY.as_bytes().to_vec(),
    });
    let p_bg = Provider::new(
        ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_AT_DS".to_string(),
            test_endpoint: srv_bg.base_url.clone(),
            timeout_seconds: 5,
            attempt_timeout_seconds: 1,
            ..ModelConfig::default()
        },
        None,
    )
    .unwrap();
    p_bg.set_attempt_timeout_for_test(CallClass::Interactive, Duration::from_millis(60));
    let (bg_txt, _) = p_bg
        .complete(&ctx.with_call_class(CallClass::Background), "s", "p")
        .unwrap();
    assert_eq!(bg_txt, "ok");
    assert_eq!(srv_bg.count(), 1);

    // 2) TestRespectsCallerDeadline (does not sleep past caller deadline)
    let srv_dl = MockServer::start(|_, _| MockReply::status_with_retry_after(503, "1"));
    let p_dl = Provider::new(
        ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_AT_DS".to_string(),
            test_endpoint: srv_dl.base_url.clone(),
            ..ModelConfig::default()
        },
        None,
    )
    .unwrap();
    let (dl_ctx, _dlc) = ctx.with_timeout(Duration::from_millis(800));
    let t_start = Instant::now();
    let dl_err = p_dl.complete(&dl_ctx, "s", "p").unwrap_err();
    assert!(t_start.elapsed() < Duration::from_millis(750));
    assert!(dl_err.is_model_unavailable() && dl_err.to_string().contains("503"));
    assert_eq!(srv_dl.count(), 1);

    // 3) TestBulkheadFullFailsAfterAttemptTimeout (8 Background slots occupied -> 9th Background fails BulkheadFull, while Flush succeeds!)
    let bg_gate = Arc::new((AtomicBool::new(false), tokio::sync::Notify::new()));
    let bg_gate_srv = Arc::clone(&bg_gate);
    let srv_bh = MockServer::start(move |_, req| {
        let b: Value = serde_json::from_slice(&req.body).unwrap_or_default();
        let prm = b["messages"][1]["content"].as_str().unwrap_or("");
        if prm == "occupy" {
            return MockReply::WaitGate {
                gate: Arc::clone(&bg_gate_srv),
                drop_conn: false,
                body: DEEPSEEK_REPLY.as_bytes().to_vec(),
            };
        }
        MockReply::ok_json(DEEPSEEK_REPLY)
    });
    let p_bh = Arc::new(
        Provider::new(
            ModelConfig {
                kind: "deepseek".to_string(),
                model: "deepseek-flash".to_string(),
                key_env: "UNIT_AT_DS".to_string(),
                test_endpoint: srv_bh.base_url.clone(),
                ..ModelConfig::default()
            },
            None,
        )
        .unwrap(),
    );
    p_bh.set_attempt_timeout_for_test(CallClass::Background, Duration::from_millis(120));
    let log_bh = Arc::new(AttemptLog::default());
    p_bh.set_observer(Some(log_bh.clone()));

    let mut occ = Vec::new();
    for _ in 0..BACKGROUND_CALLS {
        let pr = Arc::clone(&p_bh);
        occ.push(std::thread::spawn(move || {
            let _ = pr.complete(
                &CallContext::background().with_call_class(CallClass::Background),
                "s",
                "occupy",
            );
        }));
    }
    while srv_bh.count() < BACKGROUND_CALLS {
        std::thread::sleep(Duration::from_millis(5));
    }
    let bh_err = p_bh
        .complete(&ctx.with_call_class(CallClass::Background), "s", "ninth")
        .unwrap_err();
    assert!(bh_err.is_bulkhead_full());
    // Flush bulkhead is independent and succeeds immediately!
    let (fl_ok, _) = p_bh
        .complete(&ctx.with_call_class(CallClass::Flush), "s", "flush-ok")
        .unwrap();
    assert_eq!(fl_ok, "ok");
    bg_gate.0.store(true, Ordering::SeqCst);
    bg_gate.1.notify_waiters();
    for t in occ {
        let _ = t.join();
    }
    assert!(log_bh.counts().get(OUTCOME_BULKHEAD_FULL).copied().unwrap_or(0) >= 1);
    p_bh.close().unwrap();

    // 4) TestCloseWithinWaitsForWhatEndsInTime
    let srv_fin = MockServer::start(|_, _| MockReply::KeepAliveLines {
        lines: 2,
        interval_ms: 40,
        final_body: DEEPSEEK_REPLY.as_bytes().to_vec(),
    });
    let bpath_fin = dir.join("fin.db");
    let b_fin = Arc::new(Budget::open(&bpath_fin).unwrap());
    let p_fin = Arc::new(
        Provider::new(
            ModelConfig {
                kind: "deepseek".to_string(),
                model: "deepseek-flash".to_string(),
                key_env: "UNIT_AT_DS".to_string(),
                test_endpoint: srv_fin.base_url.clone(),
                ..ModelConfig::default()
            },
            Some(Arc::clone(&b_fin)),
        )
        .unwrap(),
    );
    let p_fin_call = Arc::clone(&p_fin);
    let call_t = std::thread::spawn(move || {
        p_fin_call
            .complete(&CallContext::background(), "s", "p")
            .unwrap()
    });
    while srv_fin.count() == 0 {
        std::thread::sleep(Duration::from_millis(2));
    }
    let (close_ctx, _cc) = ctx.with_timeout(Duration::from_secs(5));
    p_fin.close_within(&close_ctx).unwrap();
    let (fin_txt, _) = call_t.join().unwrap();
    assert_eq!(fin_txt, "ok");
    let (h_f, s_f) = read_account_held_spent(&bpath_fin, "deepseek");
    assert!(near(h_f, 0.0) && near(s_f, DEEPSEEK_REPLY_CNY));
}

#[test]
fn test_patient_throttle_and_one_dropped_http1_connection() {
    let _env = ENV_LOCK.lock();
    std::env::set_var("UNIT_PT_DS", "test-only-placeholder");
    std::env::set_var("UNIT_PT_OA", "test-only-placeholder");
    let dir = temp_dir("patient-http1");
    let ctx = CallContext::background();

    // 1) Patient throttle: 0 / invalid / past Retry-After treated as patient (succeeds even with max_attempts = 1!);
    //    caller cancel mid-wait exits promptly with "the caller gave up"; Background class uses max_attempts (3).
    for hdr in ["0", "soon", "Fri, 02 Jan 2000 00:00:00 GMT"] {
        let h_str = hdr.to_string();
        let srv = MockServer::start(move |n, _| {
            if n == 1 {
                MockReply::status_with_retry_after(429, &h_str)
            } else {
                MockReply::ok_json(DEEPSEEK_REPLY)
            }
        });
        let p = Provider::new(
            ModelConfig {
                kind: "deepseek".to_string(),
                model: "deepseek-flash".to_string(),
                key_env: "UNIT_PT_DS".to_string(),
                test_endpoint: srv.base_url.clone(),
                max_attempts: 1,
                ..ModelConfig::default()
            },
            None,
        )
        .unwrap();
        p.set_patient_scale_for_test(0.5, Duration::from_millis(10), Duration::from_secs(1));
        let (txt, _) = p.complete(&ctx, "s", "p").unwrap();
        assert_eq!(txt, "ok");
        assert_eq!(srv.count(), 2);
    }

    // Caller cancel during throttle wait ends immediately with "the caller gave up"
    let storm_srv = MockServer::start(|_, _| MockReply::status(429));
    let p_wait = Arc::new(
        Provider::new(
            ModelConfig {
                kind: "deepseek".to_string(),
                model: "deepseek-flash".to_string(),
                key_env: "UNIT_PT_DS".to_string(),
                test_endpoint: storm_srv.base_url.clone(),
                ..ModelConfig::default()
            },
            None,
        )
        .unwrap(),
    );
    p_wait.set_patient_scale_for_test(0.5, Duration::from_millis(400), Duration::from_secs(5));
    let log_w = Arc::new(AttemptLog::default());
    p_wait.set_observer(Some(log_w.clone()));
    let (w_ctx, w_cancel) = ctx.with_cancel();
    let pw_call = Arc::clone(&p_wait);
    let w_ctx_call = w_ctx.clone();
    let th = std::thread::spawn(move || pw_call.complete(&w_ctx_call, "s", "p"));
    while log_w.seen().is_empty() {
        std::thread::sleep(Duration::from_millis(2));
    }
    let cut_at = Instant::now();
    w_cancel.cancel();
    let w_err = th.join().unwrap().unwrap_err();
    assert!(cut_at.elapsed() < Duration::from_millis(200));
    assert!(w_err.is_canceled() && w_err.to_string().contains("the caller gave up"));

    // Background class is NOT patient: makes exactly 3 attempts on 429 storm
    let bg_storm = MockServer::start(|_, _| MockReply::status(429));
    let p_bg = Provider::new(
        ModelConfig {
            kind: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            key_env: "UNIT_PT_DS".to_string(),
            test_endpoint: bg_storm.base_url.clone(),
            ..ModelConfig::default()
        },
        None,
    )
    .unwrap();
    p_bg.set_patient_scale_for_test(0.5, Duration::from_millis(5), Duration::from_secs(1));
    assert!(p_bg
        .complete(&ctx.with_call_class(CallClass::Background), "s", "p")
        .is_err());
    assert_eq!(bg_storm.count(), 3);

    // 2) TestProvidersNegotiateHTTP1 & TestOneDroppedConnectionCostsOneAttempt (12 concurrent calls, 1 connection drops)
    const BURST: usize = 12;
    let burst_gate = Arc::new((AtomicBool::new(false), tokio::sync::Notify::new()));
    let burst_gate_srv = Arc::clone(&burst_gate);
    let srv_h1 = MockServer::start(move |n, req| {
        assert_eq!(req.version, "HTTP/1.1");
        if n > 1 && n <= 1 + BURST {
            if n == 1 + BURST {
                burst_gate_srv.0.store(true, Ordering::SeqCst);
                burst_gate_srv.1.notify_waiters();
            }
            return MockReply::WaitGate {
                gate: Arc::clone(&burst_gate_srv),
                drop_conn: n == 1 + BURST,
                body: DEEPSEEK_REPLY.as_bytes().to_vec(),
            };
        }
        MockReply::ok_json(DEEPSEEK_REPLY)
    });

    let bpath_h1 = dir.join("http1-burst.db");
    let b_h1 = Arc::new(Budget::open(&bpath_h1).unwrap());
    let p_h1 = Arc::new(
        Provider::new(
            ModelConfig {
                kind: "openai".to_string(),
                model: "gpt-4.1-mini".to_string(),
                base_url: format!("{}/v1", srv_h1.base_url),
                key_env: "UNIT_PT_OA".to_string(),
                ..ModelConfig::default()
            },
            Some(Arc::clone(&b_h1)),
        )
        .unwrap(),
    );
    p_h1.set_quick_retries_for_test();
    let log_h1 = Arc::new(AttemptLog::default());
    Models {
        planner: Some(p_h1.clone()),
        ..Models::default()
    }
    .observe(Some(log_h1.clone()));

    // Warm connection first
    p_h1.complete(&ctx, "s", "warm").unwrap();

    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for _ in 0..BURST {
            let pr = Arc::clone(&p_h1);
            handles.push(s.spawn(move || pr.complete(&CallContext::background(), "s", "burst")));
        }
        for h in handles {
            let (txt, _) = h.join().unwrap().unwrap();
            assert_eq!(txt, "ok");
        }
    });

    let counts = log_h1.counts();
    assert_eq!(counts.get("ok").copied().unwrap_or(0), 1 + BURST);
    assert_eq!(
        counts.get("retryable").copied().unwrap_or(0) + counts.get("failed").copied().unwrap_or(0),
        1
    );
    assert_eq!(srv_h1.count(), 2 + BURST);
    assert_eq!(p_h1.breaker_state(), BREAKER_CLOSED);
    assert_eq!(p_h1.breaker_trips(), 0);
    let (h_end, _) = read_account_held_spent(&bpath_h1, "openai");
    assert!(near(h_end, 0.0));
}
