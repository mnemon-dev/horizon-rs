use std::fs;
use std::io::{Read, Write};
use std::time::Duration;

use axum::http::Method;
use serde_json::{json, Map as JsonMap, Value as JsonValue};

use crate::args::{
    AdminClientFlags, AdminTokenIssueArgs, AdminTokenRevokeArgs, ClientFlags, ConsolidateArgs,
    OpGetArgs, OpLastArgs, ResolveArgs, SearchArgs, WriteArgs,
};
use crate::local_exec::{
    build_http_client, effective_target_journal_url, execute_in_process_horizon,
    resolve_target_mode, TargetFlags,
};
use crate::localstate::{
    append_journal_entry, compute_payload_digest, find_last_journal_entry, new_client_op_id,
    resolve_state_dir, route_operation_meta, LocalJournalEntry,
};

fn resolve_payload_user_id(explicit_user_id: &str, payload: &JsonMap<String, JsonValue>) -> String {
    if let Some(u) = payload.get("userId").and_then(|v| v.as_str()) {
        let trimmed = u.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    explicit_user_id.trim().to_string()
}

pub fn attach_user_id(client: &ClientFlags, body: &mut JsonMap<String, JsonValue>) {
    let mut uid = client.user_id.trim().to_string();
    if uid.is_empty() {
        if let Ok(env_uid) = std::env::var("MNEMON_HORIZON_USER_ID") {
            uid = env_uid.trim().to_string();
        }
    }
    if uid.is_empty() {
        let has_user_tok = if client.auth_key_env.is_empty() {
            false
        } else {
            std::env::var(&client.auth_key_env)
                .ok()
                .map(|v| v.trim().starts_with("hz_u1_"))
                .unwrap_or(false)
        };
        if !has_user_tok {
            uid = "local".to_string();
        }
    }
    if !uid.is_empty() {
        body.insert("userId".to_string(), JsonValue::String(uid));
    }
}

fn read_input_text(stdin: &mut (dyn Read + Send), file_flag: &str) -> Result<String, String> {
    if file_flag == "-" {
        let mut buf = Vec::new();
        stdin
            .take(4 << 20)
            .read_to_end(&mut buf)
            .map_err(|e| e.to_string())?;
        return String::from_utf8(buf).map_err(|e| e.to_string());
    }
    fs::read_to_string(file_flag).map_err(|e| e.to_string())
}

fn url_encode_component(input: &str, encode_plus_for_space: bool) -> String {
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        let unreserved = b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~');
        if unreserved {
            out.push(b as char);
        } else if encode_plus_for_space && b == b' ' {
            out.push('+');
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

pub fn url_path_escape(input: &str) -> String {
    url_encode_component(input, false)
}

pub fn url_query_escape(input: &str) -> String {
    url_encode_component(input, true)
}

pub async fn call_horizon_raw(
    tf: &TargetFlags<'_>,
    method: Method,
    route: &str,
    mut payload: Option<JsonMap<String, JsonValue>>,
) -> Result<Vec<u8>, String> {
    let (use_local, abs_data_root, base_url) = resolve_target_mode(tf).await?;
    let target_journal_url = effective_target_journal_url(use_local, &abs_data_root, &base_url);

    let token = if tf.token_env_name.is_empty() {
        String::new()
    } else {
        std::env::var(tf.token_env_name).unwrap_or_default()
    };

    if let Some(ref mut map) = payload {
        if matches!(method, Method::POST | Method::PUT | Method::DELETE) {
            let (action, target, supports_op_id) = route_operation_meta(route, map);
            if supports_op_id {
                let op_id = match map
                    .get("opId")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    Some(existing) => existing.to_string(),
                    None => {
                        let generated = new_client_op_id(action);
                        map.insert("opId".to_string(), JsonValue::String(generated.clone()));
                        generated
                    }
                };
                let state_dir = resolve_state_dir(tf.state_dir)?;
                append_journal_entry(
                    &state_dir,
                    LocalJournalEntry {
                        op_id,
                        server_url: target_journal_url,
                        user_id: resolve_payload_user_id(tf.user_id, map),
                        action: action.to_string(),
                        target,
                        request_digest: compute_payload_digest(map),
                        created_at: String::new(),
                    },
                )
                .map_err(|e| format!("persist pre-flight op journal: {e}"))?;
            }
        }
    }

    let body_bytes = match payload {
        Some(ref map) => Some(serde_json::to_vec(map).map_err(|e| e.to_string())?),
        None => None,
    };

    if use_local {
        return execute_in_process_horizon(tf, &abs_data_root, method, route, body_bytes).await;
    }

    let client = build_http_client(&base_url, Duration::from_secs(120))?;
    let full_url = format!("{}{}", base_url.trim_end_matches('/'), route);
    let req_method = reqwest::Method::from_bytes(method.as_str().as_bytes())
        .map_err(|e| e.to_string())?;
    let mut req = client.request(req_method, &full_url);
    if let Some(raw) = body_bytes {
        req = req
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(raw);
    }
    if !token.is_empty() {
        req = req.header(reqwest::header::AUTHORIZATION, format!("Bearer {token}"));
    }

    let mut resp = req.send().await.map_err(|e| e.to_string())?;
    let status = resp.status();
    let mut resp_body = Vec::new();
    while let Some(chunk) = resp.chunk().await.map_err(|e| e.to_string())? {
        let remaining = (4usize << 20).saturating_sub(resp_body.len());
        if remaining == 0 {
            break;
        }
        let take_len = chunk.len().min(remaining);
        resp_body.extend_from_slice(&chunk[..take_len]);
    }
    if status.as_u16() >= 400 {
        return Err(format!(
            "HTTP {}: {}",
            status.as_u16(),
            String::from_utf8_lossy(&resp_body).trim()
        ));
    }
    Ok(resp_body)
}

pub async fn call_horizon_json(
    tf: &TargetFlags<'_>,
    method: Method,
    route: &str,
    payload: Option<JsonMap<String, JsonValue>>,
    stdout: &mut (dyn Write + Send),
) -> Result<(), String> {
    let resp_body = call_horizon_raw(tf, method, route, payload).await?;
    writeln!(stdout, "{}", String::from_utf8_lossy(&resp_body).trim())
        .map_err(|e| e.to_string())
}

pub async fn run_write(
    args: &WriteArgs,
    stdin: &mut (dyn Read + Send),
    stdout: &mut (dyn Write + Send),
) -> Result<(), String> {
    let mut body = JsonMap::new();
    attach_user_id(&args.client, &mut body);
    if !args.source.is_empty() {
        body.insert("sourceId".into(), JsonValue::String(args.source.clone()));
    }
    if !args.op_id.is_empty() {
        body.insert("opId".into(), JsonValue::String(args.op_id.clone()));
    }
    let tf = TargetFlags::from_client(&args.client);
    if !args.jsonl.is_empty() {
        let raw = read_input_text(stdin, &args.jsonl)?;
        body.insert("jsonl".into(), JsonValue::String(raw));
        return call_horizon_json(&tf, Method::POST, "/v1/write", Some(body), stdout).await;
    }

    let mut content = args.positionals.join(" ").trim().to_string();
    if !args.file.is_empty() {
        content = read_input_text(stdin, &args.file)?;
    }
    if content.trim().is_empty() {
        return Err("write requires text argument, --file, or --jsonl".to_string());
    }
    body.insert("content".into(), JsonValue::String(content));
    if !args.id.is_empty() {
        body.insert("id".into(), JsonValue::String(args.id.clone()));
    }
    if !args.role.is_empty() {
        body.insert("role".into(), JsonValue::String(args.role.clone()));
    }
    if !args.title.is_empty() {
        body.insert("title".into(), JsonValue::String(args.title.clone()));
    }
    if !args.locator.is_empty() {
        body.insert("locator".into(), JsonValue::String(args.locator.clone()));
    }
    if !args.content_hash.is_empty() {
        body.insert(
            "contentHash".into(),
            JsonValue::String(args.content_hash.clone()),
        );
    }
    if !args.event_at.is_empty() {
        body.insert("eventAt".into(), JsonValue::String(args.event_at.clone()));
    }
    call_horizon_json(&tf, Method::POST, "/v1/write", Some(body), stdout).await
}

pub async fn run_consolidate(
    args: &ConsolidateArgs,
    stdout: &mut (dyn Write + Send),
) -> Result<(), String> {
    let mut body = JsonMap::new();
    attach_user_id(&args.client, &mut body);
    if !args.source.is_empty() {
        body.insert("sourceId".into(), JsonValue::String(args.source.clone()));
    }
    if !args.sources.is_empty() {
        body.insert("sourceIds".into(), json!(args.sources));
    }
    if !args.op_id.is_empty() {
        body.insert("opId".into(), JsonValue::String(args.op_id.clone()));
    }
    let tf = TargetFlags::from_client(&args.client);
    call_horizon_json(&tf, Method::POST, "/v1/consolidate", Some(body), stdout).await
}

pub async fn run_search(
    args: &SearchArgs,
    stdout: &mut (dyn Write + Send),
) -> Result<(), String> {
    let mut query = args.query.trim().to_string();
    if query.is_empty() {
        query = args.positionals.join(" ").trim().to_string();
    }
    if query.is_empty() {
        return Err("search requires a query argument or --query".to_string());
    }
    let mut body = JsonMap::new();
    body.insert("query".into(), JsonValue::String(query));
    attach_user_id(&args.client, &mut body);
    if !args.sources.is_empty() {
        body.insert("sourceIds".into(), json!(args.sources));
    }
    if !args.recent.is_empty() {
        body.insert("recent".into(), json!(args.recent));
    }
    if args.top_k > 0 {
        body.insert("topK".into(), json!(args.top_k));
    }
    if args.max_characters > 0 {
        body.insert("maxCharacters".into(), json!(args.max_characters));
    }
    if !args.op_id.is_empty() {
        body.insert("opId".into(), JsonValue::String(args.op_id.clone()));
    }
    let tf = TargetFlags::from_client(&args.client);
    call_horizon_json(&tf, Method::POST, "/v1/search", Some(body), stdout).await
}

pub async fn run_resolve(
    args: &ResolveArgs,
    stdout: &mut (dyn Write + Send),
) -> Result<(), String> {
    let mut body = JsonMap::new();
    body.insert("chunkIds".into(), json!(args.chunk_ids));
    body.insert("expandContext".into(), json!(args.expand_context));
    attach_user_id(&args.client, &mut body);
    if args.neighbors > 0 {
        body.insert("neighborChunks".into(), json!(args.neighbors));
    }
    if args.max_chars > 0 {
        body.insert("maxExpandChars".into(), json!(args.max_chars));
    }
    let tf = TargetFlags::from_client(&args.client);
    call_horizon_json(&tf, Method::POST, "/v1/resolve", Some(body), stdout).await
}

async fn query_remote_op(
    client: &ClientFlags,
    op_id: &str,
    include_result: bool,
) -> Result<Vec<u8>, String> {
    let mut user_map = JsonMap::new();
    attach_user_id(client, &mut user_map);
    let mut params: Vec<String> = Vec::new();
    if include_result {
        params.push("includeResult=true".to_string());
    }
    if let Some(u) = user_map.get("userId").and_then(|v| v.as_str()) {
        if !u.is_empty() {
            params.push(format!("userId={}", url_query_escape(u)));
        }
    }
    let mut route = format!("/v1/operations/{}", url_path_escape(op_id));
    if !params.is_empty() {
        route.push('?');
        route.push_str(&params.join("&"));
    }
    let tf = TargetFlags::from_client(client);
    call_horizon_raw(&tf, Method::GET, &route, None).await
}

pub async fn run_op_get(
    args: &OpGetArgs,
    stdout: &mut (dyn Write + Send),
) -> Result<(), String> {
    let raw = query_remote_op(&args.client, args.op_id.trim(), args.include_result).await?;
    writeln!(stdout, "{}", String::from_utf8_lossy(&raw).trim()).map_err(|e| e.to_string())
}

pub async fn run_op_last(
    args: &OpLastArgs,
    stdout: &mut (dyn Write + Send),
) -> Result<(), String> {
    let state_dir = resolve_state_dir(&args.client.state_dir)?;
    let uid = args.client.user_id.trim();
    let tf = TargetFlags::from_client(&args.client);
    let (use_local, abs_dr, b_url) = resolve_target_mode(&tf).await?;
    let journal_url = effective_target_journal_url(use_local, &abs_dr, &b_url);
    let entry = find_last_journal_entry(&state_dir, &journal_url, uid, &args.action, &args.target)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "no matching entry found in local ops journal".to_string())?;
    if args.local_only {
        let out = serde_json::to_string(&json!({
            "opId": entry.op_id,
            "journal": entry,
        }))
        .map_err(|e| e.to_string())?;
        return writeln!(stdout, "{out}").map_err(|e| e.to_string());
    }
    let raw = query_remote_op(&args.client, &entry.op_id, args.include_result).await?;
    writeln!(stdout, "{}", String::from_utf8_lossy(&raw).trim()).map_err(|e| e.to_string())
}

pub async fn run_admin_token_issue(
    args: &AdminTokenIssueArgs,
    stdout: &mut (dyn Write + Send),
) -> Result<(), String> {
    if args.user_id.trim().is_empty() {
        return Err("--user-id is required".to_string());
    }
    let mut body = JsonMap::new();
    body.insert("userId".into(), JsonValue::String(args.user_id.clone()));
    if !args.label.is_empty() {
        body.insert("label".into(), JsonValue::String(args.label.clone()));
    }
    if !args.scopes.is_empty() {
        body.insert("scopes".into(), json!(args.scopes));
    }
    let tf = TargetFlags::from_admin(&args.admin);
    call_horizon_json(&tf, Method::POST, "/v1/admin/tokens", Some(body), stdout).await
}

pub async fn run_admin_token_list(
    admin: &AdminClientFlags,
    stdout: &mut (dyn Write + Send),
) -> Result<(), String> {
    let tf = TargetFlags::from_admin(admin);
    call_horizon_json(&tf, Method::GET, "/v1/admin/tokens", None, stdout).await
}

pub async fn run_admin_token_revoke(
    args: &AdminTokenRevokeArgs,
    stdout: &mut (dyn Write + Send),
) -> Result<(), String> {
    if args.token_id.trim().is_empty() {
        return Err("token-id is required".to_string());
    }
    let route = format!(
        "/v1/admin/tokens?tokenId={}",
        url_query_escape(&args.token_id)
    );
    let tf = TargetFlags::from_admin(&args.admin);
    call_horizon_json(&tf, Method::DELETE, &route, None, stdout).await
}

pub async fn run_admin_status(
    admin: &AdminClientFlags,
    stdout: &mut (dyn Write + Send),
) -> Result<(), String> {
    let tf = TargetFlags::from_admin(admin);
    call_horizon_json(&tf, Method::GET, "/v1/admin/status", None, stdout).await
}
