use std::path::{Path, PathBuf};
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use horizon_api::{ConsolidationMode, Server as ApiServer, ServerConfig};
use horizon_workspace::default_data_root;
use horizon_workspace::private_files::clean_lexical;
use horizon_workspace::resolve_memory_config;
use horizon_workspace::tokens::random_bytes;

use crate::args::{AdminClientFlags, ClientFlags};
use crate::lock::{lock_data_root_for_local_write, try_lock_existing_data_root};

pub const ENV_HORIZON_URL: &str = "MNEMON_HORIZON_URL";

#[derive(Debug, Clone)]
pub struct TargetFlags<'a> {
    pub url: &'a str,
    pub url_changed: bool,
    pub local: bool,
    pub data_root: &'a str,
    pub data_root_changed: bool,
    pub memory_config: &'a str,
    pub memory_config_changed: bool,
    pub token_env_flag: &'static str,
    pub token_env_name: &'a str,
    pub user_id: &'a str,
    pub state_dir: &'a str,
}

impl<'a> TargetFlags<'a> {
    pub fn from_client(c: &'a ClientFlags) -> Self {
        Self {
            url: &c.url,
            url_changed: c.url_changed,
            local: c.local,
            data_root: &c.data_root,
            data_root_changed: c.data_root_changed,
            memory_config: &c.memory_config,
            memory_config_changed: c.memory_config_changed,
            token_env_flag: "auth-key-env",
            token_env_name: &c.auth_key_env,
            user_id: &c.user_id,
            state_dir: &c.state_dir,
        }
    }

    pub fn from_admin(a: &'a AdminClientFlags) -> Self {
        Self {
            url: &a.url,
            url_changed: a.url_changed,
            local: a.local,
            data_root: &a.data_root,
            data_root_changed: a.data_root_changed,
            memory_config: &a.memory_config,
            memory_config_changed: a.memory_config_changed,
            token_env_flag: "admin-token-env",
            token_env_name: &a.admin_token_env,
            user_id: "",
            state_dir: "",
        }
    }
}

pub fn is_loopback_url(raw_url: &str) -> bool {
    let trimmed = raw_url.trim();
    let rest = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .or_else(|| trimmed.strip_prefix("HTTP://"))
        .or_else(|| trimmed.strip_prefix("HTTPS://"))
        .unwrap_or(trimmed);
    let authority = rest.split(['/', '?']).next().unwrap_or("");
    let host = if let Some(stripped) = authority.strip_prefix('[') {
        stripped.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    host.eq_ignore_ascii_case("localhost")
        || host == "::1"
        || host == "0:0:0:0:0:0:0:1"
        || host.starts_with("127.")
}

pub fn build_http_client(base_url: &str, timeout: Duration) -> Result<reqwest::Client, String> {
    let mut builder = reqwest::Client::builder().timeout(timeout);
    if is_loopback_url(base_url) {
        builder = builder.no_proxy();
    }
    builder.build().map_err(|e| e.to_string())
}

pub fn abs_clean_path(raw: &str) -> Result<PathBuf, String> {
    let p = Path::new(raw);
    let full = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(p))
            .map_err(|e| e.to_string())?
    };
    Ok(clean_lexical(&full))
}

pub fn resolve_client_data_root(explicit: &str) -> Result<PathBuf, String> {
    let trimmed = explicit.trim();
    if !trimmed.is_empty() {
        return abs_clean_path(trimmed);
    }
    default_data_root()
}

pub async fn probe_local_serve(base_url: &str) -> bool {
    let Ok(client) = build_http_client(base_url, Duration::from_millis(80)) else {
        return false;
    };
    let target = format!("{}/health", base_url.trim_end_matches('/'));
    match tokio::time::timeout(Duration::from_millis(80), client.get(&target).send()).await {
        Ok(Ok(resp)) => resp.status() == reqwest::StatusCode::OK,
        _ => false,
    }
}

pub async fn resolve_target_mode(tf: &TargetFlags<'_>) -> Result<(bool, PathBuf, String), String> {
    let base_url = tf.url.trim().to_string();
    if tf.local && tf.url_changed {
        return Err("cannot combine --local with explicit --url".to_string());
    }

    let local_explicit = tf.local || tf.data_root_changed || tf.memory_config_changed;
    if tf.token_env_flag == "admin-token-env" {
        if local_explicit {
            let dr = resolve_client_data_root(tf.data_root)?;
            return Ok((true, dr, String::new()));
        }
        return Ok((false, PathBuf::new(), base_url));
    }

    if local_explicit {
        let dr = resolve_client_data_root(tf.data_root)?;
        return Ok((true, dr, String::new()));
    }
    if tf.url_changed {
        return Ok((false, PathBuf::new(), base_url));
    }
    if let Ok(env_url) = std::env::var(ENV_HORIZON_URL) {
        let trimmed = env_url.trim();
        if !trimmed.is_empty() {
            return Ok((false, PathBuf::new(), trimmed.to_string()));
        }
    }

    if !tf.token_env_name.is_empty() {
        if let Ok(tok) = std::env::var(tf.token_env_name) {
            if !tok.trim().is_empty() && probe_local_serve(&base_url).await {
                return Ok((false, PathBuf::new(), base_url));
            }
        }
    }
    let dr = resolve_client_data_root(tf.data_root)?;
    Ok((true, dr, String::new()))
}

pub fn effective_target_journal_url(use_local: bool, abs_data_root: &Path, base_url: &str) -> String {
    if use_local {
        format!("local://{}", clean_lexical(abs_data_root).display())
    } else {
        base_url.trim().trim_end_matches('/').to_string()
    }
}

fn random_ephemeral_hex<const N: usize>() -> String {
    let b = random_bytes::<N>();
    hex::encode(b)
}

pub fn is_read_only_local_route(method: &Method, route: &str) -> bool {
    if method == Method::GET {
        return true;
    }
    if method != Method::POST {
        return false;
    }
    let path_only = route.split('?').next().unwrap_or(route);
    matches!(path_only, "/v1/operations/get" | "/v1/resolve")
}

pub async fn execute_in_process_horizon(
    tf: &TargetFlags<'_>,
    abs_data_root: &Path,
    method: Method,
    route: &str,
    body_bytes: Option<Vec<u8>>,
) -> Result<Vec<u8>, String> {
    let read_only = is_read_only_local_route(&method, route);
    let mut disable_recovery = true;

    let held_lock = if read_only {
        let maybe_lock = try_lock_existing_data_root(abs_data_root);
        if maybe_lock.is_some() {
            disable_recovery = false;
        }
        maybe_lock
    } else {
        let l = lock_data_root_for_local_write(
            abs_data_root,
            Duration::from_secs(2),
            Duration::from_millis(25),
        )
        .await?;
        disable_recovery = false;
        Some(l)
    };

    let mem_cfg = resolve_memory_config(
        tf.memory_config,
        &abs_data_root.to_string_lossy(),
        true,
    )?;

    let ephemeral_auth = format!("inproc-auth-{}", random_ephemeral_hex::<20>());
    let ephemeral_admin = if route.starts_with("/v1/admin") {
        format!("inproc-admin-{}", random_ephemeral_hex::<24>())
    } else {
        String::new()
    };

    let srv = ApiServer::new(ServerConfig {
        data_root: abs_data_root.to_path_buf(),
        memory_config: mem_cfg,
        auth_key: ephemeral_auth.clone(),
        admin_token: ephemeral_admin.clone(),
        consolidation: ConsolidationMode::Off,
        max_open_stores: 4,
        search_timeout: Duration::from_secs(10 * 60),
        silent_logs: true,
        runtime_mode: "full".to_string(),
        disable_recovery,
        disable_store_runtime: true,
        ..ServerConfig::default()
    })?;

    let mut bearer = ephemeral_auth;
    if !ephemeral_admin.is_empty() {
        bearer = ephemeral_admin;
    } else if !tf.token_env_name.is_empty() {
        if let Ok(env_tok) = std::env::var(tf.token_env_name) {
            let trimmed = env_tok.trim();
            if trimmed.starts_with("hz_u1_") {
                bearer = trimmed.to_string();
            }
        }
    }

    let has_body = body_bytes.is_some();
    let req_body = match body_bytes {
        Some(raw) => Body::from(raw),
        None => Body::empty(),
    };
    let mut builder = Request::builder()
        .method(method)
        .uri(route)
        .header(header::AUTHORIZATION, format!("Bearer {bearer}"));
    if has_body {
        builder = builder.header(header::CONTENT_TYPE, "application/json");
    }

    let req_res = builder.body(req_body).map_err(|e| e.to_string());
    let out_res = match req_res {
        Ok(req) => {
            match tokio::time::timeout(Duration::from_secs(10 * 60), srv.dispatch(req)).await {
                Ok(resp) => {
                    let status = resp.status();
                    match axum::body::to_bytes(resp.into_body(), 16 << 20).await {
                        Ok(bytes) => {
                            if status >= StatusCode::BAD_REQUEST {
                                Err(format!(
                                    "HTTP {}: {}",
                                    status.as_u16(),
                                    String::from_utf8_lossy(&bytes).trim()
                                ))
                            } else {
                                Ok(bytes.to_vec())
                            }
                        }
                        Err(e) => Err(e.to_string()),
                    }
                }
                Err(_) => Err("in-process request timed out".to_string()),
            }
        }
        Err(e) => Err(e),
    };

    let _ = srv.close_within(Some(Duration::from_secs(5))).await;
    drop(srv);
    drop(held_lock);

    out_res
}
