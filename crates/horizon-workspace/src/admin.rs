use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::Request;
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::{from_fn, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use chrono::{DateTime, Utc};
use horizon_llm::{
    BudgetAccount, CallContext, KeyStatus, BREAKER_CLOSED, BREAKER_HALF_OPEN, BREAKER_OPEN,
};
use horizon_store::{
    migrate_storage as store_migrate_storage, verify_storage as store_verify_storage,
    StorageReport, StoreResult,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as JsonValue};

use crate::error::{write_error, write_json};
use crate::logfiles::export_range;
use crate::logs::{parse_line_query, LineQuery, LogLevel, EVENTS_KEPT};
use crate::metrics::{ScrapedBudget, ScrapedState, BATCH_DROPPED};
use crate::operations::read_strict_body;
use crate::private_files::decode_strict;
use crate::scheduler::{short_key, SchedulerStatus};
use crate::server::{ConsolidationMode, Server};
use crate::stores::{
    format_rfc3339_sec, parse_strict_query, stores_after, stores_query, ScanError, StoreEntry,
    StoreScan, StoresPage, DEFAULT_STORES_PAGE,
};
use crate::tokens::{constant_time_eq_32, has_restricted_user_token, sha256_bytes};

pub const MIN_FREE_DISK: u64 = 1 << 30;
pub const READY_BUDGET_CEILING: f64 = 0.95;
pub const ADMIN_READ_WAIT: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdminStatus {
    #[serde(rename = "startedAt")]
    pub started_at: DateTime<Utc>,
    #[serde(rename = "adds")]
    pub adds: i64,
    #[serde(rename = "searches")]
    pub searches: i64,
    #[serde(rename = "degraded")]
    pub degraded: i64,
    #[serde(rename = "partial")]
    pub partial: i64,
    #[serde(rename = "dropped")]
    pub dropped: i64,
    #[serde(rename = "linkFallbacks")]
    pub link_fallbacks: i64,
    #[serde(rename = "addOutran")]
    pub add_outran: i64,
    #[serde(rename = "partialLast10m")]
    pub partial_last_10m: i64,
    #[serde(rename = "searchesLast10m")]
    pub searches_last_10m: i64,
    #[serde(rename = "queue")]
    pub queue: SchedulerStatus,
    #[serde(rename = "lagBound")]
    pub lag_bound: i64,
    #[serde(rename = "breakers")]
    pub breakers: BTreeMap<String, String>,
    #[serde(rename = "breakerTrips")]
    pub breaker_trips: BTreeMap<String, i64>,
    #[serde(rename = "rejectedByKind")]
    pub rejected_by_kind: BTreeMap<String, i64>,
    #[serde(rename = "budgets")]
    pub budgets: Vec<BudgetAccount>,
    #[serde(rename = "openStores")]
    pub open_stores: usize,
    #[serde(rename = "version")]
    pub version: String,
    #[serde(rename = "providerKeys")]
    pub provider_keys: BTreeMap<String, KeyStatus>,
    #[serde(rename = "messages")]
    pub messages: BTreeMap<String, i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Readiness {
    #[serde(rename = "ready")]
    pub ready: bool,
    #[serde(rename = "mode", default, skip_serializing_if = "String::is_empty")]
    pub mode: String,
    #[serde(rename = "reasons", default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<String>,
}

pub fn verify_storage(data_dir: impl AsRef<Path>) -> StoreResult<StorageReport> {
    store_verify_storage(data_dir)
}

pub fn migrate_storage(data_dir: impl AsRef<Path>) -> StoreResult<StorageReport> {
    store_migrate_storage(data_dir)
}

fn worse_breaker(a: &str, b: &str) -> String {
    let rank = |s: &str| match s {
        BREAKER_OPEN => 3,
        BREAKER_HALF_OPEN => 2,
        BREAKER_CLOSED => 1,
        _ => 0,
    };
    if rank(b) > rank(a) {
        b.to_string()
    } else {
        a.to_string()
    }
}

fn breaker_reasons(states: &BTreeMap<String, String>) -> Vec<String> {
    let mut reasons = Vec::new();
    for (kind, state) in states {
        if state == BREAKER_OPEN {
            reasons.push(format!("breaker open: {kind}"));
        }
    }
    reasons
}

fn probe_writable(dir: &Path) -> Result<(), String> {
    let tmp_name = format!(".ready-{}", uuid::Uuid::new_v4());
    let path = dir.join(tmp_name);
    let mut f = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&path)
        .map_err(|e| e.to_string())?;
    let write_res = f.flush();
    drop(f);
    let rm_res = fs::remove_file(&path);
    write_res.map_err(|e| e.to_string())?;
    rm_res.map_err(|e| e.to_string())
}

fn over_budget(accounts: &[BudgetAccount]) -> Vec<String> {
    let mut reasons = Vec::new();
    for acc in accounts {
        let cap = acc.cap;
        if cap <= 0.0 || acc.unlimited {
            continue;
        }
        let used = (acc.spent + acc.held) / cap;
        if used > READY_BUDGET_CEILING {
            reasons.push(format!(
                "budget {} is at {:.1}% of its cap",
                acc.kind,
                100.0 * used
            ));
        }
    }
    reasons
}

pub fn bearer_authorized(headers: &HeaderMap, expected_digest: &[u8; 32]) -> bool {
    let Some(raw) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    else {
        return false;
    };
    let Some((scheme, token)) = raw.trim().split_once(' ') else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("Bearer") {
        return false;
    }
    let digest = sha256_bytes(token.trim().as_bytes());
    constant_time_eq_32(&digest, expected_digest)
}

pub fn reject_restricted_user_token(headers: &HeaderMap) -> Option<Response> {
    if !has_restricted_user_token(headers) {
        return None;
    }
    Some(write_json(
        StatusCode::FORBIDDEN,
        &json!({
            "code": "forbidden",
            "error": "Restricted user token cannot access admin endpoints",
        }),
    ))
}

fn with_no_store(mut resp: Response) -> Response {
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        header::HeaderValue::from_static("no-store"),
    );
    resp
}

impl Server {
    pub fn build_admin_router(self: &Arc<Self>) -> Router {
        let mut r = Router::new()
            .route(
                "/metrics",
                get({
                    let s = Arc::clone(self);
                    move || async move { s.serve_metrics().await }
                }),
            )
            .route(
                "/ready",
                get({
                    let s = Arc::clone(self);
                    move || async move { s.serve_ready().await }
                }),
            )
            .route(
                "/v1/admin/status",
                get({
                    let s = Arc::clone(self);
                    move || async move { s.serve_status().await }
                }),
            )
            .route(
                "/v1/admin/stores",
                get({
                    let s = Arc::clone(self);
                    move |req: Request| async move { s.serve_stores(req).await }
                }),
            )
            .route(
                "/v1/admin/events",
                get({
                    let s = Arc::clone(self);
                    move |req: Request| async move { s.serve_admin_events(req) }
                }),
            )
            .route(
                "/v1/admin/logs",
                get({
                    let s = Arc::clone(self);
                    move |req: Request| async move { s.serve_logs(req) }
                }),
            )
            .route(
                "/v1/admin/logs/export",
                get({
                    let s = Arc::clone(self);
                    move |req: Request| async move { s.serve_log_export(req) }
                }),
            )
            .route(
                "/v1/admin/tokens",
                post({
                    let s = Arc::clone(self);
                    move |req: Request| async move { s.issue_user_token_http(req).await }
                })
                .get({
                    let s = Arc::clone(self);
                    move || async move { s.list_user_tokens_http() }
                })
                .delete({
                    let s = Arc::clone(self);
                    move |req: Request| async move { s.revoke_user_token_http(req).await }
                }),
            );

        r = self.register_view_routes(r, "/v1/admin/views", true);
        r = self.register_source_routes(r, "/v1/admin/sources", true);
        r = self.register_operation_routes(r, "/v1/admin/operations", true);
        r = r.fallback(|| async { write_error(StatusCode::NOT_FOUND, "not found") });

        let srv = Arc::clone(self);
        r.layer(from_fn(move |req: Request, next: Next| {
            let s = Arc::clone(&srv);
            async move {
                if let Some(resp) = reject_restricted_user_token(req.headers()) {
                    s.metrics
                        .admin_auth_failures
                        .fetch_add(1, Ordering::Relaxed);
                    return resp;
                }
                if let Some(ref admin_key) = s.admin_key {
                    if !bearer_authorized(req.headers(), admin_key) {
                        s.metrics
                            .admin_auth_failures
                            .fetch_add(1, Ordering::Relaxed);
                        let mut resp = write_error(
                            StatusCode::UNAUTHORIZED,
                            "missing or invalid admin token",
                        );
                        resp.headers_mut().insert(
                            header::WWW_AUTHENTICATE,
                            header::HeaderValue::from_static("Bearer realm=\"mnemon-admin\""),
                        );
                        return resp;
                    }
                }
                next.run(req).await
            }
        }))
    }

    pub fn accounts(&self, ctx: &CallContext) -> Result<Vec<BudgetAccount>, String> {
        let Some(ref budget) = self.budget else {
            return Ok(Vec::new());
        };
        budget.accounts(ctx).map_err(|e| e.to_string())
    }

    pub fn consolidation_lag_bound(&self) -> i64 {
        if self.mode != ConsolidationMode::Background {
            0
        } else {
            self.lag_bound
        }
    }

    pub fn queue_status(&self) -> SchedulerStatus {
        self.sched
            .as_ref()
            .map(|s| s.status())
            .unwrap_or_default()
    }

    pub fn breaker_states(&self) -> BTreeMap<String, String> {
        let mut states: BTreeMap<String, String> = BTreeMap::new();
        for b in self.models.breakers() {
            let cur = states.get(&b.kind).map(|s| s.as_str()).unwrap_or("");
            states.insert(b.kind, worse_breaker(cur, &b.state));
        }
        states
    }

    pub fn storage_reasons(&self) -> Vec<String> {
        let mut reasons = Vec::new();
        if let Err(e) = probe_writable(&self.config.data_root) {
            reasons.push(format!("data root is not writable: {e}"));
        }
        match (self.free_disk)(&self.config.data_root) {
            Err(e) => reasons.push(format!("free disk unreadable: {e}")),
            Ok(free) if free < MIN_FREE_DISK => reasons.push(format!(
                "free disk {} MiB is below {} GiB",
                free >> 20,
                MIN_FREE_DISK >> 30
            )),
            Ok(_) => {}
        }
        reasons
    }

    pub fn not_ready_reasons(&self, ctx: &CallContext) -> Vec<String> {
        let mut reasons = self.storage_reasons();
        reasons.extend(breaker_reasons(&self.breaker_states()));
        match self.accounts(ctx) {
            Ok(accounts) => reasons.extend(over_budget(&accounts)),
            Err(e) => reasons.push(format!("budget unreadable: {e}")),
        }
        reasons
    }

    pub fn status(&self, ctx: &CallContext) -> AdminStatus {
        let m = &self.metrics;
        let (searches_10m, partial_10m) = m.recent.totals();
        let accounts = self.accounts(ctx).unwrap_or_default();
        let trips: BTreeMap<String, i64> = self.models.breaker_trips().into_iter().collect();
        let rejections: BTreeMap<String, i64> = self.models.rejections().into_iter().collect();
        let provider_keys: BTreeMap<String, KeyStatus> =
            self.keys.status().into_iter().collect();
        AdminStatus {
            started_at: self.started,
            adds: m.adds.load(Ordering::Relaxed),
            searches: m.searches.load(Ordering::Relaxed),
            degraded: m.degraded.load(Ordering::Relaxed),
            partial: m.partial.load(Ordering::Relaxed),
            dropped: m.batches[BATCH_DROPPED].load(Ordering::Relaxed),
            link_fallbacks: m.link_fallbacks.load(Ordering::Relaxed),
            add_outran: m.add_outran.load(Ordering::Relaxed),
            partial_last_10m: partial_10m,
            searches_last_10m: searches_10m,
            queue: self.queue_status(),
            lag_bound: self.consolidation_lag_bound(),
            breakers: self.breaker_states(),
            breaker_trips: trips,
            rejected_by_kind: rejections,
            budgets: accounts,
            open_stores: self.users.open_count(),
            version: self.config.version.clone(),
            provider_keys,
            messages: m.messages.snapshot(),
        }
    }

    pub async fn serve_ready(self: &Arc<Self>) -> Response {
        let me = Arc::clone(self);
        let resp = tokio::task::spawn_blocking(move || {
            let (ctx, _cancel) = CallContext::background().with_timeout(ADMIN_READ_WAIT);
            let reasons = me.not_ready_reasons(&ctx);
            if reasons.is_empty() {
                write_json(
                    StatusCode::OK,
                    &Readiness {
                        ready: true,
                        mode: me.runtime_mode.clone(),
                        reasons: Vec::new(),
                    },
                )
            } else {
                write_json(
                    StatusCode::SERVICE_UNAVAILABLE,
                    &Readiness {
                        ready: false,
                        mode: me.runtime_mode.clone(),
                        reasons,
                    },
                )
            }
        })
        .await
        .unwrap_or_else(|_| write_error(StatusCode::SERVICE_UNAVAILABLE, "readiness check failed"));
        with_no_store(resp)
    }

    pub async fn serve_status(self: &Arc<Self>) -> Response {
        let me = Arc::clone(self);
        let resp = tokio::task::spawn_blocking(move || {
            let (ctx, _cancel) = CallContext::background().with_timeout(ADMIN_READ_WAIT);
            write_json(StatusCode::OK, &me.status(&ctx))
        })
        .await
        .unwrap_or_else(|_| write_error(StatusCode::INTERNAL_SERVER_ERROR, "status failed"));
        with_no_store(resp)
    }

    pub async fn serve_metrics(self: &Arc<Self>) -> Response {
        let stores_scan = self
            .stores
            .scan(&self.base_cancel)
            .await
            .ok()
            .map(|sc| (sc.stores.len(), sc.bytes));
        let me = Arc::clone(self);
        let body = tokio::task::spawn_blocking(move || {
            let (ctx, _cancel) = CallContext::background().with_timeout(ADMIN_READ_WAIT);
            let breakers: BTreeMap<String, bool> = me
                .breaker_states()
                .into_iter()
                .map(|(k, st)| (k, st == BREAKER_OPEN))
                .collect();
            let budgets: Vec<ScrapedBudget> = me
                .accounts(&ctx)
                .unwrap_or_default()
                .into_iter()
                .map(|b| ScrapedBudget {
                    kind: b.kind,
                    spent: b.spent,
                    held: b.held,
                    cap: b.cap,
                })
                .collect();
            let state = ScrapedState {
                queue: me.queue_status(),
                lag_bound: me.consolidation_lag_bound(),
                open_stores: me.users.open_count(),
                breakers,
                budgets,
                stores_scan,
            };
            me.metrics.render_prometheus(&state)
        })
        .await
        .unwrap_or_default();

        (
            StatusCode::OK,
            [(
                header::CONTENT_TYPE,
                "text/plain; version=0.0.4; charset=utf-8",
            )],
            body,
        )
            .into_response()
    }

    fn page_of(&self, scan: &StoreScan, limit: usize, after: &str) -> StoresPage {
        let (slice, next) = stores_after(&scan.stores, after, limit);
        let mut entries = Vec::with_capacity(slice.len());
        for store in slice {
            let (consolidation, failures) = self
                .sched
                .as_ref()
                .map(|s| {
                    let (st, f) = s.state_of(&store.key);
                    (st.to_string(), f)
                })
                .unwrap_or_else(|| (String::new(), 0));
            let backlog = self.sched.as_ref().and_then(|s| s.backlog(&store.key));
            entries.push(StoreEntry {
                store: short_key(&store.key).to_string(),
                bytes: store.bytes,
                modified: format_rfc3339_sec(store.modified),
                open: self.users.is_open(&store.key),
                backlog,
                consolidation,
                failures,
            });
        }
        StoresPage {
            total: scan.stores.len(),
            bytes: scan.bytes,
            scanned_at: format_rfc3339_sec(scan.at),
            stores: entries,
            next,
        }
    }

    pub async fn serve_stores(self: &Arc<Self>, req: Request) -> Response {
        let query = match parse_strict_query(req.uri().query().unwrap_or("")) {
            Ok(q) => q,
            Err(msg) => return write_error(StatusCode::BAD_REQUEST, msg),
        };
        let (limit, after) = match stores_query(&query, DEFAULT_STORES_PAGE) {
            Ok(pair) => pair,
            Err(msg) => return write_error(StatusCode::BAD_REQUEST, msg),
        };
        let scan = match self.stores.scan(&self.base_cancel).await {
            Ok(sc) => sc,
            Err(ScanError::ContextEnded) => {
                return write_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "the store scan is temporarily unavailable; retry",
                )
            }
            Err(ScanError::Io(msg))
                if msg.contains("too many open files")
                    || msg.contains("SQLITE_BUSY")
                    || msg.contains("database is locked") =>
            {
                return write_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "the store scan is temporarily unavailable; retry",
                )
            }
            Err(_) => {
                return write_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "the store scan failed",
                )
            }
        };
        let page = self.page_of(&scan, limit, &after);
        with_no_store(write_json(StatusCode::OK, &page))
    }

    pub fn serve_logs(&self, req: Request) -> Response {
        let query_map = parse_strict_query(req.uri().query().unwrap_or("")).unwrap_or_default();
        let q = match parse_line_query(&query_map) {
            Ok(q) => q,
            Err(problem) => return write_error(StatusCode::BAD_REQUEST, problem),
        };
        let (lines, size, total) = self.lines.kept(q.level);
        let (found, more, skipped) = q.find(&lines);
        let mut body = serde_json::Map::new();
        body.insert("lines".to_string(), json!(found));
        body.insert("more".to_string(), JsonValue::Bool(more));
        body.insert("skipped".to_string(), json!(skipped));
        body.insert("kept".to_string(), json!(size));
        body.insert("total".to_string(), json!(total));
        if let Some(oldest) = lines.last() {
            body.insert("since".to_string(), json!(oldest.time));
        }
        if let Some(ref lf) = self.log_files {
            if let Some(archive) = lf.summary() {
                body.insert("archive".to_string(), json!(archive));
            }
        }
        with_no_store(write_json(StatusCode::OK, &JsonValue::Object(body)))
    }

    pub fn serve_admin_events(&self, req: Request) -> Response {
        let query_map = parse_strict_query(req.uri().query().unwrap_or("")).unwrap_or_default();
        let mut q = LineQuery {
            level: LogLevel::Warn,
            terms: Vec::new(),
            min_ms: 0,
            before: 0,
            after: 0,
            limit: 100,
        };
        match query_map.get("level").map(|s| s.as_str()).unwrap_or("") {
            "" | "warn" => {}
            "error" => q.level = LogLevel::Error,
            _ => return write_error(StatusCode::BAD_REQUEST, "level must be warn or error"),
        }
        if let Some(raw_limit) = query_map.get("limit").filter(|s| !s.is_empty()) {
            let Ok(n) = raw_limit.parse::<usize>() else {
                return write_error(StatusCode::BAD_REQUEST, "limit must be 1 to 500");
            };
            if n < 1 || n > EVENTS_KEPT {
                return write_error(StatusCode::BAD_REQUEST, "limit must be 1 to 500");
            }
            q.limit = n;
        }
        let (lines, _, total) = self.lines.kept(LogLevel::Warn);
        let (events, _, _) = q.find(&lines);
        with_no_store(write_json(
            StatusCode::OK,
            &json!({
                "total": total,
                "events": events,
            }),
        ))
    }

    pub fn serve_log_export(&self, req: Request) -> Response {
        let Some(ref lf) = self.log_files else {
            return write_error(StatusCode::NOT_FOUND, "this server keeps no log files");
        };
        let query_map = parse_strict_query(req.uri().query().unwrap_or("")).unwrap_or_default();
        let (from, to) = match export_range(&query_map) {
            Ok(bounds) => bounds,
            Err(problem) => return write_error(StatusCode::BAD_REQUEST, problem),
        };
        let Some(_export_guard) = lf.exporting.try_lock() else {
            let mut resp = write_error(
                StatusCode::TOO_MANY_REQUESTS,
                "a log export is running; retry",
            );
            resp.headers_mut()
                .insert(header::RETRY_AFTER, header::HeaderValue::from_static("30"));
            return resp;
        };
        match lf.export_gzip_bytes(from, to) {
            Ok((filename, gz_bytes)) => {
                let disp = format!("attachment; filename=\"{filename}\"");
                let mut resp = (StatusCode::OK, gz_bytes).into_response();
                resp.headers_mut().insert(
                    header::CONTENT_TYPE,
                    header::HeaderValue::from_static("application/gzip"),
                );
                if let Ok(hv) = header::HeaderValue::from_str(&disp) {
                    resp.headers_mut()
                        .insert(header::CONTENT_DISPOSITION, hv);
                }
                resp.headers_mut().insert(
                    header::CACHE_CONTROL,
                    header::HeaderValue::from_static("no-store"),
                );
                resp
            }
            Err(e) => {
                self.log(LogLevel::Error, format!("log export failed: {e}"));
                write_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "the log files could not be read",
                )
            }
        }
    }

    pub async fn issue_user_token_http(self: &Arc<Self>, req: Request) -> Response {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct IssueReq {
            #[serde(rename = "userId", default)]
            user_id: String,
            #[serde(rename = "label", default)]
            label: String,
            #[serde(rename = "scopes", default)]
            scopes: Option<Vec<String>>,
        }

        let Ok((_, parsed)) = read_strict_body::<IssueReq>(req, 16 << 10).await else {
            return write_json(
                StatusCode::BAD_REQUEST,
                &json!({"code": "invalid_token", "error": "Invalid token issuance request"}),
            );
        };
        match self
            .tokens
            .issue(&parsed.user_id, &parsed.label, parsed.scopes.as_deref())
        {
            Ok(issued) => write_json(StatusCode::OK, &issued),
            Err((status, code, msg)) => write_json(
                StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST),
                &json!({"code": code, "error": msg}),
            ),
        }
    }

    pub fn list_user_tokens_http(&self) -> Response {
        let out = self.tokens.list();
        with_no_store(write_json(StatusCode::OK, &json!({ "tokens": out })))
    }

    pub async fn revoke_user_token_http(self: &Arc<Self>, req: Request) -> Response {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct RevokeBody {
            #[serde(rename = "tokenId", default)]
            token_id: String,
        }

        let query_map = parse_strict_query(req.uri().query().unwrap_or("")).unwrap_or_default();
        let mut token_id = query_map
            .get("tokenId")
            .map(|s| s.trim().to_string())
            .unwrap_or_default();

        let (_, body) = req.into_parts();
        let Ok(raw) = axum::body::to_bytes(body, 16 << 10).await else {
            return write_json(
                StatusCode::BAD_REQUEST,
                &json!({"code": "invalid_token", "error": "Invalid revoke body"}),
            );
        };
        if !raw.iter().all(|b| b.is_ascii_whitespace()) {
            let Ok(parsed) = decode_strict::<RevokeBody>(&raw) else {
                return write_json(
                    StatusCode::BAD_REQUEST,
                    &json!({"code": "invalid_token", "error": "Invalid revoke body"}),
                );
            };
            let body_id = parsed.token_id.trim().to_string();
            if !token_id.is_empty() && !body_id.is_empty() && token_id != body_id {
                return write_json(
                    StatusCode::BAD_REQUEST,
                    &json!({"code": "invalid_token", "error": "Conflicting tokenId"}),
                );
            }
            if token_id.is_empty() {
                token_id = body_id;
            }
        }
        if token_id.is_empty() {
            return write_json(
                StatusCode::BAD_REQUEST,
                &json!({"code": "invalid_token", "error": "tokenId is required"}),
            );
        }

        match self.tokens.revoke(&token_id) {
            Ok(()) => {
                self.close_token_event_streams(&token_id);
                write_json(
                    StatusCode::OK,
                    &json!({
                        "revoked": true,
                        "tokenId": token_id,
                    }),
                )
            }
            Err((status, code, msg)) => write_json(
                StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST),
                &json!({"code": code, "error": msg}),
            ),
        }
    }
}
