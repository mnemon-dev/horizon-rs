use std::sync::Arc;
use std::time::Duration;

use axum::extract::Request;
use axum::http::StatusCode;
use axum::response::Response;
use axum::routing::{any, get};
use axum::Router;
use chrono::{DateTime, Utc};
use horizon_llm::{BudgetAccount, CallContext};
use tower::ServiceExt;

pub use horizon_workspace::scheduler::tokio_util_cancel::CancelToken;
pub use horizon_workspace::{
    ensure_product_index_defaults, reject_restricted_user_token, write_error, AdminStatus,
    ConsolidationMode, SchedulerStatus, Server as WorkspaceServer, ServerConfig,
    MIN_ADMIN_TOKEN_LENGTH,
};

pub const CONSOLIDATION_OFF: ConsolidationMode = ConsolidationMode::Off;
pub const CONSOLIDATION_ON_ADD: ConsolidationMode = ConsolidationMode::OnAdd;
pub const CONSOLIDATION_BACKGROUND: ConsolidationMode = ConsolidationMode::Background;

#[derive(Clone)]
pub struct Server {
    engine: Arc<WorkspaceServer>,
    handler: Router,
    admin_handler: Router,
}

impl Server {
    pub fn new(mut config: ServerConfig) -> Result<Self, String> {
        ensure_product_index_defaults(&mut config.memory_config);
        let engine = WorkspaceServer::new(config)?;
        let admin_handler = engine.build_admin_router();
        let handler = Self::build_routes(&engine, &admin_handler);
        Ok(Self {
            engine,
            handler,
            admin_handler,
        })
    }

    fn build_routes(engine: &Arc<WorkspaceServer>, admin_handler: &Router) -> Router {
        let mut r = Router::new();
        r = engine.mount_health_routes(r);
        r = r.route(
            "/ready",
            get({
                let e = Arc::clone(engine);
                move || async move { e.serve_ready().await }
            }),
        );
        r = engine.register_primitive_routes(r);
        r = engine.register_operation_routes(r, "/v1/operations", false);

        if !engine.config.admin_token.is_empty() {
            let adm1 = admin_handler.clone();
            let adm2 = admin_handler.clone();
            r = r
                .route(
                    "/v1/admin/",
                    any(move |req: Request| {
                        let a = adm1.clone();
                        async move {
                            a.oneshot(req)
                                .await
                                .unwrap_or_else(|_| write_error(StatusCode::INTERNAL_SERVER_ERROR, "admin dispatch failed"))
                        }
                    }),
                )
                .route(
                    "/v1/admin/*rest",
                    any(move |req: Request| {
                        let a = adm2.clone();
                        async move {
                            a.oneshot(req)
                                .await
                                .unwrap_or_else(|_| write_error(StatusCode::INTERNAL_SERVER_ERROR, "admin dispatch failed"))
                        }
                    }),
                );
        } else {
            let handle_no_admin = |req: Request| async move {
                if let Some(resp) = reject_restricted_user_token(req.headers()) {
                    return resp;
                }
                write_error(StatusCode::NOT_FOUND, "not found")
            };
            r = r
                .route("/v1/admin/", any(handle_no_admin))
                .route("/v1/admin/*rest", any(handle_no_admin));
        }

        let e_fb = Arc::clone(engine);
        r = r.fallback(move || {
            let e = Arc::clone(&e_fb);
            async move {
                e.run_instrumented(horizon_workspace::metrics::ROUTE_OTHER, || async {
                    write_error(StatusCode::NOT_FOUND, "not found")
                })
                .await
            }
        });
        engine.wrap_router(r)
    }

    pub fn engine(&self) -> &Arc<WorkspaceServer> {
        &self.engine
    }

    pub fn router(&self) -> Router {
        self.handler.clone()
    }

    pub fn admin_router(&self) -> Router {
        self.admin_handler.clone()
    }

    pub async fn dispatch(&self, req: Request) -> Response {
        self.handler
            .clone()
            .oneshot(req)
            .await
            .unwrap_or_else(|_| write_error(StatusCode::INTERNAL_SERVER_ERROR, "dispatch failed"))
    }

    pub async fn dispatch_admin(&self, req: Request) -> Response {
        self.admin_handler
            .clone()
            .oneshot(req)
            .await
            .unwrap_or_else(|_| write_error(StatusCode::INTERNAL_SERVER_ERROR, "admin dispatch failed"))
    }

    pub async fn close(&self) -> Result<(), String> {
        self.engine.close().await
    }

    pub async fn close_within(&self, timeout: Option<Duration>) -> Result<(), String> {
        self.engine.close_within(timeout).await
    }

    pub fn settle_holds(&self, ctx: &CallContext) -> Result<(), String> {
        self.engine.settle_holds(ctx)
    }

    pub async fn run(
        &self,
        cancel: CancelToken,
        ready: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(), String> {
        self.engine.run(cancel, ready).await
    }

    pub fn heartbeat(&self) -> Option<DateTime<Utc>> {
        self.engine.heartbeat()
    }

    pub fn drain(&self) {
        self.engine.drain()
    }

    pub async fn wait_drained(&self, timeout: Duration) -> Result<(), String> {
        self.engine.wait_drained(timeout).await
    }

    pub fn cancel_requests(&self) {
        self.engine.cancel_requests()
    }

    pub fn requests_in_flight(&self) -> i64 {
        self.engine.requests_in_flight()
    }

    pub fn accounts(&self, ctx: &CallContext) -> Result<Vec<BudgetAccount>, String> {
        self.engine.accounts(ctx)
    }
}
