use std::sync::Arc;
use std::time::Duration;

use axum::extract::Request;
use axum::http::{Method, StatusCode};
use axum::response::{IntoResponse, Response};
use horizon_llm::CallContext;
use horizon_store::{valid_source_id, Scope, StoreError, TARGET_SOURCE_CONSOLIDATE};
use serde::Deserialize;
use serde_json::json;

use crate::error::{
    source_error, write_lite_add_error, write_raw_json, WorkspaceError,
};
use crate::intel_bridge::{ConsolidateRequest, Maintenance};
use crate::metrics::ROUTE_OTHER;
use crate::operations::{check_op_runner_healthy, read_strict_body, OpResultValue};
use crate::registry::UserHold;
use crate::server::{ConsolidationMode, Server};
use crate::tokens::BoundUserToken;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct MaintenanceRequest {
    #[serde(rename = "userId", default)]
    user_id: String,
    #[serde(rename = "key", default)]
    key: String,
    #[serde(rename = "OpID", alias = "opId", default)]
    op_id: String,
    #[serde(rename = "Plan", alias = "plan", default)]
    plan: Maintenance,
}

impl Server {
    pub async fn serve_maintenance(self: Arc<Self>, req: Request) -> Response {
        if req.method() == Method::OPTIONS {
            return StatusCode::NO_CONTENT.into_response();
        }
        if req.extensions().get::<BoundUserToken>().is_some()
            || self.mode != ConsolidationMode::Off
        {
            return write_lite_add_error(
                StatusCode::FORBIDDEN,
                "maintenance_disabled",
                "Requires local owner and manual consolidation",
            );
        }

        let Ok((_, parsed)) = read_strict_body::<MaintenanceRequest>(req, 256 << 10).await else {
            return write_lite_add_error(
                StatusCode::BAD_REQUEST,
                "invalid_maintenance",
                "Invalid maintenance batch",
            );
        };
        if !parsed.key.is_empty()
            || parsed.user_id.trim().is_empty()
            || parsed.user_id.len() > 512
            || parsed.op_id.is_empty()
            || parsed.plan.evidence.is_empty()
        {
            return write_lite_add_error(
                StatusCode::BAD_REQUEST,
                "invalid_maintenance",
                "Invalid maintenance batch",
            );
        }

        let mut ids = Vec::new();
        for x in &parsed.plan.evidence {
            if !valid_source_id(&x.source) {
                return source_error(
                    "maintain",
                    &WorkspaceError::Store(StoreError::source_invalid()),
                );
            }
            if !ids.contains(&x.source) {
                ids.push(x.source.clone());
            }
        }
        ids.sort();

        let me = Arc::clone(&self);
        tokio::task::spawn_blocking(move || {
            let (ctx, _cancel) = CallContext::background().with_timeout(Duration::from_secs(60));
            let user = match me.users.acquire(&ctx, &parsed.user_id, false) {
                Ok(Some(u)) => UserHold::new(Arc::clone(&me.users), u),
                Ok(None) => {
                    return source_error(
                        "maintain",
                        &WorkspaceError::Store(StoreError::source_invalid()),
                    )
                }
                Err(e) => return source_error("maintain", &WorkspaceError::from_registry_err(e)),
            };

            let target_id = ids[0].clone();
            let canonical_payload = json!({
                "route": "maintain",
                "plan": parsed.plan,
            });
            let ids_for_run = ids.clone();
            let plan = parsed.plan;

            let res = me.execute_operation(
                &ctx,
                &user.entry,
                &parsed.op_id,
                "",
                &canonical_payload,
                TARGET_SOURCE_CONSOLIDATE,
                &target_id,
                true,
                ROUTE_OTHER,
                me.search_gate.as_ref(),
                None,
                |op_ctx, runner| {
                    let agent = user.agent();
                    agent.check_sources_exist(&ids_for_run)?;
                    check_op_runner_healthy(Some(runner.as_ref()))?;
                    let _wguard = user.writes.lock();
                    for id in &ids_for_run {
                        agent.request_source_consolidation(id, "")?;
                    }
                    let c_res = me.consolidate_once(
                        op_ctx,
                        &user.entry,
                        ConsolidateRequest {
                            target_source_ids: ids_for_run,
                            managed: Some(plan),
                            ..Default::default()
                        },
                    )?;
                    Ok((
                        OpResultValue::Value(json!({
                            "threads": c_res.managed_threads,
                        })),
                        c_res.revision,
                    ))
                },
            );

            match res {
                Ok((raw, _)) => {
                    for id in &ids {
                        me.emit_consolidated(&user.entry, id, &Scope::default(), None);
                    }
                    write_raw_json(StatusCode::OK, raw)
                }
                Err(e) => source_error("maintain", &e),
            }
        })
        .await
        .unwrap_or_else(|_| {
            source_error("maintain", &WorkspaceError::Other("maintain task panicked".into()))
        })
    }
}
