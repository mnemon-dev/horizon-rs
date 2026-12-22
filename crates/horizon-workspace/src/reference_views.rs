use std::sync::Arc;

use axum::extract::Request;
use axum::http::StatusCode;
use axum::response::Response;
use horizon_view::{Composition, DeleteViewRequest, ViewError, Witness};
use serde::Deserialize;
use serde_json::{json, Value as JsonValue};

use crate::error::{view_error, write_json, WorkspaceError};
use crate::operations::read_strict_body;
use crate::server::Server;
use crate::v1_records::ViewOwner;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct CompositionWireRequest {
    #[serde(rename = "userId", default)]
    user_id: String,
    #[serde(rename = "key", default)]
    key: String,
    #[serde(rename = "id", default)]
    id: String,
    #[serde(rename = "task", default)]
    task: String,
    #[serde(rename = "revision", default)]
    revision: String,
    #[serde(rename = "generation", default)]
    generation: i64,
    #[serde(rename = "evidence", default)]
    evidence: Vec<Witness>,
    #[serde(rename = "action", default)]
    action: String,
}

impl Server {
    pub async fn serve_composition(self: Arc<Self>, req: Request) -> Response {
        let Ok((parts, parsed)) = read_strict_body::<CompositionWireRequest>(req, 2 << 20).await
        else {
            return view_error(&WorkspaceError::View(ViewError::Invalid));
        };
        if !parsed.key.is_empty() {
            return view_error(&WorkspaceError::View(ViewError::Invalid));
        }
        let mut owner = ViewOwner {
            user_id: parsed.user_id,
            key: String::new(),
        };
        if let Err(resp) = self.resolve_owner(&parts.extensions, &mut owner) {
            return resp;
        }
        let comp = Composition {
            id: parsed.id.clone(),
            task: parsed.task,
            revision: parsed.revision.clone(),
            generation: parsed.generation,
            evidence: parsed.evidence,
        };
        let action = parsed.action;
        let id = parsed.id;
        let rev = parsed.revision;

        if action == "read" {
            if owner.user_id.trim().is_empty() || owner.user_id.len() > 512 {
                return view_error(&WorkspaceError::View(ViewError::Invalid));
            }
            if let Some(user) = self.users.try_acquire_ready_owner(false, &owner) {
                if let Some(views) = user.peek_open_views() {
                    let _vwguard = user.view_writes.read();
                    return match views.composition(&id) {
                        Ok(out) => write_json(StatusCode::OK, &out),
                        Err(e) => view_error(&WorkspaceError::from(e)),
                    };
                }
            }
        }

        let me = Arc::clone(&self);
        self.with_views(false, "/v1/compose", owner, false, false, move |_ctx, views, user| {
            match action.as_str() {
                "read" => {
                    let _vwguard = user.view_writes.read();
                    let out = views.composition(&id)?;
                    Ok(serde_json::to_value(out).unwrap_or(JsonValue::Null))
                }
                "compose" => {
                    let _wguard = user.lock_writes();
                    let _vwguard = user.view_writes.write();
                    let policy = me.view_search_policy();
                    let mask = me.current_safety_mask();
                    let me_sig = Arc::clone(&me);
                    let out =
                        views.compose(comp, &policy, mask, move |spec| me_sig.current_build_signature(spec))?;
                    Ok(serde_json::to_value(out).unwrap_or(JsonValue::Null))
                }
                "delete" => {
                    let _wguard = user.lock_writes();
                    let _vwguard = user.view_writes.write();
                    let old = views.composition(&id)?;
                    if rev.is_empty() || rev != old.revision {
                        return Err(WorkspaceError::View(ViewError::Conflict));
                    }
                    let Some((spec, _)) = views.lookup_spec(&id)? else {
                        return Err(WorkspaceError::View(ViewError::NotFound));
                    };
                    views.delete(DeleteViewRequest {
                        id,
                        scope: spec.scope,
                        expected_revision: rev,
                    })?;
                    Ok(json!({}))
                }
                _ => Err(WorkspaceError::View(ViewError::Invalid)),
            }
        })
        .await
    }
}
