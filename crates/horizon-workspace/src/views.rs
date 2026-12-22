use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Path as AxumPath, Request};
use axum::http::StatusCode;
use axum::response::Response;
use horizon_llm::CallContext;
use horizon_store::{
    encode_request_digest, scope_key, OperationStatus, Scope, WriteReceipt, WriteReceiptSpec,
    TARGET_VIEW_BUILD, TARGET_VIEW_REGISTER,
};
use horizon_view::{
    verify_snapshot_deliverable, DeleteViewRequest, ListViewsRequest, ReadViewRequest,
    RefreshViewRequest, RegisterViewRequest, RegisteredView, StagedView, ViewError, ViewList,
    ViewSearchSnapshot, ViewSpec, ViewStore, CURRENT_DELIVERY_POLICY_VERSION,
};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as JsonValue};

use crate::engine_events::parse_multi_query_params;
use crate::error::{
    op_security_fence_from_err, redact_reason_from_payload, view_error, write_json,
    write_raw_json, WorkspaceError,
};
use crate::intel_bridge::RetrieveError;
use crate::metrics::ROUTE_OTHER;
use crate::middleware::Gate;
use crate::operations::{
    canonical_request_digest, check_op_runner_healthy, read_strict_body, OpHooks, OpResultValue,
};
use crate::private_files::decode_strict;
use crate::registry::{UserEntry, UserHold};
use crate::server::Server;
use crate::stores::is_user_key;
use crate::tokens::BoundUserToken;
use crate::v1_records::ViewOwner;

pub enum ViewCallOutput {
    Value(JsonValue),
    Raw(Vec<u8>),
}

#[derive(Serialize)]
struct CanonicalViewDefPayload<'a> {
    build: bool,
    #[serde(rename = "expectedRevision")]
    expected_revision: &'a str,
    id: &'a str,
    #[serde(rename = "maxCandidates")]
    max_candidates: isize,
    #[serde(rename = "maxCharacters")]
    max_characters: isize,
    #[serde(rename = "maxItems")]
    max_items: isize,
    preset: &'a str,
    route: &'static str,
    scope: String,
    source: &'a str,
    task: &'a str,
    #[serde(rename = "topK")]
    top_k: isize,
}

#[derive(Serialize)]
struct CanonicalViewBuildPayload {
    #[serde(rename = "expectedRevision")]
    expected_revision: String,
    id: String,
    #[serde(rename = "maxCandidates")]
    max_candidates: isize,
    #[serde(rename = "maxCharacters")]
    max_characters: isize,
    #[serde(rename = "maxItems")]
    max_items: isize,
    preset: String,
    route: &'static str,
    scope: String,
    source: String,
    task: String,
    #[serde(rename = "topK")]
    top_k: isize,
}

pub async fn decode_view_request<T: for<'de> Deserialize<'de>>(
    req: Request,
) -> Result<(axum::http::request::Parts, T), Response> {
    match read_strict_body::<T>(req, 16 << 20).await {
        Ok(pair) => Ok(pair),
        Err((_, true)) => Err(write_json(
            StatusCode::PAYLOAD_TOO_LARGE,
            &json!({
                "error": "View request exceeds 16 MiB",
                "code": "invalid_view",
            }),
        )),
        Err((_, false)) => Err(view_error(&WorkspaceError::View(ViewError::Invalid))),
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct BuildViewWireRequest {
    #[serde(rename = "userId", default)]
    user_id: String,
    #[serde(rename = "key", default)]
    key: String,
    #[serde(rename = "id", default)]
    id: String,
    #[serde(rename = "name", default)]
    _name: String,
    #[serde(rename = "task", default)]
    task: String,
    #[serde(rename = "source", default)]
    source: String,
    #[serde(rename = "scope", default)]
    scope: Scope,
    #[serde(rename = "topK", default)]
    top_k: isize,
    #[serde(rename = "maxCandidates", default)]
    max_candidates: isize,
    #[serde(rename = "maxItems", default)]
    max_items: isize,
    #[serde(rename = "maxCharacters", default)]
    max_characters: isize,
    #[serde(rename = "preset", default)]
    preset: String,
    #[serde(rename = "build", default)]
    build: Option<bool>,
    #[serde(rename = "expectedRevision", default)]
    expected_revision: String,
    #[serde(rename = "force", default)]
    _force: bool,
    #[serde(rename = "opId", default)]
    op_id: String,
    #[serde(rename = "requestDigest", default)]
    request_digest: String,
    #[serde(rename = "settledWatermarks", default)]
    settled_watermarks: HashMap<String, String>,
}

impl Server {
    pub async fn with_views<F>(
        self: &Arc<Self>,
        admin: bool,
        path: &str,
        owner: ViewOwner,
        create: bool,
        list: bool,
        call: F,
    ) -> Response
    where
        F: FnOnce(&CallContext, &ViewStore, &Arc<UserEntry>) -> Result<JsonValue, WorkspaceError>
            + Send
            + 'static,
    {
        self.with_views_output(admin, path, owner, create, list, move |ctx, v, u| {
            call(ctx, v, u).map(ViewCallOutput::Value)
        })
        .await
    }

    pub async fn with_views_output<F>(
        self: &Arc<Self>,
        admin: bool,
        path: &str,
        owner: ViewOwner,
        create: bool,
        list: bool,
        call: F,
    ) -> Response
    where
        F: FnOnce(
                &CallContext,
                &ViewStore,
                &Arc<UserEntry>,
            ) -> Result<ViewCallOutput, WorkspaceError>
            + Send
            + 'static,
    {
        if (!owner.key.is_empty()
            && (!admin || !is_user_key(&owner.key) || !owner.user_id.is_empty()))
            || (owner.key.is_empty()
                && (owner.user_id.trim().is_empty() || owner.user_id.len() > 512))
        {
            return view_error(&WorkspaceError::View(ViewError::Invalid));
        }
        let mut timeout = Duration::from_secs(30);
        if path.ends_with("/build")
            || path.ends_with("/register")
            || path.ends_with("/refresh")
            || path.ends_with("/stage")
        {
            timeout = timeout.max(self.search_timeout);
        }
        let is_read_only_view_op = !create
            && (path.ends_with("/read")
                || path.ends_with("/list")
                || path.ends_with("/versions")
                || path == "/views"
                || path == "/v1/views"
                || path == "/v1/admin/views");
        if is_read_only_view_op {
            if let Some(user) = self.users.try_acquire_ready_owner(admin, &owner) {
                if let Some(views) = user.peek_open_views() {
                    let (ctx, _cancel) = CallContext::background().with_timeout(timeout);
                    return match call(&ctx, &views, &user.entry) {
                        Ok(ViewCallOutput::Raw(raw)) => write_raw_json(StatusCode::OK, raw),
                        Ok(ViewCallOutput::Value(val)) => write_json(StatusCode::OK, &val),
                        Err(e) => view_error(&e),
                    };
                }
            }
        }
        let me = Arc::clone(self);
        tokio::task::spawn_blocking(move || {
            let (ctx, _cancel) = CallContext::background().with_timeout(timeout);
            let acq = if !owner.key.is_empty() {
                me.users.acquire_key(&ctx, &owner.key, false)
            } else {
                me.users.acquire(&ctx, &owner.user_id, create)
            };
            let user = match acq {
                Ok(Some(u)) => UserHold::new(Arc::clone(&me.users), u),
                Ok(None) => {
                    if list {
                        return write_json(
                            StatusCode::OK,
                            &ViewList {
                                views: Vec::new(),
                                next: String::new(),
                            },
                        );
                    }
                    return view_error(&WorkspaceError::View(ViewError::NotFound));
                }
                Err(e) => return view_error(&WorkspaceError::from_registry_err(e)),
            };

            let views = match user.open_views(create) {
                Ok(Some(vs)) => vs,
                Ok(None) => {
                    if list {
                        return write_json(
                            StatusCode::OK,
                            &ViewList {
                                views: Vec::new(),
                                next: String::new(),
                            },
                        );
                    }
                    return view_error(&WorkspaceError::View(ViewError::NotFound));
                }
                Err(e) => return view_error(&WorkspaceError::from(e)),
            };

            match call(&ctx, &views, &user.entry) {
                Ok(ViewCallOutput::Raw(raw)) => write_raw_json(StatusCode::OK, raw),
                Ok(ViewCallOutput::Value(val)) => write_json(StatusCode::OK, &val),
                Err(e) => view_error(&e),
            }
        })
        .await
        .unwrap_or_else(|_| view_error(&WorkspaceError::Other("view task panicked".into())))
    }

    pub fn default_view_spec_max_characters(&self, explicit: usize, preset: &str) -> usize {
        if self.aml_compat || explicit != 0 || !preset.is_empty() {
            return explicit;
        }
        if let Some(ref vc) = self.config.memory_config.view {
            if (256..=16_000).contains(&vc.max_characters) && vc.max_characters != 12_000 {
                return vc.max_characters;
            }
        }
        0
    }

    pub async fn build_or_register_view(
        self: Arc<Self>,
        admin: bool,
        is_build_route: bool,
        req: Request,
    ) -> Response {
        let path = req.uri().path().to_string();
        let (parts, parsed) = match decode_view_request::<BuildViewWireRequest>(req).await {
            Ok(p) => p,
            Err(resp) => return resp,
        };
        let mut owner = ViewOwner {
            user_id: parsed.user_id,
            key: parsed.key,
        };
        if let Err(resp) = self.resolve_owner(&parts.extensions, &mut owner) {
            return resp;
        }
        if parsed.top_k < 0
            || parsed.max_candidates < 0
            || parsed.max_items < 0
            || parsed.max_characters < 0
        {
            return view_error(&WorkspaceError::View(ViewError::Invalid));
        }
        let top_k = parsed.top_k as usize;
        let max_candidates = parsed.max_candidates as usize;
        let max_items = parsed.max_items as usize;
        let max_characters = parsed.max_characters as usize;

        let op_id = parsed.op_id.trim().to_string();
        let client_digest = parsed.request_digest.trim().to_string();
        let seed_wm: BTreeMap<String, String> = parsed.settled_watermarks.into_iter().collect();

        let mut reg_req = RegisterViewRequest {
            spec: ViewSpec {
                id: parsed.id.clone(),
                task: parsed.task.clone(),
                source: parsed.source.clone(),
                scope: parsed.scope.clone(),
                top_k,
                max_candidates,
                max_items,
                max_characters: self
                    .default_view_spec_max_characters(max_characters, &parsed.preset),
                preset: parsed.preset.clone(),
            },
            expected_revision: parsed.expected_revision.clone(),
            receipt: None,
        };

        if self.aml_compat && op_id.is_empty() {
            let me = Arc::clone(&self);
            return self
                .with_views_output(admin, &path, owner, true, false, move |ctx, v, user| {
                    let _permit = me.acquire_gate_slot_sync(
                        ctx,
                        ROUTE_OTHER,
                        me.search_gate.as_ref(),
                    )?;
                    let _vwguard = user.view_writes.write();
                    let mut build_err: Option<WorkspaceError> = None;
                    let rv = v.register_search(reg_req, |spec| {
                        match me.build_search_snapshot(ctx, user, spec, &[]) {
                            Ok(snap) => Ok(snap),
                            Err(e) => {
                                let msg = e.to_string();
                                build_err = Some(e);
                                Err(ViewError::Other(msg))
                            }
                        }
                    });
                    match rv {
                        Ok(out) => Ok(ViewCallOutput::Value(
                            serde_json::to_value(out).unwrap_or(JsonValue::Null),
                        )),
                        Err(ve) => {
                            if let Some(be) = build_err {
                                Err(be)
                            } else {
                                Err(WorkspaceError::from(ve))
                            }
                        }
                    }
                })
                .await;
        }

        if parsed.id.trim().is_empty() || parsed.id.len() > 128 {
            return view_error(&WorkspaceError::View(ViewError::Invalid));
        }
        if is_build_route && parsed.build == Some(false) {
            return view_error(&WorkspaceError::View(ViewError::Invalid));
        }
        if !is_build_route && parsed.build == Some(false) {
            if op_id.len() > 256 || client_digest.len() > 512 {
                return view_error(&WorkspaceError::View(ViewError::Invalid));
            }
            if !op_id.is_empty() {
                let def_payload = CanonicalViewDefPayload {
                    build: false,
                    expected_revision: &parsed.expected_revision,
                    id: &parsed.id,
                    max_candidates: parsed.max_candidates,
                    max_characters: parsed.max_characters,
                    max_items: parsed.max_items,
                    preset: &parsed.preset,
                    route: "register",
                    scope: scope_key(parsed.scope),
                    source: &parsed.source,
                    task: parsed.task.trim(),
                    top_k: top_k as isize,
                };
                reg_req.receipt = Some(WriteReceiptSpec {
                    op_id,
                    action: TARGET_VIEW_REGISTER.to_string(),
                    source_id: parsed.id.clone(),
                    request_digest: encode_request_digest(
                        &client_digest,
                        &canonical_request_digest(&def_payload),
                    ),
                    build_response: None,
                    committed: WriteReceipt::default(),
                    replayed: false,
                });
            }
            return self
                .with_views_output(admin, &path, owner, true, false, move |_ctx, v, user| {
                    let _wguard = user.lock_writes();
                    let _vwguard = user.view_writes.write();
                    let out = v.register_definition(reg_req)?;
                    Ok(ViewCallOutput::Value(
                        serde_json::to_value(out).unwrap_or(JsonValue::Null),
                    ))
                })
                .await;
        }
        if !self.has_models() {
            return view_error(&WorkspaceError::Retrieve(RetrieveError::NoModelConfigured));
        }

        let route_name = if is_build_route { "build" } else { "register" };
        let canonical_payload = CanonicalViewBuildPayload {
            expected_revision: parsed.expected_revision.clone(),
            id: parsed.id.clone(),
            max_candidates: parsed.max_candidates,
            max_characters: parsed.max_characters,
            max_items: parsed.max_items,
            preset: parsed.preset.clone(),
            route: route_name,
            scope: scope_key(parsed.scope.clone()),
            source: parsed.source.clone(),
            task: parsed.task.trim().to_string(),
            top_k: top_k as isize,
        };
        let view_id = parsed.id;
        let expected_rev = parsed.expected_revision;
        let task_trimmed = parsed.task.trim().to_string();
        let req_scope = parsed.scope;
        let include_op = !op_id.is_empty() || is_build_route;
        let me = Arc::clone(&self);

        self.with_views_output(admin, &path, owner, true, false, move |ctx, v, user| {
            let me_stage = Arc::clone(&me);
            let user_stage = Arc::clone(user);
            let v_stage = v.clone();
            let view_id_stage = view_id.clone();
            let expected_rev_stage = expected_rev.clone();
            let (raw_json, _) = me.execute_view_publish_op(
                ctx,
                v,
                user,
                &op_id,
                &client_digest,
                &canonical_payload,
                &view_id,
                Some(&seed_wm),
                include_op,
                &expected_rev,
                move |op_ctx| {
                    let mut build_err: Option<WorkspaceError> = None;
                    let staged = if is_build_route && task_trimmed.is_empty() {
                        v_stage.stage_refresh_search(
                            RefreshViewRequest {
                                id: view_id_stage,
                                scope: req_scope,
                                expected_revision: expected_rev_stage,
                            },
                            |spec| match me_stage.build_search_snapshot(
                                op_ctx,
                                &user_stage,
                                spec,
                                &[],
                            ) {
                                Ok(snap) => Ok(snap),
                                Err(e) => {
                                    let msg = e.to_string();
                                    build_err = Some(e);
                                    Err(ViewError::Other(msg))
                                }
                            },
                        )
                    } else if is_build_route {
                        v_stage.stage_build_search(reg_req, true, |spec| {
                            match me_stage.build_search_snapshot(op_ctx, &user_stage, spec, &[]) {
                                Ok(snap) => Ok(snap),
                                Err(e) => {
                                    let msg = e.to_string();
                                    build_err = Some(e);
                                    Err(ViewError::Other(msg))
                                }
                            }
                        })
                    } else {
                        v_stage.stage_register_search(reg_req, |spec| {
                            match me_stage.build_search_snapshot(op_ctx, &user_stage, spec, &[]) {
                                Ok(snap) => Ok(snap),
                                Err(e) => {
                                    let msg = e.to_string();
                                    build_err = Some(e);
                                    Err(ViewError::Other(msg))
                                }
                            }
                        })
                    };
                    match staged {
                        Ok(sv) => Ok(sv),
                        Err(ve) => {
                            if let Some(be) = build_err {
                                Err(be)
                            } else {
                                Err(WorkspaceError::from(ve))
                            }
                        }
                    }
                },
            )?;
            Ok(ViewCallOutput::Raw(raw_json))
        })
        .await
    }

    pub fn verify_view_operation_deliverable(
        self: &Arc<Self>,
        _ctx: &CallContext,
        user: &Arc<UserEntry>,
        st: &OperationStatus,
        raw_json: &[u8],
    ) -> Result<Vec<u8>, WorkspaceError> {
        if let Some(reason) = redact_reason_from_payload(raw_json) {
            return Err(WorkspaceError::OpSecurityFence {
                op_id: st.op_id.clone(),
                result_version: st.result_version.clone(),
                reason: reason.clone(),
                message: format!("Cached View result was redacted ({reason})"),
            });
        }
        let Ok(rv) = serde_json::from_slice::<RegisteredView>(raw_json) else {
            return Ok(raw_json.to_vec());
        };
        let dir = self.users.dir(user.key());
        let mask_on = self.current_safety_mask();
        let sig_fn = self.build_signature_fn();

        if !rv.spec.id.is_empty() && rv.generation > 0 {
            match user.store().get_view_version_by_generation(
                &rv.spec.id,
                &scope_key(rv.spec.scope.clone()),
                rv.generation,
            ) {
                Ok(vv) => {
                    if !rv.version.is_empty() && vv.result_version != rv.version {
                        return Err(WorkspaceError::OpSecurityFence {
                            op_id: st.op_id.clone(),
                            result_version: st.result_version.clone(),
                            reason: "version_evicted".to_string(),
                            message: "Published View generation is no longer retained".to_string(),
                        });
                    }
                    if let (Ok(spec), Ok(snap)) = (
                        serde_json::from_str::<ViewSpec>(&vv.spec_json),
                        serde_json::from_str::<ViewSearchSnapshot>(&vv.snapshot_json),
                    ) {
                        if let Err(f_err) = verify_snapshot_deliverable(
                            &user.store(),
                            dir,
                            &spec,
                            Some(&snap),
                            &self.view_search_policy(),
                            CURRENT_DELIVERY_POLICY_VERSION,
                            Some(mask_on),
                            Some(&sig_fn),
                        ) {
                            return Err(op_security_fence_from_err(
                                &st.op_id,
                                &st.result_version,
                                WorkspaceError::from(f_err),
                            ));
                        }
                        return Ok(raw_json.to_vec());
                    }
                }
                Err(e) if e.is_view_version_not_found() => {
                    return Err(WorkspaceError::OpSecurityFence {
                        op_id: st.op_id.clone(),
                        result_version: st.result_version.clone(),
                        reason: "version_evicted".to_string(),
                        message: "Published View generation is no longer retained".to_string(),
                    });
                }
                Err(e) => return Err(WorkspaceError::Store(e)),
            }
        } else if !rv.spec.id.is_empty() && !rv.version.is_empty() {
            if let Ok(vv) = user.store().get_view_version(
                &rv.spec.id,
                &scope_key(rv.spec.scope.clone()),
                &rv.version,
            ) {
                if let (Ok(spec), Ok(snap)) = (
                    serde_json::from_str::<ViewSpec>(&vv.spec_json),
                    serde_json::from_str::<ViewSearchSnapshot>(&vv.snapshot_json),
                ) {
                    if let Err(f_err) = verify_snapshot_deliverable(
                        &user.store(),
                        dir,
                        &spec,
                        Some(&snap),
                        &self.view_search_policy(),
                        CURRENT_DELIVERY_POLICY_VERSION,
                        Some(mask_on),
                        Some(&sig_fn),
                    ) {
                        return Err(op_security_fence_from_err(
                            &st.op_id,
                            &st.result_version,
                            WorkspaceError::from(f_err),
                        ));
                    }
                    return Ok(raw_json.to_vec());
                }
            }
        }

        if !rv.spec.scope.source_ids.is_empty() {
            if let Err(e) = user.agent().check_sources_exist(&rv.spec.scope.source_ids) {
                if e.is_source_not_found() || e.is_source_invalid() {
                    return Err(WorkspaceError::OpSecurityFence {
                        op_id: st.op_id.clone(),
                        result_version: st.result_version.clone(),
                        reason: "unauthorized".to_string(),
                        message: "Subscribed Source no longer exists or is unauthorized"
                            .to_string(),
                    });
                }
                return Err(WorkspaceError::Store(e));
            }
        }
        Ok(raw_json.to_vec())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_view_publish_op<T: Serialize, F>(
        self: &Arc<Self>,
        ctx: &CallContext,
        v: &ViewStore,
        user: &Arc<UserEntry>,
        op_id: &str,
        client_digest: &str,
        canonical_payload: &T,
        view_id: &str,
        seed_wm: Option<&BTreeMap<String, String>>,
        include_op_in_resp: bool,
        expected_revision: &str,
        stage_fn: F,
    ) -> Result<(Vec<u8>, OperationStatus), WorkspaceError>
    where
        F: FnOnce(&CallContext) -> Result<StagedView, WorkspaceError>,
    {
        self.execute_view_publish_op_with_target(
            ctx,
            v,
            user,
            TARGET_VIEW_BUILD,
            self.search_gate.as_ref(),
            op_id,
            client_digest,
            canonical_payload,
            view_id,
            seed_wm,
            include_op_in_resp,
            expected_revision,
            stage_fn,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_view_publish_op_with_target<T: Serialize, F>(
        self: &Arc<Self>,
        ctx: &CallContext,
        _v: &ViewStore,
        user: &Arc<UserEntry>,
        target_kind: &str,
        gate: Option<&Gate>,
        op_id: &str,
        client_digest: &str,
        canonical_payload: &T,
        view_id: &str,
        seed_wm: Option<&BTreeMap<String, String>>,
        include_op_in_resp: bool,
        _expected_revision: &str,
        stage_fn: F,
    ) -> Result<(Vec<u8>, OperationStatus), WorkspaceError>
    where
        F: FnOnce(&CallContext) -> Result<StagedView, WorkspaceError>,
    {
        let staged_slot: Arc<Mutex<Option<StagedView>>> = Arc::new(Mutex::new(None));
        let published_slot: Arc<Mutex<RegisteredView>> =
            Arc::new(Mutex::new(RegisteredView::default()));
        let actual_op_id_slot: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));

        let staged_for_around = Arc::clone(&staged_slot);
        let staged_for_tx = Arc::clone(&staged_slot);
        let published_for_tx = Arc::clone(&published_slot);
        let published_for_builder = Arc::clone(&published_slot);
        let actual_op_for_tx = Arc::clone(&actual_op_id_slot);

        let user_for_verify = Arc::clone(user);
        let user_for_around = Arc::clone(user);
        let me_verify = Arc::clone(self);
        let me_around = Arc::clone(self);

        let hooks = OpHooks {
            verify_deliverable: Some(Box::new(move |v_ctx, st, raw_json| {
                me_verify.verify_view_operation_deliverable(v_ctx, &user_for_verify, st, raw_json)
            })),
            around_complete: Some(Box::new(move |commit_fn| {
                let _wguard = user_for_around.lock_writes();
                let _vwguard = user_for_around.view_writes.write();
                if let Some(ref sv) = *staged_for_around.lock() {
                    if !sv.already_committed && !me_around.aml_compat {
                        let mask_on = me_around.current_safety_mask();
                        let sig_fn = me_around.build_signature_fn();
                        sv.verify_publish_preconditions(
                            &me_around.view_search_policy(),
                            CURRENT_DELIVERY_POLICY_VERSION,
                            Some(mask_on),
                            Some(&sig_fn),
                        )?;
                    }
                }
                commit_fn()
            })),
            before_commit_tx: Some(Box::new(move |tx| {
                let Some(ref sv) = *staged_for_tx.lock() else {
                    return Ok(());
                };
                let op_id_str = actual_op_for_tx.lock().clone();
                match sv.commit_publish_tx(tx, &op_id_str, 0) {
                    Ok(rv) => {
                        *published_for_tx.lock() = rv;
                        Ok(())
                    }
                    Err(ViewError::Store(se)) => Err(se),
                    Err(ViewError::Conflict) => Err(horizon_store::StoreError::SourceConflict),
                    Err(other) => Err(horizon_store::StoreError::other(other.to_string())),
                }
            })),
        };

        let staged_in = Arc::clone(&staged_slot);
        let published_in = Arc::clone(&published_slot);
        let actual_op_in = Arc::clone(&actual_op_id_slot);

        let res = self.execute_operation_with_hooks(
            ctx,
            user,
            op_id,
            client_digest,
            canonical_payload,
            target_kind,
            view_id,
            true,
            ROUTE_OTHER,
            gate,
            seed_wm,
            hooks,
            move |op_ctx, runner| {
                *actual_op_in.lock() = runner.op_id.clone();
                let sv = stage_fn(op_ctx)?;
                check_op_runner_healthy(Some(runner.as_ref()))?;
                let rev = sv.view.revision.clone();
                *published_in.lock() = sv.view.clone();
                *staged_in.lock() = Some(sv);

                Ok((
                    OpResultValue::Builder(Box::new(move |st: &OperationStatus| {
                        let mut out = published_for_builder.lock().clone();
                        if include_op_in_resp {
                            out.op_id = st.op_id.clone();
                            out.operation = Some(st.clone());
                        }
                        serde_json::to_value(out).unwrap_or(JsonValue::Null)
                    })),
                    rev,
                ))
            },
        );

        if let Ok((ref raw_json, ref op_st)) = res {
            let published_rv = published_slot.lock().clone();
            if !published_rv.spec.id.is_empty() {
                self.emit_view_published(user, &published_rv);
            }
            return Ok((raw_json.clone(), op_st.clone()));
        }
        res
    }

    pub async fn read_view_with_mode(
        self: Arc<Self>,
        admin: bool,
        canonical_v1: bool,
        req: Request,
    ) -> Response {
        #[derive(Debug, Clone, Default, Deserialize)]
        #[serde(deny_unknown_fields)]
        struct ReadWireReq {
            #[serde(rename = "userId", default)]
            user_id: String,
            #[serde(rename = "key", default)]
            key: String,
            #[serde(rename = "id", default)]
            id: String,
            #[serde(rename = "scope", default)]
            scope: Scope,
            #[serde(rename = "node", default)]
            node: String,
            #[serde(rename = "path", default)]
            path_field: String,
            #[serde(rename = "version", default)]
            version: String,
            #[serde(rename = "generation", default)]
            generation: i64,
            #[serde(rename = "cursor", default)]
            cursor: String,
            #[serde(rename = "offset", default)]
            offset: Option<isize>,
            #[serde(rename = "ifVersion", default)]
            if_version: String,
            #[serde(rename = "sourceDetail", default)]
            source_detail: String,
            #[serde(rename = "consumerId", default)]
            consumer_id: String,
            #[serde(rename = "windowId", default)]
            window_id: String,
        }

        let path = req.uri().path().to_string();
        let (parts, parsed) = match decode_view_request::<ReadWireReq>(req).await {
            Ok(p) => p,
            Err(resp) => return resp,
        };
        let mut owner = ViewOwner {
            user_id: parsed.user_id,
            key: parsed.key,
        };
        if let Err(resp) = self.resolve_owner(&parts.extensions, &mut owner) {
            return resp;
        }
        if canonical_v1 && parsed.offset.is_some() {
            return view_error(&WorkspaceError::View(ViewError::InvalidCursor));
        }
        let node = if !parsed.node.is_empty() {
            parsed.node
        } else {
            parsed.path_field
        };
        let mut read_req = ReadViewRequest {
            id: parsed.id,
            scope: parsed.scope,
            node,
            version: parsed.version,
            generation: parsed.generation,
            cursor: parsed.cursor,
            offset: 0,
            if_version: parsed.if_version,
            source_detail: parsed.source_detail,
            consumer_id: parsed.consumer_id,
            window_id: parsed.window_id,
            search_policy: String::new(),
            required_policy_version: String::new(),
            current_mask: None,
            current_build_signature: None,
            use_byte_cursor: false,
            include_delivery_digest: !self.aml_compat && canonical_v1,
        };
        if canonical_v1 {
            read_req.use_byte_cursor = true;
            if read_req.source_detail.is_empty() {
                read_req.source_detail = "summary".to_string();
            }
        } else if let Some(off) = parsed.offset {
            if off < 0 {
                return view_error(&WorkspaceError::View(ViewError::InvalidCursor));
            }
            read_req.offset = off as usize;
        }

        let me = Arc::clone(&self);
        self.with_views(admin, &path, owner, false, false, move |_ctx, v, _user| {
            read_req.search_policy = me.view_search_policy();
            if !me.aml_compat {
                read_req.required_policy_version = CURRENT_DELIVERY_POLICY_VERSION.to_string();
                read_req.current_mask = Some(me.current_safety_mask());
                read_req.current_build_signature = Some(me.build_signature_fn());
            }
            let page = v.read(read_req)?;
            Ok(serde_json::to_value(page).unwrap_or(JsonValue::Null))
        })
        .await
    }

    pub async fn list_views_with_mode(
        self: Arc<Self>,
        admin: bool,
        canonical_v1: bool,
        req: Request,
    ) -> Response {
        #[derive(Debug, Clone, Default, Deserialize)]
        #[serde(deny_unknown_fields)]
        struct ListWireReq {
            #[serde(rename = "userId", default)]
            user_id: String,
            #[serde(rename = "key", default)]
            key: String,
            #[serde(rename = "allScopes", default)]
            all_scopes: bool,
            #[serde(rename = "scope", default)]
            scope: Scope,
            #[serde(rename = "after", default)]
            after: String,
            #[serde(rename = "limit", default)]
            limit: isize,
        }

        let path = req.uri().path().to_string();
        let (parts, parsed) = match decode_view_request::<ListWireReq>(req).await {
            Ok(p) => p,
            Err(resp) => return resp,
        };
        if parsed.limit < 0 {
            return view_error(&WorkspaceError::View(ViewError::Invalid));
        }
        let mut owner = ViewOwner {
            user_id: parsed.user_id,
            key: parsed.key,
        };
        if let Err(resp) = self.resolve_owner(&parts.extensions, &mut owner) {
            return resp;
        }
        let bound_tok = parts.extensions.get::<BoundUserToken>().is_some();
        if parsed.all_scopes && !admin && !canonical_v1 && !bound_tok {
            return view_error(&WorkspaceError::View(ViewError::Invalid));
        }

        let mut list_req = ListViewsRequest {
            all_scopes: parsed.all_scopes,
            scope: parsed.scope,
            after: parsed.after,
            limit: parsed.limit as usize,
            ..Default::default()
        };
        let me = Arc::clone(&self);
        self.with_views(admin, &path, owner, false, true, move |_ctx, v, _user| {
            if !me.aml_compat && canonical_v1 {
                list_req.enrich_product_metadata = true;
                list_req.search_policy = me.view_search_policy();
                list_req.required_policy_version = CURRENT_DELIVERY_POLICY_VERSION.to_string();
                list_req.current_mask = Some(me.current_safety_mask());
                list_req.current_build_signature = Some(me.build_signature_fn());
            }
            let out = v.list(list_req)?;
            Ok(serde_json::to_value(out).unwrap_or(JsonValue::Null))
        })
        .await
    }

    pub async fn list_views_get_with_mode(
        self: Arc<Self>,
        admin: bool,
        canonical_v1: bool,
        req: Request,
    ) -> Response {
        let path = req.uri().path().to_string();
        let multi = parse_multi_query_params(req.uri().query().unwrap_or(""));
        let first_val = |k: &str| -> String {
            multi
                .get(k)
                .and_then(|v| v.first())
                .cloned()
                .unwrap_or_default()
        };
        let mut owner = ViewOwner {
            user_id: first_val("userId"),
            key: first_val("key"),
        };
        if let Err(resp) = self.resolve_owner(req.extensions(), &mut owner) {
            return resp;
        }
        let mut list_req = ListViewsRequest {
            after: first_val("after"),
            ..Default::default()
        };
        let raw_limit = first_val("limit");
        if !raw_limit.is_empty() {
            let Ok(n) = raw_limit.parse::<isize>() else {
                return view_error(&WorkspaceError::View(ViewError::Invalid));
            };
            if n < 0 {
                return view_error(&WorkspaceError::View(ViewError::Invalid));
            }
            list_req.limit = n as usize;
        }
        let raw_all = first_val("allScopes");
        if !raw_all.is_empty() {
            let Ok(b) = raw_all.parse::<bool>() else {
                return view_error(&WorkspaceError::View(ViewError::Invalid));
            };
            list_req.all_scopes = b;
        }
        if let Some(src_ids) = multi.get("sourceId").filter(|v| !v.is_empty()) {
            list_req.scope.source_ids = src_ids.clone();
        } else {
            let csv = first_val("sourceIds");
            if !csv.is_empty() {
                list_req.scope.source_ids = csv.split(',').map(|s| s.to_string()).collect();
            }
        }
        let bound_tok = req.extensions().get::<BoundUserToken>().is_some();
        if list_req.all_scopes && !admin && !canonical_v1 && !bound_tok {
            return view_error(&WorkspaceError::View(ViewError::Invalid));
        }

        let me = Arc::clone(&self);
        self.with_views(admin, &path, owner, false, true, move |_ctx, v, _user| {
            if !me.aml_compat && canonical_v1 {
                list_req.enrich_product_metadata = true;
                list_req.search_policy = me.view_search_policy();
                list_req.required_policy_version = CURRENT_DELIVERY_POLICY_VERSION.to_string();
                list_req.current_mask = Some(me.current_safety_mask());
                list_req.current_build_signature = Some(me.build_signature_fn());
            }
            let out = v.list(list_req)?;
            Ok(serde_json::to_value(out).unwrap_or(JsonValue::Null))
        })
        .await
    }

    pub async fn delete_view(self: Arc<Self>, admin: bool, req: Request) -> Response {
        #[derive(Debug, Clone, Default, Deserialize)]
        #[serde(deny_unknown_fields)]
        struct DeleteWireReq {
            #[serde(rename = "userId", default)]
            user_id: String,
            #[serde(rename = "key", default)]
            key: String,
            #[serde(rename = "id", default)]
            id: String,
            #[serde(rename = "scope", default)]
            scope: Scope,
            #[serde(rename = "expectedRevision", default)]
            expected_revision: String,
        }

        let path = req.uri().path().to_string();
        let (parts, parsed) = match decode_view_request::<DeleteWireReq>(req).await {
            Ok(p) => p,
            Err(resp) => return resp,
        };
        let mut owner = ViewOwner {
            user_id: parsed.user_id,
            key: parsed.key,
        };
        if let Err(resp) = self.resolve_owner(&parts.extensions, &mut owner) {
            return resp;
        }
        let del_req = DeleteViewRequest {
            id: parsed.id,
            scope: parsed.scope,
            expected_revision: parsed.expected_revision,
        };
        self.with_views(admin, &path, owner, false, false, move |_ctx, v, user| {
            let _vwguard = user.view_writes.write();
            v.delete(del_req)?;
            Ok(json!({ "deleted": true }))
        })
        .await
    }

    pub async fn delete_view_by_id(
        self: Arc<Self>,
        admin: bool,
        AxumPath(id): AxumPath<String>,
        req: Request,
    ) -> Response {
        #[derive(Debug, Clone, Default, Deserialize)]
        #[serde(deny_unknown_fields)]
        struct DeleteBodyReq {
            #[serde(rename = "userId", default)]
            user_id: String,
            #[serde(rename = "key", default)]
            key: String,
            #[serde(rename = "id", default)]
            id: String,
            #[serde(rename = "scope", default)]
            scope: Scope,
            #[serde(rename = "expectedRevision", default)]
            expected_revision: String,
        }

        let path = req.uri().path().to_string();
        let raw_query = req.uri().query().unwrap_or("").to_string();
        let (parts, body) = req.into_parts();
        let raw_bytes = match axum::body::to_bytes(body, 16 << 20).await {
            Ok(b) => b,
            Err(_) => {
                return write_json(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    &json!({
                        "error": "View request exceeds 16 MiB",
                        "code": "invalid_view",
                    }),
                )
            }
        };
        let mut parsed = if raw_bytes.iter().all(|b| b.is_ascii_whitespace()) {
            DeleteBodyReq::default()
        } else {
            match decode_strict::<DeleteBodyReq>(&raw_bytes) {
                Ok(p) => p,
                Err(_) => return view_error(&WorkspaceError::View(ViewError::Invalid)),
            }
        };

        let multi = parse_multi_query_params(&raw_query);
        let first_val = |k: &str| -> String {
            multi
                .get(k)
                .and_then(|v| v.first())
                .cloned()
                .unwrap_or_default()
        };
        if parsed.user_id.is_empty() {
            parsed.user_id = first_val("userId");
        }
        if parsed.key.is_empty() {
            parsed.key = first_val("key");
        }
        let mut owner = ViewOwner {
            user_id: parsed.user_id,
            key: parsed.key,
        };
        if let Err(resp) = self.resolve_owner(&parts.extensions, &mut owner) {
            return resp;
        }
        if parsed.expected_revision.is_empty() {
            parsed.expected_revision = first_val("expectedRevision");
        }
        if parsed.scope.source_ids.is_empty() {
            if let Some(srcs) = multi.get("sourceId").filter(|v| !v.is_empty()) {
                parsed.scope = Scope {
                    source_ids: srcs.clone(),
                    ..Default::default()
                };
            } else {
                let csv = first_val("sourceIds");
                if !csv.is_empty() {
                    parsed.scope = Scope {
                        source_ids: csv.split(',').map(|s| s.to_string()).collect(),
                        ..Default::default()
                    };
                }
            }
        }
        if !parsed.id.is_empty() && parsed.id != id {
            return view_error(&WorkspaceError::View(ViewError::Invalid));
        }
        let del_req = DeleteViewRequest {
            id,
            scope: parsed.scope,
            expected_revision: parsed.expected_revision,
        };
        self.with_views(admin, &path, owner, false, false, move |_ctx, v, user| {
            let _vwguard = user.view_writes.write();
            v.delete(del_req)?;
            Ok(json!({ "deleted": true }))
        })
        .await
    }

    pub async fn list_view_versions(self: Arc<Self>, admin: bool, req: Request) -> Response {
        #[derive(Debug, Clone, Default, Deserialize)]
        #[serde(deny_unknown_fields)]
        struct VersionsWireReq {
            #[serde(rename = "userId", default)]
            user_id: String,
            #[serde(rename = "key", default)]
            key: String,
            #[serde(rename = "id", default)]
            id: String,
            #[serde(rename = "scope", default)]
            scope: Scope,
        }

        let path = req.uri().path().to_string();
        let (parts, parsed) = match decode_view_request::<VersionsWireReq>(req).await {
            Ok(p) => p,
            Err(resp) => return resp,
        };
        let mut owner = ViewOwner {
            user_id: parsed.user_id,
            key: parsed.key,
        };
        if let Err(resp) = self.resolve_owner(&parts.extensions, &mut owner) {
            return resp;
        }
        self.with_views(admin, &path, owner, false, false, move |_ctx, v, _user| {
            let out = v.list_versions(&parsed.id, parsed.scope)?;
            Ok(serde_json::to_value(out).unwrap_or(JsonValue::Null))
        })
        .await
    }
}
