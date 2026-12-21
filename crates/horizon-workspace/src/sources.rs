use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::Request;
use axum::http::{Method, StatusCode};
use axum::response::Response;
use horizon_llm::CallContext;
use horizon_safety::mask;
use horizon_store::{
    encode_request_digest, valid_source_id, AppendStreamRequest, AttachRecordsRequest,
    OperationStatus, PutSourceDocumentRequest, RegisterSourceRequest, Scope, SessionPosition,
    Source, SourceAttachment, SourceDocument, SourceList, StoreError, SyncDocumentDelete,
    SyncSourceRequest, SyncSourceResult, WriteReceipt, WriteReceiptSpec, EMPTY_REVISION,
    TARGET_SOURCE_ATTACH, TARGET_SOURCE_CONSOLIDATE, TARGET_SOURCE_PUT, TARGET_SOURCE_SEARCH,
    TARGET_SOURCE_SYNC,
};
use horizon_view::{
    verify_snapshot_deliverable, ViewSearchItem, ViewSearchSnapshot, ViewSpec,
    CURRENT_DELIVERY_POLICY_VERSION,
};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as JsonValue};

use crate::error::{
    op_security_fence_from_err, redact_reason_from_payload, source_error, write_json,
    write_raw_json, WorkspaceError,
};
use crate::intel_bridge::{
    ConsolidateRequest, Message, ReadRequest, RetrieveError, RetrieveView,
};
use crate::items::{block_id, search_items, SearchItem};
use crate::metrics::{ROUTE_OTHER, ROUTE_SEARCH};
use crate::middleware::RequestInfo;
use crate::operations::{
    canonical_request_digest, check_op_runner_healthy, read_strict_body, with_step_kind_override,
    OpHooks, OpResultValue, OpRunner,
};
use crate::private_files::decode_strict;
use crate::registry::{UserEntry, UserHold};
use crate::server::{ConsolidationMode, Server, MAX_CONSOLIDATE_CALLS};
use crate::stores::{is_user_key, parse_url_query};
use crate::v1_records::{
    to_v1_manifest, to_v1_record_list, to_v1_source, to_v1_source_list, to_v1_source_record,
    to_v1_sync_result, SourceRequest, V1SourceRequest,
};

pub enum SourceActionOutput {
    Value(JsonValue),
    Raw(Vec<u8>),
}

#[derive(Serialize)]
struct CanonicalSessionPos<'a> {
    session: &'a str,
    #[serde(skip_serializing_if = "str::is_empty")]
    turn: &'a str,
    ordinal: i32,
}

impl<'a> From<&'a SessionPosition> for CanonicalSessionPos<'a> {
    fn from(p: &'a SessionPosition) -> Self {
        Self {
            session: &p.session,
            turn: &p.turn,
            ordinal: p.ordinal,
        }
    }
}

#[derive(Serialize)]
struct CanonicalPutSourceDocument<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    position: Option<CanonicalSessionPos<'a>>,
    #[serde(rename = "sourceId")]
    source_id: &'a str,
    id: &'a str,
    #[serde(skip_serializing_if = "str::is_empty")]
    role: &'a str,
    #[serde(skip_serializing_if = "str::is_empty")]
    title: &'a str,
    content: &'a str,
    #[serde(skip_serializing_if = "str::is_empty")]
    locator: &'a str,
    #[serde(rename = "eventAt", skip_serializing_if = "str::is_empty")]
    event_at: &'a str,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    supersedes: &'a [String],
    #[serde(rename = "ifVersion", skip_serializing_if = "str::is_empty")]
    if_version: &'a str,
    #[serde(rename = "syntheticOrigin", skip_serializing_if = "str::is_empty")]
    synthetic_origin: &'a str,
}

impl<'a> From<&'a PutSourceDocumentRequest> for CanonicalPutSourceDocument<'a> {
    fn from(d: &'a PutSourceDocumentRequest) -> Self {
        Self {
            position: d.position.as_ref().map(CanonicalSessionPos::from),
            source_id: &d.source_id,
            id: &d.id,
            role: &d.role,
            title: &d.title,
            content: &d.content,
            locator: &d.locator,
            event_at: &d.event_at,
            supersedes: &d.supersedes,
            if_version: &d.if_version,
            synthetic_origin: &d.synthetic_origin,
        }
    }
}

#[derive(Serialize)]
struct CanonicalSyncDelete<'a> {
    id: &'a str,
    #[serde(rename = "ifVersion", skip_serializing_if = "str::is_empty")]
    if_version: &'a str,
}

impl<'a> From<&'a SyncDocumentDelete> for CanonicalSyncDelete<'a> {
    fn from(d: &'a SyncDocumentDelete) -> Self {
        Self {
            id: &d.id,
            if_version: &d.if_version,
        }
    }
}

#[derive(Serialize)]
struct CanonicalSourcePutPayload<'a> {
    content: &'a str,
    #[serde(rename = "eventAt")]
    event_at: &'a str,
    id: &'a str,
    #[serde(rename = "ifVersion")]
    if_version: &'a str,
    locator: &'a str,
    role: &'a str,
    route: &'static str,
    #[serde(rename = "sourceId")]
    source_id: &'a str,
    supersedes: Option<&'a [String]>,
    title: &'a str,
}

#[derive(Serialize)]
struct CanonicalSourceSyncPayload<'a> {
    deletes: Option<Vec<CanonicalSyncDelete<'a>>>,
    route: &'static str,
    #[serde(rename = "sourceId")]
    source_id: &'a str,
    upserts: Option<Vec<CanonicalPutSourceDocument<'a>>>,
}

#[derive(Serialize)]
struct CanonicalSourceAttachPayload<'a> {
    #[serde(rename = "attachmentId")]
    attachment_id: &'a str,
    mandatory: bool,
    #[serde(rename = "originSourceId")]
    origin_source_id: &'a str,
    #[serde(rename = "recordIds")]
    record_ids: Option<&'a [String]>,
    #[serde(rename = "revokeAttachmentId")]
    revoke_attachment_id: &'a str,
    route: &'static str,
    #[serde(rename = "supersedesId")]
    supersedes_id: &'a str,
    #[serde(rename = "targetSourceId")]
    target_source_id: &'a str,
}

#[derive(Serialize)]
struct CanonicalSourceConsolidatePayload<'a> {
    #[serde(
        rename = "allowNewEmbedding",
        skip_serializing_if = "std::ops::Not::not"
    )]
    allow_new_embedding: bool,
    route: &'static str,
    #[serde(rename = "sourceId")]
    source_id: &'a str,
    #[serde(rename = "throughRevision")]
    through_revision: &'a str,
}

#[derive(Serialize)]
struct CanonicalSourceSearchPayload<'a> {
    question: &'a str,
    route: &'static str,
    #[serde(rename = "sourceIds")]
    source_ids: Vec<String>,
    #[serde(rename = "topK")]
    top_k: usize,
}

impl Server {
    pub async fn source_request_with_mode(
        self: Arc<Self>,
        admin: bool,
        action: &'static str,
        canonical_v1: bool,
        req: Request,
    ) -> Response {
        let mut sreq: SourceRequest;
        let extensions: axum::http::Extensions;

        if req.method() == Method::GET && action == "list" {
            let query_map = parse_url_query(req.uri().query().unwrap_or(""));
            extensions = req.extensions().clone();
            sreq = SourceRequest {
                user_id: query_map.get("userId").cloned().unwrap_or_default(),
                key: query_map.get("key").cloned().unwrap_or_default(),
                ..Default::default()
            };
        } else if canonical_v1 {
            let Ok((parts, v1_req)) = read_strict_body::<V1SourceRequest>(req, 16 << 20).await
            else {
                return source_error(
                    action,
                    &WorkspaceError::Store(StoreError::source_invalid()),
                );
            };
            extensions = parts.extensions;
            sreq = v1_req.to_internal_request();
        } else {
            let (parts, body) = req.into_parts();
            let Ok(raw) = axum::body::to_bytes(body, 16 << 20).await else {
                return source_error(
                    action,
                    &WorkspaceError::Store(StoreError::source_invalid()),
                );
            };
            let Ok(mut parsed) = decode_strict::<SourceRequest>(&raw) else {
                return source_error(
                    action,
                    &WorkspaceError::Store(StoreError::source_invalid()),
                );
            };
            if let Ok(JsonValue::Object(ref obj)) = serde_json::from_slice::<JsonValue>(&raw) {
                parsed.upserts_present = obj.get("upserts").is_some_and(|v| !v.is_null());
                parsed.deletes_present = obj.get("deletes").is_some_and(|v| !v.is_null());
                parsed.record_ids_present = obj.get("recordIds").is_some_and(|v| !v.is_null());
                parsed.doc_supersedes_present = obj
                    .get("document")
                    .and_then(|d| d.get("supersedes"))
                    .is_some_and(|v| !v.is_null());
            }
            extensions = parts.extensions;
            sreq = parsed;
        }

        let mut owner = sreq.owner();
        if let Err(resp) = self.resolve_owner(&extensions, &mut owner) {
            return resp;
        }
        sreq.set_owner(owner.clone());

        if (!owner.key.is_empty()
            && (!admin || !is_user_key(&owner.key) || !owner.user_id.is_empty()))
            || (owner.key.is_empty()
                && (owner.user_id.trim().is_empty() || owner.user_id.len() > 512))
        {
            return source_error(
                action,
                &WorkspaceError::Store(StoreError::source_invalid()),
            );
        }

        let req_info = extensions.get::<RequestInfo>().cloned();
        let me = Arc::clone(&self);
        tokio::task::spawn_blocking(move || {
            let timeout = me.search_timeout.max(Duration::from_secs(30));
            let (ctx, _cancel) = CallContext::background().with_timeout(timeout);
            let acq = if !sreq.key.is_empty() {
                me.users.acquire_key(&ctx, &sreq.key, false)
            } else {
                me.users
                    .acquire(&ctx, &sreq.user_id, action == "register")
            };
            let user = match acq {
                Ok(Some(u)) => UserHold::new(Arc::clone(&me.users), u),
                Ok(None) => {
                    if action == "list" {
                        let empty = SourceList {
                            sources: Vec::new(),
                            revision: EMPTY_REVISION.to_string(),
                        };
                        if canonical_v1 {
                            return write_json(StatusCode::OK, &to_v1_source_list(&empty));
                        } else {
                            return write_json(StatusCode::OK, &empty);
                        }
                    }
                    return source_error(
                        action,
                        &WorkspaceError::Store(StoreError::SourceNotFound),
                    );
                }
                Err(e) => {
                    return source_error(action, &WorkspaceError::from_registry_err(e));
                }
            };

            if let Some(info) = &req_info {
                info.name_user(user.key());
            }

            match me.source_action(&ctx, &user.entry, action, sreq, canonical_v1) {
                Ok(SourceActionOutput::Raw(raw)) => write_raw_json(StatusCode::OK, raw),
                Ok(SourceActionOutput::Value(val)) => write_json(StatusCode::OK, &val),
                Err(e) => source_error(action, &e),
            }
        })
        .await
        .unwrap_or_else(|_| {
            source_error(
                action,
                &WorkspaceError::Other("source action panicked".into()),
            )
        })
    }

    pub fn source_action(
        self: &Arc<Self>,
        ctx: &CallContext,
        user: &Arc<UserEntry>,
        action: &str,
        req: SourceRequest,
        canonical_v1: bool,
    ) -> Result<SourceActionOutput, WorkspaceError> {
        match action {
            "register" => {
                let Some(src_spec) = req.source else {
                    return Err(WorkspaceError::Store(StoreError::source_invalid()));
                };
                let out = {
                    let _wg = user.writes.lock();
                    user.agent().register_source(RegisterSourceRequest {
                        spec: src_spec,
                        if_version: req.if_version,
                    })?
                };
                if out.spec.consolidation == "background" {
                    if let Some(ref sched) = self.sched {
                        sched.notify(user.key(), 0);
                    }
                }
                if canonical_v1 {
                    Ok(SourceActionOutput::Value(
                        serde_json::to_value(to_v1_source(&out)).unwrap_or(JsonValue::Null),
                    ))
                } else {
                    Ok(SourceActionOutput::Value(
                        serde_json::to_value(out).unwrap_or(JsonValue::Null),
                    ))
                }
            }
            "list" => {
                let out = user.agent().list_sources()?;
                if canonical_v1 {
                    Ok(SourceActionOutput::Value(to_v1_source_list(&out)))
                } else {
                    Ok(SourceActionOutput::Value(
                        serde_json::to_value(out).unwrap_or(JsonValue::Null),
                    ))
                }
            }
            "status" => {
                let out = user.agent().get_source(&req.source_id)?;
                if canonical_v1 {
                    Ok(SourceActionOutput::Value(
                        serde_json::to_value(to_v1_source(&out)).unwrap_or(JsonValue::Null),
                    ))
                } else {
                    Ok(SourceActionOutput::Value(
                        serde_json::to_value(out).unwrap_or(JsonValue::Null),
                    ))
                }
            }
            "records" | "documents" => {
                let out = user.agent().list_source_documents_page(
                    &req.source_id,
                    &req.after,
                    req.limit,
                )?;
                if canonical_v1 {
                    Ok(SourceActionOutput::Value(to_v1_record_list(&out)))
                } else {
                    Ok(SourceActionOutput::Value(
                        serde_json::to_value(out).unwrap_or(JsonValue::Null),
                    ))
                }
            }
            "get" => {
                let out = user
                    .agent()
                    .get_source_document(&req.source_id, &req.document_id)?;
                if canonical_v1 {
                    Ok(SourceActionOutput::Value(
                        serde_json::to_value(to_v1_source_record(&out))
                            .unwrap_or(JsonValue::Null),
                    ))
                } else {
                    Ok(SourceActionOutput::Value(
                        serde_json::to_value(out).unwrap_or(JsonValue::Null),
                    ))
                }
            }
            "put" => {
                let Some(mut doc_req) = req.document else {
                    return Err(WorkspaceError::Store(StoreError::source_invalid()));
                };
                let op_id = req.op_id.trim().to_string();
                let client_digest = req.request_digest.trim().to_string();
                if op_id.len() > 256 || client_digest.len() > 512 {
                    return Err(WorkspaceError::Store(StoreError::source_invalid()));
                }
                if !op_id.is_empty() {
                    let supersedes_opt = if req.doc_supersedes_present || !doc_req.supersedes.is_empty() {
                        Some(doc_req.supersedes.as_slice())
                    } else {
                        None
                    };
                    let canonical_payload = CanonicalSourcePutPayload {
                        content: &doc_req.content,
                        event_at: &doc_req.event_at,
                        id: &doc_req.id,
                        if_version: &doc_req.if_version,
                        locator: &doc_req.locator,
                        role: &doc_req.role,
                        route: "source_put",
                        source_id: &doc_req.source_id,
                        supersedes: supersedes_opt,
                        title: &doc_req.title,
                    };
                    let encoded_digest = encode_request_digest(
                        &client_digest,
                        &canonical_request_digest(&canonical_payload),
                    );
                    doc_req.receipt = Some(WriteReceiptSpec {
                        op_id,
                        action: TARGET_SOURCE_PUT.to_string(),
                        source_id: doc_req.source_id.clone(),
                        request_digest: encoded_digest,
                        build_response: None,
                        committed: WriteReceipt::default(),
                        replayed: false,
                    });
                    doc_req.build_response = Some(Arc::new(
                        move |doc: &SourceDocument, _rev: &str, _rid: &str| {
                            if canonical_v1 {
                                serde_json::to_string(&to_v1_source_record(doc))
                                    .unwrap_or_default()
                            } else {
                                serde_json::to_string(doc).unwrap_or_default()
                            }
                        },
                    ));
                }
                let _wguard = user.lock_writes();
                let out = self.put_source(user, &mut doc_req)?;
                if let Some(ref rspec) = doc_req.receipt {
                    if rspec.replayed {
                        return Ok(SourceActionOutput::Raw(
                            rspec.committed.response_json.clone().into_bytes(),
                        ));
                    }
                }
                if canonical_v1 {
                    Ok(SourceActionOutput::Value(
                        serde_json::to_value(to_v1_source_record(&out))
                            .unwrap_or(JsonValue::Null),
                    ))
                } else {
                    Ok(SourceActionOutput::Value(
                        serde_json::to_value(out).unwrap_or(JsonValue::Null),
                    ))
                }
            }
            "sync" => {
                let op_id = req.op_id.trim().to_string();
                let client_digest = req.request_digest.trim().to_string();
                if op_id.len() > 256 || client_digest.len() > 512 {
                    return Err(WorkspaceError::Store(StoreError::source_invalid()));
                }
                let mut sync_req = SyncSourceRequest {
                    source_id: req.source_id.clone(),
                    upserts: req.upserts,
                    deletes: req.deletes,
                    auto_create_source: None,
                    receipt: None,
                    build_response: None,
                };
                if !op_id.is_empty() {
                    let upserts_opt = if req.upserts_present || !sync_req.upserts.is_empty() {
                        Some(
                            sync_req
                                .upserts
                                .iter()
                                .map(CanonicalPutSourceDocument::from)
                                .collect(),
                        )
                    } else {
                        None
                    };
                    let deletes_opt = if req.deletes_present || !sync_req.deletes.is_empty() {
                        Some(
                            sync_req
                                .deletes
                                .iter()
                                .map(CanonicalSyncDelete::from)
                                .collect(),
                        )
                    } else {
                        None
                    };
                    let canonical_payload = CanonicalSourceSyncPayload {
                        deletes: deletes_opt,
                        route: "source_sync",
                        source_id: &sync_req.source_id,
                        upserts: upserts_opt,
                    };
                    let encoded_digest = encode_request_digest(
                        &client_digest,
                        &canonical_request_digest(&canonical_payload),
                    );
                    sync_req.receipt = Some(WriteReceiptSpec {
                        op_id,
                        action: TARGET_SOURCE_SYNC.to_string(),
                        source_id: req.source_id.clone(),
                        request_digest: encoded_digest,
                        build_response: None,
                        committed: WriteReceipt::default(),
                        replayed: false,
                    });
                    sync_req.build_response = Some(Arc::new(
                        move |res: &SyncSourceResult, _rev: &str, _rid: &str| {
                            if canonical_v1 {
                                serde_json::to_string(&to_v1_sync_result(res)).unwrap_or_default()
                            } else {
                                serde_json::to_string(res).unwrap_or_default()
                            }
                        },
                    ));
                }
                let _wguard = user.lock_writes();
                let res = user.store().sync_source_documents(
                    user.agent().overlay().map(|v| v.as_ref()),
                    &mut sync_req,
                )?;
                if let Some(ref rspec) = sync_req.receipt {
                    if rspec.replayed {
                        return Ok(SourceActionOutput::Raw(
                            rspec.committed.response_json.clone().into_bytes(),
                        ));
                    }
                }
                if !res.deleted.is_empty() || res.upserted.iter().any(|d| d.generation > 1) {
                    let _ = user.store().redact_operation_cache_payloads(
                        "source_replaced",
                        std::slice::from_ref(&req.source_id),
                        false,
                    );
                }
                if res.source.spec.consolidation == "background" && res.total_bytes > 0 {
                    if let Some(ref sched) = self.sched {
                        sched.notify(user.key(), res.total_bytes);
                    }
                }
                if !res.upserted.is_empty() || !res.deleted.is_empty() {
                    self.emit_source_updated(user, &req.source_id, Vec::new());
                }
                if canonical_v1 {
                    Ok(SourceActionOutput::Value(to_v1_sync_result(&res)))
                } else {
                    Ok(SourceActionOutput::Value(
                        serde_json::to_value(res).unwrap_or(JsonValue::Null),
                    ))
                }
            }
            "delete" => {
                let _wguard = user.lock_writes();
                let reason = if req.document_id.trim().is_empty() {
                    user.agent().delete_source(&req.source_id, &req.if_version)?;
                    "source_deleted"
                } else {
                    user.agent().delete_source_document(
                        &req.source_id,
                        &req.document_id,
                        &req.if_version,
                    )?;
                    "source_replaced"
                };
                let _ = user.store().redact_operation_cache_payloads(
                    reason,
                    std::slice::from_ref(&req.source_id),
                    false,
                );
                self.emit_source_updated(user, &req.source_id, Vec::new());
                Ok(SourceActionOutput::Value(json!({ "deleted": true })))
            }
            "consolidate" => {
                let raw = self.consolidate_source_op(ctx, user, &req, canonical_v1)?;
                Ok(SourceActionOutput::Raw(raw))
            }
            "search" => {
                let raw = self.search_source_op(ctx, user, &req)?;
                Ok(SourceActionOutput::Raw(raw))
            }
            "manifest" => {
                let out = user.store().get_source_manifest(
                    user.agent().overlay().map(|v| v.as_ref()),
                    &req.source_id,
                )?;
                if canonical_v1 {
                    Ok(SourceActionOutput::Value(to_v1_manifest(&out)))
                } else {
                    Ok(SourceActionOutput::Value(
                        serde_json::to_value(out).unwrap_or(JsonValue::Null),
                    ))
                }
            }
            "append" => {
                let exp_bytes = req.expected_bytes.unwrap_or(0);
                let op_id = req.op_id.trim().to_string();
                let client_digest = req.request_digest.trim().to_string();
                let data_len = req.data.len() as i64;
                let _wguard = user.lock_writes();
                let res = user.store().append_source_stream(
                    user.agent().overlay().map(|v| v.as_ref()),
                    AppendStreamRequest {
                        source_id: req.source_id.clone(),
                        stream_id: req.stream_id,
                        format: req.format,
                        expected_bytes: exp_bytes,
                        expected_prefix_digest: req.expected_prefix_digest,
                        op_id,
                        request_digest: client_digest,
                        title: req.title,
                        locator: req.locator,
                        event_at: req.event_at,
                        data: req.data,
                    },
                )?;
                if res.source.spec.consolidation == "background" && data_len > 0 {
                    if let Some(ref sched) = self.sched {
                        sched.notify(user.key(), data_len);
                    }
                }
                self.emit_source_updated(user, &req.source_id, Vec::new());
                Ok(SourceActionOutput::Value(
                    serde_json::to_value(res).unwrap_or(JsonValue::Null),
                ))
            }
            "attach-records" => {
                let mut target_id = req.target_source_id.trim().to_string();
                if target_id.is_empty() {
                    target_id = req.source_id.clone();
                }
                let op_id = req.op_id.trim().to_string();
                let client_digest = req.request_digest.trim().to_string();
                if op_id.len() > 256 || client_digest.len() > 512 {
                    return Err(WorkspaceError::Store(StoreError::source_invalid()));
                }
                let mandatory = req.mandatory.unwrap_or(true);
                let mut att_req = AttachRecordsRequest {
                    target_source_id: target_id.clone(),
                    origin_source_id: req.origin_source_id.clone(),
                    record_ids: req.record_ids.clone(),
                    attachment_id: req.attachment_id.clone(),
                    mandatory,
                    supersedes_id: req.supersedes_id.clone(),
                    revoke_attachment_id: req.revoke_attachment_id.clone(),
                    receipt: None,
                    build_response: None,
                };
                if !op_id.is_empty() {
                    let rec_ids_opt = if req.record_ids_present || !req.record_ids.is_empty() {
                        Some(req.record_ids.as_slice())
                    } else {
                        None
                    };
                    let canonical_payload = CanonicalSourceAttachPayload {
                        attachment_id: req.attachment_id.trim(),
                        mandatory,
                        origin_source_id: req.origin_source_id.trim(),
                        record_ids: rec_ids_opt,
                        revoke_attachment_id: req.revoke_attachment_id.trim(),
                        route: "source_attach_records",
                        supersedes_id: req.supersedes_id.trim(),
                        target_source_id: &target_id,
                    };
                    let encoded_digest = encode_request_digest(
                        &client_digest,
                        &canonical_request_digest(&canonical_payload),
                    );
                    att_req.receipt = Some(WriteReceiptSpec {
                        op_id,
                        action: TARGET_SOURCE_ATTACH.to_string(),
                        source_id: target_id.clone(),
                        request_digest: encoded_digest,
                        build_response: None,
                        committed: WriteReceipt::default(),
                        replayed: false,
                    });
                    att_req.build_response = Some(Arc::new(
                        move |atts: &[SourceAttachment], _rev: &str, _rid: &str| {
                            serde_json::to_string(&json!({ "attachments": atts }))
                                .unwrap_or_default()
                        },
                    ));
                }
                let _wguard = user.lock_writes();
                let atts = user.store().attach_source_records(&mut att_req)?;
                if let Some(ref rspec) = att_req.receipt {
                    if rspec.replayed {
                        return Ok(SourceActionOutput::Raw(
                            rspec.committed.response_json.clone().into_bytes(),
                        ));
                    }
                }
                self.emit_source_updated(user, &target_id, Vec::new());
                Ok(SourceActionOutput::Value(json!({ "attachments": atts })))
            }
            _ => Err(WorkspaceError::Store(StoreError::source_invalid())),
        }
    }

    pub fn consolidate_source_op(
        self: &Arc<Self>,
        ctx: &CallContext,
        user: &Arc<UserEntry>,
        req: &SourceRequest,
        canonical_v1: bool,
    ) -> Result<Vec<u8>, WorkspaceError> {
        if !valid_source_id(&req.source_id) {
            return Err(WorkspaceError::Store(StoreError::source_invalid()));
        }
        if !self.has_models() {
            return Err(WorkspaceError::Retrieve(RetrieveError::NoModelConfigured));
        }
        let op_id = req.op_id.trim().to_string();
        let client_digest = req.request_digest.trim().to_string();

        if self.aml_compat && op_id.is_empty() {
            let _permit =
                self.acquire_gate_slot_sync(ctx, ROUTE_OTHER, self.search_gate.as_ref())?;
            let Some(ref sched) = self.sched else {
                return Err(WorkspaceError::Store(StoreError::SourceConflict));
            };
            let out = {
                let _wg = user.writes.lock();
                user.agent()
                    .request_source_consolidation(&req.source_id, &req.through_revision)?
            };
            sched.notify(user.key(), 0);
            return Ok(serde_json::to_vec(&out).unwrap_or_default());
        }

        let canonical_payload = CanonicalSourceConsolidatePayload {
            allow_new_embedding: req.allow_new_embedding,
            route: "source_consolidate",
            source_id: &req.source_id,
            through_revision: &req.through_revision,
        };

        let sid = req.source_id.clone();
        let through_rev = req.through_revision.clone();
        let me_in = Arc::clone(self);
        let user_in = Arc::clone(user);
        let op_id_empty = op_id.is_empty();

        let (raw_json, _) = self.execute_operation(
            ctx,
            user,
            &op_id,
            &client_digest,
            &canonical_payload,
            TARGET_SOURCE_CONSOLIDATE,
            &req.source_id,
            true,
            ROUTE_OTHER,
            self.search_gate.as_ref(),
            None,
            move |op_ctx, runner| {
                user_in
                    .agent()
                    .check_sources_exist(std::slice::from_ref(&sid))?;
                let src = me_in.fold_source_batches(
                    op_ctx,
                    &user_in,
                    Some(runner.as_ref()),
                    &sid,
                    &through_rev,
                )?;
                check_op_runner_healthy(Some(runner.as_ref()))?;
                let ver = src.version.clone();
                if !canonical_v1 && op_id_empty {
                    return Ok((
                        OpResultValue::Value(serde_json::to_value(&src).unwrap_or(JsonValue::Null)),
                        ver,
                    ));
                }
                Ok((
                    OpResultValue::Builder(Box::new(move |st: &OperationStatus| {
                        let wire_src = if canonical_v1 {
                            serde_json::to_value(to_v1_source(&src)).unwrap_or(JsonValue::Null)
                        } else {
                            serde_json::to_value(&src).unwrap_or(JsonValue::Null)
                        };
                        json!({
                            "source": wire_src,
                            "opId": st.op_id,
                            "operation": st,
                        })
                    })),
                    ver,
                ))
            },
        )?;
        self.emit_consolidated(user, &req.source_id, &Scope::default(), None);
        Ok(raw_json)
    }

    pub fn fold_source_batches(
        &self,
        ctx: &CallContext,
        user: &Arc<UserEntry>,
        runner: Option<&OpRunner>,
        source_id: &str,
        through_revision: &str,
    ) -> Result<Source, WorkspaceError> {
        let mut src = {
            let _wg = user.writes.lock();
            user.agent()
                .request_source_consolidation(source_id, through_revision)?
        };
        if self.timelines {
            let _sched_hold = self.sched.as_ref().map(|s| s.hold(user.key()));
            let mut folded_total = 0usize;
            for _batch in 0..MAX_CONSOLIDATE_CALLS {
                let cur = user.agent().get_source(source_id)?;
                src = cur.clone();
                if cur.ready == 0 {
                    break;
                }
                let e_ctx = with_step_kind_override(ctx, "consolidate");
                let res = self.consolidate_once(
                    &e_ctx,
                    user,
                    ConsolidateRequest {
                        target_source_ids: vec![source_id.to_string()],
                        max_batches: 1,
                        defer_links: self.mode == ConsolidationMode::Background,
                        ..Default::default()
                    },
                )?;
                folded_total += res.folded;
                if let Some(r) = runner {
                    if let Ok(wm) = user.agent().source_settled_watermark(source_id) {
                        if !wm.is_empty() {
                            let mut m = BTreeMap::new();
                            m.insert(source_id.to_string(), wm);
                            let _ = r.record_settled_watermarks(&m);
                        }
                    }
                }
                if res.folded == 0 || res.remaining == 0 {
                    break;
                }
            }
            if folded_total > 0 {
                let _ = user.agent().warm_layer_for_sources(
                    ctx,
                    &Scope::default(),
                    &[source_id.to_string()],
                );
            }
            if self.mode == ConsolidationMode::Off
                && user.store().count_pending_link_backfills(Scope::default()) > 0
            {
                let _ = user.agent().backfill_degraded_links(ctx, &Scope::default());
            }
            if let Ok(refreshed) = user.agent().get_source(source_id) {
                src = refreshed;
            }
        } else if let Some(ref sched) = self.sched {
            sched.notify(user.key(), 0);
        }
        Ok(src)
    }

    pub fn search_source_op(
        self: &Arc<Self>,
        ctx: &CallContext,
        user: &Arc<UserEntry>,
        req: &SourceRequest,
    ) -> Result<Vec<u8>, WorkspaceError> {
        let op_id = req.op_id.trim().to_string();
        let client_digest = req.request_digest.trim().to_string();

        if self.aml_compat && op_id.is_empty() {
            let _permit =
                self.acquire_gate_slot_sync(ctx, ROUTE_SEARCH, self.search_gate.as_ref())?;
            let start = Instant::now();
            let (items, view) = self.execute_source_search(
                ctx,
                user,
                Scope {
                    source_ids: req.source_ids.clone(),
                    ..Default::default()
                },
                &req.question,
                req.top_k,
            )?;
            let val = json!({
                "items": self.prepare_search_items(items),
                "view": self.mask_retrieve_view(view.clone()),
                "noEvidence": view.no_evidence,
                "elapsedMs": start.elapsed().as_millis() as i64,
            });
            return Ok(serde_json::to_vec(&val).unwrap_or_default());
        }

        if req.source_ids.is_empty()
            || req.source_ids.len() > 4096
            || req.question.trim().is_empty()
            || req.question.len() > 65_536
            || req.top_k > 500
        {
            return Err(WorkspaceError::Store(StoreError::source_invalid()));
        }

        let mut sorted_srcs = req.source_ids.clone();
        sorted_srcs.sort();
        let canonical_payload = CanonicalSourceSearchPayload {
            question: req.question.trim(),
            route: "source_search",
            source_ids: sorted_srcs.clone(),
            top_k: req.top_k,
        };
        let target_id = sorted_srcs.join(",");

        let built_slot: Arc<Mutex<Option<(ViewSpec, ViewSearchSnapshot)>>> =
            Arc::new(Mutex::new(None));
        let built_for_around = Arc::clone(&built_slot);
        let user_for_verify = Arc::clone(user);
        let user_for_around = Arc::clone(user);
        let me_verify = Arc::clone(self);
        let me_around = Arc::clone(self);
        let op_id_for_around = op_id.clone();

        let hooks = OpHooks {
            verify_deliverable: Some(Box::new(move |v_ctx, st, raw_json| {
                me_verify.verify_search_operation_deliverable(v_ctx, &user_for_verify, st, raw_json)
            })),
            around_complete: Some(Box::new(move |commit_fn| {
                let _wguard = user_for_around.lock_writes();
                if let Some((ref spec, ref snap)) = *built_for_around.lock() {
                    if !me_around.aml_compat {
                        let mask_on = me_around.current_safety_mask();
                        let sig_fn = me_around.build_signature_fn();
                        if let Err(f_err) = verify_snapshot_deliverable(
                            &user_for_around.store(),
                            me_around.users.dir(user_for_around.key()),
                            spec,
                            Some(snap),
                            &me_around.view_search_policy(),
                            CURRENT_DELIVERY_POLICY_VERSION,
                            Some(mask_on),
                            Some(&sig_fn),
                        ) {
                            return Err(op_security_fence_from_err(
                                &op_id_for_around,
                                &snap.raw_revision,
                                WorkspaceError::from(f_err),
                            ));
                        }
                    }
                }
                commit_fn()
            })),
            before_commit_tx: None,
        };

        let built_in = Arc::clone(&built_slot);
        let me_in = Arc::clone(self);
        let user_in = Arc::clone(user);
        let req_source_ids = req.source_ids.clone();
        let req_question = req.question.clone();
        let req_top_k = req.top_k;
        let target_id_in = target_id.clone();
        let op_id_non_empty = !op_id.is_empty();

        let (raw_json, _) = self.execute_operation_with_hooks(
            ctx,
            user,
            &op_id,
            &client_digest,
            &canonical_payload,
            TARGET_SOURCE_SEARCH,
            &target_id,
            false,
            ROUTE_SEARCH,
            self.search_gate.as_ref(),
            None,
            hooks,
            move |op_ctx, runner| {
                let start = Instant::now();
                let scope = Scope {
                    source_ids: req_source_ids,
                    ..Default::default()
                };
                let (items, view, mode) = if !me_in.has_models() {
                    let (it, vw) = me_in.lexical_search_for_scope(
                        op_ctx,
                        &user_in,
                        &scope,
                        &req_question,
                        &[],
                        req_top_k,
                    )?;
                    (it, vw, "lexical-only")
                } else {
                    let (it, vw) =
                        me_in.execute_source_search(op_ctx, &user_in, scope, &req_question, req_top_k)?;
                    (it, vw, "grounded")
                };
                check_op_runner_healthy(Some(runner.as_ref()))?;
                let elapsed = start.elapsed().as_millis() as i64;
                let prepared_items = me_in.prepare_search_items(items);
                let masked_view = me_in.mask_retrieve_view(view.clone());

                let built_spec = ViewSpec {
                    id: format!("src-search:{target_id_in}"),
                    task: req_question,
                    source: "search".to_string(),
                    scope: Scope {
                        source_ids: sorted_srcs,
                        ..Default::default()
                    },
                    max_items: me_in.top_k(req_top_k).max(1),
                    ..Default::default()
                };
                let snap_val =
                    me_in.view_search_snapshot_for_spec(&built_spec, prepared_items.clone(), &view);
                *built_in.lock() = Some((built_spec, snap_val));

                let rev = view.revision.clone();
                let no_evidence = view.no_evidence;
                let built_mask = me_in.current_safety_mask();

                Ok((
                    OpResultValue::Builder(Box::new(move |st: &OperationStatus| {
                        let mut resp = serde_json::Map::new();
                        resp.insert("mode".to_string(), JsonValue::String(mode.to_string()));
                        resp.insert("items".to_string(), json!(prepared_items));
                        resp.insert("view".to_string(), json!(masked_view));
                        resp.insert("noEvidence".to_string(), JsonValue::Bool(no_evidence));
                        resp.insert("builtMask".to_string(), JsonValue::Bool(built_mask));
                        resp.insert("elapsedMs".to_string(), json!(elapsed));
                        if op_id_non_empty {
                            resp.insert("opId".to_string(), JsonValue::String(st.op_id.clone()));
                            resp.insert("operation".to_string(), json!(st));
                        }
                        JsonValue::Object(resp)
                    })),
                    rev,
                ))
            },
        )?;
        Ok(raw_json)
    }

    pub fn verify_search_operation_deliverable(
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
                message: format!("Cached search result was redacted ({reason})"),
            });
        }

        #[derive(Deserialize)]
        struct CachedSearchPayload {
            #[serde(rename = "items", default)]
            items: Vec<ViewSearchItem>,
            #[serde(rename = "view", default)]
            view: RetrieveView,
            #[serde(rename = "builtMask", default)]
            built_mask: Option<bool>,
        }

        let Ok(legacy) = serde_json::from_slice::<CachedSearchPayload>(raw_json) else {
            return Ok(raw_json.to_vec());
        };

        let dir = self.users.dir(user.key());
        let mask_on = self.current_safety_mask();
        let mut source_ids = Vec::new();
        for raw_id in st.target_id.split(',') {
            let sid = raw_id.trim();
            if !sid.is_empty() {
                source_ids.push(sid.to_string());
            }
        }
        let mut sources = BTreeMap::new();
        for rec in &legacy.view.records {
            sources.insert(rec.reference.id.clone(), vec![rec.reference.clone()]);
        }
        for block in &legacy.view.index {
            let id = block_id(block);
            if !id.is_empty() && !sources.contains_key(&id) {
                if !block.source_records.is_empty() {
                    sources.insert(id, block.source_records.clone());
                } else {
                    sources.insert(id, block.records.clone());
                }
            }
        }
        let built_mask = legacy.built_mask.unwrap_or(false);
        let spec = ViewSpec {
            id: format!("src-search:{}", st.target_id),
            source: "search".to_string(),
            scope: Scope {
                source_ids,
                ..Default::default()
            },
            ..Default::default()
        };
        let snap = ViewSearchSnapshot {
            delivery_policy_version: CURRENT_DELIVERY_POLICY_VERSION.to_string(),
            built_mask,
            items: legacy.items,
            sources,
            raw_revision: legacy.view.revision,
            index_revision: legacy.view.index_revision,
            no_evidence: legacy.view.no_evidence,
            ..Default::default()
        };
        let sig_fn = self.build_signature_fn();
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
        Ok(raw_json.to_vec())
    }

    pub fn mask_retrieve_view(&self, mut v: RetrieveView) -> RetrieveView {
        if !self.current_safety_mask() {
            return v;
        }
        for rec in &mut v.records {
            rec.text = mask(&rec.text).0;
        }
        for blk in &mut v.index {
            blk.title = mask(&blk.title).0;
            blk.text = mask(&blk.text).0;
        }
        v
    }

    pub fn put_source(
        &self,
        user: &Arc<UserEntry>,
        doc: &mut PutSourceDocumentRequest,
    ) -> Result<SourceDocument, WorkspaceError> {
        let out = user.store().put_source_document(doc)?;
        if doc.receipt.as_ref().is_some_and(|r| r.replayed) {
            return Ok(out);
        }
        if out.generation > 1 {
            let _ = user.store().redact_operation_cache_payloads(
                "source_replaced",
                std::slice::from_ref(&doc.source_id),
                false,
            );
        }
        let source = user.agent().get_source(&doc.source_id)?;
        if source.spec.consolidation == "background" {
            if let Some(ref sched) = self.sched {
                sched.notify(user.key(), doc.content.len() as i64);
            }
        }
        self.emit_source_updated(user, &doc.source_id, Vec::new());
        Ok(out)
    }

    pub fn execute_source_search(
        &self,
        ctx: &CallContext,
        user: &Arc<UserEntry>,
        scope: Scope,
        question: &str,
        top_k: usize,
    ) -> Result<(Vec<SearchItem>, RetrieveView), WorkspaceError> {
        self.execute_source_search_with_limits(ctx, user, scope, question, &[], top_k, 0, 0)
    }

    pub fn execute_source_search_for_spec(
        &self,
        ctx: &CallContext,
        user: &Arc<UserEntry>,
        spec: &ViewSpec,
    ) -> Result<(Vec<SearchItem>, RetrieveView), WorkspaceError> {
        self.execute_source_search_with_limits(
            ctx,
            user,
            spec.scope.clone(),
            &spec.task,
            &[],
            self.effective_spec_top_k(spec),
            spec.max_characters,
            spec.max_candidates,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_source_search_with_limits(
        &self,
        ctx: &CallContext,
        user: &Arc<UserEntry>,
        scope: Scope,
        question: &str,
        recent: &[Message],
        top_k: usize,
        max_chars: usize,
        max_cand: usize,
    ) -> Result<(Vec<SearchItem>, RetrieveView), WorkspaceError> {
        if scope.source_ids.is_empty()
            || scope.source_ids.len() > 4096
            || question.trim().is_empty()
            || question.len() > 65_536
            || top_k > 500
        {
            return Err(WorkspaceError::Store(StoreError::source_invalid()));
        }
        user.agent().check_sources_exist(&scope.source_ids)?;
        let mut eff_top_k = self.top_k(top_k);
        if self.max_items > 0 {
            eff_top_k = eff_top_k.min(self.max_items);
        }
        let view = user.agent().read(
            ctx,
            ReadRequest {
                question: question.to_string(),
                recent: recent.to_vec(),
                scope,
                revision: String::new(),
                max_items: eff_top_k,
                max_characters: max_chars,
                max_candidates: max_cand,
            },
        )?;
        let compact = self
            .config
            .memory_config
            .view
            .as_ref()
            .is_some_and(|v| v.compact);
        let items = search_items(&view, eff_top_k, compact);
        Ok((items, view))
    }
}
