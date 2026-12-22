use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::Request;
use axum::http::StatusCode;
use axum::response::Response;
use axum::routing::any;
use axum::Router;
use horizon_llm::CallContext;
use horizon_safety::mask;
use horizon_store::{
    encode_request_digest, valid_source_id, validate_put_document, validate_source_spec,
    ExtraSyncReceipt, GetRequest, InstantOperationRequest, OperationStatus,
    PutSourceDocumentRequest, Reference, Scope, SessionPosition, Source, SourceDocument,
    SourceSpec, StoreError, StoreResult, SyncSourceRequest, SyncSourceResult, WriteReceipt,
    WriteReceiptSpec, OP_STATE_SUCCEEDED, TARGET_LITE_ADD, TARGET_LITE_SEARCH,
};
use horizon_view::{
    build_citation_summaries, verify_snapshot_deliverable, CitationSummary, ReadStats,
    ViewSearchSnapshot, ViewSpec, CURRENT_DELIVERY_POLICY_VERSION, PRESET_HORIZON_V1,
};
use parking_lot::Mutex;
use rusqlite::{params, Transaction};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as JsonValue};
use sha2::{Digest, Sha256};
use tokio::sync::oneshot;

use crate::admin::reject_restricted_user_token;
use crate::error::{
    op_security_fence_from_err, source_error, write_json, write_lite_add_error, write_raw_json,
    WorkspaceError,
};
use crate::intel_bridge::{Message, RetrieveError};
use crate::items::SearchItem;
use crate::metrics::{ROUTE_OTHER, ROUTE_SEARCH};
use crate::middleware::new_request_id;
use crate::operations::{
    canonical_request_digest, check_op_runner_healthy, read_strict_body, OpHooks, OpResultValue,
};
use crate::private_files::decode_strict;
use crate::registry::{UserEntry, UserHold};
use crate::server::{Server, ViewAdminMarker};
use crate::stores::is_user_key;
use crate::tokens::random_bytes;
use crate::v1_records::{to_v1_source, to_v1_source_records, ViewOwner};

pub const DEFAULT_LITE_SOURCE_ID: &str = "lite-default";

pub struct CoalescedLiteWriteFallback {
    pub req: LiteAddRequest,
    pub source_id: String,
    pub op_id: String,
    pub client_digest: String,
    pub if_version: String,
    pub docs: Vec<LiteAddDocSpec>,
    pub normalized_docs: Vec<PutSourceDocumentRequest>,
}

pub struct CoalescedLiteWriteItem {
    pub payload: CoalescedLiteWriteFallback,
    pub tx: oneshot::Sender<Result<Response, Box<CoalescedLiteWriteFallback>>>,
}

#[derive(Default)]
pub struct LiteWriteCoalescer {
    pub leader_active: bool,
    pub queue: VecDeque<CoalescedLiteWriteItem>,
}

pub struct LiteSearchFallbackArgs {
    pub owner: ViewOwner,
    pub query: String,
    pub recent: Vec<Message>,
    pub source_ids: Vec<String>,
    pub source_ids_present: bool,
    pub top_k: usize,
    pub max_chars: usize,
    pub op_id: String,
    pub client_digest: String,
}

pub struct PreparedLiteSearchCommit {
    pub op_id: String,
    pub target_id: String,
    pub encoded_digest: String,
    pub built_spec: ViewSpec,
    pub snap_val: ViewSearchSnapshot,
    pub rendered_content: String,
    pub trimmed_items: Vec<SearchItem>,
    pub trimmed_sources: BTreeMap<String, Vec<Reference>>,
    pub summaries: HashMap<String, Vec<CitationSummary>>,
    pub fallback: Option<Box<LiteSearchFallbackArgs>>,
}

pub struct CoalescedLiteSearchItem {
    pub prepared: PreparedLiteSearchCommit,
    pub tx: oneshot::Sender<Response>,
}

#[derive(Default)]
pub struct LiteSearchCoalescer {
    pub leader_active: bool,
    pub queue: VecDeque<CoalescedLiteSearchItem>,
    pub in_flight_ops: HashSet<String>,
}

pub(crate) fn insert_operation_row_in_tx(
    tx: &Transaction<'_>,
    op_id: &str,
    target_kind: &str,
    target_id: &str,
    stored_digest: &str,
    state: &str,
    result_version: &str,
    result_json: &str,
    now: &str,
) -> StoreResult<()> {
    let ins = tx.prepare_cached(
        "INSERT INTO operations(op_id, target_kind, target_id, request_digest, state, result_version, result_json, settled_watermarks_json, write_receipt_id, error, created_at, updated_at)
         VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, '{}', '', '', ?8, ?8)",
    );
    let exec_res = match ins {
        Ok(mut stmt) => stmt
            .execute(params![
                op_id,
                target_kind,
                target_id,
                stored_digest,
                state,
                result_version,
                result_json,
                now,
            ])
            .map(|_| ()),
        Err(e) => Err(e),
    };
    if let Err(e) = exec_res {
        if e.to_string().contains("no such column") {
            let mut stmt = tx.prepare_cached(
                "INSERT INTO operations(op_id, target_kind, target_id, request_digest, state, result_version, result_json, settled_watermarks_json, error, created_at, updated_at)
                 VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, '{}', '', ?8, ?8)",
            )?;
            stmt.execute(params![
                op_id,
                target_kind,
                target_id,
                stored_digest,
                state,
                result_version,
                result_json,
                now,
            ])?;
        } else {
            return Err(e.into());
        }
    }
    Ok(())
}

fn null_as_empty<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<String>::deserialize(deserializer)?.unwrap_or_default())
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LiteAddRecord {
    #[serde(rename = "position", default, skip_serializing_if = "Option::is_none")]
    pub position: Option<SessionPosition>,
    #[serde(
        rename = "id",
        default,
        deserialize_with = "null_as_empty",
        skip_serializing_if = "String::is_empty"
    )]
    pub id: String,
    #[serde(
        rename = "role",
        default,
        deserialize_with = "null_as_empty",
        skip_serializing_if = "String::is_empty"
    )]
    pub role: String,
    #[serde(
        rename = "title",
        default,
        deserialize_with = "null_as_empty",
        skip_serializing_if = "String::is_empty"
    )]
    pub title: String,
    #[serde(rename = "content", default, deserialize_with = "null_as_empty")]
    pub content: String,
    #[serde(
        rename = "locator",
        default,
        deserialize_with = "null_as_empty",
        skip_serializing_if = "String::is_empty"
    )]
    pub locator: String,
    #[serde(
        rename = "eventAt",
        default,
        deserialize_with = "null_as_empty",
        skip_serializing_if = "String::is_empty"
    )]
    pub event_at: String,
    #[serde(rename = "supersedes", default, skip_serializing_if = "Vec::is_empty")]
    pub supersedes: Vec<String>,
    #[serde(
        rename = "ifVersion",
        default,
        deserialize_with = "null_as_empty",
        skip_serializing_if = "String::is_empty"
    )]
    pub if_version: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LiteAddRequest {
    #[serde(rename = "userId", default, deserialize_with = "null_as_empty")]
    pub user_id: String,
    #[serde(rename = "key", default, deserialize_with = "null_as_empty")]
    pub key: String,
    #[serde(rename = "sourceId", default, deserialize_with = "null_as_empty")]
    pub source_id: String,
    #[serde(rename = "sourceName", default, deserialize_with = "null_as_empty")]
    pub source_name: String,
    #[serde(rename = "name", default, deserialize_with = "null_as_empty")]
    pub name: String,
    #[serde(rename = "id", default, deserialize_with = "null_as_empty")]
    pub id: String,
    #[serde(rename = "role", default, deserialize_with = "null_as_empty")]
    pub role: String,
    #[serde(rename = "title", default, deserialize_with = "null_as_empty")]
    pub title: String,
    #[serde(rename = "content", default, deserialize_with = "null_as_empty")]
    pub content: String,
    #[serde(rename = "locator", default, deserialize_with = "null_as_empty")]
    pub locator: String,
    #[serde(rename = "eventAt", default, deserialize_with = "null_as_empty")]
    pub event_at: String,
    #[serde(rename = "supersedes", default)]
    pub supersedes: Vec<String>,
    #[serde(rename = "record", default)]
    pub record: Option<LiteAddRecord>,
    #[serde(rename = "records", default)]
    pub records: Vec<LiteAddRecord>,
    #[serde(rename = "jsonl", default, deserialize_with = "null_as_empty")]
    pub jsonl: String,
    #[serde(rename = "writeMode", default, deserialize_with = "null_as_empty")]
    pub write_mode: String,
    #[serde(rename = "ifVersion", default, deserialize_with = "null_as_empty")]
    pub if_version: String,
    #[serde(rename = "prepare", default, deserialize_with = "null_as_empty")]
    pub prepare: String,
    #[serde(rename = "opId", default, deserialize_with = "null_as_empty")]
    pub op_id: String,
    #[serde(rename = "requestDigest", default, deserialize_with = "null_as_empty")]
    pub request_digest: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LiteAddDocSpec {
    #[serde(rename = "position", default, skip_serializing_if = "Option::is_none")]
    pub position: Option<SessionPosition>,
    #[serde(rename = "id")]
    pub id: String,
    #[serde(rename = "role", default, skip_serializing_if = "String::is_empty")]
    pub role: String,
    #[serde(rename = "title", default, skip_serializing_if = "String::is_empty")]
    pub title: String,
    #[serde(rename = "content")]
    pub content: String,
    #[serde(rename = "locator", default, skip_serializing_if = "String::is_empty")]
    pub locator: String,
    #[serde(rename = "eventAt", default, skip_serializing_if = "String::is_empty")]
    pub event_at: String,
    #[serde(rename = "supersedes", default, skip_serializing_if = "Vec::is_empty")]
    pub supersedes: Vec<String>,
    #[serde(rename = "ifVersion", default, skip_serializing_if = "String::is_empty")]
    pub if_version: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct LiteSearchMessageWire {
    #[serde(rename = "role", default, deserialize_with = "null_as_empty")]
    role: String,
    #[serde(rename = "text", default, deserialize_with = "null_as_empty")]
    text: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LiteSearchRequest {
    #[serde(rename = "userId", default, deserialize_with = "null_as_empty")]
    pub user_id: String,
    #[serde(rename = "key", default, deserialize_with = "null_as_empty")]
    pub key: String,
    #[serde(rename = "query", default, deserialize_with = "null_as_empty")]
    pub query: String,
    #[serde(rename = "recent", default)]
    recent: Vec<LiteSearchMessageWire>,
    #[serde(rename = "sourceIds", default)]
    pub source_ids: Option<Vec<String>>,
    #[serde(rename = "topK", default)]
    pub top_k: isize,
    #[serde(rename = "maxCharacters", default)]
    pub max_characters: isize,
    #[serde(rename = "opId", default, deserialize_with = "null_as_empty")]
    pub op_id: String,
    #[serde(rename = "requestDigest", default, deserialize_with = "null_as_empty")]
    pub request_digest: String,
}

#[derive(Serialize)]
struct CanonicalLiteSessionPos<'a> {
    session: &'a str,
    #[serde(skip_serializing_if = "str::is_empty")]
    turn: &'a str,
    ordinal: i32,
}

#[derive(Serialize)]
struct CanonicalLiteAddRecord<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    position: Option<CanonicalLiteSessionPos<'a>>,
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
}

impl<'a> From<&'a LiteAddDocSpec> for CanonicalLiteAddRecord<'a> {
    fn from(d: &'a LiteAddDocSpec) -> Self {
        Self {
            position: d.position.as_ref().map(|p| CanonicalLiteSessionPos {
                session: &p.session,
                turn: &p.turn,
                ordinal: p.ordinal,
            }),
            id: &d.id,
            role: &d.role,
            title: &d.title,
            content: &d.content,
            locator: &d.locator,
            event_at: &d.event_at,
            supersedes: &d.supersedes,
            if_version: &d.if_version,
        }
    }
}

#[derive(Serialize)]
struct CanonicalLiteAddPayload<'a> {
    if_version: &'a str,
    prepare: &'a str,
    records: Vec<CanonicalLiteAddRecord<'a>>,
    route: &'static str,
    source_id: &'a str,
    write_mode: &'a str,
}

#[derive(Serialize)]
struct CanonicalLiteMessage {
    role: String,
    text: String,
}

#[derive(Serialize)]
struct CanonicalLiteSearchPayload {
    max_characters: usize,
    policy: String,
    preset: String,
    query: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    recent: Vec<CanonicalLiteMessage>,
    route: &'static str,
    signature: String,
    source_ids: Option<Vec<String>>,
    top_k: usize,
}

pub fn first_non_empty<'a>(vals: &[&'a str]) -> &'a str {
    for &v in vals {
        if !v.trim().is_empty() {
            return v;
        }
    }
    ""
}

pub fn deterministic_lite_record_id(source_id: &str, op_id: &str, idx: usize) -> String {
    if !op_id.is_empty() {
        let sum = Sha256::digest(format!("{source_id}\x00{op_id}\x00{idx}").as_bytes());
        format!("rec-{}", hex::encode(&sum[..8]))
    } else {
        let b = random_bytes::<8>();
        format!("rec-{}", hex::encode(b))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn normalize_lite_record_spec(
    r: LiteAddRecord,
    fallback_role: &str,
    fallback_title: &str,
    fallback_locator: &str,
    fallback_event_at: &str,
    fallback_supersedes: &[String],
    source_id: &str,
    op_id: &str,
    idx: usize,
) -> Result<LiteAddDocSpec, String> {
    if r.content.trim().is_empty() {
        return Err("record content must be non-empty valid UTF-8".to_string());
    }
    let trimmed_id = r.id.trim();
    let id = if trimmed_id.is_empty() {
        deterministic_lite_record_id(source_id, op_id, idx)
    } else {
        trimmed_id.to_string()
    };
    let supersedes = if r.supersedes.is_empty() {
        fallback_supersedes.to_vec()
    } else {
        r.supersedes
    };
    Ok(LiteAddDocSpec {
        position: r.position,
        id,
        role: first_non_empty(&[&r.role, fallback_role]).to_string(),
        title: first_non_empty(&[&r.title, fallback_title]).to_string(),
        content: r.content,
        locator: first_non_empty(&[&r.locator, fallback_locator]).to_string(),
        event_at: first_non_empty(&[&r.event_at, fallback_event_at]).to_string(),
        supersedes,
        if_version: r.if_version.trim().to_string(),
    })
}

pub fn parse_lite_add_plan(
    req: &LiteAddRequest,
    source_id: &str,
    op_id: &str,
) -> Result<Vec<LiteAddDocSpec>, String> {
    let has_batch = !req.jsonl.is_empty() || !req.records.is_empty();
    let has_single = req.record.is_some() || !req.content.is_empty();
    if !has_batch && !has_single {
        return Err("add requires content, record, records, or jsonl".to_string());
    }
    if has_batch && has_single {
        return Err("cannot combine single record/content with records or jsonl batch".to_string());
    }
    if req.record.is_some() && !req.content.is_empty() {
        return Err("cannot combine inline content with record object".to_string());
    }

    if has_batch {
        if !req.jsonl.is_empty() && !req.records.is_empty() {
            return Err("cannot combine jsonl and records in the same request".to_string());
        }
        let batch: Vec<LiteAddRecord> = if !req.jsonl.is_empty() {
            if req.jsonl.contains('\0') {
                return Err("jsonl cannot contain NUL bytes".to_string());
            }
            let trimmed_right = req.jsonl.trim_end_matches(['\r', '\n']);
            let mut parsed_lines = Vec::new();
            for (line_idx, raw_line) in trimmed_right.split('\n').enumerate() {
                let line = raw_line.trim();
                if line.is_empty() {
                    continue;
                }
                let item: LiteAddRecord = decode_strict(line.as_bytes()).map_err(|_| {
                    format!(
                        "jsonl line {} is not a valid standard Record object",
                        line_idx + 1
                    )
                })?;
                parsed_lines.push(item);
            }
            if parsed_lines.is_empty() {
                return Err("jsonl contains no complete records".to_string());
            }
            parsed_lines
        } else {
            req.records.clone()
        };

        if batch.len() > 500 {
            return Err("batch exceeds 500 records per request".to_string());
        }
        let mut out = Vec::with_capacity(batch.len());
        for (i, r) in batch.into_iter().enumerate() {
            let spec = normalize_lite_record_spec(
                r,
                &req.role,
                &req.title,
                &req.locator,
                &req.event_at,
                &req.supersedes,
                source_id,
                op_id,
                i,
            )
            .map_err(|e| format!("record {i}: {e}"))?;
            out.push(spec);
        }
        return Ok(out);
    }

    let single = if let Some(ref rec) = req.record {
        rec.clone()
    } else {
        LiteAddRecord {
            position: None,
            id: req.id.clone(),
            role: req.role.clone(),
            title: req.title.clone(),
            content: req.content.clone(),
            locator: req.locator.clone(),
            event_at: req.event_at.clone(),
            supersedes: req.supersedes.clone(),
            if_version: String::new(),
        }
    };
    let spec = normalize_lite_record_spec(
        single,
        &req.role,
        &req.title,
        &req.locator,
        &req.event_at,
        &req.supersedes,
        source_id,
        op_id,
        0,
    )?;
    Ok(vec![spec])
}

pub fn trim_items_by_unicode_chars(
    items: &[SearchItem],
    sources: &BTreeMap<String, Vec<Reference>>,
    max_chars: usize,
) -> (Vec<SearchItem>, BTreeMap<String, Vec<Reference>>, String) {
    if max_chars == 0 {
        let texts: Vec<&str> = items.iter().map(|it| it.content.as_str()).collect();
        return (items.to_vec(), sources.clone(), texts.join("\n\n"));
    }
    let mut kept = Vec::with_capacity(items.len());
    let mut kept_sources = BTreeMap::new();
    let mut texts = Vec::with_capacity(items.len());
    let mut used = 0usize;
    for item in items {
        let sep = if kept.is_empty() { 0 } else { 2 };
        let item_runes = item.content.chars().count();
        if used + sep + item_runes <= max_chars {
            kept.push(item.clone());
            if let Some(refs) = sources.get(&item.id) {
                kept_sources.insert(item.id.clone(), refs.clone());
            }
            texts.push(item.content.clone());
            used += sep + item_runes;
            continue;
        }
        if max_chars > used + sep {
            let rem = max_chars - used - sep;
            let mut trimmed_item = item.clone();
            let truncated: String = item.content.chars().take(rem).collect();
            trimmed_item.content = truncated;
            if let Some(refs) = sources.get(&trimmed_item.id) {
                kept_sources.insert(trimmed_item.id.clone(), refs.clone());
            }
            texts.push(trimmed_item.content.clone());
            kept.push(trimmed_item);
        }
        break;
    }
    (kept, kept_sources, texts.join("\n\n"))
}

impl Server {
    pub async fn serve_lite_add(self: Arc<Self>, req: Request) -> Response {
        let Ok((parts, parsed)) = read_strict_body::<LiteAddRequest>(req, 4 << 20).await else {
            return write_lite_add_error(
                StatusCode::BAD_REQUEST,
                "invalid_add",
                "Invalid add request body",
            );
        };
        self.serve_lite_add_parsed(parts, parsed).await
    }

    pub async fn serve_lite_add_parsed(
        self: Arc<Self>,
        parts: axum::http::request::Parts,
        mut req: LiteAddRequest,
    ) -> Response {
        let mut owner = ViewOwner {
            user_id: req.user_id.clone(),
            key: req.key.clone(),
        };
        if let Err(resp) = self.resolve_owner(&parts.extensions, &mut owner) {
            return resp;
        }
        req.user_id = owner.user_id.clone();
        req.key = owner.key.clone();

        let admin = parts.extensions.get::<ViewAdminMarker>().is_some();
        if (!req.key.is_empty()
            && (!admin || !is_user_key(&req.key) || !req.user_id.is_empty()))
            || (req.key.is_empty() && (req.user_id.trim().is_empty() || req.user_id.len() > 512))
        {
            return write_lite_add_error(
                StatusCode::BAD_REQUEST,
                "invalid_add",
                "Invalid or missing userId",
            );
        }
        if !req.write_mode.is_empty() && req.write_mode != "append" && req.write_mode != "replace"
        {
            return write_lite_add_error(
                StatusCode::BAD_REQUEST,
                "invalid_add",
                "writeMode must be append or replace",
            );
        }
        if !req.prepare.is_empty() && req.prepare != "defer" && req.prepare != "inline" {
            return write_lite_add_error(
                StatusCode::BAD_REQUEST,
                "invalid_add",
                "prepare must be defer or inline",
            );
        }
        if req.prepare == "inline" && !self.has_models() {
            return source_error(
                "consolidate",
                &WorkspaceError::Retrieve(RetrieveError::NoModelConfigured),
            );
        }

        let source_id = first_non_empty(&[&req.source_id, DEFAULT_LITE_SOURCE_ID]).to_string();
        if !valid_source_id(&source_id) {
            return source_error(
                "put",
                &WorkspaceError::Store(StoreError::source_invalid()),
            );
        }
        let op_id = req.op_id.trim().to_string();
        let client_digest = req.request_digest.trim().to_string();
        let if_version = req.if_version.trim().to_string();
        if op_id.len() > 256 || client_digest.len() > 512 {
            return write_lite_add_error(
                StatusCode::BAD_REQUEST,
                "invalid_add",
                "Invalid opId or requestDigest",
            );
        }

        let docs = match parse_lite_add_plan(&req, &source_id, &op_id) {
            Ok(d) => d,
            Err(e) => return write_lite_add_error(StatusCode::BAD_REQUEST, "invalid_add", e),
        };

        let mut normalized_docs = Vec::with_capacity(docs.len());
        for spec in &docs {
            let mut put_req = PutSourceDocumentRequest {
                source_id: source_id.clone(),
                position: spec.position.clone(),
                id: spec.id.clone(),
                role: spec.role.clone(),
                title: spec.title.clone(),
                content: spec.content.clone(),
                locator: spec.locator.clone(),
                event_at: spec.event_at.clone(),
                supersedes: spec.supersedes.clone(),
                if_version: first_non_empty(&[&spec.if_version, &if_version]).to_string(),
                force_replace: req.write_mode == "replace",
                ..Default::default()
            };
            if let Err(v_err) = validate_put_document(&mut put_req) {
                return source_error("put", &WorkspaceError::Store(v_err));
            }
            normalized_docs.push(put_req);
        }

        let can_coalesce = req.prepare != "inline"
            && if_version.is_empty()
            && docs.iter().all(|d| d.if_version.is_empty())
            && {
                if docs.len() <= 1 {
                    true
                } else {
                    let mut uniq = HashSet::with_capacity(docs.len());
                    docs.iter().all(|d| uniq.insert(d.id.as_str()))
                }
            };

        if can_coalesce {
            if let Some(user_hold) = self.users.try_acquire_ready_owner(admin, &owner) {
                let not_replayed = op_id.is_empty()
                    || matches!(user_hold.store().lookup_write_receipt(&op_id), Ok(None));
                if not_replayed {
                    let mut payload_opt = Some(CoalescedLiteWriteFallback {
                        req,
                        source_id,
                        op_id,
                        client_digest,
                        if_version,
                        docs,
                        normalized_docs,
                    });
                    let rx_opt = {
                        let mut cg = user_hold.lite_write_coalescer.lock();
                        if cg.leader_active {
                            let (tx, rx) = oneshot::channel();
                            cg.queue.push_back(CoalescedLiteWriteItem {
                                payload: payload_opt.take().expect("payload present"),
                                tx,
                            });
                            Some(rx)
                        } else {
                            cg.leader_active = true;
                            None
                        }
                    };
                    if let Some(rx) = rx_opt {
                        drop(user_hold);
                        return match rx.await {
                            Ok(Ok(resp)) => resp,
                            Ok(Err(fb)) => {
                                let me = Arc::clone(&self);
                                tokio::task::spawn_blocking(move || {
                                    me.lite_add_sync(
                                        fb.req,
                                        fb.source_id,
                                        fb.op_id,
                                        fb.client_digest,
                                        fb.if_version,
                                        fb.docs,
                                        fb.normalized_docs,
                                    )
                                })
                                .await
                                .unwrap_or_else(|_| {
                                    source_error(
                                        "put",
                                        &WorkspaceError::Other("lite add panicked".into()),
                                    )
                                })
                            }
                            Err(_) => source_error(
                                "put",
                                &WorkspaceError::Other("lite add panicked".into()),
                            ),
                        };
                    }
                    let leader_payload = payload_opt.take().expect("leader payload present");
                    let me = Arc::clone(&self);
                    return tokio::task::spawn_blocking(move || {
                        me.run_coalesced_lite_write_leader(user_hold, leader_payload)
                    })
                    .await
                    .unwrap_or_else(|_| {
                        source_error("put", &WorkspaceError::Other("lite add panicked".into()))
                    });
                }
            }
        }

        let me = Arc::clone(&self);
        tokio::task::spawn_blocking(move || {
            me.lite_add_sync(
                req,
                source_id,
                op_id,
                client_digest,
                if_version,
                docs,
                normalized_docs,
            )
        })
        .await
        .unwrap_or_else(|_| {
            source_error("put", &WorkspaceError::Other("lite add panicked".into()))
        })
    }

    fn run_coalesced_lite_write_leader(
        self: &Arc<Self>,
        user: UserHold,
        first: CoalescedLiteWriteFallback,
    ) -> Response {
        struct LeaderGuard<'a> {
            entry: &'a UserEntry,
            active: bool,
        }
        impl Drop for LeaderGuard<'_> {
            fn drop(&mut self) {
                if !self.active {
                    return;
                }
                let remaining: Vec<CoalescedLiteWriteItem> = {
                    let mut cg = self.entry.lite_write_coalescer.lock();
                    cg.leader_active = false;
                    cg.queue.drain(..).collect()
                };
                for item in remaining {
                    let _ = item.tx.send(Err(Box::new(item.payload)));
                }
            }
        }

        let mut guard = LeaderGuard {
            entry: &user.entry,
            active: true,
        };
        let mut leader_resp: Option<Response> = None;
        let mut current: Option<(
            CoalescedLiteWriteFallback,
            Option<oneshot::Sender<Result<Response, Box<CoalescedLiteWriteFallback>>>>,
        )> = Some((first, None));

        while let Some((head, head_tx)) = current.take() {
            let deliver_head =
                |resp: Response,
                 tx_opt: Option<oneshot::Sender<Result<Response, Box<CoalescedLiteWriteFallback>>>>,
                 slot: &mut Option<Response>| {
                    if let Some(tx) = tx_opt {
                        let _ = tx.send(Ok(resp));
                    } else {
                        *slot = Some(resp);
                    }
                };

            let wguard = user.lock_writes();

            let mut same_src_followers: Vec<CoalescedLiteWriteItem> = Vec::new();
            {
                let mut cg = user.lite_write_coalescer.lock();
                let mut keep = VecDeque::new();
                while let Some(item) = cg.queue.pop_front() {
                    if same_src_followers.len() < 64
                        && item.payload.source_id == head.source_id
                    {
                        same_src_followers.push(item);
                    } else {
                        keep.push_back(item);
                    }
                }
                cg.queue = keep;
            }

            let mut auto_create_spec: Option<SourceSpec> = None;
            let src_exists_res = match user.store().source_exists(&head.source_id) {
                Ok(true) => Ok(true),
                Ok(false) => {
                    let mut spec = SourceSpec {
                        id: head.source_id.clone(),
                        name: first_non_empty(&[
                            &head.req.source_name,
                            &head.req.name,
                            &head.source_id,
                        ])
                        .to_string(),
                        writes: "append".to_string(),
                        consolidation: "manual".to_string(),
                        ..Default::default()
                    };
                    match validate_source_spec(&mut spec) {
                        Ok(()) => {
                            auto_create_spec = Some(spec);
                            Ok(false)
                        }
                        Err(v_err) => Err(("register", v_err)),
                    }
                }
                Err(e) => Err(("put", e)),
            };

            let src_existed = match src_exists_res {
                Ok(existed) => existed,
                Err((op_name, err)) => {
                    drop(wguard);
                    if !same_src_followers.is_empty() {
                        let mut cg = user.lite_write_coalescer.lock();
                        for item in same_src_followers.into_iter().rev() {
                            cg.queue.push_front(item);
                        }
                    }
                    deliver_head(
                        source_error(op_name, &WorkspaceError::Store(err)),
                        head_tx,
                        &mut leader_resp,
                    );
                    let mut cg = user.lite_write_coalescer.lock();
                    if let Some(next_item) = cg.queue.pop_front() {
                        current = Some((next_item.payload, Some(next_item.tx)));
                        continue;
                    }
                    cg.leader_active = false;
                    guard.active = false;
                    break;
                }
            };

            let existing_doc_map: HashMap<String, SourceDocument> = if src_existed {
                let mut cand_ids: Vec<String> = Vec::with_capacity(
                    head.normalized_docs.len()
                        + same_src_followers
                            .iter()
                            .map(|f| f.payload.normalized_docs.len())
                            .sum::<usize>(),
                );
                let mut cand_seen: HashSet<&str> = HashSet::new();
                for d in &head.normalized_docs {
                    if cand_seen.insert(d.id.as_str()) {
                        cand_ids.push(d.id.clone());
                    }
                }
                for f in &same_src_followers {
                    for d in &f.payload.normalized_docs {
                        if cand_seen.insert(d.id.as_str()) {
                            cand_ids.push(d.id.clone());
                        }
                    }
                }
                match user
                    .store()
                    .get_source_documents_by_ids(&head.source_id, &cand_ids)
                {
                    Ok(m) => m,
                    Err(_) => HashMap::new(),
                }
            } else {
                HashMap::new()
            };

            let check_item_eligible = |item_fb: &CoalescedLiteWriteFallback,
                                       seen_docs: &HashSet<String>,
                                       seen_ops: &HashSet<String>|
             -> bool {
                if !item_fb.op_id.is_empty() {
                    if seen_ops.contains(&item_fb.op_id) {
                        return false;
                    }
                    if !matches!(
                        user.store().lookup_write_receipt(&item_fb.op_id),
                        Ok(None)
                    ) {
                        return false;
                    }
                }
                for d in &item_fb.normalized_docs {
                    if seen_docs.contains(&d.id) || existing_doc_map.contains_key(&d.id) {
                        return false;
                    }
                }
                true
            };

            let mut batch_ids: HashSet<String> = HashSet::new();
            let mut batch_op_ids: HashSet<String> = HashSet::new();
            let head_pure_insert = check_item_eligible(&head, &batch_ids, &batch_op_ids);

            if !head_pure_insert {
                drop(wguard);
                if !same_src_followers.is_empty() {
                    let mut cg = user.lite_write_coalescer.lock();
                    for item in same_src_followers.into_iter().rev() {
                        cg.queue.push_front(item);
                    }
                }
                let resp = self.lite_add_sync_with_user(
                    &user.entry,
                    head.req,
                    head.source_id,
                    head.op_id,
                    head.client_digest,
                    head.if_version,
                    head.docs,
                    head.normalized_docs,
                );
                deliver_head(resp, head_tx, &mut leader_resp);
            } else {
                for d in &head.normalized_docs {
                    batch_ids.insert(d.id.clone());
                }
                if !head.op_id.is_empty() {
                    batch_op_ids.insert(head.op_id.clone());
                }
                let mut accepted: Vec<CoalescedLiteWriteItem> =
                    Vec::with_capacity(same_src_followers.len());
                let mut deferred: Vec<CoalescedLiteWriteItem> = Vec::new();
                for item in same_src_followers {
                    if check_item_eligible(&item.payload, &batch_ids, &batch_op_ids) {
                        for d in &item.payload.normalized_docs {
                            batch_ids.insert(d.id.clone());
                        }
                        if !item.payload.op_id.is_empty() {
                            batch_op_ids.insert(item.payload.op_id.clone());
                        }
                        accepted.push(item);
                    } else {
                        deferred.push(item);
                    }
                }
                if !deferred.is_empty() {
                    let mut cg = user.lite_write_coalescer.lock();
                    for item in deferred.into_iter().rev() {
                        cg.queue.push_front(item);
                    }
                }

                let make_receipt_for =
                    |fb: &CoalescedLiteWriteFallback| -> (Option<WriteReceiptSpec>, Option<horizon_store::SyncSourceResponseFn>) {
                        if fb.op_id.is_empty() {
                            return (None, None);
                        }
                        let canonical_payload = CanonicalLiteAddPayload {
                            if_version: &fb.if_version,
                            prepare: &fb.req.prepare,
                            records: fb.docs.iter().map(CanonicalLiteAddRecord::from).collect(),
                            route: "lite_add",
                            source_id: &fb.source_id,
                            write_mode: &fb.req.write_mode,
                        };
                        let encoded_digest = encode_request_digest(
                            &fb.client_digest,
                            &canonical_request_digest(&canonical_payload),
                        );
                        let spec = WriteReceiptSpec {
                            op_id: fb.op_id.clone(),
                            action: TARGET_LITE_ADD.to_string(),
                            source_id: fb.source_id.clone(),
                            request_digest: encoded_digest,
                            build_response: None,
                            committed: WriteReceipt::default(),
                            replayed: false,
                        };
                        let ids_cb: Vec<String> =
                            fb.normalized_docs.iter().map(|d| d.id.clone()).collect();
                        let sid_cb = fb.source_id.clone();
                        let oid_cb = fb.op_id.clone();
                        let cb: horizon_store::SyncSourceResponseFn = Arc::new(
                            move |res: &SyncSourceResult, rev: &str, rid: &str| {
                                let up_map: HashMap<&str, &SourceDocument> = res
                                    .upserted
                                    .iter()
                                    .map(|d| (d.id.as_str(), d))
                                    .collect();
                                let mut docs_out = Vec::with_capacity(ids_cb.len());
                                for id in &ids_cb {
                                    if let Some(&d) = up_map.get(id.as_str()) {
                                        docs_out.push(d.clone());
                                    } else {
                                        docs_out.push(SourceDocument::default());
                                    }
                                }
                                let v1_records = to_v1_source_records(&docs_out);
                                let mut m = serde_json::Map::with_capacity(11);
                                m.insert(
                                    "sourceId".to_string(),
                                    JsonValue::String(sid_cb.clone()),
                                );
                                m.insert(
                                    "source".to_string(),
                                    serde_json::to_value(to_v1_source(&res.source))
                                        .unwrap_or(JsonValue::Null),
                                );
                                m.insert(
                                    "records".to_string(),
                                    serde_json::to_value(&v1_records)
                                        .unwrap_or(JsonValue::Array(Vec::new())),
                                );
                                m.insert("written".to_string(), json!(v1_records.len()));
                                m.insert("replaced".to_string(), JsonValue::Bool(false));
                                m.insert("unchanged".to_string(), JsonValue::Bool(false));
                                m.insert("revision".to_string(), JsonValue::String(rev.to_string()));
                                m.insert("replayed".to_string(), JsonValue::Bool(false));
                                if v1_records.len() == 1 {
                                    let first_id = v1_records[0].id.clone();
                                    if let Ok(rv) = serde_json::to_value(&v1_records[0]) {
                                        m.insert("record".to_string(), rv);
                                    }
                                    m.insert("recordId".to_string(), JsonValue::String(first_id));
                                }
                                m.insert("opId".to_string(), JsonValue::String(oid_cb.clone()));
                                if !rid.is_empty() {
                                    m.insert(
                                        "writeReceiptId".to_string(),
                                        JsonValue::String(rid.to_string()),
                                    );
                                }
                                serde_json::to_string(&JsonValue::Object(m))
                                    .unwrap_or_else(|_| "{}".to_string())
                            },
                        );
                        (Some(spec), Some(cb))
                    };

                let total_upserts = head.normalized_docs.len()
                    + accepted
                        .iter()
                        .map(|a| a.payload.normalized_docs.len())
                        .sum::<usize>();
                let mut sync_upserts = Vec::with_capacity(total_upserts);
                sync_upserts.extend(head.normalized_docs.iter().cloned());
                for item in &accepted {
                    sync_upserts.extend(item.payload.normalized_docs.iter().cloned());
                }

                let (head_receipt, head_build_resp) = make_receipt_for(&head);
                let mut extra_receipts: Vec<ExtraSyncReceipt> = Vec::new();
                let mut follower_extra_idx: Vec<Option<usize>> =
                    Vec::with_capacity(accepted.len());
                for item in &accepted {
                    let (r_opt, b_opt) = make_receipt_for(&item.payload);
                    if let Some(rspec) = r_opt {
                        let idx = extra_receipts.len();
                        extra_receipts.push(ExtraSyncReceipt {
                            receipt: rspec,
                            build_response: b_opt,
                        });
                        follower_extra_idx.push(Some(idx));
                    } else {
                        follower_extra_idx.push(None);
                    }
                }

                let mut sync_req = SyncSourceRequest {
                    source_id: head.source_id.clone(),
                    upserts: sync_upserts,
                    deletes: Vec::new(),
                    auto_create_source: auto_create_spec,
                    receipt: head_receipt,
                    build_response: head_build_resp,
                };

                let sync_res = user.store().sync_source_documents_with_receipts(
                    user.agent().overlay().map(|v| v.as_ref()),
                    &mut sync_req,
                    &mut extra_receipts,
                );

                match sync_res {
                    Ok(res) => {
                        let upserted_by_id: HashMap<&str, &SourceDocument> = res
                            .upserted
                            .iter()
                            .map(|d| (d.id.as_str(), d))
                            .collect();
                        let src_json = serde_json::to_value(to_v1_source(&res.source))
                            .unwrap_or(JsonValue::Null);

                        if res.source.spec.consolidation == "background" {
                            if let Some(ref sched) = self.sched {
                                let total_len: usize = head
                                    .normalized_docs
                                    .iter()
                                    .map(|d| d.content.len())
                                    .sum::<usize>()
                                    + accepted
                                        .iter()
                                        .flat_map(|a| a.payload.normalized_docs.iter())
                                        .map(|d| d.content.len())
                                        .sum::<usize>();
                                sched.notify(user.key(), total_len as i64);
                            }
                        }

                        let build_single_resp = |norm_docs: &[PutSourceDocumentRequest],
                                                 sid: &str,
                                                 oid: &str,
                                                 rspec_opt: Option<&WriteReceiptSpec>|
                         -> Response {
                            if let Some(rspec) = rspec_opt {
                                if rspec.replayed {
                                    let mut rmap: serde_json::Map<String, JsonValue> =
                                        match serde_json::from_str::<JsonValue>(
                                            &rspec.committed.response_json,
                                        ) {
                                            Ok(JsonValue::Object(m)) => m,
                                            _ => serde_json::Map::new(),
                                        };
                                    rmap.insert("replayed".to_string(), JsonValue::Bool(true));
                                    if !oid.is_empty() {
                                        rmap.insert(
                                            "opId".to_string(),
                                            JsonValue::String(oid.to_string()),
                                        );
                                        if !rmap.contains_key("writeReceiptId")
                                            && !rspec.committed.receipt_id.is_empty()
                                        {
                                            rmap.insert(
                                                "writeReceiptId".to_string(),
                                                JsonValue::String(
                                                    rspec.committed.receipt_id.clone(),
                                                ),
                                            );
                                        }
                                    }
                                    return write_json(StatusCode::OK, &JsonValue::Object(rmap));
                                }
                            }
                            let mut docs_out = Vec::with_capacity(norm_docs.len());
                            for d in norm_docs {
                                if let Some(&up) = upserted_by_id.get(d.id.as_str()) {
                                    docs_out.push(up.clone());
                                } else {
                                    docs_out.push(SourceDocument::default());
                                }
                            }
                            let v1_records = to_v1_source_records(&docs_out);
                            let mut m = serde_json::Map::with_capacity(11);
                            m.insert("sourceId".to_string(), JsonValue::String(sid.to_string()));
                            m.insert("source".to_string(), src_json.clone());
                            m.insert(
                                "records".to_string(),
                                serde_json::to_value(&v1_records)
                                    .unwrap_or(JsonValue::Array(Vec::new())),
                            );
                            m.insert("written".to_string(), json!(v1_records.len()));
                            m.insert("replaced".to_string(), JsonValue::Bool(false));
                            m.insert("unchanged".to_string(), JsonValue::Bool(false));
                            m.insert(
                                "revision".to_string(),
                                JsonValue::String(res.revision.clone()),
                            );
                            m.insert("replayed".to_string(), JsonValue::Bool(false));
                            if v1_records.len() == 1 {
                                let first_id = v1_records[0].id.clone();
                                if let Ok(rv) = serde_json::to_value(&v1_records[0]) {
                                    m.insert("record".to_string(), rv);
                                }
                                m.insert("recordId".to_string(), JsonValue::String(first_id));
                            }
                            if !oid.is_empty() {
                                m.insert("opId".to_string(), JsonValue::String(oid.to_string()));
                                if let Some(rspec) = rspec_opt {
                                    if !rspec.committed.receipt_id.is_empty() {
                                        m.insert(
                                            "writeReceiptId".to_string(),
                                            JsonValue::String(rspec.committed.receipt_id.clone()),
                                        );
                                    }
                                }
                            }
                            write_json(StatusCode::OK, &JsonValue::Object(m))
                        };

                        let want_sse = self.has_event_subscribers();
                        let head_resp = build_single_resp(
                            &head.normalized_docs,
                            &head.source_id,
                            &head.op_id,
                            sync_req.receipt.as_ref(),
                        );
                        let mut follower_resps = Vec::with_capacity(accepted.len());
                        for (idx, item) in accepted.into_iter().enumerate() {
                            let rspec_ref = follower_extra_idx[idx]
                                .map(|ei| &extra_receipts[ei].receipt);
                            let r = build_single_resp(
                                &item.payload.normalized_docs,
                                &item.payload.source_id,
                                &item.payload.op_id,
                                rspec_ref,
                            );
                            let appended_locs = if want_sse {
                                let mut locs = Vec::new();
                                for d in &item.payload.normalized_docs {
                                    let loc = d.locator.trim();
                                    if loc.is_empty() {
                                        locs.clear();
                                        break;
                                    }
                                    locs.push(loc.to_string());
                                }
                                Some(locs)
                            } else {
                                None
                            };
                            follower_resps.push((item.tx, r, appended_locs));
                        }
                        let head_locs = if want_sse {
                            let mut locs = Vec::new();
                            for d in &head.normalized_docs {
                                let loc = d.locator.trim();
                                if loc.is_empty() {
                                    locs.clear();
                                    break;
                                }
                                locs.push(loc.to_string());
                            }
                            Some(locs)
                        } else {
                            None
                        };

                        drop(wguard);

                        if let Some(locs) = head_locs {
                            self.emit_source_updated(&user.entry, &head.source_id, locs);
                        }
                        for (tx, r, locs_opt) in follower_resps {
                            if let Some(locs) = locs_opt {
                                self.emit_source_updated(&user.entry, &head.source_id, locs);
                            }
                            let _ = tx.send(Ok(r));
                        }
                        deliver_head(head_resp, head_tx, &mut leader_resp);
                    }
                    Err(e) => {
                        drop(wguard);
                        for item in accepted {
                            let _ = item.tx.send(Err(Box::new(item.payload)));
                        }
                        deliver_head(
                            source_error("put", &WorkspaceError::Store(e)),
                            head_tx,
                            &mut leader_resp,
                        );
                    }
                }
            }

            let mut cg = user.lite_write_coalescer.lock();
            if let Some(next_item) = cg.queue.pop_front() {
                current = Some((next_item.payload, Some(next_item.tx)));
            } else {
                cg.leader_active = false;
                guard.active = false;
                break;
            }
        }

        leader_resp.unwrap_or_else(|| {
            source_error("put", &WorkspaceError::Other("lite add panicked".into()))
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn lite_add_sync(
        self: &Arc<Self>,
        req: LiteAddRequest,
        source_id: String,
        op_id: String,
        client_digest: String,
        if_version: String,
        docs: Vec<LiteAddDocSpec>,
        normalized_docs: Vec<PutSourceDocumentRequest>,
    ) -> Response {
        let timeout = self.search_timeout.max(Duration::from_secs(30));
        let (ctx, _cancel) = CallContext::background().with_timeout(timeout);

        let acq = if !req.key.is_empty() {
            self.users.acquire_key(&ctx, &req.key, false)
        } else {
            self.users.acquire(&ctx, &req.user_id, true)
        };
        let user = match acq {
            Ok(Some(u)) => UserHold::new(Arc::clone(&self.users), u),
            Ok(None) => {
                return source_error("put", &WorkspaceError::Store(StoreError::SourceNotFound))
            }
            Err(e) => return source_error("put", &WorkspaceError::from_registry_err(e)),
        };

        self.lite_add_sync_with_user(
            &user.entry,
            req,
            source_id,
            op_id,
            client_digest,
            if_version,
            docs,
            normalized_docs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn lite_add_sync_with_user(
        self: &Arc<Self>,
        user_entry_ref: &Arc<UserEntry>,
        req: LiteAddRequest,
        source_id: String,
        op_id: String,
        client_digest: String,
        if_version: String,
        docs: Vec<LiteAddDocSpec>,
        normalized_docs: Vec<PutSourceDocumentRequest>,
    ) -> Response {
        let canonical_payload = CanonicalLiteAddPayload {
            if_version: &if_version,
            prepare: &req.prepare,
            records: docs.iter().map(CanonicalLiteAddRecord::from).collect(),
            route: "lite_add",
            source_id: &source_id,
            write_mode: &req.write_mode,
        };
        let encoded_digest = encode_request_digest(
            &client_digest,
            &canonical_request_digest(&canonical_payload),
        );

        let timeout = self.search_timeout.max(Duration::from_secs(30));
        let (ctx, _cancel) = CallContext::background().with_timeout(timeout);
        let user = user_entry_ref;

        let run_inline_prepare = |me: &Arc<Self>,
                                  user_entry: &Arc<UserEntry>|
         -> Result<(Source, OperationStatus), WorkspaceError> {
            let folded_slot: Arc<Mutex<Source>> = Arc::new(Mutex::new(Source::default()));
            let folded_slot_in = Arc::clone(&folded_slot);
            let sid = source_id.clone();
            let (_, op_out) = me.execute_operation(
                &ctx,
                user_entry,
                &op_id,
                &client_digest,
                &canonical_payload,
                TARGET_LITE_ADD,
                &source_id,
                true,
                ROUTE_OTHER,
                me.search_gate.as_ref(),
                None,
                move |op_ctx, runner| {
                    let folded = me.fold_source_batches(
                        op_ctx,
                        user_entry,
                        Some(runner.as_ref()),
                        &sid,
                        "",
                    )?;
                    check_op_runner_healthy(Some(runner.as_ref()))?;
                    *folded_slot_in.lock() = folded.clone();
                    let version = folded.version.clone();
                    Ok((
                        OpResultValue::Value(json!({ "source": to_v1_source(&folded) })),
                        version,
                    ))
                },
            )?;
            let mut folded_src = folded_slot.lock().clone();
            if folded_src.spec.id.is_empty() {
                if let Ok(s) = user_entry.agent().get_source(&source_id) {
                    folded_src = s;
                }
            }
            Ok((folded_src, op_out))
        };

        let write_add_replay = |prev: WriteReceipt| -> Response {
            let mut replay_map: serde_json::Map<String, JsonValue> =
                match serde_json::from_str::<JsonValue>(&prev.response_json) {
                    Ok(JsonValue::Object(m)) => m,
                    _ => serde_json::Map::new(),
                };
            replay_map.insert("replayed".to_string(), JsonValue::Bool(true));
            if !op_id.is_empty() {
                replay_map.insert("opId".to_string(), JsonValue::String(op_id.clone()));
                if !replay_map.contains_key("writeReceiptId") && !prev.receipt_id.is_empty() {
                    replay_map.insert(
                        "writeReceiptId".to_string(),
                        JsonValue::String(prev.receipt_id),
                    );
                }
            }
            if req.prepare == "inline" {
                let existing_op = user.store().get_operation(&op_id).ok();
                if let Some(st) = existing_op.filter(|s| s.state == OP_STATE_SUCCEEDED) {
                    if !st.result_json.is_empty() {
                        if let Ok(JsonValue::Object(op_res)) =
                            serde_json::from_str::<JsonValue>(&st.result_json)
                        {
                            if let Some(src_val) = op_res.get("source") {
                                if !src_val.is_null() {
                                    replay_map.insert("source".to_string(), src_val.clone());
                                }
                            }
                        }
                    }
                    if let Ok(st_val) = serde_json::to_value(&st) {
                        replay_map.insert("operation".to_string(), st_val);
                    }
                } else {
                    match run_inline_prepare(self, user) {
                        Ok((folded_src, op_st)) => {
                            if !folded_src.spec.id.is_empty() {
                                if let Ok(sv) = serde_json::to_value(to_v1_source(&folded_src)) {
                                    replay_map.insert("source".to_string(), sv);
                                }
                            }
                            if let Ok(ov) = serde_json::to_value(&op_st) {
                                replay_map.insert("operation".to_string(), ov);
                            }
                        }
                        Err(prep_err) => return source_error("consolidate", &prep_err),
                    }
                }
            }
            write_json(StatusCode::OK, &JsonValue::Object(replay_map))
        };

        let receipt_spec = if !op_id.is_empty() {
            Some(WriteReceiptSpec {
                op_id: op_id.clone(),
                action: TARGET_LITE_ADD.to_string(),
                source_id: source_id.clone(),
                request_digest: encoded_digest,
                build_response: None,
                committed: WriteReceipt::default(),
                replayed: false,
            })
        } else {
            None
        };

        let wguard = user.lock_writes();
        if let Some(ref rspec) = receipt_spec {
            match user.store().check_write_receipt_replay(rspec) {
                Ok(Some(prev)) => {
                    drop(wguard);
                    return write_add_replay(prev);
                }
                Ok(None) => {}
                Err(e) => {
                    drop(wguard);
                    return source_error("put", &WorkspaceError::Store(e));
                }
            }
        }

        let mut auto_create_spec: Option<SourceSpec> = None;
        let existing_src = match user.agent().get_source(&source_id) {
            Ok(src) => src,
            Err(e) if e.is_source_not_found() => {
                let mut spec = SourceSpec {
                    id: source_id.clone(),
                    name: first_non_empty(&[&req.source_name, &req.name, &source_id]).to_string(),
                    writes: "append".to_string(),
                    consolidation: "manual".to_string(),
                    ..Default::default()
                };
                if let Err(v_err) = validate_source_spec(&mut spec) {
                    drop(wguard);
                    return source_error("register", &WorkspaceError::Store(v_err));
                }
                auto_create_spec = Some(spec);
                Source::default()
            }
            Err(e) => {
                drop(wguard);
                return source_error("put", &WorkspaceError::Store(e));
            }
        };

        #[derive(Clone, Default)]
        struct SimDocState {
            exists: bool,
            pre_existing_doc: SourceDocument,
            current: SourceDocument,
            mutated_in_batch: bool,
            first_if_version: String,
            write_count: usize,
            final_req: PutSourceDocumentRequest,
        }

        let mut sim_by_id: HashMap<String, SimDocState> = HashMap::with_capacity(docs.len());
        let mut mutated_order: Vec<String> = Vec::with_capacity(docs.len());
        let mut any_replaced = false;
        let mut all_unchanged = true;

        let mut preloaded_docs: HashMap<String, SourceDocument> =
            if auto_create_spec.is_none() && existing_src.documents > 0 {
                let mut uniq_ids = Vec::with_capacity(normalized_docs.len());
                let mut seen_ids = HashSet::with_capacity(normalized_docs.len());
                for d in &normalized_docs {
                    if seen_ids.insert(d.id.as_str()) {
                        uniq_ids.push(d.id.clone());
                    }
                }
                match user
                    .store()
                    .get_source_documents_by_ids(&source_id, &uniq_ids)
                {
                    Ok(m) => m,
                    Err(e) => {
                        drop(wguard);
                        return source_error("put", &WorkspaceError::Store(e));
                    }
                }
            } else {
                HashMap::new()
            };

        for (i, raw_spec) in docs.iter().enumerate() {
            let mut put_req = normalized_docs[i].clone();
            let eff_if_ver = put_req.if_version.clone();
            if !sim_by_id.contains_key(&put_req.id) {
                let mut st = SimDocState::default();
                if let Some(ex) = preloaded_docs.remove(&put_req.id) {
                    st.exists = true;
                    st.pre_existing_doc = ex.clone();
                    st.current = ex;
                }
                sim_by_id.insert(put_req.id.clone(), st);
            }
            let st = sim_by_id.get_mut(&put_req.id).expect("sim entry inserted");

            if st.exists {
                let same_meta = (raw_spec.role.is_empty() || st.current.role == put_req.role)
                    && (raw_spec.title.is_empty() || st.current.title == put_req.title)
                    && (raw_spec.locator.is_empty() || st.current.locator == put_req.locator)
                    && (raw_spec.event_at.is_empty() || st.current.event_at == put_req.event_at)
                    && (raw_spec.supersedes.is_empty()
                        || st.current.supersedes == put_req.supersedes);
                let fill = match st.current.needs_position(put_req.position.as_ref()) {
                    Ok(f) => f,
                    Err(e) => {
                        drop(wguard);
                        return source_error("put", &WorkspaceError::Store(e));
                    }
                };
                let same = st.current.content == put_req.content && same_meta;
                if same && !fill {
                    if !eff_if_ver.is_empty()
                        && (st.mutated_in_batch || eff_if_ver != st.current.version)
                    {
                        drop(wguard);
                        return source_error(
                            "put",
                            &WorkspaceError::Store(StoreError::SourceConflict),
                        );
                    }
                    continue;
                }
                if same {
                    put_req.title = st.current.title.clone();
                    put_req.locator = st.current.locator.clone();
                    put_req.event_at = st.current.event_at.clone();
                    put_req.supersedes = st.current.supersedes.clone();
                } else if req.write_mode != "replace" {
                    let cur_ver = st.current.version.clone();
                    drop(wguard);
                    let mut resp = serde_json::Map::new();
                    resp.insert(
                        "code".to_string(),
                        JsonValue::String("replace_required".to_string()),
                    );
                    resp.insert(
                        "error".to_string(),
                        JsonValue::String(
                            "record already exists with different content; set writeMode=\"replace\" to overwrite"
                                .to_string(),
                        ),
                    );
                    resp.insert("sourceId".to_string(), JsonValue::String(source_id));
                    resp.insert("recordId".to_string(), JsonValue::String(put_req.id));
                    if !cur_ver.is_empty() {
                        resp.insert("currentVersion".to_string(), JsonValue::String(cur_ver));
                    }
                    return write_json(StatusCode::CONFLICT, &JsonValue::Object(resp));
                }
                if st.mutated_in_batch {
                    if !eff_if_ver.is_empty() {
                        drop(wguard);
                        return source_error(
                            "put",
                            &WorkspaceError::Store(StoreError::SourceConflict),
                        );
                    }
                } else {
                    if !eff_if_ver.is_empty() && eff_if_ver != st.current.version {
                        drop(wguard);
                        return source_error(
                            "put",
                            &WorkspaceError::Store(StoreError::SourceConflict),
                        );
                    }
                    st.first_if_version = eff_if_ver;
                }
                st.current = SourceDocument {
                    position: put_req.position.clone(),
                    source_id: source_id.clone(),
                    id: put_req.id.clone(),
                    role: put_req.role.clone(),
                    title: put_req.title.clone(),
                    content: put_req.content.clone(),
                    locator: put_req.locator.clone(),
                    event_at: put_req.event_at.clone(),
                    supersedes: put_req.supersedes.clone(),
                    ..Default::default()
                };
                if !st.mutated_in_batch {
                    st.mutated_in_batch = true;
                    mutated_order.push(put_req.id.clone());
                }
                st.write_count += 1;
                any_replaced = any_replaced || !same;
                all_unchanged = false;
                put_req.if_version = st.first_if_version.clone();
                put_req.force_replace = true;
                st.final_req = put_req;
                continue;
            }

            if !eff_if_ver.is_empty() {
                drop(wguard);
                return source_error("put", &WorkspaceError::Store(StoreError::SourceConflict));
            }
            st.exists = true;
            st.mutated_in_batch = true;
            st.first_if_version = String::new();
            st.write_count = 1;
            st.current = SourceDocument {
                position: put_req.position.clone(),
                source_id: source_id.clone(),
                id: put_req.id.clone(),
                role: put_req.role.clone(),
                title: put_req.title.clone(),
                content: put_req.content.clone(),
                locator: put_req.locator.clone(),
                event_at: put_req.event_at.clone(),
                supersedes: put_req.supersedes.clone(),
                ..Default::default()
            };
            mutated_order.push(put_req.id.clone());
            all_unchanged = false;
            st.final_req = put_req;
        }

        let build_add_resp = |src: &Source,
                              docs_out: &[SourceDocument],
                              replaced: bool,
                              unchanged: bool,
                              sid: &str,
                              oid: &str,
                              rev: &str,
                              receipt_id: &str|
         -> serde_json::Map<String, JsonValue> {
            let v1_records = to_v1_source_records(docs_out);
            let mut m = serde_json::Map::new();
            m.insert("sourceId".to_string(), JsonValue::String(sid.to_string()));
            m.insert(
                "source".to_string(),
                serde_json::to_value(to_v1_source(src)).unwrap_or(JsonValue::Null),
            );
            m.insert(
                "records".to_string(),
                serde_json::to_value(&v1_records).unwrap_or(JsonValue::Array(Vec::new())),
            );
            m.insert("written".to_string(), json!(v1_records.len()));
            m.insert("replaced".to_string(), JsonValue::Bool(replaced));
            m.insert("unchanged".to_string(), JsonValue::Bool(unchanged));
            m.insert("revision".to_string(), JsonValue::String(rev.to_string()));
            m.insert("replayed".to_string(), JsonValue::Bool(false));
            if v1_records.len() == 1 {
                let first_id = v1_records[0].id.clone();
                if let Ok(rv) = serde_json::to_value(&v1_records[0]) {
                    m.insert("record".to_string(), rv);
                }
                m.insert("recordId".to_string(), JsonValue::String(first_id));
            }
            if !oid.is_empty() {
                m.insert("opId".to_string(), JsonValue::String(oid.to_string()));
                if !receipt_id.is_empty() {
                    m.insert(
                        "writeReceiptId".to_string(),
                        JsonValue::String(receipt_id.to_string()),
                    );
                }
            }
            m
        };

        let pre_existing_by_id: Arc<HashMap<String, SourceDocument>> = Arc::new(
            sim_by_id
                .iter()
                .map(|(k, v)| (k.clone(), v.pre_existing_doc.clone()))
                .collect(),
        );
        let norm_ids: Arc<Vec<String>> =
            Arc::new(normalized_docs.iter().map(|d| d.id.clone()).collect());

        let resolve_written = |upserted: &[SourceDocument],
                               base_replaced: bool,
                               pre_map: &HashMap<String, SourceDocument>,
                               ids: &[String]|
         -> (Vec<SourceDocument>, bool) {
            let mut upserted_by_id = HashMap::with_capacity(upserted.len());
            let mut replaced = base_replaced;
            for d in upserted {
                upserted_by_id.insert(d.id.clone(), d.clone());
                if d.generation > 1 {
                    let prev_gen = pre_map.get(&d.id).map(|p| p.generation).unwrap_or(0);
                    if d.generation != prev_gen {
                        replaced = true;
                    }
                }
            }
            let mut out = Vec::with_capacity(ids.len());
            for id in ids {
                if let Some(d) = upserted_by_id.get(id) {
                    out.push(d.clone());
                } else if let Some(pre) = pre_map.get(id) {
                    out.push(pre.clone());
                } else {
                    out.push(SourceDocument::default());
                }
            }
            (out, replaced)
        };

        let written_docs: Vec<SourceDocument>;
        let updated_src: Source;
        let final_revision: String;
        let mut committed_receipt = WriteReceipt::default();

        if !all_unchanged {
            let sync_upserts: Vec<PutSourceDocumentRequest> = mutated_order
                .iter()
                .map(|id| sim_by_id[id].final_req.clone())
                .collect();
            let mut sync_req = SyncSourceRequest {
                source_id: source_id.clone(),
                upserts: sync_upserts,
                deletes: Vec::new(),
                auto_create_source: auto_create_spec,
                receipt: receipt_spec,
                build_response: None,
            };
            if sync_req.receipt.is_some() {
                let pre_map_cb = Arc::clone(&pre_existing_by_id);
                let ids_cb = Arc::clone(&norm_ids);
                let sid_cb = source_id.clone();
                let oid_cb = op_id.clone();
                let base_rep = any_replaced;
                sync_req.build_response = Some(Arc::new(
                    move |res: &SyncSourceResult, rev: &str, rid: &str| {
                        let (merged, replaced) =
                            resolve_written(&res.upserted, base_rep, &pre_map_cb, &ids_cb);
                        let map = build_add_resp(
                            &res.source,
                            &merged,
                            replaced,
                            false,
                            &sid_cb,
                            &oid_cb,
                            rev,
                            rid,
                        );
                        serde_json::to_string(&JsonValue::Object(map))
                            .unwrap_or_else(|_| "{}".to_string())
                    },
                ));
            }
            let sync_res = match user
                .store()
                .sync_source_documents(user.agent().overlay().map(|v| v.as_ref()), &mut sync_req)
            {
                Ok(r) => r,
                Err(e) => {
                    drop(wguard);
                    return source_error("put", &WorkspaceError::Store(e));
                }
            };
            if let Some(ref rspec) = sync_req.receipt {
                if rspec.replayed {
                    let prev = rspec.committed.clone();
                    drop(wguard);
                    return write_add_replay(prev);
                }
                committed_receipt = rspec.committed.clone();
            }
            let (merged, rep) =
                resolve_written(&sync_res.upserted, any_replaced, &pre_existing_by_id, &norm_ids);
            written_docs = merged;
            any_replaced = rep;
            updated_src = sync_res.source;
            final_revision = sync_res.revision;
        } else {
            written_docs = resolve_written(&[], any_replaced, &pre_existing_by_id, &norm_ids).0;
            updated_src = existing_src;
            let snap = match user.store().get(GetRequest {
                revision: String::new(),
                ids: Some(Vec::new()),
            }) {
                Ok(s) => s,
                Err(e) => {
                    drop(wguard);
                    return source_error("put", &WorkspaceError::Store(e));
                }
            };
            final_revision = snap.revision;
            if let Some(mut spec) = receipt_spec {
                let src_cb = updated_src.clone();
                let docs_cb = written_docs.clone();
                let sid_cb = source_id.clone();
                let oid_cb = op_id.clone();
                spec.build_response = Some(Arc::new(move |rev: &str, rid: &str| {
                    let map =
                        build_add_resp(&src_cb, &docs_cb, false, true, &sid_cb, &oid_cb, rev, rid);
                    serde_json::to_string(&JsonValue::Object(map))
                        .unwrap_or_else(|_| "{}".to_string())
                }));
                match user
                    .store()
                    .commit_unchanged_write_receipt(&spec, &final_revision)
                {
                    Ok((rec, replayed)) => {
                        if replayed {
                            drop(wguard);
                            return write_add_replay(rec);
                        }
                        committed_receipt = rec;
                    }
                    Err(e) => {
                        drop(wguard);
                        return source_error("put", &WorkspaceError::Store(e));
                    }
                }
            }
        }

        if any_replaced {
            let _ = user.store().redact_operation_cache_payloads(
                "source_replaced",
                std::slice::from_ref(&source_id),
                false,
            );
        }
        if updated_src.spec.consolidation == "background" && !all_unchanged {
            if let Some(ref sched) = self.sched {
                let total_len: usize = mutated_order
                    .iter()
                    .map(|id| sim_by_id[id].final_req.content.len())
                    .sum();
                sched.notify(user.key(), total_len as i64);
            }
        }

        let mut resp_map = build_add_resp(
            &updated_src,
            &written_docs,
            any_replaced,
            all_unchanged,
            &source_id,
            &op_id,
            &final_revision,
            &committed_receipt.receipt_id,
        );
        drop(wguard);

        if !all_unchanged {
            let mut appended = Vec::new();
            if !any_replaced {
                for id in &mutated_order {
                    let loc = sim_by_id[id].final_req.locator.trim();
                    if loc.is_empty() {
                        appended.clear();
                        break;
                    }
                    appended.push(loc.to_string());
                }
            }
            self.emit_source_updated(user, &source_id, appended);
        }

        if req.prepare == "inline" {
            match run_inline_prepare(self, user) {
                Ok((folded_src, op_st)) => {
                    if !folded_src.spec.id.is_empty() {
                        if let Ok(sv) = serde_json::to_value(to_v1_source(&folded_src)) {
                            resp_map.insert("source".to_string(), sv);
                        }
                    }
                    if let Ok(ov) = serde_json::to_value(&op_st) {
                        resp_map.insert("operation".to_string(), ov);
                    }
                    self.emit_consolidated(user, &source_id, &Scope::default(), None);
                }
                Err(prep_err) => return source_error("consolidate", &prep_err),
            }
        }

        write_json(StatusCode::OK, &JsonValue::Object(resp_map))
    }

    pub async fn serve_lite_search(self: Arc<Self>, req: Request) -> Response {
        let Ok((parts, parsed)) = read_strict_body::<LiteSearchRequest>(req, 256 << 10).await
        else {
            return write_lite_add_error(
                StatusCode::BAD_REQUEST,
                "invalid_search",
                "Invalid search request body",
            );
        };
        let mut owner = ViewOwner {
            user_id: parsed.user_id.clone(),
            key: parsed.key.clone(),
        };
        if let Err(resp) = self.resolve_owner(&parts.extensions, &mut owner) {
            return resp;
        }
        let admin = parts.extensions.get::<ViewAdminMarker>().is_some();
        if (!owner.key.is_empty()
            && (!admin || !is_user_key(&owner.key) || !owner.user_id.is_empty()))
            || (owner.key.is_empty()
                && (owner.user_id.trim().is_empty() || owner.user_id.len() > 512))
        {
            return write_lite_add_error(
                StatusCode::BAD_REQUEST,
                "invalid_search",
                "Invalid or missing userId",
            );
        }

        let query = parsed.query.trim().to_string();
        if query.is_empty() || query.len() > 16_000 {
            return write_lite_add_error(
                StatusCode::BAD_REQUEST,
                "invalid_search",
                "query is required and must be <= 16000 valid UTF-8 bytes",
            );
        }
        if parsed.recent.len() > 10 {
            return write_lite_add_error(
                StatusCode::BAD_REQUEST,
                "invalid_search",
                "recent cannot exceed 10 messages",
            );
        }
        let mut recent = Vec::with_capacity(parsed.recent.len());
        for m in &parsed.recent {
            let role = m.role.trim();
            let text = m.text.trim();
            if (role != "user" && role != "assistant") || text.is_empty() || text.len() > 8_000 {
                return write_lite_add_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_search",
                    "recent messages must have role user or assistant and 1..8000 valid UTF-8 bytes of text",
                );
            }
            recent.push(Message {
                role: role.to_string(),
                text: text.to_string(),
            });
        }
        let source_ids_present = parsed.source_ids.is_some();
        let source_ids = parsed.source_ids.unwrap_or_default();
        if source_ids.len() > 32 {
            return write_lite_add_error(
                StatusCode::BAD_REQUEST,
                "invalid_search",
                "sourceIds cannot exceed 32 items",
            );
        }
        for sid in &source_ids {
            if !valid_source_id(sid) {
                return source_error(
                    "search",
                    &WorkspaceError::Store(StoreError::source_invalid()),
                );
            }
        }
        if !(0..=100).contains(&parsed.top_k) {
            return write_lite_add_error(
                StatusCode::BAD_REQUEST,
                "invalid_search",
                "topK must be between 0 and 100",
            );
        }
        let top_k = parsed.top_k as usize;
        if parsed.max_characters != 0 && !(256..=16_000).contains(&parsed.max_characters) {
            return write_lite_add_error(
                StatusCode::BAD_REQUEST,
                "invalid_search",
                "maxCharacters must be between 256 and 16000",
            );
        }
        let max_chars = parsed.max_characters as usize;

        let op_id = parsed.op_id.trim().to_string();
        let client_digest = parsed.request_digest.trim().to_string();
        if op_id.len() > 256 || client_digest.len() > 512 {
            return write_lite_add_error(
                StatusCode::BAD_REQUEST,
                "invalid_search",
                "Invalid opId or requestDigest",
            );
        }

        if !self.has_models()
            && !self.aml_compat
            && self.search_gate.is_none()
        {
            if let Some(user_hold) = self.users.try_acquire_ready_owner(admin, &owner) {
                return self
                    .serve_lite_search_model_free_fast(
                        user_hold,
                        owner,
                        query,
                        recent,
                        source_ids,
                        source_ids_present,
                        top_k,
                        max_chars,
                        op_id,
                        client_digest,
                    )
                    .await;
            }
        }

        let me = Arc::clone(&self);
        tokio::task::spawn_blocking(move || {
            me.lite_search_sync(
                owner,
                query,
                recent,
                source_ids,
                source_ids_present,
                top_k,
                max_chars,
                op_id,
                client_digest,
            )
        })
        .await
        .unwrap_or_else(|_| {
            source_error("search", &WorkspaceError::Other("lite search panicked".into()))
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn serve_lite_search_model_free_fast(
        self: Arc<Self>,
        user_hold: UserHold,
        owner: ViewOwner,
        query: String,
        recent: Vec<Message>,
        source_ids: Vec<String>,
        source_ids_present: bool,
        top_k: usize,
        max_chars: usize,
        op_id: String,
        client_digest: String,
    ) -> Response {
        struct InFlightOpGuard {
            entry: Arc<UserEntry>,
            op_id: Option<String>,
        }
        impl Drop for InFlightOpGuard {
            fn drop(&mut self) {
                if let Some(ref id) = self.op_id {
                    self.entry.lite_search_coalescer.lock().in_flight_ops.remove(id);
                }
            }
        }

        if !source_ids.is_empty() {
            if let Err(e) = user_hold.agent().check_sources_exist(&source_ids) {
                return source_error("search", &WorkspaceError::Store(e));
            }
        }

        let timeout = self.search_timeout.max(Duration::from_secs(30));
        let (ctx, _cancel) = CallContext::background().with_timeout(timeout);

        let mut eff_top_k = self.top_k(top_k);
        if self.max_items > 0 {
            eff_top_k = eff_top_k.min(self.max_items);
        }
        let mut eff_max_chars = max_chars;
        if eff_max_chars == 0 {
            eff_max_chars = 1200;
            if let Some(ref vc) = self.config.memory_config.view {
                if vc.character_limit() > 0 {
                    eff_max_chars = vc.character_limit();
                }
            }
        }

        let mut sorted_srcs = source_ids.clone();
        sorted_srcs.sort();
        let built_spec = ViewSpec {
            id: "lite-search".to_string(),
            task: query.clone(),
            source: "search".to_string(),
            scope: Scope {
                source_ids: sorted_srcs.clone(),
                ..Default::default()
            },
            top_k: eff_top_k,
            max_items: eff_top_k,
            max_characters: eff_max_chars,
            preset: PRESET_HORIZON_V1.to_string(),
            ..Default::default()
        };

        let canonical_payload = CanonicalLiteSearchPayload {
            max_characters: eff_max_chars,
            policy: self.view_search_policy(),
            preset: built_spec.preset.clone(),
            query: query.clone(),
            recent: recent
                .iter()
                .map(|m| CanonicalLiteMessage {
                    role: m.role.clone(),
                    text: m.text.clone(),
                })
                .collect(),
            route: "lite_search",
            signature: self.current_build_signature(&built_spec),
            source_ids: if source_ids_present || !sorted_srcs.is_empty() {
                Some(sorted_srcs.clone())
            } else {
                None
            },
            top_k: eff_top_k,
        };
        let encoded_digest = encode_request_digest(
            &client_digest,
            &canonical_request_digest(&canonical_payload),
        );
        let target_id = if sorted_srcs.is_empty() {
            DEFAULT_LITE_SOURCE_ID.to_string()
        } else {
            sorted_srcs.join(",")
        };

        let explicit_op = !op_id.is_empty();
        let mut inflight_guard = InFlightOpGuard {
            entry: Arc::clone(&user_hold.entry),
            op_id: None,
        };
        if explicit_op {
            let active_key = format!("{}\0{}", user_hold.key(), op_id);
            let eligible = !user_hold.has_pending_op_recovery()
                && !self.active_ops.lock().contains_key(&active_key)
                && matches!(
                    user_hold.store().check_operation_replay(
                        &op_id,
                        TARGET_LITE_SEARCH,
                        &encoded_digest
                    ),
                    Ok(None)
                )
                && matches!(user_hold.store().lookup_write_receipt(&op_id), Ok(None))
                && user_hold
                    .lite_search_coalescer
                    .lock()
                    .in_flight_ops
                    .insert(op_id.clone());
            if !eligible {
                drop(inflight_guard);
                drop(user_hold);
                let me = Arc::clone(&self);
                return tokio::task::spawn_blocking(move || {
                    me.lite_search_sync(
                        owner,
                        query,
                        recent,
                        source_ids,
                        source_ids_present,
                        top_k,
                        max_chars,
                        op_id,
                        client_digest,
                    )
                })
                .await
                .unwrap_or_else(|_| {
                    source_error("search", &WorkspaceError::Other("lite search panicked".into()))
                });
            }
            inflight_guard.op_id = Some(op_id.clone());
        }

        let effective_op_id = if explicit_op {
            op_id.clone()
        } else {
            format!("op_auto_{}", new_request_id())
        };

        let prep_res: Result<PreparedLiteSearchCommit, ()> = (|| {
            let (lex_items, lex_view) = self
                .lexical_search_for_scope(
                    &ctx,
                    &user_hold.entry,
                    &built_spec.scope,
                    &built_spec.task,
                    &recent,
                    eff_top_k,
                )
                .map_err(|_| ())?;
            let mut snap_val = self.view_search_snapshot_with_user(
                Some(&user_hold.entry),
                &built_spec,
                lex_items,
                &lex_view,
            );
            let (trimmed_items, trimmed_sources, rendered_content) =
                trim_items_by_unicode_chars(&snap_val.items, &snap_val.sources, max_chars);
            snap_val.items = trimmed_items.clone();
            snap_val.sources = trimmed_sources.clone();

            let mut summaries = build_citation_summaries(
                &user_hold.store(),
                &snap_val.raw_revision,
                &trimmed_items,
                &trimmed_sources,
            )
            .map_err(|_| ())?;
            if self.current_safety_mask() {
                for cites in summaries.values_mut() {
                    for c in cites.iter_mut() {
                        c.title = mask(&c.title).0;
                    }
                }
            }

            let mask_on = self.current_safety_mask();
            let sig_fn = self.build_signature_fn();
            verify_snapshot_deliverable(
                &user_hold.store(),
                self.users.dir(user_hold.key()),
                &built_spec,
                Some(&snap_val),
                &self.view_search_policy(),
                CURRENT_DELIVERY_POLICY_VERSION,
                Some(mask_on),
                Some(&sig_fn),
            )
            .map_err(|_| ())?;

            let fallback = if explicit_op {
                Some(Box::new(LiteSearchFallbackArgs {
                    owner: owner.clone(),
                    query: query.clone(),
                    recent: recent.clone(),
                    source_ids: source_ids.clone(),
                    source_ids_present,
                    top_k,
                    max_chars,
                    op_id: effective_op_id.clone(),
                    client_digest: client_digest.clone(),
                }))
            } else {
                None
            };

            Ok(PreparedLiteSearchCommit {
                op_id: effective_op_id.clone(),
                target_id,
                encoded_digest,
                built_spec,
                snap_val,
                rendered_content,
                trimmed_items,
                trimmed_sources,
                summaries,
                fallback,
            })
        })();

        let prepared = match prep_res {
            Ok(p) => {
                let _ = inflight_guard.op_id.take();
                p
            }
            Err(()) => {
                drop(inflight_guard);
                drop(user_hold);
                let me = Arc::clone(&self);
                return tokio::task::spawn_blocking(move || {
                    me.lite_search_sync(
                        owner,
                        query,
                        recent,
                        source_ids,
                        source_ids_present,
                        top_k,
                        max_chars,
                        effective_op_id,
                        client_digest,
                    )
                })
                .await
                .unwrap_or_else(|_| {
                    source_error("search", &WorkspaceError::Other("lite search panicked".into()))
                });
            }
        };

        let mut prep_opt = Some(prepared);
        let rx_opt = {
            let mut cg = user_hold.lite_search_coalescer.lock();
            if cg.leader_active {
                let (tx, rx) = oneshot::channel();
                cg.queue.push_back(CoalescedLiteSearchItem {
                    prepared: prep_opt.take().expect("prepared present"),
                    tx,
                });
                Some(rx)
            } else {
                cg.leader_active = true;
                None
            }
        };

        if let Some(rx) = rx_opt {
            drop(user_hold);
            return rx.await.unwrap_or_else(|_| {
                source_error("search", &WorkspaceError::Other("lite search panicked".into()))
            });
        }

        let leader_prep = prep_opt.take().expect("leader prepared present");
        let me = Arc::clone(&self);
        tokio::task::spawn_blocking(move || {
            me.run_coalesced_lite_search_leader(user_hold, leader_prep)
        })
        .await
        .unwrap_or_else(|_| {
            source_error("search", &WorkspaceError::Other("lite search panicked".into()))
        })
    }

    fn run_coalesced_lite_search_leader(
        self: &Arc<Self>,
        user: UserHold,
        first: PreparedLiteSearchCommit,
    ) -> Response {
        struct SearchLeaderGuard<'a> {
            entry: &'a UserEntry,
            active: bool,
        }
        impl Drop for SearchLeaderGuard<'_> {
            fn drop(&mut self) {
                if !self.active {
                    return;
                }
                let remaining: Vec<CoalescedLiteSearchItem> = {
                    let mut cg = self.entry.lite_search_coalescer.lock();
                    cg.leader_active = false;
                    cg.in_flight_ops.clear();
                    cg.queue.drain(..).collect()
                };
                for item in remaining {
                    let _ = item.tx.send(source_error(
                        "search",
                        &WorkspaceError::Other("lite search panicked".into()),
                    ));
                }
            }
        }

        let mut guard = SearchLeaderGuard {
            entry: &user.entry,
            active: true,
        };
        let mut leader_resp: Option<Response> = None;
        let mut current: Option<(PreparedLiteSearchCommit, Option<oneshot::Sender<Response>>)> =
            Some((first, None));

        while let Some((head, head_tx)) = current.take() {
            let deliver =
                |resp: Response,
                 tx_opt: Option<oneshot::Sender<Response>>,
                 slot: &mut Option<Response>| {
                    if let Some(tx) = tx_opt {
                        let _ = tx.send(resp);
                    } else {
                        *slot = Some(resp);
                    }
                };

            let wguard = user.lock_writes();
            let followers: Vec<CoalescedLiteSearchItem> = {
                let mut cg = user.lite_search_coalescer.lock();
                let take_n = cg.queue.len().min(64);
                cg.queue.drain(..take_n).collect()
            };

            let store = user.store();
            let cur_rev = store.current_revision().unwrap_or_default();
            let policy = self.view_search_policy();
            let mask_on = self.current_safety_mask();
            let sig_fn = self.build_signature_fn();
            let user_dir = self.users.dir(user.key());

            let verify_if_changed = |p: &PreparedLiteSearchCommit| -> Result<(), WorkspaceError> {
                if !cur_rev.is_empty() && cur_rev == p.snap_val.raw_revision {
                    return Ok(());
                }
                verify_snapshot_deliverable(
                    &store,
                    user_dir.clone(),
                    &p.built_spec,
                    Some(&p.snap_val),
                    &policy,
                    CURRENT_DELIVERY_POLICY_VERSION,
                    Some(mask_on),
                    Some(&sig_fn),
                )
                .map(|_| ())
                .map_err(|f_err| {
                    op_security_fence_from_err(
                        &p.op_id,
                        &p.snap_val.raw_revision,
                        WorkspaceError::from(f_err),
                    )
                })
            };

            let persist_failed_op = |p: &PreparedLiteSearchCommit, err: &WorkspaceError| {
                if store
                    .create_or_get_operation(
                        OperationStatus {
                            op_id: p.op_id.clone(),
                            target_kind: TARGET_LITE_SEARCH.to_string(),
                            target_id: p.target_id.clone(),
                            request_digest: p.encoded_digest.clone(),
                            ..Default::default()
                        },
                        false,
                    )
                    .is_ok()
                {
                    let _ = store.finish_operation_failed_or_unknown(
                        &p.op_id,
                        false,
                        &err.to_string(),
                    );
                }
            };

            let mut valid_batch: Vec<(PreparedLiteSearchCommit, Option<oneshot::Sender<Response>>)> =
                Vec::with_capacity(1 + followers.len());
            let mut raced_fallbacks: Vec<(Box<LiteSearchFallbackArgs>, Option<oneshot::Sender<Response>>)> =
                Vec::new();
            let mut finished_explicit_ids: Vec<String> = Vec::new();

            let mut classify_item =
                |mut p: PreparedLiteSearchCommit, tx_opt: Option<oneshot::Sender<Response>>| {
                    if p.fallback.is_some() {
                        finished_explicit_ids.push(p.op_id.clone());
                        let raced = !matches!(
                            store.check_operation_replay(
                                &p.op_id,
                                TARGET_LITE_SEARCH,
                                &p.encoded_digest
                            ),
                            Ok(None)
                        ) || !matches!(store.lookup_write_receipt(&p.op_id), Ok(None));
                        if raced {
                            if let Some(fb) = p.fallback.take() {
                                raced_fallbacks.push((fb, tx_opt));
                                return;
                            }
                        }
                    }
                    match verify_if_changed(&p) {
                        Ok(()) => valid_batch.push((p, tx_opt)),
                        Err(f_err) => {
                            persist_failed_op(&p, &f_err);
                            deliver(source_error("search", &f_err), tx_opt, &mut leader_resp);
                        }
                    }
                };

            classify_item(head, head_tx);
            for f in followers {
                classify_item(f.prepared, Some(f.tx));
            }

            if !valid_batch.is_empty() {
                let mut tx_channels: Vec<Option<oneshot::Sender<Response>>> =
                    Vec::with_capacity(valid_batch.len());
                let mut batch_reqs: Vec<InstantOperationRequest> =
                    Vec::with_capacity(valid_batch.len());

                for (fp, ftx_opt) in valid_batch {
                    tx_channels.push(ftx_opt);
                    let rev = fp.snap_val.raw_revision.clone();
                    let no_ev = fp.snap_val.no_evidence;
                    let built_mask = fp.snap_val.built_mask;
                    let stats = fp.snap_val.stats;
                    let content = fp.rendered_content;
                    let items = fp.trimmed_items;
                    let sources = fp.trimmed_sources;
                    let summaries = fp.summaries;

                    batch_reqs.push(InstantOperationRequest {
                        op: OperationStatus {
                            op_id: fp.op_id,
                            target_kind: TARGET_LITE_SEARCH.to_string(),
                            target_id: fp.target_id,
                            request_digest: fp.encoded_digest,
                            ..Default::default()
                        },
                        enforce_target_lock: false,
                        result_version: rev,
                        settled_watermarks: None,
                        build_result: Box::new(move |st| {
                            let val = json!({
                                "mode": "lexical-only",
                                "content": content,
                                "items": items,
                                "searchItems": items,
                                "citationSummaries": summaries,
                                "sources": sources,
                                "noEvidence": no_ev,
                                "builtMask": built_mask,
                                "stats": stats,
                                "opId": st.op_id,
                                "operation": st,
                            });
                            Ok(serde_json::to_string(&val)?)
                        }),
                    });
                }

                let batch_res = store.complete_operations_batch(batch_reqs);
                if !finished_explicit_ids.is_empty() {
                    let mut cg = user.lite_search_coalescer.lock();
                    for id in &finished_explicit_ids {
                        cg.in_flight_ops.remove(id);
                    }
                }
                drop(wguard);

                match batch_res {
                    Ok(item_results) => {
                        for (res_item, tx_opt) in item_results.into_iter().zip(tx_channels) {
                            let resp = match res_item {
                                Ok((st, _)) => {
                                    write_raw_json(StatusCode::OK, st.result_json.into_bytes())
                                }
                                Err(e) => source_error("search", &WorkspaceError::Store(e)),
                            };
                            deliver(resp, tx_opt, &mut leader_resp);
                        }
                    }
                    Err(e) => {
                        let ws_err = WorkspaceError::Store(e);
                        for tx_opt in tx_channels {
                            deliver(source_error("search", &ws_err), tx_opt, &mut leader_resp);
                        }
                    }
                }
            } else {
                if !finished_explicit_ids.is_empty() {
                    let mut cg = user.lite_search_coalescer.lock();
                    for id in &finished_explicit_ids {
                        cg.in_flight_ops.remove(id);
                    }
                }
                drop(wguard);
            }

            for (fb, tx_opt) in raced_fallbacks {
                let resp = self.lite_search_sync(
                    fb.owner,
                    fb.query,
                    fb.recent,
                    fb.source_ids,
                    fb.source_ids_present,
                    fb.top_k,
                    fb.max_chars,
                    fb.op_id,
                    fb.client_digest,
                );
                deliver(resp, tx_opt, &mut leader_resp);
            }

            let mut cg = user.lite_search_coalescer.lock();
            if let Some(next_item) = cg.queue.pop_front() {
                current = Some((next_item.prepared, Some(next_item.tx)));
            } else {
                cg.leader_active = false;
                guard.active = false;
                break;
            }
        }

        leader_resp.unwrap_or_else(|| {
            source_error("search", &WorkspaceError::Other("lite search panicked".into()))
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn lite_search_sync(
        self: &Arc<Self>,
        owner: ViewOwner,
        query: String,
        recent: Vec<Message>,
        source_ids: Vec<String>,
        source_ids_present: bool,
        top_k: usize,
        max_chars: usize,
        op_id: String,
        client_digest: String,
    ) -> Response {
        let timeout = self.search_timeout.max(Duration::from_secs(30));
        let (ctx, _cancel) = CallContext::background().with_timeout(timeout);

        let acq = if !owner.key.is_empty() {
            self.users.acquire_key(&ctx, &owner.key, false)
        } else {
            self.users
                .acquire(&ctx, &owner.user_id, !op_id.is_empty())
        };
        let user = match acq {
            Ok(Some(u)) => UserHold::new(Arc::clone(&self.users), u),
            Ok(None) => {
                if !source_ids.is_empty() {
                    return source_error(
                        "search",
                        &WorkspaceError::Store(StoreError::SourceNotFound),
                    );
                }
                let mode = if self.has_models() {
                    "grounded"
                } else {
                    "lexical-only"
                };
                return write_json(
                    StatusCode::OK,
                    &json!({
                        "mode": mode,
                        "content": "",
                        "items": Vec::<SearchItem>::new(),
                        "searchItems": Vec::<SearchItem>::new(),
                        "citationSummaries": HashMap::<String, Vec<CitationSummary>>::new(),
                        "sources": BTreeMap::<String, Vec<Reference>>::new(),
                        "noEvidence": true,
                        "stats": ReadStats::default(),
                    }),
                );
            }
            Err(e) => return source_error("search", &WorkspaceError::from_registry_err(e)),
        };

        if !source_ids.is_empty() {
            if let Err(e) = user.agent().check_sources_exist(&source_ids) {
                return source_error("search", &WorkspaceError::Store(e));
            }
        }

        let mut eff_top_k = self.top_k(top_k);
        if self.max_items > 0 {
            eff_top_k = eff_top_k.min(self.max_items);
        }
        let mut eff_max_chars = max_chars;
        if eff_max_chars == 0 {
            eff_max_chars = 1200;
            if let Some(ref vc) = self.config.memory_config.view {
                if vc.character_limit() > 0 {
                    eff_max_chars = vc.character_limit();
                }
            }
        }

        let mut sorted_srcs = source_ids;
        sorted_srcs.sort();
        let built_spec = ViewSpec {
            id: "lite-search".to_string(),
            task: query.clone(),
            source: "search".to_string(),
            scope: Scope {
                source_ids: sorted_srcs.clone(),
                ..Default::default()
            },
            top_k: eff_top_k,
            max_items: eff_top_k,
            max_characters: eff_max_chars,
            preset: PRESET_HORIZON_V1.to_string(),
            ..Default::default()
        };

        let canonical_payload = CanonicalLiteSearchPayload {
            max_characters: eff_max_chars,
            policy: self.view_search_policy(),
            preset: built_spec.preset.clone(),
            query: query.clone(),
            recent: recent
                .iter()
                .map(|m| CanonicalLiteMessage {
                    role: m.role.clone(),
                    text: m.text.clone(),
                })
                .collect(),
            route: "lite_search",
            signature: self.current_build_signature(&built_spec),
            source_ids: if source_ids_present || !sorted_srcs.is_empty() {
                Some(sorted_srcs.clone())
            } else {
                None
            },
            top_k: eff_top_k,
        };

        let target_id = if sorted_srcs.is_empty() {
            DEFAULT_LITE_SOURCE_ID.to_string()
        } else {
            sorted_srcs.join(",")
        };

        let built_snap_slot: Arc<Mutex<Option<ViewSearchSnapshot>>> = Arc::new(Mutex::new(None));
        let built_snap_for_around = Arc::clone(&built_snap_slot);
        let built_spec_for_around = built_spec.clone();
        let user_for_verify = Arc::clone(&user.entry);
        let user_for_around = Arc::clone(&user.entry);
        let me_verify = Arc::clone(self);
        let me_around = Arc::clone(self);
        let op_id_for_around = op_id.clone();

        let hooks = OpHooks {
            verify_deliverable: Some(Box::new(move |v_ctx, st, raw_json| {
                me_verify.verify_search_operation_deliverable(v_ctx, &user_for_verify, st, raw_json)
            })),
            around_complete: Some(Box::new(move |commit_fn| {
                let _wguard = user_for_around.lock_writes();
                if let Some(ref snap) = *built_snap_for_around.lock() {
                    if !me_around.aml_compat {
                        let mask_on = me_around.current_safety_mask();
                        let sig_fn = me_around.build_signature_fn();
                        if let Err(f_err) = verify_snapshot_deliverable(
                            &user_for_around.store(),
                            me_around.users.dir(user_for_around.key()),
                            &built_spec_for_around,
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

        let built_snap_in = Arc::clone(&built_snap_slot);
        let user_in = Arc::clone(&user.entry);
        let me_in = Arc::clone(self);

        let res = self.execute_operation_with_hooks(
            &ctx,
            &user.entry,
            &op_id,
            &client_digest,
            &canonical_payload,
            TARGET_LITE_SEARCH,
            &target_id,
            false,
            ROUTE_SEARCH,
            self.search_gate.as_ref(),
            None,
            hooks,
            move |op_ctx, runner| {
                let (mut snap_val, mode) = if !me_in.has_models() {
                    let (lex_items, lex_view) = me_in.lexical_search_for_scope(
                        op_ctx,
                        &user_in,
                        &built_spec.scope,
                        &built_spec.task,
                        &recent,
                        eff_top_k,
                    )?;
                    let snap = me_in.view_search_snapshot_with_user(
                        Some(&user_in),
                        &built_spec,
                        lex_items,
                        &lex_view,
                    );
                    (snap, "lexical-only")
                } else {
                    let snap =
                        me_in.build_search_snapshot(op_ctx, &user_in, &built_spec, &recent)?;
                    (snap, "grounded")
                };
                check_op_runner_healthy(Some(runner.as_ref()))?;

                let (trimmed_items, trimmed_sources, rendered_content) =
                    trim_items_by_unicode_chars(&snap_val.items, &snap_val.sources, max_chars);
                snap_val.items = trimmed_items.clone();
                snap_val.sources = trimmed_sources.clone();
                *built_snap_in.lock() = Some(snap_val.clone());

                let mut summaries = build_citation_summaries(
                    &user_in.store(),
                    &snap_val.raw_revision,
                    &trimmed_items,
                    &trimmed_sources,
                )?;
                if me_in.current_safety_mask() {
                    for cites in summaries.values_mut() {
                        for c in cites.iter_mut() {
                            c.title = mask(&c.title).0;
                        }
                    }
                }

                let raw_rev = snap_val.raw_revision.clone();
                let no_evidence = snap_val.no_evidence;
                let built_mask = snap_val.built_mask;
                let stats = snap_val.stats.clone();

                Ok((
                    OpResultValue::Builder(Box::new(move |st: &OperationStatus| {
                        json!({
                            "mode": mode,
                            "content": rendered_content,
                            "items": trimmed_items,
                            "searchItems": trimmed_items,
                            "citationSummaries": summaries,
                            "sources": trimmed_sources,
                            "noEvidence": no_evidence,
                            "builtMask": built_mask,
                            "stats": stats,
                            "opId": st.op_id,
                            "operation": st,
                        })
                    })),
                    raw_rev,
                ))
            },
        );

        match res {
            Ok((raw_json, _)) => write_raw_json(StatusCode::OK, raw_json),
            Err(e) => source_error("search", &e),
        }
    }

    pub fn mount_lite_disabled_routes(self: &Arc<Self>, mut router: Router) -> Router {
        const PATTERNS: &[&str] = &[
            "/v1/sources",
            "/v1/sources/",
            "/v1/sources/*rest",
            "/v1/views",
            "/v1/views/",
            "/v1/views/*rest",
            "/v1/workspace/",
            "/v1/workspace/*rest",
            "/v1/citations/",
            "/v1/citations/*rest",
        ];
        for &pat in PATTERNS {
            let s = Arc::clone(self);
            router = router.route(
                pat,
                any(move |req: Request| {
                    let s = Arc::clone(&s);
                    async move {
                        s.run_instrumented(ROUTE_OTHER, || async move {
                            if let Some(resp) = reject_restricted_user_token(req.headers()) {
                                return resp;
                            }
                            write_json(
                                StatusCode::NOT_FOUND,
                                &json!({
                                    "code": "lite_mode_disabled",
                                    "error": "endpoint is disabled in lite mode",
                                }),
                            )
                        })
                        .await
                    }
                }),
            );
        }
        router
    }
}
