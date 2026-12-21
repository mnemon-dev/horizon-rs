use std::sync::Arc;
use std::time::Duration;

use axum::extract::Request;
use axum::http::StatusCode;
use axum::response::Response;
use horizon_llm::CallContext;
use horizon_store::SessionPosition;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as JsonValue};
use sha2::{Digest, Sha256};

use crate::error::{source_error, write_json, write_lite_add_error, WorkspaceError};
use crate::lite::{first_non_empty, LiteAddRecord, LiteAddRequest};
use crate::operations::read_strict_body;
use crate::registry::UserHold;
use crate::server::{Server, ViewAdminMarker};
use crate::stores::is_user_key;
use crate::v1_records::{SourceRequest, ViewOwner};

fn null_as_empty<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<String>::deserialize(deserializer)?.unwrap_or_default())
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrimitiveWriteRecord {
    #[serde(rename = "position", default, skip_serializing_if = "Option::is_none")]
    pub position: Option<SessionPosition>,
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
    #[serde(rename = "ifVersion", default, deserialize_with = "null_as_empty")]
    pub if_version: String,
    #[serde(rename = "contentHash", default, deserialize_with = "null_as_empty")]
    pub content_hash: String,
}

impl PrimitiveWriteRecord {
    fn into_lite(self) -> LiteAddRecord {
        LiteAddRecord {
            position: self.position,
            id: self.id,
            role: self.role,
            title: self.title,
            content: self.content,
            locator: self.locator,
            event_at: self.event_at,
            supersedes: self.supersedes,
            if_version: self.if_version,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrimitiveWriteRequest {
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
    #[serde(rename = "contentHash", default, deserialize_with = "null_as_empty")]
    pub content_hash: String,
    #[serde(rename = "eventAt", default, deserialize_with = "null_as_empty")]
    pub event_at: String,
    #[serde(rename = "supersedes", default)]
    pub supersedes: Vec<String>,
    #[serde(rename = "record", default)]
    pub record: Option<PrimitiveWriteRecord>,
    #[serde(rename = "records", default)]
    pub records: Vec<PrimitiveWriteRecord>,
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

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrimitiveConsolidateRequest {
    #[serde(rename = "userId", default, deserialize_with = "null_as_empty")]
    pub user_id: String,
    #[serde(rename = "key", default, deserialize_with = "null_as_empty")]
    pub key: String,
    #[serde(rename = "sourceId", default, deserialize_with = "null_as_empty")]
    pub source_id: String,
    #[serde(rename = "sourceIds", default)]
    pub source_ids: Vec<String>,
    #[serde(rename = "opId", default, deserialize_with = "null_as_empty")]
    pub op_id: String,
    #[serde(rename = "requestDigest", default, deserialize_with = "null_as_empty")]
    pub request_digest: String,
}

pub fn deterministic_locator_record_id(locator: &str) -> String {
    let sum = Sha256::digest(locator.trim().as_bytes());
    format!("loc-{}", hex::encode(&sum[..16]))
}

pub fn sha256_prefix_32(text: &str) -> String {
    let sum = Sha256::digest(text.as_bytes());
    hex::encode(&sum[..16])
}

pub fn verify_optional_hash(content: &str, expected: &str) -> bool {
    let exp = expected.trim();
    if exp.is_empty() {
        return true;
    }
    let full = Sha256::digest(content.as_bytes());
    let full_hex = hex::encode(full);
    let short_hex = sha256_prefix_32(content);
    exp.eq_ignore_ascii_case(&short_hex) || exp.eq_ignore_ascii_case(&full_hex)
}

impl Server {
    pub async fn serve_primitive_write(self: Arc<Self>, req: Request) -> Response {
        let Ok((parts, parsed)) = read_strict_body::<PrimitiveWriteRequest>(req, 4 << 20).await
        else {
            return write_lite_add_error(
                StatusCode::BAD_REQUEST,
                "invalid_write",
                "Invalid write request body",
            );
        };

        if !parsed.content.is_empty()
            && !verify_optional_hash(&parsed.content, &parsed.content_hash)
        {
            return write_lite_add_error(
                StatusCode::BAD_REQUEST,
                "content_hash_mismatch",
                "contentHash does not match content SHA-256",
            );
        }
        if let Some(ref rec) = parsed.record {
            let hash_to_check = first_non_empty(&[&rec.content_hash, &parsed.content_hash]);
            if !verify_optional_hash(&rec.content, hash_to_check) {
                return write_lite_add_error(
                    StatusCode::BAD_REQUEST,
                    "content_hash_mismatch",
                    "record contentHash does not match content SHA-256",
                );
            }
        }
        for rec in &parsed.records {
            if !verify_optional_hash(&rec.content, &rec.content_hash) {
                return write_lite_add_error(
                    StatusCode::BAD_REQUEST,
                    "content_hash_mismatch",
                    "batch record contentHash does not match content SHA-256",
                );
            }
        }

        let top_locator = parsed.locator.clone();
        let has_record = parsed.record.is_some();
        let has_content = !parsed.content.is_empty();

        let mut fwd = LiteAddRequest {
            user_id: parsed.user_id,
            key: parsed.key,
            source_id: parsed.source_id,
            source_name: parsed.source_name,
            name: parsed.name,
            id: parsed.id,
            role: parsed.role,
            title: parsed.title,
            content: parsed.content,
            locator: parsed.locator,
            event_at: parsed.event_at,
            supersedes: parsed.supersedes,
            record: None,
            records: Vec::new(),
            jsonl: parsed.jsonl,
            write_mode: parsed.write_mode,
            if_version: parsed.if_version,
            prepare: parsed.prepare,
            op_id: parsed.op_id,
            request_digest: parsed.request_digest,
        };

        if !has_record
            && has_content
            && fwd.id.trim().is_empty()
            && !fwd.locator.trim().is_empty()
        {
            fwd.id = deterministic_locator_record_id(&fwd.locator);
        }
        if let Some(rec) = parsed.record {
            let mut lr = rec.into_lite();
            if lr.id.trim().is_empty() {
                let loc = first_non_empty(&[&lr.locator, &top_locator]);
                if !loc.is_empty() {
                    lr.id = deterministic_locator_record_id(loc);
                }
            }
            fwd.record = Some(lr);
        }
        if !parsed.records.is_empty() {
            fwd.records = parsed
                .records
                .into_iter()
                .map(|rec| {
                    let mut lr = rec.into_lite();
                    if lr.id.trim().is_empty() {
                        let loc = first_non_empty(&[&lr.locator, &top_locator]);
                        if !loc.is_empty() {
                            lr.id = deterministic_locator_record_id(loc);
                        }
                    }
                    lr
                })
                .collect();
        }

        self.serve_lite_add_parsed(parts, fwd).await
    }

    pub async fn serve_primitive_consolidate(self: Arc<Self>, req: Request) -> Response {
        let Ok((parts, mut parsed)) =
            read_strict_body::<PrimitiveConsolidateRequest>(req, 256 << 10).await
        else {
            return write_lite_add_error(
                StatusCode::BAD_REQUEST,
                "invalid_consolidate",
                "Invalid consolidate request body",
            );
        };
        let mut owner = ViewOwner {
            user_id: parsed.user_id.clone(),
            key: parsed.key.clone(),
        };
        if let Err(resp) = self.resolve_owner(&parts.extensions, &mut owner) {
            return resp;
        }
        parsed.user_id = owner.user_id.clone();
        parsed.key = owner.key.clone();

        let admin = parts.extensions.get::<ViewAdminMarker>().is_some();
        if (!parsed.key.is_empty()
            && (!admin || !is_user_key(&parsed.key) || !parsed.user_id.is_empty()))
            || (parsed.key.is_empty()
                && (parsed.user_id.trim().is_empty() || parsed.user_id.len() > 512))
        {
            return write_lite_add_error(
                StatusCode::BAD_REQUEST,
                "invalid_consolidate",
                "Invalid or missing userId",
            );
        }

        let me = Arc::clone(&self);
        tokio::task::spawn_blocking(move || me.primitive_consolidate_sync(parsed))
            .await
            .unwrap_or_else(|_| {
                source_error(
                    "consolidate",
                    &WorkspaceError::Other("consolidate task panicked".into()),
                )
            })
    }

    fn primitive_consolidate_sync(
        self: &Arc<Self>,
        req: PrimitiveConsolidateRequest,
    ) -> Response {
        let timeout = self.search_timeout.max(Duration::from_secs(30));
        let (ctx, _cancel) = CallContext::background().with_timeout(timeout);

        let acq = if !req.key.is_empty() {
            self.users.acquire_key(&ctx, &req.key, false)
        } else {
            self.users.acquire(&ctx, &req.user_id, false)
        };
        let user = match acq {
            Ok(Some(u)) => UserHold::new(Arc::clone(&self.users), u),
            Ok(None) => {
                return write_json(
                    StatusCode::OK,
                    &json!({
                        "consolidated": 0,
                        "pending": 0,
                    }),
                )
            }
            Err(e) => {
                return source_error("consolidate", &WorkspaceError::from_registry_err(e))
            }
        };

        let sreq = SourceRequest {
            user_id: req.user_id,
            key: req.key,
            source_id: req.source_id.clone(),
            source_ids: req.source_ids,
            op_id: req.op_id,
            request_digest: req.request_digest,
            ..Default::default()
        };

        let raw_bytes = match self.consolidate_source_op(&ctx, &user.entry, &sreq, true) {
            Ok(raw) => raw,
            Err(e) => return source_error("consolidate", &e),
        };

        let mut resp_map: serde_json::Map<String, JsonValue> =
            match serde_json::from_slice::<JsonValue>(&raw_bytes) {
                Ok(JsonValue::Object(m)) => m,
                Ok(other) => {
                    let mut m = serde_json::Map::new();
                    m.insert("result".to_string(), other);
                    m
                }
                Err(_) => serde_json::Map::new(),
            };

        if !req.source_id.is_empty() {
            let mut settled = false;
            if let Ok(src) = user.agent().get_source(&req.source_id) {
                resp_map.insert(
                    "sourceId".to_string(),
                    JsonValue::String(src.spec.id),
                );
                resp_map.insert(
                    "sourceVersion".to_string(),
                    JsonValue::String(src.version),
                );
                resp_map.insert("pending".to_string(), json!(src.ready));
                settled = src.ready == 0;
            }
            if let Ok(raw_rev) = user.store().current_revision() {
                if !raw_rev.is_empty() {
                    resp_map.insert("rawRevision".to_string(), JsonValue::String(raw_rev));
                }
            }
            if let Ok(art) = user
                .store()
                .consolidated_artifacts_for_source(&req.source_id, settled)
            {
                resp_map.insert("consolidatedLocators".to_string(), json!(art.locators));
                resp_map.insert(
                    "consolidatedRecordIds".to_string(),
                    json!(art.record_ids),
                );
                resp_map.insert("locatorHashes".to_string(), json!(art.locator_hashes));
                resp_map.insert("consolidated".to_string(), json!(art.record_ids.len()));
            }
        }

        write_json(StatusCode::OK, &JsonValue::Object(resp_map))
    }
}
