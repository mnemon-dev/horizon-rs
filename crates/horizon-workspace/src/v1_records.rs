use std::collections::BTreeMap;

use horizon_store::{
    PutSourceDocumentRequest, Reference, Source, SourceDocument, SourceDocumentList,
    SourceList, SourceManifest, SourceParent, SourceSpec, SyncDocumentDelete, SyncSourceResult,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as JsonValue};

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}
fn is_false(v: &bool) -> bool {
    !*v
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewOwner {
    #[serde(rename = "userId", default, skip_serializing_if = "String::is_empty")]
    pub user_id: String,
    #[serde(rename = "key", default, skip_serializing_if = "String::is_empty")]
    pub key: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V1SourceSpecWire {
    #[serde(rename = "id", default)]
    pub id: String,
    #[serde(rename = "name", default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    #[serde(rename = "writes", default, skip_serializing_if = "String::is_empty")]
    pub writes: String,
    #[serde(
        rename = "consolidation",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub consolidation: String,
    #[serde(rename = "parents", default, skip_serializing_if = "Vec::is_empty")]
    pub parents: Vec<SourceParent>,
    #[serde(rename = "meta", default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<BTreeMap<String, JsonValue>>,
}

impl V1SourceSpecWire {
    pub fn to_store_spec(&self) -> SourceSpec {
        SourceSpec {
            id: self.id.clone(),
            name: self.name.clone(),
            writes: self.writes.clone(),
            consolidation: self.consolidation.clone(),
            parents: self.parents.clone(),
            meta: self.meta.clone(),
            ..Default::default()
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct V1SourceResponse {
    #[serde(rename = "id")]
    pub id: String,
    #[serde(rename = "name")]
    pub name: String,
    #[serde(rename = "writes")]
    pub writes: String,
    #[serde(rename = "consolidation")]
    pub consolidation: String,
    #[serde(rename = "parents", default, skip_serializing_if = "Vec::is_empty")]
    pub parents: Vec<SourceParent>,
    #[serde(rename = "meta", default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<BTreeMap<String, JsonValue>>,
    #[serde(rename = "version")]
    pub version: String,
    #[serde(rename = "readyThrough")]
    pub ready_through: i64,
    #[serde(rename = "records")]
    pub records: usize,
    #[serde(rename = "chunks")]
    pub chunks: usize,
    #[serde(rename = "pending")]
    pub pending: usize,
    #[serde(rename = "failed")]
    pub failed: usize,
    #[serde(rename = "ready")]
    pub ready: usize,
    #[serde(rename = "updatedAt")]
    pub updated_at: String,
}

pub fn to_v1_source(src: &Source) -> V1SourceResponse {
    V1SourceResponse {
        id: src.spec.id.clone(),
        name: src.spec.name.clone(),
        writes: src.spec.writes.clone(),
        consolidation: src.spec.consolidation.clone(),
        parents: src.spec.parents.clone(),
        meta: src.spec.meta.clone(),
        version: src.version.clone(),
        ready_through: src.ready_through,
        records: src.documents,
        chunks: src.records,
        pending: src.pending,
        failed: src.failed,
        ready: src.ready,
        updated_at: src.updated_at.clone(),
    }
}

pub fn to_v1_source_list(list: &SourceList) -> JsonValue {
    let out: Vec<V1SourceResponse> = list.sources.iter().map(to_v1_source).collect();
    json!({
        "sources": out,
        "revision": list.revision,
    })
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V1PutRecordWire {
    #[serde(rename = "sourceId", default, skip_serializing_if = "String::is_empty")]
    pub source_id: String,
    #[serde(rename = "id", default)]
    pub id: String,
    #[serde(rename = "role", default, skip_serializing_if = "String::is_empty")]
    pub role: String,
    #[serde(rename = "title", default, skip_serializing_if = "String::is_empty")]
    pub title: String,
    #[serde(rename = "content", default)]
    pub content: String,
    #[serde(rename = "locator", default, skip_serializing_if = "String::is_empty")]
    pub locator: String,
    #[serde(rename = "eventAt", default, skip_serializing_if = "String::is_empty")]
    pub event_at: String,
    #[serde(rename = "supersedes", default, skip_serializing_if = "Option::is_none")]
    pub supersedes: Option<Vec<String>>,
    #[serde(rename = "ifVersion", default, skip_serializing_if = "String::is_empty")]
    pub if_version: String,
}

impl V1PutRecordWire {
    pub fn to_store_put(&self, fallback_source_id: &str) -> PutSourceDocumentRequest {
        let sid = if self.source_id.is_empty() {
            fallback_source_id.to_string()
        } else {
            self.source_id.clone()
        };
        PutSourceDocumentRequest {
            source_id: sid,
            id: self.id.clone(),
            role: self.role.clone(),
            title: self.title.clone(),
            content: self.content.clone(),
            locator: self.locator.clone(),
            event_at: self.event_at.clone(),
            supersedes: self.supersedes.clone().unwrap_or_default(),
            if_version: self.if_version.clone(),
            ..Default::default()
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct V1SourceRecordResponse {
    #[serde(rename = "sourceId")]
    pub source_id: String,
    #[serde(rename = "id")]
    pub id: String,
    #[serde(rename = "role", default, skip_serializing_if = "String::is_empty")]
    pub role: String,
    #[serde(rename = "title", default, skip_serializing_if = "String::is_empty")]
    pub title: String,
    #[serde(rename = "content", default, skip_serializing_if = "String::is_empty")]
    pub content: String,
    #[serde(rename = "locator", default, skip_serializing_if = "String::is_empty")]
    pub locator: String,
    #[serde(rename = "eventAt", default, skip_serializing_if = "String::is_empty")]
    pub event_at: String,
    #[serde(rename = "supersedes", default, skip_serializing_if = "Vec::is_empty")]
    pub supersedes: Vec<String>,
    #[serde(rename = "version")]
    pub version: String,
    #[serde(rename = "generation")]
    pub generation: i32,
    #[serde(rename = "updatedAt")]
    pub updated_at: String,
    #[serde(rename = "chunks", default, skip_serializing_if = "Vec::is_empty")]
    pub chunks: Vec<Reference>,
    #[serde(rename = "chunkCount")]
    pub chunk_count: usize,
}

pub fn to_v1_source_record(doc: &SourceDocument) -> V1SourceRecordResponse {
    V1SourceRecordResponse {
        source_id: doc.source_id.clone(),
        id: doc.id.clone(),
        role: doc.role.clone(),
        title: doc.title.clone(),
        content: doc.content.clone(),
        locator: doc.locator.clone(),
        event_at: doc.event_at.clone(),
        supersedes: doc.supersedes.clone(),
        version: doc.version.clone(),
        generation: doc.generation,
        updated_at: doc.updated_at.clone(),
        chunks: doc.records.clone(),
        chunk_count: doc.record_count,
    }
}

pub fn to_v1_source_records(docs: &[SourceDocument]) -> Vec<V1SourceRecordResponse> {
    docs.iter().map(to_v1_source_record).collect()
}

pub fn to_v1_record_list(list: &SourceDocumentList) -> JsonValue {
    let mut map = serde_json::Map::new();
    map.insert(
        "records".to_string(),
        serde_json::to_value(to_v1_source_records(&list.documents)).unwrap_or(JsonValue::Null),
    );
    map.insert(
        "revision".to_string(),
        JsonValue::String(list.revision.clone()),
    );
    if !list.next.is_empty() {
        map.insert("next".to_string(), JsonValue::String(list.next.clone()));
    }
    JsonValue::Object(map)
}

pub fn to_v1_manifest(m: &SourceManifest) -> JsonValue {
    json!({
        "source": to_v1_source(&m.source),
        "revision": m.revision,
        "records": to_v1_source_records(&m.documents),
    })
}

pub fn to_v1_sync_result(res: &SyncSourceResult) -> JsonValue {
    json!({
        "source": to_v1_source(&res.source),
        "upserted": to_v1_source_records(&res.upserted),
        "deleted": res.deleted,
    })
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceRequest {
    #[serde(rename = "after", default, skip_serializing_if = "String::is_empty")]
    pub after: String,
    #[serde(rename = "limit", default, skip_serializing_if = "is_zero_usize")]
    pub limit: usize,
    #[serde(rename = "userId", default, skip_serializing_if = "String::is_empty")]
    pub user_id: String,
    #[serde(rename = "key", default, skip_serializing_if = "String::is_empty")]
    pub key: String,
    #[serde(rename = "source", default, skip_serializing_if = "Option::is_none")]
    pub source: Option<SourceSpec>,
    #[serde(rename = "document", default, skip_serializing_if = "Option::is_none")]
    pub document: Option<PutSourceDocumentRequest>,
    #[serde(rename = "upserts", default, skip_serializing_if = "Vec::is_empty")]
    pub upserts: Vec<PutSourceDocumentRequest>,
    #[serde(rename = "deletes", default, skip_serializing_if = "Vec::is_empty")]
    pub deletes: Vec<SyncDocumentDelete>,
    #[serde(rename = "sourceId", default, skip_serializing_if = "String::is_empty")]
    pub source_id: String,
    #[serde(
        rename = "documentId",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub document_id: String,
    #[serde(rename = "ifVersion", default, skip_serializing_if = "String::is_empty")]
    pub if_version: String,
    #[serde(
        rename = "throughRevision",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub through_revision: String,
    #[serde(rename = "sourceIds", default, skip_serializing_if = "Vec::is_empty")]
    pub source_ids: Vec<String>,
    #[serde(rename = "question", default, skip_serializing_if = "String::is_empty")]
    pub question: String,
    #[serde(rename = "topK", default, skip_serializing_if = "is_zero_usize")]
    pub top_k: usize,
    #[serde(
        rename = "allowNewEmbedding",
        default,
        skip_serializing_if = "is_false"
    )]
    pub allow_new_embedding: bool,
    #[serde(rename = "streamId", default, skip_serializing_if = "String::is_empty")]
    pub stream_id: String,
    #[serde(rename = "format", default, skip_serializing_if = "String::is_empty")]
    pub format: String,
    #[serde(
        rename = "expectedBytes",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub expected_bytes: Option<i64>,
    #[serde(
        rename = "expectedPrefixDigest",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub expected_prefix_digest: String,
    #[serde(rename = "title", default, skip_serializing_if = "String::is_empty")]
    pub title: String,
    #[serde(rename = "locator", default, skip_serializing_if = "String::is_empty")]
    pub locator: String,
    #[serde(rename = "eventAt", default, skip_serializing_if = "String::is_empty")]
    pub event_at: String,
    #[serde(rename = "data", default, skip_serializing_if = "String::is_empty")]
    pub data: String,
    #[serde(
        rename = "targetSourceId",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub target_source_id: String,
    #[serde(
        rename = "originSourceId",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub origin_source_id: String,
    #[serde(rename = "recordIds", default, skip_serializing_if = "Vec::is_empty")]
    pub record_ids: Vec<String>,
    #[serde(
        rename = "attachmentId",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub attachment_id: String,
    #[serde(rename = "mandatory", default, skip_serializing_if = "Option::is_none")]
    pub mandatory: Option<bool>,
    #[serde(
        rename = "supersedesId",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub supersedes_id: String,
    #[serde(
        rename = "revokeAttachmentId",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub revoke_attachment_id: String,
    #[serde(rename = "opId", default, skip_serializing_if = "String::is_empty")]
    pub op_id: String,
    #[serde(
        rename = "requestDigest",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub request_digest: String,
    #[serde(skip)]
    pub doc_supersedes_present: bool,
    #[serde(skip)]
    pub upserts_present: bool,
    #[serde(skip)]
    pub deletes_present: bool,
    #[serde(skip)]
    pub record_ids_present: bool,
}

impl SourceRequest {
    pub fn owner(&self) -> ViewOwner {
        ViewOwner {
            user_id: self.user_id.clone(),
            key: self.key.clone(),
        }
    }

    pub fn set_owner(&mut self, owner: ViewOwner) {
        self.user_id = owner.user_id;
        self.key = owner.key;
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V1SourceRequest {
    #[serde(rename = "after", default, skip_serializing_if = "String::is_empty")]
    pub after: String,
    #[serde(rename = "limit", default, skip_serializing_if = "is_zero_usize")]
    pub limit: usize,
    #[serde(rename = "userId", default, skip_serializing_if = "String::is_empty")]
    pub user_id: String,
    #[serde(rename = "key", default, skip_serializing_if = "String::is_empty")]
    pub key: String,
    #[serde(rename = "source", default, skip_serializing_if = "Option::is_none")]
    pub source: Option<V1SourceSpecWire>,
    #[serde(rename = "record", default, skip_serializing_if = "Option::is_none")]
    pub record: Option<V1PutRecordWire>,
    #[serde(rename = "upserts", default, skip_serializing_if = "Option::is_none")]
    pub upserts: Option<Vec<V1PutRecordWire>>,
    #[serde(rename = "deletes", default, skip_serializing_if = "Option::is_none")]
    pub deletes: Option<Vec<SyncDocumentDelete>>,
    #[serde(rename = "sourceId", default, skip_serializing_if = "String::is_empty")]
    pub source_id: String,
    #[serde(rename = "recordId", default, skip_serializing_if = "String::is_empty")]
    pub record_id: String,
    #[serde(rename = "ifVersion", default, skip_serializing_if = "String::is_empty")]
    pub if_version: String,
    #[serde(
        rename = "throughRevision",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub through_revision: String,
    #[serde(
        rename = "targetSourceId",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub target_source_id: String,
    #[serde(
        rename = "originSourceId",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub origin_source_id: String,
    #[serde(rename = "chunkIds", default, skip_serializing_if = "Option::is_none")]
    pub chunk_ids: Option<Vec<String>>,
    #[serde(rename = "recordIds", default, skip_serializing_if = "Option::is_none")]
    pub record_ids: Option<Vec<String>>,
    #[serde(
        rename = "attachmentId",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub attachment_id: String,
    #[serde(rename = "mandatory", default, skip_serializing_if = "Option::is_none")]
    pub mandatory: Option<bool>,
    #[serde(
        rename = "supersedesId",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub supersedes_id: String,
    #[serde(
        rename = "revokeAttachmentId",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub revoke_attachment_id: String,
    #[serde(rename = "opId", default, skip_serializing_if = "String::is_empty")]
    pub op_id: String,
    #[serde(
        rename = "requestDigest",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub request_digest: String,
    #[serde(skip)]
    pub doc_supersedes_present: bool,
    #[serde(skip)]
    pub upserts_present: bool,
    #[serde(skip)]
    pub deletes_present: bool,
    #[serde(skip)]
    pub record_ids_present: bool,
}

impl V1SourceRequest {
    pub fn to_internal_request(&self) -> SourceRequest {
        let chunk_ids = self.chunk_ids.as_deref().unwrap_or(&[]);
        let (merged_chunk_ids, record_ids_present) = if !chunk_ids.is_empty() {
            let rids = self.record_ids.as_deref().unwrap_or(&[]);
            let mut merged = Vec::with_capacity(chunk_ids.len() + rids.len());
            merged.extend_from_slice(chunk_ids);
            merged.extend_from_slice(rids);
            (merged, true)
        } else if let Some(ref rids) = self.record_ids {
            (rids.clone(), true)
        } else {
            (Vec::new(), false)
        };
        let mut out = SourceRequest {
            after: self.after.clone(),
            limit: self.limit,
            user_id: self.user_id.clone(),
            key: self.key.clone(),
            deletes: self.deletes.clone().unwrap_or_default(),
            deletes_present: self.deletes.is_some(),
            source_id: self.source_id.clone(),
            document_id: self.record_id.clone(),
            if_version: self.if_version.clone(),
            through_revision: self.through_revision.clone(),
            target_source_id: self.target_source_id.clone(),
            origin_source_id: self.origin_source_id.clone(),
            record_ids: merged_chunk_ids,
            record_ids_present,
            attachment_id: self.attachment_id.clone(),
            mandatory: self.mandatory,
            supersedes_id: self.supersedes_id.clone(),
            revoke_attachment_id: self.revoke_attachment_id.clone(),
            op_id: self.op_id.clone(),
            request_digest: self.request_digest.clone(),
            ..Default::default()
        };
        if let Some(src) = &self.source {
            out.source = Some(src.to_store_spec());
        }
        if let Some(rec) = &self.record {
            let put = rec.to_store_put(&self.source_id);
            if out.source_id.is_empty() {
                out.source_id = put.source_id.clone();
            }
            out.doc_supersedes_present = rec.supersedes.is_some();
            out.document = Some(put);
        }
        if let Some(ref ups) = self.upserts {
            if !ups.is_empty() {
                out.upserts = ups
                    .iter()
                    .map(|u| u.to_store_put(&self.source_id))
                    .collect();
                out.upserts_present = true;
            }
        }
        out
    }
}
