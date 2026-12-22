use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::Request;
use axum::http::{header, StatusCode};
use axum::response::Response;
use horizon_llm::CallContext;
use horizon_safety::mask;
use horizon_store::{
    load_citation_metadata, load_citation_origins, CitationMetadata, GetRequest, QueryRequest,
    Scope, SourceDocument,
};
use horizon_view::{ListViewsRequest, RegisteredView, ViewError};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as JsonValue};

use crate::error::{view_error, write_json, WorkspaceError};
use crate::intel_bridge::Consolidation;
use crate::operations::read_strict_body;
use crate::registry::{UserEntry, UserHold};
use crate::server::Server;
use crate::stores::is_user_key;
use crate::v1_records::{to_v1_source, V1SourceResponse, ViewOwner};

pub const PENDING_IDS_MAX: usize = 200;

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}
fn is_zero_i32(v: &i32) -> bool {
    *v == 0
}
fn is_zero_i64(v: &i64) -> bool {
    *v == 0
}
fn is_false(v: &bool) -> bool {
    !*v
}
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ZeroModelStats {
    #[serde(rename = "modelCalls")]
    pub model_calls: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct InspectPending {
    pub count: usize,
    pub ids: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DiscoverRecordSummary {
    pub id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub role: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub title: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub locator: String,
    pub version: String,
    #[serde(rename = "updatedAt")]
    pub updated_at: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DiscoverSourceItem {
    #[serde(flatten)]
    pub source: V1SourceResponse,
    #[serde(rename = "recordSummaries", default, skip_serializing_if = "Vec::is_empty")]
    pub records: Vec<DiscoverRecordSummary>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DiscoverHitItem {
    #[serde(rename = "recordId")]
    pub record_id: String,
    pub hash: String,
    #[serde(
        rename = "originRecordId",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub origin_record_id: String,
    #[serde(rename = "sourceId", default, skip_serializing_if = "String::is_empty")]
    pub source_id: String,
    #[serde(
        rename = "sourceRecordId",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub source_record_id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub role: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub title: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub locator: String,
    #[serde(rename = "startByte")]
    pub start_byte: usize,
    #[serde(rename = "endByte")]
    pub end_byte: usize,
    pub snippet: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WorkspaceDiscoverResponse {
    pub sources: Vec<DiscoverSourceItem>,
    pub views: Vec<RegisteredView>,
    pub hits: Vec<DiscoverHitItem>,
    pub stats: ZeroModelStats,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CitationsResolveRequest {
    #[serde(rename = "userId", default)]
    pub user_id: String,
    #[serde(rename = "key", default)]
    pub key: String,
    #[serde(rename = "chunkIds", default)]
    pub chunk_ids: Vec<String>,
    #[serde(rename = "recordIds", default)]
    pub record_ids: Vec<String>,
    #[serde(rename = "revision", default)]
    pub revision: String,
    #[serde(rename = "scope", default)]
    pub scope: Scope,
    #[serde(rename = "expandContext", default)]
    pub expand_context: bool,
    #[serde(rename = "neighborChunks", default)]
    pub neighbor_chunks: isize,
    #[serde(rename = "maxExpandChars", default)]
    pub max_expand_chars: isize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ResolvedCitationItem {
    #[serde(rename = "chunkId")]
    pub chunk_id: String,
    #[serde(rename = "recordId")]
    pub record_id: String,
    pub hash: String,
    #[serde(
        rename = "originRecordId",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub origin_record_id: String,
    #[serde(default, skip_serializing_if = "is_zero_i32")]
    pub version: i32,
    #[serde(rename = "sourceId", default, skip_serializing_if = "String::is_empty")]
    pub source_id: String,
    #[serde(
        rename = "sourceRecordId",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub source_record_id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub role: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub heading: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub anchor: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub title: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub locator: String,
    #[serde(rename = "startByte")]
    pub start_byte: usize,
    #[serde(rename = "endByte")]
    pub end_byte: usize,
    pub snippet: String,
    #[serde(
        rename = "expandedContent",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub expanded_content: String,
    #[serde(
        rename = "expandedRecordIds",
        default,
        skip_serializing_if = "Vec::is_empty"
    )]
    pub expanded_record_ids: Vec<String>,
    #[serde(rename = "expandedChunks", default, skip_serializing_if = "is_zero_usize")]
    pub expanded_chunks: usize,
    #[serde(default, skip_serializing_if = "is_false")]
    pub truncated: bool,
    pub live: bool,
    pub replaced: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CitationsResolveResponse {
    pub citations: Vec<ResolvedCitationItem>,
    pub stats: ZeroModelStats,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryThreadWire {
    pub position: usize,
    pub id: String,
    pub title: String,
    pub events: usize,
    pub first: String,
    pub last: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryEventWire {
    pub position: usize,
    pub id: String,
    pub thread: String,
    pub date: String,
    pub text: String,
    pub records: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub entities: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryValueWire {
    pub value: String,
    pub date: String,
    pub records: Vec<String>,
    pub conflict: bool,
    pub supersedes: Option<isize>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub withdrawn: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryFactWire {
    pub position: usize,
    pub id: String,
    pub key: String,
    pub values: Vec<MemoryValueWire>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryDirectiveWire {
    pub position: usize,
    pub id: String,
    pub date: String,
    pub text: String,
    pub records: Vec<String>,
    #[serde(rename = "sourceIds", default, skip_serializing_if = "Vec::is_empty")]
    pub source_ids: Vec<String>,
    #[serde(
        rename = "distinctSourceCount",
        default,
        skip_serializing_if = "is_zero_usize"
    )]
    pub distinct_source_count: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WorkspaceTimelineEvidence {
    pub id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub session: String,
    #[serde(rename = "createdAt", default, skip_serializing_if = "String::is_empty")]
    pub created_at: String,
    #[serde(rename = "sourceId", default, skip_serializing_if = "String::is_empty")]
    pub source_id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub title: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub locator: String,
    pub content: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WorkspaceTimelineResponse {
    pub threads: Vec<MemoryThreadWire>,
    pub events: Vec<MemoryEventWire>,
    pub facts: Vec<MemoryFactWire>,
    pub directives: Vec<MemoryDirectiveWire>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence: Vec<WorkspaceTimelineEvidence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub watermark: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending: Option<InspectPending>,
    #[serde(rename = "rawRevision", default, skip_serializing_if = "String::is_empty")]
    pub raw_revision: String,
    #[serde(
        rename = "timelineToken",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub timeline_token: String,
    #[serde(
        rename = "attachmentVersion",
        default,
        skip_serializing_if = "is_zero_i64"
    )]
    pub attachment_version: i64,
    #[serde(rename = "totalThreads")]
    pub total_threads: usize,
    #[serde(rename = "totalEvents")]
    pub total_events: usize,
    #[serde(rename = "totalFacts")]
    pub total_facts: usize,
    #[serde(rename = "totalDirectives")]
    pub total_directives: usize,
    #[serde(rename = "cacheHit", default, skip_serializing_if = "is_false")]
    pub cache_hit: bool,
    pub stats: ZeroModelStats,
}

pub struct CachedWorkspaceTimeline {
    pub consolidation: Consolidation,
    pub consolidates: bool,
    pub recent_threads: Vec<usize>,
    pub recent_dirs: Vec<usize>,
    pub thread_pos_by_id: HashMap<String, usize>,
    pub events_by_thread: HashMap<String, Vec<usize>>,
    pub source_by_rec: Mutex<HashMap<String, String>>,
}

pub fn truncate_snippet_runes(text: &str, limit: usize) -> String {
    if limit == 0 {
        return text.to_string();
    }
    let mut chars = text.chars();
    let out: String = chars.by_ref().take(limit).collect();
    if chars.next().is_none() {
        text.to_string()
    } else {
        out
    }
}

fn canonical_scope_cache_key(scope: &Scope) -> String {
    let mut norm = Scope {
        workspace_id: scope.workspace_id.clone(),
        session_id: scope.session_id.clone(),
        source_ids: scope.source_ids.clone(),
    };
    if !norm.source_ids.is_empty() {
        norm.source_ids.sort();
        norm.source_ids.dedup();
    }
    serde_json::to_string(&norm).unwrap_or_else(|_| "{}".to_string())
}

impl Server {
    fn acquire_read_only_user(
        &self,
        ctx: &CallContext,
        admin: bool,
        owner: &ViewOwner,
    ) -> Result<Option<UserHold>, Response> {
        if (!owner.key.is_empty()
            && (!admin || !is_user_key(&owner.key) || !owner.user_id.is_empty()))
            || (owner.key.is_empty()
                && (owner.user_id.trim().is_empty() || owner.user_id.len() > 512))
        {
            return Err(view_error(&WorkspaceError::View(ViewError::Invalid)));
        }
        let res = if !owner.key.is_empty() {
            self.users.acquire_key(ctx, &owner.key, false)
        } else {
            self.users.acquire(ctx, &owner.user_id, false)
        };
        match res {
            Ok(Some(u)) => Ok(Some(UserHold::new(Arc::clone(&self.users), u))),
            Ok(None) => Ok(None),
            Err(e) => Err(view_error(&WorkspaceError::from_registry_err(e))),
        }
    }

    pub async fn serve_citations_resolve(self: Arc<Self>, admin: bool, req: Request) -> Response {
        let Ok((parts, parsed)) = read_strict_body::<CitationsResolveRequest>(req, 16 << 20).await
        else {
            return view_error(&WorkspaceError::View(ViewError::Invalid));
        };
        let mut owner = ViewOwner {
            user_id: parsed.user_id.clone(),
            key: parsed.key.clone(),
        };
        if let Err(resp) = self.resolve_owner(&parts.extensions, &mut owner) {
            return resp;
        }
        if !parsed.expand_context
            && parsed.chunk_ids.len() + parsed.record_ids.len() <= 64
            && self.users.try_acquire_ready_owner(admin, &owner).is_some()
        {
            return self.citations_resolve_sync(admin, owner, parsed);
        }
        let me = Arc::clone(&self);
        tokio::task::spawn_blocking(move || me.citations_resolve_sync(admin, owner, parsed))
            .await
            .unwrap_or_else(|_| view_error(&WorkspaceError::Other("resolve task panicked".into())))
    }

    fn citations_resolve_sync(
        &self,
        admin: bool,
        owner: ViewOwner,
        req: CitationsResolveRequest,
    ) -> Response {
        if req.chunk_ids.len() + req.record_ids.len() > 2000 {
            return view_error(&WorkspaceError::View(ViewError::Invalid));
        }
        let mut seen = HashSet::new();
        let mut unique_ids = Vec::new();
        for id in req.chunk_ids.iter().chain(req.record_ids.iter()) {
            let trimmed = id.trim();
            if !trimmed.is_empty() && seen.insert(trimmed.to_string()) {
                unique_ids.push(trimmed.to_string());
            }
        }

        let (ctx, _cancel) = CallContext::background().with_timeout(Duration::from_secs(30));
        let user_hold = match self.acquire_read_only_user(&ctx, admin, &owner) {
            Ok(Some(h)) => h,
            Ok(None) => {
                return write_json(
                    StatusCode::OK,
                    &CitationsResolveResponse {
                        citations: Vec::new(),
                        stats: ZeroModelStats { model_calls: 0 },
                    },
                )
            }
            Err(resp) => return resp,
        };
        let store = user_hold.store();

        if !req.scope.source_ids.is_empty() {
            if let Err(e) = store.check_sources_exist(&req.scope.source_ids) {
                return view_error(&WorkspaceError::Store(e));
            }
        }
        if unique_ids.is_empty() {
            return write_json(
                StatusCode::OK,
                &CitationsResolveResponse {
                    citations: Vec::new(),
                    stats: ZeroModelStats { model_calls: 0 },
                },
            );
        }

        let has_scope_filter = req.scope.workspace_id.is_some()
            || req.scope.session_id.is_some()
            || !req.scope.source_ids.is_empty();
        let mut allowed_ids = HashSet::new();
        if has_scope_filter {
            let filtered = match store.filter_ids_by_scope(
                &req.revision,
                req.scope.clone(),
                &unique_ids,
            ) {
                Ok(ids) => ids,
                Err(e) => return view_error(&WorkspaceError::Store(e)),
            };
            for id in filtered {
                allowed_ids.insert(id);
            }
        }

        let rev_origins = match load_citation_origins(&store, &req.revision, &unique_ids) {
            Ok(m) => m,
            Err(e) => return view_error(&WorkspaceError::Store(e)),
        };

        let mut check_live_ids = Vec::with_capacity(unique_ids.len() * 2);
        let mut check_seen = HashSet::new();
        for id in &unique_ids {
            if check_seen.insert(id.clone()) {
                check_live_ids.push(id.clone());
            }
            if let Some(list) = rev_origins.get(id) {
                for meta in list {
                    if !meta.origin_record_id.is_empty()
                        && check_seen.insert(meta.origin_record_id.clone())
                    {
                        check_live_ids.push(meta.origin_record_id.clone());
                    }
                }
            }
        }

        let live_meta = match load_citation_metadata(&store, "", &check_live_ids) {
            Ok(m) => m,
            Err(e) => return view_error(&WorkspaceError::Store(e)),
        };

        let mut replaced_map = HashMap::new();
        for chunk in check_live_ids.chunks(200) {
            match store.replaced_ids("", chunk) {
                Ok(part) => {
                    for (k, v) in part {
                        if v {
                            replaced_map.insert(k, true);
                        }
                    }
                }
                Err(e) => return view_error(&WorkspaceError::Store(e)),
            }
        }

        let snap = match store.get(GetRequest {
            revision: req.revision.clone(),
            ids: Some(unique_ids.clone()),
        }) {
            Ok(s) => s,
            Err(e) => return view_error(&WorkspaceError::Store(e)),
        };

        #[derive(Deserialize)]
        struct RawRec {
            #[serde(default)]
            id: String,
            #[serde(default)]
            content: String,
            #[serde(default)]
            version: i32,
        }
        let mut rec_info_by_id: HashMap<String, (String, i32)> = HashMap::new();
        for raw in &snap.records {
            if let Ok(rec) = serde_json::from_str::<RawRec>(raw) {
                if !rec.id.is_empty() {
                    rec_info_by_id.insert(rec.id, (rec.content, rec.version));
                }
            }
        }

        let mask_on = self.current_safety_mask();
        let max_expand: usize = if req.max_expand_chars <= 0 {
            16_000
        } else {
            (req.max_expand_chars as usize).min(64_000)
        };
        let neighbor_chunks: usize = if req.neighbor_chunks <= 0 {
            0
        } else {
            (req.neighbor_chunks as usize).min(32)
        };

        let mut doc_cache: HashMap<(String, String), SourceDocument> = HashMap::new();
        let mut doc_missing: HashSet<(String, String)> = HashSet::new();

        let mut expand_doc_context =
            |meta: &CitationMetadata, fallback_snippet: &str| -> (String, Vec<String>, usize, bool) {
                if meta.source_id.is_empty() || meta.document_id.is_empty() {
                    return (
                        fallback_snippet.to_string(),
                        vec![meta.id.clone()],
                        1,
                        false,
                    );
                }
                let dk = (meta.source_id.clone(), meta.document_id.clone());
                if doc_missing.contains(&dk) {
                    return (
                        fallback_snippet.to_string(),
                        vec![meta.id.clone()],
                        1,
                        false,
                    );
                }
                if !doc_cache.contains_key(&dk) {
                    match store.get_source_document_at(&req.revision, &meta.source_id, &meta.document_id)
                    {
                        Ok(loaded) if !loaded.records.is_empty() => {
                            doc_cache.insert(dk.clone(), loaded);
                        }
                        _ => {
                            doc_missing.insert(dk);
                            return (
                                fallback_snippet.to_string(),
                                vec![meta.id.clone()],
                                1,
                                false,
                            );
                        }
                    }
                }
                let doc = &doc_cache[&dk];
                let anchor_idx = doc.records.iter().position(|r| {
                    r.id == meta.id
                        || (!meta.origin_record_id.is_empty() && r.id == meta.origin_record_id)
                });
                let (start, end) = if let Some(aidx) = anchor_idx {
                    if neighbor_chunks > 0 {
                        (
                            aidx.saturating_sub(neighbor_chunks),
                            (aidx + neighbor_chunks + 1).min(doc.records.len()),
                        )
                    } else if doc.records.len() > 64 {
                        let s = aidx.saturating_sub(32);
                        (s, (s + 64).min(doc.records.len()))
                    } else {
                        (0, doc.records.len())
                    }
                } else {
                    (0, doc.records.len().min(64))
                };

                let cand_ids: Vec<String> = doc.records[start..end]
                    .iter()
                    .filter(|r| !r.id.is_empty())
                    .map(|r| r.id.clone())
                    .collect();
                if cand_ids.is_empty() {
                    return (
                        fallback_snippet.to_string(),
                        vec![meta.id.clone()],
                        1,
                        false,
                    );
                }
                let auth_ids = if has_scope_filter {
                    match store.filter_ids_by_scope(&req.revision, req.scope.clone(), &cand_ids) {
                        Ok(f) if !f.is_empty() => f,
                        _ => {
                            return (
                                fallback_snippet.to_string(),
                                vec![meta.id.clone()],
                                1,
                                false,
                            )
                        }
                    }
                } else {
                    cand_ids
                };
                let Ok(csnap) = store.get(GetRequest {
                    revision: req.revision.clone(),
                    ids: Some(auth_ids.clone()),
                }) else {
                    return (
                        fallback_snippet.to_string(),
                        vec![meta.id.clone()],
                        1,
                        false,
                    );
                };
                if csnap.records.is_empty() {
                    return (
                        fallback_snippet.to_string(),
                        vec![meta.id.clone()],
                        1,
                        false,
                    );
                }
                let mut content_by_id: HashMap<String, String> = HashMap::new();
                for raw in &csnap.records {
                    if let Ok(rec) = serde_json::from_str::<RawRec>(raw) {
                        if !rec.id.is_empty() {
                            content_by_id.insert(rec.id, rec.content);
                        }
                    }
                }

                struct ResolvedChunk {
                    id: String,
                    text: String,
                    runes: usize,
                }
                let mut chunks = Vec::new();
                let mut anchor_pos: Option<usize> = None;
                for id in &auth_ids {
                    let Some(mut c) = content_by_id.remove(id) else {
                        continue;
                    };
                    if mask_on {
                        c = mask(&c).0;
                    }
                    if anchor_pos.is_none()
                        && (id == &meta.id
                            || (!meta.origin_record_id.is_empty() && id == &meta.origin_record_id))
                    {
                        anchor_pos = Some(chunks.len());
                    }
                    let runes = c.chars().count();
                    chunks.push(ResolvedChunk {
                        id: id.clone(),
                        text: c,
                        runes,
                    });
                }
                if chunks.is_empty() {
                    return (
                        fallback_snippet.to_string(),
                        vec![meta.id.clone()],
                        1,
                        false,
                    );
                }
                let anchor_chunk_pos = anchor_pos.unwrap_or(0);
                let anchor = &chunks[anchor_chunk_pos];
                if anchor.runes > max_expand {
                    return (
                        truncate_snippet_runes(&anchor.text, max_expand),
                        vec![anchor.id.clone()],
                        1,
                        true,
                    );
                }

                let mut lo = anchor_chunk_pos;
                let mut hi = anchor_chunk_pos;
                let mut used_runes = anchor.runes;
                let mut truncated = false;
                let mut can_left = lo > 0;
                let mut can_right = hi + 1 < chunks.len();
                while can_left || can_right {
                    let mut progressed = false;
                    if can_left {
                        let cand = &chunks[lo - 1];
                        if used_runes + cand.runes <= max_expand {
                            lo -= 1;
                            used_runes += cand.runes;
                            progressed = true;
                            can_left = lo > 0;
                        } else {
                            truncated = true;
                            can_left = false;
                        }
                    }
                    if can_right {
                        let cand = &chunks[hi + 1];
                        if used_runes + cand.runes <= max_expand {
                            hi += 1;
                            used_runes += cand.runes;
                            progressed = true;
                            can_right = hi + 1 < chunks.len();
                        } else {
                            truncated = true;
                            can_right = false;
                        }
                    }
                    if !progressed {
                        break;
                    }
                }
                let mut expanded_text = String::new();
                let mut used_ids = Vec::with_capacity(hi - lo + 1);
                for ch in &chunks[lo..=hi] {
                    expanded_text.push_str(&ch.text);
                    used_ids.push(ch.id.clone());
                }
                let cnt = used_ids.len();
                (expanded_text, used_ids, cnt, truncated)
            };

        let mut out = Vec::with_capacity(unique_ids.len());
        for id in &unique_ids {
            if has_scope_filter && !allowed_ids.contains(id) {
                continue;
            }
            let Some(meta_list) = rev_origins.get(id) else {
                continue;
            };
            if meta_list.is_empty() {
                continue;
            }
            let (raw_content, version) = rec_info_by_id
                .get(id)
                .cloned()
                .unwrap_or_else(|| (String::new(), 0));
            let snippet = if mask_on {
                mask(&raw_content).0
            } else {
                raw_content
            };
            let l_self = live_meta.get(id);
            for meta in meta_list {
                let self_live = l_self.is_some_and(|ls| ls.hash == meta.hash)
                    && !replaced_map.get(id).copied().unwrap_or(false);
                let orig_live = if meta.origin_record_id.is_empty() {
                    true
                } else {
                    live_meta
                        .get(&meta.origin_record_id)
                        .is_some_and(|lo| meta.origin_hash.is_empty() || lo.hash == meta.origin_hash)
                        && !replaced_map
                            .get(&meta.origin_record_id)
                            .copied()
                            .unwrap_or(false)
                };
                let is_live = self_live && orig_live;
                let is_replaced = !is_live;
                let title = if mask_on {
                    mask(&meta.title).0
                } else {
                    meta.title.clone()
                };
                let heading = if mask_on {
                    mask(&meta.heading).0
                } else {
                    meta.heading.clone()
                };
                let mut item = ResolvedCitationItem {
                    chunk_id: meta.id.clone(),
                    record_id: meta.id.clone(),
                    hash: meta.hash.clone(),
                    origin_record_id: meta.origin_record_id.clone(),
                    version,
                    source_id: meta.source_id.clone(),
                    source_record_id: meta.document_id.clone(),
                    role: meta.role.clone(),
                    heading,
                    anchor: meta.anchor.clone(),
                    title,
                    locator: meta.locator.clone(),
                    start_byte: meta.start,
                    end_byte: meta.end,
                    snippet: snippet.clone(),
                    expanded_content: String::new(),
                    expanded_record_ids: Vec::new(),
                    expanded_chunks: 0,
                    truncated: false,
                    live: is_live,
                    replaced: is_replaced,
                };
                if req.expand_context {
                    let (exp_text, exp_ids, exp_chunks, exp_trunc) =
                        expand_doc_context(meta, &snippet);
                    item.expanded_content = exp_text;
                    item.expanded_record_ids = exp_ids;
                    item.expanded_chunks = exp_chunks;
                    item.truncated = exp_trunc;
                }
                out.push(item);
            }
        }
        out.sort_by(|a, b| a.record_id.cmp(&b.record_id));
        write_json(
            StatusCode::OK,
            &CitationsResolveResponse {
                citations: out,
                stats: ZeroModelStats { model_calls: 0 },
            },
        )
    }

    pub async fn serve_workspace_discover(self: Arc<Self>, admin: bool, req: Request) -> Response {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct DiscoverReq {
            #[serde(rename = "userId", default)]
            user_id: String,
            #[serde(rename = "key", default)]
            key: String,
            #[serde(rename = "query", default)]
            query: String,
            #[serde(rename = "scope", default)]
            scope: Scope,
            #[serde(rename = "limit", default)]
            limit: isize,
        }

        let Ok((parts, parsed)) = read_strict_body::<DiscoverReq>(req, 16 << 20).await else {
            return view_error(&WorkspaceError::View(ViewError::Invalid));
        };
        let mut owner = ViewOwner {
            user_id: parsed.user_id,
            key: parsed.key,
        };
        if let Err(resp) = self.resolve_owner(&parts.extensions, &mut owner) {
            return resp;
        }
        if parsed.limit < 0 || parsed.limit > 1000 || parsed.query.len() > 16_384 {
            return view_error(&WorkspaceError::View(ViewError::Invalid));
        }
        let limit = if parsed.limit == 0 {
            20usize
        } else {
            parsed.limit as usize
        };
        let query = parsed.query;
        let scope = parsed.scope;

        let me = Arc::clone(&self);
        tokio::task::spawn_blocking(move || {
            me.workspace_discover_sync(admin, owner, query, scope, limit)
        })
        .await
        .unwrap_or_else(|_| view_error(&WorkspaceError::Other("discover task panicked".into())))
    }

    fn workspace_discover_sync(
        &self,
        admin: bool,
        owner: ViewOwner,
        query: String,
        scope: Scope,
        limit: usize,
    ) -> Response {
        let (ctx, _cancel) = CallContext::background().with_timeout(Duration::from_secs(30));
        let user_hold = match self.acquire_read_only_user(&ctx, admin, &owner) {
            Ok(Some(h)) => h,
            Ok(None) => {
                return write_json(
                    StatusCode::OK,
                    &WorkspaceDiscoverResponse {
                        sources: Vec::new(),
                        views: Vec::new(),
                        hits: Vec::new(),
                        stats: ZeroModelStats { model_calls: 0 },
                    },
                )
            }
            Err(resp) => return resp,
        };
        let store = user_hold.store();
        let agent = user_hold.agent();
        let q_lower = query.trim().to_lowercase();
        let mask_on = self.current_safety_mask();

        if !scope.source_ids.is_empty() {
            if let Err(e) = store.check_sources_exist(&scope.source_ids) {
                return view_error(&WorkspaceError::Store(e));
            }
        }
        let src_list = match store.list_sources(agent.overlay().map(|v| v.as_ref())) {
            Ok(l) => l,
            Err(e) => return view_error(&WorkspaceError::Store(e)),
        };
        let scope_set: HashSet<&str> = scope.source_ids.iter().map(|s| s.as_str()).collect();
        let mut out_sources = Vec::new();
        for src in &src_list.sources {
            if out_sources.len() >= limit {
                break;
            }
            if !scope_set.is_empty() && !scope_set.contains(src.spec.id.as_str()) {
                continue;
            }
            let mut rec_summaries = Vec::new();
            let mut rec_matched = false;
            if let Ok(docs) = store.list_source_documents_page(&src.spec.id, "", 50) {
                for d in docs.documents {
                    let title = if mask_on { mask(&d.title).0 } else { d.title };
                    if q_lower.is_empty()
                        || d.id.to_lowercase().contains(&q_lower)
                        || title.to_lowercase().contains(&q_lower)
                        || d.locator.to_lowercase().contains(&q_lower)
                    {
                        rec_matched = true;
                        rec_summaries.push(DiscoverRecordSummary {
                            id: d.id,
                            role: d.role,
                            title,
                            locator: d.locator,
                            version: d.version,
                            updated_at: d.updated_at,
                        });
                    }
                }
            }
            let src_matched = q_lower.is_empty()
                || src.spec.id.to_lowercase().contains(&q_lower)
                || src.spec.name.to_lowercase().contains(&q_lower)
                || rec_matched;
            if src_matched && out_sources.len() < limit {
                out_sources.push(DiscoverSourceItem {
                    source: to_v1_source(src),
                    records: rec_summaries,
                });
            }
        }

        let mut out_views = Vec::new();
        match user_hold.open_views(false) {
            Ok(Some(views)) => {
                let all_scopes = scope.workspace_id.is_none()
                    && scope.session_id.is_none()
                    && scope.source_ids.is_empty();
                match views.list(ListViewsRequest {
                    all_scopes,
                    scope: scope.clone(),
                    enrich_product_metadata: true,
                    limit: limit.clamp(50, 100),
                    ..Default::default()
                }) {
                    Ok(v_list) => {
                        for v in v_list.views {
                            if q_lower.is_empty()
                                || v.spec.id.to_lowercase().contains(&q_lower)
                                || v.spec.task.to_lowercase().contains(&q_lower)
                            {
                                out_views.push(v);
                                if out_views.len() >= limit {
                                    break;
                                }
                            }
                        }
                    }
                    Err(e) => return view_error(&WorkspaceError::from(e)),
                }
            }
            Ok(None) => {}
            Err(e) => return view_error(&WorkspaceError::from(e)),
        }

        let mut out_hits = Vec::new();
        let trimmed_q = query.trim();
        if !trimmed_q.is_empty() {
            let mut bm25_in = serde_json::Map::new();
            bm25_in.insert(
                "query".to_string(),
                JsonValue::String(trimmed_q.to_string()),
            );
            bm25_in.insert("match".to_string(), JsonValue::String("bm25".to_string()));
            let q_res = match store.query(QueryRequest {
                revision: String::new(),
                input: bm25_in,
                scope: scope.clone(),
                embedding: None,
                index: None,
                candidate_limit: limit,
            }) {
                Ok(r) => r,
                Err(e) => return view_error(&WorkspaceError::Store(e)),
            };
            let mut hit_ids = q_res.ids;
            if hit_ids.is_empty() {
                let mut sub_in = serde_json::Map::new();
                sub_in.insert(
                    "query".to_string(),
                    JsonValue::String(trimmed_q.to_string()),
                );
                if let Ok(sub_res) = store.query(QueryRequest {
                    revision: String::new(),
                    input: sub_in,
                    scope: scope.clone(),
                    embedding: None,
                    index: None,
                    candidate_limit: limit,
                }) {
                    if !sub_res.ids.is_empty() {
                        hit_ids = sub_res.ids;
                    }
                }
            }
            if hit_ids.len() > limit {
                hit_ids.truncate(limit);
            }
            if !hit_ids.is_empty() {
                let origins_map = match load_citation_origins(&store, "", &hit_ids) {
                    Ok(m) => m,
                    Err(e) => return view_error(&WorkspaceError::Store(e)),
                };
                let snap = match store.get(GetRequest {
                    revision: String::new(),
                    ids: Some(hit_ids.clone()),
                }) {
                    Ok(s) => s,
                    Err(e) => return view_error(&WorkspaceError::Store(e)),
                };
                let mut snippet_by_id = HashMap::new();
                for raw in &snap.records {
                    if let Ok(val) = serde_json::from_str::<JsonValue>(raw) {
                        if let (Some(id), Some(content)) = (
                            val.get("id").and_then(|v| v.as_str()),
                            val.get("content").and_then(|v| v.as_str()),
                        ) {
                            if !id.is_empty() {
                                snippet_by_id.insert(id.to_string(), content.to_string());
                            }
                        }
                    }
                }
                for id in &hit_ids {
                    let Some(meta_list) = origins_map.get(id) else {
                        continue;
                    };
                    if meta_list.is_empty() {
                        continue;
                    }
                    let mut snippet = truncate_snippet_runes(
                        snippet_by_id.get(id).map(|s| s.as_str()).unwrap_or(""),
                        500,
                    );
                    if mask_on {
                        snippet = mask(&snippet).0;
                    }
                    for meta in meta_list {
                        let title = if mask_on {
                            mask(&meta.title).0
                        } else {
                            meta.title.clone()
                        };
                        out_hits.push(DiscoverHitItem {
                            record_id: meta.id.clone(),
                            hash: meta.hash.clone(),
                            origin_record_id: meta.origin_record_id.clone(),
                            source_id: meta.source_id.clone(),
                            source_record_id: meta.document_id.clone(),
                            role: meta.role.clone(),
                            title,
                            locator: meta.locator.clone(),
                            start_byte: meta.start,
                            end_byte: meta.end,
                            snippet: snippet.clone(),
                        });
                    }
                }
            }
        }

        write_json(
            StatusCode::OK,
            &WorkspaceDiscoverResponse {
                sources: out_sources,
                views: out_views,
                hits: out_hits,
                stats: ZeroModelStats { model_calls: 0 },
            },
        )
    }

    fn load_cached_workspace_timeline(
        &self,
        ctx: &CallContext,
        user: &Arc<UserEntry>,
        scope: &Scope,
    ) -> Result<(Arc<CachedWorkspaceTimeline>, String, String, i64, bool), WorkspaceError> {
        let store = user.store();
        let agent = user.agent();
        let scope_key_str = canonical_scope_cache_key(scope);

        for _attempt in 0..3 {
            let (raw_rev, tl_token, att_ver) = store
                .timeline_cache_snapshot(agent.overlay().map(|v| v.as_ref()), scope.clone())?;
            let cache_key = format!(
                "{}|{}|{}|{}|{}",
                user.key(),
                scope_key_str,
                raw_rev,
                att_ver,
                tl_token
            );

            {
                let g = self.timeline_cache.lock();
                if let Some(hit) = g.map.get(&cache_key) {
                    return Ok((Arc::clone(hit), raw_rev, tl_token, att_ver, true));
                }
            }

            let (c, consolidates) = agent.consolidated(ctx, scope, PENDING_IDS_MAX)?;
            if let Some(hook) = &*self.on_timeline_verify.lock() {
                hook();
            }

            let (raw_rev2, tl_token2, att_ver2) = store
                .timeline_cache_snapshot(agent.overlay().map(|v| v.as_ref()), scope.clone())?;
            if raw_rev2 != raw_rev || tl_token2 != tl_token || att_ver2 != att_ver {
                continue;
            }

            let mut recent_threads: Vec<usize> = (0..c.threads.len()).collect();
            let thread_pos_by_id: HashMap<String, usize> = c
                .threads
                .iter()
                .enumerate()
                .map(|(i, t)| (t.id.clone(), i))
                .collect();
            recent_threads.sort_by(|&a, &b| {
                let ta = &c.threads[a];
                let tb = &c.threads[b];
                tb.last
                    .cmp(&ta.last)
                    .then_with(|| tb.events.cmp(&ta.events))
                    .then_with(|| b.cmp(&a))
            });

            let mut recent_dirs: Vec<usize> = (0..c.directives.len()).collect();
            recent_dirs.sort_by(|&a, &b| {
                c.directives[b]
                    .date
                    .cmp(&c.directives[a].date)
                    .then_with(|| b.cmp(&a))
            });

            let mut events_by_thread: HashMap<String, Vec<usize>> = HashMap::new();
            for (i, ev) in c.events.iter().enumerate() {
                events_by_thread.entry(ev.thread.clone()).or_default().push(i);
            }

            let built = Arc::new(CachedWorkspaceTimeline {
                consolidation: c,
                consolidates,
                recent_threads,
                recent_dirs,
                thread_pos_by_id,
                events_by_thread,
                source_by_rec: Mutex::new(HashMap::new()),
            });

            {
                let mut g = self.timeline_cache.lock();
                if !g.map.contains_key(&cache_key) {
                    if g.order.len() >= 16 {
                        if let Some(evict) = g.order.pop_front() {
                            g.map.remove(&evict);
                        }
                    }
                    g.map.insert(cache_key.clone(), Arc::clone(&built));
                    g.order.push_back(cache_key);
                }
            }

            return Ok((built, raw_rev, tl_token, att_ver, false));
        }

        Err(WorkspaceError::Other(
            "timeline snapshot changed concurrently".to_string(),
        ))
    }

    pub async fn serve_workspace_timeline(self: Arc<Self>, admin: bool, req: Request) -> Response {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct TimelineReq {
            #[serde(rename = "userId", default)]
            user_id: String,
            #[serde(rename = "key", default)]
            key: String,
            #[serde(rename = "scope", default)]
            scope: Scope,
            #[serde(rename = "hydrateRecords", default)]
            hydrate_records: bool,
            #[serde(rename = "summaryOnly", default)]
            summary_only: bool,
            #[serde(rename = "sort", default)]
            sort: String,
            #[serde(rename = "limit", default)]
            limit: isize,
            #[serde(rename = "directivesLimit", default)]
            directives_limit: isize,
            #[serde(rename = "threadIds", default)]
            thread_ids: Vec<String>,
        }

        let Ok((parts, parsed)) = read_strict_body::<TimelineReq>(req, 16 << 20).await else {
            return view_error(&WorkspaceError::View(ViewError::Invalid));
        };
        let mut owner = ViewOwner {
            user_id: parsed.user_id,
            key: parsed.key,
        };
        if let Err(resp) = self.resolve_owner(&parts.extensions, &mut owner) {
            return resp;
        }
        let me = Arc::clone(&self);
        tokio::task::spawn_blocking(move || {
            let (ctx, _cancel) = CallContext::background().with_timeout(Duration::from_secs(30));
            let user_hold = match me.acquire_read_only_user(&ctx, admin, &owner) {
                Ok(Some(h)) => h,
                Ok(None) => {
                    return write_json(
                        StatusCode::OK,
                        &WorkspaceTimelineResponse {
                            stats: ZeroModelStats { model_calls: 0 },
                            ..Default::default()
                        },
                    )
                }
                Err(resp) => return resp,
            };
            let store = user_hold.store();
            let agent = user_hold.agent();
            if !parsed.scope.source_ids.is_empty() {
                if let Err(e) = store.check_sources_exist(&parsed.scope.source_ids) {
                    return view_error(&WorkspaceError::Store(e));
                }
            }
            let (cached, raw_rev, tl_token, att_ver, cache_hit) =
                match me.load_cached_workspace_timeline(&ctx, &user_hold.entry, &parsed.scope) {
                    Ok(t) => t,
                    Err(WorkspaceError::Other(msg))
                        if msg == "timeline snapshot changed concurrently" =>
                    {
                        let mut resp = write_json(
                            StatusCode::SERVICE_UNAVAILABLE,
                            &json!({
                                "code": "snapshot_busy",
                                "error": "Timeline snapshot changed concurrently; please retry",
                            }),
                        );
                        resp.headers_mut()
                            .insert(header::RETRY_AFTER, header::HeaderValue::from_static("1"));
                        return resp;
                    }
                    Err(e) => return view_error(&e),
                };

            let c = &cached.consolidation;
            let mask_on = me.current_safety_mask();
            let mask_str = |s: &str| -> String {
                if !mask_on || s.is_empty() {
                    s.to_string()
                } else {
                    mask(s).0
                }
            };

            let mut thread_indices = Vec::new();
            if !parsed.thread_ids.is_empty() {
                let mut seen_tid = HashSet::new();
                for tid_raw in &parsed.thread_ids {
                    let tid = tid_raw.trim();
                    if !tid.is_empty() && seen_tid.insert(tid.to_string()) {
                        if let Some(&pos) = cached.thread_pos_by_id.get(tid) {
                            thread_indices.push(pos);
                        }
                    }
                }
            } else {
                if parsed.sort.trim().eq_ignore_ascii_case("recent") {
                    thread_indices = cached.recent_threads.clone();
                } else {
                    thread_indices = (0..c.threads.len()).collect();
                }
                if parsed.limit > 0 && (parsed.limit as usize) < thread_indices.len() {
                    thread_indices.truncate(parsed.limit as usize);
                }
            }

            let threads: Vec<MemoryThreadWire> = thread_indices
                .iter()
                .map(|&p| {
                    let t = &c.threads[p];
                    MemoryThreadWire {
                        position: p,
                        id: t.id.clone(),
                        title: mask_str(&t.title),
                        events: t.events,
                        first: t.first.clone(),
                        last: t.last.clone(),
                    }
                })
                .collect();

            let mut seen_rec_ids = HashSet::new();
            let mut linked_rec_ids = Vec::new();
            let mut note_recs = |ids: &[String]| {
                for id in ids {
                    if !id.is_empty()
                        && linked_rec_ids.len() < 200
                        && seen_rec_ids.insert(id.clone())
                    {
                        linked_rec_ids.push(id.clone());
                    }
                }
            };

            let sliced_mode = parsed.summary_only
                || !parsed.thread_ids.is_empty()
                || parsed.limit > 0
                || parsed.directives_limit != 0;
            let mut events = Vec::new();
            let mut facts = Vec::new();
            if !parsed.summary_only || !parsed.thread_ids.is_empty() {
                if !parsed.thread_ids.is_empty() {
                    let mut targeted_recs = HashSet::new();
                    for &p in &thread_indices {
                        let tid = &c.threads[p].id;
                        if let Some(ev_idxs) = cached.events_by_thread.get(tid) {
                            for &ei in ev_idxs {
                                let e = &c.events[ei];
                                for r in &e.records {
                                    targeted_recs.insert(r.clone());
                                }
                                note_recs(&e.records);
                                events.push(MemoryEventWire {
                                    position: ei,
                                    id: e.id.clone(),
                                    thread: mask_str(&e.thread),
                                    date: e.date.clone(),
                                    text: mask_str(&e.text),
                                    records: e.records.clone(),
                                    entities: e.entities.clone(),
                                });
                            }
                        }
                    }
                    for (p, f) in c.facts.iter().enumerate() {
                        let matched = f
                            .values
                            .iter()
                            .any(|v| v.records.iter().any(|rid| targeted_recs.contains(rid)));
                        if !matched {
                            continue;
                        }
                        let key = mask_str(&f.key);
                        let vals: Vec<MemoryValueWire> = f
                            .values
                            .iter()
                            .map(|v| {
                                note_recs(&v.records);
                                MemoryValueWire {
                                    value: mask_str(&v.value),
                                    date: v.date.clone(),
                                    records: v.records.clone(),
                                    conflict: v.conflict,
                                    supersedes: if v.supersedes >= 0 {
                                        Some(v.supersedes)
                                    } else {
                                        None
                                    },
                                    withdrawn: v.withdrawn,
                                }
                            })
                            .collect();
                        facts.push(MemoryFactWire {
                            position: p,
                            id: key.clone(),
                            key,
                            values: vals,
                        });
                    }
                } else if !sliced_mode {
                    for (p, e) in c.events.iter().enumerate() {
                        note_recs(&e.records);
                        events.push(MemoryEventWire {
                            position: p,
                            id: e.id.clone(),
                            thread: mask_str(&e.thread),
                            date: e.date.clone(),
                            text: mask_str(&e.text),
                            records: e.records.clone(),
                            entities: e.entities.clone(),
                        });
                    }
                    for (p, f) in c.facts.iter().enumerate() {
                        let key = mask_str(&f.key);
                        let vals: Vec<MemoryValueWire> = f
                            .values
                            .iter()
                            .map(|v| {
                                note_recs(&v.records);
                                MemoryValueWire {
                                    value: mask_str(&v.value),
                                    date: v.date.clone(),
                                    records: v.records.clone(),
                                    conflict: v.conflict,
                                    supersedes: if v.supersedes >= 0 {
                                        Some(v.supersedes)
                                    } else {
                                        None
                                    },
                                    withdrawn: v.withdrawn,
                                }
                            })
                            .collect();
                        facts.push(MemoryFactWire {
                            position: p,
                            id: key.clone(),
                            key,
                            values: vals,
                        });
                    }
                }
            }

            let mut dir_indices = Vec::new();
            if parsed.directives_limit >= 0 {
                if parsed.sort.trim().eq_ignore_ascii_case("recent") {
                    dir_indices = cached.recent_dirs.clone();
                } else {
                    dir_indices = (0..c.directives.len()).collect();
                }
                let mut d_cap = parsed.directives_limit;
                if d_cap == 0
                    && (parsed.summary_only || parsed.limit > 0)
                    && parsed.thread_ids.is_empty()
                    && parsed.limit > 0
                {
                    d_cap = parsed.limit;
                }
                if d_cap > 0 && (d_cap as usize) < dir_indices.len() {
                    dir_indices.truncate(d_cap as usize);
                }
            }

            let mut missing_dir_recs = Vec::new();
            {
                let g = cached.source_by_rec.lock();
                let mut missing_seen = HashSet::new();
                for &p in &dir_indices {
                    for rid in &c.directives[p].records {
                        if !rid.is_empty()
                            && !g.contains_key(rid)
                            && missing_seen.insert(rid.clone())
                        {
                            missing_dir_recs.push(rid.clone());
                        }
                    }
                }
            }
            if !missing_dir_recs.is_empty() {
                if let Ok(resolved) = store.record_source_ids(&raw_rev, &missing_dir_recs) {
                    let mut g = cached.source_by_rec.lock();
                    for rid in missing_dir_recs {
                        let sid = resolved.get(&rid).cloned().unwrap_or_default();
                        g.insert(rid, sid);
                    }
                }
            }

            let mut directives = Vec::with_capacity(dir_indices.len());
            {
                let g = cached.source_by_rec.lock();
                for &p in &dir_indices {
                    let d = &c.directives[p];
                    note_recs(&d.records);
                    let mut src_list: Vec<String> = d
                        .records
                        .iter()
                        .filter_map(|rid| g.get(rid).filter(|s| !s.is_empty()).cloned())
                        .collect();
                    src_list.sort();
                    src_list.dedup();
                    let distinct_source_count = src_list.len();
                    directives.push(MemoryDirectiveWire {
                        position: p,
                        id: d.id.clone(),
                        date: d.date.clone(),
                        text: mask_str(&d.text),
                        records: d.records.clone(),
                        source_ids: src_list,
                        distinct_source_count,
                    });
                }
            }

            let mut evidence_out = Vec::new();
            if parsed.hydrate_records && !linked_rec_ids.is_empty() {
                if let Ok(hydrated) = agent.hydrate("", &parsed.scope, &linked_rec_ids) {
                    if !hydrated.is_empty() {
                        let origins_map =
                            load_citation_origins(&store, "", &linked_rec_ids).unwrap_or_default();
                        for ev in hydrated {
                            let mut item = WorkspaceTimelineEvidence {
                                id: ev.reference.id.clone(),
                                session: ev.source,
                                created_at: ev.date,
                                source_id: ev.source_id,
                                title: String::new(),
                                locator: String::new(),
                                content: mask_str(&truncate_snippet_runes(&ev.text, 1600)),
                            };
                            if let Some(origins) = origins_map.get(&item.id) {
                                if let Some(first) = origins.first() {
                                    if item.source_id.is_empty() {
                                        item.source_id = first.source_id.clone();
                                    }
                                    item.title = mask_str(&first.title);
                                    item.locator = first.locator.clone();
                                }
                            }
                            evidence_out.push(item);
                        }
                    }
                }
            }

            let mut resp = WorkspaceTimelineResponse {
                threads,
                events,
                facts,
                directives,
                evidence: evidence_out,
                watermark: None,
                pending: None,
                raw_revision: raw_rev,
                timeline_token: tl_token,
                attachment_version: att_ver,
                total_threads: c.threads.len(),
                total_events: c.events.len(),
                total_facts: c.facts.len(),
                total_directives: c.directives.len(),
                cache_hit,
                stats: ZeroModelStats { model_calls: 0 },
            };
            if cached.consolidates {
                resp.watermark = Some(c.watermark);
                resp.pending = Some(InspectPending {
                    count: c.pending,
                    ids: c.pending_ids.clone(),
                });
            }
            write_json(StatusCode::OK, &resp)
        })
        .await
        .unwrap_or_else(|_| view_error(&WorkspaceError::Other("timeline task panicked".into())))
    }
}
