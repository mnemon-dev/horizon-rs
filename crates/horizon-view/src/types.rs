use horizon_safety::Usage;
use horizon_store::{
    deserialize_signed_usize_sentinel, null_as_default, serialize_go_f64, Evidence,
    OperationStatus, OperationSummary, Reference, Scope, ViewVersionRecord, WriteReceiptSpec,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

pub const CURRENT_DELIVERY_POLICY_VERSION: &str = "search-delivery/2";
pub const PRESET_HORIZON_V1: &str = "horizon/v1";

pub(crate) fn is_false(v: &bool) -> bool {
    !*v
}
pub(crate) fn is_zero_i64(v: &i64) -> bool {
    *v == 0
}
pub(crate) fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}
pub(crate) fn is_zero_f64(v: &f64) -> bool {
    *v == 0.0
}
pub(crate) fn is_default_scope(s: &Scope) -> bool {
    s == &Scope::default()
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Need {
    #[serde(rename = "text", default)]
    pub text: String,
    #[serde(rename = "all", default)]
    pub all: bool,
    #[serde(rename = "covered", default)]
    pub covered: bool,
    #[serde(rename = "hasEvidence", default)]
    pub has_evidence: bool,
    #[serde(rename = "evaluated", default)]
    pub evaluated: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReadStats {
    #[serde(rename = "searches", default)]
    pub searches: usize,
    #[serde(rename = "plannerCalls", default)]
    pub planner_calls: usize,
    #[serde(rename = "decisionCalls", default)]
    pub decision_calls: usize,
    #[serde(rename = "queryMs", default, serialize_with = "serialize_go_f64")]
    pub query_ms: f64,
    #[serde(rename = "modelMs", default, serialize_with = "serialize_go_f64")]
    pub model_ms: f64,
    #[serde(
        rename = "lexicalMs",
        default,
        skip_serializing_if = "is_zero_f64",
        serialize_with = "serialize_go_f64"
    )]
    pub lexical_ms: f64,
    #[serde(rename = "candidates", default)]
    pub candidates: usize,
    #[serde(rename = "usage", default)]
    pub usage: Usage,
    #[serde(
        rename = "degraded",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub degraded: Vec<String>,
    #[serde(
        rename = "indexRoutes",
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub index_routes: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewEntry {
    #[serde(rename = "handle", default)]
    pub handle: String,
    #[serde(rename = "kind", default)]
    pub kind: String,
    #[serde(rename = "title", default)]
    pub title: String,
    #[serde(rename = "count", default)]
    pub count: usize,
    #[serde(rename = "date", default, skip_serializing_if = "String::is_empty")]
    pub date: String,
    #[serde(
        rename = "sources",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub sources: Vec<String>,
    #[serde(rename = "conflict", default, skip_serializing_if = "is_false")]
    pub conflict: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CitationSummary {
    #[serde(rename = "id", default)]
    pub id: String,
    #[serde(rename = "hash", default)]
    pub hash: String,
    #[serde(rename = "originRecordId", default, skip_serializing_if = "String::is_empty")]
    pub origin_record_id: String,
    #[serde(rename = "sourceId", default, skip_serializing_if = "String::is_empty")]
    pub source_id: String,
    #[serde(rename = "recordId", default, skip_serializing_if = "String::is_empty")]
    pub record_id: String,
    #[serde(rename = "role", default, skip_serializing_if = "String::is_empty")]
    pub role: String,
    #[serde(rename = "heading", default, skip_serializing_if = "String::is_empty")]
    pub heading: String,
    #[serde(rename = "anchor", default, skip_serializing_if = "String::is_empty")]
    pub anchor: String,
    #[serde(rename = "title", default, skip_serializing_if = "String::is_empty")]
    pub title: String,
    #[serde(rename = "locator", default, skip_serializing_if = "String::is_empty")]
    pub locator: String,
    #[serde(rename = "start", default)]
    pub start: usize,
    #[serde(rename = "end", default)]
    pub end: usize,
}

pub type BuildSignatureFn = Arc<dyn Fn(&ViewSpec) -> String + Send + Sync>;

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct ReadViewRequest {
    #[serde(rename = "id", default)]
    pub id: String,
    #[serde(rename = "scope", default, skip_serializing_if = "is_default_scope")]
    pub scope: Scope,
    #[serde(rename = "node", default, skip_serializing_if = "String::is_empty")]
    pub node: String,
    #[serde(rename = "version", default, skip_serializing_if = "String::is_empty")]
    pub version: String,
    #[serde(rename = "generation", default, skip_serializing_if = "is_zero_i64")]
    pub generation: i64,
    #[serde(rename = "cursor", default, skip_serializing_if = "String::is_empty")]
    pub cursor: String,
    #[serde(
        rename = "offset",
        default,
        skip_serializing_if = "is_zero_usize",
        deserialize_with = "deserialize_signed_usize_sentinel"
    )]
    pub offset: usize,
    #[serde(rename = "ifVersion", default, skip_serializing_if = "String::is_empty")]
    pub if_version: String,
    #[serde(rename = "sourceDetail", default, skip_serializing_if = "String::is_empty")]
    pub source_detail: String,
    #[serde(rename = "consumerId", default, skip_serializing_if = "String::is_empty")]
    pub consumer_id: String,
    #[serde(rename = "windowId", default, skip_serializing_if = "String::is_empty")]
    pub window_id: String,
    #[serde(skip)]
    pub search_policy: String,
    #[serde(skip)]
    pub required_policy_version: String,
    #[serde(skip)]
    pub current_mask: Option<bool>,
    #[serde(skip)]
    pub current_build_signature: Option<BuildSignatureFn>,
    #[serde(skip)]
    pub use_byte_cursor: bool,
    #[serde(skip)]
    pub include_delivery_digest: bool,
}

impl std::fmt::Debug for ReadViewRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReadViewRequest")
            .field("id", &self.id)
            .field("node", &self.node)
            .field("version", &self.version)
            .field("generation", &self.generation)
            .field("cursor", &self.cursor)
            .finish()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MandatoryDelta {
    #[serde(rename = "deltaId", default)]
    pub delta_id: String,
    #[serde(rename = "recordId", default, skip_serializing_if = "String::is_empty")]
    pub record_id: String,
    #[serde(rename = "originSourceId", default, skip_serializing_if = "String::is_empty")]
    pub origin_source_id: String,
    #[serde(rename = "supersedesId", default, skip_serializing_if = "String::is_empty")]
    pub supersedes_id: String,
    #[serde(rename = "isRevocation", default, skip_serializing_if = "is_false")]
    pub is_revocation: bool,
    #[serde(rename = "title", default, skip_serializing_if = "String::is_empty")]
    pub title: String,
    #[serde(rename = "content", default)]
    pub content: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewReadStats {
    #[serde(rename = "modelCalls", default)]
    pub model_calls: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ViewEvidence {
    #[serde(flatten)]
    pub evidence: Evidence,
    #[serde(rename = "handle", default)]
    pub handle: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewSpec {
    #[serde(rename = "id", default)]
    pub id: String,
    #[serde(rename = "task", default)]
    pub task: String,
    #[serde(rename = "scope", default)]
    pub scope: Scope,
    #[serde(
        rename = "maxItems",
        default,
        skip_serializing_if = "is_zero_usize",
        deserialize_with = "deserialize_signed_usize_sentinel"
    )]
    pub max_items: usize,
    #[serde(
        rename = "maxCharacters",
        default,
        skip_serializing_if = "is_zero_usize",
        deserialize_with = "deserialize_signed_usize_sentinel"
    )]
    pub max_characters: usize,
    #[serde(
        rename = "maxCandidates",
        default,
        skip_serializing_if = "is_zero_usize",
        deserialize_with = "deserialize_signed_usize_sentinel"
    )]
    pub max_candidates: usize,
    #[serde(rename = "preset", default, skip_serializing_if = "String::is_empty")]
    pub preset: String,
    #[serde(rename = "source", default, skip_serializing_if = "String::is_empty")]
    pub source: String,
    #[serde(
        rename = "topK",
        default,
        skip_serializing_if = "is_zero_usize",
        deserialize_with = "deserialize_signed_usize_sentinel"
    )]
    pub top_k: usize,
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct RegisterViewRequest {
    #[serde(flatten)]
    pub spec: ViewSpec,
    #[serde(rename = "expectedRevision", default, skip_serializing_if = "String::is_empty")]
    pub expected_revision: String,
    #[serde(skip)]
    pub receipt: Option<WriteReceiptSpec>,
}

impl std::fmt::Debug for RegisterViewRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RegisterViewRequest")
            .field("spec", &self.spec)
            .field("expected_revision", &self.expected_revision)
            .finish()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewPosition {
    #[serde(rename = "node", default, skip_serializing_if = "String::is_empty")]
    pub node: String,
    #[serde(
        rename = "offset",
        default,
        skip_serializing_if = "is_zero_usize",
        deserialize_with = "deserialize_signed_usize_sentinel"
    )]
    pub offset: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RegisteredView {
    #[serde(flatten)]
    pub spec: ViewSpec,
    #[serde(rename = "version", default, skip_serializing_if = "String::is_empty")]
    pub version: String,
    #[serde(rename = "revision", default)]
    pub revision: String,
    #[serde(rename = "expanded", default, deserialize_with = "null_as_default")]
    pub expanded: Vec<String>,
    #[serde(rename = "resume", default)]
    pub resume: ViewPosition,
    #[serde(rename = "generation", default, skip_serializing_if = "is_zero_i64")]
    pub generation: i64,
    #[serde(rename = "specVersion", default, skip_serializing_if = "is_zero_i64")]
    pub spec_version: i64,
    #[serde(rename = "unbuilt", default, skip_serializing_if = "is_false")]
    pub unbuilt: bool,
    #[serde(rename = "noEvidence", default)]
    pub no_evidence: bool,
    #[serde(rename = "needsRefresh", default, skip_serializing_if = "Option::is_none")]
    pub needs_refresh: Option<bool>,
    #[serde(rename = "configOutdated", default, skip_serializing_if = "Option::is_none")]
    pub config_outdated: Option<bool>,
    #[serde(rename = "fenceBlocked", default, skip_serializing_if = "Option::is_none")]
    pub fence_blocked: Option<bool>,
    #[serde(rename = "fenceReason", default, skip_serializing_if = "String::is_empty")]
    pub fence_reason: String,
    #[serde(rename = "latestOperation", default, skip_serializing_if = "Option::is_none")]
    pub latest_operation: Option<OperationSummary>,
    #[serde(rename = "opId", default, skip_serializing_if = "String::is_empty")]
    pub op_id: String,
    #[serde(rename = "operation", default, skip_serializing_if = "Option::is_none")]
    pub operation: Option<OperationStatus>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeleteViewRequest {
    #[serde(rename = "id", default)]
    pub id: String,
    #[serde(rename = "scope", default, skip_serializing_if = "is_default_scope")]
    pub scope: Scope,
    #[serde(rename = "expectedRevision", default, skip_serializing_if = "String::is_empty")]
    pub expected_revision: String,
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct ListViewsRequest {
    #[serde(rename = "allScopes", default, skip_serializing_if = "is_false")]
    pub all_scopes: bool,
    #[serde(rename = "scope", default, skip_serializing_if = "is_default_scope")]
    pub scope: Scope,
    #[serde(rename = "after", default, skip_serializing_if = "String::is_empty")]
    pub after: String,
    #[serde(
        rename = "limit",
        default,
        skip_serializing_if = "is_zero_usize",
        deserialize_with = "deserialize_signed_usize_sentinel"
    )]
    pub limit: usize,
    #[serde(skip)]
    pub enrich_product_metadata: bool,
    #[serde(skip)]
    pub search_policy: String,
    #[serde(skip)]
    pub required_policy_version: String,
    #[serde(skip)]
    pub current_mask: Option<bool>,
    #[serde(skip)]
    pub current_build_signature: Option<BuildSignatureFn>,
}

impl std::fmt::Debug for ListViewsRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ListViewsRequest")
            .field("all_scopes", &self.all_scopes)
            .field("after", &self.after)
            .field("limit", &self.limit)
            .finish()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ViewList {
    #[serde(rename = "views", default, deserialize_with = "null_as_default")]
    pub views: Vec<RegisteredView>,
    #[serde(rename = "next", default, skip_serializing_if = "String::is_empty")]
    pub next: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewVersionsResponse {
    #[serde(rename = "viewId", default)]
    pub view_id: String,
    #[serde(rename = "scope", default)]
    pub scope: Scope,
    #[serde(rename = "specVersion", default)]
    pub spec_version: i64,
    #[serde(rename = "currentVersion", default, skip_serializing_if = "String::is_empty")]
    pub current_version: String,
    #[serde(rename = "unbuilt", default, skip_serializing_if = "is_false")]
    pub unbuilt: bool,
    #[serde(rename = "revision", default)]
    pub revision: String,
    #[serde(rename = "versions", default, deserialize_with = "null_as_default")]
    pub versions: Vec<ViewVersionRecord>,
}

/// Witness field declaration order matches Go (`thread`, `chunk`, `hash`, `start`, `end`)
/// so `view_handle("member", &witness)` produces identical hashes across Go and Rust.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Witness {
    #[serde(rename = "thread", default)]
    pub thread: String,
    #[serde(rename = "chunk", default)]
    pub chunk: String,
    #[serde(rename = "hash", default)]
    pub hash: String,
    #[serde(rename = "start", default, skip_serializing_if = "is_zero_usize")]
    pub start: usize,
    #[serde(rename = "end", default, skip_serializing_if = "is_zero_usize")]
    pub end: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Composition {
    #[serde(rename = "id", default)]
    pub id: String,
    #[serde(rename = "task", default, skip_serializing_if = "String::is_empty")]
    pub task: String,
    #[serde(rename = "revision", default, skip_serializing_if = "String::is_empty")]
    pub revision: String,
    #[serde(rename = "generation", default, skip_serializing_if = "is_zero_i64")]
    pub generation: i64,
    #[serde(
        rename = "evidence",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub evidence: Vec<Witness>,
}

/// ViewSearchItem field order matches Go (`id`, `content`, `score`, `createdAt`)
/// so `view_handle("search", &items)` produces identical snapshot versions.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ViewSearchItem {
    #[serde(rename = "id", default)]
    pub id: String,
    #[serde(rename = "content", default)]
    pub content: String,
    #[serde(
        rename = "score",
        default,
        skip_serializing_if = "is_zero_f64",
        serialize_with = "serialize_go_f64"
    )]
    pub score: f64,
    #[serde(rename = "createdAt", default, skip_serializing_if = "String::is_empty")]
    pub created_at: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ViewSearchSnapshot {
    #[serde(
        rename = "witnesses",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub witnesses: Vec<Witness>,
    #[serde(rename = "rawOnly", default, skip_serializing_if = "is_false")]
    pub raw_only: bool,
    #[serde(rename = "policy", default, skip_serializing_if = "String::is_empty")]
    pub policy: String,
    #[serde(
        rename = "deliveryPolicyVersion",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub delivery_policy_version: String,
    #[serde(rename = "builtMask", default, skip_serializing_if = "is_false")]
    pub built_mask: bool,
    #[serde(rename = "buildSignature", default, skip_serializing_if = "String::is_empty")]
    pub build_signature: String,
    #[serde(rename = "items", default, deserialize_with = "null_as_default")]
    pub items: Vec<ViewSearchItem>,
    #[serde(
        rename = "sources",
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub sources: BTreeMap<String, Vec<Reference>>,
    #[serde(rename = "rawRevision", default)]
    pub raw_revision: String,
    #[serde(rename = "indexRevision", default)]
    pub index_revision: String,
    #[serde(rename = "indexStale", default, skip_serializing_if = "is_false")]
    pub index_stale: bool,
    #[serde(rename = "noEvidence", default, skip_serializing_if = "is_false")]
    pub no_evidence: bool,
    #[serde(rename = "truncated", default, skip_serializing_if = "is_false")]
    pub truncated: bool,
    #[serde(rename = "stats", default)]
    pub stats: ReadStats,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefreshViewRequest {
    #[serde(rename = "id", default)]
    pub id: String,
    #[serde(rename = "scope", default, skip_serializing_if = "is_default_scope")]
    pub scope: Scope,
    #[serde(rename = "expectedRevision", default)]
    pub expected_revision: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ViewPage {
    #[serde(rename = "spec", default)]
    pub spec: ViewSpec,
    #[serde(rename = "id", default)]
    pub id: String,
    #[serde(rename = "version", default)]
    pub version: String,
    #[serde(rename = "revision", default)]
    pub revision: String,
    #[serde(rename = "rawRevision", default)]
    pub raw_revision: String,
    #[serde(rename = "indexRevision", default)]
    pub index_revision: String,
    #[serde(rename = "indexStale", default, skip_serializing_if = "is_false")]
    pub index_stale: bool,
    #[serde(rename = "noEvidence", default)]
    pub no_evidence: bool,
    #[serde(rename = "configOutdated", default, skip_serializing_if = "is_false")]
    pub config_outdated: bool,
    #[serde(rename = "pending", default)]
    pub pending: usize,
    #[serde(rename = "changed", default)]
    pub changed: bool,
    #[serde(rename = "notModified", default, skip_serializing_if = "is_false")]
    pub not_modified: bool,
    #[serde(rename = "recordsLimited", default, skip_serializing_if = "is_false")]
    pub records_limited: bool,
    #[serde(rename = "text", default)]
    pub text: String,
    #[serde(rename = "items", default, deserialize_with = "null_as_default")]
    pub items: Vec<ViewEntry>,
    #[serde(
        rename = "evidence",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub evidence: Vec<ViewEvidence>,
    #[serde(rename = "next", default, skip_serializing_if = "Option::is_none")]
    pub next: Option<usize>,
    #[serde(rename = "nextCursor", default, skip_serializing_if = "String::is_empty")]
    pub next_cursor: String,
    #[serde(rename = "total", default)]
    pub total: usize,
    #[serde(rename = "truncated", default, skip_serializing_if = "is_false")]
    pub truncated: bool,
    #[serde(rename = "expanded", default, deserialize_with = "null_as_default")]
    pub expanded: Vec<String>,
    #[serde(rename = "resume", default)]
    pub resume: ViewPosition,
    #[serde(rename = "invalidated", default, deserialize_with = "null_as_default")]
    pub invalidated: Vec<String>,
    #[serde(rename = "stats", default)]
    pub stats: ViewReadStats,
    #[serde(
        rename = "searchItems",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub search_items: Vec<ViewSearchItem>,
    #[serde(
        rename = "citationSummaries",
        default,
        skip_serializing_if = "HashMap::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub citation_summaries: HashMap<String, Vec<CitationSummary>>,
    #[serde(
        rename = "sources",
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub sources: BTreeMap<String, Vec<Reference>>,
    #[serde(rename = "generation", default, skip_serializing_if = "is_zero_i64")]
    pub generation: i64,
    #[serde(rename = "specVersion", default, skip_serializing_if = "is_zero_i64")]
    pub spec_version: i64,
    #[serde(rename = "needsRefresh", default, skip_serializing_if = "is_false")]
    pub needs_refresh: bool,
    #[serde(rename = "latestOperation", default, skip_serializing_if = "Option::is_none")]
    pub latest_operation: Option<OperationSummary>,
    #[serde(rename = "searchStats", default, skip_serializing_if = "Option::is_none")]
    pub search_stats: Option<ReadStats>,
    #[serde(rename = "deliveryId", default, skip_serializing_if = "String::is_empty")]
    pub delivery_id: String,
    #[serde(rename = "payloadDigest", default, skip_serializing_if = "String::is_empty")]
    pub payload_digest: String,
    #[serde(
        rename = "mandatoryDeltas",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub mandatory_deltas: Vec<MandatoryDelta>,
    #[serde(
        rename = "coveredDeltaIds",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub covered_delta_ids: Vec<String>,
    #[serde(
        rename = "undeliveredDeltaIds",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub undelivered_delta_ids: Vec<String>,
    #[serde(rename = "versionGap", default, skip_serializing_if = "is_false")]
    pub version_gap: bool,
}
