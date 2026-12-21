pub mod compose;
pub mod config;
pub mod engine;
pub mod fold;
pub mod interactions;
pub mod layered;
pub mod layered_link;
pub mod maintenance;
pub mod role_reading;

#[cfg(test)]
mod tests;

pub use config::{Config, MODE_LAYERED};
pub use engine::{
    decode_record, edited, item_id, layer_texts, thread_text, value_text, Backlog, ClockFn,
    ConsolidateDrop, ConsolidateRequest, ConsolidateResult, ConsolidateTimings, Consolidation,
    Engine, MemoryDirective, MemoryEvent, MemoryFact, MemoryThread, MemoryValue, Progress,
    PromptsOverrideFn, ReadOverrideFn, ReadUnits, RecordLine, StoredRecord,
};
pub use fold::{bm25_top, lexical_tokens, parse_timeline_reply, BM25Index};
pub use horizon_llm::CallContext;
pub use layered_link::{judge_question_limit, BackfillLinksResult, LinkItem, LinkState};
pub use maintenance::{apply_maintenance, Change, Maintenance, Witness};
pub use role_reading::{
    default_role_reading, RoleReading, RoleReadingError, READ_EXCERPT, READ_FULL, READ_IGNORE,
};

use horizon_llm::LlmError;
use horizon_store::StoreError;
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Clone, Error)]
pub enum ConsolidateError {
    #[error("{0}")]
    Config(String),

    #[error("derived index is unavailable: {0}")]
    IndexUnavailable(String),

    #[error("{0}")]
    InvalidReply(String),

    #[error("model unavailable: linking deferred: {0}")]
    LinkDeferred(String),

    #[error("linking failed: {0}")]
    LinkingFailed(String),

    #[error("extraction panicked")]
    ExtractionPanic,

    #[error("context canceled")]
    Canceled,

    #[error("context deadline exceeded")]
    DeadlineExceeded,

    #[error(transparent)]
    Llm(#[from] LlmError),

    #[error("{0}")]
    Store(Arc<StoreError>),
}

impl From<StoreError> for ConsolidateError {
    fn from(e: StoreError) -> Self {
        Self::Store(Arc::new(e))
    }
}

impl ConsolidateError {
    pub fn is_request_too_large(&self) -> bool {
        matches!(self, Self::Llm(e) if e.is_request_too_large())
    }

    pub fn is_step_aborted(&self) -> bool {
        matches!(self, Self::Llm(e) if e.is_step_aborted())
    }

    pub fn is_budget_cap(&self) -> bool {
        matches!(self, Self::Llm(e) if e.is_budget_cap())
    }

    pub fn is_model_unavailable(&self) -> bool {
        matches!(self, Self::LinkDeferred(_))
            || matches!(self, Self::Llm(e) if e.is_model_unavailable())
    }

    pub fn is_attempt_timeout(&self) -> bool {
        matches!(self, Self::Llm(e) if e.is_attempt_timeout())
    }

    pub fn is_canceled(&self) -> bool {
        matches!(self, Self::Canceled) || matches!(self, Self::Llm(e) if e.is_canceled())
    }

    pub fn is_deadline_exceeded(&self) -> bool {
        matches!(self, Self::DeadlineExceeded)
            || matches!(self, Self::Llm(e) if e.is_deadline_exceeded())
    }

    pub fn is_link_deferred(&self) -> bool {
        matches!(self, Self::LinkDeferred(_))
    }

    pub fn store_error(&self) -> Option<&StoreError> {
        match self {
            Self::Store(e) => Some(e.as_ref()),
            _ => None,
        }
    }
}

/// Escapes `<`, `>`, and `&` in valid `serde_json::to_string` output identically to Go's
/// `encoding/json.Marshal` (`escapeHTML = true`), ensuring SHA-256 digests over JSON structs
/// (`extractionKeyWithModel`, `policyHash`) match Go byte-for-byte.
pub fn go_escape_json_html(json: &str) -> String {
    if !json.contains(['<', '>', '&']) {
        return json.to_string();
    }
    let mut out = String::with_capacity(json.len() + 16);
    for ch in json.chars() {
        match ch {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            _ => out.push(ch),
        }
    }
    out
}
