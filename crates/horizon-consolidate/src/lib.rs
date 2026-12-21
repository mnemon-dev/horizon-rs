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

fn format_go_json_float(tok: &str) -> String {
    let Ok(f) = tok.parse::<f64>() else {
        return tok.to_string();
    };
    if !f.is_finite() {
        return tok.to_string();
    }
    if f == 0.0 {
        return if f.is_sign_negative() {
            "-0".to_string()
        } else {
            "0".to_string()
        };
    }
    let abs = f.abs();
    if !(1e-6..1e21).contains(&abs) {
        let s = format!("{f:e}");
        if let Some((mant, exp)) = s.split_once('e') {
            if let Some(neg_exp) = exp.strip_prefix('-') {
                return format!("{mant}e-{neg_exp}");
            }
            let pos_exp = exp.strip_prefix('+').unwrap_or(exp);
            if pos_exp.len() == 1 {
                return format!("{mant}e+0{pos_exp}");
            }
            return format!("{mant}e+{pos_exp}");
        }
        return s;
    }
    format!("{f}")
}

/// Compacts a valid JSON snippet (`json.RawMessage` parity): strips unquoted whitespace
/// and escapes `<`, `>`, `&`, `U+2028`, `U+2029` inside strings without altering raw number lexemes.
pub fn go_compact_json_raw(json: &str) -> String {
    let mut out = String::with_capacity(json.len());
    let mut chars = json.chars();
    let mut in_string = false;
    while let Some(ch) = chars.next() {
        if in_string {
            match ch {
                '"' => {
                    in_string = false;
                    out.push('"');
                }
                '\\' => {
                    out.push('\\');
                    if let Some(esc) = chars.next() {
                        out.push(esc);
                    }
                }
                '<' => out.push_str("\\u003c"),
                '>' => out.push_str("\\u003e"),
                '&' => out.push_str("\\u0026"),
                '\u{2028}' => out.push_str("\\u2028"),
                '\u{2029}' => out.push_str("\\u2029"),
                _ => out.push(ch),
            }
        } else {
            match ch {
                '"' => {
                    in_string = true;
                    out.push('"');
                }
                ' ' | '\t' | '\r' | '\n' => {}
                _ => out.push(ch),
            }
        }
    }
    out
}

/// Canonicalizes valid `serde_json::to_string` output identically to Go 1.21+
/// `encoding/json.Marshal` (`escapeHTML = true`):
/// - inside strings: preserves `\` escapes (including `\b`, `\f`, `\"`, `\\`) and escapes `<`, `>`, `&`, `U+2028`, `U+2029`
/// - outside strings: strips unquoted JSON whitespace and formats `f64` numbers per Go `floatEncoder` (`5.0` -> `5`).
pub fn go_escape_json_html(json: &str) -> String {
    let mut out = String::with_capacity(json.len() + 16);
    let mut chars = json.chars().peekable();
    let mut in_string = false;
    while let Some(ch) = chars.next() {
        if in_string {
            match ch {
                '"' => {
                    in_string = false;
                    out.push('"');
                }
                '\\' => {
                    out.push('\\');
                    if let Some(esc) = chars.next() {
                        out.push(esc);
                    }
                }
                '<' => out.push_str("\\u003c"),
                '>' => out.push_str("\\u003e"),
                '&' => out.push_str("\\u0026"),
                '\u{2028}' => out.push_str("\\u2028"),
                '\u{2029}' => out.push_str("\\u2029"),
                _ => out.push(ch),
            }
        } else {
            match ch {
                '"' => {
                    in_string = true;
                    out.push('"');
                }
                ' ' | '\t' | '\r' | '\n' => {}
                '-' | '0'..='9' => {
                    let mut tok = String::new();
                    tok.push(ch);
                    while let Some(&nc) = chars.peek() {
                        if nc.is_ascii_digit() || matches!(nc, '.' | 'e' | 'E' | '+' | '-') {
                            tok.push(nc);
                            chars.next();
                        } else {
                            break;
                        }
                    }
                    if tok.contains(['.', 'e', 'E']) {
                        out.push_str(&format_go_json_float(&tok));
                    } else {
                        out.push_str(&tok);
                    }
                }
                _ => out.push(ch),
            }
        }
    }
    out
}
