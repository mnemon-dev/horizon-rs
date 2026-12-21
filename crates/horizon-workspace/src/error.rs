use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use horizon_llm::LlmError;
use horizon_store::{
    public_request_digest, retryable as store_retryable, OperationStatus, RedactedResultEnvelope,
    StoreError, WriteReceipt, TARGET_SOURCE_CONSOLIDATE, TARGET_SOURCE_SEARCH, TARGET_VIEW_BUILD,
};
use horizon_view::ViewError;
use serde::Serialize;
use serde_json::{json, Value as JsonValue};

use crate::intel_bridge::{ConsolidateError, RetrieveError};
use crate::items::ErrorResponse;
use crate::registry::ERR_CLOSING_MSG;

#[derive(Debug)]
pub enum WorkspaceError {
    OpUnknown {
        op_id: String,
        status: OperationStatus,
    },
    OpFailedReplay {
        op_id: String,
        status: OperationStatus,
    },
    OpSucceededMissingResult {
        op_id: String,
        status: OperationStatus,
    },
    OpAmbiguous {
        op_id: String,
        operation: OperationStatus,
        write_receipt: WriteReceipt,
    },
    OpSecurityFence {
        op_id: String,
        result_version: String,
        reason: String,
        message: String,
    },
    Store(StoreError),
    View(ViewError),
    Llm(LlmError),
    Retrieve(RetrieveError),
    Consolidate(ConsolidateError),
    Closing,
    Canceled,
    DeadlineExceeded,
    Invalid(String),
    Other(String),
}

fn clone_store_error(e: &StoreError) -> StoreError {
    match e {
        StoreError::Conflict => StoreError::Conflict,
        StoreError::Changed => StoreError::Changed,
        StoreError::DocumentExists => StoreError::DocumentExists,
        StoreError::LegacySplitStore(s) => StoreError::LegacySplitStore(s.clone()),
        StoreError::SourceInvalid(s) => StoreError::SourceInvalid(s.clone()),
        StoreError::SourceNotFound => StoreError::SourceNotFound,
        StoreError::SourceConflict => StoreError::SourceConflict,
        StoreError::StreamOffsetMismatch(s) => StoreError::StreamOffsetMismatch(s.clone()),
        StoreError::StreamPrefixMismatch(s) => StoreError::StreamPrefixMismatch(s.clone()),
        StoreError::OpNotFound => StoreError::OpNotFound,
        StoreError::OpDigestMismatch => StoreError::OpDigestMismatch,
        StoreError::OpUnknown => StoreError::OpUnknown,
        StoreError::TargetOperationInProgress => StoreError::TargetOperationInProgress,
        StoreError::BackfillConcurrentConflict => StoreError::BackfillConcurrentConflict,
        StoreError::ViewVersionNotFound => StoreError::ViewVersionNotFound,
        StoreError::ViewVersionConflict(s) => StoreError::ViewVersionConflict(s.clone()),
        StoreError::ViewVersionMigrationConflict(s) => {
            StoreError::ViewVersionMigrationConflict(s.clone())
        }
        StoreError::UnknownRevision => StoreError::UnknownRevision,
        StoreError::ReadOnly(s) => StoreError::ReadOnly(s.clone()),
        StoreError::Io(io_err) => {
            StoreError::Io(std::io::Error::new(io_err.kind(), io_err.to_string()))
        }
        StoreError::Sqlite(sq_err) => StoreError::Other(sq_err.to_string()),
        StoreError::Json(je) => StoreError::Other(je.to_string()),
        StoreError::Other(s) => StoreError::Other(s.clone()),
    }
}

fn clone_view_error(e: &ViewError) -> ViewError {
    match e {
        ViewError::Invalid => ViewError::Invalid,
        ViewError::NotFound => ViewError::NotFound,
        ViewError::Conflict => ViewError::Conflict,
        ViewError::Stale { reason, message } => ViewError::Stale {
            reason: reason.clone(),
            message: message.clone(),
        },
        ViewError::Unbuilt => ViewError::Unbuilt,
        ViewError::InvalidCursor => ViewError::InvalidCursor,
        ViewError::ReadOnly => ViewError::ReadOnly,
        ViewError::Store(se) => ViewError::Store(clone_store_error(se)),
        ViewError::Sqlite(sq) => ViewError::Other(sq.to_string()),
        ViewError::Json(je) => ViewError::Other(je.to_string()),
        ViewError::Other(s) => ViewError::Other(s.clone()),
    }
}

impl Clone for WorkspaceError {
    fn clone(&self) -> Self {
        match self {
            Self::OpUnknown { op_id, status } => Self::OpUnknown {
                op_id: op_id.clone(),
                status: status.clone(),
            },
            Self::OpFailedReplay { op_id, status } => Self::OpFailedReplay {
                op_id: op_id.clone(),
                status: status.clone(),
            },
            Self::OpSucceededMissingResult { op_id, status } => Self::OpSucceededMissingResult {
                op_id: op_id.clone(),
                status: status.clone(),
            },
            Self::OpAmbiguous {
                op_id,
                operation,
                write_receipt,
            } => Self::OpAmbiguous {
                op_id: op_id.clone(),
                operation: operation.clone(),
                write_receipt: write_receipt.clone(),
            },
            Self::OpSecurityFence {
                op_id,
                result_version,
                reason,
                message,
            } => Self::OpSecurityFence {
                op_id: op_id.clone(),
                result_version: result_version.clone(),
                reason: reason.clone(),
                message: message.clone(),
            },
            Self::Store(e) => Self::Store(clone_store_error(e)),
            Self::View(e) => Self::View(clone_view_error(e)),
            Self::Llm(e) => Self::Llm(e.clone()),
            Self::Retrieve(e) => Self::Retrieve(e.clone()),
            Self::Consolidate(e) => Self::Consolidate(e.clone()),
            Self::Closing => Self::Closing,
            Self::Canceled => Self::Canceled,
            Self::DeadlineExceeded => Self::DeadlineExceeded,
            Self::Invalid(s) => Self::Invalid(s.clone()),
            Self::Other(s) => Self::Other(s.clone()),
        }
    }
}

impl std::fmt::Display for WorkspaceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OpUnknown { .. } => write!(
                f,
                "Operation entered unknown billing state; inspect settledWatermarks and issue a new opId to continue"
            ),
            Self::OpFailedReplay { status, .. } => {
                if !status.error.is_empty() {
                    write!(f, "{}", status.error)
                } else {
                    write!(f, "Operation previously failed")
                }
            }
            Self::OpSucceededMissingResult { .. } => write!(
                f,
                "Operation previously succeeded but its stored result payload is missing; issue a new opId to re-run"
            ),
            Self::OpAmbiguous { .. } => write!(
                f,
                "opId refers to distinct legacy records in operations and write_receipts; inspect both records"
            ),
            Self::OpSecurityFence { message, .. } => {
                if !message.is_empty() {
                    write!(f, "{message}")
                } else {
                    write!(
                        f,
                        "Cached operation result can no longer be delivered under current delivery rules"
                    )
                }
            }
            Self::Store(e) => write!(f, "{e}"),
            Self::View(e) => write!(f, "{e}"),
            Self::Llm(e) => write!(f, "{e}"),
            Self::Retrieve(e) => write!(f, "{e}"),
            Self::Consolidate(e) => write!(f, "{e}"),
            Self::Closing => write!(f, "{ERR_CLOSING_MSG}"),
            Self::Canceled => write!(f, "context canceled"),
            Self::DeadlineExceeded => write!(f, "context deadline exceeded"),
            Self::Invalid(s) => write!(f, "{s}"),
            Self::Other(s) => write!(f, "{s}"),
        }
    }
}

impl From<StoreError> for WorkspaceError {
    fn from(e: StoreError) -> Self {
        Self::Store(e)
    }
}

impl From<ViewError> for WorkspaceError {
    fn from(e: ViewError) -> Self {
        match e {
            ViewError::Store(se) => Self::Store(se),
            other => Self::View(other),
        }
    }
}

impl From<LlmError> for WorkspaceError {
    fn from(e: LlmError) -> Self {
        Self::Llm(e)
    }
}

impl From<RetrieveError> for WorkspaceError {
    fn from(e: RetrieveError) -> Self {
        Self::Retrieve(e)
    }
}

impl From<ConsolidateError> for WorkspaceError {
    fn from(e: ConsolidateError) -> Self {
        Self::Consolidate(e)
    }
}

impl WorkspaceError {
    pub fn from_registry_err(msg: String) -> Self {
        if msg == ERR_CLOSING_MSG {
            Self::Closing
        } else if msg.contains("context canceled") {
            Self::Canceled
        } else if msg.contains("context deadline exceeded") {
            Self::DeadlineExceeded
        } else if msg.contains("legacy 3-DB tenant store") {
            Self::Store(StoreError::LegacySplitStore(msg))
        } else {
            Self::Other(msg)
        }
    }

    pub fn store_err(&self) -> Option<&StoreError> {
        match self {
            Self::Store(e) => Some(e),
            Self::View(ViewError::Store(e)) => Some(e),
            Self::Retrieve(r) => r.store_error(),
            Self::Consolidate(c) => c.store_error(),
            _ => None,
        }
    }

    pub fn is_op_digest_mismatch(&self) -> bool {
        self.store_err().is_some_and(|e| e.is_op_digest_mismatch())
    }

    pub fn is_target_operation_in_progress(&self) -> bool {
        self.store_err()
            .is_some_and(|e| e.is_target_operation_in_progress())
    }

    pub fn is_op_unknown(&self) -> bool {
        matches!(self, Self::OpUnknown { .. })
            || self.store_err().is_some_and(|e| e.is_op_unknown())
    }

    pub fn is_step_aborted(&self) -> bool {
        match self {
            Self::Llm(e) => e.is_step_aborted(),
            Self::Retrieve(e) => e.is_step_aborted(),
            Self::Consolidate(e) => e.is_step_aborted(),
            _ => false,
        }
    }

    pub fn is_no_model_configured(&self) -> bool {
        matches!(self, Self::Retrieve(e) if e.is_no_model_configured())
    }

    pub fn is_budget_cap(&self) -> bool {
        match self {
            Self::Llm(e) => e.is_budget_cap(),
            Self::Retrieve(e) => e.is_budget_cap(),
            Self::Consolidate(e) => e.is_budget_cap(),
            _ => false,
        }
    }

    pub fn is_model_unavailable(&self) -> bool {
        match self {
            Self::Llm(e) => e.is_model_unavailable(),
            Self::Retrieve(e) => e.is_model_unavailable(),
            Self::Consolidate(e) => e.is_model_unavailable(),
            _ => false,
        }
    }

    pub fn is_source_invalid(&self) -> bool {
        self.store_err().is_some_and(|e| e.is_source_invalid())
    }

    pub fn is_source_not_found(&self) -> bool {
        self.store_err().is_some_and(|e| e.is_source_not_found())
    }

    pub fn is_source_conflict(&self) -> bool {
        self.store_err().is_some_and(|e| e.is_source_conflict())
    }

    pub fn is_stream_prefix_mismatch(&self) -> bool {
        self.store_err()
            .is_some_and(|e| e.is_stream_prefix_mismatch())
    }

    pub fn is_stream_offset_mismatch(&self) -> bool {
        self.store_err()
            .is_some_and(|e| e.is_stream_offset_mismatch())
    }

    pub fn is_view_version_not_found(&self) -> bool {
        self.store_err()
            .is_some_and(|e| e.is_view_version_not_found())
    }

    pub fn is_retryable(&self) -> bool {
        if matches!(
            self,
            Self::Closing | Self::Canceled | Self::DeadlineExceeded
        ) {
            return true;
        }
        if match self {
            Self::Llm(e) => e.is_canceled() || e.is_deadline_exceeded(),
            Self::Retrieve(e) => e.is_canceled() || e.is_deadline_exceeded(),
            Self::Consolidate(e) => e.is_canceled() || e.is_deadline_exceeded(),
            _ => false,
        } {
            return true;
        }
        if let Some(se) = self.store_err() {
            if se.is_conflict() || store_retryable(se) {
                return true;
            }
        }
        let msg = self.to_string();
        msg.contains("database is locked")
            || msg.contains("SQLITE_BUSY")
            || msg.contains("too many open files")
    }
}

pub fn op_security_fence_from_err(
    op_id: &str,
    result_version: &str,
    err: WorkspaceError,
) -> WorkspaceError {
    match err {
        WorkspaceError::OpSecurityFence { .. } => err,
        WorkspaceError::View(ViewError::Stale { reason, message }) => {
            let eff_reason = if reason.is_empty() {
                "source_replaced".to_string()
            } else {
                reason
            };
            let eff_msg = if message.is_empty() {
                horizon_view::ERR_VIEW_STALE_DEFAULT_MSG.to_string()
            } else {
                message
            };
            WorkspaceError::OpSecurityFence {
                op_id: op_id.to_string(),
                result_version: result_version.to_string(),
                reason: eff_reason,
                message: eff_msg,
            }
        }
        other => other,
    }
}

pub fn redact_reason_from_payload(raw: &[u8]) -> Option<String> {
    let env: RedactedResultEnvelope = serde_json::from_slice(raw).ok()?;
    if !env.redacted {
        return None;
    }
    if env.reason.is_empty() {
        Some("redacted".to_string())
    } else {
        Some(env.reason)
    }
}

pub fn write_json<T: Serialize>(status: StatusCode, value: &T) -> Response {
    let mut body = serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
    body.push(b'\n');
    (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        body,
    )
        .into_response()
}

pub fn write_raw_json(status: StatusCode, raw: Vec<u8>) -> Response {
    (status, [(header::CONTENT_TYPE, "application/json")], raw).into_response()
}

pub fn write_error(status: StatusCode, message: impl Into<String>) -> Response {
    write_json(
        status,
        &ErrorResponse {
            error: message.into(),
        },
    )
}

pub fn write_lite_add_error(status: StatusCode, code: &str, msg: impl Into<String>) -> Response {
    write_json(
        status,
        &json!({
            "code": code,
            "error": msg.into(),
        }),
    )
}

pub fn write_operation_error(target_kind: &str, err: &WorkspaceError) -> Option<Response> {
    match err {
        WorkspaceError::OpSecurityFence {
            op_id,
            result_version,
            reason,
            ..
        } => {
            let mut map = serde_json::Map::new();
            map.insert(
                "code".to_string(),
                JsonValue::String("security_fence_blocked".to_string()),
            );
            map.insert("reason".to_string(), JsonValue::String(reason.clone()));
            map.insert("opId".to_string(), JsonValue::String(op_id.clone()));
            map.insert("error".to_string(), JsonValue::String(err.to_string()));
            if !result_version.is_empty() {
                map.insert(
                    "resultVersion".to_string(),
                    JsonValue::String(result_version.clone()),
                );
            }
            return Some(write_json(StatusCode::CONFLICT, &JsonValue::Object(map)));
        }
        WorkspaceError::OpUnknown { op_id, status } => {
            return Some(write_json(
                StatusCode::CONFLICT,
                &json!({
                    "code": "operation_unknown",
                    "opId": op_id,
                    "operation": status,
                    "error": err.to_string(),
                }),
            ));
        }
        WorkspaceError::OpSucceededMissingResult { op_id, status } => {
            return Some(write_json(
                StatusCode::CONFLICT,
                &json!({
                    "code": "operation_result_missing",
                    "opId": op_id,
                    "operation": status,
                    "error": err.to_string(),
                }),
            ));
        }
        WorkspaceError::OpFailedReplay { op_id, status } => {
            return Some(write_json(
                StatusCode::CONFLICT,
                &json!({
                    "code": "operation_failed",
                    "opId": op_id,
                    "operation": status,
                    "error": err.to_string(),
                }),
            ));
        }
        WorkspaceError::OpAmbiguous {
            op_id,
            operation,
            write_receipt,
        } => {
            let mut pub_rec = write_receipt.clone();
            pub_rec.request_digest = public_request_digest(&pub_rec.request_digest).to_string();
            return Some(write_json(
                StatusCode::CONFLICT,
                &json!({
                    "code": "op_ambiguous",
                    "opId": op_id,
                    "operation": operation,
                    "writeReceipt": pub_rec,
                    "error": err.to_string(),
                }),
            ));
        }
        _ => {}
    }

    if err.is_op_digest_mismatch() {
        return Some(write_json(
            StatusCode::CONFLICT,
            &json!({
                "code": "op_conflict",
                "error": "opId was already used with a different request payload or digest",
            }),
        ));
    }

    if err.is_target_operation_in_progress() {
        let (code, msg) = match target_kind {
            TARGET_VIEW_BUILD => (
                "view_operation_in_progress",
                "Another view build operation is already running on this view",
            ),
            TARGET_SOURCE_CONSOLIDATE => (
                "source_operation_in_progress",
                "Another consolidation operation is already running on this source",
            ),
            _ => (
                "operation_in_progress",
                "Another operation is already running on this target",
            ),
        };
        return Some(write_json(
            StatusCode::CONFLICT,
            &json!({
                "code": code,
                "error": msg,
            }),
        ));
    }

    if err.is_step_aborted() {
        return Some(write_json(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({
                "code": "operation_interrupted",
                "error": err.to_string(),
            }),
        ));
    }

    None
}

pub fn source_error(action: &str, err: &WorkspaceError) -> Response {
    let target_kind = if action == "consolidate" {
        TARGET_SOURCE_CONSOLIDATE
    } else {
        TARGET_SOURCE_SEARCH
    };
    if let Some(resp) = write_operation_error(target_kind, err) {
        return resp;
    }
    if err.is_stream_prefix_mismatch() {
        return write_json(
            StatusCode::CONFLICT,
            &json!({
                "code": "stream_prefix_mismatch",
                "syncRequired": true,
                "error": err.to_string(),
            }),
        );
    }
    let (status, code, message) = if err.is_source_invalid() {
        (
            StatusCode::BAD_REQUEST,
            "invalid_source",
            "Invalid source request".to_string(),
        )
    } else if err.is_no_model_configured() {
        (
            StatusCode::BAD_REQUEST,
            "model_not_configured",
            err.to_string(),
        )
    } else if err.is_source_not_found() {
        (
            StatusCode::NOT_FOUND,
            "source_not_found",
            "Source or document not found".to_string(),
        )
    } else if err.is_stream_offset_mismatch() {
        (
            StatusCode::CONFLICT,
            "stream_offset_mismatch",
            err.to_string(),
        )
    } else if err.is_source_conflict() {
        (
            StatusCode::CONFLICT,
            "source_conflict",
            "Source or document changed; reload before saving".to_string(),
        )
    } else if err.is_budget_cap() {
        (
            StatusCode::TOO_MANY_REQUESTS,
            "budget_exceeded",
            err.to_string(),
        )
    } else if err.is_retryable() || err.is_model_unavailable() {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            "source_unavailable",
            "Source request canceled or service unavailable".to_string(),
        )
    } else {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "source_unavailable",
            "Source request failed".to_string(),
        )
    };
    write_json(
        status,
        &json!({
            "code": code,
            "error": message,
        }),
    )
}

pub fn view_error(err: &WorkspaceError) -> Response {
    if let Some(resp) = write_operation_error(TARGET_VIEW_BUILD, err) {
        return resp;
    }
    if let WorkspaceError::View(ViewError::Stale { reason, .. }) = err {
        if !reason.is_empty() {
            return write_json(
                StatusCode::CONFLICT,
                &json!({
                    "code": "view_stale",
                    "reason": reason,
                    "error": err.to_string(),
                }),
            );
        }
        return write_json(
            StatusCode::CONFLICT,
            &json!({
                "code": "view_stale",
                "error": err.to_string(),
            }),
        );
    }

    let (status, code, message) = if err.is_no_model_configured() {
        (
            StatusCode::BAD_REQUEST,
            "model_not_configured",
            err.to_string(),
        )
    } else if matches!(err, WorkspaceError::View(ViewError::InvalidCursor)) {
        (StatusCode::BAD_REQUEST, "invalid_cursor", err.to_string())
    } else if matches!(err, WorkspaceError::View(ViewError::Invalid)) {
        (StatusCode::BAD_REQUEST, "invalid_view", err.to_string())
    } else if matches!(err, WorkspaceError::View(ViewError::NotFound)) {
        (StatusCode::NOT_FOUND, "view_not_found", err.to_string())
    } else if err.is_view_version_not_found() {
        (
            StatusCode::NOT_FOUND,
            "view_version_not_found",
            err.to_string(),
        )
    } else if err.is_source_not_found() {
        (
            StatusCode::NOT_FOUND,
            "source_not_found",
            err.to_string(),
        )
    } else if matches!(err, WorkspaceError::View(ViewError::Unbuilt)) {
        (StatusCode::CONFLICT, "view_unbuilt", err.to_string())
    } else if err.is_source_conflict() || matches!(err, WorkspaceError::View(ViewError::Conflict)) {
        (StatusCode::CONFLICT, "view_conflict", err.to_string())
    } else if err.is_budget_cap() {
        (
            StatusCode::TOO_MANY_REQUESTS,
            "budget_exceeded",
            err.to_string(),
        )
    } else if err.is_retryable() || err.is_model_unavailable() {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            "view_unavailable",
            "View request canceled or service unavailable".to_string(),
        )
    } else {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "view_unavailable",
            "View request failed".to_string(),
        )
    };
    write_json(
        status,
        &json!({
            "error": message,
            "code": code,
        }),
    )
}
