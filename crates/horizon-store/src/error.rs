use thiserror::Error;

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("Record revision changed; refresh before saving")]
    Conflict,

    #[error("the database changed while it was read without its write-ahead log; read it again")]
    Changed,

    #[error("document id already exists; append a new document for a correction")]
    DocumentExists,

    #[error("legacy 3-DB tenant store requires offline migration; run 'mnemon-horizon storage migrate': {0}")]
    LegacySplitStore(String),

    #[error("{0}")]
    SourceInvalid(String),

    #[error("source or document not found")]
    SourceNotFound,

    #[error("source or document changed; reload before saving")]
    SourceConflict,

    #[error("stream byte offset does not match committed watermark{0}")]
    StreamOffsetMismatch(String),

    #[error("stream prefix digest changed; sync required{0}")]
    StreamPrefixMismatch(String),

    #[error("operation not found")]
    OpNotFound,

    #[error("operation request digest mismatch")]
    OpDigestMismatch,

    #[error("operation entered unknown billing state")]
    OpUnknown,

    #[error("another operation is already running on target")]
    TargetOperationInProgress,

    #[error("link backfill state changed concurrently")]
    BackfillConcurrentConflict,

    #[error("view version not found")]
    ViewVersionNotFound,

    #[error("view publication generation already exists with different content: {0}")]
    ViewVersionConflict(String),

    #[error("view_versions migration conflict: {0}")]
    ViewVersionMigrationConflict(String),

    #[error("Unknown record revision")]
    UnknownRevision,

    #[error("{0}")]
    ReadOnly(String),

    #[error(transparent)]
    Sqlite(#[from] rusqlite::Error),

    #[error(transparent)]
    Json(#[from] serde_json::Error),

    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[error("{0}")]
    Other(String),
}

impl StoreError {
    pub fn source_invalid() -> Self {
        Self::SourceInvalid("invalid source request".to_string())
    }

    pub fn source_invalid_msg(msg: impl Into<String>) -> Self {
        Self::SourceInvalid(msg.into())
    }

    pub fn other(msg: impl Into<String>) -> Self {
        Self::Other(msg.into())
    }

    pub fn is_conflict(&self) -> bool {
        matches!(self, Self::Conflict)
    }

    pub fn is_changed(&self) -> bool {
        matches!(self, Self::Changed)
    }

    pub fn is_document_exists(&self) -> bool {
        matches!(self, Self::DocumentExists)
    }

    pub fn is_legacy_split_store(&self) -> bool {
        matches!(self, Self::LegacySplitStore(_))
    }

    pub fn is_source_invalid(&self) -> bool {
        matches!(self, Self::SourceInvalid(_))
    }

    pub fn is_source_not_found(&self) -> bool {
        matches!(self, Self::SourceNotFound)
    }

    pub fn is_source_conflict(&self) -> bool {
        matches!(self, Self::SourceConflict)
    }

    pub fn is_stream_offset_mismatch(&self) -> bool {
        matches!(self, Self::StreamOffsetMismatch(_))
    }

    pub fn is_stream_prefix_mismatch(&self) -> bool {
        matches!(self, Self::StreamPrefixMismatch(_))
    }

    pub fn is_op_not_found(&self) -> bool {
        matches!(self, Self::OpNotFound)
    }

    pub fn is_op_digest_mismatch(&self) -> bool {
        matches!(self, Self::OpDigestMismatch)
    }

    pub fn is_op_unknown(&self) -> bool {
        matches!(self, Self::OpUnknown)
    }

    pub fn is_target_operation_in_progress(&self) -> bool {
        matches!(self, Self::TargetOperationInProgress)
    }

    pub fn is_backfill_concurrent_conflict(&self) -> bool {
        matches!(self, Self::BackfillConcurrentConflict)
    }

    pub fn is_view_version_not_found(&self) -> bool {
        matches!(self, Self::ViewVersionNotFound)
    }

    pub fn is_view_version_conflict(&self) -> bool {
        matches!(self, Self::ViewVersionConflict(_))
    }

    pub fn is_view_version_migration_conflict(&self) -> bool {
        matches!(self, Self::ViewVersionMigrationConflict(_))
    }
}

pub type StoreResult<T> = std::result::Result<T, StoreError>;
pub type Result<T> = StoreResult<T>;
