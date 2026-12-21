use thiserror::Error;

pub const ERR_VIEW_STALE_DEFAULT_MSG: &str =
    "View sources changed; reopen the root before expanding";

#[derive(Debug, Error)]
pub enum ViewError {
    #[error("invalid View request")]
    Invalid,

    #[error("View or item not found in this scope")]
    NotFound,

    #[error("View state changed; reload before updating")]
    Conflict,

    #[error("{}", if message.is_empty() { ERR_VIEW_STALE_DEFAULT_MSG } else { message.as_str() })]
    Stale { reason: String, message: String },

    #[error("View definition exists but has not been built")]
    Unbuilt,

    #[error("invalid cursor; expected b1:<nonNegativeByteOffset>")]
    InvalidCursor,

    #[error("View store is read-only")]
    ReadOnly,

    #[error(transparent)]
    Store(#[from] horizon_store::StoreError),

    #[error(transparent)]
    Sqlite(#[from] rusqlite::Error),

    #[error(transparent)]
    Json(#[from] serde_json::Error),

    #[error("{0}")]
    Other(String),
}

impl ViewError {
    pub fn stale(reason: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Stale {
            reason: reason.into(),
            message: message.into(),
        }
    }

    pub fn is_invalid(&self) -> bool {
        matches!(self, Self::Invalid)
    }

    pub fn is_not_found(&self) -> bool {
        matches!(self, Self::NotFound)
    }

    pub fn is_conflict(&self) -> bool {
        matches!(self, Self::Conflict)
    }

    pub fn is_stale(&self) -> bool {
        matches!(self, Self::Stale { .. })
    }

    pub fn stale_reason(&self) -> Option<&str> {
        match self {
            Self::Stale { reason, .. } => Some(reason.as_str()),
            _ => None,
        }
    }

    pub fn is_unbuilt(&self) -> bool {
        matches!(self, Self::Unbuilt)
    }

    pub fn is_invalid_cursor(&self) -> bool {
        matches!(self, Self::InvalidCursor)
    }
}

pub type ViewResult<T> = std::result::Result<T, ViewError>;
pub type Result<T> = ViewResult<T>;
