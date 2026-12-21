use std::fmt;

pub const FLAG_CANCELED: u32 = 1 << 0;
pub const FLAG_DEADLINE_EXCEEDED: u32 = 1 << 1;
pub const FLAG_BUDGET_CAP: u32 = 1 << 2;
pub const FLAG_BACKGROUND_RESERVE: u32 = 1 << 3;
pub const FLAG_MODEL_UNAVAILABLE: u32 = 1 << 4;
pub const FLAG_BREAKER_OPEN: u32 = 1 << 5;
pub const FLAG_BULKHEAD_FULL: u32 = 1 << 6;
pub const FLAG_ATTEMPT_TIMEOUT: u32 = 1 << 7;
pub const FLAG_PROVIDER_CLOSED: u32 = 1 << 8;
pub const FLAG_NO_CREDENTIAL: u32 = 1 << 9;
pub const FLAG_BODY_IDLE: u32 = 1 << 10;
pub const FLAG_REQUEST_TOO_LARGE: u32 = 1 << 11;
pub const FLAG_STEP_ABORTED: u32 = 1 << 12;
pub const FLAG_KEY_REJECTED: u32 = 1 << 13;
pub const FLAG_KEY_CHECK_UNAVAILABLE: u32 = 1 << 14;
pub const FLAG_INVALID_METERING: u32 = 1 << 15;
pub const FLAG_PROMPT_ERROR: u32 = 1 << 16;

/// Rich error type preserving Go's multi-cause `errors.Is` semantics across
/// budget caps, circuit breaker / bulkhead / timeout resilience, cancellation,
/// key checks, and HTTP status codes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmError {
    pub flags: u32,
    pub message: String,
    pub status: Option<u16>,
    pub retry_after_ms: Option<u64>,
    pub prompt_id: Option<String>,
    pub prompt_reason: Option<String>,
    pub key_check_via: Option<String>,
}

impl LlmError {
    pub fn new(flags: u32, message: impl Into<String>) -> Self {
        Self {
            flags,
            message: message.into(),
            status: None,
            retry_after_ms: None,
            prompt_id: None,
            prompt_reason: None,
            key_check_via: None,
        }
    }

    pub fn plain(message: impl Into<String>) -> Self {
        Self::new(0, message)
    }

    pub fn canceled() -> Self {
        Self::new(FLAG_CANCELED, "context canceled")
    }

    pub fn deadline_exceeded() -> Self {
        Self::new(FLAG_DEADLINE_EXCEEDED, "context deadline exceeded")
    }

    pub fn budget_cap() -> Self {
        Self::new(
            FLAG_BUDGET_CAP,
            "model spending cap reached, including unresolved reservations",
        )
    }

    pub fn background_reserve() -> Self {
        Self::new(
            FLAG_BUDGET_CAP | FLAG_BACKGROUND_RESERVE,
            "model spending cap reached, including unresolved reservations: kept for searches",
        )
    }

    pub fn invalid_metering() -> Self {
        Self::new(FLAG_INVALID_METERING, "invalid model metering")
    }

    pub fn model_unavailable(detail: impl Into<String>) -> Self {
        let d = detail.into();
        if d.is_empty() {
            Self::new(FLAG_MODEL_UNAVAILABLE, "model unavailable")
        } else {
            Self::new(FLAG_MODEL_UNAVAILABLE, format!("model unavailable: {d}"))
        }
    }

    pub fn breaker_open() -> Self {
        Self::new(
            FLAG_MODEL_UNAVAILABLE | FLAG_BREAKER_OPEN,
            "model unavailable: circuit breaker open",
        )
    }

    pub fn bulkhead_full() -> Self {
        Self::new(
            FLAG_MODEL_UNAVAILABLE | FLAG_BULKHEAD_FULL,
            "model unavailable: too many calls in flight",
        )
    }

    pub fn attempt_timeout() -> Self {
        Self::new(
            FLAG_MODEL_UNAVAILABLE | FLAG_ATTEMPT_TIMEOUT,
            "model unavailable: attempt timed out",
        )
    }

    pub fn body_idle(idle_desc: &str) -> Self {
        Self::new(
            FLAG_MODEL_UNAVAILABLE | FLAG_ATTEMPT_TIMEOUT | FLAG_BODY_IDLE,
            format!("model unavailable: attempt timed out: the reply stopped sending for {idle_desc}"),
        )
    }

    pub fn provider_closed() -> Self {
        Self::new(
            FLAG_MODEL_UNAVAILABLE | FLAG_PROVIDER_CLOSED,
            "model unavailable: provider closed",
        )
    }

    pub fn no_credential() -> Self {
        Self::new(
            FLAG_MODEL_UNAVAILABLE | FLAG_NO_CREDENTIAL,
            "model unavailable: model credential is unavailable",
        )
    }

    pub fn request_too_large(detail: impl Into<String>) -> Self {
        let d = detail.into();
        if d.is_empty() {
            Self::new(FLAG_REQUEST_TOO_LARGE, "request too large")
        } else {
            Self::new(FLAG_REQUEST_TOO_LARGE, format!("request too large: {d}"))
        }
    }

    pub fn step_aborted() -> Self {
        Self::new(FLAG_STEP_ABORTED, "operation step aborted before receipt")
    }

    pub fn key_rejected(detail: impl Into<String>) -> Self {
        let d = detail.into();
        if d.is_empty() {
            Self::new(FLAG_KEY_REJECTED, "the provider rejected the key")
        } else {
            Self::new(
                FLAG_KEY_REJECTED,
                format!("the provider rejected the key: {d}"),
            )
        }
    }

    pub fn key_check_unavailable(detail: impl Into<String>) -> Self {
        let d = detail.into();
        if d.is_empty() {
            Self::new(FLAG_KEY_CHECK_UNAVAILABLE, "the key could not be checked")
        } else {
            Self::new(
                FLAG_KEY_CHECK_UNAVAILABLE,
                format!("the key could not be checked: {d}"),
            )
        }
    }

    pub fn status_error(code: u16, retry_after_ms: u64, unavailable: bool) -> Self {
        let flags = if unavailable {
            FLAG_MODEL_UNAVAILABLE
        } else {
            0
        };
        let message = if unavailable {
            format!("model unavailable: model HTTP {code}")
        } else {
            format!("model HTTP {code}")
        };
        Self {
            flags,
            message,
            status: Some(code),
            retry_after_ms: Some(retry_after_ms),
            prompt_id: None,
            prompt_reason: None,
            key_check_via: None,
        }
    }

    pub fn with_key_check(mut self, via: impl Into<String>, status: u16) -> Self {
        self.key_check_via = Some(via.into());
        self.status = Some(status);
        self
    }

    pub fn key_check(&self) -> Option<crate::keys::KeyCheck> {
        let via = self.key_check_via.as_ref()?.clone();
        Some(crate::keys::KeyCheck {
            via,
            status: self.status.unwrap_or(0),
        })
    }

    pub fn wrap(&self, message: impl Into<String>) -> Self {
        let mut out = self.clone();
        out.message = message.into();
        out
    }

    pub fn wrap_with(&self, other: &LlmError, message: impl Into<String>) -> Self {
        let mut out = self.clone();
        out.flags |= other.flags;
        out.message = message.into();
        out
    }

    pub fn has_flag(&self, flag: u32) -> bool {
        (self.flags & flag) != 0
    }

    pub fn is_canceled(&self) -> bool {
        self.has_flag(FLAG_CANCELED)
    }

    pub fn is_deadline_exceeded(&self) -> bool {
        self.has_flag(FLAG_DEADLINE_EXCEEDED)
    }

    pub fn is_budget_cap(&self) -> bool {
        self.has_flag(FLAG_BUDGET_CAP)
    }

    pub fn is_background_reserve(&self) -> bool {
        self.has_flag(FLAG_BACKGROUND_RESERVE)
    }

    pub fn is_model_unavailable(&self) -> bool {
        self.has_flag(FLAG_MODEL_UNAVAILABLE)
    }

    pub fn is_breaker_open(&self) -> bool {
        self.has_flag(FLAG_BREAKER_OPEN)
    }

    pub fn is_bulkhead_full(&self) -> bool {
        self.has_flag(FLAG_BULKHEAD_FULL)
    }

    pub fn is_attempt_timeout(&self) -> bool {
        self.has_flag(FLAG_ATTEMPT_TIMEOUT)
    }

    pub fn is_provider_closed(&self) -> bool {
        self.has_flag(FLAG_PROVIDER_CLOSED)
    }

    pub fn is_no_credential(&self) -> bool {
        self.has_flag(FLAG_NO_CREDENTIAL)
    }

    pub fn is_body_idle(&self) -> bool {
        self.has_flag(FLAG_BODY_IDLE)
    }

    pub fn is_request_too_large(&self) -> bool {
        self.has_flag(FLAG_REQUEST_TOO_LARGE)
    }

    pub fn is_step_aborted(&self) -> bool {
        self.has_flag(FLAG_STEP_ABORTED)
    }

    pub fn is_key_rejected(&self) -> bool {
        self.has_flag(FLAG_KEY_REJECTED)
    }

    pub fn is_key_check_unavailable(&self) -> bool {
        self.has_flag(FLAG_KEY_CHECK_UNAVAILABLE)
    }

    pub fn is_invalid_metering(&self) -> bool {
        self.has_flag(FLAG_INVALID_METERING)
    }
}

impl fmt::Display for LlmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for LlmError {}

impl From<rusqlite::Error> for LlmError {
    fn from(err: rusqlite::Error) -> Self {
        LlmError::plain(err.to_string())
    }
}

impl From<std::io::Error> for LlmError {
    fn from(err: std::io::Error) -> Self {
        LlmError::plain(err.to_string())
    }
}

impl From<serde_json::Error> for LlmError {
    fn from(err: serde_json::Error) -> Self {
        LlmError::plain(err.to_string())
    }
}
