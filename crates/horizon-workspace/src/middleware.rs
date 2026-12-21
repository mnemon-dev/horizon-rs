use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::logs::LogAttrs;
use crate::scheduler::short_key;
use crate::tokens::random_bytes;

pub const REQUEST_ID_HEADER: &str = "X-Request-Id";
pub const MAX_REQUEST_ID_LENGTH: usize = 128;
pub const ADMISSION_WAIT: Duration = Duration::from_secs(30);
pub const SHED_RETRY_AFTER: &str = "5";

pub fn usable_request_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_REQUEST_ID_LENGTH
        && id.bytes().all(|b| (0x21..=0x7e).contains(&b))
}

pub fn new_request_id() -> String {
    hex::encode(random_bytes::<16>())
}

#[derive(Clone)]
pub struct RequestInfo {
    pub request_id: String,
    user_prefix: Arc<Mutex<String>>,
    roles: Arc<Mutex<String>>,
    no_evidence: Arc<AtomicBool>,
}

impl RequestInfo {
    pub fn new(incoming_header: Option<&str>) -> Self {
        let request_id = match incoming_header {
            Some(id) if usable_request_id(id) => id.to_string(),
            _ => new_request_id(),
        };
        Self {
            request_id,
            user_prefix: Arc::new(Mutex::new(String::new())),
            roles: Arc::new(Mutex::new(String::new())),
            no_evidence: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn name_user(&self, key: &str) {
        *self.user_prefix.lock() = short_key(key).to_string();
    }

    pub fn name_roles(&self, by_role: &BTreeMap<String, usize>) {
        if by_role.is_empty() {
            return;
        }
        let parts: Vec<String> = by_role
            .iter()
            .map(|(role, count)| format!("{role}={count}"))
            .collect();
        *self.roles.lock() = parts.join(",");
    }

    pub fn name_no_evidence(&self) {
        self.no_evidence.store(true, Ordering::Relaxed);
    }

    pub fn to_log_attrs(&self, status: i32, ms: i64) -> LogAttrs {
        LogAttrs {
            user: self.user_prefix.lock().clone(),
            request_id: self.request_id.clone(),
            roles: self.roles.lock().clone(),
            evidence: if self.no_evidence.load(Ordering::Relaxed) {
                "none".to_string()
            } else {
                String::new()
            },
            status,
            ms,
        }
    }
}

#[derive(Clone)]
pub struct Gate {
    pub limit: usize,
    sem: Arc<Semaphore>,
}

pub enum GateError {
    Canceled,
    Timeout,
}

impl Gate {
    pub fn new(limit: usize) -> Option<Self> {
        if limit == 0 {
            None
        } else {
            Some(Self {
                limit,
                sem: Arc::new(Semaphore::new(limit)),
            })
        }
    }

    pub fn try_acquire_owned(&self) -> Result<OwnedSemaphorePermit, tokio::sync::TryAcquireError> {
        Arc::clone(&self.sem).try_acquire_owned()
    }

    pub async fn acquire(
        &self,
        admit_wait: Duration,
        cancelled: &crate::scheduler::tokio_util_cancel::CancelToken,
    ) -> Result<OwnedSemaphorePermit, GateError> {
        if cancelled.is_cancelled() {
            return Err(GateError::Canceled);
        }
        let fut = Arc::clone(&self.sem).acquire_owned();
        tokio::select! {
            res = fut => res.map_err(|_| GateError::Canceled),
            _ = cancelled.cancelled() => Err(GateError::Canceled),
            _ = tokio::time::sleep(admit_wait) => Err(GateError::Timeout),
        }
    }
}
