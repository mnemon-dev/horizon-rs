use crate::errors::LlmError;
use crate::step_hold::StepHold;
use parking_lot::Mutex;
use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Notify;

/// CallClass identifies whose model call it is, selecting resilience policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum CallClass {
    /// Interactive calls read for a Search: its planner and its judge.
    #[default]
    Interactive = 0,
    /// Flush calls fold what a Search finds pending before it reads.
    Flush = 1,
    /// Background calls are consolidation jobs that no request waits for.
    Background = 2,
}

impl CallClass {
    pub fn as_str(self) -> &'static str {
        match self {
            CallClass::Interactive => "interactive",
            CallClass::Flush => "flush",
            CallClass::Background => "background",
        }
    }

    pub fn index(self) -> usize {
        self as usize
    }
}

impl fmt::Display for CallClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

struct CancelState {
    cause: Mutex<Option<LlmError>>,
    children: Mutex<Vec<WeakCancelNode>>,
    notify: Notify,
}

type WeakCancelNode = std::sync::Weak<CancelState>;

impl CancelState {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            cause: Mutex::new(None),
            children: Mutex::new(Vec::new()),
            notify: Notify::new(),
        })
    }

    fn cancel_with(&self, cause: LlmError) {
        let children = {
            let mut guard = self.cause.lock();
            if guard.is_some() {
                return;
            }
            *guard = Some(cause.clone());
            self.notify.notify_waiters();
            std::mem::take(&mut *self.children.lock())
        };
        for weak in children {
            if let Some(child) = weak.upgrade() {
                child.cancel_with(cause.clone());
            }
        }
    }
}

/// Handle capable of cancelling a `CallContext` with an explicit cause.
#[derive(Clone)]
pub struct CancelHandle {
    state: Arc<CancelState>,
}

impl CancelHandle {
    pub fn cancel(&self) {
        self.state.cancel_with(LlmError::canceled());
    }

    pub fn cancel_with_cause(&self, cause: LlmError) {
        self.state.cancel_with(cause);
    }
}

/// Go `context.Context` equivalent carrying cancellation/cause, deadline,
/// `CallClass`, `StepHold`, and arbitrary typed context values.
#[derive(Clone)]
pub struct CallContext {
    cancel_state: Option<Arc<CancelState>>,
    deadline: Option<Instant>,
    call_class: CallClass,
    step_hold: Option<Arc<StepHold>>,
    values: Arc<HashMap<TypeId, Arc<dyn Any + Send + Sync>>>,
}

impl Default for CallContext {
    fn default() -> Self {
        Self::background()
    }
}

impl fmt::Debug for CallContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CallContext")
            .field("call_class", &self.call_class)
            .field("deadline", &self.deadline)
            .field("has_step_hold", &self.step_hold.is_some())
            .field("is_cancelled", &self.is_cancelled())
            .finish()
    }
}

impl CallContext {
    pub fn background() -> Self {
        Self {
            cancel_state: None,
            deadline: None,
            call_class: CallClass::Interactive,
            step_hold: None,
            values: Arc::new(HashMap::new()),
        }
    }

    pub fn with_cancel(&self) -> (Self, CancelHandle) {
        let child = CancelState::new();
        if let Some(parent) = &self.cancel_state {
            let existing = parent.cause.lock().clone();
            if let Some(cause) = existing {
                child.cancel_with(cause);
            } else {
                parent.children.lock().push(Arc::downgrade(&child));
                // Re-check in case parent cancelled concurrently
                if let Some(cause) = parent.cause.lock().clone() {
                    child.cancel_with(cause);
                }
            }
        }
        let mut next = self.clone();
        next.cancel_state = Some(Arc::clone(&child));
        (next, CancelHandle { state: child })
    }

    pub fn with_deadline(&self, deadline: Instant) -> (Self, CancelHandle) {
        let effective = match self.deadline {
            Some(existing) if existing < deadline => existing,
            _ => deadline,
        };
        let (mut next, handle) = self.with_cancel();
        next.deadline = Some(effective);
        (next, handle)
    }

    pub fn with_timeout(&self, duration: Duration) -> (Self, CancelHandle) {
        let deadline = Instant::now()
            .checked_add(duration)
            .unwrap_or_else(|| Instant::now() + Duration::from_secs(86400 * 365));
        self.with_deadline(deadline)
    }

    /// Detaches cancellation and deadline while retaining values, `CallClass`, and `StepHold`,
    /// matching Go's `context.WithoutCancel(ctx)`.
    pub fn without_cancel(&self) -> Self {
        let mut next = self.clone();
        next.cancel_state = None;
        next.deadline = None;
        next
    }

    pub fn with_call_class(&self, class: CallClass) -> Self {
        let mut next = self.clone();
        next.call_class = class;
        next
    }

    /// Marks consolidation model calls `Background`, unless already `Flush`.
    pub fn consolidation_calls(&self) -> Self {
        if self.call_class == CallClass::Flush {
            self.clone()
        } else {
            self.with_call_class(CallClass::Background)
        }
    }

    pub fn call_class(&self) -> CallClass {
        self.call_class
    }

    pub fn with_step_hold(&self, hold: Option<Arc<StepHold>>) -> Self {
        match hold {
            Some(h) => {
                let mut next = self.clone();
                next.step_hold = Some(h);
                next
            }
            None => self.clone(),
        }
    }

    pub fn step_hold(&self) -> Option<Arc<StepHold>> {
        self.step_hold.clone()
    }

    pub fn with_value<T: Any + Send + Sync>(&self, value: Arc<T>) -> Self {
        let mut next = self.clone();
        let mut map = (*self.values).clone();
        map.insert(TypeId::of::<T>(), value);
        next.values = Arc::new(map);
        next
    }

    pub fn get_value<T: Any + Send + Sync>(&self) -> Option<Arc<T>> {
        self.values
            .get(&TypeId::of::<T>())
            .and_then(|v| Arc::clone(v).downcast::<T>().ok())
    }

    pub fn deadline(&self) -> Option<Instant> {
        self.deadline
    }

    pub fn err(&self) -> Option<LlmError> {
        if let Some(state) = &self.cancel_state {
            if let Some(cause) = state.cause.lock().clone() {
                if cause.is_deadline_exceeded() {
                    return Some(LlmError::deadline_exceeded());
                }
                return Some(LlmError::canceled());
            }
        }
        if let Some(dl) = self.deadline {
            if Instant::now() >= dl {
                if let Some(state) = &self.cancel_state {
                    state.cancel_with(LlmError::deadline_exceeded());
                }
                return Some(LlmError::deadline_exceeded());
            }
        }
        None
    }

    pub fn cause(&self) -> Option<LlmError> {
        if let Some(state) = &self.cancel_state {
            if let Some(cause) = state.cause.lock().clone() {
                return Some(cause);
            }
        }
        if let Some(dl) = self.deadline {
            if Instant::now() >= dl {
                let err = LlmError::deadline_exceeded();
                if let Some(state) = &self.cancel_state {
                    state.cancel_with(err.clone());
                }
                return Some(err);
            }
        }
        None
    }

    pub fn is_cancelled(&self) -> bool {
        self.err().is_some()
    }

    pub async fn done(&self) -> LlmError {
        loop {
            let notified = self.cancel_state.as_ref().map(|s| s.notify.notified());
            if let Some(cause) = self.cause() {
                return cause;
            }
            match (notified, self.deadline) {
                (Some(fut), Some(dl)) => {
                    let now = Instant::now();
                    if now >= dl {
                        let err = LlmError::deadline_exceeded();
                        if let Some(s) = &self.cancel_state {
                            s.cancel_with(err.clone());
                        }
                        return err;
                    }
                    tokio::select! {
                        _ = fut => {}
                        _ = tokio::time::sleep(dl - now) => {
                            let err = LlmError::deadline_exceeded();
                            if let Some(s) = &self.cancel_state {
                                s.cancel_with(err.clone());
                            }
                            return err;
                        }
                    }
                }
                (Some(fut), None) => {
                    fut.await;
                }
                (None, Some(dl)) => {
                    let now = Instant::now();
                    if now < dl {
                        tokio::time::sleep(dl - now).await;
                    }
                    return LlmError::deadline_exceeded();
                }
                (None, None) => {
                    std::future::pending::<()>().await;
                }
            }
        }
    }
}

pub fn with_call_class(ctx: &CallContext, class: CallClass) -> CallContext {
    ctx.with_call_class(class)
}

pub fn consolidation_calls(ctx: &CallContext) -> CallContext {
    ctx.consolidation_calls()
}

pub fn with_step_hold(ctx: &CallContext, hold: Option<Arc<StepHold>>) -> CallContext {
    ctx.with_step_hold(hold)
}

pub fn step_hold_from(ctx: &CallContext) -> Option<Arc<StepHold>> {
    ctx.step_hold()
}
