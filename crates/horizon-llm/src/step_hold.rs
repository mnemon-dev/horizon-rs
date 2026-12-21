use crate::budget::{currency_for_kind, reservation_for_kind};
use parking_lot::Mutex;

#[derive(Debug, Default)]
struct StepHoldInner {
    kind: String,
    hold_id: String,
    hold_ids: Vec<String>,
    reserved: f64,
    currency: String,
    claimed: bool,
    current_reserved: f64,
    current_handled: bool,
    current_released: bool,
    settled_attempts: usize,
    settled_cost: f64,
    unknown: bool,
}

/// StepHold binds a pre-reserved Budget attempt ID to an external step so that
/// Provider's first HTTP attempt adopts the step's durable reservation rather
/// than double-reserving against the account cap.
#[derive(Debug)]
pub struct StepHold {
    inner: Mutex<StepHoldInner>,
}

impl StepHold {
    pub fn new(
        kind: impl Into<String>,
        hold_id: impl Into<String>,
        reserved: f64,
        currency: impl Into<String>,
    ) -> Self {
        let hold_id = hold_id.into();
        let hold_ids = if hold_id.is_empty() {
            Vec::new()
        } else {
            vec![hold_id.clone()]
        };
        Self {
            inner: Mutex::new(StepHoldInner {
                kind: kind.into(),
                hold_id,
                hold_ids,
                reserved,
                currency: currency.into(),
                claimed: false,
                current_reserved: reserved,
                current_handled: false,
                current_released: false,
                settled_attempts: 0,
                settled_cost: 0.0,
                unknown: false,
            }),
        }
    }

    pub fn local_or_empty(kind: impl Into<String>) -> Self {
        Self::new(kind, "", 0.0, "")
    }

    pub fn kind(&self) -> String {
        self.inner.lock().kind.clone()
    }

    pub fn hold_id(&self) -> String {
        self.inner.lock().hold_id.clone()
    }

    pub fn currency(&self) -> String {
        self.inner.lock().currency.clone()
    }

    pub fn reserved(&self) -> f64 {
        self.inner.lock().reserved
    }

    pub(crate) fn claim(&self, kind: &str) -> Option<String> {
        let mut g = self.inner.lock();
        if g.kind != kind || g.claimed {
            return None;
        }
        g.claimed = true;
        Some(g.hold_id.clone())
    }

    pub(crate) fn rebind(&self, kind: &str, hold_id: &str, reserved: f64) {
        let mut g = self.inner.lock();
        if g.kind != kind {
            return;
        }
        g.claimed = true;
        g.hold_id = hold_id.to_string();
        if !hold_id.is_empty() {
            g.hold_ids.push(hold_id.to_string());
        }
        g.current_reserved = reserved;
        g.reserved += reserved;
        g.current_handled = false;
        g.current_released = false;
    }

    pub(crate) fn record_settled(&self, cost: f64) {
        let mut g = self.inner.lock();
        g.current_handled = true;
        g.current_released = false;
        g.settled_attempts += 1;
        g.settled_cost += cost;
    }

    pub(crate) fn record_released(&self) {
        let mut g = self.inner.lock();
        g.current_handled = true;
        g.current_released = true;
    }

    pub(crate) fn record_unknown(&self, cost: f64) {
        let mut g = self.inner.lock();
        g.current_handled = true;
        g.current_released = false;
        g.unknown = true;
        g.settled_cost += cost;
    }

    pub fn current_reserved(&self) -> f64 {
        let g = self.inner.lock();
        if g.current_reserved > 0.0 {
            g.current_reserved
        } else {
            g.reserved
        }
    }

    pub fn total_reserved(&self) -> f64 {
        self.inner.lock().reserved
    }

    pub fn ledger_hold_id(&self) -> String {
        let g = self.inner.lock();
        if !g.hold_ids.is_empty() {
            g.hold_ids.join(",")
        } else {
            g.hold_id.clone()
        }
    }

    pub fn resolution(&self) -> (bool, bool, bool, f64) {
        let g = self.inner.lock();
        let handled = g.current_handled || g.settled_attempts > 0 || g.unknown;
        let released = g.current_released && g.settled_attempts == 0 && !g.unknown;
        (handled, released, g.unknown, g.settled_cost)
    }

    pub fn provider_resolution(&self) -> (bool, bool, f64) {
        let (handled, released, _, settled_cost) = self.resolution();
        (handled, released, settled_cost)
    }

    pub(crate) fn current_attempt_handled(&self) -> (bool, f64, f64, String, String, String) {
        let g = self.inner.lock();
        let cur_reserved = if g.current_reserved > 0.0 {
            g.current_reserved
        } else {
            g.reserved
        };
        (
            g.current_handled,
            g.settled_cost,
            cur_reserved,
            g.hold_id.clone(),
            g.kind.clone(),
            g.currency.clone(),
        )
    }
}

/// FlatReservation returns the flat peak reservation for `kind` (`(0.0, "")` for local/unknown).
pub fn flat_reservation(kind: &str) -> (f64, &'static str) {
    (
        reservation_for_kind(kind).unwrap_or(0.0),
        currency_for_kind(kind).unwrap_or(""),
    )
}
