use crate::budget::{reservation_for_kind, Budget};
use crate::context::{CallClass, CallContext, CancelHandle};
use crate::errors::LlmError;
use crate::models::{
    AttemptEvent, OUTCOME_BREAKER_OPEN, OUTCOME_BUDGET, OUTCOME_BULKHEAD_FULL, OUTCOME_FAILED,
    OUTCOME_INVALID, OUTCOME_OK, OUTCOME_REJECTED, OUTCOME_RETRYABLE, OUTCOME_THROTTLED,
};
use crate::provider::{
    is_loopback_host, parse_go_url, resolve_env_proxy, ModelConfig, Provider, ProxyCheckFn,
    TestTransportContext, TransportHookFn,
};
use crate::step_hold::StepHold;
use chrono::NaiveDateTime;
use horizon_safety::{recovered, sha256_hex_bytes, Usage};
use parking_lot::{Mutex, RwLock};
use reqwest::Url;
use std::any::Any;
use std::backtrace::Backtrace;
use std::collections::HashMap;
use std::future::Future;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::pin::Pin;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::task::{Context as TaskContext, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore};

pub const INTERACTIVE_CALLS: usize = 32;
pub const FLUSH_CALLS: usize = 8;
pub const BACKGROUND_CALLS: usize = 8;

pub const INTERACTIVE_ATTEMPTS: usize = 4;
pub const INTERACTIVE_COMPLETION_TIMEOUT: Duration = Duration::from_secs(45);
pub const INTERACTIVE_DECISION_TIMEOUT: Duration = Duration::from_secs(20);
pub const INTERACTIVE_BACKOFF: Duration = Duration::from_millis(500);
pub const INTERACTIVE_MAX_BACKOFF: Duration = Duration::from_secs(8);
pub const INTERACTIVE_MAX_RETRY_AFTER: Duration = Duration::from_secs(10);

pub const BACKGROUND_ATTEMPTS: usize = 3;
pub const BACKGROUND_BACKOFF: Duration = Duration::from_secs(2);
pub const BACKGROUND_MAX_BACKOFF: Duration = Duration::from_secs(60);
pub const BACKGROUND_MAX_RETRY_AFTER: Duration = Duration::from_secs(300);

pub const FLUSH_ATTEMPT_TIMEOUT: Duration = Duration::from_secs(180);
pub const BODY_IDLE_TIMEOUT: Duration = Duration::from_secs(150);

pub const THROTTLED_RETRIES: usize = 5;
pub const THROTTLE_FLOOR: Duration = Duration::from_secs(2);
pub const MAX_THROTTLE_WAIT: Duration = Duration::from_secs(30);
pub const THROTTLE_JITTER: f64 = 0.25;

pub const BACKGROUND_SHARE: f64 = 0.9;
pub const MAX_MODEL_ATTEMPTS: i64 = 10;
pub const MAX_REPLY_BYTES: usize = 8 << 20;

pub const BREAKER_CLOSED: &str = "closed";
pub const BREAKER_OPEN: &str = "open";
pub const BREAKER_HALF_OPEN: &str = "half-open";

const BREAKER_CONSECUTIVE: usize = 10;
const BREAKER_DELAY: Duration = Duration::from_secs(20);
const BREAKER_SUCCESSES: usize = 2;

const RETRY_WINDOW: usize = 60;
const RETRY_SHARE: f64 = 0.2;
const RETRY_FLOOR: usize = 5;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BreakerStatus {
    pub kind: String,
    pub state: String,
}

pub(crate) fn llm_runtime() -> &'static tokio::runtime::Runtime {
    static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .thread_name("horizon-llm-io")
            .enable_all()
            .build()
            .expect("failed to build horizon-llm tokio runtime")
    })
}

#[derive(Debug, Clone)]
pub(crate) struct ReplyParserSpec {
    pub kind: String,
    pub api: String,
    pub model: String,
    pub price_in: f64,
    pub price_out: f64,
}

pub(crate) trait MeteredReply: Clone + Default + Send + 'static {
    fn metered(&self) -> (Usage, bool);
}

#[derive(Clone)]
pub(crate) struct ClassPolicy {
    pub class: CallClass,
    pub attempt_timeout: Duration,
    pub body_idle: Duration,
    pub max_attempts: usize,
    pub backoff: Duration,
    pub max_backoff: Duration,
    pub max_retry_after: Duration,
    pub throttled_retries: usize,
    pub throttle_floor: Duration,
    pub max_throttle_wait: Duration,
    pub calls: Arc<Semaphore>,
    pub share: f64,
}

impl ClassPolicy {
    pub fn retry_delay(&self, retry: usize, retry_after: Duration, random: f64) -> Duration {
        let mut ceiling = self.max_backoff;
        if retry >= 1 {
            let shift = retry - 1;
            if shift < 16 {
                let scaled = self.backoff.saturating_mul(1u32 << shift);
                ceiling = self.max_backoff.min(scaled);
            }
        }
        let jittered = Duration::from_secs_f64(random * ceiling.as_secs_f64());
        jittered.max(retry_after.min(self.max_retry_after))
    }

    pub fn throttle_delay(&self, retry: usize, k: usize, random: f64) -> Duration {
        let shift = k.saturating_sub(1).min(16);
        let floor = self.throttle_floor.saturating_mul(1u32 << shift);
        let factor = 1.0 - THROTTLE_JITTER + THROTTLE_JITTER * random;
        let jittered = Duration::from_secs_f64(floor.as_secs_f64() * factor);
        self.retry_delay(retry, Duration::ZERO, random).max(jittered)
    }
}

pub(crate) fn check_resilience(config: &ModelConfig, hard: Duration) -> Result<(), LlmError> {
    let seconds = hard.as_secs() as i64;
    if config.attempt_timeout_seconds < 0 || config.attempt_timeout_seconds > seconds {
        return Err(LlmError::plain(format!(
            "attemptTimeoutSeconds must be 1–{seconds} (timeoutSeconds)"
        )));
    }
    if config.flush_attempt_timeout_seconds < 0 || config.flush_attempt_timeout_seconds > seconds {
        return Err(LlmError::plain(format!(
            "flushAttemptTimeoutSeconds must be 1–{seconds} (timeoutSeconds)"
        )));
    }
    if config.max_attempts < 0 || config.max_attempts > MAX_MODEL_ATTEMPTS {
        return Err(LlmError::plain(format!(
            "maxAttempts must be 1–{MAX_MODEL_ATTEMPTS}"
        )));
    }
    if config.test_endpoint.is_empty() {
        return Ok(());
    }
    let valid_test = (config.kind == "jev" || config.kind == "deepseek")
        && parse_go_url(&config.test_endpoint)
            .map(|u| {
                u.scheme == "http"
                    && !u.has_user
                    && u.raw_query.is_empty()
                    && u.fragment.is_empty()
                    && is_loopback_host(&u.hostname)
            })
            .unwrap_or(false);
    if !valid_test {
        return Err(LlmError::plain(
            "testEndpoint must be an http URL on a loopback host, for the jev and deepseek kinds",
        ));
    }
    Ok(())
}

pub(crate) fn class_policies(config: &ModelConfig, hard: Duration) -> [ClassPolicy; 3] {
    let mut interactive = if config.kind == "jev" {
        INTERACTIVE_DECISION_TIMEOUT
    } else {
        INTERACTIVE_COMPLETION_TIMEOUT
    };
    if config.attempt_timeout_seconds > 0 {
        interactive = Duration::from_secs(config.attempt_timeout_seconds as u64);
    }
    let mut flush = FLUSH_ATTEMPT_TIMEOUT;
    if config.flush_attempt_timeout_seconds > 0 {
        flush = Duration::from_secs(config.flush_attempt_timeout_seconds as u64);
    }

    let mut policies = [
        ClassPolicy {
            class: CallClass::Interactive,
            attempt_timeout: interactive.min(hard),
            body_idle: BODY_IDLE_TIMEOUT,
            max_attempts: INTERACTIVE_ATTEMPTS,
            backoff: INTERACTIVE_BACKOFF,
            max_backoff: INTERACTIVE_MAX_BACKOFF,
            max_retry_after: INTERACTIVE_MAX_RETRY_AFTER,
            throttled_retries: THROTTLED_RETRIES,
            throttle_floor: THROTTLE_FLOOR,
            max_throttle_wait: MAX_THROTTLE_WAIT,
            calls: Arc::new(Semaphore::new(INTERACTIVE_CALLS)),
            share: 1.0,
        },
        ClassPolicy {
            class: CallClass::Flush,
            attempt_timeout: flush.min(hard),
            body_idle: BODY_IDLE_TIMEOUT,
            max_attempts: BACKGROUND_ATTEMPTS,
            backoff: BACKGROUND_BACKOFF,
            max_backoff: BACKGROUND_MAX_BACKOFF,
            max_retry_after: BACKGROUND_MAX_RETRY_AFTER,
            throttled_retries: THROTTLED_RETRIES,
            throttle_floor: THROTTLE_FLOOR,
            max_throttle_wait: MAX_THROTTLE_WAIT,
            calls: Arc::new(Semaphore::new(FLUSH_CALLS)),
            share: 1.0,
        },
        ClassPolicy {
            class: CallClass::Background,
            attempt_timeout: hard,
            body_idle: BODY_IDLE_TIMEOUT,
            max_attempts: BACKGROUND_ATTEMPTS,
            backoff: BACKGROUND_BACKOFF,
            max_backoff: BACKGROUND_MAX_BACKOFF,
            max_retry_after: BACKGROUND_MAX_RETRY_AFTER,
            throttled_retries: 0,
            throttle_floor: Duration::ZERO,
            max_throttle_wait: Duration::ZERO,
            calls: Arc::new(Semaphore::new(BACKGROUND_CALLS)),
            share: BACKGROUND_SHARE,
        },
    ];

    if config.max_attempts > 0 {
        for p in &mut policies {
            p.max_attempts = config.max_attempts as usize;
        }
    }
    policies
}

pub(crate) fn format_go_duration(d: Duration) -> String {
    let total_ns = d.as_nanos();
    if total_ns == 0 {
        return "0s".to_string();
    }
    if total_ns < 1_000 {
        return format!("{total_ns}ns");
    }
    if total_ns < 1_000_000 {
        let whole = total_ns / 1_000;
        let rem = total_ns % 1_000;
        if rem == 0 {
            return format!("{whole}µs");
        }
        let frac = format!("{rem:03}").trim_end_matches('0').to_string();
        return format!("{whole}.{frac}µs");
    }
    if total_ns < 1_000_000_000 {
        let whole = total_ns / 1_000_000;
        let rem = total_ns % 1_000_000;
        if rem == 0 {
            return format!("{whole}ms");
        }
        let frac = format!("{rem:06}").trim_end_matches('0').to_string();
        return format!("{whole}.{frac}ms");
    }
    let total_secs = d.as_secs();
    let frac_ns = d.subsec_nanos();
    let h = total_secs / 3600;
    let m = (total_secs % 3600) / 60;
    let s = total_secs % 60;
    let mut out = String::new();
    if h > 0 {
        out.push_str(&format!("{h}h{m}m"));
    } else if m > 0 {
        out.push_str(&format!("{m}m"));
    }
    if frac_ns == 0 {
        out.push_str(&format!("{s}s"));
    } else {
        let frac = format!("{frac_ns:09}").trim_end_matches('0').to_string();
        out.push_str(&format!("{s}.{frac}s"));
    }
    out
}

fn parse_http_date_ms(s: &str) -> Option<i64> {
    const SHORT_DAYS: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
    const LONG_DAYS: [&str; 7] = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ];

    // 1. IMF-fixdate / RFC 1123: "Mon, 02 Jan 2006 15:04:05 GMT"
    if let Some((day_name, rest)) = s.split_once(", ") {
        if SHORT_DAYS.contains(&day_name) {
            if let Some(mid) = rest.strip_suffix(" GMT") {
                if mid.len() == 20
                    && mid.as_bytes()[0].is_ascii_digit()
                    && mid.as_bytes()[1].is_ascii_digit()
                {
                    if let Ok(dt) = NaiveDateTime::parse_from_str(mid, "%d %b %Y %H:%M:%S") {
                        return Some(dt.and_utc().timestamp_millis());
                    }
                }
            }
        }
        // 2. RFC 850: "Monday, 02-Jan-06 15:04:05 GMT" (or " UTC")
        if LONG_DAYS.contains(&day_name) {
            let mid_opt = rest
                .strip_suffix(" GMT")
                .or_else(|| rest.strip_suffix(" UTC"));
            if let Some(mid) = mid_opt {
                if mid.len() == 18
                    && mid.as_bytes()[0].is_ascii_digit()
                    && mid.as_bytes()[1].is_ascii_digit()
                {
                    if let Ok(dt) = NaiveDateTime::parse_from_str(mid, "%d-%b-%y %H:%M:%S") {
                        return Some(dt.and_utc().timestamp_millis());
                    }
                }
            }
        }
    }

    // 3. ANSIC: "Mon Jan _2 15:04:05 2006" (exact 24 ASCII bytes)
    if s.len() == 24 && s.is_ascii() {
        let b = s.as_bytes();
        let wday = &s[0..3];
        if SHORT_DAYS.contains(&wday) && b[3] == b' ' && b[7] == b' ' && b[10] == b' ' {
            let month = &s[4..7];
            let day_str = &s[8..10];
            let valid_day = (b[8] == b' ' && b[9].is_ascii_digit() && b[9] != b'0')
                || (b[8].is_ascii_digit() && b[9].is_ascii_digit());
            if valid_day {
                let day_num: u32 = day_str.trim().parse().ok()?;
                let tail = &s[11..24]; // "15:04:05 2006"
                let normalized = format!("{month} {day_num:02} {tail}");
                if let Ok(dt) = NaiveDateTime::parse_from_str(&normalized, "%b %d %H:%M:%S %Y") {
                    return Some(dt.and_utc().timestamp_millis());
                }
            }
        }
    }

    None
}

pub(crate) fn parse_retry_after(header: &str, now_unix_ms: i64) -> Duration {
    let trimmed = header.trim();
    if trimmed.is_empty() {
        return Duration::ZERO;
    }
    if let Ok(seconds) = trimmed.parse::<i64>() {
        let clamped = seconds.clamp(0, 86_400) as u64;
        return Duration::from_secs(clamped);
    }
    if let Some(target_ms) = parse_http_date_ms(trimmed) {
        if target_ms > now_unix_ms {
            return Duration::from_millis((target_ms - now_unix_ms) as u64);
        }
    }
    Duration::ZERO
}

pub(crate) fn retryable_status(code: u16) -> bool {
    matches!(code, 408 | 425 | 429 | 500 | 502 | 503 | 504 | 524 | 529)
}

pub(crate) fn failing_status(code: u16) -> bool {
    (500..=599).contains(&code)
}

pub(crate) fn rejected_status(code: u16) -> bool {
    matches!(code, 401 | 402 | 403)
}

pub(crate) fn unavailable_status(code: u16) -> bool {
    matches!(code, 401 | 402 | 403 | 408 | 425 | 429) || code >= 500
}

fn is_unsent_error(err: &reqwest::Error) -> bool {
    if err.is_builder() {
        return true;
    }
    if !err.is_connect() {
        return false;
    }
    // Check whether the root IO/source error is actually a dial/connect/DNS failure.
    let dbg = format!("{err:?}");
    if dbg.contains("IncompleteMessage")
        || dbg.contains("connection closed before message completed")
        || dbg.contains("SendRequest")
    {
        return false;
    }
    true
}

#[derive(Debug)]
enum BreakerPhase {
    Closed { consecutive_failures: usize },
    Open { until: Instant },
    HalfOpen { in_flight: usize, successes: usize },
}

/// Count-based circuit breaker matching `failsafe-go`'s consecutive failure/success breaker.
pub(crate) struct Breaker {
    phase: Mutex<BreakerPhase>,
    delay: Duration,
    trips: AtomicI64,
}

impl Breaker {
    pub fn new() -> Self {
        Self {
            phase: Mutex::new(BreakerPhase::Closed {
                consecutive_failures: 0,
            }),
            delay: BREAKER_DELAY,
            trips: AtomicI64::new(0),
        }
    }

    #[cfg(test)]
    pub fn with_delay_for_test(delay: Duration) -> Self {
        Self {
            phase: Mutex::new(BreakerPhase::Closed {
                consecutive_failures: 0,
            }),
            delay,
            trips: AtomicI64::new(0),
        }
    }

    #[cfg(test)]
    pub fn open_for_test(&self) {
        *self.phase.lock() = BreakerPhase::Open {
            until: Instant::now() + self.delay,
        };
    }

    #[cfg(test)]
    pub fn close_for_test(&self) {
        *self.phase.lock() = BreakerPhase::Closed {
            consecutive_failures: 0,
        };
    }

    pub fn open(&self) -> bool {
        let g = self.phase.lock();
        matches!(&*g, BreakerPhase::Open { until } if Instant::now() < *until)
    }

    pub fn half_open(&self) {
        let mut g = self.phase.lock();
        if !matches!(&*g, BreakerPhase::Closed { .. }) {
            *g = BreakerPhase::HalfOpen {
                in_flight: 0,
                successes: 0,
            };
        }
    }

    pub fn state(&self) -> &'static str {
        let g = self.phase.lock();
        match &*g {
            BreakerPhase::Open { until } if Instant::now() < *until => BREAKER_OPEN,
            BreakerPhase::Closed { .. } => BREAKER_CLOSED,
            _ => BREAKER_HALF_OPEN,
        }
    }

    pub fn trips(&self) -> i64 {
        self.trips.load(Ordering::SeqCst)
    }

    pub fn permit(&self) -> bool {
        let mut g = self.phase.lock();
        match &mut *g {
            BreakerPhase::Closed { .. } => true,
            BreakerPhase::Open { until } => {
                if Instant::now() < *until {
                    false
                } else {
                    *g = BreakerPhase::HalfOpen {
                        in_flight: 1,
                        successes: 0,
                    };
                    true
                }
            }
            BreakerPhase::HalfOpen {
                in_flight,
                successes,
            } => {
                if *in_flight + *successes < BREAKER_SUCCESSES {
                    *in_flight += 1;
                    true
                } else {
                    false
                }
            }
        }
    }

    pub fn record(&self, failed: bool) {
        let mut g = self.phase.lock();
        match &mut *g {
            BreakerPhase::Closed {
                consecutive_failures,
            } => {
                if failed {
                    *consecutive_failures += 1;
                    if *consecutive_failures >= BREAKER_CONSECUTIVE {
                        *g = BreakerPhase::Open {
                            until: Instant::now() + self.delay,
                        };
                        self.trips.fetch_add(1, Ordering::SeqCst);
                    }
                } else {
                    *consecutive_failures = 0;
                }
            }
            BreakerPhase::HalfOpen {
                in_flight,
                successes,
            } => {
                *in_flight = in_flight.saturating_sub(1);
                if failed {
                    *g = BreakerPhase::Open {
                        until: Instant::now() + self.delay,
                    };
                    self.trips.fetch_add(1, Ordering::SeqCst);
                } else {
                    *successes += 1;
                    if *successes >= BREAKER_SUCCESSES {
                        *g = BreakerPhase::Closed {
                            consecutive_failures: 0,
                        };
                    }
                }
            }
            BreakerPhase::Open { .. } => {}
        }
    }
}

#[derive(Clone, Copy, Default)]
struct RetrySlot {
    second: i64,
    calls: usize,
    retries: usize,
}

pub(crate) struct RetryBudget {
    slots: Mutex<[RetrySlot; RETRY_WINDOW]>,
}

impl RetryBudget {
    pub fn new() -> Self {
        Self {
            slots: Mutex::new([RetrySlot::default(); RETRY_WINDOW]),
        }
    }

    fn now_sec() -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64
    }

    pub fn called(&self) {
        self.called_at(Self::now_sec());
    }

    pub fn called_at(&self, sec: i64) {
        let mut slots = self.slots.lock();
        let idx = (sec.rem_euclid(RETRY_WINDOW as i64)) as usize;
        if slots[idx].second != sec {
            slots[idx] = RetrySlot {
                second: sec,
                calls: 0,
                retries: 0,
            };
        }
        slots[idx].calls += 1;
    }

    pub fn allow(&self) -> bool {
        self.allow_at(Self::now_sec())
    }

    pub fn allow_at(&self, sec: i64) -> bool {
        let mut slots = self.slots.lock();
        let idx = (sec.rem_euclid(RETRY_WINDOW as i64)) as usize;
        if slots[idx].second != sec {
            slots[idx] = RetrySlot {
                second: sec,
                calls: 0,
                retries: 0,
            };
        }
        let mut calls = 0usize;
        let mut retries = 0usize;
        for s in slots.iter() {
            if s.second > 0 && sec >= s.second && sec - s.second < (RETRY_WINDOW as i64) {
                calls += s.calls;
                retries += s.retries;
            }
        }
        if slots[idx].retries >= RETRY_FLOOR
            && ((retries + 1) as f64) > RETRY_SHARE * (calls as f64)
        {
            return false;
        }
        slots[idx].retries += 1;
        true
    }
}

struct TrackerState {
    closed: bool,
    cutting: bool,
    in_flight: usize,
    next_cut_id: u64,
    cuts: HashMap<u64, CancelHandle>,
}

pub(crate) struct FlightTracker {
    state: Mutex<TrackerState>,
    zero_notify: Notify,
    pub cut_by_close: AtomicI64,
    pub held_by_close: AtomicI64,
}

impl FlightTracker {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(TrackerState {
                closed: false,
                cutting: false,
                in_flight: 0,
                next_cut_id: 1,
                cuts: HashMap::new(),
            }),
            zero_notify: Notify::new(),
            cut_by_close: AtomicI64::new(0),
            held_by_close: AtomicI64::new(0),
        })
    }

    pub fn begin(&self) -> bool {
        let mut g = self.state.lock();
        if g.closed {
            return false;
        }
        g.in_flight += 1;
        true
    }

    pub fn finish(&self) {
        let mut g = self.state.lock();
        g.in_flight = g.in_flight.saturating_sub(1);
        if g.in_flight == 0 {
            self.zero_notify.notify_waiters();
        }
    }

    pub fn track(&self, cut: CancelHandle) -> Option<u64> {
        let cutting = {
            let mut g = self.state.lock();
            if g.cutting {
                true
            } else {
                let id = g.next_cut_id;
                g.next_cut_id += 1;
                g.cuts.insert(id, cut.clone());
                return Some(id);
            }
        };
        if cutting {
            cut.cancel_with_cause(LlmError::provider_closed());
        }
        None
    }

    pub fn untrack(&self, id: Option<u64>) {
        if let Some(id) = id {
            self.state.lock().cuts.remove(&id);
        }
    }

    pub fn refuse(&self) {
        self.state.lock().closed = true;
    }

    pub fn cut_all(&self) {
        let cuts: Vec<CancelHandle> = {
            let mut g = self.state.lock();
            g.cutting = true;
            g.cuts.drain().map(|(_, c)| c).collect()
        };
        for c in cuts {
            c.cancel_with_cause(LlmError::provider_closed());
        }
    }

    pub fn drain(self: &Arc<Self>, ctx: &CallContext, kind: &str) -> Result<(), LlmError> {
        let tracker = Arc::clone(self);
        let ctx_clone = ctx.clone();
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        llm_runtime().spawn(async move {
            loop {
                let notified = tracker.zero_notify.notified();
                if tracker.state.lock().in_flight == 0 {
                    break;
                }
                tokio::select! {
                    _ = notified => {}
                    _ = ctx_clone.done() => {
                        tracker.cut_all();
                        loop {
                            let n2 = tracker.zero_notify.notified();
                            if tracker.state.lock().in_flight == 0 {
                                break;
                            }
                            n2.await;
                        }
                        break;
                    }
                }
            }
            let _ = tx.send(());
        });
        let _ = rx.recv();

        let cut = self.cut_by_close.load(Ordering::SeqCst);
        let held = self.held_by_close.load(Ordering::SeqCst);
        if cut == 0 {
            Ok(())
        } else if held == 0 {
            Err(LlmError::plain(format!(
                "{kind}: cut {cut} model {} still in flight at the close's deadline: their reservations settled at their input estimates, or were released if they were not sent",
                plural(cut, "request", "requests")
            )))
        } else {
            Err(LlmError::plain(format!(
                "{kind}: cut {cut} model {} still in flight at the close's deadline; {held} {} held, their settlement failed: the next start settles them",
                plural(cut, "request", "requests"),
                plural(held, "reservation stays", "reservations stay")
            )))
        }
    }
}

fn plural<'a>(n: i64, one: &'a str, many: &'a str) -> &'a str {
    if n == 1 {
        one
    } else {
        many
    }
}

#[derive(Clone)]
struct FlightResult<T: MeteredReply> {
    reply: T,
    raw: Vec<u8>,
    status: u16,
    err: Option<LlmError>,
    usage: Usage,
    settled: bool,
    retry: bool,
    failed: bool,
    invalid: bool,
    unknown_usage: bool,
}

impl<T: MeteredReply> Default for FlightResult<T> {
    fn default() -> Self {
        Self {
            reply: T::default(),
            raw: Vec::new(),
            status: 0,
            err: None,
            usage: Usage::default(),
            settled: false,
            retry: false,
            failed: false,
            invalid: false,
            unknown_usage: false,
        }
    }
}

impl<T: MeteredReply> FlightResult<T> {
    fn outcome(&self) -> &'static str {
        let Some(err) = &self.err else {
            return OUTCOME_OK;
        };
        if err.is_breaker_open() {
            OUTCOME_BREAKER_OPEN
        } else if err.is_bulkhead_full() {
            OUTCOME_BULKHEAD_FULL
        } else if err.is_budget_cap() {
            OUTCOME_BUDGET
        } else if self.invalid {
            OUTCOME_INVALID
        } else if self.status == 429 {
            OUTCOME_THROTTLED
        } else if rejected_status(self.status) {
            OUTCOME_REJECTED
        } else if self.retry {
            OUTCOME_RETRYABLE
        } else {
            OUTCOME_FAILED
        }
    }
}

fn random_f64() -> f64 {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    let c = COUNTER.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed);
    let mut x = nanos ^ c;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    let val = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
    ((val >> 11) as f64) / ((1u64 << 53) as f64)
}

impl Provider {
    pub(crate) fn jitter(&self) -> f64 {
        if let Some(f) = self.random_fn.read().as_ref() {
            return f();
        }
        random_f64()
    }

    pub(crate) fn observe(&self, event: AttemptEvent) {
        if let Some(obs) = self.observer.read().clone() {
            obs.model_attempt(event);
        }
    }
}

pub(crate) fn send_with_usage<T, C>(
    ctx: &CallContext,
    p: &Provider,
    body: &[u8],
    amount: f64,
    parse: fn(&ReplyParserSpec, &[u8]) -> Result<T, (T, LlmError)>,
    check: Option<&C>,
) -> Result<(T, Usage, Vec<u8>), LlmError>
where
    T: MeteredReply,
    C: Fn(&T) -> Result<(), LlmError> + Sync,
{
    let policy = p.policies.read()[ctx.call_class().index()].clone();
    let no_unknown_retry = ctx.step_hold().is_some()
        || p.budget()
            .as_ref()
            .map(|b| b.reserve_unknown_usage())
            .unwrap_or(false);
    let hash = sha256_hex_bytes(body);
    let credential = p.credential();

    let mut attempts = 0usize;
    let mut last = FlightResult::<T>::default();
    let mut settled_usage = Usage::default();
    let mut has_settled_usage = false;
    let mut revalid = false;
    let mut throttled = 0usize;
    let mut throttle_wait = Duration::ZERO;

    let max_total = policy.max_attempts + policy.throttled_retries;
    let mut policies_err: Option<LlmError> = None;

    for exec_idx in 0..max_total {
        if exec_idx > 0 {
            if let Some(err) = ctx.err() {
                policies_err = Some(err);
                break;
            }
        }
        if exec_idx > 0 && !p.retries.allow() {
            let prev = last
                .err
                .clone()
                .unwrap_or_else(|| LlmError::plain("retry failed"));
            last.err = Some(prev.wrap(format!("{prev}; the provider's retry budget is spent")));
            last.retry = false;
            p.observe(AttemptEvent {
                kind: p.config.kind.clone(),
                class: policy.class.as_str().to_string(),
                outcome: OUTCOME_BUDGET.to_string(),
                attempt: attempts + 1,
                duration: Duration::ZERO,
                status: 0,
                retried: true,
                usage: Usage::default(),
            });
            break;
        }

        attempts += 1;
        let start = Instant::now();
        let mut res = try_attempt(
            ctx,
            p,
            &policy,
            body,
            &hash,
            amount,
            &credential,
            no_unknown_retry,
            attempts == 1,
            parse,
        );

        if res.err.is_none() {
            if let Some(chk) = check {
                if let Err(err) = chk(&res.reply) {
                    res.err = Some(err);
                    res.invalid = true;
                    res.raw.clear();
                }
            }
        }

        if res.invalid && !revalid && !(res.unknown_usage && no_unknown_retry) {
            res.retry = true;
            revalid = true;
        }

        if res.settled {
            settled_usage.add(res.usage);
            has_settled_usage = true;
        }

        let outcome = res.outcome();
        if outcome == OUTCOME_REJECTED {
            p.rejected.fetch_add(1, Ordering::SeqCst);
        }
        p.observe(AttemptEvent {
            kind: p.config.kind.clone(),
            class: policy.class.as_str().to_string(),
            outcome: outcome.to_string(),
            attempt: attempts,
            duration: start.elapsed(),
            status: res.status,
            retried: attempts > 1,
            usage: res.usage,
        });

        last = res;
        if last.err.is_none() || !last.retry {
            break;
        }

        let retry_after = last
            .err
            .as_ref()
            .and_then(|e| e.retry_after_ms)
            .map(Duration::from_millis)
            .unwrap_or(Duration::ZERO);
        let patient =
            policy.throttled_retries > 0 && last.status == 429 && retry_after.is_zero();

        let delay = if patient {
            if throttled >= policy.throttled_retries {
                break;
            }
            let d = policy.throttle_delay(attempts, throttled + 1, p.jitter());
            if throttle_wait + d > policy.max_throttle_wait {
                break;
            }
            d
        } else if attempts.saturating_sub(throttled) >= policy.max_attempts {
            break;
        } else {
            policy.retry_delay(attempts, retry_after, p.jitter())
        };

        if let Some(dl) = ctx.deadline() {
            if Instant::now() + delay >= dl {
                break;
            }
        }
        if patient {
            throttled += 1;
            throttle_wait += delay;
        }

        if !delay.is_zero() && sleep_with_ctx(ctx, delay).is_err() {
            break;
        }
    }

    let usage = if has_settled_usage {
        settled_usage
    } else {
        last.usage
    };

    if attempts == 0 {
        return Err(policies_err.unwrap_or_else(LlmError::canceled));
    }
    if last.err.is_none() {
        return Ok((last.reply, usage, last.raw));
    }
    let mut err = last.err.unwrap();
    if attempts > 1 {
        err = err.wrap(format!("{err} (after {attempts} attempts)"));
    }
    if let Some(gave_up) = ctx.err() {
        let already = (gave_up.is_canceled() && err.is_canceled())
            || (gave_up.is_deadline_exceeded() && err.is_deadline_exceeded());
        if !already {
            err = err.wrap_with(&gave_up, format!("{err}; the caller gave up: {gave_up}"));
        }
    }
    Err(err)
}

fn sleep_with_ctx(ctx: &CallContext, delay: Duration) -> Result<(), LlmError> {
    let ctx_clone = ctx.clone();
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    llm_runtime().spawn(async move {
        let res = tokio::select! {
            err = ctx_clone.done() => Err(err),
            _ = tokio::time::sleep(delay) => Ok(()),
        };
        let _ = tx.send(res);
    });
    rx.recv().unwrap_or_else(|_| Err(LlmError::canceled()))
}

#[allow(clippy::too_many_arguments)]
fn try_attempt<T>(
    ctx: &CallContext,
    p: &Provider,
    policy: &ClassPolicy,
    body: &[u8],
    hash: &str,
    amount: f64,
    credential: &str,
    no_unknown_retry: bool,
    first_attempt: bool,
    parse: fn(&ReplyParserSpec, &[u8]) -> Result<T, (T, LlmError)>,
) -> FlightResult<T>
where
    T: MeteredReply,
{
    if let Some(err) = ctx.err() {
        return FlightResult {
            err: Some(err),
            ..FlightResult::default()
        };
    }

    if !p.config.key_env.is_empty() && credential.is_empty() {
        return FlightResult {
            err: Some(LlmError::no_credential()),
            ..FlightResult::default()
        };
    }

    let target = p.target();
    if Url::parse(&target).is_err() {
        return FlightResult {
            err: Some(LlmError::plain(format!("invalid endpoint URL: {target}"))),
            ..FlightResult::default()
        };
    }

    if p.breaker.open() {
        return FlightResult {
            err: Some(LlmError::breaker_open()),
            ..FlightResult::default()
        };
    }

    if !p.tracker.begin() {
        return FlightResult {
            err: Some(LlmError::provider_closed()),
            ..FlightResult::default()
        };
    }

    let permit = match acquire_bulkhead(p, ctx, policy) {
        Ok(perm) => perm,
        Err(err) => {
            p.tracker.finish();
            return FlightResult {
                err: Some(err),
                ..FlightResult::default()
            };
        }
    };

    let estimate = p.input_estimate(body.len(), amount);
    let mut step_hold_opt: Option<Arc<StepHold>> = None;
    let hold_id: String;

    if let Some(sh) = ctx.step_hold() {
        if sh.kind() == p.config.kind {
            step_hold_opt = Some(Arc::clone(&sh));
            if let Some(claimed_id) = sh.claim(&p.config.kind) {
                if !claimed_id.is_empty() || p.config.kind == "local" {
                    hold_id = claimed_id;
                } else {
                    match reserve_for_attempt(p, ctx, hash, amount, policy.share, estimate) {
                        Ok(id) => {
                            let peak = reservation_for_kind(&p.config.kind)
                                .unwrap_or(0.0)
                                .max(amount);
                            sh.rebind(&p.config.kind, &id, peak);
                            hold_id = id;
                        }
                        Err(err) => {
                            drop(permit);
                            p.tracker.finish();
                            return FlightResult {
                                err: Some(err),
                                ..FlightResult::default()
                            };
                        }
                    }
                }
            } else {
                match reserve_for_attempt(p, ctx, hash, amount, policy.share, estimate) {
                    Ok(id) => {
                        let peak = reservation_for_kind(&p.config.kind)
                            .unwrap_or(0.0)
                            .max(amount);
                        sh.rebind(&p.config.kind, &id, peak);
                        hold_id = id;
                    }
                    Err(err) => {
                        drop(permit);
                        p.tracker.finish();
                        return FlightResult {
                            err: Some(err),
                            ..FlightResult::default()
                        };
                    }
                }
            }
        } else {
            match reserve_for_attempt(p, ctx, hash, amount, policy.share, estimate) {
                Ok(id) => hold_id = id,
                Err(err) => {
                    drop(permit);
                    p.tracker.finish();
                    return FlightResult {
                        err: Some(err),
                        ..FlightResult::default()
                    };
                }
            }
        }
    } else {
        match reserve_for_attempt(p, ctx, hash, amount, policy.share, estimate) {
            Ok(id) => hold_id = id,
            Err(err) => {
                drop(permit);
                p.tracker.finish();
                return FlightResult {
                    err: Some(err),
                    ..FlightResult::default()
                };
            }
        }
    }

    if !p.breaker.permit() {
        let cur_budget = p.budget();
        let mut cause = LlmError::breaker_open();
        if !hold_id.is_empty() {
            cause = release_budget_hold(
                cur_budget.as_deref(),
                step_hold_opt.as_deref(),
                &hold_id,
                cause,
            );
        }
        drop(permit);
        p.tracker.finish();
        return FlightResult {
            err: Some(cause),
            ..FlightResult::default()
        };
    }

    if first_attempt {
        p.retries.called();
    }

    // Detached flight context so attemptTimeout abandonment lets the HTTP flight run to settlement
    let (flight_ctx, cut_handle) = ctx.without_cancel().with_cancel();
    let track_id = p.tracker.track(cut_handle.clone());

    let client = p.client.read().clone();
    let conn_sem = Arc::clone(&*p.conn_sem.read());
    let body_vec = body.to_vec();
    let key_env = p.config.key_env.clone();
    let cred = credential.to_string();
    let kind = p.config.kind.clone();
    let idle = policy.body_idle;
    let budget_slot = Arc::clone(&p.budget);
    let proxy_override = p.proxy_override.read().clone();
    let transport_hook = p.transport_hook.read().clone();
    let tracker = Arc::clone(&p.tracker);
    let forbid_unknown = no_unknown_retry || step_hold_opt.is_some();

    let parser_spec = p.parser_spec();
    let (done_tx, done_rx) = std::sync::mpsc::sync_channel::<FlightResult<T>>(1);
    let flight_cut = cut_handle.clone();
    let flight_step_hold = step_hold_opt.clone();
    let flight_hold_id = hold_id.clone();
    let flight_kind = kind.clone();

    llm_runtime().spawn(async move {
        let mut cleanup = FlightCleanupGuard {
            tracker: Arc::clone(&tracker),
            track_id,
            cut: flight_cut.clone(),
            permit: Some(permit),
            done_tx: Some(done_tx),
        };

        let resolved = Arc::new(Mutex::new((false, Usage::default())));
        let resolved_inner = Arc::clone(&resolved);
        let budget_slot_inner = Arc::clone(&budget_slot);
        let step_hold_inner = flight_step_hold.clone();
        let hold_id_inner = flight_hold_id.clone();
        let kind_inner = flight_kind.clone();
        let tracker_inner = Arc::clone(&tracker);
        let cut_inner = flight_cut.clone();

        let inner_fut = async move {
            let (outcome, on_close) = run_http_exchange(
                client,
                conn_sem,
                target,
                body_vec,
                key_env,
                cred,
                idle,
                flight_ctx.clone(),
                cut_inner,
                proxy_override,
                transport_hook,
                Arc::clone(&budget_slot_inner),
            )
            .await;

            let cur_budget = budget_slot_inner.read().clone();
            let settled_outcome = finalize_raw_exchange(
                outcome,
                &kind_inner,
                &hold_id_inner,
                cur_budget.as_deref(),
                step_hold_inner.as_deref(),
                estimate,
                forbid_unknown,
                &flight_ctx,
                &resolved_inner,
            );

            let metered = meter_completed_exchange(
                settled_outcome,
                &kind_inner,
                &hold_id_inner,
                cur_budget.as_deref(),
                step_hold_inner.as_deref(),
                estimate,
                forbid_unknown,
                &parser_spec,
                parse,
                &resolved_inner,
            );

            if let Some(close_fn) = on_close {
                close_fn();
            }
            metered
        };

        let mut final_res = match CatchUnwindFuture(inner_fut).await {
            Ok(res) => res,
            Err(payload) => {
                let panic_msg = format_panic_payload(payload);
                let mut err = LlmError::plain(format!("model request failed: {panic_msg}"));
                let (mut is_resolved, mut usage_so_far) = *resolved.lock();
                if !is_resolved {
                    let settle_attempt = recovered(|| {
                        let cur_budget = budget_slot.read().clone();
                        let (u, e) = settle_estimate_usage(
                            &flight_kind,
                            &flight_hold_id,
                            cur_budget.as_deref(),
                            flight_step_hold.as_deref(),
                            estimate,
                            forbid_unknown,
                            err.clone(),
                            &mut is_resolved,
                        );
                        usage_so_far = u;
                        err = e;
                        Ok(())
                    });
                    *resolved.lock() = (is_resolved, usage_so_far);
                    if settle_attempt.is_err() {
                        err = err.wrap(format!("{err}; any reservation remains held"));
                    }
                }
                let has_usage = is_resolved
                    && (usage_so_far.input_tokens > 0
                        || usage_so_far.output_tokens > 0
                        || usage_so_far.usd > 0.0
                        || usage_so_far.cny > 0.0);
                FlightResult {
                    err: Some(err),
                    usage: if has_usage {
                        usage_so_far
                    } else {
                        Usage::default()
                    },
                    settled: has_usage && !flight_hold_id.is_empty(),
                    ..FlightResult::default()
                }
            }
        };

        let (is_resolved, _) = *resolved.lock();
        if final_res
            .err
            .as_ref()
            .map(|e| e.is_provider_closed())
            .unwrap_or(false)
        {
            tracker_inner.cut_by_close.fetch_add(1, Ordering::SeqCst);
            if !flight_hold_id.is_empty() && !is_resolved {
                tracker_inner.held_by_close.fetch_add(1, Ordering::SeqCst);
            }
        }
        // Clear raw bytes on any error
        if final_res.err.is_some() {
            final_res.raw.clear();
        }

        cleanup.complete(final_res);
    });

    // Wait on caller's attempt context + attemptTimeout
    let use_attempt_timer = !forbid_unknown && policy.attempt_timeout < p.hard_timeout;
    let res = match wait_for_flight(
        ctx,
        &done_rx,
        &cut_handle,
        use_attempt_timer.then_some(policy.attempt_timeout),
        forbid_unknown,
    ) {
        WaitOutcome::Abandoned(timeout_dur) => FlightResult {
            err: Some(LlmError::new(
                crate::errors::FLAG_MODEL_UNAVAILABLE | crate::errors::FLAG_ATTEMPT_TIMEOUT,
                format!(
                    "model unavailable: attempt timed out after {}; its request runs on",
                    format_go_duration(timeout_dur)
                ),
            )),
            retry: true,
            failed: true,
            ..FlightResult::default()
        },
        WaitOutcome::Completed(fin) => fin,
    };

    p.breaker.record(res.failed);
    res
}

fn reserve_for_attempt(
    p: &Provider,
    ctx: &CallContext,
    hash: &str,
    amount: f64,
    share: f64,
    estimate: Usage,
) -> Result<String, LlmError> {
    if p.config.kind == "local" {
        return Ok(String::new());
    }
    match p.budget() {
        Some(b) => b.reserve_within(ctx, &p.config.kind, hash, amount, share, estimate),
        None => Ok(String::new()),
    }
}

struct CatchUnwindFuture<F>(F);

impl<F: Future> Future for CatchUnwindFuture<F> {
    type Output = Result<F::Output, Box<dyn Any + Send>>;

    fn poll(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Self::Output> {
        let inner = unsafe { self.map_unchecked_mut(|s| &mut s.0) };
        match catch_unwind(AssertUnwindSafe(|| inner.poll(cx))) {
            Ok(Poll::Ready(v)) => Poll::Ready(Ok(v)),
            Ok(Poll::Pending) => Poll::Pending,
            Err(payload) => Poll::Ready(Err(payload)),
        }
    }
}

fn format_panic_payload(payload: Box<dyn Any + Send>) -> String {
    let msg = if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    };
    let bt = Backtrace::force_capture();
    format!("panic: {msg}\n{bt}")
}

struct FlightCleanupGuard<T: MeteredReply> {
    tracker: Arc<FlightTracker>,
    track_id: Option<u64>,
    cut: CancelHandle,
    permit: Option<OwnedSemaphorePermit>,
    done_tx: Option<std::sync::mpsc::SyncSender<FlightResult<T>>>,
}

impl<T: MeteredReply> FlightCleanupGuard<T> {
    fn complete(&mut self, res: FlightResult<T>) {
        self.tracker.untrack(self.track_id.take());
        self.cut.cancel_with_cause(LlmError::canceled());
        drop(self.permit.take());
        self.tracker.finish();
        if let Some(tx) = self.done_tx.take() {
            let _ = tx.send(res);
        }
    }
}

impl<T: MeteredReply> Drop for FlightCleanupGuard<T> {
    fn drop(&mut self) {
        if self.done_tx.is_some() {
            self.tracker.untrack(self.track_id.take());
            self.cut.cancel_with_cause(LlmError::canceled());
            drop(self.permit.take());
            self.tracker.finish();
            if let Some(tx) = self.done_tx.take() {
                let _ = tx.send(FlightResult {
                    err: Some(LlmError::plain("model request failed: flight aborted")),
                    ..FlightResult::default()
                });
            }
        }
    }
}

fn acquire_bulkhead(
    p: &Provider,
    ctx: &CallContext,
    policy: &ClassPolicy,
) -> Result<OwnedSemaphorePermit, LlmError> {
    let (wait_ctx, end_wait) = ctx.with_cancel();
    let track_id = p.tracker.track(end_wait.clone());
    let sem = Arc::clone(&policy.calls);
    let timeout = policy.attempt_timeout;
    let wait_ctx_clone = wait_ctx.clone();

    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    llm_runtime().spawn(async move {
        let res = tokio::select! {
            cause = wait_ctx_clone.done() => Err(cause),
            timed = tokio::time::timeout(timeout, sem.acquire_owned()) => {
                match timed {
                    Ok(Ok(permit)) => Ok(permit),
                    Ok(Err(_)) => Err(LlmError::provider_closed()),
                    Err(_) => Err(LlmError::bulkhead_full()),
                }
            }
        };
        let _ = tx.send(res);
    });

    let res = rx.recv().unwrap_or_else(|_| Err(LlmError::canceled()));
    p.tracker.untrack(track_id);
    if let Err(err) = &res {
        if let Some(cause) = wait_ctx.cause() {
            if cause.is_provider_closed() {
                return Err(LlmError::provider_closed());
            }
        }
        return Err(err.clone());
    }
    res
}

enum RawHttpResult {
    UnsentProxyErr,
    TransportErr { err: reqwest::Error, sent: bool },
    CutBeforeSend { cause: LlmError },
    CutAfterSend { cause: LlmError },
    Non2xx { status: u16, retry_after: Duration },
    Non200Ok { status: u16 },
    BodyReadErr { err: Option<reqwest::Error> },
    OversizedBody,
    Ok200 { raw: Vec<u8> },
}

enum RawExchangeOutcome {
    ReadyForParse { raw: Vec<u8> },
    Finalized {
        status: u16,
        err: LlmError,
        usage: Usage,
        settled: bool,
        retry: bool,
        failed: bool,
        invalid: bool,
        unknown_usage: bool,
    },
}

enum WaitOutcome<T: MeteredReply> {
    Abandoned(Duration),
    Completed(FlightResult<T>),
}

#[allow(clippy::too_many_arguments)]
async fn run_http_exchange(
    client: reqwest::Client,
    conn_sem: Arc<Semaphore>,
    target: String,
    body: Vec<u8>,
    key_env: String,
    credential: String,
    idle: Duration,
    flight_ctx: CallContext,
    flight_cut: CancelHandle,
    proxy_override: Option<ProxyCheckFn>,
    transport_hook: Option<TransportHookFn>,
    budget_slot: Arc<RwLock<Option<Arc<Budget>>>>,
) -> (RawHttpResult, Option<Box<dyn FnOnce() + Send>>) {
    if let Some(cause) = flight_ctx.cause() {
        return (RawHttpResult::CutBeforeSend { cause }, None);
    }

    if let Some(hook) = transport_hook {
        let tctx = TestTransportContext { budget_slot };
        return match hook(&tctx, &body) {
            Ok(rep) => {
                let status = rep.status;
                if !(200..=299).contains(&status) {
                    let now_ms = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_millis() as i64;
                    let retry_after = rep
                        .headers
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case("Retry-After"))
                        .map(|(_, v)| parse_retry_after(v, now_ms))
                        .unwrap_or(Duration::ZERO);
                    (
                        RawHttpResult::Non2xx {
                            status,
                            retry_after,
                        },
                        rep.on_close,
                    )
                } else if status != 200 {
                    (RawHttpResult::Non200Ok { status }, rep.on_close)
                } else if rep.body.len() > MAX_REPLY_BYTES {
                    (RawHttpResult::OversizedBody, rep.on_close)
                } else {
                    (RawHttpResult::Ok200 { raw: rep.body }, rep.on_close)
                }
            }
            Err(_) => (RawHttpResult::UnsentProxyErr, None),
        };
    }

    if let Some(proxy_fn) = proxy_override {
        if proxy_fn(&target).is_err() {
            return (RawHttpResult::UnsentProxyErr, None);
        }
    } else if let Ok(parsed_target) = Url::parse(&target) {
        if resolve_env_proxy(&parsed_target).is_err() {
            return (RawHttpResult::UnsentProxyErr, None);
        }
    }

    let _conn_permit = tokio::select! {
        cause = flight_ctx.done() => {
            return (RawHttpResult::CutBeforeSend { cause }, None);
        }
        perm = conn_sem.acquire_owned() => {
            match perm {
                Ok(p) => p,
                Err(_) => return (RawHttpResult::CutBeforeSend { cause: LlmError::provider_closed() }, None),
            }
        }
    };

    let mut req = client
        .post(&target)
        .header("Content-Type", "application/json")
        .body(body);
    if !key_env.is_empty() {
        req = req.header("Authorization", format!("Bearer {credential}"));
    }

    let send_res = tokio::select! {
        cause = flight_ctx.done() => {
            return (RawHttpResult::CutAfterSend { cause }, None);
        }
        res = req.send() => res,
    };

    let mut resp = match send_res {
        Ok(r) => r,
        Err(err) => {
            let sent = !is_unsent_error(&err);
            if let Some(cause) = flight_ctx.cause() {
                if !cause.is_body_idle() {
                    return if sent {
                        (RawHttpResult::CutAfterSend { cause }, None)
                    } else {
                        (RawHttpResult::CutBeforeSend { cause }, None)
                    };
                }
            }
            return (RawHttpResult::TransportErr { err, sent }, None);
        }
    };

    let status = resp.status().as_u16();
    if !(200..=299).contains(&status) {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as i64;
        let retry_after = resp
            .headers()
            .get("Retry-After")
            .and_then(|v| v.to_str().ok())
            .map(|s| parse_retry_after(s, now_ms))
            .unwrap_or(Duration::ZERO);
        return (
            RawHttpResult::Non2xx {
                status,
                retry_after,
            },
            None,
        );
    }

    if status != 200 {
        return (RawHttpResult::Non200Ok { status }, None);
    }

    let mut raw = Vec::new();
    loop {
        let next_chunk = if idle > Duration::ZERO {
            tokio::select! {
                cause = flight_ctx.done() => {
                    if cause.is_body_idle() {
                        return (RawHttpResult::BodyReadErr { err: None }, None);
                    }
                    return (RawHttpResult::CutAfterSend { cause }, None);
                }
                timed = tokio::time::timeout(idle, resp.chunk()) => {
                    match timed {
                        Ok(c) => c,
                        Err(_) => {
                            let idle_err = LlmError::body_idle(&format_go_duration(idle));
                            flight_cut.cancel_with_cause(idle_err);
                            return (RawHttpResult::BodyReadErr { err: None }, None);
                        }
                    }
                }
            }
        } else {
            tokio::select! {
                cause = flight_ctx.done() => return (RawHttpResult::CutAfterSend { cause }, None),
                c = resp.chunk() => c,
            }
        };

        match next_chunk {
            Ok(Some(bytes)) => {
                raw.extend_from_slice(&bytes);
                if raw.len() > MAX_REPLY_BYTES {
                    return (RawHttpResult::OversizedBody, None);
                }
            }
            Ok(None) => break,
            Err(err) => {
                if let Some(cause) = flight_ctx.cause() {
                    if !cause.is_body_idle() {
                        return (RawHttpResult::CutAfterSend { cause }, None);
                    }
                }
                return (RawHttpResult::BodyReadErr { err: Some(err) }, None);
            }
        }
    }

    (RawHttpResult::Ok200 { raw }, None)
}

#[allow(clippy::too_many_arguments)]
fn finalize_raw_exchange(
    outcome: RawHttpResult,
    kind: &str,
    hold_id: &str,
    budget: Option<&Budget>,
    step_hold: Option<&StepHold>,
    estimate: Usage,
    forbid_unknown: bool,
    flight_ctx: &CallContext,
    resolved_state: &Mutex<(bool, Usage)>,
) -> RawExchangeOutcome {
    let mut resolved = false;
    let mut settled_usage = Usage::default();
    let ex = match outcome {
        RawHttpResult::Ok200 { raw } => {
            return RawExchangeOutcome::ReadyForParse { raw };
        }
        RawHttpResult::UnsentProxyErr => {
            let base = LlmError::model_unavailable("endpoint unreachable");
            let rel_err = release_budget_hold_flag(budget, step_hold, hold_id, base, &mut resolved);
            RawExchangeOutcome::Finalized {
                status: 0,
                err: rel_err,
                usage: Usage::default(),
                settled: false,
                retry: true,
                failed: true,
                invalid: false,
                unknown_usage: false,
            }
        }
        RawHttpResult::Non2xx {
            status,
            retry_after,
        } => {
            let base_err = LlmError::status_error(
                status,
                retry_after.as_millis() as u64,
                unavailable_status(status),
            );
            let err = release_budget_hold_flag(budget, step_hold, hold_id, base_err, &mut resolved);
            RawExchangeOutcome::Finalized {
                status,
                err,
                usage: Usage::default(),
                settled: false,
                retry: retryable_status(status),
                failed: failing_status(status),
                invalid: false,
                unknown_usage: false,
            }
        }
        RawHttpResult::Non200Ok { status } => {
            let base = LlmError::plain(format!("model HTTP {status}"));
            let (usage, err) = settle_estimate_usage(
                kind,
                hold_id,
                budget,
                step_hold,
                estimate,
                forbid_unknown,
                base,
                &mut resolved,
            );
            settled_usage = usage;
            RawExchangeOutcome::Finalized {
                status,
                err,
                usage,
                settled: resolved,
                retry: false,
                failed: false,
                invalid: false,
                unknown_usage: true,
            }
        }
        RawHttpResult::OversizedBody => {
            let base = LlmError::plain("invalid or oversized model response");
            let (usage, err) = settle_estimate_usage(
                kind,
                hold_id,
                budget,
                step_hold,
                estimate,
                forbid_unknown,
                base,
                &mut resolved,
            );
            settled_usage = usage;
            RawExchangeOutcome::Finalized {
                status: 200,
                err,
                usage,
                settled: resolved,
                retry: false,
                failed: false,
                invalid: true,
                unknown_usage: true,
            }
        }
        RawHttpResult::CutBeforeSend { cause } => {
            let wrapped = cause.wrap(format!(
                "model request canceled before it was sent: {cause}"
            ));
            let err = release_budget_hold_flag(budget, step_hold, hold_id, wrapped, &mut resolved);
            RawExchangeOutcome::Finalized {
                status: 0,
                err,
                usage: Usage::default(),
                settled: false,
                retry: false,
                failed: false,
                invalid: false,
                unknown_usage: false,
            }
        }
        RawHttpResult::CutAfterSend { cause } => {
            let wrapped =
                cause.wrap(format!("model request canceled after it was sent: {cause}"));
            let (usage, err) = settle_estimate_usage(
                kind,
                hold_id,
                budget,
                step_hold,
                estimate,
                forbid_unknown,
                wrapped,
                &mut resolved,
            );
            settled_usage = usage;
            RawExchangeOutcome::Finalized {
                status: 0,
                err,
                usage,
                settled: resolved,
                retry: false,
                failed: false,
                invalid: false,
                unknown_usage: true,
            }
        }
        RawHttpResult::BodyReadErr { err } => {
            let cause_opt = flight_ctx.cause();
            let is_idle = cause_opt
                .as_ref()
                .map(|c| c.is_body_idle())
                .unwrap_or(false);
            let base = if is_idle {
                cause_opt.unwrap()
            } else if err.as_ref().map(|e| e.is_timeout()).unwrap_or(false) {
                LlmError::attempt_timeout()
            } else {
                LlmError::model_unavailable("model request failed")
            };
            let (usage, settled_err) = settle_estimate_usage(
                kind,
                hold_id,
                budget,
                step_hold,
                estimate,
                forbid_unknown,
                base,
                &mut resolved,
            );
            settled_usage = usage;
            RawExchangeOutcome::Finalized {
                status: 200,
                err: settled_err,
                usage,
                settled: resolved,
                retry: !forbid_unknown,
                failed: true,
                invalid: false,
                unknown_usage: true,
            }
        }
        RawHttpResult::TransportErr { err, sent } => {
            if !sent {
                let base = LlmError::model_unavailable("endpoint unreachable");
                let rel_err =
                    release_budget_hold_flag(budget, step_hold, hold_id, base, &mut resolved);
                RawExchangeOutcome::Finalized {
                    status: 0,
                    err: rel_err,
                    usage: Usage::default(),
                    settled: false,
                    retry: true,
                    failed: true,
                    invalid: false,
                    unknown_usage: false,
                }
            } else {
                let base = if err.is_timeout() {
                    LlmError::attempt_timeout()
                } else {
                    LlmError::model_unavailable("model request failed")
                };
                let (usage, settled_err) = settle_estimate_usage(
                    kind,
                    hold_id,
                    budget,
                    step_hold,
                    estimate,
                    forbid_unknown,
                    base,
                    &mut resolved,
                );
                settled_usage = usage;
                RawExchangeOutcome::Finalized {
                    status: 0,
                    err: settled_err,
                    usage,
                    settled: resolved,
                    retry: !forbid_unknown,
                    failed: true,
                    invalid: false,
                    unknown_usage: true,
                }
            }
        }
    };

    *resolved_state.lock() = (resolved, settled_usage);
    ex
}

fn wait_for_flight<T: MeteredReply>(
    ctx: &CallContext,
    done_rx: &std::sync::mpsc::Receiver<FlightResult<T>>,
    cut_handle: &CancelHandle,
    attempt_timeout: Option<Duration>,
    forbid_unknown: bool,
) -> WaitOutcome<T> {
    let deadline = match (ctx.deadline(), attempt_timeout) {
        (Some(cdl), Some(at)) => Some(cdl.min(Instant::now() + at)),
        (Some(cdl), None) => Some(cdl),
        (None, Some(at)) => Some(Instant::now() + at),
        (None, None) => None,
    };

    loop {
        if let Ok(out) = done_rx.try_recv() {
            return WaitOutcome::Completed(out);
        }
        if let Some(gave_up) = ctx.err() {
            cut_handle.cancel_with_cause(gave_up);
            if let Ok(out) = done_rx.recv() {
                return WaitOutcome::Completed(out);
            }
            return WaitOutcome::Completed(FlightResult {
                err: Some(LlmError::canceled()),
                ..FlightResult::default()
            });
        }
        if let Some(dl) = deadline {
            let now = Instant::now();
            if now >= dl {
                if let Ok(out) = done_rx.try_recv() {
                    return WaitOutcome::Completed(out);
                }
                if let Some(gave_up) = ctx.err() {
                    cut_handle.cancel_with_cause(gave_up);
                    if let Ok(out) = done_rx.recv() {
                        return WaitOutcome::Completed(out);
                    }
                }
                if forbid_unknown {
                    cut_handle.cancel_with_cause(LlmError::deadline_exceeded());
                    if let Ok(mut out) = done_rx.recv() {
                        out.retry = false;
                        return WaitOutcome::Completed(out);
                    }
                }
                return WaitOutcome::Abandoned(attempt_timeout.unwrap_or(Duration::ZERO));
            }
            let wait_slice = (dl - now).min(Duration::from_millis(5));
            match done_rx.recv_timeout(wait_slice) {
                Ok(out) => return WaitOutcome::Completed(out),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        } else {
            match done_rx.recv_timeout(Duration::from_millis(5)) {
                Ok(out) => return WaitOutcome::Completed(out),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
    }

    WaitOutcome::Completed(FlightResult {
        err: Some(LlmError::model_unavailable("flight ended unexpectedly")),
        failed: true,
        ..FlightResult::default()
    })
}

#[allow(clippy::too_many_arguments)]
fn meter_completed_exchange<T>(
    fin: RawExchangeOutcome,
    kind: &str,
    hold_id: &str,
    budget: Option<&Budget>,
    step_hold: Option<&StepHold>,
    estimate: Usage,
    forbid_unknown: bool,
    spec: &ReplyParserSpec,
    parse: fn(&ReplyParserSpec, &[u8]) -> Result<T, (T, LlmError)>,
    resolved_state: &Mutex<(bool, Usage)>,
) -> FlightResult<T>
where
    T: MeteredReply,
{
    match fin {
        RawExchangeOutcome::Finalized {
            status,
            err,
            usage,
            settled,
            retry,
            failed,
            invalid,
            unknown_usage,
        } => FlightResult {
            reply: T::default(),
            raw: Vec::new(),
            status,
            err: Some(err),
            usage,
            settled,
            retry,
            failed,
            invalid,
            unknown_usage,
        },
        RawExchangeOutcome::ReadyForParse { raw } => {
            let mut parse_res: Option<Result<T, (T, LlmError)>> = None;
            if let Err(panic_err) = recovered(|| {
                parse_res = Some(parse(spec, &raw));
                Ok(())
            }) {
                let mut resolved = false;
                let mut base_err = LlmError::plain(format!("model request failed: {panic_err}"));
                let mut settled_usage = Usage::default();
                let settle_attempt = recovered(|| {
                    let (u, e) = settle_estimate_usage(
                        kind,
                        hold_id,
                        budget,
                        step_hold,
                        estimate,
                        forbid_unknown,
                        base_err.clone(),
                        &mut resolved,
                    );
                    settled_usage = u;
                    base_err = e;
                    Ok(())
                });
                if settle_attempt.is_err() {
                    base_err = base_err.wrap(format!("{base_err}; any reservation remains held"));
                }
                *resolved_state.lock() = (resolved, settled_usage);
                return FlightResult {
                    err: Some(base_err),
                    usage: if resolved {
                        settled_usage
                    } else {
                        Usage::default()
                    },
                    settled: resolved && !hold_id.is_empty(),
                    ..FlightResult::default()
                };
            }

            let (reply, mut parse_err) = match parse_res.unwrap() {
                Ok(r) => (r, None),
                Err((partial, e)) => (partial, Some(e)),
            };

            let (usage, has_metering) = reply.metered();
            if has_metering {
                let settle_res = if hold_id.is_empty() {
                    Ok(())
                } else if let Some(b) = budget {
                    b.settle(&CallContext::background(), hold_id, usage)
                } else {
                    panic!("budget missing for held reservation");
                };

                match settle_res {
                    Ok(()) => {
                        if !hold_id.is_empty() {
                            *resolved_state.lock() = (true, usage);
                        }
                        if let Some(sh) = step_hold {
                            sh.record_settled(usage.usd + usage.cny);
                        }
                        let invalid = parse_err.is_some();
                        let raw_out = if invalid { Vec::new() } else { raw };
                        return FlightResult {
                            reply,
                            raw: raw_out,
                            status: 200,
                            err: parse_err,
                            usage,
                            settled: !hold_id.is_empty(),
                            retry: false,
                            failed: false,
                            invalid,
                            unknown_usage: false,
                        };
                    }
                    Err(settle_err) if !settle_err.is_invalid_metering() => {
                        if let Some(sh) = step_hold {
                            sh.record_unknown(sh.current_reserved());
                        }
                        return FlightResult {
                            reply,
                            raw: Vec::new(),
                            status: 200,
                            err: Some(settle_err),
                            usage,
                            settled: false,
                            retry: false,
                            failed: false,
                            invalid: false,
                            unknown_usage: true,
                        };
                    }
                    Err(settle_err) => {
                        if parse_err.is_none() {
                            parse_err = Some(settle_err);
                        }
                    }
                }
            }

            if hold_id.is_empty() {
                let invalid = parse_err.is_some();
                let mut unknown_usage = false;
                if invalid {
                    if let Some(sh) = step_hold {
                        unknown_usage = true;
                        sh.record_unknown(0.0);
                    }
                }
                return FlightResult {
                    reply,
                    raw: if invalid { Vec::new() } else { raw },
                    status: 200,
                    err: parse_err,
                    usage,
                    settled: false,
                    retry: false,
                    failed: false,
                    invalid,
                    unknown_usage,
                };
            }

            let base_err =
                parse_err.unwrap_or_else(|| LlmError::plain("model reply carries no metering"));
            let mut resolved = false;
            let (settled_usage, settled_err) = settle_estimate_usage(
                kind,
                hold_id,
                budget,
                step_hold,
                estimate,
                forbid_unknown,
                base_err,
                &mut resolved,
            );
            *resolved_state.lock() = (resolved, settled_usage);
            FlightResult {
                reply,
                raw: Vec::new(),
                status: 200,
                err: Some(settled_err),
                usage: if resolved { settled_usage } else { usage },
                settled: resolved,
                retry: false,
                failed: false,
                invalid: true,
                unknown_usage: true,
            }
        }
    }
}

fn release_budget_hold(
    budget: Option<&Budget>,
    step_hold: Option<&StepHold>,
    hold_id: &str,
    cause: LlmError,
) -> LlmError {
    let mut resolved = false;
    release_budget_hold_flag(budget, step_hold, hold_id, cause, &mut resolved)
}

fn release_budget_hold_flag(
    budget: Option<&Budget>,
    step_hold: Option<&StepHold>,
    hold_id: &str,
    cause: LlmError,
    resolved: &mut bool,
) -> LlmError {
    if hold_id.is_empty() {
        return cause;
    }
    let Some(b) = budget else {
        return cause;
    };
    match b.release(&CallContext::background(), hold_id) {
        Ok(()) => {
            *resolved = true;
            if let Some(sh) = step_hold {
                sh.record_released();
            }
            cause.wrap(format!("{cause}; reservation released"))
        }
        Err(err) => cause.wrap(format!(
            "{cause}; any reservation remains held (release failed: {err})"
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn settle_estimate_usage(
    kind: &str,
    hold_id: &str,
    budget: Option<&Budget>,
    step_hold: Option<&StepHold>,
    estimate: Usage,
    forbid_unknown: bool,
    cause: LlmError,
    resolved: &mut bool,
) -> (Usage, LlmError) {
    if hold_id.is_empty() {
        if let Some(sh) = step_hold {
            sh.record_unknown(0.0);
        }
        return (Usage::default(), cause);
    }
    let Some(b) = budget else {
        panic!("budget missing for held reservation");
    };

    let mut settlement = estimate;
    let step_reserved = step_hold.map(|sh| sh.current_reserved()).unwrap_or(0.0);
    if step_reserved > settlement.usd + settlement.cny {
        settlement.input_tokens = settlement.input_tokens.max(1);
        match kind {
            "deepseek" => {
                settlement.cny = step_reserved;
                settlement.usd = 0.0;
            }
            "jev" | "openai" => {
                settlement.usd = step_reserved;
                settlement.cny = 0.0;
            }
            _ => {}
        }
    }
    let cost = settlement.usd + settlement.cny;
    match b.settle(&CallContext::background(), hold_id, settlement) {
        Ok(()) => {
            *resolved = true;
            if let Some(sh) = step_hold {
                sh.record_unknown(cost);
            }
            if forbid_unknown || step_hold.is_some() {
                (
                    settlement,
                    cause.wrap(format!("{cause}; reservation retained in full (usage unknown)")),
                )
            } else {
                (
                    settlement,
                    cause.wrap(format!(
                        "{cause}; reservation settled at its input estimate"
                    )),
                )
            }
        }
        Err(err) => {
            if let Some(sh) = step_hold {
                sh.record_unknown(step_reserved);
            }
            (
                Usage::default(),
                cause.wrap(format!(
                    "{cause}; any reservation remains held (settlement failed: {err})"
                )),
            )
        }
    }
}
