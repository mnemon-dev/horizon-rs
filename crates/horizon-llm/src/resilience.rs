use crate::budget::{reservation_for_kind, Budget};
use crate::context::{CallClass, CallContext, CancelHandle};
use crate::errors::LlmError;
use crate::models::{
    AttemptEvent, OUTCOME_BREAKER_OPEN, OUTCOME_BUDGET, OUTCOME_BULKHEAD_FULL, OUTCOME_FAILED,
    OUTCOME_INVALID, OUTCOME_OK, OUTCOME_REJECTED, OUTCOME_RETRYABLE, OUTCOME_THROTTLED,
};
use crate::provider::{is_loopback_host, ModelConfig, Provider};
use crate::step_hold::StepHold;
use chrono::DateTime;
use horizon_safety::{recovered, sha256_hex_bytes, Usage};
use parking_lot::Mutex;
use reqwest::Url;
use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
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
        && !config.test_endpoint.contains([' ', '\t', '\r', '\n', '?', '#', '@'])
        && Url::parse(&config.test_endpoint)
            .ok()
            .map(|u| {
                u.scheme() == "http"
                    && u.username().is_empty()
                    && u.password().is_none()
                    && u.query().is_none()
                    && u.fragment().is_none()
                    && u.host_str().map(is_loopback_host).unwrap_or(false)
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

pub(crate) fn parse_retry_after(header: &str, now_unix_ms: i64) -> Duration {
    let trimmed = header.trim();
    if trimmed.is_empty() {
        return Duration::ZERO;
    }
    if let Ok(seconds) = trimmed.parse::<i64>() {
        let clamped = seconds.clamp(0, 86_400) as u64;
        return Duration::from_secs(clamped);
    }
    // Parse RFC 2822 / RFC 1123 HTTP-date
    if let Ok(dt) = DateTime::parse_from_rfc2822(trimmed) {
        let target_ms = dt.timestamp_millis();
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
    trips: AtomicI64,
}

impl Breaker {
    pub fn new() -> Self {
        Self {
            phase: Mutex::new(BreakerPhase::Closed {
                consecutive_failures: 0,
            }),
            trips: AtomicI64::new(0),
        }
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
                            until: Instant::now() + BREAKER_DELAY,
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
                        until: Instant::now() + BREAKER_DELAY,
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
        let sec = Self::now_sec();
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
        let sec = Self::now_sec();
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
            if sec - s.second < (RETRY_WINDOW as i64) {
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
        || p.budget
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
        if let Some(err) = ctx.err() {
            policies_err = Some(err);
            break;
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
        let mut cause = LlmError::breaker_open();
        if !hold_id.is_empty() {
            cause = release_budget_hold(
                p.budget.as_deref(),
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
    let budget = p.budget.clone();
    let tracker = Arc::clone(&p.tracker);
    let forbid_unknown = no_unknown_retry || step_hold_opt.is_some();

    let parser_spec = p.parser_spec();
    let (done_tx, done_rx) = std::sync::mpsc::sync_channel::<FlightResult<T>>(1);
    let flight_cut = cut_handle.clone();
    let flight_budget = budget.clone();
    let flight_step_hold = step_hold_opt.clone();
    let flight_hold_id = hold_id.clone();
    let flight_kind = kind.clone();

    llm_runtime().spawn(async move {
        let outcome = run_http_exchange(
            client,
            conn_sem,
            target,
            body_vec,
            key_env,
            cred,
            idle,
            flight_ctx.clone(),
            flight_cut.clone(),
        )
        .await;

        let settled_outcome = finalize_raw_exchange(
            outcome,
            &flight_kind,
            &flight_hold_id,
            flight_budget.as_deref(),
            flight_step_hold.as_deref(),
            estimate,
            forbid_unknown,
            &flight_ctx,
            &tracker,
        );

        let metered_res = meter_completed_exchange(
            settled_outcome,
            &flight_kind,
            &flight_hold_id,
            flight_budget.as_deref(),
            flight_step_hold.as_deref(),
            estimate,
            forbid_unknown,
            &parser_spec,
            parse,
        );

        tracker.untrack(track_id);
        drop(permit);
        tracker.finish();
        let _ = done_tx.send(metered_res);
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
                    "model unavailable: attempt timed out after {}s; its request runs on",
                    timeout_dur.as_secs_f64()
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
    match &p.budget {
        Some(b) => b.reserve_within(ctx, &p.config.kind, hash, amount, share, estimate),
        None => Ok(String::new()),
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
) -> RawHttpResult {
    if let Some(cause) = flight_ctx.cause() {
        return RawHttpResult::CutBeforeSend { cause };
    }

    let _conn_permit = tokio::select! {
        cause = flight_ctx.done() => {
            return RawHttpResult::CutBeforeSend { cause };
        }
        perm = conn_sem.acquire_owned() => {
            match perm {
                Ok(p) => p,
                Err(_) => return RawHttpResult::CutBeforeSend { cause: LlmError::provider_closed() },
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
            return RawHttpResult::CutAfterSend { cause };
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
                        RawHttpResult::CutAfterSend { cause }
                    } else {
                        RawHttpResult::CutBeforeSend { cause }
                    };
                }
            }
            return RawHttpResult::TransportErr { err, sent };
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
        return RawHttpResult::Non2xx {
            status,
            retry_after,
        };
    }

    if status != 200 {
        return RawHttpResult::Non200Ok { status };
    }

    let mut raw = Vec::new();
    loop {
        let next_chunk = if idle > Duration::ZERO {
            tokio::select! {
                cause = flight_ctx.done() => {
                    if cause.is_body_idle() {
                        return RawHttpResult::BodyReadErr { err: None };
                    }
                    return RawHttpResult::CutAfterSend { cause };
                }
                timed = tokio::time::timeout(idle, resp.chunk()) => {
                    match timed {
                        Ok(c) => c,
                        Err(_) => {
                            let idle_err = LlmError::body_idle(&format!("{}s", idle.as_secs()));
                            flight_cut.cancel_with_cause(idle_err);
                            return RawHttpResult::BodyReadErr { err: None };
                        }
                    }
                }
            }
        } else {
            tokio::select! {
                cause = flight_ctx.done() => return RawHttpResult::CutAfterSend { cause },
                c = resp.chunk() => c,
            }
        };

        match next_chunk {
            Ok(Some(bytes)) => {
                raw.extend_from_slice(&bytes);
                if raw.len() > MAX_REPLY_BYTES {
                    return RawHttpResult::OversizedBody;
                }
            }
            Ok(None) => break,
            Err(err) => {
                if let Some(cause) = flight_ctx.cause() {
                    if !cause.is_body_idle() {
                        return RawHttpResult::CutAfterSend { cause };
                    }
                }
                return RawHttpResult::BodyReadErr { err: Some(err) };
            }
        }
    }

    RawHttpResult::Ok200 { raw }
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
    tracker: &FlightTracker,
) -> RawExchangeOutcome {
    let mut resolved = false;
    let ex = match outcome {
        RawHttpResult::Ok200 { raw } => {
            // NOTE: if caller abandoned waiting, `meter_completed_exchange` won't run on caller thread!
            //Wait — what if an abandoned request receives HTTP 200?!
            //Let's handle abandoned HTTP 200 settlement safely right below if receiver is dropped, OR extract envelope usage right here if needed!
            return RawExchangeOutcome::ReadyForParse { raw };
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

    if let RawExchangeOutcome::Finalized { err, .. } = &ex {
        if err.is_provider_closed() {
            tracker.cut_by_close.fetch_add(1, Ordering::SeqCst);
            if !hold_id.is_empty() && !resolved {
                tracker.held_by_close.fetch_add(1, Ordering::SeqCst);
            }
        }
    }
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
                let (_, settled_err) = settle_estimate_usage(
                    kind,
                    hold_id,
                    budget,
                    step_hold,
                    estimate,
                    forbid_unknown,
                    LlmError::plain(format!("model request failed: {panic_err}")),
                    &mut resolved,
                );
                return FlightResult {
                    err: Some(settled_err),
                    settled: resolved,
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
                    Ok(())
                };

                match settle_res {
                    Ok(()) => {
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
        return (Usage::default(), cause);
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
