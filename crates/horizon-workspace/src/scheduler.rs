use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tokio::sync::Notify;

pub const DEFAULT_CONSOLIDATION_WORKERS: usize = 4;
pub const MAX_CONSOLIDATION_USERS: usize = 100_000;
pub const RETRY_BASE: Duration = Duration::from_secs(30);
pub const RETRY_MAX: Duration = Duration::from_secs(10 * 60);
pub const RESERVE_PAUSE: Duration = Duration::from_secs(10 * 60);
pub const QUEUE_FULL_EVERY: Duration = Duration::from_secs(60);

pub const JOB_OK: &str = "ok";
pub const JOB_FAILED: &str = "failed";
pub const JOB_PAUSED: &str = "paused";
pub const JOB_CANCELED: &str = "canceled";
pub const JOB_OUTCOMES: [&str; 4] = [JOB_OK, JOB_FAILED, JOB_PAUSED, JOB_CANCELED];

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchedulerStatus {
    pub queued: usize,
    pub running: usize,
    #[serde(rename = "backingOff")]
    pub backing_off: usize,
    pub held: usize,
    #[serde(rename = "oldestQueued")]
    pub oldest_queued: i64,
    #[serde(rename = "maxBacklog")]
    pub max_backlog: i64,
}

#[derive(Debug, Clone)]
pub enum JobFailure {
    BackgroundReserve,
    Other(String),
}

impl std::fmt::Display for JobFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            JobFailure::BackgroundReserve => write!(f, "budget reserve"),
            JobFailure::Other(s) => write!(f, "{s}"),
        }
    }
}

pub fn job_outcome(cut: bool, err: Option<&JobFailure>) -> &'static str {
    if cut {
        return JOB_CANCELED;
    }
    match err {
        None => JOB_OK,
        Some(JobFailure::BackgroundReserve) => JOB_PAUSED,
        Some(JobFailure::Other(_)) => JOB_FAILED,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UserState {
    Idle,
    Queued,
    Running,
    BackingOff,
}

struct SchedUser {
    #[allow(dead_code)]
    key: String,
    state: UserState,
    holds: usize,
    waiters: usize,
    backlog: i64,
    added: i64,
    dirty: bool,
    measured: bool,
    failures: usize,
    retry_at: Option<Instant>,
    seq: u64,
    since: Option<Instant>,
    dirty_since: Option<Instant>,
}

#[derive(Clone)]
struct RetryEntry {
    retry_at: Instant,
    seq: u64,
    key: String,
}

impl PartialEq for RetryEntry {
    fn eq(&self, other: &Self) -> bool {
        self.retry_at == other.retry_at && self.seq == other.seq
    }
}
impl Eq for RetryEntry {}
impl PartialOrd for RetryEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for RetryEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .retry_at
            .cmp(&self.retry_at)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

struct SchedulerInner {
    users: HashMap<String, SchedUser>,
    measured: HashSet<String>,
    queue: VecDeque<String>,
    retries: BinaryHeap<RetryEntry>,
    running: usize,
    retry_seq: u64,
    started: bool,
    stopped: bool,
    draining: bool,
    full_logged: Option<Instant>,
}

pub type JobFuture = Pin<Box<dyn Future<Output = (i64, Option<JobFailure>)> + Send>>;
pub type RunJobFn = Arc<dyn Fn(String, tokio_util_cancel::CancelToken) -> JobFuture + Send + Sync>;

pub mod tokio_util_cancel {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use tokio::sync::Notify;

    #[derive(Clone, Default)]
    pub struct CancelToken {
        cancelled: Arc<AtomicBool>,
        notify: Arc<Notify>,
    }

    impl CancelToken {
        pub fn new() -> Self {
            Self::default()
        }

        pub fn cancel(&self) {
            if !self.cancelled.swap(true, Ordering::SeqCst) {
                self.notify.notify_waiters();
            }
        }

        pub fn is_cancelled(&self) -> bool {
            self.cancelled.load(Ordering::SeqCst)
        }

        pub async fn cancelled(&self) {
            loop {
                let notified = self.notify.notified();
                if self.is_cancelled() {
                    return;
                }
                notified.await;
            }
        }
    }
}

use tokio_util_cancel::CancelToken;

pub struct Scheduler {
    workers: usize,
    max_users: usize,
    run_job: RunJobFn,
    log_fn: Arc<dyn Fn(String) + Send + Sync>,
    now_fn: Arc<dyn Fn() -> Instant + Send + Sync>,
    jitter_fn: Arc<dyn Fn() -> f64 + Send + Sync>,
    job_done: Option<Arc<dyn Fn(&'static str) + Send + Sync>>,
    inner: Mutex<SchedulerInner>,
    changed: Notify,
}

pub fn short_key(key: &str) -> &str {
    &key[..key.len().min(8)]
}

pub fn retry_delay(failures: usize, jitter: f64) -> Duration {
    let delay = if failures <= 10 {
        let shift = failures.saturating_sub(1) as u32;
        RETRY_BASE.saturating_mul(1u32 << shift)
    } else {
        RETRY_MAX
    };
    let jittered_secs = (delay.as_secs_f64() * (0.8 + 0.4 * jitter)).round();
    let max_secs = (RETRY_MAX.as_secs_f64() * (0.8 + 0.2 * jitter)).round();
    Duration::from_secs_f64(jittered_secs.min(max_secs).max(0.0))
}

impl Scheduler {
    pub fn new(
        workers: usize,
        max_users: usize,
        run_job: RunJobFn,
        log_fn: Arc<dyn Fn(String) + Send + Sync>,
        job_done: Option<Arc<dyn Fn(&'static str) + Send + Sync>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            workers: workers.max(1),
            max_users,
            run_job,
            log_fn,
            now_fn: Arc::new(Instant::now),
            jitter_fn: Arc::new(|| {
                let b = uuid::Uuid::new_v4().into_bytes();
                let u = u64::from_le_bytes(b[0..8].try_into().unwrap());
                (u as f64) / ((u64::MAX as f64) + 1.0)
            }),
            job_done,
            inner: Mutex::new(SchedulerInner {
                users: HashMap::new(),
                measured: HashSet::new(),
                queue: VecDeque::new(),
                retries: BinaryHeap::new(),
                running: 0,
                retry_seq: 0,
                started: false,
                stopped: false,
                draining: false,
                full_logged: None,
            }),
            changed: Notify::new(),
        })
    }

    fn active_locked(g: &SchedulerInner) -> usize {
        g.queue.len() + g.running + g.retries.len()
    }

    fn enqueue_locked(g: &mut SchedulerInner, key: &str) {
        if let Some(u) = g.users.get_mut(key) {
            u.state = UserState::Queued;
            g.queue.push_back(key.to_string());
        }
    }

    fn forget_locked(g: &mut SchedulerInner, key: &str) {
        let remove = if let Some(u) = g.users.get(key) {
            u.state == UserState::Idle && u.holds == 0 && u.waiters == 0 && u.backlog <= 0
        } else {
            false
        };
        if remove {
            g.users.remove(key);
        }
    }

    pub fn notify(&self, key: &str, added_chars: i64) {
        let now = (self.now_fn)();
        let mut log_msg = None;
        {
            let mut g = self.inner.lock();
            let is_idle_or_new = g
                .users
                .get(key)
                .map(|u| u.state == UserState::Idle)
                .unwrap_or(true);
            if is_idle_or_new && Self::active_locked(&g) >= self.max_users {
                let should_log = g
                    .full_logged
                    .map(|t| now.saturating_duration_since(t) >= QUEUE_FULL_EVERY)
                    .unwrap_or(true);
                if should_log {
                    g.full_logged = Some(now);
                    log_msg = Some(format!(
                        "consolidation queue full: {} users have work; dropped a notification (user {})",
                        self.max_users,
                        short_key(key)
                    ));
                }
            } else {
                let u = g.users.entry(key.to_string()).or_insert_with(|| SchedUser {
                    key: key.to_string(),
                    state: UserState::Idle,
                    holds: 0,
                    waiters: 0,
                    backlog: 0,
                    added: 0,
                    dirty: false,
                    measured: false,
                    failures: 0,
                    retry_at: None,
                    seq: 0,
                    since: None,
                    dirty_since: None,
                });
                u.backlog += added_chars;
                match u.state {
                    UserState::Idle => {
                        u.since = Some(now);
                        Self::enqueue_locked(&mut g, key);
                    }
                    UserState::Running => {
                        u.added += added_chars;
                        if !u.dirty {
                            u.dirty = true;
                            u.dirty_since = Some(now);
                        }
                    }
                    _ => {}
                }
                self.changed.notify_waiters();
            }
        }
        if let Some(msg) = log_msg {
            (self.log_fn)(msg);
        }
    }

    pub async fn wait_backlog(
        &self,
        cancel: &CancelToken,
        key: &str,
        limit: i64,
    ) -> Result<(), &'static str> {
        let now = (self.now_fn)();
        {
            let mut g = self.inner.lock();
            let Some(u) = g.users.get_mut(key) else {
                return Ok(());
            };
            u.waiters += 1;
        }
        let result = async {
            loop {
                let notified = self.changed.notified();
                let mut wake_workers = false;
                {
                    let mut g = self.inner.lock();
                    if cancel.is_cancelled() {
                        return Err("context canceled");
                    }
                    let Some(u) = g.users.get(key) else {
                        return Ok(());
                    };
                    if u.backlog <= limit
                        || u.state == UserState::BackingOff
                        || g.stopped
                        || g.draining
                    {
                        return Ok(());
                    }
                    if u.state == UserState::Idle {
                        if Self::active_locked(&g) >= self.max_users {
                            return Ok(());
                        }
                        if let Some(um) = g.users.get_mut(key) {
                            um.since = Some(now);
                        }
                        Self::enqueue_locked(&mut g, key);
                        wake_workers = true;
                    }
                }
                if wake_workers {
                    self.changed.notify_waiters();
                }
                tokio::select! {
                    _ = notified => {}
                    _ = cancel.cancelled() => return Err("context canceled"),
                }
            }
        }
        .await;

        let mut g = self.inner.lock();
        if let Some(u) = g.users.get_mut(key) {
            u.waiters = u.waiters.saturating_sub(1);
        }
        Self::forget_locked(&mut g, key);
        result
    }

    pub fn hold(self: &Arc<Self>, key: &str) -> impl FnOnce() {
        {
            let mut g = self.inner.lock();
            let u = g.users.entry(key.to_string()).or_insert_with(|| SchedUser {
                key: key.to_string(),
                state: UserState::Idle,
                holds: 0,
                waiters: 0,
                backlog: 0,
                added: 0,
                dirty: false,
                measured: false,
                failures: 0,
                retry_at: None,
                seq: 0,
                since: None,
                dirty_since: None,
            });
            u.holds += 1;
        }
        let sched = Arc::clone(self);
        let key_owned = key.to_string();
        move || {
            let mut g = sched.inner.lock();
            if let Some(u) = g.users.get_mut(&key_owned) {
                u.holds = u.holds.saturating_sub(1);
            }
            Self::forget_locked(&mut g, &key_owned);
            drop(g);
            sched.changed.notify_waiters();
        }
    }

    pub fn yielding(&self, key: &str) -> bool {
        let g = self.inner.lock();
        g.draining || g.users.get(key).map(|u| u.holds > 0).unwrap_or(false)
    }

    pub fn drain(&self) {
        let mut g = self.inner.lock();
        g.draining = true;
        drop(g);
        self.changed.notify_waiters();
    }

    pub async fn wait_drained(&self, timeout: Duration) -> Result<(), String> {
        self.drain();
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let notified = self.changed.notified();
            if self.running_jobs() == 0 {
                return Ok(());
            }
            tokio::select! {
                _ = notified => {}
                _ = tokio::time::sleep_until(deadline) => {
                    return Err(format!("consolidation jobs still running: {}", self.running_jobs()));
                }
            }
        }
    }

    pub fn running_jobs(&self) -> usize {
        self.inner.lock().running
    }

    pub fn status(&self) -> SchedulerStatus {
        let now = (self.now_fn)();
        let g = self.inner.lock();
        let mut st = SchedulerStatus {
            queued: g.queue.len(),
            running: g.running,
            backing_off: g.retries.len(),
            held: 0,
            oldest_queued: 0,
            max_backlog: 0,
        };
        for u in g.users.values() {
            if u.holds > 0 {
                st.held += 1;
            }
            if u.backlog > st.max_backlog {
                st.max_backlog = u.backlog;
            }
            if u.state != UserState::Idle {
                if let Some(since) = u.since {
                    let age = now.saturating_duration_since(since).as_nanos() as i64;
                    if age > st.oldest_queued {
                        st.oldest_queued = age;
                    }
                }
            }
        }
        st
    }

    pub fn state_of(&self, key: &str) -> (&'static str, usize) {
        let g = self.inner.lock();
        let Some(u) = g.users.get(key) else {
            return ("", 0);
        };
        let state = match u.state {
            UserState::Queued => "queued",
            UserState::Running => "running",
            UserState::BackingOff => "backing-off",
            UserState::Idle => {
                if u.holds > 0 {
                    "held"
                } else {
                    ""
                }
            }
        };
        (state, u.failures)
    }

    pub fn backlog(&self, key: &str) -> Option<i64> {
        let g = self.inner.lock();
        let u = g.users.get(key)?;
        if !u.measured {
            return None;
        }
        Some(u.backlog)
    }

    pub fn measured(&self, key: &str, chars: i64) {
        let mut g = self.inner.lock();
        let Some(u) = g.users.get_mut(key) else {
            return;
        };
        if u.measured || u.state == UserState::Running {
            return;
        }
        u.backlog = chars;
        u.measured = true;
        g.measured.insert(key.to_string());
        drop(g);
        self.changed.notify_waiters();
    }

    pub fn has_measured(&self, key: &str) -> bool {
        self.inner.lock().measured.contains(key)
    }

    pub async fn run(self: &Arc<Self>, cancel: CancelToken) -> Result<(), &'static str> {
        {
            let mut g = self.inner.lock();
            if g.started {
                return Err("the consolidation scheduler is already running");
            }
            g.started = true;
            g.stopped = false;
        }
        let mut handles = Vec::with_capacity(self.workers);
        for _ in 0..self.workers {
            let sched = Arc::clone(self);
            let worker_cancel = cancel.clone();
            handles.push(tokio::spawn(async move {
                sched.work(worker_cancel).await;
            }));
        }
        for h in handles {
            let _ = h.await;
        }
        {
            let mut g = self.inner.lock();
            g.started = false;
            g.stopped = true;
        }
        self.changed.notify_waiters();
        Ok(())
    }

    async fn work(&self, cancel: CancelToken) {
        while let Some(key) = self.next_user(&cancel).await {
            let (backlog, err) = (self.run_job)(key.clone(), cancel.clone()).await;
            self.finish(&cancel, &key, backlog, err);
        }
    }

    async fn next_user(&self, cancel: &CancelToken) -> Option<String> {
        while !cancel.is_cancelled() {
            let notified = self.changed.notified();
            let now = (self.now_fn)();
            let wait_dur = {
                let mut g = self.inner.lock();
                if g.draining {
                    return None;
                }
                while let Some(top) = g.retries.peek() {
                    if top.retry_at <= now {
                        let entry = g.retries.pop().unwrap();
                        if let Some(u) = g.users.get(&entry.key) {
                            if u.state == UserState::BackingOff && u.seq == entry.seq {
                                Self::enqueue_locked(&mut g, &entry.key);
                            }
                        }
                    } else {
                        break;
                    }
                }
                let mut chosen_idx = None;
                for (i, key) in g.queue.iter().enumerate() {
                    let unheld = g.users.get(key).map(|u| u.holds == 0).unwrap_or(false);
                    if unheld {
                        chosen_idx = Some(i);
                        break;
                    }
                }
                if let Some(idx) = chosen_idx {
                    let key = g.queue.remove(idx).unwrap();
                    if let Some(u) = g.users.get_mut(&key) {
                        u.state = UserState::Running;
                        u.added = 0;
                        u.dirty = false;
                        u.dirty_since = None;
                    }
                    g.running += 1;
                    return Some(key);
                }
                g.retries
                    .peek()
                    .map(|top| top.retry_at.saturating_duration_since(now))
            };
            match wait_dur {
                Some(d) if !d.is_zero() => {
                    tokio::select! {
                        _ = cancel.cancelled() => return None,
                        _ = notified => {}
                        _ = tokio::time::sleep(d) => {}
                    }
                }
                Some(_) => {
                    tokio::task::yield_now().await;
                }
                None => {
                    tokio::select! {
                        _ = cancel.cancelled() => return None,
                        _ = notified => {}
                    }
                }
            }
        }
        None
    }

    fn finish(&self, cancel: &CancelToken, key: &str, backlog: i64, err: Option<JobFailure>) {
        let now = (self.now_fn)();
        let jitter = (self.jitter_fn)();
        let cut = cancel.is_cancelled();
        if let Some(cb) = &self.job_done {
            cb(job_outcome(cut, err.as_ref()));
        }
        let mut line = None;
        {
            let mut g = self.inner.lock();
            g.running = g.running.saturating_sub(1);
            if backlog >= 0 {
                if let Some(u) = g.users.get_mut(key) {
                    u.backlog = backlog + u.added;
                    u.measured = true;
                }
                g.measured.insert(key.to_string());
            }
            let mut next_seq = 0u64;
            if err.is_some() && !cut {
                g.retry_seq += 1;
                next_seq = g.retry_seq;
            }
            let mut enqueue = false;
            let mut push_retry = None;
            if let Some(u) = g.users.get_mut(key) {
                u.added = 0;
                if cut {
                    enqueue = true;
                } else if let Some(failure) = &err {
                    u.failures += 1;
                    let (delay, msg) = match failure {
                        JobFailure::BackgroundReserve => (
                            RESERVE_PAUSE,
                            format!("consolidation paused: budget reserve (user {})", short_key(key)),
                        ),
                        JobFailure::Other(_) => {
                            let d = retry_delay(u.failures, jitter);
                            let secs = d.as_secs_f64().round() as u64;
                            (
                                d,
                                format!("consolidation retries in {}s (user {})", secs, short_key(key)),
                            )
                        }
                    };
                    line = Some(msg);
                    let retry_at = now + delay;
                    u.state = UserState::BackingOff;
                    u.retry_at = Some(retry_at);
                    u.seq = next_seq;
                    push_retry = Some(RetryEntry {
                        retry_at,
                        seq: next_seq,
                        key: key.to_string(),
                    });
                } else {
                    u.failures = 0;
                    if u.dirty {
                        u.since = u.dirty_since;
                        enqueue = true;
                    } else {
                        u.state = UserState::Idle;
                        u.since = None;
                    }
                }
                u.dirty = false;
                u.dirty_since = None;
            }
            if enqueue {
                Self::enqueue_locked(&mut g, key);
            }
            if let Some(entry) = push_retry {
                g.retries.push(entry);
            }
            Self::forget_locked(&mut g, key);
        }
        self.changed.notify_waiters();
        if let Some(msg) = line {
            (self.log_fn)(msg);
        }
    }
}
