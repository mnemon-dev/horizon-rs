use std::collections::BTreeMap;
use std::fmt::Write as FmtWrite;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;

use crate::scheduler::{SchedulerStatus, JOB_OUTCOMES};

pub const ROUTE_ADD: &str = "add";
pub const ROUTE_SEARCH: &str = "search";
pub const ROUTE_HEALTH: &str = "health";
pub const ROUTE_OTHER: &str = "other";
pub const ROUTE_NAMES: [&str; 4] = [ROUTE_ADD, ROUTE_SEARCH, ROUTE_HEALTH, ROUTE_OTHER];

pub const LATENCY_BUCKETS: &[f64] = &[
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0,
];
pub const ITEMS_BUCKETS: &[f64] = &[0.0, 1.0, 5.0, 10.0, 20.0, 30.0, 50.0, 75.0, 100.0];
pub const CHARS_BUCKETS: &[f64] = &[
    0.0, 1000.0, 5000.0, 10000.0, 20000.0, 40000.0, 80000.0, 160000.0, 240000.0,
];

pub const BATCH_FOLDED: usize = 0;
pub const BATCH_DEFERRED: usize = 1;
pub const BATCH_DROPPED: usize = 2;
pub const BATCH_OUTCOME_NAMES: [&str; 3] = ["folded", "deferred", "dropped"];

const WINDOW_MINUTES: usize = 10;

pub struct SearchWindow {
    now_unix: Arc<dyn Fn() -> i64 + Send + Sync>,
    inner: Mutex<SearchWindowInner>,
}

struct SearchWindowInner {
    minute: [i64; WINDOW_MINUTES],
    served: [i64; WINDOW_MINUTES],
    partially: [i64; WINDOW_MINUTES],
}

impl Default for SearchWindow {
    fn default() -> Self {
        Self::new(Arc::new(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs() as i64
        }))
    }
}

impl SearchWindow {
    pub fn new(now_unix: Arc<dyn Fn() -> i64 + Send + Sync>) -> Self {
        Self {
            now_unix,
            inner: Mutex::new(SearchWindowInner {
                minute: [0; WINDOW_MINUTES],
                served: [0; WINDOW_MINUTES],
                partially: [0; WINDOW_MINUTES],
            }),
        }
    }

    fn bucket_locked(&self, g: &mut SearchWindowInner) -> (usize, i64) {
        let minute = (self.now_unix)() / 60;
        let idx = minute.rem_euclid(WINDOW_MINUTES as i64) as usize;
        if g.minute[idx] != minute {
            g.minute[idx] = minute;
            g.served[idx] = 0;
            g.partially[idx] = 0;
        }
        (idx, minute)
    }

    pub fn answered(&self) {
        let mut g = self.inner.lock();
        let (idx, _) = self.bucket_locked(&mut g);
        g.served[idx] += 1;
    }

    pub fn partly_degraded(&self) {
        let mut g = self.inner.lock();
        let (idx, _) = self.bucket_locked(&mut g);
        g.partially[idx] += 1;
    }

    pub fn totals(&self) -> (i64, i64) {
        let mut g = self.inner.lock();
        let (_, now) = self.bucket_locked(&mut g);
        let mut answered = 0;
        let mut partially = 0;
        for i in 0..WINDOW_MINUTES {
            if now - g.minute[i] < WINDOW_MINUTES as i64 {
                answered += g.served[i];
                partially += g.partially[i];
            }
        }
        (answered, partially)
    }
}

#[derive(Default)]
pub struct LabeledTotals {
    counts: Mutex<BTreeMap<String, i64>>,
}

impl LabeledTotals {
    pub fn add(&self, label: &str, n: i64) {
        if n == 0 {
            return;
        }
        *self.counts.lock().entry(label.to_string()).or_insert(0) += n;
    }

    pub fn snapshot(&self) -> BTreeMap<String, i64> {
        self.counts.lock().clone()
    }
}

#[derive(Default)]
pub struct LabeledFloats {
    counts: Mutex<BTreeMap<String, f64>>,
}

impl LabeledFloats {
    pub fn add(&self, label: impl Into<String>, v: f64) {
        if v == 0.0 {
            return;
        }
        *self.counts.lock().entry(label.into()).or_insert(0.0) += v;
    }

    pub fn ensure(&self, label: impl Into<String>) {
        self.counts.lock().entry(label.into()).or_insert(0.0);
    }

    pub fn snapshot(&self) -> BTreeMap<String, f64> {
        self.counts.lock().clone()
    }
}

#[derive(Clone)]
pub struct HistogramData {
    pub buckets: &'static [f64],
    pub counts: Vec<u64>,
    pub count: u64,
    pub sum: f64,
}

impl HistogramData {
    pub fn new(buckets: &'static [f64]) -> Self {
        Self {
            buckets,
            counts: vec![0; buckets.len()],
            count: 0,
            sum: 0.0,
        }
    }

    pub fn observe(&mut self, value: f64) {
        for (i, &bound) in self.buckets.iter().enumerate() {
            if value <= bound {
                self.counts[i] += 1;
            }
        }
        self.count += 1;
        self.sum += value;
    }
}

pub struct HistogramVec {
    buckets: &'static [f64],
    series: Mutex<BTreeMap<String, HistogramData>>,
}

impl HistogramVec {
    pub fn new(buckets: &'static [f64]) -> Self {
        Self {
            buckets,
            series: Mutex::new(BTreeMap::new()),
        }
    }

    pub fn observe(&self, key: impl Into<String>, value: f64) {
        self.series
            .lock()
            .entry(key.into())
            .or_insert_with(|| HistogramData::new(self.buckets))
            .observe(value);
    }

    pub fn snapshot(&self) -> BTreeMap<String, HistogramData> {
        self.series.lock().clone()
    }
}

pub struct ScrapedBudget {
    pub kind: String,
    pub spent: f64,
    pub held: f64,
    pub cap: f64,
}

pub struct ScrapedState {
    pub queue: SchedulerStatus,
    pub lag_bound: i64,
    pub open_stores: usize,
    pub breakers: BTreeMap<String, bool>,
    pub budgets: Vec<ScrapedBudget>,
    pub stores_scan: Option<(usize, i64)>,
}

pub struct Metrics {
    pub adds: AtomicI64,
    pub searches: AtomicI64,
    pub degraded: AtomicI64,
    pub partial: AtomicI64,
    pub batches: [AtomicI64; 3],
    pub active: AtomicI64,
    pub link_fallbacks: AtomicI64,
    pub add_outran: AtomicI64,
    pub no_evidence: AtomicI64,
    pub admin_auth_failures: AtomicI64,

    pub recent: SearchWindow,

    pub requests: LabeledTotals,
    pub duration: HistogramVec,
    pub in_flight: LabeledTotals,
    pub shed: LabeledTotals,
    pub partial_stages: LabeledTotals,
    pub masked_values: LabeledTotals,
    pub attempts: LabeledTotals,
    pub attempt_seconds: HistogramVec,
    pub retries: LabeledTotals,
    pub jobs: LabeledTotals,
    pub model_spend: LabeledFloats,
    pub model_tokens: LabeledFloats,

    pub delivered_items: Mutex<HistogramData>,
    pub delivered_chars: Mutex<HistogramData>,
    pub flush_seconds: Mutex<HistogramData>,

    pub messages: LabeledTotals,
    pub reading: LabeledTotals,
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

impl Metrics {
    pub fn new() -> Self {
        let m = Self {
            adds: AtomicI64::new(0),
            searches: AtomicI64::new(0),
            degraded: AtomicI64::new(0),
            partial: AtomicI64::new(0),
            batches: [AtomicI64::new(0), AtomicI64::new(0), AtomicI64::new(0)],
            active: AtomicI64::new(0),
            link_fallbacks: AtomicI64::new(0),
            add_outran: AtomicI64::new(0),
            no_evidence: AtomicI64::new(0),
            admin_auth_failures: AtomicI64::new(0),
            recent: SearchWindow::default(),
            requests: LabeledTotals::default(),
            duration: HistogramVec::new(LATENCY_BUCKETS),
            in_flight: LabeledTotals::default(),
            shed: LabeledTotals::default(),
            partial_stages: LabeledTotals::default(),
            masked_values: LabeledTotals::default(),
            attempts: LabeledTotals::default(),
            attempt_seconds: HistogramVec::new(LATENCY_BUCKETS),
            retries: LabeledTotals::default(),
            jobs: LabeledTotals::default(),
            model_spend: LabeledFloats::default(),
            model_tokens: LabeledFloats::default(),
            delivered_items: Mutex::new(HistogramData::new(ITEMS_BUCKETS)),
            delivered_chars: Mutex::new(HistogramData::new(CHARS_BUCKETS)),
            flush_seconds: Mutex::new(HistogramData::new(LATENCY_BUCKETS)),
            messages: LabeledTotals::default(),
            reading: LabeledTotals::default(),
        };
        for r in ROUTE_NAMES {
            m.in_flight.counts.lock().insert(r.to_string(), 0);
        }
        for r in [ROUTE_ADD, ROUTE_SEARCH] {
            m.shed.counts.lock().insert(r.to_string(), 0);
        }
        for o in JOB_OUTCOMES {
            m.jobs.counts.lock().insert(o.to_string(), 0);
        }
        m
    }

    pub fn begin_request(&self, route: &str) {
        self.in_flight.add(route, 1);
        self.active.fetch_add(1, Ordering::Relaxed);
    }

    pub fn end_request(&self, route: &str, code: u16, elapsed: Duration) {
        self.in_flight.add(route, -1);
        self.active.fetch_sub(1, Ordering::Relaxed);
        self.requests.add(&format!("{route}\0{code}"), 1);
        self.duration.observe(route.to_string(), elapsed.as_secs_f64());
    }

    pub fn search_answered(&self) {
        self.searches.fetch_add(1, Ordering::Relaxed);
        self.recent.answered();
    }

    pub fn search_degraded(&self) -> i64 {
        self.degraded.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub fn search_partly_degraded(&self, stages: &[String]) -> i64 {
        for stage in stages {
            self.partial_stages.add(stage, 1);
        }
        self.recent.partly_degraded();
        self.partial.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub fn job_done(&self, outcome: &str) {
        self.jobs.add(outcome, 1);
    }

    pub fn record_model_attempt(
        &self,
        kind: &str,
        class: &str,
        outcome: &str,
        duration: Duration,
        retried: bool,
        input_tokens: i64,
        cached_tokens: i64,
        output_tokens: i64,
        spend: f64,
    ) {
        self.attempts
            .add(&format!("{kind}\0{class}\0{outcome}"), 1);
        if input_tokens > 0 || output_tokens > 0 {
            self.model_spend
                .add(format!("{kind}\0{class}"), spend);
            self.model_tokens
                .add(format!("{kind}\0{class}\0input"), input_tokens as f64);
            self.model_tokens
                .add(format!("{kind}\0{class}\0cached"), cached_tokens as f64);
            self.model_tokens
                .add(format!("{kind}\0{class}\0output"), output_tokens as f64);
        }
        if matches!(outcome, "breaker-open" | "bulkhead-full" | "budget") {
            return;
        }
        self.attempt_seconds
            .observe(format!("{kind}\0{class}"), duration.as_secs_f64());
        if retried {
            self.retries.add(kind, 1);
        }
    }

    pub fn render_prometheus(&self, state: &ScrapedState) -> String {
        let mut out = String::with_capacity(8192);

        write_counter(
            &mut out,
            "mnemon_aml_search_degraded_total",
            "Searches answered by the raw ranking because the memory read failed.",
            &[("", self.degraded.load(Ordering::Relaxed) as f64)],
        );
        write_counter(
            &mut out,
            "mnemon_aml_consolidation_link_fallbacks_total",
            "Batches linked without JEV because JEV failed.",
            &[("", self.link_fallbacks.load(Ordering::Relaxed) as f64)],
        );
        write_counter(
            &mut out,
            "mnemon_aml_add_outran_total",
            "Adds that waited out their window for consolidation and answered anyway.",
            &[("", self.add_outran.load(Ordering::Relaxed) as f64)],
        );
        write_counter(
            &mut out,
            "mnemon_aml_search_no_evidence_total",
            "Searches whose read, run whole, found nothing the reply needs.",
            &[("", self.no_evidence.load(Ordering::Relaxed) as f64)],
        );
        write_counter(
            &mut out,
            "mnemon_aml_admin_auth_failures_total",
            "Admin requests refused with 401.",
            &[("", self.admin_auth_failures.load(Ordering::Relaxed) as f64)],
        );

        let batch_series: Vec<(String, f64)> = BATCH_OUTCOME_NAMES
            .iter()
            .enumerate()
            .map(|(idx, name)| {
                (
                    format!("outcome={}", prom_quote(name)),
                    self.batches[idx].load(Ordering::Relaxed) as f64,
                )
            })
            .collect();
        write_counter_owned(
            &mut out,
            "mnemon_aml_consolidation_batches_total",
            "Batches of records by outcome.",
            &batch_series,
        );

        let req_series: Vec<(String, f64)> = self
            .requests
            .snapshot()
            .into_iter()
            .filter_map(|(k, v)| {
                let (route, code) = k.split_once('\0')?;
                Some((
                    format!("route={},code={}", prom_quote(route), prom_quote(code)),
                    v as f64,
                ))
            })
            .collect();
        if !req_series.is_empty() {
            write_counter_owned(
                &mut out,
                "mnemon_aml_requests_total",
                "Requests answered, by route and HTTP status code.",
                &req_series,
            );
        }

        let inflight_series: Vec<(String, f64)> = self
            .in_flight
            .snapshot()
            .into_iter()
            .map(|(route, v)| (format!("route={}", prom_quote(&route)), v as f64))
            .collect();
        write_gauge_owned(
            &mut out,
            "mnemon_aml_in_flight",
            "Requests being served, those queued for a slot included.",
            &inflight_series,
        );

        let shed_series: Vec<(String, f64)> = self
            .shed
            .snapshot()
            .into_iter()
            .map(|(route, v)| (format!("route={}", prom_quote(&route)), v as f64))
            .collect();
        write_counter_owned(
            &mut out,
            "mnemon_aml_shed_total",
            "Requests refused with 503 because no slot freed within the wait.",
            &shed_series,
        );

        let job_series: Vec<(String, f64)> = self
            .jobs
            .snapshot()
            .into_iter()
            .map(|(outcome, v)| (format!("outcome={}", prom_quote(&outcome)), v as f64))
            .collect();
        write_counter_owned(
            &mut out,
            "mnemon_aml_consolidation_jobs_total",
            "Consolidation jobs of the scheduler, by how they ended.",
            &job_series,
        );

        write_histogram_vec(
            &mut out,
            "mnemon_aml_request_duration_seconds",
            "Time to answer a request.",
            &self.duration.snapshot(),
            |k| Some(format!("route={}", prom_quote(k))),
        );

        let items_h = self.delivered_items.lock().clone();
        write_single_histogram(
            &mut out,
            "mnemon_aml_search_items",
            "Items a Search answered.",
            &items_h,
        );
        let chars_h = self.delivered_chars.lock().clone();
        write_single_histogram(
            &mut out,
            "mnemon_aml_search_characters",
            "Characters of the content a Search answered.",
            &chars_h,
        );
        let flush_h = self.flush_seconds.lock().clone();
        write_single_histogram(
            &mut out,
            "mnemon_aml_search_flush_seconds",
            "Time a Search spent folding what was pending before it read.",
            &flush_h,
        );

        write_gauge(
            &mut out,
            "mnemon_aml_consolidation_queued",
            "Users queued for a consolidation job.",
            state.queue.queued as f64,
        );
        write_gauge(
            &mut out,
            "mnemon_aml_consolidation_running",
            "Users whose consolidation job is running.",
            state.queue.running as f64,
        );
        write_gauge(
            &mut out,
            "mnemon_aml_consolidation_backing_off",
            "Users waiting to retry after a failed consolidation job.",
            state.queue.backing_off as f64,
        );
        write_gauge(
            &mut out,
            "mnemon_aml_consolidation_oldest_queued_seconds",
            "Age of the oldest work not yet consolidated.",
            (state.queue.oldest_queued as f64) / 1e9,
        );
        write_gauge(
            &mut out,
            "mnemon_aml_consolidation_max_backlog_characters",
            "Largest backlog of any user.",
            state.queue.max_backlog as f64,
        );
        write_gauge(
            &mut out,
            "mnemon_aml_consolidation_lag_bound_characters",
            "Backlog above which an Add waits for consolidation.",
            state.lag_bound as f64,
        );
        write_gauge(
            &mut out,
            "mnemon_aml_open_stores",
            "User stores open now.",
            state.open_stores as f64,
        );

        if !state.breakers.is_empty() {
            let b_series: Vec<(String, f64)> = state
                .breakers
                .iter()
                .map(|(kind, open)| {
                    (
                        format!("kind={}", prom_quote(kind)),
                        if *open { 1.0 } else { 0.0 },
                    )
                })
                .collect();
            write_gauge_owned(
                &mut out,
                "mnemon_aml_breaker_open",
                "1 while a provider kind's circuit breaker refuses calls, else 0.",
                &b_series,
            );
        }

        if !state.budgets.is_empty() {
            let spent: Vec<(String, f64)> = state
                .budgets
                .iter()
                .map(|b| (format!("account={}", prom_quote(&b.kind)), b.spent))
                .collect();
            let held: Vec<(String, f64)> = state
                .budgets
                .iter()
                .map(|b| (format!("account={}", prom_quote(&b.kind)), b.held))
                .collect();
            let cap: Vec<(String, f64)> = state
                .budgets
                .iter()
                .map(|b| (format!("account={}", prom_quote(&b.kind)), b.cap))
                .collect();
            write_gauge_owned(
                &mut out,
                "mnemon_aml_budget_spent",
                "Spent from a paid account, in its currency.",
                &spent,
            );
            write_gauge_owned(
                &mut out,
                "mnemon_aml_budget_held",
                "Held by unresolved reservations of a paid account.",
                &held,
            );
            write_gauge_owned(
                &mut out,
                "mnemon_aml_budget_cap",
                "Cap of a paid account.",
                &cap,
            );
        }

        if let Some((count, bytes)) = state.stores_scan {
            write_gauge(
                &mut out,
                "mnemon_aml_stores",
                "User stores in the data root.",
                count as f64,
            );
            write_gauge(
                &mut out,
                "mnemon_aml_store_bytes",
                "Bytes of the regular files of the user stores in the data root.",
                bytes as f64,
            );
        }

        out
    }
}

fn prom_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn write_counter(out: &mut String, name: &str, help: &str, series: &[(&str, f64)]) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} counter");
    for (labels, val) in series {
        if labels.is_empty() {
            let _ = writeln!(out, "{name} {val}");
        } else {
            let _ = writeln!(out, "{name}{{{labels}}} {val}");
        }
    }
}

fn write_counter_owned(out: &mut String, name: &str, help: &str, series: &[(String, f64)]) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} counter");
    for (labels, val) in series {
        if labels.is_empty() {
            let _ = writeln!(out, "{name} {val}");
        } else {
            let _ = writeln!(out, "{name}{{{labels}}} {val}");
        }
    }
}

fn write_gauge(out: &mut String, name: &str, help: &str, val: f64) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} gauge");
    let _ = writeln!(out, "{name} {val}");
}

fn write_gauge_owned(out: &mut String, name: &str, help: &str, series: &[(String, f64)]) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} gauge");
    for (labels, val) in series {
        let _ = writeln!(out, "{name}{{{labels}}} {val}");
    }
}

fn write_single_histogram(out: &mut String, name: &str, help: &str, h: &HistogramData) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} histogram");
    for (i, &b) in h.buckets.iter().enumerate() {
        let _ = writeln!(out, "{name}_bucket{{le=\"{b}\"}} {}", h.counts[i]);
    }
    let _ = writeln!(out, "{name}_bucket{{le=\"+Inf\"}} {}", h.count);
    let _ = writeln!(out, "{name}_sum {}", h.sum);
    let _ = writeln!(out, "{name}_count {}", h.count);
}

fn write_histogram_vec(
    out: &mut String,
    name: &str,
    help: &str,
    map: &BTreeMap<String, HistogramData>,
    fmt_labels: impl Fn(&str) -> Option<String>,
) {
    if map.is_empty() {
        return;
    }
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} histogram");
    for (k, h) in map {
        let Some(labels) = fmt_labels(k) else {
            continue;
        };
        for (i, &b) in h.buckets.iter().enumerate() {
            let _ = writeln!(out, "{name}_bucket{{{labels},le=\"{b}\"}} {}", h.counts[i]);
        }
        let _ = writeln!(out, "{name}_bucket{{{labels},le=\"+Inf\"}} {}", h.count);
        let _ = writeln!(out, "{name}_sum{{{labels}}} {}", h.sum);
        let _ = writeln!(out, "{name}_count{{{labels}}} {}", h.count);
    }
}
