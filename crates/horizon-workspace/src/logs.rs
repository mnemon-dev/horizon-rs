use std::collections::BTreeMap;
use std::io::Write;
use std::sync::Arc;

use chrono::{DateTime, SecondsFormat, Utc};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::logfiles::LogFiles;

pub const LINES_KEPT: usize = 10_000;
pub const EVENTS_KEPT: usize = 500;
pub const MESSAGE_KEPT: usize = 4_096;
pub const LINES_PAGE: i64 = 200;
pub const QUERY_TERMS: usize = 8;
pub const QUERY_CHARS: usize = 200;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LogLevel {
    Info = 0,
    Warn = 4,
    Error = 8,
}

impl LogLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            LogLevel::Info => "INFO",
            LogLevel::Warn => "WARN",
            LogLevel::Error => "ERROR",
        }
    }

    pub fn parse(name: &str) -> Self {
        match name.trim().to_ascii_uppercase().as_str() {
            "WARN" | "WARNING" => LogLevel::Warn,
            "ERROR" => LogLevel::Error,
            _ => LogLevel::Info,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Event {
    pub seq: i64,
    pub time: DateTime<Utc>,
    pub level: String,
    pub message: String,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pub user: String,
    #[serde(rename = "requestId", skip_serializing_if = "String::is_empty", default)]
    pub request_id: String,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pub roles: String,
    #[serde(skip_serializing_if = "is_zero_i32", default)]
    pub status: i32,
    #[serde(skip_serializing_if = "is_zero_i64", default)]
    pub ms: i64,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pub evidence: String,
}

fn is_zero_i32(v: &i32) -> bool {
    *v == 0
}

fn is_zero_i64(v: &i64) -> bool {
    *v == 0
}

struct Ring {
    size: usize,
    events: Vec<Event>,
    next: usize,
    total: i64,
}

impl Ring {
    fn new(size: usize) -> Self {
        Self {
            size,
            events: Vec::new(),
            next: 0,
            total: 0,
        }
    }

    fn add(&mut self, event: Event) {
        if self.events.len() < self.size {
            self.events.push(event);
        } else {
            self.events[self.next] = event;
        }
        self.next = (self.next + 1) % self.size;
        self.total += 1;
    }

    fn newest_first(&self) -> Vec<Event> {
        let n = self.events.len();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let idx = (self.next + n - 1 - (i % n)) % n;
            out.push(self.events[idx].clone());
        }
        out
    }
}

pub struct LineMemory {
    mu: Mutex<(Ring, Ring)>,
}

impl Default for LineMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl LineMemory {
    pub fn new() -> Self {
        Self {
            mu: Mutex::new((Ring::new(LINES_KEPT), Ring::new(EVENTS_KEPT))),
        }
    }

    pub fn add(&self, level: LogLevel, mut event: Event) {
        if event.message.len() > MESSAGE_KEPT {
            let mut cut = MESSAGE_KEPT;
            while cut > 0 && !event.message.is_char_boundary(cut) {
                cut -= 1;
            }
            event.message.truncate(cut);
            event.message.push('…');
        }
        let mut guard = self.mu.lock();
        event.seq = guard.0.total + 1;
        guard.0.add(event.clone());
        if level >= LogLevel::Warn {
            guard.1.add(event);
        }
    }

    pub fn kept(&self, level: LogLevel) -> (Vec<Event>, usize, i64) {
        let guard = self.mu.lock();
        let ring = if level >= LogLevel::Warn {
            &guard.1
        } else {
            &guard.0
        };
        (ring.newest_first(), ring.size, ring.total)
    }
}

#[derive(Debug, Clone)]
pub struct LineQuery {
    pub level: LogLevel,
    pub terms: Vec<String>,
    pub min_ms: i64,
    pub before: i64,
    pub after: i64,
    pub limit: usize,
}

impl LineQuery {
    pub fn matches(&self, event: &Event) -> bool {
        if LogLevel::parse(&event.level) < self.level || (self.min_ms > 0 && event.ms < self.min_ms) {
            return false;
        }
        if self.terms.is_empty() {
            return true;
        }
        let text = format!(
            "{}\n{}\n{}\n{}\n{}",
            event.message, event.user, event.request_id, event.roles, event.evidence
        )
        .to_lowercase();
        self.terms.iter().all(|t| text.contains(t))
    }

    pub fn find(&self, lines: &[Event]) -> (Vec<Event>, bool, usize) {
        let mut found = Vec::new();
        let mut skipped = 0usize;
        for event in lines {
            if self.after > 0 && event.seq <= self.after {
                break;
            }
            if (self.before > 0 && event.seq >= self.before) || !self.matches(event) {
                continue;
            }
            if found.len() < self.limit {
                found.push(event.clone());
            } else if self.after == 0 {
                return (found, true, 0);
            } else {
                skipped += 1;
            }
        }
        (found, false, skipped)
    }
}

pub fn parse_line_query(values: &BTreeMap<String, String>) -> Result<LineQuery, String> {
    let mut q = LineQuery {
        level: LogLevel::Info,
        terms: Vec::new(),
        min_ms: 0,
        before: 0,
        after: 0,
        limit: 100,
    };
    match values.get("level").map(|s| s.as_str()).unwrap_or("") {
        "" | "info" => {}
        "warn" => q.level = LogLevel::Warn,
        "error" => q.level = LogLevel::Error,
        _ => return Err("level must be info, warn or error".to_string()),
    }
    if let Some(raw) = values.get("q") {
        if !raw.is_empty() {
            if raw.chars().count() > QUERY_CHARS {
                return Err("q must be at most 200 characters".to_string());
            }
            q.terms = raw
                .to_lowercase()
                .split_whitespace()
                .map(|s| s.to_string())
                .collect();
            if q.terms.len() > QUERY_TERMS {
                return Err("q must be at most 8 terms".to_string());
            }
        }
    }
    for (name, max_limit) in [
        ("minMs", 0i64),
        ("before", 0i64),
        ("after", 0i64),
        ("limit", LINES_PAGE),
    ] {
        let Some(raw) = values.get(name) else {
            continue;
        };
        if raw.is_empty() {
            continue;
        }
        let Ok(n) = raw.parse::<i64>() else {
            return Err(if max_limit > 0 {
                format!("{name} must be 1 to {max_limit}")
            } else {
                format!("{name} must be a positive integer")
            });
        };
        if n < 1 || (max_limit > 0 && n > max_limit) {
            return Err(if max_limit > 0 {
                format!("{name} must be 1 to {max_limit}")
            } else {
                format!("{name} must be a positive integer")
            });
        }
        match name {
            "minMs" => q.min_ms = n,
            "before" => q.before = n,
            "after" => q.after = n,
            "limit" => q.limit = n as usize,
            _ => {}
        }
    }
    if q.before > 0 && q.after > 0 {
        return Err("give before or after, not both".to_string());
    }
    Ok(q)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LogFormat {
    Text,
    Json,
}

#[derive(Default, Clone)]
pub struct LogAttrs {
    pub user: String,
    pub request_id: String,
    pub roles: String,
    pub evidence: String,
    pub status: i32,
    pub ms: i64,
}

pub struct ServerLogger {
    format: LogFormat,
    sink: Option<Arc<Mutex<Box<dyn Write + Send>>>>,
    memory: Arc<LineMemory>,
    log_files: Option<Arc<LogFiles>>,
}

impl ServerLogger {
    pub fn new(
        format: LogFormat,
        sink: Option<Arc<Mutex<Box<dyn Write + Send>>>>,
        memory: Arc<LineMemory>,
        log_files: Option<Arc<LogFiles>>,
    ) -> Self {
        Self {
            format,
            sink,
            memory,
            log_files,
        }
    }

    pub fn silent(memory: Arc<LineMemory>, log_files: Option<Arc<LogFiles>>) -> Self {
        Self {
            format: LogFormat::Text,
            sink: None,
            memory,
            log_files,
        }
    }

    pub fn stderr(
        format: LogFormat,
        memory: Arc<LineMemory>,
        log_files: Option<Arc<LogFiles>>,
    ) -> Self {
        let writer: Box<dyn Write + Send> = Box::new(std::io::stderr());
        Self {
            format,
            sink: Some(Arc::new(Mutex::new(writer))),
            memory,
            log_files,
        }
    }

    pub fn log(&self, level: LogLevel, message: impl Into<String>, attrs: LogAttrs) {
        let now = Utc::now();
        let msg = message.into();
        let ev = Event {
            seq: 0,
            time: now,
            level: level.as_str().to_string(),
            message: msg.clone(),
            user: attrs.user.clone(),
            request_id: attrs.request_id.clone(),
            roles: attrs.roles.clone(),
            status: attrs.status,
            ms: attrs.ms,
            evidence: attrs.evidence.clone(),
        };
        self.memory.add(level, ev);

        let needs_json =
            self.log_files.is_some() || matches!((&self.sink, self.format), (Some(_), LogFormat::Json));
        let json_line = if needs_json {
            Some(build_json_log_line(now, level, &msg, &attrs))
        } else {
            None
        };
        if let (Some(files), Some(ref jl)) = (&self.log_files, &json_line) {
            files.write_line(jl.as_bytes());
        }
        if let Some(sink) = &self.sink {
            let mut w = sink.lock();
            match self.format {
                LogFormat::Json => {
                    if let Some(ref jl) = json_line {
                        let _ = w.write_all(jl.as_bytes());
                    }
                }
                LogFormat::Text => {
                    let text_line = build_text_log_line(now, level, &msg, &attrs);
                    let _ = w.write_all(text_line.as_bytes());
                }
            }
        }
    }
}

fn build_json_log_line(now: DateTime<Utc>, level: LogLevel, msg: &str, attrs: &LogAttrs) -> String {
    let mut map = serde_json::Map::new();
    map.insert(
        "time".to_string(),
        serde_json::Value::String(now.to_rfc3339_opts(SecondsFormat::Nanos, true)),
    );
    map.insert(
        "level".to_string(),
        serde_json::Value::String(level.as_str().to_string()),
    );
    map.insert("msg".to_string(), serde_json::Value::String(msg.to_string()));
    if attrs.status != 0 {
        map.insert("status".to_string(), serde_json::json!(attrs.status));
    }
    if attrs.ms != 0 || attrs.status != 0 {
        map.insert("ms".to_string(), serde_json::json!(attrs.ms));
    }
    if !attrs.request_id.is_empty() {
        map.insert(
            "request_id".to_string(),
            serde_json::Value::String(attrs.request_id.clone()),
        );
    }
    if !attrs.user.is_empty() {
        map.insert(
            "user".to_string(),
            serde_json::Value::String(attrs.user.clone()),
        );
    }
    if !attrs.roles.is_empty() {
        map.insert(
            "roles".to_string(),
            serde_json::Value::String(attrs.roles.clone()),
        );
    }
    if !attrs.evidence.is_empty() {
        map.insert(
            "evidence".to_string(),
            serde_json::Value::String(attrs.evidence.clone()),
        );
    }
    let mut s = serde_json::to_string(&serde_json::Value::Object(map)).unwrap_or_default();
    s.push('\n');
    s
}

fn build_text_log_line(now: DateTime<Utc>, level: LogLevel, msg: &str, attrs: &LogAttrs) -> String {
    let mut out = format!(
        "time={} level={} msg={:?}",
        now.to_rfc3339_opts(SecondsFormat::Millis, true),
        level.as_str(),
        msg
    );
    if attrs.status != 0 {
        out.push_str(&format!(" status={} ms={}", attrs.status, attrs.ms));
    }
    if !attrs.request_id.is_empty() {
        out.push_str(&format!(" request_id={}", attrs.request_id));
    }
    if !attrs.user.is_empty() {
        out.push_str(&format!(" user={}", attrs.user));
    }
    if !attrs.roles.is_empty() {
        out.push_str(&format!(" roles={}", attrs.roles));
    }
    if !attrs.evidence.is_empty() {
        out.push_str(&format!(" evidence={}", attrs.evidence));
    }
    out.push('\n');
    out
}
