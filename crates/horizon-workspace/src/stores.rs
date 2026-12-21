use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use chrono::{DateTime, SecondsFormat, Utc};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::Notify;

use crate::scheduler::tokio_util_cancel::CancelToken;
use crate::scheduler::short_key;

pub const STORES_CACHE_FOR: Duration = Duration::from_secs(60);
pub const DEFAULT_STORES_PAGE: usize = 100;
pub const MAX_STORES_PAGE: usize = 500;
pub const STORE_SCAN_TRIES: usize = 3;

pub fn user_key(user_id: &str) -> String {
    let sum = Sha256::digest(user_id.as_bytes());
    let hex_str = hex::encode(sum);
    hex_str[..32].to_string()
}

pub fn is_user_key(name: &str) -> bool {
    name.len() == 32
        && name
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

pub fn utf16_units(s: &str) -> i64 {
    s.chars().map(|c| c.len_utf16() as i64).sum()
}

#[derive(Debug, Clone)]
pub struct StoreStat {
    pub key: String,
    pub bytes: i64,
    pub modified: DateTime<Utc>,
}

#[derive(Debug, Clone)]
pub struct StoreScan {
    pub at: DateTime<Utc>,
    pub created_instant: Instant,
    pub stores: Vec<StoreStat>,
    pub bytes: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoresPage {
    pub total: usize,
    pub bytes: i64,
    #[serde(rename = "scannedAt")]
    pub scanned_at: String,
    pub stores: Vec<StoreEntry>,
    pub next: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoreEntry {
    pub store: String,
    pub bytes: i64,
    pub modified: String,
    pub open: bool,
    pub backlog: Option<i64>,
    pub consolidation: String,
    pub failures: usize,
}

struct ScanFlight {
    done: Notify,
    result: Mutex<Option<Result<Arc<StoreScan>, ScanError>>>,
}

#[derive(Debug, Clone)]
pub enum ScanError {
    ContextEnded,
    Io(String),
}

impl std::fmt::Display for ScanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ScanError::ContextEnded => write!(f, "context canceled"),
            ScanError::Io(s) => write!(f, "{s}"),
        }
    }
}

struct ScannerInner {
    last: Option<Arc<StoreScan>>,
    running: Option<Arc<ScanFlight>>,
}

pub struct StoreScanner {
    root: PathBuf,
    log_fn: Arc<dyn Fn(String) + Send + Sync>,
    failing: AtomicBool,
    inner: Mutex<ScannerInner>,
}

impl StoreScanner {
    pub fn new(root: PathBuf, log_fn: Arc<dyn Fn(String) + Send + Sync>) -> Arc<Self> {
        Arc::new(Self {
            root,
            log_fn,
            failing: AtomicBool::new(false),
            inner: Mutex::new(ScannerInner {
                last: None,
                running: None,
            }),
        })
    }

    fn cached(&self) -> Option<Arc<StoreScan>> {
        let now = Instant::now();
        let g = self.inner.lock();
        if let Some(last) = &g.last {
            if now.saturating_duration_since(last.created_instant) < STORES_CACHE_FOR {
                return Some(Arc::clone(last));
            }
        }
        None
    }

    pub async fn scan(&self, cancel: &CancelToken) -> Result<Arc<StoreScan>, ScanError> {
        let mut last_err = ScanError::Io("the store scan did not end".to_string());
        for _ in 0..STORE_SCAN_TRIES {
            if let Some(scan) = self.cached() {
                return Ok(scan);
            }
            let (flight, lead) = {
                let mut g = self.inner.lock();
                if let Some(running) = &g.running {
                    (Arc::clone(running), false)
                } else {
                    let f = Arc::new(ScanFlight {
                        done: Notify::new(),
                        result: Mutex::new(None),
                    });
                    g.running = Some(Arc::clone(&f));
                    (f, true)
                }
            };

            if lead {
                let res = if let Some(scan) = self.cached() {
                    Ok(scan)
                } else {
                    self.run_scan(cancel)
                };
                *flight.result.lock() = Some(res.clone());
                {
                    let mut g = self.inner.lock();
                    g.running = None;
                }
                flight.done.notify_waiters();
                return res;
            }

            loop {
                let notified = flight.done.notified();
                if let Some(res) = flight.result.lock().clone() {
                    match res {
                        Ok(scan) => return Ok(scan),
                        Err(ScanError::ContextEnded) if !cancel.is_cancelled() => {
                            last_err = ScanError::ContextEnded;
                            break;
                        }
                        Err(e) => return Err(e),
                    }
                }
                tokio::select! {
                    _ = notified => {}
                    _ = cancel.cancelled() => return Err(ScanError::ContextEnded),
                }
            }
        }
        Err(last_err)
    }

    fn run_scan(&self, cancel: &CancelToken) -> Result<Arc<StoreScan>, ScanError> {
        match read_stores(cancel, &self.root) {
            Ok(stores) => {
                self.failing.store(false, Ordering::Relaxed);
                let bytes = stores.iter().map(|s| s.bytes).sum();
                let scan = Arc::new(StoreScan {
                    at: Utc::now(),
                    created_instant: Instant::now(),
                    stores,
                    bytes,
                });
                self.inner.lock().last = Some(Arc::clone(&scan));
                Ok(scan)
            }
            Err(e) => {
                if !matches!(e, ScanError::ContextEnded) && !self.failing.swap(true, Ordering::Relaxed)
                {
                    (self.log_fn)(format!("store scan failed: {e}"));
                }
                Err(e)
            }
        }
    }
}

pub fn read_stores(cancel: &CancelToken, root: &Path) -> Result<Vec<StoreStat>, ScanError> {
    let users = root.join("users");
    let entries = match fs::read_dir(&users) {
        Ok(rd) => rd,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(ScanError::Io(e.to_string())),
    };
    let mut dir_entries: Vec<_> = entries
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| ScanError::Io(e.to_string()))?;
    dir_entries.sort_by_key(|e| e.file_name());

    let mut stores = Vec::with_capacity(dir_entries.len());
    for entry in dir_entries {
        if cancel.is_cancelled() {
            return Err(ScanError::ContextEnded);
        }
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        let name = entry.file_name().to_string_lossy().to_string();
        if !ft.is_dir() || !is_user_key(&name) {
            continue;
        }
        match stat_store(&users.join(&name), &name, &entry) {
            Ok(stat) => stores.push(stat),
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => {
                return Err(ScanError::Io(format!(
                    "store {}: {}",
                    short_key(&name),
                    e
                )))
            }
        }
    }
    Ok(stores)
}

fn stat_store(dir: &Path, key: &str, entry: &fs::DirEntry) -> io::Result<StoreStat> {
    let files = fs::read_dir(dir)?;
    let mut bytes = 0i64;
    let mut newest: Option<SystemTime> = None;
    for f_res in files {
        let f = f_res?;
        let Ok(ft) = f.file_type() else {
            continue;
        };
        if !ft.is_file() {
            continue;
        }
        let meta = match f.metadata() {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        bytes += meta.len() as i64;
        if let Ok(mtime) = meta.modified() {
            newest = Some(match newest {
                Some(cur) if cur >= mtime => cur,
                _ => mtime,
            });
        }
    }
    let modified_sys = match newest {
        Some(t) => t,
        None => entry.metadata()?.modified().unwrap_or(SystemTime::UNIX_EPOCH),
    };
    let modified: DateTime<Utc> = modified_sys.into();
    Ok(StoreStat {
        key: key.to_string(),
        bytes,
        modified,
    })
}

pub fn parse_strict_query(raw_query: &str) -> Result<BTreeMap<String, String>, String> {
    if raw_query.is_empty() {
        return Ok(BTreeMap::new());
    }
    let mut out = BTreeMap::new();
    let mut first_err: Option<&'static str> = None;
    for part in raw_query.split('&') {
        if part.is_empty() {
            continue;
        }
        if part.contains(';') {
            if first_err.is_none() {
                first_err = Some("the query string is malformed: pairs are separated by '&', not ';'");
            }
            continue;
        }
        let (k_raw, v_raw) = part.split_once('=').unwrap_or((part, ""));
        let Ok(k) = percent_decode(k_raw) else {
            if first_err.is_none() {
                first_err =
                    Some("the query string is malformed: its percent-encoding is invalid");
            }
            continue;
        };
        let Ok(v) = percent_decode(v_raw) else {
            if first_err.is_none() {
                first_err =
                    Some("the query string is malformed: its percent-encoding is invalid");
            }
            continue;
        };
        out.entry(k).or_insert(v);
    }
    if let Some(err) = first_err {
        return Err(err.to_string());
    }
    Ok(out)
}

/// Parses a URL query string matching Go's `r.URL.Query().Get(...)` (`net/url.ParseQuery`
/// ignoring the returned error): `&`-separated settings containing unescaped `;` or invalid
/// percent-escapes are skipped individually while all valid settings are preserved, keeping
/// the first value seen for each key.
pub fn parse_url_query(raw_query: &str) -> BTreeMap<String, String> {
    if raw_query.is_empty() {
        return BTreeMap::new();
    }
    let mut out = BTreeMap::new();
    for part in raw_query.split('&') {
        if part.is_empty() || part.contains(';') {
            continue;
        }
        let (k_raw, v_raw) = part.split_once('=').unwrap_or((part, ""));
        let (Ok(k), Ok(v)) = (percent_decode(k_raw), percent_decode(v_raw)) else {
            continue;
        };
        out.entry(k).or_insert(v);
    }
    out
}

pub fn percent_decode(s: &str) -> Result<String, ()> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' => {
                if i + 2 >= bytes.len() {
                    return Err(());
                }
                let hi = hex_val(bytes[i + 1])?;
                let lo = hex_val(bytes[i + 2])?;
                out.push((hi << 4) | lo);
                i += 3;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8(out).map_err(|_| ())
}

fn hex_val(b: u8) -> Result<u8, ()> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(()),
    }
}

pub fn stores_query(
    query: &BTreeMap<String, String>,
    fallback: usize,
) -> Result<(usize, String), String> {
    let mut limit = fallback;
    if let Some(raw_limit) = query.get("limit") {
        let parsed = raw_limit.parse::<usize>().ok();
        match parsed {
            Some(n) if (1..=MAX_STORES_PAGE).contains(&n) => limit = n,
            _ => {
                return Err(format!(
                    "limit must be a whole number from 1 to {MAX_STORES_PAGE}"
                ))
            }
        }
    }
    let mut after = String::new();
    if let Some(raw_after) = query.get("after") {
        if !is_user_key(raw_after) {
            return Err(
                "after must be a cursor the overview gave: 32 lowercase hex digits".to_string(),
            );
        }
        after = raw_after.clone();
    }
    Ok((limit, after))
}

pub fn stores_after<'a>(
    stores: &'a [StoreStat],
    after: &str,
    limit: usize,
) -> (&'a [StoreStat], Option<String>) {
    let start = if after.is_empty() {
        0
    } else {
        match stores.binary_search_by(|s| s.key.as_str().cmp(after)) {
            Ok(idx) => idx + 1,
            Err(idx) => idx,
        }
    };
    let end = (start + limit).min(stores.len());
    let next = if end < stores.len() && end > start {
        Some(stores[end - 1].key.clone())
    } else {
        None
    };
    (&stores[start..end], next)
}

pub fn format_rfc3339_sec(dt: DateTime<Utc>) -> String {
    dt.to_rfc3339_opts(SecondsFormat::Secs, true)
}
