use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration as StdDuration;

use chrono::{DateTime, Duration, NaiveDateTime, TimeZone, Timelike, Utc};
use flate2::write::GzEncoder;
use flate2::Compression;
use parking_lot::Mutex;
use serde::Serialize;

pub const LOG_FILES_AGE_DAYS: i64 = 30;
pub const LOG_FILES_BYTES: i64 = 1 << 30;
pub const LOG_QUEUE: usize = 8_192;
pub const HOUR_FMT: &str = "%Y-%m-%dT%H";

#[derive(Debug, Clone, Serialize)]
pub struct LogArchive {
    pub since: DateTime<Utc>,
    pub bytes: i64,
    pub dropped: i64,
}

#[derive(Debug, Clone)]
struct LogFileEntry {
    path: PathBuf,
    hour: DateTime<Utc>,
    gzipped: bool,
    size: i64,
}

enum WriterMsg {
    Line(Vec<u8>),
    Stop,
}

pub struct LogFiles {
    dir: PathBuf,
    now: Arc<dyn Fn() -> DateTime<Utc> + Send + Sync>,
    max_bytes: i64,
    tx: Mutex<Option<mpsc::SyncSender<WriterMsg>>>,
    rx: Mutex<Option<mpsc::Receiver<WriterMsg>>>,
    join: Mutex<Option<JoinHandle<()>>>,
    started: AtomicBool,
    dropped: AtomicI64,
    mu: Mutex<()>,
    pub exporting: Mutex<()>,
}

impl LogFiles {
    pub fn open(
        dir: &Path,
        now: Arc<dyn Fn() -> DateTime<Utc> + Send + Sync>,
    ) -> io::Result<Arc<Self>> {
        Self::open_with_max_bytes(dir, now, LOG_FILES_BYTES)
    }

    pub fn open_with_max_bytes(
        dir: &Path,
        now: Arc<dyn Fn() -> DateTime<Utc> + Send + Sync>,
        max_bytes: i64,
    ) -> io::Result<Arc<Self>> {
        fs::create_dir_all(dir)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
        }
        let (tx, rx) = mpsc::sync_channel(LOG_QUEUE);
        let f = Arc::new(Self {
            dir: dir.to_path_buf(),
            now,
            max_bytes,
            tx: Mutex::new(Some(tx)),
            rx: Mutex::new(Some(rx)),
            join: Mutex::new(None),
            started: AtomicBool::new(false),
            dropped: AtomicI64::new(0),
            mu: Mutex::new(()),
            exporting: Mutex::new(()),
        });
        f.settle(f.hour());
        Ok(f)
    }

    pub fn hour(&self) -> DateTime<Utc> {
        truncate_to_hour((self.now)())
    }

    pub fn write_line(&self, line: &[u8]) {
        let guard = self.tx.lock();
        if let Some(tx) = guard.as_ref() {
            if tx.try_send(WriterMsg::Line(line.to_vec())).is_err() {
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    pub fn start(self: &Arc<Self>) {
        if self.started.swap(true, Ordering::SeqCst) {
            return;
        }
        let Some(rx) = self.rx.lock().take() else {
            return;
        };
        let me = Arc::clone(self);
        let handle = std::thread::spawn(move || {
            let mut cur_hour = me.hour();
            let mut file: Option<File> = None;

            let turn = |me: &LogFiles, cur_hour: &mut DateTime<Utc>, file: &mut Option<File>| {
                let now_h = me.hour();
                if now_h != *cur_hour {
                    *file = None;
                    *cur_hour = now_h;
                    me.settle(now_h);
                }
            };

            let write_one = |me: &LogFiles,
                             cur_hour: &mut DateTime<Utc>,
                             file: &mut Option<File>,
                             line: &[u8]| {
                turn(me, cur_hour, file);
                if file.is_none() {
                    let path = me
                        .dir
                        .join(format!("{}.jsonl", cur_hour.format(HOUR_FMT)));
                    let mut opts = OpenOptions::new();
                    opts.create(true).write(true).append(true);
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::OpenOptionsExt;
                        opts.mode(0o600);
                    }
                    match opts.open(path) {
                        Ok(f) => *file = Some(f),
                        Err(_) => {
                            me.dropped.fetch_add(1, Ordering::Relaxed);
                            return;
                        }
                    }
                }
                if let Some(f) = file.as_mut() {
                    if f.write_all(line).is_err() {
                        me.dropped.fetch_add(1, Ordering::Relaxed);
                    }
                }
            };

            loop {
                match rx.recv_timeout(StdDuration::from_secs(60)) {
                    Ok(WriterMsg::Line(line)) => {
                        write_one(&me, &mut cur_hour, &mut file, &line);
                    }
                    Ok(WriterMsg::Stop) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                        while let Ok(WriterMsg::Line(line)) = rx.try_recv() {
                            write_one(&me, &mut cur_hour, &mut file, &line);
                        }
                        break;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        turn(&me, &mut cur_hour, &mut file);
                    }
                }
            }
        });
        *self.join.lock() = Some(handle);
    }

    pub fn close(&self) {
        if let Some(tx) = self.tx.lock().take() {
            let _ = tx.send(WriterMsg::Stop);
        }
        if let Some(handle) = self.join.lock().take() {
            let _ = handle.join();
        }
    }

    fn list_unlocked(&self) -> Vec<LogFileEntry> {
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return Vec::new();
        };
        let mut files = Vec::new();
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            let (stem, gzipped) = if let Some(s) = name.strip_suffix(".jsonl.gz") {
                (s, true)
            } else if let Some(s) = name.strip_suffix(".jsonl") {
                (s, false)
            } else {
                continue;
            };
            let Some(hour) = parse_hour(stem) else {
                continue;
            };
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            files.push(LogFileEntry {
                path: entry.path(),
                hour,
                gzipped,
                size: meta.len() as i64,
            });
        }
        files.sort_by(|a, b| {
            a.hour
                .cmp(&b.hour)
                .then_with(|| match (a.gzipped, b.gzipped) {
                    (true, false) => std::cmp::Ordering::Less,
                    (false, true) => std::cmp::Ordering::Greater,
                    _ => std::cmp::Ordering::Equal,
                })
        });
        files
    }

    fn held(files: Vec<LogFileEntry>) -> Vec<LogFileEntry> {
        let mut out: Vec<LogFileEntry> = Vec::with_capacity(files.len());
        for f in files {
            if let Some(last) = out.last() {
                if last.hour == f.hour {
                    continue;
                }
            }
            out.push(f);
        }
        out
    }

    pub fn settle(&self, now: DateTime<Utc>) {
        let _guard = self.mu.lock();
        if let Ok(entries) = fs::read_dir(&self.dir) {
            for e in entries.flatten() {
                if e.file_name().to_string_lossy().ends_with(".tmp") {
                    let _ = fs::remove_file(e.path());
                }
            }
        }
        let files = self.list_unlocked();
        for i in 0..files.len() {
            let file = &files[i];
            if file.gzipped || file.hour >= now {
                continue;
            }
            if i > 0 && files[i - 1].gzipped && files[i - 1].hour == file.hour {
                let _ = fs::remove_file(&file.path);
                continue;
            }
            gzip_file(&file.path);
        }
        let held_files = Self::held(self.list_unlocked());
        let mut total: i64 = held_files.iter().map(|f| f.size).sum();
        let cutoff = now - Duration::days(LOG_FILES_AGE_DAYS);
        for file in held_files {
            if file.hour >= now || (file.hour >= cutoff && total <= self.max_bytes) {
                break;
            }
            if fs::remove_file(&file.path).is_ok() {
                total -= file.size;
            }
        }
    }

    pub fn summary(&self) -> Option<LogArchive> {
        let _guard = self.mu.lock();
        let files = Self::held(self.list_unlocked());
        let first = files.first()?;
        let bytes = files.iter().map(|f| f.size).sum();
        Some(LogArchive {
            since: first.hour,
            bytes,
            dropped: self.dropped.load(Ordering::Relaxed),
        })
    }

    pub fn export_gzip_bytes(
        &self,
        from: Option<DateTime<Utc>>,
        to: Option<DateTime<Utc>>,
    ) -> io::Result<(String, Vec<u8>)> {
        struct Opened {
            file: File,
            entry: LogFileEntry,
        }
        let opened = {
            let _guard = self.mu.lock();
            let mut list = Vec::new();
            for mut entry in Self::held(self.list_unlocked()) {
                if let Some(f) = from {
                    if entry.hour + Duration::hours(1) <= f {
                        continue;
                    }
                }
                if let Some(t) = to {
                    if entry.hour >= t {
                        continue;
                    }
                }
                let handle = File::open(&entry.path)?;
                let meta = handle.metadata()?;
                entry.size = meta.len() as i64;
                list.push(Opened {
                    file: handle,
                    entry,
                });
            }
            list
        };

        let filename = if opened.is_empty() {
            "mnemon-logs-empty.jsonl.gz".to_string()
        } else {
            let first = opened.first().unwrap().entry.hour.format(HOUR_FMT);
            let last = opened.last().unwrap().entry.hour.format(HOUR_FMT);
            format!("mnemon-logs-{first}-{last}.jsonl.gz")
        };

        let mut out = Vec::new();
        if opened.is_empty() {
            let enc = GzEncoder::new(&mut out, Compression::default());
            enc.finish()?;
            return Ok((filename, out));
        }

        for mut item in opened {
            if item.entry.gzipped {
                io::copy(&mut item.file, &mut out)?;
            } else {
                let mut enc = GzEncoder::new(&mut out, Compression::default());
                let mut limited = item.file.take(item.entry.size.max(0) as u64);
                io::copy(&mut limited, &mut enc)?;
                enc.finish()?;
            }
        }
        Ok((filename, out))
    }
}

fn truncate_to_hour(dt: DateTime<Utc>) -> DateTime<Utc> {
    dt.with_minute(0)
        .and_then(|d| d.with_second(0))
        .and_then(|d| d.with_nanosecond(0))
        .unwrap_or(dt)
}

fn parse_hour(s: &str) -> Option<DateTime<Utc>> {
    let naive = NaiveDateTime::parse_from_str(&format!("{s}:00:00"), "%Y-%m-%dT%H:%M:%S").ok()?;
    Some(Utc.from_utc_datetime(&naive))
}

fn gzip_file(path: &Path) {
    let Ok(mut input) = File::open(path) else {
        return;
    };
    let target = PathBuf::from(format!("{}.gz", path.display()));
    let tmp = PathBuf::from(format!("{}.gz.tmp", path.display()));

    let mut opts = OpenOptions::new();
    opts.create(true).truncate(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let Ok(out_file) = opts.open(&tmp) else {
        return;
    };
    let mut enc = GzEncoder::new(out_file, Compression::default());
    if io::copy(&mut input, &mut enc).is_err() {
        let _ = fs::remove_file(&tmp);
        return;
    }
    let Ok(out_file) = enc.finish() else {
        let _ = fs::remove_file(&tmp);
        return;
    };
    if out_file.sync_all().is_err() {
        let _ = fs::remove_file(&tmp);
        return;
    }
    drop(out_file);
    if fs::rename(&tmp, &target).is_err() {
        let _ = fs::remove_file(&tmp);
        return;
    }
    let _ = fs::remove_file(path);
}

pub fn export_range(
    values: &BTreeMap<String, String>,
) -> Result<(Option<DateTime<Utc>>, Option<DateTime<Utc>>), String> {
    let parse_bound = |name: &str| -> Result<Option<DateTime<Utc>>, String> {
        let Some(raw) = values.get(name) else {
            return Ok(None);
        };
        if raw.is_empty() {
            return Ok(None);
        }
        let dt = DateTime::parse_from_rfc3339(raw)
            .map_err(|_| format!("{name} must be an RFC 3339 time"))?;
        Ok(Some(dt.with_timezone(&Utc)))
    };
    let from = parse_bound("from")?;
    let to = parse_bound("to")?;
    if let (Some(f), Some(t)) = (from, to) {
        if f >= t {
            return Err("from must be before to".to_string());
        }
    }
    Ok((from, to))
}
