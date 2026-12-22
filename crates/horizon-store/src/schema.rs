use crate::digest::next_digest;
use crate::error::{StoreError, StoreResult};
use crate::types::*;
use chrono::Utc;
use horizon_safety::IntoQueryParams;
use parking_lot::{Condvar, Mutex};
use rusqlite::{params, params_from_iter, Connection, OpenFlags, OptionalExtension, Transaction};
use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Value as JsonValue};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

pub(crate) fn set_path_mode(path: &Path, mode: u32) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode));
    }
    #[cfg(not(unix))]
    {
        let _ = (path, mode);
    }
}

pub(crate) fn set_file_mode(file: &fs::File, mode: u32) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = file.set_permissions(fs::Permissions::from_mode(mode));
    }
    #[cfg(not(unix))]
    {
        let _ = (file, mode);
    }
}

pub const SCHEMA_MIGRATIONS_TABLE: &str = "
CREATE TABLE IF NOT EXISTS schema_migrations(
 version INTEGER PRIMARY KEY,
 name TEXT NOT NULL,
 applied_at TEXT NOT NULL
);";

pub const SOURCE_STREAMS_SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS source_streams(
 source_id TEXT NOT NULL,
 stream_id TEXT NOT NULL,
 committed_bytes INTEGER NOT NULL DEFAULT 0,
 prefix_digest TEXT NOT NULL DEFAULT '',
 next_seq INTEGER NOT NULL DEFAULT 0,
 latest_version TEXT NOT NULL DEFAULT '',
 updated_at TEXT NOT NULL,
 PRIMARY KEY(source_id, stream_id)
);";

pub const WRITE_RECEIPTS_SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS write_receipts(
 receipt_id TEXT PRIMARY KEY,
 op_id TEXT UNIQUE,
 action TEXT NOT NULL,
 source_id TEXT NOT NULL,
 request_digest TEXT NOT NULL,
 revision TEXT NOT NULL,
 response_json TEXT NOT NULL,
 created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS write_receipts_source_idx ON write_receipts(source_id, created_at DESC);";

pub const SOURCE_ATTACHMENTS_SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS source_attachments(
 attachment_id TEXT PRIMARY KEY,
 target_source_id TEXT NOT NULL,
 origin_source_id TEXT NOT NULL,
 record_id TEXT NOT NULL,
 record_version INTEGER NOT NULL DEFAULT 0,
 record_hash TEXT NOT NULL DEFAULT '',
 mandatory INTEGER NOT NULL DEFAULT 0,
 supersedes_id TEXT NOT NULL DEFAULT '',
 revoked_at TEXT NOT NULL DEFAULT '',
 created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS source_attachments_target_idx ON source_attachments(target_source_id, created_at ASC);";

pub const VIEW_VERSIONS_SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS view_versions(
 view_id TEXT NOT NULL,
 scope TEXT NOT NULL,
 generation INTEGER NOT NULL,
 result_version TEXT NOT NULL,
 raw_revision TEXT NOT NULL DEFAULT '',
 spec_version INTEGER NOT NULL DEFAULT 1,
 spec_json TEXT NOT NULL,
 snapshot_json TEXT NOT NULL,
 dependency_manifest_json TEXT NOT NULL,
 retained INTEGER NOT NULL DEFAULT 0,
 published_op_id TEXT NOT NULL DEFAULT '',
 created_at TEXT NOT NULL,
 PRIMARY KEY(view_id, scope, generation)
);
CREATE INDEX IF NOT EXISTS view_versions_resver_idx ON view_versions(view_id, scope, result_version, generation DESC);";

pub const VIEW_GENERATION_SEQ_SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS view_generation_seq(
 view_id TEXT NOT NULL,
 scope TEXT NOT NULL,
 max_generation INTEGER NOT NULL DEFAULT 0,
 PRIMARY KEY(view_id, scope)
);";

pub const DERIVED_SCHEMA: &str = "CREATE TABLE IF NOT EXISTS derived_metadata(source TEXT NOT NULL, id TEXT NOT NULL, version INTEGER NOT NULL,
 meta TEXT NOT NULL, PRIMARY KEY(source,id));";

pub const TIMELINES_SCHEMA: &str =
    "CREATE TABLE IF NOT EXISTS timelines(scope TEXT PRIMARY KEY,token TEXT NOT NULL,payload TEXT NOT NULL)";

pub const VIEWS_TABLE_SCHEMA: &str =
    "CREATE TABLE IF NOT EXISTS views(id TEXT PRIMARY KEY, scope TEXT NOT NULL, token TEXT NOT NULL, payload TEXT NOT NULL);";

pub const OPERATIONS_TABLE_SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS operations(
 op_id TEXT PRIMARY KEY,
 target_kind TEXT NOT NULL,
 target_id TEXT NOT NULL,
 request_digest TEXT NOT NULL,
 state TEXT NOT NULL,
 result_version TEXT NOT NULL DEFAULT '',
 result_json TEXT NOT NULL DEFAULT '',
 settled_watermarks_json TEXT NOT NULL DEFAULT '{}',
 error TEXT NOT NULL DEFAULT '',
 created_at TEXT NOT NULL,
 updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS operations_target_idx ON operations(target_kind, target_id, updated_at DESC);
CREATE TABLE IF NOT EXISTS ops_steps(
 op_id TEXT NOT NULL,
 step_index INTEGER NOT NULL,
 step_kind TEXT NOT NULL,
 state TEXT NOT NULL,
 reserved_cost REAL NOT NULL DEFAULT 0,
 settled_cost REAL NOT NULL DEFAULT 0,
 currency TEXT NOT NULL DEFAULT '',
 budget_hold_id TEXT NOT NULL DEFAULT '',
 watermark TEXT NOT NULL DEFAULT '',
 updated_at TEXT NOT NULL,
 PRIMARY KEY(op_id, step_index),
 FOREIGN KEY(op_id) REFERENCES operations(op_id) ON DELETE CASCADE
);";

pub const SPAN_INDEX_SCHEMA: &str = "CREATE TABLE IF NOT EXISTS horizon_extraction_spans (
 record_id TEXT PRIMARY KEY, cache_key TEXT NOT NULL, ordinal INTEGER NOT NULL, total INTEGER NOT NULL
);";

pub const HZ_VIEWS_SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS hz_records (
	record_id    TEXT PRIMARY KEY,
	workspace_id TEXT NOT NULL DEFAULT '',
	source_id    TEXT NOT NULL DEFAULT '',
	locator      TEXT NOT NULL DEFAULT '',
	content_hash TEXT NOT NULL DEFAULT '',
	role         TEXT NOT NULL DEFAULT '',
	created_at   TEXT NOT NULL DEFAULT '',
	rev          INTEGER NOT NULL DEFAULT 0,
	consolidated INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS hz_records_locator_idx   ON hz_records(locator);
CREATE INDEX IF NOT EXISTS hz_records_workspace_idx ON hz_records(workspace_id);

CREATE TABLE IF NOT EXISTS hz_chunks (
	chunk_id        TEXT PRIMARY KEY,
	record_id       TEXT NOT NULL,
	start_byte      INTEGER NOT NULL DEFAULT 0,
	end_byte        INTEGER NOT NULL DEFAULT 0,
	content_preview TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS hz_chunks_record_idx ON hz_chunks(record_id);

CREATE TABLE IF NOT EXISTS hz_threads (
	thread_id    TEXT PRIMARY KEY,
	workspace_id TEXT NOT NULL DEFAULT '',
	title        TEXT NOT NULL DEFAULT '',
	status       TEXT NOT NULL DEFAULT 'active',
	updated_at   TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS hz_threads_workspace_idx ON hz_threads(workspace_id);

CREATE TABLE IF NOT EXISTS hz_events (
	event_id   TEXT PRIMARY KEY,
	thread_id  TEXT NOT NULL,
	event_date TEXT NOT NULL DEFAULT '',
	summary    TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS hz_events_thread_idx ON hz_events(thread_id);

CREATE TABLE IF NOT EXISTS hz_facts (
	fact_id            TEXT PRIMARY KEY,
	workspace_id       TEXT NOT NULL DEFAULT '',
	key                TEXT NOT NULL,
	value              TEXT NOT NULL,
	status             TEXT NOT NULL DEFAULT 'confirmed',
	supersedes_fact_id TEXT NOT NULL DEFAULT '',
	updated_at         TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS hz_facts_workspace_key_idx ON hz_facts(workspace_id, key);

CREATE TABLE IF NOT EXISTS hz_directives (
	directive_id TEXT PRIMARY KEY,
	workspace_id TEXT NOT NULL DEFAULT '',
	thread_id    TEXT NOT NULL DEFAULT '',
	text         TEXT NOT NULL,
	date         TEXT NOT NULL DEFAULT '',
	updated_at   TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS hz_directives_workspace_idx ON hz_directives(workspace_id);

CREATE TABLE IF NOT EXISTS hz_evidence (
	target_kind TEXT NOT NULL,
	target_id   TEXT NOT NULL,
	chunk_id    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS hz_evidence_target_idx ON hz_evidence(target_kind, target_id);
CREATE INDEX IF NOT EXISTS hz_evidence_chunk_idx  ON hz_evidence(chunk_id);
";

pub fn sqlite_uri<Q: IntoQueryParams>(path: &str, query: Q) -> String {
    horizon_safety::sqlite_uri(path, query)
}

pub fn sqlite_uri_for_host<Q: IntoQueryParams>(path: &str, windows: bool, query: Q) -> String {
    horizon_safety::sqlite_uri_for_host(path, windows, query)
}

pub fn make_reference(id: &str, raw: &str) -> Reference {
    Reference {
        id: id.to_string(),
        hash: horizon_safety::sha256_hex(raw),
    }
}

pub fn scope_key(mut scope: Scope) -> String {
    if scope.source_ids.len() > 1 {
        scope.source_ids.sort();
        scope.source_ids.dedup();
    }
    let raw = crate::types::go_json_marshal(&scope).unwrap_or_else(|_| "{}".to_string());
    make_reference("scope", &raw).hash
}

pub fn sql_placeholders(n: usize) -> String {
    if n == 0 {
        return String::new();
    }
    let mut s = String::with_capacity(2 * n - 1);
    for i in 0..n {
        if i > 0 {
            s.push(',');
        }
        s.push('?');
    }
    s
}

pub(crate) fn path_exists(p: &Path) -> bool {
    fs::metadata(p).is_ok()
}

pub(crate) fn read_storage_manifest(dir: &Path) -> StoreResult<Option<StorageManifest>> {
    let p = dir.join(STORAGE_MANIFEST_NAME);
    match fs::read(&p) {
        Ok(raw) => {
            let m: StorageManifest = serde_json::from_slice(&raw)?;
            Ok(Some(m))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

pub(crate) fn write_storage_manifest(dir: &Path, mut m: StorageManifest) -> StoreResult<()> {
    m.version = 1;
    if m.schema_version == 0 {
        m.schema_version = CURRENT_BUSINESS_SCHEMA_VERSION;
    }
    let raw = serde_json::to_vec_pretty(&m)?;
    let tmp = dir.join(format!("{STORAGE_MANIFEST_NAME}.tmp"));
    fs::write(&tmp, &raw)?;
    set_path_mode(&tmp, 0o600);
    fs::rename(&tmp, dir.join(STORAGE_MANIFEST_NAME))?;
    Ok(())
}

pub fn is_unified_dir(directory: impl AsRef<Path>) -> bool {
    let dir = directory.as_ref();
    if let Ok(Some(m)) = read_storage_manifest(dir) {
        if m.layout == LAYOUT_SPLIT {
            return false;
        }
        if m.layout == LAYOUT_UNIFIED {
            return path_exists(&dir.join(HORIZON_DB_NAME));
        }
    }
    path_exists(&dir.join(HORIZON_DB_NAME))
}

pub fn tenant_exists(directory: impl AsRef<Path>) -> bool {
    let dir = directory.as_ref();
    is_unified_dir(dir) || path_exists(&dir.join(RECORDS_DB_NAME))
}

pub fn views_exist(directory: impl AsRef<Path>) -> bool {
    let dir = directory.as_ref();
    is_unified_dir(dir) || path_exists(&dir.join(VIEWS_DB_NAME))
}

pub fn overlay_path(directory: impl AsRef<Path>) -> PathBuf {
    let dir = directory.as_ref();
    if is_unified_dir(dir) {
        return dir.join(HORIZON_DB_NAME);
    }
    if path_exists(&dir.join(OVERLAY_DB_NAME)) {
        return dir.join(OVERLAY_DB_NAME);
    }
    if path_exists(&dir.join(ALT_OVERLAY_DB_NAME)) {
        return dir.join(ALT_OVERLAY_DB_NAME);
    }
    if let Ok(Some(m)) = read_storage_manifest(dir) {
        if !m.overlay_file.is_empty() {
            return dir.join(m.overlay_file);
        }
    }
    dir.join(OVERLAY_DB_NAME)
}

pub fn overlay_exists(directory: impl AsRef<Path>) -> bool {
    let dir = directory.as_ref();
    is_unified_dir(dir) || path_exists(&overlay_path(dir))
}

/// Thread-safe read-only connection pool for concurrent WAL readers.
pub struct ConnPool {
    state: Mutex<PoolState>,
    cond: Condvar,
    max_conns: usize,
    open_fn: Box<dyn Fn() -> StoreResult<Connection> + Send + Sync>,
}

struct PoolState {
    idle: Vec<Connection>,
    total: usize,
    closed: bool,
}

pub struct PooledConn {
    pool: Arc<ConnPool>,
    conn: Option<Connection>,
}

impl std::ops::Deref for PooledConn {
    type Target = Connection;
    fn deref(&self) -> &Self::Target {
        self.conn.as_ref().expect("pooled conn active")
    }
}

impl std::ops::DerefMut for PooledConn {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.conn.as_mut().expect("pooled conn active")
    }
}

impl Drop for PooledConn {
    fn drop(&mut self) {
        if let Some(c) = self.conn.take() {
            let drop_outside = {
                let mut st = self.pool.state.lock();
                if st.closed {
                    st.total = st.total.saturating_sub(1);
                    self.pool.cond.notify_one();
                    Some(c)
                } else {
                    st.idle.push(c);
                    self.pool.cond.notify_one();
                    None
                }
            };
            drop(drop_outside);
        }
    }
}

pub(crate) struct CachedTimelineEntry {
    pub token: String,
    pub raw: Box<[u8]>,
    pub state: Arc<TimelineState>,
}

/// Closable writer SQLite connection slot matching Go's `*sql.DB` `.Close()` lifecycle,
/// paired with transactionally coherent per-DB caches shared across `Store` and `Overlay`.
pub struct DbSlot {
    conn: Mutex<Option<Connection>>,
    hz_schema_ready: AtomicBool,
    last_writer_data_version: std::sync::atomic::AtomicI64,
    last_verified_total_changes: std::sync::atomic::AtomicU64,
    timelines_cache: Mutex<HashMap<String, CachedTimelineEntry>>,
    hz_projection_cache: Mutex<crate::timelines_ops::SlotHzProjectionCache>,
    timeline_save_ticks: std::sync::atomic::AtomicUsize,
}

pub struct DbGuard<'a>(parking_lot::MutexGuard<'a, Option<Connection>>);

impl std::ops::Deref for DbGuard<'_> {
    type Target = Connection;
    fn deref(&self) -> &Self::Target {
        self.0.as_ref().expect("sql: database is closed")
    }
}

impl std::ops::DerefMut for DbGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.0.as_mut().expect("sql: database is closed")
    }
}

impl DbSlot {
    pub fn new(conn: Connection) -> Self {
        let init_dv = conn
            .query_row("PRAGMA data_version", [], |r| r.get::<_, i64>(0))
            .unwrap_or(-1);
        let init_tc = conn.total_changes();
        Self {
            conn: Mutex::new(Some(conn)),
            hz_schema_ready: AtomicBool::new(false),
            last_writer_data_version: std::sync::atomic::AtomicI64::new(init_dv),
            last_verified_total_changes: std::sync::atomic::AtomicU64::new(init_tc),
            timelines_cache: Mutex::new(HashMap::new()),
            hz_projection_cache: Mutex::new(crate::timelines_ops::SlotHzProjectionCache::default()),
            timeline_save_ticks: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    pub fn lock_conn(&self) -> StoreResult<DbGuard<'_>> {
        let guard = self.conn.lock();
        if guard.is_none() {
            return Err(StoreError::other("sql: database is closed"));
        }
        Ok(DbGuard(guard))
    }

    pub fn lock(&self) -> DbGuard<'_> {
        self.lock_conn().expect("sql: database is closed")
    }

    pub fn is_closed(&self) -> bool {
        self.conn.lock().is_none()
    }

    pub fn close(&self) {
        let conn = self.conn.lock().take();
        self.hz_schema_ready.store(false, Ordering::Release);
        self.last_writer_data_version.store(-1, Ordering::Release);
        self.last_verified_total_changes.store(0, Ordering::Release);
        self.timelines_cache.lock().clear();
        self.hz_projection_cache.lock().clear();
        drop(conn);
    }

    #[inline]
    pub(crate) fn ack_internal_conn_changes(&self, writer_conn: &Connection) {
        self.last_verified_total_changes
            .store(writer_conn.total_changes(), Ordering::Release);
        if let Ok(dv) = writer_conn.query_row("PRAGMA data_version", [], |r| r.get::<_, i64>(0)) {
            self.last_writer_data_version.store(dv, Ordering::Release);
        }
    }

    /// Detects if another SQLite connection mutated the database file since our last writer transaction,
    /// invalidating in-memory caches when external SQL writes occur.
    pub(crate) fn sync_external_data_version(&self, writer_conn: &Connection) -> bool {
        if let Ok(dv) = writer_conn.query_row("PRAGMA data_version", [], |r| r.get::<_, i64>(0)) {
            let prev = self.last_writer_data_version.swap(dv, Ordering::AcqRel);
            if prev != -1 && prev != dv {
                self.timelines_cache.lock().clear();
                self.hz_projection_cache.lock().clear();
                return false;
            }
            return prev != -1;
        }
        false
    }

    pub(crate) fn try_fast_cached_timeline(
        &self,
        scope_key: &str,
        readonly: bool,
    ) -> StoreResult<Option<Option<(Arc<TimelineState>, String)>>> {
        if !self.timelines_cache.lock().contains_key(scope_key) {
            return Ok(None);
        }
        let Some(guard) = self.conn.try_lock() else {
            return Ok(None);
        };
        let Some(ref conn) = *guard else {
            return Err(StoreError::other("sql: database is closed"));
        };
        let tc_clean =
            conn.total_changes() == self.last_verified_total_changes.load(Ordering::Acquire);
        let tok_opt: Option<String> = {
            let mut stmt = match conn.prepare_cached("SELECT token FROM timelines WHERE scope=?1") {
                Ok(s) => s,
                Err(e) if readonly && e.to_string().contains("no such table") => {
                    return Ok(Some(None));
                }
                Err(e) => return Err(e.into()),
            };
            match stmt.query_row(params![scope_key], |r| r.get(0)) {
                Ok(tok) => Some(tok),
                Err(rusqlite::Error::QueryReturnedNoRows) => None,
                Err(e) if readonly && e.to_string().contains("no such table") => None,
                Err(e) => return Err(e.into()),
            }
        };
        let dv_clean = self.sync_external_data_version(conn);
        drop(guard);
        let Some(tok) = tok_opt else {
            self.timelines_cache.lock().remove(scope_key);
            return Ok(Some(None));
        };
        if !tc_clean || !dv_clean {
            return Ok(None);
        }
        let hit = self
            .timelines_cache
            .lock()
            .get(scope_key)
            .filter(|e| e.token == tok)
            .map(|e| (Arc::clone(&e.state), tok));
        Ok(hit.map(Some))
    }

    #[inline]
    pub(crate) fn is_hz_schema_ready(&self) -> bool {
        self.hz_schema_ready.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn mark_hz_schema_ready(&self) {
        self.hz_schema_ready.store(true, Ordering::Release);
    }

    pub(crate) fn get_cached_timeline_if_exact(
        &self,
        scope_key: &str,
        token: &str,
        raw: &[u8],
    ) -> Option<Arc<TimelineState>> {
        let hit = {
            let guard = self.timelines_cache.lock();
            guard
                .get(scope_key)
                .filter(|e| e.token == token && e.raw.as_ref() == raw)
                .map(|e| Arc::clone(&e.state))
        };
        if hit.is_some() {
            if let Some(cguard) = self.conn.try_lock() {
                if let Some(ref conn) = *cguard {
                    self.ack_internal_conn_changes(conn);
                }
            }
        }
        hit
    }

    pub(crate) fn put_cached_timeline(
        &self,
        scope_key: String,
        token: String,
        raw: Box<[u8]>,
        state: Arc<TimelineState>,
    ) {
        if let Some(guard) = self.conn.try_lock() {
            if let Some(ref conn) = *guard {
                let _ = conn.query_row("SELECT 1 FROM sqlite_schema LIMIT 1", [], |_| Ok(()));
                self.ack_internal_conn_changes(conn);
            }
        }
        self.timelines_cache.lock().insert(
            scope_key,
            CachedTimelineEntry {
                token,
                raw,
                state,
            },
        );
    }

    pub(crate) fn hz_projection_cache(
        &self,
    ) -> &Mutex<crate::timelines_ops::SlotHzProjectionCache> {
        &self.hz_projection_cache
    }

    #[inline]
    pub(crate) fn should_passive_checkpoint_on_save(&self) -> bool {
        let tick = self.timeline_save_ticks.fetch_add(1, Ordering::Relaxed) + 1;
        tick.is_multiple_of(32)
    }
}

impl ConnPool {
    pub fn new(
        max_conns: usize,
        open_fn: impl Fn() -> StoreResult<Connection> + Send + Sync + 'static,
    ) -> StoreResult<Self> {
        Ok(Self {
            state: Mutex::new(PoolState {
                idle: Vec::new(),
                total: 0,
                closed: false,
            }),
            cond: Condvar::new(),
            max_conns: max_conns.max(1),
            open_fn: Box::new(open_fn),
        })
    }

    pub fn from_single(conn: Connection) -> Self {
        Self {
            state: Mutex::new(PoolState {
                idle: vec![conn],
                total: 1,
                closed: false,
            }),
            cond: Condvar::new(),
            max_conns: 1,
            open_fn: Box::new(|| Err(StoreError::other("single-connection pool cannot expand"))),
        }
    }

    pub fn acquire(self: &Arc<Self>) -> StoreResult<PooledConn> {
        loop {
            let should_open = {
                let mut st = self.state.lock();
                if st.closed {
                    return Err(StoreError::other("sql: database is closed"));
                }
                if let Some(conn) = st.idle.pop() {
                    return Ok(PooledConn {
                        pool: Arc::clone(self),
                        conn: Some(conn),
                    });
                }
                if st.total < self.max_conns {
                    st.total += 1;
                    true
                } else {
                    self.cond.wait(&mut st);
                    false
                }
            };
            if should_open {
                match (self.open_fn)() {
                    Ok(conn) => {
                        return Ok(PooledConn {
                            pool: Arc::clone(self),
                            conn: Some(conn),
                        })
                    }
                    Err(e) => {
                        let mut st = self.state.lock();
                        st.total = st.total.saturating_sub(1);
                        self.cond.notify_one();
                        return Err(e);
                    }
                }
            }
        }
    }

    pub fn is_closed(&self) -> bool {
        self.state.lock().closed
    }

    pub fn close(&self) {
        let idle = {
            let mut st = self.state.lock();
            st.closed = true;
            let dropped = st.idle.len();
            st.total = st.total.saturating_sub(dropped);
            self.cond.notify_all();
            std::mem::take(&mut st.idle)
        };
        drop(idle);
    }
}

pub(crate) enum ReadHandle<'a> {
    Pooled(PooledConn),
    Locked(DbGuard<'a>),
}

impl std::ops::Deref for ReadHandle<'_> {
    type Target = Connection;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Pooled(p) => p,
            Self::Locked(g) => g,
        }
    }
}

#[derive(Clone, Copy)]
struct FileStamp {
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    size: u64,
    mtime: Option<SystemTime>,
}

impl FileStamp {
    fn capture(path: &Path) -> std::io::Result<Self> {
        let meta = fs::metadata(path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Ok(Self {
                dev: meta.dev(),
                ino: meta.ino(),
                size: meta.len(),
                mtime: meta.modified().ok(),
            })
        }
        #[cfg(not(unix))]
        {
            Ok(Self {
                size: meta.len(),
                mtime: meta.modified().ok(),
            })
        }
    }

    fn verify(&self, path: &Path) -> StoreResult<()> {
        let Ok(now) = fs::metadata(path) else {
            return Err(StoreError::Changed);
        };
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if now.dev() != self.dev || now.ino() != self.ino {
                return Err(StoreError::Changed);
            }
        }
        if now.len() != self.size || now.modified().ok() != self.mtime {
            return Err(StoreError::Changed);
        }
        Ok(())
    }
}

pub(crate) fn is_wal_file(path: &Path) -> std::io::Result<bool> {
    let mut f = fs::File::open(path)?;
    let mut header = [0u8; 20];
    match f.read_exact(&mut header) {
        Ok(()) => Ok(header[18] == 2 && header[19] == 2),
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(e),
    }
}

pub type UnchangedCheckFn = Arc<dyn Fn() -> StoreResult<()> + Send + Sync>;

pub fn open_reader_db(path: impl AsRef<Path>) -> StoreResult<(Connection, UnchangedCheckFn)> {
    let p = path.as_ref().to_path_buf();
    for attempt in 0..2 {
        match try_open_reader_db(&p) {
            Ok(res) => return Ok(res),
            Err(StoreError::Io(ref io_err)) if io_err.kind() == std::io::ErrorKind::NotFound => {
                return Err(StoreError::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    io_err.to_string(),
                )));
            }
            Err(e) if attempt == 1 => return Err(e),
            Err(_) => continue,
        }
    }
    unreachable!()
}

fn try_open_reader_db(path: &Path) -> StoreResult<(Connection, UnchangedCheckFn)> {
    let wal = is_wal_file(path)?;
    let wal_path = PathBuf::from(format!("{}-wal", path.display()));
    let shm_path = PathBuf::from(format!("{}-shm", path.display()));
    let stamp = if wal && !(path_exists(&wal_path) && path_exists(&shm_path)) {
        Some(FileStamp::capture(path)?)
    } else {
        None
    };

    let path_str = path.to_string_lossy();
    let uri = if stamp.is_some() {
        sqlite_uri(&path_str, [("mode", "ro"), ("immutable", "1")])
    } else {
        sqlite_uri(&path_str, [("mode", "ro")])
    };
    let conn = Connection::open_with_flags(
        &uri,
        OpenFlags::SQLITE_OPEN_READ_ONLY
            | OpenFlags::SQLITE_OPEN_URI
            | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    conn.busy_timeout(Duration::from_millis(10_000))?;
    let _: i64 = conn.query_row("SELECT count(*) FROM sqlite_schema", [], |r| r.get(0))?;

    let check: UnchangedCheckFn = match stamp {
        None => Arc::new(|| Ok(())),
        Some(st) => {
            let p_owned = path.to_path_buf();
            Arc::new(move || st.verify(&p_owned))
        }
    };
    Ok((conn, check))
}

pub fn retryable(err: &StoreError) -> bool {
    match err {
        StoreError::Changed => true,
        StoreError::Sqlite(rusqlite::Error::SqliteFailure(ffi, _)) => {
            let code = ffi.extended_code;
            let primary = code & 0xff;
            primary == rusqlite::ffi::SQLITE_BUSY
                || primary == rusqlite::ffi::SQLITE_LOCKED
                || matches!(
                    code,
                    rusqlite::ffi::SQLITE_READONLY_RECOVERY
                        | rusqlite::ffi::SQLITE_READONLY_CANTINIT
                        | rusqlite::ffi::SQLITE_READONLY_DIRECTORY
                        | rusqlite::ffi::SQLITE_READONLY_ROLLBACK
                )
        }
        _ => false,
    }
}

pub(crate) fn open_unified_writer_conn(path: &Path, readonly: bool) -> StoreResult<Connection> {
    let flags = if readonly {
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX
    } else {
        OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_CREATE
            | OpenFlags::SQLITE_OPEN_NO_MUTEX
    };
    let conn = Connection::open_with_flags(path, flags)?;
    conn.busy_timeout(Duration::from_millis(5_000))?;
    if readonly {
        conn.execute_batch("PRAGMA foreign_keys=ON;")?;
    } else {
        conn.execute_batch("PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON;")?;
    }
    Ok(conn)
}

pub(crate) fn open_unified_reader_conn(path: &Path) -> StoreResult<Connection> {
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    conn.busy_timeout(Duration::from_millis(5_000))?;
    conn.execute_batch(
        "PRAGMA foreign_keys=ON; PRAGMA query_only=ON; PRAGMA cache_size=-1000;",
    )?;
    Ok(conn)
}

pub(crate) fn open_records_conn(path: &Path, readonly: bool) -> StoreResult<Connection> {
    let flags = if readonly {
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX
    } else {
        OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_CREATE
            | OpenFlags::SQLITE_OPEN_NO_MUTEX
    };
    let conn = Connection::open_with_flags(path, flags)?;
    conn.busy_timeout(Duration::from_millis(10_000))?;
    Ok(conn)
}

pub(crate) struct AuxHandles {
    pub(crate) db: Arc<DbSlot>,
    pub(crate) readers: Option<Arc<ConnPool>>,
}

pub struct RuntimeHandle {
    stop_fn: Option<Box<dyn FnOnce() + Send>>,
}

impl RuntimeHandle {
    pub(crate) fn new(stop_fn: impl FnOnce() + Send + 'static) -> Self {
        Self {
            stop_fn: Some(Box::new(stop_fn)),
        }
    }

    pub fn stop(mut self) {
        if let Some(f) = self.stop_fn.take() {
            f();
        }
    }
}

impl Drop for RuntimeHandle {
    fn drop(&mut self) {
        if let Some(f) = self.stop_fn.take() {
            f();
        }
    }
}

#[derive(Clone)]
pub struct Store {
    inner: Arc<StoreInner>,
}

impl std::ops::Deref for Store {
    type Target = StoreInner;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

pub struct StoreInner {
    pub(crate) db: Arc<DbSlot>,
    pub(crate) runtime_readers: Mutex<Option<Arc<ConnPool>>>,
    pub(crate) unified_readers: Option<Arc<ConnPool>>,
    pub(crate) dir: PathBuf,
    pub(crate) path: PathBuf,
    pub(crate) readonly: bool,
    pub(crate) unified: bool,
    pub(crate) aux: Mutex<Option<AuxHandles>>,
    pub(crate) fts: bool,
    pub(crate) running: AtomicBool,
    pub(crate) logger: Mutex<Option<Arc<dyn Fn(&str) + Send + Sync>>>,
    pub(crate) unchanged: Option<UnchangedCheckFn>,
    pub(crate) has_attachments: AtomicBool,
    pub(crate) has_any_attachments: AtomicBool,
    pub(crate) extractions_mu: Mutex<()>,
    pub(crate) extractions_ready: AtomicBool,
    pub(crate) vector_cache: Mutex<HashMap<String, Vec<f32>>>,
    pub(crate) embed_hook: Mutex<Option<EmbedHookFn>>,
    pub(crate) index_state: Arc<crate::query_index::StoreIndexState>,
}

#[derive(Clone)]
pub struct Overlay {
    pub(crate) db: Arc<DbSlot>,
    pub(crate) readers: Option<Arc<ConnPool>>,
    pub(crate) readonly: bool,
    pub(crate) borrowed: bool,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct InternalRecord {
    pub id: String,
    pub kind: String,
    pub scope: String,
    pub content: String,
    pub workspace_id: Option<String>,
    pub session_id: Option<String>,
    pub date: Option<String>,
    pub state: String,
    pub created_at: String,
    pub data: JsonMap<String, JsonValue>,
    pub raw: String,
    pub search_text: String,
    pub vector_text: String,
    pub seq: i64,
    pub version_id: i64,
    pub write_revision: i64,
    pub token_count: i64,
    pub has_content: bool,
}

impl InternalRecord {
    pub(crate) fn decode_from_raw(raw: &str) -> StoreResult<Self> {
        Self::decode_from_raw_with_value(raw).map(|(r, _)| r)
    }

    pub(crate) fn decode_from_raw_with_value(raw: &str) -> StoreResult<(Self, JsonValue)> {
        let val: JsonValue = crate::types::decode_json_lenient(raw)?;
        let Some(obj) = val.as_object() else {
            return Err(StoreError::other("invalid record JSON: expected object"));
        };
        let get_str = |k: &str| -> StoreResult<String> {
            match obj.get(k) {
                None | Some(JsonValue::Null) => Ok(String::new()),
                Some(JsonValue::String(s)) => Ok(s.clone()),
                Some(_) => Err(StoreError::other(format!("field {k} must be string"))),
            }
        };
        let get_opt_str = |k: &str| -> StoreResult<Option<String>> {
            match obj.get(k) {
                None | Some(JsonValue::Null) => Ok(None),
                Some(JsonValue::String(s)) => Ok(Some(s.clone())),
                Some(_) => Err(StoreError::other(format!("field {k} must be string or null"))),
            }
        };
        let has_content = obj.contains_key("content");
        let data = match obj.get("data") {
            None | Some(JsonValue::Null) => JsonMap::new(),
            Some(JsonValue::Object(m)) => m.clone(),
            Some(_) => return Err(StoreError::other("field data must be object")),
        };
        let rec = Self {
            id: get_str("id")?,
            kind: get_str("kind")?,
            scope: get_str("scope")?,
            content: get_str("content")?,
            workspace_id: get_opt_str("workspaceId")?,
            session_id: get_opt_str("sessionId")?,
            date: get_opt_str("date")?,
            state: get_str("state")?,
            created_at: get_str("createdAt")?,
            data,
            raw: raw.to_string(),
            has_content,
            ..Default::default()
        };
        Ok((rec, val))
    }

    pub(crate) fn data_source_id(&self) -> &str {
        self.data
            .get("sourceId")
            .and_then(|v| v.as_str())
            .unwrap_or("")
    }
}

pub(crate) fn visible_record(r: &InternalRecord, scope: &Scope) -> bool {
    if !scope.source_ids.is_empty() {
        let sid = r.data_source_id();
        if !scope.source_ids.iter().any(|s| s == sid) {
            return false;
        }
    }
    if r.scope == "project" {
        return scope
            .workspace_id
            .as_deref()
            .is_some_and(|ws| !ws.is_empty() && r.workspace_id.as_deref() == Some(ws));
    }
    if r.scope == "session" {
        return scope.session_id.as_deref().is_some_and(|sess| {
            !sess.is_empty()
                && r.session_id.as_deref() == Some(sess)
                && r.workspace_id == scope.workspace_id
        });
    }
    true
}

pub(crate) fn is_head_record(r: &InternalRecord, scope: &Scope) -> bool {
    visible_record(r, scope)
        && r.state == "active"
        && r.kind != "memory-document"
        && r.kind != "memory-index"
        && r.kind != "memory-source"
}

impl ResolvedScope {
    pub(crate) fn allows_internal_record(&self, r: &InternalRecord) -> bool {
        if !self.has_restrictions {
            return true;
        }
        let sid = r.data_source_id();
        if self.unrestricted_sources.get(sid).copied().unwrap_or(false) {
            return true;
        }
        self.restricted_ids.get(&r.id).copied().unwrap_or(false)
    }
}

pub fn business_schema_version(conn: &Connection) -> StoreResult<i32> {
    let exists: i64 = conn.query_row(
        "SELECT count(*) FROM sqlite_schema WHERE type='table' AND name='schema_migrations'",
        [],
        |r| r.get(0),
    )?;
    if exists == 0 {
        return Ok(0);
    }
    let v: Option<i32> =
        conn.query_row("SELECT MAX(version) FROM schema_migrations", [], |r| r.get(0))?;
    Ok(v.unwrap_or(0))
}

fn ensure_table_columns_tx(tx: &Transaction<'_>, table: &str, defs: &[&str]) -> StoreResult<()> {
    let mut cols = HashSet::new();
    {
        let mut stmt = tx.prepare(&format!("SELECT name FROM pragma_table_info('{table}')"))?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let name: String = row.get(0)?;
            cols.insert(name);
        }
    }
    for col_def in defs {
        let name = col_def.split_whitespace().next().unwrap_or("");
        if cols.contains(name) {
            continue;
        }
        let sql = format!("ALTER TABLE {table} ADD COLUMN {col_def}");
        if let Err(e) = tx.execute_batch(&sql) {
            if !e.to_string().contains("duplicate column name") {
                return Err(e.into());
            }
        }
    }
    Ok(())
}

pub(crate) fn ensure_hz_views_schema_cached_tx(
    tx: &Transaction<'_>,
    slot: Option<&DbSlot>,
) -> StoreResult<()> {
    if slot.is_some_and(|s| s.is_hz_schema_ready()) {
        return Ok(());
    }
    ensure_hz_views_schema_tx(tx)?;
    if let Some(s) = slot {
        s.mark_hz_schema_ready();
    }
    Ok(())
}

pub(crate) fn ensure_hz_views_schema_tx(tx: &Transaction<'_>) -> StoreResult<()> {
    let ready_count: i64 = tx
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND ((name='hz_records' AND sql LIKE '%consolidated%') OR name IN ('hz_threads','hz_chunks','hz_events','hz_facts','hz_directives','hz_evidence'))",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);
    if ready_count == 7 {
        return Ok(());
    }
    tx.execute_batch(HZ_VIEWS_SCHEMA)?;
    let mut has_consolidated = false;
    {
        let mut stmt = tx.prepare("PRAGMA table_info(hz_records)")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let name: String = row.get(1)?;
            if name == "consolidated" {
                has_consolidated = true;
            }
        }
    }
    if !has_consolidated {
        tx.execute_batch(
            "ALTER TABLE hz_records ADD COLUMN consolidated INTEGER NOT NULL DEFAULT 0",
        )?;
    }
    Ok(())
}

pub(crate) fn migrate_link_backfills_schema_tx(tx: &Transaction<'_>) -> StoreResult<()> {
    tx.execute_batch(SPAN_INDEX_SCHEMA)?;
    tx.execute_batch(
        "CREATE TABLE IF NOT EXISTS horizon_extractions (
	cache_key TEXT PRIMARY KEY,
	source_id TEXT NOT NULL DEFAULT '',
	model_sig TEXT NOT NULL DEFAULT '',
	records_json TEXT NOT NULL,
	payload_json TEXT NOT NULL,
	created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_horizon_extractions_source ON horizon_extractions(source_id);",
    )?;

    let mut col_count = 0usize;
    let mut has_scope_json = false;
    let mut scope_key_pk = 0i32;
    let mut extract_key_pk = 0i32;
    let mut backfill_id_pk = 0i32;
    {
        let mut stmt =
            tx.prepare("SELECT name, pk FROM pragma_table_info('horizon_link_backfills')")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let name: String = row.get(0)?;
            let pk: i32 = row.get(1)?;
            col_count += 1;
            match name.as_str() {
                "scope_json" => has_scope_json = true,
                "scope_key" => scope_key_pk = pk,
                "extraction_key" => extract_key_pk = pk,
                "backfill_id" => backfill_id_pk = pk,
                _ => {}
            }
        }
    }

    if col_count == 0 {
        tx.execute_batch(
            "CREATE TABLE IF NOT EXISTS horizon_link_backfills (
	scope_key TEXT NOT NULL DEFAULT '',
	extraction_key TEXT NOT NULL,
	backfill_id TEXT NOT NULL DEFAULT '',
	scope_json TEXT NOT NULL DEFAULT '',
	source_id TEXT NOT NULL DEFAULT '',
	records_json TEXT NOT NULL,
	batch_memory_json TEXT NOT NULL,
	status TEXT NOT NULL DEFAULT 'pending',
	reason TEXT NOT NULL DEFAULT '',
	created_at TEXT NOT NULL,
	verified_at TEXT NOT NULL DEFAULT '',
	PRIMARY KEY(scope_key, extraction_key)
);
CREATE INDEX IF NOT EXISTS idx_horizon_link_backfills_scope_status ON horizon_link_backfills(scope_key, status, created_at);",
        )?;
        return Ok(());
    }

    if scope_key_pk == 0 || extract_key_pk == 0 || backfill_id_pk != 0 {
        let scope_json_expr = if has_scope_json {
            "COALESCE(scope_json, '')"
        } else {
            "''"
        };
        tx.execute_batch("DROP TABLE IF EXISTS horizon_link_backfills_v3_mig")?;
        tx.execute_batch(
            "CREATE TABLE horizon_link_backfills_v3_mig (
	scope_key TEXT NOT NULL DEFAULT '',
	extraction_key TEXT NOT NULL,
	backfill_id TEXT NOT NULL DEFAULT '',
	scope_json TEXT NOT NULL DEFAULT '',
	source_id TEXT NOT NULL DEFAULT '',
	records_json TEXT NOT NULL,
	batch_memory_json TEXT NOT NULL,
	status TEXT NOT NULL DEFAULT 'pending',
	reason TEXT NOT NULL DEFAULT '',
	created_at TEXT NOT NULL,
	verified_at TEXT NOT NULL DEFAULT '',
	PRIMARY KEY(scope_key, extraction_key)
)",
        )?;
        tx.execute_batch(&format!(
            "INSERT OR REPLACE INTO horizon_link_backfills_v3_mig(
	scope_key, extraction_key, backfill_id, scope_json, source_id, records_json, batch_memory_json, status, reason, created_at, verified_at
)
SELECT
	scope_key,
	COALESCE(NULLIF(extraction_key, ''), backfill_id),
	backfill_id,
	{scope_json_expr},
	source_id,
	records_json,
	batch_memory_json,
	status,
	reason,
	created_at,
	verified_at
FROM horizon_link_backfills ORDER BY rowid ASC"
        ))?;
        tx.execute_batch("DROP TABLE horizon_link_backfills")?;
        tx.execute_batch(
            "ALTER TABLE horizon_link_backfills_v3_mig RENAME TO horizon_link_backfills",
        )?;
        tx.execute_batch(
            "CREATE INDEX IF NOT EXISTS idx_horizon_link_backfills_scope_status ON horizon_link_backfills(scope_key, status, created_at)",
        )?;
    } else if !has_scope_json {
        if let Err(e) = tx.execute_batch(
            "ALTER TABLE horizon_link_backfills ADD COLUMN scope_json TEXT NOT NULL DEFAULT ''",
        ) {
            if !e.to_string().to_ascii_lowercase().contains("duplicate column") {
                return Err(e.into());
            }
        }
    }

    let default_key = scope_key(Scope::default());
    let mut fixes = Vec::new();
    {
        let mut stmt = tx.prepare(
            "SELECT scope_key, extraction_key, COALESCE(scope_json, '') FROM horizon_link_backfills",
        )?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let s_key: String = row.get(0)?;
            let e_key: String = row.get(1)?;
            let s_json: String = row.get(2)?;
            if s_json.trim().is_empty() && s_key == default_key {
                fixes.push((s_key, e_key));
            }
        }
    }
    for (s_key, e_key) in fixes {
        tx.execute(
            "UPDATE horizon_link_backfills SET scope_json = '{}' WHERE scope_key = ?1 AND extraction_key = ?2",
            params![s_key, e_key],
        )?;
    }
    Ok(())
}

fn migrate_view_versions_pk_to_generation_tx(tx: &Transaction<'_>) -> StoreResult<()> {
    let mut has_raw_rev = false;
    let mut gen_pk = 0i32;
    let mut res_ver_pk = 0i32;
    let mut col_count = 0usize;
    {
        let mut stmt = tx.prepare("SELECT name, pk FROM pragma_table_info('view_versions')")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let name: String = row.get(0)?;
            let pk: i32 = row.get(1)?;
            col_count += 1;
            if name == "raw_revision" {
                has_raw_rev = true;
            }
            if name == "generation" {
                gen_pk = pk;
            }
            if name == "result_version" {
                res_ver_pk = pk;
            }
        }
    }
    if col_count == 0 {
        tx.execute_batch(VIEW_VERSIONS_SCHEMA)?;
        return Ok(());
    }
    if gen_pk > 0 && res_ver_pk == 0 && has_raw_rev {
        tx.execute_batch(
            "CREATE INDEX IF NOT EXISTS view_versions_resver_idx ON view_versions(view_id, scope, result_version, generation DESC)",
        )?;
        return Ok(());
    }

    let mut conflicts = Vec::new();
    {
        let mut stmt = tx.prepare(
            "SELECT view_id, scope, generation, COUNT(*), GROUP_CONCAT(result_version, ',')
             FROM view_versions
             GROUP BY view_id, scope, generation
             HAVING COUNT(*) > 1
             ORDER BY view_id, scope, generation",
        )?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let vid: String = row.get(0)?;
            let sc: String = row.get(1)?;
            let gen: i64 = row.get(2)?;
            let cnt: i64 = row.get(3)?;
            let vers: String = row.get(4)?;
            conflicts.push(format!(
                "(view_id={vid}, scope={sc}, generation={gen}, count={cnt}, versions=[{vers}])"
            ));
        }
    }
    if !conflicts.is_empty() {
        return Err(StoreError::ViewVersionMigrationConflict(format!(
            "duplicate (view_id, scope, generation) rows in legacy view_versions: {}",
            conflicts.join("; ")
        )));
    }

    let base_expr = "COALESCE(NULLIF(json_extract(dependency_manifest_json, '$.rawRevision'), ''), NULLIF(json_extract(snapshot_json, '$.rawRevision'), ''), '')";
    let raw_rev_expr = if has_raw_rev {
        format!("COALESCE(NULLIF(raw_revision, ''), {base_expr})")
    } else {
        base_expr.to_string()
    };

    tx.execute_batch("DROP TABLE IF EXISTS view_versions_v3_mig")?;
    tx.execute_batch(
        "CREATE TABLE view_versions_v3_mig(
 view_id TEXT NOT NULL,
 scope TEXT NOT NULL,
 generation INTEGER NOT NULL,
 result_version TEXT NOT NULL,
 raw_revision TEXT NOT NULL DEFAULT '',
 spec_version INTEGER NOT NULL DEFAULT 1,
 spec_json TEXT NOT NULL,
 snapshot_json TEXT NOT NULL,
 dependency_manifest_json TEXT NOT NULL,
 retained INTEGER NOT NULL DEFAULT 0,
 published_op_id TEXT NOT NULL DEFAULT '',
 created_at TEXT NOT NULL,
 PRIMARY KEY(view_id, scope, generation)
)",
    )?;
    tx.execute_batch(&format!(
        "INSERT INTO view_versions_v3_mig(
 view_id, scope, generation, result_version, raw_revision,
 spec_version, spec_json, snapshot_json, dependency_manifest_json, retained, published_op_id, created_at
)
SELECT
 view_id, scope, generation, result_version, {raw_rev_expr},
 spec_version, spec_json, snapshot_json, dependency_manifest_json, retained, published_op_id, created_at
FROM view_versions ORDER BY rowid ASC"
    ))?;
    tx.execute_batch("DROP TABLE view_versions")?;
    tx.execute_batch("ALTER TABLE view_versions_v3_mig RENAME TO view_versions")?;
    tx.execute_batch(
        "CREATE INDEX IF NOT EXISTS view_versions_resver_idx ON view_versions(view_id, scope, result_version, generation DESC)",
    )?;
    Ok(())
}

fn run_ordered_migrations(
    conn: &mut Connection,
    domain: &str,
    steps: &[(i32, &str, fn(&Transaction<'_>) -> StoreResult<()>)],
) -> StoreResult<()> {
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    tx.execute_batch(SCHEMA_MIGRATIONS_TABLE)?;
    let now = Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Nanos, true);
    for (ver, name, apply_fn) in steps {
        let full_name = format!("{domain}:{name}");
        let exists_count: i64 = tx.query_row(
            "SELECT count(*) FROM schema_migrations WHERE version = ?1 AND name = ?2",
            params![ver, full_name],
            |r| r.get(0),
        )?;
        apply_fn(&tx)?;
        if exists_count == 0 {
            tx.execute(
                "INSERT OR REPLACE INTO schema_migrations(version, name, applied_at) VALUES(?1, ?2, ?3)",
                params![ver, full_name, now],
            )?;
        }
    }
    tx.commit()?;
    Ok(())
}

pub(crate) fn migrate_records_schema(conn: &mut Connection) -> StoreResult<()> {
    run_ordered_migrations(
        conn,
        "records",
        &[
            (1, "records_v1_baseline", |_tx| Ok(())),
            (
                2,
                "records_v2_streams_receipts_attachments",
                |tx| {
                    tx.execute_batch(SOURCE_STREAMS_SCHEMA)?;
                    tx.execute_batch(WRITE_RECEIPTS_SCHEMA)?;
                    tx.execute_batch(SOURCE_ATTACHMENTS_SCHEMA)?;
                    Ok(())
                },
            ),
            (3, "records_v3_hz_views", ensure_hz_views_schema_tx),
            (4, "records_v4_hz_directives", ensure_hz_views_schema_tx),
        ],
    )
}

pub(crate) fn migrate_overlay_schema(conn: &mut Connection) -> StoreResult<()> {
    run_ordered_migrations(
        conn,
        "overlay",
        &[
            (1, "overlay_v1_baseline", |_tx| Ok(())),
            (2, "overlay_v2_hz_views", ensure_hz_views_schema_tx),
            (
                3,
                "overlay_v3_hz_directives",
                crate::timelines_ops::backfill_hz_directives_from_timelines_tx,
            ),
        ],
    )
}

pub(crate) fn migrate_aux_schema(conn: &mut Connection) -> StoreResult<()> {
    run_ordered_migrations(
        conn,
        "aux",
        &[
            (1, "aux_v1_baseline", |_tx| Ok(())),
            (
                2,
                "aux_v2_versions_subscriptions",
                |tx| {
                    ensure_table_columns_tx(
                        tx,
                        "operations",
                        &["write_receipt_id TEXT NOT NULL DEFAULT ''"],
                    )?;
                    ensure_table_columns_tx(
                        tx,
                        "ops_steps",
                        &[
                            "provider_kind TEXT NOT NULL DEFAULT ''",
                            "call_type TEXT NOT NULL DEFAULT ''",
                        ],
                    )?;
                    tx.execute_batch(VIEW_VERSIONS_SCHEMA)?;
                    Ok(())
                },
            ),
            (
                3,
                "aux_v3_publish_generation",
                |tx| {
                    migrate_view_versions_pk_to_generation_tx(tx)?;
                    migrate_link_backfills_schema_tx(tx)?;
                    tx.execute_batch(VIEW_GENERATION_SEQ_SCHEMA)?;
                    tx.execute_batch(
                        "INSERT INTO view_generation_seq(view_id, scope, max_generation)
                         SELECT view_id, scope, MAX(generation) FROM view_versions
                         GROUP BY view_id, scope
                         ON CONFLICT(view_id, scope) DO UPDATE SET
                           max_generation = CASE WHEN excluded.max_generation > view_generation_seq.max_generation THEN excluded.max_generation ELSE view_generation_seq.max_generation END",
                    )?;
                    tx.execute_batch("DROP TABLE IF EXISTS view_subscriptions")?;
                    tx.execute_batch("DROP TABLE IF EXISTS view_deliveries")?;
                    Ok(())
                },
            ),
        ],
    )
}

pub(crate) fn initialize_records_conn(conn: &mut Connection) -> StoreResult<()> {
    let sql = format!(
        "PRAGMA journal_mode=WAL;
PRAGMA journal_size_limit=2097152;
PRAGMA wal_autocheckpoint=200;
PRAGMA cache_size=-1000;
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS record_versions(
 id TEXT NOT NULL, seq INTEGER NOT NULL, rev_from INTEGER NOT NULL, rev_to INTEGER,
 record_json TEXT NOT NULL, search_text TEXT NOT NULL, vector_text TEXT NOT NULL,
 kind TEXT NOT NULL, scope TEXT NOT NULL, workspace_id TEXT, session_id TEXT,
 date TEXT, state TEXT NOT NULL, status_json TEXT, created_at TEXT NOT NULL,
 PRIMARY KEY(id,rev_from));
CREATE INDEX IF NOT EXISTS record_versions_revision ON record_versions(rev_from,rev_to,seq);
CREATE UNIQUE INDEX IF NOT EXISTS record_versions_current ON record_versions(id) WHERE rev_to IS NULL;
CREATE TABLE IF NOT EXISTS embeddings(text_hash TEXT NOT NULL, model TEXT NOT NULL, prefix TEXT NOT NULL,
 vector BLOB NOT NULL, PRIMARY KEY(text_hash,model,prefix));
CREATE TABLE IF NOT EXISTS lexical_documents(version_id INTEGER PRIMARY KEY, tokens TEXT NOT NULL, token_count INTEGER NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS lexical_fts USING fts5(tokens, content='lexical_documents', content_rowid='version_id',
 tokenize=\"unicode61 remove_diacritics 0 categories 'L* N* M* S* Co Cn' tokenchars '-_:'\");
CREATE VIRTUAL TABLE IF NOT EXISTS lexical_terms USING fts5vocab(lexical_fts, 'instance');
{DERIVED_SCHEMA}
INSERT OR IGNORE INTO meta VALUES('schema','1'),('tokenizer','ts-v1'),('revision','0'),('seq','0'),
 ('digest','{EMPTY_REVISION}'),('revision/{EMPTY_REVISION}','0');"
    );
    conn.execute_batch(&sql)?;
    migrate_records_schema(conn)
}

pub(crate) fn initialize_unified_conn(conn: &mut Connection) -> StoreResult<()> {
    conn.execute_batch(
        "PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA busy_timeout=5000;
PRAGMA foreign_keys=ON;
PRAGMA journal_size_limit=1048576;
PRAGMA wal_autocheckpoint=100;
PRAGMA cache_size=-1000;",
    )?;
    initialize_records_conn(conn)?;
    let extra = format!(
        "CREATE TABLE IF NOT EXISTS overlays(scope TEXT PRIMARY KEY,token TEXT NOT NULL,payload TEXT NOT NULL);
{TIMELINES_SCHEMA};
{VIEWS_TABLE_SCHEMA}
{OPERATIONS_TABLE_SCHEMA}"
    );
    conn.execute_batch(&extra)?;
    migrate_overlay_schema(conn)?;
    migrate_aux_schema(conn)?;
    conn.execute_batch(
        "PRAGMA journal_size_limit=1048576; PRAGMA wal_autocheckpoint=100; PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON;",
    )?;
    Ok(())
}

fn abs_path(p: &Path) -> StoreResult<PathBuf> {
    if p.is_absolute() {
        Ok(p.to_path_buf())
    } else {
        Ok(std::env::current_dir()?.join(p))
    }
}

pub fn open_tenant(directory: impl AsRef<Path>, readonly: bool) -> StoreResult<Store> {
    let dir = directory.as_ref();
    if is_unified_dir(dir) {
        return open_unified(dir, readonly);
    }
    if path_exists(&dir.join(RECORDS_DB_NAME)) {
        return Err(StoreError::LegacySplitStore(dir.display().to_string()));
    }
    open_unified(dir, readonly)
}

pub fn open_unified(directory: impl AsRef<Path>, readonly: bool) -> StoreResult<Store> {
    let abs_dir = abs_path(directory.as_ref())?;
    let path = abs_dir.join(HORIZON_DB_NAME);
    if !readonly {
        fs::create_dir_all(&abs_dir)?;
        set_path_mode(&abs_dir, 0o700);
        if !path_exists(&path) {
            if let Ok(f) = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
            {
                set_file_mode(&f, 0o600);
            }
        }
    }
    let mut conn = open_unified_writer_conn(&path, readonly)?;
    if !readonly {
        initialize_unified_conn(&mut conn)?;
    }
    let tables: i64 = conn.query_row(
        "SELECT count(*) FROM sqlite_schema WHERE name IN ('lexical_documents','lexical_terms')",
        [],
        |r| r.get(0),
    )?;
    let unified_readers = if !readonly {
        let p_clone = path.clone();
        Some(Arc::new(ConnPool::new(4, move || {
            open_unified_reader_conn(&p_clone)
        })?))
    } else {
        None
    };
    let store = Store {
        inner: Arc::new(StoreInner {
            db: Arc::new(DbSlot::new(conn)),
            runtime_readers: Mutex::new(None),
            unified_readers,
            dir: abs_dir,
            path,
            readonly,
            unified: true,
            aux: Mutex::new(None),
            fts: tables == 2,
            running: AtomicBool::new(false),
            logger: Mutex::new(None),
            unchanged: None,
            has_attachments: AtomicBool::new(false),
            has_any_attachments: AtomicBool::new(false),
            extractions_mu: Mutex::new(()),
            extractions_ready: AtomicBool::new(!readonly),
            vector_cache: Mutex::new(HashMap::new()),
            embed_hook: Mutex::new(None),
            index_state: Arc::new(crate::query_index::StoreIndexState::default()),
        }),
    };
    store.refresh_attachment_flag();
    Ok(store)
}

pub fn open(directory: impl AsRef<Path>, readonly: bool) -> StoreResult<Store> {
    let dir = directory.as_ref();
    if is_unified_dir(dir) {
        return open_unified(dir, readonly);
    }
    let abs_dir = abs_path(dir)?;
    if !readonly {
        fs::create_dir_all(&abs_dir)?;
        set_path_mode(&abs_dir, 0o700);
    }
    let path = abs_dir.join(RECORDS_DB_NAME);
    let mut conn = open_records_conn(&path, readonly)?;
    if !readonly {
        initialize_records_conn(&mut conn)?;
    }
    let tables: i64 = conn.query_row(
        "SELECT count(*) FROM sqlite_schema WHERE name IN ('lexical_documents','lexical_terms')",
        [],
        |r| r.get(0),
    )?;
    let store = Store {
        inner: Arc::new(StoreInner {
            db: Arc::new(DbSlot::new(conn)),
            runtime_readers: Mutex::new(None),
            unified_readers: None,
            dir: abs_dir,
            path,
            readonly,
            unified: false,
            aux: Mutex::new(None),
            fts: tables == 2,
            running: AtomicBool::new(false),
            logger: Mutex::new(None),
            unchanged: None,
            has_attachments: AtomicBool::new(false),
            has_any_attachments: AtomicBool::new(false),
            extractions_mu: Mutex::new(()),
            extractions_ready: AtomicBool::new(false),
            vector_cache: Mutex::new(HashMap::new()),
            embed_hook: Mutex::new(None),
            index_state: Arc::new(crate::query_index::StoreIndexState::default()),
        }),
    };
    store.refresh_attachment_flag();
    Ok(store)
}

pub fn open_reader(directory: impl AsRef<Path>) -> StoreResult<Store> {
    let abs_dir = abs_path(directory.as_ref())?;
    let unified = is_unified_dir(&abs_dir);
    let db_name = if unified {
        HORIZON_DB_NAME
    } else {
        RECORDS_DB_NAME
    };
    let path = abs_dir.join(db_name);
    let (conn, check) = open_reader_db(&path)?;
    let tables: i64 = conn.query_row(
        "SELECT count(*) FROM sqlite_schema WHERE name IN ('lexical_documents','lexical_terms')",
        [],
        |r| r.get(0),
    )?;
    let store = Store {
        inner: Arc::new(StoreInner {
            db: Arc::new(DbSlot::new(conn)),
            runtime_readers: Mutex::new(None),
            unified_readers: None,
            dir: abs_dir,
            path,
            readonly: true,
            unified,
            aux: Mutex::new(None),
            fts: tables == 2,
            running: AtomicBool::new(false),
            logger: Mutex::new(None),
            unchanged: Some(check),
            has_attachments: AtomicBool::new(false),
            has_any_attachments: AtomicBool::new(false),
            extractions_mu: Mutex::new(()),
            extractions_ready: AtomicBool::new(false),
            vector_cache: Mutex::new(HashMap::new()),
            embed_hook: Mutex::new(None),
            index_state: Arc::new(crate::query_index::StoreIndexState::default()),
        }),
    };
    store.refresh_attachment_flag();
    Ok(store)
}

pub fn open_overlay(path: impl AsRef<Path>, readonly: bool) -> StoreResult<Overlay> {
    let p = path.as_ref();
    if !p.is_absolute() {
        return Err(StoreError::other("overlay path must be absolute"));
    }
    let is_unified_file = p.file_name().and_then(|s| s.to_str()) == Some(HORIZON_DB_NAME);
    if !readonly && !path_exists(p) {
        if let Ok(f) = fs::OpenOptions::new().write(true).create_new(true).open(p) {
            set_file_mode(&f, 0o600);
        }
    }
    let mut conn = if is_unified_file {
        open_unified_writer_conn(p, readonly)?
    } else {
        open_records_conn(p, readonly)?
    };
    if !readonly {
        if is_unified_file {
            conn.execute_batch(
                "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=5000; PRAGMA foreign_keys=ON;",
            )?;
        }
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS overlays(scope TEXT PRIMARY KEY,token TEXT NOT NULL,payload TEXT NOT NULL)",
        )?;
        conn.execute_batch(TIMELINES_SCHEMA)?;
        if is_unified_file {
            migrate_overlay_schema(&mut conn)?;
        }
    }
    let readers = if is_unified_file && !readonly {
        let p_clone = p.to_path_buf();
        ConnPool::new(4, move || open_unified_reader_conn(&p_clone))
            .ok()
            .map(Arc::new)
    } else {
        None
    };
    Ok(Overlay {
        db: Arc::new(DbSlot::new(conn)),
        readers,
        readonly,
        borrowed: false,
    })
}

pub fn open_reader_overlay(
    path: impl AsRef<Path>,
) -> StoreResult<Option<(Overlay, UnchangedCheckFn)>> {
    match open_reader_db(path) {
        Ok((conn, check)) => Ok(Some((
            Overlay {
                db: Arc::new(DbSlot::new(conn)),
                readers: None,
                readonly: true,
                borrowed: false,
            },
            check,
        ))),
        Err(StoreError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

pub fn open_overlay_for_store(
    store: &Store,
    directory: impl AsRef<Path>,
    readonly: bool,
) -> StoreResult<Overlay> {
    if store.is_unified() {
        return Ok(Overlay {
            db: Arc::clone(&store.db),
            readers: store.active_reader_pool(),
            readonly: readonly || store.read_only(),
            borrowed: true,
        });
    }
    open_overlay(overlay_path(directory), readonly)
}

pub fn open_reader_overlay_for_store(
    store: &Store,
    directory: impl AsRef<Path>,
) -> StoreResult<Option<(Overlay, UnchangedCheckFn)>> {
    if store.is_unified() {
        let check: UnchangedCheckFn = match &store.unchanged {
            Some(c) => Arc::clone(c),
            None => Arc::new(|| Ok(())),
        };
        return Ok(Some((
            Overlay {
                db: Arc::clone(&store.db),
                readers: store.active_reader_pool(),
                readonly: true,
                borrowed: true,
            },
            check,
        )));
    }
    open_reader_overlay(overlay_path(directory))
}

impl Overlay {
    pub fn close(&self) -> StoreResult<()> {
        if self.borrowed {
            return Ok(());
        }
        if let Some(r) = &self.readers {
            r.close();
        }
        self.db.close();
        Ok(())
    }

    pub fn read_only(&self) -> bool {
        self.readonly
    }

    pub fn writer_db(&self) -> &Arc<DbSlot> {
        &self.db
    }

    pub(crate) fn read_conn(&self) -> StoreResult<ReadHandle<'_>> {
        if let Some(pool) = &self.readers {
            return Ok(ReadHandle::Pooled(pool.acquire()?));
        }
        Ok(ReadHandle::Locked(self.db.lock_conn()?))
    }
}

#[allow(dead_code)]
fn default_some_empty_processed() -> Option<HashMap<String, i64>> {
    Some(HashMap::new())
}

#[allow(dead_code)]
fn is_none_or_empty_processed(p: &Option<HashMap<String, i64>>) -> bool {
    let _ = p;
    false
}

#[allow(dead_code)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct OverlayState {
    #[serde(rename = "revision", default)]
    pub revision: String,
    #[serde(
        rename = "processed",
        default = "default_some_empty_processed",
        skip_serializing_if = "is_none_or_empty_processed"
    )]
    pub processed: Option<HashMap<String, i64>>,
    #[serde(
        rename = "items",
        default,
        deserialize_with = "crate::types::null_as_default"
    )]
    pub items: Vec<IndexItem>,
    #[serde(rename = "truncated", default)]
    pub truncated: bool,
    #[serde(
        rename = "vectors",
        default,
        skip_serializing_if = "HashMap::is_empty",
        deserialize_with = "crate::types::null_as_default"
    )]
    pub vectors: HashMap<String, Vec<f32>>,
    #[serde(rename = "vectorModel", default, skip_serializing_if = "String::is_empty")]
    pub vector_model: String,
}

impl Default for OverlayState {
    fn default() -> Self {
        Self {
            revision: String::new(),
            processed: Some(HashMap::new()),
            items: Vec::new(),
            truncated: false,
            vectors: HashMap::new(),
            vector_model: String::new(),
        }
    }
}

#[allow(dead_code)]
impl Overlay {
    pub(crate) fn load_overlay_state(&self, scope: Scope) -> StoreResult<(OverlayState, String)> {
        let conn = self.read_conn()?;
        let sk = scope_key(scope);
        let row: Option<(String, String)> = conn
            .query_row(
                "SELECT token, payload FROM overlays WHERE scope=?1",
                params![sk],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let Some((token, raw)) = row else {
            return Ok((OverlayState::default(), String::new()));
        };
        if token != make_reference("index", &raw).hash {
            return Err(StoreError::other("derived index payload digest changed"));
        }
        let state: OverlayState = serde_json::from_str(&raw)?;
        let Some(ref proc_map) = state.processed else {
            return Err(StoreError::other(
                "derived index exceeds its supported bounds",
            ));
        };
        if state.items.len() > 420 || proc_map.len() > 200_000 {
            return Err(StoreError::other(
                "derived index exceeds its supported bounds",
            ));
        }
        Ok((state, token))
    }

    pub(crate) fn save_overlay_state(
        &self,
        scope: Scope,
        previous: &str,
        state: &OverlayState,
    ) -> StoreResult<()> {
        if self.readonly {
            return Err(StoreError::ReadOnly("overlay is readonly".to_string()));
        }
        let raw = crate::types::go_json_marshal(state)?;
        let token = make_reference("index", &raw).hash;
        let sk = scope_key(scope);
        let conn = self.db.lock_conn()?;
        let n = if previous.is_empty() {
            conn.execute(
                "INSERT OR IGNORE INTO overlays(scope,token,payload) VALUES(?1,?2,?3)",
                params![sk, token, raw],
            )?
        } else {
            conn.execute(
                "UPDATE overlays SET token=?1,payload=?2 WHERE scope=?3 AND token=?4",
                params![token, raw, sk, previous],
            )?
        };
        if n != 1 {
            return Err(StoreError::other(
                "derived index changed concurrently; rerun the bounded consolidation job",
            ));
        }
        Ok(())
    }
}

pub(crate) fn resolve_revision(conn: &Connection, requested: &str) -> StoreResult<(i64, String)> {
    if requested.is_empty() {
        let row: Option<(String, Option<String>)> = conn
            .prepare_cached(
                "SELECT d.value, r.value FROM meta d LEFT JOIN meta r ON r.key = 'revision/' || d.value WHERE d.key = 'digest'",
            )?
            .query_row([], |r| Ok((r.get(0)?, r.get(1)?)))
            .optional()?;
        let Some((digest, Some(num_str))) = row else {
            return Err(StoreError::UnknownRevision);
        };
        let rev: i64 = num_str
            .parse()
            .map_err(|e| StoreError::other(format!("invalid revision int: {e}")))?;
        Ok((rev, digest))
    } else {
        let key = format!("revision/{requested}");
        let num_str: Option<String> = conn
            .prepare_cached("SELECT value FROM meta WHERE key=?1")?
            .query_row(params![key], |r| r.get(0))
            .optional()?;
        let Some(num_str) = num_str else {
            return Err(StoreError::UnknownRevision);
        };
        let rev: i64 = num_str
            .parse()
            .map_err(|e| StoreError::other(format!("invalid revision int: {e}")))?;
        Ok((rev, requested.to_string()))
    }
}

pub(crate) fn check_pending_documents_tx(tx: &Transaction<'_>, ids: &[String]) -> StoreResult<()> {
    for chunk in ids.chunks(400) {
        let ph = sql_placeholders(chunk.len());
        let sql = format!(
            "SELECT count(*) FROM hz_records WHERE consolidated=0 AND record_id IN ({ph})"
        );
        let count: usize = tx.query_row(&sql, params_from_iter(chunk.iter()), |r| r.get(0))?;
        if count != chunk.len() {
            return Err(StoreError::SourceConflict);
        }
    }
    Ok(())
}

fn hz_content_hash32(text: &str) -> String {
    let full = horizon_safety::sha256_hex(text);
    full[..32].to_string()
}

fn hz_preview(s: &str, max_runes: usize) -> String {
    let trimmed = s.trim();
    if trimmed.len() <= max_runes {
        return trimmed.to_string();
    }
    trimmed.chars().take(max_runes).collect()
}

fn hz_data_str(data: &JsonMap<String, JsonValue>, keys: &[&str]) -> String {
    for k in keys {
        if let Some(s) = data.get(*k).and_then(|v| v.as_str()) {
            if !s.is_empty() {
                return s.to_string();
            }
        }
    }
    String::new()
}

fn hz_data_usize(data: &JsonMap<String, JsonValue>, key: &str) -> usize {
    match data.get(key) {
        Some(JsonValue::Number(n)) => {
            if let Some(u) = n.as_u64() {
                u as usize
            } else if let Some(i) = n.as_i64() {
                i.max(0) as usize
            } else if let Some(f) = n.as_f64() {
                f.max(0.0) as usize
            } else {
                0
            }
        }
        _ => 0,
    }
}

fn delete_hz_ids_in_batches_tx(
    tx: &Transaction<'_>,
    ids: &[String],
    include_evidence: bool,
) -> StoreResult<()> {
    for batch in ids.chunks(400) {
        let ph = sql_placeholders(batch.len());
        if include_evidence {
            tx.execute(
                &format!("DELETE FROM hz_evidence WHERE chunk_id IN ({ph})"),
                params_from_iter(batch.iter()),
            )?;
        }
        tx.execute(
            &format!("DELETE FROM hz_chunks WHERE chunk_id IN ({ph})"),
            params_from_iter(batch.iter()),
        )?;
        tx.execute(
            &format!("DELETE FROM hz_chunks WHERE record_id IN ({ph})"),
            params_from_iter(batch.iter()),
        )?;
        tx.execute(
            &format!("DELETE FROM hz_records WHERE record_id IN ({ph})"),
            params_from_iter(batch.iter()),
        )?;
    }
    Ok(())
}

pub(crate) fn project_records_to_hz_in_tx(
    tx: &Transaction<'_>,
    values: &[InternalRecord],
    deleted_ids: &[String],
    rev: i64,
) -> StoreResult<()> {
    if values.is_empty() && deleted_ids.is_empty() {
        return Ok(());
    }
    if !deleted_ids.is_empty() {
        delete_hz_ids_in_batches_tx(tx, deleted_ids, true)?;
    }
    let mut soft_deleted_ids = Vec::new();
    let mut rec_rows = Vec::with_capacity(values.len());
    let mut chunk_rows = Vec::with_capacity(values.len());

    for r in values {
        if r.kind != "memory-document" && r.kind != "memory-record" {
            continue;
        }
        let mut content_cow: std::borrow::Cow<'_, str> = std::borrow::Cow::Borrowed(&r.content);
        if !r.has_content && !r.raw.is_empty() {
            let Ok(fallback) = crate::types::decode_json_lenient::<RecordValue>(&r.raw) else {
                continue;
            };
            content_cow = std::borrow::Cow::Owned(fallback.content);
        }
        let content_ref: &str = &content_cow;
        if r.data.get("deleted").and_then(|v| v.as_bool()) == Some(true) {
            soft_deleted_ids.push(r.id.clone());
            continue;
        }
        let mut ws_id = r.workspace_id.clone().unwrap_or_default();
        if ws_id.is_empty() {
            ws_id = hz_data_str(&r.data, &["workspaceId"]);
        }
        let source_id = hz_data_str(&r.data, &["sourceId"]);
        let locator = hz_data_str(&r.data, &["source", "locator"]);
        let role = hz_data_str(&r.data, &["role"]);
        let mut created_at = hz_data_str(&r.data, &["eventAt"]);
        if created_at.is_empty() && !locator.starts_with("session://") {
            created_at = r.created_at.clone();
        }
        match r.kind.as_str() {
            "memory-document" => {
                let mut hash = hz_data_str(&r.data, &["contentHash"]);
                if hash.is_empty() {
                    hash = hz_content_hash32(content_ref);
                }
                rec_rows.push((
                    r.id.clone(),
                    ws_id,
                    source_id,
                    locator,
                    hash,
                    role,
                    created_at,
                    rev,
                ));
            }
            "memory-record" => {
                let mut doc_id = hz_data_str(&r.data, &["documentID"]);
                let start_byte = hz_data_usize(&r.data, "start");
                let mut end_byte = hz_data_usize(&r.data, "end");
                if end_byte <= start_byte {
                    end_byte = start_byte + content_ref.len();
                }
                if doc_id.is_empty() {
                    doc_id = r.id.clone();
                    let mut hash = hz_data_str(&r.data, &["contentHash"]);
                    if hash.is_empty() {
                        hash = hz_content_hash32(content_ref);
                    }
                    rec_rows.push((
                        doc_id.clone(),
                        ws_id,
                        source_id,
                        locator,
                        hash,
                        role,
                        created_at,
                        rev,
                    ));
                }
                chunk_rows.push((
                    r.id.clone(),
                    doc_id,
                    start_byte as i64,
                    end_byte as i64,
                    hz_preview(content_ref, 240),
                ));
            }
            _ => {}
        }
    }

    if !soft_deleted_ids.is_empty() {
        delete_hz_ids_in_batches_tx(tx, &soft_deleted_ids, false)?;
    }

    if !rec_rows.is_empty() {
        let mut stmt = tx.prepare_cached(
            "INSERT INTO hz_records(record_id, workspace_id, source_id, locator, content_hash, role, created_at, rev, consolidated)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 0)
             ON CONFLICT(record_id) DO UPDATE SET
               workspace_id = excluded.workspace_id,
               source_id = excluded.source_id,
               locator = excluded.locator,
               content_hash = excluded.content_hash,
               role = excluded.role,
               created_at = excluded.created_at,
               rev = excluded.rev,
               consolidated = CASE WHEN hz_records.content_hash = excluded.content_hash THEN hz_records.consolidated ELSE 0 END",
        )?;
        for rr in rec_rows {
            stmt.execute(params![rr.0, rr.1, rr.2, rr.3, rr.4, rr.5, rr.6, rr.7])?;
        }
    }

    if !chunk_rows.is_empty() {
        let mut stmt = tx.prepare_cached(
            "INSERT INTO hz_chunks(chunk_id, record_id, start_byte, end_byte, content_preview)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(chunk_id) DO UPDATE SET
               record_id = excluded.record_id,
               start_byte = excluded.start_byte,
               end_byte = excluded.end_byte,
               content_preview = excluded.content_preview",
        )?;
        for cr in chunk_rows {
            stmt.execute(params![cr.0, cr.1, cr.2, cr.3, cr.4])?;
        }
    }

    Ok(())
}

impl Store {
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn is_unified(&self) -> bool {
        self.unified
    }

    pub fn read_only(&self) -> bool {
        self.readonly
    }

    pub fn is_quiescent_reader(&self) -> bool {
        self.unchanged.is_some()
    }

    pub fn has_any_attachments(&self) -> bool {
        self.has_any_attachments.load(Ordering::Acquire)
    }

    pub fn write_db(&self) -> &Arc<DbSlot> {
        &self.db
    }

    pub fn unchanged(&self) -> StoreResult<()> {
        if let Some(check) = &self.unchanged {
            check()
        } else {
            Ok(())
        }
    }

    pub fn close(&self) -> StoreResult<()> {
        self.on_before_close();
        if let Some(pool) = self.runtime_readers.lock().take() {
            pool.close();
        }
        if let Some(pool) = &self.unified_readers {
            pool.close();
        }
        if let Some(aux) = self.aux.lock().take() {
            if let Some(r) = aux.readers {
                r.close();
            }
            aux.db.close();
        }
        self.db.close();
        Ok(())
    }

    pub(crate) fn active_reader_pool(&self) -> Option<Arc<ConnPool>> {
        if let Some(pool) = self.runtime_readers.lock().as_ref() {
            return Some(Arc::clone(pool));
        }
        self.unified_readers.as_ref().map(Arc::clone)
    }

    pub(crate) fn read_conn(&self) -> StoreResult<ReadHandle<'_>> {
        if let Some(pool) = self.active_reader_pool() {
            return Ok(ReadHandle::Pooled(pool.acquire()?));
        }
        Ok(ReadHandle::Locked(self.db.lock_conn()?))
    }

    pub fn aux_db(
        &self,
        create: bool,
    ) -> StoreResult<Option<(Arc<DbSlot>, Option<Arc<ConnPool>>)>> {
        if self.db.is_closed() {
            return Err(StoreError::other("sql: database is closed"));
        }
        if self.unified {
            return Ok(Some((Arc::clone(&self.db), self.active_reader_pool())));
        }
        let mut guard = self.aux.lock();
        if let Some(aux) = guard.as_ref() {
            if aux.db.is_closed() {
                return Err(StoreError::other("sql: database is closed"));
            }
            return Ok(Some((
                Arc::clone(&aux.db),
                aux.readers
                    .as_ref()
                    .filter(|p| !p.is_closed())
                    .map(Arc::clone),
            )));
        }
        let path = self.dir.join(VIEWS_DB_NAME);
        if !path_exists(&path) {
            if !create || self.readonly {
                return Ok(None);
            }
            if let Ok(f) = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
            {
                set_file_mode(&f, 0o600);
            }
        }
        if self.readonly && self.unchanged.is_some() {
            let (conn, _) = open_reader_db(&path)?;
            let db = Arc::new(DbSlot::new(conn));
            *guard = Some(AuxHandles {
                db: Arc::clone(&db),
                readers: None,
            });
            return Ok(Some((db, None)));
        }
        let mut conn = open_unified_writer_conn(&path, self.readonly)?;
        if !self.readonly {
            let init_sql = format!(
                "PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA busy_timeout=5000;
PRAGMA foreign_keys=ON;
PRAGMA journal_size_limit=1048576;
PRAGMA wal_autocheckpoint=100;
PRAGMA cache_size=-1000;
{VIEWS_TABLE_SCHEMA}
{OPERATIONS_TABLE_SCHEMA}"
            );
            conn.execute_batch(&init_sql)?;
            migrate_aux_schema(&mut conn)?;
            self.extractions_ready.store(true, Ordering::Release);
        }
        let readers = if !self.readonly {
            let p_clone = path.clone();
            ConnPool::new(4, move || open_unified_reader_conn(&p_clone))
                .ok()
                .map(Arc::new)
        } else {
            None
        };
        let db = Arc::new(DbSlot::new(conn));
        *guard = Some(AuxHandles {
            db: Arc::clone(&db),
            readers: readers.as_ref().map(Arc::clone),
        });
        Ok(Some((db, readers)))
    }

    pub(crate) fn refresh_attachment_flag(&self) {
        if let Ok(conn) = self.read_conn() {
            if let Ok(active) = conn.query_row(
                "SELECT count(*) FROM source_attachments WHERE revoked_at = '' AND record_id != ''",
                [],
                |r| r.get::<_, i64>(0),
            ) {
                self.has_attachments.store(active > 0, Ordering::Release);
            }
            if let Ok(total) = conn.query_row(
                "SELECT count(*) FROM source_attachments",
                [],
                |r| r.get::<_, i64>(0),
            ) {
                self.has_any_attachments.store(total > 0, Ordering::Release);
            }
        }
    }

    pub fn current_revision(&self) -> StoreResult<String> {
        let conn = self.read_conn()?;
        let (_, hash) = resolve_revision(&conn, "")?;
        Ok(hash)
    }

    pub fn get(&self, req: GetRequest) -> StoreResult<Snapshot> {
        let conn = self.read_conn()?;
        let (rev, hash) = resolve_revision(&conn, &req.revision)?;
        self.read_records_with_conn(&conn, rev, hash, req.ids.as_deref())
    }

    pub(crate) fn read_records_with_conn(
        &self,
        conn: &Connection,
        rev: i64,
        hash: String,
        ids: Option<&[String]>,
    ) -> StoreResult<Snapshot> {
        let mut out = Snapshot {
            revision: hash,
            records: Vec::new(),
        };
        if let Some(list) = ids {
            if list.is_empty() {
                return Ok(out);
            }
        }
        let mut sql = String::from(
            "SELECT id, record_json FROM record_versions WHERE rev_from<=?1 AND (rev_to IS NULL OR rev_to>?1)",
        );
        if let Some(list) = ids {
            if list.len() == 1 {
                let mut stmt = conn.prepare_cached(
                    "SELECT record_json FROM record_versions WHERE id=?2 AND rev_from<=?1 AND (rev_to IS NULL OR rev_to>?1)",
                )?;
                if let Some(raw) = stmt
                    .query_row(params![rev, &list[0]], |r| r.get::<_, String>(0))
                    .optional()?
                {
                    out.records.push(raw);
                }
                return Ok(out);
            }
            if list.len() <= 500 {
                let mut ph = String::new();
                for idx in 0..list.len() {
                    if idx > 0 {
                        ph.push(',');
                    }
                    ph.push('?');
                    ph.push_str(&(idx + 2).to_string());
                }
                sql.push_str(&format!(" AND id IN ({ph}) ORDER BY seq"));
                let mut stmt = conn.prepare_cached(&sql)?;
                let mut bind: Vec<rusqlite::types::Value> = Vec::with_capacity(1 + list.len());
                bind.push(rusqlite::types::Value::Integer(rev));
                for id in list {
                    bind.push(rusqlite::types::Value::Text(id.clone()));
                }
                let mut rows = stmt.query(params_from_iter(bind))?;
                while let Some(row) = rows.next()? {
                    let raw: String = row.get(1)?;
                    out.records.push(raw);
                }
                return Ok(out);
            }
        }
        sql.push_str(" ORDER BY seq");
        let wanted: Option<HashSet<&str>> =
            ids.map(|list| list.iter().map(|s| s.as_str()).collect());
        let mut stmt = conn.prepare_cached(&sql)?;
        let mut rows = stmt.query(params![rev])?;
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            let raw: String = row.get(1)?;
            if wanted.as_ref().is_none_or(|w| w.contains(id.as_str())) {
                out.records.push(raw);
            }
        }
        Ok(out)
    }

    pub fn put(&self, mut req: PutRequest<'_>) -> StoreResult<String> {
        if self.readonly {
            return Err(StoreError::ReadOnly(
                "records put is unavailable with --readonly".to_string(),
            ));
        }
        let mut conn = self.db.lock_conn()?;
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let corpus_guard = crate::query_index::StagedCorpusGuard::new(self);
        let on_commit = req.on_tx_commit.take();
        let hash = self.put_in_tx(&tx, &req)?;
        if let Some(cb) = on_commit {
            cb(&tx, &hash)?;
        }
        tx.commit()?;
        self.db.ack_internal_conn_changes(&conn);
        corpus_guard.commit();
        drop(conn);
        self.on_after_put();
        Ok(hash)
    }

    pub(crate) fn report_runtime_error(&self, msg: &str) {
        if let Some(logger) = self.logger.lock().as_ref() {
            logger(msg);
        } else {
            eprintln!("{msg}");
        }
    }

    pub(crate) fn put_in_tx(&self, tx: &Transaction<'_>, req: &PutRequest<'_>) -> StoreResult<String> {
        let mut values = Vec::with_capacity(req.upsert.len());
        let mut parsed_vals = Vec::with_capacity(req.upsert.len());
        let mut seen = HashSet::with_capacity(req.upsert.len());
        for up in &req.upsert {
            let (mut r, top_val) = InternalRecord::decode_from_raw_with_value(&up.record_json)?;
            if r.id.is_empty()
                || r.kind.is_empty()
                || r.scope.is_empty()
                || r.state.is_empty()
                || r.created_at.is_empty()
                || !seen.insert(r.id.clone())
            {
                return Err(StoreError::other("Invalid or duplicate record"));
            }
            r.raw = up.record_json.clone();
            r.search_text = up.search_text.clone();
            r.vector_text = up.vector_text.clone();
            values.push(r);
            parsed_vals.push(top_val);
        }

        let (rev, cur_hash) = resolve_revision(tx, "")?;
        if let Some(expected) = &req.expected_revision {
            if expected != &cur_hash {
                return Err(StoreError::Conflict);
            }
        }
        if !req.pending_documents.is_empty() {
            check_pending_documents_tx(tx, &req.pending_documents)?;
        }

        let corpus_ready = self.ensure_live_corpus_synced(tx, rev, &cur_hash).is_ok();

        let seq_str: String = tx
            .prepare_cached("SELECT value FROM meta WHERE key='seq'")?
            .query_row([], |r| r.get(0))?;
        let mut seq: i64 = seq_str
            .parse()
            .map_err(|e| StoreError::other(format!("invalid seq int: {e}")))?;
        let next_rev = rev + 1;

        for batch in req.delete.chunks(400) {
            let mut bind: Vec<rusqlite::types::Value> = Vec::with_capacity(1 + batch.len());
            bind.push(rusqlite::types::Value::Integer(next_rev));
            let mut ph = String::new();
            for (idx, id) in batch.iter().enumerate() {
                if idx > 0 {
                    ph.push(',');
                }
                ph.push('?');
                ph.push_str(&(idx + 2).to_string());
                bind.push(rusqlite::types::Value::Text(id.clone()));
            }
            tx.execute(
                &format!(
                    "UPDATE record_versions SET rev_to=?1 WHERE rev_to IS NULL AND id IN ({ph})"
                ),
                params_from_iter(bind),
            )?;
        }

        let mut append_only = req.delete.is_empty();
        let mut replaced_ids: Vec<String> = Vec::new();
        if !values.is_empty() {
            let existing_seq: HashMap<String, i64> = if corpus_ready {
                if let Some(found) = self.live_corpus_existing_seqs(rev, &cur_hash, &values) {
                    found
                } else {
                    Self::query_existing_seqs_tx(tx, &values)?
                }
            } else {
                Self::query_existing_seqs_tx(tx, &values)?
            };

            if !existing_seq.is_empty() {
                append_only = false;
                replaced_ids = values
                    .iter()
                    .filter(|r| existing_seq.contains_key(&r.id))
                    .map(|r| r.id.clone())
                    .collect();
                for batch in replaced_ids.chunks(400) {
                    let mut bind: Vec<rusqlite::types::Value> = Vec::with_capacity(1 + batch.len());
                    bind.push(rusqlite::types::Value::Integer(next_rev));
                    let mut ph = String::new();
                    for (idx, id) in batch.iter().enumerate() {
                        if idx > 0 {
                            ph.push(',');
                        }
                        ph.push('?');
                        ph.push_str(&(idx + 2).to_string());
                        bind.push(rusqlite::types::Value::Text(id.clone()));
                    }
                    tx.execute(
                        &format!("UPDATE record_versions SET rev_to=?1 WHERE rev_to IS NULL AND id IN ({ph})"),
                        params_from_iter(bind),
                    )?;
                }
            }
            for r in &mut values {
                if let Some(&old_seq) = existing_seq.get(&r.id) {
                    r.seq = old_seq;
                } else {
                    seq += 1;
                    r.seq = seq;
                }
            }
            {
                let mut insert_stmt = tx.prepare_cached(
                    "INSERT INTO record_versions VALUES(?1,?2,?3,NULL,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14)",
                )?;
                for r in &mut values {
                    let status_json = r.data.get("status").map(|v| v.to_string());
                    insert_stmt.execute(params![
                        r.id,
                        r.seq,
                        next_rev,
                        r.raw,
                        r.search_text,
                        r.vector_text,
                        r.kind,
                        r.scope,
                        r.workspace_id,
                        r.session_id,
                        r.date,
                        r.state,
                        status_json,
                        r.created_at,
                    ])?;
                    r.version_id = tx.last_insert_rowid();
                    r.write_revision = next_rev;
                    r.token_count = -1;
                }
            }
        }

        let new_hash = next_digest(
            tx,
            rev,
            &cur_hash,
            append_only,
            values.iter().map(|r| r.raw.as_str()),
        )?;
        let next_rev_str = next_rev.to_string();
        let seq_out_str = seq.to_string();
        let rev_key = format!("revision/{new_hash}");
        tx.prepare_cached(
            "INSERT INTO meta VALUES(?1,?2),(?3,?4),(?5,?6),(?7,?8) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        )?
        .execute(params![
            "revision",
            next_rev_str,
            "seq",
            seq_out_str,
            "digest",
            new_hash,
            rev_key,
            next_rev_str
        ])?;
        project_records_to_hz_in_tx(tx, &values, &req.delete, next_rev)?;

        if corpus_ready {
            let mut removed_ids = Vec::with_capacity(req.delete.len() + replaced_ids.len());
            let mut rem_seen = HashSet::with_capacity(req.delete.len() + replaced_ids.len());
            for id in req.delete.iter().chain(replaced_ids.iter()) {
                if rem_seen.insert(id.as_str()) {
                    removed_ids.push(id.clone());
                }
            }
            let mut upserted_docs: Vec<crate::query_index::QueryDoc> = values
                .iter()
                .zip(parsed_vals.iter())
                .map(|(r, val)| crate::query_index::QueryDoc::from_record_and_value(r.clone(), val))
                .collect();
            upserted_docs.sort_by_key(|d| d.seq);
            self.stage_live_corpus_delta(crate::query_index::StagedCorpusDelta {
                from_rev: rev,
                from_hash: cur_hash,
                to_rev: next_rev,
                to_hash: new_hash.clone(),
                to_max_seq: seq,
                removed_ids,
                upserted_docs,
            });
        }

        Ok(new_hash)
    }

    fn query_existing_seqs_tx(
        tx: &Transaction<'_>,
        values: &[InternalRecord],
    ) -> StoreResult<HashMap<String, i64>> {
        let mut existing_seq: HashMap<String, i64> = HashMap::new();
        for batch in values.chunks(400) {
            let ph = sql_placeholders(batch.len());
            let mut stmt = tx.prepare_cached(&format!(
                "SELECT id, seq FROM record_versions WHERE rev_to IS NULL AND id IN ({ph})"
            ))?;
            let mut rows = stmt.query(params_from_iter(batch.iter().map(|r| &r.id)))?;
            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                let old_seq: i64 = row.get(1)?;
                existing_seq.insert(id, old_seq);
            }
        }
        Ok(existing_seq)
    }

    pub(crate) fn query_records_docs_at(
        &self,
        conn: &Connection,
        rev: i64,
    ) -> StoreResult<Vec<crate::query_index::QueryDoc>> {
        let (col, join) = if self.fts {
            (
                "COALESCE(l.token_count,-1)",
                " LEFT JOIN lexical_documents l ON l.version_id=r.rowid",
            )
        } else {
            ("-1", "")
        };
        let sql = format!(
            "SELECT r.id,r.kind,r.scope,r.workspace_id,r.session_id,r.date,r.state,r.status_json,r.created_at,r.search_text,r.vector_text,r.seq,r.rowid,r.rev_from,r.record_json,{col}
FROM record_versions r{join} WHERE r.rev_from<=?1 AND (r.rev_to IS NULL OR r.rev_to>?1) ORDER BY r.seq"
        );
        let mut stmt = conn.prepare_cached(&sql)?;
        let mut rows = stmt.query(params![rev])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            let status = row
                .get_ref(7)?
                .as_str_or_null()
                .map_err(|e| rusqlite::Error::FromSqlConversionFailure(7, rusqlite::types::Type::Text, Box::new(e)))?;
            let raw_json = row
                .get_ref(14)?
                .as_str()
                .map_err(|e| rusqlite::Error::FromSqlConversionFailure(14, rusqlite::types::Type::Text, Box::new(e)))?;
            let mut data = JsonMap::new();
            if let Some(st) = status {
                if let Ok(v) = serde_json::from_str(st) {
                    data.insert("status".to_string(), v);
                }
            }
            let rec = InternalRecord {
                id: row.get(0)?,
                kind: row.get(1)?,
                scope: row.get(2)?,
                content: String::new(),
                workspace_id: row.get(3)?,
                session_id: row.get(4)?,
                date: row.get(5)?,
                state: row.get(6)?,
                created_at: row.get(8)?,
                search_text: row.get(9)?,
                vector_text: row.get(10)?,
                seq: row.get(11)?,
                version_id: row.get(12)?,
                write_revision: row.get(13)?,
                token_count: row.get(15)?,
                data,
                raw: String::new(),
                has_content: false,
            };
            out.push(crate::query_index::QueryDoc::from_record_and_raw(
                rec, raw_json,
            ));
        }
        Ok(out)
    }

    pub(crate) fn query_records_delta_since(
        &self,
        conn: &Connection,
        prev_rev: i64,
        cur_rev: i64,
    ) -> StoreResult<(Vec<String>, Vec<crate::query_index::QueryDoc>)> {
        let mut removed_ids: Vec<String> = Vec::new();
        {
            let mut rem_stmt = conn.prepare_cached(
                "SELECT DISTINCT id FROM record_versions WHERE rev_from<=?1 AND rev_to>?1 AND rev_to<=?2",
            )?;
            let mut rem_rows = rem_stmt.query(params![prev_rev, cur_rev])?;
            while let Some(row) = rem_rows.next()? {
                removed_ids.push(row.get(0)?);
            }
        }
        let (col, join) = if self.fts {
            (
                "COALESCE(l.token_count,-1)",
                " LEFT JOIN lexical_documents l ON l.version_id=r.rowid",
            )
        } else {
            ("-1", "")
        };
        let sql = format!(
            "SELECT r.id,r.kind,r.scope,r.workspace_id,r.session_id,r.date,r.state,r.status_json,r.created_at,r.search_text,r.vector_text,r.seq,r.rowid,r.rev_from,r.record_json,{col}
FROM record_versions r{join} WHERE r.rev_from>?1 AND r.rev_from<=?2 AND (r.rev_to IS NULL OR r.rev_to>?2) ORDER BY r.seq"
        );
        let mut stmt = conn.prepare_cached(&sql)?;
        let mut rows = stmt.query(params![prev_rev, cur_rev])?;
        let mut upserted = Vec::new();
        while let Some(row) = rows.next()? {
            let status = row
                .get_ref(7)?
                .as_str_or_null()
                .map_err(|e| rusqlite::Error::FromSqlConversionFailure(7, rusqlite::types::Type::Text, Box::new(e)))?;
            let raw_json = row
                .get_ref(14)?
                .as_str()
                .map_err(|e| rusqlite::Error::FromSqlConversionFailure(14, rusqlite::types::Type::Text, Box::new(e)))?;
            let mut data = JsonMap::new();
            if let Some(st) = status {
                if let Ok(v) = serde_json::from_str(st) {
                    data.insert("status".to_string(), v);
                }
            }
            let rec = InternalRecord {
                id: row.get(0)?,
                kind: row.get(1)?,
                scope: row.get(2)?,
                content: String::new(),
                workspace_id: row.get(3)?,
                session_id: row.get(4)?,
                date: row.get(5)?,
                state: row.get(6)?,
                created_at: row.get(8)?,
                search_text: row.get(9)?,
                vector_text: row.get(10)?,
                seq: row.get(11)?,
                version_id: row.get(12)?,
                write_revision: row.get(13)?,
                token_count: row.get(15)?,
                data,
                raw: String::new(),
                has_content: false,
            };
            upserted.push(crate::query_index::QueryDoc::from_record_and_raw(
                rec, raw_json,
            ));
        }
        Ok((removed_ids, upserted))
    }

    pub fn heads(&self, hash: &str, scope: Scope) -> StoreResult<(String, Vec<Head>)> {
        let (rev, resolved_hash) = {
            let conn = self.read_conn()?;
            let pair = resolve_revision(&conn, hash)?;
            if scope.workspace_id.is_none()
                && scope.session_id.is_none()
                && !scope.source_ids.is_empty()
                && !self.has_attachments.load(Ordering::Acquire)
            {
                if let Some(fast_heads) = self.fast_global_heads_for_sources(
                    &conn,
                    pair.0,
                    &pair.1,
                    &scope.source_ids,
                )? {
                    return Ok((pair.1, fast_heads));
                }
            }
            pair
        };
        let resolved = if !scope.source_ids.is_empty()
            && self.has_attachments.load(Ordering::Acquire)
        {
            self.resolve_effective_scope(&resolved_hash, scope.clone())?
        } else {
            ResolvedScope {
                scope: scope.clone(),
                ..Default::default()
            }
        };
        if !resolved.has_restrictions
            && resolved.scope.workspace_id.is_none()
            && resolved.scope.session_id.is_none()
            && !resolved.scope.source_ids.is_empty()
        {
            let conn = self.read_conn()?;
            if let Some(fast_heads) = self.fast_global_heads_for_sources(
                &conn,
                rev,
                &resolved_hash,
                &resolved.scope.source_ids,
            )? {
                return Ok((resolved_hash, fast_heads));
            }
        }
        let docs = self.load_query_records(rev, &resolved_hash)?;
        let mut heads = Vec::with_capacity(docs.len());
        for d in docs.iter() {
            let r = d.record();
            if is_head_record(r, &resolved.scope)
                && (!resolved.has_restrictions || resolved.allows_internal_record(r))
            {
                heads.push(Head {
                    id: r.id.clone(),
                    version: r.version_id,
                    source_id: r.data_source_id().to_string(),
                    write_revision: r.write_revision,
                });
            }
        }
        Ok((resolved_hash, heads))
    }

    pub fn page(
        &self,
        scope: Scope,
        mut after: i64,
        limit: usize,
    ) -> StoreResult<(Vec<PageRecord>, bool)> {
        if limit < 1 {
            return Err(StoreError::other("a records page needs a positive limit"));
        }
        const PAGE_BATCH: usize = 256;
        let conn = self.read_conn()?;
        let mut out = Vec::new();
        loop {
            let mut stmt = conn.prepare_cached(
                "SELECT seq,rowid,record_json,kind,scope,workspace_id,session_id,state
                 FROM record_versions WHERE rev_to IS NULL AND seq>?1 ORDER BY seq LIMIT ?2",
            )?;
            let mut rows = stmt.query(params![after, PAGE_BATCH as i64])?;
            let mut batch = Vec::new();
            while let Some(row) = rows.next()? {
                let rec = InternalRecord {
                    seq: row.get(0)?,
                    version_id: row.get(1)?,
                    raw: row.get(2)?,
                    kind: row.get(3)?,
                    scope: row.get(4)?,
                    workspace_id: row.get(5)?,
                    session_id: row.get(6)?,
                    state: row.get(7)?,
                    data: JsonMap::new(),
                    ..Default::default()
                };
                batch.push(rec);
            }
            let batch_len = batch.len();
            for v in batch {
                after = v.seq;
                if !is_head_record(&v, &scope) {
                    continue;
                }
                if out.len() == limit {
                    return Ok((out, true));
                }
                out.push(PageRecord {
                    seq: v.seq,
                    version: v.version_id,
                    json: v.raw,
                });
            }
            if batch_len < PAGE_BATCH {
                return Ok((out, false));
            }
        }
    }

    pub fn record(&self, scope: Scope, id: &str) -> StoreResult<Option<PageRecord>> {
        let conn = self.read_conn()?;
        let row = conn
            .prepare_cached(
                "SELECT seq,rowid,record_json,kind,scope,workspace_id,session_id,state
                 FROM record_versions WHERE id=?1 AND rev_to IS NULL",
            )?
            .query_row(params![id], |r| {
                Ok(InternalRecord {
                    id: id.to_string(),
                    seq: r.get(0)?,
                    version_id: r.get(1)?,
                    raw: r.get(2)?,
                    kind: r.get(3)?,
                    scope: r.get(4)?,
                    workspace_id: r.get(5)?,
                    session_id: r.get(6)?,
                    state: r.get(7)?,
                    data: JsonMap::new(),
                    ..Default::default()
                })
            })
            .optional()?;
        let Some(rec) = row else {
            return Ok(None);
        };
        if !is_head_record(&rec, &scope) {
            return Ok(None);
        }
        Ok(Some(PageRecord {
            seq: rec.seq,
            version: rec.version_id,
            json: rec.raw,
        }))
    }

    pub fn tail(
        &self,
        scope: Scope,
        version: i64,
        limit: usize,
    ) -> StoreResult<(usize, Vec<String>)> {
        let conn = self.read_conn()?;
        let mut stmt = conn.prepare_cached(
            "SELECT id,kind,scope,workspace_id,session_id,state
             FROM record_versions WHERE rev_to IS NULL AND rowid>?1 ORDER BY rowid",
        )?;
        let mut rows = stmt.query(params![version])?;
        let mut count = 0usize;
        let mut ids = Vec::new();
        while let Some(row) = rows.next()? {
            let r = InternalRecord {
                id: row.get(0)?,
                kind: row.get(1)?,
                scope: row.get(2)?,
                workspace_id: row.get(3)?,
                session_id: row.get(4)?,
                state: row.get(5)?,
                data: JsonMap::new(),
                ..Default::default()
            };
            if !is_head_record(&r, &scope) {
                continue;
            }
            count += 1;
            if ids.len() < limit {
                ids.push(r.id);
            }
        }
        Ok((count, ids))
    }

    pub fn count(&self, scope: Scope, version: i64) -> StoreResult<(usize, usize)> {
        let conn = self.read_conn()?;
        let mut stmt = conn.prepare(
            "SELECT rowid,kind,scope,workspace_id,session_id,state
             FROM record_versions WHERE rev_to IS NULL",
        )?;
        let mut rows = stmt.query([])?;
        let mut heads = 0usize;
        let mut after = 0usize;
        while let Some(row) = rows.next()? {
            let v: i64 = row.get(0)?;
            let r = InternalRecord {
                kind: row.get(1)?,
                scope: row.get(2)?,
                workspace_id: row.get(3)?,
                session_id: row.get(4)?,
                state: row.get(5)?,
                data: JsonMap::new(),
                ..Default::default()
            };
            if !is_head_record(&r, &scope) {
                continue;
            }
            heads += 1;
            if v > version {
                after += 1;
            }
        }
        Ok((heads, after))
    }

    pub fn replaced_ids(&self, hash: &str, ids: &[String]) -> StoreResult<HashMap<String, bool>> {
        if ids.len() > 200 {
            return Err(StoreError::other("replacement check exceeds 200 IDs"));
        }
        let mut out = HashMap::new();
        if ids.is_empty() {
            return Ok(out);
        }
        let conn = self.read_conn()?;
        let (rev, _) = resolve_revision(&conn, hash)?;
        let mut ph = String::new();
        let mut bind: Vec<rusqlite::types::Value> = Vec::with_capacity(1 + ids.len());
        bind.push(rusqlite::types::Value::Integer(rev));
        for (idx, id) in ids.iter().enumerate() {
            if idx > 0 {
                ph.push(',');
            }
            ph.push('?');
            ph.push_str(&(idx + 2).to_string());
            bind.push(rusqlite::types::Value::Text(id.clone()));
        }
        let sql = format!(
            "SELECT id FROM record_versions WHERE rev_from<=?1 AND id IN ({ph}) GROUP BY id HAVING COUNT(*)>1"
        );
        let mut stmt = conn.prepare(&sql)?;
        let mut rows = stmt.query(params_from_iter(bind))?;
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            out.insert(id, true);
        }
        Ok(out)
    }

    pub fn sequence(&self, revision_hash: &str, ids: &[String]) -> StoreResult<HashMap<String, i64>> {
        let conn = self.read_conn()?;
        let (rev, _) = resolve_revision(&conn, revision_hash)?;
        let mut out = HashMap::new();
        for part in ids.chunks(500) {
            let mut ph = String::new();
            let mut bind: Vec<rusqlite::types::Value> = Vec::with_capacity(1 + part.len());
            bind.push(rusqlite::types::Value::Integer(rev));
            for (idx, id) in part.iter().enumerate() {
                if idx > 0 {
                    ph.push(',');
                }
                ph.push('?');
                ph.push_str(&(idx + 2).to_string());
                bind.push(rusqlite::types::Value::Text(id.clone()));
            }
            let sql = format!(
                "SELECT id, seq FROM record_versions WHERE rev_from<=?1 AND (rev_to IS NULL OR rev_to>?1) AND id IN ({ph})"
            );
            let mut stmt = conn.prepare(&sql)?;
            let mut rows = stmt.query(params_from_iter(bind))?;
            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                let seq: i64 = row.get(1)?;
                out.insert(id, seq);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_thread_schema_upgrade_preserves_legacy_rows() {
        let mut conn = Connection::open_in_memory().expect("open in memory");
        let tx = conn.transaction().expect("begin tx");
        tx.execute_batch(
            "CREATE TABLE hz_threads(thread_id TEXT PRIMARY KEY,workspace_id TEXT,title TEXT,status TEXT,updated_at TEXT);
             INSERT INTO hz_threads VALUES ('T3','w','old','active','2026');",
        )
        .expect("seed legacy hz_threads");
        for _ in 0..2 {
            ensure_hz_views_schema_tx(&tx).expect("ensure_hz_views_schema_tx");
        }
        let title: String = tx
            .query_row("SELECT title FROM hz_threads WHERE thread_id='T3'", [], |r| {
                r.get(0)
            })
            .expect("query T3");
        assert_eq!(title, "old");
    }

    #[test]
    fn test_overlay_state_explicit_null_processed_rejected_and_readonly_guarded() {
        let dir = std::env::temp_dir().join(format!("hz-ov-null-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("memory-index.db");
        let ov = open_overlay(&path, false).unwrap();
        let sk = scope_key(Scope::default());
        let bad_payload = r#"{"processed":null}"#;
        let bad_tok = make_reference("overlay", bad_payload).hash;
        ov.writer_db()
            .lock()
            .execute(
                "INSERT INTO overlays(scope, token, payload) VALUES (?1, ?2, ?3)",
                params![sk, bad_tok, bad_payload],
            )
            .unwrap();
        let err = ov.load_overlay_state(Scope::default()).unwrap_err();
        assert!(
            err.to_string()
                .contains("derived index exceeds its supported bounds"),
            "got: {err}"
        );

        // Missing `processed` field defaults to `Some(empty)` and succeeds
        let ok_payload = r#"{"revision":"abc","items":null}"#;
        let ok_tok = make_reference("overlay", ok_payload).hash;
        ov.writer_db()
            .lock()
            .execute(
                "UPDATE overlays SET token=?1, payload=?2 WHERE scope=?3",
                params![ok_tok, ok_payload, sk],
            )
            .unwrap();
        let (st, tok) = ov.load_overlay_state(Scope::default()).unwrap();
        assert_eq!(tok, ok_tok);
        assert!(st.processed.as_ref().unwrap().is_empty());
        ov.close().unwrap();

        let ro_ov = open_overlay(&path, true).unwrap();
        assert!(matches!(
            ro_ov.save_overlay_state(Scope::default(), "tok1", &OverlayState::default()),
            Err(StoreError::ReadOnly(_))
        ));
        ro_ov.close().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_retryable_sqlite_exact_extended_codes() {
        assert!(retryable(&StoreError::Changed));
        for code in [
            rusqlite::ffi::SQLITE_BUSY,
            rusqlite::ffi::SQLITE_BUSY_SNAPSHOT,
            rusqlite::ffi::SQLITE_LOCKED,
            rusqlite::ffi::SQLITE_READONLY_RECOVERY,
            rusqlite::ffi::SQLITE_READONLY_CANTINIT,
            rusqlite::ffi::SQLITE_READONLY_DIRECTORY,
            rusqlite::ffi::SQLITE_READONLY_ROLLBACK,
        ] {
            let err = StoreError::Sqlite(rusqlite::Error::SqliteFailure(
                rusqlite::ffi::Error {
                    code: rusqlite::ffi::ErrorCode::Unknown,
                    extended_code: code,
                },
                None,
            ));
            assert!(retryable(&err), "expected code {code} to be retryable");
        }
        // Plain SQLITE_READONLY (8) or SQLITE_READONLY_DBMOVED (1032) must NOT be retryable!
        for non_retry_code in [
            rusqlite::ffi::SQLITE_READONLY,
            rusqlite::ffi::SQLITE_READONLY_DBMOVED,
            rusqlite::ffi::SQLITE_CORRUPT,
        ] {
            let err = StoreError::Sqlite(rusqlite::Error::SqliteFailure(
                rusqlite::ffi::Error {
                    code: rusqlite::ffi::ErrorCode::Unknown,
                    extended_code: non_retry_code,
                },
                None,
            ));
            assert!(
                !retryable(&err),
                "expected code {non_retry_code} NOT to be retryable"
            );
        }
        assert!(!retryable(&StoreError::other("database is locked")));
    }
}
