use crate::budget::is_private_regular_file;
use crate::context::CallContext;
use crate::errors::LlmError;
use hex;
use parking_lot::Mutex;
use rusqlite::{params, Connection, ErrorCode};
use sha2::{Digest, Sha256};
use std::fs::{self, OpenOptions};
use std::io::ErrorKind;
use std::path::Path;
use std::time::{Duration, Instant};

const MODEL_CACHE_FORMAT: &str = "mnemon-model-cache/v1";

/// SQLite-backed replay cache for identical model requests (`internal/horizon/llm/modelcache.go`).
pub struct ModelCache {
    db: Mutex<Option<Connection>>,
}

impl ModelCache {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, LlmError> {
        let path = path.as_ref();
        if !path.is_absolute() {
            return Err(LlmError::plain("model cache must be an absolute path"));
        }
        if let Some(parent) = path.parent() {
            create_private_dir_all(parent)?;
        }
        create_private_file_if_missing(path)?;
        if !is_private_regular_file(path) {
            return Err(LlmError::plain(
                "model cache must be a private regular file",
            ));
        }

        let conn = Connection::open(path)?;
        conn.busy_timeout(Duration::from_millis(10_000))?;
        wal_mode(&conn)?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS replies(key TEXT PRIMARY KEY,body BLOB NOT NULL)",
        )?;
        Ok(Self {
            db: Mutex::new(Some(conn)),
        })
    }

    pub fn close(&self) -> Result<(), LlmError> {
        if let Some(conn) = self.db.lock().take() {
            conn.close().map_err(|(_, e)| LlmError::from(e))?;
        }
        Ok(())
    }

    pub(crate) fn lookup(&self, ctx: &CallContext, key: &str) -> Option<Vec<u8>> {
        if ctx.is_cancelled() {
            return None;
        }
        let guard = self.db.lock();
        let conn = guard.as_ref()?;
        let mut stmt = conn
            .prepare_cached("SELECT body FROM replies WHERE key=?1")
            .ok()?;
        stmt.query_row(params![key], |row| row.get::<_, Vec<u8>>(0))
            .ok()
    }

    pub(crate) fn store(&self, _ctx: &CallContext, key: &str, body: &[u8]) -> Result<(), LlmError> {
        let guard = self.db.lock();
        let conn = guard
            .as_ref()
            .ok_or_else(|| LlmError::plain("sql: database is closed"))?;
        let mut stmt = conn.prepare_cached(
            "INSERT INTO replies(key,body) VALUES(?1,?2) ON CONFLICT(key) DO UPDATE SET body=excluded.body",
        )?;
        stmt.execute(params![key, body])?;
        Ok(())
    }
}

fn wal_mode(conn: &Connection) -> Result<(), LlmError> {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match conn.query_row("PRAGMA journal_mode=WAL", [], |row| row.get::<_, String>(0)) {
            Ok(mode) if mode.eq_ignore_ascii_case("wal") => return Ok(()),
            Ok(mode) => {
                return Err(LlmError::plain(format!(
                    "model cache journal mode is {mode:?}, not wal"
                )));
            }
            Err(err) => {
                if !is_sqlite_busy(&err) || Instant::now() > deadline {
                    return Err(LlmError::from(err));
                }
            }
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn is_sqlite_busy(err: &rusqlite::Error) -> bool {
    matches!(
        err,
        rusqlite::Error::SqliteFailure(ffi_err, _)
            if ffi_err.code == ErrorCode::DatabaseBusy || ffi_err.code == ErrorCode::DatabaseLocked
    )
}

pub(crate) fn replay_key(kind: &str, endpoint: &str, model: &str, body: &[u8]) -> String {
    let mut hasher = Sha256::new();
    for part in [
        MODEL_CACHE_FORMAT.as_bytes(),
        kind.as_bytes(),
        endpoint.as_bytes(),
        model.as_bytes(),
        body,
    ] {
        hasher.update((part.len() as u64).to_be_bytes());
        hasher.update(part);
    }
    hex::encode(hasher.finalize())
}

pub(crate) fn create_private_dir_all(dir: &Path) -> Result<(), LlmError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true).mode(0o700);
        builder.create(dir)?;
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(dir)?;
    }
    Ok(())
}

pub(crate) fn create_private_file_if_missing(path: &Path) -> Result<(), LlmError> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    match opts.open(path) {
        Ok(_file) => Ok(()),
        Err(e) if e.kind() == ErrorKind::AlreadyExists => Ok(()),
        Err(e) => Err(LlmError::from(e)),
    }
}
