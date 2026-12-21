use crate::error::{StoreError, StoreResult};
use crate::schema::{
    business_schema_version, initialize_unified_conn, is_unified_dir, is_wal_file, make_reference,
    open_reader_db, open_unified_writer_conn, overlay_path, path_exists,
    project_records_to_hz_in_tx, read_storage_manifest, scope_key, sql_placeholders,
    write_storage_manifest, InternalRecord,
};
use crate::timelines_ops::{compare_event_at, current_fact_index};
use crate::types::{
    Directive, FactValue, Scope, StorageManifest, StorageReport, TenantStorageSummary,
    TimelineState, ALT_OVERLAY_DB_NAME, CURRENT_BUSINESS_SCHEMA_VERSION, HORIZON_DB_NAME,
    LAYOUT_SPLIT, LAYOUT_UNIFIED, OP_STATE_FAILED, OP_STATE_RUNNING, OP_STATE_SUCCEEDED,
    OP_STATE_UNKNOWN, OVERLAY_DB_NAME, RECORDS_DB_NAME, STEP_STATE_FAILED, STEP_STATE_PREPARED,
    STEP_STATE_SUCCEEDED, STEP_STATE_UNKNOWN, STORAGE_MANIFEST_NAME, VIEWS_DB_NAME,
};
use chrono::Utc;
use rusqlite::{params, params_from_iter, Connection, OpenFlags, Transaction};
use serde_json::Value as JsonValue;
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

fn discover_tenant_dirs(data_dir: &Path) -> StoreResult<(Vec<PathBuf>, PathBuf)> {
    if data_dir.as_os_str().is_empty() {
        return Err(StoreError::other("data directory is required"));
    }
    let abs_dir = if data_dir.is_absolute() {
        data_dir.to_path_buf()
    } else {
        std::env::current_dir()?.join(data_dir)
    };
    let mut seen = HashSet::new();
    let mut dirs = Vec::new();
    let mut add_if_tenant = |d: PathBuf| {
        if seen.contains(&d) {
            return;
        }
        if path_exists(&d.join(HORIZON_DB_NAME))
            || path_exists(&d.join(RECORDS_DB_NAME))
            || path_exists(&d.join(STORAGE_MANIFEST_NAME))
        {
            seen.insert(d.clone());
            dirs.push(d);
        }
    };
    add_if_tenant(abs_dir.clone());
    let users_dir = abs_dir.join("users");
    if let Ok(entries) = fs::read_dir(&users_dir) {
        for entry in entries.flatten() {
            if entry.file_type().is_ok_and(|ft| ft.is_dir()) {
                add_if_tenant(entry.path());
            }
        }
    }
    dirs.sort();
    Ok((dirs, abs_dir))
}

fn open_migration_sqlite(path: &Path, readonly: bool) -> StoreResult<Connection> {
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
        conn.execute_batch("PRAGMA foreign_keys=ON; PRAGMA synchronous=NORMAL;")?;
    }
    let _: i64 = conn.query_row("SELECT count(*) FROM sqlite_schema", [], |r| r.get(0))?;
    Ok(conn)
}

fn checkpoint_sqlite_file(path: &Path) -> StoreResult<()> {
    if !path_exists(path) {
        return Ok(());
    }
    let wal_sidecar = PathBuf::from(format!("{}-wal", path.display()));
    let w = is_wal_file(path)?;
    if !w && !path_exists(&wal_sidecar) {
        return Ok(());
    }
    let conn = open_migration_sqlite(path, false)?;
    conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")?;
    Ok(())
}

fn sqlite_table_exists(conn: &Connection, table: &str) -> StoreResult<bool> {
    let n: i64 = conn.query_row(
        "SELECT count(*) FROM sqlite_schema WHERE type IN ('table','view') AND name = ?1",
        params![table],
        |r| r.get(0),
    )?;
    Ok(n > 0)
}

fn sqlite_table_columns(conn: &Connection, table: &str) -> StoreResult<HashSet<String>> {
    let escaped = table.replace('\'', "''");
    let mut stmt = conn.prepare(&format!("SELECT name FROM pragma_table_info('{escaped}')"))?;
    let mut rows = stmt.query([])?;
    let mut cols = HashSet::new();
    while let Some(row) = rows.next()? {
        cols.insert(row.get::<_, String>(0)?);
    }
    Ok(cols)
}

fn remove_sqlite_files(path: &Path) {
    let _ = fs::remove_file(path);
    let _ = fs::remove_file(format!("{}-wal", path.display()));
    let _ = fs::remove_file(format!("{}-shm", path.display()));
}

fn archive_sqlite_file(src_path: &Path, suffix: &str) -> StoreResult<()> {
    if !path_exists(src_path) {
        return Ok(());
    }
    checkpoint_sqlite_file(src_path)?;
    let dst_path = PathBuf::from(format!("{}{suffix}", src_path.display()));
    remove_sqlite_files(&dst_path);
    fs::rename(src_path, &dst_path)?;
    let _ = fs::remove_file(format!("{}-wal", src_path.display()));
    let _ = fs::remove_file(format!("{}-shm", src_path.display()));
    let _ = fs::set_permissions(&dst_path, fs::Permissions::from_mode(0o600));
    Ok(())
}

fn verify_sqlite_integrity(conn: &Connection, label: &str) -> StoreResult<()> {
    let mut qc_stmt = conn.prepare("PRAGMA quick_check")?;
    let mut qc_rows = qc_stmt.query([])?;
    let mut messages = Vec::new();
    while let Some(row) = qc_rows.next()? {
        messages.push(row.get::<_, String>(0)?);
    }
    if messages.len() != 1 || !messages[0].eq_ignore_ascii_case("ok") {
        return Err(StoreError::other(format!(
            "sqlite quick_check failed for {label}: {}",
            messages.join("; ")
        )));
    }
    let mut fk_stmt = conn.prepare("PRAGMA foreign_key_check")?;
    let mut fk_rows = fk_stmt.query([])?;
    if let Some(row) = fk_rows.next()? {
        let tbl: String = row.get(0).unwrap_or_default();
        let parent: String = row.get(2).unwrap_or_default();
        return Err(StoreError::other(format!(
            "sqlite foreign_key_check failed for {label} ({tbl} -> {parent})"
        )));
    }
    Ok(())
}

fn compute_read_only_digest(conn: &Connection, rev: i64) -> StoreResult<String> {
    let mut hasher = Sha256::new();
    hasher.update(b"[");
    let mut first = true;
    let mut stmt = conn.prepare(
        "SELECT record_json FROM record_versions
         WHERE rev_from<=?1 AND (rev_to IS NULL OR rev_to>?1) ORDER BY seq",
    )?;
    let mut rows = stmt.query(params![rev])?;
    while let Some(row) = rows.next()? {
        let raw: String = row.get(0)?;
        if !first {
            hasher.update(b",");
        }
        hasher.update(raw.as_bytes());
        first = false;
    }
    hasher.update(b"]");
    Ok(hex::encode(hasher.finalize()))
}

fn init_unified_file(path: &Path) -> StoreResult<Connection> {
    remove_sqlite_files(path);
    {
        let f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?;
        let _ = f.set_permissions(fs::Permissions::from_mode(0o600));
    }
    let mut conn = open_unified_writer_conn(path, false)?;
    initialize_unified_conn(&mut conn)?;
    conn.execute_batch("DELETE FROM meta;")?;
    Ok(conn)
}

fn copy_records_domain(src: &Connection, dst_tx: &Transaction<'_>) -> StoreResult<()> {
    // 1. meta
    {
        let mut stmt = src
            .prepare("SELECT key, value FROM meta ORDER BY key")
            .map_err(|e| StoreError::other(format!("read meta: {e}")))?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare("INSERT INTO meta(key, value) VALUES(?1, ?2)")?;
        while let Some(row) = rows.next()? {
            let k: String = row.get(0)?;
            let v: String = row.get(1)?;
            ins.execute(params![k, v])
                .map_err(|e| StoreError::other(format!("insert meta {k:?}: {e}")))?;
        }
    }

    // 2. record_versions WITH EXPLICIT rowid so Head.Version, TimelineState.Watermark,
    // SourceProgress.Version, and lexical_documents.version_id remain 100% identical!
    let mut active_by_rev: BTreeMap<i64, Vec<InternalRecord>> = BTreeMap::new();
    {
        let mut stmt = src
            .prepare(
                "SELECT rowid, id, seq, rev_from, rev_to, record_json, search_text, vector_text,
                        kind, scope, workspace_id, session_id, date, state, status_json, created_at
                 FROM record_versions ORDER BY rowid ASC",
            )
            .map_err(|e| StoreError::other(format!("read record_versions: {e}")))?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(
            "INSERT INTO record_versions(
                rowid, id, seq, rev_from, rev_to, record_json, search_text, vector_text,
                kind, scope, workspace_id, session_id, date, state, status_json, created_at
             ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
        )?;
        while let Some(row) = rows.next()? {
            let rowid: i64 = row.get(0)?;
            let id: String = row.get(1)?;
            let seq: i64 = row.get(2)?;
            let rev_from: i64 = row.get(3)?;
            let rev_to: Option<i64> = row.get(4)?;
            let rec_json: String = row.get(5)?;
            let search_txt: String = row.get(6)?;
            let vec_txt: String = row.get(7)?;
            let kind: String = row.get(8)?;
            let scope: String = row.get(9)?;
            let ws_id: Option<String> = row.get(10)?;
            let sess_id: Option<String> = row.get(11)?;
            let date: Option<String> = row.get(12)?;
            let state: String = row.get(13)?;
            let status_json: Option<String> = row.get(14)?;
            let created_at: String = row.get(15)?;

            ins.execute(params![
                rowid,
                id,
                seq,
                rev_from,
                rev_to,
                rec_json,
                search_txt,
                vec_txt,
                kind,
                scope,
                ws_id,
                sess_id,
                date,
                state,
                status_json,
                created_at
            ])
            .map_err(|e| StoreError::other(format!("insert record_version rowid={rowid}: {e}")))?;

            if rev_to.is_none() && (kind == "memory-document" || kind == "memory-record") {
                if let Ok(mut parsed) = InternalRecord::decode_from_raw(&rec_json) {
                    parsed.seq = seq;
                    parsed.version_id = rowid;
                    parsed.write_revision = rev_from;
                    active_by_rev.entry(rev_from).or_default().push(parsed);
                }
            }
        }
    }

    // Project active record_versions into hz_records and hz_chunks, then preserve any explicit rows from src.
    for (rev, recs) in &active_by_rev {
        project_records_to_hz_in_tx(dst_tx, recs, &[], *rev)?;
    }
    if sqlite_table_exists(src, "hz_records")? {
        let cols = sqlite_table_columns(src, "hz_records")?;
        let cons_expr = if cols.contains("consolidated") {
            "consolidated"
        } else {
            "0"
        };
        let mut stmt = src.prepare(&format!(
            "SELECT record_id, workspace_id, source_id, locator, content_hash, role, created_at, rev, {cons_expr}
             FROM hz_records ORDER BY rowid ASC"
        ))?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(
            "INSERT OR REPLACE INTO hz_records(
                record_id, workspace_id, source_id, locator, content_hash, role, created_at, rev, consolidated
             ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
        )?;
        while let Some(row) = rows.next()? {
            ins.execute(params![
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, String>(5)?,
                row.get::<_, String>(6)?,
                row.get::<_, i64>(7)?,
                row.get::<_, i64>(8)?,
            ])?;
        }
    }
    if sqlite_table_exists(src, "hz_chunks")? {
        let mut stmt = src.prepare(
            "SELECT chunk_id, record_id, start_byte, end_byte, content_preview
             FROM hz_chunks ORDER BY rowid ASC",
        )?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(
            "INSERT OR REPLACE INTO hz_chunks(chunk_id, record_id, start_byte, end_byte, content_preview)
             VALUES(?1, ?2, ?3, ?4, ?5)",
        )?;
        while let Some(row) = rows.next()? {
            ins.execute(params![
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, i64>(2)?,
                row.get::<_, i64>(3)?,
                row.get::<_, String>(4)?,
            ])?;
        }
    }

    // 3. embeddings
    if sqlite_table_exists(src, "embeddings")? {
        let mut stmt = src.prepare(
            "SELECT text_hash, model, prefix, vector FROM embeddings ORDER BY text_hash, model, prefix",
        )?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(
            "INSERT INTO embeddings(text_hash, model, prefix, vector) VALUES(?1, ?2, ?3, ?4)",
        )?;
        while let Some(row) = rows.next()? {
            let th: String = row.get(0)?;
            let model: String = row.get(1)?;
            let prefix: String = row.get(2)?;
            let vec: Vec<u8> = row.get(3)?;
            ins.execute(params![th, model, prefix, vec])?;
        }
    }

    // 4. derived_metadata
    if sqlite_table_exists(src, "derived_metadata")? {
        let mut stmt = src.prepare(
            "SELECT source, id, version, meta FROM derived_metadata ORDER BY source, id",
        )?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(
            "INSERT INTO derived_metadata(source, id, version, meta) VALUES(?1, ?2, ?3, ?4)",
        )?;
        while let Some(row) = rows.next()? {
            ins.execute(params![
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, i64>(2)?,
                row.get::<_, String>(3)?,
            ])?;
        }
    }

    // 5. lexical_documents + FTS5 deterministic mechanical rebuild (0 model calls)
    if sqlite_table_exists(src, "lexical_documents")? {
        let mut stmt = src.prepare(
            "SELECT version_id, tokens, token_count FROM lexical_documents ORDER BY version_id ASC",
        )?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(
            "INSERT INTO lexical_documents(version_id, tokens, token_count) VALUES(?1, ?2, ?3)",
        )?;
        let mut count = 0usize;
        while let Some(row) = rows.next()? {
            ins.execute(params![
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, i64>(2)?,
            ])?;
            count += 1;
        }
        if count > 0 {
            dst_tx
                .execute_batch("INSERT INTO lexical_fts(lexical_fts) VALUES('rebuild');")
                .map_err(|e| StoreError::other(format!("rebuild lexical_fts: {e}")))?;
        }
    }

    // 6. source_streams
    if sqlite_table_exists(src, "source_streams")? {
        let mut stmt = src.prepare(
            "SELECT source_id, stream_id, committed_bytes, prefix_digest, next_seq, latest_version, updated_at
             FROM source_streams ORDER BY source_id, stream_id",
        )?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(
            "INSERT INTO source_streams(
                source_id, stream_id, committed_bytes, prefix_digest, next_seq, latest_version, updated_at
             ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        )?;
        while let Some(row) = rows.next()? {
            ins.execute(params![
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, i64>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, i64>(4)?,
                row.get::<_, String>(5)?,
                row.get::<_, String>(6)?,
            ])?;
        }
    }

    // 7. write_receipts
    if sqlite_table_exists(src, "write_receipts")? {
        let mut stmt = src.prepare(
            "SELECT receipt_id, op_id, action, source_id, request_digest, revision, response_json, created_at
             FROM write_receipts ORDER BY rowid ASC",
        )?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(
            "INSERT INTO write_receipts(
                receipt_id, op_id, action, source_id, request_digest, revision, response_json, created_at
             ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        )?;
        while let Some(row) = rows.next()? {
            ins.execute(params![
                row.get::<_, String>(0)?,
                row.get::<_, Option<String>>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, String>(5)?,
                row.get::<_, String>(6)?,
                row.get::<_, String>(7)?,
            ])?;
        }
    }

    // 8. source_attachments
    if sqlite_table_exists(src, "source_attachments")? {
        let mut stmt = src.prepare(
            "SELECT attachment_id, target_source_id, origin_source_id, record_id, record_version,
                    record_hash, mandatory, supersedes_id, revoked_at, created_at
             FROM source_attachments ORDER BY rowid ASC",
        )?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(
            "INSERT INTO source_attachments(
                attachment_id, target_source_id, origin_source_id, record_id, record_version,
                record_hash, mandatory, supersedes_id, revoked_at, created_at
             ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
        )?;
        while let Some(row) = rows.next()? {
            ins.execute(params![
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, i64>(4)?,
                row.get::<_, String>(5)?,
                row.get::<_, i64>(6)?,
                row.get::<_, String>(7)?,
                row.get::<_, String>(8)?,
                row.get::<_, String>(9)?,
            ])?;
        }
    }

    Ok(())
}

fn scoped_hz_thread_key(ws_id: &str, raw_id: &str) -> String {
    if ws_id.is_empty() || ws_id == "global" {
        return raw_id.to_string();
    }
    let prefix = format!("{ws_id}:");
    if raw_id.starts_with(&prefix) {
        raw_id.to_string()
    } else {
        format!("{ws_id}:{raw_id}")
    }
}

fn stable_hz_directive_id(ws_id: &str, text: &str) -> String {
    let norm = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    let hash = horizon_safety::sha256_hex(&format!("{ws_id}\x00{norm}"));
    format!("{ws_id}:dir:{}", &hash[..12])
}

fn normalize_hz_fact_time(raw: &str) -> String {
    let s = raw.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("n/a") || s.eq_ignore_ascii_case("unknown") {
        return String::new();
    }
    let replaced = if s.contains('/') {
        s.replace('/', "-")
    } else {
        s.to_string()
    };
    if replaced.len() == 10 {
        format!("{replaced}T00:00:00Z")
    } else {
        replaced
    }
}

fn infer_ws_id_for_timeline(
    tx: &Transaction<'_>,
    scope_col: &str,
    ts: &TimelineState,
) -> String {
    for ev in &ts.memory.events {
        if let Some((prefix, _)) = ev.event_id.split_once(":ev:") {
            if !prefix.is_empty() {
                return prefix.to_string();
            }
        }
    }
    for vals in ts.memory.facts.values() {
        for fv in vals {
            if let Some((prefix, _)) = fv.fact_id.split_once(":fact:") {
                if !prefix.is_empty() {
                    return prefix.to_string();
                }
            }
        }
    }
    if let Ok(mut stmt) =
        tx.prepare("SELECT DISTINCT workspace_id FROM hz_records WHERE workspace_id != ''")
    {
        if let Ok(mut rows) = stmt.query([]) {
            while let Ok(Some(row)) = rows.next() {
                if let Ok(ws) = row.get::<_, String>(0) {
                    let sk = scope_key(Scope {
                        workspace_id: Some(ws.clone()),
                        ..Default::default()
                    });
                    if sk == scope_col {
                        return ws;
                    }
                }
            }
        }
    }
    scope_col.to_string()
}

fn load_hz_origin_times_tx(tx: &Transaction<'_>) -> HashMap<String, String> {
    let mut map = HashMap::new();
    if let Ok(mut stmt) = tx.prepare(
        "SELECT c.chunk_id, r.record_id, r.created_at
         FROM hz_records r
         LEFT JOIN hz_chunks c ON c.record_id = r.record_id",
    ) {
        if let Ok(mut rows) = stmt.query([]) {
            while let Ok(Some(row)) = rows.next() {
                let chunk_id: Option<String> = row.get(0).unwrap_or(None);
                let rec_id: String = row.get(1).unwrap_or_default();
                let created: String = row.get(2).unwrap_or_default();
                if !rec_id.is_empty() {
                    map.insert(rec_id, created.clone());
                }
                if let Some(cid) = chunk_id {
                    if !cid.is_empty() {
                        map.insert(cid, created);
                    }
                }
            }
        }
    }
    map
}

fn best_origin_time(records: &[String], origins: &HashMap<String, String>) -> String {
    let mut best = String::new();
    for rid in records {
        if let Some(ts) = origins.get(rid) {
            if !ts.is_empty()
                && (best.is_empty() || compare_event_at(ts, &best) == Ordering::Greater)
            {
                best = ts.clone();
            }
        }
    }
    best
}

fn project_timeline_state_to_hz_tx(
    tx: &Transaction<'_>,
    scope_col: &str,
    ts: &TimelineState,
) -> StoreResult<()> {
    let ws_id = infer_ws_id_for_timeline(tx, scope_col, ts);
    let now = Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Nanos, true);
    let origins = load_hz_origin_times_tx(tx);

    for sql in [
        "DELETE FROM hz_evidence WHERE target_kind = 'event' AND target_id IN (SELECT e.event_id FROM hz_events e JOIN hz_threads t ON t.thread_id = e.thread_id WHERE t.workspace_id = ?1)",
        "DELETE FROM hz_evidence WHERE target_kind = 'fact' AND target_id IN (SELECT fact_id FROM hz_facts WHERE workspace_id = ?1)",
        "DELETE FROM hz_evidence WHERE target_kind = 'thread' AND target_id IN (SELECT thread_id FROM hz_threads WHERE workspace_id = ?1)",
        "DELETE FROM hz_evidence WHERE target_kind = 'directive' AND target_id IN (SELECT directive_id FROM hz_directives WHERE workspace_id = ?1)",
        "DELETE FROM hz_events WHERE thread_id IN (SELECT thread_id FROM hz_threads WHERE workspace_id = ?1)",
        "DELETE FROM hz_threads WHERE workspace_id = ?1",
        "DELETE FROM hz_facts WHERE workspace_id = ?1",
        "DELETE FROM hz_directives WHERE workspace_id = ?1",
    ] {
        tx.execute(sql, params![ws_id])?;
    }

    let mut evidence_rows: Vec<(&'static str, String, String)> = Vec::new();
    let mut known_threads = HashSet::new();

    {
        let mut ins_thread = tx.prepare(
            "INSERT OR REPLACE INTO hz_threads(thread_id, workspace_id, title, status, updated_at)
             VALUES(?1, ?2, ?3, 'active', ?4)",
        )?;
        for th in &ts.memory.threads {
            let tid = scoped_hz_thread_key(&ws_id, &th.id);
            known_threads.insert(tid.clone());
            ins_thread.execute(params![tid, ws_id, th.title, now])?;
        }
        let mut ins_event = tx.prepare(
            "INSERT OR REPLACE INTO hz_events(event_id, thread_id, event_date, summary)
             VALUES(?1, ?2, ?3, ?4)",
        )?;
        for (idx, ev) in ts.memory.events.iter().enumerate() {
            let tid = scoped_hz_thread_key(&ws_id, &ev.thread);
            if known_threads.insert(tid.clone()) {
                ins_thread.execute(params![tid, ws_id, ev.thread, now])?;
            }
            let ev_id = if ev.event_id.is_empty() {
                format!("{ws_id}:ev:{idx}")
            } else {
                ev.event_id.clone()
            };
            let best = best_origin_time(&ev.records, &origins);
            let raw_date = ev.date.trim();
            let ev_date = if raw_date.is_empty() && !best.is_empty() {
                if best.len() >= 10 {
                    best[..10].to_string()
                } else {
                    best
                }
            } else {
                raw_date.to_string()
            };
            ins_event.execute(params![ev_id, tid, ev_date, ev.text])?;
            for rec_id in &ev.records {
                if !rec_id.is_empty() {
                    evidence_rows.push(("event", ev_id.clone(), rec_id.clone()));
                    evidence_rows.push(("thread", tid.clone(), rec_id.clone()));
                }
            }
        }
    }

    let fact_keys: Vec<String> = if !ts.memory.fact_order.is_empty() {
        ts.memory.fact_order.clone()
    } else {
        ts.memory.facts.keys().cloned().collect()
    };

    {
        let mut ins_fact = tx.prepare(
            "INSERT OR REPLACE INTO hz_facts(
                fact_id, workspace_id, key, value, status, supersedes_fact_id, updated_at
             ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        )?;
        for key in &fact_keys {
            let Some(raw_vals) = ts.memory.facts.get(key) else {
                continue;
            };
            let mut vals: Vec<FactValue> = raw_vals.clone();
            let mut cur = current_fact_index(&vals);
            if cur >= 0 && (cur as usize) + 1 < vals.len() {
                let active = vals.remove(cur as usize);
                vals.push(active);
                cur = (vals.len() - 1) as isize;
            }
            let mut prev_fact_id = String::new();
            for (idx, fv) in vals.iter().enumerate() {
                let fact_id = if fv.fact_id.is_empty() {
                    let h = horizon_safety::sha256_hex(&format!("{ws_id}\x00{key}\x00{idx}"));
                    format!("{ws_id}:fact:{}", &h[..16])
                } else {
                    fv.fact_id.clone()
                };
                let status = if (idx as isize) != cur {
                    "superseded"
                } else if fv.conflict {
                    "proposed"
                } else {
                    "confirmed"
                };
                let supersedes = if idx > 0 {
                    prev_fact_id.clone()
                } else {
                    String::new()
                };
                let mut updated_at = best_origin_time(&fv.records, &origins);
                if updated_at.is_empty() {
                    updated_at = normalize_hz_fact_time(&fv.date);
                }
                if updated_at.is_empty() {
                    updated_at = now.clone();
                }
                ins_fact.execute(params![
                    fact_id,
                    ws_id,
                    key,
                    fv.value,
                    status,
                    supersedes,
                    updated_at
                ])?;
                for rec_id in &fv.records {
                    if !rec_id.is_empty() {
                        evidence_rows.push(("fact", fact_id.clone(), rec_id.clone()));
                    }
                }
                prev_fact_id = fact_id;
            }
        }
    }

    {
        let mut ins_dir = tx.prepare(
            "INSERT OR REPLACE INTO hz_directives(
                directive_id, workspace_id, thread_id, text, date, updated_at
             ) VALUES(?1, ?2, ?3, ?4, ?5, ?6)",
        )?;
        let mut seen_dir_ev = HashSet::new();
        for d in &ts.memory.directives {
            let txt = d.text.trim();
            if txt.is_empty() {
                continue;
            }
            let dir_id = stable_hz_directive_id(&ws_id, txt);
            let thread_id = if d.thread.trim().is_empty() {
                String::new()
            } else {
                scoped_hz_thread_key(&ws_id, d.thread.trim())
            };
            let date_str = d.date.trim().to_string();
            let mut updated_at = best_origin_time(&d.records, &origins);
            if updated_at.is_empty() {
                updated_at = normalize_hz_fact_time(&d.date);
            }
            if updated_at.is_empty() {
                updated_at = now.clone();
            }
            ins_dir.execute(params![dir_id, ws_id, thread_id, txt, date_str, updated_at])?;
            for rec_id in &d.records {
                let rid = rec_id.trim();
                if !rid.is_empty() && seen_dir_ev.insert((dir_id.clone(), rid.to_string())) {
                    evidence_rows.push(("directive", dir_id.clone(), rid.to_string()));
                }
            }
        }
    }

    if !evidence_rows.is_empty() {
        let mut ins_ev = tx.prepare(
            "INSERT INTO hz_evidence(target_kind, target_id, chunk_id) VALUES(?1, ?2, ?3)",
        )?;
        for (tk, tid, cid) in evidence_rows {
            ins_ev.execute(params![tk, tid, cid])?;
        }
    }

    // Sync consolidated flags on hz_records for all settled records and chunks.
    let mut settled_ids = Vec::new();
    let mut seen_settled = HashSet::new();
    let mut add_settled = |id: &str| {
        let trimmed = id.trim();
        if !trimmed.is_empty() && seen_settled.insert(trimmed.to_string()) {
            settled_ids.push(trimmed.to_string());
        }
    };
    for (id, prog) in &ts.source_processed {
        if !prog.failed {
            add_settled(id);
        }
    }
    for ev in &ts.memory.events {
        for rid in &ev.records {
            add_settled(rid);
        }
    }
    for key in &fact_keys {
        if let Some(vals) = ts.memory.facts.get(key) {
            for fv in vals {
                for rid in &fv.records {
                    add_settled(rid);
                }
            }
        }
    }
    for d in &Vec::<Directive>::from(ts.memory.directives.clone()) {
        for rid in &d.records {
            add_settled(rid);
        }
    }
    for batch in settled_ids.chunks(400) {
        let ph = sql_placeholders(batch.len());
        tx.execute(
            &format!("UPDATE hz_records SET consolidated = 1 WHERE record_id IN ({ph})"),
            params_from_iter(batch.iter()),
        )?;
        tx.execute(
            &format!(
                "UPDATE hz_records SET consolidated = 1 WHERE record_id IN (SELECT record_id FROM hz_chunks WHERE chunk_id IN ({ph}))"
            ),
            params_from_iter(batch.iter()),
        )?;
    }

    Ok(())
}

fn copy_overlay_domain(
    src: &Connection,
    dst_tx: &Transaction<'_>,
    ignore_duplicates: bool,
) -> StoreResult<()> {
    let insert_verb = if ignore_duplicates {
        "INSERT OR IGNORE"
    } else {
        "INSERT"
    };

    if sqlite_table_exists(src, "overlays")? {
        let mut stmt = src.prepare("SELECT scope, token, payload FROM overlays ORDER BY scope")?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(&format!(
            "{insert_verb} INTO overlays(scope, token, payload) VALUES(?1, ?2, ?3)"
        ))?;
        while let Some(row) = rows.next()? {
            let scope: String = row.get(0)?;
            let token: String = row.get(1)?;
            let payload: String = row.get(2)?;
            if token != make_reference("index", &payload).hash {
                return Err(StoreError::other(format!(
                    "overlay scope {scope} token digest mismatch"
                )));
            }
            ins.execute(params![scope, token, payload])?;
        }
    }

    if sqlite_table_exists(src, "timelines")? {
        let mut stmt =
            src.prepare("SELECT scope, token, payload FROM timelines ORDER BY scope")?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(&format!(
            "{insert_verb} INTO timelines(scope, token, payload) VALUES(?1, ?2, ?3)"
        ))?;
        let mut projected = Vec::new();
        while let Some(row) = rows.next()? {
            let scope: String = row.get(0)?;
            let token: String = row.get(1)?;
            let payload: String = row.get(2)?;
            if token != make_reference("timelines", &payload).hash {
                return Err(StoreError::other(format!(
                    "timelines scope {scope} token digest mismatch"
                )));
            }
            let mut ts: TimelineState = serde_json::from_str(&payload)
                .map_err(|e| StoreError::other(format!("timelines scope {scope} invalid JSON: {e}")))?;
            ts.normalize().map_err(|e| {
                StoreError::other(format!("timelines scope {scope} invalid state: {e}"))
            })?;
            let n = ins.execute(params![scope, token, payload])?;
            if n > 0 {
                projected.push((scope, ts));
            }
        }
        for (scope, ts) in &projected {
            project_timeline_state_to_hz_tx(dst_tx, scope, ts)?;
        }
    }

    // Also preserve any pre-existing explicit hz_* rows from src if present.
    let hz_verb = if ignore_duplicates {
        "INSERT OR IGNORE"
    } else {
        "INSERT OR REPLACE"
    };
    if sqlite_table_exists(src, "hz_threads")? {
        let mut stmt = src.prepare(
            "SELECT thread_id, workspace_id, title, status, updated_at FROM hz_threads ORDER BY rowid ASC",
        )?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(&format!(
            "{hz_verb} INTO hz_threads(thread_id, workspace_id, title, status, updated_at) VALUES(?1, ?2, ?3, ?4, ?5)"
        ))?;
        while let Some(row) = rows.next()? {
            ins.execute(params![
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
            ])?;
        }
    }
    if sqlite_table_exists(src, "hz_events")? {
        let mut stmt = src.prepare(
            "SELECT event_id, thread_id, event_date, summary FROM hz_events ORDER BY rowid ASC",
        )?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(&format!(
            "{hz_verb} INTO hz_events(event_id, thread_id, event_date, summary) VALUES(?1, ?2, ?3, ?4)"
        ))?;
        while let Some(row) = rows.next()? {
            ins.execute(params![
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
            ])?;
        }
    }
    if sqlite_table_exists(src, "hz_facts")? {
        let mut stmt = src.prepare(
            "SELECT fact_id, workspace_id, key, value, status, supersedes_fact_id, updated_at FROM hz_facts ORDER BY rowid ASC",
        )?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(&format!(
            "{hz_verb} INTO hz_facts(fact_id, workspace_id, key, value, status, supersedes_fact_id, updated_at) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7)"
        ))?;
        while let Some(row) = rows.next()? {
            ins.execute(params![
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, String>(5)?,
                row.get::<_, String>(6)?,
            ])?;
        }
    }
    if sqlite_table_exists(src, "hz_directives")? {
        let mut stmt = src.prepare(
            "SELECT directive_id, workspace_id, thread_id, text, date, updated_at FROM hz_directives ORDER BY rowid ASC",
        )?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(&format!(
            "{hz_verb} INTO hz_directives(directive_id, workspace_id, thread_id, text, date, updated_at) VALUES(?1, ?2, ?3, ?4, ?5, ?6)"
        ))?;
        while let Some(row) = rows.next()? {
            ins.execute(params![
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, String>(5)?,
            ])?;
        }
    }
    if sqlite_table_exists(src, "hz_evidence")? {
        let mut existing = HashSet::new();
        {
            let mut cur = dst_tx.prepare("SELECT target_kind, target_id, chunk_id FROM hz_evidence")?;
            let mut cur_rows = cur.query([])?;
            while let Some(r) = cur_rows.next()? {
                existing.insert((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ));
            }
        }
        let mut stmt = src.prepare(
            "SELECT target_kind, target_id, chunk_id FROM hz_evidence ORDER BY rowid ASC",
        )?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(
            "INSERT INTO hz_evidence(target_kind, target_id, chunk_id) VALUES(?1, ?2, ?3)",
        )?;
        while let Some(row) = rows.next()? {
            let tk: String = row.get(0)?;
            let tid: String = row.get(1)?;
            let cid: String = row.get(2)?;
            if existing.insert((tk.clone(), tid.clone(), cid.clone())) {
                ins.execute(params![tk, tid, cid])?;
            }
        }
    }

    Ok(())
}

fn reconcile_link_backfill_scopes_tx(tx: &Transaction<'_>) -> StoreResult<()> {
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

fn copy_views_aux_domain(src: &Connection, dst_tx: &Transaction<'_>) -> StoreResult<()> {
    if sqlite_table_exists(src, "views")? {
        let mut stmt = src.prepare("SELECT id, scope, token, payload FROM views ORDER BY id")?;
        let mut rows = stmt.query([])?;
        let mut ins =
            dst_tx.prepare("INSERT INTO views(id, scope, token, payload) VALUES(?1, ?2, ?3, ?4)")?;
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            let scope: String = row.get(1)?;
            let token: String = row.get(2)?;
            let payload: String = row.get(3)?;
            if token != make_reference("view", &payload).hash {
                return Err(StoreError::other(format!(
                    "view {id:?} token digest mismatch"
                )));
            }
            ins.execute(params![id, scope, token, payload])?;
        }
    }

    if sqlite_table_exists(src, "operations")? {
        let cols = sqlite_table_columns(src, "operations")?;
        let wr_expr = if cols.contains("write_receipt_id") {
            "write_receipt_id"
        } else {
            "''"
        };
        let mut stmt = src.prepare(&format!(
            "SELECT op_id, target_kind, target_id, request_digest, state, result_version, {wr_expr},
                    result_json, settled_watermarks_json, error, created_at, updated_at
             FROM operations ORDER BY rowid ASC"
        ))?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(
            "INSERT INTO operations(
                op_id, target_kind, target_id, request_digest, state, result_version,
                write_receipt_id, result_json, settled_watermarks_json, error, created_at, updated_at
             ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
        )?;
        while let Some(row) = rows.next()? {
            ins.execute(params![
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, String>(5)?,
                row.get::<_, String>(6)?,
                row.get::<_, String>(7)?,
                row.get::<_, String>(8)?,
                row.get::<_, String>(9)?,
                row.get::<_, String>(10)?,
                row.get::<_, String>(11)?,
            ])?;
        }
    }

    if sqlite_table_exists(src, "ops_steps")? {
        let cols = sqlite_table_columns(src, "ops_steps")?;
        let pk_expr = if cols.contains("provider_kind") {
            "provider_kind"
        } else {
            "''"
        };
        let ct_expr = if cols.contains("call_type") {
            "call_type"
        } else {
            "''"
        };
        let mut stmt = src.prepare(&format!(
            "SELECT op_id, step_index, step_kind, state, reserved_cost, settled_cost, currency,
                    budget_hold_id, watermark, {pk_expr}, {ct_expr}, updated_at
             FROM ops_steps ORDER BY op_id ASC, step_index ASC"
        ))?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(
            "INSERT INTO ops_steps(
                op_id, step_index, step_kind, state, reserved_cost, settled_cost, currency,
                budget_hold_id, watermark, provider_kind, call_type, updated_at
             ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
        )?;
        while let Some(row) = rows.next()? {
            ins.execute(params![
                row.get::<_, String>(0)?,
                row.get::<_, i64>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, f64>(4)?,
                row.get::<_, f64>(5)?,
                row.get::<_, String>(6)?,
                row.get::<_, String>(7)?,
                row.get::<_, String>(8)?,
                row.get::<_, String>(9)?,
                row.get::<_, String>(10)?,
                row.get::<_, String>(11)?,
            ])?;
        }
    }

    if sqlite_table_exists(src, "view_versions")? {
        let mut conflicts = Vec::new();
        {
            let mut c_stmt = src.prepare(
                "SELECT view_id, scope, generation, COUNT(*), GROUP_CONCAT(result_version, ',')
                 FROM view_versions
                 GROUP BY view_id, scope, generation
                 HAVING COUNT(*) > 1
                 ORDER BY view_id, scope, generation",
            )?;
            let mut c_rows = c_stmt.query([])?;
            while let Some(row) = c_rows.next()? {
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

        let vv_cols = sqlite_table_columns(src, "view_versions")?;
        let base_expr = "COALESCE(NULLIF(json_extract(dependency_manifest_json, '$.rawRevision'), ''), NULLIF(json_extract(snapshot_json, '$.rawRevision'), ''), '')";
        let raw_rev_expr = if vv_cols.contains("raw_revision") {
            format!("COALESCE(NULLIF(raw_revision, ''), {base_expr})")
        } else {
            base_expr.to_string()
        };
        let mut stmt = src.prepare(&format!(
            "SELECT view_id, scope, generation, result_version, {raw_rev_expr}, spec_version,
                    spec_json, snapshot_json, dependency_manifest_json, retained, published_op_id, created_at
             FROM view_versions ORDER BY rowid ASC"
        ))?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(
            "INSERT INTO view_versions(
                view_id, scope, generation, result_version, raw_revision, spec_version,
                spec_json, snapshot_json, dependency_manifest_json, retained, published_op_id, created_at
             ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
        )?;
        while let Some(row) = rows.next()? {
            ins.execute(params![
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, i64>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, i64>(5)?,
                row.get::<_, String>(6)?,
                row.get::<_, String>(7)?,
                row.get::<_, String>(8)?,
                row.get::<_, i64>(9)?,
                row.get::<_, String>(10)?,
                row.get::<_, String>(11)?,
            ])?;
        }
        dst_tx.execute_batch(
            "INSERT INTO view_generation_seq(view_id, scope, max_generation)
             SELECT view_id, scope, MAX(generation) FROM view_versions
             GROUP BY view_id, scope
             ON CONFLICT(view_id, scope) DO UPDATE SET
               max_generation = CASE WHEN excluded.max_generation > view_generation_seq.max_generation THEN excluded.max_generation ELSE view_generation_seq.max_generation END;",
        )?;
    }

    if sqlite_table_exists(src, "view_generation_seq")? {
        let mut stmt = src.prepare(
            "SELECT view_id, scope, max_generation FROM view_generation_seq ORDER BY view_id, scope",
        )?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(
            "INSERT INTO view_generation_seq(view_id, scope, max_generation) VALUES(?1, ?2, ?3)
             ON CONFLICT(view_id, scope) DO UPDATE SET
               max_generation = CASE WHEN excluded.max_generation > view_generation_seq.max_generation THEN excluded.max_generation ELSE view_generation_seq.max_generation END",
        )?;
        while let Some(row) = rows.next()? {
            ins.execute(params![
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, i64>(2)?,
            ])?;
        }
    }

    if sqlite_table_exists(src, "horizon_extractions")? {
        let mut stmt = src.prepare(
            "SELECT cache_key, source_id, model_sig, records_json, payload_json, created_at
             FROM horizon_extractions ORDER BY rowid ASC",
        )?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(
            "INSERT OR REPLACE INTO horizon_extractions(
                cache_key, source_id, model_sig, records_json, payload_json, created_at
             ) VALUES(?1, ?2, ?3, ?4, ?5, ?6)",
        )?;
        while let Some(row) = rows.next()? {
            ins.execute(params![
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, String>(5)?,
            ])?;
        }
    }

    if sqlite_table_exists(src, "horizon_extraction_spans")? {
        let mut stmt = src.prepare(
            "SELECT record_id, cache_key, ordinal, total
             FROM horizon_extraction_spans ORDER BY rowid ASC",
        )?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(
            "INSERT OR REPLACE INTO horizon_extraction_spans(record_id, cache_key, ordinal, total)
             VALUES(?1, ?2, ?3, ?4)",
        )?;
        while let Some(row) = rows.next()? {
            ins.execute(params![
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, i64>(2)?,
                row.get::<_, i64>(3)?,
            ])?;
        }
    }

    if sqlite_table_exists(src, "horizon_link_backfills")? {
        let bf_cols = sqlite_table_columns(src, "horizon_link_backfills")?;
        let scope_json_expr = if bf_cols.contains("scope_json") {
            "COALESCE(scope_json, '')"
        } else {
            "''"
        };
        let ext_expr = if bf_cols.contains("extraction_key") {
            "COALESCE(NULLIF(extraction_key, ''), backfill_id)"
        } else {
            "backfill_id"
        };
        let mut stmt = src.prepare(&format!(
            "SELECT scope_key, {ext_expr}, backfill_id, {scope_json_expr}, source_id,
                    records_json, batch_memory_json, status, reason, created_at, verified_at
             FROM horizon_link_backfills ORDER BY rowid ASC"
        ))?;
        let mut rows = stmt.query([])?;
        let mut ins = dst_tx.prepare(
            "INSERT OR REPLACE INTO horizon_link_backfills(
                scope_key, extraction_key, backfill_id, scope_json, source_id,
                records_json, batch_memory_json, status, reason, created_at, verified_at
             ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
        )?;
        while let Some(row) = rows.next()? {
            ins.execute(params![
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, String>(5)?,
                row.get::<_, String>(6)?,
                row.get::<_, String>(7)?,
                row.get::<_, String>(8)?,
                row.get::<_, String>(9)?,
                row.get::<_, String>(10)?,
            ])?;
        }
        reconcile_link_backfill_scopes_tx(dst_tx)?;
    }

    Ok(())
}

fn summarize_and_verify_handles(
    dir: &Path,
    layout: &str,
    overlay_file: &str,
    rec_db: &Connection,
    ov_db: Option<&Connection>,
    view_db: Option<&Connection>,
) -> StoreResult<TenantStorageSummary> {
    verify_sqlite_integrity(rec_db, "records")?;
    if let Some(ov) = ov_db {
        if !std::ptr::eq(ov, rec_db) {
            verify_sqlite_integrity(ov, "overlay")?;
        }
    }
    if let Some(vw) = view_db {
        if !std::ptr::eq(vw, rec_db) {
            verify_sqlite_integrity(vw, "views")?;
        }
    }

    let mut sum = TenantStorageSummary {
        dir: dir.display().to_string(),
        layout: layout.to_string(),
        overlay_file: overlay_file.to_string(),
        ..Default::default()
    };

    let rev_str: String = rec_db
        .query_row("SELECT value FROM meta WHERE key = 'revision'", [], |r| {
            r.get(0)
        })
        .map_err(|e| StoreError::other(format!("read meta revision: {e}")))?;
    let stored_digest: String = rec_db
        .query_row("SELECT value FROM meta WHERE key = 'digest'", [], |r| {
            r.get(0)
        })
        .map_err(|e| StoreError::other(format!("read meta digest: {e}")))?;
    let rev_num: i64 = rev_str
        .parse()
        .map_err(|e| StoreError::other(format!("invalid meta revision {rev_str:?}: {e}")))?;
    let computed_digest = compute_read_only_digest(rec_db, rev_num)
        .map_err(|e| StoreError::other(format!("recompute streaming SHA-256 digest: {e}")))?;
    if computed_digest != stored_digest {
        return Err(StoreError::other(format!(
            "records digest mismatch: stored={stored_digest} computed={computed_digest}"
        )));
    }
    sum.revision = stored_digest;

    sum.record_versions =
        rec_db.query_row("SELECT count(*) FROM record_versions", [], |r| r.get(0))?;
    sum.replaced_records = rec_db.query_row(
        "SELECT count(*) FROM (SELECT id FROM record_versions GROUP BY id HAVING count(*) > 1)",
        [],
        |r| r.get(0),
    )?;
    if sqlite_table_exists(rec_db, "lexical_documents")? {
        sum.lexical_documents =
            rec_db.query_row("SELECT count(*) FROM lexical_documents", [], |r| r.get(0))?;
    }
    if sqlite_table_exists(rec_db, "derived_metadata")? {
        sum.derived_metadata =
            rec_db.query_row("SELECT count(*) FROM derived_metadata", [], |r| r.get(0))?;
    }
    if sqlite_table_exists(rec_db, "embeddings")? {
        sum.embeddings = rec_db.query_row("SELECT count(*) FROM embeddings", [], |r| r.get(0))?;
    }
    if sqlite_table_exists(rec_db, "source_streams")? {
        sum.source_streams =
            rec_db.query_row("SELECT count(*) FROM source_streams", [], |r| r.get(0))?;
    }
    if sqlite_table_exists(rec_db, "write_receipts")? {
        sum.write_receipts =
            rec_db.query_row("SELECT count(*) FROM write_receipts", [], |r| r.get(0))?;
    }
    if sqlite_table_exists(rec_db, "source_attachments")? {
        sum.source_attachments =
            rec_db.query_row("SELECT count(*) FROM source_attachments", [], |r| r.get(0))?;
    }

    if let Some(ov) = ov_db {
        if sqlite_table_exists(ov, "overlays")? {
            let mut stmt = ov.prepare("SELECT scope, token, payload FROM overlays")?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let sc: String = row.get(0)?;
                let tok: String = row.get(1)?;
                let pay: String = row.get(2)?;
                if tok != make_reference("index", &pay).hash {
                    return Err(StoreError::other(format!(
                        "verify overlay {sc}: digest mismatch"
                    )));
                }
                if serde_json::from_str::<JsonValue>(&pay).is_err() {
                    return Err(StoreError::other(format!(
                        "verify overlay {sc}: invalid JSON"
                    )));
                }
                sum.overlays += 1;
            }
        }
        if sqlite_table_exists(ov, "timelines")? {
            let mut stmt = ov.prepare("SELECT scope, token, payload FROM timelines")?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let sc: String = row.get(0)?;
                let tok: String = row.get(1)?;
                let pay: String = row.get(2)?;
                if tok != make_reference("timelines", &pay).hash {
                    return Err(StoreError::other(format!(
                        "verify timelines {sc}: digest mismatch"
                    )));
                }
                let mut ts: TimelineState = serde_json::from_str(&pay).map_err(|e| {
                    StoreError::other(format!("verify timelines {sc} JSON: {e}"))
                })?;
                ts.normalize().map_err(|e| {
                    StoreError::other(format!("verify timelines {sc} normalize: {e}"))
                })?;
                if ts.watermark > sum.timeline_watermark {
                    sum.timeline_watermark = ts.watermark;
                }
                sum.timelines += 1;
            }
        }
    }

    if let Some(vw) = view_db {
        if sqlite_table_exists(vw, "views")? {
            let mut stmt = vw.prepare("SELECT id, token, payload FROM views")?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                let tok: String = row.get(1)?;
                let pay: String = row.get(2)?;
                if tok != make_reference("view", &pay).hash {
                    return Err(StoreError::other(format!(
                        "verify view {id:?}: token digest mismatch"
                    )));
                }
                let val: JsonValue = serde_json::from_str(&pay).map_err(|_| {
                    StoreError::other(format!("verify view {id:?}: invalid JSON payload"))
                })?;
                sum.views += 1;
                if val.get("search").is_none_or(|v| v.is_null()) {
                    sum.unbuilt_views += 1;
                }
            }
        }

        if sqlite_table_exists(vw, "operations")? {
            let mut stmt =
                vw.prepare("SELECT op_id, state, settled_watermarks_json FROM operations")?;
            let mut rows = stmt.query([])?;
            let mut valid_ops = HashSet::new();
            while let Some(row) = rows.next()? {
                let op_id: String = row.get(0)?;
                let st: String = row.get(1)?;
                let wm: String = row.get(2)?;
                if !matches!(
                    st.as_str(),
                    OP_STATE_RUNNING | OP_STATE_SUCCEEDED | OP_STATE_FAILED | OP_STATE_UNKNOWN
                ) {
                    return Err(StoreError::other(format!(
                        "verify operation {op_id:?}: invalid state {st:?}"
                    )));
                }
                if !wm.is_empty() && serde_json::from_str::<JsonValue>(&wm).is_err() {
                    return Err(StoreError::other(format!(
                        "verify operation {op_id:?}: invalid settled_watermarks_json"
                    )));
                }
                valid_ops.insert(op_id);
                sum.operations += 1;
            }

            if sqlite_table_exists(vw, "ops_steps")? {
                let mut s_stmt =
                    vw.prepare("SELECT op_id, step_index, state FROM ops_steps")?;
                let mut s_rows = s_stmt.query([])?;
                while let Some(row) = s_rows.next()? {
                    let op_id: String = row.get(0)?;
                    let idx: i64 = row.get(1)?;
                    let st: String = row.get(2)?;
                    if !valid_ops.contains(&op_id) {
                        return Err(StoreError::other(format!(
                            "verify ops_step ({op_id:?},{idx}): orphan step"
                        )));
                    }
                    if !matches!(
                        st.as_str(),
                        STEP_STATE_PREPARED
                            | STEP_STATE_SUCCEEDED
                            | STEP_STATE_FAILED
                            | STEP_STATE_UNKNOWN
                    ) {
                        return Err(StoreError::other(format!(
                            "verify ops_step ({op_id:?},{idx}): invalid state {st:?}"
                        )));
                    }
                    sum.operation_steps += 1;
                }
            }
        }

        if sqlite_table_exists(vw, "view_versions")? {
            let mut vv_stmt = vw.prepare(
                "SELECT result_version, spec_json, snapshot_json FROM view_versions",
            )?;
            let mut vv_rows = vv_stmt.query([])?;
            while let Some(row) = vv_rows.next()? {
                let rv: String = row.get(0)?;
                let sj: String = row.get(1)?;
                let pj: String = row.get(2)?;
                if serde_json::from_str::<JsonValue>(&sj).is_err()
                    || serde_json::from_str::<JsonValue>(&pj).is_err()
                {
                    return Err(StoreError::other(format!(
                        "verify view_version {rv:?}: invalid JSON"
                    )));
                }
                sum.view_versions += 1;
            }
        }
    }

    if let Some(vw) = view_db {
        if let Ok(sv) = business_schema_version(vw) {
            if sv > sum.schema_version {
                sum.schema_version = sv;
            }
        }
    }
    if sum.schema_version == 0 {
        if let Ok(sv) = business_schema_version(rec_db) {
            if sv > sum.schema_version {
                sum.schema_version = sv;
            }
        }
    }

    Ok(sum)
}

fn assert_parity(a: &TenantStorageSummary, b: &TenantStorageSummary) -> StoreResult<()> {
    if a.revision != b.revision
        || a.record_versions != b.record_versions
        || a.replaced_records != b.replaced_records
        || a.lexical_documents != b.lexical_documents
        || a.derived_metadata != b.derived_metadata
        || a.embeddings != b.embeddings
        || a.overlays != b.overlays
        || a.timelines != b.timelines
        || a.timeline_watermark != b.timeline_watermark
        || a.views != b.views
        || a.unbuilt_views != b.unbuilt_views
        || a.operations != b.operations
        || a.operation_steps != b.operation_steps
        || a.source_streams != b.source_streams
        || a.write_receipts != b.write_receipts
        || a.source_attachments != b.source_attachments
        || a.view_versions != b.view_versions
    {
        return Err(StoreError::other(format!(
            "storage parity mismatch: source={a:?} target={b:?}"
        )));
    }
    Ok(())
}

fn verify_tenant_dir(tdir: &Path) -> StoreResult<TenantStorageSummary> {
    if is_unified_dir(tdir) {
        let h_path = tdir.join(HORIZON_DB_NAME);
        let (db, check) = open_reader_db(&h_path)?;
        let overlay_file = read_storage_manifest(tdir)?
            .map(|m| m.overlay_file)
            .unwrap_or_default();
        let sum = summarize_and_verify_handles(
            tdir,
            LAYOUT_UNIFIED,
            &overlay_file,
            &db,
            Some(&db),
            Some(&db),
        )?;
        check()?;
        return Ok(sum);
    }

    let rec_path = tdir.join(RECORDS_DB_NAME);
    let (rec_db, rec_check) = open_reader_db(&rec_path)?;

    let ov_path = overlay_path(tdir);
    let ov_pair = if path_exists(&ov_path) {
        Some(open_reader_db(&ov_path)?)
    } else {
        None
    };

    let views_path = tdir.join(VIEWS_DB_NAME);
    let view_pair = if path_exists(&views_path) {
        Some(open_reader_db(&views_path)?)
    } else {
        None
    };

    let ov_base = ov_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(OVERLAY_DB_NAME);
    let sum = summarize_and_verify_handles(
        tdir,
        LAYOUT_SPLIT,
        ov_base,
        &rec_db,
        ov_pair.as_ref().map(|(c, _)| c),
        view_pair.as_ref().map(|(c, _)| c),
    )?;
    rec_check()?;
    if let Some((_, ck)) = &ov_pair {
        ck()?;
    }
    if let Some((_, ck)) = &view_pair {
        ck()?;
    }
    Ok(sum)
}

pub fn verify_storage(data_dir: impl AsRef<Path>) -> StoreResult<StorageReport> {
    let (dirs, abs_dir) = discover_tenant_dirs(data_dir.as_ref())?;
    let mut tenants = Vec::with_capacity(dirs.len());
    for tdir in dirs {
        let sum = verify_tenant_dir(&tdir).map_err(|e| match e {
            StoreError::ViewVersionMigrationConflict(_) | StoreError::Changed => e,
            other => StoreError::other(format!("verify {}: {other}", tdir.display())),
        })?;
        tenants.push(sum);
    }
    Ok(StorageReport {
        status: "ok".to_string(),
        action: "verify".to_string(),
        data_dir: abs_dir.display().to_string(),
        tenants,
        model_calls: 0,
    })
}

pub fn migrate_storage(data_dir: impl AsRef<Path>) -> StoreResult<StorageReport> {
    let (dirs, abs_dir) = discover_tenant_dirs(data_dir.as_ref())?;
    let mut tenants = Vec::with_capacity(dirs.len());

    for tdir in dirs {
        if is_unified_dir(&tdir) {
            let mut sum = verify_tenant_dir(&tdir).map_err(|e| {
                StoreError::other(format!("verify unified {}: {e}", tdir.display()))
            })?;
            sum.already_in_target = true;
            tenants.push(sum);
            continue;
        }

        let rec_path = tdir.join(RECORDS_DB_NAME);
        if !path_exists(&rec_path) {
            return Err(StoreError::other(format!(
                "migrate {}: {} does not exist",
                tdir.display(),
                RECORDS_DB_NAME
            )));
        }

        // Checkpoint any WAL sidecars on legacy 3-DB files before reading.
        for p in [
            rec_path.clone(),
            tdir.join(OVERLAY_DB_NAME),
            tdir.join(ALT_OVERLAY_DB_NAME),
            tdir.join(VIEWS_DB_NAME),
        ] {
            checkpoint_sqlite_file(&p)
                .map_err(|e| StoreError::other(format!("checkpoint {}: {e}", p.display())))?;
        }

        let before_sum = verify_tenant_dir(&tdir)
            .map_err(|e| StoreError::other(format!("pre-migrate verify {}: {e}", tdir.display())))?;

        let overlay_file = if path_exists(&tdir.join(ALT_OVERLAY_DB_NAME))
            && !path_exists(&tdir.join(OVERLAY_DB_NAME))
        {
            ALT_OVERLAY_DB_NAME
        } else {
            OVERLAY_DB_NAME
        };

        let tmp_path = tdir.join(format!("{HORIZON_DB_NAME}.migrating"));
        let mut dst_db = init_unified_file(&tmp_path)
            .map_err(|e| StoreError::other(format!("init {}: {e}", tmp_path.display())))?;

        let copy_res: StoreResult<()> = (|| {
            let tx = dst_db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            {
                let rec_db = open_migration_sqlite(&rec_path, true)?;
                copy_records_domain(&rec_db, &tx)?;
            }
            let primary_ov_path = tdir.join(overlay_file);
            if path_exists(&primary_ov_path) {
                let ov_db = open_migration_sqlite(&primary_ov_path, true)?;
                copy_overlay_domain(&ov_db, &tx, false)?;
            }
            let secondary_ov_file = if overlay_file == ALT_OVERLAY_DB_NAME {
                OVERLAY_DB_NAME
            } else {
                ALT_OVERLAY_DB_NAME
            };
            let secondary_ov_path = tdir.join(secondary_ov_file);
            if path_exists(&secondary_ov_path) {
                let ov_db2 = open_migration_sqlite(&secondary_ov_path, true)?;
                copy_overlay_domain(&ov_db2, &tx, true)?;
            }
            let views_path = tdir.join(VIEWS_DB_NAME);
            if path_exists(&views_path) {
                let v_db = open_migration_sqlite(&views_path, true)?;
                copy_views_aux_domain(&v_db, &tx)?;
            }
            tx.commit()?;
            Ok(())
        })();

        if let Err(copy_err) = copy_res {
            drop(dst_db);
            remove_sqlite_files(&tmp_path);
            return Err( match copy_err {
                StoreError::ViewVersionMigrationConflict(_) => copy_err,
                other => StoreError::other(format!("migrate {}: {other}", tdir.display())),
            });
        }

        let ck_res = dst_db.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
        drop(dst_db);
        if let Err(ck_err) = ck_res {
            remove_sqlite_files(&tmp_path);
            return Err(StoreError::other(format!(
                "checkpoint migrated {}: {ck_err}",
                tmp_path.display()
            )));
        }
        let _ = fs::remove_file(format!("{}-wal", tmp_path.display()));
        let _ = fs::remove_file(format!("{}-shm", tmp_path.display()));

        // Verify parity against before_sum prior to cutover.
        let tmp_sum = {
            let (verify_tmp_db, ck) = match open_reader_db(&tmp_path) {
                Ok(pair) => pair,
                Err(e) => {
                    remove_sqlite_files(&tmp_path);
                    return Err(e);
                }
            };
            let res = summarize_and_verify_handles(
                &tdir,
                LAYOUT_UNIFIED,
                overlay_file,
                &verify_tmp_db,
                Some(&verify_tmp_db),
                Some(&verify_tmp_db),
            );
            match res {
                Ok(s) => {
                    if let Err(e) = ck() {
                        remove_sqlite_files(&tmp_path);
                        return Err(e);
                    }
                    s
                }
                Err(e) => {
                    remove_sqlite_files(&tmp_path);
                    return Err(e);
                }
            }
        };

        let secondary_exists = path_exists(&tdir.join(OVERLAY_DB_NAME))
            && path_exists(&tdir.join(ALT_OVERLAY_DB_NAME));
        if !secondary_exists {
            if let Err(e) = assert_parity(&before_sum, &tmp_sum) {
                remove_sqlite_files(&tmp_path);
                return Err(e);
            }
        }

        let final_path = tdir.join(HORIZON_DB_NAME);
        remove_sqlite_files(&final_path);
        if let Err(e) = fs::rename(&tmp_path, &final_path) {
            remove_sqlite_files(&tmp_path);
            return Err(e.into());
        }
        let _ = fs::set_permissions(&final_path, fs::Permissions::from_mode(0o600));

        for legacy in [
            rec_path,
            tdir.join(OVERLAY_DB_NAME),
            tdir.join(ALT_OVERLAY_DB_NAME),
            tdir.join(VIEWS_DB_NAME),
        ] {
            archive_sqlite_file(&legacy, ".pre-horizon.bak")
                .map_err(|e| StoreError::other(format!("archive {}: {e}", legacy.display())))?;
        }

        write_storage_manifest(
            &tdir,
            StorageManifest {
                version: 1,
                schema_version: CURRENT_BUSINESS_SCHEMA_VERSION,
                layout: LAYOUT_UNIFIED.to_string(),
                overlay_file: overlay_file.to_string(),
                migrated_at: Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Nanos, true),
                rolled_back_at: String::new(),
            },
        )?;

        let after_sum = verify_tenant_dir(&tdir)?;
        tenants.push(after_sum);
    }

    Ok(StorageReport {
        status: "ok".to_string(),
        action: "migrate".to_string(),
        data_dir: abs_dir.display().to_string(),
        tenants,
        model_calls: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{open, open_overlay, open_tenant};
    use crate::sources_records::encode_record;
    use crate::timelines_ops::empty_timeline_state;
    use crate::types::{Event, GetRequest, PutRequest, RecordValue, SourceProgress, Thread};

    fn temp_test_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "hz-store-migrate-{label}-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn test_split_3db_migrate_verify_and_idempotent_rerun() {
        let root = temp_test_dir("split-e2e");
        let user_dir = root.join("users").join("tenant-alpha");
        fs::create_dir_all(&user_dir).unwrap();

        let expected_rev;
        let expected_rowid: i64;
        {
            // 1. Build a 3-DB split tenant (records.db + memory-index.db + memory-views.db).
            let st = open(&user_dir, false).expect("open split records.db");
            let mut doc = RecordValue {
                id: "doc-1".to_string(),
                kind: "memory-document".to_string(),
                title: "Doc 1".to_string(),
                content: "SQLite WAL unified migration test.".to_string(),
                scope: "global".to_string(),
                state: "archived".to_string(),
                signals: 1,
                version: 1,
                created_at: "2026-10-19T00:00:00Z".to_string(),
                updated_at: "2026-10-19T00:00:00Z".to_string(),
                ..Default::default()
            };
            doc.data
                .insert("sourceId".to_string(), JsonValue::String("src-1".to_string()));
            doc.data.insert(
                "source".to_string(),
                JsonValue::String("file://doc-1".to_string()),
            );

            let mut chunk = doc.clone();
            chunk.id = "chunk-1".to_string();
            chunk.kind = "memory-record".to_string();
            chunk.state = "active".to_string();
            chunk
                .data
                .insert("documentID".to_string(), JsonValue::String("doc-1".to_string()));
            chunk
                .data
                .insert("start".to_string(), JsonValue::Number(0.into()));
            chunk.data.insert(
                "end".to_string(),
                JsonValue::Number((chunk.content.len() as u64).into()),
            );

            st.put(PutRequest {
                upsert: vec![
                    encode_record(&doc, ""),
                    encode_record(&chunk, &chunk.content),
                ],
                ..Default::default()
            })
            .expect("put initial records");

            // Replace chunk-1 once so replaced_records == 1 and rowid advances!
            chunk.version = 2;
            chunk.content = "SQLite WAL unified migration test (v2).".to_string();
            expected_rev = st
                .put(PutRequest {
                    upsert: vec![encode_record(&chunk, &chunk.content)],
                    ..Default::default()
                })
                .expect("put replacement");

            // Seed lexical_documents, derived_metadata, embeddings, streams, receipts, attachments.
            {
                let conn = st.write_db().lock();
                expected_rowid = conn
                    .query_row(
                        "SELECT rowid FROM record_versions WHERE id='chunk-1' AND rev_to IS NULL",
                        [],
                        |r| r.get(0),
                    )
                    .unwrap();
                conn.execute(
                    "INSERT INTO lexical_documents(version_id, tokens, token_count) VALUES(?1, 'sqlite wal unified', 3)",
                    params![expected_rowid],
                )
                .unwrap();
                conn.execute(
                    "INSERT INTO derived_metadata(source, id, version, meta) VALUES('nlp', 'chunk-1', ?1, '{}')",
                    params![expected_rowid],
                )
                .unwrap();
                conn.execute(
                    "INSERT INTO embeddings(text_hash, model, prefix, vector) VALUES('h1', 'm1', 'doc:', X'01020304')",
                    [],
                )
                .unwrap();
                conn.execute(
                    "INSERT INTO source_streams(source_id, stream_id, committed_bytes, prefix_digest, next_seq, latest_version, updated_at)
                     VALUES('src-1', 'main', 42, 'abc', 1, 'v1', '2026-10-19T00:00:00Z')",
                    [],
                )
                .unwrap();
                conn.execute(
                    "INSERT INTO write_receipts(receipt_id, op_id, action, source_id, request_digest, revision, response_json, created_at)
                     VALUES('rcpt-1', 'op-w1', 'put', 'src-1', 'dig-1', ?1, '{}', '2026-10-19T00:00:00Z')",
                    params![expected_rev],
                )
                .unwrap();
                conn.execute(
                    "INSERT INTO source_attachments(attachment_id, target_source_id, origin_source_id, record_id, record_version, record_hash, mandatory, supersedes_id, revoked_at, created_at)
                     VALUES('att-1', 'src-1', 'src-origin', 'chunk-1', ?1, 'hash1', 1, '', '', '2026-10-19T00:00:00Z')",
                    params![expected_rowid],
                )
                .unwrap();
            }

            // 2. Seed memory-index.db (overlays + timelines).
            let ov = open_overlay(user_dir.join(OVERLAY_DB_NAME), false).unwrap();
            {
                let ov_conn = ov.writer_db().lock();
                let ov_payload = r#"{"revision":"","processed":{},"items":[],"truncated":false}"#;
                let ov_tok = make_reference("index", ov_payload).hash;
                ov_conn
                    .execute(
                        "INSERT INTO overlays(scope, token, payload) VALUES('global', ?1, ?2)",
                        params![ov_tok, ov_payload],
                    )
                    .unwrap();
            }
            let mut tl = empty_timeline_state();
            tl.watermark = 17;
            tl.memory.threads.push(Thread {
                origin_record: "chunk-1".to_string(),
                id: "T1".to_string(),
                title: "Migration Thread".to_string(),
            });
            tl.memory.events.push(Event {
                event_id: String::new(),
                thread: "T1".to_string(),
                date: "2026-10-19".to_string(),
                text: "Tested offline migration".to_string(),
                records: vec!["chunk-1".to_string()],
                entities: Vec::new(),
            });
            tl.source_processed.insert(
                "doc-1".to_string(),
                SourceProgress {
                    version: 1,
                    source_id: "src-1".to_string(),
                    ..Default::default()
                },
            );
            ov.save_timelines(Scope::default(), "", tl).unwrap();
            ov.close().unwrap();

            // 3. Seed memory-views.db (built view + unbuilt view + operations + ops_steps + view_versions + extractions + backfills).
            let (aux_db, _) = st.aux_db(true).unwrap().expect("create memory-views.db");
            {
                let vconn = aux_db.lock();
                let built_payload = r#"{"spec":{"id":"v-built","task":"check"},"serial":1,"expanded":[],"resume":{},"search":{"items":[]}}"#;
                let built_tok = make_reference("view", built_payload).hash;
                vconn
                    .execute(
                        "INSERT INTO views(id, scope, token, payload) VALUES('v-built', 'sc1', ?1, ?2)",
                        params![built_tok, built_payload],
                    )
                    .unwrap();

                let unbuilt_payload = r#"{"spec":{"id":"v-unbuilt","task":"draft"},"serial":0,"expanded":[],"resume":{}}"#;
                let unbuilt_tok = make_reference("view", unbuilt_payload).hash;
                vconn
                    .execute(
                        "INSERT INTO views(id, scope, token, payload) VALUES('v-unbuilt', 'sc1', ?1, ?2)",
                        params![unbuilt_tok, unbuilt_payload],
                    )
                    .unwrap();

                vconn
                    .execute(
                        "INSERT INTO operations(op_id, target_kind, target_id, request_digest, state, result_version, write_receipt_id, result_json, settled_watermarks_json, error, created_at, updated_at)
                         VALUES('op-1', 'view_build', 'v-built', 'req-1', 'succeeded', 'search:123', '', '{}', '{\"raw\":\"1\"}', '', '2026-10-19T00:00:00Z', '2026-10-19T00:00:01Z')",
                        [],
                    )
                    .unwrap();
                vconn
                    .execute(
                        "INSERT INTO ops_steps(op_id, step_index, step_kind, state, reserved_cost, settled_cost, currency, budget_hold_id, watermark, provider_kind, call_type, updated_at)
                         VALUES('op-1', 0, 'plan', 'succeeded', 0.01, 0.005, 'USD', 'hold-1', 'wm-1', 'openai', 'chat', '2026-10-19T00:00:01Z')",
                        [],
                    )
                    .unwrap();
                vconn
                    .execute(
                        "INSERT INTO view_versions(view_id, scope, generation, result_version, raw_revision, spec_version, spec_json, snapshot_json, dependency_manifest_json, retained, published_op_id, created_at)
                         VALUES('v-built', 'sc1', 1, 'search:123', ?1, 1, '{\"id\":\"v-built\"}', '{\"items\":[]}', '{\"rawRevision\":\"\"}', 0, 'op-1', '2026-10-19T00:00:01Z')",
                        params![expected_rev],
                    )
                    .unwrap();
                vconn
                    .execute(
                        "INSERT INTO horizon_extractions(cache_key, source_id, model_sig, records_json, payload_json, created_at)
                         VALUES('ck-1', 'src-1', 'sig-1', '[]', '{}', '2026-10-19T00:00:00Z')",
                        [],
                    )
                    .unwrap();
                vconn
                    .execute(
                        "INSERT INTO horizon_extraction_spans(record_id, cache_key, ordinal, total)
                         VALUES('chunk-1', 'ck-1', 0, 1)",
                        [],
                    )
                    .unwrap();
                let def_sk = scope_key(Scope::default());
                vconn
                    .execute(
                        "INSERT INTO horizon_link_backfills(scope_key, extraction_key, backfill_id, scope_json, source_id, records_json, batch_memory_json, status, reason, created_at, verified_at)
                         VALUES(?1, 'ck-1', 'bf-1', '', 'src-1', '[]', '{}', 'pending', 'jev', '2026-10-19T00:00:00Z', '')",
                        params![def_sk],
                    )
                    .unwrap();
            }
            st.close().unwrap();
        }

        // Runtime open_tenant must reject unmigrated split directory.
        let err = open_tenant(&user_dir, false).err().expect("must reject split");
        assert!(err.is_legacy_split_store());

        // Pre-migration verify_storage checks all split tables & digests.
        let pre_rep = verify_storage(&root).expect("pre verify_storage");
        assert_eq!(pre_rep.status, "ok");
        assert_eq!(pre_rep.action, "verify");
        assert_eq!(pre_rep.model_calls, 0);
        assert_eq!(pre_rep.tenants.len(), 1);
        let pre_t = &pre_rep.tenants[0];
        assert_eq!(pre_t.layout, LAYOUT_SPLIT);
        assert_eq!(pre_t.revision, expected_rev);
        assert_eq!(pre_t.record_versions, 3);
        assert_eq!(pre_t.replaced_records, 1);
        assert_eq!(pre_t.lexical_documents, 1);
        assert_eq!(pre_t.derived_metadata, 1);
        assert_eq!(pre_t.embeddings, 1);
        assert_eq!(pre_t.overlays, 1);
        assert_eq!(pre_t.timelines, 1);
        assert_eq!(pre_t.timeline_watermark, 17);
        assert_eq!(pre_t.views, 2);
        assert_eq!(pre_t.unbuilt_views, 1);
        assert_eq!(pre_t.operations, 1);
        assert_eq!(pre_t.operation_steps, 1);
        assert_eq!(pre_t.source_streams, 1);
        assert_eq!(pre_t.write_receipts, 1);
        assert_eq!(pre_t.source_attachments, 1);
        assert_eq!(pre_t.view_versions, 1);
        assert!(!pre_t.already_in_target);

        // Migrate 3-DB -> unified horizon.db.
        let mig_rep = migrate_storage(&root).expect("migrate_storage");
        assert_eq!(mig_rep.status, "ok");
        assert_eq!(mig_rep.action, "migrate");
        assert_eq!(mig_rep.model_calls, 0);
        assert_eq!(mig_rep.tenants.len(), 1);
        let mig_t = &mig_rep.tenants[0];
        assert_eq!(mig_t.layout, LAYOUT_UNIFIED);
        assert_eq!(mig_t.schema_version, CURRENT_BUSINESS_SCHEMA_VERSION);
        assert!(!mig_t.already_in_target);
        assert_parity(pre_t, mig_t).expect("100% pre/post parity");

        // Post-migration verify_storage succeeds on unified horizon.db.
        let post_rep = verify_storage(&root).expect("post verify_storage");
        assert_eq!(post_rep.tenants.len(), 1);
        assert_eq!(post_rep.tenants[0].layout, LAYOUT_UNIFIED);

        // open_tenant now succeeds, rowid & FTS5 & projected hz_* tables are intact!
        let unified_st = open_tenant(&user_dir, false).expect("open_tenant after migrate");
        let snap = unified_st.get(GetRequest::default()).unwrap();
        assert_eq!(snap.revision, expected_rev);
        {
            let conn = unified_st.write_db().lock();
            let got_rowid: i64 = conn
                .query_row(
                    "SELECT rowid FROM record_versions WHERE id='chunk-1' AND rev_to IS NULL",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(got_rowid, expected_rowid);

            let fts_hits: i64 = conn
                .query_row(
                    "SELECT count(*) FROM lexical_fts WHERE lexical_fts MATCH 'sqlite'",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(fts_hits, 1);

            let hz_ev_cnt: i64 = conn
                .query_row(
                    "SELECT count(*) FROM hz_evidence e JOIN hz_chunks c ON e.chunk_id=c.chunk_id JOIN hz_records r ON r.record_id=c.record_id WHERE e.target_kind='thread' AND c.chunk_id='chunk-1' AND r.consolidated=1",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(hz_ev_cnt, 1);

            let span_cnt: i64 = conn
                .query_row("SELECT count(*) FROM horizon_extraction_spans", [], |r| r.get(0))
                .unwrap();
            assert_eq!(span_cnt, 1);

            let bf_json: String = conn
                .query_row(
                    "SELECT scope_json FROM horizon_link_backfills WHERE extraction_key='ck-1'",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(bf_json, "{}");
        }
        unified_st.close().unwrap();

        // Idempotent second migrate_storage reports already_in_target: true.
        let second_rep = migrate_storage(&root).expect("idempotent second migrate_storage");
        assert_eq!(second_rep.tenants.len(), 1);
        assert!(second_rep.tenants[0].already_in_target);
        assert_eq!(second_rep.tenants[0].layout, LAYOUT_UNIFIED);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_verify_detects_digest_tampering_and_migrate_aborts_on_dup_view_generation() {
        let root = temp_test_dir("tamper-and-conflict");
        let t_conflict = root.join("users").join("t1-conflict");
        fs::create_dir_all(&t_conflict).unwrap();

        {
            let st = open(&t_conflict, false).unwrap();
            let val = RecordValue {
                id: "n1".to_string(),
                kind: "note".to_string(),
                title: "N1".to_string(),
                content: "hello".to_string(),
                scope: "global".to_string(),
                state: "active".to_string(),
                signals: 1,
                version: 1,
                created_at: "2026-10-19T00:00:00Z".to_string(),
                updated_at: "2026-10-19T00:00:00Z".to_string(),
                ..Default::default()
            };
            st.put(PutRequest {
                upsert: vec![encode_record(&val, "hello")],
                ..Default::default()
            })
            .unwrap();

            // Create memory-agent.db (alt overlay) to test alt overlay discovery.
            let ov = open_overlay(t_conflict.join(ALT_OVERLAY_DB_NAME), false).unwrap();
            ov.save_timelines(Scope::default(), "", empty_timeline_state())
                .unwrap();
            ov.close().unwrap();

            // Downgrade memory-views.db view_versions to legacy v2 PK with duplicate generation=1.
            let (aux_db, _) = st.aux_db(true).unwrap().unwrap();
            {
                let vconn = aux_db.lock();
                vconn
                    .execute_batch(
                        "DROP TABLE IF EXISTS view_versions;
                         CREATE TABLE view_versions(
                             view_id TEXT NOT NULL, scope TEXT NOT NULL, result_version TEXT NOT NULL,
                             generation INTEGER NOT NULL, spec_version INTEGER NOT NULL DEFAULT 1,
                             spec_json TEXT NOT NULL, snapshot_json TEXT NOT NULL, dependency_manifest_json TEXT NOT NULL,
                             retained INTEGER NOT NULL DEFAULT 0, published_op_id TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL,
                             PRIMARY KEY(view_id, scope, result_version)
                         );
                         INSERT INTO view_versions VALUES('v-dup','sc','ver-a',1,1,'{}','{}','{\"rawRevision\":\"r1\"}',0,'op1','2026-10-19T00:00:00Z');
                         INSERT INTO view_versions VALUES('v-dup','sc','ver-b',1,1,'{}','{}','{\"rawRevision\":\"r2\"}',0,'op2','2026-10-19T00:00:01Z');",
                    )
                    .unwrap();
            }
            st.close().unwrap();
        }

        // Verify passes on split layout and discovers memory-agent.db.
        let v_rep = verify_storage(&root).expect("verify before conflict");
        assert_eq!(v_rep.tenants[0].overlay_file, ALT_OVERLAY_DB_NAME);
        assert_eq!(v_rep.tenants[0].view_versions, 2);

        // Migrate must abort with ViewVersionMigrationConflict and clean up staging file.
        let mig_err = migrate_storage(&root).unwrap_err();
        assert!(mig_err.is_view_version_migration_conflict());
        assert!(!path_exists(&t_conflict.join(HORIZON_DB_NAME)));
        assert!(!path_exists(
            &t_conflict.join(format!("{HORIZON_DB_NAME}.migrating"))
        ));
        assert!(path_exists(&t_conflict.join(RECORDS_DB_NAME)));

        // Tampering with meta digest must fail verify_storage.
        {
            let conn = open_migration_sqlite(&t_conflict.join(RECORDS_DB_NAME), false).unwrap();
            conn.execute(
                "UPDATE meta SET value = 'deadbeef' WHERE key = 'digest'",
                [],
            )
            .unwrap();
        }
        assert!(verify_storage(&root).is_err());

        let _ = fs::remove_dir_all(&root);
    }
}
