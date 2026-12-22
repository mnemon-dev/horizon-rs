use crate::error::{ViewError, ViewResult};
use crate::search::{inspect_snapshot_status_for_store, view_handle};
use crate::types::{
    DeleteViewRequest, ListViewsRequest, RegisterViewRequest, RegisteredView, ViewList,
    ViewPosition, ViewSearchSnapshot, ViewSpec, ViewVersionsResponse, PRESET_HORIZON_V1,
};
use horizon_store::{
    decode_json_lenient, go_json_marshal, insert_write_receipt_tx, make_reference,
    null_as_default, open_reader_db, scope_key, ConnPool, DbGuard, DbSlot, GetRequest,
    OperationSummary, PooledConn, Scope, Store, ViewVersionRecord, WriteReceiptSpec,
    TARGET_VIEW_BUILD, VIEWS_DB_NAME,
};
use rusqlite::{params, Connection, OpenFlags, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

pub(crate) const MAX_SEARCH_VIEW_STATE_BYTES: usize = 32 << 20;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ViewState {
    #[serde(rename = "spec", default)]
    pub spec: ViewSpec,
    #[serde(
        rename = "specVersion",
        default,
        skip_serializing_if = "crate::types::is_zero_i64"
    )]
    pub spec_version: i64,
    #[serde(rename = "serial", default)]
    pub serial: i64,
    #[serde(rename = "seen", default, skip_serializing_if = "String::is_empty")]
    pub seen: String,
    #[serde(rename = "expanded", default, deserialize_with = "null_as_default")]
    pub expanded: Vec<String>,
    #[serde(rename = "resume", default)]
    pub resume: ViewPosition,
    #[serde(rename = "search", default, skip_serializing_if = "Option::is_none")]
    pub search: Option<ViewSearchSnapshot>,
}

impl ViewState {
    pub(crate) fn registered(&self, token: &str) -> RegisteredView {
        let mut rv = RegisteredView {
            spec: self.spec.clone(),
            version: String::new(),
            revision: token.to_string(),
            expanded: self.expanded.clone(),
            resume: self.resume.clone(),
            generation: self.serial,
            spec_version: self.spec_version.max(1),
            unbuilt: self.search.is_none(),
            no_evidence: false,
            ..Default::default()
        };
        if let Some(s) = &self.search {
            rv.no_evidence = s.no_evidence;
            if !s.delivery_policy_version.is_empty() {
                rv.version = view_handle("search", &s.items);
            }
        }
        rv
    }
}

pub(crate) fn view_state_limit(s: &ViewState) -> usize {
    if s.spec.source == "search" {
        MAX_SEARCH_VIEW_STATE_BYTES
    } else {
        65_536
    }
}

pub(crate) enum ViewReadConn<'a> {
    Pooled(PooledConn),
    Locked(DbGuard<'a>),
}

impl std::ops::Deref for ViewReadConn<'_> {
    type Target = Connection;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Pooled(p) => p,
            Self::Locked(g) => g,
        }
    }
}

pub(crate) struct CachedDecodedView {
    pub token: String,
    pub raw: Box<[u8]>,
    pub state: Arc<ViewState>,
    pub items_version: String,
}

#[derive(Clone)]
pub struct ViewStore {
    pub(crate) db: Arc<DbSlot>,
    pub(crate) readers: Option<Arc<ConnPool>>,
    pub(crate) raw: Store,
    pub(crate) directory: PathBuf,
    pub(crate) readonly: bool,
    pub(crate) borrowed: bool,
    pub(crate) cache: Arc<std::sync::Mutex<HashMap<String, CachedDecodedView>>>,
}

pub fn valid_scope_fields(scope: &Scope) -> bool {
    if scope.source_ids.len() > 4096 {
        return false;
    }
    if !scope
        .source_ids
        .iter()
        .all(|id| horizon_store::valid_source_id(id))
    {
        return false;
    }
    if let Some(ws) = &scope.workspace_id {
        if ws.is_empty() || ws.len() > 1024 {
            return false;
        }
    }
    if let Some(sess) = &scope.session_id {
        if sess.is_empty() || sess.len() > 512 {
            return false;
        }
    }
    true
}

pub fn normalize_new_view_spec(spec: &mut ViewSpec) -> ViewResult<()> {
    if !valid_scope_fields(&spec.scope) {
        return Err(ViewError::Invalid);
    }
    spec.task = spec.task.trim().to_string();
    if !horizon_safety::view_string(&spec.id, 128)
        || !horizon_safety::view_string(&spec.task, 16_384)
    {
        return Err(ViewError::Invalid);
    }
    if !spec.preset.is_empty() && spec.preset != PRESET_HORIZON_V1 {
        return Err(ViewError::Invalid);
    }
    if spec.source.is_empty() {
        spec.source = "search".to_string();
    }
    if spec.source != "search" || spec.top_k > 1_000_000 || spec.max_candidates > 2_000 {
        return Err(ViewError::Invalid);
    }
    if spec.preset == PRESET_HORIZON_V1 {
        if spec.max_items == 0 {
            spec.max_items = 12;
        }
        if spec.max_characters == 0 {
            spec.max_characters = 2_400;
        }
        if spec.max_candidates == 0 {
            spec.max_candidates = 32;
        }
    } else {
        if spec.max_items == 0 {
            spec.max_items = 6;
        }
        if spec.max_characters == 0 {
            spec.max_characters = 1_200;
        }
    }
    if !(1..=500).contains(&spec.max_items) || !(64..=1_000_000).contains(&spec.max_characters) {
        return Err(ViewError::Invalid);
    }
    Ok(())
}

pub(crate) fn decode_stored_view(id: &str, token: &str, payload: &str) -> ViewResult<ViewState> {
    if payload.len() > MAX_SEARCH_VIEW_STATE_BYTES || make_reference("view", payload).hash != token
    {
        return Err(ViewError::Other(
            "View state digest or size is invalid".to_string(),
        ));
    }
    let mut s: ViewState = decode_json_lenient(payload)?;
    if s.serial < 0
        || s.expanded.len() > 1024
        || s.spec.id != id
        || normalize_new_view_spec(&mut s.spec).is_err()
    {
        return Err(ViewError::Other("invalid stored View state".to_string()));
    }
    if payload.len() > view_state_limit(&s) {
        return Err(ViewError::Other(
            "invalid stored View snapshot".to_string(),
        ));
    }
    Ok(s)
}

pub(crate) fn check_caller_scope_auth(
    saved_scope: &Scope,
    caller_scope: &Scope,
    require_match: bool,
) -> ViewResult<()> {
    match (&saved_scope.workspace_id, &caller_scope.workspace_id) {
        (Some(saved_ws), Some(caller_ws)) if saved_ws == caller_ws => {}
        (Some(_), _) => {
            return Err(ViewError::stale(
                "unauthorized",
                "Caller lacks workspace authorization for View",
            ));
        }
        (None, Some(_)) => {
            return Err(ViewError::stale(
                "unauthorized",
                "Caller workspace scope does not match View",
            ));
        }
        (None, None) => {}
    }

    match (&saved_scope.session_id, &caller_scope.session_id) {
        (Some(saved_sess), Some(caller_sess)) if saved_sess == caller_sess => {}
        (Some(_), _) => {
            return Err(ViewError::stale(
                "unauthorized",
                "Caller lacks session authorization for View",
            ));
        }
        (None, Some(_)) => {
            return Err(ViewError::stale(
                "unauthorized",
                "Caller session scope does not match View",
            ));
        }
        (None, None) => {}
    }

    if require_match
        && !caller_scope.source_ids.is_empty()
        && scope_key(saved_scope.clone()) != scope_key(caller_scope.clone())
    {
        return Err(ViewError::stale(
            "unauthorized",
            "Caller scope does not match View scope",
        ));
    }
    Ok(())
}

pub fn open_views(
    raw: &Store,
    directory: impl AsRef<Path>,
    readonly: bool,
) -> ViewResult<ViewStore> {
    let dir = directory.as_ref();
    if !dir.is_absolute() {
        return Err(ViewError::Invalid);
    }
    let ro = readonly || raw.read_only();
    if raw.is_unified() || !ro {
        let Some((wdb, rdb)) = raw.aux_db(!ro)? else {
            return Err(ViewError::NotFound);
        };
        return Ok(ViewStore {
            db: wdb,
            readers: rdb,
            raw: raw.clone(),
            directory: dir.to_path_buf(),
            readonly: ro,
            borrowed: true,
            cache: Arc::new(std::sync::Mutex::new(HashMap::new())),
        });
    }
    let path = dir.join(VIEWS_DB_NAME);
    let conn = if raw.is_quiescent_reader() {
        let (c, _) = open_reader_db(&path)?;
        c
    } else {
        let c = Connection::open_with_flags(
            &path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        c.busy_timeout(Duration::from_millis(10_000))?;
        let _: i64 = c.query_row("SELECT count(*) FROM sqlite_schema", [], |r| r.get(0))?;
        c
    };
    Ok(ViewStore {
        db: Arc::new(DbSlot::new(conn)),
        readers: None,
        raw: raw.clone(),
        directory: dir.to_path_buf(),
        readonly: true,
        borrowed: false,
        cache: Arc::new(std::sync::Mutex::new(HashMap::new())),
    })
}

fn parse_settled_watermarks(wm_json: &str) -> BTreeMap<String, String> {
    if wm_json.is_empty() || wm_json == "{}" {
        return BTreeMap::new();
    }
    serde_json::from_str::<BTreeMap<String, String>>(wm_json).unwrap_or_default()
}

fn scan_view_version_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<ViewVersionRecord> {
    let ret: i64 = row.get(9)?;
    Ok(ViewVersionRecord {
        view_id: row.get(0)?,
        scope_key: row.get(1)?,
        generation: row.get(2)?,
        result_version: row.get(3)?,
        raw_revision: row.get(4)?,
        spec_version: row.get(5)?,
        spec_json: row.get(6)?,
        snapshot_json: row.get(7)?,
        dependency_manifest: row.get(8)?,
        retained: ret != 0,
        published_op_id: row.get(10)?,
        created_at: row.get(11)?,
    })
}

impl ViewStore {
    pub fn close(&self) -> ViewResult<()> {
        if self.borrowed {
            return Ok(());
        }
        if let Some(r) = &self.readers {
            r.close();
        }
        self.db.close();
        Ok(())
    }

    pub(crate) fn read_conn(&self) -> ViewResult<ViewReadConn<'_>> {
        if let Some(pool) = &self.readers {
            return Ok(ViewReadConn::Pooled(pool.acquire()?));
        }
        Ok(ViewReadConn::Locked(self.db.lock_conn()?))
    }

    pub(crate) fn load_raw_arc(&self, id: &str) -> ViewResult<(Arc<ViewState>, String, String)> {
        let lookup = {
            let conn = self.read_conn()?;
            let mut stmt =
                conn.prepare_cached("SELECT token, payload FROM views WHERE id=?1")?;
            let res = stmt
                .query_row(params![id], |r| {
                    let tok_ref = r.get_ref(0)?.as_str()?;
                    let raw_bytes = match r.get_ref(1)? {
                        rusqlite::types::ValueRef::Text(b) | rusqlite::types::ValueRef::Blob(b) => b,
                        other => {
                            return Err(rusqlite::Error::FromSqlConversionFailure(
                                1,
                                other.data_type(),
                                Box::new(std::io::Error::new(
                                    std::io::ErrorKind::InvalidData,
                                    "views payload must be text or blob",
                                )),
                            ))
                        }
                    };
                    if let Ok(guard) = self.cache.lock() {
                        if let Some(hit) = guard.get(id) {
                            if hit.token == tok_ref && hit.raw.as_ref() == raw_bytes {
                                return Ok((
                                    Some((
                                        Arc::clone(&hit.state),
                                        hit.token.clone(),
                                        hit.items_version.clone(),
                                    )),
                                    None,
                                ));
                            }
                        }
                    }
                    let raw_str = std::str::from_utf8(raw_bytes).map_err(|e| {
                        rusqlite::Error::FromSqlConversionFailure(
                            1,
                            rusqlite::types::Type::Text,
                            Box::new(e),
                        )
                    })?;
                    Ok((None, Some((tok_ref.to_string(), raw_str.to_string()))))
                })
                .optional()?;
            res
        };
        let Some((hit_opt, miss_opt)) = lookup else {
            if let Ok(mut guard) = self.cache.lock() {
                guard.remove(id);
            }
            return Err(ViewError::NotFound);
        };
        if let Some(hit) = hit_opt {
            return Ok(hit);
        }
        let (token, payload) = miss_opt.expect("miss tuple present");
        let state = decode_stored_view(id, &token, &payload)?;
        let items_version = state
            .search
            .as_ref()
            .map(|sr| view_handle("search", &sr.items))
            .unwrap_or_default();
        let arc_state = Arc::new(state);
        if let Ok(mut guard) = self.cache.lock() {
            guard.insert(
                id.to_string(),
                CachedDecodedView {
                    token: token.clone(),
                    raw: payload.into_bytes().into_boxed_slice(),
                    state: Arc::clone(&arc_state),
                    items_version: items_version.clone(),
                },
            );
        }
        Ok((arc_state, token, items_version))
    }

    pub(crate) fn load_arc(
        &self,
        id: &str,
        scope: &Scope,
    ) -> ViewResult<(Arc<ViewState>, String, String)> {
        let (state, token, items_version) = self.load_raw_arc(id)?;
        check_caller_scope_auth(&state.spec.scope, scope, true)?;
        Ok((state, token, items_version))
    }

    pub(crate) fn load_raw(&self, id: &str) -> ViewResult<(ViewState, String)> {
        let (arc_state, token, _) = self.load_raw_arc(id)?;
        let owned = Arc::try_unwrap(arc_state).unwrap_or_else(|a| (*a).clone());
        Ok((owned, token))
    }

    pub(crate) fn load(&self, id: &str, scope: &Scope) -> ViewResult<(ViewState, String)> {
        let (arc_state, token, _) = self.load_arc(id, scope)?;
        let owned = Arc::try_unwrap(arc_state).unwrap_or_else(|a| (*a).clone());
        Ok((owned, token))
    }

    pub fn lookup_spec(&self, id: &str) -> ViewResult<Option<(ViewSpec, String)>> {
        if !horizon_safety::view_string(id, 128) {
            return Err(ViewError::Invalid);
        }
        match self.load_raw_arc(id) {
            Ok((state, token, _)) => Ok(Some((state.spec.clone(), token))),
            Err(ViewError::NotFound) => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn save(&self, s: &ViewState, previous: &str) -> ViewResult<String> {
        if self.readonly {
            return Err(ViewError::ReadOnly);
        }
        let payload = go_json_marshal(s)?;
        if payload.len() > view_state_limit(s) {
            return Err(ViewError::Invalid);
        }
        let token = make_reference("view", &payload).hash;
        let sk = scope_key(s.spec.scope.clone());
        let conn = self.db.lock_conn()?;
        let n = if previous.is_empty() {
            conn.prepare_cached(
                "INSERT OR IGNORE INTO views(id,scope,token,payload) VALUES(?1,?2,?3,?4)",
            )?
            .execute(params![s.spec.id, sk, token, payload])?
        } else {
            conn.prepare_cached(
                "UPDATE views SET scope=?1,token=?2,payload=?3 WHERE id=?4 AND token=?5",
            )?
            .execute(params![sk, token, payload, s.spec.id, previous])?
        };
        if n != 1 {
            return Err(ViewError::Conflict);
        }
        Ok(token)
    }

    fn save_definition_with_receipt(
        &self,
        s: &ViewState,
        previous: &str,
        receipt: Option<&mut WriteReceiptSpec>,
    ) -> ViewResult<RegisteredView> {
        let Some(receipt) = receipt else {
            let new_token = self.save(s, previous)?;
            return Ok(s.registered(&new_token));
        };
        let trimmed_op = receipt.op_id.trim().to_string();
        if trimmed_op.is_empty() {
            let new_token = self.save(s, previous)?;
            return Ok(s.registered(&new_token));
        }
        if self.readonly {
            return Err(ViewError::ReadOnly);
        }
        let payload = go_json_marshal(s)?;
        if payload.len() > view_state_limit(s) {
            return Err(ViewError::Invalid);
        }
        let token = make_reference("view", &payload).hash;
        let mut rv = s.registered(&token);
        rv.op_id = trimmed_op.clone();
        let sk = scope_key(s.spec.scope.clone());

        if self.raw.is_unified() {
            let mut conn = self.db.lock_conn()?;
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            let n = if previous.is_empty() {
                tx.prepare_cached(
                    "INSERT OR IGNORE INTO views(id,scope,token,payload) VALUES(?1,?2,?3,?4)",
                )?
                .execute(params![s.spec.id, sk, token, payload])?
            } else {
                tx.prepare_cached(
                    "UPDATE views SET scope=?1,token=?2,payload=?3 WHERE id=?4 AND token=?5",
                )?
                .execute(params![sk, token, payload, s.spec.id, previous])?
            };
            if n != 1 {
                return Err(ViewError::Conflict);
            }
            let rv_json_copy = rv.clone();
            let mut spec = receipt.clone();
            spec.source_id = s.spec.id.clone();
            spec.build_response = Some(Arc::new(move |_, _| {
                go_json_marshal(&rv_json_copy).unwrap_or_default()
            }));
            let (rec, replayed) = insert_write_receipt_tx(&tx, &spec, &token)?;
            if replayed {
                drop(tx);
                receipt.committed = rec.clone();
                receipt.replayed = true;
                if let Ok(prev_rv) = decode_json_lenient::<RegisteredView>(&rec.response_json) {
                    if !prev_rv.spec.id.is_empty() {
                        return Ok(prev_rv);
                    }
                }
                return Ok(rv);
            }
            tx.commit()?;
            receipt.committed = rec;
            return Ok(rv);
        }

        let new_token = self.save(s, previous)?;
        let mut rv = s.registered(&new_token);
        rv.op_id = trimmed_op;
        let rv_json_copy = rv.clone();
        let mut spec = receipt.clone();
        spec.source_id = s.spec.id.clone();
        spec.build_response = Some(Arc::new(move |_, _| {
            go_json_marshal(&rv_json_copy).unwrap_or_default()
        }));
        let (rec, replayed) = self.raw.commit_unchanged_write_receipt(&spec, &new_token)?;
        receipt.committed = rec.clone();
        receipt.replayed = replayed;
        if replayed {
            if let Ok(prev_rv) = decode_json_lenient::<RegisteredView>(&rec.response_json) {
                if !prev_rv.spec.id.is_empty() {
                    return Ok(prev_rv);
                }
            }
        }
        Ok(rv)
    }

    pub fn list(&self, req: ListViewsRequest) -> ViewResult<ViewList> {
        let mut out = ViewList::default();
        let limit = if req.limit == 0 { 50 } else { req.limit };
        if !(1..=100).contains(&limit)
            || req.after.len() > 128
            || !valid_scope_fields(&req.scope)
            || (req.all_scopes
                && (req.scope.workspace_id.is_some() || req.scope.session_id.is_some()))
        {
            return Err(ViewError::Invalid);
        }

        let filter_by_context_scope = !req.all_scopes
            && req.scope.source_ids.is_empty()
            && (req.scope.workspace_id.is_some() || req.scope.session_id.is_some());

        let mut loaded: Vec<(ViewState, String)> = Vec::new();
        {
            let conn = self.read_conn()?;
            if filter_by_context_scope {
                let mut stmt = conn.prepare_cached(
                    "SELECT id, token, payload FROM views WHERE id>?1 ORDER BY id",
                )?;
                let mut rows = stmt.query(params![req.after])?;
                while let Some(row) = rows.next()? {
                    let id: String = row.get(0)?;
                    let token: String = row.get(1)?;
                    let payload: String = row.get(2)?;
                    let s = decode_stored_view(&id, &token, &payload)?;
                    if check_caller_scope_auth(&s.spec.scope, &req.scope, false).is_err() {
                        continue;
                    }
                    loaded.push((s, token));
                    if loaded.len() == limit + 1 {
                        break;
                    }
                }
            } else if req.all_scopes {
                let mut stmt = conn.prepare_cached(
                    "SELECT id, token, payload FROM views WHERE id>?1 ORDER BY id LIMIT ?2",
                )?;
                let mut rows = stmt.query(params![req.after, (limit + 1) as i64])?;
                while let Some(row) = rows.next()? {
                    let id: String = row.get(0)?;
                    let token: String = row.get(1)?;
                    let payload: String = row.get(2)?;
                    let s = decode_stored_view(&id, &token, &payload)?;
                    loaded.push((s, token));
                }
            } else {
                let target_sk = scope_key(req.scope.clone());
                let mut stmt = conn.prepare_cached(
                    "SELECT id, token, payload FROM views WHERE scope=?1 AND id>?2 ORDER BY id LIMIT ?3",
                )?;
                let mut rows = stmt.query(params![target_sk, req.after, (limit + 1) as i64])?;
                while let Some(row) = rows.next()? {
                    let id: String = row.get(0)?;
                    let token: String = row.get(1)?;
                    let payload: String = row.get(2)?;
                    let s = decode_stored_view(&id, &token, &payload)?;
                    if scope_key(s.spec.scope.clone()) != target_sk {
                        return Err(ViewError::NotFound);
                    }
                    loaded.push((s, token));
                }
            }
        }

        let mut latest_ops: Option<HashMap<String, OperationSummary>> = None;
        let mut current_raw_rev = String::new();
        if req.enrich_product_metadata && !loaded.is_empty() {
            if let Ok(snap) = self.raw.get(GetRequest {
                revision: String::new(),
                ids: Some(Vec::new()),
            }) {
                current_raw_rev = snap.revision;
            }
            let ops = self
                .raw
                .latest_target_operations(TARGET_VIEW_BUILD)
                .unwrap_or_default();
            if ops.is_empty() {
                latest_ops = Some(self.query_latest_target_operations_local(TARGET_VIEW_BUILD));
            } else {
                latest_ops = Some(ops);
            }
        }

        for (i, (state, token)) in loaded.into_iter().enumerate() {
            if i == limit {
                if let Some(last) = out.views.last() {
                    out.next = last.spec.id.clone();
                }
                break;
            }
            let mut rv = state.registered(&token);
            if req.enrich_product_metadata {
                if let Some(ref search) = state.search {
                    rv.version = view_handle("search", &search.items);
                    if let Ok((fence_reason, config_outdated, needs_refresh)) =
                        inspect_snapshot_status_for_store(
                            &self.raw,
                            &self.directory,
                            &state,
                            &current_raw_rev,
                            &req.search_policy,
                            &req.required_policy_version,
                            req.current_mask,
                            req.current_build_signature.as_ref(),
                        )
                    {
                        let fb = !fence_reason.is_empty();
                        rv.config_outdated = Some(config_outdated);
                        rv.needs_refresh = Some(needs_refresh);
                        rv.fence_blocked = Some(fb);
                        if fb {
                            rv.fence_reason = fence_reason;
                        }
                    }
                } else {
                    rv.needs_refresh = Some(true);
                }
                if let Some(ref ops_map) = latest_ops {
                    rv.latest_operation = ops_map.get(&rv.spec.id).cloned();
                }
            }
            out.views.push(rv);
        }

        Ok(out)
    }

    pub fn delete(&self, req: DeleteViewRequest) -> ViewResult<()> {
        if self.readonly {
            return Err(ViewError::ReadOnly);
        }
        if !horizon_safety::view_string(&req.id, 128) || !valid_scope_fields(&req.scope) {
            return Err(ViewError::Invalid);
        }
        for _ in 0..3 {
            let (_, token) = self.load(&req.id, &req.scope)?;
            if !req.expected_revision.is_empty() && req.expected_revision != token {
                return Err(ViewError::Conflict);
            }
            let n = {
                let conn = self.db.lock_conn()?;
                conn.execute(
                    "DELETE FROM views WHERE id=?1 AND token=?2",
                    params![req.id, token],
                )?
            };
            if n == 1 {
                return Ok(());
            }
            if !req.expected_revision.is_empty() {
                return Err(ViewError::Conflict);
            }
        }
        Err(ViewError::Conflict)
    }

    pub fn register_definition(&self, mut req: RegisterViewRequest) -> ViewResult<RegisteredView> {
        if self.readonly {
            return Err(ViewError::ReadOnly);
        }
        if let Some(ref mut receipt) = req.receipt {
            if !receipt.op_id.trim().is_empty() {
                if let Some(prev) = self.raw.check_write_receipt_replay(receipt)? {
                    receipt.committed = prev.clone();
                    receipt.replayed = true;
                    if let Ok(prev_rv) = serde_json::from_str::<RegisteredView>(&prev.response_json)
                    {
                        if !prev_rv.spec.id.is_empty() {
                            return Ok(prev_rv);
                        }
                    }
                }
            }
        }
        if req.spec.source.is_empty() {
            req.spec.source = "search".to_string();
        }
        if req.spec.source != "search" {
            return Err(ViewError::Invalid);
        }
        normalize_new_view_spec(&mut req.spec)?;
        if !req.spec.scope.source_ids.is_empty() {
            self.raw.check_sources_exist(&req.spec.scope.source_ids)?;
        }

        for _ in 0..3 {
            match self.load_raw(&req.spec.id) {
                Err(ViewError::NotFound) => {
                    if !req.expected_revision.is_empty() {
                        return Err(ViewError::Conflict);
                    }
                    let s = ViewState {
                        spec: req.spec.clone(),
                        spec_version: 1,
                        serial: 0,
                        seen: String::new(),
                        expanded: Vec::new(),
                        resume: ViewPosition::default(),
                        search: None,
                    };
                    match self.save_definition_with_receipt(&s, "", req.receipt.as_mut()) {
                        Err(ViewError::Conflict) => continue,
                        other => return other,
                    }
                }
                Ok((mut s, token)) => {
                    check_caller_scope_auth(&s.spec.scope, &req.spec.scope, false)?;
                    if !req.expected_revision.is_empty() && req.expected_revision != token {
                        return Err(ViewError::Conflict);
                    }
                    if s.spec == req.spec {
                        let mut rv = s.registered(&token);
                        if let Some(ref mut receipt) = req.receipt {
                            let trimmed_op = receipt.op_id.trim().to_string();
                            if !trimmed_op.is_empty() {
                                rv.op_id = trimmed_op;
                                let rv_json_copy = rv.clone();
                                let mut spec = receipt.clone();
                                spec.source_id = s.spec.id.clone();
                                spec.build_response = Some(Arc::new(move |_, _| {
                                    go_json_marshal(&rv_json_copy).unwrap_or_default()
                                }));
                                let (rec, replayed) =
                                    self.raw.commit_unchanged_write_receipt(&spec, &token)?;
                                receipt.committed = rec.clone();
                                receipt.replayed = replayed;
                                if replayed {
                                    if let Ok(prev_rv) = serde_json::from_str::<RegisteredView>(
                                        &rec.response_json,
                                    ) {
                                        if !prev_rv.spec.id.is_empty() {
                                            return Ok(prev_rv);
                                        }
                                    }
                                }
                            }
                        }
                        return Ok(rv);
                    }
                    if req.expected_revision.is_empty() {
                        return Err(ViewError::Conflict);
                    }
                    let spec_ver = s.spec_version.max(1);
                    s.spec = req.spec.clone();
                    s.spec_version = spec_ver + 1;
                    s.seen.clear();
                    s.resume = ViewPosition::default();
                    s.expanded.clear();
                    s.search = None;
                    return self.save_definition_with_receipt(&s, &token, req.receipt.as_mut());
                }
                Err(e) => return Err(e),
            }
        }
        Err(ViewError::Conflict)
    }

    pub fn list_versions(&self, id: &str, scope: Scope) -> ViewResult<ViewVersionsResponse> {
        if !horizon_safety::view_string(id, 128) || !valid_scope_fields(&scope) {
            return Err(ViewError::Invalid);
        }
        let (s, token) = self.load(id, &scope)?;
        let rv = s.registered(&token);
        let sk = scope_key(s.spec.scope.clone());
        let mut versions = self.raw.list_view_versions(id, &sk)?;
        if versions.is_empty() {
            versions = self.query_list_view_versions_local(id, &sk)?;
        }
        let current_ver = if !rv.version.is_empty() {
            rv.version
        } else if let Some(ref search) = s.search {
            if !search.delivery_policy_version.is_empty() {
                view_handle("search", &search.items)
            } else {
                String::new()
            }
        } else {
            String::new()
        };
        Ok(ViewVersionsResponse {
            view_id: rv.spec.id,
            scope: rv.spec.scope,
            spec_version: rv.spec_version,
            current_version: current_ver,
            unbuilt: rv.unbuilt,
            revision: token,
            versions,
        })
    }

    pub(crate) fn query_max_view_generation_local(
        &self,
        view_id: &str,
        scope_key_str: &str,
    ) -> i64 {
        let Ok(conn) = self.read_conn() else {
            return 0;
        };
        let seq_max: i64 = conn
            .query_row(
                "SELECT COALESCE(MAX(max_generation), 0) FROM view_generation_seq WHERE view_id = ?1 AND (?2 = '' OR scope = ?2)",
                params![view_id, scope_key_str],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let vv_max: i64 = conn
            .query_row(
                "SELECT COALESCE(MAX(generation), 0) FROM view_versions WHERE view_id = ?1 AND (?2 = '' OR scope = ?2)",
                params![view_id, scope_key_str],
                |r| r.get(0),
            )
            .unwrap_or(0);
        seq_max.max(vv_max)
    }

    pub(crate) fn query_view_version_by_generation_local(
        &self,
        view_id: &str,
        scope_key_str: &str,
        generation: i64,
    ) -> ViewResult<ViewVersionRecord> {
        if view_id.trim().is_empty() || generation <= 0 {
            return Err(horizon_store::StoreError::ViewVersionNotFound.into());
        }
        let conn = self.read_conn()?;
        let res = if !scope_key_str.is_empty() {
            conn.query_row(
                "SELECT view_id, scope, generation, result_version, raw_revision, spec_version,
                        spec_json, snapshot_json, dependency_manifest_json, retained, published_op_id, created_at
                 FROM view_versions WHERE view_id = ?1 AND scope = ?2 AND generation = ?3 LIMIT 1",
                params![view_id, scope_key_str, generation],
                scan_view_version_row,
            )
        } else {
            conn.query_row(
                "SELECT view_id, scope, generation, result_version, raw_revision, spec_version,
                        spec_json, snapshot_json, dependency_manifest_json, retained, published_op_id, created_at
                 FROM view_versions WHERE view_id = ?1 AND generation = ?2 ORDER BY rowid DESC LIMIT 1",
                params![view_id, generation],
                scan_view_version_row,
            )
        };
        match res {
            Ok(rec) => Ok(rec),
            Err(rusqlite::Error::QueryReturnedNoRows) => {
                Err(horizon_store::StoreError::ViewVersionNotFound.into())
            }
            Err(e) if e.to_string().contains("no such table") => {
                Err(horizon_store::StoreError::ViewVersionNotFound.into())
            }
            Err(e) => Err(e.into()),
        }
    }

    pub(crate) fn query_view_version_local(
        &self,
        view_id: &str,
        scope_key_str: &str,
        result_version: &str,
    ) -> ViewResult<ViewVersionRecord> {
        if view_id.trim().is_empty() || result_version.trim().is_empty() {
            return Err(horizon_store::StoreError::ViewVersionNotFound.into());
        }
        let conn = self.read_conn()?;
        let res = if !scope_key_str.is_empty() {
            conn.query_row(
                "SELECT view_id, scope, generation, result_version, raw_revision, spec_version,
                        spec_json, snapshot_json, dependency_manifest_json, retained, published_op_id, created_at
                 FROM view_versions WHERE view_id = ?1 AND scope = ?2 AND result_version = ?3 ORDER BY generation DESC LIMIT 1",
                params![view_id, scope_key_str, result_version],
                scan_view_version_row,
            )
        } else {
            conn.query_row(
                "SELECT view_id, scope, generation, result_version, raw_revision, spec_version,
                        spec_json, snapshot_json, dependency_manifest_json, retained, published_op_id, created_at
                 FROM view_versions WHERE view_id = ?1 AND result_version = ?2 ORDER BY generation DESC LIMIT 1",
                params![view_id, result_version],
                scan_view_version_row,
            )
        };
        match res {
            Ok(rec) => Ok(rec),
            Err(rusqlite::Error::QueryReturnedNoRows) => {
                Err(horizon_store::StoreError::ViewVersionNotFound.into())
            }
            Err(e) if e.to_string().contains("no such table") => {
                Err(horizon_store::StoreError::ViewVersionNotFound.into())
            }
            Err(e) => Err(e.into()),
        }
    }

    pub(crate) fn query_list_view_versions_local(
        &self,
        view_id: &str,
        scope_key_str: &str,
    ) -> ViewResult<Vec<ViewVersionRecord>> {
        let conn = self.read_conn()?;
        let mut stmt = match conn.prepare_cached(
            "SELECT view_id, scope, generation, result_version, raw_revision, spec_version,
                    spec_json, snapshot_json, dependency_manifest_json, retained, published_op_id, created_at
             FROM view_versions WHERE view_id = ?1 AND (?2 = '' OR scope = ?2) ORDER BY generation DESC",
        ) {
            Ok(st) => st,
            Err(e) if e.to_string().contains("no such table") => return Ok(Vec::new()),
            Err(e) => return Err(e.into()),
        };
        let mut rows = stmt.query(params![view_id, scope_key_str])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            out.push(scan_view_version_row(row)?);
        }
        Ok(out)
    }

    pub(crate) fn query_latest_target_operation_local(
        &self,
        target_kind: &str,
        target_id: &str,
    ) -> Option<OperationSummary> {
        if target_id.is_empty() {
            return None;
        }
        let conn = self.read_conn().ok()?;
        let mut stmt = conn
            .prepare_cached(
                "SELECT op_id, state, result_version, settled_watermarks_json, error, updated_at
                 FROM operations
                 WHERE target_kind = ?1 AND target_id = ?2
                 ORDER BY updated_at DESC, rowid DESC LIMIT 1",
            )
            .ok()?;
        let row = stmt
            .query_row(params![target_kind, target_id], |r| {
                let wm_json: String = r.get(3)?;
                Ok(OperationSummary {
                    op_id: r.get(0)?,
                    state: r.get(1)?,
                    result_version: r.get(2)?,
                    settled_watermarks: parse_settled_watermarks(&wm_json),
                    error: r.get(4)?,
                    updated_at: r.get(5)?,
                })
            })
            .ok()?;
        let _ = JsonValue::Null;
        Some(row)
    }

    pub(crate) fn query_latest_target_operations_local(
        &self,
        target_kind: &str,
    ) -> HashMap<String, OperationSummary> {
        let mut out = HashMap::new();
        let Ok(conn) = self.read_conn() else {
            return out;
        };
        let Ok(mut stmt) = conn.prepare_cached(
            "SELECT target_id, op_id, state, result_version, settled_watermarks_json, error, updated_at
             FROM operations
             WHERE target_kind = ?1
             ORDER BY updated_at DESC, rowid DESC",
        ) else {
            return out;
        };
        let Ok(mut rows) = stmt.query(params![target_kind]) else {
            return out;
        };
        while let Ok(Some(row)) = rows.next() {
            let Ok(target_id) = row.get::<_, String>(0) else {
                continue;
            };
            if out.contains_key(&target_id) {
                continue;
            }
            let wm_json: String = row.get(4).unwrap_or_default();
            if let (Ok(op_id), Ok(state), Ok(res_ver), Ok(error), Ok(updated_at)) = (
                row.get::<_, String>(1),
                row.get::<_, String>(2),
                row.get::<_, String>(3),
                row.get::<_, String>(5),
                row.get::<_, String>(6),
            ) {
                out.insert(
                    target_id,
                    OperationSummary {
                        op_id,
                        state,
                        result_version: res_ver,
                        settled_watermarks: parse_settled_watermarks(&wm_json),
                        error,
                        updated_at,
                    },
                );
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use horizon_store::open_unified;
    use std::fs;

    #[test]
    fn test_normalize_register_definition_list_scope_and_delete() {
        let mut s_default = ViewSpec {
            id: "v1".to_string(),
            task: "  hello world  ".to_string(),
            ..Default::default()
        };
        normalize_new_view_spec(&mut s_default).unwrap();
        assert_eq!(s_default.task, "hello world");
        assert_eq!(s_default.source, "search");
        assert_eq!(s_default.max_items, 6);
        assert_eq!(s_default.max_characters, 1200);
        assert_eq!(s_default.max_candidates, 0);

        let mut s_preset = ViewSpec {
            id: "v2".to_string(),
            task: "preset task".to_string(),
            preset: PRESET_HORIZON_V1.to_string(),
            ..Default::default()
        };
        normalize_new_view_spec(&mut s_preset).unwrap();
        assert_eq!(s_preset.max_items, 12);
        assert_eq!(s_preset.max_characters, 2400);
        assert_eq!(s_preset.max_candidates, 32);

        let mut bad_chars = s_default.clone();
        bad_chars.max_characters = 32;
        assert!(normalize_new_view_spec(&mut bad_chars).unwrap_err().is_invalid());

        let dir = std::env::temp_dir().join(format!("hz-view-store-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let raw = open_unified(&dir, false).unwrap();
        let vs = open_views(&raw, &dir, false).unwrap();

        let ws_scope = Scope {
            workspace_id: Some("ws-a".to_string()),
            ..Default::default()
        };
        let rv = vs
            .register_definition(RegisterViewRequest {
                spec: ViewSpec {
                    id: "def-1".to_string(),
                    task: "initial task".to_string(),
                    scope: ws_scope.clone(),
                    ..Default::default()
                },
                expected_revision: String::new(),
                receipt: None,
            })
            .expect("register_definition");
        assert!(rv.unbuilt);
        assert_eq!(rv.spec_version, 1);

        let (found_spec, tok) = vs.lookup_spec("def-1").unwrap().expect("lookup_spec");
        assert_eq!(found_spec.task, "initial task");
        assert_eq!(tok, rv.revision);

        // Updating spec without expected_revision -> Conflict.
        let err = vs
            .register_definition(RegisterViewRequest {
                spec: ViewSpec {
                    id: "def-1".to_string(),
                    task: "updated task".to_string(),
                    scope: ws_scope.clone(),
                    ..Default::default()
                },
                expected_revision: String::new(),
                receipt: None,
            })
            .unwrap_err();
        assert!(err.is_conflict());

        // Updating spec with expected_revision increments spec_version.
        let rv2 = vs
            .register_definition(RegisterViewRequest {
                spec: ViewSpec {
                    id: "def-1".to_string(),
                    task: "updated task".to_string(),
                    scope: ws_scope.clone(),
                    ..Default::default()
                },
                expected_revision: rv.revision.clone(),
                receipt: None,
            })
            .expect("update definition");
        assert_eq!(rv2.spec_version, 2);

        // Context-scope list finds ws-a view and hides it from ws-b.
        let list_a = vs
            .list(ListViewsRequest {
                scope: ws_scope.clone(),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(list_a.views.len(), 1);

        let list_b = vs
            .list(ListViewsRequest {
                scope: Scope {
                    workspace_id: Some("ws-b".to_string()),
                    ..Default::default()
                },
                ..Default::default()
            })
            .unwrap();
        assert!(list_b.views.is_empty());

        // Delete with wrong scope -> Stale("unauthorized"); wrong revision -> Conflict; right revision -> Ok.
        let del_unauth = vs
            .delete(DeleteViewRequest {
                id: "def-1".to_string(),
                scope: Scope::default(),
                expected_revision: rv2.revision.clone(),
            })
            .unwrap_err();
        assert_eq!(del_unauth.stale_reason(), Some("unauthorized"));

        let del_conflict = vs
            .delete(DeleteViewRequest {
                id: "def-1".to_string(),
                scope: ws_scope.clone(),
                expected_revision: rv.revision,
            })
            .unwrap_err();
        assert!(del_conflict.is_conflict());

        vs.delete(DeleteViewRequest {
            id: "def-1".to_string(),
            scope: ws_scope,
            expected_revision: rv2.revision,
        })
        .expect("delete view");
        assert!(vs.lookup_spec("def-1").unwrap().is_none());

        vs.close().unwrap();
        raw.close().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }
}
