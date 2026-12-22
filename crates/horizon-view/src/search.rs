use crate::error::{ViewError, ViewResult};
use crate::store::{
    normalize_new_view_spec, valid_scope_fields, view_state_limit, ViewState, ViewStore,
};
use crate::types::{
    BuildSignatureFn, CitationSummary, MandatoryDelta, ReadViewRequest, RefreshViewRequest,
    RegisterViewRequest, RegisteredView, ViewEvidence, ViewPage, ViewPosition, ViewSearchItem,
    ViewSearchSnapshot, ViewSpec, CURRENT_DELIVERY_POLICY_VERSION,
};
use horizon_store::{
    insert_view_version_tx, load_citation_origins, load_evidence, make_reference,
    open_overlay_for_store, overlay_exists, scope_key, DependencyManifest, DependencyMember,
    Evidence, Reference, Scope, SourceAttachment, Store, StoreError, ViewVersionRecord,
    TARGET_VIEW_BUILD,
};
use rusqlite::{params, Transaction};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

pub fn view_handle<T: Serialize>(kind: &str, value: &T) -> String {
    let raw = horizon_store::go_json_marshal(value).unwrap_or_default();
    let hash = make_reference(kind, &raw).hash;
    format!("{kind}:{}", &hash[..24])
}

pub fn snapshot_items_version(items: &[ViewSearchItem]) -> String {
    view_handle("search", &items)
}

fn parse_policy_parts(policy: &str) -> (&str, bool, bool, &str) {
    if policy.is_empty() {
        return ("", false, false, "");
    }
    let Some(idx) = policy.find(":mask=") else {
        return (policy, false, false, "");
    };
    let version = &policy[..idx];
    let rest = &policy[idx + ":mask=".len()..];
    if let Some(tuning) = rest.strip_prefix("true") {
        (version, true, true, tuning)
    } else if let Some(tuning) = rest.strip_prefix("false") {
        (version, false, true, tuning)
    } else {
        (version, false, false, rest)
    }
}

fn snapshot_fence_attrs(snap: Option<&ViewSearchSnapshot>) -> (&str, bool, bool, &str) {
    let Some(snap) = snap else {
        return ("", false, false, "");
    };
    let (p_ver, p_mask, p_has_mask, p_tuning) = parse_policy_parts(&snap.policy);
    if !snap.delivery_policy_version.is_empty() {
        return (&snap.delivery_policy_version, snap.built_mask, true, p_tuning);
    }
    (p_ver, p_mask, p_has_mask, p_tuning)
}

pub fn parse_byte_cursor(cursor: &str) -> ViewResult<usize> {
    let Some(raw) = cursor.strip_prefix("b1:") else {
        return Err(ViewError::InvalidCursor);
    };
    if raw.is_empty() || raw.len() > 12 || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ViewError::InvalidCursor);
    }
    let n: isize = raw.parse().map_err(|_| ViewError::InvalidCursor)?;
    if n < 0 {
        return Err(ViewError::InvalidCursor);
    }
    Ok(n as usize)
}

pub fn slice_utf8_rune_bounded(
    content: &str,
    byte_cursor: usize,
    max_runes: usize,
) -> ViewResult<(String, usize, usize, bool)> {
    if byte_cursor > content.len() {
        return Err(ViewError::InvalidCursor);
    }
    let limit = if max_runes < 1 { 1200 } else { max_runes };
    let mut start = byte_cursor;
    if start < content.len() {
        while start > 0 && !content.is_char_boundary(start) {
            start -= 1;
        }
    }
    let mut end = start;
    for (runes, ch) in content[start..].chars().enumerate() {
        if runes >= limit {
            break;
        }
        end += ch.len_utf8();
    }
    let truncated = end < content.len();
    Ok((content[start..end].to_string(), start, end, truncated))
}

pub fn slice_search_items_window(
    items: &[ViewSearchItem],
    byte_cursor: usize,
    max_runes: usize,
) -> ViewResult<(Vec<ViewSearchItem>, String, usize, usize, usize, bool)> {
    if items.is_empty() {
        if byte_cursor != 0 {
            return Err(ViewError::InvalidCursor);
        }
        return Ok((Vec::new(), String::new(), 0, 0, 0, false));
    }
    let mut spans = Vec::with_capacity(items.len());
    let mut full = String::new();
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            full.push_str("\n\n");
        }
        let s = full.len();
        full.push_str(&item.content);
        spans.push((s, full.len()));
    }
    if byte_cursor > full.len() {
        return Err(ViewError::InvalidCursor);
    }
    let mut start_byte = byte_cursor;
    if start_byte < full.len() {
        while start_byte > 0 && !full.is_char_boundary(start_byte) {
            start_byte -= 1;
        }
        for i in 0..spans.len().saturating_sub(1) {
            if start_byte >= spans[i].1 && start_byte < spans[i + 1].0 {
                start_byte = spans[i + 1].0;
                break;
            }
        }
    }
    if max_runes == 0 || start_byte >= full.len() {
        return Ok((
            Vec::new(),
            String::new(),
            start_byte,
            start_byte,
            start_byte,
            start_byte < full.len(),
        ));
    }
    let mut pos = start_byte;
    for (runes, ch) in full[start_byte..].chars().enumerate() {
        if runes >= max_runes {
            break;
        }
        pos += ch.len_utf8();
    }
    let mut end_byte = pos;
    let mut next_cursor_byte = end_byte;
    let mut more = end_byte < full.len();
    for i in 0..spans.len().saturating_sub(1) {
        if end_byte >= spans[i].1 && end_byte <= spans[i + 1].0 {
            end_byte = spans[i].1;
            next_cursor_byte = spans[i + 1].0;
            more = true;
            break;
        }
    }
    let mut sliced = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let ov_start = start_byte.max(spans[i].0);
        let ov_end = end_byte.min(spans[i].1);
        if ov_start < ov_end {
            let mut cp = item.clone();
            cp.content = full[ov_start..ov_end].to_string();
            sliced.push(cp);
        }
    }
    Ok((
        sliced,
        full[start_byte..end_byte].to_string(),
        start_byte,
        end_byte,
        next_cursor_byte,
        more,
    ))
}

fn map_view_store_error(err: StoreError) -> ViewError {
    if err.is_source_conflict() {
        ViewError::stale("source_replaced", err.to_string())
    } else if err.is_source_not_found() || err.is_source_invalid() {
        ViewError::stale("unauthorized", err.to_string())
    } else {
        ViewError::Store(err)
    }
}

fn target_sources_for_scope(scope: &Scope) -> Vec<String> {
    if scope.source_ids.is_empty() {
        return Vec::new();
    }
    let mut seen = HashSet::new();
    let mut targets = Vec::new();
    for sid in &scope.source_ids {
        if !sid.is_empty() && seen.insert(sid.clone()) {
            targets.push(sid.clone());
        }
    }
    targets
}

fn item_cites_any(refs: Option<&Vec<Reference>>, m: &HashMap<String, SourceAttachment>) -> bool {
    let Some(refs) = refs else {
        return false;
    };
    refs.iter().any(|r| m.contains_key(&r.id))
}

fn attachment_covered_by_items(
    att: &SourceAttachment,
    items: &[ViewSearchItem],
    sources: &BTreeMap<String, Vec<Reference>>,
    mask_text: bool,
) -> bool {
    if att.is_revocation || !att.supersedes_id.is_empty() || att.record_id.is_empty() {
        return false;
    }
    let mut needle = att.content.trim().to_string();
    if mask_text && !needle.is_empty() {
        let (masked, _) = horizon_safety::mask(&needle);
        needle = masked.trim().to_string();
    }
    if needle.is_empty() {
        return false;
    }
    let collapsed_needle = horizon_safety::collapse_space(&needle);
    for item in items {
        let cited_match = sources.get(&item.id).is_some_and(|refs| {
            refs.iter().any(|r| {
                r.id == att.record_id
                    && (att.record_hash.is_empty()
                        || r.hash.is_empty()
                        || r.hash == att.record_hash)
            })
        });
        if !cited_match {
            continue;
        }
        let hay = if mask_text && !item.content.is_empty() {
            horizon_safety::mask(&item.content).0
        } else {
            item.content.clone()
        };
        if hay.contains(&needle)
            || (!collapsed_needle.is_empty()
                && horizon_safety::collapse_space(&hay).contains(&collapsed_needle))
        {
            return true;
        }
    }
    false
}

fn search_source_fence_for_store(
    raw: &Store,
    directory: &Path,
    scope: &Scope,
) -> ViewResult<(String, String)> {
    let raw_rev = raw.current_revision()?;
    let index = if raw.is_unified() || (!directory.as_os_str().is_empty() && overlay_exists(directory)) {
        let overlay = open_overlay_for_store(raw, directory, true)?;
        let tok = overlay.load_timeline_token(scope.clone())?;
        let _ = overlay.close();
        tok
    } else {
        String::new()
    };
    Ok((raw_rev, index))
}

fn check_search_sources_for_store(
    raw: &Store,
    s: &ViewState,
    raw_revision: &str,
) -> ViewResult<()> {
    let Some(ref search) = s.search else {
        return Ok(());
    };
    if raw_revision == search.raw_revision {
        return Ok(());
    }
    let mut refs: HashMap<String, String> = HashMap::new();
    let mut ids: Vec<String> = Vec::new();
    let mut unversioned: Vec<String> = Vec::new();
    for item in &search.items {
        if let Some(src_refs) = search.sources.get(&item.id) {
            for r in src_refs {
                if !refs.contains_key(&r.id) {
                    ids.push(r.id.clone());
                    if r.hash.is_empty() {
                        unversioned.push(r.id.clone());
                    }
                }
                refs.insert(r.id.clone(), r.hash.clone());
            }
        }
    }

    let mut revoked_map: Option<HashMap<String, SourceAttachment>> = None;
    let mut revoked_loaded = false;

    for chunk in ids.chunks(200) {
        let items =
            load_evidence(raw, raw_revision, s.spec.scope.clone(), chunk).map_err(map_view_store_error)?;
        if items.len() != chunk.len() {
            if !revoked_loaded {
                revoked_loaded = true;
                if raw.has_any_attachments() && !s.spec.scope.source_ids.is_empty() {
                    let targets = target_sources_for_scope(&s.spec.scope);
                    revoked_map = Some(raw.revoked_attached_records_by_target(&targets)?);
                }
            }
            let Some(ref rm) = revoked_map else {
                return Err(ViewError::stale(
                    "source_replaced",
                    "Cited source record was replaced or deleted",
                ));
            };
            if rm.is_empty() {
                return Err(ViewError::stale(
                    "source_replaced",
                    "Cited source record was replaced or deleted",
                ));
            }
            let found: HashSet<&str> = items.iter().map(|e| e.reference.id.as_str()).collect();
            for missing_id in chunk {
                if found.contains(missing_id.as_str()) {
                    continue;
                }
                let Some(att) = rm.get(missing_id) else {
                    return Err(ViewError::stale(
                        "source_replaced",
                        "Cited source record was replaced or deleted",
                    ));
                };
                let mut orig_scope = Scope {
                    workspace_id: s.spec.scope.workspace_id.clone(),
                    session_id: s.spec.scope.session_id.clone(),
                    source_ids: Vec::new(),
                };
                if !att.origin_source_id.is_empty() {
                    if raw
                        .check_sources_exist(std::slice::from_ref(&att.origin_source_id))
                        .is_err()
                    {
                        return Err(ViewError::stale(
                            "source_replaced",
                            "Cited revoked attachment origin source is missing or replaced",
                        ));
                    }
                    orig_scope.source_ids = vec![att.origin_source_id.clone()];
                }
                let orig_items = match load_evidence(
                    raw,
                    raw_revision,
                    orig_scope,
                    std::slice::from_ref(missing_id),
                ) {
                    Ok(v) if v.len() == 1 => v,
                    _ => {
                        return Err(ViewError::stale(
                            "source_replaced",
                            "Cited revoked attachment origin record was replaced or deleted",
                        ));
                    }
                };
                let expected_hash = refs.get(missing_id).map(String::as_str).unwrap_or("");
                if !expected_hash.is_empty() && expected_hash != orig_items[0].reference.hash {
                    return Err(ViewError::stale(
                        "source_replaced",
                        "Cited revoked attachment origin record content changed",
                    ));
                }
                if expected_hash.is_empty() {
                    match raw.replaced_ids(raw_revision, std::slice::from_ref(missing_id)) {
                        Ok(rep) if rep.is_empty() => {}
                        _ => {
                            return Err(ViewError::stale(
                                "source_replaced",
                                "Cited revoked attachment origin record was replaced",
                            ));
                        }
                    }
                }
            }
        }
        for e in &items {
            let expected_hash = refs.get(&e.reference.id).map(String::as_str).unwrap_or("");
            if !expected_hash.is_empty() && expected_hash != e.reference.hash {
                return Err(ViewError::stale(
                    "source_replaced",
                    "Cited source record content changed",
                ));
            }
        }
    }

    for chunk in unversioned.chunks(200) {
        let replaced = raw.replaced_ids(raw_revision, chunk)?;
        if !replaced.is_empty() {
            return Err(ViewError::stale(
                "source_replaced",
                "Cited source record hits ReplacedIDs",
            ));
        }
    }
    Ok(())
}

fn evaluate_security_and_build_signature_for_store(
    raw: &Store,
    s: &ViewState,
    raw_revision: &str,
    search_policy: &str,
    required_policy_version: &str,
    current_mask: Option<bool>,
    current_build_sig: Option<&BuildSignatureFn>,
) -> ViewResult<bool> {
    let (snap_ver, snap_mask, snap_has_mask, snap_tuning) =
        snapshot_fence_attrs(s.search.as_ref());
    let (req_ver, req_mask, req_has_mask, req_tuning) = parse_policy_parts(search_policy);

    let expected_policy_ver = if !required_policy_version.is_empty() {
        required_policy_version
    } else if !req_ver.is_empty() {
        req_ver
    } else if !snap_ver.is_empty() {
        CURRENT_DELIVERY_POLICY_VERSION
    } else {
        ""
    };
    if !expected_policy_ver.is_empty() && snap_ver != expected_policy_ver {
        return Err(ViewError::stale(
            "policy_version",
            format!("View delivery policy version {snap_ver:?} != required {expected_policy_ver:?}"),
        ));
    }

    let (effective_mask, check_mask) = if let Some(cm) = current_mask {
        (cm, true)
    } else if req_has_mask {
        (req_mask, true)
    } else {
        (false, false)
    };
    if check_mask && snap_has_mask && effective_mask && !snap_mask {
        return Err(ViewError::stale(
            "mask_upgraded",
            "Safety.Mask was upgraded to true since View snapshot was built",
        ));
    }

    if !s.spec.scope.source_ids.is_empty() {
        if let Err(src_err) = raw.check_sources_exist(&s.spec.scope.source_ids) {
            if src_err.is_source_not_found() || src_err.is_source_invalid() {
                return Err(ViewError::stale(
                    "unauthorized",
                    "Subscribed Source no longer exists or is unauthorized",
                ));
            }
            return Err(src_err.into());
        }
    }

    check_search_sources_for_store(raw, s, raw_revision)?;

    let mut config_outdated = false;
    if let Some(ref search) = s.search {
        if let Some(sig_fn) = current_build_sig {
            if !search.build_signature.is_empty() && search.build_signature != sig_fn(&s.spec) {
                config_outdated = true;
            }
        } else if !search_policy.is_empty()
            && !search.policy.is_empty()
            && snap_tuning != req_tuning
        {
            config_outdated = true;
        }
    }
    Ok(config_outdated)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn inspect_snapshot_status_for_store(
    raw: &Store,
    directory: &Path,
    s: &ViewState,
    current_raw_rev: &str,
    search_policy: &str,
    required_policy_version: &str,
    current_mask: Option<bool>,
    current_build_sig: Option<&BuildSignatureFn>,
) -> ViewResult<(String, bool, bool)> {
    let Some(ref search) = s.search else {
        return Ok((String::new(), false, true));
    };
    let (cur_raw, index) = if current_raw_rev.is_empty() {
        search_source_fence_for_store(raw, directory, &s.spec.scope)?
    } else {
        let idx = if raw.is_unified()
            || (!directory.as_os_str().is_empty() && overlay_exists(directory))
        {
            if let Ok(ov) = open_overlay_for_store(raw, directory, true) {
                let tok = ov.load_timeline_token(s.spec.scope.clone()).unwrap_or_default();
                let _ = ov.close();
                tok
            } else {
                String::new()
            }
        } else {
            String::new()
        };
        (current_raw_rev.to_string(), idx)
    };

    let mut fence_reason = String::new();
    let config_outdated = match evaluate_security_and_build_signature_for_store(
        raw,
        s,
        &cur_raw,
        search_policy,
        required_policy_version,
        current_mask,
        current_build_sig,
    ) {
        Ok(co) => co,
        Err(ViewError::Stale { reason, .. }) => {
            fence_reason = if reason.is_empty() {
                "source_replaced".to_string()
            } else {
                reason
            };
            false
        }
        Err(e) => return Err(e),
    };

    let mut raw_changed = cur_raw != search.raw_revision;
    if raw_changed && !s.spec.scope.source_ids.is_empty() && fence_reason.is_empty() {
        if let (Ok((_, before)), Ok((_, after))) = (
            raw.heads(&search.raw_revision, s.spec.scope.clone()),
            raw.heads(&cur_raw, s.spec.scope.clone()),
        ) {
            raw_changed = before != after;
        }
    }
    let mut has_revoked_in_snap = false;
    if raw.has_any_attachments() && !s.spec.scope.source_ids.is_empty() {
        let targets = target_sources_for_scope(&s.spec.scope);
        if let Ok(revoked_map) = raw.revoked_attached_records_by_target(&targets) {
            if !revoked_map.is_empty() {
                for item in &search.items {
                    if item_cites_any(search.sources.get(&item.id), &revoked_map) {
                        has_revoked_in_snap = true;
                        break;
                    }
                }
            }
        }
    }
    let needs_refresh =
        raw_changed || (!search.raw_only && index != search.index_revision) || has_revoked_in_snap;
    Ok((fence_reason, config_outdated, needs_refresh))
}

pub struct StagedView {
    pub view: RegisteredView,
    pub already_committed: bool,
    pub token: String,
    pub prev_token: String,
    pub state_json: String,
    pub spec_json: String,
    pub snapshot_json: String,
    pub manifest: DependencyManifest,
    pub manifest_json: String,
    pub result_version: String,
    pub generation: i64,
    pub spec_version: i64,

    pub(crate) state: ViewState,
    pub(crate) raw: Store,
    pub(crate) directory: PathBuf,
}

impl StagedView {
    pub fn verify_publish_preconditions(
        &self,
        search_policy: &str,
        required_policy_version: &str,
        current_mask: Option<bool>,
        current_build_sig: Option<&BuildSignatureFn>,
    ) -> ViewResult<()> {
        if self.already_committed {
            return Ok(());
        }
        verify_snapshot_deliverable(
            &self.raw,
            &self.directory,
            &self.state.spec,
            self.state.search.as_ref(),
            search_policy,
            required_policy_version,
            current_mask,
            current_build_sig,
        )?;
        Ok(())
    }

    pub fn commit_publish_tx(
        &self,
        tx: &Transaction<'_>,
        published_op_id: &str,
        keep_versions: usize,
    ) -> ViewResult<RegisteredView> {
        if self.already_committed {
            return Ok(self.view.clone());
        }
        let sk = scope_key(self.state.spec.scope.clone());
        let n = if self.prev_token.is_empty() {
            tx.execute(
                "INSERT OR IGNORE INTO views(id,scope,token,payload) VALUES(?1,?2,?3,?4)",
                params![self.state.spec.id, sk, self.token, self.state_json],
            )?
        } else {
            tx.execute(
                "UPDATE views SET scope=?1,token=?2,payload=?3 WHERE id=?4 AND token=?5",
                params![
                    sk,
                    self.token,
                    self.state_json,
                    self.state.spec.id,
                    self.prev_token
                ],
            )?
        };
        if n != 1 {
            return Err(ViewError::Conflict);
        }
        let raw_rev = self
            .state
            .search
            .as_ref()
            .map(|s| s.raw_revision.clone())
            .unwrap_or_default();
        if let Err(e) = insert_view_version_tx(
            tx,
            ViewVersionRecord {
                view_id: self.state.spec.id.clone(),
                scope_key: sk,
                generation: self.state.serial,
                result_version: self.result_version.clone(),
                raw_revision: raw_rev,
                spec_version: self.spec_version,
                spec_json: self.spec_json.clone(),
                snapshot_json: self.snapshot_json.clone(),
                dependency_manifest: self.manifest_json.clone(),
                retained: false,
                published_op_id: published_op_id.to_string(),
                created_at: String::new(),
            },
            keep_versions,
        ) {
            if e.is_view_version_conflict() {
                return Err(ViewError::Conflict);
            }
            return Err(e.into());
        }
        Ok(self.view.clone())
    }
}

pub fn build_dependency_manifest(
    raw: &Store,
    directory: impl AsRef<Path>,
    spec: &ViewSpec,
    snap: Option<&ViewSearchSnapshot>,
) -> ViewResult<DependencyManifest> {
    let dir = directory.as_ref();
    let task_hash = make_reference("task", &spec.task).hash;
    let mut man = DependencyManifest {
        max_items: spec.max_items,
        max_characters: spec.max_characters,
        max_candidates: spec.max_candidates,
        preset: spec.preset.clone(),
        task_digest: task_hash[..24].to_string(),
        ..Default::default()
    };
    if let Some(s) = snap {
        man.raw_revision = s.raw_revision.clone();
        man.index_revision = s.index_revision.clone();
        man.build_signature = s.build_signature.clone();
        man.delivery_policy_version = s.delivery_policy_version.clone();
        man.built_mask = s.built_mask;
    }
    let overlay = if raw.is_unified() || (!dir.as_os_str().is_empty() && overlay_exists(dir)) {
        open_overlay_for_store(raw, dir, true).ok()
    } else {
        None
    };
    if !spec.scope.source_ids.is_empty() {
        let mut sids = spec.scope.source_ids.clone();
        sids.sort();
        sids.dedup();
        for sid in &sids {
            let mut mem = DependencyMember {
                source_id: sid.clone(),
                kind: "records".to_string(),
                mode: "follow".to_string(),
                ..Default::default()
            };
            if let Ok(src) = raw.get_source(overlay.as_ref(), sid) {
                mem.source_version = src.version;
                mem.active_records = src.records;
                if !src.spec.kind.is_empty() {
                    mem.kind = src.spec.kind;
                }
            }
            man.members.push(mem);
        }
        if let Some(s) = snap {
            let mut delta_sources = sids;
            for m in &man.members {
                if !m.source_id.is_empty() && !delta_sources.contains(&m.source_id) {
                    delta_sources.push(m.source_id.clone());
                }
            }
            if let Ok((atts, max_att)) = raw.list_mandatory_attachments(&delta_sources) {
                man.attachment_watermark = max_att;
                for att in &atts {
                    if attachment_covered_by_items(att, &s.items, &s.sources, s.built_mask) {
                        man.covered_delta_ids.push(att.attachment_id.clone());
                    }
                }
            }
        }
    }
    if let Some(ov) = overlay {
        let _ = ov.close();
    }
    #[derive(Serialize)]
    struct MatPayload<'a> {
        #[serde(rename = "rawRev")]
        raw_rev: &'a str,
        #[serde(rename = "members", skip_serializing_if = "slice_is_empty")]
        members: &'a [DependencyMember],
    }
    let mat_json = horizon_store::go_json_marshal(&MatPayload {
        raw_rev: &man.raw_revision,
        members: &man.members,
    })?;
    man.material_version = make_reference("mat", &mat_json).hash[..24].to_string();
    Ok(man)
}

fn slice_is_empty<T>(s: &&[T]) -> bool {
    s.is_empty()
}

#[allow(clippy::too_many_arguments)]
pub fn verify_snapshot_deliverable(
    raw: &Store,
    directory: impl AsRef<Path>,
    spec: &ViewSpec,
    snap: Option<&ViewSearchSnapshot>,
    search_policy: &str,
    required_policy_version: &str,
    current_mask: Option<bool>,
    current_build_sig: Option<&BuildSignatureFn>,
) -> ViewResult<(bool, bool)> {
    let Some(snap) = snap else {
        return Err(ViewError::stale(
            "view_unbuilt",
            "View has no built snapshot",
        ));
    };
    let s = ViewState {
        spec: spec.clone(),
        search: Some(snap.clone()),
        ..Default::default()
    };
    let dir = directory.as_ref();
    let (cur_raw, index) = search_source_fence_for_store(raw, dir, &spec.scope)?;
    let config_outdated = evaluate_security_and_build_signature_for_store(
        raw,
        &s,
        &cur_raw,
        search_policy,
        required_policy_version,
        current_mask,
        current_build_sig,
    )?;

    let mut raw_changed = cur_raw != snap.raw_revision;
    if raw_changed && !spec.scope.source_ids.is_empty() {
        if let (Ok((_, before)), Ok((_, after))) = (
            raw.heads(&snap.raw_revision, spec.scope.clone()),
            raw.heads(&cur_raw, spec.scope.clone()),
        ) {
            raw_changed = before != after;
        }
    }
    let mut has_revoked_in_snap = false;
    if raw.has_any_attachments() && !spec.scope.source_ids.is_empty() {
        let targets = target_sources_for_scope(&spec.scope);
        if let Ok(revoked_map) = raw.revoked_attached_records_by_target(&targets) {
            if !revoked_map.is_empty() {
                for item in &snap.items {
                    if item_cites_any(snap.sources.get(&item.id), &revoked_map) {
                        has_revoked_in_snap = true;
                        break;
                    }
                }
            }
        }
    }
    let needs_refresh =
        raw_changed || (!snap.raw_only && index != snap.index_revision) || has_revoked_in_snap;
    Ok((needs_refresh, config_outdated))
}

pub fn build_citation_summaries(
    raw: &Store,
    raw_revision: &str,
    items: &[ViewSearchItem],
    sources: &BTreeMap<String, Vec<Reference>>,
) -> ViewResult<HashMap<String, Vec<CitationSummary>>> {
    let mut ids = Vec::new();
    for item in items {
        if let Some(refs) = sources.get(&item.id) {
            for r in refs {
                ids.push(r.id.clone());
            }
        }
    }
    let origins = load_citation_origins(raw, raw_revision, &ids)?;
    let mut out = HashMap::with_capacity(items.len());
    for item in items {
        let mut list = Vec::new();
        let mut seen = HashSet::new();
        if let Some(refs) = sources.get(&item.id) {
            for r in refs {
                if let Some(meta_list) = origins.get(&r.id) {
                    if meta_list.is_empty() {
                        let key = (
                            r.id.clone(),
                            String::new(),
                            String::new(),
                            String::new(),
                            String::new(),
                            0usize,
                            0usize,
                        );
                        if seen.insert(key) {
                            list.push(CitationSummary {
                                id: r.id.clone(),
                                hash: r.hash.clone(),
                                ..Default::default()
                            });
                        }
                        continue;
                    }
                    for m in meta_list {
                        let hash = if r.hash.is_empty() {
                            m.hash.clone()
                        } else {
                            r.hash.clone()
                        };
                        let key = (
                            r.id.clone(),
                            m.origin_record_id.clone(),
                            m.source_id.clone(),
                            m.document_id.clone(),
                            m.locator.clone(),
                            m.start,
                            m.end,
                        );
                        if seen.insert(key) {
                            list.push(CitationSummary {
                                id: r.id.clone(),
                                hash,
                                origin_record_id: m.origin_record_id.clone(),
                                source_id: m.source_id.clone(),
                                record_id: m.document_id.clone(),
                                role: m.role.clone(),
                                heading: m.heading.clone(),
                                anchor: m.anchor.clone(),
                                title: m.title.clone(),
                                locator: m.locator.clone(),
                                start: m.start,
                                end: m.end,
                            });
                        }
                    }
                } else {
                    let key = (
                        r.id.clone(),
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                        0usize,
                        0usize,
                    );
                    if seen.insert(key) {
                        list.push(CitationSummary {
                            id: r.id.clone(),
                            hash: r.hash.clone(),
                            ..Default::default()
                        });
                    }
                }
            }
        }
        out.insert(item.id.clone(), list);
    }
    Ok(out)
}

fn pack_mandatory_deltas_for_budget(
    queued: &[MandatoryDelta],
    budget: usize,
) -> (Vec<MandatoryDelta>, Vec<String>, usize) {
    let mut delivered = Vec::new();
    let mut undelivered_ids = Vec::new();
    let mut used = 0usize;
    for (i, d) in queued.iter().enumerate() {
        let need = d.content.chars().count();
        if used + need > budget {
            for rem in &queued[i..] {
                undelivered_ids.push(rem.delta_id.clone());
            }
            break;
        }
        used += need;
        delivered.push(d.clone());
    }
    (delivered, undelivered_ids, used)
}

fn populate_delivery_digest(page: &mut ViewPage, req: &ReadViewRequest, version: &str) {
    if req.include_delivery_digest
        || !req.consumer_id.trim().is_empty()
        || !req.window_id.trim().is_empty()
        || !page.mandatory_deltas.is_empty()
        || !page.covered_delta_ids.is_empty()
        || !page.undelivered_delta_ids.is_empty()
    {
        #[derive(Serialize)]
        struct DigestInput<'a> {
            #[serde(rename = "v")]
            ver: &'a str,
            #[serde(rename = "t")]
            text: &'a str,
            #[serde(rename = "d", skip_serializing_if = "slice_is_empty")]
            deltas: &'a [MandatoryDelta],
        }
        let digest_input = horizon_store::go_json_marshal(&DigestInput {
            ver: version,
            text: &page.text,
            deltas: &page.mandatory_deltas,
        })
        .unwrap_or_default();
        let hash = make_reference("delivery", &digest_input).hash;
        page.payload_digest = hash[..24].to_string();
        page.delivery_id = format!("dlv_{}", &page.payload_digest[..16]);
    }
}

#[allow(clippy::too_many_arguments)]
fn search_item_page(
    s: &ViewState,
    req: &ReadViewRequest,
    mut page: ViewPage,
    version: &str,
    apply_deltas: bool,
    mask_text: bool,
    budget: usize,
    invalidated_set: &HashSet<String>,
    all_deltas: &[MandatoryDelta],
    raw_atts: &[SourceAttachment],
    acked: &HashSet<String>,
) -> ViewResult<ViewPage> {
    let Some(ref search) = s.search else {
        return Err(ViewError::NotFound);
    };
    for item in &search.items {
        if item.id != req.node {
            continue;
        }
        let use_byte_cursor = req.use_byte_cursor || !req.cursor.is_empty();
        let mut byte_offset = 0usize;
        if use_byte_cursor {
            if !req.cursor.is_empty() {
                byte_offset = parse_byte_cursor(&req.cursor)?;
            }
            if byte_offset > item.content.len() {
                return Err(ViewError::InvalidCursor);
            }
        }
        let item_runes: Vec<char> = item.content.chars().collect();
        if !use_byte_cursor && req.offset > item_runes.len() {
            return Err(ViewError::Invalid);
        }

        let slice_plain = |limit: usize| -> ViewResult<(String, usize, usize, bool, Option<usize>)> {
            if use_byte_cursor {
                let (sliced, bs, be, trunc) =
                    slice_utf8_rune_bounded(&item.content, byte_offset, limit)?;
                return Ok((sliced, bs, be, trunc, None));
            }
            let end = item_runes.len().min(req.offset.saturating_add(limit));
            let sliced: String = item_runes[req.offset..end].iter().collect();
            let truncated = end < item_runes.len();
            let next_offset = if truncated { Some(end) } else { None };
            let prefix: String = item_runes[..req.offset].iter().collect();
            let byte_start = prefix.len();
            let byte_end = byte_start + sliced.len();
            Ok((sliced, byte_start, byte_end, truncated, next_offset))
        };

        if !apply_deltas {
            let (sliced, byte_start, byte_end, truncated, next_offset) =
                slice_plain(s.spec.max_characters)?;
            page.text = sliced;
            page.total = item_runes.len();
            page.truncated = truncated;
            page.next = next_offset;
            if use_byte_cursor && truncated {
                page.next_cursor = format!("b1:{byte_end}");
            }
            page.evidence = vec![ViewEvidence {
                handle: item.id.clone(),
                evidence: Evidence {
                    reference: make_reference(&item.id, &item.content),
                    text: page.text.clone(),
                    date: item.created_at.clone(),
                    score: item.score,
                    start: byte_start,
                    end: byte_end,
                    truncated: page.truncated,
                    ..Default::default()
                },
            }];
            return Ok(page);
        }

        if invalidated_set.contains(&item.id) {
            let mut queued_deltas = Vec::new();
            for (i, att) in raw_atts.iter().enumerate() {
                if !acked.contains(&att.attachment_id) {
                    queued_deltas.push(all_deltas[i].clone());
                }
            }
            let (delivered_deltas, undelivered_ids, _) =
                pack_mandatory_deltas_for_budget(&queued_deltas, budget);
            page.text = String::new();
            page.total = 0;
            page.truncated = !undelivered_ids.is_empty();
            page.mandatory_deltas = delivered_deltas;
            page.undelivered_delta_ids = undelivered_ids;
            page.needs_refresh = true;
        } else if raw_atts.is_empty() {
            let (sliced, byte_start, byte_end, truncated, next_offset) =
                slice_plain(s.spec.max_characters)?;
            page.text = sliced;
            page.total = item_runes.len();
            page.truncated = truncated;
            page.next = next_offset;
            if use_byte_cursor && truncated {
                page.next_cursor = format!("b1:{byte_end}");
            }
            page.evidence = vec![ViewEvidence {
                handle: item.id.clone(),
                evidence: Evidence {
                    reference: make_reference(&item.id, &item.content),
                    text: page.text.clone(),
                    date: item.created_at.clone(),
                    score: item.score,
                    start: byte_start,
                    end: byte_end,
                    truncated: page.truncated,
                    ..Default::default()
                },
            }];
        } else {
            let mut node_covered = HashSet::new();
            if byte_offset == 0 && req.offset == 0 {
                let single = std::slice::from_ref(item);
                for att in raw_atts {
                    if attachment_covered_by_items(att, single, &search.sources, mask_text) {
                        node_covered.insert(att.attachment_id.clone());
                    }
                }
            }
            let mut queued_deltas = Vec::new();
            let mut delivered_deltas = Vec::new();
            let mut undelivered_ids = Vec::new();
            let mut sliced = String::new();
            let mut byte_start = 0usize;
            let mut byte_end = 0usize;
            let mut item_truncated = false;
            let mut next_offset = None;

            for _ in 0..=raw_atts.len() {
                queued_deltas.clear();
                for (i, att) in raw_atts.iter().enumerate() {
                    if node_covered.contains(&att.attachment_id)
                        || acked.contains(&att.attachment_id)
                    {
                        continue;
                    }
                    queued_deltas.push(all_deltas[i].clone());
                }
                let used_delta;
                (delivered_deltas, undelivered_ids, used_delta) =
                    pack_mandatory_deltas_for_budget(&queued_deltas, budget);
                let rem_budget = budget.saturating_sub(used_delta);
                if use_byte_cursor {
                    next_offset = None;
                    if rem_budget == 0 {
                        byte_start = byte_offset;
                        if byte_start < item.content.len() {
                            while byte_start > 0 && !item.content.is_char_boundary(byte_start) {
                                byte_start -= 1;
                            }
                        }
                        sliced.clear();
                        byte_end = byte_start;
                        item_truncated = byte_start < item.content.len();
                    } else {
                        (sliced, byte_start, byte_end, item_truncated) =
                            slice_utf8_rune_bounded(&item.content, byte_offset, rem_budget)?;
                    }
                } else {
                    (sliced, byte_start, byte_end, item_truncated, next_offset) =
                        slice_plain(rem_budget)?;
                }

                let mut demoted = false;
                let check_slice = [ViewSearchItem {
                    id: item.id.clone(),
                    content: sliced.clone(),
                    score: item.score,
                    created_at: item.created_at.clone(),
                }];
                for att in raw_atts {
                    if node_covered.contains(&att.attachment_id)
                        && !attachment_covered_by_items(
                            att,
                            &check_slice,
                            &search.sources,
                            mask_text,
                        )
                    {
                        node_covered.remove(&att.attachment_id);
                        demoted = true;
                    }
                }
                if !demoted {
                    break;
                }
            }

            page.text = sliced;
            page.total = item_runes.len();
            page.truncated = item_truncated || !undelivered_ids.is_empty();
            page.next = next_offset;
            if use_byte_cursor && item_truncated {
                page.next_cursor = format!("b1:{byte_end}");
            }
            page.evidence = vec![ViewEvidence {
                handle: item.id.clone(),
                evidence: Evidence {
                    reference: make_reference(&item.id, &item.content),
                    text: page.text.clone(),
                    date: item.created_at.clone(),
                    score: item.score,
                    start: byte_start,
                    end: byte_end,
                    truncated: page.truncated,
                    ..Default::default()
                },
            }];
            page.mandatory_deltas = delivered_deltas;
            page.undelivered_delta_ids = undelivered_ids;
            for att in raw_atts {
                if node_covered.contains(&att.attachment_id) {
                    page.covered_delta_ids.push(att.attachment_id.clone());
                }
            }
            if !queued_deltas.is_empty() {
                page.needs_refresh = true;
            }
        }

        populate_delivery_digest(&mut page, req, version);
        return Ok(page);
    }
    Err(ViewError::NotFound)
}

impl ViewStore {
    pub fn read(&self, req: ReadViewRequest) -> ViewResult<ViewPage> {
        if !req.cursor.is_empty() {
            parse_byte_cursor(&req.cursor)?;
        }
        if req.offset == horizon_store::NEG_USIZE_SENTINEL
            || !horizon_safety::view_string(&req.id, 128)
            || req.node.len() > 256
            || req.consumer_id.len() > 256
            || req.window_id.len() > 256
            || !valid_scope_fields(&req.scope)
            || (!req.use_byte_cursor
                && req.cursor.is_empty()
                && (!req.node.is_empty() || req.offset != 0)
                && req.version.is_empty())
            || (!req.if_version.is_empty()
                && (!req.node.is_empty() || req.offset != 0 || !req.cursor.is_empty()))
            || (!req.source_detail.is_empty()
                && req.source_detail != "full"
                && req.source_detail != "summary")
        {
            return Err(ViewError::Invalid);
        }

        let (s, token, cached_ver) = self.load_arc(&req.id, &req.scope)?;
        let sk = scope_key(s.spec.scope.clone());

        let decode_version_record = |vv: ViewVersionRecord| -> ViewResult<ViewState> {
            let hist_spec: ViewSpec = horizon_store::decode_json_lenient(&vv.spec_json)?;
            let hist_snap: ViewSearchSnapshot =
                horizon_store::decode_json_lenient(&vv.snapshot_json)?;
            Ok(ViewState {
                spec: hist_spec,
                spec_version: vv.spec_version,
                serial: vv.generation,
                seen: String::new(),
                expanded: Vec::new(),
                resume: ViewPosition::default(),
                search: Some(hist_snap),
            })
        };

        let consumer_has_id = !req.consumer_id.trim().is_empty();
        if req.generation > 0 {
            if s.serial == req.generation && s.search.is_some() {
                if !req.version.is_empty() && cached_ver != req.version {
                    return Err(ViewError::stale(
                        "source_replaced",
                        "Requested View snapshot version does not match generation",
                    ));
                }
                return self.read_search_with_mode(
                    &s,
                    &token,
                    &req,
                    consumer_has_id,
                    false,
                    Some(&cached_ver),
                );
            }
            let vv = match self
                .raw
                .get_view_version_by_generation(&req.id, &sk, req.generation)
            {
                Ok(rec) => rec,
                Err(StoreError::ViewVersionNotFound) => self
                    .query_view_version_by_generation_local(&req.id, &sk, req.generation)?,
                Err(e) => return Err(e.into()),
            };
            if !req.version.is_empty() && vv.result_version != req.version {
                return Err(ViewError::stale(
                    "source_replaced",
                    "Requested View snapshot version does not match generation",
                ));
            }
            let target_state = decode_version_record(vv)?;
            return self.read_search_with_mode(
                &target_state,
                &token,
                &req,
                consumer_has_id,
                false,
                None,
            );
        }

        if !req.version.is_empty() {
            if s.search.is_some() && cached_ver == req.version {
                return self.read_search_with_mode(
                    &s,
                    &token,
                    &req,
                    consumer_has_id,
                    false,
                    Some(&cached_ver),
                );
            }
            let vv = match self.raw.get_view_version(&req.id, &sk, &req.version) {
                Ok(rec) => rec,
                Err(StoreError::ViewVersionNotFound) => {
                    self.query_view_version_local(&req.id, &sk, &req.version)?
                }
                Err(e) => return Err(e.into()),
            };
            let target_state = decode_version_record(vv)?;
            return self.read_search_with_mode(
                &target_state,
                &token,
                &req,
                consumer_has_id,
                false,
                None,
            );
        }

        if s.search.is_none() {
            return Err(ViewError::Unbuilt);
        }
        self.read_search_with_mode(&s, &token, &req, true, false, Some(&cached_ver))
    }

    fn mandatory_deltas_context(
        &self,
        s: &ViewState,
        req: &ReadViewRequest,
    ) -> (Vec<MandatoryDelta>, Vec<SourceAttachment>, HashSet<String>) {
        if !self.raw.has_any_attachments() || s.spec.scope.source_ids.is_empty() {
            return (Vec::new(), Vec::new(), HashSet::new());
        }
        let targets = target_sources_for_scope(&s.spec.scope);
        let Ok((raw_atts, _)) = self.raw.list_mandatory_attachments(&targets) else {
            return (Vec::new(), Vec::new(), HashSet::new());
        };
        if raw_atts.is_empty() {
            return (Vec::new(), Vec::new(), HashSet::new());
        }
        let mask_text = req.current_mask == Some(true);
        let mut atts = Vec::with_capacity(raw_atts.len());
        for att in &raw_atts {
            let content = if mask_text && !att.content.is_empty() {
                horizon_safety::mask(&att.content).0
            } else {
                att.content.clone()
            };
            atts.push(MandatoryDelta {
                delta_id: att.attachment_id.clone(),
                record_id: att.record_id.clone(),
                origin_source_id: att.origin_source_id.clone(),
                supersedes_id: att.supersedes_id.clone(),
                is_revocation: att.is_revocation,
                title: att.title.clone(),
                content,
            });
        }
        (atts, raw_atts, HashSet::new())
    }

    fn read_search_with_mode(
        &self,
        s: &ViewState,
        token: &str,
        req: &ReadViewRequest,
        apply_deltas: bool,
        version_gap: bool,
        precomputed_version: Option<&str>,
    ) -> ViewResult<ViewPage> {
        let Some(ref search) = s.search else {
            return Err(ViewError::Unbuilt);
        };
        let (raw, index) = search_source_fence_for_store(&self.raw, &self.directory, &s.spec.scope)?;
        let config_outdated = evaluate_security_and_build_signature_for_store(
            &self.raw,
            s,
            &raw,
            &req.search_policy,
            &req.required_policy_version,
            req.current_mask,
            req.current_build_signature.as_ref(),
        )?;
        let version = match precomputed_version {
            Some(v) if !v.is_empty() => v.to_string(),
            _ => view_handle("search", &search.items),
        };
        if !req.version.is_empty() && req.version != version {
            return Err(ViewError::stale(
                "source_replaced",
                "Requested View snapshot version is no longer current",
            ));
        }

        let mut raw_changed = raw != search.raw_revision;
        if raw_changed && !s.spec.scope.source_ids.is_empty() {
            let (_, before) = self
                .raw
                .heads(&search.raw_revision, s.spec.scope.clone())
                .map_err(map_view_store_error)?;
            let (_, after) = self
                .raw
                .heads(&raw, s.spec.scope.clone())
                .map_err(map_view_store_error)?;
            raw_changed = before != after;
        }

        let spec_ver = s.spec_version.max(1);
        let latest_op = match self
            .raw
            .latest_target_operation(TARGET_VIEW_BUILD, &s.spec.id)
        {
            Ok(Some(op)) => Some(op),
            _ => self.query_latest_target_operation_local(TARGET_VIEW_BUILD, &s.spec.id),
        };

        let mut page = ViewPage {
            spec: s.spec.clone(),
            id: s.spec.id.clone(),
            version: version.clone(),
            revision: token.to_string(),
            raw_revision: search.raw_revision.clone(),
            index_revision: search.index_revision.clone(),
            index_stale: search.index_stale,
            no_evidence: search.no_evidence,
            config_outdated,
            generation: s.serial,
            spec_version: spec_ver,
            needs_refresh: raw_changed || (!search.raw_only && index != search.index_revision),
            version_gap,
            latest_operation: latest_op,
            search_stats: Some(search.stats.clone()),
            ..Default::default()
        };

        let mut active_items = search.items.clone();
        let mut invalidated_set = HashSet::new();
        if apply_deltas && self.raw.has_any_attachments() && !s.spec.scope.source_ids.is_empty() {
            let targets = target_sources_for_scope(&s.spec.scope);
            if let Ok(revoked_map) = self.raw.revoked_attached_records_by_target(&targets) {
                if !revoked_map.is_empty() {
                    let mut filtered = Vec::with_capacity(active_items.len());
                    for item in active_items {
                        if item_cites_any(search.sources.get(&item.id), &revoked_map) {
                            page.invalidated.push(item.id.clone());
                            invalidated_set.insert(item.id);
                            continue;
                        }
                        filtered.push(item);
                    }
                    active_items = filtered;
                    if !page.invalidated.is_empty() {
                        page.needs_refresh = true;
                    }
                }
            }
        }

        let (all_deltas, raw_atts, acked) = if apply_deltas {
            self.mandatory_deltas_context(s, req)
        } else {
            (Vec::new(), Vec::new(), HashSet::new())
        };

        let byte_start = if !req.cursor.is_empty() {
            parse_byte_cursor(&req.cursor)?
        } else {
            0
        };
        let mask_text = req.current_mask == Some(true);
        let budget = if s.spec.max_characters < 1 {
            1200
        } else {
            s.spec.max_characters
        };

        if !req.node.is_empty() {
            return search_item_page(
                s,
                req,
                page,
                &version,
                apply_deltas,
                mask_text,
                budget,
                &invalidated_set,
                &all_deltas,
                &raw_atts,
                &acked,
            );
        }

        let enforce_root_capacity = req.use_byte_cursor
            || !search.delivery_policy_version.is_empty()
            || !req.cursor.is_empty()
            || !raw_atts.is_empty();

        let mut covered_set = HashSet::new();
        if apply_deltas && byte_start == 0 && !raw_atts.is_empty() {
            for att in &raw_atts {
                if attachment_covered_by_items(att, &active_items, &search.sources, mask_text) {
                    covered_set.insert(att.attachment_id.clone());
                }
            }
        }

        let mut queued_deltas = Vec::new();
        let mut delivered_deltas = Vec::new();
        let mut undelivered_ids = Vec::new();
        let mut sliced_items = Vec::new();
        let mut sliced_text = String::new();
        let mut start_b = 0usize;
        let mut end_b = 0usize;
        let mut next_b = 0usize;
        let mut more_bytes = false;

        if enforce_root_capacity {
            for _ in 0..=raw_atts.len() {
                queued_deltas.clear();
                for (i, att) in raw_atts.iter().enumerate() {
                    if covered_set.contains(&att.attachment_id)
                        || acked.contains(&att.attachment_id)
                    {
                        continue;
                    }
                    queued_deltas.push(all_deltas[i].clone());
                }
                let used_delta;
                (delivered_deltas, undelivered_ids, used_delta) =
                    pack_mandatory_deltas_for_budget(&queued_deltas, budget);
                let rem_budget = budget.saturating_sub(used_delta);
                (
                    sliced_items,
                    sliced_text,
                    start_b,
                    end_b,
                    next_b,
                    more_bytes,
                ) = slice_search_items_window(&active_items, byte_start, rem_budget)?;
                let mut demoted = false;
                for att in &raw_atts {
                    if covered_set.contains(&att.attachment_id)
                        && !attachment_covered_by_items(
                            att,
                            &sliced_items,
                            &search.sources,
                            mask_text,
                        )
                    {
                        covered_set.remove(&att.attachment_id);
                        demoted = true;
                    }
                }
                if !demoted {
                    break;
                }
            }
        } else {
            for (i, att) in raw_atts.iter().enumerate() {
                if !covered_set.contains(&att.attachment_id) && !acked.contains(&att.attachment_id) {
                    queued_deltas.push(all_deltas[i].clone());
                }
            }
        }

        if !queued_deltas.is_empty() {
            page.needs_refresh = true;
        }
        for att in &raw_atts {
            if covered_set.contains(&att.attachment_id) {
                page.covered_delta_ids.push(att.attachment_id.clone());
            }
        }

        if !req.if_version.is_empty()
            && req.if_version == version
            && queued_deltas.is_empty()
            && page.invalidated.is_empty()
        {
            page.not_modified = true;
            return Ok(page);
        }
        if req.offset != 0 {
            return Err(ViewError::Invalid);
        }

        let target_summary_items = if enforce_root_capacity {
            &sliced_items
        } else {
            &active_items
        };
        let summaries = build_citation_summaries(
            &self.raw,
            &search.raw_revision,
            target_summary_items,
            &search.sources,
        )?;
        let detail = if req.source_detail.is_empty() {
            "full"
        } else {
            req.source_detail.as_str()
        };

        page.total = active_items.len();
        if enforce_root_capacity {
            if detail == "full" {
                let mut filtered_sources = BTreeMap::new();
                for item in &sliced_items {
                    if let Some(sr) = search.sources.get(&item.id) {
                        filtered_sources.insert(item.id.clone(), sr.clone());
                    }
                }
                page.sources = filtered_sources;
            }
            page.search_items = sliced_items;
            page.citation_summaries = summaries;
            page.mandatory_deltas = delivered_deltas;
            page.undelivered_delta_ids = undelivered_ids;
            page.text = sliced_text.clone();
            page.truncated = more_bytes
                || !page.undelivered_delta_ids.is_empty()
                || (req.cursor.is_empty() && search.truncated);
            if more_bytes {
                page.next_cursor = format!("b1:{next_b}");
            }
            if !req.cursor.is_empty() {
                let joined_full = active_items
                    .iter()
                    .map(|it| it.content.as_str())
                    .collect::<Vec<_>>()
                    .join("\n\n");
                let handle = if active_items.len() == 1 {
                    active_items[0].id.clone()
                } else {
                    s.spec.id.clone()
                };
                page.evidence = vec![ViewEvidence {
                    handle: handle.clone(),
                    evidence: Evidence {
                        reference: make_reference(&handle, &joined_full),
                        text: sliced_text,
                        start: start_b,
                        end: end_b,
                        truncated: page.truncated,
                        ..Default::default()
                    },
                }];
            }
        } else {
            page.text = active_items
                .iter()
                .map(|it| it.content.as_str())
                .collect::<Vec<_>>()
                .join("\n\n");
            page.search_items = active_items;
            page.citation_summaries = summaries;
            if detail == "full" {
                page.sources = search.sources.clone();
            }
        }

        populate_delivery_digest(&mut page, req, &version);
        Ok(page)
    }

    pub fn stage_register_search<F>(
        &self,
        mut req: RegisterViewRequest,
        build: F,
    ) -> ViewResult<StagedView>
    where
        F: FnMut(&ViewSpec) -> ViewResult<ViewSearchSnapshot>,
    {
        if req.spec.source.is_empty() {
            req.spec.source = "search".to_string();
        }
        if req.spec.source != "search" {
            return Err(ViewError::Invalid);
        }
        self.stage_search_impl(req, false, build)
    }

    pub fn stage_build_search<F>(
        &self,
        mut req: RegisterViewRequest,
        allow_spec_update: bool,
        build: F,
    ) -> ViewResult<StagedView>
    where
        F: FnMut(&ViewSpec) -> ViewResult<ViewSearchSnapshot>,
    {
        if req.spec.source.is_empty() {
            req.spec.source = "search".to_string();
        }
        if req.spec.source != "search" {
            return Err(ViewError::Invalid);
        }
        self.stage_search_impl(req, allow_spec_update, build)
    }

    pub fn stage_refresh_search<F>(
        &self,
        req: RefreshViewRequest,
        build: F,
    ) -> ViewResult<StagedView>
    where
        F: FnMut(&ViewSpec) -> ViewResult<ViewSearchSnapshot>,
    {
        if !horizon_safety::view_string(&req.id, 128) || !valid_scope_fields(&req.scope) {
            return Err(ViewError::Invalid);
        }
        let (s, token) = self.load(&req.id, &req.scope)?;
        if !req.expected_revision.is_empty() && token != req.expected_revision {
            return Err(ViewError::Conflict);
        }
        self.stage_search_impl(
            RegisterViewRequest {
                spec: s.spec,
                expected_revision: token,
                receipt: None,
            },
            false,
            build,
        )
    }

    pub fn register_search<F>(
        &self,
        mut req: RegisterViewRequest,
        build: F,
    ) -> ViewResult<RegisteredView>
    where
        F: FnMut(&ViewSpec) -> ViewResult<ViewSearchSnapshot>,
    {
        if req.spec.source.is_empty() {
            req.spec.source = "search".to_string();
        }
        if req.spec.source != "search" {
            return Err(ViewError::Invalid);
        }
        self.register_impl(req, false, build)
    }

    pub fn build_search<F>(
        &self,
        mut req: RegisterViewRequest,
        allow_spec_update: bool,
        build: F,
    ) -> ViewResult<RegisteredView>
    where
        F: FnMut(&ViewSpec) -> ViewResult<ViewSearchSnapshot>,
    {
        if req.spec.source.is_empty() {
            req.spec.source = "search".to_string();
        }
        if req.spec.source != "search" {
            return Err(ViewError::Invalid);
        }
        self.register_impl(req, allow_spec_update, build)
    }

    pub fn refresh_search<F>(
        &self,
        req: RefreshViewRequest,
        build: F,
    ) -> ViewResult<RegisteredView>
    where
        F: FnMut(&ViewSpec) -> ViewResult<ViewSearchSnapshot>,
    {
        if !horizon_safety::view_string(&req.id, 128) || !valid_scope_fields(&req.scope) {
            return Err(ViewError::Invalid);
        }
        let (s, token) = self.load(&req.id, &req.scope)?;
        if !req.expected_revision.is_empty() && token != req.expected_revision {
            return Err(ViewError::Conflict);
        }
        self.register_impl(
            RegisterViewRequest {
                spec: s.spec,
                expected_revision: token,
                receipt: None,
            },
            false,
            build,
        )
    }

    fn register_impl<F>(
        &self,
        mut req: RegisterViewRequest,
        allow_spec_update: bool,
        mut build: F,
    ) -> ViewResult<RegisteredView>
    where
        F: FnMut(&ViewSpec) -> ViewResult<ViewSearchSnapshot>,
    {
        if self.readonly {
            return Err(ViewError::ReadOnly);
        }
        normalize_new_view_spec(&mut req.spec)?;
        let mut cached_built: Option<ViewSearchSnapshot> = None;
        for _ in 0..3 {
            let staged = self.stage_search_impl(req.clone(), allow_spec_update, |spec| {
                if let Some(ref prev) = cached_built {
                    Ok(prev.clone())
                } else {
                    build(spec)
                }
            })?;
            if staged.already_committed {
                return Ok(staged.view);
            }
            cached_built = staged.state.search.clone();
            let mut conn = self.db.lock_conn()?;
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            match staged.commit_publish_tx(&tx, "", 0) {
                Ok(rv) => {
                    tx.commit()?;
                    return Ok(rv);
                }
                Err(save_err) => {
                    drop(tx);
                    if !req.expected_revision.is_empty() || !save_err.is_conflict() {
                        return Err(save_err);
                    }
                }
            }
        }
        Err(ViewError::Conflict)
    }

    fn next_generation(&self, view_id: &str, scope: &Scope, current_serial: i64) -> i64 {
        let sk = scope_key(scope.clone());
        let store_max = self.raw.max_view_generation(view_id, &sk).unwrap_or(0);
        let local_max = self.query_max_view_generation_local(view_id, &sk);
        current_serial.max(store_max).max(local_max) + 1
    }

    fn build_search_snapshot<F>(
        &self,
        spec: &ViewSpec,
        mut build: F,
    ) -> ViewResult<ViewSearchSnapshot>
    where
        F: FnMut(&ViewSpec) -> ViewResult<ViewSearchSnapshot>,
    {
        let (raw, index) = search_source_fence_for_store(&self.raw, &self.directory, &spec.scope)?;
        let mut snapshot = build(spec)?;
        if snapshot.index_revision.is_empty() {
            snapshot.index_revision = index;
        }
        if snapshot.raw_revision.is_empty() {
            snapshot.raw_revision = raw;
        }
        let mut seen = HashSet::new();
        for item in &snapshot.items {
            if !horizon_safety::view_string(&item.id, 256) || !seen.insert(item.id.clone()) {
                return Err(ViewError::Invalid);
            }
            if snapshot.sources.get(&item.id).is_none_or(|v| v.is_empty()) {
                snapshot.sources.insert(
                    item.id.clone(),
                    vec![Reference {
                        id: item.id.clone(),
                        hash: String::new(),
                    }],
                );
            }
        }
        self.resolve_search_sources(&spec.scope, &mut snapshot)?;
        Ok(snapshot)
    }

    fn resolve_search_sources(
        &self,
        scope: &Scope,
        snapshot: &mut ViewSearchSnapshot,
    ) -> ViewResult<()> {
        let mut ids = Vec::new();
        let mut seen = HashSet::new();
        let mut unversioned = HashSet::new();
        for item in &snapshot.items {
            if let Some(refs) = snapshot.sources.get(&item.id) {
                for r in refs {
                    if seen.insert(r.id.clone()) {
                        ids.push(r.id.clone());
                    }
                    if r.hash.is_empty() {
                        unversioned.insert(r.id.clone());
                    }
                }
            }
        }

        let mut resolved: HashMap<String, Reference> = HashMap::new();
        for chunk in ids.chunks(200) {
            let items =
                load_evidence(&self.raw, &snapshot.raw_revision, scope.clone(), chunk)?;
            if items.len() != chunk.len() {
                return Err(ViewError::stale(
                    "source_replaced",
                    "Cited source record is missing or replaced",
                ));
            }
            let mut unknown = Vec::new();
            for ev in items {
                if unversioned.contains(&ev.reference.id) {
                    unknown.push(ev.reference.id.clone());
                }
                resolved.insert(ev.reference.id.clone(), ev.reference);
            }
            if !unknown.is_empty() {
                let replaced = self.raw.replaced_ids(&snapshot.raw_revision, &unknown)?;
                if !replaced.is_empty() {
                    return Err(ViewError::stale(
                        "source_replaced",
                        "Cited source record was replaced",
                    ));
                }
            }
        }

        for item in &snapshot.items {
            if let Some(refs) = snapshot.sources.get_mut(&item.id) {
                for r in refs {
                    let current = resolved.get(&r.id).cloned().unwrap_or_default();
                    if !r.hash.is_empty() && r.hash != current.hash {
                        return Err(ViewError::stale(
                            "source_replaced",
                            "Cited source record version changed",
                        ));
                    }
                    *r = current;
                }
            }
        }
        Ok(())
    }

    fn finalize_staged_view(&self, s: ViewState, prev_token: String) -> ViewResult<StagedView> {
        let state_json = horizon_store::go_json_marshal(&s)?;
        if state_json.len() > view_state_limit(&s) {
            return Err(ViewError::Invalid);
        }
        let token = make_reference("view", &state_json).hash;
        let spec_json = horizon_store::go_json_marshal(&s.spec)?;
        let snap_ref = s.search.as_ref().expect("search set");
        let snapshot_json = horizon_store::go_json_marshal(snap_ref)?;
        let manifest =
            build_dependency_manifest(&self.raw, &self.directory, &s.spec, Some(snap_ref))?;
        let manifest_json = horizon_store::go_json_marshal(&manifest)?;
        let result_version = view_handle("search", &snap_ref.items);
        let view = s.registered(&token);
        let generation = s.serial;
        let spec_version = s.spec_version;

        Ok(StagedView {
            view,
            already_committed: false,
            token,
            prev_token,
            state_json,
            spec_json,
            snapshot_json,
            manifest,
            manifest_json,
            result_version,
            generation,
            spec_version,
            state: s,
            raw: self.raw.clone(),
            directory: self.directory.clone(),
        })
    }

    fn stage_search_impl<F>(
        &self,
        mut req: RegisterViewRequest,
        allow_spec_update: bool,
        build: F,
    ) -> ViewResult<StagedView>
    where
        F: FnMut(&ViewSpec) -> ViewResult<ViewSearchSnapshot>,
    {
        if self.readonly {
            return Err(ViewError::ReadOnly);
        }
        normalize_new_view_spec(&mut req.spec)?;
        let (mut s, token) = match self.load_raw(&req.spec.id) {
            Ok(pair) => pair,
            Err(ViewError::NotFound) => {
                if !req.expected_revision.is_empty() {
                    return Err(ViewError::Conflict);
                }
                (
                    ViewState {
                        spec: req.spec.clone(),
                        spec_version: 1,
                        ..Default::default()
                    },
                    String::new(),
                )
            }
            Err(e) => return Err(e),
        };
        if !req.expected_revision.is_empty() && req.expected_revision != token {
            return Err(ViewError::Conflict);
        }
        let spec_changed = !token.is_empty() && s.spec != req.spec;
        if !token.is_empty() && !allow_spec_update {
            if scope_key(s.spec.scope.clone()) != scope_key(req.spec.scope.clone()) {
                return Err(ViewError::NotFound);
            }
            if !spec_changed {
                if req.expected_revision.is_empty() && s.search.is_some() {
                    return Ok(StagedView {
                        view: s.registered(&token),
                        already_committed: true,
                        prev_token: token.clone(),
                        token,
                        state_json: String::new(),
                        spec_json: String::new(),
                        snapshot_json: String::new(),
                        manifest: DependencyManifest::default(),
                        manifest_json: String::new(),
                        result_version: String::new(),
                        generation: s.serial,
                        spec_version: s.spec_version.max(1),
                        state: s,
                        raw: self.raw.clone(),
                        directory: self.directory.clone(),
                    });
                }
            } else if req.expected_revision.is_empty() {
                return Err(ViewError::Conflict);
            }
        }

        let built = self.build_search_snapshot(&req.spec, build)?;
        let mut spec_ver = s.spec_version.max(1);
        if token.is_empty() {
            spec_ver = 1;
        } else if allow_spec_update && spec_changed {
            spec_ver += 1;
        }
        s.spec = req.spec;
        s.spec_version = spec_ver;
        s.seen.clear();
        s.resume = ViewPosition::default();
        s.expanded.clear();
        s.serial = self.next_generation(&s.spec.id, &s.spec.scope, s.serial);
        s.search = Some(built);

        self.finalize_staged_view(s, token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::open_views;
    use crate::types::ListViewsRequest;
    use horizon_store::{encode_record, open_unified, PutRequest, RecordValue};
    use std::fs;
    use std::sync::Arc;

    fn seed_note(store: &Store, id: &str, text: &str) -> Reference {
        let val = RecordValue {
            id: id.to_string(),
            kind: "note".to_string(),
            title: "Note".to_string(),
            content: text.to_string(),
            scope: "global".to_string(),
            state: "active".to_string(),
            signals: 1,
            version: 1,
            created_at: "2026-10-19T00:00:00Z".to_string(),
            updated_at: "2026-10-19T00:00:00Z".to_string(),
            ..Default::default()
        };
        let upsert = encode_record(&val, text);
        let rref = make_reference(id, &upsert.record_json);
        store
            .put(PutRequest {
                upsert: vec![upsert],
                ..Default::default()
            })
            .unwrap();
        rref
    }

    #[test]
    fn test_register_read_byte_cursor_fences_and_historical_generations() {
        let dir = std::env::temp_dir().join(format!("hz-view-search-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let raw = open_unified(&dir, false).unwrap();
        let v = open_views(&raw, &dir, false).unwrap();

        let ref1 = seed_note(&raw, "rec-1", "Original source material");
        let utf8_body = "精确选择内容第一段。".repeat(20); // 200 CJK runes, multi-byte UTF-8
        let utf8_part2 = "第二段补充证据。".repeat(20);

        let req = RegisterViewRequest {
            spec: ViewSpec {
                id: "v-search".to_string(),
                task: "  summarize findings  ".to_string(),
                max_characters: 80,
                source: "search".to_string(),
                ..Default::default()
            },
            expected_revision: String::new(),
            receipt: None,
        };

        let mut sources = BTreeMap::new();
        sources.insert("item-1".to_string(), vec![ref1.clone()]);
        sources.insert("item-2".to_string(), vec![ref1.clone()]);

        let rv1 = v
            .register_search(req.clone(), |_spec| {
                Ok(ViewSearchSnapshot {
                    delivery_policy_version: CURRENT_DELIVERY_POLICY_VERSION.to_string(),
                    built_mask: false,
                    build_signature: "sig-v1".to_string(),
                    items: vec![
                        ViewSearchItem {
                            id: "item-1".to_string(),
                            content: utf8_body.clone(),
                            score: 0.95,
                            created_at: "2026-10-19T00:00:00Z".to_string(),
                        },
                        ViewSearchItem {
                            id: "item-2".to_string(),
                            content: utf8_part2.clone(),
                            score: 0.85,
                            created_at: "2026-10-19T00:00:00Z".to_string(),
                        },
                    ],
                    sources: sources.clone(),
                    ..Default::default()
                })
            })
            .expect("register_search gen 1");
        assert_eq!(rv1.generation, 1);
        assert_eq!(rv1.spec.task, "summarize findings");
        assert_eq!(rv1.spec.max_items, 6);
        assert!(!rv1.version.is_empty());

        // No-op register_search must not rebuild when expected_revision is empty and spec matches.
        let rv_noop = v
            .register_search(req.clone(), |_spec| {
                panic!("builder should not run on idempotent register_search");
            })
            .expect("noop register_search");
        assert_eq!(rv_noop.revision, rv1.revision);
        assert_eq!(rv_noop.generation, 1);

        // Root b1:<offset> byte cursor pagination reassembles full multi-item UTF-8 text without loss!
        let mut cursor = String::new();
        let mut pages = Vec::new();
        loop {
            let page = v
                .read(ReadViewRequest {
                    id: "v-search".to_string(),
                    cursor: cursor.clone(),
                    use_byte_cursor: true,
                    include_delivery_digest: true,
                    ..Default::default()
                })
                .expect("read byte cursor page");
            assert!(!page.delivery_id.is_empty());
            assert!(page.delivery_id.starts_with("dlv_"));
            assert_eq!(page.payload_digest.len(), 24);
            pages.push(page.text.clone());
            if page.next_cursor.is_empty() {
                assert!(!page.truncated);
                break;
            }
            assert!(page.truncated);
            cursor = page.next_cursor;
        }
        assert!(pages.len() >= 4);

        // Invalid cursors are rejected with InvalidCursor.
        for bad_cur in ["bad", "b1:", "b1:-5", "b1:99999999"] {
            let err = v
                .read(ReadViewRequest {
                    id: "v-search".to_string(),
                    cursor: bad_cur.to_string(),
                    ..Default::default()
                })
                .unwrap_err();
            assert!(err.is_invalid_cursor(), "expected InvalidCursor for {bad_cur}");
        }

        // Security fences: policy_version, mask_upgraded, config_outdated, unauthorized.
        let err_pol = v
            .read(ReadViewRequest {
                id: "v-search".to_string(),
                required_policy_version: "search-delivery/999".to_string(),
                ..Default::default()
            })
            .unwrap_err();
        assert_eq!(err_pol.stale_reason(), Some("policy_version"));

        let err_mask = v
            .read(ReadViewRequest {
                id: "v-search".to_string(),
                current_mask: Some(true),
                ..Default::default()
            })
            .unwrap_err();
        assert_eq!(err_mask.stale_reason(), Some("mask_upgraded"));

        let outdated_page = v
            .read(ReadViewRequest {
                id: "v-search".to_string(),
                current_build_signature: Some(Arc::new(|_spec| "sig-v2".to_string())),
                ..Default::default()
            })
            .expect("config_outdated is soft warning");
        assert!(outdated_page.config_outdated);

        let err_unauth = v
            .read(ReadViewRequest {
                id: "v-search".to_string(),
                scope: Scope {
                    workspace_id: Some("ws-other".to_string()),
                    ..Default::default()
                },
                ..Default::default()
            })
            .unwrap_err();
        assert_eq!(err_unauth.stale_reason(), Some("unauthorized"));

        // Publish generation 2 via refresh_search, then verify historical generation 1 read!
        let rv2 = v
            .refresh_search(
                RefreshViewRequest {
                    id: "v-search".to_string(),
                    scope: Scope::default(),
                    expected_revision: rv1.revision.clone(),
                },
                |_spec| {
                    let mut src2 = BTreeMap::new();
                    src2.insert("item-gen2".to_string(), vec![ref1.clone()]);
                    Ok(ViewSearchSnapshot {
                        delivery_policy_version: CURRENT_DELIVERY_POLICY_VERSION.to_string(),
                        built_mask: true,
                        build_signature: "sig-v2".to_string(),
                        items: vec![ViewSearchItem {
                            id: "item-gen2".to_string(),
                            content: "Generation two updated answer.".to_string(),
                            score: 1.0,
                            created_at: "2026-10-20T00:00:00Z".to_string(),
                        }],
                        sources: src2,
                        ..Default::default()
                    })
                },
            )
            .expect("refresh_search gen 2");
        assert_eq!(rv2.generation, 2);

        // Historical read of generation 1 returns generation 1's snapshot!
        let hist1 = v
            .read(ReadViewRequest {
                id: "v-search".to_string(),
                generation: 1,
                ..Default::default()
            })
            .expect("historical generation 1 read");
        assert_eq!(hist1.generation, 1);
        assert_eq!(hist1.version, rv1.version);
        assert!(hist1.text.starts_with("精确选择"));

        // Latest read returns generation 2's snapshot!
        let cur2 = v
            .read(ReadViewRequest {
                id: "v-search".to_string(),
                current_mask: Some(true),
                ..Default::default()
            })
            .expect("generation 2 read with mask=true");
        assert_eq!(cur2.generation, 2);
        assert_eq!(cur2.text, "Generation two updated answer.");

        // List with enrich_product_metadata and list_versions.
        let listed = v
            .list(ListViewsRequest {
                all_scopes: true,
                enrich_product_metadata: true,
                current_mask: Some(true),
                ..Default::default()
            })
            .expect("list views");
        assert_eq!(listed.views.len(), 1);
        assert_eq!(listed.views[0].fence_blocked, Some(false));
        assert_eq!(listed.views[0].needs_refresh, Some(false));

        let versions = v
            .list_versions("v-search", Scope::default())
            .expect("list_versions");
        assert_eq!(versions.versions.len(), 2);
        assert_eq!(versions.versions[0].generation, 2);
        assert_eq!(versions.versions[1].generation, 1);

        // Deleting cited source record triggers Stale("source_replaced") security fence on both generations!
        raw.put(PutRequest {
            delete: vec![ref1.id.clone()],
            ..Default::default()
        })
        .unwrap();
        let err_deleted = v
            .read(ReadViewRequest {
                id: "v-search".to_string(),
                ..Default::default()
            })
            .unwrap_err();
        assert_eq!(err_deleted.stale_reason(), Some("source_replaced"));

        let err_hist_deleted = v
            .read(ReadViewRequest {
                id: "v-search".to_string(),
                generation: 1,
                ..Default::default()
            })
            .unwrap_err();
        assert_eq!(err_hist_deleted.stale_reason(), Some("source_replaced"));

        v.close().unwrap();
        raw.close().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_node_pagination_dirty_polling_concurrent_cas_and_oversized_guard() {
        let dir = std::env::temp_dir().join(format!("hz-view-parity-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let raw = horizon_store::open(&dir, false).unwrap();
        let v = open_views(&raw, &dir, false).unwrap();

        let _old_ref = seed_note(&raw, "r", "old");
        let cur_ref = seed_note(&raw, "r", "current");
        let large_text = "精确选择。".repeat(3000);

        let reg = v
            .register_search(
                RegisterViewRequest {
                    spec: ViewSpec {
                        id: "selected".to_string(),
                        task: "task".to_string(),
                        max_characters: 256,
                        source: "search".to_string(),
                        ..Default::default()
                    },
                    expected_revision: String::new(),
                    receipt: None,
                },
                |_spec| {
                    let mut src = BTreeMap::new();
                    src.insert("selected-excerpt".to_string(), vec![cur_ref.clone()]);
                    Ok(ViewSearchSnapshot {
                        items: vec![ViewSearchItem {
                            id: "selected-excerpt".to_string(),
                            content: large_text.clone(),
                            score: 1.0,
                            created_at: String::new(),
                        }],
                        sources: src,
                        ..Default::default()
                    })
                },
            )
            .unwrap();

        let root_page = v
            .read(ReadViewRequest {
                id: "selected".to_string(),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(root_page.text, large_text);

        // Node rune offset pagination reassembles exact text.
        let mut assembled = String::new();
        let mut offset = 0usize;
        loop {
            let part = v
                .read(ReadViewRequest {
                    id: "selected".to_string(),
                    node: "selected-excerpt".to_string(),
                    offset,
                    version: root_page.version.clone(),
                    ..Default::default()
                })
                .unwrap();
            assembled.push_str(&part.text);
            match part.next {
                Some(next_off) => offset = next_off,
                None => break,
            }
        }
        assert_eq!(assembled, large_text);

        // Node b1: byte cursor pagination also reassembles exact text.
        let mut byte_assembled = String::new();
        let mut bcur = String::new();
        loop {
            let part = v
                .read(ReadViewRequest {
                    id: "selected".to_string(),
                    node: "selected-excerpt".to_string(),
                    cursor: bcur.clone(),
                    use_byte_cursor: true,
                    ..Default::default()
                })
                .unwrap();
            byte_assembled.push_str(&part.text);
            if part.next_cursor.is_empty() {
                break;
            }
            bcur = part.next_cursor;
        }
        assert_eq!(byte_assembled, large_text);

        // Oversized (> 32 MiB) refresh must fail and preserve original snapshot.
        let oversized_err = v
            .refresh_search(
                RefreshViewRequest {
                    id: "selected".to_string(),
                    scope: Scope::default(),
                    expected_revision: reg.revision.clone(),
                },
                |_spec| {
                    let mut src = BTreeMap::new();
                    src.insert("selected-excerpt".to_string(), vec![cur_ref.clone()]);
                    Ok(ViewSearchSnapshot {
                        items: vec![ViewSearchItem {
                            id: "selected-excerpt".to_string(),
                            content: "x".repeat(crate::store::MAX_SEARCH_VIEW_STATE_BYTES),
                            score: 1.0,
                            created_at: String::new(),
                        }],
                        sources: src,
                        ..Default::default()
                    })
                },
            )
            .unwrap_err();
        assert!(oversized_err.is_invalid());

        // Unrelated write marks needs_refresh=true and IfVersion returns not_modified=true, surviving prior replacement of "r"!
        seed_note(&raw, "unrelated", "new unrelated note");
        let poll = v
            .read(ReadViewRequest {
                id: "selected".to_string(),
                if_version: root_page.version.clone(),
                ..Default::default()
            })
            .unwrap();
        assert!(poll.not_modified);
        assert!(poll.needs_refresh);
        assert!(poll.text.is_empty());

        // Concurrent refresh with same expected_revision accepts strictly ONE winner.
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let mut handles = Vec::new();
        for _ in 0..2 {
            let v_clone = v.clone();
            let rev_clone = reg.revision.clone();
            let ref_clone = cur_ref.clone();
            let bar_clone = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                v_clone.refresh_search(
                    RefreshViewRequest {
                        id: "selected".to_string(),
                        scope: Scope::default(),
                        expected_revision: rev_clone,
                    },
                    |_spec| {
                        bar_clone.wait();
                        let mut src = BTreeMap::new();
                        src.insert("selected-excerpt".to_string(), vec![ref_clone.clone()]);
                        Ok(ViewSearchSnapshot {
                            items: vec![ViewSearchItem {
                                id: "selected-excerpt".to_string(),
                                content: "concurrent-winner".to_string(),
                                score: 1.0,
                                created_at: String::new(),
                            }],
                            sources: src,
                            ..Default::default()
                        })
                    },
                )
            }));
        }
        let mut wins = 0;
        let mut conflicts = 0;
        for h in handles {
            match h.join().unwrap() {
                Ok(_) => wins += 1,
                Err(e) if e.is_conflict() => conflicts += 1,
                Err(other) => panic!("unexpected concurrent refresh error: {other}"),
            }
        }
        assert_eq!(wins, 1);
        assert_eq!(conflicts, 1);

        let after_race = v
            .read(ReadViewRequest {
                id: "selected".to_string(),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(after_race.generation, 2);
        assert_eq!(after_race.text, "concurrent-winner");

        // Actual replacement of "r" after snapshot invalidates with source_replaced.
        seed_note(&raw, "r", "changed after snapshot");
        let stale_err = v
            .read(ReadViewRequest {
                id: "selected".to_string(),
                ..Default::default()
            })
            .unwrap_err();
        assert_eq!(stale_err.stale_reason(), Some("source_replaced"));

        v.close().unwrap();
        raw.close().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }
}
