use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use axum::extract::Request;
use axum::response::Response;
use horizon_llm::CallContext;
use horizon_safety::collapse_space;
use horizon_store::{
    load_evidence, scope_key, Reference, Scope, SourceAttachment,
};
use horizon_view::{
    BuildSignatureFn, RefreshViewRequest, ViewError, ViewSearchSnapshot, ViewSpec,
    CURRENT_DELIVERY_POLICY_VERSION,
};
use serde::Deserialize;
use serde_json::Value as JsonValue;
use sha2::{Digest, Sha256};

use crate::error::{view_error, WorkspaceError};
use crate::intel_bridge::{ConsolidateRequest, Message, RetrieveError, RetrieveView};
use crate::items::{block_id, SearchItem};
use crate::metrics::ROUTE_OTHER;
use crate::operations::{
    check_op_runner_healthy, op_runner_from_ctx, with_step_kind_override,
};
use crate::registry::UserEntry;
use crate::server::{ConsolidationMode, Server, MAX_CONSOLIDATE_CALLS};
use crate::v1_records::ViewOwner;
use crate::views::{decode_view_request, ViewCallOutput};

pub fn item_covers_mandatory_attachment(
    att: &SourceAttachment,
    items: &[SearchItem],
    sources: &BTreeMap<String, Vec<Reference>>,
) -> bool {
    let needle = att.content.trim();
    if needle.is_empty() {
        return false;
    }
    let collapsed_needle = collapse_space(needle);
    for item in items {
        let cited = sources
            .get(&item.id)
            .map(|refs| {
                refs.iter().any(|r| {
                    r.id == att.record_id
                        && (att.record_hash.is_empty()
                            || r.hash.is_empty()
                            || r.hash == att.record_hash)
                })
            })
            .unwrap_or(false);
        if !cited {
            continue;
        }
        if item.content.contains(needle)
            || (!collapsed_needle.is_empty()
                && collapse_space(&item.content).contains(&collapsed_needle))
        {
            return true;
        }
    }
    false
}

impl Server {
    pub fn build_signature_fn(self: &Arc<Self>) -> BuildSignatureFn {
        let me = Arc::clone(self);
        Arc::new(move |spec: &ViewSpec| me.current_build_signature(spec))
    }

    pub fn build_search_snapshot(
        self: &Arc<Self>,
        ctx: &CallContext,
        user: &Arc<UserEntry>,
        spec: &ViewSpec,
        recent: &[Message],
    ) -> Result<ViewSearchSnapshot, WorkspaceError> {
        let runner = op_runner_from_ctx(ctx);
        if !spec.scope.source_ids.is_empty() {
            if !self.aml_compat {
                self.prepare_view_build_sources(ctx, user, spec)?;
                check_op_runner_healthy(runner.as_deref())?;
            }
            let (items, view) = if !self.aml_compat {
                self.execute_source_search_with_limits(
                    ctx,
                    user,
                    spec.scope.clone(),
                    &spec.task,
                    recent,
                    self.effective_spec_top_k(spec),
                    spec.max_characters,
                    spec.max_candidates,
                )?
            } else {
                self.execute_source_search_with_limits(
                    ctx,
                    user,
                    spec.scope.clone(),
                    &spec.task,
                    recent,
                    spec.top_k,
                    0,
                    0,
                )?
            };
            check_op_runner_healthy(runner.as_deref())?;
            return Ok(self.view_search_snapshot_with_user(Some(user), spec, items, &view));
        }

        let (items, view) = if !self.aml_compat {
            self.execute_unscoped_search_with_limits(
                ctx,
                user,
                &spec.task,
                recent,
                self.effective_spec_top_k(spec),
                spec.max_characters,
                spec.max_candidates,
            )?
        } else {
            self.execute_unscoped_search_with_limits(
                ctx,
                user,
                &spec.task,
                recent,
                spec.top_k,
                0,
                0,
            )?
        };
        check_op_runner_healthy(runner.as_deref())?;
        Ok(self.view_search_snapshot_with_user(Some(user), spec, items, &view))
    }

    pub fn prepare_view_build_sources(
        &self,
        ctx: &CallContext,
        user: &Arc<UserEntry>,
        spec: &ViewSpec,
    ) -> Result<(), WorkspaceError> {
        let scope = &spec.scope;
        let small = user.agent().can_complete_small_source_for_view(
            ctx,
            scope,
            spec.max_characters,
            spec.max_candidates,
        )?;
        if small || !self.timelines {
            return Ok(());
        }

        let mut prep_set = HashSet::new();
        let mut prep_targets = Vec::with_capacity(scope.source_ids.len());
        for sid in &scope.source_ids {
            if prep_set.contains(sid) {
                continue;
            }
            let src = user.agent().get_source(sid)?;
            if src.spec.kind == "memory_model" || !src.spec.synthetic_origin.is_empty() {
                continue;
            }
            prep_set.insert(sid.clone());
            prep_targets.push(sid.clone());
        }
        if prep_targets.is_empty() {
            return Ok(());
        }

        if let Some(runner) = op_runner_from_ctx(ctx) {
            let mut initial = BTreeMap::new();
            for sid in &prep_targets {
                if let Ok(wm) = user.agent().source_settled_watermark(sid) {
                    if !wm.is_empty() {
                        initial.insert(sid.clone(), wm);
                    }
                }
            }
            let _ = runner.record_settled_watermarks(&initial);
        }

        let _sched_hold = self.sched.as_ref().map(|s| s.hold(user.key()));
        let tenant_scope = Scope {
            workspace_id: scope.workspace_id.clone(),
            session_id: scope.session_id.clone(),
            source_ids: Vec::new(),
        };
        let mut folded_total = 0usize;
        for _batch in 0..MAX_CONSOLIDATE_CALLS {
            let mut any_ready = false;
            for sid in &prep_targets {
                let src = user.agent().get_source(sid)?;
                if src.ready > 0 {
                    any_ready = true;
                }
            }
            if !any_ready {
                break;
            }
            let e_ctx = with_step_kind_override(ctx, "consolidate");
            let res = self.consolidate_once(
                &e_ctx,
                user,
                ConsolidateRequest {
                    scope: tenant_scope.clone(),
                    target_source_ids: prep_targets.clone(),
                    max_batches: 1,
                    defer_links: self.mode == ConsolidationMode::Background,
                    ..Default::default()
                },
            )?;
            folded_total += res.folded;
            if let Some(runner) = op_runner_from_ctx(ctx) {
                let mut updates = BTreeMap::new();
                for sid in &prep_targets {
                    if let Ok(wm) = user.agent().source_settled_watermark(sid) {
                        if !wm.is_empty() {
                            updates.insert(sid.clone(), wm);
                        }
                    }
                }
                let _ = runner.record_settled_watermarks(&updates);
            }
            if res.folded == 0 || res.remaining == 0 {
                break;
            }
        }
        if folded_total > 0 {
            let _ = user
                .agent()
                .warm_layer_for_sources(ctx, &tenant_scope, &prep_targets);
        }
        if self.mode == ConsolidationMode::Off
            && self.has_models()
            && user
                .store()
                .count_pending_link_backfills(tenant_scope.clone())
                > 0
        {
            let _ = user.agent().backfill_degraded_links(ctx, &tenant_scope);
        }
        Ok(())
    }

    pub fn view_search_snapshot(
        &self,
        items: Vec<SearchItem>,
        view: &RetrieveView,
    ) -> ViewSearchSnapshot {
        self.view_search_snapshot_with_user(None, &ViewSpec::default(), items, view)
    }

    pub fn view_search_snapshot_for_spec(
        &self,
        spec: &ViewSpec,
        items: Vec<SearchItem>,
        view: &RetrieveView,
    ) -> ViewSearchSnapshot {
        self.view_search_snapshot_with_user(None, spec, items, view)
    }

    pub fn view_search_snapshot_with_user(
        &self,
        user: Option<&Arc<UserEntry>>,
        spec: &ViewSpec,
        mut items: Vec<SearchItem>,
        view: &RetrieveView,
    ) -> ViewSearchSnapshot {
        let mut sources: BTreeMap<String, Vec<Reference>> = BTreeMap::new();
        for block in &view.index {
            let id = block_id(block);
            let refs = if !block.source_records.is_empty() {
                block.source_records.clone()
            } else {
                block.records.clone()
            };
            sources.insert(id, refs);
        }
        for record in &view.records {
            sources.insert(record.reference.id.clone(), vec![record.reference.clone()]);
        }

        if !self.aml_compat && !spec.scope.source_ids.is_empty() {
            if let Some(u) = user {
                let store = u.store();
                if store.has_any_attachments() {
                    let mut target_set = HashSet::new();
                    let mut targets = Vec::with_capacity(spec.scope.source_ids.len());
                    for sid in &spec.scope.source_ids {
                        if !sid.is_empty() && target_set.insert(sid.clone()) {
                            targets.push(sid.clone());
                        }
                    }
                    if let Ok((atts, _)) = store.list_mandatory_attachments(&targets) {
                        if !atts.is_empty() {
                            let existing_ids: HashSet<String> =
                                items.iter().map(|it| it.id.clone()).collect();
                            let mut retain_ids = Vec::new();
                            let mut seen_retain = HashSet::new();
                            for att in &atts {
                                if att.is_revocation
                                    || !att.supersedes_id.is_empty()
                                    || att.record_id.is_empty()
                                {
                                    continue;
                                }
                                if item_covers_mandatory_attachment(att, &items, &sources)
                                    || existing_ids.contains(&att.record_id)
                                    || !seen_retain.insert(att.record_id.clone())
                                {
                                    continue;
                                }
                                retain_ids.push(att.record_id.clone());
                            }
                            let mut retained = Vec::new();
                            for batch in retain_ids.chunks(200) {
                                if let Ok(evs) = load_evidence(
                                    &store,
                                    &view.revision,
                                    spec.scope.clone(),
                                    batch,
                                ) {
                                    for ev in evs {
                                        let id = ev.reference.id.clone();
                                        retained.push(SearchItem {
                                            id: id.clone(),
                                            content: ev.text,
                                            score: 1.0,
                                            created_at: ev.date,
                                        });
                                        sources.insert(id, vec![ev.reference]);
                                    }
                                }
                            }
                            if !retained.is_empty() {
                                retained.extend(items);
                                items = retained;
                            }
                        }
                    }
                }
            }
        }

        let (items, was_cut) = self.prepare_search_items_for_spec(items, spec.max_characters);
        let mut kept_sources = BTreeMap::new();
        for item in &items {
            if let Some(refs) = sources.remove(&item.id) {
                kept_sources.insert(item.id.clone(), refs);
            }
        }
        let no_evidence = view.no_evidence && items.is_empty();
        let mut snap = ViewSearchSnapshot {
            witnesses: Vec::new(),
            raw_only: view.stop_reason == "source-complete",
            policy: self.view_search_policy(),
            delivery_policy_version: String::new(),
            built_mask: false,
            build_signature: String::new(),
            items,
            sources: kept_sources,
            raw_revision: view.revision.clone(),
            index_revision: view.index_revision.clone(),
            index_stale: view.index_stale,
            no_evidence,
            truncated: view.truncated || was_cut,
            stats: view.stats.clone(),
        };
        if !self.aml_compat {
            snap.delivery_policy_version = CURRENT_DELIVERY_POLICY_VERSION.to_string();
            snap.built_mask = self.current_safety_mask();
            snap.build_signature = self.current_build_signature(spec);
        }
        snap
    }

    pub fn current_build_signature(&self, spec: &ViewSpec) -> String {
        let planner_str = self
            .config
            .memory_config
            .planner
            .as_ref()
            .map(|p| p.candidate())
            .unwrap_or_default();
        let consolidator_str = self
            .config
            .memory_config
            .consolidator
            .as_ref()
            .map(|c| c.candidate())
            .unwrap_or_default();
        let judge_str = self
            .config
            .memory_config
            .judge
            .as_ref()
            .map(|j| format!("{}:{}", j.kind, j.model))
            .unwrap_or_default();
        let prompt_hash = self.prompt_set.hash();

        let (compact, char_limit, max_cand, src_cand, rbp, order, search_mode) =
            if let Some(ref vc) = self.config.memory_config.view {
                (
                    vc.compact,
                    vc.character_limit(),
                    vc.max_candidates,
                    vc.source_candidates,
                    vc.route_before_pack,
                    vc.order.as_str(),
                    vc.search_mode.as_str(),
                )
            } else {
                (false, 12_000, 0, 0, false, "", "")
            };

        let raw = format!(
            "planner={planner_str}|consolidator={consolidator_str}|judge={judge_str}|prompts={prompt_hash}|compact={compact}|maxItems={}|charLimit={char_limit}|maxCandidates={max_cand}|sourceCandidates={src_cand}|routeBeforePack={rbp}|order={order}|searchMode={search_mode}|preset={}|specMaxItems={}|specMaxChars={}|specMaxCand={}",
            self.max_items,
            spec.preset,
            spec.max_items,
            spec.max_characters,
            spec.max_candidates,
        );
        let sum = Sha256::digest(raw.as_bytes());
        format!("sig1:{}", hex::encode(sum))
    }

    pub fn refresh_search_policy(&self) -> String {
        let mut policy = format!("search-delivery/2:mask={}", self.current_safety_mask());
        if let Some(ref view) = self.config.memory_config.view {
            if view.compact || view.max_candidates > 0 {
                policy.push_str(&format!(
                    ":compact={}:records={}:units={}:candidates={}",
                    view.compact,
                    self.max_items,
                    view.character_limit(),
                    view.max_candidates
                ));
                if view.source_candidates > 0 {
                    policy.push_str(&format!(":sources={}", view.source_candidates));
                }
                if view.route_before_pack {
                    policy.push_str(":route-before-pack=1");
                }
                if !view.search_mode.is_empty() {
                    policy.push_str(&format!(":search-mode={}/1", view.search_mode));
                }
            }
        }
        *self.search_policy.write() = Some(policy.clone());
        policy
    }

    pub fn view_search_policy(&self) -> String {
        if let Some(ref cached) = *self.search_policy.read() {
            return cached.clone();
        }
        self.refresh_search_policy()
    }

    pub async fn refresh_view(self: Arc<Self>, admin: bool, req: Request) -> Response {
        #[derive(Debug, Clone, Default, Deserialize)]
        #[serde(deny_unknown_fields)]
        struct RefreshWireReq {
            #[serde(rename = "userId", default)]
            user_id: String,
            #[serde(rename = "key", default)]
            key: String,
            #[serde(rename = "id", default)]
            id: String,
            #[serde(rename = "scope", default)]
            scope: Scope,
            #[serde(rename = "expectedRevision", default)]
            expected_revision: String,
            #[serde(rename = "opId", default)]
            op_id: String,
            #[serde(rename = "requestDigest", default)]
            request_digest: String,
            #[serde(rename = "settledWatermarks", default)]
            settled_watermarks: HashMap<String, String>,
        }

        let path = req.uri().path().to_string();
        let (parts, parsed) = match decode_view_request::<RefreshWireReq>(req).await {
            Ok(p) => p,
            Err(resp) => return resp,
        };
        let mut owner = ViewOwner {
            user_id: parsed.user_id,
            key: parsed.key,
        };
        if let Err(resp) = self.resolve_owner(&parts.extensions, &mut owner) {
            return resp;
        }
        let op_id = parsed.op_id.trim().to_string();
        let client_digest = parsed.request_digest.trim().to_string();
        let seed_wm: BTreeMap<String, String> = parsed.settled_watermarks.into_iter().collect();
        let refresh_req = RefreshViewRequest {
            id: parsed.id.clone(),
            scope: parsed.scope.clone(),
            expected_revision: parsed.expected_revision.clone(),
        };

        if self.aml_compat && op_id.is_empty() {
            let me = Arc::clone(&self);
            return self
                .with_views_output(admin, &path, owner, false, false, move |ctx, v, user| {
                    let _permit = me.acquire_gate_slot_sync(
                        ctx,
                        ROUTE_OTHER,
                        me.search_gate.as_ref(),
                    )?;
                    let _vwguard = user.view_writes.write();
                    let mut build_err: Option<WorkspaceError> = None;
                    let rv = v.refresh_search(refresh_req, |spec| {
                        match me.build_search_snapshot(ctx, user, spec, &[]) {
                            Ok(snap) => Ok(snap),
                            Err(e) => {
                                let msg = e.to_string();
                                build_err = Some(e);
                                Err(ViewError::Other(msg))
                            }
                        }
                    });
                    match rv {
                        Ok(out) => Ok(ViewCallOutput::Value(
                            serde_json::to_value(out).unwrap_or(JsonValue::Null),
                        )),
                        Err(ve) => {
                            if let Some(be) = build_err {
                                Err(be)
                            } else {
                                Err(WorkspaceError::from(ve))
                            }
                        }
                    }
                })
                .await;
        }

        if parsed.id.trim().is_empty() || parsed.id.len() > 128 {
            return view_error(&WorkspaceError::View(ViewError::Invalid));
        }
        if !self.has_models() {
            return view_error(&WorkspaceError::Retrieve(RetrieveError::NoModelConfigured));
        }

        #[derive(serde::Serialize)]
        struct CanonicalViewRefreshPayload {
            #[serde(rename = "expectedRevision")]
            expected_revision: String,
            id: String,
            route: &'static str,
            scope: String,
        }

        let canonical_payload = CanonicalViewRefreshPayload {
            expected_revision: parsed.expected_revision.clone(),
            id: parsed.id.clone(),
            route: "refresh",
            scope: scope_key(parsed.scope),
        };
        let view_id = parsed.id;
        let expected_rev = parsed.expected_revision;
        let include_op = !op_id.is_empty();
        let me = Arc::clone(&self);

        self.with_views_output(admin, &path, owner, false, false, move |ctx, v, user| {
            let me_stage = Arc::clone(&me);
            let user_stage = Arc::clone(user);
            let v_stage = v.clone();
            let (raw_json, _) = me.execute_view_publish_op(
                ctx,
                v,
                user,
                &op_id,
                &client_digest,
                &canonical_payload,
                &view_id,
                Some(&seed_wm),
                include_op,
                &expected_rev,
                move |op_ctx| {
                    let mut build_err: Option<WorkspaceError> = None;
                    let staged = v_stage.stage_refresh_search(refresh_req, |spec| {
                        match me_stage.build_search_snapshot(op_ctx, &user_stage, spec, &[]) {
                            Ok(snap) => Ok(snap),
                            Err(e) => {
                                let msg = e.to_string();
                                build_err = Some(e);
                                Err(ViewError::Other(msg))
                            }
                        }
                    });
                    match staged {
                        Ok(sv) => Ok(sv),
                        Err(ve) => {
                            if let Some(be) = build_err {
                                Err(be)
                            } else {
                                Err(WorkspaceError::from(ve))
                            }
                        }
                    }
                },
            )?;
            Ok(ViewCallOutput::Raw(raw_json))
        })
        .await
    }
}
