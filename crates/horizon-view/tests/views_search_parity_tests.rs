use horizon_safety::Usage;
use horizon_store::{
    empty_timeline_state, encode_record, go_json_marshal, make_reference, open, open_overlay,
    open_overlay_for_store, open_reader, open_unified, AttachRecordsRequest, Directive, Evidence,
    PutRequest, PutSourceDocumentRequest, RecordValue, Reference, RegisterSourceRequest, Scope,
    SourceSpec, Store, SyncDocumentDelete, SyncSourceRequest, WriteReceiptSpec,
    NEG_USIZE_SENTINEL,
};
use horizon_view::*;
use rusqlite::params;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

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
        .expect("seed_note put");
    rref
}

fn seed_sourced_record(store: &Store, id: &str, source_id: &str, title: &str, text: &str) -> Reference {
    let mut data = BTreeMap::new();
    data.insert("sourceId".to_string(), serde_json::json!(source_id));
    let val = RecordValue {
        id: id.to_string(),
        kind: "note".to_string(),
        title: title.to_string(),
        content: text.to_string(),
        scope: "global".to_string(),
        state: "active".to_string(),
        data,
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
        .expect("seed_sourced_record put");
    rref
}

fn single_item_snapshot(rref: &Reference, text: &str) -> ViewSearchSnapshot {
    let mut sources = BTreeMap::new();
    sources.insert("selected-excerpt".to_string(), vec![rref.clone()]);
    ViewSearchSnapshot {
        items: vec![ViewSearchItem {
            id: "selected-excerpt".to_string(),
            content: text.to_string(),
            score: 1.0,
            created_at: String::new(),
        }],
        sources,
        ..Default::default()
    }
}

fn read_checked(v: &ViewStore, req: ReadViewRequest) -> ViewPage {
    let page = v.read(req).expect("ViewStore::read");
    assert_eq!(
        page.stats.model_calls, 0,
        "View navigation must never invoke a model"
    );
    page
}

// 1. TestSearchViewIndexChangesAfterConsumedStateRemainDirty (split & unified + raw changes)
#[test]
fn test_search_view_index_changes_after_consumed_state_remain_dirty() {
    // A) Split 3-DB layout (`records.db` + `memory-views.db` + `memory-index.db`) — 1:1 port of Go test
    {
        let dir = TempDir::new("hz-view-idx-dirty-split");
        let raw = open(dir.path(), false).expect("open split store");
        let v = open_views(&raw, dir.path(), false).expect("open_views split");
        let rref = seed_note(&raw, "r", "original");

        let overlay =
            open_overlay(dir.path().join("memory-index.db"), false).expect("open_overlay");
        let mut state = empty_timeline_state();
        let consumed = overlay
            .save_timelines(Scope::default(), "", state.clone())
            .expect("save initial consumed timeline");

        let req = RegisterViewRequest {
            spec: ViewSpec {
                id: "v".to_string(),
                task: "task".to_string(),
                source: "search".to_string(),
                ..Default::default()
            },
            expected_revision: String::new(),
            receipt: None,
        };

        v.register_search(req.clone(), |_spec| {
            let mut selection = single_item_snapshot(&rref, "selected");
            selection.index_revision = consumed.clone();
            state.memory.directives.push(Directive {
                text: "Later note".to_string(),
                date: "2026/11/03".to_string(),
                records: vec![rref.id.clone()],
                thread: String::new(),
            });
            overlay
                .save_timelines(Scope::default(), &consumed, state.clone())
                .expect("concurrent overlay update after consumed state");
            Ok(selection)
        })
        .expect("register_search");

        let page = read_checked(
            &v,
            ReadViewRequest {
                id: req.spec.id,
                ..Default::default()
            },
        );
        assert!(
            page.needs_refresh,
            "index change after consumed state must leave view dirty"
        );
        assert_eq!(
            page.index_revision, consumed,
            "later index state must not be stamped as consumed"
        );

        overlay.close().unwrap();
        v.close().unwrap();
        raw.close().unwrap();
    }

    // B) Unified `horizon.db` layout + concurrent record/source write after consumed raw_revision
    {
        let dir = TempDir::new("hz-view-idx-dirty-unified");
        let raw = open_unified(dir.path(), false).expect("open_unified");
        let v = open_views(&raw, dir.path(), false).expect("open_views unified");
        let rref = seed_note(&raw, "r", "original");
        let consumed_raw = raw.current_revision().expect("consumed raw revision");

        let overlay = open_overlay_for_store(&raw, dir.path(), false).expect("open_overlay_for_store");
        let mut state = empty_timeline_state();
        let consumed_idx = overlay
            .save_timelines(Scope::default(), "", state.clone())
            .expect("save unified timeline");

        v.register_search(
            RegisterViewRequest {
                spec: ViewSpec {
                    id: "v-unified".to_string(),
                    task: "task".to_string(),
                    source: "search".to_string(),
                    ..Default::default()
                },
                expected_revision: String::new(),
                receipt: None,
            },
            |_spec| {
                let mut selection = single_item_snapshot(&rref, "selected");
                selection.raw_revision = consumed_raw.clone();
                selection.index_revision = consumed_idx.clone();
                // Mutate both overlay timeline AND raw records during build after snapshot consumed state
                state.memory.directives.push(Directive {
                    text: "Unified later directive".to_string(),
                    date: "2026/11/04".to_string(),
                    records: vec![rref.id.clone()],
                    thread: String::new(),
                });
                overlay
                    .save_timelines(Scope::default(), &consumed_idx, state.clone())
                    .expect("advance timeline");
                seed_note(&raw, "later-record", "arrived after consumed raw state");
                Ok(selection)
            },
        )
        .expect("register_search unified");

        let page = read_checked(
            &v,
            ReadViewRequest {
                id: "v-unified".to_string(),
                ..Default::default()
            },
        );
        assert!(page.needs_refresh);
        assert_eq!(page.raw_revision, consumed_raw);
        assert_eq!(page.index_revision, consumed_idx);

        overlay.close().unwrap();
        v.close().unwrap();
        raw.close().unwrap();
    }
}

// 2. Close + reopen ViewStore persistence, post-close "sql: database is closed", receipts, and unselected nodes -> NotFound
#[test]
fn test_view_store_close_reopen_persistence_receipts_and_unselected_nodes() {
    let dir = TempDir::new("hz-view-close-reopen");
    let raw = open(dir.path(), false).expect("open split store");
    let v = open_views(&raw, dir.path(), false).expect("open_views");

    let parent_ref = seed_note(
        &raw,
        "whole-source",
        "Selected text and UNSELECTED_PARENT_CONTENT.",
    );
    let large_text = "精确选择。".repeat(15_000); // 75,000 runes / 225 KB UTF-8

    // Register an unbuilt definition with a durable write receipt
    let mut def_receipt = WriteReceiptSpec {
        op_id: "op-reg-def-1".to_string(),
        action: "view_register".to_string(),
        source_id: "def-persisted".to_string(),
        request_digest: "dig-def-1".to_string(),
        ..Default::default()
    };
    let reg_def = v
        .register_definition(RegisterViewRequest {
            spec: ViewSpec {
                id: "def-persisted".to_string(),
                task: "persisted definition task".to_string(),
                max_items: 8,
                max_characters: 512,
                source: "search".to_string(),
                ..Default::default()
            },
            expected_revision: String::new(),
            receipt: Some(def_receipt.clone()),
        })
        .expect("register_definition with receipt");
    assert!(reg_def.unbuilt);
    assert_eq!(reg_def.op_id, "op-reg-def-1");

    // Register a large search snapshot (`TestSearchViewLargeSnapshotRestartAndSelectedExpansion`)
    let reg_search = v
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
            |_spec| Ok(single_item_snapshot(&parent_ref, &large_text)),
        )
        .expect("register_search large snapshot");
    assert_eq!(reg_search.generation, 1);

    // Close ViewStore + Store: checkpoints WAL cleanly and post-close operations fail with "sql: database is closed"!
    v.close().expect("v.close()");
    raw.close().expect("raw.close()");
    for db_name in ["records.db", "memory-views.db"] {
        for suffix in ["-wal", "-shm"] {
            assert!(
                !dir.path().join(format!("{db_name}{suffix}")).exists(),
                "{db_name}{suffix} remained after close()"
            );
        }
    }
    let closed_read_err = v
        .read(ReadViewRequest {
            id: "selected".to_string(),
            ..Default::default()
        })
        .expect_err("read after close must fail");
    assert!(
        closed_read_err.to_string().contains("sql: database is closed"),
        "expected 'sql: database is closed', got: {closed_read_err}"
    );
    let closed_list_err = v
        .list(ListViewsRequest {
            all_scopes: true,
            ..Default::default()
        })
        .expect_err("list after close must fail");
    assert!(closed_list_err.to_string().contains("sql: database is closed"));

    // Also test standalone non-borrowed readonly ViewStore (`v.close()` alone closes its own DB slot):
    {
        let ro_raw = open(dir.path(), true).expect("open readonly raw");
        let ro_vs = open_views(&ro_raw, dir.path(), true).expect("open standalone ro_vs");
        let ro_page = read_checked(
            &ro_vs,
            ReadViewRequest {
                id: "selected".to_string(),
                ..Default::default()
            },
        );
        assert_eq!(ro_page.text, large_text);

        ro_vs.close().expect("standalone ro_vs.close()");
        let post_ro_close = ro_vs
            .read(ReadViewRequest {
                id: "selected".to_string(),
                ..Default::default()
            })
            .expect_err("standalone ro_vs read after close must fail");
        assert!(
            post_ro_close.to_string().contains("sql: database is closed"),
            "expected 'sql: database is closed' on standalone ViewStore, got: {post_ro_close}"
        );
        let post_lookup_close = ro_vs
            .lookup_spec("selected")
            .expect_err("lookup_spec after close must fail");
        assert!(post_lookup_close.to_string().contains("sql: database is closed"));
        ro_raw.close().expect("ro_raw.close()");
    }

    // Reopen writable Store + ViewStore and verify definitions, snapshots, receipts, and unselected Node -> NotFound!
    let reopened_raw = open(dir.path(), false).expect("reopen raw");
    let reopened_vs = open_views(&reopened_raw, dir.path(), false).expect("reopen ViewStore");

    let listed = reopened_vs
        .list(ListViewsRequest {
            all_scopes: true,
            ..Default::default()
        })
        .expect("list reopened views");
    assert_eq!(listed.views.len(), 2);

    // Replaying the same op_id receipt after reopen returns the committed receipt without duplicating or mutating state!
    def_receipt.replayed = false;
    let mut replay_req = RegisterViewRequest {
        spec: ViewSpec {
            id: "def-persisted".to_string(),
            task: "persisted definition task".to_string(),
            max_items: 8,
            max_characters: 512,
            source: "search".to_string(),
            ..Default::default()
        },
        expected_revision: String::new(),
        receipt: Some(def_receipt),
    };
    let replayed_def = reopened_vs
        .register_definition(replay_req.clone())
        .expect("replay receipt after reopen");
    assert_eq!(replayed_def.revision, reg_def.revision);
    assert_eq!(replayed_def.op_id, "op-reg-def-1");
    // Verify receipt replay check directly on raw store
    let found_receipt = reopened_raw
        .check_write_receipt_replay(replay_req.receipt.as_ref().unwrap())
        .expect("check_write_receipt_replay")
        .expect("persisted write receipt found");
    assert_eq!(found_receipt.op_id, "op-reg-def-1");
    assert_eq!(found_receipt.revision, reg_def.revision);
    replay_req.expected_revision.clear();

    // Verify large snapshot preserved verbatim without hydrating unselected parent content
    let page = read_checked(
        &reopened_vs,
        ReadViewRequest {
            id: "selected".to_string(),
            ..Default::default()
        },
    );
    assert_eq!(page.text, large_text);
    assert_eq!(page.search_items.len(), 1);
    assert_eq!(page.generation, 1);
    assert!(page.items.is_empty());
    assert!(!page.text.contains("UNSELECTED_PARENT_CONTENT"));

    // Reading unselected parent record ID or unknown node ID returns ViewError::NotFound!
    for bad_node in [parent_ref.id.as_str(), "unknown-node-id"] {
        let err = reopened_vs
            .read(ReadViewRequest {
                id: "selected".to_string(),
                node: bad_node.to_string(),
                version: page.version.clone(),
                ..Default::default()
            })
            .expect_err("unselected or unknown node must return NotFound");
        assert!(
            matches!(err, ViewError::NotFound),
            "expected ViewError::NotFound for node {bad_node:?}, got {err:?}"
        );
    }

    // Node pagination across all 75,000 CJK runes reassembles exact large_text
    let mut assembled = String::with_capacity(large_text.len());
    let mut offset = 0usize;
    loop {
        let part = read_checked(
            &reopened_vs,
            ReadViewRequest {
                id: "selected".to_string(),
                node: "selected-excerpt".to_string(),
                offset,
                version: page.version.clone(),
                ..Default::default()
            },
        );
        assembled.push_str(&part.text);
        match part.next {
            Some(next_off) => offset = next_off,
            None => break,
        }
    }
    assert_eq!(assembled, large_text);

    reopened_vs.close().unwrap();
    reopened_raw.close().unwrap();
}

// 3. Failed builder run preserves prior working snapshot & metadata untouched
#[test]
fn test_failed_builder_preserves_prior_working_snapshot_and_metadata() {
    let dir = TempDir::new("hz-view-failed-builder");
    let raw = open_unified(dir.path(), false).expect("open_unified");
    let v = open_views(&raw, dir.path(), false).expect("open_views");
    let rref = seed_note(&raw, "r", "original");

    let registered = v
        .register_search(
            RegisterViewRequest {
                spec: ViewSpec {
                    id: "v".to_string(),
                    task: "original task".to_string(),
                    source: "search".to_string(),
                    ..Default::default()
                },
                expected_revision: String::new(),
                receipt: None,
            },
            |_spec| {
                let mut snap = single_item_snapshot(&rref, "original");
                snap.delivery_policy_version = CURRENT_DELIVERY_POLICY_VERSION.to_string();
                snap.build_signature = "sig-v1".to_string();
                snap.stats = ReadStats {
                    searches: 3,
                    candidates: 12,
                    ..Default::default()
                };
                Ok(snap)
            },
        )
        .expect("initial register_search");
    let baseline_page = read_checked(
        &v,
        ReadViewRequest {
            id: "v".to_string(),
            ..Default::default()
        },
    );
    let baseline_versions = v
        .list_versions("v", Scope::default())
        .expect("baseline list_versions");
    assert_eq!(baseline_versions.versions.len(), 1);

    // 1) Builder returns provider error
    let err1 = v
        .refresh_search(
            RefreshViewRequest {
                id: "v".to_string(),
                scope: Scope::default(),
                expected_revision: registered.revision.clone(),
            },
            |_spec| Err(ViewError::Other("provider failed".to_string())),
        )
        .expect_err("provider error must fail refresh");
    assert!(err1.to_string().contains("provider failed"));

    // 2) Builder returns oversized (> 32 MiB) state
    let err2 = v
        .refresh_search(
            RefreshViewRequest {
                id: "v".to_string(),
                scope: Scope::default(),
                expected_revision: registered.revision.clone(),
            },
            |_spec| Ok(single_item_snapshot(&rref, &"x".repeat(32 << 20))),
        )
        .expect_err("oversized snapshot must fail refresh");
    assert!(err2.is_invalid());

    // 3) Builder returns duplicate item IDs
    let err3 = v
        .refresh_search(
            RefreshViewRequest {
                id: "v".to_string(),
                scope: Scope::default(),
                expected_revision: registered.revision.clone(),
            },
            |_spec| {
                let mut sources = BTreeMap::new();
                sources.insert("dup".to_string(), vec![rref.clone()]);
                Ok(ViewSearchSnapshot {
                    items: vec![
                        ViewSearchItem {
                            id: "dup".to_string(),
                            content: "first".to_string(),
                            score: 1.0,
                            created_at: String::new(),
                        },
                        ViewSearchItem {
                            id: "dup".to_string(),
                            content: "second".to_string(),
                            score: 0.9,
                            created_at: String::new(),
                        },
                    ],
                    sources,
                    ..Default::default()
                })
            },
        )
        .expect_err("duplicate item IDs must fail refresh");
    assert!(err3.is_invalid());

    // 4) `build_search` with spec update + failing builder also leaves spec_version and snapshot untouched!
    let err4 = v
        .build_search(
            RegisterViewRequest {
                spec: ViewSpec {
                    id: "v".to_string(),
                    task: "attempted spec change".to_string(),
                    max_items: 10,
                    source: "search".to_string(),
                    ..Default::default()
                },
                expected_revision: registered.revision.clone(),
                receipt: None,
            },
            true,
            |_spec| Err(ViewError::Other("builder crashed mid-spec-update".to_string())),
        )
        .expect_err("failed build_search must not commit spec update");
    assert!(err4.to_string().contains("builder crashed"));

    // Verify snapshot, revision, generation, spec, stats, and view_versions are 100% untouched!
    let after_page = read_checked(
        &v,
        ReadViewRequest {
            id: "v".to_string(),
            ..Default::default()
        },
    );
    assert_eq!(after_page.text, "original");
    assert_eq!(after_page.revision, registered.revision);
    assert_eq!(after_page.version, baseline_page.version);
    assert_eq!(after_page.generation, 1);
    assert_eq!(after_page.spec_version, 1);
    assert_eq!(after_page.spec.task, "original task");
    assert_eq!(after_page.search_stats, baseline_page.search_stats);

    let after_versions = v
        .list_versions("v", Scope::default())
        .expect("after list_versions");
    assert_eq!(after_versions, baseline_versions);

    v.close().unwrap();
    raw.close().unwrap();
}

// 4. Empty-snapshot refresh_search recovery after source deletion / zero matching items
#[test]
fn test_empty_snapshot_refresh_search_recovery_after_source_deletion() {
    let dir = TempDir::new("hz-view-empty-recovery");
    let raw = open_unified(dir.path(), false).expect("open_unified");
    let v = open_views(&raw, dir.path(), false).expect("open_views");

    // Register a source and a document so we test both raw record deletion AND source document deletion
    raw.register_source(
        None,
        RegisterSourceRequest {
            spec: SourceSpec {
                id: "src-notes".to_string(),
                name: "Notes".to_string(),
                writes: "replace".to_string(),
                consolidation: "off".to_string(),
                ..Default::default()
            },
            if_version: String::new(),
        },
    )
    .expect("register src-notes");
    let sync_res = raw
        .sync_source_documents(
            None,
            &mut SyncSourceRequest {
                source_id: "src-notes".to_string(),
                upserts: vec![PutSourceDocumentRequest {
                    source_id: "src-notes".to_string(),
                    id: "doc-1".to_string(),
                    title: "Doc 1".to_string(),
                    content: "Important source evidence.".to_string(),
                    ..Default::default()
                }],
                ..Default::default()
            },
        )
        .expect("sync doc-1");
    let chunk_ref = sync_res.upserted[0].records[0].clone();

    let src_scope = Scope {
        source_ids: vec!["src-notes".to_string()],
        ..Default::default()
    };
    let registered = v
        .register_search(
            RegisterViewRequest {
                spec: ViewSpec {
                    id: "v-src".to_string(),
                    task: "find evidence".to_string(),
                    scope: src_scope.clone(),
                    source: "search".to_string(),
                    ..Default::default()
                },
                expected_revision: String::new(),
                receipt: None,
            },
            |_spec| {
                let mut snap = single_item_snapshot(&chunk_ref, "Important source evidence.");
                snap.delivery_policy_version = CURRENT_DELIVERY_POLICY_VERSION.to_string();
                Ok(snap)
            },
        )
        .expect("register_search");

    // Delete the cited document from src-notes -> read is blocked by Stale("source_replaced") fence!
    raw.sync_source_documents(
        None,
        &mut SyncSourceRequest {
            source_id: "src-notes".to_string(),
            deletes: vec![SyncDocumentDelete {
                id: "doc-1".to_string(),
                if_version: sync_res.upserted[0].version.clone(),
            }],
            ..Default::default()
        },
    )
    .expect("delete doc-1");

    let stale_err = v
        .read(ReadViewRequest {
            id: "v-src".to_string(),
            scope: src_scope.clone(),
            ..Default::default()
        })
        .expect_err("deleted cited source document must trigger Stale fence");
    assert!(stale_err.is_stale());
    assert_eq!(stale_err.stale_reason(), Some("source_replaced"));

    // Refreshing with an empty snapshot (zero matching items) recovers cleanly!
    let refreshed = v
        .refresh_search(
            RefreshViewRequest {
                id: "v-src".to_string(),
                scope: src_scope.clone(),
                expected_revision: registered.revision,
            },
            |_spec| {
                Ok(ViewSearchSnapshot {
                    delivery_policy_version: CURRENT_DELIVERY_POLICY_VERSION.to_string(),
                    no_evidence: true,
                    ..Default::default()
                })
            },
        )
        .expect("refresh_search with empty snapshot");
    assert_eq!(refreshed.generation, 2);
    assert!(refreshed.no_evidence);

    let empty_page = read_checked(
        &v,
        ReadViewRequest {
            id: "v-src".to_string(),
            scope: src_scope,
            ..Default::default()
        },
    );
    assert_eq!(empty_page.text, "");
    assert!(empty_page.search_items.is_empty());
    assert_eq!(empty_page.total, 0);
    assert_eq!(empty_page.generation, 2);
    assert!(empty_page.no_evidence);
    assert!(!empty_page.needs_refresh);
    assert!(!empty_page.truncated);

    v.close().unwrap();
    raw.close().unwrap();
}

// 5. Mandatory attachment delta packing, iterative coverage demotion, and revoked_attached_records_by_target -> page.invalidated
#[test]
fn test_mandatory_attachment_delta_packing_iterative_demotion_and_revocation_invalidation() {
    let dir = TempDir::new("hz-view-mandatory-deltas");
    let raw = open_unified(dir.path(), false).expect("open_unified");
    let v = open_views(&raw, dir.path(), false).expect("open_views");

    for sid in ["src-target", "src-policy"] {
        raw.register_source(
            None,
            RegisterSourceRequest {
                spec: SourceSpec {
                    id: sid.to_string(),
                    name: sid.to_string(),
                    writes: "replace".to_string(),
                    consolidation: "off".to_string(),
                    ..Default::default()
                },
                if_version: String::new(),
            },
        )
        .expect("register source");
    }

    let target_rec = seed_sourced_record(
        &raw,
        "rec-target-1",
        "src-target",
        "Target Note",
        "A".repeat(80).as_str(),
    );
    let pol_tail_text = "TAIL_MANDATORY_CLAUSE_30_RUNES"; // 30 runes
    assert_eq!(pol_tail_text.chars().count(), 30);
    let pol_tail_ref = seed_sourced_record(
        &raw,
        "rec-pol-tail",
        "src-policy",
        "Tail Policy",
        pol_tail_text,
    );

    let pol_head_text = "H".repeat(50); // 50 runes
    let _pol_head_ref = seed_sourced_record(
        &raw,
        "rec-pol-head",
        "src-policy",
        "Head Policy",
        &pol_head_text,
    );

    let pol_overflow_text = "O".repeat(70); // 70 runes
    let _pol_overflow_ref = seed_sourced_record(
        &raw,
        "rec-pol-overflow",
        "src-policy",
        "Overflow Policy",
        &pol_overflow_text,
    );

    let target_scope = Scope {
        source_ids: vec!["src-target".to_string()],
        ..Default::default()
    };

    // Step 1: Attach `rec-pol-tail` as mandatory to `src-target`.
    let attached_tail = raw
        .attach_source_records(&mut AttachRecordsRequest {
            target_source_id: "src-target".to_string(),
            origin_source_id: "src-policy".to_string(),
            record_ids: vec!["rec-pol-tail".to_string()],
            attachment_id: "att-tail".to_string(),
            mandatory: true,
            ..Default::default()
        })
        .expect("attach rec-pol-tail");
    assert_eq!(attached_tail[0].attachment_id, "att-tail");

    // Build a View with `max_characters: 100` where:
    // - `item-main` (60 runes) cites `rec-target-1`
    // - `item-pol` (30 runes, containing `pol_tail_text` verbatim) cites `rec-pol-tail`
    // Full combined text = 60 + 2 ("\n\n") + 30 = 92 runes <= 100 budget!
    let main_60 = "M".repeat(60);
    let reg = v
        .register_search(
            RegisterViewRequest {
                spec: ViewSpec {
                    id: "v-delta".to_string(),
                    task: "check policy compliance".to_string(),
                    scope: target_scope.clone(),
                    max_characters: 100,
                    source: "search".to_string(),
                    ..Default::default()
                },
                expected_revision: String::new(),
                receipt: None,
            },
            |_spec| {
                let mut sources = BTreeMap::new();
                sources.insert("item-main".to_string(), vec![target_rec.clone()]);
                sources.insert("item-pol".to_string(), vec![pol_tail_ref.clone()]);
                Ok(ViewSearchSnapshot {
                    delivery_policy_version: CURRENT_DELIVERY_POLICY_VERSION.to_string(),
                    items: vec![
                        ViewSearchItem {
                            id: "item-main".to_string(),
                            content: main_60.clone(),
                            score: 0.9,
                            created_at: String::new(),
                        },
                        ViewSearchItem {
                            id: "item-pol".to_string(),
                            content: pol_tail_text.to_string(),
                            score: 0.8,
                            created_at: String::new(),
                        },
                    ],
                    sources,
                    ..Default::default()
                })
            },
        )
        .expect("register v-delta");
    assert_eq!(reg.generation, 1);

    // Sub-scenario A: While `att-tail` fits inside the 100-rune window, it is marked covered
    // (`covered_delta_ids == ["att-tail"]`) and NOT duplicated into `mandatory_deltas`!
    let page_covered = read_checked(
        &v,
        ReadViewRequest {
            id: "v-delta".to_string(),
            scope: target_scope.clone(),
            ..Default::default()
        },
    );
    assert_eq!(page_covered.covered_delta_ids, vec!["att-tail"]);
    assert!(page_covered.mandatory_deltas.is_empty());
    assert!(page_covered.undelivered_delta_ids.is_empty());
    assert!(page_covered.invalidated.is_empty());
    assert!(!page_covered.truncated);
    assert!(!page_covered.payload_digest.is_empty());

    // Sub-scenario B: Iterative coverage demotion!
    // Attach uncovered mandatory `att-head` (50 runes).
    // Pass 0 reserves 50 runes for `att-head`, leaving `rem_budget = 50` runes for snapshot items,
    // which truncates `item-main` at 50 runes and cuts off `item-pol` (`pol_tail_text`)!
    // The demotion loop must detect that `att-tail` is no longer in the sliced window, remove `att-tail`
    // from `covered_delta_ids`, and pack BOTH `att-tail` (30 runes) and `att-head` (50 runes) = 80 runes
    // into `mandatory_deltas`, leaving 20 runes of `item-main` in `page.text`!
    raw.attach_source_records(&mut AttachRecordsRequest {
        target_source_id: "src-target".to_string(),
        origin_source_id: "src-policy".to_string(),
        record_ids: vec!["rec-pol-head".to_string()],
        attachment_id: "att-head".to_string(),
        mandatory: true,
        ..Default::default()
    })
    .expect("attach rec-pol-head");

    let page_demoted = read_checked(
        &v,
        ReadViewRequest {
            id: "v-delta".to_string(),
            scope: target_scope.clone(),
            ..Default::default()
        },
    );
    assert!(
        page_demoted.covered_delta_ids.is_empty(),
        "sliced-off att-tail must be demoted out of covered_delta_ids"
    );
    let delivered_ids: Vec<&str> = page_demoted
        .mandatory_deltas
        .iter()
        .map(|d| d.delta_id.as_str())
        .collect();
    assert_eq!(delivered_ids, vec!["att-tail", "att-head"]);
    assert!(page_demoted.undelivered_delta_ids.is_empty());
    assert_eq!(page_demoted.text.chars().count(), 20);
    assert!(page_demoted.truncated);
    assert!(page_demoted.needs_refresh);
    assert!(!page_demoted.next_cursor.is_empty());

    // Verify iterative coverage demotion on `node` read (`search_item_page`) as well:
    // Build a single 90-rune node containing `pol_tail_text` at its end (`60..90`).
    // With `att-head` (50 runes) active under budget 100, `rem_budget` is 50 runes, slicing off `60..90`
    // and demoting `att-tail` into `mandatory_deltas` on the node read too!
    let node_text_with_tail = format!("{}{}", "N".repeat(60), pol_tail_text);
    v.register_search(
        RegisterViewRequest {
            spec: ViewSpec {
                id: "v-node-demote".to_string(),
                task: "node demote".to_string(),
                scope: target_scope.clone(),
                max_characters: 100,
                source: "search".to_string(),
                ..Default::default()
            },
            expected_revision: String::new(),
            receipt: None,
        },
        |_spec| {
            let mut sources = BTreeMap::new();
            sources.insert("node-1".to_string(), vec![pol_tail_ref.clone()]);
            Ok(ViewSearchSnapshot {
                delivery_policy_version: CURRENT_DELIVERY_POLICY_VERSION.to_string(),
                items: vec![ViewSearchItem {
                    id: "node-1".to_string(),
                    content: node_text_with_tail.clone(),
                    score: 1.0,
                    created_at: String::new(),
                }],
                sources,
                ..Default::default()
            })
        },
    )
    .expect("register v-node-demote");
    let node_demoted = read_checked(
        &v,
        ReadViewRequest {
            id: "v-node-demote".to_string(),
            scope: target_scope.clone(),
            node: "node-1".to_string(),
            use_byte_cursor: true,
            ..Default::default()
        },
    );
    assert!(node_demoted.covered_delta_ids.is_empty());
    assert_eq!(node_demoted.mandatory_deltas.len(), 2);
    assert_eq!(node_demoted.text.chars().count(), 20);
    assert!(node_demoted.truncated);

    // Sub-scenario C: Overflow budget packing (`undelivered_delta_ids`)!
    // Attach `att-overflow` (70 runes): 30 + 50 + 70 = 150 > 100 budget, so `att-overflow` lands in `undelivered_delta_ids`!
    raw.attach_source_records(&mut AttachRecordsRequest {
        target_source_id: "src-target".to_string(),
        origin_source_id: "src-policy".to_string(),
        record_ids: vec!["rec-pol-overflow".to_string()],
        attachment_id: "att-overflow".to_string(),
        mandatory: true,
        ..Default::default()
    })
    .expect("attach rec-pol-overflow");

    let page_overflow = read_checked(
        &v,
        ReadViewRequest {
            id: "v-delta".to_string(),
            scope: target_scope.clone(),
            ..Default::default()
        },
    );
    let delivered_ov: Vec<&str> = page_overflow
        .mandatory_deltas
        .iter()
        .map(|d| d.delta_id.as_str())
        .collect();
    assert_eq!(delivered_ov, vec!["att-tail", "att-head"]);
    assert_eq!(page_overflow.undelivered_delta_ids, vec!["att-overflow"]);
    assert!(page_overflow.truncated);
    assert!(page_overflow.needs_refresh);

    // Sub-scenario D: Revoking `att-tail` populates `revoked_attached_records_by_target` and sets `page.invalidated`!
    // Remove `att-overflow` from test interference by revoking `att-tail` on `v-delta` (with a fresh higher-budget view `v-revoke`).
    v.register_search(
        RegisterViewRequest {
            spec: ViewSpec {
                id: "v-revoke".to_string(),
                task: "revocation invalidation check".to_string(),
                scope: target_scope.clone(),
                max_characters: 500,
                source: "search".to_string(),
                ..Default::default()
            },
            expected_revision: String::new(),
            receipt: None,
        },
        |_spec| {
            let mut sources = BTreeMap::new();
            sources.insert("item-keep".to_string(), vec![target_rec.clone()]);
            sources.insert("item-revoked".to_string(), vec![pol_tail_ref.clone()]);
            Ok(ViewSearchSnapshot {
                delivery_policy_version: CURRENT_DELIVERY_POLICY_VERSION.to_string(),
                items: vec![
                    ViewSearchItem {
                        id: "item-keep".to_string(),
                        content: "Keep this target evidence.".to_string(),
                        score: 0.9,
                        created_at: String::new(),
                    },
                    ViewSearchItem {
                        id: "item-revoked".to_string(),
                        content: pol_tail_text.to_string(),
                        score: 0.8,
                        created_at: String::new(),
                    },
                ],
                sources,
                ..Default::default()
            })
        },
    )
    .expect("register v-revoke");

    let rev_notices = raw
        .attach_source_records(&mut AttachRecordsRequest {
            target_source_id: "src-target".to_string(),
            revoke_attachment_id: "att-tail".to_string(),
            ..Default::default()
        })
        .expect("revoke att-tail");
    assert_eq!(rev_notices.len(), 1);
    assert!(rev_notices[0].is_revocation);

    let revoked_map = raw
        .revoked_attached_records_by_target(&["src-target".to_string()])
        .expect("revoked_attached_records_by_target");
    assert!(revoked_map.contains_key("rec-pol-tail"));

    let page_revoked = read_checked(
        &v,
        ReadViewRequest {
            id: "v-revoke".to_string(),
            scope: target_scope.clone(),
            ..Default::default()
        },
    );
    assert_eq!(page_revoked.invalidated, vec!["item-revoked"]);
    assert_eq!(page_revoked.text, "Keep this target evidence.");
    assert_eq!(page_revoked.search_items.len(), 1);
    assert_eq!(page_revoked.search_items[0].id, "item-keep");
    assert!(page_revoked.needs_refresh);
    assert!(
        page_revoked
            .mandatory_deltas
            .iter()
            .any(|d| d.is_revocation && d.supersedes_id == "att-tail"),
        "expected revocation notice delta in mandatory_deltas, got: {:?}",
        page_revoked.mandatory_deltas
    );

    // Direct node read of the invalidated item returns empty text + invalidated list + revocation delta!
    let node_revoked = read_checked(
        &v,
        ReadViewRequest {
            id: "v-revoke".to_string(),
            scope: target_scope,
            node: "item-revoked".to_string(),
            use_byte_cursor: true,
            ..Default::default()
        },
    );
    assert_eq!(node_revoked.invalidated, vec!["item-revoked"]);
    assert_eq!(node_revoked.text, "");
    assert!(node_revoked.needs_refresh);
    assert!(node_revoked
        .mandatory_deltas
        .iter()
        .any(|d| d.is_revocation && d.supersedes_id == "att-tail"));

    v.close().unwrap();
    raw.close().unwrap();
}

// 6. 3-DB split layout readonly ViewStore::open_views(&ro_store) WAL visibility with uncheckpointed WAL frames
#[test]
fn test_split_3db_readonly_open_views_sees_live_uncheckpointed_wal_frames() {
    let dir = TempDir::new("hz-view-3db-live-wal");
    let writer_raw = open(dir.path(), false).expect("open 3-DB split writer");
    assert!(!writer_raw.is_unified(), "must be 3-DB split layout");
    let writer_vs = open_views(&writer_raw, dir.path(), false).expect("open writer ViewStore");

    let ref1 = seed_note(&writer_raw, "n1", "split WAL note 1");
    let rv1 = writer_vs
        .register_search(
            RegisterViewRequest {
                spec: ViewSpec {
                    id: "v-live-1".to_string(),
                    task: "live wal view 1".to_string(),
                    source: "search".to_string(),
                    ..Default::default()
                },
                expected_revision: String::new(),
                receipt: None,
            },
            |_spec| Ok(single_item_snapshot(&ref1, "gen1 from WAL")),
        )
        .expect("register v-live-1");

    // Confirm uncheckpointed WAL sidecar exists for `memory-views.db` while writer stays open!
    assert!(
        dir.path().join("memory-views.db-wal").exists(),
        "expected uncheckpointed memory-views.db-wal while 3-DB writer is open"
    );

    // Open both `open(&dir, true)` and `open_reader(&dir)` readonly stores + `open_views(&ro, &dir, true)`
    let ro_store = open(dir.path(), true).expect("open readonly 3-DB store");
    let ro_vs = open_views(&ro_store, dir.path(), true).expect("open_views(&ro_store)");

    let reader_store = open_reader(dir.path()).expect("open_reader 3-DB store");
    let reader_vs = open_views(&reader_store, dir.path(), true).expect("open_views(&reader_store)");

    for vs in [&ro_vs, &reader_vs] {
        let p = read_checked(
            vs,
            ReadViewRequest {
                id: "v-live-1".to_string(),
                ..Default::default()
            },
        );
        assert_eq!(p.text, "gen1 from WAL");
        assert_eq!(p.generation, 1);
    }

    // Readonly ViewStore rejects writes with ViewError::ReadOnly
    let ro_err = ro_vs
        .register_definition(RegisterViewRequest {
            spec: ViewSpec {
                id: "blocked".to_string(),
                task: "blocked".to_string(),
                ..Default::default()
            },
            ..Default::default()
        })
        .expect_err("readonly ViewStore must reject writes");
    assert!(matches!(ro_err, ViewError::ReadOnly));

    // Append more uncheckpointed WAL frames on `writer_vs` (refresh v-live-1 to gen 2 + register v-live-2)
    // WITHOUT closing or checkpointing `writer_vs`!
    let ref2 = seed_note(&writer_raw, "n2", "split WAL note 2");
    writer_vs
        .refresh_search(
            RefreshViewRequest {
                id: "v-live-1".to_string(),
                scope: Scope::default(),
                expected_revision: rv1.revision,
            },
            |_spec| Ok(single_item_snapshot(&ref2, "gen2 from uncheckpointed WAL")),
        )
        .expect("refresh v-live-1 in WAL");
    writer_vs
        .register_search(
            RegisterViewRequest {
                spec: ViewSpec {
                    id: "v-live-2".to_string(),
                    task: "live wal view 2".to_string(),
                    source: "search".to_string(),
                    ..Default::default()
                },
                expected_revision: String::new(),
                receipt: None,
            },
            |_spec| Ok(single_item_snapshot(&ref2, "second view in WAL")),
        )
        .expect("register v-live-2 in WAL");

    // Both open readonly ViewStores immediately observe the new uncheckpointed WAL frames!
    for vs in [&ro_vs, &reader_vs] {
        let p1 = read_checked(
            vs,
            ReadViewRequest {
                id: "v-live-1".to_string(),
                ..Default::default()
            },
        );
        assert_eq!(p1.generation, 2);
        assert_eq!(p1.text, "gen2 from uncheckpointed WAL");

        let p2 = read_checked(
            vs,
            ReadViewRequest {
                id: "v-live-2".to_string(),
                ..Default::default()
            },
        );
        assert_eq!(p2.generation, 1);
        assert_eq!(p2.text, "second view in WAL");

        let listed = vs
            .list(ListViewsRequest {
                all_scopes: true,
                ..Default::default()
            })
            .expect("readonly list");
        assert_eq!(listed.views.len(), 2);
    }

    reader_vs.close().unwrap();
    reader_store.close().unwrap();
    ro_vs.close().unwrap();
    ro_store.close().unwrap();
    writer_vs.close().unwrap();
    writer_raw.close().unwrap();
}

// 7. Signed negative JSON integers deserialize via sentinel and reject with ViewError::Invalid
#[test]
fn test_negative_json_integers_deserialize_via_sentinel_and_reject_with_view_invalid() {
    let dir = TempDir::new("hz-view-neg-sentinel");
    let raw = open_unified(dir.path(), false).expect("open_unified");
    let vs = open_views(&raw, dir.path(), false).expect("open_views");
    let rref = seed_note(&raw, "r", "note");

    vs.register_search(
        RegisterViewRequest {
            spec: ViewSpec {
                id: "valid-view".to_string(),
                task: "task".to_string(),
                source: "search".to_string(),
                ..Default::default()
            },
            expected_revision: String::new(),
            receipt: None,
        },
        |_spec| Ok(single_item_snapshot(&rref, "hello")),
    )
    .expect("seed valid-view");

    // 1) ViewSpec / SearchViewSpec negative fields (`maxItems: -1`, `maxCharacters: -1`, `maxCandidates: -1`, `topK: -1`)
    for raw_json in [
        r#"{"id":"neg","task":"t","maxItems":-1}"#,
        r#"{"id":"neg","task":"t","maxCharacters":-64}"#,
        r#"{"id":"neg","task":"t","maxCandidates":-3}"#,
        r#"{"id":"neg","task":"t","topK":-10}"#,
    ] {
        let mut spec: ViewSpec =
            serde_json::from_str(raw_json).expect("negative int must deserialize via sentinel");
        assert!(
            spec.max_items == NEG_USIZE_SENTINEL
                || spec.max_characters == NEG_USIZE_SENTINEL
                || spec.max_candidates == NEG_USIZE_SENTINEL
                || spec.top_k == NEG_USIZE_SENTINEL
        );
        let norm_err = normalize_new_view_spec(&mut spec).unwrap_err();
        assert!(norm_err.is_invalid(), "expected ViewError::Invalid for {raw_json}");

        // BuildSearchRequest / RegisterViewRequest deserialization + rejection with ViewError::Invalid
        let build_req: RegisterViewRequest =
            serde_json::from_str(raw_json).expect("RegisterViewRequest sentinel deserialize");
        let reg_def_err = vs.register_definition(build_req.clone()).unwrap_err();
        assert!(reg_def_err.is_invalid());
        let build_err = vs
            .build_search(build_req, true, |_s| Ok(single_item_snapshot(&rref, "x")))
            .unwrap_err();
        assert!(build_err.is_invalid());
    }

    // 2) SearchPageRequest / ReadViewRequest negative `offset: -2`
    let page_req: ReadViewRequest = serde_json::from_str(r#"{"id":"valid-view","offset":-2}"#)
        .expect("ReadViewRequest negative offset must deserialize via sentinel");
    assert_eq!(page_req.offset, NEG_USIZE_SENTINEL);
    let read_err = vs.read(page_req).unwrap_err();
    assert!(read_err.is_invalid(), "expected ViewError::Invalid, got {read_err:?}");

    // 3) ListViewsRequest negative `limit: -5`
    let list_req: ListViewsRequest = serde_json::from_str(r#"{"allScopes":true,"limit":-5}"#)
        .expect("ListViewsRequest negative limit must deserialize via sentinel");
    assert_eq!(list_req.limit, NEG_USIZE_SENTINEL);
    let list_err = vs.list(list_req).unwrap_err();
    assert!(list_err.is_invalid(), "expected ViewError::Invalid, got {list_err:?}");

    // 4) ViewPosition negative `offset: -2`
    let pos: ViewPosition = serde_json::from_str(r#"{"node":"selected-excerpt","offset":-2}"#)
        .expect("ViewPosition negative offset sentinel deserialize");
    assert_eq!(pos.offset, NEG_USIZE_SENTINEL);

    vs.close().unwrap();
    raw.close().unwrap();
}

// 8. Cross-Go/Rust SHA-256 hash oracle parity (#56 item 5 & #67)
#[test]
fn test_cross_go_rust_sha256_json_hash_oracle_parity() {
    // Pinned byte-for-byte Go 1.24.6 `encoding/json.Marshal` strings and SHA-256 digests:
    // - Whole-number floats (`score: 1.0` -> `"score":1`, `usd: 1.0` -> `"usd":1`)
    // - HTML/JS chars `<`, `>`, `&`, U+2028, U+2029 escaped to `\u003c`, `\u003e`, `\u0026`, `\u2028`, `\u2029`
    // - `\x08` and `\x0c` emitted as `\b` and `\f` (Go >= 1.22 behavior)
    // - Default `Scope` emitted as `"scope":{}` on `ViewSpec` and `ViewVersionsResponse`
    let special = "x\x08\x0c<>&\u{2028}\u{2029}y";

    // 1) ViewSpec JSON & view_handle
    let spec = ViewSpec {
        id: "oracle-view".to_string(),
        task: format!("Check {special}"),
        scope: Scope::default(),
        max_items: 6,
        max_characters: 1200,
        source: "search".to_string(),
        ..Default::default()
    };
    let spec_json = go_json_marshal(&spec).expect("go_json_marshal ViewSpec");
    assert_eq!(
        spec_json,
        r#"{"id":"oracle-view","task":"Check x\b\f\u003c\u003e\u0026\u2028\u2029y","scope":{},"maxItems":6,"maxCharacters":1200,"source":"search"}"#
    );
    assert_eq!(view_handle("spec", &spec), "spec:4818cf8f4cd8e3613ea5d114");
    // Plain serde_json also emits `"scope":{}` on ViewSpec
    assert!(serde_json::to_string(&spec).unwrap().contains(r#""scope":{}"#));

    // 2) Evidence JSON & view_handle (`score: 1.0` -> `"score":1`)
    let ev = Evidence {
        reference: Reference {
            id: "ev-1".to_string(),
            hash: "abcd".to_string(),
        },
        text: format!("Ev {special}"),
        start: 0,
        end: 15,
        score: 1.0,
        ..Default::default()
    };
    let ev_json = go_json_marshal(&ev).expect("go_json_marshal Evidence");
    assert_eq!(
        ev_json,
        r#"{"id":"ev-1","hash":"abcd","text":"Ev x\b\f\u003c\u003e\u0026\u2028\u2029y","start":0,"end":15,"score":1}"#
    );
    assert_eq!(
        view_handle("evidence", &ev),
        "evidence:416964e3397047d6d2f44b99"
    );

    // 3) ViewSearchItem slice JSON & snapshot version `view_handle("search", &items)`
    let items = vec![
        ViewSearchItem {
            id: "item-1".to_string(),
            content: format!("Alpha {special}"),
            score: 1.0,
            created_at: "2026-10-19T00:00:00Z".to_string(),
        },
        ViewSearchItem {
            id: "item-2".to_string(),
            content: "Beta <tag> & more".to_string(),
            score: 2.5,
            created_at: String::new(),
        },
    ];
    let items_json = go_json_marshal(&items).expect("go_json_marshal items");
    assert_eq!(
        items_json,
        r#"[{"id":"item-1","content":"Alpha x\b\f\u003c\u003e\u0026\u2028\u2029y","score":1,"createdAt":"2026-10-19T00:00:00Z"},{"id":"item-2","content":"Beta \u003ctag\u003e \u0026 more","score":2.5}]"#
    );
    assert_eq!(
        view_handle("search", &items),
        "search:227a6e2a3169127b1047a5ae"
    );
    assert_eq!(
        snapshot_items_version(&items),
        "search:227a6e2a3169127b1047a5ae"
    );

    // 4) End-to-end ViewStore SQLite `views.token`, `ViewVersionsResponse` `"scope":{}`, and `payload_digest`!
    let dir = TempDir::new("hz-view-go-oracle");
    let raw = open_unified(dir.path(), false).expect("open_unified");
    let vs = open_views(&raw, dir.path(), false).expect("open_views");

    let rec_ref = seed_note(&raw, "rec-1", "oracle source");
    assert_eq!(
        rec_ref.hash,
        "2fcbf1491dbe08d22da63316ff4426888bc97ede54319832d7918fd2dd3887ac"
    );
    assert_eq!(
        raw.current_revision().unwrap(),
        "e04154ef8c0a2be5ec807e355f8765d7a0a51d60df8e74fb5d3595b644b1cae1"
    );

    // 4a) Unbuilt `register_definition` -> verify SQLite `views.token` & `ViewVersionsResponse` JSON
    let unbuilt_rv = vs
        .register_definition(RegisterViewRequest {
            spec: spec.clone(),
            expected_revision: String::new(),
            receipt: None,
        })
        .expect("register_definition oracle");
    let expected_unbuilt_token =
        "82b26fd5d5525cc577aa4e63009d4f2e777b2acad2dbaca6759e514e5d2ca766";
    assert_eq!(unbuilt_rv.revision, expected_unbuilt_token);

    let (db_unbuilt_tok, db_unbuilt_payload): (String, String) = raw
        .write_db()
        .lock()
        .query_row(
            "SELECT token, payload FROM views WHERE id = ?1",
            params!["oracle-view"],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .expect("query views row");
    assert_eq!(db_unbuilt_tok, expected_unbuilt_token);
    assert_eq!(
        db_unbuilt_payload,
        r#"{"spec":{"id":"oracle-view","task":"Check x\b\f\u003c\u003e\u0026\u2028\u2029y","scope":{},"maxItems":6,"maxCharacters":1200,"source":"search"},"specVersion":1,"serial":0,"expanded":[],"resume":{}}"#
    );

    let vv_resp = vs
        .list_versions("oracle-view", Scope::default())
        .expect("list_versions unbuilt");
    let vv_go_json = go_json_marshal(&vv_resp).expect("marshal ViewVersionsResponse");
    assert_eq!(
        vv_go_json,
        r#"{"viewId":"oracle-view","scope":{},"specVersion":1,"unbuilt":true,"revision":"82b26fd5d5525cc577aa4e63009d4f2e777b2acad2dbaca6759e514e5d2ca766","versions":[]}"#
    );
    assert_eq!(serde_json::to_string(&vv_resp).unwrap(), vv_go_json);

    // 4b) Built `build_search` -> verify SQLite `views.token` and `Read` `payload_digest` + `delivery_id`!
    let built_rv = vs
        .build_search(
            RegisterViewRequest {
                spec: spec.clone(),
                expected_revision: unbuilt_rv.revision,
                receipt: None,
            },
            false,
            |_spec| {
                let mut sources = BTreeMap::new();
                sources.insert("item-1".to_string(), vec![rec_ref.clone()]);
                sources.insert("item-2".to_string(), vec![rec_ref.clone()]);
                Ok(ViewSearchSnapshot {
                    delivery_policy_version: CURRENT_DELIVERY_POLICY_VERSION.to_string(),
                    items: items.clone(),
                    sources,
                    stats: ReadStats {
                        searches: 1,
                        query_ms: 1.0,
                        model_ms: 2.0,
                        lexical_ms: 3.0,
                        usage: Usage {
                            input_tokens: 10,
                            output_tokens: 5,
                            usd: 1.0,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    ..Default::default()
                })
            },
        )
        .expect("build_search oracle");

    let expected_built_token =
        "23a77472ec7308b58aeb67495a5878d4ea1a20750497aa0dc221b9d609892bbb";
    assert_eq!(built_rv.version, "search:227a6e2a3169127b1047a5ae");
    assert_eq!(built_rv.revision, expected_built_token);

    let db_built_tok: String = raw
        .write_db()
        .lock()
        .query_row(
            "SELECT token FROM views WHERE id = ?1",
            params!["oracle-view"],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(db_built_tok, expected_built_token);

    let page = read_checked(
        &vs,
        ReadViewRequest {
            id: "oracle-view".to_string(),
            include_delivery_digest: true,
            ..Default::default()
        },
    );
    assert_eq!(page.version, "search:227a6e2a3169127b1047a5ae");
    assert_eq!(page.revision, expected_built_token);
    assert_eq!(page.payload_digest, "6c18c80d73537cd4b9488d0b");
    assert_eq!(page.delivery_id, "dlv_6c18c80d73537cd4");

    vs.close().unwrap();
    raw.close().unwrap();
}
