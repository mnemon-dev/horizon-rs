pub mod bm25;
pub mod digest;
pub mod error;
pub mod jslog;
pub mod lexical;
pub mod migrate;
pub mod query_index;
pub mod retrieval_nlp;
pub mod schema;
pub mod sources_records;
pub mod timelines_ops;
pub mod types;
pub mod vectors;

pub use bm25::{bm25_top, decode_record, lexical_tokens, new_bm25, shown_items, BM25Index};
pub use error::{Result, StoreError, StoreResult};
pub use jslog::js_log;
pub use lexical::tokens;
pub use migrate::{migrate_storage, verify_storage};
pub use retrieval_nlp::{
    add_tokens, detect_intent, extract_entities, extract_entities_indexed, intent_from_str,
    merge_entities, resolve_entities, resolve_entities_indexed, split_words, tokenize,
    valid_entity_mode,
};
pub use schema::{
    business_schema_version, is_unified_dir, make_reference, open, open_overlay,
    open_overlay_for_store, open_reader, open_reader_db, open_reader_overlay,
    open_reader_overlay_for_store, open_tenant, open_unified, overlay_exists, overlay_path,
    retryable, scope_key, sql_placeholders, sqlite_uri, sqlite_uri_for_host, tenant_exists,
    views_exist, ConnPool, DbGuard, DbSlot, Overlay, PooledConn, RuntimeHandle, Store,
    UnchangedCheckFn,
};
pub use sources_records::{
    chunk_line_owners, conversation_archive, decode_conversation_archive, dialogue_lines,
    document_projection, encode_record, evidence_date, insert_write_receipt_tx,
    load_citation_metadata, load_citation_origins, load_evidence, note_chunks, pack_conversation,
    record_json, source_document_identity, valid_source_id, validate_put_document,
    validate_source_spec, write, write_conversation,
};
pub use timelines_ops::{
    advance_fact, compare_event_at, current_fact_index, empty_timeline_state,
    encode_request_digest, event_threads, insert_view_version_tx, marshal_batch_records_json,
    match_request_digest, memory_size, normalize_fact_value_chain, normalize_step_kind,
    pending_for_targets, project_timeline_memory, public_request_digest, remove_pending_in_place,
    source_batch_ready, visible_references, visible_source_heads, visible_source_heads_with_state,
    visible_timeline_memory,
};
pub use types::*;
pub use vectors::vector_dot;

#[cfg(test)]
mod parity_index_tests;
