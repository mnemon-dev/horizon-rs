use crate::error::{StoreError, StoreResult};
use crate::schema::{
    is_head_record, make_reference, resolve_revision, scope_key, sql_placeholders, visible_record,
    InternalRecord, Overlay, Store,
};
use crate::timelines_ops::{
    empty_timeline_state, match_request_digest, memory_size, project_timeline_memory,
};
use crate::types::*;
use chrono::{DateTime, Datelike, NaiveDate, NaiveDateTime, TimeZone, Timelike, Utc};
use rusqlite::{params, params_from_iter, Connection, OptionalExtension, Transaction};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map as JsonMap, Value as JsonValue};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::Ordering as AtomicOrdering;
use std::sync::Arc;

const DIALOGUE_LINE_LIMIT: usize = 540;
const NOTE_CHUNK_LIMIT: usize = 600;
const MAX_SESSION_ID_BYTES: usize = 256;
const MAX_ROLE_BYTES: usize = 64;

pub fn valid_source_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'))
}

pub fn source_document_identity(source: &str, document: &str) -> String {
    source_identity("document", source, document)
}

pub(crate) fn source_identity(kind: &str, source: &str, document: &str) -> String {
    let input = format!("{source}\x00{document}");
    let full = horizon_safety::sha256_hex(&input);
    format!("{kind}-{}", &full[..32])
}

fn now_rfc3339_nano() -> String {
    format_go_rfc3339_nano(Utc::now())
}

/// Formats UTC DateTime matching Go's `time.RFC3339Nano` (trims trailing fractional zeros,
/// omits dot when nanoseconds == 0, uses `Z` suffix, supports negative and >4-digit years).
fn format_go_rfc3339_nano(dt: DateTime<Utc>) -> String {
    let year = dt.year();
    let y_str = if year < 0 {
        format!("-{:04}", -(year as i64))
    } else {
        format!("{year:04}")
    };
    let base = format!(
        "{y_str}-{:02}-{:02}T{:02}:{:02}:{:02}",
        dt.month(),
        dt.day(),
        dt.hour(),
        dt.minute(),
        dt.second()
    );
    let nanos = dt.timestamp_subsec_nanos();
    if nanos == 0 {
        format!("{base}Z")
    } else {
        let frac = format!("{nanos:09}");
        let trimmed = frac.trim_end_matches('0');
        format!("{base}.{trimmed}Z")
    }
}

fn parse_rfc3339_utc(s: &str) -> Option<DateTime<Utc>> {
    crate::types::parse_go_rfc3339_nano(s).map(|t| t.utc)
}

fn parse_archive_time(stamp: &str) -> StoreResult<DateTime<Utc>> {
    if let Some(parsed) = crate::types::parse_go_rfc3339_nano(stamp) {
        return Ok(parsed.utc);
    }
    let Some((date, clock)) = stamp.split_once('T') else {
        return Err(StoreError::other("invalid archived timestamp"));
    };
    if date.len() < 10 || !date.is_char_boundary(date.len() - 6) {
        return Err(StoreError::other("invalid archived timestamp"));
    }
    let year: i32 = date[..date.len() - 6]
        .parse()
        .map_err(|e| StoreError::other(format!("invalid archived timestamp: {e}")))?;
    let tmpl_str = format!("2000{}T{clock}", &date[date.len() - 6..]);
    let Some(tmpl) = crate::types::parse_go_rfc3339_nano(&tmpl_str) else {
        return Err(StoreError::other("invalid archived timestamp"));
    };
    let tmpl_local = tmpl
        .utc
        .naive_utc()
        .checked_add_signed(chrono::TimeDelta::seconds(tmpl.offset_secs as i64))
        .ok_or_else(|| StoreError::other("invalid archived timestamp"))?;
    let actual_year = year + (tmpl_local.year() - 2000);
    let Some(nd) = NaiveDate::from_ymd_opt(actual_year, tmpl_local.month(), tmpl_local.day()) else {
        return Err(StoreError::other("invalid archived timestamp"));
    };
    let nanos = tmpl_local.and_utc().timestamp_subsec_nanos();
    let Some(local_ndt) = nd.and_hms_nano_opt(
        tmpl_local.hour(),
        tmpl_local.minute(),
        tmpl_local.second(),
        nanos,
    ) else {
        return Err(StoreError::other("invalid archived timestamp"));
    };
    let formatted = crate::types::GoRfc3339Time::format_local_parts(
        actual_year,
        tmpl_local.month(),
        tmpl_local.day(),
        tmpl_local.hour(),
        tmpl_local.minute(),
        tmpl_local.second(),
        nanos,
        tmpl.offset_secs,
    );
    if formatted != stamp {
        return Err(StoreError::other("invalid archived timestamp"));
    }
    let Some(utc_ndt) =
        local_ndt.checked_sub_signed(chrono::TimeDelta::seconds(tmpl.offset_secs as i64))
    else {
        return Err(StoreError::other("invalid archived timestamp"));
    };
    Ok(DateTime::from_naive_utc_and_offset(utc_ndt, Utc))
}

fn write_canonical_json_value(val: &JsonValue, out: &mut String) {
    match val {
        JsonValue::Object(map) => {
            let mut sorted: Vec<(&String, &JsonValue)> = map.iter().collect();
            sorted.sort_by(|a, b| a.0.cmp(b.0));
            out.push('{');
            for (idx, (k, v)) in sorted.into_iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push_str(&horizon_safety::stringify_json(k).unwrap_or_else(|_| "\"\"".to_string()));
                out.push(':');
                write_canonical_json_value(v, out);
            }
            out.push('}');
        }
        JsonValue::Array(arr) => {
            out.push('[');
            for (idx, item) in arr.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical_json_value(item, out);
            }
            out.push(']');
        }
        _ => {
            out.push_str(&horizon_safety::stringify_json(val).unwrap_or_else(|_| "null".to_string()));
        }
    }
}

/// Serializes `RecordValue` matching Go's `recordJSON(value)` byte-for-byte,
/// including `SessionPosition` struct field order (`session`, `turn`, `ordinal`)
/// inside `value.data["position"]` and lexicographically sorted map keys everywhere else.
pub fn record_json(value: &RecordValue) -> String {
    let mut out = String::with_capacity(256 + value.content.len());
    let push_kv_str = |buf: &mut String, key: &str, v: &str, comma: bool| {
        if comma {
            buf.push(',');
        }
        buf.push('"');
        buf.push_str(key);
        buf.push_str("\":");
        buf.push_str(&horizon_safety::stringify_json(v).unwrap_or_else(|_| "\"\"".to_string()));
    };

    out.push('{');
    push_kv_str(&mut out, "id", &value.id, false);
    push_kv_str(&mut out, "kind", &value.kind, true);
    push_kv_str(&mut out, "title", &value.title, true);
    push_kv_str(&mut out, "content", &value.content, true);
    push_kv_str(&mut out, "scope", &value.scope, true);
    if let Some(ws) = &value.workspace_id {
        push_kv_str(&mut out, "workspaceId", ws, true);
    }
    if let Some(sess) = &value.session_id {
        push_kv_str(&mut out, "sessionId", sess, true);
    }
    if let Some(date) = &value.date {
        push_kv_str(&mut out, "date", date, true);
    }
    push_kv_str(&mut out, "state", &value.state, true);

    out.push_str(",\"data\":");
    out.push('{');
    for (idx, (k, v)) in value.data.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&horizon_safety::stringify_json(k).unwrap_or_else(|_| "\"\"".to_string()));
        out.push(':');
        if k == "position" {
            if let Ok(pos) = serde_json::from_value::<SessionPosition>(v.clone()) {
                out.push_str(
                    &horizon_safety::stringify_json(&pos).unwrap_or_else(|_| "null".to_string()),
                );
                continue;
            }
        }
        write_canonical_json_value(v, &mut out);
    }
    out.push('}');

    out.push_str(&format!(
        ",\"signals\":{},\"version\":{}",
        value.signals, value.version
    ));
    push_kv_str(&mut out, "createdAt", &value.created_at, true);
    push_kv_str(&mut out, "updatedAt", &value.updated_at, true);
    out.push_str(",\"history\":[");
    for (idx, item) in value.history.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_canonical_json_value(item, &mut out);
    }
    out.push_str("]}");
    out
}

pub fn encode_record(value: &RecordValue, text: &str) -> Upsert {
    Upsert {
        record_json: record_json(value),
        search_text: text.to_string(),
        vector_text: text.to_string(),
    }
}

pub fn evidence_date(value: &RecordValue) -> String {
    let event_at = value
        .data
        .get("eventAt")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if value.data.get("format").and_then(|v| v.as_str()) == Some("text-v1") {
        return event_at.to_string();
    }
    if !event_at.is_empty() {
        return event_at.to_string();
    }
    if let Some(d) = &value.date {
        if !d.is_empty() {
            return d.clone();
        }
    }
    value.created_at.clone()
}

fn validate_write_scope(req: &WriteRequest) -> StoreResult<()> {
    match req.scope.as_str() {
        "global" | "daily" => {
            if !req.workspace_id.is_empty() || !req.session_id.is_empty() {
                return Err(StoreError::other(
                    "global/daily writes cannot carry workspace or session",
                ));
            }
        }
        "project" => {
            if !Path::new(&req.workspace_id).is_absolute() || !req.session_id.is_empty() {
                return Err(StoreError::other(
                    "project writes require an absolute workspace and no session",
                ));
            }
        }
        "session" => {
            if req.session_id.is_empty()
                || (!req.workspace_id.is_empty() && !Path::new(&req.workspace_id).is_absolute())
            {
                return Err(StoreError::other(
                    "session writes require a session and an optional absolute workspace",
                ));
            }
        }
        _ => return Err(StoreError::other("unsupported scope")),
    }
    Ok(())
}

fn prepare_write(req: &mut WriteRequest) -> StoreResult<()> {
    if req.scope.is_empty() {
        req.scope = "global".to_string();
    }
    validate_write_scope(req)?;
    if req.id.is_empty() {
        req.id = uuid::Uuid::new_v4().to_string();
    }
    if !valid_source_id(&req.id) {
        return Err(StoreError::other("invalid document id"));
    }
    Ok(())
}

fn build_document(
    req: &WriteRequest,
    at: DateTime<Utc>,
    content: &str,
    spans: &[(usize, usize)],
    extras: Option<&[BTreeMap<String, JsonValue>]>,
) -> (Vec<Upsert>, WriteResult) {
    let now = now_rfc3339_nano();
    let day = at.format("%Y-%m-%d").to_string();
    let event_at = if req.at.is_empty() {
        format_go_rfc3339_nano(at)
    } else if let Some(parsed) = crate::types::parse_go_rfc3339_nano(&req.at) {
        parsed.format_rfc3339_nano()
    } else {
        format_go_rfc3339_nano(at)
    };

    let mut parent_data = BTreeMap::new();
    parent_data.insert("source".to_string(), JsonValue::String(req.source.clone()));
    parent_data.insert("eventAt".to_string(), JsonValue::String(event_at.clone()));

    let mut value = RecordValue {
        id: req.id.clone(),
        kind: "memory-document".to_string(),
        title: "Original document".to_string(),
        content: content.to_string(),
        scope: req.scope.clone(),
        workspace_id: if req.workspace_id.is_empty() {
            None
        } else {
            Some(req.workspace_id.clone())
        },
        session_id: if req.session_id.is_empty() {
            None
        } else {
            Some(req.session_id.clone())
        },
        date: Some(day),
        state: "archived".to_string(),
        data: parent_data,
        signals: 1,
        version: 1,
        created_at: now.clone(),
        updated_at: now,
        history: Vec::new(),
    };

    let parent = encode_record(&value, "");
    let mut upserts = Vec::with_capacity(1 + spans.len());
    let doc_ref = make_reference(&req.id, &parent.record_json);
    upserts.push(parent);

    let mut records = Vec::with_capacity(spans.len());
    for (ordinal, &(start, end)) in spans.iter().enumerate() {
        value.id = format!("{}-{ordinal:05}", req.id);
        value.kind = "memory-record".to_string();
        value.title = "Original record".to_string();
        value.content = content[start..end].to_string();
        value.state = "active".to_string();
        let mut child_data = BTreeMap::new();
        child_data.insert("source".to_string(), JsonValue::String(req.source.clone()));
        child_data.insert("eventAt".to_string(), JsonValue::String(event_at.clone()));
        child_data.insert("documentID".to_string(), JsonValue::String(req.id.clone()));
        child_data.insert("start".to_string(), json!(start));
        child_data.insert("end".to_string(), json!(end));
        if let Some(ext_list) = extras {
            if let Some(extra) = ext_list.get(ordinal) {
                for (k, v) in extra {
                    child_data.insert(k.clone(), v.clone());
                }
            }
        }
        value.data = child_data;
        let upsert = encode_record(&value, &value.content);
        let rref = make_reference(&value.id, &upsert.record_json);
        upserts.push(upsert);
        records.push(rref);
    }

    (
        upserts,
        WriteResult {
            revision: String::new(),
            document: doc_ref,
            records,
        },
    )
}

fn put_document(
    store: &Store,
    upserts: Vec<Upsert>,
    mut result: WriteResult,
) -> StoreResult<WriteResult> {
    let mut ids = Vec::with_capacity(upserts.len());
    if upserts.len() == 1 + result.records.len() && !result.document.id.is_empty() {
        ids.push(result.document.id.clone());
        for rec in &result.records {
            ids.push(rec.id.clone());
        }
    } else {
        for up in &upserts {
            if let Ok(val) = crate::types::decode_json_lenient::<RecordValue>(&up.record_json) {
                ids.push(val.id);
            }
        }
    }
    let snapshot = store.get(GetRequest {
        revision: String::new(),
        ids: Some(ids),
    })?;
    if !snapshot.records.is_empty() {
        return Err(StoreError::DocumentExists);
    }
    result.revision = store.put(PutRequest {
        expected_revision: Some(snapshot.revision),
        upsert: upserts,
        ..Default::default()
    })?;
    Ok(result)
}

pub fn write(store: &Store, mut req: WriteRequest) -> StoreResult<WriteResult> {
    if req.text.is_empty() || req.text.len() > 4_000_000 || req.source.len() > 4096 {
        return Err(StoreError::other(
            "write requires valid UTF-8 text of 1–4000000 bytes and a bounded source",
        ));
    }
    prepare_write(&mut req)?;
    let at = if req.at.is_empty() {
        Utc::now()
    } else {
        let parsed = crate::types::parse_go_rfc3339_nano(&req.at)
            .ok_or_else(|| StoreError::other("at must be RFC3339"))?;
        req.at = parsed.format_rfc3339_nano();
        parsed.utc
    };
    let mut spans = Vec::new();
    let mut start = 0usize;
    while start < req.text.len() {
        let end = horizon_safety::rune_end(&req.text, start, 600);
        spans.push((start, end));
        start = end;
    }
    let (upserts, result) = build_document(&req, at, &req.text, &spans, None);
    put_document(store, upserts, result)
}

pub fn load_evidence(
    store: &Store,
    revision: &str,
    scope: Scope,
    ids: &[String],
) -> StoreResult<Vec<Evidence>> {
    store.load_evidence_at(revision, scope, ids)
}

pub fn load_citation_origins(
    store: &Store,
    rev_hash: &str,
    ids: &[String],
) -> StoreResult<HashMap<String, Vec<CitationMetadata>>> {
    store.load_citation_origins(rev_hash, ids)
}

pub fn load_citation_metadata(
    store: &Store,
    revision: &str,
    ids: &[String],
) -> StoreResult<HashMap<String, CitationMetadata>> {
    let origins = load_citation_origins(store, revision, ids)?;
    let mut out = HashMap::with_capacity(origins.len());
    for (id, mut list) in origins {
        if !list.is_empty() {
            out.insert(id, list.swap_remove(0));
        }
    }
    Ok(out)
}

// === Conversation packing & archive (`conversation.go`, `conversation_archive.go`) ===

#[derive(Clone)]
struct DialogueLine {
    text: String,
    role: String,
    offset: usize,
}

#[derive(Serialize, Deserialize)]
struct ArchivedMessage {
    role: String,
    content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    at: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct ConversationOriginal {
    #[serde(rename = "sessionId")]
    session_id: String,
    messages: Vec<ArchivedMessage>,
    #[serde(
        rename = "requestDigest",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    request_digest: String,
}

fn validate_conversation(req: &ConversationRequest) -> StoreResult<()> {
    if req.messages.is_empty() || req.messages.len() > MAX_CONVERSATION_MESSAGES {
        return Err(StoreError::other("conversation requires 1–10000 messages"));
    }
    if req.session_id.is_empty()
        || req.session_id.len() > MAX_SESSION_ID_BYTES
        || req.session_id.contains(['\r', '\n'])
    {
        return Err(StoreError::other(
            "conversation requires a single-line UTF-8 session id of 1–256 bytes",
        ));
    }
    if req.source.len() > 2048 {
        return Err(StoreError::other("conversation source is too long"));
    }
    let mut total = 0usize;
    for msg in &req.messages {
        let trimmed_role = msg.role.trim_matches(horizon_safety::is_js_space);
        if trimmed_role.is_empty()
            || msg.role.len() > MAX_ROLE_BYTES
            || msg.role.contains(['\r', '\n'])
        {
            return Err(StoreError::other(
                "every message needs a single-line UTF-8 role of 1–64 bytes",
            ));
        }
        total += msg.content.len();
    }
    if total > MAX_CONVERSATION_BYTES {
        return Err(StoreError::other(
            "conversation exceeds 100000 bytes of message text",
        ));
    }
    Ok(())
}

fn is_go_zero_time(dt: &DateTime<Utc>) -> bool {
    dt.year() == 1
        && dt.month() == 1
        && dt.day() == 1
        && dt.hour() == 0
        && dt.minute() == 0
        && dt.second() == 0
        && dt.nanosecond() == 0
}

fn conversation_start(req: &ConversationRequest) -> Option<DateTime<Utc>> {
    req.messages
        .iter()
        .filter_map(|m| m.at)
        .find(|dt| !is_go_zero_time(dt))
}

fn build_dialogue_lines(msgs: &[ConversationMessage], mut limit: usize) -> Vec<DialogueLine> {
    if limit < 1 {
        limit = 1;
    }
    let mut lines = Vec::new();
    for msg in msgs {
        let prefix_str = format!("{}: ", msg.role);
        let prefix = horizon_safety::js_len(&prefix_str) as isize;
        let mut rest = format!(
            "{}: {}",
            msg.role,
            horizon_safety::collapse_space(&msg.content)
        );
        let mut offset: isize = -prefix;
        while horizon_safety::js_len(&rest) > limit {
            let mut cut = horizon_safety::js_offset(&rest, limit);
            let window_end = horizon_safety::js_offset(&rest, limit + 1);
            let window = &rest[..window_end];
            if let Some(space) = window.rfind(' ') {
                if horizon_safety::js_len(&rest[..space]) > limit / 2 {
                    cut = space;
                }
            }
            if cut == 0 {
                if let Some(ch) = rest.chars().next() {
                    cut = ch.len_utf8();
                }
            }
            lines.push(DialogueLine {
                text: rest[..cut].to_string(),
                role: msg.role.clone(),
                offset: offset.max(0) as usize,
            });
            let next = rest[cut..]
                .trim_start_matches(horizon_safety::is_js_space)
                .to_string();
            offset += (horizon_safety::js_len(&rest) - horizon_safety::js_len(&next)) as isize;
            rest = next;
        }
        lines.push(DialogueLine {
            text: rest,
            role: msg.role.clone(),
            offset: offset.max(0) as usize,
        });
    }
    lines
}

fn group_chunks(
    heading: &str,
    lines: Vec<DialogueLine>,
    limit: usize,
) -> (Vec<String>, Vec<Vec<DialogueLine>>) {
    let mut chunks = Vec::new();
    let mut members = Vec::new();
    let mut cur_chunk: Vec<DialogueLine> = Vec::new();
    let mut size = 0usize;
    let heading_len = horizon_safety::js_len(heading);

    let flush = |chunk: &[DialogueLine],
                 chunks_out: &mut Vec<String>,
                 members_out: &mut Vec<Vec<DialogueLine>>| {
        let joined = chunk
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        chunks_out.push(format!("{heading}:\n{joined}"));
        members_out.push(chunk.to_vec());
    };

    for line in lines {
        if line.text.trim_matches(horizon_safety::is_js_space).is_empty() {
            continue;
        }
        let line_len = horizon_safety::js_len(&line.text);
        if !cur_chunk.is_empty() && size + 1 + line_len + heading_len > limit {
            flush(&cur_chunk, &mut chunks, &mut members);
            cur_chunk.clear();
            size = 0;
        }
        if !cur_chunk.is_empty() {
            size += 1;
        }
        cur_chunk.push(line);
        size += line_len;
    }
    if !cur_chunk.is_empty() {
        flush(&cur_chunk, &mut chunks, &mut members);
    }
    (chunks, members)
}

fn pack_conversation_with_lines(
    req: &ConversationRequest,
) -> StoreResult<(String, Vec<String>, Vec<Vec<DialogueLine>>)> {
    validate_conversation(req)?;
    let mut heading = format!("Conversation {}", req.session_id);
    if let Some(at) = conversation_start(req) {
        let wd = match at.weekday() {
            chrono::Weekday::Mon => "Mon",
            chrono::Weekday::Tue => "Tue",
            chrono::Weekday::Wed => "Wed",
            chrono::Weekday::Thu => "Thu",
            chrono::Weekday::Fri => "Fri",
            chrono::Weekday::Sat => "Sat",
            chrono::Weekday::Sun => "Sun",
        };
        heading.push_str(&format!(
            " on {} ({wd}) {}",
            at.format("%Y/%m/%d"),
            at.format("%H:%M")
        ));
    }
    let (chunks, lines) = group_chunks(
        &heading,
        build_dialogue_lines(&req.messages, DIALOGUE_LINE_LIMIT),
        NOTE_CHUNK_LIMIT,
    );
    Ok((chunks.join("\n\n"), chunks, lines))
}

pub fn pack_conversation(req: &ConversationRequest) -> StoreResult<(String, Vec<String>)> {
    let (parent, chunks, _) = pack_conversation_with_lines(req)?;
    Ok((parent, chunks))
}

pub fn dialogue_lines(msgs: &[ConversationMessage], limit: usize) -> Vec<String> {
    build_dialogue_lines(msgs, limit)
        .into_iter()
        .map(|l| l.text)
        .collect()
}

pub fn note_chunks(heading: &str, lines: &[String], limit: usize) -> Vec<String> {
    let mut flat = Vec::new();
    for block in lines {
        for line in block.split('\n') {
            flat.push(DialogueLine {
                text: line.to_string(),
                role: String::new(),
                offset: 0,
            });
        }
    }
    group_chunks(heading, flat, limit).0
}

pub fn chunk_line_owners(data: &BTreeMap<String, JsonValue>) -> Vec<ChunkLineOwner> {
    let Some(raw) = data.get("lines").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    if raw.is_empty() {
        return Vec::new();
    }
    let mut owners = Vec::with_capacity(raw.len());
    for item in raw {
        let Some(entry) = item.as_object() else {
            return Vec::new();
        };
        let Some(role) = entry.get("role").and_then(|v| v.as_str()) else {
            return Vec::new();
        };
        let Some(offset_num) = entry.get("offset") else {
            return Vec::new();
        };
        let offset = if let Some(u) = offset_num.as_u64() {
            u as usize
        } else if let Some(f) = offset_num.as_f64() {
            if f < 0.0 {
                return Vec::new();
            }
            f as usize
        } else {
            return Vec::new();
        };
        owners.push(ChunkLineOwner {
            role: role.to_string(),
            offset,
        });
    }
    owners
}

pub fn conversation_archive(req: &ConversationRequest) -> StoreResult<String> {
    validate_conversation(req)?;
    let orig = ConversationOriginal {
        session_id: req.session_id.clone(),
        request_digest: req.request_digest.clone(),
        messages: req
            .messages
            .iter()
            .map(|m| ArchivedMessage {
                role: m.role.clone(),
                content: m.content.clone(),
                at: m.at.map(format_go_rfc3339_nano),
            })
            .collect(),
    };
    horizon_safety::stringify_json(&orig).map_err(|e| StoreError::other(e.to_string()))
}

pub fn decode_conversation_archive(content: &str) -> StoreResult<ConversationRequest> {
    let orig: ConversationOriginal = crate::types::decode_json_lenient(content)?;
    let mut msgs = Vec::with_capacity(orig.messages.len());
    for m in orig.messages {
        let at = match m.at {
            Some(stamp) => Some(parse_archive_time(&stamp)?),
            None => None,
        };
        msgs.push(ConversationMessage {
            role: m.role,
            content: m.content,
            at,
        });
    }
    let req = ConversationRequest {
        id: String::new(),
        messages: msgs,
        session_id: orig.session_id,
        source: String::new(),
        scope: String::new(),
        workspace_id: None,
        request_digest: orig.request_digest,
    };
    validate_conversation(&req)?;
    Ok(req)
}

pub fn document_projection(value: &RecordValue) -> StoreResult<String> {
    let fmt = value
        .data
        .get("conversationFormat")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if fmt.is_empty() {
        return Ok(value.content.clone());
    }
    if fmt != CONVERSATION_FORMAT {
        return Err(StoreError::other(format!(
            "unsupported conversation format {fmt:?}"
        )));
    }
    let orig = decode_conversation_archive(&value.content)
        .map_err(|e| StoreError::other(format!("invalid original conversation: {e}")))?;
    let (proj, _) = pack_conversation(&orig)?;
    Ok(proj)
}

pub fn write_conversation(store: &Store, req: ConversationRequest) -> StoreResult<WriteResult> {
    let (parent, chunks, lines) = pack_conversation_with_lines(&req)?;
    let original = conversation_archive(&req)?;
    let mut write_req = WriteRequest {
        id: req.id.clone(),
        text: String::new(),
        source: req.source.clone(),
        at: String::new(),
        scope: req.scope.clone(),
        workspace_id: req.workspace_id.clone().unwrap_or_default(),
        session_id: if req.scope == "session" {
            req.session_id.clone()
        } else {
            String::new()
        },
    };
    prepare_write(&mut write_req)?;
    let at = conversation_start(&req).unwrap_or_else(Utc::now);
    let mut spans = Vec::with_capacity(chunks.len());
    let mut extras = Vec::with_capacity(chunks.len());
    let mut offset = 0usize;
    for (i, chunk) in chunks.iter().enumerate() {
        spans.push((offset, offset + chunk.len()));
        offset += chunk.len() + 2; // "\n\n"
        let owners: Vec<JsonValue> = lines[i]
            .iter()
            .map(|l| json!({ "offset": l.offset, "role": l.role }))
            .collect();
        let mut ext = BTreeMap::new();
        ext.insert(
            "session".to_string(),
            JsonValue::String(req.session_id.clone()),
        );
        ext.insert("lines".to_string(), JsonValue::Array(owners));
        extras.push(ext);
    }
    let (mut upserts, mut result) = build_document(&write_req, at, &parent, &spans, Some(&extras));
    let mut archived: RecordValue = crate::types::decode_json_lenient(&upserts[0].record_json)?;
    archived.content = original;
    archived.data.insert(
        "conversationFormat".to_string(),
        JsonValue::String(CONVERSATION_FORMAT.to_string()),
    );
    upserts[0] = encode_record(&archived, "");
    result.document = make_reference(&archived.id, &upserts[0].record_json);
    put_document(store, upserts, result)
}

// === Markdown / Frontmatter / ATX heading chunking (`source_record_ext.go`) ===

#[derive(Default)]
struct ChunkSpan {
    start: usize,
    end: usize,
    heading: String,
    anchor: String,
    role: String,
}

#[derive(Default)]
struct MarkdownInspection {
    fm_title: String,
    fm_event_at: String,
    fm_supersedes: Vec<String>,
    lexical_terms: Vec<String>,
    spans: Vec<ChunkSpan>,
}

fn is_media_ext(path_str: &str) -> bool {
    let lower = path_str.to_ascii_lowercase();
    [
        ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".bmp", ".ico", ".mp3", ".mp4", ".wav",
        ".mov", ".pdf",
    ]
    .iter()
    .any(|ext| lower.ends_with(ext))
}

fn clean_single_line(s: &str, max_bytes: usize) -> String {
    let mut out = String::new();
    let mut last_space = false;
    for r in s.trim().chars() {
        if r == '\n' || r == '\r' || r == '\t' || r.is_control() {
            if !out.is_empty() && !last_space {
                out.push(' ');
                last_space = true;
            }
            continue;
        }
        last_space = r == ' ';
        if out.len() + r.len_utf8() > max_bytes {
            break;
        }
        out.push(r);
    }
    out.trim().to_string()
}

fn split_leading_frontmatter(content: &str, max_bytes: usize) -> Option<(&str, usize)> {
    let open_len = if content.starts_with("---\n") {
        4
    } else if content.starts_with("---\r\n") {
        5
    } else {
        return None;
    };
    let limit = content.len().min(max_bytes);
    let bytes = content.as_bytes();
    let mut pos = open_len;
    while pos < limit {
        let mut line_end = pos;
        while line_end < bytes.len() && bytes[line_end] != b'\n' {
            line_end += 1;
        }
        if line_end > limit {
            return None;
        }
        let next_pos = if line_end < bytes.len() && bytes[line_end] == b'\n' {
            line_end + 1
        } else {
            line_end
        };
        let trimmed = content[pos..line_end].trim_end_matches(['\r', ' ']);
        if trimmed == "---" || trimmed == "..." {
            return Some((&content[open_len..pos], next_pos));
        }
        pos = next_pos;
    }
    None
}

enum YamlFmVal {
    Scalar(String),
    Seq(Vec<String>),
    Other,
}

fn parse_yaml_double_quoted(s: &str) -> Option<(String, &str)> {
    let rest = s.strip_prefix('"')?;
    let mut out = String::with_capacity(rest.len());
    let mut chars = rest.char_indices();
    while let Some((idx, ch)) = chars.next() {
        if ch == '"' {
            return Some((out, &rest[idx + 1..]));
        }
        if ch == '\\' {
            let (_, esc) = chars.next()?;
            match esc {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '0' => out.push('\0'),
                'b' => out.push('\x08'),
                'f' => out.push('\x0c'),
                'u' => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        let (_, hc) = chars.next()?;
                        hex.push(hc);
                    }
                    let cp = u32::from_str_radix(&hex, 16).ok()?;
                    out.push(char::from_u32(cp)?);
                }
                'U' => {
                    let mut hex = String::with_capacity(8);
                    for _ in 0..8 {
                        let (_, hc) = chars.next()?;
                        hex.push(hc);
                    }
                    let cp = u32::from_str_radix(&hex, 16).ok()?;
                    out.push(char::from_u32(cp)?);
                }
                _ => out.push(esc),
            }
        } else {
            out.push(ch);
        }
    }
    None
}

fn parse_yaml_single_quoted(s: &str) -> Option<(String, &str)> {
    let rest = s.strip_prefix('\'')?;
    let mut out = String::with_capacity(rest.len());
    let bytes = rest.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\'' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                out.push('\'');
                i += 2;
                continue;
            }
            return Some((out, &rest[i + 1..]));
        }
        let ch = rest[i..].chars().next()?;
        out.push(ch);
        i += ch.len_utf8();
    }
    None
}

fn is_yaml_comment_or_empty(s: &str) -> bool {
    let t = s.trim();
    t.is_empty() || t.starts_with('#')
}

/// Parses a YAML scalar token:
/// - `None` indicates invalid YAML syntax (e.g. unclosed quotes/brackets) -> abort frontmatter
/// - `Some(None)` indicates empty / `null` / `~`
/// - `Some(Some(val))` indicates a valid trimmed scalar string
fn parse_yaml_scalar_token(s: &str) -> Option<Option<String>> {
    let t = s.trim();
    if t.is_empty() || t.starts_with('#') {
        return Some(None);
    }
    if t.starts_with('"') {
        let (val, rem) = parse_yaml_double_quoted(t)?;
        if !is_yaml_comment_or_empty(rem) {
            return None;
        }
        return Some(Some(val.trim().to_string()));
    }
    if t.starts_with('\'') {
        let (val, rem) = parse_yaml_single_quoted(t)?;
        if !is_yaml_comment_or_empty(rem) {
            return None;
        }
        return Some(Some(val.trim().to_string()));
    }
    if matches!(
        t.as_bytes()[0],
        b'[' | b']' | b'{' | b'}' | b'*' | b'&' | b'!' | b'|' | b'>' | b'%' | b'@' | b'`'
    ) {
        return None;
    }
    let plain = if let Some(idx) = t.find(" #") {
        t[..idx].trim()
    } else {
        t
    };
    if plain.contains(": ") || plain.ends_with(':') {
        return None;
    }
    if matches!(plain, "" | "null" | "Null" | "NULL" | "~") {
        return Some(None);
    }
    Some(Some(plain.to_string()))
}

fn parse_yaml_flow_seq(s: &str) -> Option<Vec<String>> {
    let rest = s.trim().strip_prefix('[')?;
    let bytes = rest.as_bytes();
    let mut items = Vec::new();
    let mut seg_start = 0usize;
    let mut i = 0usize;
    let mut depth_bracket = 1usize;
    let mut depth_brace = 0usize;
    let mut end_idx: Option<usize> = None;

    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                let (_, after_q) = parse_yaml_double_quoted(&rest[i..])?;
                i = rest.len() - after_q.len();
                continue;
            }
            b'\'' => {
                let (_, after_q) = parse_yaml_single_quoted(&rest[i..])?;
                i = rest.len() - after_q.len();
                continue;
            }
            b'[' => depth_bracket += 1,
            b']' => {
                depth_bracket -= 1;
                if depth_bracket == 0 {
                    if depth_brace != 0 {
                        return None;
                    }
                    let seg = rest[seg_start..i].trim();
                    if !seg.is_empty() {
                        if let Some(val) = parse_yaml_scalar_token(seg)? {
                            if !val.is_empty() {
                                items.push(val);
                            }
                        }
                    }
                    end_idx = Some(i + 1);
                    break;
                }
            }
            b'{' => depth_brace += 1,
            b'}' => {
                if depth_brace == 0 {
                    return None;
                }
                depth_brace -= 1;
            }
            b',' if depth_bracket == 1 && depth_brace == 0 => {
                let seg = rest[seg_start..i].trim();
                if seg.is_empty() {
                    return None;
                }
                if let Some(val) = parse_yaml_scalar_token(seg)? {
                    if !val.is_empty() {
                        items.push(val);
                    }
                }
                seg_start = i + 1;
            }
            _ => {}
        }
        let ch = rest[i..].chars().next()?;
        i += ch.len_utf8();
    }

    let after_close = &rest[end_idx?..];
    if !is_yaml_comment_or_empty(after_close) {
        return None;
    }
    Some(items)
}

fn validate_yaml_flow_map(s: &str) -> bool {
    let Some(rest) = s.trim().strip_prefix('{') else {
        return false;
    };
    let bytes = rest.as_bytes();
    let mut i = 0usize;
    let mut depth = 1usize;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                let Some((_, after_q)) = parse_yaml_double_quoted(&rest[i..]) else {
                    return false;
                };
                i = rest.len() - after_q.len();
                continue;
            }
            b'\'' => {
                let Some((_, after_q)) = parse_yaml_single_quoted(&rest[i..]) else {
                    return false;
                };
                i = rest.len() - after_q.len();
                continue;
            }
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return is_yaml_comment_or_empty(&rest[i + 1..]);
                }
            }
            _ => {}
        }
        let Some(ch) = rest[i..].chars().next() else {
            return false;
        };
        i += ch.len_utf8();
    }
    false
}

fn parse_yaml_key(k_raw: &str) -> Option<String> {
    let t = k_raw.trim();
    if t.is_empty() {
        return None;
    }
    if t.starts_with('"') {
        let (k, rem) = parse_yaml_double_quoted(t)?;
        if !rem.trim().is_empty() || k.is_empty() {
            return None;
        }
        return Some(k);
    }
    if t.starts_with('\'') {
        let (k, rem) = parse_yaml_single_quoted(t)?;
        if !rem.trim().is_empty() || k.is_empty() {
            return None;
        }
        return Some(k);
    }
    if t.starts_with(['[', '{', '-', '?', ':', '#', '*', '&', '!']) {
        return None;
    }
    Some(t.to_string())
}

fn parse_yaml_frontmatter_map(raw_yaml: &str) -> Option<BTreeMap<String, YamlFmVal>> {
    let mut map: BTreeMap<String, YamlFmVal> = BTreeMap::new();
    let mut current_list_key: Option<String> = None;
    let mut saw_mapping = false;

    for raw_line in raw_yaml.lines() {
        let line = raw_line.trim_end_matches('\r');
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = line.len() - line.trim_start_matches([' ', '\t']).len();
        if trimmed == "-" || trimmed.starts_with("- ") {
            let Some(k) = &current_list_key else {
                return None;
            };
            let rest = trimmed.strip_prefix('-').unwrap_or("").trim();
            if rest.starts_with('[') || rest.starts_with('{') {
                if rest.starts_with('[') {
                    let _ = parse_yaml_flow_seq(rest)?;
                } else if !validate_yaml_flow_map(rest) {
                    return None;
                }
                continue;
            }
            if let Some(item) = parse_yaml_scalar_token(rest)? {
                if !item.is_empty() {
                    if let Some(YamlFmVal::Seq(items)) = map.get_mut(k) {
                        items.push(item);
                    }
                }
            }
            continue;
        }
        if indent > 0 {
            let Some((sub_k, sub_v)) = trimmed.split_once(':') else {
                return None;
            };
            let _ = parse_yaml_key(sub_k)?;
            if !sub_v.is_empty() && !sub_v.starts_with([' ', '\t']) {
                return None;
            }
            let sub_vt = sub_v.trim();
            if !sub_vt.is_empty() && !sub_vt.starts_with('#') {
                if sub_vt.starts_with('[') {
                    let _ = parse_yaml_flow_seq(sub_vt)?;
                } else if sub_vt.starts_with('{') {
                    if !validate_yaml_flow_map(sub_vt) {
                        return None;
                    }
                } else {
                    let _ = parse_yaml_scalar_token(sub_vt)?;
                }
            }
            if let Some(prev_k) = current_list_key.take() {
                if matches!(map.get(&prev_k), Some(YamlFmVal::Seq(v)) if v.is_empty()) {
                    map.insert(prev_k, YamlFmVal::Other);
                }
            }
            continue;
        }
        let Some((k_raw, v_raw)) = line.split_once(':') else {
            return None;
        };
        if !v_raw.is_empty() && !v_raw.starts_with([' ', '\t']) {
            return None;
        }
        let key = parse_yaml_key(k_raw)?;
        saw_mapping = true;
        let val_trimmed = v_raw.trim();
        if val_trimmed.is_empty() || val_trimmed.starts_with('#') {
            current_list_key = Some(key.clone());
            map.insert(key, YamlFmVal::Seq(Vec::new()));
        } else if val_trimmed.starts_with('[') {
            current_list_key = None;
            let items = parse_yaml_flow_seq(val_trimmed)?;
            map.insert(key, YamlFmVal::Seq(items));
        } else if val_trimmed.starts_with('{') {
            current_list_key = None;
            if !validate_yaml_flow_map(val_trimmed) {
                return None;
            }
            map.insert(key, YamlFmVal::Other);
        } else {
            current_list_key = None;
            match parse_yaml_scalar_token(val_trimmed)? {
                Some(scalar) => {
                    map.insert(key, YamlFmVal::Scalar(scalar));
                }
                None => {
                    map.insert(key, YamlFmVal::Other);
                }
            }
        }
    }
    if saw_mapping && !map.is_empty() {
        Some(map)
    } else {
        None
    }
}

fn parse_frontmatter_iso(s: &str) -> String {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if let Some(dt) = parse_rfc3339_utc(trimmed) {
        return format_go_rfc3339_nano(dt);
    }
    for fmt in ["%Y-%m-%d %H:%M:%S %z", "%Y-%m-%d %H:%M:%S%:z"] {
        if let Ok(dt) = DateTime::parse_from_str(trimmed, fmt) {
            return format_go_rfc3339_nano(dt.with_timezone(&Utc));
        }
    }
    for fmt in ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"] {
        if let Ok(ndt) = NaiveDateTime::parse_from_str(trimmed, fmt) {
            return format_go_rfc3339_nano(Utc.from_utc_datetime(&ndt));
        }
    }
    for fmt in ["%Y-%m-%d", "%Y/%m/%d"] {
        if let Ok(nd) = NaiveDate::parse_from_str(trimmed, fmt) {
            if let Some(ndt) = nd.and_hms_opt(0, 0, 0) {
                return format_go_rfc3339_nano(Utc.from_utc_datetime(&ndt));
            }
        }
    }
    String::new()
}

fn fm_scalar_str(val: &YamlFmVal) -> Option<&str> {
    match val {
        YamlFmVal::Scalar(s) => {
            let t = s.trim();
            if t.is_empty() {
                None
            } else {
                Some(t)
            }
        }
        _ => None,
    }
}

fn fm_string_slice(val: &YamlFmVal, split_commas: bool) -> Vec<String> {
    match val {
        YamlFmVal::Scalar(s) => {
            if split_commas && s.contains(',') {
                s.split(',')
                    .map(|p| p.trim().to_string())
                    .filter(|p| !p.is_empty())
                    .collect()
            } else {
                let t = s.trim();
                if t.is_empty() {
                    Vec::new()
                } else {
                    vec![t.to_string()]
                }
            }
        }
        YamlFmVal::Seq(items) => items
            .iter()
            .map(|e| e.trim().to_string())
            .filter(|e| !e.is_empty())
            .collect(),
        YamlFmVal::Other => Vec::new(),
    }
}

fn apply_internal_frontmatter(insp: &mut MarkdownInspection, fm: &BTreeMap<String, YamlFmVal>) {
    let mut date_cand = String::new();
    let mut created_cand = String::new();
    let mut updated_cand = String::new();
    let mut raw_lexical: Vec<String> = Vec::new();

    for (key, val) in fm {
        match key.trim().to_ascii_lowercase().as_str() {
            "title" => {
                if let Some(raw_s) = fm_scalar_str(val) {
                    let s = clean_single_line(raw_s, 512);
                    if !s.is_empty() {
                        insp.fm_title = s;
                    }
                }
            }
            "eventat" | "event_at" => {
                if let Some(raw_s) = fm_scalar_str(val) {
                    let ts = parse_frontmatter_iso(raw_s);
                    if !ts.is_empty() {
                        insp.fm_event_at = ts;
                    }
                }
            }
            "date" => {
                if let Some(raw_s) = fm_scalar_str(val) {
                    let ts = parse_frontmatter_iso(raw_s);
                    if !ts.is_empty() {
                        date_cand = ts;
                    }
                }
            }
            "created" | "created_at" | "createdat" => {
                if let Some(raw_s) = fm_scalar_str(val) {
                    let ts = parse_frontmatter_iso(raw_s);
                    if !ts.is_empty() {
                        created_cand = ts;
                    }
                }
            }
            "updated" | "updated_at" | "updatedat" => {
                if let Some(raw_s) = fm_scalar_str(val) {
                    let ts = parse_frontmatter_iso(raw_s);
                    if !ts.is_empty() {
                        updated_cand = ts;
                    }
                }
            }
            "supersedes" | "replaces" => {
                for s in fm_string_slice(val, false) {
                    let clean = clean_single_line(&s, 512);
                    if !clean.is_empty() {
                        insp.fm_supersedes.push(clean);
                    }
                }
            }
            "aliases" | "alias" => {
                for s in fm_string_slice(val, false) {
                    let clean = clean_single_line(&s, 128);
                    if !clean.is_empty() {
                        raw_lexical.insert(0, clean);
                    }
                }
            }
            "tags" | "tag" => {
                for s in fm_string_slice(val, true) {
                    let stripped = s.strip_prefix('#').unwrap_or(&s);
                    let clean = clean_single_line(stripped, 96);
                    if !clean.is_empty() {
                        raw_lexical.push(clean);
                    }
                }
            }
            _ => {}
        }
    }

    if insp.fm_event_at.is_empty() {
        if !date_cand.is_empty() {
            insp.fm_event_at = date_cand;
        } else if !created_cand.is_empty() {
            insp.fm_event_at = created_cand;
        } else if !updated_cand.is_empty() {
            insp.fm_event_at = updated_cand;
        }
    }

    if !raw_lexical.is_empty() {
        let mut seen = HashSet::new();
        for term in raw_lexical {
            if seen.insert(crate::types::go_strings_to_lower(&term)) {
                insp.lexical_terms.push(term);
                if insp.lexical_terms.len() == 10 {
                    break;
                }
            }
        }
    }
}

fn parse_markdown_fence(s: &str) -> Option<(u8, usize)> {
    if s.len() < 3 {
        return None;
    }
    let ch = s.as_bytes()[0];
    if ch != b'`' && ch != b'~' {
        return None;
    }
    let n = s.bytes().take_while(|&b| b == ch).count();
    if n < 3 {
        return None;
    }
    if ch == b'`' && s[n..].contains('`') {
        return None;
    }
    Some((ch, n))
}

fn parse_atx_heading(s: &str) -> Option<(usize, String)> {
    let lvl = s.bytes().take(7).take_while(|&b| b == b'#').count();
    if lvl == 0 || lvl > 6 {
        return None;
    }
    let rest = &s[lvl..];
    if !rest.is_empty() && !rest.starts_with([' ', '\t']) {
        return None;
    }
    let mut title = rest.trim().to_string();
    let trimmed_hashes = title.trim_end_matches('#');
    if trimmed_hashes.len() != title.len()
        && (trimmed_hashes.is_empty() || trimmed_hashes.ends_with([' ', '\t']))
    {
        title = trimmed_hashes.trim().to_string();
    }
    if title.is_empty() {
        return None;
    }
    Some((lvl, title))
}

fn slugify_anchor(title: &str) -> String {
    let mut out = String::new();
    let mut last_dash = false;
    for r in title.trim().to_lowercase().chars() {
        if r.is_alphabetic() || r.is_numeric() {
            out.push(r);
            last_dash = false;
        } else if (r == '-' || r == '_' || r.is_whitespace()) && !out.is_empty() && !last_dash {
            out.push('-');
            last_dash = true;
        }
    }
    out.trim_matches('-').to_string()
}

fn append_bounded_sub_spans(
    dst: &mut Vec<ChunkSpan>,
    content: &str,
    start: usize,
    end: usize,
    heading: &str,
    anchor: &str,
    role: &str,
    max_runes: usize,
) {
    let mut cur = start;
    while cur < end {
        let mut limit_end = end.min(horizon_safety::rune_end(content, cur, max_runes));
        if limit_end < end {
            let min_break = limit_end.min(horizon_safety::rune_end(content, cur, max_runes / 2));
            let window = &content[min_break..limit_end];
            if let Some(idx) = window.rfind("\n\n") {
                limit_end = min_break + idx + 2;
            } else if let Some(idx) = window.rfind('\n') {
                limit_end = min_break + idx + 1;
            }
        }
        if !content[cur..limit_end].trim().is_empty() {
            dst.push(ChunkSpan {
                start: cur,
                end: limit_end,
                heading: heading.to_string(),
                anchor: anchor.to_string(),
                role: role.to_string(),
            });
        }
        cur = limit_end;
    }
}

fn build_markdown_or_plain_spans(content: &str, mut body_start: usize, role: &str) -> Vec<ChunkSpan> {
    if body_start >= content.len() || content[body_start..].trim().is_empty() {
        body_start = 0;
    }
    let mut markers: Vec<(usize, usize, String)> = Vec::new();
    let mut in_fence = false;
    let mut fence_char = 0u8;
    let mut fence_len = 0usize;
    let bytes = content.as_bytes();
    let mut pos = body_start;

    while pos < content.len() {
        let mut line_end = pos;
        while line_end < bytes.len() && bytes[line_end] != b'\n' {
            line_end += 1;
        }
        let next_pos = if line_end < bytes.len() && bytes[line_end] == b'\n' {
            line_end + 1
        } else {
            line_end
        };
        let line = content[pos..line_end].trim_end_matches('\r');
        let trimmed_left = line.trim_start_matches([' ', '\t']);
        let indent = line.len() - trimmed_left.len();

        if indent <= 3 {
            if let Some((ch, count)) = parse_markdown_fence(trimmed_left) {
                if !in_fence {
                    in_fence = true;
                    fence_char = ch;
                    fence_len = count;
                } else if ch == fence_char
                    && count >= fence_len
                    && trimmed_left[count..].trim().is_empty()
                {
                    in_fence = false;
                }
                pos = next_pos;
                continue;
            }
        }
        if !in_fence && indent <= 3 {
            if let Some((lvl, title)) = parse_atx_heading(trimmed_left) {
                markers.push((pos, lvl, title));
            }
        }
        pos = next_pos;
    }

    let mut out = Vec::new();
    if markers.is_empty() {
        append_bounded_sub_spans(&mut out, content, body_start, content.len(), "", "", role, 600);
        return out;
    }
    if body_start < markers[0].0 && !content[body_start..markers[0].0].trim().is_empty() {
        append_bounded_sub_spans(&mut out, content, body_start, markers[0].0, "", "", role, 600);
    }

    let mut stack: [String; 6] = Default::default();
    let mut slug_counts: HashMap<String, usize> = HashMap::new();
    for (i, (offset, level, title)) in markers.iter().enumerate() {
        let sec_end = markers
            .get(i + 1)
            .map(|m| m.0)
            .unwrap_or(content.len());
        stack[level - 1] = title.clone();
        for item in stack.iter_mut().skip(*level) {
            item.clear();
        }
        let parts: Vec<&str> = stack[..*level]
            .iter()
            .filter(|s| !s.is_empty())
            .map(|s| s.as_str())
            .collect();
        let breadcrumb = clean_single_line(&parts.join(" > "), 1000);
        let base_slug = slugify_anchor(title);
        let anchor = if !base_slug.is_empty() {
            let n = *slug_counts.get(&base_slug).unwrap_or(&0);
            slug_counts.insert(base_slug.clone(), n + 1);
            let raw_anchor = if n == 0 {
                format!("#{base_slug}")
            } else {
                format!("#{base_slug}-{n}")
            };
            clean_single_line(&raw_anchor, 500)
        } else {
            String::new()
        };
        append_bounded_sub_spans(
            &mut out,
            content,
            *offset,
            sec_end,
            &breadcrumb,
            &anchor,
            role,
            600,
        );
    }
    out
}

fn extract_inline_wiki_links(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_code = false;
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'`' {
            in_code = !in_code;
            i += 1;
            continue;
        }
        if in_code {
            i += 1;
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'[' && bytes[i + 1] == b'[' {
            let Some(close_idx) = line[i + 2..].find("]]") else {
                break;
            };
            let mut inner = line[i + 2..i + 2 + close_idx].trim().to_string();
            i = i + 2 + close_idx + 2;
            if inner.is_empty() {
                continue;
            }
            if let Some(pipe) = inner.find('|') {
                inner = inner[..pipe].trim().to_string();
            }
            if let Some(hash) = inner.find('#') {
                inner = inner[..hash].trim().to_string();
            }
            inner = inner.replace('\\', "/").trim().to_string();
            if inner.is_empty() || is_media_ext(&inner) {
                continue;
            }
            let clean = clean_single_line(&inner, 512);
            if !clean.is_empty() {
                out.push(clean);
            }
            continue;
        }
        i += 1;
    }
    out
}

fn scan_body_wiki_links(body: &str, max_count: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut in_fence = false;
    let mut fence_char = 0u8;
    let mut fence_len = 0usize;
    let bytes = body.as_bytes();
    let mut pos = 0usize;

    while pos < body.len() && out.len() < max_count {
        let mut line_end = pos;
        while line_end < bytes.len() && bytes[line_end] != b'\n' {
            line_end += 1;
        }
        let next_pos = if line_end < bytes.len() && bytes[line_end] == b'\n' {
            line_end + 1
        } else {
            line_end
        };
        let line = body[pos..line_end].trim_end_matches('\r');
        let trimmed_left = line.trim_start_matches([' ', '\t']);
        let indent = line.len() - trimmed_left.len();
        if indent <= 3 {
            if let Some((ch, count)) = parse_markdown_fence(trimmed_left) {
                if !in_fence {
                    in_fence = true;
                    fence_char = ch;
                    fence_len = count;
                } else if ch == fence_char
                    && count >= fence_len
                    && trimmed_left[count..].trim().is_empty()
                {
                    in_fence = false;
                }
                pos = next_pos;
                continue;
            }
        }
        if !in_fence {
            for r in extract_inline_wiki_links(line) {
                if seen.insert(r.clone()) {
                    out.push(r);
                    if out.len() >= max_count {
                        break;
                    }
                }
            }
        }
        pos = next_pos;
    }
    out
}

fn inspect_record_content(content: &str, role: &str) -> MarkdownInspection {
    if content.is_empty() {
        return MarkdownInspection::default();
    }
    let mut insp = MarkdownInspection::default();
    let mut body_start = 0usize;
    if role.is_empty() {
        if let Some((raw_yaml, fm_end)) = split_leading_frontmatter(content, 8192) {
            if let Some(fm) = parse_yaml_frontmatter_map(raw_yaml) {
                body_start = fm_end;
                apply_internal_frontmatter(&mut insp, &fm);
            }
        }
    }
    insp.spans = build_markdown_or_plain_spans(content, body_start, role);
    insp
}

pub(crate) fn build_chunk_search_text(
    doc_title: &str,
    heading: &str,
    lexical_terms: &[String],
    chunk_content: &str,
) -> String {
    let mut header_parts: Vec<String> = Vec::new();
    let mut add_if_missing = |s: &str| {
        let s = s.trim();
        if s.is_empty() || chunk_content.contains(s) {
            return;
        }
        if !header_parts.iter().any(|x| x == s) {
            header_parts.push(s.to_string());
        }
    };
    add_if_missing(doc_title);
    add_if_missing(heading);
    for term in lexical_terms {
        add_if_missing(term);
    }
    if header_parts.is_empty() {
        chunk_content.to_string()
    } else {
        format!("{}\n{chunk_content}", header_parts.join(" | "))
    }
}

// === Sources & Source Documents (`sources.go`, `source_documents.go`, `session_position.go`) ===

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct SourceState {
    #[serde(rename = "checkpoint", default)]
    pub checkpoint: i32,
    #[serde(rename = "spec", default)]
    pub spec: SourceSpec,
    #[serde(rename = "readyThrough", default)]
    pub ready_through: i64,
}

impl SourceState {
    pub(crate) fn admits(&self, version: i64) -> bool {
        self.spec.consolidation == "background"
            || (self.spec.consolidation == "manual" && version <= self.ready_through)
    }
}

fn merge_source_parents(a: &[SourceParent], b: &[SourceParent]) -> Vec<SourceParent> {
    let mut out: Vec<SourceParent> = a.iter().chain(b.iter()).cloned().collect();
    out.sort();
    out.dedup();
    out
}

pub fn validate_source_spec(spec: &mut SourceSpec) -> StoreResult<()> {
    for p in &mut spec.parents {
        p.relation = p.relation.trim().to_string();
        if !valid_source_id(&p.source_id)
            || p.source_id == spec.id
            || !horizon_safety::view_string(&p.relation, 64)
        {
            return Err(StoreError::source_invalid());
        }
    }
    spec.parents = merge_source_parents(&[], &spec.parents);
    if spec.meta.as_ref().is_some_and(|m| m.is_empty()) {
        spec.meta = None;
    }
    if spec.name.is_empty() {
        spec.name = spec.id.clone();
    }
    if spec.format.is_empty() {
        spec.format = "text".to_string();
    }
    if spec.writes.is_empty() {
        spec.writes = "append".to_string();
    }
    if spec.consolidation.is_empty() {
        spec.consolidation = "manual".to_string();
    }
    if !valid_source_id(&spec.id)
        || !horizon_safety::view_string(&spec.name, 1024)
        || spec.format != "text"
        || !matches!(spec.writes.as_str(), "append" | "replace")
        || !matches!(
            spec.consolidation.as_str(),
            "manual" | "background" | "off"
        )
    {
        return Err(StoreError::source_invalid());
    }
    if !matches!(
        spec.kind.as_str(),
        "" | "documents" | "session" | "memory_model"
    ) {
        return Err(StoreError::source_invalid());
    }
    Ok(())
}

fn source_state_data(s: &SourceState) -> JsonValue {
    let mut spec_map = JsonMap::new();
    spec_map.insert(
        "consolidation".to_string(),
        JsonValue::String(s.spec.consolidation.clone()),
    );
    spec_map.insert(
        "format".to_string(),
        JsonValue::String(s.spec.format.clone()),
    );
    spec_map.insert("id".to_string(), JsonValue::String(s.spec.id.clone()));
    if !s.spec.kind.is_empty() {
        spec_map.insert("kind".to_string(), JsonValue::String(s.spec.kind.clone()));
    }
    if let Some(meta) = &s.spec.meta {
        if !meta.is_empty() {
            spec_map.insert(
                "meta".to_string(),
                serde_json::to_value(meta).unwrap_or(JsonValue::Null),
            );
        }
    }
    spec_map.insert("name".to_string(), JsonValue::String(s.spec.name.clone()));
    if !s.spec.parents.is_empty() {
        let parents: Vec<JsonValue> = s
            .spec
            .parents
            .iter()
            .map(|p| json!({ "relation": p.relation, "sourceId": p.source_id }))
            .collect();
        spec_map.insert("parents".to_string(), JsonValue::Array(parents));
    }
    if !s.spec.synthetic_origin.is_empty() {
        spec_map.insert(
            "syntheticOrigin".to_string(),
            JsonValue::String(s.spec.synthetic_origin.clone()),
        );
    }
    spec_map.insert(
        "writes".to_string(),
        JsonValue::String(s.spec.writes.clone()),
    );
    json!({
        "checkpoint": s.checkpoint,
        "readyThrough": s.ready_through,
        "spec": JsonValue::Object(spec_map),
    })
}

fn source_value(state: &SourceState) -> RecordValue {
    let now = now_rfc3339_nano();
    let mut data = BTreeMap::new();
    data.insert(
        "sourceId".to_string(),
        JsonValue::String(state.spec.id.clone()),
    );
    data.insert("sourceState".to_string(), source_state_data(state));
    RecordValue {
        id: source_identity("source", &state.spec.id, ""),
        kind: "memory-source".to_string(),
        title: state.spec.name.clone(),
        content: state.spec.name.clone(),
        scope: "global".to_string(),
        workspace_id: None,
        session_id: None,
        date: None,
        state: "archived".to_string(),
        data,
        signals: 0,
        version: 1,
        created_at: now.clone(),
        updated_at: now,
        history: Vec::new(),
    }
}

fn decode_source(value: &RecordValue) -> StoreResult<SourceState> {
    if value.kind != "memory-source" {
        return Err(StoreError::source_invalid());
    }
    let Some(ss_val) = value.data.get("sourceState") else {
        return Err(StoreError::source_invalid());
    };
    let mut state: SourceState =
        serde_json::from_value(ss_val.clone()).map_err(|_| StoreError::source_invalid())?;
    if state.spec.parents.is_empty() {
        if let Some(legacy_arr) = ss_val
            .get("spec")
            .and_then(|s| s.get("session_parents"))
            .and_then(|v| v.as_array())
        {
            for item in legacy_arr {
                if let (Some(sid), Some(rel)) = (
                    item.get("source_id").and_then(|v| v.as_str()),
                    item.get("relation").and_then(|v| v.as_str()),
                ) {
                    state.spec.parents.push(SourceParent {
                        source_id: sid.to_string(),
                        relation: rel.to_string(),
                    });
                }
            }
        }
    }
    validate_source_spec(&mut state.spec)?;
    if value.id != source_identity("source", &state.spec.id, "") {
        return Err(StoreError::source_invalid());
    }
    Ok(state)
}

pub(crate) fn build_source_status_from_iter<'a>(
    state: &SourceState,
    value: &RecordValue,
    docs: usize,
    total_heads_hint: Option<usize>,
    heads: impl IntoIterator<Item = &'a Head>,
    completed: &BTreeMap<String, SourceProgress>,
) -> Source {
    let mut out = Source {
        spec: state.spec.clone(),
        version: make_reference(&value.id, &record_json(value)).hash,
        ready_through: state.ready_through,
        documents: docs,
        records: 0,
        pending: 0,
        failed: 0,
        ready: 0,
        updated_at: value.updated_at.clone(),
    };
    if let Some(total) = total_heads_hint {
        if completed.is_empty() && state.spec.consolidation != "manual" {
            out.records = total;
            out.pending = total;
            out.ready = if state.spec.consolidation == "background" {
                total
            } else {
                0
            };
            return out;
        }
    }
    for h in heads {
        out.records += 1;
        if let Some(prog) = completed.get(&h.id) {
            if prog.version == h.version && !prog.failed {
                continue;
            }
            out.pending += 1;
            if prog.failed && prog.settled(h.version, state.checkpoint) {
                out.failed += 1;
                continue;
            }
        } else {
            out.pending += 1;
        }
        if state.admits(h.version) {
            out.ready += 1;
        }
    }
    out
}

fn build_source_status(
    state: &SourceState,
    value: &RecordValue,
    docs: usize,
    heads: &[Head],
    completed: &BTreeMap<String, SourceProgress>,
) -> Source {
    build_source_status_from_iter(
        state,
        value,
        docs,
        Some(heads.len()),
        heads.iter(),
        completed,
    )
}

fn normalize_supersedes_list(items: &[String], self_id: &str) -> Option<Vec<String>> {
    if items.is_empty() {
        return Some(Vec::new());
    }
    if items.len() > 50 {
        return None;
    }
    let mut out = Vec::with_capacity(items.len());
    let mut seen = HashSet::with_capacity(items.len());
    for raw in items {
        let s = raw.trim();
        if s.is_empty() {
            continue;
        }
        if !horizon_safety::view_string(s, 512) || s == self_id {
            return None;
        }
        if seen.insert(s.to_string()) {
            out.push(s.to_string());
        }
    }
    Some(out)
}

pub fn validate_put_document(req: &mut PutSourceDocumentRequest) -> StoreResult<()> {
    normalize_source_document(req)
}

fn normalize_source_document(req: &mut PutSourceDocumentRequest) -> StoreResult<()> {
    req.role = req.role.trim().to_string();
    if let Some(p) = &req.position {
        if !valid_source_id(&p.session)
            || (!p.turn.is_empty() && !valid_source_id(&p.turn))
            || p.ordinal < 0
            || !matches!(req.role.as_str(), "user" | "assistant")
        {
            return Err(StoreError::source_invalid());
        }
    }
    if !valid_source_id(&req.source_id)
        || !horizon_safety::view_string(&req.id, 512)
        || !horizon_safety::valid_source_text(&req.content, 4_000_000)
        || !horizon_safety::valid_source_text(&req.locator, 4096)
        || (!req.role.is_empty() && !horizon_safety::view_string(&req.role, 64))
    {
        return Err(StoreError::source_invalid());
    }
    req.supersedes =
        normalize_supersedes_list(&req.supersedes, &req.id).ok_or_else(StoreError::source_invalid)?;
    if !req.title.is_empty() && !horizon_safety::view_string(&req.title, 1024) {
        return Err(StoreError::source_invalid());
    }
    if !req.event_at.is_empty() {
        let dt = parse_rfc3339_utc(&req.event_at).ok_or_else(StoreError::source_invalid)?;
        req.event_at = format_go_rfc3339_nano(dt);
    }
    if req.role.is_empty()
        && (req.title.is_empty() || req.event_at.is_empty() || req.supersedes.is_empty())
    {
        let insp = inspect_record_content(&req.content, &req.role);
        if req.title.is_empty()
            && !insp.fm_title.is_empty()
            && horizon_safety::view_string(&insp.fm_title, 1024)
        {
            req.title = insp.fm_title;
        }
        if req.event_at.is_empty() && !insp.fm_event_at.is_empty() {
            req.event_at = insp.fm_event_at;
        }
        if req.supersedes.is_empty() {
            for sup in insp.fm_supersedes {
                if req.supersedes.len() >= 50 {
                    break;
                }
                if !sup.is_empty()
                    && sup != req.id
                    && horizon_safety::view_string(&sup, 512)
                    && !req.supersedes.contains(&sup)
                {
                    req.supersedes.push(sup);
                }
            }
        }
    }
    if req.title.is_empty() && req.role.is_empty() {
        req.title = req.id.clone();
    }
    Ok(())
}

pub(crate) fn document_of(value: &RecordValue) -> SourceDocument {
    let data_str = |k: &str| -> String {
        value
            .data
            .get(k)
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string()
    };
    let position: Option<SessionPosition> = value
        .data
        .get("position")
        .and_then(|p| serde_json::from_value(p.clone()).ok());
    let supersedes: Vec<String> = value
        .data
        .get("supersedes")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();
    let records: Vec<Reference> = value
        .data
        .get("records")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();
    let record_count = records.len();
    SourceDocument {
        position,
        source_id: data_str("sourceId"),
        id: data_str("sourceDocumentId"),
        role: data_str("role"),
        title: value.title.clone(),
        content: value.content.clone(),
        locator: data_str("source"),
        event_at: data_str("eventAt"),
        supersedes,
        synthetic_origin: data_str("syntheticOrigin"),
        version: make_reference(&value.id, &record_json(value)).hash,
        generation: value.version,
        updated_at: value.updated_at.clone(),
        records,
        record_count,
    }
}

fn same_source_document(old: &SourceDocument, req: &PutSourceDocumentRequest) -> bool {
    old.content == req.content
        && old.role == req.role
        && old.title == req.title
        && old.locator == req.locator
        && old.event_at == req.event_at
        && old.supersedes == req.supersedes
}

fn source_document_records(req: &PutSourceDocumentRequest, generation: i32) -> (RecordValue, Vec<Upsert>) {
    let now = now_rfc3339_nano();
    let mut parent_data = BTreeMap::new();
    parent_data.insert(
        "sourceId".to_string(),
        JsonValue::String(req.source_id.clone()),
    );
    parent_data.insert(
        "sourceDocumentId".to_string(),
        JsonValue::String(req.id.clone()),
    );
    parent_data.insert(
        "source".to_string(),
        JsonValue::String(req.locator.clone()),
    );
    parent_data.insert(
        "eventAt".to_string(),
        JsonValue::String(req.event_at.clone()),
    );
    parent_data.insert("format".to_string(), JsonValue::String("text-v1".to_string()));
    if let Some(pos) = &req.position {
        parent_data.insert(
            "position".to_string(),
            serde_json::to_value(pos).unwrap_or(JsonValue::Null),
        );
    }
    if !req.role.is_empty() {
        parent_data.insert("role".to_string(), JsonValue::String(req.role.clone()));
    }
    if !req.supersedes.is_empty() {
        parent_data.insert("supersedes".to_string(), json!(req.supersedes));
    }
    if !req.synthetic_origin.is_empty() {
        parent_data.insert(
            "syntheticOrigin".to_string(),
            JsonValue::String(req.synthetic_origin.clone()),
        );
    }

    let mut parent = RecordValue {
        id: source_identity("document", &req.source_id, &req.id),
        kind: "memory-document".to_string(),
        title: req.title.clone(),
        content: req.content.clone(),
        scope: "global".to_string(),
        workspace_id: None,
        session_id: None,
        date: None,
        state: "archived".to_string(),
        data: parent_data,
        signals: 0,
        version: generation,
        created_at: now.clone(),
        updated_at: now,
        history: Vec::new(),
    };

    let insp = inspect_record_content(&req.content, &req.role);
    let mut refs = Vec::with_capacity(insp.spans.len());
    let mut upserts = Vec::with_capacity(1 + insp.spans.len());
    upserts.push(Upsert::default());

    let digest = if req.position.is_some() {
        horizon_safety::sha256_hex(&req.content)
    } else {
        String::new()
    };
    let total_spans = insp.spans.len();

    for (ordinal, span) in insp.spans.iter().enumerate() {
        let mut child = parent.clone();
        child.id = format!("{}-{generation}-{ordinal:05}", parent.id);
        child.kind = "memory-record".to_string();
        child.state = "active".to_string();
        child.content = req.content[span.start..span.end].to_string();

        let mut child_data = BTreeMap::new();
        child_data.insert(
            "sourceId".to_string(),
            JsonValue::String(req.source_id.clone()),
        );
        child_data.insert(
            "sourceDocumentId".to_string(),
            JsonValue::String(req.id.clone()),
        );
        child_data.insert(
            "source".to_string(),
            JsonValue::String(req.locator.clone()),
        );
        child_data.insert(
            "eventAt".to_string(),
            JsonValue::String(req.event_at.clone()),
        );
        child_data.insert("format".to_string(), JsonValue::String("text-v1".to_string()));
        child_data.insert(
            "documentID".to_string(),
            JsonValue::String(parent.id.clone()),
        );
        child_data.insert("start".to_string(), json!(span.start));
        child_data.insert("end".to_string(), json!(span.end));
        if let Some(p) = &req.position {
            child_data.insert(
                "position".to_string(),
                serde_json::to_value(p).unwrap_or(JsonValue::Null),
            );
            child_data.insert("messageSHA256".to_string(), JsonValue::String(digest.clone()));
            child_data.insert("part".to_string(), json!(ordinal + 1));
            child_data.insert("parts".to_string(), json!(total_spans));
        }
        if !span.role.is_empty() {
            child_data.insert("role".to_string(), JsonValue::String(span.role.clone()));
        }
        if !span.heading.is_empty() {
            child_data.insert(
                "heading".to_string(),
                JsonValue::String(span.heading.clone()),
            );
        }
        if !span.anchor.is_empty() {
            child_data.insert("anchor".to_string(), JsonValue::String(span.anchor.clone()));
        }
        if !req.supersedes.is_empty() {
            child_data.insert("supersedesDocs".to_string(), json!(req.supersedes));
        }
        let chunk_wiki = scan_body_wiki_links(&child.content, 32);
        if !chunk_wiki.is_empty() {
            child_data.insert("wikiRefs".to_string(), json!(chunk_wiki));
        }
        if !req.synthetic_origin.is_empty() {
            child_data.insert(
                "syntheticOrigin".to_string(),
                JsonValue::String(req.synthetic_origin.clone()),
            );
        }
        child.data = child_data;
        let search_text = build_chunk_search_text(
            &req.title,
            &span.heading,
            &insp.lexical_terms,
            &child.content,
        );
        let upsert = encode_record(&child, &search_text);
        let rref = make_reference(&child.id, &upsert.record_json);
        upserts.push(upsert);
        refs.push(rref);
    }

    let links: Vec<JsonValue> = refs
        .iter()
        .map(|r| json!({ "hash": r.hash, "id": r.id }))
        .collect();
    parent
        .data
        .insert("records".to_string(), JsonValue::Array(links));
    upserts[0] = encode_record(&parent, "");
    (parent, upserts)
}

struct SourceDocumentPlan {
    doc: SourceDocument,
    upserts: Vec<Upsert>,
    remove: Vec<String>,
    pending: Vec<String>,
}

fn matching_session_chunk(parent: &RecordValue, child: &RecordValue) -> bool {
    let Some(start) = child.data.get("start").and_then(|v| v.as_u64()) else {
        return false;
    };
    let Some(end) = child.data.get("end").and_then(|v| v.as_u64()) else {
        return false;
    };
    let (s, e) = (start as usize, end as usize);
    let pos_absent = match child.data.get("position") {
        None | Some(JsonValue::Null) => true,
        _ => false,
    };
    child.kind == "memory-record"
        && child.state == "active"
        && child.data.get("documentID") == Some(&JsonValue::String(parent.id.clone()))
        && pos_absent
        && child.data.get("sourceId") == parent.data.get("sourceId")
        && child.data.get("sourceDocumentId") == parent.data.get("sourceDocumentId")
        && child.data.get("role") == parent.data.get("role")
        && child.data.get("source") == parent.data.get("source")
        && s < e
        && e <= parent.content.len()
        && parent.content.get(s..e) == Some(child.content.as_str())
}

// === Write receipts & streams (`streams.go`) ===

fn new_write_receipt_id() -> String {
    let u = uuid::Uuid::new_v4();
    let hex_str = hex::encode(&u.as_bytes()[..12]);
    format!("wrcpt_{hex_str}")
}

fn chain_prefix_digest(prev_digest: &str, chunk: &str) -> String {
    let mut bytes = Vec::with_capacity(prev_digest.len() + 1 + chunk.len());
    bytes.extend_from_slice(prev_digest.as_bytes());
    bytes.push(0);
    bytes.extend_from_slice(chunk.as_bytes());
    horizon_safety::sha256_hex_bytes(&bytes)
}

pub(crate) fn lookup_write_receipt_row(
    conn: &Connection,
    op_id: &str,
) -> StoreResult<Option<WriteReceipt>> {
    if op_id.trim().is_empty() {
        return Ok(None);
    }
    let mut stmt = match conn.prepare_cached(
        "SELECT receipt_id, op_id, action, source_id, request_digest, revision, response_json, created_at
         FROM write_receipts WHERE op_id = ?1",
    ) {
        Ok(s) => s,
        Err(e) if e.to_string().contains("no such table") => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let res = stmt.query_row(params![op_id], |r| {
        Ok(WriteReceipt {
            receipt_id: r.get(0)?,
            op_id: r.get(1)?,
            action: r.get(2)?,
            source_id: r.get(3)?,
            request_digest: r.get(4)?,
            revision: r.get(5)?,
            response_json: r.get(6)?,
            created_at: r.get(7)?,
        })
    });
    match res {
        Ok(rec) => Ok(Some(rec)),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(e) if e.to_string().contains("no such table") => Ok(None),
        Err(e) => Err(e.into()),
    }
}

fn check_operation_conflict_for_receipt(
    conn: &Connection,
    spec: &WriteReceiptSpec,
) -> StoreResult<()> {
    if spec.op_id.trim().is_empty() {
        return Ok(());
    }
    let mut stmt = match conn.prepare_cached(
        "SELECT target_kind, request_digest FROM operations WHERE op_id = ?1",
    ) {
        Ok(s) => s,
        Err(e) if e.to_string().contains("no such table") => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    let res: Result<(String, String), rusqlite::Error> =
        stmt.query_row(params![spec.op_id], |r| Ok((r.get(0)?, r.get(1)?)));
    match res {
        Ok((target_kind, raw_digest)) => {
            if spec.action == TARGET_LITE_ADD
                && target_kind == TARGET_LITE_ADD
                && match_request_digest(&raw_digest, &spec.request_digest)
            {
                return Ok(());
            }
            Err(StoreError::OpDigestMismatch)
        }
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(()),
        Err(e) if e.to_string().contains("no such table") => Ok(()),
        Err(e) => Err(e.into()),
    }
}

pub fn insert_write_receipt_tx(
    tx: &Transaction<'_>,
    spec: &WriteReceiptSpec,
    revision: &str,
) -> StoreResult<(WriteReceipt, bool)> {
    if spec.op_id.trim().is_empty() {
        return Ok((WriteReceipt::default(), false));
    }
    if let Some(prev) = lookup_write_receipt_row(tx, &spec.op_id)? {
        if prev.action != spec.action || !match_request_digest(&prev.request_digest, &spec.request_digest)
        {
            return Err(StoreError::OpDigestMismatch);
        }
        return Ok((prev, true));
    }
    check_operation_conflict_for_receipt(tx, spec)?;
    let receipt_id = new_write_receipt_id();
    let response_json = match &spec.build_response {
        Some(builder) => builder(revision, &receipt_id),
        None => String::new(),
    };
    let rec = WriteReceipt {
        receipt_id,
        op_id: spec.op_id.clone(),
        action: spec.action.clone(),
        source_id: spec.source_id.clone(),
        request_digest: spec.request_digest.clone(),
        revision: revision.to_string(),
        response_json,
        created_at: now_rfc3339_nano(),
    };
    tx.prepare_cached(
        "INSERT INTO write_receipts(receipt_id, op_id, action, source_id, request_digest, revision, response_json, created_at)
         VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
    )?
    .execute(params![
        rec.receipt_id,
        rec.op_id,
        rec.action,
        rec.source_id,
        rec.request_digest,
        rec.revision,
        rec.response_json,
        rec.created_at
    ])?;
    Ok((rec, false))
}

fn validate_stream_append_payload(format: &str, data: &str) -> StoreResult<()> {
    if data.is_empty() || data.len() > 4_000_000 || data.contains('\0') {
        return Err(StoreError::source_invalid());
    }
    let mut is_jsonl = format.trim().eq_ignore_ascii_case("jsonl");
    if !is_jsonl && data.trim_start().starts_with('{') {
        is_jsonl = true;
    }
    if is_jsonl {
        if !data.ends_with('\n') {
            return Err(StoreError::source_invalid_msg(
                "invalid source request: jsonl append must end on a complete newline boundary",
            ));
        }
        for line in data[..data.len() - 1].split('\n') {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if serde_json::from_str::<JsonValue>(trimmed).is_err() {
                return Err(StoreError::source_invalid_msg(
                    "invalid source request: jsonl line is incomplete or invalid JSON",
                ));
            }
        }
    }
    Ok(())
}

fn valid_link_type(t: &str) -> bool {
    matches!(
        t,
        "entity" | "semantic" | "temporal" | "causal" | "supersedes"
    )
}

fn parse_derived_time_valid(s: &str) -> bool {
    if parse_rfc3339_utc(s).is_some() {
        return true;
    }
    NaiveDate::parse_from_str(s, "%Y-%m-%d").is_ok()
}

impl DerivedMetadata {
    fn validate(&self) -> StoreResult<()> {
        if self.version < 1 {
            return Err(StoreError::other(
                "derived metadata requires a record version of at least 1",
            ));
        }
        if self.entities.len() > 64 || self.aliases.len() > 64 || self.links.len() > 50 {
            return Err(StoreError::other(
                "derived metadata allows at most 64 entities, 64 aliases and 50 links",
            ));
        }
        if self.entities.iter().any(|s| s.is_empty()) || self.aliases.iter().any(|s| s.is_empty()) {
            return Err(StoreError::other(
                "derived entities and aliases must not be empty",
            ));
        }
        for link in &self.links {
            if link.id.is_empty()
                || link.version < 1
                || !(link.weight > 0.0 && link.weight <= 1.0)
                || !valid_link_type(&link.link_type)
            {
                return Err(StoreError::other(
                    "derived links require an id, a version of at least 1, a weight in (0,1] and a known type",
                ));
            }
        }
        if !self.event_at.is_empty() && !parse_derived_time_valid(&self.event_at) {
            return Err(StoreError::other(
                "derived eventAt must be an ISO date or RFC3339 timestamp",
            ));
        }
        Ok(())
    }
}

// === Store methods ===

impl Store {
    pub fn hydrate(
        &self,
        revision: &str,
        scope: Scope,
        ids: &[String],
    ) -> StoreResult<Vec<Evidence>> {
        if ids.len() > 200 {
            return Err(StoreError::other("evidence batch exceeds 200"));
        }
        let rev = if revision.is_empty() {
            self.current_revision()?
        } else {
            revision.to_string()
        };
        let items = self.load_evidence_at(&rev, scope, ids)?;
        let mut by_id: HashMap<String, Evidence> = items
            .into_iter()
            .map(|e| (e.reference.id.clone(), e))
            .collect();
        let mut out = Vec::with_capacity(by_id.len());
        for id in ids {
            if let Some(ev) = by_id.remove(id) {
                out.push(ev);
            }
        }
        Ok(out)
    }

    pub(crate) fn load_evidence_at(
        &self,
        revision: &str,
        scope: Scope,
        ids: &[String],
    ) -> StoreResult<Vec<Evidence>> {
        if ids.len() > 200 {
            return Err(StoreError::other("evidence batch exceeds 200"));
        }
        let target_ids = if scope.workspace_id.is_some()
            || scope.session_id.is_some()
            || !scope.source_ids.is_empty()
        {
            self.filter_ids_by_scope(revision, scope, ids)?
        } else {
            ids.to_vec()
        };
        let snapshot = self.get(GetRequest {
            revision: revision.to_string(),
            ids: Some(target_ids),
        })?;
        let mut decoded: Vec<(String, RecordValue)> = Vec::with_capacity(snapshot.records.len());
        let mut want_parent_set = HashSet::new();
        let mut want_parents = Vec::new();
        for raw in snapshot.records {
            let Ok(val) = crate::types::decode_json_lenient::<RecordValue>(&raw) else {
                continue;
            };
            if matches!(
                val.kind.as_str(),
                "memory-document" | "memory-index" | "memory-source"
            ) {
                continue;
            }
            if val.kind == "memory-record" {
                if let Some(doc_id) = val.data.get("documentID").and_then(|v| v.as_str()) {
                    if !doc_id.is_empty() && want_parent_set.insert(doc_id.to_string()) {
                        want_parents.push(doc_id.to_string());
                    }
                }
            }
            decoded.push((raw, val));
        }

        let decode_parent_proof =
            |p_raw: &str| -> Result<(RecordValue, Reference, String), String> {
                let pval: RecordValue = crate::types::decode_json_lenient(p_raw)
                    .map_err(|_| "invalid original document JSON".to_string())?;
                if pval.kind != "memory-document" {
                    return Err("memory record does not match its original document".to_string());
                }
                let proj = document_projection(&pval).map_err(|e| e.to_string())?;
                let pref = make_reference(&pval.id, p_raw);
                Ok((pval, pref, proj))
            };

        let mut parents: HashMap<String, Result<(RecordValue, Reference, String), String>> =
            HashMap::new();
        if !want_parents.is_empty() {
            let parent_snap = self.get(GetRequest {
                revision: revision.to_string(),
                ids: Some(want_parents),
            })?;
            for p_raw in parent_snap.records {
                if let Ok(pval) = crate::types::decode_json_lenient::<RecordValue>(&p_raw) {
                    if !pval.id.is_empty() {
                        let id = pval.id.clone();
                        parents.insert(id, decode_parent_proof(&p_raw));
                    }
                }
            }
        }

        let parse_exact_usize = |v: Option<&JsonValue>| -> Option<usize> {
            let val = v?;
            if let Some(u) = val.as_u64() {
                usize::try_from(u).ok()
            } else if let Some(f) = val.as_f64() {
                if f.is_finite() && f >= 0.0 && f.fract() == 0.0 && f <= (usize::MAX as f64) {
                    Some(f as usize)
                } else {
                    None
                }
            } else {
                None
            }
        };

        let mut out = Vec::with_capacity(decoded.len());
        for (raw, rec) in decoded {
            let mut parent_ref = None;
            if rec.kind == "memory-record" {
                let doc_id = rec
                    .data
                    .get("documentID")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if doc_id.is_empty() {
                    return Err(StoreError::other(
                        "memory record does not match its original document",
                    ));
                }
                if !parents.contains_key(doc_id) {
                    let single = self.get(GetRequest {
                        revision: revision.to_string(),
                        ids: Some(vec![doc_id.to_string()]),
                    })?;
                    let res = if single.records.len() != 1 {
                        Err("memory record does not match its original document".to_string())
                    } else {
                        decode_parent_proof(&single.records[0])
                    };
                    parents.insert(doc_id.to_string(), res);
                }
                let (pval, pref, proj) = match parents.get(doc_id) {
                    Some(Ok(triple)) => triple,
                    Some(Err(msg)) => return Err(StoreError::other(msg.clone())),
                    None => {
                        return Err(StoreError::other(
                            "memory record does not match its original document",
                        ))
                    }
                };
                let start = parse_exact_usize(rec.data.get("start"));
                let end = parse_exact_usize(rec.data.get("end"));
                let (Some(s), Some(e)) = (start, end) else {
                    return Err(StoreError::other(
                        "memory record does not match its original document",
                    ));
                };
                if e < s
                    || e > proj.len()
                    || proj.get(s..e) != Some(rec.content.as_str())
                    || pval.scope != rec.scope
                    || pval.workspace_id != rec.workspace_id
                    || pval.session_id != rec.session_id
                {
                    return Err(StoreError::other(
                        "memory record does not match its original document",
                    ));
                }
                parent_ref = Some(pref.clone());
            }
            if !rec.content.trim().is_empty() {
                let end = rec.content.len();
                let date = evidence_date(&rec);
                let role = rec
                    .data
                    .get("role")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let source = rec
                    .data
                    .get("source")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let source_id = rec
                    .data
                    .get("sourceId")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                out.push(Evidence {
                    reference: make_reference(&rec.id, &raw),
                    text: rec.content,
                    role,
                    source,
                    source_id,
                    date,
                    parent: parent_ref,
                    changed_later: false,
                    truncated: false,
                    start: 0,
                    end,
                    score: 0.0,
                });
            }
        }
        Ok(out)
    }

    pub fn record_source_ids(
        &self,
        rev_hash: &str,
        ids: &[String],
    ) -> StoreResult<HashMap<String, String>> {
        let mut out = HashMap::new();
        if ids.is_empty() {
            return Ok(out);
        }
        let conn = self.read_conn()?;
        let (rev, _) = resolve_revision(&conn, rev_hash)?;
        let mut unique = Vec::new();
        let mut seen = HashSet::new();
        for id in ids {
            if !id.is_empty() && seen.insert(id.as_str()) {
                unique.push(id.clone());
            }
        }
        for batch in unique.chunks(200) {
            let mut ph = String::new();
            let mut bind: Vec<rusqlite::types::Value> = Vec::with_capacity(batch.len() + 1);
            bind.push(rusqlite::types::Value::Integer(rev));
            for (idx, id) in batch.iter().enumerate() {
                if idx > 0 {
                    ph.push(',');
                }
                ph.push('?');
                ph.push_str(&(idx + 2).to_string());
                bind.push(rusqlite::types::Value::Text(id.clone()));
            }
            let sql = format!(
                "SELECT r.id,
                        COALESCE(
                          NULLIF(CASE WHEN json_type(r.record_json,'$.data.sourceId')='text' THEN json_extract(r.record_json,'$.data.sourceId') END, ''),
                          NULLIF(r.session_id, ''),
                          NULLIF(CASE WHEN json_type(r.record_json,'$.data.source')='text' THEN json_extract(r.record_json,'$.data.source') END, ''),
                          ''
                        )
                 FROM record_versions r
                 WHERE r.id IN ({ph}) AND r.rev_from<=?1 AND (r.rev_to IS NULL OR r.rev_to>?1)"
            );
            let mut stmt = conn.prepare(&sql)?;
            let mut rows = stmt.query(params_from_iter(bind))?;
            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                let src: String = row.get(1)?;
                if !id.is_empty() && !src.is_empty() {
                    out.insert(id, src);
                }
            }
        }
        Ok(out)
    }

    pub fn filter_ids_by_scope(
        &self,
        rev_hash: &str,
        scope: Scope,
        ids: &[String],
    ) -> StoreResult<Vec<String>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.read_conn()?;
        let (rev, resolved_hash) = resolve_revision(&conn, rev_hash)?;
        drop(conn);
        let rs = self.resolve_effective_scope(&resolved_hash, scope)?;
        let mut unique = Vec::new();
        let mut seen = HashSet::new();
        for id in ids {
            if !id.is_empty() && seen.insert(id.as_str()) {
                unique.push(id.clone());
            }
        }
        if unique.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.read_conn()?;
        let mut allowed_set = HashSet::new();
        for batch in unique.chunks(200) {
            let mut ph = String::new();
            let mut bind: Vec<rusqlite::types::Value> = Vec::with_capacity(batch.len() + 1);
            bind.push(rusqlite::types::Value::Integer(rev));
            for (idx, id) in batch.iter().enumerate() {
                if idx > 0 {
                    ph.push(',');
                }
                ph.push('?');
                ph.push_str(&(idx + 2).to_string());
                bind.push(rusqlite::types::Value::Text(id.clone()));
            }
            let sql = format!(
                "SELECT r.id, r.kind, r.scope, r.workspace_id, r.session_id, r.state,
                        CASE WHEN json_type(r.record_json,'$.data.sourceId')='text' THEN json_extract(r.record_json,'$.data.sourceId') END
                 FROM record_versions r
                 WHERE r.id IN ({ph}) AND r.rev_from<=?1 AND (r.rev_to IS NULL OR r.rev_to>?1)"
            );
            let mut stmt = conn.prepare(&sql)?;
            let mut rows = stmt.query(params_from_iter(bind))?;
            while let Some(row) = rows.next()? {
                let state: String = row.get(5)?;
                if state != "active" {
                    continue;
                }
                let mut data = JsonMap::new();
                if let Some(sid) = row.get::<_, Option<String>>(6)? {
                    data.insert("sourceId".to_string(), JsonValue::String(sid));
                }
                let r = InternalRecord {
                    id: row.get(0)?,
                    kind: row.get(1)?,
                    scope: row.get(2)?,
                    workspace_id: row.get(3)?,
                    session_id: row.get(4)?,
                    state,
                    data,
                    ..Default::default()
                };
                if visible_record(&r, &rs.scope)
                    && (!rs.has_restrictions || rs.allows_internal_record(&r))
                {
                    allowed_set.insert(r.id);
                }
            }
        }
        Ok(unique
            .into_iter()
            .filter(|id| allowed_set.contains(id))
            .collect())
    }

    pub fn load_citation_origins(
        &self,
        rev_hash: &str,
        ids: &[String],
    ) -> StoreResult<HashMap<String, Vec<CitationMetadata>>> {
        let mut out = HashMap::new();
        if ids.is_empty() {
            return Ok(out);
        }
        let mut unique = Vec::new();
        let mut seen = HashSet::new();
        for id in ids {
            if !id.is_empty() && seen.insert(id.as_str()) {
                unique.push(id.clone());
            }
        }
        for batch in unique.chunks(200) {
            let snap = self.get(GetRequest {
                revision: rev_hash.to_string(),
                ids: Some(batch.to_vec()),
            })?;
            for raw in snap.records {
                let Ok(val) = crate::types::decode_json_lenient::<RecordValue>(&raw) else {
                    continue;
                };
                if val.id.is_empty() {
                    continue;
                }
                let doc_id = val
                    .data
                    .get("sourceDocumentId")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .or_else(|| val.data.get("documentID").and_then(|v| v.as_str()))
                    .unwrap_or("")
                    .to_string();
                let start = val
                    .data
                    .get("start")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;
                let end = val
                    .data
                    .get("end")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .filter(|&e| e >= start)
                    .unwrap_or(val.content.len());
                let rref = make_reference(&val.id, &raw);
                out.insert(
                    val.id.clone(),
                    vec![CitationMetadata {
                        id: val.id,
                        hash: rref.hash,
                        origin_record_id: String::new(),
                        origin_hash: String::new(),
                        source_id: val
                            .data
                            .get("sourceId")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string(),
                        document_id: doc_id,
                        role: val
                            .data
                            .get("role")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string(),
                        heading: val
                            .data
                            .get("heading")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string(),
                        anchor: val
                            .data
                            .get("anchor")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string(),
                        title: val.title,
                        locator: val
                            .data
                            .get("source")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string(),
                        start,
                        end,
                    }],
                );
            }
        }
        Ok(out)
    }

    pub fn replace_derived_metadata(
        &self,
        source: &str,
        items: &HashMap<String, DerivedMetadata>,
    ) -> StoreResult<()> {
        if self.readonly {
            return Err(StoreError::ReadOnly(
                "records derived metadata is unavailable with --readonly".to_string(),
            ));
        }
        if source.is_empty() || source.len() > 64 {
            return Err(StoreError::other(
                "derived metadata requires a source of 1–64 bytes",
            ));
        }
        if items.len() > 200_000 {
            return Err(StoreError::other(
                "derived metadata allows at most 200000 records per source",
            ));
        }
        let mut ids: Vec<&String> = Vec::with_capacity(items.len());
        for (id, item) in items {
            if id.is_empty() {
                return Err(StoreError::other("derived metadata requires record ids"));
            }
            item.validate()
                .map_err(|e| StoreError::other(format!("record {id:?}: {e}")))?;
            ids.push(id);
        }
        ids.sort();

        let mut conn = self.db.lock_conn()?;
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let mut stored: HashMap<String, String> = HashMap::new();
        {
            let mut stmt =
                tx.prepare("SELECT id, version, meta FROM derived_metadata WHERE source=?1")?;
            let mut rows = stmt.query(params![source])?;
            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                let ver: i64 = row.get(1)?;
                let meta: String = row.get(2)?;
                stored.insert(id, format!("{ver} {meta}"));
            }
        }

        let mut changed = false;
        for id in ids {
            let item = &items[id];
            let raw = serde_json::to_string(item)?;
            let sig = format!("{} {raw}", item.version);
            if stored.remove(id).as_deref() == Some(sig.as_str()) {
                continue;
            }
            tx.execute(
                "INSERT INTO derived_metadata VALUES(?1,?2,?3,?4)
                 ON CONFLICT(source,id) DO UPDATE SET version=excluded.version,meta=excluded.meta",
                params![source, id, item.version, raw],
            )?;
            changed = true;
        }
        let mut gone: Vec<String> = stored.into_keys().collect();
        gone.sort();
        for id in gone {
            tx.execute(
                "DELETE FROM derived_metadata WHERE source=?1 AND id=?2",
                params![source, id],
            )?;
            changed = true;
        }
        if !changed {
            return Ok(());
        }
        tx.execute(
            "INSERT INTO meta VALUES('derived','1') ON CONFLICT(key) DO UPDATE SET value=CAST(value AS INTEGER)+1",
            [],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub(crate) fn source_at_opt(
        &self,
        revision: &str,
        id: &str,
    ) -> StoreResult<(Option<(SourceState, RecordValue)>, String)> {
        if !valid_source_id(id) {
            return Err(StoreError::source_invalid());
        }
        let snap = self.get(GetRequest {
            revision: revision.to_string(),
            ids: Some(vec![source_identity("source", id, "")]),
        })?;
        if snap.records.len() != 1 {
            return Ok((None, snap.revision));
        }
        let value: RecordValue = crate::types::decode_json_lenient(&snap.records[0])
            .map_err(|_| StoreError::source_invalid())?;
        let state = decode_source(&value)?;
        Ok((Some((state, value)), snap.revision))
    }

    pub(crate) fn source_at(
        &self,
        revision: &str,
        id: &str,
    ) -> StoreResult<(SourceState, RecordValue, String)> {
        let (opt, rev) = self.source_at_opt(revision, id)?;
        let Some((state, value)) = opt else {
            return Err(StoreError::SourceNotFound);
        };
        Ok((state, value, rev))
    }

    pub fn source_kinds(&self, ids: &[String]) -> StoreResult<HashMap<String, String>> {
        let mut out = HashMap::new();
        if ids.is_empty() {
            return Ok(out);
        }
        let mut rec_ids = Vec::new();
        let mut seen = HashSet::new();
        for id in ids {
            if !id.is_empty() && valid_source_id(id) && seen.insert(id.as_str()) {
                rec_ids.push(source_identity("source", id, ""));
            }
        }
        if rec_ids.is_empty() {
            return Ok(out);
        }
        let snap = self.get(GetRequest {
            revision: String::new(),
            ids: Some(rec_ids),
        })?;
        for raw in snap.records {
            if let Ok(val) = crate::types::decode_json_lenient::<RecordValue>(&raw) {
                if let Ok(st) = decode_source(&val) {
                    if !st.spec.id.is_empty() {
                        out.insert(st.spec.id, st.spec.kind);
                    }
                }
            }
        }
        Ok(out)
    }

    pub(crate) fn source_values(
        &self,
        revision: &str,
        kind: &str,
        source: &str,
    ) -> StoreResult<(String, Vec<RecordValue>)> {
        let conn = self.read_conn()?;
        let (rev, resolved_hash) = resolve_revision(&conn, revision)?;
        if kind == "memory-source" && source.is_empty() {
            if let Some(src_ids) =
                self.fast_active_source_record_ids(&conn, rev, &resolved_hash)?
            {
                if src_ids.is_empty() {
                    return Ok((resolved_hash, Vec::new()));
                }
                let snap = self.read_records_with_conn(
                    &conn,
                    rev,
                    resolved_hash.clone(),
                    Some(&src_ids),
                )?;
                let mut out = Vec::with_capacity(snap.records.len());
                for raw in snap.records {
                    let val: RecordValue = crate::types::decode_json_lenient(&raw)
                        .map_err(|_| StoreError::source_invalid())?;
                    out.push(val);
                }
                return Ok((resolved_hash, out));
            }
        }
        let mut sql = String::from(
            "SELECT record_json FROM record_versions WHERE rev_from<=?1 AND (rev_to IS NULL OR rev_to>?1) AND kind=?2",
        );
        let mut out = Vec::new();
        if source.is_empty() {
            sql.push_str(" ORDER BY seq");
            let mut stmt = conn.prepare_cached(&sql)?;
            let mut rows = stmt.query(params![rev, kind])?;
            while let Some(row) = rows.next()? {
                let raw: String = row.get(0)?;
                let val: RecordValue = crate::types::decode_json_lenient(&raw)
                    .map_err(|_| StoreError::source_invalid())?;
                out.push(val);
            }
        } else {
            sql.push_str(" AND CASE WHEN json_type(record_json,'$.data.sourceId')='text' THEN json_extract(record_json,'$.data.sourceId') END = ?3 ORDER BY seq");
            let mut stmt = conn.prepare_cached(&sql)?;
            let mut rows = stmt.query(params![rev, kind, source])?;
            while let Some(row) = rows.next()? {
                let raw: String = row.get(0)?;
                let val: RecordValue = crate::types::decode_json_lenient(&raw)
                    .map_err(|_| StoreError::source_invalid())?;
                out.push(val);
            }
        }
        Ok((resolved_hash, out))
    }

    pub fn source_exists(&self, id: &str) -> StoreResult<bool> {
        let (opt, _) = self.source_at_opt("", id)?;
        Ok(opt.is_some())
    }

    pub fn check_sources_exist(&self, ids: &[String]) -> StoreResult<()> {
        if ids.is_empty() {
            return Err(StoreError::source_invalid());
        }
        let mut seen = HashSet::with_capacity(ids.len());
        let mut record_ids = Vec::with_capacity(ids.len());
        for id in ids {
            if !valid_source_id(id) {
                return Err(StoreError::source_invalid());
            }
            if seen.insert(id.as_str()) {
                record_ids.push(source_identity("source", id, ""));
            }
        }
        let snap = self.get(GetRequest {
            revision: String::new(),
            ids: Some(record_ids.clone()),
        })?;
        if snap.records.len() != record_ids.len() {
            return Err(StoreError::SourceNotFound);
        }
        for raw in snap.records {
            let val: RecordValue =
                serde_json::from_str(&raw).map_err(|_| StoreError::source_invalid())?;
            decode_source(&val)?;
        }
        Ok(())
    }

    pub fn register_source(
        &self,
        overlay: Option<&Overlay>,
        req: RegisterSourceRequest,
    ) -> StoreResult<Source> {
        for _ in 0..3 {
            match self.register_source_once(overlay, req.clone()) {
                Err(StoreError::Conflict) => continue,
                other => return other,
            }
        }
        Err(StoreError::SourceConflict)
    }

    fn register_source_once(
        &self,
        overlay: Option<&Overlay>,
        mut req: RegisterSourceRequest,
    ) -> StoreResult<Source> {
        validate_source_spec(&mut req.spec)?;
        let existing = self.source_at("", &req.spec.id);
        let (mut state, old_opt, revision) = match existing {
            Ok((st, old, rev)) => (st, Some(old), rev),
            Err(StoreError::SourceNotFound) => {
                if !req.if_version.is_empty() {
                    return Err(StoreError::SourceConflict);
                }
                (SourceState::default(), None, self.current_revision()?)
            }
            Err(e) => return Err(e),
        };

        let mut observation_only = false;
        if old_opt.is_some()
            && req.if_version.is_empty()
            && (!req.spec.parents.is_empty() || !state.spec.parents.is_empty())
        {
            req.spec.parents = merge_source_parents(&state.spec.parents, &req.spec.parents);
            let mut prior = state.spec.clone();
            prior.parents = req.spec.parents.clone();
            observation_only = prior == req.spec;
        }

        let same_spec = old_opt.is_some() && state.spec == req.spec;
        if let Some(old) = &old_opt {
            if !same_spec {
                let version = make_reference(&old.id, &record_json(old)).hash;
                if !observation_only && req.if_version != version {
                    return Err(StoreError::SourceConflict);
                }
            }
        }
        if same_spec {
            return self.get_source(overlay, &req.spec.id);
        }

        let source_id = req.spec.id.clone();
        state.spec = req.spec;
        let mut value = source_value(&state);
        if let Some(old) = old_opt {
            value.created_at = old.created_at;
            value.version = old.version + 1;
        }
        self.put(PutRequest {
            expected_revision: Some(revision),
            upsert: vec![encode_record(&value, "")],
            ..Default::default()
        })?;
        self.get_source(overlay, &source_id)
    }

    fn count_active_documents_by_source(
        &self,
        conn: &Connection,
        rev: i64,
    ) -> StoreResult<HashMap<String, usize>> {
        if let Some(fast) = self.fast_count_active_documents_by_source(conn, rev)? {
            return Ok(fast);
        }
        let mut stmt = conn.prepare_cached(
            "SELECT COALESCE(json_extract(record_json, '$.data.sourceId'), ''), COUNT(*)
             FROM record_versions
             WHERE rev_from<=?1 AND (rev_to IS NULL OR rev_to>?1)
               AND kind='memory-document'
               AND COALESCE(json_extract(record_json, '$.data.deleted'), 0) != 1
             GROUP BY 1",
        )?;
        let mut rows = stmt.query(params![rev])?;
        let mut counts = HashMap::new();
        while let Some(row) = rows.next()? {
            let src: String = row.get(0)?;
            let n: usize = row.get(1)?;
            counts.insert(src, n);
        }
        Ok(counts)
    }

    fn count_active_source_documents(
        &self,
        conn: &Connection,
        rev: i64,
        source_id: &str,
    ) -> StoreResult<usize> {
        if let Some(fast) = self.fast_count_active_source_documents(conn, rev, source_id)? {
            return Ok(fast);
        }
        let n: usize = conn
            .prepare_cached(
                "SELECT COUNT(*)
                 FROM record_versions
                 WHERE rev_from<=?1 AND (rev_to IS NULL OR rev_to>?1)
                   AND kind='memory-document'
                   AND json_extract(record_json, '$.data.sourceId')=?2
                   AND COALESCE(json_extract(record_json, '$.data.deleted'), 0) != 1",
            )?
            .query_row(params![rev, source_id], |r| r.get(0))?;
        Ok(n)
    }

    pub fn list_sources(&self, overlay: Option<&Overlay>) -> StoreResult<SourceList> {
        let (rev_num, revision_hash, fast_src_ids) = {
            let conn = self.read_conn()?;
            let (rn, rh) = resolve_revision(&conn, "")?;
            let fast_ids = self.fast_active_source_record_ids(&conn, rn, &rh)?;
            (rn, rh, fast_ids)
        };
        let values: Vec<RecordValue> = if let Some(src_ids) = fast_src_ids {
            if src_ids.is_empty() {
                Vec::new()
            } else {
                let snap = self.get(GetRequest {
                    revision: revision_hash.clone(),
                    ids: Some(src_ids),
                })?;
                let mut vals = Vec::with_capacity(snap.records.len());
                for raw in snap.records {
                    let val: RecordValue = crate::types::decode_json_lenient(&raw)
                        .map_err(|_| StoreError::source_invalid())?;
                    vals.push(val);
                }
                vals
            }
        } else {
            self.source_values(&revision_hash, "memory-source", "")?.1
        };
        let mut out = SourceList {
            revision: revision_hash.clone(),
            sources: Vec::new(),
        };
        if values.is_empty() {
            return Ok(out);
        }
        let completed = match overlay {
            Some(ov) => ov.load_timelines_arc(Scope::default())?.0,
            None => Arc::new(empty_timeline_state()),
        };
        let mut decoded = Vec::with_capacity(values.len());
        let mut source_ids = Vec::with_capacity(values.len());
        for val in values {
            let st = decode_source(&val)?;
            source_ids.push(st.spec.id.clone());
            decoded.push((st, val));
        }
        if !self.has_attachments.load(AtomicOrdering::Acquire) {
            let conn = self.read_conn()?;
            let mut fast_built = Vec::with_capacity(decoded.len());
            let mut all_fast = true;
            for (st, val) in &decoded {
                if let Some(src_status) = self.fast_build_unrestricted_source_status(
                    &conn,
                    rev_num,
                    &revision_hash,
                    st,
                    val,
                    &completed.source_processed,
                )? {
                    fast_built.push(src_status);
                } else {
                    all_fast = false;
                    break;
                }
            }
            if all_fast {
                out.sources = fast_built;
                out.sources.sort_by(|a, b| a.spec.id.cmp(&b.spec.id));
                return Ok(out);
            }
        }
        let doc_counts = {
            let conn = self.read_conn()?;
            self.count_active_documents_by_source(&conn, rev_num)?
        };
        let mut heads_by_source: HashMap<String, Vec<Head>> = HashMap::new();
        for batch in source_ids.chunks(32) {
            let (_, heads) = self.heads(
                &revision_hash,
                Scope {
                    source_ids: batch.to_vec(),
                    ..Default::default()
                },
            )?;
            for h in heads {
                heads_by_source
                    .entry(h.source_id.clone())
                    .or_default()
                    .push(h);
            }
        }
        for (st, val) in decoded {
            let docs_count = doc_counts.get(&st.spec.id).copied().unwrap_or(0);
            let hs = heads_by_source
                .get(&st.spec.id)
                .map(|v| v.as_slice())
                .unwrap_or(&[]);
            out.sources.push(build_source_status(
                &st,
                &val,
                docs_count,
                hs,
                &completed.source_processed,
            ));
        }
        out.sources.sort_by(|a, b| a.spec.id.cmp(&b.spec.id));
        Ok(out)
    }

    pub fn get_source(&self, overlay: Option<&Overlay>, id: &str) -> StoreResult<Source> {
        let (state, value, revision_hash) = self.source_at("", id)?;
        let completed = match overlay {
            Some(ov) => ov.load_timelines_arc(Scope::default())?.0,
            None => Arc::new(empty_timeline_state()),
        };
        let rev_num = {
            let conn = self.read_conn()?;
            let (rn, _) = resolve_revision(&conn, &revision_hash)?;
            if !self.has_attachments.load(AtomicOrdering::Acquire) {
                if let Some(fast_src) = self.fast_build_unrestricted_source_status(
                    &conn,
                    rn,
                    &revision_hash,
                    &state,
                    &value,
                    &completed.source_processed,
                )? {
                    return Ok(fast_src);
                }
            }
            rn
        };
        let docs = {
            let conn = self.read_conn()?;
            self.count_active_source_documents(&conn, rev_num, &state.spec.id)?
        };
        let (_, heads) = self.heads(
            &revision_hash,
            Scope {
                source_ids: vec![state.spec.id.clone()],
                ..Default::default()
            },
        )?;
        Ok(build_source_status(
            &state,
            &value,
            docs,
            &heads,
            &completed.source_processed,
        ))
    }

    fn source_status_in_tx(
        &self,
        tx: &Transaction<'_>,
        state: &SourceState,
        value: &RecordValue,
        completed: &BTreeMap<String, SourceProgress>,
        resolved: &ResolvedScope,
        revision_hash: &str,
    ) -> StoreResult<Source> {
        let (rev_num, _) = resolve_revision(tx, revision_hash)?;
        if !resolved.has_restrictions {
            if let Some(fast_src) = self.fast_build_unrestricted_source_status(
                tx,
                rev_num,
                revision_hash,
                state,
                value,
                completed,
            )? {
                return Ok(fast_src);
            }
        }
        let docs = self.count_active_source_documents(tx, rev_num, &state.spec.id)?;
        let mut heads = Vec::new();
        if !resolved.has_restrictions {
            let mut stmt = tx.prepare_cached(
                "SELECT id, rowid, rev_from, scope
                 FROM record_versions
                 WHERE rev_from<=?1 AND (rev_to IS NULL OR rev_to>?1)
                   AND state='active'
                   AND kind NOT IN ('memory-document','memory-index','memory-source')
                   AND CASE WHEN json_type(record_json,'$.data.sourceId')='text' THEN json_extract(record_json,'$.data.sourceId') END = ?2
                 ORDER BY seq",
            )?;
            let mut rows = stmt.query(params![rev_num, state.spec.id])?;
            while let Some(row) = rows.next()? {
                let rec_scope: String = row.get(3)?;
                if rec_scope == "project" || rec_scope == "session" {
                    continue;
                }
                heads.push(Head {
                    id: row.get(0)?,
                    version: row.get(1)?,
                    write_revision: row.get(2)?,
                    source_id: state.spec.id.clone(),
                });
            }
        } else {
            let mut stmt = tx.prepare_cached(
                "SELECT id, kind, scope, workspace_id, session_id, state, rowid, rev_from,
                        CASE WHEN json_type(record_json,'$.data.sourceId')='text' THEN json_extract(record_json,'$.data.sourceId') END
                 FROM record_versions
                 WHERE rev_from<=?1 AND (rev_to IS NULL OR rev_to>?1)
                   AND state='active'
                   AND kind NOT IN ('memory-document','memory-index','memory-source')
                 ORDER BY seq",
            )?;
            let mut rows = stmt.query(params![rev_num])?;
            while let Some(row) = rows.next()? {
                let sid: Option<String> = row.get(8)?;
                let mut data = JsonMap::new();
                if let Some(s) = &sid {
                    data.insert("sourceId".to_string(), JsonValue::String(s.clone()));
                }
                let r = InternalRecord {
                    id: row.get(0)?,
                    kind: row.get(1)?,
                    scope: row.get(2)?,
                    workspace_id: row.get(3)?,
                    session_id: row.get(4)?,
                    state: row.get(5)?,
                    version_id: row.get(6)?,
                    write_revision: row.get(7)?,
                    data,
                    ..Default::default()
                };
                if is_head_record(&r, &resolved.scope) && resolved.allows_internal_record(&r) {
                    heads.push(Head {
                        id: r.id,
                        version: r.version_id,
                        write_revision: r.write_revision,
                        source_id: sid.unwrap_or_default(),
                    });
                }
            }
        }
        Ok(build_source_status(state, value, docs, &heads, completed))
    }

    /// Plans source consolidation checkpoint/ready_through bumps for one or more sources
    /// at the current revision without committing a write transaction, returning
    /// `(expected_raw_revision, source_record_upserts)` so callers can commit them
    /// atomically alongside `save_timelines` and operation completion.
    pub fn plan_request_source_consolidations(
        &self,
        ids: &[String],
        through: &str,
    ) -> StoreResult<(String, Vec<Upsert>)> {
        if ids.is_empty() {
            return Err(StoreError::source_invalid());
        }
        let mut unique_ids = Vec::with_capacity(ids.len());
        let mut seen = HashSet::with_capacity(ids.len());
        let mut record_ids = Vec::with_capacity(ids.len());
        for id in ids {
            if !valid_source_id(id) {
                return Err(StoreError::source_invalid());
            }
            if seen.insert(id.as_str()) {
                unique_ids.push(id.clone());
                record_ids.push(source_identity("source", id, ""));
            }
        }
        let snap = self.get(GetRequest {
            revision: String::new(),
            ids: Some(record_ids.clone()),
        })?;
        if snap.records.len() != record_ids.len() {
            return Err(StoreError::SourceNotFound);
        }
        let revision = snap.revision;
        let target = if through.is_empty() {
            revision.as_str()
        } else {
            through
        };
        let mut decoded_map: HashMap<String, (SourceState, RecordValue)> =
            HashMap::with_capacity(snap.records.len());
        for raw in snap.records {
            let value: RecordValue =
                crate::types::decode_json_lenient(&raw).map_err(|_| StoreError::source_invalid())?;
            let state = decode_source(&value)?;
            if state.spec.consolidation == "off" {
                return Err(StoreError::source_invalid());
            }
            decoded_map.insert(state.spec.id.clone(), (state, value));
        }

        let now = now_rfc3339_nano();
        let mut upserts = Vec::with_capacity(unique_ids.len());
        for id in &unique_ids {
            let Some((mut state, mut value)) = decoded_map.remove(id) else {
                return Err(StoreError::SourceNotFound);
            };
            let (_, heads) = self
                .heads(
                    target,
                    Scope {
                        source_ids: vec![id.clone()],
                        ..Default::default()
                    },
                )
                .map_err(|_| StoreError::source_invalid())?;
            let mut ready = state.ready_through;
            for h in heads {
                ready = ready.max(h.version);
            }
            state.ready_through = ready;
            state.checkpoint += 1;
            value
                .data
                .insert("sourceState".to_string(), source_state_data(&state));
            value.version += 1;
            value.updated_at = now.clone();
            upserts.push(encode_record(&value, ""));
        }
        Ok((revision, upserts))
    }

    /// Atomically bumps `ready_through` and `checkpoint` across multiple sources in a single `PutRequest`.
    pub fn request_source_consolidations(
        &self,
        ids: &[String],
        through: &str,
    ) -> StoreResult<String> {
        for _ in 0..3 {
            let (revision, upserts) = self.plan_request_source_consolidations(ids, through)?;
            match self.put(PutRequest {
                expected_revision: Some(revision),
                upsert: upserts,
                ..Default::default()
            }) {
                Err(StoreError::Conflict) => continue,
                other => return other,
            }
        }
        Err(StoreError::SourceConflict)
    }

    pub fn request_source_consolidation(
        &self,
        overlay: Option<&Overlay>,
        id: &str,
        through: &str,
    ) -> StoreResult<Source> {
        for _ in 0..3 {
            match self.request_source_consolidation_once(overlay, id, through) {
                Err(StoreError::Conflict) => continue,
                other => return other,
            }
        }
        Err(StoreError::SourceConflict)
    }

    fn request_source_consolidation_once(
        &self,
        overlay: Option<&Overlay>,
        id: &str,
        through: &str,
    ) -> StoreResult<Source> {
        let (mut state, mut value, revision) = self.source_at("", id)?;
        if state.spec.consolidation == "off" {
            return Err(StoreError::source_invalid());
        }
        let target = if through.is_empty() {
            revision.as_str()
        } else {
            through
        };
        let (_, heads) = self
            .heads(
                target,
                Scope {
                    source_ids: vec![id.to_string()],
                    ..Default::default()
                },
            )
            .map_err(|_| StoreError::source_invalid())?;
        let mut ready = state.ready_through;
        for h in heads {
            ready = ready.max(h.version);
        }
        state.ready_through = ready;
        state.checkpoint += 1;
        value
            .data
            .insert("sourceState".to_string(), source_state_data(&state));
        value.version += 1;
        value.updated_at = now_rfc3339_nano();
        self.put(PutRequest {
            expected_revision: Some(revision),
            upsert: vec![encode_record(&value, "")],
            ..Default::default()
        })?;
        self.get_source(overlay, id)
    }

    pub fn source_settled_watermark(
        &self,
        overlay: Option<&Overlay>,
        source_id: &str,
    ) -> StoreResult<String> {
        let Some(overlay) = overlay else {
            return Ok(String::new());
        };
        if source_id.trim().is_empty() {
            return Ok(String::new());
        }
        let (_, heads) = self.heads(
            "",
            Scope {
                source_ids: vec![source_id.to_string()],
                ..Default::default()
            },
        )?;
        let (organizer, _) = overlay.load_timelines_arc(Scope::default())?;
        let mut max_ver = 0i64;
        let mut settled = 0usize;
        for h in heads {
            if let Some(prog) = organizer.source_processed.get(&h.id) {
                if prog.version == h.version && !prog.failed {
                    settled += 1;
                    if h.version > max_ver {
                        max_ver = h.version;
                    }
                }
            }
        }
        if settled == 0 {
            return Ok(String::new());
        }
        Ok(format!("rev:{max_ver}/{settled}"))
    }

    pub fn source_work(
        &self,
        revision: &str,
        heads: &[Head],
        state: &mut TimelineState,
    ) -> StoreResult<Vec<Head>> {
        self.source_work_for_targets(revision, heads, state, &HashMap::new())
    }

    /// Fast $O(\Delta + |\text{target\_heads}|)$ equivalent of:
    /// `let (rev, heads) = store.heads("", scope)?; store.source_work_for_targets(&rev, &heads, state, target_set)`
    /// avoiding $O(N)$ `Vec<Head>` and `HashMap` cloning across settled/non-target tenant records.
    pub fn source_work_in_scope(
        &self,
        scope: Scope,
        state: &mut TimelineState,
        target_set: &HashMap<String, bool>,
    ) -> StoreResult<(String, Vec<Head>)> {
        let active_targets: Vec<String> = target_set
            .iter()
            .filter(|(_, &on)| on)
            .map(|(k, _)| k.clone())
            .collect();
        if scope.workspace_id.is_none()
            && scope.session_id.is_none()
            && scope.source_ids.is_empty()
            && !self.has_attachments.load(AtomicOrdering::Acquire)
        {
            let (rev_num, revision) = {
                let conn = self.read_conn()?;
                let pair = resolve_revision(&conn, "")?;
                self.ensure_live_corpus_synced(&conn, pair.0, &pair.1)?;
                pair
            };
            let (_, values) = self.source_values(&revision, "memory-source", "")?;
            let mut sources: HashMap<String, SourceState> = HashMap::with_capacity(values.len());
            state.source_checkpoints.clear();
            for val in values {
                let src = decode_source(&val)?;
                state
                    .source_checkpoints
                    .insert(src.spec.id.clone(), src.checkpoint);
                sources.insert(src.spec.id.clone(), src);
            }

            let lc = self.index_state.live_corpus.lock();
            if lc.initialized && lc.rev == rev_num && lc.hash == revision {
                let lookup_head_ver = |id: &str| -> Option<i64> {
                    let seq = *lc.id_to_seq.get(id)?;
                    let doc = lc.by_seq.get(&seq)?;
                    if is_head_record(doc.record(), &scope) {
                        Some(doc.version_id)
                    } else {
                        None
                    }
                };

                let mut kept = Vec::with_capacity(state.pending.len());
                let mut queued = HashSet::with_capacity(state.pending.len());
                for p in state.pending.drain(..) {
                    if !p.source_id.is_empty() {
                        let valid = lookup_head_ver(p.id.as_str()).is_some_and(|ver| {
                            ver == p.version
                                && sources
                                    .get(&p.source_id)
                                    .is_some_and(|s| s.admits(p.version))
                        });
                        if !valid {
                            state.source_dirty = true;
                            continue;
                        }
                    }
                    queued.insert(p.id.clone());
                    kept.push(p);
                }
                state.pending = kept;

                let stale_ids: Vec<String> = state
                    .source_processed
                    .keys()
                    .filter(|id| lookup_head_ver(id.as_str()).is_none())
                    .cloned()
                    .collect();
                for id in stale_ids {
                    state.source_processed.remove(&id);
                    state.source_dirty = true;
                }

                let mut fresh_with_seq: Vec<(i64, Head)> = Vec::new();
                if !active_targets.is_empty() {
                    let mut seen_t = HashSet::with_capacity(active_targets.len());
                    for target_sid in &active_targets {
                        if !seen_t.insert(target_sid.as_str()) {
                            continue;
                        }
                        let Some(src) = sources.get(target_sid) else {
                            continue;
                        };
                        if src.spec.kind == "memory_model" || !src.spec.synthetic_origin.is_empty()
                        {
                            continue;
                        }
                        let cp = src.checkpoint;
                        if let Some(hmap) = lc.global_heads_by_source.get(target_sid) {
                            for (&seq, h) in hmap {
                                if !src.admits(h.version) || queued.contains(&h.id) {
                                    continue;
                                }
                                let is_settled = state
                                    .source_processed
                                    .get(&h.id)
                                    .is_some_and(|p| p.settled(h.version, cp));
                                if !is_settled {
                                    fresh_with_seq.push((seq, h.clone()));
                                }
                            }
                        }
                    }
                    drop(lc);
                    if active_targets.len() > 1 {
                        fresh_with_seq.sort_by_key(|(seq, _)| *seq);
                    }
                } else {
                    for (sid, hmap) in &lc.global_heads_by_source {
                        if sid.is_empty() {
                            for (&seq, h) in hmap {
                                if h.version > state.watermark {
                                    fresh_with_seq.push((seq, h.clone()));
                                }
                            }
                        } else if let Some(src) = sources.get(sid) {
                            if src.spec.kind == "memory_model"
                                || !src.spec.synthetic_origin.is_empty()
                            {
                                continue;
                            }
                            let cp = src.checkpoint;
                            for (&seq, h) in hmap {
                                if !src.admits(h.version) || queued.contains(&h.id) {
                                    continue;
                                }
                                let is_settled = state
                                    .source_processed
                                    .get(&h.id)
                                    .is_some_and(|p| p.settled(h.version, cp));
                                if !is_settled {
                                    fresh_with_seq.push((seq, h.clone()));
                                }
                            }
                        } else {
                            for (&seq, h) in hmap {
                                if h.version > state.watermark {
                                    let mut hc = h.clone();
                                    hc.source_id.clear();
                                    fresh_with_seq.push((seq, hc));
                                }
                            }
                        }
                    }
                    drop(lc);
                    fresh_with_seq.sort_by_key(|(seq, _)| *seq);
                }
                let fresh = fresh_with_seq.into_iter().map(|(_, h)| h).collect();
                return Ok((revision, fresh));
            }
        }
        let (revision, heads) = self.heads("", scope)?;
        let fresh = self.source_work_for_targets(&revision, &heads, state, target_set)?;
        Ok((revision, fresh))
    }

    pub fn source_work_for_targets(
        &self,
        revision: &str,
        heads: &[Head],
        state: &mut TimelineState,
        target_set: &HashMap<String, bool>,
    ) -> StoreResult<Vec<Head>> {
        let (_, values) = self.source_values(revision, "memory-source", "")?;
        let mut sources: HashMap<String, SourceState> = HashMap::new();
        state.source_checkpoints.clear();
        for val in values {
            let src = decode_source(&val)?;
            state
                .source_checkpoints
                .insert(src.spec.id.clone(), src.checkpoint);
            sources.insert(src.spec.id.clone(), src);
        }

        let current: HashMap<&str, &Head> = heads.iter().map(|h| (h.id.as_str(), h)).collect();
        let mut kept = Vec::with_capacity(state.pending.len());
        let mut queued = HashSet::new();
        for p in state.pending.drain(..) {
            if !p.source_id.is_empty() {
                let valid = current.get(p.id.as_str()).is_some_and(|h| {
                    h.version == p.version
                        && sources
                            .get(&p.source_id)
                            .is_some_and(|s| s.admits(p.version))
                });
                if !valid {
                    state.source_dirty = true;
                    continue;
                }
            }
            queued.insert(p.id.clone());
            kept.push(p);
        }
        state.pending = kept;

        let stale_ids: Vec<String> = state
            .source_processed
            .keys()
            .filter(|id| !current.contains_key(id.as_str()))
            .cloned()
            .collect();
        for id in stale_ids {
            state.source_processed.remove(&id);
            state.source_dirty = true;
        }

        let mut attached_recs = HashSet::new();
        let active_targets: Vec<String> = target_set
            .iter()
            .filter(|(_, &on)| on)
            .map(|(k, _)| k.clone())
            .collect();
        if !active_targets.is_empty() && self.has_attachments.load(AtomicOrdering::Acquire) {
            if let Ok(atts) = self.active_attached_records_by_target(&active_targets) {
                for att in atts {
                    if !att.record_id.is_empty() {
                        attached_recs.insert(att.record_id);
                    }
                }
            }
        }

        let mut fresh = Vec::new();
        for h_in in heads {
            let mut h = h_in.clone();
            if let Some(src) = sources.get(&h.source_id) {
                if src.spec.kind == "memory_model" || !src.spec.synthetic_origin.is_empty() {
                    continue;
                }
            } else {
                h.source_id.clear();
            }

            if !active_targets.is_empty() {
                let in_target = !h.source_id.is_empty()
                    && target_set.get(&h.source_id).copied().unwrap_or(false)
                    && sources
                        .get(&h.source_id)
                        .is_some_and(|s| s.admits(h.version));
                let in_attached = attached_recs.contains(&h.id);
                let cp = sources
                    .get(&h.source_id)
                    .map(|s| s.checkpoint)
                    .unwrap_or(0);
                let is_settled = state
                    .source_processed
                    .get(&h.id)
                    .is_some_and(|p| p.settled(h.version, cp));
                if (in_target || in_attached) && !queued.contains(&h.id) && !is_settled {
                    fresh.push(h);
                }
                continue;
            }

            if h.source_id.is_empty() {
                if h.version > state.watermark {
                    fresh.push(h);
                }
            } else {
                let cp = sources
                    .get(&h.source_id)
                    .map(|s| s.checkpoint)
                    .unwrap_or(0);
                let is_settled = state
                    .source_processed
                    .get(&h.id)
                    .is_some_and(|p| p.settled(h.version, cp));
                let admits = sources
                    .get(&h.source_id)
                    .is_some_and(|s| s.admits(h.version));
                if !queued.contains(&h.id) && !is_settled && admits {
                    fresh.push(h);
                }
            }
        }
        Ok(fresh)
    }

    pub fn resolve_effective_scope(
        &self,
        _rev_hash: &str,
        scope: Scope,
    ) -> StoreResult<ResolvedScope> {
        if scope.source_ids.is_empty() || !self.has_attachments.load(AtomicOrdering::Acquire) {
            return Ok(ResolvedScope {
                scope,
                ..Default::default()
            });
        }
        let Ok(atts) = self.active_attached_records_by_target(&scope.source_ids) else {
            return Ok(ResolvedScope {
                scope,
                ..Default::default()
            });
        };
        if atts.is_empty() {
            return Ok(ResolvedScope {
                scope,
                ..Default::default()
            });
        }
        let mut out = ResolvedScope {
            scope: Scope {
                workspace_id: scope.workspace_id.clone(),
                session_id: scope.session_id.clone(),
                source_ids: Vec::new(),
            },
            has_restrictions: true,
            unrestricted_sources: HashMap::new(),
            restricted_ids: HashMap::new(),
        };
        let mut seen_leaf = HashSet::new();
        for sid in &scope.source_ids {
            if !sid.is_empty() {
                out.unrestricted_sources.insert(sid.clone(), true);
                if seen_leaf.insert(sid.clone()) {
                    out.scope.source_ids.push(sid.clone());
                }
            }
        }
        let mut any_source_scope = false;
        for att in atts {
            if !att.origin_source_id.is_empty() {
                if seen_leaf.insert(att.origin_source_id.clone()) {
                    out.scope.source_ids.push(att.origin_source_id);
                }
            } else {
                any_source_scope = true;
            }
            if !att.record_id.is_empty() {
                out.restricted_ids.insert(att.record_id, true);
            }
        }
        if any_source_scope {
            out.scope.source_ids.clear();
        }
        Ok(out)
    }

    pub fn reconcile_source_memory(
        &self,
        scope: Scope,
        state: &mut TimelineState,
    ) -> StoreResult<()> {
        if state.memory.events.is_empty()
            && state.memory.facts.is_empty()
            && state.memory.directives.is_empty()
        {
            return Ok(());
        }
        if !self.has_attachments.load(AtomicOrdering::Acquire) {
            let (rev_num, rev_hash) = {
                let conn = self.read_conn()?;
                let pair = resolve_revision(&conn, "")?;
                self.ensure_live_corpus_synced(&conn, pair.0, &pair.1)?;
                pair
            };
            let fast_check: Option<(bool, HashMap<String, bool>)> = {
                let lc = self.index_state.live_corpus.lock();
                if lc.initialized && lc.rev == rev_num && lc.hash == rev_hash {
                    let mut checked: HashMap<String, bool> = HashMap::new();
                    let mut is_ref_ok = |rid: &str| -> bool {
                        if let Some(&cached_ok) = checked.get(rid) {
                            return cached_ok;
                        }
                        let ok = lc
                            .id_to_seq
                            .get(rid)
                            .and_then(|seq| lc.by_seq.get(seq))
                            .filter(|doc| is_head_record(doc.record(), &scope))
                            .is_some_and(|doc| {
                                state
                                    .source_processed
                                    .get(rid)
                                    .is_none_or(|prog| prog.version == doc.version_id && !prog.failed)
                            });
                        checked.insert(rid.to_string(), ok);
                        ok
                    };
                    let mut check_slice = |refs: &[String]| -> bool {
                        !refs.is_empty() && refs.iter().all(|id| is_ref_ok(id))
                    };
                    let mut changed = false;
                    for ev in &state.memory.events {
                        if !check_slice(&ev.records) {
                            changed = true;
                        }
                    }
                    for dir in &state.memory.directives {
                        if !check_slice(&dir.records) {
                            changed = true;
                        }
                    }
                    for vals in state.memory.facts.values() {
                        for fv in vals {
                            if !check_slice(&fv.records) {
                                changed = true;
                            }
                        }
                    }
                    Some((changed, checked))
                } else {
                    None
                }
            };
            if let Some((changed, checked)) = fast_check {
                if !changed {
                    return Ok(());
                }
                let before = memory_size(&state.memory);
                let rebase =
                    !state.source_checkpoints.is_empty() || !state.source_processed.is_empty();
                state.memory = project_timeline_memory(&state.memory, &checked, rebase);
                if memory_size(&state.memory) != before {
                    state.source_dirty = true;
                }
                return Ok(());
            }
        }
        let (_, heads) = self.heads("", scope)?;
        let mut allowed = HashMap::with_capacity(heads.len());
        for h in heads {
            let mut ok = true;
            if let Some(prog) = state.source_processed.get(&h.id) {
                if prog.version != h.version || prog.failed {
                    ok = false;
                }
            }
            allowed.insert(h.id, ok);
        }
        let before = memory_size(&state.memory);
        let rebase = !state.source_checkpoints.is_empty() || !state.source_processed.is_empty();
        state.memory = project_timeline_memory(&state.memory, &allowed, rebase);
        if memory_size(&state.memory) != before {
            state.source_dirty = true;
        }
        Ok(())
    }

    pub fn list_full_source_documents(&self, source: &str) -> StoreResult<Vec<SourceDocument>> {
        if !valid_source_id(source) {
            return Err(StoreError::source_invalid());
        }
        let (_, values) = self.source_values("", "memory-document", source)?;
        let mut out = Vec::with_capacity(values.len());
        for v in values {
            if v.data.get("deleted") == Some(&JsonValue::Bool(true)) {
                continue;
            }
            out.push(document_of(&v));
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(out)
    }

    pub(crate) fn source_document_at(
        &self,
        revision: &str,
        source: &str,
        id: &str,
    ) -> StoreResult<(RecordValue, String)> {
        if !valid_source_id(source) || !horizon_safety::view_string(id, 512) {
            return Err(StoreError::source_invalid());
        }
        let snap = self.get(GetRequest {
            revision: revision.to_string(),
            ids: Some(vec![source_identity("document", source, id)]),
        })?;
        if snap.records.is_empty() {
            return Err(StoreError::SourceNotFound);
        }
        let value: RecordValue =
            serde_json::from_str(&snap.records[0]).map_err(|_| StoreError::source_invalid())?;
        if value.kind != "memory-document"
            || value.data.get("sourceId").and_then(|v| v.as_str()) != Some(source)
            || value.data.get("sourceDocumentId").and_then(|v| v.as_str()) != Some(id)
        {
            return Err(StoreError::source_invalid());
        }
        Ok((value, snap.revision))
    }

    pub fn get_source_documents_by_ids(
        &self,
        source: &str,
        ids: &[String],
    ) -> StoreResult<HashMap<String, SourceDocument>> {
        if !valid_source_id(source) {
            return Err(StoreError::source_invalid());
        }
        let mut out = HashMap::new();
        if ids.is_empty() {
            return Ok(out);
        }
        let mut rec_ids = Vec::with_capacity(ids.len());
        let mut seen = HashSet::with_capacity(ids.len());
        for id in ids {
            if !horizon_safety::view_string(id, 512) {
                return Err(StoreError::source_invalid());
            }
            if seen.insert(id.as_str()) {
                rec_ids.push(source_identity("document", source, id));
            }
        }
        for batch in rec_ids.chunks(500) {
            let snap = self.get(GetRequest {
                revision: String::new(),
                ids: Some(batch.to_vec()),
            })?;
            for raw in snap.records {
                let value: RecordValue =
                    serde_json::from_str(&raw).map_err(|_| StoreError::source_invalid())?;
                if value.kind != "memory-document"
                    || value.data.get("sourceId").and_then(|v| v.as_str()) != Some(source)
                {
                    return Err(StoreError::source_invalid());
                }
                if value.data.get("deleted") == Some(&JsonValue::Bool(true)) {
                    continue;
                }
                let doc = document_of(&value);
                if !doc.id.is_empty() {
                    out.insert(doc.id.clone(), doc);
                }
            }
        }
        Ok(out)
    }

    fn fetch_source_document_values_at(
        &self,
        revision: &str,
        source: &str,
        ids: &[String],
    ) -> StoreResult<HashMap<String, RecordValue>> {
        let mut out = HashMap::with_capacity(ids.len());
        if ids.is_empty() {
            return Ok(out);
        }
        let mut rec_ids = Vec::with_capacity(ids.len());
        for id in ids {
            if !horizon_safety::view_string(id, 512) {
                return Err(StoreError::source_invalid());
            }
            rec_ids.push(source_identity("document", source, id));
        }
        for batch in rec_ids.chunks(500) {
            let snap = self.get(GetRequest {
                revision: revision.to_string(),
                ids: Some(batch.to_vec()),
            })?;
            for raw in snap.records {
                let value: RecordValue =
                    serde_json::from_str(&raw).map_err(|_| StoreError::source_invalid())?;
                let Some(doc_id) = value
                    .data
                    .get("sourceDocumentId")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                else {
                    return Err(StoreError::source_invalid());
                };
                if value.kind != "memory-document"
                    || value.data.get("sourceId").and_then(|v| v.as_str()) != Some(source)
                {
                    return Err(StoreError::source_invalid());
                }
                out.insert(doc_id, value);
            }
        }
        Ok(out)
    }

    pub fn get_source_document(&self, source: &str, id: &str) -> StoreResult<SourceDocument> {
        self.get_source_document_at("", source, id)
    }

    pub fn get_source_document_at(
        &self,
        revision: &str,
        source: &str,
        id: &str,
    ) -> StoreResult<SourceDocument> {
        let (value, _) = self.source_document_at(revision, source, id)?;
        if value.data.get("deleted") == Some(&JsonValue::Bool(true)) {
            return Err(StoreError::SourceNotFound);
        }
        Ok(document_of(&value))
    }

    pub fn list_source_documents(&self, source: &str) -> StoreResult<SourceDocumentList> {
        self.list_source_documents_page(source, "", 50)
    }

    pub fn list_source_documents_page(
        &self,
        source: &str,
        after: &str,
        mut limit: usize,
    ) -> StoreResult<SourceDocumentList> {
        if limit == 0 {
            limit = 50;
        }
        if limit > 1000 || after.len() > 512 {
            return Err(StoreError::source_invalid());
        }
        let (_, _, revision) = self.source_at("", source)?;
        let mut input = JsonMap::new();
        input.insert(
            "kind".to_string(),
            JsonValue::String("memory-document".to_string()),
        );
        input.insert("archived".to_string(), JsonValue::Bool(true));
        input.insert("recent".to_string(), JsonValue::Bool(false));
        let qr = self.query(QueryRequest {
            revision: revision.clone(),
            input,
            scope: Scope {
                source_ids: vec![source.to_string()],
                ..Default::default()
            },
            ..Default::default()
        })?;
        let mut ids = qr.ids;
        ids.sort();

        let mut start = if after.is_empty() {
            0
        } else {
            let Some(pos) = ids.iter().position(|id| id == after) else {
                return Err(StoreError::SourceConflict);
            };
            pos + 1
        };

        let mut out = SourceDocumentList {
            documents: Vec::new(),
            revision: revision.clone(),
            next: String::new(),
        };
        while start < ids.len() && out.documents.len() < limit {
            let end = ids.len().min(start + limit - out.documents.len());
            let snap = self.get(GetRequest {
                revision: revision.clone(),
                ids: Some(ids[start..end].to_vec()),
            })?;
            for raw in snap.records {
                let val: RecordValue = crate::types::decode_json_lenient(&raw)
                    .map_err(|_| StoreError::source_invalid())?;
                if val.data.get("deleted") == Some(&JsonValue::Bool(true)) {
                    continue;
                }
                let mut doc = document_of(&val);
                doc.content.clear();
                doc.records.clear();
                out.documents.push(doc);
            }
            start = end;
        }
        if start < ids.len() {
            out.next = ids[start - 1].clone();
        }
        Ok(out)
    }

    fn fill_session_position(
        &self,
        revision: &str,
        mut parent: RecordValue,
        doc: &SourceDocument,
        pos: &SessionPosition,
    ) -> StoreResult<SourceDocumentPlan> {
        if doc.records.is_empty() || parent.id != source_document_identity(&doc.source_id, &doc.id) {
            return Err(StoreError::SourceConflict);
        }
        let ids: Vec<String> = doc.records.iter().map(|r| r.id.clone()).collect();
        let mut raw_by_id: HashMap<String, String> = HashMap::with_capacity(ids.len());
        for batch in ids.chunks(500) {
            let snap = self.get(GetRequest {
                revision: revision.to_string(),
                ids: Some(batch.to_vec()),
            })?;
            if snap.records.len() != batch.len() {
                return Err(StoreError::SourceConflict);
            }
            for raw in snap.records {
                let val: JsonValue = crate::types::decode_json_lenient(&raw)
                    .map_err(|_| StoreError::SourceConflict)?;
                let Some(id) = val.get("id").and_then(|v| v.as_str()) else {
                    return Err(StoreError::SourceConflict);
                };
                raw_by_id.insert(id.to_string(), raw);
            }
        }
        let now = now_rfc3339_nano();
        let digest = horizon_safety::sha256_hex(&doc.content);
        let mut rows = vec![Upsert::default(); ids.len() + 1];
        let mut links = Vec::with_capacity(ids.len());
        let pos_json = serde_json::to_value(pos).unwrap_or(JsonValue::Null);

        for (i, rref) in doc.records.iter().enumerate() {
            let Some(raw) = raw_by_id.get(&rref.id) else {
                return Err(StoreError::SourceConflict);
            };
            if &make_reference(&rref.id, raw) != rref {
                return Err(StoreError::SourceConflict);
            }
            let mut child: RecordValue =
                crate::types::decode_json_lenient(raw).map_err(|_| StoreError::SourceConflict)?;
            if !matching_session_chunk(&parent, &child) {
                return Err(StoreError::SourceConflict);
            }
            child.updated_at = now.clone();
            child.data.insert("position".to_string(), pos_json.clone());
            child
                .data
                .insert("messageSHA256".to_string(), JsonValue::String(digest.clone()));
            child.data.insert("part".to_string(), json!(i + 1));
            child.data.insert("parts".to_string(), json!(ids.len()));
            let heading = child
                .data
                .get("heading")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let search_text = build_chunk_search_text(&child.title, &heading, &[], &child.content);
            let up = encode_record(&child, &search_text);
            let new_ref = make_reference(&child.id, &up.record_json);
            rows[i + 1] = up;
            links.push(json!({ "hash": new_ref.hash, "id": new_ref.id }));
        }
        parent.updated_at = now;
        parent.data.insert("position".to_string(), pos_json);
        parent
            .data
            .insert("records".to_string(), JsonValue::Array(links));
        rows[0] = encode_record(&parent, "");
        let parent_id = parent.id.clone();
        Ok(SourceDocumentPlan {
            doc: document_of(&parent),
            upserts: rows,
            remove: Vec::new(),
            pending: vec![parent_id],
        })
    }

    fn plan_source_document(
        &self,
        source: &SourceState,
        rev: &str,
        req: PutSourceDocumentRequest,
    ) -> StoreResult<SourceDocumentPlan> {
        let old_res = self.source_document_at(rev, &req.source_id, &req.id);
        let old_opt = match old_res {
            Ok((old, _)) => Some(old),
            Err(StoreError::SourceNotFound) => None,
            Err(e) => return Err(e),
        };
        self.plan_source_document_with_old(source, rev, req, old_opt)
    }

    fn plan_source_document_with_old(
        &self,
        source: &SourceState,
        rev: &str,
        mut req: PutSourceDocumentRequest,
        old_opt: Option<RecordValue>,
    ) -> StoreResult<SourceDocumentPlan> {
        let old_deleted = old_opt
            .as_ref()
            .is_some_and(|old| old.data.get("deleted") == Some(&JsonValue::Bool(true)));

        let old_doc = old_opt.as_ref().map(document_of).unwrap_or_default();
        if let Some(old) = &old_opt {
            if !old_deleted {
                let fill = old_doc.needs_position(req.position.as_ref())?;
                let same = same_source_document(&old_doc, &req);
                if same && !fill {
                    return Ok(SourceDocumentPlan {
                        doc: old_doc,
                        upserts: Vec::new(),
                        remove: Vec::new(),
                        pending: Vec::new(),
                    });
                }
                if !req.if_version.is_empty() && req.if_version != old_doc.version {
                    return Err(StoreError::SourceConflict);
                }
                if same {
                    return self.fill_session_position(
                        rev,
                        old.clone(),
                        &old_doc,
                        req.position.as_ref().expect("fill implies position"),
                    );
                }
                if fill && old_doc.content == req.content {
                    return Err(StoreError::SourceConflict);
                }
                if !req.force_replace
                    && (source.spec.writes != "replace" || req.if_version != old_doc.version)
                {
                    return Err(StoreError::SourceConflict);
                }
            } else if !req.if_version.is_empty() {
                return Err(StoreError::SourceConflict);
            }
        } else if !req.if_version.is_empty() {
            return Err(StoreError::SourceConflict);
        }

        if req.synthetic_origin.is_empty() {
            req.synthetic_origin = source.spec.synthetic_origin.clone();
        }
        let next_gen = old_opt.as_ref().map(|o| o.version).unwrap_or(0) + 1;
        let (mut value, mut upserts) = source_document_records(&req, next_gen);
        if let Some(old) = &old_opt {
            if !old.created_at.is_empty() {
                value.created_at = old.created_at.clone();
            }
        }
        upserts[0] = encode_record(&value, "");
        let remove = old_doc.records.into_iter().map(|r| r.id).collect();
        Ok(SourceDocumentPlan {
            doc: document_of(&value),
            upserts,
            remove,
            pending: Vec::new(),
        })
    }

    pub fn put_source_document(
        &self,
        req: &mut PutSourceDocumentRequest,
    ) -> StoreResult<SourceDocument> {
        if let Some(receipt) = &req.receipt {
            if !receipt.op_id.trim().is_empty() {
                if let Some(prev) = self.check_write_receipt_replay(receipt)? {
                    if let Some(r_mut) = &mut req.receipt {
                        r_mut.committed = prev;
                        r_mut.replayed = true;
                    }
                    return Ok(SourceDocument::default());
                }
            }
        }
        for _ in 0..3 {
            match self.put_source_document_once(req) {
                Err(StoreError::Conflict) => continue,
                other => return other,
            }
        }
        Err(StoreError::SourceConflict)
    }

    fn put_source_document_once(
        &self,
        req: &mut PutSourceDocumentRequest,
    ) -> StoreResult<SourceDocument> {
        normalize_source_document(req)?;
        let (source, _, revision) = self.source_at("", &req.source_id)?;
        let plan = self.plan_source_document(&source, &revision, req.clone())?;
        let doc_out = plan.doc.clone();

        if plan.upserts.is_empty() {
            if let Some(receipt) = &req.receipt {
                if !receipt.op_id.trim().is_empty() {
                    let mut spec = receipt.clone();
                    spec.source_id = req.source_id.clone();
                    if let Some(build_fn) = req.build_response.clone() {
                        let d_clone = doc_out.clone();
                        spec.build_response =
                            Some(std::sync::Arc::new(move |rev, rid| build_fn(&d_clone, rev, rid)));
                    }
                    let (rec, replayed) =
                        self.commit_unchanged_write_receipt(&spec, &revision)?;
                    if let Some(r_mut) = &mut req.receipt {
                        r_mut.committed = rec;
                        r_mut.replayed = replayed;
                    }
                }
            }
            return Ok(doc_out);
        }

        let mut receipt_result: Option<(WriteReceipt, bool)> = None;
        let has_receipt = req
            .receipt
            .as_ref()
            .is_some_and(|r| !r.op_id.trim().is_empty());
        if has_receipt {
            let mut spec = req.receipt.clone().expect("checked");
            spec.source_id = req.source_id.clone();
            if let Some(build_fn) = req.build_response.clone() {
                let d_clone = doc_out.clone();
                spec.build_response =
                    Some(std::sync::Arc::new(move |rev, rid| build_fn(&d_clone, rev, rid)));
            }
            let rr_slot = &mut receipt_result;
            let put_res = self.put(PutRequest {
                pending_documents: plan.pending,
                expected_revision: Some(revision),
                upsert: plan.upserts,
                delete: plan.remove,
                on_tx_commit: Some(Box::new(move |tx, new_rev| {
                    let (rec, replayed) = insert_write_receipt_tx(tx, &spec, new_rev)?;
                    *rr_slot = Some((rec, replayed));
                    if replayed {
                        return Err(StoreError::other("__receipt_replayed__"));
                    }
                    Ok(())
                })),
            });
            match put_res {
                Ok(_) => {
                    if let (Some((rec, _)), Some(r_mut)) = (receipt_result, &mut req.receipt) {
                        r_mut.committed = rec;
                    }
                    return Ok(doc_out);
                }
                Err(StoreError::Other(msg)) if msg == "__receipt_replayed__" => {
                    if let (Some((rec, _)), Some(r_mut)) = (receipt_result, &mut req.receipt) {
                        r_mut.committed = rec;
                        r_mut.replayed = true;
                    }
                    return Ok(SourceDocument::default());
                }
                Err(e) => return Err(e),
            }
        }

        self.put(PutRequest {
            pending_documents: plan.pending,
            expected_revision: Some(revision),
            upsert: plan.upserts,
            delete: plan.remove,
            on_tx_commit: None,
        })?;
        Ok(doc_out)
    }

    pub fn delete_source_document(
        &self,
        source: &str,
        id: &str,
        version: &str,
    ) -> StoreResult<()> {
        for _ in 0..3 {
            match self.delete_source_document_once(source, id, version) {
                Err(StoreError::Conflict) => continue,
                other => return other,
            }
        }
        Err(StoreError::SourceConflict)
    }

    fn delete_source_document_once(
        &self,
        source: &str,
        id: &str,
        version: &str,
    ) -> StoreResult<()> {
        let (mut value, revision) = self.source_document_at("", source, id)?;
        if value.data.get("deleted") == Some(&JsonValue::Bool(true)) {
            if !version.is_empty()
                && value.data.get("deletedVersion").and_then(|v| v.as_str()) == Some(version)
            {
                return Ok(());
            }
            return Err(StoreError::SourceConflict);
        }
        let cur_doc = document_of(&value);
        if version.is_empty() || version != cur_doc.version {
            return Err(StoreError::SourceConflict);
        }
        let remove: Vec<String> = cur_doc.records.into_iter().map(|r| r.id).collect();
        value.content.clear();
        value.data.insert("deleted".to_string(), JsonValue::Bool(true));
        value.data.insert(
            "deletedVersion".to_string(),
            JsonValue::String(version.to_string()),
        );
        value
            .data
            .insert("records".to_string(), JsonValue::Array(Vec::new()));
        value.updated_at = now_rfc3339_nano();
        value.version += 1;
        self.put(PutRequest {
            expected_revision: Some(revision),
            delete: remove,
            upsert: vec![encode_record(&value, "")],
            ..Default::default()
        })?;
        Ok(())
    }

    pub fn sync_source_documents(
        &self,
        overlay: Option<&Overlay>,
        req: &mut SyncSourceRequest,
    ) -> StoreResult<SyncSourceResult> {
        self.sync_source_documents_with_receipts(overlay, req, &mut [])
    }

    pub fn sync_source_documents_with_receipts(
        &self,
        overlay: Option<&Overlay>,
        req: &mut SyncSourceRequest,
        extra_receipts: &mut [ExtraSyncReceipt],
    ) -> StoreResult<SyncSourceResult> {
        if let Some(receipt) = &req.receipt {
            if !receipt.op_id.trim().is_empty() {
                if let Some(prev) = self.check_write_receipt_replay(receipt)? {
                    if extra_receipts.is_empty() {
                        if let Some(r_mut) = &mut req.receipt {
                            r_mut.committed = prev;
                            r_mut.replayed = true;
                        }
                        return Ok(SyncSourceResult::default());
                    }
                }
            }
        }
        for extra in extra_receipts.iter_mut() {
            if !extra.receipt.op_id.trim().is_empty() {
                if let Some(prev) = self.check_write_receipt_replay(&extra.receipt)? {
                    extra.receipt.committed = prev;
                    extra.receipt.replayed = true;
                }
            }
        }
        for _ in 0..3 {
            match self.sync_source_documents_once(overlay, req, extra_receipts) {
                Err(StoreError::Conflict) => continue,
                other => return other,
            }
        }
        Err(StoreError::SourceConflict)
    }

    fn commit_unchanged_write_receipts_batch(
        &self,
        source_id: &str,
        revision: &str,
        out: &SyncSourceResult,
        req: &mut SyncSourceRequest,
        extra_receipts: &mut [ExtraSyncReceipt],
    ) -> StoreResult<()> {
        let has_primary = req
            .receipt
            .as_ref()
            .is_some_and(|r| !r.op_id.trim().is_empty());
        let has_extras = extra_receipts
            .iter()
            .any(|e| !e.receipt.op_id.trim().is_empty() && !e.receipt.replayed);
        if self.readonly || (!has_primary && !has_extras) {
            return Ok(());
        }
        if extra_receipts.is_empty() {
            if let Some(receipt) = &req.receipt {
                if !receipt.op_id.trim().is_empty() {
                    let mut spec = receipt.clone();
                    spec.source_id = source_id.to_string();
                    if let Some(build_fn) = req.build_response.clone() {
                        let out_clone = out.clone();
                        spec.build_response =
                            Some(std::sync::Arc::new(move |rev, rid| build_fn(&out_clone, rev, rid)));
                    }
                    let (rec, replayed) =
                        self.commit_unchanged_write_receipt(&spec, revision)?;
                    if let Some(r_mut) = &mut req.receipt {
                        r_mut.committed = rec;
                        r_mut.replayed = replayed;
                    }
                }
            }
            return Ok(());
        }

        let mut conn = self.db.lock_conn()?;
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let mut any_inserted = false;
        if let Some(receipt) = &req.receipt {
            if !receipt.op_id.trim().is_empty() {
                let mut spec = receipt.clone();
                spec.source_id = source_id.to_string();
                if let Some(build_fn) = req.build_response.clone() {
                    let out_clone = out.clone();
                    spec.build_response =
                        Some(std::sync::Arc::new(move |rev, rid| build_fn(&out_clone, rev, rid)));
                }
                let (rec, replayed) = insert_write_receipt_tx(&tx, &spec, revision)?;
                if !replayed {
                    any_inserted = true;
                }
                if let Some(r_mut) = &mut req.receipt {
                    r_mut.committed = rec;
                    r_mut.replayed = replayed;
                }
            }
        }
        for extra in extra_receipts.iter_mut() {
            if extra.receipt.op_id.trim().is_empty() || extra.receipt.replayed {
                continue;
            }
            let mut spec = extra.receipt.clone();
            if spec.source_id.is_empty() {
                spec.source_id = source_id.to_string();
            }
            if let Some(build_fn) = extra.build_response.clone() {
                let out_clone = out.clone();
                spec.build_response =
                    Some(std::sync::Arc::new(move |rev, rid| build_fn(&out_clone, rev, rid)));
            }
            let (rec, replayed) = insert_write_receipt_tx(&tx, &spec, revision)?;
            if !replayed {
                any_inserted = true;
            }
            extra.receipt.committed = rec;
            extra.receipt.replayed = replayed;
        }
        if any_inserted {
            tx.commit()?;
        }
        Ok(())
    }

    fn sync_source_documents_once(
        &self,
        overlay: Option<&Overlay>,
        req: &mut SyncSourceRequest,
        extra_receipts: &mut [ExtraSyncReceipt],
    ) -> StoreResult<SyncSourceResult> {
        if !valid_source_id(&req.source_id) || req.upserts.len() + req.deletes.len() > 2000 {
            return Err(StoreError::source_invalid());
        }
        let mut auto_source_upsert: Option<Upsert> = None;
        let (source, source_val, revision_hash) = match self.source_at_opt("", &req.source_id)? {
            (Some((st, sv)), rev) => (st, sv, rev),
            (None, rev) if req.auto_create_source.is_some() => {
                let mut auto_spec = req.auto_create_source.clone().expect("checked");
                if auto_spec.id.is_empty() {
                    auto_spec.id = req.source_id.clone();
                }
                if auto_spec.id != req.source_id {
                    return Err(StoreError::source_invalid());
                }
                validate_source_spec(&mut auto_spec)?;
                let st = SourceState {
                    spec: auto_spec,
                    ..Default::default()
                };
                let sv = source_value(&st);
                auto_source_upsert = Some(encode_record(&sv, ""));
                (st, sv, rev)
            }
            (None, _) => return Err(StoreError::SourceNotFound),
        };

        let mut seen = HashSet::with_capacity(req.upserts.len() + req.deletes.len());
        let mut normalized_upserts = Vec::with_capacity(req.upserts.len());
        let mut total_bytes = 0i64;
        for u_in in &req.upserts {
            let mut u = u_in.clone();
            if u.source_id.is_empty() {
                u.source_id = req.source_id.clone();
            }
            if u.source_id != req.source_id {
                return Err(StoreError::source_invalid());
            }
            normalize_source_document(&mut u)?;
            if u.synthetic_origin.is_empty() && !source.spec.synthetic_origin.is_empty() {
                u.synthetic_origin = source.spec.synthetic_origin.clone();
            }
            if !seen.insert(u.id.clone()) {
                return Err(StoreError::source_invalid());
            }
            total_bytes += u.content.len() as i64;
            normalized_upserts.push(u);
        }
        for d in &req.deletes {
            if d.id.is_empty() || d.id.len() > 512 || !seen.insert(d.id.clone()) {
                return Err(StoreError::source_invalid());
            }
        }

        let mut out = SyncSourceResult {
            source: Source::default(),
            upserted: Vec::new(),
            deleted: Vec::new(),
            revision: revision_hash.clone(),
            total_bytes,
        };

        if normalized_upserts.is_empty() && req.deletes.is_empty() && auto_source_upsert.is_none() {
            out.source = self.get_source(overlay, &req.source_id)?;
            let src_id = req.source_id.clone();
            self.commit_unchanged_write_receipts_batch(
                &src_id,
                &revision_hash,
                &out,
                req,
                extra_receipts,
            )?;
            return Ok(out);
        }

        let mut all_upserts = Vec::new();
        if let Some(auto_up) = auto_source_upsert {
            all_upserts.push(auto_up);
        }
        let mut all_deletes = Vec::new();
        let mut pending_documents = Vec::new();
        let mut pending_chunks = Vec::new();

        let mut lookup_doc_ids = Vec::with_capacity(normalized_upserts.len() + req.deletes.len());
        for u in &normalized_upserts {
            lookup_doc_ids.push(u.id.clone());
        }
        for d in &req.deletes {
            lookup_doc_ids.push(d.id.clone());
        }
        let mut existing_docs =
            self.fetch_source_document_values_at(&revision_hash, &req.source_id, &lookup_doc_ids)?;

        for u in normalized_upserts {
            let old_opt = existing_docs.remove(&u.id);
            let plan = self.plan_source_document_with_old(&source, &revision_hash, u, old_opt)?;
            if !plan.pending.is_empty() {
                pending_documents.extend(plan.pending);
                for rref in &plan.doc.records {
                    pending_chunks.push(rref.id.clone());
                }
            }
            all_upserts.extend(plan.upserts);
            all_deletes.extend(plan.remove);
            out.upserted.push(plan.doc);
        }

        for d in &req.deletes {
            let Some(mut value) = existing_docs.remove(&d.id) else {
                return Err(StoreError::SourceNotFound);
            };
            if value.data.get("deleted") == Some(&JsonValue::Bool(true)) {
                if !d.if_version.is_empty()
                    && value.data.get("deletedVersion").and_then(|v| v.as_str())
                        == Some(d.if_version.as_str())
                {
                    out.deleted.push(d.id.clone());
                    continue;
                }
                return Err(StoreError::SourceConflict);
            }
            let cur_doc = document_of(&value);
            if d.if_version.is_empty() || d.if_version != cur_doc.version {
                return Err(StoreError::SourceConflict);
            }
            for rref in cur_doc.records {
                all_deletes.push(rref.id);
            }
            value.content.clear();
            value.data.insert("deleted".to_string(), JsonValue::Bool(true));
            value.data.insert(
                "deletedVersion".to_string(),
                JsonValue::String(d.if_version.clone()),
            );
            value
                .data
                .insert("records".to_string(), JsonValue::Array(Vec::new()));
            value.updated_at = now_rfc3339_nano();
            value.version += 1;
            all_upserts.push(encode_record(&value, ""));
            out.deleted.push(d.id.clone());
        }

        if !all_upserts.is_empty() || !all_deletes.is_empty() {
            all_deletes.sort();
            all_deletes.dedup();
            let completed_tl = if let Some(ov) = overlay {
                let (organizer, _) = ov.load_timelines_arc(Scope::default())?;
                for cid in &pending_chunks {
                    if let Some(prog) = organizer.source_processed.get(cid) {
                        if !prog.failed {
                            return Err(StoreError::SourceConflict);
                        }
                    }
                }
                organizer
            } else {
                Arc::new(empty_timeline_state())
            };
            let resolved = self.resolve_effective_scope(
                &revision_hash,
                Scope {
                    source_ids: vec![req.source_id.clone()],
                    ..Default::default()
                },
            )?;

            let mut receipt_result: Option<(WriteReceipt, bool)> = None;
            let mut extra_results: Vec<Option<(WriteReceipt, bool)>> =
                vec![None; extra_receipts.len()];
            let extra_specs: Vec<ExtraSyncReceipt> = extra_receipts.to_vec();
            let has_extras = !extra_specs.is_empty();
            let req_receipt = req.receipt.clone();
            let req_build_resp = req.build_response.clone();
            let req_source_id = req.source_id.clone();
            let out_ref = &mut out;
            let rr_ref = &mut receipt_result;
            let er_ref = &mut extra_results;

            let put_res = self.put(PutRequest {
                pending_documents,
                expected_revision: Some(revision_hash),
                upsert: all_upserts,
                delete: all_deletes,
                on_tx_commit: Some(Box::new(move |tx, new_rev| {
                    let computed_src = self.source_status_in_tx(
                        tx,
                        &source,
                        &source_val,
                        &completed_tl.source_processed,
                        &resolved,
                        new_rev,
                    )?;
                    out_ref.source = computed_src;
                    out_ref.revision = new_rev.to_string();
                    if let Some(rcpt) = req_receipt {
                        if !rcpt.op_id.trim().is_empty() {
                            let mut spec = rcpt;
                            spec.source_id = req_source_id.clone();
                            if let Some(build_fn) = req_build_resp {
                                let out_snap = out_ref.clone();
                                spec.build_response = Some(std::sync::Arc::new(move |rev, rid| {
                                    build_fn(&out_snap, rev, rid)
                                }));
                            }
                            let (rec, replayed) = insert_write_receipt_tx(tx, &spec, new_rev)?;
                            *rr_ref = Some((rec, replayed));
                            if replayed && !has_extras {
                                return Err(StoreError::other("__receipt_replayed__"));
                            }
                        }
                    }
                    for (idx, extra) in extra_specs.into_iter().enumerate() {
                        if extra.receipt.op_id.trim().is_empty() || extra.receipt.replayed {
                            continue;
                        }
                        let mut spec = extra.receipt;
                        if spec.source_id.is_empty() {
                            spec.source_id = req_source_id.clone();
                        }
                        if let Some(build_fn) = extra.build_response {
                            let out_snap = out_ref.clone();
                            spec.build_response = Some(std::sync::Arc::new(move |rev, rid| {
                                build_fn(&out_snap, rev, rid)
                            }));
                        }
                        let (rec, replayed) = insert_write_receipt_tx(tx, &spec, new_rev)?;
                        er_ref[idx] = Some((rec, replayed));
                    }
                    Ok(())
                })),
            });

            match put_res {
                Ok(_) => {
                    if let (Some((rec, replayed)), Some(r_mut)) = (receipt_result, &mut req.receipt)
                    {
                        r_mut.committed = rec;
                        r_mut.replayed = replayed;
                    }
                    for (idx, slot) in extra_results.into_iter().enumerate() {
                        if let Some((rec, replayed)) = slot {
                            extra_receipts[idx].receipt.committed = rec;
                            extra_receipts[idx].receipt.replayed = replayed;
                        }
                    }
                    return Ok(out);
                }
                Err(StoreError::Other(msg)) if msg == "__receipt_replayed__" => {
                    if let (Some((rec, _)), Some(r_mut)) = (receipt_result, &mut req.receipt) {
                        r_mut.committed = rec;
                        r_mut.replayed = true;
                    }
                    return Ok(SyncSourceResult::default());
                }
                Err(e) => return Err(e),
            }
        }

        out.source = self.get_source(overlay, &req.source_id)?;
        let src_id = req.source_id.clone();
        self.commit_unchanged_write_receipts_batch(
            &src_id,
            &revision_hash,
            &out,
            req,
            extra_receipts,
        )?;
        Ok(out)
    }

    pub fn delete_source(&self, id: &str, if_version: &str) -> StoreResult<()> {
        for _ in 0..3 {
            match self.delete_source_once(id, if_version) {
                Err(StoreError::Conflict) => continue,
                other => return other,
            }
        }
        Err(StoreError::SourceConflict)
    }

    fn delete_source_once(&self, id: &str, if_version: &str) -> StoreResult<()> {
        let (_, old, revision_hash) = self.source_at("", id)?;
        let current_version = make_reference(&old.id, &record_json(&old)).hash;
        if !if_version.is_empty() && if_version != current_version {
            return Err(StoreError::SourceConflict);
        }
        let mut remove = vec![old.id];
        let (_, doc_vals) = self.source_values(&revision_hash, "memory-document", id)?;
        for dv in doc_vals {
            remove.push(dv.id);
        }
        let (_, heads) = self.heads(
            &revision_hash,
            Scope {
                source_ids: vec![id.to_string()],
                ..Default::default()
            },
        )?;
        for h in heads {
            remove.push(h.id);
        }
        remove.sort();
        remove.dedup();
        self.put(PutRequest {
            expected_revision: Some(revision_hash),
            delete: remove,
            ..Default::default()
        })?;
        Ok(())
    }

    pub fn check_write_receipt_replay(
        &self,
        spec: &WriteReceiptSpec,
    ) -> StoreResult<Option<WriteReceipt>> {
        if spec.op_id.trim().is_empty() {
            return Ok(None);
        }
        let conn = self.read_conn()?;
        if let Some(prev) = lookup_write_receipt_row(&conn, &spec.op_id)? {
            if prev.action != spec.action
                || !match_request_digest(&prev.request_digest, &spec.request_digest)
            {
                return Err(StoreError::OpDigestMismatch);
            }
            return Ok(Some(prev));
        }
        check_operation_conflict_for_receipt(&conn, spec)?;
        drop(conn);
        if !self.unified {
            if let Some((wdb, rdb_opt)) = self.aux_db(false)? {
                if let Some(pool) = rdb_opt {
                    let rconn = pool.acquire()?;
                    check_operation_conflict_for_receipt(&rconn, spec)?;
                } else {
                    let wconn = wdb.lock_conn()?;
                    check_operation_conflict_for_receipt(&wconn, spec)?;
                }
            }
        }
        Ok(None)
    }

    pub fn commit_unchanged_write_receipt(
        &self,
        spec: &WriteReceiptSpec,
        revision: &str,
    ) -> StoreResult<(WriteReceipt, bool)> {
        if self.readonly || spec.op_id.trim().is_empty() {
            return Ok((WriteReceipt::default(), false));
        }
        if !self.unified {
            if let Some((wdb, rdb_opt)) = self.aux_db(false)? {
                if let Some(pool) = rdb_opt {
                    let rconn = pool.acquire()?;
                    check_operation_conflict_for_receipt(&rconn, spec)?;
                } else {
                    let wconn = wdb.lock_conn()?;
                    check_operation_conflict_for_receipt(&wconn, spec)?;
                }
            }
        }
        let mut conn = self.db.lock_conn()?;
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let (rec, replayed) = insert_write_receipt_tx(&tx, spec, revision)?;
        if !replayed {
            tx.commit()?;
        }
        Ok((rec, replayed))
    }

    pub fn lookup_write_receipt(&self, op_id: &str) -> StoreResult<Option<WriteReceipt>> {
        if op_id.trim().is_empty() {
            return Ok(None);
        }
        let conn = self.read_conn()?;
        lookup_write_receipt_row(&conn, op_id)
    }

    pub fn save_write_receipt(&self, mut rec: WriteReceipt) -> StoreResult<WriteReceipt> {
        if self.readonly || rec.op_id.trim().is_empty() {
            return Ok(rec);
        }
        if rec.receipt_id.is_empty() {
            rec.receipt_id = new_write_receipt_id();
        }
        if rec.created_at.is_empty() {
            rec.created_at = now_rfc3339_nano();
        }
        let conn = self.db.lock_conn()?;
        conn.execute(
            "INSERT INTO write_receipts(receipt_id, op_id, action, source_id, request_digest, revision, response_json, created_at)
             VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
             ON CONFLICT(op_id) DO NOTHING",
            params![
                rec.receipt_id,
                rec.op_id,
                rec.action,
                rec.source_id,
                rec.request_digest,
                rec.revision,
                rec.response_json,
                rec.created_at
            ],
        )?;
        Ok(rec)
    }

    pub fn get_source_manifest(
        &self,
        overlay: Option<&Overlay>,
        source_id: &str,
    ) -> StoreResult<SourceManifest> {
        let src = self.get_source(overlay, source_id)?;
        let doc_list = self.list_source_documents_page(source_id, "", 1000)?;
        let mut streams = Vec::new();
        let conn = self.read_conn()?;
        match conn.prepare(
            "SELECT source_id, stream_id, committed_bytes, prefix_digest, next_seq, latest_version, updated_at
             FROM source_streams WHERE source_id = ?1 ORDER BY stream_id ASC",
        ) {
            Ok(mut stmt) => {
                let mut rows = stmt.query(params![source_id])?;
                while let Some(row) = rows.next()? {
                    streams.push(StreamState {
                        source_id: row.get(0)?,
                        stream_id: row.get(1)?,
                        committed_bytes: row.get(2)?,
                        prefix_digest: row.get(3)?,
                        next_seq: row.get(4)?,
                        latest_version: row.get(5)?,
                        updated_at: row.get(6)?,
                    });
                }
            }
            Err(e) if e.to_string().contains("no such table") => {}
            Err(e) => return Err(e.into()),
        }
        Ok(SourceManifest {
            source: src,
            revision: doc_list.revision,
            documents: doc_list.documents,
            streams,
        })
    }

    pub fn append_source_stream(
        &self,
        overlay: Option<&Overlay>,
        req: AppendStreamRequest,
    ) -> StoreResult<AppendStreamResult> {
        if self.readonly {
            return Err(StoreError::ReadOnly("store is readonly".to_string()));
        }
        let source_id = req.source_id.trim();
        let stream_id = req.stream_id.trim();
        if !valid_source_id(source_id)
            || stream_id.is_empty()
            || stream_id.len() > 128
            || req.expected_bytes < 0
        {
            return Err(StoreError::source_invalid());
        }
        validate_stream_append_payload(&req.format, &req.data)?;
        let op_id = req.op_id.trim().to_string();
        let digest = if req.request_digest.trim().is_empty() {
            make_reference(
                "append",
                &format!(
                    "{source_id}\x00{stream_id}\x00{}\x00{}\x00{}",
                    req.expected_bytes, req.expected_prefix_digest, req.data
                ),
            )
            .hash
        } else {
            req.request_digest.trim().to_string()
        };

        if !op_id.is_empty() {
            if let Some(prev) = self.lookup_write_receipt(&op_id)? {
                if prev.action != "source_append"
                    || prev.source_id != source_id
                    || prev.request_digest != digest
                {
                    return Err(StoreError::OpDigestMismatch);
                }
                if let Ok(mut cached) =
                    serde_json::from_str::<AppendStreamResult>(&prev.response_json)
                {
                    cached.replayed = true;
                    return Ok(cached);
                }
            }
        }

        let (source, _, rev_hash) = self.source_at("", source_id)?;

        let mut res = {
            let mut conn = self.db.lock_conn()?;
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            let cur: StreamState = tx
                .query_row(
                    "SELECT committed_bytes, prefix_digest, next_seq, latest_version, updated_at
                     FROM source_streams WHERE source_id = ?1 AND stream_id = ?2",
                    params![source_id, stream_id],
                    |r| {
                        Ok(StreamState {
                            source_id: source_id.to_string(),
                            stream_id: stream_id.to_string(),
                            committed_bytes: r.get(0)?,
                            prefix_digest: r.get(1)?,
                            next_seq: r.get(2)?,
                            latest_version: r.get(3)?,
                            updated_at: r.get(4)?,
                        })
                    },
                )
                .optional()?
                .unwrap_or_else(|| StreamState {
                    source_id: source_id.to_string(),
                    stream_id: stream_id.to_string(),
                    ..Default::default()
                });

            if !req.expected_prefix_digest.is_empty()
                && cur.committed_bytes > 0
                && req.expected_prefix_digest != cur.prefix_digest
            {
                return Err(StoreError::StreamPrefixMismatch(format!(
                    ": expected prefix {}, got {}",
                    req.expected_prefix_digest, cur.prefix_digest
                )));
            }
            if req.expected_bytes != cur.committed_bytes {
                return Err(StoreError::StreamOffsetMismatch(format!(
                    ": expected byte offset {}, committed {}",
                    req.expected_bytes, cur.committed_bytes
                )));
            }

            let next_seq = cur.next_seq + 1;
            let doc_id = format!("stream-{stream_id}-{next_seq:06}");
            let mut doc_req = PutSourceDocumentRequest {
                source_id: source_id.to_string(),
                id: doc_id,
                title: req.title,
                content: req.data.clone(),
                locator: req.locator,
                event_at: req.event_at,
                synthetic_origin: source.spec.synthetic_origin,
                ..Default::default()
            };
            normalize_source_document(&mut doc_req)?;
            let (mut value, mut upserts) = source_document_records(&doc_req, 1);
            value
                .data
                .insert("streamId".to_string(), JsonValue::String(stream_id.to_string()));
            value.data.insert("streamSeq".to_string(), json!(next_seq));
            value
                .data
                .insert("startByte".to_string(), json!(cur.committed_bytes));
            value.data.insert(
                "endByte".to_string(),
                json!(cur.committed_bytes + req.data.len() as i64),
            );
            upserts[0] = encode_record(&value, "");

            let corpus_guard = crate::query_index::StagedCorpusGuard::new(self);
            let new_rev = self.put_in_tx(
                &tx,
                &PutRequest {
                    expected_revision: Some(rev_hash),
                    upsert: upserts,
                    ..Default::default()
                },
            )?;

            let now = now_rfc3339_nano();
            let doc_out = document_of(&value);
            let next_state = StreamState {
                source_id: source_id.to_string(),
                stream_id: stream_id.to_string(),
                committed_bytes: cur.committed_bytes + req.data.len() as i64,
                prefix_digest: chain_prefix_digest(&cur.prefix_digest, &req.data),
                next_seq,
                latest_version: doc_out.version.clone(),
                updated_at: now.clone(),
            };
            tx.execute(
                "INSERT INTO source_streams(source_id, stream_id, committed_bytes, prefix_digest, next_seq, latest_version, updated_at)
                 VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7)
                 ON CONFLICT(source_id, stream_id) DO UPDATE SET
                   committed_bytes = excluded.committed_bytes,
                   prefix_digest = excluded.prefix_digest,
                   next_seq = excluded.next_seq,
                   latest_version = excluded.latest_version,
                   updated_at = excluded.updated_at",
                params![
                    source_id,
                    stream_id,
                    next_state.committed_bytes,
                    next_state.prefix_digest,
                    next_state.next_seq,
                    next_state.latest_version,
                    now
                ],
            )?;

            let mut res = AppendStreamResult {
                source: Source::default(),
                document: doc_out,
                stream: next_state,
                receipt_id: String::new(),
                op_id: op_id.clone(),
                replayed: false,
                revision: new_rev.clone(),
            };
            if !op_id.is_empty() {
                res.receipt_id = new_write_receipt_id();
                let raw_resp = serde_json::to_string(&res)?;
                tx.execute(
                    "INSERT INTO write_receipts(receipt_id, op_id, action, source_id, request_digest, revision, response_json, created_at)
                     VALUES(?1, ?2, 'source_append', ?3, ?4, ?5, ?6, ?7)",
                    params![res.receipt_id, op_id, source_id, digest, new_rev, raw_resp, now],
                )?;
            }
            tx.commit()?;
            corpus_guard.commit();
            res
        };
        self.on_after_put();
        if let Ok(refreshed) = self.get_source(overlay, source_id) {
            res.source = refreshed;
        }
        Ok(res)
    }

    // === Attachments (`attachments.go`) ===

    fn bump_attachment_version_tx(tx: &Transaction<'_>) -> StoreResult<()> {
        tx.execute(
            "INSERT INTO meta(key, value) VALUES('attachment_version', '1')
             ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT)",
            [],
        )?;
        Ok(())
    }

    pub fn attach_source_records(
        &self,
        req: &mut AttachRecordsRequest,
    ) -> StoreResult<Vec<SourceAttachment>> {
        if self.readonly {
            return Err(StoreError::ReadOnly("store is readonly".to_string()));
        }
        if let Some(receipt) = &req.receipt {
            if !receipt.op_id.trim().is_empty() {
                if let Some(prev) = self.check_write_receipt_replay(receipt)? {
                    if let Some(r_mut) = &mut req.receipt {
                        r_mut.committed = prev;
                        r_mut.replayed = true;
                    }
                    return Ok(Vec::new());
                }
            }
        }
        let target_id = req.target_source_id.trim().to_string();
        if !valid_source_id(&target_id) {
            return Err(StoreError::source_invalid());
        }
        self.source_at("", &target_id)?;

        let revoke_id = req.revoke_attachment_id.trim().to_string();
        let supersedes_id = req.supersedes_id.trim().to_string();
        if req.attachment_id.len() > 128 || supersedes_id.len() > 128 || revoke_id.len() > 128 {
            return Err(StoreError::source_invalid());
        }
        let now = now_rfc3339_nano();

        if !revoke_id.is_empty() {
            let mut conn = self.db.lock_conn()?;
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            let row: Option<(String, String, i64, String)> = tx
                .query_row(
                    "SELECT origin_source_id, record_id, record_version, record_hash
                     FROM source_attachments WHERE attachment_id = ?1 AND target_source_id = ?2",
                    params![revoke_id, target_id],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
                )
                .optional()?;
            let Some((orig_src, _rec_id, rec_ver, rec_hash)) = row else {
                return Err(StoreError::SourceNotFound);
            };
            tx.execute(
                "UPDATE source_attachments SET revoked_at = ?1 WHERE attachment_id = ?2 AND revoked_at = ''",
                params![now, revoke_id],
            )?;
            let notice_hash = make_reference("rev", &format!("{target_id}\x00{revoke_id}")).hash;
            let notice_id = format!("rev_{}", &notice_hash[..20]);
            tx.execute(
                "INSERT INTO source_attachments(attachment_id, target_source_id, origin_source_id, record_id, record_version, record_hash, mandatory, supersedes_id, revoked_at, created_at)
                 VALUES(?1, ?2, ?3, '', ?4, ?5, 1, ?6, '', ?7)
                 ON CONFLICT(attachment_id) DO NOTHING",
                params![notice_id, target_id, orig_src, rec_ver, rec_hash, revoke_id, now],
            )?;
            Self::bump_attachment_version_tx(&tx)?;
            let out = vec![SourceAttachment {
                attachment_id: notice_id,
                target_source_id: target_id.clone(),
                origin_source_id: orig_src,
                chunk_id: String::new(),
                record_id: String::new(),
                record_version: rec_ver,
                record_hash: rec_hash,
                mandatory: true,
                supersedes_id: revoke_id.clone(),
                revoked_at: String::new(),
                created_at: now,
                title: String::new(),
                content: format!("Revoked prior requirement {revoke_id}"),
                is_revocation: true,
            }];
            if let Some(receipt) = &req.receipt {
                if !receipt.op_id.trim().is_empty() {
                    let (_, rev_hash) =
                        resolve_revision(&tx, "").unwrap_or((0, String::new()));
                    let mut spec = receipt.clone();
                    spec.source_id = target_id;
                    if let Some(build_fn) = req.build_response.clone() {
                        let out_clone = out.clone();
                        spec.build_response =
                            Some(std::sync::Arc::new(move |rev, rid| build_fn(&out_clone, rev, rid)));
                    }
                    let (rec, replayed) = insert_write_receipt_tx(&tx, &spec, &rev_hash)?;
                    if let Some(r_mut) = &mut req.receipt {
                        r_mut.committed = rec;
                        if replayed {
                            r_mut.replayed = true;
                            return Ok(Vec::new());
                        }
                    }
                }
            }
            tx.commit()?;
            drop(conn);
            self.refresh_attachment_flag();
            self.has_any_attachments.store(true, AtomicOrdering::Release);
            return Ok(out);
        }

        if req.record_ids.is_empty() || req.record_ids.len() > 100 {
            return Err(StoreError::source_invalid());
        }
        let origin_filter = req.origin_source_id.trim().to_string();
        if !origin_filter.is_empty() && !valid_source_id(&origin_filter) {
            return Err(StoreError::source_invalid());
        }
        if req.record_ids.len() > 1 && !req.attachment_id.trim().is_empty() {
            return Err(StoreError::source_invalid());
        }

        let mut unique_ids = Vec::with_capacity(req.record_ids.len());
        let mut seen = HashSet::new();
        for rid_raw in &req.record_ids {
            let rid = rid_raw.trim();
            if rid.is_empty() || rid.len() > 256 {
                return Err(StoreError::source_invalid());
            }
            if seen.insert(rid.to_string()) {
                unique_ids.push(rid.to_string());
            }
        }

        let snap = self.get(GetRequest {
            revision: String::new(),
            ids: Some(unique_ids.clone()),
        })?;
        struct ResolvedRec {
            origin: String,
            hash: String,
            ver: i64,
            title: String,
            text: String,
        }
        let mut rec_meta: HashMap<String, ResolvedRec> = HashMap::with_capacity(unique_ids.len());
        for raw in snap.records {
            let Ok(val) = serde_json::from_str::<RecordValue>(&raw) else {
                continue;
            };
            if val.id.is_empty() {
                continue;
            }
            if matches!(
                val.kind.as_str(),
                "memory-document" | "memory-index" | "memory-source"
            ) {
                return Err(StoreError::source_invalid());
            }
            let sid = val
                .data
                .get("sourceId")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if !origin_filter.is_empty() && sid != origin_filter {
                return Err(StoreError::SourceNotFound);
            }
            let rref = make_reference(&val.id, &raw);
            rec_meta.insert(
                val.id.clone(),
                ResolvedRec {
                    origin: sid,
                    hash: rref.hash,
                    ver: val.version as i64,
                    title: val.title,
                    text: val.content,
                },
            );
        }
        if rec_meta.len() != unique_ids.len() {
            return Err(StoreError::SourceNotFound);
        }
        if !origin_filter.is_empty() {
            if let Ok((_, heads)) = self.heads(
                &snap.revision,
                Scope {
                    source_ids: vec![origin_filter.clone()],
                    ..Default::default()
                },
            ) {
                let head_ver: HashMap<String, i64> =
                    heads.into_iter().map(|h| (h.id, h.version)).collect();
                for (id, m) in &mut rec_meta {
                    if let Some(&hv) = head_ver.get(id) {
                        m.ver = hv;
                    }
                }
            }
        }

        let mut conn = self.db.lock_conn()?;
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        if !supersedes_id.is_empty() {
            tx.execute(
                "UPDATE source_attachments SET revoked_at = ?1 WHERE attachment_id = ?2 AND target_source_id = ?3 AND revoked_at = ''",
                params![now, supersedes_id, target_id],
            )?;
        }
        let mand_int: i32 = if req.mandatory { 1 } else { 0 };
        let mut out = Vec::with_capacity(unique_ids.len());
        for rid in &unique_ids {
            let meta = &rec_meta[rid];
            let att_id = if req.attachment_id.trim().is_empty() {
                let h = make_reference(
                    "att",
                    &format!(
                        "{target_id}\x00{}\x00{rid}\x00{supersedes_id}\x00{mand_int}",
                        meta.origin
                    ),
                )
                .hash;
                format!("att_{}", &h[..20])
            } else {
                req.attachment_id.trim().to_string()
            };
            tx.execute(
                "INSERT INTO source_attachments(attachment_id, target_source_id, origin_source_id, record_id, record_version, record_hash, mandatory, supersedes_id, revoked_at, created_at)
                 VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, '', ?9)
                 ON CONFLICT(attachment_id) DO UPDATE SET
                   record_version = excluded.record_version,
                   record_hash = excluded.record_hash,
                   mandatory = excluded.mandatory,
                   supersedes_id = excluded.supersedes_id,
                   revoked_at = ''",
                params![
                    att_id,
                    target_id,
                    meta.origin,
                    rid,
                    meta.ver,
                    meta.hash,
                    mand_int,
                    supersedes_id,
                    now
                ],
            )?;
            out.push(SourceAttachment {
                attachment_id: att_id,
                target_source_id: target_id.clone(),
                origin_source_id: meta.origin.clone(),
                chunk_id: rid.clone(),
                record_id: rid.clone(),
                record_version: meta.ver,
                record_hash: meta.hash.clone(),
                mandatory: req.mandatory,
                supersedes_id: supersedes_id.clone(),
                revoked_at: String::new(),
                created_at: now.clone(),
                title: meta.title.clone(),
                content: meta.text.clone(),
                is_revocation: false,
            });
        }
        Self::bump_attachment_version_tx(&tx)?;
        if let Some(receipt) = &req.receipt {
            if !receipt.op_id.trim().is_empty() {
                let (_, rev_hash) = resolve_revision(&tx, "").unwrap_or((0, String::new()));
                let mut spec = receipt.clone();
                spec.source_id = target_id;
                if let Some(build_fn) = req.build_response.clone() {
                    let out_clone = out.clone();
                    spec.build_response =
                        Some(std::sync::Arc::new(move |rev, rid| build_fn(&out_clone, rev, rid)));
                }
                let (rec, replayed) = insert_write_receipt_tx(&tx, &spec, &rev_hash)?;
                if let Some(r_mut) = &mut req.receipt {
                    r_mut.committed = rec;
                    if replayed {
                        r_mut.replayed = true;
                        return Ok(Vec::new());
                    }
                }
            }
        }
        tx.commit()?;
        self.has_attachments.store(true, AtomicOrdering::Release);
        self.has_any_attachments.store(true, AtomicOrdering::Release);
        Ok(out)
    }

    pub fn attachment_version(&self) -> StoreResult<i64> {
        let conn = self.read_conn()?;
        let raw: Option<String> = conn
            .query_row(
                "SELECT value FROM meta WHERE key = 'attachment_version'",
                [],
                |r| r.get(0),
            )
            .optional()?;
        Ok(raw
            .and_then(|s| s.trim().parse::<i64>().ok())
            .unwrap_or(0))
    }

    pub fn timeline_cache_snapshot(
        &self,
        overlay: Option<&Overlay>,
        mut scope: Scope,
    ) -> StoreResult<(String, String, i64)> {
        let conn = self.read_conn()?;
        let (_, raw_rev) = resolve_revision(&conn, "")?;
        let att_ver: i64 = conn
            .query_row(
                "SELECT value FROM meta WHERE key = 'attachment_version'",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()?
            .and_then(|s| s.trim().parse::<i64>().ok())
            .unwrap_or(0);
        let tl_token = if let Some(ov) = overlay {
            scope.source_ids.clear();
            if self.unified && std::sync::Arc::ptr_eq(&ov.db, &self.db) {
                let sk = scope_key(scope);
                match conn.query_row(
                    "SELECT token FROM timelines WHERE scope = ?1",
                    params![sk],
                    |r| r.get::<_, String>(0),
                ) {
                    Ok(t) => t,
                    Err(rusqlite::Error::QueryReturnedNoRows) => String::new(),
                    Err(e) if ov.readonly && e.to_string().contains("no such table") => {
                        String::new()
                    }
                    Err(e) => return Err(e.into()),
                }
            } else {
                drop(conn);
                ov.load_timeline_token(scope)?
            }
        } else {
            String::new()
        };
        Ok((raw_rev, tl_token, att_ver))
    }

    pub fn revoked_attached_records_by_target(
        &self,
        target_source_ids: &[String],
    ) -> StoreResult<HashMap<String, SourceAttachment>> {
        if target_source_ids.is_empty()
            || !self.has_any_attachments.load(AtomicOrdering::Acquire)
        {
            return Ok(HashMap::new());
        }
        let mut clean = Vec::new();
        let mut seen = HashSet::new();
        for id in target_source_ids {
            if !id.is_empty() && seen.insert(id.as_str()) {
                clean.push(id.clone());
            }
        }
        if clean.is_empty() {
            return Ok(HashMap::new());
        }
        let conn = self.read_conn()?;
        let ph = sql_placeholders(clean.len());
        let sql = format!(
            "SELECT attachment_id, target_source_id, origin_source_id, record_id, record_version, record_hash, mandatory, supersedes_id, revoked_at, created_at
             FROM source_attachments
             WHERE record_id != '' AND target_source_id IN ({ph})
             ORDER BY rowid ASC"
        );
        let mut stmt = match conn.prepare(&sql) {
            Ok(s) => s,
            Err(e) if e.to_string().contains("no such table") => return Ok(HashMap::new()),
            Err(e) => return Err(e.into()),
        };
        let mut rows = stmt.query(params_from_iter(clean.iter()))?;
        let mut active = HashSet::new();
        let mut revoked = HashMap::new();
        while let Some(row) = rows.next()? {
            let mand: i32 = row.get(6)?;
            let a = SourceAttachment {
                attachment_id: row.get(0)?,
                target_source_id: row.get(1)?,
                origin_source_id: row.get(2)?,
                chunk_id: String::new(),
                record_id: row.get(3)?,
                record_version: row.get(4)?,
                record_hash: row.get(5)?,
                mandatory: mand != 0,
                supersedes_id: row.get(7)?,
                revoked_at: row.get(8)?,
                created_at: row.get(9)?,
                title: String::new(),
                content: String::new(),
                is_revocation: false,
            };
            if a.revoked_at.is_empty() {
                active.insert(a.record_id.clone());
            } else {
                revoked.insert(a.record_id.clone(), a);
            }
        }
        for id in active {
            revoked.remove(&id);
        }
        Ok(revoked)
    }

    pub fn active_attached_records_by_target(
        &self,
        target_source_ids: &[String],
    ) -> StoreResult<Vec<SourceAttachment>> {
        if target_source_ids.is_empty() || !self.has_attachments.load(AtomicOrdering::Acquire) {
            return Ok(Vec::new());
        }
        let clean: Vec<&String> = target_source_ids.iter().filter(|s| !s.is_empty()).collect();
        if clean.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.read_conn()?;
        let ph = sql_placeholders(clean.len());
        let sql = format!(
            "SELECT attachment_id, target_source_id, origin_source_id, record_id, record_version, record_hash, mandatory, supersedes_id, revoked_at, created_at
             FROM source_attachments
             WHERE revoked_at = '' AND record_id != '' AND target_source_id IN ({ph})
             ORDER BY rowid ASC"
        );
        let mut stmt = match conn.prepare(&sql) {
            Ok(s) => s,
            Err(e) if e.to_string().contains("no such table") => return Ok(Vec::new()),
            Err(e) => return Err(e.into()),
        };
        let mut rows = stmt.query(params_from_iter(clean.iter()))?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            let mand: i32 = row.get(6)?;
            out.push(SourceAttachment {
                attachment_id: row.get(0)?,
                target_source_id: row.get(1)?,
                origin_source_id: row.get(2)?,
                chunk_id: String::new(),
                record_id: row.get(3)?,
                record_version: row.get(4)?,
                record_hash: row.get(5)?,
                mandatory: mand != 0,
                supersedes_id: row.get(7)?,
                revoked_at: row.get(8)?,
                created_at: row.get(9)?,
                title: String::new(),
                content: String::new(),
                is_revocation: false,
            });
        }
        Ok(out)
    }

    pub fn list_mandatory_attachments(
        &self,
        target_source_ids: &[String],
    ) -> StoreResult<(Vec<SourceAttachment>, i64)> {
        if target_source_ids.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let mut clean = Vec::new();
        let mut seen = HashSet::new();
        for id in target_source_ids {
            if !id.is_empty() && seen.insert(id.as_str()) {
                clean.push(id.clone());
            }
        }
        if clean.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let mut out = Vec::new();
        let mut max_row_id = 0i64;
        let mut rec_ids = Vec::new();
        {
            let conn = self.read_conn()?;
            let ph = sql_placeholders(clean.len());
            let sql = format!(
                "SELECT rowid, attachment_id, target_source_id, origin_source_id, record_id, record_version, record_hash, mandatory, supersedes_id, revoked_at, created_at
                 FROM source_attachments
                 WHERE revoked_at = '' AND mandatory = 1 AND target_source_id IN ({ph})
                 ORDER BY rowid ASC"
            );
            let mut stmt = match conn.prepare(&sql) {
                Ok(s) => s,
                Err(e) if e.to_string().contains("no such table") => return Ok((Vec::new(), 0)),
                Err(e) => return Err(e.into()),
            };
            let mut rows = stmt.query(params_from_iter(clean.iter()))?;
            while let Some(row) = rows.next()? {
                let rid_num: i64 = row.get(0)?;
                let mand: i32 = row.get(7)?;
                let mut a = SourceAttachment {
                    attachment_id: row.get(1)?,
                    target_source_id: row.get(2)?,
                    origin_source_id: row.get(3)?,
                    chunk_id: String::new(),
                    record_id: row.get(4)?,
                    record_version: row.get(5)?,
                    record_hash: row.get(6)?,
                    mandatory: mand != 0,
                    supersedes_id: row.get(8)?,
                    revoked_at: row.get(9)?,
                    created_at: row.get(10)?,
                    title: String::new(),
                    content: String::new(),
                    is_revocation: false,
                };
                if rid_num > max_row_id {
                    max_row_id = rid_num;
                }
                if a.record_id.is_empty() {
                    a.is_revocation = true;
                    a.content = format!("Revoked prior requirement {}", a.supersedes_id);
                } else {
                    rec_ids.push(a.record_id.clone());
                }
                out.push(a);
            }
        }
        if !rec_ids.is_empty() {
            rec_ids.sort();
            rec_ids.dedup();
            let mut values: HashMap<String, RecordValue> = HashMap::new();
            let mut hashes: HashMap<String, String> = HashMap::new();
            for batch in rec_ids.chunks(200) {
                let snap = self.get(GetRequest {
                    revision: String::new(),
                    ids: Some(batch.to_vec()),
                })?;
                for raw in snap.records {
                    if let Ok(rv) = serde_json::from_str::<RecordValue>(&raw) {
                        if !rv.id.is_empty() {
                            hashes.insert(rv.id.clone(), make_reference(&rv.id, &raw).hash);
                            values.insert(rv.id.clone(), rv);
                        }
                    }
                }
            }
            let mut filtered = Vec::with_capacity(out.len());
            for mut a in out {
                if a.is_revocation {
                    filtered.push(a);
                    continue;
                }
                let Some(rv) = values.get(&a.record_id) else {
                    continue;
                };
                a.title = rv.title.clone();
                a.content = rv.content.clone();
                a.record_hash = hashes.get(&a.record_id).cloned().unwrap_or_default();
                if !a.supersedes_id.is_empty() && !a.content.is_empty() {
                    a.content = format!("[Supersedes {}] {}", a.supersedes_id, a.content);
                }
                filtered.push(a);
            }
            out = filtered;
        }
        Ok((out, max_row_id))
    }
}
