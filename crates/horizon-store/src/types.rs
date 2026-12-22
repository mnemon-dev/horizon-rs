use chrono::{DateTime, Utc};
use horizon_safety::Usage;
use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Value as JsonValue};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

pub const EMPTY_REVISION: &str = "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945";
pub const CURRENT_BUSINESS_SCHEMA_VERSION: i32 = 4;

pub const HORIZON_DB_NAME: &str = "horizon.db";
pub const RECORDS_DB_NAME: &str = "records.db";
pub const OVERLAY_DB_NAME: &str = "memory-index.db";
pub const ALT_OVERLAY_DB_NAME: &str = "memory-agent.db";
pub const VIEWS_DB_NAME: &str = "memory-views.db";
pub const STORAGE_MANIFEST_NAME: &str = "horizon-storage.json";

pub const LAYOUT_UNIFIED: &str = "unified";
pub const LAYOUT_SPLIT: &str = "split";

pub const TIMELINE_FORMAT: &str = "mnemon-consolidation/v1";
pub const CONVERSATION_FORMAT: &str = "conversation-v1";

pub const MAX_CONVERSATION_BYTES: usize = 100_000;
pub const MAX_CONVERSATION_MESSAGES: usize = 10_000;

pub const LAYER_EMBED_TEXT: usize = 1500;
pub const LAYER_EMBED_BATCH: usize = 256;

pub const OP_STATE_RUNNING: &str = "running";
pub const OP_STATE_SUCCEEDED: &str = "succeeded";
pub const OP_STATE_FAILED: &str = "failed";
pub const OP_STATE_UNKNOWN: &str = "unknown";

pub const STEP_STATE_PREPARED: &str = "prepared";
pub const STEP_STATE_SUCCEEDED: &str = "succeeded";
pub const STEP_STATE_FAILED: &str = "failed";
pub const STEP_STATE_UNKNOWN: &str = "unknown";

pub const TARGET_VIEW_BUILD: &str = "view_build";
pub const TARGET_VIEW_REGISTER: &str = "view_register";
pub const TARGET_SOURCE_CONSOLIDATE: &str = "source_consolidate";
pub const TARGET_SOURCE_SEARCH: &str = "source_search";
pub const TARGET_SOURCE_PUT: &str = "source_put";
pub const TARGET_SOURCE_SYNC: &str = "source_sync";
pub const TARGET_SOURCE_ATTACH: &str = "source_attach_records";
pub const TARGET_LITE_ADD: &str = "lite_add";
pub const TARGET_LITE_SEARCH: &str = "lite_search";

pub const NEG_USIZE_SENTINEL: usize = usize::MAX;

pub(crate) fn is_false(v: &bool) -> bool {
    !*v
}
pub(crate) fn is_zero_i32(v: &i32) -> bool {
    *v == 0
}
pub(crate) fn is_zero_i64(v: &i64) -> bool {
    *v == 0
}
pub(crate) fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}
pub(crate) fn is_zero_f64(v: &f64) -> bool {
    *v == 0.0
}

pub fn null_as_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de> + Default,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

pub fn deserialize_signed_usize_sentinel<'de, D>(deserializer: D) -> Result<usize, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct SignedUsizeVisitor;
    impl<'de> serde::de::Visitor<'de> for SignedUsizeVisitor {
        type Value = usize;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an integer")
        }
        fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<usize, E> {
            if v < 0 {
                Ok(NEG_USIZE_SENTINEL)
            } else {
                usize::try_from(v).map_err(|_| E::custom("integer out of range"))
            }
        }
        fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<usize, E> {
            usize::try_from(v).map_err(|_| E::custom("integer out of range"))
        }
        fn visit_unit<E: serde::de::Error>(self) -> Result<usize, E> {
            Ok(0)
        }
        fn visit_none<E: serde::de::Error>(self) -> Result<usize, E> {
            Ok(0)
        }
    }
    deserializer.deserialize_any(SignedUsizeVisitor)
}

pub fn format_go_json_f64(f: f64) -> Result<String, &'static str> {
    if !f.is_finite() {
        return Err("json: unsupported value: NaN or Inf");
    }
    let abs = f.abs();
    if abs == 0.0 || (1e-6..1e21).contains(&abs) {
        Ok(f.to_string())
    } else {
        let s = format!("{f:e}");
        if let Some((mant, exp)) = s.split_once('e') {
            if exp.starts_with('-') || exp.starts_with('+') {
                Ok(s)
            } else {
                Ok(format!("{mant}e+{exp}"))
            }
        } else {
            Ok(s)
        }
    }
}

pub fn serialize_go_f64<S>(v: &f64, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    if v.is_finite()
        && v.fract() == 0.0
        && !(*v == 0.0 && v.is_sign_negative())
        && (-9_007_199_254_740_992.0..=9_007_199_254_740_992.0).contains(v)
    {
        serializer.serialize_i64(*v as i64)
    } else {
        serializer.serialize_f64(*v)
    }
}

/// Serializes `value` matching Go `encoding/json.Marshal`:
/// - Preserves struct declaration field order
/// - Formats finite whole-number floats without `.0` and uses Go's `[1e-6, 1e21)` scientific cutoffs
/// - Escapes `<`, `>`, `&`, `\b` (`\u0008`), `\f` (`\u000c`), U+2028 (`\u2028`), U+2029 (`\u2029`)
pub fn go_json_marshal<T: Serialize + ?Sized>(value: &T) -> serde_json::Result<String> {
    let raw = serde_json::to_string(value)?;
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len() + 16);
    let mut in_str = false;
    let mut i = 0usize;
    while i < bytes.len() {
        if !in_str {
            let b = bytes[i];
            if b == b'"' {
                in_str = true;
                out.push('"');
                i += 1;
            } else if b == b'-' || b.is_ascii_digit() {
                let start = i;
                i += 1;
                while i < bytes.len()
                    && matches!(bytes[i], b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
                {
                    i += 1;
                }
                let tok = &raw[start..i];
                if tok.contains(['.', 'e', 'E']) {
                    let f: f64 = tok.parse().map_err(serde::ser::Error::custom)?;
                    let formatted = format_go_json_f64(f).map_err(serde::ser::Error::custom)?;
                    out.push_str(&formatted);
                } else {
                    out.push_str(tok);
                }
            } else {
                out.push(b as char);
                i += 1;
            }
        } else {
            let ch = raw[i..].chars().next().expect("non-empty slice");
            if ch == '"' {
                in_str = false;
                out.push('"');
                i += 1;
            } else if ch == '\\' {
                let esc = bytes[i + 1];
                if esc == b'u' {
                    out.push_str(&raw[i..i + 6]);
                    i += 6;
                } else {
                    out.push('\\');
                    out.push(esc as char);
                    i += 2;
                }
            } else {
                match ch {
                    '<' => out.push_str("\\u003c"),
                    '>' => out.push_str("\\u003e"),
                    '&' => out.push_str("\\u0026"),
                    '\u{2028}' => out.push_str("\\u2028"),
                    '\u{2029}' => out.push_str("\\u2029"),
                    _ => out.push(ch),
                }
                i += ch.len_utf8();
            }
        }
    }
    Ok(out)
}

/// Sanitizes unpaired UTF-16 surrogate escapes (`\uD800`..`\uDFFF`) inside JSON string
/// literals to `\ufffd` so `serde_json` matches Go `encoding/json.Unmarshal` replacement
/// behavior while leaving valid surrogate pairs and `\\uXXXX` untouched.
pub fn sanitize_json_lone_surrogates(raw: &str) -> std::borrow::Cow<'_, str> {
    if !raw
        .as_bytes()
        .windows(2)
        .any(|w| w == b"\\u" || w == b"\\U")
    {
        return std::borrow::Cow::Borrowed(raw);
    }
    let bytes = raw.as_bytes();
    let mut out: Option<String> = None;
    let mut copied_until = 0usize;
    let mut in_str = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if !in_str {
            if b == b'"' {
                in_str = true;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = false;
            i += 1;
            continue;
        }
        if b == b'\\' {
            if i + 1 >= bytes.len() {
                break;
            }
            let esc = bytes[i + 1];
            if esc == b'u' && i + 6 <= bytes.len() {
                if let Ok(hex_s) = std::str::from_utf8(&bytes[i + 2..i + 6]) {
                    if let Ok(code) = u16::from_str_radix(hex_s, 16) {
                        if (0xD800..=0xDBFF).contains(&code) {
                            let paired = i + 12 <= bytes.len()
                                && &bytes[i + 6..i + 8] == b"\\u"
                                && std::str::from_utf8(&bytes[i + 8..i + 12])
                                    .ok()
                                    .and_then(|s| u16::from_str_radix(s, 16).ok())
                                    .is_some_and(|low| (0xDC00..=0xDFFF).contains(&low));
                            if paired {
                                i += 12;
                                continue;
                            }
                            let buf = out.get_or_insert_with(|| String::with_capacity(raw.len()));
                            buf.push_str(&raw[copied_until..i]);
                            buf.push_str("\\ufffd");
                            i += 6;
                            copied_until = i;
                            continue;
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            let buf = out.get_or_insert_with(|| String::with_capacity(raw.len()));
                            buf.push_str(&raw[copied_until..i]);
                            buf.push_str("\\ufffd");
                            i += 6;
                            copied_until = i;
                            continue;
                        }
                    }
                }
                i += 6;
                continue;
            }
            let next_ch = raw[i + 1..].chars().next().expect("checked i+1");
            i += 1 + next_ch.len_utf8();
            continue;
        }
        let ch = raw[i..].chars().next().expect("checked i");
        i += ch.len_utf8();
    }
    match out {
        None => std::borrow::Cow::Borrowed(raw),
        Some(mut buf) => {
            buf.push_str(&raw[copied_until..]);
            std::borrow::Cow::Owned(buf)
        }
    }
}

pub fn decode_json_lenient<T: serde::de::DeserializeOwned>(raw: &str) -> serde_json::Result<T> {
    match serde_json::from_str::<T>(raw) {
        Ok(v) => Ok(v),
        Err(err) => match sanitize_json_lone_surrogates(raw) {
            std::borrow::Cow::Borrowed(_) => Err(err),
            std::borrow::Cow::Owned(sanitized) => serde_json::from_str::<T>(&sanitized),
        },
    }
}

#[inline]
pub fn push_go_lower_char(ch: char, out: &mut String) {
    if ch.is_ascii() {
        out.push(ch.to_ascii_lowercase());
    } else if ch == '\u{0130}' {
        out.push('i');
    } else {
        let mut it = ch.to_lowercase();
        if let Some(first) = it.next() {
            if it.next().is_none() {
                out.push(first);
            } else {
                out.push(ch);
            }
        }
    }
}

/// Matches Go's per-rune `strings.ToLower` (`'İ'` U+0130 -> `'i'`, final `'Σ'` -> `'σ'`).
pub fn go_strings_to_lower(s: &str) -> String {
    if s.is_ascii() {
        return s.to_ascii_lowercase();
    }
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        push_go_lower_char(ch, &mut out);
    }
    out
}

/// Parsed timestamp matching Go 1.24 `time.Parse(time.RFC3339Nano, s)` (`"2006-01-02T15:04:05.999999999Z07:00"`):
/// - Strict 4-digit year `0000..=9999`, 2-digit month/day, uppercase `'T'`
/// - 1-or-2-digit hour (`0..=23`), 2-digit minute (`00..=59`), 2-digit second (`00..=59`)
/// - Optional `.` or `,` fractional seconds with `>= 1` ASCII digits, truncated (not rounded) after 9 digits
/// - Strict uppercase `'Z'` or `('+' | '-')` + 2-digit `zh` (`00..=24`) + `':'` + 2-digit `zm` (`00..=99`)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GoRfc3339Time {
    pub utc: DateTime<Utc>,
    pub offset_secs: i32,
}

impl GoRfc3339Time {
    pub fn format_rfc3339_nano(&self) -> String {
        use chrono::{Datelike, Timelike};
        let local = self
            .utc
            .naive_utc()
            .checked_add_signed(chrono::TimeDelta::seconds(self.offset_secs as i64))
            .unwrap_or_else(|| self.utc.naive_utc());
        Self::format_local_parts(
            local.year(),
            local.month(),
            local.day(),
            local.hour(),
            local.minute(),
            local.second(),
            local.and_utc().timestamp_subsec_nanos(),
            self.offset_secs,
        )
    }

    pub fn format_local_parts(
        year: i32,
        month: u32,
        day: u32,
        hour: u32,
        minute: u32,
        second: u32,
        nanos: u32,
        offset_secs: i32,
    ) -> String {
        let y_str = if year < 0 {
            format!("-{:04}", -(year as i64))
        } else {
            format!("{year:04}")
        };
        let base = format!("{y_str}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}");
        let frac_part = if nanos == 0 {
            String::new()
        } else {
            let frac = format!("{nanos:09}");
            format!(".{}", frac.trim_end_matches('0'))
        };
        let tz_part = if offset_secs == 0 {
            "Z".to_string()
        } else {
            let sign = if offset_secs < 0 { '-' } else { '+' };
            let abs = offset_secs.abs();
            format!("{sign}{:02}:{:02}", abs / 3600, (abs % 3600) / 60)
        };
        format!("{base}{frac_part}{tz_part}")
    }
}

pub fn parse_go_rfc3339_nano(s: &str) -> Option<GoRfc3339Time> {
    let b = s.as_bytes();
    if b.len() < 19 || b[4] != b'-' || b[7] != b'-' || b[10] != b'T' {
        return None;
    }
    let parse_2 = |slice: &[u8]| -> Option<u32> {
        if slice.len() == 2 && slice[0].is_ascii_digit() && slice[1].is_ascii_digit() {
            Some(((slice[0] - b'0') as u32) * 10 + ((slice[1] - b'0') as u32))
        } else {
            None
        }
    };
    if !b[0..4].iter().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let year: i32 = std::str::from_utf8(&b[0..4]).ok()?.parse().ok()?;
    let month = parse_2(&b[5..7])?;
    let day = parse_2(&b[8..10])?;
    let nd = chrono::NaiveDate::from_ymd_opt(year, month, day)?;

    let mut pos = 11usize;
    let h_start = pos;
    while pos < b.len() && pos - h_start < 2 && b[pos].is_ascii_digit() {
        pos += 1;
    }
    if pos == h_start || pos >= b.len() || b[pos] != b':' {
        return None;
    }
    let hour: u32 = std::str::from_utf8(&b[h_start..pos]).ok()?.parse().ok()?;
    if hour > 23 {
        return None;
    }
    pos += 1; // ':'
    if pos + 5 > b.len() || b[pos + 2] != b':' {
        return None;
    }
    let minute = parse_2(&b[pos..pos + 2])?;
    let second = parse_2(&b[pos + 3..pos + 5])?;
    if minute > 59 || second > 59 {
        return None;
    }
    pos += 5;

    let mut nanos: u32 = 0;
    if pos < b.len() && (b[pos] == b'.' || b[pos] == b',') {
        pos += 1;
        let f_start = pos;
        while pos < b.len() && b[pos].is_ascii_digit() {
            pos += 1;
        }
        let frac_len = pos - f_start;
        if frac_len == 0 {
            return None;
        }
        let take = frac_len.min(9);
        let mut val: u32 = 0;
        for &ch in &b[f_start..f_start + take] {
            val = val * 10 + (ch - b'0') as u32;
        }
        for _ in take..9 {
            val *= 10;
        }
        nanos = val;
    }

    let offset_secs: i32 = if pos + 1 == b.len() && b[pos] == b'Z' {
        0
    } else if pos + 6 == b.len() && (b[pos] == b'+' || b[pos] == b'-') && b[pos + 3] == b':' {
        let sign = if b[pos] == b'-' { -1 } else { 1 };
        let zh = parse_2(&b[pos + 1..pos + 3])?;
        let zm = parse_2(&b[pos + 4..pos + 6])?;
        if zh > 24 || zm > 99 {
            return None;
        }
        sign * ((zh as i32) * 3600 + (zm as i32) * 60)
    } else {
        return None;
    };

    let local_ndt = nd.and_hms_nano_opt(hour, minute, second, nanos)?;
    let utc_ndt = local_ndt.checked_sub_signed(chrono::TimeDelta::seconds(offset_secs as i64))?;
    Some(GoRfc3339Time {
        utc: DateTime::from_naive_utc_and_offset(utc_ndt, Utc),
        offset_secs,
    })
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Upsert {
    #[serde(rename = "recordJSON", default)]
    pub record_json: String,
    #[serde(rename = "searchText", default)]
    pub search_text: String,
    #[serde(rename = "vectorText", default)]
    pub vector_text: String,
}

pub type TxCommitHook<'a> =
    Box<dyn FnOnce(&rusqlite::Transaction<'_>, &str) -> crate::StoreResult<()> + 'a>;

#[derive(Default, Serialize, Deserialize)]
pub struct PutRequest<'a> {
    #[serde(skip)]
    pub pending_documents: Vec<String>,
    #[serde(rename = "expectedRevision", default)]
    pub expected_revision: Option<String>,
    #[serde(rename = "upsert", default, deserialize_with = "null_as_default")]
    pub upsert: Vec<Upsert>,
    #[serde(rename = "delete", default, deserialize_with = "null_as_default")]
    pub delete: Vec<String>,
    #[serde(skip)]
    pub on_tx_commit: Option<TxCommitHook<'a>>,
}

impl std::fmt::Debug for PutRequest<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PutRequest")
            .field("expected_revision", &self.expected_revision)
            .field("upsert_len", &self.upsert.len())
            .field("delete_len", &self.delete.len())
            .finish()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GetRequest {
    #[serde(rename = "revision", default, skip_serializing_if = "String::is_empty")]
    pub revision: String,
    /// `None` fetches all current records at `revision`; `Some(vec![])` fetches 0 records (revision only).
    #[serde(rename = "ids", default, skip_serializing_if = "Option::is_none")]
    pub ids: Option<Vec<String>>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Snapshot {
    #[serde(rename = "revision", default)]
    pub revision: String,
    #[serde(rename = "records", default, deserialize_with = "null_as_default")]
    pub records: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageManifest {
    #[serde(rename = "version", default)]
    pub version: i32,
    #[serde(rename = "schemaVersion", default, skip_serializing_if = "is_zero_i32")]
    pub schema_version: i32,
    #[serde(rename = "layout", default)]
    pub layout: String,
    #[serde(rename = "overlayFile", default, skip_serializing_if = "String::is_empty")]
    pub overlay_file: String,
    #[serde(rename = "migratedAt", default, skip_serializing_if = "String::is_empty")]
    pub migrated_at: String,
    #[serde(rename = "rolledBackAt", default, skip_serializing_if = "String::is_empty")]
    pub rolled_back_at: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Scope {
    #[serde(rename = "workspaceId", default, skip_serializing_if = "Option::is_none")]
    pub workspace_id: Option<String>,
    #[serde(rename = "sessionId", default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(
        rename = "sourceIds",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub source_ids: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Reference {
    #[serde(rename = "id", default)]
    pub id: String,
    #[serde(rename = "hash", default)]
    pub hash: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriteRequest {
    #[serde(rename = "id", default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    #[serde(rename = "text", default)]
    pub text: String,
    #[serde(rename = "source", default, skip_serializing_if = "String::is_empty")]
    pub source: String,
    #[serde(rename = "at", default, skip_serializing_if = "String::is_empty")]
    pub at: String,
    #[serde(rename = "scope", default, skip_serializing_if = "String::is_empty")]
    pub scope: String,
    #[serde(rename = "workspaceId", default, skip_serializing_if = "String::is_empty")]
    pub workspace_id: String,
    #[serde(rename = "sessionId", default, skip_serializing_if = "String::is_empty")]
    pub session_id: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriteResult {
    #[serde(rename = "revision", default)]
    pub revision: String,
    #[serde(rename = "document", default)]
    pub document: Reference,
    #[serde(rename = "records", default, deserialize_with = "null_as_default")]
    pub records: Vec<Reference>,
}

/// Canonical JSON record envelope stored in `record_versions.record_json`.
/// Field declaration order matches Go's `recordValue` struct 1:1 so SHA-256
/// reference hashes match byte-for-byte between Go and Rust.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RecordValue {
    #[serde(rename = "id", default)]
    pub id: String,
    #[serde(rename = "kind", default)]
    pub kind: String,
    #[serde(rename = "title", default)]
    pub title: String,
    #[serde(rename = "content", default)]
    pub content: String,
    #[serde(rename = "scope", default)]
    pub scope: String,
    #[serde(rename = "workspaceId", default, skip_serializing_if = "Option::is_none")]
    pub workspace_id: Option<String>,
    #[serde(rename = "sessionId", default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(rename = "date", default, skip_serializing_if = "Option::is_none")]
    pub date: Option<String>,
    #[serde(rename = "state", default)]
    pub state: String,
    #[serde(rename = "data", default, deserialize_with = "null_as_default")]
    pub data: BTreeMap<String, JsonValue>,
    #[serde(rename = "signals", default)]
    pub signals: i32,
    #[serde(rename = "version", default)]
    pub version: i32,
    #[serde(rename = "createdAt", default)]
    pub created_at: String,
    #[serde(rename = "updatedAt", default)]
    pub updated_at: String,
    #[serde(rename = "history", default, deserialize_with = "null_as_default")]
    pub history: Vec<JsonValue>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Evidence {
    #[serde(flatten)]
    pub reference: Reference,
    #[serde(rename = "text", default)]
    pub text: String,
    #[serde(rename = "role", default, skip_serializing_if = "String::is_empty")]
    pub role: String,
    #[serde(rename = "source", default, skip_serializing_if = "String::is_empty")]
    pub source: String,
    #[serde(rename = "sourceId", default, skip_serializing_if = "String::is_empty")]
    pub source_id: String,
    #[serde(rename = "date", default, skip_serializing_if = "String::is_empty")]
    pub date: String,
    #[serde(rename = "parent", default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<Reference>,
    #[serde(rename = "changedLater", default, skip_serializing_if = "is_false")]
    pub changed_later: bool,
    #[serde(rename = "truncated", default, skip_serializing_if = "is_false")]
    pub truncated: bool,
    #[serde(rename = "start", default)]
    pub start: usize,
    #[serde(rename = "end", default)]
    pub end: usize,
    #[serde(
        rename = "score",
        default,
        skip_serializing_if = "is_zero_f64",
        serialize_with = "serialize_go_f64"
    )]
    pub score: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CitationMetadata {
    pub id: String,
    pub hash: String,
    pub origin_record_id: String,
    pub origin_hash: String,
    pub source_id: String,
    pub document_id: String,
    pub role: String,
    pub heading: String,
    pub anchor: String,
    pub title: String,
    pub locator: String,
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Head {
    #[serde(rename = "ID", alias = "id", default)]
    pub id: String,
    #[serde(rename = "Version", alias = "version", default)]
    pub version: i64,
    #[serde(rename = "sourceId", default, skip_serializing_if = "String::is_empty")]
    pub source_id: String,
    #[serde(rename = "WriteRevision", alias = "writeRevision", default)]
    pub write_revision: i64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageRecord {
    pub seq: i64,
    pub version: i64,
    pub json: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SourceParent {
    #[serde(rename = "sourceId", default)]
    pub source_id: String,
    #[serde(rename = "relation", default)]
    pub relation: String,
}

pub type SessionParent = SourceParent;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SourceSpec {
    #[serde(
        rename = "parents",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub parents: Vec<SourceParent>,
    #[serde(rename = "meta", default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<BTreeMap<String, JsonValue>>,
    #[serde(rename = "id", default)]
    pub id: String,
    #[serde(rename = "name", default)]
    pub name: String,
    #[serde(rename = "format", default, skip_serializing_if = "String::is_empty")]
    pub format: String,
    #[serde(rename = "writes", default)]
    pub writes: String,
    #[serde(rename = "consolidation", default)]
    pub consolidation: String,
    #[serde(rename = "kind", default, skip_serializing_if = "String::is_empty")]
    pub kind: String,
    #[serde(rename = "syntheticOrigin", default, skip_serializing_if = "String::is_empty")]
    pub synthetic_origin: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Source {
    #[serde(flatten)]
    pub spec: SourceSpec,
    #[serde(rename = "version", default)]
    pub version: String,
    #[serde(rename = "readyThrough", default)]
    pub ready_through: i64,
    #[serde(rename = "documents", default)]
    pub documents: usize,
    #[serde(rename = "records", default)]
    pub records: usize,
    #[serde(rename = "pending", default)]
    pub pending: usize,
    #[serde(rename = "failed", default)]
    pub failed: usize,
    #[serde(rename = "ready", default)]
    pub ready: usize,
    #[serde(rename = "updatedAt", default)]
    pub updated_at: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RegisterSourceRequest {
    #[serde(flatten)]
    pub spec: SourceSpec,
    #[serde(rename = "ifVersion", default, skip_serializing_if = "String::is_empty")]
    pub if_version: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SourceList {
    #[serde(rename = "sources", default, deserialize_with = "null_as_default")]
    pub sources: Vec<Source>,
    #[serde(rename = "revision", default)]
    pub revision: String,
}

#[derive(Debug, Clone, Default)]
pub struct ResolvedScope {
    pub scope: Scope,
    pub has_restrictions: bool,
    pub unrestricted_sources: HashMap<String, bool>,
    pub restricted_ids: HashMap<String, bool>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionPosition {
    #[serde(rename = "session", default)]
    pub session: String,
    #[serde(rename = "turn", default, skip_serializing_if = "String::is_empty")]
    pub turn: String,
    #[serde(rename = "ordinal", default)]
    pub ordinal: i32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceDocument {
    #[serde(rename = "position", default, skip_serializing_if = "Option::is_none")]
    pub position: Option<SessionPosition>,
    #[serde(rename = "sourceId", default)]
    pub source_id: String,
    #[serde(rename = "id", default)]
    pub id: String,
    #[serde(rename = "role", default, skip_serializing_if = "String::is_empty")]
    pub role: String,
    #[serde(rename = "title", default)]
    pub title: String,
    #[serde(rename = "content", default)]
    pub content: String,
    #[serde(rename = "locator", default, skip_serializing_if = "String::is_empty")]
    pub locator: String,
    #[serde(rename = "eventAt", default, skip_serializing_if = "String::is_empty")]
    pub event_at: String,
    #[serde(
        rename = "supersedes",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub supersedes: Vec<String>,
    #[serde(rename = "syntheticOrigin", default, skip_serializing_if = "String::is_empty")]
    pub synthetic_origin: String,
    #[serde(rename = "version", default)]
    pub version: String,
    #[serde(rename = "generation", default)]
    pub generation: i32,
    #[serde(rename = "updatedAt", default)]
    pub updated_at: String,
    #[serde(rename = "records", default, deserialize_with = "null_as_default")]
    pub records: Vec<Reference>,
    #[serde(rename = "recordCount", default)]
    pub record_count: usize,
}

impl SourceDocument {
    pub fn needs_position(&self, p: Option<&SessionPosition>) -> crate::StoreResult<bool> {
        let Some(p) = p else {
            return Ok(false);
        };
        match &self.position {
            None => Ok(true),
            Some(existing) if existing == p => Ok(false),
            Some(_) => Err(crate::StoreError::SourceConflict),
        }
    }
}

#[derive(Clone, Default)]
pub struct WriteReceiptSpec {
    pub op_id: String,
    pub action: String,
    pub source_id: String,
    pub request_digest: String,
    pub build_response: Option<Arc<dyn Fn(&str, &str) -> String + Send + Sync>>,
    pub committed: WriteReceipt,
    pub replayed: bool,
}

impl std::fmt::Debug for WriteReceiptSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WriteReceiptSpec")
            .field("op_id", &self.op_id)
            .field("action", &self.action)
            .field("source_id", &self.source_id)
            .field("request_digest", &self.request_digest)
            .field("replayed", &self.replayed)
            .finish()
    }
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct PutSourceDocumentRequest {
    #[serde(rename = "position", default, skip_serializing_if = "Option::is_none")]
    pub position: Option<SessionPosition>,
    #[serde(rename = "sourceId", default)]
    pub source_id: String,
    #[serde(rename = "id", default)]
    pub id: String,
    #[serde(rename = "role", default, skip_serializing_if = "String::is_empty")]
    pub role: String,
    #[serde(rename = "title", default, skip_serializing_if = "String::is_empty")]
    pub title: String,
    #[serde(rename = "content", default)]
    pub content: String,
    #[serde(rename = "locator", default, skip_serializing_if = "String::is_empty")]
    pub locator: String,
    #[serde(rename = "eventAt", default, skip_serializing_if = "String::is_empty")]
    pub event_at: String,
    #[serde(
        rename = "supersedes",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub supersedes: Vec<String>,
    #[serde(rename = "ifVersion", default, skip_serializing_if = "String::is_empty")]
    pub if_version: String,
    #[serde(rename = "syntheticOrigin", default, skip_serializing_if = "String::is_empty")]
    pub synthetic_origin: String,
    #[serde(skip)]
    pub force_replace: bool,
    #[serde(skip)]
    pub receipt: Option<WriteReceiptSpec>,
    #[serde(skip)]
    pub build_response: Option<Arc<dyn Fn(&SourceDocument, &str, &str) -> String + Send + Sync>>,
}

impl std::fmt::Debug for PutSourceDocumentRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PutSourceDocumentRequest")
            .field("source_id", &self.source_id)
            .field("id", &self.id)
            .field("role", &self.role)
            .field("if_version", &self.if_version)
            .field("force_replace", &self.force_replace)
            .finish()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceDocumentList {
    #[serde(rename = "documents", default, deserialize_with = "null_as_default")]
    pub documents: Vec<SourceDocument>,
    #[serde(rename = "revision", default)]
    pub revision: String,
    #[serde(rename = "next", default, skip_serializing_if = "String::is_empty")]
    pub next: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamState {
    #[serde(rename = "sourceId", default)]
    pub source_id: String,
    #[serde(rename = "streamId", default)]
    pub stream_id: String,
    #[serde(rename = "committedBytes", default)]
    pub committed_bytes: i64,
    #[serde(rename = "prefixDigest", default)]
    pub prefix_digest: String,
    #[serde(rename = "nextSeq", default)]
    pub next_seq: i64,
    #[serde(rename = "latestVersion", default, skip_serializing_if = "String::is_empty")]
    pub latest_version: String,
    #[serde(rename = "updatedAt", default, skip_serializing_if = "String::is_empty")]
    pub updated_at: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriteReceipt {
    #[serde(rename = "receiptId", default)]
    pub receipt_id: String,
    #[serde(rename = "opId", default)]
    pub op_id: String,
    #[serde(rename = "action", default)]
    pub action: String,
    #[serde(rename = "sourceId", default)]
    pub source_id: String,
    #[serde(rename = "requestDigest", default)]
    pub request_digest: String,
    #[serde(rename = "revision", default)]
    pub revision: String,
    #[serde(rename = "responseJson", default)]
    pub response_json: String,
    #[serde(rename = "createdAt", default)]
    pub created_at: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SourceManifest {
    #[serde(rename = "source", default)]
    pub source: Source,
    #[serde(rename = "revision", default)]
    pub revision: String,
    #[serde(rename = "documents", default, deserialize_with = "null_as_default")]
    pub documents: Vec<SourceDocument>,
    #[serde(rename = "streams", default, deserialize_with = "null_as_default")]
    pub streams: Vec<StreamState>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppendStreamRequest {
    #[serde(rename = "sourceId", default)]
    pub source_id: String,
    #[serde(rename = "streamId", default)]
    pub stream_id: String,
    #[serde(rename = "format", default, skip_serializing_if = "String::is_empty")]
    pub format: String,
    #[serde(rename = "expectedBytes", default)]
    pub expected_bytes: i64,
    #[serde(rename = "expectedPrefixDigest", default, skip_serializing_if = "String::is_empty")]
    pub expected_prefix_digest: String,
    #[serde(rename = "opId", default, skip_serializing_if = "String::is_empty")]
    pub op_id: String,
    #[serde(rename = "requestDigest", default, skip_serializing_if = "String::is_empty")]
    pub request_digest: String,
    #[serde(rename = "title", default, skip_serializing_if = "String::is_empty")]
    pub title: String,
    #[serde(rename = "locator", default, skip_serializing_if = "String::is_empty")]
    pub locator: String,
    #[serde(rename = "eventAt", default, skip_serializing_if = "String::is_empty")]
    pub event_at: String,
    #[serde(rename = "data", default)]
    pub data: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AppendStreamResult {
    #[serde(rename = "source", default)]
    pub source: Source,
    #[serde(rename = "document", default)]
    pub document: SourceDocument,
    #[serde(rename = "stream", default)]
    pub stream: StreamState,
    #[serde(rename = "receiptId", default, skip_serializing_if = "String::is_empty")]
    pub receipt_id: String,
    #[serde(rename = "opId", default, skip_serializing_if = "String::is_empty")]
    pub op_id: String,
    #[serde(rename = "replayed", default, skip_serializing_if = "is_false")]
    pub replayed: bool,
    #[serde(rename = "revision", default)]
    pub revision: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncDocumentDelete {
    #[serde(rename = "id", default)]
    pub id: String,
    #[serde(rename = "ifVersion", default, skip_serializing_if = "String::is_empty")]
    pub if_version: String,
}

pub type SyncSourceResponseFn =
    Arc<dyn Fn(&SyncSourceResult, &str, &str) -> String + Send + Sync>;

#[derive(Clone, Default)]
pub struct ExtraSyncReceipt {
    pub receipt: WriteReceiptSpec,
    pub build_response: Option<SyncSourceResponseFn>,
}

impl std::fmt::Debug for ExtraSyncReceipt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExtraSyncReceipt")
            .field("receipt", &self.receipt)
            .finish()
    }
}

pub type InstantOpResultBuilder =
    Box<dyn FnOnce(&OperationStatus) -> crate::StoreResult<String> + Send>;

pub struct InstantOperationRequest {
    pub op: OperationStatus,
    pub enforce_target_lock: bool,
    pub result_version: String,
    pub settled_watermarks: Option<BTreeMap<String, String>>,
    pub build_result: InstantOpResultBuilder,
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct SyncSourceRequest {
    #[serde(rename = "sourceId", default)]
    pub source_id: String,
    #[serde(
        rename = "upserts",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub upserts: Vec<PutSourceDocumentRequest>,
    #[serde(
        rename = "deletes",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub deletes: Vec<SyncDocumentDelete>,
    #[serde(skip)]
    pub auto_create_source: Option<SourceSpec>,
    #[serde(skip)]
    pub receipt: Option<WriteReceiptSpec>,
    #[serde(skip)]
    pub build_response: Option<Arc<dyn Fn(&SyncSourceResult, &str, &str) -> String + Send + Sync>>,
}

impl std::fmt::Debug for SyncSourceRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SyncSourceRequest")
            .field("source_id", &self.source_id)
            .field("upserts", &self.upserts.len())
            .field("deletes", &self.deletes.len())
            .finish()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SyncSourceResult {
    #[serde(rename = "source", default)]
    pub source: Source,
    #[serde(rename = "upserted", default, deserialize_with = "null_as_default")]
    pub upserted: Vec<SourceDocument>,
    #[serde(rename = "deleted", default, deserialize_with = "null_as_default")]
    pub deleted: Vec<String>,
    #[serde(skip)]
    pub revision: String,
    #[serde(skip)]
    pub total_bytes: i64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceAttachment {
    #[serde(rename = "attachmentId", default)]
    pub attachment_id: String,
    #[serde(rename = "targetSourceId", default)]
    pub target_source_id: String,
    #[serde(rename = "originSourceId", default, skip_serializing_if = "String::is_empty")]
    pub origin_source_id: String,
    #[serde(rename = "chunkId", default, skip_serializing_if = "String::is_empty")]
    pub chunk_id: String,
    #[serde(rename = "recordId", default, skip_serializing_if = "String::is_empty")]
    pub record_id: String,
    #[serde(rename = "recordVersion", default, skip_serializing_if = "is_zero_i64")]
    pub record_version: i64,
    #[serde(rename = "recordHash", default, skip_serializing_if = "String::is_empty")]
    pub record_hash: String,
    #[serde(rename = "mandatory", default)]
    pub mandatory: bool,
    #[serde(rename = "supersedesId", default, skip_serializing_if = "String::is_empty")]
    pub supersedes_id: String,
    #[serde(rename = "revokedAt", default, skip_serializing_if = "String::is_empty")]
    pub revoked_at: String,
    #[serde(rename = "createdAt", default)]
    pub created_at: String,
    #[serde(rename = "title", default, skip_serializing_if = "String::is_empty")]
    pub title: String,
    #[serde(rename = "content", default, skip_serializing_if = "String::is_empty")]
    pub content: String,
    #[serde(rename = "isRevocation", default, skip_serializing_if = "is_false")]
    pub is_revocation: bool,
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct AttachRecordsRequest {
    #[serde(rename = "targetSourceId", default)]
    pub target_source_id: String,
    #[serde(rename = "originSourceId", default, skip_serializing_if = "String::is_empty")]
    pub origin_source_id: String,
    #[serde(
        rename = "recordIds",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub record_ids: Vec<String>,
    #[serde(rename = "attachmentId", default, skip_serializing_if = "String::is_empty")]
    pub attachment_id: String,
    #[serde(rename = "mandatory", default)]
    pub mandatory: bool,
    #[serde(rename = "supersedesId", default, skip_serializing_if = "String::is_empty")]
    pub supersedes_id: String,
    #[serde(rename = "revokeAttachmentId", default, skip_serializing_if = "String::is_empty")]
    pub revoke_attachment_id: String,
    #[serde(skip)]
    pub receipt: Option<WriteReceiptSpec>,
    #[serde(skip)]
    pub build_response:
        Option<Arc<dyn Fn(&[SourceAttachment], &str, &str) -> String + Send + Sync>>,
}

impl std::fmt::Debug for AttachRecordsRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AttachRecordsRequest")
            .field("target_source_id", &self.target_source_id)
            .field("record_ids", &self.record_ids)
            .field("revoke_attachment_id", &self.revoke_attachment_id)
            .finish()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationMessage {
    #[serde(rename = "role", default)]
    pub role: String,
    #[serde(rename = "content", default)]
    pub content: String,
    #[serde(rename = "at", default, skip_serializing_if = "Option::is_none")]
    pub at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationRequest {
    #[serde(rename = "id", default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    #[serde(rename = "messages", default, deserialize_with = "null_as_default")]
    pub messages: Vec<ConversationMessage>,
    #[serde(rename = "sessionId", default)]
    pub session_id: String,
    #[serde(rename = "source", default, skip_serializing_if = "String::is_empty")]
    pub source: String,
    #[serde(rename = "scope", default, skip_serializing_if = "String::is_empty")]
    pub scope: String,
    #[serde(rename = "workspaceId", default, skip_serializing_if = "Option::is_none")]
    pub workspace_id: Option<String>,
    #[serde(skip)]
    pub request_digest: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChunkLineOwner {
    pub(crate) role: String,
    pub(crate) offset: usize,
}

impl ChunkLineOwner {
    pub fn role(&self) -> &str {
        &self.role
    }

    pub fn offset(&self) -> usize {
        self.offset
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Link {
    #[serde(rename = "id", default)]
    pub id: String,
    #[serde(rename = "version", default)]
    pub version: i64,
    #[serde(rename = "type", default)]
    pub link_type: String,
    #[serde(rename = "weight", default)]
    pub weight: f64,
    #[serde(skip)]
    pub authoritative: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DerivedMetadata {
    #[serde(rename = "version", default)]
    pub version: i64,
    #[serde(
        rename = "entities",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub entities: Vec<String>,
    #[serde(
        rename = "aliases",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub aliases: Vec<String>,
    #[serde(
        rename = "links",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub links: Vec<Link>,
    #[serde(rename = "eventAt", default, skip_serializing_if = "String::is_empty")]
    pub event_at: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IndexPolicy {
    #[serde(rename = "version", default, skip_serializing_if = "is_zero_i32")]
    pub version: i32,
    #[serde(rename = "lexical", default, skip_serializing_if = "is_false")]
    pub lexical: bool,
    #[serde(rename = "entities", default, skip_serializing_if = "is_false")]
    pub entities: bool,
    #[serde(rename = "relations", default, skip_serializing_if = "is_false")]
    pub relations: bool,
    #[serde(rename = "temporal", default, skip_serializing_if = "is_false")]
    pub temporal: bool,
    #[serde(rename = "supersedes", default, skip_serializing_if = "is_false")]
    pub supersedes: bool,
    #[serde(rename = "recency", default, skip_serializing_if = "is_false")]
    pub recency: bool,
    #[serde(rename = "traversal", default, skip_serializing_if = "is_false")]
    pub traversal: bool,
}

impl IndexPolicy {
    pub fn enabled(&self) -> bool {
        self.lexical
            || self.entities
            || self.relations
            || self.temporal
            || self.supersedes
            || self.recency
            || self.traversal
    }

    pub fn validate(&self) -> crate::StoreResult<()> {
        if (self.version != 0 && self.version != 1) || (self.enabled() && self.version != 1) {
            return Err(crate::StoreError::other("index policy requires version 1"));
        }
        Ok(())
    }

    pub fn identity(&self) -> String {
        let raw = serde_json::to_vec(self).unwrap_or_else(|_| b"{}".to_vec());
        format!(
            "records-index/v1/{}",
            horizon_safety::sha256_hex_bytes(&raw)
        )
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexResult {
    #[serde(rename = "policy", default)]
    pub policy: String,
    #[serde(rename = "revision", default)]
    pub revision: String,
    #[serde(rename = "routes", default, deserialize_with = "null_as_default")]
    pub routes: BTreeMap<String, usize>,
    #[serde(rename = "indexed", default)]
    pub indexed: usize,
    #[serde(rename = "truncated", default)]
    pub truncated: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Nearby {
    #[serde(rename = "ID", alias = "id", default)]
    pub id: String,
    #[serde(rename = "Offset", alias = "offset", default)]
    pub offset: i32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddingConfig {
    #[serde(rename = "url", default)]
    pub url: String,
    #[serde(rename = "model", default)]
    pub model: String,
    #[serde(rename = "queryPrefix", default, skip_serializing_if = "String::is_empty")]
    pub query_prefix: String,
    #[serde(rename = "documentPrefix", default, skip_serializing_if = "String::is_empty")]
    pub document_prefix: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbedRequest {
    #[serde(rename = "revision", default, skip_serializing_if = "String::is_empty")]
    pub revision: String,
    #[serde(rename = "embedding", default)]
    pub embedding: EmbeddingConfig,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EmbedStatus {
    #[serde(rename = "total", default)]
    pub total: usize,
    #[serde(rename = "embedded", default)]
    pub embedded: usize,
    #[serde(rename = "coverage", default)]
    pub coverage: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct QueryRequest {
    #[serde(rename = "revision", default)]
    pub revision: String,
    #[serde(rename = "input", default, deserialize_with = "null_as_default")]
    pub input: JsonMap<String, JsonValue>,
    #[serde(rename = "scope", default)]
    pub scope: Scope,
    #[serde(rename = "embedding", default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<EmbeddingConfig>,
    #[serde(rename = "index", default, skip_serializing_if = "Option::is_none")]
    pub index: Option<IndexPolicy>,
    #[serde(
        rename = "candidateLimit",
        default,
        skip_serializing_if = "is_zero_usize",
        deserialize_with = "deserialize_signed_usize_sentinel"
    )]
    pub candidate_limit: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryResult {
    #[serde(rename = "ids", default, deserialize_with = "null_as_default")]
    pub ids: Vec<String>,
    #[serde(rename = "expansion", default, skip_serializing_if = "Option::is_none")]
    pub expansion: Option<Vec<String>>,
    #[serde(rename = "index", default, skip_serializing_if = "Option::is_none")]
    pub index: Option<IndexResult>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexItem {
    #[serde(rename = "id", default)]
    pub id: String,
    #[serde(rename = "kind", default)]
    pub kind: String,
    #[serde(rename = "title", default)]
    pub title: String,
    #[serde(rename = "text", default)]
    pub text: String,
    #[serde(rename = "date", default)]
    pub date: String,
    #[serde(rename = "records", default, deserialize_with = "null_as_default")]
    pub records: Vec<Reference>,
    #[serde(skip)]
    pub source_records: Vec<Reference>,
    #[serde(skip)]
    pub items: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MessageSpan {
    #[serde(flatten)]
    pub position: SessionPosition,
    #[serde(rename = "message", default)]
    pub message: String,
    #[serde(rename = "sha256", default)]
    pub sha256: String,
    #[serde(rename = "role", default)]
    pub role: String,
    #[serde(rename = "start", default)]
    pub start: usize,
    #[serde(rename = "end", default)]
    pub end: usize,
    #[serde(rename = "part", default)]
    pub part: usize,
    #[serde(rename = "parts", default)]
    pub parts: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingRecord {
    #[serde(rename = "span", default, skip_serializing_if = "Option::is_none")]
    pub span: Option<MessageSpan>,
    #[serde(rename = "batchStart", default, skip_serializing_if = "is_false")]
    pub batch_start: bool,
    #[serde(rename = "id", default)]
    pub id: String,
    #[serde(rename = "header", default)]
    pub header: String,
    #[serde(rename = "text", default)]
    pub text: String,
    #[serde(rename = "eventAt", default, skip_serializing_if = "String::is_empty")]
    pub event_at: String,
    #[serde(rename = "explicitEventAt", default, skip_serializing_if = "is_false")]
    pub explicit_event_at: bool,
    #[serde(rename = "version", default, skip_serializing_if = "is_zero_i64")]
    pub version: i64,
    #[serde(rename = "sourceId", default, skip_serializing_if = "String::is_empty")]
    pub source_id: String,
    #[serde(rename = "checkpoint", default, skip_serializing_if = "is_zero_i32")]
    pub checkpoint: i32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Thread {
    #[serde(rename = "originRecord", default, skip_serializing_if = "String::is_empty")]
    pub origin_record: String,
    #[serde(rename = "id", default)]
    pub id: String,
    #[serde(rename = "title", default)]
    pub title: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Event {
    #[serde(rename = "eventId", default, skip_serializing_if = "String::is_empty")]
    pub event_id: String,
    #[serde(rename = "thread", default)]
    pub thread: String,
    #[serde(rename = "date", default)]
    pub date: String,
    #[serde(rename = "text", default)]
    pub text: String,
    #[serde(rename = "records", default, deserialize_with = "null_as_default")]
    pub records: Vec<String>,
    #[serde(
        rename = "entities",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub entities: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactValue {
    #[serde(rename = "factId", default, skip_serializing_if = "String::is_empty")]
    pub fact_id: String,
    #[serde(rename = "value", default)]
    pub value: String,
    #[serde(rename = "date", default)]
    pub date: String,
    #[serde(rename = "records", default, deserialize_with = "null_as_default")]
    pub records: Vec<String>,
    #[serde(rename = "conflict", default)]
    pub conflict: bool,
    #[serde(rename = "withdrawn", default, skip_serializing_if = "Option::is_none")]
    pub withdrawn: Option<bool>,
    #[serde(
        rename = "entities",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub entities: Vec<String>,
    #[serde(rename = "thread", default, skip_serializing_if = "String::is_empty")]
    pub thread: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Directive {
    #[serde(rename = "text", default)]
    pub text: String,
    #[serde(rename = "date", default)]
    pub date: String,
    #[serde(rename = "records", default, deserialize_with = "null_as_default")]
    pub records: Vec<String>,
    #[serde(rename = "thread", default, skip_serializing_if = "String::is_empty")]
    pub thread: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimelineMemory {
    #[serde(rename = "threadSequence", default, skip_serializing_if = "is_zero_usize")]
    pub thread_sequence: usize,
    #[serde(rename = "threads", default, deserialize_with = "null_as_default")]
    pub threads: Vec<Thread>,
    #[serde(rename = "events", default, deserialize_with = "null_as_default")]
    pub events: Vec<Event>,
    #[serde(rename = "facts", default, deserialize_with = "null_as_default")]
    pub facts: BTreeMap<String, Vec<FactValue>>,
    #[serde(rename = "factOrder", default, deserialize_with = "null_as_default")]
    pub fact_order: Vec<String>,
    #[serde(rename = "directives", default, deserialize_with = "null_as_default")]
    pub directives: Vec<Directive>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceProgress {
    #[serde(rename = "extractionKey", default, skip_serializing_if = "String::is_empty")]
    pub extraction_key: String,
    #[serde(rename = "readStatus", default, skip_serializing_if = "String::is_empty")]
    pub read_status: String,
    #[serde(rename = "batchStart", default, skip_serializing_if = "is_false")]
    pub batch_start: bool,
    #[serde(rename = "version", default)]
    pub version: i64,
    #[serde(rename = "checkpoint", default)]
    pub checkpoint: i32,
    #[serde(rename = "eventAt", default, skip_serializing_if = "String::is_empty")]
    pub event_at: String,
    #[serde(rename = "sourceId", default, skip_serializing_if = "String::is_empty")]
    pub source_id: String,
    #[serde(rename = "failed", default, skip_serializing_if = "is_false")]
    pub failed: bool,
}

impl SourceProgress {
    pub fn settled(&self, version: i64, checkpoint: i32) -> bool {
        self.version == version && (!self.failed || self.checkpoint >= checkpoint)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceTimeRange {
    #[serde(rename = "minEventAt", default, skip_serializing_if = "String::is_empty")]
    pub min_event_at: String,
    #[serde(rename = "maxEventAt", default, skip_serializing_if = "String::is_empty")]
    pub max_event_at: String,
    #[serde(rename = "compactions", default, skip_serializing_if = "is_zero_usize")]
    pub compactions: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TimelineState {
    #[serde(rename = "format", default)]
    pub format: String,
    #[serde(rename = "mode", default, skip_serializing_if = "String::is_empty")]
    pub mode: String,
    #[serde(rename = "watermark", default)]
    pub watermark: i64,
    #[serde(rename = "pending", default, deserialize_with = "null_as_default")]
    pub pending: Vec<PendingRecord>,
    #[serde(
        rename = "sourceProcessed",
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub source_processed: BTreeMap<String, SourceProgress>,
    #[serde(
        rename = "sourceRanges",
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub source_ranges: BTreeMap<String, SourceTimeRange>,
    #[serde(skip)]
    pub source_checkpoints: BTreeMap<String, i32>,
    #[serde(skip)]
    pub source_dirty: bool,
    #[serde(rename = "memory", default)]
    pub memory: TimelineMemory,
    #[serde(rename = "usage", default)]
    pub usage: Usage,
    #[serde(rename = "calls", default)]
    pub calls: usize,
    #[serde(rename = "batches", default)]
    pub batches: usize,
    #[serde(rename = "failed", default)]
    pub failed: usize,
    #[serde(rename = "modelErrors", default, skip_serializing_if = "is_zero_usize")]
    pub model_errors: usize,
    #[serde(rename = "firstModelError", default, skip_serializing_if = "is_zero_i64")]
    pub first_model_error: i64,
    #[serde(rename = "linkErrors", default, skip_serializing_if = "is_zero_usize")]
    pub link_errors: usize,
    #[serde(rename = "firstLinkError", default, skip_serializing_if = "is_zero_i64")]
    pub first_link_error: i64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnresolvedLinkBackfill {
    #[serde(rename = "scopeKey", default)]
    pub scope_key: String,
    #[serde(rename = "extractionKey", default)]
    pub extraction_key: String,
    #[serde(rename = "backfillId", default, skip_serializing_if = "String::is_empty")]
    pub backfill_id: String,
    #[serde(rename = "scopeJson", default, skip_serializing_if = "String::is_empty")]
    pub scope_json: String,
    #[serde(rename = "status", default)]
    pub status: String,
    #[serde(rename = "createdAt", default)]
    pub created_at: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DurableExtraction {
    #[serde(skip)]
    pub span_ids: Vec<String>,
    #[serde(rename = "cacheKey", default)]
    pub cache_key: String,
    #[serde(rename = "sourceId", default, skip_serializing_if = "String::is_empty")]
    pub source_id: String,
    #[serde(rename = "modelSig", default, skip_serializing_if = "String::is_empty")]
    pub model_sig: String,
    #[serde(rename = "recordsJson", default)]
    pub records_json: String,
    #[serde(rename = "payloadJson", default)]
    pub payload_json: String,
    #[serde(rename = "createdAt", default)]
    pub created_at: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinkBackfillRecord {
    #[serde(rename = "backfillId", default)]
    pub backfill_id: String,
    #[serde(rename = "scopeKey", default)]
    pub scope_key: String,
    #[serde(rename = "scopeJson", default, skip_serializing_if = "String::is_empty")]
    pub scope_json: String,
    #[serde(rename = "sourceId", default, skip_serializing_if = "String::is_empty")]
    pub source_id: String,
    #[serde(rename = "extractionKey", default)]
    pub extraction_key: String,
    #[serde(rename = "recordsJson", default)]
    pub records_json: String,
    #[serde(rename = "batchMemoryJson", default)]
    pub batch_memory_json: String,
    #[serde(rename = "status", default)]
    pub status: String,
    #[serde(rename = "reason", default, skip_serializing_if = "String::is_empty")]
    pub reason: String,
    #[serde(rename = "createdAt", default)]
    pub created_at: String,
    #[serde(rename = "verifiedAt", default, skip_serializing_if = "String::is_empty")]
    pub verified_at: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsolidatedArtifacts {
    #[serde(
        rename = "recordIds",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub record_ids: Vec<String>,
    #[serde(
        rename = "locators",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub locators: Vec<String>,
    #[serde(
        rename = "locatorHashes",
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub locator_hashes: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DependencyMember {
    #[serde(rename = "sourceId", default)]
    pub source_id: String,
    #[serde(rename = "sourceVersion", default, skip_serializing_if = "String::is_empty")]
    pub source_version: String,
    #[serde(rename = "kind", default, skip_serializing_if = "String::is_empty")]
    pub kind: String,
    #[serde(rename = "mode", default, skip_serializing_if = "String::is_empty")]
    pub mode: String,
    #[serde(rename = "pinnedVersion", default, skip_serializing_if = "String::is_empty")]
    pub pinned_version: String,
    #[serde(rename = "viewId", default, skip_serializing_if = "String::is_empty")]
    pub view_id: String,
    #[serde(rename = "resultVersion", default, skip_serializing_if = "String::is_empty")]
    pub result_version: String,
    #[serde(rename = "maxRecordVersion", default, skip_serializing_if = "is_zero_i64")]
    pub max_record_version: i64,
    #[serde(rename = "activeRecords", default, skip_serializing_if = "is_zero_usize")]
    pub active_records: usize,
    #[serde(rename = "sliceDigest", default, skip_serializing_if = "String::is_empty")]
    pub slice_digest: String,
    #[serde(rename = "consolidationSig", default, skip_serializing_if = "String::is_empty")]
    pub consolidation_sig: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DependencyManifest {
    #[serde(rename = "rawRevision", default)]
    pub raw_revision: String,
    #[serde(rename = "indexRevision", default, skip_serializing_if = "String::is_empty")]
    pub index_revision: String,
    #[serde(rename = "materialVersion", default)]
    pub material_version: String,
    #[serde(
        rename = "members",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub members: Vec<DependencyMember>,
    #[serde(rename = "attachmentWatermark", default, skip_serializing_if = "is_zero_i64")]
    pub attachment_watermark: i64,
    #[serde(
        rename = "coveredDeltaIds",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub covered_delta_ids: Vec<String>,
    #[serde(rename = "consolidationSig", default, skip_serializing_if = "String::is_empty")]
    pub consolidation_sig: String,
    #[serde(rename = "buildSignature", default, skip_serializing_if = "String::is_empty")]
    pub build_signature: String,
    #[serde(
        rename = "deliveryPolicyVersion",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub delivery_policy_version: String,
    #[serde(rename = "builtMask", default)]
    pub built_mask: bool,
    #[serde(rename = "taskDigest", default, skip_serializing_if = "String::is_empty")]
    pub task_digest: String,
    #[serde(rename = "maxItems", default, skip_serializing_if = "is_zero_usize")]
    pub max_items: usize,
    #[serde(rename = "maxCharacters", default, skip_serializing_if = "is_zero_usize")]
    pub max_characters: usize,
    #[serde(rename = "maxCandidates", default, skip_serializing_if = "is_zero_usize")]
    pub max_candidates: usize,
    #[serde(rename = "preset", default, skip_serializing_if = "String::is_empty")]
    pub preset: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewVersionRecord {
    #[serde(rename = "viewId", default)]
    pub view_id: String,
    #[serde(rename = "scope", default)]
    pub scope_key: String,
    #[serde(rename = "generation", default)]
    pub generation: i64,
    #[serde(rename = "resultVersion", default)]
    pub result_version: String,
    #[serde(rename = "rawRevision", default, skip_serializing_if = "String::is_empty")]
    pub raw_revision: String,
    #[serde(rename = "specVersion", default)]
    pub spec_version: i64,
    #[serde(rename = "specJson", default, skip_serializing_if = "String::is_empty")]
    pub spec_json: String,
    #[serde(skip)]
    pub snapshot_json: String,
    #[serde(skip)]
    pub dependency_manifest: String,
    #[serde(rename = "retained", default)]
    pub retained: bool,
    #[serde(rename = "publishedOpId", default, skip_serializing_if = "String::is_empty")]
    pub published_op_id: String,
    #[serde(rename = "createdAt", default)]
    pub created_at: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedactedResultEnvelope {
    #[serde(rename = "_redacted", default)]
    pub redacted: bool,
    #[serde(rename = "reason", default)]
    pub reason: String,
    #[serde(rename = "opId", default, skip_serializing_if = "String::is_empty")]
    pub op_id: String,
    #[serde(rename = "resultVersion", default, skip_serializing_if = "String::is_empty")]
    pub result_version: String,
    #[serde(
        rename = "sourceIds",
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub source_ids: Vec<String>,
    #[serde(rename = "redactedAt", default)]
    pub redacted_at: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OperationStep {
    #[serde(rename = "index", default)]
    pub index: usize,
    #[serde(rename = "kind", default)]
    pub kind: String,
    #[serde(rename = "providerKind", default, skip_serializing_if = "String::is_empty")]
    pub provider_kind: String,
    #[serde(rename = "callType", default, skip_serializing_if = "String::is_empty")]
    pub call_type: String,
    #[serde(rename = "state", default)]
    pub state: String,
    #[serde(rename = "reservedCost", default)]
    pub reserved_cost: f64,
    #[serde(rename = "settledCost", default)]
    pub settled_cost: f64,
    #[serde(rename = "currency", default)]
    pub currency: String,
    #[serde(skip)]
    pub budget_hold_id: String,
    #[serde(skip)]
    pub watermark: String,
    #[serde(skip)]
    pub updated_at: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperationSummary {
    #[serde(rename = "opId", default)]
    pub op_id: String,
    #[serde(rename = "state", default)]
    pub state: String,
    #[serde(rename = "resultVersion", default, skip_serializing_if = "String::is_empty")]
    pub result_version: String,
    #[serde(
        rename = "settledWatermarks",
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub settled_watermarks: BTreeMap<String, String>,
    #[serde(rename = "error", default, skip_serializing_if = "String::is_empty")]
    pub error: String,
    #[serde(rename = "updatedAt", default)]
    pub updated_at: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OperationStatus {
    #[serde(rename = "opId", default)]
    pub op_id: String,
    #[serde(rename = "targetKind", default)]
    pub target_kind: String,
    #[serde(rename = "targetId", default)]
    pub target_id: String,
    #[serde(rename = "requestDigest", default)]
    pub request_digest: String,
    #[serde(rename = "state", default)]
    pub state: String,
    #[serde(rename = "resultVersion", default, skip_serializing_if = "String::is_empty")]
    pub result_version: String,
    #[serde(rename = "writeReceiptId", default, skip_serializing_if = "String::is_empty")]
    pub write_receipt_id: String,
    #[serde(
        rename = "settledWatermarks",
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub settled_watermarks: BTreeMap<String, String>,
    #[serde(rename = "steps", default, deserialize_with = "null_as_default")]
    pub steps: Vec<OperationStep>,
    #[serde(rename = "error", default, skip_serializing_if = "String::is_empty")]
    pub error: String,
    #[serde(skip)]
    pub created_at: String,
    #[serde(rename = "updatedAt", default)]
    pub updated_at: String,
    #[serde(skip)]
    pub result_json: String,
    #[serde(skip)]
    pub raw_request_digest: String,
}

impl OperationStatus {
    pub fn raw_request_digest(&self) -> &str {
        if !self.raw_request_digest.is_empty() {
            &self.raw_request_digest
        } else {
            &self.request_digest
        }
    }

    pub fn summary(&self) -> Option<OperationSummary> {
        if self.op_id.is_empty() {
            return None;
        }
        Some(OperationSummary {
            op_id: self.op_id.clone(),
            state: self.state.clone(),
            result_version: self.result_version.clone(),
            settled_watermarks: self.settled_watermarks.clone(),
            error: self.error.clone(),
            updated_at: self.updated_at.clone(),
        })
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TenantStorageSummary {
    #[serde(rename = "dir", default)]
    pub dir: String,
    #[serde(rename = "layout", default)]
    pub layout: String,
    #[serde(rename = "schemaVersion", default, skip_serializing_if = "is_zero_i32")]
    pub schema_version: i32,
    #[serde(rename = "overlayFile", default, skip_serializing_if = "String::is_empty")]
    pub overlay_file: String,
    #[serde(rename = "revision", default)]
    pub revision: String,
    #[serde(rename = "recordVersions", default)]
    pub record_versions: usize,
    #[serde(rename = "replacedRecords", default)]
    pub replaced_records: usize,
    #[serde(rename = "lexicalDocuments", default)]
    pub lexical_documents: usize,
    #[serde(rename = "derivedMetadata", default)]
    pub derived_metadata: usize,
    #[serde(rename = "embeddings", default)]
    pub embeddings: usize,
    #[serde(rename = "overlays", default)]
    pub overlays: usize,
    #[serde(rename = "timelines", default)]
    pub timelines: usize,
    #[serde(rename = "timelineWatermark", default)]
    pub timeline_watermark: i64,
    #[serde(rename = "views", default)]
    pub views: usize,
    #[serde(rename = "unbuiltViews", default, skip_serializing_if = "is_zero_usize")]
    pub unbuilt_views: usize,
    #[serde(rename = "operations", default)]
    pub operations: usize,
    #[serde(rename = "operationSteps", default)]
    pub operation_steps: usize,
    #[serde(rename = "sourceStreams", default, skip_serializing_if = "is_zero_usize")]
    pub source_streams: usize,
    #[serde(rename = "writeReceipts", default, skip_serializing_if = "is_zero_usize")]
    pub write_receipts: usize,
    #[serde(rename = "sourceAttachments", default, skip_serializing_if = "is_zero_usize")]
    pub source_attachments: usize,
    #[serde(rename = "viewVersions", default, skip_serializing_if = "is_zero_usize")]
    pub view_versions: usize,
    #[serde(rename = "alreadyInTarget", default, skip_serializing_if = "is_false")]
    pub already_in_target: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageReport {
    #[serde(rename = "status", default)]
    pub status: String,
    #[serde(rename = "action", default)]
    pub action: String,
    #[serde(rename = "dataDir", default)]
    pub data_dir: String,
    #[serde(rename = "tenants", default, deserialize_with = "null_as_default")]
    pub tenants: Vec<TenantStorageSummary>,
    #[serde(rename = "modelCalls", default)]
    pub model_calls: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordLine {
    #[serde(rename = "role", default)]
    pub role: String,
    #[serde(rename = "continued", default, skip_serializing_if = "is_false")]
    pub continued: bool,
    #[serde(rename = "text", default)]
    pub text: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredRecord {
    #[serde(rename = "ID", alias = "id", default)]
    pub id: String,
    #[serde(rename = "Date", alias = "date", default)]
    pub date: String,
    #[serde(rename = "Session", alias = "session", default)]
    pub session: String,
    #[serde(rename = "Text", alias = "text", default)]
    pub text: String,
    #[serde(
        rename = "Lines",
        alias = "lines",
        default,
        deserialize_with = "null_as_default"
    )]
    pub lines: Vec<RecordLine>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EntityMode {
    #[serde(rename = "merge")]
    Merge,
    #[serde(rename = "provided")]
    Provided,
    #[serde(rename = "auto")]
    Auto,
}

impl EntityMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Merge => "merge",
            Self::Provided => "provided",
            Self::Auto => "auto",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "merge" => Some(Self::Merge),
            "provided" => Some(Self::Provided),
            "auto" => Some(Self::Auto),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Intent {
    #[serde(rename = "WHY")]
    Why,
    #[serde(rename = "WHEN")]
    When,
    #[serde(rename = "ENTITY")]
    Entity,
    #[serde(rename = "GENERAL")]
    General,
}

impl Intent {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Why => "WHY",
            Self::When => "WHEN",
            Self::Entity => "ENTITY",
            Self::General => "GENERAL",
        }
    }
}

impl std::fmt::Display for Intent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

pub type EmbedHookFn = Arc<
    dyn Fn(
            usize,
            &str,
            &mut dyn FnMut() -> crate::StoreResult<()>,
        ) -> crate::StoreResult<()>
        + Send
        + Sync,
>;
