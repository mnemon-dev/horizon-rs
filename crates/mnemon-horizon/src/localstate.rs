use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use chrono::{SecondsFormat, Utc};
use horizon_workspace::private_files::clean_lexical;
use horizon_workspace::tokens::random_bytes;
use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Value as JsonValue};
use sha2::{Digest, Sha256};

pub const OPS_JOURNAL_FILE_NAME: &str = "ops-journal.jsonl";
pub const SYNC_ANCHORS_FILE_NAME: &str = "sync-anchors.json";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LocalJournalEntry {
    #[serde(rename = "opId")]
    pub op_id: String,
    #[serde(rename = "serverUrl")]
    pub server_url: String,
    #[serde(rename = "userId", skip_serializing_if = "String::is_empty", default)]
    pub user_id: String,
    pub action: String,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pub target: String,
    #[serde(rename = "requestDigest")]
    pub request_digest: String,
    #[serde(rename = "createdAt")]
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalSyncAnchor {
    #[serde(rename = "serverUrl")]
    pub server_url: String,
    #[serde(rename = "userId", skip_serializing_if = "String::is_empty", default)]
    pub user_id: String,
    #[serde(rename = "sourceId")]
    pub source_id: String,
    #[serde(rename = "sourceVersion", skip_serializing_if = "String::is_empty", default)]
    pub source_version: String,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pub revision: String,
    #[serde(skip_serializing_if = "BTreeMap::is_empty", default)]
    pub records: BTreeMap<String, String>,
    #[serde(rename = "updatedAt")]
    pub updated_at: String,
}

pub fn resolve_state_dir(explicit: &str) -> Result<PathBuf, String> {
    let trimmed = explicit.trim();
    if !trimmed.is_empty() {
        return Ok(clean_lexical(Path::new(trimmed)));
    }
    if let Ok(env_val) = std::env::var("MNEMON_HORIZON_STATE_DIR") {
        let env_trimmed = env_val.trim();
        if !env_trimmed.is_empty() {
            return Ok(clean_lexical(Path::new(env_trimmed)));
        }
    }
    let home = user_home_dir()
        .ok_or_else(|| "resolve home directory for horizon state: HOME is not set".to_string())?;
    Ok(home.join(".local").join("state").join("mnemon").join("horizon"))
}

pub fn user_home_dir() -> Option<PathBuf> {
    std::env::var("HOME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("USERPROFILE")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
        })
}

pub fn new_client_op_id(prefix: &str) -> String {
    let b = random_bytes::<12>();
    let pfx = if prefix.is_empty() { "cli" } else { prefix };
    format!("op_{pfx}_{}", hex::encode(b))
}

pub fn route_operation_meta(route: &str, payload: &JsonMap<String, JsonValue>) -> (&'static str, String, bool) {
    let str_field = |key: &str| -> String {
        payload
            .get(key)
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .unwrap_or_default()
    };
    let slice_target = |key: &str| -> String {
        let Some(arr) = payload.get(key).and_then(|v| v.as_array()) else {
            return String::new();
        };
        let parts: Vec<&str> = arr
            .iter()
            .filter_map(|x| x.as_str())
            .filter(|s| !s.is_empty())
            .collect();
        parts.join(",")
    };

    match route {
        "/v1/write" => {
            let mut t = str_field("sourceId");
            if t.is_empty() {
                t = "lite-default".to_string();
            }
            ("write", t, true)
        }
        "/v1/consolidate" => ("consolidate", str_field("sourceId"), true),
        "/v1/search" => {
            let mut t = slice_target("sourceIds");
            if t.is_empty() {
                t = "lite-default".to_string();
            }
            ("search", t, true)
        }
        _ => ("", String::new(), false),
    }
}

pub fn compute_payload_digest(payload: &JsonMap<String, JsonValue>) -> String {
    let raw = serde_json::to_vec(payload).unwrap_or_default();
    let sum = Sha256::digest(&raw);
    format!("sha256:{}", hex::encode(sum))
}

pub fn append_journal_entry(state_dir: &Path, mut entry: LocalJournalEntry) -> io::Result<()> {
    fs::create_dir_all(state_dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(state_dir, fs::Permissions::from_mode(0o700));
    }
    if entry.created_at.is_empty() {
        entry.created_at = Utc::now().to_rfc3339_opts(SecondsFormat::Nanos, true);
    }
    let mut raw = serde_json::to_vec(&entry)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    raw.push(b'\n');

    let path = state_dir.join(OPS_JOURNAL_FILE_NAME);
    let mut opts = OpenOptions::new();
    opts.create(true).write(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(&path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        f.set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    f.write_all(&raw)?;
    f.sync_all()?;
    Ok(())
}

pub fn read_journal_entries(state_dir: &Path) -> io::Result<Vec<LocalJournalEntry>> {
    let path = state_dir.join(OPS_JOURNAL_FILE_NAME);
    let file = match File::open(&path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let reader = BufReader::new(file);
    let mut entries = Vec::new();
    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(e) = serde_json::from_str::<LocalJournalEntry>(trimmed) {
            if !e.op_id.is_empty() {
                entries.push(e);
            }
        }
    }
    Ok(entries)
}

pub fn find_last_journal_entry(
    state_dir: &Path,
    server_url: &str,
    user_id: &str,
    action: &str,
    target: &str,
) -> io::Result<Option<LocalJournalEntry>> {
    let entries = read_journal_entries(state_dir)?;
    let norm_url = server_url.trim().trim_end_matches('/');
    for e in entries.into_iter().rev() {
        if !norm_url.is_empty() && e.server_url.trim_end_matches('/') != norm_url {
            continue;
        }
        if !user_id.is_empty() && !e.user_id.is_empty() && e.user_id != user_id {
            continue;
        }
        if !action.is_empty() && e.action != action {
            continue;
        }
        if !target.is_empty() && e.target != target {
            continue;
        }
        return Ok(Some(e));
    }
    Ok(None)
}
