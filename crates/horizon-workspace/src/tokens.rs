use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use axum::http::HeaderMap;
use chrono::{SecondsFormat, Utc};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::private_files::{
    decode_strict, read_private_file, remove_interrupted, write_private_file,
};

pub const USER_TOKEN_PREFIX: &str = "hz_u1_";
pub const TOKENS_WHAT: &str = "the user tokens file";
pub const MAX_TOKENS_FILE: usize = 4 << 20;
pub const VALID_TOKEN_SCOPES: [&str; 3] = ["sources", "views", "operations"];

#[derive(Debug, Clone)]
pub struct BoundUserToken {
    pub token_id: String,
    pub user_id: String,
    pub scopes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StoredUserToken {
    #[serde(rename = "tokenId")]
    pub token_id: String,
    #[serde(rename = "userId")]
    pub user_id: String,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pub label: String,
    pub scopes: Vec<String>,
    #[serde(rename = "secretHash")]
    pub secret_hash: String,
    #[serde(rename = "createdAt")]
    pub created_at: String,
    #[serde(rename = "revokedAt", skip_serializing_if = "String::is_empty", default)]
    pub revoked_at: String,
    #[serde(skip)]
    pub secret_hash_bytes: [u8; 32],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TokensFile {
    tokens: Vec<StoredUserToken>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IssuedUserToken {
    #[serde(rename = "tokenId")]
    pub token_id: String,
    #[serde(rename = "userId")]
    pub user_id: String,
    pub label: String,
    pub scopes: Vec<String>,
    #[serde(rename = "createdAt")]
    pub created_at: String,
    pub token: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserTokenInfo {
    #[serde(rename = "tokenId")]
    pub token_id: String,
    #[serde(rename = "userId")]
    pub user_id: String,
    pub label: String,
    pub scopes: Vec<String>,
    #[serde(rename = "createdAt")]
    pub created_at: String,
}

pub fn constant_time_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let sum = Sha256::digest(data);
    let mut out = [0u8; 32];
    out.copy_from_slice(&sum);
    out
}

const B64URL_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

pub fn base64_raw_url_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity((input.len() * 4).div_ceil(3));
    let mut i = 0;
    while i + 3 <= input.len() {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8) | (input[i + 2] as u32);
        out.push(B64URL_ALPHABET[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64URL_ALPHABET[((n >> 12) & 0x3f) as usize] as char);
        out.push(B64URL_ALPHABET[((n >> 6) & 0x3f) as usize] as char);
        out.push(B64URL_ALPHABET[(n & 0x3f) as usize] as char);
        i += 3;
    }
    let rem = input.len() - i;
    if rem == 1 {
        let n = (input[i] as u32) << 16;
        out.push(B64URL_ALPHABET[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64URL_ALPHABET[((n >> 12) & 0x3f) as usize] as char);
    } else if rem == 2 {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
        out.push(B64URL_ALPHABET[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64URL_ALPHABET[((n >> 12) & 0x3f) as usize] as char);
        out.push(B64URL_ALPHABET[((n >> 6) & 0x3f) as usize] as char);
    }
    out
}

#[cfg(target_os = "macos")]
fn try_fill_kernel_random(mut dst: &mut [u8]) -> bool {
    while !dst.is_empty() {
        let chunk_len = dst.len().min(256);
        let rc = unsafe { libc::getentropy(dst.as_mut_ptr() as *mut libc::c_void, chunk_len) };
        if rc != 0 {
            return false;
        }
        dst = &mut dst[chunk_len..];
    }
    true
}

#[cfg(target_os = "linux")]
fn try_fill_kernel_random(mut dst: &mut [u8]) -> bool {
    while !dst.is_empty() {
        let n = unsafe { libc::getrandom(dst.as_mut_ptr() as *mut libc::c_void, dst.len(), 0) };
        if n > 0 {
            let n = (n as usize).min(dst.len());
            dst = &mut dst[n..];
            continue;
        }
        if n < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
            continue;
        }
        return false;
    }
    true
}

#[cfg(all(unix, not(any(target_os = "macos", target_os = "linux"))))]
fn try_fill_kernel_random(_dst: &mut [u8]) -> bool {
    false
}

#[cfg(unix)]
fn fill_os_random(dst: &mut [u8]) -> bool {
    use std::os::unix::fs::FileExt;
    use std::sync::OnceLock;

    if try_fill_kernel_random(dst) {
        return true;
    }

    // Fallback to persistent /dev/urandom fd via lock-free pread (`read_at`).
    static URANDOM: OnceLock<Option<std::fs::File>> = OnceLock::new();
    let Some(file) = URANDOM
        .get_or_init(|| std::fs::File::open("/dev/urandom").ok())
        .as_ref()
    else {
        return false;
    };
    let mut off = 0;
    while off < dst.len() {
        match file.read_at(&mut dst[off..], 0) {
            Ok(0) => return false,
            Ok(n) => off += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return false,
        }
    }
    true
}

pub fn random_bytes<const N: usize>() -> [u8; N] {
    let mut out = [0u8; N];
    if N == 0 {
        return out;
    }
    #[cfg(unix)]
    {
        use std::cell::RefCell;

        struct TlsCsprng {
            buf: [u8; 256],
            pos: usize,
        }

        thread_local! {
            static TLS_RNG: RefCell<TlsCsprng> = const {
                RefCell::new(TlsCsprng {
                    buf: [0u8; 256],
                    pos: 256,
                })
            };
        }

        if N <= 128 {
            let filled = TLS_RNG.with(|cell| {
                let mut rng = cell.borrow_mut();
                if rng.pos + N > rng.buf.len() {
                    if !fill_os_random(&mut rng.buf) {
                        return false;
                    }
                    rng.pos = 0;
                }
                out.copy_from_slice(&rng.buf[rng.pos..rng.pos + N]);
                rng.pos += N;
                true
            });
            if filled {
                return out;
            }
        } else if fill_os_random(&mut out) {
            return out;
        }
    }
    // Cross-platform OS CSPRNG fallback: each Uuid::new_v4() draws 122 bits from OS CSPRNG
    // (getrandom); mixing 3 independent v4 UUIDs provides 366 bits (> 256 bits) of OS CSPRNG
    // entropy per 32-byte SHA-256 block.
    let mut offset = 0;
    while offset < N {
        let mut h = Sha256::new();
        h.update(uuid::Uuid::new_v4().into_bytes());
        h.update(uuid::Uuid::new_v4().into_bytes());
        h.update(uuid::Uuid::new_v4().into_bytes());
        h.update((offset as u64).to_le_bytes());
        let digest = h.finalize();
        let take = (N - offset).min(32);
        out[offset..offset + take].copy_from_slice(&digest[..take]);
        offset += take;
    }
    out
}

pub fn is_base64_url_segment(seg: &str, min_len: usize, max_len: usize) -> bool {
    if seg.len() < min_len || seg.len() > max_len {
        return false;
    }
    seg.bytes()
        .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
}

pub fn parse_restricted_token(raw: &str) -> Option<(&str, &str)> {
    let rest = raw.strip_prefix(USER_TOKEN_PREFIX)?;
    let (id, sec) = rest.split_once('.')?;
    if !is_base64_url_segment(id, 8, 32) || !is_base64_url_segment(sec, 24, 86) {
        return None;
    }
    Some((id, sec))
}

pub fn normalize_token_scopes(input: Option<&[String]>) -> Result<Vec<String>, String> {
    let Some(in_scopes) = input else {
        return Ok(VALID_TOKEN_SCOPES.iter().map(|s| (*s).to_string()).collect());
    };
    if in_scopes.is_empty() {
        return Err("scopes must not be empty".to_string());
    }
    let mut seen = [false; 3];
    for raw in in_scopes {
        let sc = raw.trim();
        if let Some(pos) = VALID_TOKEN_SCOPES.iter().position(|&v| v == sc) {
            seen[pos] = true;
        } else {
            return Err(format!("unsupported scope {sc:?}"));
        }
    }
    let mut out = Vec::new();
    for (i, &canonical) in VALID_TOKEN_SCOPES.iter().enumerate() {
        if seen[i] {
            out.push(canonical.to_string());
        }
    }
    Ok(out)
}

#[inline]
pub fn presented_token_slices(headers: &HeaderMap) -> [Option<&str>; 2] {
    let mut out = [None, None];
    let mut len = 0;
    if let Some(auth_val) = headers.get("authorization").and_then(|v| v.to_str().ok()) {
        let trimmed = auth_val.trim();
        if let Some((scheme, key)) = trimmed.split_once(' ') {
            if scheme.eq_ignore_ascii_case("Bearer") || scheme.eq_ignore_ascii_case("Token") {
                out[len] = Some(key.trim());
                len += 1;
            }
        }
    }
    if let Some(api_key) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
        let trimmed = api_key.trim();
        if !trimmed.is_empty() {
            out[len] = Some(trimmed);
        }
    }
    out
}

pub fn extract_presented_tokens(headers: &HeaderMap) -> Vec<String> {
    let mut out = Vec::new();
    for tok in presented_token_slices(headers).into_iter().flatten() {
        out.push(tok.to_string());
    }
    out
}

pub fn has_restricted_user_token(headers: &HeaderMap) -> bool {
    presented_token_slices(headers)
        .into_iter()
        .flatten()
        .any(|tok| tok.starts_with(USER_TOKEN_PREFIX))
}

pub struct TokenStore {
    tokens_path: PathBuf,
    tokens: RwLock<BTreeMap<String, StoredUserToken>>,
}

impl TokenStore {
    pub fn load(data_root: &Path) -> Result<Self, String> {
        let tokens_path = data_root.join("tokens.json");
        let _ = remove_interrupted(&tokens_path);
        let (raw, exists) = read_private_file(TOKENS_WHAT, &tokens_path, MAX_TOKENS_FILE)?;
        let mut loaded = BTreeMap::new();
        if exists {
            let file: TokensFile = decode_strict(&raw)
                .map_err(|e| format!("{TOKENS_WHAT} {} is malformed: {e}", tokens_path.display()))?;
            for mut entry in file.tokens {
                if !is_base64_url_segment(&entry.token_id, 8, 32)
                    || entry.user_id.trim().is_empty()
                    || entry.user_id.len() > 512
                {
                    return Err(format!(
                        "{TOKENS_WHAT} {} has an invalid token entry",
                        tokens_path.display()
                    ));
                }
                let scopes = normalize_token_scopes(Some(&entry.scopes)).map_err(|e| {
                    format!(
                        "{TOKENS_WHAT} {} has invalid scopes: {e}",
                        tokens_path.display()
                    )
                })?;
                entry.scopes = scopes;
                let decoded = hex::decode(&entry.secret_hash).map_err(|_| {
                    format!(
                        "{TOKENS_WHAT} {} has an invalid secretHash",
                        tokens_path.display()
                    )
                })?;
                if decoded.len() != 32 {
                    return Err(format!(
                        "{TOKENS_WHAT} {} has an invalid secretHash",
                        tokens_path.display()
                    ));
                }
                entry.secret_hash_bytes.copy_from_slice(&decoded);
                loaded.insert(entry.token_id.clone(), entry);
            }
        }
        Ok(Self {
            tokens_path,
            tokens: RwLock::new(loaded),
        })
    }

    fn save_locked(&self, map: &BTreeMap<String, StoredUserToken>) -> Result<(), String> {
        let file = TokensFile {
            tokens: map.values().cloned().collect(),
        };
        let raw = serde_json::to_vec(&file).map_err(|e| e.to_string())?;
        if raw.len() > MAX_TOKENS_FILE {
            return Err(format!(
                "{TOKENS_WHAT} exceeds {} MiB",
                MAX_TOKENS_FILE >> 20
            ));
        }
        write_private_file(&self.tokens_path, &raw).map_err(|e| e.to_string())
    }

    pub fn issue(
        &self,
        user_id: &str,
        label: &str,
        scopes: Option<&[String]>,
    ) -> Result<IssuedUserToken, (u16, &'static str, String)> {
        let uid = user_id.trim();
        if uid.is_empty() || uid.len() > 512 || label.len() > 256 {
            return Err((
                400,
                "invalid_token",
                "userId must be 1..512 characters".to_string(),
            ));
        }
        let norm_scopes = normalize_token_scopes(scopes)
            .map_err(|e| (400, "invalid_token", e))?;

        let mut token_id = String::new();
        while token_id.is_empty() || token_id.starts_with('-') {
            let id_bytes = random_bytes::<12>();
            token_id = base64_raw_url_encode(&id_bytes);
        }
        let sec_bytes = random_bytes::<32>();
        let secret = base64_raw_url_encode(&sec_bytes);
        let hash = sha256_bytes(secret.as_bytes());
        let now = Utc::now().to_rfc3339_opts(SecondsFormat::Nanos, true);

        let entry = StoredUserToken {
            token_id: token_id.clone(),
            user_id: uid.to_string(),
            label: label.to_string(),
            scopes: norm_scopes.clone(),
            secret_hash: hex::encode(hash),
            created_at: now.clone(),
            revoked_at: String::new(),
            secret_hash_bytes: hash,
        };

        let mut guard = self.tokens.write();
        let prev = guard.insert(token_id.clone(), entry);
        if self.save_locked(&guard).is_err() {
            if let Some(p) = prev {
                guard.insert(token_id, p);
            } else {
                guard.remove(&token_id);
            }
            return Err((500, "internal", "Failed to persist token".to_string()));
        }
        drop(guard);

        Ok(IssuedUserToken {
            token_id: token_id.clone(),
            user_id: uid.to_string(),
            label: label.to_string(),
            scopes: norm_scopes,
            created_at: now,
            token: format!("{USER_TOKEN_PREFIX}{token_id}.{secret}"),
        })
    }

    pub fn list(&self) -> Vec<UserTokenInfo> {
        let guard = self.tokens.read();
        guard
            .values()
            .filter(|tok| tok.revoked_at.is_empty())
            .map(|tok| UserTokenInfo {
                token_id: tok.token_id.clone(),
                user_id: tok.user_id.clone(),
                label: tok.label.clone(),
                scopes: tok.scopes.clone(),
                created_at: tok.created_at.clone(),
            })
            .collect()
    }

    pub fn revoke(&self, token_id: &str) -> Result<(), (u16, &'static str, String)> {
        let tid = token_id.trim();
        if tid.is_empty() {
            return Err((400, "invalid_token", "tokenId is required".to_string()));
        }
        let mut guard = self.tokens.write();
        let Some(existing) = guard.get(tid).cloned() else {
            return Err((404, "token_not_found", "Token not found".to_string()));
        };
        if !existing.revoked_at.is_empty() {
            return Err((404, "token_not_found", "Token not found".to_string()));
        }
        let mut updated = existing.clone();
        updated.revoked_at = Utc::now().to_rfc3339_opts(SecondsFormat::Nanos, true);
        guard.insert(tid.to_string(), updated);
        if self.save_locked(&guard).is_err() {
            guard.insert(tid.to_string(), existing);
            return Err((
                500,
                "internal",
                "Failed to persist token revocation".to_string(),
            ));
        }
        Ok(())
    }

    pub fn verify_restricted(
        &self,
        raw: &str,
        required_scope: &str,
    ) -> Result<BoundUserToken, (u16, &'static str, String)> {
        if required_scope.is_empty() {
            return Err((
                403,
                "forbidden",
                "Restricted user token is not permitted on this endpoint".to_string(),
            ));
        }
        let Some((token_id, secret)) = parse_restricted_token(raw) else {
            return Err((
                401,
                "unauthorized",
                "missing or invalid API key".to_string(),
            ));
        };
        let stored = {
            let guard = self.tokens.read();
            guard.get(token_id).cloned()
        };
        let got_hash = sha256_bytes(secret.as_bytes());
        let Some(stored) = stored else {
            return Err((
                401,
                "unauthorized",
                "missing or invalid API key".to_string(),
            ));
        };
        if !stored.revoked_at.is_empty()
            || !constant_time_eq_32(&got_hash, &stored.secret_hash_bytes)
        {
            return Err((
                401,
                "unauthorized",
                "missing or invalid API key".to_string(),
            ));
        }
        if !stored.scopes.iter().any(|s| s == required_scope) {
            return Err((
                403,
                "insufficient_scope",
                format!("Token lacks required scope: {required_scope}"),
            ));
        }
        Ok(BoundUserToken {
            token_id: stored.token_id,
            user_id: stored.user_id,
            scopes: stored.scopes,
        })
    }
}
