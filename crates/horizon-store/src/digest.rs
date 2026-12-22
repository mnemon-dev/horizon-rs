use crate::error::{StoreError, StoreResult};
use crate::types::EMPTY_REVISION;
use rusqlite::{params, Transaction};

const DIGEST_STATE_KEY: &str = "digest/state";
const DIGEST_STATE_REVISION_KEY: &str = "digest/state-revision";
const GO_SHA256_MAGIC: &[u8; 4] = b"sha\x03";
const GO_SHA256_MARSHALED_SIZE: usize = 108;

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Pure-Rust SHA-256 implementation supporting Go `crypto/sha256` 108-byte
/// `encoding.BinaryMarshaler` / `BinaryUnmarshaler` (`"sha\x03"`) midstate.
#[derive(Clone)]
pub struct GoSha256 {
    h: [u32; 8],
    x: [u8; 64],
    nx: usize,
    len: u64,
}

impl Default for GoSha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl GoSha256 {
    pub fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            x: [0u8; 64],
            nx: 0,
            len: 0,
        }
    }

    pub fn update(&mut self, mut p: &[u8]) {
        self.len = self.len.wrapping_add(p.len() as u64);
        if self.nx > 0 {
            let n = (64 - self.nx).min(p.len());
            self.x[self.nx..self.nx + n].copy_from_slice(&p[..n]);
            self.nx += n;
            if self.nx == 64 {
                let block = self.x;
                compress_block(&mut self.h, &block);
                self.nx = 0;
            }
            p = &p[n..];
        }
        while p.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&p[..64]);
            compress_block(&mut self.h, &block);
            p = &p[64..];
        }
        if !p.is_empty() {
            self.x[..p.len()].copy_from_slice(p);
            self.nx = p.len();
        }
    }

    pub fn finalize(&self) -> [u8; 32] {
        let mut d = self.clone();
        let len_bits = d.len.wrapping_mul(8);
        let mut tmp = [0u8; 64 + 8];
        tmp[0] = 0x80;
        let pad_len = if d.len % 64 < 56 {
            56 - (d.len % 64) as usize
        } else {
            64 + 56 - (d.len % 64) as usize
        };
        tmp[pad_len..pad_len + 8].copy_from_slice(&len_bits.to_be_bytes());
        d.update(&tmp[..pad_len + 8]);
        let mut out = [0u8; 32];
        for (i, &word) in d.h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    pub fn finalize_hex(&self) -> String {
        hex::encode(self.finalize())
    }

    pub fn byte_len(&self) -> u64 {
        self.len
    }

    pub fn marshal_binary(&self) -> [u8; GO_SHA256_MARSHALED_SIZE] {
        let mut b = [0u8; GO_SHA256_MARSHALED_SIZE];
        b[0..4].copy_from_slice(GO_SHA256_MAGIC);
        for (i, &word) in self.h.iter().enumerate() {
            let off = 4 + i * 4;
            b[off..off + 4].copy_from_slice(&word.to_be_bytes());
        }
        b[36..36 + self.nx].copy_from_slice(&self.x[..self.nx]);
        b[100..108].copy_from_slice(&self.len.to_be_bytes());
        b
    }

    pub fn unmarshal_binary(b: &[u8]) -> Option<Self> {
        if b.len() != GO_SHA256_MARSHALED_SIZE || &b[0..4] != GO_SHA256_MAGIC {
            return None;
        }
        let mut h = [0u32; 8];
        for (i, slot) in h.iter_mut().enumerate() {
            let off = 4 + i * 4;
            *slot = u32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]);
        }
        let len = u64::from_be_bytes([
            b[100], b[101], b[102], b[103], b[104], b[105], b[106], b[107],
        ]);
        let nx = (len % 64) as usize;
        let mut x = [0u8; 64];
        x[..nx].copy_from_slice(&b[36..36 + nx]);
        Some(Self { h, x, nx, len })
    }
}

fn compress_block(h: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        let off = i * 4;
        w[i] = u32::from_be_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
        (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);

    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = hh
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K256[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        hh = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    h[0] = h[0].wrapping_add(a);
    h[1] = h[1].wrapping_add(b);
    h[2] = h[2].wrapping_add(c);
    h[3] = h[3].wrapping_add(d);
    h[4] = h[4].wrapping_add(e);
    h[5] = h[5].wrapping_add(f);
    h[6] = h[6].wrapping_add(g);
    h[7] = h[7].wrapping_add(hh);
}

const B64_CHARS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn base64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_CHARS[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_CHARS[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_CHARS[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_CHARS[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

pub fn base64_decode(s: &str) -> Option<Vec<u8>> {
    let bytes = s.as_bytes();
    if bytes.len() % 4 != 0 {
        return None;
    }
    let val = |c: u8| -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some((c - b'A') as u32),
            b'a'..=b'z' => Some((c - b'a' + 26) as u32),
            b'0'..=b'9' => Some((c - b'0' + 52) as u32),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for (idx, chunk) in bytes.chunks_exact(4).enumerate() {
        let last = idx + 1 == bytes.len() / 4;
        let v0 = val(chunk[0])?;
        let v1 = val(chunk[1])?;
        let (v2, pad2) = if chunk[2] == b'=' && last && chunk[3] == b'=' {
            (0, true)
        } else {
            (val(chunk[2])?, false)
        };
        let (v3, pad3) = if chunk[3] == b'=' && last {
            (0, true)
        } else {
            (val(chunk[3])?, false)
        };
        let n = (v0 << 18) | (v1 << 12) | (v2 << 6) | v3;
        out.push(((n >> 16) & 0xff) as u8);
        if !pad2 {
            out.push(((n >> 8) & 0xff) as u8);
        }
        if !pad3 {
            out.push((n & 0xff) as u8);
        }
    }
    Some(out)
}

pub fn resume_digest(state: &[u8]) -> StoreResult<GoSha256> {
    GoSha256::unmarshal_binary(state)
        .ok_or_else(|| StoreError::other("digest state: invalid sha256 state"))
}

pub fn finish_digest(h: &GoSha256) -> String {
    let mut closed = h.clone();
    closed.update(b"]");
    closed.finalize_hex()
}

fn read_digest_state(
    tx: &Transaction<'_>,
    rev: i64,
    digest: &str,
) -> StoreResult<Option<GoSha256>> {
    let mut stmt = tx.prepare_cached(
        "SELECT key, value FROM meta WHERE key IN (?1, ?2)",
    )?;
    let mut rows = stmt.query(params![DIGEST_STATE_REVISION_KEY, DIGEST_STATE_KEY])?;
    let mut label: Option<String> = None;
    let mut saved: Option<String> = None;
    while let Some(row) = rows.next()? {
        let k: String = row.get(0)?;
        let v: String = row.get(1)?;
        if k == DIGEST_STATE_REVISION_KEY {
            label = Some(v);
        } else if k == DIGEST_STATE_KEY {
            saved = Some(v);
        }
    }
    let (Some(label), Some(saved)) = (label, saved) else {
        return Ok(None);
    };
    if label != rev.to_string() {
        return Ok(None);
    }
    let Some(raw_state) = base64_decode(&saved) else {
        return Ok(None);
    };
    let Some(h) = GoSha256::unmarshal_binary(&raw_state) else {
        return Ok(None);
    };
    if finish_digest(&h) != digest {
        return Ok(None);
    }
    Ok(Some(h))
}

fn write_digest_state(tx: &Transaction<'_>, h: &GoSha256, rev: i64) -> StoreResult<()> {
    let state = h.marshal_binary();
    let encoded = base64_encode(&state);
    let rev_str = rev.to_string();
    tx.prepare_cached(
        "INSERT INTO meta VALUES(?1,?2),(?3,?4) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
    )
    .and_then(|mut s| {
        s.execute(params![
            DIGEST_STATE_KEY,
            encoded,
            DIGEST_STATE_REVISION_KEY,
            rev_str
        ])
    })
    .map_err(|e| StoreError::other(format!("save digest state: {e}")))?;
    Ok(())
}

use std::cell::Cell;

thread_local! {
    static THREAD_RECOMPUTE_COUNT: Cell<u64> = const { Cell::new(0) };
}

/// Returns the number of full `recompute_digest` scans executed on the calling thread.
pub fn recompute_digest_count() -> u64 {
    THREAD_RECOMPUTE_COUNT.with(|c| c.get())
}

pub fn recompute_digest(tx: &Transaction<'_>, rev: i64) -> StoreResult<String> {
    THREAD_RECOMPUTE_COUNT.with(|c| c.set(c.get() + 1));
    let mut h = GoSha256::new();
    h.update(b"[");
    let mut first = true;
    {
        let mut stmt = tx.prepare_cached(
            "SELECT record_json FROM record_versions WHERE rev_from<=?1 AND (rev_to IS NULL OR rev_to>?1) ORDER BY seq",
        )?;
        let mut rows = stmt.query(params![rev])?;
        while let Some(row) = rows.next()? {
            let raw: String = row.get(0)?;
            if !first {
                h.update(b",");
            }
            h.update(raw.as_bytes());
            first = false;
        }
    }
    write_digest_state(tx, &h, rev)?;
    Ok(finish_digest(&h))
}

pub fn next_digest<'a>(
    tx: &Transaction<'_>,
    rev: i64,
    digest: &str,
    append_only: bool,
    appended_raws: impl Iterator<Item = &'a str>,
) -> StoreResult<String> {
    if !append_only {
        return recompute_digest(tx, rev + 1);
    }
    let Some(mut h) = read_digest_state(tx, rev, digest)? else {
        return recompute_digest(tx, rev + 1);
    };
    const MAX_SHA256_BYTES_BEFORE_ROLLOVER: u64 = (1u64 << 61) - 1;
    if h.len >= MAX_SHA256_BYTES_BEFORE_ROLLOVER {
        return recompute_digest(tx, rev + 1);
    }
    let mut first = digest == EMPTY_REVISION;
    for raw in appended_raws {
        let add = (if first { 0 } else { 1 }) + (raw.len() as u64);
        if h.len.saturating_add(add) >= MAX_SHA256_BYTES_BEFORE_ROLLOVER {
            return recompute_digest(tx, rev + 1);
        }
        if !first {
            h.update(b",");
        }
        h.update(raw.as_bytes());
        first = false;
    }
    write_digest_state(tx, &h, rev + 1)?;
    Ok(finish_digest(&h))
}
