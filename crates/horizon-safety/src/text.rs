use anyhow::anyhow;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::backtrace::Backtrace;
use std::cmp::Ordering;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// SimpleListing is the reference excerpt and scan cost cap in UTF-16 units.
pub const SIMPLE_LISTING: usize = 600;

/// SHA256Hex returns the lowercase hex SHA-256 digest of `raw`.
pub fn sha256_hex(raw: &str) -> String {
    sha256_hex_bytes(raw.as_bytes())
}

/// Lowercase hex SHA-256 digest of raw bytes.
pub fn sha256_hex_bytes(raw: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(raw);
    hex::encode(hasher.finalize())
}

/// Recovered runs `f` and converts any panic into an error with a stack trace.
pub fn recovered<F>(f: F) -> anyhow::Result<()>
where
    F: FnOnce() -> anyhow::Result<()>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(res) => res,
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "unknown panic".to_string()
            };
            let bt = Backtrace::force_capture();
            Err(anyhow!("panic: {msg}\n{bt}"))
        }
    }
}

/// IsJSSpace reports whether `r` matches JavaScript's `\s` and `String.prototype.trim`:
/// Unicode space separators, ASCII spaces, line terminators, and BOM, but not U+0085.
pub fn is_js_space(r: char) -> bool {
    r == '\u{FEFF}' || (r != '\u{0085}' && r.is_whitespace())
}

/// CollapseSpace is `text.replace(/\s+/g, ' ').trim()`.
pub fn collapse_space(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut pending = false;
    for r in text.chars() {
        if is_js_space(r) {
            pending = !out.is_empty();
            continue;
        }
        if pending {
            out.push(' ');
            pending = false;
        }
        out.push(r);
    }
    out
}

/// JSLen is JavaScript's string length: the number of UTF-16 code units.
pub fn js_len(s: &str) -> usize {
    s.chars()
        .map(|r| if (r as u32) >= 0x10000 { 2 } else { 1 })
        .sum()
}

/// JSSlice is `s.slice(start, end)` over UTF-16 unit indexes. A cut inside a
/// surrogate pair moves left so the result is always valid UTF-8 and never
/// holds half a pair.
pub fn js_slice(s: &str, start: usize, end: usize) -> &str {
    let from = js_offset(s, start);
    let to = js_offset(s, end);
    if to < from {
        return "";
    }
    &s[from..to]
}

/// JSOffset is the byte offset of UTF-16 unit index `unit` in `s`, clamped to
/// `[0, s.len()]`; a unit inside a surrogate pair gives the offset of the pair.
pub fn js_offset(s: &str, unit: usize) -> usize {
    let mut pos = 0usize;
    for (i, r) in s.char_indices() {
        let width = if (r as u32) >= 0x10000 { 2 } else { 1 };
        if pos + width > unit {
            return i;
        }
        pos += width;
    }
    s.len()
}

/// StringifyJSON encodes `v` as JavaScript's `JSON.stringify` does: no HTML escaping
/// of `<`, `>`, and `&`, and line separators U+2028 and U+2029 left unescaped.
pub fn stringify_json<T: Serialize + ?Sized>(v: &T) -> Result<String, serde_json::Error> {
    let raw = serde_json::to_string(v)?;
    if !raw.contains("\\u2028") && !raw.contains("\\u2029") {
        return Ok(raw);
    }
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'\\' {
            let ch = raw[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        if raw[i..].starts_with("\\u2028") {
            out.push('\u{2028}');
            i += 6;
            continue;
        }
        if raw[i..].starts_with("\\u2029") {
            out.push('\u{2029}');
            i += 6;
            continue;
        }
        out.push('\\');
        i += 1;
        if i < bytes.len() {
            let ch = raw[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Ok(out)
}

/// RuneEnd advances `count` UTF-8 chars from byte offset `start` in `text`.
pub fn rune_end(text: &str, start: usize, count: usize) -> usize {
    if start >= text.len() || count == 0 {
        return start.min(text.len());
    }
    let mut end = start;
    let mut remaining = count;
    for ch in text[start..].chars() {
        if remaining == 0 {
            break;
        }
        end += ch.len_utf8();
        remaining -= 1;
    }
    end
}

/// Excerpt truncates `text` by Unicode scalar values around `" … "` when char count > `limit`.
pub fn excerpt(text: &str, limit: usize) -> String {
    let utf: Vec<char> = text.chars().collect();
    if utf.len() > limit {
        let half = limit / 2;
        let head: String = utf[..half].iter().collect();
        let tail: String = utf[utf.len() - half..].iter().collect();
        return format!("{head} … {tail}");
    }
    text.to_string()
}

/// AuthorExcerpt keeps head and tail of `floor((limit - 3) / 2)` UTF-16 units each
/// around `" … "`, dropping any split surrogate pair. `limit` must be at least 3.
pub fn author_excerpt(s: &str, limit: usize) -> String {
    let n = js_len(s);
    if n <= limit {
        return s.to_string();
    }
    let half = (limit.saturating_sub(3)) / 2;
    let head = js_offset(s, half);
    let mut tail = js_offset(s, n - half);
    if js_len(&s[..tail]) < n - half {
        tail = js_offset(s, n - half + 1);
    }
    format!("{} … {}", &s[..head], &s[tail..])
}

/// ValidSourceText reports whether `text` fits `limit` bytes, is valid UTF-8, and has no NUL byte.
pub fn valid_source_text(text: &str, limit: usize) -> bool {
    text.len() <= limit && !text.as_bytes().contains(&0)
}

/// ValidSourceBytes reports whether `raw` fits `limit` bytes, is valid UTF-8, and has no NUL byte.
pub fn valid_source_bytes(raw: &[u8], limit: usize) -> bool {
    raw.len() <= limit && !raw.contains(&0) && std::str::from_utf8(raw).is_ok()
}

/// ViewString reports whether `s` is non-blank, fits `limit` bytes, is valid UTF-8, and has no NUL byte.
pub fn view_string(s: &str, limit: usize) -> bool {
    !s.trim().is_empty() && s.len() <= limit && !s.as_bytes().contains(&0)
}

/// ProbabilityOrder orders probabilities highest-first, preserving ties.
pub fn probability_order(a: f64, b: f64) -> Ordering {
    if a > b {
        Ordering::Less
    } else if a < b {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

/// Integer sign form (`-1`, `0`, `1`) matching Go's `ProbabilityOrder`.
pub fn probability_order_i32(a: f64, b: f64) -> i32 {
    if a > b {
        -1
    } else if a < b {
        1
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_js_utf16_and_excerpts() {
        let emoji = "a😀b"; // 'a' (1) + '😀' (2 UTF-16 units, 4 UTF-8 bytes) + 'b' (1) => 4 UTF-16 units
        assert_eq!(js_len(emoji), 4);
        assert_eq!(js_offset(emoji, 0), 0);
        assert_eq!(js_offset(emoji, 1), 1);
        assert_eq!(js_offset(emoji, 2), 1); // inside surrogate pair -> moves left!
        assert_eq!(js_offset(emoji, 3), 5);
        assert_eq!(js_slice(emoji, 0, 2), "a");
        assert_eq!(js_slice(emoji, 2, 4), "😀b");

        let ex = author_excerpt("0123456789", 7);
        assert_eq!(ex, "01 … 89");
    }

    #[test]
    fn test_collapse_space_and_js_space() {
        assert!(is_js_space('\u{FEFF}'));
        assert!(!is_js_space('\u{0085}'));
        assert_eq!(collapse_space("  hello \n\t world\u{FEFF} "), "hello world");
        assert_eq!(collapse_space("a\u{0085}b"), "a\u{0085}b");
    }

    #[test]
    fn test_stringify_json_no_html_escape() {
        let s = "a < b & c > d \u{2028} \u{2029}";
        let encoded = stringify_json(&s).unwrap();
        assert_eq!(encoded, "\"a < b & c > d \u{2028} \u{2029}\"");
    }
}
