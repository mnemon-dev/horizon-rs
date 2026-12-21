use std::collections::{BTreeMap, HashMap};

pub type QueryParams = BTreeMap<String, Vec<String>>;

pub trait IntoQueryParams {
    fn into_sorted_pairs(self) -> Vec<(String, String)>;
}

impl IntoQueryParams for () {
    fn into_sorted_pairs(self) -> Vec<(String, String)> {
        Vec::new()
    }
}

impl<T: IntoQueryParams + Clone> IntoQueryParams for Option<T> {
    fn into_sorted_pairs(self) -> Vec<(String, String)> {
        match self {
            Some(inner) => inner.into_sorted_pairs(),
            None => Vec::new(),
        }
    }
}

impl IntoQueryParams for &[(&str, &str)] {
    fn into_sorted_pairs(self) -> Vec<(String, String)> {
        let mut map: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for &(k, v) in self {
            map.entry(k.to_string()).or_default().push(v.to_string());
        }
        flatten_btree(map)
    }
}

impl<const N: usize> IntoQueryParams for [(&str, &str); N] {
    fn into_sorted_pairs(self) -> Vec<(String, String)> {
        self.as_slice().into_sorted_pairs()
    }
}

impl<const N: usize> IntoQueryParams for &[(&str, &str); N] {
    fn into_sorted_pairs(self) -> Vec<(String, String)> {
        self.as_slice().into_sorted_pairs()
    }
}

impl IntoQueryParams for &[(String, String)] {
    fn into_sorted_pairs(self) -> Vec<(String, String)> {
        let mut map: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (k, v) in self {
            map.entry(k.clone()).or_default().push(v.clone());
        }
        flatten_btree(map)
    }
}

impl IntoQueryParams for &BTreeMap<String, Vec<String>> {
    fn into_sorted_pairs(self) -> Vec<(String, String)> {
        flatten_btree(self.clone())
    }
}

impl IntoQueryParams for &BTreeMap<&str, Vec<&str>> {
    fn into_sorted_pairs(self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for (k, vals) in self {
            for v in vals {
                out.push(((*k).to_string(), (*v).to_string()));
            }
        }
        out
    }
}

impl IntoQueryParams for &HashMap<String, Vec<String>> {
    fn into_sorted_pairs(self) -> Vec<(String, String)> {
        let map: BTreeMap<String, Vec<String>> =
            self.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        flatten_btree(map)
    }
}

fn flatten_btree(map: BTreeMap<String, Vec<String>>) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (k, vals) in map {
        for v in vals {
            out.push((k.clone(), v));
        }
    }
    out
}

/// SQLiteURI returns the `file:` URI under which SQLite opens `path` with query
/// parameters across POSIX and Windows hosts, matching Go's `safety.SQLiteURI`.
pub fn sqlite_uri<Q: IntoQueryParams>(path: &str, query: Q) -> String {
    sqlite_uri_for_host(path, cfg!(target_os = "windows"), query)
}

/// SQLiteURIForHost builds the `file:` URI for Windows or POSIX path syntax,
/// matching Go's `net/url.URL{Scheme: "file", Path: path, RawQuery: query.Encode()}.String()`.
pub fn sqlite_uri_for_host<Q: IntoQueryParams>(path: &str, windows: bool, query: Q) -> String {
    let mut normalized = path.to_string();
    if windows {
        normalized = normalized.replace('\\', "/");
        if has_drive(&normalized) {
            normalized.insert(0, '/');
        }
    }

    let raw_query = encode_query(&query.into_sorted_pairs());
    let mut out = String::with_capacity(normalized.len() + raw_query.len() + 16);
    out.push_str("file:");
    if !normalized.is_empty() {
        out.push_str("//");
        escape_path(&normalized, &mut out);
    }
    if !raw_query.is_empty() {
        out.push('?');
        out.push_str(&raw_query);
    }
    out
}

fn has_drive(path: &str) -> bool {
    let b = path.as_bytes();
    b.len() >= 2 && b[1] == b':' && b[0].is_ascii_alphabetic()
}

const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";

fn should_escape_path(c: u8) -> bool {
    if c.is_ascii_alphanumeric() {
        return false;
    }
    !matches!(
        c,
        b'-' | b'_' | b'.' | b'~' | b'$' | b'&' | b'+' | b',' | b'/' | b':' | b';' | b'=' | b'@'
    )
}

fn escape_path(path: &str, out: &mut String) {
    for &b in path.as_bytes() {
        if should_escape_path(b) {
            out.push('%');
            out.push(HEX_UPPER[(b >> 4) as usize] as char);
            out.push(HEX_UPPER[(b & 0x0f) as usize] as char);
        } else {
            out.push(b as char);
        }
    }
}

fn escape_query_component(s: &str, out: &mut String) {
    for &b in s.as_bytes() {
        if b == b' ' {
            out.push('+');
        } else if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX_UPPER[(b >> 4) as usize] as char);
            out.push(HEX_UPPER[(b & 0x0f) as usize] as char);
        }
    }
}

fn encode_query(pairs: &[(String, String)]) -> String {
    let mut out = String::new();
    for (idx, (k, v)) in pairs.iter().enumerate() {
        if idx > 0 {
            out.push('&');
        }
        escape_query_component(k, &mut out);
        out.push('=');
        escape_query_component(v, &mut out);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const URI_QUERY: &str = "?_pragma=busy_timeout%2810000%29&immutable=1&mode=ro";

    fn uri_params() -> [(&'static str, &'static str); 3] {
        [
            ("_pragma", "busy_timeout(10000)"),
            ("mode", "ro"),
            ("immutable", "1"),
        ]
    }

    #[test]
    fn test_sqlite_uri_windows_paths() {
        let cases = [
            (r"C:\a\b.db", "file:///C:/a/b.db"),
            (r"c:\a\b.db", "file:///c:/a/b.db"),
            (
                r"C:\Users\runneradmin\AppData\Local\Temp\TestOpen123\001\budget.db",
                "file:///C:/Users/runneradmin/AppData/Local/Temp/TestOpen123/001/budget.db",
            ),
            (
                r"D:\Program Files\100%\a b.db",
                "file:///D:/Program%20Files/100%25/a%20b.db",
            ),
            ("C:/a/b.db", "file:///C:/a/b.db"),
            (r"C:\a/b\c.db", "file:///C:/a/b/c.db"),
            (r"\\server\share\dir\a.db", "file:////server/share/dir/a.db"),
            (
                r"\\server\my share\a b.db",
                "file:////server/my%20share/a%20b.db",
            ),
            (
                r"E:\q#x&y=1+2;3\a.db",
                "file:///E:/q%23x&y=1+2;3/a.db",
            ),
            (r"C:\用户\a.db", "file:///C:/%E7%94%A8%E6%88%B7/a.db"),
        ];

        for (path, want) in cases {
            assert_eq!(
                sqlite_uri_for_host(path, true, uri_params()),
                format!("{want}{URI_QUERY}")
            );
            assert_eq!(sqlite_uri_for_host(path, true, ()), want);
        }
    }

    #[test]
    fn test_sqlite_uri_posix_paths() {
        assert_eq!(
            sqlite_uri_for_host(
                "/var/lib/mnemon-aml/1/data/users/k/records.db",
                false,
                [("_pragma", "busy_timeout(10000)"), ("_txlock", "immediate")]
            ),
            "file:///var/lib/mnemon-aml/1/data/users/k/records.db?_pragma=busy_timeout%2810000%29&_txlock=immediate"
        );
        assert_eq!(
            sqlite_uri_for_host(
                "/var/lib/mnemon-aml/1/data/users/k/records.db",
                false,
                uri_params()
            ),
            format!("file:///var/lib/mnemon-aml/1/data/users/k/records.db{URI_QUERY}")
        );
        assert_eq!(
            sqlite_uri_for_host(
                "/tmp/my dir/100%/model-budget.db",
                false,
                [("_pragma", "busy_timeout(10000)")]
            ),
            "file:///tmp/my%20dir/100%25/model-budget.db?_pragma=busy_timeout%2810000%29"
        );
        assert_eq!(
            sqlite_uri_for_host("/tmp/a?b#c.db", false, ()),
            "file:///tmp/a%3Fb%23c.db"
        );
        assert_eq!(sqlite_uri_for_host("", false, ()), "file:");
    }
}
