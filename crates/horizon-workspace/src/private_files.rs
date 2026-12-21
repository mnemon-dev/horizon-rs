use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use serde::de::DeserializeOwned;

use crate::owner::file_owner;

pub const MAX_PRIVATE_FILE: usize = 64 << 10;

pub fn posix_file_modes() -> bool {
    !cfg!(windows)
}

pub fn check_private(what: &str, path: &Path, info: &fs::Metadata) -> Result<(), String> {
    if !info.file_type().is_file() {
        return Err(format!("{what} {} is not a regular file", path.display()));
    }
    if !posix_file_modes() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perm = info.permissions().mode() & 0o777;
        if (perm & 0o077) != 0 {
            return Err(format!(
                "{what} {} has mode {:04o}: its group or others may read or write it; chmod 600 it",
                path.display(),
                perm
            ));
        }
    }
    if let Some((owner, process)) = file_owner(info) {
        if owner != process {
            return Err(format!(
                "{what} {} is owned by uid {owner}, not by this process's uid {process}",
                path.display()
            ));
        }
    }
    Ok(())
}

#[cfg(unix)]
fn same_file(a: &fs::Metadata, b: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    a.dev() == b.dev() && a.ino() == b.ino()
}

#[cfg(not(unix))]
fn same_file(a: &fs::Metadata, b: &fs::Metadata) -> bool {
    a.len() == b.len()
}

pub fn read_private_file(what: &str, path: &Path, limit: usize) -> Result<(Vec<u8>, bool), String> {
    let info = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok((Vec::new(), false)),
        Err(e) => return Err(format!("{what} {} cannot be read: {e}", path.display())),
    };
    check_private(what, path, &info)?;
    let file = File::open(path)
        .map_err(|e| format!("{what} {} cannot be read: {e}", path.display()))?;
    let opened = file
        .metadata()
        .map_err(|_| format!("{what} {} changed while it was read", path.display()))?;
    if !same_file(&info, &opened) {
        return Err(format!("{what} {} changed while it was read", path.display()));
    }
    let mut raw = Vec::new();
    file.take((limit + 1) as u64)
        .read_to_end(&mut raw)
        .map_err(|e| format!("{what} {} cannot be read: {e}", path.display()))?;
    if raw.len() > limit {
        return Err(format!(
            "{what} {} is larger than {} KiB",
            path.display(),
            limit >> 10
        ));
    }
    Ok((raw, true))
}

pub fn decode_strict<T: DeserializeOwned>(raw: &[u8]) -> Result<T, String> {
    serde_json::from_slice(raw).map_err(|_| "not the file's format".to_string())
}

pub fn temp_prefix(path: &Path) -> String {
    let base = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("private");
    format!(".{base}.tmp-")
}

pub fn write_private_file(path: &Path, data: &[u8]) -> io::Result<()> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let prefix = temp_prefix(path);
    let suffix = uuid::Uuid::new_v4().simple().to_string();
    let temp = dir.join(format!("{prefix}{suffix}"));

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(&temp)?;
    let write_res = (|| -> io::Result<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(fs::Permissions::from_mode(0o600))?;
        }
        file.write_all(data)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temp, path)?;
        sync_dir(dir);
        Ok(())
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&temp);
    }
    write_res
}

pub fn remove_private_file(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    if let Some(dir) = path.parent() {
        sync_dir(dir);
    }
    Ok(())
}

pub fn sync_dir(dir: &Path) {
    #[cfg(not(windows))]
    {
        if let Ok(d) = File::open(dir) {
            let _ = d.sync_all();
        }
    }
    #[cfg(windows)]
    {
        let _ = dir;
    }
}

pub fn remove_interrupted(path: &Path) -> Vec<String> {
    let Some(dir) = path.parent() else {
        return Vec::new();
    };
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let prefix = temp_prefix(path);
    let mut removed = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with(&prefix) {
            if let Ok(ft) = entry.file_type() {
                if ft.is_file() && fs::remove_file(entry.path()).is_ok() {
                    removed.push(name);
                }
            }
        }
    }
    removed
}

pub fn check_state_file(
    what: &str,
    path: &Path,
    data_root: &Path,
    why: &str,
) -> Result<(), String> {
    if !path.is_absolute() {
        return Err(format!("{what} {} must be an absolute path", path.display()));
    }
    let name = canonical_path(path).map_err(|e| format!("{what}: {e}"))?;
    let root = canonical_path(data_root).map_err(|e| format!("the data root: {e}"))?;
    if name == root || name.starts_with(&root) {
        return Err(format!(
            "{what} {} must be outside the data root: {why}",
            path.display()
        ));
    }
    Ok(())
}

pub fn canonical_path(path: &Path) -> io::Result<PathBuf> {
    let cleaned = clean_lexical(path);
    let mut cur = cleaned.as_path();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    loop {
        match fs::canonicalize(cur) {
            Ok(mut resolved) => {
                for comp in tail.into_iter().rev() {
                    resolved.push(comp);
                }
                return Ok(clean_lexical(&resolved));
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                let Some(parent) = cur.parent() else {
                    return Ok(cleaned);
                };
                if parent == cur {
                    return Ok(cleaned);
                }
                if let Some(base) = cur.file_name() {
                    tail.push(base.to_os_string());
                }
                cur = parent;
            }
            Err(e) => return Err(e),
        }
    }
}

pub fn clean_lexical(path: &Path) -> PathBuf {
    use std::ffi::OsStr;
    use std::path::Component;

    let mut prefix: Option<&OsStr> = None;
    let mut root_dir: Option<&OsStr> = None;
    let mut leading_parents = 0usize;
    let mut normals: Vec<&OsStr> = Vec::new();

    for comp in path.components() {
        match comp {
            Component::Prefix(p) => prefix = Some(p.as_os_str()),
            Component::RootDir => root_dir = Some(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !normals.is_empty() {
                    normals.pop();
                } else if root_dir.is_none() {
                    leading_parents += 1;
                }
            }
            Component::Normal(seg) => normals.push(seg),
        }
    }

    let mut out = PathBuf::new();
    if let Some(p) = prefix {
        out.push(p);
    }
    if let Some(r) = root_dir {
        out.push(r);
    }
    for _ in 0..leading_parents {
        out.push("..");
    }
    for seg in normals {
        out.push(seg);
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else if prefix.is_some()
        && root_dir.is_none()
        && leading_parents == 0
        && out.as_os_str() == prefix.unwrap()
    {
        out.push(".");
        out
    } else {
        out
    }
}
