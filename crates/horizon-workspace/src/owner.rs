use std::fs;

#[cfg(unix)]
pub fn file_owner(meta: &fs::Metadata) -> Option<(u32, u32)> {
    use std::os::unix::fs::MetadataExt;
    let uid = meta.uid();
    let euid = unsafe { libc::geteuid() };
    Some((uid, euid))
}

#[cfg(not(unix))]
pub fn file_owner(_meta: &fs::Metadata) -> Option<(u32, u32)> {
    None
}
