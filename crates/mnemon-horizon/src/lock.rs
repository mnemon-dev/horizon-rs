use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use fs2::FileExt;

pub const DATA_ROOT_LOCK_NAME: &str = ".horizon-serve.lock";

pub struct DataRootLock {
    file: File,
    path: PathBuf,
}

impl DataRootLock {
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn unlock(self) {
        let _ = self.file.unlock();
    }
}

impl Drop for DataRootLock {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

fn open_lock_file(lock_path: &Path) -> Result<File, String> {
    let mut opts = OpenOptions::new();
    opts.create(true).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(lock_path)
        .map_err(|e| format!("lock {}: {e}", lock_path.display()))
}

pub fn lock_data_root(root: &Path, name: &str) -> Result<DataRootLock, String> {
    fs::create_dir_all(root).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(root, fs::Permissions::from_mode(0o700));
    }
    let lock_path = root.join(DATA_ROOT_LOCK_NAME);
    let file = open_lock_file(&lock_path)?;
    match file.try_lock_exclusive() {
        Ok(()) => Ok(DataRootLock {
            file,
            path: lock_path,
        }),
        Err(_) => Err(format!("another {name} holds {}", lock_path.display())),
    }
}

pub fn try_lock_existing_data_root(root: &Path) -> Option<DataRootLock> {
    let meta = fs::metadata(root).ok()?;
    if !meta.is_dir() {
        return None;
    }
    let lock_path = root.join(DATA_ROOT_LOCK_NAME);
    let file = open_lock_file(&lock_path).ok()?;
    file.try_lock_exclusive().ok()?;
    Some(DataRootLock {
        file,
        path: lock_path,
    })
}

pub async fn lock_data_root_for_local_write(
    root: &Path,
    timeout: Duration,
    poll: Duration,
) -> Result<DataRootLock, String> {
    fs::create_dir_all(root).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(root, fs::Permissions::from_mode(0o700));
    }
    let lock_path = root.join(DATA_ROOT_LOCK_NAME);
    let file = open_lock_file(&lock_path)?;
    let deadline = Instant::now() + timeout;
    loop {
        if file.try_lock_exclusive().is_ok() {
            return Ok(DataRootLock {
                file,
                path: lock_path,
            });
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "data root {} is owned by a running mnemon-horizon serve ({}); omit --local or pass --url to route writes through the active server",
                root.display(),
                lock_path.display()
            ));
        }
        tokio::time::sleep(poll).await;
    }
}
