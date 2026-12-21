use std::io::Write;
use std::path::{Path, PathBuf};

use horizon_workspace::private_files::clean_lexical;
use horizon_workspace::{migrate_storage, verify_storage};

use crate::args::StorageArgs;
use crate::lock::lock_data_root;

fn resolve_storage_dir(args: &StorageArgs) -> Result<PathBuf, String> {
    let dir = if !args.data_dir.is_empty() {
        &args.data_dir
    } else {
        &args.data_root
    };
    let p = Path::new(dir);
    if dir.is_empty() || !p.is_absolute() {
        return Err("storage command requires an absolute --data-dir (or --data-root)".to_string());
    }
    Ok(clean_lexical(p))
}

pub fn run_storage_verify(
    args: &StorageArgs,
    stdout: &mut (dyn Write + Send),
) -> Result<(), String> {
    let root = resolve_storage_dir(args)?;
    let report = verify_storage(&root).map_err(|e| e.to_string())?;
    let raw = serde_json::to_string(&report).map_err(|e| e.to_string())?;
    writeln!(stdout, "{raw}").map_err(|e| e.to_string())
}

pub fn run_storage_migrate(
    args: &StorageArgs,
    stdout: &mut (dyn Write + Send),
) -> Result<(), String> {
    let root = resolve_storage_dir(args)?;
    let _lock = lock_data_root(&root, "horizon storage migrate")?;
    let report = migrate_storage(&root).map_err(|e| e.to_string())?;
    let raw = serde_json::to_string(&report).map_err(|e| e.to_string())?;
    writeln!(stdout, "{raw}").map_err(|e| e.to_string())
}
