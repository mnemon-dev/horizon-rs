use std::io::{self, Read, Write};
use std::sync::Arc;

use parking_lot::Mutex;

pub mod args;
pub mod client;
pub mod duration;
pub mod listen_guard;
pub mod local_exec;
pub mod localstate;
pub mod lock;
pub mod serve;
pub mod storage;
pub mod systemd;

pub use horizon_api::CancelToken;
pub use serve::ProcessHooks;

pub fn default_build_version() -> String {
    if let Ok(env_v) = std::env::var("MNEMON_VERSION") {
        let trimmed = env_v.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    match option_env!("MNEMON_VERSION") {
        Some(v) if !v.trim().is_empty() => v.trim().to_string(),
        _ => "1.0.0".to_string(),
    }
}

struct SharedVecWriter {
    buf: Arc<Mutex<Vec<u8>>>,
}

impl Write for SharedVecWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        self.buf.lock().extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

async fn dispatch_parsed_command_async<R: Read + Send + 'static>(
    cmd: args::Command,
    cancel: CancelToken,
    mut stdin: R,
    stdout: &mut (dyn Write + Send),
    log_sink: Arc<Mutex<Box<dyn Write + Send>>>,
    effective_version: &str,
    hooks: ProcessHooks,
) -> Result<(), String> {
    match cmd {
        args::Command::Version => {
            writeln!(stdout, "mnemon-horizon version {effective_version}")
                .map_err(|e| e.to_string())
        }
        args::Command::Help(text) => write!(stdout, "{text}").map_err(|e| e.to_string()),
        args::Command::AdminTokenGenerate => {
            let b = horizon_workspace::tokens::random_bytes::<32>();
            writeln!(stdout, "{}", hex::encode(b)).map_err(|e| e.to_string())
        }
        args::Command::Serve(ref serve_args) => {
            serve::run_serve(
                cancel,
                serve_args,
                stdin,
                log_sink,
                effective_version,
                hooks,
            )
            .await
        }
        args::Command::Write(ref write_args) => {
            client::run_write(write_args, &mut stdin, stdout).await
        }
        args::Command::Consolidate(ref cons_args) => {
            client::run_consolidate(cons_args, stdout).await
        }
        args::Command::Search(ref search_args) => {
            client::run_search(search_args, stdout).await
        }
        args::Command::Resolve(ref resolve_args) => {
            client::run_resolve(resolve_args, stdout).await
        }
        args::Command::OpGet(ref op_get_args) => {
            client::run_op_get(op_get_args, stdout).await
        }
        args::Command::OpLast(ref op_last_args) => {
            client::run_op_last(op_last_args, stdout).await
        }
        args::Command::AdminTokenIssue(ref issue_args) => {
            client::run_admin_token_issue(issue_args, stdout).await
        }
        args::Command::AdminTokenList(ref admin_flags) => {
            client::run_admin_token_list(admin_flags, stdout).await
        }
        args::Command::AdminTokenRevoke(ref revoke_args) => {
            client::run_admin_token_revoke(revoke_args, stdout).await
        }
        args::Command::AdminStatus(ref admin_flags) => {
            client::run_admin_status(admin_flags, stdout).await
        }
        args::Command::StorageVerify(ref st_args) => {
            storage::run_storage_verify(st_args, stdout)
        }
        args::Command::StorageMigrate(ref st_args) => {
            storage::run_storage_migrate(st_args, stdout)
        }
    }
}

pub async fn execute_command_async<R: Read + Send + 'static>(
    cancel: CancelToken,
    args: &[String],
    stdin: R,
    stdout: &mut (dyn Write + Send),
    log_sink: Arc<Mutex<Box<dyn Write + Send>>>,
    build_version: &str,
    hooks: ProcessHooks,
) -> Result<(), String> {
    let effective_version = if build_version.trim().is_empty() {
        default_build_version()
    } else {
        build_version.trim().to_string()
    };
    let cmd = args::parse_cli(args)?;
    dispatch_parsed_command_async(
        cmd,
        cancel,
        stdin,
        stdout,
        log_sink,
        &effective_version,
        hooks,
    )
    .await
}

/// Dispatches CLI commands choosing the lightest execution mode:
/// - Purely synchronous commands (`version`, `help`, `admin token generate`,
///   `storage verify`, `storage migrate`) run with zero Tokio runtime.
/// - One-shot client / `--local` commands run on a single-threaded `current_thread`
///   Tokio runtime (zero OS worker thread spawns).
/// - Long-lived `serve` runs on a `multi_thread` Tokio runtime.
pub fn execute_command_blocking<R: Read + Send + 'static>(
    cancel: CancelToken,
    args: &[String],
    stdin: R,
    stdout: &mut (dyn Write + Send),
    log_sink: Arc<Mutex<Box<dyn Write + Send>>>,
    build_version: &str,
    hooks: ProcessHooks,
) -> Result<(), String> {
    let effective_version = if build_version.trim().is_empty() {
        default_build_version()
    } else {
        build_version.trim().to_string()
    };
    let cmd = args::parse_cli(args)?;
    match cmd {
        args::Command::Version => {
            writeln!(stdout, "mnemon-horizon version {effective_version}")
                .map_err(|e| e.to_string())
        }
        args::Command::Help(text) => write!(stdout, "{text}").map_err(|e| e.to_string()),
        args::Command::AdminTokenGenerate => {
            let b = horizon_workspace::tokens::random_bytes::<32>();
            writeln!(stdout, "{}", hex::encode(b)).map_err(|e| e.to_string())
        }
        args::Command::StorageVerify(ref st_args) => {
            storage::run_storage_verify(st_args, stdout)
        }
        args::Command::StorageMigrate(ref st_args) => {
            storage::run_storage_migrate(st_args, stdout)
        }
        args::Command::Serve(_) => {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .map_err(|_| "failed to initialize tokio runtime".to_string())?;
            rt.block_on(dispatch_parsed_command_async(
                cmd,
                cancel,
                stdin,
                stdout,
                log_sink,
                &effective_version,
                hooks,
            ))
        }
        _ => {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|_| "failed to initialize tokio runtime".to_string())?;
            rt.block_on(dispatch_parsed_command_async(
                cmd,
                cancel,
                stdin,
                stdout,
                log_sink,
                &effective_version,
                hooks,
            ))
        }
    }
}

pub async fn execute_standalone_async<R: Read + Send + 'static>(
    cancel: CancelToken,
    args: &[String],
    stdin: R,
    stdout: &mut (dyn Write + Send),
    stderr: &mut (dyn Write + Send),
    build_version: &str,
) -> i32 {
    execute_with_hooks_async(
        cancel,
        args,
        stdin,
        stdout,
        stderr,
        build_version,
        ProcessHooks::default(),
    )
    .await
}

pub async fn execute_with_hooks_async<R: Read + Send + 'static>(
    cancel: CancelToken,
    args: &[String],
    stdin: R,
    stdout: &mut (dyn Write + Send),
    stderr: &mut (dyn Write + Send),
    build_version: &str,
    hooks: ProcessHooks,
) -> i32 {
    let log_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let sink: Box<dyn Write + Send> = Box::new(SharedVecWriter {
        buf: Arc::clone(&log_buf),
    });
    let log_sink = Arc::new(Mutex::new(sink));

    let res = execute_command_async(
        cancel,
        args,
        stdin,
        stdout,
        log_sink,
        build_version,
        hooks,
    )
    .await;

    let captured = log_buf.lock().clone();
    if !captured.is_empty() {
        let _ = stderr.write_all(&captured);
    }

    match res {
        Ok(()) => 0,
        Err(err) => {
            if !err.is_empty() {
                let _ = writeln!(stderr, "{err}");
            }
            1
        }
    }
}

pub fn execute_with_hooks_blocking<R: Read + Send + 'static>(
    cancel: CancelToken,
    args: &[String],
    stdin: R,
    stdout: &mut (dyn Write + Send),
    stderr: &mut (dyn Write + Send),
    build_version: &str,
    hooks: ProcessHooks,
) -> i32 {
    let log_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let sink: Box<dyn Write + Send> = Box::new(SharedVecWriter {
        buf: Arc::clone(&log_buf),
    });
    let log_sink = Arc::new(Mutex::new(sink));

    let res = execute_command_blocking(
        cancel,
        args,
        stdin,
        stdout,
        log_sink,
        build_version,
        hooks,
    );

    let captured = log_buf.lock().clone();
    if !captured.is_empty() {
        let _ = stderr.write_all(&captured);
    }

    match res {
        Ok(()) => 0,
        Err(err) => {
            if !err.is_empty() {
                let _ = writeln!(stderr, "{err}");
            }
            1
        }
    }
}

pub fn execute_standalone<R: Read + Send + 'static>(
    cancel: CancelToken,
    args: &[String],
    stdin: R,
    stdout: &mut (dyn Write + Send),
    stderr: &mut (dyn Write + Send),
    build_version: &str,
) -> i32 {
    execute_with_hooks_blocking(
        cancel,
        args,
        stdin,
        stdout,
        stderr,
        build_version,
        ProcessHooks::default(),
    )
}
