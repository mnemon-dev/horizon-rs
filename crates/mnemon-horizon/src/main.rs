use std::io::Write;
use std::sync::Arc;

use mnemon_horizon::{
    default_build_version, execute_command_async, CancelToken, ProcessHooks,
};
use parking_lot::Mutex;

#[tokio::main]
async fn main() {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let version = default_build_version();
    let cancel = CancelToken::new();
    let mut hooks = ProcessHooks::default();
    hooks.handle_os_signals = true;

    let sink: Box<dyn Write + Send> = Box::new(std::io::stderr());
    let log_sink = Arc::new(Mutex::new(sink));
    let mut stdout = std::io::stdout();

    if let Err(err) = execute_command_async(
        cancel,
        &raw_args,
        std::io::stdin(),
        &mut stdout,
        log_sink,
        &version,
        hooks,
    )
    .await
    {
        if !err.is_empty() {
            eprintln!("{err}");
        }
        std::process::exit(1);
    }
}
