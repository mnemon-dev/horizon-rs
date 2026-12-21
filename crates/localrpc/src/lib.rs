//! Bounded local NDJSON Unix-domain socket transport (`internal/localrpc`).
//! It has no storage or policy.

use anyhow::{anyhow, Result};
use parking_lot::Mutex;
use serde_json::{json, Value};
use std::fs;
use std::io::ErrorKind;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixListener as StdUnixListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{Notify, Semaphore};

const INITIAL_READ_BUF: usize = 64 << 10;
const MAX_FRAME_BYTES: usize = 2usize << 30; // 2 GiB bound matching Go's `scanner.Buffer(..., 2<<30)`
const MAX_CONCURRENT_CONNS: usize = 16;
const READ_DEADLINE: Duration = Duration::from_secs(5 * 60);
const WRITE_DEADLINE: Duration = Duration::from_secs(31 * 60);

/// Cooperative cancellation token usable from both sync and async callers.
#[derive(Clone, Default)]
pub struct CancelToken {
    inner: Arc<CancelInner>,
}

#[derive(Default)]
struct CancelInner {
    cancelled: AtomicBool,
    notify: Notify,
}

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        if !self.inner.cancelled.swap(true, Ordering::SeqCst) {
            self.inner.notify.notify_waiters();
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.inner.cancelled.load(Ordering::SeqCst)
    }

    pub async fn cancelled(&self) {
        let notified = self.inner.notify.notified();
        if self.is_cancelled() {
            return;
        }
        notified.await;
    }
}

pub type HandlerFn = dyn Fn(&CancelToken, &[u8]) -> Result<Value> + Send + Sync;

/// Bounded local NDJSON Unix socket server.
pub struct Server {
    path: PathBuf,
    listener: Mutex<Option<StdUnixListener>>,
    close_token: CancelToken,
}

/// Listen creates and binds a Unix domain socket at `path` with mode `0600`.
/// Fails if `path` is empty or already exists (via `lstat` / `symlink_metadata`).
pub fn listen(path: impl AsRef<Path>) -> Result<Server> {
    Server::listen(path)
}

impl Server {
    pub fn listen(path: impl AsRef<Path>) -> Result<Server> {
        let path_ref = path.as_ref();
        if path_ref.as_os_str().is_empty() {
            return Err(anyhow!("socket path is required"));
        }
        match fs::symlink_metadata(path_ref) {
            Ok(_) => {
                return Err(anyhow!(
                    "socket path already exists: {}",
                    path_ref.display()
                ));
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        let listener = StdUnixListener::bind(path_ref)?;
        if let Err(err) = fs::set_permissions(path_ref, fs::Permissions::from_mode(0o600)) {
            drop(listener);
            let _ = fs::remove_file(path_ref);
            return Err(err.into());
        }
        listener.set_nonblocking(true)?;
        Ok(Server {
            path: path_ref.to_path_buf(),
            listener: Mutex::new(Some(listener)),
            close_token: CancelToken::new(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn close(&self) -> Result<()> {
        self.close_token.cancel();
        let _ = self.listener.lock().take();
        Ok(())
    }

    /// Synchronously runs the NDJSON server until `cancel` is cancelled or `close()` is called.
    /// Safe to invoke from both plain OS threads and inside an outer Tokio runtime.
    pub fn serve<H>(&self, cancel: &CancelToken, handler: H) -> Result<()>
    where
        H: Fn(&CancelToken, &[u8]) -> Result<Value> + Send + Sync + 'static,
    {
        let std_listener = match self.listener.lock().take() {
            Some(l) => l,
            None => return Ok(()),
        };
        let cancel = cancel.clone();
        let close_token = self.close_token.clone();
        let handler: Arc<HandlerFn> = Arc::new(handler);

        std::thread::scope(|s| {
            s.spawn(move || {
                let rt = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()?;
                rt.block_on(serve_loop(std_listener, cancel, close_token, handler))
            })
            .join()
            .unwrap_or_else(|_| Err(anyhow!("localrpc server thread panicked")))
        })
    }

    /// Async entry point matching `serve`.
    pub async fn serve_async<H>(&self, cancel: &CancelToken, handler: H) -> Result<()>
    where
        H: Fn(&CancelToken, &[u8]) -> Result<Value> + Send + Sync + 'static,
    {
        let std_listener = match self.listener.lock().take() {
            Some(l) => l,
            None => return Ok(()),
        };
        let handler: Arc<HandlerFn> = Arc::new(handler);
        serve_loop(
            std_listener,
            cancel.clone(),
            self.close_token.clone(),
            handler,
        )
        .await
    }
}

async fn serve_loop(
    std_listener: StdUnixListener,
    cancel: CancelToken,
    close_token: CancelToken,
    handler: Arc<HandlerFn>,
) -> Result<()> {
    let listener = UnixListener::from_std(std_listener)?;
    let slots = Arc::new(Semaphore::new(MAX_CONCURRENT_CONNS));
    let conn_cancel = CancelToken::new();
    let mut workers = tokio::task::JoinSet::new();

    let result = loop {
        let permit = tokio::select! {
            _ = cancel.cancelled() => break Ok(()),
            _ = close_token.cancelled() => break Ok(()),
            res = Arc::clone(&slots).acquire_owned() => match res {
                Ok(p) => p,
                Err(_) => break Ok(()),
            },
        };

        let accepted = tokio::select! {
            _ = cancel.cancelled() => {
                drop(permit);
                break Ok(());
            }
            _ = close_token.cancelled() => {
                drop(permit);
                break Ok(());
            }
            res = listener.accept() => res,
        };

        match accepted {
            Ok((stream, _addr)) => {
                let handler = Arc::clone(&handler);
                let worker_cancel = conn_cancel.clone();
                let caller_cancel = cancel.clone();
                workers.spawn(async move {
                    let _permit = permit;
                    serve_connection(stream, caller_cancel, worker_cancel, handler).await;
                });
            }
            Err(err) => {
                drop(permit);
                if cancel.is_cancelled() || close_token.is_cancelled() {
                    break Ok(());
                }
                break Err(err.into());
            }
        }
    };

    conn_cancel.cancel();
    drop(listener);
    while workers.join_next().await.is_some() {}
    result
}

async fn serve_connection(
    stream: UnixStream,
    caller_cancel: CancelToken,
    conn_cancel: CancelToken,
    handler: Arc<HandlerFn>,
) {
    let (read_half, mut write_half) = stream.into_split();
    let mut reader = BufReader::with_capacity(INITIAL_READ_BUF, read_half);
    let mut buf = Vec::with_capacity(4096);

    loop {
        if caller_cancel.is_cancelled() || conn_cancel.is_cancelled() {
            return;
        }
        buf.clear();

        let read_res = tokio::select! {
            _ = caller_cancel.cancelled() => return,
            _ = conn_cancel.cancelled() => return,
            res = tokio::time::timeout(READ_DEADLINE, read_bounded_line(&mut reader, &mut buf, MAX_FRAME_BYTES)) => res,
        };

        let got_line = match read_res {
            Ok(Ok(true)) => true,
            _ => false,
        };
        if !got_line {
            return;
        }

        while matches!(buf.last(), Some(b'\n' | b'\r')) {
            buf.pop();
        }

        let req_bytes = buf.clone();
        let handler_ref = Arc::clone(&handler);
        let handler_cancel = caller_cancel.clone();
        let response_val = match tokio::task::spawn_blocking(move || {
            handler_ref(&handler_cancel, &req_bytes)
        })
        .await
        {
            Ok(Ok(val)) => val,
            Ok(Err(err)) => json!({ "error": err.to_string() }),
            Err(join_err) => json!({ "error": format!("handler panicked: {join_err}") }),
        };

        let mut encoded = match serde_json::to_vec(&response_val) {
            Ok(v) => v,
            Err(err) => serde_json::to_vec(&json!({ "error": err.to_string() }))
                .unwrap_or_else(|_| b"{\"error\":\"encode error\"}".to_vec()),
        };
        encoded.push(b'\n');

        let write_res = tokio::select! {
            _ = conn_cancel.cancelled() => return,
            res = tokio::time::timeout(WRITE_DEADLINE, async {
                write_half.write_all(&encoded).await?;
                write_half.flush().await
            }) => res,
        };
        if !matches!(write_res, Ok(Ok(()))) {
            return;
        }
    }
}

async fn read_bounded_line<R: AsyncBufReadExt + Unpin>(
    reader: &mut R,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> std::io::Result<bool> {
    let mut total = 0usize;
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            return Ok(total > 0);
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if total + take > max_bytes {
                return Err(std::io::Error::new(
                    ErrorKind::InvalidData,
                    "bufio.Scanner: token too long",
                ));
            }
            out.extend_from_slice(&available[..take]);
            reader.consume(take);
            return Ok(true);
        }
        let len = available.len();
        if total + len > max_bytes {
            return Err(std::io::Error::new(
                ErrorKind::InvalidData,
                "bufio.Scanner: token too long",
            ));
        }
        out.extend_from_slice(available);
        total += len;
        reader.consume(len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader as StdBufReader, Write};
    use std::os::unix::net::UnixStream as StdUnixStream;

    #[test]
    fn test_localrpc_listen_serve_and_cancel() {
        let dir = std::env::temp_dir().join(format!(
            "localrpc-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("rpc.sock");

        assert!(listen("").is_err());

        let server = listen(&sock).unwrap();
        // Existing socket path must be rejected
        assert!(listen(&sock).is_err());

        // Permissions must be 0600
        let mode = fs::symlink_metadata(&sock).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        let cancel = CancelToken::new();
        let server_cancel = cancel.clone();
        let handle = std::thread::spawn(move || {
            server.serve(&server_cancel, |_ctx, raw| {
                let v: Value = serde_json::from_slice(raw)?;
                if v.get("fail").and_then(|b| b.as_bool()) == Some(true) {
                    return Err(anyhow!("boom"));
                }
                Ok(json!({ "echo": v }))
            })
        });

        let mut client = StdUnixStream::connect(&sock).unwrap();
        client.write_all(b"{\"hello\":\"world\"}\n").unwrap();
        let mut reader = StdBufReader::new(client.try_clone().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let parsed: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(parsed, json!({ "echo": { "hello": "world" } }));

        line.clear();
        client.write_all(b"{\"fail\":true}\n").unwrap();
        reader.read_line(&mut line).unwrap();
        let parsed_err: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(parsed_err, json!({ "error": "boom" }));

        cancel.cancel();
        handle.join().unwrap().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }
}
