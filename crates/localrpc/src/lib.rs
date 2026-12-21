//! Bounded local NDJSON Unix-domain socket transport (`internal/localrpc`).
//! It has no storage or policy.

use anyhow::{anyhow, Result};
use serde_json::Value;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::Notify;

#[cfg(unix)]
use parking_lot::Mutex;
#[cfg(unix)]
use serde_json::json;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
#[cfg(unix)]
use std::os::unix::net::UnixListener as StdUnixListener;
#[cfg(unix)]
use std::time::Duration;
#[cfg(unix)]
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
#[cfg(unix)]
use tokio::net::{UnixListener, UnixStream};
#[cfg(unix)]
use tokio::sync::Semaphore;

#[cfg(unix)]
const INITIAL_READ_BUF: usize = 64 << 10;
#[cfg(unix)]
const MAX_FRAME_BYTES: usize = 2usize << 30; // 2 GiB bound matching Go's `scanner.Buffer(..., 2<<30)`
#[cfg(unix)]
const MAX_CONCURRENT_CONNS: usize = 16;
#[cfg(unix)]
const READ_DEADLINE: Duration = Duration::from_secs(5 * 60);
#[cfg(unix)]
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

#[cfg(not(unix))]
pub struct Server {
    path: PathBuf,
    closed: AtomicBool,
}

#[cfg(not(unix))]
pub fn listen(path: impl AsRef<Path>) -> Result<Server> {
    Server::listen(path)
}

#[cfg(not(unix))]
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
        Err(anyhow!(
            "unix domain sockets are not supported on {}",
            std::env::consts::OS
        ))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn close(&self) -> Result<()> {
        self.closed.store(true, Ordering::SeqCst);
        Ok(())
    }

    pub fn serve<H>(&self, cancel: &CancelToken, _handler: H) -> Result<()>
    where
        H: Fn(&CancelToken, &[u8]) -> Result<Value> + Send + Sync + 'static,
    {
        if self.closed.load(Ordering::SeqCst) && !cancel.is_cancelled() {
            return Err(anyhow!("use of closed network connection"));
        }
        Ok(())
    }

    pub async fn serve_async<H>(&self, cancel: &CancelToken, _handler: H) -> Result<()>
    where
        H: Fn(&CancelToken, &[u8]) -> Result<Value> + Send + Sync + 'static,
    {
        if self.closed.load(Ordering::SeqCst) && !cancel.is_cancelled() {
            return Err(anyhow!("use of closed network connection"));
        }
        Ok(())
    }
}

/// Bounded local NDJSON Unix socket server.
#[cfg(unix)]
pub struct Server {
    path: PathBuf,
    listener: Mutex<Option<StdUnixListener>>,
    close_token: CancelToken,
    unlinked: Arc<AtomicBool>,
}

#[cfg(unix)]
fn unlink_once(path: &Path, unlinked: &AtomicBool) {
    if !unlinked.swap(true, Ordering::SeqCst) {
        let _ = fs::remove_file(path);
    }
}

/// Listen creates and binds a Unix domain socket at `path` with mode `0600`.
/// Fails if `path` is empty or already exists (via `lstat` / `symlink_metadata`).
#[cfg(unix)]
pub fn listen(path: impl AsRef<Path>) -> Result<Server> {
    Server::listen(path)
}

#[cfg(unix)]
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
        if let Err(err) = listener.set_nonblocking(true) {
            drop(listener);
            let _ = fs::remove_file(path_ref);
            return Err(err.into());
        }
        Ok(Server {
            path: path_ref.to_path_buf(),
            listener: Mutex::new(Some(listener)),
            close_token: CancelToken::new(),
            unlinked: Arc::new(AtomicBool::new(false)),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn close(&self) -> Result<()> {
        self.close_token.cancel();
        let _ = self.listener.lock().take();
        unlink_once(&self.path, &self.unlinked);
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
            None => {
                if cancel.is_cancelled() {
                    return Ok(());
                }
                return Err(anyhow!("use of closed network connection"));
            }
        };
        let cancel = cancel.clone();
        let close_token = self.close_token.clone();
        let path = self.path.clone();
        let unlinked = Arc::clone(&self.unlinked);
        let handler: Arc<HandlerFn> = Arc::new(handler);

        std::thread::scope(|s| {
            s.spawn(move || {
                let rt = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()?;
                rt.block_on(serve_loop(
                    std_listener,
                    path,
                    unlinked,
                    cancel,
                    close_token,
                    handler,
                ))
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
            None => {
                if cancel.is_cancelled() {
                    return Ok(());
                }
                return Err(anyhow!("use of closed network connection"));
            }
        };
        let handler: Arc<HandlerFn> = Arc::new(handler);
        serve_loop(
            std_listener,
            self.path.clone(),
            Arc::clone(&self.unlinked),
            cancel.clone(),
            self.close_token.clone(),
            handler,
        )
        .await
    }
}

#[cfg(unix)]
impl Drop for Server {
    fn drop(&mut self) {
        self.close_token.cancel();
        let _ = self.listener.lock().take();
        unlink_once(&self.path, &self.unlinked);
    }
}

#[cfg(unix)]
async fn serve_loop(
    std_listener: StdUnixListener,
    path: PathBuf,
    unlinked: Arc<AtomicBool>,
    cancel: CancelToken,
    close_token: CancelToken,
    handler: Arc<HandlerFn>,
) -> Result<()> {
    let listener = UnixListener::from_std(std_listener)?;
    let slots = Arc::new(Semaphore::new(MAX_CONCURRENT_CONNS));
    let serve_cancel = CancelToken::new();
    if cancel.is_cancelled() || close_token.is_cancelled() {
        serve_cancel.cancel();
    }
    let watch_caller = cancel.clone();
    let watch_close = close_token.clone();
    let watch_serve = serve_cancel.clone();
    let watcher = tokio::spawn(async move {
        tokio::select! {
            _ = watch_caller.cancelled() => {}
            _ = watch_close.cancelled() => {}
            _ = watch_serve.cancelled() => {}
        }
        watch_serve.cancel();
    });

    let mut workers = tokio::task::JoinSet::new();

    let result = loop {
        let permit = tokio::select! {
            _ = cancel.cancelled() => break Ok(()),
            _ = close_token.cancelled() => {
                if cancel.is_cancelled() {
                    break Ok(());
                }
                break Err(anyhow!("use of closed network connection"));
            }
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
                if cancel.is_cancelled() {
                    break Ok(());
                }
                break Err(anyhow!("use of closed network connection"));
            }
            res = listener.accept() => res,
        };

        match accepted {
            Ok((stream, _addr)) => {
                let handler = Arc::clone(&handler);
                let worker_cancel = serve_cancel.clone();
                workers.spawn(async move {
                    let _permit = permit;
                    serve_connection(stream, worker_cancel, handler).await;
                });
            }
            Err(err) => {
                drop(permit);
                if cancel.is_cancelled() {
                    break Ok(());
                }
                break Err(err.into());
            }
        }
    };

    serve_cancel.cancel();
    drop(listener);
    unlink_once(&path, &unlinked);
    let _ = watcher.await;
    while workers.join_next().await.is_some() {}
    result
}

#[cfg(unix)]
async fn serve_connection(
    stream: UnixStream,
    serve_cancel: CancelToken,
    handler: Arc<HandlerFn>,
) {
    let (read_half, mut write_half) = stream.into_split();
    let mut reader = BufReader::with_capacity(INITIAL_READ_BUF, read_half);
    let mut buf = Vec::with_capacity(4096);

    loop {
        if serve_cancel.is_cancelled() {
            return;
        }
        buf.clear();

        let read_res = tokio::select! {
            _ = serve_cancel.cancelled() => return,
            res = tokio::time::timeout(READ_DEADLINE, read_bounded_line(&mut reader, &mut buf, MAX_FRAME_BYTES)) => res,
        };

        let got_line = matches!(read_res, Ok(Ok(true)));
        if !got_line {
            return;
        }

        if buf.last() == Some(&b'\n') {
            buf.pop();
        }
        if buf.last() == Some(&b'\r') {
            buf.pop();
        }

        let req_bytes = buf.clone();
        let handler_ref = Arc::clone(&handler);
        let handler_cancel = serve_cancel.clone();
        let response_val = match tokio::task::spawn_blocking(move || {
            handler_ref(&handler_cancel, &req_bytes)
        })
        .await
        {
            Ok(Ok(val)) => val,
            Ok(Err(err)) => json!({ "error": err.to_string() }),
            Err(join_err) => json!({ "error": format!("handler panicked: {join_err}") }),
        };

        if serve_cancel.is_cancelled() {
            return;
        }

        let mut encoded = match serde_json::to_vec(&response_val) {
            Ok(v) => v,
            Err(err) => serde_json::to_vec(&json!({ "error": err.to_string() }))
                .unwrap_or_else(|_| b"{\"error\":\"encode error\"}".to_vec()),
        };
        encoded.push(b'\n');

        let write_res = tokio::select! {
            _ = serve_cancel.cancelled() => return,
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

#[cfg(unix)]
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

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader as StdBufReader, Write};
    use std::os::unix::net::UnixStream as StdUnixStream;

    fn short_temp_dir(tag: &str) -> PathBuf {
        static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);
        let base = if Path::new("/tmp").is_dir() {
            PathBuf::from("/tmp")
        } else {
            std::env::temp_dir()
        };
        let dir = base.join(format!(
            "lrpc-{}-{}-{}",
            tag,
            std::process::id(),
            SEQ.fetch_add(1, Ordering::SeqCst)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_localrpc_listen_serve_and_cancel() {
        let dir = short_temp_dir("a");
        let sock = dir.join("r.sock");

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
        // Socket file is unlinked automatically when serve exits, so re-listening succeeds.
        assert!(!sock.exists());
        let relistened = listen(&sock).unwrap();
        relistened.close().unwrap();
        assert!(!sock.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_localrpc_close_cancels_handler_and_returns_err() {
        let dir = short_temp_dir("b");
        let sock = dir.join("c.sock");

        let server = Arc::new(listen(&sock).unwrap());
        let caller_cancel = CancelToken::new();
        let srv_ref = Arc::clone(&server);
        let srv_cancel = caller_cancel.clone();

        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (cancelled_tx, cancelled_rx) = std::sync::mpsc::sync_channel(1);

        let handle = std::thread::spawn(move || {
            srv_ref.serve(&srv_cancel, move |ctx, _raw| {
                let _ = entered_tx.send(());
                let deadline = std::time::Instant::now() + Duration::from_secs(5);
                while !ctx.is_cancelled() && std::time::Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(2));
                }
                let _ = cancelled_tx.send(ctx.is_cancelled());
                Ok(json!({ "done": true }))
            })
        });

        let mut client = StdUnixStream::connect(&sock).unwrap();
        client.write_all(b"{\"op\":\"hold\"}\n").unwrap();
        entered_rx.recv_timeout(Duration::from_secs(3)).unwrap();

        // Closing the server while serve() is active with uncancelled caller token:
        // 1) cancels the in-flight handler's child CancelToken
        // 2) unlinks the socket path
        // 3) causes serve() to return Err (not Ok)
        server.close().unwrap();
        assert!(cancelled_rx.recv_timeout(Duration::from_secs(3)).unwrap());
        let serve_res = handle.join().unwrap();
        assert!(serve_res.is_err(), "serve() stopped by close() must return Err");
        assert!(!caller_cancel.is_cancelled());
        assert!(!sock.exists());

        // Re-listening on the same socket path succeeds immediately.
        let again = listen(&sock).unwrap();
        again.close().unwrap();
        assert!(!sock.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_localrpc_drop_cr_and_16_connection_slot_cap() {
        let dir = short_temp_dir("c");
        let sock = dir.join("s.sock");

        let server = listen(&sock).unwrap();
        let cancel = CancelToken::new();
        let srv_cancel = cancel.clone();
        let active = Arc::new( std::sync::atomic::AtomicUsize::new(0));
        let peak = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let active_h = Arc::clone(&active);
        let peak_h = Arc::clone(&peak);

        let handle = std::thread::spawn(move || {
            server.serve(&srv_cancel, move |_ctx, raw| {
                let cur = active_h.fetch_add(1, Ordering::SeqCst) + 1;
                peak_h.fetch_max(cur, Ordering::SeqCst);
                let out = json!({
                    "raw_len": raw.len(),
                    "ends_with_cr": raw.last() == Some(&b'\r'),
                });
                active_h.fetch_sub(1, Ordering::SeqCst);
                Ok(out)
            })
        });

        // 1) Verify Go `bufio.ScanLines` dropCR semantics: "\r\r\n" drops \n and ONE \r, keeping the other \r!
        {
            let mut c = StdUnixStream::connect(&sock).unwrap();
            c.write_all(b"{\"x\":1}\r\r\n").unwrap();
            let mut r = StdBufReader::new(c);
            let mut line = String::new();
            r.read_line(&mut line).unwrap();
            let v: Value = serde_json::from_str(&line).unwrap();
            assert_eq!(v["raw_len"], json!(8)); // `{"x":1}\r` = 8 bytes
            assert_eq!(v["ends_with_cr"], json!(true));
        }

        // 2) Verify 16-connection concurrency slot cap: hold 16 open connections, 17th queues until one closes.
        let mut held_conns = Vec::new();
        for _ in 0..MAX_CONCURRENT_CONNS {
            let mut c = StdUnixStream::connect(&sock).unwrap();
            c.write_all(b"{}\n").unwrap();
            let mut r = StdBufReader::new(c.try_clone().unwrap());
            let mut line = String::new();
            r.read_line(&mut line).unwrap();
            held_conns.push(c);
        }

        let sock_17 = sock.clone();
        let (tx17, rx17) = std::sync::mpsc::sync_channel(1);
        let t17 = std::thread::spawn(move || {
            let mut c17 = StdUnixStream::connect(&sock_17).unwrap();
            c17.write_all(b"abc\r\n").unwrap();
            let mut r17 = StdBufReader::new(c17);
            let mut line = String::new();
            r17.read_line(&mut line).unwrap();
            let v: Value = serde_json::from_str(&line).unwrap();
            let _ = tx17.send(v);
        });

        // While all 16 connections remain open, the 17th connection cannot be accepted/served yet.
        assert!(rx17.recv_timeout(Duration::from_millis(80)).is_err());

        // Dropping one of the 16 connections frees a slot and lets the 17th complete immediately!
        drop(held_conns.pop());
        let v17 = rx17.recv_timeout(Duration::from_secs(3)).unwrap();
        assert_eq!(v17["raw_len"], json!(3)); // `abc` (`\r\n` stripped)
        assert_eq!(v17["ends_with_cr"], json!(false));
        t17.join().unwrap();

        drop(held_conns);
        assert!(peak.load(Ordering::SeqCst) <= MAX_CONCURRENT_CONNS);

        cancel.cancel();
        handle.join().unwrap().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }
}
