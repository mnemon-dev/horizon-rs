use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use chrono::Utc;
use horizon_api::{CancelToken, ConsolidationMode, Server as ApiServer, ServerConfig};
use horizon_llm::CallContext;
use horizon_workspace::{
    default_data_root, resolve_memory_config, LogFormat, LogLevel,
};
use parking_lot::Mutex;
use tokio::net::TcpListener;

use crate::args::ServeArgs;
use crate::listen_guard::{check_listen, listen_token, ADMIN_LISTENER_SPEC};
use crate::local_exec::abs_clean_path;
use crate::lock::lock_data_root;
use crate::systemd::{
    sd_notify, sd_watchdog_enabled, MIN_WATCHDOG_INTERVAL, SD_NOTIFY_READY, SD_NOTIFY_STOPPING,
    SD_NOTIFY_WATCHDOG,
};

pub type SdNotifyFn = Arc<dyn Fn(&str) -> Result<(), String> + Send + Sync>;

#[derive(Clone)]
pub struct ProcessHooks {
    pub shutdown_grace: Duration,
    pub cancel_grace: Duration,
    pub settle_grace: Duration,
    pub admin_retry: Duration,
    pub sd_notify: SdNotifyFn,
    pub watchdog_override: Option<Duration>,
    pub handle_os_signals: bool,
}

impl Default for ProcessHooks {
    fn default() -> Self {
        Self {
            shutdown_grace: Duration::from_secs(30),
            cancel_grace: Duration::from_secs(5),
            settle_grace: Duration::from_secs(5),
            admin_retry: Duration::from_secs(5),
            sd_notify: Arc::new(sd_notify),
            watchdog_override: None,
            handle_os_signals: false,
        }
    }
}

struct ParsedServeOptions {
    listen: String,
    admin_listen: String,
    data_root: PathBuf,
    memory_config: String,
    key_env: String,
    log_format: LogFormat,
    admin_token: String,
    log_dir: Option<PathBuf>,
    mode: String,
    mode_explicit: bool,
    consolidation: ConsolidationMode,
    workers: usize,
    max_open_stores: usize,
    max_adds: usize,
    max_searches: usize,
    search_timeout: Duration,
    optional_auth_key: bool,
    exit_on_stdin_eof: bool,
}

fn parse_consolidation(raw: &str) -> Result<ConsolidationMode, String> {
    match raw {
        "off" => Ok(ConsolidationMode::Off),
        "on-add" => Ok(ConsolidationMode::OnAdd),
        "background" => Ok(ConsolidationMode::Background),
        other => Err(format!(
            "--consolidate must be off, on-add or background, not {other:?}"
        )),
    }
}

fn parse_serve_flags(args: &ServeArgs) -> Result<ParsedServeOptions, String> {
    let mode_val = args.mode.trim();
    if !mode_val.is_empty() && mode_val != "full" && mode_val != "lite" {
        return Err(format!("--mode must be full or lite, not {mode_val:?}"));
    }
    if args.lite && mode_val == "full" {
        return Err("contradictory flags: cannot set both --lite and --mode full".to_string());
    }
    if args.lite_changed && !args.lite && mode_val == "lite" {
        return Err("contradictory flags: cannot set --lite=false with --mode lite".to_string());
    }
    let (mode, mode_explicit) = if args.lite {
        ("lite".to_string(), true)
    } else if args.mode_changed {
        (mode_val.to_string(), true)
    } else {
        (String::new(), false)
    };

    let data_root = if args.data_root.trim().is_empty() {
        default_data_root()?
    } else {
        abs_clean_path(&args.data_root)?
    };

    let consolidation = parse_consolidation(&args.consolidate)?;
    if args.max_open_stores < 1 {
        return Err("--max-open-stores must be at least 1".to_string());
    }
    if args.search_timeout < Duration::from_secs(5)
        || args.search_timeout > Duration::from_secs(60 * 60)
    {
        return Err("--search-timeout must be between 5s and 60m".to_string());
    }
    if args.auth_key_env.is_empty() && !args.optional_auth_key {
        return Err("--auth-key-env must name an environment variable".to_string());
    }
    if args.consolidation_workers < 1 {
        return Err("--consolidation-workers must be at least 1".to_string());
    }
    if args.max_concurrent_adds < 0 {
        return Err("--max-concurrent-adds must not be negative".to_string());
    }
    if args.max_concurrent_searches < 0 {
        return Err("--max-concurrent-searches must not be negative".to_string());
    }
    let log_format = match args.log_format.as_str() {
        "text" => LogFormat::Text,
        "json" => LogFormat::Json,
        other => return Err(format!("--log-format must be text or json, not {other:?}")),
    };
    let log_dir = if args.log_dir.is_empty() {
        None
    } else {
        let p = Path::new(&args.log_dir);
        if !p.is_absolute() {
            return Err("--log-dir must be an absolute path".to_string());
        }
        Some(p.to_path_buf())
    };

    if !args.admin_token_env.is_empty() && args.admin_token_env == args.auth_key_env {
        return Err(format!(
            "--admin-token-env names ${}, which --auth-key-env names too: the admin token and the API key must be two secrets, in two variables",
            args.admin_token_env
        ));
    }
    let admin_token = listen_token(&ADMIN_LISTENER_SPEC, &args.admin_token_env)?;
    check_listen(
        &ADMIN_LISTENER_SPEC,
        &args.admin_listen,
        !admin_token.is_empty(),
    )?;

    Ok(ParsedServeOptions {
        listen: args.listen.clone(),
        admin_listen: args.admin_listen.clone(),
        data_root,
        memory_config: args.memory_config.clone(),
        key_env: args.auth_key_env.clone(),
        log_format,
        admin_token,
        log_dir,
        mode,
        mode_explicit,
        consolidation,
        workers: args.consolidation_workers as usize,
        max_open_stores: args.max_open_stores as usize,
        max_adds: args.max_concurrent_adds as usize,
        max_searches: args.max_concurrent_searches as usize,
        search_timeout: args.search_timeout,
        optional_auth_key: args.optional_auth_key,
        exit_on_stdin_eof: args.exit_on_stdin_eof,
    })
}

fn request_count(n: i64) -> String {
    if n == 1 {
        "1 request".to_string()
    } else {
        format!("{n} requests")
    }
}

async fn check_server_live(srv: &ApiServer, interval: Duration) -> Result<(), String> {
    let req = Request::builder()
        .method(Method::GET)
        .uri("/health")
        .body(Body::empty())
        .map_err(|e| e.to_string())?;
    let resp = tokio::time::timeout(interval / 4, srv.dispatch(req))
        .await
        .map_err(|_| "/health timed out".to_string())?;
    if resp.status() != StatusCode::OK {
        return Err(format!("/health answered {}", resp.status().as_u16()));
    }
    let Some(beat) = srv.heartbeat() else {
        return Err("the background work has not ticked".to_string());
    };
    let age_ms = (Utc::now() - beat).num_milliseconds().max(0) as u64;
    let age = Duration::from_millis(age_ms);
    if age > interval {
        return Err(format!("the background work last ticked {age_ms}ms ago"));
    }
    Ok(())
}

pub async fn run_serve<R: Read + Send + 'static>(
    cancel: CancelToken,
    args: &ServeArgs,
    stdin: R,
    log_sink: Arc<Mutex<Box<dyn Write + Send>>>,
    build_version: &str,
    hooks: ProcessHooks,
) -> Result<(), String> {
    let name = "mnemon-horizon serve";
    let options = parse_serve_flags(args)?;

    let key = if options.key_env.is_empty() {
        String::new()
    } else {
        std::env::var(&options.key_env).unwrap_or_default()
    };
    if key.is_empty() && !(options.optional_auth_key && !options.admin_token.is_empty()) {
        return Err(format!(
            "{name} requires a nonempty API key in ${}",
            options.key_env
        ));
    }

    let config = resolve_memory_config(
        &options.memory_config,
        &options.data_root.to_string_lossy(),
        options.consolidation != ConsolidationMode::Background,
    )?;

    let cfg_mode = config.mode.trim();
    if !cfg_mode.is_empty() && cfg_mode != "full" && cfg_mode != "lite" {
        return Err(format!(
            "invalid memory config mode {cfg_mode:?} (expected full or lite)"
        ));
    }
    if options.mode_explicit
        && !cfg_mode.is_empty()
        && !options.mode.is_empty()
        && options.mode != cfg_mode
    {
        return Err(format!(
            "conflicting runtime mode: flags selected {:?} while memory config sets {:?}",
            options.mode, cfg_mode
        ));
    }
    let resolved_mode = if !options.mode.is_empty() {
        options.mode.clone()
    } else if !cfg_mode.is_empty() {
        cfg_mode.to_string()
    } else {
        "full".to_string()
    };

    let watchdog = match hooks.watchdog_override {
        Some(d) => Some(d),
        None => sd_watchdog_enabled().map_err(|e| format!("systemd watchdog: {e}"))?,
    };
    if let Some(wd) = watchdog {
        if !wd.is_zero() && wd < MIN_WATCHDOG_INTERVAL {
            return Err(format!(
                "systemd's watchdog interval {:?} is below {:?}: set WatchdogSec to at least {:?}",
                wd, MIN_WATCHDOG_INTERVAL, MIN_WATCHDOG_INTERVAL
            ));
        }
    }

    let lock = lock_data_root(&options.data_root, name)?;

    let srv = ApiServer::new(ServerConfig {
        data_root: options.data_root.clone(),
        memory_config: config,
        auth_key: key,
        optional_auth_key: options.optional_auth_key,
        consolidation: options.consolidation,
        consolidation_workers: options.workers,
        max_open_stores: options.max_open_stores,
        search_timeout: options.search_timeout,
        max_concurrent_adds: options.max_adds,
        max_concurrent_searches: options.max_searches,
        log_format: options.log_format,
        log_sink: Some(Arc::clone(&log_sink)),
        admin_token: options.admin_token.clone(),
        version: build_version.to_string(),
        log_dir: options.log_dir.clone(),
        runtime_mode: resolved_mode,
        ..ServerConfig::default()
    })?;

    if let Err(e) = srv.settle_holds(&CallContext::background()) {
        srv.engine().log(
            LogLevel::Error,
            format!("{name}: {e}; it stays held until a start settles it"),
        );
    }

    let public_listener = match TcpListener::bind(&options.listen).await {
        Ok(ln) => ln,
        Err(e) => {
            let _ = srv.close_within(Some(hooks.settle_grace)).await;
            drop(lock);
            return Err(e.to_string());
        }
    };
    if let Ok(local_addr) = public_listener.local_addr() {
        srv.engine()
            .log(LogLevel::Info, format!("{name} listening on {local_addr}"));
    }

    let mut admin_listener_opt: Option<TcpListener> = None;
    if !options.admin_listen.is_empty() {
        match TcpListener::bind(&options.admin_listen).await {
            Ok(ln) => {
                if let Ok(addr) = ln.local_addr() {
                    srv.engine().log(
                        LogLevel::Info,
                        format!("{name} admin listening on {addr}"),
                    );
                }
                admin_listener_opt = Some(ln);
            }
            Err(e) => {
                srv.engine().log(
                    LogLevel::Warn,
                    format!(
                        "{name}: --admin-listen: {e}; serving without the admin listener and binding it again every {:?}",
                        hooks.admin_retry
                    ),
                );
            }
        }
    }

    let stop_trigger = CancelToken::new();
    if options.exit_on_stdin_eof {
        let eof_trigger = stop_trigger.clone();
        let srv_for_eof = srv.clone();
        std::thread::spawn(move || {
            let mut r = stdin;
            let _ = io::copy(&mut r, &mut io::sink());
            srv_for_eof.engine().log(
                LogLevel::Info,
                "mnemon-horizon serve: parent stdin closed; shutting down",
            );
            eof_trigger.cancel();
        });
    }

    if hooks.handle_os_signals {
        let sig_trigger = stop_trigger.clone();
        tokio::spawn(async move {
            #[cfg(unix)]
            {
                use tokio::signal::unix::{signal, SignalKind};
                let mut sigterm = signal(SignalKind::terminate()).ok();
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = async {
                        match sigterm.as_mut() {
                            Some(s) => { let _ = s.recv().await; }
                            None => std::future::pending::<()>().await,
                        }
                    } => {}
                }
                sig_trigger.cancel();
            }
            #[cfg(not(unix))]
            {
                let _ = tokio::signal::ctrl_c().await;
                sig_trigger.cancel();
            }
        });
    }

    let notify = {
        let hook_notify = Arc::clone(&hooks.sd_notify);
        let srv_notify = srv.clone();
        move |state: &str| {
            if let Err(e) = hook_notify(state) {
                srv_notify.engine().log(
                    LogLevel::Warn,
                    format!("mnemon-horizon serve: telling systemd {state} failed: {e}"),
                );
            }
        }
    };

    // 1. Start background engine loop and wait for ready callback.
    let work_cancel = CancelToken::new();
    let (bg_ready_tx, bg_ready_rx) = tokio::sync::oneshot::channel::<()>();
    let srv_bg = srv.clone();
    let work_cancel_bg = work_cancel.clone();
    let mut bg_handle = tokio::spawn(async move {
        let res = srv_bg
            .run(
                work_cancel_bg.clone(),
                Some(Box::new(move || {
                    let _ = bg_ready_tx.send(());
                })),
            )
            .await;
        if let Err(e) = res {
            return Err(format!("background work: {e}"));
        }
        if !work_cancel_bg.is_cancelled() {
            return Err("background work: it stopped before the shutdown".to_string());
        }
        Ok(())
    });

    if bg_ready_rx.await.is_err() {
        let err = bg_handle
            .await
            .ok()
            .and_then(|r| r.err())
            .unwrap_or_else(|| "background work: it stopped before it was ready".to_string());
        let _ = srv.close_within(Some(hooks.settle_grace)).await;
        drop(lock);
        return Err(err);
    }

    // 2. Start admin server (either immediately or retrying bind).
    let admin_cancel = CancelToken::new();
    let admin_handle = if !options.admin_listen.is_empty() {
        let admin_router = srv.admin_router();
        let admin_cancel_task = admin_cancel.clone();
        if let Some(ln) = admin_listener_opt {
            Some(tokio::spawn(async move {
                axum::serve(ln, admin_router)
                    .with_graceful_shutdown(async move {
                        admin_cancel_task.cancelled().await;
                    })
                    .await
                    .map_err(|e| format!("admin server: {e}"))
            }))
        } else {
            let admin_addr = options.admin_listen.clone();
            let retry_every = hooks.admin_retry;
            let srv_adm = srv.clone();
            Some(tokio::spawn(async move {
                let mut ticker = tokio::time::interval(retry_every);
                ticker.tick().await;
                loop {
                    tokio::select! {
                        _ = admin_cancel_task.cancelled() => return Ok(()),
                        _ = ticker.tick() => {}
                    }
                    if let Ok(ln) = TcpListener::bind(&admin_addr).await {
                        if let Ok(addr) = ln.local_addr() {
                            srv_adm.engine().log(
                                LogLevel::Info,
                                format!("mnemon-horizon serve admin listening on {addr}"),
                            );
                        }
                        return axum::serve(ln, admin_router)
                            .with_graceful_shutdown(async move {
                                admin_cancel_task.cancelled().await;
                            })
                            .await
                            .map_err(|e| format!("admin server: {e}"));
                    }
                }
            }))
        }
    } else {
        None
    };

    // 3. Start public HTTP server.
    let public_shutdown = CancelToken::new();
    let public_shutdown_sig = public_shutdown.clone();
    let public_router = srv.router();
    let mut public_handle = tokio::spawn(async move {
        axum::serve(public_listener, public_router)
            .with_graceful_shutdown(async move {
                public_shutdown_sig.cancelled().await;
            })
            .await
            .map_err(|e| format!("public server: {e}"))
    });

    // 4. Start watchdog if configured.
    let watch_cancel = CancelToken::new();
    let watch_handle = if let Some(wd) = watchdog.filter(|d| !d.is_zero()) {
        let wc = watch_cancel.clone();
        let srv_wd = srv.clone();
        let notify_wd = Arc::clone(&hooks.sd_notify);
        Some(tokio::spawn(async move {
            let mut ticker = tokio::time::interval(wd / 2);
            ticker.tick().await;
            loop {
                tokio::select! {
                    _ = wc.cancelled() => return,
                    _ = ticker.tick() => {}
                }
                if wc.is_cancelled() {
                    return;
                }
                match check_server_live(&srv_wd, wd).await {
                    Ok(()) => {
                        if let Err(e) = notify_wd(SD_NOTIFY_WATCHDOG) {
                            srv_wd.engine().log(
                                LogLevel::Warn,
                                format!("mnemon-horizon serve: telling systemd {SD_NOTIFY_WATCHDOG} failed: {e}"),
                            );
                        }
                    }
                    Err(e) => {
                        srv_wd.engine().log(
                            LogLevel::Warn,
                            format!("mnemon-horizon serve watchdog: no ping: {e}"),
                        );
                    }
                }
            }
        }))
    } else {
        None
    };

    notify(SD_NOTIFY_READY);

    let mut sup_err: Option<String> = None;
    let mut public_finished = false;
    let mut bg_finished = false;

    tokio::select! {
        _ = cancel.cancelled() => {
            srv.engine().log(LogLevel::Info, format!("{name}: shutting down"));
        }
        _ = stop_trigger.cancelled() => {
            srv.engine().log(LogLevel::Info, format!("{name}: shutting down"));
        }
        res = &mut public_handle => {
            public_finished = true;
            match res {
                Ok(Err(e)) => sup_err = Some(e),
                Err(e) => sup_err = Some(format!("public server: {e}")),
                Ok(Ok(())) => sup_err = Some("public server: stopped unexpectedly".to_string()),
            }
            if let Some(ref e) = sup_err {
                srv.engine().log(LogLevel::Error, format!("{name}: {e}; shutting down"));
            }
        }
        res = &mut bg_handle => {
            bg_finished = true;
            match res {
                Ok(Err(e)) => sup_err = Some(e),
                Err(e) => sup_err = Some(format!("background work: {e}")),
                Ok(Ok(())) => {}
            }
            if let Some(ref e) = sup_err {
                srv.engine().log(LogLevel::Error, format!("{name}: {e}; shutting down"));
            }
        }
    }

    // Shutdown sequence matching process.go:237-292
    let mut cut_errors: Vec<String> = Vec::new();
    watch_cancel.cancel();
    if let Some(wh) = watch_handle {
        let _ = wh.await;
    }

    notify(SD_NOTIFY_STOPPING);
    srv.drain();
    public_shutdown.cancel();

    let grace_deadline = tokio::time::Instant::now() + hooks.shutdown_grace;
    let mut requests_left = false;
    if !public_finished {
        match tokio::time::timeout_at(grace_deadline, &mut public_handle).await {
            Ok(Ok(Ok(()))) => public_finished = true,
            Ok(Ok(Err(e))) => {
                public_finished = true;
                srv.engine()
                    .log(LogLevel::Warn, format!("{name}: closing the public listener: {e}"));
            }
            Ok(Err(_)) => public_finished = true,
            Err(_) => {
                requests_left = true;
            }
        }
    }

    let remaining_grace = grace_deadline.saturating_duration_since(tokio::time::Instant::now());
    if let Err(e) = srv.wait_drained(remaining_grace.max(Duration::from_millis(1))).await {
        srv.engine().log(
            LogLevel::Warn,
            format!(
                "{name}: the {:?} grace has ended with {e}; cutting them: their saved batches stay, and they resume after a restart",
                hooks.shutdown_grace
            ),
        );
        cut_errors.push(format!(
            "cut at the end of the {:?} grace: {e}",
            hooks.shutdown_grace
        ));
    }

    work_cancel.cancel();
    if !bg_finished {
        let _ = tokio::time::timeout(hooks.cancel_grace, &mut bg_handle).await;
    }

    if requests_left && !public_finished {
        let running = request_count(srv.requests_in_flight());
        srv.engine().log(
            LogLevel::Warn,
            format!(
                "{name}: the {:?} grace has ended with {running} still running; canceling them",
                hooks.shutdown_grace
            ),
        );
        srv.cancel_requests();
        if tokio::time::timeout(hooks.cancel_grace, &mut public_handle)
            .await
            .is_err()
        {
            srv.engine().log(
                LogLevel::Error,
                format!(
                    "{name}: requests still running {:?} after they were canceled; closing their connections",
                    hooks.cancel_grace
                ),
            );
            public_handle.abort();
        }
        cut_errors.push(format!(
            "canceled at the end of the {:?} grace: {running} still running",
            hooks.shutdown_grace
        ));
    }

    admin_cancel.cancel();
    if let Some(mut ah) = admin_handle {
        if tokio::time::timeout(hooks.cancel_grace, &mut ah)
            .await
            .is_err()
        {
            ah.abort();
        }
    }

    if let Err(e) = srv.close_within(Some(hooks.cancel_grace + hooks.settle_grace)).await {
        srv.engine().log(LogLevel::Warn, format!("{name}: {e}"));
        cut_errors.push(e);
    }

    drop(srv);
    drop(lock);

    let mut all_errs = Vec::new();
    if let Some(e) = sup_err {
        all_errs.push(e);
    }
    all_errs.extend(cut_errors);
    if all_errs.is_empty() {
        Ok(())
    } else {
        Err(all_errs.join("\n"))
    }
}
