use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use axum::extract::{Path as AxumPath, Request};
use axum::http::{header, Extensions, HeaderMap, HeaderValue, StatusCode};
use axum::middleware::{from_fn, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::Router;
use chrono::{DateTime, Utc};
use horizon_llm::{
    check_prompts_raw, open_models_with, with_call_class, AttemptEvent, Budget, CallClass,
    CallContext, HeldSettled, LlmError, ModelCache, Models, PromptSet, ProviderKeys,
};
use horizon_safety::mask;
use horizon_store::{
    open_tenant, scope_key, tokens as lexical_tokens, EmbeddingConfig, Evidence, GetRequest,
    IndexPolicy, OperationStep, QueryRequest, RuntimeHandle, Scope, Store,
};
use horizon_view::RegisteredView;
use parking_lot::{Mutex, RwLock};
use serde_json::{json, Value as JsonValue};

use crate::disk::free_disk_bytes;
use crate::engine_events::{
    parse_event_filter_set, parse_multi_query_params, EngineEvent, EngineEventHub,
    ENGINE_EVENT_CONSOLIDATED, ENGINE_EVENT_SOURCE_UPDATED, ENGINE_EVENT_VIEW_PUBLISHED,
};
use crate::error::{write_error, write_json, WorkspaceError};
use crate::intel_bridge::{
    open_agent_with_models, Agent, ConsolidateRequest, ConsolidateResult, ConsolidationConfig,
    MemoryConfig, Message, ReadRequest, ReadStats, RetrieveView, RoleReading, SafetyConfig,
};
use crate::items::{limit_search_evidence_for_max_chars, search_items, score_by_position, SearchItem};
use crate::lexical_query::{
    extract_recent_lexical_context, is_anaphoric_query, sanitize_lexical_query, RecentTurn,
};
use crate::logfiles::LogFiles;
use crate::logs::{LineMemory, LogAttrs, LogFormat, LogLevel, ServerLogger};
use crate::metrics::{
    Metrics, BATCH_DEFERRED, BATCH_DROPPED, BATCH_FOLDED, ROUTE_ADD, ROUTE_HEALTH, ROUTE_OTHER,
    ROUTE_SEARCH,
};
use crate::middleware::{
    new_request_id, usable_request_id, Gate, GateError, RequestInfo, ADMISSION_WAIT,
    REQUEST_ID_HEADER, SHED_RETRY_AFTER,
};
use crate::operations::{make_store_embed_hook, OpFlight};
use crate::private_files::{check_state_file, clean_lexical};
use crate::registry::{Registry, UserEntry, UserHold, ERR_CLOSING_MSG};
use crate::scheduler::tokio_util_cancel::CancelToken;
use crate::scheduler::{
    short_key, JobFailure, Scheduler, DEFAULT_CONSOLIDATION_WORKERS, MAX_CONSOLIDATION_USERS,
};
use crate::stores::{is_user_key, user_key, utf16_units, StoreScanner};
use crate::tokens::{
    constant_time_eq_32, presented_token_slices, sha256_bytes, BoundUserToken, TokenStore,
    USER_TOKEN_PREFIX,
};
use crate::v1_records::ViewOwner;

pub const MAX_BODY: usize = 30 << 20;
pub const DEFAULT_OPEN_STORES: usize = 64;
pub const MAX_CONSOLIDATE_CALLS: usize = 50;
pub const ADD_WINDOW: Duration = Duration::from_secs(25 * 60);
pub const FLUSH_WINDOW: Duration = Duration::from_secs(10 * 60);
pub const DEFAULT_SEARCH_TIMEOUT: Duration = Duration::from_secs(10 * 60);
pub const DEFAULT_TOP_K: usize = 100;
pub const EMBED_BATCH: usize = 256;
pub const STATUS_EVERY: Duration = Duration::from_secs(10 * 60);
pub const HEARTBEAT_EVERY: Duration = Duration::from_secs(1);
pub const MIN_ADMIN_TOKEN_LENGTH: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConsolidationMode {
    #[default]
    Off,
    OnAdd,
    Background,
}

impl ConsolidationMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim() {
            "" | "off" => Ok(Self::Off),
            "on-add" => Ok(Self::OnAdd),
            "background" => Ok(Self::Background),
            other => Err(format!(
                "unknown consolidation {other:?}: off (\"\"), on-add or background"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "",
            Self::OnAdd => "on-add",
            Self::Background => "background",
        }
    }
}

#[derive(Clone, Copy)]
pub struct ViewAdminMarker;

pub type StepHookFn =
    Arc<dyn Fn(&CallContext, &str, &OperationStep) -> Result<(), LlmError> + Send + Sync>;
pub type ModelsBuilderFn = Arc<dyn Fn(&MemoryConfig) -> Result<Models, String> + Send + Sync>;
pub type FreeDiskFn = Arc<dyn Fn(&Path) -> Result<u64, String> + Send + Sync>;
pub type UnscopedViewSearchFn = Arc<
    dyn Fn(
            &CallContext,
            &Arc<UserEntry>,
            &str,
            usize,
        ) -> Result<(Vec<SearchItem>, RetrieveView), WorkspaceError>
        + Send
        + Sync,
>;

#[derive(Clone)]
pub struct ServerConfig {
    pub data_root: PathBuf,
    pub memory_config: MemoryConfig,
    pub auth_key: String,
    pub consolidation: ConsolidationMode,
    pub consolidate_on_add: bool,
    pub consolidation_workers: usize,
    pub search_timeout: Duration,
    pub max_open_stores: usize,
    pub max_concurrent_adds: usize,
    pub max_concurrent_searches: usize,
    pub models_builder: Option<ModelsBuilderFn>,
    pub log_format: LogFormat,
    pub log_sink: Option<Arc<Mutex<Box<dyn std::io::Write + Send>>>>,
    pub silent_logs: bool,
    pub admin_token: String,
    pub version: String,
    pub log_dir: Option<PathBuf>,
    pub optional_auth_key: bool,
    pub step_hook: Option<StepHookFn>,
    pub aml_compat: bool,
    pub runtime_mode: String,
    pub disable_recovery: bool,
    pub disable_store_runtime: bool,
    pub free_disk_override: Option<FreeDiskFn>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            data_root: PathBuf::new(),
            memory_config: MemoryConfig::default(),
            auth_key: String::new(),
            consolidation: ConsolidationMode::Off,
            consolidate_on_add: false,
            consolidation_workers: DEFAULT_CONSOLIDATION_WORKERS,
            search_timeout: DEFAULT_SEARCH_TIMEOUT,
            max_open_stores: DEFAULT_OPEN_STORES,
            max_concurrent_adds: 0,
            max_concurrent_searches: 0,
            models_builder: None,
            log_format: LogFormat::Text,
            log_sink: None,
            silent_logs: false,
            admin_token: String::new(),
            version: "1.0.0".to_string(),
            log_dir: None,
            optional_auth_key: false,
            step_hook: None,
            aml_compat: false,
            runtime_mode: String::new(),
            disable_recovery: false,
            disable_store_runtime: false,
            free_disk_override: None,
        }
    }
}

#[derive(Default)]
pub struct TimelineCacheState {
    pub map: HashMap<String, Arc<crate::discover::CachedWorkspaceTimeline>>,
    pub order: VecDeque<String>,
}

#[derive(Default)]
struct RunState {
    closed: bool,
    running: bool,
    stop_token: Option<CancelToken>,
    done_notify: Option<Arc<tokio::sync::Notify>>,
}

pub struct Server {
    pub config: ServerConfig,
    pub key: [u8; 32],
    pub models: Models,
    pub budget: Option<Arc<Budget>>,
    pub cache: Option<Arc<ModelCache>>,
    pub max_items: usize,
    pub timelines: bool,
    pub mode: ConsolidationMode,
    pub sched: Option<Arc<Scheduler>>,
    pub lag_bound: i64,
    pub users: Arc<Registry>,
    pub logger: Arc<ServerLogger>,
    pub add_gate: Option<Gate>,
    pub search_gate: Option<Gate>,
    pub admit_wait: Duration,
    pub base_cancel: CancelToken,
    pub metrics: Arc<Metrics>,
    pub started: DateTime<Utc>,
    pub admin_key: Option<[u8; 32]>,
    pub keys: Arc<ProviderKeys>,
    pub config_read: RoleReading,
    pub prompt_set: Arc<PromptSet>,
    pub lines: Arc<LineMemory>,
    pub log_files: Option<Arc<LogFiles>>,
    pub stores: Arc<StoreScanner>,
    pub free_disk: FreeDiskFn,
    pub add_window: Duration,
    pub flush_window: Duration,
    pub search_timeout: Duration,
    pub heartbeat_every: Duration,
    beat_wall: Mutex<Option<DateTime<Utc>>>,
    pub unscoped_view_search: Mutex<Option<UnscopedViewSearchFn>>,
    pub search_policy: RwLock<Option<String>>,
    pub prefer_unified: bool,
    pub aml_compat: bool,
    pub runtime_mode: String,
    pub tokens: Arc<TokenStore>,
    pub active_ops: Mutex<HashMap<String, Arc<OpFlight>>>,
    pub timeline_cache: Mutex<TimelineCacheState>,
    pub on_timeline_verify: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    safety_override: RwLock<Option<Option<SafetyConfig>>>,
    events_hub: OnceLock<Arc<EngineEventHub>>,
    run_mu: Mutex<RunState>,
    close_once: AtomicBool,
}

#[derive(Debug, Default)]
pub struct FoldOutcome {
    pub folded: usize,
    pub link_fallbacks: usize,
    pub err: Option<WorkspaceError>,
    pub unfinished: bool,
}

#[derive(Debug, Default)]
pub struct RawRanked {
    pub items: Vec<SearchItem>,
    pub hydrated: Vec<String>,
    pub ranked: usize,
    pub revision: String,
}

fn resolve_consolidation_mode(config: &ServerConfig) -> Result<ConsolidationMode, String> {
    let mut mode = config.consolidation;
    if config.consolidate_on_add {
        if mode != ConsolidationMode::Off && mode != ConsolidationMode::OnAdd {
            return Err(format!(
                "ConsolidateOnAdd conflicts with consolidation {:?}",
                mode.as_str()
            ));
        }
        mode = ConsolidationMode::OnAdd;
    }
    if mode == ConsolidationMode::Background
        && !ConsolidationConfig::timelines_opt(config.memory_config.consolidation.as_ref())
    {
        return Err(
            "background consolidation requires consolidation mode \"timelines\" or \"layered\""
                .to_string(),
        );
    }
    Ok(mode)
}

fn probe_config_and_models(
    memory_config: &MemoryConfig,
    models: &Models,
) -> Result<(usize, i64), String> {
    Agent::validate_config_and_models(memory_config.clone(), models.clone())
        .map_err(|e| e.to_string())
}

pub fn settled_line(settled: &[HeldSettled]) -> String {
    let mut holds = 0usize;
    let mut kinds = Vec::new();
    for acc in settled {
        holds += acc.holds;
        kinds.push(format!(
            "{} {} (held {:.4}, settled {:.4})",
            acc.kind, acc.holds, acc.held, acc.settled
        ));
    }
    if holds == 0 {
        return String::new();
    }
    let (noun, pronoun, estimate) = if holds == 1 {
        ("reservation", "its", "estimate")
    } else {
        ("reservations", "their", "estimates")
    };
    format!(
        "settled {holds} budget {noun} a previous process left held, at {pronoun} input {estimate}: {}",
        kinds.join(", ")
    )
}

impl Server {
    pub fn new(mut config: ServerConfig) -> Result<Arc<Self>, String> {
        if config.auth_key.is_empty() && !config.optional_auth_key {
            return Err("horizon server requires a nonempty API key".to_string());
        }
        if config.data_root.as_os_str().is_empty() || !config.data_root.is_absolute() {
            return Err("horizon server requires an absolute data root".to_string());
        }
        if config.max_open_stores == 0 {
            config.max_open_stores = DEFAULT_OPEN_STORES;
        }
        if config.search_timeout.is_zero() {
            config.search_timeout = DEFAULT_SEARCH_TIMEOUT;
        }
        if !config.admin_token.is_empty() && config.admin_token.len() < MIN_ADMIN_TOKEN_LENGTH {
            return Err(format!(
                "the admin token must hold at least {MIN_ADMIN_TOKEN_LENGTH} bytes"
            ));
        }
        let mode = resolve_consolidation_mode(&config)?;
        config.consolidation = mode;

        let mut runtime_mode = config.runtime_mode.trim().to_string();
        if runtime_mode.is_empty() {
            runtime_mode = config.memory_config.mode.trim().to_string();
        }
        if runtime_mode.is_empty() {
            runtime_mode = "full".to_string();
        }
        if runtime_mode != "full" && runtime_mode != "lite" {
            return Err(format!(
                "invalid runtime mode {runtime_mode:?} (expected full or lite)"
            ));
        }
        if let Some(ref mut log_dir) = config.log_dir {
            check_state_file(
                "the log directory",
                log_dir,
                &config.data_root,
                "the data root holds the users' stores",
            )?;
            *log_dir = clean_lexical(log_dir);
        }
        if config.consolidation_workers == 0 {
            config.consolidation_workers = DEFAULT_CONSOLIDATION_WORKERS;
        }
        fs::create_dir_all(&config.data_root).map_err(|e| e.to_string())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&config.data_root, fs::Permissions::from_mode(0o700));
        }

        let lines = Arc::new(LineMemory::new());
        let log_files = if let Some(ref log_dir) = config.log_dir {
            let lf = LogFiles::open(log_dir, Arc::new(Utc::now))
                .map_err(|e| format!("the log directory: {e}"))?;
            Some(lf)
        } else {
            None
        };
        let logger = Arc::new(if config.silent_logs {
            ServerLogger::silent(Arc::clone(&lines), log_files.clone())
        } else if let Some(ref sink) = config.log_sink {
            ServerLogger::new(
                config.log_format,
                Some(Arc::clone(sink)),
                Arc::clone(&lines),
                log_files.clone(),
            )
        } else {
            ServerLogger::stderr(config.log_format, Arc::clone(&lines), log_files.clone())
        });

        let admin_key = if !config.admin_token.is_empty() {
            Some(sha256_bytes(config.admin_token.as_bytes()))
        } else {
            None
        };

        let logger_for_scan = Arc::clone(&logger);
        let stores = StoreScanner::new(
            config.data_root.clone(),
            Arc::new(move |msg| {
                logger_for_scan.log(LogLevel::Warn, msg, LogAttrs::default());
            }),
        );
        let tokens = Arc::new(TokenStore::load(&config.data_root)?);

        let raw_prompts: BTreeMap<String, Vec<u8>> = config
            .memory_config
            .prompts
            .iter()
            .map(|(k, v)| (k.clone(), v.get().as_bytes().to_vec()))
            .collect();
        let cfg_prompts =
            check_prompts_raw(&raw_prompts).map_err(|e| format!("memory config: prompts: {e}"))?;
        let prompt_set = Arc::new(if cfg_prompts.is_empty() {
            PromptSet::new(&[])
        } else {
            PromptSet::new(&[cfg_prompts])
        });

        let config_read =
            ConsolidationConfig::role_reading_opt(config.memory_config.consolidation.as_ref())
                .normalized()
                .map_err(|e| format!("memory config: consolidation.read: {e}"))?;
        let read_copy = config_read.clone();
        config.memory_config.read_override = Some(Arc::new(move || Some(read_copy.clone())));
        let ps_copy = Arc::clone(&prompt_set);
        config.memory_config.prompts_override = Some(Arc::new(move || Some(Arc::clone(&ps_copy))));

        let keys = Arc::new(ProviderKeys::new(&config.memory_config.models_config()));
        let (mut models, budget, cache) = if let Some(ref builder) = config.models_builder {
            (builder(&config.memory_config)?, None, None)
        } else {
            open_models_with(&config.memory_config.models_config(), Some(Arc::clone(&keys)))
                .map_err(|e| e.to_string())?
        };
        if models.planner.is_none() && models.consolidator.is_some() {
            models.planner = models.consolidator.clone();
        }
        if models.judge.is_none() {
            if let Some(ref p) = models.planner {
                models.judge = Arc::clone(p).as_decider();
            }
            if models.judge.is_none() {
                if let Some(ref c) = models.consolidator {
                    models.judge = Arc::clone(c).as_decider();
                }
            }
        }

        let (max_items, lag_bound) = match probe_config_and_models(&config.memory_config, &models) {
            Ok(pair) => pair,
            Err(e) => {
                let _ = models.close();
                if let Some(ref b) = budget {
                    let _ = b.close();
                }
                if let Some(ref c) = cache {
                    let _ = c.close();
                }
                if let Some(ref lf) = log_files {
                    lf.close();
                }
                return Err(e);
            }
        };

        let timelines =
            ConsolidationConfig::timelines_opt(config.memory_config.consolidation.as_ref());
        let metrics = Arc::new(Metrics::new());
        let metrics_obs = Arc::clone(&metrics);
        models.observe(Some(Arc::new(move |ev: AttemptEvent| {
            let spend = ev.usage.cny + ev.usage.usd;
            metrics_obs.record_model_attempt(
                &ev.kind,
                &ev.class,
                &ev.outcome,
                ev.duration,
                ev.retried,
                ev.usage.input_tokens as i64,
                ev.usage.cache_hit_tokens as i64,
                ev.usage.output_tokens as i64,
                spend,
            );
        })));

        let free_disk: FreeDiskFn = config.free_disk_override.clone().unwrap_or_else(|| {
            let cache: Mutex<Option<(PathBuf, Instant, u64)>> = Mutex::new(None);
            Arc::new(move |dir| {
                if let Some((ref cached_dir, at, bytes)) = *cache.lock() {
                    if cached_dir == dir && at.elapsed() < Duration::from_millis(250) {
                        return Ok(bytes);
                    }
                }
                let free = free_disk_bytes(dir).map_err(|e| e.to_string())?;
                if free >= (2 << 30) {
                    *cache.lock() = Some((dir.to_path_buf(), Instant::now(), free));
                }
                Ok(free)
            })
        });

        let search_timeout = config.search_timeout;
        let max_open_stores = config.max_open_stores;
        let data_root = config.data_root.clone();
        let max_adds = config.max_concurrent_adds;
        let max_searches = config.max_concurrent_searches;
        let aml_compat = config.aml_compat;
        let workers = config.consolidation_workers;
        let key_digest = sha256_bytes(config.auth_key.as_bytes());

        let srv: Arc<Server> = Arc::new_cyclic(|weak_srv: &std::sync::Weak<Server>| {
            let weak_for_reg = weak_srv.clone();
            let users = Registry::new_optional_runtime(
                data_root.clone(),
                max_open_stores,
                Arc::new(move |dir| {
                    let Some(s) = weak_for_reg.upgrade() else {
                        return Err(ERR_CLOSING_MSG.to_string());
                    };
                    s.open_user_dir(dir)
                }),
            );

            let sched = if mode == ConsolidationMode::Background {
                let weak_for_job = weak_srv.clone();
                let logger_for_sched = Arc::clone(&logger);
                let metrics_for_sched = Arc::clone(&metrics);
                Some(Scheduler::new(
                    workers,
                    MAX_CONSOLIDATION_USERS,
                    Arc::new(move |key, cancel| {
                        let weak_job = weak_for_job.clone();
                        Box::pin(async move {
                            let Some(s) = weak_job.upgrade() else {
                                return (-1, Some(JobFailure::Other(ERR_CLOSING_MSG.to_string())));
                            };
                            tokio::task::spawn_blocking(move || s.consolidate_user(&key, &cancel))
                                .await
                                .unwrap_or_else(|_| {
                                    (-1, Some(JobFailure::Other("consolidation panicked".into())))
                                })
                        })
                    }),
                    Arc::new(move |msg| {
                        logger_for_sched.log(LogLevel::Warn, msg, LogAttrs::default());
                    }),
                    Some(Arc::new(move |outcome| {
                        metrics_for_sched.job_done(outcome);
                    })),
                ))
            } else {
                None
            };

            Server {
                config,
                key: key_digest,
                models,
                budget,
                cache,
                max_items,
                timelines,
                mode,
                sched,
                lag_bound,
                users,
                logger,
                add_gate: Gate::new(max_adds),
                search_gate: Gate::new(max_searches),
                admit_wait: ADMISSION_WAIT,
                base_cancel: CancelToken::new(),
                metrics,
                started: Utc::now(),
                admin_key,
                keys,
                config_read,
                prompt_set,
                lines,
                log_files,
                stores,
                free_disk,
                add_window: ADD_WINDOW,
                flush_window: FLUSH_WINDOW,
                search_timeout,
                heartbeat_every: HEARTBEAT_EVERY,
                beat_wall: Mutex::new(None),
                unscoped_view_search: Mutex::new(None),
                search_policy: RwLock::new(None),
                prefer_unified: !aml_compat,
                aml_compat,
                runtime_mode,
                tokens,
                active_ops: Mutex::new(HashMap::new()),
                timeline_cache: Mutex::new(TimelineCacheState::default()),
                on_timeline_verify: Mutex::new(None),
                safety_override: RwLock::new(None),
                events_hub: OnceLock::new(),
                run_mu: Mutex::new(RunState::default()),
                close_once: AtomicBool::new(false),
            }
        });

        srv.refresh_search_policy();
        if let Some(ref lf) = srv.log_files {
            lf.start();
        }
        Ok(srv)
    }

    pub fn new_engine_from_aml(mut config: ServerConfig) -> Result<Arc<Self>, String> {
        config.optional_auth_key = false;
        config.aml_compat = true;
        Self::new(config)
    }

    pub fn log(&self, level: LogLevel, msg: impl Into<String>) {
        self.logger.log(level, msg, LogAttrs::default());
    }

    pub fn log_with_attrs(&self, level: LogLevel, msg: impl Into<String>, attrs: LogAttrs) {
        self.logger.log(level, msg, attrs);
    }

    pub fn current_safety_mask(&self) -> bool {
        if let Some(ref ov) = *self.safety_override.read() {
            return ov.as_ref().is_some_and(|s| s.mask);
        }
        self.config
            .memory_config
            .safety
            .as_ref()
            .is_some_and(|s| s.mask)
    }

    pub fn set_safety_config(&self, sc: Option<SafetyConfig>) {
        *self.safety_override.write() = Some(sc);
        self.refresh_search_policy();
    }

    pub fn runtime_mode(&self) -> &str {
        &self.runtime_mode
    }

    pub fn is_lite_mode(&self) -> bool {
        self.runtime_mode == "lite"
    }

    pub fn has_models(&self) -> bool {
        self.models.planner.is_some() && self.models.judge.is_some()
    }

    pub fn has_scheduler(&self) -> bool {
        self.sched.is_some()
    }

    pub fn max_items(&self) -> usize {
        self.max_items
    }

    pub fn degraded_searches(&self) -> i64 {
        self.metrics.degraded.load(Ordering::Relaxed)
    }

    pub fn partial_degraded_searches(&self) -> i64 {
        self.metrics.partial.load(Ordering::Relaxed)
    }

    pub fn requests_in_flight(&self) -> i64 {
        self.metrics.active.load(Ordering::Relaxed)
    }

    pub fn record_added_roles(&self, by_role: &BTreeMap<String, usize>) {
        self.metrics.added(by_role);
    }

    pub fn inc_adds(&self) {
        self.metrics.adds.fetch_add(1, Ordering::Relaxed);
    }

    pub fn note_no_evidence(&self) {
        self.metrics.no_evidence.fetch_add(1, Ordering::Relaxed);
    }

    pub fn note_partly_degraded(&self, user_key: &str, stages: &[String]) {
        let n = self.metrics.search_partly_degraded(stages);
        self.log(
            LogLevel::Warn,
            format!(
                "partially degraded search {n} (user {}): {}",
                short_key(user_key),
                stages.join(", ")
            ),
        );
    }

    pub fn note_degraded(&self, user_key: &str, err: &str) {
        let n = self.metrics.search_degraded();
        self.log(
            LogLevel::Warn,
            format!("degraded search {n} (user {}): {err}", short_key(user_key)),
        );
    }

    pub fn mark_search_answered(&self, items: &[SearchItem]) {
        self.metrics.search_answered();
        self.metrics.delivered(items);
    }

    pub fn cancel_requests(&self) {
        self.base_cancel.cancel();
    }

    pub fn heartbeat(&self) -> Option<DateTime<Utc>> {
        *self.beat_wall.lock()
    }

    fn tick(&self) {
        if let Some(ref sched) = self.sched {
            let _ = sched.running_jobs();
        }
        let _ = self.users.open_count();
        *self.beat_wall.lock() = Some(Utc::now());
    }

    pub fn drain(&self) {
        if let Some(ref sched) = self.sched {
            sched.drain();
        }
    }

    pub async fn wait_drained(&self, timeout: Duration) -> Result<(), String> {
        let Some(ref sched) = self.sched else {
            return Ok(());
        };
        sched.wait_drained(timeout).await
    }

    fn open_user_dir(
        self: &Arc<Self>,
        dir: &Path,
    ) -> Result<(Arc<Store>, Arc<Agent>, Option<RuntimeHandle>), String> {
        let user_key_name = dir
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        let logger = Arc::clone(&self.logger);
        let short = short_key(&user_key_name).to_string();
        let log_fn: Arc<dyn Fn(&str) + Send + Sync> = Arc::new(move |msg| {
            logger.log(
                LogLevel::Warn,
                format!("{msg} (user {short})"),
                LogAttrs::default(),
            );
        });
        open_user_store_opts(
            dir,
            Some(log_fn),
            !self.config.disable_store_runtime,
            |store, open_dir| {
                if !self.config.disable_recovery {
                    let _ = store.recover_operations(&self.active_tenant_op_ids(&user_key_name));
                }
                let dir_str = open_dir.to_string_lossy().to_string();
                open_agent_with_models(
                    Arc::clone(store),
                    &dir_str,
                    self.config.memory_config.clone(),
                    false,
                    self.agent_models(),
                )
                .map_err(|e| e.to_string())
            },
        )
    }

    pub fn close_models(&self, ctx: &CallContext) -> Result<(), String> {
        let res = self.models.close_within(ctx).map_err(|e| e.to_string());
        if let Some(ref b) = self.budget {
            let _ = b.close();
        }
        if let Some(ref c) = self.cache {
            let _ = c.close();
        }
        res
    }

    pub async fn close(&self) -> Result<(), String> {
        self.close_within(None).await
    }

    pub async fn close_within(&self, timeout: Option<Duration>) -> Result<(), String> {
        if self.close_once.swap(true, Ordering::SeqCst) {
            return Ok(());
        }
        let (stop_tok, done_notify) = {
            let mut g = self.run_mu.lock();
            g.closed = true;
            (g.stop_token.clone(), g.done_notify.clone())
        };
        if let Some(tok) = stop_tok {
            tok.cancel();
            if let Some(notify) = done_notify {
                notify.notified().await;
            }
        }
        self.users.close();
        let res = if let Some(dur) = timeout {
            let (ctx, _cancel) = CallContext::background().with_timeout(dur);
            self.close_models(&ctx)
        } else {
            self.close_models(&CallContext::background())
        };
        if let Some(ref lf) = self.log_files {
            lf.close();
        }
        res
    }

    pub fn settle_holds(&self, ctx: &CallContext) -> Result<(), String> {
        if self.config.disable_recovery {
            return Ok(());
        }
        let Some(ref budget) = self.budget else {
            return Ok(());
        };
        let settled = budget
            .settle_holds(ctx)
            .map_err(|e| format!("settling what the budget file holds: {e}"))?;
        let line = settled_line(&settled);
        if !line.is_empty() {
            self.log(LogLevel::Warn, line);
        }
        Ok(())
    }

    fn queue_users(&self) {
        let Some(ref sched) = self.sched else {
            return;
        };
        let users_dir = self.config.data_root.join("users");
        match fs::read_dir(&users_dir) {
            Ok(rd) => {
                for entry in rd.flatten() {
                    let name = entry.file_name().to_string_lossy().to_string();
                    if entry.file_type().is_ok_and(|ft| ft.is_dir()) && is_user_key(&name) {
                        sched.notify(&name, 0);
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                self.log(
                    LogLevel::Error,
                    format!("consolidation could not list the users: {e}"),
                );
            }
        }
    }

    pub fn status_line(&self, ctx: &CallContext) -> String {
        let m = &self.metrics;
        let mut line = format!(
            "status: adds {}, searches {}, degraded {}, partially degraded {}",
            m.adds.load(Ordering::Relaxed),
            m.searches.load(Ordering::Relaxed),
            m.degraded.load(Ordering::Relaxed),
            m.partial.load(Ordering::Relaxed),
        );
        let Some(ref budget) = self.budget else {
            return line;
        };
        match budget.accounts(ctx) {
            Ok(accounts) => {
                let mut parts = Vec::new();
                for acc in accounts {
                    let cap_str = if acc.unlimited {
                        "unlimited".to_string()
                    } else {
                        format!("{}", acc.cap)
                    };
                    parts.push(format!(
                        "{} spent {:.4} held {:.4} cap {}",
                        acc.kind, acc.spent, acc.held, cap_str
                    ));
                }
                if !parts.is_empty() {
                    line.push_str("; budget ");
                    line.push_str(&parts.join(", "));
                }
            }
            Err(e) => {
                line.push_str(&format!("; budget unreadable: {e}"));
            }
        }
        line
    }

    pub async fn run(
        self: &Arc<Self>,
        ext_cancel: CancelToken,
        ready: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(), String> {
        let stop_token = CancelToken::new();
        let done_notify = Arc::new(tokio::sync::Notify::new());
        {
            let mut g = self.run_mu.lock();
            if g.closed {
                return Err(ERR_CLOSING_MSG.to_string());
            }
            if g.running {
                return Err("horizon server is already running".to_string());
            }
            g.running = true;
            g.stop_token = Some(stop_token.clone());
            g.done_notify = Some(Arc::clone(&done_notify));
        }

        let combined = CancelToken::new();
        let comb_bridge = combined.clone();
        let ext_bridge = ext_cancel.clone();
        let stop_bridge = stop_token.clone();
        let bridge_handle = tokio::spawn(async move {
            tokio::select! {
                _ = ext_bridge.cancelled() => comb_bridge.cancel(),
                _ = stop_bridge.cancelled() => comb_bridge.cancel(),
            }
        });

        let sched_handle = if let Some(ref sched) = self.sched {
            self.queue_users();
            let s = Arc::clone(sched);
            let c = combined.clone();
            Some(tokio::spawn(async move {
                let _ = s.run(c).await;
            }))
        } else {
            None
        };

        let status_srv = Arc::clone(self);
        let status_cancel = combined.clone();
        let status_handle = tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = status_cancel.cancelled() => break,
                    _ = tokio::time::sleep(STATUS_EVERY) => {
                        let line = status_srv.status_line(&CallContext::background());
                        status_srv.log(LogLevel::Info, line);
                    }
                }
            }
        });

        self.tick();
        if let Some(cb) = ready {
            cb();
        }

        loop {
            tokio::select! {
                _ = combined.cancelled() => break,
                _ = tokio::time::sleep(self.heartbeat_every) => {
                    self.tick();
                }
            }
        }

        bridge_handle.abort();
        if let Some(h) = sched_handle {
            let _ = h.await;
        }
        let _ = status_handle.await;

        {
            let mut g = self.run_mu.lock();
            g.running = false;
            g.stop_token = None;
            g.done_notify = None;
        }
        done_notify.notify_waiters();
        Ok(())
    }

    fn consolidate_user(&self, key: &str, cancel: &CancelToken) -> (i64, Option<JobFailure>) {
        let to_job_failure = |e: &WorkspaceError| -> JobFailure {
            let is_bg_reserve = match e {
                WorkspaceError::Llm(le) => le.is_background_reserve(),
                WorkspaceError::Retrieve( horizon_retrieve::RetrieveError::Llm(le) ) => le.is_background_reserve(),
                WorkspaceError::Retrieve( horizon_retrieve::RetrieveError::Consolidate(
                    horizon_consolidate::ConsolidateError::Llm(le),
                )) => le.is_background_reserve(),
                WorkspaceError::Consolidate(horizon_consolidate::ConsolidateError::Llm(le)) => {
                    le.is_background_reserve()
                }
                _ => false,
            };
            if is_bg_reserve {
                JobFailure::BackgroundReserve
            } else {
                JobFailure::Other(e.to_string())
            }
        };
        let (ctx, ctx_cancel) = CallContext::background().with_cancel();
        let cancel_clone = cancel.clone();
        let ctx_cancel_clone = ctx_cancel.clone();
        if cancel_clone.is_cancelled() {
            ctx_cancel.cancel();
        }
        let user = match self.users.acquire_key(&ctx, key, false) {
            Ok(Some(u)) => UserHold::new(Arc::clone(&self.users), u),
            Ok(None) => return (0, None),
            Err(e) => {
                self.log(
                    LogLevel::Warn,
                    format!("consolidation failed (user {}): {e}", short_key(key)),
                );
                return (-1, Some(JobFailure::Other(e)));
            }
        };

        let mut outcome = self.consolidate(&ctx, &user.entry, true, "consolidation", || {
            if cancel_clone.is_cancelled() {
                ctx_cancel_clone.cancel();
                return true;
            }
            self.sched
                .as_ref()
                .is_some_and(|s| s.yielding(key))
        });

        let mut consolidated_any = outcome.folded > 0;
        if outcome.folded > 0 {
            if let Err(e) = user.agent().warm_layer(&ctx, &Scope::default()) {
                self.log(
                    LogLevel::Warn,
                    format!("layer embedding failed (user {}): {e}", short_key(key)),
                );
            }
        }

        if outcome.err.is_none() && outcome.link_fallbacks == 0 {
            if let Ok(pending_scopes) = user.store().list_pending_link_backfill_scopes() {
                if !pending_scopes.is_empty() {
                    self.models.half_open_breakers();
                    for sc in pending_scopes {
                        if cancel.is_cancelled()
                            || self.sched.as_ref().is_some_and(|s| s.yielding(key))
                        {
                            outcome.unfinished = true;
                            break;
                        }
                        let (bf_res, bf_err) = user.agent().backfill_degraded_links_outcome(&ctx, &sc);
                        if bf_res.threads_merged > 0
                            || bf_res.keys_merged > 0
                            || bf_res.conflicts_found > 0
                        {
                            consolidated_any = true;
                            if let Err(e) = user.agent().warm_layer(&ctx, &sc) {
                                self.log(
                                    LogLevel::Warn,
                                    format!(
                                        "layer embedding after backfill failed (user {}): {e}",
                                        short_key(key)
                                    ),
                                );
                            }
                        }
                        if let Some(e) = bf_err {
                            self.log(
                                LogLevel::Warn,
                                format!("link backfill retry deferred (user {}): {e}", short_key(key)),
                            );
                            outcome.err = Some(WorkspaceError::Retrieve(e));
                            break;
                        }
                    }
                }
            }
        }

        if outcome.err.is_none() && user.store().has_pending_link_backfills() {
            outcome.err = Some(WorkspaceError::Other("link backfill still pending".into()));
        }
        if outcome.unfinished && outcome.err.is_none() {
            if let Some(ref sched) = self.sched {
                sched.notify(key, 0);
            }
        }

        let backlog_res = user.agent().backlog(&ctx, &Scope::default());
        if consolidated_any {
            let pend = backlog_res.as_ref().ok().map(|b| b.records);
            self.emit_consolidated(&user.entry, "", &Scope::default(), pend);
        }
        match backlog_res {
            Ok(b) => (b.characters, outcome.err.as_ref().map(to_job_failure)),
            Err(e) => {
                if outcome.err.is_none() {
                    self.log(
                        LogLevel::Warn,
                        format!("consolidation backlog unreadable (user {}): {e}", short_key(key)),
                    );
                    (-1, Some(to_job_failure(&WorkspaceError::Retrieve(e))))
                } else {
                    (-1, outcome.err.as_ref().map(to_job_failure))
                }
            }
        }
    }

    pub fn record_consolidated_metrics(&self, res: &ConsolidateResult) {
        if res.folded > 0 {
            self.metrics.batches[BATCH_FOLDED].fetch_add(res.folded as i64, Ordering::Relaxed);
        }
        if res.deferred > 0 {
            self.metrics.batches[BATCH_DEFERRED].fetch_add(res.deferred as i64, Ordering::Relaxed);
        }
        if !res.drops.is_empty() {
            self.metrics.batches[BATCH_DROPPED]
                .fetch_add(res.drops.len() as i64, Ordering::Relaxed);
        }
        if res.link_fallbacks > 0 {
            self.metrics
                .link_fallbacks
                .fetch_add(res.link_fallbacks as i64, Ordering::Relaxed);
        }
        for (role, u) in &res.reading {
            if u.read > 0 {
                self.metrics
                    .reading
                    .add(&format!("{role}\0read"), u.read as i64);
            }
            if u.skipped > 0 {
                self.metrics
                    .reading
                    .add(&format!("{role}\0skipped"), u.skipped as i64);
            }
        }
    }

    pub fn consolidate_once(
        &self,
        ctx: &CallContext,
        user: &Arc<UserEntry>,
        req: ConsolidateRequest,
    ) -> Result<ConsolidateResult, WorkspaceError> {
        let is_managed = req.managed.is_some();
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            user.agent().consolidate_outcome(ctx, req)
        }));
        match outcome {
            Ok((res, err_opt)) => {
                if !is_managed {
                    self.record_consolidated_metrics(&res);
                }
                if let Some(err) = err_opt {
                    Err(WorkspaceError::Retrieve(err))
                } else {
                    Ok(res)
                }
            }
            Err(payload) => {
                let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_string()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "unknown panic".to_string()
                };
                self.log(
                    LogLevel::Error,
                    format!(
                        "consolidation panicked (user {}): {msg}",
                        short_key(user.key())
                    ),
                );
                Err(WorkspaceError::Other(format!("panic: {msg}")))
            }
        }
    }

    pub fn consolidate<F>(
        &self,
        ctx: &CallContext,
        user: &Arc<UserEntry>,
        hold: bool,
        label: &str,
        mut stop: F,
    ) -> FoldOutcome
    where
        F: FnMut() -> bool,
    {
        let mut outcome = FoldOutcome::default();
        for call in 1..=MAX_CONSOLIDATE_CALLS {
            if stop() {
                outcome.unfinished = true;
                break;
            }
            let req = ConsolidateRequest {
                hold,
                defer_links: self.mode == ConsolidationMode::Background,
                ..Default::default()
            };
            let run = catch_unwind(AssertUnwindSafe(|| {
                user.agent().consolidate_outcome(ctx, req)
            }));
            let (result, err_opt) = match run {
                Ok((res, e)) => (res, e.map(WorkspaceError::Retrieve)),
                Err(payload) => {
                    let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                        (*s).to_string()
                    } else if let Some(s) = payload.downcast_ref::<String>() {
                        s.clone()
                    } else {
                        "unknown panic".to_string()
                    };
                    self.log(
                        LogLevel::Error,
                        format!(
                            "consolidation panicked (user {}): {msg}",
                            short_key(user.key())
                        ),
                    );
                    (
                        ConsolidateResult::default(),
                        Some(WorkspaceError::Other(format!("panic: {msg}"))),
                    )
                }
            };
            outcome.folded += result.folded;
            outcome.link_fallbacks += result.link_fallbacks;
            self.record_consolidated_metrics(&result);
            for drop_item in &result.drops {
                self.log(
                    LogLevel::Warn,
                    format!(
                        "consolidation dropped {} records (user {}): {}",
                        drop_item.records,
                        short_key(user.key()),
                        drop_item.reason
                    ),
                );
            }
            if result.link_fallbacks > 0 {
                self.log(
                    LogLevel::Warn,
                    format!(
                        "consolidation linked {} batches without JEV (user {}): JEV failed or its budget is spent, so only keys of the same name were joined",
                        result.link_fallbacks,
                        short_key(user.key())
                    ),
                );
            }
            if let Some(err) = err_opt {
                self.log(
                    LogLevel::Warn,
                    format!("{label} failed (user {}): {err}", short_key(user.key())),
                );
                outcome.err = Some(err);
                outcome.unfinished = true;
                break;
            }
            if (hold && result.folded == 0) || (!hold && result.remaining == 0) {
                break;
            }
            if call == MAX_CONSOLIDATE_CALLS {
                self.log(
                    LogLevel::Warn,
                    format!(
                        "{label} stopped with {} records pending (user {})",
                        result.remaining,
                        short_key(user.key())
                    ),
                );
                outcome.unfinished = true;
            }
        }
        outcome
    }

    pub fn flush(&self, ctx: &CallContext, user: &Arc<UserEntry>) {
        let flush_ctx = with_call_class(ctx, CallClass::Flush);
        let (t_ctx, _cancel) = flush_ctx.with_timeout(self.flush_window);
        let started = Instant::now();
        let outcome = self.consolidate(&t_ctx, user, false, "flush", || false);
        if outcome.folded > 0 {
            self.metrics
                .flush_seconds
                .lock()
                .observe(started.elapsed().as_secs_f64());
        }
        if outcome.unfinished {
            if let Some(ref sched) = self.sched {
                sched.notify(user.key(), 0);
            }
        }
        if outcome.folded == 0 {
            return;
        }
        if let Err(e) = user.agent().warm_layer(&t_ctx, &Scope::default()) {
            self.log(
                LogLevel::Warn,
                format!("layer embedding failed (user {}): {e}", short_key(user.key())),
            );
        }
    }

    pub fn flush_held(&self, ctx: &CallContext, user: &Arc<UserEntry>) {
        let _hold = self.sched.as_ref().map(|s| s.hold(user.key()));
        self.flush(ctx, user);
    }

    pub fn flush_before_search(&self, ctx: &CallContext, user: &Arc<UserEntry>) {
        if self.mode != ConsolidationMode::Off && self.timelines {
            self.flush_held(ctx, user);
        }
    }

    pub fn tell_scheduler(&self, ctx: &CallContext, user: &Arc<UserEntry>, written: i64) {
        let Some(ref sched) = self.sched else {
            return;
        };
        let measure = if sched.has_measured(user.key()) {
            -1
        } else {
            match user.agent().backlog(ctx, &Scope::default()) {
                Ok(b) => b.characters,
                Err(e) => {
                    self.log(
                        LogLevel::Warn,
                        format!(
                            "consolidation backlog unreadable (user {}): {e}",
                            short_key(user.key())
                        ),
                    );
                    -1
                }
            }
        };
        sched.notify(user.key(), written);
        if measure >= 0 {
            sched.measured(user.key(), measure);
        }
    }

    pub fn embed_chunks(&self, user: &Arc<UserEntry>, chunks: &[String]) -> Result<(), WorkspaceError> {
        let Some(ref embedding) = self.config.memory_config.embedding else {
            return Ok(());
        };
        embed_chunks_in_store(&user.store(), embedding, chunks)
    }

    pub fn finish_add_consolidation(
        &self,
        ctx: &CallContext,
        user: &Arc<UserEntry>,
        chunks: &[String],
        deadline: Instant,
    ) {
        if self.mode == ConsolidationMode::OnAdd {
            if user.waiting.load(Ordering::Relaxed) > 0 {
                self.log(
                    LogLevel::Info,
                    format!(
                        "consolidation left to a queued Add (user {})",
                        short_key(user.key())
                    ),
                );
            } else {
                let now = Instant::now();
                if now >= deadline {
                    self.log(
                        LogLevel::Warn,
                        format!(
                            "consolidation skipped: the Add's window has passed (user {})",
                            short_key(user.key())
                        ),
                    );
                } else {
                    let (d_ctx, _cancel) = ctx.with_timeout(deadline - now);
                    self.consolidate(&d_ctx, user, self.timelines, "consolidation", || false);
                    if let Err(e) = user.agent().warm_layer(&d_ctx, &Scope::default()) {
                        self.log(
                            LogLevel::Warn,
                            format!("layer embedding failed (user {}): {e}", short_key(user.key())),
                        );
                    }
                }
            }
        }
        if self.sched.is_some() {
            let written: i64 = chunks.iter().map(|c| utf16_units(c)).sum();
            self.tell_scheduler(ctx, user, written);
        }
    }

    pub fn top_k(&self, requested: usize) -> usize {
        if requested > 0 {
            requested
        } else if self.max_items > 0 {
            self.max_items
        } else {
            DEFAULT_TOP_K
        }
    }

    pub fn effective_spec_top_k(&self, spec: &horizon_view::ViewSpec) -> usize {
        let mut k = spec.top_k;
        if k == 0 && spec.max_items > 0 {
            k = spec.max_items;
        }
        k = self.top_k(k);
        if self.max_items > 0 {
            k = k.min(self.max_items);
        }
        k
    }

    pub fn read_agent(
        &self,
        ctx: &CallContext,
        user: &Arc<UserEntry>,
        req: ReadRequest,
    ) -> Result<RetrieveView, WorkspaceError> {
        let (t_ctx, _cancel) = ctx.with_timeout(self.search_timeout);
        let run = catch_unwind(AssertUnwindSafe(|| user.agent().read(&t_ctx, req)));
        match run {
            Ok(Ok(v)) => Ok(v),
            Ok(Err(e)) => Err(WorkspaceError::Retrieve(e)),
            Err(payload) => {
                let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_string()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "unknown panic".to_string()
                };
                self.log(
                    LogLevel::Error,
                    format!(
                        "memory read panicked (user {}): {msg}",
                        short_key(user.key())
                    ),
                );
                Err(WorkspaceError::Other(format!("panic: {msg}")))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_unscoped_search_with_limits(
        &self,
        ctx: &CallContext,
        user: &Arc<UserEntry>,
        task: &str,
        recent: &[Message],
        top_k: usize,
        max_chars: usize,
        max_cand: usize,
    ) -> Result<(Vec<SearchItem>, RetrieveView), WorkspaceError> {
        if let Some(ref custom) = *self.unscoped_view_search.lock() {
            return custom(ctx, user, task, top_k);
        }
        let eff_top_k = self.top_k(top_k);
        let compact = self
            .config
            .memory_config
            .view
            .as_ref()
            .is_some_and(|v| v.compact);
        let max_items = if self.max_items > 0 {
            eff_top_k.min(self.max_items)
        } else {
            0
        };
        let v = self.read_agent(
            ctx,
            user,
            ReadRequest {
                question: task.to_string(),
                recent: recent.to_vec(),
                scope: Scope::default(),
                revision: String::new(),
                max_items,
                max_characters: max_chars,
                max_candidates: max_cand,
            },
        )?;
        Ok((search_items(&v, eff_top_k, compact), v))
    }

    pub fn prepare_search_items(&self, items: Vec<SearchItem>) -> Vec<SearchItem> {
        self.prepare_search_items_for_spec(items, 0).0
    }

    pub fn prepare_search_items_for_spec(
        &self,
        mut items: Vec<SearchItem>,
        max_chars: usize,
    ) -> (Vec<SearchItem>, bool) {
        if self.current_safety_mask() {
            for item in &mut items {
                let (masked_text, hidden) = mask(&item.content);
                item.content = masked_text;
                for (kind, count) in hidden {
                    self.metrics.masked_values.add(&kind, count as i64);
                }
            }
        }
        let override_chars = if !self.aml_compat && max_chars > 0 {
            max_chars
        } else {
            0
        };
        let (mut out, cut) = limit_search_evidence_for_max_chars(
            items,
            self.config.memory_config.view.as_ref(),
            override_chars,
        );
        score_by_position(&mut out);
        (out, cut)
    }

    pub fn lexical_search_for_scope(
        &self,
        ctx: &CallContext,
        user: &Arc<UserEntry>,
        scope: &Scope,
        query: &str,
        recent: &[Message],
        top_k: usize,
    ) -> Result<(Vec<SearchItem>, RetrieveView), WorkspaceError> {
        if !scope.source_ids.is_empty() {
            user.agent().check_sources_exist(&scope.source_ids)?;
        }
        let mut eff_top_k = self.top_k(top_k);
        if self.max_items > 0 {
            eff_top_k = eff_top_k.min(self.max_items);
        }
        let store = user.store();
        if let Err(e) = store.catch_up_lexical() {
            if let Some(c_err) = ctx.err() {
                return Err(WorkspaceError::Llm(c_err));
            }
            self.log(
                LogLevel::Warn,
                format!(
                    "lexical index behind, ranking by words (user {}): {e}",
                    short_key(user.key())
                ),
            );
        }
        let snapshot = store.get(GetRequest {
            revision: String::new(),
            ids: Some(Vec::new()),
        })?;

        let run_bm25 = |q: &str| -> Result<Vec<String>, WorkspaceError> {
            let mut input = serde_json::Map::new();
            input.insert("query".to_string(), JsonValue::String(q.to_string()));
            input.insert("match".to_string(), JsonValue::String("bm25".to_string()));
            let res = store.query(QueryRequest {
                revision: snapshot.revision.clone(),
                scope: scope.clone(),
                input,
                embedding: None,
                index: self.config.memory_config.index.clone(),
                candidate_limit: 200,
            })?;
            Ok(res.ids)
        };

        let cleaned_query = sanitize_lexical_query(query);
        let mut ids = run_bm25(&cleaned_query)?;
        let mut searches = 1usize;

        let anaphoric = is_anaphoric_query(query);
        if !recent.is_empty() && (anaphoric || lexical_tokens(&cleaned_query).len() <= 2) {
            let turns: Vec<RecentTurn> = recent
                .iter()
                .map(|m| RecentTurn {
                    role: m.role.clone(),
                    text: m.text.clone(),
                })
                .collect();
            let recent_ctx = extract_recent_lexical_context(&turns);
            if !recent_ctx.is_empty() {
                let r_ids = run_bm25(&recent_ctx)?;
                searches += 1;
                if !ids.is_empty() && !r_ids.is_empty() {
                    let r_set: HashSet<&str> = r_ids.iter().map(|s| s.as_str()).collect();
                    let q_set: HashSet<&str> = ids.iter().map(|s| s.as_str()).collect();
                    let has_overlap = ids.iter().any(|id| r_set.contains(id.as_str()));
                    if has_overlap {
                        let combined_ids = run_bm25(&format!("{cleaned_query} {recent_ctx}"))?;
                        searches += 1;
                        let filtered: Vec<String> = combined_ids
                            .into_iter()
                            .filter(|id| {
                                q_set.contains(id.as_str()) && r_set.contains(id.as_str())
                            })
                            .collect();
                        if !filtered.is_empty() {
                            ids = filtered;
                        }
                    }
                } else if ids.is_empty() && !r_ids.is_empty() && anaphoric {
                    ids = r_ids;
                }
            }
        }

        let take_n = ids.len().min(eff_top_k).min(200);
        let evidence = user
            .agent()
            .hydrate(&snapshot.revision, scope, &ids[..take_n])?;
        let items: Vec<SearchItem> = evidence
            .iter()
            .map(|ev| SearchItem {
                id: ev.reference.id.clone(),
                content: ev.text.clone(),
                score: 0.0,
                created_at: ev.date.clone(),
            })
            .collect();
        let no_ev = items.is_empty();
        let v = RetrieveView {
            revision: snapshot.revision,
            records: evidence,
            stop_reason: "lexical-only".to_string(),
            no_evidence: no_ev,
            stats: ReadStats {
                searches,
                candidates: ids.len(),
                degraded: vec!["no-model-lexical-only".to_string()],
                ..Default::default()
            },
            ..Default::default()
        };
        Ok((items, v))
    }

    pub fn raw_search(
        &self,
        ctx: &CallContext,
        user: &Arc<UserEntry>,
        query: &str,
        top_k: usize,
    ) -> Result<Vec<SearchItem>, WorkspaceError> {
        let short = short_key(user.key()).to_string();
        let ranking = raw_ranking(
            ctx,
            &user.store(),
            &user.agent(),
            &self.config.memory_config,
            query,
            top_k,
            |ev, err| {
                self.log(LogLevel::Warn, format!("{ev} (user {short}): {err}"));
            },
        )?;
        Ok(ranking.items)
    }

    // === Events Hub & SSE (`/v1/events`) ===

    pub fn events_hub(&self) -> &Arc<EngineEventHub> {
        self.events_hub.get_or_init(EngineEventHub::new)
    }

    #[inline]
    pub fn has_event_subscribers(&self) -> bool {
        self.events_hub.get().is_some_and(|h| h.has_subscribers())
    }

    pub fn close_token_event_streams(&self, token_id: &str) {
        if let Some(hub) = self.events_hub.get() {
            hub.close_token(token_id);
        }
    }

    pub fn emit_source_updated(
        &self,
        user: &Arc<UserEntry>,
        source_id: &str,
        appended: Vec<String>,
    ) {
        if !self.has_event_subscribers() {
            return;
        }
        let raw_rev = user.store().current_revision().unwrap_or_default();
        self.events_hub().publish(
            user.key(),
            EngineEvent {
                kind: ENGINE_EVENT_SOURCE_UPDATED.to_string(),
                at: String::new(),
                source_id: source_id.to_string(),
                view_id: String::new(),
                raw_revision: raw_rev,
                timeline_token: String::new(),
                view_version: String::new(),
                generation: 0,
                pending: None,
                appended_locators: appended,
                consolidated_locators: Vec::new(),
                consolidated_record_ids: Vec::new(),
            },
        );
    }

    pub fn emit_consolidated(
        &self,
        user: &Arc<UserEntry>,
        source_id: &str,
        scope: &Scope,
        pending: Option<usize>,
    ) {
        if !self.has_event_subscribers() {
            return;
        }
        let store = user.store();
        let agent = user.agent();
        let raw_rev = store.current_revision().unwrap_or_default();
        let tl_token = agent
            .overlay()
            .and_then(|ov| ov.load_timeline_token(scope.clone()).ok())
            .unwrap_or_default();
        let mut src_id = source_id.trim().to_string();
        if src_id.is_empty() && scope.source_ids.len() == 1 {
            src_id = scope.source_ids[0].clone();
        }
        let mut locators = Vec::new();
        let mut rec_ids = Vec::new();
        if !src_id.is_empty() {
            let mut settled = pending == Some(0);
            if !settled {
                if let Ok(src) = agent.get_source(&src_id) {
                    if src.ready == 0 {
                        settled = true;
                    }
                }
            }
            if let Ok(art) = store.consolidated_artifacts_for_source(&src_id, settled) {
                locators = art.locators;
                rec_ids = art.record_ids;
            }
        }
        self.events_hub().publish(
            user.key(),
            EngineEvent {
                kind: ENGINE_EVENT_CONSOLIDATED.to_string(),
                at: String::new(),
                source_id: src_id,
                view_id: String::new(),
                raw_revision: raw_rev,
                timeline_token: tl_token,
                view_version: String::new(),
                generation: 0,
                pending,
                appended_locators: Vec::new(),
                consolidated_locators: locators,
                consolidated_record_ids: rec_ids,
            },
        );
    }

    pub fn emit_view_published(&self, user: &Arc<UserEntry>, rv: &RegisteredView) {
        if rv.spec.id.is_empty() || !self.has_event_subscribers() {
            return;
        }
        let store = user.store();
        let mut raw_rev = String::new();
        if rv.generation > 0 {
            if let Ok(vv) = store.get_view_version_by_generation(
                &rv.spec.id,
                &scope_key(rv.spec.scope.clone()),
                rv.generation,
            ) {
                if !vv.raw_revision.is_empty() {
                    raw_rev = vv.raw_revision;
                }
            }
        }
        if raw_rev.is_empty() && !rv.version.is_empty() {
            if let Ok(vv) = store.get_view_version(
                &rv.spec.id,
                &scope_key(rv.spec.scope.clone()),
                &rv.version,
            ) {
                if !vv.raw_revision.is_empty() {
                    raw_rev = vv.raw_revision;
                }
            }
        }
        if raw_rev.is_empty() {
            raw_rev = store.current_revision().unwrap_or_default();
        }
        self.events_hub().publish(
            user.key(),
            EngineEvent {
                kind: ENGINE_EVENT_VIEW_PUBLISHED.to_string(),
                at: String::new(),
                source_id: String::new(),
                view_id: rv.spec.id.clone(),
                raw_revision: raw_rev,
                timeline_token: String::new(),
                view_version: rv.version.clone(),
                generation: rv.generation,
                pending: None,
                appended_locators: Vec::new(),
                consolidated_locators: Vec::new(),
                consolidated_record_ids: Vec::new(),
            },
        );
    }

    pub async fn serve_engine_events(self: Arc<Self>, mut req: Request) -> Response {
        if !req.headers().contains_key(header::AUTHORIZATION) {
            let multi = parse_multi_query_params(req.uri().query().unwrap_or(""));
            if let Some(q_tok) = multi
                .get("token")
                .and_then(|v| v.first())
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
            {
                if let Ok(hv) = HeaderValue::from_str(&format!("Bearer {q_tok}")) {
                    req.headers_mut().insert(header::AUTHORIZATION, hv);
                }
            }
        }

        let s = Arc::clone(&self);
        self.run_guarded_scoped(ROUTE_OTHER, "views", None, req, move |auth_req| async move {
            s.serve_engine_events_authed(auth_req)
        })
        .await
    }

    fn serve_engine_events_authed(&self, req: Request) -> Response {
        let multi = parse_multi_query_params(req.uri().query().unwrap_or(""));
        let first_val = |k: &str| -> String {
            multi
                .get(k)
                .and_then(|v| v.first())
                .map(|s| s.trim().to_string())
                .unwrap_or_default()
        };
        let mut owner = ViewOwner {
            user_id: first_val("userId"),
            key: first_val("key"),
        };
        if let Err(resp) = self.resolve_owner(req.extensions(), &mut owner) {
            return resp;
        }
        let admin = req.extensions().get::<ViewAdminMarker>().is_some();
        if (!owner.key.is_empty()
            && (!admin || !is_user_key(&owner.key) || !owner.user_id.is_empty()))
            || (owner.key.is_empty()
                && (owner.user_id.trim().is_empty() || owner.user_id.len() > 512))
        {
            return write_json(
                StatusCode::BAD_REQUEST,
                &json!({"code": "invalid_user", "error": "valid userId is required"}),
            );
        }
        let key = if !owner.key.is_empty() {
            owner.key
        } else {
            user_key(&owner.user_id)
        };

        let mut raw_sources = Vec::new();
        if let Some(v) = multi.get("sourceId") {
            raw_sources.extend(v.iter().cloned());
        }
        if let Some(v) = multi.get("sourceIds") {
            raw_sources.extend(v.iter().cloned());
        }
        let mut raw_views = Vec::new();
        if let Some(v) = multi.get("viewId") {
            raw_views.extend(v.iter().cloned());
        }
        if let Some(v) = multi.get("viewIds") {
            raw_views.extend(v.iter().cloned());
        }
        let source_ids = parse_event_filter_set(&raw_sources);
        let view_ids = parse_event_filter_set(&raw_views);

        let (token_id, allow_sources, allow_views) =
            if let Some(tok) = req.extensions().get::<BoundUserToken>() {
                (
                    tok.token_id.clone(),
                    tok.scopes.iter().any(|s| s == "sources"),
                    tok.scopes.iter().any(|s| s == "views"),
                )
            } else {
                (String::new(), true, true)
            };

        let sse = self.events_hub().subscribe(
            key,
            token_id,
            source_ids,
            view_ids,
            allow_sources,
            allow_views,
        );
        let mut resp = sse.into_response();
        resp.headers_mut().insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static("no-cache"),
        );
        resp.headers_mut().insert(
            header::CONNECTION,
            HeaderValue::from_static("keep-alive"),
        );
        resp
    }

    // === Auth, Admission & HTTP Router Wiring ===

    pub fn bearer_realm_header(&self) -> &'static str {
        if self.aml_compat {
            "Bearer realm=\"aml\""
        } else {
            "Bearer realm=\"horizon\""
        }
    }

    pub fn valid_key(&self, headers: &HeaderMap) -> bool {
        if self.config.auth_key.is_empty() {
            return false;
        }
        let mut valid = false;
        for key in presented_token_slices(headers).into_iter().flatten() {
            if key.is_empty() || key.starts_with(USER_TOKEN_PREFIX) {
                continue;
            }
            let digest = sha256_bytes(key.as_bytes());
            if constant_time_eq_32(&digest, &self.key) {
                valid = true;
            }
        }
        valid
    }

    pub fn authenticate_request(
        &self,
        req: &mut Request,
        required_scope: &str,
    ) -> Result<(), Response> {
        let mut valid_api_key = false;
        let mut valid_admin_key = false;
        let mut bound_token: Option<BoundUserToken> = None;

        for raw in presented_token_slices(req.headers()).into_iter().flatten() {
            if raw.starts_with(USER_TOKEN_PREFIX) {
                match self.tokens.verify_restricted(raw, required_scope) {
                    Ok(bound) => {
                        bound_token = Some(bound);
                        break;
                    }
                    Err((401, code, msg)) => {
                        let mut resp = write_json(
                            StatusCode::UNAUTHORIZED,
                            &json!({"code": code, "error": msg}),
                        );
                        resp.headers_mut().insert(
                            header::WWW_AUTHENTICATE,
                            HeaderValue::from_static("Bearer realm=\"horizon\""),
                        );
                        return Err(resp);
                    }
                    Err((status, code, msg)) => {
                        return Err(write_json(
                            StatusCode::from_u16(status).unwrap_or(StatusCode::FORBIDDEN),
                            &json!({"code": code, "error": msg}),
                        ));
                    }
                }
            }
            if raw.is_empty() {
                continue;
            }
            let digest = sha256_bytes(raw.as_bytes());
            if !self.config.auth_key.is_empty() && constant_time_eq_32(&digest, &self.key) {
                valid_api_key = true;
            }
            if let Some(ref admin_key) = self.admin_key {
                if constant_time_eq_32(&digest, admin_key) {
                    valid_admin_key = true;
                }
            }
        }

        if let Some(bound) = bound_token {
            req.extensions_mut().insert(bound);
            return Ok(());
        }
        if valid_admin_key && !required_scope.is_empty() {
            req.extensions_mut().insert(ViewAdminMarker);
            return Ok(());
        }
        if valid_api_key {
            return Ok(());
        }
        let mut resp = write_error(StatusCode::UNAUTHORIZED, "missing or invalid API key");
        resp.headers_mut().insert(
            header::WWW_AUTHENTICATE,
            HeaderValue::from_static(self.bearer_realm_header()),
        );
        Err(resp)
    }

    pub fn resolve_owner(
        &self,
        extensions: &Extensions,
        owner: &mut ViewOwner,
    ) -> Result<(), Response> {
        let Some(tok) = extensions.get::<BoundUserToken>() else {
            return Ok(());
        };
        if !owner.key.is_empty() {
            return Err(write_json(
                StatusCode::FORBIDDEN,
                &json!({
                    "code": "forbidden_user",
                    "error": "Restricted user token cannot specify raw tenant key",
                }),
            ));
        }
        if !owner.user_id.trim().is_empty() && owner.user_id != tok.user_id {
            return Err(write_json(
                StatusCode::FORBIDDEN,
                &json!({
                    "code": "forbidden_user",
                    "error": "Request user_id does not match bound user token",
                }),
            ));
        }
        if owner.user_id.trim().is_empty() {
            owner.user_id = tok.user_id.clone();
        }
        Ok(())
    }

    pub async fn run_instrumented<F, Fut>(&self, route: &'static str, fut: F) -> Response
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Response>,
    {
        self.metrics.begin_request(route);
        let started = Instant::now();
        let resp = fut().await;
        self.metrics
            .end_request(route, resp.status().as_u16(), started.elapsed());
        resp
    }

    pub async fn run_admitted<F, Fut>(
        &self,
        operation: &'static str,
        gate: Option<&Gate>,
        fut: F,
    ) -> Response
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Response>,
    {
        let _permit = if let Some(g) = gate {
            match g.acquire(self.admit_wait, &self.base_cancel).await {
                Ok(p) => Some(p),
                Err(GateError::Canceled) => {
                    return write_error(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "request canceled",
                    );
                }
                Err(GateError::Timeout) => {
                    self.metrics.shed.add(operation, 1);
                    self.log(
                        LogLevel::Warn,
                        format!(
                            "{operation} shed: no free slot within {:?} (limit {})",
                            self.admit_wait, g.limit
                        ),
                    );
                    let mut resp = write_error(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "busy; retry",
                    );
                    resp.headers_mut().insert(
                        header::RETRY_AFTER,
                        HeaderValue::from_static(SHED_RETRY_AFTER),
                    );
                    return resp;
                }
            }
        } else {
            None
        };
        fut().await
    }

    pub async fn run_guarded_scoped<F, Fut>(
        &self,
        operation: &'static str,
        required_scope: &'static str,
        gate: Option<&Gate>,
        mut req: Request,
        handler: F,
    ) -> Response
    where
        F: FnOnce(Request) -> Fut,
        Fut: std::future::Future<Output = Response>,
    {
        self.run_instrumented(operation, || async move {
            if let Err(resp) = self.authenticate_request(&mut req, required_scope) {
                return resp;
            }
            self.run_admitted(operation, gate, || async move { handler(req).await })
                .await
        })
        .await
    }

    pub fn wrap_router(self: &Arc<Self>, router: Router) -> Router {
        let srv = Arc::clone(self);
        router.layer(from_fn(move |mut req: Request, next: Next| {
            let s = Arc::clone(&srv);
            async move {
                let path_ref = req.uri().path();
                if path_ref == "/health" || path_ref == "/" {
                    let req_id_hv = req
                        .headers()
                        .get(REQUEST_ID_HEADER)
                        .and_then(|hv| {
                            hv.to_str()
                                .ok()
                                .filter(|id| usable_request_id(id))
                                .map(|_| hv.clone())
                        })
                        .or_else(|| HeaderValue::from_str(&new_request_id()).ok());
                    let mut resp = next.run(req).await;
                    if let Some(hv) = req_id_hv {
                        resp.headers_mut().insert(REQUEST_ID_HEADER, hv);
                    }
                    return resp;
                }

                let path = path_ref.to_string();
                let method = req.method().clone();
                let incoming_id = req
                    .headers()
                    .get(REQUEST_ID_HEADER)
                    .and_then(|v| v.to_str().ok());
                let info = RequestInfo::new(incoming_id);
                let req_id_hv = HeaderValue::from_str(info.request_id()).ok();
                req.extensions_mut().insert(info.clone());
                let started = Instant::now();

                let mut resp = next.run(req).await;
                if let Some(hv) = req_id_hv {
                    resp.headers_mut().insert(REQUEST_ID_HEADER, hv);
                }

                let status = resp.status().as_u16() as i32;
                let ms = started.elapsed().as_millis() as i64;
                s.log_with_attrs(
                    LogLevel::Info,
                    format!("{} {path} {status} {ms}ms", method.as_str()),
                    info.to_log_attrs(status, ms),
                );
                resp
            }
        }))
    }

    pub fn mount_health_routes(self: &Arc<Self>, router: Router) -> Router {
        let s1 = Arc::clone(self);
        let s2 = Arc::clone(self);
        router
            .route(
                "/",
                get(move || async move {
                    s1.run_instrumented(ROUTE_HEALTH, || async {
                        write_json(StatusCode::OK, &json!({ "status": "ok" }))
                    })
                    .await
                }),
            )
            .route(
                "/health",
                get(move || async move {
                    s2.run_instrumented(ROUTE_HEALTH, || async {
                        write_json(StatusCode::OK, &json!({ "status": "ok" }))
                    })
                    .await
                }),
            )
    }

    pub fn register_primitive_routes(self: &Arc<Self>, router: Router) -> Router {
        let r = router
            .route(
                "/v1/maintain",
                post({
                    let s = Arc::clone(self);
                    move |req: Request| {
                        let s = Arc::clone(&s);
                        async move {
                            let s_in = Arc::clone(&s);
                            s.run_guarded_scoped(ROUTE_OTHER, "sources", None, req, move |r| {
                                s_in.serve_maintenance(r)
                            })
                            .await
                        }
                    }
                }),
            )
            .route(
                "/v1/compose",
                post({
                    let s = Arc::clone(self);
                    move |req: Request| {
                        let s = Arc::clone(&s);
                        async move {
                            let s_in = Arc::clone(&s);
                            let gate = s.add_gate.clone();
                            s.run_guarded_scoped(
                                ROUTE_OTHER,
                                "views",
                                gate.as_ref(),
                                req,
                                move |r| s_in.serve_composition(r),
                            )
                            .await
                        }
                    }
                }),
            )
            .route(
                "/v1/write",
                post({
                    let s = Arc::clone(self);
                    move |req: Request| {
                        let s = Arc::clone(&s);
                        async move {
                            let s_in = Arc::clone(&s);
                            let gate = s.add_gate.clone();
                            s.run_guarded_scoped(
                                ROUTE_ADD,
                                "sources",
                                gate.as_ref(),
                                req,
                                move |r| s_in.serve_primitive_write(r),
                            )
                            .await
                        }
                    }
                }),
            )
            .route(
                "/v1/consolidate",
                post({
                    let s = Arc::clone(self);
                    move |req: Request| {
                        let s = Arc::clone(&s);
                        async move {
                            let s_in = Arc::clone(&s);
                            s.run_guarded_scoped(ROUTE_OTHER, "sources", None, req, move |r| {
                                s_in.serve_primitive_consolidate(r)
                            })
                            .await
                        }
                    }
                }),
            )
            .route(
                "/v1/search",
                post({
                    let s = Arc::clone(self);
                    move |req: Request| {
                        let s = Arc::clone(&s);
                        async move {
                            let s_in = Arc::clone(&s);
                            s.run_guarded_scoped(ROUTE_SEARCH, "views", None, req, move |r| {
                                s_in.serve_lite_search(r)
                            })
                            .await
                        }
                    }
                }),
            )
            .route(
                "/v1/resolve",
                post({
                    let s = Arc::clone(self);
                    move |req: Request| {
                        let s = Arc::clone(&s);
                        async move {
                            let s_in = Arc::clone(&s);
                            s.run_guarded_scoped(ROUTE_OTHER, "views", None, req, move |r| {
                                s_in.serve_citations_resolve(false, r)
                            })
                            .await
                        }
                    }
                }),
            )
            .route(
                "/v1/events",
                get({
                    let s = Arc::clone(self);
                    move |req: Request| {
                        let s = Arc::clone(&s);
                        async move { s.serve_engine_events(req).await }
                    }
                }),
            );
        r
    }

    pub fn register_workspace_routes(self: &Arc<Self>, router: Router) -> Router {
        router
            .route(
                "/v1/workspace/discover",
                post({
                    let s = Arc::clone(self);
                    move |req: Request| {
                        let s = Arc::clone(&s);
                        async move {
                            let s_in = Arc::clone(&s);
                            s.run_guarded_scoped(ROUTE_OTHER, "views", None, req, move |r| {
                                s_in.serve_workspace_discover(false, r)
                            })
                            .await
                        }
                    }
                }),
            )
            .route(
                "/v1/workspace/timeline",
                post({
                    let s = Arc::clone(self);
                    move |req: Request| {
                        let s = Arc::clone(&s);
                        async move {
                            let s_in = Arc::clone(&s);
                            s.run_guarded_scoped(ROUTE_OTHER, "views", None, req, move |r| {
                                s_in.serve_workspace_timeline(false, r)
                            })
                            .await
                        }
                    }
                }),
            )
            .route(
                "/v1/citations/resolve",
                post({
                    let s = Arc::clone(self);
                    move |req: Request| {
                        let s = Arc::clone(&s);
                        async move {
                            let s_in = Arc::clone(&s);
                            s.run_guarded_scoped(ROUTE_OTHER, "views", None, req, move |r| {
                                s_in.serve_citations_resolve(false, r)
                            })
                            .await
                        }
                    }
                }),
            )
            .route(
                "/v1/events",
                get({
                    let s = Arc::clone(self);
                    move |req: Request| {
                        let s = Arc::clone(&s);
                        async move { s.serve_engine_events(req).await }
                    }
                }),
            )
    }

    pub fn register_lite_routes(self: &Arc<Self>, router: Router) -> Router {
        router
            .route(
                "/v1/add",
                post({
                    let s = Arc::clone(self);
                    move |req: Request| {
                        let s = Arc::clone(&s);
                        async move {
                            let s_in = Arc::clone(&s);
                            let gate = s.add_gate.clone();
                            s.run_guarded_scoped(
                                ROUTE_ADD,
                                "sources",
                                gate.as_ref(),
                                req,
                                move |r| s_in.serve_lite_add(r),
                            )
                            .await
                        }
                    }
                }),
            )
            .route(
                "/v1/search",
                post({
                    let s = Arc::clone(self);
                    move |req: Request| {
                        let s = Arc::clone(&s);
                        async move {
                            let s_in = Arc::clone(&s);
                            s.run_guarded_scoped(ROUTE_SEARCH, "views", None, req, move |r| {
                                s_in.serve_lite_search(r)
                            })
                            .await
                        }
                    }
                }),
            )
    }

    pub fn register_operation_routes(
        self: &Arc<Self>,
        router: Router,
        prefix: &str,
        admin: bool,
    ) -> Router {
        let post_path = format!("{prefix}/get");
        let get_path = format!("{prefix}/:op_id");

        router
            .route(
                &post_path,
                post({
                    let s = Arc::clone(self);
                    move |mut req: Request| {
                        let s = Arc::clone(&s);
                        async move {
                            if admin {
                                req.extensions_mut().insert(ViewAdminMarker);
                                let s_in = Arc::clone(&s);
                                s.run_admitted(ROUTE_OTHER, None, move || {
                                    s_in.serve_operation_post(true, req)
                                })
                                .await
                            } else {
                                let s_in = Arc::clone(&s);
                                s.run_guarded_scoped(
                                    ROUTE_OTHER,
                                    "operations",
                                    None,
                                    req,
                                    move |r| {
                                        let is_adm = r.extensions().get::<ViewAdminMarker>().is_some();
                                        s_in.serve_operation_post(is_adm, r)
                                    },
                                )
                                .await
                            }
                        }
                    }
                }),
            )
            .route(
                &get_path,
                get({
                    let s = Arc::clone(self);
                    move |path: AxumPath<String>, mut req: Request| {
                        let s = Arc::clone(&s);
                        async move {
                            if admin {
                                req.extensions_mut().insert(ViewAdminMarker);
                                let s_in = Arc::clone(&s);
                                s.run_admitted(ROUTE_OTHER, None, move || {
                                    s_in.serve_operation_get(true, path, req)
                                })
                                .await
                            } else {
                                let s_in = Arc::clone(&s);
                                s.run_guarded_scoped(
                                    ROUTE_OTHER,
                                    "operations",
                                    None,
                                    req,
                                    move |r| {
                                        let is_adm = r.extensions().get::<ViewAdminMarker>().is_some();
                                        s_in.serve_operation_get(is_adm, path, r)
                                    },
                                )
                                .await
                            }
                        }
                    }
                }),
            )
    }

    pub fn register_view_routes(
        self: &Arc<Self>,
        mut router: Router,
        prefix: &str,
        admin: bool,
    ) -> Router {
        let canonical_v1 = !admin && prefix.starts_with("/v1/views");

        macro_rules! mount_view_post {
            ($name:expr, $use_add_gate:expr, $call:ident $(, $arg:expr)*) => {{
                let route_path = format!("{prefix}/{}", $name);
                let s = Arc::clone(self);
                router = router.route(
                    &route_path,
                    post(move |mut req: Request| {
                        let s = Arc::clone(&s);
                        async move {
                            let gate = if $use_add_gate { s.add_gate.clone() } else { None };
                            if admin {
                                req.extensions_mut().insert(ViewAdminMarker);
                                let s_in = Arc::clone(&s);
                                s.run_admitted(ROUTE_OTHER, gate.as_ref(), move || {
                                    s_in.$call(true $(, $arg)*, req)
                                })
                                .await
                            } else {
                                let s_in = Arc::clone(&s);
                                s.run_guarded_scoped(ROUTE_OTHER, "views", gate.as_ref(), req, move |r| {
                                    let is_adm = r.extensions().get::<ViewAdminMarker>().is_some();
                                    s_in.$call(is_adm $(, $arg)*, r)
                                })
                                .await
                            }
                        }
                    }),
                );
            }};
        }

        mount_view_post!("build", false, build_or_register_view, true);
        mount_view_post!("register", false, build_or_register_view, false);
        mount_view_post!("versions", false, list_view_versions);
        mount_view_post!("read", false, read_view_with_mode, canonical_v1);
        mount_view_post!("list", false, list_views_with_mode, canonical_v1);
        mount_view_post!("refresh", false, refresh_view);
        mount_view_post!("delete", true, delete_view);

        router = router
            .route(
                prefix,
                get({
                    let s = Arc::clone(self);
                    move |mut req: Request| {
                        let s = Arc::clone(&s);
                        async move {
                            if admin {
                                req.extensions_mut().insert(ViewAdminMarker);
                                let s_in = Arc::clone(&s);
                                s.run_admitted(ROUTE_OTHER, None, move || {
                                    s_in.list_views_get_with_mode(true, canonical_v1, req)
                                })
                                .await
                            } else {
                                let s_in = Arc::clone(&s);
                                s.run_guarded_scoped(ROUTE_OTHER, "views", None, req, move |r| {
                                    let is_adm = r.extensions().get::<ViewAdminMarker>().is_some();
                                    s_in.list_views_get_with_mode(is_adm, canonical_v1, r)
                                })
                                .await
                            }
                        }
                    }
                }),
            )
            .route(
                &format!("{prefix}/:id"),
                delete({
                    let s = Arc::clone(self);
                    move |path: AxumPath<String>, mut req: Request| {
                        let s = Arc::clone(&s);
                        async move {
                            let gate = s.add_gate.clone();
                            if admin {
                                req.extensions_mut().insert(ViewAdminMarker);
                                let s_in = Arc::clone(&s);
                                s.run_admitted(ROUTE_OTHER, gate.as_ref(), move || {
                                    s_in.delete_view_by_id(true, path, req)
                                })
                                .await
                            } else {
                                let s_in = Arc::clone(&s);
                                s.run_guarded_scoped(
                                    ROUTE_OTHER,
                                    "views",
                                    gate.as_ref(),
                                    req,
                                    move |r| {
                                        let is_adm =
                                            r.extensions().get::<ViewAdminMarker>().is_some();
                                        s_in.delete_view_by_id(is_adm, path, r)
                                    },
                                )
                                .await
                            }
                        }
                    }
                }),
            );
        router
    }

    pub fn register_source_routes(
        self: &Arc<Self>,
        mut router: Router,
        prefix: &str,
        admin: bool,
    ) -> Router {
        let is_v1 = prefix.contains("/v1/");
        let canonical_v1 = !admin && prefix.starts_with("/v1/sources");
        const ACTIONS: &[&str] = &[
            "list",
            "register",
            "status",
            "records",
            "documents",
            "get",
            "put",
            "sync",
            "delete",
            "consolidate",
            "search",
            "manifest",
            "append",
            "attach-records",
        ];

        for &name in ACTIONS {
            if name == "search" && (canonical_v1 || admin || is_v1) {
                continue;
            }
            if (name == "documents" || name == "append") && is_v1 {
                continue;
            }
            if name == "records" && !is_v1 {
                continue;
            }
            let (kind, use_add_gate) = match name {
                "put" | "sync" | "append" | "attach-records" => (ROUTE_ADD, true),
                "register" | "delete" => (ROUTE_OTHER, true),
                "search" => (ROUTE_SEARCH, false),
                _ => (ROUTE_OTHER, false),
            };
            let route_path = format!("{prefix}/{name}");
            let s = Arc::clone(self);
            router = router.route(
                &route_path,
                post(move |mut req: Request| {
                    let s = Arc::clone(&s);
                    async move {
                        let gate = if use_add_gate {
                            s.add_gate.clone()
                        } else {
                            None
                        };
                        if admin {
                            req.extensions_mut().insert(ViewAdminMarker);
                            let s_in = Arc::clone(&s);
                            s.run_admitted(kind, gate.as_ref(), move || {
                                s_in.source_request_with_mode(true, name, is_v1, req)
                            })
                            .await
                        } else {
                            let s_in = Arc::clone(&s);
                            s.run_guarded_scoped(
                                kind,
                                "sources",
                                gate.as_ref(),
                                req,
                                move |r| {
                                    let is_adm = r.extensions().get::<ViewAdminMarker>().is_some();
                                    s_in.source_request_with_mode(is_adm, name, is_v1, r)
                                },
                            )
                            .await
                        }
                    }
                }),
            );
            if name == "list" {
                let s_get = Arc::clone(self);
                router = router.route(
                    prefix,
                    get(move |mut req: Request| {
                        let s = Arc::clone(&s_get);
                        async move {
                            if admin {
                                req.extensions_mut().insert(ViewAdminMarker);
                                let s_in = Arc::clone(&s);
                                s.run_admitted(ROUTE_OTHER, None, move || {
                                    s_in.source_request_with_mode(true, "list", is_v1, req)
                                })
                                .await
                            } else {
                                let s_in = Arc::clone(&s);
                                s.run_guarded_scoped(ROUTE_OTHER, "sources", None, req, move |r| {
                                    let is_adm = r.extensions().get::<ViewAdminMarker>().is_some();
                                    s_in.source_request_with_mode(is_adm, "list", is_v1, r)
                                })
                                .await
                            }
                        }
                    }),
                );
            }
        }
        router
    }

    pub fn build_default_router(self: &Arc<Self>) -> Router {
        let mut r = Router::new();
        r = self.mount_health_routes(r);
        r = self.register_view_routes(r, "/views", false);
        r = self.register_source_routes(r, "/sources", false);
        let s_fb = Arc::clone(self);
        r = r.fallback(move || {
            let s = Arc::clone(&s_fb);
            async move {
                s.run_instrumented(ROUTE_OTHER, || async {
                    write_error(StatusCode::NOT_FOUND, "not found")
                })
                .await
            }
        });
        self.wrap_router(r)
    }
}

pub fn open_user_store<F>(
    dir: &Path,
    log_fn: Option<Arc<dyn Fn(&str) + Send + Sync>>,
    open_agent: F,
) -> Result<(Arc<Store>, Arc<Agent>, RuntimeHandle), String>
where
    F: FnOnce(&Arc<Store>, &Path) -> Result<Arc<Agent>, String>,
{
    let (store, agent, stop) = open_user_store_opts(dir, log_fn, true, open_agent)?;
    Ok((store, agent, stop.expect("runtime initialized")))
}

fn open_user_store_opts<F>(
    dir: &Path,
    log_fn: Option<Arc<dyn Fn(&str) + Send + Sync>>,
    start_runtime: bool,
    open_agent: F,
) -> Result<(Arc<Store>, Arc<Agent>, Option<RuntimeHandle>), String>
where
    F: FnOnce(&Arc<Store>, &Path) -> Result<Arc<Agent>, String>,
{
    struct OpenUserGuard {
        opened: bool,
        store: Option<Arc<Store>>,
        agent: Option<Arc<Agent>>,
        stop: Option<RuntimeHandle>,
    }

    impl Drop for OpenUserGuard {
        fn drop(&mut self) {
            if self.opened {
                return;
            }
            if let Some(stop) = self.stop.take() {
                stop.stop();
            }
            if let Some(agent) = self.agent.take() {
                let _ = agent.close();
            }
            if let Some(store) = self.store.take() {
                let _ = store.close();
            }
        }
    }

    let mut guard = OpenUserGuard {
        opened: false,
        store: None,
        agent: None,
        stop: None,
    };

    let store = Arc::new(open_tenant(dir, false).map_err(|e| e.to_string())?);
    store.set_logger(log_fn);
    store.set_embed_hook(Some(make_store_embed_hook()));
    guard.store = Some(store);

    if start_runtime {
        let stop = guard
            .store
            .as_ref()
            .expect("store initialized")
            .start_runtime()
            .map_err(|e| e.to_string())?;
        guard.stop = Some(stop);
    }

    let agent = open_agent(guard.store.as_ref().expect("store initialized"), dir)?;
    guard.agent = Some(agent);
    guard.opened = true;

    Ok((
        guard.store.take().expect("store initialized"),
        guard.agent.take().expect("agent initialized"),
        guard.stop.take(),
    ))
}

pub fn embed_chunks_in_store(
    store: &Store,
    config: &EmbeddingConfig,
    chunks: &[String],
) -> Result<(), WorkspaceError> {
    for batch in chunks.chunks(EMBED_BATCH) {
        store.derived_vectors(batch, config, true)?;
    }
    Ok(())
}

pub fn raw_ranking<W>(
    ctx: &CallContext,
    store: &Store,
    agent: &Agent,
    config: &MemoryConfig,
    query: &str,
    top_k: usize,
    mut warn: W,
) -> Result<RawRanked, WorkspaceError>
where
    W: FnMut(&str, &str),
{
    if let Err(e) = store.catch_up_lexical() {
        if let Some(c_err) = ctx.err() {
            return Err(WorkspaceError::Llm(c_err));
        }
        warn("lexical index behind, ranking by words", &e.to_string());
    }
    let snapshot = store.get(GetRequest {
        revision: String::new(),
        ids: Some(Vec::new()),
    })?;
    let mut ids = match raw_query(
        store,
        &snapshot.revision,
        query,
        config.embedding.as_ref(),
        config.index.as_ref(),
    ) {
        Ok(ids) => ids,
        Err(e) if config.embedding.is_some() => {
            warn("hybrid search failed, ranking by bm25", &e.to_string());
            raw_query(store, &snapshot.revision, query, None, config.index.as_ref())?
        }
        Err(e) => return Err(e),
    };
    let ranked = ids.len().min(200);
    let take_n = ids.len().min(top_k).min(200);
    ids.truncate(take_n);
    let evidence = agent.hydrate(&snapshot.revision, &Scope::default(), &ids)?;
    let hydrated: Vec<String> = evidence.iter().map(|e| e.reference.id.clone()).collect();
    let ordered = ordered_evidence(agent, &snapshot.revision, evidence, &mut warn);
    let items: Vec<SearchItem> = ordered
        .into_iter()
        .map(|item| SearchItem {
            id: item.reference.id,
            content: item.text,
            score: 0.0,
            created_at: item.date,
        })
        .collect();
    Ok(RawRanked {
        items,
        hydrated,
        ranked,
        revision: snapshot.revision,
    })
}

fn ordered_evidence<W>(
    agent: &Agent,
    revision: &str,
    evidence: Vec<Evidence>,
    warn: &mut W,
) -> Vec<Evidence>
where
    W: FnMut(&str, &str),
{
    match agent.order_records(revision, &evidence) {
        Ok(ord) => ord,
        Err(e) => {
            warn("degraded search kept rank order", &e.to_string());
            evidence
        }
    }
}

fn raw_query(
    store: &Store,
    revision: &str,
    query: &str,
    embedding: Option<&EmbeddingConfig>,
    index: Option<&IndexPolicy>,
) -> Result<Vec<String>, WorkspaceError> {
    let mut input = serde_json::Map::new();
    input.insert("query".to_string(), JsonValue::String(query.to_string()));
    input.insert(
        "match".to_string(),
        JsonValue::String(if embedding.is_some() { "hybrid" } else { "bm25" }.to_string()),
    );
    let res = store.query(QueryRequest {
        revision: revision.to_string(),
        scope: Scope::default(),
        input,
        embedding: embedding.cloned(),
        index: index.cloned(),
        candidate_limit: 200,
    })?;
    Ok(res.ids)
}
