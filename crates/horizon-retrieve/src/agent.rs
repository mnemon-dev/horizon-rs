use crate::order::VIEW_ORDER_TIME;
use crate::simple::SimpleRun;
use crate::{CallContext, RetrieveError};
use horizon_consolidate::{
    go_compact_json_raw, go_escape_json_html, BackfillLinksResult, Backlog, ClockFn,
    Config as ConsolidateConfig, ConsolidateRequest, ConsolidateResult, Consolidation,
    Engine as ConsolidateEngine, Progress, PromptsOverrideFn, ReadOverrideFn,
};
use horizon_llm::{
    check_prompts_raw, close_model_files, open_models_with as llm_open_models_with, Budget,
    ModelCache, ModelConfig, Models, ModelsConfig, PromptSet, ProviderKeys,
};
use horizon_safety::sha256_hex;
use horizon_store::{
    open_overlay_for_store, open_reader_overlay_for_store, overlay_exists, EmbeddingConfig,
    Evidence, GetRequest, IndexItem, IndexPolicy, Overlay, PutSourceDocumentRequest,
    RegisterSourceRequest, Scope, Source, SourceDocument, SourceDocumentList, SourceList, Store,
    StoreError, SyncSourceRequest, SyncSourceResult,
};
pub use horizon_view::{Need, ReadStats};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub const STRATEGY_SIMPLE: &str = "simple";
pub const SEARCH_MODE_GROUNDED: &str = "source-flow-grounded";
pub const ERR_NO_MODEL_CONFIGURED_MSG: &str = "model is not configured; set OPENAI_API_KEY or DEEPSEEK_API_KEY, or configure ~/.config/mnemon-horizon/memory-config.json";

fn is_false(v: &bool) -> bool {
    !*v
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

fn is_empty_scope(s: &Scope) -> bool {
    s.workspace_id.is_none() && s.session_id.is_none() && s.source_ids.is_empty()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadPolicy {
    #[serde(rename = "planning", default)]
    pub planning: bool,
    #[serde(rename = "screening", default)]
    pub screening: bool,
    #[serde(rename = "judging", default)]
    pub judging: bool,
    #[serde(rename = "coverage", default)]
    pub coverage: bool,
    #[serde(rename = "loop", default)]
    pub loop_enabled: bool,
    #[serde(rename = "consolidation", default)]
    pub consolidation: bool,
}

impl Default for ReadPolicy {
    fn default() -> Self {
        Self {
            planning: true,
            screening: true,
            judging: true,
            coverage: true,
            loop_enabled: true,
            consolidation: true,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SafetyConfig {
    #[serde(rename = "mask", default, skip_serializing_if = "is_false")]
    pub mask: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewConfig {
    #[serde(rename = "searchMode", default, skip_serializing_if = "String::is_empty")]
    pub search_mode: String,
    #[serde(rename = "maxItems", default, skip_serializing_if = "is_zero_usize")]
    pub max_items: usize,
    #[serde(
        rename = "maxCharacters",
        default,
        skip_serializing_if = "is_zero_usize"
    )]
    pub max_characters: usize,
    #[serde(
        rename = "maxCandidates",
        default,
        skip_serializing_if = "is_zero_usize"
    )]
    pub max_candidates: usize,
    #[serde(
        rename = "sourceCandidates",
        default,
        skip_serializing_if = "is_zero_usize"
    )]
    pub source_candidates: usize,
    #[serde(rename = "compact", default, skip_serializing_if = "is_false")]
    pub compact: bool,
    #[serde(rename = "routeBeforePack", default, skip_serializing_if = "is_false")]
    pub route_before_pack: bool,
    #[serde(rename = "order", default, skip_serializing_if = "String::is_empty")]
    pub order: String,
}

impl ViewConfig {
    pub fn character_limit(&self) -> usize {
        if self.max_characters == 0 {
            12000
        } else {
            self.max_characters
        }
    }

    pub fn normalize(&mut self) -> Result<(), RetrieveError> {
        if !self.search_mode.is_empty() && self.search_mode != SEARCH_MODE_GROUNDED {
            return Err(RetrieveError::Invalid(format!(
                "unsupported memory view searchMode {:?}",
                self.search_mode
            )));
        }
        if !self.search_mode.is_empty()
            && (!self.compact || !(1..=2000).contains(&self.max_candidates))
        {
            return Err(RetrieveError::Invalid(
                "experimental searchMode requires compact mode and maxCandidates 1–2000"
                    .to_string(),
            ));
        }
        if self.max_items == 0 {
            self.max_items = 16;
        }
        self.max_characters = self.character_limit();
        if !(1..=1000).contains(&self.max_items) || !(1..=1_000_000).contains(&self.max_characters)
        {
            return Err(RetrieveError::Invalid(
                "memory view requires maxItems 1–1000 and maxCharacters 1–1000000".to_string(),
            ));
        }
        if self.max_candidates > 2000 {
            return Err(RetrieveError::Invalid(
                "memory view maxCandidates must be 0–2000".to_string(),
            ));
        }
        if self.source_candidates > 0
            && (!self.compact
                || self.source_candidates
                    > self
                        .max_candidates
                        .saturating_sub(1usize.max(self.max_candidates * 3 / 4)))
        {
            return Err(RetrieveError::Invalid(
                "memory view sourceCandidates requires compact mode and must fit after the initial candidate pool".to_string(),
            ));
        }
        if self.route_before_pack
            && (!self.compact || self.max_candidates == 0 || self.source_candidates != 0)
        {
            return Err(RetrieveError::Invalid(
                "memory view routeBeforePack requires compact mode and a candidate limit without a source reservation".to_string(),
            ));
        }
        if !self.order.is_empty() && self.order != VIEW_ORDER_TIME {
            return Err(RetrieveError::Invalid(
                "memory view requires order \"\" or \"time\"".to_string(),
            ));
        }
        Ok(())
    }
}

/// Config configures Horizon's G retrieval and E consolidation organs.
/// Field names, declaration order, and JSON tags match `memoryagent.Config` byte-for-byte
/// so `View.Policy` digests remain 100% identical between Go and Rust.
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(rename = "mode", default, skip_serializing_if = "String::is_empty")]
    pub mode: String,
    #[serde(
        rename = "readTraceDirectory",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub read_trace_directory: String,
    #[serde(rename = "version", default)]
    pub version: i32,
    #[serde(rename = "policy", default, skip_serializing_if = "Option::is_none")]
    pub policy: Option<ReadPolicy>,
    #[serde(rename = "index", default, skip_serializing_if = "Option::is_none")]
    pub index: Option<IndexPolicy>,
    #[serde(rename = "embedding", default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<EmbeddingConfig>,
    #[serde(rename = "planner", default, skip_serializing_if = "Option::is_none")]
    pub planner: Option<ModelConfig>,
    #[serde(rename = "judge", default, skip_serializing_if = "Option::is_none")]
    pub judge: Option<ModelConfig>,
    #[serde(
        rename = "budgetFile",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub budget_file: String,
    #[serde(
        rename = "budgets",
        default,
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub budgets: BTreeMap<String, f64>,
    #[serde(
        rename = "reserveUnknownUsage",
        default,
        skip_serializing_if = "is_false"
    )]
    pub reserve_unknown_usage: bool,
    #[serde(
        rename = "modelCache",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub model_cache: String,
    #[serde(rename = "strategy", default, skip_serializing_if = "String::is_empty")]
    pub strategy: String,
    #[serde(rename = "view", default, skip_serializing_if = "Option::is_none")]
    pub view: Option<ViewConfig>,
    #[serde(
        rename = "consolidation",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub consolidation: Option<ConsolidateConfig>,
    #[serde(
        rename = "consolidator",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub consolidator: Option<ModelConfig>,
    #[serde(
        rename = "choices",
        default,
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub choices: BTreeMap<String, Vec<ModelConfig>>,
    #[serde(skip)]
    pub read_override: Option<ReadOverrideFn>,
    #[serde(rename = "safety", default, skip_serializing_if = "Option::is_none")]
    pub safety: Option<SafetyConfig>,
    #[serde(
        rename = "prompts",
        default,
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub prompts: BTreeMap<String, Box<RawValue>>,
    #[serde(skip)]
    pub prompts_override: Option<PromptsOverrideFn>,
    #[serde(skip)]
    pub allow_model_free: bool,
}

impl std::fmt::Debug for Config {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Config")
            .field("mode", &self.mode)
            .field("version", &self.version)
            .field("strategy", &self.strategy)
            .field("view", &self.view)
            .field("consolidation", &self.consolidation)
            .field("allow_model_free", &self.allow_model_free)
            .finish()
    }
}

impl Config {
    pub fn models_config(&self) -> ModelsConfig {
        let budgets: HashMap<String, f64> = self
            .budgets
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect();
        let choices: HashMap<String, Vec<ModelConfig>> = self
            .choices
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        ModelsConfig {
            planner: self.planner.clone(),
            judge: self.judge.clone(),
            budget_file: self.budget_file.clone(),
            budgets,
            reserve_unknown_usage: self.reserve_unknown_usage,
            model_cache: self.model_cache.clone(),
            consolidator: self.consolidator.clone(),
            choices,
        }
    }

    pub fn candidates(&self, role: &str) -> Vec<ModelConfig> {
        self.models_config().candidates(role)
    }

    pub fn check_choices(&self) -> Result<(), RetrieveError> {
        self.models_config().check_choices()?;
        Ok(())
    }

    pub fn apply_mode_defaults(&mut self) {
        if self.version == 0 {
            self.version = 1;
        }
        if self.strategy.trim().is_empty() {
            self.strategy = STRATEGY_SIMPLE.to_string();
        }
        if self.mode == "lite" {
            if self.policy.is_none() {
                self.policy = Some(ReadPolicy {
                    consolidation: false,
                    ..ReadPolicy::default()
                });
            }
            if self.view.is_none() {
                self.view = Some(ViewConfig {
                    max_items: 20,
                    max_characters: 12000,
                    max_candidates: 48,
                    compact: true,
                    route_before_pack: false,
                    search_mode: String::new(),
                    order: "time".to_string(),
                    ..ViewConfig::default()
                });
            }
        } else {
            if self.consolidation.is_none() {
                self.consolidation = Some(ConsolidateConfig {
                    mode: horizon_consolidate::MODE_LAYERED.to_string(),
                    link_candidates: 8,
                    ..ConsolidateConfig::default()
                });
            }
            if self.view.is_none() {
                self.view = Some(ViewConfig {
                    max_items: 20,
                    max_characters: 12000,
                    max_candidates: 48,
                    compact: true,
                    route_before_pack: true,
                    search_mode: SEARCH_MODE_GROUNDED.to_string(),
                    order: "time".to_string(),
                    ..ViewConfig::default()
                });
            }
            if self.index.is_none() {
                self.index = Some(IndexPolicy {
                    version: 1,
                    entities: true,
                    relations: true,
                    supersedes: true,
                    ..IndexPolicy::default()
                });
            }
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    #[serde(rename = "role", default)]
    pub role: String,
    #[serde(rename = "text", default)]
    pub text: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadRequest {
    #[serde(rename = "question", default)]
    pub question: String,
    #[serde(rename = "recent", default, skip_serializing_if = "Vec::is_empty")]
    pub recent: Vec<Message>,
    #[serde(rename = "scope", default, skip_serializing_if = "is_empty_scope")]
    pub scope: Scope,
    #[serde(rename = "revision", default, skip_serializing_if = "String::is_empty")]
    pub revision: String,
    #[serde(rename = "maxItems", default, skip_serializing_if = "is_zero_usize")]
    pub max_items: usize,
    #[serde(
        rename = "maxCharacters",
        default,
        skip_serializing_if = "is_zero_usize"
    )]
    pub max_characters: usize,
    #[serde(
        rename = "maxCandidates",
        default,
        skip_serializing_if = "is_zero_usize"
    )]
    pub max_candidates: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct View {
    #[serde(rename = "revision", default)]
    pub revision: String,
    #[serde(rename = "policy", default)]
    pub policy: String,
    #[serde(rename = "records", default)]
    pub records: Vec<Evidence>,
    #[serde(skip)]
    pub rank_order: Option<Vec<String>>,
    #[serde(skip)]
    pub index_revision: String,
    #[serde(rename = "index", default, skip_serializing_if = "Vec::is_empty")]
    pub index: Vec<IndexItem>,
    #[serde(rename = "needs", default)]
    pub needs: Vec<Need>,
    #[serde(rename = "stopReason", default)]
    pub stop_reason: String,
    #[serde(rename = "truncated", default)]
    pub truncated: bool,
    #[serde(rename = "indexStale", default)]
    pub index_stale: bool,
    #[serde(rename = "stats", default)]
    pub stats: ReadStats,
    #[serde(rename = "noEvidence", default, skip_serializing_if = "is_false")]
    pub no_evidence: bool,
}

pub type IndexCheckFn = Arc<dyn Fn() -> Result<(), StoreError> + Send + Sync>;

pub struct Agent {
    pub(crate) store: Arc<Store>,
    pub(crate) overlay: Option<Arc<Overlay>>,
    pub(crate) consolidator: Arc<ConsolidateEngine>,
    pub(crate) config: Config,
    pub(crate) policy_hash: String,
    pub(crate) models: Models,
    pub(crate) index_error: Option<String>,
    pub(crate) budget: Option<Arc<Budget>>,
    pub(crate) cache: Option<Arc<ModelCache>>,
    pub(crate) owns_models: bool,
    pub(crate) index_check: Option<IndexCheckFn>,
    pub(crate) config_prompts: Arc<PromptSet>,
}

pub fn open(
    s: Arc<Store>,
    directory: &str,
    config: Config,
    readonly: bool,
) -> Result<Arc<Agent>, RetrieveError> {
    let (models, budget, cache) = open_models(&config)?;
    match open_with_models_mut(s, directory, config, readonly, models) {
        Ok(mut agent) => {
            agent.budget = budget;
            agent.cache = cache;
            agent.owns_models = true;
            Ok(Arc::new(agent))
        }
        Err(err) => {
            close_model_files(budget.as_deref(), cache.as_deref());
            Err(err)
        }
    }
}

pub fn open_models(
    config: &Config,
) -> Result<(Models, Option<Arc<Budget>>, Option<Arc<ModelCache>>), RetrieveError> {
    open_models_with(config, None)
}

pub fn open_models_with(
    config: &Config,
    keys: Option<Arc<ProviderKeys>>,
) -> Result<(Models, Option<Arc<Budget>>, Option<Arc<ModelCache>>), RetrieveError> {
    Ok(llm_open_models_with(&config.models_config(), keys)?)
}

pub fn open_with_models(
    s: Arc<Store>,
    directory: &str,
    config: Config,
    readonly: bool,
    models: Models,
) -> Result<Arc<Agent>, RetrieveError> {
    open_with_models_mut(s, directory, config, readonly, models).map(Arc::new)
}

fn open_with_models_mut(
    s: Arc<Store>,
    directory: &str,
    config: Config,
    readonly: bool,
    models: Models,
) -> Result<Agent, RetrieveError> {
    let mut overlay: Option<Arc<Overlay>> = None;
    let mut index_error: Option<String> = None;
    if config.policy.as_ref().map(|p| p.consolidation).unwrap_or(true)
        && (!readonly || overlay_exists(directory))
    {
        match open_overlay_for_store(&s, directory, readonly) {
            Ok(ov) => overlay = Some(Arc::new(ov)),
            Err(err) => index_error = Some(err.to_string()),
        }
    }
    let mut agent = Agent::build(s, config, models, overlay.clone(), index_error.clone())?;
    agent.index_error = index_error;
    Ok(agent)
}

pub fn open_reader(
    s: Arc<Store>,
    directory: &str,
    config: Config,
    models: Models,
) -> Result<Arc<Agent>, RetrieveError> {
    let mut overlay: Option<Arc<Overlay>> = None;
    let mut check: Option<IndexCheckFn> = None;
    if config.policy.as_ref().map(|p| p.consolidation).unwrap_or(true) {
        match open_reader_overlay_for_store(&s, directory) {
            Ok(Some((ov, unchanged))) => {
                overlay = Some(Arc::new(ov));
                check = Some(unchanged);
            }
            Ok(None) => {}
            Err(err) => return Err(RetrieveError::Store(Arc::new(err))),
        }
    }
    let mut agent = Agent::build(s, config, models, overlay, None)?;
    agent.index_check = check;
    Ok(Arc::new(agent))
}

impl Agent {
    pub fn new(
        s: Arc<Store>,
        config: Config,
        models: Models,
        overlay: Option<Arc<Overlay>>,
    ) -> Result<Arc<Self>, RetrieveError> {
        Self::build(s, config, models, overlay, None).map(Arc::new)
    }

    pub fn validate_config_and_models(
        config: Config,
        models: Models,
    ) -> Result<(usize, i64), RetrieveError> {
        let (own, norm_models, _policy_hash, _config_prompts, policy_consolidation) =
            Self::validate_and_normalize(config, models)?;
        let max_items = own.view.as_ref().map(|v| v.max_items).unwrap_or(0);
        let mut eng = ConsolidateEngine::new(None, None, norm_models, own.consolidation);
        eng.policy_consolidation = policy_consolidation;
        let lag_bound = eng.job_window();
        Ok((max_items, lag_bound))
    }

    #[allow(clippy::type_complexity)]
    fn validate_and_normalize(
        mut config: Config,
        mut models: Models,
    ) -> Result<(Config, Models, String, Arc<PromptSet>, bool), RetrieveError> {
        if !config.read_trace_directory.is_empty()
            && !Path::new(&config.read_trace_directory).is_absolute()
        {
            return Err(RetrieveError::Invalid(
                "read trace directory must be absolute".to_string(),
            ));
        }
        if config.version != 1 {
            return Err(RetrieveError::Invalid(
                "memory strategy requires config version 1".to_string(),
            ));
        }
        if let Some(ref idx) = config.index {
            idx.validate()?;
        }
        if config.policy.is_none() {
            config.policy = Some(ReadPolicy::default());
        }
        if config.strategy != STRATEGY_SIMPLE {
            return Err(RetrieveError::Invalid(format!(
                "unknown memory strategy {:?}",
                config.strategy
            )));
        }
        if models.planner.is_none() && models.consolidator.is_some() {
            models.planner = models.consolidator.clone();
        }
        if models.judge.is_none() {
            if let Some(ref p) = models.planner {
                models.judge = p.clone().as_decider();
            }
            if models.judge.is_none() {
                if let Some(ref c) = models.consolidator {
                    models.judge = c.clone().as_decider();
                }
            }
        }
        let has_any_model =
            models.planner.is_some() || models.judge.is_some() || models.consolidator.is_some();
        if has_any_model && (models.planner.is_none() || models.judge.is_none()) {
            return Err(RetrieveError::Invalid(
                "simple memory strategy requires planner and decision models".to_string(),
            ));
        }
        if config.consolidator.is_some()
            && !ConsolidateConfig::timelines_opt(config.consolidation.as_ref())
        {
            return Err(RetrieveError::Invalid(
                "a consolidator model requires consolidation mode \"layered\"".to_string(),
            ));
        }
        if ConsolidateConfig::layered_opt(config.consolidation.as_ref())
            && (!config.allow_model_free || has_any_model)
            && (models.judge.is_none()
                || (models.consolidator.is_none() && models.planner.is_none()))
        {
            return Err(RetrieveError::Invalid(
                "layered consolidation requires a decision model and a completion model (consolidator or planner)".to_string(),
            ));
        }

        let raw_bytes_map: BTreeMap<String, Vec<u8>> = config
            .prompts
            .iter()
            .map(|(k, v)| (k.clone(), v.get().as_bytes().to_vec()))
            .collect();
        let prompts_map = check_prompts_raw(&raw_bytes_map)
            .map_err(|e| RetrieveError::Invalid(format!("prompts: {e}")))?;

        let raw = serde_json::to_string(&config)
            .map_err(|e| RetrieveError::Invalid(e.to_string()))?;
        let mut own: Config =
            serde_json::from_str(&raw).map_err(|e| RetrieveError::Invalid(e.to_string()))?;
        if !own.prompts.is_empty() {
            let mut compacted = BTreeMap::new();
            for (k, v) in &own.prompts {
                let compact_str = go_compact_json_raw(v.get());
                let rv = RawValue::from_string(compact_str)
                    .map_err(|e| RetrieveError::Invalid(e.to_string()))?;
                compacted.insert(k.clone(), rv);
            }
            own.prompts = compacted;
        }
        if !own.mode.is_empty() && own.mode != "full" && own.mode != "lite" {
            return Err(RetrieveError::Invalid(format!(
                "invalid memory config mode {:?} (must be full or lite)",
                own.mode
            )));
        }
        own.model_cache.clear();
        own.reserve_unknown_usage = false;
        own.read_override = config.read_override.clone();
        own.prompts_override = config.prompts_override.clone();
        own.allow_model_free = config.allow_model_free;
        if own.view.is_none() {
            own.view = Some(ViewConfig::default());
        }
        if let Some(ref mut v) = own.view {
            v.normalize()?;
        }
        if let Some(ref mut c) = own.consolidation {
            c.normalize()?;
        }
        let policy_consolidation = own.policy.as_ref().map(|p| p.consolidation).unwrap_or(true);
        if own
            .view
            .as_ref()
            .map(|v| v.route_before_pack)
            .unwrap_or(false)
            && (!ConsolidateConfig::timelines_opt(own.consolidation.as_ref())
                || !policy_consolidation)
        {
            return Err(RetrieveError::Invalid(
                "memory view routeBeforePack requires the timelines layer".to_string(),
            ));
        }

        let mut copy_cfg = own.clone();
        copy_cfg.mode.clear();
        copy_cfg.read_trace_directory.clear();
        let cfg_raw = serde_json::to_string(&copy_cfg).unwrap_or_default();
        let cfg_escaped = go_escape_json_html(&cfg_raw);
        let policy_hash = format!("memory-agent/simple/{}", sha256_hex(&cfg_escaped));

        let config_prompts = Arc::new(if prompts_map.is_empty() {
            PromptSet::new(&[])
        } else {
            PromptSet::new(&[prompts_map])
        });

        Ok((own, models, policy_hash, config_prompts, policy_consolidation))
    }

    fn build(
        s: Arc<Store>,
        config: Config,
        models: Models,
        overlay: Option<Arc<Overlay>>,
        index_error: Option<String>,
    ) -> Result<Self, RetrieveError> {
        let (own, models, policy_hash, config_prompts, policy_consolidation) =
            Self::validate_and_normalize(config, models)?;

        let prompts_override = own.prompts_override.clone();
        let fallback_prompts = config_prompts.clone();
        let prompts_fn: PromptsOverrideFn = Arc::new(move || {
            if let Some(ref f) = prompts_override {
                if let Some(p) = f() {
                    return Some(p);
                }
            }
            Some(fallback_prompts.clone())
        });

        let mut eng = ConsolidateEngine::new(
            Some(s.clone()),
            overlay.clone(),
            models.clone(),
            own.consolidation.clone(),
        );
        eng.policy_consolidation = policy_consolidation;
        eng.embedding = own.embedding.clone();
        eng.index_error = index_error.clone();
        eng.read_override = own.read_override.clone();
        eng.prompts_fn = Some(prompts_fn);

        Ok(Self {
            store: s,
            overlay,
            consolidator: Arc::new(eng),
            config: own,
            policy_hash,
            models,
            index_error,
            budget: None,
            cache: None,
            owns_models: false,
            index_check: None,
            config_prompts,
        })
    }

    pub(crate) fn prompts(&self) -> Arc<PromptSet> {
        if let Some(ref f) = self.config.prompts_override {
            if let Some(p) = f() {
                return p;
            }
        }
        self.config_prompts.clone()
    }

    pub fn set_clock(&self, f: ClockFn) {
        self.consolidator.set_clock(f);
    }

    pub fn store(&self) -> &Arc<Store> {
        &self.store
    }

    pub fn overlay(&self) -> Option<&Arc<Overlay>> {
        self.overlay.as_ref()
    }

    pub fn consolidator(&self) -> &Arc<ConsolidateEngine> {
        &self.consolidator
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn policy(&self) -> &str {
        &self.policy_hash
    }

    pub fn policy_hash(&self) -> &str {
        &self.policy_hash
    }

    pub fn models(&self) -> &Models {
        &self.models
    }

    pub fn budget(&self) -> Option<&Arc<Budget>> {
        self.budget.as_ref()
    }

    pub fn model_cache(&self) -> Option<&Arc<ModelCache>> {
        self.cache.as_ref()
    }

    pub fn unchanged(&self) -> Result<(), StoreError> {
        if let Some(ref check) = self.index_check {
            check()
        } else {
            Ok(())
        }
    }

    pub fn max_items(&self) -> usize {
        self.config
            .view
            .as_ref()
            .map(|v| v.max_items)
            .unwrap_or(0)
    }

    pub fn close(&self) -> Result<(), RetrieveError> {
        if self.owns_models {
            let _ = self.models.close();
        }
        if let Some(ref ov) = self.overlay {
            let _ = ov.close();
        }
        if let Some(ref c) = self.cache {
            let _ = c.close();
        }
        if let Some(ref b) = self.budget {
            b.close()?;
        }
        Ok(())
    }

    pub fn has_models(&self) -> bool {
        self.models.planner.is_some() && self.models.judge.is_some()
    }

    pub fn read(self: &Arc<Self>, ctx: &CallContext, req: ReadRequest) -> Result<View, RetrieveError> {
        if req.question.trim().is_empty() || req.question.len() > 65536 {
            return Err(RetrieveError::Invalid(
                "read requires a question of at most 65536 bytes".to_string(),
            ));
        }
        if self.models.planner.is_none() || self.models.judge.is_none() {
            if self.config.allow_model_free {
                return Err(RetrieveError::NoModelConfigured);
            }
            return Err(RetrieveError::Invalid(
                "simple memory strategy requires planner and decision models".to_string(),
            ));
        }
        if self
            .config
            .policy
            .as_ref()
            .map(|p| p.consolidation)
            .unwrap_or(true)
            && self.models.judge.is_none()
        {
            return Err(RetrieveError::Invalid(
                "reading consolidation hints requires a decision model".to_string(),
            ));
        }
        if req
            .scope
            .workspace_id
            .as_ref()
            .is_some_and(|w| !Path::new(w).is_absolute())
            || req
                .scope
                .session_id
                .as_ref()
                .is_some_and(|s| s.len() > 256)
        {
            return Err(RetrieveError::Invalid("invalid read scope".to_string()));
        }
        if self.config.view.is_none() && req.max_items != 0 {
            return Err(RetrieveError::Invalid(
                "read maxItems requires the simple strategy".to_string(),
            ));
        }
        if let Some(ref v) = self.config.view {
            if req.max_items > v.max_items {
                return Err(RetrieveError::Invalid(format!(
                    "read maxItems must be 0–{}",
                    v.max_items
                )));
            }
        }
        let mut behind = false;
        let lex_start = Instant::now();
        if self.store.catch_up_lexical().is_err() {
            if let Some(c_err) = ctx.err() {
                return Err(RetrieveError::Llm(c_err));
            }
            behind = true;
        }
        let lexical_ms = lex_start.elapsed().as_micros() as f64 / 1000.0;
        let snapshot = self.store.get(GetRequest {
            revision: req.revision.clone(),
            ids: Some(Vec::new()),
        })?;
        let mut out = self.read_simple(ctx, req, snapshot.revision, behind)?;
        out.stats.lexical_ms += lexical_ms;
        Ok(out)
    }

    // Delegations to ConsolidateEngine and Store
    pub fn consolidate(
        &self,
        ctx: &CallContext,
        req: ConsolidateRequest,
    ) -> Result<ConsolidateResult, RetrieveError> {
        if req.managed.is_none() && self.config.allow_model_free && !self.has_models() {
            return Err(RetrieveError::NoModelConfigured);
        }
        Ok(self.consolidator.consolidate(ctx, req)?)
    }

    pub fn consolidate_managed_with_commit<F>(
        &self,
        ctx: &CallContext,
        req: ConsolidateRequest,
        commit: F,
    ) -> Result<ConsolidateResult, RetrieveError>
    where
        F: FnOnce(&ConsolidateResult, &str, horizon_store::TimelineState) -> Result<(), StoreError>,
    {
        Ok(self
            .consolidator
            .consolidate_managed_with_commit(ctx, req, commit)?)
    }

    pub fn consolidate_outcome(
        &self,
        ctx: &CallContext,
        req: ConsolidateRequest,
    ) -> (ConsolidateResult, Option<RetrieveError>) {
        if req.managed.is_none() && self.config.allow_model_free && !self.has_models() {
            return (
                ConsolidateResult::default(),
                Some(RetrieveError::NoModelConfigured),
            );
        }
        let (res, err) = self.consolidator.consolidate_outcome(ctx, req);
        (res, err.map(RetrieveError::from))
    }

    pub fn backlog(&self, ctx: &CallContext, scope: &Scope) -> Result<Backlog, RetrieveError> {
        Ok(self.consolidator.backlog(ctx, scope)?)
    }

    pub fn job_window(&self) -> i64 {
        self.consolidator.job_window()
    }

    pub fn consolidated(
        &self,
        ctx: &CallContext,
        scope: &Scope,
        pending_ids: usize,
    ) -> Result<(Consolidation, bool), RetrieveError> {
        Ok(self.consolidator.consolidated(ctx, scope, pending_ids)?)
    }

    pub fn progress(&self, ctx: &CallContext, scope: &Scope) -> Result<Progress, RetrieveError> {
        Ok(self.consolidator.progress(ctx, scope)?)
    }

    pub fn warm_layer(&self, ctx: &CallContext, scope: &Scope) -> Result<(), RetrieveError> {
        Ok(self.consolidator.warm_layer(ctx, scope)?)
    }

    pub fn warm_layer_for_sources(
        &self,
        ctx: &CallContext,
        scope: &Scope,
        target_source_ids: &[String],
    ) -> Result<(), RetrieveError> {
        Ok(self
            .consolidator
            .warm_layer_for_sources(ctx, scope, target_source_ids)?)
    }

    pub fn hydrate(
        &self,
        revision: &str,
        scope: &Scope,
        ids: &[String],
    ) -> Result<Vec<Evidence>, StoreError> {
        self.store.hydrate(revision, scope.clone(), ids)
    }

    pub fn register_source(&self, req: RegisterSourceRequest) -> Result<Source, StoreError> {
        self.store.register_source(self.overlay.as_deref(), req)
    }

    pub fn backfill_degraded_links(
        &self,
        ctx: &CallContext,
        scope: &Scope,
    ) -> Result<BackfillLinksResult, RetrieveError> {
        Ok(self.consolidator.backfill_degraded_links(ctx, scope)?)
    }

    pub fn backfill_degraded_links_outcome(
        &self,
        ctx: &CallContext,
        scope: &Scope,
    ) -> (BackfillLinksResult, Option<RetrieveError>) {
        let (res, err) = self.consolidator.backfill_degraded_links_outcome(ctx, scope);
        (res, err.map(RetrieveError::from))
    }

    pub fn list_sources(&self) -> Result<SourceList, StoreError> {
        self.store.list_sources(self.overlay.as_deref())
    }

    pub fn get_source(&self, id: &str) -> Result<Source, StoreError> {
        self.store.get_source(self.overlay.as_deref(), id)
    }

    pub fn check_sources_exist(&self, ids: &[String]) -> Result<(), StoreError> {
        self.store.check_sources_exist(ids)
    }

    pub fn request_source_consolidation(
        &self,
        id: &str,
        through: &str,
    ) -> Result<Source, StoreError> {
        self.store
            .request_source_consolidation(self.overlay.as_deref(), id, through)
    }

    pub fn put_source_document(
        &self,
        mut req: PutSourceDocumentRequest,
    ) -> Result<SourceDocument, StoreError> {
        self.store.put_source_document(&mut req)
    }

    pub fn get_source_document(
        &self,
        source: &str,
        id: &str,
    ) -> Result<SourceDocument, StoreError> {
        self.store.get_source_document(source, id)
    }

    pub fn list_source_documents(&self, source: &str) -> Result<SourceDocumentList, StoreError> {
        self.store.list_source_documents(source)
    }

    pub fn list_source_documents_page(
        &self,
        source: &str,
        after: &str,
        limit: usize,
    ) -> Result<SourceDocumentList, StoreError> {
        self.store.list_source_documents_page(source, after, limit)
    }

    pub fn delete_source_document(
        &self,
        source: &str,
        id: &str,
        version: &str,
    ) -> Result<(), StoreError> {
        self.store.delete_source_document(source, id, version)
    }

    pub fn sync_source_documents(
        &self,
        mut req: SyncSourceRequest,
    ) -> Result<SyncSourceResult, StoreError> {
        self.store
            .sync_source_documents(self.overlay.as_deref(), &mut req)
    }

    pub fn delete_source(&self, id: &str, if_version: &str) -> Result<(), StoreError> {
        self.store.delete_source(id, if_version)
    }

    pub fn source_settled_watermark(&self, source_id: &str) -> Result<String, StoreError> {
        self.store
            .source_settled_watermark(self.overlay.as_deref(), source_id)
    }

    pub fn has_pending_consolidation_batch(
        &self,
        ctx: &CallContext,
        scope: &Scope,
        hold: bool,
    ) -> Result<bool, RetrieveError> {
        Ok(self.consolidator.has_pending_batch(ctx, scope, hold)?)
    }

    pub fn has_pending_consolidation_batch_for_targets(
        &self,
        ctx: &CallContext,
        scope: &Scope,
        hold: bool,
        target_source_ids: &[String],
    ) -> Result<bool, RetrieveError> {
        Ok(self
            .consolidator
            .has_pending_batch_for_targets(ctx, scope, hold, target_source_ids)?)
    }

    pub fn can_complete_small_source(
        self: &Arc<Self>,
        ctx: &CallContext,
        scope: &Scope,
    ) -> Result<bool, RetrieveError> {
        self.can_complete_small_source_for_view(ctx, scope, 0, 0)
    }

    pub fn can_complete_small_source_for_view(
        self: &Arc<Self>,
        ctx: &CallContext,
        scope: &Scope,
        max_characters: usize,
        max_candidates: usize,
    ) -> Result<bool, RetrieveError> {
        if scope.source_ids.is_empty() {
            return Ok(false);
        }
        self.store.check_sources_exist(&scope.source_ids)?;
        let snap = self.store.get(GetRequest {
            revision: String::new(),
            ids: Some(Vec::new()),
        })?;
        let (_, heads) = self.store.heads(&snap.revision, scope.clone())?;
        let mut r = SimpleRun::new(
            self.clone(),
            ReadRequest {
                scope: scope.clone(),
                max_characters,
                max_candidates,
                ..ReadRequest::default()
            },
            snap.revision,
            None,
        );
        let (_, complete) = r.complete_source_pool(ctx, &heads)?;
        Ok(complete)
    }
}
