use crate::budget::Budget;
use crate::choices::{check_choices, Reasoning, RoleModel, ROLE_CONSOLIDATOR, ROLE_PLANNER};
use crate::context::CallContext;
use crate::errors::LlmError;
use crate::keys::{kind_name, KeyCheck, ProviderKeys};
use crate::modelcache::ModelCache;
use crate::provider::{ModelConfig, Provider};
use crate::resilience::BreakerStatus;
use horizon_safety::Usage;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Question {
    #[serde(rename = "type")]
    pub question_type: String,
    #[serde(rename = "instructions")]
    pub instructions: String,
    #[serde(
        rename = "criteria",
        default,
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub criteria: BTreeMap<String, String>,
}

/// Primary text completion trait (`internal/horizon/llm.Completer`).
pub trait Completer: Send + Sync {
    fn complete(
        &self,
        ctx: &CallContext,
        system: &str,
        prompt: &str,
    ) -> Result<(String, Usage), LlmError>;

    /// Reports whether this completer supports per-call output token limits (`CompleterWithMax`).
    fn supports_complete_with(&self) -> bool {
        false
    }

    /// Completion with caller-specified output token limit (accepting replies truncated at `max_tokens`).
    fn complete_with(
        &self,
        ctx: &CallContext,
        system: &str,
        prompt: &str,
        max_tokens: usize,
    ) -> Result<(String, Usage), LlmError> {
        let _ = max_tokens;
        self.complete(ctx, system, prompt)
    }

    /// Reports whether this completer supports structured JSON-object mode (`JSONCompleter`).
    fn supports_complete_json(&self) -> bool {
        false
    }

    /// Completion requesting a JSON object reply.
    fn complete_json(
        &self,
        ctx: &CallContext,
        system: &str,
        prompt: &str,
    ) -> Result<(String, Usage), LlmError> {
        self.complete(ctx, system, prompt)
    }

    /// Optional signature name (`interface{ Name() string }` in Go).
    fn name(&self) -> Option<String> {
        None
    }

    /// Underlying `Provider` instances managed by this completer (for metrics, breakers, close).
    fn providers(&self) -> Vec<Arc<Provider>> {
        Vec::new()
    }

    /// Collects underlying `Provider` instances directly from `Arc<Self>` without requiring `self_weak`.
    fn collect_providers(self: Arc<Self>) -> Vec<Arc<Provider>> {
        self.providers()
    }

    /// Runtime candidate/reasoning switch hook used by `Models::use_candidate`.
    fn select_candidate(
        &self,
        _role: &str,
        _candidate: &str,
        _reasoning: Option<&Reasoning>,
    ) -> Option<Result<(), LlmError>> {
        None
    }

    /// Converts this completer into a `Decider` when backed by `Provider` or `RoleModel`.
    fn as_decider(self: Arc<Self>) -> Option<Arc<dyn Decider>> {
        None
    }
}

pub trait CompleterWithMax: Completer {
    fn complete_with_max(
        &self,
        ctx: &CallContext,
        system: &str,
        prompt: &str,
        max_tokens: usize,
    ) -> Result<(String, Usage), LlmError>;
}

pub trait JsonCompleter: Completer {
    fn complete_json_only(
        &self,
        ctx: &CallContext,
        system: &str,
        prompt: &str,
    ) -> Result<(String, Usage), LlmError>;
}

/// Binary probability judgement trait (`internal/horizon/llm.Decider`).
pub trait Decider: Send + Sync {
    fn decide(
        &self,
        ctx: &CallContext,
        state: &Value,
        questions: &HashMap<String, Question>,
    ) -> Result<(HashMap<String, f64>, Usage), LlmError>;

    fn decide_ordered(
        &self,
        ctx: &CallContext,
        state: &Value,
        questions: &BTreeMap<String, Question>,
    ) -> Result<(HashMap<String, f64>, Usage), LlmError> {
        let map: HashMap<String, Question> =
            questions.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        self.decide(ctx, state, &map)
    }

    fn max_questions(&self) -> usize {
        128
    }

    fn providers(&self) -> Vec<Arc<Provider>> {
        Vec::new()
    }

    fn collect_providers(self: Arc<Self>) -> Vec<Arc<Provider>> {
        self.providers()
    }
}

pub const OUTCOME_OK: &str = "ok";
pub const OUTCOME_THROTTLED: &str = "throttled";
pub const OUTCOME_INVALID: &str = "invalid";
pub const OUTCOME_REJECTED: &str = "rejected";
pub const OUTCOME_RETRYABLE: &str = "retryable";
pub const OUTCOME_FAILED: &str = "failed";
pub const OUTCOME_BREAKER_OPEN: &str = "breaker-open";
pub const OUTCOME_BULKHEAD_FULL: &str = "bulkhead-full";
pub const OUTCOME_BUDGET: &str = "budget";

#[derive(Debug, Clone, PartialEq)]
pub struct AttemptEvent {
    pub kind: String,
    pub class: String,
    pub outcome: String,
    pub attempt: usize,
    pub duration: Duration,
    pub status: u16,
    pub retried: bool,
    pub usage: Usage,
}

pub trait ModelObserver: Send + Sync {
    fn model_attempt(&self, event: AttemptEvent);
}

impl<F> ModelObserver for F
where
    F: Fn(AttemptEvent) + Send + Sync,
{
    fn model_attempt(&self, event: AttemptEvent) {
        (self)(event);
    }
}

/// Models by role (`Planner`, `Judge`, `Consolidator`).
#[derive(Clone, Default)]
pub struct Models {
    pub planner: Option<Arc<dyn Completer>>,
    pub judge: Option<Arc<dyn Decider>>,
    pub consolidator: Option<Arc<dyn Completer>>,
}

impl Models {
    pub fn providers(&self) -> Vec<Arc<Provider>> {
        let mut out: Vec<Arc<Provider>> = Vec::new();
        let mut add = |p: Arc<Provider>| {
            if !out.iter().any(|existing| Arc::ptr_eq(existing, &p)) {
                out.push(p);
            }
        };
        if let Some(planner) = &self.planner {
            for p in Arc::clone(planner).collect_providers() {
                add(p);
            }
        }
        if let Some(judge) = &self.judge {
            for p in Arc::clone(judge).collect_providers() {
                add(p);
            }
        }
        if let Some(consolidator) = &self.consolidator {
            for p in Arc::clone(consolidator).collect_providers() {
                add(p);
            }
        }
        out
    }

    pub fn observe(&self, observer: Option<Arc<dyn ModelObserver>>) {
        for p in self.providers() {
            p.set_observer(observer.clone());
        }
    }

    pub fn half_open_breakers(&self) {
        for p in self.providers() {
            p.half_open_breaker();
        }
    }

    pub fn breakers(&self) -> Vec<BreakerStatus> {
        self.providers()
            .into_iter()
            .map(|p| BreakerStatus {
                kind: p.config().kind.clone(),
                state: p.breaker_state().to_string(),
            })
            .collect()
    }

    pub fn breaker_trips(&self) -> HashMap<String, i64> {
        let mut trips = HashMap::new();
        for p in self.providers() {
            *trips.entry(p.config().kind.clone()).or_insert(0) += p.breaker_trips();
        }
        trips
    }

    pub fn rejections(&self) -> HashMap<String, i64> {
        let mut rejected = HashMap::new();
        for p in self.providers() {
            *rejected.entry(p.config().kind.clone()).or_insert(0) += p.rejections();
        }
        rejected
    }

    pub fn use_candidate(
        &self,
        role: &str,
        candidate: &str,
        reasoning: Option<&Reasoning>,
    ) -> Result<(), LlmError> {
        let model = match role {
            ROLE_PLANNER => &self.planner,
            ROLE_CONSOLIDATOR => &self.consolidator,
            _ => {
                return Err(LlmError::plain(format!(
                    "the completion roles are {ROLE_PLANNER} and {ROLE_CONSOLIDATOR}"
                )));
            }
        };
        let Some(m) = model else {
            return Err(LlmError::plain(format!("no {role} model")));
        };
        match m.select_candidate(role, candidate, reasoning) {
            Some(res) => res,
            None => Ok(()),
        }
    }

    pub fn check_key(&self, ctx: &CallContext, kind: &str, key: &str) -> Result<KeyCheck, LlmError> {
        self.check_key_at(ctx, kind, key, "")
    }

    pub fn check_key_at(
        &self,
        ctx: &CallContext,
        kind: &str,
        key: &str,
        base_url: &str,
    ) -> Result<KeyCheck, LlmError> {
        for p in self.providers() {
            if p.config().kind == kind {
                return p.check_key_at(ctx, key, base_url);
            }
        }
        Err(LlmError::key_check_unavailable(format!(
            "no model of {}",
            kind_name(kind)
        )))
    }

    pub fn close(&self) -> Result<(), LlmError> {
        self.close_within(&CallContext::background())
    }

    pub fn close_within(&self, ctx: &CallContext) -> Result<(), LlmError> {
        let providers = self.providers();
        for p in &providers {
            p.refuse();
        }
        let mut cut = Vec::new();
        for p in &providers {
            if let Err(err) = p.drain(ctx) {
                cut.push(err.to_string());
            }
        }
        if cut.is_empty() {
            Ok(())
        } else {
            Err(LlmError::plain(cut.join("; ")))
        }
    }
}

fn is_false(b: &bool) -> bool {
    !*b
}

fn is_empty_str(s: &str) -> bool {
    s.is_empty()
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelsConfig {
    #[serde(rename = "planner", default, skip_serializing_if = "Option::is_none")]
    pub planner: Option<ModelConfig>,
    #[serde(rename = "judge", default, skip_serializing_if = "Option::is_none")]
    pub judge: Option<ModelConfig>,
    #[serde(rename = "budgetFile", default, skip_serializing_if = "is_empty_str")]
    pub budget_file: String,
    #[serde(
        rename = "budgets",
        default,
        skip_serializing_if = "HashMap::is_empty"
    )]
    pub budgets: HashMap<String, f64>,
    #[serde(
        rename = "reserveUnknownUsage",
        default,
        skip_serializing_if = "is_false"
    )]
    pub reserve_unknown_usage: bool,
    #[serde(rename = "modelCache", default, skip_serializing_if = "is_empty_str")]
    pub model_cache: String,
    #[serde(
        rename = "consolidator",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub consolidator: Option<ModelConfig>,
    #[serde(
        rename = "choices",
        default,
        skip_serializing_if = "HashMap::is_empty"
    )]
    pub choices: HashMap<String, Vec<ModelConfig>>,
}

impl ModelsConfig {
    pub fn candidates(&self, role: &str) -> Vec<ModelConfig> {
        let own = match role {
            ROLE_PLANNER => self.planner.as_ref(),
            ROLE_CONSOLIDATOR => self.consolidator.as_ref(),
            _ => None,
        };
        let Some(first) = own else {
            return Vec::new();
        };
        let mut out = vec![first.clone()];
        if let Some(extra) = self.choices.get(role) {
            out.extend(extra.iter().cloned());
        }
        out
    }

    pub fn check_choices(&self) -> Result<(), LlmError> {
        check_choices(self)
    }
}

/// Reports whether a consolidation call failure counts toward batch drop mode
/// (`true` when not canceled, timed out, budget-capped, or unavailable).
pub fn counted_error(ctx: &CallContext, err: &LlmError) -> bool {
    !ctx.is_cancelled()
        && !err.is_canceled()
        && !err.is_deadline_exceeded()
        && !err.is_budget_cap()
        && !err.is_model_unavailable()
}

pub fn open_models(
    config: &ModelsConfig,
) -> Result<(Models, Option<Arc<Budget>>, Option<Arc<ModelCache>>), LlmError> {
    open_models_with(config, None)
}

pub fn open_models_with(
    config: &ModelsConfig,
    keys: Option<Arc<ProviderKeys>>,
) -> Result<(Models, Option<Arc<Budget>>, Option<Arc<ModelCache>>), LlmError> {
    if config.reserve_unknown_usage && config.budget_file.is_empty() {
        return Err(LlmError::plain("reserveUnknownUsage requires a budget file"));
    }
    config.check_choices()?;

    let budget: Option<Arc<Budget>> = if !config.budget_file.is_empty() {
        let caps_opt = if config.budgets.is_empty() {
            None
        } else {
            Some(&config.budgets)
        };
        let b = Budget::open_with_caps(&config.budget_file, caps_opt)?;
        b.set_reserve_unknown_usage(config.reserve_unknown_usage);
        Some(Arc::new(b))
    } else {
        None
    };

    let cache: Option<Arc<ModelCache>> = if !config.model_cache.is_empty() {
        match ModelCache::open(&config.model_cache) {
            Ok(c) => Some(Arc::new(c)),
            Err(err) => {
                close_model_files(budget.as_deref(), None);
                return Err(err);
            }
        }
    } else {
        None
    };

    let build_role = |name: &str,
                      own: Option<&ModelConfig>|
     -> Result<Option<Arc<dyn Completer>>, LlmError> {
        let Some(cfg) = own else {
            return Ok(None);
        };
        let mut p = Provider::new_with_keys(cfg.clone(), budget.clone(), keys.clone())?;
        p.set_cache(cache.clone());
        let first = p.into_arc();

        let Some(role_choices) = config.choices.get(name) else {
            return Ok(Some(first));
        };
        if role_choices.is_empty() {
            return Ok(Some(first));
        }
        let mut candidates = vec![first];
        for (i, choice) in role_choices.iter().enumerate() {
            let mut cp = match Provider::new_choice(choice.clone(), budget.clone(), keys.clone()) {
                Ok(p) => p,
                Err(e) => return Err(e.wrap(format!("choices.{name}[{i}]: {e}"))),
            };
            cp.set_cache(cache.clone());
            candidates.push(cp.into_arc());
        }
        Ok(Some(RoleModel::new(candidates)))
    };

    let result: Result<Models, LlmError> = (|| {
        let planner = build_role(ROLE_PLANNER, config.planner.as_ref())?;
        let judge: Option<Arc<dyn Decider>> = if let Some(jcfg) = &config.judge {
            let mut jp = Provider::new_with_keys(jcfg.clone(), budget.clone(), keys.clone())?;
            jp.set_cache(cache.clone());
            Some(jp.into_arc())
        } else {
            None
        };
        let consolidator = build_role(ROLE_CONSOLIDATOR, config.consolidator.as_ref())?;
        Ok(Models {
            planner,
            judge,
            consolidator,
        })
    })();

    match result {
        Ok(models) => Ok((models, budget, cache)),
        Err(err) => {
            close_model_files(budget.as_deref(), cache.as_deref());
            Err(err)
        }
    }
}

pub fn close_model_files(budget: Option<&Budget>, cache: Option<&ModelCache>) {
    if let Some(b) = budget {
        let _ = b.close();
    }
    if let Some(c) = cache {
        let _ = c.close();
    }
}
