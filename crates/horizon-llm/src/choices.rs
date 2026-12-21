use crate::context::CallContext;
use crate::errors::LlmError;
use crate::models::{Completer, CompleterWithMax, Decider, JsonCompleter, ModelsConfig, Question};
use crate::provider::{
    thinks, ModelConfig, Provider, DEEPSEEK_EFFORTS, DEFAULT_DEEPSEEK_EFFORT, REASONING_EFFORTS,
};
use horizon_safety::Usage;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

pub const ROLE_PLANNER: &str = "planner";
pub const ROLE_CONSOLIDATOR: &str = "consolidator";
pub const DEFAULT_RESPONSES_EFFORT: &str = "medium";

const CHOICE_KINDS: [&str; 3] = ["deepseek", "openai", "local"];

fn is_empty_str(s: &str) -> bool {
    s.is_empty()
}

/// Reasoning configures whether a completion model thinks and at which effort.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Reasoning {
    #[serde(rename = "thinking", default)]
    pub thinking: bool,
    #[serde(
        rename = "reasoningEffort",
        default,
        skip_serializing_if = "is_empty_str"
    )]
    pub effort: String,
}

impl ModelConfig {
    /// Candidate is the model's name among a role's candidates: `<kind>:<model>`.
    pub fn candidate(&self) -> String {
        format!("{}:{}", self.kind, self.model)
    }

    /// Efforts lists the efforts the model may think at when set at run time.
    pub fn efforts(&self) -> Vec<String> {
        if self.kind == "deepseek" {
            DEEPSEEK_EFFORTS.iter().map(|s| (*s).to_string()).collect()
        } else if self.kind == "openai" && self.api == "responses" {
            REASONING_EFFORTS[1..]
                .iter()
                .map(|s| (*s).to_string())
                .collect()
        } else {
            Vec::new()
        }
    }

    /// Reasoning reports how the configuration says the model reasons.
    pub fn reasoning(&self) -> Reasoning {
        if self.kind == "deepseek" && !self.reasoning_effort.is_empty() {
            Reasoning {
                thinking: self.thinking,
                effort: self.reasoning_effort.clone(),
            }
        } else if self.kind == "deepseek" {
            Reasoning {
                thinking: self.thinking,
                effort: DEFAULT_DEEPSEEK_EFFORT.to_string(),
            }
        } else if self.kind == "openai"
            && self.api == "responses"
            && thinks(&self.reasoning_effort)
        {
            Reasoning {
                thinking: true,
                effort: self.reasoning_effort.clone(),
            }
        } else if self.kind == "openai" && self.api == "responses" {
            Reasoning {
                thinking: false,
                effort: DEFAULT_RESPONSES_EFFORT.to_string(),
            }
        } else {
            Reasoning::default()
        }
    }

    /// CheckReasoning validates `r` against this model's supported reasoning efforts.
    pub fn check_reasoning(&self, r: &Reasoning) -> Result<(), LlmError> {
        let efforts = self.efforts();
        if efforts.is_empty() && (r.thinking || !r.effort.is_empty()) {
            return Err(LlmError::plain(format!(
                "{} does not think",
                self.candidate()
            )));
        }
        if !efforts.is_empty() && !efforts.iter().any(|e| e == &r.effort) {
            return Err(LlmError::plain(format!(
                "{} thinks at {}",
                self.candidate(),
                efforts.join(", ")
            )));
        }
        Ok(())
    }
}

pub(crate) fn check_choices(config: &ModelsConfig) -> Result<(), LlmError> {
    let mut roles: Vec<&String> = config.choices.keys().collect();
    roles.sort();
    for role in roles {
        if role != ROLE_PLANNER && role != ROLE_CONSOLIDATOR {
            return Err(LlmError::plain(format!(
                "choices names {role:?}: its roles are planner and consolidator"
            )));
        }
        let candidates = config.candidates(role);
        if candidates.is_empty() {
            return Err(LlmError::plain(format!(
                "choices.{role}: the configuration has no {role} model to switch from"
            )));
        }
        let choices = &config.choices[role];
        if choices.is_empty() {
            return Err(LlmError::plain(format!("choices.{role} lists no model")));
        }
        let mut names = vec![candidates[0].candidate()];
        for (i, choice) in choices.iter().enumerate() {
            if !CHOICE_KINDS.contains(&choice.kind.as_str()) {
                return Err(LlmError::plain(format!(
                    "choices.{role}[{i}] has kind {:?}: a choice is deepseek, openai or local",
                    choice.kind
                )));
            }
            let cand = choice.candidate();
            if names.contains(&cand) {
                return Err(LlmError::plain(format!(
                    "choices.{role}[{i}] is {cand} again: the candidates of a role have names of their own"
                )));
            }
            names.push(cand);
        }
    }
    Ok(())
}

/// RoleModel switches dynamically across candidate providers for `planner` or `consolidator`.
pub struct RoleModel {
    pub(crate) candidates: Vec<Arc<Provider>>,
    current: RwLock<Arc<Provider>>,
}

impl RoleModel {
    pub fn new(candidates: Vec<Arc<Provider>>) -> Arc<Self> {
        let first = Arc::clone(&candidates[0]);
        Arc::new(Self {
            candidates,
            current: RwLock::new(first),
        })
    }

    pub fn current(&self) -> Arc<Provider> {
        Arc::clone(&*self.current.read())
    }

    pub fn candidates(&self) -> &[Arc<Provider>] {
        &self.candidates
    }

    pub fn use_candidate(
        &self,
        candidate: &str,
        reasoning: Option<&Reasoning>,
    ) -> Result<(), LlmError> {
        for p in &self.candidates {
            if p.config().candidate() != candidate {
                continue;
            }
            p.set_reasoning(reasoning)?;
            *self.current.write() = Arc::clone(p);
            return Ok(());
        }
        Err(LlmError::plain(format!(
            "the role has no candidate {candidate:?}"
        )))
    }
}

impl Completer for RoleModel {
    fn complete(
        &self,
        ctx: &CallContext,
        system: &str,
        prompt: &str,
    ) -> Result<(String, Usage), LlmError> {
        self.current().complete(ctx, system, prompt)
    }

    fn supports_complete_with(&self) -> bool {
        true
    }

    fn complete_with(
        &self,
        ctx: &CallContext,
        system: &str,
        prompt: &str,
        max_tokens: usize,
    ) -> Result<(String, Usage), LlmError> {
        self.current()
            .complete_with(ctx, system, prompt, max_tokens)
    }

    fn supports_complete_json(&self) -> bool {
        true
    }

    fn complete_json(
        &self,
        ctx: &CallContext,
        system: &str,
        prompt: &str,
    ) -> Result<(String, Usage), LlmError> {
        self.current().complete_json(ctx, system, prompt)
    }

    fn providers(&self) -> Vec<Arc<Provider>> {
        self.candidates.clone()
    }

    fn collect_providers(self: Arc<Self>) -> Vec<Arc<Provider>> {
        self.candidates.clone()
    }

    fn select_candidate(
        &self,
        _role: &str,
        candidate: &str,
        reasoning: Option<&Reasoning>,
    ) -> Option<Result<(), LlmError>> {
        Some(self.use_candidate(candidate, reasoning))
    }

    fn as_decider(self: Arc<Self>) -> Option<Arc<dyn Decider>> {
        Some(self)
    }
}

impl CompleterWithMax for RoleModel {
    fn complete_with_max(
        &self,
        ctx: &CallContext,
        system: &str,
        prompt: &str,
        max_tokens: usize,
    ) -> Result<(String, Usage), LlmError> {
        self.current()
            .complete_with(ctx, system, prompt, max_tokens)
    }
}

impl JsonCompleter for RoleModel {
    fn complete_json_only(
        &self,
        ctx: &CallContext,
        system: &str,
        prompt: &str,
    ) -> Result<(String, Usage), LlmError> {
        self.current().complete_json(ctx, system, prompt)
    }
}

impl Decider for RoleModel {
    fn decide(
        &self,
        ctx: &CallContext,
        state: &Value,
        questions: &HashMap<String, Question>,
    ) -> Result<(HashMap<String, f64>, Usage), LlmError> {
        self.current().decide(ctx, state, questions)
    }

    fn decide_ordered(
        &self,
        ctx: &CallContext,
        state: &Value,
        questions: &BTreeMap<String, Question>,
    ) -> Result<(HashMap<String, f64>, Usage), LlmError> {
        self.current().decide_ordered(ctx, state, questions)
    }

    fn max_questions(&self) -> usize {
        self.current().max_questions()
    }

    fn providers(&self) -> Vec<Arc<Provider>> {
        self.candidates.clone()
    }

    fn collect_providers(self: Arc<Self>) -> Vec<Arc<Provider>> {
        self.candidates.clone()
    }
}
