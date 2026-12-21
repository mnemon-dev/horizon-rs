pub mod agent;
pub mod compose;
pub mod judge;
pub mod layer;
pub mod loop_engine;
pub mod order;
pub mod plan;
pub mod plan_joint;
pub mod pool;
pub mod simple;
pub mod source_flow;
pub mod source_search;
pub mod trace;

#[cfg(test)]
mod tests;

pub use agent::{
    open, open_models, open_models_with, open_reader, open_with_models, Agent, Config, Message,
    Need, ReadPolicy, ReadRequest, ReadStats, SafetyConfig, View, ViewConfig,
    ERR_NO_MODEL_CONFIGURED_MSG, SEARCH_MODE_GROUNDED, STRATEGY_SIMPLE,
};
pub use compose::evidence_text_units;
pub use horizon_llm::CallContext;
pub use trace::{
    with_read_trace, ReadTrace, ReadTraceSnapshot, TraceCue, TraceEvidenceSet, TraceItem,
    TraceLayerItem, TraceLinked, TracePage, TracePlannedSource, TraceRound, TraceSearch,
    TraceSourceFlow, TraceSourceScore, TraceStage,
};

use horizon_consolidate::ConsolidateError;
use horizon_llm::LlmError;
use horizon_store::StoreError;
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Clone, Error)]
pub enum RetrieveError {
    #[error("model is not configured; set OPENAI_API_KEY or DEEPSEEK_API_KEY, or configure ~/.config/mnemon-horizon/memory-config.json")]
    NoModelConfigured,

    #[error("memory model-call budget reached")]
    CallBudget,

    #[error("{0}")]
    Invalid(String),

    #[error(transparent)]
    Llm(#[from] LlmError),

    #[error(transparent)]
    Consolidate(#[from] ConsolidateError),

    #[error("{0}")]
    Store(Arc<StoreError>),

    #[error("{0}")]
    Io(String),
}

impl From<StoreError> for RetrieveError {
    fn from(e: StoreError) -> Self {
        Self::Store(Arc::new(e))
    }
}

impl RetrieveError {
    pub fn is_no_model_configured(&self) -> bool {
        matches!(self, Self::NoModelConfigured)
    }

    pub fn is_call_budget(&self) -> bool {
        matches!(self, Self::CallBudget)
    }

    pub fn is_step_aborted(&self) -> bool {
        match self {
            Self::Llm(e) => e.is_step_aborted(),
            Self::Consolidate(e) => e.is_step_aborted(),
            _ => false,
        }
    }

    pub fn is_budget_cap(&self) -> bool {
        match self {
            Self::Llm(e) => e.is_budget_cap(),
            Self::Consolidate(e) => e.is_budget_cap(),
            _ => false,
        }
    }

    pub fn is_model_unavailable(&self) -> bool {
        match self {
            Self::Llm(e) => e.is_model_unavailable(),
            Self::Consolidate(e) => e.is_model_unavailable(),
            _ => false,
        }
    }

    pub fn is_canceled(&self) -> bool {
        match self {
            Self::Llm(e) => e.is_canceled(),
            Self::Consolidate(e) => e.is_canceled(),
            _ => false,
        }
    }

    pub fn is_deadline_exceeded(&self) -> bool {
        match self {
            Self::Llm(e) => e.is_deadline_exceeded(),
            Self::Consolidate(e) => e.is_deadline_exceeded(),
            _ => false,
        }
    }

    pub fn store_error(&self) -> Option<&StoreError> {
        match self {
            Self::Store(e) => Some(e.as_ref()),
            Self::Consolidate(c) => c.store_error(),
            _ => None,
        }
    }
}
