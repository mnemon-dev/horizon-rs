pub mod budget;
pub mod choices;
pub mod context;
pub mod errors;
pub mod keys;
pub mod modelcache;
pub mod models;
pub mod prompts;
pub mod provider;
pub mod resilience;
pub mod step_hold;
#[cfg(test)]
mod phase3_parity_tests;
#[cfg(test)]
mod tests;

pub use budget::{
    caps_from_btree, currency_for_kind, default_cap_for_kind, paid_kinds, release_step_hold,
    reservation_for_kind, reserve_step_hold, settle_step_hold, set_posix_modes_for_test, Budget,
    BudgetAccount, BudgetLedger, HeldSettled, UNLIMITED,
};
pub use choices::{
    Reasoning, RoleModel, DEFAULT_RESPONSES_EFFORT, ROLE_CONSOLIDATOR, ROLE_PLANNER,
};
pub use context::{
    consolidation_calls, step_hold_from, with_call_class, with_step_hold, CallClass, CallContext,
    CancelHandle,
};
pub use errors::{
    LlmError, FLAG_ATTEMPT_TIMEOUT, FLAG_BACKGROUND_RESERVE, FLAG_BODY_IDLE, FLAG_BREAKER_OPEN,
    FLAG_BUDGET_CAP, FLAG_BULKHEAD_FULL, FLAG_CANCELED, FLAG_DEADLINE_EXCEEDED,
    FLAG_INVALID_METERING, FLAG_KEY_CHECK_UNAVAILABLE, FLAG_KEY_REJECTED, FLAG_MODEL_UNAVAILABLE,
    FLAG_NO_CREDENTIAL, FLAG_PROMPT_ERROR, FLAG_PROVIDER_CLOSED, FLAG_REQUEST_TOO_LARGE,
    FLAG_STEP_ABORTED,
};
pub use horizon_safety::Usage;
pub use keys::{
    auto_model_config_from_env, base_url_kind, default_memory_config_path, fingerprint, key_kinds,
    kind_name, valid_base_url, valid_key, KeyCheck, KeyStatus, ProviderKeys, ENV_HORIZON_CONFIG,
    ENV_HORIZON_DATA_ROOT, ENV_HORIZON_LOCAL_BASE_URL, ENV_HORIZON_MODEL, KEY_CHECK_COMPLETION,
    KEY_CHECK_MODELS, KEY_CHECK_TIMEOUT, KEY_SOURCE_ACCOUNT, KEY_SOURCE_HOST, KEY_SOURCE_NONE,
};
pub use modelcache::ModelCache;
pub use models::{
    close_model_files, counted_error, open_models, open_models_with, AttemptEvent, Completer,
    CompleterWithMax, Decider, JsonCompleter, ModelObserver, Models, ModelsConfig, Question,
    OUTCOME_BREAKER_OPEN, OUTCOME_BUDGET, OUTCOME_BULKHEAD_FULL, OUTCOME_FAILED, OUTCOME_INVALID,
    OUTCOME_OK, OUTCOME_REJECTED, OUTCOME_RETRYABLE, OUTCOME_THROTTLED,
};
pub use prompts::{
    check_prompt, check_prompt_bytes, check_prompts, check_prompts_raw, count_word, prompt_catalog,
    PromptEntry, PromptError, PromptSet, PromptValue, PROMPT_NUMBER, PROMPT_TEXT,
};
pub use provider::{
    jev_request, jev_request_ordered, validate_answers, ModelConfig, Provider, DEEPSEEK_EFFORTS,
    DEEPSEEK_MAX_ROOM, DEEPSEEK_ROOM, DEFAULT_DEEPSEEK_EFFORT, DEFAULT_MODEL_TIMEOUT,
    DEFAULT_REASONING_TOKENS, MAX_DEEPSEEK_REASONING_TOKENS, MAX_DEEPSEEK_TOKENS, MAX_JEV_REQUEST,
    MAX_REASONING_TOKENS, MAX_REQUEST_BYTES, PROVIDER_CONNS, REASONING_EFFORTS,
};
pub use resilience::{
    BreakerStatus, BACKGROUND_ATTEMPTS, BACKGROUND_BACKOFF, BACKGROUND_CALLS,
    BACKGROUND_MAX_BACKOFF, BACKGROUND_MAX_RETRY_AFTER, BACKGROUND_SHARE, BODY_IDLE_TIMEOUT,
    BREAKER_CLOSED, BREAKER_HALF_OPEN, BREAKER_OPEN, FLUSH_ATTEMPT_TIMEOUT, FLUSH_CALLS,
    INTERACTIVE_ATTEMPTS, INTERACTIVE_BACKOFF, INTERACTIVE_CALLS, INTERACTIVE_COMPLETION_TIMEOUT,
    INTERACTIVE_DECISION_TIMEOUT, INTERACTIVE_MAX_BACKOFF, INTERACTIVE_MAX_RETRY_AFTER,
    MAX_MODEL_ATTEMPTS, MAX_REPLY_BYTES, MAX_THROTTLE_WAIT, THROTTLED_RETRIES, THROTTLE_FLOOR,
    THROTTLE_JITTER,
};
pub use step_hold::{flat_reservation, StepHold};
