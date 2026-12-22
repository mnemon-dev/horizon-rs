use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::sync::{Arc, Weak};
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::{Path as AxumPath, Request};
use axum::http::StatusCode;
use axum::response::Response;
use chrono::{SecondsFormat, Utc};
use horizon_llm::{
    release_step_hold, reserve_step_hold, settle_step_hold, with_step_hold, CallContext,
    Completer, Decider, LlmError, Models, Provider, Question, Reasoning, FLAG_MODEL_UNAVAILABLE,
    ROLE_CONSOLIDATOR, ROLE_PLANNER,
};
use horizon_safety::Usage;
use horizon_store::{
    encode_request_digest, match_request_digest, normalize_step_kind, public_request_digest,
    EmbedHookFn, OperationStatus, OperationStep, Store, StoreError, StoreResult, WriteReceipt,
    OP_STATE_FAILED, OP_STATE_RUNNING, OP_STATE_SUCCEEDED, OP_STATE_UNKNOWN, STEP_STATE_PREPARED,
    TARGET_LITE_ADD, TARGET_LITE_SEARCH, TARGET_SOURCE_SEARCH, TARGET_VIEW_BUILD,
};
use parking_lot::{Condvar, Mutex};
use rusqlite::{params, OptionalExtension, Transaction};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as JsonValue};
use sha2::{Digest, Sha256};

use crate::error::{
    op_security_fence_from_err, redact_reason_from_payload, write_json, write_operation_error,
    WorkspaceError,
};
use crate::lite::insert_operation_row_in_tx;
use crate::logs::LogLevel;
use crate::middleware::{new_request_id, Gate};
use crate::private_files::decode_strict;
use crate::registry::UserEntry;
use crate::server::Server;
use crate::stores::{is_user_key, parse_url_query, user_key};
use crate::v1_records::ViewOwner;

#[derive(Clone)]
pub struct StepKindOverride(pub String);

#[derive(Clone)]
pub struct DeciderStepKindOverride(pub String);

pub fn with_op_runner(ctx: &CallContext, runner: &Arc<OpRunner>) -> CallContext {
    ctx.with_value(Arc::clone(runner))
}

pub fn op_runner_from_ctx(ctx: &CallContext) -> Option<Arc<OpRunner>> {
    ctx.get_value::<OpRunner>()
}

pub fn with_step_kind_override(ctx: &CallContext, kind: impl Into<String>) -> CallContext {
    ctx.with_value(Arc::new(StepKindOverride(kind.into())))
}

pub fn step_kind_override_from_ctx(ctx: &CallContext) -> Option<String> {
    ctx.get_value::<StepKindOverride>().map(|v| v.0.clone())
}

pub fn with_decider_step_kind_override(ctx: &CallContext, kind: impl Into<String>) -> CallContext {
    ctx.with_value(Arc::new(DeciderStepKindOverride(kind.into())))
}

pub fn decider_step_kind_override_from_ctx(ctx: &CallContext) -> Option<String> {
    ctx.get_value::<DeciderStepKindOverride>()
        .map(|v| v.0.clone())
}

pub fn check_op_runner_healthy(runner: Option<&OpRunner>) -> Result<(), WorkspaceError> {
    let Some(r) = runner else {
        return Ok(());
    };
    if r.is_aborted() {
        return Err(WorkspaceError::Llm(LlmError::new(
            horizon_llm::FLAG_STEP_ABORTED,
            "operation step aborted",
        )));
    }
    if r.is_unknown() {
        return Err(WorkspaceError::Store(StoreError::OpUnknown));
    }
    Ok(())
}

struct OpRunnerInner {
    next_idx: usize,
    aborted: bool,
    unknown: bool,
    watermarks: BTreeMap<String, String>,
}

pub struct OpRunner {
    pub op_id: String,
    pub store: Arc<Store>,
    mu: Mutex<OpRunnerInner>,
}

impl OpRunner {
    pub fn new(op_id: String, store: Arc<Store>, seed: Option<&BTreeMap<String, String>>) -> Arc<Self> {
        let mut watermarks = BTreeMap::new();
        if let Some(s) = seed {
            for (k, v) in s {
                if !k.trim().is_empty() && !v.trim().is_empty() {
                    watermarks.insert(k.clone(), v.clone());
                }
            }
        }
        Arc::new(Self {
            op_id,
            store,
            mu: Mutex::new(OpRunnerInner {
                next_idx: 0,
                aborted: false,
                unknown: false,
                watermarks,
            }),
        })
    }

    pub fn set_next_index(&self, idx: usize) {
        self.mu.lock().next_idx = idx;
    }

    pub fn next_step_index(&self) -> usize {
        let mut g = self.mu.lock();
        let idx = g.next_idx;
        g.next_idx += 1;
        idx
    }

    pub fn mark_aborted(&self) {
        self.mu.lock().aborted = true;
    }

    pub fn is_aborted(&self) -> bool {
        self.mu.lock().aborted
    }

    pub fn mark_unknown(&self) {
        self.mu.lock().unknown = true;
    }

    pub fn is_unknown(&self) -> bool {
        self.mu.lock().unknown
    }

    pub fn watermarks_clone(&self) -> Option<BTreeMap<String, String>> {
        let g = self.mu.lock();
        if g.watermarks.is_empty() {
            None
        } else {
            Some(g.watermarks.clone())
        }
    }

    pub fn record_settled_watermarks(&self, updates: &BTreeMap<String, String>) -> StoreResult<()> {
        if updates.is_empty() {
            return Ok(());
        }
        let (changed, snapshot) = {
            let mut g = self.mu.lock();
            let mut changed = false;
            for (k, v) in updates {
                if !v.is_empty() && g.watermarks.get(k) != Some(v) {
                    g.watermarks.insert(k.clone(), v.clone());
                    changed = true;
                }
            }
            (changed, g.watermarks.clone())
        };
        if !changed {
            return Ok(());
        }
        self.store.update_settled_watermarks(&self.op_id, &snapshot)
    }
}

pub struct OpStepCompleter {
    srv: Weak<Server>,
    role: String,
    step_kind: String,
    inner: Arc<dyn Completer>,
}

impl OpStepCompleter {
    pub fn wrap(
        srv: Weak<Server>,
        role: impl Into<String>,
        step_kind: impl Into<String>,
        inner: Arc<dyn Completer>,
    ) -> Arc<dyn Completer> {
        Arc::new(Self {
            srv,
            role: role.into(),
            step_kind: step_kind.into(),
            inner,
        })
    }

    fn run_complete<F>(
        &self,
        ctx: &CallContext,
        runner: &Arc<OpRunner>,
        call: F,
    ) -> Result<(String, Usage), LlmError>
    where
        F: FnOnce(&CallContext) -> Result<(String, Usage), LlmError>,
    {
        let Some(srv) = self.srv.upgrade() else {
            return call(ctx);
        };
        let step_kind = step_kind_override_from_ctx(ctx)
            .filter(|s| !s.is_empty())
            .map(|s| normalize_step_kind(&s))
            .unwrap_or_else(|| self.step_kind.clone());
        let budget_kind = srv.role_budget_kind(&self.role);
        let mut out_text = String::new();
        let mut out_usage = Usage::default();
        srv.run_metered_step(
            ctx,
            runner,
            &step_kind,
            &budget_kind,
            &budget_kind,
            "complete",
            |step_ctx| {
                let (txt, usage) = call(step_ctx)?;
                out_text = txt;
                out_usage = usage;
                Ok(usage)
            },
        )?;
        Ok((out_text, out_usage))
    }
}

impl Completer for OpStepCompleter {
    fn complete(
        &self,
        ctx: &CallContext,
        system: &str,
        prompt: &str,
    ) -> Result<(String, Usage), LlmError> {
        let Some(runner) = op_runner_from_ctx(ctx) else {
            return self.inner.complete(ctx, system, prompt);
        };
        self.run_complete(ctx, &runner, |step_ctx| {
            self.inner.complete(step_ctx, system, prompt)
        })
    }

    fn supports_complete_with(&self) -> bool {
        self.inner.supports_complete_with()
    }

    fn complete_with(
        &self,
        ctx: &CallContext,
        system: &str,
        prompt: &str,
        max_tokens: usize,
    ) -> Result<(String, Usage), LlmError> {
        if !self.inner.supports_complete_with() {
            return self.complete(ctx, system, prompt);
        }
        let Some(runner) = op_runner_from_ctx(ctx) else {
            return self.inner.complete_with(ctx, system, prompt, max_tokens);
        };
        self.run_complete(ctx, &runner, |step_ctx| {
            self.inner
                .complete_with(step_ctx, system, prompt, max_tokens)
        })
    }

    fn supports_complete_json(&self) -> bool {
        self.inner.supports_complete_json()
    }

    fn complete_json(
        &self,
        ctx: &CallContext,
        system: &str,
        prompt: &str,
    ) -> Result<(String, Usage), LlmError> {
        if !self.inner.supports_complete_json() {
            return self.complete(ctx, system, prompt);
        }
        let Some(runner) = op_runner_from_ctx(ctx) else {
            return self.inner.complete_json(ctx, system, prompt);
        };
        self.run_complete(ctx, &runner, |step_ctx| {
            self.inner.complete_json(step_ctx, system, prompt)
        })
    }

    fn name(&self) -> Option<String> {
        self.inner.name()
    }

    fn providers(&self) -> Vec<Arc<Provider>> {
        self.inner.providers()
    }

    fn select_candidate(
        &self,
        role: &str,
        candidate: &str,
        reasoning: Option<&Reasoning>,
    ) -> Option<Result<(), LlmError>> {
        self.inner.select_candidate(role, candidate, reasoning)
    }

    fn as_decider(self: Arc<Self>) -> Option<Arc<dyn Decider>> {
        let dec = Arc::clone(&self.inner).as_decider()?;
        Some(OpStepDecider::wrap(self.srv.clone(), dec))
    }
}

pub struct OpStepDecider {
    srv: Weak<Server>,
    inner: Arc<dyn Decider>,
}

impl OpStepDecider {
    pub fn wrap(srv: Weak<Server>, inner: Arc<dyn Decider>) -> Arc<dyn Decider> {
        Arc::new(Self { srv, inner })
    }
}

impl Decider for OpStepDecider {
    fn decide(
        &self,
        ctx: &CallContext,
        state: &JsonValue,
        questions: &HashMap<String, Question>,
    ) -> Result<(HashMap<String, f64>, Usage), LlmError> {
        let Some(runner) = op_runner_from_ctx(ctx) else {
            return self.inner.decide(ctx, state, questions);
        };
        let Some(srv) = self.srv.upgrade() else {
            return self.inner.decide(ctx, state, questions);
        };
        let step_kind = decider_step_kind_override_from_ctx(ctx)
            .filter(|s| !s.is_empty())
            .map(|s| normalize_step_kind(&s))
            .unwrap_or_else(|| "judge".to_string());
        let budget_kind = srv.role_budget_kind("jev");
        let mut out_map = HashMap::new();
        let mut out_usage = Usage::default();
        srv.run_metered_step(
            ctx,
            &runner,
            &step_kind,
            &budget_kind,
            &budget_kind,
            "decide",
            |step_ctx| {
                let (m, u) = self.inner.decide(step_ctx, state, questions)?;
                out_map = m;
                out_usage = u;
                Ok(u)
            },
        )?;
        Ok((out_map, out_usage))
    }

    fn max_questions(&self) -> usize {
        self.inner.max_questions()
    }

    fn providers(&self) -> Vec<Arc<Provider>> {
        self.inner.providers()
    }
}

thread_local! {
    static ACTIVE_EMBED_OP: RefCell<Option<(Weak<Server>, CallContext, Arc<OpRunner>)>> =
        const { RefCell::new(None) };
}

struct EmbedOpScopeGuard {
    prev: Option<(Weak<Server>, CallContext, Arc<OpRunner>)>,
}

impl EmbedOpScopeGuard {
    fn enter(srv: Weak<Server>, ctx: CallContext, runner: Arc<OpRunner>) -> Self {
        let prev = ACTIVE_EMBED_OP.with(|cell| cell.replace(Some((srv, ctx, runner))));
        Self { prev }
    }
}

impl Drop for EmbedOpScopeGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        ACTIVE_EMBED_OP.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

pub fn make_store_embed_hook() -> EmbedHookFn {
    Arc::new(|_count, _model, call| {
        let active = ACTIVE_EMBED_OP.with(|cell| cell.borrow().clone());
        let Some((weak_srv, ctx, runner)) = active else {
            return call();
        };
        let Some(srv) = weak_srv.upgrade() else {
            return call();
        };
        let budget_kind = srv.role_budget_kind("embed");
        let mut store_err_slot: Option<StoreError> = None;
        let res = srv.run_metered_step(
            &ctx,
            &runner,
            "embed",
            &budget_kind,
            "ollama",
            "embed",
            |_step_ctx| match call() {
                Ok(()) => Ok(Usage::default()),
                Err(se) => {
                    let msg = se.to_string();
                    store_err_slot = Some(se);
                    Err(LlmError::plain(msg))
                }
            },
        );
        match res {
            Ok(()) => Ok(()),
            Err(le) => {
                if let Some(se) = store_err_slot {
                    Err(se)
                } else {
                    Err(StoreError::other(le.to_string()))
                }
            }
        }
    })
}

pub struct OpFlightState {
    pub done: bool,
    pub result_json: Vec<u8>,
    pub status: OperationStatus,
    pub err: Option<WorkspaceError>,
}

pub struct OpFlight {
    pub user_key: String,
    pub op_id: String,
    pub target_kind: String,
    pub target_id: String,
    pub encoded_digest: String,
    pub state: Mutex<OpFlightState>,
    pub cv: Condvar,
}

impl OpFlight {
    fn new(
        user_key: String,
        op_id: String,
        target_kind: String,
        target_id: String,
        encoded_digest: String,
    ) -> Arc<Self> {
        Arc::new(Self {
            user_key,
            op_id,
            target_kind,
            target_id,
            encoded_digest,
            state: Mutex::new(OpFlightState {
                done: false,
                result_json: Vec::new(),
                status: OperationStatus::default(),
                err: None,
            }),
            cv: Condvar::new(),
        })
    }

    pub(crate) fn new_arc(
        user_key: String,
        op_id: String,
        target_kind: String,
        target_id: String,
        encoded_digest: String,
    ) -> Arc<Self> {
        Self::new(user_key, op_id, target_kind, target_id, encoded_digest)
    }

    pub(crate) fn record_outcome_pub(
        &self,
        result_json: Vec<u8>,
        status: OperationStatus,
        err: Option<&WorkspaceError>,
    ) {
        self.record_outcome(result_json, status, err);
    }

    fn record_outcome(
        &self,
        result_json: Vec<u8>,
        status: OperationStatus,
        err: Option<&WorkspaceError>,
    ) {
        let mut g = self.state.lock();
        g.result_json = result_json;
        g.status = status;
        g.err = err.cloned();
        g.done = true;
        self.cv.notify_all();
    }

    fn reconstruct_err(&self, g: &OpFlightState) -> Option<WorkspaceError> {
        g.err.clone()
    }
}

pub enum OpResultValue {
    Value(JsonValue),
    Builder(Box<dyn FnOnce(&OperationStatus) -> JsonValue + Send>),
}

#[derive(Default)]
pub struct OpHooks<'a> {
    pub verify_deliverable: Option<
        Box<
            dyn Fn(&CallContext, &OperationStatus, &[u8]) -> Result<Vec<u8>, WorkspaceError>
                + Send
                + Sync
                + 'a,
        >,
    >,
    pub around_complete: Option<
        Box<
            dyn FnOnce(&mut dyn FnMut() -> Result<(), WorkspaceError>) -> Result<(), WorkspaceError>
                + Send
                + 'a,
        >,
    >,
    pub before_commit_tx:
        Option<Box<dyn FnOnce(&Transaction<'_>) -> StoreResult<()> + Send + 'a>>,
}

/// Escapes `<`, `>`, `&`, `U+2028`, and `U+2029` inside `serde_json` output so the byte
/// representation matches Go 1.24's `encoding/json.Marshal`.
pub fn go_json_marshal_bytes<T: Serialize>(payload: &T) -> Vec<u8> {
    let raw = serde_json::to_string(payload).unwrap_or_default();
    if !raw.contains(['<', '>', '&', '\u{2028}', '\u{2029}']) {
        return raw.into_bytes();
    }
    let mut out = String::with_capacity(raw.len() + 16);
    for ch in raw.chars() {
        match ch {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            _ => out.push(ch),
        }
    }
    out.into_bytes()
}

pub fn canonical_request_digest<T: Serialize>(payload: &T) -> String {
    let raw = go_json_marshal_bytes(payload);
    let sum = Sha256::digest(&raw);
    format!("sha256:{}", hex::encode(sum))
}

impl Server {
    pub fn agent_models(self: &Arc<Self>) -> Models {
        let mut m = self.models.clone();
        if m.judge.is_none() {
            if let Some(p) = &m.planner {
                m.judge = Arc::clone(p).as_decider();
            }
            if m.judge.is_none() {
                if let Some(c) = &m.consolidator {
                    m.judge = Arc::clone(c).as_decider();
                }
            }
        }
        if m.planner.is_none() && m.consolidator.is_some() {
            m.planner = m.consolidator.clone();
        }
        let weak = Arc::downgrade(self);
        if let Some(p) = m.planner.take() {
            m.planner = Some(OpStepCompleter::wrap(
                weak.clone(),
                ROLE_PLANNER,
                "plan",
                p,
            ));
        }
        if let Some(c) = m.consolidator.take() {
            m.consolidator = Some(OpStepCompleter::wrap(
                weak.clone(),
                ROLE_CONSOLIDATOR,
                "consolidate",
                c,
            ));
        }
        if let Some(j) = m.judge.take() {
            m.judge = Some(OpStepDecider::wrap(weak, j));
        }
        m
    }

    pub fn role_budget_kind(&self, role: &str) -> String {
        match role {
            "embed" => "local".to_string(),
            "jev" | "judge" | "consolidate_cross_link" => {
                if let Some(j) = &self.config.memory_config.judge {
                    if !j.kind.is_empty() {
                        return j.kind.clone();
                    }
                }
                if self.config.memory_config.judge.is_none() {
                    if let Some(c) = &self.config.memory_config.consolidator {
                        if !c.kind.is_empty() {
                            return c.kind.clone();
                        }
                    }
                }
                "jev".to_string()
            }
            ROLE_CONSOLIDATOR => {
                if let Some(c) = &self.config.memory_config.consolidator {
                    if !c.kind.is_empty() {
                        return c.kind.clone();
                    }
                }
                if let Some(p) = &self.config.memory_config.planner {
                    if !p.kind.is_empty() {
                        return p.kind.clone();
                    }
                }
                "deepseek".to_string()
            }
            _ => {
                if let Some(p) = &self.config.memory_config.planner {
                    if !p.kind.is_empty() {
                        return p.kind.clone();
                    }
                }
                "deepseek".to_string()
            }
        }
    }

    pub fn run_metered_step<F>(
        &self,
        ctx: &CallContext,
        runner: &Arc<OpRunner>,
        step_kind: &str,
        budget_kind: &str,
        provider_kind: &str,
        call_type: &str,
        call: F,
    ) -> Result<(), LlmError>
    where
        F: FnOnce(&CallContext) -> Result<Usage, LlmError>,
    {
        let idx = runner.next_step_index();
        let hold = reserve_step_hold(
            self.budget.as_deref(),
            ctx,
            budget_kind,
            &format!("{}:{}", runner.op_id, idx),
            0.0,
        )?;
        let step = OperationStep {
            index: idx,
            kind: step_kind.to_string(),
            provider_kind: provider_kind.to_string(),
            call_type: call_type.to_string(),
            state: STEP_STATE_PREPARED.to_string(),
            reserved_cost: hold.reserved(),
            settled_cost: 0.0,
            currency: hold.currency(),
            budget_hold_id: hold.hold_id(),
            watermark: String::new(),
            updated_at: String::new(),
        };
        let uncancelled = ctx.without_cancel();
        if let Err(e) = runner.store.prepare_operation_step(&runner.op_id, step.clone()) {
            let _ = release_step_hold(self.budget.as_deref(), &uncancelled, Some(&hold));
            return Err(LlmError::plain(e.to_string()));
        }
        if let Some(hook) = &self.config.step_hook {
            if let Err(hook_err) = hook(ctx, &runner.op_id, &step) {
                if hook_err.is_step_aborted() {
                    runner.mark_aborted();
                    return Err(hook_err);
                }
                let _ = release_step_hold(self.budget.as_deref(), &uncancelled, Some(&hold));
                let _ = runner
                    .store
                    .fail_operation_step(&runner.op_id, idx, false);
                return Err(hook_err);
            }
        }

        let step_ctx = with_step_hold(ctx, Some(Arc::clone(&hold)));
        let usage = match call(&step_ctx) {
            Ok(u) => u,
            Err(call_err) => {
                if call_err.is_step_aborted() {
                    runner.mark_aborted();
                    return Err(call_err);
                }
                let (handled, released, unknown, settled_cost) = hold.resolution();
                let total_reserved = hold.total_reserved();
                let ledger_hold_id = hold.ledger_hold_id();
                if unknown {
                    runner.mark_unknown();
                    let _ = runner.store.fail_operation_step_with_ledger(
                        &runner.op_id,
                        idx,
                        true,
                        settled_cost,
                        total_reserved,
                        &ledger_hold_id,
                    );
                } else if handled && !released {
                    let _ = runner.store.fail_operation_step_with_ledger(
                        &runner.op_id,
                        idx,
                        false,
                        settled_cost,
                        total_reserved,
                        &ledger_hold_id,
                    );
                } else {
                    let _ = release_step_hold(self.budget.as_deref(), &uncancelled, Some(&hold));
                    let _ = runner.store.fail_operation_step_with_ledger(
                        &runner.op_id,
                        idx,
                        false,
                        0.0,
                        total_reserved,
                        &ledger_hold_id,
                    );
                }
                return Err(call_err);
            }
        };

        let settled_cost =
            match settle_step_hold(self.budget.as_deref(), &uncancelled, Some(&hold), usage) {
                Ok(c) => c,
                Err(err) => {
                    runner.mark_unknown();
                    let _ = runner.store.fail_operation_step_with_ledger(
                        &runner.op_id,
                        idx,
                        true,
                        hold.total_reserved(),
                        hold.total_reserved(),
                        &hold.ledger_hold_id(),
                    );
                    return Err(err);
                }
            };
        let mut currency = hold.currency();
        if currency.is_empty() {
            if usage.cny > 0.0 {
                currency = "CNY".to_string();
            } else if usage.usd > 0.0 {
                currency = "USD".to_string();
            }
        }
        runner
            .store
            .settle_operation_step_with_ledger(
                &runner.op_id,
                idx,
                settled_cost,
                hold.total_reserved(),
                &hold.ledger_hold_id(),
                &currency,
                "",
                None,
            )
            .map_err(|e| LlmError::plain(e.to_string()))
    }

    pub fn active_tenant_op_ids(&self, user_key_str: &str) -> HashMap<String, bool> {
        self.active_tenant_op_ids_except(user_key_str, "")
    }

    pub fn active_tenant_op_ids_except(
        &self,
        user_key_str: &str,
        exclude_op_id: &str,
    ) -> HashMap<String, bool> {
        let g = self.active_ops.lock();
        let mut out = HashMap::new();
        let prefix = format!("{user_key_str}\0");
        for (k, f) in g.iter() {
            if k.starts_with(&prefix) && f.op_id != exclude_op_id {
                out.insert(f.op_id.clone(), true);
            }
        }
        out
    }

    pub fn acquire_gate_slot_sync(
        &self,
        ctx: &CallContext,
        operation: &str,
        gate: Option<&Gate>,
    ) -> Result<Option<tokio::sync::OwnedSemaphorePermit>, WorkspaceError> {
        let Some(g) = gate else {
            return Ok(None);
        };
        if let Some(c_err) = ctx.err() {
            return Err(WorkspaceError::Llm(c_err));
        }
        let deadline = std::time::Instant::now() + self.admit_wait;
        loop {
            if let Ok(permit) = g.try_acquire_owned() {
                return Ok(Some(permit));
            }
            if let Some(c_err) = ctx.err() {
                return Err(WorkspaceError::Llm(c_err));
            }
            if self.base_cancel.is_cancelled() {
                return Err(WorkspaceError::Canceled);
            }
            if std::time::Instant::now() >= deadline {
                self.metrics.shed.add(operation, 1);
                self.log(
                    LogLevel::Warn,
                    format!(
                        "{operation} shed: no free slot within {:?} (limit {})",
                        self.admit_wait, g.limit
                    ),
                );
                return Err(WorkspaceError::Llm(LlmError::new(
                    FLAG_MODEL_UNAVAILABLE,
                    "model unavailable",
                )));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_operation<T, F>(
        self: &Arc<Self>,
        ctx: &CallContext,
        user: &Arc<UserEntry>,
        explicit_op_id: &str,
        client_digest: &str,
        canonical_payload: &T,
        target_kind: &str,
        target_id: &str,
        enforce_target_lock: bool,
        gate_kind: &str,
        gate: Option<&Gate>,
        seed_watermarks: Option<&BTreeMap<String, String>>,
        run: F,
    ) -> Result<(Vec<u8>, OperationStatus), WorkspaceError>
    where
        T: Serialize,
        F: FnOnce(&CallContext, &Arc<OpRunner>) -> Result<(OpResultValue, String), WorkspaceError>,
    {
        self.execute_operation_with_hooks(
            ctx,
            user,
            explicit_op_id,
            client_digest,
            canonical_payload,
            target_kind,
            target_id,
            enforce_target_lock,
            gate_kind,
            gate,
            seed_watermarks,
            OpHooks::default(),
            run,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_operation_with_hooks<'a, T, F>(
        self: &Arc<Self>,
        ctx: &CallContext,
        user: &Arc<UserEntry>,
        explicit_op_id: &str,
        client_digest: &str,
        canonical_payload: &T,
        target_kind: &str,
        target_id: &str,
        enforce_target_lock: bool,
        gate_kind: &str,
        gate: Option<&Gate>,
        seed_watermarks: Option<&BTreeMap<String, String>>,
        mut hooks: OpHooks<'a>,
        run: F,
    ) -> Result<(Vec<u8>, OperationStatus), WorkspaceError>
    where
        T: Serialize,
        F: FnOnce(&CallContext, &Arc<OpRunner>) -> Result<(OpResultValue, String), WorkspaceError>,
    {
        let mut op_id = explicit_op_id.trim().to_string();
        if op_id.is_empty() {
            op_id = format!("op_auto_{}", new_request_id());
        }
        if op_id.len() > 256 || client_digest.len() > 512 {
            return Err(WorkspaceError::Invalid(
                "invalid opId or requestDigest".to_string(),
            ));
        }
        let encoded_digest =
            encode_request_digest(client_digest, &canonical_request_digest(canonical_payload));
        let flight_key = format!("{}\0{}", user.key(), op_id);

        let existing_flight = {
            let mut g = self.active_ops.lock();
            if let Some(f) = g.get(&flight_key) {
                Some(Arc::clone(f))
            } else {
                let f = OpFlight::new(
                    user.key().to_string(),
                    op_id.clone(),
                    target_kind.to_string(),
                    target_id.to_string(),
                    encoded_digest.clone(),
                );
                g.insert(flight_key.clone(), Arc::clone(&f));
                None
            }
        };

        if let Some(f) = existing_flight {
            if !match_request_digest(&f.encoded_digest, &encoded_digest) {
                return Err(WorkspaceError::Store(StoreError::OpDigestMismatch));
            }
            let mut g = f.state.lock();
            while !g.done {
                if let Some(c_err) = ctx.err() {
                    return Err(WorkspaceError::Llm(c_err));
                }
                f.cv.wait_for(&mut g, Duration::from_millis(20));
            }
            if let Some(err) = f.reconstruct_err(&g) {
                return Err(err);
            }
            let status = g.status.clone();
            let mut raw = g.result_json.clone();
            drop(g);
            if let Some(verify) = &hooks.verify_deliverable {
                raw = verify(ctx, &status, &raw)
                    .map_err(|e| op_security_fence_from_err(&op_id, &status.result_version, e))?;
            }
            return Ok((raw, status));
        }

        let flight = {
            let g = self.active_ops.lock();
            Arc::clone(g.get(&flight_key).expect("flight inserted"))
        };

        let store = user.store();
        let op_id_for_finish = op_id.clone();
        let finish_flight = |aborted: bool,
                             res: Result<(Vec<u8>, OperationStatus), WorkspaceError>|
         -> Result<(Vec<u8>, OperationStatus), WorkspaceError> {
            self.active_ops.lock().remove(&flight_key);
            let mut aborted_status = None;
            if aborted {
                let rec_res = if !self.config.disable_recovery {
                    store.recover_operations(&self.active_tenant_op_ids(user.key()))
                } else {
                    store.recover_single_operation(&op_id_for_finish)
                };
                if rec_res.is_err() {
                    user.mark_needs_op_recovery();
                }
                aborted_status = store.get_operation(&op_id_for_finish).ok();
            }
            match &res {
                Ok((raw, st)) => flight.record_outcome(raw.clone(), st.clone(), None),
                Err(e) => flight.record_outcome(
                    Vec::new(),
                    aborted_status.unwrap_or_default(),
                    Some(e),
                ),
            }
            res
        };

        if !self.config.disable_recovery && user.take_needs_op_recovery() {
            if store
                .recover_operations(&self.active_tenant_op_ids_except(user.key(), &op_id))
                .is_err()
            {
                user.mark_needs_op_recovery();
            }
        }

        let (existing, created) = match store.create_or_get_operation(
            OperationStatus {
                op_id: op_id.clone(),
                target_kind: target_kind.to_string(),
                target_id: target_id.to_string(),
                request_digest: encoded_digest,
                settled_watermarks: seed_watermarks.cloned().unwrap_or_default(),
                ..Default::default()
            },
            enforce_target_lock,
        ) {
            Ok(pair) => pair,
            Err(e) => return finish_flight(false, Err(WorkspaceError::Store(e))),
        };

        if !created {
            match existing.state.as_str() {
                OP_STATE_UNKNOWN => {
                    return finish_flight(
                        false,
                        Err(WorkspaceError::OpUnknown {
                            op_id,
                            status: existing,
                        }),
                    );
                }
                OP_STATE_SUCCEEDED => {
                    if existing.result_json.trim().is_empty() {
                        return finish_flight(
                            false,
                            Err(WorkspaceError::OpSucceededMissingResult {
                                op_id,
                                status: existing,
                            }),
                        );
                    }
                    let mut raw = existing.result_json.as_bytes().to_vec();
                    if let Some(verify) = &hooks.verify_deliverable {
                        match verify(ctx, &existing, &raw) {
                            Ok(v) => raw = v,
                            Err(v_err) => {
                                return finish_flight(
                                    false,
                                    Err(op_security_fence_from_err(
                                        &op_id,
                                        &existing.result_version,
                                        v_err,
                                    )),
                                );
                            }
                        }
                    }
                    return finish_flight(false, Ok((raw, existing)));
                }
                OP_STATE_FAILED => {
                    return finish_flight(
                        false,
                        Err(WorkspaceError::OpFailedReplay {
                            op_id,
                            status: existing,
                        }),
                    );
                }
                _ => {}
            }
        }

        let _permit = match self.acquire_gate_slot_sync(ctx, gate_kind, gate) {
            Ok(p) => p,
            Err(e) => {
                let _ = store.finish_operation_failed_or_unknown(&op_id, false, &e.to_string());
                return finish_flight(false, Err(e));
            }
        };

        let runner = OpRunner::new(op_id.clone(), Arc::clone(&store), seed_watermarks);
        if !created {
            runner.set_next_index(existing.steps.len());
        }
        let op_ctx = with_op_runner(ctx, &runner);
        let _embed_guard =
            EmbedOpScopeGuard::enter(Arc::downgrade(self), op_ctx.clone(), Arc::clone(&runner));

        let run_res = run(&op_ctx, &runner);
        drop(_embed_guard);

        let (res_val, res_ver) = match run_res {
            Ok(pair) => pair,
            Err(run_err) => {
                if runner.is_aborted() || run_err.is_step_aborted() {
                    return finish_flight(true, Err(run_err));
                }
                let is_unknown = runner.is_unknown() || run_err.is_op_unknown();
                let _ = store.finish_operation_failed_or_unknown(
                    &op_id,
                    is_unknown,
                    &run_err.to_string(),
                );
                if is_unknown {
                    let st = store.get_operation(&op_id).unwrap_or_else(|_| OperationStatus {
                        op_id: op_id.clone(),
                        state: OP_STATE_UNKNOWN.to_string(),
                        ..Default::default()
                    });
                    return finish_flight(false, Err(WorkspaceError::OpUnknown { op_id, status: st }));
                }
                return finish_flight(false, Err(run_err));
            }
        };

        if runner.is_aborted() {
            return finish_flight(
                true,
                Err(WorkspaceError::Llm(LlmError::new(
                    horizon_llm::FLAG_STEP_ABORTED,
                    "operation step aborted",
                ))),
            );
        }

        if runner.is_unknown() {
            let _ = store.finish_operation_failed_or_unknown(
                &op_id,
                true,
                "operation step entered unknown billing state",
            );
            let st = store.get_operation(&op_id).unwrap_or_else(|_| OperationStatus {
                op_id: op_id.clone(),
                state: OP_STATE_UNKNOWN.to_string(),
                ..Default::default()
            });
            return finish_flight(false, Err(WorkspaceError::OpUnknown { op_id, status: st }));
        }

        let watermarks = runner.watermarks_clone();
        let mut res_val_opt = Some(res_val);
        let mut before_tx = hooks.before_commit_tx.take();
        let mut captured_raw: Vec<u8> = Vec::new();
        let mut captured_status = OperationStatus {
            op_id: op_id.clone(),
            target_kind: target_kind.to_string(),
            target_id: target_id.to_string(),
            state: OP_STATE_SUCCEEDED.to_string(),
            result_version: res_ver.clone(),
            settled_watermarks: watermarks.clone().unwrap_or_default(),
            ..Default::default()
        };

        let mut do_commit = || -> Result<(), WorkspaceError> {
            let rv_slot = res_val_opt
                .take()
                .ok_or_else(|| WorkspaceError::Other("commit called twice".to_string()))?;
            let before_cb = before_tx.take();
            let mut built_bytes = Vec::new();
            let mut built_st = OperationStatus::default();
            let (completed_st, completed_raw) = store
                .complete_operation_tx(
                    &op_id,
                    &res_ver,
                    watermarks.as_ref(),
                    before_cb,
                    |st| {
                        built_st = st.clone();
                        let val = match rv_slot {
                            OpResultValue::Value(v) => v,
                            OpResultValue::Builder(b) => b(st),
                        };
                        let raw = serde_json::to_string(&val)?;
                        if raw.trim().is_empty() {
                            return Err(StoreError::other(
                                "complete operation produced empty resultJSON",
                            ));
                        }
                        built_bytes = raw.as_bytes().to_vec();
                        Ok(raw)
                    },
                )
                .map_err(WorkspaceError::Store)?;

            captured_raw = if !completed_raw.is_empty() {
                completed_raw.into_bytes()
            } else {
                built_bytes
            };
            captured_status = if !completed_st.op_id.is_empty() {
                completed_st
            } else {
                built_st
            };
            Ok(())
        };

        let commit_res = if let Some(around) = hooks.around_complete.take() {
            around(&mut do_commit)
        } else {
            do_commit()
        };

        if let Err(commit_err) = commit_res {
            let _ =
                store.finish_operation_failed_or_unknown(&op_id, false, &commit_err.to_string());
            return finish_flight(false, Err(commit_err));
        }

        // If `complete_operation_tx` was still a no-op stub in `horizon-store` before `hz-store` finished
        // `timelines_ops.rs`, evaluate `res_val_opt` if unconsumed so callers still receive valid JSON!
        if captured_raw.is_empty() {
            if let Some(unconsumed) = res_val_opt.take() {
                let val = match unconsumed {
                    OpResultValue::Value(v) => v,
                    OpResultValue::Builder(b) => b(&captured_status),
                };
                captured_raw = serde_json::to_vec(&val).unwrap_or_else(|_| b"{}".to_vec());
            }
        }

        finish_flight(false, Ok((captured_raw, captured_status)))
    }

    /// Fast single-transaction execution for deterministic local operations with zero external
    /// model steps (e.g. `POST /v1/maintain`), collapsing `create_or_get_operation` and
    /// `complete_operation_tx` into a single SQLite WAL commit on the happy path while preserving
    /// 100% identical replay, target-lock, and error persistence semantics.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_local_operation_single_tx<T, F>(
        self: &Arc<Self>,
        ctx: &CallContext,
        user: &Arc<UserEntry>,
        explicit_op_id: &str,
        client_digest: &str,
        canonical_payload: &T,
        target_kind: &str,
        target_id: &str,
        enforce_target_lock: bool,
        gate_kind: &str,
        gate: Option<&Gate>,
        run: F,
    ) -> Result<(Vec<u8>, OperationStatus), WorkspaceError>
    where
        T: Serialize,
        F: FnOnce(&CallContext, &Arc<OpRunner>) -> Result<(OpResultValue, String), WorkspaceError>,
    {
        let mut op_id = explicit_op_id.trim().to_string();
        if op_id.is_empty() {
            op_id = format!("op_auto_{}", new_request_id());
        }
        if op_id.len() > 256 || client_digest.len() > 512 {
            return Err(WorkspaceError::Invalid(
                "invalid opId or requestDigest".to_string(),
            ));
        }
        let encoded_digest =
            encode_request_digest(client_digest, &canonical_request_digest(canonical_payload));
        let flight_key = format!("{}\0{}", user.key(), op_id);

        enum FlightCheck {
            Inserted(Arc<OpFlight>),
            Existing(Arc<OpFlight>),
            TargetInProgress,
        }

        let check = {
            let mut g = self.active_ops.lock();
            if let Some(f) = g.get(&flight_key) {
                FlightCheck::Existing(Arc::clone(f))
            } else if enforce_target_lock
                && !target_id.is_empty()
                && g.values().any(|f| {
                    f.user_key == user.key()
                        && f.target_kind == target_kind
                        && f.target_id == target_id
                        && f.op_id != op_id
                })
            {
                FlightCheck::TargetInProgress
            } else {
                let f = OpFlight::new(
                    user.key().to_string(),
                    op_id.clone(),
                    target_kind.to_string(),
                    target_id.to_string(),
                    encoded_digest.clone(),
                );
                g.insert(flight_key.clone(), Arc::clone(&f));
                FlightCheck::Inserted(f)
            }
        };

        let flight = match check {
            FlightCheck::TargetInProgress => {
                return Err(WorkspaceError::Store(StoreError::TargetOperationInProgress));
            }
            FlightCheck::Existing(f) => {
                if !match_request_digest(&f.encoded_digest, &encoded_digest) {
                    return Err(WorkspaceError::Store(StoreError::OpDigestMismatch));
                }
                let mut g = f.state.lock();
                while !g.done {
                    if let Some(c_err) = ctx.err() {
                        return Err(WorkspaceError::Llm(c_err));
                    }
                    f.cv.wait_for(&mut g, Duration::from_millis(20));
                }
                if let Some(err) = f.reconstruct_err(&g) {
                    return Err(err);
                }
                return Ok((g.result_json.clone(), g.status.clone()));
            }
            FlightCheck::Inserted(f) => f,
        };

        let store = user.store();
        let finish_flight = |res: Result<(Vec<u8>, OperationStatus), WorkspaceError>|
         -> Result<(Vec<u8>, OperationStatus), WorkspaceError> {
            self.active_ops.lock().remove(&flight_key);
            match &res {
                Ok((raw, st)) => flight.record_outcome(raw.clone(), st.clone(), None),
                Err(e) => flight.record_outcome(Vec::new(), OperationStatus::default(), Some(e)),
            }
            res
        };

        if !self.config.disable_recovery && user.take_needs_op_recovery() {
            if store
                .recover_operations(&self.active_tenant_op_ids_except(user.key(), &op_id))
                .is_err()
            {
                user.mark_needs_op_recovery();
            }
        }

        // Fast lock-free reader checks for replay / receipt collision / running target lock.
        match store.get_operation(&op_id) {
            Ok(existing) => {
                if existing.target_kind != target_kind
                    || !match_request_digest(existing.raw_request_digest(), &encoded_digest)
                {
                    return finish_flight(Err(WorkspaceError::Store(StoreError::OpDigestMismatch)));
                }
                match existing.state.as_str() {
                    OP_STATE_UNKNOWN => {
                        return finish_flight(Err(WorkspaceError::OpUnknown {
                            op_id,
                            status: existing,
                        }));
                    }
                    OP_STATE_SUCCEEDED => {
                        if existing.result_json.trim().is_empty() {
                            return finish_flight(Err(WorkspaceError::OpSucceededMissingResult {
                                op_id,
                                status: existing,
                            }));
                        }
                        let raw = existing.result_json.as_bytes().to_vec();
                        return finish_flight(Ok((raw, existing)));
                    }
                    OP_STATE_FAILED => {
                        return finish_flight(Err(WorkspaceError::OpFailedReplay {
                            op_id,
                            status: existing,
                        }));
                    }
                    _ => {}
                }
            }
            Err(e) if e.is_op_not_found() => {}
            Err(e) => return finish_flight(Err(WorkspaceError::Store(e))),
        }

        match store.lookup_write_receipt(&op_id) {
            Ok(Some(rec)) => {
                if !(rec.action == TARGET_LITE_ADD
                    && target_kind == TARGET_LITE_ADD
                    && match_request_digest(&rec.request_digest, &encoded_digest))
                {
                    return finish_flight(Err(WorkspaceError::Store(StoreError::OpDigestMismatch)));
                }
            }
            Ok(None) => {}
            Err(e) => return finish_flight(Err(WorkspaceError::Store(e))),
        }

        if enforce_target_lock && !target_id.is_empty() {
            if let Ok(Some(running)) = store.latest_target_operation(target_kind, target_id) {
                if running.state == OP_STATE_RUNNING && running.op_id != op_id {
                    return finish_flight(Err(WorkspaceError::Store(
                        StoreError::TargetOperationInProgress,
                    )));
                }
            }
        }

        let _permit = match self.acquire_gate_slot_sync(ctx, gate_kind, gate) {
            Ok(p) => p,
            Err(e) => {
                if store
                    .create_or_get_operation(
                        OperationStatus {
                            op_id: op_id.clone(),
                            target_kind: target_kind.to_string(),
                            target_id: target_id.to_string(),
                            request_digest: encoded_digest,
                            ..Default::default()
                        },
                        enforce_target_lock,
                    )
                    .is_ok()
                {
                    let _ = store.finish_operation_failed_or_unknown(&op_id, false, &e.to_string());
                }
                return finish_flight(Err(e));
            }
        };

        let runner = OpRunner::new(op_id.clone(), Arc::clone(&store), None);
        let op_ctx = with_op_runner(ctx, &runner);
        let (res_val, res_ver) = match run(&op_ctx, &runner) {
            Ok(pair) => pair,
            Err(run_err) => {
                let is_unknown = runner.is_unknown() || run_err.is_op_unknown();
                if store
                    .create_or_get_operation(
                        OperationStatus {
                            op_id: op_id.clone(),
                            target_kind: target_kind.to_string(),
                            target_id: target_id.to_string(),
                            request_digest: encoded_digest,
                            ..Default::default()
                        },
                        enforce_target_lock,
                    )
                    .is_ok()
                {
                    let _ = store.finish_operation_failed_or_unknown(
                        &op_id,
                        is_unknown,
                        &run_err.to_string(),
                    );
                }
                if is_unknown {
                    let st = store.get_operation(&op_id).unwrap_or_else(|_| OperationStatus {
                        op_id: op_id.clone(),
                        state: OP_STATE_UNKNOWN.to_string(),
                        ..Default::default()
                    });
                    return finish_flight(Err(WorkspaceError::OpUnknown { op_id, status: st }));
                }
                return finish_flight(Err(run_err));
            }
        };

        let watermarks = runner.watermarks_clone();
        let op_id_tx = op_id.clone();
        let tk_tx = target_kind.to_string();
        let tid_tx = target_id.to_string();
        let digest_tx = encoded_digest.clone();

        let commit_res = store.complete_operation_tx(
            &op_id,
            &res_ver,
            watermarks.as_ref(),
            Some(move |tx: &Transaction<'_>| -> StoreResult<()> {
                let exists: Option<String> = tx
                    .prepare_cached("SELECT state FROM operations WHERE op_id = ?1")?
                    .query_row(params![op_id_tx], |r| r.get(0))
                    .optional()?;
                if exists.is_none() {
                    if enforce_target_lock && !tid_tx.is_empty() {
                        let running_op: Option<String> = tx
                            .prepare_cached(
                                "SELECT op_id FROM operations WHERE target_kind = ?1 AND target_id = ?2 AND state = ?3 LIMIT 1",
                            )?
                            .query_row(params![tk_tx, tid_tx, OP_STATE_RUNNING], |r| r.get(0))
                            .optional()?;
                        if let Some(r_id) = running_op {
                            if !r_id.is_empty() && r_id != op_id_tx {
                                return Err(StoreError::TargetOperationInProgress);
                            }
                        }
                    }
                    let now = Utc::now().to_rfc3339_opts(SecondsFormat::Nanos, true);
                    insert_operation_row_in_tx(
                        tx,
                        &op_id_tx,
                        &tk_tx,
                        &tid_tx,
                        &digest_tx,
                        OP_STATE_RUNNING,
                        "",
                        "",
                        &now,
                    )?;
                }
                Ok(())
            }),
            move |st| {
                let val = match res_val {
                    OpResultValue::Value(v) => v,
                    OpResultValue::Builder(b) => b(st),
                };
                let raw = serde_json::to_string(&val)?;
                if raw.trim().is_empty() {
                    return Err(StoreError::other(
                        "complete operation produced empty resultJSON",
                    ));
                }
                Ok(raw)
            },
        );

        match commit_res {
            Ok((completed_st, completed_raw)) => {
                finish_flight(Ok((completed_raw.into_bytes(), completed_st)))
            }
            Err(e) => finish_flight(Err(WorkspaceError::Store(e))),
        }
    }

    pub fn verify_operation_result_for_read(
        self: &Arc<Self>,
        ctx: &CallContext,
        user: &Arc<UserEntry>,
        st: &OperationStatus,
    ) -> Result<Option<JsonValue>, WorkspaceError> {
        if st.state != OP_STATE_SUCCEEDED || st.result_json.trim().is_empty() {
            return Ok(None);
        }
        let raw = st.result_json.as_bytes();
        let verified_bytes = match st.target_kind.as_str() {
            TARGET_SOURCE_SEARCH | TARGET_LITE_SEARCH => {
                self.verify_search_operation_deliverable(ctx, user, st, raw)?
            }
            TARGET_VIEW_BUILD => self.verify_view_operation_deliverable(ctx, user, st, raw)?,
            _ => {
                if let Some(reason) = redact_reason_from_payload(raw) {
                    return Err(WorkspaceError::OpSecurityFence {
                        op_id: st.op_id.clone(),
                        result_version: st.result_version.clone(),
                        reason: reason.clone(),
                        message: format!("Cached operation result was redacted ({reason})"),
                    });
                }
                raw.to_vec()
            }
        };
        let val: JsonValue = serde_json::from_slice(&verified_bytes)
            .map_err(|e| WorkspaceError::Other(e.to_string()))?;
        Ok(Some(val))
    }

    pub async fn serve_operation_post(
        self: Arc<Self>,
        admin: bool,
        req: Request,
    ) -> Response {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct OpPostReq {
            #[serde(rename = "userId", default)]
            user_id: String,
            #[serde(rename = "key", default)]
            key: String,
            #[serde(rename = "opId", default)]
            op_id: String,
            #[serde(rename = "includeResult", default)]
            include_result: bool,
        }

        let (parts, body) = req.into_parts();
        let Ok(bytes) = axum::body::to_bytes(body, 16 << 10).await else {
            return write_json(
                StatusCode::BAD_REQUEST,
                &json!({"code": "invalid_operation", "error": "Invalid operation status request"}),
            );
        };
        let Ok(parsed) = decode_strict::<OpPostReq>(&bytes) else {
            return write_json(
                StatusCode::BAD_REQUEST,
                &json!({"code": "invalid_operation", "error": "Invalid operation status request"}),
            );
        };
        let mut owner = ViewOwner {
            user_id: parsed.user_id,
            key: parsed.key,
        };
        if let Err(resp) = self.resolve_owner(&parts.extensions, &mut owner) {
            return resp;
        }
        let op_id = parsed.op_id.trim().to_string();
        if op_id.is_empty() {
            return write_json(
                StatusCode::BAD_REQUEST,
                &json!({"code": "invalid_operation", "error": "opId is required"}),
            );
        }
        if self.users.try_acquire_ready_owner(admin, &owner).is_some() {
            return self.lookup_and_write_operation(admin, owner, &op_id, parsed.include_result);
        }
        let me = Arc::clone(&self);
        tokio::task::spawn_blocking(move || {
            me.lookup_and_write_operation(admin, owner, &op_id, parsed.include_result)
        })
        .await
        .unwrap_or_else(|_| {
            write_json(
                StatusCode::INTERNAL_SERVER_ERROR,
                &json!({"code": "operation_unavailable", "error": "Failed to read operation"}),
            )
        })
    }

    pub async fn serve_operation_get(
        self: Arc<Self>,
        admin: bool,
        AxumPath(op_id_raw): AxumPath<String>,
        req: Request,
    ) -> Response {
        let query_map = parse_url_query(req.uri().query().unwrap_or(""));
        let mut owner = ViewOwner {
            user_id: query_map.get("userId").cloned().unwrap_or_default(),
            key: query_map.get("key").cloned().unwrap_or_default(),
        };
        if let Err(resp) = self.resolve_owner(req.extensions(), &mut owner) {
            return resp;
        }
        let op_id = op_id_raw.trim().to_string();
        if op_id.is_empty() {
            return write_json(
                StatusCode::BAD_REQUEST,
                &json!({"code": "invalid_operation", "error": "opId is required"}),
            );
        }
        let include_result = query_map
            .get("includeResult")
            .is_some_and(|v| v == "true");
        if self.users.try_acquire_ready_owner(admin, &owner).is_some() {
            return self.lookup_and_write_operation(admin, owner, &op_id, include_result);
        }
        let me = Arc::clone(&self);
        tokio::task::spawn_blocking(move || {
            me.lookup_and_write_operation(admin, owner, &op_id, include_result)
        })
        .await
        .unwrap_or_else(|_| {
            write_json(
                StatusCode::INTERNAL_SERVER_ERROR,
                &json!({"code": "operation_unavailable", "error": "Failed to read operation"}),
            )
        })
    }

    pub fn lookup_and_write_operation(
        self: &Arc<Self>,
        admin: bool,
        owner: ViewOwner,
        op_id: &str,
        include_result: bool,
    ) -> Response {
        if !owner.key.is_empty()
            && (!admin || !is_user_key(&owner.key) || !owner.user_id.is_empty())
        {
            return write_json(
                StatusCode::BAD_REQUEST,
                &json!({"code": "invalid_operation", "error": "Invalid tenant selector"}),
            );
        }

        let (ctx, _cancel) = CallContext::background().with_timeout(Duration::from_secs(15));

        #[derive(Serialize)]
        struct OpWithResult {
            #[serde(flatten)]
            status: OperationStatus,
            #[serde(rename = "result", skip_serializing_if = "Option::is_none")]
            result: Option<JsonValue>,
        }

        let ensure_receipt_id_in_payload = |raw_json: &str, receipt_id: &str| -> String {
            if receipt_id.is_empty() || raw_json.trim().is_empty() {
                return raw_json.to_string();
            }
            let Ok(JsonValue::Object(mut m)) = serde_json::from_str::<JsonValue>(raw_json) else {
                return raw_json.to_string();
            };
            if m.contains_key("writeReceiptId") {
                return raw_json.to_string();
            }
            m.insert(
                "writeReceiptId".to_string(),
                JsonValue::String(receipt_id.to_string()),
            );
            serde_json::to_string(&JsonValue::Object(m)).unwrap_or_else(|_| raw_json.to_string())
        };

        let lookup_key =
            |key: &str| -> Result<Option<(OperationStatus, Option<JsonValue>)>, (bool, WorkspaceError)> {
                let user = match self.users.acquire_key(&ctx, key, false) {
                    Ok(Some(u)) => u,
                    Ok(None) => return Ok(None),
                    Err(e) => return Err((false, WorkspaceError::from_registry_err(e))),
                };
                let _hold = crate::registry::UserHold::new(Arc::clone(&self.users), Arc::clone(&user));
                let store = user.store();

                let op_res = store.get_operation(op_id);
                let (mut st, has_op) = match op_res {
                    Ok(s) => (s, true),
                    Err(e) if e.is_op_not_found() => (OperationStatus::default(), false),
                    Err(e) => return Err((false, WorkspaceError::Store(e))),
                };
                let opt_rec: Option<WriteReceipt> = store
                    .lookup_write_receipt(op_id)
                    .map_err(|e| (false, WorkspaceError::Store(e)))?;

                if !has_op && opt_rec.is_none() {
                    return Ok(None);
                }

                if let (true, Some(rec)) = (has_op, opt_rec.clone()) {
                    if st.target_kind != TARGET_LITE_ADD
                        || rec.action != TARGET_LITE_ADD
                        || !match_request_digest(&rec.request_digest, st.raw_request_digest())
                    {
                        return Err((
                            true,
                            WorkspaceError::OpAmbiguous {
                                op_id: op_id.to_string(),
                                operation: st,
                                write_receipt: rec,
                            },
                        ));
                    }
                    if st.write_receipt_id.is_empty() {
                        st.write_receipt_id = rec.receipt_id.clone();
                    }
                    let mut res_payload = None;
                    if include_result {
                        let mut synth = st.clone();
                        let mut merged_str =
                            ensure_receipt_id_in_payload(&rec.response_json, &rec.receipt_id);
                        if let Ok(JsonValue::Object(mut m)) =
                            serde_json::from_str::<JsonValue>(&merged_str)
                        {
                            if st.state == OP_STATE_SUCCEEDED && !st.result_json.is_empty() {
                                if let Ok(JsonValue::Object(op_res_map)) =
                                    serde_json::from_str::<JsonValue>(&st.result_json)
                                {
                                    if let Some(src_val) = op_res_map.get("source") {
                                        if !src_val.is_null() {
                                            m.insert("source".to_string(), src_val.clone());
                                        }
                                    }
                                }
                            }
                            if let Ok(st_val) = serde_json::to_value(&st) {
                                m.insert("operation".to_string(), st_val);
                            }
                            if let Ok(s) = serde_json::to_string(&JsonValue::Object(m)) {
                                merged_str = s;
                            }
                        }
                        synth.result_json = merged_str;
                        res_payload = self
                            .verify_operation_result_for_read(&ctx, &user, &synth)
                            .map_err(|e| (true, e))?;
                    }
                    return Ok(Some((st, res_payload)));
                }

                if let (false, Some(rec)) = (has_op, opt_rec) {
                    let mut resp_json = rec.response_json.clone();
                    if rec.action == TARGET_LITE_ADD {
                        resp_json = ensure_receipt_id_in_payload(&resp_json, &rec.receipt_id);
                    }
                    st = OperationStatus {
                        op_id: rec.op_id,
                        target_kind: rec.action,
                        target_id: rec.source_id,
                        request_digest: public_request_digest(&rec.request_digest).to_string(),
                        state: OP_STATE_SUCCEEDED.to_string(),
                        result_version: rec.revision,
                        result_json: resp_json,
                        write_receipt_id: rec.receipt_id,
                        steps: Vec::new(),
                        settled_watermarks: BTreeMap::new(),
                        error: String::new(),
                        created_at: rec.created_at.clone(),
                        updated_at: rec.created_at,
                        raw_request_digest: String::new(),
                    };
                }

                let mut res_payload = None;
                if include_result {
                    res_payload = self
                        .verify_operation_result_for_read(&ctx, &user, &st)
                        .map_err(|e| (true, e))?;
                }
                Ok(Some((st, res_payload)))
            };

        let write_result = |(status, result): (OperationStatus, Option<JsonValue>)| -> Response {
            if !include_result || result.is_none() {
                write_json(StatusCode::OK, &status)
            } else {
                write_json(StatusCode::OK, &OpWithResult { status, result })
            }
        };

        let write_lookup_err = |err: WorkspaceError| -> Response {
            if let Some(resp) = write_operation_error(TARGET_VIEW_BUILD, &err) {
                return resp;
            }
            write_json(
                StatusCode::INTERNAL_SERVER_ERROR,
                &json!({"code": "operation_unavailable", "error": "Failed to read operation"}),
            )
        };

        if !owner.key.is_empty() {
            return match lookup_key(&owner.key) {
                Ok(Some(pair)) => write_result(pair),
                Ok(None) => write_json(
                    StatusCode::NOT_FOUND,
                    &json!({"code": "operation_not_found", "error": "Operation not found"}),
                ),
                Err((_, e)) => write_lookup_err(e),
            };
        }

        if !owner.user_id.trim().is_empty() {
            if owner.user_id.len() > 512 {
                return write_json(
                    StatusCode::BAD_REQUEST,
                    &json!({"code": "invalid_operation", "error": "Invalid user_id"}),
                );
            }
            return match lookup_key(&user_key(&owner.user_id)) {
                Ok(Some(pair)) => write_result(pair),
                Ok(None) => write_json(
                    StatusCode::NOT_FOUND,
                    &json!({"code": "operation_not_found", "error": "Operation not found"}),
                ),
                Err((_, e)) => write_lookup_err(e),
            };
        }

        let users_dir = self.config.data_root.join("users");
        match fs::read_dir(&users_dir) {
            Ok(rd) => {
                let mut entries: Vec<_> = rd.flatten().collect();
                entries.sort_by_key(|e| e.file_name());
                for entry in entries {
                    let name = entry.file_name().to_string_lossy().to_string();
                    if !entry.file_type().is_ok_and(|ft| ft.is_dir()) || !is_user_key(&name) {
                        continue;
                    }
                    match lookup_key(&name) {
                        Ok(Some(pair)) => return write_result(pair),
                        Ok(None) => continue,
                        Err((true, e)) => return write_lookup_err(e),
                        Err((false, _)) => continue,
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => {
                return write_json(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    &json!({"code": "operation_unavailable", "error": "Failed to read operation"}),
                );
            }
        }

        write_json(
            StatusCode::NOT_FOUND,
            &json!({"code": "operation_not_found", "error": "Operation not found"}),
        )
    }
}

pub async fn read_strict_body<T: for<'de> Deserialize<'de>>(
    req: Request,
    max_bytes: usize,
) -> Result<(axum::http::request::Parts, T), (StatusCode, bool)> {
    let (parts, body) = req.into_parts();
    let bytes: Bytes = axum::body::to_bytes(body, max_bytes)
        .await
        .map_err(|_| (StatusCode::PAYLOAD_TOO_LARGE, true))?;
    let parsed =
        decode_strict::<T>(&bytes).map_err(|_| (StatusCode::BAD_REQUEST, false))?;
    Ok((parts, parsed))
}
