use crate::context::CallContext;
use crate::errors::LlmError;
use crate::modelcache::{create_private_dir_all, create_private_file_if_missing};
use crate::step_hold::StepHold;
use horizon_safety::Usage;
use parking_lot::{Mutex, RwLock};
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use serde::ser::SerializeStruct;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use uuid::Uuid;

pub const UNLIMITED: f64 = f64::INFINITY;
const UNLIMITED_IN_FILE: f64 = f64::MAX;

static POSIX_MODES: AtomicBool = AtomicBool::new(!cfg!(target_os = "windows"));

#[doc(hidden)]
pub fn set_posix_modes_for_test(enabled: bool) -> bool {
    POSIX_MODES.swap(enabled, Ordering::SeqCst)
}

pub(crate) fn is_private_regular_file(path: &Path) -> bool {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(_) => return false,
    };
    if !meta.file_type().is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        if POSIX_MODES.load(Ordering::SeqCst) {
            use std::os::unix::fs::PermissionsExt;
            if (meta.permissions().mode() & 0o077) != 0 {
                return false;
            }
        }
    }
    true
}

pub fn default_cap_for_kind(kind: &str) -> Option<f64> {
    match kind {
        "jev" => Some(10.0),
        "deepseek" => Some(50.0),
        "openai" => Some(5.0),
        _ => None,
    }
}

pub fn reservation_for_kind(kind: &str) -> Option<f64> {
    match kind {
        "jev" => Some(0.01),
        "deepseek" => Some(0.25),
        "openai" => Some(0.01),
        _ => None,
    }
}

pub fn currency_for_kind(kind: &str) -> Option<&'static str> {
    match kind {
        "jev" => Some("USD"),
        "deepseek" => Some("CNY"),
        "openai" => Some("USD"),
        _ => None,
    }
}

/// PaidKinds returns the paid provider kinds and their currencies.
pub fn paid_kinds() -> HashMap<String, String> {
    let mut map = HashMap::with_capacity(3);
    map.insert("jev".to_string(), "USD".to_string());
    map.insert("deepseek".to_string(), "CNY".to_string());
    map.insert("openai".to_string(), "USD".to_string());
    map
}

fn default_caps_map() -> HashMap<String, f64> {
    let mut map = HashMap::with_capacity(3);
    map.insert("jev".to_string(), 10.0);
    map.insert("deepseek".to_string(), 50.0);
    map.insert("openai".to_string(), 5.0);
    map
}

fn check_caps(caps: &HashMap<String, f64>, allow_unlimited: bool) -> Result<(), LlmError> {
    for (kind, &cap) in caps {
        if default_cap_for_kind(kind).is_none() {
            return Err(LlmError::plain(
                "budget cap kind must be jev, deepseek or openai",
            ));
        }
        if allow_unlimited && cap.is_infinite() && cap.is_sign_positive() {
            continue;
        }
        if cap.is_nan() || cap.is_infinite() || cap < 0.0 {
            return Err(LlmError::plain(
                "budget cap must be a finite nonnegative amount",
            ));
        }
    }
    Ok(())
}

/// Durable SQLite prepare/call/settle budget ledger (`model-budget.db`).
/// Identical SQLite schema (`accounts` and `attempts` tables) to Go's `llm.Budget`.
pub struct Budget {
    db: Mutex<Option<Connection>>,
    pub(crate) reserve_unknown_usage: AtomicBool,
    caps: RwLock<HashMap<String, f64>>,
}

pub type BudgetLedger = Budget;

impl Budget {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, LlmError> {
        Self::open_with_caps(path, None)
    }

    pub fn open_with_caps(
        path: impl AsRef<Path>,
        caps: Option<&HashMap<String, f64>>,
    ) -> Result<Self, LlmError> {
        let mut resolved = default_caps_map();
        if let Some(c) = caps {
            check_caps(c, false)?;
            for (k, &v) in c {
                resolved.insert(k.clone(), v);
            }
        }

        let path = path.as_ref();
        if !path.is_absolute() {
            return Err(LlmError::plain("budget file must be an absolute path"));
        }
        if let Some(parent) = path.parent() {
            create_private_dir_all(parent)?;
        }
        create_private_file_if_missing(path)?;
        if !is_private_regular_file(path) {
            return Err(LlmError::plain("budget file must be a private regular file"));
        }

        let conn = Connection::open(path)?;
        conn.busy_timeout(Duration::from_millis(10_000))?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS accounts(kind TEXT PRIMARY KEY,cap REAL NOT NULL,spent REAL NOT NULL DEFAULT 0,held REAL NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS attempts(id TEXT PRIMARY KEY,kind TEXT NOT NULL,request_hash TEXT NOT NULL,reserved REAL NOT NULL,actual REAL,input_tokens INTEGER,output_tokens INTEGER);",
        )?;
        add_estimate_columns(&conn)?;

        Ok(Self {
            db: Mutex::new(Some(conn)),
            reserve_unknown_usage: AtomicBool::new(false),
            caps: RwLock::new(resolved),
        })
    }

    pub fn set_reserve_unknown_usage(&self, enabled: bool) {
        self.reserve_unknown_usage.store(enabled, Ordering::SeqCst);
    }

    pub fn reserve_unknown_usage(&self) -> bool {
        self.reserve_unknown_usage.load(Ordering::SeqCst)
    }

    pub fn caps(&self) -> HashMap<String, f64> {
        self.caps.read().clone()
    }

    pub fn set_caps(&self, caps: &HashMap<String, f64>) -> Result<(), LlmError> {
        check_caps(caps, true)?;
        let mut guard = self.caps.write();
        for (k, &v) in caps {
            guard.insert(k.clone(), v);
        }
        Ok(())
    }

    pub fn close(&self) -> Result<(), LlmError> {
        if let Some(conn) = self.db.lock().take() {
            conn.close().map_err(|(_, e)| LlmError::from(e))?;
        }
        Ok(())
    }

    pub fn reserve(
        &self,
        ctx: &CallContext,
        kind: &str,
        hash: &str,
    ) -> Result<String, LlmError> {
        self.reserve_amount(ctx, kind, hash, 0.0)
    }

    pub fn reserve_amount(
        &self,
        ctx: &CallContext,
        kind: &str,
        hash: &str,
        amount: f64,
    ) -> Result<String, LlmError> {
        self.reserve_within(ctx, kind, hash, amount, 1.0, Usage::default())
    }

    pub(crate) fn reserve_within(
        &self,
        ctx: &CallContext,
        kind: &str,
        hash: &str,
        amount: f64,
        share: f64,
        estimate: Usage,
    ) -> Result<String, LlmError> {
        if let Some(err) = ctx.err() {
            return Err(err);
        }
        if kind == "local" {
            return Ok(String::new());
        }
        let mut cap = match self.caps.read().get(kind).copied() {
            Some(c) => c,
            None => return Err(LlmError::plain("unknown paid model kind")),
        };
        if amount.is_nan() || amount.is_infinite() || amount < 0.0 {
            return Err(LlmError::plain("invalid reservation amount"));
        }
        let flat = reservation_for_kind(kind).unwrap_or(0.0);
        let reservation = flat.max(amount);
        if cap.is_infinite() && cap.is_sign_positive() {
            cap = UNLIMITED_IN_FILE;
        }

        let mut guard = self.db.lock();
        let conn = guard
            .as_mut()
            .ok_or_else(|| LlmError::plain("sql: database is closed"))?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        {
            let mut stmt = tx.prepare_cached(
                "INSERT INTO accounts(kind,cap) VALUES(?1,?2) ON CONFLICT(kind) DO UPDATE SET cap=excluded.cap",
            )?;
            stmt.execute(params![kind, cap])?;
        }
        let rows = {
            let mut stmt = tx.prepare_cached(
                "UPDATE accounts SET held=held+?1 WHERE kind=?2 AND spent+held+?3<=cap*?4",
            )?;
            stmt.execute(params![reservation, kind, reservation, share])?
        };
        if rows != 1 {
            return Err(refusal_error(&tx, kind, reservation, share));
        }

        let (estimate_cost, estimate_tokens): (Option<f64>, Option<i64>) =
            if estimate.input_tokens >= 1 {
                (
                    Some((estimate.usd + estimate.cny).min(reservation)),
                    Some(estimate.input_tokens as i64),
                )
            } else {
                (None, None)
            };

        let id = Uuid::new_v4().to_string();
        {
            let mut stmt = tx.prepare_cached(
                "INSERT INTO attempts(id,kind,request_hash,reserved,estimate,estimate_tokens) VALUES(?1,?2,?3,?4,?5,?6)",
            )?;
            stmt.execute(params![
                id,
                kind,
                hash,
                reservation,
                estimate_cost,
                estimate_tokens
            ])?;
        }
        tx.commit()?;
        Ok(id)
    }

    pub(crate) fn settle(
        &self,
        _ctx: &CallContext,
        id: &str,
        usage: Usage,
    ) -> Result<(), LlmError> {
        if id.is_empty() {
            return Ok(());
        }
        let mut guard = self.db.lock();
        let conn = guard
            .as_mut()
            .ok_or_else(|| LlmError::plain("sql: database is closed"))?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let (kind, held): (String, f64) = {
            let mut stmt = tx.prepare_cached(
                "SELECT kind,reserved FROM attempts WHERE id=?1 AND actual IS NULL",
            )?;
            stmt.query_row(params![id], |row| Ok((row.get(0)?, row.get(1)?)))?
        };

        let cost = usage.usd + usage.cny;
        if cost < 0.0 || (cost > held && kind != "openai") || usage.input_tokens < 1 {
            return Err(LlmError::invalid_metering());
        }
        let n = {
            let mut stmt = tx.prepare_cached(
                "UPDATE attempts SET actual=?1,input_tokens=?2,output_tokens=?3 WHERE id=?4 AND actual IS NULL",
            )?;
            stmt.execute(params![
                cost,
                usage.input_tokens as i64,
                usage.output_tokens as i64,
                id
            ])?
        };
        if n != 1 {
            return Err(LlmError::plain("model settlement changed concurrently"));
        }
        {
            let mut stmt = tx.prepare_cached(
                "UPDATE accounts SET held=held-?1,spent=spent+?2 WHERE kind=?3",
            )?;
            stmt.execute(params![held, cost, kind])?;
        }
        tx.commit()?;
        Ok(())
    }

    pub(crate) fn release(&self, _ctx: &CallContext, id: &str) -> Result<(), LlmError> {
        if id.is_empty() {
            return Ok(());
        }
        let mut guard = self.db.lock();
        let conn = guard
            .as_mut()
            .ok_or_else(|| LlmError::plain("sql: database is closed"))?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let (kind, held): (String, f64) = {
            let mut stmt = tx.prepare_cached(
                "SELECT kind,reserved FROM attempts WHERE id=?1 AND actual IS NULL",
            )?;
            stmt.query_row(params![id], |row| Ok((row.get(0)?, row.get(1)?)))?
        };
        {
            let mut stmt = tx.prepare_cached(
                "UPDATE attempts SET actual=0,input_tokens=0,output_tokens=0 WHERE id=?1 AND actual IS NULL",
            )?;
            stmt.execute(params![id])?;
        }
        {
            let mut stmt =
                tx.prepare_cached("UPDATE accounts SET held=held-?1 WHERE kind=?2")?;
            stmt.execute(params![held, kind])?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn settle_holds(&self, ctx: &CallContext) -> Result<Vec<HeldSettled>, LlmError> {
        if let Some(err) = ctx.err() {
            return Err(err);
        }
        let mut guard = self.db.lock();
        let conn = guard
            .as_mut()
            .ok_or_else(|| LlmError::plain("sql: database is closed"))?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        struct HoldRow {
            id: String,
            kind: String,
            reserved: f64,
            estimate: Option<f64>,
            tokens: Option<i64>,
        }

        let holds: Vec<HoldRow> = {
            let mut stmt = tx.prepare_cached(
                "SELECT id,kind,reserved,estimate,estimate_tokens FROM attempts WHERE actual IS NULL ORDER BY kind,rowid",
            )?;
            let rows = stmt.query_map([], |row| {
                Ok(HoldRow {
                    id: row.get(0)?,
                    kind: row.get(1)?,
                    reserved: row.get(2)?,
                    estimate: row.get(3)?,
                    tokens: row.get(4)?,
                })
            })?;
            let mut vec = Vec::new();
            for r in rows {
                vec.push(r?);
            }
            vec
        };

        let mut settled: Vec<HeldSettled> = Vec::new();
        {
            let mut upd_attempt = tx.prepare_cached(
                "UPDATE attempts SET actual=?1,input_tokens=?2,output_tokens=0 WHERE id=?3 AND actual IS NULL",
            )?;
            let mut upd_account =
                tx.prepare_cached("UPDATE accounts SET spent=spent+?1 WHERE kind=?2")?;
            for h in holds {
                let cost = match h.estimate {
                    Some(est) => est.max(0.0).min(h.reserved),
                    None => h.reserved,
                };
                let tokens = match h.tokens {
                    Some(t) => t.max(1),
                    None => 1,
                };
                upd_attempt.execute(params![cost, tokens, h.id])?;
                upd_account.execute(params![cost, h.kind])?;
                if settled.last().map(|s| s.kind.as_str()) != Some(h.kind.as_str()) {
                    settled.push(HeldSettled {
                        kind: h.kind.clone(),
                        holds: 0,
                        held: 0.0,
                        settled: 0.0,
                    });
                }
                let acc = settled.last_mut().unwrap();
                acc.holds += 1;
                acc.held += h.reserved;
                acc.settled += cost;
            }
        }

        {
            let mut stmt = tx.prepare_cached(
                "UPDATE accounts SET held=(SELECT COALESCE(SUM(reserved),0) FROM attempts WHERE attempts.kind=accounts.kind AND actual IS NULL)",
            )?;
            stmt.execute([])?;
        }
        tx.commit()?;
        Ok(settled)
    }

    pub fn accounts(&self, ctx: &CallContext) -> Result<Vec<BudgetAccount>, LlmError> {
        if let Some(err) = ctx.err() {
            return Err(err);
        }
        let guard = self.db.lock();
        let conn = guard
            .as_ref()
            .ok_or_else(|| LlmError::plain("sql: database is closed"))?;
        let caps = self.caps.read().clone();
        let mut stmt =
            conn.prepare_cached("SELECT kind,spent,held FROM accounts ORDER BY kind")?;
        let rows = stmt.query_map([], |row| {
            let kind: String = row.get(0)?;
            let spent: f64 = row.get(1)?;
            let held: f64 = row.get(2)?;
            let cap = caps.get(&kind).copied().unwrap_or(0.0);
            let unlimited = cap.is_infinite() && cap.is_sign_positive();
            Ok(BudgetAccount {
                kind,
                cap,
                spent,
                held,
                source: String::new(),
                unlimited,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Commits a peak reservation in `model-budget.db` before an external LLM/JEV step begins.
    pub fn reserve_hold(
        &self,
        ctx: &CallContext,
        kind: &str,
        request_hash: &str,
        amount: f64,
    ) -> Result<Arc<StepHold>, LlmError> {
        if kind.is_empty() || kind == "local" {
            return Ok(Arc::new(StepHold::local_or_empty(kind)));
        }
        let reserved = reservation_for_kind(kind).unwrap_or(0.0).max(amount);
        let currency = currency_for_kind(kind).unwrap_or("");
        let mut est = Usage {
            input_tokens: 1,
            ..Usage::default()
        };
        match currency {
            "CNY" => est.cny = reserved,
            "USD" => est.usd = reserved,
            _ => {}
        }
        let id = self.reserve_within(ctx, kind, request_hash, reserved, 1.0, est)?;
        Ok(Arc::new(StepHold::new(kind, id, reserved, currency)))
    }

    /// Settles a `StepHold` that was not already settled by `Provider`.
    pub fn settle_hold(
        &self,
        ctx: &CallContext,
        hold: &StepHold,
        usage: Usage,
    ) -> Result<f64, LlmError> {
        let (handled, total_cost, cur_reserved, hold_id, kind, currency) =
            hold.current_attempt_handled();
        if handled {
            return Ok(total_cost);
        }
        let mut cost = usage.usd + usage.cny;
        if hold_id.is_empty() {
            return Ok(total_cost + cost);
        }
        let mut u = usage;
        if u.input_tokens < 1 {
            u.input_tokens = 1;
        }
        if kind != "openai" && cost > cur_reserved {
            if currency == "CNY" {
                u.cny = cur_reserved;
                u.usd = 0.0;
            } else {
                u.usd = cur_reserved;
                u.cny = 0.0;
            }
            cost = cur_reserved;
        }
        self.settle(&ctx.without_cancel(), &hold_id, u)?;
        hold.record_settled(cost);
        let (_, _, _, final_cost) = hold.resolution();
        Ok(final_cost)
    }

    /// Releases a `StepHold` ONLY when the call deterministically failed before reaching the model.
    pub fn release_hold(&self, ctx: &CallContext, hold: &StepHold) -> Result<(), LlmError> {
        let (handled, _, _, hold_id, _, _) = hold.current_attempt_handled();
        if hold_id.is_empty() || handled {
            return Ok(());
        }
        self.release(&ctx.without_cancel(), &hold_id)?;
        hold.record_released();
        Ok(())
    }
}

/// Helper supporting optional `Option<&Budget>` step reservation matching Go's nil `*Budget` receiver.
pub fn reserve_step_hold(
    budget: Option<&Budget>,
    ctx: &CallContext,
    kind: &str,
    request_hash: &str,
    amount: f64,
) -> Result<Arc<StepHold>, LlmError> {
    if kind.is_empty() || kind == "local" {
        return Ok(Arc::new(StepHold::local_or_empty(kind)));
    }
    match budget {
        Some(b) => b.reserve_hold(ctx, kind, request_hash, amount),
        None => {
            let reserved = reservation_for_kind(kind).unwrap_or(0.0).max(amount);
            let currency = currency_for_kind(kind).unwrap_or("");
            Ok(Arc::new(StepHold::new(kind, "", reserved, currency)))
        }
    }
}

pub fn settle_step_hold(
    budget: Option<&Budget>,
    ctx: &CallContext,
    hold: Option<&StepHold>,
    usage: Usage,
) -> Result<f64, LlmError> {
    let Some(h) = hold else {
        return Ok(0.0);
    };
    match budget {
        Some(b) => b.settle_hold(ctx, h, usage),
        None => {
            let (handled, total_cost, _, _, _, _) = h.current_attempt_handled();
            if handled {
                Ok(total_cost)
            } else {
                Ok(total_cost + usage.usd + usage.cny)
            }
        }
    }
}

pub fn release_step_hold(
    budget: Option<&Budget>,
    ctx: &CallContext,
    hold: Option<&StepHold>,
) -> Result<(), LlmError> {
    let (Some(b), Some(h)) = (budget, hold) else {
        return Ok(());
    };
    b.release_hold(ctx, h)
}

fn refusal_error(
    tx: &rusqlite::Transaction<'_>,
    kind: &str,
    reservation: f64,
    share: f64,
) -> LlmError {
    if share >= 1.0 {
        return LlmError::budget_cap();
    }
    let fits: Option<bool> = tx
        .prepare_cached("SELECT spent+held+?1<=cap FROM accounts WHERE kind=?2")
        .ok()
        .and_then(|mut stmt| {
            stmt.query_row(params![reservation, kind], |row| row.get(0))
                .optional()
                .ok()
                .flatten()
        });
    if fits == Some(true) {
        LlmError::background_reserve()
    } else {
        LlmError::budget_cap()
    }
}

fn add_estimate_columns(conn: &Connection) -> Result<(), LlmError> {
    let mut columns = HashSet::new();
    {
        let mut stmt = conn.prepare("SELECT name FROM pragma_table_info('attempts')")?;
        let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
        for r in rows {
            columns.insert(r?);
        }
    }
    for (name, ddl) in [
        ("estimate", "estimate REAL"),
        ("estimate_tokens", "estimate_tokens INTEGER"),
    ] {
        if columns.contains(name) {
            continue;
        }
        if let Err(err) = conn.execute(&format!("ALTER TABLE attempts ADD COLUMN {ddl}"), []) {
            if !err.to_string().contains("duplicate column name") {
                return Err(LlmError::from(err));
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub struct HeldSettled {
    pub kind: String,
    pub holds: usize,
    pub held: f64,
    pub settled: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BudgetAccount {
    pub kind: String,
    pub cap: f64,
    pub spent: f64,
    pub held: f64,
    pub source: String,
    pub unlimited: bool,
}

impl Serialize for BudgetAccount {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let is_unlimited = self.unlimited || (self.cap.is_infinite() && self.cap.is_sign_positive());
        let cap_opt: Option<f64> = if !self.unlimited && !self.cap.is_infinite() {
            Some(self.cap)
        } else {
            None
        };
        let field_count = if self.source.is_empty() { 5 } else { 6 };
        let mut s = serializer.serialize_struct("BudgetAccount", field_count)?;
        s.serialize_field("kind", &self.kind)?;
        s.serialize_field("cap", &cap_opt)?;
        s.serialize_field("spent", &self.spent)?;
        s.serialize_field("held", &self.held)?;
        if !self.source.is_empty() {
            s.serialize_field("source", &self.source)?;
        }
        s.serialize_field("unlimited", &is_unlimited)?;
        s.end()
    }
}

impl<'de> Deserialize<'de> for BudgetAccount {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Raw {
            kind: String,
            cap: Option<f64>,
            spent: f64,
            held: f64,
            #[serde(default)]
            source: String,
            #[serde(default)]
            unlimited: bool,
        }
        let raw = Raw::deserialize(deserializer)?;
        Ok(BudgetAccount {
            kind: raw.kind,
            cap: raw.cap.unwrap_or(0.0),
            spent: raw.spent,
            held: raw.held,
            source: raw.source,
            unlimited: raw.unlimited,
        })
    }
}

/// Optional helper converting BTreeMap caps into HashMap caps.
pub fn caps_from_btree(map: &BTreeMap<String, f64>) -> HashMap<String, f64> {
    map.iter().map(|(k, &v)| (k.clone(), v)).collect()
}
