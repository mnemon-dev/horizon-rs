use crate::choices::{ROLE_CONSOLIDATOR, ROLE_PLANNER};
use crate::context::CallContext;
use crate::errors::LlmError;
use crate::models::{ModelsConfig, Question};
use crate::provider::{encode_go_json, is_loopback_host, parse_go_url, ModelConfig, Provider};
use crate::resilience::format_go_duration;
use parking_lot::RwLock;
use reqwest::Url;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::time::Duration;

const KEY_KINDS: [&str; 3] = ["deepseek", "jev", "openai"];
const BASE_URL_KINDS: [&str; 2] = ["deepseek", "openai"];
const MAX_BASE_URL: usize = 512;
const MIN_KEY_LENGTH: usize = 8;
const MAX_KEY_LENGTH: usize = 512;

pub const KEY_SOURCE_ACCOUNT: &str = "account";
pub const KEY_SOURCE_HOST: &str = "host";
pub const KEY_SOURCE_NONE: &str = "none";

pub const KEY_CHECK_TIMEOUT: Duration = Duration::from_secs(10);
pub const KEY_CHECK_MODELS: &str = "models";
pub const KEY_CHECK_COMPLETION: &str = "completion";
pub(crate) const MAX_CHECK_REPLY: usize = 64 << 10;

pub fn key_kinds() -> Vec<String> {
    KEY_KINDS.iter().map(|s| (*s).to_string()).collect()
}

pub fn base_url_kind(kind: &str) -> bool {
    BASE_URL_KINDS.contains(&kind)
}

fn is_empty_str(s: &str) -> bool {
    s.is_empty()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyStatus {
    #[serde(rename = "source")]
    pub source: String,
    #[serde(rename = "fingerprint")]
    pub fingerprint: String,
    #[serde(rename = "baseURL", default, skip_serializing_if = "is_empty_str")]
    pub base_url: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyCheck {
    pub via: String,
    pub status: u16,
}

pub fn valid_base_url(raw: &str) -> bool {
    if raw.is_empty()
        || raw.len() > MAX_BASE_URL
        || raw.contains([' ', '\t', '\r', '\n'])
    {
        return false;
    }
    let Some(u) = parse_go_url(raw) else {
        return false;
    };
    !u.has_user
        && u.raw_query.is_empty()
        && u.fragment.is_empty()
        && !u.hostname.is_empty()
        && (u.scheme == "https" || (u.scheme == "http" && is_loopback_host(&u.hostname)))
}

pub fn fingerprint(key: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(key.as_bytes());
    let hex_str = hex::encode(hasher.finalize());
    hex_str[..12].to_string()
}

pub fn valid_key(key: &str) -> bool {
    if key.len() < MIN_KEY_LENGTH || key.len() > MAX_KEY_LENGTH {
        return false;
    }
    key.bytes().all(|b| b > b' ' && b <= b'~')
}

pub fn kind_name(kind: &str) -> &str {
    match kind {
        "deepseek" | "jev" | "openai" | "local" => kind,
        _ => "a kind that is not deepseek, jev or openai",
    }
}

#[derive(Debug, Clone, Default)]
struct AccountKeys {
    keys: HashMap<String, String>,
    base_urls: HashMap<String, String>,
}

/// Thread-safe BYOK credential store (`internal/horizon/llm/keys.go`).
#[derive(Debug)]
pub struct ProviderKeys {
    kinds: Vec<String>,
    host_env: HashMap<String, String>,
    host_base: HashMap<String, String>,
    account: RwLock<AccountKeys>,
}

impl ProviderKeys {
    pub fn new(config: &ModelsConfig) -> Self {
        let mut host_env: HashMap<String, String> = HashMap::new();
        let mut host_base: HashMap<String, String> = HashMap::new();

        let mut models: Vec<&ModelConfig> = Vec::new();
        if let Some(p) = &config.planner {
            models.push(p);
        }
        if let Some(j) = &config.judge {
            models.push(j);
        }
        if let Some(c) = &config.consolidator {
            models.push(c);
        }
        for role in [ROLE_PLANNER, ROLE_CONSOLIDATOR] {
            if let Some(choices) = config.choices.get(role) {
                for m in choices {
                    models.push(m);
                }
            }
        }

        for m in models {
            if !KEY_KINDS.contains(&m.kind.as_str()) {
                continue;
            }
            if !host_env.contains_key(&m.kind) {
                host_env.insert(m.kind.clone(), m.key_env.clone());
                if base_url_kind(&m.kind) {
                    host_base.insert(m.kind.clone(), m.base_url.clone());
                }
            }
        }

        let mut kinds = Vec::new();
        for k in KEY_KINDS {
            if host_env.contains_key(k) {
                kinds.push(k.to_string());
            }
        }

        Self {
            kinds,
            host_env,
            host_base,
            account: RwLock::new(AccountKeys::default()),
        }
    }

    pub fn kinds(&self) -> Vec<String> {
        self.kinds.clone()
    }

    pub fn uses(&self, kind: &str) -> bool {
        self.kinds.iter().any(|k| k == kind)
    }

    pub fn keyed(&self, config: &ModelConfig) -> bool {
        config.key_env.is_empty() || !self.credential(&config.kind, &config.key_env).is_empty()
    }

    pub fn account(&self) -> HashMap<String, String> {
        self.account.read().keys.clone()
    }

    pub fn account_base_urls(&self) -> HashMap<String, String> {
        self.account.read().base_urls.clone()
    }

    pub(crate) fn base_url(&self, kind: &str) -> String {
        self.account
            .read()
            .base_urls
            .get(kind)
            .cloned()
            .unwrap_or_default()
    }

    pub fn set_account(&self, keys: Option<&HashMap<String, String>>) -> Result<(), LlmError> {
        self.set_account_with(keys, None)
    }

    pub fn set_account_with(
        &self,
        keys: Option<&HashMap<String, String>>,
        base_urls: Option<&HashMap<String, String>>,
    ) -> Result<(), LlmError> {
        let mut next = AccountKeys::default();
        if let Some(km) = keys {
            let mut sorted_kinds: Vec<&String> = km.keys().collect();
            sorted_kinds.sort();
            for kind in sorted_kinds {
                let val = &km[kind];
                if !self.uses(kind) {
                    return Err(LlmError::plain(format!(
                        "account keys: the configuration has no model of {}",
                        kind_name(kind)
                    )));
                }
                if !valid_key(val) {
                    return Err(LlmError::plain(format!(
                        "account keys: the {kind} key is not 8 to 512 printable ASCII characters without spaces"
                    )));
                }
                next.keys.insert(kind.clone(), val.clone());
            }
        }

        if let Some(bm) = base_urls {
            let mut sorted_kinds: Vec<&String> = bm.keys().collect();
            sorted_kinds.sort();
            for kind in sorted_kinds {
                let val = &bm[kind];
                if !base_url_kind(kind) {
                    return Err(LlmError::plain(format!(
                        "account keys: {} takes no base URL",
                        kind_name(kind)
                    )));
                }
                if next.keys.get(kind).map(|s| s.is_empty()).unwrap_or(true) {
                    return Err(LlmError::plain(format!(
                        "account keys: a {kind} base URL needs the account's {kind} key"
                    )));
                }
                if !valid_base_url(val) {
                    return Err(LlmError::plain(format!(
                        "account keys: the {kind} base URL is not an https URL (or http on loopback) without user, query or fragment"
                    )));
                }
                next.base_urls.insert(kind.clone(), val.clone());
            }
        }

        *self.account.write() = next;
        Ok(())
    }

    pub(crate) fn credential(&self, kind: &str, key_env: &str) -> String {
        if let Some(k) = self.account.read().keys.get(kind) {
            if !k.is_empty() {
                return k.clone();
            }
        }
        host_credential(key_env)
    }

    pub fn status(&self) -> BTreeMap<String, KeyStatus> {
        let mut out = BTreeMap::new();
        let account = self.account.read().clone();
        for kind in &self.kinds {
            let mut base = self.host_base.get(kind).cloned().unwrap_or_default();
            if let Some(acc_base) = account.base_urls.get(kind) {
                if !acc_base.is_empty() {
                    base = acc_base.clone();
                }
            }
            if let Some(key) = account.keys.get(kind) {
                if !key.is_empty() {
                    out.insert(
                        kind.clone(),
                        KeyStatus {
                            source: KEY_SOURCE_ACCOUNT.to_string(),
                            fingerprint: fingerprint(key),
                            base_url: base,
                        },
                    );
                    continue;
                }
            }
            let host = self
                .host_env
                .get(kind)
                .map(|env| host_credential(env))
                .unwrap_or_default();
            if host.is_empty() {
                out.insert(
                    kind.clone(),
                    KeyStatus {
                        source: KEY_SOURCE_NONE.to_string(),
                        fingerprint: String::new(),
                        base_url: base,
                    },
                );
            } else {
                out.insert(
                    kind.clone(),
                    KeyStatus {
                        source: KEY_SOURCE_HOST.to_string(),
                        fingerprint: fingerprint(&host),
                        base_url: base,
                    },
                );
            }
        }
        out
    }
}

pub(crate) fn host_credential(key_env: &str) -> String {
    if key_env.is_empty() {
        return String::new();
    }
    std::env::var(key_env).unwrap_or_default()
}

pub const ENV_HORIZON_DATA_ROOT: &str = "MNEMON_HORIZON_DATA_ROOT";
pub const ENV_HORIZON_CONFIG: &str = "MNEMON_HORIZON_CONFIG";
pub const ENV_HORIZON_MODEL: &str = "MNEMON_HORIZON_MODEL";
pub const ENV_HORIZON_LOCAL_BASE_URL: &str = "MNEMON_HORIZON_LOCAL_BASE_URL";

fn trimmed_env(name: &str) -> Option<String> {
    let val = std::env::var(name).ok()?;
    let trimmed = val.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Returns `~/.config/mnemon-horizon/memory-config.json` (or `$MNEMON_HORIZON_CONFIG` if set).
pub fn default_memory_config_path() -> Result<std::path::PathBuf, LlmError> {
    if let Some(raw) = trimmed_env(ENV_HORIZON_CONFIG) {
        let p = std::path::PathBuf::from(&raw);
        if p.is_absolute() {
            return Ok(p);
        }
        let cwd = std::env::current_dir()?;
        return Ok(cwd.join(p));
    }
    let home = trimmed_env("HOME")
        .or_else(|| trimmed_env("USERPROFILE"))
        .ok_or_else(|| {
            LlmError::plain("cannot resolve home directory for default memory-config.json")
        })?;
    Ok(std::path::PathBuf::from(home)
        .join(".config")
        .join("mnemon-horizon")
        .join("memory-config.json"))
}

/// Auto-wires a `ModelConfig` from `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, or
/// `MNEMON_HORIZON_LOCAL_BASE_URL`. Returns `None` in a blank environment so
/// zero-credential commands never activate an LLM client.
pub fn auto_model_config_from_env() -> Option<ModelConfig> {
    if trimmed_env("OPENAI_API_KEY").is_some() {
        let model = trimmed_env(ENV_HORIZON_MODEL).unwrap_or_else(|| "gpt-4.1-mini".to_string());
        let base_url = trimmed_env("OPENAI_BASE_URL")
            .unwrap_or_else(|| "https://api.openai.com/v1".to_string());
        let (price_in, price_out) = if model != "gpt-4.1-mini" && model != "gpt-4o-mini" {
            (0.40, 1.60)
        } else {
            (0.0, 0.0)
        };
        return Some(ModelConfig {
            kind: "openai".to_string(),
            model,
            base_url,
            key_env: "OPENAI_API_KEY".to_string(),
            api: "chat".to_string(),
            price_in,
            price_out,
            ..ModelConfig::default()
        });
    }
    if trimmed_env("DEEPSEEK_API_KEY").is_some() {
        let model = trimmed_env(ENV_HORIZON_MODEL).unwrap_or_else(|| "deepseek-chat".to_string());
        let base_url = trimmed_env("DEEPSEEK_BASE_URL").unwrap_or_default();
        return Some(ModelConfig {
            kind: "deepseek".to_string(),
            model,
            base_url,
            key_env: "DEEPSEEK_API_KEY".to_string(),
            ..ModelConfig::default()
        });
    }
    if let Some(local_url) = trimmed_env(ENV_HORIZON_LOCAL_BASE_URL) {
        let model = trimmed_env(ENV_HORIZON_MODEL).unwrap_or_else(|| "local".to_string());
        return Some(ModelConfig {
            kind: "local".to_string(),
            model,
            base_url: local_url,
            ..ModelConfig::default()
        });
    }
    None
}

impl Provider {
    pub fn check_key(&self, ctx: &CallContext, key: &str) -> Result<KeyCheck, LlmError> {
        self.check_key_at(ctx, key, "")
    }

    pub fn check_key_at(
        &self,
        ctx: &CallContext,
        key: &str,
        base_url: &str,
    ) -> Result<KeyCheck, LlmError> {
        let (check_ctx, _cancel) = ctx.with_timeout(KEY_CHECK_TIMEOUT);
        let endpoint = if !base_url.is_empty() {
            format!("{}{}", base_url.trim_end_matches('/'), self.route())
        } else {
            self.endpoint().to_string()
        };

        let mut check = KeyCheck {
            via: KEY_CHECK_MODELS.to_string(),
            status: 0,
        };
        let models_url = self.models_url(&endpoint);
        let mut probe_res = self.probe(&check_ctx, reqwest::Method::GET, &models_url, None, key);
        if let Ok(status) = probe_res {
            check.status = status;
            if status == 404 || status == 405 {
                check.via = KEY_CHECK_COMPLETION.to_string();
                let body = self.check_body();
                probe_res =
                    self.probe(&check_ctx, reqwest::Method::POST, &endpoint, Some(&body), key);
                if let Ok(s2) = probe_res {
                    check.status = s2;
                } else {
                    check.status = 0;
                }
            }
        }

        match probe_res {
            Err(timed_out) if timed_out => Err(LlmError::key_check_unavailable(format!(
                "no answer within the check's {}",
                format_go_duration(KEY_CHECK_TIMEOUT)
            ))
            .with_key_check(check.via, check.status)),
            Err(_) => {
                Err(LlmError::key_check_unavailable("no answer")
                    .with_key_check(check.via, check.status))
            }
            Ok(status) if (200..=299).contains(&status) => Ok(check),
            Ok(status) if crate::resilience::rejected_status(status) => {
                Err(LlmError::key_rejected(format!("HTTP {status}"))
                    .with_key_check(check.via, check.status))
            }
            Ok(status) => Err(LlmError::key_check_unavailable(format!("HTTP {status}"))
                .with_key_check(check.via, check.status)),
        }
    }

    pub(crate) fn models_url(&self, endpoint: &str) -> String {
        let Ok(mut u) = Url::parse(endpoint) else {
            return endpoint.to_string();
        };
        let route = if self.config().kind == "jev" {
            "/systemone"
        } else {
            self.route()
        };
        let cur_path = u.path().to_string();
        let base = if let Some(stripped) = cur_path.strip_suffix(route) {
            stripped.to_string()
        } else {
            match cur_path.rfind('/') {
                Some(0) | None => "/".to_string(),
                Some(idx) => cur_path[..idx].to_string(),
            }
        };
        let new_path = format!("{}/models", base.trim_end_matches('/'));
        u.set_path(&new_path);
        u.to_string()
    }

    pub(crate) fn check_body(&self) -> Vec<u8> {
        if self.config().kind == "jev" {
            #[derive(Serialize)]
            struct JevCheckBody<'a> {
                model: &'a str,
                questions: BTreeMap<&'static str, Question>,
                state: BTreeMap<&'static str, serde_json::Value>,
            }
            let mut questions = BTreeMap::new();
            questions.insert(
                "check",
                Question {
                    question_type: "noul".to_string(),
                    instructions: "Is this request a check of the API key?".to_string(),
                    criteria: BTreeMap::new(),
                },
            );
            let body = JevCheckBody {
                model: &self.config().model,
                questions,
                state: BTreeMap::new(),
            };
            return encode_go_json(&body, false)
                .unwrap_or_default()
                .into_bytes();
        }
        let body = if self.responses() {
            serde_json::json!({
                "model": self.config().model,
                "input": "ping",
                "max_output_tokens": 16,
                "store": false
            })
        } else {
            serde_json::json!({
                "model": self.config().model,
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1
            })
        };
        encode_go_json(&body, false)
            .unwrap_or_default()
            .into_bytes()
    }
}
