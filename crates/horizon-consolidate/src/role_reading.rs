use horizon_llm::PromptSet;
use horizon_safety::is_js_space;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

pub const READ_FULL: &str = "full";
pub const READ_EXCERPT: &str = "excerpt";
pub const READ_IGNORE: &str = "ignore";

const DEFAULT_EXCERPT: usize = 240;
const MIN_EXCERPT: usize = 40;
const MAX_EXCERPT: usize = 2000;
const MAX_ROLE_BYTES: usize = 64;

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

pub(crate) fn trim_js_space(s: &str) -> &str {
    s.trim_matches(is_js_space)
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoleReading {
    #[serde(skip)]
    pub(crate) session_full: bool,
    #[serde(rename = "default", default)]
    pub default: String,
    #[serde(rename = "excerpt", default, skip_serializing_if = "is_zero_usize")]
    pub excerpt: usize,
    #[serde(rename = "roles", default, skip_serializing_if = "BTreeMap::is_empty")]
    pub roles: BTreeMap<String, String>,
}

pub fn default_role_reading() -> RoleReading {
    let mut roles = BTreeMap::new();
    roles.insert("user".to_string(), READ_FULL.to_string());
    roles.insert("assistant".to_string(), READ_EXCERPT.to_string());
    RoleReading {
        session_full: false,
        default: READ_FULL.to_string(),
        excerpt: DEFAULT_EXCERPT,
        roles,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("invalid role reading: {field}")]
pub struct RoleReadingError {
    pub field: String,
}

fn is_read_mode(mode: &str) -> bool {
    mode == READ_FULL || mode == READ_EXCERPT || mode == READ_IGNORE
}

impl RoleReading {
    pub fn new(
        default: impl Into<String>,
        excerpt: usize,
        roles: BTreeMap<String, String>,
    ) -> Self {
        Self {
            session_full: false,
            default: default.into(),
            excerpt,
            roles,
        }
    }

    pub fn normalized(&self) -> Result<RoleReading, RoleReadingError> {
        if !is_read_mode(&self.default) {
            return Err(RoleReadingError {
                field: "default".to_string(),
            });
        }
        let mut excerpt = self.excerpt;
        if excerpt == 0 {
            excerpt = DEFAULT_EXCERPT;
        }
        if !(MIN_EXCERPT..=MAX_EXCERPT).contains(&excerpt) {
            return Err(RoleReadingError {
                field: "excerpt".to_string(),
            });
        }
        let mut roles = BTreeMap::new();
        for (name, val) in &self.roles {
            let trimmed = trim_js_space(name);
            if trimmed.is_empty()
                || trimmed.len() > MAX_ROLE_BYTES
                || trimmed.contains(['\r', '\n'])
            {
                return Err(RoleReadingError {
                    field: "roles".to_string(),
                });
            }
            let key = trimmed.to_lowercase();
            if roles.contains_key(&key) || !is_read_mode(val) {
                return Err(RoleReadingError {
                    field: format!("roles.{key}"),
                });
            }
            roles.insert(key, val.clone());
        }
        Ok(RoleReading {
            session_full: self.session_full,
            default: self.default.clone(),
            excerpt,
            roles,
        })
    }

    pub fn bucket(&self, role: &str) -> String {
        let key = trim_js_space(role).to_lowercase();
        match key.as_str() {
            "user" | "assistant" | "system" | "tool" => key,
            _ => {
                if self.roles.contains_key(&key) {
                    key
                } else {
                    "other".to_string()
                }
            }
        }
    }

    pub(crate) fn mode_of(&self, role: &str) -> &str {
        let key = trim_js_space(role).to_lowercase();
        self.roles
            .get(&key)
            .map(|s| s.as_str())
            .unwrap_or(self.default.as_str())
    }

    pub fn cut_short(&self, texts: &PromptSet) -> String {
        let mut cut = Vec::new();
        let mut whole = Vec::new();
        for (role, mode) in &self.roles {
            match mode.as_str() {
                READ_EXCERPT => cut.push(role.as_str()),
                READ_FULL => whole.push(role.as_str()),
                _ => {}
            }
        }
        if self.default == READ_EXCERPT && whole.is_empty() {
            format!(" {}", texts.text("consolidation.cut.all", &[]))
        } else if self.default == READ_EXCERPT {
            let joined = whole.join(", ");
            format!(
                " {}",
                texts.text("consolidation.cut.except", &[("roles", joined.as_str())])
            )
        } else if !cut.is_empty() {
            let joined = cut.join(", ");
            format!(
                " {}",
                texts.text("consolidation.cut.roles", &[("roles", joined.as_str())])
            )
        } else {
            String::new()
        }
    }
}
