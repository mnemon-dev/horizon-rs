use crate::role_reading::{default_role_reading, RoleReading};
use crate::ConsolidateError;
use serde::{Deserialize, Serialize};

pub const MODE_LAYERED: &str = "layered";

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

/// Config configures Horizon's paid layered E consolidation organ.
/// Field names, declaration order, and JSON tags match `memoryagent.ConsolidationConfig`
/// byte-for-byte so `View.Policy` digests remain 100% identical.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(rename = "mode", default, skip_serializing_if = "String::is_empty")]
    pub mode: String,
    #[serde(
        rename = "batchCharacters",
        default,
        skip_serializing_if = "is_zero_usize"
    )]
    pub batch_characters: usize,
    #[serde(rename = "maxBatches", default, skip_serializing_if = "is_zero_usize")]
    pub max_batches: usize,
    #[serde(
        rename = "linkCandidates",
        default,
        skip_serializing_if = "is_zero_usize"
    )]
    pub link_candidates: usize,
    #[serde(rename = "parallel", default, skip_serializing_if = "is_zero_usize")]
    pub parallel: usize,
    #[serde(rename = "read", default, skip_serializing_if = "Option::is_none")]
    pub read: Option<RoleReading>,
}

impl Config {
    pub fn is_zero(&self) -> bool {
        self.mode.is_empty()
            && self.batch_characters == 0
            && self.max_batches == 0
            && self.link_candidates == 0
            && self.parallel == 0
            && self.read.is_none()
    }

    /// RoleReading returns the normalized role-reading policy, defaulting to `default_role_reading`
    /// with `session_full = true`.
    pub fn role_reading(&self) -> RoleReading {
        match &self.read {
            Some(r) => r.clone(),
            None => {
                let mut p = default_role_reading();
                p.session_full = true;
                p
            }
        }
    }

    pub fn role_reading_opt(cfg: Option<&Config>) -> RoleReading {
        match cfg {
            Some(c) => c.role_reading(),
            None => {
                let mut p = default_role_reading();
                p.session_full = true;
                p
            }
        }
    }

    /// Layered reports whether layered E consolidation is enabled.
    pub fn layered(&self) -> bool {
        self.mode == MODE_LAYERED
    }

    pub fn layered_opt(cfg: Option<&Config>) -> bool {
        cfg.map(|c| c.layered()).unwrap_or(false)
    }

    /// Timelines reports whether consolidation maintains a timeline state ("layered").
    pub fn timelines(&self) -> bool {
        self.layered()
    }

    pub fn timelines_opt(cfg: Option<&Config>) -> bool {
        Self::layered_opt(cfg)
    }

    /// Normalize fills layered consolidation defaults and validates bounds.
    /// Retired flat "timelines" mode and non-empty settings with mode "" are rejected.
    pub fn normalize(&mut self) -> Result<(), ConsolidateError> {
        match self.mode.as_str() {
            "" => {
                if !self.is_zero() {
                    return Err(ConsolidateError::Config(
                        "consolidation settings require mode \"layered\"".to_string(),
                    ));
                }
                return Ok(());
            }
            MODE_LAYERED => {
                if self.link_candidates == 0 {
                    self.link_candidates = 8;
                }
                if self.parallel == 0 {
                    self.parallel = 4;
                }
                if !(1..=32).contains(&self.link_candidates) || !(1..=16).contains(&self.parallel) {
                    return Err(ConsolidateError::Config(
                        "layered consolidation requires linkCandidates 1–32 and parallel 1–16"
                            .to_string(),
                    ));
                }
            }
            other => {
                return Err(ConsolidateError::Config(format!(
                    "unknown consolidation mode {:?}",
                    other
                )));
            }
        }
        if self.batch_characters == 0 {
            self.batch_characters = 10000;
        }
        if self.max_batches == 0 {
            self.max_batches = 16;
        }
        if !(100..=50000).contains(&self.batch_characters) || !(1..=64).contains(&self.max_batches)
        {
            return Err(ConsolidateError::Config(
                "timelines consolidation requires batchCharacters 100–50000 and maxBatches 1–64"
                    .to_string(),
            ));
        }
        if let Some(ref r) = self.read {
            let norm = r
                .normalized()
                .map_err(|e| ConsolidateError::Config(format!("consolidation.read: {e}")))?;
            self.read = Some(norm);
        }
        Ok(())
    }
}
