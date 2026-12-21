use serde::{Deserialize, Serialize};
use std::ops::{Add, AddAssign};

fn is_zero_f64(v: &f64) -> bool {
    *v == 0.0
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

/// Usage records token and currency metering for model calls, shared as a pure
/// value type across horizon layers without importing any LLM client logic.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Usage {
    #[serde(rename = "inputTokens", default)]
    pub input_tokens: usize,
    #[serde(rename = "outputTokens", default)]
    pub output_tokens: usize,
    #[serde(rename = "usd", default, skip_serializing_if = "is_zero_f64")]
    pub usd: f64,
    #[serde(rename = "cny", default, skip_serializing_if = "is_zero_f64")]
    pub cny: f64,
    /// CacheHitTokens are the input tokens served from provider context cache.
    #[serde(rename = "cacheHitTokens", default, skip_serializing_if = "is_zero_usize")]
    pub cache_hit_tokens: usize,
    /// Cached counts the calls the model cache answered (Config.ModelCache).
    #[serde(rename = "cached", default, skip_serializing_if = "is_zero_usize")]
    pub cached: usize,
}

impl Usage {
    /// Add accumulates `other` into `self`.
    pub fn add(&mut self, other: Usage) {
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
        self.usd += other.usd;
        self.cny += other.cny;
        self.cache_hit_tokens += other.cache_hit_tokens;
        self.cached += other.cached;
    }
}

impl Add for Usage {
    type Output = Usage;

    fn add(mut self, rhs: Usage) -> Self::Output {
        Usage::add(&mut self, rhs);
        self
    }
}

impl AddAssign for Usage {
    fn add_assign(&mut self, rhs: Usage) {
        Usage::add(self, rhs);
    }
}
