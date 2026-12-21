use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use horizon_llm::ModelConfig;
use horizon_store::IndexPolicy;

use crate::intel_bridge::{
    ConsolidationConfig, MemoryConfig, ViewConfig, ERR_NO_MODEL_CONFIGURED_MSG, MODE_LAYERED,
    SEARCH_MODE_GROUNDED, STRATEGY_SIMPLE, VIEW_ORDER_TIME,
};
use crate::private_files::decode_strict;

pub const ENV_HORIZON_DATA_ROOT: &str = "MNEMON_HORIZON_DATA_ROOT";
pub const ENV_HORIZON_CONFIG: &str = "MNEMON_HORIZON_CONFIG";
pub const ENV_HORIZON_MODEL: &str = "MNEMON_HORIZON_MODEL";
pub const ENV_HORIZON_LOCAL_BASE_URL: &str = "MNEMON_HORIZON_LOCAL_BASE_URL";

fn abs_path(raw: &str) -> Result<PathBuf, String> {
    let p = Path::new(raw);
    if p.is_absolute() {
        Ok(p.to_path_buf())
    } else {
        env::current_dir()
            .map(|cwd| cwd.join(p))
            .map_err(|e| e.to_string())
    }
}

fn user_home_dir() -> Option<PathBuf> {
    if let Some(raw) = env::var_os("HOME") {
        let trimmed = raw.to_string_lossy();
        let trimmed = trimmed.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    #[cfg(windows)]
    if let Some(raw) = env::var_os("USERPROFILE") {
        let trimmed = raw.to_string_lossy();
        let trimmed = trimmed.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    None
}

pub fn default_data_root() -> Result<PathBuf, String> {
    if let Ok(raw) = env::var(ENV_HORIZON_DATA_ROOT) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return abs_path(trimmed);
        }
    }
    let Some(home) = user_home_dir() else {
        return Err(
            "cannot resolve home directory for default Horizon data root; set --data-root or $MNEMON_HORIZON_DATA_ROOT"
                .to_string(),
        );
    };
    Ok(home.join(".local").join("share").join("mnemon-horizon"))
}

pub fn default_memory_config_path() -> Result<PathBuf, String> {
    if let Ok(raw) = env::var(ENV_HORIZON_CONFIG) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return abs_path(trimmed);
        }
    }
    let Some(home) = user_home_dir() else {
        return Err("cannot resolve home directory for default memory-config.json".to_string());
    };
    Ok(home
        .join(".config")
        .join("mnemon-horizon")
        .join("memory-config.json"))
}

pub fn default_memory_config() -> MemoryConfig {
    MemoryConfig {
        version: 1,
        strategy: STRATEGY_SIMPLE.to_string(),
        view: Some(ViewConfig {
            max_items: 20,
            max_characters: 12_000,
            max_candidates: 48,
            source_candidates: 0,
            compact: true,
            route_before_pack: true,
            search_mode: SEARCH_MODE_GROUNDED.to_string(),
            order: VIEW_ORDER_TIME.to_string(),
        }),
        consolidation: Some(ConsolidationConfig {
            mode: MODE_LAYERED.to_string(),
            link_candidates: 8,
            ..Default::default()
        }),
        index: Some(IndexPolicy {
            version: 1,
            entities: true,
            relations: true,
            supersedes: true,
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn has_paid_model(cfg: &MemoryConfig) -> bool {
    let check = |m: Option<&ModelConfig>| -> bool {
        m.is_some_and(|mc| !mc.kind.is_empty() && mc.kind != "local")
    };
    if check(cfg.planner.as_ref())
        || check(cfg.judge.as_ref())
        || check(cfg.consolidator.as_ref())
    {
        return true;
    }
    for list in cfg.choices.values() {
        for item in list {
            if check(Some(item)) {
                return true;
            }
        }
    }
    false
}

pub fn ensure_product_index_defaults(cfg: &mut MemoryConfig) {
    if cfg.index.is_none() {
        cfg.index = default_memory_config().index;
    }
}

fn non_empty_env(name: &str) -> Option<String> {
    env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

pub fn apply_memory_config_defaults(mut cfg: MemoryConfig, data_root: &str) -> MemoryConfig {
    if cfg.version == 0 {
        cfg.version = 1;
    }
    if cfg.strategy.trim().is_empty() {
        cfg.strategy = STRATEGY_SIMPLE.to_string();
    }
    if cfg.consolidation.is_none() {
        cfg.consolidation = Some(ConsolidationConfig {
            mode: MODE_LAYERED.to_string(),
            link_candidates: 8,
            ..Default::default()
        });
    }
    if cfg.view.is_none() {
        cfg.view = default_memory_config().view;
    }
    if cfg.index.is_none() {
        cfg.index = default_memory_config().index;
    }
    if cfg.planner.is_none() {
        if let Some(cons) = &cfg.consolidator {
            cfg.planner = Some(cons.clone());
        }
    }
    if cfg.judge.is_none() {
        if let Some(planner) = &cfg.planner {
            if non_empty_env("JEV_API_KEY").is_some() {
                let jev_model = non_empty_env("JEV_MODEL")
                    .or_else(|| non_empty_env("MNEMON_JEV_MODEL"))
                    .unwrap_or_else(|| "jev-1.14.0".to_string());
                let jev_base_url = non_empty_env("JEV_BASE_URL").unwrap_or_default();
                cfg.judge = Some(ModelConfig {
                    kind: "jev".to_string(),
                    model: jev_model,
                    base_url: jev_base_url,
                    key_env: "JEV_API_KEY".to_string(),
                    ..Default::default()
                });
            } else {
                cfg.judge = Some(planner.clone());
            }
        }
    }
    if has_paid_model(&cfg) && cfg.budget_file.trim().is_empty() && !data_root.trim().is_empty() {
        if let Ok(abs_root) = abs_path(data_root.trim()) {
            cfg.budget_file = abs_root.join("model-budget.db").display().to_string();
        }
    }
    cfg
}

pub fn auto_model_config_from_env() -> Option<ModelConfig> {
    if non_empty_env("OPENAI_API_KEY").is_some() {
        let model =
            non_empty_env(ENV_HORIZON_MODEL).unwrap_or_else(|| "gpt-4.1-mini".to_string());
        let base_url = non_empty_env("OPENAI_BASE_URL")
            .unwrap_or_else(|| "https://api.openai.com/v1".to_string());
        let mut mc = ModelConfig {
            kind: "openai".to_string(),
            model: model.clone(),
            base_url,
            key_env: "OPENAI_API_KEY".to_string(),
            api: "chat".to_string(),
            ..Default::default()
        };
        if model != "gpt-4.1-mini" && model != "gpt-4o-mini" {
            mc.price_in = 0.40;
            mc.price_out = 1.60;
        }
        return Some(mc);
    }
    if non_empty_env("DEEPSEEK_API_KEY").is_some() {
        return Some(ModelConfig {
            kind: "deepseek".to_string(),
            model: non_empty_env(ENV_HORIZON_MODEL)
                .unwrap_or_else(|| "deepseek-chat".to_string()),
            base_url: non_empty_env("DEEPSEEK_BASE_URL").unwrap_or_default(),
            key_env: "DEEPSEEK_API_KEY".to_string(),
            ..Default::default()
        });
    }
    if let Some(local_url) = non_empty_env(ENV_HORIZON_LOCAL_BASE_URL) {
        return Some(ModelConfig {
            kind: "local".to_string(),
            model: non_empty_env(ENV_HORIZON_MODEL).unwrap_or_else(|| "local".to_string()),
            base_url: local_url,
            ..Default::default()
        });
    }
    None
}

fn normalize_model_config_json(val: &mut serde_json::Value) {
    let Some(obj) = val.as_object_mut() else {
        return;
    };
    if let Some(v) = obj.remove("baseUrl") {
        obj.entry("baseURL".to_string()).or_insert(v);
    }
}

fn normalize_memory_config_json(val: &mut serde_json::Value) {
    let Some(obj) = val.as_object_mut() else {
        return;
    };
    for key in ["planner", "judge", "consolidator"] {
        if let Some(sub) = obj.get_mut(key) {
            normalize_model_config_json(sub);
        }
    }
    if let Some(choices) = obj.get_mut("choices").and_then(|c| c.as_object_mut()) {
        for list in choices.values_mut() {
            if let Some(arr) = list.as_array_mut() {
                for item in arr {
                    normalize_model_config_json(item);
                }
            }
        }
    }
}

pub fn read_memory_config(path: &Path) -> Result<MemoryConfig, String> {
    if !path.is_absolute() {
        return Err("memory configuration requires an absolute file path".to_string());
    }
    let meta = fs::metadata(path).map_err(|e| e.to_string())?;
    if meta.len() > (1 << 20) {
        return Err("memory configuration exceeds 1 MiB".to_string());
    }
    let raw = fs::read(path).map_err(|e| e.to_string())?;
    if raw.len() > (1 << 20) {
        return Err("memory configuration exceeds 1 MiB".to_string());
    }
    let mut json_val = decode_strict::<serde_json::Value>(&raw)?;
    normalize_memory_config_json(&mut json_val);
    serde_json::from_value::<MemoryConfig>(json_val).map_err(|e| e.to_string())
}

pub fn resolve_memory_config(
    explicit_path: &str,
    data_root: &str,
    allow_model_free: bool,
) -> Result<MemoryConfig, String> {
    let mut cfg_path = explicit_path.trim().to_string();
    if cfg_path.is_empty() {
        if let Some(env_cfg) = non_empty_env(ENV_HORIZON_CONFIG) {
            cfg_path = env_cfg;
        }
    }
    if !cfg_path.is_empty() {
        let abs = abs_path(&cfg_path)?;
        let cfg = read_memory_config(&abs)?;
        let mut cfg = apply_memory_config_defaults(cfg, data_root);
        if cfg.planner.is_none()
            && cfg.judge.is_none()
            && cfg.consolidator.is_none()
            && allow_model_free
        {
            cfg.allow_model_free = true;
        }
        return Ok(cfg);
    }

    if let Ok(conv_path) = default_memory_config_path() {
        if fs::metadata(&conv_path).is_ok_and(|m| m.is_file()) {
            let cfg = read_memory_config(&conv_path)?;
            let mut cfg = apply_memory_config_defaults(cfg, data_root);
            if cfg.planner.is_none()
                && cfg.judge.is_none()
                && cfg.consolidator.is_none()
                && allow_model_free
            {
                cfg.allow_model_free = true;
            }
            return Ok(cfg);
        }
    }

    if let Some(auto) = auto_model_config_from_env() {
        let mut cfg = default_memory_config();
        cfg.planner = Some(auto);
        return Ok(apply_memory_config_defaults(cfg, data_root));
    }

    if allow_model_free {
        let mut cfg = default_memory_config();
        cfg.allow_model_free = true;
        return Ok(cfg);
    }

    Err(ERR_NO_MODEL_CONFIGURED_MSG.to_string())
}
