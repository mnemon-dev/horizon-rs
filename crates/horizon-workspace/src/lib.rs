pub mod admin;
pub mod config_defaults;
pub mod discover;
pub mod disk;
pub mod engine_events;
pub mod error;
pub mod intel_bridge;
pub mod items;
pub mod lexical_query;
pub mod lite;
pub mod logfiles;
pub mod logs;
pub mod maintenance;
pub mod metrics;
pub mod middleware;
pub mod operations;
pub mod owner;
pub mod primitives;
pub mod private_files;
pub mod reference_views;
pub mod registry;
pub mod scheduler;
pub mod server;
pub mod sources;
pub mod stores;
pub mod tokens;
pub mod v1_records;
pub mod views;
pub mod views_search;

pub use admin::{migrate_storage, reject_restricted_user_token, verify_storage, AdminStatus, Readiness};
pub use config_defaults::{
    apply_memory_config_defaults, auto_model_config_from_env, default_data_root,
    default_memory_config, default_memory_config_path, ensure_product_index_defaults,
    read_memory_config, resolve_memory_config, ENV_HORIZON_CONFIG, ENV_HORIZON_DATA_ROOT,
    ENV_HORIZON_LOCAL_BASE_URL, ENV_HORIZON_MODEL,
};
pub use engine_events::{
    EngineEvent, ENGINE_EVENT_CONSOLIDATED, ENGINE_EVENT_SOURCE_UPDATED,
    ENGINE_EVENT_VIEW_PUBLISHED,
};
pub use error::{write_error, write_json, WorkspaceError};
pub use items::SearchItem;
pub use lite::DEFAULT_LITE_SOURCE_ID;
pub use logs::{Event, LogFormat, LogLevel};
pub use registry::{UserEntry, UserHold};
pub use scheduler::SchedulerStatus;
pub use server::{open_user_store, ConsolidationMode, Server, ServerConfig, MIN_ADMIN_TOKEN_LENGTH};
pub use stores::{is_user_key, user_key, utf16_units};
pub use tokens::{
    has_restricted_user_token, IssuedUserToken, UserTokenInfo, USER_TOKEN_PREFIX,
};

#[cfg(test)]
mod unit_tests;
