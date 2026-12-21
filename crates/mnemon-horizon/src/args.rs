use std::time::Duration;

use crate::duration::parse_go_duration;

#[derive(Debug, Clone)]
pub struct ClientFlags {
    pub url: String,
    pub url_changed: bool,
    pub local: bool,
    pub data_root: String,
    pub data_root_changed: bool,
    pub memory_config: String,
    pub memory_config_changed: bool,
    pub auth_key_env: String,
    pub user_id: String,
    pub state_dir: String,
}

impl Default for ClientFlags {
    fn default() -> Self {
        Self {
            url: "http://127.0.0.1:8090".to_string(),
            url_changed: false,
            local: false,
            data_root: String::new(),
            data_root_changed: false,
            memory_config: String::new(),
            memory_config_changed: false,
            auth_key_env: "HORIZON_API_KEY".to_string(),
            user_id: String::new(),
            state_dir: String::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct AdminClientFlags {
    pub url: String,
    pub url_changed: bool,
    pub local: bool,
    pub data_root: String,
    pub data_root_changed: bool,
    pub memory_config: String,
    pub memory_config_changed: bool,
    pub admin_token_env: String,
}

impl Default for AdminClientFlags {
    fn default() -> Self {
        Self {
            url: "http://127.0.0.1:8091".to_string(),
            url_changed: false,
            local: false,
            data_root: String::new(),
            data_root_changed: false,
            memory_config: String::new(),
            memory_config_changed: false,
            admin_token_env: "HORIZON_ADMIN_TOKEN".to_string(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ServeArgs {
    pub listen: String,
    pub admin_listen: String,
    pub data_root: String,
    pub memory_config: String,
    pub auth_key_env: String,
    pub admin_token_env: String,
    pub consolidate: String,
    pub consolidation_workers: i32,
    pub max_open_stores: i32,
    pub max_concurrent_adds: i32,
    pub max_concurrent_searches: i32,
    pub log_format: String,
    pub search_timeout: Duration,
    pub log_dir: String,
    pub optional_auth_key: bool,
    pub mode: String,
    pub mode_changed: bool,
    pub lite: bool,
    pub lite_changed: bool,
    pub exit_on_stdin_eof: bool,
}

impl Default for ServeArgs {
    fn default() -> Self {
        Self {
            listen: "127.0.0.1:8090".to_string(),
            admin_listen: String::new(),
            data_root: String::new(),
            memory_config: String::new(),
            auth_key_env: "HORIZON_API_KEY".to_string(),
            admin_token_env: String::new(),
            consolidate: "off".to_string(),
            consolidation_workers: 4,
            max_open_stores: 64,
            max_concurrent_adds: 0,
            max_concurrent_searches: 0,
            log_format: "text".to_string(),
            search_timeout: Duration::from_secs(10 * 60),
            log_dir: String::new(),
            optional_auth_key: false,
            mode: String::new(),
            mode_changed: false,
            lite: false,
            lite_changed: false,
            exit_on_stdin_eof: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct WriteArgs {
    pub client: ClientFlags,
    pub positionals: Vec<String>,
    pub source: String,
    pub id: String,
    pub role: String,
    pub title: String,
    pub locator: String,
    pub content_hash: String,
    pub event_at: String,
    pub file: String,
    pub jsonl: String,
    pub op_id: String,
}

#[derive(Debug, Clone)]
pub struct ConsolidateArgs {
    pub client: ClientFlags,
    pub source: String,
    pub sources: Vec<String>,
    pub op_id: String,
}

#[derive(Debug, Clone)]
pub struct SearchArgs {
    pub client: ClientFlags,
    pub positionals: Vec<String>,
    pub query: String,
    pub sources: Vec<String>,
    pub recent: Vec<String>,
    pub top_k: i32,
    pub max_characters: i32,
    pub op_id: String,
}

#[derive(Debug, Clone)]
pub struct ResolveArgs {
    pub client: ClientFlags,
    pub chunk_ids: Vec<String>,
    pub expand_context: bool,
    pub neighbors: i32,
    pub max_chars: i32,
}

#[derive(Debug, Clone)]
pub struct OpGetArgs {
    pub client: ClientFlags,
    pub op_id: String,
    pub include_result: bool,
}

#[derive(Debug, Clone)]
pub struct OpLastArgs {
    pub client: ClientFlags,
    pub action: String,
    pub target: String,
    pub include_result: bool,
    pub local_only: bool,
}

#[derive(Debug, Clone)]
pub struct AdminTokenIssueArgs {
    pub admin: AdminClientFlags,
    pub user_id: String,
    pub label: String,
    pub scopes: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct AdminTokenRevokeArgs {
    pub admin: AdminClientFlags,
    pub token_id: String,
}

#[derive(Debug, Clone)]
pub struct StorageArgs {
    pub data_dir: String,
    pub data_root: String,
}

#[derive(Debug, Clone)]
pub enum Command {
    Version,
    Help(String),
    Serve(ServeArgs),
    Write(WriteArgs),
    Consolidate(ConsolidateArgs),
    Search(SearchArgs),
    Resolve(ResolveArgs),
    OpGet(OpGetArgs),
    OpLast(OpLastArgs),
    AdminTokenGenerate,
    AdminTokenIssue(AdminTokenIssueArgs),
    AdminTokenList(AdminClientFlags),
    AdminTokenRevoke(AdminTokenRevokeArgs),
    AdminStatus(AdminClientFlags),
    StorageVerify(StorageArgs),
    StorageMigrate(StorageArgs),
}

pub fn root_help_text() -> &'static str {
    "Mnemon Horizon provides the 4 converged native memory primitives (write, consolidate, search, resolve), SSE events, operations, and read-only hz_* projections.\n\nUsage:\n  mnemon-horizon [command]\n\nAvailable Commands:\n  admin       Operator token management and runtime status inspection\n  consolidate Consolidate pending records into structured threads, facts, and hz_* views (POST /v1/consolidate)\n  op          Inspect and recover durable operations (GET /v1/operations/{opId})\n  resolve     Zero-model citation quote resolution and hash verification (POST /v1/resolve)\n  search      Run grounded Horizon search (POST /v1/search)\n  serve       Serve the Mnemon Horizon HTTP API and event stream\n  storage     Offline lossless migration and verification for unified horizon.db tenant stores\n  write       Atomically write or update sparse records with locator & contentHash (POST /v1/write)\n\nFlags:\n  -h, --help      help for mnemon-horizon\n  -v, --version   version for mnemon-horizon\n"
}

fn split_flag(arg: &str) -> Option<(&str, Option<&str>)> {
    if arg == "--" || !arg.starts_with('-') || arg == "-" {
        return None;
    }
    let trimmed = arg.strip_prefix("--").or_else(|| arg.strip_prefix('-'))?;
    if trimmed.is_empty() {
        return None;
    }
    if let Some((k, v)) = trimmed.split_once('=') {
        Some((k, Some(v)))
    } else {
        Some((trimmed, None))
    }
}

fn parse_bool_val(name: &str, inline: Option<&str>) -> Result<bool, String> {
    match inline {
        None => Ok(true),
        Some(v) => match v.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "t" | "yes" => Ok(true),
            "false" | "0" | "f" | "no" => Ok(false),
            _ => Err(format!("invalid boolean value {v:?} for --{name}")),
        },
    }
}

fn next_string_val(
    name: &str,
    inline: Option<&str>,
    args: &[String],
    idx: &mut usize,
) -> Result<String, String> {
    if let Some(v) = inline {
        return Ok(v.to_string());
    }
    if *idx + 1 >= args.len() {
        return Err(format!("flag needs an argument: --{name}"));
    }
    *idx += 1;
    Ok(args[*idx].clone())
}

fn next_i32_val(
    name: &str,
    inline: Option<&str>,
    args: &[String],
    idx: &mut usize,
) -> Result<i32, String> {
    let raw = next_string_val(name, inline, args, idx)?;
    raw.trim()
        .parse::<i32>()
        .map_err(|_| format!("invalid integer value {raw:?} for --{name}"))
}

fn push_string_slice(into: &mut Vec<String>, val: &str) {
    for part in val.split(',') {
        let trimmed = part.trim();
        if !trimmed.is_empty() {
            into.push(trimmed.to_string());
        }
    }
}

fn try_consume_client_flag(
    client: &mut ClientFlags,
    name: &str,
    inline: Option<&str>,
    args: &[String],
    idx: &mut usize,
) -> Result<bool, String> {
    match name {
        "url" => {
            client.url = next_string_val(name, inline, args, idx)?;
            client.url_changed = true;
            Ok(true)
        }
        "local" => {
            client.local = parse_bool_val(name, inline)?;
            Ok(true)
        }
        "data-root" => {
            client.data_root = next_string_val(name, inline, args, idx)?;
            client.data_root_changed = true;
            Ok(true)
        }
        "memory-config" => {
            client.memory_config = next_string_val(name, inline, args, idx)?;
            client.memory_config_changed = true;
            Ok(true)
        }
        "auth-key-env" => {
            client.auth_key_env = next_string_val(name, inline, args, idx)?;
            Ok(true)
        }
        "user-id" => {
            client.user_id = next_string_val(name, inline, args, idx)?;
            Ok(true)
        }
        "state-dir" => {
            client.state_dir = next_string_val(name, inline, args, idx)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn try_consume_admin_flag(
    admin: &mut AdminClientFlags,
    name: &str,
    inline: Option<&str>,
    args: &[String],
    idx: &mut usize,
) -> Result<bool, String> {
    match name {
        "url" => {
            admin.url = next_string_val(name, inline, args, idx)?;
            admin.url_changed = true;
            Ok(true)
        }
        "local" => {
            admin.local = parse_bool_val(name, inline)?;
            Ok(true)
        }
        "data-root" => {
            admin.data_root = next_string_val(name, inline, args, idx)?;
            admin.data_root_changed = true;
            Ok(true)
        }
        "memory-config" => {
            admin.memory_config = next_string_val(name, inline, args, idx)?;
            admin.memory_config_changed = true;
            Ok(true)
        }
        "admin-token-env" => {
            admin.admin_token_env = next_string_val(name, inline, args, idx)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

pub fn parse_cli(args: &[String]) -> Result<Command, String> {
    if args.is_empty() {
        return Ok(Command::Help(root_help_text().to_string()));
    }
    match args[0].as_str() {
        "-v" | "--version" => return Ok(Command::Version),
        "-h" | "--help" | "help" => return Ok(Command::Help(root_help_text().to_string())),
        "serve" => parse_serve(&args[1..]),
        "write" => parse_write(&args[1..]),
        "consolidate" => parse_consolidate(&args[1..]),
        "search" => parse_search(&args[1..]),
        "resolve" => parse_resolve(&args[1..]),
        "op" => parse_op(&args[1..]),
        "admin" => parse_admin(&args[1..]),
        "storage" => parse_storage(&args[1..]),
        other if other.starts_with('-') => Err(format!("unknown flag: {other}")),
        other => Err(format!("unknown command {other:?} for \"mnemon-horizon\"")),
    }
}

fn has_help_flag(args: &[String]) -> bool {
    for a in args {
        if a == "--" {
            break;
        }
        if a == "-h" || a == "--help" {
            return true;
        }
    }
    false
}

fn parse_serve(args: &[String]) -> Result<Command, String> {
    if has_help_flag(args) {
        return Ok(Command::Help(root_help_text().to_string()));
    }
    let mut out = ServeArgs::default();
    let mut idx = 0;
    let mut after_ddash = false;
    while idx < args.len() {
        let arg = &args[idx];
        if !after_ddash && arg == "--" {
            after_ddash = true;
            idx += 1;
            continue;
        }
        if !after_ddash {
            if let Some((name, inline)) = split_flag(arg) {
                match name {
                    "listen" => out.listen = next_string_val(name, inline, args, &mut idx)?,
                    "admin-listen" => {
                        out.admin_listen = next_string_val(name, inline, args, &mut idx)?
                    }
                    "data-root" => out.data_root = next_string_val(name, inline, args, &mut idx)?,
                    "memory-config" => {
                        out.memory_config = next_string_val(name, inline, args, &mut idx)?
                    }
                    "auth-key-env" => {
                        out.auth_key_env = next_string_val(name, inline, args, &mut idx)?
                    }
                    "admin-token-env" => {
                        out.admin_token_env = next_string_val(name, inline, args, &mut idx)?
                    }
                    "consolidate" => {
                        out.consolidate = next_string_val(name, inline, args, &mut idx)?
                    }
                    "consolidation-workers" => {
                        out.consolidation_workers = next_i32_val(name, inline, args, &mut idx)?
                    }
                    "max-open-stores" => {
                        out.max_open_stores = next_i32_val(name, inline, args, &mut idx)?
                    }
                    "max-concurrent-adds" => {
                        out.max_concurrent_adds = next_i32_val(name, inline, args, &mut idx)?
                    }
                    "max-concurrent-searches" => {
                        out.max_concurrent_searches = next_i32_val(name, inline, args, &mut idx)?
                    }
                    "log-format" => {
                        out.log_format = next_string_val(name, inline, args, &mut idx)?
                    }
                    "search-timeout" => {
                        let raw = next_string_val(name, inline, args, &mut idx)?;
                        out.search_timeout = parse_go_duration(&raw)?;
                    }
                    "log-dir" => out.log_dir = next_string_val(name, inline, args, &mut idx)?,
                    "optional-auth-key" => out.optional_auth_key = parse_bool_val(name, inline)?,
                    "mode" => {
                        out.mode = next_string_val(name, inline, args, &mut idx)?;
                        out.mode_changed = true;
                    }
                    "lite" => {
                        out.lite = parse_bool_val(name, inline)?;
                        out.lite_changed = true;
                    }
                    "exit-on-stdin-eof" => {
                        out.exit_on_stdin_eof = parse_bool_val(name, inline)?
                    }
                    _ => return Err(format!("unknown flag: --{name}")),
                }
                idx += 1;
                continue;
            }
        }
        return Err(format!("unknown command {:?} for \"mnemon-horizon serve\"", arg));
    }
    Ok(Command::Serve(out))
}

fn parse_write(args: &[String]) -> Result<Command, String> {
    if has_help_flag(args) {
        return Ok(Command::Help(root_help_text().to_string()));
    }
    let mut out = WriteArgs {
        client: ClientFlags::default(),
        positionals: Vec::new(),
        source: String::new(),
        id: String::new(),
        role: String::new(),
        title: String::new(),
        locator: String::new(),
        content_hash: String::new(),
        event_at: String::new(),
        file: String::new(),
        jsonl: String::new(),
        op_id: String::new(),
    };
    let mut idx = 0;
    let mut after_ddash = false;
    while idx < args.len() {
        let arg = &args[idx];
        if !after_ddash && arg == "--" {
            after_ddash = true;
            idx += 1;
            continue;
        }
        if !after_ddash {
            if let Some((name, inline)) = split_flag(arg) {
                if try_consume_client_flag(&mut out.client, name, inline, args, &mut idx)? {
                    idx += 1;
                    continue;
                }
                match name {
                    "source" => out.source = next_string_val(name, inline, args, &mut idx)?,
                    "id" => out.id = next_string_val(name, inline, args, &mut idx)?,
                    "role" => out.role = next_string_val(name, inline, args, &mut idx)?,
                    "title" => out.title = next_string_val(name, inline, args, &mut idx)?,
                    "locator" => out.locator = next_string_val(name, inline, args, &mut idx)?,
                    "content-hash" => {
                        out.content_hash = next_string_val(name, inline, args, &mut idx)?
                    }
                    "event-at" => out.event_at = next_string_val(name, inline, args, &mut idx)?,
                    "file" => out.file = next_string_val(name, inline, args, &mut idx)?,
                    "jsonl" => out.jsonl = next_string_val(name, inline, args, &mut idx)?,
                    "op-id" => out.op_id = next_string_val(name, inline, args, &mut idx)?,
                    _ => return Err(format!("unknown flag: --{name}")),
                }
                idx += 1;
                continue;
            }
        }
        out.positionals.push(arg.clone());
        idx += 1;
    }
    Ok(Command::Write(out))
}

fn parse_consolidate(args: &[String]) -> Result<Command, String> {
    if has_help_flag(args) {
        return Ok(Command::Help(root_help_text().to_string()));
    }
    let mut out = ConsolidateArgs {
        client: ClientFlags::default(),
        source: String::new(),
        sources: Vec::new(),
        op_id: String::new(),
    };
    let mut idx = 0;
    let mut after_ddash = false;
    while idx < args.len() {
        let arg = &args[idx];
        if !after_ddash && arg == "--" {
            after_ddash = true;
            idx += 1;
            continue;
        }
        if !after_ddash {
            if let Some((name, inline)) = split_flag(arg) {
                if try_consume_client_flag(&mut out.client, name, inline, args, &mut idx)? {
                    idx += 1;
                    continue;
                }
                match name {
                    "source" => out.source = next_string_val(name, inline, args, &mut idx)?,
                    "sources" => {
                        let v = next_string_val(name, inline, args, &mut idx)?;
                        push_string_slice(&mut out.sources, &v);
                    }
                    "op-id" => out.op_id = next_string_val(name, inline, args, &mut idx)?,
                    _ => return Err(format!("unknown flag: --{name}")),
                }
                idx += 1;
                continue;
            }
        }
        return Err(format!(
            "unknown command {:?} for \"mnemon-horizon consolidate\"",
            arg
        ));
    }
    Ok(Command::Consolidate(out))
}

fn parse_search(args: &[String]) -> Result<Command, String> {
    if has_help_flag(args) {
        return Ok(Command::Help(root_help_text().to_string()));
    }
    let mut out = SearchArgs {
        client: ClientFlags::default(),
        positionals: Vec::new(),
        query: String::new(),
        sources: Vec::new(),
        recent: Vec::new(),
        top_k: 0,
        max_characters: 0,
        op_id: String::new(),
    };
    let mut idx = 0;
    let mut after_ddash = false;
    while idx < args.len() {
        let arg = &args[idx];
        if !after_ddash && arg == "--" {
            after_ddash = true;
            idx += 1;
            continue;
        }
        if !after_ddash {
            if let Some((name, inline)) = split_flag(arg) {
                if try_consume_client_flag(&mut out.client, name, inline, args, &mut idx)? {
                    idx += 1;
                    continue;
                }
                match name {
                    "query" => out.query = next_string_val(name, inline, args, &mut idx)?,
                    "source" => {
                        let v = next_string_val(name, inline, args, &mut idx)?;
                        push_string_slice(&mut out.sources, &v);
                    }
                    "recent" => {
                        let v = next_string_val(name, inline, args, &mut idx)?;
                        push_string_slice(&mut out.recent, &v);
                    }
                    "top-k" => out.top_k = next_i32_val(name, inline, args, &mut idx)?,
                    "max-characters" => {
                        out.max_characters = next_i32_val(name, inline, args, &mut idx)?
                    }
                    "op-id" => out.op_id = next_string_val(name, inline, args, &mut idx)?,
                    _ => return Err(format!("unknown flag: --{name}")),
                }
                idx += 1;
                continue;
            }
        }
        out.positionals.push(arg.clone());
        idx += 1;
    }
    Ok(Command::Search(out))
}

fn parse_resolve(args: &[String]) -> Result<Command, String> {
    if has_help_flag(args) {
        return Ok(Command::Help(root_help_text().to_string()));
    }
    let mut out = ResolveArgs {
        client: ClientFlags::default(),
        chunk_ids: Vec::new(),
        expand_context: false,
        neighbors: 2,
        max_chars: 4000,
    };
    let mut idx = 0;
    let mut after_ddash = false;
    while idx < args.len() {
        let arg = &args[idx];
        if !after_ddash && arg == "--" {
            after_ddash = true;
            idx += 1;
            continue;
        }
        if !after_ddash {
            if let Some((name, inline)) = split_flag(arg) {
                if try_consume_client_flag(&mut out.client, name, inline, args, &mut idx)? {
                    idx += 1;
                    continue;
                }
                match name {
                    "expand-context" => out.expand_context = parse_bool_val(name, inline)?,
                    "neighbors" => out.neighbors = next_i32_val(name, inline, args, &mut idx)?,
                    "max-chars" => out.max_chars = next_i32_val(name, inline, args, &mut idx)?,
                    _ => return Err(format!("unknown flag: --{name}")),
                }
                idx += 1;
                continue;
            }
        }
        out.chunk_ids.push(arg.clone());
        idx += 1;
    }
    if out.chunk_ids.is_empty() {
        return Err("requires at least 1 arg(s), only received 0".to_string());
    }
    Ok(Command::Resolve(out))
}

fn parse_op(args: &[String]) -> Result<Command, String> {
    if args.is_empty() || has_help_flag(args) {
        return Ok(Command::Help(root_help_text().to_string()));
    }
    let mut client = ClientFlags::default();
    let mut subcmd: Option<&str> = None;
    let mut positionals: Vec<String> = Vec::new();
    let mut include_result = true;
    let mut action = String::new();
    let mut target = String::new();
    let mut local_only = false;

    let mut idx = 0;
    let mut after_ddash = false;
    while idx < args.len() {
        let arg = &args[idx];
        if !after_ddash && arg == "--" {
            after_ddash = true;
            idx += 1;
            continue;
        }
        if !after_ddash {
            if let Some((name, inline)) = split_flag(arg) {
                if try_consume_client_flag(&mut client, name, inline, args, &mut idx)? {
                    idx += 1;
                    continue;
                }
                match name {
                    "include-result" => include_result = parse_bool_val(name, inline)?,
                    "action" if subcmd == Some("last") => {
                        action = next_string_val(name, inline, args, &mut idx)?
                    }
                    "target" if subcmd == Some("last") => {
                        target = next_string_val(name, inline, args, &mut idx)?
                    }
                    "local-only" if subcmd == Some("last") => {
                        local_only = parse_bool_val(name, inline)?
                    }
                    _ => return Err(format!("unknown flag: --{name}")),
                }
                idx += 1;
                continue;
            }
        }
        if subcmd.is_none() {
            match arg.as_str() {
                "get" => subcmd = Some("get"),
                "last" => subcmd = Some("last"),
                other => {
                    return Err(format!("unknown command {other:?} for \"mnemon-horizon op\""))
                }
            }
        } else {
            positionals.push(arg.clone());
        }
        idx += 1;
    }

    match subcmd {
        Some("get") => {
            if positionals.len() != 1 {
                return Err(format!(
                    "accepts 1 arg(s), received {}",
                    positionals.len()
                ));
            }
            Ok(Command::OpGet(OpGetArgs {
                client,
                op_id: positionals.remove(0),
                include_result,
            }))
        }
        Some("last") => {
            if !positionals.is_empty() {
                return Err(format!(
                    "unknown command {:?} for \"mnemon-horizon op last\"",
                    positionals[0]
                ));
            }
            Ok(Command::OpLast(OpLastArgs {
                client,
                action,
                target,
                include_result,
                local_only,
            }))
        }
        _ => Ok(Command::Help(root_help_text().to_string())),
    }
}

fn parse_admin(args: &[String]) -> Result<Command, String> {
    if args.is_empty() || has_help_flag(args) {
        return Ok(Command::Help(root_help_text().to_string()));
    }
    let mut admin = AdminClientFlags::default();
    let mut sub1: Option<&str> = None;
    let mut sub2: Option<&str> = None;
    let mut positionals: Vec<String> = Vec::new();
    let mut user_id = String::new();
    let mut label = String::new();
    let mut scopes: Vec<String> = Vec::new();
    let mut token_id_flag = String::new();

    let mut idx = 0;
    let mut after_ddash = false;
    while idx < args.len() {
        let arg = &args[idx];
        if !after_ddash && arg == "--" {
            after_ddash = true;
            idx += 1;
            continue;
        }
        if !after_ddash {
            if let Some((name, inline)) = split_flag(arg) {
                if try_consume_admin_flag(&mut admin, name, inline, args, &mut idx)? {
                    idx += 1;
                    continue;
                }
                match (sub1, sub2, name) {
                    (Some("token"), Some("issue"), "user-id") => {
                        user_id = next_string_val(name, inline, args, &mut idx)?
                    }
                    (Some("token"), Some("issue"), "label") => {
                        label = next_string_val(name, inline, args, &mut idx)?
                    }
                    (Some("token"), Some("issue"), "scope") => {
                        let v = next_string_val(name, inline, args, &mut idx)?;
                        push_string_slice(&mut scopes, &v);
                    }
                    (Some("token"), Some("revoke"), "token-id") => {
                        token_id_flag = next_string_val(name, inline, args, &mut idx)?
                    }
                    _ => return Err(format!("unknown flag: --{name}")),
                }
                idx += 1;
                continue;
            }
        }
        if sub1.is_none() {
            match arg.as_str() {
                "token" => sub1 = Some("token"),
                "status" => sub1 = Some("status"),
                other => {
                    return Err(format!(
                        "unknown command {other:?} for \"mnemon-horizon admin\""
                    ))
                }
            }
        } else if sub1 == Some("token") && sub2.is_none() {
            match arg.as_str() {
                "issue" => sub2 = Some("issue"),
                "list" => sub2 = Some("list"),
                "revoke" => sub2 = Some("revoke"),
                other => {
                    return Err(format!(
                        "unknown command {other:?} for \"mnemon-horizon admin token\""
                    ))
                }
            }
        } else {
            positionals.push(arg.clone());
        }
        idx += 1;
    }

    match (sub1, sub2) {
        (Some("token"), None) => {
            if !positionals.is_empty() {
                return Err(format!(
                    "unknown command {:?} for \"mnemon-horizon admin token\"",
                    positionals[0]
                ));
            }
            Ok(Command::AdminTokenGenerate)
        }
        (Some("token"), Some("issue")) => {
            if !positionals.is_empty() {
                return Err(format!(
                    "unknown command {:?} for \"mnemon-horizon admin token issue\"",
                    positionals[0]
                ));
            }
            Ok(Command::AdminTokenIssue(AdminTokenIssueArgs {
                admin,
                user_id,
                label,
                scopes,
            }))
        }
        (Some("token"), Some("list")) => {
            if !positionals.is_empty() {
                return Err(format!(
                    "unknown command {:?} for \"mnemon-horizon admin token list\"",
                    positionals[0]
                ));
            }
            Ok(Command::AdminTokenList(admin))
        }
        (Some("token"), Some("revoke")) => {
            if positionals.len() > 1 {
                return Err(format!(
                    "accepts at most 1 arg(s), received {}",
                    positionals.len()
                ));
            }
            let tid = if positionals.len() == 1 {
                positionals.remove(0)
            } else {
                token_id_flag
            };
            Ok(Command::AdminTokenRevoke(AdminTokenRevokeArgs {
                admin,
                token_id: tid,
            }))
        }
        (Some("status"), None) => {
            if !positionals.is_empty() {
                return Err(format!(
                    "unknown command {:?} for \"mnemon-horizon admin status\"",
                    positionals[0]
                ));
            }
            Ok(Command::AdminStatus(admin))
        }
        _ => Ok(Command::Help(root_help_text().to_string())),
    }
}

fn parse_storage(args: &[String]) -> Result<Command, String> {
    if args.is_empty() || has_help_flag(args) {
        return Ok(Command::Help(root_help_text().to_string()));
    }
    let mut sub: Option<&str> = None;
    let mut st = StorageArgs {
        data_dir: String::new(),
        data_root: String::new(),
    };
    let mut idx = 0;
    let mut after_ddash = false;
    while idx < args.len() {
        let arg = &args[idx];
        if !after_ddash && arg == "--" {
            after_ddash = true;
            idx += 1;
            continue;
        }
        if !after_ddash {
            if let Some((name, inline)) = split_flag(arg) {
                match name {
                    "data-dir" => st.data_dir = next_string_val(name, inline, args, &mut idx)?,
                    "data-root" => st.data_root = next_string_val(name, inline, args, &mut idx)?,
                    _ => return Err(format!("unknown flag: --{name}")),
                }
                idx += 1;
                continue;
            }
        }
        if sub.is_none() {
            match arg.as_str() {
                "verify" => sub = Some("verify"),
                "migrate" => sub = Some("migrate"),
                other => {
                    return Err(format!(
                        "unknown command {other:?} for \"mnemon-horizon storage\""
                    ))
                }
            }
        } else {
            return Err(format!(
                "unknown command {:?} for \"mnemon-horizon storage {}\"",
                arg,
                sub.unwrap_or_default()
            ));
        }
        idx += 1;
    }
    match sub {
        Some("verify") => Ok(Command::StorageVerify(st)),
        Some("migrate") => Ok(Command::StorageMigrate(st)),
        _ => Ok(Command::Help(root_help_text().to_string())),
    }
}
