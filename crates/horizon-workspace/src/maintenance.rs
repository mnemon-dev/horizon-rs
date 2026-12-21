use std::sync::Arc;
use std::time::Duration;

use axum::extract::Request;
use axum::http::{Method, StatusCode};
use axum::response::{IntoResponse, Response};
use horizon_llm::CallContext;
use horizon_store::{valid_source_id, Scope, StoreError, TARGET_SOURCE_CONSOLIDATE};
use serde::Serialize;
use serde_json::{json, Value as JsonValue};

use crate::error::{source_error, write_lite_add_error, write_raw_json, WorkspaceError};
use crate::intel_bridge::{
    ConsolidateRequest, Maintenance, MaintenanceChange, MaintenanceWitness,
};
use crate::metrics::ROUTE_OTHER;
use crate::operations::{check_op_runner_healthy, read_strict_body, OpResultValue};
use crate::registry::UserHold;
use crate::server::{ConsolidationMode, Server};
use crate::tokens::BoundUserToken;

#[derive(Debug, Clone, Default)]
struct ParsedMaintenanceRequest {
    user_id: String,
    key: String,
    op_id: String,
    plan: Maintenance,
    changes_present: bool,
    change_evidence_present: Vec<bool>,
}

fn decode_str_field(v: &JsonValue) -> Result<String, ()> {
    match v {
        JsonValue::Null => Ok(String::new()),
        JsonValue::String(s) => Ok(s.clone()),
        _ => Err(()),
    }
}

fn decode_isize_field(v: &JsonValue) -> Result<isize, ()> {
    match v {
        JsonValue::Null => Ok(0),
        JsonValue::Number(n) => n
            .as_i64()
            .and_then(|x| isize::try_from(x).ok())
            .ok_or(()),
        _ => Err(()),
    }
}

fn decode_bool_field(v: &JsonValue) -> Result<bool, ()> {
    match v {
        JsonValue::Null => Ok(false),
        JsonValue::Bool(b) => Ok(*b),
        _ => Err(()),
    }
}

fn parse_witness_value(v: &JsonValue) -> Result<MaintenanceWitness, ()> {
    let JsonValue::Object(map) = v else {
        return Err(());
    };
    let mut w = MaintenanceWitness::default();
    for (k, val) in map {
        if k.eq_ignore_ascii_case("source") {
            w.source = decode_str_field(val)?;
        } else if k.eq_ignore_ascii_case("document") {
            w.document = decode_str_field(val)?;
        } else if k.eq_ignore_ascii_case("hash") {
            w.hash = decode_str_field(val)?;
        } else if k.eq_ignore_ascii_case("start") {
            w.start = decode_isize_field(val)?;
        } else if k.eq_ignore_ascii_case("end") {
            w.end = decode_isize_field(val)?;
        } else {
            return Err(());
        }
    }
    Ok(w)
}

fn parse_change_value(v: &JsonValue) -> Result<(MaintenanceChange, bool), ()> {
    let JsonValue::Object(map) = v else {
        return Err(());
    };
    let mut c = MaintenanceChange::default();
    let mut ev_present = false;
    for (k, val) in map {
        if k.eq_ignore_ascii_case("kind") {
            c.kind = decode_str_field(val)?;
        } else if k.eq_ignore_ascii_case("thread") {
            c.thread = decode_str_field(val)?;
        } else if k.eq_ignore_ascii_case("title") {
            c.title = decode_str_field(val)?;
        } else if k.eq_ignore_ascii_case("key") {
            c.key = decode_str_field(val)?;
        } else if k.eq_ignore_ascii_case("text") {
            c.text = decode_str_field(val)?;
        } else if k.eq_ignore_ascii_case("evidence") {
            match val {
                JsonValue::Null => {
                    c.evidence.clear();
                    ev_present = false;
                }
                JsonValue::Array(arr) => {
                    ev_present = true;
                    let mut idxs = Vec::with_capacity(arr.len());
                    for item in arr {
                        let JsonValue::Number(n) = item else {
                            return Err(());
                        };
                        let idx = n
                            .as_i64()
                            .and_then(|x| isize::try_from(x).ok())
                            .ok_or(())?;
                        idxs.push(idx);
                    }
                    c.evidence = idxs;
                }
                _ => return Err(()),
            }
        } else if k.eq_ignore_ascii_case("conflict") {
            c.conflict = decode_bool_field(val)?;
        } else if k.eq_ignore_ascii_case("withdrawn") {
            c.withdrawn = decode_bool_field(val)?;
        } else {
            return Err(());
        }
    }
    Ok((c, ev_present))
}

fn parse_maintenance_request(v: &JsonValue) -> Result<ParsedMaintenanceRequest, ()> {
    let JsonValue::Object(map) = v else {
        return Err(());
    };
    let mut out = ParsedMaintenanceRequest::default();
    for (k, val) in map {
        if k.eq_ignore_ascii_case("userId") {
            out.user_id = decode_str_field(val)?;
        } else if k.eq_ignore_ascii_case("key") {
            out.key = decode_str_field(val)?;
        } else if k.eq_ignore_ascii_case("opId") {
            out.op_id = decode_str_field(val)?;
        } else if k.eq_ignore_ascii_case("plan") {
            match val {
                JsonValue::Null => {}
                JsonValue::Object(plan_map) => {
                    for (pk, pval) in plan_map {
                        if pk.eq_ignore_ascii_case("evidence") {
                            match pval {
                                JsonValue::Null => out.plan.evidence.clear(),
                                JsonValue::Array(arr) => {
                                    let mut wits = Vec::with_capacity(arr.len());
                                    for item in arr {
                                        wits.push(parse_witness_value(item)?);
                                    }
                                    out.plan.evidence = wits;
                                }
                                _ => return Err(()),
                            }
                        } else if pk.eq_ignore_ascii_case("changes") {
                            match pval {
                                JsonValue::Null => {
                                    out.plan.changes.clear();
                                    out.change_evidence_present.clear();
                                    out.changes_present = false;
                                }
                                JsonValue::Array(arr) => {
                                    out.changes_present = true;
                                    let mut chs = Vec::with_capacity(arr.len());
                                    let mut evp = Vec::with_capacity(arr.len());
                                    for item in arr {
                                        let (ch, ep) = parse_change_value(item)?;
                                        chs.push(ch);
                                        evp.push(ep);
                                    }
                                    out.plan.changes = chs;
                                    out.change_evidence_present = evp;
                                }
                                _ => return Err(()),
                            }
                        } else {
                            return Err(());
                        }
                    }
                }
                _ => return Err(()),
            }
        } else {
            return Err(());
        }
    }
    Ok(out)
}

#[derive(Serialize)]
struct CanonicalMaintenanceWitness<'a> {
    #[serde(rename = "Source")]
    source: &'a str,
    #[serde(rename = "Document")]
    document: &'a str,
    #[serde(rename = "Hash")]
    hash: &'a str,
    #[serde(rename = "Start")]
    start: isize,
    #[serde(rename = "End")]
    end: isize,
}

#[derive(Serialize)]
struct CanonicalMaintenanceChange<'a> {
    #[serde(rename = "Kind")]
    kind: &'a str,
    #[serde(rename = "Thread")]
    thread: &'a str,
    #[serde(rename = "Title")]
    title: &'a str,
    #[serde(rename = "Key")]
    key: &'a str,
    #[serde(rename = "Text")]
    text: &'a str,
    #[serde(rename = "Evidence")]
    evidence: Option<&'a [isize]>,
    #[serde(rename = "Conflict")]
    conflict: bool,
    #[serde(rename = "Withdrawn")]
    withdrawn: bool,
}

#[derive(Serialize)]
struct CanonicalMaintenancePlan<'a> {
    #[serde(rename = "Evidence")]
    evidence: Vec<CanonicalMaintenanceWitness<'a>>,
    #[serde(rename = "Changes")]
    changes: Option<Vec<CanonicalMaintenanceChange<'a>>>,
}

#[derive(Serialize)]
struct CanonicalMaintainPayload<'a> {
    plan: CanonicalMaintenancePlan<'a>,
    route: &'static str,
}

impl Server {
    pub async fn serve_maintenance(self: Arc<Self>, req: Request) -> Response {
        if req.method() == Method::OPTIONS {
            return StatusCode::NO_CONTENT.into_response();
        }
        if req.extensions().get::<BoundUserToken>().is_some()
            || self.mode != ConsolidationMode::Off
        {
            return write_lite_add_error(
                StatusCode::FORBIDDEN,
                "maintenance_disabled",
                "Requires local owner and manual consolidation",
            );
        }

        let Ok((_, raw_val)) = read_strict_body::<JsonValue>(req, 256 << 10).await else {
            return write_lite_add_error(
                StatusCode::BAD_REQUEST,
                "invalid_maintenance",
                "Invalid maintenance batch",
            );
        };
        let Ok(parsed) = parse_maintenance_request(&raw_val) else {
            return write_lite_add_error(
                StatusCode::BAD_REQUEST,
                "invalid_maintenance",
                "Invalid maintenance batch",
            );
        };
        if !parsed.key.is_empty()
            || parsed.user_id.trim().is_empty()
            || parsed.user_id.len() > 512
            || parsed.op_id.is_empty()
            || parsed.plan.evidence.is_empty()
        {
            return write_lite_add_error(
                StatusCode::BAD_REQUEST,
                "invalid_maintenance",
                "Invalid maintenance batch",
            );
        }

        let mut ids = Vec::new();
        for x in &parsed.plan.evidence {
            if !valid_source_id(&x.source) {
                return source_error(
                    "maintain",
                    &WorkspaceError::Store(StoreError::source_invalid()),
                );
            }
            if !ids.contains(&x.source) {
                ids.push(x.source.clone());
            }
        }
        ids.sort();

        let me = Arc::clone(&self);
        tokio::task::spawn_blocking(move || {
            let (ctx, _cancel) = CallContext::background().with_timeout(Duration::from_secs(60));
            let user = match me.users.acquire(&ctx, &parsed.user_id, false) {
                Ok(Some(u)) => UserHold::new(Arc::clone(&me.users), u),
                Ok(None) => {
                    return source_error(
                        "maintain",
                        &WorkspaceError::Store(StoreError::source_invalid()),
                    )
                }
                Err(e) => return source_error("maintain", &WorkspaceError::from_registry_err(e)),
            };

            let target_id = ids[0].clone();
            let canonical_changes = if parsed.changes_present || !parsed.plan.changes.is_empty() {
                Some(
                    parsed
                        .plan
                        .changes
                        .iter()
                        .enumerate()
                        .map(|(idx, c)| {
                            let ev_pres = parsed
                                .change_evidence_present
                                .get(idx)
                                .copied()
                                .unwrap_or(false);
                            CanonicalMaintenanceChange {
                                kind: &c.kind,
                                thread: &c.thread,
                                title: &c.title,
                                key: &c.key,
                                text: &c.text,
                                evidence: if ev_pres || !c.evidence.is_empty() {
                                    Some(c.evidence.as_slice())
                                } else {
                                    None
                                },
                                conflict: c.conflict,
                                withdrawn: c.withdrawn,
                            }
                        })
                        .collect(),
                )
            } else {
                None
            };
            let canonical_payload = CanonicalMaintainPayload {
                plan: CanonicalMaintenancePlan {
                    evidence: parsed
                        .plan
                        .evidence
                        .iter()
                        .map(|w| CanonicalMaintenanceWitness {
                            source: &w.source,
                            document: &w.document,
                            hash: &w.hash,
                            start: w.start,
                            end: w.end,
                        })
                        .collect(),
                    changes: canonical_changes,
                },
                route: "maintain",
            };
            let ids_for_run = ids.clone();
            let plan = parsed.plan.clone();

            let res = me.execute_operation(
                &ctx,
                &user.entry,
                &parsed.op_id,
                "",
                &canonical_payload,
                TARGET_SOURCE_CONSOLIDATE,
                &target_id,
                true,
                ROUTE_OTHER,
                me.search_gate.as_ref(),
                None,
                |op_ctx, runner| {
                    let agent = user.agent();
                    agent.check_sources_exist(&ids_for_run)?;
                    check_op_runner_healthy(Some(runner.as_ref()))?;
                    let _wguard = user.writes.lock();
                    for id in &ids_for_run {
                        agent.request_source_consolidation(id, "")?;
                    }
                    let c_res = me.consolidate_once(
                        op_ctx,
                        &user.entry,
                        ConsolidateRequest {
                            target_source_ids: ids_for_run,
                            managed: Some(plan),
                            ..Default::default()
                        },
                    )?;
                    Ok((
                        OpResultValue::Value(json!({
                            "threads": c_res.managed_threads,
                        })),
                        c_res.revision,
                    ))
                },
            );

            match res {
                Ok((raw, _)) => {
                    for id in &ids {
                        me.emit_consolidated(&user.entry, id, &Scope::default(), None);
                    }
                    write_raw_json(StatusCode::OK, raw)
                }
                Err(e) => source_error("maintain", &e),
            }
        })
        .await
        .unwrap_or_else(|_| {
            source_error("maintain", &WorkspaceError::Other("maintain task panicked".into()))
        })
    }
}
