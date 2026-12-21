use crate::agent::{Need, ReadRequest, ReadStats, View};
use crate::layer::LitSets;
use crate::plan::Cue;
use crate::simple::SimpleRun;
use crate::{CallContext, RetrieveError};
use horizon_consolidate::item_id;
use horizon_safety::Usage;
use horizon_store::{event_threads, Evidence, TimelineMemory};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use uuid::Uuid;

pub(crate) const TRACE_CUES: &str = "cues";
pub(crate) const TRACE_CANDIDATES: &str = "candidates";
pub(crate) const TRACE_JUDGE: &str = "judge";
pub(crate) const TRACE_NEED: &str = "need";
pub(crate) const TRACE_COMPOSE: &str = "compose";

#[derive(Debug, Default)]
pub struct ReadTrace {
    pub(crate) inner: Mutex<ReadTraceData>,
}

impl ReadTrace {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn snapshot(&self) -> ReadTraceSnapshot {
        self.inner.lock().to_snapshot()
    }
}

impl Serialize for ReadTrace {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.snapshot().serialize(serializer)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReadTraceSnapshot {
    #[serde(rename = "Revision")]
    pub revision: String,
    #[serde(rename = "Stages")]
    pub stages: Vec<TraceStage>,
    #[serde(rename = "Cues")]
    pub cues: Vec<TraceCue>,
    #[serde(rename = "Needs")]
    pub needs: Vec<Need>,
    #[serde(rename = "Needless")]
    pub needless: bool,
    #[serde(rename = "Searches")]
    pub searches: Vec<TraceSearch>,
    #[serde(rename = "Pool")]
    pub pool: Vec<String>,
    #[serde(rename = "Rounds")]
    pub rounds: Vec<TraceRound>,
    #[serde(rename = "NeedStates")]
    pub need_states: Vec<String>,
    #[serde(rename = "Stop")]
    pub stop: String,
    #[serde(rename = "Items")]
    pub items: Vec<TraceItem>,
    #[serde(rename = "Layer")]
    pub layer: Vec<TraceLayerItem>,
    #[serde(rename = "Linked")]
    pub linked: Vec<TraceLinked>,
    #[serde(rename = "Sets")]
    pub sets: Vec<TraceEvidenceSet>,
    #[serde(rename = "Flow")]
    pub flow: Vec<TraceSourceFlow>,
    #[serde(rename = "RawRoutes", default, skip_serializing_if = "Vec::is_empty")]
    pub raw_routes: Vec<Vec<String>>,
    #[serde(
        rename = "PlannedSources",
        default,
        skip_serializing_if = "Vec::is_empty"
    )]
    pub planned_sources: Vec<TracePlannedSource>,
    #[serde(
        rename = "SourceScores",
        default,
        skip_serializing_if = "Vec::is_empty"
    )]
    pub source_scores: Vec<TraceSourceScore>,
    #[serde(rename = "NeedRoutes", default, skip_serializing_if = "Vec::is_empty")]
    pub need_routes: Vec<Vec<String>>,
}

#[derive(Debug, Default)]
pub(crate) struct ReadTraceData {
    pub revision: String,
    pub stages: Vec<TraceStage>,
    pub cues: Vec<TraceCue>,
    pub needs: Vec<Need>,
    pub needless: bool,
    pub searches: Vec<TraceSearch>,
    pub pool: Vec<String>,
    pub rounds: Vec<TraceRound>,
    pub need_states: Vec<String>,
    pub stop: String,
    pub items: Vec<TraceItem>,
    pub layer: Vec<TraceLayerItem>,
    pub linked: Vec<TraceLinked>,
    pub sets: Vec<TraceEvidenceSet>,
    pub flow: Vec<TraceSourceFlow>,
    pub raw_routes: Vec<Vec<String>>,
    pub planned_sources: Vec<TracePlannedSource>,
    pub source_scores: Vec<TraceSourceScore>,
    pub need_routes: Vec<Vec<String>>,

    pub open: String,
    pub since: Option<Instant>,
    pub stats: ReadStats,
}

impl ReadTraceData {
    fn to_snapshot(&self) -> ReadTraceSnapshot {
        ReadTraceSnapshot {
            revision: self.revision.clone(),
            stages: self.stages.clone(),
            cues: self.cues.clone(),
            needs: self.needs.clone(),
            needless: self.needless,
            searches: self.searches.clone(),
            pool: self.pool.clone(),
            rounds: self.rounds.clone(),
            need_states: self.need_states.clone(),
            stop: self.stop.clone(),
            items: self.items.clone(),
            layer: self.layer.clone(),
            linked: self.linked.clone(),
            sets: self.sets.clone(),
            flow: self.flow.clone(),
            raw_routes: self.raw_routes.clone(),
            planned_sources: self.planned_sources.clone(),
            source_scores: self.source_scores.clone(),
            need_routes: self.need_routes.clone(),
        }
    }

    pub fn close_stage(&mut self, stats: &ReadStats) {
        if self.open.is_empty() {
            return;
        }
        let pos = match self.stages.iter().position(|s| s.name == self.open) {
            Some(i) => i,
            None => {
                self.stages.push(TraceStage {
                    name: self.open.clone(),
                    ..TraceStage::default()
                });
                self.stages.len() - 1
            }
        };
        let elapsed_ns = self
            .since
            .map(|t| t.elapsed().as_nanos() as i64)
            .unwrap_or(0);
        let s = &mut self.stages[pos];
        s.duration_ns += elapsed_ns;
        s.planner_calls += stats.planner_calls.saturating_sub(self.stats.planner_calls);
        s.decision_calls += stats
            .decision_calls
            .saturating_sub(self.stats.decision_calls);
        s.usage.add(Usage {
            input_tokens: stats
                .usage
                .input_tokens
                .saturating_sub(self.stats.usage.input_tokens),
            output_tokens: stats
                .usage
                .output_tokens
                .saturating_sub(self.stats.usage.output_tokens),
            cache_hit_tokens: stats
                .usage
                .cache_hit_tokens
                .saturating_sub(self.stats.usage.cache_hit_tokens),
            usd: stats.usage.usd - self.stats.usage.usd,
            cny: stats.usage.cny - self.stats.usage.cny,
            cached: stats.usage.cached.saturating_sub(self.stats.usage.cached),
        });
        self.open.clear();
        self.since = None;
    }

    pub fn enter(&mut self, stage: &str, stats: ReadStats) {
        self.close_stage(&stats);
        self.open = stage.to_string();
        self.since = Some(Instant::now());
        self.stats = stats;
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TraceSourceFlow {
    #[serde(rename = "ID")]
    pub id: String,
    #[serde(rename = "Raw")]
    pub raw: f64,
    #[serde(rename = "Linked")]
    pub linked: f64,
    #[serde(rename = "Score")]
    pub score: f64,
    #[serde(rename = "WriteAge")]
    pub write_age: isize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TracePlannedSource {
    #[serde(rename = "ID")]
    pub id: String,
    #[serde(rename = "Records")]
    pub records: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TraceSourceScore {
    #[serde(rename = "ID")]
    pub id: String,
    #[serde(rename = "Score")]
    pub score: f64,
    #[serde(rename = "DirectoryIndex")]
    pub directory_index: usize,
    #[serde(rename = "Records", default, skip_serializing_if = "Vec::is_empty")]
    pub records: Vec<String>,
    #[serde(rename = "Selected")]
    pub selected: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TraceEvidenceSet {
    #[serde(rename = "IDs")]
    pub ids: Vec<String>,
    #[serde(rename = "Scores")]
    pub scores: Vec<f64>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TraceStage {
    #[serde(rename = "Name")]
    pub name: String,
    #[serde(rename = "Duration")]
    pub duration_ns: i64,
    #[serde(rename = "PlannerCalls")]
    pub planner_calls: usize,
    #[serde(rename = "DecisionCalls")]
    pub decision_calls: usize,
    #[serde(rename = "Usage")]
    pub usage: Usage,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceCue {
    #[serde(rename = "Text")]
    pub text: String,
    #[serde(rename = "Kind")]
    pub kind: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceSearch {
    #[serde(rename = "Text")]
    pub text: String,
    #[serde(rename = "Kind")]
    pub kind: String,
    #[serde(rename = "Ranked")]
    pub ranked: usize,
    #[serde(rename = "First")]
    pub first: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceRound {
    #[serde(rename = "Round")]
    pub round: usize,
    #[serde(rename = "Steps")]
    pub steps: Vec<String>,
    #[serde(rename = "Pages")]
    pub pages: Vec<TracePage>,
    #[serde(rename = "Searches")]
    pub searches: Vec<usize>,
    #[serde(rename = "Fresh")]
    pub fresh: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TracePage {
    #[serde(rename = "Search")]
    pub search: usize,
    #[serde(rename = "IDs")]
    pub ids: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TraceItem {
    #[serde(rename = "ID")]
    pub id: String,
    #[serde(rename = "Text")]
    pub text: String,
    #[serde(
        rename = "ScreenExcerpt",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub screen_excerpt: String,
    #[serde(
        rename = "FinalExcerpt",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub final_excerpt: String,
    #[serde(rename = "Screen")]
    pub screen: f64,
    #[serde(rename = "HasScreen")]
    pub has_screen: bool,
    #[serde(rename = "Row")]
    pub row: Vec<f64>,
    #[serde(rename = "Needed")]
    pub needed: f64,
    #[serde(rename = "Superseded")]
    pub superseded: f64,
    #[serde(rename = "Judged")]
    pub judged: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TraceLayerItem {
    #[serde(rename = "ID")]
    pub id: String,
    #[serde(rename = "Kind")]
    pub kind: String,
    #[serde(rename = "Text")]
    pub text: String,
    #[serde(rename = "Lit")]
    pub lit: usize,
    #[serde(rename = "Near")]
    pub near: isize,
    #[serde(rename = "Needed")]
    pub needed: f64,
    #[serde(rename = "Events")]
    pub events: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TraceLinked {
    #[serde(rename = "ID")]
    pub id: String,
    #[serde(rename = "Text")]
    pub text: String,
    #[serde(rename = "Needed")]
    pub needed: f64,
    #[serde(rename = "Joined")]
    pub joined: bool,
}

pub fn with_read_trace(ctx: &CallContext, t: Arc<ReadTrace>) -> CallContext {
    ctx.with_value(t)
}

pub(crate) fn read_trace_from(ctx: &CallContext) -> Option<Arc<ReadTrace>> {
    ctx.get_value::<ReadTrace>()
}

pub(crate) struct LayerTraceInput<'a> {
    pub memory: &'a TimelineMemory,
    pub anchors: &'a HashSet<String>,
    pub lit: &'a LitSets,
    pub thread_ids: &'a [String],
    pub topics: &'a [String],
    pub values: &'a [String],
    pub near_threads: &'a [usize],
    pub near_values: &'a [usize],
    pub thread_texts: &'a HashMap<String, String>,
    pub value_texts: &'a HashMap<String, String>,
    pub scores: &'a [f64],
}

impl SimpleRun {
    pub fn stage(&self, name: &str) {
        if let Some(ref trace) = self.trace {
            let stats = self.stats_now();
            trace.inner.lock().enter(name, stats);
        }
    }

    pub fn trace_start(&self) {
        if let Some(ref trace) = self.trace {
            trace.inner.lock().revision = self.revision.clone();
        }
        self.stage(TRACE_CUES);
    }

    pub fn trace_end(&self) {
        let Some(ref trace) = self.trace else {
            return;
        };
        let stats = self.stats_now();
        let mut items = Vec::with_capacity(self.order.len());
        for id in &self.order {
            if let Some(item) = self.items.get(id) {
                let (needed, superseded) = if item.judged {
                    (item.needed, item.superseded)
                } else {
                    (item.screen, 0.0)
                };
                items.push(TraceItem {
                    id: id.clone(),
                    text: item.evidence.text.clone(),
                    screen_excerpt: String::new(),
                    final_excerpt: String::new(),
                    screen: item.screen,
                    has_screen: item.has_screen,
                    row: item.row.clone(),
                    needed,
                    superseded,
                    judged: item.judged,
                });
            }
        }
        let mut inner = trace.inner.lock();
        inner.close_stage(&stats);
        inner.items = items;
        inner.need_states = self.need_states.clone();
    }

    pub fn trace_plan(&self, cues: &[Cue]) {
        let Some(ref trace) = self.trace else {
            return;
        };
        let traced: Vec<TraceCue> = cues
            .iter()
            .map(|c| TraceCue {
                text: c.text.clone(),
                kind: c.kind.clone(),
            })
            .collect();
        let mut inner = trace.inner.lock();
        inner.cues = traced;
        inner.needs = self.needs.clone();
        inner.needless = self.needless;
    }

    pub fn trace_searches(&self) -> Vec<usize> {
        let Some(ref trace) = self.trace else {
            return Vec::new();
        };
        let mut inner = trace.inner.lock();
        let mut added = Vec::new();
        for i in inner.searches.len()..self.searches.len() {
            let s = &self.searches[i];
            inner.searches.push(TraceSearch {
                text: s.cue.text.clone(),
                kind: s.cue.kind.clone(),
                ranked: s.ids.len(),
                first: s.ids[..s.offset].to_vec(),
            });
            added.push(i);
        }
        added
    }

    pub fn trace_pool(&self, pool: &[String]) {
        if let Some(ref trace) = self.trace {
            trace.inner.lock().pool = pool.to_vec();
        }
    }

    pub fn trace_round(
        &self,
        round: usize,
        steps: &[String],
        pages: Vec<TracePage>,
        fresh: &[String],
    ) {
        let searches = self.trace_searches();
        if let Some(ref trace) = self.trace {
            trace.inner.lock().rounds.push(TraceRound {
                round,
                steps: steps.to_vec(),
                pages,
                searches,
                fresh: fresh.to_vec(),
            });
        }
    }

    pub fn trace_stop(&self, stop: &str) {
        if let Some(ref trace) = self.trace {
            trace.inner.lock().stop = stop.to_string();
        }
    }

    pub fn trace_layer(&self, input: LayerTraceInput<'_>) {
        let Some(ref trace) = self.trace else {
            return;
        };
        let near = |indexes: &[usize], names: &[String], id: &str| -> isize {
            indexes
                .iter()
                .position(|&i| names.get(i).is_some_and(|n| n == id))
                .map(|p| p as isize)
                .unwrap_or(-1)
        };
        let lit_value = |key: &str| -> usize {
            input
                .memory
                .facts
                .get(key)
                .map(|vals| {
                    vals.iter()
                        .map(|v| {
                            v.records
                                .iter()
                                .filter(|id| input.anchors.contains(*id))
                                .count()
                        })
                        .sum()
                })
                .unwrap_or(0)
        };
        let (_, thread_events) = event_threads(input.memory);
        let mut items = Vec::with_capacity(input.topics.len() + input.values.len());
        for (i, id) in input.topics.iter().enumerate() {
            let events = thread_events
                .get(id)
                .map(|evs| evs.iter().map(|&e| item_id("e", e)).collect())
                .unwrap_or_default();
            items.push(TraceLayerItem {
                id: id.clone(),
                kind: "topic".to_string(),
                text: input.thread_texts.get(id).cloned().unwrap_or_default(),
                lit: input.lit.counts.get(id).copied().unwrap_or(0),
                near: near(input.near_threads, input.thread_ids, id),
                needed: input.scores[i],
                events,
            });
        }
        for (i, key) in input.values.iter().enumerate() {
            items.push(TraceLayerItem {
                id: key.clone(),
                kind: "value".to_string(),
                text: input.value_texts.get(key).cloned().unwrap_or_default(),
                lit: lit_value(key),
                near: near(input.near_values, &input.memory.fact_order, key),
                needed: input.scores[input.topics.len() + i],
                events: Vec::new(),
            });
        }
        trace.inner.lock().layer = items;
    }

    pub fn trace_linked(&self, found: &[Evidence], scores: &[f64], kept: &[Evidence]) {
        let Some(ref trace) = self.trace else {
            return;
        };
        let kept_ids: HashSet<&str> = kept.iter().map(|k| k.reference.id.as_str()).collect();
        let items: Vec<TraceLinked> = found
            .iter()
            .enumerate()
            .map(|(i, val)| TraceLinked {
                id: val.reference.id.clone(),
                text: val.text.clone(),
                needed: scores[i],
                joined: kept_ids.contains(val.reference.id.as_str()),
            })
            .collect();
        trace.inner.lock().linked = items;
    }

    #[allow(clippy::type_complexity)]
    pub fn begin_trace_file(
        &mut self,
    ) -> Result<Box<dyn FnOnce(&View, Option<&RetrieveError>) -> Result<(), RetrieveError>>, RetrieveError>
    {
        let dir = Path::new(&self.agent.config.read_trace_directory);
        let filename = format!("read-{}.json", Uuid::new_v4());
        let path = dir.join(filename);
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts
            .open(&path)
            .map_err(|e| RetrieveError::Io(format!("open private read trace: {e}")))?;
        let trace = self.trace.get_or_insert_with(ReadTrace::new).clone();
        let req_snapshot = self.req.clone();
        Ok(Box::new(move |v: &View, read_err: Option<&RetrieveError>| {
            #[derive(Serialize)]
            struct TraceFileEnvelope<'a> {
                #[serde(rename = "request")]
                request: &'a ReadRequest,
                #[serde(rename = "view")]
                view: &'a View,
                #[serde(rename = "trace")]
                trace: ReadTraceSnapshot,
                #[serde(
                    rename = "errorType",
                    default,
                    skip_serializing_if = "String::is_empty"
                )]
                error_type: String,
            }
            let error_type = match read_err {
                Some(_) => "RetrieveError".to_string(),
                None => String::new(),
            };
            let env = TraceFileEnvelope {
                request: &req_snapshot,
                view: v,
                trace: trace.snapshot(),
                error_type,
            };
            let mut raw = serde_json::to_vec(&env)
                .map_err(|e| RetrieveError::Io(format!("write private read trace: {e}")))?;
            raw.push(b'\n');
            file.write_all(&raw)
                .map_err(|e| RetrieveError::Io(format!("write private read trace: {e}")))?;
            Ok(())
        }))
    }
}
