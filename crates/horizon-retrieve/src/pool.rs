use crate::plan::Cue;
use crate::simple::{SimpleItem, SimpleRun};
use crate::{CallContext, RetrieveError};
use horizon_safety::probability_order;
use horizon_store::{load_evidence, Evidence, QueryRequest};
use serde_json::{Map as JsonMap, Value};
use std::collections::{HashMap, HashSet};
use std::time::Instant;

pub(crate) const SIMPLE_PAGE_SIZE: usize = 20;
pub(crate) const SIMPLE_PAGE_BUDGET: usize = 15;
pub(crate) const SIMPLE_SEARCH_LIMIT: usize = 200;
pub(crate) const SIMPLE_POOL_SIZE: usize = 48;

#[derive(Debug, Clone)]
pub(crate) struct CueSearch {
    pub cue: Cue,
    pub ids: Vec<String>,
    pub offset: usize,
    pub exhausted: bool,
}

impl CueSearch {
    pub fn page(&mut self) -> Vec<String> {
        let end = (self.offset + SIMPLE_PAGE_SIZE).min(self.ids.len());
        let ids = self.ids[self.offset..end].to_vec();
        self.offset = end;
        self.exhausted = end == self.ids.len();
        ids
    }
}

pub(crate) fn mix_cues(lists: &[Vec<String>], limit: usize) -> Vec<String> {
    if limit == 0 || lists.is_empty() {
        return Vec::new();
    }
    let cap_hint: usize = lists.iter().map(|l| l.len()).sum();
    let mut score: HashMap<String, f64> = HashMap::with_capacity(cap_hint);
    let mut keys: Vec<String> = Vec::with_capacity(cap_hint);
    for list in lists {
        for (rank, id) in list.iter().enumerate() {
            if !score.contains_key(id) {
                keys.push(id.clone());
            }
            *score.entry(id.clone()).or_insert(0.0) += 1.0 / (60.0 + rank as f64);
        }
    }
    let share = 1usize.max(limit / 1usize.max(lists.len()));
    let mut chosen: HashSet<String> = HashSet::with_capacity(limit.min(keys.len()));
    let mut out: Vec<String> = Vec::with_capacity(limit.min(keys.len()));
    for list in lists {
        let mut taken = 0usize;
        for id in list {
            if taken >= share || out.len() >= limit {
                break;
            }
            if chosen.insert(id.clone()) {
                out.push(id.clone());
                taken += 1;
            }
        }
    }
    keys.sort_by(|a, b| {
        let sa = score.get(a).copied().unwrap_or(0.0);
        let sb = score.get(b).copied().unwrap_or(0.0);
        probability_order(sa, sb)
    });
    for id in keys {
        if out.len() >= limit {
            break;
        }
        if chosen.insert(id.clone()) {
            out.push(id);
        }
    }
    out
}

impl SimpleRun {
    pub fn search(&mut self, ctx: &CallContext, c: Cue) -> Result<usize, RetrieveError> {
        if let Some(c_err) = ctx.err() {
            return Err(RetrieveError::Llm(c_err));
        }
        if self.page_reads >= SIMPLE_PAGE_BUDGET {
            let idx = self.searches.len();
            self.searches.push(CueSearch {
                cue: c,
                ids: Vec::new(),
                offset: 0,
                exhausted: true,
            });
            return Ok(idx);
        }
        let mut input = JsonMap::new();
        let match_mode = if self.agent.config.embedding.is_some() {
            "hybrid"
        } else {
            "bm25"
        };
        input.insert("match".to_string(), Value::String(match_mode.to_string()));
        input.insert("query".to_string(), Value::String(c.text.clone()));

        let start = Instant::now();
        let result = self.agent.store.query(QueryRequest {
            revision: self.revision.clone(),
            input,
            scope: self.req.scope.clone(),
            embedding: self.agent.config.embedding.clone(),
            index: self.agent.config.index.clone(),
            candidate_limit: SIMPLE_SEARCH_LIMIT,
        });
        let elapsed_ms = start.elapsed().as_micros() as f64 / 1000.0;
        {
            let mut stats = self.stats.lock();
            stats.searches += 1;
            stats.query_ms += elapsed_ms;
        }
        let result = result?;
        if let Some(ref idx_res) = result.index {
            let mut stats = self.stats.lock();
            for (route, &n) in &idx_res.routes {
                if route != "base" && n > 0 {
                    *stats.index_routes.entry(route.clone()).or_insert(0) += 1;
                }
            }
        }
        let ids: Vec<String> = result.ids.into_iter().take(SIMPLE_SEARCH_LIMIT).collect();
        let idx = self.searches.len();
        self.searches.push(CueSearch {
            cue: c,
            ids,
            offset: 0,
            exhausted: false,
        });
        Ok(idx)
    }

    pub fn next_search_page(&mut self, search_idx: usize) -> Vec<String> {
        if self.searches[search_idx].exhausted {
            return Vec::new();
        }
        if self.page_reads >= SIMPLE_PAGE_BUDGET {
            self.searches[search_idx].exhausted = true;
            return Vec::new();
        }
        self.page_reads += 1;
        self.searches[search_idx].page()
    }

    pub fn run_cues(&mut self, ctx: &CallContext, cues: &[Cue]) -> Result<Vec<Vec<String>>, RetrieveError> {
        let mut pages = Vec::with_capacity(cues.len());
        for c in cues {
            let s_idx = self.search(ctx, c.clone())?;
            pages.push(self.next_search_page(s_idx));
        }
        Ok(pages)
    }

    pub fn source_reserve(&self) -> usize {
        if self.agent.layer_on() {
            self.agent
                .config
                .view
                .as_ref()
                .map(|v| v.source_candidates)
                .unwrap_or(0)
        } else {
            0
        }
    }

    pub fn candidate_room(&self, want: usize, reserved: usize) -> usize {
        let limit = self.max_candidates();
        if limit > 0 {
            want.min(limit.saturating_sub(reserved).saturating_sub(self.items.len()))
        } else {
            want
        }
    }

    pub fn admit(
        &mut self,
        ctx: &CallContext,
        ids: &[String],
        reserved: usize,
    ) -> Result<Vec<String>, RetrieveError> {
        let room = self.candidate_room(ids.len(), reserved);
        if room == 0 {
            return Ok(Vec::new());
        }
        let mut seen_fresh = HashSet::with_capacity(ids.len());
        let mut fresh = Vec::with_capacity(ids.len());
        for id in ids {
            if !self.items.contains_key(id) && seen_fresh.insert(id.clone()) {
                fresh.push(id.clone());
            }
        }
        if fresh.is_empty() {
            return Ok(Vec::new());
        }
        let mut values: HashMap<String, Evidence> = HashMap::with_capacity(fresh.len());
        for batch_ids in fresh.chunks(200) {
            if let Some(c_err) = ctx.err() {
                return Err(RetrieveError::Llm(c_err));
            }
            let batch = load_evidence(
                &self.agent.store,
                &self.revision,
                self.req.scope.clone(),
                batch_ids,
            )?;
            for val in batch {
                values.insert(val.reference.id.clone(), val);
            }
        }
        let mut added = Vec::with_capacity(room.min(values.len()));
        for id in fresh {
            let Some(val) = values.remove(&id) else {
                continue;
            };
            let first_seen = self.order.len();
            let item = SimpleItem {
                id: id.clone(),
                evidence: val,
                screen: 0.0,
                has_screen: false,
                row: Vec::new(),
                needed: 0.0,
                superseded: 0.0,
                judged: false,
                first_seen,
            };
            self.items.insert(id.clone(), item);
            self.order.push(id.clone());
            added.push(id);
            if added.len() == room {
                break;
            }
        }
        self.stats.lock().candidates = self.items.len();
        Ok(added)
    }
}
