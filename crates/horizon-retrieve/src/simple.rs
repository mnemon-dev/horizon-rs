use crate::agent::{
    Agent, Message, Need, ReadRequest, ReadStats, View, SEARCH_MODE_GROUNDED,
};
use crate::compose::{current, evidence_text_units, routing_anchors, shortlist};
use crate::plan_joint::JointSearchPlan;
use crate::pool::{mix_cues, CueSearch, SIMPLE_POOL_SIZE};
use crate::trace::{
    read_trace_from, ReadTrace, TRACE_CANDIDATES, TRACE_COMPOSE, TRACE_JUDGE, TRACE_NEED,
};
use crate::{CallContext, RetrieveError};
use horizon_store::{visible_source_heads_with_state, Evidence, Head, TimelineState};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone)]
pub(crate) struct SimpleItem {
    pub id: String,
    pub evidence: Evidence,
    pub screen: f64,
    pub has_screen: bool,
    pub row: Vec<f64>,
    pub needed: f64,
    pub superseded: f64,
    pub judged: bool,
    #[allow(dead_code)]
    pub first_seen: usize,
}

pub(crate) struct SimpleRun {
    pub agent: Arc<Agent>,
    pub req: ReadRequest,
    pub revision: String,
    pub dialogue: Vec<Message>,
    pub needs: Vec<Need>,
    pub needless: bool,
    pub joint: Option<JointSearchPlan>,
    pub items: HashMap<String, SimpleItem>,
    pub order: Vec<String>,
    pub searches: Vec<CueSearch>,
    pub tried: Vec<String>,
    pub rows: Vec<String>,
    pub rounds: usize,
    pub need_states: Vec<String>,
    pub stats: Mutex<ReadStats>,
    pub page_reads: usize,
    pub trace: Option<Arc<ReadTrace>>,
    pub layer_needed: bool,
}

impl SimpleRun {
    pub fn new(
        agent: Arc<Agent>,
        req: ReadRequest,
        revision: String,
        trace: Option<Arc<ReadTrace>>,
    ) -> Self {
        Self {
            agent,
            req,
            revision,
            dialogue: Vec::new(),
            needs: Vec::new(),
            needless: false,
            joint: None,
            items: HashMap::new(),
            order: Vec::new(),
            searches: Vec::new(),
            tried: Vec::new(),
            rows: Vec::new(),
            rounds: 0,
            need_states: Vec::new(),
            stats: Mutex::new(ReadStats::default()),
            page_reads: 0,
            trace,
            layer_needed: false,
        }
    }

    pub fn source_flow_mode(&self) -> bool {
        self.agent
            .config
            .view
            .as_ref()
            .is_some_and(|v| v.search_mode == SEARCH_MODE_GROUNDED)
    }

    pub fn visible_source_heads(
        &self,
        state: Option<&TimelineState>,
    ) -> Result<(Vec<Head>, std::collections::HashMap<String, bool>), RetrieveError> {
        Ok(visible_source_heads_with_state(
            &self.agent.store,
            self.agent.overlay.as_deref(),
            &self.revision,
            self.req.scope.clone(),
            state,
        )?)
    }

    pub fn max_characters(&self) -> usize {
        if self.req.max_characters > 0 {
            self.req.max_characters
        } else {
            self.agent
                .config
                .view
                .as_ref()
                .map(|v| v.character_limit())
                .unwrap_or(12000)
        }
    }

    pub fn max_candidates(&self) -> usize {
        if self.req.max_candidates > 0 {
            self.req.max_candidates
        } else {
            self.agent
                .config
                .view
                .as_ref()
                .map(|v| v.max_candidates)
                .unwrap_or(0)
        }
    }

    pub fn text_units(&self, text: &str, after_item: bool) -> usize {
        if self.req.max_characters > 0 {
            let mut n = text.chars().count();
            if after_item {
                n += 2;
            }
            n
        } else {
            evidence_text_units(text, after_item)
        }
    }

    pub fn no_evidence(&self, scored: &[String]) -> bool {
        if !self.stats_now().degraded.is_empty() || self.layer_needed {
            return false;
        }
        !scored.iter().any(|id| {
            self.items
                .get(id)
                .is_some_and(|item| !item.judged || (current(item) && item.needed >= 0.5))
        })
    }

    pub fn screen(&mut self, ctx: &CallContext, pool: &[String]) -> Result<(), RetrieveError> {
        match self.scan(ctx, pool) {
            Err(RetrieveError::CallBudget) => {
                self.degrade("scan-budget");
                Ok(())
            }
            other => other,
        }
    }

    pub fn degrade(&self, stage: &str) {
        let mut guard = self.stats.lock();
        if !guard.degraded.iter().any(|s| s == stage) {
            guard.degraded.push(stage.to_string());
        }
    }

    pub fn stats_now(&self) -> ReadStats {
        self.stats.lock().clone()
    }

    pub fn complete(
        &self,
        ctx: &CallContext,
        system: &str,
        prompt: &str,
        max_tokens: usize,
    ) -> Result<String, RetrieveError> {
        let planner = self.agent.models.planner.as_ref().ok_or_else(|| {
            RetrieveError::Invalid(
                "simple memory strategy requires planner and decision models".to_string(),
            )
        })?;
        let start = Instant::now();
        let res = planner.complete_with(ctx, system, prompt, max_tokens);
        let elapsed_ms = start.elapsed().as_micros() as f64 / 1000.0;
        let mut guard = self.stats.lock();
        guard.planner_calls += 1;
        guard.model_ms += elapsed_ms;
        match res {
            Ok((text, usage)) => {
                guard.usage.add(usage);
                Ok(text)
            }
            Err(err) => Err(RetrieveError::Llm(err)),
        }
    }

    pub fn policy(&self) -> String {
        self.agent.policy_hash.clone()
    }
}

impl Agent {
    pub(crate) fn read_simple(
        self: &Arc<Self>,
        ctx: &CallContext,
        mut req: ReadRequest,
        revision: String,
        lexical_behind: bool,
    ) -> Result<View, RetrieveError> {
        if req.max_items == 0 {
            req.max_items = self.max_items();
        }
        let mut r = SimpleRun::new(self.clone(), req, revision, read_trace_from(ctx));
        let trace_file = if !self.config.read_trace_directory.is_empty() {
            Some(r.begin_trace_file()?)
        } else {
            None
        };

        let run_result = self.execute_read_simple(ctx, &mut r, lexical_behind);
        if r.trace.is_some() {
            r.trace_end();
        }
        if let Some(finish) = trace_file {
            match &run_result {
                Ok(v) => finish(v, None)?,
                Err(e) => {
                    let _ = finish(&View::default(), Some(e));
                }
            }
        }
        run_result
    }

    fn execute_read_simple(
        &self,
        ctx: &CallContext,
        r: &mut SimpleRun,
        lexical_behind: bool,
    ) -> Result<View, RetrieveError> {
        if lexical_behind {
            r.degrade("lexical-index");
        }
        if r.trace.is_some() {
            r.trace_start();
        }
        let recent_start = r.req.recent.len().saturating_sub(5);
        for message in &r.req.recent[recent_start..] {
            if message.role != "user" && message.role != "assistant" {
                return Err(RetrieveError::Invalid(
                    "recent dialogue roles must be user or assistant".to_string(),
                ));
            }
            r.dialogue.push(message.clone());
        }
        r.dialogue.push(Message {
            role: "user".to_string(),
            text: r.req.question.clone(),
        });

        if !r.req.scope.source_ids.is_empty() {
            let (_, heads) = self.store.heads(&r.revision, r.req.scope.clone())?;
            let (pool, complete) = r.complete_source_pool(ctx, &heads)?;
            if complete {
                return r.read_small_source(ctx, &pool);
            }
        }

        let cues = r.plan(ctx)?;
        if r.trace.is_some() {
            r.trace_plan(&cues);
        }
        r.stage(TRACE_CANDIDATES);
        let mut pool_size = SIMPLE_POOL_SIZE;
        let limit = r.max_candidates();
        if limit > 0 {
            pool_size = pool_size.min(1usize.max(limit * 3 / 4));
        }
        let pool = if r.source_flow_mode() {
            r.admit_source_flow(ctx, &cues, pool_size)?
        } else {
            let pages = r.run_cues(ctx, &cues)?;
            let mixed = mix_cues(&pages, pool_size);
            let reserve = r.source_reserve();
            r.admit(ctx, &mixed, reserve)?
        };
        if r.trace.is_some() {
            r.trace_searches();
            r.trace_pool(&pool);
        }
        r.stage(TRACE_JUDGE);
        r.screen(ctx, &pool)?;
        r.stage(TRACE_NEED);
        let stop = r.run_loop(ctx)?;
        if r.trace.is_some() {
            r.trace_stop(&stop);
        }
        r.stage(TRACE_JUDGE);
        let viewable = r.viewable(&r.screened());
        let scored = shortlist(&r, &r.rows, &viewable, &r.needs);
        if let Err(err) = r.judge_all(ctx, &scored) {
            if let Some(c_err) = ctx.err() {
                return Err(RetrieveError::Llm(c_err));
            }
            if err.is_step_aborted() {
                return Err(err);
            }
            r.degrade("judge");
        }
        r.stage(TRACE_COMPOSE);
        let route_before_pack = self
            .config
            .view
            .as_ref()
            .is_some_and(|v| v.route_before_pack);
        let mut blocks = None;
        let mut index_revision = String::new();
        if route_before_pack {
            let anchors = routing_anchors(&r, &scored, r.needs.len());
            let (b, rev) = r.layer_blocks(ctx, &anchors)?;
            blocks = b;
            index_revision = rev;
        }
        let mut v = r.compose(ctx, &stop, &scored)?;
        if self.layer_on() {
            v = if route_before_pack {
                r.pack_layer(ctx, v, blocks, &index_revision)?
            } else {
                r.layer(ctx, v)?
            };
        }
        v.no_evidence = r.no_evidence(&scored) && (!route_before_pack || v.records.is_empty());
        if v.no_evidence {
            v.index.clear();
        }
        r.order_view(ctx, v)
    }
}
