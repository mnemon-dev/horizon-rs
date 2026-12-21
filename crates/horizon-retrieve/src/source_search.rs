use crate::agent::{Need, View};
use crate::compose::JUDGE_BATCH;
use crate::judge::recall_text;
use crate::plan::conversation_text;
use crate::simple::{SimpleItem, SimpleRun};
use crate::trace::{TRACE_CANDIDATES, TRACE_COMPOSE, TRACE_JUDGE};
use crate::{CallContext, RetrieveError};
use horizon_store::{load_evidence, Evidence, Head};

#[allow(dead_code)]
pub(crate) fn recall_evidence(e: &Evidence) -> String {
    if !e.source_id.is_empty() {
        if !e.role.is_empty() {
            format!("{}: {}", e.role, e.text)
        } else {
            e.text.clone()
        }
    } else {
        recall_text(&e.text)
    }
}

impl SimpleRun {
    pub fn complete_source_pool(
        &mut self,
        ctx: &CallContext,
        heads: &[Head],
    ) -> Result<(Vec<String>, bool), RetrieveError> {
        let mut bound = JUDGE_BATCH;
        let max_cand = self.max_candidates();
        if max_cand > 0 {
            bound = bound.min(max_cand);
        }
        if heads.len() > bound {
            return Ok((Vec::new(), false));
        }
        if let Some(c_err) = ctx.err() {
            return Err(RetrieveError::Llm(c_err));
        }
        let ids: Vec<String> = heads.iter().map(|h| h.id.clone()).collect();
        let values = load_evidence(
            &self.agent.store,
            &self.revision,
            self.req.scope.clone(),
            &ids,
        )?;
        let mut units = 0usize;
        for (i, value) in values.iter().enumerate() {
            units += self.text_units(&value.text, i > 0);
        }
        let char_cap = self
            .agent
            .config
            .view
            .as_ref()
            .map(|v| v.character_limit())
            .unwrap_or(12000)
            .max(self.max_characters());
        if units > char_cap {
            return Ok((Vec::new(), false));
        }
        let mut pool = Vec::with_capacity(values.len());
        for value in values {
            let id = value.reference.id.clone();
            let first_seen = self.order.len();
            self.items.insert(
                id.clone(),
                SimpleItem {
                    id: id.clone(),
                    evidence: value,
                    screen: 0.0,
                    has_screen: false,
                    row: Vec::new(),
                    needed: 0.0,
                    superseded: 0.0,
                    judged: false,
                    first_seen,
                },
            );
            self.order.push(id.clone());
            pool.push(id);
        }
        self.stats.lock().candidates = pool.len();
        Ok((pool, true))
    }

    pub fn read_small_source(
        &mut self,
        ctx: &CallContext,
        pool: &[String],
    ) -> Result<View, RetrieveError> {
        let need_text = if self.dialogue.len() > 1 {
            conversation_text(&self.dialogue)
        } else {
            self.req.question.clone()
        };
        self.needs = vec![Need {
            text: need_text,
            all: false,
            covered: false,
            has_evidence: false,
            evaluated: false,
        }];
        self.needless = true;
        self.stage(TRACE_CANDIDATES);
        if self.trace.is_some() {
            self.trace_pool(pool);
        }
        self.stage(TRACE_JUDGE);
        self.judge_all(ctx, pool)?;
        self.stage(TRACE_COMPOSE);
        let mut v = self.compose(ctx, "source-complete", pool)?;
        v.no_evidence = self.no_evidence(pool) && v.records.is_empty();
        if v.no_evidence {
            v.index.clear();
        }
        if self.trace.is_some() {
            self.trace_stop(&v.stop_reason);
        }
        self.order_view(ctx, v)
    }
}
