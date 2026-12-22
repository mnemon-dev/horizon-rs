use crate::agent::{Message, Need, View};
use crate::judge::{judge_dialogue, JudgeCandidate, JudgeMessage, JUDGE_SOURCE};
use crate::loop_engine::{NEED_DONE, NEED_MET, SIMPLE_TABLED};
use crate::simple::{SimpleItem, SimpleRun};
use crate::{CallContext, RetrieveError};
use horizon_llm::{PromptSet, Question};
use horizon_safety::{
    author_excerpt, collapse_space, js_len, probability_order, SIMPLE_LISTING,
};
use horizon_store::{load_evidence, Evidence};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};

pub(crate) const JUDGE_BATCH: usize = 40;
pub(crate) const SHORTLIST_SIZE: usize = 64;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct BatchState {
    #[serde(rename = "dialogue")]
    pub dialogue: Vec<JudgeMessage>,
    #[serde(rename = "candidates")]
    pub candidates: Vec<JudgeCandidate>,
}

pub(crate) fn batch_request(
    texts: &PromptSet,
    dialogue: &[Message],
    candidates: &[JudgeCandidate],
) -> (BatchState, BTreeMap<String, Question>) {
    let mut state = BatchState {
        dialogue: judge_dialogue(dialogue, 6, SIMPLE_LISTING),
        candidates: Vec::with_capacity(candidates.len()),
    };
    let mut questions = BTreeMap::new();
    let needed_yes = texts.text("judge.needed.yes", &[]);
    let needed_no = texts.text("judge.needed.no", &[]);
    let superseded_yes = texts.text("judge.superseded.yes", &[]);
    let superseded_no = texts.text("judge.superseded.no", &[]);

    for (i, candidate) in candidates.iter().enumerate() {
        let id = format!("c{i}");
        let ref_str = texts.text("judge.ref", &[("candidate", id.as_str())]);
        state.candidates.push(JudgeCandidate {
            id,
            source: candidate.source.clone(),
            text: author_excerpt(&candidate.text, SIMPLE_LISTING),
        });
        let mut needed_crit = BTreeMap::new();
        needed_crit.insert("true".to_string(), needed_yes.clone());
        needed_crit.insert("false".to_string(), needed_no.clone());
        questions.insert(
            format!("n{i}"),
            Question {
                question_type: "noul".to_string(),
                instructions: texts.text("judge.needed.question", &[("ref", ref_str.as_str())]),
                criteria: needed_crit,
            },
        );

        let mut sup_crit = BTreeMap::new();
        sup_crit.insert("true".to_string(), superseded_yes.clone());
        sup_crit.insert("false".to_string(), superseded_no.clone());
        questions.insert(
            format!("s{i}"),
            Question {
                question_type: "noul".to_string(),
                instructions: texts.text("judge.superseded.question", &[("ref", ref_str.as_str())]),
                criteria: sup_crit,
            },
        );
    }
    (state, questions)
}

pub(crate) fn shortlist(
    run: &SimpleRun,
    table_ids: &[String],
    screened_ids: &[String],
    needs: &[Need],
) -> Vec<String> {
    let mut list = Vec::new();
    for k in 0..needs.len() {
        let mut yes: Vec<(String, f64)> = table_ids
            .iter()
            .filter_map(|id| {
                let item = run.items.get(id)?;
                let prob = *item.row.get(k)?;
                if prob >= 0.5 {
                    Some((id.clone(), prob))
                } else {
                    None
                }
            })
            .collect();
        yes.sort_by(|a, b| probability_order(a.1, b.1));
        list.extend(yes.into_iter().map(|(id, _)| id));
    }
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for id in list.iter().chain(screened_ids.iter()) {
        if out.len() >= SHORTLIST_SIZE {
            break;
        }
        if seen.insert(id.clone()) {
            out.push(id.clone());
        }
    }
    out
}

pub(crate) fn current(item: &SimpleItem) -> bool {
    item.superseded < 0.5
}

pub(crate) fn judged_order(run: &SimpleRun, scored: &[String]) -> Vec<String> {
    let mut order = scored.to_vec();
    order.sort_by(|a, b| {
        let na = run.items.get(a).map(|i| i.needed).unwrap_or(0.0);
        let nb = run.items.get(b).map(|i| i.needed).unwrap_or(0.0);
        probability_order(na, nb)
    });
    order
}

pub fn evidence_text_units(text: &str, after_item: bool) -> usize {
    let mut units = js_len(text);
    if after_item {
        units += 2;
    }
    units
}

fn gives_need(item: &SimpleItem, k: usize) -> bool {
    item.row.get(k).copied().unwrap_or(0.0) >= 0.5
}

pub(crate) fn routing_anchors(
    run: &SimpleRun,
    scored: &[String],
    need_count: usize,
) -> HashSet<String> {
    let order: Vec<String> = judged_order(run, scored)
        .into_iter()
        .filter(|id| {
            run.items
                .get(id)
                .is_some_and(|item| item.judged && current(item))
        })
        .collect();
    let mut anchors = HashSet::new();
    for k in 0..need_count {
        if anchors.len() >= SIMPLE_TABLED {
            break;
        }
        if let Some(id) = order
            .iter()
            .find(|id| run.items.get(*id).is_some_and(|item| gives_need(item, k)))
        {
            anchors.insert(id.clone());
        }
    }
    for id in order {
        if anchors.len() == SIMPLE_TABLED {
            break;
        }
        anchors.insert(id);
    }
    anchors
}

struct ViewFill {
    max_items: usize,
    max_chars: usize,
    used: usize,
    selected: Vec<String>,
    selected_set: HashSet<String>,
    texts: HashSet<String>,
    joined: bool,
    rune_units: bool,
}

impl ViewFill {
    fn new(max_items: usize, max_chars: usize) -> Self {
        Self {
            max_items,
            max_chars,
            used: 0,
            selected: Vec::new(),
            selected_set: HashSet::new(),
            texts: HashSet::new(),
            joined: false,
            rune_units: false,
        }
    }

    fn cost(&self, item: &SimpleItem) -> usize {
        if self.rune_units {
            let mut units = item.evidence.text.chars().count();
            if self.joined && !self.selected.is_empty() {
                units += 2;
            }
            units
        } else {
            evidence_text_units(&item.evidence.text, self.joined && !self.selected.is_empty())
        }
    }

    fn fits(&self, item: &SimpleItem) -> bool {
        self.selected.len() < self.max_items
            && self.used + self.cost(item) <= self.max_chars
            && !self.texts.contains(&collapse_space(&item.evidence.text))
    }

    fn take(&mut self, item: &SimpleItem) {
        self.used += self.cost(item);
        self.selected.push(item.id.clone());
        self.selected_set.insert(item.id.clone());
        self.texts.insert(collapse_space(&item.evidence.text));
    }

    fn cut(&self, run: &SimpleRun, candidates: &[String]) -> bool {
        candidates.iter().any(|id| {
            let Some(item) = run.items.get(id) else {
                return false;
            };
            !self.selected_set.contains(id)
                && !self.texts.contains(&collapse_space(&item.evidence.text))
        })
    }

    fn supplement_needs(
        &mut self,
        run: &SimpleRun,
        ranked: &[String],
        need_count: usize,
    ) -> bool {
        let mut room = self.max_chars / 6;
        let mut slots = 2usize;
        let mut cut = false;
        for k in 0..need_count {
            if self
                .selected
                .iter()
                .any(|id| run.items.get(id).is_some_and(|it| gives_need(it, k)))
            {
                continue;
            }
            let mut best_id: Option<String> = None;
            let mut best_prob = 0.0f64;
            let mut has_source = false;
            for id in ranked {
                let Some(item) = run.items.get(id) else {
                    continue;
                };
                if !item.judged || !current(item) || item.needed >= 0.5 || !gives_need(item, k) {
                    continue;
                }
                has_source = true;
                let cost = self.cost(item);
                let prob = item.row[k];
                if slots > 0
                    && cost <= room
                    && self.fits(item)
                    && (best_id.is_none() || prob > best_prob)
                {
                    best_id = Some(id.clone());
                    best_prob = prob;
                }
            }
            let Some(bid) = best_id else {
                cut = cut || has_source;
                continue;
            };
            if let Some(best_item) = run.items.get(&bid) {
                let c = self.cost(best_item);
                room = room.saturating_sub(c);
                slots = slots.saturating_sub(1);
                self.take(best_item);
            }
        }
        cut
    }
}

fn eligible(run: &SimpleRun, scored: &[String], needless: bool) -> Vec<String> {
    scored
        .iter()
        .filter(|id| {
            run.items
                .get(*id)
                .is_some_and(|item| current(item) && (!needless || item.needed >= 0.5))
        })
        .cloned()
        .collect()
}

fn composed_with_units(
    run: &SimpleRun,
    scored: &[String],
    needless: bool,
    max_items: usize,
    max_chars: usize,
    rune_units: bool,
) -> ViewFill {
    let order = judged_order(run, scored);
    let fill = if needless { 0 } else { max_items };
    let mut v = ViewFill::new(max_items, max_chars);
    v.rune_units = rune_units;
    for id in &order {
        if let Some(item) = run.items.get(id) {
            if current(item) && item.needed >= 0.5 && v.fits(item) {
                v.take(item);
            }
        }
    }
    for id in &order {
        if v.selected.len() >= fill {
            break;
        }
        if let Some(item) = run.items.get(id) {
            if current(item) && !v.selected_set.contains(id) && v.fits(item) {
                v.take(item);
            }
        }
    }
    v
}

fn compact_composed_with_units(
    run: &SimpleRun,
    scored: &[String],
    need_count: usize,
    max_items: usize,
    max_chars: usize,
    supplement: bool,
    rune_units: bool,
) -> (ViewFill, bool) {
    let mut v = ViewFill::new(max_items, max_chars);
    v.joined = true;
    v.rune_units = rune_units;
    let ranked = judged_order(run, scored);
    let order = eligible(run, &ranked, true);
    for k in 0..need_count {
        if v.selected
            .iter()
            .any(|id| run.items.get(id).is_some_and(|it| gives_need(it, k)))
        {
            continue;
        }
        for id in &order {
            if let Some(item) = run.items.get(id) {
                if gives_need(item, k) && v.fits(item) {
                    v.take(item);
                    break;
                }
            }
        }
    }
    let mut cut = false;
    if supplement {
        cut = v.supplement_needs(run, &ranked, need_count);
    }
    for id in &order {
        if let Some(item) = run.items.get(id) {
            if v.fits(item) {
                v.take(item);
            }
        }
    }
    (v, cut)
}

impl SimpleRun {
    pub fn judge_all(&mut self, ctx: &CallContext, list: &[String]) -> Result<(), RetrieveError> {
        for id in list {
            if let Some(item) = self.items.get_mut(id) {
                item.needed = item.screen;
                item.superseded = 0.0;
                item.judged = false;
            }
        }
        let batches: Vec<&[String]> = list.chunks(JUDGE_BATCH).collect();
        let afford = batches.len().min(self.decisions_left());
        let prompts = self.agent.prompts();

        let prepared: Vec<Vec<JudgeCandidate>> = batches[..afford]
            .iter()
            .map(|batch_ids| {
                batch_ids
                    .iter()
                    .enumerate()
                    .map(|(i, id)| {
                        let txt = self
                            .items
                            .get(id)
                            .map(|it| author_excerpt(&it.evidence.text, SIMPLE_LISTING))
                            .unwrap_or_default();
                        JudgeCandidate {
                            id: format!("c{i}"),
                            source: JUDGE_SOURCE.to_string(),
                            text: txt,
                        }
                    })
                    .collect()
            })
            .collect();

        let results: Vec<Result<HashMap<String, f64>, RetrieveError>> = std::thread::scope(|s| {
            let handles: Vec<_> = prepared
                .iter()
                .map(|texts| {
                    let s_ref = &*self;
                    let prompts_ref = &prompts;
                    s.spawn(move || {
                        let (state, questions) =
                            batch_request(prompts_ref, &s_ref.dialogue, texts);
                        s_ref.decide(ctx, &state, &questions)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(RetrieveError::Invalid("judge_all panicked".to_string()))
                    })
                })
                .collect()
        });

        let mut first_err: Option<RetrieveError> = None;
        for (b, res) in results.into_iter().enumerate() {
            match res {
                Ok(answers) => {
                    for (i, id) in batches[b].iter().enumerate() {
                        if let Some(item) = self.items.get_mut(id) {
                            item.needed = answers.get(&format!("n{i}")).copied().unwrap_or(0.0);
                            item.superseded =
                                answers.get(&format!("s{i}")).copied().unwrap_or(0.0);
                            item.judged = true;
                        }
                    }
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        if afford < batches.len() {
            return Err(RetrieveError::CallBudget);
        }
        Ok(())
    }

    pub fn compose(
        &self,
        ctx: &CallContext,
        stop: &str,
        scored: &[String],
    ) -> Result<View, RetrieveError> {
        let vc = self.agent.config.view.as_ref().cloned().unwrap_or_default();
        let max_chars = self.max_characters();
        let rune_units = self.req.max_characters > 0;
        let (mut v, mut cut) = if vc.compact {
            compact_composed_with_units(
                self,
                scored,
                self.needs.len(),
                self.req.max_items,
                max_chars,
                vc.route_before_pack,
                rune_units,
            )
        } else {
            (
                composed_with_units(
                    self,
                    scored,
                    self.needless,
                    self.req.max_items,
                    max_chars,
                    rune_units,
                ),
                false,
            )
        };
        if rune_units && v.selected.is_empty() && v.max_items > 0 {
            let ranked = judged_order(self, scored);
            for id in eligible(self, &ranked, true) {
                if let Some(item) = self.items.get(&id) {
                    if item.needed >= 0.5 {
                        v.take(item);
                        cut = true;
                        break;
                    }
                }
            }
        }
        let records = self.load_selected_records(ctx, &v.selected)?;
        let elig = eligible(self, scored, self.needless || vc.compact);
        let truncated = cut || v.cut(self, &elig);
        Ok(View {
            revision: self.revision.clone(),
            policy: self.policy(),
            needs: self.view_needs(&records),
            records,
            rank_order: None,
            index_revision: String::new(),
            index: Vec::new(),
            stop_reason: stop.to_string(),
            truncated,
            index_stale: false,
            stats: self.stats_now(),
            no_evidence: false,
        })
    }

    pub fn view_needs(&self, records: &[Evidence]) -> Vec<Need> {
        let evaluated = self.tabled();
        self.needs
            .iter()
            .enumerate()
            .map(|(k, need)| {
                let mut n = need.clone();
                n.covered = self
                    .need_states
                    .get(k)
                    .is_some_and(|st| st == NEED_MET || st == NEED_DONE);
                n.has_evidence = records
                    .iter()
                    .any(|rec| self.answer(&rec.reference.id, k) >= 0.5);
                n.evaluated = evaluated;
                n
            })
            .collect()
    }

    fn load_selected_records(
        &self,
        ctx: &CallContext,
        shown: &[String],
    ) -> Result<Vec<Evidence>, RetrieveError> {
        let mut values: HashMap<String, Evidence> = HashMap::with_capacity(shown.len());
        for batch_ids in shown.chunks(200) {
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
        let mut out = Vec::with_capacity(shown.len());
        for id in shown {
            let Some(mut val) = values.remove(id) else {
                return Err(RetrieveError::Invalid(
                    "evidence changed inside pinned revision".to_string(),
                ));
            };
            let Some(item) = self.items.get(id) else {
                return Err(RetrieveError::Invalid(
                    "evidence changed inside pinned revision".to_string(),
                ));
            };
            if val.reference.hash != item.evidence.reference.hash {
                return Err(RetrieveError::Invalid(
                    "evidence changed inside pinned revision".to_string(),
                ));
            }
            val.score = item.needed;
            out.push(val);
        }
        Ok(out)
    }
}
