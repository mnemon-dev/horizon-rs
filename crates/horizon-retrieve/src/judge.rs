use crate::agent::Message;
use crate::simple::{SimpleItem, SimpleRun};
use crate::{CallContext, RetrieveError};
use horizon_consolidate::judge_question_limit;
use horizon_llm::{validate_answers, PromptSet, Question};
use horizon_safety::{author_excerpt, is_js_space, js_len, SIMPLE_LISTING};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::sync::LazyLock;
use std::time::Instant;

pub(crate) const SCAN_CHUNK_ITEMS: usize = 120;
pub(crate) const SCAN_CHUNK_SIZE: usize = 24_000;
pub(crate) const TABLE_BATCH: usize = 24;
pub(crate) const SIMPLE_DECISION_BUDGET: usize = 128;
pub(crate) const JUDGE_SOURCE: &str = "journal";

static OPAQUE_ID_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"\[?[a-zA-Z-]*:?[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\]?",
    )
    .unwrap()
});

fn is_false(v: &bool) -> bool {
    !*v
}

pub(crate) fn trim_js_space_fast(s: &str) -> &str {
    s.trim_matches(is_js_space)
}

pub(crate) fn is_json_data_line(line: &str) -> bool {
    let trimmed = trim_js_space_fast(line);
    if trimmed.len() < 2 || !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return false;
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    !inner.contains(['\r', '\u{2028}', '\u{2029}'])
}

pub(crate) fn strip_opaque_ids(s: &str) -> std::borrow::Cow<'_, str> {
    if s.len() < 36 || !s.contains('-') {
        return std::borrow::Cow::Borrowed(s);
    }
    OPAQUE_ID_RE.replace_all(s, "")
}

pub(crate) fn collapse_line_breaks_and_trim(s: &str) -> String {
    if s.is_empty() {
        return String::new();
    }
    if !s.contains('\n') {
        return trim_js_space_fast(s).to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while !rest.is_empty() {
        match rest.find('\n') {
            None => {
                out.push_str(rest);
                break;
            }
            Some(nl) => {
                let seg = rest[..nl].trim_end_matches([' ', '\t']);
                out.push_str(seg);
                out.push_str(" / ");
                let after = rest[nl + 1..].trim_start_matches(is_js_space);
                rest = after;
            }
        }
    }
    trim_js_space_fast(&out).to_string()
}

pub(crate) fn recall_text(s: &str) -> String {
    if s.is_empty() {
        return String::new();
    }
    let mut filtered: std::borrow::Cow<'_, str> = std::borrow::Cow::Borrowed(s);
    if s.contains('{') {
        if !s.contains('\n') {
            if is_json_data_line(s) {
                return String::new();
            }
        } else {
            let lines: Vec<&str> = s.split('\n').collect();
            if lines.iter().any(|l| is_json_data_line(l)) {
                let kept: Vec<&str> = lines.into_iter().filter(|l| !is_json_data_line(l)).collect();
                filtered = std::borrow::Cow::Owned(kept.join("\n"));
            }
        }
    }
    let stripped = strip_opaque_ids(&filtered);
    collapse_line_breaks_and_trim(&stripped)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct JudgeMessage {
    #[serde(rename = "role")]
    pub role: String,
    #[serde(rename = "text")]
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct JudgeCandidate {
    #[serde(rename = "id")]
    pub id: String,
    #[serde(rename = "source")]
    pub source: String,
    #[serde(rename = "text")]
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct JudgeRubric {
    #[serde(rename = "question")]
    pub question: String,
    #[serde(rename = "yes")]
    pub yes: String,
    #[serde(rename = "no")]
    pub no: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct JudgeNeed {
    #[serde(rename = "id")]
    pub id: String,
    #[serde(rename = "need")]
    pub need: String,
    #[serde(rename = "all", default, skip_serializing_if = "is_false")]
    pub all: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ScanState {
    #[serde(rename = "dialogue")]
    pub dialogue: Vec<JudgeMessage>,
    #[serde(rename = "needs", default, skip_serializing_if = "Vec::is_empty")]
    pub needs: Vec<JudgeNeed>,
    #[serde(rename = "candidates")]
    pub candidates: Vec<JudgeCandidate>,
    #[serde(rename = "rubric")]
    pub rubric: JudgeRubric,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct NeedState {
    #[serde(rename = "dialogue")]
    pub dialogue: Vec<JudgeMessage>,
    #[serde(rename = "needs")]
    pub needs: Vec<JudgeNeed>,
    #[serde(rename = "candidates")]
    pub candidates: Vec<JudgeCandidate>,
    #[serde(rename = "rubric")]
    pub rubric: JudgeRubric,
}

pub(crate) fn judge_dialogue(dialogue: &[Message], count: usize, limit: usize) -> Vec<JudgeMessage> {
    let start = dialogue.len().saturating_sub(count);
    dialogue[start..]
        .iter()
        .map(|m| JudgeMessage {
            role: m.role.clone(),
            text: author_excerpt(&m.text, limit),
        })
        .collect()
}

pub(crate) fn judge_candidates(items: &[&SimpleItem]) -> Vec<JudgeCandidate> {
    items
        .iter()
        .enumerate()
        .map(|(i, item)| {
            let text = if item.evidence.source_id.is_empty() {
                recall_text(&item.evidence.text)
            } else {
                item.evidence.text.clone()
            };
            JudgeCandidate {
                id: format!("c{i}"),
                source: JUDGE_SOURCE.to_string(),
                text: author_excerpt(&text, SIMPLE_LISTING),
            }
        })
        .collect()
}

fn scan_chunks(run: &SimpleRun, ids: &[String]) -> Vec<Vec<String>> {
    let mut chunks = Vec::new();
    let mut chunk = Vec::new();
    let mut size = 0usize;
    for id in ids {
        let Some(item) = run.items.get(id) else {
            continue;
        };
        let cost = js_len(&item.evidence.text).min(SIMPLE_LISTING) + 40;
        if !chunk.is_empty() && (chunk.len() >= SCAN_CHUNK_ITEMS || size + cost > SCAN_CHUNK_SIZE) {
            chunks.push(std::mem::take(&mut chunk));
            size = 0;
        }
        chunk.push(id.clone());
        size += cost;
    }
    if !chunk.is_empty() {
        chunks.push(chunk);
    }
    chunks
}

impl SimpleRun {
    pub fn decisions_left(&self) -> usize {
        SIMPLE_DECISION_BUDGET.saturating_sub(self.stats.lock().decision_calls)
    }

    pub fn decide<S: Serialize>(
        &self,
        ctx: &CallContext,
        state: &S,
        questions: &BTreeMap<String, Question>,
    ) -> Result<HashMap<String, f64>, RetrieveError> {
        {
            let mut stats = self.stats.lock();
            if stats.decision_calls >= SIMPLE_DECISION_BUDGET {
                return Err(RetrieveError::CallBudget);
            }
            stats.decision_calls += 1;
        }
        let judge = self.agent.models.judge.as_ref().ok_or_else(|| {
            RetrieveError::Invalid(
                "simple memory strategy requires planner and decision models".to_string(),
            )
        })?;
        let state_val = serde_json::to_value(state).unwrap_or(serde_json::Value::Null);
        let start = Instant::now();
        let res = judge.decide_ordered(ctx, &state_val, questions);
        let elapsed_ms = start.elapsed().as_micros() as f64 / 1000.0;
        match res {
            Ok((answers, usage)) => {
                {
                    let mut stats = self.stats.lock();
                    stats.model_ms += elapsed_ms;
                    stats.usage.add(usage);
                }
                let q_map: HashMap<String, Question> =
                    questions.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
                validate_answers(&answers, &q_map)?;
                Ok(answers)
            }
            Err(err) => {
                self.stats.lock().model_ms += elapsed_ms;
                Err(RetrieveError::Llm(err))
            }
        }
    }

    pub fn scan(&mut self, ctx: &CallContext, ids: &[String]) -> Result<(), RetrieveError> {
        let chunks = scan_chunks(self, ids);
        let afford = chunks.len().min(self.decisions_left());
        let texts = self.agent.prompts();

        let prepared: Vec<Vec<JudgeCandidate>> = chunks[..afford]
            .iter()
            .map(|chunk_ids| {
                let items: Vec<&SimpleItem> = chunk_ids
                    .iter()
                    .filter_map(|id| self.items.get(id))
                    .collect();
                judge_candidates(&items)
            })
            .collect();

        let results: Vec<Result<HashMap<String, f64>, RetrieveError>> = std::thread::scope(|s| {
            let handles: Vec<_> = prepared
                .iter()
                .map(|cands| {
                    let s_ref = &*self;
                    let texts_ref = &texts;
                    s.spawn(move || s_ref.scan_candidates(ctx, cands, texts_ref))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err(RetrieveError::Invalid("scan panicked".to_string())))
                })
                .collect()
        });

        let mut first_err: Option<RetrieveError> = None;
        for (c, res) in results.into_iter().enumerate() {
            match res {
                Ok(answers) => {
                    for (i, id) in chunks[c].iter().enumerate() {
                        if let Some(item) = self.items.get_mut(id) {
                            item.screen = answers.get(&format!("n{i}")).copied().unwrap_or(0.0);
                            item.has_screen = true;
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
        if afford < chunks.len() {
            return Err(RetrieveError::CallBudget);
        }
        Ok(())
    }

    fn scan_candidates(
        &self,
        ctx: &CallContext,
        candidates: &[JudgeCandidate],
        texts: &PromptSet,
    ) -> Result<HashMap<String, f64>, RetrieveError> {
        let scan_ref = texts.text("judge.scan.ref", &[]);
        let rubric = JudgeRubric {
            question: texts.text("judge.needed.question", &[("ref", scan_ref.as_str())]),
            yes: texts.text("judge.needed.yes", &[]),
            no: texts.text("judge.needed.no", &[]),
        };
        let mut questions = BTreeMap::new();
        for (i, candidate) in candidates.iter().enumerate() {
            questions.insert(
                format!("n{i}"),
                Question {
                    question_type: "noul".to_string(),
                    instructions: texts
                        .text("judge.scan.instruction", &[("candidate", candidate.id.as_str())]),
                    criteria: BTreeMap::new(),
                },
            );
        }
        let state = ScanState {
            dialogue: judge_dialogue(&self.dialogue, 4, 300),
            needs: Vec::new(),
            candidates: candidates.to_vec(),
            rubric,
        };
        self.decide(ctx, &state, &questions)
    }

    pub fn tabled(&self) -> bool {
        self.needs.iter().any(|n| n.all) || self.needs.len() > 1
    }

    pub fn table(&mut self, ctx: &CallContext, ids: &[String]) -> Result<(), RetrieveError> {
        if !self.tabled() {
            for id in ids {
                let screen = self.items.get(id).map(|i| i.screen).unwrap_or(0.0);
                self.set_row(id, vec![screen]);
            }
            return Ok(());
        }
        let all: Vec<usize> = (0..self.needs.len()).collect();
        self.ask_needs(ctx, ids, &all)
    }

    fn ask_needs(
        &mut self,
        ctx: &CallContext,
        ids: &[String],
        asked: &[usize],
    ) -> Result<(), RetrieveError> {
        let limit = judge_question_limit(self.agent.models.judge.as_deref());
        let per = 1usize.max(asked.len().min(limit));
        let mut groups = Vec::new();
        let mut need_groups = Vec::new();
        for group in asked.chunks(per) {
            let list: Vec<JudgeNeed> = group
                .iter()
                .map(|&k| JudgeNeed {
                    id: format!("q{k}"),
                    need: self.needs[k].text.clone(),
                    all: false,
                })
                .collect();
            groups.push(group.to_vec());
            need_groups.push(list);
        }
        let batch_size = 1usize.max(TABLE_BATCH.min(limit / per));
        let dialogue = judge_dialogue(&self.dialogue, 6, SIMPLE_LISTING);
        let texts = self.agent.prompts();
        let rubric = JudgeRubric {
            question: texts.text("judge.table.question", &[]),
            yes: texts.text("judge.table.yes", &[]),
            no: texts.text("judge.table.no", &[]),
        };

        for part_ids in ids.chunks(batch_size) {
            let mut rows = vec![vec![0.0f64; self.needs.len()]; part_ids.len()];
            let cands = {
                let part_items: Vec<&SimpleItem> = part_ids
                    .iter()
                    .filter_map(|id| self.items.get(id))
                    .collect();
                judge_candidates(&part_items)
            };
            for (g, group) in groups.iter().enumerate() {
                let mut questions = BTreeMap::new();
                for i in 0..part_ids.len() {
                    let cid = format!("c{i}");
                    for &k in group {
                        let qid = format!("q{k}");
                        questions.insert(
                            format!("c{i}q{k}"),
                            Question {
                                question_type: "noul".to_string(),
                                instructions: texts.text(
                                    "judge.table.instruction",
                                    &[("candidate", cid.as_str()), ("need", qid.as_str())],
                                ),
                                criteria: BTreeMap::new(),
                            },
                        );
                    }
                }
                let state = NeedState {
                    dialogue: dialogue.clone(),
                    needs: need_groups[g].clone(),
                    candidates: cands.clone(),
                    rubric: rubric.clone(),
                };
                let answers = self.decide(ctx, &state, &questions)?;
                for (i, row) in rows.iter_mut().enumerate() {
                    for &k in group {
                        row[k] = answers.get(&format!("c{i}q{k}")).copied().unwrap_or(0.0);
                    }
                }
            }
            for (i, id) in part_ids.iter().enumerate() {
                self.set_row(id, std::mem::take(&mut rows[i]));
            }
        }
        Ok(())
    }

    pub fn set_row(&mut self, id: &str, row: Vec<f64>) {
        let was_empty = self.items.get(id).map(|i| i.row.is_empty()).unwrap_or(true);
        if let Some(item) = self.items.get_mut(id) {
            item.row = row;
        }
        if was_empty && !self.rows.iter().any(|r| r == id) {
            self.rows.push(id.to_string());
        }
    }
}
