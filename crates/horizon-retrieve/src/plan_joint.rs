use crate::agent::Need;
use crate::judge::JudgeCandidate;
use crate::plan::{conversation_text, last_message, Cue, CUE_PLAN_TOKENS, NEED_PLAN_TOKENS};
use crate::simple::SimpleRun;
use crate::source_flow::source_write_ages;
use crate::{CallContext, RetrieveError};
use horizon_consolidate::{go_escape_json_html, parse_timeline_reply, BM25Index};
use horizon_safety::{author_excerpt, js_len, js_slice};
use horizon_store::{visible_references, IndexItem, Reference};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{HashMap, HashSet};

fn de_null_string<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<String>::deserialize(deserializer)?.unwrap_or_default())
}

fn de_null_bool<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<bool>::deserialize(deserializer)?.unwrap_or(false))
}

fn de_null_string_vec<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let opt = Option::<Vec<Option<String>>>::deserialize(deserializer)?;
    Ok(opt
        .unwrap_or_default()
        .into_iter()
        .map(|s| s.unwrap_or_default())
        .collect())
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct JointNeed {
    #[serde(rename = "text", default, deserialize_with = "de_null_string")]
    pub text: String,
    #[serde(rename = "all", default, deserialize_with = "de_null_bool")]
    pub all: bool,
    #[serde(rename = "queries", default, deserialize_with = "de_null_string_vec")]
    pub queries: Vec<String>,
    #[serde(rename = "anchors", default, deserialize_with = "de_null_string_vec")]
    pub anchors: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct JointSearchPlan {
    pub needs: Vec<JointNeed>,
    pub directory: Vec<IndexItem>,
    pub index: Option<BM25Index>,
    pub revision: String,
    pub fresh: Vec<String>,
    pub anchors: HashMap<String, usize>,
    pub ages: HashMap<String, isize>,
}

pub(crate) fn structured_query(needs: &[Need]) -> String {
    needs
        .iter()
        .map(|n| n.text.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

impl SimpleRun {
    pub fn plan_joint(&mut self, ctx: &CallContext) -> Result<Vec<Cue>, RetrieveError> {
        let mut plan = self.search_directory()?;
        let mut preview = Vec::new();
        let mut aliases = HashMap::new();
        let mut used = 0usize;
        if let Some(ref idx) = plan.index {
            for i in idx.top(&last_message(&self.dialogue), 8) {
                let text = author_excerpt(&plan.directory[i].text, 240);
                let tlen = js_len(&text);
                if used + tlen > 1600 {
                    break;
                }
                let id = format!("a{}", preview.len());
                preview.push(JudgeCandidate {
                    id: id.clone(),
                    source: plan.directory[i].kind.clone(),
                    text,
                });
                aliases.insert(id, i);
                used += tlen;
            }
        }
        let raw_data = serde_json::to_string(&preview).unwrap_or_else(|_| "[]".to_string());
        let data = go_escape_json_html(&raw_data);
        let prompts = self.agent.prompts();
        let max_needs = prompts.number("planner.needs.count").max(0) as usize;
        let max_queries = prompts.number("planner.cues.count").max(0) as usize;
        let prompt = format!(
            "CONVERSATION:\n{}\nDIRECTORY:\n{}\nAt most {} needs and {} queries total.",
            conversation_text(&self.dialogue),
            data,
            max_needs,
            max_queries
        );
        let reply = self.complete(
            ctx,
            &prompts.text("planner.joint.system", &[]),
            &prompt,
            CUE_PLAN_TOKENS + NEED_PLAN_TOKENS,
        )?;
        let Some(object) = parse_timeline_reply(&reply) else {
            return Err(RetrieveError::Invalid(
                "joint search planner returned no JSON object".to_string(),
            ));
        };
        let needs_val = object.get("needs").cloned().ok_or_else(|| {
            RetrieveError::Invalid("joint search planner returned invalid needs".to_string())
        })?;
        let raw_needs: Vec<JointNeed> = if needs_val.is_null() {
            Vec::new()
        } else {
            serde_json::from_value(needs_val).map_err(|_| {
                RetrieveError::Invalid("joint search planner returned invalid needs".to_string())
            })?
        };

        let mut cues = vec![Cue {
            text: js_slice(&last_message(&self.dialogue), 0, 1000).to_string(),
            kind: "message".to_string(),
        }];
        plan.anchors.clear();
        self.needs.clear();

        for mut n in raw_needs.into_iter().take(max_needs) {
            let trimmed = n.text.trim().to_string();
            if trimmed.is_empty() {
                continue;
            }
            n.text = js_slice(&trimmed, 0, 500).to_string();
            let mut queries = Vec::new();
            let mut anchors = Vec::new();
            for q in n.queries {
                let qt = q.trim().to_string();
                if qt.is_empty() || js_len(&qt) > 120 || cues.len() - 1 >= max_queries {
                    continue;
                }
                queries.push(qt.clone());
                if !cues.iter().any(|c| c.text == qt) {
                    cues.push(Cue {
                        text: qt,
                        kind: "search".to_string(),
                    });
                }
            }
            for id in n.anchors {
                if let Some(&idx) = aliases.get(&id) {
                    plan.anchors.insert(id.clone(), idx);
                    anchors.push(id);
                }
            }
            n.queries = queries;
            n.anchors = anchors;
            self.needs.push(Need {
                text: n.text.clone(),
                all: n.all,
                covered: false,
                has_evidence: false,
                evaluated: false,
            });
            plan.needs.push(n);
        }

        if self.needs.is_empty() {
            let fallback = js_slice(&last_message(&self.dialogue), 0, 500).to_string();
            self.needs.push(Need {
                text: fallback.clone(),
                all: false,
                covered: false,
                has_evidence: false,
                evaluated: false,
            });
            plan.needs.push(JointNeed {
                text: fallback,
                ..JointNeed::default()
            });
        }
        self.tried = cues.iter().map(|c| c.text.clone()).collect();
        self.joint = Some(plan);
        Ok(cues)
    }

    pub fn search_directory(&self) -> Result<JointSearchPlan, RetrieveError> {
        self.build_search_directory(self.source_flow_mode())
    }

    pub fn build_search_directory(&self, flow: bool) -> Result<JointSearchPlan, RetrieveError> {
        let mut p = JointSearchPlan::default();
        if !self.agent.layer_on() || self.agent.overlay.is_none() {
            return Ok(p);
        }
        let (state, revision) = self.agent.load_effective_timelines(&self.req.scope)?;
        p.revision = revision;
        let (heads, allowed) = self.visible_source_heads(Some(&state))?;
        if flow {
            p.ages = source_write_ages(&heads);
        }
        let mut fresh_set = HashSet::new();
        for h in &heads {
            let src_ver = state
                .source_processed
                .get(&h.id)
                .map(|sp| sp.version)
                .unwrap_or(0);
            if h.version > state.watermark || (!h.source_id.is_empty() && src_ver != h.version) {
                if fresh_set.insert(h.id.clone()) {
                    p.fresh.push(h.id.clone());
                }
            }
        }
        for x in &state.pending {
            if allowed.get(&x.id).copied().unwrap_or(false) && fresh_set.insert(x.id.clone()) {
                p.fresh.push(x.id.clone());
            }
        }

        let mut add = |id: String, kind: &str, title: &str, date: &str, text: &str, refs: &[String]| {
            if !visible_references(refs, &allowed) {
                return;
            }
            let combined = format!("{title} {date} {text}").trim().to_string();
            let records = refs
                .iter()
                .map(|rid| Reference {
                    id: rid.clone(),
                    hash: String::new(),
                })
                .collect();
            p.directory.push(IndexItem {
                id,
                kind: kind.to_string(),
                title: title.to_string(),
                text: combined,
                date: date.to_string(),
                records,
                source_records: Vec::new(),
                items: Vec::new(),
            });
        };

        let mut titles = HashMap::new();
        for t in &state.memory.threads {
            titles.insert(t.id.as_str(), t.title.as_str());
        }
        for (i, e) in state.memory.events.iter().enumerate() {
            let mut text = e.text.clone();
            if flow && !e.entities.is_empty() {
                text.push(' ');
                text.push_str(&e.entities.join(" "));
            }
            let title = titles.get(e.thread.as_str()).copied().unwrap_or("");
            add(format!("e{i}"), "event", title, &e.date, &text, &e.records);
        }
        for key in &state.memory.fact_order {
            if let Some(vals) = state.memory.facts.get(key) {
                for (i, v) in vals.iter().enumerate() {
                    let mut text = v.value.clone();
                    if flow && !v.entities.is_empty() {
                        text.push(' ');
                        text.push_str(&v.entities.join(" "));
                    }
                    add(
                        format!("{key}:{i}"),
                        "value",
                        key,
                        &v.date,
                        &text,
                        &v.records,
                    );
                }
            }
        }
        for (i, d) in state.memory.directives.iter().enumerate() {
            add(format!("d{i}"), "directive", "", &d.date, &d.text, &d.records);
        }
        if !p.directory.is_empty() {
            let texts: Vec<String> = p.directory.iter().map(|item| item.text.clone()).collect();
            p.index = Some(BM25Index::new(&texts));
        }
        Ok(p)
    }
}
