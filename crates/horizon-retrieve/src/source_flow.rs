use crate::plan::Cue;
use crate::plan_joint::{structured_query, JointSearchPlan};
use crate::pool::{
    mix_cues, CueSearch, SIMPLE_PAGE_BUDGET, SIMPLE_SEARCH_LIMIT,
};
use crate::simple::SimpleRun;
use crate::trace::{TracePlannedSource, TraceSourceFlow};
use crate::{CallContext, RetrieveError};
use horizon_store::Head;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

pub(crate) fn source_rank_mass(rankings: &[Vec<String>]) -> HashMap<String, f64> {
    let mut mass: HashMap<String, f64> = HashMap::new();
    let mut count = 0usize;
    for ranking in rankings {
        let mut ids = Vec::new();
        let mut seen = HashSet::new();
        let mut sum = 0.0f64;
        for id in ranking {
            if !id.is_empty() && seen.insert(id.clone()) {
                ids.push(id.clone());
                sum += 1.0 / ((16 + ids.len()) as f64);
            }
        }
        if ids.is_empty() {
            continue;
        }
        count += 1;
        for (i, id) in ids.into_iter().enumerate() {
            *mass.entry(id).or_insert(0.0) += 1.0 / ((17 + i) as f64) / sum;
        }
    }
    if count > 0 {
        for v in mass.values_mut() {
            *v /= count as f64;
        }
    }
    mass
}

pub(crate) fn source_linked_mass(
    rankings: &[Vec<String>],
    references: &HashMap<String, Vec<String>>,
) -> HashMap<String, f64> {
    let mut refs: HashMap<String, Vec<String>> = HashMap::new();
    for (id, ids) in references {
        let mut seen = HashSet::new();
        let mut list = Vec::new();
        for rid in ids {
            if !rid.is_empty() && seen.insert(rid.clone()) {
                list.push(rid.clone());
            }
        }
        if !list.is_empty() {
            refs.insert(id.clone(), list);
        }
    }
    let filtered: Vec<Vec<String>> = rankings
        .iter()
        .map(|ranking| {
            ranking
                .iter()
                .filter(|id| refs.get(*id).is_some_and(|r| !r.is_empty()))
                .cloned()
                .collect()
        })
        .collect();
    let mass: BTreeMap<String, f64> = source_rank_mass(&filtered).into_iter().collect();
    let mut linked: HashMap<String, f64> = HashMap::new();
    for (id, m_val) in mass {
        if let Some(rids) = refs.get(&id) {
            let share = m_val / (rids.len() as f64);
            for rid in rids {
                *linked.entry(rid.clone()).or_insert(0.0) += share;
            }
        }
    }
    linked
}

pub(crate) fn rank_source_flow(
    raw: &[Vec<String>],
    directory: &[Vec<String>],
    refs: &HashMap<String, Vec<String>>,
    ages: &HashMap<String, isize>,
    recent: bool,
) -> Vec<TraceSourceFlow> {
    let rm = source_rank_mass(raw);
    let lm = source_linked_mass(directory, refs);
    let mut rw = 0.5f64;
    let mut lw = 0.5f64;
    if rm.is_empty() {
        lw = 1.0;
    }
    if lm.is_empty() {
        rw = 1.0;
    }
    let mut ids: HashSet<String> = rm.keys().cloned().collect();
    ids.extend(lm.keys().cloned());

    let mut out = Vec::with_capacity(ids.len());
    for id in ids {
        let age = ages.get(&id).copied().unwrap_or(-1);
        let raw_s = rm.get(&id).copied().unwrap_or(0.0);
        let linked_s = lm.get(&id).copied().unwrap_or(0.0);
        let mut score = rw * raw_s + lw * linked_s;
        if recent && age >= 0 {
            score *= 0.2 + 0.8 * (-(age as f64) / 16.0).exp2();
        }
        out.push(TraceSourceFlow {
            id,
            raw: raw_s,
            linked: linked_s,
            score,
            write_age: age,
        });
    }
    out.sort_by(|a, b| {
        if a.score != b.score {
            b.score.total_cmp(&a.score)
        } else {
            a.id.cmp(&b.id)
        }
    });
    out
}

pub(crate) fn source_write_ages(heads: &[Head]) -> HashMap<String, isize> {
    let ordered: Vec<i64> = heads
        .iter()
        .map(|h| h.write_revision)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let rev_age: HashMap<i64, isize> = ordered
        .iter()
        .enumerate()
        .map(|(i, &rev)| (rev, (ordered.len() - 1 - i) as isize))
        .collect();
    heads
        .iter()
        .map(|h| (h.id.clone(), *rev_age.get(&h.write_revision).unwrap_or(&0)))
        .collect()
}

fn planned_source_entries(p: &JointSearchPlan) -> Vec<usize> {
    let mut selected = Vec::new();
    let mut seen = HashSet::new();
    for need in &p.needs {
        for alias in &need.anchors {
            if let Some(&i) = p.anchors.get(alias) {
                if i < p.directory.len() && seen.insert(i) {
                    selected.push(i);
                }
            }
        }
    }
    selected
}

fn source_directory_routes(
    p: &JointSearchPlan,
    cues: &[Cue],
) -> (Vec<Vec<String>>, HashMap<String, Vec<String>>) {
    let mut rankings = Vec::new();
    let mut refs: HashMap<String, Vec<String>> = HashMap::new();
    let Some(ref idx) = p.index else {
        return (rankings, refs);
    };
    for c in cues {
        let mut ranking = Vec::new();
        for i in idx.top(&c.text, 120) {
            let id = i.to_string();
            ranking.push(id.clone());
            refs.entry(id).or_insert_with(|| {
                p.directory[i]
                    .records
                    .iter()
                    .map(|r| r.id.clone())
                    .collect()
            });
        }
        rankings.push(ranking);
    }
    let mut selected = Vec::new();
    for i in planned_source_entries(p) {
        let id = i.to_string();
        selected.push(id.clone());
        refs.entry(id).or_insert_with(|| {
            p.directory[i]
                .records
                .iter()
                .map(|r| r.id.clone())
                .collect()
        });
    }
    if !selected.is_empty() {
        rankings.push(selected);
    }
    (rankings, refs)
}

impl SimpleRun {
    pub fn admit_source_flow(
        &mut self,
        ctx: &CallContext,
        cues: &[Cue],
        size: usize,
    ) -> Result<Vec<String>, RetrieveError> {
        let p = match &self.joint {
            Some(existing) => existing.clone(),
            None => self.build_search_directory(true)?,
        };
        if let Some(ref trace) = self.trace {
            let mut inner = trace.inner.lock();
            for i in planned_source_entries(&p) {
                inner.planned_sources.push(TracePlannedSource {
                    id: p.directory[i].id.clone(),
                    records: p.directory[i]
                        .records
                        .iter()
                        .map(|r| r.id.clone())
                        .collect(),
                });
            }
        }
        let mut raw = Vec::with_capacity(cues.len());
        let mut pages = Vec::with_capacity(cues.len());
        for c in cues {
            let s_idx = self.search(ctx, c.clone())?;
            raw.push(self.searches[s_idx].ids.clone());
            pages.push(self.next_search_page(s_idx));
        }
        let (directory, refs) = source_directory_routes(&p, cues);
        if let Some(ref trace) = self.trace {
            let mut inner = trace.inner.lock();
            for route in &raw {
                inner.raw_routes.push(route.clone());
            }
        }
        let reserve = self.source_reserve();
        if refs.is_empty() || self.page_reads >= SIMPLE_PAGE_BUDGET {
            let mixed = mix_cues(&pages, size);
            return self.admit(ctx, &mixed, reserve);
        }
        let mut frontier = rank_source_flow(&raw, &directory, &refs, &p.ages, false);
        frontier.truncate(SIMPLE_SEARCH_LIMIT);
        let ids: Vec<String> = frontier.iter().map(|item| item.id.clone()).collect();
        let offset = size.min(ids.len());
        let pool = self.admit(ctx, &ids[..offset], reserve)?;
        let exhausted = offset == ids.len();
        self.searches.push(CueSearch {
            cue: Cue {
                text: structured_query(&self.needs),
                kind: "source-flow".to_string(),
            },
            ids,
            offset,
            exhausted,
        });
        self.page_reads += 1;
        if let Some(ref trace) = self.trace {
            trace.inner.lock().flow = frontier;
        }
        Ok(pool)
    }
}
