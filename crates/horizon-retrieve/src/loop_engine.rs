use crate::agent::Need;
use crate::simple::SimpleRun;
use crate::trace::TracePage;
use crate::{CallContext, RetrieveError};
use horizon_safety::probability_order;
use std::collections::{HashMap, HashSet};

pub(crate) const SIMPLE_ROUNDS: usize = 3;
pub(crate) const SIMPLE_TABLED: usize = 16;

pub(crate) const STOP_COVERED: &str = "covered";
pub(crate) const STOP_GIVEN_UP: &str = "given up";
pub(crate) const STOP_ROUNDS: &str = "rounds";
pub(crate) const STOP_CANDIDATE_LIMIT: &str = "candidate-limit";

pub(crate) const NEED_OPEN: &str = "open";
pub(crate) const NEED_MET: &str = "met";
pub(crate) const NEED_DONE: &str = "done";
pub(crate) const NEED_GIVEN_UP: &str = "given up";
pub(crate) const STEP_NONE: &str = "none";
pub(crate) const STEP_PAGE: &str = "page";
pub(crate) const STEP_SEARCH: &str = "search";

#[derive(Clone, Copy)]
struct Placement {
    at: usize,
    rank: usize,
}

#[derive(Clone, Copy, Default)]
struct NeedFailure {
    page: bool,
    search: bool,
}

impl SimpleRun {
    pub fn answer(&self, id: &str, k: usize) -> f64 {
        self.items
            .get(id)
            .and_then(|item| item.row.get(k).copied())
            .unwrap_or(0.0)
    }

    pub fn yes(&self, k: usize) -> Vec<String> {
        self.rows
            .iter()
            .filter(|id| self.answer(id, k) >= 0.5)
            .cloned()
            .collect()
    }

    pub fn lead(&self, k: usize) -> String {
        let mut best = String::new();
        for id in &self.rows {
            if best.is_empty() {
                best = id.clone();
                continue;
            }
            let a_id = self.answer(id, k);
            let a_best = self.answer(&best, k);
            let s_id = self.items.get(id).map(|i| i.screen).unwrap_or(0.0);
            let s_best = self.items.get(&best).map(|i| i.screen).unwrap_or(0.0);
            if a_id > a_best || (a_id == a_best && s_id > s_best) {
                best = id.clone();
            }
        }
        best
    }

    pub fn viewable(&self, ids: &[String]) -> Vec<String> {
        let mut items: Vec<(String, f64)> = ids
            .iter()
            .filter_map(|id| {
                let item = self.items.get(id)?;
                if item.has_screen {
                    Some((id.clone(), item.screen))
                } else {
                    None
                }
            })
            .collect();
        items.sort_by(|a, b| probability_order(a.1, b.1));
        items
            .into_iter()
            .enumerate()
            .filter(|(rank, (_, screen))| *rank < SIMPLE_TABLED || *screen >= 0.5)
            .map(|(_, (id, _))| id)
            .collect()
    }

    pub fn screened(&self) -> Vec<String> {
        self.order
            .iter()
            .filter(|id| self.items.get(*id).is_some_and(|i| i.has_screen))
            .cloned()
            .collect()
    }

    pub fn run_loop(&mut self, ctx: &CallContext) -> Result<String, RetrieveError> {
        let mut stop = STOP_ROUNDS.to_string();
        let mut latest: Vec<Vec<String>> = Vec::with_capacity(self.searches.len());
        let mut offset: Vec<usize> = Vec::with_capacity(self.searches.len());
        let mut place: HashMap<String, Placement> = HashMap::new();

        let locate =
            |at: usize, page: &[String], off: &[usize], pl: &mut HashMap<String, Placement>| {
                for (i, id) in page.iter().enumerate() {
                    let rank = off[at] + i;
                    match pl.get(id) {
                        None => {
                            pl.insert(id.clone(), Placement { at, rank });
                        }
                        Some(was) if rank < was.rank => {
                            pl.insert(id.clone(), Placement { at, rank });
                        }
                        _ => {}
                    }
                }
            };

        for (at, s) in self.searches.iter().enumerate() {
            let first = s.ids[..s.offset].to_vec();
            offset.push(0);
            locate(at, &first, &offset, &mut place);
            latest.push(first);
        }

        let initial_viewable = self.viewable(&self.screened());
        if let Err(err) = self.table(ctx, &initial_viewable) {
            if err.is_call_budget() {
                self.degrade("loop-budget");
                return Ok(stop);
            }
            return Err(err);
        }

        let needs = self.needs.clone();
        let mut every: Vec<bool> = needs.iter().map(|n| n.all).collect();
        let mut state: Vec<String> = vec![NEED_OPEN.to_string(); needs.len()];
        let mut failed: Vec<NeedFailure> = vec![NeedFailure::default(); needs.len()];
        self.need_states = state.clone();

        let mut last: HashSet<String> = self.screened().into_iter().collect();

        for round in 1..=SIMPLE_ROUNDS {
            let mut steps = vec![STEP_NONE.to_string(); needs.len()];
            let mut pages: Vec<usize> = Vec::new();
            let mut lost: Vec<Need> = Vec::new();
            let reserve = self.source_reserve();
            let no_candidate_room = self.candidate_room(1, reserve) == 0;

            let mut add_page = |at: usize| {
                if !pages.contains(&at) {
                    pages.push(at);
                }
            };

            for (k, need) in needs.iter().enumerate() {
                if state[k] != NEED_OPEN {
                    continue;
                }
                let found = self.yes(k);
                if found.len() >= 2 {
                    every[k] = true;
                }
                if !found.is_empty() && !every[k] {
                    state[k] = NEED_MET.to_string();
                    steps[k] = NEED_MET.to_string();
                    continue;
                }
                if no_candidate_room {
                    continue;
                }
                if !found.is_empty() {
                    let mut along: Vec<usize> = Vec::new();
                    for id in &found {
                        if last.contains(id) {
                            if let Some(p) = place.get(id) {
                                if !along.contains(&p.at) {
                                    along.push(p.at);
                                }
                            }
                        }
                    }
                    along.retain(|&at| !self.searches[at].exhausted);
                    if along.is_empty() && self.source_flow_mode() {
                        for (at, s) in self.searches.iter().enumerate() {
                            if !s.exhausted {
                                along.push(at);
                            }
                        }
                    }
                    if along.is_empty() {
                        state[k] = NEED_DONE.to_string();
                        steps[k] = NEED_DONE.to_string();
                        continue;
                    }
                    for at in along {
                        add_page(at);
                    }
                    steps[k] = STEP_PAGE.to_string();
                    continue;
                }
                let lead_id = self.lead(k);
                let placed = place.get(&lead_id).copied();
                if failed[k].page && !failed[k].search {
                    lost.push(need.clone());
                    steps[k] = STEP_SEARCH.to_string();
                } else if let Some(p) = placed.filter(|p| !self.searches[p.at].exhausted && !failed[k].page)
                {
                    add_page(p.at);
                    steps[k] = STEP_PAGE.to_string();
                } else if !failed[k].search {
                    lost.push(need.clone());
                    steps[k] = STEP_SEARCH.to_string();
                } else {
                    state[k] = NEED_GIVEN_UP.to_string();
                    steps[k] = NEED_GIVEN_UP.to_string();
                }
            }

            self.need_states = state.clone();

            if pages.is_empty() && lost.is_empty() {
                stop = STOP_COVERED.to_string();
                if no_candidate_room && state.iter().any(|s| s == NEED_OPEN) {
                    stop = STOP_CANDIDATE_LIMIT.to_string();
                } else if state.iter().any(|s| s == NEED_GIVEN_UP) {
                    stop = STOP_GIVEN_UP.to_string();
                }
                break;
            }

            self.rounds = round;
            struct Mark {
                yes: HashSet<String>,
                lead: String,
            }
            let before: Vec<Mark> = (0..needs.len())
                .map(|k| Mark {
                    yes: self.yes(k).into_iter().collect(),
                    lead: self.lead(k),
                })
                .collect();

            let mut fresh: Vec<String> = Vec::new();
            let mut seen: HashSet<String> = HashSet::new();
            let mut add_fresh = |ids: &[String]| {
                for id in ids {
                    if seen.insert(id.clone()) {
                        fresh.push(id.clone());
                    }
                }
            };

            let mut traced: Vec<TracePage> = Vec::new();
            for &at in &pages {
                let paged = self.next_search_page(at);
                offset[at] += latest[at].len();
                locate(at, &paged, &offset, &mut place);
                add_fresh(&paged);
                if self.trace.is_some() {
                    traced.push(TracePage {
                        search: at,
                        ids: paged.clone(),
                    });
                }
                latest[at] = paged;
            }

            if !lost.is_empty() {
                let cues = self.rewrite(ctx, &lost)?;
                let first = self.searches.len();
                let found = self.run_cues(ctx, &cues)?;
                for (j, page) in found.into_iter().enumerate() {
                    offset.push(0);
                    locate(first + j, &page, &offset, &mut place);
                    add_fresh(&page);
                    latest.push(page);
                }
            }

            let reserve = self.source_reserve();
            self.admit(ctx, &fresh, reserve)?;
            if self.trace.is_some() {
                self.trace_round(round, &steps, traced, &fresh);
            }

            let unseen: Vec<String> = fresh
                .iter()
                .filter(|id| self.items.get(*id).is_some_and(|i| !i.has_screen))
                .cloned()
                .collect();
            if !unseen.is_empty() {
                if let Err(err) = self.scan(ctx, &unseen) {
                    if err.is_call_budget() {
                        self.degrade("loop-budget");
                        self.need_states = state;
                        return Ok(stop);
                    }
                    return Err(err);
                }
                let viewable_unseen = self.viewable(&unseen);
                if let Err(err) = self.table(ctx, &viewable_unseen) {
                    if err.is_call_budget() {
                        self.degrade("loop-budget");
                        self.need_states = state;
                        return Ok(stop);
                    }
                    return Err(err);
                }
            }

            last = unseen.into_iter().collect();
            for k in 0..needs.len() {
                if steps[k] != STEP_PAGE && steps[k] != STEP_SEARCH {
                    continue;
                }
                let lead_now = self.lead(k);
                let improved = self
                    .yes(k)
                    .iter()
                    .any(|id| !before[k].yes.contains(id))
                    || (lead_now != before[k].lead && last.contains(&lead_now));
                if improved {
                    failed[k] = NeedFailure::default();
                } else if steps[k] == STEP_PAGE {
                    failed[k].page = true;
                } else {
                    failed[k].search = true;
                }
            }
            self.need_states = state.clone();
        }
        Ok(stop)
    }
}
