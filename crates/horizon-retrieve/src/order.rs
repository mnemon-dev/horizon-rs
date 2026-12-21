use crate::agent::{Agent, View};
use crate::simple::SimpleRun;
use crate::{CallContext, RetrieveError};
use chrono::{DateTime, FixedOffset, NaiveDate, TimeZone, Utc};
use horizon_store::{Evidence, StoreError};

pub(crate) const VIEW_ORDER_TIME: &str = "time";

fn record_time(date: &str) -> Option<DateTime<Utc>> {
    if date.is_empty() {
        return None;
    }
    if let Ok(dt) = DateTime::<FixedOffset>::parse_from_rfc3339(date) {
        return Some(dt.with_timezone(&Utc));
    }
    if let Ok(nd) = NaiveDate::parse_from_str(date, "%Y-%m-%d") {
        if let Some(ndt) = nd.and_hms_opt(0, 0, 0) {
            return Some(Utc.from_utc_datetime(&ndt));
        }
    }
    None
}

impl Agent {
    pub(crate) fn time_order(
        &self,
        revision: &str,
        records: &[Evidence],
    ) -> Result<Vec<Evidence>, StoreError> {
        let ids: Vec<String> = records.iter().map(|r| r.reference.id.clone()).collect();
        let written = self.store.sequence(revision, &ids)?;
        let position = |id: &str| -> i64 { written.get(id).copied().unwrap_or(i64::MAX) };
        let mut out = records.to_vec();
        out.sort_by(|x, y| {
            let tx = record_time(&x.date);
            let ty = record_time(&y.date);
            match (tx, ty) {
                (Some(_), None) => return std::cmp::Ordering::Less,
                (None, Some(_)) => return std::cmp::Ordering::Greater,
                (Some(ax), Some(ay)) if ax != ay => return ax.cmp(&ay),
                _ => {}
            }
            position(&x.reference.id)
                .cmp(&position(&y.reference.id))
                .then_with(|| x.reference.id.cmp(&y.reference.id))
        });
        Ok(out)
    }

    pub fn order_records(
        &self,
        revision: &str,
        records: &[Evidence],
    ) -> Result<Vec<Evidence>, StoreError> {
        if !self
            .config
            .view
            .as_ref()
            .is_some_and(|v| v.order == VIEW_ORDER_TIME)
        {
            return Ok(records.to_vec());
        }
        self.time_order(revision, records)
    }
}

impl SimpleRun {
    pub fn order_view(&self, ctx: &CallContext, mut v: View) -> Result<View, RetrieveError> {
        if !self
            .agent
            .config
            .view
            .as_ref()
            .is_some_and(|vc| vc.order == VIEW_ORDER_TIME)
        {
            return Ok(v);
        }
        let ranked: Vec<String> = v.records.iter().map(|r| r.reference.id.clone()).collect();
        match self.agent.time_order(&self.revision, &v.records) {
            Ok(ordered) => {
                v.records = ordered;
                v.rank_order = Some(ranked);
                Ok(v)
            }
            Err(_) => {
                if let Some(c_err) = ctx.err() {
                    return Err(RetrieveError::Llm(c_err));
                }
                self.degrade("order");
                v.stats.degraded = self.stats_now().degraded;
                Ok(v)
            }
        }
    }
}
