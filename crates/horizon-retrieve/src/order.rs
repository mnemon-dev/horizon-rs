use crate::agent::{Agent, View};
use crate::simple::SimpleRun;
use crate::{CallContext, RetrieveError};
use chrono::{DateTime, NaiveDate, TimeDelta, TimeZone, Utc};
use horizon_store::{Evidence, StoreError};

pub(crate) const VIEW_ORDER_TIME: &str = "time";

fn parse_ascii_2(b: &[u8]) -> Option<u32> {
    if b.len() == 2 && b[0].is_ascii_digit() && b[1].is_ascii_digit() {
        Some(((b[0] - b'0') as u32) * 10 + ((b[1] - b'0') as u32))
    } else {
        None
    }
}

fn parse_strict_go_date_prefix(b: &[u8]) -> Option<NaiveDate> {
    if b.len() < 10 || b[4] != b'-' || b[7] != b'-' || !b[..4].iter().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let year: i32 = ((b[0] - b'0') as i32) * 1000
        + ((b[1] - b'0') as i32) * 100
        + ((b[2] - b'0') as i32) * 10
        + ((b[3] - b'0') as i32);
    let month = parse_ascii_2(&b[5..7])?;
    let day = parse_ascii_2(&b[8..10])?;
    NaiveDate::from_ymd_opt(year, month, day)
}

/// Exact Go 1.24 `time.Parse(time.RFC3339Nano, date)` (`"2006-01-02T15:04:05.999999999Z07:00"`):
/// - `2006-01-02`: 4-digit year, 2-digit month, 2-digit day
/// - `'T'`: uppercase `'T'`
/// - `15`: 1 or 2 ASCII digits (`0..=23`)
/// - `:04:05`: strictly 2 ASCII digits each (`00..=59`)
/// - optional `.` or `,` followed by `>= 1` ASCII digits (truncated after first 9 digits)
/// - `'Z'` or `('+' | '-')` + 2-digit hour (`00..=24`) + `':'` + 2-digit minute (`00..=99`)
fn parse_go_rfc3339_nano(b: &[u8]) -> Option<DateTime<Utc>> {
    let nd = parse_strict_go_date_prefix(b)?;
    if b.len() < 19 || b[10] != b'T' {
        return None;
    }
    let mut pos = 11usize;
    if pos >= b.len() || !b[pos].is_ascii_digit() {
        return None;
    }
    let mut hh = (b[pos] - b'0') as u32;
    pos += 1;
    if pos < b.len() && b[pos].is_ascii_digit() {
        hh = hh * 10 + (b[pos] - b'0') as u32;
        pos += 1;
    }
    if hh >= 24 {
        return None;
    }
    if pos + 6 > b.len() || b[pos] != b':' || b[pos + 3] != b':' {
        return None;
    }
    let mm = parse_ascii_2(&b[pos + 1..pos + 3])?;
    let ss = parse_ascii_2(&b[pos + 4..pos + 6])?;
    if mm >= 60 || ss >= 60 {
        return None;
    }
    pos += 6;

    let mut nanos = 0u32;
    if pos < b.len() && matches!(b[pos], b'.' | b',') {
        pos += 1;
        let frac_start = pos;
        while pos < b.len() && b[pos].is_ascii_digit() {
            pos += 1;
        }
        let frac_len = pos - frac_start;
        if frac_len == 0 {
            return None;
        }
        let take = frac_len.min(9);
        let mut val = 0u32;
        for &d in &b[frac_start..frac_start + take] {
            val = val * 10 + (d - b'0') as u32;
        }
        nanos = val * 10u32.pow((9 - take) as u32);
    }

    let ndt = nd.and_hms_nano_opt(hh, mm, ss, nanos)?;
    let tz = &b[pos..];
    if tz == b"Z" {
        return Some(Utc.from_utc_datetime(&ndt));
    }
    if tz.len() != 6 || !matches!(tz[0], b'+' | b'-') || tz[3] != b':' {
        return None;
    }
    let zh = parse_ascii_2(&tz[1..3])? as i64;
    let zm = parse_ascii_2(&tz[4..6])? as i64;
    if zh > 24 {
        return None;
    }
    let sign = if tz[0] == b'+' { 1i64 } else { -1i64 };
    let offset_secs = sign * (zh * 3600 + zm * 60);
    let utc_naive = ndt.checked_sub_signed(TimeDelta::seconds(offset_secs))?;
    Some(Utc.from_utc_datetime(&utc_naive))
}

pub(crate) fn record_time(date: &str) -> Option<DateTime<Utc>> {
    if date.is_empty() {
        return None;
    }
    let b = date.as_bytes();
    if let Some(dt) = parse_go_rfc3339_nano(b) {
        return Some(dt);
    }
    if b.len() == 10 {
        if let Some(nd) = parse_strict_go_date_prefix(b) {
            if let Some(ndt) = nd.and_hms_opt(0, 0, 0) {
                return Some(Utc.from_utc_datetime(&ndt));
            }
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
        let mut keyed: Vec<(Option<DateTime<Utc>>, i64, usize)> = records
            .iter()
            .enumerate()
            .map(|(idx, r)| {
                let t = record_time(&r.date);
                let pos = written.get(&r.reference.id).copied().unwrap_or(i64::MAX);
                (t, pos, idx)
            })
            .collect();
        keyed.sort_by(|a, b| {
            match (a.0, b.0) {
                (Some(_), None) => return std::cmp::Ordering::Less,
                (None, Some(_)) => return std::cmp::Ordering::Greater,
                (Some(ax), Some(ay)) if ax != ay => return ax.cmp(&ay),
                _ => {}
            }
            a.1.cmp(&b.1)
                .then_with(|| records[a.2].reference.id.cmp(&records[b.2].reference.id))
        });
        Ok(keyed
            .into_iter()
            .map(|(_, _, idx)| records[idx].clone())
            .collect())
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
