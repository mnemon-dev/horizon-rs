use std::time::Duration;

/// Parses Go `time.ParseDuration` strings (e.g. "10m", "30s", "500ms", "1h30m", "250us").
pub fn parse_go_duration(raw: &str) -> Result<Duration, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(format!("invalid duration {raw:?}"));
    }
    if s == "0" || s == "+0" || s == "-0" {
        return Ok(Duration::ZERO);
    }
    if s.starts_with('-') {
        return Err(format!("negative duration {raw:?}"));
    }
    let s = s.strip_prefix('+').unwrap_or(s);
    let mut chars = s.char_indices().peekable();
    let mut total_nanos: f64 = 0.0;
    let mut parsed_any = false;

    while chars.peek().is_some() {
        let num_start = chars.peek().unwrap().0;
        let mut saw_digit = false;
        let mut saw_dot = false;
        let mut num_end = num_start;
        while let Some(&(idx, ch)) = chars.peek() {
            if ch.is_ascii_digit() {
                saw_digit = true;
                num_end = idx + ch.len_utf8();
                chars.next();
            } else if ch == '.' && !saw_dot {
                saw_dot = true;
                num_end = idx + 1;
                chars.next();
            } else {
                break;
            }
        }
        if !saw_digit {
            return Err(format!("invalid duration {raw:?}"));
        }
        let val: f64 = s[num_start..num_end]
            .parse()
            .map_err(|_| format!("invalid duration {raw:?}"))?;

        let unit_start = chars.peek().map(|&(i, _)| i).unwrap_or(s.len());
        let mut unit_end = unit_start;
        while let Some(&(idx, ch)) = chars.peek() {
            if !ch.is_ascii_digit() && ch != '.' {
                unit_end = idx + ch.len_utf8();
                chars.next();
            } else {
                break;
            }
        }
        let unit = &s[unit_start..unit_end];
        let mult_nanos: f64 = match unit {
            "ns" => 1.0,
            "us" | "µs" | "μs" => 1_000.0,
            "ms" => 1_000_000.0,
            "s" => 1_000_000_000.0,
            "m" => 60.0 * 1_000_000_000.0,
            "h" => 3600.0 * 1_000_000_000.0,
            _ => return Err(format!("unknown unit {unit:?} in duration {raw:?}")),
        };
        total_nanos += val * mult_nanos;
        parsed_any = true;
    }

    if !parsed_any || !total_nanos.is_finite() || total_nanos < 0.0 {
        return Err(format!("invalid duration {raw:?}"));
    }
    Ok(Duration::from_nanos(total_nanos.round() as u64))
}
