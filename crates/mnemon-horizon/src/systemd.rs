use std::time::Duration;

pub const SD_NOTIFY_READY: &str = "READY=1";
pub const SD_NOTIFY_STOPPING: &str = "STOPPING=1";
pub const SD_NOTIFY_WATCHDOG: &str = "WATCHDOG=1";
pub const MIN_WATCHDOG_INTERVAL: Duration = Duration::from_secs(2);

pub fn sd_watchdog_enabled() -> Result<Option<Duration>, String> {
    let Ok(usec_str) = std::env::var("WATCHDOG_USEC") else {
        return Ok(None);
    };
    if usec_str.trim().is_empty() {
        return Ok(None);
    }
    if let Ok(w_pid) = std::env::var("WATCHDOG_PID") {
        let trimmed = w_pid.trim();
        if !trimmed.is_empty() {
            let pid: u32 = trimmed
                .parse()
                .map_err(|_| format!("invalid WATCHDOG_PID {trimmed:?}"))?;
            if pid != std::process::id() {
                return Ok(None);
            }
        }
    }
    let usec: u64 = usec_str
        .trim()
        .parse()
        .map_err(|_| format!("invalid WATCHDOG_USEC {usec_str:?}"))?;
    if usec == 0 {
        return Ok(None);
    }
    Ok(Some(Duration::from_micros(usec)))
}

#[cfg(unix)]
pub fn sd_notify(state: &str) -> Result<(), String> {
    use std::os::unix::net::UnixDatagram;

    let Ok(mut socket_path) = std::env::var("NOTIFY_SOCKET") else {
        return Ok(());
    };
    if socket_path.trim().is_empty() {
        return Ok(());
    }
    if socket_path.starts_with('@') {
        socket_path.replace_range(0..1, "\0");
    }
    let sock = UnixDatagram::unbound().map_err(|e| e.to_string())?;
    sock.send_to(state.as_bytes(), socket_path)
        .map(|_| ())
        .map_err(|e| e.to_string())
}

#[cfg(not(unix))]
pub fn sd_notify(_state: &str) -> Result<(), String> {
    Ok(())
}
