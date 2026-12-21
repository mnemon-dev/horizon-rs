use std::net::IpAddr;

pub const MIN_ADMIN_TOKEN_LENGTH: usize = 32;

pub struct TokenListenerSpec {
    pub listen_flag: &'static str,
    pub port: &'static str,
    pub token_env_flag: &'static str,
    pub token_label: &'static str,
}

pub const ADMIN_LISTENER_SPEC: TokenListenerSpec = TokenListenerSpec {
    listen_flag: "--admin-listen",
    port: "8091",
    token_env_flag: "--admin-token-env",
    token_label: "admin token",
};

pub fn listen_token(spec: &TokenListenerSpec, env_name: &str) -> Result<String, String> {
    if env_name.is_empty() {
        return Ok(String::new());
    }
    let token = std::env::var(env_name).unwrap_or_default();
    if token.is_empty() {
        return Err(format!(
            "{} names ${}, which is unset or empty: it must hold the {}, {} bytes at least",
            spec.token_env_flag, env_name, spec.token_label, MIN_ADMIN_TOKEN_LENGTH
        ));
    }
    if token.len() < MIN_ADMIN_TOKEN_LENGTH {
        return Err(format!(
            "{} names ${}, which holds fewer than {} bytes: the {} must hold {} bytes at least",
            spec.token_env_flag,
            env_name,
            MIN_ADMIN_TOKEN_LENGTH,
            spec.token_label,
            MIN_ADMIN_TOKEN_LENGTH
        ));
    }
    Ok(token)
}

pub fn check_listen(
    spec: &TokenListenerSpec,
    addr: &str,
    token_set: bool,
) -> Result<(), String> {
    if addr.is_empty() {
        return Ok(());
    }
    let Some(ip) = parse_admin_ip(addr) else {
        return Err(format!(
            "{} must be an IP address and a port, such as 127.0.0.1:{} or 10.0.0.5:{}; a host name is not accepted, not {:?}",
            spec.listen_flag, spec.port, spec.port, addr
        ));
    };
    if ip.is_loopback() {
        return Ok(());
    }
    let is_private = match ip {
        IpAddr::V4(v4) => v4.is_private(),
        IpAddr::V6(v6) => (v6.segments()[0] & 0xfe00) == 0xfc00,
    };
    if is_private && token_set {
        return Ok(());
    }
    if is_private {
        return Err(format!(
            "{} {:?} is a private address, which needs {}",
            spec.listen_flag, addr, spec.token_env_flag
        ));
    }
    Err(format!(
        "{} must be a loopback IP address, or a private one with {}; not {:?}",
        spec.listen_flag, spec.token_env_flag, addr
    ))
}

pub fn parse_admin_ip(addr: &str) -> Option<IpAddr> {
    let (host, port_str) = if let Some(rest) = addr.strip_prefix('[') {
        let (inside, tail) = rest.split_once("]:")?;
        (inside, tail)
    } else {
        let (h, p) = addr.rsplit_once(':')?;
        if h.contains(':') {
            return None;
        }
        (h, p)
    };
    if host.contains('%') {
        return None;
    }
    let _port: u16 = port_str.parse().ok()?;
    let ip: IpAddr = host.parse().ok()?;
    Some(match ip {
        IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
            Some(v4) => IpAddr::V4(v4),
            None => IpAddr::V6(v6),
        },
        other => other,
    })
}
