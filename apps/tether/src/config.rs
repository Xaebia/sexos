// SPDX-License-Identifier: GPL-3.0-only
//! Pure `tether.cfg` parser and agent table, kept free of SexOS syscalls so it
//! can be unit-tested on the host.

#[cfg(test)]
extern crate alloc;

use alloc::string::String;
use tether_proto::frame::DEFAULT_PORT;
use tether_proto::rpc::CapabilityMode;

/// The agents the host bridge can run behind ACP (`tether/agent`): its own names, and
/// what the toolbar shows. Antigravity (Gemini), Claude and Codex all drive SexOS through
/// the bridge's MCP tools, gated by this app's capability tier and kill switch.
pub const AGENTS: [(&str, &str); 3] = [
    ("antigravity", "Antigravity"),
    ("claude", "Claude"),
    ("codex", "Codex"),
];

pub fn parse_config(text: &str) -> (String, u16, Option<String>, CapabilityMode, usize) {
    let mut host = String::new();
    let mut port = DEFAULT_PORT;
    let mut pin = None;
    let mut cap = CapabilityMode::Observe;
    let mut agent = 0usize;
    for line in text.lines() {
        let line = line.trim();
        if let Some(v) = line.strip_prefix("host=") {
            let v = v.trim();
            if !v.is_empty() {
                host = String::from(v);
            }
        } else if let Some(v) = line.strip_prefix("port=") {
            if let Ok(p) = v.trim().parse::<u16>() {
                if p > 0 {
                    port = p;
                }
            }
        } else if let Some(v) = line.strip_prefix("pin=") {
            let v = v.trim();
            if !v.is_empty() {
                pin = Some(String::from(v));
            }
        } else if let Some(v) = line.strip_prefix("capability=") {
            if let Ok(c) = v.trim().parse::<u8>() {
                if let Some(mode) = CapabilityMode::from_u8(c) {
                    cap = mode;
                }
            }
        } else if let Some(v) = line.strip_prefix("agent=") {
            let v = v.trim();
            if let Some(idx) = AGENTS.iter().position(|(k, _)| *k == v) {
                agent = idx;
            }
        }
    }
    (host, port, pin, cap, agent)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_full_config() {
        let cfg = "host=192.168.1.42\nport=9443\npin=123456\ncapability=2\nagent=claude\n";
        let (host, port, pin, cap, agent) = parse_config(cfg);
        assert_eq!(host, "192.168.1.42");
        assert_eq!(port, 9443);
        assert_eq!(pin.as_deref(), Some("123456"));
        assert_eq!(cap, CapabilityMode::FullControl);
        assert_eq!(agent, 1);
        assert_eq!(AGENTS[agent].0, "claude");
    }

    #[test]
    fn parse_missing_fields_uses_defaults() {
        let (host, port, pin, cap, agent) = parse_config("");
        assert_eq!(host, "");
        assert_eq!(port, DEFAULT_PORT);
        assert_eq!(pin, None);
        assert_eq!(cap, CapabilityMode::Observe);
        assert_eq!(agent, 0);

        let (host, port, pin, cap, agent) = parse_config("host=10.0.0.5\nport=0\npin=\ncapability=99\nagent=unknown\n");
        assert_eq!(host, "10.0.0.5");
        assert_eq!(port, DEFAULT_PORT);
        assert_eq!(pin, None);
        assert_eq!(cap, CapabilityMode::Observe);
        assert_eq!(agent, 0);
    }

    #[test]
    fn parse_capability_modes() {
        assert_eq!(parse_config("capability=0").3, CapabilityMode::Observe);
        assert_eq!(parse_config("capability=1").3, CapabilityMode::Dev);
        assert_eq!(parse_config("capability=2").3, CapabilityMode::FullControl);
    }

    #[test]
    fn parse_all_agents() {
        let (_, _, _, _, idx) = parse_config("agent=antigravity\n");
        assert_eq!(idx, 0);
        assert_eq!(AGENTS[idx], ("antigravity", "Antigravity"));

        let (_, _, _, _, idx) = parse_config("agent=claude\n");
        assert_eq!(idx, 1);
        assert_eq!(AGENTS[idx], ("claude", "Claude"));

        let (_, _, _, _, idx) = parse_config("agent=codex\n");
        assert_eq!(idx, 2);
        assert_eq!(AGENTS[idx], ("codex", "Codex"));
    }

    #[test]
    fn parse_trims_whitespace_and_crlf() {
        let cfg = "  host= 192.168.64.1 \r\n  port = 7777\r\nport= 8123 \r\n pin= 654321 \r\n capability= 2 \r\n agent= codex \r\n";
        let (host, port, pin, cap, agent) = parse_config(cfg);
        assert_eq!(host, "192.168.64.1");
        assert_eq!(port, 8123);
        assert_eq!(pin.as_deref(), Some("654321"));
        assert_eq!(cap, CapabilityMode::FullControl);
        assert_eq!(agent, 2);
    }
}
