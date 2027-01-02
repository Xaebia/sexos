// SPDX-License-Identifier: GPL-3.0-only
//! Headscale / Leeloo Multipass Tailnet & `sexdns` AdBlock DNS Admin Model.
//!
//! Provides a unified `#![no_std]` + `alloc` control plane for:
//! - Headscale / Leeloo Multipass nodes (approve/revoke subnet routes, toggle
//!   exit node, generate 1-tap Wink / preauth join tokens, edit ACL rules)
//! - `sexdns` AdBlock telemetry, blocklists, and custom wildcard DNS rewrites
//!   (`*.zima.lan`, `*.narwallagram.com`).

extern crate alloc;

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

/// Tailnet peer managed by Headscale + Leeloo Multipass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TailnetNode {
    pub id: String,
    pub hostname: String,
    pub user: String,
    pub tailnet_ip: String,
    pub endpoint: String,
    pub os: String,
    pub online: bool,
    pub is_exit_node: bool,
    pub exit_node_approved: bool,
    pub advertised_routes: Vec<String>,
    pub approved_routes: Vec<String>,
    pub tags: Vec<String>,
    pub last_seen_ms: u64,
}

/// 1-tap Wink / Headscale preauth join token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JoinToken {
    pub id: String,
    pub token: String,
    pub wink_uri: String,
    pub user: String,
    pub reusable: bool,
    pub ephemeral: bool,
    pub preauthorized: bool,
    pub tags: Vec<String>,
    pub created_at_ms: u64,
    pub expires_at_ms: u64,
    pub used: bool,
}

/// Headscale ACL rule action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AclAction {
    Allow,
    Deny,
}

impl AclAction {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Allow => "allow",
            Self::Deny => "deny",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        let t = s.trim();
        if t.eq_ignore_ascii_case("allow") || t.eq_ignore_ascii_case("accept") {
            Some(Self::Allow)
        } else if t.eq_ignore_ascii_case("deny") || t.eq_ignore_ascii_case("drop") {
            Some(Self::Deny)
        } else {
            None
        }
    }
}

/// Tailnet ACL rule (`src -> dst`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AclRule {
    pub id: String,
    pub action: AclAction,
    pub src: Vec<String>,
    pub dst: Vec<String>,
    pub comment: String,
}

/// Live `sexdns` AdBlock & resolver counters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DnsStats {
    pub total_queries: u64,
    pub blocked_queries: u64,
    pub cached_queries: u64,
    pub avg_latency_us: u32,
    pub upstream_doh: Vec<String>,
    pub adblock_enabled: bool,
    pub dnssec_enabled: bool,
}

impl DnsStats {
    /// Fixed-point block rate in tenths of a percent (`214` = `21.4%`).
    pub fn block_rate_pct_x10(&self) -> u32 {
        if self.total_queries == 0 {
            return 0;
        }
        (((self.blocked_queries as u128) * 1000) / (self.total_queries as u128)).min(1000) as u32
    }
}

/// Managed `sexdns` AdBlock filter list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DnsBlocklist {
    pub id: String,
    pub name: String,
    pub source_url: String,
    pub entries: u64,
    pub enabled: bool,
    pub last_updated_ms: u64,
    pub hits: u64,
}

/// Custom `sexdns` rewrite rule (supports wildcard prefixes like `*.zima.lan`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DnsRewrite {
    pub id: String,
    pub pattern: String,
    pub target: String,
    pub record_type: String,
    pub enabled: bool,
    pub comment: String,
}

/// Unified Headscale / Leeloo Multipass & `sexdns` AdBlock admin state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NetworkAdminState {
    pub headscale_url: String,
    pub tailnet_domain: String,
    pub nodes: Vec<TailnetNode>,
    pub tokens: Vec<JoinToken>,
    pub acls: Vec<AclRule>,
    pub dns_stats: DnsStats,
    pub blocklists: Vec<DnsBlocklist>,
    pub rewrites: Vec<DnsRewrite>,
    next_token_seq: u64,
    next_acl_seq: u64,
    next_rewrite_seq: u64,
}

impl NetworkAdminState {
    /// Default fleet Tailnet + `sexdns` topology for `zima` and `narwal`.
    pub fn default_fleet(now_ms: u64) -> Self {
        let nodes = vec![
            TailnetNode {
                id: String::from("node-zima"),
                hostname: String::from("zima"),
                user: String::from("infra"),
                tailnet_ip: String::from("100.64.0.10"),
                endpoint: String::from("192.168.1.40:41641"),
                os: String::from("SexOS Server (NAS)"),
                online: true,
                is_exit_node: true,
                exit_node_approved: true,
                advertised_routes: vec![
                    String::from("192.168.1.0/24"),
                    String::from("10.42.0.0/16"),
                ],
                approved_routes: vec![String::from("192.168.1.0/24")],
                tags: vec![String::from("tag:nas"), String::from("tag:fleet")],
                last_seen_ms: now_ms,
            },
            TailnetNode {
                id: String::from("node-narwal"),
                hostname: String::from("narwal"),
                user: String::from("infra"),
                tailnet_ip: String::from("100.64.0.20"),
                endpoint: String::from("203.0.113.42:41641"),
                os: String::from("SexOS Server (VPS)"),
                online: true,
                is_exit_node: true,
                exit_node_approved: false,
                advertised_routes: vec![String::from("0.0.0.0/0"), String::from("::/0")],
                approved_routes: vec![],
                tags: vec![String::from("tag:edge"), String::from("tag:fleet")],
                last_seen_ms: now_ms,
            },
            TailnetNode {
                id: String::from("node-leeloo-laptop"),
                hostname: String::from("leeloo-workstation"),
                user: String::from("admin"),
                tailnet_ip: String::from("100.64.0.31"),
                endpoint: String::from("198.51.100.14:51820"),
                os: String::from("SexOS Desktop"),
                online: true,
                is_exit_node: false,
                exit_node_approved: false,
                advertised_routes: vec![],
                approved_routes: vec![],
                tags: vec![String::from("tag:admin")],
                last_seen_ms: now_ms,
            },
        ];

        let acls = vec![
            AclRule {
                id: String::from("acl-1"),
                action: AclAction::Allow,
                src: vec![String::from("tag:admin")],
                dst: vec![String::from("*:*")],
                comment: String::from("Admin workstations full fleet access"),
            },
            AclRule {
                id: String::from("acl-2"),
                action: AclAction::Allow,
                src: vec![String::from("tag:fleet")],
                dst: vec![
                    String::from("tag:fleet:564"),
                    String::from("tag:fleet:9090"),
                    String::from("tag:fleet:443"),
                ],
                comment: String::from("zima <-> narwal X9 (564), SEXFS2 replication (9090), HTTPS"),
            },
            AclRule {
                id: String::from("acl-3"),
                action: AclAction::Allow,
                src: vec![String::from("group:family")],
                dst: vec![
                    String::from("tag:nas:443"),
                    String::from("tag:edge:443"),
                ],
                comment: String::from("Family access to Media / Cloud / Photos over HTTPS"),
            },
        ];

        let dns_stats = DnsStats {
            total_queries: 184_920,
            blocked_queries: 41_238,
            cached_queries: 112_410,
            avg_latency_us: 420,
            upstream_doh: vec![
                String::from("https://1.1.1.1/dns-query"),
                String::from("https://9.9.9.9/dns-query"),
            ],
            adblock_enabled: true,
            dnssec_enabled: true,
        };

        let blocklists = vec![
            DnsBlocklist {
                id: String::from("bl-oisd-big"),
                name: String::from("OISD Big (Ads & Trackers)"),
                source_url: String::from("https://big.oisd.nl/domainswild"),
                entries: 412_800,
                enabled: true,
                last_updated_ms: now_ms,
                hits: 29_140,
            },
            DnsBlocklist {
                id: String::from("bl-hagezi-pro"),
                name: String::from("HaGeZi Multi PRO"),
                source_url: String::from("https://cdn.jsdelivr.net/gh/hagezi/dns-blocklists/domains/pro.txt"),
                entries: 248_190,
                enabled: true,
                last_updated_ms: now_ms,
                hits: 10_412,
            },
            DnsBlocklist {
                id: String::from("bl-threat-intel"),
                name: String::from("SexOS Threat Intel & Malware"),
                source_url: String::from("https://lists.sexos.internal/malware.txt"),
                entries: 64_500,
                enabled: true,
                last_updated_ms: now_ms,
                hits: 1_686,
            },
        ];

        let rewrites = vec![
            DnsRewrite {
                id: String::from("rw-1"),
                pattern: String::from("*.zima.lan"),
                target: String::from("100.64.0.10"),
                record_type: String::from("A"),
                enabled: true,
                comment: String::from("Route all zima LAN services to zima tailnet/LAN edge"),
            },
            DnsRewrite {
                id: String::from("rw-2"),
                pattern: String::from("*.narwallagram.com"),
                target: String::from("100.64.0.20"),
                record_type: String::from("A"),
                enabled: true,
                comment: String::from("Split-horizon tailnet resolution for narwal public edge"),
            },
            DnsRewrite {
                id: String::from("rw-3"),
                pattern: String::from("dash.zima.lan"),
                target: String::from("100.64.0.10"),
                record_type: String::from("A"),
                enabled: true,
                comment: String::from("sex-ops control plane dashboard"),
            },
        ];

        Self {
            headscale_url: String::from("https://leeloo.narwallagram.com"),
            tailnet_domain: String::from("tail.narwallagram.com"),
            nodes,
            tokens: Vec::new(),
            acls,
            dns_stats,
            blocklists,
            rewrites,
            next_token_seq: 1,
            next_acl_seq: 4,
            next_rewrite_seq: 4,
        }
    }

    /// Approve a subnet route advertised by a Headscale node.
    pub fn approve_subnet_route(&mut self, node_id: &str, cidr: &str) -> Result<&TailnetNode, String> {
        let node = self
            .nodes
            .iter_mut()
            .find(|n| n.id == node_id || n.hostname == node_id)
            .ok_or_else(|| format!("tailnet node '{}' not found", node_id))?;
        let trimmed = cidr.trim();
        if trimmed.is_empty() {
            return Err(String::from("cidr cannot be empty"));
        }
        if !node.advertised_routes.iter().any(|r| r == trimmed) {
            node.advertised_routes.push(trimmed.to_string());
        }
        if !node.approved_routes.iter().any(|r| r == trimmed) {
            node.approved_routes.push(trimmed.to_string());
        }
        Ok(node)
    }

    /// Revoke an approved subnet route from a Headscale node.
    pub fn revoke_subnet_route(&mut self, node_id: &str, cidr: &str) -> Result<&TailnetNode, String> {
        let node = self
            .nodes
            .iter_mut()
            .find(|n| n.id == node_id || n.hostname == node_id)
            .ok_or_else(|| format!("tailnet node '{}' not found", node_id))?;
        node.approved_routes.retain(|r| r != cidr.trim());
        Ok(node)
    }

    /// Toggle exit-node approval on a Headscale node.
    pub fn toggle_exit_node(
        &mut self,
        node_id: &str,
        approved: Option<bool>,
    ) -> Result<&TailnetNode, String> {
        let node = self
            .nodes
            .iter_mut()
            .find(|n| n.id == node_id || n.hostname == node_id)
            .ok_or_else(|| format!("tailnet node '{}' not found", node_id))?;
        let next = approved.unwrap_or(!node.exit_node_approved);
        node.is_exit_node = true;
        node.exit_node_approved = next;
        Ok(node)
    }

    /// Generate a deterministic 1-tap Wink / Headscale preauth join token.
    pub fn generate_join_token(
        &mut self,
        user: &str,
        reusable: bool,
        ephemeral: bool,
        tags: Vec<String>,
        ttl_secs: u64,
        now_ms: u64,
    ) -> JoinToken {
        let seq = self.next_token_seq;
        self.next_token_seq = self.next_token_seq.saturating_add(1);
        let hash = fnv1a_token(user, seq, now_ms);
        let token_str = format!("leeloo-preauth-{:016x}", hash);
        let id = format!("tok-{}", seq);
        let clean_user = if user.trim().is_empty() {
            "admin"
        } else {
            user.trim()
        };
        let wink_uri = format!(
            "wink://leeloo.narwallagram.com/join?user={}&key={}",
            clean_user, token_str
        );
        let tok = JoinToken {
            id,
            token: token_str,
            wink_uri,
            user: clean_user.to_string(),
            reusable,
            ephemeral,
            preauthorized: true,
            tags,
            created_at_ms: now_ms,
            expires_at_ms: now_ms.saturating_add(ttl_secs.saturating_mul(1000)),
            used: false,
        };
        self.tokens.push(tok.clone());
        tok
    }

    /// Add a new Headscale ACL rule.
    pub fn add_acl_rule(
        &mut self,
        action: AclAction,
        src: Vec<String>,
        dst: Vec<String>,
        comment: String,
    ) -> Result<AclRule, String> {
        if src.is_empty() || dst.is_empty() {
            return Err(String::from("ACL rule requires non-empty src and dst"));
        }
        let id = format!("acl-{}", self.next_acl_seq);
        self.next_acl_seq = self.next_acl_seq.saturating_add(1);
        let rule = AclRule {
            id,
            action,
            src,
            dst,
            comment,
        };
        self.acls.push(rule.clone());
        Ok(rule)
    }

    /// Delete a Headscale ACL rule by ID.
    pub fn remove_acl_rule(&mut self, id: &str) -> Result<(), String> {
        let before = self.acls.len();
        self.acls.retain(|r| r.id != id);
        if self.acls.len() == before {
            return Err(format!("ACL rule '{}' not found", id));
        }
        Ok(())
    }

    /// Toggle `sexdns` AdBlock master switch.
    pub fn toggle_adblock(&mut self, enabled: Option<bool>) -> bool {
        let next = enabled.unwrap_or(!self.dns_stats.adblock_enabled);
        self.dns_stats.adblock_enabled = next;
        next
    }

    /// Toggle an individual `sexdns` blocklist by ID.
    pub fn toggle_blocklist(&mut self, id: &str) -> Result<bool, String> {
        let bl = self
            .blocklists
            .iter_mut()
            .find(|b| b.id == id)
            .ok_or_else(|| format!("blocklist '{}' not found", id))?;
        bl.enabled = !bl.enabled;
        Ok(bl.enabled)
    }

    /// Add a custom `sexdns` rewrite rule (e.g., `*.zima.lan -> 100.64.0.10`).
    pub fn add_rewrite(
        &mut self,
        pattern: &str,
        target: &str,
        record_type: &str,
        comment: &str,
    ) -> Result<DnsRewrite, String> {
        let p = pattern.trim();
        let t = target.trim();
        if p.is_empty() || t.is_empty() {
            return Err(String::from("DNS rewrite requires pattern and target"));
        }
        let rtype = if record_type.trim().is_empty() {
            "A"
        } else {
            record_type.trim()
        };
        let id = format!("rw-{}", self.next_rewrite_seq);
        self.next_rewrite_seq = self.next_rewrite_seq.saturating_add(1);
        let rw = DnsRewrite {
            id,
            pattern: p.to_string(),
            target: t.to_string(),
            record_type: rtype.to_string(),
            enabled: true,
            comment: comment.to_string(),
        };
        self.rewrites.push(rw.clone());
        Ok(rw)
    }

    /// Remove a custom `sexdns` rewrite rule by ID.
    pub fn remove_rewrite(&mut self, id: &str) -> Result<(), String> {
        let before = self.rewrites.len();
        self.rewrites.retain(|r| r.id != id);
        if self.rewrites.len() == before {
            return Err(format!("DNS rewrite '{}' not found", id));
        }
        Ok(())
    }

    /// Match a hostname against enabled custom `sexdns` rewrites (exact match first, then `*.suffix`).
    pub fn match_rewrite(&self, hostname: &str) -> Option<&DnsRewrite> {
        let host = hostname.trim().trim_end_matches('.');
        if host.is_empty() {
            return None;
        }
        let host_bytes = host.as_bytes();
        let mut first_wildcard: Option<&DnsRewrite> = None;

        for r in &self.rewrites {
            if !r.enabled {
                continue;
            }
            if r.pattern.len() == host.len() && r.pattern.eq_ignore_ascii_case(host) {
                return Some(r);
            }
            if first_wildcard.is_none() {
                if let Some(suffix) = r.pattern.strip_prefix("*.") {
                    if !suffix.is_empty() {
                        let slen = suffix.len();
                        let matched = if host.len() == slen {
                            host.eq_ignore_ascii_case(suffix)
                        } else if host.len() > slen {
                            let dot_pos = host.len() - slen - 1;
                            host_bytes[dot_pos] == b'.'
                                && host[dot_pos + 1..].eq_ignore_ascii_case(suffix)
                        } else {
                            false
                        };
                        if matched {
                            first_wildcard = Some(r);
                        }
                    }
                }
            }
        }
        first_wildcard
    }
}

fn fnv1a_token(user: &str, seq: u64, now_ms: u64) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ seq.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ now_ms;
    for b in user.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}
