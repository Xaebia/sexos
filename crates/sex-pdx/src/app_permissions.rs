// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Dynamic Per-App Launch Permissions (`/system/app-permissions.cfg`).
//!
//! Shared `#![no_std]`, zero-heap contract used by:
//! - `servers/sexfiles`: reads `/system/app-permissions.cfg` live on program load and
//!   encodes any user network override into the `program_store` load reply.
//! - `servers/silk-shell` (`spotlight_glue`, `voyeur`, `shell/programs`): uses built-in
//!   defaults (`default_network`) and applies live overrides from `sexfiles` immediately
//!   on every Spotlight launch without rebuilding or rebooting.
//! - `apps/settings` (`tatami`): renders one-click per-app `+net` toggles and persists
//!   overrides atomically to `/system/app-permissions.cfg`.
//! - `apps/spindle`: optional `rights <app> [+net|-net|reset]` CLI helper.
//!
//! File format (`/system/app-permissions.cfg`):
//! ```text
//! # SexOS per-app launch permissions (managed by Settings & Spotlight)
//! # Format: <app> net=<0|1> [pkg=<0|1>]
//! streamtube net=1
//! quil net=1
//! kaleidoscope net=0
//! ```
//! Comments (`#`), blank lines, unknown keys, and malformed lines are safely skipped
//! so hand-edited or partially written files never break launching.

/// Canonical SexFS path where user per-app permission overrides are persisted.
pub const CONFIG_PATH: &[u8] = b"/system/app-permissions.cfg";
/// `@`-prefixed path used by Settings (`tatami`) via `sex_app::files::{read, write}`.
pub const CONFIG_PATH_AT: &[u8] = b"@/system/app-permissions.cfg";

/// Maximum length of a program binary name (matches `program_store::NAME_BYTES`).
pub const MAX_NAME_LEN: usize = 16;
/// Maximum number of per-app override rows kept in memory.
pub const MAX_OVERRIDES: usize = 64;
/// Maximum serialized byte size of `/system/app-permissions.cfg`.
pub const MAX_CONFIG_BYTES: usize = 4096;

/// Curated apps shown in Settings' Spotlight App Permissions card (binary name, display title).
/// Any additional custom apps already present in `/system/app-permissions.cfg` are also shown.
pub const MANAGED_APPS: &[(&str, &str)] = &[
    ("streamtube", "StreamTube"),
    ("kaleidoscope", "Kaleidoscope"),
    ("brootlite", "BrootLite"),
    ("qupid", "Qupid"),
    ("spindle", "Spindle"),
    ("tailor", "Tailor"),
    ("tether", "Tether"),
    ("flirt", "Flirt"),
    ("gossip", "Gossip"),
    ("sexshop", "SexShop"),
    ("cabaret", "Cabaret"),
    ("valentine", "Valentine"),
    ("vegavis", "Vegavis"),
    ("swingers", "Swingers"),
    ("sexport", "SexPort"),
    ("moan-studio", "Moan Studio"),
    ("quil", "Quil"),
    ("loom", "Loom"),
    ("mesh", "Mesh"),
    ("tatami", "Settings"),
];

/// Normalizes an app name to lowercase ASCII into `out`, returning the slice length.
/// Returns `None` if empty, longer than `MAX_NAME_LEN`, or containing non-graphic ASCII.
fn normalize_name<'a>(raw: &str, out: &'a mut [u8; MAX_NAME_LEN]) -> Option<&'a str> {
    let trimmed = raw.trim();
    let bytes = trimmed.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_NAME_LEN {
        return None;
    }
    if !bytes.iter().all(|b| b.is_ascii_graphic()) {
        return None;
    }
    for (i, &b) in bytes.iter().enumerate() {
        out[i] = b.to_ascii_lowercase();
    }
    core::str::from_utf8(&out[..bytes.len()]).ok()
}

/// Canonical lowercase program name after Spotlight alias resolution.
fn canonical_name<'a>(raw: &str, out: &'a mut [u8; MAX_NAME_LEN]) -> Option<&'a str> {
    let resolved = crate::spotlight::resolve_program_alias(raw.trim());
    normalize_name(resolved, out)
}

/// Built-in default network (`+net`) permission for a SexOS program launched from Spotlight.
pub fn default_network(name: &str) -> bool {
    let mut buf = [0u8; MAX_NAME_LEN];
    let Some(canon) = canonical_name(name, &mut buf) else {
        return false;
    };
    matches!(
        canon,
        "streamtube"
            | "kaleidoscope"
            | "vegavis"
            | "sexport"
            | "valentine"
            | "tailor"
            | "tether"
            | "flirt"
            | "gossip"
            | "sexshop"
            | "brootlite"
            | "qupid"
            | "swingers"
            | "tatami"
            | "cabaret"
            | "rendezvous"
            | "hookup"
            | "lurk"
            | "needle"
            | "moan-studio"
            | "spindle"
            | "ssh"
            | "steamy"
            | "web"
            | "stdnet"
            | "stdnet-async"
    )
}

/// Built-in default package-management (`+pkg`) permission for a SexOS program.
pub fn default_pkg(name: &str) -> bool {
    let mut buf = [0u8; MAX_NAME_LEN];
    let Some(canon) = canonical_name(name, &mut buf) else {
        return false;
    };
    matches!(canon, "sexshop")
}

/// Built-in default camera (`+cam`) permission for a SexOS program.
pub fn default_cam(name: &str) -> bool {
    let mut buf = [0u8; MAX_NAME_LEN];
    let Some(canon) = canonical_name(name, &mut buf) else {
        return false;
    };
    matches!(canon, "kaleidoscope" | "web" | "cabaret")
}

/// Built-in default microphone (`+mic`) permission for a SexOS program.
pub fn default_mic(name: &str) -> bool {
    let mut buf = [0u8; MAX_NAME_LEN];
    let Some(canon) = canonical_name(name, &mut buf) else {
        return false;
    };
    matches!(canon, "kaleidoscope" | "web" | "cabaret")
}

/// One per-app permission override row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub name: [u8; MAX_NAME_LEN],
    pub name_len: u8,
    pub net: Option<bool>,
    pub pkg: Option<bool>,
    pub cam: Option<bool>,
    pub mic: Option<bool>,
}

impl Entry {
    pub const EMPTY: Self = Self {
        name: [0; MAX_NAME_LEN],
        name_len: 0,
        net: None,
        pkg: None,
        cam: None,
        mic: None,
    };

    pub fn name_bytes(&self) -> &[u8] {
        &self.name[..self.name_len as usize]
    }

    pub fn name_str(&self) -> &str {
        core::str::from_utf8(self.name_bytes()).unwrap_or("")
    }

    fn is_empty_override(&self) -> bool {
        self.net.is_none() && self.pkg.is_none() && self.cam.is_none() && self.mic.is_none()
    }
}

/// Fixed-capacity table of user per-app permission overrides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PermissionTable {
    entries: [Entry; MAX_OVERRIDES],
    len: usize,
}

impl Default for PermissionTable {
    fn default() -> Self {
        Self::new()
    }
}

fn parse_bool_val(v: &[u8]) -> Option<bool> {
    match v {
        b"1" | b"true" | b"yes" | b"on" => Some(true),
        b"0" | b"false" | b"no" | b"off" => Some(false),
        _ => None,
    }
}

fn trim_ascii(mut s: &[u8]) -> &[u8] {
    while let Some(&b) = s.first() {
        if b == b' ' || b == b'\t' || b == b'\r' {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&b) = s.last() {
        if b == b' ' || b == b'\t' || b == b'\r' {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

impl PermissionTable {
    pub const fn new() -> Self {
        Self {
            entries: [Entry::EMPTY; MAX_OVERRIDES],
            len: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn entries(&self) -> &[Entry] {
        &self.entries[..self.len]
    }

    /// Parses `/system/app-permissions.cfg`. Malformed lines, comments, and unknown keys
    /// are safely skipped.
    pub fn parse(bytes: &[u8]) -> Self {
        let mut table = Self::new();
        for raw_line in bytes.split(|&b| b == b'\n') {
            let line = match raw_line.iter().position(|&b| b == b'#') {
                Some(i) => &raw_line[..i],
                None => raw_line,
            };
            let line = trim_ascii(line);
            if line.is_empty() {
                continue;
            }
            let mut tokens = line
                .split(|&b| b == b' ' || b == b'\t')
                .filter(|t| !t.is_empty());
            let Some(name_tok) = tokens.next() else {
                continue;
            };
            let Ok(name_str) = core::str::from_utf8(name_tok) else {
                continue;
            };
            let mut norm_buf = [0u8; MAX_NAME_LEN];
            let Some(norm_name) = normalize_name(name_str, &mut norm_buf) else {
                continue;
            };
            let mut net: Option<bool> = None;
            let mut pkg: Option<bool> = None;
            let mut cam: Option<bool> = None;
            let mut mic: Option<bool> = None;
            for tok in tokens {
                let Some(eq) = tok.iter().position(|&b| b == b'=') else {
                    continue;
                };
                let k = &tok[..eq];
                let v = &tok[eq + 1..];
                if k == b"net" {
                    if let Some(b) = parse_bool_val(v) {
                        net = Some(b);
                    }
                } else if k == b"pkg" {
                    if let Some(b) = parse_bool_val(v) {
                        pkg = Some(b);
                    }
                } else if k == b"cam" {
                    if let Some(b) = parse_bool_val(v) {
                        cam = Some(b);
                    }
                } else if k == b"mic" {
                    if let Some(b) = parse_bool_val(v) {
                        mic = Some(b);
                    }
                }
            }
            if let Some(v) = net {
                let _ = table.set_net(norm_name, v);
            }
            if let Some(v) = pkg {
                let _ = table.set_pkg(norm_name, v);
            }
            if let Some(v) = cam {
                let _ = table.set_cam(norm_name, v);
            }
            if let Some(v) = mic {
                let _ = table.set_mic(norm_name, v);
            }
        }
        table
    }

    /// Serializes the override table into `out`. Returns the number of bytes written.
    pub fn serialize(&self, out: &mut [u8]) -> usize {
        let mut at = 0usize;
        let mut put = |s: &[u8]| {
            let take = s.len().min(out.len().saturating_sub(at));
            out[at..at + take].copy_from_slice(&s[..take]);
            at += take;
        };
        put(b"# SexOS per-app launch permissions (managed by Settings & Spotlight)\n");
        put(b"# Format: <app> net=<0|1> [pkg=<0|1>] [cam=<0|1>] [mic=<0|1>]\n");
        for e in &self.entries[..self.len] {
            if e.is_empty_override() {
                continue;
            }
            put(e.name_bytes());
            if let Some(net) = e.net {
                put(if net { b" net=1" } else { b" net=0" });
            }
            if let Some(pkg) = e.pkg {
                put(if pkg { b" pkg=1" } else { b" pkg=0" });
            }
            if let Some(cam) = e.cam {
                put(if cam { b" cam=1" } else { b" cam=0" });
            }
            if let Some(mic) = e.mic {
                put(if mic { b" mic=1" } else { b" mic=0" });
            }
            put(b"\n");
        }
        at
    }

    fn find_index(&self, name: &str) -> Option<usize> {
        let mut buf = [0u8; MAX_NAME_LEN];
        let canon = canonical_name(name, &mut buf)?;
        let raw_norm = {
            let mut rbuf = [0u8; MAX_NAME_LEN];
            normalize_name(name, &mut rbuf).map(|s| {
                let mut arr = [0u8; MAX_NAME_LEN];
                let n = s.len();
                arr[..n].copy_from_slice(s.as_bytes());
                (arr, n)
            })
        };
        // Prefer exact normalized match first, then alias-resolved canonical match.
        if let Some((arr, n)) = raw_norm {
            if let Some(idx) = self.entries[..self.len]
                .iter()
                .position(|e| e.name_bytes() == &arr[..n])
            {
                return Some(idx);
            }
        }
        self.entries[..self.len]
            .iter()
            .position(|e| e.name_bytes() == canon.as_bytes())
    }

    /// Returns the explicit override entry for `name`, if any.
    pub fn override_of(&self, name: &str) -> Option<Entry> {
        self.find_index(name).map(|i| self.entries[i])
    }

    /// Live effective `+net` permission for `name`: user override if set, else built-in default.
    pub fn effective_network(&self, name: &str) -> bool {
        if let Some(net) = self.override_of(name).and_then(|e| e.net) {
            return net;
        }
        default_network(name)
    }

    /// Live effective `+pkg` permission for `name`: user override if set, else built-in default.
    pub fn effective_pkg(&self, name: &str) -> bool {
        if let Some(pkg) = self.override_of(name).and_then(|e| e.pkg) {
            return pkg;
        }
        default_pkg(name)
    }

    /// Live effective `+cam` permission for `name`: user override if set, else built-in default.
    pub fn effective_cam(&self, name: &str) -> bool {
        if let Some(cam) = self.override_of(name).and_then(|e| e.cam) {
            return cam;
        }
        default_cam(name)
    }

    /// Live effective `+mic` permission for `name`: user override if set, else built-in default.
    pub fn effective_mic(&self, name: &str) -> bool {
        if let Some(mic) = self.override_of(name).and_then(|e| e.mic) {
            return mic;
        }
        default_mic(name)
    }

    fn ensure_slot(&mut self, name: &str) -> Option<usize> {
        let mut buf = [0u8; MAX_NAME_LEN];
        let norm = normalize_name(name, &mut buf)?;
        if let Some(idx) = self.entries[..self.len]
            .iter()
            .position(|e| e.name_bytes() == norm.as_bytes())
        {
            return Some(idx);
        }
        if self.len >= MAX_OVERRIDES {
            return None;
        }
        let idx = self.len;
        let mut entry = Entry::EMPTY;
        entry.name[..norm.len()].copy_from_slice(norm.as_bytes());
        entry.name_len = norm.len() as u8;
        self.entries[idx] = entry;
        self.len += 1;
        Some(idx)
    }

    fn prune_if_empty(&mut self, idx: usize) {
        if idx < self.len && self.entries[idx].is_empty_override() {
            for i in idx + 1..self.len {
                self.entries[i - 1] = self.entries[i];
            }
            self.len -= 1;
            self.entries[self.len] = Entry::EMPTY;
        }
    }

    /// Sets or updates the user's `+net` override for `name`.
    pub fn set_net(&mut self, name: &str, allow: bool) -> bool {
        let Some(idx) = self.ensure_slot(name) else {
            return false;
        };
        self.entries[idx].net = Some(allow);
        true
    }

    /// Clears the user's `+net` override for `name`, reverting to `default_network(name)`.
    pub fn clear_net(&mut self, name: &str) -> bool {
        let Some(idx) = self.find_index(name) else {
            return false;
        };
        let had = self.entries[idx].net.take().is_some();
        self.prune_if_empty(idx);
        had
    }

    /// Sets or updates the user's `+pkg` override for `name`.
    pub fn set_pkg(&mut self, name: &str, allow: bool) -> bool {
        let Some(idx) = self.ensure_slot(name) else {
            return false;
        };
        self.entries[idx].pkg = Some(allow);
        true
    }

    /// Clears the user's `+pkg` override for `name`, reverting to `default_pkg(name)`.
    pub fn clear_pkg(&mut self, name: &str) -> bool {
        let Some(idx) = self.find_index(name) else {
            return false;
        };
        let had = self.entries[idx].pkg.take().is_some();
        self.prune_if_empty(idx);
        had
    }

    /// Sets or updates the user's `+cam` override for `name`.
    pub fn set_cam(&mut self, name: &str, allow: bool) -> bool {
        let Some(idx) = self.ensure_slot(name) else {
            return false;
        };
        self.entries[idx].cam = Some(allow);
        true
    }

    /// Clears the user's `+cam` override for `name`, reverting to `default_cam(name)`.
    pub fn clear_cam(&mut self, name: &str) -> bool {
        let Some(idx) = self.find_index(name) else {
            return false;
        };
        let had = self.entries[idx].cam.take().is_some();
        self.prune_if_empty(idx);
        had
    }

    /// Sets or updates the user's `+mic` override for `name`.
    pub fn set_mic(&mut self, name: &str, allow: bool) -> bool {
        let Some(idx) = self.ensure_slot(name) else {
            return false;
        };
        self.entries[idx].mic = Some(allow);
        true
    }

    /// Clears the user's `+mic` override for `name`, reverting to `default_mic(name)`.
    pub fn clear_mic(&mut self, name: &str) -> bool {
        let Some(idx) = self.find_index(name) else {
            return false;
        };
        let had = self.entries[idx].mic.take().is_some();
        self.prune_if_empty(idx);
        had
    }

    /// Ensures Spindle and Tether never remain blocked on upgraded machines (Rule 2).
    pub fn ensure_recovery_allows(&mut self) {
        for prog in ["spindle", "tether"] {
            if self.override_of(prog).and_then(|e| e.net) == Some(false) {
                let _ = self.clear_net(prog);
            }
        }
    }
}

/// Files -> Network (`keychain::NET_OP`) policy push sub-verbs (sent only by `FILES_PD = 11`).
pub const NET_POLICY_BIND: u8 = 10;
pub const NET_FIREWALL_BEGIN: u8 = 11;
pub const NET_FIREWALL_PUT: u8 = 12;
pub const NET_FIREWALL_COMMIT: u8 = 13;
pub const FIREWALL_MAX_BYTES: usize = 8192;

pub const FILES_PD: u32 = 11;

/// Pure caller authorization check for `sexnet` policy/firewall updates (Rule 3).
pub const fn is_policy_pusher(caller_pd: u32) -> bool {
    caller_pd == FILES_PD
}

/// Pure caller authorization check for mutating `/system/choke/*`, `/system/collar/*`,
/// and `/system/app-permissions.cfg` via Files (Rule 3).
pub fn is_security_file_writer(program: &[u8]) -> bool {
    program == b"settings" || program == b"tatami"
}

/// Strips `/data/` or `/bin/` from a bound program root so both store and `/bin/*`
/// programs bind cleanly into `sexnet` policy enforcement.
pub fn program_name_from_root(root: &[u8]) -> Option<&[u8]> {
    root.strip_prefix(b"/data/").or_else(|| root.strip_prefix(b"/bin/"))
}

/// Packs `(target_pd, net_permitted, program_name)` into `(a0, a1, a2)` for `NET_POLICY_BIND`.
pub fn encode_policy_bind(target_pd: u32, net_permitted: bool, program: &[u8]) -> (u64, u64, u64) {
    let mut name = [0u8; MAX_NAME_LEN];
    let n = program.len().min(MAX_NAME_LEN);
    name[..n].copy_from_slice(&program[..n]);
    let a0 = (NET_POLICY_BIND as u64)
        | ((target_pd as u64) << 8)
        | ((net_permitted as u64) << 40)
        | ((n as u64) << 48);
    let a1 = u64::from_le_bytes(name[0..8].try_into().unwrap());
    let a2 = u64::from_le_bytes(name[8..16].try_into().unwrap());
    (a0, a1, a2)
}

/// Decodes `(target_pd, net_permitted, name_buf, name_len)` from `NET_POLICY_BIND`.
pub fn decode_policy_bind(a0: u64, a1: u64, a2: u64) -> Option<(u32, bool, [u8; MAX_NAME_LEN], usize)> {
    if (a0 as u8) != NET_POLICY_BIND {
        return None;
    }
    let target_pd = ((a0 >> 8) & 0xFFFF_FFFF) as u32;
    let net_permitted = ((a0 >> 40) & 1) != 0;
    let len = ((a0 >> 48) & 0xFF) as usize;
    if target_pd == 0 || len > MAX_NAME_LEN {
        return None;
    }
    let mut name = [0u8; MAX_NAME_LEN];
    name[0..8].copy_from_slice(&a1.to_le_bytes());
    name[8..16].copy_from_slice(&a2.to_le_bytes());
    Some((target_pd, net_permitted, name, len))
}

/// Shell -> Files PDX opcode for querying and persisting per-app `+net`/`+cam`/`+mic` overrides.
///
/// Request: `arg0`, `arg1` = 16-byte packed program name (`program_store::pack_name`),
/// `arg2` = one of `VERB_*`.
pub const OP: u64 = 0x307;

/// Top reply-tag byte (`word >> 56`) distinguishing `app_permissions::OP` replies
/// from other `FILES_PD` responses.
pub const REPLY_TAG: u64 = 0xA9;

pub const VERB_GET: u64 = 0;
pub const VERB_SET_NET_OFF: u64 = 1;
pub const VERB_SET_NET_ON: u64 = 2;
pub const VERB_RESET: u64 = 3;
pub const VERB_TOGGLE_NET: u64 = 4;
pub const VERB_SET_CAM_OFF: u64 = 5;
pub const VERB_SET_CAM_ON: u64 = 6;
pub const VERB_SET_MIC_OFF: u64 = 7;
pub const VERB_SET_MIC_ON: u64 = 8;

/// Decoded reply from `sexfiles` for `app_permissions::OP`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PermissionReply {
    pub ok: bool,
    pub effective_net: bool,
    pub overridden: bool,
    pub default_net: bool,
    pub effective_cam: bool,
    pub effective_mic: bool,
}

/// Encodes a `PermissionReply` into a single 64-bit PDX reply word.
pub const fn encode_reply_full(
    ok: bool,
    effective_net: bool,
    overridden: bool,
    default_net: bool,
    effective_cam: bool,
    effective_mic: bool,
) -> u64 {
    (REPLY_TAG << 56)
        | (ok as u64)
        | ((effective_net as u64) << 1)
        | ((overridden as u64) << 2)
        | ((default_net as u64) << 3)
        | ((effective_cam as u64) << 4)
        | ((effective_mic as u64) << 5)
}

/// Backwards-compatible 4-flag encoder (`effective_cam = false`, `effective_mic = false`).
pub const fn encode_reply(
    ok: bool,
    effective_net: bool,
    overridden: bool,
    default_net: bool,
) -> u64 {
    encode_reply_full(ok, effective_net, overridden, default_net, false, false)
}

/// Decodes a 64-bit PDX reply word if it carries [`REPLY_TAG`].
pub const fn decode_reply(word: u64) -> Option<PermissionReply> {
    if (word >> 56) != REPLY_TAG || ((word >> 6) & 0x0003_FFFF_FFFF_FFFF) != 0 {
        return None;
    }
    Some(PermissionReply {
        ok: (word & 1) != 0,
        effective_net: ((word >> 1) & 1) != 0,
        overridden: ((word >> 2) & 1) != 0,
        default_net: ((word >> 3) & 1) != 0,
        effective_cam: ((word >> 4) & 1) != 0,
        effective_mic: ((word >> 5) & 1) != 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streamtube_gets_network_by_default() {
        assert!(default_network("streamtube"));
        assert!(default_network("StreamTube"));
        assert!(default_network("  streamtube "));
        let empty = PermissionTable::new();
        assert!(empty.effective_network("streamtube"));
        assert!(empty.effective_network("kaleidoscope"));
        assert!(empty.effective_network("brootlite"));
        assert!(empty.effective_network("qupid"));
        assert!(empty.effective_network("spindle"));
        assert!(!empty.effective_network("quil"));
        assert!(!empty.effective_network("loom"));
        assert!(!empty.effective_network("abacus"));
    }

    #[test]
    fn overrides_persist_roundtrip_and_override_defaults() {
        let mut t = PermissionTable::new();
        assert!(t.set_net("quil", true));
        assert!(t.set_net("streamtube", false));
        assert!(t.set_net("customapp", true));
        assert!(t.set_pkg("customapp", true));

        assert!(t.effective_network("quil"));
        assert!(!t.effective_network("streamtube"));
        assert!(t.effective_network("customapp"));
        assert!(t.effective_pkg("customapp"));

        let mut buf = [0u8; MAX_CONFIG_BYTES];
        let n = t.serialize(&mut buf);
        let parsed = PermissionTable::parse(&buf[..n]);

        assert_eq!(parsed.len(), 3);
        assert!(parsed.effective_network("quil"));
        assert!(!parsed.effective_network("streamtube"));
        assert!(parsed.effective_network("customapp"));
        assert!(parsed.effective_pkg("customapp"));

        // Clearing streamtube override restores default (+net).
        let mut p2 = parsed;
        assert!(p2.clear_net("streamtube"));
        assert!(p2.effective_network("streamtube"));
        assert_eq!(p2.len(), 2);
    }

    #[test]
    fn malformed_and_missing_config_safely_fall_back_to_defaults() {
        let empty = PermissionTable::parse(b"");
        assert!(empty.is_empty());
        assert!(empty.effective_network("streamtube"));
        assert!(!empty.effective_network("quil"));

        let garbage = b"\
            # comment only\n\
            \n\
            not_a_valid_kv_line\n\
            badname\x01 net=1\n\
            waytoolongprogramname123456 net=1\n\
            quil net=maybe\n\
            loom unknown=1\n\
            # valid line mixed with garbage:\n\
            mesh net=1   # inline comment\r\n\
            streamtube net=0\n\
            streamtube net=1\n";
        let parsed = PermissionTable::parse(garbage);
        assert_eq!(parsed.len(), 2);
        assert!(parsed.effective_network("mesh"));
        assert!(parsed.effective_network("streamtube"));
        assert!(!parsed.effective_network("quil"));
        assert!(!parsed.effective_network("loom"));
    }

    #[test]
    fn program_store_reply_encodes_live_net_override_compatibly() {
        use crate::program_store as ps;
        let len = 0x1234_5678u32;

        let plain = ps::loaded(len);
        assert_eq!(ps::decode_reply(plain), Some(Ok(len)));
        assert_eq!(ps::decode_reply_net_override(plain), None);

        let allow = ps::loaded_with_net_override(len, Some(true));
        assert_eq!(ps::decode_reply(allow), Some(Ok(len)));
        assert_eq!(ps::decode_reply_net_override(allow), Some(true));

        let deny = ps::loaded_with_net_override(len, Some(false));
        assert_eq!(ps::decode_reply(deny), Some(Ok(len)));
        assert_eq!(ps::decode_reply_net_override(deny), Some(false));

        let err = ps::failed(ps::NOT_FOUND);
        assert_eq!(ps::decode_reply(err), Some(Err(ps::NOT_FOUND)));
        assert_eq!(ps::decode_reply_net_override(err), None);
    }

    #[test]
    fn cam_and_mic_overrides_roundtrip_and_encode_in_reply() {
        assert!(default_cam("kaleidoscope"));
        assert!(default_mic("kaleidoscope"));
        assert!(default_cam("cabaret"));
        assert!(!default_cam("quil"));
        assert!(!default_mic("loom"));

        let mut t = PermissionTable::parse(b"kaleidoscope cam=0 mic=1\ncabaret net=1 cam=0\n");
        assert!(!t.effective_cam("kaleidoscope"));
        assert!(t.effective_mic("kaleidoscope"));
        assert!(!t.effective_cam("cabaret"));
        assert!(t.effective_mic("cabaret"));

        assert!(t.set_mic("kaleidoscope", false));
        let mut buf = [0u8; MAX_CONFIG_BYTES];
        let n = t.serialize(&mut buf);
        let parsed = PermissionTable::parse(&buf[..n]);
        assert!(!parsed.effective_cam("kaleidoscope"));
        assert!(!parsed.effective_mic("kaleidoscope"));

        let word = encode_reply_full(true, true, true, true, false, true);
        let rep = decode_reply(word).unwrap();
        assert_eq!(rep, PermissionReply {
            ok: true,
            effective_net: true,
            overridden: true,
            default_net: true,
            effective_cam: false,
            effective_mic: true,
        });
    }
}
