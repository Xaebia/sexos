// SPDX-License-Identifier: GPL-3.0-only
//! Session restore's file, as Chrome's "Continue where you left off": a window's tabs,
//! their groups, navigation stack, scroll offset, pinned state, isolated per-tab origins,
//! and the shown one. Private/incognito tabs are strictly excluded.

use crate::TabGroup;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use serde_json::{json, Value};

/// Most tabs, groups, and stack entries a session keeps.
pub const MAX_TABS: usize = 24;
pub const MAX_GROUPS: usize = 8;
pub const MAX_STACK: usize = 16;

/// Tabs and newlines would break a TSV line apart.
fn clean(s: &str) -> String {
    s.chars()
        .map(|c| if c == '\t' || c == '\n' || c == '\r' { ' ' } else { c })
        .collect()
}

/// Canonical `scheme://host[:port]` origin for per-tab isolation checks.
pub fn canonical_origin(url: &str) -> String {
    if let Ok(u) = sex_fetch::Url::parse(url) {
        return u.origin();
    }
    if let Some((scheme, _)) = url.split_once(':') {
        if matches!(scheme, "about" | "kaleidoscope-extension") {
            return alloc::format!("{scheme}:");
        }
    }
    String::new()
}

/// A kept tab: its group, container box, address, title, scroll offset, pinned state,
/// isolated origin, and back/forward navigation stack.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Kept {
    pub group: Option<usize>,
    /// 0 for the person's own cookies, 1..=4 a container. Private tabs are never kept.
    pub container: u8,
    pub url: String,
    pub title: String,
    pub scroll: i32,
    pub pinned: bool,
    pub origin: String,
    pub history: Vec<String>,
    pub forward: Vec<String>,
}

/// A kept window: its tabs, groups and the shown tab.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Session {
    pub tabs: Vec<Kept>,
    pub groups: Vec<TabGroup>,
    pub shown: usize,
}

impl Session {
    pub fn text(&self) -> String {
        let mut out = alloc::format!("shown\t{}\n", self.shown);
        for g in &self.groups {
            out.push_str(&alloc::format!(
                "group\t{:08x}\t{}\t{}\n",
                g.colour,
                g.folded as u8,
                clean(&g.name)
            ));
        }
        for t in &self.tabs {
            if t.container > 4 {
                continue;
            }
            let group = t.group.map_or(String::from("-"), |g| alloc::format!("{g}"));
            let container = if t.container == 0 {
                String::from("own")
            } else {
                alloc::format!("{}", t.container)
            };
            out.push_str(&alloc::format!(
                "tab\t{}\t{}\t{}\t{}\n",
                group,
                container,
                clean(&t.url),
                clean(&t.title)
            ));
        }
        out
    }

    /// Encodes the session as atomic crash-safe JSON (`v: 1`), strictly excluding
    /// private/invalid container entries and bounding navigation stacks.
    pub fn to_json(&self) -> String {
        let groups: Vec<Value> = self
            .groups
            .iter()
            .take(MAX_GROUPS)
            .map(|g| {
                json!({
                    "colour": alloc::format!("{:08x}", g.colour),
                    "folded": g.folded,
                    "name": g.name,
                })
            })
            .collect();
        let tabs: Vec<Value> = self
            .tabs
            .iter()
            .filter(|t| t.container <= 4 && !t.url.is_empty() && t.url != "about:blank")
            .take(MAX_TABS)
            .map(|t| {
                let origin = if t.origin.is_empty() {
                    canonical_origin(&t.url)
                } else {
                    t.origin.clone()
                };
                let hist: Vec<&str> = t
                    .history
                    .iter()
                    .rev()
                    .take(MAX_STACK)
                    .rev()
                    .map(String::as_str)
                    .collect();
                let fwd: Vec<&str> = t
                    .forward
                    .iter()
                    .rev()
                    .take(MAX_STACK)
                    .rev()
                    .map(String::as_str)
                    .collect();
                json!({
                    "group": t.group,
                    "container": t.container,
                    "url": t.url,
                    "title": t.title,
                    "scroll": t.scroll.max(0),
                    "pinned": t.pinned,
                    "origin": origin,
                    "history": hist,
                    "forward": fwd,
                })
            })
            .collect();
        let shown = if tabs.is_empty() {
            0
        } else {
            self.shown.min(tabs.len() - 1)
        };
        json!({
            "v": 1,
            "shown": shown,
            "groups": groups,
            "tabs": tabs,
        })
        .to_string()
    }

    /// Parses a JSON session, rejecting corrupted/malformed payloads or private entries.
    pub fn from_json(text: &str) -> Result<Session, ()> {
        let v: Value = serde_json::from_str(text).map_err(|_| ())?;
        let obj = v.as_object().ok_or(())?;
        if obj.get("v").and_then(Value::as_u64) != Some(1) {
            return Err(());
        }
        let mut s = Session {
            shown: obj.get("shown").and_then(Value::as_u64).unwrap_or(0) as usize,
            ..Default::default()
        };
        if let Some(groups) = obj.get("groups") {
            let arr = groups.as_array().ok_or(())?;
            for g in arr.iter().take(MAX_GROUPS) {
                let go = g.as_object().ok_or(())?;
                let colour_str = go.get("colour").and_then(Value::as_str).ok_or(())?;
                let colour = u32::from_str_radix(colour_str, 16).map_err(|_| ())?;
                let folded = go.get("folded").and_then(Value::as_bool).unwrap_or(false);
                let name = go.get("name").and_then(Value::as_str).unwrap_or("");
                s.groups.push(TabGroup {
                    colour,
                    folded,
                    name: String::from(name),
                });
            }
        }
        let tabs_arr = obj.get("tabs").and_then(Value::as_array).ok_or(())?;
        for t in tabs_arr.iter().take(MAX_TABS) {
            let to = t.as_object().ok_or(())?;
            let url = to.get("url").and_then(Value::as_str).ok_or(())?;
            if url.is_empty() {
                continue;
            }
            let container = match to.get("container").and_then(Value::as_u64) {
                Some(n @ 0..=4) => n as u8,
                _ => continue,
            };
            let group = to
                .get("group")
                .and_then(Value::as_u64)
                .map(|g| g as usize)
                .filter(|&g| g < s.groups.len());
            let title = to.get("title").and_then(Value::as_str).unwrap_or("");
            let scroll = to
                .get("scroll")
                .and_then(Value::as_i64)
                .unwrap_or(0)
                .clamp(0, i32::MAX as i64) as i32;
            let pinned = to.get("pinned").and_then(Value::as_bool).unwrap_or(false);
            let raw_origin = to.get("origin").and_then(Value::as_str).unwrap_or("");
            let origin = if raw_origin.is_empty() {
                canonical_origin(url)
            } else {
                String::from(raw_origin)
            };
            let read_stack = |key: &str| -> Vec<String> {
                to.get(key)
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .filter(|u| !u.is_empty())
                    .take(MAX_STACK)
                    .map(String::from)
                    .collect()
            };
            s.tabs.push(Kept {
                group,
                container,
                url: String::from(url),
                title: String::from(title),
                scroll,
                pinned,
                origin,
                history: read_stack("history"),
                forward: read_stack("forward"),
            });
        }
        if s.shown >= s.tabs.len() {
            s.shown = 0;
        }
        Ok(s)
    }

    /// Crash-safe session recovery: tries `primary_json`, then `backup_json`, then
    /// `legacy_tsv` (upgraded machine), returning an empty session if all are absent
    /// or damaged.
    pub fn recover(
        primary_json: Option<&str>,
        backup_json: Option<&str>,
        legacy_tsv: Option<&str>,
    ) -> Session {
        if let Some(p) = primary_json {
            if let Ok(s) = Self::from_json(p) {
                return s;
            }
        }
        if let Some(b) = backup_json {
            if let Ok(s) = Self::from_json(b) {
                return s;
            }
        }
        if let Some(t) = legacy_tsv {
            return Self::parse(t);
        }
        Session::default()
    }

    /// Reads a TSV session back, leaving out what doesn't make sense (a group that
    /// isn't there, a private box, a shown tab past the end).
    pub fn parse(text: &str) -> Session {
        let mut s = Session::default();
        for line in text.lines() {
            let f: Vec<&str> = line.split('\t').collect();
            match f.as_slice() {
                ["shown", n] => s.shown = n.parse().unwrap_or(0),
                ["group", colour, folded, name] if s.groups.len() < MAX_GROUPS => {
                    let Ok(colour) = u32::from_str_radix(colour, 16) else { continue };
                    s.groups.push(TabGroup {
                        colour,
                        folded: *folded == "1",
                        name: String::from(*name),
                    });
                }
                ["tab", group, jarbox, url, title] if s.tabs.len() < MAX_TABS && !url.is_empty() => {
                    let container = match *jarbox {
                        "own" => 0,
                        n => match n.parse::<u8>() {
                            Ok(n @ 1..=4) => n,
                            _ => continue,
                        },
                    };
                    s.tabs.push(Kept {
                        group: group.parse().ok(),
                        container,
                        url: String::from(*url),
                        title: String::from(*title),
                        scroll: 0,
                        pinned: false,
                        origin: canonical_origin(url),
                        history: Vec::new(),
                        forward: Vec::new(),
                    });
                }
                _ => {}
            }
        }
        for t in s.tabs.iter_mut() {
            if t.group.is_some_and(|g| g >= s.groups.len()) {
                t.group = None;
            }
        }
        if s.shown >= s.tabs.len() {
            s.shown = 0;
        }
        s
    }

    /// Startup load plan for restored tabs: at most `MAX_TABS` entries, with ONLY
    /// the single active (`shown`) tab loaded eagerly (`true`) and all others
    /// kept lazy/deferred (`false`) until the user switches to them.
    pub fn restore_plan(&self) -> Vec<bool> {
        let len = self.tabs.len().min(MAX_TABS);
        let active = if len == 0 { 0 } else { self.shown.min(len - 1) };
        (0..len).map(|i| i == active).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;

    #[test]
    fn a_session_reads_back_as_written() {
        let s = Session {
            tabs: alloc::vec![
                Kept {
                    group: None,
                    container: 0,
                    url: String::from("https://a.example/"),
                    title: String::from("A\ttab"),
                    ..Default::default()
                },
                Kept {
                    group: Some(0),
                    container: 2,
                    url: String::from("https://b.example/x?y=1"),
                    title: String::new(),
                    ..Default::default()
                },
            ],
            groups: alloc::vec![TabGroup {
                colour: 0xFF1A_73E8,
                name: String::from("news"),
                folded: true
            }],
            shown: 1,
        };
        let back = Session::parse(&s.text());
        assert_eq!(back.tabs[0].title, "A tab");
        assert_eq!(
            (back.tabs[1].group, back.tabs[1].container, back.shown),
            (Some(0), 2, 1)
        );
        assert_eq!(back.groups, s.groups);
    }

    #[test]
    fn nonsense_is_left_out() {
        let back = Session::parse("shown\t9\ntab\t3\town\thttps://a/\tA\ntab\t-\tprivate\thttps://p/\tP\ntab\t-\t7\thttps://c/\tC\ngroup\tzz\t0\tx\n");
        assert_eq!(back.tabs.len(), 1);
        assert_eq!((back.tabs[0].group, back.shown), (None, 0));
        assert!(back.groups.is_empty());
    }

    #[test]
    fn json_roundtrip_preserves_stack_scroll_pinned_and_isolated_origins() {
        let s = Session {
            groups: alloc::vec![TabGroup {
                colour: 0xFF1A_73E8,
                name: String::from("Work"),
                folded: false,
            }],
            tabs: alloc::vec![
                Kept {
                    group: Some(0),
                    container: 1,
                    url: String::from("https://mail.example.com/inbox"),
                    title: String::from("Inbox"),
                    scroll: 420,
                    pinned: true,
                    origin: String::from("https://mail.example.com"),
                    history: alloc::vec![String::from("https://mail.example.com/login")],
                    forward: alloc::vec![String::from("https://mail.example.com/sent")],
                },
                Kept {
                    group: None,
                    container: 2,
                    url: String::from("https://docs.example.org/spec"),
                    title: String::from("Spec"),
                    scroll: 128,
                    pinned: false,
                    origin: String::from("https://docs.example.org"),
                    history: alloc::vec![],
                    forward: alloc::vec![],
                },
            ],
            shown: 1,
        };
        let encoded = s.to_json();
        let decoded = Session::from_json(&encoded).expect("valid JSON session");
        assert_eq!(decoded, s);
        assert_ne!(decoded.tabs[0].origin, decoded.tabs[1].origin);
        assert_ne!(decoded.tabs[0].container, decoded.tabs[1].container);
    }

    #[test]
    fn corrupted_json_recovers_from_backup_or_defaults_empty() {
        let good = Session {
            tabs: alloc::vec![Kept {
                url: String::from("https://good.example/"),
                title: String::from("Good"),
                scroll: 77,
                pinned: true,
                origin: String::from("https://good.example"),
                ..Default::default()
            }],
            ..Default::default()
        };
        let backup = good.to_json();

        // Truncated/corrupted primary recovers cleanly from backup.
        let recovered = Session::recover(Some("{\"v\":1,\"tabs\":[{\"url\":"), Some(&backup), None);
        assert_eq!(recovered.tabs.len(), 1);
        assert_eq!(recovered.tabs[0].url, "https://good.example/");
        assert_eq!(recovered.tabs[0].scroll, 77);
        assert!(recovered.tabs[0].pinned);

        // Wrong schema version or garbage in both recovers safely to empty session.
        let empty = Session::recover(Some("not-json{{{"), Some("{\"v\":99}"), None);
        assert!(empty.tabs.is_empty());
        assert_eq!(empty.shown, 0);
    }

    #[test]
    fn upgraded_machine_empty_session_with_no_session_files_is_safe() {
        // Upgraded machine: bookmarks/history exist elsewhere, no session.json/.tsv yet.
        let s = Session::recover(None, None, None);
        assert!(s.tabs.is_empty());
        assert!(s.groups.is_empty());
        assert_eq!(s.shown, 0);

        // Upgraded machine with legacy TSV migrates cleanly.
        let migrated = Session::recover(None, None, Some("shown\t0\ntab\t-\town\thttps://legacy.example/\tLegacy\n"));
        assert_eq!(migrated.tabs.len(), 1);
        assert_eq!(migrated.tabs[0].url, "https://legacy.example/");
        assert_eq!(migrated.tabs[0].origin, "https://legacy.example");
    }

    #[test]
    fn private_tabs_never_persist_in_json() {
        let s = Session {
            tabs: alloc::vec![
                Kept {
                    container: 0,
                    url: String::from("https://normal.example/"),
                    ..Default::default()
                },
                Kept {
                    container: 255, // invalid/private sentinel rejected on both encode & decode
                    url: String::from("https://secret.example/"),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let encoded = s.to_json();
        assert!(!encoded.contains("secret.example"));
        let decoded = Session::from_json(&encoded).unwrap();
        assert_eq!(decoded.tabs.len(), 1);
        assert_eq!(decoded.tabs[0].url, "https://normal.example/");
    }

    #[test]
    fn huge_session_is_capped_and_restored_lazily() {
        let mut big = Session {
            shown: 150,
            ..Default::default()
        };
        for i in 0..200 {
            big.tabs.push(Kept {
                url: alloc::format!("https://tab{i}.example/page"),
                title: alloc::format!("Tab {i}"),
                ..Default::default()
            });
        }
        // Build an oversized raw JSON array with 200 tabs (exceeding MAX_TABS=24).
        let raw_tabs: Vec<Value> = big
            .tabs
            .iter()
            .map(|t| {
                json!({
                    "container": 0,
                    "url": t.url,
                    "title": t.title,
                    "scroll": 0,
                    "pinned": false,
                    "origin": canonical_origin(&t.url),
                    "history": [],
                    "forward": [],
                })
            })
            .collect();
        let raw = json!({
            "v": 1,
            "shown": 5,
            "groups": [],
            "tabs": raw_tabs,
        })
        .to_string();

        let restored = Session::from_json(&raw).expect("valid huge session");
        assert_eq!(restored.tabs.len(), MAX_TABS);
        assert_eq!(restored.shown, 5);
        let plan = restored.restore_plan();
        assert_eq!(plan.len(), MAX_TABS);
        assert_eq!(plan.iter().filter(|&&eager| eager).count(), 1);
        assert!(plan[5]);
        assert!(!plan[0] && !plan[23]);
    }
}
