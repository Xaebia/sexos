// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! What each shipped app may do when it starts, whoever starts it: Spotlight, the
//! launcher, the SilkBar, Loom opening a file, or Spindle's `run NAME`.
//!
//! Today that is the network. Each app has one bit in one of two `Kind::Set` settings
//! (`privacy.network_apps` and `privacy.network_apps_more`), so the person switches it
//! in Settings > Privacy & Security, and Files reads the bit when it loads the program
//! (`sex_pdx::program_store::loaded_with_rights`). Apps that need the network to be
//! useful (browser, Stream Tube, mail, store, chat) are on out of the box; the rest are
//! off until the person switches them on. Spindle's `run +net NAME` still grants one
//! run on top of this.
//!
//! Both lists are append-only and hold at most 31 names (`Kind::Set`): a bit written by
//! an older system means the same app on a newer one. A third list joins when both fill.

use crate::Kind;

/// First list: the apps that need the network by default come first.
pub const NETWORK_APPS: &[&str] = &[
    "kaleidoscope", "streamtube", "vegavis", "sexport", "valentine", "tailor", "tether", "flirt",
    "gossip", "sexshop", "brootlite", "qupid", "swingers", "tatami", "cabaret", "rendezvous",
    "hookup", "lurk", "needle", "moan-studio", "spindle", "zebra", "date", "jot", "loom", "mesh",
    "abacus", "gaze", "vellum", "quil", "chastity",
];
/// Second list: more shipped apps, all off by default.
pub const NETWORK_APPS_MORE: &[&str] = &[
    "aftercare", "flash", "assuit", "batik", "bodice", "burlesque", "climax", "corset", "drag",
    "driftspark", "filigree", "gestalt", "polyamour", "splicy-studio", "spreadeagle", "velvet",
];

/// Apps that reach the network out of the box. Every name is in one of the lists.
pub const NETWORK_BY_DEFAULT: &[&str] = &[
    "kaleidoscope", "streamtube", "vegavis", "sexport", "valentine", "tailor", "tether", "flirt",
    "gossip", "sexshop", "brootlite", "qupid", "swingers", "tatami", "cabaret", "rendezvous",
    "hookup", "lurk", "needle", "moan-studio", "spindle", "zebra",
];

/// The settings that hold the bits, with their lists.
pub const NETWORK_KEYS: [(u16, &[&str]); 2] = [
    (crate::id::NETWORK_APPS, NETWORK_APPS),
    (crate::id::NETWORK_APPS_MORE, NETWORK_APPS_MORE),
];

const fn same(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() { return false; }
    let mut i = 0;
    while i < a.len() { if a[i] != b[i] { return false; } i += 1; }
    true
}
const fn listed(list: &[&str], name: &str) -> bool {
    let mut i = 0;
    while i < list.len() { if same(list[i], name) { return true; } i += 1; }
    false
}
/// The default bits of one list: its apps in [`NETWORK_BY_DEFAULT`].
pub const fn default_mask(list: &[&str]) -> i32 {
    let mut mask = 0i32;
    let mut i = 0;
    while i < list.len() && i < 31 { if listed(NETWORK_BY_DEFAULT, list[i]) { mask |= 1 << i; } i += 1; }
    mask
}

/// The setting and bit that say whether `name` may use the network, if it is listed.
pub fn network_place(name: &[u8]) -> Option<(u16, usize)> {
    NETWORK_KEYS.iter().find_map(|(key, list)| list.iter().position(|n| n.as_bytes() == name).map(|bit| (*key, bit)))
}

/// Whether the person lets `name` reach the network, with `value(key)` the setting's
/// current value; None for an app neither list names (its launcher decides).
pub fn network_allowed(name: &[u8], value: impl Fn(u16) -> i32) -> Option<bool> {
    network_place(name).map(|(key, bit)| value(key) >> bit & 1 == 1)
}

/// The value of `key` with `name`'s bit set to `allow`.
pub fn with_network(name: &[u8], allow: bool, value: impl Fn(u16) -> i32) -> Option<(u16, i32)> {
    let (key, bit) = network_place(name)?;
    let v = value(key);
    Some((key, if allow { v | 1 << bit } else { v & !(1 << bit) }))
}

/// Every listed app, in list order.
pub fn apps() -> impl Iterator<Item = &'static str> { NETWORK_APPS.iter().chain(NETWORK_APPS_MORE.iter()).copied() }

const _: () = assert!(NETWORK_APPS.len() <= 31 && NETWORK_APPS_MORE.len() <= 31);
/// The kind of each setting.
pub const NETWORK_KIND: Kind = Kind::Set(NETWORK_APPS);
pub const NETWORK_MORE_KIND: Kind = Kind::Set(NETWORK_APPS_MORE);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{id, Config};

    #[test]
    fn defaults_cover_every_named_app_once() {
        for n in NETWORK_BY_DEFAULT { assert!(network_place(n.as_bytes()).is_some(), "{n} not listed"); }
        let all: Vec<_> = apps().collect();
        for (i, a) in all.iter().enumerate() { assert!(!all[i + 1..].contains(a), "{a} twice"); }
        let c = Config::new();
        let v = |k| c.value(k);
        assert_eq!(network_allowed(b"streamtube", v), Some(true));
        assert_eq!(network_allowed(b"kaleidoscope", v), Some(true));
        assert_eq!(network_allowed(b"jot", v), Some(false));
        assert_eq!(network_allowed(b"polyamour", v), Some(false));
        assert_eq!(network_allowed(b"weather", v), None);
    }

    #[test]
    fn switching_one_app_leaves_the_rest() {
        let mut c = Config::new();
        let (k, v) = with_network(b"streamtube", false, |k| c.value(k)).unwrap();
        assert_eq!(k, id::NETWORK_APPS);
        c.set(k, v).unwrap();
        assert_eq!(network_allowed(b"streamtube", |k| c.value(k)), Some(false));
        assert_eq!(network_allowed(b"kaleidoscope", |k| c.value(k)), Some(true));
        let (k, v) = with_network(b"gestalt", true, |k| c.value(k)).unwrap();
        assert_eq!(k, id::NETWORK_APPS_MORE);
        c.set(k, v).unwrap();
        assert_eq!(network_allowed(b"gestalt", |k| c.value(k)), Some(true));
        // The file keeps names, so the switch survives a save and a load.
        let mut text = [0u8; 16384];
        let n = c.write(&mut text).unwrap();
        let mut back = Config::new();
        back.read(&text[..n]);
        assert_eq!(network_allowed(b"streamtube", |k| back.value(k)), Some(false));
        assert_eq!(network_allowed(b"gestalt", |k| back.value(k)), Some(true));
    }
}
