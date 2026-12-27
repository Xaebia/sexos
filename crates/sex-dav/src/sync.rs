// SPDX-License-Identifier: GPL-3.0-only
//! Two-way sync of one collection.
//!
//! 1. PROPFIND (Depth 0) reads the collection's ctag and sync-token. When the ctag is
//!    the one seen last time and nothing changed here, there is nothing to do.
//! 2. Pull: REPORT sync-collection from the last sync-token (or, without one or when
//!    the server refuses it, a calendar-query / addressbook-query for everything).
//!    A resource whose etag differs from ours replaces our copy; one gone from the
//!    server goes here too.
//! 3. Push: new items are PUT with `If-None-Match: *`, changed ones with
//!    `If-Match: <etag>`, removed ones DELETEd with `If-Match`.
//!
//! The conflict rule: the server wins, always. When our copy had changed too (an etag
//! mismatch on pull, or 412 Precondition Failed on push), the server's copy replaces
//! it and ours comes back in [`Report::conflicts`] for the program to keep as a note.
use crate::dav::{self, Kind, Multistatus};
use crate::{is_safe_header_value, is_safe_path, resolve, resource_name, unpercent, DavTransport, Error};
use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::string::String;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State { Clean, New, Modified, Deleted }

/// One resource as the program holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Item {
    /// Its path on the server; empty for one made here and not yet sent.
    pub href: String,
    pub etag: String,
    pub uid: String,
    /// The iCalendar or vCard text.
    pub data: String,
    pub state: State,
}

impl Item {
    pub fn new(uid: &str, data: String) -> Item { Item { href: String::new(), etag: String::new(), uid: uid.into(), data, state: State::New } }
}

/// A collection and what was seen of it last time.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Collection { pub path: String, pub ctag: String, pub sync_token: String }

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// Nothing changed on either side.
    pub unchanged: bool,
    /// The pull used the sync-token (an incremental REPORT), not a full query.
    pub incremental: bool,
    pub pulled: usize,
    pub removed: usize,
    pub pushed: usize,
    pub deleted: usize,
    /// Pushes the server refused for another reason than a conflict; they stay
    /// pending for next time.
    pub failed: usize,
    /// Our copies of items the server's copy replaced: keep them as notes.
    pub conflicts: Vec<String>,
}

/// The UID property of an iCalendar or vCard text, folded lines joined.
pub fn find_uid(data: &str) -> String {
    let mut lines = data.split('\n').map(|l| l.trim_end_matches('\r')).peekable();
    while let Some(l) = lines.next() {
        let (name, value) = match l.split_once(':') { Some(p) => p, None => continue };
        if !name.split(';').next().unwrap_or("").eq_ignore_ascii_case("UID") { continue; }
        let mut uid = String::from(value);
        while let Some(next) = lines.peek().filter(|n| n.starts_with(' ') || n.starts_with('\t')) { uid.push_str(&next[1..]); lines.next(); }
        return String::from(uid.trim());
    }
    String::new()
}

fn normalize_href(href: &str) -> String {
    let mut s = unpercent(href);
    while s.ends_with('/') {
        s.pop();
    }
    s
}

fn clean_etag(etag: Option<String>) -> String {
    match etag {
        Some(e) => {
            let trimmed = e.trim();
            if !trimmed.is_empty() && is_safe_header_value(trimmed) {
                String::from(trimmed)
            } else {
                String::new()
            }
        }
        None => String::new(),
    }
}

fn multistatus(t: &mut dyn DavTransport, method: &str, path: &str, depth: &str, body: &str) -> Result<Multistatus, Error> {
    if !is_safe_path(path) { return Err(Error::Address); }
    let r = t.request(method, path, "application/xml; charset=utf-8", &[("Depth", depth)], body.as_bytes())?;
    if r.status != 207 { return Err(Error::Status(r.status)); }
    dav::parse_multistatus(&String::from_utf8_lossy(&r.body))
}

/// A calendar or address book found by [`discover`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found { pub path: String, pub name: String, pub color: Option<u32> }

fn collections_at(t: &mut dyn DavTransport, path: &str, kind: Kind) -> Result<Vec<Found>, Error> {
    let ms = multistatus(t, "PROPFIND", path, "1", &dav::propfind_collections())?;
    let mut out = Vec::new();
    for r in ms.responses {
        let matches = match kind { Kind::Calendar => r.is_calendar, Kind::Contacts => r.is_addressbook };
        if !matches { continue; }
        let found_path = resolve(path, &r.href);
        if !is_safe_path(&found_path) { return Err(Error::Address); }
        let name = r.display_name.filter(|n| !n.is_empty()).unwrap_or_else(|| String::from(found_path.trim_end_matches('/').rsplit('/').next().unwrap_or("")));
        out.push(Found { path: found_path, name, color: r.color.as_deref().and_then(dav::parse_color) });
    }
    Ok(out)
}

/// The calendars (or address books) at `path` and directly below it (Depth 1),
/// falling back to RFC 5397/4791/6352 `current-user-principal` -> home-set discovery.
pub fn discover(t: &mut dyn DavTransport, path: &str, kind: Kind) -> Result<Vec<Found>, Error> {
    let direct = collections_at(t, path, kind)?;
    if !direct.is_empty() {
        return Ok(direct);
    }
    let Ok(p_ms) = multistatus(t, "PROPFIND", path, "0", &dav::propfind_principal()) else {
        return Ok(direct);
    };
    let Some(principal) = p_ms.responses.iter().find_map(|r| r.principal.as_deref().filter(|h| !h.is_empty())).map(|h| resolve(path, h)) else {
        return Ok(direct);
    };
    if !is_safe_path(&principal) {
        return Err(Error::Address);
    }
    let Ok(h_ms) = multistatus(t, "PROPFIND", &principal, "0", &dav::propfind_home_set(kind)) else {
        return Ok(direct);
    };
    let Some(home) = h_ms.responses.iter().find_map(|r| r.home_set.as_deref().filter(|h| !h.is_empty())).map(|h| resolve(&principal, h)) else {
        return Ok(direct);
    };
    if !is_safe_path(&home) {
        return Err(Error::Address);
    }
    collections_at(t, &home, kind)
}

fn get(t: &mut dyn DavTransport, href: &str) -> Result<Option<(String, String)>, Error> {
    if !is_safe_path(href) { return Err(Error::Address); }
    let r = t.request("GET", href, "", &[], b"")?;
    Ok((200..300).contains(&r.status).then(|| (clean_etag(r.etag), String::from_utf8_lossy(&r.body).into_owned())))
}

/// Puts the server's copy in place of ours, noting ours if it had changed.
fn take_server(items: &mut Vec<Item>, at: Option<usize>, href: &str, etag: String, data: String, report: &mut Report) {
    let item = Item { href: href.into(), etag, uid: find_uid(&data), data, state: State::Clean };
    match at {
        Some(i) => {
            if items[i].state == State::Modified || items[i].state == State::New { report.conflicts.push(core::mem::take(&mut items[i].data)); }
            items[i] = item;
        }
        None => items.push(item),
    }
}

/// Syncs `items` with the collection both ways. See the module's text for the rules.
pub fn sync(t: &mut dyn DavTransport, kind: Kind, col: &mut Collection, items: &mut Vec<Item>) -> Result<Report, Error> {
    let mut report = Report::default();
    let state = multistatus(t, "PROPFIND", &col.path, "0", &dav::propfind_state())?;
    let col_key = normalize_href(&resolve("/", &col.path));
    let me = state.responses.iter().find(|r| normalize_href(&resolve(&col.path, &r.href)) == col_key).or(state.responses.first());
    let ctag = me.and_then(|r| r.ctag.clone()).unwrap_or_default();
    let token = me.and_then(|r| r.sync_token.clone()).unwrap_or_default();
    let local = items.iter().any(|i| i.state != State::Clean);
    let same_marker = (!ctag.is_empty() && ctag == col.ctag) || (ctag.is_empty() && !token.is_empty() && token == col.sync_token);
    if same_marker && !local {
        report.unchanged = true;
        return Ok(report);
    }

    // Pull.
    if !same_marker {
        let mut incremental = None;
        if !col.sync_token.is_empty() {
            match multistatus(t, "REPORT", &col.path, "1", &dav::sync_collection(kind, &col.sync_token)) {
                Ok(ms) => incremental = Some(ms),
                // An expired or unknown token: start again with everything.
                Err(Error::Status(_)) => {}
                Err(e) => return Err(e),
            }
        }
        report.incremental = incremental.is_some();
        let full = incremental.is_none();
        let ms = match incremental { Some(ms) => ms, None => multistatus(t, "REPORT", &col.path, "1", &dav::query(kind))? };

        // Pre-normalize local item hrefs once into a deterministic BTreeMap index
        // preserving exact first-match (.position()) semantics even with duplicates.
        let mut alive = alloc::vec![true; items.len()];
        let mut keys: Vec<String> = Vec::with_capacity(items.len());
        let mut index: BTreeMap<String, VecDeque<usize>> = BTreeMap::new();
        for (idx, item) in items.iter().enumerate() {
            if item.href.is_empty() {
                keys.push(String::new());
            } else {
                let key = normalize_href(&item.href);
                index.entry(key.clone()).or_default().push_back(idx);
                keys.push(key);
            }
        }
        let mut seen: BTreeSet<String> = BTreeSet::new();

        let pull_result: Result<(), Error> = (|| {
            for r in &ms.responses {
                let href = resolve(&col.path, &r.href);
                if !is_safe_path(&href) { return Err(Error::Address); }
                let key = normalize_href(&href);
                if key == col_key { continue; }
                let at = index.get(&key).and_then(|q| q.front().copied());
                if r.status == 404 || r.status == 410 {
                    if let Some(idx) = at {
                        if let Some(q) = index.get_mut(&key) {
                            q.pop_front();
                            if q.is_empty() { index.remove(&key); }
                        }
                        alive[idx] = false;
                        if items[idx].state == State::Modified {
                            report.conflicts.push(core::mem::take(&mut items[idx].data));
                        }
                        report.removed += 1;
                    }
                    continue;
                }
                if !(200..300).contains(&r.status) {
                    if full { seen.insert(key); }
                    continue;
                }
                if full { seen.insert(key.clone()); }
                let etag = clean_etag(r.etag.clone());
                if let Some(idx) = at { if !etag.is_empty() && items[idx].etag == etag { continue; } }
                let (etag, data) = match &r.data {
                    Some(d) if !d.trim().is_empty() => (etag, d.clone()),
                    _ => match get(t, &href)? {
                        Some((e, d)) => (if e.is_empty() { etag } else { e }, d),
                        None => continue,
                    },
                };
                let pushed_new = at.is_none();
                take_server(items, at, &href, etag, data, &mut report);
                if pushed_new {
                    let new_idx = items.len() - 1;
                    alive.push(true);
                    keys.push(key.clone());
                    index.entry(key).or_default().push_back(new_idx);
                }
                report.pulled += 1;
            }
            Ok(())
        })();

        if let Err(e) = pull_result {
            let mut alive_it = alive.into_iter();
            items.retain(|_| alive_it.next().unwrap_or(true));
            return Err(e);
        }

        // Compact tombstoned items and (on full sync) items no longer listed by the server
        // in one pass, preserving exact order.
        let mut kept = Vec::with_capacity(items.len());
        for ((item, is_alive), key) in items.drain(..).zip(alive).zip(keys) {
            if !is_alive { continue; }
            if !full || item.href.is_empty() || item.state == State::New || seen.contains(&key) {
                kept.push(item);
                continue;
            }
            if item.state == State::Modified { report.conflicts.push(item.data); }
            report.removed += 1;
        }
        *items = kept;
        col.sync_token = ms.sync_token.filter(|t| !t.is_empty()).unwrap_or(token);
    }

    // Push (in-place O(N) compaction, preserving exact order and remaining items on error).
    let mut write = 0usize;
    for read in 0..items.len() {
        let state = items[read].state;
        if state == State::Clean {
            if write != read { items.swap(write, read); }
            write += 1;
            continue;
        }
        if items[read].href.is_empty() {
            let mut path = String::from(&col.path);
            if !path.ends_with('/') { path.push('/'); }
            path.push_str(&resource_name(&items[read].uid, kind.extension()));
            items[read].href = path;
        }
        let href = items[read].href.clone();
        let etag = items[read].etag.clone();
        if !is_safe_path(&href) || (!etag.is_empty() && !is_safe_header_value(&etag)) {
            items.drain(write..read);
            return Err(Error::Address);
        }
        let res = match state {
            State::Deleted => {
                let h: &[(&str, &str)] = if etag.is_empty() { &[] } else { &[("If-Match", etag.as_str())] };
                t.request("DELETE", &href, "", h, b"")
            }
            _ => {
                let h: [(&str, &str); 1] = if state == State::New || etag.is_empty() { [("If-None-Match", "*")] } else { [("If-Match", etag.as_str())] };
                // A changed item we hold no etag for is overwritten.
                let h: &[(&str, &str)] = if state == State::Modified && etag.is_empty() { &[] } else { &h };
                t.request("PUT", &href, kind.content_type(), h, items[read].data.as_bytes())
            }
        };
        let r = match res {
            Ok(r) => r,
            Err(e) => { items.drain(write..read); return Err(e); }
        };
        let mut keep = true;
        match (state, r.status) {
            (State::Deleted, s) if (200..300).contains(&s) || s == 404 || s == 410 => {
                keep = false;
                report.deleted += 1;
            }
            (_, s) if (200..300).contains(&s) => {
                items[read].state = State::Clean;
                let new_etag = clean_etag(r.etag);
                items[read].etag = if !new_etag.is_empty() {
                    new_etag
                } else {
                    get(t, &href).ok().flatten().map(|(e, _)| e).unwrap_or_default()
                };
                report.pushed += 1;
            }
            (State::Modified, 404 | 410) => {
                report.conflicts.push(core::mem::take(&mut items[read].data));
                keep = false;
            }
            (_, 412) => {
                // Changed on the server meanwhile: its copy wins.
                match get(t, &href) {
                    Ok(Some((e, d))) => {
                        if state == State::Deleted { items[read].state = State::Clean; }
                        take_server(items, Some(read), &href, e, d, &mut report);
                    }
                    Ok(None) => {
                        if state != State::Deleted {
                            report.conflicts.push(core::mem::take(&mut items[read].data));
                        }
                        keep = false;
                    }
                    Err(e) => { items.drain(write..read); return Err(e); }
                }
            }
            _ => report.failed += 1,
        }
        if keep {
            if write != read { items.swap(write, read); }
            write += 1;
        }
    }
    items.truncate(write);
    // Our own writes changed the ctag: look again next time rather than trust it.
    col.ctag = if report.pushed + report.deleted > 0 { String::new() } else { ctag };
    Ok(report)
}
