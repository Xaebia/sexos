// SPDX-License-Identifier: GPL-3.0-only
//! CalDAV for Dreamroot: the direct-HTTP (and Leeloo-Keychain) transport sex-dav talks
//! through, offline pending-change queue tracking, and the mapping between Dreamroot's
//! events and sex-dav's sync items with `caldav_sync::ConflictPolicy` conflict handling.
use crate::caldav_sync::{
    parse_icalendar, serialize_icalendar, CalDavSyncEngine, ConflictPolicy, SyncAction,
    SyncRecord,
};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use sex_calendar::{ics, Calendar, Event, SyncState};
use sex_dav::dav::Kind;
use sex_dav::sync::{self, Collection, Item, State};
use sex_dav::{DavTransport, Error};
#[cfg(feature = "sexos")]
use sex_dav::DavResponse;

#[cfg(feature = "sexos")]
use sex_app::Window;
#[cfg(feature = "sexos")]
use sex_dav::{DavAccount, FileAccount};

/// The largest reply read: a calendar's whole contents in one REPORT.
#[cfg(feature = "sexos")]
const REPLY_MAX: usize = 4 << 20;

/// Requests over plain HTTP(S) from this program, with the account file's credentials
/// (or Leeloo Keychain `entry=` via `request_secret` so passwords stay in Keychain).
#[cfg(feature = "sexos")]
pub struct DirectHttp<'a> {
    pub window: &'a mut Window,
    pub origin: String,
    pub auth: Option<String>,
    pub keychain_entry: Option<String>,
}

#[cfg(feature = "sexos")]
impl DavTransport for DirectHttp<'_> {
    fn request(
        &mut self,
        method: &str,
        path: &str,
        content_type: &str,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> Result<DavResponse, Error> {
        let url = format!("{}{}", self.origin, path);
        let mut all: Vec<(&str, &str)> = Vec::with_capacity(headers.len() + 3);
        all.extend_from_slice(headers);
        if let Some(a) = &self.auth {
            all.push(("Authorization", a.as_str()));
        }
        if !content_type.is_empty() {
            all.push(("Content-Type", content_type));
        }
        let req = sex_fetch::Request {
            method,
            url: &url,
            headers: &all,
            body,
            trusted_origin: false,
            referrer: None,
        };
        let res = match self.keychain_entry.as_deref() {
            Some(entry) => sex_app::net::request_secret(self.window, &req, None, REPLY_MAX, entry),
            None => sex_app::net::request(self.window, &req, None, REPLY_MAX),
        };
        match res {
            Ok(r) => {
                sex_pdx::serial_record!(
                    "[date.dav.request] method={} path={} status={}",
                    method,
                    path,
                    r.head.status
                );
                Ok(DavResponse {
                    status: r.head.status,
                    etag: r.head.get("etag").map(String::from),
                    body: r.body,
                })
            }
            Err(e) => {
                sex_pdx::serial_record!(
                    "[date.dav.request] method={} path={} error={:?}",
                    method,
                    path,
                    e
                );
                Err(Error::Transport(e as u32))
            }
        }
    }
}

#[cfg(feature = "sexos")]
pub fn transport<'a>(
    window: &'a mut Window,
    account: &FileAccount,
) -> Option<(DirectHttp<'a>, String)> {
    let (origin, path) = sex_dav::split_url(account.base_url())?;
    Some((
        DirectHttp {
            window,
            origin: origin.into(),
            auth: account.auth_header(),
            keychain_entry: account.keychain_entry().map(String::from),
        },
        path.into(),
    ))
}

/// Offline queue summary for a calendar (or all calendars when `calendar_id` is `None`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OfflineQueue {
    pub new: usize,
    pub modified: usize,
    pub deleted: usize,
}

impl OfflineQueue {
    pub fn total(self) -> usize {
        self.new + self.modified + self.deleted
    }
}

/// Count events queued locally (`New`, `Modified`, `Deleted`) awaiting server sync.
pub fn pending_queue(cal: &Calendar, calendar_id: Option<u16>) -> OfflineQueue {
    let mut q = OfflineQueue::default();
    for e in &cal.events {
        if let Some(id) = calendar_id {
            if e.calendar != id {
                continue;
            }
        }
        match e.state {
            SyncState::Clean => {}
            SyncState::New => q.new += 1,
            SyncState::Modified => q.modified += 1,
            SyncState::Deleted => q.deleted += 1,
        }
    }
    q
}

/// What one calendar's sync did.
pub struct Outcome {
    pub report: sync::Report,
    pub resolved_conflicts: Vec<String>,
}

fn item_state(events: &[&Event]) -> State {
    if events.iter().all(|e| e.state == SyncState::Deleted) {
        State::Deleted
    } else if events.iter().any(|e| e.state == SyncState::New)
        && events.iter().all(|e| e.href.is_empty())
    {
        State::New
    } else if events.iter().any(|e| e.state != SyncState::Clean) {
        State::Modified
    } else {
        State::Clean
    }
}

/// Resolves conflict notes using `CalDavSyncEngine` under `policy` so `caldav_sync`
/// handles deterministic conflict notes and ICS normalization.
fn resolve_conflict_notes(notes: &[String], policy: ConflictPolicy) -> Vec<String> {
    let engine = CalDavSyncEngine::new(policy);
    let mut out = Vec::with_capacity(notes.len());
    for raw in notes {
        if let Ok(mut comps) = parse_icalendar(raw) {
            if let Some(comp) = comps.pop() {
                let local_rec = SyncRecord::new(comp.uid.clone(), "", 1, true, comp.clone());
                let remote_rec = SyncRecord::new(comp.uid.clone(), "server", 2, false, comp);
                match engine.resolve_conflict(&local_rec, &remote_rec) {
                    SyncAction::DuplicateBoth { local_copy, .. } => {
                        out.push(serialize_icalendar(&[local_copy.component]));
                        continue;
                    }
                    SyncAction::PushLocal { record, .. }
                    | SyncAction::PullRemote { record, .. } => {
                        out.push(serialize_icalendar(&[record.component]));
                        continue;
                    }
                }
            }
        }
        out.push(raw.clone());
    }
    out
}

/// Syncs calendar `id` (whose `url` is a collection path) both ways and puts the
/// result back into `cal`. The report's conflicts are the caller's to keep as notes.
pub fn sync_calendar(
    t: &mut dyn DavTransport,
    cal: &mut Calendar,
    id: u16,
    stamp: &str,
) -> Result<Outcome, Error> {
    sync_calendar_with_policy(t, cal, id, stamp, ConflictPolicy::DuplicateBoth)
}

/// As [`sync_calendar`], applying `policy` via [`CalDavSyncEngine`] for conflict notes.
pub fn sync_calendar_with_policy(
    t: &mut dyn DavTransport,
    cal: &mut Calendar,
    id: u16,
    stamp: &str,
    policy: ConflictPolicy,
) -> Result<Outcome, Error> {
    let info = cal.info(id);
    // One item per resource: events sharing an href, or a new event alone.
    let mut groups: Vec<(String, String, Vec<usize>)> = Vec::new();
    for (i, e) in cal.events.iter().enumerate().filter(|(_, e)| e.calendar == id) {
        let key = if e.href.is_empty() {
            format!("uid:{}", e.uid)
        } else {
            e.href.clone()
        };
        match groups.iter_mut().find(|g| g.0 == key) {
            Some(g) => g.2.push(i),
            None => groups.push((key, e.uid.clone(), alloc::vec![i])),
        }
    }
    let mut items: Vec<Item> = groups
        .iter()
        .map(|(_, uid, idx)| {
            let events: Vec<&Event> = idx.iter().map(|&i| &cal.events[i]).collect();
            Item {
                href: events[0].href.clone(),
                etag: events[0].etag.clone(),
                uid: uid.clone(),
                data: ics::export(events.iter().copied(), None, stamp),
                state: item_state(&events),
            }
        })
        .collect();
    let mut col = Collection {
        path: info.url.clone(),
        ctag: info.ctag.clone(),
        sync_token: info.sync_token.clone(),
    };
    let report = sync::sync(t, Kind::Calendar, &mut col, &mut items)?;
    if !report.unchanged {
        cal.events.retain(|e| e.calendar != id);
        for item in &items {
            let Ok(events) = ics::import(&item.data) else { continue };
            for mut e in events {
                e.calendar = id;
                e.href = item.href.clone();
                e.etag = item.etag.clone();
                e.state = match item.state {
                    State::Clean => SyncState::Clean,
                    State::New => SyncState::New,
                    State::Modified => SyncState::Modified,
                    State::Deleted => SyncState::Deleted,
                };
                cal.events.push(e);
            }
        }
    }
    let c = cal.info_mut(id);
    c.ctag = col.ctag;
    c.sync_token = col.sync_token;
    let resolved_conflicts = resolve_conflict_notes(&report.conflicts, policy);
    Ok(Outcome {
        report,
        resolved_conflicts,
    })
}

/// Syncs every server-linked calendar in `cal` (discovering collections at `base`
/// if none are linked yet) and files any conflict notes into a `"Conflicts"` calendar.
pub fn sync_all_calendars(
    t: &mut dyn DavTransport,
    cal: &mut Calendar,
    base: &str,
    stamp: &str,
) -> Result<(usize, usize, usize), Error> {
    if !cal.calendars.iter().any(|c| !c.url.is_empty()) {
        let found = sync::discover(t, base, Kind::Calendar)?;
        if found.is_empty() {
            cal.add_calendar("Server", base);
        }
        for f in found {
            let id = cal.add_calendar(&f.name, &f.path);
            if let Some(c) = f.color {
                cal.info_mut(id).color = c;
            }
        }
    }
    let ids: Vec<u16> = cal
        .calendars
        .iter()
        .filter(|c| !c.url.is_empty())
        .map(|c| c.id)
        .collect();
    let (mut pulled, mut pushed, mut conflicts) = (0, 0, 0);
    for id in ids {
        let out = sync_calendar(t, cal, id, stamp)?;
        let r = &out.report;
        if !r.conflicts.is_empty() {
            let notes = cal
                .calendars
                .iter()
                .find(|c| c.name == "Conflicts" && c.url.is_empty())
                .map(|c| c.id)
                .unwrap_or_else(|| cal.add_calendar("Conflicts", ""));
            for note in &r.conflicts {
                for mut e in ics::import(note).unwrap_or_default() {
                    e.calendar = notes;
                    e.title = format!("Conflict: {}", e.title);
                    e.uid = format!("{}-conflict", e.uid);
                    e.href.clear();
                    e.etag.clear();
                    e.state = SyncState::Clean;
                    cal.events.push(e);
                }
            }
        }
        pulled += r.pulled + r.removed;
        pushed += r.pushed + r.deleted;
        conflicts += r.conflicts.len();
    }
    Ok((pulled, pushed, conflicts))
}
