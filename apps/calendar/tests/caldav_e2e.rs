// SPDX-License-Identifier: GPL-3.0-only
//! End-to-end CalDAV host integration tests for Dreamroot Calendar:
//! - Principal -> calendar-home-set discovery (`PROPFIND`)
//! - `REPORT calendar-query` & `REPORT sync-collection` incremental sync
//! - Offline create/modify/delete queued in `events.txt` across restarts -> synced online
//! - `PUT`/`DELETE` `412 Precondition Failed` ETag conflict resolution via `CalDavSyncEngine`
//! - Rule 1 upgraded-machine `events.txt` + `dav.txt` fixture preservation
use calendar::caldav_sync::{CalDavSyncEngine, ConflictPolicy};
use calendar::dav::{pending_queue, sync_all_calendars, sync_calendar_with_policy};
use sex_calendar::{ics, Calendar, Date, Event, SyncState};
use sex_dav::{xml, DavAccount, DavResponse, DavTransport, Error, FileAccount};
use std::collections::BTreeMap;

#[derive(Default)]
struct MockCalDavServer {
    items: BTreeMap<String, (u32, String)>,
    log: Vec<(u32, String, bool)>,
    version: u32,
    principal: String,
    home_set: String,
    collection: String,
    offline: bool,
    requests: Vec<String>,
}

impl MockCalDavServer {
    fn new(principal: &str, home_set: &str, collection: &str) -> Self {
        Self {
            principal: principal.into(),
            home_set: home_set.into(),
            collection: collection.into(),
            ..Default::default()
        }
    }
    fn etag(n: u32) -> String {
        format!("\"cal-e{n}\"")
    }
    fn put_server(&mut self, name: &str, data: &str) {
        self.version += 1;
        let path = format!("{}{name}", self.collection);
        self.items.insert(path.clone(), (self.version, data.into()));
        self.log.push((self.version, path, false));
    }
    fn delete_server(&mut self, name: &str) {
        self.version += 1;
        let path = format!("{}{name}", self.collection);
        self.items.remove(&path);
        self.log.push((self.version, path, true));
    }
    fn ms(&self, inner: &str, with_token: bool) -> DavResponse {
        let tok = if with_token {
            format!("<d:sync-token>http://cal.example/sync/{}</d:sync-token>", self.version)
        } else {
            String::new()
        };
        DavResponse {
            status: 207,
            etag: None,
            body: format!(
                "<?xml version=\"1.0\"?><d:multistatus xmlns:d=\"DAV:\" xmlns:cs=\"http://calendarserver.org/ns/\" xmlns:c=\"urn:ietf:params:xml:ns:caldav\">{inner}{tok}</d:multistatus>"
            )
            .into_bytes(),
        }
    }
    fn item_resp(&self, path: &str, (ver, data): &(u32, String)) -> String {
        format!(
            "<d:response><d:href>{path}</d:href><d:propstat><d:prop><d:getetag>{}</d:getetag><c:calendar-data><![CDATA[{data}]]></c:calendar-data></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>",
            xml::escape(&Self::etag(*ver))
        )
    }
}

impl DavTransport for MockCalDavServer {
    fn request(
        &mut self,
        method: &str,
        path: &str,
        _ct: &str,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> Result<DavResponse, Error> {
        if self.offline {
            return Err(Error::Transport(1));
        }
        let h = |name: &str| {
            headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(name))
                .map(|(_, v)| v.to_string())
        };
        let body = String::from_utf8_lossy(body).into_owned();
        let path = sex_dav::unpercent(path);
        self.requests.push(format!("{method} {path}"));
        match method {
            "PROPFIND" if path == "/dav/" && h("Depth").as_deref() == Some("1") => {
                // Force principal -> calendar-home-set fallback discovery.
                let root = "<d:response><d:href>/dav/</d:href><d:propstat><d:prop><d:resourcetype><d:collection/></d:resourcetype></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>";
                Ok(self.ms(root, false))
            }
            "PROPFIND" if path == "/dav/" && h("Depth").as_deref() == Some("0") => {
                let inner = format!(
                    "<d:response><d:href>/dav/</d:href><d:propstat><d:prop><d:current-user-principal><d:href>{}</d:href></d:current-user-principal></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>",
                    self.principal
                );
                Ok(self.ms(&inner, false))
            }
            "PROPFIND" if path == self.principal => {
                let inner = format!(
                    "<d:response><d:href>{}</d:href><d:propstat><d:prop><c:calendar-home-set><d:href>{}</d:href></c:calendar-home-set></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>",
                    self.principal, self.home_set
                );
                Ok(self.ms(&inner, false))
            }
            "PROPFIND" if path == self.home_set && h("Depth").as_deref() == Some("1") => {
                let inner = format!(
                    "<d:response><d:href>{}</d:href><d:propstat><d:prop><d:resourcetype><d:collection/><c:calendar/></d:resourcetype><d:displayname>Work</d:displayname></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>",
                    self.collection
                );
                Ok(self.ms(&inner, false))
            }
            "PROPFIND" if path == self.collection => {
                let inner = format!(
                    "<d:response><d:href>{}</d:href><d:propstat><d:prop><cs:getctag>ctag-{}</cs:getctag><d:sync-token>http://cal.example/sync/{}</d:sync-token></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>",
                    self.collection, self.version, self.version
                );
                Ok(self.ms(&inner, false))
            }
            "REPORT" if body.contains("sync-collection") => {
                let since: u32 = body
                    .split("sync/")
                    .nth(1)
                    .and_then(|s| s.split('<').next())
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                let mut inner = String::new();
                let mut seen = Vec::new();
                for (ver, p, removed) in self.log.iter().rev() {
                    if *ver <= since || seen.contains(p) {
                        continue;
                    }
                    seen.push(p.clone());
                    if *removed {
                        inner.push_str(&format!(
                            "<d:response><d:href>{p}</d:href><d:status>HTTP/1.1 404 Not Found</d:status></d:response>"
                        ));
                    } else if let Some(it) = self.items.get(p) {
                        inner.push_str(&self.item_resp(p, it));
                    }
                }
                Ok(self.ms(&inner, true))
            }
            "REPORT" if body.contains("calendar-query") => {
                let inner: String = self
                    .items
                    .iter()
                    .map(|(p, it)| self.item_resp(p, it))
                    .collect();
                Ok(self.ms(&inner, false))
            }
            "GET" => Ok(match self.items.get(&path) {
                Some((v, d)) => DavResponse {
                    status: 200,
                    etag: Some(Self::etag(*v)),
                    body: d.as_bytes().to_vec(),
                },
                None => DavResponse { status: 404, ..Default::default() },
            }),
            "PUT" => {
                let cur = self.items.get(&path).map(|(v, _)| Self::etag(*v));
                if h("If-None-Match").is_some() && cur.is_some() {
                    return Ok(DavResponse { status: 412, ..Default::default() });
                }
                if let Some(m) = h("If-Match") {
                    if cur.as_deref() != Some(m.as_str()) {
                        return Ok(DavResponse { status: 412, ..Default::default() });
                    }
                }
                let name = path.strip_prefix(&self.collection).unwrap().to_string();
                self.put_server(&name, &body);
                Ok(DavResponse {
                    status: if cur.is_some() { 204 } else { 201 },
                    etag: Some(Self::etag(self.version)),
                    body: Vec::new(),
                })
            }
            "DELETE" => {
                let Some(cur) = self.items.get(&path).map(|(v, _)| Self::etag(*v)) else {
                    return Ok(DavResponse { status: 404, ..Default::default() });
                };
                if let Some(m) = h("If-Match") {
                    if cur != m {
                        return Ok(DavResponse { status: 412, ..Default::default() });
                    }
                }
                let name = path.strip_prefix(&self.collection).unwrap().to_string();
                self.delete_server(&name);
                Ok(DavResponse { status: 204, ..Default::default() })
            }
            _ => Ok(DavResponse { status: 405, ..Default::default() }),
        }
    }
}

fn sample_ics(uid: &str, title: &str, day: &str) -> String {
    format!(
        "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nBEGIN:VEVENT\r\nUID:{uid}\r\nDTSTART:{day}T090000Z\r\nDTEND:{day}T100000Z\r\nSUMMARY:{title}\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n"
    )
}

#[test]
fn caldav_principal_discovery_offline_queue_restart_and_conflict_e2e() {
    let mut srv = MockCalDavServer::new(
        "/dav/principals/alice/",
        "/dav/calendars/alice/",
        "/dav/calendars/alice/work/",
    );
    srv.put_server("standup.ics", &sample_ics("standup@srv", "Morning Standup", "20261220"));
    srv.put_server("lunch.ics", &sample_ics("lunch@srv", "Team Lunch", "20261221"));

    let mut cal = Calendar::default();
    let (pulled, pushed, conflicts) =
        sync_all_calendars(&mut srv, &mut cal, "/dav/", "20261218T120000Z").unwrap();
    assert_eq!((pulled, pushed, conflicts), (2, 0, 0));
    assert!(srv.requests.iter().any(|r| r == "PROPFIND /dav/principals/alice/"));
    assert!(srv.requests.iter().any(|r| r == "REPORT /dav/calendars/alice/work/"));
    let work_id = cal.calendars.iter().find(|c| c.url == "/dav/calendars/alice/work/").unwrap().id;

    // Go offline: create one event, modify one, delete one.
    srv.offline = true;
    let mut new_ev = Event::all_day(Date::new(2026, 12, 22).unwrap(), "Offline Review");
    new_ev.uid = "offline-new@dreamroot".into();
    new_ev.calendar = work_id;
    new_ev.state = SyncState::New;
    cal.events.push(new_ev);

    let standup_idx = cal.events.iter().position(|e| e.uid == "standup@srv").unwrap();
    cal.events[standup_idx].title = "Updated Standup".into();
    cal.events[standup_idx].state = SyncState::Modified;

    let lunch_idx = cal.events.iter().position(|e| e.uid == "lunch@srv").unwrap();
    cal.events[lunch_idx].state = SyncState::Deleted;

    let q = pending_queue(&cal, Some(work_id));
    assert_eq!((q.new, q.modified, q.deleted, q.total()), (1, 1, 1, 3));
    assert!(sync_all_calendars(&mut srv, &mut cal, "/dav/", "20261218T120500Z").is_err());

    // Simulate app restart via events.txt persistence: offline queue survives intact!
    let saved = cal.serialize();
    let mut cal = Calendar::parse(&saved);
    let q_reloaded = pending_queue(&cal, Some(work_id));
    assert_eq!(q_reloaded, q);

    // Come back online AND have server concurrently update standup.ics (412 / conflict).
    srv.offline = false;
    srv.put_server("standup.ics", &sample_ics("standup@srv", "Server Standup v2", "20261220"));

    let out = sync_calendar_with_policy(
        &mut srv,
        &mut cal,
        work_id,
        "20261218T121000Z",
        ConflictPolicy::DuplicateBoth,
    )
    .unwrap();
    assert_eq!(out.report.pushed, 1); // offline-new pushed
    assert_eq!(out.report.deleted, 1); // lunch deleted on server
    assert_eq!(out.report.conflicts.len(), 1); // standup conflicted, server won
    assert_eq!(out.resolved_conflicts.len(), 1);
    assert!(out.resolved_conflicts[0].contains("Updated Standup (Conflict)"));
    assert_eq!(pending_queue(&cal, Some(work_id)).total(), 0);
    assert!(srv.items.contains_key("/dav/calendars/alice/work/offline-new@dreamroot.ics"));
    assert!(!srv.items.contains_key("/dav/calendars/alice/work/lunch.ics"));

    // Incremental sync-collection pulls new server event without full calendar-query.
    srv.put_server("retro.ics", &sample_ics("retro@srv", "Sprint Retro", "20261223"));
    let out2 = sync_calendar_with_policy(
        &mut srv,
        &mut cal,
        work_id,
        "20261218T121500Z",
        ConflictPolicy::KeepNewest,
    )
    .unwrap();
    assert!(out2.report.incremental);
    assert_eq!(out2.report.pulled, 1);
    assert!(cal.events.iter().any(|e| e.uid == "retro@srv" && e.title == "Sprint Retro"));
    let _ = CalDavSyncEngine::new(ConflictPolicy::KeepNewest);
}

#[test]
fn rule1_upgraded_machine_calendar_and_dav_configs_preserved() {
    let legacy_events = "# sex-calendar 1\n\
        !cal\t0\tPersonal\t3574E8\t1\t\t\t\n\
        !cal\t1\tHome\t2F9E66\t1\t/dav/calendars/alice/home/\tctag-9\thttp://x/sync/9\n\
        2026-11-20\t09:00-10:00\tZ\t1\t-\tLegacy Meeting\tRoom 1\tuid=legacy-1@x\tcal=1\thref=/dav/calendars/alice/home/legacy-1.ics\tetag=\"e9\"\n";
    let parsed = Calendar::parse(legacy_events);
    assert_eq!(parsed.calendars.len(), 2);
    assert_eq!(parsed.events.len(), 1);
    assert_eq!(parsed.events[0].title, "Legacy Meeting");
    assert_eq!(parsed.events[0].etag, "\"e9\"");
    assert_eq!(Calendar::parse(&parsed.serialize()), parsed);

    let legacy_dav = FileAccount::parse(
        "url=http://10.0.2.2:8080/dav/calendars/alice/\nuser=alice\npassword=wonderland\nemail=alice@example.org\n",
    )
    .unwrap();
    assert!(legacy_dav.keychain_entry().is_none());
    assert!(legacy_dav.auth_header().unwrap().starts_with("Basic "));

    let kc_dav = FileAccount::parse(
        "url=https://dav.example.org/dav/\nuser=alice\nentry=calendar.dav.alice\nemail=alice@example.org\n",
    )
    .unwrap();
    assert_eq!(kc_dav.keychain_entry(), Some("calendar.dav.alice"));
    assert_eq!(kc_dav.auth_header().as_deref(), Some("Basic {{secret calendar.dav.alice base64}}"));

    let _ = ics::export([], None, "20261218T000000Z");
}
