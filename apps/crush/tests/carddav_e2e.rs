// SPDX-License-Identifier: GPL-3.0-only
//! End-to-end CardDAV host integration tests for Crush Contacts:
//! - Principal -> addressbook-home-set discovery (`PROPFIND`)
//! - `REPORT addressbook-query` & `REPORT sync-collection` incremental sync
//! - vCard 3.0 and vCard 4.0 round-trip
//! - Offline create/modify/delete queued in `contacts.vcf` across restarts -> synced online
//! - `412 Precondition Failed` ETag conflict resolution (server wins + local conflict note)
//! - Rule 1 upgraded-machine `contacts.vcf` + `dav.txt` fixture preservation
use crush::sync::{pending_queue, sync_book};
use sex_dav::{xml, DavAccount, DavResponse, DavTransport, Error, FileAccount};
use sex_vcard::{Book, Contact, SyncState, Typed};
use std::collections::BTreeMap;

#[derive(Default)]
struct MockCardDavServer {
    items: BTreeMap<String, (u32, String)>,
    log: Vec<(u32, String, bool)>,
    version: u32,
    principal: String,
    home_set: String,
    collection: String,
    offline: bool,
    requests: Vec<String>,
}

impl MockCardDavServer {
    fn new(principal: &str, home_set: &str, collection: &str) -> Self {
        Self {
            principal: principal.into(),
            home_set: home_set.into(),
            collection: collection.into(),
            ..Default::default()
        }
    }
    fn etag(n: u32) -> String {
        format!("\"ab-e{n}\"")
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
            format!("<d:sync-token>http://ab.example/sync/{}</d:sync-token>", self.version)
        } else {
            String::new()
        };
        DavResponse {
            status: 207,
            etag: None,
            body: format!(
                "<?xml version=\"1.0\"?><d:multistatus xmlns:d=\"DAV:\" xmlns:cs=\"http://calendarserver.org/ns/\" xmlns:c=\"urn:ietf:params:xml:ns:carddav\">{inner}{tok}</d:multistatus>"
            )
            .into_bytes(),
        }
    }
    fn item_resp(&self, path: &str, (ver, data): &(u32, String)) -> String {
        format!(
            "<d:response><d:href>{path}</d:href><d:propstat><d:prop><d:getetag>{}</d:getetag><c:address-data><![CDATA[{data}]]></c:address-data></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>",
            xml::escape(&Self::etag(*ver))
        )
    }
}

impl DavTransport for MockCardDavServer {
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
                    "<d:response><d:href>{}</d:href><d:propstat><d:prop><c:addressbook-home-set><d:href>{}</d:href></c:addressbook-home-set></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>",
                    self.principal, self.home_set
                );
                Ok(self.ms(&inner, false))
            }
            "PROPFIND" if path == self.home_set && h("Depth").as_deref() == Some("1") => {
                let inner = format!(
                    "<d:response><d:href>{}</d:href><d:propstat><d:prop><d:resourcetype><d:collection/><c:addressbook/></d:resourcetype><d:displayname>Contacts</d:displayname></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>",
                    self.collection
                );
                Ok(self.ms(&inner, false))
            }
            "PROPFIND" if path == self.collection => {
                let inner = format!(
                    "<d:response><d:href>{}</d:href><d:propstat><d:prop><cs:getctag>ab-ctag-{}</cs:getctag><d:sync-token>http://ab.example/sync/{}</d:sync-token></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>",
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
            "REPORT" if body.contains("addressbook-query") => {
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

fn vcard3(uid: &str, name: &str, email: &str) -> String {
    format!("BEGIN:VCARD\r\nVERSION:3.0\r\nUID:{uid}\r\nFN:{name}\r\nN:{name};;;;\r\nEMAIL;TYPE=WORK:{email}\r\nEND:VCARD\r\n")
}

fn vcard4(uid: &str, name: &str, email: &str) -> String {
    format!("BEGIN:VCARD\r\nVERSION:4.0\r\nUID:{uid}\r\nFN:{name}\r\nEMAIL;TYPE=work:{email}\r\nEND:VCARD\r\n")
}

#[test]
fn carddav_discovery_vcard3_and_4_offline_queue_and_conflict_e2e() {
    let mut srv = MockCardDavServer::new(
        "/dav/principals/alice/",
        "/dav/addressbooks/alice/",
        "/dav/addressbooks/alice/default/",
    );
    srv.put_server("ada.vcf", &vcard3("ada@srv", "Ada Lovelace", "ada@engines.example"));
    srv.put_server("grace.vcf", &vcard4("grace@srv", "Grace Hopper", "grace@navy.example"));

    let mut book = Book::default();
    let out = sync_book(&mut srv, "/dav/", &mut book).unwrap();
    assert_eq!(out.discovered_books, Some(1));
    assert_eq!(out.report.pulled, 2);
    assert_eq!(book.contacts.len(), 2);
    assert!(srv.requests.iter().any(|r| r == "PROPFIND /dav/principals/alice/"));
    assert!(srv.requests.iter().any(|r| r == "REPORT /dav/addressbooks/alice/default/"));

    // Go offline: create a vCard 4 contact, edit Ada (vCard 3), delete Grace.
    srv.offline = true;
    let mut rosalind = Contact::new("Rosalind Franklin");
    rosalind.uid = "rosalind@crush".into();
    rosalind.emails.push(Typed::new("work", "rosalind@kings.example"));
    rosalind.state = SyncState::New;
    book.contacts.push(rosalind);

    let ada_i = book.contacts.iter().position(|c| c.uid == "ada@srv").unwrap();
    book.contacts[ada_i].org = "Analytical Engines Ltd".into();
    book.contacts[ada_i].touch();

    let grace_i = book.contacts.iter().position(|c| c.uid == "grace@srv").unwrap();
    book.contacts[grace_i].state = SyncState::Deleted;

    let q = pending_queue(&book);
    assert_eq!((q.new, q.modified, q.deleted, q.total()), (1, 1, 1, 3));
    assert!(sync_book(&mut srv, "/dav/", &mut book).is_err());

    // Persist contacts.vcf across restart; offline queue survives intact!
    let saved = book.serialize();
    let mut book = Book::parse(&saved);
    assert_eq!(pending_queue(&book), q);

    // Come back online while server concurrently updates Ada (412 conflict).
    srv.offline = false;
    srv.put_server("ada.vcf", &vcard3("ada@srv", "Ada King-Noel", "ada@lovelace.example"));

    let out2 = sync_book(&mut srv, "/dav/", &mut book).unwrap();
    assert_eq!(out2.report.pushed, 1); // Rosalind pushed
    assert_eq!(out2.report.deleted, 1); // Grace deleted on server
    assert_eq!(out2.report.conflicts.len(), 1); // Ada conflicted -> server wins + local note
    assert_eq!(pending_queue(&book).total(), 0);
    assert!(srv.items.contains_key("/dav/addressbooks/alice/default/rosalind@crush.vcf"));
    assert!(!srv.items.contains_key("/dav/addressbooks/alice/default/grace.vcf"));
    assert!(book.contacts.iter().any(|c| c.name == "Ada King-Noel" && c.version == 3));
    assert!(book.contacts.iter().any(|c| c.name.starts_with("Conflict:") && c.uid.ends_with("-conflict")));

    // Incremental sync-collection pulls a new card from the server.
    srv.put_server("alan.vcf", &vcard4("alan@srv", "Alan Turing", "alan@bletchley.example"));
    let out3 = sync_book(&mut srv, "/dav/", &mut book).unwrap();
    assert!(out3.report.incremental);
    assert_eq!(out3.report.pulled, 1);
    assert!(book.contacts.iter().any(|c| c.uid == "alan@srv" && c.version == 4));
}

#[test]
fn rule1_upgraded_machine_contacts_and_dav_configs_preserved() {
    let legacy_vcf = "# url=/dav/addressbooks/alice/contacts/\r\n\
        # ctag=c4\r\n\
        # sync-token=http://x/sync/4\r\n\
        BEGIN:VCARD\r\nVERSION:3.0\r\nUID:legacy@crush\r\nFN:Legacy Contact\r\nN:Contact;Legacy;;;\r\nX-SEXOS-HREF:/dav/addressbooks/alice/contacts/legacy.vcf\r\nX-SEXOS-ETAG:\"e4\"\r\nEND:VCARD\r\n";
    let parsed = Book::parse(legacy_vcf);
    assert_eq!(parsed.url, "/dav/addressbooks/alice/contacts/");
    assert_eq!(parsed.ctag, "c4");
    assert_eq!(parsed.contacts.len(), 1);
    assert_eq!(parsed.contacts[0].etag, "\"e4\"");
    assert_eq!(parsed.contacts[0].state, SyncState::Clean);

    let legacy_dav = FileAccount::parse(
        "url=http://10.0.2.2:8080/dav/addressbooks/alice/\nuser=alice\npassword=wonderland\nemail=alice@example.org\n",
    )
    .unwrap();
    assert!(legacy_dav.keychain_entry().is_none());
    assert!(legacy_dav.auth_header().unwrap().starts_with("Basic "));
}
