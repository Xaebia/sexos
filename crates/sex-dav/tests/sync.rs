// SPDX-License-Identifier: GPL-3.0-only
//! The XML reader, the request bodies and two-way sync against a small in-memory
//! CalDAV/CardDAV server that keeps ctags, etags and sync-tokens the way real ones do.
use sex_dav::dav::{self, Kind};
use sex_dav::sync::{self, Collection, Item, State};
use sex_dav::{xml, DavAccount, DavResponse, DavTransport, Error, FileAccount};
use std::collections::BTreeMap;

#[derive(Default)]
struct Server {
    /// path → (etag number, data)
    items: BTreeMap<String, (u32, String)>,
    /// Every change: (sync-token number, path, removed).
    log: Vec<(u32, String, bool)>,
    version: u32,
    collection: String,
    supports_sync: bool,
    requests: Vec<String>,
}

fn tag(n: u32) -> String { format!("\"e{n}\"") }

impl Server {
    fn new(collection: &str, supports_sync: bool) -> Server { Server { collection: collection.into(), supports_sync, ..Default::default() } }
    fn put_here(&mut self, name: &str, data: &str) {
        self.version += 1;
        let path = format!("{}{name}", self.collection);
        self.items.insert(path.clone(), (self.version, data.into()));
        self.log.push((self.version, path, false));
    }
    fn delete_here(&mut self, name: &str) {
        self.version += 1;
        let path = format!("{}{name}", self.collection);
        self.items.remove(&path);
        self.log.push((self.version, path, true));
    }
    fn response(&self, path: &str, props: &str) -> String { format!("<d:response><d:href>{}</d:href><d:propstat><d:prop>{props}</d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>", path.replace('@', "%40")) }
    fn ms(&self, inner: &str, token: bool) -> DavResponse {
        let t = if token { format!("<d:sync-token>http://x/sync/{}</d:sync-token>", self.version) } else { String::new() };
        DavResponse { status: 207, etag: None, body: format!("<?xml version=\"1.0\"?>\n<d:multistatus xmlns:d=\"DAV:\" xmlns:cs=\"http://calendarserver.org/ns/\" xmlns:c=\"urn:ietf:params:xml:ns:caldav\">{inner}{t}</d:multistatus>").into_bytes() }
    }
    fn data(&self, (n, d): &(u32, String)) -> String { format!("<d:getetag>{}</d:getetag><c:calendar-data><![CDATA[{d}]]></c:calendar-data>", xml::escape(&tag(*n))) }
}

impl DavTransport for Server {
    fn request(&mut self, method: &str, path: &str, _ct: &str, headers: &[(&str, &str)], body: &[u8]) -> Result<DavResponse, Error> {
        let h = |n: &str| headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(n)).map(|(_, v)| v.to_string());
        let body = String::from_utf8_lossy(body).into_owned();
        self.requests.push(format!("{method} {path}"));
        let path = sex_dav::unpercent(path);
        match method {
            "PROPFIND" if h("Depth").as_deref() == Some("1") => {
                let me = self.response("/dav/", "<d:resourcetype><d:collection/></d:resourcetype>");
                let cal = self.response(&self.collection, "<d:resourcetype><d:collection/><c:calendar/></d:resourcetype><d:displayname>Home &amp; work</d:displayname><x:calendar-color xmlns:x=\"http://apple.com/ns/ical/\">#3574E8FF</x:calendar-color>");
                Ok(self.ms(&(me + &cal), false))
            }
            "PROPFIND" => {
                let token = if self.supports_sync { format!("<d:sync-token>http://x/sync/{}</d:sync-token>", self.version) } else { String::new() };
                let inner = self.response(&self.collection, &format!("<cs:getctag>c{}</cs:getctag>{token}", self.version));
                Ok(self.ms(&inner, false))
            }
            "REPORT" if body.contains("sync-collection") => {
                if !self.supports_sync { return Ok(DavResponse { status: 501, ..Default::default() }); }
                let from: u32 = body.split("sync/").nth(1).and_then(|s| s.split('<').next()).and_then(|s| s.parse().ok()).unwrap_or(0);
                let mut inner = String::new();
                let mut done = Vec::new();
                for (v, p, removed) in self.log.iter().rev() {
                    if *v <= from || done.contains(p) { continue; }
                    done.push(p.clone());
                    if *removed { inner += &format!("<d:response><d:href>{p}</d:href><d:status>HTTP/1.1 404 Not Found</d:status></d:response>"); }
                    else if let Some(it) = self.items.get(p) { inner += &self.response(p, &self.data(it)); }
                }
                Ok(self.ms(&inner, true))
            }
            "REPORT" => {
                let inner: String = self.items.iter().map(|(p, it)| self.response(p, &self.data(it))).collect();
                Ok(self.ms(&inner, false))
            }
            "GET" => Ok(match self.items.get(&path) {
                Some((n, d)) => DavResponse { status: 200, etag: Some(tag(*n)), body: d.clone().into_bytes() },
                None => DavResponse { status: 404, ..Default::default() },
            }),
            "PUT" => {
                let current = self.items.get(&path).map(|(n, _)| tag(*n));
                if h("If-None-Match").is_some() && current.is_some() { return Ok(DavResponse { status: 412, ..Default::default() }); }
                if let Some(m) = h("If-Match") { if current.as_deref() != Some(m.as_str()) { return Ok(DavResponse { status: 412, ..Default::default() }); } }
                let name = path.strip_prefix(&self.collection).unwrap().to_string();
                self.put_here(&name, &body);
                Ok(DavResponse { status: if current.is_some() { 204 } else { 201 }, etag: Some(tag(self.version)), body: Vec::new() })
            }
            "DELETE" => {
                let current = self.items.get(&path).map(|(n, _)| tag(*n));
                let Some(cur) = current else { return Ok(DavResponse { status: 404, ..Default::default() }) };
                if let Some(m) = h("If-Match") { if cur != m { return Ok(DavResponse { status: 412, ..Default::default() }); } }
                let name = path.strip_prefix(&self.collection).unwrap().to_string();
                self.delete_here(&name);
                Ok(DavResponse { status: 204, ..Default::default() })
            }
            _ => Ok(DavResponse { status: 405, ..Default::default() }),
        }
    }
}

fn ev(uid: &str, title: &str) -> String { format!("BEGIN:VCALENDAR\r\nVERSION:2.0\r\nBEGIN:VEVENT\r\nUID:{uid}\r\nDTSTART:20261120T090000Z\r\nSUMMARY:{title}\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n") }
fn titles(items: &[Item]) -> Vec<String> {
    let mut t: Vec<String> = items.iter().map(|i| i.data.split("SUMMARY:").nth(1).unwrap().split('\r').next().unwrap().to_string()).collect();
    t.sort();
    t
}

fn both_ways(supports_sync: bool) {
    let mut s = Server::new("/dav/cal/me@x/home/", supports_sync);
    s.put_here("a.ics", &ev("a", "From server"));
    let found = sync::discover(&mut s, "/dav/", Kind::Calendar).unwrap();
    assert_eq!(found, [sync::Found { path: "/dav/cal/me@x/home/".into(), name: "Home & work".into(), color: Some(0x3574E8) }]);
    let mut col = Collection { path: found[0].path.clone(), ..Default::default() };
    let mut items = vec![Item::new("b@here", ev("b@here", "Made here"))];
    let r = sync::sync(&mut s, Kind::Calendar, &mut col, &mut items).unwrap();
    assert_eq!((r.pulled, r.pushed, r.incremental), (1, 1, false));
    assert_eq!(titles(&items), ["From server", "Made here"]);
    assert!(items.iter().all(|i| i.state == State::Clean && !i.etag.is_empty()));
    assert_eq!(items[0].uid, "b@here");
    assert_eq!(s.items.get("/dav/cal/me@x/home/b@here.ics").unwrap().1, ev("b@here", "Made here"));
    // Nothing new on either side: one PROPFIND and done (once the ctag is settled).
    sync::sync(&mut s, Kind::Calendar, &mut col, &mut items).unwrap();
    let n = s.requests.len();
    assert!(sync::sync(&mut s, Kind::Calendar, &mut col, &mut items).unwrap().unchanged);
    assert_eq!(s.requests.len(), n + 1);
    // A change and a removal on the server come down.
    s.put_here("a.ics", &ev("a", "Changed on server"));
    s.put_here("c.ics", &ev("c", "Third"));
    s.delete_here("b@here.ics");
    let r = sync::sync(&mut s, Kind::Calendar, &mut col, &mut items).unwrap();
    assert_eq!((r.pulled, r.removed, r.incremental), (2, 1, supports_sync));
    assert_eq!(titles(&items), ["Changed on server", "Third"]);
    // Changed here and there: the server wins, ours comes back as a conflict note.
    let a = items.iter().position(|i| i.uid == "a").unwrap();
    items[a].data = ev("a", "Changed here");
    items[a].state = State::Modified;
    s.put_here("a.ics", &ev("a", "Changed there"));
    let r = sync::sync(&mut s, Kind::Calendar, &mut col, &mut items).unwrap();
    assert_eq!(r.conflicts, [ev("a", "Changed here")]);
    assert_eq!(titles(&items), ["Changed there", "Third"]);
    // A change here alone goes up with If-Match; a removal here is deleted there.
    let c = items.iter().position(|i| i.uid == "c").unwrap();
    items[c].data = ev("c", "Third, edited");
    items[c].state = State::Modified;
    let a = items.iter().position(|i| i.uid == "a").unwrap();
    items[a].state = State::Deleted;
    let r = sync::sync(&mut s, Kind::Calendar, &mut col, &mut items).unwrap();
    assert_eq!((r.pushed, r.deleted, r.conflicts.len()), (1, 1, 0));
    assert_eq!(s.items.keys().collect::<Vec<_>>(), ["/dav/cal/me@x/home/c.ics"]);
    assert_eq!(titles(&items), ["Third, edited"]);
}

#[test]
fn sync_both_ways_with_sync_token() { both_ways(true); }
#[test]
fn sync_both_ways_with_ctag_and_full_queries() { both_ways(false); }

#[test]
fn push_conflict_412_keeps_note() {
    let mut s = Server::new("/c/", false);
    s.put_here("x.ics", &ev("x", "One"));
    let mut col = Collection { path: "/c/".into(), ..Default::default() };
    let mut items = Vec::new();
    sync::sync(&mut s, Kind::Calendar, &mut col, &mut items).unwrap();
    // The server changes without its ctag moving (a lazy server); our If-Match fails.
    s.items.get_mut("/c/x.ics").unwrap().0 = 99;
    s.items.get_mut("/c/x.ics").unwrap().1 = ev("x", "Server's");
    col.ctag = format!("c{}", s.version);
    items[0].data = ev("x", "Ours");
    items[0].state = State::Modified;
    let r = sync::sync(&mut s, Kind::Calendar, &mut col, &mut items).unwrap();
    assert_eq!((r.pushed, r.conflicts.clone()), (0, vec![ev("x", "Ours")]));
    assert_eq!((titles(&items), items[0].state, items[0].etag.as_str()), (vec!["Server's".to_string()], State::Clean, "\"e99\""));
}

#[test]
fn xml_reader() {
    let doc = xml::parse("<?xml version='1.0'?><!-- hi --><a:x xmlns:a=\"urn:a\" xmlns=\"urn:d\"><y k='v &amp; w'>t&lt;1&#x41;&#66;</y><a:z/><![CDATA[<raw>]]></a:x>").unwrap();
    assert!(doc.is("urn:a", "x"));
    let y = doc.child("urn:d", "y").unwrap();
    assert_eq!((y.text().as_str(), y.attrs[0].1.as_str()), ("t<1AB", "v & w"));
    assert!(doc.child("urn:a", "z").is_some());
    assert_eq!(doc.text(), "t<1AB<raw>");
    assert_eq!(xml::parse("<a><b></a></b>"), Err(xml::Error::Unbalanced));
    assert_eq!(xml::parse("<!DOCTYPE x [<!ENTITY e 'boom'>]><x>&e;</x>"), Err(xml::Error::Doctype));
    assert_eq!(xml::parse("<p:x/>"), Err(xml::Error::Syntax));
    assert_eq!(xml::parse("<x>&bogus;</x>"), Err(xml::Error::Syntax));
    let deep = "<a>".repeat(100) + &"</a>".repeat(100);
    assert_eq!(xml::parse(&deep), Err(xml::Error::TooDeep));
}

#[test]
fn bodies_and_multistatus() {
    for body in [dav::propfind_state(), dav::propfind_collections(), dav::query(Kind::Calendar), dav::query(Kind::Contacts), dav::sync_collection(Kind::Contacts, "t<1>")] {
        xml::parse(&body).unwrap();
    }
    assert!(dav::query(Kind::Contacts).contains("addressbook-query") && dav::sync_collection(Kind::Contacts, "t<1>").contains("t&lt;1&gt;"));
    let ms = dav::parse_multistatus(r#"<multistatus xmlns="DAV:" xmlns:C="urn:ietf:params:xml:ns:carddav">
      <response><href>/ab/a%20b.vcf</href><propstat><prop><getetag>"1"</getetag><C:address-data>BEGIN:VCARD&#13;
UID:1&#13;
END:VCARD&#13;
</C:address-data></prop><status>HTTP/1.1 200 OK</status></propstat>
      <propstat><prop><displayname/></prop><status>HTTP/1.1 404 Not Found</status></propstat></response>
      <response><href>/ab/gone.vcf</href><status>HTTP/1.1 404 Not Found</status></response>
      <sync-token>tok-2</sync-token></multistatus>"#).unwrap();
    assert_eq!(ms.sync_token.as_deref(), Some("tok-2"));
    assert_eq!((ms.responses[0].href.as_str(), ms.responses[0].status, ms.responses[0].etag.as_deref(), ms.responses[0].display_name.as_deref()), ("/ab/a b.vcf", 200, Some("\"1\""), None));
    assert_eq!(sync::find_uid(ms.responses[0].data.as_deref().unwrap()), "1");
    assert_eq!(ms.responses[1].status, 404);
}

#[test]
fn accounts_and_addresses() {
    let a = FileAccount::parse("# mine\nurl=http://10.0.2.2:8080/dav/\nuser=Aladdin\npassword=open sesame\nemail=me@x\n").unwrap();
    assert_eq!(a.auth_header().as_deref(), Some("Basic QWxhZGRpbjpvcGVuIHNlc2FtZQ=="));
    assert_eq!(a.base_url(), "http://10.0.2.2:8080/dav/");
    assert!(FileAccount::parse("url=ftp://x/").is_none());
    assert_eq!(sex_dav::split_url("https://h:1/a/b"), Some(("https://h:1", "/a/b")));
    assert_eq!(sex_dav::split_url("http://h"), Some(("http://h", "/")));
    assert_eq!(sex_dav::resolve("/a/b/", "c.ics"), "/a/b/c.ics");
    assert_eq!(sex_dav::resolve("/a/b/", "http://h/x/"), "/x/");
    assert_eq!(sex_dav::resource_name("a b/c@d", ".vcf"), "a_b_c@d.vcf");
    assert_eq!(sex_dav::base64(b"ab"), "YWI=");
    assert_eq!(sync::find_uid("BEGIN:VEVENT\r\nUID:abc\r\n def\r\nEND:VEVENT"), "abcdef");
}

#[test]
fn a_colour_with_multibyte_text_is_refused_not_a_panic() {
    // Found by fuzz_dav: six bytes long, but byte 6 falls inside a multi-byte character.
    assert_eq!(sex_dav::dav::parse_color("#!!\u{0}\u{0}\u{0}\u{FFFD}"), None);
    assert_eq!(sex_dav::dav::parse_color("#ff8800"), Some(0xff8800));
    assert_eq!(sex_dav::dav::parse_color("#+12345"), None);
    assert_eq!(sex_dav::dav::parse_color("#ff8800ZZ"), None);
    assert_eq!(sex_dav::dav::parse_color("#3574E8FF"), Some(0x3574E8));
}

#[test]
fn percent_decoding_and_path_traversal_edge_cases() {
    // Leading '+' must not be accepted as a hex digit (Rust's from_str_radix pitfall).
    assert_eq!(sex_dav::unpercent("/a/%+a/%+d/%+0.ics"), "/a/%+a/%+d/%+0.ics");
    assert_eq!(sex_dav::unpercent("/a/%40/%20/%zz/%4/%"), "/a/@/ /%zz/%4/%");
    assert_eq!(sex_dav::unpercent("/a/%FF%FE.ics"), "/a/%FF%FE.ics");

    // Dot-segment normalization & protocol-relative collapsing in resolve.
    assert_eq!(sex_dav::resolve("/a/b/", "./c.ics"), "/a/b/c.ics");
    assert_eq!(sex_dav::resolve("/a/b/", "../c.ics"), "/a/c.ics");
    assert_eq!(sex_dav::resolve("/a/b/", "../../../../etc/passwd"), "/etc/passwd");
    assert_eq!(sex_dav::resolve("/a/b/", "/x/./y/../z/"), "/x/z/");
    assert_eq!(sex_dav::resolve("/a/b/", "//evil.com/x/"), "/evil.com/x/");
    assert_eq!(sex_dav::resolve("https://dav.example.org/a/b/", "c.ics"), "/a/b/c.ics");

    // resource_name never yields "." or "..".
    assert_eq!(sex_dav::resource_name(".", ""), "item");
    assert_eq!(sex_dav::resource_name("..", ""), "item");
    assert_eq!(sex_dav::resource_name("...", ".ics"), "item.ics");
    assert_eq!(sex_dav::resource_name("", ".ics"), "item.ics");
}

#[test]
fn account_and_url_injection_rejected() {
    let valid = FileAccount::parse("url=https://dav.example.org/dav/\nentry=calendar.dav.me\n").unwrap();
    assert_eq!(valid.keychain_entry(), Some("calendar.dav.me"));
    assert_eq!(valid.auth_header().as_deref(), Some("Basic {{secret calendar.dav.me base64}}"));

    // CRLF, bare CR, whitespace, template delimiters, and overlong names in entry= are refused.
    assert!(FileAccount::parse("url=https://dav.example.org/dav/\nentry=a\rX-Evil: 1\n").is_none());
    assert!(FileAccount::parse("url=https://dav.example.org/dav/\nentry=a b\n").is_none());
    assert!(FileAccount::parse("url=https://dav.example.org/dav/\nentry=a}}injected\n").is_none());
    let long_entry = "a".repeat(65);
    assert!(FileAccount::parse(&format!("url=https://dav.example.org/dav/\nentry={long_entry}\n")).is_none());

    // Direct struct construction with malicious entry never emits a header.
    let bad = FileAccount { url: "https://dav.example.org/".into(), entry: "ok}}\r\nX-Injected: 1".into(), ..Default::default() };
    assert_eq!(bad.keychain_entry(), None);
    assert_eq!(bad.auth_header(), None);

    // Control characters and bad hosts in split_url / FileAccount::parse are refused.
    assert_eq!(sex_dav::split_url("http://h/a\r\nX-Evil: 1"), None);
    assert_eq!(sex_dav::split_url("http://h evil/a"), None);
    assert_eq!(sex_dav::split_url("http://h?q=1"), None);
    assert!(FileAccount::parse("url=http://h/a HTTP/1.1\n").is_none());
    assert!(FileAccount::parse("url=http://h/a\rX-Evil: 1\n").is_none());
}

#[test]
fn xml_security_bounds_and_escaping() {
    // Namespace URI length cap stops single-tag huge xmlns.
    let huge_ns = format!("<a xmlns=\"{}\"><b/></a>", "a".repeat(xml::MAX_NS_LEN + 1));
    assert_eq!(xml::parse(&huge_ns), Err(xml::Error::TooLarge));

    // Namespace expansion bomb (within MAX_NS_LEN, repeated many times) hits byte budget.
    let bomb = format!("<a xmlns=\"{}\">{}</a>", "a".repeat(2000), "<b/>".repeat(2000));
    assert_eq!(xml::parse(&bomb), Err(xml::Error::TooLarge));

    // Overlapping PI and comment delimiters are rejected.
    assert_eq!(xml::parse("<?><a/>"), Err(xml::Error::Syntax));
    assert_eq!(xml::parse("<!--><a/>"), Err(xml::Error::Syntax));
    assert_eq!(xml::parse("<!---><a/>"), Err(xml::Error::Syntax));

    // Invalid character references (leading '+', NUL, XML-disallowed CTLs) are rejected.
    assert_eq!(xml::parse("<a>&#+65;</a>"), Err(xml::Error::Syntax));
    assert_eq!(xml::parse("<a>&#x+41;</a>"), Err(xml::Error::Syntax));
    assert_eq!(xml::parse("<a>&#0;</a>"), Err(xml::Error::Syntax));
    assert_eq!(xml::parse("<a>&#x1;</a>"), Err(xml::Error::Syntax));

    // Escaping handles single quotes (attribute injection) and strips disallowed XML 1.0 CTLs.
    assert_eq!(xml::escape("a'b\"c<d>&\0\x07\t\n"), "a&apos;b&quot;c&lt;d&gt;&amp;\t\n");
    let attr_doc = format!("<a k='{}'/>", xml::escape("x' injected='1"));
    let parsed = xml::parse(&attr_doc).unwrap();
    assert_eq!(parsed.attrs, vec![("k".into(), "x' injected='1".into())]);
    xml::parse(&dav::sync_collection(Kind::Calendar, "tok</D:sync-token>\0'\"")).unwrap();
}

#[test]
fn crlf_injection_in_dav_paths_and_etags_blocked() {
    // Malicious <getetag> containing CRLF via XML char refs is ignored.
    let ms = dav::parse_multistatus(r#"<multistatus xmlns="DAV:">
      <response><href>/c/a.ics</href><propstat><prop><getetag>"e1"&#13;&#10;X-Evil: 1</getetag></prop><status>HTTP/1.1 200 OK</status></propstat></response>
      <response><href>/c/missing.ics</href><propstat><prop><getetag/></prop><status>HTTP/1.1 404 Not Found</status></propstat></response>
      <response><href>/c/badstatus.ics</href><status>HTTP/1.1 +200 OK</status></response>
    </multistatus>"#).unwrap();
    assert_eq!(ms.responses[0].etag, None);
    assert_eq!(ms.responses[1].status, 200); // the property is missing, not the resource
    assert_eq!(ms.responses[2].status, 200); // status_code rejected "+200" (0) and defaulted

    struct RecordingTransport {
        replies: Vec<DavResponse>,
        seen: Vec<(String, String, Vec<(String, String)>)>,
    }
    impl DavTransport for RecordingTransport {
        fn request(&mut self, method: &str, path: &str, _ct: &str, headers: &[(&str, &str)], _body: &[u8]) -> Result<DavResponse, Error> {
            assert!(!path.contains('\r') && !path.contains('\n'), "CRLF leaked into path: {path:?}");
            for (k, v) in headers {
                assert!(!v.contains('\r') && !v.contains('\n'), "CRLF leaked into header {k}: {v:?}");
            }
            self.seen.push((method.into(), path.into(), headers.iter().map(|(k, v)| ((*k).into(), (*v).into())).collect()));
            Ok(if self.replies.is_empty() { DavResponse { status: 200, ..Default::default() } } else { self.replies.remove(0) })
        }
    }

    // 1. Malicious principal href in discover() must error and never send CRLF request.
    let mut t = RecordingTransport {
        replies: vec![
            DavResponse { status: 207, etag: None, body: b"<d:multistatus xmlns:d='DAV:'><d:response><d:href>/dav/</d:href><d:propstat><d:prop><d:resourcetype><d:collection/></d:resourcetype></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response></d:multistatus>".to_vec() },
            DavResponse { status: 207, etag: None, body: b"<d:multistatus xmlns:d='DAV:'><d:response><d:href>/dav/</d:href><d:propstat><d:prop><d:current-user-principal><d:href>/p%0d%0aX-Evil:%201</d:href></d:current-user-principal></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response></d:multistatus>".to_vec() },
        ],
        seen: Vec::new(),
    };
    assert_eq!(sync::discover(&mut t, "/dav/", Kind::Calendar), Err(Error::Address));
    assert_eq!(t.seen.len(), 2);

    // 2. Malicious href in REPORT response must error without issuing GET.
    let mut t = RecordingTransport {
        replies: vec![
            DavResponse { status: 207, etag: None, body: b"<d:multistatus xmlns:d='DAV:' xmlns:cs='http://calendarserver.org/ns/'><d:response><d:href>/c/</d:href><d:propstat><d:prop><cs:getctag>c1</cs:getctag></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response></d:multistatus>".to_vec() },
            DavResponse { status: 207, etag: None, body: b"<d:multistatus xmlns:d='DAV:'><d:response><d:href>/c/bad%0d%0aHost:%20evil.ics</d:href><d:propstat><d:prop><d:getetag>\"1\"</d:getetag></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response></d:multistatus>".to_vec() },
        ],
        seen: Vec::new(),
    };
    let mut col = Collection { path: "/c/".into(), ..Default::default() };
    let mut items = Vec::new();
    assert_eq!(sync::sync(&mut t, Kind::Calendar, &mut col, &mut items), Err(Error::Address));
    assert_eq!(t.seen.len(), 2);

    // 3. Caller-supplied item with CRLF in etag is rejected before PUT and items are preserved.
    let mut t = RecordingTransport {
        replies: vec![
            DavResponse { status: 207, etag: None, body: b"<d:multistatus xmlns:d='DAV:' xmlns:cs='http://calendarserver.org/ns/'><d:response><d:href>/c/</d:href><d:propstat><d:prop><cs:getctag>c1</cs:getctag></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response></d:multistatus>".to_vec() },
        ],
        seen: Vec::new(),
    };
    let mut col = Collection { path: "/c/".into(), ctag: "c1".into(), sync_token: String::new() };
    let mut items = vec![
        Item { href: "/c/ok.ics".into(), etag: "\"e1\"\r\nX-Injected: 1".into(), uid: "ok".into(), data: ev("ok", "One"), state: State::Modified },
        Item { href: "/c/keep.ics".into(), etag: "\"e2\"".into(), uid: "keep".into(), data: ev("keep", "Two"), state: State::Clean },
    ];
    assert_eq!(sync::sync(&mut t, Kind::Calendar, &mut col, &mut items), Err(Error::Address));
    assert_eq!(items.len(), 2);
}

#[test]
fn sync_percent_equivalents_duplicates_and_status_edge_cases() {
    struct Scripted { replies: Vec<DavResponse>, gets: usize }
    impl DavTransport for Scripted {
        fn request(&mut self, method: &str, _path: &str, _ct: &str, _headers: &[(&str, &str)], _body: &[u8]) -> Result<DavResponse, Error> {
            if method == "GET" { self.gets += 1; }
            Ok(self.replies.remove(0))
        }
    }

    // Percent-encoded equivalent local href matches unencoded server href (no redundant pull/remove),
    // duplicate local hrefs follow exact first-match (.position()) semantics,
    // duplicate server responses update in place, 410 removes, 403 preserves local copy,
    // and GET fallback prefers fresh GET ETag (trimmed).
    let propfind = DavResponse {
        status: 207,
        etag: None,
        body: b"<d:multistatus xmlns:d='DAV:' xmlns:cs='http://calendarserver.org/ns/'><d:response><d:href>/dav/me%40x/cal/</d:href><d:propstat><d:prop><cs:getctag>c2</cs:getctag></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response></d:multistatus>".to_vec(),
    };
    let report = DavResponse {
        status: 207,
        etag: None,
        body: format!(
            "<d:multistatus xmlns:d='DAV:' xmlns:c='urn:ietf:params:xml:ns:caldav'>
              <d:response><d:href>/dav/me@x/cal/same%20name.ics</d:href><d:propstat><d:prop><d:getetag>\"e1\"</d:getetag><c:calendar-data><![CDATA[{}]]></c:calendar-data></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>
              <d:response><d:href>/dav/me@x/cal/dup.ics</d:href><d:propstat><d:prop><d:getetag>\"d-new\"</d:getetag><c:calendar-data><![CDATA[{}]]></c:calendar-data></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>
              <d:response><d:href>/dav/me@x/cal/fresh.ics</d:href><d:propstat><d:prop><d:getetag>\"f1\"</d:getetag><c:calendar-data><![CDATA[{}]]></c:calendar-data></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>
              <d:response><d:href>/dav/me%40x/cal/fresh%2Eics</d:href><d:propstat><d:prop><d:getetag>\"f2\"</d:getetag><c:calendar-data><![CDATA[{}]]></c:calendar-data></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>
              <d:response><d:href>/dav/me@x/cal/gone410.ics</d:href><d:status>HTTP/1.1 410 Gone</d:status></d:response>
              <d:response><d:href>/dav/me@x/cal/forbid403.ics</d:href><d:status>HTTP/1.1 403 Forbidden</d:status></d:response>
              <d:response><d:href>/dav/me@x/cal/getme.ics</d:href><d:propstat><d:prop><d:getetag>\"stale\"</d:getetag></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>
            </d:multistatus>",
            ev("same", "Unchanged"),
            ev("dup", "DupUpdated"),
            ev("fresh", "FreshV1"),
            ev("fresh", "FreshV2"),
        ).into_bytes(),
    };
    let get_resp_ws = DavResponse { status: 200, etag: Some("  \"fresh-etag\"  ".into()), body: ev("getme", "Fetched").into_bytes() };
    let mut t = Scripted { replies: vec![propfind, report, get_resp_ws], gets: 0 };
    let mut col = Collection { path: "/dav/me@x/cal/".into(), ctag: "c1".into(), sync_token: String::new() };
    let mut items = vec![
        Item { href: "/dav/me%40x/cal/same name.ics".into(), etag: "\"e1\"".into(), uid: "same".into(), data: ev("same", "Unchanged"), state: State::Clean },
        Item { href: "/dav/me@x/cal/dup.ics".into(), etag: "\"d1\"".into(), uid: "dup".into(), data: ev("dup", "Dup1"), state: State::Clean },
        Item { href: "/dav/me@x/cal/dup%2Eics".into(), etag: "\"d2\"".into(), uid: "dup2".into(), data: ev("dup2", "Dup2"), state: State::Clean },
        Item { href: "/dav/me@x/cal/gone410.ics".into(), etag: "\"g1\"".into(), uid: "gone410".into(), data: ev("gone410", "Gone"), state: State::Clean },
        Item { href: "/dav/me@x/cal/forbid403.ics".into(), etag: "\"fb1\"".into(), uid: "forbid403".into(), data: ev("forbid403", "KeepMe"), state: State::Clean },
    ];
    let r = sync::sync(&mut t, Kind::Calendar, &mut col, &mut items).unwrap();
    assert_eq!(t.gets, 1);
    assert_eq!(r.removed, 1); // gone410 removed; forbid403 preserved
    assert_eq!(r.pulled, 4); // dup, fresh v1, fresh v2 (in-place), getme
    assert_eq!(items.len(), 6);
    // Exact ordering preserved: same, dup(updated), dup2(untouched), forbid403, fresh(v2), getme
    assert_eq!(items[0].uid, "same");
    assert_eq!(items[1].etag, "\"d-new\"");
    assert_eq!(items[2].etag, "\"d2\"");
    assert_eq!(items[3].uid, "forbid403");
    assert_eq!(items[4].etag, "\"f2\"");
    assert_eq!(items[5].etag, "\"fresh-etag\"");

    // Duplicate local hrefs removed one-by-one on sequential 404 responses (matching .position()).
    let pf2 = DavResponse {
        status: 207,
        etag: None,
        body: b"<d:multistatus xmlns:d='DAV:' xmlns:cs='http://calendarserver.org/ns/'><d:response><d:href>/c/</d:href><d:propstat><d:prop><cs:getctag>c2</cs:getctag></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response></d:multistatus>".to_vec(),
    };
    let inc404 = DavResponse {
        status: 207,
        etag: None,
        body: b"<d:multistatus xmlns:d='DAV:'><d:response><d:href>/c/d.ics</d:href><d:status>HTTP/1.1 404 Not Found</d:status></d:response><d:sync-token>tok2</d:sync-token></d:multistatus>".to_vec(),
    };
    let mut t2 = Scripted { replies: vec![pf2.clone(), inc404.clone(), pf2, inc404], gets: 0 };
    let mut col2 = Collection { path: "/c/".into(), ctag: "c1".into(), sync_token: "tok1".into() };
    let mut dups = vec![
        Item { href: "/c/d.ics".into(), etag: "\"1\"".into(), uid: "d1".into(), data: ev("d1", "First"), state: State::Modified },
        Item { href: "/c/d%2Eics".into(), etag: "\"2\"".into(), uid: "d2".into(), data: ev("d2", "Second"), state: State::Clean },
    ];
    let r_a = sync::sync(&mut t2, Kind::Calendar, &mut col2, &mut dups).unwrap();
    assert_eq!((r_a.removed, r_a.conflicts.len(), dups.len()), (1, 1, 1));
    assert_eq!(dups[0].uid, "d2");
    col2.ctag = "c1".into();
    let r_b = sync::sync(&mut t2, Kind::Calendar, &mut col2, &mut dups).unwrap();
    assert_eq!((r_b.removed, r_b.conflicts.len(), dups.len()), (1, 0, 0));
}

#[test]
fn sync_put_without_etag_falls_back_to_get_and_mid_push_error_preserves_items() {
    struct NoPutEtag { calls: usize }
    impl DavTransport for NoPutEtag {
        fn request(&mut self, method: &str, _path: &str, _ct: &str, _headers: &[(&str, &str)], _body: &[u8]) -> Result<DavResponse, Error> {
            self.calls += 1;
            match method {
                "PROPFIND" => Ok(DavResponse { status: 207, etag: None, body: b"<d:multistatus xmlns:d='DAV:' xmlns:cs='http://calendarserver.org/ns/'><d:response><d:href>/c/</d:href><d:propstat><d:prop><cs:getctag>c1</cs:getctag></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response></d:multistatus>".to_vec() }),
                "DELETE" => Ok(DavResponse { status: 204, etag: None, body: Vec::new() }),
                "PUT" if self.calls == 3 => Ok(DavResponse { status: 201, etag: Some("  ".into()), body: Vec::new() }),
                "GET" => Ok(DavResponse { status: 200, etag: Some(" \"from-get\" ".into()), body: ev("n1", "One").into_bytes() }),
                "PUT" => Err(Error::Transport(42)),
                _ => unreachable!(),
            }
        }
    }
    let mut t = NoPutEtag { calls: 0 };
    let mut col = Collection { path: "/c/".into(), ctag: "c1".into(), sync_token: String::new() };
    let mut items = vec![
        Item { href: "/c/del.ics".into(), etag: "\"d\"".into(), uid: "del".into(), data: ev("del", "Del"), state: State::Deleted },
        Item::new("n1", ev("n1", "One")),
        Item::new("n2", ev("n2", "Two")),
        Item { href: "/c/clean.ics".into(), etag: "\"c\"".into(), uid: "clean".into(), data: ev("clean", "Clean"), state: State::Clean },
    ];
    let err = sync::sync(&mut t, Kind::Calendar, &mut col, &mut items).unwrap_err();
    assert_eq!(err, Error::Transport(42));
    // del was compacted away; n1 was pushed and got its trimmed GET etag; n2 and clean remain intact!
    assert_eq!(items.len(), 3);
    assert_eq!((items[0].uid.as_str(), items[0].state, items[0].etag.as_str()), ("n1", State::Clean, "\"from-get\""));
    assert_eq!((items[1].uid.as_str(), items[1].state), ("n2", State::New));
    assert_eq!((items[2].uid.as_str(), items[2].state), ("clean", State::Clean));
}

fn large_scale_sync_case(supports_sync: bool) {
    const N: usize = 5_000;
    let mut s = Server::new("/dav/cal/me@x/big/", supports_sync);
    for i in 0..N {
        let uid = format!("ev-{i:04}");
        s.put_here(&format!("{uid}.ics"), &ev(&uid, &format!("T{i}")));
    }
    let mut col = Collection { path: "/dav/cal/me@x/big/".into(), ..Default::default() };
    let mut items: Vec<Item> = Vec::new();

    let start = std::time::Instant::now();
    // 1. Initial pull of 5,000 items.
    let r1 = sync::sync(&mut s, Kind::Calendar, &mut col, &mut items).unwrap();
    assert_eq!((r1.pulled, r1.removed, r1.pushed, r1.deleted, r1.conflicts.len()), (N, 0, 0, 0, 0));
    assert_eq!(items.len(), N);

    // 2. Apply mixed server + local mutations:
    // - Server updates 0..250
    for i in 0..250 {
        let uid = format!("ev-{i:04}");
        s.put_here(&format!("{uid}.ics"), &ev(&uid, &format!("SrvMod-{i}")));
    }
    // - Server deletes 250..450 (200 items)
    for i in 250..450 {
        s.delete_here(&format!("ev-{i:04}.ics"));
    }
    // - Server adds 5000..5150 (150 items)
    for i in N..N + 150 {
        let uid = format!("ev-{i:04}");
        s.put_here(&format!("{uid}.ics"), &ev(&uid, &format!("SrvNew-{i}")));
    }
    // - Local modifies 0..10 (conflicts with server update)
    for i in 0..10 {
        items[i].data = ev(&format!("ev-{i:04}"), &format!("LocConflictMod-{i}"));
        items[i].state = State::Modified;
    }
    // - Local modifies 250..260 (conflicts with server delete)
    for i in 250..260 {
        items[i].data = ev(&format!("ev-{i:04}"), &format!("LocConflictDel-{i}"));
        items[i].state = State::Modified;
    }
    // - Local modifies 500..530 (30 clean pushes)
    for i in 500..530 {
        items[i].data = ev(&format!("ev-{i:04}"), &format!("LocMod-{i}"));
        items[i].state = State::Modified;
    }
    // - Local marks 600..700 as Deleted (100 deletes)
    for i in 600..700 {
        items[i].state = State::Deleted;
    }
    // - Local creates 50 new items
    for i in 0..50 {
        let uid = format!("loc-new-{i:03}");
        items.push(Item::new(&uid, ev(&uid, &format!("LocNew-{i}"))));
    }

    let r2 = sync::sync(&mut s, Kind::Calendar, &mut col, &mut items).unwrap();
    let elapsed = start.elapsed();

    // Expected counts:
    // pulled = 250 server updates + 150 server additions = 400
    // removed = 200 server deletions
    // conflicts = 10 (update/update) + 10 (update/delete) = 20
    // pushed = 30 local edits + 50 local new = 80
    // deleted = 100 local deletes
    // final items = 5000 - 200 + 150 - 100 + 50 = 4900
    assert_eq!(r2.incremental, supports_sync);
    assert_eq!(r2.pulled, 400);
    assert_eq!(r2.removed, 200);
    assert_eq!(r2.conflicts.len(), 20);
    assert_eq!(r2.pushed, 80);
    assert_eq!(r2.deleted, 100);
    assert_eq!(r2.failed, 0);
    assert_eq!(items.len(), 4_900);
    assert_eq!(s.items.len(), 4_900);
    assert!(items.iter().all(|i| i.state == State::Clean && !i.etag.is_empty()));

    // Verify exact server-client convergence on every item.
    for item in &items {
        let srv = s.items.get(&item.href).expect("item href must exist on server");
        assert_eq!(item.data, srv.1);
        assert_eq!(item.etag, tag(srv.0));
    }

    // With pre-normalized BTreeMap/BTreeSet indexing, 5k full+diff sync completes rapidly even in debug mode.
    assert!(elapsed.as_secs() < 10, "5k-item sync took too long: {elapsed:?}");
}

#[test]
fn large_scale_sync_5k_full_query() { large_scale_sync_case(false); }

#[test]
fn large_scale_sync_5k_incremental() { large_scale_sync_case(true); }

#[test]
fn an_item_whose_properties_are_not_found_is_not_a_removal() {
    // RFC 6578: only a 404 on the response itself says that the resource is gone. A
    // propstat 404 says that the server doesn't have those properties.
    struct T(Vec<DavResponse>);
    impl DavTransport for T {
        fn request(&mut self, _m: &str, _p: &str, _ct: &str, _h: &[(&str, &str)], _b: &[u8]) -> Result<DavResponse, Error> { Ok(self.0.remove(0)) }
    }
    let ok = |b: &str| DavResponse { status: 207, etag: None, body: b.as_bytes().to_vec() };
    let mut t = T(vec![
        ok("<d:multistatus xmlns:d='DAV:' xmlns:cs='http://calendarserver.org/ns/'><d:response><d:href>/c/</d:href><d:propstat><d:prop><cs:getctag>c2</cs:getctag><d:sync-token>t2</d:sync-token></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response></d:multistatus>"),
        ok("<d:multistatus xmlns:d='DAV:'><d:response><d:href>/c/a.ics</d:href><d:propstat><d:prop><d:getetag/></d:prop><d:status>HTTP/1.1 404 Not Found</d:status></d:propstat></d:response><d:sync-token>t2</d:sync-token></d:multistatus>"),
        DavResponse { status: 200, etag: Some("\"2\"".into()), body: ev("a", "New").into_bytes() },
    ]);
    let mut col = Collection { path: "/c/".into(), ctag: "c1".into(), sync_token: "t1".into() };
    let mut items = vec![Item { href: "/c/a.ics".into(), etag: "\"1\"".into(), uid: "a".into(), data: ev("a", "Old"), state: State::Clean }];
    let r = sync::sync(&mut t, Kind::Calendar, &mut col, &mut items).unwrap();
    assert_eq!((r.removed, r.pulled, items.len()), (0, 1, 1));
    assert!(items[0].data.contains("New"));
}
