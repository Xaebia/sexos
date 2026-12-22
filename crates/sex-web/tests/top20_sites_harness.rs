// SPDX-License-Identifier: GPL-3.0-only
//! Top-20 daily-use website archetypes benchmark & integration harness:
//! HTML5 parse + CSS layout + pixel paint + QuickJS DOM execution + Chastity
//! autofill security gates + Download sanitization + Crash-safe Session restore.

use sex_js::{storage::WebStorage, Document, Limits, Script};
use sex_web::autofill_passkey::{
    AutofillController, AutofillError, AutofillFillOutcome, AutofillFillRequest,
    FormFieldDescriptor, FormFieldKind, PasswordCredential,
};
use sex_web::downloads::{DownloadManager, DownloadState};
use sex_web::session::{canonical_origin, Kept, Session};
use sex_web::sex_html::{layout::layout_in, parse, styles, Host};
use sex_web::{paint, Fonts, Target};
use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;

fn clock() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

struct SiteFixture {
    name: &'static str,
    url: &'static str,
    html: &'static str,
    js: &'static str,
    expect_log: &'static str,
    has_login: bool,
}

const TOP20_SITES: &[SiteFixture] = &[
    SiteFixture {
        name: "search_portal",
        url: "https://search.example.com/",
        html: r#"<!doctype html><title>Search</title><body style="margin:0;font-family:sans-serif"><header style="display:flex;padding:16px"><b>Search</b></header><main style="max-width:640px;margin:40px auto"><form action="/search"><input id="q" name="q" value="sexos"></form></main></body>"#,
        js: r#"const q = document.getElementById('q'); q.setAttribute('data-ready','1'); console.log('ok', q.getAttribute('value'));"#,
        expect_log: "ok sexos",
        has_login: false,
    },
    SiteFixture {
        name: "video_platform",
        url: "https://video.example.com/watch?v=1",
        html: r#"<!doctype html><title>Watch</title><body style="background:#0f0f0f;color:#fff"><div style="display:grid;grid-template-columns:2fr 1fr;gap:16px"><div id="player" style="height:360px;background:#111">Video</div><aside id="upnext"><div>Next Clip</div></aside></div></body>"#,
        js: r#"history.pushState({}, '', '/watch?v=2'); console.log('ok', location.pathname + location.search);"#,
        expect_log: "ok /watch?v=2",
        has_login: false,
    },
    SiteFixture {
        name: "code_forge",
        url: "https://git.example.com/login",
        html: r#"<!doctype html><title>Sign in — Forge</title><body><nav style="display:flex;gap:12px"><span>Repos</span><span>Issues</span></nav><form action="/session" method="post"><input id="user" type="text" autocomplete="username"><input id="pass" type="password" autocomplete="current-password"><button type="submit">Sign in</button></form></body>"#,
        js: r#"document.getElementById('user').setAttribute('aria-label','Username'); console.log('ok', document.querySelectorAll('input').length);"#,
        expect_log: "ok 2",
        has_login: true,
    },
    SiteFixture {
        name: "social_feed",
        url: "https://social.example.com/home",
        html: r#"<!doctype html><title>Feed</title><body><div style="display:flex"><aside style="width:200px">Menu</aside><section id="feed"><article>Hello world</article></section></div></body>"#,
        js: r#"const a = document.createElement('article'); a.textContent = 'Post 2'; document.getElementById('feed').appendChild(a); console.log('ok', document.querySelectorAll('article').length);"#,
        expect_log: "ok 2",
        has_login: false,
    },
    SiteFixture {
        name: "encyclopedia",
        url: "https://wiki.example.org/wiki/Microkernel",
        html: r#"<!doctype html><title>Microkernel — Wiki</title><body><article><h1>Microkernel</h1><p>A microkernel provides minimal IPC, scheduling, and address-space primitives.</p><p>Capability-based isolation prevents ambient authority across user-space servers.</p></article></body>"#,
        js: r#"console.log('ok', document.querySelector('h1').textContent);"#,
        expect_log: "ok Microkernel",
        has_login: false,
    },
    SiteFixture {
        name: "developer_docs",
        url: "https://docs.example.dev/en-US/Web/API",
        html: r#"<!doctype html><title>Web APIs</title><style>@layer base{pre{background:#1e293b;color:#e2e8f0;padding:12px}}</style><body><h1>Web APIs</h1><pre><code>fetch('/data')</code></pre></body>"#,
        js: r#"console.log('ok', document.querySelector('code').textContent);"#,
        expect_log: "ok fetch('/data')",
        has_login: false,
    },
    SiteFixture {
        name: "ecommerce_store",
        url: "https://shop.example.com/signin",
        html: r#"<!doctype html><title>Shop</title><body><div style="display:grid;grid-template-columns:repeat(3,1fr);gap:12px"><div>Item 1</div><div>Item 2</div><div>Item 3</div></div><form action="/signin" method="post"><input id="user" type="email" autocomplete="username"><input id="pass" type="password" autocomplete="current-password"></form></body>"#,
        js: r#"localStorage.setItem('cart','3'); console.log('ok', localStorage.getItem('cart'));"#,
        expect_log: "ok 3",
        has_login: true,
    },
    SiteFixture {
        name: "news_frontpage",
        url: "https://news.example.com/",
        html: r#"<!doctype html><title>Daily News</title><body><header style="border-bottom:2px solid #111"><h1>Daily News</h1></header><section style="display:flex;gap:20px"><article><h2>Headline</h2><p>Lead paragraph for top story.</p></article></section></body>"#,
        js: r#"console.log('ok', document.title);"#,
        expect_log: "ok Daily News",
        has_login: false,
    },
    SiteFixture {
        name: "webmail_inbox",
        url: "https://mail.example.com/login",
        html: r#"<!doctype html><title>Mail</title><body><div style="display:flex;height:400px"><aside style="width:180px">Inbox (4)</aside><main><form action="/auth"><input id="user" type="email" name="email"><input id="pass" type="password" name="password"></form></main></div></body>"#,
        js: r#"const n = document.querySelector('aside').textContent; console.log('ok', n);"#,
        expect_log: "ok Inbox (4)",
        has_login: true,
    },
    SiteFixture {
        name: "cloud_drive",
        url: "https://drive.example.com/files",
        html: r#"<!doctype html><title>Drive</title><body><table><thead><tr><th>Name</th><th>Size</th></tr></thead><tbody><tr><td>spec.pdf</td><td>2 MB</td></tr></tbody></table></body>"#,
        js: r#"console.log('ok', document.querySelectorAll('tbody tr').length);"#,
        expect_log: "ok 1",
        has_login: false,
    },
    SiteFixture {
        name: "banking_portal",
        url: "https://bank.example.com/login",
        html: r#"<!doctype html><title>Bank Sign In</title><body><form action="/login" method="post"><input id="user" type="text" autocomplete="username"><input id="pass" type="password" autocomplete="current-password"></form></body>"#,
        js: r#"console.log('ok', document.querySelector('form').getAttribute('action'));"#,
        expect_log: "ok /login",
        has_login: true,
    },
    SiteFixture {
        name: "qa_forum",
        url: "https://forum.example.org/q/42",
        html: r#"<!doctype html><title>Forum Q42</title><body><div class="thread"><div class="post">Question</div><div class="answer">Answer 1</div></div></body>"#,
        js: r#"console.log('ok', document.querySelectorAll('.post,.answer').length);"#,
        expect_log: "ok 2",
        has_login: false,
    },
    SiteFixture {
        name: "package_registry",
        url: "https://crates.example.org/crates/sex-web",
        html: r#"<!doctype html><title>sex-web</title><body><main><h2>sex-web 0.1.0</h2><code>sex-web = "0.1.0"</code></main></body>"#,
        js: r#"console.log('ok', document.querySelector('h2').textContent);"#,
        expect_log: "ok sex-web 0.1.0",
        has_login: false,
    },
    SiteFixture {
        name: "music_streaming",
        url: "https://music.example.com/playlist",
        html: r#"<!doctype html><title>Music</title><body><ul id="tracks"><li>Track 1</li><li>Track 2</li></ul><footer style="position:fixed;bottom:0">Player</footer></body>"#,
        js: r#"console.log('ok', document.querySelectorAll('#tracks li').length);"#,
        expect_log: "ok 2",
        has_login: false,
    },
    SiteFixture {
        name: "collaborative_notes",
        url: "https://notes.example.com/doc/1",
        html: r#"<!doctype html><title>Notes</title><body><main><h1 id="t">Roadmap</h1><p>Milestone N5</p></main></body>"#,
        js: r#"localStorage.setItem('draft','v2'); console.log('ok', localStorage.getItem('draft'));"#,
        expect_log: "ok v2",
        has_login: false,
    },
    SiteFixture {
        name: "maps_transit",
        url: "https://maps.example.org/",
        html: r#"<!doctype html><title>Maps</title><body><canvas id="map" width="320" height="200"></canvas></body>"#,
        js: r#"const c = document.getElementById('map'); const ctx = c.getContext('2d'); ctx.fillRect(0,0,50,50); console.log('ok', c.width);"#,
        expect_log: "ok 320",
        has_login: false,
    },
    SiteFixture {
        name: "weather_dashboard",
        url: "https://weather.example.com/",
        html: r#"<!doctype html><title>Weather</title><body><div style="display:grid;grid-template-columns:1fr 1fr"><div id="temp">21C</div><div>Sunny</div></div></body>"#,
        js: r#"const t = document.getElementById('temp'); t.textContent = '70F'; console.log('ok', t.textContent);"#,
        expect_log: "ok 70F",
        has_login: false,
    },
    SiteFixture {
        name: "video_conferencing",
        url: "https://meet.example.com/room",
        html: r#"<!doctype html><title>Meet</title><body><section><h2>Join Room</h2><input id="room" value="daily-sync"></section></body>"#,
        js: r#"console.log('ok', document.getElementById('room').getAttribute('value'));"#,
        expect_log: "ok daily-sync",
        has_login: false,
    },
    SiteFixture {
        name: "gov_portal",
        url: "https://portal.gov.example/signin",
        html: r#"<!doctype html><title>Portal Sign In</title><body><form action="/signin" method="post"><input id="user" type="text" autocomplete="username"><input id="pass" type="password" autocomplete="current-password"></form></body>"#,
        js: r#"console.log('ok', document.getElementById('pass').getAttribute('type'));"#,
        expect_log: "ok password",
        has_login: true,
    },
    SiteFixture {
        name: "tech_aggregator",
        url: "https://hn.example.com/",
        html: r#"<!doctype html><title>Tech News</title><body><ol><li><a href="https://a.example/">Story 1</a></li><li><a href="https://b.example/">Story 2</a></li></ol></body>"#,
        js: r#"console.log('ok', document.querySelectorAll('ol li a').length);"#,
        expect_log: "ok 2",
        has_login: false,
    },
];

#[test]
fn top20_sites_html_css_paint_js_autofill_downloads_and_session_harness() {
    assert_eq!(TOP20_SITES.len(), 20);
    let mut fonts = Fonts::new().expect("bundled fonts");
    let store = Rc::new(RefCell::new(WebStorage::default()));
    let mut pixels = vec![0u32; 800 * 600];

    // Seed Chastity autofill controller for login-bearing sites.
    let mut autofill = AutofillController::new();
    for (idx, site) in TOP20_SITES.iter().enumerate().filter(|(_, s)| s.has_login) {
        let origin = canonical_origin(site.url);
        autofill
            .add_password(PasswordCredential {
                id: format!("cred-{idx}"),
                origin,
                username: format!("user{idx}@example.com"),
                password: format!("pw-{idx}"),
                display_name: format!("Login {idx}"),
                totp_code: None,
                last_used_ms: 100,
                use_count: 1,
                pinned: true,
            })
            .unwrap();
    }

    let t_start = Instant::now();
    let mut session = Session::default();
    let mut passed = 0usize;

    for (idx, site) in TOP20_SITES.iter().enumerate() {
        // 1. Parse + Style + Layout + Paint
        let dom = parse::parse(site.html);
        let sheet = styles(&dom, &[], 800, 600);
        let page = layout_in(&dom, &sheet, 800, 600, &fonts as &dyn Host);
        assert!(
            !page.items.is_empty() || site.name == "maps_transit",
            "{}: empty layout",
            site.name
        );
        pixels.fill(0);
        let mut target = Target {
            pixels: &mut pixels,
            width: 800,
            height: 600,
            scroll: 0,
            top: 0,
            premul: false,
            clip: None,
            stride: 800,
        };
        paint(&page, &mut fonts, &mut target, None);
        assert!(
            pixels.iter().any(|&p| p != 0),
            "{}: painted blank frame",
            site.name
        );

        // 2. Execute page JS in QuickJS sandbox with per-origin WebStorage
        let mut doc = Document::new(dom, site.url, (800, 600), clock);
        doc.storage = Some(store.clone());
        doc.history = Some(sex_js::PageHistory::new(0, 1));
        let mut script = Script::new(doc, Limits::default()).expect("js vm");
        script.eval(site.js, site.url).unwrap_or_else(|e| panic!("{}: js err {e:?}", site.name));
        let logs: Vec<String> = script.page_mut().log.drain(..).map(|(_, l)| l).collect();
        assert!(
            logs.iter().any(|l| l == site.expect_log),
            "{}: expected {:?}, got {:?}",
            site.name,
            site.expect_log,
            logs
        );

        // 3. Verify origin-bound Chastity autofill on login sites (+ cross-origin rejection)
        if site.has_login {
            let origin = canonical_origin(site.url);
            let field = FormFieldDescriptor::visible("pass", FormFieldKind::Password, origin.clone());
            let q = autofill.query_candidates(&origin, &field).unwrap();
            assert_eq!(q.candidates.len(), 1, "{}: expected 1 candidate", site.name);
            let req = AutofillFillRequest {
                top_level_origin: origin.clone(),
                field: field.clone(),
                now_ms: 500,
                user_gesture: true,
                user_verified: true,
                acknowledged_warning: false,
            };
            let filled = autofill.fill_password(&req, &format!("cred-{idx}")).unwrap();
            assert_eq!(
                filled,
                AutofillFillOutcome::FilledText {
                    field_id: String::from("pass"),
                    value: format!("pw-{idx}"),
                    credential_id: format!("cred-{idx}"),
                }
            );

            // Cross-origin frame / action must fail closed.
            let evil_field = FormFieldDescriptor::visible("pass", FormFieldKind::Password, "https://evil.invalid");
            assert!(matches!(
                autofill.query_candidates(&origin, &evil_field),
                Err(AutofillError::CrossOriginFrame { .. })
            ));
        }

        // 4. Add non-private tabs into Session for crash-safe persistence check
        session.tabs.push(Kept {
            group: None,
            container: (idx % 4) as u8,
            url: String::from(site.url),
            title: String::from(site.name),
            scroll: (idx as i32) * 32,
            pinned: idx < 2,
            origin: canonical_origin(site.url),
            history: vec![String::from(site.url)],
            forward: vec![],
        });
        passed += 1;
    }

    // 5. Session JSON round-trip + corrupted recovery across all 20 tabs
    let json_payload = session.to_json();
    let restored = Session::recover(Some("{\"v\":1,\"tabs\":[broken"), Some(&json_payload), None);
    assert_eq!(restored.tabs.len(), 20);
    assert!(restored.tabs[0].pinned);
    assert_eq!(restored.tabs[19].scroll, 19 * 32);

    // 6. Download Manager queue + filename sanitization
    let mut dl = DownloadManager::new();
    let dl_id = dl.start("https://drive.example.com/files/spec.pdf", "../../etc/passwd", Some(1024), None, 0);
    assert_eq!(dl.get(dl_id).unwrap().filename, "passwd");
    dl.on_chunk(dl_id, &[1u8; 1024], 500).unwrap();
    dl.finish(dl_id).unwrap();
    assert_eq!(dl.get(dl_id).unwrap().state, DownloadState::Completed);

    let elapsed_ms = t_start.elapsed().as_millis();
    println!("[bench.top20] sites={} passed={} total_ms={}", TOP20_SITES.len(), passed, elapsed_ms);
    assert_eq!(passed, 20);
}
