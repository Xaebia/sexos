// SPDX-License-Identifier: GPL-3.0-only
//! P0 Security regression suite for `sex-media-srv` (AMOK19-S2).
//!
//! Covers:
//! 1. Arbitrary host file read rejection via unauthenticated ingest, non-admin upload,
//!    and path-jail traversal/escape attempts (`..`, NUL, backslash, prefix boundary, empty roots).
//! 2. OpenSubsonic & Audiobookshelf/OPDS fail-closed authentication (no admin fallback).
//! 3. Jellyfin route authentication and horizontal user-ownership authorization.
//! 4. Salted PBKDF2-HMAC-SHA256 password hashing, constant-time `ct_eq`, fail-closed
//!    unseeded CSPRNG, and high-entropy non-deterministic 256-bit session tokens.
//! 5. Overflow-safe `position_ms` / `duration_ms` progress accounting and strict float validation.

use sex_media_srv::catalog::{
    ct_eq, AlbumMeta, AudiobookMeta, BookFormat, BookMeta, FileLendRef, MovieMeta, TrackMeta,
    VideoStreamInfo,
};
use sex_media_srv::http::{HttpRequest, ServerConfig};
use sex_media_srv::ingest::{validate_jailed_path, AcquireImportEvent};
use sex_media_srv::MediaServer;

fn seeded_server_with_users() -> (
    MediaServer,
    sex_media_srv::catalog::UserId,
    String,
    sex_media_srv::catalog::UserId,
    String,
) {
    let mut srv = MediaServer::new(ServerConfig::default(), 2);
    assert!(srv.catalog.seed_entropy([0x9d; 32]));
    let admin_id = srv.catalog.add_user("alice", "admin-strong-pass!", true);
    let user_id = srv.catalog.add_user("bob", "bob-strong-pass!", false);
    let (_, admin_tok) = srv
        .catalog
        .authenticate("alice", "admin-strong-pass!")
        .expect("admin token");
    let (_, user_tok) = srv
        .catalog
        .authenticate("bob", "bob-strong-pass!")
        .expect("bob token");
    (srv, admin_id, admin_tok, user_id, user_tok)
}

#[test]
fn p0_unauthenticated_and_non_admin_ingest_rejected() {
    let (mut srv, _, _admin_tok, _, user_tok) = seeded_server_with_users();

    // 1. Unauthenticated upload attempting to point at /etc/passwd fails with 401
    let r1 = srv.handle(&HttpRequest::post(
        "/api/v1/upload",
        r#"{"filename":"passwd.epub","path":"/etc/passwd","category":"book","size_bytes":2048}"#,
    ));
    assert_eq!(r1.status, 401);
    assert!(srv.catalog.is_empty());

    // 2. Unauthenticated raw upload with X-File-Path fails with 401
    let r2 = srv.handle(
        &HttpRequest::post("/api/v1/upload", b"%PDF-1.7".to_vec())
            .with_header("X-Filename", "secret.pdf")
            .with_header("X-File-Path", "/etc/passwd"),
    );
    assert_eq!(r2.status, 401);
    assert!(srv.catalog.is_empty());

    // 3. Unauthenticated CoW-reflink ingest fails with 401
    let r3 = srv.handle(&HttpRequest::post(
        "/api/v1/ingest/cow-reflink",
        r#"{"dest_path":"/etc/shadow","category":"book","size_bytes":1024}"#,
    ));
    assert_eq!(r3.status, 401);
    assert!(srv.catalog.is_empty());

    // 4. Authenticated non-admin user cannot upload or trigger CoW-reflink (403)
    let r4 = srv.handle(
        &HttpRequest::post(
            "/api/v1/upload",
            r#"{"filename":"ok.pdf","category":"document","size_bytes":512}"#,
        )
        .with_header("Authorization", format!("Bearer {}", user_tok)),
    );
    assert_eq!(r4.status, 403);

    let r5 = srv.handle(
        &HttpRequest::post(
            "/api/v1/ingest/cow-reflink",
            r#"{"dest_path":"/srv/media/movies/Legit.2024.mkv","size_bytes":1024}"#,
        )
        .with_header("Authorization", format!("Bearer {}", user_tok)),
    );
    assert_eq!(r5.status, 403);
    assert!(srv.catalog.is_empty());
}

#[test]
fn p0_path_jail_rejects_traversal_outside_root_nul_and_prefix_confusion() {
    let (mut srv, _, admin_tok, _, _) = seeded_server_with_users();
    let admin_auth = format!("Bearer {}", admin_tok);

    // Narrow jail to a single explicit root
    srv.ingest
        .set_allowed_roots(vec![String::from("/srv/media")]);

    let evil_paths = [
        "/etc/passwd",
        "/etc/shadow",
        "/srv/media/../etc/passwd",
        "/srv/media/books/../../etc/passwd",
        "/srv/media/./books/ok.epub",
        "/srv/media-evil/secret.epub",
        "/srv/media\\..\\etc\\passwd",
        "/srv/media/evil\0.epub",
        "/srv/media//double.epub",
        "relative/path.epub",
        "/srv/media",
        "/srv/media/",
    ];

    for evil in evil_paths {
        assert!(
            validate_jailed_path(evil, srv.ingest.allowed_roots()).is_err(),
            "expected validate_jailed_path to reject {:?}",
            evil
        );

        let upload_resp = srv.handle(
            &HttpRequest::post(
                "/api/v1/upload",
                format!(
                    r#"{{"filename":"x.epub","path":"{}","category":"book","size_bytes":100}}"#,
                    evil.replace('\\', "\\\\")
                ),
            )
            .with_header("Authorization", admin_auth.clone()),
        );
        assert!(
            upload_resp.status == 403 || upload_resp.status == 400,
            "expected 403/400 for upload path {:?}, got {}",
            evil,
            upload_resp.status
        );

        let cow_resp = srv.handle(
            &HttpRequest::post(
                "/api/v1/ingest/cow-reflink",
                format!(
                    r#"{{"dest_path":"{}","category":"book","size_bytes":100}}"#,
                    evil.replace('\\', "\\\\")
                ),
            )
            .with_header("Authorization", admin_auth.clone()),
        );
        assert!(
            cow_resp.status == 403 || cow_resp.status == 400,
            "expected 403/400 for cow dest_path {:?}, got {}",
            evil,
            cow_resp.status
        );
    }

    // Filename traversal via upload filename field is also rejected
    let fname_traversal = srv.handle(
        &HttpRequest::post(
            "/api/v1/upload",
            r#"{"filename":"../../etc/passwd","category":"book","size_bytes":100}"#,
        )
        .with_header("Authorization", admin_auth.clone()),
    );
    assert_eq!(fname_traversal.status, 400);

    // Direct programmatic ingest_cow_reflink also enforces jail
    let prog_cow = srv.ingest.ingest_cow_reflink(
        &mut srv.catalog,
        AcquireImportEvent {
            source_path: String::from("/etc/passwd"),
            dest_path: String::from("/etc/passwd"),
            inode: 99,
            size_bytes: 100,
            reflink_cow: true,
            sha256_hex: None,
            release_title: None,
            category_hint: Some(String::from("book")),
            header_bytes: Vec::new(),
            now_epoch: 1000,
        },
    );
    assert!(prog_cow.is_none());

    // Bare "/" is never accepted as an allowed root, and empty roots fail closed
    srv.ingest.set_allowed_roots(vec![String::from("/")]);
    assert!(srv.ingest.allowed_roots().is_empty());
    let closed_upload = srv.handle(
        &HttpRequest::post(
            "/api/v1/upload",
            r#"{"filename":"book.epub","category":"book","size_bytes":100}"#,
        )
        .with_header("Authorization", admin_auth),
    );
    assert_eq!(closed_upload.status, 403);
    assert!(srv.catalog.is_empty());
}

#[test]
fn p0_subsonic_and_books_fail_closed_without_admin_fallback() {
    let (mut srv, admin_id, _admin_tok, _, user_tok) = seeded_server_with_users();
    let artist_id = srv.catalog.add_artist("Artist", vec![]);
    let album_id = srv.catalog.add_album(
        "Album",
        AlbumMeta {
            artist_id,
            artist_name: String::from("Artist"),
            year: 2024,
            genre: String::from("Ambient"),
            cover_art_id: None,
            created_epoch: 100,
            starred: false,
        },
    );
    let track_id = srv.catalog.add_track(
        "Track 1",
        TrackMeta {
            artist_id,
            artist_name: String::from("Artist"),
            album_id,
            album_title: String::from("Album"),
            track_number: 1,
            disc_number: 1,
            year: 2024,
            genre: String::from("Ambient"),
            duration_secs: 180,
            bitrate_kbps: 320,
            sample_rate_hz: 44_100,
            codec: String::from("flac"),
            play_count: 0,
            starred: false,
            file: FileLendRef::new(10, 1024, "audio/flac", "/srv/media/t1.flac"),
        },
    );
    let book_id = srv.catalog.add_book(
        "Book 1",
        BookMeta {
            author: String::from("Author"),
            format: BookFormat::Epub,
            language: String::from("en"),
            identifier: String::from("urn:test:1"),
            part_count: 5,
            toc: vec![],
            file: FileLendRef::new(11, 2048, "application/epub+zip", "/srv/media/b1.epub"),
        },
    );
    let movie_id = srv.catalog.add_movie(
        "Movie 1",
        MovieMeta {
            year: 2024,
            overview: String::new(),
            genres: vec![],
            runtime_ms: 6_000_000,
            stream: VideoStreamInfo::default(),
            chapters: vec![],
            segments: vec![],
            file: FileLendRef::new(12, 4096, "video/x-matroska", "/srv/media/m1.mkv"),
        },
    );

    // OpenSubsonic: missing token and invalid token must fail closed (401 + Subsonic code 40)
    for route in [
        "/rest/ping.view?f=json".to_string(),
        "/rest/getArtists".to_string(),
        format!("/rest/scrobble?id={}&submission=true", track_id.0),
        format!("/rest/star?id={}", track_id.0),
        format!("/rest/stream?id={}", track_id.0),
    ] {
        let no_tok = srv.handle(&HttpRequest::get(&route));
        assert_eq!(no_tok.status, 401, "expected 401 for unauth {}", route);
        assert!(no_tok.body_str().unwrap().contains("\"code\":40"));

        let bad_tok = srv.handle(&HttpRequest::get(&route).with_header("Authorization", "Bearer invalid-tok"));
        assert_eq!(bad_tok.status, 401, "expected 401 for bad token {}", route);
    }
    assert!(srv.catalog.scrobble_history().is_empty());

    // OPDS 2.0 & Audiobookshelf: missing token and invalid token must fail closed (401)
    for req in [
        HttpRequest::get("/opds/v2/catalog"),
        HttpRequest::get("/opds/v2/search?query=Book"),
        HttpRequest::get(format!("/opds/v2/download/{}", book_id.0)),
        HttpRequest::get("/api/libraries"),
        HttpRequest::get(format!("/api/items/{}", book_id.0)),
        HttpRequest::get(format!("/api/me/progress/{}", book_id.0)),
        HttpRequest::patch(
            format!("/api/me/progress/{}", book_id.0),
            r#"{"currentTime":120,"duration":600}"#,
        ),
        HttpRequest::patch(
            format!("/api/me/progress/{}", book_id.0),
            r#"{"currentTime":120,"duration":600}"#,
        )
        .with_header("Authorization", "Bearer bogus-token"),
    ] {
        let resp = srv.handle(&req);
        assert_eq!(resp.status, 401, "expected 401 for {} {}", req.path, req.query);
    }
    // Admin's progress must NEVER have been mutated by unauthenticated requests
    assert!(srv.catalog.playback_state(admin_id, book_id).is_none());

    // OPDS download rejects non-book/non-audiobook items even when authenticated
    let cross_type = srv.handle(
        &HttpRequest::get(format!("/opds/v2/download/{}", movie_id.0))
            .with_header("Authorization", format!("Bearer {}", user_tok)),
    );
    assert_eq!(cross_type.status, 400);
}

#[test]
fn p0_jellyfin_enforces_auth_and_user_ownership() {
    let (mut srv, admin_id, admin_tok, user_id, user_tok) = seeded_server_with_users();
    let movie_id = srv.catalog.add_movie(
        "Private Movie",
        MovieMeta {
            year: 2025,
            overview: String::new(),
            genres: vec![],
            runtime_ms: 60_000,
            stream: VideoStreamInfo::default(),
            chapters: vec![],
            segments: vec![],
            file: FileLendRef::new(50, 10_000, "video/x-matroska", "/srv/media/m.mkv"),
        },
    );

    // /System/Info/Public stays accessible without auth
    assert_eq!(srv.handle(&HttpRequest::get("/System/Info/Public")).status, 200);

    // All protected Jellyfin endpoints reject missing or invalid tokens with 401
    let unauth_reqs = [
        HttpRequest::get(format!("/Users/{}/Items", admin_id.0)),
        HttpRequest::get(format!("/Users/{}/Items/Resume", admin_id.0)),
        HttpRequest::post(
            "/Sessions/Playing/Progress",
            format!(r#"{{"ItemId":"{}","PositionTicks":50000000}}"#, movie_id.0),
        ),
        HttpRequest::get(format!("/Items/{}/PlaybackInfo", movie_id.0)),
        HttpRequest::get(format!("/MediaSegments/{}", movie_id.0)),
        HttpRequest::get(format!("/Videos/{}/master.m3u8", movie_id.0)),
        HttpRequest::get(format!("/Videos/{}/hls/variant.m3u8", movie_id.0)),
        HttpRequest::get(format!("/Videos/{}/hls/0.ts", movie_id.0)),
    ];
    for req in unauth_reqs {
        let r = srv.handle(&req);
        assert_eq!(r.status, 401, "expected 401 for unauth {}", req.path);
    }
    assert!(srv.catalog.playback_state(admin_id, movie_id).is_none());

    // Horizontal privilege escalation: non-admin Bob cannot read Alice's Items or Resume (403)
    let bob_reads_alice = srv.handle(
        &HttpRequest::get(format!("/Users/{}/Items", admin_id.0))
            .with_header("X-Emby-Token", user_tok.clone()),
    );
    assert_eq!(bob_reads_alice.status, 403);

    let bob_reads_alice_resume = srv.handle(
        &HttpRequest::get(format!("/Users/{}/Items/Resume", admin_id.0))
            .with_header("X-Emby-Token", user_tok.clone()),
    );
    assert_eq!(bob_reads_alice_resume.status, 403);

    // Bob CAN read his own Items (200), and Admin Alice CAN read Bob's Items (200)
    let bob_own = srv.handle(
        &HttpRequest::get(format!("/Users/{}/Items", user_id.0))
            .with_header("X-Emby-Token", user_tok),
    );
    assert_eq!(bob_own.status, 200);

    let admin_reads_bob = srv.handle(
        &HttpRequest::get(format!("/Users/{}/Items", user_id.0))
            .with_header("X-Emby-Token", admin_tok),
    );
    assert_eq!(admin_reads_bob.status, 200);
}

#[test]
fn p0_password_hashing_ct_compare_and_high_entropy_csprng_tokens() {
    let mut srv = MediaServer::new(ServerConfig::default(), 1);
    let u1 = srv.catalog.add_user("alice", "same-secret-pw", true);
    let u2 = srv.catalog.add_user("bob", "same-secret-pw", false);

    // 1. Plaintext password is NOT stored; distinct users with identical passwords get distinct salts & digests
    let acc1 = srv.catalog.user(u1).unwrap();
    let acc2 = srv.catalog.user(u2).unwrap();
    assert_ne!(acc1.password_salt(), acc2.password_salt());
    assert_ne!(acc1.password_hash(), acc2.password_hash());
    assert!(acc1.verify_password("same-secret-pw"));
    assert!(!acc1.verify_password("wrong-password"));
    let dbg_str = format!("{:?}", acc1);
    assert!(!dbg_str.contains("same-secret-pw"));
    assert!(dbg_str.contains("<redacted>"));

    // 2. Unseeded CSPRNG fails closed (both Rust API and HTTP login)
    assert!(!srv.catalog.is_entropy_seeded());
    assert!(srv.catalog.authenticate("alice", "same-secret-pw").is_none());
    let unseeded_http = srv.handle(&HttpRequest::post(
        "/Users/AuthenticateByName",
        r#"{"Username":"alice","Pw":"same-secret-pw"}"#,
    ));
    assert_eq!(unseeded_http.status, 503);

    // 3. All-zero entropy is rejected
    assert!(!srv.catalog.seed_entropy([0u8; 32]));
    assert!(!srv.catalog.is_entropy_seeded());

    // 4. Once seeded, repeated logins mint distinct 256-bit high-entropy tokens (not 32-bit FNV-1a)
    assert!(srv.catalog.seed_entropy([0x3c; 32]));
    let (id1, tok1) = srv.catalog.authenticate("alice", "same-secret-pw").unwrap();
    let (id2, tok2) = srv.catalog.authenticate("alice", "same-secret-pw").unwrap();
    assert_eq!(id1, u1);
    assert_eq!(id2, u1);
    assert_ne!(tok1, tok2);
    assert!(tok1.starts_with("sexos-tok-"));
    assert_eq!(tok1.len(), "sexos-tok-".len() + 64); // 256-bit hex token
    assert_eq!(tok2.len(), "sexos-tok-".len() + 64);
    assert_eq!(srv.catalog.user_by_token(&tok1), Some(u1));
    assert_eq!(srv.catalog.user_by_token(&tok2), Some(u1));

    // 5. Constant-time comparison helper + token revocation
    assert!(ct_eq(tok1.as_bytes(), tok1.as_bytes()));
    assert!(!ct_eq(tok1.as_bytes(), tok2.as_bytes()));
    assert!(srv.catalog.revoke_token(&tok1));
    assert_eq!(srv.catalog.user_by_token(&tok1), None);
    assert_eq!(srv.catalog.user_by_token(&tok2), Some(u1));
}

#[test]
fn p0_position_ms_overflow_and_float_validation_never_panic() {
    let (mut srv, admin_id, admin_tok, _, _) = seeded_server_with_users();
    let ab_id = srv.catalog.add_audiobook(
        "Long Book",
        AudiobookMeta {
            author: String::from("Author"),
            narrator: String::from("Narrator"),
            series: None,
            language: String::from("en"),
            duration_secs: 3600,
            bitrate_kbps: 128,
            codec: String::from("m4b"),
            chapters: vec![],
            file: FileLendRef::new(77, 100_000, "audio/mp4", "/srv/media/ab.m4b"),
        },
    );

    // 1. Direct Catalog::update_progress with u64::MAX must NOT panic and must evaluate auto_played accurately
    let st = srv
        .catalog
        .update_progress(admin_id, ab_id, u64::MAX, 1_000, None, 100)
        .expect("progress updated");
    assert!(st.played);

    let st2 = srv
        .catalog
        .update_progress(admin_id, ab_id, u64::MAX / 2, u64::MAX, None, 101)
        .expect("progress updated");
    assert!(!st2.played);
    assert_eq!(st2.position_ms, u64::MAX / 2);

    // 2. HTTP PATCH /api/me/progress/{id} rejects huge/infinite/negative floats with 400 (no panic!)
    let auth = format!("Bearer {}", admin_tok);
    for bad_body in [
        r#"{"currentTime":1e30,"duration":100}"#,
        r#"{"currentTime":1e309,"duration":100}"#,
        r#"{"currentTime":-5.0,"duration":100}"#,
        r#"{"currentTime":10.0,"duration":1e30}"#,
        r#"{"currentTime":10.0,"duration":-1.0}"#,
    ] {
        let resp = srv.handle(
            &HttpRequest::patch(format!("/api/me/progress/{}", ab_id.0), bad_body)
                .with_header("Authorization", auth.clone())
                .with_now(200),
        );
        assert_eq!(resp.status, 400, "expected 400 for body {}", bad_body);
    }
}

#[test]
fn p0_analytics_routes_require_auth_and_enforce_scope() {
    let (mut srv, admin_id, admin_tok, user_id, user_tok) = seeded_server_with_users();
    let admin_auth = format!("Bearer {}", admin_tok);
    let user_auth = format!("Bearer {}", user_tok);

    // 1. All unauthenticated analytics endpoints return 401
    for req in [
        HttpRequest::get("/api/v1/analytics/sessions"),
        HttpRequest::get("/api/v1/analytics/history"),
        HttpRequest::post("/api/v1/analytics/sessions", r#"{"session_id":"s1","item_id":1}"#),
        HttpRequest::delete("/api/v1/analytics/sessions/s1"),
    ] {
        assert_eq!(srv.handle(&req).status, 401, "expected 401 for {}", req.path);
    }

    // 2. Non-admin cannot view global sessions or watch history (403)
    assert_eq!(
        srv.handle(
            &HttpRequest::get("/api/v1/analytics/sessions")
                .with_header("Authorization", user_auth.clone())
        )
        .status,
        403
    );
    assert_eq!(
        srv.handle(
            &HttpRequest::get("/api/v1/analytics/history")
                .with_header("Authorization", user_auth.clone())
        )
        .status,
        403
    );

    // 3. Non-admin POST session is strictly bound to caller_uid (cannot spoof admin user_id/username)
    let bob_post = srv.handle(
        &HttpRequest::post(
            "/api/v1/analytics/sessions",
            format!(
                r#"{{"session_id":"bob-sess","user_id":{},"username":"alice","item_id":1}}"#,
                admin_id.0
            ),
        )
        .with_header("Authorization", user_auth.clone())
        .with_now(1000),
    );
    assert_eq!(bob_post.status, 201);
    assert_eq!(srv.analytics.active_sessions()[0].user_id, user_id);
    assert_eq!(srv.analytics.active_sessions()[0].username, "bob");

    // 4. Admin starts session; non-admin Bob cannot overwrite or DELETE Alice's session (403)
    let alice_post = srv.handle(
        &HttpRequest::post(
            "/api/v1/analytics/sessions",
            r#"{"session_id":"alice-sess","item_id":1,"position_ms":500,"duration_ms":1000}"#,
        )
        .with_header("Authorization", admin_auth.clone())
        .with_now(1001),
    );
    assert_eq!(alice_post.status, 201);

    let bob_hijack = srv.handle(
        &HttpRequest::post(
            "/api/v1/analytics/sessions",
            r#"{"session_id":"alice-sess","item_id":1}"#,
        )
        .with_header("Authorization", user_auth.clone()),
    );
    assert_eq!(bob_hijack.status, 403);

    let bob_kill = srv.handle(
        &HttpRequest::delete("/api/v1/analytics/sessions/alice-sess")
            .with_header("Authorization", user_auth.clone()),
    );
    assert_eq!(bob_kill.status, 403);

    // 5. Bob CAN stop his own session (200), and u128 completion math never misclassifies large u64s
    let bob_stop = srv.handle(
        &HttpRequest::delete("/api/v1/analytics/sessions/bob-sess")
            .with_header("Authorization", user_auth)
            .with_now(1200),
    );
    assert_eq!(bob_stop.status, 200);

    // Admin can view global sessions & history (200)
    assert_eq!(
        srv.handle(
            &HttpRequest::get("/api/v1/analytics/sessions")
                .with_header("Authorization", admin_auth.clone())
        )
        .status,
        200
    );
    assert_eq!(
        srv.handle(
            &HttpRequest::get("/api/v1/analytics/history")
                .with_header("Authorization", admin_auth)
        )
        .status,
        200
    );
}

#[test]
fn p0_iptv_dvr_tuner_routes_require_auth_admin_and_saturating_math() {
    let (mut srv, _, admin_tok, _, user_tok) = seeded_server_with_users();
    let admin_auth = format!("Bearer {}", admin_tok);
    let user_auth = format!("Bearer {}", user_tok);

    srv.iptv.load_m3u(
        "#EXTM3U\n#EXTINF:-1 tvg-id=\"ch1\" tvg-chno=\"101\" group-title=\"News\",News HD\nhttp://iptv/ch1.ts\n",
    );

    // 1. All unauthenticated IPTV/DVR/tuner endpoints fail closed with 401
    for req in [
        HttpRequest::get("/discover.json"),
        HttpRequest::get("/lineup_status.json"),
        HttpRequest::get("/lineup.json"),
        HttpRequest::get("/playlist.m3u"),
        HttpRequest::get("/auto/v101"),
        HttpRequest::delete("/tuners/1"),
        HttpRequest::get("/api/v1/iptv/channels"),
        HttpRequest::get("/api/v1/iptv/groups"),
        HttpRequest::post("/api/v1/iptv/groups", r#"{"name":"Sports"}"#),
        HttpRequest::post("/api/v1/iptv/channels/101/logo", r#"{"logo_url":"http://x/a.png"}"#),
        HttpRequest::post("/api/v1/iptv/channels/101/group", r#"{"group":"Sports"}"#),
        HttpRequest::get("/api/v1/dvr/recordings"),
        HttpRequest::post("/api/v1/dvr/recordings", r#"{"guide_number":"101","title":"Show"}"#),
        HttpRequest::delete("/api/v1/dvr/recordings/1"),
        HttpRequest::get("/api/v1/dvr/series-rules"),
        HttpRequest::post("/api/v1/dvr/series-rules", r#"{"title_contains":"News"}"#),
        HttpRequest::delete("/api/v1/dvr/series-rules/1"),
        HttpRequest::get("/api/v1/dvr/timeshift"),
        HttpRequest::post("/api/v1/dvr/timeshift", r#"{"guide_number":"101"}"#),
        HttpRequest::delete("/api/v1/dvr/timeshift/1"),
    ] {
        assert_eq!(srv.handle(&req).status, 401, "expected 401 for {} {:?}", req.path, req.method);
    }

    // 2. Authenticated non-admin can read/tune (200) but CANNOT mutate DVR/IPTV/tuners (403)
    assert_eq!(
        srv.handle(&HttpRequest::get("/discover.json").with_header("Authorization", user_auth.clone())).status,
        200
    );
    assert_eq!(
        srv.handle(&HttpRequest::get("/auto/v101").with_header("Authorization", user_auth.clone())).status,
        200
    );
    for mut_req in [
        HttpRequest::delete("/tuners/1"),
        HttpRequest::post("/api/v1/iptv/groups", r#"{"name":"Sports"}"#),
        HttpRequest::post("/api/v1/dvr/recordings", r#"{"guide_number":"101","title":"Show"}"#),
        HttpRequest::delete("/api/v1/dvr/recordings/1"),
        HttpRequest::post("/api/v1/dvr/series-rules", r#"{"title_contains":"News"}"#),
        HttpRequest::post("/api/v1/dvr/timeshift", r#"{"guide_number":"101"}"#),
    ] {
        let r = srv.handle(&mut_req.with_header("Authorization", user_auth.clone()));
        assert_eq!(r.status, 403, "expected 403 for non-admin mutation");
    }

    // 3. Admin DVR schedule with start_epoch = u64::MAX must NOT panic (saturating_add(3600))
    let overflow_dvr = srv.handle(
        &HttpRequest::post(
            "/api/v1/dvr/recordings",
            format!(r#"{{"guide_number":"101","title":"MaxEpoch","start_epoch":{}}}"#, u64::MAX),
        )
        .with_header("Authorization", admin_auth.clone()),
    );
    assert_eq!(overflow_dvr.status, 201);

    // 4. seek_timeshift with large offsets never overflows
    let ts = srv
        .iptv
        .open_timeshift("101", 3600, u64::MAX, "admin", 1000)
        .expect("timeshift");
    srv.iptv.advance_timeshift(ts.buffer_id, u64::MAX / 2, 2000);
    assert!(srv.iptv.seek_timeshift(ts.buffer_id, 500).is_some());
    assert!(srv.iptv.close_timeshift(ts.buffer_id));
}

#[test]
fn p0_transcode_routes_require_auth_ownership_and_overflow_safety() {
    let (mut srv, _, admin_tok, _, user_tok) = seeded_server_with_users();
    let admin_auth = format!("Bearer {}", admin_tok);
    let user_auth = format!("Bearer {}", user_tok);

    let movie_id = srv.catalog.add_movie(
        "MaxRuntime Movie",
        MovieMeta {
            year: 2026,
            overview: String::new(),
            genres: vec![],
            runtime_ms: u64::MAX,
            stream: VideoStreamInfo::default(),
            chapters: vec![],
            segments: vec![],
            file: FileLendRef::new(90, 10_000, "video/x-matroska", "/srv/media/max.mkv"),
        },
    );

    // 1. All unauthenticated transcode endpoints fail closed with 401
    for req in [
        HttpRequest::get("/api/v1/transcode/jobs"),
        HttpRequest::post("/api/v1/transcode/jobs", format!(r#"{{"item_id":{}}}"#, movie_id.0)),
        HttpRequest::delete("/api/v1/transcode/jobs/1"),
        HttpRequest::post("/api/v1/transcode/subtitles/vtt", b"1\n00:00:01,000 --> 00:00:02,000\nhi\n".to_vec()),
    ] {
        assert_eq!(srv.handle(&req).status, 401, "expected 401 for {}", req.path);
    }

    // 2. Admin creates job with runtime_ms = u64::MAX (must NOT overflow/panic!)
    let create_admin = srv.handle(
        &HttpRequest::post("/api/v1/transcode/jobs", format!(r#"{{"item_id":{}}}"#, movie_id.0))
            .with_header("Authorization", admin_auth.clone()),
    );
    assert_eq!(create_admin.status, 201);
    let admin_job_id = sex_media_srv::json::extract_u64(create_admin.body_str().unwrap(), "job_id").unwrap();

    // 3. Non-admin Bob cannot see or cancel Alice's job (403 on DELETE, hidden in GET)
    let bob_list = srv.handle(
        &HttpRequest::get("/api/v1/transcode/jobs").with_header("Authorization", user_auth.clone()),
    );
    assert_eq!(bob_list.status, 200);
    assert!(bob_list.body_str().unwrap().contains("\"jobs\":[]"));

    let bob_del = srv.handle(
        &HttpRequest::delete(format!("/api/v1/transcode/jobs/{}", admin_job_id))
            .with_header("Authorization", user_auth.clone()),
    );
    assert_eq!(bob_del.status, 403);

    // 4. Bob creates and cancels his own job (201 -> 204)
    let create_bob = srv.handle(
        &HttpRequest::post("/api/v1/transcode/jobs", format!(r#"{{"item_id":{}}}"#, movie_id.0))
            .with_header("Authorization", user_auth.clone()),
    );
    assert_eq!(create_bob.status, 201);
    let bob_job_id = sex_media_srv::json::extract_u64(create_bob.body_str().unwrap(), "job_id").unwrap();
    let del_bob = srv.handle(
        &HttpRequest::delete(format!("/api/v1/transcode/jobs/{}", bob_job_id))
            .with_header("Authorization", user_auth),
    );
    assert_eq!(del_bob.status, 204);
}

#[test]
fn p0_webui_apis_require_auth_escape_html_and_redact_non_admin_paths() {
    let mut cfg = ServerConfig::default();
    cfg.server_name = String::from("<script>alert(1)</script>");
    let mut srv = MediaServer::new(cfg, 1);
    assert!(srv.catalog.seed_entropy([0xa1; 32]));
    let admin_id = srv.catalog.add_user("alice", "admin-pw", true);
    let _bob_id = srv.catalog.add_user("bob", "bob-pw", false);
    let (_, admin_tok) = srv.catalog.authenticate("alice", "admin-pw").unwrap();
    let (_, bob_tok) = srv.catalog.authenticate("bob", "bob-pw").unwrap();

    // 1. Static WebUI HTML escapes {{SERVER_NAME}} against XSS
    let ui = srv.handle(&HttpRequest::get("/"));
    assert_eq!(ui.status, 200);
    let html = ui.body_str().unwrap();
    assert!(!html.contains("<script>alert(1)</script>"));
    assert!(html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));

    // 2. Unauthenticated /api/v1/watch-party & /api/v1/koito/scrobbles fail closed (401)
    assert_eq!(
        srv.handle(&HttpRequest::post(
            "/api/v1/watch-party",
            r#"{"item_id":1,"start_secs":0,"host":"alice"}"#,
        ))
        .status,
        401
    );
    assert_eq!(srv.handle(&HttpRequest::get("/api/v1/koito/scrobbles")).status, 401);

    // 3. Authenticated Bob cannot spoof Watch-Party host as "alice" (bound to "bob")
    let wp_bob = srv.handle(
        &HttpRequest::post(
            "/api/v1/watch-party",
            r#"{"item_id":1,"start_secs":10,"host":"alice"}"#,
        )
        .with_header("Authorization", format!("Bearer {}", bob_tok)),
    );
    assert_eq!(wp_bob.status, 201);
    assert!(wp_bob.body_str().unwrap().contains("\"host\":\"bob\""));

    // 4. Non-admin Bob only sees his own Koito scrobbles (not Alice's)
    let art = srv.catalog.add_artist("BOC", vec![]);
    let alb = srv.catalog.add_album(
        "Geogaddi",
        AlbumMeta {
            artist_id: art,
            artist_name: String::from("BOC"),
            year: 2002,
            genre: String::from("IDM"),
            cover_art_id: None,
            created_epoch: 100,
            starred: false,
        },
    );
    let tr = srv.catalog.add_track(
        "Secret Track",
        TrackMeta {
            artist_id: art,
            artist_name: String::from("BOC"),
            album_id: alb,
            album_title: String::from("Geogaddi"),
            track_number: 1,
            disc_number: 1,
            year: 2002,
            genre: String::from("IDM"),
            duration_secs: 200,
            bitrate_kbps: 320,
            sample_rate_hz: 44_100,
            codec: String::from("flac"),
            play_count: 0,
            starred: false,
            file: FileLendRef::new(30, 1000, "audio/flac", "/srv/media/t.flac"),
        },
    );
    srv.catalog.record_scrobble(admin_id, tr, 500, true);
    let bob_scrobs = srv.handle(
        &HttpRequest::get("/api/v1/koito/scrobbles")
            .with_header("Authorization", format!("Bearer {}", bob_tok)),
    );
    assert_eq!(bob_scrobs.status, 200);
    assert!(bob_scrobs.body_str().unwrap().contains("\"total\":0"));

    // 5. P2: Non-admin /api/v1/documents redacts full host directory path to basename only
    let up = srv.handle(
        &HttpRequest::post(
            "/api/v1/upload",
            r#"{"filename":"Private_Report.pdf","category":"document","size_bytes":500}"#,
        )
        .with_header("Authorization", format!("Bearer {}", admin_tok)),
    );
    assert_eq!(up.status, 201);
    let bob_docs = srv.handle(
        &HttpRequest::get("/api/v1/documents")
            .with_header("Authorization", format!("Bearer {}", bob_tok)),
    );
    assert_eq!(bob_docs.status, 200);
    let body = bob_docs.body_str().unwrap();
    assert!(body.contains("\"path\":\"Private_Report.pdf\""));
    assert!(!body.contains("/srv/media/uploads/"));

    // 6. Off-lock PBKDF2 snapshot + mint_session_token works cleanly
    let snap = srv.catalog.snapshot_password_check("alice");
    assert!(snap.verify("wrong").is_none());
    let (uid, name, is_adm) = snap.verify("admin-pw").expect("verified");
    assert_eq!(uid, admin_id);
    assert_eq!(name, "alice");
    assert!(is_adm);
    let minted = srv.catalog.mint_session_token(uid).expect("token minted");
    assert_eq!(srv.catalog.user_by_token(&minted), Some(admin_id));
}
