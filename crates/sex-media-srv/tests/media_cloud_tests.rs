// SPDX-License-Identifier: GPL-3.0-only
//! Integration tests for Brootlite / Qupid Media Cloud unified features:
//! ingest/auto-classifier/CoW-reflink, DVR/time-shift/Dispatcharr, Tracearr analytics,
//! HW transcode job scheduler/segment cache/ABR/WebVTT, and embedded WebUI.

use sex_media_srv::analytics::{ActiveStreamSession, StreamMethod};
use sex_media_srv::catalog::{FileLendRef, KindTag, MediaKind, MovieMeta, UserId, VideoStreamInfo};
use sex_media_srv::http::{HttpRequest, HwAccelBackend, ServerConfig, StreamDescriptor};
use sex_media_srv::ingest::{
    classify_media, AcquireImportEvent, ContainerFormat, MediaClass, ScanEntry,
};
use sex_media_srv::iptv::RecordingState;
use sex_media_srv::jellyfin::{self, ClientProfile};
use sex_media_srv::transcode::{
    extract_webvtt_from_srt, CodecBackendKind, SubtitleMode, TranscodeJobState,
};
use sex_media_srv::MediaServer;

#[test]
fn ingest_magic_classifier_cow_reflink_and_idempotent_scan() {
    // 1. Magic-byte classification
    let flac_magic = [
        b'f', b'L', b'a', b'C', 0, 0, 0, 34, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        // 96000 Hz = 0x17700 -> bytes 18..21 = 0x17, 0x70, 0x00
        0x17, 0x70, 0x00, 0x00,
    ];
    let cls_flac = classify_media("/srv/media/music/Boards of Canada/Geogaddi/01 - Ready Lets Go.flac", &flac_magic, None);
    assert_eq!(cls_flac.container, ContainerFormat::Flac);
    assert_eq!(cls_flac.class, MediaClass::Music);

    let cls_pdf_doc = classify_media("/srv/docs/Q4_Report.pdf", b"%PDF-1.7", None);
    assert_eq!(cls_pdf_doc.container, ContainerFormat::Pdf);
    assert_eq!(cls_pdf_doc.class, MediaClass::Document);

    let cls_pdf_book = classify_media("/srv/books/Rust_Programming.pdf", b"%PDF-1.7", None);
    assert_eq!(cls_pdf_book.class, MediaClass::Book);

    let cls_ep = classify_media("/srv/tv/Severance.S02E03.2160p.WEB-DL.HEVC.mkv", b"\x1A\x45\xDF\xA3", None);
    assert_eq!(cls_ep.class, MediaClass::Episode);

    let cls_photo = classify_media("/srv/photos/IMG_2042.jpg", b"\xFF\xD8\xFF\xE0", None);
    assert_eq!(cls_photo.class, MediaClass::Photo);

    let cls_hv = classify_media("/srv/photos/DCIM/VID_0099.mp4", &[], None);
    assert_eq!(cls_hv.class, MediaClass::HomeVideo);

    let cls_ab = classify_media("/srv/audiobooks/Frank Herbert - Dune.m4b", &[], None);
    assert_eq!(cls_ab.class, MediaClass::Audiobook);

    // 2. Full pipeline: upload + CoW-reflink + library scan
    let mut srv = MediaServer::default();
    assert!(srv.catalog.seed_entropy([0x5a; 32]));
    srv.catalog.add_user("admin", "test-admin-pw", true);
    let (_, admin_tok) = srv
        .catalog
        .authenticate("admin", "test-admin-pw")
        .expect("admin auth token");
    let auth_hdr = format!("Bearer {}", admin_tok);
    let rec_flac = srv
        .ingest
        .ingest_upload(
            &mut srv.catalog,
            "/srv/media/music/Boards of Canada/Geogaddi/01 - Ready Lets Go.flac",
            &flac_magic,
            FileLendRef::new(101, 28_000_000, "audio/flac", "/srv/media/music/Boards of Canada/Geogaddi/01 - Ready Lets Go.flac"),
            None,
            1_700_000_000,
        )
        .expect("flac ingested");
    assert_eq!(rec_flac.class, MediaClass::Music);
    assert!(srv.ingest.artwork_for(rec_flac.item_id).is_some());
    if let MediaKind::Track(t) = &srv.catalog.get(rec_flac.item_id).unwrap().kind {
        assert_eq!(t.artist_name, "Boards of Canada");
        assert_eq!(t.album_title, "Geogaddi");
        assert_eq!(t.sample_rate_hz, 96_000);
    } else {
        panic!("expected Track");
    }

    // Zero-copy sex-acquire CoW-reflink import hook
    let cow = srv
        .ingest
        .ingest_cow_reflink(
            &mut srv.catalog,
            AcquireImportEvent {
                source_path: String::from("/srv/acquire/complete/Dune.Part.Two.2024.2160p.HEVC.HDR.mkv"),
                dest_path: String::from("/srv/media/movies/Dune.Part.Two.2024.2160p.HEVC.HDR.mkv"),
                inode: 202,
                size_bytes: 24_000_000_000,
                reflink_cow: true,
                sha256_hex: Some(String::from("deadbeef")),
                release_title: None,
                category_hint: None,
                header_bytes: b"\x1A\x45\xDF\xA3".to_vec(),
                now_epoch: 1_700_000_100,
            },
        )
        .expect("cow reflink ingested");
    assert!(cow.reflink_cow);
    assert_eq!(cow.class, MediaClass::Movie);
    assert_eq!(cow.title, "Dune Part Two");

    // Idempotent library scan
    let entries = vec![
        ScanEntry {
            path: String::from("/srv/media/movies/Dune.Part.Two.2024.2160p.HEVC.HDR.mkv"),
            inode: 202,
            size_bytes: 24_000_000_000,
            header_bytes: b"\x1A\x45\xDF\xA3".to_vec(),
            mtime_epoch: 1_700_000_100,
        },
        ScanEntry {
            path: String::from("/srv/docs/Architecture_Notes.md"),
            inode: 303,
            size_bytes: 4096,
            header_bytes: b"# SexOS Architecture".to_vec(),
            mtime_epoch: 1_700_000_200,
        },
        ScanEntry {
            path: String::from("/srv/photos/Sunset.png"),
            inode: 304,
            size_bytes: 2_500_000,
            header_bytes: b"\x89PNG\r\n\x1a\n".to_vec(),
            mtime_epoch: 1_700_000_250,
        },
    ];
    let rep = srv.ingest.scan_entries(&mut srv.catalog, &entries, 1_700_000_300);
    assert_eq!(rep.scanned, 3);
    assert_eq!(rep.skipped_existing, 1);
    assert_eq!(rep.indexed, 2);

    // HTTP endpoints: POST /api/v1/upload, POST /api/v1/ingest/cow-reflink, GET /api/v1/library/summary
    let up = srv.handle(
        &HttpRequest::post(
            "/api/v1/upload",
            r#"{"filename":"Tax_2026.pdf","category":"document","size_bytes":12000}"#,
        )
        .with_header("Authorization", auth_hdr.clone()),
    );
    assert_eq!(up.status, 201);
    assert!(up.body_str().unwrap().contains("\"class\":\"document\""));

    let cow_http = srv.handle(
        &HttpRequest::post(
            "/api/v1/ingest/cow-reflink",
            r#"{"dest_path":"/srv/tv/Andor.S02E01.1080p.WEB-DL.mkv","inode":404,"size_bytes":3500000000,"reflink_cow":true}"#,
        )
        .with_header("Authorization", auth_hdr.clone()),
    );
    assert_eq!(cow_http.status, 201);
    assert!(cow_http.body_str().unwrap().contains("\"class\":\"episode\""));

    let summary = srv.handle(
        &HttpRequest::get("/api/v1/library/summary").with_header("Authorization", auth_hdr.clone()),
    );
    assert_eq!(summary.status, 200);
    let s = summary.body_str().unwrap();
    assert!(s.contains("\"movies\":1"));
    assert!(s.contains("\"episodes\":1"));
    assert!(s.contains("\"tracks\":1"));
    assert!(s.contains("\"documents\":2"));
    assert!(s.contains("\"photos\":1"));

    let docs = srv.handle(
        &HttpRequest::get("/api/v1/documents").with_header("Authorization", auth_hdr.clone()),
    );
    assert_eq!(docs.status, 200);
    assert!(docs.body_str().unwrap().contains("Tax 2026"));

    let photos = srv.handle(
        &HttpRequest::get("/api/v1/photos").with_header("Authorization", auth_hdr),
    );
    assert_eq!(photos.status, 200);
    assert!(photos.body_str().unwrap().contains("Sunset"));
}

#[test]
fn dvr_series_pass_timeshift_and_dispatcharr_groups() {
    let mut srv = MediaServer::new(ServerConfig::default(), 2);
    let m3u = "#EXTM3U url-tvg=\"http://epg.local/guide.xml\"\n\
        #EXTINF:-1 tvg-id=\"sci.hd\" tvg-chno=\"201\" group-title=\"SciFi\",SciFi HD\n\
        http://upstream.local/scifi.ts\n\
        #EXTINF:-1 tvg-id=\"news.hd\" tvg-chno=\"202\" group-title=\"News\",News HD\n\
        http://upstream.local/news.ts\n";
    assert_eq!(srv.iptv.load_m3u(m3u), 2);

    let xmltv = r#"<tv>
        <programme start="20261209200000 +0000" stop="20261209210000 +0000" channel="sci.hd">
            <title>Star Trek: Strange New Worlds</title>
            <category>Sci-Fi</category>
        </programme>
        <programme start="20261209210000 +0000" stop="20261209220000 +0000" channel="sci.hd">
            <title>Star Trek: Lower Decks</title>
            <category>Sci-Fi</category>
        </programme>
    </tv>"#;
    assert_eq!(srv.iptv.load_xmltv(xmltv), 2);

    // Channel group & logo management (Dispatcharr replacement)
    assert!(srv.iptv.set_channel_logo("201", "http://logos.local/scifi.png"));
    assert!(srv.iptv.set_group_enabled("News", false));
    assert_eq!(srv.iptv.visible_channels().len(), 1);
    assert_eq!(srv.iptv.visible_channels()[0].guide_number, "201");

    // Series-pass rule automatically schedules both Star Trek episodes
    let rule_id = srv.iptv.add_series_pass("Star Trek", Some(String::from("sci.hd")), None, 60, 120, 5);
    assert_eq!(rule_id, 1);
    let start_epoch = sex_media_srv::iptv::parse_xmltv_time("20261209200000 +0000").unwrap();
    let scheduled = srv.iptv.apply_series_passes(start_epoch - 3600);
    assert_eq!(scheduled, 2);
    // Applying again does not duplicate
    assert_eq!(srv.iptv.apply_series_passes(start_epoch - 3600), 0);

    // DVR state machine: Scheduled -> Recording -> Completed
    let tick1 = srv.iptv.tick_dvr(start_epoch - 30); // inside 60s pre-pad window
    assert_eq!(tick1.started, vec![1]);
    assert_eq!(srv.iptv.recordings[0].state, RecordingState::Recording);
    assert_eq!(srv.iptv.tuners.active_count(), 1);

    // Time-shift ring buffer takes tuner #2
    let ts_buf = srv
        .iptv
        .open_timeshift("201", 1800, 256 * 1024 * 1024, "livingroom", start_epoch)
        .expect("timeshift opened");
    assert_eq!(srv.iptv.tuners.active_count(), 2);
    srv.iptv.advance_timeshift(ts_buf.buffer_id, 10_000_000, start_epoch + 300);
    assert!(srv.iptv.pause_timeshift(ts_buf.buffer_id, true));
    assert!(srv.iptv.seek_timeshift(ts_buf.buffer_id, 120).is_some());
    assert!(srv.iptv.close_timeshift(ts_buf.buffer_id));
    assert_eq!(srv.iptv.tuners.active_count(), 1);

    // Complete recording #1 after stop + post_pad
    let tick2 = srv.iptv.tick_dvr(start_epoch + 3600 + 120);
    assert!(tick2.completed.contains(&1));
    assert_eq!(srv.iptv.recordings[0].state, RecordingState::Completed);

    // HTTP endpoints for IPTV/DVR
    assert!(srv.catalog.seed_entropy([0x5b; 32]));
    srv.catalog.add_user("admin", "pw", true);
    let (_, tok) = srv.catalog.authenticate("admin", "pw").unwrap();
    let auth = format!("Bearer {}", tok);

    let ch_resp = srv.handle(
        &HttpRequest::get("/api/v1/iptv/channels")
            .with_header("Authorization", auth.clone())
            .with_now(start_epoch + 10),
    );
    assert_eq!(ch_resp.status, 200);
    assert!(ch_resp.body_str().unwrap().contains("Star Trek: Strange New Worlds"));

    let rec_resp = srv.handle(
        &HttpRequest::get("/api/v1/dvr/recordings").with_header("Authorization", auth),
    );
    assert_eq!(rec_resp.status, 200);
    assert!(rec_resp.body_str().unwrap().contains("\"state\":\"completed\""));
}

#[test]
fn tracearr_analytics_sessions_bandwidth_and_leaderboards() {
    let mut srv = MediaServer::default();
    assert!(srv.catalog.seed_entropy([0x5c; 32]));
    let u1 = srv.catalog.add_user("alice", "pw", true);
    let u2 = srv.catalog.add_user("bob", "pw", false);
    let (_, alice_tok) = srv.catalog.authenticate("alice", "pw").unwrap();
    let alice_auth = format!("Bearer {}", alice_tok);

    let m1 = srv.catalog.add_movie(
        "Blade Runner 2049",
        MovieMeta {
            year: 2017,
            overview: String::new(),
            genres: vec![String::from("Sci-Fi")],
            runtime_ms: 9_840_000,
            stream: VideoStreamInfo::default(),
            chapters: Vec::new(),
            segments: Vec::new(),
            file: FileLendRef::new(500, 18_000_000_000, "video/x-matroska", "/srv/movies/BR2049.mkv"),
        },
    );

    srv.analytics.upsert_session(ActiveStreamSession {
        session_id: String::from("s-alice"),
        user_id: u1,
        username: String::from("alice"),
        device_name: String::from("Apple TV 4K"),
        client_app: String::from("Brootlite TV"),
        ip_addr: String::from("10.0.0.11"),
        item_id: m1,
        item_title: String::from("Blade Runner 2049"),
        item_kind: "Movie",
        method: StreamMethod::DirectPlay,
        video_codec: String::from("hevc"),
        audio_codec: String::from("eac3"),
        resolution: String::from("2160p"),
        bitrate_kbps: 24_000,
        bandwidth_kbps: 26_000,
        position_ms: 1_800_000,
        duration_ms: 9_840_000,
        paused: false,
        started_epoch: 1000,
        last_heartbeat_epoch: 1000,
    });

    srv.analytics.upsert_session(ActiveStreamSession {
        session_id: String::from("s-bob"),
        user_id: u2,
        username: String::from("bob"),
        device_name: String::from("Pixel 9"),
        client_app: String::from("Brootlite Mobile"),
        ip_addr: String::from("10.0.0.22"),
        item_id: m1,
        item_title: String::from("Blade Runner 2049"),
        item_kind: "Movie",
        method: StreamMethod::Transcode(HwAccelBackend::IntelQuickSyncVaapi),
        video_codec: String::from("h264"),
        audio_codec: String::from("aac"),
        resolution: String::from("720p"),
        bitrate_kbps: 4_000,
        bandwidth_kbps: 4_500,
        position_ms: 600_000,
        duration_ms: 9_840_000,
        paused: false,
        started_epoch: 1100,
        last_heartbeat_epoch: 1100,
    });

    // GET /api/v1/analytics/sessions
    let sess_resp = srv.handle(
        &HttpRequest::get("/api/v1/analytics/sessions")
            .with_header("Authorization", alice_auth.clone()),
    );
    assert_eq!(sess_resp.status, 200);
    let body = sess_resp.body_str().unwrap();
    assert!(body.contains("\"active_count\":2"));
    assert!(body.contains("\"total_bandwidth_kbps\":30500"));
    assert!(body.contains("\"transcode_count\":1"));
    assert!(body.contains("transcode_qsv_vaapi"));

    // Stop Alice's session -> archived to watch history
    let stop_resp = srv.handle(
        &HttpRequest::delete("/api/v1/analytics/sessions/s-alice")
            .with_header("Authorization", alice_auth.clone())
            .with_now(4600),
    );
    assert_eq!(stop_resp.status, 200);
    assert_eq!(srv.analytics.active_sessions().len(), 1);
    assert_eq!(srv.analytics.history().len(), 1);

    // GET /api/v1/analytics/history with leaderboard
    let hist_resp = srv.handle(
        &HttpRequest::get("/api/v1/analytics/history")
            .with_header("Authorization", alice_auth)
            .with_now(4700),
    );
    assert_eq!(hist_resp.status, 200);
    let hbody = hist_resp.body_str().unwrap();
    assert!(hbody.contains("\"leaderboard\""));
    assert!(hbody.contains("\"alice\""));
    assert!(hbody.contains("\"top_items\""));
}

#[test]
fn transcode_scheduler_segment_cache_abr_and_webvtt() {
    let mut srv = MediaServer::new(
        ServerConfig {
            hw_accel: HwAccelBackend::NvidiaNvdecNvenc,
            ..ServerConfig::default()
        },
        4,
    );
    assert_eq!(srv.transcode.backend, CodecBackendKind::NvencNvdec);

    let stream = VideoStreamInfo {
        container: String::from("mkv"),
        video_codec: String::from("hevc"),
        width: 3840,
        height: 2160,
        bitrate_kbps: 24_000,
        hdr: true,
        audio_codec: String::from("truehd"),
        audio_channels: 8,
        audio_bitrate_kbps: 3000,
    };
    let file = FileLendRef::new(777, 30_000_000_000, "video/x-matroska", "/srv/movies/4K.mkv");
    let item_id = srv.catalog.add_movie(
        "4K HDR Demo",
        MovieMeta {
            year: 2026,
            overview: String::new(),
            genres: Vec::new(),
            runtime_ms: 120_000,
            stream: stream.clone(),
            chapters: Vec::new(),
            segments: Vec::new(),
            file: file.clone(),
        },
    );

    let client = ClientProfile {
        max_bitrate_kbps: 8_000,
        max_height: 1080,
        supports_hdr: false,
        ..ClientProfile::default()
    };
    let decision = jellyfin::plan_playback(&stream, &client, HwAccelBackend::NvidiaNvdecNvenc);
    let job_id = srv.transcode.schedule_from_decision(
        "sess-4k",
        item_id,
        &stream,
        file,
        120_000,
        6,
        &decision,
        SubtitleMode::BurnIn {
            track_index: 0,
            language: String::from("eng"),
            format: String::from("pgs"),
        },
        1000,
    );
    assert_eq!(srv.transcode.jobs()[0].state, TranscodeJobState::Running);

    // First segment request -> cache miss; second -> cache hit
    let (seg0, hit1) = srv.transcode.request_segment(job_id, 0, 1001).unwrap();
    assert!(!hit1);
    assert!(matches!(seg0, StreamDescriptor::HlsSegment { hw_accel: HwAccelBackend::NvidiaNvdecNvenc, .. }));
    let (_seg0_again, hit2) = srv.transcode.request_segment(job_id, 0, 1002).unwrap();
    assert!(hit2);
    assert_eq!(srv.transcode.cache_hits, 1);
    assert_eq!(srv.transcode.cache_misses, 1);

    // ABR bandwidth step-down when network drops to 2 Mbps
    let (h, kbps) = srv.transcode.adapt_session_bandwidth(job_id, 2_000).unwrap();
    assert_eq!(h, 480);
    assert_eq!(kbps, 1_500);

    // SRT -> WebVTT extraction
    let srt = "1\n00:00:01,250 --> 00:00:04,500\nHello SexOS\n";
    let vtt = extract_webvtt_from_srt(srt);
    assert!(vtt.starts_with("WEBVTT\n\n"));
    assert!(vtt.contains("00:00:01.250 --> 00:00:04.500"));

    assert!(srv.catalog.seed_entropy([0x5d; 32]));
    srv.catalog.add_user("admin", "pw", true);
    let (_, tok) = srv.catalog.authenticate("admin", "pw").unwrap();
    let jobs_resp = srv.handle(
        &HttpRequest::get("/api/v1/transcode/jobs")
            .with_header("Authorization", format!("Bearer {}", tok)),
    );
    assert_eq!(jobs_resp.status, 200);
    assert!(jobs_resp.body_str().unwrap().contains("\"backend\":\"nvenc-nvdec\""));
}

#[test]
fn webui_dark_mode_tabs_watch_party_and_koito_endpoint() {
    let mut srv = MediaServer::default();
    assert!(srv.catalog.seed_entropy([0x5e; 32]));
    srv.catalog.add_user("admin", "sexos", true);
    let (_, tok) = srv.catalog.authenticate("admin", "sexos").unwrap();
    let auth = format!("Bearer {}", tok);

    let ui = srv.handle(&HttpRequest::get("/"));
    assert_eq!(ui.status, 200);
    assert_eq!(ui.content_type, "text/html; charset=utf-8");
    let html = ui.body_str().unwrap();
    assert!(html.contains("#0d0f14"));
    assert!(html.contains("#c084fc"));
    assert!(html.contains("Brootlite / Qupid Media Cloud"));
    assert!(html.contains("Live Streams (Tracearr)"));
    assert!(html.contains("Multipass"));
    assert!(html.contains("Watch Party"));
    assert!(html.contains("Koito"));

    let wp = srv.handle(
        &HttpRequest::post("/api/v1/watch-party", r#"{"item_id":42,"start_secs":120,"host":"admin"}"#)
            .with_header("Authorization", auth.clone())
            .with_now(1_700_000_500),
    );
    assert_eq!(wp.status, 201);
    let wp_body = wp.body_str().unwrap();
    assert!(wp_body.contains("\"room_id\":\"wp-"));
    assert!(wp_body.contains("item=42&t=120"));

    let koito = srv.handle(
        &HttpRequest::get("/api/v1/koito/scrobbles").with_header("Authorization", auth),
    );
    assert_eq!(koito.status, 200);
    assert!(koito.body_str().unwrap().contains("\"scrobbles\":[]"));

    // Sanity check KindTag::Photo & KindTag::Document are publicly accessible
    assert_ne!(KindTag::Photo, KindTag::Document);
    let _ = UserId(1);
}
