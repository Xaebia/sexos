// SPDX-License-Identifier: GPL-3.0-only
//! Comprehensive unit & protocol integration tests across all 5 modules of `sex-media-srv`.

use sex_episodes::segments::Chapter as VideoChapter;
use sex_media_srv::catalog::{
    AlbumMeta, AudiobookChapter, AudiobookMeta, BookFormat, BookMeta, FileLendRef, ItemId, KindTag,
    MovieMeta, TrackMeta, VideoStreamInfo,
};
use sex_media_srv::http::{
    HttpRequest, HwAccelBackend, ResponseBody, ServerConfig, StreamDescriptor,
};
use sex_media_srv::iptv::{parse_m3u, parse_xmltv, parse_xmltv_time, TunerError};
use sex_media_srv::jellyfin::{plan_playback, ClientProfile, PlayDecision, TICKS_PER_MS};
use sex_media_srv::MediaServer;

fn sample_server() -> (MediaServer, sex_media_srv::catalog::UserId) {
    let cfg = ServerConfig {
        server_id: String::from("zima-media-01"),
        server_name: String::from("Zima SexOS Media"),
        base_url: String::from("http://zima.local:8096"),
        version: "10.9.11-sexos",
        hw_accel: HwAccelBackend::IntelQuickSyncVaapi,
        max_transcode_bitrate_kbps: 20_000,
        hls_segment_secs: 6,
    };
    let mut srv = MediaServer::new(cfg, 2);
    assert!(srv.catalog.seed_entropy([0x42; 32]));
    let uid = srv.catalog.add_user("alice", "s3cret", true);
    (srv, uid)
}

fn alice_token(srv: &mut MediaServer) -> String {
    srv.catalog
        .authenticate("alice", "s3cret")
        .expect("alice login")
        .1
}

// ---------------------------------------------------------------------------
// 1. Catalog: Unified Library, Episodes, Ebooks, Search, Resume, FileLendRef
// ---------------------------------------------------------------------------

#[test]
fn catalog_episode_ingestion_and_next_episode_via_sex_episodes() {
    let (mut srv, _) = sample_server();
    let chs = vec![
        VideoChapter { title: String::from("Opening"), start_ms: 10_000 },
        VideoChapter { title: String::from("Act 1"), start_ms: 100_000 },
        VideoChapter { title: String::from("Ending Credits"), start_ms: 2_500_000 },
    ];
    let ep1 = srv
        .catalog
        .ingest_episode_file(
            FileLendRef::new(101, 2_000_000_000, "video/x-matroska", "/tv/The.Expanse.S01E01.1080p.HEVC-NTb.mkv"),
            2_700_000,
            chs,
        )
        .expect("episode 1 parsed");
    let ep2_other = srv
        .catalog
        .ingest_episode_file(
            FileLendRef::new(102, 1_200_000_000, "video/x-matroska", "/tv/The.Expanse.S01E02.720p.x264-OTHER.mkv"),
            2_700_000,
            vec![],
        )
        .expect("episode 2 low-res parsed");
    let ep2_match = srv
        .catalog
        .ingest_episode_file(
            FileLendRef::new(103, 2_100_000_000, "video/x-matroska", "/tv/The.Expanse.S01E02.1080p.HEVC-NTb.mkv"),
            2_700_000,
            vec![],
        )
        .expect("episode 2 matching release parsed");

    // Verify next_episode picks the matching release group + codec + resolution!
    assert_eq!(srv.catalog.next_episode_for(ep1), Some(ep2_match));
    assert_ne!(srv.catalog.next_episode_for(ep1), Some(ep2_other));

    // Verify MediaSegments were derived from chapters via sex-episodes.
    let tok = alice_token(&mut srv);
    let seg_resp = srv.handle(
        &HttpRequest::get(format!("/MediaSegments/{}", ep1.0)).with_header("X-Emby-Token", tok),
    );
    assert_eq!(seg_resp.status, 200);
    let body = seg_resp.body_str().unwrap();
    assert!(body.contains("\"Type\":\"Intro\""));
    assert!(body.contains("\"Type\":\"Outro\""));
}

#[test]
fn catalog_ebook_ingestion_via_sex_ebook_and_zero_copy_lend() {
    let (mut srv, _) = sample_server();
    let fb2 = br#"<?xml version="1.0" encoding="utf-8"?>
    <FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0">
      <description>
        <title-info>
          <author><first-name>Frank</first-name><last-name>Herbert</last-name></author>
          <book-title>Dune</book-title>
        </title-info>
      </description>
      <body>
        <section><title><p>Book One</p></title><p>In the week before their departure to Arrakis...</p></section>
        <section><title><p>Book Two</p></title><p>Muad'Dib learned rapidly...</p></section>
      </body>
    </FictionBook>"#;

    let lend = FileLendRef::new(500, fb2.len() as u64, "application/x-fictionbook+xml", "/books/dune.fb2");
    let sub = lend.slice(10, 50);
    assert_eq!(sub.offset, 10);
    assert_eq!(sub.len, 50);
    assert_eq!(sub.inode, 500);

    let book_id = srv
        .catalog
        .ingest_ebook_bytes("dune.fb2", fb2, lend)
        .expect("FB2 parsed by sex-ebook");
    let item = srv.catalog.get(book_id).unwrap();
    assert_eq!(item.title, "Dune");
    match &item.kind {
        sex_media_srv::catalog::MediaKind::Book(b) => {
            assert_eq!(b.author, "Frank Herbert");
            assert_eq!(b.format, BookFormat::Fb2);
            assert_eq!(b.part_count, 2);
        }
        _ => panic!("expected Book"),
    }
}

#[test]
fn catalog_search_ranking_and_resume_queues() {
    let (mut srv, uid) = sample_server();
    let m1 = srv.catalog.add_movie(
        "Dune",
        MovieMeta {
            year: 2021,
            overview: String::from("Arrakis"),
            genres: vec![String::from("Sci-Fi")],
            runtime_ms: 9_300_000,
            stream: VideoStreamInfo::default(),
            chapters: vec![],
            segments: vec![],
            file: FileLendRef::new(1, 10_000, "video/x-matroska", "/movies/dune.mkv"),
        },
    );
    let m2 = srv.catalog.add_movie(
        "Dune: Part Two",
        MovieMeta {
            year: 2024,
            overview: String::from("Arrakis 2"),
            genres: vec![String::from("Sci-Fi")],
            runtime_ms: 9_960_000,
            stream: VideoStreamInfo::default(),
            chapters: vec![],
            segments: vec![],
            file: FileLendRef::new(2, 12_000, "video/x-matroska", "/movies/dune2.mkv"),
        },
    );
    let m3 = srv.catalog.add_movie(
        "Beyond the Dune Sea",
        MovieMeta {
            year: 2020,
            overview: String::new(),
            genres: vec![],
            runtime_ms: 5_000_000,
            stream: VideoStreamInfo::default(),
            chapters: vec![],
            segments: vec![],
            file: FileLendRef::new(3, 8_000, "video/x-matroska", "/movies/beyond.mkv"),
        },
    );

    let hits = srv.catalog.search("dune", Some(KindTag::Movie), 10);
    assert_eq!(hits.len(), 3);
    // Exact ("Dune") > Prefix ("Dune: Part Two") > Word-boundary ("Beyond the Dune Sea")
    assert_eq!(hits[0].id, m1);
    assert_eq!(hits[1].id, m2);
    assert_eq!(hits[2].id, m3);

    // Progress: m1 at 50% (t=100), m2 at 25% (t=200), m3 finished at 95% (t=300)
    srv.catalog.update_progress(uid, m1, 4_650_000, 0, None, 100);
    srv.catalog.update_progress(uid, m2, 2_490_000, 0, None, 200);
    srv.catalog.update_progress(uid, m3, 4_750_000, 0, None, 300);

    let queue = srv.catalog.continue_watching(uid, 10);
    assert_eq!(queue.len(), 2); // m3 excluded because >= 90% auto-played
    assert_eq!(queue[0].0.id, m2); // most recent first
    assert_eq!(queue[1].0.id, m1);
}

// ---------------------------------------------------------------------------
// 2. Jellyfin / Emby REST + Direct-Play / Remux / HW-Transcode Planner + HLS
// ---------------------------------------------------------------------------

#[test]
fn jellyfin_auth_items_resume_and_progress() {
    let (mut srv, uid) = sample_server();
    let movie_id = srv.catalog.add_movie(
        "Blade Runner 2049",
        MovieMeta {
            year: 2017,
            overview: String::from("Replicant"),
            genres: vec![String::from("Sci-Fi")],
            runtime_ms: 9_800_000,
            stream: VideoStreamInfo::default(),
            chapters: vec![],
            segments: vec![],
            file: FileLendRef::new(42, 4_500_000_000, "video/x-matroska", "/movies/br2049.mkv"),
        },
    );

    // 1. Public server info
    let pub_info = srv.handle(&HttpRequest::get("/System/Info/Public"));
    assert_eq!(pub_info.status, 200);
    let body = pub_info.body_str().unwrap();
    assert!(body.contains("\"ServerName\":\"Zima SexOS Media\""));
    assert!(body.contains("\"OperatingSystem\":\"SexOS\""));

    // 2. Auth failure & success
    let bad_auth = srv.handle(&HttpRequest::post(
        "/Users/AuthenticateByName",
        r#"{"Username":"alice","Pw":"wrong"}"#,
    ));
    assert_eq!(bad_auth.status, 401);

    let ok_auth = srv.handle(&HttpRequest::post(
        "/Users/AuthenticateByName",
        r#"{"Username":"alice","Pw":"s3cret"}"#,
    ));
    assert_eq!(ok_auth.status, 200);
    let tok = sex_media_srv::json::extract_str(ok_auth.body_str().unwrap(), "AccessToken")
        .expect("token minted");

    // 3. List items with filter
    let items_resp = srv.handle(
        &HttpRequest::get(format!(
            "/Users/{}/Items?IncludeItemTypes=Movie&SearchTerm=Blade",
            uid.0
        ))
        .with_header("X-Emby-Token", tok.clone()),
    );
    assert_eq!(items_resp.status, 200);
    assert!(items_resp.body_str().unwrap().contains("Blade Runner 2049"));

    // 4. Report playback progress at 1,000,000 ms (10^10 ticks)
    let prog_req = HttpRequest::post(
        "/Sessions/Playing/Progress",
        format!(r#"{{"ItemId":"{}","PositionTicks":{}}}"#, movie_id.0, 1_000_000 * TICKS_PER_MS),
    )
    .with_header("X-Emby-Token", tok.clone())
    .with_now(1_700_000_000);
    let prog_resp = srv.handle(&prog_req);
    assert_eq!(prog_resp.status, 204);

    // 5. Verify /Users/{id}/Items/Resume returns the movie with exact ticks
    let resume_resp = srv.handle(
        &HttpRequest::get(format!("/Users/{}/Items/Resume", uid.0))
            .with_header("X-Emby-Token", tok),
    );
    assert_eq!(resume_resp.status, 200);
    let rbody = resume_resp.body_str().unwrap();
    assert!(rbody.contains("Blade Runner 2049"));
    assert!(rbody.contains(&format!("\"PlaybackPositionTicks\":{}", 1_000_000 * TICKS_PER_MS)));
}

#[test]
fn jellyfin_transcode_planner_direct_remux_qsv_nvenc_and_hls() {
    let stream_4k_hevc = VideoStreamInfo {
        container: String::from("mkv"),
        video_codec: String::from("hevc"),
        width: 3840,
        height: 2160,
        bitrate_kbps: 28_000,
        hdr: true,
        audio_codec: String::from("truehd"),
        audio_channels: 8,
        audio_bitrate_kbps: 3_000,
    };

    // DirectPlay: capable client
    let direct_client = ClientProfile {
        max_bitrate_kbps: 40_000,
        max_height: 2160,
        containers: vec![String::from("mkv")],
        video_codecs: vec![String::from("hevc")],
        audio_codecs: vec![String::from("truehd")],
        supports_hdr: true,
    };
    assert_eq!(
        plan_playback(&stream_4k_hevc, &direct_client, HwAccelBackend::IntelQuickSyncVaapi),
        PlayDecision::DirectPlay
    );

    // Remux: video codec/bitrate/HDR OK, but container (mp4 only) & audio (aac only) mismatch
    let remux_client = ClientProfile {
        max_bitrate_kbps: 40_000,
        max_height: 2160,
        containers: vec![String::from("mp4")],
        video_codecs: vec![String::from("hevc")],
        audio_codecs: vec![String::from("aac")],
        supports_hdr: true,
    };
    match plan_playback(&stream_4k_hevc, &remux_client, HwAccelBackend::IntelQuickSyncVaapi) {
        PlayDecision::Remux { transcode_audio, target_audio_codec, .. } => {
            assert!(transcode_audio);
            assert_eq!(target_audio_codec, "aac");
        }
        other => panic!("expected Remux, got {:?}", other),
    }

    // HW Transcode on zima (Intel QuickSync/VAAPI) when client is 1080p SDR H.264 8 Mbps
    let web_client = ClientProfile {
        max_bitrate_kbps: 8_000,
        max_height: 1080,
        containers: vec![String::from("mp4")],
        video_codecs: vec![String::from("h264")],
        audio_codecs: vec![String::from("aac")],
        supports_hdr: false,
    };
    match plan_playback(&stream_4k_hevc, &web_client, HwAccelBackend::IntelQuickSyncVaapi) {
        PlayDecision::Transcode {
            hw_accel,
            target_video_codec,
            target_height,
            target_bitrate_kbps,
            ..
        } => {
            assert_eq!(hw_accel, HwAccelBackend::IntelQuickSyncVaapi);
            assert_eq!(target_video_codec, "h264");
            assert_eq!(target_height, 1080);
            assert_eq!(target_bitrate_kbps, 8_000);
        }
        other => panic!("expected Intel VAAPI Transcode, got {:?}", other),
    }

    // HW Transcode on NVIDIA (NVDEC/NVENC)
    match plan_playback(&stream_4k_hevc, &web_client, HwAccelBackend::NvidiaNvdecNvenc) {
        PlayDecision::Transcode { hw_accel, .. } => {
            assert_eq!(hw_accel, HwAccelBackend::NvidiaNvdecNvenc);
        }
        other => panic!("expected NVIDIA NVENC Transcode, got {:?}", other),
    }

    // End-to-end HTTP: PlaybackInfo + master.m3u8 + variant.m3u8 + hls/0.ts
    let (mut srv, _) = sample_server();
    let mid = srv.catalog.add_movie(
        "4K Demo",
        MovieMeta {
            year: 2025,
            overview: String::new(),
            genres: vec![],
            runtime_ms: 18_000, // 3 segments of 6s
            stream: stream_4k_hevc,
            chapters: vec![],
            segments: vec![],
            file: FileLendRef::new(99, 50_000_000, "video/x-matroska", "/movies/4k.mkv"),
        },
    );

    let tok = alice_token(&mut srv);
    let pb = srv.handle(
        &HttpRequest::get(format!(
            "/Items/{}/PlaybackInfo?MaxStreamingBitrate=8000000&VideoCodec=h264&MaxHeight=1080",
            mid.0
        ))
        .with_header("X-Emby-Token", tok.clone()),
    );
    assert_eq!(pb.status, 200);
    let pb_body = pb.body_str().unwrap();
    assert!(pb_body.contains("\"HwAccel\":\"vaapi-qsv\""));
    assert!(pb_body.contains("master.m3u8"));

    let master = srv.handle(
        &HttpRequest::get(format!(
            "/Videos/{}/master.m3u8?MaxStreamingBitrate=8000000&VideoCodec=h264&MaxHeight=1080",
            mid.0
        ))
        .with_header("X-Emby-Token", tok.clone()),
    );
    assert_eq!(master.status, 200);
    let m3u8 = master.body_str().unwrap();
    assert!(m3u8.starts_with("#EXTM3U"));
    assert!(m3u8.contains("#EXT-X-SEXOS-HWACCEL:vaapi-qsv"));
    assert!(m3u8.contains("RESOLUTION=1920x1080"));
    assert!(m3u8.contains("RESOLUTION=1280x720"));

    let variant = srv.handle(
        &HttpRequest::get(format!("/Videos/{}/hls/variant.m3u8", mid.0))
            .with_header("X-Emby-Token", tok.clone()),
    );
    assert_eq!(variant.status, 200);
    let vbody = variant.body_str().unwrap();
    assert!(vbody.contains(&format!("/Videos/{}/hls/0.ts", mid.0)));
    assert!(vbody.contains(&format!("/Videos/{}/hls/2.ts", mid.0)));
    assert!(vbody.contains("#EXT-X-ENDLIST"));

    let seg0 = srv.handle(
        &HttpRequest::get(format!(
            "/Videos/{}/hls/0.ts?MaxStreamingBitrate=8000000&VideoCodec=h264&MaxHeight=1080",
            mid.0
        ))
        .with_header("X-Emby-Token", tok.clone()),
    );
    assert_eq!(seg0.status, 200);
    match seg0.body {
        ResponseBody::Stream(StreamDescriptor::HlsSegment {
            segment_index,
            start_ms,
            duration_ms,
            hw_accel,
            remux_only,
            ..
        }) => {
            assert_eq!(segment_index, 0);
            assert_eq!(start_ms, 0);
            assert_eq!(duration_ms, 6_000);
            assert_eq!(hw_accel, HwAccelBackend::IntelQuickSyncVaapi);
            assert!(!remux_only);
        }
        other => panic!("expected HlsSegment descriptor, got {:?}", other),
    }

    // Out-of-range segment returns 404
    let seg_oob = srv.handle(
        &HttpRequest::get(format!("/Videos/{}/hls/99.ts", mid.0)).with_header("X-Emby-Token", tok),
    );
    assert_eq!(seg_oob.status, 404);
}

// ---------------------------------------------------------------------------
// 3. OpenSubsonic REST API (Navidrome + Koito Replacement)
// ---------------------------------------------------------------------------

#[test]
fn subsonic_full_music_and_koito_scrobble_flow() {
    let (mut srv, _) = sample_server();
    let artist_id = srv.catalog.add_artist("Boards of Canada", vec![String::from("IDM")]);
    let album_id = srv.catalog.add_album(
        "Music Has the Right to Children",
        AlbumMeta {
            artist_id,
            artist_name: String::from("Boards of Canada"),
            year: 1998,
            genre: String::from("IDM"),
            cover_art_id: None,
            created_epoch: 1_700_000_000,
            starred: false,
        },
    );
    let track_id = srv.catalog.add_track(
        "Roygbiv",
        TrackMeta {
            artist_id,
            artist_name: String::from("Boards of Canada"),
            album_id,
            album_title: String::from("Music Has the Right to Children"),
            track_number: 6,
            disc_number: 1,
            year: 1998,
            genre: String::from("IDM"),
            duration_secs: 151,
            bitrate_kbps: 950,
            sample_rate_hz: 44_100,
            codec: String::from("flac"),
            play_count: 0,
            starred: false,
            file: FileLendRef::new(700, 18_000_000, "audio/flac", "/music/boc/06-roygbiv.flac"),
        },
    );

    let tok = alice_token(&mut srv);
    let auth = format!("Bearer {}", tok);

    // ping & getLicense
    let ping = srv.handle(
        &HttpRequest::get("/rest/ping.view?f=json").with_header("Authorization", auth.clone()),
    );
    assert_eq!(ping.status, 200);
    assert!(ping.body_str().unwrap().contains("\"status\":\"ok\""));
    assert!(ping.body_str().unwrap().contains("\"openSubsonic\":true"));

    let lic = srv.handle(
        &HttpRequest::get("/rest/getLicense").with_header("Authorization", auth.clone()),
    );
    assert!(lic.body_str().unwrap().contains("\"valid\":true"));

    // getArtists
    let artists = srv.handle(
        &HttpRequest::get("/rest/getArtists").with_header("Authorization", auth.clone()),
    );
    assert!(artists.body_str().unwrap().contains("Boards of Canada"));
    assert!(artists.body_str().unwrap().contains("\"name\":\"B\""));

    // getAlbumList2 & getAlbum
    let albs = srv.handle(
        &HttpRequest::get("/rest/getAlbumList2?type=newest&size=5")
            .with_header("Authorization", auth.clone()),
    );
    assert!(albs.body_str().unwrap().contains("Music Has the Right to Children"));

    let alb = srv.handle(
        &HttpRequest::get(format!("/rest/getAlbum?id={}", album_id.0))
            .with_header("Authorization", auth.clone()),
    );
    assert!(alb.body_str().unwrap().contains("Roygbiv"));

    // search3
    let search = srv.handle(
        &HttpRequest::get("/rest/search3?query=royg").with_header("Authorization", auth.clone()),
    );
    assert!(search.body_str().unwrap().contains("Roygbiv"));

    // star & scrobble (now-playing then submission)
    let star = srv.handle(
        &HttpRequest::get(format!("/rest/star?id={}", track_id.0))
            .with_header("Authorization", auth.clone()),
    );
    assert!(star.body_str().unwrap().contains("\"status\":\"ok\""));

    let np = srv.handle(
        &HttpRequest::get(format!("/rest/scrobble?id={}&submission=false", track_id.0))
            .with_header("Authorization", auth.clone())
            .with_now(1_700_000_100),
    );
    assert!(np.body_str().unwrap().contains("\"status\":\"ok\""));
    assert_eq!(srv.catalog.scrobble_history().len(), 1);
    assert!(!srv.catalog.scrobble_history()[0].submission);

    let sub = srv.handle(
        &HttpRequest::get(format!("/rest/scrobble?id={}&submission=true", track_id.0))
            .with_header("Authorization", auth.clone())
            .with_now(1_700_000_250),
    );
    assert!(sub.body_str().unwrap().contains("\"status\":\"ok\""));
    assert_eq!(srv.catalog.scrobble_history().len(), 2);
    assert!(srv.catalog.scrobble_history()[1].submission);
    assert_eq!(srv.catalog.scrobble_history()[1].artist, "Boards of Canada");

    // stream: direct zero-copy FLAC lend vs transcoded 128 kbps Opus
    let direct = srv.handle(
        &HttpRequest::get(format!("/rest/stream?id={}", track_id.0))
            .with_header("Authorization", auth.clone()),
    );
    assert_eq!(direct.status, 200);
    assert!(matches!(
        direct.body,
        ResponseBody::Stream(StreamDescriptor::DirectFile(ref f)) if f.inode == 700
    ));

    let xcoded = srv.handle(
        &HttpRequest::get(format!(
            "/rest/stream?id={}&maxBitRate=128&format=opus",
            track_id.0
        ))
        .with_header("Authorization", auth),
    );
    assert_eq!(xcoded.status, 200);
    match xcoded.body {
        ResponseBody::Stream(StreamDescriptor::AudioTranscode {
            target_format,
            target_bitrate_kbps,
            ..
        }) => {
            assert_eq!(target_format, "opus");
            assert_eq!(target_bitrate_kbps, 128);
        }
        other => panic!("expected AudioTranscode, got {:?}", other),
    }
}

// ---------------------------------------------------------------------------
// 4. OPDS 2.0 + Audiobookshelf API (Kavita + Audiobookshelf Replacement)
// ---------------------------------------------------------------------------

#[test]
fn books_opds2_and_audiobookshelf_progress_sync() {
    let (mut srv, _) = sample_server();
    let book_id = srv.catalog.add_book(
        "Neuromancer",
        BookMeta {
            author: String::from("William Gibson"),
            format: BookFormat::Epub,
            language: String::from("en"),
            identifier: String::from("urn:isbn:9780441569595"),
            part_count: 24,
            toc: vec![],
            file: FileLendRef::new(801, 1_500_000, "application/epub+zip", "/books/neuromancer.epub"),
        },
    );
    let ab_id = srv.catalog.add_audiobook(
        "Project Hail Mary",
        AudiobookMeta {
            author: String::from("Andy Weir"),
            narrator: String::from("Ray Porter"),
            series: None,
            language: String::from("en"),
            duration_secs: 58_000,
            bitrate_kbps: 128,
            codec: String::from("m4b"),
            chapters: vec![
                AudiobookChapter { id: 0, title: String::from("Chapter 1"), start_secs: 0, end_secs: 2400 },
                AudiobookChapter { id: 1, title: String::from("Chapter 2"), start_secs: 2400, end_secs: 4800 },
            ],
            file: FileLendRef::new(802, 920_000_000, "audio/mp4", "/audiobooks/phm.m4b"),
        },
    );

    let tok = alice_token(&mut srv);
    let auth = format!("Bearer {}", tok);

    // OPDS 2.0 catalog
    let cat = srv.handle(
        &HttpRequest::get("/opds/v2/catalog").with_header("Authorization", auth.clone()),
    );
    assert_eq!(cat.status, 200);
    assert!(cat.content_type.contains("application/opds+json"));
    let cbody = cat.body_str().unwrap();
    assert!(cbody.contains("Neuromancer"));
    assert!(cbody.contains("Project Hail Mary"));
    assert!(cbody.contains("application/epub+zip"));

    // OPDS 2.0 search
    let srch = srv.handle(
        &HttpRequest::get("/opds/v2/search?query=gibson")
            .with_header("Authorization", auth.clone()),
    );
    assert_eq!(srch.status, 200);
    assert!(srch.body_str().unwrap().contains("Neuromancer"));
    assert!(!srch.body_str().unwrap().contains("Project Hail Mary"));

    // OPDS 2.0 zero-copy download
    let dl = srv.handle(
        &HttpRequest::get(format!("/opds/v2/download/{}", book_id.0))
            .with_header("Authorization", auth.clone()),
    );
    assert_eq!(dl.status, 200);
    assert!(matches!(
        dl.body,
        ResponseBody::Stream(StreamDescriptor::DirectFile(ref f)) if f.inode == 801
    ));

    // Audiobookshelf /api/libraries & /api/items/{id}
    let libs = srv.handle(
        &HttpRequest::get("/api/libraries").with_header("Authorization", auth.clone()),
    );
    assert_eq!(libs.status, 200);
    assert!(libs.body_str().unwrap().contains("\"totalDuration\":58000"));

    // PATCH progress on audiobook + e-book position
    let patch_ab = srv.handle(
        &HttpRequest::patch(
            format!("/api/me/progress/{}", ab_id.0),
            r#"{"currentTime":3100.5,"duration":58000,"isFinished":false}"#,
        )
        .with_header("Authorization", auth.clone())
        .with_now(1_700_001_000),
    );
    assert_eq!(patch_ab.status, 200);
    assert!(patch_ab.body_str().unwrap().contains("\"currentTime\":3100.5"));

    let patch_eb = srv.handle(
        &HttpRequest::patch(
            format!("/api/me/progress/{}", book_id.0),
            r#"{"currentTime":0,"ebookChapter":5,"ebookOffset":1280}"#,
        )
        .with_header("Authorization", auth.clone())
        .with_now(1_700_001_100),
    );
    assert_eq!(patch_eb.status, 200);
    assert!(patch_eb.body_str().unwrap().contains("\"ebookChapter\":5"));

    let item_detail = srv.handle(
        &HttpRequest::get(format!("/api/items/{}", ab_id.0)).with_header("Authorization", auth),
    );
    assert_eq!(item_detail.status, 200);
    let ibody = item_detail.body_str().unwrap();
    assert!(ibody.contains("Ray Porter"));
    assert!(ibody.contains("Chapter 2"));
    assert!(ibody.contains("userMediaProgress"));
}

// ---------------------------------------------------------------------------
// 5. IPTV: M3U8 + XMLTV EPG + HDHomeRun Emulation + Tuner Stream Leases
// ---------------------------------------------------------------------------

#[test]
fn iptv_m3u_xmltv_hdhomerun_and_tuner_leases() {
    let m3u = r#"#EXTM3U url-tvg="http://epg.local/guide.xml"
#EXTINF:-1 tvg-id="cnn.us" tvg-name="CNN HD" tvg-logo="http://img/cnn.png" tvg-chno="201" group-title="News",CNN HD
http://upstream.iptv/live/cnn.ts
#EXTINF:-1 tvg-id="espn.us" tvg-name="ESPN" tvg-logo="http://img/espn.png" group-title="Sports, Live",ESPN 1080p
http://upstream.iptv/live/espn.ts
"#;

    let xmltv = r#"<?xml version="1.0" encoding="UTF-8"?>
<tv>
  <channel id="cnn.us"><display-name>CNN HD</display-name></channel>
  <programme start="20261209140000 +0000" stop="20261209150000 +0000" channel="cnn.us">
    <title>World News Now</title>
    <desc>Top global stories</desc>
    <category>News</category>
  </programme>
  <programme start="20261209150000 +0000" stop="20261209160000 +0000" channel="cnn.us">
    <title>Tech Hour</title>
    <desc>SexOS Server Edition deep dive</desc>
  </programme>
</tv>"#;

    let (epg_url, parsed_ch) = parse_m3u(m3u, 101);
    assert_eq!(epg_url.as_deref(), Some("http://epg.local/guide.xml"));
    assert_eq!(parsed_ch.len(), 2);
    assert_eq!(parsed_ch[0].guide_number, "201");
    assert_eq!(parsed_ch[1].group_title, "Sports, Live");
    assert!(parsed_ch[0].hd && parsed_ch[1].hd);

    let progs = parse_xmltv(xmltv);
    assert_eq!(progs.len(), 2);
    assert_eq!(progs[0].title, "World News Now");
    // Verify timezone offset parsing: 14:00 +0000 == 09:00 -0500
    assert_eq!(
        parse_xmltv_time("20261209140000 +0000"),
        parse_xmltv_time("20261209090000 -0500")
    );

    let (mut srv, _) = sample_server(); // 2 tuners configured
    assert_eq!(srv.iptv.load_m3u(m3u), 2);
    assert_eq!(srv.iptv.load_xmltv(xmltv), 2);
    assert_eq!(srv.sync_iptv_to_catalog(), 2);

    // Now & Next EPG lookup at 14:30 UTC
    let at_1430 = parse_xmltv_time("20261209143000 +0000").unwrap();
    let (now, next) = srv.iptv.now_and_next("cnn.us", at_1430);
    assert_eq!(now.unwrap().title, "World News Now");
    assert_eq!(next.unwrap().title, "Tech Hour");

    let tok = alice_token(&mut srv);
    let auth = format!("Bearer {}", tok);

    // HDHomeRun HTTP endpoints
    let disc = srv.handle(
        &HttpRequest::get("/discover.json").with_header("Authorization", auth.clone()),
    );
    assert_eq!(disc.status, 200);
    assert!(disc.body_str().unwrap().contains("\"TunerCount\":2"));
    assert!(disc.body_str().unwrap().contains("\"LineupURL\":\"http://zima.local:8096/lineup.json\""));

    let status = srv.handle(
        &HttpRequest::get("/lineup_status.json").with_header("Authorization", auth.clone()),
    );
    assert_eq!(status.status, 200);
    assert!(status.body_str().unwrap().contains("\"ScanPossible\":1"));

    let lineup = srv.handle(
        &HttpRequest::get("/lineup.json").with_header("Authorization", auth.clone()),
    );
    assert_eq!(lineup.status, 200);
    assert!(lineup.body_str().unwrap().contains("\"GuideNumber\":\"201\""));
    assert!(lineup.body_str().unwrap().contains("/auto/v201"));

    let m3u_out = srv.handle(
        &HttpRequest::get("/playlist.m3u").with_header("Authorization", auth.clone()),
    );
    assert_eq!(m3u_out.status, 200);
    assert!(m3u_out.body_str().unwrap().starts_with("#EXTM3U"));
    assert!(m3u_out.body_str().unwrap().contains("tvg-id=\"cnn.us\""));

    // Acquire 2 tuner leases (pool max = 2), 3rd returns 503
    let t1 = srv.handle(
        &HttpRequest::get("/auto/v201")
            .with_header("Authorization", auth.clone())
            .with_now(1000),
    );
    assert_eq!(t1.status, 200);
    let lease1_id = match t1.body {
        ResponseBody::Stream(StreamDescriptor::LiveIptv { lease_id, tuner_index, .. }) => {
            assert_eq!(tuner_index, 0);
            lease_id
        }
        other => panic!("expected LiveIptv, got {:?}", other),
    };

    let t2 = srv.handle(
        &HttpRequest::get("/auto/v101")
            .with_header("Authorization", auth.clone())
            .with_now(1005),
    );
    assert_eq!(t2.status, 200);
    assert_eq!(srv.iptv.tuners.active_count(), 2);

    let t3 = srv.handle(
        &HttpRequest::get("/auto/v201")
            .with_header("Authorization", auth.clone())
            .with_now(1010),
    );
    assert_eq!(t3.status, 503);

    // Release lease 1 via HTTP DELETE -> tuner 0 freed
    let rel = srv.handle(
        &HttpRequest::delete(format!("/tuners/{}", lease1_id)).with_header("Authorization", auth),
    );
    assert_eq!(rel.status, 204);
    assert_eq!(srv.iptv.tuners.active_count(), 1);

    // Heartbeat renew & TTL reap
    assert_eq!(srv.iptv.tuners.renew(999, 1020), Err(TunerError::LeaseNotFound));
    let reaped = srv.iptv.tuners.reap_expired(1100, 60);
    assert_eq!(reaped, 1);
    assert_eq!(srv.iptv.tuners.active_count(), 0);
}

#[test]
fn unknown_route_returns_404_and_invalid_item_id_handled() {
    let (mut srv, _) = sample_server();
    let r = srv.handle(&HttpRequest::get("/does/not/exist"));
    assert_eq!(r.status, 404);
    assert_eq!(ItemId::parse("not-a-num"), None);
}

#[test]
fn json_escaping_and_http_auth_header_parsing() {
    use sex_media_srv::json::{extract_bool, extract_f64, extract_str, extract_u64, JsonBuf};
    let mut j = JsonBuf::new();
    j.begin_object();
    j.field_str("msg", "hello \"world\"\nline2\\end");
    j.field_u64("count", 42);
    j.field_f64("ratio", 0.75);
    j.field_bool("ok", true);
    j.end_object();
    let s = j.into_string();
    assert_eq!(extract_str(&s, "msg").as_deref(), Some("hello \"world\"\nline2\\end"));
    assert_eq!(extract_u64(&s, "count"), Some(42));
    assert!((extract_f64(&s, "ratio").unwrap() - 0.75).abs() < 1e-6);
    assert_eq!(extract_bool(&s, "ok"), Some(true));

    let req1 = HttpRequest::get("/Users/1/Items?SearchTerm=hello+world%21")
        .with_header("Authorization", r#"MediaBrowser Client="Qupid", Token="tok-xyz""#);
    assert_eq!(req1.query_param("SearchTerm").as_deref(), Some("hello world!"));
    assert_eq!(req1.auth_token().as_deref(), Some("tok-xyz"));

    let req2 = HttpRequest::get("/api/libraries").with_header("Authorization", "Bearer abs-tok-9");
    assert_eq!(req2.auth_token().as_deref(), Some("abs-tok-9"));
}

#[test]
fn subsonic_errors_unstar_and_frequent_album_list() {
    let (mut srv, _) = sample_server();
    let a = srv.catalog.add_artist("Aphex Twin", vec![String::from("Electronic")]);
    let alb1 = srv.catalog.add_album(
        "Selected Ambient Works 85-92",
        AlbumMeta {
            artist_id: a,
            artist_name: String::from("Aphex Twin"),
            year: 1992,
            genre: String::from("Ambient"),
            cover_art_id: None,
            created_epoch: 100,
            starred: false,
        },
    );
    let alb2 = srv.catalog.add_album(
        "Drukqs",
        AlbumMeta {
            artist_id: a,
            artist_name: String::from("Aphex Twin"),
            year: 2001,
            genre: String::from("IDM"),
            cover_art_id: None,
            created_epoch: 200,
            starred: false,
        },
    );
    let t1 = srv.catalog.add_track(
        "Xtal",
        TrackMeta {
            artist_id: a,
            artist_name: String::from("Aphex Twin"),
            album_id: alb1,
            album_title: String::from("Selected Ambient Works 85-92"),
            track_number: 1,
            disc_number: 1,
            year: 1992,
            genre: String::from("Ambient"),
            duration_secs: 294,
            bitrate_kbps: 320,
            sample_rate_hz: 44_100,
            codec: String::from("mp3"),
            play_count: 0,
            starred: false,
            file: FileLendRef::new(901, 11_000_000, "audio/mpeg", "/music/aphex/xtal.mp3"),
        },
    );
    let _t2 = srv.catalog.add_track(
        "Avril 14th",
        TrackMeta {
            artist_id: a,
            artist_name: String::from("Aphex Twin"),
            album_id: alb2,
            album_title: String::from("Drukqs"),
            track_number: 9,
            disc_number: 1,
            year: 2001,
            genre: String::from("IDM"),
            duration_secs: 125,
            bitrate_kbps: 320,
            sample_rate_hz: 44_100,
            codec: String::from("mp3"),
            play_count: 0,
            starred: false,
            file: FileLendRef::new(902, 5_000_000, "audio/mpeg", "/music/aphex/avril14.mp3"),
        },
    );

    let tok = alice_token(&mut srv);
    let auth = format!("Bearer {}", tok);

    // Missing id -> error code 10; unknown id -> error code 70
    let missing = srv.handle(
        &HttpRequest::get("/rest/getAlbum").with_header("Authorization", auth.clone()),
    );
    assert!(missing.body_str().unwrap().contains("\"code\":10"));
    let not_found = srv.handle(
        &HttpRequest::get("/rest/getAlbum?id=99999").with_header("Authorization", auth.clone()),
    );
    assert!(not_found.body_str().unwrap().contains("\"code\":70"));

    // Scrobble Xtal twice so alb1 ranks first in frequent list
    srv.handle(
        &HttpRequest::get(format!("/rest/scrobble?id={}", t1.0))
            .with_header("Authorization", auth.clone()),
    );
    srv.handle(
        &HttpRequest::get(format!("/rest/scrobble?id={}", t1.0))
            .with_header("Authorization", auth.clone()),
    );
    let freq = srv.handle(
        &HttpRequest::get("/rest/getAlbumList2?type=frequent&size=2")
            .with_header("Authorization", auth.clone()),
    );
    let fbody = freq.body_str().unwrap();
    assert!(fbody.find("Selected Ambient Works").unwrap() < fbody.find("Drukqs").unwrap());

    // Star then unstar alb2
    srv.handle(
        &HttpRequest::get(format!("/rest/star?albumId={}", alb2.0))
            .with_header("Authorization", auth.clone()),
    );
    let starred = srv.handle(
        &HttpRequest::get("/rest/getAlbumList2?type=starred")
            .with_header("Authorization", auth.clone()),
    );
    assert!(starred.body_str().unwrap().contains("Drukqs"));

    srv.handle(
        &HttpRequest::get(format!("/rest/unstar?albumId={}", alb2.0))
            .with_header("Authorization", auth.clone()),
    );
    let starred_after = srv.handle(
        &HttpRequest::get("/rest/getAlbumList2?type=starred").with_header("Authorization", auth),
    );
    assert!(!starred_after.body_str().unwrap().contains("Drukqs"));
}

#[test]
fn books_pdf_cbz_and_continue_listening_queue() {
    let (mut srv, uid) = sample_server();
    let pdf_id = srv.catalog.add_book(
        "Operating Systems",
        BookMeta {
            author: String::from("Tanenbaum"),
            format: BookFormat::Pdf,
            language: String::from("en"),
            identifier: String::from("urn:sexos:pdf:1"),
            part_count: 1100,
            toc: vec![],
            file: FileLendRef::new(910, 25_000_000, "application/pdf", "/books/os.pdf"),
        },
    );
    let cbz_id = srv.catalog.add_book(
        "Akira Vol 1",
        BookMeta {
            author: String::from("Katsuhiro Otomo"),
            format: BookFormat::Cbz,
            language: String::from("en"),
            identifier: String::from("urn:sexos:cbz:1"),
            part_count: 360,
            toc: vec![],
            file: FileLendRef::new(911, 180_000_000, "application/vnd.comicbook+zip", "/comics/akira1.cbz"),
        },
    );

    let tok = alice_token(&mut srv);
    let auth = format!("Bearer {}", tok);

    let opds = srv.handle(
        &HttpRequest::get("/opds/v2/catalog").with_header("Authorization", auth.clone()),
    );
    let body = opds.body_str().unwrap();
    assert!(body.contains("application/pdf"));
    assert!(body.contains("application/vnd.comicbook+zip"));

    // Before progress is recorded, GET /api/me/progress/{id} returns 404
    let no_prog = srv.handle(
        &HttpRequest::get(format!("/api/me/progress/{}", pdf_id.0))
            .with_header("Authorization", auth.clone()),
    );
    assert_eq!(no_prog.status, 404);

    // Record reading progress on both; cbz is more recent
    srv.handle(
        &HttpRequest::patch(
            format!("/api/me/progress/{}", pdf_id.0),
            r#"{"currentTime":0,"ebookChapter":2,"ebookOffset":400}"#,
        )
        .with_header("Authorization", auth.clone())
        .with_now(500),
    );
    srv.handle(
        &HttpRequest::patch(
            format!("/api/me/progress/{}", cbz_id.0),
            r#"{"currentTime":0,"ebookChapter":45,"ebookOffset":0}"#,
        )
        .with_header("Authorization", auth.clone())
        .with_now(600),
    );

    let got = srv.handle(
        &HttpRequest::get(format!("/api/me/progress/{}", cbz_id.0))
            .with_header("Authorization", auth),
    );
    assert_eq!(got.status, 200);
    assert!(got.body_str().unwrap().contains("\"ebookChapter\":45"));

    let q = srv.catalog.continue_listening(uid, 10);
    assert_eq!(q.len(), 2);
    assert_eq!(q[0].0.id, cbz_id);
    assert_eq!(q[1].0.id, pdf_id);
}

#[test]
fn iptv_extgrp_fallback_and_not_found_paths() {
    let m3u = "#EXTM3U\n#EXTGRP:Documentaries\n#EXTINF:-1 tvg-id=\"doc1\",Nature Channel\nhttp://iptv/doc1.ts\n";
    let (mut srv, _) = sample_server();
    assert_eq!(srv.iptv.load_m3u(m3u), 1);
    assert_eq!(srv.iptv.channels[0].group_title, "Documentaries");
    assert_eq!(srv.iptv.channels[0].guide_number, "101");

    let tok = alice_token(&mut srv);
    let auth = format!("Bearer {}", tok);
    assert_eq!(
        srv.handle(&HttpRequest::get("/auto/v999").with_header("Authorization", auth.clone())).status,
        404
    );
    assert_eq!(
        srv.handle(&HttpRequest::delete("/tuners/999").with_header("Authorization", auth)).status,
        404
    );
}
