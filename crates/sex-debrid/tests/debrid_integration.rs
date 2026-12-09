// SPDX-License-Identifier: GPL-3.0-only
//! Comprehensive integration tests for `sex-debrid`.

use sex_debrid::cache::{CachedFile, CachedTorrent, DenimPowerHint};
use sex_debrid::compat::wrap_upstream_stremio_streams;
use sex_debrid::guard::VpnTunnelState;
use sex_debrid::http::{extract_json_str, percent_encode, HttpMethod, HttpRequest};
use sex_debrid::streamer::{PiecePriority, HEAD_PRIORITY_BYTES, TAIL_PRIORITY_BYTES};
use sex_debrid::{DebridConfig, DebridEngine};
use sex_torrent::create::{Creator, FileSpec, Options, Version};

const API_KEY: &str = "multipass-shibari-secret-token";
const HASH_CACHED: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const HASH_UNCACHED: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

fn make_engine(vpn_strict: bool, vpn_up: bool) -> DebridEngine {
    let cfg = DebridConfig {
        public_url: String::from("http://debrid.zima.lan:8099"),
        cache_quota_bytes: 100 * 1024 * 1024, // 100 MiB for quota tests
        library_root: String::from("/srv/media"),
        vpn_strict,
        default_api_key: String::from(API_KEY),
        username: String::from("roxxy"),
        email: String::from("roxxy@sexos.local"),
    };
    let mut eng = DebridEngine::new(cfg);
    if vpn_up {
        eng.vpn.set_state(VpnTunnelState::Up {
            interface: String::from("wg0"),
            exit_ip: String::from("10.64.0.42"),
        });
    } else {
        eng.vpn.set_state(VpnTunnelState::Down {
            reason: String::from("wg0 handshake timeout"),
        });
    }
    eng
}

fn seed_cached_movie(eng: &mut DebridEngine, hash: &str, name: &str, size: u64, now_ms: u64) {
    let files = vec![CachedFile::new(1, name, size, 0, true)];
    let entry = CachedTorrent::new_complete(hash, name, 256 * 1024, files, now_ms);
    eng.cache.insert_or_update(entry, now_ms);
}

#[test]
fn full_real_debrid_roxxyhub_flow_and_206_streaming_with_seek() {
    let mut eng = make_engine(true, true);
    let movie_size = 32 * 1024 * 1024; // 32 MiB
    seed_cached_movie(&mut eng, HASH_CACHED, "Dune.Part.Two.2160p.mkv", movie_size, 1_000);

    // 1. Auth rejected without token
    let unauth = eng.handle_http(&HttpRequest::new(HttpMethod::Get, "/rest/1.0/user"), 1_000);
    assert_eq!(unauth.status, 401);

    // 2. GET /rest/1.0/user -> virtual premium user JSON
    let user_req = HttpRequest::new(HttpMethod::Get, "/rest/1.0/user")
        .with_header("Authorization", &format!("Bearer {}", API_KEY));
    let user_resp = eng.handle_http(&user_req, 1_000);
    assert_eq!(user_resp.status, 200);
    assert!(user_resp.body_str().contains("\"type\":\"premium\""));
    assert!(user_resp.body_str().contains("\"username\":\"roxxy\""));

    // 3. GET /rest/1.0/torrents/instantAvailability/{hash1}/{hash2}
    let avail_req = HttpRequest::new(
        HttpMethod::Get,
        &format!(
            "/rest/1.0/torrents/instantAvailability/{}/{}",
            HASH_CACHED, HASH_UNCACHED
        ),
    )
    .with_header("Authorization", &format!("Bearer {}", API_KEY));
    let avail_resp = eng.handle_http(&avail_req, 1_050);
    assert_eq!(avail_resp.status, 200);
    let avail_body = avail_resp.body_str();
    assert!(avail_body.contains("\"rd\":[{\"1\":{\"filename\":\"Dune.Part.Two.2160p.mkv\""));
    assert!(avail_body.contains(&format!("\"{}\":{{}}", HASH_UNCACHED)));

    // 4. POST /rest/1.0/torrents/addMagnet
    let magnet = format!(
        "magnet:?xt=urn:btih:{}&dn=Dune.Part.Two.2160p.mkv",
        HASH_CACHED
    );
    let add_req = HttpRequest::new(HttpMethod::Post, "/rest/1.0/torrents/addMagnet")
        .with_header("Authorization", &format!("Bearer {}", API_KEY))
        .with_form_body(&format!("magnet={}", percent_encode(&magnet)));
    let add_resp = eng.handle_http(&add_req, 1_100);
    assert_eq!(add_resp.status, 201);
    let torrent_id = extract_json_str(add_resp.body_str(), "id").expect("torrent id");
    assert_eq!(torrent_id.len(), 13);

    // 5. POST /rest/1.0/torrents/selectFiles/{id}
    let sel_req = HttpRequest::new(
        HttpMethod::Post,
        &format!("/rest/1.0/torrents/selectFiles/{}", torrent_id),
    )
    .with_header("Authorization", &format!("Bearer {}", API_KEY))
    .with_form_body("files=1");
    let sel_resp = eng.handle_http(&sel_req, 1_150);
    assert_eq!(sel_resp.status, 204);

    // 6. GET /rest/1.0/torrents/info/{id} & GET /rest/1.0/torrents
    let info_req = HttpRequest::new(
        HttpMethod::Get,
        &format!("/rest/1.0/torrents/info/{}", torrent_id),
    )
    .with_header("Authorization", &format!("Bearer {}", API_KEY));
    let info_resp = eng.handle_http(&info_req, 1_200);
    assert_eq!(info_resp.status, 200);
    assert!(info_resp.body_str().contains("\"status\":\"downloaded\""));
    assert!(info_resp.body_str().contains("\"progress\":100"));

    let list_req = HttpRequest::new(HttpMethod::Get, "/rest/1.0/torrents")
        .with_header("Authorization", &format!("Bearer {}", API_KEY));
    let list_resp = eng.handle_http(&list_req, 1_210);
    assert_eq!(list_resp.status, 200);
    assert!(list_resp.body_str().contains(&torrent_id));

    // 7. POST /rest/1.0/unrestrict/link
    let virtual_link = format!("http://debrid.zima.lan:8099/d/{}/1", torrent_id);
    let unrestrict_req = HttpRequest::new(HttpMethod::Post, "/rest/1.0/unrestrict/link")
        .with_header("Authorization", &format!("Bearer {}", API_KEY))
        .with_form_body(&format!("link={}", percent_encode(&virtual_link)));
    let unrestrict_resp = eng.handle_http(&unrestrict_req, 1_250);
    assert_eq!(unrestrict_resp.status, 200);
    let download_url =
        extract_json_str(unrestrict_resp.body_str(), "download").expect("download url");
    assert!(download_url.starts_with("http://debrid.zima.lan:8099/stream/"));
    assert!(download_url.ends_with("/Dune.Part.Two.2160p.mkv"));

    // GET /rest/1.0/downloads
    let dl_req = HttpRequest::new(HttpMethod::Get, "/rest/1.0/downloads")
        .with_header("Authorization", &format!("Bearer {}", API_KEY));
    let dl_resp = eng.handle_http(&dl_req, 1_260);
    assert_eq!(dl_resp.status, 200);
    assert!(dl_resp.body_str().contains("Dune.Part.Two.2160p.mkv"));

    // 8. HTTP 206 Partial Content sequential streaming + seek jump
    let stream_path = download_url
        .strip_prefix("http://debrid.zima.lan:8099")
        .unwrap();
    let range1 = HttpRequest::new(HttpMethod::Get, stream_path)
        .with_header("Range", "bytes=0-1048575");
    let r1 = eng.handle_http(&range1, 1_300);
    assert_eq!(r1.status, 206);
    assert_eq!(
        r1.header("Content-Range"),
        Some("bytes 0-1048575/33554432")
    );
    assert_eq!(r1.header("Content-Length"), Some("1048576"));
    assert_eq!(r1.header("X-SexDebrid-Ready"), Some("1"));
    assert_eq!(eng.denim_power_hint(), DenimPowerHint::ActiveStreaming);

    // Seek jump to 20 MiB
    let range2 = HttpRequest::new(HttpMethod::Get, stream_path)
        .with_header("Range", "bytes=20971520-22020095");
    let r2 = eng.handle_http(&range2, 1_400);
    assert_eq!(r2.status, 206);
    assert_eq!(
        r2.header("Content-Range"),
        Some("bytes 20971520-22020095/33554432")
    );

    let session = eng.streams.values().next().expect("active stream session");
    assert_eq!(session.seek_count, 1);
    assert_eq!(session.cursor, 20_971_520);

    // Verify head 4 MiB + tail 2 MiB prioritization when pieces are missing
    let prioritized = session.prioritized_pieces(&|_| false);
    assert!(!prioritized.is_empty());
    assert_eq!(prioritized[0].priority, PiecePriority::HeadCritical);
    let head_count = (HEAD_PRIORITY_BYTES / (256 * 1024)) as usize;
    let tail_count = (TAIL_PRIORITY_BYTES / (256 * 1024)) as usize;
    assert_eq!(
        prioritized
            .iter()
            .filter(|p| p.priority == PiecePriority::HeadCritical)
            .count(),
        head_count
    );
    assert_eq!(
        prioritized
            .iter()
            .filter(|p| p.priority == PiecePriority::TailCritical)
            .count(),
        tail_count
    );

    // Out-of-bounds range -> 416 Range Not Satisfiable
    let bad_range = HttpRequest::new(HttpMethod::Get, stream_path)
        .with_header("Range", "bytes=999999999-");
    let r_bad = eng.handle_http(&bad_range, 1_500);
    assert_eq!(r_bad.status, 416);

    // 9. DELETE /rest/1.0/torrents/delete/{id}
    let del_req = HttpRequest::new(
        HttpMethod::Delete,
        &format!("/rest/1.0/torrents/delete/{}", torrent_id),
    )
    .with_header("Authorization", &format!("Bearer {}", API_KEY));
    let del_resp = eng.handle_http(&del_req, 1_600);
    assert_eq!(del_resp.status, 204);
    assert!(eng.torrents.is_empty());
}

#[test]
fn put_add_torrent_parses_real_sex_torrent_metainfo() {
    let mut eng = make_engine(true, true);

    // Build a real v1 .torrent file using sex_torrent::create::Creator.
    let mut opts = Options::new("Blade.Runner.mkv", Version::V1);
    opts.piece_length = Some(16 * 1024);
    let mut creator = Creator::new(opts, vec![FileSpec::new(&["Blade.Runner.mkv"], 32 * 1024)])
        .expect("creator");
    creator.feed(&vec![0xAB; 32 * 1024]).expect("feed");
    let torrent_bytes = creator.finish().expect("finish");

    let req = HttpRequest::new(HttpMethod::Put, "/rest/1.0/torrents/addTorrent")
        .with_header("Authorization", &format!("Bearer {}", API_KEY))
        .with_body(torrent_bytes);
    let resp = eng.handle_http(&req, 2_000);
    assert_eq!(resp.status, 201);
    let id = extract_json_str(resp.body_str(), "id").expect("torrent id");
    let rec = eng.torrents.get(&id).expect("torrent record");
    assert_eq!(rec.filename, "Blade.Runner.mkv");
    assert_eq!(rec.total_bytes, 32 * 1024);
}

#[test]
fn torbox_and_alldebrid_compat_shims() {
    let mut eng = make_engine(true, true);
    seed_cached_movie(&mut eng, HASH_CACHED, "Interstellar.2160p.mkv", 8 * 1024 * 1024, 1_000);

    // TorBox: checkcached
    let tb_check = HttpRequest::new(
        HttpMethod::Get,
        &format!("/v1/api/torrents/checkcached?hash={},{}", HASH_CACHED, HASH_UNCACHED),
    )
    .with_header("Authorization", &format!("Bearer {}", API_KEY));
    let tb_check_resp = eng.handle_http(&tb_check, 1_100);
    assert_eq!(tb_check_resp.status, 200);
    assert!(tb_check_resp.body_str().contains(HASH_CACHED));
    assert!(!tb_check_resp.body_str().contains(HASH_UNCACHED));

    // TorBox: createtorrent
    let magnet = format!("magnet:?xt=urn:btih:{}&dn=Interstellar.2160p.mkv", HASH_CACHED);
    let tb_create = HttpRequest::new(HttpMethod::Post, "/v1/api/torrents/createtorrent")
        .with_header("Authorization", &format!("Bearer {}", API_KEY))
        .with_form_body(&format!("magnet={}", percent_encode(&magnet)));
    let tb_create_resp = eng.handle_http(&tb_create, 1_200);
    assert_eq!(tb_create_resp.status, 200);
    let tid = extract_json_str(tb_create_resp.body_str(), "id").expect("torbox id");

    // TorBox: requestdl
    let tb_dl = HttpRequest::new(
        HttpMethod::Get,
        &format!(
            "/v1/api/torrents/requestdl?token={}&torrent_id={}&file_id=1",
            API_KEY, tid
        ),
    );
    let tb_dl_resp = eng.handle_http(&tb_dl, 1_300);
    assert_eq!(tb_dl_resp.status, 200);
    assert!(tb_dl_resp.body_str().contains("/stream/"));

    // AllDebrid: /v4/magnet/instant
    let ad_instant = HttpRequest::new(
        HttpMethod::Get,
        &format!(
            "/v4/magnet/instant?apikey={}&magnets[]={}",
            API_KEY, HASH_CACHED
        ),
    );
    let ad_instant_resp = eng.handle_http(&ad_instant, 1_400);
    assert_eq!(ad_instant_resp.status, 200);
    assert!(ad_instant_resp.body_str().contains("\"instant\":true"));

    // AllDebrid: /v4/magnet/upload
    let ad_upload = HttpRequest::new(
        HttpMethod::Post,
        &format!("/v4/magnet/upload?apikey={}", API_KEY),
    )
    .with_form_body(&format!("magnets[]={}", percent_encode(&magnet)));
    let ad_upload_resp = eng.handle_http(&ad_upload, 1_500);
    assert_eq!(ad_upload_resp.status, 200);
    assert!(ad_upload_resp.body_str().contains("\"ready\":true"));

    // AllDebrid: /v4/link/unlock
    let ad_unlock = HttpRequest::new(
        HttpMethod::Get,
        &format!(
            "/v4/link/unlock?apikey={}&link={}",
            API_KEY,
            percent_encode(&format!("http://debrid.zima.lan:8099/d/{}/1", tid))
        ),
    );
    let ad_unlock_resp = eng.handle_http(&ad_unlock, 1_600);
    assert_eq!(ad_unlock_resp.status, 200);
    assert!(ad_unlock_resp.body_str().contains("/stream/"));
}

#[test]
fn stremio_addon_manifest_stream_and_upstream_wrapping() {
    let mut eng = make_engine(true, true);
    seed_cached_movie(&mut eng, HASH_CACHED, "Oppenheimer.2160p.mkv", 12 * 1024 * 1024, 1_000);
    eng.index_imdb("tt15398776", HASH_CACHED);

    // Manifest
    let m_req = HttpRequest::new(
        HttpMethod::Get,
        &format!("/stremio/{}/manifest.json", API_KEY),
    );
    let m_resp = eng.handle_http(&m_req, 1_100);
    assert_eq!(m_resp.status, 200);
    assert!(m_resp.body_str().contains("\"id\":\"org.sexos.debrid\""));
    assert!(m_resp.body_str().contains("\"resources\":[\"stream\"]"));

    // Stream endpoint for Brootlite
    let s_req = HttpRequest::new(
        HttpMethod::Get,
        &format!("/stremio/{}/stream/movie/tt15398776.json", API_KEY),
    );
    let s_resp = eng.handle_http(&s_req, 1_200);
    assert_eq!(s_resp.status, 200);
    assert!(s_resp.body_str().contains("[RD+] SexDebrid Cached"));
    assert!(s_resp.body_str().contains("/stream/"));

    // Wrap upstream Stremio addon infoHash stream into instant HTTP stream URL
    let upstream = format!(
        "{{\"streams\":[{{\"name\":\"Torrentio 4K\",\"title\":\"Oppenheimer 2160p\",\"infoHash\":\"{}\"}}]}}",
        HASH_CACHED
    );
    let wrapped = wrap_upstream_stremio_streams(&mut eng, &upstream, 1_300);
    assert!(wrapped.contains("[RD+] Torrentio 4K"));
    assert!(wrapped.contains("http://debrid.zima.lan:8099/stream/"));
}

#[test]
fn lru_eviction_denim_idle_and_cow_library_promotion() {
    let mut eng = make_engine(true, true);
    // Quota is 100 MiB. Insert 3 x 40 MiB entries -> oldest unpinned evicted.
    let h1 = "1111111111111111111111111111111111111111";
    let h2 = "2222222222222222222222222222222222222222";
    let h3 = "3333333333333333333333333333333333333333";

    seed_cached_movie(&mut eng, h1, "Old.Movie.mkv", 40 * 1024 * 1024, 1_000);
    seed_cached_movie(&mut eng, h2, "Mid.Movie.mkv", 40 * 1024 * 1024, 2_000);

    // Promote h1 via SEXFS2 CoW reflink (zero extra disk writes, pins h1!)
    let promo = eng
        .promote_to_library(h1, 1, "movie")
        .expect("cow promotion");
    assert!(promo.zero_copy_reflink);
    assert_eq!(promo.extra_disk_bytes, 0);
    assert_eq!(promo.target_library_path, "/srv/media/Movies/Old.Movie.mkv");

    // Adding h3 (40 MiB -> 120 MiB > 100 MiB quota) must evict h2 (unpinned LRU), keeping pinned h1!
    seed_cached_movie(&mut eng, h3, "New.Movie.mkv", 40 * 1024 * 1024, 3_000);
    assert!(eng.cache.get(h1).is_some(), "pinned promoted movie must survive eviction");
    assert!(eng.cache.get(h2).is_none(), "oldest unpinned movie should be evicted");
    assert!(eng.cache.get(h3).is_some());
    assert_eq!(eng.cache.eviction_log().len(), 1);
    assert_eq!(eng.cache.eviction_log()[0].info_hash, h2);

    // No active streams or incomplete swarms -> Denim AggressiveIdle!
    assert_eq!(eng.denim_power_hint(), DenimPowerHint::AggressiveIdle);

    // WebUI dashboard renders with frosted-glass dark-mode & promotion button
    let ui = eng.handle_http(&HttpRequest::new(HttpMethod::Get, "/"), 3_100);
    assert_eq!(ui.status, 200);
    assert!(ui.body_str().contains("VPN KILL-SWITCH: PROTECTED"));
    assert!(ui.body_str().contains("Promote to Brootlite Library"));
    assert!(ui.body_str().contains("AggressiveIdle"));
}

#[test]
fn vpn_killswitch_fail_closed_blocks_uncached_swarms_but_allows_local_cache() {
    let mut eng = make_engine(true, false); // strict=true, VPN DOWN!
    seed_cached_movie(&mut eng, HASH_CACHED, "Cached.Local.mkv", 4 * 1024 * 1024, 1_000);

    // Uncached magnet must be blocked (fail-closed HTTP 503) and leak attempt counted!
    let uncached_magnet = format!("magnet:?xt=urn:btih:{}&dn=Uncached.mkv", HASH_UNCACHED);
    let blocked_req = HttpRequest::new(HttpMethod::Post, "/rest/1.0/torrents/addMagnet")
        .with_header("Authorization", &format!("Bearer {}", API_KEY))
        .with_form_body(&format!("magnet={}", percent_encode(&uncached_magnet)));
    let blocked_resp = eng.handle_http(&blocked_req, 1_100);
    assert_eq!(blocked_resp.status, 503);
    assert!(blocked_resp.body_str().contains("vpn_killswitch_blocked"));
    assert_eq!(eng.vpn.blocked_attempts, 1);

    // Locally cached magnet still works over LAN even while VPN is down!
    let cached_magnet = format!("magnet:?xt=urn:btih:{}&dn=Cached.Local.mkv", HASH_CACHED);
    let ok_req = HttpRequest::new(HttpMethod::Post, "/rest/1.0/torrents/addMagnet")
        .with_header("Authorization", &format!("Bearer {}", API_KEY))
        .with_form_body(&format!("magnet={}", percent_encode(&cached_magnet)));
    let ok_resp = eng.handle_http(&ok_req, 1_200);
    assert_eq!(ok_resp.status, 201);

    // Bringing VPN tunnel UP unblocks uncached swarms immediately.
    eng.vpn.set_state(VpnTunnelState::Up {
        interface: String::from("wg0"),
        exit_ip: String::from("10.64.0.99"),
    });
    let retry_resp = eng.handle_http(&blocked_req, 1_300);
    assert_eq!(retry_resp.status, 201);
}

#[test]
fn mirror_aggregator_ranks_cached_then_web_then_torznab_and_deduplicates() {
    use sex_debrid::aggregator::{FetchTask, TorznabIndexer, UpstreamAddon};

    let mut eng = make_engine(true, true);
    let h_cached = "cccccccccccccccccccccccccccccccccccccccc";
    let h_swarm_hi = "dddddddddddddddddddddddddddddddddddddddd";
    let h_swarm_lo = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";

    seed_cached_movie(&mut eng, h_cached, "Dune.2160p.Cached.mkv", 16 * 1024 * 1024, 1_000);
    eng.index_imdb("tt15239678", h_cached);

    eng.add_upstream_addon(UpstreamAddon::new("WebStreamr", "https://webstreamr.example"));
    eng.add_upstream_addon(UpstreamAddon::new("Torrentio", "https://torrentio.example"));
    eng.add_torznab_indexer(TorznabIndexer::new(
        "Prowlarr",
        "http://127.0.0.1:9696/1/api",
        "<REDACTED_IN_MULTIPASS>",
    ));

    // Verify fetch planning for movie + series
    let tasks = eng.plan_mirror_fetches("movie", "tt15239678");
    assert_eq!(tasks.len(), 3);
    assert!(matches!(
        &tasks[0],
        FetchTask::StremioAddon { name, url } if name == "WebStreamr" && url.ends_with("/stream/movie/tt15239678.json")
    ));
    assert!(matches!(
        &tasks[2],
        FetchTask::TorznabIndexer { name, url } if name == "Prowlarr" && url.contains("t=movie") && url.contains("imdbid=15239678") && url.contains("REDACTED_IN_MULTIPASS")
    ));

    let series_tasks = eng.plan_mirror_fetches("series", "tt0944947:1:2");
    assert!(matches!(
        &series_tasks[2],
        FetchTask::TorznabIndexer { url, .. } if url.contains("t=tvsearch") && url.contains("season=1") && url.contains("ep=2")
    ));

    // Mock upstream Stremio responses: direct HTTPS web mirror + duplicate cached hash + low-seeder swarm
    let webstreamr_json = r#"{"streams":[{"name":"WebStreamr 1080p","title":"Direct CDN Mirror 1080p","url":"https://cdn.example/dune-1080p.mp4"}]}"#;
    let torrentio_json = format!(
        r#"{{"streams":[{{"name":"Torrentio 4K","title":"Dune 2160p 👤 50","infoHash":"{}"}},{{"name":"Torrentio 720p","title":"Dune 720p 👤 8","infoHash":"{}"}}]}}"#,
        h_cached, h_swarm_lo
    );

    // Mock Torznab XML from Prowlarr with high-seeder 4K torrent + duplicate low-seeder hash
    let torznab_xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:torznab="http://torznab.com/schemas/2015/feed">
  <channel>
    <item>
      <title>Dune.Part.Two.2024.2160p.UHD.REMUX</title>
      <torznab:attr name="infohash" value="{}"/>
      <torznab:attr name="seeders" value="240"/>
      <torznab:attr name="size" value="42949672960"/>
    </item>
    <item>
      <title>Dune.Part.Two.2024.720p.WEB-DL</title>
      <torznab:attr name="infohash" value="{}"/>
      <torznab:attr name="seeders" value="12"/>
      <torznab:attr name="size" value="2147483648"/>
    </item>
  </channel>
</rss>"#,
        h_swarm_hi, h_swarm_lo
    );

    let json = eng.aggregate_stremio_streams(
        "movie",
        "tt15239678",
        &[("WebStreamr", webstreamr_json), ("Torrentio", &torrentio_json)],
        &[("Prowlarr", torznab_xml.as_bytes())],
        2_000,
    );

    // Ordering must be: [RD+] LocalCached -> [WEB] DirectWeb -> [P2P] High-Seeder 4K -> [P2P] 720p
    let pos_rd = json.find("[RD+]").expect("cached [RD+] stream");
    let pos_web = json.find("[WEB]").expect("direct [WEB] stream");
    let pos_hi = json.find("2160p.UHD.REMUX").expect("high-seeder Torznab 4K");
    let pos_lo = json.find("Dune 720p").expect("deduped 720p stream");
    assert!(pos_rd < pos_web, "LocalCached must rank before DirectWeb");
    assert!(pos_web < pos_hi, "DirectWeb must rank before uncached TorrentSwarm");
    assert!(pos_hi < pos_lo, "High-seeder 4K Torznab must rank before 720p");

    // Deduplicated across Torrentio + Prowlarr (merged source label + higher seeder count 12)
    assert!(json.contains("Torrentio+Prowlarr") || json.contains("Prowlarr+Torrentio"));
    assert!(json.contains("https://cdn.example/dune-1080p.mp4"));
    assert!(json.contains("http://debrid.zima.lan:8099/stream/"));
}
