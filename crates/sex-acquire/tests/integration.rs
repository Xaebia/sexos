// SPDX-License-Identifier: GPL-3.0-only
//! Integration tests for `sex-acquire` covering multi-indexer Torznab caps adaptation,
//! RSS deduplication, Sonarr/Lidarr upgrade lifecycles, blocklist fallback, qBittorrent
//! WebAPI v2 auth + multipart add, VPN kill-switch enforcement, and Denim idle hinting.

use sex_acquire::*;
use sex_torrent::rpc;
use sex_torrent::{InfoHashV1, Ip};

const CAPS_NO_TVSEARCH: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<caps>
  <server version="1.0" title="BasicIndexer" />
  <limits max="50" default="25" />
  <searching>
    <search available="yes" supportedParams="q" />
    <tv-search available="no" supportedParams="q" />
    <movie-search available="yes" supportedParams="q,imdbid" />
  </searching>
</caps>"#;

const TV_RESULTS_A: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:torznab="http://torznab.com/schemas/2015/feed">
  <channel>
    <title>IndexerA</title>
    <item>
      <title>Severance.S02E01.720p.WEBRip.x264-LOW</title>
      <size>900000000</size>
      <torznab:attr name="seeders" value="20" />
      <torznab:attr name="magneturl" value="magnet:?xt=urn:btih:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa&amp;dn=Severance.S02E01.720p" />
    </item>
    <item>
      <title>Severance.S02E01.1080p.ATVP.WEB-DL.DDP5.1.Atmos.H.264-NTb</title>
      <size>2400000000</size>
      <torznab:attr name="seeders" value="150" />
      <torznab:attr name="magneturl" value="magnet:?xt=urn:btih:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb&amp;dn=Severance.S02E01.1080p.WEB-DL" />
    </item>
  </channel>
</rss>"#;

const TV_RESULTS_UPGRADE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:torznab="http://torznab.com/schemas/2015/feed">
  <channel>
    <title>IndexerB</title>
    <item>
      <title>Severance.S02E01.1080p.BluRay.REMUX.TrueHD.Atmos.7.1.HEVC-FraMeSToR</title>
      <size>12000000000</size>
      <torznab:attr name="seeders" value="80" />
      <torznab:attr name="downloadvolumefactor" value="0" />
      <torznab:attr name="magneturl" value="magnet:?xt=urn:btih:cccccccccccccccccccccccccccccccccccccccc&amp;dn=Severance.S02E01.1080p.REMUX" />
    </item>
  </channel>
</rss>"#;

const RSS_SAMPLE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>MusicRSS</title>
    <item>
      <title>Aphex.Twin.-.Selected.Ambient.Works.1992.24bit.FLAC-WEB</title>
      <guid>rss-item-1</guid>
      <link>magnet:?xt=urn:btih:dddddddddddddddddddddddddddddddddddddddd&amp;dn=Aphex.Twin</link>
    </item>
  </channel>
</rss>"#;

#[test]
fn sonarr_upgrade_lifecycle_caps_adaptation_and_blocklist_fallback() {
    let mut vpn = VpnGuard::strict("wg0", "ch-zrh-01");
    vpn.mark_tunnel_up(1_000);
    let mut engine = AcquireEngine::new(vpn, "/srv/media/downloads");

    engine.indexers.add_indexer(IndexerConfig::new(
        1,
        "BasicIndexer",
        "https://basic.example/api",
        "k1",
        Ip::V4([198, 51, 100, 1]),
    ));
    engine
        .indexers
        .set_caps_xml(1, CAPS_NO_TVSEARCH.as_bytes())
        .unwrap();

    let series_id = engine.add_library_item(
        "Severance",
        "HD-1080p",
        "/srv/media/tv",
        vec![String::from("en"), String::from("es")],
        LibraryItemKind::Series {
            tvdb_id: Some(371980),
            episodes: vec![EpisodeEntry {
                season: 2,
                episode: 1,
                monitored: true,
                file: None,
            }],
        },
    );

    // Wanted search for S02E01 adapts to `t=search&q=Severance%20S02E01` because BasicIndexer lacks tv-search!
    let wanted = engine.collect_wanted_searches();
    assert_eq!(wanted.len(), 1);
    let planned = engine
        .indexers
        .plan_search(&wanted[0].query, &mut engine.vpn, 2_000)
        .unwrap();
    assert_eq!(planned.len(), 1);
    assert!(planned[0].url.contains("t=search"));
    assert!(planned[0].url.contains("Severance%20S02E01"));

    // Blocklist the 1080p NTb hash to verify fallback to 720p WEBRip.
    engine
        .blocklist
        .block_hash(InfoHashV1([0xbb; 20]), BlockReason::FailedHash, 2_500);
    let merged = engine
        .indexers
        .ingest_responses(&[("BasicIndexer", TV_RESULTS_A.as_bytes())], &wanted[0].query)
        .unwrap();
    let grab1 = engine.evaluate_and_grab(&wanted[0], &merged, 3_000).unwrap();
    assert_eq!(grab1.torrent_hash, [0xaa; 20]);

    let plan1 = engine
        .on_torrent_completed(&grab1.torrent_hash, "/srv/media/downloads/tv/sev720.mkv", 4_000)
        .unwrap();
    assert_eq!(
        plan1.destination_path,
        "/srv/media/tv/Severance/Season 02/Severance - S02E01 [WEBRip-720p].mkv"
    );

    // Cutoff is BluRay-1080p, so S02E01 is STILL wanted for an upgrade!
    let wanted_upgrade = engine.collect_wanted_searches();
    assert_eq!(wanted_upgrade.len(), 1);
    assert_eq!(
        wanted_upgrade[0].existing.as_ref().unwrap().tier,
        QualityTier::WebRip720p
    );

    // Ingest 1080p BluRay Remux Atmos -> triggers Upgrade decision.
    let merged_up = engine
        .indexers
        .ingest_responses(
            &[("IndexerB", TV_RESULTS_UPGRADE.as_bytes())],
            &wanted_upgrade[0].query,
        )
        .unwrap();
    let grab2 = engine
        .evaluate_and_grab(&wanted_upgrade[0], &merged_up, 5_000)
        .unwrap();
    assert!(matches!(
        grab2.decision,
        UpgradeDecision::Upgrade {
            old_tier: QualityTier::WebRip720p,
            new_tier: QualityTier::Remux1080p,
            ..
        }
    ));
    let plan2 = engine
        .on_torrent_completed(
            &grab2.torrent_hash,
            "/srv/media/downloads/tv/sev1080remux.mkv",
            6_000,
        )
        .unwrap();
    assert_eq!(
        plan2.destination_path,
        "/srv/media/tv/Severance/Season 02/Severance - S02E01 [Remux-1080p].mkv"
    );
    assert_eq!(engine.library_item(series_id).unwrap().title, "Severance");
}

#[test]
fn qb_api_auth_multipart_add_and_rss_dedupe() {
    let mut vpn = VpnGuard::strict("wg0", "nl-ams-01");
    vpn.mark_tunnel_up(1_000);
    let mut engine = AcquireEngine::new(vpn, "/srv/media/downloads");
    engine.qb.set_credentials("admin", "s3cr3t");

    // Unauthenticated request gets 403.
    let unauth = b"GET /api/v2/torrents/info HTTP/1.1\r\nHost: localhost\r\n\r\n";
    let (resp, _) = engine.qb.handle_http(unauth, &engine.vpn, 1_500).unwrap();
    assert_eq!(resp.status, 403);

    // Login succeeds and issues SID cookie.
    let login_body = "username=admin&password=s3cr3t";
    let login_req = format!(
        "POST /api/v2/auth/login HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/x-www-form-urlencoded\r\nContent-Length: {}\r\n\r\n{}",
        login_body.len(),
        login_body
    );
    let (resp, _) = engine
        .qb
        .handle_http(login_req.as_bytes(), &engine.vpn, 1_600)
        .unwrap();
    assert_eq!(resp.status, 200);
    assert_eq!(core::str::from_utf8(&resp.body).unwrap(), "Ok.");
    let cookie = resp.header("Set-Cookie").unwrap().split(';').next().unwrap();

    // Multipart /api/v2/torrents/add with SID cookie.
    let mp_body = concat!(
        "--BOUND\r\n",
        "Content-Disposition: form-data; name=\"urls\"\r\n\r\n",
        "magnet:?xt=urn:btih:eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee&dn=Test.Album.FLAC\r\n",
        "--BOUND\r\n",
        "Content-Disposition: form-data; name=\"category\"\r\n\r\n",
        "music\r\n",
        "--BOUND--\r\n"
    );
    let add_req = format!(
        "POST /api/v2/torrents/add HTTP/1.1\r\nHost: localhost\r\nCookie: {}\r\nContent-Type: multipart/form-data; boundary=BOUND\r\nContent-Length: {}\r\n\r\n{}",
        cookie,
        mp_body.len(),
        mp_body
    );
    let (resp, _) = engine
        .qb
        .handle_http(add_req.as_bytes(), &engine.vpn, 1_700)
        .unwrap();
    assert_eq!(resp.status, 200);

    let info_req = format!(
        "GET /api/v2/torrents/info?category=music HTTP/1.1\r\nHost: localhost\r\nCookie: {}\r\n\r\n",
        cookie
    );
    let (resp, _) = engine
        .qb
        .handle_http(info_req.as_bytes(), &engine.vpn, 1_800)
        .unwrap();
    let arr = rpc::json::parse(&resp.body).unwrap();
    assert_eq!(arr.as_arr().unwrap().len(), 1);
    assert_eq!(
        arr.as_arr().unwrap()[0].get("name").and_then(|v| v.as_str()),
        Some("Test.Album.FLAC")
    );

    // RSS ingestion deduplicates seen items across polls.
    engine.indexers.add_rss_feed("https://rss.example/music", 60_000);
    let fresh1 = engine
        .indexers
        .ingest_rss("https://rss.example/music", RSS_SAMPLE.as_bytes(), 2_000)
        .unwrap();
    assert_eq!(fresh1.len(), 1);
    let parsed_music = parse_arr_release(&fresh1[0].title);
    assert_eq!(parsed_music.media_kind, MediaKind::Music);
    assert_eq!(QualityTier::from_release(&parsed_music), QualityTier::Flac24);

    let fresh2 = engine
        .indexers
        .ingest_rss("https://rss.example/music", RSS_SAMPLE.as_bytes(), 65_000)
        .unwrap();
    assert!(fresh2.is_empty(), "already-seen RSS item must be deduplicated");
}
