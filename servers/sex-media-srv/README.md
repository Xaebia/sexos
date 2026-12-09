<div align="center">

# `sex-media-srv` — Brootlite / Qupid Media Cloud

**One `#![no_std]` Rust engine replacing Jellyfin, Navidrome, Koito, Kavita, Audiobookshelf, Dispatcharr, and Tracearr.**

`Rust 2021` · `#![no_std]` Core (`crates/sex-media-srv`) · `HTTP 0.0.0.0:8096` · `Zero-Copy SEXFS2` · `GPL-3.0-only`

[Why `sex-media-srv`](#why-sex-media-srv) · [Visual Showcase](#visual-showcase) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Use Cases](#runnable-use-case-examples) · [API Reference](#protocol--endpoint-reference) · [Tests & Scope](#tests--current-scope)

</div>

---

## Why `sex-media-srv`?

A typical homelab media stack runs seven separate daemons for movies/TV, lossless music, scrobble tracking, ebooks, audiobooks, IPTV/DVR, and stream analytics. **`sex-media-srv`** unifies all seven inside a single `#![no_std]` media cloud with zero-copy `FileLendRef` handles, direct `SEXFS2` CoW-reflink ingest from `sex-acquire`, and a 7-tab zero-CDN WebUI.

| Legacy Stack Replaced | `sex-media-srv` Module | What You Get in One Binary |
| :--- | :--- | :--- |
| **Jellyfin / Plex** | `jellyfin` + `transcode` | `/System/Info/Public`, `/Users/AuthenticateByName`, `/Users/{uid}/Items`, `/Resume`, `PlaybackInfo`, HLS `master.m3u8` / `variant.m3u8`, `MediaSegments`, Watch Party, and QSV/VAAPI + NVENC + WebVTT scheduling. |
| **Navidrome + Koito** | `subsonic` + `koito` | OpenSubsonic `1.16.1` (`/rest/ping`, `getArtists`, `getAlbumList2`, `getAlbum`, `search3`, `stream`, `star`/`unstar`, `scrobble`) feeding live Koito scrobble history (`/api/v1/koito/scrobbles`). |
| **Kavita + Audiobookshelf** | `books` (`sex-ebook`) | OPDS 2.0 catalog/search/download (`/opds/v2/*`) for EPUB/PDF/CBZ plus Audiobookshelf library & chapter/offset sync (`/api/libraries`, `/api/items/{id}`, `/api/me/progress/{id}`). |
| **Dispatcharr + HDHomeRun** | `iptv` + `dvr` | `/discover.json`, `/lineup.json`, `/playlist.m3u`, bounded `TunerPool` leases (`/auto/v{ch}`), XMLTV EPG `now`/`next` matching, DVR recordings, series rules, and timeshift. |
| **Tracearr / Tautulli** | `analytics` | Live active session tracking (`direct_play`, `remux`, `transcode_qsv`, `transcode_nvenc`), total bandwidth telemetry, stale session reaping, and watch-time leaderboards. |

---

## Visual Showcase

### Home, Continue Watching & `SEXFS2` CoW-Reflink Ingest

![sex-media-srv Home WebUI](../../docs/assets/server/sex-media-srv/webui-home.png)

### Lossless Music, Persistent Player Bar & Koito Scrobbles

![sex-media-srv Music and Koito WebUI](../../docs/assets/server/sex-media-srv/webui-music.png)

### HDHomeRun Live TV Pool, Live XMLTV EPG & DVR

![sex-media-srv Live TV and DVR WebUI](../../docs/assets/server/sex-media-srv/webui-livetv.png)

### Tracearr Active Stream Analytics & Leaderboard

![sex-media-srv Tracearr Analytics WebUI](../../docs/assets/server/sex-media-srv/webui-tracearr.png)

---

## Architecture

![sex-media-srv Architecture](../../docs/assets/server/sex-media-srv/architecture.svg)

```mermaid
flowchart LR
  subgraph Ingest["Ingest & Clients"]
    Acq["sex-acquire (:8085) CoW Reflink"]
    Scan["--media-dir / /api/v1/upload"]
    IPTVIn["--m3u & --xmltv"]
    Apps["Infuse / Symfonium / OPDS / HDHomeRun"]
  end

  subgraph Engine["sex-media-srv (0.0.0.0:8096)"]
    Cat["Unified Catalog + FileLendRef"]
    JF["jellyfin + transcode (QSV/NVENC)"]
    Sub["OpenSubsonic + Koito"]
    Books["books (OPDS 2.0 + ABS)"]
    Live["iptv TunerPool + DVR"]
    Trace["analytics (Tracearr)"]
  end

  subgraph Plane["Zero-Copy & Hardware"]
    FS["SEXFS2 / sex-io-ring Lend"]
    GPU["QSV/VAAPI · NVDEC/NVENC"]
  end

  Acq --> Cat
  Scan --> Cat
  IPTVIn --> Live
  Apps --> JF
  Apps --> Sub
  Apps --> Books
  Apps --> Live
  JF --> GPU
  Cat --> FS
  JF --> Trace
```

---

## Quickstart

### Build & Run from Source

```sh
# Build the daemon (package: sex-media-srv-server, binary: sex-media-srv)
cargo build -p sex-media-srv-server --release

# Start locally on 127.0.0.1:8096 with QuickSync/VAAPI and 4 IPTV tuners
# (Default bind is 0.0.0.0:8096; non-loopback binds fail closed on ingest unless --auth-token or SEX_MEDIA_AUTH_TOKEN is set)
cargo run -p sex-media-srv-server -- \
  --bind 127.0.0.1:8096 \
  --server-name "Zima Brootlite / Qupid Media Cloud" \
  --hw-accel qsv \
  --tuners 4
```

Open **`http://127.0.0.1:8096/`** in your browser for the 7-tab WebUI (`Home`, `Movies & TV`, `Music & Koito`, `Books & Audiobooks`, `Live TV & EPG/DVR`, `Unified Upload & Docs`, `Live Streams (Tracearr)`). Default seeded admin credentials: username `admin`, password `sexos`.

### CLI Flags & Environment Variables

> **Note:** `servers/sex-media-srv/src/main.rs` reads `SEX_MEDIA_AUTH_TOKEN` (`SEX_LAYOUT_SEED` is build-time only) and does **not** implement `--help` or `-h` (unknown flags are ignored). Non-loopback `--bind` (including the `0.0.0.0:8096` default) fails closed (`401`) on `POST /api/v1/upload` and `POST /api/v1/ingest/cow-reflink` unless `--auth-token` / `SEX_MEDIA_AUTH_TOKEN` is configured and presented via `Authorization: Bearer` or `X-Multipass-Session`.

| CLI Flag | Environment Variable | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `--bind <addr>` | *(CLI only)* | `0.0.0.0:8096` | HTTP listener address (use `127.0.0.1:8096` for local-only unauthenticated ingest). |
| `--base-url <url>` | *(CLI only)* | `http://<bind>` | Advertised base URL for HDHomeRun, Watch Party, and Jellyfin metadata. |
| `--server-name <name>` | *(CLI only)* | `Brootlite / Qupid Media Cloud` | Display name in `/System/Info/Public` and WebUI hero banner. |
| `--tuners <N>` | *(CLI only)* | `4` | Virtual HDHomeRun IPTV/DVR tuner count (minimum `1`). |
| `--hw-accel <backend>` | *(CLI only)* | `qsv` | Hardware accel backend: `nvenc`/`nvidia`/`nvdec`, `sw`/`software`/`cpu`, or `qsv` (default `vaapi-qsv`). |
| `--media-dir <dir>` | *(CLI only)* | *(none)* | Repeatable flag; recursively scans directory entries into the unified catalog at startup. |
| `--m3u <path>` | *(CLI only)* | *(none)* | Loads `#EXTM3U`/`#EXTINF` IPTV channel lineup at startup. |
| `--xmltv <path>` | *(CLI only)* | *(none)* | Loads XMLTV `<tv>` EPG programme schedule at startup. |
| `--auth-token <token>` | `SEX_MEDIA_AUTH_TOKEN` | *(unset)* | Bearer / `X-Multipass-Session` token for `/api/v1/upload` and `/api/v1/ingest/cow-reflink` (CLI overrides env). |

---

## Runnable Use-Case Examples

### Use Case 1 — Zero-Copy `sex-acquire` CoW-Reflink Ingest & Adaptive 4K HLS Playback

Import a 4K HEVC release via CoW reflink, check Jellyfin playback planning for a 1080p/4 Mbps client, and fetch the adaptive HLS master playlist:

```sh
M="http://127.0.0.1:8096"

# 1. Zero-copy CoW reflink handoff from sex-acquire
curl -sf -X POST "$M/api/v1/ingest/cow-reflink" -H 'Content-Type: application/json' \
  -d '{"source_path":"/srv/acquire/complete/Dune.Part.Two.2024.2160p.HEVC.HDR.mkv","dest_path":"/srv/media/movies/Dune.Part.Two.2024.2160p.HEVC.HDR.mkv","size_bytes":24000000000,"reflink_cow":true}'

# 2. Authenticate as default admin and inspect catalog item IDs
curl -sf -X POST "$M/Users/AuthenticateByName" -H 'Content-Type: application/json' \
  -d '{"Username":"admin","Pw":"sexos"}'
curl -sf "$M/Users/1/Items"

# 3. Inspect PlaybackInfo and adaptive HLS master playlist for item 1
curl -sf "$M/Items/1/PlaybackInfo?MaxStreamingBitrate=4000000&MaxHeight=1080"
curl -sf "$M/Videos/1/master.m3u8?MaxStreamingBitrate=4000000&MaxHeight=1080"
```

### Use Case 2 — OpenSubsonic FLAC Scrobbling, Koito Feed & OPDS 2.0 / Audiobookshelf Sync

Ingest lossless FLAC, EPUB, and M4B items, scrobble via OpenSubsonic, and sync audiobook progress:

```sh
M="http://127.0.0.1:8096"

curl -sf -X POST "$M/api/v1/upload" -H 'Content-Type: application/json' \
  -d '{"filename":"01 - Ready Lets Go.flac","category":"music","path":"/srv/media/music/Boards of Canada/Geogaddi/01 - Ready Lets Go.flac","size_bytes":28000000}'
curl -sf -X POST "$M/api/v1/upload" -H 'Content-Type: application/json' \
  -d '{"filename":"Frank Herbert - Dune.epub","category":"book","path":"/srv/media/books/Frank Herbert - Dune.epub","size_bytes":3200000}'
curl -sf -X POST "$M/api/v1/upload" -H 'Content-Type: application/json' \
  -d '{"filename":"Andy Weir - Project Hail Mary.m4b","category":"audiobook","path":"/srv/media/audiobooks/Andy Weir - Project Hail Mary.m4b","size_bytes":420000000}'

# OpenSubsonic artists + Koito scrobble (use the Audio item_id returned above)
curl -sf "$M/rest/getArtists.view?f=json"
curl -sf "$M/rest/scrobble.view?id=4&submission=true&f=json"
curl -sf "$M/api/v1/koito/scrobbles"

# OPDS 2.0 catalog & Audiobookshelf progress sync
curl -sf "$M/opds/v2/catalog"
curl -sf -X PATCH "$M/api/me/progress/6" -H 'Content-Type: application/json' \
  -d '{"currentTime":1845.5,"duration":57600,"isFinished":false}'
```

### Use Case 3 — HDHomeRun Live TV Tuner Pool, XMLTV EPG, DVR & Tracearr Stream Analytics

Launch with a live M3U/XMLTV lineup, lease a tuner, schedule a DVR recording, and post live Tracearr stream telemetry:

```sh
NOW_START=$(date -u +%Y%m%d000000)
NOW_STOP=$(date -u +%Y%m%d235959)
cat > /tmp/zima-tv.m3u <<'EOF'
#EXTM3U
#EXTINF:-1 tvg-id="nasa-uhd" tvg-chno="101" group-title="Science",NASA TV UHD
http://127.0.0.1:19000/nasa-uhd.ts
EOF
cat > /tmp/zima-epg.xml <<EOF
<tv><programme channel="nasa-uhd" start="$NOW_START +0000" stop="$NOW_STOP +0000"><title>Artemis Telemetry</title></programme></tv>
EOF

# Start server in background or separate terminal:
# cargo run -p sex-media-srv-server -- --bind 127.0.0.1:8096 --m3u /tmp/zima-tv.m3u --xmltv /tmp/zima-epg.xml

M="http://127.0.0.1:8096"
curl -sf "$M/discover.json"
curl -sf "$M/api/v1/iptv/channels"
curl -sf -i -H "X-Client-Id: apple-tv-livingroom" "$M/auto/v101"
curl -sf -X POST "$M/api/v1/dvr/recordings" -H 'Content-Type: application/json' \
  -d '{"guide_number":"101","title":"Artemis Telemetry Special"}'

curl -sf -X POST "$M/api/v1/analytics/sessions" -H 'Content-Type: application/json' \
  -d '{"username":"andreas","device_name":"Apple TV 4K","client_app":"Infuse 8","ip_addr":"100.64.0.12","item_id":1,"item_title":"Dune Part Two","method":"direct_play","video_codec":"hevc","audio_codec":"eac3","resolution":"2160p","bitrate_kbps":22000,"bandwidth_kbps":24000,"position_ms":2400000,"duration_ms":9960000}'
curl -sf "$M/api/v1/analytics/sessions"
```

---

## Protocol & Endpoint Reference

| Surface | Key Endpoints |
| :--- | :--- |
| **WebUI & Watch Party** | `GET /`, `/ui`, `/app`; `POST /api/v1/watch-party` |
| **Ingest & Catalog** | `POST /api/v1/upload`, `POST /api/v1/ingest/cow-reflink`, `GET /api/v1/ingest/history`, `GET /api/v1/library/summary`, `GET /api/v1/documents`, `GET /api/v1/photos` |
| **Jellyfin & Transcode** | `GET /System/Info/Public`, `POST /Users/AuthenticateByName`, `GET /Users/{uid}/Items`, `/Resume`, `GET/POST /Items/{id}/PlaybackInfo`, `POST /Sessions/Playing/Progress`, `GET /MediaSegments/{id}`, `GET /Videos/{id}/master.m3u8`, `/hls/variant.m3u8`, `GET/POST/DELETE /api/v1/transcode/jobs`, `POST /api/v1/transcode/subtitles/vtt` |
| **OpenSubsonic & Koito** | `GET /rest/{ping,getLicense,getArtists,getAlbumList2,getAlbum,search3,scrobble,star,unstar,stream}.view`, `GET /api/v1/koito/scrobbles` |
| **Books & Audiobooks** | `GET /opds/v2/catalog`, `/opds/v2/search?query=`, `/opds/v2/download/{id}`, `GET /api/libraries`, `GET /api/items/{id}`, `GET/PATCH/POST /api/me/progress/{id}` |
| **IPTV & DVR** | `GET /discover.json`, `/lineup_status.json`, `/lineup.json`, `/playlist.m3u`, `GET /auto/v{guide}`, `DELETE /tuners/{lease}`, `GET/POST /api/v1/iptv/channels`, `/groups`, `GET/POST/DELETE /api/v1/dvr/{recordings,series-rules,timeshift}` |
| **Tracearr Analytics** | `GET/POST /api/v1/analytics/sessions`, `DELETE /api/v1/analytics/sessions/{sid}`, `GET /api/v1/analytics/history` |

---

## Tests & Current Scope

### Automated Verification

```sh
cargo test -p sex-media-srv -p sex-media-srv-server
```

Verified passing **21/21** tests (`13` protocol tests in `crates/sex-media-srv/tests/protocol_tests.rs`, `6` media cloud tests in `crates/sex-media-srv/tests/media_cloud_tests.rs`, and `2` daemon framing/containment tests in `servers/sex-media-srv`).

### What Works Today & Current Scope

- **Default bind is `0.0.0.0:8096`:** Pass `--bind 127.0.0.1:8096` when running locally without `--auth-token` / `SEX_MEDIA_AUTH_TOKEN`, or supply `--auth-token` when binding non-loopback interfaces so `/api/v1/upload` and `/api/v1/ingest/cow-reflink` remain authenticated.
- **Stream descriptors on host:** Endpoints like `/Videos/{id}/hls/{seg}.ts` and `/auto/v{guide}` return host `StreamDescriptor` metadata (`HlsSegment` / `LiveIptv`) suitable for `sex-io-ring` / SexOS DMA playback; static files ingested from real paths stream directly via OPDS/Subsonic download paths.
- **Background reaper:** Every 5 seconds the daemon automatically ticks DVR schedules and reaps expired tuner leases (`120s`) and stale Tracearr sessions (`120s`).
