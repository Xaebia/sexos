// SPDX-License-Identifier: GPL-3.0-only
//! DebridNest / TorBox / AllDebrid compatibility shim + Stremio v3 Addon Stream Resolver.
//!
//! Supported compatibility routes:
//! - TorBox v1:
//!   - `GET /v1/api/torrents/checkcached`
//!   - `POST /v1/api/torrents/createtorrent`
//!   - `GET /v1/api/torrents/requestdl`
//! - AllDebrid v4:
//!   - `GET /v4/magnet/instant`
//!   - `POST|GET /v4/magnet/upload`
//!   - `GET /v4/link/unlock`
//! - Stremio v3 Addon (matches `apps/brootlite/src/stremio.rs`):
//!   - `GET /stremio/{token}/manifest.json`
//!   - `GET /stremio/{token}/stream/{type}/{id}.json`

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write;

use sex_torrent::magnet::Magnet;

use crate::http::{
    extract_json_str, json_escape, percent_decode, HttpMethod, HttpRequest, HttpResponse,
};
use crate::DebridEngine;

/// Handles TorBox v1 (`/v1/api/torrents/*`) routes.
pub fn handle_torbox(engine: &mut DebridEngine, req: &HttpRequest, now_ms: u64) -> HttpResponse {
    if let Err(e) = engine.auth.authenticate_request(req, now_ms) {
        return HttpResponse::json(
            e.http_status(),
            format!(
                "{{\"success\":false,\"error\":\"{}\",\"detail\":\"{}\",\"data\":null}}",
                json_escape(&e.message()),
                json_escape(&e.message())
            ),
        );
    }

    match (&req.method, req.path.as_str()) {
        (HttpMethod::Get, "/v1/api/torrents/checkcached") => {
            handle_torbox_checkcached(engine, req, now_ms)
        }
        (HttpMethod::Post, "/v1/api/torrents/createtorrent") => {
            handle_torbox_createtorrent(engine, req, now_ms)
        }
        (HttpMethod::Get, "/v1/api/torrents/requestdl") => {
            handle_torbox_requestdl(engine, req, now_ms)
        }
        _ => HttpResponse::json(
            404,
            String::from("{\"success\":false,\"detail\":\"Unknown TorBox endpoint\",\"data\":null}"),
        ),
    }
}

fn handle_torbox_checkcached(
    engine: &mut DebridEngine,
    req: &HttpRequest,
    now_ms: u64,
) -> HttpResponse {
    let raw_hashes = req.query_param("hash").unwrap_or_default();
    let mut hashes: Vec<String> = raw_hashes
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    for extra in req.query_params("hash[]") {
        let h = extra.trim().to_ascii_lowercase();
        if !h.is_empty() && !hashes.contains(&h) {
            hashes.push(h);
        }
    }

    let mut data = String::from("{");
    let mut first = true;
    for h in hashes {
        if let Some(cached) = engine.cache.get(&h).cloned() {
            if cached.completed_pieces() == 0 {
                continue;
            }
            engine.cache.touch(&h, now_ms);
            if !first {
                data.push(',');
            }
            first = false;
            let _ = write!(
                data,
                "\"{}\":{{\"name\":\"{}\",\"size\":{},\"hash\":\"{}\"}}",
                json_escape(&h),
                json_escape(&cached.name),
                cached.total_bytes,
                json_escape(&cached.info_hash)
            );
        }
    }
    data.push('}');

    HttpResponse::json(
        200,
        format!(
            "{{\"success\":true,\"detail\":\"Cache check complete\",\"data\":{}}}",
            data
        ),
    )
}

fn handle_torbox_createtorrent(
    engine: &mut DebridEngine,
    req: &HttpRequest,
    now_ms: u64,
) -> HttpResponse {
    let magnet = req.form_param("magnet").or_else(|| {
        core::str::from_utf8(&req.body)
            .ok()
            .and_then(|s| extract_json_str(s, "magnet"))
    });
    let Some(magnet_uri) = magnet else {
        return HttpResponse::json(
            400,
            String::from("{\"success\":false,\"detail\":\"Missing magnet parameter\",\"data\":null}"),
        );
    };

    match engine.add_magnet(&magnet_uri, now_ms) {
        Ok(id) => {
            let _ = engine.select_files(&id, "all", now_ms);
            let (numeric_id, hash) = engine
                .torrents
                .get(&id)
                .map(|t| (t.numeric_id, t.info_hash.clone()))
                .unwrap_or((0, String::new()));
            HttpResponse::json(
                200,
                format!(
                    "{{\"success\":true,\"detail\":\"Torrent added\",\"data\":{{\"torrent_id\":{},\"id\":\"{}\",\"hash\":\"{}\"}}}}",
                    numeric_id,
                    json_escape(&id),
                    json_escape(&hash)
                ),
            )
        }
        Err(e) => HttpResponse::json(
            e.status,
            format!(
                "{{\"success\":false,\"detail\":\"{}\",\"data\":null}}",
                json_escape(&e.message)
            ),
        ),
    }
}

fn handle_torbox_requestdl(
    engine: &mut DebridEngine,
    req: &HttpRequest,
    now_ms: u64,
) -> HttpResponse {
    let tid = req.query_param("torrent_id").unwrap_or_default();
    let fid: u32 = req
        .query_param("file_id")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);

    let torrent_id = engine
        .resolve_torrent_id(&tid)
        .unwrap_or_else(|| tid.clone());

    match engine.create_stream_link_for_torrent(&torrent_id, fid, now_ms) {
        Ok(dl) => HttpResponse::json(
            200,
            format!(
                "{{\"success\":true,\"detail\":\"Download link ready\",\"data\":\"{}\"}}",
                json_escape(&dl.download_url)
            ),
        ),
        Err(e) => HttpResponse::json(
            e.status,
            format!(
                "{{\"success\":false,\"detail\":\"{}\",\"data\":null}}",
                json_escape(&e.message)
            ),
        ),
    }
}

/// Handles AllDebrid v4 (`/v4/magnet/*`, `/v4/link/unlock`) routes.
pub fn handle_alldebrid(engine: &mut DebridEngine, req: &HttpRequest, now_ms: u64) -> HttpResponse {
    if let Err(e) = engine.auth.authenticate_request(req, now_ms) {
        return HttpResponse::json(
            e.http_status(),
            format!(
                "{{\"status\":\"error\",\"error\":{{\"code\":\"AUTH_BAD_APIKEY\",\"message\":\"{}\"}}}}",
                json_escape(&e.message())
            ),
        );
    }

    match (&req.method, req.path.as_str()) {
        (HttpMethod::Get, "/v4/magnet/instant") => handle_ad_instant(engine, req, now_ms),
        (HttpMethod::Post, "/v4/magnet/upload") | (HttpMethod::Get, "/v4/magnet/upload") => {
            handle_ad_upload(engine, req, now_ms)
        }
        (HttpMethod::Get, "/v4/link/unlock") | (HttpMethod::Post, "/v4/link/unlock") => {
            handle_ad_unlock(engine, req, now_ms)
        }
        _ => HttpResponse::json(
            404,
            String::from(
                "{\"status\":\"error\",\"error\":{\"code\":\"UNKNOWN_ENDPOINT\",\"message\":\"Not found\"}}",
            ),
        ),
    }
}

fn extract_ad_magnets(req: &HttpRequest) -> Vec<String> {
    let mut list = req.query_params("magnets[]");
    if list.is_empty() {
        list = req.form_params("magnets[]");
    }
    if list.is_empty() {
        if let Some(m) = req.query_param("magnet").or_else(|| req.form_param("magnet")) {
            list.push(m);
        }
    }
    list
}

fn extract_hash_from_magnet_or_hex(input: &str) -> String {
    if let Ok(m) = Magnet::parse(input) {
        return sex_torrent::to_hex(&m.info_hashes.wire());
    }
    input.trim().to_ascii_lowercase()
}

fn handle_ad_instant(engine: &mut DebridEngine, req: &HttpRequest, now_ms: u64) -> HttpResponse {
    let magnets = extract_ad_magnets(req);
    let mut arr = String::from("[");
    for (idx, m) in magnets.iter().enumerate() {
        if idx > 0 {
            arr.push(',');
        }
        let hash = extract_hash_from_magnet_or_hex(m);
        if let Some(cached) = engine.cache.get(&hash).cloned() {
            let instant = cached.completed_pieces() > 0;
            if instant {
                engine.cache.touch(&hash, now_ms);
            }
            let mut files = String::from("[");
            for (fi, f) in cached.files.iter().enumerate() {
                if fi > 0 {
                    files.push(',');
                }
                let _ = write!(
                    files,
                    "{{\"n\":\"{}\",\"s\":{}}}",
                    json_escape(f.filename()),
                    f.bytes
                );
            }
            files.push(']');
            let _ = write!(
                arr,
                "{{\"magnet\":\"{}\",\"hash\":\"{}\",\"instant\":{},\"files\":{}}}",
                json_escape(m),
                json_escape(&hash),
                instant,
                files
            );
        } else {
            let _ = write!(
                arr,
                "{{\"magnet\":\"{}\",\"hash\":\"{}\",\"instant\":false,\"files\":[]}}",
                json_escape(m),
                json_escape(&hash)
            );
        }
    }
    arr.push(']');
    HttpResponse::json(
        200,
        format!("{{\"status\":\"success\",\"data\":{{\"magnets\":{}}}}}", arr),
    )
}

fn handle_ad_upload(engine: &mut DebridEngine, req: &HttpRequest, now_ms: u64) -> HttpResponse {
    let magnets = extract_ad_magnets(req);
    if magnets.is_empty() {
        return HttpResponse::json(
            400,
            String::from(
                "{\"status\":\"error\",\"error\":{\"code\":\"MAGNET_MISSING\",\"message\":\"No magnets provided\"}}",
            ),
        );
    }

    let mut arr = String::from("[");
    for (idx, m) in magnets.iter().enumerate() {
        if idx > 0 {
            arr.push(',');
        }
        let magnet_uri = if m.starts_with("magnet:?") {
            m.clone()
        } else {
            format!("magnet:?xt=urn:btih:{}", m.trim())
        };
        match engine.add_magnet(&magnet_uri, now_ms) {
            Ok(id) => {
                let _ = engine.select_files(&id, "all", now_ms);
                if let Some(t) = engine.torrents.get(&id) {
                    let ready = engine.torrent_progress(t) == 100;
                    let _ = write!(
                        arr,
                        "{{\"magnet\":\"{}\",\"hash\":\"{}\",\"name\":\"{}\",\"size\":{},\"ready\":{},\"id\":{}}}",
                        json_escape(m),
                        json_escape(&t.info_hash),
                        json_escape(&t.filename),
                        t.total_bytes,
                        ready,
                        t.numeric_id
                    );
                }
            }
            Err(e) => {
                return HttpResponse::json(
                    e.status,
                    format!(
                        "{{\"status\":\"error\",\"error\":{{\"code\":\"UPLOAD_FAILED\",\"message\":\"{}\"}}}}",
                        json_escape(&e.message)
                    ),
                );
            }
        }
    }
    arr.push(']');
    HttpResponse::json(
        200,
        format!("{{\"status\":\"success\",\"data\":{{\"magnets\":{}}}}}", arr),
    )
}

fn handle_ad_unlock(engine: &mut DebridEngine, req: &HttpRequest, now_ms: u64) -> HttpResponse {
    let Some(link) = req.query_param("link").or_else(|| req.form_param("link")) else {
        return HttpResponse::json(
            400,
            String::from(
                "{\"status\":\"error\",\"error\":{\"code\":\"LINK_MISSING\",\"message\":\"Missing link\"}}",
            ),
        );
    };
    match engine.unrestrict_link(&link, now_ms) {
        Ok(dl) => HttpResponse::json(
            200,
            format!(
                "{{\"status\":\"success\",\"data\":{{\"link\":\"{}\",\"host\":\"sex-debrid\",\"filename\":\"{}\",\"filesize\":{},\"id\":\"{}\",\"streams\":[]}}}}",
                json_escape(&dl.download_url),
                json_escape(&dl.filename),
                dl.filesize,
                json_escape(&dl.id)
            ),
        ),
        Err(e) => HttpResponse::json(
            e.status,
            format!(
                "{{\"status\":\"error\",\"error\":{{\"code\":\"LINK_HOST_NOT_SUPPORTED\",\"message\":\"{}\"}}}}",
                json_escape(&e.message)
            ),
        ),
    }
}

/// Handles Stremio v3 Addon routes:
/// - `GET /stremio/{token}/manifest.json`
/// - `GET /stremio/{token}/stream/{type}/{id}.json`
pub fn handle_stremio(engine: &mut DebridEngine, req: &HttpRequest, now_ms: u64) -> HttpResponse {
    let Some(rest) = req.path.strip_prefix("/stremio/") else {
        return HttpResponse::rd_error(404, "unknown_stremio_route", 4);
    };
    let Some((raw_token, tail)) = rest.split_once('/') else {
        return HttpResponse::rd_error(404, "unknown_stremio_route", 4);
    };
    let token = percent_decode(raw_token, false);
    if let Err(e) = engine.auth.authenticate_token(&token, now_ms) {
        return HttpResponse::rd_error(e.http_status(), &e.message(), 8);
    }

    if tail == "manifest.json" {
        let manifest = concat!(
            "{",
            "\"id\":\"org.sexos.debrid\",",
            "\"version\":\"1.0.0\",",
            "\"name\":\"SexOS Local Debrid\",",
            "\"description\":\"Zero-latency local Real-Debrid & sequential BitTorrent HTTP Range streamer for Brootlite and RoxxyHub\",",
            "\"resources\":[\"stream\"],",
            "\"types\":[\"movie\",\"series\"],",
            "\"idPrefixes\":[\"tt\"],",
            "\"catalogs\":[]",
            "}"
        );
        return HttpResponse::json(200, String::from(manifest));
    }

    if let Some(stream_tail) = tail.strip_prefix("stream/") {
        let Some((media_type, raw_id_json)) = stream_tail.split_once('/') else {
            return HttpResponse::rd_error(400, "invalid_stream_path", 1);
        };
        let raw_id = raw_id_json.strip_suffix(".json").unwrap_or(raw_id_json);
        let item_id = percent_decode(raw_id, false);
        return handle_stremio_stream(engine, media_type, &item_id, req, now_ms);
    }

    HttpResponse::rd_error(404, "unknown_stremio_route", 4)
}

fn handle_stremio_stream(
    engine: &mut DebridEngine,
    media_type: &str,
    item_id: &str,
    req: &HttpRequest,
    now_ms: u64,
) -> HttpResponse {
    let mut streams_json = String::from("[");
    let mut count = 0usize;

    // 1. If caller passes `?infoHash=...` or `?magnet=...`, wrap it immediately into an
    //    instant HTTP Range-capable stream URL for Brootlite!
    if let Some(magnet_or_hash) = req
        .query_param("magnet")
        .or_else(|| req.query_param("infoHash"))
    {
        let file_idx: u32 = req
            .query_param("fileIdx")
            .and_then(|s| s.parse::<u32>().ok())
            .map(|i| i + 1) // Stremio fileIdx is 0-based; RD file_id is 1-based.
            .unwrap_or(1);
        let magnet_uri = if magnet_or_hash.starts_with("magnet:?") {
            magnet_or_hash
        } else {
            format!("magnet:?xt=urn:btih:{}", magnet_or_hash.trim())
        };
        if let Ok(tid) = engine.add_magnet(&magnet_uri, now_ms) {
            let _ = engine.select_files(&tid, "all", now_ms);
            if let Ok(dl) = engine.create_stream_link_for_torrent(&tid, file_idx, now_ms) {
                let badge = if engine
                    .torrents
                    .get(&tid)
                    .map(|t| engine.torrent_progress(t) == 100)
                    .unwrap_or(false)
                {
                    "[RD+] SexDebrid"
                } else {
                    "[RD] SexDebrid"
                };
                append_stremio_stream(
                    &mut streams_json,
                    &mut count,
                    badge,
                    &format!("{} ({} • {})", dl.filename, format_size(dl.filesize), media_type),
                    &dl.download_url,
                );
            }
        }
    }

    // 2. Match IMDb-indexed cached torrents (e.g., `tt1234567` or `tt1234567:1:1`).
    let base_imdb = item_id.split(':').next().unwrap_or(item_id).to_string();
    let hashes: Vec<String> = engine
        .imdb_index
        .get(item_id)
        .into_iter()
        .flatten()
        .chain(engine.imdb_index.get(&base_imdb).into_iter().flatten())
        .cloned()
        .collect();

    let mut seen_hashes = Vec::new();
    for hash in hashes {
        if seen_hashes.contains(&hash) {
            continue;
        }
        seen_hashes.push(hash.clone());
        if let Some(cached) = engine.cache.get(&hash).cloned() {
            if let Some(file) = cached.primary_video_file() {
                let stream_url = engine.issue_direct_stream_url(&cached.info_hash, file.id, now_ms);
                let badge = if cached.is_complete() {
                    "[RD+] SexDebrid Cached"
                } else {
                    "[RD] SexDebrid Streaming"
                };
                append_stremio_stream(
                    &mut streams_json,
                    &mut count,
                    badge,
                    &format!("{} • {}", file.filename(), format_size(file.bytes)),
                    &stream_url,
                );
            }
        }
    }

    streams_json.push(']');
    HttpResponse::json(200, format!("{{\"streams\":{}}}", streams_json))
}

fn append_stremio_stream(
    out: &mut String,
    count: &mut usize,
    name: &str,
    title: &str,
    url: &str,
) {
    if *count > 0 {
        out.push(',');
    }
    *count += 1;
    let _ = write!(
        out,
        "{{\"name\":\"{}\",\"title\":\"{}\",\"url\":\"{}\",\"behaviorHints\":{{\"notWebReady\":false}}}}",
        json_escape(name),
        json_escape(title),
        json_escape(url)
    );
}

/// Wraps an upstream Stremio addon's `{"streams":[...]}` JSON payload by converting
/// any `infoHash` or `magnet:?` stream entries into instant local HTTP `Range` stream
/// URLs served by `sex-debrid` for Brootlite.
pub fn wrap_upstream_stremio_streams(
    engine: &mut DebridEngine,
    upstream_json: &str,
    now_ms: u64,
) -> String {
    let mut out = String::from("{\"streams\":[");
    let mut count = 0usize;

    let mut rest = upstream_json;
    while let Some(start) = rest.find('{') {
        rest = &rest[start + 1..];
        let Some(end) = rest.find('}') else {
            break;
        };
        let obj = &rest[..end];
        rest = &rest[end + 1..];

        let info_hash = extract_json_str(obj, "infoHash");
        let existing_url = extract_json_str(obj, "url");
        let name = extract_json_str(obj, "name").unwrap_or_else(|| String::from("SexDebrid"));
        let title = extract_json_str(obj, "title")
            .or_else(|| extract_json_str(obj, "description"))
            .unwrap_or_default();

        if let Some(hash) = info_hash {
            if hash.len() == 40 {
                let lower = hash.to_ascii_lowercase();
                let is_cached = engine
                    .cache
                    .get(&lower)
                    .map(|c| c.completed_pieces() > 0)
                    .unwrap_or(false);
                let url = if let Some(cached) = engine.cache.get(&lower).cloned() {
                    let fid = cached.primary_video_file().map(|f| f.id).unwrap_or(1);
                    engine.issue_direct_stream_url(&lower, fid, now_ms)
                } else {
                    let magnet = format!("magnet:?xt=urn:btih:{}", lower);
                    if let Ok(tid) = engine.add_magnet(&magnet, now_ms) {
                        let _ = engine.select_files(&tid, "all", now_ms);
                        engine
                            .create_stream_link_for_torrent(&tid, 1, now_ms)
                            .map(|d| d.download_url)
                            .unwrap_or_default()
                    } else {
                        String::new()
                    }
                };
                if !url.is_empty() {
                    let prefix = if is_cached { "[RD+] " } else { "[RD] " };
                    append_stremio_stream(
                        &mut out,
                        &mut count,
                        &format!("{}{}", prefix, name),
                        &title,
                        &url,
                    );
                }
            }
        } else if let Some(url) = existing_url {
            if url.starts_with("http://") || url.starts_with("https://") {
                append_stremio_stream(&mut out, &mut count, &name, &title, &url);
            }
        }
    }

    out.push_str("]}");
    out
}

fn format_size(bytes: u64) -> String {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;
    if bytes >= GIB {
        format!("{}.{} GiB", bytes / GIB, ((bytes % GIB) * 10) / GIB)
    } else if bytes >= MIB {
        format!("{} MiB", bytes / MIB)
    } else {
        format!("{} B", bytes)
    }
}
