// SPDX-License-Identifier: GPL-3.0-only
//! 100% Real-Debrid v1.0 REST API router compatible with RoxxyHub, Torrentio,
//! Comet, MediaFusion, and Stremio addons.
//!
//! Endpoints:
//! - `GET /rest/1.0/user`
//! - `GET /rest/1.0/torrents`
//! - `GET /rest/1.0/torrents/info/{id}`
//! - `GET /rest/1.0/torrents/instantAvailability/{hash1}/{hash2}...`
//! - `POST /rest/1.0/torrents/addMagnet`
//! - `PUT /rest/1.0/torrents/addTorrent`
//! - `POST /rest/1.0/torrents/selectFiles/{id}`
//! - `DELETE /rest/1.0/torrents/delete/{id}`
//! - `POST /rest/1.0/unrestrict/link`
//! - `GET /rest/1.0/downloads`

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write;

use crate::guard::MultipassToken;
use crate::http::{json_escape, HttpMethod, HttpRequest, HttpResponse};
use crate::{DebridEngine, DownloadRecord, TorrentRecord};

pub fn handle(engine: &mut DebridEngine, req: &HttpRequest, now_ms: u64) -> HttpResponse {
    let user = match engine.auth.authenticate_request(req, now_ms) {
        Ok(u) => u.clone(),
        Err(e) => return HttpResponse::rd_error(e.http_status(), &e.message(), 8),
    };

    let sub = req
        .path
        .strip_prefix("/rest/1.0")
        .unwrap_or(req.path.as_str());

    match (&req.method, sub) {
        (HttpMethod::Get, "/user") => handle_user(&user),
        (HttpMethod::Get, "/torrents") => handle_torrents_list(engine),
        (HttpMethod::Get, p) if p.starts_with("/torrents/info/") => {
            let id = &p["/torrents/info/".len()..];
            handle_torrent_info(engine, id)
        }
        (HttpMethod::Get, p) if p.starts_with("/torrents/instantAvailability/") => {
            let hashes_path = &p["/torrents/instantAvailability/".len()..];
            handle_instant_availability(engine, hashes_path, now_ms)
        }
        (HttpMethod::Post, "/torrents/addMagnet") => handle_add_magnet(engine, req, now_ms),
        (HttpMethod::Put, "/torrents/addTorrent") => handle_add_torrent(engine, req, now_ms),
        (HttpMethod::Post, p) if p.starts_with("/torrents/selectFiles/") => {
            let id = &p["/torrents/selectFiles/".len()..];
            handle_select_files(engine, id, req, now_ms)
        }
        (HttpMethod::Delete, p) if p.starts_with("/torrents/delete/") => {
            let id = &p["/torrents/delete/".len()..];
            handle_delete_torrent(engine, id)
        }
        (HttpMethod::Post, "/unrestrict/link") => handle_unrestrict_link(engine, req, now_ms),
        (HttpMethod::Get, "/downloads") => handle_downloads_list(engine),
        _ => HttpResponse::rd_error(404, "unknown_resource", 4),
    }
}

fn handle_user(user: &MultipassToken) -> HttpResponse {
    let json = format!(
        "{{\"id\":{},\"username\":\"{}\",\"email\":\"{}\",\"points\":{},\"locale\":\"{}\",\"avatar\":\"\",\"type\":\"premium\",\"premium\":315360000,\"expiration\":\"2099-12-31T23:59:59.000Z\"}}",
        user.user_id,
        json_escape(&user.username),
        json_escape(&user.email),
        user.points,
        json_escape(&user.locale),
    );
    HttpResponse::json(200, json)
}

fn handle_torrents_list(engine: &DebridEngine) -> HttpResponse {
    let mut out = String::from("[");
    for (idx, t) in engine.torrents.values().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&format_torrent_summary(engine, t));
    }
    out.push(']');
    HttpResponse::json(200, out)
}

fn handle_torrent_info(engine: &DebridEngine, id: &str) -> HttpResponse {
    let Some(t) = engine.torrents.get(id) else {
        return HttpResponse::rd_error(404, "unknown_resource", 7);
    };
    HttpResponse::json(200, format_torrent_info(engine, t))
}

fn handle_instant_availability(
    engine: &mut DebridEngine,
    hashes_path: &str,
    now_ms: u64,
) -> HttpResponse {
    let mut out = String::from("{");
    let mut first_hash = true;
    for raw_hash in hashes_path.split('/').filter(|h| !h.is_empty()) {
        let hash = raw_hash.to_ascii_lowercase();
        if !first_hash {
            out.push(',');
        }
        first_hash = false;

        let _ = write!(out, "\"{}\":", json_escape(&hash));
        let cached_files: Option<Vec<(u32, String, u64)>> = {
            if let Some(files) = engine.cache.instant_files(&hash) {
                Some(
                    files
                        .into_iter()
                        .map(|f| (f.id, f.filename().to_string(), f.bytes))
                        .collect(),
                )
            } else {
                // Also check active swarms with known file layouts.
                engine
                    .torrents
                    .values()
                    .find(|t| t.info_hash == hash && !t.files.is_empty())
                    .map(|t| {
                        t.files
                            .iter()
                            .map(|f| (f.id, f.filename().to_string(), f.bytes))
                            .collect()
                    })
            }
        };

        if let Some(files) = cached_files {
            engine.cache.touch(&hash, now_ms);
            out.push_str("{\"rd\":[{");
            for (i, (fid, fname, fsize)) in files.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(
                    out,
                    "\"{}\":{{\"filename\":\"{}\",\"filesize\":{}}}",
                    fid,
                    json_escape(fname),
                    fsize
                );
            }
            out.push_str("}]}");
        } else {
            out.push_str("{}");
        }
    }
    out.push('}');
    HttpResponse::json(200, out)
}

fn handle_add_magnet(engine: &mut DebridEngine, req: &HttpRequest, now_ms: u64) -> HttpResponse {
    let Some(magnet_uri) = req.form_param("magnet") else {
        return HttpResponse::rd_error(400, "missing_magnet", 1);
    };
    match engine.add_magnet(&magnet_uri, now_ms) {
        Ok(id) => {
            let uri = format!(
                "{}/rest/1.0/torrents/info/{}",
                engine.config.public_url.trim_end_matches('/'),
                id
            );
            let json = format!(
                "{{\"id\":\"{}\",\"uri\":\"{}\"}}",
                json_escape(&id),
                json_escape(&uri)
            );
            HttpResponse::json(201, json)
        }
        Err(e) => HttpResponse::rd_error(e.status, &e.message, e.code),
    }
}

fn handle_add_torrent(engine: &mut DebridEngine, req: &HttpRequest, now_ms: u64) -> HttpResponse {
    if req.body.is_empty() {
        return HttpResponse::rd_error(400, "empty_torrent_file", 1);
    }
    match engine.add_torrent_bytes(&req.body, now_ms) {
        Ok(id) => {
            let uri = format!(
                "{}/rest/1.0/torrents/info/{}",
                engine.config.public_url.trim_end_matches('/'),
                id
            );
            let json = format!(
                "{{\"id\":\"{}\",\"uri\":\"{}\"}}",
                json_escape(&id),
                json_escape(&uri)
            );
            HttpResponse::json(201, json)
        }
        Err(e) => HttpResponse::rd_error(e.status, &e.message, e.code),
    }
}

fn handle_select_files(
    engine: &mut DebridEngine,
    id: &str,
    req: &HttpRequest,
    now_ms: u64,
) -> HttpResponse {
    let files_spec = req
        .form_param("files")
        .unwrap_or_else(|| String::from("all"));
    match engine.select_files(id, &files_spec, now_ms) {
        Ok(()) => HttpResponse::empty(204),
        Err(e) => HttpResponse::rd_error(e.status, &e.message, e.code),
    }
}

fn handle_delete_torrent(engine: &mut DebridEngine, id: &str) -> HttpResponse {
    if engine.delete_torrent(id) {
        HttpResponse::empty(204)
    } else {
        HttpResponse::rd_error(404, "unknown_resource", 7)
    }
}

fn handle_unrestrict_link(
    engine: &mut DebridEngine,
    req: &HttpRequest,
    now_ms: u64,
) -> HttpResponse {
    let Some(link) = req.form_param("link") else {
        return HttpResponse::rd_error(400, "missing_link", 1);
    };
    match engine.unrestrict_link(&link, now_ms) {
        Ok(dl) => HttpResponse::json(200, format_download_record(&dl)),
        Err(e) => HttpResponse::rd_error(e.status, &e.message, e.code),
    }
}

fn handle_downloads_list(engine: &DebridEngine) -> HttpResponse {
    let mut out = String::from("[");
    for (idx, dl) in engine.downloads.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&format_download_record(dl));
    }
    out.push(']');
    HttpResponse::json(200, out)
}

fn format_torrent_summary(engine: &DebridEngine, t: &TorrentRecord) -> String {
    let progress = engine.torrent_progress(t);
    let status = engine.torrent_status(t);
    let mut links_json = String::from("[");
    for (i, l) in t.links.iter().enumerate() {
        if i > 0 {
            links_json.push(',');
        }
        let _ = write!(links_json, "\"{}\"", json_escape(l));
    }
    links_json.push(']');

    format!(
        "{{\"id\":\"{}\",\"filename\":\"{}\",\"hash\":\"{}\",\"bytes\":{},\"host\":\"sex-debrid\",\"split\":2000,\"progress\":{},\"status\":\"{}\",\"added\":\"{}\",\"links\":{}}}",
        json_escape(&t.id),
        json_escape(&t.filename),
        json_escape(&t.info_hash),
        t.total_bytes,
        progress,
        status,
        json_escape(&t.added_iso),
        links_json,
    )
}

fn format_torrent_info(engine: &DebridEngine, t: &TorrentRecord) -> String {
    let progress = engine.torrent_progress(t);
    let status = engine.torrent_status(t);
    let mut files_json = String::from("[");
    for (i, f) in t.files.iter().enumerate() {
        if i > 0 {
            files_json.push(',');
        }
        let _ = write!(
            files_json,
            "{{\"id\":{},\"path\":\"{}\",\"bytes\":{},\"selected\":{}}}",
            f.id,
            json_escape(&f.path),
            f.bytes,
            if f.selected { 1 } else { 0 }
        );
    }
    files_json.push(']');

    let mut links_json = String::from("[");
    for (i, l) in t.links.iter().enumerate() {
        if i > 0 {
            links_json.push(',');
        }
        let _ = write!(links_json, "\"{}\"", json_escape(l));
    }
    links_json.push(']');

    format!(
        "{{\"id\":\"{}\",\"filename\":\"{}\",\"original_filename\":\"{}\",\"hash\":\"{}\",\"bytes\":{},\"original_bytes\":{},\"host\":\"sex-debrid\",\"split\":2000,\"progress\":{},\"status\":\"{}\",\"added\":\"{}\",\"files\":{},\"links\":{},\"ended\":\"{}\",\"speed\":{},\"seeders\":{}}}",
        json_escape(&t.id),
        json_escape(&t.filename),
        json_escape(&t.filename),
        json_escape(&t.info_hash),
        t.total_bytes,
        t.total_bytes,
        progress,
        status,
        json_escape(&t.added_iso),
        files_json,
        links_json,
        json_escape(&t.added_iso),
        t.speed_bps,
        t.seeders,
    )
}

fn format_download_record(dl: &DownloadRecord) -> String {
    format!(
        "{{\"id\":\"{}\",\"filename\":\"{}\",\"mimeType\":\"{}\",\"filesize\":{},\"link\":\"{}\",\"host\":\"sex-debrid\",\"host_icon\":\"\",\"chunks\":1,\"crc\":1,\"download\":\"{}\",\"streamable\":1,\"generated\":\"{}\"}}",
        json_escape(&dl.id),
        json_escape(&dl.filename),
        json_escape(&dl.mime_type),
        dl.filesize,
        json_escape(&dl.source_link),
        json_escape(&dl.download_url),
        json_escape(&dl.generated_iso),
    )
}
