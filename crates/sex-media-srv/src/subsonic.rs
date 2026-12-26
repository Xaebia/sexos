// SPDX-License-Identifier: GPL-3.0-only
//! OpenSubsonic REST API (`subsonic`) — Navidrome + Koito Replacement.
//!
//! Handles:
//! - `/rest/ping` (and `.view`)
//! - `/rest/getLicense`
//! - `/rest/getArtists`
//! - `/rest/getAlbumList2`
//! - `/rest/getAlbum`
//! - `/rest/search3`
//! - `/rest/scrobble` (records Koito-compatible scrobble history & increments play count)
//! - `/rest/star` & `/rest/unstar`
//! - `/rest/stream` (zero-copy direct-stream or bitrate transcode descriptor)

use crate::catalog::{Catalog, CatalogItem, ItemId, KindTag, MediaKind, UserId};
use crate::http::{HttpRequest, HttpResponse, StreamDescriptor};
use crate::json::JsonBuf;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

pub const SUBSONIC_API_VERSION: &str = "1.16.1";

/// Build a compliant OpenSubsonic JSON `"subsonic-response"` envelope.
fn ok_envelope<F: FnOnce(&mut JsonBuf)>(body_fn: F) -> HttpResponse {
    let mut j = JsonBuf::with_capacity(256);
    j.begin_object();
    j.field_object("subsonic-response", |j| {
        j.field_str("status", "ok");
        j.field_str("version", SUBSONIC_API_VERSION);
        j.field_str("type", "sex-media-srv");
        j.field_str("serverVersion", "0.1.0");
        j.field_bool("openSubsonic", true);
        body_fn(j);
    });
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn err_envelope(code: u32, message: &str) -> HttpResponse {
    let mut j = JsonBuf::with_capacity(192);
    j.begin_object();
    j.field_object("subsonic-response", |j| {
        j.field_str("status", "failed");
        j.field_str("version", SUBSONIC_API_VERSION);
        j.field_str("type", "sex-media-srv");
        j.field_str("serverVersion", "0.1.0");
        j.field_bool("openSubsonic", true);
        j.field_object("error", |j| {
            j.field_u64("code", code as u64);
            j.field_str("message", message);
        });
    });
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn auth_err_envelope(message: &str) -> HttpResponse {
    let mut j = JsonBuf::with_capacity(192);
    j.begin_object();
    j.field_object("subsonic-response", |j| {
        j.field_str("status", "failed");
        j.field_str("version", SUBSONIC_API_VERSION);
        j.field_str("type", "sex-media-srv");
        j.field_str("serverVersion", "0.1.0");
        j.field_bool("openSubsonic", true);
        j.field_object("error", |j| {
            j.field_u64("code", 40);
            j.field_str("message", message);
        });
    });
    j.end_object();
    HttpResponse::json(401, j.into_string())
}

/// Dispatch an HTTP request to the OpenSubsonic `/rest/*` router.
/// Returns `None` if the path does not begin with `/rest/`.
pub fn handle_request(catalog: &mut Catalog, req: &HttpRequest) -> Option<HttpResponse> {
    let rest = req.path.strip_prefix("/rest/")?;
    let endpoint = rest.strip_suffix(".view").unwrap_or(rest);
    if !matches!(
        endpoint,
        "ping"
            | "getLicense"
            | "getArtists"
            | "getAlbumList2"
            | "getAlbum"
            | "search3"
            | "scrobble"
            | "star"
            | "unstar"
            | "stream"
    ) {
        return None;
    }

    let Some(uid) = resolve_user(catalog, req) else {
        return Some(auth_err_envelope("Authentication required"));
    };

    let resp = match endpoint {
        "ping" => ok_envelope(|_| {}),
        "getLicense" => handle_get_license(),
        "getArtists" => handle_get_artists(catalog),
        "getAlbumList2" => handle_get_album_list2(catalog, req),
        "getAlbum" => handle_get_album(catalog, req),
        "search3" => handle_search3(catalog, req),
        "scrobble" => handle_scrobble(catalog, uid, req),
        "star" => handle_star(catalog, uid, req, true),
        "unstar" => handle_star(catalog, uid, req, false),
        "stream" => handle_stream(catalog, req),
        _ => return None,
    };
    Some(resp)
}

fn resolve_user(catalog: &Catalog, req: &HttpRequest) -> Option<UserId> {
    let tok = req.auth_token()?;
    catalog.user_by_token(&tok)
}

fn handle_get_license() -> HttpResponse {
    ok_envelope(|j| {
        j.field_object("license", |j| {
            j.field_bool("valid", true);
            j.field_str("email", "admin@sexos.local");
            j.field_str("licenseExpires", "2099-12-31T23:59:59Z");
        });
    })
}

fn handle_get_artists(catalog: &Catalog) -> HttpResponse {
    let mut grouped: BTreeMap<char, Vec<(&CatalogItem, usize)>> = BTreeMap::new();
    for artist in catalog.items_by_kind(KindTag::Artist) {
        let bucket = artist
            .title
            .chars()
            .next()
            .map(|c| {
                let up = c.to_ascii_uppercase();
                if up.is_ascii_alphabetic() { up } else { '#' }
            })
            .unwrap_or('#');
        let album_count = catalog.artist_albums(artist.id).len();
        grouped.entry(bucket).or_default().push((artist, album_count));
    }

    ok_envelope(|j| {
        j.field_object("artists", |j| {
            j.field_str("ignoredArticles", "The El La Los Las Le Les");
            j.field_array("index", |j| {
                for (letter, mut list) in grouped {
                    list.sort_by(|a, b| a.0.title.cmp(&b.0.title));
                    let mut letter_str = String::new();
                    letter_str.push(letter);
                    j.elem_object(|j| {
                        j.field_str("name", &letter_str);
                        j.field_array("artist", |j| {
                            for (art, count) in list {
                                write_artist_obj(j, art, count);
                            }
                        });
                    });
                }
            });
        });
    })
}

fn write_artist_obj(j: &mut JsonBuf, artist: &CatalogItem, album_count: usize) {
    j.elem_object(|j| {
        j.field_str("id", &artist.id.to_id_string());
        j.field_str("name", &artist.title);
        j.field_u64("albumCount", album_count as u64);
        if let MediaKind::Artist(a) = &artist.kind {
            if a.starred {
                j.field_str("starred", "2026-01-01T00:00:00Z");
            }
        }
    });
}

fn handle_get_album_list2(catalog: &Catalog, req: &HttpRequest) -> HttpResponse {
    let list_type = req
        .query_param("type")
        .unwrap_or_else(|| String::from("alphabeticalByName"));
    let size = req.query_u64("size").unwrap_or(10).min(500) as usize;
    let offset = req.query_u64("offset").unwrap_or(0) as usize;

    let mut albums: Vec<(&CatalogItem, u64)> = catalog
        .items_by_kind(KindTag::Album)
        .filter_map(|it| {
            let MediaKind::Album(a) = &it.kind else {
                return None;
            };
            if list_type.eq_ignore_ascii_case("starred") && !a.starred {
                return None;
            }
            if list_type.eq_ignore_ascii_case("byGenre") {
                if let Some(g) = req.query_param("genre") {
                    if !a.genre.eq_ignore_ascii_case(&g) {
                        return None;
                    }
                }
            }
            let plays: u64 = catalog
                .album_tracks(it.id)
                .iter()
                .map(|t| match &t.kind {
                    MediaKind::Track(tr) => tr.play_count,
                    _ => 0,
                })
                .sum();
            Some((it, plays))
        })
        .collect();

    match list_type.to_ascii_lowercase().as_str() {
        "newest" => albums.sort_by(|a, b| {
            let ca = match &a.0.kind { MediaKind::Album(x) => x.created_epoch, _ => 0 };
            let cb = match &b.0.kind { MediaKind::Album(x) => x.created_epoch, _ => 0 };
            cb.cmp(&ca)
        }),
        "frequent" => albums.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.title.cmp(&b.0.title))),
        "alphabeticalbyartist" => albums.sort_by(|a, b| {
            let aa = match &a.0.kind { MediaKind::Album(x) => x.artist_name.as_str(), _ => "" };
            let ab = match &b.0.kind { MediaKind::Album(x) => x.artist_name.as_str(), _ => "" };
            aa.cmp(ab).then_with(|| a.0.title.cmp(&b.0.title))
        }),
        _ => albums.sort_by(|a, b| a.0.title.cmp(&b.0.title)),
    }

    let page = albums.into_iter().skip(offset).take(size);

    ok_envelope(|j| {
        j.field_object("albumList2", |j| {
            j.field_array("album", |j| {
                for (alb, plays) in page {
                    write_album_summary(j, catalog, alb, plays);
                }
            });
        });
    })
}

fn write_album_summary(j: &mut JsonBuf, catalog: &Catalog, album: &CatalogItem, play_count: u64) {
    let tracks = catalog.album_tracks(album.id);
    let duration: u64 = tracks
        .iter()
        .map(|t| match &t.kind {
            MediaKind::Track(tr) => tr.duration_secs as u64,
            _ => 0,
        })
        .sum();
    let MediaKind::Album(a) = &album.kind else {
        return;
    };
    j.elem_object(|j| {
        j.field_str("id", &album.id.to_id_string());
        j.field_str("name", &album.title);
        j.field_str("artist", &a.artist_name);
        j.field_str("artistId", &a.artist_id.to_id_string());
        j.field_u64("songCount", tracks.len() as u64);
        j.field_u64("duration", duration);
        j.field_u64("playCount", play_count);
        if a.year > 0 {
            j.field_u64("year", a.year as u64);
        }
        if !a.genre.is_empty() {
            j.field_str("genre", &a.genre);
        }
        if a.starred {
            j.field_str("starred", "2026-01-01T00:00:00Z");
        }
    });
}

fn handle_get_album(catalog: &Catalog, req: &HttpRequest) -> HttpResponse {
    let Some(id) = req.query_param("id").and_then(|s| ItemId::parse(&s)) else {
        return err_envelope(10, "Required parameter 'id' is missing");
    };
    let Some(album) = catalog.get(id) else {
        return err_envelope(70, "Album not found");
    };
    let MediaKind::Album(a) = &album.kind else {
        return err_envelope(70, "Item is not an album");
    };
    let tracks = catalog.album_tracks(id);
    let duration: u64 = tracks
        .iter()
        .map(|t| match &t.kind {
            MediaKind::Track(tr) => tr.duration_secs as u64,
            _ => 0,
        })
        .sum();

    ok_envelope(|j| {
        j.field_object("album", |j| {
            j.field_str("id", &album.id.to_id_string());
            j.field_str("name", &album.title);
            j.field_str("artist", &a.artist_name);
            j.field_str("artistId", &a.artist_id.to_id_string());
            j.field_u64("songCount", tracks.len() as u64);
            j.field_u64("duration", duration);
            if a.year > 0 {
                j.field_u64("year", a.year as u64);
            }
            if !a.genre.is_empty() {
                j.field_str("genre", &a.genre);
            }
            j.field_array("song", |j| {
                for t in &tracks {
                    write_song_obj(j, t);
                }
            });
        });
    })
}

fn write_song_obj(j: &mut JsonBuf, item: &CatalogItem) {
    let MediaKind::Track(t) = &item.kind else {
        return;
    };
    j.elem_object(|j| {
        j.field_str("id", &item.id.to_id_string());
        j.field_str("parent", &t.album_id.to_id_string());
        j.field_str("title", &item.title);
        j.field_str("album", &t.album_title);
        j.field_str("albumId", &t.album_id.to_id_string());
        j.field_str("artist", &t.artist_name);
        j.field_str("artistId", &t.artist_id.to_id_string());
        j.field_u64("track", t.track_number as u64);
        j.field_u64("discNumber", t.disc_number as u64);
        if t.year > 0 {
            j.field_u64("year", t.year as u64);
        }
        if !t.genre.is_empty() {
            j.field_str("genre", &t.genre);
        }
        j.field_u64("size", t.file.size_bytes);
        j.field_str("contentType", t.file.mime);
        j.field_str("suffix", &t.codec);
        j.field_u64("duration", t.duration_secs as u64);
        j.field_u64("bitRate", t.bitrate_kbps as u64);
        j.field_u64("samplingRate", t.sample_rate_hz as u64);
        j.field_u64("playCount", t.play_count);
        j.field_str("type", "music");
        if t.starred {
            j.field_str("starred", "2026-01-01T00:00:00Z");
        }
    });
}

fn handle_search3(catalog: &Catalog, req: &HttpRequest) -> HttpResponse {
    let query = req.query_param("query").unwrap_or_default();
    let artist_count = req.query_u64("artistCount").unwrap_or(20).min(100) as usize;
    let album_count = req.query_u64("albumCount").unwrap_or(20).min(100) as usize;
    let song_count = req.query_u64("songCount").unwrap_or(20).min(100) as usize;

    let artists = catalog.search(&query, Some(KindTag::Artist), artist_count);
    let albums = catalog.search(&query, Some(KindTag::Album), album_count);
    let songs = catalog.search(&query, Some(KindTag::Track), song_count);

    ok_envelope(|j| {
        j.field_object("searchResult3", |j| {
            j.field_array("artist", |j| {
                for a in artists {
                    let count = catalog.artist_albums(a.id).len();
                    write_artist_obj(j, a, count);
                }
            });
            j.field_array("album", |j| {
                for alb in albums {
                    write_album_summary(j, catalog, alb, 0);
                }
            });
            j.field_array("song", |j| {
                for s in songs {
                    write_song_obj(j, s);
                }
            });
        });
    })
}

fn handle_scrobble(catalog: &mut Catalog, uid: UserId, req: &HttpRequest) -> HttpResponse {
    let Some(id) = req.query_param("id").and_then(|s| ItemId::parse(&s)) else {
        return err_envelope(10, "Required parameter 'id' is missing");
    };
    let submission = req.query_bool("submission").unwrap_or(true);
    let time_epoch = req
        .query_u64("time")
        .map(|ms| if ms > 10_000_000_000 { ms / 1000 } else { ms })
        .unwrap_or(req.now_epoch);

    if catalog.record_scrobble(uid, id, time_epoch, submission).is_none() {
        return err_envelope(70, "Track not found");
    }
    ok_envelope(|_| {})
}

fn handle_star(catalog: &mut Catalog, uid: UserId, req: &HttpRequest, starred: bool) -> HttpResponse {
    let id = req
        .query_param("id")
        .or_else(|| req.query_param("albumId"))
        .or_else(|| req.query_param("artistId"))
        .and_then(|s| ItemId::parse(&s));
    let Some(id) = id else {
        return err_envelope(10, "Required parameter 'id', 'albumId', or 'artistId' is missing");
    };
    if !catalog.set_starred(uid, id, starred) {
        return err_envelope(70, "Item not found");
    }
    ok_envelope(|_| {})
}

fn handle_stream(catalog: &Catalog, req: &HttpRequest) -> HttpResponse {
    let Some(id) = req.query_param("id").and_then(|s| ItemId::parse(&s)) else {
        return err_envelope(10, "Required parameter 'id' is missing");
    };
    let Some(item) = catalog.get(id) else {
        return err_envelope(70, "Track not found");
    };
    let MediaKind::Track(t) = &item.kind else {
        return err_envelope(70, "Item is not a streamable track");
    };

    let max_br = req.query_u32("maxBitRate").unwrap_or(0);
    let req_fmt = req.query_param("format").map(|s| s.to_ascii_lowercase());
    let needs_fmt = req_fmt
        .as_deref()
        .is_some_and(|f| f != "raw" && !f.eq_ignore_ascii_case(&t.codec));
    let needs_br = max_br > 0 && max_br < t.bitrate_kbps;

    if !needs_fmt && !needs_br {
        // Zero-copy direct stream via sexfiles DMA lend!
        return HttpResponse::stream(t.file.mime, StreamDescriptor::DirectFile(t.file.clone()));
    }

    let target_format = req_fmt
        .filter(|f| f != "raw")
        .unwrap_or_else(|| String::from("opus"));
    let target_bitrate_kbps = if max_br > 0 {
        max_br.min(t.bitrate_kbps)
    } else {
        192
    };
    let mime = match target_format.as_str() {
        "mp3" => "audio/mpeg",
        "aac" | "m4a" => "audio/mp4",
        "flac" => "audio/flac",
        _ => "audio/ogg",
    };

    HttpResponse::stream(
        mime,
        StreamDescriptor::AudioTranscode {
            source: t.file.clone(),
            target_format,
            target_bitrate_kbps,
        },
    )
}
