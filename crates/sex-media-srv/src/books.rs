// SPDX-License-Identifier: GPL-3.0-only
//! OPDS 2.0 + Audiobookshelf API (`books`) — Kavita + Audiobookshelf Replacement.
//!
//! Handles:
//! - `GET /opds/v2/catalog` — OPDS 2.0 JSON feed (`application/opds+json`)
//! - `GET /opds/v2/search?query=...` — OPDS 2.0 filtered search feed
//! - `GET /opds/v2/download/{id}` — zero-copy book/audiobook file lend
//! - `GET /api/libraries` — Audiobookshelf libraries overview
//! - `GET /api/items/{id}` — Audiobookshelf item details (chapters, tracks, ebook metadata, user progress)
//! - `GET|PATCH /api/me/progress/{id}` — Audiobookshelf & e-book reading/listening progress sync

use crate::catalog::{Catalog, CatalogItem, ItemId, KindTag, MediaKind, UserId};
use crate::http::{HttpRequest, HttpResponse, Method, ServerConfig, StreamDescriptor};
use crate::json::{self, JsonBuf};
use alloc::format;
use alloc::vec::Vec;
use sex_ebook::layout::Position as EbookPosition;

/// Maximum accepted progress/duration value in seconds (~31.7 years).
/// Prevents float-to-u64 saturation and downstream millisecond/tick overflows.
const MAX_PROGRESS_SECS: f64 = 1_000_000_000.0;

/// Dispatch an HTTP request to the OPDS 2.0 or Audiobookshelf router.
/// Returns `None` if the path does not belong to `/opds/v2/*` or `/api/*`.
pub fn handle_request(
    catalog: &mut Catalog,
    cfg: &ServerConfig,
    req: &HttpRequest,
) -> Option<HttpResponse> {
    let path = req.path.trim_end_matches('/');

    // OPDS 2.0
    if path == "/opds/v2/catalog" && req.method == Method::Get {
        if resolve_user(catalog, req).is_none() {
            return Some(HttpResponse::unauthorized("authentication required"));
        }
        return Some(handle_opds_catalog(catalog, cfg, None));
    }
    if path == "/opds/v2/search" && req.method == Method::Get {
        if resolve_user(catalog, req).is_none() {
            return Some(HttpResponse::unauthorized("authentication required"));
        }
        let q = req.query_param("query").unwrap_or_default();
        return Some(handle_opds_catalog(catalog, cfg, Some(&q)));
    }
    if let Some(id_str) = path.strip_prefix("/opds/v2/download/") {
        if resolve_user(catalog, req).is_none() {
            return Some(HttpResponse::unauthorized("authentication required"));
        }
        let Some(item_id) = ItemId::parse(id_str) else {
            return Some(HttpResponse::bad_request("invalid book id"));
        };
        return Some(handle_opds_download(catalog, item_id));
    }

    // Audiobookshelf REST API
    if path == "/api/libraries" && req.method == Method::Get {
        if resolve_user(catalog, req).is_none() {
            return Some(HttpResponse::unauthorized("authentication required"));
        }
        return Some(handle_abs_libraries(catalog));
    }
    if let Some(id_str) = path.strip_prefix("/api/items/") {
        if !id_str.contains('/') && req.method == Method::Get {
            let Some(uid) = resolve_user(catalog, req) else {
                return Some(HttpResponse::unauthorized("authentication required"));
            };
            let Some(item_id) = ItemId::parse(id_str) else {
                return Some(HttpResponse::bad_request("invalid item id"));
            };
            return Some(handle_abs_item(catalog, uid, item_id));
        }
    }
    if let Some(id_str) = path.strip_prefix("/api/me/progress/") {
        if !id_str.contains('/') {
            let Some(uid) = resolve_user(catalog, req) else {
                return Some(HttpResponse::unauthorized("authentication required"));
            };
            let Some(item_id) = ItemId::parse(id_str) else {
                return Some(HttpResponse::bad_request("invalid item id"));
            };
            return match req.method {
                Method::Get => Some(handle_abs_get_progress(catalog, uid, item_id)),
                Method::Patch | Method::Post => Some(handle_abs_patch_progress(catalog, uid, item_id, req)),
                _ => Some(HttpResponse::bad_request("unsupported method")),
            };
        }
    }

    None
}

fn resolve_user(catalog: &Catalog, req: &HttpRequest) -> Option<UserId> {
    let tok = req.auth_token()?;
    catalog.user_by_token(&tok)
}

fn handle_opds_catalog(catalog: &Catalog, cfg: &ServerConfig, query: Option<&str>) -> HttpResponse {
    let items: Vec<&CatalogItem> = match query {
        Some(q) if !q.trim().is_empty() => catalog
            .search(q, None, 200)
            .into_iter()
            .filter(|it| matches!(it.kind.tag(), KindTag::Book | KindTag::Audiobook))
            .collect(),
        _ => catalog
            .all_items()
            .filter(|it| matches!(it.kind.tag(), KindTag::Book | KindTag::Audiobook))
            .collect(),
    };

    let feed_title = match query {
        Some(q) if !q.trim().is_empty() => format!("{} — Search: {}", cfg.server_name, q),
        _ => format!("{} — OPDS 2.0 Catalog", cfg.server_name),
    };
    let self_href = match query {
        Some(_) => "/opds/v2/search",
        None => "/opds/v2/catalog",
    };

    let mut j = JsonBuf::with_capacity(512);
    j.begin_object();
    j.field_object("metadata", |j| {
        j.field_str("title", &feed_title);
        j.field_u64("numberOfItems", items.len() as u64);
    });
    j.field_array("links", |j| {
        j.elem_object(|j| {
            j.field_str("rel", "self");
            j.field_str("href", self_href);
            j.field_str("type", "application/opds+json");
        });
        j.elem_object(|j| {
            j.field_str("rel", "search");
            j.field_str("href", "/opds/v2/search{?query}");
            j.field_str("type", "application/opds+json");
            j.field_bool("templated", true);
        });
    });
    j.field_array("publications", |j| {
        for item in &items {
            write_opds_publication(j, item);
        }
    });
    j.end_object();
    HttpResponse::text(200, "application/opds+json; charset=utf-8", j.into_string())
}

fn write_opds_publication(j: &mut JsonBuf, item: &CatalogItem) {
    match &item.kind {
        MediaKind::Book(b) => {
            j.elem_object(|j| {
                j.field_object("metadata", |j| {
                    j.field_str("@type", "http://schema.org/Book");
                    j.field_str("title", &item.title);
                    j.field_str("identifier", &b.identifier);
                    j.field_str("language", &b.language);
                    if !b.author.is_empty() {
                        j.field_object("author", |j| {
                            j.field_str("name", &b.author);
                        });
                    }
                    j.field_u64("numberOfPages", b.part_count as u64);
                });
                j.field_array("links", |j| {
                    j.elem_object(|j| {
                        j.field_str("rel", "http://opds-spec.org/acquisition");
                        j.field_str("href", &format!("/opds/v2/download/{}", item.id.0));
                        j.field_str("type", b.format.mime());
                    });
                });
            });
        }
        MediaKind::Audiobook(a) => {
            j.elem_object(|j| {
                j.field_object("metadata", |j| {
                    j.field_str("@type", "http://schema.org/Audiobook");
                    j.field_str("title", &item.title);
                    j.field_str("identifier", &format!("urn:sexos:audiobook:{}", item.id.0));
                    j.field_str("language", &a.language);
                    j.field_u64("duration", a.duration_secs);
                    if !a.author.is_empty() {
                        j.field_object("author", |j| {
                            j.field_str("name", &a.author);
                        });
                    }
                    if !a.narrator.is_empty() {
                        j.field_object("narrator", |j| {
                            j.field_str("name", &a.narrator);
                        });
                    }
                });
                j.field_array("links", |j| {
                    j.elem_object(|j| {
                        j.field_str("rel", "http://opds-spec.org/acquisition");
                        j.field_str("href", &format!("/opds/v2/download/{}", item.id.0));
                        j.field_str("type", a.file.mime);
                    });
                });
            });
        }
        _ => {}
    }
}

fn handle_opds_download(catalog: &Catalog, item_id: ItemId) -> HttpResponse {
    let Some(item) = catalog.get(item_id) else {
        return HttpResponse::not_found("publication not found");
    };
    if !matches!(item.kind.tag(), KindTag::Book | KindTag::Audiobook) {
        return HttpResponse::bad_request("item is not a downloadable publication");
    }
    let Some(file) = item.file_ref() else {
        return HttpResponse::bad_request("item has no downloadable file");
    };
    HttpResponse::stream(file.mime, StreamDescriptor::DirectFile(file.clone()))
}

fn handle_abs_libraries(catalog: &Catalog) -> HttpResponse {
    let book_count = catalog.items_by_kind(KindTag::Book).count() as u64;
    let ab_items: Vec<&CatalogItem> = catalog.items_by_kind(KindTag::Audiobook).collect();
    let ab_count = ab_items.len() as u64;
    let ab_duration: u64 = ab_items
        .iter()
        .map(|it| match &it.kind {
            MediaKind::Audiobook(a) => a.duration_secs,
            _ => 0,
        })
        .sum();

    let mut j = JsonBuf::with_capacity(384);
    j.begin_object();
    j.field_array("libraries", |j| {
        j.elem_object(|j| {
            j.field_str("id", "lib-audiobooks");
            j.field_str("name", "Audiobooks");
            j.field_str("mediaType", "book");
            j.field_u64("displayOrder", 1);
            j.field_object("stats", |j| {
                j.field_u64("totalItems", ab_count);
                j.field_u64("totalDuration", ab_duration);
            });
        });
        j.elem_object(|j| {
            j.field_str("id", "lib-ebooks");
            j.field_str("name", "Books & Comics");
            j.field_str("mediaType", "book");
            j.field_u64("displayOrder", 2);
            j.field_object("stats", |j| {
                j.field_u64("totalItems", book_count);
                j.field_u64("totalDuration", 0);
            });
        });
    });
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn handle_abs_item(catalog: &Catalog, uid: UserId, item_id: ItemId) -> HttpResponse {
    let Some(item) = catalog.get(item_id) else {
        return HttpResponse::not_found("library item not found");
    };
    let progress = catalog.playback_state(uid, item_id);

    let mut j = JsonBuf::with_capacity(512);
    j.begin_object();
    j.field_str("id", &item.id.to_id_string());
    match &item.kind {
        MediaKind::Audiobook(a) => {
            j.field_str("libraryId", "lib-audiobooks");
            j.field_str("mediaType", "book");
            j.field_object("media", |j| {
                j.field_object("metadata", |j| {
                    j.field_str("title", &item.title);
                    j.field_str("authorName", &a.author);
                    j.field_str("narratorName", &a.narrator);
                    if let Some(series) = &a.series {
                        j.field_str("seriesName", series);
                    }
                    j.field_str("language", &a.language);
                });
                j.field_u64("duration", a.duration_secs);
                j.field_u64("size", a.file.size_bytes);
                j.field_array("chapters", |j| {
                    for ch in &a.chapters {
                        j.elem_object(|j| {
                            j.field_u64("id", ch.id as u64);
                            j.field_u64("start", ch.start_secs);
                            j.field_u64("end", ch.end_secs);
                            j.field_str("title", &ch.title);
                        });
                    }
                });
            });
        }
        MediaKind::Book(b) => {
            j.field_str("libraryId", "lib-ebooks");
            j.field_str("mediaType", "book");
            j.field_object("media", |j| {
                j.field_object("metadata", |j| {
                    j.field_str("title", &item.title);
                    j.field_str("authorName", &b.author);
                    j.field_str("language", &b.language);
                });
                j.field_object("ebookFile", |j| {
                    j.field_str("ebookFormat", b.format.ext());
                    j.field_str("mimeType", b.format.mime());
                    j.field_u64("size", b.file.size_bytes);
                    j.field_u64("parts", b.part_count as u64);
                });
                j.field_array("chapters", |j| {
                    for (idx, toc) in b.toc.iter().enumerate() {
                        j.elem_object(|j| {
                            j.field_u64("id", idx as u64);
                            j.field_u64("chapterIndex", toc.chapter as u64);
                            j.field_str("title", &toc.label);
                        });
                    }
                });
            });
        }
        _ => return HttpResponse::bad_request("item is not a book or audiobook"),
    }

    if let Some(st) = progress {
        j.field_object("userMediaProgress", |j| {
            write_progress_fields(j, item_id, st);
        });
    }
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn handle_abs_get_progress(catalog: &Catalog, uid: UserId, item_id: ItemId) -> HttpResponse {
    if catalog.get(item_id).is_none() {
        return HttpResponse::not_found("item not found");
    }
    let Some(st) = catalog.playback_state(uid, item_id) else {
        return HttpResponse::not_found("no progress recorded");
    };
    let mut j = JsonBuf::new();
    j.begin_object();
    write_progress_fields(&mut j, item_id, st);
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn parse_validated_secs_ms(body: &str, key: &str) -> Result<u64, HttpResponse> {
    let Some(secs) = json::extract_f64(body, key) else {
        return Ok(0);
    };
    if !secs.is_finite() || secs < 0.0 || secs > MAX_PROGRESS_SECS {
        return Err(HttpResponse::bad_request("invalid progress timestamp or duration"));
    }
    Ok((secs * 1000.0) as u64)
}

fn handle_abs_patch_progress(
    catalog: &mut Catalog,
    uid: UserId,
    item_id: ItemId,
    req: &HttpRequest,
) -> HttpResponse {
    let body = req.body_str();
    let pos_ms = match parse_validated_secs_ms(body, "currentTime") {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let dur_ms = match parse_validated_secs_ms(body, "duration") {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let is_finished = json::extract_bool(body, "isFinished");

    if catalog
        .update_progress(uid, item_id, pos_ms, dur_ms, is_finished, req.now_epoch)
        .is_none()
    {
        return HttpResponse::not_found("item not found");
    }

    // Optional e-book chapter/offset position (synced with sex-ebook::layout::Position).
    if let Some(ch) = json::extract_u64(body, "ebookChapter") {
        let Ok(chapter) = usize::try_from(ch) else {
            return HttpResponse::bad_request("invalid ebookChapter");
        };
        let off_raw = json::extract_u64(body, "ebookOffset").unwrap_or(0);
        let Ok(offset) = usize::try_from(off_raw) else {
            return HttpResponse::bad_request("invalid ebookOffset");
        };
        catalog.update_ebook_position(
            uid,
            item_id,
            EbookPosition { chapter, offset },
            req.now_epoch,
        );
    }

    let Some(st) = catalog.playback_state(uid, item_id) else {
        return HttpResponse::not_found("item not found");
    };
    let mut j = JsonBuf::new();
    j.begin_object();
    write_progress_fields(&mut j, item_id, st);
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn write_progress_fields(j: &mut JsonBuf, item_id: ItemId, st: &crate::catalog::PlaybackState) {
    j.field_str("libraryItemId", &item_id.to_id_string());
    j.field_f64("currentTime", st.position_ms as f64 / 1000.0);
    j.field_f64("duration", st.duration_ms as f64 / 1000.0);
    j.field_f64("progress", st.progress_ratio());
    j.field_bool("isFinished", st.played);
    j.field_u64("lastUpdate", st.last_played_epoch);
    if let Some(pos) = st.ebook_pos {
        j.field_u64("ebookChapter", pos.chapter as u64);
        j.field_u64("ebookOffset", pos.offset as u64);
    }
}
