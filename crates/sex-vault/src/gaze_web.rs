// SPDX-License-Identifier: GPL-3.0-only
//! Gaze Web Photo & Video Cloud API (Immich Replacement) for SexOS `sex-vault`.
//!
//! Replaces the 2+ GiB `immich_server` + `immich_postgres` + `immich_redis` stack with
//! a lean `#![no_std]` content-addressed media asset index over `SEXFS2`:
//! - SHA-256 content deduplication and `/api/assets/check-bulk` smart mobile upload dedup.
//! - Rich EXIF metadata (timestamp, camera/lens, dimensions, orientation, GPS, duration).
//! - Thumbnail/preview/transcode variant references.
//! - Date-bucketed timeline (`/api/timeline/buckets`) powered by [`sex_calendar::Date`].
//! - Albums, favorites, archive/trash lifecycle, and people/tag/camera/GPS search.

use crate::util::{json_escape, sha256_hex};
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;
use sex_calendar::Date;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaKind {
    Photo,
    Video,
    LivePhoto,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VariantKind {
    Original,
    Thumbnail,
    Preview,
    Webp,
    Avif,
    HevcTranscode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageFormat {
    Webp,
    Avif,
    Jpeg,
}

impl ImageFormat {
    pub fn ext(&self) -> &'static str {
        match self {
            Self::Webp => "webp",
            Self::Avif => "avif",
            Self::Jpeg => "jpg",
        }
    }

    pub fn mime(&self) -> &'static str {
        match self {
            Self::Webp => "image/webp",
            Self::Avif => "image/avif",
            Self::Jpeg => "image/jpeg",
        }
    }
}

/// Deterministic thumbnail/preview cache descriptor for WebP/AVIF edge caching.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThumbnailCacheDescriptor {
    pub asset_id: u64,
    pub kind: VariantKind,
    pub format: ImageFormat,
    pub width: u32,
    pub height: u32,
    pub cache_key: String,
    pub etag: String,
}

/// CLIP image/text embedding vector stored for cosine-similarity smart search.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipEmbedding {
    pub asset_id: u64,
    pub model: String,
    pub vector: Vec<f32>,
}

/// Ranked smart search hit (higher `score` = closer cosine similarity in `[-1.0, 1.0]`).
#[derive(Clone, Debug, PartialEq)]
pub struct SmartSearchHit {
    pub asset_id: u64,
    pub score: f32,
}

/// Face cluster representing a grouped person across multiple photos.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceCluster {
    pub id: u64,
    pub name: Option<String>,
    pub thumbnail_asset_id: Option<u64>,
    pub centroid: Vec<f32>,
    pub asset_ids: Vec<u64>,
    pub hidden: bool,
}

/// Multipass share link attached to a Gaze photo album.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedAlbumLink {
    pub token: String,
    pub album_id: u64,
    pub created_by: String,
    pub allow_upload: bool,
    pub allow_download: bool,
    pub created_at_ms: u64,
    pub expires_at_ms: Option<u64>,
    pub revoked: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VariantRef {
    pub kind: VariantKind,
    pub storage_key: String,
    pub width: u32,
    pub height: u32,
    pub bytes: u64,
    pub content_type: String,
}

/// Extracted EXIF / media container metadata.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExifMetadata {
    /// Capture time in Unix milliseconds (UTC), if present in EXIF.
    pub taken_at_ms: Option<u64>,
    pub camera_make: String,
    pub camera_model: String,
    pub lens_model: String,
    /// Focal length in tenths of mm (e.g. `350` = 35.0 mm).
    pub focal_length_dmm: Option<u16>,
    /// F-number in hundredths (e.g. `180` = f/1.8).
    pub aperture_cf: Option<u16>,
    pub iso: Option<u32>,
    pub width: u32,
    pub height: u32,
    /// EXIF orientation tag (1..=8, default 1 = normal).
    pub orientation: u8,
    /// GPS latitude in 1e-7 degrees (e.g. `377749000` = 37.7749° N).
    pub gps_lat_e7: Option<i32>,
    /// GPS longitude in 1e-7 degrees.
    pub gps_lon_e7: Option<i32>,
    /// Video / LivePhoto duration in milliseconds.
    pub duration_ms: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssetRecord {
    pub id: u64,
    pub owner_id: String,
    pub device_asset_id: String,
    pub checksum_sha256: String,
    pub original_filename: String,
    pub mime_type: String,
    pub kind: MediaKind,
    pub bytes: u64,
    pub uploaded_at_ms: u64,
    pub exif: ExifMetadata,
    pub variants: Vec<VariantRef>,
    pub favorite: bool,
    pub archived: bool,
    pub trashed: bool,
    pub people: Vec<String>,
    pub tags: Vec<String>,
}

impl AssetRecord {
    /// Effective timeline timestamp: EXIF capture time if present, else upload time.
    pub fn timeline_ms(&self) -> u64 {
        self.exif.taken_at_ms.unwrap_or(self.uploaded_at_ms)
    }

    /// Lookup a derived variant (e.g. Thumbnail or Preview).
    pub fn variant(&self, kind: VariantKind) -> Option<&VariantRef> {
        self.variants.iter().find(|v| v.kind == kind)
    }
}

/// Request payload for inserting a new photo/video into the index.
#[derive(Clone, Debug)]
pub struct IngestAssetRequest {
    pub owner_id: String,
    pub device_asset_id: String,
    pub original_filename: String,
    pub mime_type: String,
    pub kind: MediaKind,
    pub storage_key: String,
    pub bytes: u64,
    /// Pre-computed SHA-256 hex digest, or `None` to hash `raw_payload`.
    pub checksum_sha256: Option<String>,
    pub uploaded_at_ms: u64,
    pub exif: ExifMetadata,
    pub people: Vec<String>,
    pub tags: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IngestOutcome {
    Created(u64),
    Duplicate(u64),
}

// ---------------------------------------------------------------------------
// Smart Upload Dedup (`/api/assets/check-bulk`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BulkCheckItem {
    pub id: String,
    pub checksum_sha256: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BulkAction {
    Accept,
    RejectDuplicate,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BulkCheckResult {
    pub id: String,
    pub action: BulkAction,
    pub asset_id: Option<u64>,
}

// ---------------------------------------------------------------------------
// Date-Bucketed Timeline (`/api/timeline/buckets`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BucketGranularity {
    Month,
    Day,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TimelineBucket {
    /// ISO date bucket key (`YYYY-MM-01` for Month, `YYYY-MM-DD` for Day).
    pub time_bucket: String,
    pub count: usize,
    pub asset_ids: Vec<u64>,
}

// ---------------------------------------------------------------------------
// Albums & Search
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Album {
    pub id: u64,
    pub name: String,
    pub description: String,
    pub owner_id: String,
    pub cover_asset_id: Option<u64>,
    pub asset_ids: Vec<u64>,
    pub created_at_ms: u64,
    pub shared: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SearchQuery {
    pub owner_id: Option<String>,
    pub text: Option<String>,
    pub person: Option<String>,
    pub tag: Option<String>,
    pub camera: Option<String>,
    pub favorites_only: bool,
    pub include_archived: bool,
    pub kind: Option<MediaKind>,
    pub date_from_ms: Option<u64>,
    pub date_to_ms: Option<u64>,
    pub has_gps: bool,
}

// ---------------------------------------------------------------------------
// GazeWebIndex Engine
// ---------------------------------------------------------------------------

#[derive(Default)]
pub struct GazeWebIndex {
    assets: BTreeMap<u64, AssetRecord>,
    /// `checksum_sha256` -> `asset_id` for O(log N) content-addressed dedup.
    by_checksum: BTreeMap<String, u64>,
    albums: BTreeMap<u64, Album>,
    /// CLIP visual embeddings keyed by `asset_id`.
    embeddings: BTreeMap<u64, ClipEmbedding>,
    /// Face recognition clusters (`person_id` -> `FaceCluster`).
    face_clusters: BTreeMap<u64, FaceCluster>,
    /// Multipass shared album links (`token` -> `SharedAlbumLink`).
    shared_albums: BTreeMap<String, SharedAlbumLink>,
    next_asset_id: u64,
    next_album_id: u64,
    next_person_id: u64,
    next_share_seq: u64,
}

impl GazeWebIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn asset_count(&self) -> usize {
        self.assets.len()
    }

    pub fn album_count(&self) -> usize {
        self.albums.len()
    }

    pub fn total_bytes(&self) -> u64 {
        self.assets.values().map(|a| a.bytes).sum()
    }

    pub fn get_asset(&self, id: u64) -> Option<&AssetRecord> {
        self.assets.get(&id)
    }

    /// Ingest a photo or video, deduplicating automatically by SHA-256 content hash.
    pub fn ingest_asset(
        &mut self,
        req: IngestAssetRequest,
        raw_payload: Option<&[u8]>,
    ) -> IngestOutcome {
        let checksum = match req.checksum_sha256 {
            Some(c) if !c.is_empty() => c.to_ascii_lowercase(),
            _ => sha256_hex(raw_payload.unwrap_or(&[])),
        };

        if let Some(&existing_id) = self.by_checksum.get(&checksum) {
            return IngestOutcome::Duplicate(existing_id);
        }

        self.next_asset_id += 1;
        let id = self.next_asset_id;
        let orientation = if req.exif.orientation == 0 {
            1
        } else {
            req.exif.orientation
        };
        let mut exif = req.exif;
        exif.orientation = orientation;

        let original_variant = VariantRef {
            kind: VariantKind::Original,
            storage_key: req.storage_key,
            width: exif.width,
            height: exif.height,
            bytes: req.bytes,
            content_type: req.mime_type.clone(),
        };

        let record = AssetRecord {
            id,
            owner_id: req.owner_id,
            device_asset_id: req.device_asset_id,
            checksum_sha256: checksum.clone(),
            original_filename: req.original_filename,
            mime_type: req.mime_type,
            kind: req.kind,
            bytes: req.bytes,
            uploaded_at_ms: req.uploaded_at_ms,
            exif,
            variants: alloc::vec![original_variant],
            favorite: false,
            archived: false,
            trashed: false,
            people: req.people,
            tags: req.tags,
        };

        self.by_checksum.insert(checksum, id);
        self.assets.insert(id, record);
        IngestOutcome::Created(id)
    }

    /// Attach or replace a generated thumbnail/preview/transcode variant on an asset.
    pub fn attach_variant(&mut self, asset_id: u64, variant: VariantRef) -> bool {
        let Some(asset) = self.assets.get_mut(&asset_id) else {
            return false;
        };
        if let Some(existing) = asset.variants.iter_mut().find(|v| v.kind == variant.kind) {
            *existing = variant;
        } else {
            asset.variants.push(variant);
        }
        true
    }

    /// Immich-compatible `/api/assets/check-bulk` smart upload deduplication check.
    pub fn check_bulk(&self, items: &[BulkCheckItem]) -> Vec<BulkCheckResult> {
        items
            .iter()
            .map(|item| {
                let norm = item.checksum_sha256.to_ascii_lowercase();
                match self.by_checksum.get(&norm) {
                    Some(&asset_id) => BulkCheckResult {
                        id: item.id.clone(),
                        action: BulkAction::RejectDuplicate,
                        asset_id: Some(asset_id),
                    },
                    None => BulkCheckResult {
                        id: item.id.clone(),
                        action: BulkAction::Accept,
                        asset_id: None,
                    },
                }
            })
            .collect()
    }

    /// Immich-compatible `/api/timeline/buckets` date-bucketed timeline (newest-first).
    pub fn timeline_buckets(
        &self,
        owner_id: Option<&str>,
        granularity: BucketGranularity,
        include_archived: bool,
    ) -> Vec<TimelineBucket> {
        let mut grouped: BTreeMap<String, Vec<(u64, u64)>> = BTreeMap::new();
        for asset in self.assets.values() {
            if asset.trashed || (!include_archived && asset.archived) {
                continue;
            }
            if let Some(owner) = owner_id {
                if asset.owner_id != owner {
                    continue;
                }
            }
            let ts = asset.timeline_ms();
            let date = Date::from_unix_ms(ts);
            let bucket_key = match granularity {
                BucketGranularity::Month => format!("{:04}-{:02}-01", date.year, date.month),
                BucketGranularity::Day => format!("{:04}-{:02}-{:02}", date.year, date.month, date.day),
            };
            grouped.entry(bucket_key).or_default().push((ts, asset.id));
        }

        // Emit buckets newest-first, with assets inside each bucket also newest-first.
        let mut out = Vec::with_capacity(grouped.len());
        for (time_bucket, mut items) in grouped.into_iter().rev() {
            items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
            let asset_ids: Vec<u64> = items.into_iter().map(|(_, id)| id).collect();
            out.push(TimelineBucket {
                time_bucket,
                count: asset_ids.len(),
                asset_ids,
            });
        }
        out
    }

    pub fn set_favorite(&mut self, asset_id: u64, favorite: bool) -> bool {
        let Some(a) = self.assets.get_mut(&asset_id) else {
            return false;
        };
        a.favorite = favorite;
        true
    }

    pub fn set_archived(&mut self, asset_id: u64, archived: bool) -> bool {
        let Some(a) = self.assets.get_mut(&asset_id) else {
            return false;
        };
        a.archived = archived;
        true
    }

    pub fn trash_asset(&mut self, asset_id: u64) -> bool {
        let Some(a) = self.assets.get_mut(&asset_id) else {
            return false;
        };
        a.trashed = true;
        true
    }

    pub fn add_person(&mut self, asset_id: u64, person: &str) -> bool {
        let Some(a) = self.assets.get_mut(&asset_id) else {
            return false;
        };
        if !a.people.iter().any(|p| p.eq_ignore_ascii_case(person)) {
            a.people.push(String::from(person));
        }
        true
    }

    pub fn add_tag(&mut self, asset_id: u64, tag: &str) -> bool {
        let Some(a) = self.assets.get_mut(&asset_id) else {
            return false;
        };
        if !a.tags.iter().any(|t| t.eq_ignore_ascii_case(tag)) {
            a.tags.push(String::from(tag));
        }
        true
    }

    pub fn create_album(
        &mut self,
        owner_id: &str,
        name: &str,
        description: &str,
        now_ms: u64,
    ) -> u64 {
        self.next_album_id += 1;
        let id = self.next_album_id;
        self.albums.insert(
            id,
            Album {
                id,
                name: String::from(name),
                description: String::from(description),
                owner_id: String::from(owner_id),
                cover_asset_id: None,
                asset_ids: Vec::new(),
                created_at_ms: now_ms,
                shared: false,
            },
        );
        id
    }

    pub fn add_to_album(&mut self, album_id: u64, asset_id: u64) -> bool {
        if !self.assets.contains_key(&asset_id) {
            return false;
        }
        let Some(album) = self.albums.get_mut(&album_id) else {
            return false;
        };
        if !album.asset_ids.contains(&asset_id) {
            album.asset_ids.push(asset_id);
            if album.cover_asset_id.is_none() {
                album.cover_asset_id = Some(asset_id);
            }
        }
        true
    }

    pub fn remove_from_album(&mut self, album_id: u64, asset_id: u64) -> bool {
        let Some(album) = self.albums.get_mut(&album_id) else {
            return false;
        };
        let before = album.asset_ids.len();
        album.asset_ids.retain(|&id| id != asset_id);
        if album.cover_asset_id == Some(asset_id) {
            album.cover_asset_id = album.asset_ids.first().copied();
        }
        album.asset_ids.len() != before
    }

    pub fn get_album(&self, album_id: u64) -> Option<&Album> {
        self.albums.get(&album_id)
    }

    pub fn list_albums(&self, owner_id: Option<&str>) -> Vec<&Album> {
        self.albums
            .values()
            .filter(|a| owner_id.map_or(true, |o| a.owner_id == o))
            .collect()
    }

    /// Multi-facet search across filename, people, tags, camera model, favorites, GPS, and dates.
    pub fn search(&self, q: &SearchQuery) -> Vec<&AssetRecord> {
        let mut results: Vec<&AssetRecord> = self
            .assets
            .values()
            .filter(|a| {
                if a.trashed || (!q.include_archived && a.archived) {
                    return false;
                }
                if let Some(o) = &q.owner_id {
                    if &a.owner_id != o {
                        return false;
                    }
                }
                if q.favorites_only && !a.favorite {
                    return false;
                }
                if let Some(k) = q.kind {
                    if a.kind != k {
                        return false;
                    }
                }
                if q.has_gps && (a.exif.gps_lat_e7.is_none() || a.exif.gps_lon_e7.is_none()) {
                    return false;
                }
                let ts = a.timeline_ms();
                if let Some(from) = q.date_from_ms {
                    if ts < from {
                        return false;
                    }
                }
                if let Some(to) = q.date_to_ms {
                    if ts > to {
                        return false;
                    }
                }
                if let Some(person) = &q.person {
                    let needle = person.to_ascii_lowercase();
                    if !a
                        .people
                        .iter()
                        .any(|p| p.to_ascii_lowercase().contains(&needle))
                    {
                        return false;
                    }
                }
                if let Some(tag) = &q.tag {
                    let needle = tag.to_ascii_lowercase();
                    if !a
                        .tags
                        .iter()
                        .any(|t| t.to_ascii_lowercase().contains(&needle))
                    {
                        return false;
                    }
                }
                if let Some(cam) = &q.camera {
                    let needle = cam.to_ascii_lowercase();
                    let make = a.exif.camera_make.to_ascii_lowercase();
                    let model = a.exif.camera_model.to_ascii_lowercase();
                    if !make.contains(&needle) && !model.contains(&needle) {
                        return false;
                    }
                }
                if let Some(text) = &q.text {
                    let needle = text.to_ascii_lowercase();
                    let in_name = a.original_filename.to_ascii_lowercase().contains(&needle);
                    let in_tags = a
                        .tags
                        .iter()
                        .any(|t| t.to_ascii_lowercase().contains(&needle));
                    let in_people = a
                        .people
                        .iter()
                        .any(|p| p.to_ascii_lowercase().contains(&needle));
                    let in_cam = a.exif.camera_model.to_ascii_lowercase().contains(&needle);
                    if !in_name && !in_tags && !in_people && !in_cam {
                        return false;
                    }
                }
                true
            })
            .collect();

        results.sort_by(|a, b| b.timeline_ms().cmp(&a.timeline_ms()).then_with(|| b.id.cmp(&a.id)));
        results
    }

    // -----------------------------------------------------------------------
    // Thumbnail & Preview Variant Descriptors (WebP / AVIF Cache Keys)
    // -----------------------------------------------------------------------

    /// Compute deterministic thumbnail/preview/original cache descriptors (WebP & AVIF)
    /// preserving the source aspect ratio.
    pub fn plan_thumbnail_variants(&self, asset_id: u64) -> Option<Vec<ThumbnailCacheDescriptor>> {
        let asset = self.assets.get(&asset_id)?;
        let prefix = if asset.checksum_sha256.len() >= 16 {
            &asset.checksum_sha256[..16]
        } else {
            asset.checksum_sha256.as_str()
        };
        let src_w = asset.exif.width.max(1);
        let src_h = asset.exif.height.max(1);

        let scale_fit = |max_edge: u32| -> (u32, u32) {
            if src_w <= max_edge && src_h <= max_edge {
                return (src_w, src_h);
            }
            if src_w >= src_h {
                let h = ((src_h as u64 * max_edge as u64) / src_w as u64).max(1) as u32;
                (max_edge, h)
            } else {
                let w = ((src_w as u64 * max_edge as u64) / src_h as u64).max(1) as u32;
                (w, max_edge)
            }
        };

        let (tw, th) = scale_fit(256);
        let (pw, ph) = scale_fit(1440);

        Some(alloc::vec![
            ThumbnailCacheDescriptor {
                asset_id,
                kind: VariantKind::Thumbnail,
                format: ImageFormat::Webp,
                width: tw,
                height: th,
                cache_key: format!("gaze/cache/thumb/{prefix}_{tw}x{th}.webp"),
                etag: format!("\"{prefix}-thumb-webp\""),
            },
            ThumbnailCacheDescriptor {
                asset_id,
                kind: VariantKind::Avif,
                format: ImageFormat::Avif,
                width: tw,
                height: th,
                cache_key: format!("gaze/cache/thumb/{prefix}_{tw}x{th}.avif"),
                etag: format!("\"{prefix}-thumb-avif\""),
            },
            ThumbnailCacheDescriptor {
                asset_id,
                kind: VariantKind::Preview,
                format: ImageFormat::Webp,
                width: pw,
                height: ph,
                cache_key: format!("gaze/cache/preview/{prefix}_{pw}x{ph}.webp"),
                etag: format!("\"{prefix}-preview-webp\""),
            },
            ThumbnailCacheDescriptor {
                asset_id,
                kind: VariantKind::Original,
                format: ImageFormat::Jpeg,
                width: src_w,
                height: src_h,
                cache_key: asset
                    .variant(VariantKind::Original)
                    .map(|v| v.storage_key.clone())
                    .unwrap_or_else(|| format!("gaze/orig/{prefix}")),
                etag: format!("\"{prefix}-orig\""),
            },
        ])
    }

    // -----------------------------------------------------------------------
    // CLIP Embedding Cosine-Similarity Smart Search Index
    // -----------------------------------------------------------------------

    pub fn index_embedding(&mut self, asset_id: u64, model: &str, vector: Vec<f32>) -> bool {
        if !self.assets.contains_key(&asset_id) || vector.is_empty() {
            return false;
        }
        self.embeddings.insert(
            asset_id,
            ClipEmbedding {
                asset_id,
                model: String::from(model),
                vector,
            },
        );
        true
    }

    pub fn embedding_count(&self) -> usize {
        self.embeddings.len()
    }

    /// Rank non-trashed assets by CLIP cosine similarity against `query_vector`.
    pub fn smart_search(
        &self,
        query_vector: &[f32],
        top_k: usize,
        min_score: f32,
    ) -> Vec<SmartSearchHit> {
        if query_vector.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let mut hits = Vec::new();
        for (asset_id, emb) in &self.embeddings {
            if let Some(asset) = self.assets.get(asset_id) {
                if asset.trashed {
                    continue;
                }
            }
            if emb.vector.len() != query_vector.len() {
                continue;
            }
            let score = cosine_similarity(query_vector, &emb.vector);
            if score >= min_score {
                hits.push(SmartSearchHit {
                    asset_id: *asset_id,
                    score,
                });
            }
        }
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(core::cmp::Ordering::Equal)
                .then_with(|| a.asset_id.cmp(&b.asset_id))
        });
        hits.truncate(top_k);
        hits
    }

    // -----------------------------------------------------------------------
    // Face-Cluster Grouping (`/api/people`)
    // -----------------------------------------------------------------------

    /// Assign a detected face embedding on `asset_id` to the closest existing cluster
    /// above `similarity_threshold`, or create a new [`FaceCluster`].
    pub fn assign_face_embedding(
        &mut self,
        asset_id: u64,
        face_vector: Vec<f32>,
        similarity_threshold: f32,
    ) -> Option<u64> {
        if !self.assets.contains_key(&asset_id) || face_vector.is_empty() {
            return None;
        }
        let mut best: Option<(u64, f32)> = None;
        for (pid, cluster) in &self.face_clusters {
            if cluster.centroid.len() == face_vector.len() {
                let sim = cosine_similarity(&face_vector, &cluster.centroid);
                if sim >= similarity_threshold && best.map_or(true, |(_, bs)| sim > bs) {
                    best = Some((*pid, sim));
                }
            }
        }

        if let Some((pid, _)) = best {
            let cluster = self.face_clusters.get_mut(&pid)?;
            let n = cluster.asset_ids.len() as f32;
            for (c, v) in cluster.centroid.iter_mut().zip(face_vector.iter()) {
                *c = (*c * n + *v) / (n + 1.0);
            }
            if !cluster.asset_ids.contains(&asset_id) {
                cluster.asset_ids.push(asset_id);
            }
            if let Some(name) = cluster.name.clone() {
                self.add_person(asset_id, &name);
            }
            Some(pid)
        } else {
            self.next_person_id += 1;
            let pid = self.next_person_id;
            self.face_clusters.insert(
                pid,
                FaceCluster {
                    id: pid,
                    name: None,
                    thumbnail_asset_id: Some(asset_id),
                    centroid: face_vector,
                    asset_ids: alloc::vec![asset_id],
                    hidden: false,
                },
            );
            Some(pid)
        }
    }

    pub fn name_person(&mut self, person_id: u64, name: &str) -> bool {
        let Some(cluster) = self.face_clusters.get_mut(&person_id) else {
            return false;
        };
        cluster.name = Some(String::from(name));
        let aids = cluster.asset_ids.clone();
        for aid in aids {
            self.add_person(aid, name);
        }
        true
    }

    pub fn merge_people(&mut self, primary_id: u64, secondary_id: u64) -> bool {
        if primary_id == secondary_id || !self.face_clusters.contains_key(&primary_id) {
            return false;
        }
        let Some(sec) = self.face_clusters.remove(&secondary_id) else {
            return false;
        };
        let pri = self.face_clusters.get_mut(&primary_id).unwrap();
        for aid in sec.asset_ids {
            if !pri.asset_ids.contains(&aid) {
                pri.asset_ids.push(aid);
            }
        }
        if pri.name.is_none() {
            pri.name = sec.name;
        }
        true
    }

    pub fn list_people(&self) -> Vec<&FaceCluster> {
        self.face_clusters.values().filter(|c| !c.hidden).collect()
    }

    pub fn person_count(&self) -> usize {
        self.face_clusters.len()
    }

    // -----------------------------------------------------------------------
    // Shared Albums with Multipass Links
    // -----------------------------------------------------------------------

    pub fn create_album_share_link(
        &mut self,
        album_id: u64,
        created_by: &str,
        allow_upload: bool,
        allow_download: bool,
        now_ms: u64,
        expires_at_ms: Option<u64>,
    ) -> Option<SharedAlbumLink> {
        let album = self.albums.get_mut(&album_id)?;
        album.shared = true;
        self.next_share_seq += 1;
        let hash = sha256_hex(
            format!(
                "gaze-album:{}:{}:{}:{}",
                album_id, created_by, now_ms, self.next_share_seq
            )
            .as_bytes(),
        );
        let token = format!("mp_album_{}", &hash[..20]);
        let link = SharedAlbumLink {
            token: token.clone(),
            album_id,
            created_by: String::from(created_by),
            allow_upload,
            allow_download,
            created_at_ms: now_ms,
            expires_at_ms,
            revoked: false,
        };
        self.shared_albums.insert(token, link.clone());
        Some(link)
    }

    pub fn resolve_album_share(&self, token: &str, now_ms: u64) -> Option<(&SharedAlbumLink, &Album)> {
        let link = self.shared_albums.get(token)?;
        if link.revoked {
            return None;
        }
        if let Some(exp) = link.expires_at_ms {
            if now_ms > exp {
                return None;
            }
        }
        let album = self.albums.get(&link.album_id)?;
        Some((link, album))
    }

    pub fn revoke_album_share(&mut self, token: &str) -> bool {
        if let Some(link) = self.shared_albums.get_mut(token) {
            link.revoked = true;
            true
        } else {
            false
        }
    }

    // -----------------------------------------------------------------------
    // Immich-Compatible Mobile Upload / Sync / Smart-Search HTTP API
    // -----------------------------------------------------------------------

    pub fn handle_api(
        &mut self,
        method: &str,
        path: &str,
        query: &str,
        body: &str,
        now_ms: u64,
    ) -> (u16, String) {
        use crate::quil_cloud::{json_get_str, json_get_u64, query_param};

        let m = method.to_ascii_uppercase();
        let p = path.trim_end_matches('/');

        if p == "/api/assets" {
            return match m.as_str() {
                "GET" => {
                    let mut out = String::from("{\"assets\":[");
                    let mut first = true;
                    for a in self.assets.values().filter(|a| !a.trashed) {
                        if !first {
                            out.push(',');
                        }
                        first = false;
                        let _ = write!(
                            out,
                            "{{\"id\":{},\"filename\":\"{}\",\"mime\":\"{}\",\"bytes\":{},\"takenAtMs\":{},\"favorite\":{},\"checksum\":\"{}\"}}",
                            a.id,
                            json_escape(&a.original_filename),
                            json_escape(&a.mime_type),
                            a.bytes,
                            a.timeline_ms(),
                            a.favorite,
                            json_escape(&a.checksum_sha256)
                        );
                    }
                    out.push_str("]}");
                    (200, out)
                }
                "POST" => {
                    let owner =
                        json_get_str(body, "owner_id").unwrap_or_else(|| String::from("mobile"));
                    let filename = json_get_str(body, "filename")
                        .unwrap_or_else(|| format!("IMG_{now_ms}.jpg"));
                    let device_id =
                        json_get_str(body, "device_asset_id").unwrap_or_else(|| filename.clone());
                    let mime = json_get_str(body, "mime_type")
                        .unwrap_or_else(|| String::from("image/jpeg"));
                    let checksum = json_get_str(body, "checksum");
                    let bytes = json_get_u64(body, "bytes").unwrap_or(body.len() as u64);
                    let width = json_get_u64(body, "width").unwrap_or(1920) as u32;
                    let height = json_get_u64(body, "height").unwrap_or(1080) as u32;
                    let storage_key = format!("photos/{owner}/{filename}");
                    let outcome = self.ingest_asset(
                        IngestAssetRequest {
                            owner_id: owner,
                            device_asset_id: device_id,
                            original_filename: filename,
                            mime_type: mime,
                            kind: MediaKind::Photo,
                            storage_key,
                            bytes,
                            checksum_sha256: checksum,
                            uploaded_at_ms: now_ms,
                            exif: ExifMetadata {
                                taken_at_ms: Some(now_ms),
                                width,
                                height,
                                ..ExifMetadata::default()
                            },
                            people: Vec::new(),
                            tags: Vec::new(),
                        },
                        Some(body.as_bytes()),
                    );
                    match outcome {
                        IngestOutcome::Created(id) => {
                            (201, format!("{{\"id\":\"{id}\",\"status\":\"created\"}}"))
                        }
                        IngestOutcome::Duplicate(id) => {
                            (200, format!("{{\"id\":\"{id}\",\"status\":\"duplicate\"}}"))
                        }
                    }
                }
                _ => (405, String::from("{\"error\":\"method_not_allowed\"}")),
            };
        }

        if p == "/api/timeline/buckets" && m == "GET" {
            let gran = match query_param(query, "size") {
                Some("DAY") | Some("day") => BucketGranularity::Day,
                _ => BucketGranularity::Month,
            };
            let buckets = self.timeline_buckets(None, gran, false);
            return (200, timeline_buckets_json(&buckets));
        }

        if let Some(rest) = p.strip_prefix("/api/assets/") {
            if let Some(id_str) = rest.strip_suffix("/thumbnail") {
                if let Ok(aid) = id_str.parse::<u64>() {
                    if let Some(vars) = self.plan_thumbnail_variants(aid) {
                        let mut out = String::from("{\"variants\":[");
                        for (i, v) in vars.iter().enumerate() {
                            if i > 0 {
                                out.push(',');
                            }
                            let _ = write!(
                                out,
                                "{{\"format\":\"{}\",\"width\":{},\"height\":{},\"cacheKey\":\"{}\",\"etag\":{}}}",
                                v.format.ext(),
                                v.width,
                                v.height,
                                json_escape(&v.cache_key),
                                v.etag
                            );
                        }
                        out.push_str("]}");
                        return (200, out);
                    }
                    return (404, String::from("{\"error\":\"asset_not_found\"}"));
                }
            }
        }

        if p == "/api/search/smart" && m == "POST" {
            let top_k = json_get_u64(body, "limit").unwrap_or(20) as usize;
            if let Some(vec_vals) = parse_f32_array(body, "embedding") {
                let hits = self.smart_search(&vec_vals, top_k, -1.0);
                let mut out = String::from("{\"assets\":[");
                for (i, h) in hits.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "{{\"id\":{},\"score\":{:.4}}}", h.asset_id, h.score);
                }
                out.push_str("]}");
                return (200, out);
            }
            let text_q = json_get_str(body, "query");
            let found = self.search(&SearchQuery {
                text: text_q,
                ..SearchQuery::default()
            });
            let mut out = String::from("{\"assets\":[");
            for (i, a) in found.iter().take(top_k).enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(
                    out,
                    "{{\"id\":{},\"filename\":\"{}\"}}",
                    a.id,
                    json_escape(&a.original_filename)
                );
            }
            out.push_str("]}");
            return (200, out);
        }

        if p == "/api/people" && m == "GET" {
            let mut out = String::from("{\"people\":[");
            for (i, c) in self.list_people().iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let name = c.name.as_deref().unwrap_or("Unnamed");
                let _ = write!(
                    out,
                    "{{\"id\":{},\"name\":\"{}\",\"assetCount\":{},\"thumbnailAssetId\":{}}}",
                    c.id,
                    json_escape(name),
                    c.asset_ids.len(),
                    c.thumbnail_asset_id.unwrap_or(0)
                );
            }
            out.push_str("]}");
            return (200, out);
        }

        if let Some(id_str) = p.strip_prefix("/api/people/") {
            if m == "PUT" {
                if let (Ok(pid), Some(name)) = (id_str.parse::<u64>(), json_get_str(body, "name")) {
                    if self.name_person(pid, &name) {
                        return (
                            200,
                            format!("{{\"id\":{pid},\"name\":\"{}\"}}", json_escape(&name)),
                        );
                    }
                }
                return (404, String::from("{\"error\":\"person_not_found\"}"));
            }
        }

        if p == "/api/albums" {
            return match m.as_str() {
                "GET" => {
                    let mut out = String::from("{\"albums\":[");
                    for (i, a) in self.list_albums(None).iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        let _ = write!(
                            out,
                            "{{\"id\":{},\"name\":\"{}\",\"assetCount\":{},\"shared\":{}}}",
                            a.id,
                            json_escape(&a.name),
                            a.asset_ids.len(),
                            a.shared
                        );
                    }
                    out.push_str("]}");
                    (200, out)
                }
                "POST" => {
                    let owner =
                        json_get_str(body, "owner").unwrap_or_else(|| String::from("admin"));
                    let name =
                        json_get_str(body, "name").unwrap_or_else(|| String::from("New Album"));
                    let desc = json_get_str(body, "description").unwrap_or_default();
                    let id = self.create_album(&owner, &name, &desc, now_ms);
                    (
                        201,
                        format!("{{\"id\":{id},\"name\":\"{}\"}}", json_escape(&name)),
                    )
                }
                _ => (405, String::from("{\"error\":\"method_not_allowed\"}")),
            };
        }

        if let Some(rest) = p.strip_prefix("/api/albums/") {
            if let Some(id_str) = rest.strip_suffix("/share") {
                if m == "POST" {
                    if let Ok(aid) = id_str.parse::<u64>() {
                        let by = json_get_str(body, "created_by")
                            .unwrap_or_else(|| String::from("admin"));
                        let ttl = json_get_u64(body, "ttl_ms").map(|t| now_ms.saturating_add(t));
                        if let Some(link) =
                            self.create_album_share_link(aid, &by, false, true, now_ms, ttl)
                        {
                            return (
                                201,
                                format!(
                                    "{{\"token\":\"{}\",\"albumId\":{}}}",
                                    json_escape(&link.token),
                                    link.album_id
                                ),
                            );
                        }
                    }
                    return (404, String::from("{\"error\":\"album_not_found\"}"));
                }
            }
        }

        (404, String::from("{\"error\":\"not_found\"}"))
    }
}

/// Pure `#![no_std]` square root via Newton-Raphson.
fn sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut g = x * 0.5;
    if g == 0.0 {
        g = 1.0;
    }
    for _ in 0..16 {
        g = 0.5 * (g + x / g);
    }
    g
}

/// Pure `#![no_std]` cosine similarity between two equal-length embedding vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = sqrt_f32(norm_a) * sqrt_f32(norm_b);
    if denom == 0.0 {
        0.0
    } else {
        dot / denom
    }
}

fn parse_f32_array(json: &str, key: &str) -> Option<Vec<f32>> {
    let needle = format!("\"{key}\"");
    let pos = json.find(&needle)?;
    let after = &json[pos + needle.len()..];
    let start = after.find('[')?;
    let end = after[start + 1..].find(']')?;
    let inner = &after[start + 1..start + 1 + end];
    let mut out = Vec::new();
    for tok in inner.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        out.push(t.parse::<f32>().ok()?);
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

// ---------------------------------------------------------------------------
// Zero-Dependency JSON Serializers (Immich API Compatible)
// ---------------------------------------------------------------------------

/// Render `/api/assets/check-bulk` JSON response.
pub fn check_bulk_json(results: &[BulkCheckResult]) -> String {
    let mut out = String::from("{\"results\":[");
    for (i, r) in results.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let action = match r.action {
            BulkAction::Accept => "accept",
            BulkAction::RejectDuplicate => "reject",
        };
        let _ = write!(
            out,
            "{{\"id\":\"{}\",\"action\":\"{}\"",
            json_escape(&r.id),
            action
        );
        if let Some(aid) = r.asset_id {
            let _ = write!(out, ",\"reason\":\"duplicate\",\"assetId\":\"{aid}\"");
        }
        out.push('}');
    }
    out.push_str("]}");
    out
}

/// Render `/api/timeline/buckets` JSON response.
pub fn timeline_buckets_json(buckets: &[TimelineBucket]) -> String {
    let mut out = String::from("[");
    for (i, b) in buckets.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"timeBucket\":\"{}T00:00:00.000Z\",\"count\":{}}}",
            json_escape(&b.time_bucket),
            b.count
        );
    }
    out.push(']');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn day_granularity_and_archive_trash_filtering() {
        let mut idx = GazeWebIndex::new();
        let d1 = (Date::new(2026, 8, 10).unwrap().days() as u64) * 86_400_000 + 1000;
        let d2 = (Date::new(2026, 8, 11).unwrap().days() as u64) * 86_400_000 + 1000;

        let mk = |name: &str, ts: u64, key: &str| IngestAssetRequest {
            owner_id: String::from("u1"),
            device_asset_id: String::from(name),
            original_filename: String::from(name),
            mime_type: String::from("image/jpeg"),
            kind: MediaKind::Photo,
            storage_key: String::from(key),
            bytes: 1000,
            checksum_sha256: None,
            uploaded_at_ms: ts,
            exif: ExifMetadata { taken_at_ms: Some(ts), ..ExifMetadata::default() },
            people: Vec::new(),
            tags: Vec::new(),
        };

        let IngestOutcome::Created(a1) = idx.ingest_asset(mk("a.jpg", d1, "k1"), Some(b"1")) else { panic!() };
        let IngestOutcome::Created(a2) = idx.ingest_asset(mk("b.jpg", d2, "k2"), Some(b"2")) else { panic!() };
        let IngestOutcome::Created(a3) = idx.ingest_asset(mk("c.jpg", d2 + 500, "k3"), Some(b"3")) else { panic!() };

        idx.set_archived(a1, true);
        idx.trash_asset(a3);

        // Without archived, only a2 appears on 2026-08-11.
        let b_no_arch = idx.timeline_buckets(Some("u1"), BucketGranularity::Day, false);
        assert_eq!(b_no_arch.len(), 1);
        assert_eq!(b_no_arch[0].time_bucket, "2026-08-11");
        assert_eq!(b_no_arch[0].asset_ids, alloc::vec![a2]);

        // Including archived brings back a1, but trashed a3 stays excluded.
        let b_with_arch = idx.timeline_buckets(Some("u1"), BucketGranularity::Day, true);
        assert_eq!(b_with_arch.len(), 2);
        assert_eq!(b_with_arch[1].time_bucket, "2026-08-10");
        assert_eq!(b_with_arch[1].asset_ids, alloc::vec![a1]);
    }

    #[test]
    fn thumbnails_clip_smart_search_face_clusters_and_shared_albums() {
        let mut idx = GazeWebIndex::new();
        let mk = |name: &str, w: u32, h: u32, len: u64| IngestAssetRequest {
            owner_id: String::from("alice"),
            device_asset_id: String::from(name),
            original_filename: String::from(name),
            mime_type: String::from("image/jpeg"),
            kind: MediaKind::Photo,
            storage_key: format!("photos/{name}"),
            bytes: len,
            checksum_sha256: None,
            uploaded_at_ms: 10_000,
            exif: ExifMetadata {
                width: w,
                height: h,
                taken_at_ms: Some(10_000),
                ..ExifMetadata::default()
            },
            people: Vec::new(),
            tags: Vec::new(),
        };

        let p1 = b"img-sunset";
        let p2 = b"img-mountain";
        let IngestOutcome::Created(a1) =
            idx.ingest_asset(mk("sunset.jpg", 4000, 2000, p1.len() as u64), Some(p1))
        else {
            panic!()
        };
        let IngestOutcome::Created(a2) =
            idx.ingest_asset(mk("mountain.jpg", 3000, 4000, p2.len() as u64), Some(p2))
        else {
            panic!()
        };

        let vars = idx.plan_thumbnail_variants(a1).unwrap();
        assert_eq!(vars.len(), 4);
        assert_eq!(vars[0].width, 256);
        assert_eq!(vars[0].height, 128);
        assert!(vars[0].cache_key.ends_with(".webp"));
        assert!(vars[1].cache_key.ends_with(".avif"));

        assert!(idx.index_embedding(a1, "ViT-B-32", alloc::vec![1.0, 0.0, 0.0]));
        assert!(idx.index_embedding(a2, "ViT-B-32", alloc::vec![0.0, 1.0, 0.0]));
        let hits = idx.smart_search(&[0.95, 0.05, 0.0], 5, 0.5);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].asset_id, a1);
        assert!(hits[0].score > 0.99);

        let c1 = idx.assign_face_embedding(a1, alloc::vec![0.9, 0.1, 0.0], 0.85).unwrap();
        let c2 = idx.assign_face_embedding(a2, alloc::vec![0.92, 0.08, 0.0], 0.85).unwrap();
        assert_eq!(c1, c2);
        assert!(idx.name_person(c1, "Alice"));
        assert_eq!(idx.list_people()[0].name.as_deref(), Some("Alice"));

        let alb = idx.create_album("alice", "Summer 2026", "Trip", 11_000);
        assert!(idx.add_to_album(alb, a1));
        let share = idx
            .create_album_share_link(alb, "alice", false, true, 12_000, Some(20_000))
            .unwrap();
        assert!(idx.resolve_album_share(&share.token, 15_000).is_some());
        assert!(idx.resolve_album_share(&share.token, 25_000).is_none());

        let (st, people_json) = idx.handle_api("GET", "/api/people", "", "", 15_000);
        assert_eq!(st, 200);
        assert!(people_json.contains("Alice"));

        let (st, smart_json) = idx.handle_api(
            "POST",
            "/api/search/smart",
            "",
            r#"{"embedding":[1.0,0.0,0.0],"limit":5}"#,
            15_000,
        );
        assert_eq!(st, 200);
        assert!(smart_json.contains(&format!("\"id\":{a1}")));
    }
}
