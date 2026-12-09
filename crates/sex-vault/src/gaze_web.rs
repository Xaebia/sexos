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
    HevcTranscode,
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
    next_asset_id: u64,
    next_album_id: u64,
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
}
