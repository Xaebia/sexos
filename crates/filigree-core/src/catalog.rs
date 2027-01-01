// SPDX-License-Identifier: GPL-3.0-only
//! Font catalog, legacy family folding, duplicate detection, smart collections,
//! and non-destructive `/system/fonts/active.toml` activation manifest.

use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;
use sex_font::{FontClass, FontMetadata, UnicodeCoverage};
use ttf_parser::Face;

use crate::fast_ops::{
    cmp_ascii_ignore_case, fast_hash_ascii_lower, fast_hash_exact, inspect_face_fast, mix_hash,
    push_toml_escaped, push_u32, trim_fast, AsciiLowerStr, Bloom256, HashIndex,
};
use crate::validator::{encode_hex, sha256_digest};

/// Default filesystem path for the non-destructive activation manifest.
pub const DEFAULT_MANIFEST_PATH: &str = "/system/fonts/active.toml";

/// One cataloged font face.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FontEntry {
    pub id: String,
    pub path: String,
    pub face_index: u32,
    pub sha256: [u8; 32],
    pub sha256_hex: String,
    pub metadata: FontMetadata,
    pub active: bool,
    /// User rating (`0..=5`).
    pub stars: u8,
    pub tags: Vec<String>,
    pub note: Option<String>,
}

impl FontEntry {
    /// Inspect `bytes` at `face_index` and build a catalog entry.
    pub fn from_bytes(path: impl Into<String>, face_index: u32, bytes: &[u8]) -> Option<Self> {
        let face = Face::parse(bytes, face_index).ok()?;
        let metadata = inspect_face_fast(&face, face_index)?;
        let sha256 = sha256_digest(bytes);
        Some(Self::from_metadata(path, face_index, sha256, metadata))
    }

    /// Build a catalog entry from pre-computed digest and metadata.
    pub fn from_metadata(
        path: impl Into<String>,
        face_index: u32,
        sha256: [u8; 32],
        metadata: FontMetadata,
    ) -> Self {
        let sha256_hex = encode_hex(&sha256);
        let mut id = String::with_capacity(64 + 1 + 10);
        id.push_str(&sha256_hex);
        id.push('#');
        push_u32(&mut id, face_index);
        Self {
            id,
            path: path.into(),
            face_index,
            sha256,
            sha256_hex,
            metadata,
            active: true,
            stars: 0,
            tags: Vec::new(),
            note: None,
        }
    }

    /// Canonical family name with weight-split legacy suffixes folded (e.g. `"Foo SemiBold"` -> `"Foo"`).
    pub fn canonical_family(&self) -> String {
        canonical_family_name(&self.metadata.family)
    }

    /// Parse numeric version tuple from `metadata.version` for collision comparison.
    pub fn parsed_version(&self) -> Option<FontVersion> {
        self.metadata
            .version
            .as_deref()
            .and_then(parse_font_version)
    }

    pub fn set_stars(&mut self, stars: u8) {
        self.stars = stars.min(5);
    }

    pub fn add_tag(&mut self, tag: impl Into<String>) {
        let t = tag.into();
        let trimmed = t.trim();
        if trimmed.is_empty() {
            return;
        }
        if !self.tags.iter().any(|existing| existing.eq_ignore_ascii_case(trimmed)) {
            self.tags.push(String::from(trimmed));
        }
    }

    pub fn remove_tag(&mut self, tag: &str) -> bool {
        let before = self.tags.len();
        self.tags.retain(|t| !t.eq_ignore_ascii_case(tag));
        self.tags.len() != before
    }

    pub fn set_note(&mut self, note: Option<String>) {
        self.note = note.and_then(|n| {
            let t = n.trim();
            if t.is_empty() {
                None
            } else {
                Some(String::from(t))
            }
        });
    }
}

#[inline]
fn try_strip_style_suffix<'a>(cur: &'a str, suffix: &str) -> Option<&'a str> {
    if cur.len() > suffix.len() {
        let split_at = cur.len() - suffix.len();
        let bytes = cur.as_bytes();
        let sep = bytes[split_at - 1];
        if (sep == b' ' || sep == b'-' || sep == b'_')
            && bytes[split_at..].eq_ignore_ascii_case(suffix.as_bytes())
        {
            let mut end = split_at - 1;
            while end > 0 && matches!(bytes[end - 1], b' ' | b'-' | b'_') {
                end -= 1;
            }
            let candidate = trim_fast(&cur[..end]);
            if !candidate.is_empty() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Zero-allocation variant of [`canonical_family_name`], returning the folded
/// canonical family subslice directly from `raw_family`.
pub fn canonical_family_slice(raw_family: &str) -> &str {
    let mut cur = trim_fast(raw_family);
    loop {
        let bytes = cur.as_bytes();
        let Some(&last) = bytes.last() else {
            break;
        };
        // Dispatch by final ASCII byte so non-style endings exit in O(1) with zero suffix scans,
        // while matching the exact relative precedence of all 24 legacy style/weight suffixes.
        let stripped = match last.to_ascii_lowercase() {
            b'c' => try_strip_style_suffix(cur, "italic"),
            b'e' => try_strip_style_suffix(cur, "oblique")
                .or_else(|| try_strip_style_suffix(cur, "hairline")),
            b't' => {
                if bytes.len() > 5 && bytes[bytes.len() - 5..].eq_ignore_ascii_case(b"light") {
                    try_strip_style_suffix(cur, "extra light")
                        .or_else(|| try_strip_style_suffix(cur, "extralight"))
                        .or_else(|| try_strip_style_suffix(cur, "ultra light"))
                        .or_else(|| try_strip_style_suffix(cur, "ultralight"))
                        .or_else(|| try_strip_style_suffix(cur, "light"))
                } else {
                    None
                }
            }
            b'd' => {
                if bytes.len() > 4 && bytes[bytes.len() - 4..].eq_ignore_ascii_case(b"bold") {
                    try_strip_style_suffix(cur, "semi bold")
                        .or_else(|| try_strip_style_suffix(cur, "semibold"))
                        .or_else(|| try_strip_style_suffix(cur, "demi bold"))
                        .or_else(|| try_strip_style_suffix(cur, "demibold"))
                        .or_else(|| try_strip_style_suffix(cur, "extra bold"))
                        .or_else(|| try_strip_style_suffix(cur, "extrabold"))
                        .or_else(|| try_strip_style_suffix(cur, "ultra bold"))
                        .or_else(|| try_strip_style_suffix(cur, "ultrabold"))
                        .or_else(|| try_strip_style_suffix(cur, "bold"))
                } else {
                    None
                }
            }
            b'n' => try_strip_style_suffix(cur, "thin"),
            b'k' => try_strip_style_suffix(cur, "book")
                .or_else(|| try_strip_style_suffix(cur, "black")),
            b'r' => try_strip_style_suffix(cur, "regular"),
            b'l' => try_strip_style_suffix(cur, "normal"),
            b'm' => try_strip_style_suffix(cur, "medium"),
            b'y' => try_strip_style_suffix(cur, "heavy"),
            _ => None,
        };
        match stripped {
            Some(next) => cur = next,
            None => break,
        }
    }
    cur
}

/// Fold weight/slant-split legacy family names (e.g. `"Foo Light"`, `"Foo SemiBold"`)
/// into their canonical family name (`"Foo"`).
pub fn canonical_family_name(raw_family: &str) -> String {
    String::from(canonical_family_slice(raw_family))
}

/// A unified font family grouping all weight/width/italic variants under one name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnifiedFamily {
    pub name: String,
    pub faces: Vec<FontEntry>,
}

impl UnifiedFamily {
    pub fn active_count(&self) -> usize {
        self.faces.iter().filter(|f| f.active).count()
    }

    pub fn is_any_active(&self) -> bool {
        self.faces.iter().any(|f| f.active)
    }

    /// Preferred representative face (Regular 400 upright if present, else closest weight).
    pub fn primary_face(&self) -> Option<&FontEntry> {
        self.faces.iter().min_by_key(|f| {
            let slant_penalty = if f.metadata.is_italic || f.metadata.is_oblique {
                1000u32
            } else {
                0u32
            };
            let weight_diff = (f.metadata.weight as i32 - 400).unsigned_abs();
            (slant_penalty + weight_diff, f.metadata.width_class)
        })
    }

    pub fn classification(&self) -> FontClass {
        self.primary_face()
            .map(|f| f.metadata.classification())
            .unwrap_or(FontClass::Unknown)
    }
}

/// Group entries into unified families, folding weight-split legacy names and sorting faces.
pub fn unify_families(entries: &[FontEntry]) -> Vec<UnifiedFamily> {
    unify_families_iter(entries.iter(), entries.len())
}

/// Group borrowed entry references into unified families without an intermediate `Vec<FontEntry>` clone.
pub(crate) fn unify_families_refs(entries: &[&FontEntry]) -> Vec<UnifiedFamily> {
    unify_families_iter(entries.iter().copied(), entries.len())
}

fn unify_families_iter<'a>(
    entries: impl Iterator<Item = &'a FontEntry>,
    len_hint: usize,
) -> Vec<UnifiedFamily> {
    let mut groups: Vec<(&'a str, u64, Vec<FontEntry>)> = Vec::with_capacity(len_hint.min(64));
    let mut index = HashIndex::with_expected(len_hint);

    for entry in entries {
        let canon = canonical_family_slice(&entry.metadata.family);
        let h = fast_hash_ascii_lower(canon.as_bytes());
        if let Some(slot) = index.find(h, |idx| groups[idx].1 == h && groups[idx].0.eq_ignore_ascii_case(canon)) {
            groups[slot].2.push(entry.clone());
        } else {
            let new_idx = groups.len();
            let mut faces = Vec::with_capacity(4);
            faces.push(entry.clone());
            groups.push((canon, h, faces));
            index.insert_unique(h, new_idx, |idx| groups[idx].1);
        }
    }

    groups.sort_by(|a, b| {
        cmp_ascii_ignore_case(a.0.as_bytes(), b.0.as_bytes()).then_with(|| a.0.cmp(b.0))
    });

    groups
        .into_iter()
        .map(|(name, _, mut faces)| {
            faces.sort_by(|a, b| {
                (
                    a.metadata.weight,
                    a.metadata.is_italic || a.metadata.is_oblique,
                    a.metadata.width_class,
                    a.metadata.subfamily.as_str(),
                    a.path.as_str(),
                )
                    .cmp(&(
                        b.metadata.weight,
                        b.metadata.is_italic || b.metadata.is_oblique,
                        b.metadata.width_class,
                        b.metadata.subfamily.as_str(),
                        b.path.as_str(),
                    ))
            });
            UnifiedFamily {
                name: String::from(name),
                faces,
            }
        })
        .collect()
}

/// Parsed numeric version components for comparing shadowed font releases.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FontVersion {
    pub parts: Vec<u32>,
}

impl Ord for FontVersion {
    fn cmp(&self, other: &Self) -> Ordering {
        let max_len = self.parts.len().max(other.parts.len());
        for i in 0..max_len {
            let a = self.parts.get(i).copied().unwrap_or(0);
            let b = other.parts.get(i).copied().unwrap_or(0);
            match a.cmp(&b) {
                Ordering::Equal => continue,
                ord => return ord,
            }
        }
        Ordering::Equal
    }
}

impl PartialOrd for FontVersion {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Parse the primary numeric version tuple from an OpenType `name` ID 5 string.
pub fn parse_font_version(raw: &str) -> Option<FontVersion> {
    let bytes = raw.as_bytes();
    let mut start = None;
    for (i, &b) in bytes.iter().enumerate() {
        if b.is_ascii_digit() {
            start = Some(i);
            break;
        }
    }
    let start = start?;
    let mut parts = Vec::new();
    let mut idx = start;
    while idx < bytes.len() {
        if !bytes[idx].is_ascii_digit() {
            break;
        }
        let mut val: u32 = 0;
        while idx < bytes.len() && bytes[idx].is_ascii_digit() {
            val = val.saturating_mul(10).saturating_add((bytes[idx] - b'0') as u32);
            idx += 1;
        }
        parts.push(val);
        if idx < bytes.len() && bytes[idx] == b'.' {
            idx += 1;
        } else {
            break;
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(FontVersion { parts })
    }
}

/// Category of duplicate collision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DuplicateKind {
    ExactSha256,
    VersionShadowed,
}

/// Recommended tidy-up action for one entry in a [`DuplicateGroup`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TidyVerb {
    Keep,
    Deactivate,
    RemoveDuplicate,
}

impl TidyVerb {
    pub const fn as_str(self) -> &'static str {
        match self {
            TidyVerb::Keep => "keep",
            TidyVerb::Deactivate => "deactivate",
            TidyVerb::RemoveDuplicate => "remove_duplicate",
        }
    }
}

/// Actionable item inside a [`DuplicateGroup`] tidy-up plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TidyAction {
    pub action: TidyVerb,
    pub path: String,
    pub face_index: u32,
    pub reason: String,
}

/// A detected exact or version-shadowed duplicate cluster with a tidy-up plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DuplicateGroup {
    pub kind: DuplicateKind,
    pub family: String,
    pub subfamily: String,
    pub sha256_hex: Option<String>,
    pub keeper_path: String,
    pub shadowed_paths: Vec<String>,
    pub tidy_plan: Vec<TidyAction>,
}

enum DupBucket<'a> {
    One(&'a FontEntry),
    Many(Vec<&'a FontEntry>),
}

impl<'a> DupBucket<'a> {
    #[inline]
    fn push(&mut self, entry: &'a FontEntry) {
        match self {
            DupBucket::One(first) => {
                let first = *first;
                *self = DupBucket::Many(alloc::vec![first, entry]);
            }
            DupBucket::Many(v) => v.push(entry),
        }
    }
}

/// Detect exact SHA-256 duplicates and version-shadowed family/style collisions.
pub fn find_duplicates(entries: &[FontEntry]) -> Vec<DuplicateGroup> {
    let mut groups = Vec::new();
    if entries.len() < 2 {
        return groups;
    }

    // 1. Exact SHA-256 + face_index duplicates via O(1) hash index (zero Vec allocs for unique faces).
    let mut sha_buckets: Vec<(&str, u32, u64, DupBucket<'_>)> = Vec::with_capacity(entries.len());
    let mut sha_index = HashIndex::with_expected(entries.len());

    for e in entries {
        let h = mix_hash(fast_hash_exact(e.sha256_hex.as_bytes()), e.face_index as u64);
        if let Some(slot) = sha_index.find(h, |idx| {
            sha_buckets[idx].2 == h
                && sha_buckets[idx].1 == e.face_index
                && sha_buckets[idx].0 == e.sha256_hex.as_str()
        }) {
            sha_buckets[slot].3.push(e);
        } else {
            let new_idx = sha_buckets.len();
            sha_buckets.push((e.sha256_hex.as_str(), e.face_index, h, DupBucket::One(e)));
            sha_index.insert_unique(h, new_idx, |idx| sha_buckets[idx].2);
        }
    }

    let mut canonical_sha_keepers: Vec<&FontEntry> = Vec::with_capacity(sha_buckets.len());
    let mut exact_clusters: Vec<(&str, u32, Vec<&FontEntry>)> = Vec::new();
    for (sha_hex, face_index, _, bucket) in sha_buckets {
        match bucket {
            DupBucket::One(keeper) => {
                canonical_sha_keepers.push(keeper);
            }
            DupBucket::Many(mut cluster) => {
                cluster.sort_by(|a, b| keeper_preference(a, b));
                canonical_sha_keepers.push(cluster[0]);
                exact_clusters.push((sha_hex, face_index, cluster));
            }
        }
    }

    // Preserve deterministic `(sha_hex, face_index)` group order matching the original BTreeMap.
    exact_clusters.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
    for (sha_hex, face_index, cluster) in exact_clusters {
        let keeper = cluster[0];
        let mut shadowed_paths = Vec::with_capacity(cluster.len() - 1);
        let mut tidy_plan = Vec::with_capacity(cluster.len());
        tidy_plan.push(TidyAction {
            action: TidyVerb::Keep,
            path: keeper.path.clone(),
            face_index,
            reason: format!("primary copy for sha256:{sha_hex}"),
        });
        for dup in &cluster[1..] {
            shadowed_paths.push(dup.path.clone());
            tidy_plan.push(TidyAction {
                action: TidyVerb::RemoveDuplicate,
                path: dup.path.clone(),
                face_index,
                reason: format!("byte-identical duplicate of {}", keeper.path),
            });
        }
        groups.push(DuplicateGroup {
            kind: DuplicateKind::ExactSha256,
            family: keeper.canonical_family(),
            subfamily: keeper.metadata.subfamily.clone(),
            sha256_hex: Some(String::from(sha_hex)),
            keeper_path: keeper.path.clone(),
            shadowed_paths,
            tidy_plan,
        });
    }

    // 2. Version-shadowed family/style collisions among distinct SHA-256 faces (zero String/Vec allocs for unique styles).
    let mut style_buckets: Vec<(&str, u16, bool, u8, u64, DupBucket<'_>)> =
        Vec::with_capacity(canonical_sha_keepers.len());
    let mut style_index = HashIndex::with_expected(canonical_sha_keepers.len());

    for e in canonical_sha_keepers {
        let canon = canonical_family_slice(&e.metadata.family);
        let weight = e.metadata.weight;
        let slanted = e.metadata.is_italic || e.metadata.is_oblique;
        let width_class = e.metadata.width_class;
        let style_bits =
            (weight as u64) | ((slanted as u64) << 16) | ((width_class as u64) << 24);
        let h = mix_hash(fast_hash_ascii_lower(canon.as_bytes()), style_bits);

        if let Some(slot) = style_index.find(h, |idx| {
            let b = &style_buckets[idx];
            b.4 == h
                && b.1 == weight
                && b.2 == slanted
                && b.3 == width_class
                && b.0.eq_ignore_ascii_case(canon)
        }) {
            style_buckets[slot].5.push(e);
        } else {
            let new_idx = style_buckets.len();
            style_buckets.push((canon, weight, slanted, width_class, h, DupBucket::One(e)));
            style_index.insert_unique(h, new_idx, |idx| style_buckets[idx].4);
        }
    }

    let mut style_clusters: Vec<(&str, u16, bool, u8, Vec<&FontEntry>)> = Vec::new();
    for (canon, weight, slanted, width_class, _, bucket) in style_buckets {
        if let DupBucket::Many(cluster) = bucket {
            style_clusters.push((canon, weight, slanted, width_class, cluster));
        }
    }

    // Preserve deterministic `(canon_lower, weight, slanted, width_class)` group order.
    style_clusters.sort_by(|a, b| {
        (AsciiLowerStr(a.0), a.1, a.2, a.3).cmp(&(AsciiLowerStr(b.0), b.1, b.2, b.3))
    });

    for (_canon, _weight, _slanted, _width, mut cluster) in style_clusters {
        cluster.sort_by(|a, b| {
            version_preference(a, b)
                .then_with(|| (a.sha256_hex.as_str(), a.face_index).cmp(&(b.sha256_hex.as_str(), b.face_index)))
        });
        let keeper = cluster[0];
        let keeper_ver = keeper
            .metadata
            .version
            .as_deref()
            .unwrap_or("unknown");

        let mut shadowed_paths = Vec::with_capacity(cluster.len() - 1);
        let mut tidy_plan = Vec::with_capacity(cluster.len());
        tidy_plan.push(TidyAction {
            action: TidyVerb::Keep,
            path: keeper.path.clone(),
            face_index: keeper.face_index,
            reason: format!("highest version ({keeper_ver})"),
        });
        for shadowed in &cluster[1..] {
            let old_ver = shadowed
                .metadata
                .version
                .as_deref()
                .unwrap_or("unknown");
            shadowed_paths.push(shadowed.path.clone());
            tidy_plan.push(TidyAction {
                action: TidyVerb::Deactivate,
                path: shadowed.path.clone(),
                face_index: shadowed.face_index,
                reason: format!("version {old_ver} shadowed by {keeper_ver} at {}", keeper.path),
            });
        }

        groups.push(DuplicateGroup {
            kind: DuplicateKind::VersionShadowed,
            family: keeper.canonical_family(),
            subfamily: keeper.metadata.subfamily.clone(),
            sha256_hex: None,
            keeper_path: keeper.path.clone(),
            shadowed_paths,
            tidy_plan,
        });
    }

    groups
}

fn is_system_path(path: &str) -> bool {
    path.starts_with("/system/")
}

fn keeper_preference(a: &FontEntry, b: &FontEntry) -> Ordering {
    // Prefer system fonts, then active entries, then shorter path, then lexicographical.
    (!is_system_path(&a.path), !a.active, a.path.len(), a.path.as_str()).cmp(&(
        !is_system_path(&b.path),
        !b.active,
        b.path.len(),
        b.path.as_str(),
    ))
}

#[inline]
fn version_digits_start(raw: Option<&str>) -> &[u8] {
    let Some(s) = raw else {
        return &[];
    };
    let bytes = s.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b.is_ascii_digit() {
            return &bytes[i..];
        }
    }
    &[]
}

#[inline]
fn next_version_part(bytes: &[u8], idx: &mut usize) -> Option<u32> {
    if *idx >= bytes.len() || !bytes[*idx].is_ascii_digit() {
        return None;
    }
    let mut val: u32 = 0;
    while *idx < bytes.len() && bytes[*idx].is_ascii_digit() {
        val = val.saturating_mul(10).saturating_add((bytes[*idx] - b'0') as u32);
        *idx += 1;
    }
    if *idx < bytes.len() && bytes[*idx] == b'.' {
        *idx += 1;
    } else {
        *idx = bytes.len();
    }
    Some(val)
}

/// Zero-allocation version comparison matching `FontVersion::cmp` on `parsed_version().unwrap_or_default()`.
fn cmp_version_str(a: Option<&str>, b: Option<&str>) -> Ordering {
    let ab = version_digits_start(a);
    let bb = version_digits_start(b);
    let mut ia = 0usize;
    let mut ib = 0usize;
    loop {
        let pa = next_version_part(ab, &mut ia);
        let pb = next_version_part(bb, &mut ib);
        match (pa, pb) {
            (None, None) => return Ordering::Equal,
            (va, vb) => match va.unwrap_or(0).cmp(&vb.unwrap_or(0)) {
                Ordering::Equal => continue,
                ord => return ord,
            },
        }
    }
}

fn version_preference(a: &FontEntry, b: &FontEntry) -> Ordering {
    // Higher parsed version first, then keeper_preference.
    cmp_version_str(
        b.metadata.version.as_deref(),
        a.metadata.version.as_deref(),
    )
    .then_with(|| keeper_preference(a, b))
}

/// Parse error for `/system/fonts/active.toml`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifestError {
    pub line: usize,
    pub message: String,
}

impl fmt::Display for ManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "active.toml line {}: {}", self.line, self.message)
    }
}

/// Non-destructive activation manifest (`/system/fonts/active.toml`).
///
/// Tracks deactivated families and face IDs without deleting font files or
/// requiring root privileges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveManifest {
    pub version: u32,
    pub deactivated_families: BTreeSet<String>,
    pub deactivated_faces: BTreeSet<String>,
}

impl Default for ActiveManifest {
    fn default() -> Self {
        Self::new()
    }
}

impl ActiveManifest {
    pub fn new() -> Self {
        Self {
            version: 1,
            deactivated_families: BTreeSet::new(),
            deactivated_faces: BTreeSet::new(),
        }
    }

    /// Deactivate all faces belonging to `family` (case-insensitive canonical matching).
    pub fn deactivate_family(&mut self, family: &str) {
        let canon = canonical_family_slice(family);
        if canon.is_empty() {
            return;
        }
        if !self
            .deactivated_families
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(canon))
        {
            self.deactivated_families.insert(String::from(canon));
        }
    }

    /// Reactivate `family`. Returns `true` if it was previously deactivated.
    pub fn reactivate_family(&mut self, family: &str) -> bool {
        let canon = canonical_family_slice(family);
        let before = self.deactivated_families.len();
        self.deactivated_families
            .retain(|f| !(f.eq_ignore_ascii_case(canon) || f.eq_ignore_ascii_case(family)));
        self.deactivated_families.len() != before
    }

    /// Deactivate a specific face identifier (`id`, `sha256_hex`, or `path`).
    pub fn deactivate_face(&mut self, face_ref: &str) {
        let trimmed = face_ref.trim();
        if !trimmed.is_empty() {
            self.deactivated_faces.insert(String::from(trimmed));
        }
    }

    /// Reactivate a specific face identifier. Returns `true` if it was deactivated.
    pub fn reactivate_face(&mut self, face_ref: &str) -> bool {
        self.deactivated_faces.remove(face_ref.trim())
    }

    /// Whether `entry` is currently active under this manifest.
    pub fn is_entry_active(&self, entry: &FontEntry) -> bool {
        if !self.deactivated_families.is_empty() {
            let canon = canonical_family_slice(&entry.metadata.family);
            let family_off = self.deactivated_families.iter().any(|f| {
                f.eq_ignore_ascii_case(canon) || f.eq_ignore_ascii_case(&entry.metadata.family)
            });
            if family_off {
                return false;
            }
        }
        if !self.deactivated_faces.is_empty() {
            let face_off = self.deactivated_faces.contains(&entry.id)
                || self.deactivated_faces.contains(&entry.sha256_hex)
                || self.deactivated_faces.contains(&entry.path);
            if face_off {
                return false;
            }
        }
        true
    }

    /// Apply activation states to `entries` in place without mutating files.
    pub fn apply(&self, entries: &mut [FontEntry]) {
        let has_fams = !self.deactivated_families.is_empty();
        let has_faces = !self.deactivated_faces.is_empty();
        if !has_fams && !has_faces {
            for entry in entries {
                entry.active = true;
            }
            return;
        }
        if self.deactivated_families.len() <= 4 && self.deactivated_faces.len() <= 4 {
            for entry in entries {
                entry.active = self.is_entry_active(entry);
            }
            return;
        }

        // Build zero-String-allocation O(1) prefix/length prefilters + 256-bit Bloom + hash indices.
        let mut fam_bloom = Bloom256::default();
        let mut fam_first_mask = [0u64; 4];
        let mut fam_min_len = usize::MAX;
        let mut fam_max_len = 0usize;
        let mut fam_items: Vec<(&str, u64)> = Vec::with_capacity(self.deactivated_families.len());
        let fam_index = if has_fams {
            let mut idx = HashIndex::with_expected(self.deactivated_families.len());
            for f in &self.deactivated_families {
                let s = f.as_str();
                let b = s.as_bytes();
                if let Some(&first) = b.first() {
                    let fl = first.to_ascii_lowercase() as usize;
                    fam_first_mask[fl >> 6] |= 1u64 << (fl & 63);
                }
                fam_min_len = fam_min_len.min(b.len());
                fam_max_len = fam_max_len.max(b.len());
                let h = fast_hash_ascii_lower(b);
                fam_bloom.insert(h);
                if idx
                    .find(h, |i| fam_items[i].1 == h && fam_items[i].0.eq_ignore_ascii_case(s))
                    .is_none()
                {
                    let slot = fam_items.len();
                    fam_items.push((s, h));
                    idx.insert_unique(h, slot, |i| fam_items[i].1);
                }
            }
            Some(idx)
        } else {
            None
        };

        let mut face_bloom = Bloom256::default();
        let mut face_first_mask = [0u64; 4];
        let mut face_min_len = usize::MAX;
        let mut face_max_len = 0usize;
        let mut face_items: Vec<(&str, u64)> = Vec::with_capacity(self.deactivated_faces.len());
        let face_index = if has_faces {
            let mut idx = HashIndex::with_expected(self.deactivated_faces.len());
            for f in &self.deactivated_faces {
                let s = f.as_str();
                let b = s.as_bytes();
                if let Some(&first) = b.first() {
                    let fb = first as usize;
                    face_first_mask[fb >> 6] |= 1u64 << (fb & 63);
                }
                face_min_len = face_min_len.min(b.len());
                face_max_len = face_max_len.max(b.len());
                let h = fast_hash_exact(b);
                face_bloom.insert(h);
                let slot = face_items.len();
                face_items.push((s, h));
                idx.insert_unique(h, slot, |i| face_items[i].1);
            }
            Some(idx)
        } else {
            None
        };

        let has_family = |idx: &HashIndex, candidate: &str| -> bool {
            let b = candidate.as_bytes();
            if b.len() < fam_min_len || b.len() > fam_max_len {
                return false;
            }
            if let Some(&first) = b.first() {
                let fl = first.to_ascii_lowercase() as usize;
                if (fam_first_mask[fl >> 6] & (1u64 << (fl & 63))) == 0 {
                    return false;
                }
            }
            let h = fast_hash_ascii_lower(b);
            if !fam_bloom.may_contain(h) {
                return false;
            }
            idx.find(h, |i| fam_items[i].1 == h && fam_items[i].0.eq_ignore_ascii_case(candidate))
                .is_some()
        };

        let has_face = |idx: &HashIndex, candidate: &str| -> bool {
            let b = candidate.as_bytes();
            if b.len() < face_min_len || b.len() > face_max_len {
                return false;
            }
            if let Some(&first) = b.first() {
                let fb = first as usize;
                if (face_first_mask[fb >> 6] & (1u64 << (fb & 63))) == 0 {
                    return false;
                }
            }
            let h = fast_hash_exact(b);
            if !face_bloom.may_contain(h) {
                return false;
            }
            idx.find(h, |i| face_items[i].1 == h && face_items[i].0 == candidate)
                .is_some()
        };

        for entry in entries {
            if let Some(ref fidx) = fam_index {
                let canon = canonical_family_slice(&entry.metadata.family);
                if has_family(fidx, canon)
                    || (canon != entry.metadata.family.as_str()
                        && has_family(fidx, &entry.metadata.family))
                {
                    entry.active = false;
                    continue;
                }
            }
            if let Some(ref face_idx) = face_index {
                if has_face(face_idx, &entry.id)
                    || has_face(face_idx, &entry.sha256_hex)
                    || has_face(face_idx, &entry.path)
                {
                    entry.active = false;
                    continue;
                }
            }
            entry.active = true;
        }
    }

    /// Emit deterministic TOML suitable for `/system/fonts/active.toml`.
    pub fn to_toml(&self) -> String {
        let est = 128
            + self.deactivated_families.len() * 24
            + self.deactivated_faces.len() * 64;
        let mut out = String::with_capacity(est);
        out.push_str("# Filigree non-destructive font activation manifest\nversion = ");
        push_u32(&mut out, self.version);
        out.push_str("\n\n");
        emit_toml_array(&mut out, "deactivated_families", &self.deactivated_families);
        out.push('\n');
        emit_toml_array(&mut out, "deactivated_faces", &self.deactivated_faces);
        out
    }

    /// Parse `/system/fonts/active.toml`.
    pub fn parse_toml(input: &str) -> Result<Self, ManifestError> {
        let mut manifest = Self::new();
        let mut active_array_key: Option<String> = None;
        let mut array_buf = String::new();
        let mut array_start_line = 0usize;

        for (idx, raw_line) in input.lines().enumerate() {
            let line_no = idx + 1;
            let stripped = strip_toml_comment(raw_line).trim();
            if stripped.is_empty() {
                continue;
            }

            if let Some(key) = active_array_key.as_ref() {
                array_buf.push(' ');
                array_buf.push_str(stripped);
                if contains_unquoted_close_bracket(stripped) {
                    let items = parse_toml_string_array(&array_buf, array_start_line)?;
                    assign_manifest_array(&mut manifest, key, items);
                    active_array_key = None;
                    array_buf.clear();
                }
                continue;
            }

            if stripped.starts_with('[') && stripped.ends_with(']') {
                // Optional [activation] section header is tolerated.
                continue;
            }

            let Some((raw_key, raw_val)) = stripped.split_once('=') else {
                return Err(ManifestError {
                    line: line_no,
                    message: format!("expected 'key = value', got '{stripped}'"),
                });
            };
            let key = raw_key.trim();
            let val = raw_val.trim();

            if key == "version" {
                manifest.version = val.parse::<u32>().map_err(|_| ManifestError {
                    line: line_no,
                    message: format!("invalid version integer '{val}'"),
                })?;
            } else if val.starts_with('[') {
                if contains_unquoted_close_bracket(val) {
                    let items = parse_toml_string_array(val, line_no)?;
                    assign_manifest_array(&mut manifest, key, items);
                } else {
                    active_array_key = Some(String::from(key));
                    array_buf.clear();
                    array_buf.push_str(val);
                    array_start_line = line_no;
                }
            } else {
                return Err(ManifestError {
                    line: line_no,
                    message: format!("unsupported value for '{key}'"),
                });
            }
        }

        if active_array_key.is_some() {
            return Err(ManifestError {
                line: array_start_line,
                message: String::from("unterminated TOML array"),
            });
        }

        Ok(manifest)
    }
}

fn assign_manifest_array(manifest: &mut ActiveManifest, key: &str, items: Vec<String>) {
    match key {
        "deactivated_families" => {
            manifest.deactivated_families.extend(items);
        }
        "deactivated_faces" => {
            manifest.deactivated_faces.extend(items);
        }
        _ => {}
    }
}

fn emit_toml_array(out: &mut String, key: &str, items: &BTreeSet<String>) {
    out.push_str(key);
    if items.is_empty() {
        out.push_str(" = []\n");
        return;
    }
    out.push_str(" = [\n");
    for item in items {
        out.push_str("  \"");
        push_toml_escaped(out, item);
        out.push_str("\",\n");
    }
    out.push_str("]\n");
}

fn strip_toml_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_quotes = false;
    let mut escaped = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            escaped = false;
        } else if in_quotes {
            if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_quotes = false;
            }
        } else if b == b'"' {
            in_quotes = true;
        } else if b == b'#' {
            return &line[..i];
        }
        i += 1;
    }
    line
}

fn contains_unquoted_close_bracket(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut in_quotes = false;
    let mut escaped = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            escaped = false;
        } else if in_quotes {
            if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_quotes = false;
            }
        } else if b == b'"' {
            in_quotes = true;
        } else if b == b']' {
            return true;
        }
        i += 1;
    }
    false
}

#[inline]
fn hex_val(b: u8) -> Option<u32> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as u32),
        b'a'..=b'f' => Some((b - b'a' + 10) as u32),
        b'A'..=b'F' => Some((b - b'A' + 10) as u32),
        _ => None,
    }
}

fn parse_toml_string_array(raw: &str, line: usize) -> Result<Vec<String>, ManifestError> {
    let trimmed = raw.trim();
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| ManifestError {
            line,
            message: String::from("malformed TOML array"),
        })?
        .trim();

    let mut items = Vec::new();
    let bytes = inner.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() || b == b',' {
            i += 1;
            continue;
        }
        if b != b'"' {
            let c = inner[i..].chars().next().unwrap_or('?');
            return Err(ManifestError {
                line,
                message: format!("expected quoted string in array near '{c}'"),
            });
        }
        i += 1;
        let mut s = String::new();
        let mut span_start = i;
        let mut closed = false;
        while i < bytes.len() {
            let ch = bytes[i];
            if ch == b'"' {
                if span_start < i {
                    s.push_str(&inner[span_start..i]);
                }
                i += 1;
                closed = true;
                break;
            }
            if ch == b'\\' {
                if span_start < i {
                    s.push_str(&inner[span_start..i]);
                }
                i += 1;
                if i >= bytes.len() {
                    return Err(ManifestError {
                        line,
                        message: String::from("unterminated string escape"),
                    });
                }
                match bytes[i] {
                    b'\\' => {
                        s.push('\\');
                        i += 1;
                    }
                    b'"' => {
                        s.push('"');
                        i += 1;
                    }
                    b'n' => {
                        s.push('\n');
                        i += 1;
                    }
                    b'r' => {
                        s.push('\r');
                        i += 1;
                    }
                    b't' => {
                        s.push('\t');
                        i += 1;
                    }
                    b'u' => {
                        i += 1;
                        let mut code = 0u32;
                        for _ in 0..4 {
                            if i >= bytes.len() {
                                return Err(ManifestError {
                                    line,
                                    message: String::from("truncated \\uXXXX escape"),
                                });
                            }
                            let Some(digit) = hex_val(bytes[i]) else {
                                let hex = inner[i..].chars().next().unwrap_or('?');
                                return Err(ManifestError {
                                    line,
                                    message: format!("invalid hex digit '{hex}' in \\uXXXX escape"),
                                });
                            };
                            code = (code << 4) | digit;
                            i += 1;
                        }
                        let decoded = char::from_u32(code).ok_or_else(|| ManifestError {
                            line,
                            message: format!("invalid Unicode scalar U+{code:04X}"),
                        })?;
                        s.push(decoded);
                    }
                    _ => {
                        let other = inner[i..].chars().next().unwrap_or('?');
                        s.push(other);
                        i += other.len_utf8();
                    }
                }
                span_start = i;
            } else {
                i += 1;
            }
        }
        if !closed {
            return Err(ManifestError {
                line,
                message: String::from("unterminated string literal"),
            });
        }
        items.push(s);
    }
    Ok(items)
}

/// User-curated manual collection of font families or face IDs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Collection {
    pub name: String,
    pub description: Option<String>,
    pub members: BTreeSet<String>,
}

impl Collection {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: None,
            members: BTreeSet::new(),
        }
    }

    pub fn add_member(&mut self, member: impl Into<String>) {
        self.members.insert(member.into());
    }

    pub fn remove_member(&mut self, member: &str) -> bool {
        self.members.remove(member)
    }

    pub fn contains_entry(&self, entry: &FontEntry) -> bool {
        self.members.contains(&entry.id)
            || self.members.contains(&entry.sha256_hex)
            || self.members.contains(&entry.path)
            || self.members.contains(canonical_family_slice(&entry.metadata.family))
            || self.members.contains(&entry.metadata.family)
    }
}

/// Predicate for dynamic smart collections.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SmartFilter {
    pub name: String,
    pub classification: Option<FontClass>,
    pub weight_min: Option<u16>,
    pub weight_max: Option<u16>,
    pub monospace_only: bool,
    pub required_scripts: UnicodeCoverage,
    pub min_stars: Option<u8>,
    pub starred_only: bool,
    /// `Some(true)` = deactivated only; `Some(false)` = active only; `None` = all.
    pub deactivated_only: Option<bool>,
    pub required_tag: Option<String>,
}

impl SmartFilter {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Self::default()
        }
    }

    /// True if `entry` satisfies every active filter criterion.
    pub fn matches(&self, entry: &FontEntry) -> bool {
        if let Some(class) = self.classification {
            if entry.metadata.classification() != class {
                return false;
            }
        }
        if let Some(min_w) = self.weight_min {
            if entry.metadata.weight < min_w {
                return false;
            }
        }
        if let Some(max_w) = self.weight_max {
            if entry.metadata.weight > max_w {
                return false;
            }
        }
        if self.monospace_only && !entry.metadata.is_monospace {
            return false;
        }
        if !entry.metadata.coverage.contains_all(self.required_scripts) {
            return false;
        }
        if self.starred_only && entry.stars == 0 {
            return false;
        }
        if let Some(min_s) = self.min_stars {
            if entry.stars < min_s {
                return false;
            }
        }
        if let Some(deactivated) = self.deactivated_only {
            if deactivated && entry.active {
                return false;
            }
            if !deactivated && !entry.active {
                return false;
            }
        }
        if let Some(ref req_tag) = self.required_tag {
            if !entry.tags.iter().any(|t| t.eq_ignore_ascii_case(req_tag)) {
                return false;
            }
        }
        true
    }

    pub fn filter<'a>(&self, entries: &'a [FontEntry]) -> Vec<&'a FontEntry> {
        entries.iter().filter(|e| self.matches(e)).collect()
    }
}

/// Complete stateful Filigree catalog combining faces, manifest, and collections.
#[derive(Clone, Debug, Default)]
pub struct FontCatalog {
    pub entries: Vec<FontEntry>,
    pub manifest: ActiveManifest,
    pub collections: Vec<Collection>,
    pub smart_collections: Vec<SmartFilter>,
}

impl FontCatalog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_entry(&mut self, mut entry: FontEntry) {
        entry.active = self.manifest.is_entry_active(&entry);
        self.entries.push(entry);
    }

    pub fn add_from_bytes(
        &mut self,
        path: impl Into<String>,
        face_index: u32,
        bytes: &[u8],
    ) -> Option<&FontEntry> {
        let entry = FontEntry::from_bytes(path, face_index, bytes)?;
        self.add_entry(entry);
        self.entries.last()
    }

    pub fn apply_manifest(&mut self) {
        self.manifest.apply(&mut self.entries);
    }

    pub fn families(&self) -> Vec<UnifiedFamily> {
        unify_families(&self.entries)
    }

    pub fn find_duplicates(&self) -> Vec<DuplicateGroup> {
        find_duplicates(&self.entries)
    }

    pub fn find_entry_mut(&mut self, query: &str) -> Option<&mut FontEntry> {
        self.entries.iter_mut().find(|e| {
            e.id == query
                || e.sha256_hex == query
                || e.path == query
                || canonical_family_slice(&e.metadata.family).eq_ignore_ascii_case(query)
                || e.metadata.family.eq_ignore_ascii_case(query)
        })
    }

    pub fn find_entry(&self, query: &str) -> Option<&FontEntry> {
        self.entries.iter().find(|e| {
            e.id == query
                || e.sha256_hex == query
                || e.path == query
                || canonical_family_slice(&e.metadata.family).eq_ignore_ascii_case(query)
                || e.metadata.family.eq_ignore_ascii_case(query)
        })
    }

    pub fn eval_smart(&self, filter: &SmartFilter) -> Vec<&FontEntry> {
        filter.filter(&self.entries)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sex_font::fallback::NOTO_ARABIC;
    use sex_font::{Panose, ScriptRange, GEIST_MONO, GEIST_SANS, GEIST_SANS_BOLD};

    fn synthetic_entry(
        path: &str,
        family: &str,
        subfamily: &str,
        weight: u16,
        italic: bool,
        version: Option<&str>,
        sha_seed: u8,
    ) -> FontEntry {
        let mut sha = [0u8; 32];
        sha[0] = sha_seed;
        let meta = FontMetadata {
            face_index: 0,
            family: String::from(family),
            subfamily: String::from(subfamily),
            legacy_family: String::from(family),
            legacy_subfamily: String::from(subfamily),
            postscript_name: None,
            designer: None,
            manufacturer: None,
            license: None,
            version: version.map(String::from),
            weight,
            width_class: 5,
            is_italic: italic,
            is_oblique: false,
            is_bold: weight >= 700,
            is_monospace: false,
            is_variable: false,
            panose: Panose::new([2, 11, 5, 3, 0, 0, 0, 0, 0, 0]),
            glyph_count: 100,
            units_per_em: 1000,
            ascender: 800,
            descender: -200,
            line_gap: 0,
            x_height: Some(500),
            cap_height: Some(700),
            coverage: UnicodeCoverage::from_bits(UnicodeCoverage::BASIC_LATIN),
        };
        FontEntry::from_metadata(path, 0, sha, meta)
    }

    #[test]
    fn folds_legacy_weight_split_families_and_sorts_faces() {
        assert_eq!(canonical_family_name("Foo Light"), "Foo");
        assert_eq!(canonical_family_name("Foo SemiBold"), "Foo");
        assert_eq!(canonical_family_name("Foo Extra Bold Italic"), "Foo");
        assert_eq!(canonical_family_name("Geist Mono"), "Geist Mono");
        assert_eq!(canonical_family_name("Light"), "Light");

        let entries = alloc::vec![
            synthetic_entry("/f/Foo-BoldItalic.ttf", "Foo Bold Italic", "Regular", 700, true, None, 1),
            synthetic_entry("/f/Foo-SemiBold.ttf", "Foo SemiBold", "Regular", 600, false, None, 2),
            synthetic_entry("/f/Foo-Light.ttf", "Foo Light", "Regular", 300, false, None, 3),
            synthetic_entry("/f/Foo-Regular.ttf", "Foo", "Regular", 400, false, None, 4),
        ];
        let families = unify_families(&entries);
        assert_eq!(families.len(), 1);
        assert_eq!(families[0].name, "Foo");
        let weights: Vec<u16> = families[0].faces.iter().map(|f| f.metadata.weight).collect();
        assert_eq!(weights, alloc::vec![300, 400, 600, 700]);
    }

    #[test]
    fn detects_exact_sha256_duplicates_with_tidy_plan() {
        let e1 = FontEntry::from_bytes("/system/fonts/Geist-Regular.ttf", 0, GEIST_SANS).unwrap();
        let e2 = FontEntry::from_bytes("/home/user/fonts/Geist-Copy.ttf", 0, GEIST_SANS).unwrap();
        let dupes = find_duplicates(&[e2, e1]);
        assert_eq!(dupes.len(), 1);
        assert_eq!(dupes[0].kind, DuplicateKind::ExactSha256);
        assert_eq!(dupes[0].keeper_path, "/system/fonts/Geist-Regular.ttf");
        assert_eq!(dupes[0].shadowed_paths, alloc::vec!["/home/user/fonts/Geist-Copy.ttf"]);
        assert_eq!(dupes[0].tidy_plan[0].action, TidyVerb::Keep);
        assert_eq!(dupes[0].tidy_plan[1].action, TidyVerb::RemoveDuplicate);
    }

    #[test]
    fn detects_version_shadowed_duplicates_with_tidy_plan() {
        let old = synthetic_entry(
            "/home/user/fonts/Inter-Regular.ttf",
            "Inter",
            "Regular",
            400,
            false,
            Some("Version 1.8"),
            10,
        );
        let new = synthetic_entry(
            "/system/fonts/Inter-Regular.ttf",
            "Inter",
            "Regular",
            400,
            false,
            Some("Version 2.15"),
            20,
        );
        let dupes = find_duplicates(&[old, new]);
        assert_eq!(dupes.len(), 1);
        assert_eq!(dupes[0].kind, DuplicateKind::VersionShadowed);
        assert_eq!(dupes[0].keeper_path, "/system/fonts/Inter-Regular.ttf");
        assert_eq!(dupes[0].tidy_plan[1].action, TidyVerb::Deactivate);
    }

    #[test]
    fn active_manifest_toml_roundtrip_and_non_destructive_toggle() {
        let mut cat = FontCatalog::new();
        cat.add_from_bytes("/system/fonts/Geist-Regular.ttf", 0, GEIST_SANS);
        cat.add_from_bytes("/system/fonts/Geist-Bold.ttf", 0, GEIST_SANS_BOLD);
        cat.add_from_bytes("/system/fonts/GeistMono-Regular.ttf", 0, GEIST_MONO);

        cat.manifest.deactivate_family("Geist");
        let mono_id = cat.entries[2].id.clone();
        cat.manifest.deactivate_face(&mono_id);
        cat.apply_manifest();

        assert!(!cat.entries[0].active);
        assert!(!cat.entries[1].active);
        assert!(!cat.entries[2].active);

        let toml = cat.manifest.to_toml();
        let parsed = ActiveManifest::parse_toml(&toml).expect("parse emitted TOML");
        assert_eq!(parsed, cat.manifest);

        cat.manifest = parsed;
        assert!(cat.manifest.reactivate_family("Geist"));
        cat.apply_manifest();
        assert!(cat.entries[0].active);
        assert!(cat.entries[1].active);
        assert!(!cat.entries[2].active);
    }

    #[test]
    fn user_metadata_manual_collections_and_smart_filters() {
        let mut cat = FontCatalog::new();
        cat.add_from_bytes("/system/fonts/Geist-Regular.ttf", 0, GEIST_SANS);
        cat.add_from_bytes("/system/fonts/Geist-Bold.ttf", 0, GEIST_SANS_BOLD);
        cat.add_from_bytes("/system/fonts/GeistMono-Regular.ttf", 0, GEIST_MONO);
        cat.add_from_bytes("/system/fonts/NotoArabic.ttf", 0, NOTO_ARABIC);

        cat.entries[2].set_stars(9); // clamped to 5
        assert_eq!(cat.entries[2].stars, 5);
        cat.entries[2].add_tag("terminal");
        cat.entries[2].set_note(Some(String::from("Preferred Spindle face")));
        cat.manifest.deactivate_family("Noto Sans Arabic");
        cat.apply_manifest();

        let mut col = Collection::new("Coding");
        col.add_member("Geist Mono");
        assert!(col.contains_entry(&cat.entries[2]));
        assert!(!col.contains_entry(&cat.entries[0]));

        let mut mono_starred = SmartFilter::new("Starred Mono");
        mono_starred.monospace_only = true;
        mono_starred.starred_only = true;
        mono_starred.classification = Some(FontClass::Monospace);
        mono_starred.required_tag = Some(String::from("TERMINAL"));
        let hits = cat.eval_smart(&mono_starred);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].path, "/system/fonts/GeistMono-Regular.ttf");

        let mut arabic_inactive = SmartFilter::new("Deactivated Arabic");
        arabic_inactive.required_scripts.insert(ScriptRange::Arabic);
        arabic_inactive.deactivated_only = Some(true);
        let ar_hits = cat.eval_smart(&arabic_inactive);
        assert_eq!(ar_hits.len(), 1);
        assert_eq!(ar_hits[0].path, "/system/fonts/NotoArabic.ttf");

        let mut heavy = SmartFilter::new("Heavy");
        heavy.weight_min = Some(650);
        heavy.weight_max = Some(800);
        assert_eq!(cat.eval_smart(&heavy).len(), 1);
    }

    #[test]
    fn active_manifest_case_dedup_reactivate_all_and_control_char_roundtrip() {
        let mut manifest = ActiveManifest::new();
        manifest.deactivate_family("Geist");
        manifest.deactivate_family("geist");
        assert_eq!(manifest.deactivated_families.len(), 1);

        // Even if hand-edited active.toml lists multiple casings, reactivate_family clears all.
        let multi_case = "version = 1\ndeactivated_families = [\"Geist\", \"GEIST\", \"A\", \"B\", \"C\", \"D\"]\ndeactivated_faces = []\n";
        let mut parsed = ActiveManifest::parse_toml(multi_case).expect("parse multi-case");
        let mut entries = alloc::vec![
            FontEntry::from_bytes("/system/fonts/Geist-Regular.ttf", 0, GEIST_SANS).unwrap(),
            FontEntry::from_bytes("/system/fonts/GeistMono-Regular.ttf", 0, GEIST_MONO).unwrap(),
        ];
        parsed.apply(&mut entries);
        assert!(!entries[0].active);
        assert!(entries[1].active);

        assert!(parsed.reactivate_family("geist"));
        parsed.apply(&mut entries);
        assert!(entries[0].active);
        assert!(entries[1].active);

        // Control characters survive TOML serialization/parsing via \uXXXX escapes.
        let mut ctrl = ActiveManifest::new();
        ctrl.deactivate_face("weird\x1bname\x07");
        let toml = ctrl.to_toml();
        assert!(toml.contains("\\u001b"));
        assert!(toml.contains("\\u0007"));
        let roundtrip = ActiveManifest::parse_toml(&toml).expect("roundtrip control escapes");
        assert_eq!(roundtrip, ctrl);
    }
}
