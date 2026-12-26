// SPDX-License-Identifier: GPL-3.0-only
//! An addon zip, checked and unpacked in memory. A zip from a repository must hold
//! only `<id>/...` files (no absolute paths, `..` or links), and its `<id>/addon.xml`
//! must name the id and version the repository promised. Limits keep a hostile zip
//! from filling memory.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Bound;

use sex_archive::tar_ustar_pax::validate_safe_archive_path;
use sex_archive::{Archive, Entry, EntryKind, Format, IoError, Sink};

use crate::addon::Addon;

/// Most bytes an addon may unpack to.
pub const MAX_BYTES: u64 = 256 << 20;
/// Most files an addon may hold.
pub const MAX_FILES: usize = 20_000;

/// Cap per-entry initial allocation so forged headers cannot trigger a 256 MiB OOM.
const INITIAL_ALLOC_CAP: usize = 64 * 1024;
/// Maximum allowed byte length of any archive member path.
const MAX_PATH_BYTES: usize = 4096;
/// Maximum allowed size of `<id>/addon.xml` extracted during pre-auth verification.
const MAX_ADDON_XML_BYTES: u64 = 4 << 20;
/// Maximum uncompressed-to-compressed ratio permitted above the small-file floor.
const MAX_BOMB_RATIO: u64 = 100;
/// Small-entry floor below which high compression ratios are tolerated (1 MiB).
const ENTRY_RATIO_FLOOR: u64 = 1 << 20;
/// Archive-wide small-package floor below which aggregate ratio checks are skipped (4 MiB).
const TOTAL_RATIO_FLOOR: u64 = 4 << 20;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Not a zip, or a damaged one.
    Archive(String),
    /// A member outside `<id>/`, a link, or an unsafe path.
    Outside(String),
    Encrypted(String),
    /// Two members with the same path: which one is meant is unclear.
    Duplicate(String),
    TooBig,
    /// No `<id>/addon.xml`, or one that does not parse.
    NoAddonXml,
    /// `addon.xml` names another id or version than the repository did.
    NotPromised { id: String, version: String },
}

/// An unpacked addon: its own description and its files, paths relative to its folder.
#[derive(Clone, Debug)]
pub struct Package {
    pub addon: Addon,
    pub files: Vec<(String, Vec<u8>)>,
}

fn archive_error(e: sex_archive::Error) -> Error {
    Error::Archive(alloc::format!("{e:?}"))
}

fn has_drive_prefix(comp: &str) -> bool {
    let b = comp.as_bytes();
    b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':'
}

fn is_safe_addon_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_PATH_BYTES
        && id != "."
        && id != ".."
        && !id.contains(['/', '\\'])
        && !id.bytes().any(|b| b.is_ascii_control())
        && !id.ends_with(['.', ' '])
        && !has_drive_prefix(id)
}

fn is_safe_rel_path(rel: &str) -> bool {
    if rel.is_empty()
        || rel.len() > MAX_PATH_BYTES
        || rel.contains('\\')
        || rel.starts_with('/')
        || rel.ends_with('/')
        || rel.bytes().any(|b| b.is_ascii_control())
    {
        return false;
    }
    let mut first = true;
    for comp in rel.split('/') {
        if comp.is_empty() || comp == "." || comp == ".." || comp.ends_with(['.', ' ']) {
            return false;
        }
        if first && has_drive_prefix(comp) {
            return false;
        }
        first = false;
    }
    true
}

fn is_safe_entry_path(e: &Entry) -> bool {
    e.safe
        && e.raw_path.len() <= MAX_PATH_BYTES
        && e.path.len() <= MAX_PATH_BYTES
        && !e.raw_path.bytes().any(|b| b.is_ascii_control())
        && validate_safe_archive_path(&e.raw_path).is_ok_and(|norm| norm == e.path)
}

fn exceeds_ratio(uncompressed: u64, compressed: u64, floor: u64) -> bool {
    if uncompressed == 0 {
        return false;
    }
    if compressed == 0 {
        return true;
    }
    uncompressed > floor && uncompressed > compressed.saturating_mul(MAX_BOMB_RATIO)
}

fn initial_entry_capacity(declared_size: u64) -> usize {
    usize::try_from(declared_size)
        .unwrap_or(usize::MAX)
        .min(INITIAL_ALLOC_CAP)
}

/// Streaming sink that bounds actual decompressed bytes regardless of zip header claims.
struct BoundedSink<'a> {
    out: &'a mut Vec<u8>,
    max_bytes: u64,
    expected_size: Option<u64>,
    compressed_size: u64,
    written: u64,
    hit_limit: bool,
}

impl Sink for BoundedSink<'_> {
    fn write_all(&mut self, data: &[u8]) -> core::result::Result<(), IoError> {
        let Some(next) = self.written.checked_add(data.len() as u64) else {
            self.hit_limit = true;
            return Err(IoError("decompressed entry size overflow"));
        };
        if next > self.max_bytes
            || self.expected_size.is_some_and(|exp| next > exp)
            || exceeds_ratio(next, self.compressed_size, ENTRY_RATIO_FLOOR)
        {
            self.hit_limit = true;
            return Err(IoError("decompressed entry exceeds bound"));
        }
        self.out.extend_from_slice(data);
        self.written = next;
        Ok(())
    }
}

fn extract_bounded(
    archive: &Archive<Vec<u8>>,
    index: usize,
    max_bytes: u64,
) -> Result<Vec<u8>, Error> {
    let entry = &archive.entries()[index];
    let csize = entry
        .compressed_size
        .ok_or_else(|| Error::Archive(String::from("missing compressed size")))?;
    // Never trust `entry.size` to allocate more than INITIAL_ALLOC_CAP up front.
    let mut data = Vec::with_capacity(initial_entry_capacity(entry.size));
    let mut sink = BoundedSink {
        out: &mut data,
        max_bytes,
        expected_size: entry.size_known.then_some(entry.size),
        compressed_size: csize,
        written: 0,
        hit_limit: false,
    };
    let res = archive.extract(index, &mut sink, &mut sex_archive::no_progress);
    let hit_limit = sink.hit_limit;
    match res {
        Ok(extracted) => {
            if entry.size_known && extracted.bytes != entry.size {
                return Err(Error::Archive(String::from("extracted size mismatch")));
            }
            if data.len() as u64 != extracted.bytes {
                return Err(Error::Archive(String::from("extracted length mismatch")));
            }
            Ok(data)
        }
        Err(_) if hit_limit => Err(Error::TooBig),
        Err(e) => Err(archive_error(e)),
    }
}

/// Opens and checks the zip of addon `id`. With `version`, the zip must be that version.
pub fn unpack(zip: Vec<u8>, id: &str, version: Option<&str>) -> Result<Package, Error> {
    if !is_safe_addon_id(id) {
        return Err(Error::Outside(String::from(id)));
    }
    let zip_len = zip.len() as u64;
    let archive = Archive::open(zip).map_err(archive_error)?;
    if archive.format() != Format::Zip {
        return Err(Error::Archive(String::from("addon package must be a zip")));
    }

    let prefix = alloc::format!("{id}/");
    let entries = archive.entries();
    if entries.len() > MAX_FILES {
        return Err(Error::TooBig);
    }

    // Phase 1: Validate all entry metadata, paths, duplicates, and header bounds before
    // allocating or decompressing any file payload.
    let mut declared_total = 0u64;
    let mut seen_files: BTreeMap<String, &str> = BTreeMap::new();
    let mut seen_dirs: BTreeSet<String> = BTreeSet::new();
    let mut xml_index = None;

    for (index, e) in entries.iter().enumerate() {
        if e.raw_path.len() > MAX_PATH_BYTES || e.path.len() > MAX_PATH_BYTES {
            return Err(Error::TooBig);
        }
        let inside = e.path.len() > prefix.len() && e.path.starts_with(&prefix);
        let safe_path = is_safe_entry_path(e);
        match e.kind {
            EntryKind::Dir if safe_path && (e.path == id || inside) => {
                if inside {
                    let rel = &e.path[prefix.len()..];
                    if !is_safe_rel_path(rel) {
                        return Err(Error::Outside(e.raw_path.clone()));
                    }
                    let folded = rel.to_ascii_lowercase();
                    if seen_files.contains_key(&folded) {
                        return Err(Error::Duplicate(String::from(rel)));
                    }
                    seen_dirs.insert(folded);
                }
                continue;
            }
            EntryKind::File if safe_path && inside => {}
            _ => return Err(Error::Outside(e.raw_path.clone())),
        }

        let rel = &e.path[prefix.len()..];
        if !is_safe_rel_path(rel) {
            return Err(Error::Outside(e.raw_path.clone()));
        }
        let folded = rel.to_ascii_lowercase();
        if seen_dirs.contains(&folded) || seen_files.insert(folded, rel).is_some() {
            return Err(Error::Duplicate(String::from(rel)));
        }
        if e.encrypted {
            return Err(Error::Encrypted(e.path.clone()));
        }

        let csize = e
            .compressed_size
            .ok_or_else(|| Error::Archive(String::from("missing compressed size")))?;
        if csize > zip_len {
            return Err(Error::Archive(String::from("compressed entry exceeds archive length")));
        }
        if e.size > 0 && csize == 0 {
            return Err(Error::Archive(String::from("empty compressed stream for non-empty entry")));
        }
        if e.size > MAX_BYTES || exceeds_ratio(e.size, csize, ENTRY_RATIO_FLOOR) {
            return Err(Error::TooBig);
        }

        declared_total = declared_total.checked_add(e.size).ok_or(Error::TooBig)?;
        if declared_total > MAX_BYTES {
            return Err(Error::TooBig);
        }

        if rel == "addon.xml" {
            if e.size > MAX_ADDON_XML_BYTES {
                return Err(Error::TooBig);
            }
            xml_index = Some(index);
        }
    }

    // Check file-vs-descendant-file and file-vs-descendant-dir collisions in O(N log N)
    // using a single sorted BTreeSet range probe per file.
    let mut probe = String::new();
    for (file_folded, &orig_rel) in &seen_files {
        probe.clear();
        probe.push_str(file_folded);
        probe.push('/');
        if seen_files
            .range::<str, _>((Bound::Included(probe.as_str()), Bound::Unbounded))
            .next()
            .is_some_and(|(next, _)| next.starts_with(probe.as_str()))
            || seen_dirs
                .range::<str, _>((Bound::Included(probe.as_str()), Bound::Unbounded))
                .next()
                .is_some_and(|next| next.starts_with(probe.as_str()))
        {
            return Err(Error::Duplicate(String::from(orig_rel)));
        }
    }

    if exceeds_ratio(declared_total, zip_len, TOTAL_RATIO_FLOOR) {
        return Err(Error::TooBig);
    }

    let xml_idx = xml_index.ok_or(Error::NoAddonXml)?;

    // Phase 2: Pre-auth verification — extract and validate `<id>/addon.xml` first so
    // unpromised or malformed packages fail before extracting remaining members.
    let xml_bytes = extract_bounded(&archive, xml_idx, MAX_ADDON_XML_BYTES)?;
    let text = core::str::from_utf8(&xml_bytes).map_err(|_| Error::NoAddonXml)?;
    let addon = Addon::parse(text).map_err(|_| Error::NoAddonXml)?;
    if addon.id != id || version.is_some_and(|v| v != addon.version) {
        return Err(Error::NotPromised {
            id: addon.id,
            version: addon.version,
        });
    }

    // Phase 3: Stream remaining files with strict per-entry and cumulative byte bounds.
    let mut actual_total = xml_bytes.len() as u64;
    if actual_total > MAX_BYTES {
        return Err(Error::TooBig);
    }
    let mut xml_slot = Some(xml_bytes);
    let mut files = Vec::with_capacity(seen_files.len().min(1024));

    for (index, e) in entries.iter().enumerate() {
        if !matches!(e.kind, EntryKind::File) {
            continue;
        }
        let rel = &e.path[prefix.len()..];
        let data = if index == xml_idx {
            xml_slot.take().ok_or(Error::NoAddonXml)?
        } else {
            let remaining = MAX_BYTES.saturating_sub(actual_total);
            let bytes = extract_bounded(&archive, index, remaining)?;
            actual_total = actual_total
                .checked_add(bytes.len() as u64)
                .ok_or(Error::TooBig)?;
            if actual_total > MAX_BYTES || exceeds_ratio(actual_total, zip_len, TOTAL_RATIO_FLOOR) {
                return Err(Error::TooBig);
            }
            bytes
        };
        files.push((String::from(rel), data));
    }

    Ok(Package { addon, files })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use sex_archive::{no_progress, ArchiveBuilder, OutputFormat};

    fn build_zip(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut b = ArchiveBuilder::new(OutputFormat::Zip);
        for (p, d) in files {
            b.add_file(p, d.len() as u64, 0, *d).unwrap();
        }
        let mut out = Vec::new();
        b.write(&mut out, &mut no_progress).unwrap();
        out
    }

    fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        haystack.windows(needle.len()).position(|w| w == needle)
    }

    /// Forges the 32-bit uncompressed_size (and optionally compressed_size) in the
    /// Central Directory header matching `entry_name` (the last matching CDH).
    fn forge_cdh_sizes(
        zip: &mut [u8],
        entry_name: &[u8],
        uncompressed_size: u32,
        compressed_size: Option<u32>,
    ) {
        let cd_sig = b"PK\x01\x02";
        let mut patched = false;
        let mut i = 0;
        while i + 46 <= zip.len() {
            if &zip[i..i + 4] == cd_sig {
                let nlen = u16::from_le_bytes([zip[i + 28], zip[i + 29]]) as usize;
                if i + 46 + nlen <= zip.len() && &zip[i + 46..i + 46 + nlen] == entry_name {
                    if let Some(cs) = compressed_size {
                        zip[i + 20..i + 24].copy_from_slice(&cs.to_le_bytes());
                    }
                    zip[i + 24..i + 28].copy_from_slice(&uncompressed_size.to_le_bytes());
                    patched = true;
                }
            }
            i += 1;
        }
        assert!(patched, "failed to locate CDH for entry");
    }

    #[test]
    fn rejects_forged_256mib_and_oversized_uncompressed_headers_without_oom() {
        let xml = br#"<addon id="plugin.video.test" version="1.0.0" name="T"><extension point="xbmc.python.pluginsource" library="a.py"/></addon>"#;
        let base = build_zip(&[
            ("plugin.video.test/addon.xml", xml),
            ("plugin.video.test/payload.bin", b"tiny payload"),
        ]);

        // Exact 256 MiB forged uncompressed_size (equals MAX_BYTES): previously caused
        // Vec::with_capacity(256 << 20) pre-alloc before reading payload bytes.
        let mut exact_256m = base.clone();
        forge_cdh_sizes(
            &mut exact_256m,
            b"plugin.video.test/payload.bin",
            MAX_BYTES as u32,
            None,
        );
        assert_eq!(
            unpack(exact_256m, "plugin.video.test", Some("1.0.0")).unwrap_err(),
            Error::TooBig
        );

        // 256 MiB + 1 forged uncompressed_size.
        let mut over_256m = base.clone();
        forge_cdh_sizes(
            &mut over_256m,
            b"plugin.video.test/payload.bin",
            (MAX_BYTES as u32) + 1,
            None,
        );
        assert_eq!(
            unpack(over_256m, "plugin.video.test", Some("1.0.0")).unwrap_err(),
            Error::TooBig
        );

        // Forged 256 MiB compressed_size exceeding zip buffer length.
        let mut forged_csize = base;
        forge_cdh_sizes(
            &mut forged_csize,
            b"plugin.video.test/payload.bin",
            MAX_BYTES as u32,
            Some(MAX_BYTES as u32),
        );
        assert!(matches!(
            unpack(forged_csize, "plugin.video.test", Some("1.0.0")),
            Err(Error::Archive(_))
        ));
    }

    #[test]
    fn initial_allocation_cap_and_streaming_bounded_sink_prevent_oom() {
        // Even if called directly with a 256 MiB declared size, initial capacity stays <= 64 KiB.
        assert_eq!(initial_entry_capacity(MAX_BYTES), INITIAL_ALLOC_CAP);
        assert_eq!(initial_entry_capacity(u64::MAX), INITIAL_ALLOC_CAP);
        assert_eq!(initial_entry_capacity(1024), 1024);

        // BoundedSink aborts streaming before exceeding max_bytes or expected_size.
        let mut out = Vec::new();
        let mut sink = BoundedSink {
            out: &mut out,
            max_bytes: 128,
            expected_size: Some(64),
            compressed_size: 64,
            written: 0,
            hit_limit: false,
        };
        sink.write_all(&[1u8; 32]).unwrap();
        assert!(sink.write_all(&[2u8; 33]).is_err());
        assert!(sink.hit_limit);
        assert_eq!(out.len(), 32);

        // BoundedSink aborts decompression bombs exceeding ratio mid-stream even if
        // max_bytes is large and header lied about expected_size.
        let mut bomb_out = Vec::new();
        let mut bomb_sink = BoundedSink {
            out: &mut bomb_out,
            max_bytes: MAX_BYTES,
            expected_size: None,
            compressed_size: 100,
            written: 0,
            hit_limit: false,
        };
        let chunk = [0u8; 64 * 1024];
        let mut aborted = false;
        for _ in 0..32 {
            if bomb_sink.write_all(&chunk).is_err() {
                aborted = true;
                break;
            }
        }
        assert!(aborted && bomb_sink.hit_limit);
        assert!(bomb_out.len() as u64 <= ENTRY_RATIO_FLOOR);
    }

    #[test]
    fn rejects_deflate_zip_bomb_even_below_256mib() {
        let xml = br#"<addon id="plugin.video.bomb" version="1.0.0" name="B"><extension point="xbmc.python.pluginsource" library="a.py"/></addon>"#;
        // 4 MiB of zeros deflates to a few KiB (>100x compression ratio).
        let zeros = vec![0u8; 4 << 20];
        let zip = build_zip(&[
            ("plugin.video.bomb/addon.xml", xml),
            ("plugin.video.bomb/bomb.bin", &zeros),
        ]);
        assert!(zip.len() < 32 * 1024);
        assert_eq!(
            unpack(zip, "plugin.video.bomb", Some("1.0.0")).unwrap_err(),
            Error::TooBig
        );
    }

    #[test]
    fn rejects_path_traversal_backslash_nul_and_truncation() {
        let xml = br#"<addon id="plugin.video.sec" version="1.0.0" name="S"><extension point="xbmc.python.pluginsource" library="a.py"/></addon>"#;

        // Backslash traversal `..\..`
        let mut bslash = build_zip(&[
            ("plugin.video.sec/addon.xml", xml),
            ("plugin.video.sec/AA/BB/evil.py", b"x"),
        ]);
        while let Some(p) = find_subslice(&bslash, b"AA/BB") {
            bslash[p..p + 5].copy_from_slice(b"..\\..");
        }
        assert!(matches!(
            unpack(bslash, "plugin.video.sec", Some("1.0.0")),
            Err(Error::Outside(_))
        ));

        // Leading `/`
        let mut leading_slash = build_zip(&[
            ("plugin.video.sec/addon.xml", xml),
            ("plugin.video.sec/QQQQ/evil.py", b"x"),
        ]);
        let needle = b"plugin.video.sec/QQQQ/evil.py";
        let repl = b"/etc/passwd/evil.py/123456789";
        assert_eq!(needle.len(), repl.len());
        while let Some(p) = find_subslice(&leading_slash, needle) {
            leading_slash[p..p + needle.len()].copy_from_slice(repl);
        }
        assert!(matches!(
            unpack(leading_slash, "plugin.video.sec", Some("1.0.0")),
            Err(Error::Outside(_))
        ));

        // Windows drive prefix `C:\...`
        let mut drive_prefix = build_zip(&[
            ("plugin.video.sec/addon.xml", xml),
            ("plugin.video.sec/QQQQ/evil.py", b"x"),
        ]);
        let drive_repl = b"C:\\windows\\evil.py/1234567890";
        assert_eq!(needle.len(), drive_repl.len());
        while let Some(p) = find_subslice(&drive_prefix, needle) {
            drive_prefix[p..p + needle.len()].copy_from_slice(drive_repl);
        }
        assert!(matches!(
            unpack(drive_prefix, "plugin.video.sec", Some("1.0.0")),
            Err(Error::Outside(_))
        ));

        // Embedded NUL byte
        let mut nul_path = build_zip(&[
            ("plugin.video.sec/addon.xml", xml),
            ("plugin.video.sec/aXb.py", b"x"),
        ]);
        while let Some(p) = find_subslice(&nul_path, b"aXb.py") {
            nul_path[p + 1] = 0;
        }
        assert!(matches!(
            unpack(nul_path, "plugin.video.sec", Some("1.0.0")),
            Err(Error::Outside(_))
        ));

        // Duplicate entry via `././/` path normalization
        let mut dup_dot = build_zip(&[
            ("plugin.video.sec/addon.xml", xml),
            ("plugin.video.sec/QQ/R/addon.xml", xml),
        ]);
        while let Some(p) = find_subslice(&dup_dot, b"QQ/R/addon.xml") {
            dup_dot[p..p + 14].copy_from_slice(b"././/addon.xml");
        }
        assert!(matches!(
            unpack(dup_dot, "plugin.video.sec", Some("1.0.0")),
            Err(Error::Duplicate(ref rel)) if rel == "addon.xml"
        ));

        // Pre-auth NotPromised check rejects mismatched version before extracting corrupt payload
        let mut preauth = build_zip(&[
            ("plugin.video.sec/addon.xml", xml),
            ("plugin.video.sec/corrupt.bin", b"0123456789abcdef"),
        ]);
        // Corrupt the second entry's Local File Header signature; pre-auth check must still
        // verify addon.xml first and fail with NotPromised without touching corrupt.bin.
        let p = find_subslice(&preauth[4..], b"PK\x03\x04").unwrap();
        preauth[4 + p] ^= 0xff;
        assert!(matches!(
            unpack(preauth, "plugin.video.sec", Some("9.9.9")),
            Err(Error::NotPromised { .. })
        ));

        // Unsafe `id` argument rejected before opening
        let valid = build_zip(&[("plugin.video.sec/addon.xml", xml)]);
        assert!(matches!(unpack(valid.clone(), "../evil", None), Err(Error::Outside(_))));
        assert!(matches!(unpack(valid.clone(), "", None), Err(Error::Outside(_))));

        // Truncated zip rejected cleanly without panic
        let truncated = valid[..valid.len() / 2].to_vec();
        assert!(matches!(
            unpack(truncated, "plugin.video.sec", Some("1.0.0")),
            Err(Error::Archive(_))
        ));
    }

    #[test]
    fn rejects_case_insensitive_duplicates_control_chars_trailing_dots_and_file_dir_collisions() {
        let xml = br#"<addon id="plugin.video.case" version="1.0.0" name="C"><extension point="xbmc.python.pluginsource" library="a.py"/></addon>"#;

        // Case-insensitive duplicate: addon.xml + ADDON.XML
        let dup_xml = build_zip(&[
            ("plugin.video.case/addon.xml", xml),
            ("plugin.video.case/ADDON.XML", xml),
        ]);
        assert!(matches!(
            unpack(dup_xml, "plugin.video.case", Some("1.0.0")),
            Err(Error::Duplicate(_))
        ));

        // Case-insensitive duplicate on ordinary files preserves case for valid single entries
        let dup_py = build_zip(&[
            ("plugin.video.case/addon.xml", xml),
            ("plugin.video.case/Foo.py", b"1"),
            ("plugin.video.case/foo.PY", b"2"),
        ]);
        assert!(matches!(
            unpack(dup_py, "plugin.video.case", Some("1.0.0")),
            Err(Error::Duplicate(_))
        ));

        let mixed_case_valid = build_zip(&[
            ("plugin.video.case/addon.xml", xml),
            ("plugin.video.case/Lib/ModA.py", b"ok"),
        ]);
        let pkg = unpack(mixed_case_valid, "plugin.video.case", Some("1.0.0")).unwrap();
        assert!(pkg.files.iter().any(|(p, _)| p == "Lib/ModA.py"));

        // Control chars and trailing dot/space rejected in id and relative entry paths
        let valid = build_zip(&[("plugin.video.case/addon.xml", xml)]);
        for bad_id in ["foo\tbar", "foo\nbar", "foo\rbar", "foo.", "foo "] {
            assert!(
                matches!(unpack(valid.clone(), bad_id, None), Err(Error::Outside(_))),
                "expected Outside for id {bad_id:?}"
            );
        }

        for bad_name in [
            "plugin.video.case/foo\tbar",
            "plugin.video.case/foo\nbar",
            "plugin.video.case/foo.",
            "plugin.video.case/foo ",
        ] {
            let z = build_zip(&[
                ("plugin.video.case/addon.xml", xml),
                (bad_name, b"x"),
            ]);
            assert!(
                matches!(unpack(z, "plugin.video.case", Some("1.0.0")), Err(Error::Outside(_))),
                "expected Outside for entry {bad_name:?}"
            );
        }

        // File-vs-descendant-empty-dir collision: `a/b` file vs `A/B/C/` dir (with `-` sibling in between)
        let mut b = ArchiveBuilder::new(OutputFormat::Zip);
        b.add_file("plugin.video.case/addon.xml", xml.len() as u64, 0, &xml[..]).unwrap();
        b.add_file("plugin.video.case/a/b", 1, 0, &b"1"[..]).unwrap();
        b.add_file("plugin.video.case/a/b-sibling", 1, 0, &b"2"[..]).unwrap();
        b.add_dir("plugin.video.case/A/B/C", 0).unwrap();
        let mut file_dir_zip = Vec::new();
        b.write(&mut file_dir_zip, &mut no_progress).unwrap();
        assert!(matches!(
            unpack(file_dir_zip, "plugin.video.case", Some("1.0.0")),
            Err(Error::Duplicate(_))
        ));
    }
}
