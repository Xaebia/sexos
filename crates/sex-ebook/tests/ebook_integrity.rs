// SPDX-License-Identifier: GPL-3.0-only
//! Fail-before / pass-after integrity, bounds, complexity, and EPUB safety tests.
use sex_ebook::zip::{self, crc32, Zip};
use sex_ebook::{open, Error, Format};

const EPUB: &[u8] = include_bytes!("tiny.epub");
const CBZ: &[u8] = include_bytes!("tiny.cbz");

struct ZipSpec<'a> {
    name: &'a str,
    method: u16,
    flags: u16,
    crc: u32,
    compressed: u32,
    size: u32,
    payload: &'a [u8],
    lfh_override: Option<LfhOverride<'a>>,
}

struct LfhOverride<'a> {
    name: Option<&'a [u8]>,
    flags: Option<u16>,
    method: Option<u16>,
    crc: Option<u32>,
    compressed: Option<u32>,
    size: Option<u32>,
    name_len: Option<u16>,
    extra_len: Option<u16>,
}

impl<'a> ZipSpec<'a> {
    fn stored(name: &'a str, payload: &'a [u8]) -> Self {
        let len = payload.len() as u32;
        Self {
            name,
            method: 0,
            flags: 0,
            crc: crc32(payload),
            compressed: len,
            size: len,
            payload,
            lfh_override: None,
        }
    }
}

fn build_zip(specs: &[ZipSpec<'_>]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    for s in specs {
        let at = out.len() as u32;
        let ov = s.lfh_override.as_ref();
        let l_name = ov.and_then(|o| o.name).unwrap_or(s.name.as_bytes());
        let l_flags = ov.and_then(|o| o.flags).unwrap_or(s.flags);
        let l_method = ov.and_then(|o| o.method).unwrap_or(s.method);
        let l_crc = ov.and_then(|o| o.crc).unwrap_or(s.crc);
        let l_comp = ov.and_then(|o| o.compressed).unwrap_or(s.compressed);
        let l_size = ov.and_then(|o| o.size).unwrap_or(s.size);
        let l_name_len = ov.and_then(|o| o.name_len).unwrap_or(l_name.len() as u16);
        let l_extra_len = ov.and_then(|o| o.extra_len).unwrap_or(0);

        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&l_flags.to_le_bytes());
        out.extend_from_slice(&l_method.to_le_bytes());
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(&l_crc.to_le_bytes());
        out.extend_from_slice(&l_comp.to_le_bytes());
        out.extend_from_slice(&l_size.to_le_bytes());
        out.extend_from_slice(&l_name_len.to_le_bytes());
        out.extend_from_slice(&l_extra_len.to_le_bytes());
        out.extend_from_slice(l_name);
        out.extend_from_slice(s.payload);

        let c_name = s.name.as_bytes();
        central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&s.flags.to_le_bytes());
        central.extend_from_slice(&s.method.to_le_bytes());
        central.extend_from_slice(&[0; 4]);
        central.extend_from_slice(&s.crc.to_le_bytes());
        central.extend_from_slice(&s.compressed.to_le_bytes());
        central.extend_from_slice(&s.size.to_le_bytes());
        central.extend_from_slice(&(c_name.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
        central.extend_from_slice(&at.to_le_bytes());
        central.extend_from_slice(c_name);
    }
    let dir_at = out.len() as u32;
    let n = specs.len() as u16;
    out.extend_from_slice(&central);
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&n.to_le_bytes());
    out.extend_from_slice(&n.to_le_bytes());
    out.extend_from_slice(&(central.len() as u32).to_le_bytes());
    out.extend_from_slice(&dir_at.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

fn raw_member_slice<'a>(archive: &'a [u8], name: &str) -> (usize, usize, u16, u32, u32, u32) {
    let z = Zip::open(archive).unwrap();
    let e = z.entry(name).unwrap();
    // Locate local header data start directly from tiny fixtures (extra_len == 0).
    let end = archive.windows(4).rposition(|w| w == b"PK\x05\x06").unwrap();
    let cd_off = u32::from_le_bytes(archive[end + 16..end + 20].try_into().unwrap()) as usize;
    let mut at = cd_off;
    for _ in 0..z.entries.len() {
        let nl = u16::from_le_bytes(archive[at + 28..at + 30].try_into().unwrap()) as usize;
        let el = u16::from_le_bytes(archive[at + 30..at + 32].try_into().unwrap()) as usize;
        let cl = u16::from_le_bytes(archive[at + 32..at + 34].try_into().unwrap()) as usize;
        let nm = &archive[at + 46..at + 46 + nl];
        if nm == name.as_bytes() {
            let local = u32::from_le_bytes(archive[at + 42..at + 46].try_into().unwrap()) as usize;
            let l_nl = u16::from_le_bytes(archive[local + 26..local + 28].try_into().unwrap()) as usize;
            let l_el = u16::from_le_bytes(archive[local + 28..local + 30].try_into().unwrap()) as usize;
            let start = local + 30 + l_nl + l_el;
            let comp = u32::from_le_bytes(archive[at + 20..at + 24].try_into().unwrap());
            let crc = u32::from_le_bytes(archive[at + 16..at + 20].try_into().unwrap());
            let method = u16::from_le_bytes(archive[at + 10..at + 12].try_into().unwrap());
            return (start, comp as usize, method, crc, comp, e.size as u32);
        }
        at += 46 + nl + el + cl;
    }
    panic!("missing {name}");
}

fn minimal_epub(container_xml: Option<&[u8]>, opf_path: &str, opf_xml: &[u8], extra_files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut specs = Vec::new();
    specs.push(ZipSpec::stored("mimetype", b"application/epub+zip"));
    if let Some(c) = container_xml {
        specs.push(ZipSpec::stored("META-INF/container.xml", c));
    }
    specs.push(ZipSpec::stored(opf_path, opf_xml));
    for (name, bytes) in extra_files {
        specs.push(ZipSpec::stored(name, bytes));
    }
    build_zip(&specs)
}

#[test]
fn crc32_reference_vectors_and_unaligned_slices() {
    fn ref_crc32(data: &[u8]) -> u32 {
        let mut c = 0xFFFF_FFFFu32;
        for &b in data {
            c ^= b as u32;
            for _ in 0..8 {
                c = if (c & 1) != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            }
        }
        !c
    }
    assert_eq!(crc32(b""), 0);
    assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    let buf: Vec<u8> = (0..80u8).map(|i| i.wrapping_mul(37).wrapping_add(11)).collect();
    for start in 0..9 {
        for end in start..buf.len() {
            assert_eq!(crc32(&buf[start..end]), ref_crc32(&buf[start..end]));
        }
    }
}

#[test]
fn stored_member_bit_flip_and_zero_crc_rejected() {
    let payload = b"Chapter text for CRC32 verification";
    let valid = build_zip(&[ZipSpec::stored("hello.txt", payload)]);
    assert_eq!(Zip::open(&valid).unwrap().read("hello.txt", 1024).unwrap(), payload);

    // Flip 1 bit inside the stored payload bytes.
    let mut flipped = valid.clone();
    let (start, _, _, _, _, _) = raw_member_slice(&valid, "hello.txt");
    flipped[start + 5] ^= 0x01;
    let z = Zip::open(&flipped).unwrap();
    assert_eq!(z.read("hello.txt", 1024), Err(zip::Error::Corrupt));

    // Zero CRC on non-empty stored payload must be rejected (no crc==0 bypass).
    let mut zero_crc = ZipSpec::stored("hello.txt", payload);
    zero_crc.crc = 0;
    let zero_zip = build_zip(&[zero_crc]);
    assert_eq!(Zip::open(&zero_zip).unwrap().read("hello.txt", 1024), Err(zip::Error::Corrupt));
}

#[test]
fn deflated_member_bit_flip_rejected() {
    // Flip 1 bit in CRC of a valid deflated entry (both CD & LFH) so deflate succeeds
    // to exact byte count and ONLY the CRC32 verification detects the mismatch.
    let mut mutated = EPUB.to_vec();
    let needle = 0xfc63_2af4u32.to_le_bytes(); // tiny.epub OEBPS/text/ch1.xhtml CRC
    let positions: Vec<usize> = mutated.windows(4).enumerate().filter_map(|(i, w)| (w == needle).then_some(i)).collect();
    assert_eq!(positions.len(), 2, "expected LFH + CD CRC occurrences");
    for pos in positions {
        mutated[pos] ^= 0x01;
    }
    let z = Zip::open(&mutated).unwrap();
    assert_eq!(z.read("OEBPS/text/ch1.xhtml", 1 << 20), Err(zip::Error::Corrupt));

    // Also flip a bit directly inside the compressed deflate bitstream.
    let mut bitflip = EPUB.to_vec();
    let (start, len, _, _, _, _) = raw_member_slice(EPUB, "OEBPS/text/ch1.xhtml");
    bitflip[start + len / 2] ^= 0x80;
    assert_eq!(Zip::open(&bitflip).unwrap().read("OEBPS/text/ch1.xhtml", 1 << 20), Err(zip::Error::Corrupt));
}

#[test]
fn truncated_and_oversized_stored_members_rejected() {
    let short_payload = b"short";
    // Stated size = 50, compressed = 5: previously truncated silently via raw[..e.size.min(raw.len())].
    let trunc = ZipSpec {
        name: "trunc.txt",
        method: 0,
        flags: 0,
        crc: crc32(short_payload),
        compressed: short_payload.len() as u32,
        size: 50,
        payload: short_payload,
        lfh_override: None,
    };
    let archive = build_zip(&[trunc]);
    assert_eq!(Zip::open(&archive).unwrap().read("trunc.txt", 1024), Err(zip::Error::Corrupt));

    // Stated compressed = 10, size = 5: must also reject as Corrupt.
    let long_payload = b"0123456789";
    let bloated = ZipSpec {
        name: "bloat.txt",
        method: 0,
        flags: 0,
        crc: crc32(&long_payload[..5]),
        compressed: 10,
        size: 5,
        payload: long_payload,
        lfh_override: None,
    };
    let archive2 = build_zip(&[bloated]);
    assert_eq!(Zip::open(&archive2).unwrap().read("bloat.txt", 1024), Err(zip::Error::Corrupt));
}

#[test]
fn lfh_vs_cd_mismatches_rejected() {
    let payload = b"header consistency check";
    let cases = [
        LfhOverride { name: Some(b"other.txt"), flags: None, method: None, crc: None, compressed: None, size: None, name_len: None, extra_len: None },
        LfhOverride { name: None, flags: Some(0x0002), method: None, crc: None, compressed: None, size: None, name_len: None, extra_len: None },
        LfhOverride { name: None, flags: None, method: Some(8), crc: None, compressed: None, size: None, name_len: None, extra_len: None },
        LfhOverride { name: None, flags: None, method: None, crc: Some(0xDEAD_BEEF), compressed: None, size: None, name_len: None, extra_len: None },
        LfhOverride { name: None, flags: None, method: None, crc: None, compressed: Some(1), size: None, name_len: None, extra_len: None },
        LfhOverride { name: None, flags: None, method: None, crc: None, compressed: None, size: Some(1), name_len: None, extra_len: None },
    ];
    for ov in cases {
        let mut s = ZipSpec::stored("entry.txt", payload);
        s.lfh_override = Some(ov);
        let z = build_zip(&[s]);
        assert_eq!(Zip::open(&z).unwrap().read("entry.txt", 1024), Err(zip::Error::Corrupt));
    }

    // Valid data-descriptor archive (flag 0x0008, LFH crc/sizes = 0, CD has true values) still works.
    let mut dd = ZipSpec::stored("dd.txt", payload);
    dd.flags = 0x0008;
    dd.lfh_override = Some(LfhOverride {
        name: None, flags: Some(0x0008), method: None, crc: Some(0), compressed: Some(0), size: Some(0), name_len: None, extra_len: None,
    });
    let dd_zip = build_zip(&[dd]);
    assert_eq!(Zip::open(&dd_zip).unwrap().read("dd.txt", 1024).unwrap(), payload);
}

#[test]
fn local_header_overflow_and_bounds_rejected() {
    let payload = b"abc";
    // LFH name_len + extra_len large/overflowing past archive end.
    let mut bad_lfh = ZipSpec::stored("x.txt", payload);
    bad_lfh.lfh_override = Some(LfhOverride {
        name: None, flags: None, method: None, crc: None, compressed: None, size: None,
        name_len: Some(u16::MAX),
        extra_len: Some(u16::MAX),
    });
    let z1 = build_zip(&[bad_lfh]);
    assert_eq!(Zip::open(&z1).unwrap().read("x.txt", 1024), Err(zip::Error::Damaged));

    // CD local offset near u32::MAX (would overflow local + 30 on 32-bit, out-of-bounds on 64-bit).
    let mut z2 = build_zip(&[ZipSpec::stored("x.txt", payload)]);
    let end = z2.windows(4).rposition(|w| w == b"PK\x05\x06").unwrap();
    let cd_off = u32::from_le_bytes(z2[end + 16..end + 20].try_into().unwrap()) as usize;
    z2[cd_off + 42..cd_off + 46].copy_from_slice(&0xFFFF_FFF0u32.to_le_bytes());
    assert_eq!(Zip::open(&z2).unwrap().read("x.txt", 1024), Err(zip::Error::Damaged));
}

#[test]
fn eocd_with_capacity_dos_rejected() {
    // Tiny 22-byte EOCD claiming 65535 entries must fail immediately without huge allocation.
    let mut eocd = Vec::new();
    eocd.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    eocd.extend_from_slice(&0u16.to_le_bytes());
    eocd.extend_from_slice(&0u16.to_le_bytes());
    eocd.extend_from_slice(&u16::MAX.to_le_bytes());
    eocd.extend_from_slice(&u16::MAX.to_le_bytes());
    eocd.extend_from_slice(&0u32.to_le_bytes());
    eocd.extend_from_slice(&0u32.to_le_bytes());
    eocd.extend_from_slice(&0u16.to_le_bytes());
    assert_eq!(Zip::open(&eocd).err(), Some(zip::Error::Damaged));

    // Even if cd_size pretends to be huge, cd_end > end rejects immediately.
    let mut forged_cd = eocd.clone();
    forged_cd[12..16].copy_from_slice(&(65535u32 * 46).to_le_bytes());
    assert_eq!(Zip::open(&forged_cd).err(), Some(zip::Error::Damaged));
}

#[test]
fn o1_lookup_matches_order_and_scales() {
    // Exact match beats case-insensitive match; first entry wins for case-insensitive lookup.
    let z_bytes = build_zip(&[
        ZipSpec::stored("Alpha.txt", b"first"),
        ZipSpec::stored("alpha.txt", b"second"),
        ZipSpec::stored("BETA.TXT", b"upper"),
    ]);
    let z = Zip::open(&z_bytes).unwrap();
    assert_eq!(z.read("Alpha.txt", 64).unwrap(), b"first");
    assert_eq!(z.read("alpha.txt", 64).unwrap(), b"second");
    assert_eq!(z.read("ALPHA.TXT", 64).unwrap(), b"first");
    assert_eq!(z.read("beta.txt", 64).unwrap(), b"upper");

    // 4,000 entries must open and resolve every entry quickly (no O(N^2) scan).
    let names: Vec<String> = (0..4000).map(|i| format!("dir/ch_{i:04}.xhtml")).collect();
    let specs: Vec<ZipSpec<'_>> = names.iter().map(|n| ZipSpec::stored(n, b"<p>ok</p>")).collect();
    let big = build_zip(&specs);
    let start = std::time::Instant::now();
    let zb = Zip::open(&big).unwrap();
    for n in &names {
        assert!(zb.entry(n).is_some());
    }
    assert!(start.elapsed().as_secs() < 2, "took {:?}", start.elapsed());
}

#[test]
fn corrupt_and_missing_epub_chapters_propagate() {
    // 1. Deflated chapter bit-flipped in tiny.epub must fail instead of returning blank chapter.
    let mut corrupt_epub = EPUB.to_vec();
    let (start, len, _, _, _, _) = raw_member_slice(EPUB, "OEBPS/text/ch2.xhtml");
    corrupt_epub[start + len / 2] ^= 0x04;
    assert_eq!(open("corrupt.epub", &corrupt_epub), Err(Error::Zip(zip::Error::Corrupt)));

    // 2. Stored chapter with bad CRC in synthetic EPUB must fail instead of returning blank chapter.
    let container = br#"<container><rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>"#;
    let opf = br#"<package><metadata><dc:title>T</dc:title></metadata><manifest><item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/><item id="c2" href="ch2.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="c1"/><itemref idref="c2"/></spine></package>"#;
    let ch1 = b"<p>Chapter 1</p>";
    let ch2 = b"<p>Chapter 2</p>";
    let mut bad_ch2 = ZipSpec::stored("OEBPS/ch2.xhtml", ch2);
    bad_ch2.crc ^= 1;
    let stored_corrupt = build_zip(&[
        ZipSpec::stored("mimetype", b"application/epub+zip"),
        ZipSpec::stored("META-INF/container.xml", container),
        ZipSpec::stored("OEBPS/content.opf", opf),
        ZipSpec::stored("OEBPS/ch1.xhtml", ch1),
        bad_ch2,
    ]);
    assert_eq!(open("bad.epub", &stored_corrupt), Err(Error::Zip(zip::Error::Corrupt)));

    // 3. Missing chapter referenced in spine must fail with Missing instead of blank Vec::new().
    let missing_ch2 = minimal_epub(Some(container), "OEBPS/content.opf", opf, &[("OEBPS/ch1.xhtml", ch1)]);
    assert_eq!(open("missing_ch.epub", &missing_ch2), Err(Error::Zip(zip::Error::Missing)));

    // 4. Corrupt nav.xhtml must propagate Corrupt instead of silently dropping the TOC.
    let opf_nav = br#"<package><metadata><dc:title>T</dc:title></metadata><manifest><item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/><item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="c1"/></spine></package>"#;
    let mut bad_nav = ZipSpec::stored("OEBPS/nav.xhtml", b"<html><body><nav><ol><li><a href=\"ch1.xhtml\">C1</a></li></ol></nav></body></html>");
    bad_nav.crc ^= 0x10;
    let corrupt_nav = build_zip(&[
        ZipSpec::stored("mimetype", b"application/epub+zip"),
        ZipSpec::stored("META-INF/container.xml", container),
        ZipSpec::stored("OEBPS/content.opf", opf_nav),
        ZipSpec::stored("OEBPS/ch1.xhtml", ch1),
        bad_nav,
    ]);
    assert_eq!(open("bad_nav.epub", &corrupt_nav), Err(Error::Zip(zip::Error::Corrupt)));
}

#[test]
fn epub_missing_container_and_path_traversal_rejected() {
    let opf = br#"<package><manifest><item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="c1"/></spine></package>"#;
    // Missing META-INF/container.xml (with mimetype present so open() routes to epub::read).
    let no_container = minimal_epub(None, "OEBPS/content.opf", opf, &[("OEBPS/ch1.xhtml", b"<p>hi</p>")]);
    assert_eq!(open("nocontainer.epub", &no_container), Err(Error::Zip(zip::Error::Missing)));
    let z = Zip::open(&no_container).unwrap();
    assert_eq!(sex_ebook::epub::read(&z), Err(Error::Zip(zip::Error::Missing)));

    // Traversal in container.xml full-path.
    let bad_containers: [&[u8]; 3] = [
        br#"<container><rootfiles><rootfile full-path="../OEBPS/content.opf"/></rootfiles></container>"#,
        br#"<container><rootfiles><rootfile full-path="/OEBPS/content.opf"/></rootfiles></container>"#,
        br#"<container><rootfiles><rootfile full-path="%2e%2e/OEBPS/content.opf"/></rootfiles></container>"#,
    ];
    for c in bad_containers {
        let epub = minimal_epub(Some(c), "OEBPS/content.opf", opf, &[("OEBPS/ch1.xhtml", b"<p>hi</p>")]);
        assert!(matches!(open("bad_root.epub", &epub), Err(Error::NotBook(_))));
    }

    // Traversal in manifest/spine hrefs (even when target file exists inside the ZIP).
    let container = br#"<container><rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>"#;
    let bad_hrefs = [
        "../secret.xhtml",
        "../../secret.xhtml",
        "/secret.xhtml",
        "/OEBPS/secret.xhtml",
        "%2e%2e/secret.xhtml",
        "%2fsecret.xhtml",
        "..\\secret.xhtml",
    ];
    for href in bad_hrefs {
        let bad_opf = format!(
            r#"<package><manifest><item id="c1" href="{href}" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="c1"/></spine></package>"#
        );
        let epub = minimal_epub(
            Some(container),
            "OEBPS/content.opf",
            bad_opf.as_bytes(),
            &[("secret.xhtml", b"<p>secret</p>"), ("OEBPS/secret.xhtml", b"<p>secret</p>")],
        );
        assert!(matches!(open("trav.epub", &epub), Err(Error::NotBook(_))), "href {href} was not rejected");
    }
}

#[test]
fn valid_epub_and_cbz_round_trip() {
    let epub = open("tiny.epub", EPUB).unwrap();
    assert_eq!(epub.format, Format::Epub);
    assert_eq!(epub.chapters.len(), 3);
    assert_eq!(epub.toc.len(), 3);

    // Valid EPUB with nav in a subdirectory using relative ../text/ch1.xhtml TOC href.
    let container = br#"<container><rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>"#;
    let opf = br#"<package><metadata><dc:title>RelNav</dc:title></metadata><manifest><item id="nav" href="nav/nav.xhtml" media-type="application/xhtml+xml" properties="nav"/><item id="c1" href="text/ch1.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="c1"/></spine></package>"#;
    let nav = br#"<html><body><nav epub:type="toc"><ol><li><a href="../text/ch1.xhtml">Start</a></li></ol></nav></body></html>"#;
    let ch1 = br#"<h1>Start</h1><p>Body</p>"#;
    let nested = minimal_epub(
        Some(container),
        "OEBPS/content.opf",
        opf,
        &[("OEBPS/nav/nav.xhtml", nav), ("OEBPS/text/ch1.xhtml", ch1)],
    );
    let nb = open("nested.epub", &nested).unwrap();
    assert_eq!(nb.toc.len(), 1);
    assert_eq!(nb.toc[0].label, "Start");

    // Valid CBZ round-trip including CRC verification on every page.
    let cbz = open("tiny.cbz", CBZ).unwrap();
    assert_eq!(cbz.format, Format::Cbz);
    assert_eq!(cbz.images.len(), 3);
    let z = Zip::open(CBZ).unwrap();
    for img_name in &cbz.images {
        assert!(!z.read(img_name, 1 << 20).unwrap().is_empty());
    }
}
