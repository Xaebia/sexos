//! Bit-exact parity, security/edge-case, and `--release` warmup benchmarks
//! for `sex-archive` hot paths (path sanitization, tar/USTAR/PAX, zip/zip_safe,
//! tar.gz, 7z multi-folder, and xz CRC64/SHA-256).

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use sex_archive::tar_ustar_pax::{
    compute_header_checksum, validate_safe_archive_path, validate_safe_symlink_target, TarBuilder,
    TarEntryKind, TarError, TarPolicy, TarReader,
};
use sex_archive::zip_safe::{ZipCompression, ZipError, ZipPolicy, ZipReader, ZipWriter};
use sex_archive::{
    no_progress, sanitize_path, Archive, ArchiveBuilder, Entry, Error, ExtractVisitor, Format,
    IoError, OutputFormat,
};

// ---------------------------------------------------------------- helpers

fn pseudo_data(seed: u32, len: usize) -> Vec<u8> {
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        if (i / 256) % 2 == 0 {
            out.push(b"The quick brown fox jumps over the lazy dog. 0123456789\n"[i % 56]);
        } else {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            out.push(x as u8);
        }
    }
    out
}

fn ref_sanitize_path(raw: &str) -> Result<String, Error> {
    if raw.contains('\0') || raw.starts_with('/') || raw.starts_with('\\') {
        return Err(Error::UnsafePath(raw.to_string()));
    }
    let mut out = String::new();
    let mut first = true;
    for c in raw.split(['/', '\\']) {
        if c.is_empty() || c == "." {
            continue;
        }
        if c.starts_with("..") && c[2..].bytes().all(|b| b == b'.' || b == b' ') {
            return Err(Error::UnsafePath(raw.to_string()));
        }
        let b = c.as_bytes();
        if first && b.len() >= 2 && b[1] == b':' && b[0].is_ascii_alphabetic() {
            return Err(Error::UnsafePath(raw.to_string()));
        }
        if !first {
            out.push('/');
        }
        out.push_str(c);
        first = false;
    }
    Ok(out)
}

fn ref_tar_checksum(h: &[u8; 512]) -> u32 {
    let mut sum = 0u32;
    for (i, &b) in h.iter().enumerate() {
        sum += if (148..156).contains(&i) { b' ' as u32 } else { b as u32 };
    }
    sum
}

fn ref_crc64_ecma182(data: &[u8]) -> u64 {
    const POLY: u64 = 0xC96C_5795_D787_0F42;
    let mut crc = !0u64;
    for &b in data {
        crc ^= b as u64;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ POLY } else { crc >> 1 };
        }
    }
    !crc
}

fn ref_sha256(data: &[u8]) -> [u8; 32] {
    const H0: [u32; 8] = [
        0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
        0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
    ];
    const K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5,
        0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
        0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3,
        0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
        0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc,
        0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
        0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
        0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
        0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13,
        0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
        0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3,
        0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
        0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5,
        0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
        0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208,
        0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
    ];
    let mut padded = data.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    let mut st = H0;
    for blk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([blk[i * 4], blk[i * 4 + 1], blk[i * 4 + 2], blk[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = st;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in st.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = [0u8; 32];
    for (i, w) in st.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }
    out
}

fn push_xz_varint(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

/// Build a valid `.xz` stream containing stored (uncompressed) LZMA2 chunks
/// with the given check type (`1` = CRC32, `4` = CRC64, `10` = SHA-256).
fn build_stored_xz(payload: &[u8], check_id: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 256);
    // Stream header (12 bytes)
    out.extend_from_slice(&[0xfd, b'7', b'z', b'X', b'Z', 0x00, 0x00, check_id]);
    let hdr_crc = crc32fast::hash(&out[6..8]);
    out.extend_from_slice(&hdr_crc.to_le_bytes());

    // Single block header (12 bytes): encoded size = 2 => (2+1)*4 = 12 bytes
    let block_start = out.len();
    let bh = [0x02u8, 0x00, 0x21, 0x01, 0x00, 0x00, 0x00, 0x00];
    out.extend_from_slice(&bh);
    out.extend_from_slice(&crc32fast::hash(&bh).to_le_bytes());

    // Stored LZMA2 chunks (max 65536 bytes each)
    let data_start = out.len();
    let mut first = true;
    for chunk in payload.chunks(65536) {
        let ctrl = if first { 0x01u8 } else { 0x02u8 };
        first = false;
        let len_minus_1 = (chunk.len() - 1) as u16;
        out.push(ctrl);
        out.extend_from_slice(&len_minus_1.to_be_bytes());
        out.extend_from_slice(chunk);
    }
    out.push(0x00); // LZMA2 end-of-payload marker
    let compressed_len = out.len() - data_start;

    // Block padding to 4-byte boundary
    while (out.len() - data_start) % 4 != 0 {
        out.push(0);
    }

    // Check field
    let check_len = match check_id {
        1 => {
            out.extend_from_slice(&crc32fast::hash(payload).to_le_bytes());
            4usize
        }
        4 => {
            out.extend_from_slice(&ref_crc64_ecma182(payload).to_le_bytes());
            8usize
        }
        10 => {
            out.extend_from_slice(&ref_sha256(payload));
            32usize
        }
        _ => panic!("unsupported check_id"),
    };

    let unpadded = (12 + compressed_len + check_len) as u64;
    let _ = block_start;

    // Index
    let idx_start = out.len();
    out.push(0x00); // indicator
    push_xz_varint(1, &mut out); // 1 record
    push_xz_varint(unpadded, &mut out);
    push_xz_varint(payload.len() as u64, &mut out);
    while (out.len() - idx_start) % 4 != 0 {
        out.push(0);
    }
    let idx_crc = crc32fast::hash(&out[idx_start..]);
    out.extend_from_slice(&idx_crc.to_le_bytes());
    let idx_size = out.len() - idx_start;

    // Stream footer (12 bytes)
    let back_size = ((idx_size / 4) - 1) as u32;
    let mut foot_body = [0u8; 6];
    foot_body[0..4].copy_from_slice(&back_size.to_le_bytes());
    foot_body[4] = 0x00;
    foot_body[5] = check_id;
    out.extend_from_slice(&crc32fast::hash(&foot_body).to_le_bytes());
    out.extend_from_slice(&foot_body);
    out.extend_from_slice(b"YZ");
    out
}

fn sevenz_varint(v: u64, out: &mut Vec<u8>) {
    if v < 0x80 {
        out.push(v as u8);
        return;
    }
    for k in 1..=7u32 {
        if v < (1u64 << (7 * (k + 1))) {
            let first = (0xffu8 << (8 - k)) | ((v >> (8 * k)) as u8);
            out.push(first);
            for j in 0..k {
                out.push(((v >> (8 * j)) & 0xff) as u8);
            }
            return;
        }
    }
    out.push(0xff);
    out.extend_from_slice(&v.to_le_bytes());
}

/// Build a valid multi-folder 7z archive using Copy coder (1 file per folder).
fn build_multifolder_7z(files: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut packed = Vec::new();
    for (_, data) in files {
        packed.extend_from_slice(data);
    }
    let nf = files.len();

    let mut h = Vec::new();
    h.push(0x01); // Header
    h.push(0x04); // MainStreamsInfo
    // PackInfo
    h.push(0x06);
    sevenz_varint(0, &mut h);
    sevenz_varint(nf as u64, &mut h);
    h.push(0x09); // PackSizes
    for (_, data) in files {
        sevenz_varint(data.len() as u64, &mut h);
    }
    h.push(0x00);
    // UnpackInfo
    h.push(0x07);
    h.push(0x0B); // Folder
    sevenz_varint(nf as u64, &mut h);
    h.push(0x00); // internal
    for _ in 0..nf {
        sevenz_varint(1, &mut h); // 1 coder
        h.push(0x01); // id len 1
        h.push(0x00); // Copy coder
    }
    h.push(0x0C); // CodersUnpackSize
    for (_, data) in files {
        sevenz_varint(data.len() as u64, &mut h);
    }
    h.push(0x0A); // Folder CRCs
    h.push(0x01); // all defined
    for (_, data) in files {
        h.extend_from_slice(&crc32fast::hash(data).to_le_bytes());
    }
    h.push(0x00); // end UnpackInfo
    h.push(0x00); // end MainStreamsInfo

    // FilesInfo
    h.push(0x05);
    sevenz_varint(nf as u64, &mut h);
    let mut name_bytes = Vec::new();
    name_bytes.push(0x00);
    for (name, _) in files {
        for u in name.encode_utf16() {
            name_bytes.extend_from_slice(&u.to_le_bytes());
        }
        name_bytes.extend_from_slice(&0u16.to_le_bytes());
    }
    h.push(0x11); // Names
    sevenz_varint(name_bytes.len() as u64, &mut h);
    h.extend_from_slice(&name_bytes);
    h.push(0x00); // end FilesInfo
    h.push(0x00); // end Header

    let mut out = vec![0u8; 32];
    out.extend_from_slice(&packed);
    let hdr_off = packed.len() as u64;
    out.extend_from_slice(&h);
    let hdr_crc = crc32fast::hash(&h);
    let mut sh_tail = [0u8; 20];
    sh_tail[0..8].copy_from_slice(&hdr_off.to_le_bytes());
    sh_tail[8..16].copy_from_slice(&(h.len() as u64).to_le_bytes());
    sh_tail[16..20].copy_from_slice(&hdr_crc.to_le_bytes());
    let sh_crc = crc32fast::hash(&sh_tail);
    out[0..6].copy_from_slice(&[b'7', b'z', 0xbc, 0xaf, 0x27, 0x1c]);
    out[6] = 0;
    out[7] = 4;
    out[8..12].copy_from_slice(&sh_crc.to_le_bytes());
    out[12..32].copy_from_slice(&sh_tail);
    out
}

fn build_raw_tar_with_hardlinks(num_files: usize, num_hardlinks: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity((num_files + num_hardlinks) * 1024);
    let payload = b"hardlink target content payload 0123456789abcdef";
    let push_hdr = |out: &mut Vec<u8>, name: &str, size: usize, typeflag: u8, link: &str| {
        let mut h = [0u8; 512];
        h[..name.len()].copy_from_slice(name.as_bytes());
        h[100..107].copy_from_slice(b"0000644");
        h[124..135].copy_from_slice(format!("{size:011o}").as_bytes());
        h[136..147].copy_from_slice(b"00000000000");
        h[156] = typeflag;
        h[157..157 + link.len()].copy_from_slice(link.as_bytes());
        h[257..263].copy_from_slice(b"ustar\0");
        h[263..265].copy_from_slice(b"00");
        h[148..156].copy_from_slice(b"        ");
        let sum = ref_tar_checksum(&h);
        h[148..155].copy_from_slice(format!("{sum:06o}\0").as_bytes());
        out.extend_from_slice(&h);
    };
    for i in 0..num_files {
        let name = format!("dir_{:02}/file_{:04}.txt", i % 16, i);
        push_hdr(&mut out, &name, payload.len(), b'0', "");
        out.extend_from_slice(payload);
        out.resize(out.len().div_ceil(512) * 512, 0);
    }
    for i in 0..num_hardlinks {
        let target = format!("dir_{:02}/file_{:04}.txt", i % 16, i % num_files);
        let name = format!("links/hl_{:04}.txt", i);
        push_hdr(&mut out, &name, 0, b'1', &target);
    }
    out.resize(out.len() + 1024, 0);
    out
}

#[derive(Default)]
struct CountingVisitor {
    files: usize,
    bytes: u64,
    checksum: u32,
}

impl ExtractVisitor for CountingVisitor {
    fn begin(&mut self, _entry: &Entry, _path: &str) -> bool {
        self.files += 1;
        true
    }
    fn data(&mut self, bytes: &[u8]) -> Result<(), IoError> {
        self.bytes += bytes.len() as u64;
        self.checksum ^= crc32fast::hash(bytes);
        Ok(())
    }
    fn end(&mut self, _entry: &Entry) -> Result<(), IoError> {
        Ok(())
    }
}

// ---------------------------------------------------------------- parity tests

#[test]
fn parity_sanitize_path_and_validators() {
    let cases = [
        "",
        ".",
        "./",
        r".\",
        "a",
        "a/b/c.txt",
        "a/b/c/",
        "./a//b/./c",
        r"a\b\c.txt",
        r"a\b/",
        r".\a/.\b\c",
        "dir/sub/ünïcödé ☃.txt",
        "..hidden",
        "a/..hidden/b",
        "foo...",
        "Makefile.",
        "a/C:/not_first_drive",
        "../a",
        "a/../b",
        "a/..",
        "..",
        ".. ",
        ".. .",
        "...",
        "a/.. /b",
        "a/.../b",
        "/abs/path",
        r"\unc\path",
        r"\\?\C:\win",
        "C:/win",
        r"C:\win",
        "z:rel",
        "./C:/win",
        "a\0b",
        "a/b/c\0",
        "clean/deep/path/without/any/special/chars/file_0123456789.rs",
    ];
    for raw in cases {
        assert_eq!(sanitize_path(raw), ref_sanitize_path(raw), "sanitize_path mismatch for {raw:?}");
    }

    // tar_ustar_pax validators parity
    assert_eq!(validate_safe_archive_path("./a//b/./c").unwrap(), "a/b/c");
    assert_eq!(validate_safe_archive_path("clean/path/file.txt").unwrap(), "clean/path/file.txt");
    assert!(matches!(validate_safe_archive_path(""), Err(TarError::UnsafePath(_))));
    assert!(matches!(validate_safe_archive_path("./"), Err(TarError::UnsafePath(_))));
    assert!(matches!(validate_safe_archive_path("a/../b"), Err(TarError::UnsafePath(_))));
    assert!(matches!(validate_safe_archive_path("C:evil"), Err(TarError::UnsafePath(_))));
    assert!(matches!(validate_safe_archive_path("a\0b"), Err(TarError::UnsafePath(_))));

    assert!(validate_safe_symlink_target("dir/link", "sub/target").is_ok());
    assert!(validate_safe_symlink_target("dir/link", ".").is_ok());
    assert!(validate_safe_symlink_target("dir/link", "../escape").is_err());
    assert!(validate_safe_symlink_target("dir/link", "/abs").is_err());
    assert!(validate_safe_symlink_target("dir/link", r"C:\win").is_err());
    assert!(validate_safe_symlink_target("../bad", "ok").is_err());
}

#[test]
fn parity_tar_header_checksum_swar() {
    let mut rng = 0x1234_5678_9abc_def0u64;
    for case in 0..256 {
        let mut hdr = [0u8; 512];
        match case {
            0 => {}
            1 => hdr.fill(0xff),
            2 => hdr.fill(0x80),
            3 => hdr.fill(0x7f),
            _ => {
                for b in &mut hdr {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    *b = rng as u8;
                }
            }
        }
        assert_eq!(compute_header_checksum(&hdr), ref_tar_checksum(&hdr), "case {case}");
    }

    // Legacy signed checksum acceptance in Archive::open (bytes >= 0x80).
    let mut h = [0u8; 512];
    h[0..4].copy_from_slice(&[0xc3, 0xa9, b'.', b't']); // "é.t"
    h[100..107].copy_from_slice(b"0000644");
    h[124..135].copy_from_slice(b"00000000000");
    h[136..147].copy_from_slice(b"00000000000");
    h[156] = b'0';
    h[257..263].copy_from_slice(b"ustar\0");
    h[263..265].copy_from_slice(b"00");
    h[148..156].copy_from_slice(b"        ");
    let signed: i64 = h.iter().map(|&b| b as i8 as i64).sum();
    h[148..155].copy_from_slice(format!("{:06o}\0", signed as u64).as_bytes());
    let mut tar = Vec::from(h);
    tar.resize(1536, 0);
    let a = Archive::open(tar).unwrap();
    assert_eq!(a.entries().len(), 1);
    assert_eq!(a.entries()[0].path, "é.t");
}

#[test]
fn parity_all_archive_formats_and_index_lookup() {
    let long_ustar = format!("{}/{}", "d".repeat(110), "f".repeat(80));
    let long_pax = format!("{}{}.bin", "seg/".repeat(45), "p".repeat(140));
    let items: Vec<(String, Vec<u8>)> = vec![
        ("alpha.txt".into(), b"first version".to_vec()),
        ("alpha.txt".into(), b"second version (last wins)".to_vec()),
        ("empty.dat".into(), Vec::new()),
        ("sub/nested/data.bin".into(), pseudo_data(7, 80_000)),
        ("sub/ünïcödé_🎉.txt".into(), "hello 🎉\n".as_bytes().to_vec()),
        (long_ustar, pseudo_data(11, 4_096)),
        (long_pax, pseudo_data(19, 12_345)),
    ];

    for (out_fmt, expect_fmt) in [
        (OutputFormat::Zip, Format::Zip),
        (OutputFormat::Tar, Format::Tar),
        (OutputFormat::TarGz, Format::TarGz),
        (OutputFormat::TarZst, Format::TarZst),
    ] {
        let mut b = ArchiveBuilder::new(out_fmt);
        b.add_dir("sub", 1_700_000_000).unwrap();
        for (p, d) in &items {
            b.add_file(p, d.len() as u64, 1_700_000_000, &d[..]).unwrap();
        }
        let mut buf = Vec::new();
        b.write(&mut buf, &mut no_progress).unwrap();

        let a = Archive::open(buf).unwrap();
        assert_eq!(a.format(), expect_fmt);

        // Verify find() returns the LAST matching entry (duplicate path semantics).
        let alpha_idx = a.find("alpha.txt").unwrap();
        let mut extracted_alpha = Vec::new();
        a.extract(alpha_idx, &mut extracted_alpha, &mut no_progress).unwrap();
        assert_eq!(extracted_alpha, b"second version (last wins)");
        assert!(a.find("does/not/exist").is_none());
        assert!(a.find("").is_none());

        // Verify list_dir ordering (dirs first, then byte order).
        let root = a.list_dir("").unwrap();
        let dirs_end = root.iter().take_while(|d| d.is_dir()).count();
        assert!(dirs_end >= 2);
        assert!(root[dirs_end..].iter().all(|d| !d.is_dir()));

        // Verify extract_all yields exact bytes for every unique key (last wins).
        let mut want: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        for (p, d) in &items {
            want.insert(p.clone(), d.clone());
        }
        struct MapVisitor {
            cur: Option<String>,
            map: BTreeMap<String, Vec<u8>>,
        }
        impl ExtractVisitor for MapVisitor {
            fn begin(&mut self, _e: &Entry, path: &str) -> bool {
                self.cur = Some(path.to_string());
                self.map.insert(path.to_string(), Vec::new());
                true
            }
            fn data(&mut self, b: &[u8]) -> Result<(), IoError> {
                self.map.get_mut(self.cur.as_ref().unwrap()).unwrap().extend_from_slice(b);
                Ok(())
            }
            fn end(&mut self, _e: &Entry) -> Result<(), IoError> {
                self.cur = None;
                Ok(())
            }
        }
        let mut mv = MapVisitor { cur: None, map: BTreeMap::new() };
        a.extract_all(&mut mv, &mut no_progress).unwrap();
        assert_eq!(mv.map, want, "extract_all mismatch for {out_fmt:?}");
    }
}

#[test]
fn parity_zip_safe_and_tar_ustar_pax_security_edge_cases() {
    // zip_safe round-trip across 100 mixed Stored/Deflate entries.
    let mut zw = ZipWriter::new();
    let mut expected = Vec::new();
    for i in 0..100 {
        let path = format!("dir_{}/file_{:03}.bin", i % 5, i);
        let data = pseudo_data(100 + i as u32, (i * 137) % 8192);
        let comp = if i % 2 == 0 { ZipCompression::Deflate } else { ZipCompression::Stored };
        zw.add_file(&path, &data, comp).unwrap();
        expected.push((path, data));
    }
    let zip_bytes = zw.finish();

    let zr = ZipReader::open(&zip_bytes).unwrap();
    let extracted = zr.extract_all().unwrap();
    assert_eq!(extracted.len(), expected.len());
    for ((entry, got), (want_path, want_data)) in extracted.iter().zip(&expected) {
        assert_eq!(&entry.path, want_path);
        assert_eq!(got, want_data);
    }

    // Also readable by main Archive::open.
    let arch = Archive::open(zip_bytes.clone()).unwrap();
    assert_eq!(arch.entries().len(), expected.len());
    for (i, (want_path, want_data)) in expected.iter().enumerate() {
        assert_eq!(arch.find(want_path), Some(i));
        let mut out = Vec::new();
        arch.extract(i, &mut out, &mut no_progress).unwrap();
        assert_eq!(&out, want_data);
    }

    // Zip bomb ratio guard still rejects high-ratio deflate.
    let mut zb = ZipWriter::new();
    zb.add_file("bomb.bin", &vec![0u8; 64 * 1024], ZipCompression::Deflate).unwrap();
    assert!(matches!(ZipReader::open(&zb.finish()), Err(ZipError::BombRatioExceeded { .. })));

    // TarBuilder / TarReader PAX + bomb policy + truncation guards.
    let mut tb = TarBuilder::new();
    let long_name = format!("{}/leaf.txt", "component_0123456789".repeat(15));
    tb.add_file(&long_name, b"pax_ok", 0o644, 1_700_000_000).unwrap();
    tb.add_dir("empty_dir", 0o755, 1_700_000_001).unwrap();
    tb.add_symlink("sym_link", "target/inside", 0o777, 1_700_000_002).unwrap();
    let tar_bytes = tb.finish();

    let entries = TarReader::new(&tar_bytes).read_all().unwrap();
    assert_eq!(entries.len(), 3);
    assert_eq!(entries[0].path, long_name);
    assert_eq!(entries[0].data, b"pax_ok");
    assert_eq!(entries[1].kind, TarEntryKind::Directory);
    assert_eq!(entries[2].link_target.as_deref(), Some("target/inside"));

    // Truncated tar header rejected.
    assert!(matches!(TarReader::new(&tar_bytes[..100]).read_all(), Err(TarError::UnexpectedEof)));
    // Tight bomb policy rejected.
    let tight = TarPolicy { max_entry_bytes: 4, max_total_bytes: 100, max_entries: 10 };
    assert!(matches!(
        TarReader::with_policy(&tar_bytes, tight).read_all(),
        Err(TarError::BombLimitExceeded { .. })
    ));
    // Custom ZipPolicy tight entry limit rejected.
    let tight_zip = ZipPolicy { max_ratio: 0, max_entry_bytes: 10, max_total_bytes: 100, max_entries: 1000 };
    assert!(matches!(
        ZipReader::open_with_policy(&zip_bytes, tight_zip),
        Err(ZipError::BombEntryTooLarge { .. })
    ));
}

#[test]
fn parity_sevenz_multifolder_utf16_and_xz_checksums() {
    // 7z with ASCII + non-ASCII + astral surrogate-pair UTF-16LE names across many folders.
    let files: Vec<(String, Vec<u8>)> = (0..64)
        .map(|i| {
            let name = match i % 4 {
                0 => format!("folder_{i:02}/ascii_file_{i}.txt"),
                1 => format!("folder_{i:02}/café_{i}.txt"),
                2 => format!("folder_{i:02}/rocket_🚀_{i}.bin"),
                _ => format!("deep/nested/path/item_{i:04}.dat"),
            };
            (name, pseudo_data(500 + i as u32, 128 + i * 17))
        })
        .collect();
    let sz_bytes = build_multifolder_7z(&files);
    let a = Archive::open(sz_bytes).unwrap();
    assert_eq!(a.format(), Format::SevenZ);
    assert_eq!(a.entries().len(), files.len());
    let mut got_map: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    struct MapV<'a>(&'a mut BTreeMap<String, Vec<u8>>, Option<String>);
    impl ExtractVisitor for MapV<'_> {
        fn begin(&mut self, _e: &Entry, p: &str) -> bool {
            self.1 = Some(p.to_string());
            self.0.insert(p.to_string(), Vec::new());
            true
        }
        fn data(&mut self, b: &[u8]) -> Result<(), IoError> {
            self.0.get_mut(self.1.as_ref().unwrap()).unwrap().extend_from_slice(b);
            Ok(())
        }
        fn end(&mut self, _e: &Entry) -> Result<(), IoError> {
            self.1 = None;
            Ok(())
        }
    }
    let mut mv = MapV(&mut got_map, None);
    a.extract_all(&mut mv, &mut no_progress).unwrap();
    for (name, data) in &files {
        assert_eq!(got_map.get(name), Some(data), "7z mismatch for {name}");
    }

    // XZ CRC32 / CRC64 / SHA-256 across padding boundaries + corruption detection.
    for len in [1usize, 7, 8, 9, 55, 56, 63, 64, 65, 127, 128, 129, 4097] {
        let payload = pseudo_data(len as u32, len);
        for check_id in [1u8, 4, 10] {
            let xz = build_stored_xz(&payload, check_id);
            let a = Archive::open(xz.as_slice()).unwrap();
            let mut out = Vec::new();
            a.extract(0, &mut out, &mut no_progress).unwrap();
            assert_eq!(out, payload, "xz check={check_id} len={len}");

            // 1-bit flip in payload must fail checksum (either during sniff on <512B
            // payloads or during extract on >=512B payloads).
            let mut bad = xz;
            bad[27] ^= 0x01;
            let res = Archive::open(bad.as_slice())
                .and_then(|a_bad| a_bad.extract(0, &mut Vec::new(), &mut no_progress));
            assert_eq!(res, Err(Error::Checksum), "xz corrupt check={check_id} len={len}");
        }
    }
}

// ---------------------------------------------------------------- benchmarks

#[test]
fn bench_archive_hot_paths() {
    // 1. sanitize_path: same-process BEFORE (verbatim baseline) vs AFTER
    let clean_paths: Vec<String> = (0..500)
        .map(|i| format!("crates/sex-archive/src/module_{:03}/sub_{:02}/file_{i}.rs", i % 64, i % 16))
        .collect();
    for p in &clean_paths {
        let _ = black_box(ref_sanitize_path(black_box(p)));
        let _ = black_box(sanitize_path(black_box(p)));
    }
    let t0 = Instant::now();
    let mut ref_ok = 0usize;
    for _ in 0..200 {
        for p in &clean_paths {
            if ref_sanitize_path(black_box(p)).is_ok() {
                ref_ok += 1;
            }
        }
    }
    let dt_sanitize_clean_before = t0.elapsed();
    let t0 = Instant::now();
    let mut opt_ok = 0usize;
    for _ in 0..200 {
        for p in &clean_paths {
            if sanitize_path(black_box(p)).is_ok() {
                opt_ok += 1;
            }
        }
    }
    let dt_sanitize_clean_after = t0.elapsed();
    assert_eq!(ref_ok, opt_ok);

    // 2. tar header checksum: same-process BEFORE (branched byte loop) vs AFTER (branchless SIMD)
    let hdr = [0x5Au8; 512];
    for _ in 0..2000 {
        black_box(ref_tar_checksum(black_box(&hdr)));
        black_box(compute_header_checksum(black_box(&hdr)));
    }
    let t0 = Instant::now();
    let mut csum_ref = 0u64;
    for _ in 0..100_000 {
        csum_ref = csum_ref.wrapping_add(ref_tar_checksum(black_box(&hdr)) as u64);
    }
    let dt_tar_csum_before = t0.elapsed();
    let t0 = Instant::now();
    let mut csum_opt = 0u64;
    for _ in 0..100_000 {
        csum_opt = csum_opt.wrapping_add(compute_header_checksum(black_box(&hdr)) as u64);
    }
    let dt_tar_csum_after = t0.elapsed();
    assert_eq!(csum_ref, csum_opt);

    // 3. TarBuilder + TarReader (2,000 files, USTAR + PAX)
    let tar_items: Vec<(String, Vec<u8>)> = (0..2_000)
        .map(|i| {
            let name = if i % 10 == 0 {
                format!("{}/pax_item_{i:04}.dat", "long_segment_0123456789".repeat(8))
            } else {
                format!("pkg/dir_{:02}/file_{i:04}.txt", i % 32)
            };
            (name, pseudo_data(i as u32, 256))
        })
        .collect();
    let build_tar_ustar = || {
        let mut tb = TarBuilder::new();
        for (p, d) in &tar_items {
            tb.add_file(p, d, 0o644, 1_700_000_000).unwrap();
        }
        tb.finish()
    };
    let sample_tar = black_box(build_tar_ustar());
    let _ = black_box(TarReader::new(&sample_tar).read_all().unwrap());
    let t0 = Instant::now();
    let built_tar = black_box(build_tar_ustar());
    let dt_tar_build = t0.elapsed();
    let t0 = Instant::now();
    let read_tar = black_box(TarReader::new(&built_tar).read_all().unwrap());
    let dt_tar_read = t0.elapsed();
    assert_eq!(read_tar.len(), 2_000);

    // 4. Archive::open + find (same-process O(N) vs O(1)) + extract_all on TAR with 2,000 files + 500 hardlinks
    let hl_tar = build_raw_tar_with_hardlinks(2_000, 500);
    let _ = black_box(Archive::open(hl_tar.as_slice()).unwrap());
    let t0 = Instant::now();
    let tar_arch = Archive::open(black_box(hl_tar.as_slice())).unwrap();
    let dt_arch_tar_open = t0.elapsed();

    let lookup_keys: Vec<String> = (0..2_000).map(|i| format!("dir_{:02}/file_{:04}.txt", i % 16, i)).collect();
    let entries_slice = tar_arch.entries();
    let t0 = Instant::now();
    let mut found_ref = 0usize;
    for k in &lookup_keys {
        let p = black_box(k.as_str()).trim_matches('/');
        found_ref += entries_slice.iter().rposition(|e| e.safe && e.path == p).unwrap();
    }
    let dt_arch_find_before = t0.elapsed();
    let t0 = Instant::now();
    let mut found_opt = 0usize;
    for k in &lookup_keys {
        found_opt += tar_arch.find(black_box(k)).unwrap();
    }
    let dt_arch_find_after = t0.elapsed();
    assert_eq!(found_ref, found_opt);

    let t0 = Instant::now();
    let mut tv = CountingVisitor::default();
    tar_arch.extract_all(&mut tv, &mut no_progress).unwrap();
    let dt_arch_tar_extract = t0.elapsed();
    assert_eq!(tv.files, 2_500);

    // 5. ArchiveBuilder::Zip (400 files, deflate)
    let zip_items: Vec<(String, Vec<u8>)> = (0..400)
        .map(|i| (format!("src/mod_{:02}/file_{i:04}.rs", i % 20), pseudo_data(1000 + i as u32, 1024)))
        .collect();
    let build_zip = || {
        let mut b = ArchiveBuilder::new(OutputFormat::Zip);
        for (p, d) in &zip_items {
            b.add_file(p, d.len() as u64, 1_700_000_000, &d[..]).unwrap();
        }
        let mut out = Vec::new();
        b.write(&mut out, &mut no_progress).unwrap();
        out
    };
    let _ = black_box(build_zip());
    let t0 = Instant::now();
    let zip_archive_bytes = black_box(build_zip());
    let dt_zip_write = t0.elapsed();

    // 6. Archive::open + extract_all on 400-file Deflate ZIP
    let _ = black_box(Archive::open(zip_archive_bytes.as_slice()).unwrap());
    let t0 = Instant::now();
    let za = Archive::open(black_box(zip_archive_bytes.as_slice())).unwrap();
    let dt_zip_open = t0.elapsed();
    let t0 = Instant::now();
    let mut zv = CountingVisitor::default();
    za.extract_all(&mut zv, &mut no_progress).unwrap();
    let dt_zip_extract = t0.elapsed();
    assert_eq!(zv.files, 400);

    // 7. zip_safe ZipWriter + ZipReader (400 files mixed Stored/Deflate)
    let build_zip_safe = || {
        let mut w = ZipWriter::new();
        for (i, (p, d)) in zip_items.iter().enumerate() {
            let c = if i % 2 == 0 { ZipCompression::Deflate } else { ZipCompression::Stored };
            w.add_file(p, d, c).unwrap();
        }
        w.finish()
    };
    let _ = black_box(build_zip_safe());
    let t0 = Instant::now();
    let zs_bytes = black_box(build_zip_safe());
    let dt_zipsafe_write = t0.elapsed();
    let t0 = Instant::now();
    let zr = ZipReader::open(black_box(&zs_bytes)).unwrap();
    let zres = black_box(zr.extract_all().unwrap());
    let dt_zipsafe_read = t0.elapsed();
    assert_eq!(zres.len(), 400);

    // 8. Archive::open + extract_all on TarGz (400 files)
    let mut tgz_builder = ArchiveBuilder::new(OutputFormat::TarGz);
    for (p, d) in &zip_items {
        tgz_builder.add_file(p, d.len() as u64, 1_700_000_000, &d[..]).unwrap();
    }
    let mut tgz_bytes = Vec::new();
    tgz_builder.write(&mut tgz_bytes, &mut no_progress).unwrap();
    let _ = black_box(Archive::open(tgz_bytes.as_slice()).unwrap());
    let t0 = Instant::now();
    let tgz_arch = Archive::open(black_box(tgz_bytes.as_slice())).unwrap();
    let dt_targz_open = t0.elapsed();
    let t0 = Instant::now();
    let mut tgv = CountingVisitor::default();
    tgz_arch.extract_all(&mut tgv, &mut no_progress).unwrap();
    let dt_targz_extract = t0.elapsed();
    assert_eq!(tgv.files, 400);

    // 9. Archive::open + extract_all on 600-folder 7z archive
    let sz_files: Vec<(String, Vec<u8>)> = (0..600)
        .map(|i| (format!("pkg_{:02}/item_{i:04}.bin", i % 16), pseudo_data(2000 + i as u32, 512)))
        .collect();
    let sz_bytes = build_multifolder_7z(&sz_files);
    let _ = black_box(Archive::open(sz_bytes.as_slice()).unwrap());
    let t0 = Instant::now();
    let sza = Archive::open(black_box(sz_bytes.as_slice())).unwrap();
    let dt_7z_open = t0.elapsed();
    let t0 = Instant::now();
    let mut szv = CountingVisitor::default();
    sza.extract_all(&mut szv, &mut no_progress).unwrap();
    let dt_7z_extract = t0.elapsed();
    assert_eq!(szv.files, 600);

    // 10. XZ decode 4 MiB stored-LZMA2 with SHA-256 and CRC64
    let xz_payload = pseudo_data(999, 4 * 1024 * 1024);
    let xz_sha = build_stored_xz(&xz_payload, 10);
    let xz_c64 = build_stored_xz(&xz_payload, 4);
    let mut sink = Vec::with_capacity(xz_payload.len());
    Archive::open(xz_sha.as_slice()).unwrap().extract(0, &mut sink, &mut no_progress).unwrap();
    sink.clear();
    let t0 = Instant::now();
    Archive::open(black_box(xz_sha.as_slice())).unwrap().extract(0, &mut sink, &mut no_progress).unwrap();
    let dt_xz_sha256 = t0.elapsed();
    assert_eq!(sink.len(), xz_payload.len());

    sink.clear();
    Archive::open(xz_c64.as_slice()).unwrap().extract(0, &mut sink, &mut no_progress).unwrap();
    sink.clear();
    let t0 = Instant::now();
    Archive::open(black_box(xz_c64.as_slice())).unwrap().extract(0, &mut sink, &mut no_progress).unwrap();
    let dt_xz_crc64 = t0.elapsed();
    assert_eq!(sink.len(), xz_payload.len());

    println!("\n=== sex-archive --release benchmark ===");
    println!(
        "  [1] sanitize_path clean (100k)         : {:>6.2} -> {:>6.2} ms ({:.2}x)",
        dt_sanitize_clean_before.as_secs_f64() * 1e3,
        dt_sanitize_clean_after.as_secs_f64() * 1e3,
        dt_sanitize_clean_before.as_secs_f64() / dt_sanitize_clean_after.as_secs_f64()
    );
    println!(
        "  [2] tar_checksum (100k x 512B)         : {:>6.2} -> {:>6.2} ms ({:.2}x)",
        dt_tar_csum_before.as_secs_f64() * 1e3,
        dt_tar_csum_after.as_secs_f64() * 1e3,
        dt_tar_csum_before.as_secs_f64() / dt_tar_csum_after.as_secs_f64()
    );
    println!("  [3a] TarBuilder (2k USTAR+PAX)         : {:>8.2} ms", dt_tar_build.as_secs_f64() * 1e3);
    println!("  [3b] TarReader (2k USTAR+PAX)          : {:>8.2} ms", dt_tar_read.as_secs_f64() * 1e3);
    println!("  [4a] Archive::open (2.5k TAR+HL)       : {:>8.2} ms", dt_arch_tar_open.as_secs_f64() * 1e3);
    println!(
        "  [4b] Archive::find (2k lookups/2.5k)   : {:>6.2} -> {:>6.2} ms ({:.2}x)",
        dt_arch_find_before.as_secs_f64() * 1e3,
        dt_arch_find_after.as_secs_f64() * 1e3,
        dt_arch_find_before.as_secs_f64() / dt_arch_find_after.as_secs_f64()
    );
    println!("  [4c] Archive::extract_all (2.5k TAR+HL): {:>8.2} ms", dt_arch_tar_extract.as_secs_f64() * 1e3);
    println!("  [5] ArchiveBuilder::Zip (400 deflate)  : {:>8.2} ms", dt_zip_write.as_secs_f64() * 1e3);
    println!("  [6a] Archive::open (400 ZIP)           : {:>8.2} ms", dt_zip_open.as_secs_f64() * 1e3);
    println!("  [6b] Archive::extract_all (400 ZIP)    : {:>8.2} ms", dt_zip_extract.as_secs_f64() * 1e3);
    println!("  [7a] zip_safe::ZipWriter (400 mixed)   : {:>8.2} ms", dt_zipsafe_write.as_secs_f64() * 1e3);
    println!("  [7b] zip_safe::ZipReader (400 mixed)   : {:>8.2} ms", dt_zipsafe_read.as_secs_f64() * 1e3);
    println!("  [8a] Archive::open (400 TarGz)         : {:>8.2} ms", dt_targz_open.as_secs_f64() * 1e3);
    println!("  [8b] Archive::extract_all (400 TarGz)  : {:>8.2} ms", dt_targz_extract.as_secs_f64() * 1e3);
    println!("  [9a] Archive::open (600-folder 7z)     : {:>8.2} ms", dt_7z_open.as_secs_f64() * 1e3);
    println!("  [9b] Archive::extract_all (600-fld 7z) : {:>8.2} ms", dt_7z_extract.as_secs_f64() * 1e3);
    println!("  [10a] XZ decode 4MiB (SHA-256)         : {:>8.2} ms", dt_xz_sha256.as_secs_f64() * 1e3);
    println!("  [10b] XZ decode 4MiB (CRC64)           : {:>8.2} ms", dt_xz_crc64.as_secs_f64() * 1e3);
}
