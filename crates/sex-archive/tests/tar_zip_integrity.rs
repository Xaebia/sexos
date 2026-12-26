//! Adversarial security, integrity, overflow, smuggling, and fuzz-like
//! edge-case tests covering `tar`, `zip`, `zip_safe`, and `sevenz`.

use sex_archive::zip_safe::{ZipCompression, ZipError, ZipReader, ZipWriter};
use sex_archive::{no_progress, Archive, EntryKind, Error};

// ---------------------------------------------------------------- helpers

fn tar_header_with_size(name: &str, size_field: &[u8; 12], typeflag: u8, linkname: &str) -> [u8; 512] {
    let mut h = [0u8; 512];
    let nb = name.as_bytes();
    h[..nb.len().min(100)].copy_from_slice(&nb[..nb.len().min(100)]);
    h[100..107].copy_from_slice(b"0000644");
    h[124..136].copy_from_slice(size_field);
    h[136..147].copy_from_slice(b"00000000000");
    h[156] = typeflag;
    let lb = linkname.as_bytes();
    h[157..157 + lb.len().min(100)].copy_from_slice(&lb[..lb.len().min(100)]);
    h[257..263].copy_from_slice(b"ustar\0");
    h[263..265].copy_from_slice(b"00");
    sign_tar_header(&mut h);
    h
}

fn tar_header(name: &str, size: usize, typeflag: u8, linkname: &str) -> [u8; 512] {
    let mut sz = [0u8; 12];
    sz[..11].copy_from_slice(format!("{size:011o}").as_bytes());
    tar_header_with_size(name, &sz, typeflag, linkname)
}

fn sign_tar_header(h: &mut [u8; 512]) {
    h[148..156].copy_from_slice(b"        ");
    let sum: u32 = h.iter().map(|&b| b as u32).sum();
    h[148..155].copy_from_slice(format!("{sum:06o}\0").as_bytes());
}

fn push_tar_entry(out: &mut Vec<u8>, name: &str, typeflag: u8, linkname: &str, data: &[u8]) {
    out.extend_from_slice(&tar_header(name, data.len(), typeflag, linkname));
    out.extend_from_slice(data);
    let rem = data.len() % 512;
    if rem != 0 {
        out.resize(out.len() + (512 - rem), 0);
    }
}

fn pax_record(key: &str, value: &str) -> Vec<u8> {
    let base = key.len() + value.len() + 3;
    let mut len = base + 1;
    loop {
        let digits = len.to_string().len();
        if base + digits == len {
            break;
        }
        len = base + digits;
    }
    format!("{len} {key}={value}\n").into_bytes()
}

fn finish_tar(mut out: Vec<u8>) -> Vec<u8> {
    out.resize(out.len() + 1024, 0);
    out
}

fn build_stored_zip(entries: &[(&str, &[u8], u16, u16, u32, u32)]) -> Vec<u8> {
    // (name, data, method, flags, attr, extra_local_offset_delta)
    let mut buf = Vec::new();
    let mut cd = Vec::new();
    for &(name, data, method, flags, attr, _) in entries {
        let lfh_off = buf.len() as u32;
        let crc = crc32fast::hash(data);
        let nb = name.as_bytes();
        // Local File Header
        buf.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        buf.extend_from_slice(&20u16.to_le_bytes());
        buf.extend_from_slice(&flags.to_le_bytes());
        buf.extend_from_slice(&method.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&crc.to_le_bytes());
        buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(nb);
        buf.extend_from_slice(data);

        // Central Directory Header
        cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        cd.extend_from_slice(&((3u16 << 8) | 20).to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&flags.to_le_bytes());
        cd.extend_from_slice(&method.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&attr.to_le_bytes());
        cd.extend_from_slice(&lfh_off.to_le_bytes());
        cd.extend_from_slice(nb);
    }
    let cd_off = buf.len() as u32;
    buf.extend_from_slice(&cd);
    let cd_size = cd.len() as u32;
    let count = entries.len() as u16;
    buf.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&count.to_le_bytes());
    buf.extend_from_slice(&count.to_le_bytes());
    buf.extend_from_slice(&cd_size.to_le_bytes());
    buf.extend_from_slice(&cd_off.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf
}

fn sevenz_varint(mut v: u64, out: &mut Vec<u8>) {
    if v < 0x80 {
        out.push(v as u8);
        return;
    }
    let mut bytes = [0u8; 8];
    let mut n = 0;
    while v > 0 {
        bytes[n] = (v & 0xff) as u8;
        v >>= 8;
        n += 1;
    }
    let mask = 0xffu8 << (8 - n);
    if n < 8 && (bytes[n - 1] & (0x80u8 >> n) == 0) {
        let first = (mask << 1) | bytes[n - 1];
        out.push(first);
        out.extend_from_slice(&bytes[..n - 1]);
    } else {
        out.push(mask);
        out.extend_from_slice(&bytes[..n]);
    }
}

fn build_7z(packed: &[u8], header: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; 32];
    out.extend_from_slice(packed);
    let hdr_off = packed.len() as u64;
    out.extend_from_slice(header);
    let hdr_crc = crc32fast::hash(header);
    let mut sh_tail = [0u8; 20];
    sh_tail[0..8].copy_from_slice(&hdr_off.to_le_bytes());
    sh_tail[8..16].copy_from_slice(&(header.len() as u64).to_le_bytes());
    sh_tail[16..20].copy_from_slice(&hdr_crc.to_le_bytes());
    let sh_crc = crc32fast::hash(&sh_tail);
    out[0..6].copy_from_slice(&[b'7', b'z', 0xbc, 0xaf, 0x27, 0x1c]);
    out[6] = 0;
    out[7] = 4;
    out[8..12].copy_from_slice(&sh_crc.to_le_bytes());
    out[12..32].copy_from_slice(&sh_tail);
    out
}

fn build_7z_copy_header(names: &[&str], file_data: &[&[u8]]) -> (Vec<u8>, Vec<u8>) {
    let mut packed = Vec::new();
    let mut sizes = Vec::new();
    let mut crcs = Vec::new();
    for d in file_data {
        packed.extend_from_slice(d);
        sizes.push(d.len() as u64);
        crcs.push(crc32fast::hash(d));
    }
    let total: u64 = sizes.iter().sum();

    let mut h = Vec::new();
    h.push(0x01); // Header
    h.push(0x04); // MainStreamsInfo
    // PackInfo
    h.push(0x06);
    sevenz_varint(0, &mut h); // pack_pos
    sevenz_varint(1, &mut h); // num_pack_streams
    h.push(0x09); // sizes
    sevenz_varint(total, &mut h);
    h.push(0x00); // end PackInfo
    // UnpackInfo
    h.push(0x07);
    h.push(0x0B); // Folder
    sevenz_varint(1, &mut h); // 1 folder
    h.push(0x00); // internal
    sevenz_varint(1, &mut h); // 1 coder
    h.push(0x01); // id len = 1, simple
    h.push(0x00); // Copy coder
    h.push(0x0C); // CodersUnpackSize
    sevenz_varint(total, &mut h);
    h.push(0x00); // end UnpackInfo
    // SubStreamsInfo
    h.push(0x08);
    h.push(0x0D); // NumUnpackStream
    sevenz_varint(file_data.len() as u64, &mut h);
    if file_data.len() > 1 {
        h.push(0x09); // Size
        for &s in &sizes[..sizes.len() - 1] {
            sevenz_varint(s, &mut h);
        }
    }
    h.push(0x0A); // CRC
    h.push(0x01); // all defined
    for &c in &crcs {
        h.extend_from_slice(&c.to_le_bytes());
    }
    h.push(0x00); // end SubStreamsInfo
    h.push(0x00); // end MainStreamsInfo

    // FilesInfo
    h.push(0x05);
    sevenz_varint(names.len() as u64, &mut h);
    let mut name_bytes = Vec::new();
    name_bytes.push(0x00); // internal
    for n in names {
        for u in n.encode_utf16() {
            name_bytes.extend_from_slice(&u.to_le_bytes());
        }
        name_bytes.extend_from_slice(&0u16.to_le_bytes());
    }
    h.push(0x11); // Names
    sevenz_varint(name_bytes.len() as u64, &mut h);
    h.extend_from_slice(&name_bytes);
    h.push(0x00); // end FilesInfo
    h.push(0x00); // end Header
    (packed, h)
}

// ---------------------------------------------------------------- tar tests

#[test]
fn tar_backslash_and_drive_traversal_rejected() {
    let mut t = Vec::new();
    push_tar_entry(&mut t, r"..\..\evil.txt", b'0', "", b"pwn");
    push_tar_entry(&mut t, r"\Windows\win.ini", b'0', "", b"pwn");
    push_tar_entry(&mut t, r"C:\evil.txt", b'0', "", b"pwn");
    push_tar_entry(&mut t, r"sub\..\../escape.txt", b'0', "", b"pwn");
    push_tar_entry(&mut t, r"ok\safe.txt", b'0', "", b"ok");
    let a = Archive::open(finish_tar(t)).unwrap();
    for i in 0..4 {
        let e = &a.entries()[i];
        assert!(!e.safe, "expected unsafe for raw_path={:?}", e.raw_path);
        assert!(matches!(a.extract(i, &mut Vec::new(), &mut no_progress), Err(Error::UnsafePath(_))));
    }
    let ok = &a.entries()[4];
    assert!(ok.safe);
    assert_eq!(ok.path, "ok/safe.txt");
}

#[test]
fn tar_escaping_symlink_and_hardlink_marked_unsafe() {
    let mut t = Vec::new();
    push_tar_entry(&mut t, "good.txt", b'0', "", b"hello");
    push_tar_entry(&mut t, "bad_sym", b'2', "../../etc/passwd", b"");
    push_tar_entry(&mut t, "abs_sym", b'2', "/etc/shadow", b"");
    push_tar_entry(&mut t, "bad_hard", b'1', "../../etc/passwd", b"");
    push_tar_entry(&mut t, "win_hard", b'1', r"C:\Windows\System32\cmd.exe", b"");
    push_tar_entry(&mut t, "good_hard", b'1', "good.txt", b"");
    push_tar_entry(&mut t, "good_sym", b'2', "good.txt", b"");
    let a = Archive::open(finish_tar(t)).unwrap();
    assert!(a.entries()[0].safe);
    assert!(!a.entries()[1].safe, "bad_sym should be unsafe");
    assert!(!a.entries()[2].safe, "abs_sym should be unsafe");
    assert!(!a.entries()[3].safe, "bad_hard should be unsafe");
    assert!(!a.entries()[4].safe, "win_hard should be unsafe");
    assert!(matches!(a.extract(3, &mut Vec::new(), &mut no_progress), Err(Error::UnsafePath(_))));
    assert!(a.entries()[5].safe);
    assert!(a.entries()[6].safe);
    let mut v = Vec::new();
    a.extract(5, &mut v, &mut no_progress).unwrap();
    assert_eq!(v, b"hello");
}

#[test]
fn tar_gnu_longname_does_not_leak_past_pax_entry() {
    let mut t = Vec::new();
    let gnu_name = b"leaked_evil.txt\0";
    push_tar_entry(&mut t, "././@LongLink", b'L', "", gnu_name);
    let pax = pax_record("path", "first_pax.txt");
    push_tar_entry(&mut t, "PaxHeaders/first", b'x', "", &pax);
    push_tar_entry(&mut t, "placeholder1", b'0', "", b"one");
    push_tar_entry(&mut t, "second_real.txt", b'0', "", b"two");
    let a = Archive::open(finish_tar(t)).unwrap();
    assert_eq!(a.entries().len(), 2);
    assert_eq!(a.entries()[0].path, "first_pax.txt");
    assert_eq!(
        a.entries()[1].path,
        "second_real.txt",
        "stale GNU longname leaked onto next entry!"
    );
}

#[test]
fn tar_base256_negative_and_size_overflow_rejected() {
    // 1. Exact u64::MAX positive base-256 size causing `size + pad(size)` overflow.
    let mut max_size = [0u8; 12];
    max_size[0] = 0x80;
    max_size[4..12].fill(0xff);
    let mut t = Vec::new();
    t.extend_from_slice(&tar_header_with_size("overflow.bin", &max_size, b'0', ""));
    assert!(Archive::open(finish_tar(t)).is_err());

    // 2. Negative base-256 size (sign bit 0x40 set, e.g., 0xc0).
    let mut neg_size = [0u8; 12];
    neg_size[0] = 0xc0;
    let mut t2 = Vec::new();
    t2.extend_from_slice(&tar_header_with_size("neg.bin", &neg_size, b'0', ""));
    assert!(Archive::open(finish_tar(t2)).is_err());

    // 3. Blank checksum field with negative signed byte sum == 0 must be rejected.
    let mut h = [0u8; 512];
    h[0] = b'a';
    // Fill checksum field with spaces (all blanks -> no octal digits).
    h[148..156].copy_from_slice(b"        ");
    // Place two 0x80 (-128) bytes so signed sum = 8*32 + 97 - 256 = 97; adjust to 0:
    // 8*32 = 256, 256 - 128 - 128 = 0.
    h[0] = 0x80;
    h[1] = 0x80;
    h[257..263].copy_from_slice(b"ustar\0");
    let mut t3 = Vec::new();
    t3.extend_from_slice(&h);
    assert!(Archive::open(finish_tar(t3)).is_err());
}

#[test]
fn tar_special_device_entry_not_extractable_and_skips_zero() {
    let mut t = Vec::new();
    // Device entry claiming non-zero size 512 in header; POSIX says 0 data blocks.
    let h = tar_header("dev/null", 512, b'3', "");
    t.extend_from_slice(&h);
    push_tar_entry(&mut t, "after.txt", b'0', "", b"ok");
    let a = Archive::open(finish_tar(t)).unwrap();
    assert_eq!(a.entries().len(), 2);
    assert_eq!(a.entries()[0].kind, EntryKind::Other);
    assert!(matches!(a.extract(0, &mut Vec::new(), &mut no_progress), Err(Error::NotAFile)));
    assert_eq!(a.entries()[1].path, "after.txt");
    let mut v = Vec::new();
    a.extract(1, &mut v, &mut no_progress).unwrap();
    assert_eq!(v, b"ok");
}

// ---------------------------------------------------------------- zip tests

#[test]
fn zip_local_header_mismatch_and_trailing_garbage_rejected() {
    // 1. Trailing garbage after EOCD comment must be rejected.
    let mut z = build_stored_zip(&[("a.txt", b"hello", 0, 0, 0, 0)]);
    z.extend_from_slice(b"TRAILING_JUNK");
    assert!(Archive::open(z).is_err(), "zip with trailing bytes after EOCD should be rejected");

    // 2. Local File Header method mismatch (CD says Stored 0, LFH says Deflate 8).
    let mut z2 = build_stored_zip(&[("a.txt", b"hello", 0, 0, 0, 0)]);
    z2[8..10].copy_from_slice(&8u16.to_le_bytes()); // mutate LFH method
    let a2 = Archive::open(z2).unwrap();
    assert!(a2.extract(0, &mut Vec::new(), &mut no_progress).is_err());

    // 3. Local File Header CRC mismatch when data descriptor flag (bit 3) is clear.
    let mut z3 = build_stored_zip(&[("a.txt", b"hello", 0, 0, 0, 0)]);
    z3[14] ^= 0xff; // mutate LFH crc
    let a3 = Archive::open(z3).unwrap();
    assert!(a3.extract(0, &mut Vec::new(), &mut no_progress).is_err());

    // 4. Local File Header encrypted flag set while CD says unencrypted.
    let mut z4 = build_stored_zip(&[("a.txt", b"hello", 0, 0, 0, 0)]);
    z4[6] |= 1; // set LFH encrypted flag
    let a4 = Archive::open(z4).unwrap();
    assert_eq!(a4.extract(0, &mut Vec::new(), &mut no_progress), Err(Error::Encrypted));
}

#[test]
fn zip_negative_cd_shift_rejected() {
    let mut z = build_stored_zip(&[("a.txt", b"hello", 0, 0, 0, 0)]);
    // Set EOCD cd_offset larger than actual cd_start -> negative shift.
    let eocd_off = z.len() - 22;
    let fake_cd_offset = 10_000u32;
    z[eocd_off + 16..eocd_off + 20].copy_from_slice(&fake_cd_offset.to_le_bytes());
    assert!(Archive::open(z).is_err(), "negative cd shift should be rejected");
}

#[test]
fn zip_deflate_lying_uncompressed_size_trailing_data_rejected() {
    // Compress 20 bytes, claim uncompressed_size = 5 with CRC32 of the first 5 bytes.
    let full = b"0123456789abcdefghij";
    let compressed = miniz_oxide::deflate::compress_to_vec(full, 6);
    let prefix_crc = crc32fast::hash(&full[..5]);
    let name = b"lie.txt";
    let mut buf = Vec::new();
    buf.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
    buf.extend_from_slice(&20u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&8u16.to_le_bytes()); // Deflate
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&prefix_crc.to_le_bytes());
    buf.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
    buf.extend_from_slice(&5u32.to_le_bytes());
    buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(name);
    buf.extend_from_slice(&compressed);

    let cd_off = buf.len() as u32;
    buf.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
    buf.extend_from_slice(&20u16.to_le_bytes());
    buf.extend_from_slice(&20u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&8u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&prefix_crc.to_le_bytes());
    buf.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
    buf.extend_from_slice(&5u32.to_le_bytes());
    buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(name);
    let cd_size = buf.len() as u32 - cd_off;

    buf.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&cd_size.to_le_bytes());
    buf.extend_from_slice(&cd_off.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());

    let a = Archive::open(buf).unwrap();
    assert!(
        a.extract(0, &mut Vec::new(), &mut no_progress).is_err(),
        "zip entry with trailing uncompressed bytes must be rejected"
    );
}

// ---------------------------------------------------------------- zip_safe tests

#[test]
fn zip_safe_rejects_cd_lfh_spoofing_and_lying_size() {
    let mut w = ZipWriter::new();
    w.add_file("good.txt", b"hello", ZipCompression::Stored).unwrap();
    let base = w.finish();

    // 1. Spoof LFH filename while keeping CD filename "good.txt" (same length: "evil.txt").
    let mut spoof_name = base.clone();
    spoof_name[30..38].copy_from_slice(b"evil.txt");
    let r = ZipReader::open(&spoof_name).unwrap();
    assert!(
        matches!(r.extract(0), Err(ZipError::InvalidArchive(_))),
        "zip_safe must reject CD vs LFH filename mismatch"
    );

    // 2. Spoof LFH method (Deflate 8 instead of Stored 0).
    let mut spoof_method = base.clone();
    spoof_method[8..10].copy_from_slice(&8u16.to_le_bytes());
    let r2 = ZipReader::open(&spoof_method).unwrap();
    assert!(
        matches!(r2.extract(0), Err(ZipError::InvalidArchive(_))),
        "zip_safe must reject CD vs LFH method mismatch"
    );

    // 3. Encrypted flag set in CDH.
    let mut enc = base.clone();
    let cdh_off = enc.windows(4).position(|x| x == b"PK\x01\x02").unwrap();
    enc[cdh_off + 8] |= 1;
    assert!(
        matches!(ZipReader::open(&enc), Err(ZipError::InvalidArchive(_))),
        "zip_safe must reject encrypted entries"
    );

    // 4. Lying uncompressed_size in deflate archive (20 bytes compressed, header claims 5).
    let full = b"0123456789abcdefghij";
    let compressed = miniz_oxide::deflate::compress_to_vec(full, 6);
    let full_crc = crc32fast::hash(full);
    let name = b"lie.txt";
    let mut buf = Vec::new();
    buf.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
    buf.extend_from_slice(&20u16.to_le_bytes());
    buf.extend_from_slice(&0x0800u16.to_le_bytes());
    buf.extend_from_slice(&8u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&full_crc.to_le_bytes());
    buf.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
    buf.extend_from_slice(&5u32.to_le_bytes()); // lying uncompressed size
    buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(name);
    buf.extend_from_slice(&compressed);

    let cd_off = buf.len() as u32;
    buf.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
    buf.extend_from_slice(&((3u16 << 8) | 20).to_le_bytes());
    buf.extend_from_slice(&20u16.to_le_bytes());
    buf.extend_from_slice(&0x0800u16.to_le_bytes());
    buf.extend_from_slice(&8u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&full_crc.to_le_bytes());
    buf.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
    buf.extend_from_slice(&5u32.to_le_bytes()); // lying uncompressed size
    buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(name);
    let cd_size = buf.len() as u32 - cd_off;

    buf.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&cd_size.to_le_bytes());
    buf.extend_from_slice(&cd_off.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());

    let r4 = ZipReader::open(&buf).unwrap();
    assert!(
        matches!(r4.extract(0), Err(ZipError::InvalidArchive(_))),
        "zip_safe must reject uncompressed_size mismatch"
    );
}

// ---------------------------------------------------------------- sevenz tests

#[test]
fn sevenz_backslash_traversal_rejected() {
    let (packed, header) = build_7z_copy_header(
        &[r"..\..\evil.txt", r"\abs.txt", r"C:\win.ini", "ok/file.txt"],
        &[b"x", b"y", b"z", b"ok"],
    );
    let archive = build_7z(&packed, &header);
    let a = Archive::open(archive).unwrap();
    for i in 0..3 {
        let e = &a.entries()[i];
        assert!(!e.safe, "7z entry should be unsafe: {:?}", e.raw_path);
        assert!(matches!(a.extract(i, &mut Vec::new(), &mut no_progress), Err(Error::UnsafePath(_))));
    }
    assert!(a.entries()[3].safe);
    let mut v = Vec::new();
    a.extract(3, &mut v, &mut no_progress).unwrap();
    assert_eq!(v, b"ok");
}

#[test]
fn sevenz_substreams_without_sizes_and_bad_empty_crc_rejected() {
    // 1. SubStreamsInfo declaring 100 substreams without Size (0x09) field.
    let mut h = Vec::new();
    h.push(0x01); // Header
    h.push(0x04); // MainStreamsInfo
    h.push(0x06); // PackInfo
    sevenz_varint(0, &mut h);
    sevenz_varint(1, &mut h);
    h.push(0x09);
    sevenz_varint(0, &mut h);
    h.push(0x00);
    h.push(0x07); // UnpackInfo
    h.push(0x0B);
    sevenz_varint(1, &mut h);
    h.push(0x00);
    sevenz_varint(1, &mut h);
    h.push(0x01);
    h.push(0x00); // Copy coder
    h.push(0x0C);
    sevenz_varint(0, &mut h);
    h.push(0x00);
    h.push(0x08); // SubStreamsInfo
    h.push(0x0D);
    sevenz_varint(100, &mut h); // >1 without 0x09 sizes!
    h.push(0x00); // end SubStreamsInfo
    h.push(0x00); // end MainStreamsInfo
    h.push(0x00); // end Header
    assert!(Archive::open(build_7z(&[], &h)).is_err(), "7z >1 substream without sizes must fail");

    // 2. Empty NextHeader (size == 0) with corrupt non-zero CRC.
    let mut bad_empty = vec![0u8; 32];
    bad_empty[0..6].copy_from_slice(&[b'7', b'z', 0xbc, 0xaf, 0x27, 0x1c]);
    bad_empty[6] = 0;
    bad_empty[7] = 4;
    let mut tail = [0u8; 20];
    tail[16..20].copy_from_slice(&0xdead_beefu32.to_le_bytes());
    let scrc = crc32fast::hash(&tail);
    bad_empty[8..12].copy_from_slice(&scrc.to_le_bytes());
    bad_empty[12..32].copy_from_slice(&tail);
    assert!(Archive::open(bad_empty).is_err(), "7z zero-size header with bad CRC must fail");
}

#[test]
fn sevenz_truncated_and_crafted_inputs_never_panic() {
    let (packed, header) = build_7z_copy_header(&["a.txt"], &[b"hello"]);
    let valid = build_7z(&packed, &header);
    for len in 0..valid.len() {
        let _ = Archive::open(&valid[..len]);
    }
    // Single-bit flips across header bytes must never panic.
    for i in 0..valid.len() {
        let mut flipped = valid.clone();
        flipped[i] ^= 0xff;
        if let Ok(a) = Archive::open(flipped) {
            for idx in 0..a.entries().len() {
                let _ = a.extract(idx, &mut Vec::new(), &mut no_progress);
            }
        }
    }
}

#[test]
fn sevenz_checksum_mismatch_rejected() {
    let (mut packed, header) = build_7z_copy_header(&["a.txt"], &[b"hello world"]);
    packed[0] ^= 0xff;
    let a = Archive::open(build_7z(&packed, &header)).unwrap();
    assert_eq!(a.extract(0, &mut Vec::new(), &mut no_progress), Err(Error::Checksum));
}

#[test]
fn fuzz_like_truncated_tar_and_zip_never_panic() {
    let mut t = Vec::new();
    push_tar_entry(&mut t, "a/b.txt", b'0', "", b"hello world");
    let valid_tar = finish_tar(t);
    for len in 0..valid_tar.len() {
        let _ = Archive::open(&valid_tar[..len]);
    }

    let valid_zip = build_stored_zip(&[("a/b.txt", b"hello world", 0, 0, 0, 0)]);
    for len in 0..valid_zip.len() {
        let _ = Archive::open(&valid_zip[..len]);
        let _ = ZipReader::open(&valid_zip[..len]);
    }
}

#[test]
fn tar_pax_plus_prefix_and_sevenz_duplicate_unpack_rejected() {
    // PAX size with leading '+' must be rejected.
    let mut t = Vec::new();
    let bad_pax = b"10 size=+5\n";
    push_tar_entry(&mut t, "PaxHeaders/x", b'x', "", bad_pax);
    push_tar_entry(&mut t, "f.txt", b'0', "", b"12345");
    assert!(Archive::open(finish_tar(t)).is_err());

    // 7z duplicate UnpackInfo (0x07) section must be rejected.
    let mut h = Vec::new();
    h.push(0x01); // Header
    h.push(0x04); // MainStreamsInfo
    for _ in 0..2 {
        h.push(0x07);
        h.push(0x0B);
        sevenz_varint(0, &mut h);
        h.push(0x00);
        h.push(0x0C);
        h.push(0x00);
    }
    h.push(0x00);
    h.push(0x00);
    assert!(Archive::open(build_7z(&[], &h)).is_err());
}

#[test]
fn sevenz_all_are_defined_invalid_flag_and_oversized_n_rejected() {
    // Helper: minimal 7z Header -> FilesInfo with n files and a single property block.
    let make_files_hdr = |n: u64, prop_id: u8, prop_data: &[u8]| -> Vec<u8> {
        let mut h = Vec::new();
        h.push(0x01); // Header
        h.push(0x05); // FilesInfo
        sevenz_varint(n, &mut h);
        h.push(prop_id);
        sevenz_varint(prop_data.len() as u64, &mut h);
        h.extend_from_slice(prop_data);
        h.push(0x00); // end FilesInfo
        h.push(0x00); // end Header
        h
    };

    // 1. AllAreDefined == 0x02 must be rejected in 0x14 (mtime) and 0x15 (attr).
    let h_mtime = make_files_hdr(1, 0x14, &[0x02, 0x00]);
    assert!(Archive::open(build_7z(&[], &h_mtime)).is_err(), "0x14 AllAreDefined=2 must fail");
    let h_attr = make_files_hdr(1, 0x15, &[0x02, 0x00]);
    assert!(Archive::open(build_7z(&[], &h_attr)).is_err(), "0x15 AllAreDefined=2 must fail");

    // 2. Oversized n in 0x14 / 0x15 with AllAreDefined=1 or 0 must fail cleanly without OOM.
    let h_big_all = make_files_hdr(100, 0x14, &[0x01, 0x00]);
    assert!(Archive::open(build_7z(&[], &h_big_all)).is_err(), "0x14 oversized AllAreDefined=1 must fail");

    // AllAreDefined=0 with valid packed bitset (100 bits = 13 bytes, all 0) and no streams -> rejected cleanly.
    let mut sparse_bits = vec![0x00]; // AllAreDefined = 0
    sparse_bits.resize(1 + 13, 0x00);
    sparse_bits.push(0x00); // internal
    let h_big_sparse = make_files_hdr(100, 0x14, &sparse_bits);
    assert!(Archive::open(build_7z(&[], &h_big_sparse)).is_err(), "0x14 oversized sparse n without streams must fail");

    // AllAreDefined=2 in 0x06 PackInfo digests must be rejected.
    let mut h_pack = Vec::new();
    h_pack.push(0x01);
    h_pack.push(0x04);
    h_pack.push(0x06);
    sevenz_varint(0, &mut h_pack);
    sevenz_varint(1, &mut h_pack);
    h_pack.push(0x0A); // digests
    h_pack.push(0x02); // invalid AllAreDefined
    h_pack.push(0x00);
    h_pack.push(0x00);
    h_pack.push(0x00);
    assert!(Archive::open(build_7z(&[], &h_pack)).is_err(), "0x06 AllAreDefined=2 must fail");
}

#[test]
fn zip_lfh_cd_filename_spoof_rejected_and_match_allowed() {
    // 1. Spoofed LFH filename ("evil.txt") vs CD ("good.txt"), same length.
    let mut z = build_stored_zip(&[("good.txt", b"hello", 0, 0, 0, 0)]);
    z[30..38].copy_from_slice(b"evil.txt");
    let a = Archive::open(z).unwrap();
    assert!(
        matches!(a.extract(0, &mut Vec::new(), &mut no_progress), Err(Error::Corrupt("local header filename mismatch"))),
        "zip.rs must reject LFH vs CD filename spoof"
    );

    // 2. Spoofed LFH traversal filename ("../../x") vs CD ("good123").
    let mut z2 = build_stored_zip(&[("good123", b"hello", 0, 0, 0, 0)]);
    z2[30..37].copy_from_slice(b"../../x");
    let a2 = Archive::open(z2).unwrap();
    assert!(
        matches!(a2.extract(0, &mut Vec::new(), &mut no_progress), Err(Error::Corrupt("local header filename mismatch"))),
        "zip.rs must reject LFH traversal spoof"
    );

    // 3. Matching entry extracts cleanly.
    let z3 = build_stored_zip(&[("good.txt", b"hello", 0, 0, 0, 0)]);
    let a3 = Archive::open(z3).unwrap();
    let mut out = Vec::new();
    a3.extract(0, &mut out, &mut no_progress).unwrap();
    assert_eq!(out, b"hello");
}

#[test]
fn zip64_eocd_overlap_rejected_and_literal_sentinel_handled() {
    // 1. Zip64 EOCD overlapping its locator must be rejected.
    let mut z = vec![0u8; 40];
    // Put a Z64 EOCD sig at offset 10 (ends at 66, overlapping locator at 20..40).
    z[10..14].copy_from_slice(&0x0606_4b50u32.to_le_bytes());
    z[14..22].copy_from_slice(&44u64.to_le_bytes());
    // Wait: locator sits at eocd_abs - 20 = 20..40. Put Z64 locator at 20..40 pointing to 10.
    z[20..24].copy_from_slice(&0x0706_4b50u32.to_le_bytes());
    z[28..36].copy_from_slice(&10u64.to_le_bytes());
    z[36..40].copy_from_slice(&1u32.to_le_bytes());
    // EOCD at 40..62.
    z.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    z.extend_from_slice(&0u32.to_le_bytes());
    z.extend_from_slice(&0xFFFFu16.to_le_bytes());
    z.extend_from_slice(&0xFFFFu16.to_le_bytes());
    z.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    z.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    z.extend_from_slice(&0u16.to_le_bytes());
    assert!(Archive::open(z).is_err(), "overlapping zip64 EOCD/locator must fail");

    // 2. Zip64 entry whose real 64-bit uncompressed_size == 0xFFFF_FFFF is accepted by open()
    //    (not rejected with "missing zip64 extra field").
    let name = b"big.bin";
    let mut extra = Vec::new();
    extra.extend_from_slice(&0x0001u16.to_le_bytes()); // zip64 extra id
    extra.extend_from_slice(&8u16.to_le_bytes()); // 1 u64 field
    extra.extend_from_slice(&0xFFFF_FFFFu64.to_le_bytes()); // literal 4 GiB - 1

    let mut cd = Vec::new();
    cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
    cd.extend_from_slice(&((3u16 << 8) | 63).to_le_bytes());
    cd.extend_from_slice(&45u16.to_le_bytes());
    cd.extend_from_slice(&0u16.to_le_bytes());
    cd.extend_from_slice(&8u16.to_le_bytes());
    cd.extend_from_slice(&0u32.to_le_bytes());
    cd.extend_from_slice(&0u32.to_le_bytes());
    cd.extend_from_slice(&0u32.to_le_bytes()); // csize = 0
    cd.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // usize sentinel
    cd.extend_from_slice(&(name.len() as u16).to_le_bytes());
    cd.extend_from_slice(&(extra.len() as u16).to_le_bytes());
    cd.extend_from_slice(&0u16.to_le_bytes());
    cd.extend_from_slice(&0u16.to_le_bytes());
    cd.extend_from_slice(&0u16.to_le_bytes());
    cd.extend_from_slice(&0u32.to_le_bytes());
    cd.extend_from_slice(&0u32.to_le_bytes()); // local offset = 0
    cd.extend_from_slice(name);
    cd.extend_from_slice(&extra);

    let mut buf = Vec::new();
    // Dummy LFH at 0.
    buf.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
    buf.extend_from_slice(&[0u8; 22]);
    buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(name);
    let cd_off = buf.len() as u32;
    buf.extend_from_slice(&cd);
    let cd_size = cd.len() as u32;
    buf.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&cd_size.to_le_bytes());
    buf.extend_from_slice(&cd_off.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());

    let a = Archive::open(buf).expect("literal 0xFFFF_FFFF in zip64 extra field must be accepted by open()");
    assert_eq!(a.entries()[0].size, 0xFFFF_FFFF);
}

#[test]
fn zip_safe_bit3_data_descriptor_flag_mismatch_rejected() {
    let mut w = ZipWriter::new();
    w.add_file("ok.txt", b"hello", ZipCompression::Stored).unwrap();
    let mut bad = w.finish();
    // Set bit 3 (0x08) on LFH while CD has bit 3 clear.
    bad[6] |= 0x08;
    let r = ZipReader::open(&bad).unwrap();
    assert!(
        matches!(r.extract(0), Err(ZipError::InvalidArchive(_))),
        "zip_safe must reject LFH bit-3 set when CD bit-3 is clear"
    );

    // Matching bit-3 set on both LFH and CD succeeds.
    let both = build_stored_zip(&[("ok.txt", b"hello", 0, 0x0808, 0, 0)]);
    let r2 = ZipReader::open(&both).unwrap();
    assert_eq!(r2.extract(0).unwrap(), b"hello");
}
