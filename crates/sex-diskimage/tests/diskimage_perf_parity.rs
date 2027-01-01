// SPDX-License-Identifier: GPL-3.0-only
//! Bit-exact parity, security/DoS regression tests, and `black_box` BEFORE->AFTER
//! performance benchmarks for `sex-diskimage`.

mod common;

use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use common::*;
use sex_diskimage::*;

/// Counting wrapper over `Vec<u8>` to verify metadata I/O reduction from caching.
struct CountingSource {
    data: Vec<u8>,
    reads: AtomicUsize,
}

impl CountingSource {
    fn new(data: Vec<u8>) -> Self {
        Self { data, reads: AtomicUsize::new(0) }
    }
    fn reads(&self) -> usize {
        self.reads.load(Ordering::Relaxed)
    }
    fn reset(&self) {
        self.reads.store(0, Ordering::Relaxed);
    }
}

impl ByteSource for CountingSource {
    fn len(&self) -> u64 {
        self.data.len() as u64
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> core::result::Result<usize, IoError> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.data.read_at(offset, buf)
    }
}

// ------------------------------------------------------------------ Reference helpers (BEFORE baselines)

fn ref_utf16be(b: &[u8]) -> String {
    let units = b.chunks_exact(2).map(|c| u16::from_be_bytes([c[0], c[1]]));
    char::decode_utf16(units).map(|r| r.unwrap_or('\u{FFFD}')).collect()
}

fn ref_utf16le_z(b: &[u8]) -> String {
    let mut be = Vec::new();
    for c in b.chunks_exact(2) {
        if c == [0, 0] {
            break;
        }
        be.extend_from_slice(&[c[1], c[0]]);
    }
    ref_utf16be(&be)
}

fn ref_linear_read_runs(src: &[u8], runs: &[(u64, u64)], offset: u64, buf: &mut [u8]) -> usize {
    let mut base = 0u64;
    for &(at, len) in runs {
        if offset < base + len {
            let within = offset - base;
            let n = ((len - within) as usize).min(buf.len());
            if at == u64::MAX {
                buf[..n].fill(0);
            } else {
                let s = (at + within) as usize;
                buf[..n].copy_from_slice(&src[s..s + n]);
            }
            return n;
        }
        base += len;
    }
    0
}

fn ref_crc32c_byte_at_a_time(data: &[u8]) -> u32 {
    common::crc32c(data)
}

// ------------------------------------------------------------------ Fixture builders

fn dir_rec(extent: u32, size: u32, flags: u8, name: &[u8], sua: &[u8]) -> Vec<u8> {
    let pad = if name.len() % 2 == 0 { 1 } else { 0 };
    let mut len = 33 + name.len() + pad + sua.len();
    len += len % 2;
    let mut r = vec![0u8; len];
    r[0] = len as u8;
    both32(&mut r, 2, extent);
    both32(&mut r, 10, size);
    r[18..25].copy_from_slice(&REC_DATE);
    r[25] = flags;
    both16(&mut r, 28, 1);
    r[32] = name.len() as u8;
    r[33..33 + name.len()].copy_from_slice(name);
    r[33 + name.len() + pad..33 + name.len() + pad + sua.len()].copy_from_slice(sua);
    r
}

fn su(sig: &[u8; 2], data: &[u8]) -> Vec<u8> {
    let mut v = vec![sig[0], sig[1], (4 + data.len()) as u8, 1];
    v.extend_from_slice(data);
    v
}

fn su_nm(name: &str) -> Vec<u8> {
    let mut d = vec![0u8];
    d.extend_from_slice(name.as_bytes());
    su(b"NM", &d)
}

fn su_ce(block: u32, off: u32, len: u32) -> Vec<u8> {
    let mut d = vec![0u8; 24];
    both32(&mut d, 0, block);
    both32(&mut d, 8, off);
    both32(&mut d, 16, len);
    su(b"CE", &d)
}

/// Build an ISO with `n_files` Rock Ridge + Joliet entries and a fragmented multi-extent file.
fn build_large_iso(n_files: usize, n_extents: usize) -> Vec<u8> {
    const PVD: usize = 16;
    const SVD: usize = 17;
    const TERM: usize = 18;
    const RR_DIR_START: usize = 20;

    let mut rr_dir = Vec::new();
    let mut joliet_dir = Vec::new();

    // Reserve placeholder "." and ".." (patched after sizes are known).
    let sp = su(b"SP", &[0xBE, 0xEF, 0]);
    let dot_rr = dir_rec(RR_DIR_START as u32, S as u32, 2, &[0], &sp);
    let dotdot_rr = dir_rec(RR_DIR_START as u32, S as u32, 2, &[1], &[]);
    rr_dir.extend(&dot_rr);
    rr_dir.extend(&dotdot_rr);

    let dot_j = dir_rec(0, S as u32, 2, &[0], &[]);
    let dotdot_j = dir_rec(0, S as u32, 2, &[1], &[]);
    joliet_dir.extend(&dot_j);
    joliet_dir.extend(&dotdot_j);

    let push_rec = |dir: &mut Vec<u8>, rec: &[u8]| {
        let rem = S - (dir.len() % S);
        if rec.len() > rem && rem < S {
            dir.resize(dir.len() + rem, 0);
        }
        dir.extend_from_slice(rec);
    };

    // Data sectors start well after directories (computed below; use temp base then patch).
    // Layout: [0..20) system/VDs, [20..20+rr_secs) RR dir, [j_start..j_start+j_secs) Joliet dir,
    // [data_start..) file payload sectors.
    // Pre-generate entries with placeholder extent=1000, then compute exact data_start.
    let mut rr_entries_tmp = Vec::new();
    let mut j_entries_tmp = Vec::new();

    for i in 0..n_files {
        let short = format!("F{i:06}.TXT;1");
        let long = if i % 7 == 0 {
            format!("long-rock-ridge-file-name-with-metadata-{i:04}.txt")
        } else {
            format!("file_{i:04}.dat")
        };
        let mut sua = su_nm(&long);
        let mut px = vec![0u8; 32];
        both32(&mut px, 0, 0o100644);
        both32(&mut px, 8, 1);
        sua.extend(su(b"PX", &px));
        rr_entries_tmp.push((short, long, sua));

        let jname = if i % 11 == 0 {
            format!("Jöliet-File-{i:04}-日本語.txt;1")
        } else {
            format!("JolietFile_{i:04}_AsciiName.txt;1")
        };
        let jbytes: Vec<u8> = jname.encode_utf16().flat_map(|u| u.to_be_bytes()).collect();
        j_entries_tmp.push(jbytes);
    }

    // Add edge-case Joliet names: C1 controls (0x0080..0x009F), DEL (0x007F),
    // valid surrogate pair (U+1F600), unpaired high/low surrogates, odd trailing byte.
    let edge_u16s: Vec<(&str, Vec<u8>)> = vec![
        ("c1_del", {
            let mut v = Vec::new();
            for cp in [0x0041u16, 0x007F, 0x0080, 0x0085, 0x009F, 0x00A0, 0x00FF, 0x003B, 0x0031] {
                v.extend_from_slice(&cp.to_be_bytes());
            }
            v
        }),
        ("surrogates", {
            let mut v = Vec::new();
            // 'A', valid emoji U+1F600 (D83D DE00), unpaired high (D800), unpaired high + valid pair, unpaired low (DC00)
            for cp in [0x0041u16, 0xD83D, 0xDE00, 0xD800, 0xD800, 0xD83D, 0xDE00, 0xDC00, 0x005A] {
                v.extend_from_slice(&cp.to_be_bytes());
            }
            v
        }),
        ("odd_tail", {
            let mut v = Vec::new();
            for cp in [0x004Fu16, 0x0044, 0x0044] {
                v.extend_from_slice(&cp.to_be_bytes());
            }
            v.push(0x99); // trailing odd byte ignored by chunks_exact(2)
            v
        }),
    ];

    // Estimate sector counts by building with placeholder data_start = 4096.
    const DATA_START: usize = 512;
    for (i, (short, _, sua)) in rr_entries_tmp.iter().enumerate() {
        let rec = dir_rec((DATA_START + (i % 16)) as u32, 64, 0, short.as_bytes(), sua);
        push_rec(&mut rr_dir, &rec);
    }
    // Fragmented multi-extent file in Rock Ridge root.
    let frag_nm = su_nm("fragmented.bin");
    for e in 0..n_extents {
        let flags = if e + 1 < n_extents { 0x80 } else { 0 };
        let sec = DATA_START + 16 + (e % 32);
        let rec = dir_rec(sec as u32, 512, flags, b"FRAG.BIN;1", &frag_nm);
        push_rec(&mut rr_dir, &rec);
    }
    rr_dir.resize(rr_dir.len().next_multiple_of(S), 0);

    for (i, jbytes) in j_entries_tmp.iter().enumerate() {
        let rec = dir_rec((DATA_START + (i % 16)) as u32, 64, 0, jbytes, &[]);
        push_rec(&mut joliet_dir, &rec);
    }
    for (_, jbytes) in &edge_u16s {
        let rec = dir_rec(DATA_START as u32, 64, 0, jbytes, &[]);
        push_rec(&mut joliet_dir, &rec);
    }
    joliet_dir.resize(joliet_dir.len().next_multiple_of(S), 0);

    let rr_secs = rr_dir.len() / S;
    let j_start = RR_DIR_START + rr_secs;
    let j_secs = joliet_dir.len() / S;
    assert!(j_start + j_secs <= DATA_START, "increase DATA_START");

    // Patch "." and ".." sizes & locations.
    let rr_len = rr_dir.len() as u32;
    let j_len = joliet_dir.len() as u32;
    both32(&mut rr_dir, 10, rr_len);
    both32(&mut joliet_dir, 2, j_start as u32);
    both32(&mut joliet_dir, 10, j_len);
    let dd_off = dot_j.len();
    both32(&mut joliet_dir, dd_off + 2, j_start as u32);
    both32(&mut joliet_dir, dd_off + 10, j_len);

    let total_secs = DATA_START + 64;
    let mut img = vec![0u8; total_secs * S];
    img[RR_DIR_START * S..RR_DIR_START * S + rr_dir.len()].copy_from_slice(&rr_dir);
    img[j_start * S..j_start * S + joliet_dir.len()].copy_from_slice(&joliet_dir);

    for sec in 0..64 {
        let pat = pattern(S, (1000 + sec) as u32);
        img[(DATA_START + sec) * S..(DATA_START + sec + 1) * S].copy_from_slice(&pat);
    }

    let vd = |ty: u8| {
        let mut d = vec![0u8; S];
        d[0] = ty;
        d[1..6].copy_from_slice(b"CD001");
        d[6] = 1;
        d
    };
    let mut pvd = vd(1);
    pvd[40..72].fill(b' ');
    pvd[40..49].copy_from_slice(b"LARGE_ISO");
    both32(&mut pvd, 80, total_secs as u32);
    both16(&mut pvd, 120, 1);
    both16(&mut pvd, 124, 1);
    both16(&mut pvd, 128, S as u16);
    let rr = dir_rec(RR_DIR_START as u32, rr_dir.len() as u32, 2, &[0], &[]);
    pvd[156..190].copy_from_slice(&rr[..34]);
    pvd[881] = 1;
    img[PVD * S..(PVD + 1) * S].copy_from_slice(&pvd);

    let mut svd = vd(2);
    let label: Vec<u8> = "Joliet Large".encode_utf16().flat_map(|u| u.to_be_bytes()).collect();
    svd[40..40 + label.len()].copy_from_slice(&label);
    svd[88..91].copy_from_slice(&[0x25, 0x2F, 0x45]);
    both32(&mut svd, 80, total_secs as u32);
    both16(&mut svd, 128, S as u16);
    let jr = dir_rec(j_start as u32, joliet_dir.len() as u32, 2, &[0], &[]);
    svd[156..190].copy_from_slice(&jr[..34]);
    img[SVD * S..(SVD + 1) * S].copy_from_slice(&svd);
    img[TERM * S..(TERM + 1) * S].copy_from_slice(&vd(255));
    img
}

/// Build a UDF volume with `n_files` files in the root directory, including Latin-1 C1
/// names (`0x80..=0x9F`), UTF-16BE names, and an unreadable ICB sibling.
fn build_large_udf(n_files: usize) -> Vec<u8> {
    fn udf_tag(b: &mut [u8], id: u16, loc: u32) {
        put16(b, 0, id);
        put16(b, 2, 2);
        put32(b, 12, loc);
        let sum = b[..16].iter().enumerate().filter(|(i, _)| *i != 4).fold(0u8, |s, (_, v)| s.wrapping_add(*v));
        b[4] = sum;
    }
    fn long_ad(b: &mut [u8], at: usize, len: u32, lbn: u32, part: u16) {
        put32(b, at, len);
        put32(b, at + 4, lbn);
        put16(b, at + 8, part);
    }
    fn short_ad(len: u32, pos: u32, ty: u32) -> Vec<u8> {
        let mut v = vec![0u8; 8];
        put32(&mut v, 0, len | (ty << 30));
        put32(&mut v, 4, pos);
        v
    }
    fn make_fe(file_type: u8, alloc: u16, size: u64, ads: &[u8], loc: u32) -> Vec<u8> {
        let mut b = vec![0u8; S];
        put16(&mut b, 16 + 4, 4);
        put16(&mut b, 16 + 8, 1);
        b[16 + 11] = file_type;
        put16(&mut b, 16 + 18, alloc);
        put32(&mut b, 44, 0x7FFF);
        put16(&mut b, 48, 1);
        put64(&mut b, 56, size);
        put32(&mut b, 168, 0);
        put32(&mut b, 172, ads.len() as u32);
        b[176..176 + ads.len()].copy_from_slice(ads);
        udf_tag(&mut b, 261, loc);
        b
    }
    fn make_fid(name: Option<&[u8]>, chars: u8, lbn: u32, part: u16) -> Vec<u8> {
        let fi = name.unwrap_or(&[]);
        let total = (38 + fi.len() + 3) & !3;
        let mut b = vec![0u8; total];
        put16(&mut b, 16, 1);
        b[18] = chars;
        b[19] = fi.len() as u8;
        long_ad(&mut b, 20, S as u32, lbn, part);
        b[38..38 + fi.len()].copy_from_slice(fi);
        udf_tag(&mut b, 257, 0);
        b
    }

    const PART_START: usize = 272;
    const FSD: u32 = 0;
    const ROOT_FE: u32 = 1;
    const DATA_LBN: u32 = 2;
    const DATA_BLOCKS: usize = 32; // 64 KiB file payload
    const BAD_ICB: u32 = (DATA_LBN as usize + DATA_BLOCKS) as u32;
    const FIRST_FILE_FE: u32 = BAD_ICB + 1;

    let mut dir_bytes = Vec::new();
    dir_bytes.extend(make_fid(None, 8 | 2, ROOT_FE, 0));

    // Unreadable ICB with same name as a later valid entry to test error-skip parity!
    let mut bad_dup = vec![8u8];
    bad_dup.extend_from_slice(b"duplicate_target.txt");
    dir_bytes.extend(make_fid(Some(&bad_dup), 0, BAD_ICB, 0));

    // Latin-1 C1 entry (bytes 0x80, 0x85, 0x9F, 0xFF)
    let c1_raw = [8u8, b'c', b'1', 0x7F, 0x80, 0x85, 0x9F, 0xE9];
    dir_bytes.extend(make_fid(Some(&c1_raw), 0, FIRST_FILE_FE, 0));

    for i in 0..n_files {
        let fe_lbn = FIRST_FILE_FE + i as u32;
        let fi = if i + 1 == n_files {
            let mut v = vec![8u8];
            v.extend_from_slice(b"duplicate_target.txt");
            v
        } else if i % 13 == 0 {
            let mut v = vec![16u8];
            let s = format!("utf16_entry_{i:04}_αβγ.bin");
            for u in s.encode_utf16() {
                v.extend_from_slice(&u.to_be_bytes());
            }
            v
        } else {
            let mut v = vec![8u8];
            v.extend_from_slice(format!("entry_{i:04}.bin").as_bytes());
            v
        };
        dir_bytes.extend(make_fid(Some(&fi), 0, fe_lbn, 0));
    }

    let root_dir_lbn = FIRST_FILE_FE + n_files as u32;
    let root_dir_blocks = dir_bytes.len().div_ceil(S);
    let part_len = root_dir_lbn as usize + root_dir_blocks + 8;
    let total = PART_START + part_len + 1;
    let mut img = vec![0u8; total * S];

    for (i, id) in [b"BEA01", b"NSR03", b"TEA01"].iter().enumerate() {
        let at = (16 + i) * S;
        img[at + 1..at + 6].copy_from_slice(*id);
        img[at + 6] = 1;
    }

    let put_blk = |img: &mut [u8], lbn: u32, data: &[u8]| {
        let off = (PART_START + lbn as usize) * S;
        img[off..off + data.len()].copy_from_slice(data);
    };

    // FSD
    let mut fsd = vec![0u8; S];
    long_ad(&mut fsd, 400, S as u32, ROOT_FE, 0);
    udf_tag(&mut fsd, 256, FSD);
    put_blk(&mut img, FSD, &fsd);

    // Payload data
    let payload = pattern(DATA_BLOCKS * S, 0x55AA);
    put_blk(&mut img, DATA_LBN, &payload);

    // Root dir bytes & FE
    put_blk(&mut img, root_dir_lbn, &dir_bytes);
    let rfe = make_fe(4, 0, dir_bytes.len() as u64, &short_ad(dir_bytes.len() as u32, root_dir_lbn, 0), ROOT_FE);
    put_blk(&mut img, ROOT_FE, &rfe);

    // File FEs (all point to the 64 KiB payload)
    let file_ads = short_ad((DATA_BLOCKS * S) as u32, DATA_LBN, 0);
    for i in 0..n_files {
        let fe_lbn = FIRST_FILE_FE + i as u32;
        let fe = make_fe(5, 0, (DATA_BLOCKS * S) as u64, &file_ads, fe_lbn);
        put_blk(&mut img, fe_lbn, &fe);
    }
    // BAD_ICB stays all zeros (invalid tag -> self.info(BAD_ICB) returns Err).

    // VDS at 32..36
    let mut pvd = vec![0u8; S];
    udf_tag(&mut pvd, 1, 32);
    let mut pd = vec![0u8; S];
    put16(&mut pd, 22, 0);
    put32(&mut pd, 188, PART_START as u32);
    put32(&mut pd, 192, part_len as u32);
    udf_tag(&mut pd, 5, 33);
    let mut lvd = vec![0u8; S];
    lvd[84] = 8;
    lvd[85..93].copy_from_slice(b"LARGEUDF");
    lvd[211] = 9;
    put32(&mut lvd, 212, S as u32);
    put16(&mut lvd, 240, 0x0201);
    long_ad(&mut lvd, 248, S as u32, FSD, 0);
    let map = [1u8, 6, 1, 0, 0, 0];
    put32(&mut lvd, 264, map.len() as u32);
    put32(&mut lvd, 268, 1);
    lvd[440..440 + map.len()].copy_from_slice(&map);
    udf_tag(&mut lvd, 6, 34);
    let mut td = vec![0u8; S];
    udf_tag(&mut td, 8, 35);
    for (i, d) in [pvd, pd, lvd, td].iter().enumerate() {
        img[(32 + i) * S..(33 + i) * S].copy_from_slice(d);
    }
    let mut avdp = vec![0u8; S];
    put32(&mut avdp, 16, (4 * S) as u32);
    put32(&mut avdp, 20, 32);
    put32(&mut avdp, 24, (4 * S) as u32);
    put32(&mut avdp, 28, 32);
    udf_tag(&mut avdp, 2, 256);
    img[256 * S..257 * S].copy_from_slice(&avdp);
    img
}

// ------------------------------------------------------------------ 1. Bit-exact Parity Tests

#[test]
fn parity_iso_joliet_utf16_c1_surrogates_and_lookup() {
    let img = build_large_iso(200, 128);

    // Joliet view: verify C1 controls (0x80..0x9F), DEL (0x7F), surrogate pairs,
    // unpaired surrogates, and odd trailing byte match reference `char::decode_utf16`.
    let j = Volume::Iso(Iso::open_with(img.clone(), Namespace::Joliet).unwrap());
    let j_entries = j.list_dir(&j.root()).unwrap();
    assert_eq!(j_entries.len(), 203);

    // Verify edge-case entries at the end of Joliet directory.
    let mut want_c1_raw = Vec::new();
    for cp in [0x0041u16, 0x007F, 0x0080, 0x0085, 0x009F, 0x00A0, 0x00FF] {
        want_c1_raw.extend_from_slice(&cp.to_be_bytes());
    }
    let want_c1 = ref_utf16be(&want_c1_raw);
    assert_eq!(j_entries[200].name, want_c1);
    // Verify C1 characters became proper 2-byte UTF-8, never raw 0x80..0x9F bytes!
    assert_eq!(j_entries[200].name.chars().collect::<Vec<_>>(), vec!['A', '\x7F', '\u{0080}', '\u{0085}', '\u{009F}', '\u{00A0}', '\u{00FF}']);

    let mut want_sur_raw = Vec::new();
    for cp in [0x0041u16, 0xD83D, 0xDE00, 0xD800, 0xD800, 0xD83D, 0xDE00, 0xDC00, 0x005A] {
        want_sur_raw.extend_from_slice(&cp.to_be_bytes());
    }
    assert_eq!(j_entries[201].name, ref_utf16be(&want_sur_raw));
    assert_eq!(j_entries[201].name, "A\u{1F600}\u{FFFD}\u{FFFD}\u{1F600}\u{FFFD}Z");
    assert_eq!(j_entries[202].name, "ODD");

    // Rock Ridge view: verify `lookup` matches `list_dir` for exact, case-insensitive,
    // and fragmented multi-extent file.
    let rr = Volume::Iso(Iso::open_with(img.clone(), Namespace::RockRidge).unwrap());
    let rr_entries = rr.list_dir(&rr.root()).unwrap();
    assert_eq!(rr_entries.len(), 201); // 200 files + fragmented.bin
    for idx in [0, 7, 77, 199, 200] {
        let want = &rr_entries[idx];
        assert_eq!(rr.lookup(&want.name).unwrap(), *want);
        assert_eq!(rr.lookup(&want.name.to_ascii_uppercase()).unwrap(), *want);
    }

    // Verify fragmented multi-extent file reads bit-identically across every extent boundary.
    let frag = rr.lookup("fragmented.bin").unwrap();
    assert_eq!(frag.size, 128 * 512);
    let whole = rr.read_to_vec(&frag.node, 1 << 20).unwrap();
    assert_eq!(whole.len(), 128 * 512);
    for e in 0..128 {
        let sec = 512 + 16 + (e % 32);
        let expect = &img[sec * S..sec * S + 512];
        assert_eq!(&whole[e * 512..(e + 1) * 512], expect, "extent {e}");
    }
    // Random offset reads across extent boundaries.
    for off in [0usize, 511, 512, 1023, 33_000, 65_000, 128 * 512 - 1] {
        let mut buf = [0u8; 73];
        let n = rr.read(&frag.node, off as u64, &mut buf).unwrap();
        assert!(n > 0);
        assert_eq!(&buf[..n], &whole[off..off + n]);
    }
    assert_eq!(rr.read(&frag.node, (128 * 512) as u64, &mut [0u8; 16]).unwrap(), 0);
}

#[test]
fn parity_udf_cs0_c1_lookup_and_cached_reads() {
    let img = build_large_udf(256);
    let v = match Image::open(img).unwrap() {
        Image::Folder(v) => v,
        Image::Disk(_) => panic!("expected UDF folder"),
    };
    let listed = v.list_dir(&v.root()).unwrap();
    // 1 c1 entry + 256 valid files (BAD_ICB is skipped).
    assert_eq!(listed.len(), 257);

    // Check Latin-1 C1 bytes decoded to proper Unicode scalar values (never raw non-UTF-8).
    let c1_want: String = [b'c', b'1', 0x7F, 0x80, 0x85, 0x9F, 0xE9].iter().map(|&c| c as char).collect();
    assert_eq!(listed[0].name, c1_want);
    assert_eq!(v.lookup(&c1_want).unwrap(), listed[0]);

    // Check lookup skips BAD_ICB and resolves the valid duplicate_target.txt!
    let dup = v.lookup("duplicate_target.txt").unwrap();
    assert_eq!(dup, *listed.last().unwrap());
    assert_eq!(v.lookup("DUPLICATE_TARGET.TXT").unwrap(), dup);
    assert_eq!(v.lookup("entry_0123.bin").unwrap(), listed[124]);
    assert_eq!(v.lookup("ENTRY_0123.BIN").unwrap(), listed[124]);
    assert_eq!(v.lookup("utf16_entry_0026_αβγ.bin").unwrap().name, "utf16_entry_0026_αβγ.bin");
    assert_eq!(v.lookup("does_not_exist"), Err(Error::NotFound));

    // Repeated reads on same UDF file hit ICB cache and return exact payload.
    let want = pattern(32 * S, 0x55AA);
    let mut got = vec![0u8; want.len()];
    let mut off = 0usize;
    while off < got.len() {
        let end = (off + 777).min(got.len());
        let n = v.read(&dup.node, off as u64, &mut got[off..end]).unwrap();
        assert!(n > 0);
        off += n;
    }
    assert_eq!(got, want);
    assert_eq!(v.file_len(&dup.node).unwrap(), want.len() as u64);
}

#[test]
fn parity_gpt_utf16le_z_c1_and_surrogates() {
    // Build a GPT disk whose partition name exercises ASCII, C1, surrogate pair, and NUL termination.
    let mut disk = build_gpt_disk();
    // Locate partition entry 0 name field (LBA 2 = offset 1024, entry 0 name at +56..+128).
    let mut name_raw = Vec::new();
    for cp in [0x0053u16, 0x007F, 0x0080, 0x009F, 0xD83D, 0xDE00, 0xD800, 0x0045, 0x0000, 0x0058] {
        name_raw.extend_from_slice(&cp.to_le_bytes());
    }
    // We can check parity directly via a valid GPT built with sex_disk:
    // Re-encode entry 0 name and update both primary & backup GPT CRCs using build_gpt_disk's layout.
    let ent_off = 2 * 512;
    disk[ent_off + 56..ent_off + 128].fill(0);
    disk[ent_off + 56..ent_off + 56 + name_raw.len()].copy_from_slice(&name_raw);
    // Recompute GPT partition array CRC32 (IEEE) via sex_disk-compatible helper?
    // Even simpler: compute IEEE CRC32 directly here.
    fn ieee_crc32(data: &[u8]) -> u32 {
        let mut c = !0u32;
        for &b in data {
            c ^= b as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
            }
        }
        !c
    }
    let count = u32::from_le_bytes(disk[512 + 80..512 + 84].try_into().unwrap()) as usize;
    let esz = u32::from_le_bytes(disk[512 + 84..512 + 88].try_into().unwrap()) as usize;
    let arr_crc = ieee_crc32(&disk[ent_off..ent_off + count * esz]);
    put32(&mut disk, 512 + 88, arr_crc);
    put32(&mut disk, 512 + 16, 0);
    let hdr_len = u32::from_le_bytes(disk[512 + 12..512 + 16].try_into().unwrap()) as usize;
    let hdr_crc = ieee_crc32(&disk[512..512 + hdr_len]);
    put32(&mut disk, 512 + 16, hdr_crc);

    let img = Image::open(disk).unwrap();
    let parts = img.partitions().unwrap();
    assert_eq!(parts[0].name, ref_utf16le_z(&name_raw));
    assert_eq!(parts[0].name, "S\x7F\u{0080}\u{009F}\u{1F600}\u{FFFD}E");
}

#[test]
fn parity_containers_sector_reads_and_io_reduction() {
    // 2 MiB test disk with non-zero patterns and sparse holes across 32 clusters.
    let mut disk = vec![0u8; 2 << 20];
    let p1 = pattern(400_000, 11);
    disk[1000..401_000].copy_from_slice(&p1);
    let p2 = pattern(350_000, 22);
    disk[1_200_000..1_550_000].copy_from_slice(&p2);

    for (label, raw_img, fmt) in [
        ("qcow2", build_qcow2(&disk), Format::Qcow2),
        ("vhd-dyn", build_vhd_dynamic(&disk), Format::Vhd),
        ("vhdx", build_vhdx(&disk), Format::Vhdx),
        ("vmdk-sparse", build_vmdk(&disk, false, false), Format::Vmdk),
        ("vmdk-stream", build_vmdk(&disk, true, false), Format::Vmdk),
    ] {
        let dev = BlockDevice::open_as(CountingSource::new(raw_img), fmt).unwrap();
        dev.source().reset();

        // Read entire 2 MiB disk in 512-byte sectors (4,096 reads!) and verify bit-exactness.
        let mut got = vec![0u8; disk.len()];
        for sec in 0..(disk.len() / 512) {
            let off = sec * 512;
            let n = dev.read(off as u64, &mut got[off..off + 512]).unwrap();
            assert_eq!(n, 512, "{label} sector {sec}");
        }
        assert_eq!(got, disk, "{label} bytes differ");

        // Verify metadata page cache drastically cut I/O calls:
        // Without caching, 4,096 sector reads in qcow2/vmdk do >= 8,192 metadata reads alone!
        // With PageCache + InflateCache, total reads (metadata + data) stay far below 5,000.
        let io_calls = dev.source().reads();
        assert!(
            io_calls < 4_500,
            "{label}: expected cached metadata I/O (< 4500 calls for 4096 sector reads), got {io_calls}"
        );
    }
}

// ------------------------------------------------------------------ 2. Security / DoS Regression Tests

#[test]
fn security_qcow2_decompression_bomb_rejected_without_cache_poisoning() {
    let cb = 16u32; // 64 KiB clusters
    let cs = 1usize << cb;
    let mut disk = vec![0u8; 2 * cs];
    let good_data = pattern(cs, 777);
    disk[cs..2 * cs].copy_from_slice(&good_data);

    // Build valid qcow2 where cluster 1 is valid compressed data, cluster 0 is a bomb (> cs bytes).
    let mut img = build_qcow2(&disk);
    // Construct deflate stream expanding to cs + 1024 bytes (65 KiB of zeros -> tiny compressed!).
    let bomb = miniz_oxide::deflate::compress_to_vec(&vec![0x42u8; cs + 1024], 9);
    while img.len() % 512 != 0 {
        img.push(0);
    }
    let bomb_off = img.len() as u64;
    img.extend_from_slice(&bomb);
    let sectors = bomb.len().div_ceil(512) as u64;
    let x = 62 - (cb - 8);
    let bomb_l2e = (1u64 << 62) | ((sectors - 1) << x) | bomb_off;
    put64be(&mut img, 2 * cs, bomb_l2e); // L2[0] = bomb!

    let dev = BlockDevice::open_as(img, Format::Qcow2).unwrap();
    let mut buf = [0u8; 64];
    assert!(matches!(dev.read(0, &mut buf), Err(Error::Corrupt("qcow2 compressed cluster"))));
    // Second read of the same bomb MUST STILL fail (slot was NOT poisoned/marked valid!).
    assert!(matches!(dev.read(0, &mut buf), Err(Error::Corrupt("qcow2 compressed cluster"))));
    // Valid cluster 1 MUST still read cleanly and bit-exact!
    let mut got = vec![0u8; cs];
    assert_eq!(dev.read(cs as u64, &mut got).unwrap(), cs);
    assert_eq!(got, good_data);
}

#[test]
fn security_vmdk_decompression_bomb_rejected_without_cache_poisoning() {
    let grain = 64 * 1024usize;
    let mut disk = vec![0u8; 2 * grain];
    let good_data = pattern(grain, 888);
    disk[grain..2 * grain].copy_from_slice(&good_data);

    let mut img = build_vmdk(&disk, true, false);
    // Find footer header, GD, GT.
    let fh_off = img.len() - 1024;
    let gd_sec = u64::from_le_bytes(img[fh_off + 56..fh_off + 64].try_into().unwrap()) as usize;
    let gt_sec = u32::from_le_bytes(img[gd_sec * 512..gd_sec * 512 + 4].try_into().unwrap()) as usize;

    // Append a zlib bomb grain (expands to grain + 4096 bytes) before the footer.
    let bomb = miniz_oxide::deflate::compress_to_vec_zlib(&vec![0x5Au8; grain + 4096], 9);
    let mut marker = vec![0u8; 12];
    put64(&mut marker, 0, 0);
    put32(&mut marker, 8, bomb.len() as u32);
    // Save footer (last 1024 bytes), append bomb at sector boundary, re-append footer.
    let tail = img.split_off(fh_off);
    while img.len() % 512 != 0 {
        img.push(0);
    }
    let bomb_sec = (img.len() / 512) as u32;
    img.extend_from_slice(&marker);
    img.extend_from_slice(&bomb);
    while img.len() % 512 != 0 {
        img.push(0);
    }
    img.extend_from_slice(&tail);
    // Point GT[0] to bomb_sec.
    put32(&mut img, gt_sec * 512, bomb_sec);

    let dev = BlockDevice::open_as(img, Format::Vmdk).unwrap();
    let mut buf = [0u8; 64];
    assert!(matches!(dev.read(0, &mut buf), Err(Error::Corrupt("VMDK compressed grain"))));
    assert!(matches!(dev.read(0, &mut buf), Err(Error::Corrupt("VMDK compressed grain"))));
    // Valid grain 1 must still read bit-exact.
    let mut got = vec![0u8; grain];
    assert_eq!(dev.read(grain as u64, &mut got).unwrap(), grain);
    assert_eq!(got, good_data);
}

#[test]
fn security_iso_ce_loop_lba_overflow_and_path_traversal() {
    // 1. Self-looping Rock Ridge CE continuation area must terminate at MAX_CE without hanging/OOM.
    let mut img = build_iso();
    // Sector 25 is the CE sector in `build_iso()`. Overwrite it with a CE pointing back to sector 25.
    let loop_ce = su_ce(25, 0, 28);
    img[25 * S..25 * S + S].fill(0);
    img[25 * S..25 * S + loop_ce.len()].copy_from_slice(&loop_ce);
    let v = match Image::open(img).unwrap() {
        Image::Folder(v) => v,
        Image::Disk(_) => panic!("expected ISO"),
    };
    let entries = v.list_dir(&v.root()).unwrap();
    assert!(!entries.is_empty());

    // 2. Path traversal queries must NOT escape root or panic.
    let good = match Image::open(build_iso()).unwrap() {
        Image::Folder(v) => v,
        Image::Disk(_) => panic!("expected ISO"),
    };
    assert_eq!(good.lookup("").unwrap().node, good.root());
    assert_eq!(good.lookup("///").unwrap().node, good.root());
    assert_eq!(good.lookup("./SubDir/./inner.txt").unwrap().name, "inner.txt");
    assert_eq!(good.lookup("../SubDir/inner.txt"), Err(Error::NotFound));
    assert_eq!(good.lookup("SubDir/../readme-with-a-long-name.txt"), Err(Error::NotFound));
}

#[test]
fn security_udf_aed_and_ie_loops_and_mbr_ebr_cycle() {
    // 1. UDF self-looping AED must terminate at MAX_AED without hanging/OOM.
    let mut udf = build_udf(false, 0x0201);
    // In build_udf(false), AED_BLOCK is physical block 70 (PART_START = 272 -> sector 342).
    let aed_off = (272 + 70) * S;
    let mut loop_ad = vec![0u8; 16];
    put32(&mut loop_ad, 0, (S as u32) | (3 << 30)); // type 3 = continuation
    put32(&mut loop_ad, 4, 70); // points back to itself!
    put16(&mut loop_ad, 8, 0);
    put32(&mut udf, aed_off + 20, 16);
    udf[aed_off + 24..aed_off + 40].copy_from_slice(&loop_ad);
    // Recompute UDF tag checksum for AED at aed_off.
    let sum = udf[aed_off..aed_off + 16]
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != 4)
        .fold(0u8, |s, (_, &v)| s.wrapping_add(v));
    udf[aed_off + 4] = sum;
    let v = match Image::open(udf).unwrap() {
        Image::Folder(v) => v,
        Image::Disk(_) => panic!("expected UDF"),
    };
    let long = v.lookup("Sub Folder/long.dat").unwrap();
    let _ = v.read_to_vec(&long.node, 1 << 20);

    // 2. MBR EBR cycle (EBR points to itself) must terminate cleanly at 128 iterations.
    let mut mbr = build_mbr_disk();
    // EBR 1 at sector 4096: set its "next EBR" entry (slot 1 at +462) to relative offset 2048 -> sector 6144,
    // and set EBR 2 at sector 6144 to point back to relative offset 2048 -> itself!
    let e2 = (4096 + 2048) * 512;
    mbr[e2 + 462 + 4] = 0x05;
    put32(&mut mbr, e2 + 462 + 8, 2048);
    put32(&mut mbr, e2 + 462 + 12, 2048);
    let img = Image::open(mbr).unwrap();
    let parts = img.partitions().unwrap();
    assert!(parts.len() <= 132, "EBR cycle must be bounded");
}

// ------------------------------------------------------------------ 3. BEFORE -> AFTER Benchmarks

#[test]
fn bench_diskimage_before_after() {
    // (A) VHDX CRC-32C: 64 KiB region table (slicing-by-8 vs byte-at-a-time).
    let region_data = pattern(64 * 1024, 0xCAFE);
    let iters_crc = 200u32;
    let t0 = Instant::now();
    let mut acc_before = 0u32;
    for _ in 0..iters_crc {
        acc_before ^= ref_crc32c_byte_at_a_time(black_box(&region_data));
    }
    let dt_crc_before = t0.elapsed();

    // Measure VHDX open (verifies 2x 4 KiB headers + 64 KiB region table via slicing-by-8).
    let small_disk = pattern(1 << 20, 42);
    let vhdx_img = build_vhdx(&small_disk);
    let t1 = Instant::now();
    let mut acc_after = 0u64;
    for _ in 0..iters_crc {
        let dev = BlockDevice::open_as(black_box(vhdx_img.as_slice()), Format::Vhdx).unwrap();
        acc_after ^= dev.size();
    }
    let dt_vhdx_after = t1.elapsed();
    black_box((acc_before, acc_after));

    // (B) QCOW2 compressed cluster working-set reads (5 compressed clusters × 16 reads × 20 rounds):
    // BEFORE baseline: 1-slot cache thrashes across 5 clusters (re-inflating via `decompress_to_vec_with_limit`
    // on every cluster switch); AFTER: 8-slot `InflateCache` + `PageCache` keeps the working set warm!
    let mut disk = vec![0u8; 2 << 20];
    let pat = pattern(1 << 20, 99);
    disk[..1 << 20].copy_from_slice(&pat);
    let qcow_img = build_qcow2(&disk);

    let cs = 64 * 1024usize;
    let comp_clusters: Vec<Vec<u8>> = (0..16)
        .filter(|c| c % 3 == 1)
        .map(|c| miniz_oxide::deflate::compress_to_vec(&disk[c * cs..(c + 1) * cs], 6))
        .collect();
    let t0 = Instant::now();
    let mut q_before_sum = 0u64;
    for _ in 0..20 {
        for c in &comp_clusters {
            let out = miniz_oxide::inflate::decompress_to_vec_with_limit(black_box(c), cs).unwrap();
            for s in 0..16 {
                q_before_sum = q_before_sum.wrapping_add(out[s * 4096] as u64 + 512);
            }
        }
    }
    let dt_qcow_before = t0.elapsed();

    let dev = BlockDevice::open_as(qcow_img.as_slice(), Format::Qcow2).unwrap();
    let mut sec_buf = [0u8; 512];
    let t1 = Instant::now();
    let mut q_after_sum = 0u64;
    for _ in 0..20 {
        for c in (0..16).filter(|c| c % 3 == 1) {
            for s in 0..16 {
                let off = (c * cs + s * 4096) as u64;
                let n = dev.read(black_box(off), black_box(&mut sec_buf)).unwrap();
                q_after_sum = q_after_sum.wrapping_add(sec_buf[0] as u64 + n as u64);
            }
        }
    }
    let dt_qcow_after = t1.elapsed();
    assert_eq!(q_before_sum, q_after_sum);

    // (C) UDF large directory lookup (512 files):
    // BEFORE: `list_dir` + linear search (reads 512 FEs); AFTER: direct `Volume::lookup` (1 FE).
    let udf_img = build_large_udf(512);
    let udf_vol = match Image::open(udf_img.as_slice()).unwrap() {
        Image::Folder(v) => v,
        Image::Disk(_) => panic!(),
    };
    let t0 = Instant::now();
    let mut u_before = 0u64;
    for _ in 0..40 {
        let items = udf_vol.list_dir(black_box(&udf_vol.root())).unwrap();
        let e = items.iter().find(|e| e.name == "entry_0400.bin").unwrap();
        u_before = u_before.wrapping_add(e.size);
    }
    let dt_udf_lookup_before = t0.elapsed();

    let t1 = Instant::now();
    let mut u_after = 0u64;
    for _ in 0..40 {
        let e = udf_vol.lookup(black_box("entry_0400.bin")).unwrap();
        u_after = u_after.wrapping_add(e.size);
    }
    let dt_udf_lookup_after = t1.elapsed();
    assert_eq!(u_before, u_after);

    // (D) ISO 9660 Rock Ridge large directory lookup (512 files):
    // BEFORE: `list_dir` + linear search; AFTER: direct zero-alloc `Volume::lookup`.
    let iso_img = build_large_iso(512, 1024);
    let iso_rr = Volume::Iso(Iso::open_with(iso_img.as_slice(), Namespace::RockRidge).unwrap());
    let t0 = Instant::now();
    let mut i_before = 0u64;
    for _ in 0..40 {
        let items = iso_rr.list_dir(black_box(&iso_rr.root())).unwrap();
        let e = items.iter().find(|e| e.name == "file_0400.dat").unwrap();
        i_before = i_before.wrapping_add(e.size);
    }
    let dt_iso_lookup_before = t0.elapsed();

    let t1 = Instant::now();
    let mut i_after = 0u64;
    for _ in 0..40 {
        let e = iso_rr.lookup(black_box("file_0400.dat")).unwrap();
        i_after = i_after.wrapping_add(e.size);
    }
    let dt_iso_lookup_after = t1.elapsed();
    assert_eq!(i_before, i_after);

    // (E) Multi-extent random reads (1,024 extents):
    // BEFORE: O(N) linear scan over runs; AFTER: O(log N) binary search via `Volume::read`.
    let frag = iso_rr.lookup("fragmented.bin").unwrap();
    let runs: Vec<(u64, u64)> = (0..1024)
        .map(|e| (((512 + 16 + (e % 32)) * S) as u64, 512u64))
        .collect();
    let mut rbuf = [0u8; 64];
    let t0 = Instant::now();
    let mut r_before = 0u64;
    for round in 0..20u64 {
        for i in 0..1024u64 {
            let off = ((i * 7919 + round * 17) % 1024) * 512 + 13;
            let n = ref_linear_read_runs(black_box(&iso_img), black_box(&runs), off, black_box(&mut rbuf));
            r_before = r_before.wrapping_add(rbuf[0] as u64 + n as u64);
        }
    }
    let dt_runs_before = t0.elapsed();

    let t1 = Instant::now();
    let mut r_after = 0u64;
    for round in 0..20u64 {
        for i in 0..1024u64 {
            let off = ((i * 7919 + round * 17) % 1024) * 512 + 13;
            let n = iso_rr.read(black_box(&frag.node), off, black_box(&mut rbuf)).unwrap();
            r_after = r_after.wrapping_add(rbuf[0] as u64 + n as u64);
        }
    }
    let dt_runs_after = t1.elapsed();
    assert_eq!(r_before, r_after);

    // (F) ISO Joliet UTF-16BE directory lookup (512 files × 40 rounds):
    // BEFORE: `list_dir` + linear search; AFTER: SWAR UTF-16BE zero-alloc `Volume::lookup`.
    let iso_j = Volume::Iso(Iso::open_with(iso_img.as_slice(), Namespace::Joliet).unwrap());
    let t0 = Instant::now();
    let mut j_before = 0u64;
    for _ in 0..40 {
        let items = iso_j.list_dir(black_box(&iso_j.root())).unwrap();
        let e = items.iter().find(|e| e.name == "JolietFile_0400_AsciiName.txt").unwrap();
        j_before = j_before.wrapping_add(e.size);
    }
    let dt_joliet_before = t0.elapsed();

    let t1 = Instant::now();
    let mut j_after = 0u64;
    for _ in 0..40 {
        let e = iso_j.lookup(black_box("JolietFile_0400_AsciiName.txt")).unwrap();
        j_after = j_after.wrapping_add(e.size);
    }
    let dt_joliet_after = t1.elapsed();
    assert_eq!(j_before, j_after);

    let ratio = |a: std::time::Duration, b: std::time::Duration| a.as_secs_f64() / b.as_secs_f64().max(1e-9);
    eprintln!(
        "BENCH sex-diskimage:\n  \
         crc32c_64k_ref_vs_vhdx_open: before={dt_crc_before:?} after(full_vhdx_open)={dt_vhdx_after:?} ({:.2}x)\n  \
         qcow2_compressed_ws5_reads:  before(1-slot_thrash)={dt_qcow_before:?} after(8-slot_cache)={dt_qcow_after:?} ({:.2}x)\n  \
         udf_dir512_lookup:           before(list_dir)={dt_udf_lookup_before:?} after(direct_lookup)={dt_udf_lookup_after:?} ({:.2}x)\n  \
         iso_rr_dir512_lookup:        before(list_dir)={dt_iso_lookup_before:?} after(direct_lookup)={dt_iso_lookup_after:?} ({:.2}x)\n  \
         iso_joliet_dir512_lookup:    before(list_dir)={dt_joliet_before:?} after(direct_lookup)={dt_joliet_after:?} ({:.2}x)\n  \
         multi_extent_1024_reads:     before(linear_O_N)={dt_runs_before:?} after(bsearch_O_logN)={dt_runs_after:?} ({:.2}x)",
        ratio(dt_crc_before, dt_vhdx_after),
        ratio(dt_qcow_before, dt_qcow_after),
        ratio(dt_udf_lookup_before, dt_udf_lookup_after),
        ratio(dt_iso_lookup_before, dt_iso_lookup_after),
        ratio(dt_joliet_before, dt_joliet_after),
        ratio(dt_runs_before, dt_runs_after),
    );
}
