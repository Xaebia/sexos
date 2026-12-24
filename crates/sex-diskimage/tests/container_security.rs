// SPDX-License-Identifier: GPL-3.0-only
//! Security regression tests for untrusted container headers and tables in
//! `sex-diskimage` (overflows, OOM-sized pre-allocations, misalignment, truncation).

mod common;

use common::*;
use sex_diskimage::*;

fn make_vmdk_header(capacity_sectors: u64, grain_sectors: u64, desc_off: u64, desc_len: u64, gtes: u32, gd_sector: u64, flags: u32) -> Vec<u8> {
    let mut h = vec![0u8; 512];
    h[0..4].copy_from_slice(b"KDMV");
    put32(&mut h, 4, 1);
    put32(&mut h, 8, flags);
    put64(&mut h, 12, capacity_sectors);
    put64(&mut h, 20, grain_sectors);
    put64(&mut h, 28, desc_off);
    put64(&mut h, 36, desc_len);
    put32(&mut h, 44, gtes);
    put64(&mut h, 56, gd_sector);
    if flags & (1 << 16) != 0 {
        put16(&mut h, 77, 1);
    }
    h
}

fn make_qcow2_header(version: u32, cluster_bits: u32, size: u64, l1_size: u32, l1_offset: u64) -> Vec<u8> {
    let mut h = vec![0u8; 112];
    h[0..4].copy_from_slice(b"QFI\xfb");
    put32be(&mut h, 4, version);
    put32be(&mut h, 20, cluster_bits);
    put64be(&mut h, 24, size);
    put32be(&mut h, 36, l1_size);
    put64be(&mut h, 40, l1_offset);
    if version == 3 {
        put32be(&mut h, 96, 4);
        put32be(&mut h, 100, 104);
    }
    h
}

fn make_vhd_footer(size: u64, ty: u32, data_offset: u64) -> Vec<u8> {
    let mut f = vec![0u8; 512];
    f[0..8].copy_from_slice(b"conectix");
    put32be(&mut f, 8, 2);
    put32be(&mut f, 12, 0x0001_0000);
    put64be(&mut f, 16, data_offset);
    f[28..32].copy_from_slice(b"sxos");
    put64be(&mut f, 40, size);
    put64be(&mut f, 48, size);
    put32be(&mut f, 60, ty);
    let sum: u32 = f.iter().map(|&b| b as u32).sum();
    put32be(&mut f, 64, !sum);
    f
}

fn make_vhd_dynamic(size: u64, bat_off: u64, entries: u32, block: u32) -> Vec<u8> {
    let mut v = make_vhd_footer(size, 3, 512);
    let mut dh = vec![0u8; 1024];
    dh[0..8].copy_from_slice(b"cxsparse");
    put64be(&mut dh, 8, u64::MAX);
    put64be(&mut dh, 16, bat_off);
    put32be(&mut dh, 24, 0x0001_0000);
    put32be(&mut dh, 28, entries);
    put32be(&mut dh, 32, block);
    let sum: u32 = dh.iter().map(|&b| b as u32).sum();
    put32be(&mut dh, 36, !sum);
    v.extend(dh);
    v
}

fn assert_corrupt<T>(r: Result<T>, ctx: &str) {
    assert!(matches!(r, Err(Error::Corrupt(_))), "{ctx}: expected Err(Error::Corrupt(_)), got {}", match r {
        Ok(_) => "Ok(_)".into(),
        Err(e) => format!("{e:?}"),
    });
}

fn assert_read_matches(dev: &BlockDevice<Vec<u8>>, want: &[u8]) {
    assert_eq!(dev.size(), want.len() as u64);
    let mut got = vec![0u8; want.len()];
    let mut at = 0;
    while at < got.len() {
        let end = (at + 4099).min(got.len());
        let mut done = at;
        while done < end {
            let n = dev.read(done as u64, &mut got[done..end]).unwrap();
            assert!(n > 0);
            done += n;
        }
        at = end;
    }
    assert_eq!(got, want);
}

// ------------------------------------------------------------------ VMDK

#[test]
fn vmdk_rejects_grain_and_header_overflows() {
    let base_gd = 1u64;
    let cases: Vec<(&str, Vec<u8>)> = vec![
        // Cynic #3 primary exploit: grain_sectors = 1 << 54 -> grain = 1 << 63 -> grain * 2 wraps to 0.
        ("grain_sectors=1<<54 (8 EiB OOM)", {
            let mut v = make_vmdk_header(128, 1 << 54, 0, 0, 512, base_gd, 0);
            v.resize(2048, 0);
            v
        }),
        ("grain_sectors=1<<55 (wraps to 0)", {
            let mut v = make_vmdk_header(128, 1 << 55, 0, 0, 512, base_gd, 0);
            v.resize(2048, 0);
            v
        }),
        ("grain_sectors=32MiB (>16MiB cap)", {
            let mut v = make_vmdk_header(128, (32 * 1024 * 1024) / 512, 0, 0, 512, base_gd, 0);
            v.resize(2048, 0);
            v
        }),
        ("grain_sectors=7 (3584 < 4096)", {
            let mut v = make_vmdk_header(128, 7, 0, 0, 512, base_gd, 0);
            v.resize(2048, 0);
            v
        }),
        ("grain_sectors=9 (not power of two)", {
            let mut v = make_vmdk_header(128, 9, 0, 0, 512, base_gd, 0);
            v.resize(2048, 0);
            v
        }),
        ("capacity=u64::MAX", {
            let mut v = make_vmdk_header(u64::MAX, 128, 0, 0, 512, base_gd, 0);
            v.resize(2048, 0);
            v
        }),
        ("capacity=1<<55 (wraps to 0)", {
            let mut v = make_vmdk_header(1 << 55, 128, 0, 0, 512, base_gd, 0);
            v.resize(2048, 0);
            v
        }),
        ("capacity=1<<54 (gd past EOF)", {
            let mut v = make_vmdk_header(1 << 54, 128, 0, 0, 512, base_gd, 0);
            v.resize(2048, 0);
            v
        }),
        ("desc_off=u64::MAX", {
            let mut v = make_vmdk_header(128, 128, u64::MAX, 1, 512, base_gd, 0);
            v.resize(2048, 0);
            v
        }),
        ("desc_off=1<<55 (wraps to 0)", {
            let mut v = make_vmdk_header(128, 128, 1 << 55, 1, 512, base_gd, 0);
            v.resize(2048, 0);
            v
        }),
        ("desc_len=u64::MAX", {
            let mut v = make_vmdk_header(128, 128, 1, u64::MAX, 512, base_gd, 0);
            v.resize(2048, 0);
            v
        }),
        ("desc_len=1<<55 (wraps to 0)", {
            let mut v = make_vmdk_header(128, 128, 1, 1 << 55, 512, base_gd, 0);
            v.resize(2048, 0);
            v
        }),
        ("desc truncated past EOF", {
            let mut v = make_vmdk_header(128, 128, 2, 10, 512, 1, 0);
            v.resize(2048, 0);
            v
        }),
        ("gd=u64::MAX (short image)", make_vmdk_header(128, 128, 0, 0, 512, u64::MAX, 0)),
        ("gd=u64::MAX (no footer)", {
            let mut v = make_vmdk_header(128, 128, 0, 0, 512, u64::MAX, 0);
            v.resize(2048, 0);
            v
        }),
        ("gd=u64::MAX-1 (overflow)", {
            let mut v = make_vmdk_header(128, 128, 0, 0, 512, u64::MAX - 1, 0);
            v.resize(2048, 0);
            v
        }),
        ("gd=1<<55 (wraps to 0)", {
            let mut v = make_vmdk_header(128, 128, 0, 0, 512, 1 << 55, 0);
            v.resize(2048, 0);
            v
        }),
        ("gd past EOF", {
            let mut v = make_vmdk_header(128, 128, 0, 0, 512, 100, 0);
            v.resize(2048, 0);
            v
        }),
        ("gtes=0", {
            let mut v = make_vmdk_header(128, 128, 0, 0, 0, base_gd, 0);
            v.resize(2048, 0);
            v
        }),
        ("gtes=65537", {
            let mut v = make_vmdk_header(128, 128, 0, 0, 65537, base_gd, 0);
            v.resize(2048, 0);
            v
        }),
        ("truncated header (<512)", b"KDMV\x01\x00\x00\x00".to_vec()),
    ];
    for (name, img) in cases {
        assert_corrupt(BlockDevice::open_as(img, Format::Vmdk), name);
    }
}

#[test]
fn vmdk_rejects_truncated_and_bad_compressed_grains() {
    let disk = pattern(64 * 1024, 1);
    let good = build_vmdk(&disk, true, false);
    // Find gd_sector, gt_sector, and grain sector from the footer.
    let fh = &good[good.len() - 1024..good.len() - 512];
    let gd_off = u64::from_le_bytes(fh[56..64].try_into().unwrap()) as usize * 512;
    let gt_off = u32::from_le_bytes(good[gd_off..gd_off + 4].try_into().unwrap()) as usize * 512;
    let g_off = u32::from_le_bytes(good[gt_off..gt_off + 4].try_into().unwrap()) as usize * 512;

    for (name, clen) in [("clen=0", 0u32), ("clen=u32::MAX", u32::MAX), ("clen>2*grain", 128 * 1024 + 1), ("clen truncated past EOF", 100_000)] {
        let mut bad = good.clone();
        put32(&mut bad, g_off + 8, clen);
        let dev = BlockDevice::open_as(bad, Format::Vmdk).expect("header still valid");
        let mut buf = [0u8; 64];
        assert!(matches!(dev.read(0, &mut buf), Err(Error::Corrupt("VMDK compressed grain"))), "{name}");
    }

    // Grain table entry pointing past EOF / u32::MAX.
    for (name, g_sec) in [("gt=u32::MAX", u32::MAX), ("g=u32::MAX", u32::MAX)] {
        let mut bad = good.clone();
        if name.starts_with("gt") {
            put32(&mut bad, gd_off, g_sec);
        } else {
            put32(&mut bad, gt_off, g_sec);
        }
        let dev = BlockDevice::open_as(bad, Format::Vmdk).expect("header still valid");
        let mut buf = [0u8; 64];
        assert_corrupt(dev.read(0, &mut buf), name);
    }
}

#[test]
fn vmdk_accepts_max_16mib_grain_header() {
    // 16 MiB is the exact allowed upper bound (must open and read zero sparse data).
    let mut v = make_vmdk_header(128, (16 * 1024 * 1024) / 512, 0, 0, 512, 1, 0);
    v.resize(2048, 0);
    let dev = BlockDevice::open_as(v, Format::Vmdk).expect("16 MiB grain allowed");
    let mut buf = [0xAAu8; 64];
    assert_eq!(dev.read(0, &mut buf).unwrap(), 64);
    assert!(buf.iter().all(|&b| b == 0));
}

// ------------------------------------------------------------------ Qcow2

#[test]
fn qcow2_rejects_overflows_huge_cluster_and_bad_l1() {
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("cluster_bits=8 (<512)", {
            let mut v = make_qcow2_header(3, 8, 4096, 1, 512);
            v.resize(4096, 0);
            v
        }),
        ("cluster_bits=22 (>2MiB)", {
            let mut v = make_qcow2_header(3, 22, 4096, 1, 1 << 22);
            v.resize(4096, 0);
            v
        }),
        ("cluster_bits=64", {
            let mut v = make_qcow2_header(3, 64, 4096, 1, 4096);
            v.resize(4096, 0);
            v
        }),
        ("size=u64::MAX", {
            let mut v = make_qcow2_header(3, 16, u64::MAX, u32::MAX, 65536);
            v.resize(131072, 0);
            v
        }),
        ("l1_offset=u64::MAX-7 (overflow)", {
            let mut v = make_qcow2_header(3, 16, 4096, 1, u64::MAX - 7);
            v.resize(4096, 0);
            v
        }),
        ("l1_size=u32::MAX (huge L1 past EOF)", {
            let mut v = make_qcow2_header(3, 16, 4096, u32::MAX, 65536);
            v.resize(70000, 0);
            v
        }),
        ("l1_offset=0 with l1_size=1", {
            let mut v = make_qcow2_header(3, 16, 4096, 1, 0);
            v.resize(70000, 0);
            v
        }),
        ("l1_offset misaligned", {
            let mut v = make_qcow2_header(3, 16, 4096, 1, 512);
            v.resize(70000, 0);
            v
        }),
        ("v2 header truncated (<72)", b"QFI\xfb\x00\x00\x00\x02".to_vec()),
        ("v3 header truncated (<104)", {
            let mut v = make_qcow2_header(3, 16, 0, 0, 0);
            v.truncate(80);
            v
        }),
    ];
    for (name, img) in cases {
        assert_corrupt(BlockDevice::open_as(img, Format::Qcow2), name);
    }
}

#[test]
fn qcow2_rejects_bad_compressed_and_misaligned_clusters() {
    let cb = 16u32;
    let cs = 1usize << cb;
    let mut img = make_qcow2_header(3, cb, cs as u64, 1, cs as u64);
    img.resize(3 * cs, 0);
    // L1[0] -> L2 at cluster 2.
    put64be(&mut img, cs, (2 * cs) as u64 | (1 << 63));
    let x = 62 - (cb - 8);

    // Compressed cluster with host = 0 (pointing at header).
    let mut bad = img.clone();
    put64be(&mut bad, 2 * cs, (1u64 << 62) | (255u64 << x) | 0);
    let dev = BlockDevice::open_as(bad, Format::Qcow2).unwrap();
    let mut buf = [0u8; 64];
    assert_corrupt(dev.read(0, &mut buf), "compressed host=0");

    // Compressed cluster with host past EOF and max sector count (no 4 MiB over-alloc).
    let mut bad = img.clone();
    let far = 0x0000_0001_0000_0000u64;
    put64be(&mut bad, 2 * cs, (1u64 << 62) | (255u64 << x) | far);
    let dev = BlockDevice::open_as(bad, Format::Qcow2).unwrap();
    assert!(matches!(dev.read(0, &mut buf), Err(Error::Corrupt("qcow2 compressed cluster"))), "compressed host past EOF");

    // Compressed cluster with host + csize near mask ceiling (overflow guard).
    let mut bad = img.clone();
    let max_host = (1u64 << x) - 1;
    put64be(&mut bad, 2 * cs, (1u64 << 62) | (255u64 << x) | max_host);
    let dev = BlockDevice::open_as(bad, Format::Qcow2).unwrap();
    assert_corrupt(dev.read(0, &mut buf), "compressed host near ceiling");

    // Misaligned L2 table pointer.
    let mut bad = img.clone();
    put64be(&mut bad, cs, (2 * cs + 512) as u64);
    let dev = BlockDevice::open_as(bad, Format::Qcow2).unwrap();
    assert_corrupt(dev.read(0, &mut buf), "misaligned L2");

    // Misaligned standard cluster pointer.
    let mut bad = img;
    put64be(&mut bad, 2 * cs, (2 * cs + 512) as u64);
    let dev = BlockDevice::open_as(bad, Format::Qcow2).unwrap();
    assert_corrupt(dev.read(0, &mut buf), "misaligned data cluster");
}

// ------------------------------------------------------------------ VHD

#[test]
fn vhd_rejects_overflows_and_truncated_tables() {
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("short image (<512)", b"conectix".to_vec()),
        ("fixed size=u64::MAX", make_vhd_footer(u64::MAX, 2, u64::MAX)),
        ("dynamic header offset=u64::MAX", make_vhd_footer(4096, 3, u64::MAX)),
        ("dynamic bat=u64::MAX", make_vhd_dynamic(4096, u64::MAX, 1, 65536)),
        ("dynamic bat misaligned", {
            let mut v = make_vhd_dynamic(4096, 1537, 1, 65536);
            v.resize(4096, 0);
            v
        }),
        ("dynamic entries=u32::MAX (truncated BAT)", {
            let mut v = make_vhd_dynamic(4096, 1536, u32::MAX, 65536);
            v.resize(4096, 0);
            v
        }),
        ("dynamic block=0", {
            let mut v = make_vhd_dynamic(4096, 1536, 1, 0);
            v.resize(4096, 0);
            v
        }),
        ("dynamic block=256 (<512)", {
            let mut v = make_vhd_dynamic(4096, 1536, 1, 256);
            v.resize(4096, 0);
            v
        }),
        ("dynamic block=3000 (non-pow2)", {
            let mut v = make_vhd_dynamic(4096, 1536, 2, 3000);
            v.resize(4096, 0);
            v
        }),
        ("dynamic block=512MiB (>256MiB cap)", {
            let mut v = make_vhd_dynamic(4096, 1536, 1, 512 << 20);
            v.resize(4096, 0);
            v
        }),
        ("dynamic size=u64::MAX", {
            let mut v = make_vhd_dynamic(u64::MAX, 1536, u32::MAX, 2 << 20);
            v.resize(4096, 0);
            v
        }),
    ];
    for (name, img) in cases {
        assert_corrupt(BlockDevice::open_as(img, Format::Vhd), name);
    }

    // Dynamic BAT entry pointing to sector u32::MAX - 1 (near EOF / offset overflow check).
    let mut v = make_vhd_dynamic(65536, 1536, 1, 65536);
    v.resize(2048, 0);
    put32be(&mut v, 1536, u32::MAX - 1);
    let dev = BlockDevice::open_as(v, Format::Vhd).unwrap();
    let mut buf = [0u8; 64];
    assert_corrupt(dev.read(0, &mut buf), "BAT sector=u32::MAX-1");
}

// ------------------------------------------------------------------ VHDX

fn build_vhdx_custom(
    bat_off: u64,
    bat_len: u32,
    meta_off: u64,
    meta_len: u32,
    disk_size: u64,
    block_size: u32,
    region_count: u32,
    bat_entry0: u64,
    meta_item_off: Option<u32>,
) -> Vec<u8> {
    const MB: usize = 1 << 20;
    let mut v = vec![0u8; 3 * MB];
    v[0..8].copy_from_slice(b"vhdxfile");
    for (at, seq) in [(64 * 1024, 1u64), (128 * 1024, 2)] {
        let mut h = vec![0u8; 4096];
        h[0..4].copy_from_slice(b"head");
        put64(&mut h, 8, seq);
        put16(&mut h, 66, 1);
        put32(&mut h, 68, MB as u32);
        put64(&mut h, 72, MB as u64);
        let c = crc32c(&h);
        put32(&mut h, 4, c);
        v[at..at + 4096].copy_from_slice(&h);
    }
    let mut r = vec![0u8; 64 * 1024];
    r[0..4].copy_from_slice(b"regi");
    put32(&mut r, 8, region_count);
    let bat_guid = [0x66, 0x77, 0xc2, 0x2d, 0x23, 0xf6, 0x00, 0x42, 0x9d, 0x64, 0x11, 0x5e, 0x9b, 0xfd, 0x4a, 0x08];
    let meta_guid = [0x06, 0xa2, 0x7c, 0x8b, 0x90, 0x47, 0x9a, 0x4b, 0xb8, 0xfe, 0x57, 0x5f, 0x05, 0x0f, 0x88, 0x6e];
    r[16..32].copy_from_slice(&bat_guid);
    put64(&mut r, 32, bat_off);
    put32(&mut r, 40, bat_len);
    put32(&mut r, 44, 1);
    r[48..64].copy_from_slice(&meta_guid);
    put64(&mut r, 64, meta_off);
    put32(&mut r, 72, meta_len);
    put32(&mut r, 76, 1);
    let c = crc32c(&r);
    put32(&mut r, 4, c);
    v[192 * 1024..256 * 1024].copy_from_slice(&r);
    let m = MB;
    v[m..m + 8].copy_from_slice(b"metadata");
    put16(&mut v, m + 10, 3);
    let fp_guid = [0x37, 0x67, 0xa1, 0xca, 0x36, 0xfa, 0x43, 0x4d, 0xb3, 0xb6, 0x33, 0xf0, 0xaa, 0x44, 0xe7, 0x6b];
    let ds_guid = [0x24, 0x42, 0xa5, 0x2f, 0x1b, 0xcd, 0x76, 0x48, 0xb2, 0x11, 0x5d, 0xbe, 0xd8, 0x3b, 0xf4, 0xb8];
    let ls_guid = [0x1d, 0xbf, 0x41, 0x81, 0x6f, 0xa9, 0x09, 0x47, 0xba, 0x47, 0xf2, 0x33, 0xa8, 0xfa, 0xab, 0x5f];
    let mut fp = vec![0u8; 8];
    put32(&mut fp, 0, block_size);
    let items = [(fp_guid, fp), (ds_guid, disk_size.to_le_bytes().to_vec()), (ls_guid, 512u32.to_le_bytes().to_vec())];
    for (i, (id, data)) in items.iter().enumerate() {
        let e = m + 32 + i * 32;
        v[e..e + 16].copy_from_slice(id);
        let off = if i == 0 { meta_item_off.unwrap_or(65536) } else { (65536 + i * 64) as u32 };
        put32(&mut v, e + 16, off);
        put32(&mut v, e + 20, data.len() as u32);
        if (off as usize) + data.len() <= MB {
            v[m + off as usize..m + off as usize + data.len()].copy_from_slice(data);
        }
    }
    put64(&mut v, 2 * MB, bat_entry0);
    v
}

#[test]
fn vhdx_rejects_overflows_and_bad_regions() {
    const MB: u64 = 1 << 20;
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("bat=u64::MAX", build_vhdx_custom(u64::MAX, MB as u32, MB, MB as u32, MB, MB as u32, 2, 0, None)),
        ("bat_len truncated", build_vhdx_custom(2 * MB, 2 * MB as u32, MB, MB as u32, MB, MB as u32, 2, 0, None)),
        ("meta=u64::MAX", build_vhdx_custom(2 * MB, MB as u32, u64::MAX, MB as u32, MB, MB as u32, 2, 0, None)),
        ("meta_len<64KiB", build_vhdx_custom(2 * MB, MB as u32, MB, 1024, MB, MB as u32, 2, 0, None)),
        ("region_count>2047", build_vhdx_custom(2 * MB, MB as u32, MB, MB as u32, MB, MB as u32, 2048, 0, None)),
        ("meta item off=u32::MAX", build_vhdx_custom(2 * MB, MB as u32, MB, MB as u32, MB, MB as u32, 2, 0, Some(u32::MAX))),
        ("block_size=0", build_vhdx_custom(2 * MB, MB as u32, MB, MB as u32, MB, 0, 2, 0, None)),
        ("block_size=512MiB", build_vhdx_custom(2 * MB, MB as u32, MB, MB as u32, MB, 512 << 20, 2, 0, None)),
        ("disk_size=u64::MAX", build_vhdx_custom(2 * MB, MB as u32, MB, MB as u32, u64::MAX, MB as u32, 2, 0, None)),
        ("truncated (<64KiB)", b"vhdxfile".to_vec()),
    ];
    for (name, img) in cases {
        assert_corrupt(BlockDevice::open_as(img, Format::Vhdx), name);
    }

    for (name, entry0) in [("payload base=0", 6u64), ("payload off overflow", 0xffff_ffff_fff0_0006u64)] {
        let dev = BlockDevice::open_as(build_vhdx_custom(2 * MB, MB as u32, MB, MB as u32, MB, MB as u32, 2, entry0, None), Format::Vhdx).unwrap();
        let mut buf = [0u8; 64];
        assert_corrupt(dev.read(16, &mut buf), name);
    }
}

// ------------------------------------------------------------------ Valid minimal round-trips

#[test]
fn valid_minimal_containers_open_and_read_identically() {
    let mut disk = pattern(256 * 1024, 99);
    // Keep one zero cluster/block to exercise sparse paths too.
    disk[64 * 1024..128 * 1024].fill(0);

    let raw = BlockDevice::open_as(disk.clone(), Format::Raw).unwrap();
    assert_read_matches(&raw, &disk);

    let qcow2 = Image::open(build_qcow2(&disk)).unwrap();
    assert_eq!(qcow2.kind(), Kind::Qcow2);
    assert_read_matches(qcow2.as_disk().unwrap(), &disk);

    let vhd_fixed = Image::open(build_vhd_fixed(&disk)).unwrap();
    assert_eq!(vhd_fixed.kind(), Kind::Vhd);
    assert_read_matches(vhd_fixed.as_disk().unwrap(), &disk);

    let vhd_dyn = Image::open(build_vhd_dynamic(&disk)).unwrap();
    assert_eq!(vhd_dyn.kind(), Kind::Vhd);
    assert_read_matches(vhd_dyn.as_disk().unwrap(), &disk);

    let vmdk_sparse = Image::open(build_vmdk(&disk, false, false)).unwrap();
    assert_eq!(vmdk_sparse.kind(), Kind::Vmdk);
    assert_read_matches(vmdk_sparse.as_disk().unwrap(), &disk);

    let vmdk_stream = Image::open(build_vmdk(&disk, true, false)).unwrap();
    assert_eq!(vmdk_stream.kind(), Kind::Vmdk);
    assert_read_matches(vmdk_stream.as_disk().unwrap(), &disk);

    let mut disk_1m = pattern(1 << 20, 100);
    disk_1m[512 * 1024..].fill(0);
    let vhdx = Image::open(build_vhdx(&disk_1m)).unwrap();
    assert_eq!(vhdx.kind(), Kind::Vhdx);
    assert_read_matches(vhdx.as_disk().unwrap(), &disk_1m);
}
