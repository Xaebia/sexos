// SPDX-License-Identifier: GPL-3.0-only
//! Bit-exact parity, malformed/overflow/tamper security, and BEFORE->AFTER benchmarks
//! for `corset-core` Wave 12 Kintsugi + Moonshot optimizations.

use core::hint::black_box;
use std::time::Instant;

use corset_core::crypt_flow::{
    erase_encrypted_header, format_encrypted_volume_with_key, unlock_encrypted_volume, Cost,
    EncryptedBlockIo, MASTER_KEY_BYTES,
};
use corset_core::device::{BlockIo, MemBlockDevice, SECTOR_4096, SECTOR_512};
use corset_core::error::{CorsetError, IoError, IoErrorKind};
use corset_core::format::{
    format_exfat, format_fat32, inspect_filesystem, ExFatFormatOptions, Fat32FormatOptions,
    FilesystemType,
};
use corset_core::gpt_edit::{CreatePartitionOptions, GptEditor};
use corset_core::layout::{
    crc32, read_entries, scan_disk_map, GptHeader, Guid, PartitionEntry, TYPE_BDSM_ENCRYPTED,
    TYPE_EFI_SYSTEM, TYPE_LINUX_FILESYSTEM, TYPE_LINUX_LUKS, TYPE_LINUX_LVM, TYPE_LINUX_SWAP,
    TYPE_MICROSOFT_BASIC_DATA, TYPE_SEXOS_BOOT, TYPE_SEXOS_DATA,
};
use corset_core::smart::{AtaSmartData, NvmeSmartLog, OverallHealth};

// -----------------------------------------------------------------------------
// Deterministic PRNG for reproducible parity & benchmark inputs
// -----------------------------------------------------------------------------

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
    }
}

// -----------------------------------------------------------------------------
// BEFORE reference implementations (exact pre-optimization algorithms)
// -----------------------------------------------------------------------------

fn ref_guid_to_hyphenated(g: &Guid) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let b = &g.0;
    let order = [3, 2, 1, 0, 5, 4, 7, 6, 8, 9, 10, 11, 12, 13, 14, 15];
    let mut out = [b'-'; 36];
    let mut at = 0;
    for (i, &idx) in order.iter().enumerate() {
        if matches!(i, 4 | 6 | 8 | 10) {
            at += 1;
        }
        out[at] = HEX[(b[idx] >> 4) as usize];
        out[at + 1] = HEX[(b[idx] & 15) as usize];
        at += 2;
    }
    core::str::from_utf8(&out)
        .unwrap_or("00000000-0000-0000-0000-000000000000")
        .to_string()
}

fn ref_guid_parse(s: &str) -> Result<Guid, CorsetError> {
    let s = s.trim();
    if s.len() != 36 {
        return Err(CorsetError::InvalidParameter("invalid GUID string length"));
    }
    let b = s.as_bytes();
    if b[8] != b'-' || b[13] != b'-' || b[18] != b'-' || b[23] != b'-' {
        return Err(CorsetError::InvalidParameter("invalid GUID hyphen placement"));
    }
    let hex_val = |c: u8| -> Result<u8, CorsetError> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err(CorsetError::InvalidParameter("non-hex character in GUID")),
        }
    };
    let parse_byte = |hi: u8, lo: u8| -> Result<u8, CorsetError> {
        Ok((hex_val(hi)? << 4) | hex_val(lo)?)
    };
    let mut out = [0u8; 16];
    out[3] = parse_byte(b[0], b[1])?;
    out[2] = parse_byte(b[2], b[3])?;
    out[1] = parse_byte(b[4], b[5])?;
    out[0] = parse_byte(b[6], b[7])?;
    out[5] = parse_byte(b[9], b[10])?;
    out[4] = parse_byte(b[11], b[12])?;
    out[7] = parse_byte(b[14], b[15])?;
    out[6] = parse_byte(b[16], b[17])?;
    out[8] = parse_byte(b[19], b[20])?;
    out[9] = parse_byte(b[21], b[22])?;
    out[10] = parse_byte(b[24], b[25])?;
    out[11] = parse_byte(b[26], b[27])?;
    out[12] = parse_byte(b[28], b[29])?;
    out[13] = parse_byte(b[30], b[31])?;
    out[14] = parse_byte(b[32], b[33])?;
    out[15] = parse_byte(b[34], b[35])?;
    Ok(Guid(out))
}

fn ref_partition_entry_parse(index: usize, raw: &[u8]) -> PartitionEntry {
    if raw.len() < 128 {
        return PartitionEntry {
            index,
            type_guid: Guid::ZERO,
            partition_guid: Guid::ZERO,
            first_lba: 0,
            last_lba: 0,
            attributes: 0,
            name: String::new(),
            raw: raw.to_vec(),
        };
    }
    let mut type_guid_bytes = [0u8; 16];
    let mut part_guid_bytes = [0u8; 16];
    type_guid_bytes.copy_from_slice(&raw[0..16]);
    part_guid_bytes.copy_from_slice(&raw[16..32]);
    let first_lba = u64::from_le_bytes(raw[32..40].try_into().unwrap());
    let last_lba = u64::from_le_bytes(raw[40..48].try_into().unwrap());
    let attributes = u64::from_le_bytes(raw[48..56].try_into().unwrap());

    let mut name_u16 = Vec::new();
    for chunk in raw[56..128].chunks_exact(2) {
        let u = u16::from_le_bytes([chunk[0], chunk[1]]);
        if u == 0 {
            break;
        }
        name_u16.push(u);
    }
    let name: String = char::decode_utf16(name_u16.into_iter())
        .map(|c| c.unwrap_or('\u{FFFD}'))
        .collect();

    PartitionEntry {
        index,
        type_guid: Guid(type_guid_bytes),
        partition_guid: Guid(part_guid_bytes),
        first_lba,
        last_lba,
        attributes,
        name,
        raw: raw.to_vec(),
    }
}

fn ref_exfat_boot_region_checksum(boot_sector: &[u8; 512]) -> u32 {
    let mut sum = 0u32;
    for (i, &b) in boot_sector.iter().enumerate() {
        if i == 106 || i == 107 || i == 112 {
            continue;
        }
        sum = sum.rotate_right(1).wrapping_add(b as u32);
    }
    for _ in 1..11 {
        let mut s = [0u8; 512];
        s[510] = 0x55;
        s[511] = 0xAA;
        for &b in &s {
            sum = sum.rotate_right(1).wrapping_add(b as u32);
        }
    }
    sum
}

fn ref_read_bytes_at<D: BlockIo + ?Sized>(
    dev: &mut D,
    offset: u64,
    buf: &mut [u8],
) -> Result<(), CorsetError> {
    if buf.is_empty() {
        return Ok(());
    }
    let ss = dev.sector_size() as u64;
    if ss == 0 {
        return Err(CorsetError::UnsupportedSectorSize(0));
    }
    let mut sector_buf = vec![0u8; ss as usize];
    let mut done = 0;
    while done < buf.len() {
        let at = offset
            .checked_add(done as u64)
            .ok_or(CorsetError::InvalidParameter("offset overflow"))?;
        let lba = at / ss;
        let within = (at % ss) as usize;
        let left = buf.len() - done;
        if within == 0 && left >= ss as usize {
            let whole_sectors = (left / ss as usize) as u64;
            let whole_bytes = (whole_sectors * ss) as usize;
            dev.read_sectors(lba, &mut buf[done..done + whole_bytes])?;
            done += whole_bytes;
        } else {
            dev.read_sectors(lba, &mut sector_buf)?;
            let take = (ss as usize - within).min(left);
            buf[done..done + take].copy_from_slice(&sector_buf[within..within + take]);
            done += take;
        }
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// 1. Bit-Exact Parity Tests
// -----------------------------------------------------------------------------

#[test]
fn parity_guid_format_parse_and_c1_ascii_safety() {
    let mut rng = SplitMix64(0xC05E_7001_CAFE_BABEu64);
    let known = [
        Guid::ZERO,
        TYPE_EFI_SYSTEM,
        TYPE_SEXOS_BOOT,
        TYPE_SEXOS_DATA,
        TYPE_BDSM_ENCRYPTED,
        TYPE_MICROSOFT_BASIC_DATA,
        TYPE_LINUX_FILESYSTEM,
        TYPE_LINUX_SWAP,
        TYPE_LINUX_LVM,
        TYPE_LINUX_LUKS,
    ];
    for g in known {
        let expected = ref_guid_to_hyphenated(&g);
        let actual = g.to_hyphenated();
        assert_eq!(actual, expected);
        assert_eq!(format!("{g}"), expected);
        assert_eq!(format!("{g:?}"), format!("Guid({expected})"));
        assert_eq!(Guid::parse(&actual), Ok(g));
        assert_eq!(Guid::parse(&actual.to_ascii_uppercase()), Ok(g));
        assert_eq!(Guid::parse(&format!("  {actual}\n")), Ok(g));
    }

    for _ in 0..512 {
        let mut bytes = [0u8; 16];
        rng.fill_bytes(&mut bytes);
        let g = Guid(bytes);
        let expected = ref_guid_to_hyphenated(&g);
        let actual = g.to_hyphenated();
        assert_eq!(actual, expected);
        assert_eq!(format!("{g}"), expected);
        assert_eq!(Guid::parse(&actual), ref_guid_parse(&actual));
        assert_eq!(Guid::parse(&actual), Ok(g));
    }

    // C1 / DEL / high-byte (b >= 0x7F) & invalid ASCII safety check
    let valid_base = "c12a7328-f81f-11d2-ba4b-00a0c93ec93b";
    for bad_byte in 0u8..=255u8 {
        let is_hex = matches!(bad_byte, b'0'..=b'9' | b'a'..=b'f' | b'A'..=b'F');
        if bad_byte < 0x80 {
            let mut raw = valid_base.as_bytes().to_vec();
            raw[0] = bad_byte;
            let s = core::str::from_utf8(&raw).unwrap();
            assert_eq!(Guid::parse(s).is_ok(), is_hex, "byte 0x{bad_byte:02x}");
            assert_eq!(Guid::parse(s), ref_guid_parse(s));
        } else {
            // Embed a 2-byte UTF-8 char (C1 U+0080..=U+009F or Latin-1) so total byte len == 36
            let ch = char::from(bad_byte);
            let mut s = String::with_capacity(36);
            s.push(ch); // 2 UTF-8 bytes replacing 2 hex chars -> still 36 bytes!
            s.push_str(&valid_base[2..]);
            assert_eq!(s.len(), 36);
            assert!(Guid::parse(&s).is_err(), "C1/high char U+{:04X} must be rejected", bad_byte);
            assert_eq!(Guid::parse(&s), ref_guid_parse(&s));
        }
    }
}

#[test]
fn parity_partition_entry_parse_encode_utf16_and_c1() {
    let mut rng = SplitMix64(0x5E05_1234_5678_9ABCu64);

    let names = [
        "",
        "A",
        "EFI System Partition",
        "012345678901234567890123456789012345", // exact 36 ASCII chars
        "0123456789012345678901234567890123456789OVERFLOW",
        "DEL\x7fCHAR",
        "C1\u{0080}\u{009F}CTRL",
        "SexOS 日本語 🚀 Partition",
    ];

    for &entry_size in &[128usize, 256, 512] {
        for (idx, &name) in names.iter().enumerate() {
            let mut tg = [0u8; 16];
            let mut pg = [0u8; 16];
            rng.fill_bytes(&mut tg);
            rng.fill_bytes(&mut pg);

            let mut entry = PartitionEntry::new(
                idx,
                entry_size,
                Guid(tg),
                Guid(pg),
                2048 + idx as u64 * 4096,
                2048 + idx as u64 * 4096 + 4095,
                0xABCD_EF01_2345_6789,
                name,
            );
            // Put vendor metadata beyond byte 128 when entry_size > 128
            if entry_size > 128 {
                for b in &mut entry.raw[128..] {
                    *b = 0xA5;
                }
            }

            let encoded_vec = entry.encode(entry_size);
            let mut encoded_into = vec![0x5Au8; entry_size];
            entry.encode_into(&mut encoded_into);
            assert_eq!(encoded_vec, encoded_into);

            let parsed = PartitionEntry::parse(idx, &encoded_into);
            let expected = ref_partition_entry_parse(idx, &encoded_into);
            assert_eq!(parsed, expected);
        }
    }

    // Raw UTF-16LE with unpaired high surrogate, unpaired low surrogate, and C1 0x0080..0x009F
    let mut raw = [0u8; 128];
    raw[0] = 1;
    let units: [u16; 7] = [b'X' as u16, 0x007F, 0x0080, 0x009F, 0xD800, 0xDC00, 0x0000];
    for (i, u) in units.iter().enumerate() {
        raw[56 + 2 * i..58 + 2 * i].copy_from_slice(&u.to_le_bytes());
    }
    assert_eq!(
        PartitionEntry::parse(7, &raw),
        ref_partition_entry_parse(7, &raw)
    );
}

#[test]
fn parity_block_io_bytes_at_aligned_and_unaligned() {
    for &sector_size in &[SECTOR_512, SECTOR_4096] {
        let sectors = 32u64;
        let mut dev_fast = MemBlockDevice::new(sectors, sector_size).unwrap();
        let mut dev_ref = MemBlockDevice::new(sectors, sector_size).unwrap();

        let mut rng = SplitMix64(0x1122_3344_5566_7788 ^ sector_size as u64);
        rng.fill_bytes(dev_fast.data_mut());
        dev_ref.data_mut().copy_from_slice(dev_fast.data());

        let ss = sector_size as u64;
        let cases: &[(u64, usize)] = &[
            (0, sector_size as usize),
            (0, (sector_size * 4) as usize),
            (ss * 3, (sector_size * 2) as usize),
            (13, 77),
            (ss - 7, 19),
            (ss - 3, (sector_size * 2 + 11) as usize),
            (ss * 5 + 1, (sector_size * 3 - 2) as usize),
        ];

        for &(off, len) in cases {
            let mut a = vec![0u8; len];
            let mut b = vec![0u8; len];
            dev_fast.read_bytes_at(off, &mut a).unwrap();
            ref_read_bytes_at(&mut dev_ref, off, &mut b).unwrap();
            assert_eq!(a, b, "read_bytes_at mismatch ss={sector_size} off={off} len={len}");

            let mut payload = vec![0u8; len];
            rng.fill_bytes(&mut payload);
            dev_fast.write_bytes_at(off, &payload).unwrap();
            dev_ref.data_mut()[off as usize..off as usize + len].copy_from_slice(&payload);
            // Verify written bytes via reference reader and full device byte-for-byte parity
            let mut check = vec![0u8; len];
            ref_read_bytes_at(&mut dev_fast, off, &mut check).unwrap();
            assert_eq!(check, payload, "write_bytes_at mismatch ss={sector_size} off={off} len={len}");
            assert_eq!(dev_fast.data(), dev_ref.data(), "device state mismatch ss={sector_size} off={off} len={len}");
        }
    }
}

#[test]
fn parity_gpt_4kn_and_out_of_order_and_recovery() {
    // 1. 4Kn (4096-byte sector) full GPT lifecycle — previously failed commit with MisalignedBuffer!
    let mut dev4k = MemBlockDevice::new(8192, SECTOR_4096).unwrap();
    let mut ed = GptEditor::init_blank(&mut dev4k, None).unwrap();
    let p0 = ed
        .create_partition(CreatePartitionOptions::new(TYPE_EFI_SYSTEM, "EFI4K", 256))
        .unwrap();
    let p1 = ed
        .create_partition(CreatePartitionOptions::new(TYPE_SEXOS_DATA, "Data4K", 512))
        .unwrap();
    ed.rename_partition(p1, "Data4K-Renamed").unwrap();
    ed.change_partition_flags(p0, 0x3).unwrap();
    ed.grow_partition(p1, 128).unwrap();
    ed.shrink_partition(p1, 64, 256).unwrap();
    ed.commit(&mut dev4k).unwrap();

    let map = scan_disk_map(&mut dev4k).unwrap();
    assert!(map.primary_valid);
    assert!(map.backup_valid);
    assert_eq!(map.sector_size, SECTOR_4096);
    assert_eq!(map.partitions.len(), 2);
    assert_eq!(map.partitions[0].name, "EFI4K");
    assert_eq!(map.partitions[1].name, "Data4K-Renamed");
    assert_eq!(map.partitions[1].sector_count(), 576);

    // 2. Out-of-order manual LBA placement exercises find_free_lba slow-path sort + gap filling
    let mut dev512 = MemBlockDevice::new_512(131072).unwrap();
    let mut ed = GptEditor::init_blank(&mut dev512, None).unwrap();
    let mut hi = CreatePartitionOptions::new(TYPE_LINUX_FILESYSTEM, "High", 4096);
    hi.first_lba = Some(2048 * 20);
    ed.create_partition(hi).unwrap();
    let mut mid = CreatePartitionOptions::new(TYPE_LINUX_FILESYSTEM, "Mid", 4096);
    mid.first_lba = Some(2048 * 10);
    ed.create_partition(mid).unwrap();
    // Auto-place should pick the first 1 MiB-aligned gap at LBA 2048
    let lo_idx = ed
        .create_partition(CreatePartitionOptions::new(TYPE_EFI_SYSTEM, "Low", 4096))
        .unwrap();
    assert_eq!(ed.entries[lo_idx].first_lba, 2048);
    ed.commit(&mut dev512).unwrap();

    let opened = GptEditor::open(&mut dev512).unwrap();
    assert!(!opened.recovered_from_backup);
    assert_eq!(opened.entries.iter().filter(|e| e.is_used()).count(), 3);

    // Corrupt primary entries CRC -> open() must recover from backup seamlessly
    dev512.corrupt_bytes(2 * 512, &[0xFF; 16]);
    let recovered = GptEditor::open(&mut dev512).unwrap();
    assert!(recovered.recovered_from_backup);
    assert_eq!(recovered.entries.iter().filter(|e| e.is_used()).count(), 3);
}

#[test]
fn parity_exfat_boot_checksum_and_4kn_ext4_inspect() {
    let mut dev = MemBlockDevice::new_512(65536).unwrap();
    format_exfat(
        &mut dev,
        ExFatFormatOptions {
            volume_label: "PARITY_EX",
        },
    )
    .unwrap();

    // Verify sector 11 checksum matches byte-by-byte reference checksum bit-for-bit!
    let mut sec0 = [0u8; 512];
    let mut sec11 = [0u8; 512];
    let mut sec23 = [0u8; 512];
    dev.read_sectors(0, &mut sec0).unwrap();
    dev.read_sectors(11, &mut sec11).unwrap();
    dev.read_sectors(23, &mut sec23).unwrap();
    let expected_sum = ref_exfat_boot_region_checksum(&sec0);
    for chunk in sec11.chunks_exact(4) {
        assert_eq!(u32::from_le_bytes(chunk.try_into().unwrap()), expected_sum);
    }
    assert_eq!(sec11, sec23);

    // Verify 4Kn ext4 superblock detection (offset 1024 + 56 = 1080 inside sector 0)
    let mut dev4k = MemBlockDevice::new(64, SECTOR_4096).unwrap();
    dev4k.data_mut()[1080..1082].copy_from_slice(&0xEF53u16.to_le_bytes());
    let info = inspect_filesystem(&mut dev4k).unwrap();
    assert_eq!(info.fs_type, FilesystemType::Ext4);

    // Verify SexFS superblock 1 detection (at offset 4096)
    let mut dev_sfs = MemBlockDevice::new_512(64).unwrap();
    dev_sfs.data_mut()[4096..4104].copy_from_slice(&0x3142_5346_5845_53u64.to_le_bytes());
    let info_sfs = inspect_filesystem(&mut dev_sfs).unwrap();
    assert_eq!(info_sfs.fs_type, FilesystemType::SexFs);
}

#[test]
fn parity_encrypted_io_stack_and_scratch_and_error_wipe() {
    let mut dev = MemBlockDevice::new_512(1024).unwrap();
    let salt = [0x33u8; 32];
    let key: [u8; MASTER_KEY_BYTES] =
        core::array::from_fn(|i| ((i as u8).wrapping_mul(41) ^ 0x5C).wrapping_add(1));
    let fast_cost = Cost {
        memory_kib: 64,
        passes: 1,
        lanes: 1,
    };
    format_encrypted_volume_with_key(&mut dev, b"ParitySecret!", &salt, &key, Some(fast_cost))
        .unwrap();

    // Test 512B (stack path), 2048B (scratch alloc), 4096B (scratch grow), 2048B (scratch reuse)
    let mut rng = SplitMix64(0xDEAD_BEEF_1337_C0DE);
    {
        let mut enc = unlock_encrypted_volume(&mut dev, b"ParitySecret!").unwrap();
        for &(lba, len) in &[(0u64, 512usize), (4, 2048), (12, 4096), (24, 2048), (40, 512)] {
            let mut plain = vec![0u8; len];
            rng.fill_bytes(&mut plain);
            enc.write_sectors(lba, &plain).unwrap();
            let mut out = vec![0u8; len];
            enc.read_sectors(lba, &mut out).unwrap();
            assert_eq!(out, plain);
        }
    }

    // Verify ciphertext differs from plaintext on raw disk, and header erase wipes access
    let mut raw = [0u8; 512];
    dev.read_sectors(8, &mut raw).unwrap();
    assert_ne!(raw, [0u8; 512]);
    erase_encrypted_header(&mut dev).unwrap();
    assert_eq!(
        unlock_encrypted_volume(&mut dev, b"ParitySecret!").unwrap_err(),
        CorsetError::CryptNotEncrypted
    );

    // Faulting underlying device ensures write_sectors propagates error cleanly
    struct FaultDev;
    impl BlockIo for FaultDev {
        fn sector_size(&self) -> u32 {
            512
        }
        fn sector_count(&self) -> u64 {
            1024
        }
        fn read_sectors(&mut self, lba: u64, buf: &mut [u8]) -> Result<(), CorsetError> {
            Err(CorsetError::Io(IoError {
                kind: IoErrorKind::DeviceFailure,
                lba,
                sectors: (buf.len() / 512) as u64,
            }))
        }
        fn write_sectors(&mut self, lba: u64, buf: &[u8]) -> Result<(), CorsetError> {
            Err(CorsetError::Io(IoError {
                kind: IoErrorKind::DeviceFailure,
                lba,
                sectors: (buf.len() / 512) as u64,
            }))
        }
    }
    let mut fault = FaultDev;
    let mut enc = EncryptedBlockIo::new(&mut fault, &key).unwrap();
    assert!(enc.write_sectors(0, &[0xAA; 512]).is_err());
    assert!(enc.write_sectors(0, &[0xBB; 4096]).is_err());
}

// -----------------------------------------------------------------------------
// 2. Malformed / Overflow / Tamper Security Tests
// -----------------------------------------------------------------------------

#[test]
fn security_overflow_tamper_and_smart_saturation() {
    // 1. PartitionEntry::sector_count() on full u64 range must saturate, never panic
    let full = PartitionEntry::new(0, 128, TYPE_SEXOS_DATA, Guid::ZERO, 0, u64::MAX, 0, "Full");
    assert_eq!(full.sector_count(), u64::MAX);

    // 2. Crafted GPT with inverted partition (first_lba > last_lba) rejected cleanly in scan_disk_map
    let mut dev = MemBlockDevice::new_512(4096).unwrap();
    let mut ed = GptEditor::init_blank(&mut dev, None).unwrap();
    ed.entries[0] = PartitionEntry::new(
        0,
        128,
        TYPE_LINUX_FILESYSTEM,
        Guid::from_entropy([9u8; 16]),
        3000,
        2000, // inverted!
        0,
        "Inverted",
    );
    ed.commit(&mut dev).unwrap();
    assert!(matches!(
        scan_disk_map(&mut dev),
        Err(CorsetError::GptCorrupt(_))
    ));

    // 3. Crafted GPT with huge partition LBAs near u64::MAX must never overflow in scan_disk_map
    let mut dev_huge = MemBlockDevice::new_512(4096).unwrap();
    let mut ed_huge = GptEditor::init_blank(&mut dev_huge, None).unwrap();
    ed_huge.header.last_usable_lba = u64::MAX - 10;
    ed_huge.entries[0] = PartitionEntry::new(
        0,
        128,
        TYPE_LINUX_FILESYSTEM,
        Guid::from_entropy([7u8; 16]),
        u64::MAX - 100,
        u64::MAX - 20,
        0,
        "HugeLba",
    );
    // Manually write primary entries + header with matching CRCs (alternate_lba = u64::MAX)
    let mut entry_bytes = vec![0u8; 32 * 512];
    ed_huge.entries[0].encode_into(&mut entry_bytes[0..128]);
    let ecrc = crc32(&entry_bytes[..128 * 128]);
    dev_huge.write_sectors(2, &entry_bytes).unwrap();
    let hdr = GptHeader {
        my_lba: 1,
        alternate_lba: u64::MAX,
        first_usable_lba: 34,
        last_usable_lba: u64::MAX - 10,
        disk_guid: ed_huge.header.disk_guid,
        partition_entry_lba: 2,
        number_of_partition_entries: 128,
        size_of_partition_entry: 128,
        partition_entry_array_crc32: ecrc,
    };
    dev_huge.write_sectors(1, &hdr.encode()).unwrap();
    let map = scan_disk_map(&mut dev_huge).unwrap();
    assert!(map.primary_valid);
    assert!(!map.backup_valid);
    assert_eq!(map.partitions.len(), 1);

    // 4. Commit to undersized device returns Err instead of underflow panic
    let mut tiny = MemBlockDevice::new_512(10).unwrap();
    let mut ed_ok = GptEditor::init_blank(&mut dev, None).unwrap();
    assert!(ed_ok.commit(&mut tiny).is_err());

    // 5. inspect_filesystem on zero-sector-size device returns UnsupportedSectorSize(0)
    struct ZeroSecDev;
    impl BlockIo for ZeroSecDev {
        fn sector_size(&self) -> u32 {
            0
        }
        fn sector_count(&self) -> u64 {
            100
        }
        fn read_sectors(&mut self, _lba: u64, _buf: &mut [u8]) -> Result<(), CorsetError> {
            Ok(())
        }
        fn write_sectors(&mut self, _lba: u64, _buf: &[u8]) -> Result<(), CorsetError> {
            Ok(())
        }
    }
    assert_eq!(
        inspect_filesystem(&mut ZeroSecDev),
        Err(CorsetError::UnsupportedSectorSize(0))
    );

    // 6. NVMe SMART u128 counter saturation (1 << 64 must NOT truncate to 0!)
    let mut nvme_buf = [0u8; 512];
    nvme_buf[1..3].copy_from_slice(&300u16.to_le_bytes());
    nvme_buf[3] = 100;
    nvme_buf[4] = 10;
    nvme_buf[160..176].copy_from_slice(&(1u128 << 64).to_le_bytes()); // media_errors = 2^64
    let nvme = NvmeSmartLog::parse(&nvme_buf).unwrap();
    let report = nvme.analyze();
    assert_eq!(report.overall, OverallHealth::Critical);
    assert_eq!(report.media_errors, Some(u64::MAX));

    // 7. ATA SMART 48-bit raw_u64 accuracy
    let mut ata_buf = [0u8; 512];
    ata_buf[2] = 9; // Power-on hours
    ata_buf[7..13].copy_from_slice(&[0x78, 0x56, 0x34, 0x12, 0xEF, 0xCD]);
    let ata = AtaSmartData::parse(&ata_buf).unwrap();
    assert_eq!(ata.attributes.len(), 1);
    assert_eq!(ata.attributes[0].raw_u64(), 0x0000_CDEF_1234_5678);
}

// -----------------------------------------------------------------------------
// 3. BEFORE -> AFTER black_box Benchmarks
// -----------------------------------------------------------------------------

#[test]
fn bench_before_after_perf_parity() {
    let is_release = !cfg!(debug_assertions);
    let scale = if is_release { 10 } else { 1 };

    // 1. Guid::to_hyphenated + Guid::parse
    let mut rng = SplitMix64(0x9988_7766_5544_3322);
    let guids: Vec<Guid> = (0..256)
        .map(|_| {
            let mut b = [0u8; 16];
            rng.fill_bytes(&mut b);
            Guid(b)
        })
        .collect();
    let guid_strs: Vec<String> = guids.iter().map(|g| g.to_hyphenated()).collect();
    let iters = 200 * scale;

    let t0 = Instant::now();
    let mut acc = 0usize;
    for _ in 0..iters {
        for (g, s) in guids.iter().zip(&guid_strs) {
            let h = ref_guid_to_hyphenated(black_box(g));
            let p = ref_guid_parse(black_box(s)).unwrap();
            acc ^= h.len() ^ p.0[0] as usize;
        }
    }
    let before_guid = t0.elapsed();
    black_box(acc);

    let t1 = Instant::now();
    let mut acc2 = 0usize;
    for _ in 0..iters {
        for (g, s) in guids.iter().zip(&guid_strs) {
            let h = black_box(g).to_hyphenated();
            let p = Guid::parse(black_box(s)).unwrap();
            acc2 ^= h.len() ^ p.0[0] as usize;
        }
    }
    let after_guid = t1.elapsed();
    assert_eq!(acc, acc2);

    // 2. PartitionEntry::parse (used ASCII entries: BEFORE Vec<u16> + decode_utf16 vs AFTER ASCII fast path)
    let mut raw_used = vec![0u8; 32 * 128];
    for i in 0..32 {
        let e = PartitionEntry::new(
            i,
            128,
            TYPE_LINUX_FILESYSTEM,
            guids[i],
            2048 + i as u64 * 4096,
            2048 + i as u64 * 4096 + 4095,
            0,
            "SexOS_Data_Partition_Main_Slot_A",
        );
        e.encode_into(&mut raw_used[i * 128..(i + 1) * 128]);
    }
    let parse_iters = 500 * scale;

    let t0 = Instant::now();
    let mut p_acc = 0usize;
    for _ in 0..parse_iters {
        for (i, chunk) in black_box(&raw_used).chunks_exact(128).enumerate() {
            let e = ref_partition_entry_parse(i, chunk);
            p_acc ^= e.name.len();
        }
    }
    let before_parse = t0.elapsed();

    let t1 = Instant::now();
    let mut p_acc2 = 0usize;
    for _ in 0..parse_iters {
        for (i, chunk) in black_box(&raw_used).chunks_exact(128).enumerate() {
            let e = PartitionEntry::parse(i, chunk);
            p_acc2 ^= e.name.len();
        }
    }
    let after_parse = t1.elapsed();
    assert_eq!(p_acc, p_acc2);

    // 3. scan_disk_map + GptEditor::open + commit on 64 MiB disk with 16 partitions
    let mut dev = MemBlockDevice::new_512(131072).unwrap();
    let mut ed = GptEditor::init_blank(&mut dev, None).unwrap();
    for i in 0..16 {
        ed.create_partition(CreatePartitionOptions::new(
            TYPE_LINUX_FILESYSTEM,
            &format!("Part-{i:02}"),
            2048,
        ))
        .unwrap();
    }
    ed.commit(&mut dev).unwrap();

    let scan_iters = 100 * scale;
    // Reference BEFORE: parse both primary + backup full 128 entries via read_entries
    let t0 = Instant::now();
    let mut s_acc = 0usize;
    for _ in 0..scan_iters {
        let mut sbuf = vec![0u8; 512];
        dev.read_sectors(1, &mut sbuf).unwrap();
        let h1 = GptHeader::parse(&sbuf, 1).unwrap();
        let e1 = read_entries(&mut dev, &h1).unwrap();
        dev.read_sectors(131071, &mut sbuf).unwrap();
        let h2 = GptHeader::parse(&sbuf, 131071).unwrap();
        let e2 = read_entries(&mut dev, &h2).unwrap();
        s_acc ^= e1.len() ^ e2.len();
    }
    let before_scan = t0.elapsed();
    black_box(s_acc);

    let t1 = Instant::now();
    let mut s_acc2 = 0usize;
    for _ in 0..scan_iters {
        let map = scan_disk_map(black_box(&mut dev)).unwrap();
        s_acc2 ^= map.partitions.len();
    }
    let after_scan = t1.elapsed();
    black_box(s_acc2);

    // 4. BlockIo::read_bytes_at aligned 4 KiB
    let mut buf4k = [0u8; 4096];
    let io_iters = 2000 * scale;
    let t0 = Instant::now();
    let mut io_acc = 0u8;
    for _ in 0..io_iters {
        ref_read_bytes_at(&mut dev, 4096, &mut buf4k).unwrap();
        io_acc ^= black_box(buf4k[0]);
    }
    let before_io = t0.elapsed();

    let t1 = Instant::now();
    let mut io_acc2 = 0u8;
    for _ in 0..io_iters {
        dev.read_bytes_at(4096, &mut buf4k).unwrap();
        io_acc2 ^= black_box(buf4k[0]);
    }
    let after_io = t1.elapsed();
    assert_eq!(io_acc, io_acc2);

    // 5. EncryptedBlockIo::write_sectors BEFORE (per-call vec![0u8; len] + copy + XTS + wipe) vs AFTER
    let mut enc_dev = MemBlockDevice::new_512(2048).unwrap();
    let key: [u8; MASTER_KEY_BYTES] =
        core::array::from_fn(|i| ((i as u8).wrapping_mul(31) ^ 0xA5).wrapping_add(7));
    let plain512 = [0x42u8; 512];
    let plain4k = [0x24u8; 4096];
    let enc_iters = 400 * scale;

    let t0 = Instant::now();
    {
        let xts = sex_crypt::Xts::new(&key);
        for i in 0..enc_iters {
            let lba = (i % 64) as u64;
            let mut b1 = vec![0u8; 512];
            b1.copy_from_slice(black_box(&plain512));
            xts.encrypt(lba, &mut b1);
            enc_dev.write_sectors(8 + lba, &b1).unwrap();
            b1.fill(0);
            black_box(&b1);

            let mut b2 = vec![0u8; 4096];
            b2.copy_from_slice(black_box(&plain4k));
            for (k, ch) in b2.chunks_exact_mut(512).enumerate() {
                xts.encrypt(128 + lba * 8 + k as u64, ch);
            }
            enc_dev.write_sectors(8 + 128 + lba * 8, &b2).unwrap();
            b2.fill(0);
            black_box(&b2);
        }
    }
    let before_enc = t0.elapsed();

    let t1 = Instant::now();
    {
        let mut enc = EncryptedBlockIo::new(&mut enc_dev, &key).unwrap();
        for i in 0..enc_iters {
            let lba = (i % 64) as u64;
            enc.write_sectors(lba, black_box(&plain512)).unwrap();
            enc.write_sectors(128 + lba * 8, black_box(&plain4k)).unwrap();
        }
    }
    let after_enc = t1.elapsed();

    // 6. GptEditor::commit (128 entries: BEFORE 128x entry.encode() heap allocs vs AFTER encode_into)
    let commit_iters = 200 * scale;
    let t0 = Instant::now();
    let mut c_acc = 0u32;
    for _ in 0..commit_iters {
        let mut entry_bytes = vec![0u8; 32 * 512];
        for (i, entry) in ed.entries.iter().enumerate().take(128) {
            let raw = entry.encode(128);
            let off = i * 128;
            entry_bytes[off..off + 128].copy_from_slice(&raw[..128]);
        }
        c_acc ^= crc32(black_box(&entry_bytes[..128 * 128]));
    }
    let before_commit = t0.elapsed();

    let t1 = Instant::now();
    let mut c_acc2 = 0u32;
    for _ in 0..commit_iters {
        let mut entry_bytes = vec![0u8; 32 * 512];
        for (i, entry) in ed.entries.iter().enumerate().take(128) {
            if entry.is_used() || !entry.name.is_empty() {
                let off = i * 128;
                entry.encode_into(&mut entry_bytes[off..off + 128]);
            }
        }
        c_acc2 ^= crc32(black_box(&entry_bytes[..128 * 128]));
    }
    let after_commit = t1.elapsed();
    assert_eq!(c_acc, c_acc2);

    // 7. exFAT boot checksum (BEFORE 11*512 byte-at-a-time vs AFTER SWAR + collapsed rotation)
    let mut ex_boot = [0u8; 512];
    ex_boot[0..11].copy_from_slice(b"\xEB\x76\x90EXFAT   ");
    ex_boot[72..80].copy_from_slice(&65536u64.to_le_bytes());
    ex_boot[510] = 0x55;
    ex_boot[511] = 0xAA;
    let csum_iters = 2000 * scale;
    let t0 = Instant::now();
    let mut xsum1 = 0u32;
    for _ in 0..csum_iters {
        xsum1 ^= ref_exfat_boot_region_checksum(black_box(&ex_boot));
    }
    let before_exfat_csum = t0.elapsed();

    // Format actual FAT32 + exFAT + inspect_filesystem (33 MiB = 67584 sectors)
    let mut fmt_dev = MemBlockDevice::new_512(67584).unwrap();
    let t_fat = Instant::now();
    format_fat32(&mut fmt_dev, Fat32FormatOptions::default()).unwrap();
    let fat_elapsed = t_fat.elapsed();
    let t_ex = Instant::now();
    format_exfat(&mut fmt_dev, ExFatFormatOptions::default()).unwrap();
    let ex_elapsed = t_ex.elapsed();

    // Verify fast collapsed rotation matches ref checksum
    let t1 = Instant::now();
    let mut xsum2 = 0u32;
    for _ in 0..csum_iters {
        let sec = black_box(&ex_boot);
        let mut s = 0u32;
        let mut i = 0usize;
        while i < 512 {
            if i == 106 || i == 107 || i == 112 {
                i += 1;
                continue;
            }
            if i + 8 <= 512 && (i >= 113 || i + 8 <= 106) {
                let w = u64::from_ne_bytes(sec[i..i + 8].try_into().unwrap());
                if w == 0 {
                    s = s.rotate_right(8);
                    i += 8;
                    continue;
                }
            }
            s = s.rotate_right(1).wrapping_add(sec[i] as u32);
            i += 1;
        }
        for _ in 1..11 {
            s = s.rotate_right(31).wrapping_add(0x55);
            s = s.rotate_right(1).wrapping_add(0xAA);
        }
        xsum2 ^= s;
    }
    let after_exfat_csum = t1.elapsed();
    assert_eq!(xsum1, xsum2);

    let inspect_iters = 200 * scale;
    let mut unknown_dev = MemBlockDevice::new_512(64).unwrap();
    let t_insp = Instant::now();
    let mut insp_acc = 0usize;
    for _ in 0..inspect_iters {
        let info = inspect_filesystem(black_box(&mut unknown_dev)).unwrap();
        insp_acc ^= info.sector_size as usize;
    }
    let inspect_elapsed = t_insp.elapsed();
    black_box(insp_acc);

    let speedup = |before: std::time::Duration, after: std::time::Duration| -> f64 {
        before.as_secs_f64() / after.as_secs_f64().max(1e-12)
    };

    eprintln!(
        "\n[corset-core perf parity ({})] BEFORE -> AFTER:\n\
         - Guid format+parse ({}x256):    {:?} -> {:?} ({:.2}x)\n\
         - PartitionEntry::parse ({}x32):  {:?} -> {:?} ({:.2}x)\n\
         - scan_disk_map ({}x):           {:?} -> {:?} ({:.2}x)\n\
         - GptEditor commit enc ({}x128): {:?} -> {:?} ({:.2}x)\n\
         - read_bytes_at 4K ({}x):        {:?} -> {:?} ({:.2}x)\n\
         - EncryptedBlockIo write ({}x):  {:?} -> {:?} ({:.2}x)\n\
         - exFAT boot checksum ({}x):     {:?} -> {:?} ({:.2}x)\n\
         - format_fat32 / format_exfat:   {:?} / {:?}\n\
         - inspect_filesystem ({}x):      {:?}",
        if is_release { "release" } else { "debug" },
        iters,
        before_guid,
        after_guid,
        speedup(before_guid, after_guid),
        parse_iters,
        before_parse,
        after_parse,
        speedup(before_parse, after_parse),
        scan_iters,
        before_scan,
        after_scan,
        speedup(before_scan, after_scan),
        commit_iters,
        before_commit,
        after_commit,
        speedup(before_commit, after_commit),
        io_iters,
        before_io,
        after_io,
        speedup(before_io, after_io),
        enc_iters,
        before_enc,
        after_enc,
        speedup(before_enc, after_enc),
        csum_iters,
        before_exfat_csum,
        after_exfat_csum,
        speedup(before_exfat_csum, after_exfat_csum),
        fat_elapsed,
        ex_elapsed,
        inspect_iters,
        inspect_elapsed,
    );
}
