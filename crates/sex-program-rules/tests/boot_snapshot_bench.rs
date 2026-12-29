// SPDX-License-Identifier: GPL-3.0-only
use core::hint::black_box;
use sex_program_rules::boot_snapshot::{
    BootNode, BootSnapshot, HardwareFingerprint, SnapshotError, crc32c, encode,
};
use std::time::Instant;

#[test]
fn snapshot_roundtrip_and_fail_closed_checks() {
    let fp = HardwareFingerprint {
        dmi_hash: 0xDEAD_BEEF_1234_5678,
        pci_digest: 0xCAFE_BABE_8765_4321,
        kernel_hash: 0x0123_4567_89AB_CDEF,
    };
    let nodes: Vec<BootNode> = (0..64u32)
        .map(|i| BootNode { pd_id: i + 1, flags: 0x3, cap_slot: 10 + i, reserved: 0 })
        .collect();
    let mut buf = vec![0u8; 4096];
    let n = encode(fp, &nodes, &mut buf).unwrap();
    buf.truncate(n);

    // CRC-32C standard vector ("123456789" -> 0xE3069283).
    assert_eq!(crc32c(b"123456789"), 0xE306_9283);

    // Short output buffer and nonzero reserved entry refused on encode.
    let mut tiny = vec![0u8; 64];
    assert_eq!(encode(fp, &nodes, &mut tiny), Err(SnapshotError::BadLength));
    let bad_node = [BootNode { pd_id: 1, flags: 0, cap_slot: 0, reserved: 7 }];
    let mut tmp = vec![0u8; 128];
    assert_eq!(encode(fp, &bad_node, &mut tmp), Err(SnapshotError::BadEntry));

    // Valid snapshot opens zero-copy and decodes every node.
    let snap = BootSnapshot::open(&buf, fp).unwrap();
    assert_eq!(snap.count, 64);
    for (i, expected) in nodes.iter().enumerate() {
        assert_eq!(snap.node(i), Some(*expected));
    }
    assert_eq!(snap.node(64), None);

    // Every hardware fingerprint field mismatch fails closed.
    for wrong in [
        HardwareFingerprint { dmi_hash: fp.dmi_hash ^ 1, ..fp },
        HardwareFingerprint { pci_digest: fp.pci_digest ^ 1, ..fp },
        HardwareFingerprint { kernel_hash: fp.kernel_hash ^ 1, ..fp },
    ] {
        assert_eq!(BootSnapshot::open(&buf, wrong).err(), Some(SnapshotError::HardwareMismatch));
    }

    // Mutated header padding [48..64], payload CRC [40..44], header CRC [44..48], header, or payload fail closed.
    for idx in [16usize, 40, 44, 48, 63, n - 1] {
        let mut bad = buf.clone();
        bad[idx] ^= 1;
        assert_eq!(BootSnapshot::open(&bad, fp).err(), Some(SnapshotError::BadChecksum), "idx={idx}");
    }

    // Nonzero entry reserved word fails closed with BadEntry even with valid CRCs.
    let mut bad_ent = buf.clone();
    bad_ent[64 + 12] = 1;
    let new_pcrc = crc32c(&bad_ent[64..]);
    bad_ent[40..44].copy_from_slice(&new_pcrc.to_le_bytes());
    let new_hcrc = crc32c(&bad_ent[0..44]);
    bad_ent[44..48].copy_from_slice(&new_hcrc.to_le_bytes());
    assert_eq!(BootSnapshot::open(&bad_ent, fp).err(), Some(SnapshotError::BadEntry));

    // Count/payload_len mismatch fails closed with BadLength.
    let mut bad_len = buf.clone();
    bad_len[8..12].copy_from_slice(&63u32.to_le_bytes());
    let new_hcrc2 = crc32c(&bad_len[0..44]);
    bad_len[44..48].copy_from_slice(&new_hcrc2.to_le_bytes());
    assert_eq!(BootSnapshot::open(&bad_len, fp).err(), Some(SnapshotError::BadLength));

    // Bad magic / version / truncation / trailing garbage fail closed.
    assert_eq!(BootSnapshot::open(&buf[..10], fp).err(), Some(SnapshotError::Truncated));
    let mut bad_magic = buf.clone();
    bad_magic[0] = b'X';
    assert_eq!(BootSnapshot::open(&bad_magic, fp).err(), Some(SnapshotError::BadMagic));
    let mut bad_ver = buf.clone();
    bad_ver[6] = 2;
    assert_eq!(BootSnapshot::open(&bad_ver, fp).err(), Some(SnapshotError::BadVersion));
    let mut extra = buf.clone();
    extra.push(0);
    assert_eq!(BootSnapshot::open(&extra, fp).err(), Some(SnapshotError::BadLength));
}

#[test]
fn snapshot_open_verify_latency_bench() {
    let fp = HardwareFingerprint { dmi_hash: 1, pci_digest: 2, kernel_hash: 3 };
    let nodes: Vec<BootNode> = (0..256u32)
        .map(|i| BootNode { pd_id: i + 1, flags: 1, cap_slot: i, reserved: 0 })
        .collect();
    let mut buf = vec![0u8; 64 + 256 * 16];
    let n = encode(fp, &nodes, &mut buf).unwrap();
    buf.truncate(n);

    for _ in 0..500 {
        let s = BootSnapshot::open(black_box(&buf), fp).unwrap();
        black_box(s.node(0));
    }
    const SAMPLES: usize = 20;
    const PER: usize = 500;
    let mut times_us = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let t0 = Instant::now();
        for _ in 0..PER {
            let s = BootSnapshot::open(black_box(&buf), fp).unwrap();
            black_box(s.node(black_box(128)));
        }
        times_us.push(t0.elapsed().as_nanos() as f64 / (PER as f64 * 1000.0));
    }
    times_us.sort_by(|a, b| a.total_cmp(b));
    println!(
        "[boot_snapshot.bench] HOST_ONLY nodes=256 bytes={} min_us={:.2} p50_us={:.2} max_us={:.2}",
        n, times_us[0], times_us[SAMPLES / 2], times_us[SAMPLES - 1]
    );
}
