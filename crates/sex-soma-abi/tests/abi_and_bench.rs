use core::hint::black_box;
use sex_soma_abi::*;
use std::sync::Arc;
use std::time::Instant;

fn to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

#[test]
fn layout_and_size_contracts() {
    assert_eq!(core::mem::size_of::<TelepathyPacket>(), 16);
    assert_eq!(core::mem::size_of::<SurpriseEvent>(), 64);
    assert_eq!(core::mem::align_of::<SurpriseEvent>(), 64);
    assert_eq!(core::mem::size_of::<AdvisoryPolicySlot>(), 64);
    assert_eq!(core::mem::align_of::<AdvisoryPolicySlot>(), 64);
    assert_eq!(core::mem::size_of::<CsrRegluGate>(), 257);
}

#[test]
fn blake3_official_vectors() {
    // Official BLAKE3 test vectors for len=0 ("") and len=3 ("abc")
    let empty = blake3_single_block(b"").expect("0 bytes fits");
    assert_eq!(
        to_hex(&empty),
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    );
    let abc = blake3_single_block(b"abc").expect("3 bytes fits");
    assert_eq!(
        to_hex(&abc),
        "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
    );
    assert!(blake3_single_block(&[0u8; 64]).is_some());
    assert!(blake3_single_block(&[0u8; 65]).is_none());
}

#[test]
fn telepathy_roundtrip_and_tamper_rejection() {
    let salt = b"sexos-soma-v1";
    let coeffs = [1.5, -2.0, 0.25, 3.5, -3.5, 0.0, 1.0, -1.0, 2.25, -0.75, 0.5, 3.0];
    let pkt = TelepathyPacket::encode_f32(&coeffs, 42, 0x0F, 0xBEEF, salt).expect("encode");
    let dec = pkt.decode_verified(salt).expect("verify ok");
    assert_eq!(dec.service_id, 42);
    assert_eq!(dec.caller_caps, 0x0F);
    assert_eq!(dec.hyp_fp16, 0xBEEF);

    let recon = dec.dequantize_f32();
    let try_recon = dec.try_dequantize_f32().expect("finite bf16 scale");
    assert_eq!(recon, try_recon);
    for i in 0..12 {
        assert!((recon[i] - coeffs[i]).abs() < 0.35, "idx {i}: {} vs {}", recon[i], coeffs[i]);
    }

    // try_dequantize_f32 rejects non-finite bf16_scale_bits (+Inf, -Inf, qNaN, sNaN)
    for bad_scale in [0x7F80u16, 0xFF80, 0x7FC0, 0x7F81, 0xFFFF] {
        let mut bad = dec;
        bad.bf16_scale_bits = bad_scale;
        assert!(bad.try_dequantize_f32().is_none(), "scale {bad_scale:#06x} escaped");
    }

    // Wrong domain salt must reject
    assert!(pkt.decode_verified(b"wrong-salt").is_none());
    // Flip any single bit -> must reject
    for byte in 0..16 {
        let mut bad = pkt;
        bad.0[byte] ^= 0x01;
        assert!(bad.decode_verified(salt).is_none(), "tamper byte {byte} escaped");
    }
    // Non-finite inputs must reject
    let mut nan_c = coeffs;
    nan_c[3] = f32::NAN;
    assert!(TelepathyPacket::encode_f32(&nan_c, 1, 1, 0, salt).is_none());
    // Salt > 52 bytes rejected cleanly
    assert!(TelepathyPacket::encode_f32(&coeffs, 1, 1, 0, &[7u8; 53]).is_none());
}

#[test]
fn advisory_policy_validation_and_fallback() {
    let good = AdvisoryPolicySlot {
        epoch: 100,
        prefetch_lba: 4096,
        core_hint: 3,
        max_staleness: 4,
        prefetch_pages: 8,
        ray_spp_budget: 16,
        burst_class: BurstClass::Interactive as u8,
        dvfs_phase: DvfsPhase::Decode as u8,
        confidence_q16: 50_000,
        flags: 0x03,
        checksum: 0,
        reserved: [0; 28],
    }
    .seal();

    let dec = good
        .validate_or_fallback(102, 16, 32_768, 64, 64)
        .expect("valid");
    assert_eq!(dec.core_hint, 3);
    assert_eq!(dec.dvfs_phase, DvfsPhase::Decode);
    assert_eq!(dec.burst_class, BurstClass::Interactive);

    // Stale
    assert_eq!(
        good.validate_or_fallback(105, 16, 32_768, 64, 64),
        Err(FallbackReason::StaleEpoch)
    );
    // Future
    assert_eq!(
        good.validate_or_fallback(99, 16, 32_768, 64, 64),
        Err(FallbackReason::FutureEpoch)
    );
    // Invalid core
    assert_eq!(
        good.validate_or_fallback(101, 2, 32_768, 64, 64),
        Err(FallbackReason::InvalidCore)
    );
    // Corrupt checksum
    let mut bad = good;
    bad.core_hint = 1;
    assert_eq!(
        bad.validate_or_fallback(101, 16, 32_768, 64, 64),
        Err(FallbackReason::ChecksumMismatch)
    );
    // Zeroed / torn slot with max_staleness == 0 reports ChecksumMismatch (not Disabled)
    let zeroed = AdvisoryPolicySlot::from_words([0u64; 8]);
    assert_eq!(
        zeroed.validate_or_fallback(101, 16, 32_768, 64, 64),
        Err(FallbackReason::ChecksumMismatch)
    );
    // Disabled (max_staleness = 0, valid checksum)
    let mut dis = good;
    dis.max_staleness = 0;
    dis = dis.seal();
    assert_eq!(
        dis.validate_or_fallback(101, 16, 32_768, 64, 64),
        Err(FallbackReason::Disabled)
    );
    // Invalid enum
    let mut bad_enum = good;
    bad_enum.dvfs_phase = 9;
    bad_enum = bad_enum.seal();
    assert_eq!(
        bad_enum.validate_or_fallback(101, 16, 32_768, 64, 64),
        Err(FallbackReason::InvalidEnum)
    );
    // Confidence too low
    assert_eq!(
        good.validate_or_fallback(101, 16, 60_000, 64, 64),
        Err(FallbackReason::LowConfidence)
    );
    // Out of bounds prefetch / spp
    assert_eq!(
        good.validate_or_fallback(101, 16, 32_768, 4, 64),
        Err(FallbackReason::PrefetchOutOfBounds)
    );
    assert_eq!(
        good.validate_or_fallback(101, 16, 32_768, 64, 8),
        Err(FallbackReason::InvalidSppBudget)
    );
}

#[test]
fn csr_reglu_gate_enforces_all_invariants() {
    let mut gate = CsrRegluGate::new_closed(0b1000_0000);
    gate.set_route(7, 2);
    let ok = GateFrame {
        magic_ok: true,
        version_ok: true,
        service_id: 7,
        caller_caps: 0b1000_0111,
        required_caps: 0b0000_0011,
        payload_len: 128,
        max_payload_len: 1024,
        anchor_mismatch: false,
    };
    let v = gate.evaluate(&ok);
    assert!(v.accepted && v.fault_bits == 0 && v.route_port == 2);

    let mut bad_cap = ok;
    bad_cap.required_caps = 0b1000_0000; // denied by global mask
    assert_eq!(gate.evaluate(&bad_cap).fault_bits, FAULT_CAPS);

    let mut bad_all = ok;
    bad_all.magic_ok = false;
    bad_all.version_ok = false;
    bad_all.service_id = 99;
    bad_all.payload_len = 2048;
    bad_all.anchor_mismatch = true;
    let va = gate.evaluate(&bad_all);
    assert!(!va.accepted);
    assert_eq!(
        va.fault_bits,
        FAULT_MAGIC | FAULT_VERSION | FAULT_SERVICE | FAULT_PAYLOAD | FAULT_ANCHOR
    );
}

#[test]
fn spsc_rings_and_atomic_policy_concurrent() {
    let ring = Arc::new(TelepathyRing::<64>::new());
    let sring = Arc::new(SurpriseRing::<32>::new());
    assert_eq!(sring.capacity(), 32);
    assert!(sring.is_empty());
    assert_eq!(sring.len(), 0);
    let pslot = Arc::new(AtomicPolicySlot::new());
    const COUNT: usize = 20_000;

    let r_p = Arc::clone(&ring);
    let sr_p = Arc::clone(&sring);
    let ps_p = Arc::clone(&pslot);

    std::thread::scope(|sc| {
        sc.spawn(move || {
            for i in 0..COUNT {
                let pkt = TelepathyPacket([
                    i as u8,
                    (i >> 8) as u8,
                    0, 0, 0, 0, 0, 0, 7, 3, 0, 0, 0xAA, 0xBB, 0xCC, 0xDD,
                ]);
                while !r_p.try_push(pkt) {
                    std::hint::spin_loop();
                }
                let ev = SurpriseEvent {
                    epoch: i as u64,
                    domain: JepaDomain::RayHouse as u16,
                    tile_or_id: (i & 0xFF) as u16,
                    surprise_q16: i as u32,
                    energy_budget: 16,
                    confidence_q16: 40_000,
                    verifier_flags: VERIFY_RAY_ENERGY_CONSERVED,
                    hyp_fp16: 0x1234,
                    pad: 0,
                    reserved: [0; 4],
                    latent_hash: (i as u64).to_le_bytes(),
                    telepathy: pkt.0,
                    tail_reserved: [0; 8],
                };
                while !sr_p.try_push(&ev) {
                    std::hint::spin_loop();
                }
                if i % 64 == 0 {
                    let s = AdvisoryPolicySlot {
                        epoch: i as u64,
                        prefetch_lba: i as u64,
                        core_hint: (i % 8) as u16,
                        max_staleness: 10_000,
                        prefetch_pages: 4,
                        ray_spp_budget: 8,
                        burst_class: BurstClass::SteadyStream as u8,
                        dvfs_phase: DvfsPhase::Decode as u8,
                        confidence_q16: 45_000,
                        flags: 1,
                        checksum: 0,
                        reserved: [0; 28],
                    }
                    .seal();
                    ps_p.publish(&s);
                }
            }
        });

        let mut got = 0usize;
        let mut policy_ok = 0usize;
        while got < COUNT {
            if let Some(pkt) = ring.try_pop() {
                assert_eq!(pkt.0[0], got as u8);
                assert_eq!(pkt.0[1], (got >> 8) as u8);
                let ev = loop {
                    if let Some(e) = sring.try_pop() {
                        break e;
                    }
                    std::hint::spin_loop();
                };
                assert_eq!(ev.epoch, got as u64);
                assert_eq!(ev.latent_hash, (got as u64).to_le_bytes());
                assert!(ev.requires_verifier());
                if let Some(slot) = pslot.try_load() {
                    // Checksum guarantees zero torn reads!
                    assert_eq!(slot.checksum, slot.compute_checksum());
                    policy_ok += 1;
                }
                got += 1;
            }
        }
        assert!(policy_ok > 0, "expected valid policy snapshots");
    });
}

#[test]
fn microbench_telepathy_and_csr_gate() {
    let salt = b"sexos-soma-v1";
    let pkt = TelepathyPacket::encode_quantized([1, -2, 3, 0, -1, 2, 4, -3, 1, 0, -2, 5], 0x3C00, 7, 0x0F, 0x55AA, salt)
        .expect("encode");
    let ring = TelepathyRing::<64>::new();
    let mut gate = CsrRegluGate::new_closed(0x80);
    gate.set_route(7, 1);
    let frame = GateFrame {
        magic_ok: true,
        version_ok: true,
        service_id: 7,
        caller_caps: 0x0F,
        required_caps: 0x03,
        payload_len: 16,
        max_payload_len: 1024,
        anchor_mismatch: false,
    };

    const ITERS: usize = 200_000;

    let t0 = Instant::now();
    for _ in 0..ITERS {
        let _ = black_box(gate.evaluate(black_box(&frame)));
    }
    let gate_ns = t0.elapsed().as_nanos() as f64 / ITERS as f64;

    let t1 = Instant::now();
    for _ in 0..ITERS {
        black_box(ring.try_push(black_box(pkt)));
        let p = black_box(ring.try_pop().unwrap());
        let _ = black_box(p);
    }
    let ring_ns = t1.elapsed().as_nanos() as f64 / ITERS as f64;

    let t2 = Instant::now();
    for _ in 0..ITERS {
        let _ = black_box(black_box(pkt).decode_verified(black_box(salt)).unwrap());
    }
    let verify_ns = t2.elapsed().as_nanos() as f64 / ITERS as f64;

    println!(
        "BENCH sex-soma-abi: csr_gate={gate_ns:.1} ns/op | spsc_push_pop={ring_ns:.1} ns/msg | blake3_verify={verify_ns:.1} ns/msg"
    );
}

#[test]
fn surprise_ring_len_empty_capacity() {
    let r: SurpriseRing<4> = SurpriseRing::new();
    assert_eq!(r.capacity(), 4);
    assert!(r.is_empty());
    assert_eq!(r.len(), 0);
    let ev = SurpriseEvent {
        epoch: 1,
        domain: JepaDomain::OsKernel as u16,
        tile_or_id: 2,
        surprise_q16: 3,
        energy_budget: 4,
        confidence_q16: 5,
        verifier_flags: 0,
        hyp_fp16: 6,
        pad: 0,
        reserved: [0; 4],
        latent_hash: [7; 8],
        telepathy: [8; 16],
        tail_reserved: [0; 8],
    };
    assert!(r.try_push(&ev));
    assert!(!r.is_empty());
    assert_eq!(r.len(), 1);
    assert!(r.try_push(&ev));
    assert!(r.try_push(&ev));
    assert!(r.try_push(&ev));
    assert_eq!(r.len(), 4);
    assert!(!r.try_push(&ev));
    assert!(r.try_pop().is_some());
    assert_eq!(r.len(), 3);
    while r.try_pop().is_some() {}
    assert!(r.is_empty());
    assert_eq!(r.len(), 0);
}

#[test]
fn atomic_policy_slot_high_contention_monotonic_and_integrity() {
    let pslot = Arc::new(AtomicPolicySlot::new());
    let done = Arc::new(core::sync::atomic::AtomicBool::new(false));
    const PUBLISH_COUNT: u64 = 100_000;
    const READERS: usize = 4;

    std::thread::scope(|sc| {
        let mut handles = Vec::with_capacity(READERS);
        for _ in 0..READERS {
            let ps = Arc::clone(&pslot);
            let dn = Arc::clone(&done);
            handles.push(sc.spawn(move || {
                let mut last_epoch = 0u64;
                let mut ok = 0u64;
                loop {
                    if let Some(slot) = ps.try_load() {
                        assert_eq!(slot.checksum, slot.compute_checksum());
                        assert!(
                            slot.epoch >= last_epoch,
                            "non-monotonic epoch: {} < {}",
                            slot.epoch,
                            last_epoch
                        );
                        assert_eq!(slot.prefetch_lba, slot.epoch.wrapping_mul(0x1000));
                        assert_eq!(slot.core_hint, (slot.epoch % 16) as u16);
                        assert_eq!(slot.ray_spp_budget, (slot.epoch % 64) as u16);
                        assert_eq!(slot.flags, (slot.epoch as u32) ^ 0xA5A5_5A5A);
                        last_epoch = slot.epoch;
                        ok += 1;
                    } else if dn.load(core::sync::atomic::Ordering::Acquire) {
                        if let Some(slot) = ps.try_load() {
                            assert_eq!(slot.checksum, slot.compute_checksum());
                            assert!(slot.epoch >= last_epoch);
                            last_epoch = slot.epoch;
                            ok += 1;
                        }
                        break;
                    }
                    if dn.load(core::sync::atomic::Ordering::Acquire) && last_epoch == PUBLISH_COUNT {
                        break;
                    }
                }
                (ok, last_epoch)
            }));
        }

        for epoch in 1..=PUBLISH_COUNT {
            let s = AdvisoryPolicySlot {
                epoch,
                prefetch_lba: epoch.wrapping_mul(0x1000),
                core_hint: (epoch % 16) as u16,
                max_staleness: 1000,
                prefetch_pages: (epoch % 32) as u16,
                ray_spp_budget: (epoch % 64) as u16,
                burst_class: BurstClass::SteadyStream as u8,
                dvfs_phase: DvfsPhase::Decode as u8,
                confidence_q16: 50_000,
                flags: (epoch as u32) ^ 0xA5A5_5A5A,
                checksum: 0,
                reserved: [0; 28],
            }
            .seal();
            pslot.publish(&s);
        }
        done.store(true, core::sync::atomic::Ordering::Release);

        for h in handles {
            let (ok, last_epoch) = h.join().expect("reader thread panicked");
            assert!(ok > 0, "reader observed zero snapshots");
            assert_eq!(last_epoch, PUBLISH_COUNT);
        }
    });
}
