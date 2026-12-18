// SPDX-License-Identifier: GPL-3.0-only
//! Black-box acceptance tests for the Kintsugi optimization pillars across
//! `sex-x9-fast`, `sex-pku-callgate`, `sex-pku-arena`, `sex-pku-compartment`,
//! `sex-scanout-pacing`, and `sex-crypt`.
//!
//! Note: `sex-gl`, `sex-x9-mesh`, `sex-x9-offload`, and `kaleidoscope` are not
//! direct Cargo dependencies of `sex-x9-fast`; their direct & cross-crate
//! acceptance tests live in `x9/crates/kintsugi/tests/acceptance_pillars.rs` and
//! their own crate test suites executed by `x9/scripts/verify_kintsugi.sh`.

use core::mem::size_of;

use sex_crypt::hybrid::{
    HybridSignKey, SuiteId, ED25519_SIG_LEN, HYBRID_SIG_LEN, MLDSA87_SIG_LEN,
};
use sex_pku_arena::{pkru_is_read_only, reader_pkru_mask, PkuArenaBuilder, SealedArenaView};
use sex_pku_callgate::{
    pkru_key0_write_protected, verify_trampoline_safety, CallGateConfig, PkuCallGateTable,
    PkuKey, StackPivotMetadata, ThreadPkuContext, TrampolinePageBuilder, TrampolineSpec,
    NORMAL_ROUNDTRIP_CYCLES,
};
use sex_pku_compartment::{
    pkru_can_read, pkru_can_write, CompartmentConfig, CompartmentKind, CompartmentManager,
    KeyPlacement, FIRST_COMPARTMENT_PKU_KEY, LAST_COMPARTMENT_PKU_KEY, MAX_CONCURRENT_HW_KEYS,
    PKRU_HOST_MODE, PKU_KEY_HOST_UI_SHELL,
};
use sex_scanout_pacing::{
    DirtyRect, DirtyRectAccumulator, FrameMeter, ScanoutPacer, MAX_DIRTY_RECTS,
};
use sex_x9_fast::pku_handoff::{
    compute_pkru_for_domain, validate_frame_for_pku, AssetKind, CondReadOutcome, DmaErr,
    HandoffErr, HostDmaLendSimulator, HostPkuMachine, PkuArenaRegistry, PkuFault,
    ZeroCopyAssetHandle, DEVICE_READ, DEVICE_WRITE, SHARED_ARENA_PKU_KEY, SYS_DMA,
};
use sex_x9_fast::pq_cap::{
    sign_hybrid_cap_uri, verify_hybrid_cap_uri, OrganService, PqCapErr, CAP_TOKEN_DOMAIN,
};
use sex_x9_fast::ring::{ShmSlotDesc, Sxp9Ring};
use sex_x9_fast::session::X9FastSession;
use sex_x9_fast::tether_screen::{
    RemoteInputEvent, ScreenShareBank, TetherScreenShareSimulator, CLIENT_SLOT, INTERVAL_MS,
    SCREEN_SHARE_BANK_BYTES, SCREEN_SHARE_MAX_H, SCREEN_SHARE_MAX_W, WRITER_SLOT,
};
use sxp_cap::{CapToken, NodeId, Rights};
use sxp_ns::MemNamespace;
use sxp_wire::compress::compress_block;
use sxp_wire::payload::{CondReadReq, WalkReq};
use sxp_wire::{flags, FrameWriter, Opcode, Status};

#[repr(align(8))]
struct AlignedFrame<const N: usize>([u8; N]);

#[test]
fn pillar4_content_addressed_arena_blake3_wd1_dedup_cond_read_and_lz4() {
    let mut reg = PkuArenaRegistry::new();

    // 1. BLAKE3 verification at seal time rejects corrupt payload.
    let corrupt_payload = vec![0xDEu8; 4096];
    let wrong_hash = [0xAAu8; 32];
    assert_eq!(
        reg.register_content_addressed_verified(AssetKind::Glb, wrong_hash, corrupt_payload)
            .unwrap_err(),
        HandoffErr::HashMismatch
    );
    assert_eq!(reg.arena_count(), 0);

    // 2. Multi-tab asset dedup across ALL AssetKind variants: Glb, Ktx2, Font, Sxui, Wasm.
    let kinds_and_data = [
        (AssetKind::Glb, vec![0x47u8; 8192]),
        (AssetKind::Ktx2, vec![0xABu8; 6144]),
        (AssetKind::Font, vec![0x4Fu8; 4096]),
        (AssetKind::Sxui, vec![0x53u8; 2048]),
        (AssetKind::Wasm, vec![0x00, b'a', b's', b'm', 1, 0, 0, 0]),
    ];

    let mut handles: Vec<(AssetKind, ZeroCopyAssetHandle, usize)> = Vec::new();
    for (kind, payload) in kinds_and_data {
        let expected_hash = *blake3::hash(&payload).as_bytes();
        let expected_ptr = payload.as_ptr() as usize;
        let dup = payload.clone();

        let h_first = reg
            .register_content_addressed_verified(kind, expected_hash, payload)
            .unwrap();
        let h_tab5 = reg.register_content_addressed(kind, dup.clone()).unwrap();
        let h_tab12 = reg.register_content_addressed(kind, dup).unwrap();

        assert_eq!(h_first, h_tab5);
        assert_eq!(h_first, h_tab12);
        assert_eq!(reg.arena_asset_kind(h_first.arena_id), Some(kind));

        // Zero-copy backing pointer identical across tabs 2..=15.
        let s2 = reg.resolve_slice(&h_first, 2).unwrap();
        let s5 = reg.resolve_slice(&h_tab5, 5).unwrap();
        let s12 = reg.resolve_slice(&h_tab12, 12).unwrap();
        assert_eq!(s2.as_ptr() as usize, expected_ptr);
        assert_eq!(s5.as_ptr() as usize, expected_ptr);
        assert_eq!(s12.as_ptr() as usize, expected_ptr);

        // WD=1 read-only seal enforced on every asset.
        let mask = reg.arena_pkru_mask(h_first.arena_id).unwrap();
        assert!(pkru_is_read_only(mask, SHARED_ARENA_PKU_KEY));
        assert_eq!(
            reg.write_sealed_arena(&h_first, 0, &[1, 2, 3, 4])
                .unwrap_err(),
            HandoffErr::ReadOnlyArena
        );

        handles.push((kind, h_first, expected_ptr));
    }

    assert_eq!(reg.arena_count(), 5);
    assert_eq!(reg.dedup_hits(), 10);

    // 3. 40-byte CondReadReq -> NotModified (0 B) on matching ETag, Hit on mismatch.
    assert_eq!(size_of::<CondReadReq>(), 40);
    let (_, glb_handle, glb_ptr) = &handles[0];
    let req_304 = CondReadReq {
        offset: 0,
        max_len: 8192,
        if_none_match: glb_handle.blake3_etag,
    };
    assert_eq!(
        reg.cond_read_arena(&req_304, glb_handle, 7).unwrap(),
        CondReadOutcome::NotModified
    );
    let req_miss = CondReadReq {
        offset: 128,
        max_len: 512,
        if_none_match: [0u8; 32],
    };
    match reg.cond_read_arena(&req_miss, glb_handle, 7).unwrap() {
        CondReadOutcome::Hit(slice) => {
            assert_eq!(slice.len(), 512);
            assert_eq!(slice.as_ptr() as usize, glb_ptr + 128);
        }
        CondReadOutcome::NotModified => panic!("expected CondReadOutcome::Hit"),
    }

    // 4. #![no_std] LZ4 decompression round-trip directly from sealed arena.
    let plain = b"Kintsugi-Pillar4-ZeroCopy-LZ4-Arena-Payload-".repeat(16);
    let mut comp = vec![0u8; plain.len() + 256];
    let comp_len = compress_block(&plain, &mut comp).unwrap();
    comp.truncate(comp_len);
    let lz4_handle = reg
        .register_content_addressed(AssetKind::Sxui, comp)
        .unwrap();
    let mut out = vec![0u8; plain.len()];
    let out_len = reg
        .decompress_lz4_from_arena(&lz4_handle, 9, &mut out)
        .unwrap();
    assert_eq!(&out[..out_len], plain.as_slice());

    // 5. sex-pku-arena PkuArenaBuilder / SealedArenaView zero-deserialization read-only check.
    let mut builder =
        PkuArenaBuilder::new(15, SHARED_ARENA_PKU_KEY, 1, 0x2000_0000, 4096).unwrap();
    let _rec_handle = builder.write_raw_bytes(8, b"zero-deser-record").unwrap();
    let sealed_handle = builder.seal_read_only().unwrap();
    let sealed_bytes = builder.as_sealed_bytes().unwrap();
    let view = SealedArenaView::from_buffer(sealed_bytes, &sealed_handle).unwrap();
    assert_eq!(view.remaining_records(), 1);
    assert_eq!(view.bytes_copied(), 0);
}

#[test]
fn pillar2_and_3_pku_machine_callgate_compartment_revocation_and_dma_lend() {
    // 1. HostPkuMachine: domains 1..=15, WD0=1 invariant, cross-domain read/write faults.
    let mut machine = HostPkuMachine::host_default();
    assert!(pkru_key0_write_protected(machine.current_pkru()));
    assert_eq!(machine.wrpkru(0).unwrap_err(), HandoffErr::Wd0Violation);
    assert_eq!(
        machine.last_fault(),
        Some(PkuFault::Wd0Cleared { attempted_pkru: 0 })
    );

    for dom in 1..=15u8 {
        let receipt = machine.switch_domain(dom, 0b1).unwrap();
        assert_eq!(receipt.cycles, NORMAL_ROUNDTRIP_CYCLES);
        assert_eq!(receipt.modeled_hw_ns, 28);
        assert!(pkru_key0_write_protected(receipt.to_pkru));
        assert!(machine.check_read(dom).is_ok());
        assert!(machine.check_write(dom).is_ok());
        // Key 0 is always RO (write faults).
        assert!(machine.check_read(0).is_ok());
        assert!(matches!(
            machine.check_write(0),
            Err(PkuFault::WriteViolation { key: 0, .. })
        ));
        // Neighbor domain is AD=1, WD=1 (both read & write fault).
        let other = if dom == 15 { 2 } else { dom + 1 };
        assert!(matches!(
            machine.check_read(other),
            Err(PkuFault::ReadViolation { key, .. }) if key == other
        ));
        assert!(matches!(
            machine.check_write(other),
            Err(PkuFault::WriteViolation { key, .. }) if key == other
        ));
    }

    let ro_mask = reader_pkru_mask(SHARED_ARENA_PKU_KEY).unwrap();
    assert!(matches!(
        machine.check_sealed_arena_write(ro_mask, SHARED_ARENA_PKU_KEY),
        Err(PkuFault::WriteViolation { key, .. }) if key == SHARED_ARENA_PKU_KEY
    ));

    // 2. CET+PKU Call-Gate table + trampoline verification + CompartmentManager 16-tab mux.
    let mut tramp = TrampolinePageBuilder::new(0x7000_0000);
    let gate_key = PkuKey::new(4).unwrap();
    let caller_key = PkuKey::new(PKU_KEY_HOST_UI_SHELL).unwrap();
    let _desc = tramp
        .emit_stub(TrampolineSpec {
            caller_pku_key: caller_key,
            callee_pku_key: gate_key,
            entry_vaddr: 0x7000_1200,
            stack_pivot: StackPivotMetadata::new(0x2000_0000, 16 * 1024).unwrap(),
        })
        .unwrap();
    let page = tramp.finalize().unwrap();
    let report = verify_trampoline_safety(page.as_bytes()).unwrap();
    assert!(report.wrpkru_count >= 2);

    let mut gates = PkuCallGateTable::new(0x7000_0000, 0x7100_0000);
    let handle = gates
        .register_callgate(CallGateConfig {
            caller_pd: 0,
            caller_pku_key: caller_key,
            callee_pd: 15,
            callee_pku_key: gate_key,
            entry_vaddr: 0x7000_1200,
            max_stack_bytes: 16 * 1024,
        })
        .unwrap();
    let mut ctx = ThreadPkuContext::new(0, caller_key, 0x1000_0000, 16 * 1024).unwrap();
    let ret = gates
        .invoke_callgate(handle, &mut ctx, [1, 2, 3, 4, 5, 6], |_callee, args| {
            Ok(args[0] + args[1])
        })
        .unwrap();
    assert_eq!(ret.value, 3);
    assert_eq!(ret.cycles, NORMAL_ROUNDTRIP_CYCLES);
    assert_eq!(ret.syscall_traps, 0);
    assert_eq!(ret.cr3_writes, 0);
    assert_eq!(ret.tlb_flushes, 0);

    // CompartmentManager: host mode + 16 tabs multiplexing 14 HW keys (2..=15).
    assert!(!pkru_can_read(PKRU_HOST_MODE, FIRST_COMPARTMENT_PKU_KEY));
    assert!(pkru_can_write(PKRU_HOST_MODE, PKU_KEY_HOST_UI_SHELL));
    let mut mgr = CompartmentManager::new();
    let mut comp_ids = Vec::new();
    for _ in 0..16 {
        let id = mgr
            .create_compartment_with_config(CompartmentConfig {
                kind: CompartmentKind::BrowserTab,
                heap_quota_pages: 64,
                stack_pages: 4,
            })
            .unwrap();
        comp_ids.push(id);
    }
    assert_eq!(mgr.stats().hw_keys_in_use, MAX_CONCURRENT_HW_KEYS);
    assert_eq!(mgr.stats().overflow_pooled_compartments, 2);
    // Enter overflow compartment 15 -> triggers LRU eviction & rebinds into 2..=15.
    let entered = mgr.enter_compartment(comp_ids[15]).unwrap();
    assert!(entered.was_multiplexed);
    assert!((FIRST_COMPARTMENT_PKU_KEY..=LAST_COMPARTMENT_PKU_KEY).contains(&entered.pku_key));
    mgr.exit_compartment(comp_ids[15]).unwrap();
    assert_eq!(
        mgr.compartment_info(comp_ids[15]).unwrap().placement,
        KeyPlacement::Hardware {
            key: entered.pku_key,
            key_epoch: entered.key_epoch,
        }
    );

    // 3. O(1) revoke_generation & revoke_epoch on PkuArenaRegistry.
    let mut reg = PkuArenaRegistry::new();
    let h0 = reg.register_asset(vec![1u8; 64], 2).unwrap();
    let h1 = reg.register_asset(vec![2u8; 64], 3).unwrap();
    reg.revoke_generation(h0.arena_id);
    assert_eq!(
        reg.resolve_slice(&h0, 2).unwrap_err(),
        HandoffErr::GenerationRevoked
    );
    assert_eq!(reg.resolve_slice(&h1, 3).unwrap(), &[2u8; 64]);
    reg.revoke_epoch();
    assert_eq!(
        reg.resolve_slice(&h1, 3).unwrap_err(),
        HandoffErr::GenerationRevoked
    );

    // 4. HostDmaLendSimulator (SYS_DMA = 90) + OP_RETURN fault on late device access.
    assert_eq!(SYS_DMA, 90);
    let mut dma = HostDmaLendSimulator::new(4);
    assert!(dma.op_lend(1, 13, 4096, DEVICE_READ).is_err()); // unaligned offset
    let loan = dma.op_lend(1, 0, 8192, DEVICE_READ | DEVICE_WRITE).unwrap();
    assert_eq!(loan.pages, 2);
    assert_eq!(dma.active_loans(), 1);
    dma.simulate_device_access(loan.device_address, 0, 4096, true)
        .unwrap();
    assert_eq!(dma.op_return(loan.device_address).unwrap(), 2);
    assert_eq!(dma.active_loans(), 0);
    assert_eq!(
        dma.simulate_device_access(loan.device_address, 0, 64, false)
            .unwrap_err(),
        DmaErr::IommuFault
    );
    assert_eq!(dma.op_info().faults, 1);

    // Sxp9Ring + validate_frame_for_pku + X9FastSession integration sanity.
    let mut ns = MemNamespace::new();
    ns.insert("/sys/gpu", b"RTX5090".to_vec());
    let cap = CapToken::mint(NodeId([1; 32]), NodeId([2; 32]), Rights::READ, 4, 2_000, "/sys")
        .unwrap();
    let mut req = AlignedFrame([0u8; 256]);
    let mut walk_buf = [0u8; 32];
    let walk_len = WalkReq {
        new_fid: 1,
        path: "/sys/gpu",
    }
    .encode(&mut walk_buf)
    .unwrap();
    let mut w = FrameWriter::new(&mut req.0, 10, 1, 4, flags::PKU_HANDOFF).unwrap();
    w.push_op(Opcode::Walk, 0, Status::Ok, &walk_buf[..walk_len])
        .unwrap();
    let req_len = w.finish().unwrap();
    let (_view, grant) = validate_frame_for_pku(&req.0[..req_len], 0, &cap, 4, 1_000).unwrap();
    assert_eq!(
        grant.pkru_value,
        compute_pkru_for_domain(4, 0b1).unwrap()
    );
    let ring = Sxp9Ring::new(64 * 1024);
    ring.push(ShmSlotDesc {
        seq: 1,
        epoch: 1,
        offset: 0,
        len: req_len as u32,
        pku_domain: 4,
        flags: u32::from(flags::PKU_HANDOFF),
    })
    .unwrap();
    let mut session = X9FastSession::new(cap, ns);
    let mut resp_arena = vec![0u8; 64 * 1024];
    let tx_ring = Sxp9Ring::new(64 * 1024);
    assert_eq!(
        session
            .dispatch_ring_batch(&req.0, &mut resp_arena, 256, &ring, &tx_ring, 4, 1_000)
            .unwrap(),
        1
    );
    assert!(tx_ring.pop().is_ok());
}

#[test]
fn pillar3_pq_hybrid_cap_uri_verifies_all_organs_and_rejects_downgrade_or_forgery() {
    assert_eq!(CAP_TOKEN_DOMAIN, b"x9.cap.token.v2");
    let sk = HybridSignKey::from_seeds([0x31; 32], [0x32; 32]);
    let vk = sk.verifying_key();
    let wrong_vk = HybridSignKey::from_seeds([0x99; 32], [0x98; 32]).verifying_key();

    // Verify dual-mandatory SuiteId directly.
    let direct_sig = sk.sign(CAP_TOKEN_DOMAIN, b"test-cap").unwrap();
    assert_eq!(direct_sig.to_bytes().len(), HYBRID_SIG_LEN);
    assert!(vk.verify(CAP_TOKEN_DOMAIN, b"test-cap", &direct_sig).is_ok());
    assert_eq!(SuiteId::HybridSigEd25519MlDsa87 as u16, 0x0101);

    let organ_cases = [
        (
            "cap://sexfiles/vault/docs?ops=rw&exp=5000&pku=2",
            OrganService::Sexfiles,
            "sexfiles",
            "/vault/docs/spec.pdf",
            "r",
            2u8,
        ),
        (
            "cap://beau-5090/zebra?ops=ri&exp=5000&pku=5",
            OrganService::Beau5090Zebra,
            "beau-5090",
            "/zebra/infer",
            "i",
            5u8,
        ),
        (
            "cap://zimacube/vault?ops=rwc&exp=5000&pku=7",
            OrganService::ZimacubeVault,
            "zimacube",
            "/vault/blobs/1234",
            "c",
            7u8,
        ),
        (
            "xp://local/sys/gpu?ops=rw&exp=5000&pku=9",
            OrganService::LocalSys,
            "local",
            "/sys/gpu/power_cap",
            "w",
            9u8,
        ),
        (
            "cap://tether/screen?ops=rx&exp=5000&pku=11",
            OrganService::TetherScreen,
            "tether",
            "/screen/live",
            "x",
            11u8,
        ),
    ];

    for (unsigned, expected_organ, auth, path, op, pku) in organ_cases {
        let signed = sign_hybrid_cap_uri(unsigned, &sk).unwrap();
        let parsed = verify_hybrid_cap_uri(&signed, Some(&vk), true, 1_000, Some(pku)).unwrap();
        assert_eq!(parsed.organ, expected_organ);
        assert!(parsed.hybrid_signed);
        assert!(parsed.allows(auth, path, op, 1_000, Some(pku)));
        assert!(!parsed.allows(auth, path, op, 5_001, Some(pku)));
        assert!(!parsed.allows(auth, path, op, 1_000, Some(15)));

        // Unsigned fails when require_hybrid_signed = true.
        assert_eq!(
            verify_hybrid_cap_uri(unsigned, Some(&vk), true, 1_000, Some(pku)).unwrap_err(),
            PqCapErr::MissingHybridSignature
        );
    }

    // Classical-only, PQ-only, forged, expired, traversal (`..`) all fail.
    let base = "cap://beau-5090/zebra?ops=ri&exp=2000&pku=6";
    let signed = sign_hybrid_cap_uri(base, &sk).unwrap();
    let sig_hex = signed.rsplit_once("&hsig=").unwrap().1;

    // Forged (wrong key).
    assert_eq!(
        verify_hybrid_cap_uri(&signed, Some(&wrong_vk), true, 1_000, Some(6)).unwrap_err(),
        PqCapErr::InvalidSignature
    );
    // Classical-only.
    let classical_only = format!("{base}&hsig={}", &sig_hex[..ED25519_SIG_LEN * 2]);
    assert_eq!(
        verify_hybrid_cap_uri(&classical_only, Some(&vk), true, 1_000, Some(6)).unwrap_err(),
        PqCapErr::InvalidSignature
    );
    // PQ-only.
    let pq_only = format!("{base}&hsig={}", &sig_hex[ED25519_SIG_LEN * 2..]);
    assert_eq!(pq_only.rsplit_once("&hsig=").unwrap().1.len(), MLDSA87_SIG_LEN * 2);
    assert_eq!(
        verify_hybrid_cap_uri(&pq_only, Some(&vk), true, 1_000, Some(6)).unwrap_err(),
        PqCapErr::InvalidSignature
    );
    // Expired.
    assert_eq!(
        verify_hybrid_cap_uri(&signed, Some(&vk), true, 2_001, Some(6)).unwrap_err(),
        PqCapErr::Expired
    );
    // Path traversal (`..`).
    assert_eq!(
        verify_hybrid_cap_uri(
            "cap://sexfiles/vault/../etc/passwd?ops=r&exp=5000&pku=2",
            None,
            false,
            1_000,
            None,
        )
        .unwrap_err(),
        PqCapErr::PathEscape
    );
}

#[test]
fn pillar7_tether_screen_960x540_4mib_bank_sxrd_sxin_xa_roundtrip() {
    assert_eq!(SCREEN_SHARE_MAX_W, 960);
    assert_eq!(SCREEN_SHARE_MAX_H, 540);
    assert_eq!(SCREEN_SHARE_BANK_BYTES, 4 * 1024 * 1024);
    assert_eq!(WRITER_SLOT, 1015);
    assert_eq!(CLIENT_SLOT, 264);
    assert_eq!(INTERVAL_MS, 66);

    // Direct ScreenShareBank seqlock check at full 960x540.
    let bank = ScreenShareBank::new();
    assert_eq!(bank.byte_len(), SCREEN_SHARE_BANK_BYTES);
    bank.start(15, 1, 99, b"Kintsugi Full 960x540");
    let mut px = vec![0xFF11_2233u32; 960 * 540];
    assert_eq!(bank.publish_pixels(960, 540, &px), Some(1));
    let mut read_back = vec![0u32; 960 * 540];
    let frame = bank.read(0, &mut read_back).unwrap();
    assert_eq!(frame.seq, 1);
    assert_eq!(frame.width, 960);
    assert_eq!(frame.height, 540);
    assert_eq!(read_back[0], 0xFF11_2233);
    px[10] = 0xAABB_CCDD;
    assert_eq!(bank.publish_pixels(960, 540, &px), Some(2));
    assert_eq!(bank.read(1, &mut read_back).unwrap().seq, 2);
    assert_eq!(read_back[10], 0xAABB_CCDD);

    // TetherScreenShareSimulator 960x540 SXRD / SXIN / XA round-trip.
    let mut sim = TetherScreenShareSimulator::new(960, 540).unwrap();
    sim.start_share(15, 7, b"Tether 960x540");
    let frame0 = vec![0x30u8; 960 * 540 * 4];
    let sxrd0 = sim.publish_host_frame(100, &frame0).unwrap().unwrap();
    assert_eq!(&sxrd0[..4], b"SXRD");
    // Respects 66 ms pacing interval.
    assert!(sim.publish_host_frame(150, &frame0).unwrap().is_none());

    let mut remote_fb = vec![0u8; 960 * 540 * 4];
    let dec0 = sim.apply_remote_sxrd(&sxrd0, &mut remote_fb).unwrap();
    assert!(dec0.keyframe);
    assert_eq!(remote_fb, frame0);

    let mut frame1 = frame0.clone();
    for y in 16..32 {
        for x in 16..32 {
            let off = (y * 960 + x) * 4;
            frame1[off..off + 4].copy_from_slice(&[0xEE, 0x44, 0x22, 0xFF]);
        }
    }
    let sxrd1 = sim.publish_host_frame(166, &frame1).unwrap().unwrap();
    let dec1 = sim.apply_remote_sxrd(&sxrd1, &mut remote_fb).unwrap();
    assert!(!dec1.keyframe);
    assert_eq!(dec1.dirty_tiles.len(), 1);
    assert_eq!(remote_fb, frame1);

    let ev = RemoteInputEvent::PointerMove {
        timestamp_us: 123_456,
        x: 480,
        y: 270,
        buttons_mask: 1,
    };
    let sxin = sim.encode_sxin(&ev).unwrap();
    assert_eq!(&sxin[..4], b"SXIN");
    assert_eq!(sxin.len(), 24);
    assert_eq!(sim.receive_sxin(&sxin).unwrap(), ev);

    let pcm: Vec<i16> = (0..960).map(|i| ((i % 64) * 200) as i16).collect();
    let xa = sim.encode_xa_audio(1, 0, &pcm).unwrap();
    assert_eq!(&xa[..2], b"XA");
    let popped = sim.receive_xa_audio(&xa, 10_000).unwrap();
    assert!(!popped.concealed);
    assert_eq!(popped.pcm.len(), pcm.len());
}

#[test]
fn pillar5_scanout_pacer_and_dirty_rect_accumulator() {
    let mut pacer = ScanoutPacer::new();
    pacer.set_refresh_mhz(240_000);
    assert_eq!(pacer.refresh_hz(), 240);
    assert_eq!(pacer.step_us(), 4_167);
    assert!(pacer.due(0));
    assert_eq!(pacer.presented(0), None);
    assert!(!pacer.due(4));
    assert_eq!(pacer.wait(4), 1);
    assert!(pacer.due(5));
    assert_eq!(pacer.presented(5), Some(5));

    pacer.set_refresh_mhz(360_000);
    assert_eq!(pacer.refresh_hz(), 360);
    assert_eq!(pacer.step_us(), 2_778);

    let mut meter = FrameMeter::new();
    meter.set_refresh_mhz(240_000);
    meter.record(2);
    meter.record(6);
    assert_eq!(meter.total_frames(), 2);
    assert_eq!(meter.slow_frames(), 1);

    let mut dirty = DirtyRectAccumulator::new();
    assert!(dirty.is_clean());
    dirty.push(DirtyRect::new(10, 10, 40, 40));
    dirty.push(DirtyRect::new(30, 30, 40, 40));
    assert_eq!(dirty.len(), 1);
    assert_eq!(dirty.rects()[0], DirtyRect::new(10, 10, 60, 60));

    dirty.clear();
    for i in 0..24 {
        dirty.push(DirtyRect::new(i * 64, 0, 16, 16));
    }
    assert_eq!(dirty.len(), MAX_DIRTY_RECTS);
    let (_rects, drained) = dirty.take_all();
    assert_eq!(drained, MAX_DIRTY_RECTS);
    assert!(dirty.is_clean());
}
