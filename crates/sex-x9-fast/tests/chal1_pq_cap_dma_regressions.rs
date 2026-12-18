// SPDX-License-Identifier: GPL-3.0-only
//! Gate 2 reproducible regression tests for `sex-x9-fast` (`pq_cap` and `pku_handoff` DMA boundaries).

use sex_crypt::hybrid::HybridSignKey;
use sex_x9_fast::pku_handoff::{DmaErr, HostDmaLendSimulator};
use sex_x9_fast::pq_cap::{sign_hybrid_cap_uri, verify_hybrid_cap_uri};

#[test]
fn pq_cap_named_ops_must_not_grant_substring_letters() {
    let sk = HybridSignKey::from_seeds([0x11; 32], [0x22; 32]);
    let vk = sk.verifying_key();

    // `ops=write` on LocalSys must only grant "write", NEVER single-letter "r" (read) or "i" (infer).
    let write_tok =
        sign_hybrid_cap_uri("cap://local/sys/gpu?ops=write&exp=5000&pku=3", &sk).unwrap();
    let verified_w = verify_hybrid_cap_uri(&write_tok, Some(&vk), true, 1_000, Some(3)).unwrap();
    assert!(verified_w.allows("local", "/sys/gpu/power", "write", 1_000, Some(3)));
    assert!(
        !verified_w.allows("local", "/sys/gpu/power", "r", 1_000, Some(3)),
        "ops=write must not grant read ('r') via substring match"
    );
    assert!(
        !verified_w.allows("local", "/sys/gpu/power", "i", 1_000, Some(3)),
        "ops=write must not grant infer ('i') via substring match"
    );

    // `ops=infer` on Beau5090Zebra must not grant "r" (read) via substring match.
    let infer_tok =
        sign_hybrid_cap_uri("cap://beau-5090/zebra?ops=infer&exp=5000&pku=5", &sk).unwrap();
    let verified_inf = verify_hybrid_cap_uri(&infer_tok, Some(&vk), true, 1_000, Some(5)).unwrap();
    assert!(verified_inf.allows("beau-5090", "/zebra", "infer", 1_000, Some(5)));
    assert!(
        !verified_inf.allows("beau-5090", "/zebra", "r", 1_000, Some(5)),
        "ops=infer must not grant read ('r') via substring match"
    );
}

#[test]
fn pq_cap_rejects_url_encoded_path_traversal() {
    for bad in [
        "cap://sexfiles/vault/%2e%2e/etc/passwd?ops=r&exp=5000&pku=2",
        "cap://sexfiles/vault/%2E%2E/etc/passwd?ops=r&exp=5000&pku=2",
        "cap://sexfiles/vault/%2fetc/passwd?ops=r&exp=5000&pku=2",
    ] {
        assert!(
            verify_hybrid_cap_uri(bad, None, false, 1_000, None).is_err(),
            "URL-encoded traversal token must be rejected: {bad}"
        );
    }
}

#[test]
fn host_dma_lend_client_rejects_unaligned_va() {
    let mut dma = HostDmaLendSimulator::new(1);
    dma.op_offer(0x1000, 8192).unwrap();
    assert_eq!(
        dma.op_lend_client(1, 2, 0x1001, 4096).unwrap_err(),
        DmaErr::Unaligned,
        "op_lend_client must reject unaligned client virtual address"
    );
}

#[test]
fn host_dma_simulate_access_overflow_increments_fault_counter() {
    let mut dma = HostDmaLendSimulator::new(1);
    let loan = dma.op_lend(1, 0, 4096, 1).unwrap();
    assert_eq!(
        dma.simulate_device_access(loan.device_address, u64::MAX, 1, false)
            .unwrap_err(),
        DmaErr::IommuFault
    );
    assert_eq!(
        dma.op_info().faults,
        1,
        "offset+len overflow IommuFault must increment dma faults counter"
    );
}
