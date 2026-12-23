// SPDX-License-Identifier: GPL-3.0-only
#![no_main]

extern crate alloc;

use libfuzzer_sys::fuzz_target;

use patchwork::hybrid_ota::RootDelegation;
use patchwork::ota_delta_server::{
    sha256, BootOutcome, BootSlot, DeltaChunk, DeltaChunkPlan, ManifestSignature, OtaChannel,
    OtaError, OtaFeedClient, OtaSignature, SignedOtaManifest, SlotHealthController, SlotState,
    TrustedOtaKey, DEFAULT_MAX_BOOT_ATTEMPTS,
};
use sex_crypt::hybrid::{blake3_hash, sha384, HybridSignKey, HybridSignature, RootSignKey};
use sex_disk::update::{
    verify_quorum_index, verify_root_delegated_index, Index, QuorumManifest, Slot, State, Trial,
    DEFAULT_EARLY_ATTEMPTS, HYBRID_INDEX_DOMAIN, ROOT_DELEGATION_DOMAIN,
};

const MAX_INPUT_LEN: usize = 8192;
const MAX_FUZZ_IMAGE_LEN: usize = 2048;

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn next_u8(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }

    fn next_bool(&mut self) -> bool {
        (self.next_u8() & 1) != 0
    }

    fn next_u16(&mut self) -> u16 {
        u16::from_le_bytes([self.next_u8(), self.next_u8()])
    }

    fn next_u64(&mut self) -> u64 {
        u64::from_le_bytes([
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
        ])
    }

    fn next_bytes(&mut self, max_len: usize) -> &'a [u8] {
        let want = self.next_u8() as usize;
        let avail = self.data.len().saturating_sub(self.pos);
        let len = want.min(max_len).min(avail);
        let slice = &self.data[self.pos..self.pos + len];
        self.pos += len;
        slice
    }
}

fn pick_channel(b: u8) -> OtaChannel {
    match b % 3 {
        0 => OtaChannel::Stable,
        1 => OtaChannel::Beta,
        _ => OtaChannel::Canary,
    }
}

fn other_channel(ch: OtaChannel) -> OtaChannel {
    match ch {
        OtaChannel::Stable => OtaChannel::Beta,
        OtaChannel::Beta => OtaChannel::Canary,
        OtaChannel::Canary => OtaChannel::Stable,
    }
}

fn make_seed(c: &mut ByteCursor<'_>, salt: u8) -> [u8; 32] {
    let seed = c.next_u8();
    let mut mat = [0u8; 32];
    for (i, b) in mat.iter_mut().enumerate() {
        *b = seed
            .wrapping_mul(31)
            .wrapping_add(salt.wrapping_mul(17))
            .wrapping_add(i as u8);
    }
    mat
}

fn make_hybrid_key(c: &mut ByteCursor<'_>, salt: u8) -> HybridSignKey {
    HybridSignKey::from_seeds(make_seed(c, salt), make_seed(c, salt.wrapping_add(0x55)))
}

fn build_slot_images(c: &mut ByteCursor<'_>) -> (Vec<u8>, Vec<u8>, usize) {
    let base_len = (usize::from(c.next_u8()) % 256) + 64;
    let seed_a = c.next_u8();
    let mut slot_a = Vec::with_capacity(base_len);
    for i in 0..base_len {
        slot_a.push(((i as u32).wrapping_mul(29).wrapping_add(u32::from(seed_a)) & 0xFF) as u8);
    }

    let mut target = slot_a.clone();
    let mut_off = usize::from(c.next_u8()) % target.len();
    let mut_len = (usize::from(c.next_u8()) % 48) + 1;
    let mut_end = mut_off.saturating_add(mut_len).min(target.len());
    let xor_mask = c.next_u8() | 1;
    for b in &mut target[mut_off..mut_end] {
        *b ^= xor_mask;
    }

    let extra = c.next_bytes(64);
    target.extend_from_slice(extra);

    let chunk_size = (usize::from(c.next_u8()) % 96) + 16;
    (slot_a, target, chunk_size)
}

/// Mode 0: Strict anti-rollback epoch downgrade refusal & monotonic epoch latching with Hybrid PQ.
fn fuzz_anti_rollback_epoch(c: &mut ByteCursor<'_>) {
    let channel = pick_channel(c.next_u8());
    let (slot_a, target, chunk_size) = build_slot_images(c);
    let initial_epoch = u64::from(c.next_u16().max(2));
    let k1_sk = make_hybrid_key(c, 0x11);
    let k1 = TrustedOtaKey::active_hybrid("rel-ota-primary", k1_sk.verifying_key(), None);

    let mut client = OtaFeedClient::new(channel, initial_epoch, sha256(&slot_a))
        .with_max_image_bytes(MAX_FUZZ_IMAGE_LEN);
    client.add_trusted_key(k1).unwrap();

    let plan = DeltaChunkPlan::from_images(&slot_a, &target, chunk_size);
    let wire = plan.to_bytes();
    assert_eq!(DeltaChunkPlan::from_bytes(&wire).unwrap(), plan);

    let delta_down = (u64::from(c.next_u8()) % initial_epoch).max(1);
    let downgrade_epoch = initial_epoch - delta_down;
    let mut m_downgrade =
        SignedOtaManifest::from_plan("2026.11.0-old", channel, downgrade_epoch, &plan);
    m_downgrade.sign_with_hybrid("rel-ota-primary", &k1_sk).unwrap();

    assert_eq!(
        client.verify_manifest(&m_downgrade),
        Err(OtaError::RollbackEpochRefused {
            current_epoch: initial_epoch,
            manifest_epoch: downgrade_epoch,
        }),
    );
    assert_eq!(
        client.stage_hotswap_delta(&m_downgrade, &plan, &slot_a),
        Err(OtaError::RollbackEpochRefused {
            current_epoch: initial_epoch,
            manifest_epoch: downgrade_epoch,
        }),
    );
    assert_eq!(client.health().active_slot(), BootSlot::SlotA);
    assert_eq!(client.health().slot_meta(BootSlot::SlotB).state, SlotState::Unbootable);

    let wrong_ch = other_channel(channel);
    let upgrade_epoch = initial_epoch.saturating_add(u64::from(c.next_u8() % 32) + 1);
    let mut m_wrong_ch =
        SignedOtaManifest::from_plan("2026.12.4", wrong_ch, upgrade_epoch, &plan);
    m_wrong_ch.sign_with_hybrid("rel-ota-primary", &k1_sk).unwrap();
    assert_eq!(
        client.stage_hotswap_delta(&m_wrong_ch, &plan, &slot_a),
        Err(OtaError::ChannelMismatch { expected: channel, actual: wrong_ch })
    );
    assert_eq!(client.health().active_slot(), BootSlot::SlotA);

    let mut m_upgrade =
        SignedOtaManifest::from_plan("2026.12.4", channel, upgrade_epoch, &plan);
    m_upgrade.sign_with_hybrid("rel-ota-primary", &k1_sk).unwrap();
    let staged = client
        .stage_hotswap_delta(&m_upgrade, &plan, &slot_a)
        .expect("valid signed upgrade must stage into SlotB");
    assert_eq!(staged.target_slot, BootSlot::SlotB);
    assert_eq!(staged.image_bytes, target);
    assert_eq!(staged.image_sha256, sha256(&target));
    assert!(staged.reboot_required);

    let promoted = client.confirm_boot_health().unwrap();
    assert_eq!(
        promoted,
        BootOutcome::PromotedHealthy {
            slot: BootSlot::SlotB,
            security_epoch: upgrade_epoch,
        }
    );
    assert_eq!(client.current_epoch(), upgrade_epoch);

    let plan_back = DeltaChunkPlan::from_images(&target, &slot_a, chunk_size);
    let regress_epoch = upgrade_epoch - 1;
    let mut m_regress =
        SignedOtaManifest::from_plan("2026.12.3-regress", channel, regress_epoch, &plan_back);
    m_regress.sign_with_hybrid("rel-ota-primary", &k1_sk).unwrap();
    assert_eq!(
        client.stage_hotswap_delta(&m_regress, &plan_back, &target),
        Err(OtaError::RollbackEpochRefused {
            current_epoch: upgrade_epoch,
            manifest_epoch: regress_epoch,
        }),
    );
    assert_eq!(client.health().active_slot(), BootSlot::SlotB);
}

/// Mode 1: Tampered manifest, SLH-DSA root delegation, hybrid/Ed25519 signature & chunk rejection.
fn fuzz_tampered_manifest_and_chunks(c: &mut ByteCursor<'_>) {
    let channel = pick_channel(c.next_u8());
    let (slot_a, target, chunk_size) = build_slot_images(c);
    let current_epoch = u64::from(c.next_u16().max(5));
    let next_epoch = current_epoch.saturating_add(u64::from(c.next_u8() % 16) + 1);

    let root = RootSignKey::from_seeds(
        make_seed(c, 0x01),
        make_seed(c, 0x02),
        make_seed(c, 0x03),
        make_seed(c, 0x04),
    );
    let k1_sk = make_hybrid_key(c, 0x21);
    let k2_seed = make_seed(c, 0x22);
    let k2_kp = ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::new(k2_seed));
    let k_rev_sk = make_hybrid_key(c, 0x23);
    let k_exp_sk = make_hybrid_key(c, 0x24);

    let del1 = RootDelegation::issue(
        &root,
        "quorum-1",
        channel,
        current_epoch,
        next_epoch + 10,
        k1_sk.verifying_key(),
    )
    .unwrap();

    let mut client = OtaFeedClient::new(channel, current_epoch, sha256(&slot_a))
        .with_pinned_root(root.verifying_key())
        .with_signature_threshold(2)
        .unwrap()
        .with_max_image_bytes(MAX_FUZZ_IMAGE_LEN);
    client.install_root_delegation(&del1).unwrap();
    client
        .add_trusted_key(TrustedOtaKey::active_ed25519("quorum-2", *k2_kp.pk, None))
        .unwrap();
    client
        .add_trusted_key(TrustedOtaKey::active_hybrid(
            "quorum-revoked",
            k_rev_sk.verifying_key(),
            None,
        ))
        .unwrap();
    client
        .add_trusted_key(TrustedOtaKey::active_hybrid(
            "quorum-expired",
            k_exp_sk.verifying_key(),
            Some(next_epoch),
        ))
        .unwrap();
    client.revoke_key("quorum-revoked").unwrap();

    let plan = DeltaChunkPlan::from_images(&slot_a, &target, chunk_size);

    let mut m_one = SignedOtaManifest::from_plan("2026.12.5", channel, next_epoch, &plan);
    m_one.sign_with_hybrid("quorum-1", &k1_sk).unwrap();
    assert_eq!(
        client.verify_manifest(&m_one),
        Err(OtaError::InsufficientSignatures { required: 2, valid: 1 })
    );

    let mut m_dup = m_one.clone();
    m_dup.sign_with_hybrid("quorum-1", &k1_sk).unwrap();
    assert_eq!(
        client.verify_manifest(&m_dup),
        Err(OtaError::DuplicateSigner { key_id: "quorum-1".to_string() })
    );

    let mut m_rev = m_one.clone();
    m_rev.sign_with_hybrid("quorum-revoked", &k_rev_sk).unwrap();
    assert_eq!(
        client.verify_manifest(&m_rev),
        Err(OtaError::KeyRevoked { key_id: "quorum-revoked".to_string() })
    );

    let mut m_exp = m_one.clone();
    m_exp.sign_with_hybrid("quorum-expired", &k_exp_sk).unwrap();
    assert_eq!(
        client.verify_manifest(&m_exp),
        Err(OtaError::KeyExpired { key_id: "quorum-expired".to_string() })
    );

    let mut valid_manifest = m_one;
    valid_manifest.sign_with_ed25519("quorum-2", &k2_seed);

    let mut m_bad_sig = valid_manifest.clone();
    if let OtaSignature::Ed25519(ref mut raw) = m_bad_sig.signatures[1].signature {
        raw[usize::from(c.next_u8()) % 64] ^= c.next_u8() | 1;
    }
    assert!(matches!(
        client.stage_hotswap_delta(&m_bad_sig, &plan, &slot_a),
        Err(OtaError::InvalidSignature { .. })
    ));

    let mut m_bad_field = valid_manifest.clone();
    match c.next_u8() % 4 {
        0 => m_bad_field.version.push('X'),
        1 => m_bad_field.target_image_size = m_bad_field.target_image_size.wrapping_add(1),
        2 => m_bad_field.target_image_sha256[usize::from(c.next_u8()) % 32] ^= c.next_u8() | 1,
        _ => m_bad_field.delta_plan_sha256[usize::from(c.next_u8()) % 32] ^= c.next_u8() | 1,
    }
    assert!(matches!(
        client.stage_hotswap_delta(&m_bad_field, &plan, &slot_a),
        Err(OtaError::InvalidSignature { .. })
    ));

    let mut tampered_plan = plan.clone();
    let mut mutated_patch = false;
    for chunk in &mut tampered_plan.chunks {
        if let DeltaChunk::PatchDeltaBytes { data, .. } = chunk {
            if !data.is_empty() {
                let idx = usize::from(c.next_u8()) % data.len();
                data[idx] ^= c.next_u8() | 1;
                mutated_patch = true;
                break;
            }
        }
    }
    if mutated_patch {
        assert!(matches!(
            client.stage_hotswap_delta(&valid_manifest, &tampered_plan, &slot_a),
            Err(OtaError::PlanDigestMismatch { .. })
        ));
    }

    let mut bad_source = slot_a.clone();
    bad_source[0] ^= 0xFF;
    assert!(matches!(
        client.stage_hotswap_delta(&valid_manifest, &plan, &bad_source),
        Err(OtaError::SourceHashMismatch { .. })
    ));
    assert_eq!(client.health().active_slot(), BootSlot::SlotA);
    assert_eq!(client.health().slot_meta(BootSlot::SlotB).state, SlotState::Unbootable);
}

/// Mode 2: 3-failure automatic rollback to Healthy SlotA.
fn fuzz_three_failure_auto_rollback(c: &mut ByteCursor<'_>) {
    let channel = pick_channel(c.next_u8());
    let (slot_a, target, chunk_size) = build_slot_images(c);
    let initial_epoch = u64::from(c.next_u16().max(1));
    let upgrade_epoch = initial_epoch.saturating_add(u64::from(c.next_u8() % 20) + 1);
    let sk = make_hybrid_key(c, 0x31);

    let mut client = OtaFeedClient::new(channel, initial_epoch, sha256(&slot_a))
        .with_max_image_bytes(MAX_FUZZ_IMAGE_LEN);
    client
        .add_trusted_key(TrustedOtaKey::active_hybrid("rel-rollback", sk.verifying_key(), None))
        .unwrap();

    assert_eq!(client.health().max_boot_attempts(), DEFAULT_MAX_BOOT_ATTEMPTS);

    let plan = DeltaChunkPlan::from_images(&slot_a, &target, chunk_size);
    let mut manifest =
        SignedOtaManifest::from_plan("2026.12.6-badboot", channel, upgrade_epoch, &plan);
    manifest.sign_with_hybrid("rel-rollback", &sk).unwrap();

    let staged = client.stage_hotswap_delta(&manifest, &plan, &slot_a).unwrap();
    assert_eq!(staged.target_slot, BootSlot::SlotB);

    assert_eq!(
        client.record_boot_failure().unwrap(),
        BootOutcome::BootAttemptRecorded { slot: BootSlot::SlotB, attempts: 1, max_attempts: 3 }
    );
    assert_eq!(
        client.record_boot_failure().unwrap(),
        BootOutcome::BootAttemptRecorded { slot: BootSlot::SlotB, attempts: 2, max_attempts: 3 }
    );
    assert_eq!(
        client.record_boot_failure().unwrap(),
        BootOutcome::RolledBack {
            failed_slot: BootSlot::SlotB,
            fallback_slot: BootSlot::SlotA,
            fallback_epoch: initial_epoch,
        }
    );
    assert_eq!(client.health().active_slot(), BootSlot::SlotA);
    assert_eq!(client.current_epoch(), initial_epoch);
}

/// Mode 3: Arbitrary fuzzed DeltaChunkPlan wire bytes & SlotHealthController state transitions.
fn fuzz_arbitrary_delta_plan_and_slots(c: &mut ByteCursor<'_>) {
    let raw_wire = c.next_bytes(256);
    if let Ok(decoded) = DeltaChunkPlan::from_bytes(raw_wire) {
        let _ = decoded.canonical_digest();
    }

    let slot_a = c.next_bytes(256).to_vec();
    let max_bytes = (usize::from(c.next_u16()) % MAX_FUZZ_IMAGE_LEN).max(16);

    let chunk_count = usize::from(c.next_u8() % 12);
    let mut chunks = Vec::with_capacity(chunk_count);
    for _ in 0..chunk_count {
        if c.next_bool() {
            let src_offset = if c.next_bool() { u64::from(c.next_u16()) } else { c.next_u64() };
            let len = if c.next_bool() { u64::from(c.next_u16()) } else { c.next_u64() };
            chunks.push(DeltaChunk::CopyFromSlotA { src_offset, len });
        } else {
            let data = c.next_bytes(96).to_vec();
            if c.next_bool() {
                chunks.push(DeltaChunk::patch_bytes(data));
            } else {
                let mut bogus_hash = sha256(&data);
                bogus_hash[usize::from(c.next_u8()) % 32] ^= c.next_u8() | 1;
                chunks.push(DeltaChunk::PatchDeltaBytes { data, chunk_sha256: bogus_hash });
            }
        }
    }

    let source_hash = if c.next_bool() { sha256(&slot_a) } else { make_seed(c, 0x41) };
    let target_hash = make_seed(c, 0x42);
    let target_size = if c.next_bool() { u64::from(c.next_u16()) } else { c.next_u64() };

    let plan = DeltaChunkPlan {
        source_image_sha256: source_hash,
        source_image_size: slot_a.len() as u64,
        target_image_sha256: target_hash,
        target_image_size: target_size,
        chunks,
    };
    let _ = plan.canonical_digest();

    if let Ok(reconstructed) = plan.apply_to_standby(&slot_a, max_bytes) {
        assert!(reconstructed.len() <= max_bytes);
        assert_eq!(reconstructed.len() as u64, plan.target_image_size);
        assert_eq!(sha256(&reconstructed), plan.target_image_sha256);
    }

    let init_epoch = u64::from(c.next_u8()) + 1;
    let max_attempts = (c.next_u8() % 5) + 1;
    let mut ctrl =
        SlotHealthController::new(init_epoch, sha256(&slot_a)).with_max_boot_attempts(max_attempts);
    let steps = usize::from(c.next_u8() % 16) + 2;
    for _ in 0..steps {
        let floor_before = ctrl.highest_healthy_epoch();
        match c.next_u8() % 4 {
            0 => {
                let candidate_epoch = u64::from(c.next_u16());
                let _ = ctrl.mark_standby_bootable(candidate_epoch, target_hash);
            }
            1 | 2 => { let _ = ctrl.record_boot_failure(); }
            _ => { let _ = ctrl.confirm_userspace_health(); }
        }
        assert!(ctrl.highest_healthy_epoch() >= floor_before);
    }

    let mut m = SignedOtaManifest::from_plan("0.0.0-fuzz", OtaChannel::Stable, init_epoch, &plan);
    m.signatures.push(ManifestSignature {
        key_id: "unknown-key".to_string(),
        signature: OtaSignature::Ed25519([0xAA; 64]),
    });
    let client = OtaFeedClient::new(OtaChannel::Stable, init_epoch, sha256(&slot_a));
    assert_eq!(
        client.verify_manifest(&m),
        Err(OtaError::UnknownKey { key_id: "unknown-key".to_string() })
    );
    let _ = HybridSignature::from_bytes(&[]);
}

/// Mode 4: sex-disk::update pre-Files boot counter + State/Index/Quorum parsers & M-of-N verification.
fn fuzz_sex_disk_update_and_boot_counter(c: &mut ByteCursor<'_>, raw: &[u8]) {
    let _ = Index::parse(raw);
    let _ = QuorumManifest::parse(raw);
    let _ = State::parse(raw);

    let init_ver = u64::from(c.next_u16().max(1));
    let init_epoch = init_ver.saturating_add(u64::from(c.next_u8() % 8));
    let cand_ver = init_ver + 1;
    let prev_entry = (u32::from(c.next_u8()) % 4) + 2;
    let mut st = State {
        version: init_ver,
        candidate: cand_ver,
        current: if c.next_bool() { Slot::B } else { Slot::A },
        trial: Trial::Pending,
        prev: prev_entry,
        once: 0,
        attempts: DEFAULT_EARLY_ATTEMPTS,
        epoch: init_epoch,
        prev_epoch: init_epoch,
        candidate_epoch: cand_ver,
    };
    let roundtrip = format!("# SexOS boot menu\n{}DEFAULT_ENTRY={}\n", st.line(), st.default_entry());
    assert_eq!(State::parse(roundtrip.as_bytes()).unwrap(), st);

    assert_eq!(st.default_entry(), 1);
    st = st.on_early_boot(st.current).unwrap();
    assert_eq!(st.attempts, 1);
    assert_eq!(st.default_entry(), 1);
    st = st.on_early_boot(st.current).unwrap();
    assert_eq!(st.attempts, 0);
    assert_eq!(st.default_entry(), prev_entry);
    assert_eq!(st.on_early_boot(st.current), None);

    let failed = st.on_start(st.current.other()).unwrap();
    assert_eq!(failed.trial, Trial::Failed);
    assert_eq!(failed.version, init_ver);
    assert_eq!(failed.default_entry(), prev_entry);

    let hex = |b: &[u8]| -> String { b.iter().map(|x| format!("{x:02x}")).collect() };
    let img = make_seed(c, 0x99);
    let mut padded = vec![0u8; 512];
    padded[..32].copy_from_slice(&img);
    let index_txt = format!(
        "version={cand_ver}\nepoch={}\nchannel=stable\nthreshold=2\nimage=sexos-boot.img\nsha256={}\nsha384={}\nblake3={}\nbytes=512\n",
        init_epoch + 1,
        hex(&sha256(&padded)),
        hex(&sha384(&padded)),
        hex(&blake3_hash(&padded))
    );
    let root = RootSignKey::from_seeds(
        make_seed(c, 0xA1),
        make_seed(c, 0xA2),
        make_seed(c, 0xA3),
        make_seed(c, 0xA4),
    );
    let rel1 = make_hybrid_key(c, 0xB1);
    let rel2 = make_hybrid_key(c, 0xB2);
    let del1 = root.sign(ROOT_DELEGATION_DOMAIN, &rel1.verifying_key().to_bytes()).unwrap();
    let hsig1 = rel1.sign(HYBRID_INDEX_DOMAIN, index_txt.as_bytes()).unwrap();
    assert!(verify_root_delegated_index(
        index_txt.as_bytes(),
        &hsig1.to_bytes(),
        &rel1.verifying_key().to_bytes(),
        &del1.to_bytes(),
        &root.verifying_key().to_bytes(),
    )
    .is_ok());

    let d1 = RootDelegation::issue(&root, "q1", OtaChannel::Stable, 1, init_epoch + 10, rel1.verifying_key()).unwrap();
    let d2 = RootDelegation::issue(&root, "q2", OtaChannel::Stable, 1, init_epoch + 10, rel2.verifying_key()).unwrap();
    let s1 = rel1.sign(HYBRID_INDEX_DOMAIN, index_txt.as_bytes()).unwrap();
    let s2 = rel2.sign(HYBRID_INDEX_DOMAIN, index_txt.as_bytes()).unwrap();
    let q_txt = format!(
        "threshold=2\nchannel=stable\nsigner=q1 {} 1 {} {} {}\nsigner=q2 {} 1 {} {} {}\n",
        hex(&s1.to_bytes()), init_epoch + 10, hex(&d1.release_vk.to_bytes()), hex(&d1.root_signature.to_bytes()),
        hex(&s2.to_bytes()), init_epoch + 10, hex(&d2.release_vk.to_bytes()), hex(&d2.root_signature.to_bytes()),
    );
    let qm = QuorumManifest::parse(q_txt.as_bytes()).unwrap();
    assert!(verify_quorum_index(
        index_txt.as_bytes(),
        &qm,
        2,
        Some("stable"),
        Some(&root.verifying_key().to_bytes()),
        &[],
        &[],
    )
    .is_ok());
}

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > MAX_INPUT_LEN {
        return;
    }

    let mode = data[0];
    let mut cursor = ByteCursor::new(&data[1..]);

    match mode % 6 {
        0 => fuzz_anti_rollback_epoch(&mut cursor),
        1 => fuzz_tampered_manifest_and_chunks(&mut cursor),
        2 => fuzz_three_failure_auto_rollback(&mut cursor),
        3 => fuzz_arbitrary_delta_plan_and_slots(&mut cursor),
        4 => fuzz_sex_disk_update_and_boot_counter(&mut cursor, &data[1..]),
        _ => {
            fuzz_anti_rollback_epoch(&mut cursor);
            fuzz_tampered_manifest_and_chunks(&mut cursor);
            fuzz_three_failure_auto_rollback(&mut cursor);
            fuzz_arbitrary_delta_plan_and_slots(&mut cursor);
            fuzz_sex_disk_update_and_boot_counter(&mut cursor, &data[1..]);
        }
    }
});
