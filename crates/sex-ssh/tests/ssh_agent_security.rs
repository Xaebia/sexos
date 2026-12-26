// SPDX-License-Identifier: GPL-3.0-only
//! Security and wire-framing regression tests for `sex_ssh::ssh_agent`.

use sex_ssh::keys::verify_host;
use sex_ssh::ssh_agent::{
    decode_packet, decode_reply, encode_packet, AgentError, AgentMsg, AgentReply, AllowAllCollar,
    CollarSignPrompt, DenyAllCollar, KeyConstraint, SshAgent, DEFAULT_KDF_ITERATIONS,
    KDF_SALT_LEN, MAX_AGENT_PACKET_LEN, MIN_KDF_ITERATIONS, SSH_AGENTC_ADD_ID_CONSTRAINED,
    SSH_AGENTC_LOCK, SSH_AGENTC_UNLOCK, SSH_AGENT_CONSTRAIN_CONFIRM, SSH_AGENT_IDENTITIES_ANSWER,
};
use sex_ssh::wire::Writer;

fn frame(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + payload.len());
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(payload);
    out
}

#[test]
fn wrong_passphrase_preserves_all_keys_and_valid_unlock_signs_identically() {
    let mut agent = SshAgent::new();
    let mut consent = AllowAllCollar;

    let b0 = agent.add_ed25519_seed([0x11; 32], "k0", &[], 10).unwrap();
    let b1 = agent.add_ed25519_seed([0x22; 32], "k1", &[], 10).unwrap();
    let b2 = agent.add_ed25519_seed([0x33; 32], "k2", &[], 10).unwrap();

    let payload = b"verify-every-key-after-failed-unlock";
    let sig0 = agent.sign_wire(&b0, payload, 10, &mut consent).unwrap();
    let sig1 = agent.sign_wire(&b1, payload, 10, &mut consent).unwrap();
    let sig2 = agent.sign_wire(&b2, payload, 10, &mut consent).unwrap();

    assert_eq!(
        agent.lock_with_salt(b"real-passphrase", [0x42; KDF_SALT_LEN], MIN_KDF_ITERATIONS, 11),
        AgentReply::Success
    );
    assert!(agent.is_locked());
    assert_eq!(agent.kdf_salt(), Some([0x42; KDF_SALT_LEN]));
    assert_eq!(agent.kdf_iterations(), Some(MIN_KDF_ITERATIONS));

    // Multiple wrong-passphrase attempts must leave the agent locked and intact.
    for wrong in [&b""[..], b"real-passphras", b"real-passphrase!", b"completely-wrong"] {
        assert_eq!(
            agent.handle_message(
                AgentMsg::Unlock {
                    passphrase: wrong.to_vec()
                },
                12,
                &mut consent
            ),
            AgentReply::Failure
        );
        assert!(agent.is_locked());
        assert!(agent.list_identities(12).is_empty());
        assert!(agent.sign_wire(&b0, payload, 12, &mut consent).is_none());
    }

    // Mutations must be refused while locked.
    assert_eq!(
        agent.add_ed25519_seed([0x44; 32], "blocked", &[], 12),
        Err(AgentError::Locked)
    );
    assert_eq!(
        agent.handle_message(AgentMsg::RemoveIdentity { key_blob: b0.clone() }, 12, &mut consent),
        AgentReply::Failure
    );

    // Valid passphrase unlocks and every key still produces the exact same signature.
    assert_eq!(
        agent.handle_message(
            AgentMsg::Unlock {
                passphrase: b"real-passphrase".to_vec()
            },
            13,
            &mut consent
        ),
        AgentReply::Success
    );
    assert!(!agent.is_locked());
    assert_eq!(agent.kdf_salt(), None);
    assert_eq!(agent.kdf_iterations(), None);

    let after0 = agent.sign_wire(&b0, payload, 13, &mut consent).unwrap();
    let after1 = agent.sign_wire(&b1, payload, 13, &mut consent).unwrap();
    let after2 = agent.sign_wire(&b2, payload, 13, &mut consent).unwrap();
    assert_eq!(after0, sig0);
    assert_eq!(after1, sig1);
    assert_eq!(after2, sig2);
    verify_host("ssh-ed25519", &b0, &after0, payload).unwrap();
    verify_host("ssh-ed25519", &b1, &after1, payload).unwrap();
    verify_host("ssh-ed25519", &b2, &after2, payload).unwrap();
}

#[test]
fn auto_generated_salts_are_unique_across_instances_and_relocks() {
    let mut a1 = SshAgent::new();
    let mut a2 = SshAgent::new();
    let mut consent = DenyAllCollar;

    let blob = a1.add_ed25519_seed([0x55; 32], "same", &[], 100).unwrap();
    a2.add_ed25519_seed([0x55; 32], "same", &[], 100).unwrap();

    // Lock both agents with the identical key, passphrase, and timestamp.
    assert_eq!(
        a1.handle_message(
            AgentMsg::Lock {
                passphrase: b"same-pass".to_vec()
            },
            100,
            &mut consent
        ),
        AgentReply::Success
    );
    assert_eq!(
        a2.handle_message(
            AgentMsg::Lock {
                passphrase: b"same-pass".to_vec()
            },
            100,
            &mut consent
        ),
        AgentReply::Success
    );
    assert_eq!(a1.kdf_iterations(), Some(DEFAULT_KDF_ITERATIONS));
    assert_eq!(a2.kdf_iterations(), Some(DEFAULT_KDF_ITERATIONS));
    let s1 = a1.kdf_salt().expect("salt 1");
    let s2 = a2.kdf_salt().expect("salt 2");
    assert_ne!(s1, s2, "distinct agent instances must not reuse KDF salt");

    // Unlock and re-lock a1 with the same passphrase and timestamp; salt must rotate.
    assert_eq!(
        a1.handle_message(
            AgentMsg::Unlock {
                passphrase: b"same-pass".to_vec()
            },
            100,
            &mut consent
        ),
        AgentReply::Success
    );
    assert_eq!(
        a1.handle_message(
            AgentMsg::Lock {
                passphrase: b"same-pass".to_vec()
            },
            100,
            &mut consent
        ),
        AgentReply::Success
    );
    let s1_relock = a1.kdf_salt().expect("relock salt");
    assert_ne!(s1, s1_relock, "re-lock must generate a fresh salt");
    assert_ne!(s2, s1_relock);

    // Unlock succeeds and key still signs cleanly.
    assert_eq!(
        a1.handle_message(
            AgentMsg::Unlock {
                passphrase: b"same-pass".to_vec()
            },
            101,
            &mut consent
        ),
        AgentReply::Success
    );
    let sig = a1.sign_wire(&blob, b"after-relock", 101, &mut consent).unwrap();
    verify_host("ssh-ed25519", &blob, &sig, b"after-relock").unwrap();
}

#[test]
fn weak_iterations_and_empty_passphrase_rejected_by_lock_with_salt() {
    let mut agent = SshAgent::new();
    let blob = agent.add_ed25519_seed([0x61; 32], "k", &[], 1).unwrap();
    let mut consent = AllowAllCollar;

    assert_eq!(
        agent.lock_with_salt(b"good-pw", [0x12; KDF_SALT_LEN], MIN_KDF_ITERATIONS - 1, 2),
        AgentReply::Failure
    );
    assert_eq!(
        agent.lock_with_salt(b"good-pw", [0x12; KDF_SALT_LEN], 0, 2),
        AgentReply::Failure
    );
    assert_eq!(
        agent.lock_with_salt(b"", [0x12; KDF_SALT_LEN], MIN_KDF_ITERATIONS, 2),
        AgentReply::Failure
    );
    assert!(!agent.is_locked());
    assert!(agent.sign_wire(&blob, b"still-unlocked", 2, &mut consent).is_some());
}

#[test]
fn pruning_earlier_expired_key_while_locked_does_not_break_unlock_of_later_keys() {
    let mut agent = SshAgent::new();
    let mut consent = AllowAllCollar;

    let expiring = agent
        .add_ed25519_seed([0x71; 32], "expiring", &[KeyConstraint::LifetimeSecs(10)], 100)
        .unwrap();
    let survivor = agent
        .add_ed25519_seed([0x72; 32], "survivor", &[KeyConstraint::ConfirmCollar], 100)
        .unwrap();
    let survivor_sig_before = agent.sign_wire(&survivor, b"check", 100, &mut consent).unwrap();

    assert_eq!(
        agent.lock_with_salt(b"pw", [0x99; KDF_SALT_LEN], MIN_KDF_ITERATIONS, 105),
        AgentReply::Success
    );

    // At t=120, key #0 expires and shifts key #1 to index 0 before unsealing.
    assert_eq!(
        agent.handle_message(
            AgentMsg::Unlock {
                passphrase: b"pw".to_vec()
            },
            120,
            &mut consent
        ),
        AgentReply::Success
    );
    assert_eq!(agent.key_count(), 1);
    assert!(agent.sign_wire(&expiring, b"check", 120, &mut consent).is_none());

    // ConfirmCollar must still be enforced on the surviving key after unlock.
    let mut prompted = false;
    let mut deny_cb = |p: &CollarSignPrompt<'_>| {
        prompted = true;
        assert_eq!(p.comment, "survivor");
        false
    };
    assert!(agent.sign_wire(&survivor, b"check", 120, &mut deny_cb).is_none());
    assert!(prompted);

    let survivor_sig_after = agent.sign_wire(&survivor, b"check", 120, &mut consent).unwrap();
    assert_eq!(survivor_sig_after, survivor_sig_before);
}

#[test]
fn oversized_and_oom_wire_frames_rejected_without_allocation_panic() {
    // u32::MAX frame length.
    assert_eq!(decode_packet(&[0xff, 0xff, 0xff, 0xff]), Err(AgentError::PacketTooLarge));
    assert_eq!(decode_reply(&[0xff, 0xff, 0xff, 0xff]), Err(AgentError::PacketTooLarge));

    // MAX_AGENT_PACKET_LEN + 1.
    let over = ((MAX_AGENT_PACKET_LEN as u32) + 1).to_be_bytes();
    assert_eq!(decode_packet(&over), Err(AgentError::PacketTooLarge));
    assert_eq!(decode_reply(&over), Err(AgentError::PacketTooLarge));

    // IdentitiesAnswer claiming 1024 entries with only 5 bytes of payload (must fail before loop).
    let mut w = Writer::new();
    w.byte(SSH_AGENT_IDENTITIES_ANSWER).u32(1024);
    assert_eq!(decode_reply(&frame(&w.finish())), Err(AgentError::Malformed));

    // IdentitiesAnswer claiming 1025 entries (above MAX_IDENTITIES).
    let mut w = Writer::new();
    w.byte(SSH_AGENT_IDENTITIES_ANSWER).u32(1025);
    assert_eq!(decode_reply(&frame(&w.finish())), Err(AgentError::Malformed));

    // AddIdConstrained with 33 constraints (> MAX_CONSTRAINTS = 32).
    let mut w = Writer::new();
    w.byte(SSH_AGENTC_ADD_ID_CONSTRAINED)
        .string(b"ssh-ed25519")
        .string(&[0u8; 32])
        .string(&[0u8; 64])
        .string(b"too-many");
    for _ in 0..33 {
        w.byte(SSH_AGENT_CONSTRAIN_CONFIRM);
    }
    assert_eq!(decode_packet(&frame(&w.finish())), Err(AgentError::Malformed));

    // Trailing bytes on Lock / Unlock packets must fail cleanly.
    let mut w = Writer::new();
    w.byte(SSH_AGENTC_LOCK).string(b"secret").byte(0xaa);
    assert_eq!(decode_packet(&frame(&w.finish())), Err(AgentError::Malformed));

    let mut w = Writer::new();
    w.byte(SSH_AGENTC_UNLOCK).string(b"secret").byte(0xbb);
    assert_eq!(decode_packet(&frame(&w.finish())), Err(AgentError::Malformed));
}

#[test]
fn direct_handle_message_enforces_constraint_and_identity_caps() {
    let mut agent = SshAgent::new();
    let too_many = vec![KeyConstraint::ConfirmCollar; 33];
    assert_eq!(
        agent.add_ed25519_seed([0x10; 32], "too-many", &too_many, 0),
        Err(AgentError::Malformed)
    );
    assert_eq!(agent.key_count(), 0);
    assert_eq!(
        agent.add_ed25519_seed([0u8; 32], "zero", &[], 0),
        Err(AgentError::InvalidKeyMaterial)
    );

    // Full wire round-trip through handle_packet works cleanly.
    let mut consent = AllowAllCollar;
    let lock_wire = encode_packet(&AgentMsg::Lock {
        passphrase: b"wire-lock-pw".to_vec(),
    });
    let r = agent.handle_packet(&lock_wire, 1, &mut consent).unwrap();
    assert_eq!(decode_reply(&r).unwrap().0, AgentReply::Success);
    assert!(agent.is_locked());

    let unlock_wire = encode_packet(&AgentMsg::Unlock {
        passphrase: b"wire-lock-pw".to_vec(),
    });
    let r = agent.handle_packet(&unlock_wire, 2, &mut consent).unwrap();
    assert_eq!(decode_reply(&r).unwrap().0, AgentReply::Success);
    assert!(!agent.is_locked());
}
