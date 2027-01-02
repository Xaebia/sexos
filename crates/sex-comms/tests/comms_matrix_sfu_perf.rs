// SPDX-License-Identifier: GPL-3.0-only
//! Correctness, adversarial hardening, and `--release` benchmark suite for
//! `sex-comms` (`matrix.rs` and `rtc_sfu.rs`).

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use base64::engine::general_purpose::{STANDARD as B64_STD, URL_SAFE_NO_PAD};
use base64::Engine;
use hmac::{Hmac, Mac};
use serde_json::json;
use sex_comms::matrix::{
    ct_eq, event_to_client_json, CreateRoomRequest, FederationTransaction, KeysClaimRequest,
    KeysQueryRequest, KeysUploadRequest, LoginRequest, MatrixConfig, MatrixCore,
};
use sex_comms::rtc_sfu::{
    IceCandidateMsg, ParticipantRole, RtcSfu, SfuConfig, SimulcastLayer, TrackKind,
};
use sex_comms::storage::{
    CommsStorage, DeviceKeysRecord, MatrixEvent, Membership, MemoryCommsStorage,
};
use sha1::Sha1;
use sha2::Sha256;

const SAMPLE_OFFER_SDP: &str = "\
v=0\r\n\
o=- 424242 2 IN IP4 127.0.0.1\r\n\
s=-\r\n\
t=0 0\r\n\
a=group:BUNDLE 0 1\r\n\
a=ice-options:trickle\r\n\
m=audio 9 UDP/TLS/RTP/SAVPF 111\r\n\
c=IN IP4 0.0.0.0\r\n\
a=mid:0\r\n\
a=sendrecv\r\n\
a=rtcp-mux\r\n\
a=ice-ufrag:aliceufrag\r\n\
a=ice-pwd:alicepassword123456789012\r\n\
a=fingerprint:sha-256 AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99\r\n\
a=setup:actpass\r\n\
a=rtpmap:111 opus/48000/2\r\n\
m=video 9 UDP/TLS/RTP/SAVPF 96 98\r\n\
c=IN IP4 0.0.0.0\r\n\
a=mid:1\r\n\
a=sendrecv\r\n\
a=rtcp-mux\r\n\
a=ice-ufrag:aliceufrag\r\n\
a=ice-pwd:alicepassword123456789012\r\n\
a=fingerprint:sha-256 AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99\r\n\
a=setup:actpass\r\n\
a=rtpmap:96 VP8/90000\r\n\
a=rtpmap:98 VP9/90000\r\n";

fn new_matrix() -> MatrixCore<MemoryCommsStorage> {
    MatrixCore::new(MatrixConfig::default(), MemoryCommsStorage::new())
}

fn new_sfu() -> RtcSfu {
    RtcSfu::new(SfuConfig::default())
}

fn bench_ns(name: &str, warmup: usize, iters: usize, mut f: impl FnMut()) {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_nanos() as u64);
    }
    samples.sort_unstable();
    let min = samples[0];
    let p50 = samples[iters / 2];
    let p99 = samples[(iters * 99) / 100];
    println!(
        "{name:<48} min={:>10.2} us  p50={:>10.2} us  p99={:>10.2} us",
        min as f64 / 1000.0,
        p50 as f64 / 1000.0,
        p99 as f64 / 1000.0
    );
}

#[test]
fn rtc_sfu_room_lifecycle_idempotent_create_and_end_cleanup() {
    let mut sfu = new_sfu();
    assert!(sfu.create_room("", "Empty", "@alice:comms.sexos.local", true, false, 1_000).is_err());

    let call_id = sfu
        .create_room("!r1:comms.sexos.local", "Standup", "@alice:comms.sexos.local", true, false, 1_000)
        .unwrap()
        .call_id
        .clone();
    // Creating the same room again is idempotent and preserves call_id.
    let call_id2 = sfu
        .create_room("!r1:comms.sexos.local", "Renamed", "@bob:comms.sexos.local", false, true, 2_000)
        .unwrap()
        .call_id
        .clone();
    assert_eq!(call_id, call_id2);
    assert_eq!(sfu.list_rooms().len(), 1);

    let pass = sfu
        .create_guest_pass("!r1:comms.sexos.local", "@alice:comms.sexos.local", "Demo", 600, 3, 2_000)
        .unwrap();
    let guest = sfu.redeem_guest_pass(&pass.token, "Guest 1", 2_100).unwrap();
    assert!(sfu.lookup_guest_pass(&pass.token).is_some());
    assert!(sfu.resolve_guest_token(&guest.guest_access_token).is_some());

    // Non-host cannot end room.
    assert!(sfu.end_room("!r1:comms.sexos.local", "@bob:comms.sexos.local").is_err());
    // Host ends room; associated guest passes and tokens are revoked/cleaned up.
    sfu.end_room("!r1:comms.sexos.local", "@alice:comms.sexos.local").unwrap();
    assert!(sfu.get_room("!r1:comms.sexos.local").is_none());
    assert!(sfu.lookup_guest_pass(&pass.token).is_none());
    assert!(sfu.resolve_guest_token(&guest.guest_access_token).is_none());
}

#[test]
fn rtc_sfu_hmac_turn_and_guest_pass_match_reference() {
    let sfu = new_sfu();
    let ice = sfu.mint_ice_credentials("@alice:comms.sexos.local", 3600, 1_700_000_000);
    assert_eq!(ice.expires_at_secs, 1_700_003_600);
    assert_eq!(ice.username, "1700003600:@alice:comms.sexos.local");
    assert_eq!(ice.urls.len(), 3);

    // Cross-check HMAC-SHA1 against `hmac` crate.
    let mut mac1 = Hmac::<Sha1>::new_from_slice(sfu.config.turn_shared_secret.as_bytes()).unwrap();
    mac1.update(ice.username.as_bytes());
    let expected_cred = B64_STD.encode(mac1.finalize().into_bytes());
    assert_eq!(ice.credential, expected_cred);

    // TTL clamping: below 60 clamps to 60; above 86_400 clamps to 86_400.
    assert_eq!(sfu.mint_ice_credentials("@a:x", 1, 100).expires_at_secs, 160);
    assert_eq!(sfu.mint_ice_credentials("@a:x", 999_999, 100).expires_at_secs, 86_500);

    // Cross-check guest pass HMAC-SHA256 signature against `hmac` crate.
    let mut sfu = sfu;
    sfu.create_room("!sig:comms.sexos.local", "Sig", "@host:comms.sexos.local", true, false, 10_000)
        .unwrap();
    let pass = sfu
        .create_guest_pass("!sig:comms.sexos.local", "@host:comms.sexos.local", "L", 300, 2, 10_000)
        .unwrap();
    let mut mac2 = Hmac::<Sha256>::new_from_slice(sfu.config.guest_pass_secret.as_bytes()).unwrap();
    mac2.update(pass.pass_id.as_bytes());
    mac2.update(b":");
    mac2.update(pass.room_id.as_bytes());
    mac2.update(b":");
    mac2.update(&pass.expires_at_ms.to_le_bytes());
    let expected_sig = URL_SAFE_NO_PAD.encode(&mac2.finalize().into_bytes()[..16]);
    assert_eq!(pass.token, format!("mp_guest_{}_{}", pass.pass_id, expected_sig));
}

#[test]
fn rtc_sfu_guest_pass_capacity_does_not_burn_use_and_kick_revokes_token() {
    let mut sfu = new_sfu();
    sfu.config.default_max_participants = 2;
    let rid = "!cap:comms.sexos.local";
    sfu.create_room(rid, "Cap", "@host:comms.sexos.local", true, false, 1_000)
        .unwrap();
    let (host, _) = sfu.join_room(rid, "@host:comms.sexos.local", "D1", "Host", 1_100).unwrap();
    let pass = sfu.create_guest_pass(rid, "@host:comms.sexos.local", "One", 600, 1, 1_200).unwrap();

    // First guest fills room (2/2).
    let g1 = sfu.redeem_guest_pass(&pass.token, "  Alice Guest  ", 1_300).unwrap();
    assert_eq!(g1.display_name, "Alice Guest");
    assert!(sfu.resolve_guest_token(&g1.guest_access_token).is_some());

    // Create a second pass; redeeming while full must fail WITHOUT burning its use count.
    let pass2 = sfu.create_guest_pass(rid, "@host:comms.sexos.local", "Two", 600, 1, 1_350).unwrap();
    assert!(sfu.redeem_guest_pass(&pass2.token, "Bob Guest", 1_400).is_err());
    assert_eq!(sfu.lookup_guest_pass(&pass2.token).unwrap().uses, 0);

    // Host kicks g1 -> E2EE epoch rotates, guest token is revoked, and slot opens for pass2.
    let epoch_before = sfu.get_room(rid).unwrap().e2ee_key_epoch;
    let epoch_after = sfu.kick_participant(rid, &host.participant_id, &g1.participant_id).unwrap();
    assert_eq!(epoch_after, epoch_before + 1);
    assert!(sfu.resolve_guest_token(&g1.guest_access_token).is_none());

    // Now pass2 succeeds with default trimmed name when blank.
    let g2 = sfu.redeem_guest_pass(&pass2.token, "   ", 1_500).unwrap();
    assert_eq!(g2.display_name, "Multipass Guest");
    assert_eq!(sfu.lookup_guest_pass(&pass2.token).unwrap().uses, 1);
}

#[test]
fn rtc_sfu_simulcast_routing_50_plus_subscribers_and_moderation() {
    let mut sfu = new_sfu();
    sfu.config.default_max_participants = 64;
    let rid = "!sfu50:comms.sexos.local";
    sfu.create_room(rid, "All Hands", "@host:comms.sexos.local", true, false, 1_000)
        .unwrap();
    let (host, _) = sfu.join_room(rid, "@host:comms.sexos.local", "DH", "Host", 1_100).unwrap();

    let mut subs = Vec::new();
    for i in 0..55 {
        let uid = format!("@u{i}:comms.sexos.local");
        let (p, _) = sfu.join_room(rid, &uid, "D1", &uid, 1_200 + i as u64).unwrap();
        subs.push(p.participant_id);
    }

    let cam = sfu.publish_track(rid, &host.participant_id, TrackKind::Camera, 0x1111).unwrap();
    let scr = sfu.publish_track(rid, &host.participant_id, TrackKind::ScreenShare4K60, 0x2222).unwrap();
    let mic = sfu.publish_track(rid, &host.participant_id, TrackKind::MicrophoneOpus, 0x3333).unwrap();

    // Initially all 55 subs are on High for Camera, Ultra4K60 for ScreenShare, Low for Mic.
    assert_eq!(sfu.route_media_packet(rid, &cam.track_id, SimulcastLayer::High).unwrap().len(), 55);
    assert_eq!(sfu.route_media_packet(rid, &scr.track_id, SimulcastLayer::Ultra4K60).unwrap().len(), 55);
    assert_eq!(sfu.route_media_packet(rid, &mic.track_id, SimulcastLayer::Low).unwrap().len(), 55);

    // Move subs into Low/Medium/High buckets and verify exact membership counts.
    for (i, sub) in subs.iter().enumerate() {
        let target = match i % 3 {
            0 => SimulcastLayer::Low,
            1 => SimulcastLayer::Medium,
            _ => SimulcastLayer::High,
        };
        sfu.select_simulcast_layer(rid, sub, &cam.track_id, target).unwrap();
    }
    let low = sfu.route_media_packet(rid, &cam.track_id, SimulcastLayer::Low).unwrap();
    let med = sfu.route_media_packet(rid, &cam.track_id, SimulcastLayer::Medium).unwrap();
    let high = sfu.route_media_packet(rid, &cam.track_id, SimulcastLayer::High).unwrap();
    assert_eq!(low.len(), 19);
    assert_eq!(med.len(), 18);
    assert_eq!(high.len(), 18);
    assert_eq!(low.len() + med.len() + high.len(), 55);
    assert!(low.iter().all(|t| t.ssrc == 0x1111 && t.layer == SimulcastLayer::Low));

    // Re-selecting the same layer is idempotent.
    sfu.select_simulcast_layer(rid, &subs[0], &cam.track_id, SimulcastLayer::Low).unwrap();
    assert_eq!(sfu.route_media_packet(rid, &cam.track_id, SimulcastLayer::Low).unwrap().len(), 19);

    // Move sub[0] back to High.
    sfu.select_simulcast_layer(rid, &subs[0], &cam.track_id, SimulcastLayer::High).unwrap();
    assert_eq!(sfu.route_media_packet(rid, &cam.track_id, SimulcastLayer::Low).unwrap().len(), 18);
    assert_eq!(sfu.route_media_packet(rid, &cam.track_id, SimulcastLayer::High).unwrap().len(), 19);

    // Kick sub[0] -> disappears from every track's routing buckets immediately.
    sfu.kick_participant(rid, &host.participant_id, &subs[0]).unwrap();
    assert_eq!(sfu.route_media_packet(rid, &cam.track_id, SimulcastLayer::High).unwrap().len(), 18);
    assert_eq!(sfu.route_media_packet(rid, &scr.track_id, SimulcastLayer::Ultra4K60).unwrap().len(), 54);
    assert_eq!(sfu.route_media_packet(rid, &mic.track_id, SimulcastLayer::Low).unwrap().len(), 54);

    // Muting camera stops camera routing without affecting audio or screen-share.
    sfu.set_muted(rid, &host.participant_id, &host.participant_id, None, Some(true)).unwrap();
    assert!(sfu.route_media_packet(rid, &cam.track_id, SimulcastLayer::High).unwrap().is_empty());
    assert_eq!(sfu.route_media_packet(rid, &mic.track_id, SimulcastLayer::Low).unwrap().len(), 54);
    assert_eq!(sfu.route_media_packet(rid, &scr.track_id, SimulcastLayer::Ultra4K60).unwrap().len(), 54);

    // Demoting sub[1] to Listener prevents publishing.
    sfu.set_stage_role(rid, &host.participant_id, &subs[1], ParticipantRole::Listener).unwrap();
    assert!(sfu.publish_track(rid, &subs[1], TrackKind::Camera, 0x9999).is_err());

    // Selecting layer for a brand new subscription creates it and routes cleanly.
    let late = sfu.join_room(rid, "@late:comms.sexos.local", "DL", "Late", 5_000).unwrap().0;
    sfu.select_simulcast_layer(rid, &late.participant_id, &cam.track_id, SimulcastLayer::Low).unwrap();
    sfu.set_muted(rid, &host.participant_id, &host.participant_id, None, Some(false)).unwrap();
    let low_after = sfu.route_media_packet(rid, &cam.track_id, SimulcastLayer::Low).unwrap();
    assert_eq!(low_after.len(), 19);
    assert!(low_after.iter().any(|t| t.subscriber_id == late.participant_id));
}

#[test]
fn rtc_sfu_sdp_offer_answer_and_adversarial_inputs() {
    let mut sfu = new_sfu();
    let rid = "!sdp:comms.sexos.local";
    sfu.create_room(rid, "SDP", "@alice:comms.sexos.local", true, false, 1_000).unwrap();
    let (alice, _) = sfu.join_room(rid, "@alice:comms.sexos.local", "D1", "Alice", 1_100).unwrap();

    // Valid audio+video SDP offer produces valid answer with DTLS fingerprint and simulcast rids.
    let ans = sfu.handle_sdp_offer(rid, &alice.participant_id, SAMPLE_OFFER_SDP).unwrap();
    assert_eq!(ans.sdp_type, "answer");
    assert!(ans.sdp.contains("a=group:BUNDLE 0 1\r\n"));
    assert!(ans.sdp.contains("a=fingerprint:sha-256 "));
    assert!(ans.sdp.contains("a=simulcast:recv q;h;f;uhd\r\n"));
    assert!(!ans.sdp.contains("a=ice-ufrag:sfu_"));
    assert!(ans.negotiated_codecs.contains(&"opus".to_string()));
    assert!(ans.negotiated_codecs.contains(&"VP9".to_string()));

    // Verify fingerprint format: 32 uppercase hex bytes separated by ':'.
    let fp_line = ans.sdp.lines().find(|l| l.starts_with("a=fingerprint:sha-256 ")).unwrap();
    let fp = fp_line.trim_start_matches("a=fingerprint:sha-256 ");
    assert_eq!(fp.len(), 95);
    assert_eq!(fp.split(':').count(), 32);

    // Adversarial SDP payloads: empty, garbage, missing media, oversized.
    assert!(sfu.handle_sdp_offer(rid, &alice.participant_id, "").is_err());
    assert!(sfu.handle_sdp_offer(rid, &alice.participant_id, "v=0\r\n\0\r\n").is_err());
    assert!(sfu
        .handle_sdp_offer(rid, &alice.participant_id, "v=0\r\no=- 1 1 IN IP4 0.0.0.0\r\ns=-\r\nt=0 0\r\n")
        .is_err());
    let huge_sdp = "a".repeat(200_000);
    assert!(sfu.handle_sdp_offer(rid, &alice.participant_id, &huge_sdp).is_err());

    // Adversarial guest pass / candidate / room_id inputs.
    assert!(sfu.create_room("bad\r\nroom", "T", "@a:x", true, false, 1).is_err());
    assert!(sfu.redeem_guest_pass(&"x".repeat(4096), "Bob", 2_000).is_err());
    assert!(sfu
        .add_ice_candidate(
            rid,
            &alice.participant_id,
            IceCandidateMsg {
                candidate: "c".repeat(8192),
                sdp_mid: None,
                sdp_mline_index: None,
            },
        )
        .is_err());
}

#[test]
fn rtc_sfu_layer_selection_and_long_hmac_keys() {
    assert_eq!(SimulcastLayer::for_bitrate_kbps(0, false), SimulcastLayer::Low);
    assert_eq!(SimulcastLayer::for_bitrate_kbps(999, true), SimulcastLayer::Low);
    assert_eq!(SimulcastLayer::for_bitrate_kbps(1_000, false), SimulcastLayer::Medium);
    assert_eq!(SimulcastLayer::for_bitrate_kbps(3_000, false), SimulcastLayer::High);
    assert_eq!(SimulcastLayer::for_bitrate_kbps(12_000, false), SimulcastLayer::High);
    assert_eq!(SimulcastLayer::for_bitrate_kbps(12_000, true), SimulcastLayer::Ultra4K60);

    // Keys longer than the 64-byte HMAC block size must match RFC 2104 exactly.
    let mut cfg = SfuConfig::default();
    cfg.turn_shared_secret = "k".repeat(200);
    cfg.guest_pass_secret = "g".repeat(200);
    let mut sfu = RtcSfu::new(cfg);
    let ice = sfu.mint_ice_credentials("@long:comms.sexos.local", 120, 50_000);
    let mut mac1 = Hmac::<Sha1>::new_from_slice(sfu.config.turn_shared_secret.as_bytes()).unwrap();
    mac1.update(ice.username.as_bytes());
    assert_eq!(ice.credential, B64_STD.encode(mac1.finalize().into_bytes()));

    sfu.create_room("!long:comms.sexos.local", "L", "@h:x", true, false, 1_000).unwrap();
    let pass = sfu.create_guest_pass("!long:comms.sexos.local", "@h:x", "L", 300, 1, 1_000).unwrap();
    let mut mac2 = Hmac::<Sha256>::new_from_slice(sfu.config.guest_pass_secret.as_bytes()).unwrap();
    mac2.update(pass.pass_id.as_bytes());
    mac2.update(b":");
    mac2.update(pass.room_id.as_bytes());
    mac2.update(b":");
    mac2.update(&pass.expires_at_ms.to_le_bytes());
    assert_eq!(
        pass.token,
        format!("mp_guest_{}_{}", pass.pass_id, URL_SAFE_NO_PAD.encode(&mac2.finalize().into_bytes()[..16]))
    );

    // Empty secret keys also work with zero panics and match RFC 2104.
    let mut empty_cfg = SfuConfig::default();
    empty_cfg.turn_shared_secret = String::new();
    empty_cfg.guest_pass_secret = String::new();
    let empty_sfu = RtcSfu::new(empty_cfg);
    let ice_e = empty_sfu.mint_ice_credentials("@e:x", 120, 50_000);
    let mut mac_e = Hmac::<Sha1>::new_from_slice(b"").unwrap();
    mac_e.update(ice_e.username.as_bytes());
    assert_eq!(ice_e.credential, B64_STD.encode(mac_e.finalize().into_bytes()));
}

#[test]
fn matrix_keys_claim_does_not_allocate_unknown_bundles_and_sync_parity() {
    let mut core = new_matrix();
    let alice = core.register_user("alice", Some("pw"), Some("Alice"), None, 1_000).unwrap();
    let bob = core.register_user("bob", Some("pw"), Some("Bob"), None, 1_100).unwrap();
    let alice_s = core.authenticate(&alice.access_token).unwrap();
    let bob_s = core.authenticate(&bob.access_token).unwrap();

    // Claiming keys for unknown users/devices must NOT insert empty bundles into storage.
    let mut claim_map = BTreeMap::new();
    let mut dev_map = BTreeMap::new();
    dev_map.insert("FAKE_DEV".to_string(), "signed_curve25519".to_string());
    claim_map.insert("@ghost:comms.sexos.local".to_string(), dev_map);
    let res = core.keys_claim(&KeysClaimRequest { one_time_keys: claim_map }).unwrap();
    assert!(res["one_time_keys"].as_object().unwrap().is_empty());
    assert!(core.storage.get_key_bundle("@ghost:comms.sexos.local", "FAKE_DEV").is_none());

    // Prefix collision guard: algorithm "curve25519" must NOT match "curve25519_extra:1".
    let mut otks = BTreeMap::new();
    otks.insert("curve25519_extra:1".to_string(), json!({"key": "wrong"}));
    otks.insert("curve25519:1".to_string(), json!({"key": "right"}));
    core.keys_upload(
        &alice_s,
        &KeysUploadRequest {
            device_keys: None,
            one_time_keys: otks,
            fallback_keys: BTreeMap::new(),
        },
    )
    .unwrap();
    let mut req = BTreeMap::new();
    let mut d = BTreeMap::new();
    d.insert(alice.device_id.clone(), "curve25519".to_string());
    req.insert(alice.user_id.clone(), d);
    let claimed = core.keys_claim(&KeysClaimRequest { one_time_keys: req }).unwrap();
    assert!(claimed["one_time_keys"][&alice.user_id][&alice.device_id]["curve25519:1"].is_object());
    assert!(claimed["one_time_keys"][&alice.user_id][&alice.device_id]["curve25519_extra:1"].is_null());

    // Sync parity: initial sync, typing expiration pruning, receipts, federation dedup, depth saturation.
    let room_id = core
        .create_room(
            &alice_s,
            &CreateRoomRequest {
                name: Some("Sync".into()),
                invite: vec![bob.user_id.clone()],
                ..CreateRoomRequest::default()
            },
            2_000,
        )
        .unwrap();
    core.join_room(&bob_s, &room_id, 2_100).unwrap();
    let ev = core
        .send_event(&alice_s, &room_id, "m.room.message", "t1", json!({"msgtype":"m.text","body":"hi"}), 2_200)
        .unwrap();
    // Duplicate txn_id returns identical event.
    let ev_dup = core
        .send_event(&alice_s, &room_id, "m.room.message", "t1", json!({"msgtype":"m.text","body":"hi2"}), 2_201)
        .unwrap();
    assert_eq!(ev.event_id, ev_dup.event_id);

    core.set_typing(&bob_s, &room_id, true, 5_000, 2_300).unwrap();
    core.send_receipt(&bob_s, &room_id, "m.read", &ev.event_id, 2_400).unwrap();

    let s0 = core.sync(&alice_s, None, 2_500).unwrap();
    let batch = s0["next_batch"].as_str().unwrap().to_string();
    assert_eq!(s0["rooms"]["join"][&room_id]["summary"]["m.joined_member_count"], 2);
    assert_eq!(s0["rooms"]["join"][&room_id]["summary"]["m.invited_member_count"], 0);
    let eph = s0["rooms"]["join"][&room_id]["ephemeral"]["events"].as_array().unwrap();
    assert!(eph.iter().any(|e| e["type"] == "m.typing"));
    assert!(eph.iter().any(|e| e["type"] == "m.receipt"));

    // After typing expires, incremental sync emits only receipt (no typing).
    let s1 = core.sync(&alice_s, Some(&batch), 10_000).unwrap();
    let eph1 = s1["rooms"]["join"][&room_id]["ephemeral"]["events"].as_array().unwrap();
    assert!(!eph1.iter().any(|e| e["type"] == "m.typing"));
    assert!(eph1.iter().any(|e| e["type"] == "m.receipt"));

    // Malformed sync token falls back cleanly to 0 without panic.
    let s_bad = core.sync(&alice_s, Some("sNOT_A_NUMBER"), 10_100).unwrap();
    assert!(!s_bad["rooms"]["join"][&room_id]["timeline"]["events"].as_array().unwrap().is_empty());

    // Federation batch containing duplicates within the same transaction + depth u64::MAX.
    let fed = FederationTransaction {
        origin: "remote.example".into(),
        origin_server_ts: 11_000,
        pdus: vec![
            MatrixEvent {
                event_id: "$f1".into(),
                room_id: room_id.clone(),
                sender: "@r:remote.example".into(),
                event_type: "m.room.message".into(),
                state_key: None,
                content: json!({"body":"one"}),
                origin_server_ts: 11_000,
                depth: u64::MAX,
                prev_events: vec![],
                auth_events: vec![],
                stream_pos: 0,
                unsigned: None,
            },
            MatrixEvent {
                event_id: "$f1".into(),
                room_id: room_id.clone(),
                sender: "@r:remote.example".into(),
                event_type: "m.room.message".into(),
                state_key: None,
                content: json!({"body":"dup"}),
                origin_server_ts: 11_001,
                depth: 10,
                prev_events: vec![],
                auth_events: vec![],
                stream_pos: 0,
                unsigned: None,
            },
        ],
    };
    let fr = core.receive_federation_transaction("txn_dup_test", &fed).unwrap();
    assert!(fr["pdus"]["$f1"].is_object());
    let count_f1 = core
        .storage
        .get_room(&room_id)
        .unwrap()
        .timeline
        .iter()
        .filter(|e| e.event_id == "$f1")
        .count();
    assert_eq!(count_f1, 1);

    // Sending another local event after depth == u64::MAX saturates instead of panicking.
    let ev_after = core
        .send_event(&alice_s, &room_id, "m.room.message", "t_sat", json!({"body":"sat"}), 12_000)
        .unwrap();
    assert_eq!(ev_after.depth, u64::MAX);

    // Verify ct_eq parity and adversarial control chars in federation txn.
    assert!(ct_eq(b"abc", b"abc"));
    assert!(!ct_eq(b"abc", b"abd"));
    assert!(core
        .receive_federation_transaction(
            "bad\r\ntxn",
            &FederationTransaction {
                origin: "remote.example".into(),
                origin_server_ts: 12_000,
                pdus: vec![],
            },
        )
        .is_err());

    // Ensure event_to_client_json includes expected fields and matches room membership.
    let ej = event_to_client_json(&ev_after);
    assert_eq!(ej["event_id"], ev_after.event_id);
    assert_eq!(
        core.storage.get_room(&room_id).unwrap().members.get(&alice.user_id).copied(),
        Some(Membership::Join)
    );
}

#[test]
#[ignore]
fn bench_comms_matrix_sfu_release() {
    // --- RTC SFU Benchmarks ---
    let mut sfu = new_sfu();
    sfu.config.default_max_participants = 64;
    let rid = "!bench:comms.sexos.local";
    sfu.create_room(rid, "Bench 4K60", "@host:comms.sexos.local", true, false, 1_000).unwrap();
    let (host, _) = sfu.join_room(rid, "@host:comms.sexos.local", "DH", "Host", 1_100).unwrap();

    let mut subs = Vec::with_capacity(60);
    for i in 0..60 {
        let uid = format!("@sub{i}:comms.sexos.local");
        let (p, _) = sfu.join_room(rid, &uid, "D1", &uid, 1_200 + i as u64).unwrap();
        subs.push(p.participant_id);
    }

    // Publish 10 tracks (600 total subscriptions in room!)
    let mut tracks = Vec::with_capacity(10);
    for t in 0..10u32 {
        let kind = match t % 3 {
            0 => TrackKind::Camera,
            1 => TrackKind::ScreenShare4K60,
            _ => TrackKind::MicrophoneOpus,
        };
        tracks.push(sfu.publish_track(rid, &host.participant_id, kind, 10_000 + t).unwrap());
    }
    let hot_cam = tracks[0].track_id.clone();
    for (i, sub) in subs.iter().enumerate() {
        let layer = match i % 4 {
            0 => SimulcastLayer::Low,
            1 => SimulcastLayer::Medium,
            2 => SimulcastLayer::High,
            _ => SimulcastLayer::Ultra4K60,
        };
        sfu.select_simulcast_layer(rid, sub, &hot_cam, layer).unwrap();
    }

    bench_ns("sfu_route_media_packet_60subs_10tracks", 100, 1000, || {
        let out = sfu.route_media_packet(rid, &hot_cam, SimulcastLayer::High).unwrap();
        black_box(out);
    });

    bench_ns("sfu_route_media_packet_100_pkts_mixed", 20, 200, || {
        let mut total = 0usize;
        for (i, trk) in tracks.iter().enumerate() {
            let layer = match trk.kind {
                TrackKind::MicrophoneOpus => SimulcastLayer::Low,
                TrackKind::ScreenShare4K60 => SimulcastLayer::Ultra4K60,
                TrackKind::Camera => match i % 3 {
                    0 => SimulcastLayer::High,
                    1 => SimulcastLayer::Medium,
                    _ => SimulcastLayer::Low,
                },
            };
            let out = sfu.route_media_packet(rid, &trk.track_id, layer).unwrap();
            total += out.len();
            black_box(out);
        }
        black_box(total);
    });

    let mut toggle = 0usize;
    bench_ns("sfu_select_simulcast_layer_60subs", 50, 500, || {
        let layer = if toggle % 2 == 0 {
            SimulcastLayer::Low
        } else {
            SimulcastLayer::High
        };
        toggle += 1;
        sfu.select_simulcast_layer(rid, &subs[toggle % subs.len()], &hot_cam, layer).unwrap();
    });

    bench_ns("sfu_handle_sdp_offer_av", 30, 300, || {
        let ans = sfu.handle_sdp_offer(rid, &host.participant_id, SAMPLE_OFFER_SDP).unwrap();
        black_box(ans);
    });

    bench_ns("sfu_mint_ice_credentials", 50, 500, || {
        let ice = sfu.mint_ice_credentials("@alice:comms.sexos.local", 3600, 1_700_000_000);
        black_box(ice);
    });

    let mut pass_sfu = new_sfu();
    pass_sfu.config.default_max_participants = 2_000;
    pass_sfu.create_room("!gp:comms.sexos.local", "GP", "@h:x", true, false, 1_000).unwrap();
    let pass = pass_sfu
        .create_guest_pass("!gp:comms.sexos.local", "@h:x", "Bench", 86_400, 1_000_000, 1_000)
        .unwrap();
    let mut gp_ts = 2_000u64;
    bench_ns("sfu_create_guest_pass", 30, 300, || {
        gp_ts += 1;
        let p = pass_sfu
            .create_guest_pass("!gp:comms.sexos.local", "@h:x", "Bench", 3600, 5, gp_ts)
            .unwrap();
        black_box(p);
    });
    bench_ns("sfu_redeem_guest_pass", 20, 200, || {
        gp_ts += 1;
        let g = pass_sfu.redeem_guest_pass(&pass.token, "Guest", gp_ts).unwrap();
        black_box(g);
    });

    bench_ns("sfu_visit_forward_targets_60subs_0alloc", 100, 1000, || {
        let mut count = 0usize;
        let n = sfu
            .visit_forward_targets(rid, &hot_cam, SimulcastLayer::High, |sub, ssrc, _layer| {
                count += sub.len() + (ssrc & 1) as usize;
            })
            .unwrap();
        black_box((n, count));
    });

    // --- Matrix Benchmarks ---
    let mut core = new_matrix();
    let alice = core.register_user("alice", Some("pw"), Some("Alice"), None, 1_000).unwrap();
    let alice_s = core.authenticate(&alice.access_token).unwrap();

    let mut users = Vec::with_capacity(20);
    for i in 0..20 {
        let u = core
            .register_user(&format!("user{i}"), Some("pw"), Some("User"), None, 2_000 + i as u64)
            .unwrap();
        let s = core.authenticate(&u.access_token).unwrap();
        let mut otks = BTreeMap::new();
        for k in 0..20 {
            otks.insert(format!("signed_curve25519:KEY{k:04}"), json!({"key": "AAAA"}));
        }
        core.keys_upload(
            &s,
            &KeysUploadRequest {
                device_keys: Some(DeviceKeysRecord {
                    user_id: u.user_id.clone(),
                    device_id: u.device_id.clone(),
                    algorithms: vec!["m.olm.v1.curve25519-aes-sha2".into()],
                    keys: BTreeMap::from([(format!("curve25519:{}", u.device_id), "PK".into())]),
                    signatures: BTreeMap::new(),
                    unsigned: None,
                }),
                one_time_keys: otks,
                fallback_keys: BTreeMap::new(),
            },
        )
        .unwrap();
        users.push((u, s));
    }

    let mut rooms = Vec::with_capacity(8);
    for r in 0..8 {
        let rid = core
            .create_room(
                &alice_s,
                &CreateRoomRequest {
                    name: Some(format!("Room {r}")),
                    invite: users.iter().take(5).map(|(u, _)| u.user_id.clone()).collect(),
                    ..CreateRoomRequest::default()
                },
                5_000 + r as u64,
            )
            .unwrap();
        for (u, s) in users.iter().take(5) {
            core.join_room(s, &rid, 6_000 + r as u64).unwrap();
            let _ = u;
        }
        for m in 0..50 {
            core.send_event(
                &alice_s,
                &rid,
                "m.room.message",
                &format!("init_{r}_{m}"),
                json!({"msgtype":"m.text","body":"hello matrix world"}),
                7_000 + m as u64,
            )
            .unwrap();
        }
        rooms.push(rid);
    }

    let mut txn_seq = 0u64;
    let hot_room = rooms[0].clone();
    bench_ns("matrix_send_event_append", 50, 500, || {
        txn_seq += 1;
        let ev = core
            .send_event(
                &alice_s,
                &hot_room,
                "m.room.message",
                &format!("bench_{txn_seq}"),
                json!({"msgtype":"m.text","body":"benchmark payload"}),
                20_000 + txn_seq,
            )
            .unwrap();
        black_box(ev);
    });

    let sync_full = core.sync(&alice_s, None, 30_000).unwrap();
    let latest_batch = sync_full["next_batch"].as_str().unwrap().to_string();
    core.set_typing(&users[0].1, &hot_room, true, 60_000, 30_100).unwrap();

    bench_ns("matrix_sync_initial_8rooms_50msgs", 20, 100, || {
        let out = core.sync(&alice_s, None, 31_000).unwrap();
        black_box(out);
    });

    core.send_event(
        &alice_s,
        &hot_room,
        "m.room.message",
        "inc_1",
        json!({"msgtype":"m.text","body":"delta"}),
        32_000,
    )
    .unwrap();
    bench_ns("matrix_sync_incremental_1new_8rooms", 30, 300, || {
        let out = core.sync(&alice_s, Some(&latest_batch), 32_100).unwrap();
        black_box(out);
    });

    let mut q_map = BTreeMap::new();
    for (u, _) in &users {
        q_map.insert(u.user_id.clone(), vec![]);
    }
    let query_req = KeysQueryRequest { device_keys: q_map };
    bench_ns("matrix_keys_query_20users", 30, 300, || {
        let out = core.keys_query(&query_req).unwrap();
        black_box(out);
    });

    let mut fed_seq = 0u64;
    bench_ns("matrix_federation_ingest_32pdus", 10, 50, || {
        fed_seq += 1;
        let pdus: Vec<MatrixEvent> = (0..32)
            .map(|i| MatrixEvent {
                event_id: format!("$fed_{fed_seq}_{i}"),
                room_id: hot_room.clone(),
                sender: "@remote:other.example".into(),
                event_type: "m.room.message".into(),
                state_key: None,
                content: json!({"msgtype":"m.text","body":"federated"}),
                origin_server_ts: 40_000 + fed_seq,
                depth: 1000 + i,
                prev_events: vec![],
                auth_events: vec![],
                stream_pos: 0,
                unsigned: None,
            })
            .collect();
        let txn = FederationTransaction {
            origin: "other.example".into(),
            origin_server_ts: 40_000 + fed_seq,
            pdus,
        };
        let out = core
            .receive_federation_transaction(&format!("ftxn_{fed_seq}"), &txn)
            .unwrap();
        black_box(out);
    });

    let sample_ev = core.storage.get_room(&hot_room).unwrap().timeline[0].clone();
    bench_ns("matrix_event_to_client_json", 100, 1000, || {
        let v = event_to_client_json(&sample_ev);
        black_box(v);
    });

    let _ = core.login(
        &LoginRequest {
            login_type: "m.login.password".into(),
            user: Some("alice".into()),
            identifier: None,
            password: Some("pw".into()),
            token: None,
            device_id: None,
            initial_device_display_name: None,
        },
        50_000,
    );
}
