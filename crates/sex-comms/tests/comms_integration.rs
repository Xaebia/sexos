// SPDX-License-Identifier: GPL-3.0-only
//! Integration tests for `sex-comms` (Engine 7: Matrix v1.11 Homeserver + E2EE WebRTC SFU + WebUI).

use std::collections::BTreeMap;
use serde_json::json;

use sex_comms::matrix::{FederationTransaction, LoginRequest};
use sex_comms::rtc_sfu::{ParticipantRole, SimulcastLayer, TrackKind};
use sex_comms::storage::{CommsStorage, MatrixEvent, MemoryCommsStorage};
use sex_comms::{CommsEngine, HttpRequest};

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

fn new_engine() -> CommsEngine<MemoryCommsStorage> {
    CommsEngine::new_in_memory("comms.sexos.local", "https://comms.sexos.local")
}

fn sso_login(engine: &mut CommsEngine<MemoryCommsStorage>, localpart: &str, now_ms: u64) -> (String, String, String) {
    let ticket_resp = engine.handle_http(
        &HttpRequest::new("POST", "/_sex/multipass/v1/sso-token").with_json(&json!({
            "localpart": localpart,
            "multipass_handle": format!("{localpart}.sexos.local"),
            "display_name": localpart
        })),
        now_ms,
    );
    assert_eq!(ticket_resp.status, 200);
    let login_token = ticket_resp.json_body().unwrap()["login_token"]
        .as_str()
        .unwrap()
        .to_string();

    let login_resp = engine.handle_http(
        &HttpRequest::new("POST", "/_matrix/client/v3/login").with_json(&json!({
            "type": "m.login.sso",
            "token": login_token,
            "initial_device_display_name": "SexOS Desktop"
        })),
        now_ms + 100,
    );
    assert_eq!(login_resp.status, 200);
    let body = login_resp.json_body().unwrap();
    (
        body["user_id"].as_str().unwrap().to_string(),
        body["access_token"].as_str().unwrap().to_string(),
        body["device_id"].as_str().unwrap().to_string(),
    )
}

#[test]
fn matrix_multipass_sso_and_one_time_shibari_replay_protection() {
    let mut engine = new_engine();
    let flows = engine.handle_http(&HttpRequest::new("GET", "/_matrix/client/v3/login"), 1_000);
    assert_eq!(flows.status, 200);
    let flows_json = flows.json_body().unwrap();
    assert!(flows_json["flows"]
        .as_array()
        .unwrap()
        .iter()
        .any(|f| f["type"] == "m.login.sso"));

    let ticket = engine
        .matrix
        .create_multipass_sso_token("alice", "alice.sexos.local", Some("Alice"), 60_000, 1_000)
        .unwrap();

    // First exchange succeeds
    let login_req = LoginRequest {
        login_type: "m.login.sso".into(),
        user: None,
        identifier: None,
        password: None,
        token: Some(ticket.login_token.clone()),
        device_id: Some("ALICE_DEV_1".into()),
        initial_device_display_name: Some("Multipass".into()),
    };
    let res = engine.matrix.login(&login_req, 1_500).unwrap();
    assert_eq!(res.user_id, "@alice:comms.sexos.local");
    assert_eq!(res.device_id, "ALICE_DEV_1");

    // Replaying the same Shibari SSO token must fail
    let replay = engine.matrix.login(&login_req, 1_600);
    assert!(replay.is_err());

    // whoami succeeds with token, then fails after logout
    let whoami = engine.handle_http(
        &HttpRequest::new("GET", "/_matrix/client/v3/account/whoami").with_bearer(&res.access_token),
        1_700,
    );
    assert_eq!(whoami.status, 200);
    assert_eq!(whoami.json_body().unwrap()["user_id"], "@alice:comms.sexos.local");

    let logout = engine.handle_http(
        &HttpRequest::new("POST", "/_matrix/client/v3/logout").with_bearer(&res.access_token),
        1_800,
    );
    assert_eq!(logout.status, 200);

    let after_logout = engine.handle_http(
        &HttpRequest::new("GET", "/_matrix/client/v3/account/whoami").with_bearer(&res.access_token),
        1_900,
    );
    assert_eq!(after_logout.status, 401);
}

#[test]
fn matrix_room_dag_messages_e2ee_and_incremental_sync() {
    let mut engine = new_engine();
    let (alice_id, alice_tok, _) = sso_login(&mut engine, "alice", 10_000);
    let (bob_id, bob_tok, _) = sso_login(&mut engine, "bob", 10_200);

    // Alice creates an E2EE private room and invites Bob
    let cr = engine.handle_http(
        &HttpRequest::new("POST", "/_matrix/client/v3/createRoom")
            .with_bearer(&alice_tok)
            .with_json(&json!({
                "name": "Engineering HQ",
                "topic": "Server Edition",
                "visibility": "private",
                "enable_e2ee": true,
                "invite": [bob_id]
            })),
        11_000,
    );
    assert_eq!(cr.status, 200);
    let room_id = cr.json_body().unwrap()["room_id"].as_str().unwrap().to_string();

    // Bob sees the invite in initial sync
    let bob_sync0 = engine.handle_http(
        &HttpRequest::new("GET", "/_matrix/client/v3/sync").with_bearer(&bob_tok),
        11_100,
    );
    assert_eq!(bob_sync0.status, 200);
    let bob_sync0_json = bob_sync0.json_body().unwrap();
    assert!(bob_sync0_json["rooms"]["invite"][&room_id].is_object());

    // Bob joins the room
    let join_resp = engine.handle_http(
        &HttpRequest::new("POST", &format!("/_matrix/client/v3/rooms/{room_id}/join"))
            .with_bearer(&bob_tok),
        11_200,
    );
    assert_eq!(join_resp.status, 200);

    // Alice initial sync gets batch token
    let alice_sync1 = engine.handle_http(
        &HttpRequest::new("GET", "/_matrix/client/v3/sync").with_bearer(&alice_tok),
        11_300,
    );
    let batch1 = alice_sync1.json_body().unwrap()["next_batch"]
        .as_str()
        .unwrap()
        .to_string();

    // Alice sends a plaintext message (with idempotent txn_id) and an encrypted Megolm event
    let send1 = engine.handle_http(
        &HttpRequest::new(
            "PUT",
            &format!("/_matrix/client/v3/rooms/{room_id}/send/m.room.message/txn_001"),
        )
        .with_bearer(&alice_tok)
        .with_json(&json!({ "msgtype": "m.text", "body": "Hello SexOS Comms!" })),
        12_000,
    );
    assert_eq!(send1.status, 200);
    let ev1_id = send1.json_body().unwrap()["event_id"].as_str().unwrap().to_string();

    // Duplicate txn_id returns the exact same event_id
    let send1_dup = engine.handle_http(
        &HttpRequest::new(
            "PUT",
            &format!("/_matrix/client/v3/rooms/{room_id}/send/m.room.message/txn_001"),
        )
        .with_bearer(&alice_tok)
        .with_json(&json!({ "msgtype": "m.text", "body": "Hello SexOS Comms!" })),
        12_050,
    );
    assert_eq!(send1_dup.json_body().unwrap()["event_id"].as_str().unwrap(), ev1_id);

    let send_enc = engine.handle_http(
        &HttpRequest::new(
            "PUT",
            &format!("/_matrix/client/v3/rooms/{room_id}/send/m.room.encrypted/txn_002"),
        )
        .with_bearer(&alice_tok)
        .with_json(&json!({
            "algorithm": "m.megolm.v1.aes-sha2",
            "ciphertext": "AwgBEpAC...",
            "device_id": "ALICE_DEV",
            "sender_key": "curve25519_alice_pub",
            "session_id": "megolm_sess_1"
        })),
        12_100,
    );
    assert_eq!(send_enc.status, 200);

    // Bob sets typing & sends read receipt
    let typing = engine.handle_http(
        &HttpRequest::new(
            "PUT",
            &format!("/_matrix/client/v3/rooms/{room_id}/typing/{bob_id}"),
        )
        .with_bearer(&bob_tok)
        .with_json(&json!({ "typing": true, "timeout": 30000 })),
        12_200,
    );
    assert_eq!(typing.status, 200);

    let receipt = engine.handle_http(
        &HttpRequest::new(
            "POST",
            &format!("/_matrix/client/v3/rooms/{room_id}/receipt/m.read/{ev1_id}"),
        )
        .with_bearer(&bob_tok),
        12_300,
    );
    assert_eq!(receipt.status, 200);

    // Incremental sync for Alice since batch1 receives only the 2 new timeline events + typing + receipt
    let alice_sync2 = engine.handle_http(
        &HttpRequest::new("GET", "/_matrix/client/v3/sync")
            .with_bearer(&alice_tok)
            .with_query("since", &batch1),
        12_400,
    );
    assert_eq!(alice_sync2.status, 200);
    let sync2_json = alice_sync2.json_body().unwrap();
    let tl_events = sync2_json["rooms"]["join"][&room_id]["timeline"]["events"]
        .as_array()
        .unwrap();
    assert_eq!(tl_events.len(), 2);
    assert_eq!(tl_events[0]["type"], "m.room.message");
    assert_eq!(tl_events[1]["type"], "m.room.encrypted");

    let eph = sync2_json["rooms"]["join"][&room_id]["ephemeral"]["events"]
        .as_array()
        .unwrap();
    assert!(eph.iter().any(|e| e["type"] == "m.typing"));
    assert!(eph.iter().any(|e| e["type"] == "m.receipt"));

    // Verify DAG invariants directly on stored room
    let room = engine.matrix.storage.get_room(&room_id).unwrap();
    assert!(room.is_encrypted);
    assert!(room.current_state.contains_key(&("m.room.encryption".into(), "".into())));
    assert_eq!(room.creator, alice_id);
    assert!(room.timeline.last().unwrap().depth >= 7);
    assert!(!room.timeline.last().unwrap().prev_events.is_empty());
}

#[test]
fn matrix_e2ee_keys_upload_query_and_claim_with_fallback() {
    let mut engine = new_engine();
    let (alice_id, alice_tok, alice_dev) = sso_login(&mut engine, "alice", 20_000);
    let (_bob_id, bob_tok, _bob_dev) = sso_login(&mut engine, "bob", 20_100);

    // Alice uploads device_keys + 1 one-time key + 1 fallback key
    let upload = engine.handle_http(
        &HttpRequest::new("POST", "/_matrix/client/v3/keys/upload")
            .with_bearer(&alice_tok)
            .with_json(&json!({
                "device_keys": {
                    "user_id": alice_id,
                    "device_id": alice_dev,
                    "algorithms": ["m.olm.v1.curve25519-aes-sha2", "m.megolm.v1.aes-sha2"],
                    "keys": {
                        format!("curve25519:{alice_dev}"): "alice_curve25519_pub",
                        format!("ed25519:{alice_dev}"): "alice_ed25519_pub"
                    },
                    "signatures": {
                        &alice_id: { format!("ed25519:{alice_dev}"): "sig_abc" }
                    }
                },
                "one_time_keys": {
                    "signed_curve25519:AAAAAQ": { "key": "otk_1", "signatures": {} }
                },
                "fallback_keys": {
                    "signed_curve25519:FALLBACK": { "key": "fb_1", "fallback": true }
                }
            })),
        20_200,
    );
    assert_eq!(upload.status, 200);
    assert_eq!(upload.json_body().unwrap()["one_time_key_counts"]["signed_curve25519"], 1);

    // Bob queries Alice's device keys
    let query = engine.handle_http(
        &HttpRequest::new("POST", "/_matrix/client/v3/keys/query")
            .with_bearer(&bob_tok)
            .with_json(&json!({ "device_keys": { &alice_id: [] } })),
        20_300,
    );
    assert_eq!(query.status, 200);
    let qj = query.json_body().unwrap();
    assert_eq!(
        qj["device_keys"][&alice_id][&alice_dev]["keys"][format!("ed25519:{alice_dev}")],
        "alice_ed25519_pub"
    );

    // First claim pops the one-time key
    let claim1 = engine.handle_http(
        &HttpRequest::new("POST", "/_matrix/client/v3/keys/claim")
            .with_bearer(&bob_tok)
            .with_json(&json!({
                "one_time_keys": { &alice_id: { &alice_dev: "signed_curve25519" } }
            })),
        20_400,
    );
    assert_eq!(claim1.status, 200);
    assert!(claim1.json_body().unwrap()["one_time_keys"][&alice_id][&alice_dev]["signed_curve25519:AAAAAQ"].is_object());

    // Second claim falls back to fallback key when OTKs are exhausted
    let claim2 = engine.handle_http(
        &HttpRequest::new("POST", "/_matrix/client/v3/keys/claim")
            .with_bearer(&bob_tok)
            .with_json(&json!({
                "one_time_keys": { &alice_id: { &alice_dev: "signed_curve25519" } }
            })),
        20_500,
    );
    assert_eq!(claim2.status, 200);
    assert!(claim2.json_body().unwrap()["one_time_keys"][&alice_id][&alice_dev]["signed_curve25519:FALLBACK"].is_object());
}

#[test]
fn matrix_federation_ingest_and_pushers() {
    let mut engine = new_engine();
    let (_alice_id, alice_tok, _) = sso_login(&mut engine, "alice", 30_000);

    // Well-known & federation version
    let wk = engine.handle_http(&HttpRequest::new("GET", "/.well-known/matrix/server"), 30_050);
    assert_eq!(wk.status, 200);
    assert_eq!(wk.json_body().unwrap()["m.server"], "comms.sexos.local:8448");

    let ver = engine.handle_http(&HttpRequest::new("GET", "/_matrix/federation/v1/version"), 30_060);
    assert_eq!(ver.status, 200);
    assert_eq!(ver.json_body().unwrap()["server"]["name"], "sex-comms");

    // Pusher set & list
    let set_p = engine.handle_http(
        &HttpRequest::new("POST", "/_matrix/client/v3/pushers/set")
            .with_bearer(&alice_tok)
            .with_json(&json!({
                "pushkey": "sexos-push-token-1",
                "kind": "http",
                "app_id": "org.sexos.comms",
                "app_display_name": "SexOS Comms",
                "device_display_name": "Workstation",
                "lang": "en",
                "data": { "url": "https://push.sexos.local/_matrix/push/v1/notify" }
            })),
        30_100,
    );
    assert_eq!(set_p.status, 200);
    let list_p = engine.handle_http(
        &HttpRequest::new("GET", "/_matrix/client/v3/pushers").with_bearer(&alice_tok),
        30_150,
    );
    assert_eq!(list_p.json_body().unwrap()["pushers"].as_array().unwrap().len(), 1);

    // Create room and ingest a federated PDU
    let cr = engine.handle_http(
        &HttpRequest::new("POST", "/_matrix/client/v3/createRoom")
            .with_bearer(&alice_tok)
            .with_json(&json!({ "name": "Federated Room", "visibility": "public" })),
        30_200,
    );
    let room_id = cr.json_body().unwrap()["room_id"].as_str().unwrap().to_string();

    let fed_txn = FederationTransaction {
        origin: "matrix.remote.org".into(),
        origin_server_ts: 30_300,
        pdus: vec![MatrixEvent {
            event_id: "$remote_ev_001".into(),
            room_id: room_id.clone(),
            sender: "@carol:matrix.remote.org".into(),
            event_type: "m.room.message".into(),
            state_key: None,
            content: json!({ "msgtype": "m.text", "body": "Hello from remote homeserver!" }),
            origin_server_ts: 30_300,
            depth: 9,
            prev_events: vec![],
            auth_events: vec![],
            stream_pos: 0,
            unsigned: None,
        }],
    };
    let fed_resp = engine.handle_http(
        &HttpRequest::new("PUT", "/_matrix/federation/v1/send/fed_txn_42")
            .with_json(&serde_json::to_value(&fed_txn).unwrap()),
        30_350,
    );
    assert_eq!(fed_resp.status, 200);
    let room = engine.matrix.storage.get_room(&room_id).unwrap();
    assert!(room.timeline.iter().any(|e| e.event_id == "$remote_ev_001"));
}

#[test]
fn rtc_sfu_signaling_simulcast_4k60_stage_and_guest_pass() {
    let mut engine = new_engine();
    let (_alice_id, alice_tok, _) = sso_login(&mut engine, "alice", 40_000);
    let (_bob_id, bob_tok, _) = sso_login(&mut engine, "bob", 40_100);

    let room_id = "!video_hq:comms.sexos.local";

    // Alice creates an E2EE WebRTC SFU room
    let create_rtc = engine.handle_http(
        &HttpRequest::new("POST", "/_sex/rtc/v1/rooms")
            .with_bearer(&alice_tok)
            .with_json(&json!({
                "room_id": room_id,
                "title": "Design Review 4K60",
                "e2ee_enabled": true,
                "stage_mode": false
            })),
        41_000,
    );
    assert_eq!(create_rtc.status, 200);

    // Alice & Bob join
    let alice_join = engine.handle_http(
        &HttpRequest::new("POST", &format!("/_sex/rtc/v1/rooms/{room_id}/join"))
            .with_bearer(&alice_tok)
            .with_json(&json!({ "display_name": "Alice" })),
        41_100,
    );
    assert_eq!(alice_join.status, 200);
    let aj = alice_join.json_body().unwrap();
    let alice_pid = aj["participant"]["participant_id"].as_str().unwrap().to_string();
    assert_eq!(aj["participant"]["role"], "host");
    // Verify sex-edge TURN credentials minted
    assert!(aj["ice_servers"]["urls"].as_array().unwrap().len() == 3);
    assert!(!aj["ice_servers"]["credential"].as_str().unwrap().is_empty());

    let bob_join = engine.handle_http(
        &HttpRequest::new("POST", &format!("/_sex/rtc/v1/rooms/{room_id}/join"))
            .with_bearer(&bob_tok)
            .with_json(&json!({ "display_name": "Bob" })),
        41_200,
    );
    let bob_pid = bob_join.json_body().unwrap()["participant"]["participant_id"]
        .as_str()
        .unwrap()
        .to_string();

    // Alice sends SDP offer -> validated by sex-sdp -> SFU returns JSEP answer with simulcast rids
    let offer_resp = engine.handle_http(
        &HttpRequest::new("POST", &format!("/_sex/rtc/v1/rooms/{room_id}/offer"))
            .with_bearer(&alice_tok)
            .with_json(&json!({
                "participant_id": alice_pid,
                "sdp": SAMPLE_OFFER_SDP
            })),
        41_300,
    );
    assert_eq!(offer_resp.status, 200);
    let ans = offer_resp.json_body().unwrap();
    assert_eq!(ans["sdp_type"], "answer");
    let answer_sdp = ans["sdp"].as_str().unwrap();
    assert!(answer_sdp.contains("a=simulcast:recv q;h;f;uhd"));
    assert!(answer_sdp.contains("a=rtpmap:111 opus/48000/2"));

    // Trickle ICE candidate
    let ice_resp = engine.handle_http(
        &HttpRequest::new("POST", &format!("/_sex/rtc/v1/rooms/{room_id}/candidate"))
            .with_bearer(&alice_tok)
            .with_json(&json!({
                "participant_id": alice_pid,
                "candidate": "candidate:1 1 UDP 2122260223 192.0.2.10 54321 typ host",
                "sdp_mid": "0",
                "sdp_mline_index": 0
            })),
        41_350,
    );
    assert_eq!(ice_resp.status, 200);
    assert_eq!(ice_resp.json_body().unwrap()["candidates"], 1);

    // MatrixRTC org.matrix.msc3401.call.member event generation
    let msc3401 = engine
        .rtc
        .build_msc3401_call_member_event(room_id, &alice_pid, 99_000)
        .unwrap();
    assert_eq!(msc3401["application"], "m.call");
    assert_eq!(msc3401["focus_active"]["type"], "sex_comms_sfu");

    // Alice publishes a 4K60 screen-share track + Opus audio track
    let screen_track = engine
        .rtc
        .publish_track(room_id, &alice_pid, TrackKind::ScreenShare4K60, 40001)
        .unwrap();
    assert_eq!(screen_track.codec, "AV1");
    assert!(screen_track.layers.contains(&SimulcastLayer::Ultra4K60));

    // Route 4K60 packet -> forwards to Bob
    let targets = engine
        .rtc
        .route_media_packet(room_id, &screen_track.track_id, SimulcastLayer::Ultra4K60)
        .unwrap();
    assert_eq!(targets.len(), 1);
    assert_eq!(targets[0].subscriber_id, bob_pid);

    // Adaptive layer downgrade for Bob (e.g. 1500 kbps -> Medium)
    let adapted = SimulcastLayer::for_bitrate_kbps(1_500, true);
    assert_eq!(adapted, SimulcastLayer::Medium);
    engine
        .rtc
        .select_simulcast_layer(room_id, &bob_pid, &screen_track.track_id, adapted)
        .unwrap();
    assert!(engine
        .rtc
        .route_media_packet(room_id, &screen_track.track_id, SimulcastLayer::Ultra4K60)
        .unwrap()
        .is_empty());
    assert_eq!(
        engine
            .rtc
            .route_media_packet(room_id, &screen_track.track_id, SimulcastLayer::Medium)
            .unwrap()
            .len(),
        1
    );

    // 1-Click Multipass Guest Pass minting & browser guest redemption
    let gp_resp = engine.handle_http(
        &HttpRequest::new("POST", &format!("/_sex/rtc/v1/rooms/{room_id}/guest-pass"))
            .with_bearer(&alice_tok)
            .with_json(&json!({ "label": "Client Demo", "ttl_secs": 1800, "max_uses": 1 })),
        42_000,
    );
    assert_eq!(gp_resp.status, 200);
    let gp_token = gp_resp.json_body().unwrap()["token"].as_str().unwrap().to_string();
    assert!(gp_token.starts_with("mp_guest_"));

    // Guest join WebUI page renders cleanly
    let join_page = engine.handle_http(&HttpRequest::new("GET", &format!("/join/{gp_token}")), 42_050);
    assert_eq!(join_page.status, 200);
    assert!(join_page.text_body().contains("1-Click Multipass Guest Pass"));
    assert!(join_page.text_body().contains("Design Review 4K60"));

    // Guest redeems pass (no Matrix account required)
    let redeem = engine.handle_http(
        &HttpRequest::new("POST", "/_sex/rtc/v1/guest/redeem").with_json(&json!({
            "token": gp_token,
            "display_name": "External Reviewer"
        })),
        42_100,
    );
    assert_eq!(redeem.status, 200);
    let guest_sess = redeem.json_body().unwrap();
    let guest_pid = guest_sess["participant_id"].as_str().unwrap().to_string();
    assert_eq!(guest_sess["display_name"], "External Reviewer");

    // Second redemption exceeds max_uses=1
    let redeem_over = engine.handle_http(
        &HttpRequest::new("POST", "/_sex/rtc/v1/guest/redeem").with_json(&json!({
            "token": gp_token,
            "display_name": "Intruder"
        })),
        42_150,
    );
    assert_eq!(redeem_over.status, 403);

    // Stage & moderation: Alice demotes Bob to Listener and kicks Guest (rotating E2EE epoch)
    let demoted = engine
        .rtc
        .set_stage_role(room_id, &alice_pid, &bob_pid, ParticipantRole::Listener)
        .unwrap();
    assert!(demoted.audio_muted && demoted.video_muted);

    let epoch_before = engine.rtc.get_room(room_id).unwrap().e2ee_key_epoch;
    let epoch_after = engine
        .rtc
        .kick_participant(room_id, &alice_pid, &guest_pid)
        .unwrap();
    assert_eq!(epoch_after, epoch_before + 1);
}

#[test]
fn webui_and_storage_snapshot_roundtrip() {
    let mut engine = new_engine();
    let (_, alice_tok, _) = sso_login(&mut engine, "alice", 50_000);
    let _ = engine.handle_http(
        &HttpRequest::new("POST", "/_matrix/client/v3/createRoom")
            .with_bearer(&alice_tok)
            .with_json(&json!({ "name": "Persisted Room" })),
        50_100,
    );

    // WebUI root page & healthz
    let ui = engine.handle_http(&HttpRequest::new("GET", "/"), 50_200);
    assert_eq!(ui.status, 200);
    let html = ui.text_body();
    assert!(html.contains("#0d0f14"));
    assert!(html.contains("#c084fc"));
    assert!(html.contains("Start Video Call"));
    assert!(html.contains("Copy Guest Link"));
    assert!(html.contains("Multipass Identity"));
    // Zero-CDN invariant: no external script/stylesheet links
    assert!(!html.contains("https://cdn"));
    assert!(!html.contains("fonts.googleapis.com"));

    let health = engine.handle_http(&HttpRequest::new("GET", "/healthz"), 50_250);
    assert_eq!(health.status, 200);
    assert_eq!(health.json_body().unwrap()["engine"], "sex-comms");

    // Storage snapshot export -> import into fresh storage
    let bytes = engine.matrix.storage.export_snapshot_bytes().unwrap();
    let mut restored = MemoryCommsStorage::new();
    restored.import_snapshot_bytes(&bytes).unwrap();
    assert_eq!(restored.list_rooms().len(), 1);
    assert!(restored.resolve_token(&alice_tok).is_some());
    let _unused: BTreeMap<String, String> = BTreeMap::new();
}

#[test]
fn matrix_password_auth_and_room_access_control() {
    let mut engine = new_engine();
    let reg = engine.handle_http(
        &HttpRequest::new("POST", "/_matrix/client/v3/register").with_json(&json!({
            "username": "charlie",
            "password": "correct-horse-battery-staple",
            "display_name": "Charlie"
        })),
        60_000,
    );
    assert_eq!(reg.status, 200);
    let charlie_tok = reg.json_body().unwrap()["access_token"]
        .as_str()
        .unwrap()
        .to_string();

    // Duplicate registration fails with M_USER_IN_USE
    let dup = engine.handle_http(
        &HttpRequest::new("POST", "/_matrix/client/v3/register").with_json(&json!({
            "username": "charlie",
            "password": "other"
        })),
        60_050,
    );
    assert_eq!(dup.status, 400);
    assert_eq!(dup.json_body().unwrap()["errcode"], "M_USER_IN_USE");

    // Wrong password fails
    let bad_pw = engine.handle_http(
        &HttpRequest::new("POST", "/_matrix/client/v3/login").with_json(&json!({
            "type": "m.login.password",
            "user": "charlie",
            "password": "wrong"
        })),
        60_100,
    );
    assert_eq!(bad_pw.status, 403);

    // Correct password succeeds
    let good_pw = engine.handle_http(
        &HttpRequest::new("POST", "/_matrix/client/v3/login").with_json(&json!({
            "type": "m.login.password",
            "user": "charlie",
            "password": "correct-horse-battery-staple"
        })),
        60_150,
    );
    assert_eq!(good_pw.status, 200);

    // Private room blocks uninvited user
    let (_, dave_tok, _) = sso_login(&mut engine, "dave", 60_200);
    let cr = engine.handle_http(
        &HttpRequest::new("POST", "/_matrix/client/v3/createRoom")
            .with_bearer(&charlie_tok)
            .with_json(&json!({ "name": "Secret", "visibility": "private" })),
        60_250,
    );
    let room_id = cr.json_body().unwrap()["room_id"].as_str().unwrap().to_string();

    let uninvited_join = engine.handle_http(
        &HttpRequest::new("POST", &format!("/_matrix/client/v3/rooms/{room_id}/join"))
            .with_bearer(&dave_tok),
        60_300,
    );
    assert_eq!(uninvited_join.status, 403);

    // Charlie sends a message, fetches /messages, and leaves
    let _ = engine.handle_http(
        &HttpRequest::new("PUT", &format!("/_matrix/client/v3/rooms/{room_id}/send/m.room.message/t1"))
            .with_bearer(&charlie_tok)
            .with_json(&json!({ "msgtype": "m.text", "body": "Only Charlie sees this" })),
        60_350,
    );
    let msgs = engine.handle_http(
        &HttpRequest::new("GET", &format!("/_matrix/client/v3/rooms/{room_id}/messages"))
            .with_bearer(&charlie_tok)
            .with_query("limit", "10"),
        60_400,
    );
    assert_eq!(msgs.status, 200);
    assert!(!msgs.json_body().unwrap()["chunk"].as_array().unwrap().is_empty());

    let leave = engine.handle_http(
        &HttpRequest::new("POST", &format!("/_matrix/client/v3/rooms/{room_id}/leave"))
            .with_bearer(&charlie_tok),
        60_450,
    );
    assert_eq!(leave.status, 200);
}

#[test]
fn rtc_sdp_validation_mute_permissions_and_guest_pass_expiry() {
    let mut engine = new_engine();
    let (_alice_id, alice_tok, _) = sso_login(&mut engine, "alice", 70_000);
    let (_bob_id, bob_tok, _) = sso_login(&mut engine, "bob", 70_100);
    let room_id = "!sfu_sec:comms.sexos.local";

    let _ = engine.handle_http(
        &HttpRequest::new("POST", "/_sex/rtc/v1/rooms")
            .with_bearer(&alice_tok)
            .with_json(&json!({ "room_id": room_id, "title": "Sec Room" })),
        70_200,
    );
    let alice_pid = engine
        .handle_http(
            &HttpRequest::new("POST", &format!("/_sex/rtc/v1/rooms/{room_id}/join"))
                .with_bearer(&alice_tok)
                .with_json(&json!({ "display_name": "Alice" })),
            70_250,
        )
        .json_body()
        .unwrap()["participant"]["participant_id"]
        .as_str()
        .unwrap()
        .to_string();
    let bob_pid = engine
        .handle_http(
            &HttpRequest::new("POST", &format!("/_sex/rtc/v1/rooms/{room_id}/join"))
                .with_bearer(&bob_tok)
                .with_json(&json!({ "display_name": "Bob" })),
            70_300,
        )
        .json_body()
        .unwrap()["participant"]["participant_id"]
        .as_str()
        .unwrap()
        .to_string();

    // Invalid SDP offer is rejected by sex-sdp
    let bad_sdp = engine.handle_http(
        &HttpRequest::new("POST", &format!("/_sex/rtc/v1/rooms/{room_id}/offer"))
            .with_bearer(&alice_tok)
            .with_json(&json!({ "participant_id": alice_pid, "sdp": "not-valid-sdp" })),
        70_350,
    );
    assert_eq!(bad_sdp.status, 400);

    // m.call.invite builder produces valid VoIP v1 payload
    let invite = engine
        .rtc
        .build_m_call_invite(room_id, SAMPLE_OFFER_SDP, 60_000)
        .unwrap();
    assert_eq!(invite["version"], "1");
    assert_eq!(invite["offer"]["type"], "offer");

    // Non-moderator Bob cannot mute Alice
    let forbidden_mute = engine.rtc.set_muted(room_id, &bob_pid, &alice_pid, Some(true), None);
    assert!(forbidden_mute.is_err());

    // Muting publisher stops SFU packet forwarding
    let audio_trk = engine
        .rtc
        .publish_track(room_id, &alice_pid, TrackKind::MicrophoneOpus, 9001)
        .unwrap();
    assert_eq!(
        engine
            .rtc
            .route_media_packet(room_id, &audio_trk.track_id, SimulcastLayer::Low)
            .unwrap()
            .len(),
        1
    );
    engine
        .rtc
        .set_muted(room_id, &alice_pid, &alice_pid, Some(true), None)
        .unwrap();
    assert!(engine
        .rtc
        .route_media_packet(room_id, &audio_trk.track_id, SimulcastLayer::Low)
        .unwrap()
        .is_empty());

    // Expired guest pass is rejected
    let gp = engine
        .rtc
        .create_guest_pass(room_id, "@alice:comms.sexos.local", "Short", 60, 5, 70_400)
        .unwrap();
    let expired = engine
        .rtc
        .redeem_guest_pass(&gp.token, "Late Guest", 70_400 + 61_000);
    assert!(expired.is_err());
}
