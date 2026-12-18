// SPDX-License-Identifier: GPL-3.0-only
//! Host unit tests for Dynamic Spotlight & Settings Per-App Permissions.

#![allow(dead_code)]

#[path = "../crates/sex-pdx/src/spotlight.rs"]
mod spotlight;

#[path = "../crates/sex-pdx/src/program_store.rs"]
mod program_store;

#[path = "../crates/sex-pdx/src/app_permissions.rs"]
mod app_permissions;

use app_permissions::*;

#[test]
fn spotlight_live_override_flow_simulation() {
    // 1. Default: streamtube gets +net, quil does not.
    let mut table = PermissionTable::new();
    assert!(table.effective_network("streamtube"));
    assert!(!table.effective_network("quil"));

    // 2. Simulate sexfiles reply when no override is saved:
    //    reply carries None -> Shell keeps built-in default (+net for streamtube, false for quil).
    let r_stream = program_store::loaded_with_net_override(
        4096,
        table.override_of("streamtube").and_then(|e| e.net),
    );
    assert_eq!(program_store::decode_reply(r_stream), Some(Ok(4096)));
    assert_eq!(program_store::decode_reply_net_override(r_stream), None);
    let effective_stream = program_store::decode_reply_net_override(r_stream)
        .unwrap_or_else(|| default_network("streamtube"));
    assert!(effective_stream);

    // 3. User toggles quil -> +net and streamtube -> -net in Settings, saved to disk.
    assert!(table.set_net("quil", true));
    assert!(table.set_net("streamtube", false));
    let mut disk = [0u8; MAX_CONFIG_BYTES];
    let n = table.serialize(&mut disk);

    // 4. Next Spotlight launch reads live disk bytes in sexfiles without reboot.
    let live = PermissionTable::parse(&disk[..n]);
    let r_quil = program_store::loaded_with_net_override(
        8192,
        live.override_of("quil").and_then(|e| e.net),
    );
    let r_stream2 = program_store::loaded_with_net_override(
        4096,
        live.override_of("streamtube").and_then(|e| e.net),
    );
    assert_eq!(program_store::decode_reply_net_override(r_quil), Some(true));
    assert_eq!(program_store::decode_reply_net_override(r_stream2), Some(false));
    assert!(
        program_store::decode_reply_net_override(r_quil)
            .unwrap_or_else(|| default_network("quil"))
    );
    assert!(
        !program_store::decode_reply_net_override(r_stream2)
            .unwrap_or_else(|| default_network("streamtube"))
    );
}

#[test]
fn spotlight_right_click_permission_reply_round_trip() {
    let w = encode_reply(true, true, true, false);
    assert_eq!(
        decode_reply(w),
        Some(PermissionReply {
            ok: true,
            effective_net: true,
            overridden: true,
            default_net: false,
            effective_cam: false,
            effective_mic: false,
        })
    );
    let wf = encode_reply_full(true, true, false, true, true, false);
    assert_eq!(
        decode_reply(wf),
        Some(PermissionReply {
            ok: true,
            effective_net: true,
            overridden: false,
            default_net: true,
            effective_cam: true,
            effective_mic: false,
        })
    );
    assert!(default_cam("kaleidoscope") && default_mic("kaleidoscope"));
    assert!(!default_cam("jot") && !default_mic("jot"));
    // Reject wrong tag or reserved bits.
    assert_eq!(decode_reply(0), None);
    assert_eq!(decode_reply(w | (1 << 12)), None);
}

#[test]
fn startup_network_defaults_grant_tether_and_deny_offline_apps() {
    assert!(default_network("tether"));
    assert!(!default_network("mesh"));
    assert!(!default_network("jot"));
    // Explicit override in `/system/app-permissions.cfg` still revokes tether's +net until recovery sweep.
    let mut table = PermissionTable::new();
    assert!(table.set_net("tether", false));
    let reply = program_store::loaded_with_net_override(
        4096,
        table.override_of("tether").and_then(|e| e.net),
    );
    assert_eq!(program_store::decode_reply_net_override(reply), Some(false));
}

#[test]
fn upgraded_machine_and_caller_auth_rules_never_block_spindle_tether() {
    // Rule 1 + Rule 2: upgraded machine config with stale net=0 on spindle/tether is cleaned
    // on boot without wiping user preferences for other apps.
    let mut upgraded = PermissionTable::parse(b"spindle net=0\ntether net=0\nquil net=1\nloom net=0\n");
    upgraded.ensure_recovery_allows();
    assert!(upgraded.effective_network("spindle"));
    assert!(upgraded.effective_network("tether"));
    assert!(upgraded.effective_network("quil"));
    assert!(!upgraded.effective_network("loom"));

    // Rule 3: pure caller checks for net policy pushes and security file writes.
    assert!(is_policy_pusher(FILES_PD));
    assert!(!is_policy_pusher(0));
    assert!(!is_policy_pusher(25));
    assert!(is_security_file_writer(b"tatami"));
    assert!(is_security_file_writer(b"settings"));
    assert!(!is_security_file_writer(b"quil"));
    assert!(!is_security_file_writer(b"web"));
    assert_eq!(program_name_from_root(b"/data/streamtube"), Some(b"streamtube".as_slice()));
    assert_eq!(program_name_from_root(b"/bin/spindle"), Some(b"spindle".as_slice()));
    assert_eq!(program_name_from_root(b"/tmp/evil"), None);

    let (a0, a1, a2) = encode_policy_bind(42, true, b"streamtube");
    let decoded = decode_policy_bind(a0, a1, a2).unwrap();
    assert_eq!(decoded.0, 42);
    assert!(decoded.1);
    assert_eq!(&decoded.2[..decoded.3], b"streamtube");
    assert_eq!(decode_policy_bind(0, a1, a2), None);
}
