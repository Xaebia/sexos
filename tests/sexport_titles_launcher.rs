//! Host tests for Sexport launcher title discovery, path confinement, caller
//! authority, and upgraded-machine Rule 1 layout safety.
#![allow(dead_code)]

pub mod shell_ready {
    pub const SHELL_PD_ID: u32 = 3;
}
#[path = "../crates/sex-pdx/src/sexport_titles.rs"]
mod sexport_titles;

#[path = "../servers/silk-shell/src/launcher.rs"]
mod launcher;

use sexport_titles::{
    caller_allowed, confine_cover_path, confine_game_exec_path, pack_id_args,
    parse_title_manifest, valid_game_id, SexportTitle, WIRE_BYTES,
};

const DEFAULT_ROWS: &[launcher::Row<'_>] = &[
    launcher::Row { name: "Open Spindle", status: "IDLE" },
    launcher::Row { name: "Open Quil", status: "IDLE" },
    launcher::Row { name: "Open Linen", status: "IDLE" },
    launcher::Row { name: "Open Atlas", status: "IDLE" },
    launcher::Row { name: "Open Browser", status: "IDLE" },
];

#[test]
fn upgraded_machine_missing_games_dir_keeps_exact_launcher_layout() {
    // Rule 1: missing/empty /games & /store/games produces 0 Sexport titles and
    // leaves SilkShell's default launcher rows and byte layout completely unchanged.
    let discovered: [Option<SexportTitle>; 2] = [
        parse_title_manifest(b"", "missing"),
        parse_title_manifest(b"# empty\n", "empty"),
    ];
    let count = discovered.iter().filter(|t| t.is_some()).count();
    assert_eq!(count, 0);

    let view_without_games = launcher::text(DEFAULT_ROWS, 0, 1280, 800);
    let mut rows_after_scan = Vec::from(DEFAULT_ROWS);
    // Zero discovered games appends zero rows.
    for entry in discovered.into_iter().flatten() {
        let _ = entry;
        rows_after_scan.push(launcher::Row { name: "unexpected", status: "ERR" });
    }
    let view_with_scan = launcher::text(&rows_after_scan, 0, 1280, 800);
    assert_eq!(view_with_scan.len, view_without_games.len);
    assert_eq!(
        &view_with_scan.bytes[..view_with_scan.len],
        &view_without_games.bytes[..view_without_games.len]
    );
    assert_eq!(view_with_scan.rows, view_without_games.rows);
}

#[test]
fn discovers_valid_games_and_store_games_with_metadata_and_roundtrips() {
    let sm64 = parse_title_manifest(
        br#"
id = "sm64-recomp"
title = "Super Mario 64"
cover = "/games/sm64-recomp/cover.png"
exec = "/games/sm64-recomp/sm64"
controller_profile = "dualsense"
"#,
        "sm64-recomp",
    )
    .expect("valid /games manifest");

    let elden = parse_title_manifest(
        br#"
id = "elden-ring"
name = "Elden Ring DX11"
icon = "/store/games/elden-ring/boxart.png"
program = "/store/games/elden-ring/game.exe"
gamepad = "xinput"
"#,
        "elden-ring",
    )
    .expect("valid /store/games manifest");

    assert_eq!(sm64.title_str(), "Super Mario 64");
    assert_eq!(sm64.cover_str(), "/games/sm64-recomp/cover.png");
    assert_eq!(sm64.exec_str(), "/games/sm64-recomp/sm64");
    assert_eq!(sm64.controller_profile_str(), "dualsense");

    assert_eq!(elden.id_str(), "elden-ring");
    assert_eq!(elden.exec_str(), "/store/games/elden-ring/game.exe");
    assert_eq!(elden.controller_profile_str(), "xinput");

    let mut args = [0u8; 64];
    let n = elden.format_run_args(&mut args).unwrap();
    assert_eq!(&args[..n], b"run elden-ring");

    let mut wire = [0u8; WIRE_BYTES];
    sm64.encode_bytes(&mut wire);
    assert_eq!(SexportTitle::decode_bytes(&wire).unwrap(), sm64);
    assert!(pack_id_args(sm64.id_str()).is_some());
}

#[test]
fn confines_paths_and_rejects_traversal_arbitrary_exec_and_untrusted_callers() {
    assert!(!confine_game_exec_path("/bin/spindle"));
    assert!(!confine_game_exec_path("/system/silk-shell"));
    assert!(!confine_game_exec_path("/games/../bin/sh"));
    assert!(!confine_game_exec_path("/store/games/x/../../bin/sh"));
    assert!(!confine_game_exec_path("/games/foo/./bar"));
    assert!(!confine_game_exec_path("/games/foo//bar"));
    assert!(!confine_game_exec_path("/games/foo;nc -e /bin/sh"));
    assert!(!confine_game_exec_path("/games/foo bar"));
    assert!(!confine_game_exec_path("relative.exe"));

    assert!(confine_cover_path("gamepad-default"));
    assert!(confine_cover_path("/games/sm64/cover.png"));
    assert!(!confine_cover_path("/games/../secret.png"));
    assert!(!confine_cover_path("/etc/passwd"));

    assert!(!valid_game_id("../evil"));
    assert!(!valid_game_id("foo bar"));
    assert!(!valid_game_id(""));
    assert!(pack_id_args("../evil").is_none());

    // Only SilkShell (PD 3) is allowed to enumerate or prepare Sexport launches.
    assert!(caller_allowed(3));
    assert!(!caller_allowed(0));
    assert!(!caller_allowed(11));
    assert!(!caller_allowed(20));

    // Any tainted manifest line fails closed.
    assert!(parse_title_manifest(
        br#"
id = "ok-id"
exec = "/games/ok-id/../../bin/sh"
"#,
        "ok-id"
    )
    .is_none());
    let _ = sexport_titles::OP_LAUNCH_PREP;
}
