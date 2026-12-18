// SPDX-License-Identifier: GPL-3.0-only
//! Foreplay (`fpkit`) discovery, controller binding, fullscreen launch argument
//! assembly, and Sexshop manifest helpers wired into `apps/sexport`.

extern crate alloc;

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use sex_fpkit::input::ControllerBinding;
use sex_fpkit::launcher::{
    build_launch_args_with_spawn, discover_foreplay_bundles, ForeplayGameEntry, LauncherDirEntry,
    LauncherDisk,
};
use sex_fpkit::manifest::{validate_bundle_id, FpProject};
use sexport_ui::disk::Disk;
use sexport_ui::library::{Checked, Game, Library, Prefs, Runs};

struct DiskAdapter<'a> {
    disk: &'a mut dyn Disk,
}

impl LauncherDisk for DiskAdapter<'_> {
    fn list_dir(&mut self, dir: &str) -> Result<Vec<LauncherDirEntry>, String> {
        let items = self.disk.list(dir)?;
        Ok(items
            .into_iter()
            .map(|e| LauncherDirEntry {
                name: e.name,
                is_dir: e.dir,
            })
            .collect())
    }

    fn read_file(&mut self, path: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
        sexport_ui::disk::read_all(self.disk, path, max_bytes as u64)
    }
}

/// Converts a discovered Foreplay bundle into a Sexport [`Game`] entry.
pub fn entry_to_game(entry: &ForeplayGameEntry) -> Game {
    Game {
        id: entry.id.clone(),
        title: entry.title.clone(),
        repo: String::new(),
        system: "Foreplay".to_string(),
        version: entry.version.clone(),
        asset: entry.project_rel.clone(),
        runs: Runs::Here,
        program: entry.program.clone(),
        saves: "saves".to_string(),
        sha256: String::new(),
        checked: if entry.system_bundle {
            Checked::System
        } else {
            Checked::Unchecked
        },
        size: 0,
        added_ms: 0,
        played_ms: 0,
        last_played_ms: 0,
        favourite: false,
        prefs: Prefs {
            fullscreen: entry.fullscreen_default,
            args: String::new(),
            collections: alloc::vec!["Foreplay".to_string()],
        },
    }
}

/// Scans confined roots via Sexport's `Disk` trait and registers any valid Foreplay
/// bundles into `library`, preserving play time, favourites, and user settings.
pub fn sync_foreplay_library(disk: &mut dyn Disk, library: &mut Library) -> Vec<ForeplayGameEntry> {
    let mut adapter = DiskAdapter { disk };
    let entries = discover_foreplay_bundles(&mut adapter);
    for entry in &entries {
        library.put(entry_to_game(entry));
    }
    entries
}

/// Loads `controls.cfg` from a game's folder, falling back to Fernbank's default binding.
pub fn load_controller_binding(disk: &mut dyn Disk, game: &Game) -> ControllerBinding {
    let cfg_path = format!("{}/controls.cfg", game.folder());
    if let Ok(bytes) = sexport_ui::disk::read_all(disk, &cfg_path, 64 * 1024) {
        if let Ok(text) = core::str::from_utf8(&bytes) {
            if let Ok(parsed) = ControllerBinding::parse_config_text(text) {
                return parsed;
            }
        }
    }
    ControllerBinding::fernbank_default()
}

/// Computes the sanitized launch arguments for `game` (Foreplay bundles receive
/// `--play --fullscreen`/`--windowed --project ... --controller-profile ...`, while
/// legacy non-Foreplay titles keep empty args unless the user configured `prefs.args`).
pub fn launch_args_for_game(
    disk: &mut dyn Disk,
    game: &Game,
    _exe_path: &str,
) -> Result<(bool, String), &'static str> {
    let is_foreplay = ForeplayGameEntry::is_foreplay_id_or_system(&game.id, &game.system, &game.program);
    if !is_foreplay {
        let args = build_launch_args_with_spawn(false, None, None, game.prefs.fullscreen, None, &game.prefs.args)?;
        return Ok((false, args));
    }
    let _ = validate_bundle_id(&game.id).map_err(|_| "invalid Foreplay game id")?;
    let binding = load_controller_binding(disk, game);
    let project_rel = if game.asset.is_empty() {
        "Game.fpproject"
    } else {
        game.asset.as_str()
    };
    let project_path = format!("{}/{}", game.folder(), project_rel);
    let project_spawn = sexport_ui::disk::read_all(disk, &project_path, sex_fpkit::MAX_MANIFEST_BYTES as u64)
        .ok()
        .and_then(|bytes| core::str::from_utf8(&bytes).ok().and_then(|t| FpProject::parse(t).ok()))
        .map(|p| p.spawn().to_string());
    let args = build_launch_args_with_spawn(
        true,
        Some(&project_path),
        project_spawn.as_deref(),
        game.prefs.fullscreen,
        Some(&binding.profile),
        &game.prefs.args,
    )?;
    Ok((true, args))
}

#[cfg(any(test, not(feature = "sexos")))]
pub fn pad_to_sexport(btn: sex_fpkit::input::GamepadButtonId) -> Option<sexport_ui::app::Pad> {
    use sex_fpkit::launcher::{map_gamepad_to_sexport_pad, SexportPadButton};
    use sexport_ui::app::Pad;
    Some(match map_gamepad_to_sexport_pad(btn)? {
        SexportPadButton::Up => Pad::Up,
        SexportPadButton::Down => Pad::Down,
        SexportPadButton::Left => Pad::Left,
        SexportPadButton::Right => Pad::Right,
        SexportPadButton::A => Pad::A,
        SexportPadButton::B => Pad::B,
        SexportPadButton::Start => Pad::Start,
    })
}

#[cfg(any(test, not(feature = "sexos")))]
pub fn route_gamepad_button(
    btn: sex_fpkit::input::GamepadButtonId,
    game_running: bool,
    launcher_focused: bool,
) -> Option<sexport_ui::app::Pad> {
    if !sex_fpkit::launcher::should_route_pad_to_launcher(game_running, launcher_focused) {
        return None;
    }
    pad_to_sexport(btn)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::collections::BTreeMap;
    use sex_fpkit::input::GamepadButtonId;
    use sexport_ui::app::Pad;
    use sexport_ui::disk::Item;

    #[derive(Default)]
    struct MemDisk {
        dirs: BTreeMap<String, Vec<Item>>,
        files: BTreeMap<String, Vec<u8>>,
    }

    impl Disk for MemDisk {
        fn read_at(&mut self, path: &str, offset: u64, out: &mut [u8]) -> Result<usize, String> {
            let data = self.files.get(path).ok_or_else(|| "not found".to_string())?;
            let start = offset as usize;
            if start >= data.len() {
                return Ok(0);
            }
            let n = out.len().min(data.len() - start);
            out[..n].copy_from_slice(&data[start..start + n]);
            Ok(n)
        }
        fn write_at(&mut self, _path: &str, _offset: u64, _data: &[u8]) -> Result<(), String> { Ok(()) }
        fn create(&mut self, _path: &str) -> Result<(), String> { Ok(()) }
        fn mkdir(&mut self, _path: &str) -> Result<(), String> { Ok(()) }
        fn remove(&mut self, _path: &str) -> Result<(), String> { Ok(()) }
        fn rename(&mut self, _from: &str, _to: &str) -> Result<(), String> { Ok(()) }
        fn list(&mut self, dir: &str) -> Result<Vec<Item>, String> {
            self.dirs.get(dir).cloned().ok_or_else(|| "missing dir".to_string())
        }
        fn size(&mut self, path: &str) -> Option<u64> {
            self.files.get(path).map(|v| v.len() as u64)
        }
    }

    #[test]
    fn syncs_fernbank_preserves_prefs_and_builds_launch_args() {
        let mut disk = MemDisk::default();
        disk.dirs.insert(
            "/data/sexport/games".to_string(),
            alloc::vec![Item { name: "fernbank".to_string(), dir: true, size: 0 }],
        );
        disk.files.insert(
            "/data/sexport/games/fernbank/Game.fpproject".to_string(),
            br#"{"name":"Fernbank Island","launch":{"level":"fernbank-island","spawn":"harbor"}}"#.to_vec(),
        );
        disk.files.insert(
            "/data/sexport/games/fernbank/sexshop.manifest".to_string(),
            b"name=fernbank\nversion=0.1.0\nprogram=fernbank\nfpkit_fullscreen=1\nfpkit_gamepad=1\n".to_vec(),
        );
        disk.files.insert(
            "/data/sexport/games/fernbank/controls.cfg".to_string(),
            b"profile=x17-pad\ndeadzone=0.15\nsensitivity=1.1\n".to_vec(),
        );

        let mut lib = Library::default();
        let mut existing = entry_to_game(&ForeplayGameEntry {
            id: "fernbank".to_string(),
            title: "Fernbank Island".to_string(),
            version: "0.0.9".to_string(),
            program: "fernbank".to_string(),
            bundle_dir: "/data/sexport/games/fernbank".to_string(),
            project_rel: "Game.fpproject".to_string(),
            level: "fernbank-island".to_string(),
            spawn: "harbor".to_string(),
            fullscreen_default: true,
            gamepad_supported: true,
            system_bundle: false,
        });
        existing.played_ms = 90_000;
        existing.favourite = true;
        existing.prefs.fullscreen = false;
        lib.put(existing);

        let found = sync_foreplay_library(&mut disk, &mut lib);
        assert_eq!(found.len(), 1);
        let game = lib.get("fernbank").expect("fernbank registered");
        assert_eq!(game.version, "0.1.0");
        assert_eq!(game.played_ms, 90_000);
        assert!(game.favourite);
        assert!(!game.prefs.fullscreen, "user fullscreen choice must survive rescan");

        let (is_fp, args) = launch_args_for_game(&mut disk, game, "/data/sexport/games/fernbank/fernbank")
            .expect("foreplay args");
        assert!(is_fp);
        assert!(args.contains("--play --windowed"));
        assert!(args.contains("--spawn harbor"));
        assert!(args.contains("--project /data/sexport/games/fernbank/Game.fpproject"));
        assert!(args.contains("--controller-profile x17-pad"));

        let drift = Game {
            id: "driftspark".to_string(),
            title: "Driftspark".to_string(),
            repo: String::new(),
            system: "SexOS".to_string(),
            version: "SexOS".to_string(),
            asset: String::new(),
            runs: Runs::Here,
            program: "driftspark".to_string(),
            saves: "saves".to_string(),
            sha256: String::new(),
            checked: Checked::System,
            size: 0,
            added_ms: 0,
            played_ms: 0,
            last_played_ms: 0,
            favourite: false,
            prefs: Prefs::default(),
        };
        let (is_fp2, drift_args) = launch_args_for_game(&mut disk, &drift, "driftspark").expect("driftspark args");
        assert!(!is_fp2);
        assert_eq!(drift_args, "");
    }

    #[test]
    fn gamepad_routes_only_when_sexport_focused_and_no_game_running() {
        assert_eq!(route_gamepad_button(GamepadButtonId::South, false, true), Some(Pad::A));
        assert_eq!(route_gamepad_button(GamepadButtonId::East, false, true), Some(Pad::B));
        assert_eq!(route_gamepad_button(GamepadButtonId::Start, false, true), Some(Pad::Start));
        assert_eq!(route_gamepad_button(GamepadButtonId::South, true, true), None);
        assert_eq!(route_gamepad_button(GamepadButtonId::South, false, false), None);
    }
}
