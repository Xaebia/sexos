// SPDX-License-Identifier: GPL-3.0-only
//! Foreplay (`fpkit`) discovery, controller binding, fullscreen launch argument
//! assembly, and Sexshop manifest helpers wired into `apps/sexport`.

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use sex_fpkit::input::ControllerBinding;
use sex_fpkit::launcher::{
    build_launch_args_with_spawn, discover_foreplay_bundles, is_confined_bundle_dir,
    validate_project_path, ForeplayGameEntry, LauncherDirEntry, LauncherDisk, FERNBANK_PROGRAM,
};
use sex_fpkit::manifest::{validate_bundle_id, validate_confined_path, FpProject};
use sexport_ui::disk::Disk;
use sexport_ui::library::{Checked, Game, Library, Prefs, Runs};

/// Retained map of discovered Foreplay bundle metadata keyed by game `id`, preserving
/// the real `bundle_dir` (`/games/*`, `/store/games/*`, `/data/sexport/foreplay/*`, or
/// `/data/sexport/games/*`) across launch and controller-profile resolution.
#[derive(Clone, Debug, Default)]
pub struct ForeplayRegistry {
    entries: BTreeMap<String, ForeplayGameEntry>,
}

impl ForeplayRegistry {
    pub fn get(&self, id: &str) -> Option<&ForeplayGameEntry> {
        self.entries.get(id)
    }

    pub fn replace_with(&mut self, entries: Vec<ForeplayGameEntry>) {
        self.entries.clear();
        for entry in entries {
            self.entries.insert(entry.id.clone(), entry);
        }
    }
}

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

/// Scans confined roots via Sexport's `Disk` trait, updates `registry` with each
/// bundle's real `bundle_dir`, and registers entries into `library` while preserving
/// play time, favourites, and user settings.
pub fn sync_foreplay_library(
    disk: &mut dyn Disk,
    library: &mut Library,
    registry: &mut ForeplayRegistry,
) -> Vec<ForeplayGameEntry> {
    let mut adapter = DiskAdapter { disk };
    let entries = discover_foreplay_bundles(&mut adapter);
    for entry in &entries {
        library.put(entry_to_game(entry));
    }
    registry.replace_with(entries.clone());
    entries
}

/// Loads `controls.cfg` from the bundle's real directory, falling back to Fernbank's default binding.
pub fn load_controller_binding(disk: &mut dyn Disk, bundle_dir: &str) -> ControllerBinding {
    let cfg_path = format!("{bundle_dir}/controls.cfg");
    if let Ok(bytes) = sexport_ui::disk::read_all(disk, &cfg_path, 64 * 1024) {
        if let Ok(text) = core::str::from_utf8(&bytes) {
            if let Ok(parsed) = ControllerBinding::parse_config_text(text) {
                return parsed;
            }
        }
    }
    ControllerBinding::fernbank_default()
}

/// Resolves `(is_foreplay, exec_path, launch_args)` for `game` using its real discovered
/// `bundle_dir` in `registry` when available. Validates all path and argument tokens to
/// block traversal and CLI flag injection.
pub fn resolve_launch_target(
    disk: &mut dyn Disk,
    registry: &ForeplayRegistry,
    game: &Game,
    fallback_path: &str,
) -> Result<(bool, String, String), &'static str> {
    let entry = registry.get(&game.id);
    let is_foreplay = entry.is_some()
        || ForeplayGameEntry::is_foreplay_id_or_system(&game.id, &game.system, &game.program);
    if !is_foreplay {
        let args = build_launch_args_with_spawn(
            false,
            None,
            None,
            game.prefs.fullscreen,
            None,
            &game.prefs.args,
        )?;
        return Ok((false, fallback_path.to_string(), args));
    }

    let _ = validate_bundle_id(&game.id).map_err(|_| "invalid Foreplay game id")?;
    let (bundle_dir, program_rel, project_rel, entry_spawn) = match entry {
        Some(e) => {
            if !is_confined_bundle_dir(&e.bundle_dir) {
                return Err("unconfined Foreplay bundle directory");
            }
            (
                e.bundle_dir.clone(),
                e.program.clone(),
                if game.asset.is_empty() {
                    e.project_rel.as_str()
                } else {
                    game.asset.as_str()
                },
                Some(e.spawn.clone()),
            )
        }
        None => (
            game.folder(),
            game.program.clone(),
            if game.asset.is_empty() {
                "Game.fpproject"
            } else {
                game.asset.as_str()
            },
            None,
        ),
    };

    let program_rel = validate_confined_path(&program_rel)
        .map_err(|_| "invalid Foreplay program path")?;
    let project_rel = validate_confined_path(project_rel)
        .map_err(|_| "invalid Foreplay project path")?;
    if project_rel.starts_with('-') || program_rel.starts_with('-') {
        return Err("flag-like Foreplay bundle path rejected");
    }

    let project_path = format!("{bundle_dir}/{project_rel}");
    validate_project_path(&project_path)?;
    let exec_path = if entry.is_some() {
        let full = format!("{bundle_dir}/{program_rel}");
        validate_project_path(&full)?;
        // The game's folder may hold only its settings: Fernbank ships with the system.
        // No other name falls back to /bin, or a game's manifest could pick any program there.
        if program_rel == FERNBANK_PROGRAM && disk.size(&full).is_none() {
            FERNBANK_PROGRAM.to_string()
        } else {
            full
        }
    } else {
        fallback_path.to_string()
    };

    let binding = load_controller_binding(disk, &bundle_dir);
    let project_spawn = sexport_ui::disk::read_all(
        disk,
        &project_path,
        sex_fpkit::MAX_MANIFEST_BYTES as u64,
    )
    .ok()
    .and_then(|bytes| {
        core::str::from_utf8(&bytes)
            .ok()
            .and_then(|t| FpProject::parse(t).ok())
    })
    .map(|p| p.spawn().to_string())
    .or(entry_spawn);

    let args = build_launch_args_with_spawn(
        true,
        Some(&project_path),
        project_spawn.as_deref(),
        game.prefs.fullscreen,
        Some(&binding.profile),
        &game.prefs.args,
    )?;
    Ok((true, exec_path, hand_over(&args, &project_path)))
}

/// The argument line with the project file spelled as a grant (`@/…`): Files lets the game
/// open that one file outside its own folder. A plain `/data/…` would name one inside it.
fn hand_over(args: &str, project_path: &str) -> String {
    if !project_path.starts_with('/') {
        return args.to_string();
    }
    let mut after_flag = false;
    let words: Vec<String> = args
        .split(' ')
        .map(|w| {
            let grant = after_flag && w == project_path;
            after_flag = w == "--project";
            if grant { format!("@{w}") } else { w.to_string() }
        })
        .collect();
    words.join(" ")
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
    fn syncs_fernbank_preserves_prefs_and_real_bundle_dir_across_all_roots() {
        for root in [
            "/data/sexport/games",
            "/data/sexport/foreplay",
            "/games",
            "/store/games",
        ] {
            let mut disk = MemDisk::default();
            disk.dirs.insert(
                root.to_string(),
                alloc::vec![Item { name: "fernbank".to_string(), dir: true, size: 0 }],
            );
            disk.files.insert(
                format!("{root}/fernbank/Game.fpproject"),
                br#"{"name":"Fernbank Island","launch":{"level":"fernbank-island","spawn":"harbor"}}"#.to_vec(),
            );
            disk.files.insert(
                format!("{root}/fernbank/sexshop.manifest"),
                b"name=fernbank\nversion=0.1.0\nprogram=fernbank\nfpkit_fullscreen=1\nfpkit_gamepad=1\n".to_vec(),
            );
            disk.files.insert(
                format!("{root}/fernbank/controls.cfg"),
                b"profile=x17-pad\ndeadzone=0.15\nsensitivity=1.1\n".to_vec(),
            );

            let mut lib = Library::default();
            let mut reg = ForeplayRegistry::default();
            let mut existing = entry_to_game(&ForeplayGameEntry {
                id: "fernbank".to_string(),
                title: "Fernbank Island".to_string(),
                version: "0.0.9".to_string(),
                program: "fernbank".to_string(),
                bundle_dir: format!("{root}/fernbank"),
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

            let found = sync_foreplay_library(&mut disk, &mut lib, &mut reg);
            assert_eq!(found.len(), 1);
            assert_eq!(reg.get("fernbank").unwrap().bundle_dir, format!("{root}/fernbank"));

            let game = lib.get("fernbank").expect("fernbank registered");
            assert_eq!(game.version, "0.1.0");
            assert_eq!(game.played_ms, 90_000);
            assert!(game.favourite);
            assert!(!game.prefs.fullscreen, "user fullscreen choice must survive rescan");

            let (is_fp, exec_path, args) =
                resolve_launch_target(&mut disk, &reg, game, "fernbank").expect("resolve target");
            assert!(is_fp);
            assert_eq!(exec_path, "fernbank", "no program in the folder: the system's own");
            assert!(args.contains("--play --windowed"));
            assert!(args.contains("--spawn harbor"));
            assert!(args.contains(&format!("--project @{root}/fernbank/Game.fpproject")));
            assert_eq!(args.matches('@').count(), 1, "one file is handed over: {args}");
            assert!(args.contains("--controller-profile x17-pad"));

            disk.files.insert(format!("{root}/fernbank/fernbank"), b"program".to_vec());
            let (_, exec_path, _) =
                resolve_launch_target(&mut disk, &reg, game, "fernbank").expect("resolve target");
            assert_eq!(exec_path, format!("{root}/fernbank/fernbank"));
        }
    }

    #[test]
    fn only_fernbank_falls_back_to_the_systems_programs() {
        for (program, expect) in [("fernbank", "fernbank"), ("spindle", "/data/sexport/games/isle/spindle")] {
            let root = "/data/sexport/games";
            let mut disk = MemDisk::default();
            disk.dirs.insert(root.to_string(), alloc::vec![Item { name: "isle".to_string(), dir: true, size: 0 }]);
            disk.files.insert(
                format!("{root}/isle/Game.fpproject"),
                br#"{"name":"Isle","launch":{"level":"fernbank-island"}}"#.to_vec(),
            );
            disk.files.insert(
                format!("{root}/isle/sexshop.manifest"),
                format!("name=isle\nversion=0.1.0\nprogram={program}\n").into_bytes(),
            );
            let (mut lib, mut reg) = (Library::default(), ForeplayRegistry::default());
            sync_foreplay_library(&mut disk, &mut lib, &mut reg);
            let game = lib.get("isle").expect("found");
            let (_, exec_path, _) = resolve_launch_target(&mut disk, &reg, game, program).unwrap();
            assert_eq!(exec_path, expect);
        }
    }

    #[test]
    fn rejects_asset_and_arg_injection_and_leaves_driftspark_untouched() {
        let mut disk = MemDisk::default();
        let reg = ForeplayRegistry::default();
        let mut g = Game {
            id: "fernbank".to_string(),
            title: "Fernbank Island".to_string(),
            repo: String::new(),
            system: "Foreplay".to_string(),
            version: "0.1.0".to_string(),
            asset: "--no-audio;rm".to_string(),
            runs: Runs::Here,
            program: "fernbank".to_string(),
            saves: "saves".to_string(),
            sha256: String::new(),
            checked: Checked::Unchecked,
            size: 0,
            added_ms: 0,
            played_ms: 0,
            last_played_ms: 0,
            favourite: false,
            prefs: Prefs::default(),
        };
        assert!(resolve_launch_target(&mut disk, &reg, &g, "fernbank").is_err());

        for bad in ["../escape.fpproject", "-flag.fpproject", "dir/a b.fpproject", "a|b"] {
            g.asset = bad.to_string();
            assert!(resolve_launch_target(&mut disk, &reg, &g, "fernbank").is_err(), "{bad}");
        }

        g.asset = "Game.fpproject".to_string();
        g.prefs.args = "--spawn -evil".to_string();
        assert!(resolve_launch_target(&mut disk, &reg, &g, "fernbank").is_err());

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
        let (is_fp, exec, args) = resolve_launch_target(&mut disk, &reg, &drift, "driftspark").unwrap();
        assert!(!is_fp);
        assert_eq!(exec, "driftspark");
        assert_eq!(args, "");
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
