// SPDX-License-Identifier: GPL-3.0-only
//! Sexport launcher integration for Foreplay (`fpkit`) game bundles:
//! confined discovery, safe launch argument synthesis, gamepad-to-Big-Picture
//! navigation mapping, and focused-app routing guards.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::display::LaunchArgs;
use crate::input::GamepadButtonId;
use crate::manifest::{validate_bundle_id, validate_confined_path, FpProject, SexshopManifest};

/// Confined filesystem roots scanned by Sexport for installed Foreplay bundles.
pub const FOREPLAY_ROOTS: &[&str] = &[
    "/data/sexport/games",
    "/data/sexport/foreplay",
    "/games",
    "/store/games",
];

/// Canonical bundle identifier and executable name for Fernbank Island.
pub const FERNBANK_ID: &str = "fernbank";
pub const FERNBANK_TITLE: &str = "Fernbank Island";
pub const FERNBANK_PROGRAM: &str = "fernbank";

/// Minimal directory entry returned by [`LauncherDisk::list_dir`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LauncherDirEntry {
    pub name: String,
    pub is_dir: bool,
}

/// Abstract filesystem view implemented by `apps/sexport`'s `Files` (`Disk`) and host tests.
pub trait LauncherDisk {
    fn list_dir(&mut self, dir: &str) -> Result<Vec<LauncherDirEntry>, String>;
    fn read_file(&mut self, path: &str, max_bytes: usize) -> Result<Vec<u8>, String>;
}

/// Discovered Foreplay game bundle ready for registration inside Sexport's library.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForeplayGameEntry {
    pub id: String,
    pub title: String,
    pub version: String,
    pub program: String,
    pub bundle_dir: String,
    pub project_rel: String,
    pub level: String,
    pub spawn: String,
    pub fullscreen_default: bool,
    pub gamepad_supported: bool,
    pub system_bundle: bool,
}

impl ForeplayGameEntry {
    pub fn is_foreplay_id_or_system(id: &str, system: &str, program: &str) -> bool {
        id == FERNBANK_ID
            || program == FERNBANK_PROGRAM
            || system.eq_ignore_ascii_case("foreplay")
            || system.eq_ignore_ascii_case("foreplay (fpkit)")
    }
}

/// Sexport Big Picture gamepad navigation button mirror (matches `sexport_ui::app::Pad`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SexportPadButton {
    Up,
    Down,
    Left,
    Right,
    A,
    B,
    Start,
}

/// Maps Foreplay [`GamepadButtonId`] to Sexport Big Picture navigation button.
pub const fn map_gamepad_to_sexport_pad(btn: GamepadButtonId) -> Option<SexportPadButton> {
    Some(match btn {
        GamepadButtonId::DPadUp => SexportPadButton::Up,
        GamepadButtonId::DPadDown => SexportPadButton::Down,
        GamepadButtonId::DPadLeft => SexportPadButton::Left,
        GamepadButtonId::DPadRight => SexportPadButton::Right,
        GamepadButtonId::South => SexportPadButton::A,
        GamepadButtonId::East => SexportPadButton::B,
        GamepadButtonId::Start => SexportPadButton::Start,
        _ => return None,
    })
}

/// Focused-app routing guard: never forward controller buttons to Sexport while a launched
/// game is running or while Sexport does not hold window focus.
pub const fn should_route_pad_to_launcher(game_running: bool, launcher_focused: bool) -> bool {
    launcher_focused && !game_running
}

/// Scans [`FOREPLAY_ROOTS`] for valid Foreplay bundles containing `Game.fpproject`.
/// Absent roots are silently skipped so default Sexport layout stays unchanged.
pub fn discover_foreplay_bundles(disk: &mut dyn LauncherDisk) -> Vec<ForeplayGameEntry> {
    let mut found: Vec<ForeplayGameEntry> = Vec::new();
    for &root in FOREPLAY_ROOTS {
        let Ok(entries) = disk.list_dir(root) else { continue };
        let system_bundle = matches!(root, "/games" | "/store/games");
        for entry in entries {
            if !entry.is_dir {
                continue;
            }
            if validate_bundle_id(&entry.name).is_err() {
                continue;
            }
            let bundle_dir = format!("{root}/{}", entry.name);
            let project_path = format!("{bundle_dir}/Game.fpproject");
            let Ok(bytes) = disk.read_file(&project_path, crate::MAX_MANIFEST_BYTES) else {
                continue;
            };
            let Ok(text) = core::str::from_utf8(&bytes) else { continue };
            let Ok(project) = FpProject::parse(text) else { continue };

            let manifest = disk
                .read_file(&format!("{bundle_dir}/sexshop.manifest"), crate::MAX_MANIFEST_BYTES)
                .ok()
                .and_then(|b| core::str::from_utf8(&b).ok().and_then(|t| SexshopManifest::parse(t).ok()));

            let id = manifest
                .as_ref()
                .map(|m| m.name.clone())
                .unwrap_or_else(|| entry.name.to_ascii_lowercase());
            if found.iter().any(|existing| existing.id == id) {
                continue;
            }
            let title = if !project.name.is_empty() {
                project.name.clone()
            } else {
                id.clone()
            };
            let version = manifest
                .as_ref()
                .map(|m| m.version.clone())
                .unwrap_or_else(|| "0.1.0".to_string());
            let program = manifest
                .as_ref()
                .map(|m| m.program.clone())
                .unwrap_or_else(|| FERNBANK_PROGRAM.to_string());
            let project_rel = manifest
                .as_ref()
                .map(|m| m.project_file.clone())
                .unwrap_or_else(|| "Game.fpproject".to_string());
            if validate_confined_path(&project_rel).is_err() {
                continue;
            }
            let fullscreen_default = manifest.as_ref().map_or(true, |m| m.fullscreen_default);
            let gamepad_supported = manifest.as_ref().map_or(true, |m| m.gamepad_supported);

            found.push(ForeplayGameEntry {
                id,
                title,
                version,
                program,
                bundle_dir,
                project_rel,
                level: project.level().to_string(),
                spawn: project.spawn().to_string(),
                fullscreen_default,
                gamepad_supported,
                system_bundle,
            });
        }
    }
    found
}

/// 256-byte O(1) lookup table for safe CLI token bytes: printable ASCII (`0x21..=0x7E`)
/// excluding shell metacharacters, backslashes, control bytes (`<= 0x20`), DEL (`0x7F`),
/// and C1/non-ASCII bytes (`>= 0x80`).
const SAFE_ARG_BYTE: [bool; 256] = {
    let mut lut = [false; 256];
    let mut b = 0x21usize;
    while b <= 0x7E {
        lut[b] = !matches!(
            b as u8,
            b'\\' | b';' | b'|' | b'&' | b'$' | b'`' | b'>' | b'<' | b'(' | b')' | b'\'' | b'"'
        );
        b += 1;
    }
    lut
};

#[inline]
fn is_safe_arg_bytes(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| SAFE_ARG_BYTE[b as usize])
}

/// Validates a safe non-flag CLI argument token (no leading `-`, whitespace, control chars,
/// `..`, backslashes, or shell metacharacters).
pub fn validate_arg_token(tok: &str, max_len: usize) -> Result<&str, &'static str> {
    if tok.is_empty() || tok.len() > max_len || tok.starts_with('-') {
        return Err("invalid or flag-like launch token");
    }
    if tok.contains("..") || !is_safe_arg_bytes(tok.as_bytes()) {
        return Err("unsafe launch token rejected");
    }
    Ok(tok)
}

/// Validates a confined `--project` path (optional single leading `/`, no `//`, `..`,
/// leading `-` on the relative part, whitespace, control chars, or shell metacharacters).
pub fn validate_project_path(path: &str) -> Result<&str, &'static str> {
    if path.is_empty() || path.len() > crate::manifest::SEXPKG_REL_MAX + 64 {
        return Err("unsafe project path rejected");
    }
    let rel = path.strip_prefix('/').unwrap_or(path);
    if rel.starts_with('/') || rel.starts_with('-') || rel.ends_with('/') {
        return Err("unsafe project path rejected");
    }
    if !is_safe_arg_bytes(rel.as_bytes()) {
        return Err("unsafe project path rejected");
    }
    if rel.split('/').any(|p| p.is_empty() || p == "." || p == "..") {
        return Err("unsafe project path rejected");
    }
    Ok(path)
}

/// Returns `true` when `dir` sits directly beneath one of [`FOREPLAY_ROOTS`] with a valid bundle id.
pub fn is_confined_bundle_dir(dir: &str) -> bool {
    FOREPLAY_ROOTS.iter().any(|root| {
        dir.strip_prefix(root)
            .and_then(|rest| rest.strip_prefix('/'))
            .is_some_and(|id| !id.contains('/') && validate_bundle_id(id).is_ok())
    })
}

/// Validates user-supplied launch args (rejects control chars, NUL, DEL/C1, `..`, and shell metacharacters).
pub fn sanitize_extra_args(raw: &str) -> Result<Vec<String>, &'static str> {
    if raw.len() > crate::MAX_MANIFEST_BYTES {
        return Err("unsafe launch argument rejected");
    }
    let mut out = Vec::new();
    for tok in raw.split_ascii_whitespace() {
        if tok.contains("..") || !is_safe_arg_bytes(tok.as_bytes()) {
            return Err("unsafe launch argument rejected");
        }
        out.push(tok.to_string());
    }
    Ok(out)
}

/// Builds the argument string passed to SexOS `launch::run` / `direct::prepare`.
///
/// For Foreplay bundles, injects `--play`, `--fullscreen`/`--windowed`, `--spawn`,
/// `--project`, and `--controller-profile` cleanly. For non-Foreplay titles (such as
/// `driftspark` or `velvet`), forwards only sanitized `extra_args` so existing CLI
/// contracts stay untouched.
pub fn build_launch_args(
    is_foreplay: bool,
    bundle_project_path: Option<&str>,
    fullscreen: bool,
    controller_profile: Option<&str>,
    extra_args: &str,
) -> Result<String, &'static str> {
    build_launch_args_with_spawn(
        is_foreplay,
        bundle_project_path,
        None,
        fullscreen,
        controller_profile,
        extra_args,
    )
}

/// Same as [`build_launch_args`], overriding the default spawn point when `Game.fpproject` sets one.
pub fn build_launch_args_with_spawn(
    is_foreplay: bool,
    bundle_project_path: Option<&str>,
    default_spawn: Option<&str>,
    fullscreen: bool,
    controller_profile: Option<&str>,
    extra_args: &str,
) -> Result<String, &'static str> {
    let extra = sanitize_extra_args(extra_args)?;
    if !is_foreplay {
        return Ok(extra.join(" "));
    }
    let mut la = LaunchArgs {
        play: true,
        fullscreen: Some(fullscreen),
        project: bundle_project_path.map(str::to_string),
        controller_profile: controller_profile.map(str::to_string),
        ..LaunchArgs::default()
    };
    if let Some(sp) = default_spawn.filter(|s| !s.is_empty()) {
        validate_arg_token(sp, 64)?;
        la.spawn = sp.to_string();
    }
    if let Some(p) = &la.project {
        validate_project_path(p)?;
    }
    if let Some(c) = &la.controller_profile {
        validate_arg_token(c, 48)?;
        if !c.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
            return Err("invalid controller profile");
        }
    }
    if !extra.is_empty() {
        let refs: Vec<&str> = extra.iter().map(String::as_str).collect();
        let parsed = LaunchArgs::parse(refs)?;
        la.play = parsed.play;
        if parsed.fullscreen.is_some() {
            la.fullscreen = parsed.fullscreen;
        }
        if !parsed.spawn.is_empty() && extra.iter().any(|a| a == "--spawn") {
            la.spawn = parsed.spawn;
        }
        if parsed.width.is_some() {
            la.width = parsed.width;
        }
        if parsed.height.is_some() {
            la.height = parsed.height;
        }
        if parsed.bench_frames > 0 {
            la.bench_frames = parsed.bench_frames;
        }
        if !parsed.audio_enabled {
            la.audio_enabled = false;
        }
    }
    Ok(la.to_cmdline())
}
