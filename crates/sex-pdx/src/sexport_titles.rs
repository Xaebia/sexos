// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Sexport recompiled title manifest discovery, strict path confinement, and
//! SilkShell <-> SexFiles PDX wire contract.
//!
//! Pure `no_std`, zero heap. Upgraded machines with no `/games` or `/store/games`
//! directory report `0` titles with zero panics or layout changes.

pub const OP_TITLES_COUNT: u64 = 0x5358_5431;
pub const OP_TITLE_WORD: u64 = 0x5358_5432;
pub const OP_LAUNCH_PREP: u64 = 0x5358_5433;

pub const MAX_TITLES: usize = 16;
pub const ID_MAX: usize = 32;
pub const TITLE_MAX: usize = 48;
pub const COVER_MAX: usize = 64;
pub const EXEC_MAX: usize = 96;
pub const PROFILE_MAX: usize = 32;

/// Serialized fixed byte size per title over `OP_TITLE_WORD` (8-byte chunks).
pub const WIRE_BYTES: usize = 32 + 48 + 64 + 96 + 32; // 272 bytes = 34 u64 words

/// Pure caller check: only `SilkShell` (`SHELL_PD = 3`) may query or prepare
/// Sexport launcher titles via `SexFiles`.
#[inline]
pub const fn caller_allowed(caller_pd: u32) -> bool {
    caller_pd == crate::shell_ready::SHELL_PD_ID
}

/// Validates a Sexport title identifier (`[A-Za-z0-9_-]+`, 1..=24 bytes so it
/// fits inside a 3-word PDX IPC request). Rejects slashes, `..`, whitespace, NULs,
/// and shell metacharacters.
pub fn valid_game_id(id: &str) -> bool {
    let b = id.as_bytes();
    !b.is_empty()
        && b.len() <= 24
        && b.iter()
            .all(|&c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
}

/// Packs a validated game ID (<= 24 ASCII bytes) into 3 `u64` PDX args.
pub fn pack_id_args(id: &str) -> Option<[u64; 3]> {
    if !valid_game_id(id) {
        return None;
    }
    let mut raw = [0u8; 24];
    raw[..id.len()].copy_from_slice(id.as_bytes());
    Some([
        u64::from_le_bytes(raw[0..8].try_into().ok()?),
        u64::from_le_bytes(raw[8..16].try_into().ok()?),
        u64::from_le_bytes(raw[16..24].try_into().ok()?),
    ])
}

fn has_unsafe_bytes(path: &[u8]) -> bool {
    path.is_empty()
        || path.iter().any(|&c| {
            c < 0x21
                || c == 0x7F
                || matches!(
                    c,
                    b'\\' | b';' | b'|' | b'&' | b'$' | b'`' | b'"' | b'\'' | b'<' | b'>' | b'*' | b'?'
                )
        })
}

fn has_dot_segments_or_double_slash(rest: &[u8]) -> bool {
    if rest.is_empty() || rest.starts_with(b"/") || rest.ends_with(b"/") {
        return true;
    }
    rest.split(|&c| c == b'/')
        .any(|seg| seg.is_empty() || seg == b"." || seg == b"..")
}

/// Strict path confinement for Sexport title executables:
/// Must be an absolute normalized path strictly inside `/games/` or `/store/games/`,
/// with zero `..`/`.` segments, double slashes, whitespace, or shell characters.
pub fn confine_game_exec_path(path: &str) -> bool {
    let b = path.as_bytes();
    if b.len() > EXEC_MAX || has_unsafe_bytes(b) {
        return false;
    }
    let rest = if let Some(r) = b.strip_prefix(b"/games/") {
        r
    } else if let Some(r) = b.strip_prefix(b"/store/games/") {
        r
    } else {
        return false;
    };
    !has_dot_segments_or_double_slash(rest)
}

/// Strict confinement for optional cover/icon metadata:
/// Either a plain built-in icon token (`[a-z0-9_-]+`), or a file path confined
/// under `/games/` or `/store/games/`.
pub fn confine_cover_path(cover: &str) -> bool {
    let b = cover.as_bytes();
    if b.is_empty() {
        return true;
    }
    if b.len() > COVER_MAX || has_unsafe_bytes(b) {
        return false;
    }
    if b.starts_with(b"/") {
        let rest = if let Some(r) = b.strip_prefix(b"/games/") {
            r
        } else if let Some(r) = b.strip_prefix(b"/store/games/") {
            r
        } else {
            return false;
        };
        !has_dot_segments_or_double_slash(rest)
    } else {
        b.iter()
            .all(|&c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_' || c == b'.')
            && !cover.contains("..")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SexportTitle {
    pub id: [u8; ID_MAX],
    pub id_len: u8,
    pub title: [u8; TITLE_MAX],
    pub title_len: u8,
    pub cover: [u8; COVER_MAX],
    pub cover_len: u8,
    pub exec_path: [u8; EXEC_MAX],
    pub exec_len: u8,
    pub controller_profile: [u8; PROFILE_MAX],
    pub profile_len: u8,
}

impl SexportTitle {
    pub const EMPTY: Self = Self {
        id: [0; ID_MAX],
        id_len: 0,
        title: [0; TITLE_MAX],
        title_len: 0,
        cover: [0; COVER_MAX],
        cover_len: 0,
        exec_path: [0; EXEC_MAX],
        exec_len: 0,
        controller_profile: [0; PROFILE_MAX],
        profile_len: 0,
    };

    pub fn new(
        id: &str,
        title: &str,
        cover: &str,
        exec_path: &str,
        controller_profile: &str,
    ) -> Option<Self> {
        if !valid_game_id(id)
            || title.trim().is_empty()
            || !confine_game_exec_path(exec_path)
            || !confine_cover_path(cover)
        {
            return None;
        }
        let mut out = Self::EMPTY;
        out.id_len = copy_ascii(&mut out.id, id.as_bytes());
        out.title_len = copy_ascii(&mut out.title, title.trim().as_bytes());
        out.cover_len = copy_ascii(&mut out.cover, cover.trim().as_bytes());
        out.exec_len = copy_ascii(&mut out.exec_path, exec_path.as_bytes());
        let prof = if controller_profile.trim().is_empty() {
            "auto"
        } else {
            controller_profile.trim()
        };
        out.profile_len = copy_ascii(&mut out.controller_profile, prof.as_bytes());
        Some(out)
    }

    pub fn id_str(&self) -> &str {
        core::str::from_utf8(&self.id[..self.id_len as usize]).unwrap_or("")
    }

    pub fn title_str(&self) -> &str {
        core::str::from_utf8(&self.title[..self.title_len as usize]).unwrap_or("")
    }

    pub fn cover_str(&self) -> &str {
        core::str::from_utf8(&self.cover[..self.cover_len as usize]).unwrap_or("")
    }

    pub fn exec_str(&self) -> &str {
        core::str::from_utf8(&self.exec_path[..self.exec_len as usize]).unwrap_or("")
    }

    pub fn controller_profile_str(&self) -> &str {
        let s = core::str::from_utf8(&self.controller_profile[..self.profile_len as usize])
            .unwrap_or("auto");
        if s.is_empty() { "auto" } else { s }
    }

    pub fn is_valid(&self) -> bool {
        valid_game_id(self.id_str())
            && !self.title_str().is_empty()
            && confine_game_exec_path(self.exec_str())
            && confine_cover_path(self.cover_str())
    }

    /// Formats `run <id>` into `out` after re-checking `valid_game_id`.
    pub fn format_run_args(&self, out: &mut [u8]) -> Option<usize> {
        let id = self.id_str();
        if !self.is_valid() {
            return None;
        }
        let prefix = b"run ";
        let total = prefix.len() + id.len();
        if total > out.len() {
            return None;
        }
        out[..prefix.len()].copy_from_slice(prefix);
        out[prefix.len()..total].copy_from_slice(id.as_bytes());
        Some(total)
    }

    pub fn encode_bytes(&self, out: &mut [u8; WIRE_BYTES]) {
        out.fill(0);
        out[0..32].copy_from_slice(&self.id);
        out[32..80].copy_from_slice(&self.title);
        out[80..144].copy_from_slice(&self.cover);
        out[144..240].copy_from_slice(&self.exec_path);
        out[240..272].copy_from_slice(&self.controller_profile);
    }

    pub fn decode_bytes(raw: &[u8; WIRE_BYTES]) -> Option<Self> {
        fn slice_str(s: &[u8]) -> Option<&str> {
            let len = s.iter().position(|&b| b == 0).unwrap_or(s.len());
            core::str::from_utf8(&s[..len]).ok()
        }
        Self::new(
            slice_str(&raw[0..32])?,
            slice_str(&raw[32..80])?,
            slice_str(&raw[80..144])?,
            slice_str(&raw[144..240])?,
            slice_str(&raw[240..272])?,
        )
    }
}

fn copy_ascii(dst: &mut [u8], src: &[u8]) -> u8 {
    let n = src.len().min(dst.len());
    dst[..n].copy_from_slice(&src[..n]);
    n as u8
}

/// Parse a `title.toml` / `manifest.toml` file inside `/games/<dir>/` or
/// `/store/games/<dir>/`. Returns `None` if required fields are missing or fail
/// path confinement (`..`, outside `/games` or `/store/games`, etc.).
pub fn parse_title_manifest(raw: &[u8], default_dir: &str) -> Option<SexportTitle> {
    let text = core::str::from_utf8(raw).ok()?;
    let (mut id, mut title, mut cover, mut exec, mut profile) = ("", "", "", "", "");
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with('[') {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let k = k.trim();
        let v = v.trim();
        let v = v
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .or_else(|| v.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
            .unwrap_or(v)
            .trim();
        match k {
            "id" => id = v,
            "title" | "name" => title = v,
            "cover" | "icon" => cover = v,
            "exec" | "binary" | "program" => exec = v,
            "controller" | "controller_profile" | "gamepad" => profile = v,
            _ => {}
        }
    }
    if id.is_empty() {
        id = default_dir;
    }
    if title.is_empty() {
        title = id;
    }
    SexportTitle::new(id, title, cover, exec, profile)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confines_exec_paths_and_rejects_traversal_or_system_paths() {
        assert!(confine_game_exec_path("/games/sm64/sm64"));
        assert!(confine_game_exec_path("/store/games/elden/bin/game.exe"));
        assert!(!confine_game_exec_path("/bin/spindle"));
        assert!(!confine_game_exec_path("/system/kernel"));
        assert!(!confine_game_exec_path("/games/../bin/sh"));
        assert!(!confine_game_exec_path("/games/foo/../bar"));
        assert!(!confine_game_exec_path("/games/foo/./bar"));
        assert!(!confine_game_exec_path("/games/foo//bar"));
        assert!(!confine_game_exec_path("/games/foo;rm -rf /"));
        assert!(!confine_game_exec_path("games/sm64/sm64"));
        assert!(!confine_game_exec_path("/games/"));
        assert!(!confine_game_exec_path(""));
    }

    #[test]
    fn parses_manifest_and_roundtrips_wire_bytes() {
        let toml = br#"
id = "sm64-recomp"
title = "Super Mario 64"
cover = "/games/sm64-recomp/cover.png"
exec = "/games/sm64-recomp/sm64.exe"
controller_profile = "dualsense"
"#;
        let t = parse_title_manifest(toml, "sm64-recomp").unwrap();
        assert_eq!(t.id_str(), "sm64-recomp");
        assert_eq!(t.title_str(), "Super Mario 64");
        assert_eq!(t.cover_str(), "/games/sm64-recomp/cover.png");
        assert_eq!(t.exec_str(), "/games/sm64-recomp/sm64.exe");
        assert_eq!(t.controller_profile_str(), "dualsense");

        let mut args = [0u8; 64];
        let n = t.format_run_args(&mut args).unwrap();
        assert_eq!(&args[..n], b"run sm64-recomp");

        let mut wire = [0u8; WIRE_BYTES];
        t.encode_bytes(&mut wire);
        let decoded = SexportTitle::decode_bytes(&wire).unwrap();
        assert_eq!(decoded, t);

        let evil = br#"
id = "evil"
exec = "/games/../bin/sh"
"#;
        assert!(parse_title_manifest(evil, "evil").is_none());
        assert!(caller_allowed(3));
        assert!(!caller_allowed(15));
    }
}
