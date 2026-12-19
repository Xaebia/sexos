// SPDX-License-Identifier: GPL-3.0-only
//! `x9-explore` (`x9top`): Interactive X9 / SXP namespace & capability-scoped file explorer.
//! Pure `#![no_std]` + `alloc`.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write;

use crate::host::{DirEntry, EntryKind, Host};
use crate::path;
use crate::tui::widgets::{
    box_bot, box_row, box_top, push_bg, push_fg, AMBER, BORDER, CYAN, EMERALD, FROST, MUTE,
    ROSE, SEL_BG,
};
use crate::tui::{TuiExit, TuiKey, TuiOutput};

pub struct X9ExploreApp {
    cwd: String,
    entries: Vec<DirEntry>,
    selected: usize,
    scroll: usize,
    filter: String,
    filtering: bool,
    preview: Vec<String>,
}

impl X9ExploreApp {
    pub fn new(host: &dyn Host, start_path: Option<&str>) -> Result<Self, String> {
        let base = host.cwd();
        let cwd = match start_path {
            Some(p) => path::resolve(&base, &host.home(), p),
            None => base,
        };
        let mut app = Self {
            cwd,
            entries: Vec::new(),
            selected: 0,
            scroll: 0,
            filter: String::new(),
            filtering: false,
            preview: Vec::new(),
        };
        app.reload(host)?;
        Ok(app)
    }

    fn reload(&mut self, host: &dyn Host) -> Result<(), String> {
        let mut list = host.list_dir(&self.cwd)?;
        list.sort_by(|a, b| {
            let ad = a.kind == EntryKind::Dir;
            let bd = b.kind == EntryKind::Dir;
            bd.cmp(&ad).then_with(|| a.name.cmp(&b.name))
        });
        if !self.filter.is_empty() {
            let f = self.filter.to_lowercase();
            list.retain(|e| e.name.to_lowercase().contains(&f));
        }
        self.entries = list;
        if self.selected >= self.entries.len() {
            self.selected = self.entries.len().saturating_sub(1);
        }
        self.update_preview(host);
        Ok(())
    }

    fn update_preview(&mut self, host: &dyn Host) {
        self.preview.clear();
        let Some(entry) = self.entries.get(self.selected) else { return };
        let full = path::resolve(&self.cwd, &host.home(), &entry.name);
        if entry.kind == EntryKind::Dir {
            if let Ok(sub) = host.list_dir(&full) {
                for e in sub.into_iter().take(24) {
                    let tag = if e.kind == EntryKind::Dir { "/" } else { "" };
                    self.preview.push(format!("{}{}", e.name, tag));
                }
            }
        } else if let Ok(bytes) = host.read_file(&full) {
            self.preview = preview_sxp_bytes(&bytes);
        }
    }

    pub fn init(&mut self, cols: usize, rows: usize) -> TuiOutput {
        let mut s = String::from("\x1b[?1049h\x1b[?25l");
        s.push_str(&self.render(cols, rows));
        TuiOutput::frame(s)
    }

    pub fn key(&mut self, key: TuiKey, host: &dyn Host, cols: usize, rows: usize) -> TuiOutput {
        if self.filtering {
            match key {
                TuiKey::Escape | TuiKey::Enter => self.filtering = false,
                TuiKey::Backspace => {
                    self.filter.pop();
                    let _ = self.reload(host);
                }
                TuiKey::Char(c) if !c.is_control() => {
                    self.filter.push(c);
                    let _ = self.reload(host);
                }
                TuiKey::CtrlC => return TuiOutput::finish(String::from("\x1b[?25h\x1b[?1049l"), TuiExit::Done),
                _ => {}
            }
            return TuiOutput::frame(self.render(cols, rows));
        }

        match key {
            TuiKey::Char('q') | TuiKey::Escape | TuiKey::CtrlC => {
                return TuiOutput::finish(String::from("\x1b[?25h\x1b[?1049l"), TuiExit::Done);
            }
            TuiKey::Up | TuiKey::Char('k') => {
                self.selected = self.selected.saturating_sub(1);
                self.update_preview(host);
            }
            TuiKey::Down | TuiKey::Char('j') => {
                if self.selected + 1 < self.entries.len() {
                    self.selected += 1;
                    self.update_preview(host);
                }
            }
            TuiKey::Left | TuiKey::Char('h') | TuiKey::Backspace => {
                self.cwd = path::resolve(&self.cwd, &host.home(), "..");
                self.selected = 0;
                self.scroll = 0;
                let _ = self.reload(host);
            }
            TuiKey::Enter | TuiKey::Right | TuiKey::Char('l') => {
                if let Some(e) = self.entries.get(self.selected).cloned() {
                    if e.kind == EntryKind::Dir {
                        self.cwd = path::resolve(&self.cwd, &host.home(), &e.name);
                        self.selected = 0;
                        self.scroll = 0;
                        let _ = self.reload(host);
                    }
                }
            }
            TuiKey::Char('/') => self.filtering = true,
            TuiKey::Char('r') => {
                let _ = self.reload(host);
            }
            _ => {}
        }
        TuiOutput::frame(self.render(cols, rows))
    }

    pub fn render(&mut self, cols: usize, rows: usize) -> String {
        let cols = cols.max(48);
        let rows = rows.max(12);
        let mut out = String::from("\x1b[H\x1b[2J");
        let badge = format!("xsh://local{} | cap:rwcd | SXP Walk/Stat", self.cwd);
        out.push_str(&box_top("x9-i · SXP Namespace", &badge, cols, BORDER, CYAN, EMERALD));
        out.push('\n');

        let mut hdr = String::new();
        push_fg(&mut hdr, AMBER);
        let _ = write!(hdr, "{:<26} {:<6} {:>10}  {}", "NODE", "MODE", "SIZE", "PREVIEW");
        hdr.push_str("\x1b[0m");
        out.push_str(&box_row(&hdr, cols, BORDER));
        out.push('\n');

        let body_rows = rows.saturating_sub(5);
        if self.selected < self.scroll {
            self.scroll = self.selected;
        } else if self.selected >= self.scroll + body_rows {
            self.scroll = self.selected + 1 - body_rows;
        }

        for r in 0..body_rows {
            let idx = self.scroll + r;
            let mut line = String::new();
            if let Some(e) = self.entries.get(idx) {
                let sel = idx == self.selected;
                if sel {
                    push_bg(&mut line, SEL_BG);
                    push_fg(&mut line, FROST);
                } else {
                    push_fg(&mut line, if e.kind == EntryKind::Dir { CYAN } else { FROST });
                }
                let suffix = if e.kind == EntryKind::Dir { "/" } else { "" };
                let name = format!("{}{}", e.name, suffix);
                let mode = if e.kind == EntryKind::Dir { "rwxr-x" } else { "rw-r--" };
                let _ = write!(line, "{:<26} ", trunc(&name, 26));
                if !sel { push_fg(&mut line, EMERALD); }
                let _ = write!(line, "{:<6} ", mode);
                if !sel { push_fg(&mut line, MUTE); }
                let _ = write!(line, "{:>10}  ", e.size);
                line.push_str("\x1b[0m");
            } else {
                let _ = write!(line, "{:<46}", "");
            }
            if let Some(pv) = self.preview.get(r) {
                push_fg(&mut line, MUTE);
                line.push_str(&trunc(pv, cols.saturating_sub(52)));
                line.push_str("\x1b[0m");
            }
            out.push_str(&box_row(&line, cols, BORDER));
            out.push('\n');
        }

        let footer = if self.filtering {
            format!("Filter: {}_", self.filter)
        } else {
            String::from("j/k: move | Enter/l: walk | h: parent | /: filter | r: refresh | q: quit")
        };
        out.push_str(&box_bot(&footer, cols, BORDER, ROSE));
        out
    }
}

fn trunc(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut o: String = s.chars().take(max.saturating_sub(1)).collect();
        o.push('…');
        o
    }
}

fn read_u16_le(b: &[u8], off: usize) -> Option<u16> {
    let s = b.get(off..off + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_le(b: &[u8], off: usize) -> Option<u64> {
    let s = b.get(off..off + 8)?;
    Some(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn read_f32_le(b: &[u8], off: usize) -> Option<f32> {
    let s = b.get(off..off + 4)?;
    Some(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn decode_sx3d_preview(bytes: &[u8]) -> Option<Vec<String>> {
    if bytes.len() < 32 || bytes.get(0..4) != Some(b"SX3D") || bytes[4] != 1 {
        return None;
    }
    let flags = bytes[5];
    let camera_count = read_u16_le(bytes, 6)?;
    let entity_count = read_u32_le(bytes, 8)?;
    let material_count = read_u16_le(bytes, 12)?;
    let light_count = read_u16_le(bytes, 14)?;
    let asset_uri_count = read_u16_le(bytes, 16)?;
    let string_arena_len = read_u32_le(bytes, 20)?;
    let epoch = read_u64_le(bytes, 24)?;

    let asset_refs_start = 32usize
        .checked_add((camera_count as usize).checked_mul(48)?)?
        .checked_add((light_count as usize).checked_mul(32)?)?
        .checked_add((material_count as usize).checked_mul(48)?)?;
    let entities_start = asset_refs_start.checked_add((asset_uri_count as usize).checked_mul(8)?)?;
    let arena_start = entities_start.checked_add((entity_count as usize).checked_mul(64)?)?;
    let total_end = arena_start.checked_add(string_arena_len as usize)?;
    let arena = bytes.get(arena_start..total_end)?;

    let mut lines = Vec::new();
    lines.push(format!("SX3D v1 · epoch {} (flags 0x{:02x})", epoch, flags));
    lines.push(format!("entities: {}  materials: {}", entity_count, material_count));
    lines.push(format!("cameras:  {}  lights:    {}", camera_count, light_count));
    lines.push(format!("assets:   {}  arena: {} B", asset_uri_count, string_arena_len));

    let max_assets = 20usize.min(asset_uri_count as usize);
    for i in 0..max_assets {
        let ref_off = asset_refs_start + i * 8;
        let uri_off = read_u32_le(bytes, ref_off)? as usize;
        let uri_len = read_u32_le(bytes, ref_off + 4)? as usize;
        let uri_end = uri_off.checked_add(uri_len)?;
        let uri_slice = arena.get(uri_off..uri_end)?;
        let uri = core::str::from_utf8(uri_slice).unwrap_or("<invalid utf-8>");
        lines.push(format!("asset[{}]: {}", i, uri));
    }
    if (asset_uri_count as usize) > max_assets {
        lines.push(format!("… +{} more assets", (asset_uri_count as usize) - max_assets));
    }
    lines.truncate(24);
    Some(lines)
}

fn decode_sxms_preview(bytes: &[u8]) -> Option<Vec<String>> {
    if bytes.len() < 64 || bytes.get(0..4) != Some(b"SXMS") || bytes[4] != 1 {
        return None;
    }
    let flags = bytes[5];
    let meshlet_count = read_u16_le(bytes, 6)?;
    let vertex_count = read_u32_le(bytes, 8)?;
    let index_count = read_u32_le(bytes, 12)?;
    let aabb_min = [
        read_f32_le(bytes, 16)?,
        read_f32_le(bytes, 20)?,
        read_f32_le(bytes, 24)?,
    ];
    let aabb_max = [
        read_f32_le(bytes, 28)?,
        read_f32_le(bytes, 32)?,
        read_f32_le(bytes, 36)?,
    ];
    let radius = read_f32_le(bytes, 52)?;

    let expected_len = 64usize
        .checked_add((meshlet_count as usize).checked_mul(32)?)?
        .checked_add((vertex_count as usize).checked_mul(16)?)?
        .checked_add((index_count as usize).checked_mul(4)?)?;
    if bytes.len() < expected_len {
        return None;
    }

    let triangles = index_count / 3;
    Some(alloc::vec![
        format!("SXMSH v1 · {} B (flags 0x{:02x})", bytes.len(), flags),
        format!("meshlets: {}  vertices (16B): {}", meshlet_count, vertex_count),
        format!("triangles: {}  indices: {}", triangles, index_count),
        format!("bounding radius: {:.3} m", radius),
        format!(
            "aabb: [{:.2},{:.2},{:.2}]..[{:.2},{:.2},{:.2}]",
            aabb_min[0], aabb_min[1], aabb_min[2], aabb_max[0], aabb_max[1], aabb_max[2]
        ),
    ])
}

fn decode_sxdl_preview(bytes: &[u8]) -> Option<Vec<String>> {
    if bytes.len() < 16 || bytes.get(0..4) != Some(b"SXDL") || bytes[4] != 1 {
        return None;
    }
    let flags = bytes[5];
    let delta_count = read_u16_le(bytes, 6)?;
    let tick = read_u32_le(bytes, 8)?;
    let world_extent_m = read_f32_le(bytes, 12)?;

    let expected_len = 16usize.checked_add((delta_count as usize).checked_mul(16)?)?;
    if bytes.len() < expected_len {
        return None;
    }

    Some(alloc::vec![
        format!("SXDL v1 · Morton delta stream (flags 0x{:02x})", flags),
        format!("tick: {}  delta_count: {} (16B)", tick, delta_count),
        format!("world_extent_m: {:.2} m", world_extent_m),
        format!("payload: {} B ({} B total)", (delta_count as usize) * 16, bytes.len()),
    ])
}

fn decode_sxui_preview(bytes: &[u8]) -> Option<Vec<String>> {
    if bytes.len() < 16 || bytes.get(0..4) != Some(b"SXUI") || bytes[4] != 1 {
        return None;
    }
    let version = bytes[4];
    let root_index = read_u16_le(bytes, 6)?;
    let node_count = read_u32_le(bytes, 8)?;
    let string_table_len = read_u32_le(bytes, 12)?;

    let expected_len = 16usize
        .checked_add((node_count as usize).checked_mul(32)?)?
        .checked_add(string_table_len as usize)?;
    if bytes.len() < expected_len {
        return None;
    }

    Some(alloc::vec![
        format!("SXUI v{} · UI scene graph (root #{})", version, root_index),
        format!("node_count: {}  string_table_len: {} B", node_count, string_table_len),
        format!("total: {} B", bytes.len()),
    ])
}

fn decode_sxp9_preview(bytes: &[u8]) -> Option<Vec<String>> {
    if bytes.len() < 32 || bytes.get(0..4) != Some(b"SXP9") || bytes[4] != 1 {
        return None;
    }
    let flags = bytes[5];
    let op_count = read_u16_le(bytes, 6)?;
    let payload_len = read_u32_le(bytes, 8)?;
    let pku_domain = read_u32_le(bytes, 12)?;
    let session_id = read_u64_le(bytes, 16)?;
    let seq = read_u64_le(bytes, 24)?;

    let expected_len = 32usize.checked_add(payload_len as usize)?;
    if bytes.len() < expected_len {
        return None;
    }

    Some(alloc::vec![
        format!("SXP9 v1 · frame (flags 0x{:02x})", flags),
        format!("ops: {}  payload: {} B  pku: {}", op_count, payload_len, pku_domain),
        format!("session: 0x{:016x}  seq: {}", session_id, seq),
    ])
}

fn decode_sxbv_preview(bytes: &[u8]) -> Option<Vec<String>> {
    if bytes.len() < 48 || bytes.get(0..4) != Some(b"SXBV") || bytes[4] != 1 {
        return None;
    }
    let flags = bytes[5];
    let max_depth = read_u16_le(bytes, 6)?;
    let node_count = read_u32_le(bytes, 8)?;
    let tri_count = read_u32_le(bytes, 12)?;
    let root_aabb_min = [
        read_f32_le(bytes, 16)?,
        read_f32_le(bytes, 20)?,
        read_f32_le(bytes, 24)?,
    ];
    let root_aabb_max = [
        read_f32_le(bytes, 28)?,
        read_f32_le(bytes, 32)?,
        read_f32_le(bytes, 36)?,
    ];
    let bvh2_equiv_nodes = read_u32_le(bytes, 40)?;

    let expected_len = 48usize
        .checked_add((node_count as usize).checked_mul(80)?)?
        .checked_add((tri_count as usize).checked_mul(48)?)?;
    if bytes.len() < expected_len {
        return None;
    }

    let compression = if node_count > 0 && bvh2_equiv_nodes > 0 {
        let ratio = (bvh2_equiv_nodes as f32) / (node_count as f32);
        format!("{:.2}x ({} BVH2 -> {} CWBVH8)", ratio, bvh2_equiv_nodes, node_count)
    } else {
        String::from("n/a")
    };

    Some(alloc::vec![
        format!("SXBV v1 · CWBVH8 zero-build RT (flags 0x{:02x})", flags),
        format!("CWBVH8 nodes: {} (80B)  triangles: {} (48B)", node_count, tri_count),
        format!("max_depth: {}  BVH2 compression: {}", max_depth, compression),
        format!(
            "root_aabb: [{:.2},{:.2},{:.2}]..[{:.2},{:.2},{:.2}]",
            root_aabb_min[0], root_aabb_min[1], root_aabb_min[2],
            root_aabb_max[0], root_aabb_max[1], root_aabb_max[2],
        ),
        format!("total: {} B", bytes.len()),
    ])
}

fn decode_sxtx_preview(bytes: &[u8]) -> Option<Vec<String>> {
    if bytes.len() < 32 || bytes.get(0..4) != Some(b"SXTX") || bytes[4] != 1 {
        return None;
    }
    let format_code = bytes[5];
    let mip_count = bytes[6];
    let flags = bytes[7];
    let base_width = read_u16_le(bytes, 8)?;
    let base_height = read_u16_le(bytes, 10)?;
    let array_layers = read_u16_le(bytes, 12)?;
    let total_payload_bytes = read_u32_le(bytes, 16)?;

    let mips_bytes = (mip_count as usize).checked_mul(16)?;
    let payload_start = 32usize.checked_add(mips_bytes)?;
    let expected_len = payload_start.checked_add(total_payload_bytes as usize)?;
    if bytes.len() < expected_len {
        return None;
    }

    let fmt_name = match format_code {
        1 => "BC7_RGBA_UNORM_SRGB",
        2 => "ASTC_4x4_RGBA_UNORM_SRGB",
        3 => "BC5_RG_UNORM",
        4 => "RGBA16_FLOAT_HDR",
        5 => "RGBA8_UNORM_SRGB",
        _ => "UNKNOWN",
    };

    let tag_slice = bytes.get(20..32)?;
    let tag_end = tag_slice.iter().position(|&b| b == 0).unwrap_or(tag_slice.len());
    let tag = core::str::from_utf8(&tag_slice[..tag_end]).unwrap_or("<bin>");

    let mut lines = alloc::vec![
        format!("SXTEX v1 · {} (flags 0x{:02x})", fmt_name, flags),
        format!(
            "dimensions: {}x{}  mips: {}  layers: {}",
            base_width, base_height, mip_count, array_layers
        ),
        format!(
            "payload: {} B ({} B total)  tag: {}",
            total_payload_bytes,
            bytes.len(),
            if tag.is_empty() { "-" } else { tag }
        ),
    ];

    let max_mips = 12usize.min(mip_count as usize);
    for i in 0..max_mips {
        let off = 32 + i * 16;
        let byte_len = read_u32_le(bytes, off + 4)?;
        let w = read_u16_le(bytes, off + 8)?;
        let h = read_u16_le(bytes, off + 10)?;
        let pitch = read_u32_le(bytes, off + 12)?;
        lines.push(format!("mip[{}]: {}x{} · {} B (pitch {} B)", i, w, h, byte_len, pitch));
    }
    if (mip_count as usize) > max_mips {
        lines.push(format!("… +{} more mips", (mip_count as usize) - max_mips));
    }
    lines.truncate(24);
    Some(lines)
}

fn decode_sxsk_preview(bytes: &[u8]) -> Option<Vec<String>> {
    if bytes.len() < 32 || bytes.get(0..4) != Some(b"SXSK") || bytes[4] != 1 {
        return None;
    }
    let flags = bytes[5];
    let joint_count = read_u16_le(bytes, 6)?;
    let skinned_vertex_count = read_u32_le(bytes, 8)?;
    let clip_count = read_u16_le(bytes, 12)?;
    let sample_frames = read_u16_le(bytes, 14)?;
    let clip_duration_ms = read_u32_le(bytes, 16)?;
    let sample_rate_hz = read_u16_le(bytes, 20)?;
    let string_arena_len = read_u32_le(bytes, 24)?;

    let joints_bytes = (joint_count as usize).checked_mul(88)?;
    let verts_bytes = (skinned_vertex_count as usize).checked_mul(8)?;
    let poses_count = (sample_frames as usize).checked_mul(joint_count as usize)?;
    let poses_bytes = poses_count.checked_mul(16)?;
    let expected_len = 32usize
        .checked_add(joints_bytes)?
        .checked_add(verts_bytes)?
        .checked_add(poses_bytes)?
        .checked_add(string_arena_len as usize)?;
    if bytes.len() < expected_len {
        return None;
    }

    Some(alloc::vec![
        format!("SXSK v1 · skeletal rig & clip (flags 0x{:02x})", flags),
        format!(
            "joints: {} (88B)  skinned vertices: {} (8B)",
            joint_count, skinned_vertex_count
        ),
        format!(
            "clips: {}  sample_frames: {}  duration: {} ms @ {} Hz",
            clip_count, sample_frames, clip_duration_ms, sample_rate_hz
        ),
        format!(
            "poses: {} (16B)  string_arena: {} B  total: {} B",
            poses_count, string_arena_len, bytes.len()
        ),
    ])
}

fn decode_sxgs_preview(bytes: &[u8]) -> Option<Vec<String>> {
    if bytes.len() < 48 || bytes.get(0..4) != Some(b"SXGS") || bytes[4] != 1 {
        return None;
    }
    let flags = bytes[5];
    let splat_count = read_u32_le(bytes, 8)?;
    let aabb_min = [
        read_f32_le(bytes, 12)?,
        read_f32_le(bytes, 16)?,
        read_f32_le(bytes, 20)?,
    ];
    let aabb_max = [
        read_f32_le(bytes, 24)?,
        read_f32_le(bytes, 28)?,
        read_f32_le(bytes, 32)?,
    ];
    let min_log_scale = read_f32_le(bytes, 36)?;
    let max_log_scale = read_f32_le(bytes, 40)?;

    let payload_bytes = (splat_count as usize).checked_mul(16)?;
    let expected_len = 48usize.checked_add(payload_bytes)?;
    if bytes.len() < expected_len {
        return None;
    }

    let ply_bytes = (splat_count as u64).saturating_mul(248);
    Some(alloc::vec![
        format!("SXGS v1 · 16B Gaussian splats (flags 0x{:02x})", flags),
        format!(
            "splats (16B): {}  payload: {} B  (15.5x smaller than {} B .ply)",
            splat_count, payload_bytes, ply_bytes
        ),
        format!(
            "aabb: [{:.2},{:.2},{:.2}]..[{:.2},{:.2},{:.2}]",
            aabb_min[0], aabb_min[1], aabb_min[2],
            aabb_max[0], aabb_max[1], aabb_max[2],
        ),
        format!(
            "log_scale: {:.3}..{:.3}  total: {} B",
            min_log_scale, max_log_scale, bytes.len()
        ),
    ])
}

/// Decode an SXP node payload into structured preview lines.
///
/// Checks binary SXP magic headers (`SX3D`, `SXMS`, `SXDL`, `SXUI`, `SXP9`, `SXBV`, `SXTX`, `SXSK`, `SXGS`)
/// *before* `core::str::from_utf8` because compact binary headers with small
/// integer fields are often accidentally valid ASCII/UTF-8.
pub fn preview_sxp_bytes(bytes: &[u8]) -> Vec<String> {
    if let Some(magic) = bytes.get(0..4) {
        let decoded = match magic {
            b"SX3D" => decode_sx3d_preview(bytes),
            b"SXMS" => decode_sxms_preview(bytes),
            b"SXDL" => decode_sxdl_preview(bytes),
            b"SXUI" => decode_sxui_preview(bytes),
            b"SXP9" => decode_sxp9_preview(bytes),
            b"SXBV" => decode_sxbv_preview(bytes),
            b"SXTX" => decode_sxtx_preview(bytes),
            b"SXSK" => decode_sxsk_preview(bytes),
            b"SXGS" => decode_sxgs_preview(bytes),
            _ => None,
        };
        if let Some(lines) = decoded {
            return lines;
        }
        if matches!(
            magic,
            b"SX3D" | b"SXMS" | b"SXDL" | b"SXUI" | b"SXP9" | b"SXBV" | b"SXTX" | b"SXSK" | b"SXGS"
        ) {
            let tag = core::str::from_utf8(magic).unwrap_or("SXP");
            return alloc::vec![format!("<binary {} node: truncated/invalid, {} bytes>", tag, bytes.len())];
        }
    }

    match core::str::from_utf8(bytes) {
        Ok(text) => text.lines().take(24).map(|l| l.to_string()).collect(),
        Err(_) => alloc::vec![format!("<binary SXP node: {} bytes>", bytes.len())],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_sx3d_preview_even_when_header_looks_like_utf8() {
        let uri = "hash://blake3:af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262";
        let uri_bytes = uri.as_bytes();
        // Small counts (< 0x80) make the entire header valid ASCII/UTF-8!
        let cam = 1u16;
        let light = 2u16;
        let mat = 3u16;
        let ent = 4u32;
        let assets = 1u16;
        let epoch = 12u64;

        let asset_refs_off = 32 + (cam as usize) * 48 + (light as usize) * 32 + (mat as usize) * 48;
        let arena_off = asset_refs_off + (assets as usize) * 8 + (ent as usize) * 64;
        let total = arena_off + uri_bytes.len();
        let mut buf = alloc::vec![0u8; total];

        buf[0..4].copy_from_slice(b"SX3D");
        buf[4] = 1;
        buf[5] = 0x01;
        buf[6..8].copy_from_slice(&cam.to_le_bytes());
        buf[8..12].copy_from_slice(&ent.to_le_bytes());
        buf[12..14].copy_from_slice(&mat.to_le_bytes());
        buf[14..16].copy_from_slice(&light.to_le_bytes());
        buf[16..18].copy_from_slice(&assets.to_le_bytes());
        buf[20..24].copy_from_slice(&(uri_bytes.len() as u32).to_le_bytes());
        buf[24..32].copy_from_slice(&epoch.to_le_bytes());

        buf[asset_refs_off..asset_refs_off + 4].copy_from_slice(&0u32.to_le_bytes());
        buf[asset_refs_off + 4..asset_refs_off + 8].copy_from_slice(&(uri_bytes.len() as u32).to_le_bytes());
        buf[arena_off..total].copy_from_slice(uri_bytes);

        // Confirm the raw buffer is accidentally valid UTF-8, yet still decoded as SX3D.
        assert!(core::str::from_utf8(&buf).is_ok());

        let preview = preview_sxp_bytes(&buf).join("\n");
        assert!(preview.contains("SX3D v1"));
        assert!(preview.contains("epoch 12"));
        assert!(preview.contains("entities: 4"));
        assert!(preview.contains("materials: 3"));
        assert!(preview.contains("cameras:  1"));
        assert!(preview.contains("lights:    2"));
        assert!(preview.contains(uri));
    }

    #[test]
    fn decodes_sxmsh_preview() {
        let meshlets = 2u16;
        let vertices = 10u32;
        let indices = 18u32; // 6 triangles
        let total = 64 + (meshlets as usize) * 32 + (vertices as usize) * 16 + (indices as usize) * 4;
        let mut buf = alloc::vec![0u8; total];

        buf[0..4].copy_from_slice(b"SXMS");
        buf[4] = 1;
        buf[5] = 0x02;
        buf[6..8].copy_from_slice(&meshlets.to_le_bytes());
        buf[8..12].copy_from_slice(&vertices.to_le_bytes());
        buf[12..16].copy_from_slice(&indices.to_le_bytes());
        // aabb_min = [-1.0, -2.0, -3.0], aabb_max = [1.0, 2.0, 3.0]
        buf[16..20].copy_from_slice(&(-1.0f32).to_le_bytes());
        buf[20..24].copy_from_slice(&(-2.0f32).to_le_bytes());
        buf[24..28].copy_from_slice(&(-3.0f32).to_le_bytes());
        buf[28..32].copy_from_slice(&(1.0f32).to_le_bytes());
        buf[32..36].copy_from_slice(&(2.0f32).to_le_bytes());
        buf[36..40].copy_from_slice(&(3.0f32).to_le_bytes());
        // bounding_sphere radius at [52..56] = 3.742
        buf[52..56].copy_from_slice(&(3.742f32).to_le_bytes());

        let preview = preview_sxp_bytes(&buf).join("\n");
        assert!(preview.contains("SXMSH v1"));
        assert!(preview.contains("meshlets: 2"));
        assert!(preview.contains("vertices (16B): 10"));
        assert!(preview.contains("triangles: 6"));
        assert!(preview.contains("indices: 18"));
        assert!(preview.contains("bounding radius: 3.742 m"));
    }

    #[test]
    fn decodes_sxdl_and_sxui_previews() {
        let deltas = 3u16;
        let mut sxdl = alloc::vec![0u8; 16 + (deltas as usize) * 16];
        sxdl[0..4].copy_from_slice(b"SXDL");
        sxdl[4] = 1;
        sxdl[6..8].copy_from_slice(&deltas.to_le_bytes());
        sxdl[8..12].copy_from_slice(&420u32.to_le_bytes());
        sxdl[12..16].copy_from_slice(&(256.5f32).to_le_bytes());

        let sxdl_preview = preview_sxp_bytes(&sxdl).join("\n");
        assert!(sxdl_preview.contains("SXDL v1"));
        assert!(sxdl_preview.contains("tick: 420"));
        assert!(sxdl_preview.contains("delta_count: 3"));
        assert!(sxdl_preview.contains("world_extent_m: 256.50 m"));

        let mut sxui = alloc::vec![0u8; 16 + 2 * 32 + 24];
        sxui[0..4].copy_from_slice(b"SXUI");
        sxui[4] = 1;
        sxui[6..8].copy_from_slice(&0u16.to_le_bytes());
        sxui[8..12].copy_from_slice(&2u32.to_le_bytes());
        sxui[12..16].copy_from_slice(&24u32.to_le_bytes());

        let sxui_preview = preview_sxp_bytes(&sxui).join("\n");
        assert!(sxui_preview.contains("SXUI v1"));
        assert!(sxui_preview.contains("node_count: 2"));
        assert!(sxui_preview.contains("string_table_len: 24 B"));
    }

    #[test]
    fn decodes_sxbv_and_sxtx_previews() {
        let node_count = 21u32;
        let tri_count = 132u32;
        let bvh2_equiv = 263u32;
        let total_sxbv = 48 + (node_count as usize) * 80 + (tri_count as usize) * 48;
        let mut sxbv = alloc::vec![0u8; total_sxbv];
        sxbv[0..4].copy_from_slice(b"SXBV");
        sxbv[4] = 1;
        sxbv[5] = 0;
        sxbv[6..8].copy_from_slice(&3u16.to_le_bytes()); // max_depth
        sxbv[8..12].copy_from_slice(&node_count.to_le_bytes());
        sxbv[12..16].copy_from_slice(&tri_count.to_le_bytes());
        sxbv[16..20].copy_from_slice(&(-9.1f32).to_le_bytes());
        sxbv[20..24].copy_from_slice(&(-0.5f32).to_le_bytes());
        sxbv[24..28].copy_from_slice(&(-7.7f32).to_le_bytes());
        sxbv[28..32].copy_from_slice(&(9.1f32).to_le_bytes());
        sxbv[32..36].copy_from_slice(&(5.4f32).to_le_bytes());
        sxbv[36..40].copy_from_slice(&(7.7f32).to_le_bytes());
        sxbv[40..44].copy_from_slice(&bvh2_equiv.to_le_bytes());

        let sxbv_preview = preview_sxp_bytes(&sxbv).join("\n");
        assert!(sxbv_preview.contains("SXBV v1 · CWBVH8"));
        assert!(sxbv_preview.contains("CWBVH8 nodes: 21 (80B)"));
        assert!(sxbv_preview.contains("triangles: 132 (48B)"));
        assert!(sxbv_preview.contains("max_depth: 3"));
        assert!(sxbv_preview.contains("12.52x (263 BVH2 -> 21 CWBVH8)"));
        assert!(sxbv_preview.contains("root_aabb: [-9.10,-0.50,-7.70]..[9.10,5.40,7.70]"));

        // Truncated SXBV must report truncated/invalid rather than falling back to UTF-8.
        let trunc_sxbv = preview_sxp_bytes(&sxbv[..48]).join("\n");
        assert!(trunc_sxbv.contains("truncated/invalid"));

        let mip_count = 5u8;
        let payload_bytes = 368u32;
        let total_sxtx = 32 + (mip_count as usize) * 16 + (payload_bytes as usize);
        let mut sxtx = alloc::vec![0u8; total_sxtx];
        sxtx[0..4].copy_from_slice(b"SXTX");
        sxtx[4] = 1;
        sxtx[5] = 1; // BC7_RGBA_UNORM_SRGB
        sxtx[6] = mip_count;
        sxtx[7] = 0;
        sxtx[8..10].copy_from_slice(&16u16.to_le_bytes());
        sxtx[10..12].copy_from_slice(&16u16.to_le_bytes());
        sxtx[12..14].copy_from_slice(&1u16.to_le_bytes());
        sxtx[16..20].copy_from_slice(&payload_bytes.to_le_bytes());
        sxtx[20..32].copy_from_slice(b"fsn-grid-bc7");

        let mips: [(u32, u32, u16, u16, u32); 5] = [
            (0, 256, 16, 16, 64),
            (256, 64, 8, 8, 32),
            (320, 16, 4, 4, 16),
            (336, 16, 2, 2, 16),
            (352, 16, 1, 1, 16),
        ];
        for (i, (off, len, w, h, pitch)) in mips.iter().enumerate() {
            let p = 32 + i * 16;
            sxtx[p..p + 4].copy_from_slice(&off.to_le_bytes());
            sxtx[p + 4..p + 8].copy_from_slice(&len.to_le_bytes());
            sxtx[p + 8..p + 10].copy_from_slice(&w.to_le_bytes());
            sxtx[p + 10..p + 12].copy_from_slice(&h.to_le_bytes());
            sxtx[p + 12..p + 16].copy_from_slice(&pitch.to_le_bytes());
        }

        let sxtx_preview = preview_sxp_bytes(&sxtx).join("\n");
        assert!(sxtx_preview.contains("SXTEX v1 · BC7_RGBA_UNORM_SRGB"));
        assert!(sxtx_preview.contains("dimensions: 16x16"));
        assert!(sxtx_preview.contains("mips: 5"));
        assert!(sxtx_preview.contains("layers: 1"));
        assert!(sxtx_preview.contains("payload: 368 B (480 B total)"));
        assert!(sxtx_preview.contains("tag: fsn-grid-bc7"));
        assert!(sxtx_preview.contains("mip[0]: 16x16 · 256 B (pitch 64 B)"));
        assert!(sxtx_preview.contains("mip[4]: 1x1 · 16 B (pitch 16 B)"));
    }

    #[test]
    fn decodes_sxsk_and_sxgs_previews() {
        // SXSK: 4 joints, 12 skinned vertices, 2 clips, 10 sample frames, 500 ms @ 20 Hz, 24B string arena.
        let joint_count = 4u16;
        let skinned_vertex_count = 12u32;
        let clip_count = 2u16;
        let sample_frames = 10u16;
        let clip_duration_ms = 500u32;
        let sample_rate_hz = 20u16;
        let string_arena_len = 24u32;
        let total_sxsk = 32
            + (joint_count as usize) * 88
            + (skinned_vertex_count as usize) * 8
            + (sample_frames as usize) * (joint_count as usize) * 16
            + (string_arena_len as usize);
        let mut sxsk = alloc::vec![0u8; total_sxsk];
        sxsk[0..4].copy_from_slice(b"SXSK");
        sxsk[4] = 1;
        sxsk[5] = 0x01;
        sxsk[6..8].copy_from_slice(&joint_count.to_le_bytes());
        sxsk[8..12].copy_from_slice(&skinned_vertex_count.to_le_bytes());
        sxsk[12..14].copy_from_slice(&clip_count.to_le_bytes());
        sxsk[14..16].copy_from_slice(&sample_frames.to_le_bytes());
        sxsk[16..20].copy_from_slice(&clip_duration_ms.to_le_bytes());
        sxsk[20..22].copy_from_slice(&sample_rate_hz.to_le_bytes());
        sxsk[24..28].copy_from_slice(&string_arena_len.to_le_bytes());

        let sxsk_preview = preview_sxp_bytes(&sxsk).join("\n");
        assert!(sxsk_preview.contains("SXSK v1"));
        assert!(sxsk_preview.contains("joints: 4 (88B)"));
        assert!(sxsk_preview.contains("skinned vertices: 12 (8B)"));
        assert!(sxsk_preview.contains("clips: 2"));
        assert!(sxsk_preview.contains("sample_frames: 10"));
        assert!(sxsk_preview.contains("duration: 500 ms @ 20 Hz"));
        assert!(sxsk_preview.contains(&format!("total: {} B", total_sxsk)));

        // Truncated SXSK must report truncated/invalid rather than falling back to UTF-8.
        let trunc_sxsk = preview_sxp_bytes(&sxsk[..32]).join("\n");
        assert!(trunc_sxsk.contains("truncated/invalid"));

        // SXGS: 100 16B Gaussian splats (1600B payload, 1648B total).
        let splat_count = 100u32;
        let total_sxgs = 48 + (splat_count as usize) * 16;
        let mut sxgs = alloc::vec![0u8; total_sxgs];
        sxgs[0..4].copy_from_slice(b"SXGS");
        sxgs[4] = 1;
        sxgs[5] = 0x02;
        sxgs[8..12].copy_from_slice(&splat_count.to_le_bytes());
        sxgs[12..16].copy_from_slice(&(-4.5f32).to_le_bytes());
        sxgs[16..20].copy_from_slice(&(-1.0f32).to_le_bytes());
        sxgs[20..24].copy_from_slice(&(-3.25f32).to_le_bytes());
        sxgs[24..28].copy_from_slice(&(4.5f32).to_le_bytes());
        sxgs[28..32].copy_from_slice(&(6.0f32).to_le_bytes());
        sxgs[32..36].copy_from_slice(&(3.25f32).to_le_bytes());
        sxgs[36..40].copy_from_slice(&(-8.5f32).to_le_bytes());
        sxgs[40..44].copy_from_slice(&(1.25f32).to_le_bytes());

        let sxgs_preview = preview_sxp_bytes(&sxgs).join("\n");
        assert!(sxgs_preview.contains("SXGS v1 · 16B Gaussian splats"));
        assert!(sxgs_preview.contains("splats (16B): 100"));
        assert!(sxgs_preview.contains("15.5x smaller than 24800 B .ply"));
        assert!(sxgs_preview.contains("aabb: [-4.50,-1.00,-3.25]..[4.50,6.00,3.25]"));
        assert!(sxgs_preview.contains("log_scale: -8.500..1.250"));
        assert!(sxgs_preview.contains(&format!("total: {} B", total_sxgs)));

        // Truncated SXGS must report truncated/invalid rather than falling back to UTF-8.
        let trunc_sxgs = preview_sxp_bytes(&sxgs[..48]).join("\n");
        assert!(trunc_sxgs.contains("truncated/invalid"));
    }
}
