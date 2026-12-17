// SPDX-License-Identifier: GPL-3.0-only
//! Built-in `about:gpu` diagnostics report builder for Kaleidoscope (`#![no_std]` + `alloc`).
//!
//! Renders an interactive HTML diagnostics report covering:
//! - WebGL2 / WebGPU SPIR-V 1.3 compiler status (`SPIRV_MAGIC = 0x07230203`)
//! - O(1) [`NvkPipelineCache`] compiled shader stages & cache hit counters
//! - Live NVIDIA RTX / Mesa 25.0.3 NVK hardware telemetry (or clean CPU software fallback)
//! - [`Canvas3dStats`] (`spirv_compiled_shaders`, `spirv_cache_hits`, draw/swap counters)

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::canvas_gl_bridge::{Canvas3dContext, Canvas3dError, Canvas3dStats};
use crate::nvk_bridge::{GpuBackendKind, GpuDeviceInfo};
use crate::spirv::SPIRV_MAGIC;

/// Minimal GLSL 450 vertex shader used by the interactive `about:gpu?probe=1` self-test.
const PROBE_GLSL_VS: &str = r#"#version 450
layout(location = 0) in vec2 a_pos;
void main() {
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
"#;

/// Minimal GLSL 450 fragment shader used by the interactive `about:gpu?probe=1` self-test.
const PROBE_GLSL_FS: &str = r#"#version 450
layout(location = 0) out vec4 o_color;
void main() {
    o_color = vec4(0.25, 0.75, 1.0, 1.0);
}
"#;

/// Minimal WGSL graphics shader used by the interactive `about:gpu?probe=1` self-test.
const PROBE_WGSL_GRAPHICS: &str = r#"
@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(vid), 0.0, 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(0.1, 0.8, 0.4, 1.0);
}
"#;

/// Minimal WGSL compute shader used by the interactive `about:gpu?probe=1` self-test.
const PROBE_WGSL_COMPUTE: &str = r#"
@compute @workgroup_size(1, 1, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let _x = gid.x;
}
"#;

/// Decoded PCI/BOOT0 hardware identity returned by `sexgpu-nv` (`NVK_IDENTITY_OP`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvkHardwareIdentity {
    pub vendor_id: u16,
    pub device_id: u16,
    pub bus: u8,
    pub devfn: u8,
    pub chipset: u16,
}

impl NvkHardwareIdentity {
    /// Decodes a tagged identity word produced by `sex_pdx::nvidia_gpu::nvk_identity_word`.
    ///
    /// Bit layout:
    /// - `[63:57]`: tag `0x4e` (`'N'`)
    /// - `[56:48]`: 9-bit chipset id (e.g. `0x174` for GA104)
    /// - `[47:40]`: PCI bus
    /// - `[39:32]`: PCI devfn
    /// - `[31:16]`: PCI vendor id (`0x10de` = NVIDIA)
    /// - `[15:0]`:  PCI device/product id
    pub fn decode_nvk_identity_word(word: u64) -> Option<Self> {
        if word == 0 || word == u64::MAX || (word >> 57) != 0x4e {
            return None;
        }
        let chipset = ((word >> 48) & 0x1ff) as u16;
        let bus = ((word >> 40) & 0xff) as u8;
        let devfn = ((word >> 32) & 0xff) as u8;
        let vendor_id = ((word >> 16) & 0xffff) as u16;
        let device_id = (word & 0xffff) as u16;
        if vendor_id == 0 || device_id == 0 {
            return None;
        }
        Some(Self {
            vendor_id,
            device_id,
            bus,
            devfn,
            chipset,
        })
    }

    /// Human-readable GPU product label for known NVIDIA PCI IDs and chipsets.
    pub fn friendly_name(&self) -> &'static str {
        if self.vendor_id == 0x10de {
            match self.device_id {
                0x2484 | 0x2488 => "NVIDIA GeForce RTX 3070 (GA104 / SM86)",
                0x249d | 0x24dd => "NVIDIA GeForce RTX 3070 Laptop GPU (GA104 / SM86)",
                0x2482 => "NVIDIA GeForce RTX 3070 Ti (GA104 / SM86)",
                0x249c => "NVIDIA GeForce RTX 3080 Laptop GPU (GA104 / SM86)",
                _ if self.chipset == 0x174 => "NVIDIA Ampere GA104 (SM86)",
                _ => "NVIDIA Hardware GPU (Mesa NVK)",
            }
        } else {
            "PCI Hardware GPU"
        }
    }

    /// Formats PCI BDF (`bus:dev.fn`) for diagnostics display.
    pub fn pci_bdf(&self) -> String {
        format!("{:02x}:{:02x}.{}", self.bus, self.devfn >> 3, self.devfn & 0x7)
    }
}

/// Live or fallback GPU hardware telemetry snapshot displayed on `about:gpu`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuHardwareTelemetry {
    pub hardware_available: bool,
    pub driver_name: String,
    pub device_name: String,
    pub identity: Option<NvkHardwareIdentity>,
    pub service_epoch: Option<u64>,
    pub nvk_v3_version: u64,
    pub nvk_v3_engines_mask: u64,
    pub status_note: String,
}

impl GpuHardwareTelemetry {
    /// Clean software fallback telemetry used on hosts or when no hardware GPU is offered.
    pub fn software_fallback(reason: &str) -> Self {
        Self {
            hardware_available: false,
            driver_name: String::from("Software CPU Rasterizer (Fallback)"),
            device_name: String::from("CPU Software Rasterizer (no hardware GPU offered)"),
            identity: None,
            service_epoch: None,
            nvk_v3_version: 3,
            nvk_v3_engines_mask: 0,
            status_note: String::from(reason),
        }
    }

    /// Live hardware telemetry snapshot populated from SexOS PD53 (`sexgpu-nv`) / NVK v3.
    pub fn mesa_nvk_live(
        identity: NvkHardwareIdentity,
        service_epoch: Option<u64>,
        nvk_v3_version: u64,
        nvk_v3_engines_mask: u64,
    ) -> Self {
        Self {
            hardware_available: true,
            driver_name: String::from("Mesa 25.0.3 NVK (SexOS PD53)"),
            device_name: String::from(identity.friendly_name()),
            identity: Some(identity),
            service_epoch,
            nvk_v3_version,
            nvk_v3_engines_mask,
            status_note: String::from("Live NVIDIA hardware telemetry via sexgpu-nv (PD53)"),
        }
    }

    /// Converts live hardware telemetry into [`GpuDeviceInfo`] for [`Canvas3dContext::enable_mesa_nvk`].
    pub fn to_device_info(&self) -> Option<GpuDeviceInfo> {
        if !self.hardware_available {
            return None;
        }
        Some(GpuDeviceInfo {
            driver_name: self.driver_name.clone(),
            device_name: self.device_name.clone(),
            spirv_version: (1, 3),
        })
    }
}

/// Complete snapshot rendered by [`render_about_gpu_html`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AboutGpuReport {
    pub telemetry: GpuHardwareTelemetry,
    pub backend_kind: GpuBackendKind,
    pub device_info: Option<GpuDeviceInfo>,
    pub spirv_magic: u32,
    pub spirv_version: (u8, u8),
    pub cache_graphics_entries: usize,
    pub cache_compute_entries: usize,
    pub cache_compiled_shaders: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub gpu_dispatches: u64,
    pub cpu_fallbacks: u64,
    pub stats: Canvas3dStats,
    pub action_banner: Option<String>,
}

impl AboutGpuReport {
    /// Captures a snapshot from an active [`Canvas3dContext`] and [`GpuHardwareTelemetry`].
    pub fn from_context(
        ctx: &Canvas3dContext,
        telemetry: GpuHardwareTelemetry,
        action_banner: Option<String>,
    ) -> Self {
        let backend = ctx.gpu_backend();
        let cache = backend.cache();
        let spirv_version = backend
            .device_info()
            .map(|d| d.spirv_version)
            .unwrap_or((1, 3));
        Self {
            telemetry,
            backend_kind: backend.kind(),
            device_info: backend.device_info().cloned(),
            spirv_magic: SPIRV_MAGIC,
            spirv_version,
            cache_graphics_entries: cache.graphics_len(),
            cache_compute_entries: cache.compute_len(),
            cache_compiled_shaders: cache.compiled_shaders(),
            cache_hits: cache.cache_hits(),
            cache_misses: cache.cache_misses(),
            gpu_dispatches: backend.gpu_dispatches(),
            cpu_fallbacks: backend.cpu_fallbacks(),
            stats: *ctx.stats(),
            action_banner,
        }
    }
}

/// Runs a live SPIR-V 1.3 compilation & O(1) `NvkPipelineCache` hit verification probe
/// against `ctx`, updating `Canvas3dStats` (`spirv_compiled_shaders`, `spirv_cache_hits`).
pub fn run_spirv_selftest_probe(ctx: &mut Canvas3dContext) -> Result<String, Canvas3dError> {
    let glsl_pair = ctx.cache_glsl_shader_pair(PROBE_GLSL_VS, PROBE_GLSL_FS)?;
    let _glsl_hit = ctx.cache_glsl_shader_pair(PROBE_GLSL_VS, PROBE_GLSL_FS)?;
    let wgsl_pair = ctx.cache_wgsl_shader_pair(
        PROBE_WGSL_GRAPHICS,
        "vs_main",
        PROBE_WGSL_GRAPHICS,
        "fs_main",
    )?;
    let _wgsl_hit = ctx.cache_wgsl_shader_pair(
        PROBE_WGSL_GRAPHICS,
        "vs_main",
        PROBE_WGSL_GRAPHICS,
        "fs_main",
    )?;
    let wgsl_cs = ctx.cache_wgsl_compute_shader(PROBE_WGSL_COMPUTE, "cs_main")?;
    let _wgsl_cs_hit = ctx.cache_wgsl_compute_shader(PROBE_WGSL_COMPUTE, "cs_main")?;

    if !glsl_pair.is_valid_spirv() || !wgsl_pair.is_valid_spirv() || !wgsl_cs.is_valid_spirv() {
        return Err(Canvas3dError::SpirvCompilationFailed);
    }

    let stats = ctx.stats();
    Ok(format!(
        "SPIR-V 1.3 probe passed (magic {:#010x}): GLSL VS {}w / FS {}w, WGSL VS {}w / FS {}w / CS {}w | compiled stages: {}, O(1) cache hits: {}",
        SPIRV_MAGIC,
        glsl_pair.vs_spirv.len(),
        glsl_pair.fs_spirv.len(),
        wgsl_pair.vs_spirv.len(),
        wgsl_pair.fs_spirv.len(),
        wgsl_cs.cs_spirv.len(),
        stats.spirv_compiled_shaders,
        stats.spirv_cache_hits,
    ))
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

fn format_engine_mask(mask: u64) -> String {
    if mask == 0 {
        return String::from("None (software fallback)");
    }
    let mut parts: Vec<&'static str> = Vec::new();
    if mask & 1 != 0 {
        parts.push("Copy");
    }
    if mask & 2 != 0 {
        parts.push("2D");
    }
    if mask & 4 != 0 {
        parts.push("3D");
    }
    if mask & 8 != 0 {
        parts.push("M2MF");
    }
    if mask & 16 != 0 {
        parts.push("Compute");
    }
    if mask & 32 != 0 {
        parts.push("Bind");
    }
    if parts.is_empty() {
        format!("0x{:x}", mask)
    } else {
        format!("{} (0x{:x})", parts.join(", "), mask)
    }
}

/// Renders the `about:gpu` interactive HTML diagnostics page for Kaleidoscope.
pub fn render_about_gpu_html(report: &AboutGpuReport) -> String {
    let (backend_label, badge_bg) = match report.backend_kind {
        GpuBackendKind::MesaNvk => ("Mesa 25.0.3 NVK Hardware", "#137333"),
        GpuBackendKind::SoftwareCpu => ("Software CPU Fallback", "#b06000"),
    };

    let driver_name = report
        .device_info
        .as_ref()
        .map(|d| d.driver_name.as_str())
        .unwrap_or(report.telemetry.driver_name.as_str());
    let device_name = report
        .device_info
        .as_ref()
        .map(|d| d.device_name.as_str())
        .unwrap_or(report.telemetry.device_name.as_str());

    let pci_identity = match report.telemetry.identity {
        Some(id) => format!(
            "{:04x}:{:04x} (BDF {}, chipset {:#05x})",
            id.vendor_id,
            id.device_id,
            id.pci_bdf(),
            id.chipset
        ),
        None => String::from("Unavailable (software fallback)"),
    };

    let epoch_str = match report.telemetry.service_epoch {
        Some(ep) => format!("{}", ep),
        None => String::from("N/A"),
    };

    let engines_str = format_engine_mask(report.telemetry.nvk_v3_engines_mask);
    let total_lookups = report.cache_hits.saturating_add(report.cache_misses);
    let hit_rate_pct = if total_lookups == 0 {
        0
    } else {
        (report.cache_hits.saturating_mul(100)) / total_lookups
    };

    let banner_html = match &report.action_banner {
        Some(msg) => format!("<p class=\"banner\">{}</p>", esc(msg)),
        None => String::new(),
    };

    format!(
        "<!doctype html>\
<html><head><title>about:gpu — Kaleidoscope GPU &amp; SPIR-V Diagnostics</title>\
<style>\
body {{ font-family: Geist, sans-serif; margin: 0; color: #1f1f1f; background: #fafafa }}\
header {{ background: #0d1420; color: #ffffff; padding: 14px 20px }}\
header h1 {{ margin: 0; font-size: 21px }}\
header p {{ margin: 4px 0 0; color: #9fb3c8; font-size: 13px }}\
main {{ padding: 12px 20px 24px; max-width: 860px }}\
.badge {{ display: inline-block; padding: 3px 9px; border-radius: 12px; font-size: 12px; font-weight: bold; color: #fff; background: {badge_bg} }}\
.actions {{ margin: 12px 0; display: flex; gap: 10px; flex-wrap: wrap }}\
.actions a {{ background: #e8f0fe; color: #0b57d0; text-decoration: none; padding: 6px 11px; border-radius: 6px; font-size: 13px; font-weight: bold }}\
.banner {{ background: #e6f4ea; border-left: 4px solid #137333; padding: 8px 12px; border-radius: 4px; font-size: 13px }}\
.cards {{ display: flex; gap: 10px; flex-wrap: wrap; margin: 10px 0 14px }}\
.card {{ flex: 1; min-width: 170px; background: #fff; border: 1px solid #dadce0; border-radius: 8px; padding: 10px 12px }}\
.card h3 {{ margin: 0 0 4px; font-size: 13px; color: #5f6368 }}\
.card .val {{ font-size: 18px; font-weight: bold; color: #0b57d0 }}\
table {{ border-collapse: collapse; width: 100%; background: #fff; margin-bottom: 16px }}\
th {{ background: #e8f0fe; text-align: left; font-size: 13px }}\
td, th {{ padding: 6px 10px; border-bottom: 1px solid #e0e0e0; font-size: 13px }}\
code {{ color: #b3261e }}\
</style></head><body>\
<header>\
  <h1>about:gpu — Kaleidoscope 3D &amp; NVK Diagnostics</h1>\
  <p>WebGL2 / WebGPU SPIR-V {spv_maj}.{spv_min} Pipeline &middot; SexOS Mesa NVK Hardware Telemetry &nbsp;<span class=\"badge\">{backend_label}</span></p>\
</header>\
<main>\
  <div class=\"actions\">\
    <a href=\"about:gpu?probe=1\">Run SPIR-V 1.3 Shader Probe</a>\
    <a href=\"about:gpu?clear=1\">Clear Pipeline Cache</a>\
    <a href=\"about:gpu\">Refresh Telemetry</a>\
    <a href=\"about:chess3d\">Launch 3D Chess</a>\
    <a href=\"about:welcome\">Welcome</a>\
  </div>\
  {banner_html}\
  <div class=\"cards\">\
    <div class=\"card\"><h3>SPIR-V Compiler</h3><div class=\"val\">SPIR-V {spv_maj}.{spv_min}</div><div>Magic <code>{spv_magic:#010x}</code></div></div>\
    <div class=\"card\"><h3>Compiled Shaders</h3><div class=\"val\">{compiled}</div><div><code>spirv_compiled_shaders</code></div></div>\
    <div class=\"card\"><h3>O(1) Cache Hits</h3><div class=\"val\">{hits}</div><div><code>spirv_cache_hits</code> ({hit_rate}%)</div></div>\
    <div class=\"card\"><h3>Hardware GPU</h3><div class=\"val\">{hw_status}</div><div>{driver_short}</div></div>\
  </div>\
  <h2>Hardware Telemetry (NVIDIA RTX / Mesa NVK v{nvk_ver})</h2>\
  <table>\
    <tr><th>Property</th><th>Value</th></tr>\
    <tr><td>Execution Backend</td><td><strong>{backend_label}</strong></td></tr>\
    <tr><td>Driver</td><td>{driver_name}</td></tr>\
    <tr><td>Device</td><td>{device_name}</td></tr>\
    <tr><td>PCI / Chipset Identity</td><td><code>{pci_identity}</code></td></tr>\
    <tr><td>PD53 Service Epoch</td><td><code>{epoch_str}</code></td></tr>\
    <tr><td>NVK v{nvk_ver} Engines</td><td>{engines_str}</td></tr>\
    <tr><td>Status</td><td>{status_note}</td></tr>\
  </table>\
  <h2>SPIR-V {spv_maj}.{spv_min} Compiler &amp; NvkPipelineCache</h2>\
  <table>\
    <tr><th>Metric</th><th>Value</th></tr>\
    <tr><td>SPIR-V Magic Header</td><td><code>{spv_magic:#010x}</code> (<code>sex_gl::spirv::SPIRV_MAGIC</code>)</td></tr>\
    <tr><td>Target Specification</td><td>SPIR-V {spv_maj}.{spv_min} via <code>naga</code> (GLSL ES 300+ / GLSL 450 &amp; WGSL)</td></tr>\
    <tr><td>Cached Graphics Shader Pairs</td><td>{gfx_entries}</td></tr>\
    <tr><td>Cached Compute Shaders</td><td>{cs_entries}</td></tr>\
    <tr><td>Compiled Shader Stages</td><td>{cache_compiled}</td></tr>\
    <tr><td>O(1) Cache Hits / Misses</td><td>{cache_hits} hits / {cache_misses} misses ({hit_rate}% hit rate)</td></tr>\
    <tr><td>GPU Dispatches / CPU Fallbacks</td><td>{gpu_dispatches} GPU / {cpu_fallbacks} CPU fallback</td></tr>\
  </table>\
  <h2>Canvas3dStats Telemetry</h2>\
  <table>\
    <tr><th>Counter</th><th>Value</th></tr>\
    <tr><td><code>spirv_compiled_shaders</code></td><td>{compiled}</td></tr>\
    <tr><td><code>spirv_cache_hits</code></td><td>{hits}</td></tr>\
    <tr><td><code>frame_index</code></td><td>{frame_index}</td></tr>\
    <tr><td><code>draw_calls</code> / <code>total_draw_calls</code></td><td>{draw_calls} / {total_draw_calls}</td></tr>\
    <tr><td><code>triangles</code> / <code>total_triangles</code></td><td>{triangles} / {total_triangles}</td></tr>\
    <tr><td><code>swaps</code> / <code>skipped_swaps</code></td><td>{swaps} / {skipped_swaps}</td></tr>\
    <tr><td><code>context_losses</code> / <code>context_restores</code></td><td>{losses} / {restores}</td></tr>\
  </table>\
</main></body></html>",
        badge_bg = badge_bg,
        spv_maj = report.spirv_version.0,
        spv_min = report.spirv_version.1,
        backend_label = backend_label,
        banner_html = banner_html,
        spv_magic = report.spirv_magic,
        compiled = report.stats.spirv_compiled_shaders,
        hits = report.stats.spirv_cache_hits,
        hit_rate = hit_rate_pct,
        hw_status = if report.telemetry.hardware_available { "Online" } else { "Fallback" },
        driver_short = esc(driver_name),
        nvk_ver = report.telemetry.nvk_v3_version,
        driver_name = esc(driver_name),
        device_name = esc(device_name),
        pci_identity = esc(&pci_identity),
        epoch_str = esc(&epoch_str),
        engines_str = esc(&engines_str),
        status_note = esc(&report.telemetry.status_note),
        gfx_entries = report.cache_graphics_entries,
        cs_entries = report.cache_compute_entries,
        cache_compiled = report.cache_compiled_shaders,
        cache_hits = report.cache_hits,
        cache_misses = report.cache_misses,
        gpu_dispatches = report.gpu_dispatches,
        cpu_fallbacks = report.cpu_fallbacks,
        frame_index = report.stats.frame_index,
        draw_calls = report.stats.draw_calls,
        total_draw_calls = report.stats.total_draw_calls,
        triangles = report.stats.triangles,
        total_triangles = report.stats.total_triangles,
        swaps = report.stats.swaps,
        skipped_swaps = report.stats.skipped_swaps,
        losses = report.stats.context_losses,
        restores = report.stats.context_restores,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canvas_gl_bridge::{Canvas3dAttributes, CanvasContextKind};

    fn make_identity_word(vendor: u16, product: u16, bus: u8, devfn: u8, chipset: u16) -> u64 {
        (0x4eu64 << 57)
            | (u64::from(chipset) << 48)
            | (u64::from(bus) << 40)
            | (u64::from(devfn) << 32)
            | (u64::from(vendor) << 16)
            | u64::from(product)
    }

    #[test]
    fn about_gpu_html_reports_spirv13_and_software_fallback() {
        let mut ctx = Canvas3dContext::new(
            CanvasContextKind::WebGl2,
            16,
            16,
            1.0,
            Canvas3dAttributes::default(),
        )
        .expect("Canvas3dContext::new");

        let banner = run_spirv_selftest_probe(&mut ctx).expect("SPIR-V 1.3 probe should pass");
        assert!(banner.contains("0x07230203"));
        assert_eq!(ctx.stats().spirv_compiled_shaders, 5);
        assert_eq!(ctx.stats().spirv_cache_hits, 3);

        let telemetry = GpuHardwareTelemetry::software_fallback("Host test environment (no PD53)");
        let report = AboutGpuReport::from_context(&ctx, telemetry, Some(banner));
        let html = render_about_gpu_html(&report);

        assert!(html.contains("about:gpu"));
        assert!(html.contains("SPIR-V 1.3"));
        assert!(html.contains("0x07230203"));
        assert!(html.contains("NvkPipelineCache"));
        assert!(html.contains("Software CPU Fallback"));
        assert!(html.contains("spirv_compiled_shaders"));
        assert!(html.contains("spirv_cache_hits"));
        assert!(html.contains("about:gpu?probe=1"));
        assert!(html.contains("about:gpu?clear=1"));
        assert!(html.contains("5 hits / 3 misses") || html.contains("3 hits / 3 misses"));
        assert!(html.contains("3 hits / 3 misses"));
    }

    #[test]
    fn about_gpu_html_reports_live_rtx3070_nvk_hardware_telemetry() {
        let word = make_identity_word(0x10de, 0x249d, 1, 0, 0x174);
        let id = NvkHardwareIdentity::decode_nvk_identity_word(word)
            .expect("valid NVIDIA RTX 3070 identity word");
        assert_eq!(id.vendor_id, 0x10de);
        assert_eq!(id.device_id, 0x249d);
        assert_eq!(id.chipset, 0x174);
        assert_eq!(id.pci_bdf(), "01:00.0");

        let telemetry = GpuHardwareTelemetry::mesa_nvk_live(id, Some(42), 3, 63);
        let mut ctx = Canvas3dContext::new(
            CanvasContextKind::WebGpu,
            32,
            32,
            1.0,
            Canvas3dAttributes::default(),
        )
        .expect("Canvas3dContext::new");
        ctx.enable_mesa_nvk(telemetry.to_device_info().expect("device info"));

        let report = AboutGpuReport::from_context(
            &ctx,
            telemetry,
            Some(String::from("Escaped <script> & \"quote\"")),
        );
        let html = render_about_gpu_html(&report);

        assert!(html.contains("Mesa 25.0.3 NVK Hardware"));
        assert!(html.contains("NVIDIA GeForce RTX 3070 Laptop GPU (GA104 / SM86)"));
        assert!(html.contains("10de:249d"));
        assert!(html.contains("0x174"));
        assert!(html.contains("NVK v3"));
        assert!(html.contains("Copy, 2D, 3D, M2MF, Compute, Bind"));
        assert!(html.contains("&lt;script&gt; &amp; &quot;quote&quot;"));
        assert!(!html.contains("<script>"));
    }

    #[test]
    fn identity_decoder_rejects_untagged_and_zero_words() {
        assert_eq!(NvkHardwareIdentity::decode_nvk_identity_word(0), None);
        assert_eq!(NvkHardwareIdentity::decode_nvk_identity_word(u64::MAX), None);
        assert_eq!(
            NvkHardwareIdentity::decode_nvk_identity_word(0x0000_0174_0100_10de),
            None
        );
    }
}
