// SPDX-License-Identifier: GPL-3.0-only
//! Built-in `about:gpu` diagnostics page for Kaleidoscope.
//!
//! Probes live NVIDIA RTX / Mesa 25.0.3 NVK hardware telemetry via
//! `sex_pdx::nvidia_gpu` (PD53 + `nvk_v3`) on SexOS `x86_64`, falling back
//! cleanly to software CPU rasterizer telemetry when no hardware GPU is
//! offered, and renders the interactive SPIR-V 1.3 / `NvkPipelineCache` /
//! `Canvas3dStats` report.

use alloc::format;
use alloc::string::String;

use sex_gl::{
    render_about_gpu_html, run_spirv_selftest_probe, AboutGpuReport, Canvas3dAttributes,
    Canvas3dContext, CanvasContextKind, GpuHardwareTelemetry, NvkHardwareIdentity,
};
use sex_pdx::nvidia_gpu;

/// Tag placed in the upper 16 bits of a valid `NVK_CAPABILITY_OP` reply for selector 0.
const NVK_CAP_EPOCH_TAG: u64 = 0x4b10_0000_0000_0000;
const NVK_CAP_VALUE_MASK: u64 = 0x0000_ffff_ffff_ffff;

/// Persistent 3D / SPIR-V diagnostics state owned by [`super::Browser`].
pub(super) struct GpuDiagnostics {
    ctx: Canvas3dContext,
}

impl GpuDiagnostics {
    pub(super) fn new() -> Self {
        let ctx = Canvas3dContext::new(
            CanvasContextKind::WebGl2,
            16,
            16,
            1.0,
            Canvas3dAttributes::default(),
        )
        .expect("16x16 diagnostics Canvas3dContext is always valid");
        Self { ctx }
    }

    /// Probes live GPU hardware, processes optional `about:gpu?...` actions,
    /// and renders the interactive `about:gpu` HTML report.
    pub(super) fn render_page(&mut self, url: &str) -> String {
        let telemetry = probe_nvidia_hardware();
        if let Some(info) = telemetry.to_device_info() {
            self.ctx.enable_mesa_nvk(info);
        } else {
            self.ctx.fallback_to_software_gpu();
        }

        let action_banner = if url == "about:gpu?probe=1" {
            match run_spirv_selftest_probe(&mut self.ctx) {
                Ok(summary) => Some(summary),
                Err(err) => Some(format!("SPIR-V 1.3 probe failed: {}", err)),
            }
        } else if url == "about:gpu?clear=1" {
            self.ctx.gpu_backend_mut().cache_mut().clear();
            Some(String::from(
                "Cleared NvkPipelineCache entries (cumulative Canvas3dStats counters retained).",
            ))
        } else {
            None
        };

        let report = AboutGpuReport::from_context(&self.ctx, telemetry, action_banner);
        render_about_gpu_html(&report)
    }
}

/// Probes SexOS's `sexgpu-nv` (PD53) service for live NVIDIA RTX / NVK v3 telemetry.
///
/// On SexOS `x86_64`, queries `NVK_IDENTITY_OP` and `NVK_CAPABILITY_OP` over
/// `SWEEP_SLOT`; if PD53 is absent or the route is not granted to Kaleidoscope,
/// returns clean software CPU fallback telemetry without panicking.
pub(super) fn probe_nvidia_hardware() -> GpuHardwareTelemetry {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        let id_reply = sex_pdx::pdx_call_checked(
            nvidia_gpu::SWEEP_SLOT,
            nvidia_gpu::NVK_IDENTITY_OP,
            1,
            0,
            0,
        );
        if let Ok(word) = id_reply {
            if let Some(identity) = NvkHardwareIdentity::decode_nvk_identity_word(word) {
                let epoch = sex_pdx::pdx_call_checked(
                    nvidia_gpu::SWEEP_SLOT,
                    nvidia_gpu::NVK_CAPABILITY_OP,
                    nvidia_gpu::NVK_CAPABILITY_VERSION,
                    nvidia_gpu::NVK_CAP_SERVICE_EPOCH,
                    0,
                )
                .ok()
                .and_then(|reply| {
                    if (reply & !NVK_CAP_VALUE_MASK) == NVK_CAP_EPOCH_TAG {
                        let val = reply & NVK_CAP_VALUE_MASK;
                        (val != 0).then_some(val)
                    } else {
                        None
                    }
                });
                return GpuHardwareTelemetry::mesa_nvk_live(
                    identity,
                    epoch,
                    nvidia_gpu::v3::VERSION,
                    nvidia_gpu::v3::ENGINES,
                );
            }
        }
        GpuHardwareTelemetry::software_fallback(
            "sexgpu-nv (PD53) not offered to this process; using transparent CPU software rasterizer",
        )
    }

    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        let _ = (
            nvidia_gpu::GPU_PD,
            nvidia_gpu::v3::VERSION,
            nvidia_gpu::v3::ENGINES,
            NVK_CAP_EPOCH_TAG,
            NVK_CAP_VALUE_MASK,
            NvkHardwareIdentity::decode_nvk_identity_word,
        );
        GpuHardwareTelemetry::software_fallback(
            "Host build without SexOS PD53; using transparent CPU software rasterizer",
        )
    }
}

impl super::Browser {
    /// `about:gpu`: interactive SPIR-V 1.3, `NvkPipelineCache`, `Canvas3dStats`,
    /// and live NVIDIA RTX / Mesa NVK hardware telemetry report.
    pub(super) fn gpu_page(&mut self, url: &str) -> String {
        self.gpu_diag.render_page(url)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn about_gpu_page_renders_spirv_and_telemetry() {
        let mut diag = GpuDiagnostics::new();
        let html = diag.render_page("about:gpu?probe=1");
        assert!(html.contains("about:gpu"));
        assert!(html.contains("SPIR-V 1.3"));
        assert!(html.contains("0x07230203"));
        assert!(html.contains("NvkPipelineCache"));
        assert!(html.contains("spirv_compiled_shaders"));
        assert!(html.contains("spirv_cache_hits"));
        assert!(html.contains("Software CPU Fallback"));
    }
}
