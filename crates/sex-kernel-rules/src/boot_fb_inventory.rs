// SPDX-License-Identifier: GPL-3.0-only
//! Immutable physical descriptions of Limine framebuffers, captured before admission.
//!
//! Pure rules: the kernel captures Limine's framebuffer list once at boot
//! (`kernel/src/boot_display.rs`) and answers the GPU driver's console and
//! disjointness queries from it. `N` is the most framebuffers kept
//! (`sex_pdx::nvidia_gpu::MAX_BOOT_FRAMEBUFFERS` in the kernel).

#[derive(Clone, Copy, Default)]
struct Frame { base: u64, pitch: u64, height: u64 }

pub struct Inventory<const N: usize> { rows: [Frame; N], count: usize }

impl<const N: usize> Inventory<N> {
    pub fn capture(
        hhdm: u64, frames: impl ExactSizeIterator<Item = (u64, u64, u64)>,
        mut framebuffer_memory: impl FnMut(u64, u64) -> bool,
    ) -> Option<Self> {
        if hhdm < 0xffff_8000_0000_0000 || hhdm & 0xfff != 0 || frames.len() > N { return None; }
        let mut result = Self { rows: [Frame::default(); N], count: 0 };
        for (virtual_base, pitch, height) in frames {
            let base = virtual_base.checked_sub(hhdm)?;
            let bytes = pitch.checked_mul(height)?;
            let end = base.checked_add(bytes)?;
            if base == 0 || bytes == 0 || virtual_base.checked_add(bytes - 1).is_none()
                || !framebuffer_memory(base, end) { return None; }
            result.rows[result.count] = Frame { base, pitch, height };
            result.count += 1;
        }
        Some(result)
    }

    /// Export only the held GPU's matching console geometry and the number
    /// of boot descriptors checked. No unrelated framebuffer addresses escape.
    pub fn console(&self, bar1: u64, inst: u64) -> Option<[u64; 4]> {
        if bar1 == 0 || inst == 0 { return None; }
        // Where a GPU boot console can live, as NVIDIA's own driver decides it:
        // "if it was set up by the EFI GOP driver, it will point into BAR1 (FB);
        // if it was set up by the VBIOS, it will point to BAR2 + 16MB"
        // (open-gpu-kernel-modules 535.113.01,
        // src/nvidia/arch/nvalloc/unix/src/osapi.c rm_get_uefi_console_status:
        // bars[NV_GPU_BAR_INDEX_IMEM].cpu_address + 0x1000000). `inst` is that
        // IMEM aperture (BAR3 on the x17 GA104).
        let legacy = inst.checked_add(16 << 20)?;
        let mut found = Frame::default();
        for f in &self.rows[..self.count] {
            if f.base != bar1 && f.base != legacy { continue; }
            if found.base != 0 && found.base != f.base { return None; }
            // Every product was checked during capture.
            if f.pitch * f.height > found.pitch * found.height { found = *f; }
        }
        Some([self.count as u64, found.base, found.pitch, found.height])
    }

    /// Prove disjointness without probing live BAR sizes. A PCI memory BAR's
    /// power-of-two size divides its assigned base. The lowest set bit of the
    /// base thus bounds the aperture length from above.
    pub fn disjoint_from_bars(&self, bars: [u64; 3]) -> Option<bool> {
        for base in bars {
            if base == 0 || base & 0xf != 0 { return None; }
            let max_size = 1u64 << base.trailing_zeros();
            let end = base.checked_add(max_size)?;
            for frame in &self.rows[..self.count] {
                let frame_end = frame.base + frame.pitch * frame.height;
                if frame.base < end && base < frame_end { return Some(false); }
            }
        }
        Some(true)
    }
}
