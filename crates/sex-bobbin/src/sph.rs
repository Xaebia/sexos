// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! NVIDIA Ampere (`0xC797`, `AMPERE_B`) Shader Program Header (`SPH` v4) builder.
//!
//! Layout and bit positions follow:
//! - NVIDIA `open-gpu-doc` commit `9fdf5c4062007929d9f4e6cbad9c9771fe61b880`
//!   (`classes/3d/clc797sph.h`, MIT License), committed unchanged in
//!   `crates/sex-satin/nvidia-classes/clc797sph.h`.
//! - Mesa 25.0.3 NVK / NAK (`src/nouveau/compiler/nak/sph.rs` &
//!   `src/nouveau/vulkan/nvk_shader.{h,c}`, MIT License), where Turing+ graphics
//!   shaders prepend `TU102_SHADER_HEADER_SIZE` (`0x80` bytes = 32 `u32` words:
//!   `0x50`-byte Fermi..Ampere SPH core followed by `0x30` bytes of V4 VMAP /
//!   alignment padding so SASS instructions begin 128-byte aligned).

/// Core Fermi..Ampere SPH size in bytes (`GF100_SHADER_HEADER_SIZE = 20 * 4`).
pub const SPH_CORE_BYTES: usize = 0x50;

/// Vulkan / SPIR-V shader stage supported by Bobbin's RDNA 3.5 backend and `0xC797` SPH reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderStage {
    Compute,
    Vertex,
    Fragment,
}
/// Full Turing/Ampere SPH v4 size in bytes (`TU102_SHADER_HEADER_SIZE = 32 * 4`).
pub const SPH_BYTES: usize = 0x80;
pub const SPH_WORDS: usize = SPH_BYTES / 4;

/// `NVC797_SPHV4T1_SPH_TYPE_*` values from `clc797sph.h`.
pub const SPH_TYPE_VTG: u32 = 1;
pub const SPH_TYPE_PS: u32 = 2;
/// `NVC797_SPHV4T1_VERSION` for Turing/Ampere.
pub const SPH_VERSION_AMPERE: u32 = 4;

/// `NVC797_SPHV4T*_SHADER_TYPE_*` values from `clc797sph.h`.
pub const SHADER_TYPE_VERTEX: u32 = 1;
pub const SHADER_TYPE_PIXEL: u32 = 5;

/// `NVC797_SPHV4T2_GENERIC_IMAP_*` interpolation modes (`clc797sph.h`).
pub const IMAP_UNUSED: u32 = 0;
pub const IMAP_CONSTANT: u32 = 1;
pub const IMAP_PERSPECTIVE: u32 = 2;
pub const IMAP_SCREEN_LINEAR: u32 = 3;

/// 128-byte (`0x80`) Ampere Shader Program Header (`NVC797_SPHV4T1` / `SPHV4T2`),
/// whose first `0x50` bytes hold the architectural core SPH fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sph(pub [u32; SPH_WORDS]);

impl Default for Sph {
    fn default() -> Self {
        Self([0; SPH_WORDS])
    }
}

impl Sph {
    /// Set bit range `[lo..=hi]` matching NVIDIA `MW(hi:lo)` macros in `clc797sph.h`.
    #[inline]
    pub fn set_bits(&mut self, hi: u32, lo: u32, val: u32) {
        debug_assert!(hi >= lo && (hi - lo) < 32 && (hi as usize) < SPH_WORDS * 32);
        let w = (lo / 32) as usize;
        let bit = lo % 32;
        let width = hi - lo + 1;
        let mask = if width == 32 { u32::MAX } else { (1u32 << width) - 1 };
        let v = val & mask;
        if bit + width <= 32 {
            self.0[w] = (self.0[w] & !(mask << bit)) | (v << bit);
        } else {
            let lo_bits = 32 - bit;
            let lo_mask = (1u32 << lo_bits) - 1;
            self.0[w] = (self.0[w] & !(lo_mask << bit)) | ((v & lo_mask) << bit);
            let hi_mask = mask >> lo_bits;
            self.0[w + 1] = (self.0[w + 1] & !hi_mask) | (v >> lo_bits);
        }
    }

    #[inline]
    pub fn get_bits(&self, hi: u32, lo: u32) -> u32 {
        let w = (lo / 32) as usize;
        let bit = lo % 32;
        let width = hi - lo + 1;
        let mask = if width == 32 { u32::MAX } else { (1u32 << width) - 1 };
        let raw = if bit + width <= 32 {
            self.0[w] >> bit
        } else {
            (self.0[w] >> bit) | (self.0[w + 1] << (32 - bit))
        };
        raw & mask
    }

    fn set_common(&mut self, sph_type: u32, shader_type: u32, local_bytes: u32, does_global_store: bool) {
        let aligned_local = (local_bytes + 15) & !15;
        self.set_bits(4, 0, sph_type);
        self.set_bits(9, 5, SPH_VERSION_AMPERE);
        self.set_bits(13, 10, shader_type);
        self.set_bits(16, 16, u32::from(does_global_store));
        self.set_bits(20, 17, 1); // SASS_VERSION = 1 (Volta+)
        self.set_bits(55, 32, aligned_local & 0x00ff_ffff);
    }

    /// Construct a `NVC797_SPHV4T1` header for a Vertex shader (`0x50` core + `0x30` V4 extension).
    pub fn vertex(
        local_bytes: u32,
        input_locations: u32,
        output_locations: u32,
        uses_vertex_id: bool,
        uses_instance_id: bool,
        writes_position: bool,
        does_global_store: bool,
    ) -> Self {
        let mut s = Self::default();
        s.set_common(SPH_TYPE_VTG, SHADER_TYPE_VERTEX, local_bytes, does_global_store);
        s.set_bits(350, 350, u32::from(uses_instance_id));
        s.set_bits(351, 351, u32::from(uses_vertex_id));
        for loc in 0..input_locations.min(32) {
            let b = 192 + loc * 4;
            s.set_bits(b + 3, b, 0xf);
        }
        if writes_position {
            s.set_bits(431, 428, 0xf); // OMAP_POSITION_{X,Y,Z,W}
        }
        for loc in 0..output_locations.min(32) {
            let b = 432 + loc * 4;
            s.set_bits(b + 3, b, 0xf);
        }
        s
    }

    /// Construct a `NVC797_SPHV4T2` header for a Fragment/Pixel shader (`0x50` core + `0x30` V4 extension).
    pub fn fragment(
        local_bytes: u32,
        input_locations: u32,
        output_locations: u32,
        uses_frag_coord: bool,
        writes_depth: bool,
        kills_pixels: bool,
        does_global_store: bool,
    ) -> Self {
        let mut s = Self::default();
        s.set_common(SPH_TYPE_PS, SHADER_TYPE_PIXEL, local_bytes, does_global_store);
        s.set_bits(14, 14, 1); // MRT_ENABLE (explicit outputs per Vulkan/NAK)
        s.set_bits(15, 15, u32::from(kills_pixels));
        if uses_frag_coord {
            s.set_bits(191, 188, 0xf); // IMAP_POSITION_{X,Y,Z,W}
        }
        for loc in 0..input_locations.min(32) {
            let b = 192 + loc * 8;
            // All 4 components perspective-interpolated (`0b10_10_10_10 = 0xaa`).
            s.set_bits(b + 7, b, 0xaa);
        }
        for rt in 0..output_locations.min(8) {
            let b = 576 + rt * 4;
            s.set_bits(b + 3, b, 0xf);
        }
        s.set_bits(609, 609, u32::from(writes_depth));
        s
    }

    pub fn words(&self) -> &[u32; SPH_WORDS] {
        &self.0
    }

    /// Serialize the `0x50`-byte Fermi..Ampere SPH core header (`words[0..20]`).
    pub fn core_bytes(&self) -> [u8; SPH_CORE_BYTES] {
        let mut out = [0u8; SPH_CORE_BYTES];
        for (i, w) in self.0[..20].iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Serialize the full 128-byte (`0x80`) Turing/Ampere SPH v4 (`words[0..32]`).
    pub fn to_bytes(&self) -> [u8; SPH_BYTES] {
        let mut out = [0u8; SPH_BYTES];
        for (i, w) in self.0.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}
