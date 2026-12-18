// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Ampere (`GA10x` / `0xC7C0` `AMPERE_COMPUTE_B`) Queue Meta Data (`QMD_V03_00`).
//!
//! A `QMD_V03_00` is a 256-byte (64-dword), 256-byte-aligned descriptor in GPU
//! virtual memory launched via `NVC7C0_SEND_PCAS_A` + `SEND_PCAS2_B`. It
//! describes a single compute grid launch: CTA raster dimensions, threads per
//! CTA, SM86 SASS program address + prefetch hint, shared-memory & register
//! budgets, up to 8 constant buffer bindings (`c[0x0]`..`c[0x7]`), up to 2
//! hardware completion semaphores (`RELEASE0` / `RELEASE1`), and optional
//! hardware `DEPENDENT_QMD0` chaining for multi-kernel graphs.
//!
//! Bit positions are verified against NVIDIA's `clc6c0qmd.h` (`NVC6C0_QMDV03_00_*`)
//! and `alesha-pro/llm.asm` (`ga10x_m2.inc`, `ga10x_m3.inc`, MIT).

use crate::{rd32, wr32, Error};

/// Size and required GPU VA alignment of a `QMD_V03_00` descriptor (256 bytes).
pub const QMD_SIZE: usize = 256;
/// Number of 32-bit dwords in a `QMD_V03_00` descriptor.
pub const QMD_DWORDS: usize = 64;
/// Maximum number of constant buffers per QMD (`c[0]`..`c[7]`).
pub const MAX_CONSTANT_BUFFERS: usize = 8;

/// SM86 (`GA10x` Ampere) SASS version identifier (`QMDV03_00_SASS_VERSION`).
pub const SASS_VERSION_SM86: u8 = 0x86;

/// Default DW4 flags (enables `SM_GLOBAL_CACHING_ENABLE` at bit 6 + defaults).
pub const DW4_DEFAULT_FLAGS: u32 = 0x0000_007f;
/// DW5 bit 29 (`189 - 160`): `INVALIDATE_SHADER_DATA_CACHE`.
pub const DW5_INVALIDATE_SHADER_DATA_CACHE: u32 = 1 << 29;
/// DW11 base flags: `API_VISIBLE_CALL_LIMIT_NO_CHECK (bit 26) | SAMPLER_INDEX_VIA_HEADER_INDEX (bit 30)`.
pub const DW11_BASE_FLAGS: u32 = (1 << 30) | (1 << 26);

/// Default SMEM/L1 carveout code (`9` = 32 KiB SMEM / 96 KiB L1 uniform on SM86).
pub const SMEM_CONFIG_32K: u8 = 9;
/// Default maximum SMEM carveout code (`0x1a` on SM86).
pub const SMEM_CONFIG_MAX_SM86: u8 = 0x1a;

/// `CWD_MEMBAR_TYPE` field in DW11 bits `17:16`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum CwdMembar {
    None = 0,
    L1Sysmembar = 1,
    L1Membar = 3,
}

/// Decoded constant-buffer binding (`c[0..7]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConstantBufferBinding {
    pub gpu_va: u64,
    pub size_bytes: u32,
    pub invalidate: bool,
    pub valid: bool,
}

/// Decoded 64-bit QMD completion semaphore (`RELEASE0` or `RELEASE1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReleaseSemaphore {
    pub gpu_va: u64,
    pub payload: u64,
    pub sysmembar: bool,
    pub enabled: bool,
}

/// 256-byte Ampere `QMD_V03_00` descriptor (`0xC7C0` `AMPERE_COMPUTE_B`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QmdV03_00 {
    dw: [u32; QMD_DWORDS],
}

impl Default for QmdV03_00 {
    fn default() -> Self {
        Self::new_sm86()
    }
}

impl QmdV03_00 {
    /// Construct a baseline SM86 (`GA10x`) `QMD_V03_00` with grid `(1,1,1)`,
    /// block `(1,1,1)`, QMD major version `3`, 1 barrier, 32 KiB SMEM carveout,
    /// `L1_MEMBAR`, and `SM_GLOBAL_CACHING_ENABLE`.
    pub const fn new_sm86() -> Self {
        let mut q = Self { dw: [0u32; QMD_DWORDS] };
        q.dw[4] = DW4_DEFAULT_FLAGS;
        q.dw[5] = DW5_INVALIDATE_SHADER_DATA_CACHE;
        q.dw[11] = DW11_BASE_FLAGS | ((CwdMembar::L1Membar as u32) << 16);
        // Grid (1, 1, 1)
        q.dw[12] = 1;
        q.dw[13] = 1;
        q.dw[14] = 1;
        // SMEM: 1 KiB default, min=9, max=0x1a
        q.dw[17] = 0x400
            | ((SMEM_CONFIG_32K as u32) << 18)
            | ((SMEM_CONFIG_MAX_SM86 as u32) << 25);
        // QMD_MAJOR_VERSION = 3 (bits 7:4), CTA_THREAD_DIMENSION0 = 1 (bits 31:16)
        q.dw[18] = (1 << 16) | (3 << 4);
        // CTA_THREAD_DIMENSION1 = 1 (bits 15:0), CTA_THREAD_DIMENSION2 = 1 (bits 31:16)
        q.dw[19] = (1 << 16) | 1;
        // TARGET_SM_CONFIG_SHARED_MEM_SIZE = 9 (bits 22:17)
        q.dw[20] = (SMEM_CONFIG_32K as u32) << 17;
        // BARRIER_COUNT = 1 (bits 31:27)
        q.dw[23] = 1 << 27;
        // SASS_VERSION = 0x86 (bits 31:24)
        q.dw[51] = (SASS_VERSION_SM86 as u32) << 24;
        q
    }

    /// Access the raw 64 little-endian dwords.
    pub const fn as_dwords(&self) -> &[u32; QMD_DWORDS] { &self.dw }

    /// Read a single dword by index (`0..64`).
    pub const fn dword(&self, idx: usize) -> u32 { self.dw[idx] }

    /// Serialize this QMD into a 256-byte buffer (little-endian).
    pub fn write_into(&self, dst: &mut [u8]) -> Result<(), Error> {
        if dst.len() < QMD_SIZE {
            return Err(Error::BufferTooSmall { need: QMD_SIZE, have: dst.len() });
        }
        for (i, &w) in self.dw.iter().enumerate() {
            wr32(dst, i * 4, w);
        }
        Ok(())
    }

    /// Deserialize a QMD from a 256-byte little-endian buffer.
    pub fn from_bytes(src: &[u8]) -> Result<Self, Error> {
        if src.len() < QMD_SIZE {
            return Err(Error::BufferTooSmall { need: QMD_SIZE, have: src.len() });
        }
        let mut dw = [0u32; QMD_DWORDS];
        for (i, slot) in dw.iter_mut().enumerate() {
            *slot = rd32(src, i * 4).unwrap_or(0);
        }
        Ok(Self { dw })
    }

    /// Set CTA raster (grid) dimensions: `(width, height, depth)`.
    ///
    /// - `CTA_RASTER_WIDTH`:  DW12 bits `31:0`
    /// - `CTA_RASTER_HEIGHT`: DW13 bits `15:0`
    /// - `CTA_RASTER_DEPTH`:  DW14 bits `15:0`
    pub fn set_cta_raster(&mut self, width: u32, height: u16, depth: u16) -> &mut Self {
        self.dw[12] = width;
        self.dw[13] = (self.dw[13] & !0xffff) | (height as u32);
        self.dw[14] = (self.dw[14] & !0xffff) | (depth as u32);
        self
    }

    /// Get CTA raster (grid) dimensions `(width, height, depth)`.
    pub const fn cta_raster(&self) -> (u32, u16, u16) {
        (self.dw[12], (self.dw[13] & 0xffff) as u16, (self.dw[14] & 0xffff) as u16)
    }

    /// Set CTA thread (block) dimensions: `(dim0, dim1, dim2)`.
    ///
    /// - `CTA_THREAD_DIMENSION0`: DW18 bits `31:16`
    /// - `CTA_THREAD_DIMENSION1`: DW19 bits `15:0`
    /// - `CTA_THREAD_DIMENSION2`: DW19 bits `31:16`
    pub fn set_cta_thread_dim(&mut self, x: u16, y: u16, z: u16) -> &mut Self {
        self.dw[18] = (self.dw[18] & 0x0000_ffff) | ((x as u32) << 16);
        self.dw[19] = (y as u32) | ((z as u32) << 16);
        self
    }

    /// Get CTA thread (block) dimensions `(dim0, dim1, dim2)`.
    pub const fn cta_thread_dim(&self) -> (u16, u16, u16) {
        (
            (self.dw[18] >> 16) as u16,
            (self.dw[19] & 0xffff) as u16,
            (self.dw[19] >> 16) as u16,
        )
    }

    /// Set the 64-bit (49-bit) SM86 SASS program entry address and instruction
    /// prefetch size in bytes.
    ///
    /// - `PROGRAM_ADDRESS_LOWER`: DW48 bits `31:0`
    /// - `PROGRAM_ADDRESS_UPPER`: DW49 bits `16:0` (49-bit GPU VA)
    /// - `PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED`: DW8 bits `31:0` (`gpu_va >> 8`)
    /// - `PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED`: DW51 bits `8:0` (`(gpu_va >> 40) & 0x1ff`)
    /// - `PROGRAM_PREFETCH_SIZE`: DW51 bits `17:9` (`(prefetch_bytes >> 8).clamp(1, 0x1ff)`)
    pub fn set_program_address(&mut self, gpu_va: u64, prefetch_bytes: u32) -> Result<&mut Self, Error> {
        if (gpu_va >> 49) != 0 {
            return Err(Error::Gsp("qmd: program address exceeds 49-bit GPU VA"));
        }
        self.dw[48] = gpu_va as u32;
        self.dw[49] = (self.dw[49] & !0x1_ffff) | (((gpu_va >> 32) as u32) & 0x1_ffff);
        self.dw[50] = 0;

        let shifted = gpu_va >> 8;
        self.dw[8] = shifted as u32;
        let upper_shifted = ((shifted >> 32) as u32) & 0x1ff;
        let pf_chunks = (prefetch_bytes >> 8).clamp(1, 0x1ff);
        self.dw[51] = (self.dw[51] & !0x0003_ffff) | upper_shifted | (pf_chunks << 9);
        Ok(self)
    }

    /// Get the 49-bit program entry GPU virtual address.
    pub const fn program_address(&self) -> u64 {
        (((self.dw[49] & 0x1_ffff) as u64) << 32) | (self.dw[48] as u64)
    }

    /// Set `SASS_VERSION` (DW51 bits `31:24`, e.g. `0x86` for SM86).
    pub fn set_sass_version(&mut self, ver: u8) -> &mut Self {
        self.dw[51] = (self.dw[51] & 0x00ff_ffff) | ((ver as u32) << 24);
        self
    }

    /// Get `SASS_VERSION` (DW51 bits `31:24`).
    pub const fn sass_version(&self) -> u8 {
        (self.dw[51] >> 24) as u8
    }

    /// Set dynamic/static shared memory size per CTA in bytes (`SHARED_MEMORY_SIZE`,
    /// DW17 bits `17:0`). Hardware requires at least `0x400` (1 KiB) on Ampere;
    /// values below `0x400` are clamped up to `0x400`.
    pub fn set_shared_memory_size(&mut self, bytes: u32) -> Result<&mut Self, Error> {
        let clamped = bytes.max(0x400);
        if clamped > 0x3_ffff {
            return Err(Error::Gsp("qmd: shared memory size exceeds 18-bit field"));
        }
        self.dw[17] = (self.dw[17] & !0x3_ffff) | clamped;
        Ok(self)
    }

    /// Get `SHARED_MEMORY_SIZE` in bytes (DW17 bits `17:0`).
    pub const fn shared_memory_size(&self) -> u32 {
        self.dw[17] & 0x3_ffff
    }

    /// Set SM shared-memory/L1 carveout codes (`min`, `target`, `max`, each 6 bits).
    pub fn set_smem_config(&mut self, min: u8, target: u8, max: u8) -> &mut Self {
        let min_b = (min as u32) & 0x3f;
        let max_b = (max as u32) & 0x3f;
        let tgt_b = (target as u32) & 0x3f;
        self.dw[17] = (self.dw[17] & !((0x3f << 18) | (0x3f << 25)))
            | (min_b << 18)
            | (max_b << 25);
        self.dw[20] = (self.dw[20] & !(0x3f << 17)) | (tgt_b << 17);
        self
    }

    /// Set per-thread register count (`REGISTER_COUNT_V`, DW20 bits `16:8`, `0..=511`).
    pub fn set_register_count(&mut self, regs: u16) -> Result<&mut Self, Error> {
        if regs > 0x1ff {
            return Err(Error::Gsp("qmd: register count exceeds 9-bit field"));
        }
        self.dw[20] = (self.dw[20] & !(0x1ff << 8)) | ((regs as u32) << 8);
        Ok(self)
    }

    /// Get per-thread register count (`REGISTER_COUNT_V`, DW20 bits `16:8`).
    pub const fn register_count(&self) -> u16 {
        ((self.dw[20] >> 8) & 0x1ff) as u16
    }

    /// Set `BARRIER_COUNT` (DW23 bits `31:27`, `0..=31`).
    pub fn set_barrier_count(&mut self, count: u8) -> Result<&mut Self, Error> {
        if count > 31 {
            return Err(Error::Gsp("qmd: barrier count exceeds 5-bit field"));
        }
        self.dw[23] = (self.dw[23] & !(0x1f << 27)) | ((count as u32) << 27);
        Ok(self)
    }

    /// Get `BARRIER_COUNT` (DW23 bits `31:27`).
    pub const fn barrier_count(&self) -> u8 {
        ((self.dw[23] >> 27) & 0x1f) as u8
    }

    /// Set `CWD_MEMBAR_TYPE` (DW11 bits `17:16`).
    pub fn set_cwd_membar(&mut self, membar: CwdMembar) -> &mut Self {
        self.dw[11] = (self.dw[11] & !(0x3 << 16)) | ((membar as u32) << 16);
        self
    }

    /// Bind constant buffer slot `index` (`0..8`) to `(gpu_va, size_bytes)`.
    ///
    /// - `CONSTANT_BUFFER_ADDR_LOWER(i)`: DW`32 + 2*i` bits `31:0`
    /// - `CONSTANT_BUFFER_ADDR_UPPER(i)`: DW`33 + 2*i` bits `16:0` (49-bit VA)
    /// - `CONSTANT_BUFFER_INVALIDATE(i)`: DW`33 + 2*i` bit `18`
    /// - `CONSTANT_BUFFER_SIZE_SHIFTED4(i)`: DW`33 + 2*i` bits `31:19` (`size_bytes >> 4`)
    /// - `CONSTANT_BUFFER_VALID(i)`: DW20 bit `i`
    pub fn set_constant_buffer(
        &mut self,
        index: usize,
        gpu_va: u64,
        size_bytes: u32,
        invalidate: bool,
    ) -> Result<&mut Self, Error> {
        if index >= MAX_CONSTANT_BUFFERS {
            return Err(Error::Gsp("qmd: constant buffer index out of range (0..8)"));
        }
        if (gpu_va >> 49) != 0 {
            return Err(Error::Gsp("qmd: constant buffer VA exceeds 49 bits"));
        }
        if (size_bytes & 0xf) != 0 || (size_bytes >> 4) > 0x1fff {
            return Err(Error::Gsp("qmd: constant buffer size must be 16-byte aligned and <= 131056 B"));
        }
        let lo_dw = 32 + index * 2;
        let hi_dw = lo_dw + 1;
        let size_s4 = size_bytes >> 4;
        let mut hi = ((gpu_va >> 32) as u32) & 0x1_ffff;
        if invalidate {
            hi |= 1 << 18;
        }
        hi |= size_s4 << 19;
        self.dw[lo_dw] = gpu_va as u32;
        self.dw[hi_dw] = hi;
        self.dw[20] |= 1u32 << index;
        Ok(self)
    }

    /// Clear constant buffer slot `index` (`0..8`) and its valid bit.
    pub fn clear_constant_buffer(&mut self, index: usize) -> Result<&mut Self, Error> {
        if index >= MAX_CONSTANT_BUFFERS {
            return Err(Error::Gsp("qmd: constant buffer index out of range (0..8)"));
        }
        let lo_dw = 32 + index * 2;
        self.dw[lo_dw] = 0;
        self.dw[lo_dw + 1] = 0;
        self.dw[20] &= !(1u32 << index);
        Ok(self)
    }

    /// Read back constant buffer binding `index` (`0..8`).
    pub fn constant_buffer(&self, index: usize) -> Option<ConstantBufferBinding> {
        if index >= MAX_CONSTANT_BUFFERS {
            return None;
        }
        let lo = self.dw[32 + index * 2];
        let hi = self.dw[33 + index * 2];
        let gpu_va = (((hi & 0x1_ffff) as u64) << 32) | (lo as u64);
        let invalidate = (hi & (1 << 18)) != 0;
        let size_bytes = (hi >> 19) << 4;
        let valid = (self.dw[20] & (1u32 << index)) != 0;
        Some(ConstantBufferBinding { gpu_va, size_bytes, invalidate, valid })
    }

    /// Configure `RELEASE0` 64-bit completion semaphore (DW24..DW27).
    ///
    /// `gpu_va` must fit in 40 bits (hardware has an 8-bit `ADDRESS_UPPER` field).
    /// When `sysmembar` is true, sets `RELEASE0_MEMBAR_TYPE = FE_SYSMEMBAR`,
    /// yielding the exact `0xA088_0000` flags verified on GA10x.
    pub fn set_release0(&mut self, gpu_va: u64, payload: u64, sysmembar: bool) -> Result<&mut Self, Error> {
        self.set_release_slot(24, gpu_va, payload, sysmembar)?;
        Ok(self)
    }

    /// Read back `RELEASE0` semaphore configuration.
    pub const fn release0(&self) -> ReleaseSemaphore {
        self.get_release_slot(24)
    }

    /// Configure `RELEASE1` 64-bit completion semaphore (DW28..DW31).
    pub fn set_release1(&mut self, gpu_va: u64, payload: u64, sysmembar: bool) -> Result<&mut Self, Error> {
        self.set_release_slot(28, gpu_va, payload, sysmembar)?;
        Ok(self)
    }

    /// Read back `RELEASE1` semaphore configuration.
    pub const fn release1(&self) -> ReleaseSemaphore {
        self.get_release_slot(28)
    }

    fn set_release_slot(&mut self, base_dw: usize, gpu_va: u64, payload: u64, sysmembar: bool) -> Result<(), Error> {
        if (gpu_va >> 40) != 0 {
            return Err(Error::Gsp("qmd: release semaphore VA exceeds 40 bits"));
        }
        // STRUCTURE_SIZE = TWO_WORDS (2 << 30) | PAYLOAD64B (1 << 29) | ENABLE (1 << 23)
        let mut flags: u32 = (2 << 30) | (1 << 29) | (1 << 23);
        if sysmembar {
            flags |= 1 << 19; // MEMBAR_TYPE = FE_SYSMEMBAR -> 0xA088_0000
        }
        self.dw[base_dw] = gpu_va as u32;
        self.dw[base_dw + 1] = (((gpu_va >> 32) as u32) & 0xff) | flags;
        self.dw[base_dw + 2] = payload as u32;
        self.dw[base_dw + 3] = (payload >> 32) as u32;
        Ok(())
    }

    const fn get_release_slot(&self, base_dw: usize) -> ReleaseSemaphore {
        let lo = self.dw[base_dw];
        let hi = self.dw[base_dw + 1];
        let gpu_va = (((hi & 0xff) as u64) << 32) | (lo as u64);
        let payload = ((self.dw[base_dw + 3] as u64) << 32) | (self.dw[base_dw + 2] as u64);
        let sysmembar = (hi & (1 << 19)) != 0;
        let enabled = (hi & (1 << 23)) != 0;
        ReleaseSemaphore { gpu_va, payload, sysmembar, enabled }
    }

    /// Link this QMD to a child QMD via hardware `DEPENDENT_QMD0` chaining
    /// (DW15 pointer `child_gpu_va >> 8`, DW16 `ENABLE | ACTION_SCHEDULE | PREFETCH = 0x13`).
    pub fn set_dependent_qmd0(&mut self, child_gpu_va: u64) -> Result<&mut Self, Error> {
        if (child_gpu_va & 0xff) != 0 || (child_gpu_va >> 40) != 0 {
            return Err(Error::Gsp("qmd: dependent QMD0 VA must be 256-byte aligned and < 1 TiB"));
        }
        self.dw[15] = (child_gpu_va >> 8) as u32;
        self.dw[16] = (self.dw[16] & !0x1f) | 0x13;
        Ok(self)
    }

    /// Clear `DEPENDENT_QMD0` chaining (tail QMD in a chain).
    pub fn clear_dependent_qmd0(&mut self) -> &mut Self {
        self.dw[15] = 0;
        self.dw[16] &= !0x1f;
        self
    }

    /// Return the linked `DEPENDENT_QMD0` GPU VA if enabled.
    pub const fn dependent_qmd0(&self) -> Option<u64> {
        if (self.dw[16] & 1) == 0 {
            return None;
        }
        Some((self.dw[15] as u64) << 8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sm86_smoke_qmd_matches_ga10x_m2_bit_for_bit() {
        // Reproduces ga10x_m2.inc Step 7 QMD verbatim:
        // prog_va = 0x10_0004_0000, prog_sz = 512B, cbuf0 = 0x10_0003_0100 (768B),
        // regs = 16, shmem = 0x400, grid = (1,1,1), block = (256,1,1),
        // release0 = 0x10_0003_2000 -> 0xCAFE_BABE_1234_5678.
        let mut q = QmdV03_00::new_sm86();
        q.set_cta_raster(1, 1, 1)
            .set_cta_thread_dim(256, 1, 1);
        q.set_shared_memory_size(0x400).unwrap();
        q.set_register_count(16).unwrap();
        q.set_constant_buffer(0, 0x0000_0010_0003_0100, 768, false).unwrap();
        q.set_program_address(0x0000_0010_0004_0000, 512).unwrap();
        q.set_release0(0x0000_0010_0003_2000, 0xcafe_babe_1234_5678, true).unwrap();

        assert_eq!(q.dword(4), 0x0000_007f);
        assert_eq!(q.dword(5), 0x2000_0000);
        assert_eq!(q.dword(8), (0x0000_0010_0004_0000u64 >> 8) as u32);
        assert_eq!(q.dword(11), 0x4403_0000);
        assert_eq!(q.dword(12), 1);
        assert_eq!(q.dword(13), 1);
        assert_eq!(q.dword(14), 1);
        assert_eq!(q.dword(17), 0x400 | (9 << 18) | (0x1a << 25));
        assert_eq!(q.dword(18), (256 << 16) | 0x30);
        assert_eq!(q.dword(19), 0x0001_0001);
        assert_eq!(q.dword(20), (9 << 17) | (16 << 8) | 1);
        assert_eq!(q.dword(23), 1 << 27);
        assert_eq!(q.dword(24), 0x0003_2000);
        assert_eq!(q.dword(25), 0xa088_0010);
        assert_eq!(q.dword(26), 0x1234_5678);
        assert_eq!(q.dword(27), 0xcafe_babe);
        assert_eq!(q.dword(32), 0x0003_0100);
        assert_eq!(q.dword(33), (0x30 << 19) | 0x10);
        assert_eq!(q.dword(48), 0x0004_0000);
        assert_eq!(q.dword(49), 0x0000_0010);
        assert_eq!(q.dword(50), 0);
        // prefetch_bytes = 512 -> 2 chunks (512 >> 8), upper_shifted = 0, sass = 0x86
        assert_eq!(q.dword(51), (0x86 << 24) | (2 << 9));
    }

    #[test]
    fn constant_buffers_0_through_7_and_roundtrip() {
        let mut q = QmdV03_00::new_sm86();
        for i in 0..MAX_CONSTANT_BUFFERS {
            let va = 0x0001_0000_0000_0000u64 + ((i as u64) << 12);
            let sz = ((i as u32) + 1) * 256;
            let inv = (i & 1) == 1;
            q.set_constant_buffer(i, va, sz, inv).unwrap();
            let got = q.constant_buffer(i).unwrap();
            assert_eq!(
                got,
                ConstantBufferBinding { gpu_va: va, size_bytes: sz, invalidate: inv, valid: true }
            );
        }
        // All 8 valid bits set in DW20[7:0].
        assert_eq!(q.dword(20) & 0xff, 0xff);

        // Clear slot 3 and verify only bit 3 clears.
        q.clear_constant_buffer(3).unwrap();
        assert_eq!(q.dword(20) & 0xff, 0xf7);
        assert!(!q.constant_buffer(3).unwrap().valid);

        // Serialize to 256 bytes and deserialize back.
        let mut bytes = [0u8; QMD_SIZE];
        q.write_into(&mut bytes).unwrap();
        let parsed = QmdV03_00::from_bytes(&bytes).unwrap();
        assert_eq!(parsed, q);
    }

    #[test]
    fn dependent_qmd0_chain_and_release1() {
        let mut q = QmdV03_00::new_sm86();
        let child_va = 0x0000_0010_0004_0100u64;
        q.set_dependent_qmd0(child_va).unwrap();
        assert_eq!(q.dword(15), (child_va >> 8) as u32);
        assert_eq!(q.dword(16) & 0x1f, 0x13);
        assert_eq!(q.dependent_qmd0(), Some(child_va));

        q.set_release1(0x0000_0010_0005_0000, 0xdead_beef_0000_0001, false).unwrap();
        let r1 = q.release1();
        assert_eq!(
            r1,
            ReleaseSemaphore {
                gpu_va: 0x0000_0010_0005_0000,
                payload: 0xdead_beef_0000_0001,
                sysmembar: false,
                enabled: true,
            }
        );

        q.clear_dependent_qmd0();
        assert_eq!(q.dependent_qmd0(), None);
        assert_eq!(q.dword(16) & 0x1f, 0);
    }

    #[test]
    fn rejects_out_of_range_inputs() {
        let mut q = QmdV03_00::new_sm86();
        assert!(q.set_program_address(1u64 << 49, 256).is_err());
        assert!(q.set_register_count(512).is_err());
        assert!(q.set_barrier_count(32).is_err());
        assert!(q.set_constant_buffer(8, 0x1000, 256, false).is_err());
        assert!(q.set_constant_buffer(0, 0x1000, 20, false).is_err()); // not 16B aligned
        assert!(q.set_release0(1u64 << 40, 1, true).is_err());
        assert!(q.set_dependent_qmd0(0x1001).is_err()); // not 256B aligned
    }
}
