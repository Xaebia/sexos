// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Ampere (`GA10x`) GPFIFO entry and GPU command pushbuffer encoders.
//!
//! Work reaches the Ampere GPU through a two-level command submission ring:
//! 1. **Pushbuffer**: a stream of 32-bit method headers (`INCR`, `NON_INCR`,
//!    `IMM_DATA`, `ONE_INC`) and payload dwords targeting subchannels bound to
//!    hardware classes (`0xC56F` channel host, `0xC7C0` compute, `0xC7B5` DMA
//!    copy engine).
//! 2. **GPFIFO**: a ring of 64-bit (`GP_ENTRY0` + `GP_ENTRY1`) descriptors
//!    pointing at GPU virtual addresses of pushbuffer slices. Writing
//!    `USERD.GP_PUT` followed by the channel's work-submit token to the BAR0
//!    usermode doorbell (`0x00BB_0090`) kicks the GPU host scheduler.
//!
//! Sources (re-implemented in Rust, `#![no_std]`, zero dependencies):
//! - `alesha-pro/llm.asm` (`00-engine/baremetal/drivers/nvidia_ga10x/ga10x_m2.inc`,
//!   `ga10x_m3.inc`, MIT);
//! - NVIDIA `open-gpu-kernel-modules` (`clc56f.h`, `clc7b5.h`, `clc7c0.h`, MIT/GPL).

use crate::{rd32, wr32, Error};

/// RM / GPU hardware class IDs on Ampere (`GA10x`).
pub const CLASS_AMPERE_CHANNEL_GPFIFO_A: u32 = 0x0000_c56f;
/// Ampere Copy Engine (`AMPERE_DMA_COPY_B` / `A` family on GA10x, class `0xC7B5`).
pub const CLASS_AMPERE_DMA_COPY: u32 = 0x0000_c7b5;
/// Ampere Compute engine (`AMPERE_COMPUTE_B`, class `0xC7C0`).
pub const CLASS_AMPERE_COMPUTE_B: u32 = 0x0000_c7c0;
/// Ampere 3D engine (`AMPERE_B`, class `0xC797`, used for first-boot GR golden ctx).
pub const CLASS_AMPERE_3D_B: u32 = 0x0000_c797;

/// Conventional subchannel assignments on an Ampere compute+GRCE channel.
pub const SUBC_HOST: u8 = 0;
pub const SUBC_COMPUTE: u8 = 1;
pub const SUBC_COPY: u8 = 4;

/// GA10x BAR0 usermode doorbell register (`NV_VIRTUAL_FUNCTION_FULL_PHYS_OFFSET`
/// `0xB80000` + `NV_VIRTUAL_FUNCTION_DOORBELL` `0x30090`).
pub const BAR0_USERMODE_DOORBELL: u32 = 0x00bb_0090;
/// Byte offset of `GP_GET` inside the 512-byte USERD control structure.
pub const USERD_GP_GET_OFFSET: usize = 136;
/// Byte offset of `GP_PUT` inside the 512-byte USERD control structure.
pub const USERD_GP_PUT_OFFSET: usize = 140;

/// Method packet secondary opcodes (bits `31:29` of the 32-bit method header).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MethodOp {
    /// Incrementing method address (`SEC_OP = 1`, `0x2000_0000`): each payload
    /// dword writes to `method + 4 * i`.
    Incr = 1,
    /// Non-incrementing method address (`SEC_OP = 3`, `0x6000_0000`): every
    /// payload dword writes to the same `method`.
    NonIncr = 3,
    /// Immediate inline data (`SEC_OP = 4`, `0x8000_0000`): 13-bit data value
    /// is carried directly in bits `28:16` with zero trailing payload dwords.
    ImmData = 4,
    /// Increment once (`SEC_OP = 5`, `0xA000_0000`): first dword writes to
    /// `method`, all subsequent dwords write to `method + 4`.
    OneInc = 5,
}

impl MethodOp {
    pub const fn from_bits(bits: u8) -> Option<Self> {
        match bits & 0x7 {
            1 => Some(Self::Incr),
            3 => Some(Self::NonIncr),
            4 => Some(Self::ImmData),
            5 => Some(Self::OneInc),
            _ => None,
        }
    }
}

/// Decoded 32-bit GPU pushbuffer method header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MethodHeader {
    pub op: MethodOp,
    /// Subchannel index (`0..=7`).
    pub subc: u8,
    /// 4-byte-aligned method byte offset (`0..=0x7FFC`).
    pub method: u16,
    /// Dword count (for `Incr`/`NonIncr`/`OneInc`) or 13-bit immediate data
    /// (for `ImmData`), max `0x1FFF`.
    pub count_or_imm: u16,
}

impl MethodHeader {
    /// Encode a 32-bit NVIDIA FIFO method header.
    ///
    /// Layout:
    /// - bits `31:29`: `op` (`SEC_OP`)
    /// - bits `28:16`: `count_or_imm` (13 bits)
    /// - bits `15:13`: `subc` (3 bits)
    /// - bits `12:0`:  `method >> 2` (13 bits; `method` must be 4-byte aligned)
    pub const fn encode(self) -> u32 {
        (((self.op as u32) & 0x7) << 29)
            | (((self.count_or_imm as u32) & 0x1fff) << 16)
            | (((self.subc as u32) & 0x7) << 13)
            | (((self.method as u32) >> 2) & 0x1fff)
    }

    /// Decode a 32-bit NVIDIA FIFO method header.
    pub const fn decode(raw: u32) -> Option<Self> {
        let Some(op) = MethodOp::from_bits((raw >> 29) as u8) else {
            return None;
        };
        let count_or_imm = ((raw >> 16) & 0x1fff) as u16;
        let subc = ((raw >> 13) & 0x7) as u8;
        let method = ((raw & 0x1fff) << 2) as u16;
        Some(Self { op, subc, method, count_or_imm })
    }
}

/// Convenience helper for an incrementing method header (`M2_NVM_HDR`).
pub const fn hdr_incr(subc: u8, method: u16, count: u16) -> u32 {
    MethodHeader { op: MethodOp::Incr, subc, method, count_or_imm: count }.encode()
}

/// Convenience helper for a non-incrementing method header.
pub const fn hdr_non_incr(subc: u8, method: u16, count: u16) -> u32 {
    MethodHeader { op: MethodOp::NonIncr, subc, method, count_or_imm: count }.encode()
}

/// Convenience helper for an immediate-data method header.
pub const fn hdr_imm(subc: u8, method: u16, imm13: u16) -> u32 {
    MethodHeader { op: MethodOp::ImmData, subc, method, count_or_imm: imm13 }.encode()
}

/// Convenience helper for a one-increment method header.
pub const fn hdr_one_inc(subc: u8, method: u16, count: u16) -> u32 {
    MethodHeader { op: MethodOp::OneInc, subc, method, count_or_imm: count }.encode()
}

/// Ampere GPFIFO ring descriptor (`GP_ENTRY0` / `GP_ENTRY1`, 64 bits).
///
/// Layout (`clc56f.h` / `ga10x_m2.inc`):
/// - `GP_ENTRY0` (bits `31:0`): pushbuffer GPU VA bits `31:2` (4-byte aligned).
/// - `GP_ENTRY1` (bits `63:32`):
///   - bits `7:0`   (`39:32`): pushbuffer GPU VA bits `39:32` (40-bit VA window)
///   - bit  `9`     (`41`):    `FETCH` / conditional fetch (`1` for normal entries)
///   - bits `30:10` (`62:42`): `LENGTH` in 32-bit dwords (21 bits, max `0x1F_FFFF`)
///   - bit  `31`    (`63`):    `SYNC` wait flag
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpFifoEntry {
    /// 4-byte-aligned GPU virtual address of the pushbuffer (< 1 TiB / 40-bit).
    pub pushbuf_va: u64,
    /// Number of 32-bit dwords in the pushbuffer (`1..=0x1F_FFFF`).
    pub num_dwords: u32,
    /// When true, sets `GP_ENTRY1_SYNC_WAIT` (bit 63).
    pub sync: bool,
}

impl GpFifoEntry {
    /// Bit 9 of `GP_ENTRY1` (bit 41 of the 64-bit entry): `FETCH` enable.
    pub const GP1_FETCH: u32 = 1 << 9;
    /// Bit 31 of `GP_ENTRY1` (bit 63 of the 64-bit entry): `SYNC_WAIT`.
    pub const GP1_SYNC_WAIT: u32 = 1 << 31;
    /// Maximum pushbuffer length representable in a single GPFIFO entry (21 bits).
    pub const MAX_DWORDS: u32 = 0x001f_ffff;

    pub const fn new(pushbuf_va: u64, num_dwords: u32) -> Self {
        Self { pushbuf_va, num_dwords, sync: false }
    }

    /// Encode into `(gp_entry0, gp_entry1)`.
    ///
    /// Returns `None` if `pushbuf_va` is not 4-byte aligned, exceeds 40 bits,
    /// or `num_dwords` exceeds [`Self::MAX_DWORDS`].
    pub const fn encode_pair(self) -> Option<(u32, u32)> {
        if (self.pushbuf_va & 0x3) != 0 {
            return None;
        }
        if (self.pushbuf_va >> 40) != 0 {
            return None;
        }
        if self.num_dwords > Self::MAX_DWORDS {
            return None;
        }
        let gp0 = self.pushbuf_va as u32;
        let mut gp1 = ((self.pushbuf_va >> 32) as u32) & 0xff;
        gp1 |= Self::GP1_FETCH;
        gp1 |= self.num_dwords << 10;
        if self.sync {
            gp1 |= Self::GP1_SYNC_WAIT;
        }
        Some((gp0, gp1))
    }

    /// Encode into a single 64-bit little-endian GPFIFO slot value.
    pub const fn encode_u64(self) -> Option<u64> {
        match self.encode_pair() {
            Some((gp0, gp1)) => Some(((gp1 as u64) << 32) | (gp0 as u64)),
            None => None,
        }
    }

    /// Decode a 64-bit GPFIFO slot value back into a [`GpFifoEntry`].
    pub const fn decode_u64(raw: u64) -> Self {
        let gp0 = raw as u32;
        let gp1 = (raw >> 32) as u32;
        let pushbuf_va = (((gp1 & 0xff) as u64) << 32) | ((gp0 & !0x3) as u64);
        let num_dwords = (gp1 >> 10) & Self::MAX_DWORDS;
        let sync = (gp1 & Self::GP1_SYNC_WAIT) != 0;
        Self { pushbuf_va, num_dwords, sync }
    }
}

/// Host channel (`0xC56F`, subchannel 0) methods.
pub mod nvc56f {
    pub const NON_STALL_INTR: u16 = 0x0020;
    pub const SEM_ADDR_LO: u16 = 0x005c;
    pub const SEM_ADDR_HI: u16 = 0x0060;
    pub const SEM_PAYLOAD_LO: u16 = 0x0064;
    pub const SEM_PAYLOAD_HI: u16 = 0x0068;
    pub const SEM_EXECUTE: u16 = 0x006c;

    /// `RELEASE | PAYLOAD_SIZE_64BIT | RELEASE_WFI_EN` (`0x0110_0001`).
    pub const SEM_EXEC_RELEASE_64_WFI: u32 = 0x0110_0001;
    /// `RELEASE | PAYLOAD_SIZE_64BIT` without WFI (`0x0100_0001`).
    pub const SEM_EXEC_RELEASE_64_NO_WFI: u32 = 0x0100_0001;
}

/// Ampere Copy Engine (`0xC7B5`, subchannel 4) methods.
pub mod nvc7b5 {
    pub const SET_OBJECT: u16 = 0x0000;
    pub const LAUNCH_DMA: u16 = 0x0300;
    /// `OFFSET_IN_UPPER` followed sequentially by `OFFSET_IN_LOWER`,
    /// `OFFSET_OUT_UPPER`, `OFFSET_OUT_LOWER` (4 incrementing dwords).
    pub const OFFSET_IN_UPPER: u16 = 0x0400;
    pub const LINE_LENGTH_IN: u16 = 0x0418;

    /// `DATA_TRANSFER_TYPE_NON_PIPELINED (2) | SRC_MEMORY_LAYOUT_PITCH (1<<7) | DST_MEMORY_LAYOUT_PITCH (1<<8)`.
    pub const LAUNCH_DMA_PITCH_NON_PIPELINED: u32 = 0x0000_0182;
}

/// Ampere Compute Engine (`0xC7C0`, subchannel 1) methods.
pub mod nvc7c0 {
    pub const SET_OBJECT: u16 = 0x0000;
    /// 2 dwords: shared-memory virtual window upper, lower.
    pub const SET_SHADER_SHARED_MEMORY_WINDOW_A: u16 = 0x02a0;
    /// 1 dword: `qmd_gpu_va >> 8` (256-byte aligned QMD address).
    pub const SEND_PCAS_A: u16 = 0x02b4;
    /// 1 dword: schedule / prefetch mode (`PCAS_PREFETCH_SCHEDULE = 9`).
    pub const SEND_PCAS2_B: u16 = 0x02c0;
    /// 3 dwords: non-throttled local memory size hi, lo, max SM count.
    pub const SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A: u16 = 0x02e4;
    /// 2 dwords: shader local memory backing GPU VA upper, lower.
    pub const SET_SHADER_LOCAL_MEMORY_A: u16 = 0x0790;
    /// 2 dwords: local-memory virtual window upper, lower.
    pub const SET_SHADER_LOCAL_MEMORY_WINDOW_A: u16 = 0x07b0;
    /// 1 dword: invalidate shader caches without waiting for idle.
    pub const INVALIDATE_SHADER_CACHES_NO_WFI: u16 = 0x1698;

    /// `SEND_PCAS2_B` value: prefetch + schedule QMD.
    pub const PCAS_PREFETCH_SCHEDULE: u32 = 0x0000_0009;
    /// Invalidate instruction, constant, and global data caches.
    pub const INV_ALL_CACHES: u32 = 0x0000_1011;
    /// Invalidate global data cache only (used between dependent QMD chains).
    pub const INV_GLOBAL_DATA: u32 = 0x0000_0010;
}

/// Zero-heap pushbuffer packet builder writing little-endian 32-bit words into
/// a caller-owned byte slice (e.g. `Dma.cpu`).
pub struct PushBuf<'a> {
    buf: &'a mut [u8],
    dwords: usize,
}

impl<'a> PushBuf<'a> {
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, dwords: 0 }
    }

    /// Number of 32-bit dwords written so far.
    pub fn len_dwords(&self) -> usize { self.dwords }

    /// Number of bytes written so far (`len_dwords() * 4`).
    pub fn len_bytes(&self) -> usize { self.dwords * 4 }

    pub fn is_empty(&self) -> bool { self.dwords == 0 }

    /// Remaining capacity in 32-bit dwords.
    pub fn remaining_dwords(&self) -> usize {
        (self.buf.len() / 4).saturating_sub(self.dwords)
    }

    /// Read back dword `i` (useful for tests and inspection).
    pub fn dword(&self, i: usize) -> Option<u32> {
        if i < self.dwords { rd32(self.buf, i * 4) } else { None }
    }

    /// Build a [`GpFifoEntry`] covering everything written to this pushbuffer.
    pub fn gpfifo_entry(&self, pushbuf_gpu_va: u64, sync: bool) -> Option<GpFifoEntry> {
        let entry = GpFifoEntry {
            pushbuf_va: pushbuf_gpu_va,
            num_dwords: u32::try_from(self.dwords).ok()?,
            sync,
        };
        entry.encode_pair()?;
        Some(entry)
    }

    fn ensure(&self, extra_dwords: usize) -> Result<(), Error> {
        let need_bytes = (self.dwords + extra_dwords) * 4;
        if need_bytes > self.buf.len() {
            return Err(Error::BufferTooSmall { need: need_bytes, have: self.buf.len() });
        }
        Ok(())
    }

    fn push_raw(&mut self, word: u32) {
        wr32(self.buf, self.dwords * 4, word);
        self.dwords += 1;
    }

    /// Emit an `INCR` method packet (`method`, `method + 4`, ...).
    pub fn incr(&mut self, subc: u8, method: u16, data: &[u32]) -> Result<(), Error> {
        let count = u16::try_from(data.len())
            .ok()
            .filter(|&n| n <= 0x1fff)
            .ok_or(Error::Gsp("pushbuf: method count exceeds 13 bits"))?;
        self.ensure(1 + data.len())?;
        self.push_raw(hdr_incr(subc, method, count));
        for &w in data {
            self.push_raw(w);
        }
        Ok(())
    }

    /// Emit a `NON_INCR` method packet (all payload dwords target `method`).
    pub fn non_incr(&mut self, subc: u8, method: u16, data: &[u32]) -> Result<(), Error> {
        let count = u16::try_from(data.len())
            .ok()
            .filter(|&n| n <= 0x1fff)
            .ok_or(Error::Gsp("pushbuf: method count exceeds 13 bits"))?;
        self.ensure(1 + data.len())?;
        self.push_raw(hdr_non_incr(subc, method, count));
        for &w in data {
            self.push_raw(w);
        }
        Ok(())
    }

    /// Emit an `IMM_DATA` method packet (zero trailing payload dwords).
    pub fn imm(&mut self, subc: u8, method: u16, imm13: u16) -> Result<(), Error> {
        if imm13 > 0x1fff {
            return Err(Error::Gsp("pushbuf: immediate data exceeds 13 bits"));
        }
        self.ensure(1)?;
        self.push_raw(hdr_imm(subc, method, imm13));
        Ok(())
    }

    /// Bind a hardware class (e.g. `CLASS_AMPERE_COMPUTE_B` or `CLASS_AMPERE_DMA_COPY`)
    /// to `subc` via `SET_OBJECT` (method `0x0000`).
    pub fn set_object(&mut self, subc: u8, class_id: u32) -> Result<(), Error> {
        self.incr(subc, 0x0000, &[class_id])
    }

    /// Emit the one-time `0xC7C0` compute subchannel initialization sequence:
    /// `SET_OBJECT`, local/shared memory windows, local memory backing address,
    /// and non-throttled local memory limits.
    pub fn init_compute_subchannel(
        &mut self,
        subc: u8,
        shmem_window: u64,
        lmem_window: u64,
        lmem_va: u64,
        lmem_size: u64,
        max_sm_count: u32,
    ) -> Result<(), Error> {
        self.set_object(subc, CLASS_AMPERE_COMPUTE_B)?;
        self.incr(
            subc,
            nvc7c0::SET_SHADER_LOCAL_MEMORY_WINDOW_A,
            &[(lmem_window >> 32) as u32, lmem_window as u32],
        )?;
        self.incr(
            subc,
            nvc7c0::SET_SHADER_SHARED_MEMORY_WINDOW_A,
            &[(shmem_window >> 32) as u32, shmem_window as u32],
        )?;
        self.incr(
            subc,
            nvc7c0::SET_SHADER_LOCAL_MEMORY_A,
            &[(lmem_va >> 32) as u32, lmem_va as u32],
        )?;
        self.incr(
            subc,
            nvc7c0::SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A,
            &[(lmem_size >> 32) as u32, lmem_size as u32, max_sm_count],
        )
    }

    /// Emit a linear pitch non-pipelined DMA copy on `0xC7B5` (`dst_va <- src_va`).
    pub fn dma_copy_linear(
        &mut self,
        subc: u8,
        dst_va: u64,
        src_va: u64,
        byte_len: u32,
    ) -> Result<(), Error> {
        self.incr(
            subc,
            nvc7b5::OFFSET_IN_UPPER,
            &[
                (src_va >> 32) as u32,
                src_va as u32,
                (dst_va >> 32) as u32,
                dst_va as u32,
            ],
        )?;
        self.incr(subc, nvc7b5::LINE_LENGTH_IN, &[byte_len])?;
        self.incr(subc, nvc7b5::LAUNCH_DMA, &[nvc7b5::LAUNCH_DMA_PITCH_NON_PIPELINED])
    }

    /// Emit a `0xC7C0` compute QMD launch: invalidate caches, send QMD address
    /// (`qmd_gpu_va >> 8`), and trigger `PCAS_PREFETCH_SCHEDULE`.
    ///
    /// `qmd_gpu_va` must be 256-byte aligned and fit within 40 bits (`>> 8` fits in `u32`).
    pub fn launch_qmd(
        &mut self,
        subc: u8,
        qmd_gpu_va: u64,
        inv_cache_mask: u32,
    ) -> Result<(), Error> {
        if (qmd_gpu_va & 0xff) != 0 || (qmd_gpu_va >> 40) != 0 {
            return Err(Error::Gsp("pushbuf: QMD GPU VA must be 256-byte aligned and < 1 TiB"));
        }
        self.incr(subc, nvc7c0::INVALIDATE_SHADER_CACHES_NO_WFI, &[inv_cache_mask])?;
        self.incr(subc, nvc7c0::SEND_PCAS_A, &[(qmd_gpu_va >> 8) as u32])?;
        self.incr(subc, nvc7c0::SEND_PCAS2_B, &[nvc7c0::PCAS_PREFETCH_SCHEDULE])
    }

    /// Emit a 64-bit host semaphore release on subchannel 0 (`0xC56F`).
    pub fn semaphore_release64(
        &mut self,
        sem_gpu_va: u64,
        payload: u64,
        wfi: bool,
    ) -> Result<(), Error> {
        let exec = if wfi {
            nvc56f::SEM_EXEC_RELEASE_64_WFI
        } else {
            nvc56f::SEM_EXEC_RELEASE_64_NO_WFI
        };
        self.incr(
            SUBC_HOST,
            nvc56f::SEM_ADDR_LO,
            &[
                sem_gpu_va as u32,
                (sem_gpu_va >> 32) as u32,
                payload as u32,
                (payload >> 32) as u32,
                exec,
            ],
        )
    }

    /// Emit a host non-stalling interrupt on subchannel 0 (`0xC56F`).
    pub fn non_stall_intr(&mut self) -> Result<(), Error> {
        self.incr(SUBC_HOST, nvc56f::NON_STALL_INTR, &[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn method_header_encode_decode_matches_m2_nvm_hdr() {
        // Verify M2_NVM_HDR(subc, mthd, cnt) == (2 << 28) | (cnt << 16) | (subc << 13) | (mthd >> 2)
        let h_copy = hdr_incr(SUBC_COPY, nvc7b5::OFFSET_IN_UPPER, 4);
        assert_eq!(h_copy, (2 << 28) | (4 << 16) | (4 << 13) | (0x0400 >> 2));
        assert_eq!(
            MethodHeader::decode(h_copy),
            Some(MethodHeader {
                op: MethodOp::Incr,
                subc: 4,
                method: 0x0400,
                count_or_imm: 4,
            })
        );

        let h_non_incr = hdr_non_incr(SUBC_COMPUTE, nvc7c0::SEND_PCAS_A, 2);
        assert_eq!(h_non_incr, (3 << 29) | (2 << 16) | (1 << 13) | (0x02b4 >> 2));
        assert_eq!(MethodHeader::decode(h_non_incr).unwrap().op, MethodOp::NonIncr);

        let h_imm = hdr_imm(SUBC_HOST, nvc56f::NON_STALL_INTR, 0x15);
        assert_eq!(h_imm, (4 << 29) | (0x15 << 16) | (0x0020 >> 2));
        assert_eq!(
            MethodHeader::decode(h_imm),
            Some(MethodHeader {
                op: MethodOp::ImmData,
                subc: 0,
                method: 0x0020,
                count_or_imm: 0x15,
            })
        );
    }

    #[test]
    fn gpfifo_entry_matches_ga10x_m2() {
        let pb_va = 0x0000_0010_0002_0000u64;
        let dwords = 6u32;
        let entry = GpFifoEntry::new(pb_va, dwords);
        let raw = entry.encode_u64().unwrap();
        // Matches ga10x_m2.inc: (rsi << 42) | (1 << 41) | rdi
        let expected = ((dwords as u64) << 42) | (1u64 << 41) | pb_va;
        assert_eq!(raw, expected);
        assert_eq!(GpFifoEntry::decode_u64(raw), entry);

        // With sync flag.
        let sync_entry = GpFifoEntry { pushbuf_va: pb_va, num_dwords: dwords, sync: true };
        let sync_raw = sync_entry.encode_u64().unwrap();
        assert_eq!(sync_raw, expected | (1u64 << 63));
        assert_eq!(GpFifoEntry::decode_u64(sync_raw), sync_entry);

        // Misaligned or >= 40-bit VA must fail.
        assert!(GpFifoEntry::new(pb_va + 2, 1).encode_u64().is_none());
        assert!(GpFifoEntry::new(1u64 << 40, 1).encode_u64().is_none());
    }

    #[test]
    fn dma_copy_and_semaphore_pushbuffer_layout() {
        let mut raw = [0u8; 256];
        let mut pb = PushBuf::new(&mut raw);
        let dst = 0x0000_0010_0003_3000u64;
        let src = 0x0000_0020_0000_0000u64;
        let sem = 0x0000_0010_0002_8000u64;

        pb.dma_copy_linear(SUBC_COPY, dst, src, 1024).unwrap();
        pb.semaphore_release64(sem, 42, true).unwrap();
        pb.non_stall_intr().unwrap();

        // 5 (offsets) + 2 (len) + 2 (launch) + 6 (sem) + 2 (intr) = 17 dwords.
        assert_eq!(pb.len_dwords(), 17);
        assert_eq!(pb.dword(0), Some(hdr_incr(4, nvc7b5::OFFSET_IN_UPPER, 4)));
        assert_eq!(pb.dword(1), Some(0x0000_0020));
        assert_eq!(pb.dword(2), Some(0x0000_0000));
        assert_eq!(pb.dword(3), Some(0x0000_0010));
        assert_eq!(pb.dword(4), Some(0x0003_3000));
        assert_eq!(pb.dword(5), Some(hdr_incr(4, nvc7b5::LINE_LENGTH_IN, 1)));
        assert_eq!(pb.dword(6), Some(1024));
        assert_eq!(pb.dword(7), Some(hdr_incr(4, nvc7b5::LAUNCH_DMA, 1)));
        assert_eq!(pb.dword(8), Some(nvc7b5::LAUNCH_DMA_PITCH_NON_PIPELINED));
        assert_eq!(pb.dword(9), Some(hdr_incr(0, nvc56f::SEM_ADDR_LO, 5)));
        assert_eq!(pb.dword(10), Some(0x0002_8000));
        assert_eq!(pb.dword(11), Some(0x0000_0010));
        assert_eq!(pb.dword(12), Some(42));
        assert_eq!(pb.dword(13), Some(0));
        assert_eq!(pb.dword(14), Some(nvc56f::SEM_EXEC_RELEASE_64_WFI));
        assert_eq!(pb.dword(15), Some(hdr_incr(0, nvc56f::NON_STALL_INTR, 1)));
        assert_eq!(pb.dword(16), Some(0));
    }

    #[test]
    fn qmd_launch_pushbuffer_matches_ga10x_m2() {
        let mut raw = [0u8; 64];
        let mut pb = PushBuf::new(&mut raw);
        let qmd_va = 0x0000_0010_0003_0000u64;
        pb.launch_qmd(SUBC_COMPUTE, qmd_va, nvc7c0::INV_ALL_CACHES).unwrap();

        assert_eq!(pb.len_dwords(), 6);
        assert_eq!(pb.dword(0), Some(hdr_incr(1, nvc7c0::INVALIDATE_SHADER_CACHES_NO_WFI, 1)));
        assert_eq!(pb.dword(1), Some(0x0000_1011));
        assert_eq!(pb.dword(2), Some(hdr_incr(1, nvc7c0::SEND_PCAS_A, 1)));
        assert_eq!(pb.dword(3), Some((qmd_va >> 8) as u32));
        assert_eq!(pb.dword(4), Some(hdr_incr(1, nvc7c0::SEND_PCAS2_B, 1)));
        assert_eq!(pb.dword(5), Some(0x0000_0009));

        let gp = pb.gpfifo_entry(0x10_0002_0000, false).unwrap();
        assert_eq!(gp.num_dwords, 6);

        // Unaligned QMD VA must be rejected.
        assert!(pb.launch_qmd(SUBC_COMPUTE, qmd_va + 0x10, nvc7c0::INV_ALL_CACHES).is_err());
    }
}
