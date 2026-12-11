// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Satin's Radeon compute backend for Strix Halo (Radeon 8060S, GC 11.5.1,
//! RDNA 3.5 / `gfx1151`), pairing with Bobbin (`sex_bobbin::compile_gfx1151`).
//!
//! All packet opcodes, SH register offsets and `COMPUTE_PGM_RSRC1/2/3` fields
//! match AMD's MIT-licensed `nvd.h`, `soc15d.h`, `gc_11_5_0_offset.h` and
//! `gc_11_5_0_sh_mask.h` headers, and match the kernel-mode compute queue ABI
//! in `crates/sex-gpu-amd-accel/src/compute.rs`.

/// GC 11.5.1 SH compute register offsets (relative to GC segment 0 base).
pub mod reg {
    /// Default GC segment 0 dword base on GC 11.x (`0x1260`).
    pub const GC_SEG0_DEFAULT: u32 = 0x1260;
    /// Base of the SH register window in `PACKET3_SET_SH_REG`.
    pub const SH_REG_START: u32 = 0x2c00;
    pub const SH_REG_SPAN: u32 = 0x400;

    pub const COMPUTE_DISPATCH_INITIATOR: u32 = 0x1ba0;
    pub const COMPUTE_START_X: u32 = 0x1ba4;
    pub const COMPUTE_NUM_THREAD_X: u32 = 0x1ba7;
    pub const COMPUTE_PGM_LO: u32 = 0x1bac;
    pub const COMPUTE_PGM_RSRC1: u32 = 0x1bb2;
    pub const COMPUTE_PGM_RSRC2: u32 = 0x1bb3;
    pub const COMPUTE_RESOURCE_LIMITS: u32 = 0x1bb5;
    pub const COMPUTE_TMPRING_SIZE: u32 = 0x1bb8;
    pub const COMPUTE_PGM_RSRC3: u32 = 0x1bc8;
    pub const COMPUTE_USER_DATA_0: u32 = 0x1be0;

    pub const COMPUTE_SHADER_EN: u32 = 1 << 0;
    pub const CS_W32_EN: u32 = 1 << 15;
}

/// PM4 type-3 opcodes and packet constants (`nvd.h`, `soc15d.h`).
pub mod pm4 {
    pub const fn header(op: u32, n: u32) -> u32 {
        (3 << 30) | ((op & 0xff) << 8) | ((n & 0x3fff) << 16)
    }

    pub mod op {
        pub const NOP: u32 = 0x10;
        pub const DISPATCH_DIRECT: u32 = 0x15;
        pub const WRITE_DATA: u32 = 0x37;
        pub const INDIRECT_BUFFER: u32 = 0x3f;
        pub const EVENT_WRITE: u32 = 0x46;
        pub const RELEASE_MEM: u32 = 0x49;
        pub const ACQUIRE_MEM: u32 = 0x58;
        pub const SET_SH_REG: u32 = 0x76;
    }

    pub const NOP_FILL: u32 = header(op::NOP, 0x3fff);
    pub const INDIRECT_BUFFER_VALID: u32 = 1 << 23;
    pub const WRITE_DATA_DST_MEM_CONFIRM: u32 = (5 << 8) | (1 << 20);
    pub const CACHE_FLUSH_AND_INV_TS_EVENT: u32 = 0x14;

    /// No-allocation PM4 stream writer into caller-supplied GPU IB/ring memory.
    pub struct Pm4Buf<'a> {
        buf: &'a mut [u32],
        len: usize,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Error {
        Full,
        BadArgument,
        Align,
    }

    impl<'a> Pm4Buf<'a> {
        pub fn new(buf: &'a mut [u32]) -> Self {
            Self { buf, len: 0 }
        }

        pub fn len(&self) -> usize {
            self.len
        }

        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        pub fn words(&self) -> &[u32] {
            &self.buf[..self.len]
        }

        pub fn push(&mut self, words: &[u32]) -> Result<&mut Self, Error> {
            let end = self.len.checked_add(words.len()).ok_or(Error::Full)?;
            if end > self.buf.len() {
                return Err(Error::Full);
            }
            self.buf[self.len..end].copy_from_slice(words);
            self.len = end;
            Ok(self)
        }

        /// `PACKET3_SET_SH_REG` for consecutive registers starting at `gc_seg0 + reg_off`.
        pub fn set_sh(&mut self, gc_seg0: u32, reg_off: u32, values: &[u32]) -> Result<&mut Self, Error> {
            let n = values.len() as u32;
            let abs = gc_seg0 + reg_off;
            if n == 0 || abs < super::reg::SH_REG_START || abs - super::reg::SH_REG_START + n > super::reg::SH_REG_SPAN {
                return Err(Error::BadArgument);
            }
            self.push(&[header(op::SET_SH_REG, n), abs - super::reg::SH_REG_START])?;
            self.push(values)
        }

        /// `PACKET3_WRITE_DATA` to GPU memory (`DST_MEM | WR_CONFIRM`).
        pub fn write_mem(&mut self, addr: u64, data: &[u32]) -> Result<&mut Self, Error> {
            if addr % 4 != 0 || data.is_empty() || data.len() > 0x3ffc {
                return Err(Error::BadArgument);
            }
            self.push(&[
                header(op::WRITE_DATA, 2 + data.len() as u32),
                WRITE_DATA_DST_MEM_CONFIRM,
                addr as u32,
                (addr >> 32) as u32,
            ])?;
            self.push(data)
        }

        /// `PACKET3_ACQUIRE_MEM`: GCR cache invalidate/writeback before compute work.
        pub fn acquire_mem(&mut self) -> Result<&mut Self, Error> {
            const GCR: u32 = 1 | (1 << 4) | (1 << 5) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 14) | (1 << 15);
            self.push(&[header(op::ACQUIRE_MEM, 6), 0, 0xffff_ffff, 0x00ff_ffff, 0, 0, 0x0a, GCR])
        }

        /// `PACKET3_DISPATCH_DIRECT`.
        pub fn dispatch_direct(&mut self, groups: [u32; 3], initiator: u32) -> Result<&mut Self, Error> {
            if groups[0] == 0 || groups[1] == 0 || groups[2] == 0 {
                return Err(Error::BadArgument);
            }
            self.push(&[
                header(op::DISPATCH_DIRECT, 3),
                groups[0],
                groups[1],
                groups[2],
                initiator | super::reg::COMPUTE_SHADER_EN,
            ])
        }

        /// `PACKET3_EVENT_WRITE` `CS_PARTIAL_FLUSH`.
        pub fn cs_partial_flush(&mut self) -> Result<&mut Self, Error> {
            self.push(&[header(op::EVENT_WRITE, 0), 7 | (4 << 8)])
        }

        /// `PACKET3_RELEASE_MEM` end-of-pipe cache flush and 64-bit/32-bit fence write.
        pub fn release_mem(&mut self, addr: u64, seq: u64, wide: bool, interrupt: bool) -> Result<&mut Self, Error> {
            let align = if wide { 8 } else { 4 };
            if addr % align != 0 {
                return Err(Error::Align);
            }
            let ev = CACHE_FLUSH_AND_INV_TS_EVENT
                | (5 << 8)
                | (1 << 12) // GCR_GLM_WB
                | (1 << 13) // GCR_GLM_INV
                | (1 << 21) // GCR_GL2_WB
                | (1 << 22) // GCR_SEQ
                | (3 << 25); // cache_policy(3)
            let data = ((if wide { 2 } else { 1 }) << 29) | ((if interrupt { 2 } else { 0 }) << 24);
            self.push(&[
                header(op::RELEASE_MEM, 6),
                ev,
                data,
                addr as u32,
                (addr >> 32) as u32,
                seq as u32,
                (seq >> 32) as u32,
                0,
            ])
        }

        /// `PACKET3_INDIRECT_BUFFER` with `INDIRECT_BUFFER_VALID` for compute rings.
        pub fn indirect_buffer(&mut self, addr: u64, dwords: u32, vmid: u32) -> Result<&mut Self, Error> {
            if addr % 4 != 0 || dwords == 0 || dwords >= 1 << 20 || vmid > 15 {
                return Err(Error::BadArgument);
            }
            self.push(&[
                header(op::INDIRECT_BUFFER, 2),
                addr as u32,
                (addr >> 32) as u32,
                INDIRECT_BUFFER_VALID | dwords | (vmid << 24),
            ])
        }
    }
}

/// RDNA 3.5 (`gfx1151`) compute kernel descriptor and launch parameters.
pub mod descriptor {
    use super::reg;
    use sex_bobbin::RadeonKernel;

    /// Maximum LDS per workgroup on RDNA 3.5 (`gfx1151`).
    pub const MAX_SHARED_BYTES: u32 = 64 * 1024;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Error {
        Align(&'static str),
        Overflow(&'static str),
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Launch {
        /// 256-byte aligned GPU address of compiled `gfx1151` code.
        pub program: u64,
        /// `COMPUTE_PGM_RSRC1/2/3` from `RadeonKernel`.
        pub rsrc: [u32; 3],
        pub local_size: [u32; 3],
        pub groups: [u32; 3],
        pub shared_bytes: u32,
        /// 16-byte aligned GPU address of Satin's root table.
        pub root: u64,
        pub wave32: bool,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct ComputeDescriptor {
        /// `program >> 8` (`COMPUTE_PGM_LO` / `HI`).
        pub pgm_lo: u32,
        pub pgm_hi: u32,
        pub rsrc: [u32; 3],
        pub threads: [u32; 3],
        pub groups: [u32; 3],
        pub user_data: [u32; 16],
        pub user_data_len: usize,
        pub initiator: u32,
    }

    pub fn build(l: &Launch) -> Result<ComputeDescriptor, Error> {
        if l.program % 256 != 0 {
            return Err(Error::Align("program"));
        }
        if l.root % 16 != 0 {
            return Err(Error::Align("root table"));
        }
        if l.shared_bytes > MAX_SHARED_BYTES {
            return Err(Error::Overflow("LDS_SIZE"));
        }
        let threads = l.local_size.iter().try_fold(1u64, |n, &d| n.checked_mul(u64::from(d)));
        if !matches!(threads, Some(1..=1024)) || l.local_size.contains(&0) {
            return Err(Error::Overflow("COMPUTE_NUM_THREAD"));
        }
        if l.groups.contains(&0) {
            return Err(Error::Overflow("DISPATCH_DIRECT"));
        }
        let pc = l.program >> 8;
        let mut user_data = [0u32; 16];
        user_data[0] = l.root as u32;
        user_data[1] = (l.root >> 32) as u32;
        let initiator = reg::COMPUTE_SHADER_EN | if l.wave32 { reg::CS_W32_EN } else { 0 };
        Ok(ComputeDescriptor {
            pgm_lo: pc as u32,
            pgm_hi: (pc >> 32) as u32,
            rsrc: l.rsrc,
            threads: l.local_size,
            groups: l.groups,
            user_data,
            user_data_len: 2,
            initiator,
        })
    }

    pub fn from_kernel(
        k: &RadeonKernel,
        program: u64,
        root: u64,
        groups: [u32; 3],
    ) -> Result<ComputeDescriptor, Error> {
        build(&Launch {
            program,
            rsrc: k.rsrc,
            local_size: k.local_size,
            groups,
            shared_bytes: k.shared_bytes,
            root,
            wave32: k.wave32,
        })
    }
}

/// Recording compute dispatches and program uploads into a PM4 Indirect Buffer.
pub mod dispatch {
    use super::descriptor::{self, ComputeDescriptor};
    use super::pm4::{self, Pm4Buf};
    use super::reg;
    use crate::root::Root;
    use sex_bobbin::RadeonKernel;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Error {
        Pm4(pm4::Error),
        Desc(descriptor::Error),
    }

    impl From<pm4::Error> for Error {
        fn from(e: pm4::Error) -> Self {
            Error::Pm4(e)
        }
    }

    impl From<descriptor::Error> for Error {
        fn from(e: descriptor::Error) -> Self {
            Error::Desc(e)
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub struct Slots {
        /// 256-byte aligned address of the uploaded `gfx1151` code.
        pub program: u64,
        /// 16-byte aligned address of this dispatch's root table.
        pub root: u64,
    }

    /// Record a `vkCmdDispatch`-equivalent compute dispatch into a PM4 indirect buffer.
    /// Uploads `root` inline via `WRITE_DATA`, emits `ACQUIRE_MEM`, programs all
    /// `COMPUTE_*` SH registers, dispatches, flushes CS, and optionally emits a 64-bit
    /// `RELEASE_MEM` fence.
    pub fn record(
        ib: &mut Pm4Buf,
        gc_seg0: u32,
        k: &RadeonKernel,
        root: &mut Root,
        s: Slots,
        groups: [u32; 3],
        release: Option<(u64, u64)>,
    ) -> Result<ComputeDescriptor, Error> {
        root.set_groups(groups);
        let desc = descriptor::from_kernel(k, s.program, s.root, groups)?;
        ib.write_mem(s.root, &root.0)?;
        ib.acquire_mem()?;
        ib.set_sh(gc_seg0, reg::COMPUTE_START_X, &[0, 0, 0])?;
        ib.set_sh(gc_seg0, reg::COMPUTE_NUM_THREAD_X, &desc.threads)?;
        ib.set_sh(gc_seg0, reg::COMPUTE_PGM_LO, &[desc.pgm_lo, desc.pgm_hi])?;
        ib.set_sh(gc_seg0, reg::COMPUTE_PGM_RSRC1, &desc.rsrc[..2])?;
        ib.set_sh(gc_seg0, reg::COMPUTE_PGM_RSRC3, &desc.rsrc[2..])?;
        ib.set_sh(gc_seg0, reg::COMPUTE_RESOURCE_LIMITS, &[0])?;
        ib.set_sh(gc_seg0, reg::COMPUTE_TMPRING_SIZE, &[0])?;
        ib.set_sh(gc_seg0, reg::COMPUTE_USER_DATA_0, &desc.user_data[..desc.user_data_len])?;
        ib.dispatch_direct(desc.groups, desc.initiator)?;
        ib.cs_partial_flush()?;
        if let Some((addr, seq)) = release {
            ib.release_mem(addr, seq, true, false)?;
        }
        Ok(desc)
    }

    /// Upload a compiled `gfx1151` shader into GPU memory via `WRITE_DATA` packets.
    pub fn upload_program(ib: &mut Pm4Buf, at: u64, k: &RadeonKernel) -> Result<(), Error> {
        if at % 256 != 0 {
            return Err(Error::Desc(descriptor::Error::Align("program")));
        }
        let mut words = [0u32; 1024];
        for (n, chunk) in k.bytes.chunks(4096).enumerate() {
            let w = chunk.len() / 4;
            for (i, c) in chunk.chunks_exact(4).enumerate() {
                words[i] = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            ib.write_mem(at + (n * 4096) as u64, &words[..w])?;
        }
        Ok(())
    }
}

/// User-mode / KCQ PM4 compute ring submission and 64-bit timeline fences.
pub mod ring {
    use super::pm4::{self, Pm4Buf};

    /// GFX11 PM4 rings pad submissions to 256-dword boundaries.
    pub const ALIGN_DWORDS: u32 = 256;

    pub trait ComputeChannel {
        fn write_ring(&mut self, dword_index: u32, word: u32);
        fn read_rptr(&mut self) -> Result<u32, Error>;
        fn write_wptr(&mut self, wptr: u64);
        fn doorbell(&mut self, wptr: u64);
        fn barrier(&mut self);
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Error {
        Full,
        BadSize,
        ReadFailed,
        Pm4(pm4::Error),
    }

    impl From<pm4::Error> for Error {
        fn from(e: pm4::Error) -> Self {
            Error::Pm4(e)
        }
    }

    pub struct ComputeRing {
        dwords: u32,
        wptr: u64,
        rptr_cached: u32,
    }

    impl ComputeRing {
        pub fn new(dwords: u32) -> Result<Self, Error> {
            if dwords < ALIGN_DWORDS || !dwords.is_power_of_two() {
                return Err(Error::BadSize);
            }
            Ok(Self { dwords, wptr: 0, rptr_cached: 0 })
        }

        pub fn wptr(&self) -> u64 {
            self.wptr
        }

        pub fn in_flight(&self) -> u32 {
            (self.wptr as u32).wrapping_sub(self.rptr_cached) & (self.dwords - 1)
        }

        pub fn space(&self) -> u32 {
            self.dwords - 1 - self.in_flight()
        }

        pub fn refresh<C: ComputeChannel>(&mut self, ch: &mut C) -> Result<(), Error> {
            let r = ch.read_rptr()?;
            if r >= self.dwords {
                return Err(Error::ReadFailed);
            }
            self.rptr_cached = r;
            Ok(())
        }

        /// Submit an Indirect Buffer (with `ACQUIRE_MEM`, `INDIRECT_BUFFER`, optional
        /// 64-bit `RELEASE_MEM` fence), pad to 256-dword alignment, publish `wptr`,
        /// and ring the doorbell.
        pub fn submit_ib<C: ComputeChannel>(
            &mut self,
            ch: &mut C,
            ib_addr: u64,
            ib_dwords: u32,
            vmid: u32,
            fence: Option<(u64, u64)>,
        ) -> Result<u64, Error> {
            let mut pkt = [0u32; 24];
            let mut p = Pm4Buf::new(&mut pkt);
            p.acquire_mem()?.indirect_buffer(ib_addr, ib_dwords, vmid)?;
            if let Some((addr, seq)) = fence {
                p.release_mem(addr, seq, true, false)?;
            }
            let n = p.len() as u32;
            let mask = self.dwords - 1;
            let cur_off = (self.wptr as u32) & mask;
            let padded_total = ((cur_off + n + ALIGN_DWORDS - 1) & !(ALIGN_DWORDS - 1)) - cur_off;
            if padded_total > self.space() {
                self.refresh(ch)?;
                if padded_total > self.space() {
                    return Err(Error::Full);
                }
            }
            for (k, &w) in p.words().iter().enumerate() {
                ch.write_ring((cur_off + k as u32) & mask, w);
            }
            let pad = padded_total - n;
            if pad == 1 {
                ch.write_ring((cur_off + n) & mask, pm4::NOP_FILL);
            } else if pad > 1 {
                let nop = pm4::header(pm4::op::NOP, pad - 2);
                ch.write_ring((cur_off + n) & mask, nop);
                for k in 1..pad {
                    ch.write_ring((cur_off + n + k) & mask, pm4::NOP_FILL);
                }
            }
            self.wptr += padded_total as u64;
            ch.barrier();
            ch.write_wptr(self.wptr);
            ch.barrier();
            ch.doorbell(self.wptr);
            Ok(self.wptr)
        }
    }

    /// 64-bit timeline fence matching `RELEASE_MEM` `DATA_SEL = 2`.
    pub struct Timeline64 {
        pub address: u64,
        next: u64,
    }

    impl Timeline64 {
        pub fn new(address: u64) -> Self {
            Self { address, next: 1 }
        }

        pub fn advance(&mut self) -> u64 {
            let v = self.next;
            self.next += 1;
            v
        }

        pub fn reached(current: u64, point: u64) -> bool {
            current >= point
        }
    }
}
