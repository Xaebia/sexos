// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! 2D SDMA 6.1.1 blit/fill & RDNA 3.5 (`gfx1151`) PM4 MEC compute ring submission
//! for Radeon 8060S / Strix Point APUs, built directly on [`SdmaRing`] and [`ComputeQueue`].

use crate::compute::{self, rsrc, ComputeQueue, Dispatch};
use crate::pm4::Pm4;
use crate::ring::Doorbells;
use crate::sdma::{emit, SdmaRing};
use crate::{Error, GpuMem, Segments};

/// Linear XRGB8888 / ARGB8888 2D surface in GPU/MC address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Surface2d {
    pub gpu_addr: u64,
    pub pitch_bytes: u32,
    pub width: u32,
    pub height: u32,
}

impl Surface2d {
    /// Byte address of `(x, y)` inside this surface, or `Error::BadArgument` if out of bounds.
    pub fn pixel_addr(&self, x: u32, y: u32) -> Result<u64, Error> {
        if x >= self.width || y >= self.height || self.pitch_bytes < self.width * 4 {
            return Err(Error::BadArgument);
        }
        Ok(self.gpu_addr + (y as u64) * (self.pitch_bytes as u64) + (x as u64) * 4)
    }
}

/// Fills rectangle `(x, y, w, h)` in `dst` with 32-bit `color` on `SdmaRing` and signals `fence_seq`.
pub fn sdma_fill_rect(
    ring: &mut SdmaRing,
    mem: &mut impl GpuMem,
    db: &mut impl Doorbells,
    dst: &Surface2d,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    color: u32,
    fence_addr: u64,
    fence_seq: u64,
) -> Result<(), Error> {
    if w == 0 || h == 0 || x.saturating_add(w) > dst.width || y.saturating_add(h) > dst.height {
        return Err(Error::BadArgument);
    }
    if x == 0 && w * 4 == dst.pitch_bytes {
        let start = dst.pixel_addr(0, y)?;
        let bytes = (dst.pitch_bytes as u64) * (h as u64);
        return ring.fill(mem, db, start, color, bytes, fence_addr, fence_seq);
    }
    let row_bytes = w * 4;
    // Submit bounded row batches so even tall surfaces fit in one ring safely.
    let rows_per_batch = ((ring.ring.dwords() / 2) / 5).max(1) as u32;
    let mut row = 0u32;
    while row < h {
        let batch = (h - row).min(rows_per_batch);
        let is_last = row + batch == h;
        let ndw = batch * 5 + if is_last { 10 } else { 0 };
        ring.ring.begin(mem, ndw)?;
        for dy in 0..batch {
            let addr = dst.pixel_addr(x, y + row + dy)?;
            ring.ring.write(mem, &emit::fill(addr, color, row_bytes)?)?;
        }
        if is_last {
            let mut f = [0u32; 10];
            let fnw = emit::fence(&mut f, fence_addr, fence_seq, true, false)?;
            ring.ring.write(mem, &f[..fnw])?;
        }
        ring.commit(mem, db)?;
        row += batch;
    }
    Ok(())
}

/// Copies rectangle `(sx, sy, w, h)` from `src` to `(dx, dy)` in `dst` on `SdmaRing` and signals `fence_seq`.
#[allow(clippy::too_many_arguments)]
pub fn sdma_copy_rect(
    ring: &mut SdmaRing,
    mem: &mut impl GpuMem,
    db: &mut impl Doorbells,
    dst: &Surface2d,
    dx: u32,
    dy: u32,
    src: &Surface2d,
    sx: u32,
    sy: u32,
    w: u32,
    h: u32,
    fence_addr: u64,
    fence_seq: u64,
) -> Result<(), Error> {
    if w == 0
        || h == 0
        || sx.saturating_add(w) > src.width
        || sy.saturating_add(h) > src.height
        || dx.saturating_add(w) > dst.width
        || dy.saturating_add(h) > dst.height
    {
        return Err(Error::BadArgument);
    }
    if sx == 0 && dx == 0 && w * 4 == src.pitch_bytes && w * 4 == dst.pitch_bytes {
        let s_addr = src.pixel_addr(0, sy)?;
        let d_addr = dst.pixel_addr(0, dy)?;
        let bytes = (dst.pitch_bytes as u64) * (h as u64);
        return ring.copy(mem, db, s_addr, d_addr, bytes, fence_addr, fence_seq);
    }
    let row_bytes = w * 4;
    let rows_per_batch = ((ring.ring.dwords() / 2) / 7).max(1) as u32;
    let mut row = 0u32;
    while row < h {
        let batch = (h - row).min(rows_per_batch);
        let is_last = row + batch == h;
        let ndw = batch * 7 + if is_last { 10 } else { 0 };
        ring.ring.begin(mem, ndw)?;
        for r in 0..batch {
            let s_addr = src.pixel_addr(sx, sy + row + r)?;
            let d_addr = dst.pixel_addr(dx, dy + row + r)?;
            ring.ring.write(mem, &emit::copy(s_addr, d_addr, row_bytes)?)?;
        }
        if is_last {
            let mut f = [0u32; 10];
            let fnw = emit::fence(&mut f, fence_addr, fence_seq, true, false)?;
            ring.ring.write(mem, &f[..fnw])?;
        }
        ring.commit(mem, db)?;
        row += batch;
    }
    Ok(())
}

/// Root constant block uploaded via PM4 `WRITE_DATA` for a `gfx1151` 2D compute blit/fill kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeBlitRoot {
    pub dst_addr: u64,
    pub src_addr: u64,
    pub width: u32,
    pub height: u32,
    pub dst_pitch_px: u32,
    pub src_pitch_px: u32,
    pub color: u32,
    pub op: u32,
}

impl ComputeBlitRoot {
    pub const OP_FILL: u32 = 0;
    pub const OP_COPY: u32 = 1;

    pub fn to_dwords(&self) -> [u32; 10] {
        [
            self.dst_addr as u32,
            (self.dst_addr >> 32) as u32,
            self.src_addr as u32,
            (self.src_addr >> 32) as u32,
            self.width,
            self.height,
            self.dst_pitch_px,
            self.src_pitch_px,
            self.color,
            self.op,
        ]
    }
}

/// Builds a PM4 Indirect Buffer for a `gfx1151` Wave32 8x8 compute 2D blit dispatch
/// (uploading `root` at `root_addr`, issuing `ACQUIRE_MEM`, and dispatching `groups`).
pub fn build_compute_blit_ib(
    ib_out: &mut [u32],
    gc: Segments,
    code_addr: u64,
    root_addr: u64,
    root: &ComputeBlitRoot,
) -> Result<usize, Error> {
    if root.width == 0 || root.height == 0 {
        return Err(Error::BadArgument);
    }
    let mut p = Pm4::new(ib_out);
    let table = root.to_dwords();
    p.write_mem(root_addr, &table)?;
    p.mem_sync()?;
    let ud = [root_addr as u32, (root_addr >> 32) as u32];
    let k = Dispatch {
        code: code_addr,
        // Conservative Wave32 descriptor matching `radeon_r6`: 32 VGPRs (4 blocks of 8 -> field=3), 512B LDS, 2 user SGPRs.
        rsrc: rsrc::gfx1151_wave32(32, 512, 2, 0b001, 0, true),
        threads: [8, 8, 1],
        groups: [root.width.div_ceil(8), root.height.div_ceil(8), 1],
        user_data: &ud,
        wave32: true,
    };
    compute::emit_dispatch(&mut p, gc, &k)?;
    Ok(p.len())
}

/// Uploads the IB to `ib_addr` and submits it to the MEC `ComputeQueue`, fencing `fence_seq`.
#[allow(clippy::too_many_arguments)]
pub fn submit_compute_blit(
    q: &mut ComputeQueue,
    mem: &mut impl GpuMem,
    db: &mut impl Doorbells,
    gc: Segments,
    code_addr: u64,
    root_addr: u64,
    ib_addr: u64,
    root: &ComputeBlitRoot,
    fence_addr: u64,
    fence_seq: u64,
) -> Result<usize, Error> {
    if ib_addr % 256 != 0 {
        return Err(Error::Align);
    }
    let mut ib = [0u32; 128];
    let n = build_compute_blit_ib(&mut ib, gc, code_addr, root_addr, root)?;
    for (i, &w) in ib[..n].iter().enumerate() {
        mem.write_u32(ib_addr + (i as u64) * 4, w);
    }
    q.run_ib(mem, db, ib_addr, n as u32, fence_addr, fence_seq)?;
    Ok(n)
}
