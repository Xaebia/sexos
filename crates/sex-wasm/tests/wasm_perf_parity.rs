// SPDX-License-Identifier: GPL-3.0-only
//! Bit-exact parity, malformed/OOB security invariants, and `--release` `black_box`
//! BEFORE->AFTER performance benchmarks for `sex-wasm`.

use std::collections::{BTreeMap, VecDeque};
use std::hint::black_box;
use std::time::Instant;

use sex_wasm::component_model::{
    align_to, discriminant_size, lift, lift_with_limits, lower, lower_alloc, lower_with_limits,
    BorrowHandle, CanonError, CanonLimits, CanonMemory, CanonType, CanonVal, OwnHandle,
    ResourceError, ResourceRep, ResourceTable, ResourceTypeId, MAX_CANON_DEPTH, MAX_LIST_ELEMENTS,
};
use sex_wasm::frame_fx::{FrameFxHost, FxError, FxLimits, MAX_LOG_BYTES};
use sex_wasm::layout::{LayoutError, LayoutLimits, LayoutPlugin};
use sex_wasm::peephole_opt::{optimize_peephole, PeepholeResult, PeepholeStats, WasmIrOp};
use sex_wasm::simd_threads::{
    f32_fma, f32_sqrt, AtomicLinearMemory, Trap, CANONICAL_F32_NAN_BITS, V128,
};
use sex_wasm::wasi_preview2::{
    normalize_jailed_path, DirPerms, InputStream, OpenFlags, OutputStream, PollableId, WasiClock,
    WasiCtx, WasiError, WasiPollable, WasiPreopen, WasiRandom, WallDatetime,
};
use sex_wasm::{run, Event, Grants, Guest, Host, Limits, Outcome, Refusal};

// ============================================================================
// Deterministic PRNG (SplitMix64)
// ============================================================================

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }
    fn next_v128(&mut self) -> V128 {
        let lo = self.next_u64().to_le_bytes();
        let hi = self.next_u64().to_le_bytes();
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&lo);
        out[8..16].copy_from_slice(&hi);
        V128(out)
    }
}

// ============================================================================
// Verbatim BEFORE baseline implementations (from origin/master)
// ============================================================================

mod baseline {
    use super::*;

    #[inline]
    fn canonical_f32_nan() -> f32 {
        f32::from_bits(CANONICAL_F32_NAN_BITS)
    }

    #[inline]
    fn canonicalize_f32(x: f32) -> f32 {
        if x.is_nan() {
            canonical_f32_nan()
        } else {
            x
        }
    }

    pub fn f32_sqrt_baseline(x: f32) -> f32 {
        if x.is_nan() {
            return canonical_f32_nan();
        }
        let bits = x.to_bits();
        if (bits & 0x7fff_ffff) == 0 {
            return x;
        }
        if (bits & 0x8000_0000) != 0 {
            return canonical_f32_nan();
        }
        if bits == 0x7f80_0000 {
            return x;
        }
        let mut ix = bits as i32;
        let mut m = ix >> 23;
        if m == 0 {
            m = 1;
            while (ix & 0x0080_0000) == 0 {
                ix <<= 1;
                m -= 1;
            }
        }
        m -= 127;
        ix = (ix & 0x007f_ffff) | 0x0080_0000;
        if (m & 1) != 0 {
            ix <<= 1;
        }
        m >>= 1;
        ix <<= 1;
        let mut q: i32 = 0;
        let mut s: i32 = 0;
        let mut r: i32 = 0x0100_0000;
        while r != 0 {
            let t = s + r;
            if t <= ix {
                s = t + r;
                ix -= t;
                q += r;
            }
            ix <<= 1;
            r >>= 1;
        }
        let round_bit = q & 1;
        let sticky = ix != 0;
        let mut mant = q >> 1;
        if round_bit != 0 && (sticky || (mant & 1) != 0) {
            mant += 1;
        }
        let biased_exp = m + 127;
        let out_bits = ((biased_exp << 23) + (mant - 0x0080_0000)) as u32;
        f32::from_bits(out_bits)
    }

    pub fn f32_fma_baseline(a: f32, b: f32, c: f32) -> f32 {
        if a.is_nan() || b.is_nan() || c.is_nan() {
            return canonical_f32_nan();
        }
        if a.is_infinite() || b.is_infinite() || c.is_infinite() {
            return canonicalize_f32(((a as f64) * (b as f64) + (c as f64)) as f32);
        }
        let p = (a as f64) * (b as f64);
        let cd = c as f64;
        if p == 0.0 && cd == 0.0 {
            return (p + cd) as f32;
        }
        let mut s = p + cd;
        let v = s - p;
        let err = (p - (s - v)) + (cd - v);
        if err != 0.0 && s != 0.0 && s.is_finite() {
            let bits = s.to_bits();
            if (bits & 1) == 0 {
                if (err > 0.0) == (s > 0.0) {
                    s = f64::from_bits(bits + 1);
                } else {
                    s = f64::from_bits(bits - 1);
                }
            }
        }
        canonicalize_f32(s as f32)
    }

    pub fn f32x4_sqrt_baseline(v: V128) -> V128 {
        let a = v.to_f32x4();
        V128::from_f32x4([
            f32_sqrt_baseline(a[0]),
            f32_sqrt_baseline(a[1]),
            f32_sqrt_baseline(a[2]),
            f32_sqrt_baseline(a[3]),
        ])
    }

    pub fn f32x4_fma_baseline(a: V128, b: V128, c: V128) -> V128 {
        let va = a.to_f32x4();
        let vb = b.to_f32x4();
        let vc = c.to_f32x4();
        V128::from_f32x4([
            f32_fma_baseline(va[0], vb[0], vc[0]),
            f32_fma_baseline(va[1], vb[1], vc[1]),
            f32_fma_baseline(va[2], vb[2], vc[2]),
            f32_fma_baseline(va[3], vb[3], vc[3]),
        ])
    }

    pub fn u8x16_swizzle_baseline(v: V128, indices: V128) -> V128 {
        let mut out = [0u8; 16];
        for i in 0..16 {
            let idx = indices.0[i];
            out[i] = if idx < 16 { v.0[idx as usize] } else { 0 };
        }
        V128(out)
    }

    pub fn i8x16_shuffle_baseline(a: V128, b: V128, lanes: [u8; 16]) -> V128 {
        let mut out = [0u8; 16];
        for i in 0..16 {
            let idx = lanes[i];
            out[i] = if idx < 16 {
                a.0[idx as usize]
            } else if idx < 32 {
                b.0[(idx - 16) as usize]
            } else {
                0
            };
        }
        V128(out)
    }

    pub fn u8x16_avgr_baseline(a: V128, b: V128) -> V128 {
        let mut out = [0u8; 16];
        for i in 0..16 {
            out[i] = ((a.0[i] as u16 + b.0[i] as u16 + 1) >> 1) as u8;
        }
        V128(out)
    }

    pub fn i8x16_bitmask_baseline(v: V128) -> u32 {
        let mut mask = 0u32;
        for i in 0..16 {
            mask |= (((v.0[i] >> 7) & 1) as u32) << i;
        }
        mask
    }

    pub fn i32x4_bitmask_baseline(v: V128) -> u32 {
        let lanes = v.to_u32x4();
        let mut mask = 0u32;
        for i in 0..4 {
            mask |= ((lanes[i] >> 31) & 1) << i;
        }
        mask
    }

    pub fn i16x8_q15mulr_sat_baseline(a: V128, b: V128) -> V128 {
        let va = a.to_i16x8();
        let vb = b.to_i16x8();
        let mut out = [0i16; 8];
        for i in 0..8 {
            let prod = ((va[i] as i32) * (vb[i] as i32) + 0x4000) >> 15;
            out[i] = prod.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        }
        V128::from_i16x8(out)
    }

    pub fn i32x4_dot_i16x8_s_baseline(a: V128, b: V128) -> V128 {
        let va = a.to_i16x8();
        let vb = b.to_i16x8();
        let mut out = [0i32; 4];
        for i in 0..4 {
            let p0 = (va[i * 2] as i32).wrapping_mul(vb[i * 2] as i32);
            let p1 = (va[i * 2 + 1] as i32).wrapping_mul(vb[i * 2 + 1] as i32);
            out[i] = p0.wrapping_add(p1);
        }
        V128::from_i32x4(out)
    }

    // Verbatim BTreeMap ResourceTable baseline
    #[derive(Clone, Copy)]
    enum BaseEntry {
        Own {
            ty: ResourceTypeId,
            rep: ResourceRep,
            lend_count: u32,
        },
        Borrow {
            ty: ResourceTypeId,
            rep: ResourceRep,
            owner_id: u32,
        },
    }

    pub struct BaseResourceTable {
        entries: BTreeMap<u32, BaseEntry>,
        next_id: u32,
        max_entries: usize,
    }

    impl BaseResourceTable {
        pub fn new(max_entries: usize) -> Self {
            Self {
                entries: BTreeMap::new(),
                next_id: 1,
                max_entries,
            }
        }
        fn alloc_id(&mut self) -> Result<u32, ResourceError> {
            if self.entries.len() >= self.max_entries {
                return Err(ResourceError::TableFull);
            }
            let id = self.next_id;
            self.next_id = self.next_id.checked_add(1).ok_or(ResourceError::TableFull)?;
            Ok(id)
        }
        pub fn new_own(&mut self, ty: ResourceTypeId, rep: ResourceRep) -> Result<OwnHandle, ResourceError> {
            let id = self.alloc_id()?;
            self.entries.insert(id, BaseEntry::Own { ty, rep, lend_count: 0 });
            Ok(OwnHandle { id, ty })
        }
        pub fn borrow(&mut self, own: OwnHandle) -> Result<BorrowHandle, ResourceError> {
            let (owner_ty, rep, next_lend) = match self.entries.get(&own.id) {
                Some(BaseEntry::Own { ty, rep, lend_count }) => {
                    if *ty != own.ty {
                        return Err(ResourceError::TypeMismatch { expected: own.ty, actual: *ty });
                    }
                    let next = lend_count.checked_add(1).ok_or(ResourceError::TableFull)?;
                    (*ty, *rep, next)
                }
                Some(BaseEntry::Borrow { .. }) => return Err(ResourceError::WrongHandleKind),
                None => return Err(ResourceError::InvalidHandle),
            };
            let borrow_id = self.alloc_id()?;
            if let Some(BaseEntry::Own { lend_count, .. }) = self.entries.get_mut(&own.id) {
                *lend_count = next_lend;
            }
            self.entries.insert(borrow_id, BaseEntry::Borrow { ty: owner_ty, rep, owner_id: own.id });
            Ok(BorrowHandle { id: borrow_id, ty: owner_ty })
        }
        pub fn rep_borrow(&self, borrow: BorrowHandle) -> Result<ResourceRep, ResourceError> {
            match self.entries.get(&borrow.id) {
                Some(BaseEntry::Borrow { ty, rep, .. }) => {
                    if *ty != borrow.ty {
                        return Err(ResourceError::TypeMismatch { expected: borrow.ty, actual: *ty });
                    }
                    Ok(*rep)
                }
                Some(BaseEntry::Own { .. }) => Err(ResourceError::WrongHandleKind),
                None => Err(ResourceError::InvalidHandle),
            }
        }
        pub fn drop_borrow(&mut self, borrow: BorrowHandle) -> Result<(), ResourceError> {
            let owner_id = match self.entries.get(&borrow.id) {
                Some(BaseEntry::Borrow { ty, owner_id, .. }) => {
                    if *ty != borrow.ty {
                        return Err(ResourceError::TypeMismatch { expected: borrow.ty, actual: *ty });
                    }
                    *owner_id
                }
                Some(BaseEntry::Own { .. }) => return Err(ResourceError::WrongHandleKind),
                None => return Err(ResourceError::InvalidHandle),
            };
            self.entries.remove(&borrow.id);
            if let Some(BaseEntry::Own { lend_count, .. }) = self.entries.get_mut(&owner_id) {
                *lend_count = lend_count.saturating_sub(1);
            }
            Ok(())
        }
        pub fn drop_own(&mut self, own: OwnHandle) -> Result<ResourceRep, ResourceError> {
            let rep = match self.entries.get(&own.id) {
                Some(BaseEntry::Own { ty, rep, lend_count }) => {
                    if *ty != own.ty {
                        return Err(ResourceError::TypeMismatch { expected: own.ty, actual: *ty });
                    }
                    if *lend_count > 0 {
                        return Err(ResourceError::ActiveBorrowsRemain { own_id: own.id, borrow_count: *lend_count });
                    }
                    *rep
                }
                Some(BaseEntry::Borrow { .. }) => return Err(ResourceError::WrongHandleKind),
                None => return Err(ResourceError::InvalidHandle),
            };
            self.entries.remove(&own.id);
            Ok(rep)
        }
    }

    // Verbatim Canonical ABI recursive lift/lower baseline (pre-fast-path)
    pub fn canon_align_baseline(ty: &CanonType, depth: usize, max_depth: usize) -> Result<u32, CanonError> {
        if depth > max_depth {
            return Err(CanonError::MaxDepthExceeded);
        }
        match ty {
            CanonType::Bool | CanonType::U8 | CanonType::S8 => Ok(1),
            CanonType::U16 | CanonType::S16 => Ok(2),
            CanonType::U32 | CanonType::S32 | CanonType::F32 | CanonType::Char | CanonType::String | CanonType::List(_) | CanonType::Own(_) | CanonType::Borrow(_) => Ok(4),
            CanonType::U64 | CanonType::S64 | CanonType::F64 => Ok(8),
            CanonType::Option(inner) => Ok(canon_align_baseline(inner, depth + 1, max_depth)?.max(1)),
            CanonType::Result { ok, err } => {
                let oa = match ok.as_deref() { Some(t) => canon_align_baseline(t, depth + 1, max_depth)?, None => 1 };
                let ea = match err.as_deref() { Some(t) => canon_align_baseline(t, depth + 1, max_depth)?, None => 1 };
                Ok(oa.max(ea).max(1))
            }
            CanonType::Record(fields) => {
                let mut m = 1u32;
                for f in fields {
                    m = m.max(canon_align_baseline(f, depth + 1, max_depth)?);
                }
                Ok(m)
            }
            CanonType::Variant(cases) => {
                let mut m = discriminant_size(cases.len());
                for c in cases.iter().flatten() {
                    m = m.max(canon_align_baseline(c, depth + 1, max_depth)?);
                }
                Ok(m)
            }
        }
    }

    pub fn canon_size_baseline(ty: &CanonType, depth: usize, max_depth: usize) -> Result<u32, CanonError> {
        if depth > max_depth {
            return Err(CanonError::MaxDepthExceeded);
        }
        match ty {
            CanonType::Bool | CanonType::U8 | CanonType::S8 => Ok(1),
            CanonType::U16 | CanonType::S16 => Ok(2),
            CanonType::U32 | CanonType::S32 | CanonType::F32 | CanonType::Char | CanonType::Own(_) | CanonType::Borrow(_) => Ok(4),
            CanonType::U64 | CanonType::S64 | CanonType::F64 | CanonType::String | CanonType::List(_) => Ok(8),
            CanonType::Option(inner) => {
                let align = canon_align_baseline(ty, depth, max_depth)?;
                let inner_align = canon_align_baseline(inner, depth + 1, max_depth)?;
                let payload_off = align_to(1, inner_align)?;
                let end = payload_off.checked_add(canon_size_baseline(inner, depth + 1, max_depth)?).ok_or(CanonError::ArithmeticOverflow)?;
                align_to(end, align)
            }
            CanonType::Result { ok, err } => {
                let align = canon_align_baseline(ty, depth, max_depth)?;
                let oa = match ok.as_deref() { Some(t) => canon_align_baseline(t, depth + 1, max_depth)?, None => 1 };
                let ea = match err.as_deref() { Some(t) => canon_align_baseline(t, depth + 1, max_depth)?, None => 1 };
                let payload_off = align_to(1, oa.max(ea))?;
                let os = match ok.as_deref() { Some(t) => canon_size_baseline(t, depth + 1, max_depth)?, None => 0 };
                let es = match err.as_deref() { Some(t) => canon_size_baseline(t, depth + 1, max_depth)?, None => 0 };
                let end = payload_off.checked_add(os.max(es)).ok_or(CanonError::ArithmeticOverflow)?;
                align_to(end, align)
            }
            CanonType::Record(fields) => {
                let align = canon_align_baseline(ty, depth, max_depth)?;
                let mut off = 0u32;
                for f in fields {
                    let fa = canon_align_baseline(f, depth + 1, max_depth)?;
                    let fs = canon_size_baseline(f, depth + 1, max_depth)?;
                    off = align_to(off, fa)?;
                    off = off.checked_add(fs).ok_or(CanonError::ArithmeticOverflow)?;
                }
                align_to(off, align)
            }
            CanonType::Variant(cases) => {
                let align = canon_align_baseline(ty, depth, max_depth)?;
                let disc = discriminant_size(cases.len());
                let mut pa = 1u32;
                let mut mp = 0u32;
                for c in cases.iter().flatten() {
                    pa = pa.max(canon_align_baseline(c, depth + 1, max_depth)?);
                    mp = mp.max(canon_size_baseline(c, depth + 1, max_depth)?);
                }
                let payload_off = align_to(disc, pa)?;
                let end = payload_off.checked_add(mp).ok_or(CanonError::ArithmeticOverflow)?;
                align_to(end, align)
            }
        }
    }

    pub fn lift_list_u32_baseline(mem: &CanonMemory, ptr: u32) -> Result<CanonVal, CanonError> {
        let b = mem.checked_slice(ptr, 8, 4)?;
        let data_ptr = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let count = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        let elem_ty = CanonType::U32;
        let elem_align = canon_align_baseline(&elem_ty, 1, MAX_CANON_DEPTH)?;
        let elem_size = canon_size_baseline(&elem_ty, 1, MAX_CANON_DEPTH)?;
        let total = count.checked_mul(elem_size).ok_or(CanonError::ArithmeticOverflow)?;
        let _ = mem.checked_slice(data_ptr, total, elem_align)?;
        let mut items = Vec::with_capacity((count as usize).min(1024));
        for i in 0..count {
            let ep = data_ptr + i * elem_size;
            let a = canon_align_baseline(&elem_ty, 1, MAX_CANON_DEPTH)?;
            let s = canon_size_baseline(&elem_ty, 1, MAX_CANON_DEPTH)?;
            let _ = mem.checked_slice(ep, s, a)?;
            let sl = mem.checked_slice(ep, 4, 4)?;
            items.push(CanonVal::U32(u32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])));
        }
        Ok(CanonVal::List(items))
    }

    // Verbatim WASI Preview 2 baselines
    pub fn normalize_jailed_path_baseline(rel: &str) -> Result<String, WasiError> {
        if rel.is_empty() {
            return Err(WasiError::InvalidPath);
        }
        let bytes = rel.as_bytes();
        if bytes.contains(&0) || bytes[0] == b'/' || bytes.contains(&b'\\') {
            return Err(WasiError::PathEscape);
        }
        let mut stack: Vec<&str> = Vec::new();
        for segment in rel.split('/') {
            match segment {
                "" | "." => {}
                ".." => {
                    if stack.pop().is_none() {
                        return Err(WasiError::PathEscape);
                    }
                }
                part => stack.push(part),
            }
        }
        Ok(stack.join("/"))
    }

    pub fn deque_drain_collect_baseline(buf: &mut VecDeque<u8>, take: usize) -> Vec<u8> {
        let take = take.min(buf.len());
        buf.drain(..take).collect()
    }

    // Verbatim Peephole baseline (pre-top-op dispatch)
    pub fn optimize_peephole_baseline(input: &[WasmIrOp]) -> PeepholeResult {
        let mut out = Vec::with_capacity(input.len());
        let mut stats = PeepholeStats {
            input_ops: input.len(),
            ..PeepholeStats::default()
        };
        for &op in input {
            if op == WasmIrOp::Nop {
                stats.eliminated_nops += 1;
                continue;
            }
            out.push(op);
            while reduce_tail_baseline(&mut out, &mut stats) {}
        }
        stats.output_ops = out.len();
        PeepholeResult { ops: out, stats }
    }

    fn fold_i32(a: i32, b: i32, op: WasmIrOp) -> Option<i32> {
        use WasmIrOp::*;
        Some(match op {
            I32Add => a.wrapping_add(b),
            I32Sub => a.wrapping_sub(b),
            I32Mul => a.wrapping_mul(b),
            I32And => a & b,
            I32Or => a | b,
            I32Xor => a ^ b,
            I32Shl => a.wrapping_shl((b as u32) & 31),
            I32ShrS => a.wrapping_shr((b as u32) & 31),
            I32ShrU => ((a as u32).wrapping_shr((b as u32) & 31)) as i32,
            _ => return None,
        })
    }

    fn fold_i64(a: i64, b: i64, op: WasmIrOp) -> Option<i64> {
        use WasmIrOp::*;
        Some(match op {
            I64Add => a.wrapping_add(b),
            I64Sub => a.wrapping_sub(b),
            I64Mul => a.wrapping_mul(b),
            I64And => a & b,
            I64Or => a | b,
            I64Xor => a ^ b,
            _ => return None,
        })
    }

    fn simplify_zero_base(out: &mut Vec<WasmIrOp>, stats: &mut PeepholeStats, zero_op: WasmIrOp) -> bool {
        let len = out.len();
        if len >= 3 {
            match out[len - 3] {
                op if op.is_pure_single_push() => {
                    out.truncate(len - 3);
                    out.push(zero_op);
                    stats.identity_simplifications += 1;
                    stats.folded_consts += 1;
                    return true;
                }
                WasmIrOp::LocalTee(idx) => {
                    out.truncate(len - 3);
                    out.push(WasmIrOp::LocalSet(idx));
                    out.push(zero_op);
                    stats.identity_simplifications += 1;
                    stats.folded_consts += 1;
                    stats.eliminated_drops += 1;
                    return true;
                }
                _ => {}
            }
        }
        out.truncate(len - 2);
        out.push(WasmIrOp::Drop);
        out.push(zero_op);
        stats.identity_simplifications += 1;
        stats.folded_consts += 1;
        false
    }

    fn reduce_tail_baseline(out: &mut Vec<WasmIrOp>, stats: &mut PeepholeStats) -> bool {
        use WasmIrOp::*;
        let len = out.len();
        if len < 2 {
            return false;
        }
        if out[len - 1] == Drop {
            match out[len - 2] {
                op if op.is_pure_single_push() => {
                    out.truncate(len - 2);
                    stats.eliminated_drops += 1;
                    return true;
                }
                LocalTee(idx) => {
                    out.truncate(len - 2);
                    out.push(LocalSet(idx));
                    stats.eliminated_drops += 1;
                    return true;
                }
                _ => return false,
            }
        }
        if let (LocalSet(a), LocalGet(b)) = (out[len - 2], out[len - 1]) {
            if a == b {
                out.truncate(len - 2);
                out.push(LocalTee(a));
                stats.fused_local_tees += 1;
                stats.fused_superops += 1;
                return true;
            }
        }
        if len >= 3 {
            if let (I32Const(a), I32Const(b), op) = (out[len - 3], out[len - 2], out[len - 1]) {
                if let Some(folded) = fold_i32(a, b, op) {
                    out.truncate(len - 3);
                    out.push(I32Const(folded));
                    stats.folded_consts += 1;
                    return true;
                }
            }
            if let (I64Const(a), I64Const(b), op) = (out[len - 3], out[len - 2], out[len - 1]) {
                if let Some(folded) = fold_i64(a, b, op) {
                    out.truncate(len - 3);
                    out.push(I64Const(folded));
                    stats.folded_consts += 1;
                    return true;
                }
            }
        }
        match (out[len - 2], out[len - 1]) {
            (I32Const(0), I32Add | I32Sub | I32Or | I32Xor)
            | (I32Const(1), I32Mul)
            | (I32Const(-1), I32And)
            | (I64Const(0), I64Add | I64Sub | I64Or | I64Xor)
            | (I64Const(1), I64Mul)
            | (I64Const(-1), I64And) => {
                out.truncate(len - 2);
                stats.identity_simplifications += 1;
                stats.folded_consts += 1;
                return true;
            }
            (I32Const(shift), I32Shl | I32ShrS | I32ShrU) if ((shift as u32) & 31) == 0 => {
                out.truncate(len - 2);
                stats.identity_simplifications += 1;
                stats.folded_consts += 1;
                return true;
            }
            (I32Const(0), I32Mul | I32And) => return simplify_zero_base(out, stats, I32Const(0)),
            (I64Const(0), I64Mul | I64And) => return simplify_zero_base(out, stats, I64Const(0)),
            _ => {}
        }
        if len >= 3 {
            match (out[len - 3], out[len - 2], out[len - 1]) {
                (I32Const(0), LocalGet(i), I32Add | I32Or | I32Xor)
                | (I32Const(1), LocalGet(i), I32Mul)
                | (I32Const(-1), LocalGet(i), I32And) => {
                    out.truncate(len - 3);
                    out.push(LocalGet(i));
                    stats.identity_simplifications += 1;
                    stats.folded_consts += 1;
                    return true;
                }
                (I32Const(0), LocalGet(_), I32Mul | I32And) => {
                    out.truncate(len - 3);
                    out.push(I32Const(0));
                    stats.identity_simplifications += 1;
                    stats.folded_consts += 1;
                    return true;
                }
                (I64Const(0), LocalGet(i), I64Add | I64Or | I64Xor)
                | (I64Const(1), LocalGet(i), I64Mul)
                | (I64Const(-1), LocalGet(i), I64And) => {
                    out.truncate(len - 3);
                    out.push(LocalGet(i));
                    stats.identity_simplifications += 1;
                    stats.folded_consts += 1;
                    return true;
                }
                (I64Const(0), LocalGet(_), I64Mul | I64And) => {
                    out.truncate(len - 3);
                    out.push(I64Const(0));
                    stats.identity_simplifications += 1;
                    stats.folded_consts += 1;
                    return true;
                }
                (LocalGet(a), LocalGet(b), I32Sub | I32Xor) if a == b => {
                    out.truncate(len - 3);
                    out.push(I32Const(0));
                    stats.identity_simplifications += 1;
                    stats.folded_consts += 1;
                    return true;
                }
                (LocalGet(local), I32Const(imm), I32Add)
                | (I32Const(imm), LocalGet(local), I32Add) => {
                    out.truncate(len - 3);
                    out.push(LocalAddConst { local, imm });
                    stats.fused_superops += 1;
                    return true;
                }
                (LocalGet(local), I32Const(imm), I32Sub) => {
                    out.truncate(len - 3);
                    out.push(LocalSubConst { local, imm });
                    stats.fused_superops += 1;
                    return true;
                }
                (LocalGet(local), I32Const(imm), I32Mul)
                | (I32Const(imm), LocalGet(local), I32Mul) => {
                    out.truncate(len - 3);
                    out.push(LocalMulConst { local, imm });
                    stats.fused_superops += 1;
                    return true;
                }
                (LocalAddConst { local, imm: c1 }, I32Const(c2), I32Add) => {
                    out.truncate(len - 3);
                    let sum = c1.wrapping_add(c2);
                    if sum == 0 {
                        out.push(LocalGet(local));
                        stats.identity_simplifications += 1;
                    } else {
                        out.push(LocalAddConst { local, imm: sum });
                        stats.fused_superops += 1;
                    }
                    stats.folded_consts += 1;
                    return true;
                }
                _ => {}
            }
        }
        false
    }
}

// ============================================================================
// 1. Bit-Exact Parity Tests
// ============================================================================

#[test]
fn simd_v128_bit_exact_parity() {
    let mut rng = Rng::new(0x5EED_1234_ABCD_EF01);

    // Exhaustive special float cases for f32_sqrt and f32_fma.
    let special_f32: [f32; 16] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        2.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7fc0_1234),
        f32::from_bits(0xffc0_5678),
        f32::from_bits(1),
        f32::from_bits(0x007f_ffff),
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::from_bits(0x3f80_0001),
    ];

    for &x in &special_f32 {
        assert_eq!(
            f32_sqrt(x).to_bits(),
            baseline::f32_sqrt_baseline(x).to_bits(),
            "f32_sqrt mismatch for bits={:#010x}",
            x.to_bits()
        );
    }
    for &a in &special_f32 {
        for &b in &special_f32 {
            for &c in &[0.0f32, -0.0, 1.0, -1.0, f32::INFINITY, f32::NAN] {
                assert_eq!(
                    f32_fma(a, b, c).to_bits(),
                    baseline::f32_fma_baseline(a, b, c).to_bits(),
                    "f32_fma mismatch for ({:#x}, {:#x}, {:#x})",
                    a.to_bits(),
                    b.to_bits(),
                    c.to_bits()
                );
            }
        }
    }

    // 20,000 randomized f32_sqrt & 4,096 V128 full-kernel parity sweeps.
    for _ in 0..20_000 {
        let f = f32::from_bits(rng.next_u32());
        assert_eq!(f32_sqrt(f).to_bits(), baseline::f32_sqrt_baseline(f).to_bits());
    }

    for _ in 0..4_096 {
        let a = rng.next_v128();
        let b = rng.next_v128();
        let c = rng.next_v128();

        assert_eq!(a.f32x4_sqrt(), baseline::f32x4_sqrt_baseline(a));
        assert_eq!(a.f32x4_fma(b, c), baseline::f32x4_fma_baseline(a, b, c));
        assert_eq!(a.u8x16_swizzle(b), baseline::u8x16_swizzle_baseline(a, b));
        assert_eq!(
            a.i8x16_shuffle(b, c.0),
            baseline::i8x16_shuffle_baseline(a, b, c.0)
        );
        assert_eq!(a.u8x16_avgr(b), baseline::u8x16_avgr_baseline(a, b));
        assert_eq!(a.i8x16_bitmask(), baseline::i8x16_bitmask_baseline(a));
        assert_eq!(a.i32x4_bitmask(), baseline::i32x4_bitmask_baseline(a));
        assert_eq!(
            a.i16x8_q15mulr_sat(b),
            baseline::i16x8_q15mulr_sat_baseline(a, b)
        );
        assert_eq!(
            a.i32x4_dot_i16x8_s(b),
            baseline::i32x4_dot_i16x8_s_baseline(a, b)
        );

        // Saturating & extmul & abs/neg & lane extract/replace checks.
        let ua = a.to_u8x16();
        let ub = b.to_u8x16();
        let mut exp_u8_add = [0u8; 16];
        let mut exp_u8_sub = [0u8; 16];
        let mut exp_s8_add = [0i8; 16];
        let mut exp_s8_sub = [0i8; 16];
        for i in 0..16 {
            exp_u8_add[i] = ua[i].saturating_add(ub[i]);
            exp_u8_sub[i] = ua[i].saturating_sub(ub[i]);
            exp_s8_add[i] = (ua[i] as i8).saturating_add(ub[i] as i8);
            exp_s8_sub[i] = (ua[i] as i8).saturating_sub(ub[i] as i8);
        }
        assert_eq!(a.u8x16_add_sat(b).0, exp_u8_add);
        assert_eq!(a.u8x16_sub_sat(b).0, exp_u8_sub);
        assert_eq!(a.i8x16_add_sat_s(b), V128::from_i8x16(exp_s8_add));
        assert_eq!(a.i8x16_sub_sat_s(b), V128::from_i8x16(exp_s8_sub));

        let ia16 = a.to_i16x8();
        let ib16 = b.to_i16x8();
        let ua16 = a.to_u16x8();
        let ub16 = b.to_u16x8();
        let mut exp_i16_add = [0i16; 8];
        let mut exp_i16_sub = [0i16; 8];
        let mut exp_u16_add = [0u16; 8];
        let mut exp_u16_sub = [0u16; 8];
        let mut exp_ext_ls = [0i16; 8];
        let mut exp_ext_hs = [0i16; 8];
        let mut exp_ext_lu = [0u16; 8];
        let mut exp_ext_hu = [0u16; 8];
        for i in 0..8 {
            exp_i16_add[i] = ia16[i].saturating_add(ib16[i]);
            exp_i16_sub[i] = ia16[i].saturating_sub(ib16[i]);
            exp_u16_add[i] = ua16[i].saturating_add(ub16[i]);
            exp_u16_sub[i] = ua16[i].saturating_sub(ub16[i]);
            exp_ext_ls[i] = (ua[i] as i8 as i16) * (ub[i] as i8 as i16);
            exp_ext_hs[i] = (ua[i + 8] as i8 as i16) * (ub[i + 8] as i8 as i16);
            exp_ext_lu[i] = (ua[i] as u16) * (ub[i] as u16);
            exp_ext_hu[i] = (ua[i + 8] as u16) * (ub[i + 8] as u16);
        }
        assert_eq!(a.i16x8_add_sat_s(b).to_i16x8(), exp_i16_add);
        assert_eq!(a.i16x8_sub_sat_s(b).to_i16x8(), exp_i16_sub);
        assert_eq!(a.i16x8_add_sat_u(b).to_u16x8(), exp_u16_add);
        assert_eq!(a.i16x8_sub_sat_u(b).to_u16x8(), exp_u16_sub);
        assert_eq!(a.i16x8_extmul_low_s(b).to_i16x8(), exp_ext_ls);
        assert_eq!(a.i16x8_extmul_high_s(b).to_i16x8(), exp_ext_hs);
        assert_eq!(a.i16x8_extmul_low_u(b).to_u16x8(), exp_ext_lu);
        assert_eq!(a.i16x8_extmul_high_u(b).to_u16x8(), exp_ext_hu);

        let fa = a.to_f32x4();
        let fb = b.to_f32x4();
        let check_f32 = |x: f32| if x.is_nan() { CANONICAL_F32_NAN_BITS } else { x.to_bits() };
        for i in 0..4 {
            assert_eq!(a.f32x4_add(b).to_f32x4()[i].to_bits(), check_f32(fa[i] + fb[i]));
            assert_eq!(a.f32x4_sub(b).to_f32x4()[i].to_bits(), check_f32(fa[i] - fb[i]));
            assert_eq!(a.f32x4_mul(b).to_f32x4()[i].to_bits(), check_f32(fa[i] * fb[i]));
            assert_eq!(a.f32x4_div(b).to_f32x4()[i].to_bits(), check_f32(fa[i] / fb[i]));
            assert_eq!(a.f32x4_abs().to_u32x4()[i], a.to_u32x4()[i] & 0x7fff_ffff);
            assert_eq!(a.f32x4_neg().to_u32x4()[i], a.to_u32x4()[i] ^ 0x8000_0000);
        }
    }

    // Explicitly verify q15mulr_sat boundary (-32768 * -32768 -> 32767) and negative rounding.
    let edge_a = V128::from_i16x8([i16::MIN, i16::MIN, i16::MAX, -1, -1, -32768, 1, 0]);
    let edge_b = V128::from_i16x8([i16::MIN, i16::MAX, i16::MAX, 16384, 1, 1, 16384, -32768]);
    assert_eq!(
        edge_a.i16x8_q15mulr_sat(edge_b),
        baseline::i16x8_q15mulr_sat_baseline(edge_a, edge_b)
    );
}

#[test]
fn component_model_bit_exact_parity() {
    // 1. ResourceTable randomized parity vs BTreeMap baseline (including heavy delete/rehash churn).
    let mut rng = Rng::new(0xCAFE_BABE_1337);
    let mut fast = ResourceTable::new(128);
    let mut base = baseline::BaseResourceTable::new(128);
    let mut live_owns: Vec<OwnHandle> = Vec::new();
    let mut live_borrows: Vec<BorrowHandle> = Vec::new();

    for step in 0..2_000u32 {
        match rng.next_u32() % 5 {
            0 => {
                let ty = ResourceTypeId((step % 4) + 1);
                let rep = ResourceRep(step * 7 + 3);
                let r_fast = fast.new_own(ty, rep);
                let r_base = base.new_own(ty, rep);
                assert_eq!(r_fast, r_base);
                if let Ok(h) = r_fast {
                    live_owns.push(h);
                }
            }
            1 if !live_owns.is_empty() => {
                let idx = (rng.next_u32() as usize) % live_owns.len();
                let own = live_owns[idx];
                let r_fast = fast.borrow(own);
                let r_base = base.borrow(own);
                assert_eq!(r_fast, r_base);
                if let Ok(b) = r_fast {
                    live_borrows.push(b);
                }
            }
            2 if !live_borrows.is_empty() => {
                let idx = (rng.next_u32() as usize) % live_borrows.len();
                let b = live_borrows[idx];
                assert_eq!(fast.rep_borrow(b), base.rep_borrow(b));
            }
            3 if !live_borrows.is_empty() => {
                let idx = (rng.next_u32() as usize) % live_borrows.len();
                let b = live_borrows.swap_remove(idx);
                assert_eq!(fast.drop_borrow(b), base.drop_borrow(b));
                // Stale handle check immediately after drop.
                assert_eq!(fast.rep_borrow(b), Err(ResourceError::InvalidHandle));
            }
            _ if !live_owns.is_empty() => {
                let idx = (rng.next_u32() as usize) % live_owns.len();
                let own = live_owns[idx];
                let r_fast = fast.drop_own(own);
                let r_base = base.drop_own(own);
                assert_eq!(r_fast, r_base);
                if r_fast.is_ok() {
                    live_owns.swap_remove(idx);
                    assert_eq!(fast.rep_own(own), Err(ResourceError::InvalidHandle));
                }
            }
            _ => {}
        }
    }

    // Drain remaining borrows and owns cleanly.
    for b in live_borrows {
        assert_eq!(fast.drop_borrow(b), base.drop_borrow(b));
    }
    for o in live_owns {
        assert_eq!(fast.drop_own(o), base.drop_own(o));
    }
    assert!(fast.is_empty());

    // 2. Canonical ABI parity across every primitive list, list<string>, and nested compound types.
    let mut mem = CanonMemory::new(256 * 1024);
    let prim_cases: Vec<(CanonType, CanonVal)> = vec![
        (
            CanonType::List(Box::new(CanonType::Bool)),
            CanonVal::List(vec![CanonVal::Bool(false), CanonVal::Bool(true), CanonVal::Bool(true)]),
        ),
        (
            CanonType::List(Box::new(CanonType::U8)),
            CanonVal::List((0..=255u8).map(CanonVal::U8).collect()),
        ),
        (
            CanonType::List(Box::new(CanonType::S8)),
            CanonVal::List((-128..=127i8).map(CanonVal::S8).collect()),
        ),
        (
            CanonType::List(Box::new(CanonType::U16)),
            CanonVal::List(vec![CanonVal::U16(0), CanonVal::U16(1234), CanonVal::U16(u16::MAX)]),
        ),
        (
            CanonType::List(Box::new(CanonType::S16)),
            CanonVal::List(vec![CanonVal::S16(i16::MIN), CanonVal::S16(-1), CanonVal::S16(i16::MAX)]),
        ),
        (
            CanonType::List(Box::new(CanonType::U32)),
            CanonVal::List((0..512u32).map(|i| CanonVal::U32(i.wrapping_mul(2654435761))).collect()),
        ),
        (
            CanonType::List(Box::new(CanonType::S32)),
            CanonVal::List(vec![CanonVal::S32(i32::MIN), CanonVal::S32(0), CanonVal::S32(i32::MAX)]),
        ),
        (
            CanonType::List(Box::new(CanonType::U64)),
            CanonVal::List(vec![CanonVal::U64(0), CanonVal::U64(0x0123_4567_89AB_CDEF), CanonVal::U64(u64::MAX)]),
        ),
        (
            CanonType::List(Box::new(CanonType::S64)),
            CanonVal::List(vec![CanonVal::S64(i64::MIN), CanonVal::S64(-42), CanonVal::S64(i64::MAX)]),
        ),
        (
            CanonType::List(Box::new(CanonType::F32)),
            CanonVal::List(vec![CanonVal::F32(-0.0), CanonVal::F32(1.5), CanonVal::F32(f32::INFINITY)]),
        ),
        (
            CanonType::List(Box::new(CanonType::F64)),
            CanonVal::List(vec![CanonVal::F64(-1e-100), CanonVal::F64(core::f64::consts::PI)]),
        ),
        (
            CanonType::List(Box::new(CanonType::Char)),
            CanonVal::List(vec![CanonVal::Char('A'), CanonVal::Char('é'), CanonVal::Char('🦀')]),
        ),
        (
            CanonType::List(Box::new(CanonType::Own(ResourceTypeId(7)))),
            CanonVal::List(vec![
                CanonVal::Own(OwnHandle { id: 1, ty: ResourceTypeId(7) }),
                CanonVal::Own(OwnHandle { id: 9, ty: ResourceTypeId(7) }),
            ]),
        ),
        (
            CanonType::List(Box::new(CanonType::Borrow(ResourceTypeId(9)))),
            CanonVal::List(vec![
                CanonVal::Borrow(BorrowHandle { id: 2, ty: ResourceTypeId(9) }),
                CanonVal::Borrow(BorrowHandle { id: 5, ty: ResourceTypeId(9) }),
            ]),
        ),
        (
            CanonType::List(Box::new(CanonType::String)),
            CanonVal::List(vec![
                CanonVal::String(String::new()),
                CanonVal::String(String::from("ascii")),
                CanonVal::String(String::from("héllo 🦀 world")),
            ]),
        ),
    ];

    for (ty, val) in &prim_cases {
        assert_eq!(ty.align(), baseline::canon_align_baseline(ty, 0, MAX_CANON_DEPTH).unwrap());
        assert_eq!(ty.size().unwrap(), baseline::canon_size_baseline(ty, 0, MAX_CANON_DEPTH).unwrap());
        let ptr = lower_alloc(&mut mem, ty, val).unwrap();
        let lifted = lift(&mem, ptr, ty).unwrap();
        assert_eq!(&lifted, val);
    }

    // Deeply nested Record/Option/Result/Variant size & align parity.
    let mut nested_ty = CanonType::U64;
    for i in 0..16 {
        nested_ty = match i % 4 {
            0 => CanonType::Option(Box::new(nested_ty)),
            1 => CanonType::Record(vec![CanonType::U8, nested_ty, CanonType::U16]),
            2 => CanonType::Result {
                ok: Some(Box::new(nested_ty)),
                err: Some(Box::new(CanonType::U32)),
            },
            _ => CanonType::Variant(vec![None, Some(CanonType::Bool), Some(nested_ty)]),
        };
    }
    assert_eq!(
        nested_ty.align(),
        baseline::canon_align_baseline(&nested_ty, 0, MAX_CANON_DEPTH).unwrap()
    );
    assert_eq!(
        nested_ty.size().unwrap(),
        baseline::canon_size_baseline(&nested_ty, 0, MAX_CANON_DEPTH).unwrap()
    );
}

#[test]
fn wasi_preview2_bit_exact_parity() {
    // Path normalization parity across normal, edge, multibyte, and escape inputs.
    let paths = [
        "",
        ".",
        "./",
        "..",
        "../secret",
        "a",
        "a/b/c.txt",
        "a/.hidden/..hidden/file..ext",
        "a/b/../c",
        "./a//b/./c/",
        "a/b/../../..",
        "a/b/../..",
        "/abs/path",
        "//abs",
        "a\\b",
        "a/b\0c",
        "café/naïve/../résumé.txt",
        "d1/d2/d3/d4/d5/d6/d7/d8/d9/d10/d11/d12/d13/d14/d15/d16/d17/d18/../leaf",
    ];
    for p in paths {
        assert_eq!(
            normalize_jailed_path(p),
            baseline::normalize_jailed_path_baseline(p),
            "normalize_jailed_path mismatch for {p:?}"
        );
    }

    // Ring-buffer wraparound parity on InputStream & OutputStream (forces split front/back slices).
    let mut inp = InputStream::new(16);
    let mut out = OutputStream::new(16);
    let mut ref_in: VecDeque<u8> = VecDeque::new();
    let mut ref_out: VecDeque<u8> = VecDeque::new();
    for round in 0..50u8 {
        let chunk: Vec<u8> = (0..11).map(|i| round.wrapping_mul(13).wrapping_add(i)).collect();
        let n_in = inp.push_host_bytes(&chunk);
        ref_in.extend(&chunk[..n_in]);
        let r_fast = inp.read(7).unwrap();
        let r_base = baseline::deque_drain_collect_baseline(&mut ref_in, 7);
        assert_eq!(r_fast, r_base);

        let room = out.check_write().unwrap();
        let w_len = chunk.len().min(room);
        assert_eq!(out.write(&chunk[..w_len]), Ok(w_len));
        ref_out.extend(&chunk[..w_len]);
        let d_fast = out.drain_host_bytes(7);
        let d_base = baseline::deque_drain_collect_baseline(&mut ref_out, 7);
        assert_eq!(d_fast, d_base);
    }

    // WasiRandom get_random_bytes vs fill_bytes parity for all tail lengths 0..=33.
    for len in 0..=33 {
        let mut r1 = WasiRandom::deterministic(0x1234_5678);
        let mut r2 = WasiRandom::deterministic(0x1234_5678);
        let got = r1.get_random_bytes(len).unwrap();
        let mut expected = vec![0u8; len];
        r2.fill_bytes(&mut expected).unwrap();
        assert_eq!(got, expected, "random bytes mismatch for len={len}");
    }

    // Preopen zero-alloc read_file / write_file parity.
    let mut pre = WasiPreopen::new(0, "/data", "/host/data", DirPerms::READ_WRITE);
    pre.write_file("sub/file.bin", vec![1, 2, 3, 4]).unwrap();
    assert_eq!(pre.read_file("sub/file.bin").unwrap(), &[1, 2, 3, 4]);
    assert_eq!(pre.read_file("./sub/x/../file.bin").unwrap(), &[1, 2, 3, 4]);
    pre.write_file("sub/file.bin", vec![9, 8]).unwrap();
    assert_eq!(pre.read_file("sub/file.bin").unwrap(), &[9, 8]);
}

#[test]
fn peephole_bit_exact_parity() {
    use WasmIrOp::*;
    let mut rng = Rng::new(0xBEEF_9999_0001);
    let pool: [WasmIrOp; 28] = [
        Nop,
        I32Const(0),
        I32Const(1),
        I32Const(-1),
        I32Const(7),
        I32Const(32),
        I64Const(0),
        I64Const(1),
        I64Const(-1),
        I64Const(42),
        I32Add,
        I32Sub,
        I32Mul,
        I32And,
        I32Or,
        I32Xor,
        I32Shl,
        I32ShrS,
        I32ShrU,
        I64Add,
        I64Sub,
        I64Mul,
        I64And,
        I64Or,
        I64Xor,
        Drop,
        LocalGet(0),
        LocalSet(0),
    ];

    for _ in 0..500 {
        let len = 10 + (rng.next_u32() as usize % 80);
        let mut ir = Vec::with_capacity(len);
        for _ in 0..len {
            let pick = rng.next_u32() as usize;
            let op = match pick % 32 {
                28 => LocalTee(rng.next_u32() % 3),
                29 => LocalGet(rng.next_u32() % 3),
                30 => LocalSet(rng.next_u32() % 3),
                31 => Barrier(rng.next_u32() % 5),
                i => pool[i],
            };
            ir.push(op);
        }
        let fast = optimize_peephole(&ir);
        let base = baseline::optimize_peephole_baseline(&ir);
        assert_eq!(fast, base, "peephole mismatch for ir={ir:?}");
    }
}

#[test]
fn host_bridge_and_frame_fx_parity() {
    // 1. FrameFxHost UTF-8 multibyte boundary & invalid-UTF8 log truncation parity.
    // Write 4094 'a' bytes followed by a 4-byte emoji (bytes 4094..4098):
    // must keep 4094 bytes without splitting the UTF-8 char!
    let wat_utf8_log = r#"(module
        (import "env" "log" (func $log (param i32 i32)))
        (memory (export "memory") 1)
        (data (i32.const 100) "aa")
        (data (i32.const 104) "\F0\9F\A6\80")
        (data (i32.const 112) "ok\FFbad")
        (func (export "process_frame")
            (param $in i32) (param $out i32) (param $w i32) (param $h i32) (param $p i32) (param $plen i32)
            (result i32)
            (local $i i32)
            ;; Log 2047 * 2 = 4094 bytes of 'a'
            (loop $l
                (if (i32.lt_s (local.get $i) (i32.const 2047))
                    (then
                        (call $log (i32.const 100) (i32.const 2))
                        (local.set $i (i32.add (local.get $i) (i32.const 1)))
                        (br $l)
                    )
                )
            )
            ;; 4-byte emoji cannot fit in remaining 2 bytes -> skipped cleanly
            (call $log (i32.const 104) (i32.const 4))
            ;; Valid prefix "ok" before invalid 0xFF fits into remaining 2 bytes -> "ok"
            (call $log (i32.const 112) (i32.const 6))
            ;; Copy pixel verbatim
            (i32.store (local.get $out) (i32.load (local.get $in)))
            (i32.const 0)
        )
    )"#;
    let wasm = wat::parse_str(wat_utf8_log).unwrap();
    let mut fx = FrameFxHost::new(FxLimits::default());
    fx.register_wasm("utf8_edge", 1, &wasm).unwrap();
    let mut out = [0u8; 4];
    let rep = fx
        .process_frame("utf8_edge", 1, 1, &[10, 20, 30, 40], &mut out, &[], 77)
        .unwrap();
    assert_eq!(out, [10, 20, 30, 40]);
    assert_eq!(rep.log.len(), MAX_LOG_BYTES);
    assert!(rep.log.ends_with("aaok"));

    // 2. sex_wasm::run multi-iovec + single-iovec + partial fd_read cursor parity.
    #[derive(Default)]
    struct RecHost {
        out: Vec<u8>,
        logs: Vec<Vec<u8>>,
        keys: VecDeque<Event>,
        files: BTreeMap<Vec<u8>, Vec<u8>>,
    }
    impl Host for RecHost {
        fn show(&mut self, _t: &[u8]) {}
        fn log(&mut self, line: &[u8]) {
            self.logs.push(line.to_vec());
        }
        fn console(&mut self, bytes: &[u8]) -> bool {
            self.out.extend_from_slice(bytes);
            true
        }
        fn next(&mut self) -> Event {
            self.keys.pop_front().unwrap_or(Event::Close)
        }
        fn read(&mut self, path: &[u8], out: &mut [u8]) -> Result<usize, Refusal> {
            let f = self.files.get(path).ok_or(Refusal::NotFound)?;
            let n = f.len().min(out.len());
            out[..n].copy_from_slice(&f[..n]);
            Ok(n)
        }
        fn write(&mut self, path: &[u8], data: &[u8]) -> Result<(), Refusal> {
            self.files.insert(path.to_vec(), data.to_vec());
            Ok(())
        }
    }

    // Reads a 6-byte line "hello\n" in 2-byte chunks (exercises pending cursor),
    // writes it via 2-iovec fd_write to stderr (fd=2) and 1-iovec to stdout (fd=1),
    // and writes+reads a file twice (exercises reusable path_buf).
    let wat = r#"(module
        (import "wasi_snapshot_preview1" "fd_read" (func $read (param i32 i32 i32 i32) (result i32)))
        (import "wasi_snapshot_preview1" "fd_write" (func $write (param i32 i32 i32 i32) (result i32)))
        (import "sex" "write" (func $fwrite (param i32 i32 i32 i32) (result i32)))
        (import "sex" "read" (func $fread (param i32 i32 i32 i32) (result i32)))
        (import "sex" "exit" (func $exit (param i32)))
        (memory (export "memory") 1)
        (data (i32.const 0) "a.txt")
        (func (export "_start") (local $n i32)
            ;; 3 reads of 2 bytes each into 200, 202, 204
            (i32.store (i32.const 64) (i32.const 200)) (i32.store (i32.const 68) (i32.const 2))
            (drop (call $read (i32.const 0) (i32.const 64) (i32.const 1) (i32.const 80)))
            (i32.store (i32.const 64) (i32.const 202)) (i32.store (i32.const 68) (i32.const 2))
            (drop (call $read (i32.const 0) (i32.const 64) (i32.const 1) (i32.const 80)))
            (i32.store (i32.const 64) (i32.const 204)) (i32.store (i32.const 68) (i32.const 2))
            (drop (call $read (i32.const 0) (i32.const 64) (i32.const 1) (i32.const 80)))
            ;; 2-iovec write to stderr: [200..203] + [203..206]
            (i32.store (i32.const 96) (i32.const 200)) (i32.store (i32.const 100) (i32.const 3))
            (i32.store (i32.const 104) (i32.const 203)) (i32.store (i32.const 108) (i32.const 3))
            (drop (call $write (i32.const 2) (i32.const 96) (i32.const 2) (i32.const 80)))
            ;; 1-iovec write to stdout: [200..206]
            (i32.store (i32.const 96) (i32.const 200)) (i32.store (i32.const 100) (i32.const 6))
            (drop (call $write (i32.const 1) (i32.const 96) (i32.const 1) (i32.const 80)))
            ;; write & read file twice
            (drop (call $fwrite (i32.const 0) (i32.const 5) (i32.const 200) (i32.const 6)))
            (local.set $n (call $fread (i32.const 0) (i32.const 5) (i32.const 300) (i32.const 16)))
            (if (i32.ne (local.get $n) (i32.const 6)) (then (call $exit (i32.const 90))))
            (call $exit (i32.const 0))
        )
    )"#;
    let host = RecHost {
        keys: b"hello\n".iter().map(|&c| Event::Char(c)).collect(),
        ..Default::default()
    };
    let g = Guest {
        name: b"t",
        args: &[],
        grants: Grants {
            folder: Some(b"jail".to_vec()),
            net: false,
        },
        limits: Limits::default(),
    };
    let (outcome, host) = run(&wat::parse_str(wat).unwrap(), &g, host);
    assert_eq!(outcome, Outcome::Exited(0));
    assert_eq!(host.logs, vec![b"hello".to_vec()]);
    assert_eq!(host.out, b"hello\nhello\nhello\n");
    assert_eq!(host.files.get(&b"jail/a.txt".to_vec()), Some(&b"hello\n".to_vec()));
}

// ============================================================================
// 2. Malformed, OOB & Security Invariant Tests
// ============================================================================

#[test]
fn malformed_oob_and_security_invariants() {
    // A. FrameFxHost: OOB env::log ptr, negative ptr/len, dimension overflow, fuel exhaustion.
    let wat_bad_log = r#"(module
        (import "env" "log" (func $log (param i32 i32)))
        (memory (export "memory") 1)
        (func (export "process_frame")
            (param i32 i32 i32 i32 i32 i32) (result i32)
            (call $log (i32.const -1) (i32.const 10))
            (call $log (i32.const 0) (i32.const -5))
            (call $log (i32.const 0) (i32.const 0))
            (call $log (i32.const 2147483647) (i32.const 100))
            (call $log (i32.mul (memory.size) (i32.const 65536)) (i32.const 10))
            (i32.const 0)
        )
    )"#;
    let mut fx = FrameFxHost::new(FxLimits::default());
    fx.register_wasm("bad_log", 1, &wat::parse_str(wat_bad_log).unwrap()).unwrap();
    let mut out = [0u8; 4];
    let rep = fx.process_frame("bad_log", 1, 1, &[0; 4], &mut out, &[], 0).unwrap();
    assert!(rep.log.is_empty());
    assert_eq!(
        fx.process_frame("bad_log", u32::MAX, 4, &[0; 4], &mut out, &[], 0),
        Err(FxError::FrameTooLarge)
    );
    assert_eq!(
        fx.process_frame("unknown", 1, 1, &[0; 4], &mut out, &[], 0),
        Err(FxError::InvalidModule)
    );

    // B. LayoutPlugin: OOB rect array & negative pointer & BadCount.
    let bad_layout = LayoutPlugin::new(
        &wat::parse_str(
            r#"(module (memory (export "memory") 1)
                (func (export "layout") (param i32 i32 i32) (result i32) (i32.const 65524)))"#,
        )
        .unwrap(),
        LayoutLimits::default(),
    )
    .unwrap();
    assert_eq!(bad_layout.layout(1, 100, 100), Err(LayoutError::BadResult));
    assert_eq!(bad_layout.layout(0, 100, 100), Err(LayoutError::BadCount));
    assert_eq!(bad_layout.layout(25, 100, 100), Err(LayoutError::BadCount));

    // C. Canonical ABI: OOB, unaligned, bad UTF-8, surrogate char, bad discriminant, DoS budgets.
    let mut mem = CanonMemory::new(128);
    assert!(matches!(
        lift(&mem, 1, &CanonType::U32),
        Err(CanonError::UnalignedPointer { ptr: 1, align: 4 })
    ));
    assert!(matches!(
        lift(&mem, 124, &CanonType::U64),
        Err(CanonError::UnalignedPointer { ptr: 124, align: 8 })
    ));
    assert!(matches!(
        lift(&mem, 128, &CanonType::U8),
        Err(CanonError::OutOfBounds { .. })
    ));
    // Invalid char inside primitive list fast path must still reject!
    mem.as_mut_slice()[16..20].copy_from_slice(&0xD800u32.to_le_bytes());
    mem.as_mut_slice()[8..12].copy_from_slice(&16u32.to_le_bytes());
    mem.as_mut_slice()[12..16].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        lift(&mem, 8, &CanonType::List(Box::new(CanonType::Char))),
        Err(CanonError::InvalidChar(0xD800))
    );
    // Type mismatch inside primitive list lower fast path must reject!
    assert_eq!(
        lower(
            &mut mem,
            8,
            &CanonType::List(Box::new(CanonType::U32)),
            &CanonVal::List(vec![CanonVal::U32(1), CanonVal::U8(2)]),
        ),
        Err(CanonError::TypeMismatch)
    );
    // Max depth + max values + max bytes budgets enforced identically.
    let tight = CanonLimits {
        max_depth: 2,
        max_list_elements: MAX_LIST_ELEMENTS,
        max_values: 4,
        max_bytes: 4,
    };
    assert_eq!(
        lower_with_limits(
            &mut mem,
            8,
            &CanonType::List(Box::new(CanonType::U32)),
            &CanonVal::List(vec![CanonVal::U32(1); 5]),
            tight,
        ),
        Err(CanonError::MaxElementsExceeded { count: 6, max: 4 })
    );
    assert_eq!(
        lift_with_limits(
            &mem,
            8,
            &CanonType::Option(Box::new(CanonType::Option(Box::new(CanonType::Option(
                Box::new(CanonType::U8),
            ))))),
            tight,
        ),
        Err(CanonError::MaxDepthExceeded)
    );

    // D. AtomicLinearMemory unaligned & OOB traps on all optimized RMW methods.
    let mut amem = AtomicLinearMemory::new(16);
    assert_eq!(amem.i32_atomic_rmw_add(2, 1), Err(Trap::UnalignedAtomic));
    assert_eq!(amem.i32_atomic_rmw_sub(16, 1), Err(Trap::OutOfBounds));
    assert_eq!(amem.i32_atomic_rmw_cmpxchg(usize::MAX - 2, 0, 1), Err(Trap::UnalignedAtomic));
    assert_eq!(amem.i64_atomic_rmw_cmpxchg(4, 0, 1), Err(Trap::UnalignedAtomic));
    assert_eq!(amem.i64_atomic_rmw_cmpxchg(16, 0, 1), Err(Trap::OutOfBounds));

    // E. WASI Preview 2 Collar jail open_at & poll_list invalid-handle security invariants.
    let mut pre_ro = WasiPreopen::new(0, "/ro", "/host/ro", DirPerms::READ_ONLY);
    pre_ro.seed_file("doc.txt", b"ok".to_vec()).unwrap();
    assert_eq!(
        pre_ro.open_at("../secret", OpenFlags::READ),
        Err(WasiError::PathEscape)
    );
    assert_eq!(
        pre_ro.open_at("doc.txt", OpenFlags::WRITE_CREATE),
        Err(WasiError::AccessDenied)
    );
    let wctx_sec = WasiCtx::default();
    assert_eq!(wctx_sec.poll_list(&[]), Err(WasiError::InvalidArgument));
    assert_eq!(
        wctx_sec.poll_list(&[PollableId(999)]),
        Err(WasiError::BadHandle)
    );

    // F. WASI iovec count > 1024, negative count, and partial-bad multi-iovec must return EFAULT without side effects.
    #[derive(Default)]
    struct CountingHost(usize);
    impl Host for CountingHost {
        fn show(&mut self, _t: &[u8]) {
            self.0 += 1;
        }
        fn console(&mut self, _b: &[u8]) -> bool {
            self.0 += 1;
            true
        }
    }
    let wat_bad_iov = r#"(module
        (import "wasi_snapshot_preview1" "fd_write" (func $write (param i32 i32 i32 i32) (result i32)))
        (import "sex" "exit" (func $exit (param i32)))
        (memory (export "memory") 1)
        (func (export "_start") (local $r i32)
            ;; iovec 0 is valid [0..4], iovec 1 is OOB [65535..65545]: must fail with EFAULT (21) and print nothing!
            (i32.store (i32.const 64) (i32.const 0)) (i32.store (i32.const 68) (i32.const 4))
            (i32.store (i32.const 72) (i32.const 65535)) (i32.store (i32.const 76) (i32.const 10))
            (local.set $r (call $write (i32.const 1) (i32.const 64) (i32.const 2) (i32.const 100)))
            (if (i32.ne (local.get $r) (i32.const 21)) (then (call $exit (i32.const 1))))
            ;; count = 1025 -> EFAULT (21)
            (local.set $r (call $write (i32.const 1) (i32.const 64) (i32.const 1025) (i32.const 100)))
            (if (i32.ne (local.get $r) (i32.const 21)) (then (call $exit (i32.const 2))))
            ;; count = -1 -> EFAULT (21)
            (local.set $r (call $write (i32.const 1) (i32.const 64) (i32.const -1) (i32.const 100)))
            (if (i32.ne (local.get $r) (i32.const 21)) (then (call $exit (i32.const 3))))
            (call $exit (i32.const 0))
        )
    )"#;
    let g = Guest {
        name: b"sec",
        args: &[],
        grants: Grants::default(),
        limits: Limits::default(),
    };
    let (o, h) = run(&wat::parse_str(wat_bad_iov).unwrap(), &g, CountingHost::default());
    assert_eq!(o, Outcome::Exited(0));
    assert_eq!(h.0, 0, "EFAULT write must not invoke host console/show");
}

// ============================================================================
// 3. Same-Process BEFORE -> AFTER Release Benchmarks (with black_box)
// ============================================================================

#[test]
fn wasm_release_benchmarks() {
    let mut rng = Rng::new(0x2026_1230_F00D);

    // --- Bench 1: V128 f32x4_sqrt ---
    let vecs: Vec<V128> = (0..1024)
        .map(|_| {
            V128::from_f32x4([
                f32::from_bits(rng.next_u32() & 0x7f7f_ffff),
                f32::from_bits(rng.next_u32() & 0x7f7f_ffff),
                f32::from_bits(rng.next_u32() & 0x7f7f_ffff),
                f32::from_bits(rng.next_u32() & 0x7f7f_ffff),
            ])
        })
        .collect();
    let iters_simd = 200;
    let t0 = Instant::now();
    let mut acc_b = 0u128;
    for _ in 0..iters_simd {
        for &v in &vecs {
            acc_b = acc_b.wrapping_add(baseline::f32x4_sqrt_baseline(black_box(v)).to_u128());
        }
    }
    let dt_sqrt_before = t0.elapsed().as_nanos();
    let t0 = Instant::now();
    let mut acc_a = 0u128;
    for _ in 0..iters_simd {
        for &v in &vecs {
            acc_a = acc_a.wrapping_add(black_box(v).f32x4_sqrt().to_u128());
        }
    }
    let dt_sqrt_after = t0.elapsed().as_nanos();
    assert_eq!(black_box(acc_b), black_box(acc_a));

    // --- Bench 2: V128 f32x4_fma ---
    let vecs_b: Vec<V128> = (0..1024).map(|_| rng.next_v128()).collect();
    let vecs_c: Vec<V128> = (0..1024).map(|_| rng.next_v128()).collect();
    let t0 = Instant::now();
    let mut acc_b = 0u128;
    for _ in 0..iters_simd {
        for i in 0..vecs.len() {
            acc_b = acc_b.wrapping_add(
                baseline::f32x4_fma_baseline(black_box(vecs[i]), black_box(vecs_b[i]), black_box(vecs_c[i])).to_u128(),
            );
        }
    }
    let dt_fma_before = t0.elapsed().as_nanos();
    let t0 = Instant::now();
    let mut acc_a = 0u128;
    for _ in 0..iters_simd {
        for i in 0..vecs.len() {
            acc_a = acc_a.wrapping_add(
                black_box(vecs[i])
                    .f32x4_fma(black_box(vecs_b[i]), black_box(vecs_c[i]))
                    .to_u128(),
            );
        }
    }
    let dt_fma_after = t0.elapsed().as_nanos();
    assert_eq!(black_box(acc_b), black_box(acc_a));

    // --- Bench 3: V128 byte/i16 SIMD mix (swizzle + avgr + bitmask + q15mulr_sat) ---
    let t0 = Instant::now();
    let mut acc_b = 0u64;
    for _ in 0..iters_simd {
        for i in 0..vecs.len() {
            let a = black_box(vecs[i]);
            let b = black_box(vecs_b[i]);
            let s = baseline::u8x16_swizzle_baseline(a, b);
            let g = baseline::u8x16_avgr_baseline(s, b);
            let q = baseline::i16x8_q15mulr_sat_baseline(g, a);
            acc_b = acc_b.wrapping_add(baseline::i8x16_bitmask_baseline(q) as u64);
        }
    }
    let dt_v128_before = t0.elapsed().as_nanos();
    let t0 = Instant::now();
    let mut acc_a = 0u64;
    for _ in 0..iters_simd {
        for i in 0..vecs.len() {
            let a = black_box(vecs[i]);
            let b = black_box(vecs_b[i]);
            let s = a.u8x16_swizzle(b);
            let g = s.u8x16_avgr(b);
            let q = g.i16x8_q15mulr_sat(a);
            acc_a = acc_a.wrapping_add(q.i8x16_bitmask() as u64);
        }
    }
    let dt_v128_after = t0.elapsed().as_nanos();
    assert_eq!(black_box(acc_b), black_box(acc_a));

    // --- Bench 4: ResourceTable lifecycle (512 live owns + borrow/rep/drop churn) ---
    let ty = ResourceTypeId(1);
    let t0 = Instant::now();
    let mut sum_b = 0u64;
    for _ in 0..40 {
        let mut tbl = baseline::BaseResourceTable::new(2048);
        let mut owns = Vec::with_capacity(256);
        for i in 0..256u32 {
            owns.push(tbl.new_own(ty, ResourceRep(i)).unwrap());
        }
        for &o in &owns {
            let b = tbl.borrow(black_box(o)).unwrap();
            sum_b += tbl.rep_borrow(black_box(b)).unwrap().0 as u64;
            tbl.drop_borrow(b).unwrap();
        }
        for o in owns {
            sum_b += tbl.drop_own(o).unwrap().0 as u64;
        }
    }
    let dt_rt_before = t0.elapsed().as_nanos();
    let t0 = Instant::now();
    let mut sum_a = 0u64;
    for _ in 0..40 {
        let mut tbl = ResourceTable::new(2048);
        let mut owns = Vec::with_capacity(256);
        for i in 0..256u32 {
            owns.push(tbl.new_own(ty, ResourceRep(i)).unwrap());
        }
        for &o in &owns {
            let b = tbl.borrow(black_box(o)).unwrap();
            sum_a += tbl.rep_borrow(black_box(b)).unwrap().0 as u64;
            tbl.drop_borrow(b).unwrap();
        }
        for o in owns {
            sum_a += tbl.drop_own(o).unwrap().0 as u64;
        }
    }
    let dt_rt_after = t0.elapsed().as_nanos();
    assert_eq!(black_box(sum_b), black_box(sum_a));

    // --- Bench 5: Canonical ABI list<u32> (2048 elems) lift + nested type size() ---
    let list_ty = CanonType::List(Box::new(CanonType::U32));
    let list_val = CanonVal::List((0..2048u32).map(CanonVal::U32).collect());
    let mut cmem = CanonMemory::new(64 * 1024);
    let list_ptr = lower_alloc(&mut cmem, &list_ty, &list_val).unwrap();
    let t0 = Instant::now();
    let mut cnt_b = 0usize;
    for _ in 0..200 {
        if let CanonVal::List(ref v) = baseline::lift_list_u32_baseline(black_box(&cmem), black_box(list_ptr)).unwrap() {
            cnt_b += v.len();
        }
    }
    let dt_canon_list_before = t0.elapsed().as_nanos();
    let t0 = Instant::now();
    let mut cnt_a = 0usize;
    for _ in 0..200 {
        if let CanonVal::List(ref v) = lift(black_box(&cmem), black_box(list_ptr), black_box(&list_ty)).unwrap() {
            cnt_a += v.len();
        }
    }
    let dt_canon_list_after = t0.elapsed().as_nanos();
    assert_eq!(black_box(cnt_b), black_box(cnt_a));

    let mut deep_ty = CanonType::U64;
    for _ in 0..18 {
        deep_ty = CanonType::Option(Box::new(deep_ty));
    }
    let t0 = Instant::now();
    let mut sz_b = 0u64;
    for _ in 0..200 {
        sz_b += baseline::canon_size_baseline(black_box(&deep_ty), 0, MAX_CANON_DEPTH).unwrap() as u64;
    }
    let dt_canon_size_before = t0.elapsed().as_nanos();
    let t0 = Instant::now();
    let mut sz_a = 0u64;
    for _ in 0..200 {
        sz_a += black_box(&deep_ty).size().unwrap() as u64;
    }
    let dt_canon_size_after = t0.elapsed().as_nanos();
    assert_eq!(black_box(sz_b), black_box(sz_a));

    // --- Bench 6: WASI Preview 2 InputStream bulk read & Preopen path read_file ---
    let payload = vec![0xABu8; 4096];
    let t0 = Instant::now();
    let mut bytes_b = 0usize;
    let mut dq: VecDeque<u8> = VecDeque::with_capacity(8192);
    for _ in 0..500 {
        dq.extend(black_box(payload.as_slice()));
        let out = baseline::deque_drain_collect_baseline(&mut dq, 4096);
        bytes_b += black_box(out).len();
    }
    let dt_stream_before = t0.elapsed().as_nanos();
    let t0 = Instant::now();
    let mut bytes_a = 0usize;
    let mut istream = InputStream::new(8192);
    for _ in 0..500 {
        istream.push_host_bytes(black_box(payload.as_slice()));
        let out = istream.read(4096).unwrap();
        bytes_a += black_box(out).len();
    }
    let dt_stream_after = t0.elapsed().as_nanos();
    assert_eq!(bytes_b, bytes_a);

    let mut pre = WasiPreopen::new(0, "/jail", "/host/jail", DirPerms::READ_WRITE);
    pre.seed_file("assets/shaders/main/fragment.wgsl", vec![42u8; 64]).unwrap();
    let mut base_files: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    base_files.insert(String::from("assets/shaders/main/fragment.wgsl"), vec![42u8; 64]);
    let path = "assets/shaders/main/fragment.wgsl";
    let t0 = Instant::now();
    let mut sum_pb = 0usize;
    for _ in 0..20_000 {
        let norm = baseline::normalize_jailed_path_baseline(black_box(path)).unwrap();
        let data = base_files.get(&norm).unwrap();
        sum_pb += black_box(data).len();
    }
    let dt_path_before = t0.elapsed().as_nanos();
    let t0 = Instant::now();
    let mut sum_pa = 0usize;
    for _ in 0..20_000 {
        let data = pre.read_file(black_box(path)).unwrap();
        sum_pa += black_box(data).len();
    }
    let dt_path_after = t0.elapsed().as_nanos();
    assert_eq!(sum_pb, sum_pa);

    // --- Bench 7: Peephole optimizer (2000-op realistic IR stream) ---
    let mut ir = Vec::with_capacity(2000);
    for i in 0..250 {
        ir.extend_from_slice(&[
            WasmIrOp::LocalGet(0),
            WasmIrOp::I32Const(4),
            WasmIrOp::I32Add,
            WasmIrOp::LocalSet(0),
            WasmIrOp::LocalGet(0),
            WasmIrOp::I32Const(0),
            WasmIrOp::I32Add,
            WasmIrOp::Barrier(i),
        ]);
    }
    let t0 = Instant::now();
    let mut ops_b = 0usize;
    for _ in 0..400 {
        ops_b += black_box(baseline::optimize_peephole_baseline(black_box(ir.as_slice()))).ops.len();
    }
    let dt_peep_before = t0.elapsed().as_nanos();
    let t0 = Instant::now();
    let mut ops_a = 0usize;
    for _ in 0..400 {
        ops_a += black_box(optimize_peephole(black_box(ir.as_slice()))).ops.len();
    }
    let dt_peep_after = t0.elapsed().as_nanos();
    assert_eq!(ops_b, ops_a);

    // --- Bench 8: FrameFxHost 64x64 RGBA + env::log flood ---
    let wat_fx = r#"(module
        (import "env" "log" (func $log (param i32 i32)))
        (import "env" "get_time_us" (func $now (result i64)))
        (memory (export "memory") 1)
        (data (i32.const 64) "frame_ok_log_entry_0123456789abcdef")
        (func (export "process_frame")
            (param $in i32) (param $out i32) (param $w i32) (param $h i32) (param $p i32) (param $plen i32)
            (result i32)
            (local $i i32)
            (drop (call $now))
            ;; 300 log calls (past MAX_LOG_BYTES to test bounded fast path)
            (loop $l
                (if (i32.lt_s (local.get $i) (i32.const 300))
                    (then
                        (call $log (i32.const 64) (i32.const 35))
                        (local.set $i (i32.add (local.get $i) (i32.const 1)))
                        (br $l)
                    )
                )
            )
            (memory.copy (local.get $out) (local.get $in) (i32.mul (i32.mul (local.get $w) (local.get $h)) (i32.const 4)))
            (i32.const 0)
        )
    )"#;
    let fx_wasm = wat::parse_str(wat_fx).unwrap();
    let mut fx_host = FrameFxHost::new(FxLimits::default());
    fx_host.register_wasm("fx_bench", 1, &fx_wasm).unwrap();
    let frame_in = vec![0x5Au8; 64 * 64 * 4];
    let mut frame_out = vec![0u8; 64 * 64 * 4];
    let t0 = Instant::now();
    let mut fuel_sum = 0u64;
    for frame_idx in 0..50i64 {
        let rep = fx_host
            .process_frame(
                "fx_bench",
                64,
                64,
                black_box(frame_in.as_slice()),
                black_box(frame_out.as_mut_slice()),
                &[1.0, 2.0, 3.0, 4.0],
                frame_idx * 16_666,
            )
            .unwrap();
        fuel_sum += rep.fuel_consumed;
        assert_eq!(rep.log.len(), MAX_LOG_BYTES);
    }
    let dt_fx_after = t0.elapsed().as_nanos();
    assert!(black_box(fuel_sum) > 0);
    assert_eq!(frame_out, frame_in);

    // --- Bench 9: LayoutPlugin 24-rect spiral ---
    let spiral_wasm = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("guests/layouts/spiral.wasm"),
    )
    .unwrap();
    let layout_plugin = LayoutPlugin::new(&spiral_wasm, LayoutLimits::default()).unwrap();
    let t0 = Instant::now();
    let mut rect_sum = 0i64;
    for _ in 0..100 {
        let rects = layout_plugin.layout(black_box(12), black_box(1920), black_box(1080)).unwrap();
        rect_sum += rects[0][2];
    }
    let dt_layout_after = t0.elapsed().as_nanos();
    assert!(black_box(rect_sum) > 0);

    // --- Bench 10: WasiCtx poll_list ---
    let mut wctx = WasiCtx::new(WasiClock::new(500, WallDatetime::new(0, 0)), WasiRandom::deterministic(1));
    let mut pids = Vec::new();
    for i in 0..64u64 {
        pids.push(wctx.subscribe_instant(i * 16));
    }
    pids.push(wctx.add_pollable(WasiPollable::AlwaysReady));
    let t0 = Instant::now();
    let mut ready_cnt = 0usize;
    for _ in 0..2_000 {
        ready_cnt += black_box(wctx.poll_list(black_box(pids.as_slice())).unwrap()).len();
    }
    let dt_poll_after = t0.elapsed().as_nanos();
    assert!(black_box(ready_cnt) > 0);

    let ratio = |before: u128, after: u128| -> f64 { before as f64 / after.max(1) as f64 };
    println!("=== sex-wasm --release black_box benchmarks ===");
    println!(
        "f32x4_sqrt (204.8k vecs):      BEFORE {:>9} ns -> AFTER {:>9} ns ({:.2}x)",
        dt_sqrt_before,
        dt_sqrt_after,
        ratio(dt_sqrt_before, dt_sqrt_after)
    );
    println!(
        "f32x4_fma (204.8k vecs):       BEFORE {:>9} ns -> AFTER {:>9} ns ({:.2}x)",
        dt_fma_before,
        dt_fma_after,
        ratio(dt_fma_before, dt_fma_after)
    );
    println!(
        "v128 swiz+avgr+q15+mask:       BEFORE {:>9} ns -> AFTER {:>9} ns ({:.2}x)",
        dt_v128_before,
        dt_v128_after,
        ratio(dt_v128_before, dt_v128_after)
    );
    println!(
        "ResourceTable lifecycle:       BEFORE {:>9} ns -> AFTER {:>9} ns ({:.2}x)",
        dt_rt_before,
        dt_rt_after,
        ratio(dt_rt_before, dt_rt_after)
    );
    println!(
        "CanonABI lift list<u32>(2048): BEFORE {:>9} ns -> AFTER {:>9} ns ({:.2}x)",
        dt_canon_list_before,
        dt_canon_list_after,
        ratio(dt_canon_list_before, dt_canon_list_after)
    );
    println!(
        "CanonType::size (depth 18):    BEFORE {:>9} ns -> AFTER {:>9} ns ({:.2}x)",
        dt_canon_size_before,
        dt_canon_size_after,
        ratio(dt_canon_size_before, dt_canon_size_after)
    );
    println!(
        "InputStream 4KiB bulk read:    BEFORE {:>9} ns -> AFTER {:>9} ns ({:.2}x)",
        dt_stream_before,
        dt_stream_after,
        ratio(dt_stream_before, dt_stream_after)
    );
    println!(
        "WasiPreopen zero-alloc read:   BEFORE {:>9} ns -> AFTER {:>9} ns ({:.2}x)",
        dt_path_before,
        dt_path_after,
        ratio(dt_path_before, dt_path_after)
    );
    println!(
        "Peephole opt (2000 ops x400):  BEFORE {:>9} ns -> AFTER {:>9} ns ({:.2}x)",
        dt_peep_before,
        dt_peep_after,
        ratio(dt_peep_before, dt_peep_after)
    );
    println!(
        "FrameFxHost 64x64+log (50x):   AFTER  {:>9} ns ({:.1} us/frame)",
        dt_fx_after,
        dt_fx_after as f64 / 50_000.0
    );
    println!(
        "LayoutPlugin 12-rect (100x):   AFTER  {:>9} ns ({:.1} us/call)",
        dt_layout_after,
        dt_layout_after as f64 / 100_000.0
    );
    println!(
        "WasiCtx poll_list (65x2000):   AFTER  {:>9} ns",
        dt_poll_after
    );
}
