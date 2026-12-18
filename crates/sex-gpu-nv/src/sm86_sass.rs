// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Pure `#![no_std]` zero-allocation NVIDIA Ampere SM86 (`GA10x`) SASS machine-code
//! encoder, verified kernel pack, and [`OzakiGpuDispatcher`].
//!
//! Every 128-bit instruction encoding (`[u64; 2]` / `[u8; 16]` little-endian) and
//! scoreboard control word (`hi[63:41]`) in this module is derived directly from the
//! MIT-licensed `sass_sm86.inc`, `hello_kernel.inc`, and `sm86_emu.py` reference.
//! No SM86 opcode bitfield is guessed or inferred.

use core::mem::{offset_of, size_of};

use crate::compute_ring::{ComputeSubmitRing, RingError};
use crate::ozaki_rns::{
    build_ozaki_qmd_chain, OzakiQmdChain, OzakiQmdConfig, OzakiSchedule, MAX_MODULI,
};
use crate::{wr32, wr64, Error};

/// SM86 uniform zero register (`S_URZ = 0x3f`) used in `desc[URZ]` global memory ops.
pub const SM86_URZ: u64 = 0x3f;
/// Size in bytes of one 128-bit SM86 SASS instruction.
pub const SM86_INSN_BYTES: usize = 16;
/// Required kernel alignment / padding granularity on Ampere (`S_PAD_256`).
pub const SM86_PAD_ALIGN: usize = 256;
/// Byte offset where kernel parameters begin in constant buffer 0 (`c[0x0][0x160..]`).
pub const CBUF0_PARAM_BASE: usize = 0x160;
/// Standard 768-byte (`0x300`) constant buffer 0 allocation (`0x000..0x160` driver header + args).
pub const OZAKI_CBUF0_SIZE: usize = 768;

/// Default GA10x local-memory window base written into `cbuf0[0x20]`.
pub const M2_GPU_LOCAL_MEM_WINDOW: u64 = 0x0000_7293_0000_0000;
/// Default GA10x shared-memory window base written into `cbuf0[0x18]`.
pub const M2_GPU_SHARED_MEM_WINDOW: u64 = 0x0000_7294_0000_0000;
/// Default GA10x local stack pointer offset written into `cbuf0[0x28]`.
pub const M2_LOCAL_STACK_BASE: u64 = 0x00ff_fdc0;

/// Byte length of the hardware-verified `sass_hello_kernel` (`17` instructions, `272` bytes).
pub const SMOKE_HELLO_BYTES: usize = 17 * SM86_INSN_BYTES;

/// Ampere SM86 32-bit general-purpose register (`R0..=R254`, `RZ = 255`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct Reg(pub u8);

impl Reg {
    pub const R0: Self = Self(0);
    pub const R1: Self = Self(1);
    pub const R2: Self = Self(2);
    pub const R3: Self = Self(3);
    pub const R4: Self = Self(4);
    pub const R5: Self = Self(5);
    pub const R6: Self = Self(6);
    pub const R7: Self = Self(7);
    pub const R8: Self = Self(8);
    pub const R9: Self = Self(9);
    pub const R10: Self = Self(10);
    pub const R11: Self = Self(11);
    pub const R12: Self = Self(12);
    pub const R13: Self = Self(13);
    pub const R14: Self = Self(14);
    pub const R15: Self = Self(15);
    pub const R16: Self = Self(16);
    pub const R17: Self = Self(17);
    pub const R18: Self = Self(18);
    pub const R19: Self = Self(19);
    pub const R20: Self = Self(20);
    pub const R21: Self = Self(21);
    pub const R22: Self = Self(22);
    pub const R23: Self = Self(23);
    pub const R24: Self = Self(24);
    pub const R25: Self = Self(25);
    pub const R26: Self = Self(26);
    pub const R27: Self = Self(27);
    pub const R28: Self = Self(28);
    pub const R29: Self = Self(29);
    pub const R30: Self = Self(30);
    pub const R31: Self = Self(31);
    pub const R32: Self = Self(32);
    pub const R33: Self = Self(33);
    pub const R34: Self = Self(34);
    pub const R35: Self = Self(35);
    pub const R36: Self = Self(36);
    pub const R37: Self = Self(37);
    pub const R38: Self = Self(38);
    pub const R39: Self = Self(39);
    pub const R40: Self = Self(40);
    pub const R41: Self = Self(41);
    pub const R42: Self = Self(42);
    pub const R43: Self = Self(43);
    pub const R44: Self = Self(44);
    pub const R45: Self = Self(45);
    pub const R46: Self = Self(46);
    pub const R47: Self = Self(47);
    pub const R48: Self = Self(48);
    pub const R49: Self = Self(49);
    pub const R50: Self = Self(50);
    pub const R51: Self = Self(51);
    pub const R52: Self = Self(52);
    pub const R53: Self = Self(53);
    pub const R54: Self = Self(54);
    pub const R55: Self = Self(55);
    pub const R56: Self = Self(56);
    pub const R57: Self = Self(57);
    pub const R58: Self = Self(58);
    pub const R59: Self = Self(59);
    pub const R60: Self = Self(60);
    pub const R61: Self = Self(61);
    pub const R62: Self = Self(62);
    pub const R63: Self = Self(63);
    /// Hardware zero register (`RZ = 255`).
    pub const RZ: Self = Self(255);

    #[inline]
    pub const fn new(idx: u8) -> Self {
        Self(idx)
    }

    #[inline]
    pub const fn idx(self) -> u8 {
        self.0
    }

    #[inline]
    pub const fn is_rz(self) -> bool {
        self.0 == 255
    }

    #[inline]
    pub const fn is_aligned(self, width: u8) -> bool {
        self.is_rz() || (width != 0 && self.0 % width == 0)
    }

    #[inline]
    pub const fn offset(self, delta: u8) -> Self {
        Self(self.0.wrapping_add(delta))
    }
}

/// Ampere SM86 predicate guard (`lo[15:12]`) and predicate register index (`0..=7`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct Pred(pub u8);

impl Pred {
    pub const P0: Self = Self(0);
    pub const P1: Self = Self(1);
    pub const P2: Self = Self(2);
    pub const P3: Self = Self(3);
    pub const P4: Self = Self(4);
    pub const P5: Self = Self(5);
    pub const P6: Self = Self(6);
    pub const PT: Self = Self(7);
    pub const NP0: Self = Self(8);
    pub const NP1: Self = Self(9);
    pub const NP2: Self = Self(10);
    pub const NP3: Self = Self(11);
    pub const NP4: Self = Self(12);
    pub const NP5: Self = Self(13);
    pub const NP6: Self = Self(14);
    pub const NPT: Self = Self(15);

    /// 4-bit guard value encoded into `lo[15:12]`.
    #[inline]
    pub const fn guard_bits(self) -> u8 {
        self.0 & 0x0f
    }

    /// 3-bit predicate register index (`0..=7`) used by `ISETP`/`SEL`.
    #[inline]
    pub const fn reg_idx(self) -> u8 {
        self.0 & 0x07
    }

    /// Flip the negation bit (e.g. `P0` <-> `NP0`).
    #[inline]
    pub const fn negated(self) -> Self {
        Self(self.0 ^ 0x08)
    }
}

/// Integer comparison codes for `S_ISETP_*` (`hi[14:12]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CmpOp {
    Lt = 1,
    Eq = 2,
    Le = 3,
    Gt = 4,
    Ne = 5,
    Ge = 6,
}

/// Special system registers read by `S_S2R` (`hi[15:8]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SysReg {
    LaneId = 0x00,
    TidX = 0x21,
    TidY = 0x22,
    TidZ = 0x23,
    CtaIdX = 0x25,
    CtaIdY = 0x26,
    CtaIdZ = 0x27,
}

/// Verified `LOP3` truth-table constants from `sass_sm86.inc`.
pub struct Lop3Lut;
impl Lop3Lut {
    pub const AND: u8 = 0xc0;
    pub const OR: u8 = 0xfc;
    pub const XOR: u8 = 0x3c;
}

/// Verified `PRMT` byte-extraction modes from `sass_sm86.inc`.
pub struct PrmtMode;
impl PrmtMode {
    pub const SEXT_B0: u16 = 0x8880;
    pub const SEXT_B1: u16 = 0x9991;
    pub const SEXT_B2: u16 = 0xaaa2;
    pub const SEXT_B3: u16 = 0xbbb3;
    pub const ZEXT_B0: u16 = 0x4440;
    pub const ZEXT_B1: u16 = 0x4441;
    pub const ZEXT_B2: u16 = 0x4442;
    pub const ZEXT_B3: u16 = 0x4443;
}

/// Verified `MUFU` SFU subop codes (`hi[13:10]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MufuOp {
    Cos = 0,
    Sin = 1,
    Ex2 = 2,
    Lg2 = 3,
    Rcp = 4,
    Rsq = 5,
}

/// SM86 23-bit scoreboard & stall control word encoded in `hi[63:41]`.
///
/// Bit layout (`SASS_CTRL(stall, yield, wr_bar, rd_bar, wait_mask)`):
/// - `hi[44:41]`: `stall` (`0..=15`)
/// - `hi[45]`:    `no_yield` (`1` = no-yield, `0` = yield; hardware requires `0` when `stall > 11`)
/// - `hi[48:46]`: `wr_bar` (`0..=5` barrier index, `7` = none)
/// - `hi[51:49]`: `rd_bar` (`0..=5` barrier index, `7` = none)
/// - `hi[57:52]`: `wait_mask` (6-bit barrier wait mask)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct CtrlWord(pub u64);

impl CtrlWord {
    /// Construct a control word from raw `SASS_CTRL(stall, yld, wr, rd, wt)` fields.
    #[inline]
    pub const fn new(stall: u8, yld: u8, wr_bar: u8, rd_bar: u8, wait_mask: u8) -> Self {
        let word = (((stall as u64) & 15) << 41)
            | (((yld as u64) & 1) << 45)
            | (((wr_bar as u64) & 7) << 46)
            | (((rd_bar as u64) & 7) << 49)
            | (((wait_mask as u64) & 63) << 52);
        Self(word)
    }

    /// Wrap an already-shifted `hi[63:41]` control word.
    #[inline]
    pub const fn from_raw_hi(hi_bits: u64) -> Self {
        Self(hi_bits & (0x7f_ffffu64 << 41))
    }

    /// `CTRL_ALU(stall)` = `SASS_CTRL(stall, 1, 7, 7, 0)`.
    #[inline]
    pub const fn alu(stall: u8) -> Self {
        Self::new(stall, 1, 7, 7, 0)
    }

    /// `CTRL_YLD(stall)` = `SASS_CTRL(stall, 0, 7, 7, 0)`.
    #[inline]
    pub const fn yld(stall: u8) -> Self {
        Self::new(stall, 0, 7, 7, 0)
    }

    /// `CTRL_WAIT(wait_mask, stall)` = `SASS_CTRL(stall, 1, 7, 7, wait_mask)`.
    #[inline]
    pub const fn wait(wait_mask: u8, stall: u8) -> Self {
        Self::new(stall, 1, 7, 7, wait_mask)
    }

    /// `CTRL_WAIT_YLD(wait_mask, stall)` = `SASS_CTRL(stall, 0, 7, 7, wait_mask)`.
    #[inline]
    pub const fn wait_yld(wait_mask: u8, stall: u8) -> Self {
        Self::new(stall, 0, 7, 7, wait_mask)
    }

    /// `CTRL_WR(bar, stall)` = `SASS_CTRL(stall, 1, bar, 7, 0)`.
    #[inline]
    pub const fn wr(bar: u8, stall: u8) -> Self {
        Self::new(stall, 1, bar, 7, 0)
    }

    /// `CTRL_WR_WAIT(bar, wait_mask, stall)` = `SASS_CTRL(stall, 1, bar, 7, wait_mask)`.
    #[inline]
    pub const fn wr_wait(bar: u8, wait_mask: u8, stall: u8) -> Self {
        Self::new(stall, 1, bar, 7, wait_mask)
    }

    /// `CTRL_RD(bar, stall)` = `SASS_CTRL(stall, 1, 7, bar, 0)`.
    #[inline]
    pub const fn rd(bar: u8, stall: u8) -> Self {
        Self::new(stall, 1, 7, bar, 0)
    }

    /// `CTRL_RD_WAIT(bar, wait_mask, stall)` = `SASS_CTRL(stall, 1, 7, bar, wait_mask)`.
    #[inline]
    pub const fn rd_wait(bar: u8, wait_mask: u8, stall: u8) -> Self {
        Self::new(stall, 1, 7, bar, wait_mask)
    }

    /// `CTRL_WR_RD_WAIT(wr, rd, wait_mask, stall)` = `SASS_CTRL(stall, 1, wr, rd, wait_mask)`.
    #[inline]
    pub const fn wr_rd_wait(wr: u8, rd: u8, wait_mask: u8, stall: u8) -> Self {
        Self::new(stall, 1, wr, rd, wait_mask)
    }

    #[inline]
    pub const fn bits(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn stall(self) -> u8 {
        ((self.0 >> 41) & 15) as u8
    }

    #[inline]
    pub const fn yield_flag(self) -> u8 {
        ((self.0 >> 45) & 1) as u8
    }

    #[inline]
    pub const fn wr_bar(self) -> u8 {
        ((self.0 >> 46) & 7) as u8
    }

    #[inline]
    pub const fn rd_bar(self) -> u8 {
        ((self.0 >> 49) & 7) as u8
    }

    #[inline]
    pub const fn wait_mask(self) -> u8 {
        ((self.0 >> 52) & 63) as u8
    }
}

/// 128-bit Ampere SM86 SASS instruction (`(lo, hi)` little-endian qwords).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Sm86Inst {
    pub lo: u64,
    pub hi: u64,
}

impl Sm86Inst {
    #[inline]
    pub const fn from_words(lo: u64, hi: u64) -> Self {
        Self { lo, hi }
    }

    #[inline]
    pub const fn to_words(self) -> [u64; 2] {
        [self.lo, self.hi]
    }

    #[inline]
    pub const fn to_le_bytes(self) -> [u8; 16] {
        let l = self.lo.to_le_bytes();
        let h = self.hi.to_le_bytes();
        [
            l[0], l[1], l[2], l[3], l[4], l[5], l[6], l[7], h[0], h[1], h[2], h[3], h[4], h[5],
            h[6], h[7],
        ]
    }

    #[inline]
    pub const fn from_le_bytes(bytes: &[u8; 16]) -> Self {
        let lo = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let hi = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        Self { lo, hi }
    }

    #[inline]
    const fn p(pred: Pred) -> u64 {
        (pred.guard_bits() as u64) << 12
    }

    #[inline]
    const fn r_at(reg: Reg, shift: u32) -> u64 {
        (reg.0 as u64) << shift
    }

    // -----------------------------------------------------------------------
    // 1. Control Flow, Barriers & System Registers (sass_sm86.inc Section 1)
    // -----------------------------------------------------------------------

    /// `S_NOP [ctrl]` (`lo = 0x7918`, `hi = ctrl`).
    #[inline]
    pub const fn nop(ctrl: CtrlWord) -> Self {
        Self { lo: 0x7918, hi: ctrl.0 }
    }

    /// `S_EXIT [pred, ctrl]`.
    #[inline]
    pub const fn exit(pred: Pred, ctrl: CtrlWord) -> Self {
        Self {
            lo: 0x094d | Self::p(pred),
            hi: 0x0000_0000_0380_0000 | ctrl.0,
        }
    }

    /// Leading self-branch sentinel of `S_END_KERNEL` (non-SM120: `BRA -16`).
    #[inline]
    pub const fn end_kernel_branch() -> Self {
        Self {
            lo: 0xffff_fff0_0000_7947,
            hi: 0x000f_c000_0383_ffff,
        }
    }

    /// `S_BRA rel_bytes [, pred, ctrl]`.
    /// `rel_bytes` is the signed 50-bit byte offset relative to `pc + 16`.
    #[inline]
    pub const fn bra(rel_bytes: i64, pred: Pred, ctrl: CtrlWord) -> Self {
        let rel = rel_bytes as u64;
        Self {
            lo: 0x0947 | Self::p(pred) | ((rel & 0xffff_ffff) << 32),
            hi: 0x0000_0000_0380_0000 | ((rel >> 32) & 0x3_ffff) | ctrl.0,
        }
    }

    /// `S_BAR_SYNC [ctrl]` (`BAR.SYNC 0x0`, `BAR_SYNC_DEFER = 0` on SM86).
    #[inline]
    pub const fn bar_sync(ctrl: CtrlWord) -> Self {
        Self {
            lo: 0x0000_0000_0000_7b1d,
            hi: ctrl.0,
        }
    }

    /// `S_S2R Rd, SR_*, ctrl [, pred]` (variable latency: set `wr_bar`!).
    #[inline]
    pub const fn s2r(rd: Reg, sr: SysReg, ctrl: CtrlWord, pred: Pred) -> Self {
        Self {
            lo: 0x0919 | Self::p(pred) | Self::r_at(rd, 16),
            hi: (((sr as u64) & 0xff) << 8) | ctrl.0,
        }
    }

    // -----------------------------------------------------------------------
    // 2. Data Movement & Constant Bank 0 Loads (sass_sm86.inc Section 2)
    // -----------------------------------------------------------------------

    /// `S_MOV_C0 Rd, c0_byte_off, ctrl [, pred]` (`CBUF0_ENC(off)` in `lo[53:40]`).
    #[inline]
    pub const fn mov_c0(rd: Reg, c0_byte_off: u16, ctrl: CtrlWord, pred: Pred) -> Self {
        let cbuf0_enc = (((c0_byte_off as u64) >> 2) & 0x3fff) << 40;
        Self {
            lo: 0x0624 | Self::p(pred) | Self::r_at(rd, 16) | (255u64 << 24) | cbuf0_enc,
            hi: 0x0000_0000_078e_00ff | ctrl.0,
        }
    }

    /// `S_MOV_I Rd, imm32, ctrl [, pred]`.
    #[inline]
    pub const fn mov_i(rd: Reg, imm32: u32, ctrl: CtrlWord, pred: Pred) -> Self {
        Self {
            lo: 0x0424 | Self::p(pred) | Self::r_at(rd, 16) | (255u64 << 24) | ((imm32 as u64) << 32),
            hi: 0x0000_0000_078e_00ff | ctrl.0,
        }
    }

    /// `S_MOV_R Rd, Ra, ctrl [, pred]`.
    #[inline]
    pub const fn mov_r(rd: Reg, ra: Reg, ctrl: CtrlWord, pred: Pred) -> Self {
        Self {
            lo: 0x0210 | Self::p(pred) | Self::r_at(rd, 16) | Self::r_at(ra, 24) | (255u64 << 32),
            hi: 0x0000_0000_07ff_e0ff | ctrl.0,
        }
    }

    /// `S_SEL_R Rd, Ra, Rb, Psrc, ctrl [, pred]` (`Rd = Psrc ? Ra : Rb`).
    #[inline]
    pub const fn sel_r(
        rd: Reg,
        ra: Reg,
        rb: Reg,
        psrc: Pred,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x0207 | Self::p(pred) | Self::r_at(rd, 16) | Self::r_at(ra, 24) | Self::r_at(rb, 32),
            hi: ((psrc.reg_idx() as u64) << 23) | ctrl.0,
        }
    }

    // -----------------------------------------------------------------------
    // 3. Integer ALU, Bitwise, Shifts, PRMT, DP4A & IMMA (sass_sm86.inc Sec 3)
    // -----------------------------------------------------------------------

    /// `S_IADD3_R Rd, Ra, Rb, Rc, ctrl [, pred]` (`Rd = Ra + Rb + Rc`).
    #[inline]
    pub const fn iadd3_r(
        rd: Reg,
        ra: Reg,
        rb: Reg,
        rc: Reg,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x0210 | Self::p(pred) | Self::r_at(rd, 16) | Self::r_at(ra, 24) | Self::r_at(rb, 32),
            hi: 0x0000_0000_07ff_e000 | (rc.0 as u64) | ctrl.0,
        }
    }

    /// `S_IADD3_I Rd, Ra, imm32, Rc, ctrl [, pred]` (`Rd = Ra + imm32 + Rc`).
    #[inline]
    pub const fn iadd3_i(
        rd: Reg,
        ra: Reg,
        imm32: i32,
        rc: Reg,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x0810
                | Self::p(pred)
                | Self::r_at(rd, 16)
                | Self::r_at(ra, 24)
                | (((imm32 as u32) as u64) << 32),
            hi: 0x0000_0000_07ff_e000 | (rc.0 as u64) | ctrl.0,
        }
    }

    /// `S_ISUB_R Rd, Ra, Rb, ctrl [, pred]` (`Rd = Ra - Rb`).
    #[inline]
    pub const fn isub_r(rd: Reg, ra: Reg, rb: Reg, ctrl: CtrlWord, pred: Pred) -> Self {
        Self {
            lo: 0x0210 | Self::p(pred) | Self::r_at(rd, 16) | Self::r_at(ra, 24) | (255u64 << 32),
            hi: 0x0000_0000_07ff_e800 | (rb.0 as u64) | ctrl.0,
        }
    }

    /// `S_IMAD_R Rd, Ra, Rb, Rc, ctrl [, pred]` (`Rd = Ra * Rb + Rc`, low 32 bits).
    #[inline]
    pub const fn imad_r(
        rd: Reg,
        ra: Reg,
        rb: Reg,
        rc: Reg,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x0224 | Self::p(pred) | Self::r_at(rd, 16) | Self::r_at(ra, 24) | Self::r_at(rb, 32),
            hi: 0x0000_0000_078e_0000 | (rc.0 as u64) | ctrl.0,
        }
    }

    /// `S_IMAD_I Rd, Ra, imm32, Rc, ctrl [, pred]` (`Rd = Ra * imm32 + Rc`).
    #[inline]
    pub const fn imad_i(
        rd: Reg,
        ra: Reg,
        imm32: u32,
        rc: Reg,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x0824 | Self::p(pred) | Self::r_at(rd, 16) | Self::r_at(ra, 24) | ((imm32 as u64) << 32),
            hi: 0x0000_0000_078e_0000 | (rc.0 as u64) | ctrl.0,
        }
    }

    /// `S_IMAD_WIDE_U32_I Rd64, Ra, imm32, Rc64, ctrl [, pred]` (`Rd64 = u64(Ra)*u64(imm32) + Rc64`).
    #[inline]
    pub const fn imad_wide_u32_i(
        rd64: Reg,
        ra: Reg,
        imm32: u32,
        rc64: Reg,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x0825 | Self::p(pred) | Self::r_at(rd64, 16) | Self::r_at(ra, 24) | ((imm32 as u64) << 32),
            hi: 0x0000_0000_078e_0000 | (rc64.0 as u64) | ctrl.0,
        }
    }

    /// `S_IMAD_WIDE_U32_R Rd64, Ra, Rb, Rc64, ctrl [, pred]` (`Rd64 = u64(Ra)*u64(Rb) + Rc64`).
    #[inline]
    pub const fn imad_wide_u32_r(
        rd64: Reg,
        ra: Reg,
        rb: Reg,
        rc64: Reg,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x0225 | Self::p(pred) | Self::r_at(rd64, 16) | Self::r_at(ra, 24) | Self::r_at(rb, 32),
            hi: 0x0000_0000_078e_0000 | (rc64.0 as u64) | ctrl.0,
        }
    }

    /// `S_SHF_R_U32_I Rd, Ra, shift_imm, ctrl [, pred]` (`Rd = u32(Ra) >> (shift_imm & 31)`).
    #[inline]
    pub const fn shf_r_u32_i(
        rd: Reg,
        ra: Reg,
        shift_imm: u8,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x0819
                | Self::p(pred)
                | Self::r_at(rd, 16)
                | (255u64 << 24)
                | (((shift_imm as u64) & 31) << 32),
            hi: 0x0000_0000_0001_1600 | (ra.0 as u64) | ctrl.0,
        }
    }

    /// `S_SHL_I Rd, Ra, shift_imm, ctrl [, pred]` (`S_IMAD_I Rd, Ra, (1 << shift_imm), RZ`).
    #[inline]
    pub const fn shl_i(rd: Reg, ra: Reg, shift_imm: u8, ctrl: CtrlWord, pred: Pred) -> Self {
        Self::imad_i(rd, ra, 1u32 << (shift_imm & 31), Reg::RZ, ctrl, pred)
    }

    /// `S_LOP3_I Rd, Ra, imm32, lut8, ctrl [, pred]`.
    #[inline]
    pub const fn lop3_i(
        rd: Reg,
        ra: Reg,
        imm32: u32,
        lut8: u8,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x0812 | Self::p(pred) | Self::r_at(rd, 16) | Self::r_at(ra, 24) | ((imm32 as u64) << 32),
            hi: 0x0000_0000_078e_00ff | ((lut8 as u64) << 8) | ctrl.0,
        }
    }

    /// `S_LOP3_R Rd, Ra, Rb, lut8, ctrl [, pred]`.
    #[inline]
    pub const fn lop3_r(
        rd: Reg,
        ra: Reg,
        rb: Reg,
        lut8: u8,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x0212 | Self::p(pred) | Self::r_at(rd, 16) | Self::r_at(ra, 24) | Self::r_at(rb, 32),
            hi: 0x0000_0000_078e_00ff | ((lut8 as u64) << 8) | ctrl.0,
        }
    }

    /// `S_PRMT_I Rd, Ra, mode16, Rc, ctrl [, pred]`.
    #[inline]
    pub const fn prmt_i(
        rd: Reg,
        ra: Reg,
        mode16: u16,
        rc: Reg,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x0816 | Self::p(pred) | Self::r_at(rd, 16) | Self::r_at(ra, 24) | ((mode16 as u64) << 32),
            hi: (rc.0 as u64) | ctrl.0,
        }
    }

    /// `S_IDP4A_S8 Rd, Ra, Rb, Rc, ctrl [, pred]` (4x int8 dot-product accumulate).
    #[inline]
    pub const fn idp4a_s8(
        rd: Reg,
        ra: Reg,
        rb: Reg,
        rc: Reg,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x0226 | Self::p(pred) | Self::r_at(rd, 16) | Self::r_at(ra, 24) | Self::r_at(rb, 32),
            hi: 0x0000_0000_0000_0600 | (rc.0 as u64) | ctrl.0,
        }
    }

    /// `S_IMMA_16832_S8 Rd4, Ra4, Rb2, Rc4_or_RZ, ctrl [, pred]` (Ampere Tensor Core 16x8x32 INT8).
    #[inline]
    pub const fn imma_16832_s8(
        rd4: Reg,
        ra4: Reg,
        rb2: Reg,
        rc4_or_rz: Reg,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x0237
                | Self::p(pred)
                | Self::r_at(rd4, 16)
                | Self::r_at(ra4, 24)
                | Self::r_at(rb2, 32),
            hi: 0x0000_0000_0040_5c00 | (rc4_or_rz.0 as u64) | ctrl.0,
        }
    }

    /// `S_I2IP_S8_S32_SAT Rd, Rb1, Rb0, Rold, ctrl [, pred]` (SM86 `hi[12]=1`).
    #[inline]
    pub const fn i2ip_s8_s32_sat(
        rd: Reg,
        rb1: Reg,
        rb0: Reg,
        r_old: Reg,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x0239 | Self::p(pred) | Self::r_at(rd, 16) | Self::r_at(rb1, 24) | Self::r_at(rb0, 32),
            hi: 0x0000_0000_0000_1000 | (r_old.0 as u64) | ctrl.0,
        }
    }

    /// `S_IMIN_S32_I Rd, Ra, imm32, ctrl [, pred]`.
    #[inline]
    pub const fn imin_s32_i(rd: Reg, ra: Reg, imm32: i32, ctrl: CtrlWord, pred: Pred) -> Self {
        Self {
            lo: 0x0817
                | Self::p(pred)
                | Self::r_at(rd, 16)
                | Self::r_at(ra, 24)
                | (((imm32 as u32) as u64) << 32),
            hi: 0x0000_0000_0380_0200 | ctrl.0,
        }
    }

    /// `S_IMAX_S32_I Rd, Ra, imm32, ctrl [, pred]`.
    #[inline]
    pub const fn imax_s32_i(rd: Reg, ra: Reg, imm32: i32, ctrl: CtrlWord, pred: Pred) -> Self {
        Self {
            lo: 0x0817
                | Self::p(pred)
                | Self::r_at(rd, 16)
                | Self::r_at(ra, 24)
                | (((imm32 as u32) as u64) << 32),
            hi: 0x0000_0000_0780_0200 | ctrl.0,
        }
    }

    /// `S_ISETP_U32_R cmp, Pd, Ra, Rb, ctrl [, pred]`.
    #[inline]
    pub const fn isetp_u32_r(
        cmp: CmpOp,
        pd: Pred,
        ra: Reg,
        rb: Reg,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x020c | Self::p(pred) | Self::r_at(ra, 24) | Self::r_at(rb, 32),
            hi: 0x0000_0000_03f0_0070
                | (((cmp as u64) & 7) << 12)
                | ((pd.reg_idx() as u64) << 17)
                | ctrl.0,
        }
    }

    /// `S_ISETP_U32_I cmp, Pd, Ra, imm32, ctrl [, pred]`.
    #[inline]
    pub const fn isetp_u32_i(
        cmp: CmpOp,
        pd: Pred,
        ra: Reg,
        imm32: u32,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x080c | Self::p(pred) | Self::r_at(ra, 24) | ((imm32 as u64) << 32),
            hi: 0x0000_0000_03f0_0070
                | (((cmp as u64) & 7) << 12)
                | ((pd.reg_idx() as u64) << 17)
                | ctrl.0,
        }
    }

    /// `S_ISETP_S32_R cmp, Pd, Ra, Rb, ctrl [, pred]`.
    #[inline]
    pub const fn isetp_s32_r(
        cmp: CmpOp,
        pd: Pred,
        ra: Reg,
        rb: Reg,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x020c | Self::p(pred) | Self::r_at(ra, 24) | Self::r_at(rb, 32),
            hi: 0x0000_0000_03f0_0270
                | (((cmp as u64) & 7) << 12)
                | ((pd.reg_idx() as u64) << 17)
                | ctrl.0,
        }
    }

    /// `S_ISETP_S32_I cmp, Pd, Ra, imm32, ctrl [, pred]`.
    #[inline]
    pub const fn isetp_s32_i(
        cmp: CmpOp,
        pd: Pred,
        ra: Reg,
        imm32: i32,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x080c | Self::p(pred) | Self::r_at(ra, 24) | (((imm32 as u32) as u64) << 32),
            hi: 0x0000_0000_03f0_0270
                | (((cmp as u64) & 7) << 12)
                | ((pd.reg_idx() as u64) << 17)
                | ctrl.0,
        }
    }

    // -----------------------------------------------------------------------
    // 5. Warp Shuffles (sass_sm86.inc Section 5; variable latency -> wr_bar)
    // -----------------------------------------------------------------------

    /// `S_SHFL_BFLY Rd, Ra, lane_xor_imm5, ctrl [, pred]`.
    #[inline]
    pub const fn shfl_bfly(
        rd: Reg,
        ra: Reg,
        lane_xor_imm5: u8,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x0c00_1f00_0000_0f89
                | Self::p(pred)
                | Self::r_at(rd, 16)
                | Self::r_at(ra, 24)
                | (((lane_xor_imm5 as u64) & 31) << 53),
            hi: 0x0000_0000_000e_0000 | ctrl.0,
        }
    }

    /// `S_SHFL_IDX Rd, Ra, src_lane_imm5, ctrl [, pred]`.
    #[inline]
    pub const fn shfl_idx(
        rd: Reg,
        ra: Reg,
        src_lane_imm5: u8,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x0000_1f00_0000_0f89
                | Self::p(pred)
                | Self::r_at(rd, 16)
                | Self::r_at(ra, 24)
                | (((src_lane_imm5 as u64) & 31) << 53),
            hi: 0x0000_0000_000e_0000 | ctrl.0,
        }
    }

    // -----------------------------------------------------------------------
    // 6. Global & Shared Memory Loads / Stores (sass_sm86.inc Section 6)
    // -----------------------------------------------------------------------

    #[inline]
    const fn ldg_common(
        size_code: u64,
        rd: Reg,
        ra64: Reg,
        imm24: i32,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x0981
                | Self::p(pred)
                | Self::r_at(rd, 16)
                | Self::r_at(ra64, 24)
                | (SM86_URZ << 32)
                | (((imm24 as u64) & 0x00ff_ffff) << 40),
            hi: size_code | ctrl.0,
        }
    }

    /// `S_LDG_E_S8 Rd, Ra64, imm24, ctrl [, pred]`.
    #[inline]
    pub const fn ldg_e_s8(rd: Reg, ra64: Reg, imm24: i32, ctrl: CtrlWord, pred: Pred) -> Self {
        Self::ldg_common(0x0000_0000_0c1e_1300, rd, ra64, imm24, ctrl, pred)
    }

    /// `S_LDG_E_U16 Rd, Ra64, imm24, ctrl [, pred]`.
    #[inline]
    pub const fn ldg_e_u16(rd: Reg, ra64: Reg, imm24: i32, ctrl: CtrlWord, pred: Pred) -> Self {
        Self::ldg_common(0x0000_0000_0c1e_1500, rd, ra64, imm24, ctrl, pred)
    }

    /// `S_LDG_E Rd, Ra64, imm24, ctrl [, pred]` (32-bit global load).
    #[inline]
    pub const fn ldg_e(rd: Reg, ra64: Reg, imm24: i32, ctrl: CtrlWord, pred: Pred) -> Self {
        Self::ldg_common(0x0000_0000_0c1e_1900, rd, ra64, imm24, ctrl, pred)
    }

    /// `S_LDG_E_64 Rd64, Ra64, imm24, ctrl [, pred]`.
    #[inline]
    pub const fn ldg_e_64(rd64: Reg, ra64: Reg, imm24: i32, ctrl: CtrlWord, pred: Pred) -> Self {
        Self::ldg_common(0x0000_0000_0c1e_1b00, rd64, ra64, imm24, ctrl, pred)
    }

    /// `S_LDG_E_128 Rd128, Ra64, imm24, ctrl [, pred]`.
    #[inline]
    pub const fn ldg_e_128(rd128: Reg, ra64: Reg, imm24: i32, ctrl: CtrlWord, pred: Pred) -> Self {
        Self::ldg_common(0x0000_0000_0c1e_1d00, rd128, ra64, imm24, ctrl, pred)
    }

    #[inline]
    const fn stg_common(
        size_code: u64,
        ra64: Reg,
        imm24: i32,
        rb: Reg,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x0986
                | Self::p(pred)
                | Self::r_at(ra64, 24)
                | Self::r_at(rb, 32)
                | (((imm24 as u64) & 0x00ff_ffff) << 40),
            hi: size_code | SM86_URZ | ctrl.0,
        }
    }

    /// `S_STG_E_U8 Ra64, imm24, Rb, ctrl [, pred]`.
    #[inline]
    pub const fn stg_e_u8(ra64: Reg, imm24: i32, rb: Reg, ctrl: CtrlWord, pred: Pred) -> Self {
        Self::stg_common(0x0000_0000_0c10_1100, ra64, imm24, rb, ctrl, pred)
    }

    /// `S_STG_E_U16 Ra64, imm24, Rb, ctrl [, pred]`.
    #[inline]
    pub const fn stg_e_u16(ra64: Reg, imm24: i32, rb: Reg, ctrl: CtrlWord, pred: Pred) -> Self {
        Self::stg_common(0x0000_0000_0c10_1500, ra64, imm24, rb, ctrl, pred)
    }

    /// `S_STG_E Ra64, imm24, Rb, ctrl [, pred]` (32-bit global store).
    #[inline]
    pub const fn stg_e(ra64: Reg, imm24: i32, rb: Reg, ctrl: CtrlWord, pred: Pred) -> Self {
        Self::stg_common(0x0000_0000_0c10_1900, ra64, imm24, rb, ctrl, pred)
    }

    /// `S_STG_E_64 Ra64, imm24, Rb64, ctrl [, pred]`.
    #[inline]
    pub const fn stg_e_64(ra64: Reg, imm24: i32, rb64: Reg, ctrl: CtrlWord, pred: Pred) -> Self {
        Self::stg_common(0x0000_0000_0c10_1b00, ra64, imm24, rb64, ctrl, pred)
    }

    /// `S_STG_E_128 Ra64, imm24, Rb128, ctrl [, pred]`.
    #[inline]
    pub const fn stg_e_128(
        ra64: Reg,
        imm24: i32,
        rb128: Reg,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self::stg_common(0x0000_0000_0c10_1d00, ra64, imm24, rb128, ctrl, pred)
    }

    #[inline]
    const fn lds_common(
        hi_mode: u64,
        rd: Reg,
        ra: Reg,
        imm24: i32,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x0984
                | Self::p(pred)
                | Self::r_at(rd, 16)
                | Self::r_at(ra, 24)
                | (((imm24 as u64) & 0x00ff_ffff) << 40),
            hi: hi_mode | ctrl.0,
        }
    }

    /// `S_LDS_U16 Rd, Ra, imm24, ctrl [, pred]`.
    #[inline]
    pub const fn lds_u16(rd: Reg, ra: Reg, imm24: i32, ctrl: CtrlWord, pred: Pred) -> Self {
        Self::lds_common(0x0000_0000_0000_0400, rd, ra, imm24, ctrl, pred)
    }

    /// `S_LDS Rd, Ra, imm24, ctrl [, pred]` (32-bit shared-memory load).
    #[inline]
    pub const fn lds(rd: Reg, ra: Reg, imm24: i32, ctrl: CtrlWord, pred: Pred) -> Self {
        Self::lds_common(0x0000_0000_0000_0800, rd, ra, imm24, ctrl, pred)
    }

    /// `S_LDS_128 Rd128, Ra, imm24, ctrl [, pred]`.
    #[inline]
    pub const fn lds_128(rd128: Reg, ra: Reg, imm24: i32, ctrl: CtrlWord, pred: Pred) -> Self {
        Self::lds_common(0x0000_0000_0000_0c00, rd128, ra, imm24, ctrl, pred)
    }

    #[inline]
    const fn sts_common(
        hi_mode: u64,
        ra: Reg,
        imm24: i32,
        rb: Reg,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x0388
                | Self::p(pred)
                | Self::r_at(ra, 24)
                | Self::r_at(rb, 32)
                | (((imm24 as u64) & 0x00ff_ffff) << 40),
            hi: hi_mode | ctrl.0,
        }
    }

    /// `S_STS_U16 Ra, imm24, Rb, ctrl [, pred]`.
    #[inline]
    pub const fn sts_u16(ra: Reg, imm24: i32, rb: Reg, ctrl: CtrlWord, pred: Pred) -> Self {
        Self::sts_common(0x0000_0000_0000_0400, ra, imm24, rb, ctrl, pred)
    }

    /// `S_STS Ra, imm24, Rb, ctrl [, pred]` (32-bit shared-memory store).
    #[inline]
    pub const fn sts(ra: Reg, imm24: i32, rb: Reg, ctrl: CtrlWord, pred: Pred) -> Self {
        Self::sts_common(0x0000_0000_0000_0800, ra, imm24, rb, ctrl, pred)
    }

    /// `S_STS_128 Ra, imm24, Rb128, ctrl [, pred]`.
    #[inline]
    pub const fn sts_128(ra: Reg, imm24: i32, rb128: Reg, ctrl: CtrlWord, pred: Pred) -> Self {
        Self::sts_common(0x0000_0000_0000_0c00, ra, imm24, rb128, ctrl, pred)
    }

    #[inline]
    const fn ldsm_common(
        hi_mode: u64,
        rd: Reg,
        ra: Reg,
        imm24: i32,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self {
            lo: 0x083b
                | Self::p(pred)
                | Self::r_at(rd, 16)
                | Self::r_at(ra, 24)
                | (((imm24 as u64) & 0x00ff_ffff) << 40),
            hi: hi_mode | ctrl.0,
        }
    }

    /// `S_LDSM_16_M88_2 Rd2, Ra, imm24, ctrl [, pred]`.
    #[inline]
    pub const fn ldsm_16_m88_2(rd2: Reg, ra: Reg, imm24: i32, ctrl: CtrlWord, pred: Pred) -> Self {
        Self::ldsm_common(0x0000_0000_0000_0100, rd2, ra, imm24, ctrl, pred)
    }

    /// `S_LDSM_16_M88_4 Rd4, Ra, imm24, ctrl [, pred]`.
    #[inline]
    pub const fn ldsm_16_m88_4(rd4: Reg, ra: Reg, imm24: i32, ctrl: CtrlWord, pred: Pred) -> Self {
        Self::ldsm_common(0x0000_0000_0000_0200, rd4, ra, imm24, ctrl, pred)
    }

    /// `S_LDSM_16_MT88_2 Rd2, Ra, imm24, ctrl [, pred]`.
    #[inline]
    pub const fn ldsm_16_mt88_2(
        rd2: Reg,
        ra: Reg,
        imm24: i32,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self::ldsm_common(0x0000_0000_0000_4100, rd2, ra, imm24, ctrl, pred)
    }

    /// `S_LDSM_16_MT88_4 Rd4, Ra, imm24, ctrl [, pred]`.
    #[inline]
    pub const fn ldsm_16_mt88_4(
        rd4: Reg,
        ra: Reg,
        imm24: i32,
        ctrl: CtrlWord,
        pred: Pred,
    ) -> Self {
        Self::ldsm_common(0x0000_0000_0000_4200, rd4, ra, imm24, ctrl, pred)
    }
}

/// Zero-alloc fixed-capacity SM86 SASS instruction emitter (`MAX_WORDS` 128-bit slots).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelEmitter<const MAX_WORDS: usize> {
    slots: [[u8; SM86_INSN_BYTES]; MAX_WORDS],
    len: usize,
}

impl<const MAX_WORDS: usize> Default for KernelEmitter<MAX_WORDS> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const MAX_WORDS: usize> KernelEmitter<MAX_WORDS> {
    /// Create an empty emitter holding up to `MAX_WORDS` 128-bit SM86 instructions.
    pub const fn new() -> Self {
        Self {
            slots: [[0u8; SM86_INSN_BYTES]; MAX_WORDS],
            len: 0,
        }
    }

    /// Number of 128-bit instructions emitted so far.
    #[inline]
    pub const fn insn_count(&self) -> usize {
        self.len
    }

    /// Current emitted code byte offset (`insn_count() * 16`).
    #[inline]
    pub const fn byte_len(&self) -> usize {
        self.len * SM86_INSN_BYTES
    }

    /// Remaining capacity in 128-bit instructions.
    #[inline]
    pub const fn remaining_words(&self) -> usize {
        MAX_WORDS - self.len
    }

    /// Instruction prefetch size rounded up to 256-byte chunks (`>= 256`).
    #[inline]
    pub const fn prefetch_bytes(&self) -> u32 {
        let b = self.byte_len();
        if b == 0 {
            SM86_PAD_ALIGN as u32
        } else {
            ((b + SM86_PAD_ALIGN - 1) & !(SM86_PAD_ALIGN - 1)) as u32
        }
    }

    /// Emit one 128-bit SM86 instruction and return its byte offset.
    pub fn emit(&mut self, inst: Sm86Inst) -> Result<usize, Error> {
        if self.len >= MAX_WORDS {
            return Err(Error::BufferTooSmall {
                need: (self.len + 1) * SM86_INSN_BYTES,
                have: MAX_WORDS * SM86_INSN_BYTES,
            });
        }
        let off = self.len * SM86_INSN_BYTES;
        self.slots[self.len] = inst.to_le_bytes();
        self.len += 1;
        Ok(off)
    }

    /// Emit a slice of SM86 instructions sequentially.
    pub fn emit_slice(&mut self, insts: &[Sm86Inst]) -> Result<usize, Error> {
        let start = self.byte_len();
        if self.len + insts.len() > MAX_WORDS {
            return Err(Error::BufferTooSmall {
                need: (self.len + insts.len()) * SM86_INSN_BYTES,
                have: MAX_WORDS * SM86_INSN_BYTES,
            });
        }
        for &inst in insts {
            self.slots[self.len] = inst.to_le_bytes();
            self.len += 1;
        }
        Ok(start)
    }

    /// Emit a placeholder `S_BRA` instruction and return its byte offset for later patching.
    pub fn emit_bra_placeholder(&mut self, pred: Pred, ctrl: CtrlWord) -> Result<usize, Error> {
        self.emit(Sm86Inst::bra(0, pred, ctrl))
    }

    /// Emit a backward/known `S_BRA` targeting `target_byte_off`.
    pub fn emit_bra_to(
        &mut self,
        target_byte_off: usize,
        pred: Pred,
        ctrl: CtrlWord,
    ) -> Result<usize, Error> {
        let pc = self.byte_len();
        if (target_byte_off & 0xf) != 0 {
            return Err(Error::Gsp("sm86_sass: branch target must be 16-byte aligned"));
        }
        let rel = (target_byte_off as i64) - ((pc + SM86_INSN_BYTES) as i64);
        self.emit(Sm86Inst::bra(rel, pred, ctrl))
    }

    /// Patch a previously emitted `S_BRA` at `bra_byte_off` to jump to `target_byte_off`.
    pub fn patch_bra(
        &mut self,
        bra_byte_off: usize,
        target_byte_off: usize,
        pred: Pred,
        ctrl: CtrlWord,
    ) -> Result<(), Error> {
        if (bra_byte_off & 0xf) != 0 || (target_byte_off & 0xf) != 0 {
            return Err(Error::Gsp("sm86_sass: branch offsets must be 16-byte aligned"));
        }
        let idx = bra_byte_off / SM86_INSN_BYTES;
        if idx >= self.len {
            return Err(Error::Gsp("sm86_sass: branch patch index out of range"));
        }
        let rel = (target_byte_off as i64) - ((bra_byte_off + SM86_INSN_BYTES) as i64);
        self.slots[idx] = Sm86Inst::bra(rel, pred, ctrl).to_le_bytes();
        Ok(())
    }

    /// Emit `S_END_KERNEL` (1 self-branch sentinel + 8 `S_NOP CTRL_YLD(0)` prefetcher pads).
    pub fn end_kernel(&mut self) -> Result<(), Error> {
        self.emit(Sm86Inst::end_kernel_branch())?;
        for _ in 0..8 {
            self.emit(Sm86Inst::nop(CtrlWord::yld(0)))?;
        }
        Ok(())
    }

    /// Pad emitted code up to the next 256-byte boundary with `S_NOP CTRL_YLD(0)` (`S_PAD_256`).
    pub fn pad_256(&mut self) -> Result<(), Error> {
        while (self.byte_len() & (SM86_PAD_ALIGN - 1)) != 0 {
            self.emit(Sm86Inst::nop(CtrlWord::yld(0)))?;
        }
        Ok(())
    }

    /// Read back emitted instruction `idx` (`0..insn_count()`).
    pub fn insn(&self, idx: usize) -> Option<Sm86Inst> {
        if idx < self.len {
            Some(Sm86Inst::from_le_bytes(&self.slots[idx]))
        } else {
            None
        }
    }

    /// Contiguous little-endian byte slice of all emitted instructions.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.slots[..self.len].as_flattened()
    }

    /// Copy emitted SASS bytes into `dst`, returning bytes written.
    pub fn copy_into(&self, dst: &mut [u8]) -> Result<usize, Error> {
        let bytes = self.as_bytes();
        if dst.len() < bytes.len() {
            return Err(Error::BufferTooSmall {
                need: bytes.len(),
                have: dst.len(),
            });
        }
        dst[..bytes.len()].copy_from_slice(bytes);
        Ok(bytes.len())
    }
}

// ===========================================================================
// Constant Buffer 0 (`c[0x0]`) Payloads & Barrett Reduction Constants
// ===========================================================================

/// Constant buffer 0 layout for [`emit_smoke_hello_kernel`].
///
/// - `c0[0x160]`: `u64 out_va`
/// - `c0[0x168]`: `u32 add_const`
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmokeHelloConstBuf0 {
    pub rsvd0: [u8; 0x18],
    pub shared_mem_window: u64,
    pub local_mem_window: u64,
    pub local_stack_base: u64,
    pub rsvd1: [u8; 0x130],
    pub out_va: u64,
    pub add_const: u32,
    pub tail: [u8; 0x194],
}

const _: () = assert!(size_of::<SmokeHelloConstBuf0>() == OZAKI_CBUF0_SIZE);
const _: () = assert!(offset_of!(SmokeHelloConstBuf0, out_va) == 0x160);
const _: () = assert!(offset_of!(SmokeHelloConstBuf0, add_const) == 0x168);

impl SmokeHelloConstBuf0 {
    pub const fn new(out_va: u64, add_const: u32) -> Self {
        Self {
            rsvd0: [0u8; 0x18],
            shared_mem_window: M2_GPU_SHARED_MEM_WINDOW,
            local_mem_window: M2_GPU_LOCAL_MEM_WINDOW,
            local_stack_base: M2_LOCAL_STACK_BASE,
            rsvd1: [0u8; 0x130],
            out_va,
            add_const,
            tail: [0u8; 0x194],
        }
    }

    pub fn write_into(&self, dst: &mut [u8]) -> Result<usize, Error> {
        if dst.len() < OZAKI_CBUF0_SIZE {
            return Err(Error::BufferTooSmall {
                need: OZAKI_CBUF0_SIZE,
                have: dst.len(),
            });
        }
        dst[..OZAKI_CBUF0_SIZE].fill(0);
        wr64(dst, 0x18, self.shared_mem_window);
        wr64(dst, 0x20, self.local_mem_window);
        wr64(dst, 0x28, self.local_stack_base);
        wr64(dst, 0x160, self.out_va);
        wr32(dst, 0x168, self.add_const);
        Ok(OZAKI_CBUF0_SIZE)
    }
}

/// Kernel parameter block placed at `c[0x0][0x160..]` for the SM86 Ozaki INT8 modular
/// GEMM kernels ([`emit_ozaki_int8_gemm_kernel`] and [`emit_ozaki_imma_gemm_kernel`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OzakiKernelParams {
    /// `0x160`: 49-bit GPU VA of `A_slice[M, K]` (`i8` row-major).
    pub a_slice_va: u64,
    /// `0x168`: 49-bit GPU VA of `B_slice[K, N]` (`i8` row-major).
    pub b_slice_va: u64,
    /// `0x170`: 49-bit GPU VA of `C_slice[M, N]` (`i8` row-major centered residue output).
    pub c_slice_va: u64,
    /// `0x178`: `M` (rows of `A` and `C`).
    pub m: u32,
    /// `0x17c`: `N` (columns of `B` and `C`).
    pub n: u32,
    /// `0x180`: `K` (inner reduction dimension).
    pub k: u32,
    /// `0x184`: RNS modulus `m_i in 2..=255`.
    pub modulus: u32,
    /// `0x188`: Exact Barrett reciprocal `ceil(2^(31 + l) / m_i)` for `x in 0..=2^31`.
    pub magic_recip: u32,
    /// `0x18c`: Exact post-shift multiplier `1 << (8 - l)` where `l = ceil(log2(m_i))`.
    pub post_mul: u32,
    /// `0x190`: Centered-residue threshold `m_i / 2`.
    pub half_modulus: u32,
    /// `0x194`: Zero-based slice index within the active `OzakiSchedule`.
    pub slice_idx: u32,
}

/// Complete 768-byte (`0x300`) `c[0x0]` constant buffer for one Ozaki RNS slice launch.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OzakiConstBuf0 {
    pub rsvd0: [u8; 0x18],
    pub shared_mem_window: u64,
    pub local_mem_window: u64,
    pub local_stack_base: u64,
    pub rsvd1: [u8; 0x130],
    pub params: OzakiKernelParams,
    pub tail: [u8; 0x168],
}

const _: () = assert!(size_of::<OzakiKernelParams>() == 56);
const _: () = assert!(size_of::<OzakiConstBuf0>() == OZAKI_CBUF0_SIZE);
const _: () = assert!(offset_of!(OzakiConstBuf0, shared_mem_window) == 0x18);
const _: () = assert!(offset_of!(OzakiConstBuf0, local_mem_window) == 0x20);
const _: () = assert!(offset_of!(OzakiConstBuf0, local_stack_base) == 0x28);
const _: () = assert!(offset_of!(OzakiConstBuf0, params) == CBUF0_PARAM_BASE);
const _: () = assert!(offset_of!(OzakiKernelParams, a_slice_va) == 0x00);
const _: () = assert!(offset_of!(OzakiKernelParams, b_slice_va) == 0x08);
const _: () = assert!(offset_of!(OzakiKernelParams, c_slice_va) == 0x10);
const _: () = assert!(offset_of!(OzakiKernelParams, m) == 0x18);
const _: () = assert!(offset_of!(OzakiKernelParams, n) == 0x1c);
const _: () = assert!(offset_of!(OzakiKernelParams, k) == 0x20);
const _: () = assert!(offset_of!(OzakiKernelParams, modulus) == 0x24);
const _: () = assert!(offset_of!(OzakiKernelParams, magic_recip) == 0x28);
const _: () = assert!(offset_of!(OzakiKernelParams, post_mul) == 0x2c);
const _: () = assert!(offset_of!(OzakiKernelParams, half_modulus) == 0x30);
const _: () = assert!(offset_of!(OzakiKernelParams, slice_idx) == 0x34);

/// Compute exact unsigned division magic `(magic_recip, post_mul)` for `modulus in 2..=255`.
///
/// For every `x in 0..=2^31`, `floor(x / modulus)` equals:
/// `(((x as u64 * magic_recip as u64) >> 32) * (post_mul as u64)) >> 7`
/// with zero branches and zero integer division instructions on SM86.
#[inline]
pub const fn barrett_magic_for_modulus(modulus: u8) -> Result<(u32, u32), Error> {
    if modulus < 2 {
        return Err(Error::Gsp("sm86_sass: modulus must be >= 2"));
    }
    let m64 = modulus as u64;
    let l: u32 = 32 - ((modulus as u32) - 1).leading_zeros();
    let numer: u64 = 1u64 << (31 + l);
    let magic: u64 = (numer + m64 - 1) / m64;
    let post_mul: u32 = 1u32 << (8 - l);
    Ok((magic as u32, post_mul))
}

impl OzakiConstBuf0 {
    /// Construct a slice constant buffer with exact precomputed Barrett constants.
    #[allow(clippy::too_many_arguments)]
    pub const fn new_for_slice(
        a_slice_va: u64,
        b_slice_va: u64,
        c_slice_va: u64,
        m: u32,
        n: u32,
        k: u32,
        modulus: u8,
        slice_idx: u32,
    ) -> Result<Self, Error> {
        let (magic_recip, post_mul) = match barrett_magic_for_modulus(modulus) {
            Ok(pair) => pair,
            Err(e) => return Err(e),
        };
        Ok(Self {
            rsvd0: [0u8; 0x18],
            shared_mem_window: M2_GPU_SHARED_MEM_WINDOW,
            local_mem_window: M2_GPU_LOCAL_MEM_WINDOW,
            local_stack_base: M2_LOCAL_STACK_BASE,
            rsvd1: [0u8; 0x130],
            params: OzakiKernelParams {
                a_slice_va,
                b_slice_va,
                c_slice_va,
                m,
                n,
                k,
                modulus: modulus as u32,
                magic_recip,
                post_mul,
                half_modulus: (modulus as u32) / 2,
                slice_idx,
            },
            tail: [0u8; 0x168],
        })
    }

    /// Serialize this 768-byte constant buffer in little-endian order into `dst`.
    pub fn write_into(&self, dst: &mut [u8]) -> Result<usize, Error> {
        if dst.len() < OZAKI_CBUF0_SIZE {
            return Err(Error::BufferTooSmall {
                need: OZAKI_CBUF0_SIZE,
                have: dst.len(),
            });
        }
        dst[..OZAKI_CBUF0_SIZE].fill(0);
        wr64(dst, 0x18, self.shared_mem_window);
        wr64(dst, 0x20, self.local_mem_window);
        wr64(dst, 0x28, self.local_stack_base);
        wr64(dst, 0x160, self.params.a_slice_va);
        wr64(dst, 0x168, self.params.b_slice_va);
        wr64(dst, 0x170, self.params.c_slice_va);
        wr32(dst, 0x178, self.params.m);
        wr32(dst, 0x17c, self.params.n);
        wr32(dst, 0x180, self.params.k);
        wr32(dst, 0x184, self.params.modulus);
        wr32(dst, 0x188, self.params.magic_recip);
        wr32(dst, 0x18c, self.params.post_mul);
        wr32(dst, 0x190, self.params.half_modulus);
        wr32(dst, 0x194, self.params.slice_idx);
        Ok(OZAKI_CBUF0_SIZE)
    }
}

// ===========================================================================
// Verified SM86 Kernel Pack
// ===========================================================================

/// Emit the hardware-verified `sass_hello_kernel` from `hello_kernel.inc` into `em`.
///
/// Arguments in `c[0x0]`:
/// - `c0[0x160]`: `u64 out_va`
/// - `c0[0x168]`: `u32 add_const`
///
/// Computes `out_va[tid] = tid * 3 + add_const` for 256 threads (`block = (256, 1, 1)`).
pub fn emit_smoke_hello_kernel_into<const N: usize>(em: &mut KernelEmitter<N>) -> Result<(), Error> {
    em.emit(Sm86Inst::s2r(Reg::R0, SysReg::TidX, CtrlWord::wr(0, 1), Pred::PT))?;
    em.emit(Sm86Inst::mov_c0(Reg::R2, 0x160, CtrlWord::alu(2), Pred::PT))?;
    em.emit(Sm86Inst::mov_c0(Reg::R3, 0x164, CtrlWord::alu(2), Pred::PT))?;
    em.emit(Sm86Inst::mov_c0(Reg::R4, 0x168, CtrlWord::alu(4), Pred::PT))?;
    em.emit(Sm86Inst::imad_wide_u32_i(
        Reg::R6,
        Reg::R0,
        4,
        Reg::R2,
        CtrlWord::wait(1, 6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::imad_i(
        Reg::R5,
        Reg::R0,
        3,
        Reg::R4,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::stg_e(
        Reg::R6,
        0,
        Reg::R5,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::exit(Pred::PT, CtrlWord::alu(5)))?;
    em.end_kernel()?;
    Ok(())
}

/// Emit `sass_hello_kernel` (`hello_kernel.inc`, 17 instructions / 272 bytes).
pub fn emit_smoke_hello_kernel() -> KernelEmitter<32> {
    let mut em = KernelEmitter::new();
    let _ = emit_smoke_hello_kernel_into(&mut em);
    em
}

/// Shared helper: emit branchless Barrett centered modular reduction `center_mod_i8(acc, mod)`
/// and predicated `S_STG_E_U8` to `c_slice_va + row * N + col`.
///
/// Inputs:
/// - `r_acc`: signed `i32` accumulator
/// - `r_row`, `r_col`: thread output `(row, col)`
/// - `r_m`, `r_n`, `r_c_va` (even pair), `r_mod`, `r_magic`, `r_post_mul`, `r_half_mod`, `r_one`
/// - `pred_out`: predicate register overwritten with `(row < M) && (col < N)`
/// - scratch regs: `r_prod1` (even), `r_prod2` (even), `r_c_ptr` (even), `t0..=t7` (8 distinct regs)
#[allow(clippy::too_many_arguments)]
fn emit_center_mod_and_store_i8<const N: usize>(
    em: &mut KernelEmitter<N>,
    r_acc: Reg,
    r_row: Reg,
    r_col: Reg,
    r_m: Reg,
    r_n: Reg,
    r_c_va: Reg,
    r_mod: Reg,
    r_magic: Reg,
    r_post_mul: Reg,
    r_half_mod: Reg,
    r_one: Reg,
    pred_out: Pred,
    r_prod1: Reg,
    r_prod2: Reg,
    r_c_ptr: Reg,
    t: [Reg; 8],
) -> Result<(), Error> {
    let [t0, t1, t2, t3, t4, t5, t6, t7] = t;

    // pred_out = (r_row < M) && (r_col < N)
    em.emit(Sm86Inst::isetp_u32_r(
        CmpOp::Lt,
        pred_out,
        r_row,
        r_m,
        CtrlWord::yld(13),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::sel_r(
        t0,
        r_n,
        Reg::RZ,
        pred_out,
        CtrlWord::wait(8, 6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::isetp_u32_r(
        CmpOp::Lt,
        pred_out,
        r_col,
        t0,
        CtrlWord::yld(13),
        Pred::PT,
    ))?;

    // P1 = (r_acc < 0), t2 = abs(r_acc) as u32
    em.emit(Sm86Inst::isetp_s32_i(
        CmpOp::Lt,
        Pred::P1,
        r_acc,
        0,
        CtrlWord::yld(13),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::isub_r(
        t1,
        Reg::RZ,
        r_acc,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::sel_r(
        t2,
        t1,
        r_acc,
        Pred::P1,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;

    // q = ((u64(t2) * u64(magic_recip)) >> 32) * post_mul >> 7
    em.emit(Sm86Inst::imad_wide_u32_r(
        r_prod1,
        t2,
        r_magic,
        Reg::RZ,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::imad_wide_u32_r(
        r_prod2,
        r_prod1.offset(1),
        r_post_mul,
        Reg::RZ,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::shf_r_u32_i(
        t3,
        r_prod2,
        7,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::shl_i(
        t4,
        r_prod2.offset(1),
        25,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::lop3_r(
        t3,
        t3,
        t4,
        Lop3Lut::OR,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;

    // rem = abs_acc - q * modulus
    em.emit(Sm86Inst::imad_r(
        t4,
        t3,
        r_mod,
        Reg::RZ,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::isub_r(
        t5,
        t2,
        t4,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;

    // euclid_rem = (acc < 0 && rem != 0) ? (mod - rem) : rem
    em.emit(Sm86Inst::isetp_u32_i(
        CmpOp::Ne,
        Pred::P2,
        t5,
        0,
        CtrlWord::yld(13),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::isub_r(
        t6,
        r_mod,
        t5,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::sel_r(
        t6,
        t6,
        t5,
        Pred::P2,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::sel_r(
        t5,
        t6,
        t5,
        Pred::P1,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;

    // centered = (euclid_rem > half_mod) ? (euclid_rem - mod) : euclid_rem
    em.emit(Sm86Inst::isetp_s32_r(
        CmpOp::Gt,
        Pred::P3,
        t5,
        r_half_mod,
        CtrlWord::yld(13),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::isub_r(
        t6,
        t5,
        r_mod,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::sel_r(
        t7,
        t6,
        t5,
        Pred::P3,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;

    // Store centered i8 to c_slice_va + row * N + col if pred_out
    em.emit(Sm86Inst::imad_r(
        t0,
        r_row,
        r_n,
        r_col,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::imad_wide_u32_r(
        r_c_ptr,
        t0,
        r_one,
        r_c_va,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::stg_e_u8(
        r_c_ptr,
        0,
        t7,
        CtrlWord::rd(3, 4),
        pred_out,
    ))?;
    Ok(())
}

/// Emit a verified SM86 16×16 SMEM-tiled `S_IDP4A_S8` INT8 modular GEMM kernel into `em`.
///
/// Launch geometry:
/// - `cta_thread_dim = (256, 1, 1)` (`16 × 16` threads per CTA)
/// - `cta_raster = (N.div_ceil(16), M.div_ceil(16), 1)`
/// - `shared_memory_bytes >= 512` (clamped to `0x400` in `QmdV03_00`)
/// - `register_count >= 52` (default `64`)
///
/// Computes `C[i, j] = center_mod_i8(sum_{t=0..K-1} A[i, t] * B[t, j], modulus)`
/// identically to `crate::ozaki_rns::int8_mod_gemm_slice` for arbitrary `M, N, K >= 1`.
pub fn emit_ozaki_int8_gemm_kernel_into<const N: usize>(
    em: &mut KernelEmitter<N>,
) -> Result<(), Error> {
    // Load CTA/thread IDs and cbuf0[0x160..0x194] parameters.
    em.emit(Sm86Inst::s2r(Reg::R0, SysReg::TidX, CtrlWord::wr(0, 1), Pred::PT))?;
    em.emit(Sm86Inst::s2r(
        Reg::R1,
        SysReg::CtaIdX,
        CtrlWord::wr(1, 1),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::s2r(
        Reg::R2,
        SysReg::CtaIdY,
        CtrlWord::wr(2, 1),
        Pred::PT,
    ))?;

    let cbuf_loads = [
        (Reg::R4, 0x160u16),
        (Reg::R5, 0x164),
        (Reg::R6, 0x168),
        (Reg::R7, 0x16c),
        (Reg::R8, 0x170),
        (Reg::R9, 0x174),
        (Reg::R10, 0x178),
        (Reg::R11, 0x17c),
        (Reg::R12, 0x180),
        (Reg::R13, 0x184),
        (Reg::R14, 0x188),
        (Reg::R15, 0x18c),
    ];
    for (reg, off) in cbuf_loads {
        em.emit(Sm86Inst::mov_c0(reg, off, CtrlWord::alu(1), Pred::PT))?;
    }
    em.emit(Sm86Inst::mov_c0(Reg::R16, 0x190, CtrlWord::alu(6), Pred::PT))?;

    em.emit(Sm86Inst::mov_i(Reg::R20, 0, CtrlWord::alu(1), Pred::PT))?; // acc = 0
    em.emit(Sm86Inst::mov_i(Reg::R21, 0, CtrlWord::alu(1), Pred::PT))?; // k0 = 0
    em.emit(Sm86Inst::mov_i(Reg::R27, 1, CtrlWord::alu(6), Pred::PT))?; // one = 1

    // Wait barriers 0, 1, 2 (mask = 7) for R0, R1, R2.
    em.emit(Sm86Inst::shf_r_u32_i(
        Reg::R3,
        Reg::R0,
        4,
        CtrlWord::wait(7, 6),
        Pred::PT,
    ))?; // local_row = tid >> 4
    em.emit(Sm86Inst::lop3_i(
        Reg::R17,
        Reg::R0,
        15,
        Lop3Lut::AND,
        CtrlWord::alu(6),
        Pred::PT,
    ))?; // local_col = tid & 15
    em.emit(Sm86Inst::lop3_i(
        Reg::R24,
        Reg::R0,
        0xf0,
        Lop3Lut::AND,
        CtrlWord::alu(6),
        Pred::PT,
    ))?; // smem_a_off = local_row * 16
    em.emit(Sm86Inst::lop3_i(
        Reg::R36,
        Reg::R0,
        3,
        Lop3Lut::AND,
        CtrlWord::alu(6),
        Pred::PT,
    ))?; // tid & 3

    em.emit(Sm86Inst::isetp_u32_i(
        CmpOp::Eq,
        Pred::P0,
        Reg::R36,
        0,
        CtrlWord::yld(13),
        Pred::PT,
    ))?; // P0 = (tid & 3) == 0 (SMEM pack writer)
    em.emit(Sm86Inst::shl_i(
        Reg::R25,
        Reg::R17,
        4,
        CtrlWord::alu(6),
        Pred::PT,
    ))?; // smem_b_off = local_col * 16
    em.emit(Sm86Inst::imad_i(
        Reg::R18,
        Reg::R2,
        16,
        Reg::R3,
        CtrlWord::alu(6),
        Pred::PT,
    ))?; // row = ctaid_y * 16 + local_row
    em.emit(Sm86Inst::imad_i(
        Reg::R19,
        Reg::R1,
        16,
        Reg::R17,
        CtrlWord::alu(6),
        Pred::PT,
    ))?; // col = ctaid_x * 16 + local_col
    em.emit(Sm86Inst::imad_i(
        Reg::R36,
        Reg::R1,
        16,
        Reg::R3,
        CtrlWord::alu(6),
        Pred::PT,
    ))?; // b_col = ctaid_x * 16 + local_row
    em.emit(Sm86Inst::shl_i(
        Reg::R26,
        Reg::R11,
        4,
        CtrlWord::alu(6),
        Pred::PT,
    ))?; // stride_b16 = N * 16

    // Compute bounds limits: a_k_limit = (row < M) ? K : 0; b_k_limit = (b_col < N) ? K : 0.
    em.emit(Sm86Inst::isetp_u32_r(
        CmpOp::Lt,
        Pred::P1,
        Reg::R18,
        Reg::R10,
        CtrlWord::yld(13),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::isetp_u32_r(
        CmpOp::Lt,
        Pred::P3,
        Reg::R36,
        Reg::R11,
        CtrlWord::yld(13),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::sel_r(
        Reg::R22,
        Reg::R12,
        Reg::RZ,
        Pred::P1,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::sel_r(
        Reg::R23,
        Reg::R12,
        Reg::RZ,
        Pred::P3,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;

    // a_ptr = a_slice_va + row * K + local_col
    em.emit(Sm86Inst::imad_r(
        Reg::R37,
        Reg::R18,
        Reg::R12,
        Reg::R17,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::imad_wide_u32_r(
        Reg::R4,
        Reg::R37,
        Reg::R27,
        Reg::R4,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;

    // b_ptr = b_slice_va + local_col * N + b_col
    em.emit(Sm86Inst::imad_r(
        Reg::R37,
        Reg::R17,
        Reg::R11,
        Reg::R36,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::imad_wide_u32_r(
        Reg::R6,
        Reg::R37,
        Reg::R27,
        Reg::R6,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;

    // Skip loop uniformly if K == 0.
    em.emit(Sm86Inst::isetp_u32_i(
        CmpOp::Eq,
        Pred::P5,
        Reg::R12,
        0,
        CtrlWord::yld(13),
        Pred::PT,
    ))?;
    let skip_loop_bra = em.emit_bra_placeholder(Pred::P5, CtrlWord::alu(5))?;

    // --- K-tile loop (16 elements per iteration) ---
    let loop_top = em.byte_len();
    em.emit(Sm86Inst::iadd3_r(
        Reg::R36,
        Reg::R21,
        Reg::R17,
        Reg::RZ,
        CtrlWord::alu(6),
        Pred::PT,
    ))?; // a_k = k0 + local_col
    em.emit(Sm86Inst::mov_i(Reg::R28, 0, CtrlWord::alu(1), Pred::PT))?;
    em.emit(Sm86Inst::mov_i(Reg::R29, 0, CtrlWord::alu(6), Pred::PT))?;
    em.emit(Sm86Inst::isetp_u32_r(
        CmpOp::Lt,
        Pred::P2,
        Reg::R36,
        Reg::R22,
        CtrlWord::yld(13),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::isetp_u32_r(
        CmpOp::Lt,
        Pred::P4,
        Reg::R36,
        Reg::R23,
        CtrlWord::yld(13),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::ldg_e_s8(
        Reg::R28,
        Reg::R4,
        0,
        CtrlWord::wr(0, 4),
        Pred::P2,
    ))?;
    em.emit(Sm86Inst::ldg_e_s8(
        Reg::R29,
        Reg::R6,
        0,
        CtrlWord::wr(1, 4),
        Pred::P4,
    ))?;

    // Wait on global load barriers (0 and 1 -> mask 3) and zero-extend low byte.
    em.emit(Sm86Inst::lop3_i(
        Reg::R28,
        Reg::R28,
        0xff,
        Lop3Lut::AND,
        CtrlWord::wait(3, 6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::lop3_i(
        Reg::R29,
        Reg::R29,
        0xff,
        Lop3Lut::AND,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;

    // Pack 4 consecutive bytes across lanes 0..3 via butterfly warp shuffles.
    em.emit(Sm86Inst::shfl_bfly(
        Reg::R30,
        Reg::R28,
        1,
        CtrlWord::wr(0, 4),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::shfl_bfly(
        Reg::R31,
        Reg::R29,
        1,
        CtrlWord::wr(1, 4),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::imad_i(
        Reg::R32,
        Reg::R30,
        256,
        Reg::R28,
        CtrlWord::wait(1, 6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::imad_i(
        Reg::R33,
        Reg::R31,
        256,
        Reg::R29,
        CtrlWord::wait(2, 6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::shfl_bfly(
        Reg::R30,
        Reg::R32,
        2,
        CtrlWord::wr(0, 4),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::shfl_bfly(
        Reg::R31,
        Reg::R33,
        2,
        CtrlWord::wr(1, 4),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::imad_i(
        Reg::R34,
        Reg::R30,
        65536,
        Reg::R32,
        CtrlWord::wait(1, 6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::imad_i(
        Reg::R35,
        Reg::R31,
        65536,
        Reg::R33,
        CtrlWord::wait(2, 6),
        Pred::PT,
    ))?;

    // Store packed 4x i8 words to SMEM_A[0..256] and SMEM_B[256..512], then CTA barrier.
    em.emit(Sm86Inst::sts(
        Reg::R0,
        0,
        Reg::R34,
        CtrlWord::alu(4),
        Pred::P0,
    ))?;
    em.emit(Sm86Inst::sts(
        Reg::R0,
        256,
        Reg::R35,
        CtrlWord::alu(4),
        Pred::P0,
    ))?;
    em.emit(Sm86Inst::bar_sync(CtrlWord::alu(6)))?;

    // Load 4x 32-bit chunks for A row and B col from shared memory.
    for i in 0..4i32 {
        em.emit(Sm86Inst::lds(
            Reg::new(28 + i as u8),
            Reg::R24,
            i * 4,
            CtrlWord::wr(0, 2),
            Pred::PT,
        ))?;
    }
    for i in 0..4i32 {
        em.emit(Sm86Inst::lds(
            Reg::new(32 + i as u8),
            Reg::R25,
            256 + i * 4,
            CtrlWord::wr(1, 2),
            Pred::PT,
        ))?;
    }

    // 4x S_IDP4A_S8 = 16 int8 MACs per thread per K-tile.
    em.emit(Sm86Inst::idp4a_s8(
        Reg::R20,
        Reg::R28,
        Reg::R32,
        Reg::R20,
        CtrlWord::wait(3, 6),
        Pred::PT,
    ))?;
    for i in 1..4u8 {
        em.emit(Sm86Inst::idp4a_s8(
            Reg::R20,
            Reg::new(28 + i),
            Reg::new(32 + i),
            Reg::R20,
            CtrlWord::alu(6),
            Pred::PT,
        ))?;
    }

    // Advance k0, A/B global pointers, test k0 < K, barrier before next SMEM overwrite, loop.
    em.emit(Sm86Inst::iadd3_i(
        Reg::R21,
        Reg::R21,
        16,
        Reg::RZ,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::imad_wide_u32_i(
        Reg::R4,
        Reg::R27,
        16,
        Reg::R4,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::imad_wide_u32_r(
        Reg::R6,
        Reg::R27,
        Reg::R26,
        Reg::R6,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::isetp_u32_r(
        CmpOp::Lt,
        Pred::P5,
        Reg::R21,
        Reg::R12,
        CtrlWord::yld(13),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::bar_sync(CtrlWord::alu(6)))?;
    em.emit_bra_to(loop_top, Pred::P5, CtrlWord::alu(5))?;

    // --- Epilogue: Barrett centered modulo + predicated STG.E.U8 ---
    let after_loop = em.byte_len();
    em.patch_bra(skip_loop_bra, after_loop, Pred::P5, CtrlWord::alu(5))?;

    emit_center_mod_and_store_i8(
        em,
        Reg::R20,
        Reg::R18,
        Reg::R19,
        Reg::R10,
        Reg::R11,
        Reg::R8,
        Reg::R13,
        Reg::R14,
        Reg::R15,
        Reg::R16,
        Reg::R27,
        Pred::P0,
        Reg::R38,
        Reg::R40,
        Reg::R42,
        [
            Reg::R44, Reg::R45, Reg::R46, Reg::R47, Reg::R48, Reg::R49, Reg::R50, Reg::R51,
        ],
    )?;

    em.emit(Sm86Inst::exit(Pred::PT, CtrlWord::alu(5)))?;
    em.end_kernel()?;
    Ok(())
}

/// Emit the SM86 `S_IDP4A_S8` INT8 modular GEMM kernel (`KernelEmitter<128>`).
pub fn emit_ozaki_int8_gemm_kernel() -> KernelEmitter<128> {
    let mut em = KernelEmitter::new();
    let _ = emit_ozaki_int8_gemm_kernel_into(&mut em);
    em
}

/// Helper: pack 4 signed bytes into `r_frag` via bounds-checked `S_LDG_E_S8`.
///
/// For byte `b in 0..4`:
/// - `r_ptr_base` is even-aligned 64-bit address for `b == 0`
/// - `row_in_bounds` (`true` if row < M or col < N depending on A/B) is in `r_k_limit`
/// - `k_start` is base `k` index for `b == 0`
/// - `k_step` is byte address stride between consecutive `b` (`1` for A, `N` for B)
#[allow(clippy::too_many_arguments)]
fn emit_imma_load_pack_4_bytes<const N: usize>(
    em: &mut KernelEmitter<N>,
    r_frag: Reg,
    r_ptr_base: Reg,
    k_byte_offset: u32,
    k_step_reg: Reg,
    r_k_start: Reg,
    r_k_limit: Reg,
    r_tmp_ptr: Reg,
    r_tmp_k: Reg,
    r_tmp_byte: Reg,
    r_tmp_idx: Reg,
    r_one: Reg,
) -> Result<(), Error> {
    em.emit(Sm86Inst::mov_i(r_frag, 0, CtrlWord::alu(6), Pred::PT))?;
    // Advance r_tmp_ptr to r_ptr_base + k_byte_offset * k_step
    if k_byte_offset == 0 {
        em.emit(Sm86Inst::mov_r(
            r_tmp_ptr,
            r_ptr_base,
            CtrlWord::alu(1),
            Pred::PT,
        ))?;
        em.emit(Sm86Inst::mov_r(
            r_tmp_ptr.offset(1),
            r_ptr_base.offset(1),
            CtrlWord::alu(6),
            Pred::PT,
        ))?;
    } else {
        em.emit(Sm86Inst::imad_i(
            r_tmp_idx,
            r_one,
            k_byte_offset,
            Reg::RZ,
            CtrlWord::alu(6),
            Pred::PT,
        ))?;
        em.emit(Sm86Inst::imad_wide_u32_r(
            r_tmp_ptr,
            r_tmp_idx,
            k_step_reg,
            r_ptr_base,
            CtrlWord::alu(6),
            Pred::PT,
        ))?;
    }

    for b in 0..4u32 {
        let k_off = k_byte_offset + b;
        em.emit(Sm86Inst::iadd3_i(
            r_tmp_k,
            r_k_start,
            k_off as i32,
            Reg::RZ,
            CtrlWord::alu(6),
            Pred::PT,
        ))?;
        em.emit(Sm86Inst::mov_i(
            r_tmp_byte,
            0,
            CtrlWord::alu(6),
            Pred::PT,
        ))?;
        em.emit(Sm86Inst::isetp_u32_r(
            CmpOp::Lt,
            Pred::P0,
            r_tmp_k,
            r_k_limit,
            CtrlWord::yld(13),
            Pred::PT,
        ))?;
        em.emit(Sm86Inst::ldg_e_s8(
            r_tmp_byte,
            r_tmp_ptr,
            0,
            CtrlWord::wr(0, 4),
            Pred::P0,
        ))?;
        em.emit(Sm86Inst::lop3_i(
            r_tmp_byte,
            r_tmp_byte,
            0xff,
            Lop3Lut::AND,
            CtrlWord::wait(1, 6),
            Pred::PT,
        ))?;
        let mul = 1u32 << (b * 8);
        em.emit(Sm86Inst::imad_i(
            r_frag,
            r_tmp_byte,
            mul,
            r_frag,
            CtrlWord::alu(6),
            Pred::PT,
        ))?;
        if b < 3 {
            em.emit(Sm86Inst::imad_wide_u32_r(
                r_tmp_ptr,
                r_one,
                k_step_reg,
                r_tmp_ptr,
                CtrlWord::alu(6),
                Pred::PT,
            ))?;
        }
    }
    Ok(())
}

/// Emit a verified SM86 Ampere Tensor Core `S_IMMA_16832_S8` (16×8×32 INT8→INT32)
/// modular GEMM kernel into `em`.
///
/// Launch geometry:
/// - `cta_thread_dim = (128, 1, 1)` (4 warps per CTA covering a `32 × 16` tile)
/// - `cta_raster = (N.div_ceil(16), M.div_ceil(32), 1)`
/// - `shared_memory_bytes >= 0x400`
/// - `register_count >= 64`
///
/// Computes exact `C[i, j] = center_mod_i8(sum_{t=0..K-1} A[i, t] * B[t, j], modulus)`
/// for arbitrary `M, N, K >= 1` using `S_IMMA_16832_S8` (`282 TOPS` Tensor Core pipe).
pub fn emit_ozaki_imma_gemm_kernel_into<const N: usize>(
    em: &mut KernelEmitter<N>,
) -> Result<(), Error> {
    // Registers:
    // R0=tid, R1=ctaid_x, R2=ctaid_y, R3=one
    // R4..R7=Ra4 (4-aligned!), R8..R9=Rb2 (2-aligned!), R12..R15=Rd4/Rc4 (4-aligned!)
    // R16,R17=a_va, R18,R19=b_va, R20,R21=c_va
    // R22=M, R23=N, R24=K, R25=mod, R26=magic, R27=post_mul, R28=half_mod
    // R29=gq, R30=t, R31=row0, R32=row1, R33=col_b, R34=col_c0, R35=col_c1
    // R36=a_k0_limit, R37=a_k1_limit, R38=b_k_limit, R39=k0, R40=a_k_base, R41=b_k_base
    // R42,R43=a0_ptr, R44,R45=a1_ptr, R46,R47=b_ptr, R48,R49=tmp_ptr (all even!)
    // R50..R63=scratch / epilogue temps (R52,R53 prod1; R54,R55 prod2; R56,R57 c_ptr)
    em.emit(Sm86Inst::s2r(Reg::R0, SysReg::TidX, CtrlWord::wr(0, 1), Pred::PT))?;
    em.emit(Sm86Inst::s2r(
        Reg::R1,
        SysReg::CtaIdX,
        CtrlWord::wr(1, 1),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::s2r(
        Reg::R2,
        SysReg::CtaIdY,
        CtrlWord::wr(2, 1),
        Pred::PT,
    ))?;

    let cbuf_loads = [
        (Reg::R16, 0x160u16),
        (Reg::R17, 0x164),
        (Reg::R18, 0x168),
        (Reg::R19, 0x16c),
        (Reg::R20, 0x170),
        (Reg::R21, 0x174),
        (Reg::R22, 0x178),
        (Reg::R23, 0x17c),
        (Reg::R24, 0x180),
        (Reg::R25, 0x184),
        (Reg::R26, 0x188),
        (Reg::R27, 0x18c),
    ];
    for (reg, off) in cbuf_loads {
        em.emit(Sm86Inst::mov_c0(reg, off, CtrlWord::alu(1), Pred::PT))?;
    }
    em.emit(Sm86Inst::mov_c0(Reg::R28, 0x190, CtrlWord::alu(6), Pred::PT))?;

    em.emit(Sm86Inst::mov_i(Reg::R3, 1, CtrlWord::alu(1), Pred::PT))?;
    for r in 12..=15u8 {
        em.emit(Sm86Inst::mov_i(
            Reg::new(r),
            0,
            CtrlWord::alu(1),
            Pred::PT,
        ))?;
    }
    em.emit(Sm86Inst::mov_i(Reg::R39, 0, CtrlWord::alu(6), Pred::PT))?; // k0 = 0

    // Decode lane = tid & 31, warp = tid >> 5, gq = lane >> 2, t = lane & 3.
    em.emit(Sm86Inst::lop3_i(
        Reg::R50,
        Reg::R0,
        31,
        Lop3Lut::AND,
        CtrlWord::wait(7, 6),
        Pred::PT,
    ))?; // lane
    em.emit(Sm86Inst::shf_r_u32_i(
        Reg::R51,
        Reg::R0,
        5,
        CtrlWord::alu(6),
        Pred::PT,
    ))?; // warp_id (0..3)
    em.emit(Sm86Inst::shf_r_u32_i(
        Reg::R29,
        Reg::R50,
        2,
        CtrlWord::alu(6),
        Pred::PT,
    ))?; // gq = lane >> 2
    em.emit(Sm86Inst::lop3_i(
        Reg::R30,
        Reg::R50,
        3,
        Lop3Lut::AND,
        CtrlWord::alu(6),
        Pred::PT,
    ))?; // t = lane & 3

    // warp_row_off = (warp_id & 1) * 16; warp_col_off = (warp_id >> 1) * 8
    em.emit(Sm86Inst::lop3_i(
        Reg::R58,
        Reg::R51,
        1,
        Lop3Lut::AND,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::shl_i(
        Reg::R58,
        Reg::R58,
        4,
        CtrlWord::alu(6),
        Pred::PT,
    ))?; // warp_row_off
    em.emit(Sm86Inst::shf_r_u32_i(
        Reg::R59,
        Reg::R51,
        1,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::shl_i(
        Reg::R59,
        Reg::R59,
        3,
        CtrlWord::alu(6),
        Pred::PT,
    ))?; // warp_col_off

    // row0 = ctaid_y * 32 + warp_row_off + gq; row1 = row0 + 8
    em.emit(Sm86Inst::imad_i(
        Reg::R31,
        Reg::R2,
        32,
        Reg::R58,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::iadd3_r(
        Reg::R31,
        Reg::R31,
        Reg::R29,
        Reg::RZ,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::iadd3_i(
        Reg::R32,
        Reg::R31,
        8,
        Reg::RZ,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;

    // col_base = ctaid_x * 16 + warp_col_off; col_b = col_base + gq; col_c0 = col_base + 2*t; col_c1 = col_c0 + 1
    em.emit(Sm86Inst::imad_i(
        Reg::R58,
        Reg::R1,
        16,
        Reg::R59,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::iadd3_r(
        Reg::R33,
        Reg::R58,
        Reg::R29,
        Reg::RZ,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::imad_i(
        Reg::R34,
        Reg::R30,
        2,
        Reg::R58,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::iadd3_i(
        Reg::R35,
        Reg::R34,
        1,
        Reg::RZ,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;

    // Row/col bounds limits: a_k0_limit = (row0 < M) ? K : 0; a_k1_limit = (row1 < M) ? K : 0; b_k_limit = (col_b < N) ? K : 0
    em.emit(Sm86Inst::isetp_u32_r(
        CmpOp::Lt,
        Pred::P1,
        Reg::R31,
        Reg::R22,
        CtrlWord::yld(13),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::isetp_u32_r(
        CmpOp::Lt,
        Pred::P2,
        Reg::R32,
        Reg::R22,
        CtrlWord::yld(13),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::isetp_u32_r(
        CmpOp::Lt,
        Pred::P3,
        Reg::R33,
        Reg::R23,
        CtrlWord::yld(13),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::sel_r(
        Reg::R36,
        Reg::R24,
        Reg::RZ,
        Pred::P1,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::sel_r(
        Reg::R37,
        Reg::R24,
        Reg::RZ,
        Pred::P2,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::sel_r(
        Reg::R38,
        Reg::R24,
        Reg::RZ,
        Pred::P3,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;

    // Initial k base = 4 * t
    em.emit(Sm86Inst::shl_i(
        Reg::R40,
        Reg::R30,
        2,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;

    // a0_ptr (R42,R43) = a_va + row0 * K + 4*t
    em.emit(Sm86Inst::imad_r(
        Reg::R58,
        Reg::R31,
        Reg::R24,
        Reg::R40,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::imad_wide_u32_r(
        Reg::R42,
        Reg::R58,
        Reg::R3,
        Reg::R16,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;

    // a1_ptr (R44,R45) = a_va + row1 * K + 4*t
    em.emit(Sm86Inst::imad_r(
        Reg::R58,
        Reg::R32,
        Reg::R24,
        Reg::R40,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::imad_wide_u32_r(
        Reg::R44,
        Reg::R58,
        Reg::R3,
        Reg::R16,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;

    // b_ptr (R46,R47) = b_va + (4*t) * N + col_b
    em.emit(Sm86Inst::imad_r(
        Reg::R58,
        Reg::R40,
        Reg::R23,
        Reg::R33,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::imad_wide_u32_r(
        Reg::R46,
        Reg::R58,
        Reg::R3,
        Reg::R18,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;

    // Stride for b_ptr advance per 32 K steps: R41 = 32 * N
    em.emit(Sm86Inst::shl_i(
        Reg::R41,
        Reg::R23,
        5,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;

    // Skip loop uniformly if K == 0.
    em.emit(Sm86Inst::isetp_u32_i(
        CmpOp::Eq,
        Pred::P5,
        Reg::R24,
        0,
        CtrlWord::yld(13),
        Pred::PT,
    ))?;
    let skip_loop_bra = em.emit_bra_placeholder(Pred::P5, CtrlWord::alu(5))?;

    // --- K-tile loop (32 elements per Tensor Core IMMA.16832.S8 step) ---
    let loop_top = em.byte_len();
    em.emit(Sm86Inst::iadd3_r(
        Reg::R62,
        Reg::R39,
        Reg::R40,
        Reg::RZ,
        CtrlWord::alu(6),
        Pred::PT,
    ))?; // k_lane_base = k0 + 4*t

    // R4 = A[row0, k0+4*t..+4], R5 = A[row1, k0+4*t..+4], R6 = A[row0, k0+4*t+16..+4], R7 = A[row1, k0+4*t+16..+4]
    emit_imma_load_pack_4_bytes(
        em,
        Reg::R4,
        Reg::R42,
        0,
        Reg::R3,
        Reg::R62,
        Reg::R36,
        Reg::R48,
        Reg::R58,
        Reg::R59,
        Reg::R60,
        Reg::R3,
    )?;
    emit_imma_load_pack_4_bytes(
        em,
        Reg::R5,
        Reg::R44,
        0,
        Reg::R3,
        Reg::R62,
        Reg::R37,
        Reg::R48,
        Reg::R58,
        Reg::R59,
        Reg::R60,
        Reg::R3,
    )?;
    emit_imma_load_pack_4_bytes(
        em,
        Reg::R6,
        Reg::R42,
        16,
        Reg::R3,
        Reg::R62,
        Reg::R36,
        Reg::R48,
        Reg::R58,
        Reg::R59,
        Reg::R60,
        Reg::R3,
    )?;
    emit_imma_load_pack_4_bytes(
        em,
        Reg::R7,
        Reg::R44,
        16,
        Reg::R3,
        Reg::R62,
        Reg::R37,
        Reg::R48,
        Reg::R58,
        Reg::R59,
        Reg::R60,
        Reg::R3,
    )?;

    // R8 = B[k0+4*t..+4, col_b], R9 = B[k0+4*t+16..+4, col_b]
    emit_imma_load_pack_4_bytes(
        em,
        Reg::R8,
        Reg::R46,
        0,
        Reg::R23,
        Reg::R62,
        Reg::R38,
        Reg::R48,
        Reg::R58,
        Reg::R59,
        Reg::R60,
        Reg::R3,
    )?;
    emit_imma_load_pack_4_bytes(
        em,
        Reg::R9,
        Reg::R46,
        16,
        Reg::R23,
        Reg::R62,
        Reg::R38,
        Reg::R48,
        Reg::R58,
        Reg::R59,
        Reg::R60,
        Reg::R3,
    )?;

    // Tensor Core 16x8x32 INT8 MMA: R12..15 = A[16x32] * B[32x8] + R12..15
    em.emit(Sm86Inst::imma_16832_s8(
        Reg::R12,
        Reg::R4,
        Reg::R8,
        Reg::R12,
        CtrlWord::yld(12),
        Pred::PT,
    ))?;
    // Ensure >= 24 cycles (`LAT_TC = 24`) and >= 8 cycles (`rdpend` window on R4..R9)
    em.emit(Sm86Inst::nop(CtrlWord::yld(12)))?;

    em.emit(Sm86Inst::iadd3_i(
        Reg::R39,
        Reg::R39,
        32,
        Reg::RZ,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::imad_wide_u32_i(
        Reg::R42,
        Reg::R3,
        32,
        Reg::R42,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::imad_wide_u32_i(
        Reg::R44,
        Reg::R3,
        32,
        Reg::R44,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::imad_wide_u32_r(
        Reg::R46,
        Reg::R3,
        Reg::R41,
        Reg::R46,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::isetp_u32_r(
        CmpOp::Lt,
        Pred::P5,
        Reg::R39,
        Reg::R24,
        CtrlWord::yld(13),
        Pred::PT,
    ))?;
    em.emit_bra_to(loop_top, Pred::P5, CtrlWord::alu(5))?;

    // --- Epilogue: reduce and store all 4 IMMA accumulator outputs (R12..R15) ---
    let after_loop = em.byte_len();
    em.patch_bra(skip_loop_bra, after_loop, Pred::P5, CtrlWord::alu(5))?;

    let outputs = [
        (Reg::R12, Reg::R31, Reg::R34), // (row0, col_c0)
        (Reg::R13, Reg::R31, Reg::R35), // (row0, col_c1)
        (Reg::R14, Reg::R32, Reg::R34), // (row1, col_c0)
        (Reg::R15, Reg::R32, Reg::R35), // (row1, col_c1)
    ];
    for (r_acc, r_row, r_col) in outputs {
        emit_center_mod_and_store_i8(
            em,
            r_acc,
            r_row,
            r_col,
            Reg::R22,
            Reg::R23,
            Reg::R20,
            Reg::R25,
            Reg::R26,
            Reg::R27,
            Reg::R28,
            Reg::R3,
            Pred::P0,
            Reg::R48,
            Reg::R50,
            Reg::R52,
            [
                Reg::R54, Reg::R55, Reg::R56, Reg::R57, Reg::R58, Reg::R59, Reg::R60, Reg::R61,
            ],
        )?;
    }

    em.emit(Sm86Inst::exit(Pred::PT, CtrlWord::alu(5)))?;
    em.end_kernel()?;
    Ok(())
}

/// Emit the SM86 Tensor Core `S_IMMA_16832_S8` INT8 modular GEMM kernel (`KernelEmitter<512>`).
pub fn emit_ozaki_imma_gemm_kernel() -> KernelEmitter<512> {
    let mut em = KernelEmitter::new();
    let _ = emit_ozaki_imma_gemm_kernel_into(&mut em);
    em
}

/// Emit a verified 32-bit copy-with-XOR check kernel into `em`.
///
/// Arguments in `c[0x0]`:
/// - `c0[0x160]`: `u64 dst_va`
/// - `c0[0x168]`: `u64 src_va`
/// - `c0[0x170]`: `u32 count_u32`
/// - `c0[0x174]`: `u32 xor_mask`
///
/// Computes `dst[idx] = src[idx] ^ xor_mask` for `idx = ctaid_x * 256 + tid_x < count_u32`.
pub fn emit_copy_check_kernel_into<const N: usize>(em: &mut KernelEmitter<N>) -> Result<(), Error> {
    em.emit(Sm86Inst::s2r(Reg::R0, SysReg::TidX, CtrlWord::wr(0, 1), Pred::PT))?;
    em.emit(Sm86Inst::s2r(
        Reg::R1,
        SysReg::CtaIdX,
        CtrlWord::wr(1, 1),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::mov_c0(Reg::R2, 0x160, CtrlWord::alu(1), Pred::PT))?;
    em.emit(Sm86Inst::mov_c0(Reg::R3, 0x164, CtrlWord::alu(1), Pred::PT))?;
    em.emit(Sm86Inst::mov_c0(Reg::R4, 0x168, CtrlWord::alu(1), Pred::PT))?;
    em.emit(Sm86Inst::mov_c0(Reg::R5, 0x16c, CtrlWord::alu(1), Pred::PT))?;
    em.emit(Sm86Inst::mov_c0(Reg::R6, 0x170, CtrlWord::alu(1), Pred::PT))?;
    em.emit(Sm86Inst::mov_c0(Reg::R7, 0x174, CtrlWord::alu(6), Pred::PT))?;

    em.emit(Sm86Inst::imad_i(
        Reg::R8,
        Reg::R1,
        256,
        Reg::R0,
        CtrlWord::wait(3, 6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::isetp_u32_r(
        CmpOp::Ge,
        Pred::P0,
        Reg::R8,
        Reg::R6,
        CtrlWord::yld(13),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::exit(Pred::P0, CtrlWord::alu(4)))?;

    em.emit(Sm86Inst::imad_wide_u32_i(
        Reg::R10,
        Reg::R8,
        4,
        Reg::R4,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::imad_wide_u32_i(
        Reg::R12,
        Reg::R8,
        4,
        Reg::R2,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::ldg_e(
        Reg::R14,
        Reg::R10,
        0,
        CtrlWord::wr(0, 4),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::lop3_r(
        Reg::R14,
        Reg::R14,
        Reg::R7,
        Lop3Lut::XOR,
        CtrlWord::wait(1, 6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::stg_e(
        Reg::R12,
        0,
        Reg::R14,
        CtrlWord::alu(6),
        Pred::PT,
    ))?;
    em.emit(Sm86Inst::exit(Pred::PT, CtrlWord::alu(5)))?;
    em.end_kernel()?;
    Ok(())
}

/// Emit the verified 32-bit copy-with-XOR check kernel (`KernelEmitter<32>`).
pub fn emit_copy_check_kernel() -> KernelEmitter<32> {
    let mut em = KernelEmitter::new();
    let _ = emit_copy_check_kernel_into(&mut em);
    em
}

// ===========================================================================
// `OzakiGpuDispatcher`: Zero-Alloc Bridge (`OzakiSchedule` + `OzakiConstBuf0` + `ComputeSubmitRing`)
// ===========================================================================

/// Selects which SM86 SASS INT8 modular GEMM kernel [`OzakiGpuDispatcher`] stages for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OzakiKernelKind {
    /// 16×16 SMEM-tiled `S_IDP4A_S8` kernel ([`emit_ozaki_int8_gemm_kernel`]):
    /// `cta_thread_dim = (256, 1, 1)`, `tile = 16×16`, `shmem = 0x400`, `regs = 64`.
    Idp4a16x16,
    /// 32×16 Tensor Core `S_IMMA_16832_S8` kernel ([`emit_ozaki_imma_gemm_kernel`]):
    /// `cta_thread_dim = (128, 1, 1)`, `tile = 32×16`, `shmem = 0x400`, `regs = 64`.
    Imma32x16,
}

impl OzakiKernelKind {
    /// Recommended QMD launch geometry `(cta_raster, cta_thread_dim, shmem_bytes, reg_count)` for `m x n`.
    pub const fn launch_geometry(self, m: u32, n: u32) -> ((u32, u16, u16), (u16, u16, u16), u32, u16) {
        let m_nz = if m == 0 { 1 } else { m };
        let n_nz = if n == 0 { 1 } else { n };
        match self {
            Self::Idp4a16x16 => {
                let gx = n_nz.div_ceil(16);
                let gy_u32 = m_nz.div_ceil(16);
                let gy = if gy_u32 > u16::MAX as u32 {
                    u16::MAX
                } else {
                    gy_u32 as u16
                };
                ((gx, gy, 1), (256, 1, 1), 0x400, 64)
            }
            Self::Imma32x16 => {
                let gx = n_nz.div_ceil(16);
                let gy_u32 = m_nz.div_ceil(32);
                let gy = if gy_u32 > u16::MAX as u32 {
                    u16::MAX
                } else {
                    gy_u32 as u16
                };
                ((gx, gy, 1), (128, 1, 1), 0x400, 64)
            }
        }
    }
}

/// GPU virtual addresses for per-modulus `A`, `B`, `C` residue buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OzakiGemmSlices {
    /// Contiguous or fixed-stride slices: `slice[i] = base + i * stride_bytes`.
    Strided {
        a_base_va: u64,
        a_stride_bytes: u64,
        b_base_va: u64,
        b_stride_bytes: u64,
        c_base_va: u64,
        c_stride_bytes: u64,
    },
    /// Explicit per-modulus 49-bit GPU VAs for up to `MAX_MODULI` slices.
    Explicit {
        a_vas: [u64; MAX_MODULI],
        b_vas: [u64; MAX_MODULI],
        c_vas: [u64; MAX_MODULI],
    },
}

impl OzakiGemmSlices {
    /// Tightly packed row-major slices (`a_stride = m*k`, `b_stride = k*n`, `c_stride = m*n`).
    pub fn packed(a_base_va: u64, b_base_va: u64, c_base_va: u64, m: u32, n: u32, k: u32) -> Result<Self, Error> {
        let a_stride_bytes = (m as u64)
            .checked_mul(k as u64)
            .ok_or(Error::Gsp("sm86_sass: A slice byte stride overflow"))?;
        let b_stride_bytes = (k as u64)
            .checked_mul(n as u64)
            .ok_or(Error::Gsp("sm86_sass: B slice byte stride overflow"))?;
        let c_stride_bytes = (m as u64)
            .checked_mul(n as u64)
            .ok_or(Error::Gsp("sm86_sass: C slice byte stride overflow"))?;
        Ok(Self::Strided {
            a_base_va,
            a_stride_bytes,
            b_base_va,
            b_stride_bytes,
            c_base_va,
            c_stride_bytes,
        })
    }

    fn slice_vas(&self, slice_idx: usize) -> Result<(u64, u64, u64), Error> {
        if slice_idx >= MAX_MODULI {
            return Err(Error::Gsp("sm86_sass: slice index >= MAX_MODULI"));
        }
        match *self {
            Self::Strided {
                a_base_va,
                a_stride_bytes,
                b_base_va,
                b_stride_bytes,
                c_base_va,
                c_stride_bytes,
            } => {
                let s = slice_idx as u64;
                let a = a_base_va
                    .checked_add(s.saturating_mul(a_stride_bytes))
                    .ok_or(Error::Gsp("sm86_sass: A slice VA overflow"))?;
                let b = b_base_va
                    .checked_add(s.saturating_mul(b_stride_bytes))
                    .ok_or(Error::Gsp("sm86_sass: B slice VA overflow"))?;
                let c = c_base_va
                    .checked_add(s.saturating_mul(c_stride_bytes))
                    .ok_or(Error::Gsp("sm86_sass: C slice VA overflow"))?;
                Ok((a, b, c))
            }
            Self::Explicit { a_vas, b_vas, c_vas } => {
                Ok((a_vas[slice_idx], b_vas[slice_idx], c_vas[slice_idx]))
            }
        }
    }
}

/// Dispatch specification for [`OzakiGpuDispatcher`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OzakiDispatchSpec {
    pub kernel_kind: OzakiKernelKind,
    pub program_gpu_va: u64,
    pub program_prefetch_bytes: u32,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    /// Optional prefix limit (`<= schedule.len()`) for anytime progressive execution.
    pub active_slices: Option<usize>,
    /// 40-bit GPU VA for progressive `RELEASE0` completion counter (`1..=active_slices`).
    pub release0_sem_va: u64,
    pub release0_base_payload: u64,
    /// Optional 40-bit GPU VA for `RELEASE1` cumulative precision metadata.
    pub release1_sem_va: Option<u64>,
    /// Protection domain ID recorded on the [`ComputeSubmitRing`] fence.
    pub domain_id: u32,
}

/// Combined error type returned by [`OzakiGpuDispatcher`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchError {
    Gpu(Error),
    Ring(RingError),
}

impl From<Error> for DispatchError {
    fn from(err: Error) -> Self {
        Self::Gpu(err)
    }
}

impl From<RingError> for DispatchError {
    fn from(err: RingError) -> Self {
        Self::Ring(err)
    }
}

/// Receipt returned after staging an Ozaki RNS dispatch into [`ComputeSubmitRing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OzakiDispatchReceipt {
    /// Monotonic fence sequence number allocated on the [`ComputeSubmitRing`].
    pub fence_seq: u64,
    /// Number of RNS slice QMDs linked via `DEPENDENT_QMD0`.
    pub active_slices: usize,
    /// Certified signed dynamic-range bits covered by the active prefix.
    pub achieved_signed_bits: u32,
    /// Certified operand mantissa bits covered at dimension `K`.
    pub achieved_operand_bits: u32,
    /// Total constant-buffer bytes populated across `cbuf0_cpu`.
    pub cbuf0_bytes_written: usize,
    /// Template QMD chain built before ring slot placement.
    pub qmd_chain: OzakiQmdChain,
}

/// Zero-allocation dispatcher bridging [`OzakiSchedule`], [`OzakiConstBuf0`],
/// [`build_ozaki_qmd_chain`], and [`ComputeSubmitRing::enqueue_compute_chain`].
pub struct OzakiGpuDispatcher;

impl OzakiGpuDispatcher {
    /// Populate per-modulus `c[0x0]` buffers, build an anytime `DEPENDENT_QMD0`
    /// chain of SM86 QMDs, and stage the entire RNS chain into `ring` in zero
    /// allocations. Call `ring.flush_batch(bar0, token)` to ring the doorbell
    /// once for the whole chain.
    pub fn stage_gemm_dispatch<'a>(
        schedule: &OzakiSchedule,
        spec: &OzakiDispatchSpec,
        slices: &OzakiGemmSlices,
        cbuf0_cpu: &mut [u8],
        cbuf0_gpu_va: u64,
        ring: &mut ComputeSubmitRing<'a>,
    ) -> Result<OzakiDispatchReceipt, DispatchError> {
        if spec.m == 0 || spec.n == 0 || spec.k == 0 {
            return Err(Error::Gsp("sm86_sass: GEMM dimensions must be >= 1").into());
        }
        if spec.k > schedule.k_max() {
            return Err(Error::Gsp("sm86_sass: K exceeds OzakiSchedule k_max").into());
        }
        if !schedule.certify_i32_accumulator() {
            return Err(Error::Gsp("sm86_sass: OzakiSchedule failed i32 certification").into());
        }
        let active_slices = spec.active_slices.unwrap_or(schedule.len());
        if active_slices == 0 || active_slices > schedule.len() {
            return Err(Error::Gsp("sm86_sass: active_slices out of range").into());
        }

        let cbuf_need = active_slices * OZAKI_CBUF0_SIZE;
        if cbuf0_cpu.len() < cbuf_need {
            return Err(Error::BufferTooSmall {
                need: cbuf_need,
                have: cbuf0_cpu.len(),
            }
            .into());
        }
        if (cbuf0_gpu_va & 0xf) != 0 {
            return Err(Error::Gsp("sm86_sass: cbuf0_gpu_va must be 16-byte aligned").into());
        }
        let cbuf_end_va = cbuf0_gpu_va
            .checked_add((cbuf_need as u64) - 1)
            .ok_or(Error::Gsp("sm86_sass: cbuf0 VA overflow"))?;
        if (cbuf_end_va >> 49) != 0 {
            return Err(Error::Gsp("sm86_sass: cbuf0 VA exceeds 49 bits").into());
        }

        // Write one 768-byte OzakiConstBuf0 per active RNS modulus.
        let moduli = schedule.moduli();
        for s in 0..active_slices {
            let (a_va, b_va, c_va) = slices.slice_vas(s)?;
            if (a_va >> 49) != 0 || (b_va >> 49) != 0 || (c_va >> 49) != 0 {
                return Err(Error::Gsp("sm86_sass: slice VA exceeds 49 bits").into());
            }
            let cbuf = OzakiConstBuf0::new_for_slice(
                a_va,
                b_va,
                c_va,
                spec.m,
                spec.n,
                spec.k,
                moduli[s],
                s as u32,
            )?;
            let off = s * OZAKI_CBUF0_SIZE;
            cbuf.write_into(&mut cbuf0_cpu[off..off + OZAKI_CBUF0_SIZE])?;
        }

        // Determine launch geometry and build the DEPENDENT_QMD0 chain.
        let (cta_raster, cta_thread_dim, shmem_bytes, reg_count) =
            spec.kernel_kind.launch_geometry(spec.m, spec.n);
        if cta_raster.0 > 0x7fff_ffff {
            return Err(Error::Gsp("sm86_sass: cta_raster.x overflow").into());
        }
        // Validate against ring capacity before building final QMD templates.
        let ring_slot0_va = ring
            .qmd_slot_va(0)
            .ok_or(Error::Gsp("sm86_sass: compute ring has zero QMD capacity"))?;
        let mut qmd_ring_base_va = ring_slot0_va;
        // Ensure `qmd_ring_base_va + (active_slices - 1) * 256` fits in 40 bits for
        // template construction; `enqueue_compute_chain` re-wires across ring wraparound.
        let template_span = ((active_slices - 1) as u64) * 256;
        if (qmd_ring_base_va + template_span) >> 40 != 0 {
            qmd_ring_base_va = 0x1000;
        }

        let cfg = OzakiQmdConfig {
            cta_raster,
            cta_thread_dim,
            program_gpu_va: spec.program_gpu_va,
            program_prefetch_bytes: spec.program_prefetch_bytes,
            shared_memory_bytes: shmem_bytes,
            register_count: reg_count,
            qmd_ring_base_va,
            cbuf0_base_va: cbuf0_gpu_va,
            cbuf0_stride_bytes: OZAKI_CBUF0_SIZE as u32,
            cbuf0_size_bytes: OZAKI_CBUF0_SIZE as u32,
            release0_sem_va: spec.release0_sem_va,
            release0_base_payload: spec.release0_base_payload,
            release1_sem_va: spec.release1_sem_va,
            active_slices: Some(active_slices),
        };
        let qmd_chain = build_ozaki_qmd_chain(schedule, &cfg)?;
        let fence_seq = ring.enqueue_compute_chain(qmd_chain.as_slice(), spec.domain_id)?;

        let achieved_signed_bits = schedule.prefix_signed_bits(active_slices)?;
        let achieved_operand_bits = schedule.prefix_operand_bits(active_slices, spec.k)?;

        Ok(OzakiDispatchReceipt {
            fence_seq,
            active_slices,
            achieved_signed_bits,
            achieved_operand_bits,
            cbuf0_bytes_written: cbuf_need,
            qmd_chain,
        })
    }
}

// ===========================================================================
// Verification Suite
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ozaki_rns::{
        center_mod_i8, solve_int8_schedule, solve_int8_schedule_rrns, FP32_MANTISSA_BITS,
        FP64_MANTISSA_BITS,
    };
    use crate::pushbuf::BAR0_USERMODE_DOORBELL;
    use crate::qmd::SASS_VERSION_SM86;
    use crate::{rd32, rd64, Mmio};

    #[repr(align(256))]
    struct AlignedBuf<const N: usize>([u8; N]);

    impl<const N: usize> AlignedBuf<N> {
        const fn zeroed() -> Self {
            Self([0u8; N])
        }
    }

    struct MockBar0 {
        doorbell_writes: [u32; 16],
        doorbell_count: usize,
    }

    impl MockBar0 {
        const fn new() -> Self {
            Self {
                doorbell_writes: [0; 16],
                doorbell_count: 0,
            }
        }
    }

    impl Mmio for MockBar0 {
        fn read(&mut self, _offset: u32) -> u32 {
            0
        }

        fn write(&mut self, offset: u32, value: u32) {
            if offset == BAR0_USERMODE_DOORBELL {
                if self.doorbell_count < self.doorbell_writes.len() {
                    self.doorbell_writes[self.doorbell_count] = value;
                }
                self.doorbell_count += 1;
            }
        }
    }

    #[test]
    fn verified_encodings_match_sass_sm86_inc_bit_for_bit() {
        // Cross-check verified instruction comments in sass_sm86.inc verbatim:
        // LOP3.LUT R0, R10, 0x1f, RZ, 0xc0, PT
        assert_eq!(
            Sm86Inst::lop3_i(
                Reg::R0,
                Reg::R10,
                0x1f,
                Lop3Lut::AND,
                CtrlWord::from_raw_hi(0x000f_e200_0000_0000),
                Pred::PT
            ),
            Sm86Inst::from_words(0x0000_001f_0a00_7812, 0x000f_e200_078e_c0ff)
        );
        // PRMT R11, R18, 0x9990, RZ
        assert_eq!(
            Sm86Inst::prmt_i(
                Reg::R11,
                Reg::R18,
                0x9990,
                Reg::RZ,
                CtrlWord::from_raw_hi(0x000f_e400_0000_0000),
                Pred::PT
            ),
            Sm86Inst::from_words(0x0000_9990_120b_7816, 0x000f_e400_0000_00ff)
        );
        // IDP.4A.S8.S8 R7, R0, R5, R4
        assert_eq!(
            Sm86Inst::idp4a_s8(
                Reg::R7,
                Reg::R0,
                Reg::R5,
                Reg::R4,
                CtrlWord::from_raw_hi(0x000f_e200_0000_0000),
                Pred::PT
            ),
            Sm86Inst::from_words(0x0000_0005_0007_7226, 0x000f_e200_0000_0604)
        );
        // IMMA.16832.S8.S8 R8, R4.ROW, R2.COL, RZ
        assert_eq!(
            Sm86Inst::imma_16832_s8(
                Reg::R8,
                Reg::R4,
                Reg::R2,
                Reg::RZ,
                CtrlWord::from_raw_hi(0x001f_ee00_0000_0000),
                Pred::PT
            ),
            Sm86Inst::from_words(0x0000_0002_0408_7237, 0x001f_ee00_0040_5cff)
        );
        // ISETP.GE.U32.AND P0, PT, R4, R7, PT
        assert_eq!(
            Sm86Inst::isetp_u32_r(
                CmpOp::Ge,
                Pred::P0,
                Reg::R4,
                Reg::R7,
                CtrlWord::from_raw_hi(0x008f_c800_0000_0000),
                Pred::PT
            ),
            Sm86Inst::from_words(0x0000_0007_0400_720c, 0x008f_c800_03f0_6070)
        );
        // I2IP.S8.S32.SAT R8, R32, R11, RZ
        assert_eq!(
            Sm86Inst::i2ip_s8_s32_sat(
                Reg::R8,
                Reg::R32,
                Reg::R11,
                Reg::RZ,
                CtrlWord::alu(1),
                Pred::PT
            )
            .lo,
            0x0000_000b_2008_7239
        );
        // SHFL.BFLY PT, R3, R3, 16, 0x1f
        assert_eq!(
            Sm86Inst::shfl_bfly(Reg::R3, Reg::R3, 16, CtrlWord::wr(0, 4), Pred::PT).lo,
            0x0e00_1f00_0303_7f89
        );
        // BRA -16 matches S_END_KERNEL sentinel
        assert_eq!(
            Sm86Inst::bra(-16, Pred::PT, CtrlWord::yld(0)),
            Sm86Inst::end_kernel_branch()
        );
    }

    #[test]
    fn smoke_hello_kernel_matches_hello_kernel_inc_exact_words() {
        let em = emit_smoke_hello_kernel();
        assert_eq!(em.insn_count(), 17);
        assert_eq!(em.byte_len(), SMOKE_HELLO_BYTES);

        // Manually evaluated directly from hello_kernel.inc + sass_sm86.inc:
        let expected: [(u64, u64); 17] = [
            // S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
            (0x0000_0000_0000_7919, CtrlWord::wr(0, 1).bits() | (0x21 << 8)),
            // S_MOV_C0 R2, 0x160, CTRL_ALU(2) -> (0x160 >> 2) = 0x58 at lo[53:40]
            (0x0000_5800_ff02_7624, CtrlWord::alu(2).bits() | 0x078e_00ff),
            // S_MOV_C0 R3, 0x164, CTRL_ALU(2) -> (0x164 >> 2) = 0x59 at lo[53:40]
            (0x0000_5900_ff03_7624, CtrlWord::alu(2).bits() | 0x078e_00ff),
            // S_MOV_C0 R4, 0x168, CTRL_ALU(4) -> (0x168 >> 2) = 0x5a at lo[53:40]
            (0x0000_5a00_ff04_7624, CtrlWord::alu(4).bits() | 0x078e_00ff),
            // S_IMAD_WIDE_U32_I R6, R0, 4, R2, CTRL_WAIT(1, 6)
            (0x0000_0004_0006_7825, CtrlWord::wait(1, 6).bits() | 0x078e_0002),
            // S_IMAD_I R5, R0, 3, R4, CTRL_ALU(6)
            (0x0000_0003_0005_7824, CtrlWord::alu(6).bits() | 0x078e_0004),
            // S_STG_E R6, 0, R5, CTRL_ALU(6)
            (0x0000_0005_0600_7986, CtrlWord::alu(6).bits() | 0x0c10_193f),
            // S_EXIT PRED_PT, CTRL_ALU(5)
            (0x0000_0000_0000_794d, CtrlWord::alu(5).bits() | 0x0380_0000),
            // S_END_KERNEL: 1 self-branch + 8 S_NOP CTRL_YLD(0)
            (0xffff_fff0_0000_7947, 0x000f_c000_0383_ffff),
            (0x7918, CtrlWord::yld(0).bits()),
            (0x7918, CtrlWord::yld(0).bits()),
            (0x7918, CtrlWord::yld(0).bits()),
            (0x7918, CtrlWord::yld(0).bits()),
            (0x7918, CtrlWord::yld(0).bits()),
            (0x7918, CtrlWord::yld(0).bits()),
            (0x7918, CtrlWord::yld(0).bits()),
            (0x7918, CtrlWord::yld(0).bits()),
        ];

        for (i, &(lo, hi)) in expected.iter().enumerate() {
            assert_eq!(em.insn(i), Some(Sm86Inst::from_words(lo, hi)), "insn {i}");
        }

        // Verify pad_256 aligns 272 -> 512 bytes using S_NOP CTRL_YLD(0).
        let mut padded = em.clone();
        padded.pad_256().unwrap();
        assert_eq!(padded.byte_len(), 512);
        assert_eq!(padded.prefetch_bytes(), 512);
        for i in 17..32 {
            assert_eq!(padded.insn(i), Some(Sm86Inst::nop(CtrlWord::yld(0))));
        }
    }

    #[test]
    fn barrett_magic_and_sass_center_mod_exact_across_all_moduli() {
        let test_vals: [i32; 17] = [
            0,
            1,
            -1,
            2,
            -2,
            127,
            -127,
            128,
            -128,
            255,
            -255,
            65535,
            -65535,
            1_000_000_007,
            -1_000_000_007,
            i32::MAX,
            i32::MIN,
        ];

        for m in 2..=255u8 {
            let (magic, post_mul) = barrett_magic_for_modulus(m).unwrap();
            let m32 = m as u32;
            let half = m32 / 2;

            for &acc in &test_vals {
                // Simulate the exact SASS instruction sequence emitted in emit_center_mod_and_store_i8:
                let is_neg = acc < 0;
                let abs_acc: u32 = if is_neg { 0u32.wrapping_sub(acc as u32) } else { acc as u32 };
                let p1_hi: u32 = (((abs_acc as u64) * (magic as u64)) >> 32) as u32;
                let p2: u64 = (p1_hi as u64) * (post_mul as u64);
                let p2_lo: u32 = p2 as u32;
                let p2_hi: u32 = (p2 >> 32) as u32;
                let q: u32 = (p2_lo >> 7) | (p2_hi << 25);
                assert_eq!(q, abs_acc / m32, "quotient mismatch for abs={abs_acc} m={m}");

                let rem = abs_acc.wrapping_sub(q.wrapping_mul(m32));
                assert!(rem < m32);
                let euclid = if is_neg && rem != 0 { m32 - rem } else { rem };
                let centered = if (euclid as i32) > (half as i32) {
                    (euclid as i32) - (m32 as i32)
                } else {
                    euclid as i32
                } as i8;

                assert_eq!(
                    centered,
                    center_mod_i8(acc, m),
                    "center_mod mismatch for acc={acc} m={m}"
                );
            }
        }
    }

    #[test]
    fn ozaki_const_buf0_layout_and_serialization() {
        let cbuf = OzakiConstBuf0::new_for_slice(
            0x0001_0000_1000_0000,
            0x0001_0000_2000_0000,
            0x0001_0000_3000_0000,
            64,
            128,
            256,
            251,
            3,
        )
        .unwrap();

        let mut bytes = [0xffu8; OZAKI_CBUF0_SIZE];
        let written = cbuf.write_into(&mut bytes).unwrap();
        assert_eq!(written, 768);

        assert_eq!(rd64(&bytes, 0x18), Some(M2_GPU_SHARED_MEM_WINDOW));
        assert_eq!(rd64(&bytes, 0x20), Some(M2_GPU_LOCAL_MEM_WINDOW));
        assert_eq!(rd64(&bytes, 0x28), Some(M2_LOCAL_STACK_BASE));
        assert_eq!(rd64(&bytes, 0x160), Some(0x0001_0000_1000_0000));
        assert_eq!(rd64(&bytes, 0x168), Some(0x0001_0000_2000_0000));
        assert_eq!(rd64(&bytes, 0x170), Some(0x0001_0000_3000_0000));
        assert_eq!(rd32(&bytes, 0x178), Some(64));
        assert_eq!(rd32(&bytes, 0x17c), Some(128));
        assert_eq!(rd32(&bytes, 0x180), Some(256));
        assert_eq!(rd32(&bytes, 0x184), Some(251));
        let (magic, post) = barrett_magic_for_modulus(251).unwrap();
        assert_eq!(rd32(&bytes, 0x188), Some(magic));
        assert_eq!(rd32(&bytes, 0x18c), Some(post));
        assert_eq!(rd32(&bytes, 0x190), Some(125));
        assert_eq!(rd32(&bytes, 0x194), Some(3));
    }

    #[test]
    fn ozaki_gpu_dispatcher_stages_dependent_chain_and_flushes_once() {
        let sched = solve_int8_schedule(FP64_MANTISSA_BITS, 4096).unwrap();
        let n_mod = sched.len();
        assert_eq!(n_mod, 16);

        let mut gpfifo = AlignedBuf::<128>::zeroed(); // 16 slots
        let mut userd = AlignedBuf::<512>::zeroed();
        let mut pb = AlignedBuf::<512>::zeroed();
        let mut qmd = AlignedBuf::<{ MAX_MODULI * 256 }>::zeroed();
        let mut sem = AlignedBuf::<64>::zeroed();
        let mut cbuf0_mem = AlignedBuf::<{ MAX_MODULI * OZAKI_CBUF0_SIZE }>::zeroed();
        let mut bar0 = MockBar0::new();

        const VA_PB: u64 = 0x0000_0010_0002_0000;
        const VA_QMD: u64 = 0x0000_0010_0004_0000;
        const VA_SEM: u64 = 0x0000_0010_0006_0000;
        const VA_PROG: u64 = 0x0000_0010_0008_0000;
        const VA_CBUF0: u64 = 0x0000_0010_000A_0000;
        const VA_PROG_SEM0: u64 = 0x0000_0010_000C_0000;
        const VA_PROG_SEM1: u64 = 0x0000_0010_000C_0010;

        let mut ring = ComputeSubmitRing::new(
            &mut gpfifo.0,
            16,
            &mut userd.0,
            &mut pb.0,
            VA_PB,
            &mut qmd.0,
            VA_QMD,
            &mut sem.0,
            VA_SEM,
        )
        .unwrap();

        let gemm_kern = emit_ozaki_int8_gemm_kernel();
        assert!(gemm_kern.byte_len() > 0 && gemm_kern.byte_len() <= 2048);

        let (m, n, k) = (48u32, 32u32, 64u32);
        let slices = OzakiGemmSlices::packed(
            0x0000_0010_1000_0000,
            0x0000_0010_2000_0000,
            0x0000_0010_3000_0000,
            m,
            n,
            k,
        )
        .unwrap();

        // Dispatch an anytime 8-slice truncated FP32+ prefix first.
        let spec = OzakiDispatchSpec {
            kernel_kind: OzakiKernelKind::Idp4a16x16,
            program_gpu_va: VA_PROG,
            program_prefetch_bytes: gemm_kern.prefetch_bytes(),
            m,
            n,
            k,
            active_slices: Some(8),
            release0_sem_va: VA_PROG_SEM0,
            release0_base_payload: 100,
            release1_sem_va: Some(VA_PROG_SEM1),
            domain_id: 7,
        };

        let receipt = OzakiGpuDispatcher::stage_gemm_dispatch(
            &sched,
            &spec,
            &slices,
            &mut cbuf0_mem.0,
            VA_CBUF0,
            &mut ring,
        )
        .unwrap();

        assert_eq!(receipt.fence_seq, 1);
        assert_eq!(receipt.active_slices, 8);
        assert_eq!(receipt.cbuf0_bytes_written, 8 * OZAKI_CBUF0_SIZE);
        assert!(receipt.achieved_operand_bits >= FP32_MANTISSA_BITS);
        assert_eq!(ring.pending_count(), 1);
        assert_eq!(ring.qmd_used(), 8);
        assert_eq!(bar0.doorbell_count, 0);

        // Flush entire 8-QMD DEPENDENT_QMD0 chain with ONE doorbell write.
        assert_eq!(ring.flush_batch(&mut bar0, 0x4242).unwrap(), 1);
        assert_eq!(bar0.doorbell_count, 1);
        assert_eq!(bar0.doorbell_writes[0], 0x4242);

        // Verify QMD chain slots and per-slice cbuf0 payloads inside the ring.
        for s in 0..8usize {
            let q = ring.qmd_at_slot(s).unwrap();
            assert_eq!(q.sass_version(), SASS_VERSION_SM86);
            assert_eq!(q.program_address(), VA_PROG);
            assert_eq!(q.cta_raster(), (2, 3, 1)); // ceil(32/16)=2, ceil(48/16)=3
            assert_eq!(q.cta_thread_dim(), (256, 1, 1));
            let cb = q.constant_buffer(0).unwrap();
            assert!(cb.valid && cb.invalidate);
            assert_eq!(cb.size_bytes, OZAKI_CBUF0_SIZE as u32);
            assert_eq!(cb.gpu_va, VA_CBUF0 + (s as u64) * (OZAKI_CBUF0_SIZE as u64));

            assert_eq!(q.release0().payload, 100 + (s as u64) + 1);
            assert!(q.release1().enabled);
            if s + 1 < 8 {
                assert_eq!(q.dependent_qmd0(), Some(VA_QMD + ((s + 1) as u64) * 256));
            } else {
                assert_eq!(q.dependent_qmd0(), None);
            }

            let cbuf_off = s * OZAKI_CBUF0_SIZE;
            assert_eq!(
                rd32(&cbuf0_mem.0, cbuf_off + 0x184),
                Some(sched.moduli()[s] as u32)
            );
            assert_eq!(
                rd64(&cbuf0_mem.0, cbuf_off + 0x160),
                Some(0x0000_0010_1000_0000 + (s as u64) * (m as u64) * (k as u64))
            );
        }

        // Also test full RRNS Tensor Core IMMA dispatch after reclaiming or fresh ring.
        let rrns = solve_int8_schedule_rrns(FP32_MANTISSA_BITS, 4096, 2).unwrap();
        let imma_kern = emit_ozaki_imma_gemm_kernel();
        assert!(imma_kern.byte_len() > 0);
        let spec_imma = OzakiDispatchSpec {
            kernel_kind: OzakiKernelKind::Imma32x16,
            program_gpu_va: VA_PROG + 4096,
            program_prefetch_bytes: imma_kern.prefetch_bytes(),
            m: 64,
            n: 32,
            k: 64,
            active_slices: None,
            release0_sem_va: VA_PROG_SEM0,
            release0_base_payload: 0,
            release1_sem_va: None,
            domain_id: 9,
        };
        let r2 = OzakiGpuDispatcher::stage_gemm_dispatch(
            &rrns,
            &spec_imma,
            &slices,
            &mut cbuf0_mem.0,
            VA_CBUF0,
            &mut ring,
        )
        .unwrap();
        assert_eq!(r2.active_slices, rrns.len());
        assert_eq!(ring.flush_batch(&mut bar0, 0x4243).unwrap(), 1);
        assert_eq!(bar0.doorbell_count, 2);

        // Verify tail QMD used RELEASE1 for ring fence because RELEASE1 was free.
        let tail_slot = 8 + rrns.len() - 1;
        let tail_qmd = ring.qmd_at_slot(tail_slot).unwrap();
        assert_eq!(tail_qmd.release0().gpu_va, VA_PROG_SEM0);
        assert_eq!(tail_qmd.release0().payload, rrns.len() as u64);
        assert_eq!(tail_qmd.release1().gpu_va, VA_SEM);
        assert_eq!(tail_qmd.release1().payload, r2.fence_seq);
    }

    #[test]
    fn emitted_kernels_pad_256_cleanly() {
        let mut copy_k = KernelEmitter::<32>::new();
        emit_copy_check_kernel_into(&mut copy_k).unwrap();
        assert_eq!(copy_k.insn(copy_k.insn_count() - 9), Some(Sm86Inst::end_kernel_branch()));
        copy_k.pad_256().unwrap();
        assert_eq!(copy_k.byte_len() % 256, 0);

        let mut gemm_k = KernelEmitter::<128>::new();
        emit_ozaki_int8_gemm_kernel_into(&mut gemm_k).unwrap();
        assert_eq!(gemm_k.insn(gemm_k.insn_count() - 9), Some(Sm86Inst::end_kernel_branch()));
        gemm_k.pad_256().unwrap();
        assert_eq!(gemm_k.byte_len() % 256, 0);

        let mut imma_k = KernelEmitter::<512>::new();
        emit_ozaki_imma_gemm_kernel_into(&mut imma_k).unwrap();
        assert_eq!(imma_k.insn(imma_k.insn_count() - 9), Some(Sm86Inst::end_kernel_branch()));
        imma_k.pad_256().unwrap();
        assert_eq!(imma_k.byte_len() % 256, 0);
    }

    #[test]
    fn smoke_hello_cbuf0_and_dispatcher_fail_closed_guards() {
        let hello_cb = SmokeHelloConstBuf0::new(0x0000_0010_0005_0000, 0x1000);
        let mut buf = [0u8; OZAKI_CBUF0_SIZE];
        assert_eq!(hello_cb.write_into(&mut buf).unwrap(), OZAKI_CBUF0_SIZE);
        assert_eq!(rd64(&buf, 0x160), Some(0x0000_0010_0005_0000));
        assert_eq!(rd32(&buf, 0x168), Some(0x1000));

        // KernelEmitter fails closed when full or branch offset unaligned.
        let mut tiny = KernelEmitter::<1>::new();
        tiny.emit(Sm86Inst::nop(CtrlWord::alu(1))).unwrap();
        assert!(matches!(
            tiny.emit(Sm86Inst::nop(CtrlWord::alu(1))),
            Err(Error::BufferTooSmall { .. })
        ));
        assert!(tiny.patch_bra(4, 16, Pred::PT, CtrlWord::alu(5)).is_err());

        // Dispatcher fails closed on invalid dimensions, misaligned cbuf0, or K > k_max.
        let sched = solve_int8_schedule(FP32_MANTISSA_BITS, 64).unwrap();
        let mut gpfifo = AlignedBuf::<128>::zeroed();
        let mut userd = AlignedBuf::<512>::zeroed();
        let mut pb = AlignedBuf::<512>::zeroed();
        let mut qmd = AlignedBuf::<2048>::zeroed();
        let mut sem = AlignedBuf::<64>::zeroed();
        let mut cbuf0_mem = AlignedBuf::<{ MAX_MODULI * OZAKI_CBUF0_SIZE }>::zeroed();
        let mut ring = ComputeSubmitRing::new(
            &mut gpfifo.0,
            16,
            &mut userd.0,
            &mut pb.0,
            0x10_0002_0000,
            &mut qmd.0,
            0x10_0004_0000,
            &mut sem.0,
            0x10_0006_0000,
        )
        .unwrap();

        let slices = OzakiGemmSlices::packed(0x10_1000_0000, 0x10_2000_0000, 0x10_3000_0000, 16, 16, 16).unwrap();
        let mut spec = OzakiDispatchSpec {
            kernel_kind: OzakiKernelKind::Idp4a16x16,
            program_gpu_va: 0x10_0008_0000,
            program_prefetch_bytes: 1792,
            m: 16,
            n: 16,
            k: 65, // > schedule.k_max() (64)
            active_slices: None,
            release0_sem_va: 0x10_000C_0000,
            release0_base_payload: 0,
            release1_sem_va: None,
            domain_id: 1,
        };
        assert!(OzakiGpuDispatcher::stage_gemm_dispatch(
            &sched,
            &spec,
            &slices,
            &mut cbuf0_mem.0,
            0x10_000A_0000,
            &mut ring,
        )
        .is_err());

        spec.k = 16;
        // Misaligned cbuf0 GPU VA (must be 16-byte aligned)
        assert!(OzakiGpuDispatcher::stage_gemm_dispatch(
            &sched,
            &spec,
            &slices,
            &mut cbuf0_mem.0,
            0x10_000A_0008,
            &mut ring,
        )
        .is_err());
        assert_eq!(ring.pending_count(), 0);
        assert_eq!(ring.qmd_used(), 0);
    }
}
