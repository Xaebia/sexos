// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Gen11/Gen12 (Tiger Lake) Quick Sync Video (`VCS0` VDBox) & `VECS0`/SFC
//! command-streamer ring builder, surface descriptors, and hardware probe.
//!
//! References studied for hardware register & command packet layout (no code copied):
//! - Linux `i915` (`drivers/gpu/drm/i915/`, MIT):
//!   - `gt/intel_engine_cs.c`: `intel_engines_init_mmio`, `intel_engine_init_registers`,
//!     `engine_mask` & `GEN11_GT_VEBOX_VDBOX_DISABLE` fuse probing (`intel_gt_init_hw`).
//!   - `gt/intel_engine_regs.h`: `GEN11_BSD_RING_BASE` (`0x1c0000`),
//!     `GEN11_BSD3_RING_BASE` (`0x1c4000`), `GEN11_VEBOX_RING_BASE` (`0x1c8000`),
//!     `GEN11_VCS_SFC_LOCK_STATUS`, `GEN12_SFC_DONE`, `RING_EXECLIST_*`.
//!   - `gt/intel_gt_regs.h`: `GEN11_GT_VEBOX_VDBOX_DISABLE` (`0x9140`),
//!     `FORCEWAKE_MEDIA_VDBOX_GEN11`, `FORCEWAKE_MEDIA_VEBOX_GEN11`.
//!   - `gt/intel_lrc.c`: `gen12_xcs_offsets`, `gen12_init_regs`, execlist context layout.
//!   - `gt/intel_engine_types.h`: `VIDEO_DECODE_CLASS`, `VIDEO_ENHANCE_CLASS`.
//!   - `gt/uc/intel_guc_submission.c` & `gt/uc/intel_guc_hwconfig.c`: studied for GuC-VDBox
//!     interface boundaries (SexOS drives `VCS0` / `VECS0` via Gen12 execlists without GuC).
//! - Intel Tiger Lake PRM Vol 2c ("Command Reference: Registers") & Vol 11 ("Media").
//! - `intel-media-driver` (`iHD`, MIT, `media_driver/agnostic/gen12/hw/`):
//!   - `vdbox/mhw_vdbox_mfx_g12_X.cpp` & `mhw_vdbox_mfx_hwcmd_g12_X.h`:
//!     `AddMfxPipeModeSelectCmd`, `AddMfxSurfaceCmd`, `AddMfxPipeBufAddrCmd`,
//!     `AddMfxIndObjBaseAddrCmd`, `AddMfxAvcImgCmd`, `AddMfdAvcBsdObjectCmd`.
//!   - `vdbox/mhw_vdbox_hcp_g12_X.cpp` & `mhw_vdbox_hcp_hwcmd_g12_X.h`:
//!     `AddHcpPipeModeSelectCmd`, `AddHcpSurfaceCmd`, `AddHcpIndObjBaseAddrCmd`,
//!     `AddHcpPicStateCmd`, `AddHcpSliceStateCmd`, `AddHcpBsdObjectCmd`.
//!   - `vdbox/mhw_vdbox_avp_g12_X.cpp` & `mhw_vdbox_avp_hwcmd_g12_X.h`:
//!     `AddAvpPipeModeSelectCmd`, `AddAvpSurfaceCmd`, `AddAvpIndObjBaseAddrCmd`,
//!     `AddAvpPicStateCmd`, `AddAvpTileCodingCmd`, `AddAvpBsdObjectCmd`.
//!   - `vdbox/mhw_vdbox_vdenc_hwcmd_g12_X.h` (checked encode/decode opcode split; decode-only).
//!   - `mhw_vebox_g12_X.cpp` / `mhw_vebox_hwcmd_g12_X.h`: `AddVeboxSurfaceStateCmd`.
//!   - `mhw_sfc_g12_X.cpp` / `mhw_sfc_hwcmd_g12_X.h`: `AddSfcLockCmd`, `AddSfcStateCmd`,
//!     `AddSfcFrameStartCmd`.
//!
//! All register reads/writes go through [`Mmio`] and all GPU memory writes go through
//! [`Memory`], enabling deterministic host replay & golden pushbuffer tests.

use crate::blit::{
    forcewake, write_page_table, Area, Memory, Status, CONTEXT_PAGES, MI_BATCH_BUFFER_END,
    MI_NOOP, PAT, PAT_INDEX, RING_BYTES, RING_FAULT,
};
use crate::{Error, Mmio};

/// MMIO base of Gen11/Gen12 Video Decode Box 0 (`VCS0` = `GEN11_BSD_RING_BASE`).
pub const VCS0: u32 = 0x1c_0000;
/// MMIO base of Gen11/Gen12 Video Decode Box 2 (`VCS2` = `GEN11_BSD3_RING_BASE`).
pub const VCS2: u32 = 0x1c_4000;
/// MMIO base of Gen11/Gen12 Video Enhancement Box 0 (`VECS0` = `GEN11_VEBOX_RING_BASE`).
pub const VECS0: u32 = 0x1c_8000;

/// Fuse register disabling individual VDBox/VeBox slices (`i915` `GEN11_GT_VEBOX_VDBOX_DISABLE`).
/// Bits [7:0] disable VCS0..VCS7 (bit `i` = 1 => disabled); bits [19:16] disable VECS0..VECS3.
pub const GEN11_GT_VEBOX_VDBOX_DISABLE: u32 = 0x9140;
pub const GEN11_VDBOX_DISABLE_MASK: u32 = 0x00ff;
pub const GEN11_VEBOX_DISABLE_MASK: u32 = 0x000f << 16;

/// Media GT forcewake request/ack registers (`i915` `FORCEWAKE_MEDIA_VDBOX_GEN11`,
/// `FORCEWAKE_MEDIA_VEBOX_GEN11`).
pub const FORCEWAKE_MEDIA_VDBOX0: u32 = 0xa540;
pub const FORCEWAKE_ACK_MEDIA_VDBOX0: u32 = 0x13_0090;
pub const FORCEWAKE_MEDIA_VEBOX0: u32 = 0xa560;
pub const FORCEWAKE_ACK_MEDIA_VEBOX0: u32 = 0x13_00b0;
const FORCEWAKE_KERNEL: u32 = 1;

/// VCS0 -> SFC lock status (`GEN11_VCS_SFC_LOCK_STATUS`) and SFC0 done (`GEN12_SFC_DONE(0)`).
pub const GEN11_VCS0_SFC_LOCK_STATUS: u32 = 0x1c_0894;
pub const GEN12_SFC_DONE0: u32 = 0x1c_e000;

// Shared Gen12 CS register offsets relative to engine MMIO base (`VCS0` / `VECS0`).
const RING_TAIL: u32 = 0x30;
const RING_HEAD: u32 = 0x34;
const RING_ACTHD: u32 = 0x74;
const RING_HWS_PGA: u32 = 0x80;
const RING_HWSTAM: u32 = 0x98;
const RING_MI_MODE: u32 = 0x9c;
const RING_EIR: u32 = 0xb0;
const RING_ESR: u32 = 0xb8;
const RING_EXECLIST_STATUS_LO: u32 = 0x234;
const RING_EXECLIST_STATUS_HI: u32 = 0x238;
const RING_MODE_GEN7: u32 = 0x29c;
const RING_CONTEXT_STATUS_PTR: u32 = 0x3a0;
const RING_EXECLIST_SQ: u32 = 0x510;
const RING_EXECLIST_CONTROL: u32 = 0x550;

const GEN11_GFX_DISABLE_LEGACY_MODE: u32 = 1 << 3;
const STOP_RING: u32 = 1 << 8;
const EL_CTRL_LOAD: u32 = 1;

const fn masked_on(bits: u32) -> u32 {
    (bits << 16) | bits
}
const fn masked_off(bits: u32) -> u32 {
    bits << 16
}

// Execlists context image layout (`gen12_xcs_offsets` in `i915/gt/intel_lrc.c`).
const CTX_CONTEXT_CONTROL: usize = 0x03;
const CTX_RING_HEAD: usize = 0x05;
const CTX_RING_TAIL: usize = 0x07;
const CTX_RING_START: usize = 0x09;
const CTX_RING_CTL: usize = 0x0b;
const CTX_PDP0_UDW: usize = 0x31;
const CTX_PDP0_LDW: usize = 0x33;
const CTX_MI_MODE: usize = 0x60;
const CTX_CTRL_ENGINE_CTX_RESTORE_INHIBIT: u32 = 1 << 0;
const CTX_CTRL_INHIBIT_SYN_CTX_SWITCH: u32 = 1 << 3;
const XCS_OFFSETS: [(usize, &[u32]); 2] = [
    (
        1,
        &[
            0x244, 0x034, 0x030, 0x038, 0x03c, 0x168, 0x140, 0x110, 0x1c0, 0x1c4, 0x1c8, 0x180,
            0x2b4,
        ],
    ),
    (5, &[0x3a8, 0x28c, 0x288, 0x284, 0x280, 0x27c, 0x278, 0x274, 0x270]),
];

const CTX_VALID: u32 = 1 << 0;
const CTX_FORCE_RESTORE: u32 = 1 << 2;
const CTX_LEGACY_64B: u32 = 3 << 3;
const CTX_PRIVILEGE: u32 = 1 << 8;

/// `i915/gt/intel_engine_types.h`: `VIDEO_DECODE_CLASS = 1`, `VIDEO_ENHANCE_CLASS = 2`.
pub const ENGINE_CLASS_VIDEO_DECODE: u32 = 1;
pub const ENGINE_CLASS_VIDEO_ENHANCE: u32 = 2;
/// Upper context descriptor dword: SW ctx id = 1 (bits 37+), class in bits [63:61] (hi [31:29]).
pub const CCID_VCS0: u32 = (1 << (37 - 32)) | (ENGINE_CLASS_VIDEO_DECODE << (61 - 32));
pub const CCID_VECS0: u32 = (1 << (37 - 32)) | (ENGINE_CLASS_VIDEO_ENHANCE << (61 - 32));

const PAGE: u64 = 4096;
const HWS_CSB: u64 = 0x10 * 4;
const HWS_CSB_WRITE: u64 = 0x2f * 4;
const CSB_ENTRIES: u32 = 12;
pub const HWS_SEQNO: u64 = 0x40 * 4;
const PPHWSP_SCRATCH: u32 = 0x34 * 4;

const fn mi(op: u32, flags: u32) -> u32 {
    (op << 23) | flags
}
const MI_USER_INTERRUPT: u32 = mi(0x02, 0);
const MI_ARB_CHECK: u32 = mi(0x05, 0);
const MI_ARB_ON_OFF: u32 = mi(0x08, 0);
const MI_ARB_ENABLE: u32 = 1;
const MI_FLUSH_DW: u32 = mi(0x26, 1);
const MI_FLUSH_DW_STORE_INDEX: u32 = 1 << 21;
const MI_INVALIDATE_TLB: u32 = 1 << 18;
const MI_FLUSH_DW_OP_STOREDW: u32 = 1 << 14;
const MI_FLUSH_DW_USE_GTT: u32 = 1 << 2;
const fn mi_lri(count: u32) -> u32 {
    mi(0x22, 2 * count - 1)
}
const MI_LRI_FORCE_POSTED: u32 = 1 << 12;
const MI_LRI_LRM_CS_MMIO: u32 = 1 << 19;
const fn preparser_disable(on: bool) -> u32 {
    MI_ARB_CHECK | (1 << 8) | (on as u32)
}

/// Gen12 `GFXPIPE` / `PARALLEL_VIDEO_PIPE` media instruction DW0 encoder:
/// - `[31:29]` Instruction Type = `3` (`GFXPIPE`)
/// - `[28:27]` Pipeline Type = `2` (Media/Video)
/// - `[26:23]` Media Instruction Opcode (`0` = MFX common, `1` = MFX AVC, `4` = VEBOX, `7` = HCP, `8` = AVP, `10` = SFC)
/// - `[22:21]` SubOpA (`0..=3`)
/// - `[20:16]` SubOpB (`0..=31`)
/// - `[11:0]` DWord length - 2 (total packet dwords minus 2)
pub const fn media_cmd(opcode: u32, sub_op_a: u32, sub_op_b: u32, total_dwords: u32) -> u32 {
    (3 << 29)
        | (2 << 27)
        | ((opcode & 0xf) << 23)
        | ((sub_op_a & 0x3) << 21)
        | ((sub_op_b & 0x1f) << 16)
        | (total_dwords.saturating_sub(2) & 0xfff)
}

// Media opcodes (`intel-media-driver` g12_X hwcmd headers).
pub const OPCODE_MFX_COMMON: u32 = 0;
pub const OPCODE_MFX_AVC: u32 = 1;
pub const OPCODE_VEBOX: u32 = 4;
pub const OPCODE_HCP: u32 = 7;
pub const OPCODE_AVP: u32 = 8;
pub const OPCODE_SFC: u32 = 10;

/// Canonical Gen12 VDBox/VeBox/SFC DW0 command headers (before length bits).
pub mod cmd {
    use super::*;
    // MFX (H.264/AVC)
    pub const MFX_PIPE_MODE_SELECT_DW0: u32 = media_cmd(OPCODE_MFX_COMMON, 0, 0, 5);
    pub const MFX_SURFACE_STATE_DW0: u32 = media_cmd(OPCODE_MFX_COMMON, 0, 1, 6);
    pub const MFX_PIPE_BUF_ADDR_STATE_DW0: u32 = media_cmd(OPCODE_MFX_COMMON, 0, 2, 16);
    pub const MFX_IND_OBJ_BASE_ADDR_STATE_DW0: u32 = media_cmd(OPCODE_MFX_COMMON, 0, 3, 11);
    pub const MFX_AVC_IMG_STATE_DW0: u32 = media_cmd(OPCODE_MFX_AVC, 0, 0, 16);
    pub const MFX_AVC_SLICE_STATE_DW0: u32 = media_cmd(OPCODE_MFX_AVC, 0, 3, 11);
    pub const MFD_AVC_BSD_OBJECT_DW0: u32 = media_cmd(OPCODE_MFX_AVC, 1, 8, 6);
    // HCP (HEVC / VP9)
    pub const HCP_PIPE_MODE_SELECT_DW0: u32 = media_cmd(OPCODE_HCP, 0, 0, 7);
    pub const HCP_SURFACE_STATE_DW0: u32 = media_cmd(OPCODE_HCP, 0, 1, 5);
    pub const HCP_IND_OBJ_BASE_ADDR_STATE_DW0: u32 = media_cmd(OPCODE_HCP, 0, 3, 12);
    pub const HCP_PIC_STATE_DW0: u32 = media_cmd(OPCODE_HCP, 1, 0, 16);
    pub const HCP_SLICE_STATE_DW0: u32 = media_cmd(OPCODE_HCP, 1, 4, 13);
    pub const HCP_BSD_OBJECT_DW0: u32 = media_cmd(OPCODE_HCP, 1, 8, 3);
    // AVP (AV1)
    pub const AVP_PIPE_MODE_SELECT_DW0: u32 = media_cmd(OPCODE_AVP, 0, 0, 6);
    pub const AVP_SURFACE_STATE_DW0: u32 = media_cmd(OPCODE_AVP, 0, 1, 5);
    pub const AVP_IND_OBJ_BASE_ADDR_STATE_DW0: u32 = media_cmd(OPCODE_AVP, 0, 3, 12);
    pub const AVP_PIC_STATE_DW0: u32 = media_cmd(OPCODE_AVP, 1, 16, 16);
    pub const AVP_TILE_CODING_DW0: u32 = media_cmd(OPCODE_AVP, 1, 21, 5);
    pub const AVP_BSD_OBJECT_DW0: u32 = media_cmd(OPCODE_AVP, 1, 24, 4);
    // VEBOX & SFC (NV12 -> RGBA CSC & scaling)
    pub const VEB_SURFACE_STATE_DW0: u32 = media_cmd(OPCODE_VEBOX, 0, 1, 9);
    pub const VEB_DI_IECP_DW0: u32 = media_cmd(OPCODE_VEBOX, 0, 6, 12);
    pub const SFC_LOCK_DW0: u32 = media_cmd(OPCODE_SFC, 0, 0, 2);
    pub const SFC_STATE_DW0: u32 = media_cmd(OPCODE_SFC, 0, 1, 16);
    pub const SFC_FRAME_START_DW0: u32 = media_cmd(OPCODE_SFC, 0, 4, 2);
}

/// Hardware video codecs supported by Gen12 Tiger Lake VDBox (`VCS0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VdboxCodec {
    H264Avc,
    Hevc,
    Vp9,
    Av1,
}

impl VdboxCodec {
    /// `MFX_PIPE_MODE_SELECT` DW1 Standard Select (`0 = MPEG2, 1 = VC1, 2 = AVC`).
    pub const fn mfx_standard_select(self) -> u32 {
        match self {
            Self::H264Avc => 2,
            Self::Hevc | Self::Vp9 | Self::Av1 => 0,
        }
    }

    /// `HCP_PIPE_MODE_SELECT` DW1 Codec Select (`0 = HEVC, 1 = VP9`).
    pub const fn hcp_codec_select(self) -> u32 {
        match self {
            Self::Hevc => 0,
            Self::Vp9 => 1,
            Self::H264Avc | Self::Av1 => 0,
        }
    }
}

/// Reason why Quick Sync VDBox/VeBox hardware decode is unavailable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeUnavailableReason {
    UnsupportedPciDevice,
    UnclaimedMmio,
    VdboxFusedOff,
}

/// Result of probing Gen11/Gen12 Quick Sync VDBox & VeBox/SFC capabilities via [`Mmio`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VdboxProbeResult {
    Available {
        vcs_mask: u8,
        vecs_mask: u8,
        sfc_available: bool,
        avc_mfx: bool,
        hevc_hcp: bool,
        vp9_hcp: bool,
        av1_avp: bool,
    },
    Unavailable(ProbeUnavailableReason),
}

impl VdboxProbeResult {
    pub const fn is_available(&self) -> bool {
        matches!(self, Self::Available { .. })
    }
}

/// Honest hardware capability probe for Gen12 Tiger Lake Quick Sync VDBox & VeBox/SFC.
pub struct HwDecodeProbe;

impl HwDecodeProbe {
    /// Probe the GPU MMIO BAR for enabled VDBox (`VCS0`) and VeBox (`VECS0`) slices.
    ///
    /// # Precondition (GT Forcewake)
    /// The caller must hold GT forcewake (via [`crate::blit::forcewake`] or an already-awake
    /// BAR0 GT domain) before calling `probe`; if RC6/GT power gating is active on `0x9140`,
    /// an unclaimed read returns `0xFFFF_FFFF`. Use [`Self::probe_with_forcewake`] if forcewake
    /// is not already held.
    ///
    /// Never fakes hardware availability: returns [`VdboxProbeResult::Unavailable`] on
    /// non-Gen12 PCI IDs, unclaimed MMIO (`0xFFFF_FFFF`), or fused-off media engines.
    pub fn probe(m: &mut impl Mmio, vendor: u16, device: u16) -> VdboxProbeResult {
        if !crate::supported(vendor, device) {
            return VdboxProbeResult::Unavailable(ProbeUnavailableReason::UnsupportedPciDevice);
        }
        let fuse = m.read(GEN11_GT_VEBOX_VDBOX_DISABLE);
        if fuse == u32::MAX {
            return VdboxProbeResult::Unavailable(ProbeUnavailableReason::UnclaimedMmio);
        }
        // TGL has up to 2 VDBoxes (VCS0 bit 0, VCS2 bit 2) and 1 VeBox (VECS0 bit 16).
        let disabled_vcs = (fuse & GEN11_VDBOX_DISABLE_MASK) as u8;
        let disabled_vecs = ((fuse & GEN11_VEBOX_DISABLE_MASK) >> 16) as u8;
        let vcs_mask = (!disabled_vcs) & 0b0000_0101;
        let vecs_mask = (!disabled_vecs) & 0b0000_0001;
        if vcs_mask == 0 {
            return VdboxProbeResult::Unavailable(ProbeUnavailableReason::VdboxFusedOff);
        }
        let sfc_available = (vecs_mask & 1) != 0;
        VdboxProbeResult::Available {
            vcs_mask,
            vecs_mask,
            sfc_available,
            avc_mfx: true,
            hevc_hcp: true,
            vp9_hcp: true,
            // Tiger Lake (Gen12) is the first Intel generation with hardware AV1 AVP decode.
            av1_avp: true,
        }
    }

    /// Acquire GT forcewake briefly, probe media fuse registers via [`Self::probe`], and
    /// release GT forcewake before returning.
    pub fn probe_with_forcewake(
        m: &mut impl Mmio,
        vendor: u16,
        device: u16,
        budget: u32,
    ) -> VdboxProbeResult {
        if !crate::supported(vendor, device) {
            return VdboxProbeResult::Unavailable(ProbeUnavailableReason::UnsupportedPciDevice);
        }
        if forcewake(m, true, budget).is_err() {
            return VdboxProbeResult::Unavailable(ProbeUnavailableReason::UnclaimedMmio);
        }
        let res = Self::probe(m, vendor, device);
        let _ = forcewake(m, false, budget);
        res
    }
}

/// Surface pixel format for VDBox decode targets and VeBox/SFC conversion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaSurfaceFormat {
    /// 8-bit 4:2:0 semi-planar Y + interleaved UV (`MFX_SURFACE_PLANAR_420_8` = 4, `SFC` input 0).
    Nv12,
    /// 10-bit 4:2:0 semi-planar Y + interleaved UV in 16-bit LE (`P010`).
    P010,
    /// 32-bit packed XRGB/RGBA8888 output (`SFC_OUTPUT_FORMAT_A8R8G8B8` = 1).
    Rgba8,
}

impl MediaSurfaceFormat {
    pub const fn mfx_surface_format(self) -> u32 {
        match self {
            Self::Nv12 => 4,
            Self::P010 => 12,
            Self::Rgba8 => 9,
        }
    }

    pub const fn hcp_surface_format(self) -> u32 {
        match self {
            Self::Nv12 => 4,
            Self::P010 => 13,
            Self::Rgba8 => 9,
        }
    }

    pub const fn min_stride(self, width: u32) -> u32 {
        match self {
            Self::Nv12 => width,
            Self::P010 => width.saturating_mul(2),
            Self::Rgba8 => width.saturating_mul(4),
        }
    }
}

/// Surface tiling mode in GPU memory (`MFX_SURFACE_STATE` DW2 / `SFC_STATE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceTiling {
    Linear = 0,
    TileX = 2,
    TileY = 3,
}

/// Validated zero-copy DMA / GGTT media surface descriptor for Gen12 VDBox & VeBox/SFC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaSurface {
    pub gpu_va: u64,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub uv_offset: u32,
    pub format: MediaSurfaceFormat,
    pub tiling: SurfaceTiling,
}

impl MediaSurface {
    /// Validate and construct a zero-copy Gen12 media surface descriptor.
    pub fn new(
        gpu_va: u64,
        width: u32,
        height: u32,
        stride: u32,
        uv_offset: u32,
        format: MediaSurfaceFormat,
        tiling: SurfaceTiling,
    ) -> Result<Self, Error> {
        if gpu_va == 0
            || gpu_va % PAGE != 0
            || width == 0
            || height == 0
            || width > 8192
            || height > 4320
            || stride % 64 != 0
            || stride < format.min_stride(width)
        {
            return Err(Error::BadArgument);
        }
        match format {
            MediaSurfaceFormat::Nv12 | MediaSurfaceFormat::P010 => {
                if width % 2 != 0 || height % 2 != 0 {
                    return Err(Error::BadArgument);
                }
                let y_bytes = stride.checked_mul(height).ok_or(Error::BadArgument)?;
                if uv_offset < y_bytes || uv_offset % 64 != 0 {
                    return Err(Error::BadArgument);
                }
            }
            MediaSurfaceFormat::Rgba8 => {
                if uv_offset != 0 {
                    return Err(Error::BadArgument);
                }
            }
        }
        Ok(Self {
            gpu_va,
            width,
            height,
            stride,
            uv_offset,
            format,
            tiling,
        })
    }

    pub fn total_bytes(&self) -> u64 {
        match self.format {
            MediaSurfaceFormat::Nv12 | MediaSurfaceFormat::P010 => {
                u64::from(self.uv_offset) + u64::from(self.stride) * u64::from(self.height / 2)
            }
            MediaSurfaceFormat::Rgba8 => u64::from(self.stride) * u64::from(self.height),
        }
    }
}

/// Bitstream slice descriptor for VDBox (`MFX` / `HCP` / `AVP`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VdboxBitstreamSlice {
    pub codec: VdboxCodec,
    pub bitstream_gpu_va: u64,
    pub byte_length: u32,
    pub bit_offset: u32,
    pub slice_index: u32,
    pub first_mb_in_slice: u32,
    pub qp: u8,
    pub intra_slice: bool,
    pub last_slice: bool,
}

impl VdboxBitstreamSlice {
    pub fn validate(&self) -> Result<(), Error> {
        if self.bitstream_gpu_va == 0
            || self.bitstream_gpu_va % 64 != 0
            || self.byte_length == 0
            || self.bit_offset >= 64
        {
            return Err(Error::BadArgument);
        }
        Ok(())
    }
}

/// Gen12 VeBox + SFC color-space conversion descriptor (NV12/P010 -> RGBA8888).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VeboxSfcJob {
    pub src: MediaSurface,
    pub dst: MediaSurface,
    pub bt709: bool,
}

impl VeboxSfcJob {
    pub fn new(src: MediaSurface, dst: MediaSurface, bt709: bool) -> Result<Self, Error> {
        if !matches!(src.format, MediaSurfaceFormat::Nv12 | MediaSurfaceFormat::P010)
            || dst.format != MediaSurfaceFormat::Rgba8
        {
            return Err(Error::BadArgument);
        }
        Ok(Self { src, dst, bt709 })
    }
}

/// Honest outcome of attempting hardware decode/CSC vs explicit software fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeDispatchOutcome {
    HardwareSubmitted { fence_seqno: u32 },
    SoftwareFallback(ProbeUnavailableReason),
}

/// Explicit fallback helper: checks hardware VDBox probe and falls back cleanly without
/// faking Quick Sync execution when hardware is unavailable.
pub fn probe_or_fallback(
    m: &mut impl Mmio,
    vendor: u16,
    device: u16,
) -> Result<VdboxProbeResult, ProbeUnavailableReason> {
    match HwDecodeProbe::probe(m, vendor, device) {
        ok @ VdboxProbeResult::Available { .. } => Ok(ok),
        VdboxProbeResult::Unavailable(why) => Err(why),
    }
}

/// Ask for media GT forcewake (`VDBOX0` / `VEBOX0`) and wait for ack.
pub fn media_forcewake(m: &mut impl Mmio, engine_base: u32, on: bool, budget: u32) -> Result<(), Error> {
    forcewake(m, on, budget)?;
    let (req, ack) = match engine_base {
        VCS0 => (FORCEWAKE_MEDIA_VDBOX0, FORCEWAKE_ACK_MEDIA_VDBOX0),
        VECS0 => (FORCEWAKE_MEDIA_VEBOX0, FORCEWAKE_ACK_MEDIA_VEBOX0),
        _ => return Err(Error::BadArgument),
    };
    m.write(
        req,
        if on {
            masked_on(FORCEWAKE_KERNEL)
        } else {
            masked_off(FORCEWAKE_KERNEL)
        },
    );
    crate::wait_for(
        m,
        ack,
        FORCEWAKE_KERNEL,
        if on { FORCEWAKE_KERNEL } else { 0 },
        budget,
    )
    .map(|_| ())
}

/// Write a Gen12 logical ring context for `VCS0` (`CCID_VCS0`) or `VECS0` (`CCID_VECS0`).
pub fn write_media_context(
    mem: &mut impl Memory,
    a: &Area,
    engine_base: u32,
    gpu_base: u64,
    dma_base: u64,
) {
    for i in 0..CONTEXT_PAGES * PAGE / 4 {
        mem.write(a.context + i * 4, 0);
    }
    let regs = a.context + PAGE;
    let mut i = 0usize;
    for (skip, offsets) in XCS_OFFSETS {
        i += skip;
        mem.write(
            regs + i as u64 * 4,
            mi_lri(offsets.len() as u32) | MI_LRI_FORCE_POSTED | MI_LRI_LRM_CS_MMIO,
        );
        i += 1;
        for &o in offsets {
            mem.write(regs + i as u64 * 4, engine_base + o);
            i += 2;
        }
    }
    mem.write(regs + i as u64 * 4, MI_BATCH_BUFFER_END | 1);
    let root = dma_base + a.tables;
    for (idx, v) in [
        (
            CTX_CONTEXT_CONTROL,
            masked_on(CTX_CTRL_INHIBIT_SYN_CTX_SWITCH)
                | masked_off(CTX_CTRL_ENGINE_CTX_RESTORE_INHIBIT)
                | CTX_CTRL_ENGINE_CTX_RESTORE_INHIBIT,
        ),
        (CTX_RING_START, (gpu_base + a.ring) as u32),
        (CTX_RING_HEAD, 0),
        (CTX_RING_TAIL, 0),
        (CTX_RING_CTL, (RING_BYTES - PAGE) as u32 | 1),
        (CTX_PDP0_UDW, (root >> 32) as u32),
        (CTX_PDP0_LDW, root as u32),
        (CTX_MI_MODE + 1, masked_off(STOP_RING)),
    ] {
        mem.write(regs + idx as u64 * 4, v);
    }
    mem.flush(a.context, CONTEXT_PAGES * PAGE);
}

/// Gen12 Quick Sync `VCS0` VDBox + `VECS0`/SFC command-streamer ring builder and executor.
pub struct VdboxEngine {
    engine_base: u32,
    ccid: u32,
    area: Area,
    gpu_base: u64,
    write: u64,
    tail: u64,
    job: [u32; 512],
    len: usize,
    pub seqno: u32,
    pub submitted: u32,
    first: bool,
}

impl VdboxEngine {
    /// Start `VCS0` (VDBox0) or `VECS0` (VeBox0) on an already GGTT-mapped scanout/media area.
    pub fn start(
        m: &mut impl Mmio,
        mem: &mut impl Memory,
        engine_base: u32,
        gpu_base: u64,
        dma_base: u64,
        area: Area,
        budget: u32,
    ) -> Result<Self, Error> {
        let ccid = match engine_base {
            VCS0 => CCID_VCS0,
            VECS0 => CCID_VECS0,
            _ => return Err(Error::BadArgument),
        };
        if gpu_base + area.mapped > (1 << 32) {
            return Err(Error::BadArgument);
        }
        media_forcewake(m, engine_base, true, budget)?;
        for (i, &v) in PAT.iter().enumerate() {
            m.write(PAT_INDEX + i as u32 * 4, v);
        }
        write_page_table(mem, &area, gpu_base, dma_base);
        write_media_context(mem, &area, engine_base, gpu_base, dma_base);
        for i in 0..PAGE / 4 {
            mem.write(area.hwsp + i * 4, 0);
        }
        for i in 0..CSB_ENTRIES as u64 * 2 {
            mem.write(area.hwsp + HWS_CSB + i * 4, u32::MAX);
        }
        mem.write(area.hwsp + HWS_CSB_WRITE, CSB_ENTRIES - 1);
        for i in 0..RING_BYTES / 4 {
            mem.write(area.ring + i * 4, MI_NOOP);
        }
        mem.flush(area.hwsp, PAGE);
        mem.flush(area.ring, RING_BYTES);

        m.write(engine_base + RING_HWSTAM, u32::MAX);
        m.write(
            engine_base + RING_MODE_GEN7,
            masked_on(GEN11_GFX_DISABLE_LEGACY_MODE),
        );
        m.write(engine_base + RING_MI_MODE, masked_off(STOP_RING));
        m.write(
            engine_base + RING_CONTEXT_STATUS_PTR,
            (0xffff << 16) | ((CSB_ENTRIES - 1) << 8) | (CSB_ENTRIES - 1),
        );
        m.write(engine_base + RING_HWS_PGA, (gpu_base + area.hwsp) as u32);
        let _ = m.read(engine_base + RING_HWS_PGA);
        Ok(Self {
            engine_base,
            ccid,
            area,
            gpu_base,
            write: 0,
            tail: 0,
            job: [0; 512],
            len: 0,
            seqno: 0,
            submitted: 0,
            first: true,
        })
    }

    pub fn area(&self) -> &Area {
        &self.area
    }

    pub fn pending(&self) -> usize {
        self.len
    }

    fn emit(&mut self, words: &[u32]) -> Result<(), Error> {
        if self.len + words.len() + 16 > self.job.len() {
            return Err(Error::BadArgument);
        }
        self.job[self.len..self.len + words.len()].copy_from_slice(words);
        self.len += words.len();
        Ok(())
    }

    fn inside(&self, s: &MediaSurface) -> bool {
        s.gpu_va >= self.gpu_base
            && (s.gpu_va - self.gpu_base) + s.total_bytes() <= self.area.hwsp
    }

    /// Emit `MFX_PIPE_MODE_SELECT` (`0x7000_0003`) for H.264/AVC VLD decode on Gen12.
    pub fn emit_mfx_pipe_mode_select(
        &mut self,
        codec: VdboxCodec,
        deblocking: bool,
        sfc_enabled: bool,
    ) -> Result<(), Error> {
        if self.engine_base != VCS0 {
            return Err(Error::BadArgument);
        }
        // DW1: StreamOut=0, PostDeblock=(deblocking), PreDeblock=0, CodecSelect, StandardSelect.
        let dw1 = (u32::from(deblocking) << 9) | (codec.mfx_standard_select() & 0x7);
        // DW2: CodecProfile/Mode flags; bit 0 = VLD mode (0 = VLD decode).
        let dw2 = 0u32;
        // DW3: PIC_WIDTH / VDBOX->SFC output enable (bit 17 on Gen12 when SFC coupled).
        let dw3 = u32::from(sfc_enabled) << 17;
        let dw4 = 0u32;
        self.emit(&[cmd::MFX_PIPE_MODE_SELECT_DW0, dw1, dw2, dw3, dw4])
    }

    /// Emit `MFX_SURFACE_STATE` (`0x7001_0004`) describing decoded or reference surface.
    pub fn emit_mfx_surface_state(&mut self, surf: &MediaSurface, surface_id: u32) -> Result<(), Error> {
        if self.engine_base != VCS0 || !self.inside(surf) || surface_id > 15 {
            return Err(Error::BadArgument);
        }
        // DW1: Surface ID [31:28]
        let dw1 = surface_id << 28;
        // DW2: Height-1 [31:18], Width-1 [17:4]
        let dw2 = ((surf.height - 1) << 18) | ((surf.width - 1) << 4);
        // DW3: SurfaceFormat [31:28], InterleaveChroma [27]=1, Tiling [21:20], Pitch-1 [16:0]
        let dw3 = (surf.format.mfx_surface_format() << 28)
            | (1 << 27)
            | ((surf.tiling as u32 & 0x3) << 20)
            | (surf.stride - 1);
        // DW4: YOffset_for_U(Cb) [15:0] in rows (`uv_offset / stride`)
        let uv_y = surf.uv_offset / surf.stride;
        let dw4 = uv_y & 0xffff;
        let dw5 = 0u32;
        self.emit(&[cmd::MFX_SURFACE_STATE_DW0, dw1, dw2, dw3, dw4, dw5])
    }

    /// Emit `MFX_PIPE_BUF_ADDR_STATE` (`0x7002_000e`) binding pre-deblock/post-deblock output VA.
    pub fn emit_mfx_pipe_buf_addr_state(&mut self, post_deblock: &MediaSurface) -> Result<(), Error> {
        if self.engine_base != VCS0 || !self.inside(post_deblock) {
            return Err(Error::BadArgument);
        }
        let va_lo = post_deblock.gpu_va as u32;
        let va_hi = (post_deblock.gpu_va >> 32) as u32;
        // 16 dwords: DW0 + DW1..DW3 (pre-deblock 0), DW4..DW6 (post-deblock), remaining ref/scratch 0.
        let mut words = [0u32; 16];
        words[0] = cmd::MFX_PIPE_BUF_ADDR_STATE_DW0;
        words[4] = va_lo;
        words[5] = va_hi;
        self.emit(&words)
    }

    /// Emit `MFX_IND_OBJ_BASE_ADDR_STATE` (`0x7003_0009`) binding the indirect bitstream buffer.
    pub fn emit_mfx_ind_obj_base_addr_state(&mut self, slice: &VdboxBitstreamSlice) -> Result<(), Error> {
        slice.validate()?;
        if self.engine_base != VCS0 {
            return Err(Error::BadArgument);
        }
        let base_lo = slice.bitstream_gpu_va as u32;
        let base_hi = (slice.bitstream_gpu_va >> 32) as u32;
        let upper_lo = (slice.bitstream_gpu_va + u64::from(slice.byte_length)) as u32;
        let upper_hi = ((slice.bitstream_gpu_va + u64::from(slice.byte_length)) >> 32) as u32;
        let mut words = [0u32; 11];
        words[0] = cmd::MFX_IND_OBJ_BASE_ADDR_STATE_DW0;
        words[1] = base_lo;
        words[2] = base_hi;
        words[4] = upper_lo;
        words[5] = upper_hi;
        self.emit(&words)
    }

    /// Emit `MFX_AVC_IMG_STATE` (`0x7080_000e`) for H.264 frame geometry and coding flags.
    pub fn emit_mfx_avc_img_state(
        &mut self,
        width: u32,
        height: u32,
        entropy_cabac: bool,
        transform_8x8: bool,
    ) -> Result<(), Error> {
        if self.engine_base != VCS0 || width == 0 || height == 0 {
            return Err(Error::BadArgument);
        }
        let mb_w = width.div_ceil(16);
        let mb_h = height.div_ceil(16);
        let mut words = [0u32; 16];
        words[0] = cmd::MFX_AVC_IMG_STATE_DW0;
        // DW1: FrameSize in macroblocks ((mb_w * mb_h) - 1)
        words[1] = (mb_w * mb_h).saturating_sub(1);
        // DW2: FrameHeight-1 [23:16], FrameWidth-1 [7:0] (in macroblocks)
        words[2] = ((mb_h.saturating_sub(1) & 0xff) << 16) | (mb_w.saturating_sub(1) & 0xff);
        // DW4: EntropyCodingFlag [7], Transform8x8ModeFlag [10], FrameMBOnly [13]=1
        words[4] = (1 << 13) | (u32::from(transform_8x8) << 10) | (u32::from(entropy_cabac) << 7);
        self.emit(&words)
    }

    /// Emit `MFD_AVC_BSD_OBJECT` (`0x70a8_0004`) to kick off AVC bitstream decode.
    pub fn emit_mfd_avc_bsd_object(&mut self, slice: &VdboxBitstreamSlice) -> Result<(), Error> {
        slice.validate()?;
        if self.engine_base != VCS0 || slice.codec != VdboxCodec::H264Avc {
            return Err(Error::BadArgument);
        }
        // DW1: IndirectBsdDataLength, DW2: IndirectDataStartAddress (0 relative to base),
        // DW3: FirstMbByteOffset/Intra/LastSlice, DW4: FirstMacroblockBitOffset.
        let dw3 = (u32::from(slice.last_slice) << 19) | (u32::from(slice.intra_slice) << 16);
        let dw4 = slice.bit_offset & 0x3f;
        self.emit(&[
            cmd::MFD_AVC_BSD_OBJECT_DW0,
            slice.byte_length,
            0,
            dw3,
            dw4,
            0,
        ])
    }

    /// Emit HEVC/VP9 `HCP_PIPE_MODE_SELECT`, `HCP_SURFACE_STATE`, `HCP_PIC_STATE`,
    /// `HCP_SLICE_STATE`, and `HCP_BSD_OBJECT` descriptors.
    pub fn emit_hcp_decode_frame(
        &mut self,
        surf: &MediaSurface,
        slice: &VdboxBitstreamSlice,
    ) -> Result<(), Error> {
        slice.validate()?;
        if self.engine_base != VCS0
            || !self.inside(surf)
            || !matches!(slice.codec, VdboxCodec::Hevc | VdboxCodec::Vp9)
        {
            return Err(Error::BadArgument);
        }
        // HCP_PIPE_MODE_SELECT (7 dwords)
        let pipe_dw1 = slice.codec.hcp_codec_select() & 0x3;
        self.emit(&[cmd::HCP_PIPE_MODE_SELECT_DW0, pipe_dw1, 0, 0, 0, 0, 0])?;

        // HCP_SURFACE_STATE (5 dwords)
        let surf_dw1 = surf.stride.saturating_sub(1) & 0x1ffff;
        let surf_dw2 = (surf.format.hcp_surface_format() << 28) | ((surf.uv_offset / surf.stride) & 0xffff);
        self.emit(&[cmd::HCP_SURFACE_STATE_DW0, surf_dw1, surf_dw2, 0, 0])?;

        // HCP_IND_OBJ_BASE_ADDR_STATE (12 dwords)
        let mut ind = [0u32; 12];
        ind[0] = cmd::HCP_IND_OBJ_BASE_ADDR_STATE_DW0;
        ind[1] = slice.bitstream_gpu_va as u32;
        ind[2] = (slice.bitstream_gpu_va >> 32) as u32;
        ind[4] = (slice.bitstream_gpu_va + u64::from(slice.byte_length)) as u32;
        ind[5] = ((slice.bitstream_gpu_va + u64::from(slice.byte_length)) >> 32) as u32;
        self.emit(&ind)?;

        // HCP_PIC_STATE (16 dwords): DW1 FrameWidthInMinCbMinus1 | FrameHeightInMinCbMinus1
        let mut pic = [0u32; 16];
        pic[0] = cmd::HCP_PIC_STATE_DW0;
        let min_cb_w = surf.width.div_ceil(8).saturating_sub(1);
        let min_cb_h = surf.height.div_ceil(8).saturating_sub(1);
        pic[1] = ((min_cb_h & 0x3ff) << 16) | (min_cb_w & 0x3ff);
        self.emit(&pic)?;

        // HCP_SLICE_STATE (13 dwords)
        let mut slc = [0u32; 13];
        slc[0] = cmd::HCP_SLICE_STATE_DW0;
        slc[1] = slice.first_mb_in_slice;
        slc[2] = (u32::from(slice.last_slice) << 1) | u32::from(slice.intra_slice);
        slc[3] = u32::from(slice.qp) & 0x3f;
        self.emit(&slc)?;

        // HCP_BSD_OBJECT (3 dwords)
        self.emit(&[cmd::HCP_BSD_OBJECT_DW0, slice.byte_length, 0])
    }

    /// Emit AV1 `AVP_PIPE_MODE_SELECT`, `AVP_SURFACE_STATE`, `AVP_PIC_STATE`,
    /// `AVP_TILE_CODING`, and `AVP_BSD_OBJECT` descriptors (Tiger Lake Gen12+).
    pub fn emit_avp_decode_tile(
        &mut self,
        surf: &MediaSurface,
        slice: &VdboxBitstreamSlice,
    ) -> Result<(), Error> {
        slice.validate()?;
        if self.engine_base != VCS0 || !self.inside(surf) || slice.codec != VdboxCodec::Av1 {
            return Err(Error::BadArgument);
        }
        // AVP_PIPE_MODE_SELECT (6 dwords)
        self.emit(&[cmd::AVP_PIPE_MODE_SELECT_DW0, 0, 0, 0, 0, 0])?;

        // AVP_SURFACE_STATE (5 dwords)
        let surf_dw1 = surf.stride.saturating_sub(1) & 0x1ffff;
        let surf_dw2 = (surf.format.hcp_surface_format() << 28) | ((surf.uv_offset / surf.stride) & 0xffff);
        self.emit(&[cmd::AVP_SURFACE_STATE_DW0, surf_dw1, surf_dw2, 0, 0])?;

        // AVP_IND_OBJ_BASE_ADDR_STATE (12 dwords)
        let mut ind = [0u32; 12];
        ind[0] = cmd::AVP_IND_OBJ_BASE_ADDR_STATE_DW0;
        ind[1] = slice.bitstream_gpu_va as u32;
        ind[2] = (slice.bitstream_gpu_va >> 32) as u32;
        ind[4] = (slice.bitstream_gpu_va + u64::from(slice.byte_length)) as u32;
        ind[5] = ((slice.bitstream_gpu_va + u64::from(slice.byte_length)) >> 32) as u32;
        self.emit(&ind)?;

        // AVP_PIC_STATE (16 dwords)
        let mut pic = [0u32; 16];
        pic[0] = cmd::AVP_PIC_STATE_DW0;
        pic[1] = ((surf.height.saturating_sub(1) & 0xffff) << 16) | (surf.width.saturating_sub(1) & 0xffff);
        self.emit(&pic)?;

        // AVP_TILE_CODING (5 dwords)
        self.emit(&[
            cmd::AVP_TILE_CODING_DW0,
            slice.slice_index,
            slice.first_mb_in_slice,
            u32::from(slice.last_slice),
            0,
        ])?;

        // AVP_BSD_OBJECT (4 dwords)
        self.emit(&[cmd::AVP_BSD_OBJECT_DW0, slice.byte_length, 0, slice.bit_offset])
    }

    /// Emit Gen12 `VECS0` + `SFC` NV12/P010 -> RGBA8888 color-space conversion job.
    pub fn emit_vebox_sfc_nv12_to_rgba(&mut self, job: &VeboxSfcJob) -> Result<(), Error> {
        if self.engine_base != VECS0 || !self.inside(&job.src) || !self.inside(&job.dst) {
            return Err(Error::BadArgument);
        }
        // SFC_LOCK (2 dwords): lock SFC0 from VEBOX (`bit 0 = 1`).
        self.emit(&[cmd::SFC_LOCK_DW0, 1])?;

        // VEB_SURFACE_STATE (9 dwords): bind NV12/P010 input surface.
        // Gen12 `mhw_vebox_hwcmd_g12_X.h` (`VEB_SURFACE_STATE_CMD::DW1`):
        // Height-1 in `[31:18]`, Width-1 in `[17:4]` (matches `MFX_SURFACE_STATE` DW2).
        let mut veb_surf = [0u32; 9];
        veb_surf[0] = cmd::VEB_SURFACE_STATE_DW0;
        veb_surf[1] = ((job.src.height.saturating_sub(1) & 0x3fff) << 18)
            | ((job.src.width.saturating_sub(1) & 0x3fff) << 4);
        veb_surf[2] = (job.src.format.mfx_surface_format() << 28) | job.src.stride.saturating_sub(1);
        veb_surf[3] = job.src.gpu_va as u32;
        veb_surf[4] = (job.src.gpu_va >> 32) as u32;
        veb_surf[5] = job.src.uv_offset / job.src.stride;
        self.emit(&veb_surf)?;

        // SFC_STATE (16 dwords): output RGBA8888 + BT.709 CSC enable.
        // Gen12 `mhw_sfc_hwcmd_g12_X.h` (`SFC_STATE_CMD::DW1`):
        // `SfcPipeMode[3:0]`: `0` = VEBOX pipe (`SFC_PIPE_MODE_VEBOX`),
        // `1` = VDBox/VD pipe (`SFC_PIPE_MODE_VD`). Bit 8 enables BT.709 CSC coefficients.
        const SFC_PIPE_MODE_VEBOX: u32 = 0;
        let mut sfc = [0u32; 16];
        sfc[0] = cmd::SFC_STATE_DW0;
        sfc[1] = SFC_PIPE_MODE_VEBOX | (u32::from(job.bt709) << 8);
        sfc[2] = ((job.dst.height.saturating_sub(1) & 0x3fff) << 16)
            | (job.dst.width.saturating_sub(1) & 0x3fff);
        sfc[3] = (1 << 0) | (1 << 4); // OutputFormat A8R8G8B8 | CSCEnable
        sfc[4] = job.dst.stride.saturating_sub(1);
        sfc[14] = job.dst.gpu_va as u32;
        sfc[15] = (job.dst.gpu_va >> 32) as u32;
        self.emit(&sfc)?;

        // SFC_FRAME_START (2 dwords)
        self.emit(&[cmd::SFC_FRAME_START_DW0, 1])
    }

    /// Close the current media job, append breadcrumb `MI_FLUSH_DW` fence, and kick ELSQ.
    pub fn submit(&mut self, m: &mut impl Mmio, mem: &mut impl Memory) -> Result<u32, Error> {
        if self.submitted != self.completed(mem) {
            return Err(Error::NotSupported);
        }
        let seqno = self.seqno.wrapping_add(1).max(1);
        let fence = (self.gpu_base + self.area.hwsp + HWS_SEQNO) as u32;
        let mut words = [0u32; 512 + 32];
        let mut n = 0;
        macro_rules! put {
            ($w:expr) => {{
                let w: &[u32] = $w;
                words[n..n + w.len()].copy_from_slice(w);
                n += w.len();
            }};
        }
        put!(&[
            preparser_disable(true),
            (MI_FLUSH_DW + 1) | MI_FLUSH_DW_STORE_INDEX | MI_FLUSH_DW_OP_STOREDW | MI_INVALIDATE_TLB,
            PPHWSP_SCRATCH,
            0,
            0,
            preparser_disable(false),
        ]);
        put!(&self.job[..self.len]);
        put!(&[
            MI_FLUSH_DW + 1,
            0,
            0,
            0,
            (MI_FLUSH_DW + 1) | MI_FLUSH_DW_OP_STOREDW,
            fence | MI_FLUSH_DW_USE_GTT,
            0,
            seqno,
            MI_USER_INTERRUPT,
            MI_ARB_ON_OFF | MI_ARB_ENABLE,
        ]);
        if n % 2 == 1 {
            put!(&[MI_NOOP]);
        }
        let tail_words = n;
        put!(&[MI_ARB_CHECK, MI_NOOP]);
        self.len = 0;
        let bytes = n as u64 * 4;
        if self.write + bytes > RING_BYTES {
            let mut o = self.write;
            while o < RING_BYTES {
                mem.write(self.area.ring + o, MI_NOOP);
                o += 4;
            }
            mem.flush(self.area.ring + self.write, RING_BYTES - self.write);
            self.write = 0;
        }
        for (i, &w) in words[..n].iter().enumerate() {
            mem.write(self.area.ring + self.write + i as u64 * 4, w);
        }
        mem.flush(self.area.ring + self.write, bytes);
        self.tail = self.write + tail_words as u64 * 4;
        self.write = (self.write + bytes) % RING_BYTES;
        let regs = self.area.context + PAGE;
        mem.write(regs + CTX_RING_TAIL as u64 * 4, self.tail as u32);
        mem.flush(regs, 64);
        let mut low = (self.gpu_base + self.area.context) as u32
            | CTX_LEGACY_64B
            | CTX_VALID
            | CTX_PRIVILEGE;
        if self.first {
            low |= CTX_FORCE_RESTORE;
            self.first = false;
        }
        m.write(self.engine_base + RING_EXECLIST_SQ + 8, 0);
        m.write(self.engine_base + RING_EXECLIST_SQ + 12, 0);
        m.write(self.engine_base + RING_EXECLIST_SQ, low);
        m.write(self.engine_base + RING_EXECLIST_SQ + 4, self.ccid);
        m.write(self.engine_base + RING_EXECLIST_CONTROL, EL_CTRL_LOAD);
        self.seqno = seqno;
        self.submitted = seqno;
        Ok(seqno)
    }

    pub fn completed(&self, mem: &mut impl Memory) -> u32 {
        mem.invalidate(self.area.hwsp + HWS_SEQNO, 4);
        mem.read(self.area.hwsp + HWS_SEQNO)
    }

    pub fn wait(&self, mem: &mut impl Memory, seqno: u32, budget: u32) -> Result<(), Error> {
        for _ in 0..budget.max(1) {
            if self.completed(mem).wrapping_sub(seqno) as i32 >= 0 {
                return Ok(());
            }
            core::hint::spin_loop();
        }
        Err(Error::Timeout(HWS_SEQNO as u32))
    }

    pub fn status(&self, m: &mut impl Mmio, mem: &mut impl Memory) -> Status {
        let b = self.engine_base;
        mem.invalidate(self.area.hwsp, PAGE);
        Status {
            head: m.read(b + RING_HEAD),
            tail: m.read(b + RING_TAIL),
            acthd: m.read(b + RING_ACTHD),
            execlist: m.read(b + RING_EXECLIST_STATUS_LO) as u64
                | ((m.read(b + RING_EXECLIST_STATUS_HI) as u64) << 32),
            eir: m.read(b + RING_EIR),
            esr: m.read(b + RING_ESR),
            fault: m.read(RING_FAULT),
            csb_write: mem.read(self.area.hwsp + HWS_CSB_WRITE),
            seqno: mem.read(self.area.hwsp + HWS_SEQNO),
        }
    }

    pub fn release(&self, m: &mut impl Mmio, budget: u32) -> Result<(), Error> {
        media_forcewake(m, self.engine_base, false, budget)
    }
}
