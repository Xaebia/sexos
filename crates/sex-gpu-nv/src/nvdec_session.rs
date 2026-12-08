// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Ampere GA104 Hardware Video Decode (`NVDEC`, class `0xC7B0`) session state
//! machine, GDDR6 DPB surface pool, and Falcon pushbuffer method encoder
//! (`no_std` + `alloc`).
//!
//! Targets 5th-gen NVDEC on RTX 3070 Laptop (GA104):
//! - AV1 8-bit / 10-bit, HEVC Main / Main10, H.264, and VP9 8-bit / 10-bit
//!   up to 8192×8192 (4K60 zero-CPU playback and 8K60 decode).
//! - Decoded Picture Buffer (DPB) NV12 / P010 surfaces allocated directly in
//!   RTX 3070 GDDR6 via [`VramAllocator`] with 256-byte pitch alignment and
//!   automatic `free_owner` reclamation on session close or client crash.
//! - Exact `0xC7B0` Falcon/NVDEC pushbuffer method encoding producing 8-byte
//!   [`GpEntry`] descriptors ready for zero-syscall [`UserdRing`] submission.
//!
//! Method offsets follow NVIDIA open-gpu-kernel-modules R535 (`clc7b0.h`,
//! `clc56f.h`).

extern crate alloc;

use alloc::vec::Vec;

use crate::media_engines::{VideoCodec, AMPERE_NVDEC_CLASS};
use crate::userd_ring::{DoorbellCommit, DoorbellTransport, GpEntry, RingError, UserdRing};
use crate::vram_alloc::{
    ReclaimSummary, VramAlloc, VramAllocator, VramError, PAGE_4K, PAGE_64K,
};

/// Re-exported Ampere GA104 NVDEC hardware class (`NVC7B0_VIDEO_DECODER`).
pub const NVDEC_CLASS: u32 = AMPERE_NVDEC_CLASS;

/// Default subchannel on a dedicated NVDEC GPFIFO channel.
pub const NVDEC_SUBCH: u32 = 0;

/// Pitch and buffer base alignment required by GA104 NVDEC DMA engines (256 B).
pub const NVDEC_PITCH_ALIGN: u32 = 256;
/// Macroblock/CTU surface height alignment for NV12 / P010 planes (16 px).
pub const NVDEC_HEIGHT_ALIGN: u32 = 16;
/// Hardware limit on simultaneously bound DPB output slots (`0x0430..=0x0470`).
pub const MAX_DPB_SLOTS: usize = 17;
/// Maximum coded width/height supported by GA104 NVDEC (AV1 / HEVC / VP9).
pub const NVDEC_MAX_DIM_8K: u16 = 8192;
/// Maximum coded width/height supported by GA104 NVDEC for H.264.
pub const NVDEC_MAX_DIM_H264: u16 = 4096;
/// Minimum coded width/height accepted by GA104 NVDEC.
pub const NVDEC_MIN_DIM: u16 = 64;
/// Exclusive 40-bit GPU virtual address bound for NVDEC 256-byte shifted offsets.
pub const NVDEC_VA_LIMIT: u64 = 1u64 << 40;

/// Default driver picture-setup parameter buffer size in GDDR6 (64 KiB).
pub const DEFAULT_PIC_SETUP_BYTES: u64 = 64 * 1024;
/// Default colocated MV / filter history buffer size in GDDR6 (2 MiB).
pub const DEFAULT_COLOC_HISTORY_BYTES: u64 = 2 * 1024 * 1024;
/// Default compressed bitstream staging buffer size in GDDR6 (4 MiB, 4K60/8K60).
pub const DEFAULT_BITSTREAM_BUF_BYTES: u64 = 4 * 1024 * 1024;
/// Default pushbuffer staging area size in GDDR6 (64 KiB).
pub const DEFAULT_PUSHBUF_BYTES: u64 = 64 * 1024;

/// `NVC7B0` Falcon/NVDEC method byte offsets (`clc7b0.h`).
pub mod methods {
    /// Bind hardware class (`0xC7B0`) to the subchannel.
    pub const SET_OBJECT: u32 = 0x0000;
    /// No-op method.
    pub const NOP: u32 = 0x0100;
    /// Select Falcon codec application ID (`AV1`, `HEVC`, `H264`, `VP9`, ...).
    pub const SET_APPLICATION_ID: u32 = 0x0200;
    /// Semaphore 40-bit GPU VA upper 8 bits (`va >> 32`).
    pub const SEMAPHORE_A: u32 = 0x0240;
    /// Semaphore 40-bit GPU VA lower 32 bits (`va as u32`).
    pub const SEMAPHORE_B: u32 = 0x0244;
    /// Semaphore 32-bit fence payload.
    pub const SEMAPHORE_C: u32 = 0x0248;
    /// Semaphore operation & release control (`SEMAPHORE_D`).
    pub const SEMAPHORE_D: u32 = 0x024C;
    /// Trigger Falcon decode execution.
    pub const EXECUTE: u32 = 0x0300;
    /// Codec control flags (error concealment, bit depth, GPTIMER).
    pub const SET_CONTROL_PARAMS: u32 = 0x0400;
    /// Driver picture setup struct offset (`gpu_va >> 8`).
    pub const SET_DRV_PIC_SETUP_OFFSET: u32 = 0x0404;
    /// Input compressed bitstream base offset (`gpu_va >> 8`).
    pub const SET_IN_BUF_BASE_OFFSET: u32 = 0x0408;
    /// Current DPB output picture index (`0..17`).
    pub const SET_PICTURE_INDEX: u32 = 0x040C;
    /// Slice offset table buffer (`gpu_va >> 8`).
    pub const SET_SLICE_OFFSETS_BUF_OFFSET: u32 = 0x0410;
    /// Colocated MV data buffer (`gpu_va >> 8`).
    pub const SET_COLOC_DATA_OFFSET: u32 = 0x0414;
    /// Filter / history buffer offset (`gpu_va >> 8`).
    pub const SET_HISTORY_OFFSET: u32 = 0x0418;
    /// Base method for DPB luma plane offsets (`0x0430 + slot * 4`, `gpu_va >> 8`).
    pub const SET_OUT_BUF_LUMA_OFFSET: u32 = 0x0430;
    /// Base method for DPB chroma plane offsets (`0x0474 + slot * 4`, `gpu_va >> 8`).
    pub const SET_OUT_BUF_CHROMA_OFFSET: u32 = 0x0474;

    /// Compute the DPB luma offset method for slot `0..17`.
    #[inline]
    pub const fn out_buf_luma_slot(slot: u8) -> u32 {
        SET_OUT_BUF_LUMA_OFFSET + (slot as u32) * 4
    }

    /// Compute the DPB chroma offset method for slot `0..17`.
    #[inline]
    pub const fn out_buf_chroma_slot(slot: u8) -> u32 {
        SET_OUT_BUF_CHROMA_OFFSET + (slot as u32) * 4
    }
}

/// `NVC7B0_SET_APPLICATION_ID` codec application identifiers for 5th-gen NVDEC.
pub mod app_id {
    pub const H264: u32 = 0x0000_0003;
    pub const HEVC: u32 = 0x0000_0007;
    pub const VP9: u32 = 0x0000_0009;
    pub const AV1: u32 = 0x0000_000B;
}

/// `NVC7B0_EXECUTE` flags.
pub const EXECUTE_AWAKEN_ENABLE: u32 = 1 << 0;
/// `NVC7B0_SEMAPHORE_D` flags: 1-word 32-bit release + awaken notify.
pub const SEMAPHORE_D_RELEASE_AWAKEN: u32 = (1 << 20) | (1 << 16);

/// Encode a `DMA_SEC_OP_INC_METHOD` pushbuffer header word.
#[inline]
pub const fn method_inc(subch: u32, method_byte_offset: u32, count: u32) -> u32 {
    (1u32 << 29)
        | ((count & 0x1FFF) << 16)
        | ((subch & 0x7) << 13)
        | ((method_byte_offset >> 2) & 0x0FFF)
}

/// Hardware video decode codecs supported by GA104 NVDEC (`0xC7B0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeCodec {
    Av1_8Bit,
    Av1_10Bit,
    HevcMain,
    HevcMain10,
    H264,
    Vp9_8Bit,
    Vp9_10Bit,
}

impl DecodeCodec {
    /// Falcon `NVC7B0_SET_APPLICATION_ID` value for this codec.
    pub const fn application_id(self) -> u32 {
        match self {
            Self::Av1_8Bit | Self::Av1_10Bit => app_id::AV1,
            Self::HevcMain | Self::HevcMain10 => app_id::HEVC,
            Self::H264 => app_id::H264,
            Self::Vp9_8Bit | Self::Vp9_10Bit => app_id::VP9,
        }
    }

    /// Native decoded surface pixel format (NV12 for 8-bit, P010 for 10-bit).
    pub const fn surface_format(self) -> SurfaceFormat {
        match self {
            Self::Av1_8Bit | Self::HevcMain | Self::H264 | Self::Vp9_8Bit => SurfaceFormat::Nv12,
            Self::Av1_10Bit | Self::HevcMain10 | Self::Vp9_10Bit => SurfaceFormat::P010,
        }
    }

    /// Bit depth per color component (`8` or `10`).
    pub const fn bit_depth(self) -> u8 {
        match self.surface_format() {
            SurfaceFormat::Nv12 => 8,
            SurfaceFormat::P010 => 10,
        }
    }

    /// Maximum `(width, height)` supported by GA104 NVDEC for this codec.
    pub const fn max_dimensions(self) -> (u16, u16) {
        match self {
            Self::H264 => (NVDEC_MAX_DIM_H264, NVDEC_MAX_DIM_H264),
            Self::Av1_8Bit
            | Self::Av1_10Bit
            | Self::HevcMain
            | Self::HevcMain10
            | Self::Vp9_8Bit
            | Self::Vp9_10Bit => (NVDEC_MAX_DIM_8K, NVDEC_MAX_DIM_8K),
        }
    }

    /// Map to the crate-wide [`VideoCodec`] enum used by [`crate::media_engines`].
    pub const fn media_codec(self) -> VideoCodec {
        match self {
            Self::Av1_8Bit => VideoCodec::Av1_8Bit,
            Self::Av1_10Bit => VideoCodec::Av1_10Bit,
            Self::HevcMain => VideoCodec::HevcMain,
            Self::HevcMain10 => VideoCodec::HevcMain10,
            Self::H264 => VideoCodec::H264,
            Self::Vp9_8Bit | Self::Vp9_10Bit => VideoCodec::Vp9,
        }
    }

    /// Control parameter word written to `NVC7B0_SET_CONTROL_PARAMS`.
    pub const fn control_params(self) -> u32 {
        let codec_bits = self.application_id() & 0xF;
        let ten_bit = if self.bit_depth() == 10 { 1u32 << 8 } else { 0 };
        let error_conceal = 1u32 << 4;
        codec_bits | error_conceal | ten_bit
    }
}

/// Semi-planar YUV 4:2:0 surface format for NVDEC DPB planes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceFormat {
    /// 8-bit 4:2:0 semi-planar (Y: 1 B/px, interleaved UV: 1 B/px × H/2).
    Nv12,
    /// 10-bit MSB-aligned 4:2:0 semi-planar (Y: 2 B/px, interleaved UV: 2 B/px × H/2).
    P010,
}

impl SurfaceFormat {
    /// Storage bytes per luma sample (`1` for NV12, `2` for P010).
    pub const fn bytes_per_sample(self) -> u32 {
        match self {
            Self::Nv12 => 1,
            Self::P010 => 2,
        }
    }
}

/// Geometry of a 256-byte pitch-aligned NV12 or P010 DPB surface in GDDR6.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceLayout {
    pub width: u16,
    pub height: u16,
    pub format: SurfaceFormat,
    /// Row stride in bytes for both Y and interleaved UV planes (multiple of 256).
    pub pitch: u32,
    /// Coded height rounded up to [`NVDEC_HEIGHT_ALIGN`] (16 px).
    pub aligned_height: u32,
    /// Byte size of the luma (Y) plane (multiple of 256).
    pub luma_bytes: u64,
    /// Byte offset of the chroma (UV) plane relative to the surface base (== `luma_bytes`).
    pub chroma_offset: u64,
    /// Byte size of the chroma (UV) plane (multiple of 256).
    pub chroma_bytes: u64,
    /// Total required surface allocation size in bytes (`luma_bytes + chroma_bytes`).
    pub total_bytes: u64,
}

impl SurfaceLayout {
    /// Compute the 256-byte pitch-aligned NV12/P010 surface layout.
    pub const fn compute(width: u16, height: u16, format: SurfaceFormat) -> Self {
        let row_bytes = (width as u32) * format.bytes_per_sample();
        let pitch = align_up_u32(row_bytes, NVDEC_PITCH_ALIGN);
        let aligned_height = align_up_u32(height as u32, NVDEC_HEIGHT_ALIGN);
        let luma_bytes = align_up_u64((pitch as u64) * (aligned_height as u64), NVDEC_PITCH_ALIGN as u64);
        let chroma_height = aligned_height / 2;
        let chroma_bytes = align_up_u64((pitch as u64) * (chroma_height as u64), NVDEC_PITCH_ALIGN as u64);
        Self {
            width,
            height,
            format,
            pitch,
            aligned_height,
            luma_bytes,
            chroma_offset: luma_bytes,
            chroma_bytes,
            total_bytes: luma_bytes + chroma_bytes,
        }
    }
}

/// Configuration for creating a hardware [`NvdecSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvdecSessionConfig {
    /// Client Protection Domain owning all GDDR6 allocations for this session.
    pub owner_pd: u32,
    /// Hardware video codec to decode.
    pub codec: DecodeCodec,
    /// Coded video width in pixels (`64..=8192`, or `<=4096` for H.264).
    pub width: u16,
    /// Coded video height in pixels (`64..=8192`, or `<=4096` for H.264).
    pub height: u16,
    /// Target playback frame rate (e.g. `60` for 4K60/8K60).
    pub fps: u16,
    /// Number of DPB surface slots to allocate in GDDR6 (`1..=17`).
    pub dpb_slots: u8,
    /// Compressed bitstream staging buffer size in bytes (defaults to 4 MiB if 0).
    pub bitstream_buf_bytes: u64,
    /// Pushbuffer staging area size in bytes (defaults to 64 KiB if 0).
    pub pushbuf_bytes: u64,
}

impl NvdecSessionConfig {
    /// Preset configuration for 4K60 zero-CPU playback (3840×2160, 10 DPB slots).
    pub const fn preset_4k60(owner_pd: u32, codec: DecodeCodec) -> Self {
        Self {
            owner_pd,
            codec,
            width: 3840,
            height: 2160,
            fps: 60,
            dpb_slots: 10,
            bitstream_buf_bytes: DEFAULT_BITSTREAM_BUF_BYTES,
            pushbuf_bytes: DEFAULT_PUSHBUF_BYTES,
        }
    }

    /// Preset configuration for 8K60 hardware decode (7680×4320, 10 DPB slots).
    pub const fn preset_8k60(owner_pd: u32, codec: DecodeCodec) -> Self {
        Self {
            owner_pd,
            codec,
            width: 7680,
            height: 4320,
            fps: 60,
            dpb_slots: 10,
            bitstream_buf_bytes: 8 * 1024 * 1024,
            pushbuf_bytes: DEFAULT_PUSHBUF_BYTES,
        }
    }
}

/// Lifecycle state of a single DPB surface slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpbSlotState {
    /// Available for acquiring as the next decode output target.
    Free,
    /// Currently targeted by an in-flight NVDEC decode submission.
    Decoding { frame_id: u64, fence: u64 },
    /// Completed frame retained in DPB as a reference picture for future frames.
    Reference { frame_id: u64, poc: i32 },
    /// Completed non-reference frame queued for zero-copy display scanout.
    DisplayPending { frame_id: u64 },
}

/// One GDDR6-backed Decoded Picture Buffer (DPB) surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpbSurface {
    pub slot: u8,
    pub alloc: VramAlloc,
    pub luma_addr: u64,
    pub chroma_addr: u64,
    pub layout: SurfaceLayout,
    pub state: DpbSlotState,
}

/// Lifecycle state of an [`NvdecSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeSessionState {
    /// Session allocated in GDDR6 and ready to accept decode frames.
    Configured,
    /// At least one decode frame is currently in flight on NVDEC.
    Decoding,
    /// Draining / flushing reference pictures (e.g. seek or end-of-stream).
    Flushing,
    /// Session torn down and GDDR6 memory reclaimed.
    Closed,
}

/// Per-frame decode submission parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeFrameRequest {
    /// Monotonic caller frame identifier.
    pub frame_id: u64,
    /// Target DPB slot previously acquired via [`NvdecSession::acquire_dpb_slot`].
    pub target_slot: u8,
    /// Byte offset inside the session's bitstream buffer (256-byte aligned).
    pub bitstream_offset: u64,
    /// Compressed frame bitstream length in bytes.
    pub bitstream_bytes: u32,
    /// Optional slice-offset table GPU VA (256-byte aligned, `0` if unused).
    pub slice_offsets_va: u64,
    /// Picture Order Count (POC) for display ordering.
    pub poc: i32,
    /// Whether this frame is an IDR / keyframe (sync-wait barrier on GPFIFO).
    pub keyframe: bool,
    /// Active reference DPB slot indices to bind in the pushbuffer (`0..dpb_slots`).
    pub ref_slots: [Option<u8>; 8],
}

/// Receipt returned after encoding and submitting one NVDEC frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeSubmission {
    pub frame_id: u64,
    pub target_slot: u8,
    pub fence: u64,
    pub pushbuf_gpu_va: u64,
    pub pushbuf_dwords: u32,
    pub gp_entry: GpEntry,
    pub doorbell: DoorbellCommit,
}

/// Errors returned by [`NvdecSession`] and the `0xC7B0` pushbuffer encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvdecError {
    /// Dimensions outside hardware limits for the selected codec.
    UnsupportedDimensions {
        codec: DecodeCodec,
        width: u16,
        height: u16,
    },
    /// Invalid DPB slot count (`0` or `> MAX_DPB_SLOTS`).
    InvalidDpbCount { requested: u8 },
    /// Invalid frame rate (`0`).
    InvalidFrameRate,
    /// Session is closed or in an invalid state for the requested operation.
    InvalidState { state: DecodeSessionState },
    /// No free DPB slot is currently available (caller must release or flush).
    NoFreeDpbSlot,
    /// Referenced DPB slot index is out of range or in the wrong state.
    InvalidDpbSlot { slot: u8 },
    /// Bitstream offset/size is unaligned or exceeds the session's bitstream buffer.
    InvalidBitstreamRange { offset: u64, len: u32, capacity: u64 },
    /// GPU virtual address is not 256-byte aligned or exceeds 40-bit VA space.
    InvalidGpuAddress { addr: u64 },
    /// Unknown fence value passed to [`NvdecSession::complete_frame`].
    UnknownFence { fence: u64 },
    /// Pushbuffer staging area is too small for the encoded packet.
    PushbufOverflow { needed_bytes: u64, capacity_bytes: u64 },
    /// Underlying GDDR6 [`VramAllocator`] error.
    Vram(VramError),
    /// Underlying [`UserdRing`] submission error.
    Ring(RingError),
}

impl From<VramError> for NvdecError {
    fn from(e: VramError) -> Self {
        Self::Vram(e)
    }
}

impl From<RingError> for NvdecError {
    fn from(e: RingError) -> Self {
        Self::Ring(e)
    }
}

/// Validate and encode a 40-bit 256-byte-aligned GPU VA as a 32-bit NVDEC
/// shifted offset (`addr >> 8`).
#[inline]
pub const fn encode_nvdec_offset(addr: u64) -> Result<u32, NvdecError> {
    if addr % (NVDEC_PITCH_ALIGN as u64) != 0 || addr >= NVDEC_VA_LIMIT {
        return Err(NvdecError::InvalidGpuAddress { addr });
    }
    Ok((addr >> 8) as u32)
}

/// Ampere GA104 NVDEC (`0xC7B0`) hardware decode session.
///
/// Owns a GDDR6 DPB surface pool, bitstream/setup/coloc/pushbuf/semaphore
/// buffers allocated through [`VramAllocator`], and encodes exact `0xC7B0`
/// Falcon pushbuffers for zero-syscall [`UserdRing`] submission.
pub struct NvdecSession {
    config: NvdecSessionConfig,
    surface_layout: SurfaceLayout,
    state: DecodeSessionState,
    dpb: Vec<DpbSurface>,
    pic_setup_buf: VramAlloc,
    bitstream_buf: VramAlloc,
    coloc_buf: VramAlloc,
    pushbuf_vram: VramAlloc,
    semaphore_buf: VramAlloc,
    pushbuf_cursor: u64,
    next_fence: u64,
    completed_fence: u64,
    frames_submitted: u64,
    frames_completed: u64,
    object_bound: bool,
}

impl NvdecSession {
    /// Allocate GDDR6 resources and initialize a new GA104 NVDEC decode session.
    ///
    /// If any VRAM allocation fails partway through, all allocations made by
    /// this call are rolled back cleanly before returning the error.
    pub fn create(
        config: NvdecSessionConfig,
        vram: &mut VramAllocator,
    ) -> Result<Self, NvdecError> {
        let (max_w, max_h) = config.codec.max_dimensions();
        if config.width < NVDEC_MIN_DIM
            || config.height < NVDEC_MIN_DIM
            || config.width > max_w
            || config.height > max_h
        {
            return Err(NvdecError::UnsupportedDimensions {
                codec: config.codec,
                width: config.width,
                height: config.height,
            });
        }
        if config.dpb_slots == 0 || (config.dpb_slots as usize) > MAX_DPB_SLOTS {
            return Err(NvdecError::InvalidDpbCount {
                requested: config.dpb_slots,
            });
        }
        if config.fps == 0 {
            return Err(NvdecError::InvalidFrameRate);
        }

        let surface_layout =
            SurfaceLayout::compute(config.width, config.height, config.codec.surface_format());
        let bitstream_bytes = if config.bitstream_buf_bytes == 0 {
            DEFAULT_BITSTREAM_BUF_BYTES
        } else {
            config.bitstream_buf_bytes
        };
        let pushbuf_bytes = if config.pushbuf_bytes == 0 {
            DEFAULT_PUSHBUF_BYTES
        } else {
            config.pushbuf_bytes
        };

        let mut allocated: Vec<u64> = Vec::with_capacity(config.dpb_slots as usize + 5);
        let mut try_alloc = |size: u64, align: u64, vram: &mut VramAllocator| -> Result<VramAlloc, NvdecError> {
            match vram.alloc(size, align, config.owner_pd) {
                Ok(a) => {
                    allocated.push(a.addr);
                    Ok(a)
                }
                Err(e) => {
                    for &addr in &allocated {
                        let _ = vram.free(addr);
                    }
                    Err(NvdecError::Vram(e))
                }
            }
        };

        let pic_setup_buf = try_alloc(DEFAULT_PIC_SETUP_BYTES, PAGE_4K, vram)?;
        let bitstream_buf = try_alloc(bitstream_bytes, PAGE_64K, vram)?;
        let coloc_buf = try_alloc(DEFAULT_COLOC_HISTORY_BYTES, PAGE_64K, vram)?;
        let pushbuf_vram = try_alloc(pushbuf_bytes, PAGE_4K, vram)?;
        let semaphore_buf = try_alloc(PAGE_4K, PAGE_4K, vram)?;

        let mut dpb = Vec::with_capacity(config.dpb_slots as usize);
        for slot in 0..config.dpb_slots {
            let alloc = try_alloc(surface_layout.total_bytes, PAGE_64K, vram)?;
            let luma_addr = alloc.addr;
            let chroma_addr = alloc.addr + surface_layout.chroma_offset;
            dpb.push(DpbSurface {
                slot,
                alloc,
                luma_addr,
                chroma_addr,
                layout: surface_layout,
                state: DpbSlotState::Free,
            });
        }

        Ok(Self {
            config: NvdecSessionConfig {
                bitstream_buf_bytes: bitstream_bytes,
                pushbuf_bytes,
                ..config
            },
            surface_layout,
            state: DecodeSessionState::Configured,
            dpb,
            pic_setup_buf,
            bitstream_buf,
            coloc_buf,
            pushbuf_vram,
            semaphore_buf,
            pushbuf_cursor: 0,
            next_fence: 1,
            completed_fence: 0,
            frames_submitted: 0,
            frames_completed: 0,
            object_bound: false,
        })
    }

    pub const fn config(&self) -> NvdecSessionConfig {
        self.config
    }

    pub const fn owner_pd(&self) -> u32 {
        self.config.owner_pd
    }

    pub const fn surface_layout(&self) -> SurfaceLayout {
        self.surface_layout
    }

    pub const fn state(&self) -> DecodeSessionState {
        self.state
    }

    pub fn dpb_surfaces(&self) -> &[DpbSurface] {
        &self.dpb
    }

    pub fn dpb_surface(&self, slot: u8) -> Option<&DpbSurface> {
        self.dpb.get(slot as usize)
    }

    pub const fn bitstream_buf(&self) -> VramAlloc {
        self.bitstream_buf
    }

    pub const fn pic_setup_buf(&self) -> VramAlloc {
        self.pic_setup_buf
    }

    pub const fn coloc_buf(&self) -> VramAlloc {
        self.coloc_buf
    }

    pub const fn pushbuf_vram(&self) -> VramAlloc {
        self.pushbuf_vram
    }

    pub const fn semaphore_buf(&self) -> VramAlloc {
        self.semaphore_buf
    }

    pub const fn frames_submitted(&self) -> u64 {
        self.frames_submitted
    }

    pub const fn frames_completed(&self) -> u64 {
        self.frames_completed
    }

    pub const fn completed_fence(&self) -> u64 {
        self.completed_fence
    }

    /// Number of currently free DPB slots.
    pub fn free_dpb_count(&self) -> usize {
        self.dpb
            .iter()
            .filter(|s| matches!(s.state, DpbSlotState::Free))
            .count()
    }

    /// Number of decode frames currently in flight.
    pub fn in_flight_count(&self) -> usize {
        self.dpb
            .iter()
            .filter(|s| matches!(s.state, DpbSlotState::Decoding { .. }))
            .count()
    }

    /// Total physical GDDR6 bytes allocated by this session.
    pub fn total_vram_bytes(&self) -> u64 {
        let dpb_bytes: u64 = self.dpb.iter().map(|s| s.alloc.size).sum();
        dpb_bytes
            + self.pic_setup_buf.size
            + self.bitstream_buf.size
            + self.coloc_buf.size
            + self.pushbuf_vram.size
            + self.semaphore_buf.size
    }

    /// Acquire a free DPB surface slot for an upcoming decode frame.
    pub fn acquire_dpb_slot(&mut self, frame_id: u64) -> Result<u8, NvdecError> {
        if self.state == DecodeSessionState::Closed {
            return Err(NvdecError::InvalidState { state: self.state });
        }
        for surface in &mut self.dpb {
            if matches!(surface.state, DpbSlotState::Free) {
                surface.state = DpbSlotState::Decoding {
                    frame_id,
                    fence: 0,
                };
                return Ok(surface.slot);
            }
        }
        Err(NvdecError::NoFreeDpbSlot)
    }

    /// Encode the exact `0xC7B0` Falcon/NVDEC pushbuffer method stream for
    /// `req` into `words` and return the corresponding [`GpEntry`].
    ///
    /// Does not touch `UserdRing` or mutate session counters, making it easy
    /// to inspect, serialize, or batch into DMA pushbuffers.
    pub fn encode_frame_pushbuf(
        &self,
        req: &DecodeFrameRequest,
        fence: u64,
        pushbuf_gpu_va: u64,
        bind_object: bool,
        words: &mut Vec<u32>,
    ) -> Result<GpEntry, NvdecError> {
        if self.state == DecodeSessionState::Closed {
            return Err(NvdecError::InvalidState { state: self.state });
        }
        let target = self
            .dpb
            .get(req.target_slot as usize)
            .ok_or(NvdecError::InvalidDpbSlot {
                slot: req.target_slot,
            })?;

        if req.bitstream_bytes == 0
            || req.bitstream_offset % (NVDEC_PITCH_ALIGN as u64) != 0
            || req
                .bitstream_offset
                .checked_add(req.bitstream_bytes as u64)
                .is_none_or(|end| end > self.bitstream_buf.size)
        {
            return Err(NvdecError::InvalidBitstreamRange {
                offset: req.bitstream_offset,
                len: req.bitstream_bytes,
                capacity: self.bitstream_buf.size,
            });
        }

        let pic_setup_off = encode_nvdec_offset(self.pic_setup_buf.addr)?;
        let in_buf_off = encode_nvdec_offset(self.bitstream_buf.addr + req.bitstream_offset)?;
        let coloc_off = encode_nvdec_offset(self.coloc_buf.addr)?;
        let target_luma_off = encode_nvdec_offset(target.luma_addr)?;
        let target_chroma_off = encode_nvdec_offset(target.chroma_addr)?;
        let sem_va = self.semaphore_buf.addr;
        if sem_va % 4 != 0 || sem_va >= NVDEC_VA_LIMIT {
            return Err(NvdecError::InvalidGpuAddress { addr: sem_va });
        }

        let start_len = words.len();

        // 1. Optional SET_OBJECT (0x0000) binding AMPERE_NVDEC_CLASS (0xC7B0).
        if bind_object {
            words.push(method_inc(NVDEC_SUBCH, methods::SET_OBJECT, 1));
            words.push(NVDEC_CLASS);
        }

        // 2. SET_APPLICATION_ID (0x0200) selecting AV1 / HEVC / H.264 / VP9.
        words.push(method_inc(NVDEC_SUBCH, methods::SET_APPLICATION_ID, 1));
        words.push(self.config.codec.application_id());

        // 3. SET_CONTROL_PARAMS (0x0400) + SET_DRV_PIC_SETUP_OFFSET (0x0404)
        //    + SET_IN_BUF_BASE_OFFSET (0x0408) + SET_PICTURE_INDEX (0x040C).
        words.push(method_inc(NVDEC_SUBCH, methods::SET_CONTROL_PARAMS, 4));
        words.push(self.config.codec.control_params());
        words.push(pic_setup_off);
        words.push(in_buf_off);
        words.push(req.target_slot as u32);

        // 4. Optional slice offset table (0x0410) + colocated MV/history (0x0414, 0x0418).
        if req.slice_offsets_va != 0 {
            let slice_off = encode_nvdec_offset(req.slice_offsets_va)?;
            words.push(method_inc(
                NVDEC_SUBCH,
                methods::SET_SLICE_OFFSETS_BUF_OFFSET,
                1,
            ));
            words.push(slice_off);
        }
        words.push(method_inc(NVDEC_SUBCH, methods::SET_COLOC_DATA_OFFSET, 2));
        words.push(coloc_off);
        words.push(coloc_off);

        // 5. Bind target DPB output luma & chroma planes (0x0430+slot*4, 0x0474+slot*4).
        words.push(method_inc(
            NVDEC_SUBCH,
            methods::out_buf_luma_slot(req.target_slot),
            1,
        ));
        words.push(target_luma_off);
        words.push(method_inc(
            NVDEC_SUBCH,
            methods::out_buf_chroma_slot(req.target_slot),
            1,
        ));
        words.push(target_chroma_off);

        // 6. Bind active reference DPB surfaces.
        for ref_slot in req.ref_slots.into_iter().flatten() {
            if ref_slot == req.target_slot {
                continue;
            }
            let ref_surf = self
                .dpb
                .get(ref_slot as usize)
                .ok_or(NvdecError::InvalidDpbSlot { slot: ref_slot })?;
            let ref_luma = encode_nvdec_offset(ref_surf.luma_addr)?;
            let ref_chroma = encode_nvdec_offset(ref_surf.chroma_addr)?;
            words.push(method_inc(
                NVDEC_SUBCH,
                methods::out_buf_luma_slot(ref_slot),
                1,
            ));
            words.push(ref_luma);
            words.push(method_inc(
                NVDEC_SUBCH,
                methods::out_buf_chroma_slot(ref_slot),
                1,
            ));
            words.push(ref_chroma);
        }

        // 7. EXECUTE (0x0300) — kick Falcon hardware decode.
        words.push(method_inc(NVDEC_SUBCH, methods::EXECUTE, 1));
        words.push(EXECUTE_AWAKEN_ENABLE);

        // 8. SEMAPHORE_A..D (0x0240..0x024C) — release 32-bit fence on completion.
        words.push(method_inc(NVDEC_SUBCH, methods::SEMAPHORE_A, 4));
        words.push(((sem_va >> 32) & 0xFF) as u32);
        words.push(sem_va as u32);
        words.push(fence as u32);
        words.push(SEMAPHORE_D_RELEASE_AWAKEN);

        let dwords = (words.len() - start_len) as u32;
        let gp_entry = GpEntry::encode(pushbuf_gpu_va, dwords, req.keyframe)?;
        Ok(gp_entry)
    }

    /// Encode a decode frame pushbuffer and submit it via zero-syscall [`UserdRing`].
    ///
    /// Appends the encoded `0xC7B0` method words to `pushbuf_words` (which the
    /// caller writes into the mapped GDDR6 pushbuffer at `submission.pushbuf_gpu_va`),
    /// submits the resulting [`GpEntry`] to `ring`, and rings the `USERD` doorbell.
    pub fn submit_frame(
        &mut self,
        req: &DecodeFrameRequest,
        pushbuf_words: &mut Vec<u32>,
        ring: &mut UserdRing,
        ring_buf: &mut [GpEntry],
        transport: &mut impl DoorbellTransport,
    ) -> Result<DecodeSubmission, NvdecError> {
        if self.state == DecodeSessionState::Closed {
            return Err(NvdecError::InvalidState { state: self.state });
        }
        let target = self
            .dpb
            .get(req.target_slot as usize)
            .ok_or(NvdecError::InvalidDpbSlot {
                slot: req.target_slot,
            })?;
        match target.state {
            DpbSlotState::Decoding { frame_id, fence: 0 } if frame_id == req.frame_id => {}
            _ => {
                return Err(NvdecError::InvalidDpbSlot {
                    slot: req.target_slot,
                });
            }
        }

        // Validate every referenced slot is a live Reference picture.
        for ref_slot in req.ref_slots.into_iter().flatten() {
            let Some(rs) = self.dpb.get(ref_slot as usize) else {
                return Err(NvdecError::InvalidDpbSlot { slot: ref_slot });
            };
            if !matches!(rs.state, DpbSlotState::Reference { .. }) {
                return Err(NvdecError::InvalidDpbSlot { slot: ref_slot });
            }
        }

        let fence = self.next_fence;
        let bind_object = !self.object_bound;

        // Encode into a temporary staging slice first so ring-full or validation
        // errors leave session state completely untouched.
        let mut staged = Vec::with_capacity(64);
        // Reserve space in the session's circular pushbuffer VRAM region.
        let tentative_va = self.pushbuf_vram.addr + self.pushbuf_cursor;
        let _ = self.encode_frame_pushbuf(req, fence, tentative_va, bind_object, &mut staged)?;
        let packet_bytes = (staged.len() as u64) * 4;
        if packet_bytes > self.pushbuf_vram.size {
            return Err(NvdecError::PushbufOverflow {
                needed_bytes: packet_bytes,
                capacity_bytes: self.pushbuf_vram.size,
            });
        }

        // Wrap pushbuffer cursor if the packet doesn't fit before the end.
        let offset = if self.pushbuf_cursor + packet_bytes > self.pushbuf_vram.size {
            0
        } else {
            self.pushbuf_cursor
        };
        let pushbuf_gpu_va = self.pushbuf_vram.addr + offset;
        let gp_entry = GpEntry::encode(pushbuf_gpu_va, staged.len() as u32, req.keyframe)?;

        // Zero-syscall GPFIFO + USERD doorbell submission.
        let doorbell = ring.submit_one(ring_buf, transport, gp_entry)?;

        // Commit state updates after doorbell publication succeeds.
        pushbuf_words.extend_from_slice(&staged);
        self.pushbuf_cursor = (offset + packet_bytes) % self.pushbuf_vram.size;
        self.next_fence += 1;
        self.frames_submitted += 1;
        self.object_bound = true;
        self.state = DecodeSessionState::Decoding;
        self.dpb[req.target_slot as usize].state = DpbSlotState::Decoding {
            frame_id: req.frame_id,
            fence,
        };

        Ok(DecodeSubmission {
            frame_id: req.frame_id,
            target_slot: req.target_slot,
            fence,
            pushbuf_gpu_va,
            pushbuf_dwords: staged.len() as u32,
            gp_entry,
            doorbell,
        })
    }

    /// Mark the in-flight frame associated with `fence` as decoded by NVDEC.
    ///
    /// Transitions the DPB slot to [`DpbSlotState::Reference`] (if retained for
    /// future inter-frame prediction) or [`DpbSlotState::DisplayPending`].
    pub fn complete_frame(
        &mut self,
        fence: u64,
        mark_as_reference: bool,
        poc: i32,
    ) -> Result<u8, NvdecError> {
        if self.state == DecodeSessionState::Closed {
            return Err(NvdecError::InvalidState { state: self.state });
        }
        let mut completed_slot = None;
        for surface in &mut self.dpb {
            if let DpbSlotState::Decoding {
                frame_id,
                fence: slot_fence,
            } = surface.state
            {
                if slot_fence == fence && fence != 0 {
                    surface.state = if mark_as_reference {
                        DpbSlotState::Reference { frame_id, poc }
                    } else {
                        DpbSlotState::DisplayPending { frame_id }
                    };
                    completed_slot = Some(surface.slot);
                    break;
                }
            }
        }
        let Some(slot) = completed_slot else {
            return Err(NvdecError::UnknownFence { fence });
        };

        if fence > self.completed_fence {
            self.completed_fence = fence;
        }
        self.frames_completed += 1;
        if self.in_flight_count() == 0 && self.state == DecodeSessionState::Decoding {
            self.state = DecodeSessionState::Configured;
        }
        Ok(slot)
    }

    /// Release a completed or reference DPB slot back to the free pool.
    pub fn release_dpb_slot(&mut self, slot: u8) -> Result<(), NvdecError> {
        if self.state == DecodeSessionState::Closed {
            return Err(NvdecError::InvalidState { state: self.state });
        }
        let surf = self
            .dpb
            .get_mut(slot as usize)
            .ok_or(NvdecError::InvalidDpbSlot { slot })?;
        match surf.state {
            DpbSlotState::Reference { .. } | DpbSlotState::DisplayPending { .. } => {
                surf.state = DpbSlotState::Free;
                Ok(())
            }
            DpbSlotState::Free | DpbSlotState::Decoding { .. } => {
                Err(NvdecError::InvalidDpbSlot { slot })
            }
        }
    }

    /// Flush all completed reference and display-pending DPB slots back to `Free`
    /// (e.g., on seek or IDR discontinuity). Returns the number of slots freed.
    pub fn flush(&mut self) -> Result<usize, NvdecError> {
        if self.state == DecodeSessionState::Closed {
            return Err(NvdecError::InvalidState { state: self.state });
        }
        let mut freed = 0usize;
        for surf in &mut self.dpb {
            if matches!(
                surf.state,
                DpbSlotState::Reference { .. } | DpbSlotState::DisplayPending { .. }
            ) {
                surf.state = DpbSlotState::Free;
                freed += 1;
            }
        }
        self.state = if self.in_flight_count() > 0 {
            DecodeSessionState::Flushing
        } else {
            DecodeSessionState::Configured
        };
        Ok(freed)
    }

    /// Tear down this NVDEC session and reclaim 100% of its GDDR6 VRAM via
    /// [`VramAllocator::free_owner`].
    pub fn destroy(mut self, vram: &mut VramAllocator) -> ReclaimSummary {
        self.state = DecodeSessionState::Closed;
        self.dpb.clear();
        vram.free_owner(self.config.owner_pd)
    }
}

#[inline]
const fn align_up_u32(v: u32, align: u32) -> u32 {
    (v + align - 1) & !(align - 1)
}

#[inline]
const fn align_up_u64(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    struct MockDoorbell {
        gp_get: u32,
        last_put: u32,
        last_token: u32,
        rings: u32,
    }

    impl MockDoorbell {
        fn new() -> Self {
            Self {
                gp_get: 0,
                last_put: 0,
                last_token: 0,
                rings: 0,
            }
        }
    }

    impl DoorbellTransport for MockDoorbell {
        fn read_gp_get(&self) -> u32 {
            self.gp_get
        }
        fn write_gp_put(&mut self, put: u32) {
            self.last_put = put;
        }
        fn ring_doorbell(&mut self, token: u32) {
            self.last_token = token;
            self.rings += 1;
        }
    }

    fn make_vram() -> VramAllocator {
        // 512 MiB GDDR6 test heap at 16 MiB offset.
        VramAllocator::new(16 * 1024 * 1024, 512 * 1024 * 1024).unwrap()
    }

    #[test]
    fn surface_layout_nv12_and_p010_256_byte_pitch_aligned() {
        // 4K NV12 (8-bit): 3840 * 1 = 3840 -> aligned to 256 = 3840 (exact multiple!)
        let nv12_4k = SurfaceLayout::compute(3840, 2160, SurfaceFormat::Nv12);
        assert_eq!(nv12_4k.pitch, 3840);
        assert_eq!(nv12_4k.pitch % 256, 0);
        assert_eq!(nv12_4k.aligned_height, 2160);
        assert_eq!(nv12_4k.luma_bytes, 3840 * 2160);
        assert_eq!(nv12_4k.chroma_bytes, 3840 * 1080);

        // 1080p NV12: 1920 -> 2048 pitch, 1080 -> 1088 aligned height
        let nv12_1080 = SurfaceLayout::compute(1920, 1080, SurfaceFormat::Nv12);
        assert_eq!(nv12_1080.pitch, 2048);
        assert_eq!(nv12_1080.aligned_height, 1088);
        assert_eq!(nv12_1080.chroma_offset % 256, 0);

        // 4K P010 (10-bit): 3840 * 2 = 7680 (multiple of 256)
        let p010_4k = SurfaceLayout::compute(3840, 2160, SurfaceFormat::P010);
        assert_eq!(p010_4k.pitch, 7680);
        assert_eq!(p010_4k.luma_bytes, 7680 * 2160);
        assert_eq!(p010_4k.chroma_bytes, 7680 * 1080);
        assert_eq!(p010_4k.total_bytes, 2 * nv12_4k.total_bytes);
    }

    #[test]
    fn codec_application_ids_and_limits() {
        assert_eq!(DecodeCodec::Av1_8Bit.application_id(), app_id::AV1);
        assert_eq!(DecodeCodec::Av1_10Bit.application_id(), app_id::AV1);
        assert_eq!(DecodeCodec::HevcMain.application_id(), app_id::HEVC);
        assert_eq!(DecodeCodec::HevcMain10.application_id(), app_id::HEVC);
        assert_eq!(DecodeCodec::H264.application_id(), app_id::H264);
        assert_eq!(DecodeCodec::Vp9_8Bit.application_id(), app_id::VP9);
        assert_eq!(DecodeCodec::Vp9_10Bit.surface_format(), SurfaceFormat::P010);
        assert_eq!(DecodeCodec::H264.max_dimensions(), (4096, 4096));
        assert_eq!(DecodeCodec::Av1_10Bit.max_dimensions(), (8192, 8192));
    }

    #[test]
    fn rejects_invalid_config_and_rolls_back_on_oom() {
        let mut vram = VramAllocator::new(PAGE_64K, 16 * 1024 * 1024).unwrap();

        // H.264 above 4K rejected.
        let bad_h264 = NvdecSessionConfig::preset_8k60(1, DecodeCodec::H264);
        assert!(matches!(
            NvdecSession::create(bad_h264, &mut vram),
            Err(NvdecError::UnsupportedDimensions { .. })
        ));

        // 0 DPB slots rejected.
        let mut bad_dpb = NvdecSessionConfig::preset_4k60(1, DecodeCodec::Av1_8Bit);
        bad_dpb.dpb_slots = 0;
        assert!(matches!(
            NvdecSession::create(bad_dpb, &mut vram),
            Err(NvdecError::InvalidDpbCount { requested: 0 })
        ));

        // 4K60 P010 with 10 DPB slots (~250 MiB) OOMs on 16 MiB heap and leaves 0 leaked bytes.
        let big = NvdecSessionConfig::preset_4k60(42, DecodeCodec::Av1_10Bit);
        assert!(matches!(
            NvdecSession::create(big, &mut vram),
            Err(NvdecError::Vram(VramError::OutOfMemory { .. }))
        ));
        assert_eq!(vram.stats().allocated_bytes, 0);
        assert_eq!(vram.stats().active_allocations, 0);
    }

    #[test]
    fn encodes_c7b0_pushbuffer_methods_and_submits_to_userd_ring() {
        let mut vram = make_vram();
        let cfg = NvdecSessionConfig::preset_4k60(101, DecodeCodec::Av1_10Bit);
        let mut session = NvdecSession::create(cfg, &mut vram).unwrap();
        assert_eq!(session.state(), DecodeSessionState::Configured);
        assert_eq!(session.dpb_surfaces().len(), 10);

        let mut ring = UserdRing::new(64, 0x0001_0007, 101, 7).unwrap();
        let mut ring_buf = vec![GpEntry::default(); 64];
        let mut doorbell = MockDoorbell::new();
        let mut pushbuf = Vec::new();

        // Frame 0: IDR keyframe into slot 0.
        let slot0 = session.acquire_dpb_slot(0).unwrap();
        assert_eq!(slot0, 0);
        let req0 = DecodeFrameRequest {
            frame_id: 0,
            target_slot: slot0,
            bitstream_offset: 0,
            bitstream_bytes: 128 * 1024,
            slice_offsets_va: 0,
            poc: 0,
            keyframe: true,
            ref_slots: [None; 8],
        };
        let sub0 = session
            .submit_frame(&req0, &mut pushbuf, &mut ring, &mut ring_buf, &mut doorbell)
            .unwrap();
        assert_eq!(sub0.fence, 1);
        assert!(sub0.gp_entry.sync()); // keyframe sets SYNC_WAIT
        assert_eq!(sub0.gp_entry.length_dwords(), pushbuf.len() as u32);
        assert_eq!(doorbell.rings, 1);
        assert_eq!(doorbell.last_put, 1);
        assert_eq!(doorbell.last_token, 0x0001_0007);

        // Verify exact 0xC7B0 method headers in emitted pushbuffer.
        assert_eq!(pushbuf[0], method_inc(NVDEC_SUBCH, methods::SET_OBJECT, 1));
        assert_eq!(pushbuf[1], NVDEC_CLASS);
        assert_eq!(
            pushbuf[2],
            method_inc(NVDEC_SUBCH, methods::SET_APPLICATION_ID, 1)
        );
        assert_eq!(pushbuf[3], app_id::AV1);
        assert_eq!(
            pushbuf[4],
            method_inc(NVDEC_SUBCH, methods::SET_CONTROL_PARAMS, 4)
        );
        assert!(pushbuf.contains(&method_inc(NVDEC_SUBCH, methods::EXECUTE, 1)));
        assert!(pushbuf.contains(&method_inc(NVDEC_SUBCH, methods::SEMAPHORE_A, 4)));

        // Complete frame 0 as reference, then submit inter-frame referencing slot 0.
        assert_eq!(session.complete_frame(sub0.fence, true, 0).unwrap(), slot0);
        let slot1 = session.acquire_dpb_slot(1).unwrap();
        assert_eq!(slot1, 1);
        let req1 = DecodeFrameRequest {
            frame_id: 1,
            target_slot: slot1,
            bitstream_offset: 256 * 1024,
            bitstream_bytes: 64 * 1024,
            slice_offsets_va: 0,
            poc: 2,
            keyframe: false,
            ref_slots: [Some(slot0), None, None, None, None, None, None, None],
        };
        let prev_len = pushbuf.len();
        let sub1 = session
            .submit_frame(&req1, &mut pushbuf, &mut ring, &mut ring_buf, &mut doorbell)
            .unwrap();
        assert_eq!(sub1.fence, 2);
        assert!(!sub1.gp_entry.sync());
        // Second frame should NOT re-emit SET_OBJECT.
        assert_eq!(
            pushbuf[prev_len],
            method_inc(NVDEC_SUBCH, methods::SET_APPLICATION_ID, 1)
        );

        assert_eq!(session.complete_frame(sub1.fence, false, 2).unwrap(), slot1);
        session.release_dpb_slot(slot1).unwrap();
        assert_eq!(session.flush().unwrap(), 1); // releases ref slot 0
        assert_eq!(session.free_dpb_count(), 10);

        let total = session.total_vram_bytes();
        let reclaimed = session.destroy(&mut vram);
        assert_eq!(reclaimed.owner_pd, 101);
        assert_eq!(reclaimed.freed_bytes, total);
        assert_eq!(vram.stats().allocated_bytes, 0);
    }
}
