// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Ampere GA104 Hardware Video Encode (`NVENC`, class `0xC7B7`) session state
//! machine, GDDR6 bitstream output ring & reconstructed reference frame pool,
//! and Falcon pushbuffer method encoder (`no_std` + `alloc`).
//!
//! Targets 7th-gen NVENC on RTX 3070 Laptop (GA104) for Cabaret live broadcast
//! and screen recording:
//! - H.264 (8-bit NV12) and HEVC Main (8-bit NV12) / Main10 HDR10 (10-bit P010
//!   with BT.2020 + PQ SMPTE ST 2084 metadata).
//! - CBR, VBR, and CQP rate control with dynamic mid-session reconfiguration.
//! - Zero-copy VRAM input surfaces directly from `sexdisplay` or the Cabaret
//!   Wide-Gamut compositor (no CPU readback or staging copy).
//! - Bitstream output ring buffer and reconstructed reference frames allocated
//!   in RTX 3070 GDDR6 via [`VramAllocator`] with automatic `free_owner`
//!   reclamation.
//! - Exact `0xC7B7` NVENC pushbuffer method encoding producing 8-byte
//!   [`GpEntry`] descriptors ready for zero-syscall [`UserdRing`] submission.
//!
//! Method offsets follow NVIDIA open-gpu-kernel-modules R535 (`clc7b7.h`,
//! `clc56f.h`).

extern crate alloc;

use alloc::vec::Vec;

use crate::media_engines::{VideoCodec, AMPERE_NVENC_CLASS};
use crate::nvdec_session::{method_inc, SurfaceFormat, SurfaceLayout, NVDEC_PITCH_ALIGN};
use crate::userd_ring::{DoorbellCommit, DoorbellTransport, GpEntry, RingError, UserdRing};
use crate::vram_alloc::{
    ReclaimSummary, VramAlloc, VramAllocator, VramError, PAGE_4K, PAGE_64K,
};

/// Re-exported Ampere GA104 NVENC hardware class (`NVC7B7_VIDEO_ENCODER`).
pub const NVENC_CLASS: u32 = AMPERE_NVENC_CLASS;

/// Default subchannel on a dedicated NVENC GPFIFO channel.
pub const NVENC_SUBCH: u32 = 0;

/// Pitch and buffer base alignment required by GA104 NVENC DMA engines (256 B).
pub const NVENC_ALIGN: u32 = NVDEC_PITCH_ALIGN;
/// Maximum coded width/height supported by GA104 NVENC for HEVC.
pub const NVENC_MAX_DIM_HEVC: u16 = 8192;
/// Maximum coded width/height supported by GA104 NVENC for H.264.
pub const NVENC_MAX_DIM_H264: u16 = 4096;
/// Minimum coded width/height accepted by GA104 NVENC.
pub const NVENC_MIN_DIM: u16 = 144;
/// Exclusive 40-bit GPU virtual address bound for NVENC 256-byte shifted offsets.
pub const NVENC_VA_LIMIT: u64 = 1u64 << 40;

/// Minimum / maximum bitstream output ring slots.
pub const MIN_BITSTREAM_RING_SLOTS: u8 = 2;
pub const MAX_BITSTREAM_RING_SLOTS: u8 = 16;
/// Minimum / maximum reconstructed reference frames in GDDR6.
pub const MIN_RECON_FRAMES: u8 = 2;
pub const MAX_RECON_FRAMES: u8 = 8;

/// Default per-slot output bitstream capacity (2 MiB — ample for 4K60 IDR).
pub const DEFAULT_BITSTREAM_SLOT_BYTES: u64 = 2 * 1024 * 1024;
/// Default encoder configuration buffer size in GDDR6 (64 KiB).
pub const DEFAULT_ENC_CONFIG_BYTES: u64 = 64 * 1024;
/// Default pushbuffer staging area size in GDDR6 (64 KiB).
pub const DEFAULT_ENC_PUSHBUF_BYTES: u64 = 64 * 1024;

/// `NVC7B7` Falcon/NVENC method byte offsets (`clc7b7.h`).
pub mod methods {
    /// Bind hardware class (`0xC7B7`) to the subchannel.
    pub const SET_OBJECT: u32 = 0x0000;
    /// No-op method.
    pub const NOP: u32 = 0x0100;
    /// Select Falcon encoder codec application ID (`H264`, `HEVC`).
    pub const SET_APPLICATION_ID: u32 = 0x0200;
    /// Semaphore 40-bit GPU VA upper 8 bits (`va >> 32`).
    pub const SEMAPHORE_A: u32 = 0x0240;
    /// Semaphore 40-bit GPU VA lower 32 bits (`va as u32`).
    pub const SEMAPHORE_B: u32 = 0x0244;
    /// Semaphore 32-bit fence payload.
    pub const SEMAPHORE_C: u32 = 0x0248;
    /// Semaphore operation & release control (`SEMAPHORE_D`).
    pub const SEMAPHORE_D: u32 = 0x024C;
    /// Trigger Falcon NVENC frame encode execution.
    pub const EXECUTE: u32 = 0x0300;
    /// Encoder control flags (codec, 10-bit/HDR10, rate-control mode, picture type).
    pub const SET_CONTROL_PARAMS: u32 = 0x0400;
    /// Encoder per-frame configuration / pic-params struct offset (`gpu_va >> 8`).
    pub const SET_ENC_CONFIG: u32 = 0x0404;
    /// Zero-copy input picture luma plane offset (`gpu_va >> 8`).
    pub const SET_IN_PIC_LUMA: u32 = 0x0408;
    /// Zero-copy input picture chroma plane offset (`gpu_va >> 8`).
    pub const SET_IN_PIC_CHROMA: u32 = 0x040C;
    /// Output bitstream ring slot offset (`gpu_va >> 8`).
    pub const SET_OUT_BITSTREAM: u32 = 0x0410;
    /// Output bitstream slot byte capacity.
    pub const SET_OUT_BITSTREAM_SIZE: u32 = 0x0414;
    /// Base method for reconstructed reference luma planes (`0x0430 + slot * 4`).
    pub const SET_RECON_LUMA_OFFSET: u32 = 0x0430;
    /// Base method for reconstructed reference chroma planes (`0x0450 + slot * 4`).
    pub const SET_RECON_CHROMA_OFFSET: u32 = 0x0450;
    /// Target reconstructed reference slot index and picture type.
    pub const SET_PICTURE_INDEX: u32 = 0x0470;

    /// Compute the reconstructed luma offset method for reference slot `0..8`.
    #[inline]
    pub const fn recon_luma_slot(slot: u8) -> u32 {
        SET_RECON_LUMA_OFFSET + (slot as u32) * 4
    }

    /// Compute the reconstructed chroma offset method for reference slot `0..8`.
    #[inline]
    pub const fn recon_chroma_slot(slot: u8) -> u32 {
        SET_RECON_CHROMA_OFFSET + (slot as u32) * 4
    }
}

/// `NVC7B7_SET_APPLICATION_ID` codec application identifiers for 7th-gen NVENC.
pub mod app_id {
    pub const H264: u32 = 0x0000_0001;
    pub const HEVC: u32 = 0x0000_0002;
}

/// `NVC7B7_EXECUTE` flags.
pub const EXECUTE_AWAKEN_ENABLE: u32 = 1 << 0;
/// `NVC7B7_SEMAPHORE_D` flags: 1-word 32-bit release + awaken notify.
pub const SEMAPHORE_D_RELEASE_AWAKEN: u32 = (1 << 20) | (1 << 16);

/// Hardware video encode codecs supported by GA104 NVENC (`0xC7B7`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodeCodec {
    /// H.264 / AVC 8-bit (NV12, up to 4096×4096).
    H264,
    /// HEVC / H.265 Main 8-bit (NV12, up to 8192×8192).
    HevcMain,
    /// HEVC / H.265 Main10 10-bit HDR10 (P010, BT.2020 PQ, up to 8192×8192).
    HevcMain10Hdr10,
}

impl EncodeCodec {
    /// Falcon `NVC7B7_SET_APPLICATION_ID` value for this codec.
    pub const fn application_id(self) -> u32 {
        match self {
            Self::H264 => app_id::H264,
            Self::HevcMain | Self::HevcMain10Hdr10 => app_id::HEVC,
        }
    }

    /// Required input & reconstructed surface pixel format.
    pub const fn surface_format(self) -> SurfaceFormat {
        match self {
            Self::H264 | Self::HevcMain => SurfaceFormat::Nv12,
            Self::HevcMain10Hdr10 => SurfaceFormat::P010,
        }
    }

    /// Maximum `(width, height)` supported by GA104 NVENC for this codec.
    pub const fn max_dimensions(self) -> (u16, u16) {
        match self {
            Self::H264 => (NVENC_MAX_DIM_H264, NVENC_MAX_DIM_H264),
            Self::HevcMain | Self::HevcMain10Hdr10 => (NVENC_MAX_DIM_HEVC, NVENC_MAX_DIM_HEVC),
        }
    }

    /// Map to the crate-wide [`VideoCodec`] enum used by [`crate::media_engines`].
    pub const fn media_codec(self) -> VideoCodec {
        match self {
            Self::H264 => VideoCodec::H264,
            Self::HevcMain => VideoCodec::HevcMain,
            Self::HevcMain10Hdr10 => VideoCodec::HevcMain10,
        }
    }

    /// Whether this codec profile emits 10-bit HDR10 bitstreams.
    pub const fn is_hdr10(self) -> bool {
        matches!(self, Self::HevcMain10Hdr10)
    }
}

/// NVENC rate-control mode for broadcast, recording, or lossless archival.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RateControlMode {
    /// Constant Bitrate (ideal for Cabaret RTMP/SRT/WHIP live broadcast).
    Cbr {
        bitrate_kbps: u32,
        vbv_buffer_kb: u32,
    },
    /// Variable Bitrate (ideal for local Cabaret recording).
    Vbr {
        avg_bitrate_kbps: u32,
        max_bitrate_kbps: u32,
        vbv_buffer_kb: u32,
    },
    /// Constant Quantization Parameter (`0..=51`, ideal for Splicy editing handoff).
    Cqp { qp_i: u8, qp_p: u8, qp_b: u8 },
}

impl RateControlMode {
    /// Validate rate-control parameters.
    pub const fn validate(self) -> Result<(), NvencError> {
        match self {
            Self::Cbr {
                bitrate_kbps,
                vbv_buffer_kb,
            } => {
                if bitrate_kbps == 0 || vbv_buffer_kb == 0 {
                    return Err(NvencError::InvalidRateControl);
                }
                Ok(())
            }
            Self::Vbr {
                avg_bitrate_kbps,
                max_bitrate_kbps,
                vbv_buffer_kb,
            } => {
                if avg_bitrate_kbps == 0
                    || max_bitrate_kbps < avg_bitrate_kbps
                    || vbv_buffer_kb == 0
                {
                    return Err(NvencError::InvalidRateControl);
                }
                Ok(())
            }
            Self::Cqp { qp_i, qp_p, qp_b } => {
                if qp_i > 51 || qp_p > 51 || qp_b > 51 {
                    return Err(NvencError::InvalidRateControl);
                }
                Ok(())
            }
        }
    }

    /// Rate-control mode selector bits packed into `NVC7B7_SET_CONTROL_PARAMS`.
    pub const fn mode_bits(self) -> u32 {
        match self {
            Self::Cbr { .. } => 1 << 12,
            Self::Vbr { .. } => 2 << 12,
            Self::Cqp { .. } => 3 << 12,
        }
    }
}

/// HDR10 mastering & content light-level metadata (ITU-T H.273 / SMPTE ST 2084).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hdr10Metadata {
    /// Color primaries (`9` = BT.2020).
    pub color_primaries: u8,
    /// Transfer characteristics (`16` = SMPTE ST 2084 / PQ).
    pub transfer_characteristics: u8,
    /// Matrix coefficients (`9` = BT.2020 non-constant luminance).
    pub matrix_coeffs: u8,
    /// Maximum Content Light Level in nits (e.g. `1000`).
    pub max_cll_nits: u16,
    /// Maximum Frame-Average Light Level in nits (e.g. `400`).
    pub max_fall_nits: u16,
}

impl Hdr10Metadata {
    /// Standard BT.2020 + PQ HDR10 metadata matching Cabaret `LinearRec2020`/HDR10.
    pub const CABARET_HDR10: Self = Self {
        color_primaries: 9,
        transfer_characteristics: 16,
        matrix_coeffs: 9,
        max_cll_nits: 1000,
        max_fall_nits: 400,
    };
}

/// Coded picture type selected by the NVENC GOP scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PictureType {
    /// Instantaneous Decoder Refresh keyframe (independently decodable).
    Idr = 0,
    /// Forward-predicted frame.
    P = 1,
    /// Bidirectionally predicted frame.
    B = 2,
}

/// Zero-copy GDDR6 input surface imported directly from `sexdisplay` or the
/// Cabaret compositor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroCopyInputSurface {
    /// 256-byte aligned 40-bit GPU VA of the luma (Y) plane in GDDR6.
    pub luma_addr: u64,
    /// 256-byte aligned 40-bit GPU VA of the chroma (UV) plane in GDDR6.
    pub chroma_addr: u64,
    /// Surface row pitch in bytes (must be 256-byte aligned and >= coded row bytes).
    pub pitch: u32,
    /// Coded width in pixels (must match session width).
    pub width: u16,
    /// Coded height in pixels (must match session height).
    pub height: u16,
    /// Surface pixel format (must match session codec format: NV12 or P010).
    pub format: SurfaceFormat,
    /// Presentation timestamp in microseconds.
    pub pts_us: u64,
}

/// Configuration for creating a hardware [`NvencSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvencSessionConfig {
    /// Client Protection Domain owning all GDDR6 allocations for this session.
    pub owner_pd: u32,
    /// Hardware encode codec (`H264`, `HevcMain`, or `HevcMain10Hdr10`).
    pub codec: EncodeCodec,
    /// Coded video width in pixels.
    pub width: u16,
    /// Coded video height in pixels.
    pub height: u16,
    /// Target frame rate (e.g. `60` for 4K60 broadcast).
    pub fps: u16,
    /// Rate-control mode (`Cbr`, `Vbr`, or `Cqp`).
    pub rate_control: RateControlMode,
    /// IDR keyframe interval in frames (e.g. `120` = 2 s at 60 fps).
    pub gop_length: u32,
    /// Number of consecutive B-frames between P-frames (`0..=3`; 0 for ultra-low-latency).
    pub b_frames: u8,
    /// Number of bitstream output ring buffer slots in GDDR6 (`2..=16`).
    pub bitstream_ring_slots: u8,
    /// Capacity of each bitstream ring slot in bytes (defaults to 2 MiB if 0).
    pub bitstream_slot_bytes: u64,
    /// Number of reconstructed reference frames in GDDR6 (`2..=8`).
    pub recon_frames: u8,
    /// Optional HDR10 metadata (required when `codec == HevcMain10Hdr10`).
    pub hdr10: Option<Hdr10Metadata>,
}

impl NvencSessionConfig {
    /// Preset for Cabaret 4K60 HEVC 10-bit HDR10 live broadcast / recording.
    pub const fn preset_cabaret_4k60_hdr10(owner_pd: u32, rate_control: RateControlMode) -> Self {
        Self {
            owner_pd,
            codec: EncodeCodec::HevcMain10Hdr10,
            width: 3840,
            height: 2160,
            fps: 60,
            rate_control,
            gop_length: 120,
            b_frames: 0,
            bitstream_ring_slots: 6,
            bitstream_slot_bytes: DEFAULT_BITSTREAM_SLOT_BYTES,
            recon_frames: 3,
            hdr10: Some(Hdr10Metadata::CABARET_HDR10),
        }
    }

    /// Preset for Cabaret 1080p60 H.264 low-latency CBR broadcast.
    pub const fn preset_cabaret_1080p60_h264(owner_pd: u32, bitrate_kbps: u32) -> Self {
        Self {
            owner_pd,
            codec: EncodeCodec::H264,
            width: 1920,
            height: 1080,
            fps: 60,
            rate_control: RateControlMode::Cbr {
                bitrate_kbps,
                vbv_buffer_kb: bitrate_kbps / 8,
            },
            gop_length: 120,
            b_frames: 0,
            bitstream_ring_slots: 4,
            bitstream_slot_bytes: 1024 * 1024,
            recon_frames: 2,
            hdr10: None,
        }
    }
}

/// Lifecycle state of a bitstream output ring slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitstreamSlotState {
    /// Free and ready to receive a newly encoded frame.
    Free,
    /// Currently targeted by an in-flight NVENC hardware encode.
    Encoding {
        frame_index: u64,
        fence: u64,
        pic_type: PictureType,
        pts_us: u64,
    },
    /// Completed encoded packet awaiting read/transmit by Cabaret.
    Ready {
        frame_index: u64,
        fence: u64,
        pic_type: PictureType,
        pts_us: u64,
        encoded_bytes: u32,
    },
}

/// One GDDR6 bitstream output ring slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitstreamRingSlot {
    pub slot: u8,
    pub gpu_va: u64,
    pub capacity_bytes: u32,
    pub state: BitstreamSlotState,
}

/// One GDDR6 reconstructed reference frame used by NVENC motion estimation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReconSurface {
    pub slot: u8,
    pub alloc: VramAlloc,
    pub luma_addr: u64,
    pub chroma_addr: u64,
    pub layout: SurfaceLayout,
}

/// Lifecycle state of an [`NvencSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodeSessionState {
    /// Allocated in GDDR6 and ready for zero-copy frame submission.
    Configured,
    /// One or more frames currently in flight on NVENC.
    Encoding,
    /// Draining remaining encoded packets before close.
    Draining,
    /// Torn down and GDDR6 memory reclaimed.
    Closed,
}

/// Receipt returned when one frame is submitted to NVENC (`0xC7B7`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodeSubmission {
    pub frame_index: u64,
    pub pic_type: PictureType,
    pub bitstream_slot: u8,
    pub bitstream_gpu_va: u64,
    pub recon_slot: u8,
    pub fence: u64,
    pub pushbuf_gpu_va: u64,
    pub pushbuf_dwords: u32,
    pub gp_entry: GpEntry,
    pub doorbell: DoorbellCommit,
}

/// Completed encoded bitstream packet produced by NVENC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodedPacket {
    pub frame_index: u64,
    pub pic_type: PictureType,
    pub bitstream_slot: u8,
    pub gpu_va: u64,
    pub encoded_bytes: u32,
    pub pts_us: u64,
    pub fence: u64,
}

/// Errors returned by [`NvencSession`] and the `0xC7B7` pushbuffer encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvencError {
    /// Coded dimensions outside GA104 NVENC limits for the selected codec.
    UnsupportedDimensions {
        codec: EncodeCodec,
        width: u16,
        height: u16,
    },
    /// Invalid rate-control settings.
    InvalidRateControl,
    /// Invalid GOP, frame rate, B-frame count, ring size, or recon frame count.
    InvalidConfig(&'static str),
    /// Session is closed or in an invalid state for the requested operation.
    InvalidState { state: EncodeSessionState },
    /// Zero-copy input surface does not match session format, dimensions, or alignment.
    InvalidInputSurface(&'static str),
    /// Bitstream output ring buffer is full; caller must consume ready packets.
    BitstreamRingFull,
    /// No completed encoded packet is ready to consume.
    NoReadyPacket,
    /// Unknown fence passed to [`NvencSession::complete_packet`].
    UnknownFence { fence: u64 },
    /// Reported encoded byte count exceeds slot capacity.
    BitstreamOverflow { encoded_bytes: u32, capacity_bytes: u32 },
    /// GPU virtual address is not 256-byte aligned or exceeds 40-bit VA space.
    InvalidGpuAddress { addr: u64 },
    /// Pushbuffer staging area is too small for the encoded packet.
    PushbufOverflow { needed_bytes: u64, capacity_bytes: u64 },
    /// Underlying GDDR6 [`VramAllocator`] error.
    Vram(VramError),
    /// Underlying [`UserdRing`] submission error.
    Ring(RingError),
}

impl From<VramError> for NvencError {
    fn from(e: VramError) -> Self {
        Self::Vram(e)
    }
}

impl From<RingError> for NvencError {
    fn from(e: RingError) -> Self {
        Self::Ring(e)
    }
}

/// Validate and encode a 40-bit 256-byte-aligned GPU VA as a 32-bit NVENC
/// shifted offset (`addr >> 8`).
#[inline]
pub const fn encode_nvenc_offset(addr: u64) -> Result<u32, NvencError> {
    if addr % (NVENC_ALIGN as u64) != 0 || addr >= NVENC_VA_LIMIT {
        return Err(NvencError::InvalidGpuAddress { addr });
    }
    Ok((addr >> 8) as u32)
}

/// Ampere GA104 NVENC (`0xC7B7`) hardware encode session.
///
/// Allocates a GDDR6 bitstream output ring buffer, reconstructed reference
/// frames, encoder config buffer, pushbuffer staging area, and semaphore page
/// through [`VramAllocator`], accepts zero-copy VRAM input surfaces from
/// `sexdisplay`/Cabaret, and emits exact `0xC7B7` pushbuffers for zero-syscall
/// [`UserdRing`] submission.
pub struct NvencSession {
    config: NvencSessionConfig,
    surface_layout: SurfaceLayout,
    state: EncodeSessionState,
    bitstream_ring_alloc: VramAlloc,
    bitstream_slots: Vec<BitstreamRingSlot>,
    ring_head: usize,
    ring_tail: usize,
    recon_pool: Vec<ReconSurface>,
    enc_config_buf: VramAlloc,
    pushbuf_vram: VramAlloc,
    semaphore_buf: VramAlloc,
    pushbuf_cursor: u64,
    next_fence: u64,
    completed_fence: u64,
    frame_counter: u64,
    frames_in_gop: u32,
    frames_completed: u64,
    object_bound: bool,
}

impl NvencSession {
    /// Allocate GDDR6 resources and initialize a new GA104 NVENC encode session.
    ///
    /// Rolls back all partial VRAM allocations if any allocation fails.
    pub fn create(
        config: NvencSessionConfig,
        vram: &mut VramAllocator,
    ) -> Result<Self, NvencError> {
        let (max_w, max_h) = config.codec.max_dimensions();
        if config.width < NVENC_MIN_DIM
            || config.height < NVENC_MIN_DIM
            || config.width > max_w
            || config.height > max_h
        {
            return Err(NvencError::UnsupportedDimensions {
                codec: config.codec,
                width: config.width,
                height: config.height,
            });
        }
        config.rate_control.validate()?;
        if config.fps == 0 {
            return Err(NvencError::InvalidConfig("fps must be non-zero"));
        }
        if config.gop_length == 0 {
            return Err(NvencError::InvalidConfig("gop_length must be non-zero"));
        }
        if config.b_frames > 3 {
            return Err(NvencError::InvalidConfig("b_frames must be <= 3"));
        }
        if config.bitstream_ring_slots < MIN_BITSTREAM_RING_SLOTS
            || config.bitstream_ring_slots > MAX_BITSTREAM_RING_SLOTS
        {
            return Err(NvencError::InvalidConfig(
                "bitstream_ring_slots must be in 2..=16",
            ));
        }
        if config.recon_frames < MIN_RECON_FRAMES || config.recon_frames > MAX_RECON_FRAMES {
            return Err(NvencError::InvalidConfig("recon_frames must be in 2..=8"));
        }
        if config.codec.is_hdr10() && config.hdr10.is_none() {
            return Err(NvencError::InvalidConfig(
                "HevcMain10Hdr10 requires hdr10 metadata",
            ));
        }

        let slot_bytes = if config.bitstream_slot_bytes == 0 {
            DEFAULT_BITSTREAM_SLOT_BYTES
        } else {
            config.bitstream_slot_bytes
        };
        let aligned_slot_bytes = (slot_bytes + PAGE_4K - 1) & !(PAGE_4K - 1);
        if aligned_slot_bytes == 0 || aligned_slot_bytes > (u32::MAX as u64) {
            return Err(NvencError::InvalidConfig("bitstream_slot_bytes out of range"));
        }
        let total_ring_bytes = aligned_slot_bytes
            .checked_mul(config.bitstream_ring_slots as u64)
            .ok_or(NvencError::InvalidConfig("bitstream ring size overflow"))?;

        let surface_layout =
            SurfaceLayout::compute(config.width, config.height, config.codec.surface_format());

        let mut allocated: Vec<u64> = Vec::with_capacity(config.recon_frames as usize + 4);
        let mut try_alloc = |size: u64, align: u64, vram: &mut VramAllocator| -> Result<VramAlloc, NvencError> {
            match vram.alloc(size, align, config.owner_pd) {
                Ok(a) => {
                    allocated.push(a.addr);
                    Ok(a)
                }
                Err(e) => {
                    for &addr in &allocated {
                        let _ = vram.free(addr);
                    }
                    Err(NvencError::Vram(e))
                }
            }
        };

        let bitstream_ring_alloc = try_alloc(total_ring_bytes, PAGE_64K, vram)?;
        let enc_config_buf = try_alloc(DEFAULT_ENC_CONFIG_BYTES, PAGE_4K, vram)?;
        let pushbuf_vram = try_alloc(DEFAULT_ENC_PUSHBUF_BYTES, PAGE_4K, vram)?;
        let semaphore_buf = try_alloc(PAGE_4K, PAGE_4K, vram)?;

        let mut recon_pool = Vec::with_capacity(config.recon_frames as usize);
        for slot in 0..config.recon_frames {
            let alloc = try_alloc(surface_layout.total_bytes, PAGE_64K, vram)?;
            let luma_addr = alloc.addr;
            let chroma_addr = alloc.addr + surface_layout.chroma_offset;
            recon_pool.push(ReconSurface {
                slot,
                alloc,
                luma_addr,
                chroma_addr,
                layout: surface_layout,
            });
        }

        let mut bitstream_slots = Vec::with_capacity(config.bitstream_ring_slots as usize);
        for slot in 0..config.bitstream_ring_slots {
            bitstream_slots.push(BitstreamRingSlot {
                slot,
                gpu_va: bitstream_ring_alloc.addr + (slot as u64) * aligned_slot_bytes,
                capacity_bytes: aligned_slot_bytes as u32,
                state: BitstreamSlotState::Free,
            });
        }

        Ok(Self {
            config: NvencSessionConfig {
                bitstream_slot_bytes: aligned_slot_bytes,
                ..config
            },
            surface_layout,
            state: EncodeSessionState::Configured,
            bitstream_ring_alloc,
            bitstream_slots,
            ring_head: 0,
            ring_tail: 0,
            recon_pool,
            enc_config_buf,
            pushbuf_vram,
            semaphore_buf,
            pushbuf_cursor: 0,
            next_fence: 1,
            completed_fence: 0,
            frame_counter: 0,
            frames_in_gop: 0,
            frames_completed: 0,
            object_bound: false,
        })
    }

    pub const fn config(&self) -> NvencSessionConfig {
        self.config
    }

    pub const fn owner_pd(&self) -> u32 {
        self.config.owner_pd
    }

    pub const fn surface_layout(&self) -> SurfaceLayout {
        self.surface_layout
    }

    pub const fn state(&self) -> EncodeSessionState {
        self.state
    }

    pub fn bitstream_slots(&self) -> &[BitstreamRingSlot] {
        &self.bitstream_slots
    }

    pub fn recon_surfaces(&self) -> &[ReconSurface] {
        &self.recon_pool
    }

    pub const fn enc_config_buf(&self) -> VramAlloc {
        self.enc_config_buf
    }

    pub const fn semaphore_buf(&self) -> VramAlloc {
        self.semaphore_buf
    }

    pub const fn frames_submitted(&self) -> u64 {
        self.frame_counter
    }

    pub const fn frames_completed(&self) -> u64 {
        self.frames_completed
    }

    pub const fn completed_fence(&self) -> u64 {
        self.completed_fence
    }

    /// Number of free slots in the GDDR6 bitstream output ring.
    pub fn free_bitstream_slots(&self) -> usize {
        self.bitstream_slots
            .iter()
            .filter(|s| matches!(s.state, BitstreamSlotState::Free))
            .count()
    }

    /// Number of in-flight frames currently encoding on NVENC.
    pub fn in_flight_count(&self) -> usize {
        self.bitstream_slots
            .iter()
            .filter(|s| matches!(s.state, BitstreamSlotState::Encoding { .. }))
            .count()
    }

    /// Total physical GDDR6 bytes allocated by this NVENC session.
    pub fn total_vram_bytes(&self) -> u64 {
        let recon_bytes: u64 = self.recon_pool.iter().map(|r| r.alloc.size).sum();
        recon_bytes
            + self.bitstream_ring_alloc.size
            + self.enc_config_buf.size
            + self.pushbuf_vram.size
            + self.semaphore_buf.size
    }

    /// Dynamically update rate control (e.g., adaptive bitrate for Cabaret live
    /// streaming) without tearing down the hardware encode session.
    pub fn reconfigure_rate_control(&mut self, rc: RateControlMode) -> Result<(), NvencError> {
        if self.state == EncodeSessionState::Closed {
            return Err(NvencError::InvalidState { state: self.state });
        }
        rc.validate()?;
        self.config.rate_control = rc;
        Ok(())
    }

    /// Validate a zero-copy VRAM input surface from `sexdisplay` or Cabaret.
    pub fn validate_input_surface(&self, input: &ZeroCopyInputSurface) -> Result<(), NvencError> {
        if input.width != self.config.width || input.height != self.config.height {
            return Err(NvencError::InvalidInputSurface(
                "input surface dimensions do not match session",
            ));
        }
        if input.format != self.config.codec.surface_format() {
            return Err(NvencError::InvalidInputSurface(
                "input surface pixel format does not match codec",
            ));
        }
        let min_row = (input.width as u32) * input.format.bytes_per_sample();
        if input.pitch < min_row || input.pitch % NVENC_ALIGN != 0 {
            return Err(NvencError::InvalidInputSurface(
                "input surface pitch must be 256-byte aligned and >= row bytes",
            ));
        }
        if input.luma_addr == 0 || input.chroma_addr == 0 {
            return Err(NvencError::InvalidInputSurface(
                "input surface luma/chroma GPU VA must be non-zero",
            ));
        }
        let _ = encode_nvenc_offset(input.luma_addr)?;
        let _ = encode_nvenc_offset(input.chroma_addr)?;
        Ok(())
    }

    /// Compute the control parameter word written to `NVC7B7_SET_CONTROL_PARAMS`.
    pub const fn control_params(&self, pic_type: PictureType) -> u32 {
        let codec_bits = self.config.codec.application_id() & 0xF;
        let hdr10_bit = if self.config.codec.is_hdr10() {
            1u32 << 8
        } else {
            0
        };
        let rc_bits = self.config.rate_control.mode_bits();
        let pic_bits = ((pic_type as u32) & 0x3) << 16;
        codec_bits | hdr10_bit | rc_bits | pic_bits
    }

    /// Select the picture type (`Idr`, `P`, or `B`) for the next frame.
    fn next_picture_type(&self, force_idr: bool) -> PictureType {
        if force_idr || self.frame_counter == 0 || self.frames_in_gop >= self.config.gop_length {
            PictureType::Idr
        } else if self.config.b_frames > 0
            && (self.frames_in_gop % (self.config.b_frames as u32 + 1)) != 0
        {
            PictureType::B
        } else {
            PictureType::P
        }
    }

    /// Encode the exact `0xC7B7` NVENC pushbuffer method stream for one frame
    /// into `words` and return the corresponding [`GpEntry`].
    #[allow(clippy::too_many_arguments)]
    pub fn encode_frame_pushbuf(
        &self,
        input: &ZeroCopyInputSurface,
        pic_type: PictureType,
        bitstream_slot: u8,
        recon_slot: u8,
        fence: u64,
        pushbuf_gpu_va: u64,
        bind_object: bool,
        words: &mut Vec<u32>,
    ) -> Result<GpEntry, NvencError> {
        if self.state == EncodeSessionState::Closed {
            return Err(NvencError::InvalidState { state: self.state });
        }
        self.validate_input_surface(input)?;

        let bs_slot = self
            .bitstream_slots
            .get(bitstream_slot as usize)
            .ok_or(NvencError::InvalidConfig("invalid bitstream slot"))?;
        let _ = self
            .recon_pool
            .get(recon_slot as usize)
            .ok_or(NvencError::InvalidConfig("invalid recon slot"))?;

        let enc_cfg_off = encode_nvenc_offset(self.enc_config_buf.addr)?;
        let in_luma_off = encode_nvenc_offset(input.luma_addr)?;
        let in_chroma_off = encode_nvenc_offset(input.chroma_addr)?;
        let out_bs_off = encode_nvenc_offset(bs_slot.gpu_va)?;
        let sem_va = self.semaphore_buf.addr;
        if sem_va % 4 != 0 || sem_va >= NVENC_VA_LIMIT {
            return Err(NvencError::InvalidGpuAddress { addr: sem_va });
        }

        let start_len = words.len();

        // 1. Optional SET_OBJECT (0x0000) binding AMPERE_NVENC_CLASS (0xC7B7).
        if bind_object {
            words.push(method_inc(NVENC_SUBCH, methods::SET_OBJECT, 1));
            words.push(NVENC_CLASS);
        }

        // 2. SET_APPLICATION_ID (0x0200) selecting H.264 or HEVC.
        words.push(method_inc(NVENC_SUBCH, methods::SET_APPLICATION_ID, 1));
        words.push(self.config.codec.application_id());

        // 3. SET_CONTROL_PARAMS (0x0400) + SET_ENC_CONFIG (0x0404)
        //    + SET_IN_PIC_LUMA (0x0408) + SET_IN_PIC_CHROMA (0x040C)
        //    + SET_OUT_BITSTREAM (0x0410) + SET_OUT_BITSTREAM_SIZE (0x0414).
        words.push(method_inc(NVENC_SUBCH, methods::SET_CONTROL_PARAMS, 6));
        words.push(self.control_params(pic_type));
        words.push(enc_cfg_off);
        words.push(in_luma_off);
        words.push(in_chroma_off);
        words.push(out_bs_off);
        words.push(bs_slot.capacity_bytes);

        // 4. Bind reconstructed reference frame pool in GDDR6.
        for recon in &self.recon_pool {
            let rl = encode_nvenc_offset(recon.luma_addr)?;
            let rc = encode_nvenc_offset(recon.chroma_addr)?;
            words.push(method_inc(
                NVENC_SUBCH,
                methods::recon_luma_slot(recon.slot),
                1,
            ));
            words.push(rl);
            words.push(method_inc(
                NVENC_SUBCH,
                methods::recon_chroma_slot(recon.slot),
                1,
            ));
            words.push(rc);
        }

        // 5. SET_PICTURE_INDEX (0x0470): target recon slot + picture type.
        words.push(method_inc(NVENC_SUBCH, methods::SET_PICTURE_INDEX, 1));
        words.push((recon_slot as u32) | ((pic_type as u32) << 8));

        // 6. EXECUTE (0x0300) — kick Falcon hardware encode.
        words.push(method_inc(NVENC_SUBCH, methods::EXECUTE, 1));
        words.push(EXECUTE_AWAKEN_ENABLE);

        // 7. SEMAPHORE_A..D (0x0240..0x024C) — release 32-bit fence on completion.
        words.push(method_inc(NVENC_SUBCH, methods::SEMAPHORE_A, 4));
        words.push(((sem_va >> 32) & 0xFF) as u32);
        words.push(sem_va as u32);
        words.push(fence as u32);
        words.push(SEMAPHORE_D_RELEASE_AWAKEN);

        let dwords = (words.len() - start_len) as u32;
        let sync_wait = matches!(pic_type, PictureType::Idr);
        let gp_entry = GpEntry::encode(pushbuf_gpu_va, dwords, sync_wait)?;
        Ok(gp_entry)
    }

    /// Submit one zero-copy VRAM frame for hardware NVENC encoding via
    /// zero-syscall [`UserdRing`].
    pub fn encode_frame(
        &mut self,
        input: &ZeroCopyInputSurface,
        force_idr: bool,
        pushbuf_words: &mut Vec<u32>,
        ring: &mut UserdRing,
        ring_buf: &mut [GpEntry],
        transport: &mut impl DoorbellTransport,
    ) -> Result<EncodeSubmission, NvencError> {
        if matches!(
            self.state,
            EncodeSessionState::Closed | EncodeSessionState::Draining
        ) {
            return Err(NvencError::InvalidState { state: self.state });
        }
        self.validate_input_surface(input)?;

        let slot_idx = self.ring_head;
        if !matches!(self.bitstream_slots[slot_idx].state, BitstreamSlotState::Free) {
            return Err(NvencError::BitstreamRingFull);
        }

        let pic_type = self.next_picture_type(force_idr);
        let recon_slot = (self.frame_counter % (self.recon_pool.len() as u64)) as u8;
        let fence = self.next_fence;
        let bind_object = !self.object_bound;

        let mut staged = Vec::with_capacity(64);
        let tentative_va = self.pushbuf_vram.addr + self.pushbuf_cursor;
        let _ = self.encode_frame_pushbuf(
            input,
            pic_type,
            slot_idx as u8,
            recon_slot,
            fence,
            tentative_va,
            bind_object,
            &mut staged,
        )?;
        let packet_bytes = (staged.len() as u64) * 4;
        if packet_bytes > self.pushbuf_vram.size {
            return Err(NvencError::PushbufOverflow {
                needed_bytes: packet_bytes,
                capacity_bytes: self.pushbuf_vram.size,
            });
        }

        let offset = if self.pushbuf_cursor + packet_bytes > self.pushbuf_vram.size {
            0
        } else {
            self.pushbuf_cursor
        };
        let pushbuf_gpu_va = self.pushbuf_vram.addr + offset;
        let sync_wait = matches!(pic_type, PictureType::Idr);
        let gp_entry = GpEntry::encode(pushbuf_gpu_va, staged.len() as u32, sync_wait)?;

        let doorbell = ring.submit_one(ring_buf, transport, gp_entry)?;

        // Commit state updates after doorbell publication succeeds.
        pushbuf_words.extend_from_slice(&staged);
        let frame_index = self.frame_counter;
        let bitstream_gpu_va = self.bitstream_slots[slot_idx].gpu_va;
        self.bitstream_slots[slot_idx].state = BitstreamSlotState::Encoding {
            frame_index,
            fence,
            pic_type,
            pts_us: input.pts_us,
        };
        self.ring_head = (self.ring_head + 1) % self.bitstream_slots.len();
        self.pushbuf_cursor = (offset + packet_bytes) % self.pushbuf_vram.size;
        self.next_fence += 1;
        self.frame_counter += 1;
        self.frames_in_gop = if matches!(pic_type, PictureType::Idr) {
            1
        } else {
            self.frames_in_gop + 1
        };
        self.object_bound = true;
        self.state = EncodeSessionState::Encoding;

        Ok(EncodeSubmission {
            frame_index,
            pic_type,
            bitstream_slot: slot_idx as u8,
            bitstream_gpu_va,
            recon_slot,
            fence,
            pushbuf_gpu_va,
            pushbuf_dwords: staged.len() as u32,
            gp_entry,
            doorbell,
        })
    }

    /// Notify the session that hardware NVENC completed `fence` and wrote
    /// `encoded_bytes` into its bitstream ring slot.
    pub fn complete_packet(
        &mut self,
        fence: u64,
        encoded_bytes: u32,
    ) -> Result<EncodedPacket, NvencError> {
        if self.state == EncodeSessionState::Closed {
            return Err(NvencError::InvalidState { state: self.state });
        }
        let mut found = None;
        for slot in &mut self.bitstream_slots {
            if let BitstreamSlotState::Encoding {
                frame_index,
                fence: slot_fence,
                pic_type,
                pts_us,
            } = slot.state
            {
                if slot_fence == fence && fence != 0 {
                    if encoded_bytes == 0 || encoded_bytes > slot.capacity_bytes {
                        return Err(NvencError::BitstreamOverflow {
                            encoded_bytes,
                            capacity_bytes: slot.capacity_bytes,
                        });
                    }
                    slot.state = BitstreamSlotState::Ready {
                        frame_index,
                        fence,
                        pic_type,
                        pts_us,
                        encoded_bytes,
                    };
                    found = Some(EncodedPacket {
                        frame_index,
                        pic_type,
                        bitstream_slot: slot.slot,
                        gpu_va: slot.gpu_va,
                        encoded_bytes,
                        pts_us,
                        fence,
                    });
                    break;
                }
            }
        }
        let Some(pkt) = found else {
            return Err(NvencError::UnknownFence { fence });
        };

        if fence > self.completed_fence {
            self.completed_fence = fence;
        }
        self.frames_completed += 1;
        if self.in_flight_count() == 0 && self.state == EncodeSessionState::Encoding {
            self.state = EncodeSessionState::Configured;
        }
        Ok(pkt)
    }

    /// Consume the oldest completed encoded bitstream packet in FIFO order and
    /// return its GDDR6 ring slot to `Free`.
    pub fn consume_packet(&mut self) -> Result<EncodedPacket, NvencError> {
        if self.state == EncodeSessionState::Closed {
            return Err(NvencError::InvalidState { state: self.state });
        }
        let tail = self.ring_tail;
        let slot = &mut self.bitstream_slots[tail];
        match slot.state {
            BitstreamSlotState::Ready {
                frame_index,
                fence,
                pic_type,
                pts_us,
                encoded_bytes,
            } => {
                let pkt = EncodedPacket {
                    frame_index,
                    pic_type,
                    bitstream_slot: slot.slot,
                    gpu_va: slot.gpu_va,
                    encoded_bytes,
                    pts_us,
                    fence,
                };
                slot.state = BitstreamSlotState::Free;
                self.ring_tail = (self.ring_tail + 1) % self.bitstream_slots.len();
                Ok(pkt)
            }
            _ => Err(NvencError::NoReadyPacket),
        }
    }

    /// Transition the session to [`EncodeSessionState::Draining`] (no new frames
    /// accepted while remaining packets are completed and consumed).
    pub fn begin_drain(&mut self) -> Result<(), NvencError> {
        if self.state == EncodeSessionState::Closed {
            return Err(NvencError::InvalidState { state: self.state });
        }
        self.state = EncodeSessionState::Draining;
        Ok(())
    }

    /// Tear down this NVENC session and reclaim 100% of its GDDR6 VRAM via
    /// [`VramAllocator::free_owner`].
    pub fn destroy(mut self, vram: &mut VramAllocator) -> ReclaimSummary {
        self.state = EncodeSessionState::Closed;
        self.bitstream_slots.clear();
        self.recon_pool.clear();
        vram.free_owner(self.config.owner_pd)
    }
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
        VramAllocator::new(16 * 1024 * 1024, 512 * 1024 * 1024).unwrap()
    }

    #[test]
    fn validates_rate_control_and_hdr10_requirements() {
        let mut vram = make_vram();

        // Missing HDR10 metadata for Main10 HDR10 rejected.
        let mut bad_hdr = NvencSessionConfig::preset_cabaret_4k60_hdr10(
            200,
            RateControlMode::Cbr {
                bitrate_kbps: 25_000,
                vbv_buffer_kb: 4096,
            },
        );
        bad_hdr.hdr10 = None;
        assert!(matches!(
            NvencSession::create(bad_hdr, &mut vram),
            Err(NvencError::InvalidConfig(_))
        ));

        // Invalid CQP > 51 rejected.
        let bad_cqp = NvencSessionConfig::preset_cabaret_4k60_hdr10(
            200,
            RateControlMode::Cqp {
                qp_i: 20,
                qp_p: 22,
                qp_b: 52,
            },
        );
        assert!(matches!(
            NvencSession::create(bad_cqp, &mut vram),
            Err(NvencError::InvalidRateControl)
        ));

        // VBR max < avg rejected.
        let bad_vbr = NvencSessionConfig::preset_cabaret_4k60_hdr10(
            200,
            RateControlMode::Vbr {
                avg_bitrate_kbps: 30_000,
                max_bitrate_kbps: 20_000,
                vbv_buffer_kb: 4096,
            },
        );
        assert!(matches!(
            NvencSession::create(bad_vbr, &mut vram),
            Err(NvencError::InvalidRateControl)
        ));
        assert_eq!(vram.stats().allocated_bytes, 0);
    }

    #[test]
    fn encodes_c7b7_pushbuffer_zero_copy_hdr10_and_cycles_bitstream_ring() {
        let mut vram = make_vram();
        let cfg = NvencSessionConfig::preset_cabaret_4k60_hdr10(
            202,
            RateControlMode::Cbr {
                bitrate_kbps: 35_000,
                vbv_buffer_kb: 8192,
            },
        );
        let mut session = NvencSession::create(cfg, &mut vram).unwrap();
        assert_eq!(session.state(), EncodeSessionState::Configured);
        assert_eq!(session.bitstream_slots().len(), 6);
        assert_eq!(session.recon_surfaces().len(), 3);

        // Allocate a simulated zero-copy Cabaret compositor P010 surface under another PD.
        let compositor_layout = SurfaceLayout::compute(3840, 2160, SurfaceFormat::P010);
        let compositor_alloc = vram
            .alloc(compositor_layout.total_bytes, PAGE_64K, 999)
            .unwrap();
        let input = ZeroCopyInputSurface {
            luma_addr: compositor_alloc.addr,
            chroma_addr: compositor_alloc.addr + compositor_layout.chroma_offset,
            pitch: compositor_layout.pitch,
            width: 3840,
            height: 2160,
            format: SurfaceFormat::P010,
            pts_us: 16_666,
        };

        let mut ring = UserdRing::new(64, 0x0001_0009, 202, 9).unwrap();
        let mut ring_buf = vec![GpEntry::default(); 64];
        let mut doorbell = MockDoorbell::new();
        let mut pushbuf = Vec::new();

        // Frame 0: automatic IDR.
        let sub0 = session
            .encode_frame(&input, false, &mut pushbuf, &mut ring, &mut ring_buf, &mut doorbell)
            .unwrap();
        assert_eq!(sub0.pic_type, PictureType::Idr);
        assert!(sub0.gp_entry.sync());
        assert_eq!(sub0.bitstream_slot, 0);
        assert_eq!(doorbell.rings, 1);

        // Verify exact 0xC7B7 method headers.
        assert_eq!(pushbuf[0], method_inc(NVENC_SUBCH, methods::SET_OBJECT, 1));
        assert_eq!(pushbuf[1], NVENC_CLASS);
        assert_eq!(
            pushbuf[2],
            method_inc(NVENC_SUBCH, methods::SET_APPLICATION_ID, 1)
        );
        assert_eq!(pushbuf[3], app_id::HEVC);
        assert_eq!(
            pushbuf[4],
            method_inc(NVENC_SUBCH, methods::SET_CONTROL_PARAMS, 6)
        );
        assert_eq!(pushbuf[7], encode_nvenc_offset(input.luma_addr).unwrap());
        assert_eq!(pushbuf[8], encode_nvenc_offset(input.chroma_addr).unwrap());
        assert!(pushbuf.contains(&method_inc(NVENC_SUBCH, methods::EXECUTE, 1)));
        assert!(pushbuf.contains(&method_inc(NVENC_SUBCH, methods::SEMAPHORE_A, 4)));

        // Dynamic bitrate adjustment mid-stream (CBR -> VBR).
        session
            .reconfigure_rate_control(RateControlMode::Vbr {
                avg_bitrate_kbps: 28_000,
                max_bitrate_kbps: 45_000,
                vbv_buffer_kb: 8192,
            })
            .unwrap();

        // Frame 1: P-frame.
        let mut input1 = input;
        input1.pts_us = 33_333;
        let sub1 = session
            .encode_frame(&input1, false, &mut pushbuf, &mut ring, &mut ring_buf, &mut doorbell)
            .unwrap();
        assert_eq!(sub1.pic_type, PictureType::P);
        assert!(!sub1.gp_entry.sync());
        assert_eq!(sub1.bitstream_slot, 1);

        // Complete and consume both packets in FIFO order.
        let pkt0 = session.complete_packet(sub0.fence, 180_000).unwrap();
        assert_eq!(pkt0.pic_type, PictureType::Idr);
        let pkt1 = session.complete_packet(sub1.fence, 42_000).unwrap();
        assert_eq!(pkt1.pic_type, PictureType::P);

        assert_eq!(session.consume_packet().unwrap(), pkt0);
        assert_eq!(session.consume_packet().unwrap(), pkt1);
        assert!(matches!(
            session.consume_packet(),
            Err(NvencError::NoReadyPacket)
        ));
        assert_eq!(session.free_bitstream_slots(), 6);

        // Destroy NVENC session; compositor VRAM under PD 999 remains untouched!
        let enc_bytes = session.total_vram_bytes();
        let reclaimed = session.destroy(&mut vram);
        assert_eq!(reclaimed.owner_pd, 202);
        assert_eq!(reclaimed.freed_bytes, enc_bytes);
        assert_eq!(vram.stats().allocated_bytes, compositor_alloc.size);
    }

    #[test]
    fn rejects_mismatched_zero_copy_input_format_and_backpressures_full_ring() {
        let mut vram = make_vram();
        let mut cfg = NvencSessionConfig::preset_cabaret_1080p60_h264(203, 8_000);
        cfg.bitstream_ring_slots = 2;
        let mut session = NvencSession::create(cfg, &mut vram).unwrap();

        // Wrong pixel format (P010 instead of NV12 for H.264).
        let bad_surf = ZeroCopyInputSurface {
            luma_addr: 0x0400_0000,
            chroma_addr: 0x0440_0000,
            pitch: 4096,
            width: 1920,
            height: 1080,
            format: SurfaceFormat::P010,
            pts_us: 0,
        };
        assert!(matches!(
            session.validate_input_surface(&bad_surf),
            Err(NvencError::InvalidInputSurface(_))
        ));

        let good_surf = ZeroCopyInputSurface {
            luma_addr: 0x0400_0000,
            chroma_addr: 0x0440_0000,
            pitch: 2048,
            width: 1920,
            height: 1080,
            format: SurfaceFormat::Nv12,
            pts_us: 0,
        };
        let mut ring = UserdRing::new(16, 0x0001_000A, 203, 10).unwrap();
        let mut ring_buf = vec![GpEntry::default(); 16];
        let mut doorbell = MockDoorbell::new();
        let mut pushbuf = Vec::new();

        session
            .encode_frame(&good_surf, false, &mut pushbuf, &mut ring, &mut ring_buf, &mut doorbell)
            .unwrap();
        session
            .encode_frame(&good_surf, false, &mut pushbuf, &mut ring, &mut ring_buf, &mut doorbell)
            .unwrap();
        // Third frame hits BitstreamRingFull backpressure until consumer drains.
        assert!(matches!(
            session.encode_frame(&good_surf, false, &mut pushbuf, &mut ring, &mut ring_buf, &mut doorbell),
            Err(NvencError::BitstreamRingFull)
        ));

        session.destroy(&mut vram);
        assert_eq!(vram.stats().allocated_bytes, 0);
    }
}
