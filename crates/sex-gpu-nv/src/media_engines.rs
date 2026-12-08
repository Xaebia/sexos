// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Ampere GA104 NVDEC/NVENC/OFA media engine discovery and channel parameter
//! builders (`no_std`).
//!
//! Hardware classes and RM control IDs follow NVIDIA open-gpu-kernel-modules
//! R535 (`clc7b0.h`, `clc7b7.h`, `clc6fa.h`, `ctrl2080gpu.h`, `ctrl0080fifo.h`,
//! and `cl2080.h` engine types).

use crate::{rd32, wr32, Error};

/// Ampere GA10x NVDEC hardware decoder class (`NVC7B0_VIDEO_DECODER`).
/// Supports AV1 8/10-bit, HEVC Main/Main10, H.264, VP9, and MPEG-2.
pub const AMPERE_NVDEC_CLASS: u32 = 0xC7B0;

/// Ampere GA10x NVENC hardware encoder class (`NVC7B7_VIDEO_ENCODER`).
/// Supports H.264 and HEVC 8/10-bit.
pub const AMPERE_NVENC_CLASS: u32 = 0xC7B7;

/// Ampere GA10x Optical Flow Accelerator class (`NVC6FA_VIDEO_OFA`).
pub const AMPERE_OFA_CLASS: u32 = 0xC6FA;

/// `NV2080_CTRL_CMD_GPU_GET_ENGINES_V2` on the subdevice.
pub const NV2080_CTRL_CMD_GPU_GET_ENGINES_V2: u32 = 0x2080_0170;

/// `NV0080_CTRL_CMD_FIFO_GET_ENGINE_CONTEXT_PROPERTIES` on the device.
pub const NV0080_CTRL_CMD_FIFO_GET_ENGINE_CONTEXT_PROPERTIES: u32 = 0x0080_1707;

/// Maximum entries in `NV2080_CTRL_GPU_GET_ENGINES_V2_PARAMS.engineList`.
pub const NV2080_ENGINE_TYPE_LAST: usize = 64;

/// R535 `NV2080_ENGINE_TYPE_NVDEC0..=NVDEC7` range (`cl2080.h`).
pub const NV2080_ENGINE_TYPE_NVDEC0: u32 = 19;
pub const NV2080_ENGINE_TYPE_NVDEC1: u32 = 20;
pub const NV2080_ENGINE_TYPE_NVDEC7: u32 = 26;

/// R535 `NV2080_ENGINE_TYPE_NVENC0..=NVENC2` range (`cl2080.h`).
pub const NV2080_ENGINE_TYPE_NVENC0: u32 = 27;
pub const NV2080_ENGINE_TYPE_NVENC2: u32 = 29;

/// R535 `NV2080_ENGINE_TYPE_OFA` (`cl2080.h`).
pub const NV2080_ENGINE_TYPE_OFA: u32 = 52;

/// Maximum NVDEC instances on Ampere/GA10x RM engine tables.
pub const MAX_NVDEC_ENGINES: usize = 8;
/// Maximum NVENC instances on Ampere/GA10x RM engine tables.
pub const MAX_NVENC_ENGINES: usize = 3;
/// Maximum OFA instances on Ampere/GA10x RM engine tables.
pub const MAX_OFA_ENGINES: usize = 1;
/// Maximum total media engines tracked in one [`MediaEngineInventory`].
pub const MAX_MEDIA_ENGINES: usize = MAX_NVDEC_ENGINES + MAX_NVENC_ENGINES + MAX_OFA_ENGINES;

/// Default GPFIFO ring length for media channels (power of two).
pub const DEFAULT_MEDIA_GPFIFO_ENTRIES: u32 = 512;
/// Minimum allowed GPFIFO ring length for a media channel.
pub const MIN_MEDIA_GPFIFO_ENTRIES: u32 = 32;
/// Maximum allowed GPFIFO ring length for a media channel.
pub const MAX_MEDIA_GPFIFO_ENTRIES: u32 = 4096;

/// Byte length of `NV0080_CTRL_FIFO_GET_ENGINE_CONTEXT_PROPERTIES_PARAMS`:
/// `engineId: u32`, `alignment: u32`, `size: u32`.
pub const ENGINE_CONTEXT_PROPERTIES_BYTES: usize = 12;

/// Video codec or accelerator workload supported by GA104 media engines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoCodec {
    Av1_8Bit,
    Av1_10Bit,
    HevcMain,
    HevcMain10,
    H264,
    Vp9,
    Mpeg2,
    OpticalFlow,
}

impl VideoCodec {
    /// Bitmask value corresponding to this codec in [`CodecSupport`].
    pub const fn bit(self) -> u32 {
        match self {
            Self::Av1_8Bit => 1 << 0,
            Self::Av1_10Bit => 1 << 1,
            Self::HevcMain => 1 << 2,
            Self::HevcMain10 => 1 << 3,
            Self::H264 => 1 << 4,
            Self::Vp9 => 1 << 5,
            Self::Mpeg2 => 1 << 6,
            Self::OpticalFlow => 1 << 7,
        }
    }
}

/// Bitmask of codecs supported by a hardware media engine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CodecSupport(u32);

impl CodecSupport {
    pub const NONE: Self = Self(0);
    pub const AV1_8BIT: Self = Self(VideoCodec::Av1_8Bit.bit());
    pub const AV1_10BIT: Self = Self(VideoCodec::Av1_10Bit.bit());
    pub const HEVC_MAIN: Self = Self(VideoCodec::HevcMain.bit());
    pub const HEVC_MAIN10: Self = Self(VideoCodec::HevcMain10.bit());
    pub const H264: Self = Self(VideoCodec::H264.bit());
    pub const VP9: Self = Self(VideoCodec::Vp9.bit());
    pub const MPEG2: Self = Self(VideoCodec::Mpeg2.bit());
    pub const OPTICAL_FLOW: Self = Self(VideoCodec::OpticalFlow.bit());

    /// GA104 NVDEC (5th-gen, class `0xC7B0`): AV1 8/10-bit, HEVC Main/Main10,
    /// H.264, VP9, MPEG-2.
    pub const GA104_NVDEC: Self = Self(
        Self::AV1_8BIT.0
            | Self::AV1_10BIT.0
            | Self::HEVC_MAIN.0
            | Self::HEVC_MAIN10.0
            | Self::H264.0
            | Self::VP9.0
            | Self::MPEG2.0,
    );

    /// GA104 NVENC (7th-gen, class `0xC7B7`): H.264 and HEVC 8/10-bit.
    pub const GA104_NVENC: Self = Self(Self::H264.0 | Self::HEVC_MAIN.0 | Self::HEVC_MAIN10.0);

    /// GA104 OFA (class `0xC6FA`): hardware optical flow acceleration.
    pub const GA104_OFA: Self = Self(Self::OPTICAL_FLOW.0);

    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub const fn contains(self, codec: VideoCodec) -> bool {
        (self.0 & codec.bit()) != 0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Hardware media engine family on Ampere GA104.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaEngineKind {
    Nvdec,
    Nvenc,
    Ofa,
}

impl MediaEngineKind {
    /// Ampere GA104 hardware class ID for this media engine kind.
    pub const fn ga104_class(self) -> u32 {
        match self {
            Self::Nvdec => AMPERE_NVDEC_CLASS,
            Self::Nvenc => AMPERE_NVENC_CLASS,
            Self::Ofa => AMPERE_OFA_CLASS,
        }
    }

    /// GA104 codec capability bitmask for this engine kind.
    pub const fn ga104_codecs(self) -> CodecSupport {
        match self {
            Self::Nvdec => CodecSupport::GA104_NVDEC,
            Self::Nvenc => CodecSupport::GA104_NVENC,
            Self::Ofa => CodecSupport::GA104_OFA,
        }
    }

    /// Maximum coded frame dimensions `(width, height)` on GA104.
    pub const fn ga104_max_dimensions(self) -> (u16, u16) {
        match self {
            Self::Nvdec => (8192, 8192),
            Self::Nvenc => (8192, 8192),
            Self::Ofa => (8192, 8192),
        }
    }

    /// Returns true if this engine family supports `codec` on GA104.
    pub const fn supports_codec(self, codec: VideoCodec) -> bool {
        self.ga104_codecs().contains(codec)
    }

    /// Map a raw R535 `NV2080_ENGINE_TYPE_*` value into `(kind, instance)`.
    pub const fn from_rm_engine_type(engine_type: u32) -> Option<(Self, u8)> {
        if engine_type >= NV2080_ENGINE_TYPE_NVDEC0 && engine_type <= NV2080_ENGINE_TYPE_NVDEC7 {
            Some((Self::Nvdec, (engine_type - NV2080_ENGINE_TYPE_NVDEC0) as u8))
        } else if engine_type >= NV2080_ENGINE_TYPE_NVENC0
            && engine_type <= NV2080_ENGINE_TYPE_NVENC2
        {
            Some((Self::Nvenc, (engine_type - NV2080_ENGINE_TYPE_NVENC0) as u8))
        } else if engine_type == NV2080_ENGINE_TYPE_OFA {
            Some((Self::Ofa, 0))
        } else {
            None
        }
    }
}

/// Discovered GA104 media engine instance and its capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaEngineDescriptor {
    pub kind: MediaEngineKind,
    pub instance: u8,
    pub rm_engine_type: u32,
    pub hw_class: u32,
    pub codecs: CodecSupport,
    pub max_width: u16,
    pub max_height: u16,
}

impl MediaEngineDescriptor {
    /// Construct a GA104 descriptor from a raw `NV2080_ENGINE_TYPE_*` value.
    /// Returns `None` for non-media or unsupported RM engine types.
    pub const fn from_rm_engine_type(rm_engine_type: u32) -> Option<Self> {
        let Some((kind, instance)) = MediaEngineKind::from_rm_engine_type(rm_engine_type) else {
            return None;
        };
        let (max_width, max_height) = kind.ga104_max_dimensions();
        Some(Self {
            kind,
            instance,
            rm_engine_type,
            hw_class: kind.ga104_class(),
            codecs: kind.ga104_codecs(),
            max_width,
            max_height,
        })
    }

    pub const fn supports_codec(&self, codec: VideoCodec) -> bool {
        self.codecs.contains(codec)
    }
}

/// Parsed response of `NV0080_CTRL_CMD_FIFO_GET_ENGINE_CONTEXT_PROPERTIES`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineContextProperties {
    pub engine_id: u32,
    pub alignment: u32,
    pub size: u32,
}

impl EngineContextProperties {
    /// Encode request parameters for `NV0080_CTRL_CMD_FIFO_GET_ENGINE_CONTEXT_PROPERTIES`.
    pub fn encode_request(engine_id: u32) -> [u8; ENGINE_CONTEXT_PROPERTIES_BYTES] {
        let mut buf = [0u8; ENGINE_CONTEXT_PROPERTIES_BYTES];
        wr32(&mut buf, 0, engine_id);
        buf
    }

    /// Decode response parameters from `NV0080_CTRL_CMD_FIFO_GET_ENGINE_CONTEXT_PROPERTIES`.
    pub fn parse_reply(payload: &[u8]) -> Result<Self, Error> {
        if payload.len() < ENGINE_CONTEXT_PROPERTIES_BYTES {
            return Err(Error::Gsp("short FIFO engine context properties reply"));
        }
        let engine_id = rd32(payload, 0).unwrap();
        let alignment = rd32(payload, 4).unwrap();
        let size = rd32(payload, 8).unwrap();
        if size == 0 || alignment == 0 || !alignment.is_power_of_two() {
            return Err(Error::Gsp("invalid FIFO engine context properties"));
        }
        Ok(Self {
            engine_id,
            alignment,
            size,
        })
    }
}

/// Inventory of GA104 NVDEC/NVENC/OFA engines discovered from GSP-RM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaEngineInventory {
    engines: [Option<MediaEngineDescriptor>; MAX_MEDIA_ENGINES],
    count: usize,
    nvdec_count: u8,
    nvenc_count: u8,
    ofa_count: u8,
    ignored_engines: u16,
}

impl MediaEngineInventory {
    /// Create an empty inventory.
    pub const fn empty() -> Self {
        Self {
            engines: [None; MAX_MEDIA_ENGINES],
            count: 0,
            nvdec_count: 0,
            nvenc_count: 0,
            ofa_count: 0,
            ignored_engines: 0,
        }
    }

    /// Parse a raw `NV2080_CTRL_CMD_GPU_GET_ENGINES_V2` engine list slice into
    /// a GA104 media engine inventory.
    ///
    /// Non-media engines (e.g. GR, COPY, SW, SEC2, HOST) and unknown engine
    /// types are filtered out and counted in [`Self::ignored_engines`].
    /// Duplicate media engine entries are ignored after their first occurrence.
    pub fn from_rm_engines(rm_engines: &[u32]) -> Self {
        let mut inv = Self::empty();
        for &raw in rm_engines {
            let Some(desc) = MediaEngineDescriptor::from_rm_engine_type(raw) else {
                inv.ignored_engines = inv.ignored_engines.saturating_add(1);
                continue;
            };
            if inv.contains_rm_engine(raw) {
                continue;
            }
            if inv.count < MAX_MEDIA_ENGINES {
                inv.engines[inv.count] = Some(desc);
                inv.count += 1;
                match desc.kind {
                    MediaEngineKind::Nvdec => inv.nvdec_count += 1,
                    MediaEngineKind::Nvenc => inv.nvenc_count += 1,
                    MediaEngineKind::Ofa => inv.ofa_count += 1,
                }
            }
        }
        inv
    }

    /// Parse a raw `NV2080_CTRL_CMD_GPU_GET_ENGINES_V2` reply payload:
    /// `engineCount: u32` at offset 0 followed by `engineList[engineCount]` of
    /// little-endian `u32` engine type IDs.
    pub fn parse_get_engines_v2_reply(payload: &[u8]) -> Result<Self, Error> {
        let Some(engine_count) = rd32(payload, 0) else {
            return Err(Error::Gsp("short GPU_GET_ENGINES_V2 reply"));
        };
        let count = engine_count as usize;
        if count > NV2080_ENGINE_TYPE_LAST {
            return Err(Error::Gsp("GPU_GET_ENGINES_V2 engineCount exceeds limit"));
        }
        let needed = 4 + count * 4;
        if payload.len() < needed {
            return Err(Error::Gsp("truncated GPU_GET_ENGINES_V2 engineList"));
        }
        let mut raw = [0u32; NV2080_ENGINE_TYPE_LAST];
        for (i, slot) in raw.iter_mut().take(count).enumerate() {
            *slot = rd32(payload, 4 + i * 4).unwrap();
        }
        Ok(Self::from_rm_engines(&raw[..count]))
    }

    fn contains_rm_engine(&self, rm_engine_type: u32) -> bool {
        let mut i = 0;
        while i < self.count {
            if let Some(desc) = self.engines[i] {
                if desc.rm_engine_type == rm_engine_type {
                    return true;
                }
            }
            i += 1;
        }
        false
    }

    pub const fn len(&self) -> usize {
        self.count
    }

    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub const fn nvdec_count(&self) -> u8 {
        self.nvdec_count
    }

    pub const fn nvenc_count(&self) -> u8 {
        self.nvenc_count
    }

    pub const fn ofa_count(&self) -> u8 {
        self.ofa_count
    }

    pub const fn ignored_engines(&self) -> u16 {
        self.ignored_engines
    }

    pub fn get(&self, index: usize) -> Option<&MediaEngineDescriptor> {
        if index < self.count {
            self.engines[index].as_ref()
        } else {
            None
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = &MediaEngineDescriptor> {
        self.engines[..self.count].iter().flatten()
    }

    /// Find a specific `(kind, instance)` engine in the inventory.
    pub fn find_engine(&self, kind: MediaEngineKind, instance: u8) -> Option<&MediaEngineDescriptor> {
        self.iter()
            .find(|desc| desc.kind == kind && desc.instance == instance)
    }

    /// Select the first engine of `kind` that supports `codec`.
    pub fn select_for_codec(
        &self,
        kind: MediaEngineKind,
        codec: VideoCodec,
    ) -> Option<&MediaEngineDescriptor> {
        self.iter()
            .find(|desc| desc.kind == kind && desc.supports_codec(codec))
    }

    /// Returns true if any discovered NVDEC engine can decode `codec`.
    pub fn supports_decode(&self, codec: VideoCodec) -> bool {
        self.select_for_codec(MediaEngineKind::Nvdec, codec).is_some()
    }

    /// Returns true if any discovered NVENC engine can encode `codec`.
    pub fn supports_encode(&self, codec: VideoCodec) -> bool {
        self.select_for_codec(MediaEngineKind::Nvenc, codec).is_some()
    }

    /// Returns true if an Optical Flow Accelerator is present.
    pub fn supports_optical_flow(&self) -> bool {
        self.select_for_codec(MediaEngineKind::Ofa, VideoCodec::OpticalFlow)
            .is_some()
    }
}

/// Validation errors for [`MediaChannelSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaChannelError {
    EngineUnavailable,
    UnsupportedCodec,
    InvalidVaSpace,
    InvalidChannelId,
    InvalidGpfifoEntries,
    InvalidContextProperties,
}

/// Validated RM channel-allocation specification for a GA104 media engine
/// (NVDEC, NVENC, or OFA).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaChannelSpec {
    pub engine: MediaEngineDescriptor,
    pub va_space: u32,
    pub channel_id: u16,
    pub runqueue: u8,
    pub context_alignment: u32,
    pub context_size: u32,
    pub gpfifo_entries: u32,
    pub tsg_handle: Option<u32>,
}

impl MediaChannelSpec {
    /// Build a channel spec for an explicit `(kind, instance)` in `inventory`.
    pub fn new(
        inventory: &MediaEngineInventory,
        kind: MediaEngineKind,
        instance: u8,
        va_space: u32,
        channel_id: u16,
    ) -> Result<Self, MediaChannelError> {
        let Some(&engine) = inventory.find_engine(kind, instance) else {
            return Err(MediaChannelError::EngineUnavailable);
        };
        let spec = Self {
            engine,
            va_space,
            channel_id,
            runqueue: 0,
            context_alignment: 4096,
            context_size: 4096,
            gpfifo_entries: DEFAULT_MEDIA_GPFIFO_ENTRIES,
            tsg_handle: None,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Build a channel spec by selecting an engine in `inventory` that
    /// supports `codec` for the requested `kind`.
    pub fn for_codec(
        inventory: &MediaEngineInventory,
        kind: MediaEngineKind,
        codec: VideoCodec,
        va_space: u32,
        channel_id: u16,
    ) -> Result<Self, MediaChannelError> {
        if !kind.supports_codec(codec) {
            return Err(MediaChannelError::UnsupportedCodec);
        }
        let Some(&engine) = inventory.select_for_codec(kind, codec) else {
            return Err(MediaChannelError::EngineUnavailable);
        };
        let spec = Self {
            engine,
            va_space,
            channel_id,
            runqueue: 0,
            context_alignment: 4096,
            context_size: 4096,
            gpfifo_entries: DEFAULT_MEDIA_GPFIFO_ENTRIES,
            tsg_handle: None,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Apply context alignment and size reported by
    /// `NV0080_CTRL_CMD_FIFO_GET_ENGINE_CONTEXT_PROPERTIES`.
    pub fn with_context_properties(
        mut self,
        props: EngineContextProperties,
    ) -> Result<Self, MediaChannelError> {
        if props.engine_id != self.engine.rm_engine_type
            || props.size == 0
            || props.alignment == 0
            || !props.alignment.is_power_of_two()
        {
            return Err(MediaChannelError::InvalidContextProperties);
        }
        self.context_alignment = props.alignment;
        self.context_size = props.size;
        self.validate()?;
        Ok(self)
    }

    /// Override the GPFIFO ring length (must be a power of two in `32..=4096`).
    pub fn with_gpfifo_entries(mut self, entries: u32) -> Result<Self, MediaChannelError> {
        if !(MIN_MEDIA_GPFIFO_ENTRIES..=MAX_MEDIA_GPFIFO_ENTRIES).contains(&entries)
            || !entries.is_power_of_two()
        {
            return Err(MediaChannelError::InvalidGpfifoEntries);
        }
        self.gpfifo_entries = entries;
        Ok(self)
    }

    /// Bind this media channel to an owning client Time Slice Group handle.
    pub const fn with_tsg(mut self, tsg_handle: u32) -> Self {
        self.tsg_handle = Some(tsg_handle);
        self
    }

    /// Validate all invariants required before issuing GSP-RM allocation RPCs.
    pub fn validate(&self) -> Result<(), MediaChannelError> {
        if self.va_space == 0 {
            return Err(MediaChannelError::InvalidVaSpace);
        }
        if self.channel_id >= 4096 {
            return Err(MediaChannelError::InvalidChannelId);
        }
        if !(MIN_MEDIA_GPFIFO_ENTRIES..=MAX_MEDIA_GPFIFO_ENTRIES).contains(&self.gpfifo_entries)
            || !self.gpfifo_entries.is_power_of_two()
        {
            return Err(MediaChannelError::InvalidGpfifoEntries);
        }
        if self.context_size == 0
            || self.context_alignment == 0
            || !self.context_alignment.is_power_of_two()
        {
            return Err(MediaChannelError::InvalidContextProperties);
        }
        if self.engine.hw_class != self.engine.kind.ga104_class() {
            return Err(MediaChannelError::EngineUnavailable);
        }
        Ok(())
    }

    /// Deterministic RM channel handle (`0xf1f0_0000 | channel_id`).
    pub const fn channel_handle(&self) -> u32 {
        0xf1f0_0000 | (self.channel_id as u32)
    }

    /// Deterministic RM engine object handle scoped to kind, instance, and channel.
    pub const fn object_handle(&self) -> u32 {
        let tag: u32 = match self.engine.kind {
            MediaEngineKind::Nvdec => 0x01,
            MediaEngineKind::Nvenc => 0x02,
            MediaEngineKind::Ofa => 0x03,
        };
        0x5e00_0000
            | (tag << 20)
            | ((self.engine.instance as u32 & 0x0f) << 16)
            | (self.channel_id as u32)
    }

    /// Encode compact RM media-channel parameters (`[engine_type, hw_class,
    /// va_space, channel_id | (runqueue << 16), context_size, context_alignment]`).
    pub fn encode_rm_params(&self) -> Result<[u8; 24], MediaChannelError> {
        self.validate()?;
        let mut out = [0u8; 24];
        wr32(&mut out, 0, self.engine.rm_engine_type);
        wr32(&mut out, 4, self.engine.hw_class);
        wr32(&mut out, 8, self.va_space);
        wr32(
            &mut out,
            12,
            u32::from(self.channel_id) | (u32::from(self.runqueue) << 16),
        );
        wr32(&mut out, 16, self.context_size);
        wr32(&mut out, 20, self.context_alignment);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Typical GA104 (RTX 3070 Laptop) engine list: GR0, COPY0..COPY4,
    /// NVDEC0, NVENC0, OFA, SW, SEC2, HOST.
    const GA104_TYPICAL_ENGINES: &[u32] = &[
        1,  // GR0
        9,  // COPY0
        10, // COPY1
        11, // COPY2
        12, // COPY3
        13, // COPY4
        NV2080_ENGINE_TYPE_NVDEC0,
        NV2080_ENGINE_TYPE_NVENC0,
        NV2080_ENGINE_TYPE_OFA,
        34, // SW
        38, // SEC2
        39, // HOST
    ];

    #[test]
    fn discovers_ga104_nvdec_nvenc_ofa_and_filters_non_media_engines() {
        let inv = MediaEngineInventory::from_rm_engines(GA104_TYPICAL_ENGINES);
        assert_eq!(inv.len(), 3);
        assert_eq!(inv.nvdec_count(), 1);
        assert_eq!(inv.nvenc_count(), 1);
        assert_eq!(inv.ofa_count(), 1);
        assert_eq!(inv.ignored_engines(), 9);

        let nvdec = inv.find_engine(MediaEngineKind::Nvdec, 0).unwrap();
        assert_eq!(nvdec.hw_class, AMPERE_NVDEC_CLASS);
        assert_eq!(nvdec.hw_class, 0xC7B0);
        assert_eq!(nvdec.rm_engine_type, NV2080_ENGINE_TYPE_NVDEC0);

        let nvenc = inv.find_engine(MediaEngineKind::Nvenc, 0).unwrap();
        assert_eq!(nvenc.hw_class, AMPERE_NVENC_CLASS);
        assert_eq!(nvenc.hw_class, 0xC7B7);
        assert_eq!(nvenc.rm_engine_type, NV2080_ENGINE_TYPE_NVENC0);

        let ofa = inv.find_engine(MediaEngineKind::Ofa, 0).unwrap();
        assert_eq!(ofa.hw_class, AMPERE_OFA_CLASS);
        assert_eq!(ofa.hw_class, 0xC6FA);
        assert_eq!(ofa.rm_engine_type, NV2080_ENGINE_TYPE_OFA);
    }

    #[test]
    fn codec_capability_queries_match_ga104_hardware_matrix() {
        let inv = MediaEngineInventory::from_rm_engines(GA104_TYPICAL_ENGINES);

        // NVDEC0 supports AV1 8/10-bit, HEVC Main/Main10, H.264, VP9, MPEG-2.
        for codec in [
            VideoCodec::Av1_8Bit,
            VideoCodec::Av1_10Bit,
            VideoCodec::HevcMain,
            VideoCodec::HevcMain10,
            VideoCodec::H264,
            VideoCodec::Vp9,
            VideoCodec::Mpeg2,
        ] {
            assert!(inv.supports_decode(codec), "NVDEC should support {codec:?}");
        }
        assert!(!inv.supports_decode(VideoCodec::OpticalFlow));

        // NVENC0 supports H.264 and HEVC 8/10-bit only (no AV1/VP9/MPEG-2 encode on Ampere).
        for codec in [
            VideoCodec::H264,
            VideoCodec::HevcMain,
            VideoCodec::HevcMain10,
        ] {
            assert!(inv.supports_encode(codec), "NVENC should support {codec:?}");
        }
        for unsupported in [
            VideoCodec::Av1_8Bit,
            VideoCodec::Av1_10Bit,
            VideoCodec::Vp9,
            VideoCodec::Mpeg2,
            VideoCodec::OpticalFlow,
        ] {
            assert!(
                !inv.supports_encode(unsupported),
                "Ampere NVENC must not claim {unsupported:?}"
            );
        }

        // OFA supports optical flow only.
        assert!(inv.supports_optical_flow());
        assert!(inv
            .select_for_codec(MediaEngineKind::Ofa, VideoCodec::H264)
            .is_none());
    }

    #[test]
    fn filters_unsupported_and_deduplicates_media_engines() {
        let raw = [
            0,      // NULL
            1,      // GR0
            44,     // NVJPG0 (not GA104 video engine)
            999,    // out of range
            NV2080_ENGINE_TYPE_NVDEC0,
            NV2080_ENGINE_TYPE_NVDEC0, // duplicate
            NV2080_ENGINE_TYPE_NVDEC1,
            NV2080_ENGINE_TYPE_NVENC0,
            NV2080_ENGINE_TYPE_NVENC0, // duplicate
        ];
        let inv = MediaEngineInventory::from_rm_engines(&raw);
        assert_eq!(inv.len(), 3);
        assert_eq!(inv.nvdec_count(), 2);
        assert_eq!(inv.nvenc_count(), 1);
        assert_eq!(inv.ofa_count(), 0);
        assert_eq!(inv.ignored_engines(), 4);
        assert!(!inv.supports_optical_flow());
        assert!(inv.find_engine(MediaEngineKind::Nvdec, 1).is_some());
    }

    #[test]
    fn parses_get_engines_v2_wire_payload_and_rejects_malformed_replies() {
        let mut payload = [0u8; 4 + 4 * 4];
        wr32(&mut payload, 0, 4);
        wr32(&mut payload, 4, 1); // GR0
        wr32(&mut payload, 8, NV2080_ENGINE_TYPE_NVDEC0);
        wr32(&mut payload, 12, NV2080_ENGINE_TYPE_NVENC0);
        wr32(&mut payload, 16, NV2080_ENGINE_TYPE_OFA);

        let inv = MediaEngineInventory::parse_get_engines_v2_reply(&payload).unwrap();
        assert_eq!(inv.len(), 3);
        assert_eq!(inv.ignored_engines(), 1);

        // Truncated payload must fail.
        assert!(MediaEngineInventory::parse_get_engines_v2_reply(&payload[..12]).is_err());

        // Oversized engineCount must fail.
        let mut bad = [0u8; 8];
        wr32(&mut bad, 0, (NV2080_ENGINE_TYPE_LAST as u32) + 1);
        assert!(MediaEngineInventory::parse_get_engines_v2_reply(&bad).is_err());
    }

    #[test]
    fn parses_and_validates_fifo_engine_context_properties() {
        let req = EngineContextProperties::encode_request(NV2080_ENGINE_TYPE_NVDEC0);
        assert_eq!(rd32(&req, 0), Some(NV2080_ENGINE_TYPE_NVDEC0));
        assert_eq!(rd32(&req, 4), Some(0));
        assert_eq!(rd32(&req, 8), Some(0));

        let mut reply = [0u8; ENGINE_CONTEXT_PROPERTIES_BYTES];
        wr32(&mut reply, 0, NV2080_ENGINE_TYPE_NVDEC0);
        wr32(&mut reply, 4, 4096);
        wr32(&mut reply, 8, 0x4000);
        let props = EngineContextProperties::parse_reply(&reply).unwrap();
        assert_eq!(props.engine_id, NV2080_ENGINE_TYPE_NVDEC0);
        assert_eq!(props.alignment, 4096);
        assert_eq!(props.size, 0x4000);

        // Non-power-of-two alignment or zero size must fail.
        wr32(&mut reply, 4, 3000);
        assert!(EngineContextProperties::parse_reply(&reply).is_err());
        wr32(&mut reply, 4, 4096);
        wr32(&mut reply, 8, 0);
        assert!(EngineContextProperties::parse_reply(&reply).is_err());
    }

    #[test]
    fn builds_and_validates_media_channel_specs() {
        let inv = MediaEngineInventory::from_rm_engines(GA104_TYPICAL_ENGINES);

        let props = EngineContextProperties {
            engine_id: NV2080_ENGINE_TYPE_NVDEC0,
            alignment: 4096,
            size: 0x8000,
        };
        let spec = MediaChannelSpec::for_codec(
            &inv,
            MediaEngineKind::Nvdec,
            VideoCodec::Av1_10Bit,
            0x90f1_0001,
            42,
        )
        .unwrap()
        .with_context_properties(props)
        .unwrap()
        .with_gpfifo_entries(1024)
        .unwrap()
        .with_tsg(0xa06c_0007);

        assert_eq!(spec.engine.hw_class, AMPERE_NVDEC_CLASS);
        assert_eq!(spec.channel_handle(), 0xf1f0_002a);
        assert_eq!(spec.object_handle(), 0x5e10_002a);
        assert_eq!(spec.tsg_handle, Some(0xa06c_0007));

        let encoded = spec.encode_rm_params().unwrap();
        assert_eq!(rd32(&encoded, 0), Some(NV2080_ENGINE_TYPE_NVDEC0));
        assert_eq!(rd32(&encoded, 4), Some(AMPERE_NVDEC_CLASS));
        assert_eq!(rd32(&encoded, 8), Some(0x90f1_0001));
        assert_eq!(rd32(&encoded, 12), Some(42));
        assert_eq!(rd32(&encoded, 16), Some(0x8000));
        assert_eq!(rd32(&encoded, 20), Some(4096));

        // Unsupported codec for NVENC (AV1 encode) must fail with UnsupportedCodec.
        assert_eq!(
            MediaChannelSpec::for_codec(
                &inv,
                MediaEngineKind::Nvenc,
                VideoCodec::Av1_8Bit,
                0x90f1_0001,
                43,
            ),
            Err(MediaChannelError::UnsupportedCodec)
        );

        // Missing engine instance must fail with EngineUnavailable.
        assert_eq!(
            MediaChannelSpec::new(&inv, MediaEngineKind::Nvdec, 3, 0x90f1_0001, 44),
            Err(MediaChannelError::EngineUnavailable)
        );

        // Zero VA space, out-of-range channel ID, bad GPFIFO size, mismatched context engine.
        assert_eq!(
            MediaChannelSpec::new(&inv, MediaEngineKind::Nvenc, 0, 0, 10),
            Err(MediaChannelError::InvalidVaSpace)
        );
        assert_eq!(
            MediaChannelSpec::new(&inv, MediaEngineKind::Nvenc, 0, 0x90f1_0001, 4096),
            Err(MediaChannelError::InvalidChannelId)
        );
        let base = MediaChannelSpec::new(&inv, MediaEngineKind::Nvenc, 0, 0x90f1_0001, 10).unwrap();
        assert_eq!(
            base.with_gpfifo_entries(100),
            Err(MediaChannelError::InvalidGpfifoEntries)
        );
        assert_eq!(
            base.with_context_properties(props), // NVDEC props on NVENC spec
            Err(MediaChannelError::InvalidContextProperties)
        );
    }
}
