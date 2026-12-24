// SPDX-License-Identifier: GPL-3.0-only
//! GPU Desktop Compositor Activation on RTX (`sexgpu-nv`).
//!
//! Wires together:
//! - `#1535` (`sex_pdx::display_frames` + `sex_pdx::dma_lend`): `GPU_SLOT` (92),
//!   `SCENE_SLOT` (93), `SCENE_REGION_ID` (`0x4214`), `DEVICE_LARGE` (4),
//!   `OP_OFFER_SHOWN` (8), and `OP_LEND_SELF` (6) frame-offer tracking with
//!   strict generation/epoch validation and bounded fixed-size storage.
//! - `#1748` (`sex_gpu_nv::doorbell::Doorbell`): lock-free `SeqCst` Dekker
//!   ring doorbell for host→GPU frame submission readiness.
//! - `sex-scene-gpu` tile-binned compute compositor ABI: 16×16 tile dispatch
//!   descriptors (`LocalSize 16 16 1`, 360 Hz budget) and panic-free SPIR-V 1.5
//!   bytecode validation (`0x0723_0203`).
//!
//! Pure `#![no_std]`, zero heap allocation, zero `.unwrap()` on untrusted IPCs.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, Ordering};

#[cfg(not(test))]
use sex_gpu_nv::doorbell::{Doorbell, DoorbellStats, NeedKick, SleepState};
#[cfg(test)]
use crate::sex_gpu_nv::doorbell::{Doorbell, DoorbellStats, NeedKick, SleepState};

#[cfg(not(test))]
use sex_pdx::{display_frames, display_ready, dma_lend, PdxMessage};
#[cfg(test)]
use crate::sex_pdx::{display_frames, display_ready, dma_lend, PdxMessage};

/// IPC opcode: frame offer registration/withdrawal, tile dispatch, epoch bump, doorbell ack.
pub const COMPOSITOR_OFFER_OP: u64 = 0x4e56_434f; // "NVCO"
/// IPC opcode: read-only compositor status query.
pub const COMPOSITOR_STATUS_OP: u64 = 0x4e56_4353; // "NVCS"

/// Reply tag for successful `COMPOSITOR_OFFER_OP` replies.
pub const OFFER_REPLY_TAG: u64 = 0x434f_0000_0000_0000;
/// Reply tag for successful `COMPOSITOR_STATUS_OP` replies.
pub const STATUS_REPLY_TAG: u64 = 0x4353_0000_0000_0000;
/// Canonical rejection reply word for malformed or unauthorized IPCs.
pub const REJECTED: u64 = u64::MAX;

/// Sub-operations encoded in `arg0[3:0]` of `COMPOSITOR_OFFER_OP`.
pub const SUB_OP_OFFER_SHOWN: u64 = 1;
pub const SUB_OP_LEND_SELF: u64 = 2;
pub const SUB_OP_SUBMIT_FRAME: u64 = 3;
pub const SUB_OP_ADVANCE_EPOCH: u64 = 4;
pub const SUB_OP_ACK_FRAME: u64 = 5;

/// Status selectors for `COMPOSITOR_STATUS_OP` (`arg0`).
pub const STATUS_SUMMARY: u64 = 0;
pub const STATUS_DOORBELL: u64 = 1;
pub const STATUS_LAST_DISPATCH: u64 = 2;

/// Doorbell ack modes for `SUB_OP_ACK_FRAME` (`arg1`).
pub const ACK_MODE_MARK_SEEN: u64 = 0;
pub const ACK_MODE_SLEEP_IF_IDLE: u64 = 1;
pub const ACK_MODE_WAKE_ACK: u64 = 2;

/// Bounded fixed table capacity for concurrent active frame offers.
pub const MAX_ACTIVE_OFFERS: usize = 32;
/// Maximum byte extent of a single `OP_OFFER_SHOWN` pixel offer (64 MiB).
pub const MAX_OFFER_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum 20-bit generation encoded in the IPC header.
pub const MAX_IPC_GENERATION: u32 = 0x000F_FFFF;

/// Khronos SPIR-V magic number (`0x07230203`), matching `sex_scene_gpu::SPIRV_MAGIC`.
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
/// SPIR-V 1.5 version word (`(1 << 16) | (5 << 8)`), matching `sex_scene_gpu::SPIRV_VERSION_1_5`.
pub const SPIRV_VERSION_1_5: u32 = 0x0001_0500;
/// Compute tile edge length in pixels (`16×16`), matching `sex_scene_gpu::TILE_SIZE`.
pub const TILE_SIZE: u32 = 16;

/// Minimal valid SPIR-V 1.5 probe header (5-word header + `OpCapability Shader`
/// + `OpMemoryModel Logical GLSL450`, little-endian bytes) used to verify the
/// validator at service init.
const PROBE_SPIRV_BYTES: [u8; 40] = [
    0x03, 0x02, 0x23, 0x07, // SPIRV_MAGIC = 0x0723_0203
    0x00, 0x05, 0x01, 0x00, // SPIRV_VERSION_1_5 = 0x0001_0500
    0x00, 0x58, 0x45, 0x53, // generator = "SEX\0"
    0x02, 0x00, 0x00, 0x00, // bound = 2
    0x00, 0x00, 0x00, 0x00, // reserved schema = 0
    0x11, 0x00, 0x02, 0x00, // OpCapability (2 words, opcode 17)
    0x01, 0x00, 0x00, 0x00, // Capability Shader (1)
    0x0e, 0x00, 0x03, 0x00, // OpMemoryModel (3 words, opcode 14)
    0x00, 0x00, 0x00, 0x00, // Logical (0)
    0x01, 0x00, 0x00, 0x00, // GLSL450 (1)
];

/// Origin of a tracked DMA frame offer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum OfferSource {
    /// Display offered a program's shown pixels via `dma_lend::OP_OFFER_SHOWN` (8).
    OfferShown = dma_lend::OP_OFFER_SHOWN as u8,
    /// Large-window GPU driver lent a client's offered range via `dma_lend::OP_LEND_SELF` (6).
    LendSelf = dma_lend::OP_LEND_SELF as u8,
}

/// One active, validated frame offer tracked in the fixed table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameOffer {
    pub client_pd: u32,
    pub source: OfferSource,
    pub view_address: u64,
    pub bytes: u64,
    pub access: u64,
    pub generation: u32,
    pub epoch: u64,
    pub gpu_slot: u64,
    pub scene_slot: u64,
    pub scene_region_id: u32,
}

/// Outcome of a valid offer registration or withdrawal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OfferAction {
    Registered { slot_index: usize, replaced: bool },
    Withdrawn { existed: bool },
}

/// Errors returned when validating untrusted frame offers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OfferError {
    UnauthorizedCaller,
    InvalidClientPd,
    InvalidSlot,
    InvalidAccess,
    UnalignedAddress,
    InvalidLength,
    AddressOverflow,
    StaleGeneration,
    DuplicateOffer,
    TableFull,
}

/// Validated SPIR-V module header summary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpirvHeader {
    pub version: u32,
    pub generator: u32,
    pub bound: u32,
    pub word_count: usize,
    pub instruction_count: usize,
}

/// Errors returned by [`validate_spirv_bytes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpirvValidationError {
    TooShort,
    UnalignedByteLength,
    BadMagic(u32),
    UnsupportedVersion(u32),
    ZeroBound,
    NonZeroReserved(u32),
    MalformedInstruction { word_index: usize },
}

/// Validated 16×16 tile-binned GPU compute dispatch descriptor for one frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileDispatchDesc {
    pub screen_width: u32,
    pub screen_height: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub tile_count: u32,
    pub workgroup_size: [u32; 3],
    pub frame_index: u8,
    pub scene_bytes: u32,
    pub gpu_slot: u64,
    pub scene_slot: u64,
    pub scene_region_id: u32,
    pub generation: u32,
    pub doorbell_seq: u32,
}

/// Errors returned when constructing or submitting a [`TileDispatchDesc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchError {
    InvalidGeometry,
    InvalidFrameIndex,
    InvalidSceneRegion,
    InvalidSceneBytes,
    InvalidGeneration,
    ShaderNotReady,
}

/// Validate a little-endian SPIR-V binary without panicking or allocating.
pub fn validate_spirv_bytes(bytes: &[u8]) -> Result<SpirvHeader, SpirvValidationError> {
    if bytes.len() < 20 {
        return Err(SpirvValidationError::TooShort);
    }
    if bytes.len() % 4 != 0 {
        return Err(SpirvValidationError::UnalignedByteLength);
    }
    let word_count = bytes.len() / 4;
    let read_word = |idx: usize| -> u32 {
        let off = idx * 4;
        u32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ])
    };

    let magic = read_word(0);
    if magic != SPIRV_MAGIC {
        return Err(SpirvValidationError::BadMagic(magic));
    }
    let version = read_word(1);
    let major = (version >> 16) & 0xff;
    let minor = (version >> 8) & 0xff;
    let low = version & 0xff;
    let high = version >> 24;
    if high != 0 || low != 0 || major != 1 || minor > 6 {
        return Err(SpirvValidationError::UnsupportedVersion(version));
    }
    let generator = read_word(2);
    let bound = read_word(3);
    if bound == 0 {
        return Err(SpirvValidationError::ZeroBound);
    }
    let reserved = read_word(4);
    if reserved != 0 {
        return Err(SpirvValidationError::NonZeroReserved(reserved));
    }

    let mut idx = 5usize;
    let mut instruction_count = 0usize;
    while idx < word_count {
        let inst_header = read_word(idx);
        let inst_words = (inst_header >> 16) as usize;
        if inst_words == 0 || idx.checked_add(inst_words).is_none_or(|end| end > word_count) {
            return Err(SpirvValidationError::MalformedInstruction { word_index: idx });
        }
        idx += inst_words;
        instruction_count += 1;
    }

    Ok(SpirvHeader {
        version,
        generator,
        bound,
        word_count,
        instruction_count,
    })
}

impl TileDispatchDesc {
    /// Construct and validate a 16×16 tile-binned dispatch descriptor for `GPU_SLOT`/`SCENE_SLOT`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        screen_width: u32,
        screen_height: u32,
        frame_index: u8,
        scene_bytes: u32,
        gpu_slot: u64,
        scene_slot: u64,
        scene_region_id: u32,
        generation: u32,
        doorbell_seq: u32,
    ) -> Result<Self, DispatchError> {
        if screen_width == 0
            || screen_height == 0
            || u64::from(screen_width) > display_frames::MAX_WIDTH
            || u64::from(screen_height) > display_frames::MAX_HEIGHT
        {
            return Err(DispatchError::InvalidGeometry);
        }
        if frame_index >= 2 {
            return Err(DispatchError::InvalidFrameIndex);
        }
        if gpu_slot != display_frames::GPU_SLOT
            || scene_slot != display_frames::SCENE_SLOT
            || scene_region_id != display_frames::SCENE_REGION_ID
        {
            return Err(DispatchError::InvalidSceneRegion);
        }
        if scene_bytes == 0 || u64::from(scene_bytes) > display_frames::SCENE_BYTES {
            return Err(DispatchError::InvalidSceneBytes);
        }
        if generation == 0 {
            return Err(DispatchError::InvalidGeneration);
        }
        let tiles_x = screen_width.div_ceil(TILE_SIZE);
        let tiles_y = screen_height.div_ceil(TILE_SIZE);
        let tile_count = tiles_x
            .checked_mul(tiles_y)
            .ok_or(DispatchError::InvalidGeometry)?;
        Ok(Self {
            screen_width,
            screen_height,
            tiles_x,
            tiles_y,
            tile_count,
            workgroup_size: [TILE_SIZE, TILE_SIZE, 1],
            frame_index,
            scene_bytes,
            gpu_slot,
            scene_slot,
            scene_region_id,
            generation,
            doorbell_seq,
        })
    }
}

/// Bounded fixed-size table of active frame offers with epoch/generation checks.
pub struct OfferTable {
    entries: [Option<FrameOffer>; MAX_ACTIVE_OFFERS],
    active_count: usize,
    epoch: u64,
}

impl OfferTable {
    pub const fn new(initial_epoch: u64) -> Self {
        Self {
            entries: [None; MAX_ACTIVE_OFFERS],
            active_count: 0,
            epoch: initial_epoch,
        }
    }

    pub const fn active_count(&self) -> usize {
        self.active_count
    }

    #[cfg(test)]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Look up the active offer for `client_pd`, if any.
    #[cfg(test)]
    pub fn get(&self, client_pd: u32) -> Option<&FrameOffer> {
        if client_pd == 0 {
            return None;
        }
        let mut i = 0;
        while i < MAX_ACTIVE_OFFERS {
            if let Some(ref offer) = self.entries[i] {
                if offer.client_pd == client_pd {
                    return Some(offer);
                }
            }
            i += 1;
        }
        None
    }

    /// Validate and register (or withdraw when `bytes == 0`) a frame offer.
    #[allow(clippy::too_many_arguments)]
    pub fn register(
        &mut self,
        caller_pd: u32,
        client_pd: u32,
        source: OfferSource,
        view_address: u64,
        bytes: u64,
        access: u64,
        generation: u32,
        gpu_slot: u64,
        scene_slot: u64,
        scene_region_id: u32,
    ) -> Result<OfferAction, OfferError> {
        if caller_pd != display_ready::DISPLAY_PD_ID {
            return Err(OfferError::UnauthorizedCaller);
        }
        if client_pd == 0 {
            return Err(OfferError::InvalidClientPd);
        }
        if gpu_slot != display_frames::GPU_SLOT
            || scene_slot != display_frames::SCENE_SLOT
            || scene_region_id != display_frames::SCENE_REGION_ID
        {
            return Err(OfferError::InvalidSlot);
        }

        // `bytes == 0` withdraws the standing offer for `client_pd` (matching `OP_OFFER_SHOWN`).
        if bytes == 0 {
            let existed = self.evict_client(client_pd);
            return Ok(OfferAction::Withdrawn { existed });
        }

        // Validate DMA access rights & `DEVICE_LARGE` slot bounds.
        let allowed_mask = dma_lend::DEVICE_READ | dma_lend::DEVICE_WRITE | dma_lend::DEVICE_LARGE;
        if (access & !allowed_mask) != 0 || (access & dma_lend::DEVICE_READ) == 0 {
            return Err(OfferError::InvalidAccess);
        }
        match source {
            OfferSource::OfferShown => {
                // `OP_OFFER_SHOWN` is strictly read-only for the GPU device.
                if (access & dma_lend::DEVICE_WRITE) != 0 {
                    return Err(OfferError::InvalidAccess);
                }
                if bytes > MAX_OFFER_BYTES || bytes % display_frames::PAGE != 0 {
                    return Err(OfferError::InvalidLength);
                }
            }
            OfferSource::LendSelf => {
                // `OP_LEND_SELF` into the large window must carry `DEVICE_LARGE` and stay <= `SELF_STEP`.
                if (access & dma_lend::DEVICE_LARGE) == 0 {
                    return Err(OfferError::InvalidAccess);
                }
                if bytes > dma_lend::SELF_STEP || bytes % display_frames::PAGE != 0 {
                    return Err(OfferError::InvalidLength);
                }
            }
        }

        if view_address == 0 || view_address % display_frames::PAGE != 0 {
            return Err(OfferError::UnalignedAddress);
        }
        if view_address.checked_add(bytes).is_none() {
            return Err(OfferError::AddressOverflow);
        }
        if generation == 0 {
            return Err(OfferError::StaleGeneration);
        }

        let new_offer = FrameOffer {
            client_pd,
            source,
            view_address,
            bytes,
            access,
            generation,
            epoch: self.epoch,
            gpu_slot,
            scene_slot,
            scene_region_id,
        };

        let mut free_slot: Option<usize> = None;
        let mut i = 0;
        while i < MAX_ACTIVE_OFFERS {
            match self.entries[i] {
                Some(existing) if existing.client_pd == client_pd => {
                    if generation == existing.generation {
                        return Err(OfferError::DuplicateOffer);
                    }
                    if generation < existing.generation {
                        return Err(OfferError::StaleGeneration);
                    }
                    self.entries[i] = Some(new_offer);
                    return Ok(OfferAction::Registered {
                        slot_index: i,
                        replaced: true,
                    });
                }
                None if free_slot.is_none() => {
                    free_slot = Some(i);
                }
                _ => {}
            }
            i += 1;
        }

        let Some(slot_index) = free_slot else {
            return Err(OfferError::TableFull);
        };
        self.entries[slot_index] = Some(new_offer);
        self.active_count += 1;
        Ok(OfferAction::Registered {
            slot_index,
            replaced: false,
        })
    }

    /// Evict any standing offer belonging to `client_pd` (e.g., on `OP_APP_EXIT`).
    pub fn evict_client(&mut self, client_pd: u32) -> bool {
        if client_pd == 0 {
            return false;
        }
        let mut i = 0;
        while i < MAX_ACTIVE_OFFERS {
            if let Some(offer) = self.entries[i] {
                if offer.client_pd == client_pd {
                    self.entries[i] = None;
                    self.active_count = self.active_count.saturating_sub(1);
                    return true;
                }
            }
            i += 1;
        }
        false
    }

    /// Advance the compositor epoch and evict every offer from prior epochs.
    pub fn advance_epoch(&mut self, new_epoch: u64) -> Result<usize, OfferError> {
        if new_epoch <= self.epoch {
            return Err(OfferError::StaleGeneration);
        }
        self.epoch = new_epoch;
        let mut evicted = 0usize;
        let mut i = 0;
        while i < MAX_ACTIVE_OFFERS {
            if let Some(offer) = self.entries[i] {
                if offer.epoch < new_epoch {
                    self.entries[i] = None;
                    self.active_count = self.active_count.saturating_sub(1);
                    evicted += 1;
                }
            }
            i += 1;
        }
        Ok(evicted)
    }
}

/// Full GPU desktop compositor activation state hosted in `sexgpu-nv`.
pub struct CompositorState {
    offers: OfferTable,
    doorbell: Doorbell,
    spirv_header: Option<SpirvHeader>,
    last_dispatch: Option<TileDispatchDesc>,
    submitted_frames: u64,
    rejected_ipcs: u64,
}

impl CompositorState {
    /// Construct a fresh compositor state at `initial_epoch` with an initially
    /// sleeping `SeqCst` Dekker doorbell (`awake = 0`).
    pub const fn new(initial_epoch: u64) -> Self {
        Self {
            offers: OfferTable::new(initial_epoch),
            doorbell: Doorbell::new(0),
            spirv_header: None,
            last_dispatch: None,
            submitted_frames: 0,
            rejected_ipcs: 0,
        }
    }

    /// Ensure the built-in SPIR-V 1.5 validation self-check has succeeded.
    pub fn ensure_probe_shader_ready(&mut self) -> bool {
        if self.spirv_header.is_some() {
            return true;
        }
        self.install_spirv_bytes(&PROBE_SPIRV_BYTES)
            .is_ok_and(|header| header.version == SPIRV_VERSION_1_5)
    }

    /// Validate and install a SPIR-V 1.5 compositor compute shader module.
    pub fn install_spirv_bytes(&mut self, bytes: &[u8]) -> Result<SpirvHeader, SpirvValidationError> {
        let header = validate_spirv_bytes(bytes)?;
        self.spirv_header = Some(header);
        Ok(header)
    }

    #[cfg(test)]
    pub const fn offers(&self) -> &OfferTable {
        &self.offers
    }

    pub fn offers_mut(&mut self) -> &mut OfferTable {
        &mut self.offers
    }

    #[cfg(test)]
    pub const fn doorbell(&self) -> &Doorbell {
        &self.doorbell
    }

    #[cfg(test)]
    pub const fn spirv_header(&self) -> Option<SpirvHeader> {
        self.spirv_header
    }

    #[cfg(test)]
    pub const fn last_dispatch(&self) -> Option<TileDispatchDesc> {
        self.last_dispatch
    }

    #[cfg(test)]
    pub const fn submitted_frames(&self) -> u64 {
        self.submitted_frames
    }

    #[cfg(test)]
    pub const fn rejected_ipcs(&self) -> u64 {
        self.rejected_ipcs
    }

    /// Build a validated 16×16 tile dispatch descriptor and publish it through
    /// the `SeqCst` Dekker ring doorbell (`sex_gpu_nv::doorbell::Doorbell`).
    #[allow(clippy::too_many_arguments)]
    pub fn submit_frame(
        &mut self,
        screen_width: u32,
        screen_height: u32,
        frame_index: u8,
        scene_bytes: u32,
        gpu_slot: u64,
        scene_slot: u64,
        scene_region_id: u32,
        generation: u32,
    ) -> Result<(TileDispatchDesc, NeedKick), DispatchError> {
        if !self.ensure_probe_shader_ready() {
            return Err(DispatchError::ShaderNotReady);
        }
        let next_seq = self.doorbell.put().wrapping_add(1);
        let desc = TileDispatchDesc::new(
            screen_width,
            screen_height,
            frame_index,
            scene_bytes,
            gpu_slot,
            scene_slot,
            scene_region_id,
            generation,
            next_seq,
        )?;
        let kick = self.doorbell.submit(next_seq);
        self.last_dispatch = Some(desc);
        self.submitted_frames = self.submitted_frames.saturating_add(1);
        Ok((desc, kick))
    }

    /// Handle an untrusted `COMPOSITOR_OFFER_OP` IPC message without panicking.
    pub fn handle_offer_message(&mut self, msg: PdxMessage) -> u64 {
        if msg.type_id != COMPOSITOR_OFFER_OP {
            self.rejected_ipcs = self.rejected_ipcs.saturating_add(1);
            return REJECTED;
        }
        let sub_op = msg.arg0 & 0xF;
        let flags = (msg.arg0 >> 4) & 0xFF;
        let generation = ((msg.arg0 >> 12) & u64::from(MAX_IPC_GENERATION)) as u32;
        let hi_u32 = (msg.arg0 >> 32) as u32;

        match sub_op {
            SUB_OP_OFFER_SHOWN | SUB_OP_LEND_SELF => {
                let source = if sub_op == SUB_OP_OFFER_SHOWN {
                    OfferSource::OfferShown
                } else {
                    OfferSource::LendSelf
                };
                match self.offers.register(
                    msg.caller_pd,
                    hi_u32,
                    source,
                    msg.arg1,
                    msg.arg2,
                    flags,
                    generation,
                    display_frames::GPU_SLOT,
                    display_frames::SCENE_SLOT,
                    display_frames::SCENE_REGION_ID,
                ) {
                    Ok(OfferAction::Registered { slot_index, replaced }) => {
                        OFFER_REPLY_TAG
                            | (sub_op << 40)
                            | ((replaced as u64) << 32)
                            | ((self.offers.active_count() as u64) << 16)
                            | (slot_index as u64)
                    }
                    Ok(OfferAction::Withdrawn { existed }) => {
                        OFFER_REPLY_TAG
                            | (sub_op << 40)
                            | ((existed as u64) << 32)
                            | ((self.offers.active_count() as u64) << 16)
                    }
                    Err(_) => {
                        self.rejected_ipcs = self.rejected_ipcs.saturating_add(1);
                        REJECTED
                    }
                }
            }
            SUB_OP_SUBMIT_FRAME => {
                if msg.caller_pd != display_ready::DISPLAY_PD_ID {
                    self.rejected_ipcs = self.rejected_ipcs.saturating_add(1);
                    return REJECTED;
                }
                let width = (msg.arg1 & 0xFFFF_FFFF) as u32;
                let height = (msg.arg1 >> 32) as u32;
                let frame_index = flags as u8;
                let gpu_slot = msg.arg2 & 0xFFFF;
                let scene_slot = (msg.arg2 >> 16) & 0xFFFF;
                let scene_region_id = (msg.arg2 >> 32) as u32;
                match self.submit_frame(
                    width,
                    height,
                    frame_index,
                    hi_u32,
                    gpu_slot,
                    scene_slot,
                    scene_region_id,
                    generation,
                ) {
                    Ok((desc, kick)) => {
                        OFFER_REPLY_TAG
                            | (SUB_OP_SUBMIT_FRAME << 40)
                            | ((kick.is_yes() as u64) << 32)
                            | u64::from(desc.doorbell_seq)
                    }
                    Err(_) => {
                        self.rejected_ipcs = self.rejected_ipcs.saturating_add(1);
                        REJECTED
                    }
                }
            }
            SUB_OP_ADVANCE_EPOCH => {
                if msg.caller_pd != display_ready::DISPLAY_PD_ID
                    || flags != 0
                    || generation != 0
                    || hi_u32 != 0
                    || msg.arg2 != 0
                {
                    self.rejected_ipcs = self.rejected_ipcs.saturating_add(1);
                    return REJECTED;
                }
                match self.offers.advance_epoch(msg.arg1) {
                    Ok(evicted) => {
                        OFFER_REPLY_TAG | (SUB_OP_ADVANCE_EPOCH << 40) | (evicted as u64)
                    }
                    Err(_) => {
                        self.rejected_ipcs = self.rejected_ipcs.saturating_add(1);
                        REJECTED
                    }
                }
            }
            SUB_OP_ACK_FRAME => {
                if msg.caller_pd != display_ready::DISPLAY_PD_ID
                    || flags != 0
                    || generation != 0
                    || msg.arg2 != 0
                {
                    self.rejected_ipcs = self.rejected_ipcs.saturating_add(1);
                    return REJECTED;
                }
                match msg.arg1 {
                    ACK_MODE_MARK_SEEN => {
                        self.doorbell.mark_seen(hi_u32);
                        OFFER_REPLY_TAG
                            | (SUB_OP_ACK_FRAME << 40)
                            | u64::from(self.doorbell.pending())
                    }
                    ACK_MODE_SLEEP_IF_IDLE => {
                        let (stay_awake, put) = match self.doorbell.sleep_if_idle() {
                            SleepState::Sleep => (0u64, 0u32),
                            SleepState::StayAwake { put } => (1u64, put),
                        };
                        OFFER_REPLY_TAG
                            | (SUB_OP_ACK_FRAME << 40)
                            | (stay_awake << 32)
                            | u64::from(put)
                    }
                    ACK_MODE_WAKE_ACK => {
                        let put = self.doorbell.wake_ack();
                        OFFER_REPLY_TAG | (SUB_OP_ACK_FRAME << 40) | u64::from(put)
                    }
                    _ => {
                        self.rejected_ipcs = self.rejected_ipcs.saturating_add(1);
                        REJECTED
                    }
                }
            }
            _ => {
                self.rejected_ipcs = self.rejected_ipcs.saturating_add(1);
                REJECTED
            }
        }
    }

    /// Handle an untrusted `COMPOSITOR_STATUS_OP` read-only status query.
    pub fn handle_status_message(&mut self, msg: PdxMessage) -> u64 {
        if msg.type_id != COMPOSITOR_STATUS_OP || msg.arg1 != 0 || msg.arg2 != 0 {
            self.rejected_ipcs = self.rejected_ipcs.saturating_add(1);
            return REJECTED;
        }
        let ready = self.ensure_probe_shader_ready();
        match msg.arg0 {
            STATUS_SUMMARY => {
                let offers = (self.offers.active_count() as u64) & 0xFF;
                let frames = self.submitted_frames & 0xFFFF;
                let rejected = self.rejected_ipcs & 0xFFFF;
                STATUS_REPLY_TAG
                    | ((ready as u64) << 47)
                    | (offers << 32)
                    | (frames << 16)
                    | rejected
            }
            STATUS_DOORBELL => {
                let stats: DoorbellStats = self.doorbell.stats();
                let awake = self.doorbell.is_awake() as u64;
                let pending = u64::from(self.doorbell.pending()) & 0x7FFF;
                let kicks = stats.kicks_sent & 0xFFFF;
                let skipped = stats.kicks_skipped & 0xFFFF;
                STATUS_REPLY_TAG
                    | (awake << 47)
                    | (pending << 32)
                    | (kicks << 16)
                    | skipped
            }
            STATUS_LAST_DISPATCH => {
                let Some(desc) = self.last_dispatch else {
                    return STATUS_REPLY_TAG;
                };
                let tiles_x = u64::from(desc.tiles_x) & 0xFFFF;
                let tiles_y = u64::from(desc.tiles_y) & 0xFFFF;
                let frame_bit = u64::from(desc.frame_index & 1) << 15;
                let gen_lo = u64::from(desc.generation) & 0x7FFF;
                STATUS_REPLY_TAG | (tiles_x << 32) | (tiles_y << 16) | frame_bit | gen_lo
            }
            _ => {
                self.rejected_ipcs = self.rejected_ipcs.saturating_add(1);
                REJECTED
            }
        }
    }
}

/// Minimal `#![no_std]` spin-locked cell for the single-PD compositor state.
struct GlobalCompositor {
    locked: AtomicBool,
    state: UnsafeCell<CompositorState>,
}

// SAFETY: Access to `state` is serialized by the `locked` acquire/release flag.
unsafe impl Sync for GlobalCompositor {}

impl GlobalCompositor {
    const fn new() -> Self {
        Self {
            locked: AtomicBool::new(false),
            state: UnsafeCell::new(CompositorState::new(1)),
        }
    }

    fn with_state<R>(&self, f: impl FnOnce(&mut CompositorState) -> R) -> R {
        while self
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        // SAFETY: `locked == true` grants exclusive access until released below.
        let result = unsafe { f(&mut *self.state.get()) };
        self.locked.store(false, Ordering::Release);
        result
    }
}

static COMPOSITOR: GlobalCompositor = GlobalCompositor::new();

/// Route an incoming `COMPOSITOR_OFFER_OP` IPC message to the GPU compositor.
pub fn handle_offer(message: PdxMessage) -> u64 {
    COMPOSITOR.with_state(|state| state.handle_offer_message(message))
}

/// Answer a read-only `COMPOSITOR_STATUS_OP` status query.
pub fn status(message: PdxMessage) -> u64 {
    COMPOSITOR.with_state(|state| state.handle_status_message(message))
}

/// Evict any standing frame offer for an exited program (`OP_APP_EXIT`).
pub fn on_client_exit(client_pd: u32) {
    COMPOSITOR.with_state(|state| {
        let _ = state.offers_mut().evict_client(client_pd);
    });
}
