// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Ampere GA104 NVDEC (`0xC7B0`) & NVENC (`0xC7B7`) engine descriptor,
//! `NV_BSP_ALLOCATION_PARAMETERS` wire codec, channel object allocation
//! framing, and bitstream buffer alignment guards.
//!
//! Wire layouts match NVIDIA `open-gpu-kernel-modules` R535:
//! - `src/common/sdk/nvidia/inc/class/clb0b0.h` (`NV_BSP_ALLOCATION_PARAMETERS`)
//! - `src/common/sdk/nvidia/inc/class/clc7b0.h` (`NVC7B0_VIDEO_DECODER` = `0xC7B0`)
//! - `src/common/sdk/nvidia/inc/class/clc7b7.h` (`NVC7B7_VIDEO_ENCODER` = `0xC7B7`)
//! - `src/nvidia/inc/kernel/gpu/gpu_engine_type.h` (`RM_ENGINE_TYPE_NVDEC0..7`, `NVENC0..3`)

use crate::{rd32, rm, vas_map, wr32, Error};
use sex_satin::push::{self, Push};

/// Turing TU10x hardware video decode class (`NVC4B0_VIDEO_DECODER`).
pub const TURING_NVDEC_CLASS: u32 = 0xc4b0;
/// Ampere GA104 hardware video decode class (`NVC7B0_VIDEO_DECODER`).
pub const NVDEC_CLASS: u32 = rm::AMPERE_NVDEC;
/// Ampere GA104 hardware video encode class (`NVC7B7_VIDEO_ENCODER`).
pub const NVENC_CLASS: u32 = rm::AMPERE_NVENC;

/// Supported NVIDIA hardware video decoder class generations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvdecClass {
    /// Turing (`0xC4B0`, `NVC4B0_VIDEO_DECODER`).
    TuringC4B0,
    /// Ampere GA104 (`0xC7B0`, `NVC7B0_VIDEO_DECODER` on RTX 3070/3080 x17).
    AmpereC7B0,
}

impl NvdecClass {
    pub const fn raw(self) -> u32 {
        match self {
            Self::TuringC4B0 => TURING_NVDEC_CLASS,
            Self::AmpereC7B0 => NVDEC_CLASS,
        }
    }

    pub const fn from_raw(class: u32) -> Option<Self> {
        match class {
            TURING_NVDEC_CLASS => Some(Self::TuringC4B0),
            NVDEC_CLASS => Some(Self::AmpereC7B0),
            _ => None,
        }
    }
}

/// R535 `RM_ENGINE_TYPE_NVDEC0` (`RM_ENGINE_TYPE_BSP`).
pub const RM_ENGINE_TYPE_NVDEC0: u32 = 0x1d;
/// R535 `RM_ENGINE_TYPE_NVDEC_SIZE` (`NVDEC0..=NVDEC7`, `0x1d..=0x24`).
pub const RM_ENGINE_TYPE_NVDEC_COUNT: u32 = 8;

/// R535 `RM_ENGINE_TYPE_NVENC0`.
pub const RM_ENGINE_TYPE_NVENC0: u32 = 0x25;
/// R535 `RM_ENGINE_TYPE_NVENC_SIZE` (`NVENC0..=NVENC3`, `0x25..=0x28`).
pub const RM_ENGINE_TYPE_NVENC_COUNT: u32 = 4;

/// Size in bytes of `NV_BSP_ALLOCATION_PARAMETERS` (`clb0b0.h` / `clc7b0.h`).
///
/// ```c
/// typedef struct {
///     NvU32 size;                      // offset 0: 12
///     NvU32 prohibitMultipleInstances; // offset 4: 0 or 1
///     NvU32 engineInstance;            // offset 8: 0..7
/// } NV_BSP_ALLOCATION_PARAMETERS;
/// ```
pub const BSP_ALLOC_PARAMS_BYTES: usize = 12;

/// Total bytes of a GSP-RM `rpc_gsp_rm_alloc_v03_00` frame carrying
/// `NV_BSP_ALLOCATION_PARAMETERS` (`32 + 12 = 44`).
pub const ALLOC_FRAME_BYTES: usize = rm::ALLOC_HDR + BSP_ALLOC_PARAMS_BYTES;

/// GA104 NVDEC hardware DMA alignment for bitstream input buffers (256 bytes).
pub const BITSTREAM_ALIGN: u64 = 256;
/// Upper bound on a single NVDEC bitstream buffer size (256 MiB).
pub const BITSTREAM_MAX_BYTES: u64 = 256 * 1024 * 1024;
/// GA104 R535 user virtual address ceiling (256 GiB, matching `gr_vm`).
pub const BITSTREAM_MAX_VA: u64 = 1 << 38;

const BAR0_END: u32 = 0x100_0000;

/// GA104 video engine descriptor (NVDEC `0xC7B0` or NVENC `0xC7B7`) derived
/// from the R535 FIFO device table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvdecEngineDescriptor {
    /// Hardware engine instance index (`0..8` for NVDEC, `0..4` for NVENC).
    pub engine_instance: u32,
    /// R535 `RM_ENGINE_TYPE_*` value (`0x1d..=0x24` for NVDEC, `0x25..=0x28` for NVENC).
    pub rm_engine_type: u32,
    /// Hardware class ID (`NVDEC_CLASS` = `0xC7B0` or `NVENC_CLASS` = `0xC7B7`).
    pub class: u32,
    /// FIFO runlist ID advertised for this engine.
    pub runlist: u32,
    /// BAR0 PRI base of the engine's runlist register block.
    pub runlist_base: u32,
}

impl NvdecEngineDescriptor {
    /// Construct a validated GA104 NVDEC (`0xC7B0`) engine descriptor.
    pub fn ga104_nvdec(engine_instance: u32, runlist: u32, runlist_base: u32) -> Result<Self, Error> {
        if engine_instance >= RM_ENGINE_TYPE_NVDEC_COUNT {
            return Err(Error::Gsp("invalid GA104 NVDEC engine instance"));
        }
        validate_runlist_base(runlist_base)?;
        Ok(Self {
            engine_instance,
            rm_engine_type: RM_ENGINE_TYPE_NVDEC0 + engine_instance,
            class: NVDEC_CLASS,
            runlist,
            runlist_base,
        })
    }

    /// Construct a validated GA104 NVENC (`0xC7B7`) engine descriptor.
    pub fn ga104_nvenc(engine_instance: u32, runlist: u32, runlist_base: u32) -> Result<Self, Error> {
        if engine_instance >= RM_ENGINE_TYPE_NVENC_COUNT {
            return Err(Error::Gsp("invalid GA104 NVENC engine instance"));
        }
        validate_runlist_base(runlist_base)?;
        Ok(Self {
            engine_instance,
            rm_engine_type: RM_ENGINE_TYPE_NVENC0 + engine_instance,
            class: NVENC_CLASS,
            runlist,
            runlist_base,
        })
    }

    /// Classify a raw R535 `RM_ENGINE_TYPE_*` value from the FIFO device table
    /// into a GA104 NVDEC or NVENC engine descriptor.
    pub fn from_rm_engine_type(rm_engine_type: u32, runlist: u32, runlist_base: u32) -> Result<Self, Error> {
        if (RM_ENGINE_TYPE_NVDEC0..RM_ENGINE_TYPE_NVDEC0 + RM_ENGINE_TYPE_NVDEC_COUNT)
            .contains(&rm_engine_type)
        {
            Self::ga104_nvdec(rm_engine_type - RM_ENGINE_TYPE_NVDEC0, runlist, runlist_base)
        } else if (RM_ENGINE_TYPE_NVENC0..RM_ENGINE_TYPE_NVENC0 + RM_ENGINE_TYPE_NVENC_COUNT)
            .contains(&rm_engine_type)
        {
            Self::ga104_nvenc(rm_engine_type - RM_ENGINE_TYPE_NVENC0, runlist, runlist_base)
        } else {
            Err(Error::Gsp("RM engine type is not NVDEC or NVENC"))
        }
    }

    /// True if this descriptor targets a hardware video decoder (`0xC7B0`).
    pub fn is_nvdec(&self) -> bool {
        self.class == NVDEC_CLASS
    }

    /// True if this descriptor targets a hardware video encoder (`0xC7B7`).
    pub fn is_nvenc(&self) -> bool {
        self.class == NVENC_CLASS
    }

    /// Build the default `NV_BSP_ALLOCATION_PARAMETERS` for this engine instance.
    pub fn alloc_params(&self, prohibit_multiple_instances: bool) -> Result<BspAllocParams, Error> {
        BspAllocParams::new(self.engine_instance, prohibit_multiple_instances)
    }
}

fn validate_runlist_base(base: u32) -> Result<(), Error> {
    if base == 0 || base & 3 != 0 || base > BAR0_END - 0x18 {
        return Err(Error::Gsp("invalid GA104 video runlist base"));
    }
    Ok(())
}

/// Wire representation of NVIDIA R535 `NV_BSP_ALLOCATION_PARAMETERS`
/// (`clb0b0.h` / `clc7b0.h`), also shared by `NV_MSENC_ALLOCATION_PARAMETERS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BspAllocParams {
    /// Struct size in bytes (always `12`).
    pub size: u32,
    /// When true, RM rejects allocating a second instance on the same channel.
    pub prohibit_multiple_instances: bool,
    /// Target hardware engine instance (`0..8` for NVDEC, `0..4` for NVENC).
    pub engine_instance: u32,
}

impl BspAllocParams {
    /// Construct validated `NV_BSP_ALLOCATION_PARAMETERS`.
    pub fn new(engine_instance: u32, prohibit_multiple_instances: bool) -> Result<Self, Error> {
        if engine_instance >= RM_ENGINE_TYPE_NVDEC_COUNT {
            return Err(Error::Gsp("invalid NVDEC/BSP engine instance"));
        }
        Ok(Self {
            size: BSP_ALLOC_PARAMS_BYTES as u32,
            prohibit_multiple_instances,
            engine_instance,
        })
    }

    /// Default parameters targeting GA104 primary NVDEC0 (`engineInstance = 0`).
    pub const fn for_nvdec0() -> Self {
        Self {
            size: BSP_ALLOC_PARAMS_BYTES as u32,
            prohibit_multiple_instances: false,
            engine_instance: 0,
        }
    }

    /// Encode into the exact 12-byte little-endian R535 wire payload.
    pub fn encode(&self) -> Result<[u8; BSP_ALLOC_PARAMS_BYTES], Error> {
        if self.size != BSP_ALLOC_PARAMS_BYTES as u32
            || self.engine_instance >= RM_ENGINE_TYPE_NVDEC_COUNT
        {
            return Err(Error::Gsp("invalid NV_BSP_ALLOCATION_PARAMETERS"));
        }
        let mut out = [0u8; BSP_ALLOC_PARAMS_BYTES];
        wr32(&mut out, 0, self.size);
        wr32(&mut out, 4, u32::from(self.prohibit_multiple_instances));
        wr32(&mut out, 8, self.engine_instance);
        Ok(out)
    }

    /// Decode and validate a 12-byte little-endian R535 wire payload.
    pub fn decode(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() != BSP_ALLOC_PARAMS_BYTES {
            return Err(Error::Gsp("invalid NV_BSP_ALLOCATION_PARAMETERS length"));
        }
        let size = rd32(bytes, 0).ok_or(Error::Gsp("short NV_BSP_ALLOCATION_PARAMETERS"))?;
        let prohibit = rd32(bytes, 4).ok_or(Error::Gsp("short NV_BSP_ALLOCATION_PARAMETERS"))?;
        let instance = rd32(bytes, 8).ok_or(Error::Gsp("short NV_BSP_ALLOCATION_PARAMETERS"))?;
        if size != BSP_ALLOC_PARAMS_BYTES as u32 || prohibit > 1 || instance >= RM_ENGINE_TYPE_NVDEC_COUNT {
            return Err(Error::Gsp("invalid NV_BSP_ALLOCATION_PARAMETERS field"));
        }
        Ok(Self {
            size,
            prohibit_multiple_instances: prohibit != 0,
            engine_instance: instance,
        })
    }
}

/// Proof that GSP-RM correlated and acknowledged an NVDEC/NVENC channel object
/// allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvdecObjectReceipt {
    pub client: u32,
    pub channel: u32,
    pub object: u32,
    pub class: u32,
    pub engine_instance: u32,
}

/// Encode a GSP-RM `FN_GSP_RM_ALLOC` (`rpc_gsp_rm_alloc_v03_00`) frame to
/// allocate an NVDEC (`0xC7B0`) or NVENC (`0xC7B7`) object on `channel`.
pub fn encode_alloc_frame(
    client: u32,
    channel: u32,
    object: u32,
    class: u32,
    params: &BspAllocParams,
) -> Result<[u8; ALLOC_FRAME_BYTES], Error> {
    if client == 0 || channel == 0 || object == 0 || object == client || object == channel {
        return Err(Error::Gsp("invalid NVDEC channel object handle"));
    }
    match class {
        NVDEC_CLASS | TURING_NVDEC_CLASS => {
            if params.engine_instance >= RM_ENGINE_TYPE_NVDEC_COUNT {
                return Err(Error::Gsp("invalid NVDEC engine instance"));
            }
        }
        NVENC_CLASS => {
            if params.engine_instance >= RM_ENGINE_TYPE_NVENC_COUNT {
                return Err(Error::Gsp("invalid NVENC engine instance"));
            }
        }
        _ => return Err(Error::Gsp("unsupported video engine class")),
    }
    let encoded_params = params.encode()?;
    let mut frame = [0u8; ALLOC_FRAME_BYTES];
    rm::alloc_request(&mut frame, client, channel, object, class, &encoded_params);
    Ok(frame)
}

/// Correlate and validate a GSP-RM `FN_GSP_RM_ALLOC` reply against the exact
/// `encode_alloc_frame` request.
pub fn verify_alloc_reply(
    request: &[u8; ALLOC_FRAME_BYTES],
    reply: &[u8],
) -> Result<NvdecObjectReceipt, Error> {
    if reply.len() < rm::ALLOC_HDR || reply[..16] != request[..16] {
        return Err(Error::Gsp("uncorrelated NVDEC object allocation reply"));
    }
    let client = rd32(request, 0).unwrap();
    let channel = rd32(request, 4).unwrap();
    let object = rd32(request, 8).unwrap();
    let class = rd32(request, 12).unwrap();
    let params = BspAllocParams::decode(&request[rm::ALLOC_HDR..])?;
    let status = rd32(reply, 16).ok_or(Error::Gsp("missing NVDEC allocation status"))?;
    if status != 0 {
        return Err(Error::Rm { what: class, status });
    }
    let reply_params_len = rd32(reply, 20).ok_or(Error::Gsp("missing NVDEC allocation param length"))?;
    let valid_len = (reply.len() == rm::ALLOC_HDR && (reply_params_len == 0 || reply_params_len == BSP_ALLOC_PARAMS_BYTES as u32))
        || (reply.len() == ALLOC_FRAME_BYTES && reply_params_len == BSP_ALLOC_PARAMS_BYTES as u32);
    if !valid_len {
        return Err(Error::Gsp("unexpected NVDEC allocation reply length"));
    }
    Ok(NvdecObjectReceipt {
        client,
        channel,
        object,
        class,
        engine_instance: params.engine_instance,
    })
}

/// Validated GPU virtual address range for an NVDEC compressed bitstream buffer.
///
/// GA104 NVDEC hardware requires 256-byte alignment on both the base GPU VA and
/// buffer length, within the channel's 38-bit user VA space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitstreamBuffer {
    gpu_va: u64,
    bytes: u64,
}

impl BitstreamBuffer {
    /// Validate and construct a GA104 NVDEC bitstream buffer descriptor.
    pub fn new(gpu_va: u64, bytes: u64) -> Result<Self, Error> {
        if gpu_va == 0
            || gpu_va % BITSTREAM_ALIGN != 0
            || bytes == 0
            || bytes % BITSTREAM_ALIGN != 0
            || bytes > BITSTREAM_MAX_BYTES
        {
            return Err(Error::Gsp("invalid NVDEC bitstream buffer alignment or size"));
        }
        let end = gpu_va
            .checked_add(bytes)
            .ok_or(Error::Gsp("NVDEC bitstream buffer VA overflow"))?;
        if end > BITSTREAM_MAX_VA {
            return Err(Error::Gsp("NVDEC bitstream buffer exceeds GA104 VA ceiling"));
        }
        Ok(Self { gpu_va, bytes })
    }

    pub fn gpu_va(&self) -> u64 { self.gpu_va }
    pub fn bytes(&self) -> u64 { self.bytes }
    pub fn end_va(&self) -> u64 { self.gpu_va + self.bytes }

    /// 256-byte shifted base address (`gpu_va >> 8`) as consumed by GA104 NVDEC
    /// `SET_IN_BUF_BASE_OFFSET` pushbuffer methods. Always fits in `u32` because
    /// `BITSTREAM_MAX_VA == 1 << 38` (`(1 << 38) >> 8 == 1 << 30`).
    pub fn offset_256(&self) -> u32 {
        (self.gpu_va >> 8) as u32
    }
}

// ============================================================================
// NVDEC (0xC4B0 / 0xC7B0) Class Methods, Pushbuffer Builder & VA Lease Binding
// ============================================================================

/// NVDEC `0xC4B0` / `0xC7B0` class method offsets from NVIDIA `open-gpu-kernel-modules`
/// (`src/common/sdk/nvidia/inc/class/clc7b0.h`, shared across `clb0b0.h` / `clc4b0.h` / `clc7b0.h`).
pub mod method {
    /// Bind subchannel to allocated NVDEC class object (`NVC7B0_SET_OBJECT`).
    pub const SET_OBJECT: u32 = 0x0000;
    /// No-op / host sync (`NVC7B0_NO_OPERATION`).
    pub const NO_OPERATION: u32 = 0x0100;
    /// Select codec application ID (`NVC7B0_SET_APPLICATION_ID`).
    pub const SET_APPLICATION_ID: u32 = 0x0200;
    /// Host/engine semaphore release address high 8 bits (`NVC7B0_SEMAPHORE_A`).
    pub const SEMAPHORE_A: u32 = 0x0240;
    /// Host/engine semaphore release address low 32 bits (`NVC7B0_SEMAPHORE_B`).
    pub const SEMAPHORE_B: u32 = 0x0244;
    /// Host/engine semaphore release payload (`NVC7B0_SEMAPHORE_C`).
    pub const SEMAPHORE_C: u32 = 0x0248;
    /// Host/engine semaphore execute flags (`NVC7B0_SEMAPHORE_D`).
    pub const SEMAPHORE_D: u32 = 0x024c;
    /// Trigger NVDEC Falcon decode execution (`NVC7B0_EXECUTE`).
    pub const EXECUTE: u32 = 0x0300;
    /// Decoder control params (`NVC7B0_SET_CONTROL_PARAMS`: codec/error-conceal/gptimer).
    pub const SET_CONTROL_PARAMS: u32 = 0x0400;
    /// 256-byte shifted bitstream buffer VA (`NVC7B0_SET_IN_BUF_BASE_OFFSET`).
    pub const SET_IN_BUF_BASE_OFFSET: u32 = 0x0404;
    /// Target decoded picture slot index in DPB (`NVC7B0_SET_PICTURE_INDEX`).
    pub const SET_PICTURE_INDEX: u32 = 0x0408;
    /// 256-byte shifted slice offsets array VA (`NVC7B0_SET_SLICE_OFFSETS_BUF_OFFSET`).
    pub const SET_SLICE_OFFSETS_BUF_OFFSET: u32 = 0x040c;
    /// 256-byte shifted colocated motion-vector buffer VA (`NVC7B0_SET_COLOC_DATA_OFFSET`).
    pub const SET_COLOC_DATA_OFFSET: u32 = 0x0410;
    /// 256-byte shifted driver picture-setup struct VA (`NVC7B0_SET_DRV_PIC_SETUP_OFFSET`).
    pub const SET_DRV_PIC_SETUP_OFFSET: u32 = 0x0414;
    /// 256-byte shifted loop-filter scratch buffer VA (`NVC7B0_SET_FILTER_BUFFER_OFFSET`).
    pub const SET_FILTER_BUFFER_OFFSET: u32 = 0x041c;
    /// 256-byte shifted histogram buffer VA (`NVC7B0_SET_HISTOGRAM_OFFSET`).
    pub const SET_HISTOGRAM_OFFSET: u32 = 0x0420;
    /// 256-byte shifted NVDEC status feedback buffer VA (`NVC7B0_SET_NVDEC_STATUS_OFFSET`).
    pub const SET_NVDEC_STATUS_OFFSET: u32 = 0x0424;
    /// Base method for DPB luma surface slot `i` (`0..16`, `0x0430 + i * 4`).
    pub const SET_PICTURE_LUMA_OFFSET0: u32 = 0x0430;
    /// Base method for DPB chroma surface slot `i` (`0..16`, `0x0470 + i * 4`).
    pub const SET_PICTURE_CHROMA_OFFSET0: u32 = 0x0470;

    #[inline]
    pub const fn picture_luma_offset(slot: u32) -> u32 {
        SET_PICTURE_LUMA_OFFSET0 + slot * 4
    }

    #[inline]
    pub const fn picture_chroma_offset(slot: u32) -> u32 {
        SET_PICTURE_CHROMA_OFFSET0 + slot * 4
    }
}

/// `NVC7B0_SET_APPLICATION_ID_ID` values from `clc7b0.h`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum NvdecCodecAppId {
    Mpeg12 = 0,
    Vc1 = 1,
    H264 = 2,
    Mpeg4 = 3,
    Vp8 = 5,
    Hevc = 7,
    Vp9 = 9,
    Av1 = 10,
}

/// `NVC7B0_EXECUTE` flags (`clc7b0.h`).
pub const EXECUTE_NOTIFY: u32 = 1 << 0;
pub const EXECUTE_AWAKEN: u32 = 1 << 8;

/// Rule 9 assumption (`clc7b0.h` is not yet vendored in `crates/sex-satin/nvidia-classes/`):
/// Engine-level `NVC7B0_SEMAPHORE_D` (`0x024c`) follows the NVIDIA engine semaphore layout
/// verified in `crates/sex-satin/nvidia-classes/clc7c0.h` (`NVC7C0_SET_REPORT_SEMAPHORE_D`):
/// `OPERATION_RELEASE = 0` (`[1:0] = 0`) and `STRUCTURE_SIZE_ONE_WORD = 1 << 28` (`[28:28] = 1`,
/// matching `sex_satin::push::REPORT_SEMAPHORE_D_ONE_WORD`).
/// Note that host-channel `clc56f.h` uses different encodings (`NVC56F_SEMAPHORED_OPERATION_RELEASE = 2`
/// vs `1 = ACQUIRE`, and `NVC56F_SEM_EXECUTE_OPERATION_RELEASE = 1 | (1 << 20)` in `nvk_queue.rs`);
/// verify `NVC7B0_SEMAPHORE_D` against a physical GA104 (`x17`) trace or vendored `clc7b0.h`
/// before live NVDEC submission.
pub const SEMAPHORE_D_OPERATION_RELEASE: u32 = 0;
pub const SEMAPHORE_D_STRUCTURE_SIZE_ONE_WORD: u32 = sex_satin::push::REPORT_SEMAPHORE_D_ONE_WORD;
pub const SEMAPHORE_D_RELEASE_32BIT: u32 =
    SEMAPHORE_D_OPERATION_RELEASE | SEMAPHORE_D_STRUCTURE_SIZE_ONE_WORD;

/// Maximum DPB surface slots addressable by `SET_PICTURE_LUMA/CHROMA_OFFSET(0..15)`.
pub const MAX_DPB_SLOTS: usize = 16;

/// Subchannel used for NVDEC class methods on a dedicated video decode channel (`0..7`).
pub const SUBC_NVDEC: u32 = 0;

/// Validated GPU VA descriptor for an NVDEC NV12 / P010 picture surface pair (Luma + Chroma).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvdecSurfaceSlot {
    pub slot: u8,
    pub luma_va: u64,
    pub chroma_va: u64,
}

impl NvdecSurfaceSlot {
    pub fn new(slot: u8, luma_va: u64, chroma_va: u64) -> Result<Self, Error> {
        if usize::from(slot) >= MAX_DPB_SLOTS
            || luma_va == 0
            || chroma_va == 0
            || luma_va % BITSTREAM_ALIGN != 0
            || chroma_va % BITSTREAM_ALIGN != 0
            || luma_va >= BITSTREAM_MAX_VA
            || chroma_va >= BITSTREAM_MAX_VA
            || luma_va == chroma_va
        {
            return Err(Error::Gsp("invalid NVDEC picture surface slot"));
        }
        Ok(Self {
            slot,
            luma_va,
            chroma_va,
        })
    }

    pub const fn luma_offset_256(&self) -> u32 {
        (self.luma_va >> 8) as u32
    }

    pub const fn chroma_offset_256(&self) -> u32 {
        (self.chroma_va >> 8) as u32
    }
}

/// Frame-decode submission parameters for [`NvdecPushbufferBuilder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvdecFrameDecodeParams {
    pub class: NvdecClass,
    pub subchannel: u32,
    pub codec: NvdecCodecAppId,
    pub bitstream: BitstreamBuffer,
    pub drv_pic_setup_va: u64,
    pub slice_offsets_va: Option<u64>,
    pub coloc_data_va: Option<u64>,
    pub filter_buffer_va: Option<u64>,
    pub status_va: Option<u64>,
    pub target_picture_index: u8,
    pub output_surface: NvdecSurfaceSlot,
    pub fence: Option<(u64, u32)>,
    pub error_conceal: bool,
    pub awaken: bool,
}

impl NvdecFrameDecodeParams {
    fn validate(&self) -> Result<(), Error> {
        let align_ok = |va: u64| va != 0 && va % BITSTREAM_ALIGN == 0 && va < BITSTREAM_MAX_VA;
        if self.subchannel >= 8
            || usize::from(self.target_picture_index) >= MAX_DPB_SLOTS
            || !align_ok(self.drv_pic_setup_va)
        {
            return Err(Error::Gsp("invalid NVDEC frame decode parameters"));
        }
        for opt in [
            self.slice_offsets_va,
            self.coloc_data_va,
            self.filter_buffer_va,
            self.status_va,
        ]
        .into_iter()
        .flatten()
        {
            if !align_ok(opt) {
                return Err(Error::Gsp("invalid NVDEC auxiliary buffer alignment/VA"));
            }
        }
        if let Some((f_va, payload)) = self.fence {
            if f_va == 0 || f_va % 4 != 0 || f_va >= BITSTREAM_MAX_VA || payload == 0 {
                return Err(Error::Gsp("invalid NVDEC semaphore fence"));
            }
        }
        Ok(())
    }
}

/// Built NVDEC pushbuffer packet + GPFIFO entry ready for channel submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvdecPushPacket {
    pub words_len: usize,
    pub gpfifo_entry: u64,
    pub push_va: u64,
}

/// Zero-allocation NVDEC (`0xC4B0` / `0xC7B0`) class-method pushbuffer builder.
pub struct NvdecPushbufferBuilder;

impl NvdecPushbufferBuilder {
    /// Maximum dwords emitted for a single frame decode pushbuffer.
    pub const MAX_WORDS: usize = 48;

    /// Build a complete NVDEC frame-decode pushbuffer into `out` at `push_va`, returning
    /// the word count and validated `C56F` GPFIFO entry.
    pub fn build(
        params: &NvdecFrameDecodeParams,
        dpb_refs: &[NvdecSurfaceSlot],
        push_va: u64,
        out: &mut [u32],
    ) -> Result<NvdecPushPacket, Error> {
        params.validate()?;
        if push_va == 0 || push_va % 4 != 0 || push_va >= BITSTREAM_MAX_VA {
            return Err(Error::Gsp("invalid NVDEC pushbuffer VA"));
        }
        if dpb_refs.len() > MAX_DPB_SLOTS {
            return Err(Error::Gsp("too many NVDEC DPB reference slots"));
        }
        let subc = params.subchannel;
        let mut p = Push::new(out);
        let map_err = |_| Error::Gsp("NVDEC pushbuffer capacity exceeded");

        // 1. Bind NVDEC class object (0xC4B0 or 0xC7B0) on subchannel.
        p.inc(subc, method::SET_OBJECT, &[params.class.raw()])
            .map_err(map_err)?;
        // 2. Select codec application ID and control flags.
        p.inc(subc, method::SET_APPLICATION_ID, &[params.codec as u32])
            .map_err(map_err)?;
        let ctrl = (params.codec as u32 & 0xf)
            | (u32::from(params.error_conceal) << 5)
            | (1 << 8); // ENABLE_EXT_PIC_PARAM
        p.inc(subc, method::SET_CONTROL_PARAMS, &[ctrl])
            .map_err(map_err)?;

        // 3. Bind bitstream input buffer, target DPB index, and driver pic setup struct.
        p.inc(
            subc,
            method::SET_IN_BUF_BASE_OFFSET,
            &[params.bitstream.offset_256()],
        )
        .map_err(map_err)?;
        p.inc(
            subc,
            method::SET_PICTURE_INDEX,
            &[u32::from(params.target_picture_index)],
        )
        .map_err(map_err)?;
        p.inc(
            subc,
            method::SET_DRV_PIC_SETUP_OFFSET,
            &[(params.drv_pic_setup_va >> 8) as u32],
        )
        .map_err(map_err)?;

        if let Some(va) = params.slice_offsets_va {
            p.inc(subc, method::SET_SLICE_OFFSETS_BUF_OFFSET, &[(va >> 8) as u32])
                .map_err(map_err)?;
        }
        if let Some(va) = params.coloc_data_va {
            p.inc(subc, method::SET_COLOC_DATA_OFFSET, &[(va >> 8) as u32])
                .map_err(map_err)?;
        }
        if let Some(va) = params.filter_buffer_va {
            p.inc(subc, method::SET_FILTER_BUFFER_OFFSET, &[(va >> 8) as u32])
                .map_err(map_err)?;
        }
        if let Some(va) = params.status_va {
            p.inc(subc, method::SET_NVDEC_STATUS_OFFSET, &[(va >> 8) as u32])
                .map_err(map_err)?;
        }

        // 4. Bind output NV12/P010 surface and DPB reference surfaces.
        p.inc(
            subc,
            method::picture_luma_offset(u32::from(params.output_surface.slot)),
            &[params.output_surface.luma_offset_256()],
        )
        .map_err(map_err)?;
        p.inc(
            subc,
            method::picture_chroma_offset(u32::from(params.output_surface.slot)),
            &[params.output_surface.chroma_offset_256()],
        )
        .map_err(map_err)?;

        for slot in dpb_refs {
            p.inc(
                subc,
                method::picture_luma_offset(u32::from(slot.slot)),
                &[slot.luma_offset_256()],
            )
            .map_err(map_err)?;
            p.inc(
                subc,
                method::picture_chroma_offset(u32::from(slot.slot)),
                &[slot.chroma_offset_256()],
            )
            .map_err(map_err)?;
        }

        // 5. Kick NVDEC Falcon execution.
        let exec_flags = EXECUTE_NOTIFY | if params.awaken { EXECUTE_AWAKEN } else { 0 };
        p.inc(subc, method::EXECUTE, &[exec_flags])
            .map_err(map_err)?;

        // 6. Optional class-level semaphore fence release.
        if let Some((f_va, payload)) = params.fence {
            p.inc(
                subc,
                method::SEMAPHORE_A,
                &[
                    ((f_va >> 32) & 0xff) as u32,
                    f_va as u32,
                    payload,
                    SEMAPHORE_D_RELEASE_32BIT,
                ],
            )
            .map_err(map_err)?;
        }

        let words_len = p.len();
        let gpfifo_entry = push::try_gp_entry(push_va, words_len as u32)
            .ok_or(Error::Gsp("NVDEC GPFIFO entry not representable"))?;
        Ok(NvdecPushPacket {
            words_len,
            gpfifo_entry,
            push_va,
        })
    }
}

/// Specification for binding an NVDEC decode working set into an isolated caller VA lease
/// within `vas_map::VA_USABLE_START..VA_USABLE_END` without touching R535's reserved PD1
/// slot or Mesa NVK's own mappings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvdecLeaseSpec {
    pub caller_pd: u32,
    pub bitstream_object: u64,
    pub bitstream_va: u64,
    pub bitstream_bytes: u64,
    pub pic_setup_object: u64,
    pub pic_setup_va: u64,
    pub pic_setup_bytes: u64,
    pub surface_object: u64,
    pub surface_va: u64,
    pub surface_bytes: u64,
}

/// Active VA lease binding held by an NVDEC session in [`vas_map::PinTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvdecVaLease {
    pub caller_pd: u32,
    pub bitstream_va: u64,
    pub bitstream_bytes: u64,
    pub pic_setup_va: u64,
    pub pic_setup_bytes: u64,
    pub surface_va: u64,
    pub surface_bytes: u64,
}

impl NvdecVaLease {
    /// Atomically validate ownership, non-overlap, and `VA_USABLE` bounds, then bind all
    /// three NVDEC buffers into `pins` (rolling back on error so zero mappings leak).
    pub fn bind(pins: &mut vas_map::PinTable, spec: &NvdecLeaseSpec) -> Result<Self, Error> {
        if spec.caller_pd == 0 {
            return Err(Error::Gsp("NVDEC VA lease requires non-zero caller PD"));
        }
        let entries = [
            (spec.bitstream_object, spec.bitstream_va, spec.bitstream_bytes),
            (spec.pic_setup_object, spec.pic_setup_va, spec.pic_setup_bytes),
            (spec.surface_object, spec.surface_va, spec.surface_bytes),
        ];
        // Enforce caller ownership, usable VA bounds (never R535 reserved slot),
        // non-overlap between the three ranges, and non-overlap with active NVK mappings.
        for (i, &(obj, va, bytes)) in entries.iter().enumerate() {
            if va < vas_map::VA_USABLE_START || va.checked_add(bytes).is_none_or(|e| e > vas_map::VA_USABLE_END) {
                return Err(Error::Gsp("NVDEC VA lease outside VA_USABLE range"));
            }
            if !vas_map::valid_va_range(va, bytes) {
                return Err(Error::Gsp("NVDEC VA lease not page-aligned"));
            }
            let pin = pins.get(obj).ok_or(Error::Gsp("NVDEC VA object not pinned"))?;
            if pin.caller != spec.caller_pd || pin.pages * vas_map::PAGE < bytes {
                return Err(Error::Gsp("NVDEC VA object caller or size mismatch"));
            }
            for (other_va, other_bytes) in entries.iter().skip(i + 1).map(|x| (x.1, x.2)) {
                if va < other_va + other_bytes && other_va < va + bytes {
                    return Err(Error::Gsp("NVDEC VA lease ranges overlap each other"));
                }
            }
            let pages = bytes / vas_map::PAGE;
            for p in 0..pages {
                if pins.is_mapped(va + p * vas_map::PAGE) {
                    return Err(Error::Gsp("NVDEC VA lease collides with active NVK mapping"));
                }
            }
        }

        let mut bound = 0usize;
        for &(obj, va, bytes) in &entries {
            if pins.record_bind(va, bytes, obj).is_err() {
                for (r_va, r_bytes) in entries[..bound].iter().map(|&(_, a, b)| (a, b)) {
                    let _ = pins.record_unbind(r_va, r_bytes);
                }
                return Err(Error::Gsp("NVDEC VA lease bind failed"));
            }
            bound += 1;
        }
        Ok(Self {
            caller_pd: spec.caller_pd,
            bitstream_va: spec.bitstream_va,
            bitstream_bytes: spec.bitstream_bytes,
            pic_setup_va: spec.pic_setup_va,
            pic_setup_bytes: spec.pic_setup_bytes,
            surface_va: spec.surface_va,
            surface_bytes: spec.surface_bytes,
        })
    }

    /// Unbind all NVDEC VA mappings held by this lease from `pins`.
    pub fn unbind(self, pins: &mut vas_map::PinTable) -> Result<(), Error> {
        pins.record_unbind(self.bitstream_va, self.bitstream_bytes)
            .map_err(|_| Error::Gsp("NVDEC VA lease unbind bitstream failed"))?;
        pins.record_unbind(self.pic_setup_va, self.pic_setup_bytes)
            .map_err(|_| Error::Gsp("NVDEC VA lease unbind pic_setup failed"))?;
        pins.record_unbind(self.surface_va, self.surface_bytes)
            .map_err(|_| Error::Gsp("NVDEC VA lease unbind surface failed"))?;
        Ok(())
    }
}

/// Honest NVIDIA NVDEC hardware decode capability probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvdecHwProbe {
    Available {
        class: NvdecClass,
        engine_instance: u32,
        supports_h264: bool,
        supports_hevc: bool,
        supports_vp9: bool,
        supports_av1: bool,
    },
    Unavailable(&'static str),
}

impl NvdecHwProbe {
    /// Probe NVDEC availability from the live R535 device class list and optional engine
    /// descriptor. Never fakes availability when GSP-RM did not advertise `0xC7B0`/`0xC4B0`.
    pub fn probe(
        classes: &rm::DeviceClasses,
        descriptor: Option<NvdecEngineDescriptor>,
    ) -> Self {
        Self::probe_class_list(classes.entries(), descriptor)
    }

    /// Probe NVDEC availability from a raw slice of R535 class IDs.
    pub fn probe_class_list(
        entries: &[u32],
        descriptor: Option<NvdecEngineDescriptor>,
    ) -> Self {
        let class = if entries.contains(&NVDEC_CLASS) {
            Some(NvdecClass::AmpereC7B0)
        } else if entries.contains(&TURING_NVDEC_CLASS) {
            Some(NvdecClass::TuringC4B0)
        } else {
            None
        };
        let Some(class) = class else {
            return Self::Unavailable("rm_classes_missing_nvdec");
        };
        let engine_instance = descriptor
            .filter(|d| d.is_nvdec())
            .map_or(0, |d| d.engine_instance);
        Self::Available {
            class,
            engine_instance,
            supports_h264: true,
            supports_hevc: true,
            supports_vp9: true,
            // Ampere GA10x (0xC7B0) added hardware AV1 8/10-bit decode; Turing (0xC4B0) lacks AV1.
            supports_av1: matches!(class, NvdecClass::AmpereC7B0),
        }
    }

    pub const fn is_available(&self) -> bool {
        matches!(self, Self::Available { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_descriptor_classifies_ga104_nvdec_and_nvenc_routes() {
        let dec0 = NvdecEngineDescriptor::from_rm_engine_type(0x1d, 4, 0x905000).unwrap();
        assert_eq!(dec0, NvdecEngineDescriptor {
            engine_instance: 0,
            rm_engine_type: RM_ENGINE_TYPE_NVDEC0,
            class: NVDEC_CLASS,
            runlist: 4,
            runlist_base: 0x905000,
        });
        assert!(dec0.is_nvdec());
        assert!(!dec0.is_nvenc());

        let dec7 = NvdecEngineDescriptor::from_rm_engine_type(0x24, 5, 0x905400).unwrap();
        assert_eq!(dec7.engine_instance, 7);
        assert_eq!(dec7.class, NVDEC_CLASS);

        let enc0 = NvdecEngineDescriptor::from_rm_engine_type(0x25, 6, 0x905800).unwrap();
        assert_eq!(enc0.engine_instance, 0);
        assert_eq!(enc0.class, NVENC_CLASS);
        assert!(enc0.is_nvenc());
        assert!(!enc0.is_nvdec());

        let enc3 = NvdecEngineDescriptor::from_rm_engine_type(0x28, 7, 0x905c00).unwrap();
        assert_eq!(enc3.engine_instance, 3);
        assert_eq!(enc3.class, NVENC_CLASS);

        // GR0 (1), CE0 (9), and out-of-range video engine types are rejected.
        for bad_type in [0, 1, 9, 0x1c, 0x29, 0xff] {
            assert!(NvdecEngineDescriptor::from_rm_engine_type(bad_type, 0, 0x905000).is_err());
        }
        // Invalid BAR0 runlist bases are rejected.
        for bad_base in [0, 0x905001, BAR0_END] {
            assert!(NvdecEngineDescriptor::ga104_nvdec(0, 4, bad_base).is_err());
            assert!(NvdecEngineDescriptor::ga104_nvenc(0, 6, bad_base).is_err());
        }
    }

    #[test]
    fn bsp_alloc_params_wire_layout_matches_r535() {
        let params = BspAllocParams::new(2, true).unwrap();
        let wire = params.encode().unwrap();
        assert_eq!(wire.len(), 12);
        assert_eq!(wire, [
            12, 0, 0, 0, // offset 0: size = sizeof(NV_BSP_ALLOCATION_PARAMETERS) = 12
            1, 0, 0, 0,  // offset 4: prohibitMultipleInstances = 1
            2, 0, 0, 0,  // offset 8: engineInstance = 2
        ]);
        assert_eq!(BspAllocParams::decode(&wire).unwrap(), params);

        let default0 = BspAllocParams::for_nvdec0();
        assert_eq!(default0.encode().unwrap(), [12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(BspAllocParams::decode(&[12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap(), default0);

        // Reject wrong length, wrong size field, invalid boolean flag, and out-of-range instance.
        assert!(BspAllocParams::decode(&[0u8; 8]).is_err());
        assert!(BspAllocParams::decode(&[8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).is_err());
        assert!(BspAllocParams::decode(&[12, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]).is_err());
        assert!(BspAllocParams::decode(&[12, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0]).is_err());
        assert!(BspAllocParams::new(8, false).is_err());
    }

    #[test]
    fn alloc_frame_encodes_and_correlates_nvdec_and_nvenc_replies() {
        let client = 0xc1d0_0010;
        let channel = 0xf1f0_0001;
        let object = 0xbeff_c7b0;
        let params = BspAllocParams::for_nvdec0();
        let frame = encode_alloc_frame(client, channel, object, NVDEC_CLASS, &params).unwrap();

        assert_eq!(rd32(&frame, 0), Some(client));
        assert_eq!(rd32(&frame, 4), Some(channel));
        assert_eq!(rd32(&frame, 8), Some(object));
        assert_eq!(rd32(&frame, 12), Some(NVDEC_CLASS));
        assert_eq!(rd32(&frame, 20), Some(BSP_ALLOC_PARAMS_BYTES as u32));
        assert_eq!(BspAllocParams::decode(&frame[rm::ALLOC_HDR..]).unwrap(), params);

        // Full-frame reply with status 0 succeeds.
        let receipt = verify_alloc_reply(&frame, &frame).unwrap();
        assert_eq!(receipt, NvdecObjectReceipt {
            client,
            channel,
            object,
            class: NVDEC_CLASS,
            engine_instance: 0,
        });

        // Header-only reply with status 0 also succeeds.
        let receipt_hdr = verify_alloc_reply(&frame, &frame[..rm::ALLOC_HDR]).unwrap();
        assert_eq!(receipt_hdr, receipt);

        // Non-zero RM status is surfaced as Error::Rm { what: 0xC7B0, status }.
        let mut failed = frame;
        wr32(&mut failed, 16, 0x1f);
        assert_eq!(
            verify_alloc_reply(&frame, &failed),
            Err(Error::Rm { what: NVDEC_CLASS, status: 0x1f }),
        );

        // Corrupted handle or truncated reply is rejected.
        let mut wrong_obj = frame;
        wr32(&mut wrong_obj, 8, object ^ 1);
        assert!(verify_alloc_reply(&frame, &wrong_obj).is_err());
        assert!(verify_alloc_reply(&frame, &frame[..rm::ALLOC_HDR - 1]).is_err());

        // NVENC rejects engine_instance >= 4 and unsupported classes are rejected.
        let enc_bad = BspAllocParams::new(4, false).unwrap();
        assert!(encode_alloc_frame(client, channel, 0xbeff_c7b7, NVENC_CLASS, &enc_bad).is_err());
        assert!(encode_alloc_frame(client, channel, 0xbeff_00c0, 0xc7c0, &params).is_err());
        assert!(encode_alloc_frame(0, channel, object, NVDEC_CLASS, &params).is_err());
        assert!(encode_alloc_frame(client, channel, channel, NVDEC_CLASS, &params).is_err());
    }

    #[test]
    fn bitstream_buffer_enforces_256b_alignment_and_va_bounds() {
        let buf = BitstreamBuffer::new(0x1_2000_0100, 0x0010_0000).unwrap();
        assert_eq!(buf.gpu_va(), 0x1_2000_0100);
        assert_eq!(buf.bytes(), 0x0010_0000);
        assert_eq!(buf.end_va(), 0x1_2010_0100);
        assert_eq!(buf.offset_256(), (0x1_2000_0100u64 >> 8) as u32);

        // Exact ceiling edge succeeds.
        let at_top = BitstreamBuffer::new(BITSTREAM_MAX_VA - BITSTREAM_ALIGN, BITSTREAM_ALIGN).unwrap();
        assert_eq!(at_top.end_va(), BITSTREAM_MAX_VA);

        // Zero VA, unaligned VA, zero size, unaligned size, >256 MiB, overflow, and >VA ceiling fail.
        for (va, size) in [
            (0, BITSTREAM_ALIGN),
            (0x1001, BITSTREAM_ALIGN),
            (0x1000, 0),
            (0x1000, 128),
            (0x1000, BITSTREAM_MAX_BYTES + BITSTREAM_ALIGN),
            (u64::MAX - 0xff, BITSTREAM_ALIGN),
            (BITSTREAM_MAX_VA - BITSTREAM_ALIGN, 2 * BITSTREAM_ALIGN),
            (BITSTREAM_MAX_VA, BITSTREAM_ALIGN),
        ] {
            assert!(BitstreamBuffer::new(va, size).is_err(), "expected err for va={va:#x}, size={size:#x}");
        }
    }
}
