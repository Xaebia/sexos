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

use crate::{rd32, rm, wr32, Error};

/// Ampere GA104 hardware video decode class (`NVC7B0_VIDEO_DECODER`).
pub const NVDEC_CLASS: u32 = rm::AMPERE_NVDEC;
/// Ampere GA104 hardware video encode class (`NVC7B7_VIDEO_ENCODER`).
pub const NVENC_CLASS: u32 = rm::AMPERE_NVENC;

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
        NVDEC_CLASS => {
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
