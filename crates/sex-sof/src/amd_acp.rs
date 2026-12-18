// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! AMD ACP 6.3 / 7.0 SOF DSP firmware & IPC3 mailbox definitions (`1022:15e2`),
//! studied against Linux `sound/soc/sof/amd/acp.c` and `sound/soc/sof/amd/acp.h`.
//!
//! Assumptions / guesses (Rule 9):
//! - ACP 7.0 (Strix Point / Strix Halo, PCI rev `0x70`/`0x71`) shares the ACP 6.3
//!   SW-to-DSP / DSP-to-SW scratch register window layout when running SOF firmware
//!   (`sof-acp-7_0.ri` / `sof-acp-6_3.ri`).
//! - Hardware boards using SoundWire RT721 directly (like ASUS TUF A14 with `PIN_CONFIG`
//!   SoundWire mode) use `sex-acp` + `sex-rt721` without loading SOF; boards with I2S/DMIC
//!   SOF topology use these IPC3 scratch mailbox descriptors.

use crate::ipc3;

/// Maximum SOF IPC3 message size (`SOF_IPC_MSG_MAX_SIZE` in bytes).
pub const MAX_IPC_MSG: usize = 384;

/// AMD ACP PCI vendor & device ID.
pub const PCI_VENDOR_AMD: u16 = 0x1022;
pub const PCI_DEVICE_ACP: u16 = 0x15e2;

/// Pure probe result for an AMD ACP controller (`1022:15e2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcpProbe {
    pub vendor: u16,
    pub device: u16,
    pub revision: u8,
    pub sof_fw: Option<&'static str>,
}

/// Probes a PCI device `(vendor, device, revision)` for AMD ACP SOF support.
/// Returns `None` cleanly without touching hardware on Intel/non-AMD devices (Rule 1).
pub fn probe(vendor: u16, device: u16, revision: u8) -> Option<AcpProbe> {
    if vendor != PCI_VENDOR_AMD || device != PCI_DEVICE_ACP {
        return None;
    }
    Some(AcpProbe {
        vendor,
        device,
        revision,
        sof_fw: firmware_name(revision),
    })
}

/// Expected SOF firmware image names by ACP PCI revision.
pub fn firmware_name(revision: u8) -> Option<&'static str> {
    match revision {
        0x63 => Some("sof-acp-6_3.ri"),
        0x70 | 0x71 => Some("sof-acp-7_0.ri"),
        _ => None,
    }
}

/// ACP DSP scratch / doorbell register offsets (`acp.h`, relative to ACP BAR0).
pub mod reg {
    /// `ACP_SCRATCH_REG_0` base in BAR0.
    pub const SCRATCH_BASE: u32 = 0x10000;
    /// Host -> DSP IPC message register (`ACP_SW_TO_DSP_MSG` / scratch slot).
    pub const SW_TO_DSP_MSG: u32 = 0x10000;
    /// DSP -> Host IPC message register (`ACP_DSP_TO_SW_MSG`).
    pub const DSP_TO_SW_MSG: u32 = 0x10004;
    /// Host -> DSP ACK / doorbell (`ACP_SW_TO_DSP_ACK`).
    pub const SW_TO_DSP_ACK: u32 = 0x10008;
    /// DSP -> Host ACK (`ACP_DSP_TO_SW_ACK`).
    pub const DSP_TO_SW_ACK: u32 = 0x1000C;
    /// Host-to-DSP IPC3 outbox SRAM offset (relative to ACP SRAM / BAR0 window).
    pub const HOST_BOX_OFFSET: u32 = 0x12000;
    /// DSP-to-Host IPC3 inbox SRAM offset.
    pub const DSP_BOX_OFFSET: u32 = 0x12400;
    /// `ACP_DSP2HOST_INTR_STATUS` / `ACP_HOST2DSP_INTR_STAT` (guess from acp63/acp70).
    pub const DSP2HOST_INTR_STAT: u32 = 0x1814;
    pub const HOST2DSP_INTR_TRIG: u32 = 0x1818;
    pub const IPC_MSG_BIT: u32 = 1 << 31;
    pub const IPC_ACK_BIT: u32 = 1 << 30;
}

/// Validates an AMD ACP SOF IPC3 command header against the ACP SRAM mailbox size.
pub fn validate_ipc3_msg(msg: &[u8]) -> Result<u32, ipc3::Error> {
    if msg.len() < 8 {
        return Err(ipc3::Error::Truncated { need: 8, have: msg.len() });
    }
    let size = u32::from_le_bytes([msg[0], msg[1], msg[2], msg[3]]);
    if size < 8 || size as usize > MAX_IPC_MSG || size as usize > msg.len() {
        return Err(ipc3::Error::BadSize(size));
    }
    Ok(size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identifies_acp_sof_firmware_and_validates_ipc3_msgs() {
        assert_eq!(firmware_name(0x63), Some("sof-acp-6_3.ri"));
        assert_eq!(firmware_name(0x70), Some("sof-acp-7_0.ri"));
        assert_eq!(firmware_name(0x71), Some("sof-acp-7_0.ri"));
        assert_eq!(firmware_name(0x50), None);

        // Rule 1: Intel x17 / Alder Lake / Tiger Lake audio PCI IDs return None cleanly.
        assert_eq!(probe(0x8086, 0x51c8, 0x01), None);
        assert_eq!(probe(0x8086, 0x43c8, 0x11), None);
        assert_eq!(probe(0x8086, 0xa0c8, 0x20), None);
        let a14 = probe(0x1022, 0x15e2, 0x70).expect("AMD ACP 7.0");
        assert_eq!(a14.sof_fw, Some("sof-acp-7_0.ri"));

        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&16u32.to_le_bytes());
        assert_eq!(validate_ipc3_msg(&hdr), Ok(16));
        assert_eq!(validate_ipc3_msg(&hdr[..4]), Err(ipc3::Error::Truncated { need: 8, have: 4 }));
        hdr[0..4].copy_from_slice(&512u32.to_le_bytes());
        assert_eq!(validate_ipc3_msg(&hdr), Err(ipc3::Error::BadSize(512)));
    }
}
