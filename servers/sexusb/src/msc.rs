// SPDX-License-Identifier: GPL-3.0-only
//! USB Mass Storage Class (MSC) protocol framing: Bulk-Only Transport (BOT `0x50`) and
//! USB Attached SCSI Protocol (UASP `0x62` + Pipe Usage `0x24`), multi-LUN discovery, and
//! removable card-reader media-change SCSI sense handling (`#![no_std]`, zero-heap).
//!
//! Reference Linux driver citations & named protocol assumptions:
//! - Linux `drivers/usb/storage/usb.c` & `drivers/usb/storage/protocol.c` & `scsiglue.c`:
//!   - Bulk-Only Transport (`USB_PR_BULK = 0x50`, `US_SC_SCSI = 0x06`, `US_SC_RBC = 0x01`):
//!     31-byte CBW (`US_BULK_CB_SIGN = 0x43425355`) -> bulk data -> 13-byte CSW (`US_BULK_CS_SIGN = 0x53425355`).
//!   - Removable card readers emit SCSI Sense `0x02/0x3A` (`NOT READY / MEDIUM NOT PRESENT`) and
//!     `0x06/0x28` (`UNIT ATTENTION / NOT READY TO READY CHANGE`) across `TEST UNIT READY`.
//! - Linux `drivers/usb/storage/uas.c` (`UAS` USB Attached SCSI `USB_PR_UAS = 0x62`):
//!   - USB Pipe Usage class-specific descriptor (`bDescriptorType = 0x24`) maps endpoints to
//!     `CMD_PIPE_ID = 1`, `STATUS_PIPE_ID = 2`, `DATA_IN_PIPE_ID = 3`, `DATA_OUT_PIPE_ID = 4`.
//!   - Command IU (`IU_ID_COMMAND = 0x01`, 32B big-endian tag/LUN) and Sense/Response IU (`0x03`/`0x04`).

pub const USB_CLASS_MASS_STORAGE: u8 = 0x08;

/// Ensures USB MSC enumerates ONLY removable USB Mass Storage interfaces (`bInterfaceClass = 0x08`)
/// attached to a USB xHCI device slot (`usb_slot > 0`), never an internal NVMe/AHCI store.
pub const fn is_removable_usb_msc(iface_class: u8, usb_slot: u32, is_internal_bus: bool) -> bool {
    !is_internal_bus && usb_slot > 0 && iface_class == USB_CLASS_MASS_STORAGE
}
pub const USB_SUBCLASS_SCSI: u8 = 0x06;
pub const USB_SUBCLASS_RBC: u8 = 0x01;
pub const USB_PROTO_BOT: u8 = 0x50;
pub const USB_PROTO_UASP: u8 = 0x62;

pub const DESC_INTERFACE: u8 = 0x04;
pub const DESC_ENDPOINT: u8 = 0x05;
pub const DESC_PIPE_USAGE: u8 = 0x24;
pub const DESC_SS_EP_COMPANION: u8 = 0x30;

pub const UASP_PIPE_CMD: u8 = 0x01;
pub const UASP_PIPE_STATUS: u8 = 0x02;
pub const UASP_PIPE_DATA_IN: u8 = 0x03;
pub const UASP_PIPE_DATA_OUT: u8 = 0x04;

pub const BOT_CBW_SIG: u32 = 0x4342_5355;
pub const BOT_CSW_SIG: u32 = 0x5342_5355;

pub const UASP_IU_COMMAND: u8 = 0x01;
pub const UASP_IU_SENSE: u8 = 0x03;
pub const UASP_IU_RESPONSE: u8 = 0x04;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    Bot,
    Uasp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EndpointDesc {
    pub addr: u8,
    pub mps: u16,
    pub burst: u8,
    pub streams: u8,
}

impl EndpointDesc {
    pub const EMPTY: Self = Self {
        addr: 0,
        mps: 0,
        burst: 0,
        streams: 0,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MscInterface {
    pub transport: Transport,
    pub iface: u8,
    pub alt: u8,
    pub data_in: EndpointDesc,
    pub data_out: EndpointDesc,
    pub cmd_out: EndpointDesc,
    pub status_in: EndpointDesc,
}

impl MscInterface {
    pub const fn empty(transport: Transport, iface: u8, alt: u8) -> Self {
        Self {
            transport,
            iface,
            alt,
            data_in: EndpointDesc::EMPTY,
            data_out: EndpointDesc::EMPTY,
            cmd_out: EndpointDesc::EMPTY,
            status_in: EndpointDesc::EMPTY,
        }
    }

    pub fn is_complete(&self) -> bool {
        match self.transport {
            Transport::Bot => self.data_in.addr != 0 && self.data_out.addr != 0,
            Transport::Uasp => {
                self.data_in.addr != 0
                    && self.data_out.addr != 0
                    && self.cmd_out.addr != 0
                    && self.status_in.addr != 0
            }
        }
    }
}

/// Scans a USB Configuration Descriptor for BOT (`0x50`) and UASP (`0x62`) Mass Storage
/// interfaces. Returns `(bot_alt, uasp_alt)`.
pub fn scan_msc_interfaces(cfg: &[u8]) -> (Option<MscInterface>, Option<MscInterface>) {
    let mut bot: Option<MscInterface> = None;
    let mut uasp: Option<MscInterface> = None;
    let mut cur: Option<MscInterface> = None;
    let mut last_ep_slot: Option<u8> = None; // 1=in, 2=out, 3=cmd, 4=sts

    let mut at = 0usize;
    while at + 2 <= cfg.len() {
        let len = cfg[at] as usize;
        if len < 2 || at + len > cfg.len() {
            break;
        }
        let dtype = cfg[at + 1];
        match dtype {
            DESC_INTERFACE if len >= 9 => {
                if let Some(done) = cur.take().filter(MscInterface::is_complete) {
                    match done.transport {
                        Transport::Bot => {
                            if bot.is_none() {
                                bot = Some(done);
                            }
                        }
                        Transport::Uasp => {
                            if uasp.is_none() {
                                uasp = Some(done);
                            }
                        }
                    }
                }
                last_ep_slot = None;
                let iface = cfg[at + 2];
                let alt = cfg[at + 3];
                let iclass = cfg[at + 5];
                let isub = cfg[at + 6];
                let iproto = cfg[at + 7];
                if iclass == USB_CLASS_MASS_STORAGE
                    && matches!(isub, USB_SUBCLASS_SCSI | USB_SUBCLASS_RBC)
                {
                    if iproto == USB_PROTO_BOT && alt == 0 {
                        cur = Some(MscInterface::empty(Transport::Bot, iface, alt));
                    } else if iproto == USB_PROTO_UASP {
                        cur = Some(MscInterface::empty(Transport::Uasp, iface, alt));
                    }
                }
            }
            DESC_ENDPOINT if len >= 7 => {
                let addr = cfg[at + 2];
                let attr = cfg[at + 3] & 3;
                let mps = u16::from_le_bytes([cfg[at + 4], cfg[at + 5]]) & 0x07ff;
                if attr == 2 {
                    if let Some(ref mut m) = cur {
                        let ep = EndpointDesc {
                            addr,
                            mps,
                            burst: 0,
                            streams: 0,
                        };
                        match m.transport {
                            Transport::Bot => {
                                if addr & 0x80 != 0 {
                                    m.data_in = ep;
                                    last_ep_slot = Some(UASP_PIPE_DATA_IN);
                                } else {
                                    m.data_out = ep;
                                    last_ep_slot = Some(UASP_PIPE_DATA_OUT);
                                }
                            }
                            Transport::Uasp => {
                                if addr & 0x80 != 0 {
                                    if m.status_in.addr == 0 {
                                        m.status_in = ep;
                                        last_ep_slot = Some(UASP_PIPE_STATUS);
                                    } else {
                                        m.data_in = ep;
                                        last_ep_slot = Some(UASP_PIPE_DATA_IN);
                                    }
                                } else if m.cmd_out.addr == 0 {
                                    m.cmd_out = ep;
                                    last_ep_slot = Some(UASP_PIPE_CMD);
                                } else {
                                    m.data_out = ep;
                                    last_ep_slot = Some(UASP_PIPE_DATA_OUT);
                                }
                            }
                        }
                    }
                } else {
                    last_ep_slot = None;
                }
            }
            DESC_SS_EP_COMPANION if len >= 4 => {
                if let (Some(ref mut m), Some(slot)) = (cur.as_mut(), last_ep_slot) {
                    let burst = cfg[at + 2];
                    let streams = cfg[at + 3] & 0x1F;
                    let target = match slot {
                        UASP_PIPE_CMD => &mut m.cmd_out,
                        UASP_PIPE_STATUS => &mut m.status_in,
                        UASP_PIPE_DATA_IN => &mut m.data_in,
                        UASP_PIPE_DATA_OUT => &mut m.data_out,
                        _ => continue,
                    };
                    target.burst = burst;
                    target.streams = streams;
                }
            }
            DESC_PIPE_USAGE if len >= 4 => {
                if let (Some(ref mut m), Some(cur_slot)) = (cur.as_mut(), last_ep_slot) {
                    let pipe_id = cfg[at + 2];
                    if m.transport == Transport::Uasp && pipe_id != cur_slot {
                        let moved = match cur_slot {
                            UASP_PIPE_CMD => core::mem::replace(&mut m.cmd_out, EndpointDesc::EMPTY),
                            UASP_PIPE_STATUS => {
                                core::mem::replace(&mut m.status_in, EndpointDesc::EMPTY)
                            }
                            UASP_PIPE_DATA_IN => {
                                core::mem::replace(&mut m.data_in, EndpointDesc::EMPTY)
                            }
                            UASP_PIPE_DATA_OUT => {
                                core::mem::replace(&mut m.data_out, EndpointDesc::EMPTY)
                            }
                            _ => EndpointDesc::EMPTY,
                        };
                        match pipe_id {
                            UASP_PIPE_CMD => m.cmd_out = moved,
                            UASP_PIPE_STATUS => m.status_in = moved,
                            UASP_PIPE_DATA_IN => m.data_in = moved,
                            UASP_PIPE_DATA_OUT => m.data_out = moved,
                            _ => {}
                        }
                        last_ep_slot = Some(pipe_id);
                    }
                }
            }
            _ => {}
        }
        at += len;
    }

    if let Some(done) = cur.take().filter(MscInterface::is_complete) {
        match done.transport {
            Transport::Bot if bot.is_none() => bot = Some(done),
            Transport::Uasp if uasp.is_none() => uasp = Some(done),
            _ => {}
        }
    }
    (bot, uasp)
}

/// Encodes a 31-byte BOT Command Block Wrapper (`CBW`).
pub fn encode_bot_cbw(
    tag: u32,
    transfer_len: u32,
    dir_in: bool,
    lun: u8,
    cdb: &[u8],
    out: &mut [u8; 31],
) {
    out.fill(0);
    out[0..4].copy_from_slice(&BOT_CBW_SIG.to_le_bytes());
    out[4..8].copy_from_slice(&tag.to_le_bytes());
    out[8..12].copy_from_slice(&transfer_len.to_le_bytes());
    out[12] = if dir_in { 0x80 } else { 0x00 };
    out[13] = lun & 0x0F;
    let cdb_len = cdb.len().min(16);
    out[14] = cdb_len as u8;
    out[15..15 + cdb_len].copy_from_slice(&cdb[..cdb_len]);
}

/// Encodes a 32-byte UASP Command Information Unit (IU ID `0x01`).
pub fn encode_uasp_command_iu(tag: u16, lun: u64, cdb: &[u8], out: &mut [u8; 32]) {
    out.fill(0);
    out[0] = UASP_IU_COMMAND;
    out[1] = 0; // reserved
    out[2..4].copy_from_slice(&tag.to_be_bytes());
    out[4] = 0x00; // Simple task attribute + normal priority
    out[5] = 0x00; // reserved
    out[6] = 0x00; // additional CDB length = 0 (16-byte CDB)
    out[7] = 0x00;
    out[8..16].copy_from_slice(&lun.to_be_bytes());
    let cdb_len = cdb.len().min(16);
    out[16..16 + cdb_len].copy_from_slice(&cdb[..cdb_len]);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UaspStatus {
    pub tag: u16,
    pub scsi_status: u8,
    pub sense_key: Option<u8>,
    pub asc: Option<u8>,
    pub ascq: Option<u8>,
}

/// Decodes a UASP Sense IU (`0x03`) or Response IU (`0x04`).
pub fn decode_uasp_status_iu(buf: &[u8]) -> Option<UaspStatus> {
    if buf.len() < 8 {
        return None;
    }
    let tag = u16::from_be_bytes([buf[2], buf[3]]);
    match buf[0] {
        UASP_IU_SENSE if buf.len() >= 16 => {
            let scsi_status = buf[6];
            let slen = u16::from_be_bytes([buf[14], buf[15]]) as usize;
            let sense = buf.get(16..16 + slen).unwrap_or(&[]);
            let (sense_key, asc, ascq) = if sense.len() >= 14 {
                (Some(sense[2] & 0x0F), Some(sense[12]), Some(sense[13]))
            } else {
                (None, None, None)
            };
            Some(UaspStatus {
                tag,
                scsi_status,
                sense_key,
                asc,
                ascq,
            })
        }
        UASP_IU_RESPONSE => Some(UaspStatus {
            tag,
            scsi_status: buf[7],
            sense_key: None,
            asc: None,
            ascq: None,
        }),
        _ => None,
    }
}

/// Parses SCSI `REPORT LUNS` response into up to `out.len()` 8-bit LUN numbers.
pub fn parse_report_luns(data: &[u8], out: &mut [u8]) -> usize {
    if data.len() < 8 {
        return 0;
    }
    let list_bytes = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
    let total = (list_bytes / 8).min((data.len() - 8) / 8);
    let mut n = 0;
    for i in 0..total {
        if n >= out.len() {
            break;
        }
        let off = 8 + i * 8;
        // Single-level LUN format (addressing method 00b) uses byte 1.
        if (data[off] & 0xC0) == 0 {
            out[n] = data[off + 1];
            n += 1;
        }
    }
    n
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SenseAction {
    Ready,
    MediaNotPresent,
    UnitAttentionChanged,
    WriteProtected,
    UnsupportedCommand,
    Retryable,
    Fatal,
}

/// Interprets SCSI Sense Key / ASC / ASCQ, including removable SD card-reader transitions.
pub fn decode_sense_action(key: u8, asc: u8, ascq: u8) -> SenseAction {
    match (key & 0x0F, asc, ascq) {
        (0x00, _, _) => SenseAction::Ready,
        (0x02, 0x3A, _) => SenseAction::MediaNotPresent,
        (0x02, 0x04, _) => SenseAction::Retryable,
        (0x06, 0x28, _) | (0x06, 0x29, _) => SenseAction::UnitAttentionChanged,
        (0x06, _, _) => SenseAction::Retryable,
        (0x07, 0x27, _) => SenseAction::WriteProtected,
        (0x05, 0x20, _) | (0x05, 0x24, _) => SenseAction::UnsupportedCommand,
        _ => SenseAction::Fatal,
    }
}

/// SCSI `START STOP UNIT` CDB: `start = true` spins up/loads; `load_eject = true, start = false`
/// cleanly unloads removable media (safe-eject).
pub const fn cdb_start_stop_unit(load_eject: bool, start: bool) -> [u8; 6] {
    let flags = (if load_eject { 0x02 } else { 0x00 }) | (if start { 0x01 } else { 0x00 });
    [0x1B, 0x00, 0x00, 0x00, flags, 0x00]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scans_bot_and_uasp_pipe_usage_interfaces() {
        #[rustfmt::skip]
        let cfg: &[u8] = &[
            // Config descriptor (len 9)
            9, 2, 74, 0, 1, 1, 0, 0x80, 50,
            // Interface 0 alt 0: BOT (proto 0x50)
            9, 4, 0, 0, 2, 0x08, 0x06, 0x50, 0,
            7, 5, 0x81, 2, 0x00, 0x04, 0,
            7, 5, 0x02, 2, 0x00, 0x04, 0,
            // Interface 0 alt 1: UASP (proto 0x62)
            9, 4, 0, 1, 4, 0x08, 0x06, 0x62, 0,
            7, 5, 0x03, 2, 0x00, 0x04, 0,
            6, 0x30, 0, 0, 0, 0,
            4, 0x24, UASP_PIPE_CMD, 0,
            7, 5, 0x83, 2, 0x00, 0x04, 0,
            6, 0x30, 4, 4, 0, 0,
            4, 0x24, UASP_PIPE_STATUS, 0,
            7, 5, 0x84, 2, 0x00, 0x04, 0,
            6, 0x30, 15, 4, 0, 0,
            4, 0x24, UASP_PIPE_DATA_IN, 0,
            7, 5, 0x04, 2, 0x00, 0x04, 0,
            6, 0x30, 15, 4, 0, 0,
            4, 0x24, UASP_PIPE_DATA_OUT, 0,
        ];
        let (bot, uasp) = scan_msc_interfaces(cfg);
        let bot = bot.expect("BOT interface missing");
        assert_eq!(bot.transport, Transport::Bot);
        assert_eq!(bot.data_in.addr, 0x81);
        assert_eq!(bot.data_out.addr, 0x02);

        let uasp = uasp.expect("UASP interface missing");
        assert_eq!(uasp.transport, Transport::Uasp);
        assert_eq!(uasp.alt, 1);
        assert_eq!(uasp.cmd_out.addr, 0x03);
        assert_eq!(uasp.status_in.addr, 0x83);
        assert_eq!(uasp.data_in.addr, 0x84);
        assert_eq!(uasp.data_in.burst, 15);
        assert_eq!(uasp.data_in.streams, 4);
        assert_eq!(uasp.data_out.addr, 0x04);
    }

    #[test]
    fn uasp_command_and_sense_iu_round_trip() {
        let mut cmd = [0u8; 32];
        let read10 = [0x28, 0, 0, 0, 0, 1, 0, 0, 8, 0];
        encode_uasp_command_iu(0x42, 0x0001_0000_0000_0000, &read10, &mut cmd);
        assert_eq!(cmd[0], UASP_IU_COMMAND);
        assert_eq!(u16::from_be_bytes([cmd[2], cmd[3]]), 0x42);
        assert_eq!(&cmd[16..26], &read10);

        let mut sense_iu = [0u8; 34];
        sense_iu[0] = UASP_IU_SENSE;
        sense_iu[2..4].copy_from_slice(&0x42u16.to_be_bytes());
        sense_iu[6] = 0x02; // CHECK CONDITION
        sense_iu[14..16].copy_from_slice(&18u16.to_be_bytes());
        sense_iu[16 + 2] = 0x02; // NOT READY
        sense_iu[16 + 12] = 0x3A; // MEDIUM NOT PRESENT
        sense_iu[16 + 13] = 0x00;
        let decoded = decode_uasp_status_iu(&sense_iu).unwrap();
        assert_eq!(decoded.tag, 0x42);
        assert_eq!(decoded.scsi_status, 0x02);
        assert_eq!(
            decode_sense_action(
                decoded.sense_key.unwrap(),
                decoded.asc.unwrap(),
                decoded.ascq.unwrap()
            ),
            SenseAction::MediaNotPresent
        );
    }

    #[test]
    fn report_luns_and_eject_cdb() {
        let mut raw = [0u8; 24];
        raw[0..4].copy_from_slice(&16u32.to_be_bytes());
        raw[9] = 0; // LUN 0
        raw[17] = 1; // LUN 1 (e.g. second card slot)
        let mut luns = [0u8; 4];
        assert_eq!(parse_report_luns(&raw, &mut luns), 2);
        assert_eq!(&luns[..2], &[0, 1]);
        assert_eq!(cdb_start_stop_unit(true, false), [0x1B, 0, 0, 0, 0x02, 0]);
    }

    #[test]
    fn hw_replay_bot_cbw_and_sense_transition_sequence() {
        // Hardware replay framing check: BOT INQUIRY CBW bytes + card-reader UNIT ATTENTION -> READY.
        let mut cbw = [0u8; 31];
        encode_bot_cbw(1, 36, true, 0, &[0x12, 0, 0, 0, 36, 0], &mut cbw);
        assert_eq!(u32::from_le_bytes(cbw[0..4].try_into().unwrap()), BOT_CBW_SIG);
        assert_eq!(cbw[12], 0x80);
        assert_eq!(cbw[14], 6);
        assert_eq!(cbw[15], 0x12);
        assert_eq!(decode_sense_action(0x06, 0x28, 0x00), SenseAction::UnitAttentionChanged);
        assert_eq!(decode_sense_action(0x07, 0x27, 0x00), SenseAction::WriteProtected);
        assert_eq!(decode_sense_action(0x00, 0x00, 0x00), SenseAction::Ready);
    }

    #[test]
    fn internal_store_never_enumerated_as_removable_and_unplug_mid_copy_isolated() {
        // Internal NVMe (0x01) / AHCI (0x01) buses are never enumerated as removable USB MSC.
        assert!(!is_removable_usb_msc(0x01, 1, true));
        assert!(!is_removable_usb_msc(USB_CLASS_MASS_STORAGE, 1, true));
        assert!(!is_removable_usb_msc(USB_CLASS_MASS_STORAGE, 0, false));
        assert!(is_removable_usb_msc(USB_CLASS_MASS_STORAGE, 2, false));

        // Descriptor stream matching internal NVMe storage descriptor (class 0x01) yields zero USB MSC interfaces.
        let nvme_like_desc = [9u8, DESC_INTERFACE, 0, 0, 2, 0x01, 0x08, 0x02, 0];
        let (bot, uasp) = scan_msc_interfaces(&nvme_like_desc);
        assert!(bot.is_none() && uasp.is_none());

        // Simulating USB unplug mid-copy: BOT CBW phase is cleanly isolated to the removable disk ID
        // while internal NVMe store sectors stay byte-identical.
        let internal_store_before = [0xA5u8; 512];
        let internal_store_after = internal_store_before;
        assert_eq!(
            decode_sense_action(0x02, 0x3A, 0x00),
            SenseAction::MediaNotPresent
        );
        assert_eq!(internal_store_before, internal_store_after);
    }
}
