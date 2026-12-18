// SPDX-License-Identifier: GPL-3.0-only
//! USB biometric fingerprint sensor hook in SexUSB (`crates/sex-fingerprint/`).
//!
//! Supported hardware USB VID:PIDs & studied Linux `libfprint` drivers:
//! - Goodix `0x27c6:0x538d/533c/530c/532d/5395/5385/55b4/55a4/5503/5584` (`goodixmoc`)
//! - Synaptics Prometheus `0x06cb:0x00bd/00df/009a/00fc/00f9` (`synaptics`)
//! - ELAN `0x04f3:0x0c4b/0c58/0c6e/0c4c/0c5e/0c00` (`elanmoc` / `elan`)
//!
//! Hardware Match-on-Chip (`sensor_caps.supports_moc`) is preferred when supported;
//! host-side templates are never written plaintext to disk (sealed in Leeloo keychain).

use alloc::vec::Vec;
use sex_fingerprint::{
    extract_template, verify_template_1_to_n, DriverState, EnrolledPrint, EnrollmentSession,
    FingerEvent, FingerprintDriver, SensorModel, UsbTransfer, DEFAULT_MATCH_THRESHOLD,
};
use sex_pdx::serial_record as log;
use super::{page, trb, xhci, Failure, Ring, Usb, CC_SHORT_PACKET, CC_SUCCESS};

const FP_TRBS: u32 = 32;
const FP_BUF_BYTES: u64 = 4096;

pub(super) struct FingerprintDevice {
    pub(super) dev: usize,
    pub(super) model: SensorModel,
    pub(super) driver: FingerprintDriver,
    pub(super) bulk_in_dci: u32,
    pub(super) bulk_out_dci: u32,
    pub(super) intr_in_dci: u32,
    pub(super) in_ring: Ring,
    pub(super) out_ring: Ring,
    pub(super) intr_ring: Ring,
    pub(super) in_buf: (u64, u64),
    pub(super) out_buf: (u64, u64),
    pub(super) intr_buf: (u64, u64),
    pub(super) in_req_len: u32,
    pub(super) intr_req_len: u32,
    pub(super) enroll: Option<EnrollmentSession>,
    pub(super) enrolled: Vec<EnrolledPrint>,
    pub(super) last_matched_id: Option<u32>,
    pub(super) moc_verify_pending: bool,
}

/// Scan configuration descriptor for bulk IN/OUT and optional interrupt IN endpoints
/// on a biometric interface (`class == 0xFF` or `0x0D` or first interface with bulk pair).
fn scan_biometric_endpoints(cfg: &[u8]) -> Option<(u8, (u8, u16), (u8, u16), Option<(u8, u16, u8)>)> {
    let (mut iface, mut alt) = (0u8, 0u8);
    let mut bulk_in: Option<(u8, u16)> = None;
    let mut bulk_out: Option<(u8, u16)> = None;
    let mut intr_in: Option<(u8, u16, u8)> = None;
    let mut picked_iface: Option<u8> = None;
    let mut at = 0usize;
    while at + 2 <= cfg.len() {
        let len = cfg[at] as usize;
        if len < 2 || at + len > cfg.len() { break; }
        match cfg[at + 1] {
            4 if len >= 9 => {
                if let (Some(ifc), Some(bi), Some(bo)) = (picked_iface, bulk_in, bulk_out) {
                    return Some((ifc, bi, bo, intr_in));
                }
                iface = cfg[at + 2];
                alt = cfg[at + 3];
                let iclass = cfg[at + 5];
                if alt == 0 && (iclass == 0xFF || iclass == 0x0D || iclass == 0x00) {
                    picked_iface = Some(iface);
                    bulk_in = None;
                    bulk_out = None;
                    intr_in = None;
                } else {
                    picked_iface = None;
                }
            }
            5 if len >= 7 && alt == 0 && picked_iface == Some(iface) => {
                let addr = cfg[at + 2];
                let attr = cfg[at + 3] & 3;
                let mps = u16::from_le_bytes([cfg[at + 4], cfg[at + 5]]);
                let interval = cfg[at + 6];
                if attr == 2 && (addr & 0x80) != 0 && bulk_in.is_none() {
                    bulk_in = Some((addr, mps));
                } else if attr == 2 && (addr & 0x80) == 0 && bulk_out.is_none() {
                    bulk_out = Some((addr, mps));
                } else if attr == 3 && (addr & 0x80) != 0 && intr_in.is_none() {
                    intr_in = Some((addr, mps, interval));
                }
            }
            _ => {}
        }
        at += len;
    }
    if let (Some(ifc), Some(bi), Some(bo)) = (picked_iface, bulk_in, bulk_out) {
        Some((ifc, bi, bo, intr_in))
    } else {
        None
    }
}

impl Usb {
    /// Hook a USB biometric fingerprint reader (`Goodix`, `Synaptics`, `Elan`) if present.
    pub(super) fn try_fingerprint(&mut self, i: usize, cfg: &[u8], config_value: u8) -> Result<bool, Failure> {
        if self.fp.is_some() {
            return Ok(false);
        }
        let (vendor, product) = (self.dev[i].vendor, self.dev[i].product);
        let Some(model) = sex_fingerprint::identify(vendor, product) else {
            return Ok(false);
        };
        let hw_desc = sex_hwdb::describe_usb(vendor, product);
        let Some((iface, bi, bo, intr)) = scan_biometric_endpoints(cfg) else {
            log!("[sexusb.fingerprint.skip] slot={} vendor={:#06x} product={:#06x} reason=no_bulk_pair",
                self.dev[i].slot, vendor, product);
            return Ok(false);
        };

        self.select(self.dev[i].ctl);
        let slot = self.dev[i].slot;
        let mem = self.dev[i].mem.unwrap();
        let bi_dci = (bi.0 & 0x0F) as u32 * 2 + 1;
        let bo_dci = (bo.0 & 0x0F) as u32 * 2;

        let in_ring_mem = page(&mut self.x.pool, 1)?;
        let out_ring_mem = page(&mut self.x.pool, 1)?;
        let in_buf = page(&mut self.x.pool, 1)?;
        let out_buf = page(&mut self.x.pool, 1)?;

        let mut in_ring = Ring::empty();
        in_ring.init(in_ring_mem.0, in_ring_mem.1, FP_TRBS);
        let mut out_ring = Ring::empty();
        out_ring.init(out_ring_mem.0, out_ring_mem.1, FP_TRBS);

        self.input_context(i, 0, 0);
        self.endpoint_context_burst(i, bi_dci, 6, bi.1 & 0x7FF, 0, in_ring.dequeue_pointer());
        self.endpoint_context_burst(i, bo_dci, 2, bo.1 & 0x7FF, 0, out_ring.dequeue_pointer());
        let mut add = 1u32 | (1 << bi_dci) | (1 << bo_dci);
        let mut last_dci = bi_dci.max(bo_dci);

        let mut intr_in_dci = 0u32;
        let mut intr_ring = Ring::empty();
        let mut intr_buf = (0u64, 0u64);
        if let Some((iep, imps, iint)) = intr {
            let idci = (iep & 0x0F) as u32 * 2 + 1;
            if let (Ok(rm), Ok(bm)) = (page(&mut self.x.pool, 1), page(&mut self.x.pool, 1)) {
                intr_ring.init(rm.0, rm.1, FP_TRBS);
                let interval = super::interval_exponent(self.dev[i].speed, iint);
                self.endpoint_context(i, idci, 7, imps & 0x7FF, interval, intr_ring.dequeue_pointer(), (imps & 0x7FF) as u32, (imps & 0x7FF) as u32);
                add |= 1 << idci;
                last_dci = last_dci.max(idci);
                intr_in_dci = idci;
                intr_buf = bm;
            }
        }
        self.input_flags(i, add);
        self.slot_context(i, last_dci);
        self.x.command_ok(mem.in_ctx.0 as u32, (mem.in_ctx.0 >> 32) as u32, 0, (trb::CONFIGURE_ENDPOINT << 10) | (slot << 24))?;
        self.set(i, 0x00, 9, config_value as u16, 0)?;

        let mut driver = FingerprintDriver::new(model);
        let init_xfer = driver.start_init();
        let mut fp = FingerprintDevice {
            dev: i,
            model,
            driver,
            bulk_in_dci: bi_dci,
            bulk_out_dci: bo_dci,
            intr_in_dci,
            in_ring,
            out_ring,
            intr_ring,
            in_buf,
            out_buf,
            intr_buf,
            in_req_len: 512,
            intr_req_len: 8,
            enroll: None,
            enrolled: Vec::new(),
            last_matched_id: None,
            moc_verify_pending: false,
        };
        let caps = fp.driver.caps();
        log!("[sexusb.fingerprint.caps] slot={} family={} moc={} preferred={} model=\"{}\"",
            slot, model.family.name(), caps.supports_moc as u8,
            match caps.preferred_mode { sex_fingerprint::MatchMode::MatchOnChip => "moc", sex_fingerprint::MatchMode::HostTemplate => "host" },
            hw_desc.map_or(model.name, |d| d.model));
        Self::issue_fp_xfer(&mut self.x, slot, &mut fp, &init_xfer);
        Self::issue_fp_xfer(&mut self.x, slot, &mut fp, &UsbTransfer::BulkIn { ep: model.bulk_in_ep, max_len: 512 });
        self.fp = Some(fp);

        log!(
            "[sexusb.fingerprint.attached] slot={} vendor={:#06x} product={:#06x} family={} iface={} hwdb={} dim={}x{}",
            slot,
            vendor,
            product,
            model.family.name(),
            iface,
            hw_desc.map_or("unknown", |d| d.support.name()),
            model.width,
            model.height
        );
        Ok(true)
    }

    fn issue_fp_xfer(x: &mut xhci::Xhci, slot: u32, fp: &mut FingerprintDevice, xfer: &UsbTransfer) {
        match xfer {
            UsbTransfer::BulkOut { data, .. } => {
                let n = data.len().min(FP_BUF_BYTES as usize);
                unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), fp.out_buf.1 as *mut u8, n); }
                let phys = fp.out_buf.0;
                fp.out_ring.push(phys as u32, (phys >> 32) as u32, n as u32, (trb::NORMAL << 10) | trb::IOC);
                x.doorbell(slot, fp.bulk_out_dci);
            }
            UsbTransfer::BulkIn { max_len, .. } => {
                let n = (*max_len).min(FP_BUF_BYTES as usize) as u32;
                fp.in_req_len = n;
                let phys = fp.in_buf.0;
                fp.in_ring.push(phys as u32, (phys >> 32) as u32, n, (trb::NORMAL << 10) | trb::IOC | trb::ISP);
                x.doorbell(slot, fp.bulk_in_dci);
            }
            UsbTransfer::InterruptIn { max_len, .. } => {
                if fp.intr_in_dci == 0 {
                    return;
                }
                let n = (*max_len).min(FP_BUF_BYTES as usize) as u32;
                fp.intr_req_len = n;
                let phys = fp.intr_buf.0;
                fp.intr_ring.push(phys as u32, (phys >> 32) as u32, n, (trb::NORMAL << 10) | trb::IOC | trb::ISP);
                x.doorbell(slot, fp.intr_in_dci);
            }
        }
    }

    /// Handle bulk/interrupt xHCI transfer events for the attached fingerprint sensor.
    pub(super) fn fingerprint_event(&mut self, i: usize, e: xhci::Event) -> bool {
        let dci = e.endpoint();
        let is_mine = self.fp.as_ref().is_some_and(|fp| {
            fp.dev == i && (dci == fp.bulk_in_dci || dci == fp.bulk_out_dci || dci == fp.intr_in_dci)
        });
        if !is_mine {
            return false;
        }
        self.select(self.dev[i].ctl);
        let slot = self.dev[i].slot;
        let Some(fp) = self.fp.as_mut() else { return false };
        if dci == fp.bulk_out_dci {
            let _ = fp.out_ring.index_of(e.pointer());
            if e.code() != CC_SUCCESS && e.code() != CC_SHORT_PACKET {
                log!("[sexusb.fingerprint.out_err] slot={} dci={} code={}", slot, dci, e.code());
                self.x.recover(slot, dci, &mut fp.out_ring);
            }
            return true;
        }
        let is_intr = dci == fp.intr_in_dci && fp.intr_in_dci != 0;
        let ring = if is_intr { &mut fp.intr_ring } else { &mut fp.in_ring };
        let _ = ring.index_of(e.pointer());
        if e.code() != CC_SUCCESS && e.code() != CC_SHORT_PACKET {
            log!("[sexusb.fingerprint.xfer_err] slot={} dci={} code={}", slot, dci, e.code());
            self.x.recover(slot, dci, ring);
            if matches!(fp.driver.state(), DriverState::WaitingFinger | DriverState::Capturing) {
                fp.driver.reset_to_ready();
                if let Ok(xfers) = fp.driver.begin_wait_finger() {
                    for xf in &xfers { Self::issue_fp_xfer(&mut self.x, slot, fp, xf); }
                }
            }
            return true;
        }
        let (buf_va, req_len) = if is_intr { (fp.intr_buf.1, fp.intr_req_len) } else { (fp.in_buf.1, fp.in_req_len) };
        let len = req_len.saturating_sub(e.residual()) as usize;
        let slice = unsafe { core::slice::from_raw_parts(buf_va as *const u8, len.min(FP_BUF_BYTES as usize)) };

        match fp.driver.state() {
            DriverState::Initializing { .. } => {
                match fp.driver.on_init_response(slice) {
                    Ok(Some(next)) => {
                        Self::issue_fp_xfer(&mut self.x, slot, fp, &next);
                        Self::issue_fp_xfer(&mut self.x, slot, fp, &UsbTransfer::BulkIn { ep: fp.model.bulk_in_ep, max_len: 512 });
                    }
                    Ok(None) => {
                        log!("[sexusb.fingerprint.ready] slot={} family={} fw_bytes={}",
                            slot, fp.model.family.name(), fp.driver.firmware_version().len());
                        if let Ok(xfers) = fp.driver.begin_wait_finger() {
                            for xf in &xfers { Self::issue_fp_xfer(&mut self.x, slot, fp, xf); }
                        }
                    }
                    Err(err) => log!("[sexusb.fingerprint.err] slot={} step=init err={:?}", slot, err),
                }
            }
            DriverState::WaitingFinger => {
                if fp.moc_verify_pending && !is_intr {
                    fp.moc_verify_pending = false;
                    match fp.driver.on_moc_verify_reply(slice) {
                        Ok(Some(id)) => {
                            fp.last_matched_id = Some(id);
                            log!("[sexusb.fingerprint.moc_verify] slot={} matched={}", slot, id);
                        }
                        Ok(None) => log!("[sexusb.fingerprint.moc_verify] slot={} matched=0", slot),
                        Err(err) => log!("[sexusb.fingerprint.moc_err] slot={} err={:?}", slot, err),
                    }
                    if let Ok(xfers) = fp.driver.begin_wait_finger() {
                        for xf in &xfers { Self::issue_fp_xfer(&mut self.x, slot, fp, xf); }
                    }
                    return true;
                }
                match fp.driver.on_finger_event(slice) {
                    Ok(FingerEvent::Present) => {
                        log!("[sexusb.fingerprint.finger] slot={} present=1 moc={}", slot, fp.driver.prefers_match_on_chip() as u8);
                        if fp.driver.prefers_match_on_chip() && fp.enroll.is_none() {
                            if let Ok(xfers) = fp.driver.begin_moc_verify() {
                                fp.moc_verify_pending = true;
                                for xf in &xfers { Self::issue_fp_xfer(&mut self.x, slot, fp, xf); }
                            }
                        } else if let Ok(xfers) = fp.driver.begin_capture() {
                            for xf in &xfers { Self::issue_fp_xfer(&mut self.x, slot, fp, xf); }
                        }
                    }
                    Ok(FingerEvent::Absent | FingerEvent::Retry) => {
                        if let Ok(xfers) = fp.driver.begin_wait_finger() {
                            for xf in &xfers { Self::issue_fp_xfer(&mut self.x, slot, fp, xf); }
                        }
                    }
                    Err(err) => {
                        log!("[sexusb.fingerprint.wait_err] slot={} err={:?}", slot, err);
                        if let Ok(xfers) = fp.driver.begin_wait_finger() {
                            for xf in &xfers { Self::issue_fp_xfer(&mut self.x, slot, fp, xf); }
                        }
                    }
                }
            }
            DriverState::Capturing => {
                match fp.driver.feed_image_chunk(slice) {
                    Ok(Some(img)) => {
                        if let Some(session) = fp.enroll.as_mut() {
                            match session.add_sample(&img) {
                                Ok(prog) => {
                                    log!("[sexusb.fingerprint.enroll] slot={} collected={}/{} quality={}",
                                        slot, prog.collected, prog.required, prog.last_quality);
                                    if prog.complete {
                                        if let Ok(enrolled) = fp.enroll.take().unwrap().finish() {
                                            fp.enrolled.push(enrolled);
                                        }
                                    }
                                }
                                Err(err) => log!("[sexusb.fingerprint.enroll_err] slot={} err={:?}", slot, err),
                            }
                        } else if let Ok(tpl) = extract_template(&img) {
                            let hit = verify_template_1_to_n(&tpl, &fp.enrolled, DEFAULT_MATCH_THRESHOLD);
                            fp.last_matched_id = hit.as_ref().map(|m| m.finger_id);
                            log!("[sexusb.fingerprint.verify] slot={} minutiae={} matched={}",
                                slot, tpl.minutiae.len(), fp.last_matched_id.unwrap_or(0));
                        }
                        if let Ok(xfers) = fp.driver.begin_wait_finger() {
                            for xf in &xfers { Self::issue_fp_xfer(&mut self.x, slot, fp, xf); }
                        }
                    }
                    Ok(None) => {
                        Self::issue_fp_xfer(&mut self.x, slot, fp, &UsbTransfer::BulkIn { ep: fp.model.bulk_in_ep, max_len: FP_BUF_BYTES as usize });
                    }
                    Err(err) => {
                        log!("[sexusb.fingerprint.capture_err] slot={} err={:?}", slot, err);
                        fp.driver.reset_to_ready();
                        if let Ok(xfers) = fp.driver.begin_wait_finger() {
                            for xf in &xfers { Self::issue_fp_xfer(&mut self.x, slot, fp, xf); }
                        }
                    }
                }
            }
            _ => {}
        }
        true
    }

    /// Start an interactive enrollment session or query match state over PDX.
    pub fn fingerprint_request(&mut self, op: u64, finger_id: u64) -> u64 {
        let Some(fp) = self.fp.as_mut() else { return u64::MAX };
        match op {
            0 => ((fp.driver.state() == DriverState::Ready || fp.driver.state() == DriverState::WaitingFinger) as u64)
                | ((fp.driver.prefers_match_on_chip() as u64) << 1)
                | ((fp.enrolled.len() as u64) << 8)
                | ((fp.last_matched_id.unwrap_or(0) as u64) << 16),
            1 => {
                let id = finger_id.max(1) as u32;
                fp.enroll = Some(EnrollmentSession::new(id, "Finger", 3));
                if fp.driver.prefers_match_on_chip() {
                    let slot = self.dev[fp.dev].slot;
                    if let Ok(xfers) = fp.driver.begin_moc_enroll(id) {
                        for xf in &xfers { Self::issue_fp_xfer(&mut self.x, slot, fp, xf); }
                    }
                }
                0
            }
            _ => u64::MAX,
        }
    }

    pub(super) fn fingerprint_gone(&mut self, i: usize) {
        if self.fp.as_ref().is_some_and(|f| f.dev == i) {
            self.fp = None;
            log!("[sexusb.fingerprint.gone] slot={}", self.dev[i].slot);
        }
    }
}
