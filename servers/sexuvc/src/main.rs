// SPDX-License-Identifier: GPL-3.0-only
//! SexUVC: SexOS native Userspace USB Video Class (UVC) Webcam Driver Server.
//!
//! Modeled after `servers/cufflinks`: `#![no_std]`, `#![no_main]`, `GPL-3.0-only`.
//! Wraps `sex_uvc`: enumerates UVC interface descriptors (`uvcvideo` provenance: standard
//! UVC 1.0/1.1/1.5 webcams such as Chicony `0x04f2`, Sonix `0x0c45` including x17 R1 `0x0c45:0x6d18`,
//! Logitech `0x046d`, Quanta `0x0408`, ASUS `0x13d3`, Lenovo `0x5986`, and QEMU `0x1d6b:0x0002`), negotiates
//! Probe/Commit, enforces per-client camera capability grants, runs the UVC 1.5 metadata
//! pipeline, Software ISP 3A (AE/AWB/Focus + Collar privacy shutter), multi-camera
//! switching, and Cabaret Virtual Camera loopback (`VirtualCamRing`) into `FrameBank`.

#![no_std]
#![no_main]

extern crate alloc;

use alloc::vec::Vec;
use sex_pdx::serial_record as log;
use sex_uvc::control::VideoProbeCommitControl;
use sex_uvc::descriptors::{parse_descriptors, UvcDeviceDescriptors};
use sex_uvc::isp_3a::{Isp3aConfig, Isp3aController, PrivacyShutterMode};
use sex_uvc::stream::UvcStreamAssembler;
use sex_uvc::uvc15_pipeline::{
    nv12_to_rgba8, yuy2_to_rgba8, ColorMatrix, UvcFrameAssembler, UvcPacketHeader, UvcPixelFormat,
};
use sex_uvc::virtual_cam::{
    fit_yuy2_slot, rgba_to_argb, rgba_to_nv12, rgba_to_yuy2, VirtualCamFormat, VirtualCamRing,
    VirtualCamSource, VIRTUAL_CAM_NAME,
};
use sex_uvc::SyntheticUvcDevice;

const HEAP_BYTES: usize = 4 * 1024 * 1024;
#[repr(align(4096))]
#[allow(dead_code)]
struct HeapBytes([u8; HEAP_BYTES]);
static mut HEAP: HeapBytes = HeapBytes([0; HEAP_BYTES]);

#[global_allocator]
static ALLOCATOR: linked_list_allocator::LockedHeap = linked_list_allocator::LockedHeap::empty();

#[no_mangle]
#[allow(suspicious_runtime_symbol_definitions)]
pub unsafe extern "C" fn memcpy(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    for i in 0..n {
        *dest.add(i) = *src.add(i);
    }
    dest
}

#[no_mangle]
#[allow(suspicious_runtime_symbol_definitions)]
pub unsafe extern "C" fn memset(dest: *mut u8, c: i32, n: usize) -> *mut u8 {
    for i in 0..n {
        *dest.add(i) = c as u8;
    }
    dest
}

#[no_mangle]
#[allow(suspicious_runtime_symbol_definitions)]
pub unsafe extern "C" fn memmove(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    if (dest as usize) <= (src as usize) {
        for i in 0..n {
            *dest.add(i) = *src.add(i);
        }
    } else {
        for i in (0..n).rev() {
            *dest.add(i) = *src.add(i);
        }
    }
    dest
}

#[no_mangle]
#[allow(suspicious_runtime_symbol_definitions)]
pub unsafe extern "C" fn memcmp(a: *const u8, b: *const u8, n: usize) -> i32 {
    for i in 0..n {
        let diff = *a.add(i) as i32 - *b.add(i) as i32;
        if diff != 0 {
            return diff;
        }
    }
    0
}

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    log!("[sexuvc.panic] {}", info);
    park()
}

fn park() -> ! {
    loop {
        let _ = sex_pdx::sys_wait_self_ticks(100);
    }
}

/// Camera capability grant for a client task or protection domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CameraGrant {
    pub client_id: u32,
    pub max_width: u16,
    pub max_height: u16,
    pub max_fps: u32,
    pub active: bool,
}

pub struct CameraGrantTable {
    grants: [Option<CameraGrant>; 16],
}

impl CameraGrantTable {
    pub const fn new() -> Self {
        Self {
            grants: [None; 16],
        }
    }

    pub fn grant(&mut self, client_id: u32, max_width: u16, max_height: u16, max_fps: u32) -> bool {
        for slot in self.grants.iter_mut() {
            if slot.is_none() || slot.as_ref().map_or(false, |g| g.client_id == client_id) {
                *slot = Some(CameraGrant {
                    client_id,
                    max_width,
                    max_height,
                    max_fps,
                    active: true,
                });
                return true;
            }
        }
        false
    }

    pub fn check(&self, client_id: u32, width: u16, height: u16, fps: u32) -> bool {
        for slot in self.grants.iter().flatten() {
            if slot.client_id == client_id && slot.active {
                if width <= slot.max_width && height <= slot.max_height && fps <= slot.max_fps {
                    return true;
                }
            }
        }
        false
    }

    pub fn revoke(&mut self, client_id: u32) {
        for slot in self.grants.iter_mut() {
            if let Some(g) = slot {
                if g.client_id == client_id {
                    g.active = false;
                }
            }
        }
    }
}

/// The core UVC userspace driver server engine with 3A ISP, UVC 1.5 metadata,
/// multi-camera selection, and virtual camera loopback.
pub struct UvcDriverServer {
    grant_table: CameraGrantTable,
    assembler: UvcStreamAssembler,
    assembler_15: UvcFrameAssembler,
    isp: Isp3aController,
    focus_pos: u16,
    auto_focus: bool,
    virtual_cam: VirtualCamRing,
    virtual_cam_active: bool,
    virtual_w: u16,
    virtual_h: u16,
    virtual_fps: u16,
    virtual_seq: u64,
    active_cam_slot: usize,
    negotiated_ctrl: Option<VideoProbeCommitControl>,
    frame_count: u64,
    rgba_buf: Vec<u8>,
    yuy2_buf: Vec<u8>,
    argb_buf: Vec<u32>,
}

impl UvcDriverServer {
    pub fn new() -> Self {
        let mut grant_table = CameraGrantTable::new();
        grant_table.grant(0, 3840, 2160, 60);
        grant_table.grant(1, 1920, 1080, 60);
        grant_table.grant(2, 1280, 720, 60);

        let virtual_cam = VirtualCamRing::new(
            VirtualCamSource::Program,
            sex_pdx::usb_uvc::FRAME_SLOT_BYTES,
        )
        .expect("virtual cam ring");

        Self {
            grant_table,
            assembler: UvcStreamAssembler::new(2 * 1024 * 1024),
            assembler_15: UvcFrameAssembler::new(UvcPixelFormat::Yuy2, 2 * 1024 * 1024),
            isp: Isp3aController::new(Isp3aConfig::default()),
            focus_pos: 512,
            auto_focus: true,
            virtual_cam,
            virtual_cam_active: false,
            virtual_w: 320,
            virtual_h: 240,
            virtual_fps: 30,
            virtual_seq: 0,
            active_cam_slot: 0,
            negotiated_ctrl: None,
            frame_count: 0,
            rgba_buf: Vec::new(),
            yuy2_buf: Vec::new(),
            argb_buf: Vec::new(),
        }
    }

    pub fn enumerate_device(&mut self, raw_descriptors: &[u8], vendor: u16, product: u16, name: &str) -> Option<UvcDeviceDescriptors> {
        match parse_descriptors(raw_descriptors) {
            Ok(desc) => {
                let stream_iface = desc.streaming.first()?;
                let iface_num = stream_iface.interface_number;
                let num_formats = stream_iface.formats.len();
                log!(
                    "[sexuvc.device] vendor={:#06x} product={:#06x} iface={} formats={} name=\"{}\"",
                    vendor,
                    product,
                    iface_num,
                    num_formats,
                    name
                );
                Some(desc)
            }
            Err(e) => {
                log!("[sexuvc.error] descriptor_parse={:?}", e);
                None
            }
        }
    }

    pub fn negotiate_probe_commit(&mut self, client_id: u32, dev_desc: &UvcDeviceDescriptors, target_w: u16, target_h: u16, target_fps: u32) -> bool {
        if !self.grant_table.check(client_id, target_w, target_h, target_fps) {
            log!("[sexuvc.denied] client={} w={} h={} fps={}", client_id, target_w, target_h, target_fps);
            return false;
        }

        let stream_iface = match dev_desc.streaming.first() {
            Some(s) => s,
            None => return false,
        };

        let format = match stream_iface.formats.first() {
            Some(f) => f,
            None => return false,
        };

        let frame = format.frames.iter().find(|fr| fr.width == target_w && fr.height == target_h)
            .or_else(|| format.frames.first());

        let (w, h, fps) = if let Some(fr) = frame {
            (fr.width, fr.height, fr.default_fps().max(target_fps))
        } else {
            (target_w, target_h, target_fps)
        };

        let mut ctrl = VideoProbeCommitControl::default();
        ctrl.b_format_index = format.format_index;
        ctrl.b_frame_index = frame.map_or(1, |f| f.frame_index);
        ctrl.set_fps(fps);
        ctrl.dw_max_video_frame_size = (w as u32) * (h as u32) * (format.bits_per_pixel as u32 / 8).max(2);

        self.negotiated_ctrl = Some(ctrl);
        log!("[sexuvc.commit] format={:?} width={} height={} fps={}", format.kind, w, h, fps);
        true
    }

    pub fn process_packet(&mut self, packet: &[u8]) {
        if let Ok(hdr) = UvcPacketHeader::parse(packet) {
            if let Ok(Some(f15)) = self.assembler_15.push_packet(packet) {
                log!(
                    "[sexuvc.uvc15] seq={} bytes={} pts={:?} scr={:?} still={}",
                    f15.sequence,
                    f15.data.len(),
                    f15.pts,
                    f15.scr.map(|s| s.stc),
                    f15.still_image as u8
                );
            }
            while let Some(extra) = self.assembler_15.pop_frame() {
                let _ = extra;
            }
            let _ = hdr.end_of_header;
        }
        match self.assembler.push_packet(packet) {
            Ok(Some(frame)) => {
                self.frame_count = self.frame_count.wrapping_add(1);
                let dropped = self.assembler.frames_corrupted;
                log!("[sexuvc.frame] n={} bytes={} dropped={}", self.frame_count, frame.data.len(), dropped);
            }
            Ok(None) => {}
            Err(_) => {}
        }
    }

    /// Run Software ISP 3A (AE/AWB + Collar privacy shutter) on a raw frame before publishing.
    /// Returns the actual pixel format in `raw` (`FMT_YUY2` when an MJPEG stream is replaced
    /// by a privacy-shutter frame), or `None` if a privacy-shuttered frame cannot be blanked safely.
    fn apply_isp_3a(
        &mut self,
        format: u8,
        w: usize,
        h: usize,
        raw: &mut Vec<u8>,
        shared: Option<sex_pdx::usb_uvc::Shared>,
    ) -> Option<(u8, u16, u16)> {
        let shutter = self.isp.effective_shutter_mode();
        if format == sex_pdx::usb_uvc::FMT_MJPEG {
            // If privacy shutter is engaged on an MJPEG stream, emit zero-leakage YUY2-blanked bytes
            // scaled to fit within FrameBank::FRAME_SLOT_BYTES and tag as FMT_YUY2 (never FMT_MJPEG).
            if shutter != PrivacyShutterMode::Live {
                let (pw, ph) = fit_yuy2_slot(w, h, sex_pdx::usb_uvc::FRAME_SLOT_BYTES);
                let rgba_len = pw * ph * 4;
                let yuy2_len = pw * ph * 2;
                self.rgba_buf.resize(rgba_len, 0);
                if let Ok(rep) = self.isp.process_rgba8(&mut self.rgba_buf, pw, ph) {
                    if let Some(s) = shared {
                        let wb_packed = (rep.white_balance.r_gain_q8 as u32) | ((rep.white_balance.b_gain_q8 as u32) << 16);
                        let priv_tag = match rep.effective_mode {
                            PrivacyShutterMode::Live => 0,
                            PrivacyShutterMode::SolidColor(_) => 1,
                            PrivacyShutterMode::BlurredMask { .. } => 2,
                        };
                        s.set_3a_controls(rep.exposure.exposure_time_us, wb_packed, self.focus_pos as u32, priv_tag);
                    }
                }
                raw.resize(yuy2_len, 0);
                if rgba_to_yuy2(&self.rgba_buf, pw, ph, raw).is_err() {
                    raw.clear();
                    return None;
                }
                return Some((sex_pdx::usb_uvc::FMT_YUY2, pw as u16, ph as u16));
            }
            if let Some(s) = shared {
                s.set_3a_controls(10_000, 0x0100_0100, self.focus_pos as u32, 0);
            }
            return Some((sex_pdx::usb_uvc::FMT_MJPEG, w as u16, h as u16));
        }

        let rgba_len = w.saturating_mul(h).saturating_mul(4);
        if rgba_len == 0 || rgba_len > 4 * 1024 * 1024 {
            return Some((format, w as u16, h as u16));
        }
        self.rgba_buf.resize(rgba_len, 0);
        let ok = match format {
            sex_pdx::usb_uvc::FMT_YUY2 => yuy2_to_rgba8(raw, w, h, ColorMatrix::Bt601, &mut self.rgba_buf).is_ok(),
            sex_pdx::usb_uvc::FMT_NV12 => nv12_to_rgba8(raw, w, h, ColorMatrix::Bt709, &mut self.rgba_buf).is_ok(),
            _ => false,
        };
        if !ok {
            return Some((format, w as u16, h as u16));
        }
        if let Ok(rep) = self.isp.process_rgba8(&mut self.rgba_buf, w, h) {
            if let Some(s) = shared {
                let wb_packed = (rep.white_balance.r_gain_q8 as u32) | ((rep.white_balance.b_gain_q8 as u32) << 16);
                let priv_tag = match rep.effective_mode {
                    PrivacyShutterMode::Live => 0,
                    PrivacyShutterMode::SolidColor(_) => 1,
                    PrivacyShutterMode::BlurredMask { .. } => 2,
                };
                s.set_3a_controls(rep.exposure.exposure_time_us, wb_packed, self.focus_pos as u32, priv_tag);
            }
            match format {
                sex_pdx::usb_uvc::FMT_YUY2 => {
                    let _ = rgba_to_yuy2(&self.rgba_buf, w, h, raw);
                }
                sex_pdx::usb_uvc::FMT_NV12 => {
                    let _ = rgba_to_nv12(&self.rgba_buf, w, h, raw);
                }
                _ => {}
            }
        }
        Some((format, w as u16, h as u16))
    }

    /// Publish a virtual camera frame into `VirtualCamRing` and flush it into `FrameBank`.
    pub fn push_virtual_frame(
        &mut self,
        w: u16,
        h: u16,
        fps: u16,
        frame_bank: Option<sex_pdx::usb_uvc::FrameBank>,
    ) -> bool {
        let (w_us, h_us) = fit_yuy2_slot(w as usize, h as usize, sex_pdx::usb_uvc::FRAME_SLOT_BYTES);
        let rgba_len = w_us * h_us * 4;
        if rgba_len > 640 * 480 * 4 {
            return false;
        }
        self.rgba_buf.resize(rgba_len, 0);
        self.argb_buf.resize(w_us * h_us, 0);
        let phase = (self.virtual_seq as usize) * 4;
        for y in 0..h_us {
            for x in 0..w_us {
                let i = (y * w_us + x) * 4;
                self.rgba_buf[i] = ((x + phase) & 0xFF) as u8;
                self.rgba_buf[i + 1] = ((y + phase / 2) & 0xFF) as u8;
                self.rgba_buf[i + 2] = 0x70;
                self.rgba_buf[i + 3] = 0xFF;
            }
        }
        let _ = self.isp.process_rgba8(&mut self.rgba_buf, w_us, h_us);
        let _ = rgba_to_argb(&self.rgba_buf, w_us, h_us, &mut self.argb_buf);
        self.yuy2_buf.resize(w_us * h_us * 2, 0);
        if rgba_to_yuy2(&self.rgba_buf, w_us, h_us, &mut self.yuy2_buf).is_err() {
            return false;
        }
        self.virtual_seq = self.virtual_seq.wrapping_add(1);
        if self.virtual_cam.publish(w_us as u32, h_us as u32, fps.max(1) as u32, VirtualCamFormat::Yuy2, true, &self.yuy2_buf).is_err() {
            return false;
        }
        if let Some((latest_hdr, payload)) = self.virtual_cam.latest() {
            if let Some(bank) = frame_bank {
                return bank
                    .publish(
                        latest_hdr.width as u16,
                        latest_hdr.height as u16,
                        sex_pdx::usb_uvc::FMT_YUY2,
                        latest_hdr.fps as u16,
                        0x1d6b,
                        0x0003,
                        0,
                        payload,
                    )
                    .is_some();
            }
        }
        false
    }

    pub fn grant_allows(&self, client_id: u32, w: u16, h: u16, fps: u32) -> bool {
        self.grant_table.check(client_id, w, h, fps)
    }
}

/// Reassembles stripped frame payload chunks pushed by `sexusb` into `sex_pdx::usb_uvc::Shared`
/// and publishes each completed frame into the read-only client `FrameBank`.
struct UsbFramePump {
    active_seq: u32,
    frame_bytes: usize,
    frames_received: u64,
    frames_dropped: u64,
    frame_buf: Vec<u8>,
    overflow: bool,
    vendor: u16,
    product: u16,
    width: u16,
    height: u16,
    format: u8,
    fps: u16,
}

impl UsbFramePump {
    fn new() -> Self {
        Self {
            active_seq: 0,
            frame_bytes: 0,
            frames_received: 0,
            frames_dropped: 0,
            frame_buf: Vec::new(),
            overflow: false,
            vendor: 0,
            product: 0,
            width: 1280,
            height: 720,
            format: sex_pdx::usb_uvc::FMT_MJPEG,
            fps: 30,
        }
    }

    fn configure(&mut self, vendor: u16, product: u16, width: u16, height: u16, format: u8, fps: u16) {
        self.vendor = vendor;
        self.product = product;
        self.width = width;
        self.height = height;
        self.format = format;
        self.fps = fps;
        self.reset();
    }

    fn reset(&mut self) {
        self.active_seq = 0;
        self.frame_bytes = 0;
        self.frame_buf.clear();
        self.overflow = false;
    }

    fn drain(
        &mut self,
        shared: sex_pdx::usb_uvc::Shared,
        frame_bank: Option<sex_pdx::usb_uvc::FrameBank>,
        server: &mut UvcDriverServer,
        buf: &mut [u8],
    ) -> bool {
        use sex_pdx::usb_uvc::{FLAG_EOF, FLAG_ERR, FLAG_SOF, FRAME_SLOT_BYTES};
        let mut any = false;
        while let Some(chunk) = shared.pop_chunk(buf) {
            any = true;
            if (chunk.flags & FLAG_ERR) != 0 {
                self.frames_dropped += 1;
                self.reset();
                continue;
            }
            if (chunk.flags & FLAG_SOF) != 0 || self.active_seq != chunk.frame_seq {
                if self.active_seq != 0 && self.active_seq != chunk.frame_seq {
                    self.frames_dropped += 1;
                }
                self.active_seq = chunk.frame_seq;
                self.frame_bytes = 0;
                self.frame_buf.clear();
                self.overflow = false;
            }
            self.frame_bytes = self.frame_bytes.saturating_add(chunk.len);
            if !self.overflow && chunk.len > 0 {
                if self.frame_buf.len().saturating_add(chunk.len) <= FRAME_SLOT_BYTES {
                    if self.frame_buf.try_reserve(chunk.len).is_ok() {
                        self.frame_buf.extend_from_slice(&buf[..chunk.len]);
                    } else {
                        self.overflow = true;
                    }
                } else {
                    self.overflow = true;
                }
            }
            if (chunk.flags & FLAG_EOF) != 0 {
                self.frames_received += 1;
                let total_dropped = self.frames_dropped + shared.frames_dropped() as u64;
                let mut published = false;
                if !self.overflow && !self.frame_buf.is_empty() {
                    if let Some((pub_format, pub_w, pub_h)) = server.apply_isp_3a(
                        self.format,
                        self.width as usize,
                        self.height as usize,
                        &mut self.frame_buf,
                        Some(shared),
                    ) {
                        if let Some(bank) = frame_bank {
                            published = bank
                                .publish(
                                    pub_w,
                                    pub_h,
                                    pub_format,
                                    self.fps,
                                    self.vendor,
                                    self.product,
                                    total_dropped as u32,
                                    &self.frame_buf,
                                )
                                .is_some();
                        }
                    }
                }
                if self.frames_received <= 8 || self.frames_received.is_power_of_two() {
                    let meta = shared.frame_meta();
                    log!(
                        "[sexuvc.frame] source=usb cam={} n={} bytes={} dropped={} published={} pts={:?} scr={:?}",
                        shared.active_camera_slot(),
                        self.frames_received,
                        self.frame_bytes,
                        total_dropped,
                        published as u8,
                        meta.pts,
                        meta.scr_stc
                    );
                }
                self.reset();
            }
        }
        any
    }
}

fn pick_usb_format(cam: &sex_pdx::usb_uvc::CameraInfo) -> sex_pdx::usb_uvc::FormatMeta {
    let fmts = cam.formats_slice();
    fmts.iter()
        .find(|f| f.kind == sex_pdx::usb_uvc::FMT_MJPEG)
        .or_else(|| fmts.iter().find(|f| f.kind == sex_pdx::usb_uvc::FMT_YUY2))
        .or_else(|| fmts.first())
        .copied()
        .unwrap_or(sex_pdx::usb_uvc::FormatMeta {
            index: 1,
            kind: sex_pdx::usb_uvc::FMT_MJPEG,
            frames: 1,
            max_w: 1280,
            max_h: 720,
        })
}

fn client_allowed(caller_pd: u32) -> bool {
    caller_pd == sex_pdx::shell_ready::SHELL_PD_ID
        || sex_pdx::app_catalog::is_spindle(caller_pd)
        || sex_pdx::app_catalog::by_target(caller_pd)
            .is_some_and(|r| r.app == sex_pdx::app_catalog::App::Program)
}

fn handle_msg(
    m: sex_pdx::PdxMessage,
    client_refs: &mut u32,
    server: &mut UvcDriverServer,
    shared: Option<sex_pdx::usb_uvc::Shared>,
    frame_bank: Option<sex_pdx::usb_uvc::FrameBank>,
) {
    if m.type_id <= 1 {
        return;
    }
    let reply = match m.type_id {
        sex_pdx::usb_uvc::OP_LINK => {
            if m.caller_pd == sex_pdx::usb_auth::USB_PD { 0 } else { u64::MAX }
        }
        sex_pdx::usb_uvc::OP_CLIENT_START => {
            if !client_allowed(m.caller_pd) { u64::MAX } else {
                *client_refs = client_refs.saturating_add(1);
                log!("[sexuvc.client.start] caller={} refs={}", m.caller_pd, *client_refs);
                0
            }
        }
        sex_pdx::usb_uvc::OP_CLIENT_STOP => {
            if !client_allowed(m.caller_pd) { u64::MAX } else {
                *client_refs = client_refs.saturating_sub(1);
                if *client_refs == 0 && m.caller_pd > 16 {
                    server.grant_table.revoke(m.caller_pd);
                }
                log!("[sexuvc.client.stop] caller={} refs={}", m.caller_pd, *client_refs);
                0
            }
        }
        sex_pdx::usb_uvc::OP_CLIENT_SWITCH_CAM => {
            if !client_allowed(m.caller_pd) {
                u64::MAX
            } else if m.arg0 == u64::MAX {
                server.virtual_cam_active = true;
                log!("[sexuvc.camera.switch] mode=virtual name=\"{}\"", VIRTUAL_CAM_NAME);
                0
            } else {
                let slot = m.arg0 as usize;
                if let Some(s) = shared {
                    if slot < sex_pdx::usb_uvc::MAX_CAMERAS && s.camera_slot(slot).is_some() {
                        server.virtual_cam_active = false;
                        server.active_cam_slot = slot;
                        s.request_switch_camera(slot as u8);
                        log!("[sexuvc.camera.switch] mode=usb slot={}", slot);
                        0
                    } else {
                        1
                    }
                } else {
                    1
                }
            }
        }
        sex_pdx::usb_uvc::OP_CLIENT_3A_CONTROL => {
            if !client_allowed(m.caller_pd) {
                u64::MAX
            } else {
            match m.arg0 {
                0 => {
                    server.isp.set_collar_lease(m.arg1 != 0);
                    log!("[sexuvc.3a.collar] lease={}", (m.arg1 != 0) as u8);
                    0
                }
                1 => {
                    let mode = match m.arg1 {
                        0 => PrivacyShutterMode::Live,
                        1 => PrivacyShutterMode::SolidColor([0x14, 0x16, 0x1C, 0xFF]),
                        _ => PrivacyShutterMode::BlurredMask {
                            block_size: 16,
                            tint: [0x14, 0x16, 0x1C, 0xFF],
                            tint_alpha: 180,
                        },
                    };
                    server.isp.set_privacy_shutter(mode);
                    log!("[sexuvc.3a.shutter] mode={}", m.arg1);
                    0
                }
                2 => {
                    let mut cfg = server.isp.config();
                    cfg.target_luma = (m.arg1 as u8).clamp(16, 235);
                    server.isp = Isp3aController::new(cfg);
                    log!("[sexuvc.3a.ae] target_luma={}", cfg.target_luma);
                    0
                }
                3 => {
                    server.focus_pos = (m.arg1 & 0x3FF) as u16;
                    server.auto_focus = (m.arg1 >> 16) != 0;
                    log!("[sexuvc.3a.focus] pos={} auto={}", server.focus_pos, server.auto_focus as u8);
                    0
                }
                _ => u64::MAX,
            }
            }
        }
        sex_pdx::usb_uvc::OP_CLIENT_VIRTUAL_CAM => {
            if !client_allowed(m.caller_pd) {
                u64::MAX
            } else {
                server.virtual_cam_active = m.arg0 != 0;
                let req_w = ((m.arg1 & 0xFFFF) as usize).clamp(160, 640);
                let req_h = (((m.arg1 >> 16) & 0xFFFF) as usize).clamp(120, 480);
                let (fw, fh) = fit_yuy2_slot(req_w, req_h, sex_pdx::usb_uvc::FRAME_SLOT_BYTES);
                let w = fw as u16;
                let h = fh as u16;
                let fps = ((m.arg2 & 0xFFFF) as u16).clamp(1, 60);
                server.virtual_w = w;
                server.virtual_h = h;
                server.virtual_fps = fps;
                if server.virtual_cam_active {
                    let ok = server.push_virtual_frame(w, h, fps, frame_bank);
                    log!("[sexuvc.virtual_cam] active=1 {}x{}@{} ok={}", w, h, fps, ok as u8);
                } else {
                    if shared.and_then(|s| s.camera()).is_none() {
                        if let Some(bank) = frame_bank {
                            bank.set_inactive();
                        }
                    }
                    log!("[sexuvc.virtual_cam] active=0");
                }
                0
            }
        }
        _ => u64::MAX,
    };
    if m.caller_pd != 0 {
        let _ = sex_pdx::pdx_reply(m.caller_pd, reply);
    }
}

fn drain_inbox(
    client_refs: &mut u32,
    server: &mut UvcDriverServer,
    shared: Option<sex_pdx::usb_uvc::Shared>,
    frame_bank: Option<sex_pdx::usb_uvc::FrameBank>,
) {
    while let Some(m) = sex_pdx::pdx_try_listen_raw(0) {
        handle_msg(m, client_refs, server, shared, frame_bank);
    }
}

#[no_mangle]
pub extern "C" fn _start() -> ! {
    unsafe {
        ALLOCATOR.lock().init(core::ptr::addr_of_mut!(HEAP) as *mut u8, HEAP_BYTES);
    }
    log!("[sexuvc.start]");

    let mut server = UvcDriverServer::new();

    let shared = sex_pdx::memory_region_full_view(
        sex_pdx::usb_uvc::SLOT,
        sex_pdx::memory_region::QUERY_VIEW
            | sex_pdx::memory_region::READ
            | sex_pdx::memory_region::WRITE,
    )
    .ok()
    .filter(|v| v.length >= sex_pdx::usb_uvc::BYTES && v.virtual_address != 0)
    .map(|v| unsafe { sex_pdx::usb_uvc::Shared::at(v.virtual_address as *mut u8) });
    let frame_bank = sex_pdx::usb_uvc::FrameBank::open_writer();
    log!(
        "[sexuvc.transport] ok={} slot={} framebank={} virtual_cam=\"{}\"",
        shared.is_some() as u8,
        sex_pdx::usb_uvc::SLOT,
        frame_bank.is_some() as u8,
        server.virtual_cam.device_name()
    );

    let mut attached_gen: u32 = 0;
    let mut attached_fmt: Option<(u8, u16, u16)> = None;
    let mut client_refs: u32 = 0;
    let mut stream_engaged: bool = false;
    let mut pump = UsbFramePump::new();
    let mut chunk_buf = [0u8; sex_pdx::usb_uvc::MAX_CHUNK];

    // If no physical USB camera is present at boot (e.g. QEMU), keep a compact deterministic
    // SyntheticUvcDevice self-test so descriptors + UVC 1.5 reassembly are exercised without
    // churning multi-MiB frames on the fixed server heap, then drop boot-probe buffers.
    if shared.and_then(|s| s.camera()).is_none() {
        let mut synthetic = SyntheticUvcDevice::new(160, 120, 30);
        let descriptors = synthetic.binary_descriptors();

        if let Some(desc) = server.enumerate_device(&descriptors, 0x1d6b, 0x0002, "SexOS UVC Webcam") {
            if server.negotiate_probe_commit(0, &desc, 160, 120, 30) {
                for _ in 0..3 {
                    let packets = synthetic.next_frame_packets();
                    for pkt in &packets {
                        server.process_packet(pkt);
                    }
                }
            }
        }
        server.assembler = UvcStreamAssembler::new(2 * 1024 * 1024);
        server.assembler_15 = UvcFrameAssembler::new(UvcPixelFormat::Yuy2, 2 * 1024 * 1024);
    }

    loop {
        drain_inbox(&mut client_refs, &mut server, shared, frame_bank);
        let mut streaming = false;
        if server.virtual_cam_active {
            streaming = server.push_virtual_frame(server.virtual_w, server.virtual_h, server.virtual_fps, frame_bank);
        } else if let Some(s) = shared {
            match s.camera() {
                Some(cam) => {
                    if cam.generation != attached_gen {
                        attached_gen = cam.generation;
                        stream_engaged = false;
                        server.active_cam_slot = s.active_camera_slot();
                        let (max_w, max_h) = cam.max_dimensions();
                        log!(
                            "[sexuvc.usb.attached] cam_slot={} total={} vendor={:#06x} product={:#06x} max={}x{} formats={} max_payload={} control={} stream={}",
                            server.active_cam_slot, s.camera_count(), cam.vendor, cam.product, max_w, max_h, cam.format_count, cam.max_payload, cam.control_iface, cam.stream_iface
                        );
                        let fmt = pick_usb_format(&cam);
                        let w = if fmt.max_w > 0 { fmt.max_w } else { 1280 };
                        let h = if fmt.max_h > 0 { fmt.max_h } else { 720 };
                        pump.configure(cam.vendor, cam.product, w, h, fmt.kind, 30);
                        if server.grant_allows(0, w, h, 30) {
                            attached_fmt = Some((fmt.index, w, h));
                            if let Some(bank) = frame_bank {
                                bank.set_active(cam.vendor, cam.product, w, h, fmt.kind, 30);
                            }
                            log!(
                                "[sexuvc.ready] source=usb cam_slot={} format={} index={} width={} height={} fps=30 led=off",
                                server.active_cam_slot, fmt.kind_name(), fmt.index, w, h
                            );
                        } else {
                            attached_fmt = None;
                        }
                    }

                    if client_refs > 0 && !stream_engaged {
                        if let Some((fmt_index, w, h)) = attached_fmt {
                            log!("[sexuvc.stream.engage] cam_slot={} index={} {}x{}@30", server.active_cam_slot, fmt_index, w, h);
                            s.request_start(fmt_index, 1, 30, w, h);
                            stream_engaged = true;
                        }
                    } else if client_refs == 0 && stream_engaged {
                        log!("[sexuvc.stream.release] stopping UVC stream (led=off)");
                        s.request_stop();
                        pump.reset();
                        stream_engaged = false;
                    }

                    if stream_engaged {
                        let drained = pump.drain(s, frame_bank, &mut server, &mut chunk_buf);
                        streaming = drained || s.stream_state() != sex_pdx::usb_uvc::STATE_ERROR;
                    }
                }
                None if attached_gen != 0 => {
                    log!(
                        "[sexuvc.usb.detached] frames={} dropped={}",
                        pump.frames_received, pump.frames_dropped
                    );
                    attached_gen = 0;
                    attached_fmt = None;
                    stream_engaged = false;
                    pump.reset();
                    if let Some(bank) = frame_bank {
                        bank.set_inactive();
                    }
                }
                None => {}
            }
        }
        if streaming {
            let _ = sex_pdx::sys_wait_self_ticks(1);
        } else {
            let msg = sex_pdx::pdx_listen_raw(0);
            handle_msg(msg, &mut client_refs, &mut server, shared, frame_bank);
        }
    }
}
