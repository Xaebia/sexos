// SPDX-License-Identifier: GPL-3.0-only
//! AMD Radeon display engine (DCN): first boot receipt (slice A2).
//!
//! BOOT leases Display the first `AMD_REGISTERS` bytes of the Radeon's register
//! BAR. This reads what firmware (UEFI GOP) lit, without changing it: the chip,
//! every lit OTG's timing and the HUBP surface feeding it, where VRAM or the
//! APU's carve-out sits in the display's address space, and on an APU the panel's
//! DisplayPort capabilities and EDID over AUX channel 0 (the eDP panel on every
//! Ryzen laptop board in the plan). The receipt is what a Ryzen laptop's first
//! boot reads to plan takeover (A3); the register logic is `sex-gpu-amd`,
//! host-tested against a simulated DCN.

use sex_gpu_amd::{aux, hpd, mst, readout, refresh, vbios, Mmio};

/// The eDP panel's EDID vertical range (Hz), read by the receipt.
static mut PANEL_RANGE: Option<(u8, u8)> = None;
use sex_pdx::{display_frames as df, memory_region as m};

struct Bar { va: u64, len: u64 }
impl Mmio for Bar {
    fn read(&mut self, off: u32) -> u32 {
        if off as u64 + 4 > self.len { return 0; }
        unsafe { ((self.va + off as u64) as *const u32).read_volatile() }
    }
    fn write(&mut self, off: u32, v: u32) {
        if off as u64 + 4 > self.len { return; }
        unsafe { ((self.va + off as u64) as *mut u32).write_volatile(v) }
    }
}
impl sex_gpu_amd::atom::Host for Bar {
    fn delay_us(&mut self, us: u32) { delay_us(us) }
    fn register_dwords(&self) -> u32 { (self.len / 4) as u32 }
}

/// Wait about `us` microseconds: whole milliseconds sleep on the timer, the
/// rest spins against the 1 ms tick (as Intel's path does).
fn delay_us(us: u32) {
    if us >= 1000 { let _ = sex_pdx::sys_wait_self_ticks(us.div_ceil(1000) as u64); return; }
    let t0 = sex_pdx::get_ticks();
    for i in 0..us.saturating_mul(400) { core::hint::spin_loop(); if i % 4096 == 0 && sex_pdx::get_ticks() > t0 + 1 { break; } }
}

/// Print the receipt. Returns false when no known AMD display engine was leased.
pub fn report() -> bool {
    let Ok(id) = sex_pdx::device_identity(df::AMD_SLOT) else { return false };
    let Some(asic) = sex_gpu_amd::identify(id.vendor as u16, id.product as u16) else {
        sex_pdx::serial_record!("[display.amd] device={:04x} known=0 picture=firmware", id.product);
        return false;
    };
    let Ok(view) = sex_pdx::memory_region_full_view(df::AMD_SLOT, m::QUERY_VIEW | m::READ | m::WRITE) else {
        sex_pdx::serial_record!("[display.amd] device={:04x} view=0", id.product);
        return false;
    };
    let mut bar = Bar { va: view.virtual_address, len: view.length };
    sex_pdx::serial_record!("[display.amd.chip] device={:04x} name={} dcn={}.{}.{} apu={} otgs={} pipes={} auxes={} confirmed={}",
        asic.device, asic.name, asic.dcn.0, asic.dcn.1, asic.dcn.2, asic.apu as u8, asic.otgs, asic.pipes, asic.auxes, asic.confirmed as u8);
    let fb = readout::read_aperture(&mut bar, &asic);
    let mut lit = 0;
    let mut heads = [None; 6];
    readout::for_each_head(&mut bar, &asic, |h| {
        lit += 1;
        let o = h.otg;
        let (hh, vv) = (o.h().unwrap_or([0; 4]), o.v().unwrap_or([0; 4]));
        sex_pdx::serial_record!("[display.amd.otg] otg={} h={},{},{},{} v={},{},{},{} flags={:#x} frame={}",
            o.otg, hh[0], hh[1], hh[2], hh[3], vv[0], vv[1], vv[2], vv[3], o.flags, o.frame_count);
        match h.hubp {
            Some(p) => sex_pdx::serial_record!("[display.amd.surface] otg={} pipe={} format={:?} linear={} linear_xrgb={} stride={} at={},{} size={}x{} address={:#x} vram_offset={:#x}",
                o.otg, p.pipe, p.format, p.linear as u8, p.linear_xrgb() as u8, p.stride_bytes(), p.x, p.y, p.width, p.height, p.address,
                fb.vram_offset(p.address).unwrap_or(u64::MAX)),
            None => sex_pdx::serial_record!("[display.amd.surface] otg={} pipe=none", o.otg),
        }
        if (lit as usize) <= heads.len() { heads[lit as usize - 1] = Some((o.otg, o.h.total_minus_1 + 1, o.v.total_minus_1 + 1)); }
    });
    for (otg, ht, vt) in heads.iter().flatten().copied() {
        let d = refresh::read_dto(&mut bar, otg);
        let odm = refresh::odm_segments(&mut bar, otg);
        let khz = d.pixel_khz().map_or(0, |k| k * odm);
        sex_pdx::serial_record!("[display.amd.clock] otg={} dp_dto={} phase={} modulo={} odm={} pixel_khz={} refresh_mhz={}",
            otg, d.enabled as u8, d.phase, d.modulo, odm, khz, refresh::refresh_mhz(khz, ht, vt));
    }
    sex_pdx::serial_record!("[display.amd.aperture] base={:#x} top={:#x} offset={:#x}", fb.base, fb.top, fb.offset);
    if asic.apu {
        match aux::caps(&mut bar, 0) {
            Ok(c) => sex_pdx::serial_record!("[display.amd.dpcd] aux=0 rev={:#x} max_link_khz={} lanes={} psr={:#x} edp_rev={:#x}",
                c.rev, c.max_link_khz, c.max_lanes, c.psr, c.edp_rev),
            Err(e) => sex_pdx::serial_record!("[display.amd.dpcd] aux=0 error={:?}", e),
        }
        let mut edid = [0u8; 256];
        match aux::read_edid(&mut bar, 0, &mut edid) {
            Ok(len) => {
                let (w, h) = sex_pdx::display_boot::edid_size_mm(&edid[..len]).unwrap_or((0, 0));
                let range = refresh::edid_vertical_range(&edid[..len]);
                unsafe { PANEL_RANGE = range; }
                sex_pdx::serial_record!("[display.amd.edid.range] aux=0 vertical_hz={}..{}", range.map_or(0, |r| r.0), range.map_or(0, |r| r.1));
                let id = u16::from_be_bytes([edid[8], edid[9]]);
                let l = |s: u16| (b'A' - 1 + (s & 0x1f) as u8) as char;
                sex_pdx::serial_record!("[display.amd.edid] aux=0 bytes={} vendor={}{}{} product={:#06x} size_mm={}x{} dtd={:02x?}",
                    len, l(id >> 10), l(id >> 5), l(id), u16::from_le_bytes([edid[10], edid[11]]), w, h, &edid[54..72]);
            }
            Err(e) => sex_pdx::serial_record!("[display.amd.edid] aux=0 error={:?}", e),
        }
        backlight_receipt(&mut bar, &asic);
    }
    wiring(&mut bar);
    sex_pdx::serial_record!("[display.amd] device={:04x} otgs_lit={} registers={} writes={}",
        id.product, lit, view.length, if asic.apu { "aux_hpd_enable" } else { "hpd_enable" });
    true
}

/// The board's connectors from the VBIOS copy BOOT granted (slice A4), what is
/// plugged into each, and a DisplayPort monitor's capabilities and EDID.
struct Wired { paths: [vbios::Path; 8], count: usize, watch: hpd::Watch }
static mut WIRED: Option<Wired> = None;

fn wiring(bar: &mut Bar) {
    let Ok(view) = sex_pdx::memory_region_full_view(df::AMD_VBIOS_SLOT, m::QUERY_VIEW | m::READ) else {
        sex_pdx::serial_record!("[display.amd.vbios] present=0");
        return;
    };
    let image = unsafe { core::slice::from_raw_parts(view.virtual_address as *const u8, view.length as usize) };
    let rom = match vbios::Rom::parse(image) {
        Ok(r) => r,
        Err(e) => { sex_pdx::serial_record!("[display.amd.vbios] present=1 error={:?}", e); return; }
    };
    let mut paths = [vbios::Path::EMPTY; 8];
    let count = match rom.wiring(sex_gpu_amd::regs::SEG2, &mut paths) {
        Ok(n) => n,
        Err(e) => { sex_pdx::serial_record!("[display.amd.vbios] present=1 paths_error={:?}", e); return; }
    };
    sex_pdx::serial_record!("[display.amd.vbios] present=1 bytes={} paths={} lcd_info={}", view.length, count, rom.has_lcd_info() as u8);
    // The command tables a CPU-side modeset runs (Linux sends these to DMUB on DCN 3.5,
    // whose firmware may or may not rely on the ROM's own bytecode): their sizes on
    // the real board say whether the interpreter has code to run.
    let (cmds, data) = rom.master_tables();
    let interp = sex_gpu_amd::atom::Interpreter::new(image, cmds, data);
    use sex_gpu_amd::atom::table as t;
    for idx in [t::DIGX_ENCODER_CONTROL, t::SET_PIXEL_CLOCK, t::ENABLE_DISP_POWER_GATING, t::BLANK_CRTC, t::ENABLE_CRTC,
        t::SELECT_CRTC_SOURCE, t::SET_DCE_CLOCK, t::DIG1_TRANSMITTER_CONTROL, t::PROCESS_AUX_CHANNEL_TRANSACTION] {
        match interp.table(idx) {
            Ok((at, frev, crev)) => {
                let size = image.get(at..at + 2).map_or(0, |b| u16::from_le_bytes([b[0], b[1]]));
                let (ws, ps) = (image.get(at + 4).copied().unwrap_or(0), image.get(at + 5).copied().unwrap_or(0));
                sex_pdx::serial_record!("[display.amd.vbios.table] index={} rev={}.{} offset={:#x} bytes={} ws={} ps={}", idx, frev, crev, at, size, ws, ps & 0x7F);
            }
            Err(e) => sex_pdx::serial_record!("[display.amd.vbios.table] index={} error={:?}", idx, e),
        }
    }
    let mut blocks = [0u8; 8];
    let mut nb = 0;
    for p in &paths[..count] {
        if let Some(b) = p.hpd { blocks[nb] = b; nb += 1; }
    }
    let watch = hpd::Watch::new(bar, &blocks[..nb]);
    for (i, p) in paths[..count].iter().enumerate() {
        let plugged = p.hpd.map_or(false, |b| watch.level & 1 << b != 0);
        sex_pdx::serial_record!("[display.amd.connector] index={} kind={} object={:#06x} encoder={:#06x} phy={} hpd={} hpd_pin={:#x} aux={} ddc_pin={:#x} panel={} backlight={} usb_c={} plugged={}",
            i, p.connector.name(), p.object, p.encoder, p.transmitter.map_or('-', |t| (b'A' + t) as char),
            p.hpd.map_or(-1, |b| b as i32), p.hpd_pin.unwrap_or(0), p.ddc.map_or(-1, |d| d as i32), p.ddc_pin.unwrap_or(0),
            p.is_panel() as u8, p.backlight as u8, p.usb_c as u8, plugged as u8);
        if plugged && !p.is_panel() { sink(bar, i, p); }
    }
    unsafe { WIRED = Some(Wired { paths, count, watch }); }
}

/// A plugged external sink: a DisplayPort monitor's DPCD and EDID over its
/// AUX line; an HDMI sink's EDID over its DDC line through DC's I2C engine
/// (that writes engine registers, so only with [`MODESET`]).
fn sink(bar: &mut Bar, index: usize, p: &vbios::Path) {
    let Some(ch) = p.ddc.map(|d| d as u32) else { return };
    if p.connector == vbios::Connector::Hdmi {
        if !MODESET {
            sex_pdx::serial_record!("[display.amd.sink] index={} kind={} edid=ddc_gated_by_modeset", index, p.connector.name());
            return;
        }
        let mut edid = [0u8; EDID_BYTES];
        match ddc::read_edid(bar, ddc::Line { line: ch, crystal_khz: CRYSTAL_KHZ }, &mut edid) {
            Ok(len) => {
                let id = u16::from_be_bytes([edid[8], edid[9]]);
                let l = |s: u16| (b'A' - 1 + (s & 0x1f) as u8) as char;
                let caps = infoframe::parse_cta(&edid[..len]);
                sex_pdx::serial_record!("[display.amd.sink.edid] index={} ddc={} bytes={} vendor={}{}{} product={:#06x} hdmi={} scdc={} lte_340_scramble={} qs={}",
                    index, ch, len, l(id >> 10), l(id >> 5), l(id), u16::from_le_bytes([edid[10], edid[11]]), caps.is_hdmi as u8,
                    caps.scdc_present as u8, caps.lte_340_scramble as u8, caps.qs as u8);
            }
            Err(e) => sex_pdx::serial_record!("[display.amd.sink.edid] index={} ddc={} error={:?}", index, ch, e),
        }
        return;
    }
    if p.connector != vbios::Connector::DisplayPort {
        sex_pdx::serial_record!("[display.amd.sink] index={} kind={} edid=not_read", index, p.connector.name());
        return;
    }
    match aux::caps(bar, ch) {
        Ok(c) => sex_pdx::serial_record!("[display.amd.sink] index={} aux={} rev={:#x} max_link_khz={} lanes={}", index, ch, c.rev, c.max_link_khz, c.max_lanes),
        Err(e) => sex_pdx::serial_record!("[display.amd.sink] index={} aux={} error={:?}", index, ch, e),
    }
    let mut edid = [0u8; 256];
    if let Ok(len) = aux::read_edid(bar, ch, &mut edid) {
        let id = u16::from_be_bytes([edid[8], edid[9]]);
        let l = |s: u16| (b'A' - 1 + (s & 0x1f) as u8) as char;
        sex_pdx::serial_record!("[display.amd.sink.edid] index={} bytes={} vendor={}{}{} product={:#06x}", index, len, l(id >> 10), l(id >> 5), l(id), u16::from_le_bytes([edid[10], edid[11]]));
    }
}

/// Hotplug change observed on an AMD external connector (HDMI, DisplayPort, DP-MST, or USB-C DP).
#[derive(Clone, Copy)]
pub struct HotplugEvent {
    pub index: usize,
    pub mst_sink_port: Option<u8>,
    pub plugged: bool,
    pub width: u32,
    pub height: u32,
    pub refresh_mhz: u32,
    pub usb_c: bool,
}

static mut MST_CHANNELS: [Option<mst::MstChannelStateMachine>; 8] = [None, None, None, None, None, None, None, None];

fn read_sink_edid(bar: &mut Bar, p: &vbios::Path, edid: &mut [u8; EDID_BYTES]) -> Option<usize> {
    let ch = p.ddc? as u32;
    if p.connector == vbios::Connector::Hdmi {
        if !MODESET { return None; }
        ddc::read_edid(bar, ddc::Line { line: ch, crystal_khz: CRYSTAL_KHZ }, edid).ok()
    } else if p.connector == vbios::Connector::DisplayPort {
        let dp_buf: &mut [u8; 256] = (&mut edid[..256]).try_into().unwrap();
        aux::read_edid(bar, ch, dp_buf).ok()
    } else {
        None
    }
}

fn read_dp_link_caps(bar: &mut Bar, ch: u32) -> (u32, u8) {
    let mut caps = [0u8; 4];
    if aux::dpcd_read(bar, ch, 0, &mut caps).is_ok() {
        let rate_khz = if caps[1] != 0 {
            (caps[1] as u32 * 27_000).clamp(162_000, 810_000)
        } else {
            540_000
        };
        let lanes = (caps[2] & 0x1F).clamp(1, 4);
        (rate_khz, lanes)
    } else {
        (540_000, 4)
    }
}

/// Called about once a second: report connectors plugged or unplugged since (including DP-MST hubs).
pub fn poll_hotplug() -> [Option<HotplugEvent>; 4] {
    let mut events = [None; 4];
    let Some(w) = (unsafe { (*core::ptr::addr_of_mut!(WIRED)).as_mut() }) else { return events };
    let Ok(view) = sex_pdx::memory_region_full_view(df::AMD_SLOT, m::QUERY_VIEW | m::READ | m::WRITE) else { return events };
    let mut bar = Bar { va: view.virtual_address, len: view.length };
    let (on, off) = w.watch.poll(&mut bar);
    let mut out = 0usize;
    let mst_ch = unsafe { &mut *core::ptr::addr_of_mut!(MST_CHANNELS) };

    // Poll downstream MST CONNECTION_STATUS_NOTIFY on already-active DisplayPort MST hubs.
    for i in 0..w.count.min(mst_ch.len()) {
        let p = w.paths[i];
        let Some(b) = p.hpd else { continue };
        if p.is_panel() || (w.watch.level & (1 << b)) == 0 || (on & (1 << b)) != 0 { continue; }
        let Some(sm) = mst_ch[i].as_mut() else { continue };
        if sm.mode != mst::PortMode::Mst { continue; }
        let Some(ch) = p.ddc.map(|d| d as u32) else { continue };
        if let Ok(Some(csn)) = mst::poll_connection_status_notify(&mut bar, ch) {
            if !csn.ddps {
                let _ = sm.on_sink_unplug(&mut bar, csn.port_number);
                sex_pdx::serial_record!("[display.amd.mst.csn] index={} aux={} sink_port={} plugged=0 active_streams={} used_slots={}",
                    i, ch, csn.port_number, sm.vcpi.active_count(), sm.vcpi.used_slots());
                if out < events.len() {
                    events[out] = Some(HotplugEvent {
                        index: i,
                        mst_sink_port: Some(csn.port_number),
                        plugged: false,
                        width: 0,
                        height: 0,
                        refresh_mhz: 60_000,
                        usb_c: p.usb_c,
                    });
                    out += 1;
                }
            }
        }
    }

    if on | off == 0 { return events; }
    for i in 0..w.count {
        let p = w.paths[i];
        let Some(b) = p.hpd else { continue };
        if (on | off) & 1 << b == 0 { continue; }
        let plugged = on & 1 << b != 0;
        let (mut width, mut height, mut refresh_mhz) = (1920u32, 1080u32, 60_000u32);
        if plugged && !p.is_panel() {
            if (p.connector == vbios::Connector::DisplayPort || p.connector == vbios::Connector::UsbC) && i < mst_ch.len() {
                if let Some(ch) = p.ddc.map(|d| d as u32) {
                    let dig = p.transmitter.unwrap_or(1) as u32;
                    let sm = mst_ch[i].get_or_insert_with(|| mst::MstChannelStateMachine::new(ch, dig));
                    let (link_khz, link_lanes) = read_dp_link_caps(&mut bar, ch);
                    let mst_sinks = sm.on_plug(&mut bar, link_khz, link_lanes, &[1, 2, 3], 148_500).unwrap_or(0);
                    if sm.mode == mst::PortMode::Mst && mst_sinks > 0 {
                        // Note: VCPI topology tracks up to MAX_MST_STREAMS (4) MST sinks,
                        // while MODESET currently attaches one External hardware scanout slot.
                        sex_pdx::serial_record!("[display.amd.mst] index={} aux={} mst=1 sinks={} used_slots={} orphaned={}",
                            i, ch, mst_sinks, sm.vcpi.used_slots(), sm.orphaned_pipes());
                        let mut entries = [mst::VcpiEntry::EMPTY; mst::MAX_MST_STREAMS];
                        let mut ec = 0usize;
                        for e in sm.vcpi.entries() {
                            if ec < entries.len() { entries[ec] = *e; ec += 1; }
                        }
                        for entry in entries[..ec].iter() {
                            let mut edid = [0u8; 256];
                            let mut seq = 0u8;
                            let (mut sw, mut sh, mut srefresh) = (1920u32, 1080u32, 60_000u32);
                            if let Ok(len) = mst::remote_i2c_read_edid(&mut bar, ch, entry.rad, entry.port_number, &mut edid, &mut seq) {
                                if let Some(mode) = wire::choose(&edid[..len], None) {
                                    sw = mode.timing.h_active;
                                    sh = mode.timing.v_active;
                                    srefresh = mode.timing.refresh_mhz().max(60_000);
                                }
                            }
                            if out < events.len() {
                                events[out] = Some(HotplugEvent {
                                    index: i,
                                    mst_sink_port: Some(entry.port_number),
                                    plugged: true,
                                    width: sw,
                                    height: sh,
                                    refresh_mhz: srefresh,
                                    usb_c: p.usb_c,
                                });
                                out += 1;
                            }
                        }
                        if MODESET {
                            if let Some(amd) = unsafe { (*core::ptr::addr_of_mut!(crate::AMD)).as_mut() } {
                                amd.attach_external(i, &p);
                            }
                        }
                        continue;
                    }
                }
            }
            sink(&mut bar, i, &p);
            let mut edid = [0u8; EDID_BYTES];
            if let Some(len) = read_sink_edid(&mut bar, &p, &mut edid) {
                if let Some(mode) = wire::choose(&edid[..len], None) {
                    width = mode.timing.h_active;
                    height = mode.timing.v_active;
                    refresh_mhz = mode.timing.refresh_mhz().max(60_000);
                }
            }
        } else if !plugged && !p.is_panel() && i < mst_ch.len() {
            if let Some(sm) = mst_ch[i].as_mut() {
                if sm.mode == mst::PortMode::Mst {
                    let mut entries = [mst::VcpiEntry::EMPTY; mst::MAX_MST_STREAMS];
                    let mut ec = 0usize;
                    for e in sm.vcpi.entries() {
                        if ec < entries.len() { entries[ec] = *e; ec += 1; }
                    }
                    sm.on_unplug(&mut bar);
                    sex_pdx::serial_record!("[display.amd.mst.off] index={} freed_streams={} used_slots={} orphaned={}",
                        i, ec, sm.vcpi.used_slots(), sm.orphaned_pipes());
                    for entry in entries[..ec].iter() {
                        if out < events.len() {
                            events[out] = Some(HotplugEvent {
                                index: i,
                                mst_sink_port: Some(entry.port_number),
                                plugged: false,
                                width: 0,
                                height: 0,
                                refresh_mhz: 60_000,
                                usb_c: p.usb_c,
                            });
                            out += 1;
                        }
                    }
                } else {
                    sm.on_unplug(&mut bar);
                }
            }
        }
        sex_pdx::serial_record!("[display.amd.hotplug] index={} kind={} usb_c={} plugged={} width={} height={} refresh_mhz={}",
            i, p.connector.name(), p.usb_c as u8, plugged as u8, width, height, refresh_mhz);
        if MODESET && !p.is_panel() {
            if let Some(amd) = unsafe { (*core::ptr::addr_of_mut!(crate::AMD)).as_mut() } {
                if plugged { amd.attach_external(i, &p); } else { amd.unplugged(i); }
            }
        }
        if !p.is_panel() && out < events.len() {
            events[out] = Some(HotplugEvent { index: i, mst_sink_port: None, plugged, width, height, refresh_mhz, usb_c: p.usb_c });
            out += 1;
        }
    }
    events
}

use sex_gpu_amd::cmdtable::Bios;
use sex_gpu_amd::modeset::{self, Clocks, Ctx, Hdmi, Lit, Panel, Request};
use sex_gpu_amd::pipe::Template;
use sex_gpu_amd::scanout::{self, Placement};
use sex_gpu_amd::takeover::{Chain, Cursor};
use sex_gpu_amd::wire::{self, Mirror, Scanout};
use sex_gpu_amd::{audio, ddc, infoframe, Asic};

/// Native takeover (own flipped buffers and cursor plane in the carve-out) on a
/// Ryzen APU. Off until the ASUS TUF A14's first `[display.amd.*]` receipt and
/// `[boot.display.amd_scanout]` line are checked; `report()` always runs.
pub const TAKEOVER: bool = false;

/// Native modesets (slice A5d), a second gate inside [`TAKEOVER`]: the panel
/// is set to its EDID's preferred mode when firmware runs another timing
/// (seamless otherwise), and a plugged external sink is lit in clone mode on
/// the next free pipe, scanning Display's own buffers. Off until the A14's
/// takeover receipt is checked; every guess it rests on is in
/// docs/handoff/ledger/2026-12-06-amd-display-a5d-wire.md.
pub const MODESET: bool = false;
/// MPC's segment base (IP discovery is not leased to Display; ledger G2).
const SEG3: u32 = sex_gpu_amd::dcn35::SEG3_GUESS;
/// The VBIOS crystal, only used if firmware left the I2C timebase divider at 0 (ledger G5).
const CRYSTAL_KHZ: u32 = 48_000;
/// EDID bytes read over DDC: the base block and up to three extensions.
const EDID_BYTES: usize = 512;

/// The audio a clone head carries, for the serial log.
fn audio_note(a: Option<&audio::Stream>) -> &'static str {
    match a { Some(a) if a.signal.is_dp() => "dp", Some(_) => "hdmi", None => "none" }
}

/// An external head lit in extended or mirror mode.
#[derive(Clone, Copy)]
struct External {
    index: usize,
    lit: Lit,
    mirror: Mirror,
    shown: bool,
    audio: Option<audio::Stream>,
    width: u32,
    height: u32,
    stride_px: u32,
    is_mirror: bool,
}

/// Register reads a single wait may spend before sleeping a tick.
const LATCH_READS: u32 = 64;
/// Ticks (1 ms) a flip may take to latch before Display falls back to firmware.
const LATCH_TICKS: u32 = 200;
/// The takeover's own wait spins (once, at boot).
const TAKE_READS: u32 = 400_000;

pub struct Amd {
    bar: Bar,
    asic: Asic,
    chain: Chain,
    cursor: Option<Cursor>,
    cursor_scale: usize,
    va: u64,
    place: Placement,
    height: usize,
    width: usize,
    /// Rows the back buffer lacks: what the last flip changed on the front.
    behind: (usize, usize),
    /// Refresh control: firmware's raster and pixel clock, the total running now.
    rate: Option<Rate>,
    /// The external head, when MODESET lit one.
    external: Option<External>,
    sec_cursor: Option<Cursor>,
    /// The eDP panel's PWM backlight (slice A6), when its path is PWM.
    backlight: Option<Backlight>,
}

#[derive(Clone, Copy)]
struct Rate { pixel_khz: u32, htotal: u32, boot_vtotal: u32, vtotal: u32, saved: refresh::Saved }

/// Write back cache lines: DCN reads the carve-out without snooping CPU caches.
fn flush(start: u64, bytes: u64) {
    let mut line = start & !63;
    while line < start + bytes {
        #[cfg(target_arch = "x86_64")]
        unsafe { core::arch::asm!("clflush [{}]", in(reg) line, options(nostack, preserves_flags)); }
        line += 64;
    }
    #[cfg(target_arch = "x86_64")]
    unsafe { core::arch::asm!("mfence", options(nostack, preserves_flags)); }
}

/// Repoint firmware's head at Display's own two buffers in the carve-out. The
/// boot picture is copied into both first, so the switch shows no change.
pub fn take_over(width: u32, height: u32, boot_fb: u64, boot_pitch_px: u32) -> Result<Amd, &'static str> {
    let id = sex_pdx::device_identity(df::AMD_SLOT).map_err(|_| "no_lease")?;
    let asic = sex_gpu_amd::identify(id.vendor as u16, id.product as u16).ok_or("not_supported")?;
    if !asic.apu { return Err("not_apu"); }
    let regs = sex_pdx::memory_region_full_view(df::AMD_SLOT, m::QUERY_VIEW | m::READ | m::WRITE).map_err(|_| "no_registers")?;
    let info = sex_pdx::memory_region_info(df::AMD_SCANOUT_SLOT).map_err(|_| "no_scanout")?;
    if info.region_id != df::AMD_SCANOUT_REGION_ID { return Err("scanout_region"); }
    let so = sex_pdx::memory_region_full_view(df::AMD_SCANOUT_SLOT, info.rights).map_err(|_| "no_scanout_view")?;
    let physical = so.dma_address.ok_or("scanout_address")?;
    let mut bar = Bar { va: regs.virtual_address, len: regs.length };
    let ap = readout::read_aperture(&mut bar, &asic);
    let pitch = boot_pitch_px as u64 * 4;
    let place = Placement::from_region(&ap, physical, so.length, width as u64, height as u64, pitch).ok_or("placement")?;
    let (w, h, stride) = (width as usize, height as usize, place.stride as usize);
    // Refuse before writing a byte if firmware's surface lies under our frames or cursor.
    let span = place.stride * height as u64;
    sex_gpu_amd::takeover::precheck(&mut bar, &asic, width, height, place.stride as u32,
        &[(place.display_at(0), span), (place.display_at(1), span), (place.display_at(2), scanout::CURSOR_BYTES)]).map_err(|r| r.name())?;
    for buffer in 0..2u64 {
        let base = so.virtual_address + place.offset(buffer);
        for y in 0..h {
            unsafe {
                core::ptr::copy_nonoverlapping((boot_fb + (y * boot_pitch_px as usize * 4) as u64) as *const u32,
                    (base + (y * stride) as u64) as *mut u32, w);
            }
        }
        flush(base, place.stride * height as u64);
    }
    unsafe { core::ptr::write_bytes((so.virtual_address + place.cursor) as *mut u8, 0, scanout::CURSOR_BYTES as usize); }
    flush(so.virtual_address + place.cursor, scanout::CURSOR_BYTES);
    let buffers = [place.display_at(0), place.display_at(1)];
    let chain = Chain::take(&mut bar, &asic, width, height, buffers, place.stride as u32, TAKE_READS).map_err(|r| r.name())?;
    let cursor = Cursor::new(&mut bar, &asic, &chain, 64, place.display_at(2));
    sex_pdx::serial_record!("[display.amd.takeover] takeover=1 otg={} pipes={} width={} height={} stride={} buffers={:#x},{:#x} firmware_surface={:#x} cursor_plane={} source=boot_copy modeset=0",
        chain.otg, chain.pipes.iter().flatten().count(), width, height, place.stride, buffers[0], buffers[1], chain.firmware, cursor.is_some() as u8);
    let mut amd = Amd { bar, asic, chain, cursor, cursor_scale: 0, va: so.virtual_address, place, height: h, width: w, behind: (0, 0), rate: None, external: None, sec_cursor: None, backlight: None };
    let o = readout::read_otg(&mut amd.bar, &asic, amd.chain.otg);
    let (htotal, vtotal) = (o.h.total_minus_1 + 1, o.v.total_minus_1 + 1);
    let saved = refresh::save(&mut amd.bar, &asic, amd.chain.otg);
    amd.rate = refresh::stream_pixel_khz(&mut amd.bar, &asic, amd.chain.otg)
        .map(|pixel_khz| Rate { pixel_khz, htotal, boot_vtotal: vtotal, vtotal, saved });
    if let Some(r) = amd.rate {
        // Variable refresh needs the panel to ignore the stream's MSA timing.
        let mut cap = [0u8; 1];
        let msa = aux::dpcd_read(&mut amd.bar, 0, refresh::DPCD_DOWN_STREAM_PORT_COUNT, &mut cap).is_ok() && cap[0] & refresh::MSA_TIMING_PAR_IGNORED != 0;
        if msa {
            let mut ds = [0u8; 1];
            if aux::dpcd_read(&mut amd.bar, 0, refresh::DPCD_DOWNSPREAD_CTRL, &mut ds).is_ok() {
                let _ = aux::dpcd_write(&mut amd.bar, 0, refresh::DPCD_DOWNSPREAD_CTRL, &[ds[0] | refresh::MSA_TIMING_PAR_IGNORE_EN]);
            }
        } else { amd.rate = None; }
        sex_pdx::serial_record!("[display.amd.refresh.boot] otg={} pixel_khz={} htotal={} vtotal={} refresh_mhz={} msa_ignore={} range={:?}",
            amd.chain.otg, r.pixel_khz, htotal, vtotal, refresh::refresh_mhz(r.pixel_khz, htotal, vtotal), msa as u8, unsafe { PANEL_RANGE });
    }
    // The panel's fastest rate: firmware's own timing on every panel seen so far.
    if amd.rate.is_some() { let _ = amd.set_refresh(0); }
    if MODESET { amd.panel_mode(); }
    amd.backlight = backlight_take(&mut amd.bar, &amd.asic);
    Ok(amd)
}

/// The VBIOS copy BOOT granted and the board's paths (from `wiring`).
fn rom_image() -> Option<&'static [u8]> {
    let view = sex_pdx::memory_region_full_view(df::AMD_VBIOS_SLOT, m::QUERY_VIEW | m::READ).ok()?;
    Some(unsafe { core::slice::from_raw_parts(view.virtual_address as *const u8, view.length as usize) })
}
fn wired_path(pred: impl Fn(&vbios::Path) -> bool) -> Option<(usize, vbios::Path)> {
    let w = unsafe { (*core::ptr::addr_of!(WIRED)).as_ref() }?;
    w.paths[..w.count].iter().copied().enumerate().find(|(_, p)| pred(p))
}

impl Amd {
    fn buffer(&self, index: usize) -> u64 { self.va + self.place.offset(index as u64) }
    /// Pixels per row of the scanout buffers.
    pub fn pitch(&self) -> usize { self.place.stride as usize / 4 }
    pub fn front_address(&self) -> u64 { self.buffer(self.chain.front) }

    /// The buffer the next publication writes, brought up to date with the
    /// front where the last flip changed it. Waits (bounded) for that flip.
    pub fn back(&mut self) -> Result<u64, &'static str> {
        // In extended dual-head mode, primary scans buffer 0 and buffer 1 holds the secondary output.
        if self.external.is_some_and(|e| e.shown && !e.is_mirror) {
            if self.chain.front != 0 {
                let mut back = Err("flip_never_latched");
                for _ in 0..LATCH_TICKS {
                    if let Ok(b) = self.chain.back(&mut self.bar, &self.asic, LATCH_READS) { back = Ok(b); break; }
                    let _ = sex_pdx::sys_wait_self_ticks(1);
                }
                let _ = back?;
                let bytes = (self.place.stride * self.height as u64) as usize;
                unsafe { core::ptr::copy_nonoverlapping(self.buffer(1) as *const u8, self.buffer(0) as *mut u8, bytes); }
                flush(self.buffer(0), bytes as u64);
                self.chain.flip(&mut self.bar, &self.asic).map_err(|_| "flip")?;
                self.behind = (0, 0);
            }
            return Ok(self.buffer(0));
        }
        let mut back = Err("flip_never_latched");
        for _ in 0..LATCH_TICKS {
            if let Ok(b) = self.chain.back(&mut self.bar, &self.asic, LATCH_READS) { back = Ok(b); break; }
            let _ = sex_pdx::sys_wait_self_ticks(1);
        }
        let back = back?;
        if let Some(ext) = self.external.filter(|e| e.shown) {
            // The clone head must have left the back buffer too (bounded: never blocks the panel).
            let _ = ext.mirror.wait(&mut self.bar, &self.asic, LATCH_READS);
        }
        let (first, end) = self.behind;
        if end > first {
            let row = self.place.stride;
            let (from, to) = (self.buffer(1 - back) + first as u64 * row, self.buffer(back) + first as u64 * row);
            unsafe { core::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, ((end - first) as u64 * row) as usize); }
            flush(to, (end - first) as u64 * row);
            self.behind = (0, 0);
        }
        Ok(self.buffer(back))
    }

    /// Rows `first..end` of the back buffer are drawn: flush and flip at vsync.
    pub fn present(&mut self, first: usize, end: usize) -> Result<(), &'static str> {
        if self.external.is_some_and(|e| e.shown && !e.is_mirror) {
            let end = end.min(self.height);
            if end > first { flush(self.buffer(0) + first as u64 * self.place.stride, (end - first) as u64 * self.place.stride); }
            self.behind = (0, 0);
            return Ok(());
        }
        let back = 1 - self.chain.front;
        let end = end.min(self.height);
        if end > first { flush(self.buffer(back) + first as u64 * self.place.stride, (end - first) as u64 * self.place.stride); }
        self.chain.flip(&mut self.bar, &self.asic).map_err(|_| "flip")?;
        if let Some(ext) = self.external.filter(|e| e.shown && e.is_mirror) {
            let _ = ext.mirror.flip(&mut self.bar, &self.asic, self.chain.buffers[self.chain.front]);
        }
        self.behind = (first, end);
        let n = self.chain.flips;
        if n <= 4 || n % 256 == 0 {
            sex_pdx::serial_record!("[display.amd.flip] sequence={} rows={}..{} buffer={} vblank_waits={} frame={}",
                n, first, end, back, self.chain.waits, sex_gpu_amd::plane::frame_count(&mut self.bar, &self.asic, self.chain.otg));
        }
        Ok(())
    }

    /// Extended-mode secondary output target `(va, width, height, pitch_px, is_mirror)`.
    pub fn secondary_target(&self) -> Option<(*mut u32, usize, usize, usize, bool)> {
        let ext = self.external.filter(|e| e.shown)?;
        Some((self.buffer(1) as *mut u32, ext.width as usize, ext.height as usize, ext.stride_px as usize, ext.is_mirror))
    }

    /// Flush and flip the external pipe's independent extended scanout buffer.
    pub fn present_secondary(&mut self) {
        let Some(ext) = self.external.filter(|e| e.shown && !e.is_mirror) else { return };
        flush(self.buffer(1), ext.stride_px as u64 * 4 * ext.height as u64);
        let _ = ext.mirror.flip(&mut self.bar, &self.asic, self.place.display_at(1));
    }

    /// Switch external pipe between extended desktop and primary mirror.
    pub fn set_secondary_mirror(&mut self, is_mirror: bool) {
        let Some(mut ext) = self.external else { return };
        if ext.is_mirror == is_mirror { return; }
        ext.is_mirror = is_mirror;
        self.external = Some(ext);
        if ext.shown {
            let tpl = Template::read(&mut self.bar, self.chain.pipes[0].unwrap_or(0));
            let sync = modeset::read_global_sync(&mut self.bar, ext.lit.head.otg);
            let s = if is_mirror {
                self.scanout()
            } else {
                Scanout { address: self.place.display_at(1), pitch_px: ext.stride_px, width: ext.width, height: ext.height }
            };
            let _ = wire::front_end(&mut self.bar, &self.asic, SEG3, &ext.lit.head, &ext.lit.timing, &sync, &s, &tpl, false);
        }
    }

    fn ensure_cursor_image(&mut self, scale: usize, bitmap: &[u8; 16], color: u32) -> bool {
        let pct = if scale <= 4 { scale * 100 } else { scale };
        if pct < 50 || pct > 400 { return false; }
        let cw = ((8 * pct + 50) / 100).min(64);
        let ch = ((16 * pct + 50) / 100).min(64);
        if pct != self.cursor_scale {
            let image = (self.va + self.place.cursor) as *mut u32;
            for row in 0..64 {
                for col in 0..64 {
                    let on = row < ch
                        && col < cw
                        && bitmap[(row * 100 / pct).min(15)] & (0x80 >> ((col * 100 / pct).min(7))) != 0;
                    unsafe { image.add(row * 64 + col).write_volatile(if on { 0xff00_0000 | color } else { 0 }); }
                }
            }
            flush(self.va + self.place.cursor, 64 * 64 * 4);
            self.cursor_scale = pct;
        }
        true
    }

    /// Hardware cursor: the arrow is drawn into the image once per scale, then
    /// every move is a few register writes.
    pub fn cursor(&mut self, x: usize, y: usize, scale: usize, bitmap: &[u8; 16], color: u32) -> bool {
        self.hide_secondary_cursor();
        let Some(_) = self.cursor else { return false };
        if !self.ensure_cursor_image(scale, bitmap, color) { return false; }
        let (x, y) = (x.min(self.width) as i32, y.min(self.height) as i32);
        let pct = self.cursor_scale;
        let cur = self.cursor.as_mut().unwrap();
        let first = !cur.shown;
        cur.show(&mut self.bar, &self.asic, x, y);
        if first { sex_pdx::serial_record!("[display.amd.cursor] pipe={} size=64 pct={} x={} y={}", cur.pipe, pct, x, y); }
        true
    }

    /// Show hardware cursor on the secondary pipe at output-local `(x, y)`.
    pub fn secondary_cursor(&mut self, x: usize, y: usize, scale: usize, bitmap: &[u8; 16], color: u32) -> bool {
        self.hide_cursor();
        let Some(ext) = self.external.filter(|e| e.shown) else { return false };
        if self.sec_cursor.is_none() { return false; }
        if !self.ensure_cursor_image(scale, bitmap, color) { return false; }
        let (px, py) = (x.min(ext.width as usize) as i32, y.min(ext.height as usize) as i32);
        if let Some(cur) = self.sec_cursor.as_mut() {
            cur.show(&mut self.bar, &self.asic, px, py);
        }
        true
    }

    pub fn hide_cursor(&mut self) {
        if let Some(cur) = self.cursor.as_mut() { cur.hide(&mut self.bar, &self.asic); }
    }

    pub fn hide_secondary_cursor(&mut self) {
        if let Some(cur) = self.sec_cursor.as_mut() { cur.hide(&mut self.bar, &self.asic); }
    }

    /// Frames counted over about 250 ms, as millihertz.
    fn measure_mhz(&mut self) -> u32 {
        let (f0, t0) = (sex_gpu_amd::plane::frame_count(&mut self.bar, &self.asic, self.chain.otg), sex_pdx::get_ticks());
        let _ = sex_pdx::sys_wait_self_ticks(250);
        let (f1, t1) = (sex_gpu_amd::plane::frame_count(&mut self.bar, &self.asic, self.chain.otg), sex_pdx::get_ticks());
        let frames = f1.wrapping_sub(f0) & sex_gpu_amd::regs::FRAME_COUNT_MASK;
        if t1 <= t0 { 0 } else { (frames as u64 * 1_000_000 / (t1 - t0)) as u32 }
    }

    /// Run the panel at `mhz` (0 = firmware's rate, its fastest) by stretching
    /// the vertical total: same link, same pixel clock, no blank frame. The new
    /// rate is measured; more than 3 % off and the boot total comes back.
    /// Returns the refresh now running, millihertz.
    pub fn active_refresh_mhz(&self) -> u32 {
        self.rate.map_or(60_000, |r| refresh::refresh_mhz(r.pixel_khz, r.htotal, r.vtotal))
    }

    pub fn set_refresh(&mut self, mhz: u32) -> Result<u32, &'static str> {
        let Some(mut r) = self.rate else { return Err("no_refresh_control") };
        let target = if mhz == 0 { refresh::refresh_mhz(r.pixel_khz, r.htotal, r.boot_vtotal) } else { mhz };
        let vt = refresh::plan(r.pixel_khz, r.htotal, r.boot_vtotal, target, unsafe { PANEL_RANGE }).map_err(|e| e.name())?;
        if vt == r.vtotal { return Ok(refresh::refresh_mhz(r.pixel_khz, r.htotal, vt)); }
        self.vertical_total(&r, vt).map_err(|e| e.name())?;
        let want = refresh::refresh_mhz(r.pixel_khz, r.htotal, vt);
        let got = self.measure_mhz();
        if got.abs_diff(want) as u64 * 100 > want as u64 * 3 {
            let _ = self.vertical_total(&r, r.vtotal);
            sex_pdx::serial_record!("[display.amd.refresh] refused=measured want_mhz={} measured_mhz={} vtotal={} back_to={}", want, got, vt, r.vtotal);
            return Err("measured_off");
        }
        r.vtotal = vt;
        self.rate = Some(r);
        sex_pdx::serial_record!("[display.amd.refresh] mhz={} measured_mhz={} vtotal={} modeset=0", want, got, vt);
        Ok(want)
    }

    /// Run `vt` lines a frame: the boot total is firmware's own state given back,
    /// any other goes through the variable-refresh limits.
    fn vertical_total(&mut self, r: &Rate, vt: u32) -> Result<(), refresh::Refusal> {
        if vt == r.boot_vtotal { refresh::restore(&mut self.bar, &self.asic, self.chain.otg, &r.saved, 400_000) }
        else { refresh::apply(&mut self.bar, &self.asic, self.chain.otg, vt, 400_000) }
    }

    /// The surface the heads scan now (display address space).
    fn scanout(&self) -> Scanout {
        Scanout { address: self.chain.buffers[self.chain.front], pitch_px: self.place.stride as u32 / 4, width: self.width as u32, height: self.height as u32 }
    }

    /// Run `f` with the VBIOS command tables and an AUX engine (slice A5d).
    fn with_ctx<R>(&mut self, aux: u32, f: impl FnOnce(&mut Ctx<'_, '_, '_, Bar, modeset::Engine>, &Asic) -> R) -> Option<R> {
        let image = rom_image()?;
        let rom = vbios::Rom::parse(image).ok()?;
        let (cmds, data) = rom.master_tables();
        let mut scratch = [0u32; 64];
        let mut work = [0u32; 256];
        let mut bios = Bios::new(sex_gpu_amd::atom::Interpreter::new(image, cmds, data), &mut scratch, &mut work, 200_000);
        let mut engine = modeset::Engine(aux);
        let asic = self.asic;
        let mut ctx = Ctx::new(&mut self.bar, &mut bios, &mut engine, Panel::LIT);
        Some(f(&mut ctx, &asic))
    }

    /// The panel at its EDID's preferred mode: nothing to do when firmware runs
    /// it already (seamless boot); a modeset when the size matches Display's
    /// buffers; otherwise firmware's mode stays.
    fn panel_mode(&mut self) {
        let mut edid = [0u8; 256];
        let Ok(len) = aux::read_edid(&mut self.bar, 0, &mut edid) else { return };
        let Ok(pref) = sex_gpu_amd::edid::preferred(&edid[..len]) else { return };
        let t = pref.timing;
        if wire::seamless(&mut self.bar, &self.asic, self.chain.otg, &t) {
            sex_pdx::serial_record!("[display.amd.modeset] head=panel seamless=1 width={} height={} refresh_mhz={}", t.h_active, t.v_active, t.refresh_mhz());
            return;
        }
        let s = self.scanout();
        if t.h_active != s.width || t.v_active != s.height {
            sex_pdx::serial_record!("[display.amd.modeset] head=panel seamless=0 action=keep_firmware reason=size_differs preferred={}x{}", t.h_active, t.v_active);
            return;
        }
        let Some((_, path)) = wired_path(|p| p.is_panel()) else { return };
        let n = self.chain.pipes.iter().flatten().count() as u32;
        let opps = [self.chain.pipes[0].unwrap_or(0), self.chain.pipes[1].unwrap_or(0)];
        let Some(head) = wire::head_for(&path, self.chain.otg, opps, n) else { return };
        let otg = self.chain.otg;
        let o = readout::read_otg(&mut self.bar, &self.asic, otg);
        let fw_khz = refresh::stream_pixel_khz(&mut self.bar, &self.asic, otg).unwrap_or(0);
        let Some(fw) = wire::firmware_timing(&o, fw_khz) else { return };
        let Some(dpref) = modeset::firmware_dprefclk_khz(&mut self.bar, otg) else { return };
        let tpl = Template::read(&mut self.bar, opps[0]);
        let sync = wire::borrowed_sync(&modeset::read_global_sync(&mut self.bar, otg), &t);
        let req = Request { head, timing: t, sync, clocks: Clocks { dprefclk_khz: dpref } };
        let lit = Lit { head, timing: fw, link: None };
        let r = self.with_ctx(0, |ctx, asic| {
            let sink = modeset::read_sink(ctx, true)?;
            wire::light(ctx, asic, SEG3, Some(&lit), &req, Some(&sink), None, &s, &tpl)
        });
        match r {
            Some(Ok(_)) => sex_pdx::serial_record!("[display.amd.modeset] head=panel seamless=0 width={} height={} refresh_mhz={} modeset=1", t.h_active, t.v_active, t.refresh_mhz()),
            Some(Err(e)) => sex_pdx::serial_record!("[display.amd.modeset] head=panel modeset=0 step={} why={:?}", e.step, e.why),
            None => sex_pdx::serial_record!("[display.amd.modeset] head=panel modeset=0 step=vbios"),
        }
    }

    /// Light a plugged external sink (HDMI, DisplayPort, or USB-C DP) on a free pipe in extended mode.
    fn attach_external(&mut self, index: usize, p: &vbios::Path) {
        if let Some(ext) = self.external {
            if ext.index != index { sex_pdx::serial_record!("[display.amd.extend] index={} refused=second_external", index); return; }
        }
        let is_hdmi = p.connector == vbios::Connector::Hdmi;
        let is_dp = p.connector == vbios::Connector::DisplayPort;
        if !is_hdmi && !is_dp {
            sex_pdx::serial_record!("[display.amd.extend] index={} kind={} refused=unsupported_connector", index, p.connector.name());
            return;
        }
        let Some(ch) = p.ddc.map(|d| d as u32) else { return };
        let mut edid = [0u8; EDID_BYTES];
        let len = if is_hdmi {
            let line = ddc::Line { line: ch, crystal_khz: CRYSTAL_KHZ };
            match ddc::read_edid(&mut self.bar, line, &mut edid) {
                Ok(n) => n,
                Err(_) => { sex_pdx::serial_record!("[display.amd.extend] index={} refused=edid", index); return; }
            }
        } else {
            let dp_buf: &mut [u8; 256] = (&mut edid[..256]).try_into().unwrap();
            match aux::read_edid(&mut self.bar, ch, dp_buf) {
                Ok(n) => n,
                Err(_) => { sex_pdx::serial_record!("[display.amd.extend] index={} refused=dp_aux_edid", index); return; }
            }
        };
        let primary_scanout = self.scanout();
        let Some(mode) = wire::choose(&edid[..len], None)
            .filter(|m| {
                let stride_bytes = ((m.timing.h_active as u64 * 4 + scanout::PITCH_ALIGN - 1) / scanout::PITCH_ALIGN) * scanout::PITCH_ALIGN;
                stride_bytes.saturating_mul(m.timing.v_active as u64) <= self.place.span
            })
            .or_else(|| wire::choose(&edid[..len], Some(&primary_scanout))) else {
            sex_pdx::serial_record!("[display.amd.extend] index={} refused=no_mode_fits", index);
            return;
        };
        let t = mode.timing;
        let stride_bytes = ((t.h_active as u64 * 4 + scanout::PITCH_ALIGN - 1) / scanout::PITCH_ALIGN) * scanout::PITCH_ALIGN;
        let stride_px = (stride_bytes / 4) as u32;
        let sec_scanout = Scanout {
            address: self.place.display_at(1),
            pitch_px: stride_px,
            width: t.h_active,
            height: t.v_active,
        };
        if let Some(ext) = self.external.as_mut() {
            if ext.lit.timing != t {
                sex_pdx::serial_record!("[display.amd.extend] index={} refused=teardown_mismatch", index);
                return;
            }
            let tpl = Template::read(&mut self.bar, self.chain.pipes[0].unwrap_or(0));
            let sync = modeset::read_global_sync(&mut self.bar, ext.lit.head.otg);
            let s = if ext.is_mirror { primary_scanout } else { sec_scanout };
            let r = wire::front_end(&mut self.bar, &self.asic, SEG3, &ext.lit.head, &t, &sync, &s, &tpl, false);
            ext.shown = r.is_ok();
            let dpref = modeset::firmware_dprefclk_khz(&mut self.bar, self.chain.otg).unwrap_or(0);
            ext.audio = audio::AudioInfo::from_edid(&edid[..len])
                .and_then(|i| audio::Stream::new(i, ext.lit.head.signal, ext.lit.head.dig, ext.lit.head.otg, &t, dpref));
            if let Some(a) = ext.audio {
                audio::program(&mut self.bar, &a);
                if is_hdmi { audio::hdmi_audio_infoframe(&mut self.bar, a.dig); }
                audio::enable_audio_stream(&mut self.bar, &a);
            }
            sex_pdx::serial_record!("[display.amd.extend] index={} kind={} usb_c={} resumed={} audio={}",
                index, p.connector.name(), p.usb_c as u8, ext.shown as u8, audio_note(ext.audio.as_ref()));
            return;
        }
        let Some(pipe) = wire::free_pipe(&mut self.bar, &self.asic) else {
            sex_pdx::serial_record!("[display.amd.extend] index={} refused=no_free_pipe", index);
            return;
        };
        if sex_gpu_amd::pipe::det_size(&mut self.bar, pipe) == 0 {
            sex_pdx::serial_record!("[display.amd.extend] index={} pipe={} refused=det_unallocated", index, pipe);
            return;
        }
        let Some(head) = wire::head_for(p, pipe, [pipe, 0], 1) else { return };
        let caps = infoframe::parse_cta(&edid[..len]);
        let vic = infoframe::vic(&t, &caps);
        let line = ddc::Line { line: ch, crystal_khz: CRYSTAL_KHZ };
        let hdmi = is_hdmi.then(|| Hdmi {
            ddc: Some(line),
            sink: caps,
            avi: infoframe::avi(&t, vic, infoframe::limited_range(&caps, vic), caps.qs),
        });
        let tpl = Template::read(&mut self.bar, self.chain.pipes[0].unwrap_or(0));
        let sync = wire::borrowed_sync(&modeset::read_global_sync(&mut self.bar, self.chain.otg), &t);
        let dpref = modeset::firmware_dprefclk_khz(&mut self.bar, self.chain.otg).unwrap_or(0);
        let req = Request { head, timing: t, sync, clocks: Clocks { dprefclk_khz: dpref } };
        let sound = audio::AudioInfo::from_edid(&edid[..len]).and_then(|i| audio::Stream::new(i, head.signal, head.dig, head.otg, &t, dpref));
        let r = self.with_ctx(ch, |ctx, asic| {
            let dp_sink = if is_dp { modeset::read_sink(ctx, false).ok() } else { None };
            wire::light_with_audio(ctx, asic, SEG3, None, &req, dp_sink.as_ref(), hdmi.as_ref(), sound.as_ref(), &sec_scanout, &tpl)
        });
        match r {
            Some(Ok(lit)) => {
                let mirror = Mirror::new(&head, &t);
                self.sec_cursor = Cursor::on_pipe(&mut self.bar, &self.asic, pipe, 64, self.place.display_at(2));
                self.external = Some(External {
                    index,
                    lit,
                    mirror,
                    shown: true,
                    audio: sound,
                    width: t.h_active,
                    height: t.v_active,
                    stride_px,
                    is_mirror: false,
                });
                sex_pdx::serial_record!("[display.amd.extend] index={} kind={} usb_c={} pipe={} otg={} dig={} width={} height={} stride={} pixel_khz={} vic={} scdc={} limited={} audio={} extended=1 modeset=1",
                    index, p.connector.name(), p.usb_c as u8, pipe, head.otg, head.dig, t.h_active, t.v_active, stride_px * 4, t.pixel_khz, vic, caps.scdc_present as u8, infoframe::limited_range(&caps, vic) as u8,
                    audio_note(sound.as_ref()));
            }
            Some(Err(e)) => sex_pdx::serial_record!("[display.amd.extend] index={} kind={} modeset=0 step={} why={:?}", index, p.connector.name(), e.step, e.why),
            None => sex_pdx::serial_record!("[display.amd.extend] index={} kind={} modeset=0 step=vbios", index, p.connector.name()),
        }
    }

    /// The clone sink left: stop fetching for it (its OTG keeps running; HDMI teardown is not written).
    fn unplugged(&mut self, index: usize) {
        self.hide_secondary_cursor();
        let Some(ext) = self.external.as_mut() else { return };
        if ext.index != index || !ext.shown { return; }
        let mirror = ext.mirror;
        ext.shown = false;
        let sound = ext.audio.take();
        mirror.blank(&mut self.bar);
        // The codec sees the sink gone: the audio stream and endpoint off.
        if let Some(a) = sound { audio::disable_audio_stream(&mut self.bar, &a); }
        sex_pdx::serial_record!("[display.amd.clone] index={} blanked=1 audio_off={}", index, sound.is_some() as u8);
    }

    /// Give the panel back to firmware's surface.
    pub fn release(&mut self, reason: &str) {
        if let Some(r) = self.rate { if r.vtotal != r.boot_vtotal { let _ = self.vertical_total(&r, r.boot_vtotal); } }
        self.chain.release(&mut self.bar, &self.asic);
        sex_pdx::serial_record!("[display.amd.fallback] reason={} flips={} firmware_surface={:#x}", reason, self.chain.flips, self.chain.firmware);
    }
}

// ---- eDP backlight (slice A6) ------------------------------------------------

use sex_gpu_amd::backlight::{self as bl, Backlight, Caps};

/// The panel's power sequencer: DC's panel_cntl for the first eDP.
const PWRSEQ: u32 = 0;

/// DCN 3.5.x: the PWRSEQ0 offsets `sex_gpu_amd::backlight` uses.
fn has_pwrseq(asic: &Asic) -> bool { asic.apu && asic.dcn.0 == 3 && asic.dcn.1 == 5 }

/// The panel's backlight path: `DP_SOURCE_SINK_CAP` over AUX 0 (None if unread).
fn sink_ext_caps(bar: &mut Bar) -> Option<u8> {
    let mut b = [0u8; 1];
    aux::dpcd_read(bar, 0, bl::DPCD_SOURCE_SINK_CAP, &mut b).ok().map(|_| b[0])
}

/// Receipt only (reads): the PWM firmware left on PWRSEQ0 and the sink's
/// backlight kind, so the A14's first boot shows which path amdgpu would take.
fn backlight_receipt(bar: &mut Bar, asic: &Asic) {
    if !has_pwrseq(asic) { return; }
    let s = bl::read_state(bar, PWRSEQ);
    let ext = sink_ext_caps(bar);
    sex_pdx::serial_record!("[display.amd.backlight] pwrseq={} blon={} powered={} pwm_cntl={:#010x} period_cntl={:#010x} ref_div1={:#010x} level16={} sink_ext_caps={} path={}",
        PWRSEQ, s.blon as u8, s.powered as u8, s.cntl, s.period_cntl, s.ref_div, s.level, ext.map_or(-1, |e| e as i32),
        match ext { Some(e) if bl::aux_support(e) => "aux", Some(_) => "pwm", None => "unknown" });
}

/// At takeover (amdgpu's `init_hw` time): the panel's PWM backlight when the
/// eDP sink is not an AUX (OLED) one. Caps are amdgpu_dm's defaults: ATIF is
/// read by sexacpi, which has no channel to Display yet (ledger).
fn backlight_take(bar: &mut Bar, asic: &Asic) -> Option<Backlight> {
    if !has_pwrseq(asic) || wired_path(|p| p.is_panel()).is_none() { return None; }
    let ext = sink_ext_caps(bar);
    if ext.map_or(true, bl::aux_support) {
        sex_pdx::serial_record!("[display.amd.backlight.init] pwrseq={} refused={}", PWRSEQ, if ext.is_some() { "aux_backlight_not_done" } else { "sink_caps_unread" });
        return None;
    }
    let caps = Caps::resolve(None);
    let b = Backlight::init(bar, PWRSEQ, caps);
    let (min, max) = caps.range();
    sex_pdx::serial_record!("[display.amd.backlight.init] pwrseq={} user={} percent={} caps={} range={}..{} lut={},{},{}",
        PWRSEQ, b.user, b.percent(), if caps.from_firmware { "atif" } else { "default" }, min, max, b.lut.pwm[0], b.lut.pwm[50], b.lut.pwm[100]);
    Some(b)
}

/// A brightness key from Shell (`OP_DISPLAY_BACKLIGHT`): the new percent, or
/// None when Display holds no AMD panel backlight.
pub fn backlight_step(up: bool) -> Option<u32> {
    let amd = unsafe { (*core::ptr::addr_of_mut!(crate::AMD)).as_mut() }?;
    let b = amd.backlight.as_mut()?;
    match b.step(&mut amd.bar, up, bl::PENDING_TRIES) {
        Ok((from, to, a)) => {
            sex_pdx::serial_record!("[display.amd.backlight.step] up={} from={} to={} user={} millipercent={} pwm={} duty={} ok=1",
                up as u8, from, to, a.user, a.millipercent, a.pwm, a.duty);
            Some(to)
        }
        Err(e) => {
            sex_pdx::serial_record!("[display.amd.backlight.step] up={} ok=0 error={:?}", up as u8, e);
            None
        }
    }
}

/// Sets the AMD panel backlight PWM to an explicit percent (`5..=100`).
pub fn backlight_set_percent(pct: u32) -> Option<u32> {
    let amd = unsafe { (*core::ptr::addr_of_mut!(crate::AMD)).as_mut() }?;
    let b = amd.backlight.as_mut()?;
    let target = pct.clamp(5, 100);
    match b.set_percent(&mut amd.bar, target, bl::PENDING_TRIES) {
        Ok(a) => {
            sex_pdx::serial_record!("[display.amd.backlight.set] to={} user={} millipercent={} pwm={} duty={} ok=1",
                target, a.user, a.millipercent, a.pwm, a.duty);
            Some(target)
        }
        Err(e) => {
            sex_pdx::serial_record!("[display.amd.backlight.set] to={} ok=0 error={:?}", target, e);
            None
        }
    }
}

/// Suspend to idle begins (true) or ends: keep the PWM registers, and on wake
/// restore them if they came back reset, then the level. False without an AMD panel backlight.
pub fn device_sleep(asleep: bool) -> bool {
    let Some(amd) = (unsafe { (*core::ptr::addr_of_mut!(crate::AMD)).as_mut() }) else { return false };
    let Some(b) = amd.backlight.as_mut() else { return false };
    let ok = if asleep { b.sleep(&mut amd.bar); true } else { b.wake(&mut amd.bar, bl::PENDING_TRIES).is_ok() };
    sex_pdx::serial_record!("[display.amd.backlight.sleep] asleep={} user={} ok={}", asleep as u8, b.user, ok as u8);
    true
}

static mut AMD_EDP_PARKED: bool = false;

/// Lid-closed docked mode: park eDP backlight & DPCD D3 without disturbing active external heads.
pub fn park_edp(park: bool) -> bool {
    let was = unsafe { AMD_EDP_PARKED };
    if park == was { return true; }
    let Some(amd) = (unsafe { (*core::ptr::addr_of_mut!(crate::AMD)).as_mut() }) else { return false };
    let dpcd_ok = aux::dpcd_write(&mut amd.bar, 0, 0x600, &[if park { 2 } else { 1 }]).is_ok();
    let bl_ok = if let Some(b) = amd.backlight.as_mut() {
        if park { b.sleep(&mut amd.bar); true } else { b.wake(&mut amd.bar, bl::PENDING_TRIES).is_ok() }
    } else {
        false
    };
    unsafe { AMD_EDP_PARKED = park; }
    sex_pdx::serial_record!("[display.amd.dock] parked={} dpcd_ok={} bl_ok={} external_preserved=1",
        park as u8, dpcd_ok as u8, bl_ok as u8);
    true
}
