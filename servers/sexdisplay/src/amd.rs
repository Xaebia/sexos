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

use sex_gpu_amd::{aux, hpd, readout, refresh, vbios, Mmio};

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
    if matches!(p.connector, vbios::Connector::DisplayPort | vbios::Connector::UsbC) {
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
        return;
    }
    sex_pdx::serial_record!("[display.amd.sink] index={} kind={} edid=not_read", index, p.connector.name());
}

/// Hotplug change observed on an AMD external connector (HDMI, DisplayPort, or USB-C DP).
#[derive(Clone, Copy)]
pub struct HotplugEvent {
    pub index: usize,
    pub plugged: bool,
    pub width: u32,
    pub height: u32,
    pub refresh_mhz: u32,
    pub usb_c: bool,
}

fn read_sink_edid(bar: &mut Bar, p: &vbios::Path, edid: &mut [u8; EDID_BYTES]) -> Option<usize> {
    let ch = p.ddc? as u32;
    if p.connector == vbios::Connector::Hdmi {
        if !MODESET { return None; }
        ddc::read_edid(bar, ddc::Line { line: ch, crystal_khz: CRYSTAL_KHZ }, edid).ok()
    } else if matches!(p.connector, vbios::Connector::DisplayPort | vbios::Connector::UsbC) {
        let dp_buf: &mut [u8; 256] = (&mut edid[..256]).try_into().unwrap();
        aux::read_edid(bar, ch, dp_buf).ok()
    } else {
        None
    }
}

/// Called about once a second: report connectors plugged or unplugged since.
pub fn poll_hotplug() -> [Option<HotplugEvent>; 4] {
    let mut events = [None; 4];
    let Some(w) = (unsafe { (*core::ptr::addr_of_mut!(WIRED)).as_mut() }) else { return events };
    let Ok(view) = sex_pdx::memory_region_full_view(df::AMD_SLOT, m::QUERY_VIEW | m::READ | m::WRITE) else { return events };
    let mut bar = Bar { va: view.virtual_address, len: view.length };
    let (on, off) = w.watch.poll(&mut bar);
    if on | off == 0 { return events; }
    let mut out = 0usize;
    for i in 0..w.count {
        let p = w.paths[i];
        let Some(b) = p.hpd else { continue };
        if (on | off) & 1 << b == 0 { continue; }
        let plugged = on & 1 << b != 0;
        let (mut width, mut height, mut refresh_mhz) = (1920u32, 1080u32, 60_000u32);
        if plugged && !p.is_panel() {
            sink(&mut bar, i, &p);
            let mut edid = [0u8; EDID_BYTES];
            if let Some(len) = read_sink_edid(&mut bar, &p, &mut edid) {
                if let Some(mode) = wire::choose(&edid[..len], None) {
                    width = mode.timing.h_active;
                    height = mode.timing.v_active;
                    refresh_mhz = mode.timing.refresh_mhz().max(60_000);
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
            events[out] = Some(HotplugEvent { index: i, plugged, width, height, refresh_mhz, usb_c: p.usb_c });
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
/// Radeon RDNA 3.5 (GC 11.5.1 / SDMA 6.1.1 / SMU 14.0.x) acceleration self-test.
/// Off until the A14 BAR5/doorbell accel lease receipt is checked.
pub const GPU_ACCEL: bool = false;

/// Native modesets (slice A5d), a second gate inside [`TAKEOVER`]: the panel
/// is set to its EDID's preferred mode when firmware runs another timing
/// (seamless otherwise), and a plugged external sink is lit in clone mode on
/// the next free pipe, scanning Display's own buffers. Off until the A14's
/// takeover receipt is checked; every guess it rests on is in
/// docs/handoff/ledger/2026-12-06-amd-display-a5d-wire.md.
pub const MODESET: bool = false;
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
    ddc_line: u32,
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
    /// The eDP panel's backlight (slice A6): PWM or AUX (OLED DPCD `0x720..`).
    backlight: Option<PanelBacklight>,
    /// DCN segment 3 base (MPC), resolved from IP discovery or safe `SEG3_GUESS`.
    seg3: u32,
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
    let (seg3, seg3_from_discovery) = sex_gpu_amd::dcn35::resolve_seg3(None, regs.length);
    if !sex_gpu_amd::dcn35::registers_ready(regs.length, seg3) { return Err("registers_too_short"); }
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
    sex_pdx::serial_record!("[display.amd.takeover] takeover=1 otg={} pipes={} width={} height={} stride={} buffers={:#x},{:#x} firmware_surface={:#x} cursor_plane={} seg3={:#x} seg3_discovery={} source=boot_copy modeset=0",
        chain.otg, chain.pipes.iter().flatten().count(), width, height, place.stride, buffers[0], buffers[1], chain.firmware, cursor.is_some() as u8, seg3, seg3_from_discovery as u8);
    let mut amd = Amd { bar, asic, chain, cursor, cursor_scale: 0, va: so.virtual_address, place, height: h, width: w, behind: (0, 0), rate: None, external: None, sec_cursor: None, backlight: None, seg3 };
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
    let _ = amd_dpm_handshake(&mut amd.bar, &amd.asic, true);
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
        if self.asic.is_dcn35() {
            sex_gpu_amd::dcn35::scanout::flip_pipes(&mut self.bar, &self.asic, self.chain.otg, &self.chain.pipes, self.chain.buffers[back])
                .map_err(|_| "flip")?;
            self.chain.front = back;
            self.chain.pending = true;
            self.chain.flips += 1;
        } else {
            self.chain.flip(&mut self.bar, &self.asic).map_err(|_| "flip")?;
        }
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
            if wire::front_end(&mut self.bar, &self.asic, self.seg3, &ext.lit.head, &ext.lit.timing, &sync, &s, &tpl, false).is_err()
                && self.asic.is_dcn35()
                && !is_mirror
            {
                let cfg = sex_gpu_amd::dcn35::scanout::PlaneScanout {
                    pipe: ext.lit.head.opps[0],
                    otg: ext.lit.head.otg,
                    opp: ext.lit.head.opps[0],
                    seg3: self.seg3,
                    address: s.address,
                    pitch_px: s.pitch_px,
                    width: s.width,
                    height: s.height,
                };
                let _ = sex_gpu_amd::dcn35::scanout::program_plane_scanout(&mut self.bar, &self.asic, &cfg);
            }
        }
    }

    fn ensure_cursor_image(&mut self, scale: usize, bitmap: &[u8; 16], color: u32) -> bool {
        if scale == 0 || scale * 16 > 64 { return false; }
        if scale != self.cursor_scale {
            let image = (self.va + self.place.cursor) as *mut u32;
            for row in 0..64 {
                for col in 0..64 {
                    let on = row < 16 * scale && col < 8 * scale && bitmap[row / scale] & (0x80 >> (col / scale)) != 0;
                    unsafe { image.add(row * 64 + col).write_volatile(if on { 0xff00_0000 | color } else { 0 }); }
                }
            }
            flush(self.va + self.place.cursor, 64 * 64 * 4);
            self.cursor_scale = scale;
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
        let cur = self.cursor.as_mut().unwrap();
        let first = !cur.shown;
        cur.show(&mut self.bar, &self.asic, x, y);
        if first { sex_pdx::serial_record!("[display.amd.cursor] pipe={} size=64 scale={} x={} y={}", cur.pipe, scale, x, y); }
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
        let seg3 = self.seg3;
        let r = self.with_ctx(0, |ctx, asic| {
            let sink = modeset::read_sink(ctx, true)?;
            wire::light(ctx, asic, seg3, Some(&lit), &req, Some(&sink), None, &s, &tpl)
        });
        match r {
            Some(Ok(_)) => sex_pdx::serial_record!("[display.amd.modeset] head=panel seamless=0 width={} height={} refresh_mhz={} modeset=1", t.h_active, t.v_active, t.refresh_mhz()),
            Some(Err(e)) => sex_pdx::serial_record!("[display.amd.modeset] head=panel modeset=0 step={} why={:?}", e.step, e.why),
            None => sex_pdx::serial_record!("[display.amd.modeset] head=panel modeset=0 step=vbios"),
        }
    }

    /// Light a plugged external sink (HDMI, DisplayPort, or USB-C DP alt-mode) on a free pipe in extended mode.
    fn attach_external(&mut self, index: usize, p: &vbios::Path) {
        if let Some(ext) = self.external {
            if ext.index != index { sex_pdx::serial_record!("[display.amd.extend] index={} refused=second_external", index); return; }
        }
        let is_hdmi = p.connector == vbios::Connector::Hdmi;
        let is_dp = matches!(p.connector, vbios::Connector::DisplayPort | vbios::Connector::UsbC);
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
        if let Some(ext) = self.external {
            if ext.lit.timing == t {
                let tpl = Template::read(&mut self.bar, self.chain.pipes[0].unwrap_or(0));
                let sync = modeset::read_global_sync(&mut self.bar, ext.lit.head.otg);
                let s = if ext.is_mirror { primary_scanout } else { sec_scanout };
                let r = wire::front_end(&mut self.bar, &self.asic, self.seg3, &ext.lit.head, &t, &sync, &s, &tpl, false);
                let shown = r.is_ok();
                let dpref = modeset::firmware_dprefclk_khz(&mut self.bar, self.chain.otg).unwrap_or(0);
                let audio = audio::AudioInfo::from_edid(&edid[..len])
                    .and_then(|i| audio::Stream::new(i, ext.lit.head.signal, ext.lit.head.dig, ext.lit.head.otg, &t, dpref));
                if let Some(a) = audio {
                    audio::program(&mut self.bar, &a);
                    if is_hdmi { audio::hdmi_audio_infoframe(&mut self.bar, a.dig); }
                    audio::enable_audio_stream(&mut self.bar, &a);
                }
                if let Some(e) = self.external.as_mut() { e.shown = shown; e.audio = audio; }
                sex_pdx::serial_record!("[display.amd.extend] index={} kind={} usb_c={} resumed={} audio={}",
                    index, p.connector.name(), p.usb_c as u8, shown as u8, audio_note(audio.as_ref()));
                return;
            }
            // Timing changed: cleanly tear down the old OTG/stream and re-light below.
            self.teardown_external(ext);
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
        let seg3 = self.seg3;
        let r = self.with_ctx(ch, |ctx, asic| {
            let dp_sink = if is_dp { Some(modeset::read_sink(ctx, false)?) } else { None };
            wire::light_with_audio(ctx, asic, seg3, None, &req, dp_sink.as_ref(), hdmi.as_ref(), sound.as_ref(), &sec_scanout, &tpl)
        });
        match r {
            Some(Ok(lit)) => {
                let mirror = Mirror::new(&head, &t);
                self.sec_cursor = Cursor::on_pipe(&mut self.bar, &self.asic, pipe, 64, self.place.display_at(2));
                self.external = Some(External {
                    index,
                    ddc_line: ch,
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

    fn teardown_external(&mut self, mut ext: External) {
        if ext.shown { ext.mirror.blank(&mut self.bar); }
        if let Some(a) = ext.audio.take() { audio::disable_audio_stream(&mut self.bar, &a); }
        let _ = self.with_ctx(ext.ddc_line, |ctx, _| modeset::teardown(ctx, &ext.lit));
        self.external = None;
    }

    /// The external sink left: blank front end, disable audio, and cleanly tear down its OTG/stream.
    fn unplugged(&mut self, index: usize) {
        self.hide_secondary_cursor();
        let Some(ext) = self.external else { return };
        if ext.index != index { return; }
        let had_audio = ext.audio.is_some();
        self.teardown_external(ext);
        sex_pdx::serial_record!("[display.amd.clone] index={} blanked=1 teardown=1 audio_off={}", index, had_audio as u8);
    }

    /// Give the panel back to firmware's surface.
    pub fn release(&mut self, reason: &str) {
        if let Some(r) = self.rate { if r.vtotal != r.boot_vtotal { let _ = self.vertical_total(&r, r.boot_vtotal); } }
        self.chain.release(&mut self.bar, &self.asic);
        sex_pdx::serial_record!("[display.amd.fallback] reason={} flips={} firmware_surface={:#x}", reason, self.chain.flips, self.chain.firmware);
    }
}

// ---- eDP backlight (slice A6) ------------------------------------------------

use sex_gpu_amd::backlight::{self as bl, Applied, AuxBacklight, AuxChannel, Backlight, Caps};

enum PanelBacklight {
    Pwm(Backlight),
    Aux(AuxBacklight),
}

struct BarAux<'a>(&'a mut Bar, u32);
impl AuxChannel for BarAux<'_> {
    fn dpcd_read(&mut self, addr: u32, buf: &mut [u8]) -> Result<(), sex_gpu_amd::Error> {
        aux::dpcd_read(self.0, self.1, addr, buf)
    }
    fn dpcd_write(&mut self, addr: u32, data: &[u8]) -> Result<(), sex_gpu_amd::Error> {
        aux::dpcd_write(self.0, self.1, addr, data)
    }
}

impl PanelBacklight {
    fn user(&self) -> u32 { match self { PanelBacklight::Pwm(b) => b.user, PanelBacklight::Aux(b) => b.user } }
    fn step(&mut self, bar: &mut Bar, up: bool) -> Result<(u32, u32, Applied), sex_gpu_amd::Error> {
        match self {
            PanelBacklight::Pwm(b) => b.step(bar, up, bl::PENDING_TRIES),
            PanelBacklight::Aux(b) => b.step(&mut BarAux(bar, 0), up),
        }
    }
    fn set_percent(&mut self, bar: &mut Bar, pct: u32) -> Result<Applied, sex_gpu_amd::Error> {
        match self {
            PanelBacklight::Pwm(b) => b.set_percent(bar, pct, bl::PENDING_TRIES),
            PanelBacklight::Aux(b) => b.set_percent(&mut BarAux(bar, 0), pct),
        }
    }
    fn sleep(&mut self, bar: &mut Bar) {
        if let PanelBacklight::Pwm(b) = self { b.sleep(bar); }
    }
    fn update_caps(&mut self, caps: &Caps) {
        match self {
            PanelBacklight::Pwm(b) => { b.caps = *caps; b.lut = bl::Lut::new(caps); }
            PanelBacklight::Aux(b) => { b.caps = *caps; b.lut = bl::Lut::new(caps); }
        }
    }
    fn wake(&mut self, bar: &mut Bar) -> Result<Applied, sex_gpu_amd::Error> {
        match self {
            PanelBacklight::Pwm(b) => b.wake(bar, bl::PENDING_TRIES),
            PanelBacklight::Aux(b) => b.wake(&mut BarAux(bar, 0)),
        }
    }
}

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

static mut ATIF_CAPS: Option<Caps> = None;

/// Stores ATIF backlight caps sent by `sexacpi` and updates any active panel backlight.
pub fn apply_atif_caps(words: [u64; 2]) {
    let Some(caps) = Caps::unpack_summary(words) else {
        sex_pdx::serial_record!("[display.amd.atif] valid=0");
        return;
    };
    unsafe { *core::ptr::addr_of_mut!(ATIF_CAPS) = Some(caps); }
    if let Some(amd) = unsafe { (*core::ptr::addr_of_mut!(crate::AMD)).as_mut() } {
        if let Some(b) = amd.backlight.as_mut() { b.update_caps(&caps); }
    }
    let (min, max) = caps.range();
    sex_pdx::serial_record!("[display.amd.atif] ac={} dc={} range={}..{} points={}",
        caps.ac_level, caps.dc_level, min, max, caps.data_points);
}

/// At takeover (amdgpu's `init_hw` time): PWM backlight or eDP DPCD AUX backlight
/// (OLED panels with `DP_SOURCE_SINK_CAP` bit 4).
fn backlight_take(bar: &mut Bar, asic: &Asic) -> Option<PanelBacklight> {
    if !has_pwrseq(asic) || wired_path(|p| p.is_panel()).is_none() { return None; }
    let Some(ext) = sink_ext_caps(bar) else {
        sex_pdx::serial_record!("[display.amd.backlight.init] pwrseq={} refused=sink_caps_unread", PWRSEQ);
        return None;
    };
    let caps = Caps::resolve(unsafe { *core::ptr::addr_of!(ATIF_CAPS) });
    if bl::aux_support(ext) {
        return match AuxBacklight::init(&mut BarAux(bar, 0), caps) {
            Ok(b) => {
                sex_pdx::serial_record!("[display.amd.backlight.init] pwrseq={} mode=aux bits={} two_byte={} user={} percent={}",
                    PWRSEQ, b.bits, b.two_byte as u8, b.user, b.percent());
                Some(PanelBacklight::Aux(b))
            }
            Err(e) => {
                sex_pdx::serial_record!("[display.amd.backlight.init] pwrseq={} mode=aux error={:?}", PWRSEQ, e);
                None
            }
        };
    }
    let b = Backlight::init(bar, PWRSEQ, caps);
    let (min, max) = caps.range();
    sex_pdx::serial_record!("[display.amd.backlight.init] pwrseq={} mode=pwm user={} percent={} caps={} range={}..{} lut={},{},{}",
        PWRSEQ, b.user, b.percent(), if caps.from_firmware { "atif" } else { "default" }, min, max, b.lut.pwm[0], b.lut.pwm[50], b.lut.pwm[100]);
    Some(PanelBacklight::Pwm(b))
}

/// A brightness key from Shell (`OP_DISPLAY_BACKLIGHT`): the new percent, or
/// None when Display holds no AMD panel backlight.
pub fn backlight_step(up: bool) -> Option<u32> {
    let amd = unsafe { (*core::ptr::addr_of_mut!(crate::AMD)).as_mut() }?;
    let b = amd.backlight.as_mut()?;
    match b.step(&mut amd.bar, up) {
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

/// Sets the AMD panel backlight (PWM or AUX) to an explicit percent (`5..=100`).
pub fn backlight_set_percent(pct: u32) -> Option<u32> {
    let amd = unsafe { (*core::ptr::addr_of_mut!(crate::AMD)).as_mut() }?;
    let b = amd.backlight.as_mut()?;
    let target = pct.clamp(5, 100);
    match b.set_percent(&mut amd.bar, target) {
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

/// Suspend to idle begins (true) or ends: keep/restore backlight registers and SMU DPM floor.
pub fn device_sleep(asleep: bool) -> bool {
    let Some(amd) = (unsafe { (*core::ptr::addr_of_mut!(crate::AMD)).as_mut() }) else { return false };
    let _ = amd_dpm_handshake(&mut amd.bar, &amd.asic, !asleep);
    let Some(b) = amd.backlight.as_mut() else { return false };
    let ok = if asleep { b.sleep(&mut amd.bar); true } else { b.wake(&mut amd.bar).is_ok() };
    sex_pdx::serial_record!("[display.amd.backlight.sleep] asleep={} user={} ok={}", asleep as u8, b.user(), ok as u8);
    true
}

// ---- Radeon RDNA 3.5 / GFX1151 Acceleration + SMU DPM Handshake ----

use sex_gpu_amd_accel::blit::{build_compute_blit_ib, ComputeBlitRoot, Surface2d};
use sex_gpu_amd_accel::psp::Delay;
use sex_gpu_amd_accel::smu::{DpmProfile, Smu};
use sex_gpu_amd_accel::{GpuMem, Segments};

/// Default Strix Point / Strix Halo segment bases from AMD IP discovery headers (`gc_11_5_0`, `mp_14_0_0`).
/// Assumption / guess (Rule 9): overridden when IP discovery is read on real hardware.
const MP1_SEG_DEFAULT: Segments = Segments([0x16A00, 0, 0, 0, 0, 0]);
const GC_SEG_DEFAULT: Segments = Segments([0x1260, 0xA000, 0x1C000, 0x240_2C00, 0, 0]);

struct BarDelay;
impl Delay for BarDelay {
    fn delay_us(&mut self, us: u32) { delay_us(us); }
}

struct ScanoutMem { va: u64, base_gpu: u64, len: u64 }
impl GpuMem for ScanoutMem {
    fn write(&mut self, gpu_addr: u64, bytes: &[u8]) {
        let Some(off) = gpu_addr.checked_sub(self.base_gpu) else { return };
        if off.checked_add(bytes.len() as u64).is_none_or(|e| e > self.len) { return; }
        unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), (self.va + off) as *mut u8, bytes.len()); }
    }
    fn read(&mut self, gpu_addr: u64, out: &mut [u8]) {
        let Some(off) = gpu_addr.checked_sub(self.base_gpu) else { out.fill(0); return };
        if off.checked_add(out.len() as u64).is_none_or(|e| e > self.len) { out.fill(0); return; }
        unsafe { core::ptr::copy_nonoverlapping((self.va + off) as *const u8, out.as_mut_ptr(), out.len()); }
    }
    fn flush(&mut self) { flush(self.va, self.len); }
    fn invalidate(&mut self) { flush(self.va, self.len); }
}

/// Runs SMU 14.0.x DPM handshake when the leased BAR5 window covers MP1 (`0x5A800+`).
/// Safely returns `false` without touching unmapped MMIO on smaller display-only leases.
fn amd_dpm_handshake(bar: &mut Bar, asic: &Asic, active: bool) -> bool {
    if !asic.is_dcn35() { return false; }
    let min_mp1_bytes = (MP1_SEG_DEFAULT.reg(0, sex_gpu_amd_accel::smu::reg::RESP) + 4) as u64;
    if bar.len < min_mp1_bytes {
        sex_pdx::serial_record!("[display.amd.smu] dpm=skipped reason=bar_too_short have={:#x} need={:#x}", bar.len, min_mp1_bytes);
        return false;
    }
    let mut smu = Smu::new(MP1_SEG_DEFAULT);
    let mut delay = BarDelay;
    let prof = if active {
        DpmProfile::DESKTOP_SCANOUT
    } else {
        DpmProfile { min_gfxclk_mhz: None, max_gfxclk_mhz: None, min_socclk_mhz: None, min_fclk_mhz: None, allow_gfxoff: true }
    };
    match smu.dpm_handshake(bar, &mut delay, &prof) {
        Ok(st) => {
            sex_pdx::serial_record!("[display.amd.smu] dpm=ok active={} version={}.{}.{}.{} features={:#x}",
                active as u8, st.version.program, st.version.major, st.version.minor, st.version.debug, st.features);
            true
        }
        Err(e) => {
            sex_pdx::serial_record!("[display.amd.smu] dpm=0 active={} err={:?}", active as u8, e);
            false
        }
    }
}

/// Radeon 8060S / RDNA 3.5 acceleration self-test: checks vendor `0x1002` + DCN 3.5+,
/// prepares GFX1151 PM4 MEC compute 2D blit IB & SDMA 2D surface descriptors in the
/// carve-out scanout region, and runs SMU DPM handshake if BAR5 exposes MP1.
/// Never touches any MMIO when leased device is not AMD (Rule 1).
pub fn gpu_selftest(width: u32, height: u32) -> bool {
    let Ok(id) = sex_pdx::device_identity(df::AMD_SLOT) else { return false };
    let Some(asic) = sex_gpu_amd::identify(id.vendor as u16, id.product as u16).filter(|a| a.apu && a.is_dcn35()) else {
        return false;
    };
    let Ok(regs) = sex_pdx::memory_region_full_view(df::AMD_SLOT, m::QUERY_VIEW | m::READ | m::WRITE) else { return false };
    let Ok(info) = sex_pdx::memory_region_info(df::AMD_SCANOUT_SLOT) else { return false };
    if info.region_id != df::AMD_SCANOUT_REGION_ID { return false; }
    let Ok(so) = sex_pdx::memory_region_full_view(df::AMD_SCANOUT_SLOT, info.rights) else { return false };
    let Some(physical) = so.dma_address else { return false };
    let mut bar = Bar { va: regs.virtual_address, len: regs.length };
    let ap = readout::read_aperture(&mut bar, &asic);
    let pitch = width as u64 * 4;
    let Some(place) = Placement::from_region(&ap, physical, so.length, width as u64, height as u64, pitch) else { return false };

    let smu_ok = amd_dpm_handshake(&mut bar, &asic, true);
    let mut mem = ScanoutMem { va: so.virtual_address, base_gpu: place.display_at(0), len: so.length };
    let src_surf = Surface2d { gpu_addr: place.display_at(0), pitch_bytes: place.stride as u32, width, height };
    let dst_surf = Surface2d { gpu_addr: place.display_at(1), pitch_bytes: place.stride as u32, width, height };
    let stage_off = so.length.saturating_sub(4096) & !255u64;
    let ib_gpu = place.display_at(0) + stage_off;
    let root_gpu = ib_gpu + 512;
    let mut ib = [0u32; 128];
    let root = ComputeBlitRoot {
        dst_addr: dst_surf.gpu_addr,
        src_addr: src_surf.gpu_addr,
        width,
        height,
        dst_pitch_px: (place.stride / 4) as u32,
        src_pitch_px: (place.stride / 4) as u32,
        color: 0x00C0_FFEE,
        op: ComputeBlitRoot::OP_COPY,
    };
    let ib_ok = build_compute_blit_ib(&mut ib, GC_SEG_DEFAULT, ib_gpu + 1024, root_gpu, &root).unwrap_or(0);
    let mut ib_roundtrip = false;
    if ib_ok > 0 && so.length >= 4096 {
        let mut stage = [0u8; 512];
        let nbytes = ib_ok * 4;
        for (i, &w) in ib[..ib_ok].iter().enumerate() {
            stage[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        mem.write(ib_gpu, &stage[..nbytes]);
        mem.flush();
        let mut readback = [0u8; 512];
        mem.read(ib_gpu, &mut readback[..nbytes]);
        ib_roundtrip = readback[..nbytes] == stage[..nbytes];
    }
    let sdma_pkt_ok = src_surf.pixel_addr(0, 0).is_ok()
        && dst_surf.pixel_addr(width - 1, height - 1).is_ok()
        && sex_gpu_amd_accel::sdma::emit::copy(src_surf.gpu_addr, dst_surf.gpu_addr, 4).is_ok();
    sex_pdx::serial_record!(
        "[display.amd.gpu] device={:04x} smu_dpm={} pm4_ib_dwords={} ib_roundtrip={} sdma_pkt_ok={} regs_len={:#x}",
        asic.device, smu_ok as u8, ib_ok, ib_roundtrip as u8, sdma_pkt_ok as u8, regs.length
    );
    ib_ok > 0 && ib_roundtrip && sdma_pkt_ok
}
