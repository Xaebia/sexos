// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The wired modeset flow (slice A5d): from a sink's EDID to a head that
//! scans our framebuffer.
//!
//! * [`choose`]: the mode to light: the EDID's preferred detailed timing, or
//!   for a clone head the best one the shared framebuffer covers.
//! * [`seamless`]: firmware already runs that timing on the head (amdgpu's
//!   seamless boot, `dc_validate_boot_timing`): no modeset, only a takeover.
//! * [`light`]: back end ([`modeset::set_mode`] / [`modeset::enable_with`])
//!   then the front end of every ODM slice ([`pipe::program`]) under the
//!   OTG's update lock, and the DPG pattern off (`dcn20_program_front_end_for_ctx`
//!   -> `dcn20_program_pipe`, which unblanks first).
//! * [`Mirror`]: a clone head's pipes, flipped to the same buffer as the
//!   primary chain (sexdisplay's Intel path has no second head either; clone
//!   is the only multi-head shape it can show).

use crate::asic::Asic;
use crate::atom::Host;
use crate::cmdtable::{Depth, Signal};
use crate::edid::{self, Detailed};
use crate::modeset::{self, Aux, Ctx, Failed, GlobalSync, Head, Hdmi, Lit, Request, Sink, Timing, Why};
use crate::pipe::{self, Output, Plane, Rect, Template};
use crate::readout::{read_otg, OtgReadout};
use crate::{plane, Error, Mmio};

/// The framebuffer every head scans: linear XRGB8888.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scanout { pub address: u64, pub pitch_px: u32, pub width: u32, pub height: u32 }

/// A timing the framebuffer can feed (the head shows its top-left corner).
pub fn fits(t: &Timing, s: &Scanout) -> bool { t.h_active <= s.width && t.v_active <= s.height && t.h_active <= s.pitch_px }

/// The mode to light. For the panel (`clone_of` = None) DRM's preferred
/// mode. For a clone head: a detailed mode of exactly the framebuffer's size,
/// else the preferred mode if it fits, else the largest that fits.
pub fn choose(edid_bytes: &[u8], clone_of: Option<&Scanout>) -> Option<Detailed> {
    let preferred = edid::preferred(edid_bytes).ok()?;
    let Some(s) = clone_of else { return Some(preferred) };
    let mut exact = None;
    let mut largest: Option<Detailed> = None;
    let _ = edid::for_each_detailed(edid_bytes, |d| {
        if d.interlaced || !fits(&d.timing, s) { return; }
        if d.timing.h_active == s.width && d.timing.v_active == s.height && exact.is_none() { exact = Some(d); }
        let area = |x: &Detailed| x.timing.h_active * x.timing.v_active;
        if largest.as_ref().is_none_or(|l| area(&d) > area(l)) { largest = Some(d); }
    });
    exact.or(fits(&preferred.timing, s).then_some(preferred)).or(largest)
}

/// Firmware's OTG already runs `t` (same active, sync and totals, polarities).
pub fn same_timing(o: &OtgReadout, t: &Timing) -> bool {
    let want_h = [t.h_active, t.h_active + t.h_front, t.h_active + t.h_front + t.h_sync, t.h_total()];
    let want_v = [t.v_active, t.v_active + t.v_front, t.v_active + t.v_front + t.v_sync, t.v_total()];
    let pol = ((t.hsync_positive as u8) * crate::readout::FLAG_HSYNC_POSITIVE) | ((t.vsync_positive as u8) * crate::readout::FLAG_VSYNC_POSITIVE);
    o.enabled && o.h().map(|h| h.map(u32::from)) == Some(want_h) && o.v().map(|v| v.map(u32::from)) == Some(want_v)
        && o.flags & (crate::readout::FLAG_HSYNC_POSITIVE | crate::readout::FLAG_VSYNC_POSITIVE) == pol
}

/// Seamless boot: the head's OTG is lit at `t`, so the takeover path keeps it.
pub fn seamless(m: &mut impl Mmio, asic: &Asic, otg: u32, t: &Timing) -> bool { same_timing(&read_otg(m, asic, otg), t) }

/// The planes of a head: one pipe per OPP (pipe index = OPP index, as DC
/// pairs them), each fetching its ODM slice of the framebuffer's top-left.
pub fn planes(h: &Head, t: &Timing, s: &Scanout) -> Result<[Option<Plane>; 2], Error> {
    if !fits(t, s) || s.address & 0xFF != 0 { return Err(Error::BadArgument); }
    let n = h.opp_count.clamp(1, 2);
    if t.h_active % n != 0 { return Err(Error::NotSupported); }
    let w = t.h_active / n;
    let mut out = [None; 2];
    for (i, slot) in out.iter_mut().enumerate().take(n as usize) {
        let opp = h.opps[i];
        *slot = Some(Plane {
            pipe: opp, otg: h.otg, opp, address: s.address, pitch_px: s.pitch_px,
            viewport: Rect { x: w * i as u32, y: 0, width: w, height: t.v_active },
            mpc_width: w, mpc_height: t.v_active,
        });
    }
    Ok(out)
}

/// The stream side of [`pipe::Output`].
pub fn output(h: &Head, t: &Timing, sync: &GlobalSync, limited: bool) -> Output {
    let bpc = match t.depth { Depth::Bpc6 => 6, Depth::Bpc8 => 8, Depth::Bpc10 => 10, Depth::Bpc12 => 12, Depth::Bpc16 => 16 };
    Output {
        limited, expand: matches!(h.signal, Signal::Hdmi | Signal::DisplayPort), bpc,
        vstartup: sync.vstartup_start, vready_offset: sync.vready_offset, vupdate_width: sync.vupdate_width,
        vupdate_offset: sync.vupdate_offset, htotal: t.h_total(), vblank_end: t.v_total() - t.v_front - t.v_active,
    }
}

/// Program the front end of a lit head and show it: OTG locked, DPG off,
/// every slice's pipe, unlock (everything latches on one vupdate).
pub fn front_end<H: Host>(m: &mut H, asic: &Asic, seg3: u32, h: &Head, t: &Timing, sync: &GlobalSync, s: &Scanout, tpl: &Template, limited: bool) -> Result<(), Error> {
    let ps = planes(h, t, s)?;
    for p in ps.iter().flatten() { if pipe::det_size(m, p.pipe) == 0 { return Err(Error::NotSupported); } }
    let out = output(h, t, sync, limited);
    plane::otg_lock(m, asic, h.otg);
    modeset::show_planes(m, h);
    let mut r = Ok(());
    for p in ps.iter().flatten() {
        r = pipe::program(m, seg3, p, &out, tpl);
        if r.is_err() { break; }
    }
    plane::otg_unlock(m, asic, h.otg);
    r
}

/// Light `req` on its head and make it scan `s`. `lit` is what the head runs
/// now (torn down first); `tpl` comes from a pipe firmware lit.
#[allow(clippy::too_many_arguments)]
pub fn light<H: Host, A: Aux>(ctx: &mut Ctx<'_, '_, '_, H, A>, asic: &Asic, seg3: u32, lit: Option<&Lit>, req: &Request, sink: Option<&Sink>,
    hdmi: Option<&Hdmi>, s: &Scanout, tpl: &Template) -> Result<Lit, Failed> {
    light_with_audio(ctx, asic, seg3, lit, req, sink, hdmi, None, s, tpl)
}

/// [`light`] with the sink's audio ([`modeset::enable_with_audio`]).
#[allow(clippy::too_many_arguments)]
pub fn light_with_audio<H: Host, A: Aux>(ctx: &mut Ctx<'_, '_, '_, H, A>, asic: &Asic, seg3: u32, lit: Option<&Lit>, req: &Request, sink: Option<&Sink>,
    hdmi: Option<&Hdmi>, audio: Option<&crate::audio::Stream>, s: &Scanout, tpl: &Template) -> Result<Lit, Failed> {
    if !fits(&req.timing, s) { return Err(Failed { step: "dc_validate_plane", why: Why::Unsupported }); }
    if let Some(l) = lit { modeset::teardown(ctx, l)?; }
    let done = modeset::enable_with_audio(ctx, req, sink, hdmi, audio)?;
    let limited = hdmi.is_some_and(|x| crate::infoframe::limited_range(&x.sink, x.avi.sb[4]));
    front_end(ctx.m, asic, seg3, &req.head, &req.timing, &req.sync, s, tpl, limited)
        .map_err(|e| Failed { step: "dcn20_program_front_end_for_ctx", why: Why::Register(e) })?;
    Ok(done)
}

/// A clone head's pipes, flipped with the primary chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mirror { pub otg: u32, pub pipes: [Option<u32>; 2], pub width: u32, pub height: u32 }
impl Mirror {
    pub fn new(h: &Head, t: &Timing) -> Mirror {
        let mut pipes = [None; 2];
        for (i, slot) in pipes.iter_mut().enumerate().take(h.opp_count.clamp(1, 2) as usize) { *slot = Some(h.opps[i]); }
        Mirror { otg: h.otg, pipes, width: t.h_active, height: t.v_active }
    }
    /// Arm the flip of every pipe to `address` under the OTG lock.
    pub fn flip(&self, m: &mut impl Mmio, asic: &Asic, address: u64) -> Result<(), Error> {
        plane::otg_lock(m, asic, self.otg);
        let r = self.pipes.iter().flatten().try_for_each(|p| plane::flip(m, *p, address));
        plane::otg_unlock(m, asic, self.otg);
        r
    }
    /// Wait (bounded) for the last flip to latch on every pipe.
    pub fn wait(&self, m: &mut impl Mmio, asic: &Asic, budget: u32) -> Result<(), Error> {
        crate::takeover::wait_latched(m, asic, self.otg, &self.pipes, budget)
    }
    /// Stop fetching (sink unplugged): `hubp2_set_blank_regs(true)` on every
    /// pipe (wait for no outstanding request, then blank).
    pub fn blank<H: Host>(&self, m: &mut H) {
        use crate::dcn35::hubp;
        for p in self.pipes.iter().flatten() {
            let r = hubp::at(*p, hubp::DCHUBP_CNTL);
            if m.read(r) != 0 {
                for _ in 0..100_000 {
                    if m.read(r) & NO_OUTSTANDING_REQ != 0 { break; }
                    m.delay_us(1);
                }
            }
            crate::dcn35::update(m, r, &[(hubp::BLANK_EN, 1), (hubp::TTU_DISABLE, 0)]);
        }
    }
}

/// HUBP_NO_OUTSTANDING_REQ (DCHUBP_CNTL bit 1).
pub const NO_OUTSTANDING_REQ: u32 = 1 << 1;

/// The head a VBIOS path is lit on: the stream encoder (DIG front end) is
/// the path's own transmitter, as DC prefers (`find_first_free_match_stream_enc_for_link`
/// takes the engine matching the link's transmitter first).
pub fn head_for(p: &crate::vbios::Path, otg: u32, opps: [u32; 2], opp_count: u32) -> Option<Head> {
    use crate::vbios::Connector;
    let phy = p.transmitter? as u32;
    let signal = match p.connector {
        Connector::Edp => Signal::Edp,
        Connector::Hdmi => Signal::Hdmi,
        Connector::DisplayPort | Connector::UsbC => Signal::DisplayPort,
        _ => return None,
    };
    Some(Head { otg, opps, opp_count, dig: phy, phy, hpd: p.hpd, connector: Connector::dc_id(p.object), encoder_object: p.encoder as u8, signal })
}

/// The first free pipe (`acquire_first_free_pipe`: pipe i owns OTG i, OPP i,
/// HUBP/DPP/MPCC i): its OTG off and no HUBP fetching for it or from it. A
/// HUBP counts as fetching when it is unblanked, has a surface address and
/// feeds a running OTG.
pub fn free_pipe(m: &mut impl Mmio, asic: &Asic) -> Option<u32> {
    let mut used = 0u32;
    for p in 0..asic.pipes {
        let h = crate::readout::read_hubp(m, p);
        if h.enabled && h.address != 0 && read_otg(m, asic, h.otg).enabled { used |= 1 << p | 1 << h.otg; }
    }
    (0..asic.pipes.min(asic.otgs)).find(|&i| used & 1 << i == 0 && !read_otg(m, asic, i).enabled)
}

/// The timing firmware runs on an OTG, in [`Timing`] form (for a teardown;
/// the pixel clock is the caller's).
pub fn firmware_timing(o: &OtgReadout, pixel_khz: u32) -> Option<Timing> {
    let (h, v) = (o.h()?, o.v()?);
    let part = |a: [u16; 4]| (a[0] as u32, (a[1] - a[0]) as u32, (a[2] - a[1]) as u32, (a[3] - a[2]) as u32);
    let (ha, hf, hs, hb) = part(h);
    let (va, vf, vs, vb) = part(v);
    Some(Timing { pixel_khz, h_active: ha, h_front: hf, h_sync: hs, h_back: hb, v_active: va, v_front: vf, v_sync: vs, v_back: vb,
        hsync_positive: o.flags & crate::readout::FLAG_HSYNC_POSITIVE != 0, vsync_positive: o.flags & crate::readout::FLAG_VSYNC_POSITIVE != 0,
        depth: Depth::Bpc8 })
}

/// OTG global sync for a head DML never planned: firmware's values from the
/// lit head, with VSTARTUP kept inside the new mode's vertical blank
/// (ledger G4).
pub fn borrowed_sync(firmware: &GlobalSync, t: &Timing) -> GlobalSync {
    let blank = t.v_total() - t.v_active;
    GlobalSync { vstartup_start: firmware.vstartup_start.min(blank.saturating_sub(1)), ..*firmware }
}
