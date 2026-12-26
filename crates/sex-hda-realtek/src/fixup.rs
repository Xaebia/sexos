// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Per-laptop fixups: pick one (by subsystem id or pin configs), walk its chain,
//! and turn it into a `Plan` Bell can apply.
//!
//! The picking order and chain walk follow Linux sound/hda/common/auto_parser.c
//! (snd_hda_pick_fixup, snd_hda_pick_pin_fixup, __snd_hda_apply_fixup) and the
//! order alc269_probe uses them in.

use crate::coef::{pinctl, verb, Codec};
use crate::func::{self, Effect};
use crate::tables::{self, Func, FIXUPS};

/// What a fixup does (Linux HDA_FIXUP_*).
#[derive(Clone, Copy, Debug)]
pub enum Kind {
    None,
    /// Pin default-config overrides (nid, config), applied before the codec walk.
    Pins(&'static [(u8, u32)]),
    /// Verbs (nid, verb, payload), applied at probe.
    Verbs(&'static [(u8, u16, u16)]),
    /// Pin control targets (nid, pinctl), applied at probe.
    PinCtls(&'static [(u8, u8)]),
    /// One of Linux's fixup functions; `func` says what we do for it.
    Func(Func),
}

#[derive(Clone, Copy, Debug)]
pub struct Fixup {
    pub name: &'static str,
    pub kind: Kind,
    /// The next fixup in the chain (index into `FIXUPS`).
    pub chain: Option<u16>,
    /// The chained fixup runs before this one, and the walk stops after this one.
    pub before: bool,
}

/// One row of a subsystem-id table.
#[derive(Clone, Copy, Debug)]
pub struct Quirk {
    pub subvendor: u16,
    pub subdevice: u16,
    pub mask: u16,
    /// Match only against the codec's own subsystem id (HDA_CODEC_QUIRK).
    pub codec_ssid: bool,
    pub fixup: u16,
    pub name: &'static str,
}

/// One row of a pin-config table.
#[derive(Clone, Copy, Debug)]
pub struct PinQuirk {
    pub codec: u32,
    pub subvendor: u16,
    pub fixup: u16,
    pub name: &'static str,
    pub pins: &'static [(u8, u32)],
}

/// What identifies a laptop's sound to the tables.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ids {
    /// The codec's vendor/device id (0x10ec0245 ...).
    pub vendor_id: u32,
    /// The HDA controller's PCI subsystem (vendor, device); (0, 0) when unknown.
    pub pci_ssid: (u16, u16),
    /// The codec's own subsystem id (verb F20).
    pub codec_ssid: u32,
}

/// How the fixup was found, for the log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How { PciSsid, CodecSsid, PinMatch, PinFallback, Vendor }

#[derive(Clone, Copy, Debug)]
pub struct Pick {
    pub fixup: u16,
    pub how: How,
    /// The table row's laptop name ("HP EliteBook 840 G8" ...).
    pub name: &'static str,
}

impl Pick {
    pub fn fixup_name(&self) -> &'static str {
        FIXUPS.get(self.fixup as usize).map_or("unknown", |f| f.name)
    }
}

fn quirk_match(vendor: u16, device: u16, q: &Quirk) -> bool {
    q.subvendor == vendor && (q.subdevice == 0 || device & q.mask == q.subdevice)
}

/// snd_hda_pick_fixup without a model string.
fn pick_ssid(ids: &Ids, table: &'static [Quirk]) -> Option<(&'static Quirk, How)> {
    let (pv, pd) = ids.pci_ssid;
    let (cv, cd) = ((ids.codec_ssid >> 16) as u16, ids.codec_ssid as u16);
    for q in table {
        if pv == 0 || pv == 0xffff || pd == 0 || q.codec_ssid {
            if quirk_match(cv, cd, q) { return Some((q, How::CodecSsid)); }
        } else if quirk_match(pv, pd, q) {
            return Some((q, How::PciSsid));
        }
    }
    table.iter().find(|q| quirk_match(cv, cd, q)).map(|q| (q, How::CodecSsid))
}

/// Linux's IGNORE_SEQ_ASSOC: everything but the sequence and association fields.
const IGNORE_SEQ_ASSOC: u32 = !(0x0000_000f | 0x0000_00f0);
/// Port connectivity mask (HDA 1.0a bits 31:30).
const PORT_CONN_MASK: u32 = 0xc000_0000;
/// Port connectivity "no physical connection" (bits 31:30 = 01).
const NOT_CONNECTED: u32 = 0x4000_0000;

/// pin_config_match: `pins` are the codec's (nid, default config) as read.
fn pins_match(codec_pins: &[(u8, u32)], table: &[(u8, u32)], match_all: bool) -> bool {
    for &(nid, cfg) in codec_pins {
        let mut found = false;
        for &(tn, tv) in table {
            if tn != nid { continue; }
            found = true;
            if tv & IGNORE_SEQ_ASSOC == cfg & IGNORE_SEQ_ASSOC
                || (cfg & PORT_CONN_MASK == NOT_CONNECTED && tv & PORT_CONN_MASK == NOT_CONNECTED) {
                break;
            }
            return false;
        }
        if match_all && !found && cfg & PORT_CONN_MASK != NOT_CONNECTED { return false; }
    }
    true
}

fn pick_pins(ids: &Ids, pins: &[(u8, u32)], table: &'static [PinQuirk], all: bool) -> Option<&'static PinQuirk> {
    table.iter().find(|q| {
        ids.codec_ssid & 0xffff_0000 == (q.subvendor as u32) << 16
            && ids.vendor_id == q.codec
            && pins_match(pins, q.pins, all)
    })
}

/// ALC282_FIXUP_ASUS_TX300's id: alc269_probe drops it on ALC294 (the ROG Strix
/// G17 shares the TX300's subsystem id, bko#214101).
fn is_tx300(fixup: u16) -> bool {
    FIXUPS.get(fixup as usize).is_some_and(|f| f.name == "ALC282_FIXUP_ASUS_TX300")
}

/// Pick the fixup the way alc269_probe does: subsystem table, pin table, fallback
/// pin table, vendor table. `pins`: every pin's (nid, default config) as the BIOS
/// left it (before any fixup).
pub fn pick(ids: &Ids, pins: &[(u8, u32)]) -> Option<Pick> {
    if let Some((q, how)) = pick_ssid(ids, &tables::QUIRKS) {
        if !(ids.vendor_id == 0x10ec0294 && is_tx300(q.fixup)) {
            return Some(Pick { fixup: q.fixup, how, name: q.name });
        }
    }
    if let Some(q) = pick_pins(ids, pins, &tables::PIN_QUIRKS, true) {
        return Some(Pick { fixup: q.fixup, how: How::PinMatch, name: q.name });
    }
    if let Some(q) = pick_pins(ids, pins, &tables::FALLBACK_PIN_QUIRKS, false) {
        return Some(Pick { fixup: q.fixup, how: How::PinFallback, name: q.name });
    }
    pick_ssid(ids, &tables::VENDOR_QUIRKS).map(|(q, _)| Pick { fixup: q.fixup, how: How::Vendor, name: q.name })
}

/// Visit the chain from `id` in the order Linux applies it (__snd_hda_apply_fixup:
/// at most 10 deep, chained_before runs first and ends the walk).
pub fn walk(id: u16, f: &mut impl FnMut(&'static Fixup)) { walk_at(id, 0, f) }

fn walk_at(mut id: u16, mut depth: u32, f: &mut impl FnMut(&'static Fixup)) {
    loop {
        let Some(fix) = FIXUPS.get(id as usize) else { return; };
        depth += 1;
        if depth > 10 { return; }
        if fix.before {
            if let Some(c) = fix.chain { walk_at(c, depth, f); }
        }
        f(fix);
        match fix.chain {
            Some(c) if !fix.before => id = c,
            _ => return,
        }
    }
}

/// An LED the codec drives (Linux mute_led_coef, gpio_*_led_mask, *_led_nid).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Led {
    /// Coefficient `idx` of node 0x20: `on` / `off` under `mask`.
    Coef { idx: u16, mask: u16, on: u16, off: u16 },
    /// Codec GPIO bits `mask` (high = LED lit, unless inverted).
    Gpio { mask: u8 },
    /// A pin's VREF: 80% = lit, Hi-Z = dark.
    Vref { pin: u8 },
}

const MAX_PINS: usize = 24;
const MAX_VERBS: usize = 64;
const MAX_FUNCS: usize = 8;

/// Everything a fixup chain asks for, ready to apply.
#[derive(Clone, Debug)]
pub struct Plan {
    pub pick: Option<Pick>,
    pub pins: [(u8, u32); MAX_PINS],
    pub pin_count: usize,
    pub verbs: [(u8, u16, u16); MAX_VERBS],
    pub verb_count: usize,
    pub pinctls: [(u8, u8); MAX_PINS],
    pub pinctl_count: usize,
    /// Pin-to-converter overrides (snd_hda_override_conn_list): (nid, converters).
    pub conns: [(u8, [u8; 4], u8); 4],
    pub conn_count: usize,
    pub gpio_mask: u8,
    pub gpio_dir: u8,
    pub gpio_data: u8,
    pub mute_led: Option<Led>,
    pub mute_polarity: bool,
    pub mic_led: Option<Led>,
    pub mic_polarity: bool,
    /// Internal mic boost limited to steps 0..1 (noisy above).
    pub limit_int_mic_boost: bool,
    /// Digital mic with one inverted channel: record the left channel only.
    pub inv_dmic: bool,
    /// The codec wants headset-mode handling (combo jack mic) Bell does not do yet.
    pub headset_mode: bool,
    /// The laptop has smart amps on I2C/SPI (CS35L41, TAS2781, AW88399...): the
    /// speakers stay silent until their driver exists.
    pub external_amp: Option<&'static str>,
    /// Functions in the chain we do not carry out (for the log; first 8).
    pub not_carried: [Option<Func>; MAX_FUNCS],
    /// The chain was longer than the arrays above (log it; nothing is dropped
    /// silently).
    pub overflow: bool,
}

impl Plan {
    pub const fn empty() -> Plan {
        Plan { pick: None, pins: [(0, 0); MAX_PINS], pin_count: 0, verbs: [(0, 0, 0); MAX_VERBS], verb_count: 0,
            pinctls: [(0, 0); MAX_PINS], pinctl_count: 0, conns: [(0, [0; 4], 0); 4], conn_count: 0,
            gpio_mask: 0, gpio_dir: 0, gpio_data: 0, mute_led: None, mute_polarity: false,
            mic_led: None, mic_polarity: false, limit_int_mic_boost: false, inv_dmic: false,
            headset_mode: false, external_amp: None, not_carried: [None; MAX_FUNCS], overflow: false }
    }

    /// Build the plan for `pick` (None: nothing to do).
    pub fn new(pick: Option<Pick>) -> Plan {
        let mut p = Plan::empty();
        p.pick = pick;
        let Some(pk) = pick else { return p };
        if (pk.fixup as usize) >= FIXUPS.len() {
            p.overflow = true;
            return p;
        }
        walk(pk.fixup, &mut |fix| p.add(fix));
        p
    }

    fn add(&mut self, fix: &'static Fixup) {
        match fix.kind {
            Kind::None => {}
            Kind::Pins(list) => for &(nid, cfg) in list {
                // A later fixup's config for the same pin wins (Linux overwrites).
                if let Some(e) = self.pins[..self.pin_count].iter_mut().find(|e| e.0 == nid) { e.1 = cfg; }
                else if self.pin_count < MAX_PINS { self.pins[self.pin_count] = (nid, cfg); self.pin_count += 1; }
                else { self.overflow = true; }
            },
            Kind::Verbs(list) => for &v in list {
                if self.verb_count < MAX_VERBS { self.verbs[self.verb_count] = v; self.verb_count += 1; }
                else { self.overflow = true; }
            },
            Kind::PinCtls(list) => for &v in list {
                if self.pinctl_count < MAX_PINS { self.pinctls[self.pinctl_count] = v; self.pinctl_count += 1; }
                else { self.overflow = true; }
            },
            Kind::Func(f) => {
                let mut carried = false;
                for e in func::effects(f) {
                    carried = true;
                    self.effect(*e);
                }
                if !carried { self.not_carried(f); }
            }
        }
    }

    fn not_carried(&mut self, f: Func) {
        if self.not_carried.contains(&Some(f)) { return; }
        match self.not_carried.iter_mut().find(|s| s.is_none()) {
            Some(slot) => *slot = Some(f),
            None => self.overflow = true,
        }
    }

    fn effect(&mut self, e: Effect) {
        match e {
            Effect::Nothing => {}
            Effect::MuteLed(l) => self.mute_led = Some(l),
            Effect::MicLed(l) => self.mic_led = Some(l),
            Effect::MutePolarity(p) => self.mute_polarity = p,
            Effect::MicPolarity(p) => self.mic_polarity = p,
            Effect::Gpio { mask, dir, data } => { self.gpio_mask |= mask; self.gpio_dir |= dir; self.gpio_data |= data; }
            Effect::Conn(nid, list) => {
                if list.len() > 4 {
                    self.overflow = true;
                    return;
                }
                let mut c = [0u8; 4];
                c[..list.len()].copy_from_slice(list);
                let n = self.conn_count.min(self.conns.len());
                if let Some(existing) = self.conns[..n].iter_mut().find(|e| e.0 == nid) {
                    *existing = (nid, c, list.len() as u8);
                } else if self.conn_count < self.conns.len() {
                    self.conns[self.conn_count] = (nid, c, list.len() as u8);
                    self.conn_count += 1;
                } else { self.overflow = true; }
            }
            Effect::LimitIntMicBoost => self.limit_int_mic_boost = true,
            Effect::InvDmic => self.inv_dmic = true,
            Effect::HeadsetMode => self.headset_mode = true,
            Effect::ExternalAmp(name) => self.external_amp = Some(name),
        }
    }

    pub fn pins(&self) -> &[(u8, u32)] { &self.pins[..self.pin_count.min(MAX_PINS)] }
    pub fn verbs(&self) -> &[(u8, u16, u16)] { &self.verbs[..self.verb_count.min(MAX_VERBS)] }
    pub fn pinctls(&self) -> &[(u8, u8)] { &self.pinctls[..self.pinctl_count.min(MAX_PINS)] }
    pub fn conn(&self, nid: u8) -> Option<&[u8]> {
        self.conns[..self.conn_count.min(self.conns.len())].iter().find(|c| c.0 == nid).map(|c| &c.1[..(c.2 as usize).min(4)])
    }
    pub fn is_empty(&self) -> bool { self.pick.is_none() }

    /// Linux HDA_FIXUP_ACT_PRE_PROBE: pin configs, before the codec walk reads them.
    pub fn apply_pre_probe(&self, c: &mut impl Codec) {
        for &(nid, cfg) in self.pins() { c.set_pin_config(nid, cfg); }
    }

    /// Linux HDA_FIXUP_ACT_PROBE: fixup verbs and pin controls.
    pub fn apply_probe(&self, c: &mut impl Codec) {
        let mut coef_nids = [(0u8, false); 8];
        let mut coef_count = 0usize;
        for &(nid, v, p) in self.verbs() {
            let v32 = v as u32;
            if v32 == verb::SET_COEF_INDEX {
                let ok = c.write_ok(nid, v32, p as u32);
                if let Some(slot) = coef_nids[..coef_count].iter_mut().find(|s| s.0 == nid) {
                    slot.1 = ok;
                } else if coef_count < coef_nids.len() {
                    coef_nids[coef_count] = (nid, ok);
                    coef_count += 1;
                }
            } else if v32 == verb::SET_PROC_COEF {
                if coef_nids[..coef_count].iter().find(|s| s.0 == nid).is_none_or(|s| s.1) {
                    c.write(nid, v32, p as u32);
                }
            } else {
                c.write(nid, v32, p as u32);
            }
        }
        for &(nid, ctl) in self.pinctls() { c.write(nid, verb::SET_PIN_WIDGET_CONTROL, ctl as u32); }
    }

    /// alc_auto_init_amp's GPIO part (alc_write_gpio), run at every init.
    pub fn apply_gpio(&self, c: &mut impl Codec, afg: u8, data: u8) {
        if self.gpio_mask == 0 { return; }
        c.write(afg, verb::SET_GPIO_MASK, self.gpio_mask as u32);
        c.write(afg, verb::SET_GPIO_DIRECTION, self.gpio_dir as u32);
        c.write(afg, verb::SET_GPIO_DATA, data as u32);
    }

    /// Light the mute LED when `muted` (Linux coef/gpio/vref_mute_led_set).
    /// `gpio_data`: the codec's current GPIO data byte, updated in place.
    pub fn set_mute_led(&self, c: &mut impl Codec, afg: u8, gpio_data: &mut u8, muted: bool) {
        if let Some(l) = self.mute_led { led(c, afg, gpio_data, l, self.mute_polarity, muted); }
    }
    /// Light the mic-mute LED when the microphone is muted.
    pub fn set_mic_led(&self, c: &mut impl Codec, afg: u8, gpio_data: &mut u8, muted: bool) {
        if let Some(l) = self.mic_led { led(c, afg, gpio_data, l, self.mic_polarity, muted); }
    }
}

fn led(c: &mut impl Codec, afg: u8, gpio_data: &mut u8, l: Led, polarity: bool, lit: bool) {
    match l {
        Led::Coef { idx, mask, on, off } => {
            let on_ = lit != polarity;
            c.update_coef(idx as u32, mask as u32, if on_ { on } else { off } as u32);
        }
        Led::Gpio { mask } => {
            // alc_update_gpio_led(mask, polarity, enabled = !lit): the bit is set
            // when !enabled, after the polarity flip. Only commit gpio_data if
            // the codec answered the write so state never desyncs on bus error.
            let enabled = !lit != polarity;
            let new = if !enabled { *gpio_data | mask } else { *gpio_data & !mask };
            if new != *gpio_data && c.write_ok(afg, verb::SET_GPIO_DATA, new as u32) {
                *gpio_data = new;
            }
        }
        Led::Vref { pin } => {
            let on_ = lit != polarity;
            let Some(cur) = c.verb(pin, verb::GET_PIN_WIDGET_CONTROL, 0).filter(|&v| v != u32::MAX) else {
                return;
            };
            let v = ((cur & 0xff) & !pinctl::VREFEN) | if on_ { pinctl::VREF_80 } else { pinctl::VREF_HIZ };
            c.write(pin, verb::SET_PIN_WIDGET_CONTROL, v);
        }
    }
}
