// SPDX-License-Identifier: GPL-3.0-only
//! ACPI-WMI devices (`PNP0C14`) and the vendor services built on them: Alienware Command
//! Center fans, temperatures and thermal profiles, Dell hotkey events and charge modes,
//! and ASUS thermal modes, charge limit, keyboard light, fans and hotkeys.
//!
//! `_WDG` parsing and the vendor protocols live in `sex_laptop::{wmi, awcc, dell_wmi, asus}`;
//! this file only runs the AML: `WMxx(instance, method, buffer)` and `_WED(notify)`.
use crate::{bounded, eval, Aml};
use acpi::aml::namespace::AmlName;
use acpi::aml::object::{Object, WrappedObject};
use alloc::vec::Vec;
use sex_laptop::profile::Profile;
use sex_laptop::wmi::{self as wmi_data, guids, Block};
use sex_laptop::{asus, awcc, dell_smbios, dell_wmi, smbios};
use sex_pdx::serial_println;

pub struct Device { pub path: AmlName, wdg: Vec<u8> }

impl Device {
    fn block(&self, guid: &[u8; 16]) -> Option<Block> { wmi_data::find(&self.wdg, guid) }
}

/// Every WMI device and its blocks, logged once.
pub fn find(aml: &Aml, all: &[AmlName]) -> Vec<Device> {
    let mut out = Vec::new();
    for dev in all.iter().filter(|p| crate::ids_of(aml, p).iter().any(|i| i == "PNP0C14")).take(8) {
        let wdg = match eval(aml, dev, "_WDG", Vec::new()).as_deref() {
            Some(Object::Buffer(b)) => b.clone(),
            _ => continue,
        };
        for b in wmi_data::blocks(&wdg) {
            let mut text = [0u8; 36];
            wmi_data::guid_text(&b.guid, &mut text);
            serial_println!("[sexacpi.wmi] path={} guid={} name={} id={:02x}{:02x} instances={} flags={:#x}",
                dev, core::str::from_utf8(&text).unwrap_or("?"), wmi_data::known(&b.guid).unwrap_or("unknown"),
                b.id[0], b.id[1], b.instances, b.flags);
        }
        out.push(Device { path: dev.clone(), wdg });
    }
    out
}

fn word_of(o: &Object) -> Option<u32> {
    match o {
        Object::Integer(v) => Some(*v as u32),
        Object::Buffer(b) if b.len() >= 4 => Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        _ => None,
    }
}

/// `WMAX` on one device.
struct Wmax<'a> { aml: &'a Aml, dev: &'a AmlName, method: [u8; 4] }

impl awcc::Firmware for Wmax<'_> {
    fn call(&mut self, method: u32, a: u32) -> Option<u32> {
        let name = core::str::from_utf8(&self.method).ok()?;
        let args = alloc::vec![
            WrappedObject::new(Object::Integer(0)),
            WrappedObject::new(Object::Integer(method as u64)),
            WrappedObject::new(Object::Buffer(a.to_le_bytes().to_vec())),
        ];
        bounded(|| eval(self.aml, self.dev, name, args)).as_deref().and_then(word_of)
    }
}

/// The Alienware fan controller, when the machine has one.
pub struct Awcc { dev: AmlName, method: [u8; 4], pub inventory: awcc::Inventory, pub last: awcc::Reading, reads: u32,
    /// The boost each fan has now (written by [`Awcc::steer`]).
    boost: [u8; awcc::MAX_RESOURCES],
    /// The profile we left for G-Mode's fan table (`awcc::rescue`), and the hot readings so far.
    rescued_from: Option<u8>, hot_reads: u16,
    /// How hard the fans work (`CTL_FANS`); `dirty` rewrites every boost on the next
    /// reading (after a profile change or a wake the firmware may have dropped them).
    pub fans: awcc::Fans, dirty: bool,
    /// The desktop sleeps (lid shut or Sleep): no fan floor, heat curves only.
    asleep: bool,
    /// Asleep: whether the floor came back with heat (`awcc::sleep_floor`), and the profile
    /// to go back to on wake (balanced while asleep: performance kept them up, v660).
    sleep_floor: bool, wake_profile: Option<u8> }

impl Awcc {
    pub fn find(aml: &Aml, devices: &[Device]) -> Option<Self> {
        let (dev, block) = devices.iter().find_map(|d| d.block(&guids::ALIENWARE_WMAX).map(|b| (d, b)))?;
        let method = block.method_name()?;
        let mut fw = Wmax { aml, dev: &dev.path, method };
        let Some(inventory) = awcc::probe(&mut fw) else {
            serial_println!("[sexacpi.awcc] path={} method={} answered=0", dev.path, core::str::from_utf8(&method).unwrap_or("?"));
            return None;
        };
        let last = awcc::read(&mut fw, &inventory);
        let current = last.profile.and_then(awcc::kind).map_or("unknown", awcc::kind_name);
        serial_println!("[sexacpi.awcc] path={} method={} description={:#010x} fans={} sensors={} profiles={} current={}",
            dev.path, core::str::from_utf8(&method).unwrap_or("?"), inventory.description.word(),
            inventory.fan_count, inventory.sensor_count, inventory.profile_count, current);
        for (i, f) in inventory.fans().iter().enumerate() {
            serial_println!("[sexacpi.awcc.fan] id={:#04x} name={} rpm={} min={} max={}", f.id, awcc::fan_name(f.id), last.rpm[i].map_or(-1, |v| v as i32), f.min_rpm, f.max_rpm);
        }
        for (i, s) in inventory.sensors().iter().enumerate() {
            serial_println!("[sexacpi.awcc.temp] id={:#04x} name={} celsius={}", s, awcc::sensor_name(*s), last.celsius[i].map_or(-1, |c| c as i32));
        }
        for p in inventory.profiles() {
            serial_println!("[sexacpi.awcc.profile] id={:#04x} kind={}", p, awcc::kind(*p).map_or("unknown", awcc::kind_name));
        }
        // Fans always on, aiming for about 70 °C (Andreas 2026-12-25) on Alienware laptops
        // with two or more fans. Not by G-Mode in the profile list: the x17 R1 lists five
        // profiles without it (v649) yet has the G-Mode key. Other vendors never get here.
        let fans = awcc::default_fans(&inventory);
        serial_println!("[sexacpi.awcc.fans] mode={} why=default", fans.name());
        // G-Mode outlives a restart in the firmware (lid test 12-25: a rescue was on when the
        // machine was restarted, and the next boot kept G-Mode for good). Take a G-Mode found
        // at start as a rescue in progress: it ends at the leave temperature, back to balanced.
        let balanced = inventory.profiles().iter().copied().find(|&p| awcc::kind(p) == Some(awcc::Kind::Balanced));
        let rescued_from = (fans != awcc::Fans::Firmware && last.profile.and_then(awcc::kind) == Some(awcc::Kind::GMode)).then_some(balanced).flatten();
        if let Some(b) = rescued_from { serial_println!("[sexacpi.awcc.rescue] step=adopt found=gmode back_to={:#04x}", b); }
        Some(Self { dev: dev.path.clone(), method, inventory, last, reads: 0, boost: [0; awcc::MAX_RESOURCES], rescued_from, hot_reads: 0, fans, dirty: true, asleep: false, sleep_floor: false, wake_profile: None })
    }

    fn fw<'a>(&'a self, aml: &'a Aml) -> Wmax<'a> { Wmax { aml, dev: &self.dev, method: self.method } }

    /// New fan speeds and temperatures; a summary line about once a minute.
    pub fn refresh(&mut self, aml: &Aml) {
        let r = awcc::read(&mut self.fw(aml), &self.inventory);
        self.reads = self.reads.wrapping_add(1);
        if self.reads % 60 == 1 || r.profile != self.last.profile {
            let mut fans = alloc::string::String::new();
            for (i, f) in self.inventory.fans().iter().enumerate() { fans.push_str(&alloc::format!("{}:{} ", awcc::fan_name(f.id), r.rpm[i].map_or(-1, |v| v as i32))); }
            let mut temps = alloc::string::String::new();
            for (i, s) in self.inventory.sensors().iter().enumerate() {
                temps.push_str(&alloc::format!("{}:{} ", awcc::sensor_name(*s), r.celsius[i].map_or(-1, |c| c as i32)));
            }
            serial_println!("[sexacpi.awcc.reading] rpm={} celsius={} profile={} boost={:?}", fans.trim_end(), temps.trim_end(),
                r.profile.and_then(awcc::kind).map_or("unknown", awcc::kind_name), &self.boost[..self.inventory.fan_count]);
        }
        if r.profile != self.last.profile { self.dirty = true; }
        self.last = r;
        self.steer(aml);
        self.rescue(aml);
    }

    /// Full fan speed when the full boost is not enough: G-Mode's own fan table while it
    /// stays very hot, then back to the profile that was on (`awcc::rescue`).
    fn rescue(&mut self, aml: &Aml) {
        let inv = self.inventory;
        let act = awcc::rescue(&inv, &self.last, &self.boost, self.rescued_from, &mut self.hot_reads, self.fans);
        let celsius = |id: u8| inv.sensors().iter().position(|s| *s == id).and_then(|k| self.last.celsius[k]).map_or(-1, |c| c as i32);
        let (cpu, gpu, rpm) = (celsius(0x01), celsius(0x06), self.last.rpm[0].map_or(-1, |v| v as i32));
        match act {
            awcc::Rescue::Stay => {}
            awcc::Rescue::Forget => {
                serial_println!("[sexacpi.awcc.rescue] step=forget profile={} cpu={} gpu={}", self.last.profile.and_then(awcc::kind).map_or("unknown", awcc::kind_name), cpu, gpu);
                self.rescued_from = None;
            }
            awcc::Rescue::Enter => {
                let Some(from) = self.last.profile else { return };
                let gmode = inv.profiles().iter().copied().find(|&p| awcc::kind(p) == Some(awcc::Kind::GMode)).unwrap_or(awcc::PROFILE_GMODE);
                let ok = awcc::activate(&mut self.fw(aml), &inv, gmode);
                serial_println!("[sexacpi.awcc.rescue] step=enter from={} cpu={} gpu={} rpm={} ok={}", awcc::kind(from).map_or("unknown", awcc::kind_name), cpu, gpu, rpm, ok as u8);
                if ok { self.rescued_from = Some(from); self.reads = 0; }
            }
            awcc::Rescue::Leave => {
                let Some(from) = self.rescued_from else { return };
                let ok = awcc::activate(&mut self.fw(aml), &inv, from);
                serial_println!("[sexacpi.awcc.rescue] step=leave to={} cpu={} gpu={} rpm={} ok={}", awcc::kind(from).map_or("unknown", awcc::kind_name), cpu, gpu, rpm, ok as u8);
                // A refused switch back is tried again on the next reading.
                if ok { self.rescued_from = None; self.reads = 0; }
            }
        }
    }

    /// Speeds the fans up earlier than the balanced firmware curve does (`awcc::steer`):
    /// a boost on top of that curve, so the firmware's own protection stays in charge.
    fn steer(&mut self, aml: &Aml) {
        if self.asleep {
            let on = awcc::sleep_floor(awcc::hottest(&self.inventory, &self.last), self.sleep_floor);
            if on != self.sleep_floor { serial_println!("[sexacpi.awcc.fans] asleep=1 floor={} hottest={}", on as u8, awcc::hottest(&self.inventory, &self.last).map_or(-1, |c| c as i32)); }
            self.sleep_floor = on;
        }
        let want = awcc::steer_fans(&self.inventory, &self.last, &self.boost, self.fans, self.asleep && !self.sleep_floor);
        let inv = self.inventory;
        let dirty = core::mem::take(&mut self.dirty);
        for (i, f) in inv.fans().iter().enumerate() {
            if want[i] == self.boost[i] && !dirty { continue; }
            let ok = awcc::set_boost(&mut self.fw(aml), &inv, f.id, want[i]);
            let celsius = |id: u8| inv.sensors().iter().position(|s| *s == id).and_then(|k| self.last.celsius[k]).map_or(-1, |c| c as i32);
            serial_println!("[sexacpi.awcc.boost] fan={} from={} to={} cpu={} gpu={} rpm={} profile={} ok={}", awcc::fan_name(f.id), self.boost[i], want[i],
                celsius(0x01), celsius(0x06), self.last.rpm[i].map_or(-1, |v| v as i32),
                self.last.profile.and_then(awcc::kind).map_or("unknown", awcc::kind_name), ok as u8);
            // A refused write is tried again on the next reading.
            if ok { self.boost[i] = want[i]; }
        }
    }

    /// A new fan mode (`CTL_FANS`, Spindle `fans`), applied at once.
    pub fn set_fans(&mut self, aml: &Aml, mode: awcc::Fans, why: &str) {
        serial_println!("[sexacpi.awcc.fans] mode={} why={}", mode.name(), why);
        self.fans = mode;
        self.dirty = true;
        self.refresh(aml);
    }

    /// Sleep entry or exit: drop or restore the floor, and write every boost again (the
    /// firmware may have dropped them).
    pub fn sleep(&mut self, aml: &Aml, enter: bool) {
        self.asleep = enter;
        self.sleep_floor = false;
        self.dirty = true;
        let inv = self.inventory;
        // Asleep: the balanced fan table (quieter than performance; a G-Mode rescue in
        // progress stays). Awake: the person's own profile again.
        if self.fans != awcc::Fans::Firmware && self.rescued_from.is_none() {
            let balanced = inv.profiles().iter().copied().find(|&p| awcc::kind(p) == Some(awcc::Kind::Balanced));
            let switch = if enter {
                let cur = self.last.profile;
                if cur.is_some() && cur != balanced { self.wake_profile = cur; balanced } else { None }
            } else { self.wake_profile.take() };
            if let Some(id) = switch {
                let ok = awcc::activate(&mut self.fw(aml), &inv, id);
                serial_println!("[sexacpi.awcc.set] kind={} firmware={:#04x} why=sleep enter={} ok={}", awcc::kind(id).map_or("unknown", awcc::kind_name), id, enter as u8, ok as u8);
            }
        }
        serial_println!("[sexacpi.awcc.fans] mode={} asleep={}", self.fans.name(), enter as u8);
        self.refresh(aml);
    }

    /// Follows the desktop's power profile with the matching firmware thermal profile.
    pub fn follow(&mut self, aml: &Aml, p: Profile) {
        let Some(id) = awcc::for_profile(p, self.inventory.profiles()) else {
            serial_println!("[sexacpi.awcc.set] desktop={} firmware=none", p.name());
            return;
        };
        let inv = self.inventory;
        self.rescued_from = None;
        let ok = awcc::activate(&mut self.fw(aml), &inv, id);
        serial_println!("[sexacpi.awcc.set] desktop={} firmware={:#04x} kind={} ok={}", p.name(), id, awcc::kind(id).map_or("unknown", awcc::kind_name), ok as u8);
    }

    /// Whether this AWCC firmware exposes a thermal profile of `wanted` kind.
    pub fn supports_kind(&self, wanted: awcc::Kind) -> bool {
        self.inventory.profiles().iter().copied().any(|p| awcc::kind(p) == Some(wanted))
            || wanted == awcc::Kind::GMode
    }

    /// Directly activates a specific AWCC thermal profile kind (from Spindle `profile <name>`).
    pub fn set_kind(&mut self, aml: &Aml, wanted: awcc::Kind) -> bool {
        let id = self.inventory.profiles().iter().copied().find(|&p| awcc::kind(p) == Some(wanted))
            .or_else(|| (wanted == awcc::Kind::GMode).then_some(awcc::PROFILE_GMODE));
        let Some(id) = id else {
            serial_println!("[sexacpi.awcc.set] kind={} firmware=none", awcc::kind_name(wanted));
            return false;
        };
        let inv = self.inventory;
        self.rescued_from = None;
        let ok = awcc::activate(&mut self.fw(aml), &inv, id);
        serial_println!("[sexacpi.awcc.set] kind={} firmware={:#04x} ok={}", awcc::kind_name(wanted), id, ok as u8);
        self.reads = 0;
        self.refresh(aml);
        ok
    }
}

/// Dell hotkey events: which device and notify value carry them.
pub struct Hotkeys { dev: AmlName, notify: u8 }

impl Hotkeys {
    pub fn find(devices: &[Device]) -> Option<Self> {
        devices.iter().find_map(|d| d.block(&guids::DELL_EVENT).and_then(|b| b.notify_id()).map(|n| Self { dev: d.path.clone(), notify: n }))
    }
    /// For a `Notify(path, value)`: the keys it carried, when it is ours.
    pub fn take(&self, aml: &Aml, path: &AmlName, value: u64) -> Option<Vec<dell_wmi::Key>> {
        if path != &self.dev || value != self.notify as u64 { return None; }
        let data = bounded(|| eval(aml, &self.dev, "_WED", alloc::vec![WrappedObject::new(Object::Integer(value))]));
        let mut keys = [dell_wmi::Key::Other(0); 8];
        let n = match data.as_deref() {
            Some(Object::Buffer(b)) => dell_wmi::decode(b, &mut keys),
            _ => 0,
        };
        for k in &keys[..n] {
            let code = match k { dell_wmi::Key::Other(c) => *c as u32, dell_wmi::Key::Program(p) => *p as u32, _ => 0 };
            serial_println!("[sexacpi.hotkey] key={} code={:#06x} act={}", k.name(), code, k.actionable() as u8);
        }
        Some(keys[..n].to_vec())
    }
}

/// Dell battery charge modes through the SMBIOS calling interface (WMI method 1 of the
/// Dell SMBIOS GUID), with tokens from the SMBIOS table.
pub struct Charging { dev: AmlName, method: [u8; 4], size: usize, tokens: Vec<dell_smbios::Token>, pub state: dell_smbios::Charge }

struct DellCall<'a> { aml: &'a Aml, dev: &'a AmlName, method: [u8; 4], size: usize }

impl dell_smbios::Firmware for DellCall<'_> {
    fn call(&mut self, class: u16, select: u16, input: [u32; 4]) -> Option<[u32; 4]> {
        let name = core::str::from_utf8(&self.method).ok()?;
        let mut buf = alloc::vec![0u8; self.size];
        let n = dell_smbios::request(class, select, input, self.size, &mut buf);
        buf.truncate(n);
        let args = alloc::vec![
            WrappedObject::new(Object::Integer(0)),
            WrappedObject::new(Object::Integer(1)),
            WrappedObject::new(Object::Buffer(buf)),
        ];
        match bounded(|| eval(self.aml, self.dev, name, args)).as_deref() {
            Some(Object::Buffer(b)) => dell_smbios::answer(b),
            _ => None,
        }
    }
}

impl Charging {
    /// Logs the machine (SMBIOS type 0/1) and finds the charge-mode tokens and the Dell
    /// SMBIOS WMI method. `None` on machines without them.
    pub fn find(aml: &Aml, devices: &[Device], table: Option<&[u8]>) -> Option<Self> {
        let table = table?;
        let sys = smbios::system(table);
        let mut tokens = Vec::new();
        for st in smbios::structures(table).filter(|s| s.kind == 0xDA) { tokens.extend(dell_smbios::tokens(&st)); }
        serial_println!("[sexacpi.smbios] vendor={} product={} sku={} bios={} dell_tokens={} x17r1={}",
            sys.vendor.unwrap_or("?"), sys.product.unwrap_or("?"), sys.sku.unwrap_or("?"), sys.bios_version.unwrap_or("?"),
            tokens.len(), smbios::is_alienware_x17_r1(&sys) as u8);
        if !dell_smbios::MODES.iter().any(|(_, id)| tokens.iter().any(|t| t.id == *id)) { return None; }
        let (dev, block) = devices.iter().find_map(|d| d.block(&guids::DELL_SMBIOS).map(|b| (d, b)))?;
        let method = block.method_name()?;
        // The descriptor block names the buffer size; 4096 bytes is what Dell firmware uses.
        let size = devices.iter().find_map(|d| {
            let q = d.block(&guids::DELL_DESCRIPTOR)?.query_name()?;
            let name = core::str::from_utf8(&q).ok()?;
            match bounded(|| eval(aml, &d.path, name, alloc::vec![WrappedObject::new(Object::Integer(0))])).as_deref() {
                Some(Object::Buffer(b)) => dell_smbios::descriptor(b).map(|(_, size)| size as usize),
                _ => None,
            }
        });
        let found = size.is_some();
        let size = size.unwrap_or(4096).saturating_sub(8).max(36);
        let mut c = Self { dev: dev.path.clone(), method, size, tokens, state: dell_smbios::Charge::default() };
        c.refresh(aml);
        serial_println!("[sexacpi.charge] path={} method={} buffer={} descriptor={}", c.dev, core::str::from_utf8(&method).unwrap_or("?"), size, found as u8);
        Some(c)
    }

    fn fw<'a>(&'a self, aml: &'a Aml) -> DellCall<'a> { DellCall { aml, dev: &self.dev, method: self.method, size: self.size } }

    pub fn refresh(&mut self, aml: &Aml) {
        let tokens = core::mem::take(&mut self.tokens);
        self.state = dell_smbios::charge(&mut self.fw(aml), &tokens);
        self.tokens = tokens;
        let mut modes = alloc::string::String::new();
        for (m, _) in dell_smbios::MODES.iter().filter(|(m, _)| self.state.supports(*m)) { modes.push_str(m.name()); modes.push(','); }
        serial_println!("[sexacpi.charge.state] modes={} mode={} start={} end={}", modes.trim_end_matches(','),
            self.state.mode.map_or("unknown", |m| m.name()), self.state.start.map_or(-1, |v| v as i32), self.state.end.map_or(-1, |v| v as i32));
    }

    /// A `CTL_CHARGE` value: a mode, or 55..=100 for custom stopping at that percent.
    pub fn set(&mut self, aml: &Aml, value: u8) {
        let (mode, limits) = match value {
            55..=100 => (dell_smbios::Mode::Custom, Some((value.saturating_sub(10), value))),
            v => match dell_smbios::Mode::from_u8(v) { Some(m) => (m, None), None => return },
        };
        let tokens = core::mem::take(&mut self.tokens);
        let ok = self.state.supports(mode) && dell_smbios::set_mode(&mut self.fw(aml), &tokens, mode, limits);
        self.tokens = tokens;
        serial_println!("[sexacpi.charge.set] value={} mode={} ok={}", value, mode.name(), ok as u8);
        self.refresh(aml);
    }
}

/// ASUS laptop controls (`WMNB`): thermal modes, charge limit, keyboard light, fan speeds
/// and hotkeys. The protocol is in `sex_laptop::asus`.
pub struct Asus { dev: AmlName, method: [u8; 4], event: Option<(AmlName, u8)>, pub inventory: asus::Inventory,
    pub mode: asus::Mode, kbd: u8, kbd_before_sleep: Option<u8>, reads: u32 }

struct Wmnb<'a> { aml: &'a Aml, dev: &'a AmlName, method: [u8; 4] }

impl asus::Firmware for Wmnb<'_> {
    fn call(&mut self, method: u32, a: [u32; 6]) -> Option<u32> {
        let name = core::str::from_utf8(&self.method).ok()?;
        let args = alloc::vec![
            WrappedObject::new(Object::Integer(0)),
            WrappedObject::new(Object::Integer(method as u64)),
            WrappedObject::new(Object::Buffer(asus::args_bytes(a).to_vec())),
        ];
        bounded(|| eval(self.aml, self.dev, name, args)).as_deref().and_then(word_of)
    }
}

impl Asus {
    pub fn find(aml: &Aml, devices: &[Device]) -> Option<Self> {
        let (dev, block) = devices.iter().find_map(|d| d.block(&guids::ASUS_MGMT).map(|b| (d, b)))?;
        let method = block.method_name()?;
        let event = devices.iter().find_map(|d| d.block(&guids::ASUS_EVENT).and_then(|b| b.notify_id()).map(|n| (d.path.clone(), n)));
        // Firmware may hold events back until `WExx(1)` enables the block (xx = notify id).
        let events_enabled = event.as_ref().map(|(dev, n)| {
            let name = wmi_data::enable_name(*n);
            let name = core::str::from_utf8(&name).unwrap_or("WEFF");
            bounded(|| crate::eval_result(aml, dev, name, alloc::vec![WrappedObject::new(Object::Integer(1))])).is_ok()
        });
        let mut fw = Wmnb { aml, dev: &dev.path, method };
        // `_UID` "ASUSWMI" devices read with DCTS, the rest (ATK) with DSTS.
        let uid = match eval(aml, &dev.path, "_UID", Vec::new()).as_deref() {
            Some(Object::String(u)) => Some(u.clone()),
            _ => None,
        };
        let Some(inventory) = asus::probe(&mut fw, uid.as_deref()) else {
            serial_println!("[sexacpi.asus] path={} method={} answered=0", dev.path, core::str::from_utf8(&method).unwrap_or("?"));
            return None;
        };
        let kbd = asus::kbd_level(&mut fw, &inventory).unwrap_or(0);
        // The thermal mode cannot be trusted as read; start balanced, or firmware often
        // stays in quiet mode and the machine runs slow.
        let mode = asus::Mode::Balanced;
        let balanced = asus::set_mode(&mut fw, &inventory, mode);
        let spec = inventory.spec.unwrap_or(0);
        serial_println!("[sexacpi.asus] path={} uid={} method={} read={} spec={}.{} sfun={:#x} policy={} mode={} set={} charge_limit={} kbd_light={} kbd={} fans={}{}{} hotkeys={} events_enabled={}",
            dev.path, uid.as_deref().unwrap_or("?"), core::str::from_utf8(&method).unwrap_or("?"), if inventory.read_method == asus::DSTS { "DSTS" } else { "DCTS" },
            spec >> 16, spec & 0xFF, inventory.sfun.unwrap_or(0), match inventory.policy { Some(asus::Policy::Tuf) => "tuf", Some(asus::Policy::Vivo) => "vivo", None => "none" },
            mode.name(), balanced as u8, inventory.charge_limit as u8, inventory.kbd_light as u8, kbd,
            inventory.fans[0] as u8, inventory.fans[1] as u8, inventory.fans[2] as u8, event.is_some() as u8,
            events_enabled.map_or(-1, |e| e as i8));
        let mut a = Self { dev: dev.path.clone(), method, event, inventory, mode, kbd, kbd_before_sleep: None, reads: 0 };
        a.refresh(aml);
        Some(a)
    }

    fn fw<'a>(&'a self, aml: &'a Aml) -> Wmnb<'a> { Wmnb { aml, dev: &self.dev, method: self.method } }

    /// Fan speeds, logged about once a minute.
    pub fn refresh(&mut self, aml: &Aml) {
        let inv = self.inventory;
        let rpm = asus::fan_rpm(&mut self.fw(aml), &inv);
        if self.reads % 60 == 0 {
            serial_println!("[sexacpi.asus.reading] cpu_rpm={} gpu_rpm={} mid_rpm={} mode={} kbd={}",
                rpm[0].map_or(-1, |v| v as i64), rpm[1].map_or(-1, |v| v as i64), rpm[2].map_or(-1, |v| v as i64), self.mode.name(), self.kbd);
        }
        self.reads = self.reads.wrapping_add(1);
    }

    pub fn set_mode(&mut self, aml: &Aml, m: asus::Mode, why: &str) -> bool {
        let inv = self.inventory;
        let ok = asus::set_mode(&mut self.fw(aml), &inv, m);
        if ok { self.mode = m; }
        serial_println!("[sexacpi.asus.set] mode={} by={} ok={}", m.name(), why, ok as u8);
        ok
    }

    /// Follows the desktop's power profile.
    pub fn follow(&mut self, aml: &Aml, p: Profile) { let _ = self.set_mode(aml, asus::Mode::for_profile(p), "profile"); }

    /// A vendor thermal profile (`CTL_THERMAL_PROFILE`), the nearest ASUS mode.
    pub fn set_kind(&mut self, aml: &Aml, k: awcc::Kind) -> bool {
        use awcc::Kind::*;
        let m = match k { Quiet | Cool | LowPower => asus::Mode::Quiet, Balanced | Custom => asus::Mode::Balanced,
            BalancedPerformance | Performance | GMode => asus::Mode::Performance };
        self.set_mode(aml, m, "thermal")
    }

    /// A `CTL_CHARGE` value: modes map to 100/80/60 %, 55..=100 is the stop percent.
    pub fn charge(&mut self, aml: &Aml, value: u8) {
        let inv = self.inventory;
        let stop = asus::charge_stop(value);
        let ok = stop.map_or(false, |s| asus::set_charge_limit(&mut self.fw(aml), &inv, s));
        serial_println!("[sexacpi.asus.charge] value={} stop={} ok={}", value, stop.map_or(-1, |s| s as i32), ok as u8);
    }

    fn set_kbd(&mut self, aml: &Aml, level: u8, why: &str) {
        let inv = self.inventory;
        let ok = asus::set_kbd_level(&mut self.fw(aml), &inv, level);
        if ok { self.kbd = level; }
        serial_println!("[sexacpi.asus.kbd] level={} by={} ok={}", level, why, ok as u8);
    }

    /// Sleep turns the keyboard light off; waking brings it back.
    pub fn sleep(&mut self, aml: &Aml, enter: bool) {
        if !self.inventory.kbd_light { return; }
        if enter {
            if self.kbd_before_sleep.is_none() { self.kbd_before_sleep = Some(self.kbd); }
            self.set_kbd(aml, 0, "sleep");
        } else if let Some(l) = self.kbd_before_sleep.take() {
            self.set_kbd(aml, l, "wake");
        }
    }

    /// For a `Notify(path, value)`: the hotkey it carried, when it is ours. Light and fan
    /// keys are handled here; the rest go back to the caller.
    pub fn take(&mut self, aml: &Aml, path: &AmlName, value: u64) -> Option<Option<asus::Key>> {
        let (dev, notify) = self.event.as_ref()?;
        if path != dev || value != *notify as u64 { return None; }
        let dev = dev.clone();
        let code = bounded(|| eval(aml, &dev, "_WED", alloc::vec![WrappedObject::new(Object::Integer(value))])).as_deref().and_then(word_of);
        let key = code.and_then(asus::Key::decode);
        if let Some(k) = key {
            let raw = code.unwrap_or(0) & 0xFFFF;
            serial_println!("[sexacpi.hotkey] vendor=asus key={} code={:#06x}", k.name(), raw);
            if let Some(l) = asus::kbd_after(k, self.kbd) { self.set_kbd(aml, l, "key"); return Some(None); }
            if k == asus::Key::FanMode { let m = self.mode.next(); self.set_mode(aml, m, "key"); return Some(None); }
        }
        Some(key)
    }
}
