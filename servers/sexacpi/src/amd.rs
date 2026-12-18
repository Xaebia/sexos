// SPDX-License-Identifier: GPL-3.0-only
//! AMD laptop power: suspend to idle (the LPS0 `_DSM`s in Linux's AMD order and the PMC's S0i3
//! hint between them) and the static power slider (PMF). The protocols are in `sex_amd_pm`;
//! this file finds the devices, runs the AML, and reaches the SMU mailbox and the metrics
//! table through `FW_MEM` and the root complex through `FW_PCI`.
//!
//! Only an AMD CPU behind an AMD root complex (vendor 0x1022 at 00:00.0) gets here. QEMU's
//! `-cpu max` may report "AuthenticAMD" behind Q35's Intel root; that machine keeps the
//! generic path in `laptop.rs`, and 0x60 (PCIEXBAR there) is never written.
//!
//! The mailbox page's base comes from SMN through the root complex's index/data pair.
//! Whether the kernel's firmware window reaches that page is logged once
//! (`[sexacpi.amd] mailbox=ok|denied|none`); without it the AML half (the `_DSM`s, `APMF`)
//! still runs and the SMU steps log `pmc=off`.
use crate::{bounded, eval, Aml};
use acpi::aml::namespace::AmlName;
use acpi::aml::object::{Object, WrappedObject};
use alloc::string::String;
use alloc::vec::Vec;
use sex_amd_pm::lps0::{self, Masks, Step};
use sex_amd_pm::{mailbox, pmc, pmf, smn, wake};
use sex_laptop::profile::Profile;
use sex_pdx::power as w;
use sex_pdx::serial_println;

/// Root complex (00:00.0) configuration space through `FW_PCI`.
struct Root;
impl smn::Config for Root {
    fn read32(&mut self, offset: u16) -> Option<u32> {
        crate::spend(1);
        let r = w::call4(w::FW_PCI, w::pci_address(0, 0, 0, 0, offset), 4, 0);
        (r[0] == w::OK).then_some(r[1] as u32)
    }
    fn write32(&mut self, offset: u16, value: u32) -> bool {
        crate::spend(1);
        w::call4(w::FW_PCI, w::pci_address(0, 0, 0, 0, offset), 4 | 1 << 8, value as u64)[0] == w::OK
    }
}

/// Physical memory through `FW_MEM` (the kernel refuses RAM and its own memory).
struct Mem;
impl pmc::Dram for Mem {
    fn read32(&mut self, address: u64) -> Option<u32> {
        crate::spend(1);
        let r = w::call4(w::FW_MEM, address, 4, 0);
        (r[0] == w::OK).then_some(r[1] as u32)
    }
    fn write32(&mut self, address: u64, value: u32) -> bool {
        crate::spend(1);
        w::call4(w::FW_MEM, address, 4 | 1 << 8, value as u64)[0] == w::OK
    }
}

/// The mailbox page.
#[derive(Clone, Copy)]
struct Page { base: u64 }
impl mailbox::Regs for Page {
    fn read32(&mut self, offset: u32) -> u32 { pmc::Dram::read32(&mut Mem, self.base + offset as u64).unwrap_or(0) }
    fn write32(&mut self, offset: u32, value: u32) { let _ = pmc::Dram::write32(&mut Mem, self.base + offset as u64, value); }
    fn delay_us(&mut self, us: u32) { crate::spend(us as u64); crate::stall_us(us as u64) }
}

/// The FCH's S0i3 timestamp, high word first as Linux reads it.
fn fch_u64(lo: u64, hi: u64) -> Option<u64> {
    let mut m = Mem;
    let h = pmc::Dram::read32(&mut m, pmc::FCH_BASE + hi)?;
    Some((h as u64) << 32 | pmc::Dram::read32(&mut m, pmc::FCH_BASE + lo)? as u64)
}

/// CPUID family and model (extended fields when the base family is 0xF).
fn cpu() -> (u8, u8) {
    let r = core::arch::x86_64::__cpuid(1);
    let base_family = (r.eax >> 8) & 0xF;
    let family = if base_family == 0xF { base_family + ((r.eax >> 20) & 0xFF) } else { base_family };
    let model = ((r.eax >> 4) & 0xF) | if base_family == 0xF { ((r.eax >> 16) & 0xF) << 4 } else { 0 };
    (family as u8, model as u8)
}

fn is_amd() -> bool {
    let r = core::arch::x86_64::__cpuid(0);
    (r.ebx, r.edx, r.ecx) == (0x6874_7541, 0x6974_6E65, 0x444D_4163) // "AuthenticAMD"
}

fn has_id(aml: &Aml, path: &AmlName, ids: &[&str]) -> bool { crate::ids_of(aml, path).iter().any(|i| ids.contains(&i.as_str())) }

fn hid(aml: &Aml, path: &AmlName) -> Option<String> {
    match eval(aml, path, "_HID", Vec::new()).as_deref() {
        Some(Object::Integer(v)) => Some(String::from_utf8_lossy(&w::eisa_id(*v as u32)).into_owned()),
        Some(Object::String(s)) => Some(s.clone()),
        _ => None,
    }
}

/// Function 0 of a `_DSM`: the buffer it answered, if it answered one.
fn query(aml: &Aml, dev: &AmlName, uuid: &[u8; 16]) -> Option<Vec<u8>> {
    match crate::laptop::dsm(aml, dev, uuid, lps0::REVISION, 0).as_deref() {
        Some(Object::Buffer(b)) => Some(b.clone()),
        _ => None,
    }
}

fn collect_wake_gpes(aml: &Aml, all: &[AmlName]) -> wake::WakePlan {
    let mut plan = wake::WakePlan::empty();
    for path in all {
        let Some(pkg) = bounded(|| eval(aml, path, "_PRW", Vec::new())) else { continue };
        let Object::Package(ref elems) = *pkg else { continue };
        if elems.len() < 2 {
            continue;
        }
        let gpe_bit = match &*elems[0] {
            Object::Integer(v) => Some(*v),
            Object::Package(inner) => inner.get(1).and_then(|o| match &**o {
                Object::Integer(v) => Some(*v),
                _ => None,
            }),
            _ => None,
        };
        let deepest = match &*elems[1] {
            Object::Integer(v) => *v,
            _ => continue,
        };
        if let Some(g) = wake::parse_prw(gpe_bit, deepest) {
            plan.add(g);
        }
    }
    plan
}

pub struct Amd {
    /// The PMC, when Linux's driver would run: a known root, a PMC ACPI device, the LPS0
    /// device attached, and the mailbox page reachable.
    pmc: Option<pmc::Pmc>,
    page: Option<Page>,
    /// The LPS0 device and its masks, chosen once at start as Linux's scan handler does.
    lps0: Option<(AmlName, Masks)>,
    wake_plan: wake::WakePlan,
    /// PMF: device, mailbox, `APMF(0)` and the slider table.
    pmf_dev: Option<AmlName>,
    pmf_mailbox: Option<mailbox::Layout>,
    apmf: pmf::Interface,
    table: Option<pmf::Table>,
    apts: Option<pmf::AptsTable>,
    atif_caps: Option<sex_gpu_amd::backlight::Caps>,
    sdw_disco: Option<sex_acp::sdw::DiscoProps>,
    atif_sent: bool,
    sdw_sent: bool,
    profile: Profile,
    /// `None` until the first sensor read; that read writes the start row (Linux writes
    /// "balanced" when the driver loads).
    on_ac: Option<Option<bool>>,
    /// A profile came before the first sensor read: firmware hears it with the start row.
    tell_at_start: bool,
    entry_fch: Option<u64>,
}

impl Amd {
    pub fn find(aml: &Aml, all: &[AmlName]) -> Option<Self> {
        if !is_amd() { return None; }
        let mut root = Root;
        let id = smn::Config::read32(&mut root, 0)?;
        if id as u16 != 0x1022 { return None; }
        let root_device = (id >> 16) as u16;
        let (family, model) = cpu();
        let soc = pmc::identify(root_device, model);
        let pmf_mailbox = pmf::mailbox_for(root_device);
        let base = if soc.is_ok() || pmf_mailbox.is_some() { smn::find_mailbox(&mut root) } else { None };
        // A page the kernel refuses reads as nothing at all.
        let page = base.map(|b| Page { base: b })
            .filter(|p| pmc::Dram::read32(&mut Mem, p.base + soc.map_or(mailbox::PMC_1AH, |i| i.mailbox).response as u64).is_some());

        // LPS0: the first `PNP0D80` device whose `_DSM`s answer (`lps0_device_attach`).
        let lps0 = all.iter().filter(|p| has_id(aml, p, &[lps0::DEVICE_ID])).find_map(|dev| {
            let h = hid(aml, dev);
            let masks = Masks::new(query(aml, dev, &lps0::UUID_AMD).as_deref(), query(aml, dev, &lps0::UUID_MICROSOFT).as_deref(), h.as_deref());
            masks.attach().then(|| (dev.clone(), masks))
        });
        let pmc_dev = all.iter().find(|p| has_id(aml, p, &pmc::ACPI_IDS)).cloned();
        let mut pmc = match (soc, &pmc_dev, &lps0, page) { (Ok(info), Some(_), Some(_), Some(_)) => Some(pmc::Pmc::new(info)), _ => None };
        serial_println!("[sexacpi.amd] family={:#x} model={:#x} root={:#06x} soc={} mailbox_base={:#x} mailbox={} pmc_dev={} lps0={} amd_mask={:#x} ms_mask={:#x} pmc={}",
            family, model, root_device, match &soc { Ok(i) => i.soc.name(), Err(pmc::Unsupported::NoS0i3) => "no_s0i3", Err(_) => "unknown" },
            base.unwrap_or(0), if page.is_some() { "ok" } else if base.is_some() { "denied" } else { "none" },
            pmc_dev.as_ref().map_or(String::from("none"), |d| alloc::format!("{d}")),
            lps0.as_ref().map_or(String::from("none"), |(d, _)| alloc::format!("{d}")),
            lps0.as_ref().and_then(|(_, m)| m.amd).unwrap_or(-1), lps0.as_ref().and_then(|(_, m)| m.microsoft).unwrap_or(-1),
            if pmc.is_some() { "on" } else { "off" });
        let atif_caps = atif(aml, all);
        let sdw_disco = sdw_disco(aml, all);
        let wake_plan = collect_wake_gpes(aml, all);
        serial_println!("[sexacpi.amd.wake] prw_gpes={}", wake_plan.len());
        // For the log only (Linux asks when its sysfs files are read).
        if let (Some(p), Some(mut page)) = (pmc.as_mut(), page) {
            match p.get_version(&mut page) {
                Ok(v) => serial_println!("[sexacpi.amd.pmc] smu={}.{}.{} program={} ips={} scratch={:#x}", v.major, v.minor, v.rev, v.program, p.info.ips.len(), p.info.scratch.unwrap_or(0)),
                Err(e) => serial_println!("[sexacpi.amd.pmc] smu=? err={}", e.name()),
            }
        }

        let mut a = Self { pmc, page, lps0, wake_plan, pmf_dev: None, pmf_mailbox: None, apmf: pmf::Interface::default(), table: None,
            apts: None, atif_caps, sdw_disco, atif_sent: atif_caps.is_none(), sdw_sent: sdw_disco.is_none(),
            profile: Profile::Balanced, on_ac: None, tell_at_start: false, entry_fch: None };
        let pmf_dev = all.iter().find(|p| has_id(aml, p, &pmf::IDS)).cloned();
        match (pmf_dev, pmf_mailbox) {
            (Some(dev), Some(l)) => {
                a.apmf = apmf(aml, &dev, pmf::FN_VERIFY_INTERFACE, None).and_then(|b| pmf::Interface::parse(&b)).unwrap_or_default();
                if a.apmf.has(pmf::FN_STATIC_SLIDER_GRANULAR) {
                    if a.apmf.version == pmf::IF_V2 {
                        if let Some(map) = apmf(aml, &dev, pmf::FN_STATIC_SLIDER_GRANULAR, None).and_then(|b| pmf::SliderV2Map::parse(&b)) {
                            let mut states = [None; pmf::APTS_MAX_STATES];
                            for idx in 0..pmf::APTS_MAX_STATES {
                                if map.states.iter().flatten().any(|&s| s as usize == idx) {
                                    states[idx] = apts(aml, &dev, idx as u8).and_then(|b| pmf::AptsOutput::parse(&b));
                                }
                            }
                            a.apts = Some(pmf::AptsTable { map, states });
                        }
                    } else {
                        a.table = apmf(aml, &dev, pmf::FN_STATIC_SLIDER_GRANULAR, None).and_then(|b| pmf::Table::parse(&b));
                    }
                }
                let has_table = a.table.is_some() || a.apts.is_some();
                let plausible = a.table.is_some_and(|t| t.plausible()) || a.apts.as_ref().is_some_and(|t| t.plausible());
                serial_println!("[sexacpi.amd.pmf] path={} version={} functions={:#x} notifications={:#x} table={} plausible={}", dev, a.apmf.version,
                    a.apmf.functions, a.apmf.notifications, has_table as u8, plausible as u8);
                if let Some(t) = &a.table {
                    for (s, sn) in [(pmf::Source::Ac, "ac"), (pmf::Source::Battery, "battery")] {
                        for m in [pmf::Slider::Performance, pmf::Slider::Balanced, pmf::Slider::PowerSaver] {
                            let l = t.get(s, m);
                            serial_println!("[sexacpi.amd.pmf.row] source={} slider={} spl_mw={} sppt_mw={} fppt_mw={} apu_only_mw={} stt_min_mw={} skin_c={}/{} fan={}",
                                sn, m.name(), l.spl, l.sppt, l.fppt, l.sppt_apu_only, l.stt_min, l.skin_apu, l.skin_hs2, l.fan_id);
                        }
                    }
                } else if let Some(t) = &a.apts {
                    for (s, sn) in [(pmf::Source::Ac, "ac"), (pmf::Source::Battery, "battery")] {
                        for m in [pmf::Slider::Performance, pmf::Slider::Balanced, pmf::Slider::PowerSaver] {
                            if let Some(row) = t.get(s, m) {
                                let l = &row.limits;
                                serial_println!("[sexacpi.amd.pmf.row] source={} slider={} spl_mw={} sppt_mw={} fppt_mw={} apu_only_mw={} stt_min_mw={} skin_c={}/{} fan={} apts_ver={}",
                                    sn, m.name(), l.spl, l.sppt, l.fppt, l.sppt_apu_only, l.stt_min, l.skin_apu, l.skin_hs2, row.fan_table_idx, row.table_version);
                            }
                        }
                    }
                }
                a.pmf_dev = Some(dev);
                a.pmf_mailbox = Some(l);
            }
            (Some(dev), None) => serial_println!("[sexacpi.amd.pmf] path={} root={:#06x} loaded=0", dev, root_device),
            (None, _) => {}
        }
        Some(a)
    }

    /// Linux's PMF sets up the slider only when firmware has one of these.
    fn sps(&self) -> bool {
        self.pmf_dev.is_some() && (self.apmf.has(pmf::FN_STATIC_SLIDER_GRANULAR) || self.apmf.has(pmf::FN_OS_POWER_SLIDER_UPDATE))
    }

    /// Delivers ATIF backlight caps to Display and SoundWire DisCo props to Bell once
    /// those services are accepting PDX messages (`status != ERR_SERVICE_NOT_READY`).
    pub fn send_platform_caps(&mut self) {
        if !self.atif_sent {
            if let Some(c) = self.atif_caps {
                let [w0, w1] = c.pack_summary();
                let (status, _) = sex_pdx::pdx_call(sex_pdx::SLOT_DISPLAY, sex_pdx::amd_acp::OP_ATIF_CAPS, w0, w1, 0);
                if status != sex_pdx::ERR_SERVICE_NOT_READY {
                    self.atif_sent = true;
                    serial_println!("[sexacpi.amd.atif.sent] status={:#x}", status);
                }
            } else {
                self.atif_sent = true;
            }
        }
        if !self.sdw_sent {
            if let Some(d) = self.sdw_disco {
                let (status, _) = sex_pdx::pdx_call(sex_pdx::amd_acp::ACPI_ROUTE_SLOT, sex_pdx::amd_acp::OP_SDW_DISCO, d.encode(), 0, 0);
                if status != sex_pdx::ERR_SERVICE_NOT_READY {
                    self.sdw_sent = true;
                    serial_println!("[sexacpi.amd.sdw.sent] status={:#x}", status);
                }
            } else {
                self.sdw_sent = true;
            }
        }
    }

    /// The desktop's profile (`amd_pmf_profile_set`): firmware first, then the row.
    pub fn follow(&mut self, aml: &Aml, p: Profile) {
        if !self.sps() { return; }
        self.profile = p;
        // Before the first sensor read the power source is not known yet.
        if self.on_ac.is_none() { self.tell_at_start = true; return; }
        let told = self.tell(aml);
        self.tell_fan(aml);
        let smu = self.write_row();
        self.log("profile", told, smu);
    }

    /// The power source changed (`amd_pmf_pwr_src_notify_call`): the row, then firmware. The
    /// first call is the driver start (`amd_pmf_init_sps`): the row, without `APMF(8)` unless
    /// a profile already came.
    pub fn power_source(&mut self, aml: &Aml, on_ac: Option<bool>) {
        if !self.sps() || self.on_ac == Some(on_ac) { return; }
        let first = self.on_ac.is_none();
        self.on_ac = Some(on_ac);
        let smu = self.write_row();
        self.tell_fan(aml);
        let told = if first && !self.tell_at_start { None } else { self.tell(aml) };
        self.log(if first { "start" } else { "power_source" }, told, smu);
    }

    fn source(&self) -> pmf::Source { pmf::Source::from_on_ac(self.on_ac.flatten()) }

    fn slider(&self) -> pmf::Slider {
        match self.profile { Profile::Performance => pmf::Slider::Performance, Profile::Balanced => pmf::Slider::Balanced, Profile::Saver => pmf::Slider::PowerSaver }
    }

    /// `APMF(8)` when firmware has it: whether it answered.
    fn tell(&self, aml: &Aml) -> Option<bool> {
        let dev = self.pmf_dev.as_ref().filter(|_| self.apmf.has(pmf::FN_OS_POWER_SLIDER_UPDATE))?;
        let arg = pmf::slider_update_arg(self.source(), self.slider()).to_vec();
        Some(bounded(|| apmf(aml, dev, pmf::FN_OS_POWER_SLIDER_UPDATE, Some(arg))).is_some())
    }

    /// `APMF(7)` (`FN_SET_FAN_IDX`) when `PMF_IF_V2` firmware exports it.
    fn tell_fan(&self, aml: &Aml) {
        if self.apmf.version != pmf::IF_V2 || !self.apmf.has(pmf::FN_SET_FAN_IDX) { return; }
        let (Some(dev), Some(row)) = (self.pmf_dev.as_ref(), self.apts.as_ref().and_then(|t| t.get(self.source(), self.slider()))) else { return };
        let arg = pmf::fan_idx_arg(row.fan_table_idx).to_vec();
        let _ = bounded(|| apmf(aml, dev, pmf::FN_SET_FAN_IDX, Some(arg)));
    }

    /// The static slider row for the current source and slider.
    fn write_row(&self) -> &'static str {
        if !self.apmf.has(pmf::FN_STATIC_SLIDER_GRANULAR) { return "no_function"; }
        if self.apmf.version == pmf::IF_V2 {
            return match (self.apts.as_ref(), self.pmf_mailbox, self.page) {
                (None, _, _) => "no_table",
                (Some(t), _, _) if !t.plausible() => "implausible",
                (Some(t), Some(l), Some(mut page)) => t.get(self.source(), self.slider()).map_or("no_state", |row| {
                    match pmf::apply_v2(&mut page, &l, row) { Ok(()) => "ok", Err(e) => e.name() }
                }),
                _ => "no_mailbox",
            };
        }
        match (self.table, self.pmf_mailbox, self.page) {
            (None, _, _) => "no_table",
            (Some(t), _, _) if !t.plausible() => "implausible",
            (Some(t), Some(l), Some(mut page)) => match pmf::apply(&mut page, &l, t.get(self.source(), self.slider())) { Ok(()) => "ok", Err(e) => e.name() },
            _ => "no_mailbox",
        }
    }

    fn log(&self, why: &str, told: Option<bool>, smu: &str) {
        serial_println!("[sexacpi.amd.pmf.set] slider={} source={} by={} apmf8={} smu={}", self.slider().name(),
            if self.source() == pmf::Source::Ac { "ac" } else { "battery" }, why, told.map_or(-1, |t| t as i8), smu);
    }

    pub fn wake_plan(&self) -> &wake::WakePlan { &self.wake_plan }

    /// Suspend to idle, both directions: the LPS0 `_DSM`s and the PMC steps in Linux's
    /// order (`sex_amd_pm::lps0::plan`). Returns the device and what ran, for the sleep log.
    pub fn sleep(&mut self, aml: &Aml, enter: bool) -> (Option<AmlName>, String) {
        let Some((dev, masks)) = self.lps0.clone() else { return (None, String::new()) };
        let mut ran = String::new();
        let mut pmc_ran = Vec::new();
        let r = lps0::run(enter, &masks, |u, f| crate::laptop::dsm(aml, &dev, u.bytes(), lps0::REVISION, f as u64).is_some(),
            |s| { let ok = self.pmc_step(s); pmc_ran.push((s, ok)); ok });
        for (s, ok) in r.iter() {
            match s {
                Step::Dsm(u, f) if ok => ran.push_str(&alloc::format!("{}:{f} ", u.name())),
                Step::Dsm(..) => {}
                Step::Prepare if ok => ran.push_str("pmc:prepare "),
                Step::Check if ok => ran.push_str("pmc:check "),
                Step::Restore if ok => ran.push_str("pmc:restore "),
                _ => {}
            }
        }
        if self.pmc.is_none() { ran.push_str("pmc=off "); }
        serial_println!("[sexacpi.amd.s0i3] enter={} dev={} wake_gpes={} ran={}",
            enter as u8, dev, self.wake_plan.len(), ran.trim_end());
        (Some(dev), ran)
    }

    fn pmc_step(&mut self, s: Step) -> bool {
        let (Some(p), Some(mut page)) = (self.pmc.as_mut(), self.page) else { return false };
        match s {
            Step::Prepare => {
                self.entry_fch = fch_u64(pmc::FCH_ENTRY_LO, pmc::FCH_ENTRY_HI);
                let r = p.prepare(&mut page, &mut Root, &mut Mem);
                serial_println!("[sexacpi.amd.pmc.prepare] logging={} table={:#x} active_ips={:#x} hint={} stb={}",
                    r.logging.map_or_else(|e| e.name(), |_| "ok"), p.table.unwrap_or(0), p.active_ips,
                    r.hint.map_or_else(|e| e.name(), |_| "ok"), r.stb as u8);
                r.hint.is_ok()
            }
            Step::Check => {
                let c = p.check(&mut page, &mut Root);
                let mut names = String::new();
                if let Ok(m) = c.idle_mask { for n in pmc::ip_names(&p.info, m) { names.push_str(n); names.push(','); } }
                serial_println!("[sexacpi.amd.pmc.check] idle_mask={} idle={} stb={}",
                    c.idle_mask.map_or_else(|e| String::from(e.name()), |m| alloc::format!("{m:#x}")), names.trim_end_matches(','), c.stb as u8);
                c.idle_mask.is_ok()
            }
            Step::Restore => {
                let r = p.restore(&mut page, &mut Root, &mut Mem);
                let entry = fch_u64(pmc::FCH_ENTRY_LO, pmc::FCH_ENTRY_HI);
                let exit = fch_u64(pmc::FCH_EXIT_LO, pmc::FCH_EXIT_HI);
                // The FCH counters are Linux's debugfs `s0ix_stats`; a new entry stamp means
                // the SoC went down during this sleep.
                let new_entry = matches!((self.entry_fch, entry), (Some(a), Some(b)) if b != a);
                serial_println!("[sexacpi.amd.pmc.restore] hint={} dump={} stb={} s0i3={} hw_sleep_us={} table={} fch_new_entry={} fch_residency_us={}",
                    r.hint.map_or_else(|e| e.name(), |_| "ok"), r.dump.map_or_else(|e| e.name(), |_| "ok"), r.stb as u8,
                    r.deepest.map_or(-1, |m| m.last_entry_ok as i8), r.deepest.map_or(-1, |m| m.hw_sleep_us() as i64),
                    r.deepest.map_or_else(|e| e.name(), |_| "ok"), new_entry as u8,
                    match (entry, exit) { (Some(a), Some(b)) if new_entry => pmc::residency_us(a, b) as i64, _ => -1 });
                r.hint.is_ok()
            }
            Step::Dsm(..) => false,
        }
    }
}

/// `APMF(function, argument)`: the answer buffer.
fn apmf(aml: &Aml, dev: &AmlName, function: u32, arg: Option<Vec<u8>>) -> Option<Vec<u8>> {
    let args = alloc::vec![
        WrappedObject::new(Object::Integer(function as u64)),
        WrappedObject::new(match arg { Some(b) => Object::Buffer(b), None => Object::Integer(0) }),
    ];
    match bounded(|| eval(aml, dev, "APMF", args)).as_deref() {
        Some(Object::Buffer(b)) => Some(b.clone()),
        _ => None,
    }
}

/// `ATIF(function, argument)` under a display device (`amdgpu_atif_call`): the answer buffer.
fn atif_call(aml: &Aml, dev: &AmlName, function: u64, arg: Option<Vec<u8>>) -> Option<Vec<u8>> {
    let args = alloc::vec![
        WrappedObject::new(Object::Integer(function)),
        WrappedObject::new(match arg { Some(b) => Object::Buffer(b), None => Object::Integer(0) }),
    ];
    match bounded(|| eval(aml, dev, "ATIF", args)).as_deref() {
        Some(Object::Buffer(b)) => Some(b.clone()),
        _ => None,
    }
}

/// `APTS(state_index)` under the PMF device (`PMF_IF_V2`).
fn apts(aml: &Aml, dev: &AmlName, state_index: u8) -> Option<Vec<u8>> {
    let args = alloc::vec![WrappedObject::new(Object::Integer(state_index as u64))];
    match bounded(|| eval(aml, dev, "APTS", args)).as_deref() {
        Some(Object::Buffer(b)) => Some(b.clone()),
        _ => None,
    }
}

/// Parses ACPI `_DSD` (`DISCO_UUID`) for AMD SoundWire power/wakeup properties across
/// controller devices without overwriting an earlier controller's properties with defaults
/// from unrelated devices. Link 1 (`_ADR == 1` or `SW1`/`SDW1`, which Bell drives) takes
/// precedence for any property it declares.
fn sdw_disco(aml: &Aml, all: &[AmlName]) -> Option<sex_acp::sdw::DiscoProps> {
    use sex_acp::sdw::{DiscoProps, PowerMode, DISCO_UUID};
    #[derive(Default)]
    struct Acc {
        power_mode: Option<PowerMode>,
        wake_en: Option<bool>,
        clock_stop_mode1: Option<bool>,
        clock_stop_simple: Option<bool>,
        max_clock_hz: Option<u32>,
    }
    let mut best = Acc::default();
    let mut any = false;
    for dev in all {
        let Some(dsd) = bounded(|| eval(aml, dev, "_DSD", Vec::new())) else { continue };
        let Object::Package(pairs) = &*dsd else { continue };
        let mut dev_acc = Acc::default();
        let mut matched = false;
        let mut i = 0;
        while i + 1 < pairs.len() {
            let Object::Buffer(uuid) = &*pairs[i] else { i += 2; continue };
            let Object::Package(props) = &*pairs[i + 1] else { i += 2; continue };
            if uuid.as_slice() == DISCO_UUID {
                for entry in props {
                    let Object::Package(kv) = &**entry else { continue };
                    if kv.len() < 2 { continue };
                    let Object::String(key) = &*kv[0] else { continue };
                    let val = match &*kv[1] {
                        Object::Integer(v) => Some(*v),
                        Object::Package(vs) => vs.first().and_then(|x| match &**x {
                            Object::Integer(v) => Some(*v),
                            _ => None,
                        }),
                        _ => None,
                    };
                    if let Some(v) = val {
                        match key.as_str() {
                            "amd-sdw-power-mode" => { dev_acc.power_mode = Some(PowerMode::from_mask(v as u32)); matched = true; }
                            "amd-sdw-wakeup-enable" => { dev_acc.wake_en = Some(v != 0); matched = true; }
                            "mipi-sdw-clock-stop-mode1-supported" => { dev_acc.clock_stop_mode1 = Some(v != 0); matched = true; }
                            "mipi-sdw-simplified-clockstopprepare-sm-supported" => { dev_acc.clock_stop_simple = Some(v != 0); matched = true; }
                            "mipi-sdw-max-clock-frequency" => { dev_acc.max_clock_hz = Some(v as u32); matched = true; }
                            _ => {}
                        }
                    }
                }
            }
            i += 2;
        }
        if matched {
            any = true;
            let adr = bounded(|| eval(aml, dev, "_ADR", Vec::new())).and_then(|o| match &*o {
                Object::Integer(v) => Some(*v),
                _ => None,
            });
            let leaf = dev.as_string();
            let prefer_link1 = adr == Some(1) || leaf.ends_with("SW1") || leaf.ends_with("SDW1");
            if prefer_link1 {
                if dev_acc.power_mode.is_some() { best.power_mode = dev_acc.power_mode; }
                if dev_acc.wake_en.is_some() { best.wake_en = dev_acc.wake_en; }
                if dev_acc.clock_stop_mode1.is_some() { best.clock_stop_mode1 = dev_acc.clock_stop_mode1; }
                if dev_acc.clock_stop_simple.is_some() { best.clock_stop_simple = dev_acc.clock_stop_simple; }
                if dev_acc.max_clock_hz.is_some() { best.max_clock_hz = dev_acc.max_clock_hz; }
            } else {
                best.power_mode = best.power_mode.or(dev_acc.power_mode);
                best.wake_en = best.wake_en.or(dev_acc.wake_en);
                best.clock_stop_mode1 = best.clock_stop_mode1.or(dev_acc.clock_stop_mode1);
                best.clock_stop_simple = best.clock_stop_simple.or(dev_acc.clock_stop_simple);
                best.max_clock_hz = best.max_clock_hz.or(dev_acc.max_clock_hz);
            }
            serial_println!("[sexacpi.amd.sdw] path={} link1={} power_mode={:?} wake={:?} mode1={:?} simple={:?} max_hz={:?}",
                dev, prefer_link1 as u8, dev_acc.power_mode.map(|m| m.mask()), dev_acc.wake_en,
                dev_acc.clock_stop_mode1, dev_acc.clock_stop_simple, dev_acc.max_clock_hz);
        }
    }
    if !any { return None; }
    let mut out = DiscoProps::default();
    if let Some(m) = best.power_mode { out.power_mode = m; }
    if let Some(w) = best.wake_en { out.wake_en = w; }
    if let Some(m1) = best.clock_stop_mode1 { out.clock_stop_mode1 = m1; }
    if let Some(s) = best.clock_stop_simple { out.clock_stop_simple = s; }
    if let Some(hz) = best.max_clock_hz { out.max_clock_hz = hz; }
    Some(out)
}

/// The eDP backlight's transfer characteristics, as `amdgpu_acpi_detect` asks for them
/// (slice A6): the first device with an `ATIF` that verifies, then function 0x10 for LCD1.
/// Cached on `Amd`; Display receives ATIF summaries when the L3 IPC route lands.
fn atif(aml: &Aml, all: &[AmlName]) -> Option<sex_gpu_amd::backlight::Caps> {
    use sex_gpu_amd::backlight::{atif as a, Caps};
    for dev in all {
        let Some(answer) = atif_call(aml, dev, a::FN_VERIFY_INTERFACE, None) else { continue };
        let Some((version, notifications, functions)) = a::verify(&answer) else { continue };
        let qbtc = functions & a::QUERY_BACKLIGHT_TRANSFER_CHARACTERISTICS_SUPPORTED != 0;
        serial_println!("[sexacpi.amd.atif] path={} version={} notifications={:#x} functions={:#x} qbtc={}", dev, version, notifications, functions, qbtc as u8);
        if !qbtc { return None; }
        let caps = atif_call(aml, dev, a::FN_QUERY_BRIGHTNESS_TRANSFER_CHARACTERISTICS, Some(a::QBTC_ARGS.to_vec()))
            .and_then(|b| Caps::from_atif(&b));
        match caps {
            Some(c) => {
                let mut curve = String::new();
                for (l, s) in &c.luminance_data[..c.data_points as usize] { curve.push_str(&alloc::format!("{l}:{s},")); }
                let [w0, w1] = c.pack_summary();
                serial_println!("[sexacpi.amd.atif.backlight] ac={} dc={} min={} max={} points={} valid={} curve={} summary={:#x}:{:#x}",
                    c.ac_level, c.dc_level, c.min_input_signal, c.max_input_signal, c.data_points, c.valid() as u8, curve.trim_end_matches(','), w0, w1);
                return Some(c);
            }
            None => {
                serial_println!("[sexacpi.amd.atif.backlight] answer=bad");
                return None;
            }
        }
    }
    None
}
