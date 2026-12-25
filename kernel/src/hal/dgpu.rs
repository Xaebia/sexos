// SPDX-License-Identifier: GPL-3.0-only
//! Discrete GPUs that nothing drives yet: name them, then power them off (D3cold).
//!
//! A gaming laptop's NVIDIA GPU (the Alienware x17 R1's RTX 30 laptop part, for one)
//! draws power and makes heat from the moment the machine starts, even when the Intel
//! GPU drives the panel. Until a SexOS driver owns it (GSP firmware boot, stage N2 in
//! docs/handoff/NVIDIA_GPU_PLAN_2026_11_09.md), BOOT turns it off the way Linux runtime
//! power management does:
//!
//! 1. every function in the GPU's slot goes to D3hot through its PCI PM registers (here,
//!    at boot);
//! 2. the GPU's ACPI node runs `_PS3`, then `_OFF` for the power resources its
//!    `_PR0`..`_PR3` name (skipping any resource another device needs in D0);
//! 3. the root port above it, when the GPU is all that is behind it, does the same.
//!
//! Steps 2 and 3 run firmware AML, so they happen in the ring-3 ACPI service
//! (`servers/sexacpi`), which drives this module through `sex_pdx::power::FW_DGPU`. That
//! op only reaches the GPUs listed here: the service never names a PCI function itself,
//! and the header save/restore (which writes BARs) stays in the kernel.
//!
//! What stays on: a GPU on the root bus (an integrated GPU), a GPU that holds the boot
//! framebuffer (BIOS "discrete only" mode or a mux set to the dGPU), and an NVIDIA GPU
//! when the boot entry starts `sexgpu-nv` (stage N4b), which boots it. Without the ACPI
//! service the GPU stays in D3hot, which every PCI device must accept.

use super::acpi::stall_us;
use super::pci::PciDevice;
use crate::pci_power::Hw;
use crate::serial_println;
use alloc::string::String;
use alloc::vec::Vec;
pub use sex_pcipm::Bdf;
use sex_pcipm::{pm, Config};
use sex_pdx::power as w;

fn rd(b: Bdf, at: u16) -> u32 { Hw.read(b, at) }
fn exists(b: Bdf) -> bool { sex_pcipm::exists(&mut Hw, b) }

/// Is physical address `pa` inside the memory a bridge forwards to its secondary side?
fn bridge_forwards(b: Bdf, pa: u64) -> bool {
    let m = rd(b, 0x20);
    let (base, limit) = (((m & 0xFFF0) as u64) << 16, (m & 0xFFF0_0000) as u64 | 0xF_FFFF);
    if base <= limit && (base..=limit).contains(&pa) { return true; }
    let p = rd(b, 0x24);
    let wide = p & 0xF == 1;
    let base = ((p & 0xFFF0) as u64) << 16 | if wide { (rd(b, 0x28) as u64) << 32 } else { 0 };
    let limit = ((p & 0xFFF0_0000) as u64 | 0xF_FFFF) | if wide { (rd(b, 0x2C) as u64) << 32 } else { 0 };
    base <= limit && (base..=limit).contains(&pa)
}

/// The GPU's chip, from its own PMC_BOOT_0 register (BAR0 + 0). Read only when BAR0 is
/// below 4 GiB, memory decode is on and the kernel's direct map covers it.
fn nvidia_chip(gpu: Bdf, hhdm: u64) -> Option<(u32, &'static str)> {
    let bar = rd(gpu, 0x10);
    if bar & 1 != 0 || (bar >> 1) & 3 == 2 && rd(gpu, 0x14) != 0 { return None; }
    let pa = (bar & 0xFFFF_FFF0) as u64;
    if pa == 0 || rd(gpu, 0x04) & 2 == 0 { return None; }
    let va = hhdm + pa;
    let flags = crate::memory::manager::read_pte_flags(x86_64::VirtAddr::new(va)).ok()?;
    if flags & 1 == 0 { return None; }
    let boot0 = unsafe { core::ptr::read_volatile(va as *const u32) };
    if boot0 == u32::MAX || boot0 == 0 { return None; }
    let chip = (boot0 >> 20) & 0x1FF;
    let label = match chip {
        0x162 => "TU102", 0x164 => "TU104", 0x166 => "TU106", 0x167 => "TU117", 0x168 => "TU116",
        0x170 => "GA100", 0x172 => "GA102", 0x173 => "GA103", 0x174 => "GA104", 0x176 => "GA106", 0x177 => "GA107",
        0x192 => "AD102", 0x193 => "AD103", 0x194 => "AD104", 0x196 => "AD106", 0x197 => "AD107",
        0x1B2 => "GB202", 0x1B3 => "GB203", 0x1B5 => "GB205", 0x1B6 => "GB206", 0x1B7 => "GB207",
        _ => "unknown",
    };
    Some((chip, label))
}

// ── State kept for `power_on` ─────────────────────────────────────────────

struct Off {
    gpu: Bdf,
    vendor: u16,
    device: u16,
    /// All functions in the GPU's slot, recorded from the boot PCI census.
    funcs: Vec<Bdf>,
    /// The bridges above the GPU, root port first.
    chain: Vec<Bdf>,
    port: Bdf,
    /// The root port goes cold too only when this GPU is all that is behind it.
    port_alone: bool,
    port_d3: bool,
    /// Each function's configuration header (0x04..0x40), restored after power returns.
    saved: Vec<(Bdf, pm::Saved)>,
    port_saved: Option<pm::Saved>,
    cold: bool,
    on: bool,
}
static OFF: spin::Mutex<Vec<Off>> = spin::Mutex::new(Vec::new());

/// Upstream segment-0 PCI-to-PCI bridges above `bus`, root port first.
pub(crate) fn bridges(devices: &[PciDevice], mut bus: u8) -> Vec<Bdf> {
    let mut chain = Vec::new();
    while bus != 0 && chain.len() < 8 {
        let up = devices.iter().find(|b| b.ecam == 0 && b.class_id == 0x06 && b.subclass_id == 0x04 && b.bus != bus && (b.read_u32(0x0C) >> 16) & 0x7F == 1 && (b.read_u32(0x18) >> 8) as u8 == bus);
        let Some(b) = up else { break };
        chain.insert(0, Bdf::new(b.bus, b.dev, b.func));
        bus = b.bus;
    }
    chain
}

/// BOOT: find discrete GPUs from the single PCI census and queue the ones nothing will
/// drive for D3hot in the shared parallel power barrier.
/// `nvidia_driven`: the boot entry started `sexgpu-nv`, which boots NVIDIA GPUs
/// itself; those stay powered for it.
pub fn plan(devices: &[PciDevice], nvidia_driven: bool) -> Vec<pm::Entry> {
    // `CMDLINE=gpu=dormant`: the driver runs but waits to be woken, so the GPU starts parked.
    let nvidia_driven = nvidia_driven && !crate::boot_option("gpu=dormant");
    let Some(hhdm) = crate::HHDM_REQUEST.response().map(|r| r.offset) else { return Vec::new() };
    let fb = crate::FB_REQUEST.response().and_then(|r| r.framebuffers().iter().next().map(|f| (f.address() as u64).wrapping_sub(hhdm)));
    let mut power = Vec::new();
    for d in devices.iter().filter(|d| d.ecam == 0 && d.class_id == 0x03 && d.func == 0) {
        let gpu = Bdf::new(d.bus, d.dev, d.func);
        let class = ((d.class_id as u16) << 8) | d.subclass_id as u16;
        let name = w::gpu_product(d.vendor_id, d.device_id);
        let chip = if d.vendor_id == 0x10DE { nvidia_chip(gpu, hhdm) } else { None };
        serial_println!("[gpu.found] at={} vendor={:04x} device={:04x} class={:04x} name=\"{}\" chip={}", gpu, d.vendor_id, d.device_id, class,
            name, chip.map_or(String::from("unread"), |(c, l)| alloc::format!("{}:{:#x}", l, c)));
        let chain = bridges(devices, gpu.bus);
        if chain.is_empty() { serial_println!("[gpu.power] at={} action=keep reason=integrated", gpu); continue; }
        if crate::safe_start() { serial_println!("[gpu.power] at={} action=keep reason=safe_start", gpu); continue; }
        let port = *chain.last().unwrap();
        if let Some(pa) = fb.filter(|pa| bridge_forwards(port, *pa)) {
            serial_println!("[gpu.power] at={} action=keep reason=boot_framebuffer fb={:#x}", gpu, pa); continue;
        }
        let port_alone = devices.iter().all(|x| x.ecam != 0 || x.bus != gpu.bus || x.dev == gpu.dev);
        let funcs = devices.iter().filter(|x| x.ecam == 0 && x.bus == gpu.bus && x.dev == gpu.dev).map(|x| Bdf::new(x.bus, x.dev, x.func)).collect();
        let mut off = Off { gpu, vendor: d.vendor_id, device: d.device_id, funcs, chain, port, port_alone, port_d3: false, saved: Vec::new(), port_saved: None, cold: false, on: true };
        // A GPU its driver boots stays powered, recorded so its leases can change hands
        // and its power can be cut once they are parked.
        if nvidia_driven && d.vendor_id == 0x10DE {
            serial_println!("[gpu.power] at={} name=\"{}\" action=keep reason=driver service=sexgpu-nv", gpu, name);
        } else {
            save_and_queue(&mut off, &mut power);
            serial_println!("[gpu.power] at={} name=\"{}\" action=off state=d3hot acpi=pending", gpu, name);
        }
        OFF.lock().push(off);
    }
    power
}

/// Saves every function's header (and the root port's) and queues them for D3hot.
fn save_and_queue(o: &mut Off, power: &mut Vec<pm::Entry>) {
    o.saved = o.funcs.iter().map(|&f| (f, pm::save(&mut Hw, f))).collect();
    o.port_saved = o.port_alone.then(|| pm::save(&mut Hw, o.port));
    power.extend(o.funcs.iter().map(|&f| pm::Entry::new(f, pm::D3HOT)));
    (o.port_d3, o.cold, o.on) = (false, false, false);
}

/// Back to D0 with the configuration restored, once the ACPI service has turned the
/// power resources back on. False if it does not come back.
fn power_on(o: &mut Off) -> bool {
    if o.port_d3 {
        if let Some(h) = o.port_saved.as_ref() {
            let _ = pm::set_state(&mut Hw, o.port, pm::D0, &mut None);
            pm::restore(&mut Hw, o.port, h);
        }
        o.port_d3 = false;
    }
    // After D3cold the link retrains: up to a second before the device answers.
    let mut waited = 0;
    while !exists(o.gpu) && waited < 1_000 { stall_us(1_000); waited += 1; }
    if !exists(o.gpu) { serial_println!("[gpu.power] at={} action=on ok=0 reason=no_answer", o.gpu); return false; }
    let mut p: Vec<_> = o.saved.iter().map(|&(f, _)| pm::Entry::new(f, pm::D0)).collect();
    crate::pci_power::apply_barrier(&mut p);
    for (f, h) in &o.saved { pm::restore(&mut Hw, *f, h); }
    o.on = true;
    serial_println!("[gpu.power] at={} action=on ok=1 cold={} waited_ms={}", o.gpu, o.cold as u8, waited);
    true
}

/// The power group (index in the `FW_DGPU` list) a function on `bus` belongs to, and
/// whether it is powered now.
pub fn group(bus: u8) -> Option<(u8, bool)> {
    OFF.lock().iter().enumerate().find(|(_, o)| o.gpu.bus == bus).map(|(i, o)| (i as u8, o.on))
}

fn pack(b: Bdf) -> u64 { w::bdf(b.bus, b.dev, b.func) as u64 }

/// `FW_DGPU`, for the ACPI service (FIRMWARE right).
pub fn firmware_op(arg: u64, arg2: u64, arg3: u64) -> [u64; 5] {
    let (op, index) = (arg & 0xFF, (arg >> 8) as usize);
    let mut list = OFF.lock();
    let Some(o) = list.get_mut(index) else { return [w::INVALID, 0, 0, 0, 0] };
    match op {
        w::DGPU_INFO => {
            let mut words = [0u64; 2];
            for (i, b) in o.chain.iter().take(8).enumerate() { words[i / 4] |= pack(*b) << ((i % 4) * 16); }
            let (enrolled, held) = crate::lease_handover::group_state(index as u8);
            [w::OK, pack(o.gpu) | (o.port_alone as u64) << 16 | (o.on as u64) << 17 | (held as u64) << 18 | (enrolled as u64) << 19 | (o.chain.len().min(8) as u64) << 20 | (o.vendor as u64) << 32,
             words[0], words[1], o.device as u64]
        }
        w::DGPU_PORT_D3 if o.port_alone && !o.on => {
            let _ = pm::set_state(&mut Hw, o.port, pm::D3HOT, &mut None);
            o.port_d3 = true;
            [w::OK, 0, 0, 0, 0]
        }
        w::DGPU_DONE => { o.cold = arg2 > 0 && arg3 != 0; [w::OK, 0, 0, 0, 0] }
        w::DGPU_RESTORE if !o.on => {
            let on = power_on(o);
            let generation = if on { crate::lease_handover::power_restored(index as u8) } else { 0 };
            let back = on
                && o.saved.iter().all(|(f, _)| pm::state(&mut Hw, *f).map_or(true, |s| s == pm::D0))
                && o.saved.first().map_or(false, |(f, h)| rd(*f, 0x10) == h.header[4]);
            [w::OK, on as u64, back as u64, generation as u64, 0]
        }
        // Admission for a power cut: refused while a driver holds a lease behind it.
        w::DGPU_PREPARE if o.on => {
            if !crate::lease_handover::power_cut(index as u8) {
                serial_println!("[gpu.power] at={} action=prepare ok=0 reason=lease_held", o.gpu);
                return [w::BUSY, 0, 0, 0, 0];
            }
            let mut p = Vec::new();
            save_and_queue(o, &mut p);
            crate::pci_power::apply_barrier(&mut p);
            [w::OK, 0, 0, 0, 0]
        }
        _ => [w::INVALID, 0, 0, 0, 0],
    }
}
