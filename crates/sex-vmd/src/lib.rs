//! Intel Volume Management Device (VMD): the PCI bus that Intel RST "RAID On"
//! puts NVMe drives behind. With VMD on, the drives are not on the normal PCI
//! bus at all. The VMD controller (class 01:04, e.g. 8086:9a0b on Tiger Lake)
//! has three BARs:
//!
//! * BAR0 `CFGBAR`: an ECAM window for its own PCI domain, 1 MiB per bus,
//!   starting at bus 0, 128 or 224 (VMCONFIG bits 9:8 when VMCAP bit 0 is set).
//! * BAR2 `MEMBAR1`: non-prefetchable memory for the devices behind it.
//! * BAR4 `MEMBAR2`: prefetchable memory; its first 8 KiB holds VMD's own
//!   MSI-X table and is never handed out.
//!
//! This crate is the bus driver's logic, free of hardware access so it runs on
//! the host: number the buses behind each root port, give every memory BAR an
//! address inside MEMBAR1/MEMBAR2, open the bridge windows to match, and turn on
//! memory decoding and bus mastering. The kernel then hands each device found
//! (an NVMe drive, normally) to its driver like any other PCI device.
//!
//! Firmware leaves its own setup behind, which may be partial (the RST UEFI
//! driver only sets up what it booted from), so everything is assigned afresh,
//! as Linux's vmd driver also does. Facts used: the PCI and PCIe base specs and
//! the VMD register meanings documented in Linux's drivers/pci/controller/vmd.c
//! (read only).
#![no_std]

/// Intel VMD controllers, by device id. All are vendor 8086, class 01:04.
pub const DEVICE_IDS: &[u16] = &[
    0x201d, // Skylake-SP / Cascade Lake-SP
    0x28c0, // VMD in a guest (shadow registers)
    0x467f, // Alder Lake
    0x4c3d, // Rocket Lake
    0x7d0b, // Meteor Lake
    0x9a0b, // Tiger Lake (Alienware x17 R1 and most 2021 laptops)
    0xa77f, // Raptor Lake
    0xad0b, // Arrow Lake
    0xb60b, // Lunar Lake
    0xb06f, // Panther Lake
];

pub fn is_vmd(vendor: u16, device: u16) -> bool { vendor == 0x8086 && DEVICE_IDS.contains(&device) }

/// VMD capability (config 0x40) and configuration (0x44) registers.
pub const VMCAP: u16 = 0x40;
pub const VMCONFIG: u16 = 0x44;
/// The first bus number of the VMD domain.
pub fn bus_start(vmcap: u32, vmconfig: u32) -> u8 {
    if vmcap & 1 == 0 { return 0; }
    match (vmconfig >> 8) & 3 { 1 => 128, 2 => 224, _ => 0 }
}

/// MEMBAR2 begins with VMD's own MSI-X table.
pub const MEMBAR2_RESERVED: u64 = 0x2000;

/// VMCONFIG bit 1: interrupts of the devices behind VMD go through VMD's own MSI-X
/// table. A child's MSI-X entry then names a VMD vector, not a CPU.
pub const VMCONFIG_MSI_REMAP: u32 = 1 << 1;

/// VMD vectors the devices behind it may use. Vector 0 is left alone: on client parts
/// (Tiger Lake and later) it carries VMD's own events, and Linux skips it there too.
pub const FIRST_CHILD_VECTOR: u16 = 1;

/// What a child device writes into its MSI-X entry to raise VMD vector `index`: the
/// usual 0xFEE address with the vector in the destination field, and data 0. VMD
/// catches the write and raises its own entry `index`, which points at a CPU vector.
pub fn child_msi(index: u16) -> (u32, u32) { (0xFEE0_0000 | ((index as u32 & 0xff) << 12), 0) }

/// VMD's own MSI-X vectors, handed out to the devices behind it in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vectors { size: u16, next: u16 }

impl Vectors {
    /// `size`: entries in VMD's MSI-X table (at most 256: the index travels in 8 bits).
    pub fn new(size: u16) -> Self { Vectors { size: size.min(256), next: FIRST_CHILD_VECTOR } }
    pub fn free(&self) -> u16 { self.size.saturating_sub(self.next) }
    /// `n` consecutive vectors, or None when fewer are left.
    pub fn take(&mut self, n: u16) -> Option<u16> {
        if n == 0 || n > self.free() { return None; }
        let first = self.next;
        self.next += n;
        Some(first)
    }
}

/// Config space of the VMD domain, addressed by bus number relative to the
/// domain's first bus (the CFGBAR offset). Bridge registers, on the other hand,
/// hold absolute bus numbers (first bus + relative); `configure` writes those.
pub trait ConfigSpace {
    fn read(&mut self, bus: u8, dev: u8, func: u8, offset: u16) -> u32;
    fn write(&mut self, bus: u8, dev: u8, func: u8, offset: u16, value: u32);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window { pub base: u64, pub length: u64 }

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bar { pub index: u8, pub address: u64, pub length: u64, pub prefetchable: bool, pub wide: bool }

/// A device found behind VMD, with its BARs as assigned.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Device {
    pub bus: u8, pub dev: u8, pub func: u8,
    pub vendor: u16, pub device: u16,
    pub class: u8, pub subclass: u8, pub prog_if: u8,
    pub bridge: bool,
    pub bars: [Bar; 6],
    pub bar_count: u8,
}

impl Device {
    pub fn bars(&self) -> &[Bar] { &self.bars[..(self.bar_count as usize).min(self.bars.len())] }
    pub fn bar(&self, index: u8) -> Option<Bar> { self.bars().iter().copied().find(|b| b.index == index) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// More buses are needed than the CFGBAR covers (or bridge nesting exceeded).
    OutOfBuses,
    /// A BAR or bridge window does not fit in what is left of MEMBAR1/MEMBAR2.
    OutOfMemory { bus: u8, dev: u8, func: u8, bar: u8, length: u64 },
    /// More devices than the caller's list holds.
    TooManyDevices,
    /// A MEMBAR window overflows the 64-bit address space.
    InvalidWindow,
}

const BRIDGE_ALIGN: u64 = 1 << 20;
const MAX_BRIDGE_DEPTH: u8 = 32;

struct Cursor { next: u64, end: u64 }
impl Cursor {
    fn take(&mut self, length: u64, align: u64) -> Option<u64> {
        let at = self.next.checked_add(align.checked_sub(1)?).filter(|_| length > 0 && align.is_power_of_two())? & !(align - 1);
        let end = at.checked_add(length).filter(|&e| e <= self.end)?;
        self.next = end;
        Some(at)
    }
    /// Align up to `align` without ever moving backwards; caps at `self.end` if alignment
    /// would overflow or exceed `self.end`. Returns `true` if the aligned position fits.
    fn align_up(&mut self, align: u64) -> bool {
        if !align.is_power_of_two() { return false; }
        let aligned = self.next.checked_add(align - 1).map(|v| v & !(align - 1));
        self.next = aligned.filter(|&a| a <= self.end).unwrap_or(self.end);
        aligned.is_some_and(|a| a <= self.end)
    }
}

struct Walk<'a, C: ConfigSpace> {
    cfg: &'a mut C,
    buses: u16,
    next_bus: u16,
    /// Absolute number of relative bus 0 (VMD's bus start: 0, 128 or 224).
    first: u16,
    depth: u8,
    mem: Cursor,
    pref: Cursor,
    /// Non-prefetchable bridge windows are 32-bit; if MEMBAR1 lies above 4 GiB
    /// 64-bit BARs go to the prefetchable window instead (allowed on PCIe).
    mem_32bit: bool,
    out: &'a mut [Device],
    found: usize,
}

fn valid_id(id: u32) -> bool { id != u32::MAX && !matches!(id & 0xFFFF, 0 | 0xFFFF) }

fn checked_end(w: Window) -> Result<u64, Error> { w.base.checked_add(w.length).ok_or(Error::InvalidWindow) }

/// Set up everything behind the VMD controller and list what is there.
/// `first_bus` is the domain's first bus number (`bus_start`); `buses` is how
/// many buses the CFGBAR covers (its length / 1 MiB). Returns how many entries
/// of `out` were filled; bridges are listed too (with `bridge` set). Device
/// bus numbers in `out` are relative, like `ConfigSpace`'s.
pub fn configure<C: ConfigSpace>(cfg: &mut C, first_bus: u8, buses: u16, membar1: Window, membar2: Window, out: &mut [Device]) -> Result<usize, Error> {
    let (mem1_end, mem2_end) = (checked_end(membar1)?, checked_end(membar2)?);
    let pref_base = membar2.base.checked_add(MEMBAR2_RESERVED.min(membar2.length)).ok_or(Error::InvalidWindow)?;
    let mut walk = Walk {
        cfg, buses: buses.min(256 - first_bus as u16), next_bus: 1, first: first_bus as u16, depth: 0,
        mem: Cursor { next: membar1.base, end: mem1_end },
        pref: Cursor { next: pref_base, end: mem2_end },
        mem_32bit: mem1_end <= 1 << 32,
        out, found: 0,
    };
    if walk.buses == 0 { return Err(Error::OutOfBuses); }
    walk.bus(0)?;
    Ok(walk.found)
}

const COMMAND: u16 = 0x04;
const MEMORY: u32 = 1 << 1;
const MASTER: u32 = 1 << 2;
const IO: u32 = 1 << 0;
const INTX_OFF: u32 = 1 << 10;

impl<C: ConfigSpace> Walk<'_, C> {
    fn rd(&mut self, (b, d, f): (u8, u8, u8), off: u16) -> Option<u32> {
        let v = self.cfg.read(b, d, f, off);
        (v != u32::MAX).then_some(v)
    }
    fn wr(&mut self, (b, d, f): (u8, u8, u8), off: u16, v: u32) { self.cfg.write(b, d, f, off, v); }
    fn wr_bar(&mut self, p: (u8, u8, u8), at: u16, wide: bool, lo: u32, hi: u32) {
        self.wr(p, at, lo);
        if wide { self.wr(p, at + 4, hi); }
    }

    fn bus(&mut self, bus: u8) -> Result<(), Error> {
        for dev in 0..32u8 {
            if !valid_id(self.cfg.read(bus, dev, 0, 0)) { continue; }
            let Some(hdr0) = self.rd((bus, dev, 0), 0x0C) else { continue };
            for func in 0..if hdr0 & 0x0080_0000 != 0 { 8 } else { 1 } {
                let id = self.cfg.read(bus, dev, func, 0);
                if valid_id(id) { self.function((bus, dev, func), id)?; }
            }
        }
        Ok(())
    }

    fn function(&mut self, p: (u8, u8, u8), id: u32) -> Result<(), Error> {
        let (Some(class), Some(hdr), Some(cmd)) = (self.rd(p, 0x08), self.rd(p, 0x0C), self.rd(p, COMMAND)) else { return Ok(()) };
        let (header, command) = ((hdr >> 16) as u8 & 0x7F, cmd & 0xFFFF);
        self.wr(p, COMMAND, command & !(MEMORY | IO | MASTER));
        let slot = self.found;
        if slot >= self.out.len() { return Err(Error::TooManyDevices); }
        self.found += 1;
        let (bus, dev, func) = p;
        let mut d = Device { bus, dev, func, vendor: id as u16, device: (id >> 16) as u16, class: (class >> 24) as u8, subclass: (class >> 16) as u8, prog_if: (class >> 8) as u8, bridge: header == 1, ..Default::default() };
        let slots = match header { 0 => 6, 1 => 2, _ => 0 };
        let mut i = 0;
        while i < slots { i += 1 + self.bar(p, i, slots, &mut d)? as u8; }
        if d.bridge { self.bridge(p)?; }
        self.wr(p, COMMAND, (command & !IO) | MEMORY | MASTER | INTX_OFF);
        self.out[slot] = d;
        Ok(())
    }

    /// Size one BAR and place it. Returns whether it took two slots.
    fn bar(&mut self, p: (u8, u8, u8), index: u8, slots: u8, d: &mut Device) -> Result<bool, Error> {
        let at = 0x10 + 4 * index as u16;
        let Some(low) = self.rd(p, at).filter(|&l| l & 1 == 0) else { return Ok(false) };
        let (bar_type, prefetchable) = ((low >> 1) & 3, low & 8 != 0);
        let wide = bar_type == 2;
        if (bar_type != 0 && !wide) || (wide && index + 1 >= slots) { return Ok(false); }
        self.wr_bar(p, at, wide, u32::MAX, u32::MAX);
        let Some(probe_lo) = self.rd(p, at).filter(|&v| v & 1 == 0) else { return Ok(wide) };
        let probe_hi = if wide { self.cfg.read(p.0, p.1, p.2, at + 4) } else { u32::MAX };
        let mask = (probe_lo & !0xF) as u64 | ((probe_hi as u64) << 32);
        let length = (!mask).wrapping_add(1);
        if (!wide && probe_lo & !0xF == 0) || mask == 0 || length == 0 || !length.is_power_of_two() {
            self.wr_bar(p, at, wide, 0, 0);
            return Ok(wide);
        }
        let align = length.max(4096);
        let use_pref = wide && (prefetchable || !self.mem_32bit);
        let oom = Error::OutOfMemory { bus: p.0, dev: p.1, func: p.2, bar: index, length };
        let mut addr = if use_pref { self.pref.take(length, align) } else { self.mem.take(length, align) };
        if addr.is_none() && wide && !use_pref { addr = self.pref.take(length, align); }
        let address = addr.ok_or(oom)?;
        if !wide && address.checked_add(length).map_or(true, |end| end > 1 << 32) { return Err(oom); }
        self.wr_bar(p, at, wide, (address as u32 & !0xF) | (low & 0xF), (address >> 32) as u32);
        if let Some(s) = d.bars.get_mut(d.bar_count as usize) { *s = Bar { index, address, length, prefetchable, wide }; d.bar_count += 1; }
        Ok(wide)
    }

    fn bridge(&mut self, p: (u8, u8, u8)) -> Result<(), Error> {
        if self.next_bus >= self.buses || self.depth >= MAX_BRIDGE_DEPTH { return Err(Error::OutOfBuses); }
        let Some(bus_reg) = self.rd(p, 0x18) else { return Ok(()) };
        let (sec, reg, first) = (self.next_bus as u8, bus_reg & 0xFF00_0000, self.first);
        self.next_bus += 1;
        let bw = |sub: u16| reg | (first + p.0 as u16) as u32 | ((first + sec as u16) as u32) << 8 | ((first + sub) as u32) << 16;
        self.wr(p, 0x18, bw(self.buses - 1));
        self.mem.align_up(BRIDGE_ALIGN);
        self.pref.align_up(BRIDGE_ALIGN);
        let (m0, p0) = (self.mem.next, self.pref.next);
        self.depth += 1;
        let res = self.bus(sec);
        self.depth -= 1;
        res?;
        let (mu, pu) = (self.mem.next > m0, self.pref.next > p0);
        if (mu && !self.mem.align_up(BRIDGE_ALIGN)) || (pu && !self.pref.align_up(BRIDGE_ALIGN)) {
            return Err(Error::OutOfMemory { bus: p.0, dev: p.1, func: p.2, bar: 0, length: BRIDGE_ALIGN });
        }
        let (m1, p1) = (self.mem.next, self.pref.next);
        let io = self.cfg.read(p.0, p.1, p.2, 0x1C) & 0xFFFF_0000;
        let mem = if self.mem_32bit && mu { window_word(m0, m1) } else { 0x0000_FFF0 };
        let pref = if pu { window_word(p0, p1) } else { 0x0000_FFF0 };
        let (hb, hl) = if pu && p1 > p0 { ((p0 >> 32) as u32, ((p1 - 1) >> 32) as u32) } else { (u32::MAX, 0) };
        self.wr(p, 0x18, bw(self.next_bus - 1));
        self.wr(p, 0x1C, io | 0x00F0);
        self.wr(p, 0x30, 0xFFFF);
        self.wr(p, 0x20, mem);
        self.wr(p, 0x24, pref | 0x0001_0001);
        self.wr(p, 0x28, hb);
        self.wr(p, 0x2C, hl);
        Ok(())
    }
}

/// Base/limit register word for [start, end); closed (base > limit) if empty.
fn window_word(start: u64, end: u64) -> u32 {
    if end <= start { return 0x0000_FFF0; }
    let base = ((start >> 16) as u32) & 0xFFF0;
    let limit = (((end - 1) >> 16) as u32) & 0xFFF0;
    base | limit << 16
}
