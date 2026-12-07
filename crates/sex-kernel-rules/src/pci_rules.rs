// SPDX-License-Identifier: GPL-3.0-only
//! Pure, hardware-free PCI configuration, BAR sizing/assignment, command-lease
//! validation, VMD ECAM/MSI-X window math, and PCIe power-state transition rules.
//!
//! Nothing here touches I/O ports, MMIO, kernel locks, or kernel types: hardware
//! access is abstracted behind small traits so the exact same logic runs in Ring-0
//! and in host unit tests.

// ── PCI config header, BAR probing, BAR64 assignment, bus scan, exclusivity ──

/// Single-function PCI configuration space access (32-bit aligned registers).
pub trait FunctionConfig {
    fn read_u32(&self, offset: u8) -> u32;
    fn write_u32(&self, offset: u8, value: u32);
}

/// Bus-wide PCI configuration space access (32-bit aligned registers).
pub trait ConfigSpace {
    fn read_u32(&self, bus: u8, dev: u8, func: u8, offset: u8) -> u32;
    fn write_u32(&self, bus: u8, dev: u8, func: u8, offset: u8, value: u32);
}

/// Result of a verified PCI command register update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommandApplied {
    pub before: u16,
    pub after: u16,
    pub changed: bool,
}

/// Verify device identity at offset `0x00`, read command at `0x04`, write `next(before)`
/// via 16-bit write only when changed, and verify readback matches `expected`.
pub fn execute_command(
    vendor_id: u16,
    device_id: u16,
    mut read_u32: impl FnMut(u8) -> u32,
    mut write_u16_cmd: impl FnMut(u16),
    next: impl FnOnce(u16) -> u16,
) -> Option<CommandApplied> {
    if read_u32(0) != id_word(vendor_id, device_id) {
        return None;
    }
    let before = read_u32(4) as u16;
    let expected = next(before);
    if expected != before {
        write_u16_cmd(expected);
    }
    let after = read_u32(4) as u16;
    if after != expected {
        return None;
    }
    Some(CommandApplied {
        before,
        after,
        changed: before != after,
    })
}

/// Legacy PCI Type-1 configuration address (`0xCF8`) for `(bus, slot, func, offset)`.
pub const fn config_address(bus: u8, slot: u8, func: u8, offset: u8) -> u32 {
    ((bus as u32) << 16)
        | ((slot as u32) << 11)
        | ((func as u32) << 8)
        | (offset as u32 & 0xfc)
        | 0x8000_0000
}

/// Pack `(vendor_id, device_id)` into the PCI config offset `0x00` 32-bit word.
pub const fn id_word(vendor_id: u16, device_id: u16) -> u32 {
    (vendor_id as u32) | ((device_id as u32) << 16)
}

/// 32-bit aligned byte offset within a 256-byte legacy PCI config header.
pub const fn legacy_reg_offset(offset: u8) -> u64 {
    (offset as u64) & 0xFC
}

/// 32-bit aligned byte offset within a 4 KiB PCIe ECAM page.
pub const fn ecam_reg_offset(offset: u16) -> u64 {
    (offset as u64) & 0xFFC
}

/// Pack up to 8 bytes from `body[..len]` starting at chunk `idx` into a little-endian `u64`.
/// Returns `u64::MAX` once `idx * 8 >= len`.
pub fn pack_body_chunk(body: &[u8], len: usize, idx: usize) -> u64 {
    let start = idx.saturating_mul(8);
    if start >= len {
        return u64::MAX;
    }
    let end = core::cmp::min(start + 8, core::cmp::min(len, body.len()));
    let mut packed = 0u64;
    let mut i = 0usize;
    while i < end.saturating_sub(start) {
        packed |= (body[start + i] as u64) << (i * 8);
        i += 1;
    }
    packed
}

/// Decoded PCI header identity and class fields from registers `0x00` and `0x08`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PciHeaderFields {
    pub vendor_id: u16,
    pub device_id: u16,
    pub class_id: u8,
    pub subclass_id: u8,
    pub prog_if: u8,
}

pub const fn decode_header(id: u32, class_rev: u32) -> PciHeaderFields {
    PciHeaderFields {
        vendor_id: id as u16,
        device_id: (id >> 16) as u16,
        class_id: (class_rev >> 24) as u8,
        subclass_id: (class_rev >> 16) as u8,
        prog_if: (class_rev >> 8) as u8,
    }
}

/// Probe a memory BAR's original words and sizing mask words without leaving decode enabled.
///
/// Restores both BAR words and the lower 16-bit command register (never echoing W1C status bits).
/// Returns `(low, high, mask_low, mask_high)` for 32-bit (`type=0`) or 64-bit (`type=2`) memory BARs.
pub fn probe_bar_words<F: FunctionConfig>(dev: &F, index: u8) -> Option<(u32, u32, u32, u32)> {
    if index > 5 {
        return None;
    }
    let at = 0x10 + index * 4;
    let low = dev.read_u32(at);
    if low & 1 != 0 || !matches!((low >> 1) & 3, 0 | 2) {
        return None;
    }
    let wide = ((low >> 1) & 3) == 2;
    if wide && index == 5 {
        return None;
    }
    let high = if wide { dev.read_u32(at + 4) } else { 0 };
    let command = dev.read_u32(0x04) & 0xffff;
    dev.write_u32(0x04, command & !7);
    dev.write_u32(at, u32::MAX);
    if wide {
        dev.write_u32(at + 4, u32::MAX);
    }
    let mask_low = dev.read_u32(at);
    let mask_high = if wide { dev.read_u32(at + 4) } else { 0 };
    dev.write_u32(at, low);
    if wide {
        dev.write_u32(at + 4, high);
    }
    dev.write_u32(0x04, command);
    Some((low, high, mask_low, mask_high))
}

/// Read the raw programmed base address of BAR `index` (I/O, 32-bit memory, or 64-bit memory).
pub fn read_bar_address<F: FunctionConfig>(dev: &F, index: u8) -> u64 {
    let offset = 0x10 + (index * 4);
    let bar = dev.read_u32(offset);
    if bar & 0x1 != 0 {
        (bar & 0xFFFF_FFFC) as u64
    } else if (bar >> 1) & 0x3 == 0x2 {
        let bar_high = dev.read_u32(offset + 4);
        ((bar_high as u64) << 32) | (bar as u64 & 0xFFFF_FFF0)
    } else {
        (bar & 0xFFFF_FFF0) as u64
    }
}

/// Read a memory BAR's 32-bit or 64-bit base address, returning `0` for I/O BARs.
pub fn read_mem_bar_address<F: FunctionConfig>(dev: &F, index: u8) -> u64 {
    let at = 0x10 + 4 * index;
    let lo = dev.read_u32(at);
    if lo & 1 != 0 {
        return 0;
    }
    let hi = if (lo >> 1) & 3 == 2 {
        dev.read_u32(at + 4)
    } else {
        0
    };
    ((hi as u64) << 32) | (lo & !0xf) as u64
}

/// Outcome of attempting to assign a boot address to an unassigned 64-bit memory BAR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bar64Assign {
    Assigned { base: u64, length: u64, top: u64 },
    Skipped { length: u64, top: u64 },
    NotApplicable,
}

/// Assign a naturally aligned address above 4 GiB (and below `2^39`) to an empty 64-bit memory BAR,
/// placed at least 1 MiB above every existing 64-bit BAR and bridge prefetchable window on `bus`.
pub fn assign_bar64<F: FunctionConfig, C: ConfigSpace>(
    dev: &F,
    bus: u8,
    slot: u8,
    func: u8,
    index: u8,
    present: &[(u8, u8, u8, u32)],
    cfg: &C,
) -> Bar64Assign {
    if index > 4 {
        return Bar64Assign::NotApplicable;
    }
    let at = 0x10 + index * 4;
    let low = dev.read_u32(at);
    if low & 1 != 0 || (low >> 1) & 3 != 2 || low & !15 != 0 || dev.read_u32(at + 4) != 0 {
        return Bar64Assign::NotApplicable;
    }
    let command = dev.read_u32(0x04) & 0xffff;
    dev.write_u32(0x04, command & !7);
    dev.write_u32(at, u32::MAX);
    dev.write_u32(at + 4, u32::MAX);
    let mask = ((dev.read_u32(at + 4) as u64) << 32) | (dev.read_u32(at) & !15) as u64;
    let length = (!mask).wrapping_add(1);
    if length < 16 || !length.is_power_of_two() || length > (1 << 30) {
        dev.write_u32(at, low);
        dev.write_u32(at + 4, 0);
        dev.write_u32(0x04, command);
        return Bar64Assign::NotApplicable;
    }
    let mut top = 0u64;
    for &(b, d, f, _) in present.iter().filter(|p| p.0 == bus) {
        let header = (cfg.read_u32(b, d, f, 0x0c) >> 16) as u8 & 0x7f;
        let bars = if header == 0 { 6u8 } else { 0 };
        let mut i = 0u8;
        while i < bars {
            let lo = cfg.read_u32(b, d, f, 0x10 + i * 4);
            let wide = lo & 1 == 0 && (lo >> 1) & 3 == 2 && i + 1 < bars;
            if wide && (b, d, f, i) != (bus, slot, func, index) {
                let base = (lo & !15) as u64 | (cfg.read_u32(b, d, f, 0x14 + i * 4) as u64) << 32;
                if base >= 1 << 32 {
                    let cmd = cfg.read_u32(b, d, f, 0x04) & 0xffff;
                    cfg.write_u32(b, d, f, 0x04, cmd & !7);
                    cfg.write_u32(b, d, f, 0x10 + i * 4, u32::MAX);
                    cfg.write_u32(b, d, f, 0x14 + i * 4, u32::MAX);
                    let m = ((cfg.read_u32(b, d, f, 0x14 + i * 4) as u64) << 32)
                        | (cfg.read_u32(b, d, f, 0x10 + i * 4) & !15) as u64;
                    cfg.write_u32(b, d, f, 0x10 + i * 4, lo);
                    cfg.write_u32(b, d, f, 0x14 + i * 4, (base >> 32) as u32);
                    cfg.write_u32(b, d, f, 0x04, cmd);
                    top = top.max(base.saturating_add((!m).wrapping_add(1)));
                }
            }
            i += if wide { 2 } else { 1 };
        }
        if header == 1 {
            let pl = cfg.read_u32(b, d, f, 0x24);
            if pl & 0xf == 1 {
                let limit = (((cfg.read_u32(b, d, f, 0x2c) as u64) << 32)
                    | ((pl >> 16) as u64 & 0xfff0) << 16)
                    | 0xf_ffff;
                let base =
                    ((cfg.read_u32(b, d, f, 0x28) as u64) << 32) | ((pl as u64 & 0xfff0) << 16);
                if base >= 1 << 32 && limit > base {
                    top = top.max(limit + 1);
                }
            }
        }
    }
    let align = length.max(1 << 20);
    let base = (top.max(1 << 32) + (1 << 20) + align - 1) & !(align - 1);
    if top == 0 || base + length > (1 << 39) {
        dev.write_u32(at, low);
        dev.write_u32(at + 4, 0);
        dev.write_u32(0x04, command);
        return Bar64Assign::Skipped { length, top };
    }
    dev.write_u32(at, (base as u32 & !15) | (low & 15));
    dev.write_u32(at + 4, (base >> 32) as u32);
    dev.write_u32(0x04, command);
    Bar64Assign::Assigned { base, length, top }
}

/// Walk all 256 buses x 32 devices (and functions 1..7 on multi-function devices).
pub fn scan_present<C: ConfigSpace>(cfg: &C, mut emit: impl FnMut(u8, u8, u8, u32)) {
    for bus in 0..256u16 {
        for dev in 0..32u8 {
            let id = cfg.read_u32(bus as u8, dev, 0, 0);
            if id & 0xFFFF == 0xFFFF {
                continue;
            }
            emit(bus as u8, dev, 0, id);
            let multi = (cfg.read_u32(bus as u8, dev, 0, 0x0C) >> 16) & 0x80 != 0;
            if !multi {
                continue;
            }
            for func in 1..8u8 {
                let id = cfg.read_u32(bus as u8, dev, func, 0);
                if id & 0xFFFF != 0xFFFF {
                    emit(bus as u8, dev, func, id);
                }
            }
        }
    }
}

/// True when no memory BAR of any PCI function in `present` other than `(bus, dev, func, index)`
/// starts inside the 4 KiB page `[page, page + 4096)`.
pub fn is_page_exclusive<C: ConfigSpace>(
    cfg: &C,
    present: &[(u8, u8, u8, u32)],
    page: u64,
    bus: u8,
    dev: u8,
    func: u8,
    index: u8,
) -> bool {
    for &(b, d, f, _) in present {
        let header = (cfg.read_u32(b, d, f, 0x0c) >> 16) as u8;
        let bars = match header & 0x7f {
            0 => 6u8,
            1 => 2,
            _ => 0,
        };
        let mut i = 0u8;
        while i < bars {
            let low = cfg.read_u32(b, d, f, 0x10 + i * 4);
            let wide = low & 1 == 0 && (low >> 1) & 3 == 2 && i + 1 < bars;
            let base = if low & 1 != 0 {
                0
            } else {
                (low & !15) as u64
                    | if wide {
                        (cfg.read_u32(b, d, f, 0x14 + i * 4) as u64) << 32
                    } else {
                        0
                    }
            };
            let own = (b, d, f, i) == (bus, dev, func, index);
            if !own && base != 0 && base >= page && base < page + 4096 {
                return false;
            }
            i += if wide { 2 } else { 1 };
        }
    }
    true
}

// ── pci_command capability validation & syscall dispatch state machine ───────

/// Expected synthetic region ID for a protection domain's BAR0 view in `slot`.
pub const fn bar0_view_region_id(pd_id: u32, slot: u32) -> Option<u32> {
    match pd_id.checked_mul(1024) {
        Some(n) => match n.checked_add(0x10000) {
            Some(m) => m.checked_add(slot),
            None => None,
        },
        None => None,
    }
}

/// Validated metadata for a PCI capability's BAR0 memory view.
#[derive(Debug, Clone, Copy)]
pub struct ViewInfo {
    pub region_id: u32,
    pub length: u64,
    pub info_ok: bool,
    pub rights_exact: bool,
    pub has_dma_base: bool,
    pub has_peer_pd: bool,
}

/// Hardware-free projection of a held PCI capability slot.
#[derive(Debug, Clone, Copy)]
pub struct PciLeaseInfo {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub vendor_id: u16,
    pub device_id: u16,
    pub class: u32,
    pub window: (u32, u32),
    pub has_command: bool,
    pub has_virtio: bool,
    pub view: Option<ViewInfo>,
    pub view_max: u64,
    pub complete: bool,
    pub dma_slot: u32,
    pub dma_region_id: u32,
    pub dma_bytes: u64,
    pub is_nvidia_gpu: bool,
}

/// Hardware-free projection of a held memory-region capability slot.
#[derive(Debug, Clone, Copy)]
pub struct RegionInfo {
    pub region_id: u32,
    pub length: u64,
    pub has_peer_pd: bool,
    pub dma_view_ok: bool,
}

/// Protocol constants for `handle_identity` dispatch and display-register whitelisting.
#[derive(Debug, Clone, Copy)]
pub struct IdentityConfig {
    pub denied: u64,
    pub query_window: u64,
    pub query_subsystem: u64,
    pub query_nvidia_bars: u64,
    pub lease_state: u64,
    pub lease_claim: u64,
    pub lease_release: u64,
    pub intel_slot: u64,
    pub intel_max: u64,
    pub amd_slot: u64,
    pub amd_max: u64,
}

/// Protocol constants for USB-network shared-region fallback in `handle_network_config`.
#[derive(Debug, Clone, Copy)]
pub struct UsbNetConfig {
    pub denied: u64,
    pub slot: u64,
    pub region_id: u32,
    pub bytes: u64,
}

/// Outcome of `handle_identity`: either a completed 5-word reply or a resolved identity to log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdentityResult {
    Reply([u64; 5]),
    Resolved { slot: u32, vendor: u16, product: u16 },
}

/// Host callbacks bridging `pci_command` rules to a protection domain and PCI config space.
pub trait CommandHost {
    type Update;
    fn pd_id(&self) -> u32;
    fn decode_slot(&self, raw: u64) -> Option<u32>;
    fn pci_lease(&self, slot: u32) -> Option<PciLeaseInfo>;
    fn region_info(&self, slot: u32) -> Option<RegionInfo>;
    fn lease_held(&self, slot: u32) -> bool;
    fn authorize(
        &self,
        slot: u32,
        set: u64,
        clear: u64,
    ) -> Option<(Self::Update, (u8, u8, u8, u16, u16), bool)>;
    fn virtio_page(&self, slot: u32, page: u64) -> Option<[u64; 4]>;
    fn config_read(&self, bus: u8, dev: u8, func: u8, offset: u8) -> u32;
    fn lease_handover(&self, slot: u32, a: u64, b: u64, c: u64) -> [u64; 5];
    fn boot_network(&self) -> Option<[u64; 4]>;
    fn apply_command(&self, slot: u32, update: Self::Update, set: u64, clear: u64) -> [u64; 5];
}

struct HostFn<'a, H: CommandHost> {
    host: &'a H,
    bus: u8,
    dev: u8,
    func: u8,
}

impl<H: CommandHost> FunctionConfig for HostFn<'_, H> {
    fn read_u32(&self, offset: u8) -> u32 {
        self.host.config_read(self.bus, self.dev, self.func, offset)
    }
    fn write_u32(&self, _offset: u8, _value: u32) {}
}

/// Validate a held PCI capability lease and authorize a command-bit transition on it.
pub fn held_device<H: CommandHost>(
    h: &H,
    raw_slot: u64,
    set: u64,
    clear: u64,
) -> Option<(u32, H::Update, PciLeaseInfo, bool)> {
    let slot = h.decode_slot(raw_slot)?;
    let device = h.pci_lease(slot)?;
    if !h.lease_held(slot) {
        return None;
    }
    let (update, grant_id, needs_dma) = h.authorize(slot, set, clear)?;
    if grant_id != (device.bus, device.dev, device.func, device.vendor_id, device.device_id) {
        return None;
    }
    let view = device.view?;
    if bar0_view_region_id(h.pd_id(), slot) != Some(view.region_id)
        || !view.info_ok
        || !view.rights_exact
        || view.has_dma_base
        || view.has_peer_pd
        || view.length > device.view_max
        || !device.complete
    {
        return None;
    }
    Some((slot, update, device, needs_dma))
}

/// Validate a command-less Intel/AMD display register lease (which `held_device` refuses).
pub fn display_registers<H: CommandHost>(
    h: &H,
    cfg: &IdentityConfig,
    raw_slot: u64,
) -> Option<(u32, u16, u16)> {
    let max_len = if raw_slot == cfg.intel_slot {
        cfg.intel_max
    } else if raw_slot == cfg.amd_slot {
        cfg.amd_max
    } else {
        return None;
    };
    let slot = h.decode_slot(raw_slot)?;
    let d = h.pci_lease(slot)?;
    let v = d.view?;
    let valid = !d.has_command
        && !d.has_virtio
        && (d.class >> 16) == 0x03
        && !matches!(d.vendor_id, 0 | 0xffff)
        && bar0_view_region_id(h.pd_id(), slot) == Some(v.region_id)
        && v.info_ok
        && v.rights_exact
        && !v.has_dma_base
        && !v.has_peer_pd
        && v.length > 0
        && v.length <= max_len;
    valid.then_some((slot, d.vendor_id, d.device_id))
}

/// Dispatch `pci_command::identity` (window, subsystem, NVIDIA BARs, lease handover, or identity).
#[allow(clippy::too_many_arguments)]
pub fn handle_identity<H: CommandHost>(
    h: &H,
    cfg: &IdentityConfig,
    slot: u64,
    a: u64,
    b: u64,
    c: u64,
    d: u64,
) -> IdentityResult {
    let fail = [cfg.denied, 0, 0, 0, 0];
    if a == cfg.query_window && (b | c | d) == 0 {
        let Some((_, _, device, _)) = held_device(h, slot, 0, 0) else {
            return IdentityResult::Reply(fail);
        };
        let Some(view) = device.view else {
            return IdentityResult::Reply(fail);
        };
        let (offset, length) = resolve_register_window(device.window, view.length);
        return IdentityResult::Reply([0, offset, length, 0, 0]);
    }
    if a == cfg.query_subsystem && (b | c | d) == 0 {
        let Some((_, _, device, _)) = held_device(h, slot, 0, 0) else {
            return IdentityResult::Reply(fail);
        };
        let id = h.config_read(device.bus, device.dev, device.func, 0x2c);
        let (vendor, product) = decode_subsystem_word(id);
        return IdentityResult::Reply([0, vendor, product, 0, 0]);
    }
    if a == cfg.query_nvidia_bars && (b | c | d) == 0 {
        let Some((_, _, device, _)) = held_device(h, slot, 0, 0) else {
            return IdentityResult::Reply(fail);
        };
        if !device.is_nvidia_gpu || device.vendor_id != 0x10de {
            return IdentityResult::Reply(fail);
        }
        let dev_fn = HostFn {
            host: h,
            bus: device.bus,
            dev: device.dev,
            func: device.func,
        };
        let bars = read_nvidia_bars(&dev_fn);
        return IdentityResult::Reply([
            0,
            bars[0],
            bars[1],
            bars[2],
            bdf_packed_u64(device.bus, device.dev, device.func),
        ]);
    }
    if (a == cfg.lease_state || a == cfg.lease_claim || a == cfg.lease_release) && d == 0 {
        return IdentityResult::Reply(
            h.decode_slot(slot)
                .map_or(fail, |s| h.lease_handover(s, a, b, c)),
        );
    }
    if (a | b | c | d) != 0 {
        return IdentityResult::Reply(fail);
    }
    match held_device(h, slot, 0, 0)
        .map(|(s, _, dev, _)| (s, dev.vendor_id, dev.device_id))
        .or_else(|| display_registers(h, cfg, slot))
    {
        Some((slot, vendor, product)) => IdentityResult::Resolved {
            slot,
            vendor,
            product,
        },
        None => IdentityResult::Reply(fail),
    }
}

/// Dispatch `pci_command::virtio_layout`.
pub fn handle_virtio_layout<H: CommandHost>(
    h: &H,
    denied: u64,
    slot: u64,
    page: u64,
    a: u64,
    b: u64,
    c: u64,
) -> [u64; 5] {
    let fail = [denied, 0, 0, 0, 0];
    if (a | b | c) != 0 {
        return fail;
    }
    let Some((slot, _, _, _)) = held_device(h, slot, 0, 0) else {
        return fail;
    };
    let Some(w) = h.virtio_page(slot, page) else {
        return fail;
    };
    [0, w[0], w[1], w[2], w[3]]
}

/// Dispatch `pci_command::network_config`, returning `Some(reply)` when authorized.
#[allow(clippy::too_many_arguments)]
pub fn handle_network_config<H: CommandHost>(
    h: &H,
    cfg: &UsbNetConfig,
    slot: u64,
    a: u64,
    b: u64,
    c: u64,
    d: u64,
) -> Option<[u64; 5]> {
    if (a | b | c | d) != 0 {
        return None;
    }
    let usb_ok = slot == cfg.slot
        && matches!(
            h.region_info(slot as u32),
            Some(r) if r.region_id == cfg.region_id && r.length == cfg.bytes
        );
    if held_device(h, slot, 0, 0).is_none() && !usb_ok {
        return None;
    }
    let w = h.boot_network()?;
    Some([0, w[0], w[1], w[2], w[3]])
}

/// Dispatch `pci_command::invoke` (validating reserved args, lease, and optional DMA region).
#[allow(clippy::too_many_arguments)]
pub fn handle_invoke<H: CommandHost>(
    h: &H,
    denied: u64,
    slot: u64,
    set: u64,
    clear: u64,
    reserved0: u64,
    reserved1: u64,
) -> [u64; 5] {
    let fail = [denied, 0, 0, 0, 0];
    if reserved0 != 0 || reserved1 != 0 {
        return fail;
    }
    let Some((slot, update, device, needs_dma)) = held_device(h, slot, set, clear) else {
        return fail;
    };
    if needs_dma {
        let Some(dma) = h.region_info(device.dma_slot) else {
            return fail;
        };
        if dma.region_id != device.dma_region_id
            || dma.length != device.dma_bytes
            || dma.has_peer_pd
            || !dma.dma_view_ok
        {
            return fail;
        }
    }
    h.apply_command(slot, update, set, clear)
}

/// Decode PCI subsystem vendor/device IDs from config register `0x2c`.
pub const fn decode_subsystem_word(id: u32) -> (u64, u64) {
    ((id & 0xffff) as u64, (id >> 16) as u64)
}

/// Resolve a device's register sub-window inside its leased BAR0 view.
pub const fn resolve_register_window(window: (u32, u32), view_length: u64) -> (u64, u64) {
    match window {
        (0, 0) => (0, view_length),
        (o, l) => (o as u64, l as u64),
    }
}

/// Pack `(bus, dev, func)` into the standard 16-bit PCI BDF encoding widened to `u64`.
pub const fn bdf_packed_u64(bus: u8, dev: u8, func: u8) -> u64 {
    ((bus as u64) << 8) | ((dev as u64) << 3) | (func as u64)
}

/// Known boot-time device discovery banners for hardware logging.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscoveryBanner {
    IntelIrisXe,
    SamsungNvme,
    NetworkController,
    Other,
}

pub const fn classify_discovery(vendor_id: u16, device_id: u16, class_id: u8) -> DiscoveryBanner {
    if class_id == 0x02 {
        DiscoveryBanner::NetworkController
    } else if vendor_id == 0x8086 && device_id == 0x9a60 {
        DiscoveryBanner::IntelIrisXe
    } else if vendor_id == 0x144d {
        DiscoveryBanner::SamsungNvme
    } else {
        DiscoveryBanner::Other
    }
}

/// Select the `(dma_region_id, dma_bytes)` pool for a leased PCI device.
pub const fn select_dma_pool(
    has_virtio: bool,
    is_virtio_net: bool,
    virtio_dma: (u32, u64),
    kind_dma: Option<(u32, u64)>,
    default_dma: (u32, u64),
) -> (u32, u64) {
    if has_virtio && !is_virtio_net {
        virtio_dma
    } else if let Some(d) = kind_dma {
        d
    } else {
        default_dma
    }
}

/// Read an NVIDIA GPU's BAR0 (registers), BAR1 (framebuffer), and BAR3 (instance memory).
pub fn read_nvidia_bars<F: FunctionConfig>(dev: &F) -> [u64; 3] {
    [
        read_mem_bar_address(dev, 0),
        read_mem_bar_address(dev, 1),
        read_mem_bar_address(dev, 3),
    ]
}

// ── VMD bus/ECAM window, remap table, and MSI-X geometry rules ───────────────

/// Compute the virtual/physical address inside a VMD ECAM window, or `None` if out of bounds.
pub const fn ecam_address(
    base: u64,
    buses: u16,
    bus: u8,
    dev: u8,
    func: u8,
    offset: u16,
) -> Option<u64> {
    if bus as u16 >= buses || dev >= 32 || func >= 8 || offset >= 4096 {
        return None;
    }
    Some(
        base + (((bus as u64) << 20)
            | ((dev as u64) << 15)
            | ((func as u64) << 12)
            | ((offset as u64) & 0xFFC)),
    )
}

/// Compute `(bus_count, ecam_bytes)` for a VMD CFGBAR length and starting bus number.
/// Returns `None` when CFGBAR is smaller than 1 MiB (0 buses).
pub const fn vmd_bus_window(cfg_len: u64, start_bus: u8) -> Option<(u16, u64)> {
    let cap = (cfg_len >> 20) as u16;
    let max = 256 - start_bus as u16;
    let buses = if cap < max { cap } else { max };
    if buses == 0 {
        None
    } else {
        Some((buses, (buses as u64) << 20))
    }
}

/// Decoded MSI-X table capability parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MsixTableSpec {
    pub size: u32,
    pub bir: u8,
    pub offset: u64,
}

/// Page-aligned MMIO mapping geometry for an MSI-X table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MsixMapWindow {
    pub page: u64,
    pub map_bytes: u64,
    pub page_offset: u64,
}

/// Parse MSI-X table entry count, BAR indicator (`bir`), and byte offset from capability words.
pub const fn parse_msix_table(cap_word: u32, table_reg: u32) -> MsixTableSpec {
    MsixTableSpec {
        size: ((cap_word >> 16) & 0x7ff) + 1,
        bir: (table_reg & 7) as u8,
        offset: (table_reg & !7) as u64,
    }
}

impl MsixTableSpec {
    /// Validate that the MSI-X table fits inside its BAR and compute its page-aligned MMIO window.
    pub const fn map_window(&self, bar_pa: u64, bar_len: u64) -> Option<MsixMapWindow> {
        let table_bytes = (self.size as u64) * 16;
        if self.offset + table_bytes > bar_len {
            return None;
        }
        let table_pa = bar_pa + self.offset;
        let page = table_pa & !0xfff;
        let page_offset = table_pa - page;
        let map_bytes = (page_offset + table_bytes + 0xfff) & !0xfff;
        Some(MsixMapWindow {
            page,
            map_bytes,
            page_offset,
        })
    }
}

/// MSI-X message control word: enable MSI-X + function mask (`0xC000 << 16`).
pub const fn msix_ctrl_enable_masked(cap_word: u32) -> u32 {
    cap_word | (0xC000 << 16)
}

/// MSI-X message control word: enable MSI-X, clear function mask.
pub const fn msix_ctrl_enable_unmasked(cap_word: u32) -> u32 {
    (cap_word | (0x8000 << 16)) & !(0x4000 << 16)
}

/// PCI command register update: keep lower 16 bits and set INTx disable (bit 10).
pub const fn command_disable_intx(cmd_word: u32) -> u32 {
    (cmd_word & 0xffff) | (1 << 10)
}

/// PCI command register update: keep lower 16 bits and set memory-space + bus-master (bits 1..2).
pub const fn command_enable_mem_bm(cmd_word: u32) -> u32 {
    (cmd_word & 0xffff) | 0x0006
}

/// Byte offset of MSI-X table entry `first + index`.
pub const fn msix_entry_offset(first: u16, index: u64) -> u64 {
    (first as u64 + index) * 16
}

/// Outcome of configuring a VMD controller's MSI-X table and VMCONFIG remap bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VmdMsixSetup {
    Ready {
        size: u32,
        bir: u8,
        offset: u64,
        table: u64,
        vmconfig: u32,
    },
    OutsideBar {
        bir: u8,
        offset: u64,
    },
}

/// Configure VMD's MSI-X table (masked entries, function unmasked, INTx disabled, VMCONFIG remap on).
#[allow(clippy::too_many_arguments)]
pub fn setup_vmd_msix<F: FunctionConfig>(
    vmd: &F,
    cap: u8,
    vmconfig_reg: u8,
    msi_remap_bit: u32,
    probe_bar: impl FnOnce(u8) -> Option<(u64, u64)>,
    map_mmio: impl FnOnce(u64, u64) -> u64,
    mut mask_entry: impl FnMut(u64),
) -> VmdMsixSetup {
    let spec = parse_msix_table(vmd.read_u32(cap), vmd.read_u32(cap + 4));
    let Some(win) = probe_bar(spec.bir).and_then(|(pa, len)| spec.map_window(pa, len)) else {
        return VmdMsixSetup::OutsideBar {
            bir: spec.bir,
            offset: spec.offset,
        };
    };
    let table = map_mmio(win.page, win.map_bytes) + win.page_offset;
    vmd.write_u32(cap, msix_ctrl_enable_masked(vmd.read_u32(cap)));
    for i in 0..spec.size as u64 {
        mask_entry(table + i * 16 + 12);
    }
    vmd.write_u32(cap, msix_ctrl_enable_unmasked(vmd.read_u32(cap)));
    vmd.write_u32(0x04, command_disable_intx(vmd.read_u32(0x04)));
    let vmconfig = vmd.read_u32(vmconfig_reg) | msi_remap_bit;
    vmd.write_u32(vmconfig_reg, vmconfig);
    VmdMsixSetup::Ready {
        size: spec.size,
        bir: spec.bir,
        offset: spec.offset,
        table,
        vmconfig,
    }
}

/// One VMD domain's interrupt remap slot.
#[derive(Debug, Clone, Copy)]
pub struct RemapSlot<V> {
    pub ecam: u64,
    pub ecam_end: u64,
    pub table: u64,
    pub vectors: V,
}

/// Fixed-capacity table of VMD interrupt remap domains.
pub struct RemapTable<V: Copy, const N: usize> {
    slots: [Option<RemapSlot<V>>; N],
}

impl<V: Copy, const N: usize> RemapTable<V, N> {
    pub const fn new() -> Self {
        Self { slots: [None; N] }
    }

    pub fn find_mut(&mut self, ecam: u64) -> Option<&mut RemapSlot<V>> {
        self.slots
            .iter_mut()
            .flatten()
            .find(|r| (r.ecam..r.ecam_end).contains(&ecam))
    }

    pub fn insert(&mut self, ecam: u64, bytes: u64, table: u64, vectors: V) -> bool {
        match self.slots.iter_mut().find(|r| r.is_none()) {
            Some(free) => {
                *free = Some(RemapSlot {
                    ecam,
                    ecam_end: ecam + bytes,
                    table,
                    vectors,
                });
                true
            }
            None => false,
        }
    }
}

// ── PCIe power-state, ECAM page-cache, and saved-state table rules ───────────

/// Non-zero lookup key for a PCI `(bus, dev, func)` triple.
pub const fn bdf_key(bus: u8, dev: u8, func: u8) -> u32 {
    (1 << 16) | ((bus as u32) << 8) | ((dev as u32) << 3) | (func as u32)
}

/// Physical address of a function's 4 KiB ECAM page within an MCFG region, if `bus` is in range.
pub const fn mcfg_page_pa(
    phys_addr: u64,
    bus_start: u8,
    bus_end: u8,
    bus: u8,
    dev: u8,
    func: u8,
) -> Option<u64> {
    if bus < bus_start || bus > bus_end {
        return None;
    }
    Some(
        phys_addr
            + ((((bus - bus_start) as u64) << 20)
                | ((dev as u64) << 15)
                | ((func as u64) << 12)),
    )
}

/// Fixed-capacity map from PCI BDF to mapped ECAM page virtual address.
pub struct EcamPageCache<const N: usize> {
    entries: [(u32, u64); N],
    count: usize,
}

impl<const N: usize> EcamPageCache<N> {
    pub const fn new() -> Self {
        Self {
            entries: [(0, 0); N],
            count: 0,
        }
    }

    pub fn lookup(&self, bus: u8, dev: u8, func: u8) -> Option<u64> {
        let k = bdf_key(bus, dev, func);
        self.entries[..self.count]
            .iter()
            .find(|p| p.0 == k)
            .map(|p| p.1)
    }

    pub fn insert(&mut self, bus: u8, dev: u8, func: u8, va: u64) -> bool {
        if self.count >= N {
            return false;
        }
        self.entries[self.count] = (bdf_key(bus, dev, func), va);
        self.count += 1;
        true
    }

    /// Populate segment-0 ECAM pages from MCFG regions, mapping and verifying vendor IDs.
    pub fn populate(
        &mut self,
        devices: impl IntoIterator<Item = (u8, u8, u8, u16)>,
        regions: &[(u64, u8, u8)],
        mut map_page: impl FnMut(u64) -> u64,
        mut read_id: impl FnMut(u64) -> u32,
    ) -> usize {
        for (bus, dev, func, vendor_id) in devices {
            let Some(pa) = regions
                .iter()
                .find_map(|&(phys, s, e)| mcfg_page_pa(phys, s, e, bus, dev, func))
            else {
                continue;
            };
            if self.is_full() {
                break;
            }
            let va = map_page(pa);
            if read_id(va) & 0xFFFF != vendor_id as u32 {
                continue;
            }
            self.insert(bus, dev, func, va);
        }
        self.count
    }

    pub const fn is_full(&self) -> bool {
        self.count >= N
    }

    pub const fn len(&self) -> usize {
        self.count
    }

    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// Fixed-capacity cache of saved PCIe power state + MSI-X table snapshots across D3hot resets.
pub struct SavedPowerTable<K: Copy + Eq, S: Copy, const N: usize, const W: usize> {
    slots: [Option<(K, S, [u32; W])>; N],
}

impl<K: Copy + Eq, S: Copy, const N: usize, const W: usize> SavedPowerTable<K, S, N, W> {
    pub const fn new() -> Self {
        Self { slots: [None; N] }
    }

    /// Look up existing saved state for `key` and snapshot `kept * 4` MSI-X words when entering D3hot.
    pub fn prepare(
        &self,
        key: K,
        table: u64,
        kept: usize,
        entering_d3: bool,
        mut read_word: impl FnMut(u64) -> u32,
    ) -> (Option<usize>, Option<S>, [u32; W]) {
        let slot = self.slots.iter().position(|s| s.is_some_and(|s| s.0 == key));
        let saved = slot.and_then(|i| self.slots[i].map(|s| s.1));
        let mut msix = slot
            .and_then(|i| self.slots[i].map(|s| s.2))
            .unwrap_or([0; W]);
        if entering_d3 && table != 0 {
            for (i, w) in msix.iter_mut().enumerate().take(kept * 4) {
                *w = read_word(table + i as u64 * 4);
            }
        }
        (slot, saved, msix)
    }

    /// Restore MSI-X table words when `restored` is true and persist `saved` into `slot` or a free slot.
    #[allow(clippy::too_many_arguments)]
    pub fn finish(
        &mut self,
        key: K,
        slot: Option<usize>,
        restored: bool,
        table: u64,
        kept: usize,
        saved: Option<S>,
        msix: [u32; W],
        mut write_word: impl FnMut(u64, u32),
    ) {
        if restored && table != 0 {
            for (i, w) in msix.iter().enumerate().take(kept * 4) {
                write_word(table + i as u64 * 4, *w);
            }
        }
        if let Some(s) = saved {
            let at = slot.or_else(|| self.slots.iter().position(|s| s.is_none()));
            if let Some(at) = at {
                self.slots[at] = Some((key, s, msix));
            }
        }
    }
}

/// Decoded PCIe Link Capabilities and Link Status speed (generation) and lane width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinkSpeedWidth {
    pub cur_gen: u32,
    pub max_gen: u32,
    pub cur_width: u32,
    pub max_width: u32,
}

pub const fn decode_link_speed_width(lnkcap: u32, lnksta: u32) -> LinkSpeedWidth {
    LinkSpeedWidth {
        cur_gen: lnksta & 0xF,
        max_gen: lnkcap & 0xF,
        cur_width: (lnksta >> 4) & 0x3F,
        max_width: (lnkcap >> 4) & 0x3F,
    }
}

/// Number of MSI-X vectors to snapshot across a D3hot reset.
pub const fn msix_kept_vectors(is_msix: bool, vectors: u8, max_kept: usize) -> usize {
    if !is_msix {
        return 0;
    }
    let v = vectors as usize;
    if v < max_kept { v } else { max_kept }
}

/// True when transitioning from D0 into D3hot (when hardware registers/MSI-X are still readable).
pub const fn should_enter_d3hot(to: u64, d3hot: u8, current: Option<u8>, d0: u8) -> bool {
    if to != d3hot as u64 {
        return false;
    }
    match current {
        Some(s) => s == d0,
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::RefCell;

    struct FakeFn {
        regs: RefCell<[u32; 64]>,
        bar_masks: [u32; 6],
        cmd_writes: RefCell<usize>,
    }

    impl FakeFn {
        fn new() -> Self {
            Self {
                regs: RefCell::new([0; 64]),
                bar_masks: [0; 6],
                cmd_writes: RefCell::new(0),
            }
        }
        fn set(&self, offset: u8, val: u32) {
            self.regs.borrow_mut()[(offset / 4) as usize] = val;
        }
        fn write_cmd16(&self, value: u16) {
            *self.cmd_writes.borrow_mut() += 1;
            let cur = self.regs.borrow()[1];
            self.regs.borrow_mut()[1] = (cur & 0xFFFF_0000) | value as u32;
        }
    }

    impl FunctionConfig for FakeFn {
        fn read_u32(&self, offset: u8) -> u32 {
            self.regs.borrow()[(offset / 4) as usize]
        }
        fn write_u32(&self, offset: u8, value: u32) {
            let idx = (offset / 4) as usize;
            if (4..10).contains(&idx) && value == u32::MAX {
                self.regs.borrow_mut()[idx] = self.bar_masks[idx - 4];
            } else {
                self.regs.borrow_mut()[idx] = value;
            }
        }
    }

    struct FakeBus {
        funcs: RefCell<[(u8, u8, u8, [u32; 64], [u32; 6]); 4]>,
        count: usize,
    }

    impl FakeBus {
        fn new() -> Self {
            Self {
                funcs: RefCell::new([(0, 0, 0, [0; 64], [0; 6]); 4]),
                count: 0,
            }
        }
        fn add(&mut self, bus: u8, dev: u8, func: u8, regs: [u32; 64], masks: [u32; 6]) {
            self.funcs.borrow_mut()[self.count] = (bus, dev, func, regs, masks);
            self.count += 1;
        }
    }

    impl ConfigSpace for FakeBus {
        fn read_u32(&self, bus: u8, dev: u8, func: u8, offset: u8) -> u32 {
            let funcs = self.funcs.borrow();
            for f in &funcs[..self.count] {
                if (f.0, f.1, f.2) == (bus, dev, func) {
                    return f.3[(offset / 4) as usize];
                }
            }
            u32::MAX
        }
        fn write_u32(&self, bus: u8, dev: u8, func: u8, offset: u8, value: u32) {
            let mut funcs = self.funcs.borrow_mut();
            for f in &mut funcs[..self.count] {
                if (f.0, f.1, f.2) == (bus, dev, func) {
                    let idx = (offset / 4) as usize;
                    if (4..10).contains(&idx) && value == u32::MAX {
                        f.3[idx] = f.4[idx - 4];
                    } else {
                        f.3[idx] = value;
                    }
                    return;
                }
            }
        }
    }

    struct FakeCmdHost {
        pd: u32,
        lease: Option<PciLeaseInfo>,
        region: Option<RegionInfo>,
        held: bool,
        needs_dma: bool,
        grant_mismatch: bool,
        cfg_subsys: u32,
        nv_bars: [u32; 6],
        applied: RefCell<u32>,
    }

    impl CommandHost for FakeCmdHost {
        type Update = u16;
        fn pd_id(&self) -> u32 {
            self.pd
        }
        fn decode_slot(&self, raw: u64) -> Option<u32> {
            (raw < 1024).then_some(raw as u32)
        }
        fn pci_lease(&self, _slot: u32) -> Option<PciLeaseInfo> {
            self.lease
        }
        fn region_info(&self, _slot: u32) -> Option<RegionInfo> {
            self.region
        }
        fn lease_held(&self, _slot: u32) -> bool {
            self.held
        }
        fn authorize(
            &self,
            _slot: u32,
            set: u64,
            _clear: u64,
        ) -> Option<(u16, (u8, u8, u8, u16, u16), bool)> {
            let l = self.lease?;
            if !l.has_command {
                return None;
            }
            let dev_id = if self.grant_mismatch {
                l.device_id ^ 1
            } else {
                l.device_id
            };
            Some((set as u16, (l.bus, l.dev, l.func, l.vendor_id, dev_id), self.needs_dma))
        }
        fn virtio_page(&self, _slot: u32, page: u64) -> Option<[u64; 4]> {
            (page == 0).then_some([0x100, 0x200, 0x300, 0x400])
        }
        fn config_read(&self, _bus: u8, _dev: u8, _func: u8, offset: u8) -> u32 {
            match offset {
                0x2c => self.cfg_subsys,
                0x10..=0x24 => self.nv_bars[((offset - 0x10) / 4) as usize],
                _ => 0,
            }
        }
        fn lease_handover(&self, slot: u32, a: u64, _b: u64, _c: u64) -> [u64; 5] {
            [0, slot as u64, a, 0, 0]
        }
        fn boot_network(&self) -> Option<[u64; 4]> {
            Some([1, 2, 3, 4])
        }
        fn apply_command(&self, _slot: u32, update: u16, _set: u64, _clear: u64) -> [u64; 5] {
            *self.applied.borrow_mut() += 1;
            [0, 0, update as u64, 1, 0]
        }
    }

    fn sample_lease(pd: u32, slot: u32) -> PciLeaseInfo {
        PciLeaseInfo {
            bus: 1,
            dev: 2,
            func: 3,
            vendor_id: 0x8086,
            device_id: 0x100e,
            class: 0x0200_00,
            window: (0, 0),
            has_command: true,
            has_virtio: false,
            view: Some(ViewInfo {
                region_id: bar0_view_region_id(pd, slot).unwrap(),
                length: 0x4000,
                info_ok: true,
                rights_exact: true,
                has_dma_base: false,
                has_peer_pd: false,
            }),
            view_max: 0x10000,
            complete: true,
            dma_slot: 9,
            dma_region_id: 77,
            dma_bytes: 0x200000,
            is_nvidia_gpu: false,
        }
    }

    const TEST_ID_CFG: IdentityConfig = IdentityConfig {
        denied: 99,
        query_window: 1,
        query_subsystem: 2,
        query_nvidia_bars: 3,
        lease_state: 10,
        lease_claim: 11,
        lease_release: 12,
        intel_slot: 100,
        intel_max: 0x200000,
        amd_slot: 101,
        amd_max: 0x80000,
    };

    #[test]
    fn config_address_and_header_decode() {
        assert_eq!(config_address(0, 0, 0, 0), 0x8000_0000);
        assert_eq!(config_address(0x03, 0x1f, 0x07, 0x13), 0x8003_ff10);
        assert_eq!(id_word(0x8086, 0x9a60), 0x9a60_8086);
        assert_eq!(
            decode_header(0x9a60_8086, 0x0300_0001),
            PciHeaderFields {
                vendor_id: 0x8086,
                device_id: 0x9a60,
                class_id: 0x03,
                subclass_id: 0x00,
                prog_if: 0x00,
            }
        );
    }

    #[test]
    fn execute_command_verifies_identity_and_skips_noop_write() {
        let dev = FakeFn::new();
        dev.set(0x00, id_word(0x8086, 0x100e));
        dev.set(0x04, 0xABCD_0002);
        // Identity mismatch fails without writing.
        assert_eq!(
            execute_command(0x10de, 0x100e, |o| dev.read_u32(o), |v| dev.write_cmd16(v), |b| b | 4),
            None
        );
        assert_eq!(*dev.cmd_writes.borrow(), 0);
        // No-op transition skips hardware write.
        assert_eq!(
            execute_command(0x8086, 0x100e, |o| dev.read_u32(o), |v| dev.write_cmd16(v), |b| b),
            Some(CommandApplied { before: 2, after: 2, changed: false })
        );
        assert_eq!(*dev.cmd_writes.borrow(), 0);
        // Enabling bus master writes 16-bit command and preserves upper status word.
        assert_eq!(
            execute_command(0x8086, 0x100e, |o| dev.read_u32(o), |v| dev.write_cmd16(v), |b| b | 4),
            Some(CommandApplied { before: 2, after: 6, changed: true })
        );
        assert_eq!(*dev.cmd_writes.borrow(), 1);
        assert_eq!(dev.read_u32(0x04), 0xABCD_0006);
    }

    #[test]
    fn pack_body_chunk_handles_partial_and_past_end() {
        let body = *b"HTTP/1.1 200 OK!";
        assert_eq!(pack_body_chunk(&body, 11, 0).to_le_bytes(), *b"HTTP/1.1");
        assert_eq!(
            pack_body_chunk(&body, 11, 1).to_le_bytes(),
            [b' ', b'2', b'0', 0, 0, 0, 0, 0]
        );
        assert_eq!(pack_body_chunk(&body, 11, 2), u64::MAX);
    }

    #[test]
    fn probe_bar_words_32_and_64_restores_command_without_status() {
        let mut dev = FakeFn::new();
        dev.set(0x04, 0xFFFF_0007);
        dev.set(0x10, 0xFE00_0004);
        dev.set(0x14, 0x0000_0004);
        dev.bar_masks[0] = 0xFFFF_0004;
        dev.bar_masks[1] = 0xFFFF_FFFF;

        assert_eq!(
            probe_bar_words(&dev, 0),
            Some((0xFE00_0004, 0x0000_0004, 0xFFFF_0004, 0xFFFF_FFFF))
        );
        assert_eq!(dev.read_u32(0x10), 0xFE00_0004);
        assert_eq!(dev.read_u32(0x14), 0x0000_0004);
        assert_eq!(dev.read_u32(0x04), 0x0007);
        dev.set(0x18, 0x0000_C001);
        assert_eq!(probe_bar_words(&dev, 2), None);
        dev.set(0x24, 0x0000_0004);
        assert_eq!(probe_bar_words(&dev, 5), None);
        assert_eq!(probe_bar_words(&dev, 6), None);
    }

    #[test]
    fn read_bar_and_nvidia_bars_decode_io_32_and_64() {
        let dev = FakeFn::new();
        dev.set(0x10, 0xFE00_0000);
        dev.set(0x14, 0x0000_C001);
        dev.set(0x18, 0x8000_0004);
        dev.set(0x1C, 0x0000_0005);
        assert_eq!(read_bar_address(&dev, 0), 0xFE00_0000);
        assert_eq!(read_bar_address(&dev, 1), 0x0000_C000);
        assert_eq!(read_mem_bar_address(&dev, 1), 0);
        assert_eq!(read_bar_address(&dev, 2), 0x0000_0005_8000_0000);

        let nv = FakeFn::new();
        nv.set(0x10, 0xD000_0000);
        nv.set(0x14, 0x0000_000C);
        nv.set(0x18, 0x0000_0060);
        nv.set(0x1C, 0x0000_000C);
        nv.set(0x20, 0x0000_0064);
        assert_eq!(
            read_nvidia_bars(&nv),
            [0xD000_0000, 0x0000_0060_0000_0000, 0x0000_0064_0000_0000]
        );
    }

    #[test]
    fn assign_bar64_places_above_existing_bar_and_bridge_window() {
        let mut target = FakeFn::new();
        target.set(0x04, 0x0006);
        target.set(0x10, 0x0000_0004);
        target.bar_masks[0] = 0xFFFF_F004;
        target.bar_masks[1] = 0xFFFF_FFFF;

        let mut bus = FakeBus::new();
        let mut r1 = [0u32; 64];
        r1[0] = id_word(0x8086, 0x1111);
        r1[4] = 0x0000_0004;
        r1[5] = 0x0000_0004;
        bus.add(0, 1, 0, r1, [0xFF00_0004, 0xFFFF_FFFF, 0, 0, 0, 0]);

        let mut r2 = [0u32; 64];
        r2[0] = id_word(0x8086, 0x2222);
        r2[3] = 0x0001_0000;
        r2[9] = 0x0FF1_0001;
        r2[10] = 0x0000_0006;
        r2[11] = 0x0000_0006;
        bus.add(0, 2, 0, r2, [0; 6]);

        let present = [(0, 1, 0, r1[0]), (0, 2, 0, r2[0]), (0, 3, 0, id_word(0x8086, 0x3333))];
        assert_eq!(
            assign_bar64(&target, 0, 3, 0, 0, &present, &bus),
            Bar64Assign::Assigned {
                base: 0x6_1010_0000,
                length: 0x1000,
                top: 0x6_1000_0000,
            }
        );
        assert_eq!(target.read_u32(0x10), 0x1010_0004);
        assert_eq!(target.read_u32(0x14), 0x0000_0006);
        assert_eq!(target.read_u32(0x04), 0x0006);
    }

    #[test]
    fn assign_bar64_skips_when_no_reference_window_exists() {
        let mut target = FakeFn::new();
        target.set(0x04, 0x0002);
        target.set(0x10, 0x0000_0004);
        target.bar_masks[0] = 0xFFFF_F004;
        target.bar_masks[1] = 0xFFFF_FFFF;
        let bus = FakeBus::new();
        assert_eq!(
            assign_bar64(&target, 0, 3, 0, 0, &[], &bus),
            Bar64Assign::Skipped { length: 0x1000, top: 0 }
        );
        assert_eq!(target.read_u32(0x10), 0x0000_0004);
        assert_eq!(target.read_u32(0x04), 0x0002);
    }

    #[test]
    fn scan_present_and_page_exclusive() {
        let mut bus = FakeBus::new();
        let mut f0 = [0u32; 64];
        f0[0] = id_word(0x8086, 0x1000);
        f0[3] = 0x0080_0000;
        f0[4] = 0xFE00_0000;
        bus.add(0, 1, 0, f0, [0; 6]);
        let mut f1 = [0u32; 64];
        f1[0] = id_word(0x8086, 0x1001);
        f1[4] = 0xFE00_0800;
        bus.add(0, 1, 1, f1, [0; 6]);

        let mut found = [(0u8, 0u8, 0u8, 0u32); 4];
        let mut n = 0;
        scan_present(&bus, |b, d, f, id| {
            found[n] = (b, d, f, id);
            n += 1;
        });
        assert_eq!(n, 2);
        assert!(!is_page_exclusive(&bus, &found[..n], 0xFE00_0000, 0, 1, 0, 0));
        assert!(is_page_exclusive(&bus, &found[..n], 0xFE01_0000, 0, 1, 0, 0));
    }

    #[test]
    fn command_identity_window_subsystem_nvidia_and_display_fallback() {
        let mut host = FakeCmdHost {
            pd: 5,
            lease: Some(sample_lease(5, 12)),
            region: None,
            held: true,
            needs_dma: false,
            grant_mismatch: false,
            cfg_subsys: 0x1234_5678,
            nv_bars: [0xD000_0000, 0x0000_000C, 0x60, 0x0000_000C, 0x64, 0],
            applied: RefCell::new(0),
        };
        assert_eq!(
            handle_identity(&host, &TEST_ID_CFG, 12, 0, 0, 0, 0),
            IdentityResult::Resolved { slot: 12, vendor: 0x8086, product: 0x100e }
        );
        assert_eq!(
            handle_identity(&host, &TEST_ID_CFG, 12, 1, 0, 0, 0),
            IdentityResult::Reply([0, 0, 0x4000, 0, 0])
        );
        assert_eq!(
            handle_identity(&host, &TEST_ID_CFG, 12, 2, 0, 0, 0),
            IdentityResult::Reply([0, 0x5678, 0x1234, 0, 0])
        );
        // Non-NVIDIA device rejects QUERY_BARS.
        assert_eq!(
            handle_identity(&host, &TEST_ID_CFG, 12, 3, 0, 0, 0),
            IdentityResult::Reply([99, 0, 0, 0, 0])
        );
        // NVIDIA GPU succeeds QUERY_BARS.
        let l = host.lease.as_mut().unwrap();
        l.vendor_id = 0x10de;
        l.is_nvidia_gpu = true;
        assert_eq!(
            handle_identity(&host, &TEST_ID_CFG, 12, 3, 0, 0, 0),
            IdentityResult::Reply([0, 0xD000_0000, 0x60_0000_0000, 0x64_0000_0000, 0x0113])
        );
        // Command-less Intel display register lease resolves via display_registers fallback.
        let mut disp = sample_lease(5, 100);
        disp.has_command = false;
        disp.class = 0x0300_00;
        host.lease = Some(disp);
        assert_eq!(
            handle_identity(&host, &TEST_ID_CFG, 100, 0, 0, 0, 0),
            IdentityResult::Resolved { slot: 100, vendor: 0x8086, product: 0x100e }
        );
    }

    #[test]
    fn command_invoke_enforces_dma_and_reserved_args() {
        let mut host = FakeCmdHost {
            pd: 5,
            lease: Some(sample_lease(5, 12)),
            region: None,
            held: true,
            needs_dma: true,
            grant_mismatch: false,
            cfg_subsys: 0,
            nv_bars: [0; 6],
            applied: RefCell::new(0),
        };
        // Non-zero reserved arg rejected.
        assert_eq!(handle_invoke(&host, 99, 12, 4, 0, 1, 0), [99, 0, 0, 0, 0]);
        // Missing DMA region rejected when needs_dma is true.
        assert_eq!(handle_invoke(&host, 99, 12, 4, 0, 0, 0), [99, 0, 0, 0, 0]);
        // Valid DMA region succeeds.
        host.region = Some(RegionInfo {
            region_id: 77,
            length: 0x200000,
            has_peer_pd: false,
            dma_view_ok: true,
        });
        assert_eq!(handle_invoke(&host, 99, 12, 4, 0, 0, 0), [0, 0, 4, 1, 0]);
        assert_eq!(*host.applied.borrow(), 1);
    }

    #[test]
    fn command_network_config_allows_usb_net_fallback() {
        let host = FakeCmdHost {
            pd: 5,
            lease: None,
            region: Some(RegionInfo {
                region_id: 0x5555,
                length: 0x2000,
                has_peer_pd: false,
                dma_view_ok: false,
            }),
            held: false,
            needs_dma: false,
            grant_mismatch: false,
            cfg_subsys: 0,
            nv_bars: [0; 6],
            applied: RefCell::new(0),
        };
        let cfg = UsbNetConfig {
            denied: 99,
            slot: 88,
            region_id: 0x5555,
            bytes: 0x2000,
        };
        assert_eq!(handle_network_config(&host, &cfg, 88, 0, 0, 0, 0), Some([0, 1, 2, 3, 4]));
        assert_eq!(handle_network_config(&host, &cfg, 87, 0, 0, 0, 0), None);
    }

    #[test]
    fn vmd_ecam_address_and_bus_window_bounds() {
        assert_eq!(vmd_bus_window(0x0008_0000, 0), None);
        assert_eq!(vmd_bus_window(0x0200_0000, 224), Some((32, 0x0200_0000)));
        assert_eq!(vmd_bus_window(0x1000_0000, 224), Some((32, 0x0200_0000)));
        assert_eq!(
            ecam_address(0xFFFF_8000_0000, 32, 1, 2, 3, 0x17),
            Some(0xFFFF_8000_0000 + ((1 << 20) | (2 << 15) | (3 << 12) | 0x14))
        );
        assert_eq!(ecam_address(0xFFFF_8000_0000, 32, 32, 0, 0, 0), None);
        assert_eq!(ecam_address(0xFFFF_8000_0000, 32, 0, 32, 0, 0), None);
        assert_eq!(ecam_address(0xFFFF_8000_0000, 32, 0, 0, 8, 0), None);
        assert_eq!(ecam_address(0xFFFF_8000_0000, 32, 0, 0, 0, 4096), None);
    }

    #[test]
    fn vmd_setup_msix_and_remap_table() {
        let vmd = FakeFn::new();
        vmd.set(0x04, 0xFFFF_0006);
        vmd.set(0x50, 0x0003_0011); // 4 entries
        vmd.set(0x54, 0x2002); // BIR 2, offset 0x2000
        vmd.set(0x44, 0x0000_0001); // VMCONFIG

        let mut masked_addrs = [0u64; 4];
        let mut mcount = 0;
        let res = setup_vmd_msix(
            &vmd,
            0x50,
            0x44,
            0x02,
            |bir| (bir == 2).then_some((0xFE00_0000, 0x4000)),
            |page, _len| page + 0x1000_0000,
            |addr| {
                masked_addrs[mcount] = addr;
                mcount += 1;
            },
        );
        assert_eq!(
            res,
            VmdMsixSetup::Ready {
                size: 4,
                bir: 2,
                offset: 0x2000,
                table: 0x1_0E00_2000,
                vmconfig: 3,
            }
        );
        assert_eq!(mcount, 4);
        assert_eq!(masked_addrs[0], 0x1_0E00_200C);
        assert_eq!(vmd.read_u32(0x50), 0x8003_0011);
        assert_eq!(vmd.read_u32(0x04), 0x0406);
        assert_eq!(vmd.read_u32(0x44), 3);

        let mut table: RemapTable<u16, 2> = RemapTable::new();
        assert!(table.insert(0x1000_0000, 0x0100_0000, 0x1_0E00_2000, 4));
        assert!(table.find_mut(0x1000_1000).is_some());
        assert!(table.find_mut(0x2000_0000).is_none());
    }

    #[test]
    fn ecam_page_cache_and_mcfg_pa_math() {
        assert_eq!(mcfg_page_pa(0xE000_0000, 0, 63, 2, 3, 4), Some(0xE021_C000));
        assert_eq!(mcfg_page_pa(0xE000_0000, 4, 63, 3, 0, 0), None);
        let mut cache: EcamPageCache<2> = EcamPageCache::new();
        assert!(cache.insert(0, 1, 0, 0x1000));
        assert!(cache.insert(2, 3, 4, 0x2000));
        assert!(!cache.insert(5, 6, 7, 0x3000));
        assert_eq!(cache.lookup(0, 1, 0), Some(0x1000));
        assert_eq!(cache.lookup(5, 6, 7), None);
    }

    #[test]
    fn saved_power_table_snapshots_and_restores_msix() {
        let mut saved: SavedPowerTable<u32, u8, 2, 8> = SavedPowerTable::new();
        let (slot, state, msix) = saved.prepare(1, 0x5000, 2, true, |addr| (addr - 0x5000) as u32);
        assert_eq!(slot, None);
        assert_eq!(state, None);
        assert_eq!(msix, [0, 4, 8, 12, 16, 20, 24, 28]);

        let mut written = [0u32; 8];
        saved.finish(1, slot, true, 0x5000, 2, Some(42), msix, |addr, val| {
            written[((addr - 0x5000) / 4) as usize] = val;
        });
        assert_eq!(written, msix);

        // Subsequent lookup finds the persisted slot and state.
        let (slot2, state2, msix2) = saved.prepare(1, 0x5000, 2, false, |_| 999);
        assert_eq!(slot2, Some(0));
        assert_eq!(state2, Some(42));
        assert_eq!(msix2, msix);
    }

    #[test]
    fn pcie_link_decode_and_power_transition_rules() {
        assert_eq!(
            decode_link_speed_width(0x0000_0043, 0x0000_0022),
            LinkSpeedWidth { cur_gen: 2, max_gen: 3, cur_width: 2, max_width: 4 }
        );
        assert_eq!(msix_kept_vectors(false, 8, 16), 0);
        assert_eq!(msix_kept_vectors(true, 32, 16), 16);
        assert!(should_enter_d3hot(3, 3, Some(0), 0));
        assert!(!should_enter_d3hot(3, 3, Some(3), 0));
        assert!(!should_enter_d3hot(0, 3, Some(0), 0));
    }
}
