// SPDX-License-Identifier: GPL-3.0-only
//! Pure, hardware-free IOMMU rules (Intel VT-d and AMD-Vi):
//! - Capability / address-width / domain-ID selection
//! - Root, context, DTE, command-ring, event-ring, and fault-record index & bit math
//! - ACPI RSDP/RSDT/XSDT header decoding and PCI bridge bus decoding
//! - RMRR/reserved-range validation and boot page-table frame budgeting
//! - Syscall 90 argument & leaf-PTE validation, offer table, loan book, and device registry
//!
//! Nothing here touches MMIO registers, HHDM pointers, locks, or Ring-0 instructions.

use alloc::vec;
use alloc::vec::Vec;

/// Maximum number of faults logged to serial before rate-limiting suppresses further messages.
pub const FAULT_LOG_LIMIT: u32 = 64;
/// Maximum number of concurrent client offers.
pub const MAX_OFFERS: usize = 256;
/// Spin limit when waiting on hardware status bits or AMD-Vi ring progress.
pub const HW_WAIT_SPINS: u32 = 50_000_000;
/// Poll interval in timer ticks.
pub const POLL_TICK_STRIDE: u32 = 16;

/// x86-64 leaf PTE bits checked when lending a service's mapped page to a device.
pub const PTE_PRESENT_USER: u64 = 5;
pub const PTE_WRITABLE: u64 = 2;
pub const PTE_FRAME_MASK: u64 = 0x000f_ffff_ffff_f000;
pub const PTE_PKU_SHIFT: u32 = 59;
pub const PTE_PKU_MASK: u64 = 15;

/// AMD-Vi command/event ring head/tail mask (bits 18:4).
pub const AMD_RING_PTR_MASK: u64 = 0x7fff0;
/// Size of one AMD-Vi Device Table Entry in bytes.
pub const AMD_DTE_BYTES: u64 = 32;
/// Size of one AMD-Vi command or event ring entry in bytes.
pub const AMD_RING_ENTRY_BYTES: u64 = 16;
/// VT-d PMEN.EPM (Enable Protected Memory) bit.
pub const VTD_PMEN_EPM: u32 = 1 << 31;
/// VT-d fault record F (Fault) write-one-to-clear bit in the top dword.
pub const VTD_FAULT_CLEAR_F: u32 = 1 << 31;

/// VT-d MMIO register offsets and control bits used by the unit state machine.
pub const VTD_GCMD: usize = 0x18;
pub const VTD_GSTS: usize = 0x1c;
pub const VTD_RTADDR: usize = 0x20;
pub const VTD_CCMD: usize = 0x28;
pub const VTD_FSTS: usize = 0x34;
pub const VTD_FECTL: usize = 0x38;
pub const VTD_PMEN: usize = 0x64;
pub const VTD_TE: u32 = 1 << 31;
pub const VTD_SRTP: u32 = 1 << 30;
pub const VTD_WBF: u32 = 1 << 27;
pub const VTD_GSTS_PERSISTENT: u32 = 0x96ff_ffff;
pub const VTD_CCMD_ICC: u64 = 1 << 63;
pub const VTD_CCMD_GLOBAL: u64 = 1 << 61;
pub const VTD_IOTLB_IVT: u64 = 1 << 63;
pub const VTD_IOTLB_GLOBAL: u64 = 1 << 60;
pub const VTD_IOTLB_DRAIN: u64 = (1 << 49) | (1 << 48);
pub const VTD_FSTS_PFO: u32 = 1 << 0;
pub const VTD_FSTS_PPF: u32 = 1 << 1;
pub const VTD_FECTL_IM: u32 = 1 << 31;
pub const VTD_FAULT_F: u64 = 1 << 63;

/// AMD-Vi MMIO register offsets, ring sizes, and control bits.
pub const AMD_DEVICE_TABLE: usize = 0x00;
pub const AMD_COMMAND_BUFFER: usize = 0x08;
pub const AMD_EVENT_LOG: usize = 0x10;
pub const AMD_CONTROL: usize = 0x18;
pub const AMD_EXCLUSION_BASE: usize = 0x20;
pub const AMD_COMMAND_HEAD: usize = 0x2000;
pub const AMD_COMMAND_TAIL: usize = 0x2008;
pub const AMD_EVENT_HEAD: usize = 0x2010;
pub const AMD_EVENT_TAIL: usize = 0x2018;
pub const AMD_STATUS: usize = 0x2020;
pub const AMD_CONTROL_IOMMU: u64 = 1 << 0;
pub const AMD_CONTROL_EVENT_LOG: u64 = 1 << 2;
pub const AMD_CONTROL_TIMEOUT_1MS: u64 = 1 << 5;
pub const AMD_CONTROL_COHERENT: u64 = 1 << 10;
pub const AMD_CONTROL_COMMAND_BUFFER: u64 = 1 << 12;
pub const AMD_STATUS_EVENT_OVERFLOW: u64 = 1 << 0;
pub const AMD_STATUS_COMMAND_RUN: u64 = 1 << 4;
pub const AMD_FEATURE_INVALIDATE_ALL: u64 = 1 << 6;
pub const AMD_RING_BYTES: u64 = 4096;
pub const AMD_DEVICE_TABLE_BYTES: u64 = 65536 * 32;

/// Next VT-d GCMD value preserving persistent GSTS bits while toggling `bit`.
pub const fn vtd_gcmd(status: u32, bit: u32, on: bool) -> u32 {
    let keep = status & VTD_GSTS_PERSISTENT;
    if on { keep | bit } else { keep & !bit }
}

/// VT-d domain-selective IOTLB invalidation command word.
pub const fn vtd_iotlb_domain(did: u16) -> u64 {
    VTD_IOTLB_IVT | (2 << 60) | VTD_IOTLB_DRAIN | ((did as u64) << 32)
}

/// VT-d root entry low quadword pointing at `context_table`.
pub const fn vtd_root_entry(context_table: u64) -> u64 {
    (context_table & !0xfff) | 1
}

/// VT-d second-level context entry `(lo, hi)`.
pub const fn vtd_context_entry(page_table: u64, aw: u8, did: u16) -> (u64, u64) {
    ((page_table & !0xfff) | 1, (aw as u64 & 7) | ((did as u64) << 8))
}

/// AMD-Vi device table base register encoding.
pub const fn amd_device_table_reg(base: u64, bytes: u64) -> u64 {
    (base & !0xfff) | ((bytes / 4096 - 1) & 0x1ff)
}

/// AMD-Vi 256-entry command/event ring base register encoding.
pub const fn amd_ring_reg(base: u64) -> u64 {
    (base & !0xfff) | (8u64 << 56)
}

/// AMD-Vi 4-quadword Device Table Entry for `page_table` with `levels` and `domain`.
pub const fn amd_dte_words(page_table: u64, levels: u8, domain: u16) -> [u64; 4] {
    let w0 = (page_table & PTE_FRAME_MASK)
        | ((levels as u64 & 7) << 9)
        | (1 << 0)
        | (1 << 1)
        | (1 << 61)
        | (1 << 62);
    [w0, domain as u64, 0, 0]
}

/// AMD-Vi COMPLETION_WAIT command.
pub const fn amd_completion_wait_cmd(store: u64, data: u64) -> [u64; 2] {
    [(store & 0x000f_ffff_ffff_fff8) | 1 | (1u64 << 60), data]
}

/// AMD-Vi INVALIDATE_DEVTAB_ENTRY command.
pub const fn amd_invalidate_device_cmd(sid: u16) -> [u64; 2] {
    [sid as u64 | (2u64 << 60), 0]
}

/// AMD-Vi INVALIDATE_IOMMU_PAGES (domain-wide) command.
pub const fn amd_invalidate_domain_cmd(did: u16) -> [u64; 2] {
    [((did as u64) << 32) | (3u64 << 60), 0x7fff_ffff_ffff_f000 | 0b11]
}

/// AMD-Vi INVALIDATE_IOMMU_ALL command.
pub const fn amd_invalidate_all_cmd() -> [u64; 2] {
    [8u64 << 60, 0]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vendor {
    Intel,
    Amd,
}

impl Vendor {
    pub fn name(self) -> &'static str {
        match self {
            Vendor::Intel => "intel",
            Vendor::Amd => "amd",
        }
    }

    /// QEMU's AMD-Vi model blocks without logging (empty entries, read-only pages),
    /// while Intel VT-d logs every blocked fault.
    pub fn logs_every_fault(self) -> bool {
        self == Vendor::Intel
    }
}

/// Aggregated translation parameters across all usable IOMMU units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitParams {
    pub levels: u8,
    pub max_did: u32,
    pub coherent: bool,
}

/// Choose common VT-d page-table depth, domain-ID limit, and walk coherency across units.
/// Returns `None` if there are no units or no common 3-level/4-level SAGAW support.
pub fn select_vtd_params(sagaws: &[u8], domains: &[u32], coherents: &[bool]) -> Option<UnitParams> {
    if sagaws.is_empty() {
        return None;
    }
    let levels = if sagaws.iter().all(|s| s & 4 != 0) {
        4
    } else if sagaws.iter().all(|s| s & 2 != 0) {
        3
    } else {
        return None;
    };
    let max_did = domains.iter().copied().min().unwrap_or(16);
    let coherent = coherents.iter().all(|&c| c);
    Some(UnitParams { levels, max_did, coherent })
}

/// Choose AMD-Vi page-table depth from IVRS virtual address bits.
/// Host page tables: 4 levels (48-bit device addresses) unless the table says fewer bits.
pub fn select_amd_params(va_bits: u8, unit_count: usize) -> Option<UnitParams> {
    if unit_count == 0 {
        return None;
    }
    let levels = match va_bits {
        1..=47 => 3,
        _ => 4,
    };
    Some(UnitParams { levels, max_did: 65536, coherent: true })
}

/// Whether `next_did` is still below the hardware's supported domain-ID count.
pub fn domain_id_available(next_did: u16, max_did: u32) -> bool {
    (next_did as u32) < max_did
}

/// VT-d context-entry Address Width (AW) field: 2 for 48-bit (4-level), 1 for 39-bit (3-level).
pub fn vtd_address_width(levels: u8) -> u8 {
    if levels == 4 { 2 } else { 1 }
}

/// Quadword index of `bus` in a VT-d root table (each root entry is 16 bytes = 2 u64s).
pub fn vtd_root_index(bus: u8) -> usize {
    bus as usize * 2
}

/// Quadword index of `devfn` in a VT-d context table (each context entry is 16 bytes = 2 u64s).
pub fn vtd_context_index(devfn: u8) -> usize {
    devfn as usize * 2
}

/// VT-d GCMD value to trigger Write Buffer Flush while preserving persistent GSTS bits.
pub fn vtd_wbf_command(gsts: u32, persistent_mask: u32, wbf_bit: u32) -> u32 {
    (gsts & persistent_mask) | wbf_bit
}

/// Whether firmware left VT-d Protected Memory Enable (PMEN.EPM) active.
pub fn vtd_pmen_enabled(pmen: u32) -> bool {
    pmen & VTD_PMEN_EPM != 0
}

/// Whether VT-d FSTS reports a pending primary fault or overflow.
pub fn vtd_fault_pending(fsts: u32, ppf: u32, pfo: u32) -> bool {
    fsts & (ppf | pfo) != 0
}

/// First fault record index (FRI) from VT-d FSTS bits 15:8.
pub fn vtd_fault_first(fsts: u32) -> usize {
    ((fsts >> 8) & 0xff) as usize
}

/// Byte offset of the `n`-th fault record starting from `first` within a `records`-entry ring.
pub fn vtd_fault_record_offset(fault_offset: usize, first: usize, n: usize, records: usize) -> usize {
    fault_offset + ((first + n) % records) * 16
}

/// Byte offset of requester ID `sid` in an AMD-Vi device table.
pub fn amd_dte_offset(sid: u16) -> u64 {
    sid as u64 * AMD_DTE_BYTES
}

/// Number of DTE slots in an AMD-Vi device table of `table_bytes`.
pub fn amd_dte_count(table_bytes: u64) -> u64 {
    table_bytes / AMD_DTE_BYTES
}

/// Next byte offset in an AMD-Vi command or event ring.
pub fn amd_ring_next(at: u64, ring_bytes: u64) -> u64 {
    (at + AMD_RING_ENTRY_BYTES) % ring_bytes
}

/// Mask a raw AMD-Vi head/tail MMIO register down to the byte offset.
pub fn amd_ring_ptr(reg: u64) -> u64 {
    reg & AMD_RING_PTR_MASK
}

/// Highest requester ID to invalidate when scanning buses `0..=max_bus`.
pub fn amd_max_sid(max_bus: u8) -> u32 {
    ((max_bus as u32) << 8) | 0xff
}

/// AMD-Vi STATUS bits to write-1-to-clear before enabling the IOMMU.
pub fn amd_status_clear_mask(event_overflow: u64) -> u64 {
    event_overflow | 0b110
}

/// Decode ACPI RSDP (at least 36 bytes) into `(sdt_phys_addr, is_xsdt_64bit)`.
pub fn rsdp_sdt_address(rsdp: &[u8]) -> Option<(u64, bool)> {
    if rsdp.len() < 36 {
        return None;
    }
    let xsdt = u64::from_le_bytes(rsdp[24..32].try_into().ok()?);
    if rsdp[15] >= 2 && xsdt != 0 {
        Some((xsdt, true))
    } else {
        let rsdt = u32::from_le_bytes(rsdp[16..20].try_into().ok()?) as u64;
        Some((rsdt, false))
    }
}

/// Decode ACPI SDT table length from its 8-byte header.
pub fn sdt_length(header: &[u8]) -> Option<usize> {
    if header.len() < 8 {
        return None;
    }
    Some(u32::from_le_bytes(header[4..8].try_into().ok()?) as usize)
}

/// Decode one RSDT (4-byte) or XSDT (8-byte) entry physical address.
pub fn sdt_entry_address(chunk: &[u8], wide: bool) -> Option<u64> {
    if wide {
        Some(u64::from_le_bytes(chunk.try_into().ok()?))
    } else {
        Some(u32::from_le_bytes(chunk.try_into().ok()?) as u64)
    }
}

/// If an ACPI table's 8-byte header matches `signature`, return its total length.
pub fn table_matches_signature(header: &[u8], signature: &[u8; 4]) -> Option<usize> {
    if header.len() < 8 || &header[0..4] != signature {
        return None;
    }
    sdt_length(header)
}

/// Decode a PCI-to-PCI bridge's `(secondary, subordinate)` bus numbers from config dwords
/// `0x0c` (header type) and `0x18` (bus numbers). Returns `None` if not a Type-1 bridge.
pub fn decode_bridge_buses(header_dword: u32, bus_dword: u32) -> Option<(u8, u8)> {
    let header_type = (header_dword >> 16) & 0x7f;
    if header_type != 1 {
        return None;
    }
    Some(((bus_dword >> 8) as u8, (bus_dword >> 16) as u8))
}

/// Memory firmware keeps using for DMA by requester IDs `first_sid..=last_sid`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReservedRange {
    pub start: u64,
    pub end: u64,
    pub first_sid: u16,
    pub last_sid: u16,
    pub rights: u8,
}

impl ReservedRange {
    pub fn covers_sid(&self, sid: u16) -> bool {
        self.first_sid <= sid && sid <= self.last_sid
    }

    pub fn len(&self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    pub fn overlaps(&self, start: u64, end: u64) -> bool {
        start < self.end && self.start < end
    }
}

/// Upper bound on 4 KiB page-table frames needed to map `[start, start + len)`.
pub fn range_table_frames(start: u64, len: u64) -> u64 {
    if len == 0 {
        return 0;
    }
    let end = start.saturating_add(len);
    [21u32, 30, 39]
        .into_iter()
        .map(|s| end.div_ceil(1u64 << s).saturating_sub(start >> s))
        .sum()
}

/// Upper bound (rounded up to a power of two) on 4 KiB page-table frames needed at BOOT
/// for all units, leased services, DMA pools, lending windows, firmware RMRRs, and self-test.
pub fn estimate_boot_table_frames(
    unit_count: usize,
    leased: &[(u16, u32)],
    pools: &[(u32, u64, u64)],
    reserved: &[ReservedRange],
    present_sids: &[u16],
    window_bytes: u64,
) -> u64 {
    let mut service_pds: Vec<u32> = leased.iter().map(|l| l.1).collect();
    service_pds.sort();
    service_pds.dedup();
    let window_frames = range_table_frames(0, window_bytes) + 3;
    let mut need: u64 = 64 + unit_count as u64 + (leased.len() as u64) * 2;
    for &pd in &service_pds {
        let pool_frames: u64 = pools
            .iter()
            .filter(|p| p.0 == pd)
            .map(|&(_, b, l)| range_table_frames(b, l))
            .sum();
        let res_frames: u64 = reserved
            .iter()
            .filter(|r| leased.iter().any(|&(lb, lp)| lp == pd && r.covers_sid(lb)))
            .map(|r| range_table_frames(r.start, r.len()))
            .sum();
        need += 1 + window_frames + pool_frames + res_frames;
    }
    for r in reserved {
        let targets = if r.first_sid == r.last_sid {
            1
        } else {
            present_sids.iter().filter(|&&sid| r.covers_sid(sid)).count() as u64
        };
        need += targets * (2 + range_table_frames(r.start, r.len()));
    }
    need.next_power_of_two()
}

/// If `sid` is not present on the real PCI bus (e.g. a drive behind Intel VMD), fall back
/// to the first VMD endpoint's requester ID.
pub fn resolve_vmd_fallback(sid: u16, present_sids: &[u16], vmd_sids: &[u16]) -> Option<u16> {
    if present_sids.contains(&sid) {
        None
    } else {
        vmd_sids.first().copied()
    }
}

/// Whether `r` belongs to a device leased by `pd` and does not overlap any already-mapped range.
pub fn should_map_reserved_for_pd(
    r: &ReservedRange,
    pd: u32,
    leased: &[(u16, u32)],
    busy: &[(u64, u64)],
) -> bool {
    leased.iter().any(|&(lb, lp)| lp == pd && r.covers_sid(lb))
        && !busy.iter().any(|&(s, e)| r.overlaps(s, e))
}

/// Requester IDs targeted by a firmware-reserved range.
pub fn reserved_target_sids(r: &ReservedRange, present_sids: &[u16]) -> Vec<u16> {
    if r.first_sid == r.last_sid {
        vec![r.first_sid]
    } else {
        present_sids.iter().copied().filter(|&sid| r.covers_sid(sid)).collect()
    }
}

/// Pure bump allocator state for BOOT table frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameBump {
    pub base: u64,
    pub next: u64,
    pub count: u64,
}

impl FrameBump {
    pub fn new(base: u64, count: u64) -> Self {
        Self { base, next: 0, count }
    }

    pub fn alloc(&mut self, page_size: u64) -> Option<u64> {
        if self.next >= self.count {
            return None;
        }
        let pa = self.base + self.next * page_size;
        self.next += 1;
        Some(pa)
    }

    pub fn entry_pa(table: u64, index: usize) -> u64 {
        table + index as u64 * 8
    }
}

/// Attached requester-ID → (owner PD, IOMMU unit index) mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceEntry {
    pub sid: u16,
    pub pd: u32,
    pub unit: usize,
}

#[derive(Default, Debug)]
pub struct DeviceTable {
    entries: Vec<DeviceEntry>,
}

impl DeviceTable {
    pub fn new() -> Self {
        Self { entries: Vec::new() }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn find_by_sid(&self, sid: u16) -> Option<DeviceEntry> {
        self.entries.iter().copied().find(|d| d.sid == sid)
    }

    pub fn push(&mut self, entry: DeviceEntry) {
        self.entries.push(entry);
    }

    pub fn push_if_absent(&mut self, entry: DeviceEntry) {
        if self.find_by_sid(entry.sid).is_none() {
            self.entries.push(entry);
        }
    }

    /// Owner PD of `sid`, or `0` if unleased / firmware-reserved.
    pub fn owner_of(&self, sid: u16) -> u32 {
        self.find_by_sid(sid).map(|d| d.pd).unwrap_or(0)
    }

    /// Unit index for `(sid, pd)` if attached to that PD.
    pub fn unit_of(&self, sid: u16, pd: u32) -> Option<usize> {
        self.entries.iter().find(|d| d.sid == sid && d.pd == pd).map(|d| d.unit)
    }

    /// Whether `sid` is already attached to any non-zero (service) PD.
    pub fn is_service_attached(&self, sid: u16) -> bool {
        self.entries.iter().any(|d| d.sid == sid && d.pd != 0)
    }

    /// Whether any attached device uses `unit`.
    pub fn unit_has_devices(&self, unit: usize) -> bool {
        self.entries.iter().any(|d| d.unit == unit)
    }

    /// Whether every unit translating `pd`'s devices satisfies `unit_enabled`.
    pub fn domain_units_all_enabled(&self, pd: u32, unit_enabled: impl Fn(usize) -> bool) -> bool {
        self.entries.iter().filter(|d| d.pd == pd).all(|d| unit_enabled(d.unit))
    }
}

/// One client direct-read offer (`OP_OFFER`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Offer {
    pub pd: u32,
    pub va: u64,
    pub bytes: u64,
}

#[derive(Default, Debug)]
pub struct OfferTable {
    offers: Vec<Offer>,
}

impl OfferTable {
    pub fn new() -> Self {
        Self { offers: Vec::new() }
    }

    /// Replace any prior offer by `pd`. `bytes == 0` withdraws the offer.
    /// Returns `false` if arguments are invalid or the offer table is full.
    pub fn replace(
        &mut self,
        pd: u32,
        va: u64,
        bytes: u64,
        rest: u64,
        page: u64,
        window_bytes: u64,
    ) -> bool {
        self.offers.retain(|o| o.pd != pd);
        if va % page != 0
            || bytes % page != 0
            || bytes > window_bytes
            || rest != 0
            || self.offers.len() >= MAX_OFFERS
        {
            return false;
        }
        if bytes != 0 {
            self.offers.push(Offer { pd, va, bytes });
        }
        true
    }

    /// Consume a matching offer for `(client, va)` covering at least `bytes`.
    pub fn consume(&mut self, client: u32, va: u64, bytes: u64) -> bool {
        let Some(at) = self
            .offers
            .iter()
            .position(|o| o.pd == client && o.va == va && bytes <= o.bytes)
        else {
            return false;
        };
        self.offers.swap_remove(at);
        true
    }

    pub fn clear_pd(&mut self, pd: u32) {
        self.offers.retain(|o| o.pd != pd);
    }
}

/// Active DMA loan record.
/// `client != 0`: a program's heap pages, lent by `lender` (Files) for one read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoanRecord {
    pub address: u64,
    pub pages: u64,
    pub lender: u32,
    pub client: u32,
    pub frames: Vec<u64>,
}

#[derive(Default, Debug)]
pub struct LoanBook {
    loans: Vec<LoanRecord>,
}

impl LoanBook {
    pub fn new() -> Self {
        Self { loans: Vec::new() }
    }

    pub fn len(&self) -> usize {
        self.loans.len()
    }

    pub fn is_empty(&self) -> bool {
        self.loans.is_empty()
    }

    pub fn push(&mut self, loan: LoanRecord) {
        self.loans.push(loan);
    }

    pub fn take(&mut self, address: u64) -> Option<LoanRecord> {
        let at = self.loans.iter().position(|l| l.address == address)?;
        Some(self.loans.swap_remove(at))
    }

    pub fn has_lender_loan(&self, address: u64, lender: u32) -> bool {
        self.loans.iter().any(|l| l.address == address && l.lender == lender)
    }

    pub fn client_frame_lent(&self, pd: u32, frame: u64) -> bool {
        self.loans.iter().any(|l| l.client == pd && l.frames.contains(&frame))
    }

    pub fn next_lender_loan(&self, lender: u32) -> Option<u64> {
        if lender == 0 {
            return None;
        }
        self.loans.iter().find(|l| l.lender == lender).map(|l| l.address)
    }

    pub fn first_address(&self) -> Option<u64> {
        self.loans.first().map(|l| l.address)
    }

    /// Indices of loans owned by `client` (non-zero).
    pub fn client_loan_indices(&self, client: u32) -> Vec<usize> {
        if client == 0 {
            return Vec::new();
        }
        self.loans
            .iter()
            .enumerate()
            .filter_map(|(idx, l)| (l.client == client).then_some(idx))
            .collect()
    }

    pub fn get(&self, idx: usize) -> Option<&LoanRecord> {
        self.loans.get(idx)
    }

    /// Detach a client loan after its IOVA pages have been redirected to the sink frame.
    pub fn detach_client(&mut self, idx: usize) {
        if let Some(l) = self.loans.get_mut(idx) {
            l.client = 0;
            l.frames = Vec::new();
        }
    }
}

/// Validate `OP_LEND` arguments and return the page count on success.
pub fn validate_lend_args(
    offset: u64,
    length: u64,
    access: u64,
    page: u64,
    window_bytes: u64,
    dev_read: u64,
    dev_write: u64,
) -> Option<u64> {
    if access == 0 || access & !(dev_read | dev_write) != 0 {
        return None;
    }
    if offset % page != 0 || length % page != 0 || length == 0 || length > window_bytes {
        return None;
    }
    Some(length / page)
}

/// Validate a service's x86-64 leaf PTE for `OP_LEND`, returning the physical frame address.
pub fn validate_lend_pte(pte: u64, pku_key: u8, need_write: bool) -> Option<u64> {
    let writable = pte & PTE_WRITABLE != 0;
    let pku = ((pte >> PTE_PKU_SHIFT) & PTE_PKU_MASK) as u8;
    if pte & PTE_PRESENT_USER != PTE_PRESENT_USER || pku != pku_key || (need_write && !writable) {
        return None;
    }
    Some(pte & PTE_FRAME_MASK)
}

/// Translate `OP_LEND` device-access flags into IOMMU page-table rights bits.
pub fn lend_access_to_table_rights(
    access: u64,
    dev_read: u64,
    dev_write: u64,
    tbl_read: u8,
    tbl_write: u8,
) -> u8 {
    (if access & dev_read != 0 { tbl_read } else { 0 })
        | (if access & dev_write != 0 { tbl_write } else { 0 })
}

/// Validate `OP_LEND_CLIENT` arguments and return the page count on success.
pub fn validate_lend_client_args(
    client: u32,
    caller_pd: u32,
    va: u64,
    bytes: u64,
    page: u64,
    window_bytes: u64,
) -> Option<u64> {
    if va % page != 0 || bytes % page != 0 || bytes == 0 || bytes > window_bytes || client == caller_pd
    {
        return None;
    }
    Some(bytes / page)
}

/// Format a syscall-90 error reply.
pub fn reply_err(code: u64) -> [u64; 5] {
    [code, 0, 0, 0, 0]
}

/// Format the reply for `OP_RETURN` / `OP_RETURN_CLIENT`.
pub fn reply_end_loan(
    res: Option<Result<u64, u64>>,
    uncertain: u64,
    denied: u64,
) -> [u64; 5] {
    match res {
        Some(Ok(pages)) => [0, pages, 0, 0, 0],
        Some(Err(_)) => reply_err(uncertain),
        None => reply_err(denied),
    }
}

/// Format the reply for `OP_LEND_CLIENT`.
pub fn reply_lend_client(
    res: Result<u64, u64>,
    pages: u64,
    no_iommu: u64,
    exhausted: u64,
    denied: u64,
) -> [u64; 5] {
    match res {
        Ok(address) => [0, address, pages, 0, 0],
        Err(e) if e == no_iommu || e == exhausted => reply_err(e),
        Err(_) => reply_err(denied),
    }
}

/// Whether the periodic timer tick should poll IOMMU fault registers.
pub fn should_poll(tick: u32) -> bool {
    tick % POLL_TICK_STRIDE == 0
}

/// Whether another fault line may be logged before hitting `FAULT_LOG_LIMIT`.
pub fn should_log_fault(logged_before: u32) -> bool {
    logged_before < FAULT_LOG_LIMIT
}

/// Spin up to `max_spins` waiting for `(read() & mask != 0) == set`.
pub fn wait_for_bit(
    mask: u64,
    set: bool,
    max_spins: u32,
    mut read: impl FnMut() -> u64,
) -> bool {
    for _ in 0..max_spins {
        if (read() & mask != 0) == set {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

/// Advance an AMD-Vi command ring tail once space is available.
/// Returns `Some((slot_offset, next_tail))` when the ring has room, or `None` on timeout.
pub fn amd_ring_reserve(
    tail: u64,
    ring_bytes: u64,
    max_spins: u32,
    mut read_head: impl FnMut() -> u64,
) -> Option<(u64, u64)> {
    let next = amd_ring_next(tail, ring_bytes);
    let mut spins = 0u32;
    while amd_ring_ptr(read_head()) == next {
        spins += 1;
        if spins > max_spins {
            return None;
        }
        core::hint::spin_loop();
    }
    Some((tail, next))
}

/// Kind of requester ID attachment for a leased device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttachKind {
    Primary,
    Alias,
    VmdEndpoint,
}

impl AttachKind {
    pub fn log_suffix(self) -> &'static str {
        match self {
            AttachKind::Primary => "",
            AttachKind::Alias => " alias=1",
            AttachKind::VmdEndpoint => " vmd_endpoint=1",
        }
    }
}

/// A service DMA domain planned at BOOT.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedDomain {
    pub pd: u32,
    pub did: u16,
    pub pools: Vec<(u64, u64)>,
    pub reserved: Vec<(u64, u64, u8)>,
}

/// A requester-ID attachment planned for a service domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedAttach {
    pub sid: u16,
    pub pd: u32,
    pub did: u16,
    pub unit: usize,
    pub kind: AttachKind,
}

/// A firmware-reserved device domain planned for an unleased device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedFirmwareDomain {
    pub sid: u16,
    pub did: u16,
    pub unit: usize,
    pub ranges: Vec<(u64, u64, u8)>,
}

/// Diagnostic events produced during BOOT domain planning (preserving exact kernel logs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BootPlanEvent {
    NoUnit { sid: u16, pd: u32 },
    DomainSkipped { pd: u32 },
    SharedRequester { sid: u16, pd: u32, kept_pd: u32 },
    FirmwareDomainSkipped,
}

/// Complete, hardware-free BOOT plan for service domains, attachments, and firmware RMRR domains.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootPlan {
    pub domains: Vec<PlannedDomain>,
    pub attachments: Vec<PlannedAttach>,
    pub firmware_domains: Vec<PlannedFirmwareDomain>,
    pub events: Vec<BootPlanEvent>,
    pub next_did: u16,
}

/// Compute the full BOOT IOMMU assignment plan from leased devices, DMA pools, firmware
/// reserved ranges, and PCI topology — without touching hardware or page tables.
#[allow(clippy::too_many_arguments)]
pub fn plan_boot(
    leased: &[(u16, u32)],
    pools: &[(u32, u64, u64)],
    reserved: &[ReservedRange],
    present_sids: &[u16],
    vmd_sids: &[u16],
    max_did: u32,
    mut unit_for_sid: impl FnMut(u16) -> Option<usize>,
    mut alias_for_sid: impl FnMut(u16) -> Option<u16>,
) -> BootPlan {
    let mut domains: Vec<PlannedDomain> = Vec::new();
    let mut attachments: Vec<PlannedAttach> = Vec::new();
    let mut firmware_domains: Vec<PlannedFirmwareDomain> = Vec::new();
    let mut events: Vec<BootPlanEvent> = Vec::new();
    let mut attached_devices = DeviceTable::new();
    let mut next_did: u16 = 1;

    for &(sid, pd) in leased {
        let behind_vmd = resolve_vmd_fallback(sid, present_sids, vmd_sids);
        let Some(unit) = unit_for_sid(sid).or_else(|| behind_vmd.and_then(&mut unit_for_sid)) else {
            events.push(BootPlanEvent::NoUnit { sid, pd });
            continue;
        };
        if domains.iter().all(|x| x.pd != pd) {
            if !domain_id_available(next_did, max_did) {
                events.push(BootPlanEvent::DomainSkipped { pd });
                continue;
            }
            let did = next_did;
            next_did += 1;
            let mut dom_pools = Vec::new();
            let mut busy: Vec<(u64, u64)> = Vec::new();
            for &(_, base, length) in pools.iter().filter(|p| p.0 == pd) {
                dom_pools.push((base, length));
                busy.push((base, base + length));
            }
            let mut dom_reserved = Vec::new();
            for r in reserved {
                if !should_map_reserved_for_pd(r, pd, leased, &busy) {
                    continue;
                }
                dom_reserved.push((r.start, r.len(), r.rights));
                busy.push((r.start, r.end));
            }
            domains.push(PlannedDomain { pd, did, pools: dom_pools, reserved: dom_reserved });
        }
        let Some(did) = domains.iter().find(|x| x.pd == pd).map(|x| x.did) else {
            continue;
        };
        let sources = [
            (Some(sid), AttachKind::Primary),
            (alias_for_sid(sid), AttachKind::Alias),
            (behind_vmd, AttachKind::VmdEndpoint),
        ];
        for (source, kind) in sources {
            let Some(source) = source else { continue };
            if let Some(other) = attached_devices.find_by_sid(source) {
                if other.pd != pd {
                    events.push(BootPlanEvent::SharedRequester {
                        sid: source,
                        pd,
                        kept_pd: other.pd,
                    });
                }
                continue;
            }
            let dev_unit = unit_for_sid(source).unwrap_or(unit);
            attached_devices.push(DeviceEntry { sid: source, pd, unit: dev_unit });
            attachments.push(PlannedAttach { sid: source, pd, did, unit: dev_unit, kind });
        }
    }

    for r in reserved {
        for sid in reserved_target_sids(r, present_sids) {
            if leased.iter().any(|&(s, _)| s == sid) || attached_devices.is_service_attached(sid) {
                continue;
            }
            let Some(unit) = unit_for_sid(sid) else { continue };
            if let Some(fd) = firmware_domains.iter_mut().find(|f| f.sid == sid) {
                fd.ranges.push((r.start, r.len(), r.rights));
            } else {
                if !domain_id_available(next_did, max_did) {
                    events.push(BootPlanEvent::FirmwareDomainSkipped);
                    continue;
                }
                let did = next_did;
                next_did += 1;
                firmware_domains.push(PlannedFirmwareDomain {
                    sid,
                    did,
                    unit,
                    ranges: vec![(r.start, r.len(), r.rights)],
                });
            }
            attached_devices.push_if_absent(DeviceEntry { sid, pd: 0, unit });
        }
    }

    BootPlan { domains, attachments, firmware_domains, events, next_did }
}

/// Map `frames` sequentially into an IOMMU domain at `address + n * page`, rolling back
/// any partial mappings if a page map fails. Returns `Ok(())` when all frames are mapped.
pub fn map_frames_atomic<C, E>(
    ctx: &mut C,
    address: u64,
    frames: &[u64],
    page: u64,
    mut map_one: impl FnMut(&mut C, u64, u64) -> Result<(), E>,
    mut unmap_one: impl FnMut(&mut C, u64),
) -> Result<(), ()> {
    for (n, &frame) in frames.iter().enumerate() {
        if map_one(ctx, address + n as u64 * page, frame).is_err() {
            for undo in 0..n as u64 {
                unmap_one(ctx, address + undo * page);
            }
            return Err(());
        }
    }
    Ok(())
}

/// Action to take for `requester(pd, bdf, attached)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequesterAction {
    /// Device is not managed for `pd`; nothing to change.
    NotManaged,
    /// Caller asked to attach, but `pd` has no IOMMU domain.
    MissingDomain,
    /// Update hardware context/DTE on `unit` to `entry` (`None` = detach).
    Update { unit: usize, entry: Option<(u64, u16)> },
}

/// Pure decision rule for `requester(pd, bdf, attached)`.
pub fn plan_requester(
    devices: &DeviceTable,
    sid: u16,
    pd: u32,
    attached: bool,
    domain_entry: Option<(u64, u16)>,
) -> RequesterAction {
    let Some(unit) = devices.unit_of(sid, pd) else {
        return RequesterAction::NotManaged;
    };
    let entry = domain_entry.filter(|_| attached);
    if attached && entry.is_none() {
        return RequesterAction::MissingDomain;
    }
    RequesterAction::Update { unit, entry }
}

/// Hardware-free table-frame allocator & writer used when attaching VT-d context tables.
pub trait TableFrames {
    fn alloc_frame(&mut self) -> Option<u64>;
    fn write_entry(&mut self, table: u64, index: usize, value: u64);
}

/// Hardware-free MMIO, physical-memory, and fence interface for one IOMMU unit.
pub trait UnitIo {
    fn r32(&self, off: usize) -> u32;
    fn w32(&self, off: usize, v: u32);
    fn r64(&self, off: usize) -> u64;
    fn w64(&self, off: usize, v: u64);
    fn mem_r64(&self, pa: u64) -> u64;
    fn mem_w64(&self, pa: u64, v: u64);
    fn fence(&self);
}

/// Hardware-specific state of one IOMMU unit (pure data, no pointers).
#[derive(Clone, Debug)]
pub enum UnitHw {
    Vtd {
        cap: u64,
        ecap: u64,
        root: u64,
        contexts: [u64; 256],
    },
    /// `devices` is the device table every AMD unit shares; `blocked` an empty
    /// page table that every device nobody leased points at (domain 0), so its
    /// DMA faults and is logged. `commands` is the ring page, followed by the
    /// completion-wait semaphore page.
    Amd {
        features: u64,
        devices: u64,
        blocked: u64,
        commands: u64,
        tail: u64,
        events: u64,
    },
}

/// Pure VT-d / AMD-Vi unit protocol state machine, parameterized by `UnitIo`.
#[derive(Clone, Debug)]
pub struct UnitState {
    pub enabled: bool,
    pub hw: UnitHw,
}

impl UnitState {
    pub fn vtd(cap: u64, ecap: u64) -> Self {
        Self { enabled: false, hw: UnitHw::Vtd { cap, ecap, root: 0, contexts: [0; 256] } }
    }

    pub fn amd(features: u64) -> Self {
        Self {
            enabled: false,
            hw: UnitHw::Amd { features, devices: 0, blocked: 0, commands: 0, tail: 0, events: 0 },
        }
    }

    fn cap(&self) -> u64 {
        match self.hw {
            UnitHw::Vtd { cap, .. } => cap,
            UnitHw::Amd { .. } => 0,
        }
    }

    fn ecap(&self) -> u64 {
        match self.hw {
            UnitHw::Vtd { ecap, .. } => ecap,
            UnitHw::Amd { .. } => 0,
        }
    }

    fn wait<IO: UnitIo>(&self, io: &IO, off: usize, mask: u64, set: bool, wide: bool) -> bool {
        wait_for_bit(mask, set, HW_WAIT_SPINS, || {
            if wide { io.r64(off) } else { io.r32(off) as u64 }
        })
    }

    /// Issue a VT-d global command bit and wait for the hardware to show it.
    pub fn vtd_command<IO: UnitIo>(&self, io: &IO, bit: u32, on: bool) -> bool {
        let status = io.r32(VTD_GSTS);
        io.w32(VTD_GCMD, vtd_gcmd(status, bit, on));
        self.wait(io, VTD_GSTS, bit as u64, on, false)
    }

    fn vtd_flush_write_buffer<IO: UnitIo>(&self, io: &IO) {
        if self.cap() & (1 << 4) == 0 {
            return;
        }
        let status = io.r32(VTD_GSTS);
        io.w32(VTD_GCMD, vtd_wbf_command(status, VTD_GSTS_PERSISTENT, VTD_WBF));
        self.wait(io, VTD_GSTS, VTD_WBF as u64, false, false);
    }

    fn vtd_invalidate_context<IO: UnitIo>(&self, io: &IO) -> bool {
        self.vtd_flush_write_buffer(io);
        io.w64(VTD_CCMD, VTD_CCMD_ICC | VTD_CCMD_GLOBAL);
        self.wait(io, VTD_CCMD, VTD_CCMD_ICC, false, true)
    }

    fn vtd_invalidate_iotlb<IO: UnitIo>(&self, io: &IO, did: Option<u16>) -> bool {
        self.vtd_flush_write_buffer(io);
        let reg = ((((self.ecap() >> 8) & 0x3ff) * 16) as usize) + 8;
        let cmd = match did {
            Some(d) => vtd_iotlb_domain(d),
            None => VTD_IOTLB_IVT | VTD_IOTLB_GLOBAL | VTD_IOTLB_DRAIN,
        };
        io.w64(reg, cmd);
        self.wait(io, reg, VTD_IOTLB_IVT, false, true)
    }

    /// Queue one AMD-Vi command, waiting while the ring is full.
    pub fn amd_submit<IO: UnitIo>(&mut self, io: &IO, cmd: [u64; 2]) -> bool {
        let UnitHw::Amd { commands, tail, .. } = &mut self.hw else {
            return false;
        };
        let ring = *commands;
        let Some((at, next)) =
            amd_ring_reserve(*tail, AMD_RING_BYTES, HW_WAIT_SPINS, || io.r64(AMD_COMMAND_HEAD))
        else {
            return false;
        };
        io.mem_w64(ring + at, cmd[0]);
        io.mem_w64(ring + at + 8, cmd[1]);
        io.fence();
        *tail = next;
        io.w64(AMD_COMMAND_TAIL, next);
        true
    }

    /// Every AMD-Vi command queued so far has finished.
    pub fn amd_sync<IO: UnitIo>(&mut self, io: &IO) -> bool {
        let UnitHw::Amd { commands, .. } = self.hw else {
            return true;
        };
        let semaphore = commands + AMD_RING_BYTES;
        io.mem_w64(semaphore, 0);
        if !self.amd_submit(io, amd_completion_wait_cmd(semaphore, 1)) {
            return false;
        }
        wait_for_bit(1, true, HW_WAIT_SPINS, || io.mem_r64(semaphore))
    }

    /// Point requester ID `sid` at a domain's page table, or at nothing.
    pub fn attach<IO: UnitIo, F: TableFrames>(
        &mut self,
        io: &IO,
        frames: &mut F,
        sid: u16,
        entry: Option<(u64, u16)>,
        levels: u8,
    ) -> bool {
        match &mut self.hw {
            UnitHw::Vtd { root, contexts, .. } => {
                let bus = (sid >> 8) as usize;
                let devfn = (sid & 0xff) as u8;
                if contexts[bus] == 0 {
                    let Some(table) = frames.alloc_frame() else { return false };
                    contexts[bus] = table;
                    frames.write_entry(*root, vtd_root_index(bus as u8), vtd_root_entry(table));
                }
                let at = vtd_context_index(devfn);
                let aw = vtd_address_width(levels);
                let (lo, hi) = entry.map(|(t, did)| vtd_context_entry(t, aw, did)).unwrap_or((0, 0));
                // Clear present first, fill the high word, then publish the low word.
                let table = contexts[bus];
                frames.write_entry(table, at, 0);
                frames.write_entry(table, at + 1, hi);
                frames.write_entry(table, at, lo);
                !self.enabled || (self.vtd_invalidate_context(io) && self.vtd_invalidate_iotlb(io, None))
            }
            UnitHw::Amd { devices, blocked, .. } => {
                let (table, did) = entry.unwrap_or((*blocked, 0));
                let words = amd_dte_words(table, levels, did);
                let dte_pa = *devices + amd_dte_offset(sid);
                // The valid word last, so the IOMMU never sees half an entry.
                for w in (1..4).rev() {
                    io.mem_w64(dte_pa + (w as u64) * 8, words[w]);
                }
                io.mem_w64(dte_pa, words[0]);
                io.fence();
                !self.enabled
                    || (self.amd_submit(io, amd_invalidate_device_cmd(sid))
                        && self.amd_submit(io, amd_invalidate_domain_cmd(did))
                        && self.amd_sync(io))
            }
        }
    }

    /// Forget cached translations of one domain; false if the unit did not confirm.
    pub fn invalidate_domain<IO: UnitIo>(&mut self, io: &IO, did: u16) -> bool {
        match self.hw {
            UnitHw::Vtd { .. } => self.vtd_invalidate_iotlb(io, Some(did)),
            UnitHw::Amd { .. } => self.amd_submit(io, amd_invalidate_domain_cmd(did)) && self.amd_sync(io),
        }
    }

    /// Does a new mapping need a flush (the unit may cache "not present")?
    pub fn flush_after_map(&self) -> bool {
        match self.hw {
            UnitHw::Vtd { cap, .. } => cap & (1 << 7) != 0,
            UnitHw::Amd { .. } => true,
        }
    }

    /// Program the root of translation and turn translation on.
    /// Returns `(enabled, stale_fault_count)`.
    pub fn enable<IO: UnitIo>(&mut self, io: &IO, max_bus: u8, dids: u16) -> (bool, usize) {
        let mut stale = 0usize;
        match self.hw {
            UnitHw::Vtd { root, .. } => {
                io.w32(VTD_FECTL, VTD_FECTL_IM);
                io.w64(VTD_RTADDR, root);
                let ok = self.vtd_command(io, VTD_SRTP, true)
                    && self.vtd_invalidate_context(io)
                    && self.vtd_invalidate_iotlb(io, None);
                self.take_raw_faults(io, &mut |_, _| stale += 1);
                let ok = ok && self.vtd_command(io, VTD_TE, true);
                if ok && vtd_pmen_enabled(io.r32(VTD_PMEN)) {
                    // Firmware's boot-time DMA protection; our tables replace it.
                    io.w32(VTD_PMEN, 0);
                    self.wait(io, VTD_PMEN, 1, false, false);
                }
                self.enabled = ok;
            }
            UnitHw::Amd { features, devices, commands, events, .. } => {
                // Firmware may have left it on; base registers change only while it is off.
                io.w64(AMD_CONTROL, 0);
                io.w64(AMD_DEVICE_TABLE, amd_device_table_reg(devices, AMD_DEVICE_TABLE_BYTES));
                io.w64(AMD_COMMAND_BUFFER, amd_ring_reg(commands));
                io.w64(AMD_EVENT_LOG, amd_ring_reg(events));
                for r in [AMD_COMMAND_HEAD, AMD_COMMAND_TAIL, AMD_EVENT_HEAD, AMD_EVENT_TAIL] {
                    io.w64(r, 0);
                }
                if let UnitHw::Amd { tail, .. } = &mut self.hw {
                    *tail = 0;
                }
                io.w64(AMD_EXCLUSION_BASE, 0);
                io.w64(AMD_STATUS, amd_status_clear_mask(AMD_STATUS_EVENT_OVERFLOW));
                let control = AMD_CONTROL_COMMAND_BUFFER
                    | AMD_CONTROL_EVENT_LOG
                    | AMD_CONTROL_COHERENT
                    | AMD_CONTROL_TIMEOUT_1MS;
                io.w64(AMD_CONTROL, control);
                // Some implementations (QEMU) start the command ring only once translation is on.
                io.w64(AMD_CONTROL, control | AMD_CONTROL_IOMMU);
                let running = self.wait(io, AMD_STATUS, AMD_STATUS_COMMAND_RUN, true, true);
                self.enabled = true;
                // Nothing cached from firmware's tables may survive.
                let mut ok = running;
                if features & AMD_FEATURE_INVALIDATE_ALL != 0 {
                    ok &= self.amd_submit(io, amd_invalidate_all_cmd());
                } else {
                    for sid in 0..=amd_max_sid(max_bus) {
                        ok &= self.amd_submit(io, amd_invalidate_device_cmd(sid as u16));
                    }
                    for did in 0..dids {
                        ok &= self.amd_submit(io, amd_invalidate_domain_cmd(did));
                    }
                }
                ok = ok && self.amd_sync(io);
                self.take_raw_faults(io, &mut |lo, _| {
                    if (lo >> 60) != 0 {
                        stale += 1;
                    }
                });
                if !ok {
                    io.w64(AMD_CONTROL, 0);
                }
                self.enabled = ok;
            }
        }
        (self.enabled, stale)
    }

    /// Drain raw 128-bit fault/event records from hardware and clear them.
    pub fn take_raw_faults<IO: UnitIo>(&mut self, io: &IO, on_record: &mut dyn FnMut(u64, u64)) {
        match self.hw {
            UnitHw::Vtd { cap, .. } => {
                let status = io.r32(VTD_FSTS);
                if !vtd_fault_pending(status, VTD_FSTS_PPF, VTD_FSTS_PFO) {
                    return;
                }
                let records = ((cap >> 40) & 0xff) as usize + 1;
                let fault_offset = (((cap >> 24) & 0x3ff) * 16) as usize;
                let first = vtd_fault_first(status);
                for n in 0..records {
                    let at = vtd_fault_record_offset(fault_offset, first, n, records);
                    let high = io.r64(at + 8);
                    if high & VTD_FAULT_F == 0 {
                        continue;
                    }
                    let low = io.r64(at);
                    on_record(low, high);
                    // F is write-one-to-clear, in the record's top dword.
                    io.w32(at + 12, VTD_FAULT_CLEAR_F);
                }
                if status & VTD_FSTS_PFO != 0 {
                    io.w32(VTD_FSTS, VTD_FSTS_PFO);
                }
            }
            UnitHw::Amd { events, .. } => {
                let tail = amd_ring_ptr(io.r64(AMD_EVENT_TAIL));
                let mut head = amd_ring_ptr(io.r64(AMD_EVENT_HEAD));
                while head != tail {
                    let lo = io.mem_r64(events + head);
                    let hi = io.mem_r64(events + head + 8);
                    io.mem_w64(events + head, 0);
                    io.mem_w64(events + head + 8, 0);
                    on_record(lo, hi);
                    head = amd_ring_next(head, AMD_RING_BYTES);
                }
                io.w64(AMD_EVENT_HEAD, head);
                if io.r64(AMD_STATUS) & AMD_STATUS_EVENT_OVERFLOW != 0 {
                    // An overflowed log stops; clear and restart it.
                    let control = io.r64(AMD_CONTROL);
                    io.w64(AMD_CONTROL, control & !AMD_CONTROL_EVENT_LOG);
                    io.w64(AMD_STATUS, AMD_STATUS_EVENT_OVERFLOW);
                    io.w64(AMD_EVENT_HEAD, 0);
                    io.w64(AMD_EVENT_TAIL, 0);
                    io.w64(AMD_CONTROL, control);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vtd_and_amd_param_selection() {
        assert_eq!(select_vtd_params(&[], &[], &[]), None);
        assert_eq!(select_vtd_params(&[0x01], &[64], &[true]), None);
        assert_eq!(
            select_vtd_params(&[0x06, 0x04], &[256, 64], &[true, false]),
            Some(UnitParams { levels: 4, max_did: 64, coherent: false })
        );
        assert_eq!(
            select_vtd_params(&[0x06, 0x02], &[128, 256], &[true, true]),
            Some(UnitParams { levels: 3, max_did: 128, coherent: true })
        );
        assert_eq!(select_amd_params(48, 0), None);
        assert_eq!(
            select_amd_params(39, 1),
            Some(UnitParams { levels: 3, max_did: 65536, coherent: true })
        );
        assert_eq!(
            select_amd_params(48, 2),
            Some(UnitParams { levels: 4, max_did: 65536, coherent: true })
        );
        assert!(domain_id_available(1, 16));
        assert!(!domain_id_available(16, 16));
    }

    #[test]
    fn descriptor_and_ring_index_math() {
        assert_eq!(vtd_address_width(4), 2);
        assert_eq!(vtd_address_width(3), 1);
        assert_eq!(vtd_root_index(0x1f), 62);
        assert_eq!(vtd_context_index(0x0b), 22);
        assert_eq!(vtd_wbf_command(0xdead_beef, 0x00ff_0000, 1 << 27), 0x08ad_0000);
        assert!(vtd_pmen_enabled(1 << 31));
        assert!(!vtd_pmen_enabled(0x7fff_ffff));
        assert!(vtd_fault_pending(0b10, 0b10, 0b01));
        assert!(!vtd_fault_pending(0b100, 0b10, 0b01));
        assert_eq!(vtd_fault_first(0x0000_0500), 5);
        assert_eq!(vtd_fault_record_offset(0x200, 3, 2, 4), 0x200 + 16);
        assert_eq!(amd_dte_offset(0x0102), 0x0102 * 32);
        assert_eq!(amd_dte_count(2 * 1024 * 1024), 65536);
        assert_eq!(amd_ring_next(4080, 4096), 0);
        assert_eq!(amd_ring_next(16, 4096), 32);
        assert_eq!(amd_ring_ptr(0xffff_ffff), 0x7fff0);
        assert_eq!(amd_max_sid(0x03), 0x03ff);
        assert_eq!(amd_status_clear_mask(1 << 0), 0b111);
    }

    #[test]
    fn acpi_rsdp_sdt_and_pci_bridge_decode() {
        let mut rsdp = [0u8; 36];
        rsdp[15] = 0;
        rsdp[16..20].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        assert_eq!(rsdp_sdt_address(&rsdp), Some((0x1234_5678, false)));

        rsdp[15] = 2;
        rsdp[24..32].copy_from_slice(&0x1_0000_8000u64.to_le_bytes());
        assert_eq!(rsdp_sdt_address(&rsdp), Some((0x1_0000_8000, true)));
        assert_eq!(rsdp_sdt_address(&rsdp[..20]), None);

        let mut hdr = [0u8; 8];
        hdr[0..4].copy_from_slice(b"DMAR");
        hdr[4..8].copy_from_slice(&128u32.to_le_bytes());
        assert_eq!(table_matches_signature(&hdr, b"DMAR"), Some(128));
        assert_eq!(table_matches_signature(&hdr, b"IVRS"), None);
        assert_eq!(sdt_entry_address(&0x9abc_def0u32.to_le_bytes(), false), Some(0x9abc_def0));
        assert_eq!(sdt_entry_address(&0x1234_5678_9abc_def0u64.to_le_bytes(), true), Some(0x1234_5678_9abc_def0));

        assert_eq!(decode_bridge_buses(0x0001_0000, 0x0007_0400), Some((4, 7)));
        assert_eq!(decode_bridge_buses(0x0081_0000, 0x0007_0400), Some((4, 7)));
        assert_eq!(decode_bridge_buses(0x0000_0000, 0x0007_0400), None);
    }

    #[test]
    fn reserved_range_and_boot_frame_budget() {
        let r = ReservedRange { start: 0x10_0000, end: 0x30_0000, first_sid: 0x0100, last_sid: 0x0107, rights: 3 };
        assert!(r.covers_sid(0x0100));
        assert!(r.covers_sid(0x0107));
        assert!(!r.covers_sid(0x0108));
        assert_eq!(r.len(), 0x20_0000);
        assert!(r.overlaps(0x20_0000, 0x40_0000));
        assert!(!r.overlaps(0x30_0000, 0x40_0000));
        assert!(!r.overlaps(0x0, 0x10_0000));

        assert_eq!(range_table_frames(0, 0), 0);
        // 128 MiB at 0: 64 * 2MiB + 1 * 1GiB + 1 * 512GiB = 66
        assert_eq!(range_table_frames(0, 128 * 1024 * 1024), 66);

        let count = estimate_boot_table_frames(
            1,
            &[(0x0100, 2)],
            &[(2, 0x4000_0000, 2 * 1024 * 1024)],
            &[r],
            &[0x0100, 0x0103, 0x0200],
            128 * 1024 * 1024,
        );
        assert!(count.is_power_of_two());
        assert!(count >= 128);
    }

    #[test]
    fn vmd_fallback_and_reserved_mapping_rules() {
        assert_eq!(resolve_vmd_fallback(0x0100, &[0x0100], &[0x00e0]), None);
        assert_eq!(resolve_vmd_fallback(0x0200, &[0x0100], &[0x00e0]), Some(0x00e0));
        assert_eq!(resolve_vmd_fallback(0x0200, &[0x0100], &[]), None);

        let r = ReservedRange { start: 0x2000, end: 0x4000, first_sid: 0x0100, last_sid: 0x0100, rights: 3 };
        assert!(should_map_reserved_for_pd(&r, 7, &[(0x0100, 7)], &[(0x4000, 0x6000)]));
        assert!(!should_map_reserved_for_pd(&r, 7, &[(0x0100, 7)], &[(0x3000, 0x5000)]));
        assert!(!should_map_reserved_for_pd(&r, 8, &[(0x0100, 7)], &[]));

        let single = ReservedRange { start: 0, end: 4096, first_sid: 0x0020, last_sid: 0x0020, rights: 3 };
        assert_eq!(reserved_target_sids(&single, &[]), vec![0x0020]);
        let multi = ReservedRange { start: 0, end: 4096, first_sid: 0x0100, last_sid: 0x0105, rights: 3 };
        assert_eq!(reserved_target_sids(&multi, &[0x0099, 0x0100, 0x0104, 0x0106]), vec![0x0100, 0x0104]);
    }

    #[test]
    fn frame_bump_allocator() {
        let mut bump = FrameBump::new(0x10_0000, 2);
        assert_eq!(bump.alloc(4096), Some(0x10_0000));
        assert_eq!(bump.alloc(4096), Some(0x10_1000));
        assert_eq!(bump.alloc(4096), None);
        assert_eq!(FrameBump::entry_pa(0x10_0000, 3), 0x10_0018);
    }

    #[test]
    fn lend_args_and_pte_validation() {
        assert_eq!(validate_lend_args(0, 4096, 1, 4096, 1 << 27, 1, 2), Some(1));
        assert_eq!(validate_lend_args(0, 4096, 0, 4096, 1 << 27, 1, 2), None);
        assert_eq!(validate_lend_args(0, 4096, 4, 4096, 1 << 27, 1, 2), None);
        assert_eq!(validate_lend_args(1, 4096, 1, 4096, 1 << 27, 1, 2), None);
        assert_eq!(validate_lend_args(0, 0, 1, 4096, 1 << 27, 1, 2), None);
        assert_eq!(validate_lend_args(0, (1 << 27) + 4096, 1, 4096, 1 << 27, 1, 2), None);

        let pte_ro = 0x0000_0001_2345_6000u64 | (3u64 << 59) | PTE_PRESENT_USER;
        let pte_rw = pte_ro | PTE_WRITABLE;
        assert_eq!(validate_lend_pte(pte_ro, 3, false), Some(0x0000_0001_2345_6000));
        assert_eq!(validate_lend_pte(pte_ro, 3, true), None);
        assert_eq!(validate_lend_pte(pte_rw, 3, true), Some(0x0000_0001_2345_6000));
        assert_eq!(validate_lend_pte(pte_rw, 4, false), None);
        assert_eq!(validate_lend_pte(pte_rw & !PTE_PRESENT_USER, 3, false), None);

        assert_eq!(lend_access_to_table_rights(1, 1, 2, 0x1, 0x2), 0x1);
        assert_eq!(lend_access_to_table_rights(3, 1, 2, 0x1, 0x2), 0x3);
    }

    #[test]
    fn offer_table_lifecycle() {
        let mut offers = OfferTable::new();
        assert!(offers.replace(10, 0x4000, 0x2000, 0, 4096, 1 << 27));
        assert!(!offers.consume(10, 0x4000, 0x3000));
        assert!(offers.consume(10, 0x4000, 0x2000));
        // One-shot: second consume fails.
        assert!(!offers.consume(10, 0x4000, 0x1000));

        // 0 bytes withdraws an existing offer.
        assert!(offers.replace(10, 0x4000, 0x2000, 0, 4096, 1 << 27));
        assert!(offers.replace(10, 0x4000, 0, 0, 4096, 1 << 27));
        assert!(!offers.consume(10, 0x4000, 0x1000));

        // Non-zero rest or unaligned fails and clears prior offer.
        assert!(offers.replace(10, 0x4000, 0x1000, 0, 4096, 1 << 27));
        assert!(!offers.replace(10, 0x4001, 0x1000, 0, 4096, 1 << 27));
        assert!(!offers.consume(10, 0x4000, 0x1000));
    }

    #[test]
    fn loan_book_and_client_detach() {
        let mut book = LoanBook::new();
        book.push(LoanRecord {
            address: 0x4000_0000,
            pages: 2,
            lender: 5,
            client: 9,
            frames: vec![0x1000, 0x2000],
        });
        assert!(book.has_lender_loan(0x4000_0000, 5));
        assert!(!book.has_lender_loan(0x4000_0000, 6));
        assert!(book.client_frame_lent(9, 0x2000));
        assert!(!book.client_frame_lent(9, 0x3000));
        assert_eq!(book.next_lender_loan(5), Some(0x4000_0000));
        assert_eq!(book.next_lender_loan(0), None);

        let idxs = book.client_loan_indices(9);
        assert_eq!(idxs, vec![0]);
        book.detach_client(0);
        assert!(!book.client_frame_lent(9, 0x2000));
        assert_eq!(book.first_address(), Some(0x4000_0000));
        assert!(book.take(0x4000_0000).is_some());
        assert!(book.is_empty());
    }

    #[test]
    fn device_table_and_reply_helpers() {
        let mut devs = DeviceTable::new();
        devs.push(DeviceEntry { sid: 0x0100, pd: 3, unit: 0 });
        devs.push(DeviceEntry { sid: 0x0200, pd: 3, unit: 1 });
        devs.push_if_absent(DeviceEntry { sid: 0x0100, pd: 9, unit: 0 });
        assert_eq!(devs.len(), 2);
        assert_eq!(devs.owner_of(0x0100), 3);
        assert_eq!(devs.owner_of(0x0999), 0);
        assert_eq!(devs.unit_of(0x0200, 3), Some(1));
        assert_eq!(devs.unit_of(0x0200, 4), None);
        assert!(devs.is_service_attached(0x0100));
        assert!(devs.unit_has_devices(1));
        assert!(!devs.unit_has_devices(2));
        assert!(devs.domain_units_all_enabled(3, |u| u <= 1));
        assert!(!devs.domain_units_all_enabled(3, |u| u == 0));

        assert_eq!(reply_end_loan(Some(Ok(4)), 99, 1), [0, 4, 0, 0, 0]);
        assert_eq!(reply_end_loan(Some(Err(4)), 99, 1), [99, 0, 0, 0, 0]);
        assert_eq!(reply_end_loan(None, 99, 1), [1, 0, 0, 0, 0]);
        assert_eq!(reply_lend_client(Ok(0x5000), 2, 10, 11, 1), [0, 0x5000, 2, 0, 0]);
        assert_eq!(reply_lend_client(Err(11), 2, 10, 11, 1), [11, 0, 0, 0, 0]);
        assert_eq!(reply_lend_client(Err(77), 2, 10, 11, 1), [1, 0, 0, 0, 0]);
        assert!(should_poll(0));
        assert!(!should_poll(1));
        assert!(should_poll(16));
        assert!(should_log_fault(FAULT_LOG_LIMIT - 1));
        assert!(!should_log_fault(FAULT_LOG_LIMIT));
    }

    #[test]
    fn wait_and_amd_ring_reserve_behavior() {
        let mut ticks = 0u64;
        assert!(wait_for_bit(0x8, true, 10, || {
            ticks += 1;
            if ticks >= 3 { 0x8 } else { 0 }
        }));
        assert_eq!(ticks, 3);
        assert!(!wait_for_bit(0x8, true, 4, || 0));

        let mut polls = 0u64;
        let res = amd_ring_reserve(0x0ff0, 0x1000, 10, || {
            polls += 1;
            if polls < 3 { 0 } else { 0x10 }
        });
        assert_eq!(res, Some((0x0ff0, 0)));
        assert_eq!(amd_ring_reserve(0x0ff0, 0x1000, 2, || 0), None);
    }

    #[test]
    fn boot_planner_assigns_domains_aliases_vmd_and_firmware_rmrr() {
        let leased = [(0x0100, 10), (0x0200, 20), (0x0300, 30)];
        let pools = [(10, 0x1000_0000, 0x20_0000), (20, 0x2000_0000, 0x10_0000)];
        let reserved = [
            // RMRR for leased device 0x0100 (non-overlapping)
            ReservedRange { start: 0x0500_0000, end: 0x0501_0000, first_sid: 0x0100, last_sid: 0x0100, rights: 3 },
            // RMRR overlapping PD 10's pool -> skipped
            ReservedRange { start: 0x1000_0000, end: 0x1000_4000, first_sid: 0x0100, last_sid: 0x0100, rights: 3 },
            // Unleased firmware device 0x0400
            ReservedRange { start: 0x0600_0000, end: 0x0600_2000, first_sid: 0x0400, last_sid: 0x0400, rights: 1 },
        ];
        // 0x0200 is not in present_sids -> falls back to VMD endpoint 0x00e0
        // 0x0300 has no unit -> BootPlanEvent::NoUnit
        let present = [0x0100, 0x00e0, 0x0300, 0x0400];
        let vmd = [0x00e0];
        let plan = plan_boot(
            &leased,
            &pools,
            &reserved,
            &present,
            &vmd,
            16,
            |sid| match sid {
                0x0100 | 0x0101 | 0x0400 => Some(0),
                0x00e0 => Some(1),
                _ => None,
            },
            |sid| if sid == 0x0100 { Some(0x0101) } else { None },
        );

        assert_eq!(plan.domains.len(), 2);
        assert_eq!(plan.domains[0].pd, 10);
        assert_eq!(plan.domains[0].did, 1);
        assert_eq!(plan.domains[0].pools, vec![(0x1000_0000, 0x20_0000)]);
        assert_eq!(plan.domains[0].reserved, vec![(0x0500_0000, 0x1_0000, 3)]);
        assert_eq!(plan.domains[1].pd, 20);
        assert_eq!(plan.domains[1].did, 2);

        // Primary + alias for 0x0100, primary + VMD endpoint for 0x0200
        assert_eq!(plan.attachments.len(), 4);
        assert_eq!(plan.attachments[1].kind, AttachKind::Alias);
        assert_eq!(plan.attachments[1].sid, 0x0101);
        assert_eq!(plan.attachments[3].kind, AttachKind::VmdEndpoint);
        assert_eq!(plan.attachments[3].sid, 0x00e0);

        assert_eq!(plan.firmware_domains.len(), 1);
        assert_eq!(plan.firmware_domains[0].sid, 0x0400);
        assert_eq!(plan.firmware_domains[0].did, 3);
        assert_eq!(plan.next_did, 4);
        assert!(plan.events.contains(&BootPlanEvent::NoUnit { sid: 0x0300, pd: 30 }));
    }

    #[test]
    fn atomic_frame_mapping_rolls_back_on_error() {
        let mut state: (Vec<(u64, u64)>, Vec<u64>) = (Vec::new(), Vec::new());
        let res = map_frames_atomic(
            &mut state,
            0x4000_0000,
            &[0x1000, 0x2000, 0x3000],
            4096,
            |s, iova, frame| {
                if frame == 0x3000 {
                    Err(())
                } else {
                    s.0.push((iova, frame));
                    Ok(())
                }
            },
            |s, iova| s.1.push(iova),
        );
        assert!(res.is_err());
        assert_eq!(state.0, vec![(0x4000_0000, 0x1000), (0x4000_1000, 0x2000)]);
        assert_eq!(state.1, vec![0x4000_0000, 0x4000_1000]);
    }

    #[test]
    fn requester_plan_decisions() {
        let mut devs = DeviceTable::new();
        devs.push(DeviceEntry { sid: 0x0100, pd: 5, unit: 2 });
        assert_eq!(plan_requester(&devs, 0x0999, 5, true, Some((0x1000, 1))), RequesterAction::NotManaged);
        assert_eq!(plan_requester(&devs, 0x0100, 5, true, None), RequesterAction::MissingDomain);
        assert_eq!(
            plan_requester(&devs, 0x0100, 5, true, Some((0x1000, 1))),
            RequesterAction::Update { unit: 2, entry: Some((0x1000, 1)) }
        );
        assert_eq!(
            plan_requester(&devs, 0x0100, 5, false, Some((0x1000, 1))),
            RequesterAction::Update { unit: 2, entry: None }
        );
    }

    #[test]
    fn unit_state_vtd_attach_and_fault_drain_with_mock_mmio() {
        use core::cell::RefCell;

        struct MockIo {
            r32_map: RefCell<Vec<(usize, u32)>>,
            r64_map: RefCell<Vec<(usize, u64)>>,
            w32_log: RefCell<Vec<(usize, u32)>>,
            w64_log: RefCell<Vec<(usize, u64)>>,
        }
        impl MockIo {
            fn new() -> Self {
                Self {
                    r32_map: RefCell::new(Vec::new()),
                    r64_map: RefCell::new(Vec::new()),
                    w32_log: RefCell::new(Vec::new()),
                    w64_log: RefCell::new(Vec::new()),
                }
            }
            fn set32(&self, off: usize, v: u32) {
                self.r32_map.borrow_mut().push((off, v));
            }
            fn set64(&self, off: usize, v: u64) {
                self.r64_map.borrow_mut().push((off, v));
            }
        }
        impl UnitIo for MockIo {
            fn r32(&self, off: usize) -> u32 {
                self.r32_map.borrow().iter().rev().find(|&&(o, _)| o == off).map(|&(_, v)| v).unwrap_or(0)
            }
            fn w32(&self, off: usize, v: u32) {
                self.w32_log.borrow_mut().push((off, v));
                if off == VTD_GCMD {
                    self.set32(VTD_GSTS, v);
                }
            }
            fn r64(&self, off: usize) -> u64 {
                self.r64_map.borrow().iter().rev().find(|&&(o, _)| o == off).map(|&(_, v)| v).unwrap_or(0)
            }
            fn w64(&self, off: usize, v: u64) {
                self.w64_log.borrow_mut().push((off, v));
                // Clear ICC / IVT immediately so wait loops succeed.
                if off == VTD_CCMD {
                    self.set64(VTD_CCMD, v & !VTD_CCMD_ICC);
                } else {
                    self.set64(off, v & !VTD_IOTLB_IVT);
                }
            }
            fn mem_r64(&self, _pa: u64) -> u64 { 1 }
            fn mem_w64(&self, _pa: u64, _v: u64) {}
            fn fence(&self) {}
        }

        // fault_offset = 0x200 (0x20 * 16), fault_records = 2 ((1) + 1), caching_mode = 1
        let cap = (1u64 << 7) | (0x20u64 << 24) | (1u64 << 40);
        let ecap = 0x10u64 << 8; // iotlb_offset = 0x100
        let mut unit = UnitState::vtd(cap, ecap);
        if let UnitHw::Vtd { root, .. } = &mut unit.hw {
            *root = 0x10_0000;
        }
        assert!(unit.flush_after_map());

        struct MockFrames {
            next: u64,
            writes: Vec<(u64, usize, u64)>,
        }
        impl TableFrames for MockFrames {
            fn alloc_frame(&mut self) -> Option<u64> {
                let f = self.next;
                self.next += 4096;
                Some(f)
            }
            fn write_entry(&mut self, table: u64, index: usize, value: u64) {
                self.writes.push((table, index, value));
            }
        }

        let io = MockIo::new();
        let mut frames = MockFrames { next: 0x20_0000, writes: Vec::new() };
        assert!(unit.attach(
            &io,
            &mut frames,
            0x0108, // bus 1, devfn 8
            Some((0x30_0000, 7)),
            4,
        ));
        // Root entry + 3 ordered context writes (clear lo, write hi, write lo)
        assert_eq!(frames.writes.len(), 4);
        assert_eq!(frames.writes[0], (0x10_0000, 2, vtd_root_entry(0x20_0000)));
        assert_eq!(frames.writes[1], (0x20_0000, 16, 0));
        assert_eq!(frames.writes[2], (0x20_0000, 17, vtd_context_entry(0x30_0000, 2, 7).1));
        assert_eq!(frames.writes[3], (0x20_0000, 16, vtd_context_entry(0x30_0000, 2, 7).0));

        // Simulate one pending VT-d fault at slot 0 (0x200)
        io.set32(VTD_FSTS, VTD_FSTS_PPF);
        io.set64(0x200, 0xdead_b000);
        io.set64(0x208, VTD_FAULT_F | 0x0108);
        let mut drained = Vec::new();
        unit.take_raw_faults(&io, &mut |lo, hi| drained.push((lo, hi)));
        assert_eq!(drained, vec![(0xdead_b000, VTD_FAULT_F | 0x0108)]);
        assert!(io.w32_log.borrow().contains(&(0x20c, VTD_FAULT_CLEAR_F)));
    }
}
