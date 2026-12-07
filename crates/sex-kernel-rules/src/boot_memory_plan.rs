// SPDX-License-Identifier: GPL-3.0-only
//! Pure, hardware-free boot memory region descriptors, shared-region pairing tables,
//! alignment/overlap validators, device BAR/GGTT/arena layout planners, and authority
//! selftest verifiers extracted from `kernel/src/boot_memory.rs`.

use crate::paging_state::{DemandRegionGrant, FramePoolGrant, PagerMappingGrant, CLIENTS, PAGE, PAGES};

pub const PAGE_SIZE: u64 = 4096;
pub const LEAF_FRAME_MASK: u64 = 0x000f_ffff_ffff_f000;
pub const DENIED_REPLY: [u64; 5] = [u64::MAX, 0, 0, 0, 0];
pub const QUERY_VIEW_SYSCALL: u64 = 54;
pub const QUERY_INFO_SYSCALL: u64 = 55;

/// Region grant right bits (matching `sex_pdx::memory_region`).
pub const QUERY_VIEW: u8 = 1;
pub const READ: u8 = 2;
pub const WRITE: u8 = 4;
pub const DMA_ADDRESS: u8 = 8;
pub const RW: u8 = QUERY_VIEW | READ | WRITE;
pub const RO: u8 = QUERY_VIEW | READ;
pub const DMA_RW: u8 = RW | DMA_ADDRESS;

/// Pure description of a region capability grant passed to the Ring-0 mechanism.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegionGrantSpec {
    pub region_id: u32,
    pub virtual_base: u64,
    pub length: u64,
    pub rights: u8,
    pub dma_base: Option<u64>,
    pub peer_pd: Option<u32>,
}

/// Minimal Ring-0 mechanism interface used by pure boot memory planners and verifiers.
pub trait BootMemOps {
    fn has_pd(&self, pd_id: u32) -> bool;
    fn pkey(&self, pd_id: u32) -> Option<u8>;
    fn has_cap(&self, pd_id: u32, slot: u64) -> bool;
    fn try_backing(&mut self, length: u64) -> Option<u64>;
    fn backing(&mut self, length: u64) -> u64 {
        self.try_backing(length).expect("BOOT_REGION_NO_FRAMES")
    }
    fn alias(&mut self, pd_id: u32, physical: u64, length: u64, writable: bool, mmio: bool) -> u64;
    fn empty_view(&mut self, pd_id: u32, length: u64) -> u64;
    fn kernel_mmio(&mut self, physical: u64, length: u64) -> u64;
    fn grant_region(&mut self, pd_id: u32, slot: u64, spec: RegionGrantSpec);
    fn grant_domain(&mut self, pd_id: u32, slot: u64, target_pd: u32);
    fn query_region(&self, pd_id: u32, num: u64, slot: u64, off: u64, len: u64, rights: u64) -> [u64; 5];
    fn read_leaf(&self, va: u64) -> Option<u64>;
    fn read_u64(&self, va: u64) -> u64;
    fn read_u32(&self, va: u64) -> u32;
    fn read_u8(&self, va: u64) -> u8;
    fn write_u64(&mut self, va: u64, val: u64);
    fn write_u32(&mut self, va: u64, val: u32);
    fn write_fill(&mut self, va: u64, val: u8, len: usize);
    fn write_frames(&mut self, physical: u64, bytes: &[u8]);
}

/// Buddy allocation order and rounded byte size for a page-aligned boot backing request.
pub fn backing_order_and_bytes(length: u64) -> Option<(usize, u64)> {
    if length == 0 || length % PAGE_SIZE != 0 {
        return None;
    }
    let pages = (length / PAGE_SIZE).checked_next_power_of_two()?;
    let bytes = pages.checked_mul(PAGE_SIZE)?;
    Some((pages.trailing_zeros() as usize, bytes))
}

/// Halving fallback planner for large boot regions (such as the program image buffer).
pub fn plan_halving_backing(
    initial: u64,
    min: u64,
    mut try_alloc: impl FnMut(u64) -> Option<u64>,
) -> Option<(u64, u64)> {
    let mut length = initial;
    loop {
        match try_alloc(length) {
            Some(physical) => return Some((physical, length)),
            None if length > min => length /= 2,
            None => return None,
        }
    }
}

/// Reserve, alias, and grant the program image region with halving fallback.
pub fn exec_program_image_backing(
    ops: &mut impl BootMemOps,
    files: u32,
    initial: u64,
    min: u64,
    slot: u64,
    region_id: u32,
) -> Option<(u64, u64)> {
    if files == 0 {
        return None;
    }
    assert!(ops.has_pd(files), "BOOT_PROGRAM_IMAGE_FILES");
    let (physical, length) =
        plan_halving_backing(initial, min, |l| ops.try_backing(l)).expect("BOOT_REGION_NO_FRAMES");
    let virtual_base = ops.alias(files, physical, length, true, false);
    ops.grant_region(
        files,
        slot,
        RegionGrantSpec { region_id, virtual_base, length, rights: RW, dma_base: None, peer_pd: None },
    );
    Some((physical, length))
}

/// Restore the program copy window's leaf entries back to `physical` and return lent frames.
pub fn exec_copy_window_restore(
    window: u64,
    physical: u64,
    frames: &[u64],
    mut rewrite_leaf: impl FnMut(u64, u64),
    mut flush: impl FnMut(usize),
    mut give_frame: impl FnMut(u64),
) {
    for i in 0..frames.len() {
        rewrite_leaf(window + i as u64 * PAGE_SIZE, physical + i as u64 * PAGE_SIZE);
    }
    flush(frames.len());
    for &frame in frames {
        give_frame(frame);
    }
}

/// Acquire frames and remap the program copy window for `len` bytes, rolling back on OOM.
/// Returns `Some((pages, tail))` on success.
pub fn exec_program_image_remap(
    window: u64,
    len: usize,
    mut take_frame: impl FnMut() -> Option<u64>,
    mut push_frame: impl FnMut(u64),
    mut rewrite_leaf: impl FnMut(u64, u64),
    mut flush: impl FnMut(usize),
) -> Option<(usize, usize)> {
    let (pages, tail) = copy_pages_and_tail(len);
    for i in 0..pages {
        let frame = take_frame()?;
        rewrite_leaf(window + i as u64 * PAGE_SIZE, frame);
        push_frame(frame);
    }
    flush(pages);
    Some((pages, tail))
}

/// Validate a Limine boot module's alignment and size and compute its `(physical, length)` span.
pub fn module_span(virt: u64, len: u64, hhdm: u64) -> Option<(u64, u64)> {
    let length = len.checked_next_multiple_of(PAGE_SIZE)?;
    if virt % PAGE_SIZE != 0 || length == 0 {
        return None;
    }
    Some((virt.checked_sub(hhdm)?, length))
}

/// Pack a Limine GPT partition UUID into its 16-byte little-endian GUID layout.
pub fn encode_gpt_guid(a: u32, b: u16, c: u16, d: [u8; 8]) -> [u8; 16] {
    let mut guid = [0u8; 16];
    guid[0..4].copy_from_slice(&a.to_le_bytes());
    guid[4..6].copy_from_slice(&b.to_le_bytes());
    guid[6..8].copy_from_slice(&c.to_le_bytes());
    guid[8..16].copy_from_slice(&d);
    guid
}

/// Reserve, populate, alias, and grant the 4 KiB read-only boot-facts page for Files.
pub fn exec_boot_facts(
    ops: &mut impl BootMemOps,
    files: u32,
    slot: u64,
    region_id: u32,
    facts: Option<([u8; 16], [u8; 80])>,
) {
    if files == 0 {
        return;
    }
    let physical = ops.backing(PAGE_SIZE);
    if let Some((guid, tail)) = facts {
        let mut buf = [0u8; 96];
        buf[0..16].copy_from_slice(&guid);
        buf[16..96].copy_from_slice(&tail);
        ops.write_frames(physical, &buf);
    }
    assert!(ops.has_pd(files), "BOOT_FACTS_FILES");
    let virtual_base = ops.alias(files, physical, PAGE_SIZE, false, false);
    ops.grant_region(
        files,
        slot,
        RegionGrantSpec { region_id, virtual_base, length: PAGE_SIZE, rights: RO, dma_base: None, peer_pd: None },
    );
}

/// Execute the fixed core BOOT_DAG DMA and paired-region reservations around service-memory reserves.
pub fn exec_core_init(
    ops: &mut impl BootMemOps,
    dmas: &[(u32, u64, u32, u64)],
    pre_pairs: &[PairSpec],
    post_pairs: &[PairSpec],
    mut on_service_memory: impl FnMut(),
) {
    for &(pd, slot, rid, len) in dmas {
        exec_dma(ops, pd, slot, rid, len);
    }
    for &spec in pre_pairs {
        exec_pair(ops, spec);
    }
    on_service_memory();
    for &spec in post_pairs {
        exec_pair(ops, spec);
    }
}

/// Reserve and grant the ring + cursor pair for a UiIR stream.
#[allow(clippy::too_many_arguments)]
pub fn exec_uiir(
    ops: &mut impl BootMemOps,
    producer: u32,
    consumer: u32,
    ring_slot: u64,
    cursor_slot: u64,
    ring_region: u32,
    cursor_region: u32,
    ring_bytes: u64,
    cursor_bytes: u64,
) -> bool {
    if producer == 0 || consumer == 0 {
        return false;
    }
    exec_pair(ops, PairSpec::same_slot(producer, consumer, ring_slot, ring_region, ring_bytes, false));
    exec_pair(ops, PairSpec::same_slot(consumer, producer, cursor_slot, cursor_region, cursor_bytes, false));
    true
}

/// Reserve, alias, grant, validate, and verify Display's double-buffered frame region.
#[allow(clippy::too_many_arguments)]
pub fn exec_display_frames(
    ops: &mut impl BootMemOps,
    display: u32,
    max_domains: u32,
    slot: u64,
    region_id: u32,
    total_bytes: u64,
    check_grant: impl FnOnce(u64),
) -> Result<(), &'static str> {
    let pkey = ops.pkey(display).ok_or("BOOT_DISPLAY_FRAME_DOMAIN")?;
    if ops.has_cap(display, slot) {
        return Err("BOOT_DISPLAY_FRAME_SLOT_OCCUPIED");
    }
    let physical = ops.backing(total_bytes);
    let virtual_base = ops.alias(display, physical, total_bytes, true, false);
    ops.grant_region(
        display,
        slot,
        RegionGrantSpec { region_id, virtual_base, length: total_bytes, rights: RW, dma_base: None, peer_pd: None },
    );
    check_grant(virtual_base);
    verify_display_frames(ops, display, max_domains, slot, region_id, virtual_base, total_bytes, pkey)
}

/// Four times free RAM rounded up to whole GiB, capped at `window_bytes`, in 4 KiB pages.
pub fn arena_pages(free_frames: u64, window_bytes: u64) -> usize {
    let free = free_frames.saturating_mul(PAGE_SIZE);
    let bytes = (free.max(1).saturating_mul(4))
        .div_ceil(1 << 30)
        .saturating_mul(1 << 30)
        .min(window_bytes);
    (bytes / PAGE_SIZE) as usize
}

/// Round `va` up to a power-of-two `span` boundary.
pub const fn align_up_span(va: u64, span: u64) -> u64 {
    (va + span - 1) & !(span - 1)
}

/// Virtual-address reservation size for a domain region (padded to 2 MiB spans on shared keys).
pub fn region_va_request(length: u64, shared: bool, span: u64) -> usize {
    if shared { (length.next_multiple_of(span) + span) as usize } else { length as usize }
}

/// Align an allocated virtual address for a domain region.
pub fn align_region_va(va: u64, shared: bool, span: u64) -> u64 {
    if shared { va.next_multiple_of(span) } else { va }
}

/// Page count and zero-fill tail byte count for a `len`-byte image copy.
pub const fn copy_pages_and_tail(len: usize) -> (usize, usize) {
    let pages = len.div_ceil(PAGE_SIZE as usize);
    (pages, pages * PAGE_SIZE as usize - len)
}

/// Replace the physical frame address in a page-table leaf entry while preserving its flags.
pub const fn leaf_with_frame(old_entry: u64, frame: u64) -> u64 {
    (old_entry & !LEAF_FRAME_MASK) | frame
}

/// Page-table link bits for `arena_leaf` at `shift` (`39`, `30`, `21`).
pub const fn arena_link_bits(shift: u32, is_shared_key: bool) -> u64 {
    if shift == 21 && is_shared_key { 0b011 } else { 0b111 }
}

/// Decode the next-level page-table physical address from an intermediate entry.
pub const fn next_table_from_entry(entry: u64) -> Option<u64> {
    if entry & 1 == 0 || entry & (1 << 7) != 0 { None } else { Some(entry & LEAF_FRAME_MASK) }
}

/// Walk or allocate the 3 intermediate page-table levels for `arena_leaf`.
pub fn walk_arena_tables(
    va: u64,
    is_shared: bool,
    mut table: u64,
    mut read_slot: impl FnMut(u64, usize) -> u64,
    mut write_slot: impl FnMut(u64, usize, u64),
    mut alloc_zero_frame: impl FnMut() -> Option<u64>,
    mut mirror: impl FnMut(u64, usize),
) -> Option<()> {
    for shift in [39, 30, 21] {
        let link = arena_link_bits(shift, is_shared);
        let idx = ((va >> shift) & 511) as usize;
        let mut entry = read_slot(table, idx);
        if entry & 1 == 0 {
            let frame = alloc_zero_frame()?;
            entry = frame | link;
            write_slot(table, idx, entry);
            mirror(table, idx);
        }
        if entry & (1 << 7) != 0 {
            return None;
        }
        if entry & link != link {
            entry |= link;
            write_slot(table, idx, entry);
            mirror(table, idx);
        }
        table = entry & LEAF_FRAME_MASK;
    }
    Some(())
}

/// Check that a 4 KiB leaf entry is present, writable, user-accessible, NX, and tagged with `pkey`.
pub const fn leaf_valid_rw_nx_pkey(entry: u64, pkey: u8) -> bool {
    entry & 7 == 7 && entry & (1 << 63) != 0 && ((entry >> 59) & 15) == pkey as u64
}

/// Check that a 4 KiB leaf entry is present, read-only, user-accessible, NX, and tagged with `pkey`.
pub const fn leaf_valid_ro_nx_pkey(entry: u64, pkey: u8) -> bool {
    entry & 7 == 5 && entry & (1 << 63) != 0 && ((entry >> 59) & 15) == pkey as u64
}

/// Pack framebuffer `(width, height)` into a single `u64` atomic payload.
pub const fn pack_screen_pixels(width: usize, height: usize) -> u64 {
    ((width as u64) << 32) | height as u64
}

/// Unpack framebuffer `(width, height)` from the `u64` atomic payload.
pub const fn unpack_screen_pixels(packed: u64) -> (u64, u64) {
    (packed >> 32, packed & 0xFFFF_FFFF)
}

/// Deterministic MMIO / PCI register view region identifier for `(pd_id, slot)`.
pub const fn pci_region_id(pd_id: u32, slot: u64) -> u32 {
    0x10000 + pd_id * 1024 + slot as u32
}

/// Extra MiB of USB DMA pool for multi-xHCI systems (1 MiB per extra controller, capped at +2 MiB).
pub const fn usb_dma_bytes(xhci_leases: u32) -> u64 {
    let extra = if xhci_leases > 1 {
        let d = xhci_leases - 1;
        if d > 2 { 2 } else { d }
    } else {
        0
    };
    (2 + extra as u64) * 1024 * 1024
}

/// Pure descriptor for a two-domain shared boot memory region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairSpec {
    pub first_id: u32,
    pub second_id: u32,
    pub first_slot: u64,
    pub second_slot: u64,
    pub region_id: u32,
    pub length: u64,
    pub second_writable: bool,
}

impl PairSpec {
    pub const fn same_slot(
        first_id: u32, second_id: u32, slot: u64, region_id: u32, length: u64, second_writable: bool,
    ) -> Self {
        Self { first_id, second_id, first_slot: slot, second_slot: slot, region_id, length, second_writable }
    }
}

/// Pure descriptor for a single-writer, multi-reader shared frame bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BankSpec {
    pub writer_pd: u32,
    pub writer_slot: u64,
    pub client_slot: u64,
    pub region_id: u32,
    pub bytes: u64,
    pub client_notify_slot: Option<u64>,
}

impl BankSpec {
    pub const fn new(
        writer_pd: u32,
        writer_slot: u64,
        client_slot: u64,
        region_id: u32,
        bytes: u64,
        client_notify_slot: Option<u64>,
    ) -> Self {
        Self { writer_pd, writer_slot, client_slot, region_id, bytes, client_notify_slot }
    }
}

/// Reserve and grant one DMA region to `pd_id`.
pub fn exec_dma(ops: &mut impl BootMemOps, pd_id: u32, slot: u64, region_id: u32, length: u64) {
    if pd_id == 0 { return; }
    assert!(ops.has_pd(pd_id), "BOOT_DMA_PD_MISSING");
    let physical = ops.backing(length);
    let virtual_base = ops.alias(pd_id, physical, length, true, false);
    ops.grant_region(
        pd_id,
        slot,
        RegionGrantSpec { region_id, virtual_base, length, rights: DMA_RW, dma_base: Some(physical), peer_pd: None },
    );
}

/// Reserve and grant a two-domain paired shared region.
pub fn exec_pair(ops: &mut impl BootMemOps, spec: PairSpec) {
    if spec.first_id == 0 || spec.second_id == 0 { return; }
    assert!(ops.has_pd(spec.first_id), "BOOT_SHARED_FIRST_MISSING");
    assert!(ops.has_pd(spec.second_id), "BOOT_SHARED_SECOND_MISSING");
    let physical = ops.backing(spec.length);
    let first_va = ops.alias(spec.first_id, physical, spec.length, true, false);
    let second_va = ops.alias(spec.second_id, physical, spec.length, spec.second_writable, false);
    ops.grant_region(
        spec.first_id,
        spec.first_slot,
        RegionGrantSpec { region_id: spec.region_id, virtual_base: first_va, length: spec.length, rights: RW, dma_base: None, peer_pd: Some(spec.second_id) },
    );
    ops.grant_region(
        spec.second_id,
        spec.second_slot,
        RegionGrantSpec {
            region_id: spec.region_id, virtual_base: second_va, length: spec.length,
            rights: if spec.second_writable { RW } else { RO }, dma_base: None, peer_pd: Some(spec.first_id),
        },
    );
}

/// Grant a batch of indexed provider/client pairs (used by web and fs regions).
#[allow(clippy::too_many_arguments)]
pub fn exec_indexed_pairs(
    ops: &mut impl BootMemOps,
    provider: u32,
    clients: impl Iterator<Item = (usize, u32)>,
    provider_slot_base: u64,
    client_slot: u64,
    region_id_base: u32,
    bytes: u64,
    second_writable: bool,
) {
    if provider == 0 { return; }
    for (index, client) in clients {
        exec_pair(
            ops,
            PairSpec {
                first_id: provider, second_id: client, first_slot: provider_slot_base + index as u64,
                second_slot: client_slot, region_id: region_id_base + index as u32, length: bytes,
                second_writable,
            },
        );
    }
}

/// Grant app-writable, Display-readable text regions for every present catalog row.
pub fn exec_text_regions(
    ops: &mut impl BootMemOps,
    display: u32,
    targets: impl Iterator<Item = (usize, u32)>,
    client_slot: u64,
    display_slot: impl Fn(usize) -> u64,
    region_id: impl Fn(usize) -> u32,
    bytes: u64,
) {
    if display == 0 { return; }
    for (index, target) in targets {
        if !ops.has_pd(target) { continue; }
        exec_pair(
            ops,
            PairSpec {
                first_id: target, second_id: display, first_slot: client_slot,
                second_slot: display_slot(index), region_id: region_id(index), length: bytes,
                second_writable: false,
            },
        );
    }
}

/// Pure grouping plan for batched reservations (such as sound rings, 8 rows per backing block).
pub fn sound_ring_group_plan(index: usize, total_rows: usize, bytes: u64, group: usize) -> (Option<u64>, u64) {
    let alloc = if index % group == 0 {
        Some(bytes * group.min(total_rows.saturating_sub(index)) as u64)
    } else {
        None
    };
    (alloc, (index % group) as u64 * bytes)
}

/// Reserve grouped backing and grant bidirectional sound rings for every program row.
#[allow(clippy::too_many_arguments)]
pub fn exec_sound_rings(
    ops: &mut impl BootMemOps,
    bell: u32,
    targets: impl Iterator<Item = (usize, u32)>,
    rows: usize,
    client_slot: u64,
    bell_slot: impl Fn(usize) -> u64,
    region_id: impl Fn(usize) -> u32,
    bytes: u64,
    group: usize,
) {
    if bell == 0 { return; }
    assert!(ops.has_pd(bell), "BOOT_SOUND_BELL_MISSING");
    let mut base = 0u64;
    for (k, target) in targets {
        let (alloc, offset) = sound_ring_group_plan(k, rows, bytes, group);
        if let Some(alloc_bytes) = alloc { base = ops.backing(alloc_bytes); }
        if target == 0 { continue; }
        assert!(ops.has_pd(target), "BOOT_SOUND_PROGRAM_MISSING");
        let physical = base + offset;
        let first_va = ops.alias(target, physical, bytes, true, false);
        let second_va = ops.alias(bell, physical, bytes, true, false);
        let rid = region_id(k);
        ops.grant_region(target, client_slot, RegionGrantSpec { region_id: rid, virtual_base: first_va, length: bytes, rights: RW, dma_base: None, peer_pd: Some(bell) });
        ops.grant_region(bell, bell_slot(k), RegionGrantSpec { region_id: rid, virtual_base: second_va, length: bytes, rights: RW, dma_base: None, peer_pd: Some(target) });
    }
}

/// Reserve empty-view pixel regions for every program row and report each pair via `on_pair`.
#[allow(clippy::too_many_arguments)]
pub fn exec_pixel_regions(
    ops: &mut impl BootMemOps,
    display: u32,
    targets: impl Iterator<Item = (usize, u32)>,
    length: u64,
    client_slot: u64,
    display_slot: impl Fn(usize) -> u64,
    region_id: impl Fn(usize) -> u32,
    mut on_pair: impl FnMut(u32, u64, u64, u8, u8),
) -> usize {
    let second_pkey = ops.pkey(display).expect("BOOT_PIXEL_DISPLAY_MISSING");
    let mut rows = 0;
    for (k, target) in targets {
        rows += 1;
        if target == 0 { continue; }
        let first_pkey = ops.pkey(target).expect("BOOT_PIXEL_PROGRAM_MISSING");
        let first_va = ops.empty_view(target, length);
        let second_va = ops.empty_view(display, length);
        on_pair(target, first_va, second_va, first_pkey, second_pkey);
        let rid = region_id(k);
        ops.grant_region(target, client_slot, RegionGrantSpec { region_id: rid, virtual_base: first_va, length, rights: RW, dma_base: None, peer_pd: Some(display) });
        ops.grant_region(display, display_slot(k), RegionGrantSpec { region_id: rid, virtual_base: second_va, length, rights: RO, dma_base: None, peer_pd: Some(target) });
    }
    rows
}

/// Grant a single-writer, multi-reader frame bank to `writer_pd` and all present program targets.
pub fn exec_program_bank(
    ops: &mut impl BootMemOps,
    physical: u64,
    spec: BankSpec,
    targets: impl Iterator<Item = u32>,
) {
    let writer_va = ops.alias(spec.writer_pd, physical, spec.bytes, true, false);
    ops.grant_region(spec.writer_pd, spec.writer_slot, RegionGrantSpec { region_id: spec.region_id, virtual_base: writer_va, length: spec.bytes, rights: RW, dma_base: None, peer_pd: None });
    for target in targets {
        if target == 0 || !ops.has_pd(target) { continue; }
        let va = ops.alias(target, physical, spec.bytes, false, false);
        ops.grant_region(target, spec.client_slot, RegionGrantSpec { region_id: spec.region_id, virtual_base: va, length: spec.bytes, rights: RO, dma_base: None, peer_pd: Some(spec.writer_pd) });
        if let Some(notify_slot) = spec.client_notify_slot {
            ops.grant_domain(target, notify_slot, spec.writer_pd);
        }
    }
}

/// Wire Bluetooth's 3 paired regions `(peer, slot, region_id, bytes)` with `cufflinks`
/// and 3 capability routes (`hci`, `storage`, `ui`).
pub fn exec_bluetooth(
    ops: &mut impl BootMemOps,
    cufflinks: u32,
    pairs: [(u32, u64, u32, u64); 3],
    notifies: [(u32, u64, u32); 3],
    mut on_firmware: impl FnMut(),
) -> bool {
    if cufflinks == 0 || !ops.has_pd(cufflinks) {
        return false;
    }
    let mk = |(peer, slot, rid, bytes)| PairSpec::same_slot(peer, cufflinks, slot, rid, bytes, true);
    exec_pair(ops, mk(pairs[0]));
    for (holder, slot, target) in [notifies[0], notifies[1]] {
        if holder != 0 && target != 0 && ops.has_pd(holder) {
            ops.grant_domain(holder, slot, target);
        }
    }
    on_firmware();
    exec_pair(ops, mk(pairs[1]));
    exec_pair(ops, mk(pairs[2]));
    let (holder, slot, target) = notifies[2];
    if holder != 0 && target != 0 && ops.has_pd(holder) {
        ops.grant_domain(holder, slot, target);
    }
    true
}

/// Reserve and wire the USB UVC ring, notify route, and read-only program frame bank.
#[allow(clippy::too_many_arguments)]
pub fn exec_usb_uvc(
    ops: &mut impl BootMemOps,
    usb: u32,
    uvc: u32,
    ring_slot: u64,
    ring_region: u32,
    ring_bytes: u64,
    notify_slot: u64,
    bank: BankSpec,
    targets: impl Iterator<Item = u32>,
) -> bool {
    if uvc == 0 || !ops.has_pd(uvc) { return false; }
    exec_pair(ops, PairSpec::same_slot(usb, uvc, ring_slot, ring_region, ring_bytes, true));
    if usb != 0 && ops.has_pd(usb) { ops.grant_domain(usb, notify_slot, uvc); }
    let physical = ops.backing(bank.bytes);
    exec_program_bank(ops, physical, bank, targets);
    true
}

/// Reserve and wire the screen-share bank; returns `None` if display is absent, `Some(false)` on OOM.
pub fn exec_screen_share(
    ops: &mut impl BootMemOps,
    display: u32,
    bank: BankSpec,
    targets: impl Iterator<Item = u32>,
) -> Option<bool> {
    if display == 0 || !ops.has_pd(display) { return None; }
    let Some(physical) = ops.try_backing(bank.bytes) else { return Some(false) };
    exec_program_bank(ops, physical, bank, targets);
    Some(true)
}

/// Map AMD FCH MMIO pages into `pd_id`, skipping pages refused by firmware/RAM overlap checks.
pub fn exec_amd_fch(
    ops: &mut impl BootMemOps,
    pd_id: u32,
    pages: &[u32],
    slot_base: u64,
    mut is_refused: impl FnMut(u64) -> bool,
    mut on_skip: impl FnMut(u32),
) -> bool {
    if pd_id == 0 || !ops.has_pd(pd_id) { return false; }
    let mut any = false;
    for (i, &page) in pages.iter().enumerate() {
        let slot = slot_base + i as u64;
        if is_refused(page as u64) { on_skip(page); continue; }
        let virtual_base = ops.alias(pd_id, page as u64, PAGE_SIZE, true, true);
        ops.grant_region(pd_id, slot, RegionGrantSpec { region_id: pci_region_id(pd_id, slot), virtual_base, length: PAGE_SIZE, rights: RW, dma_base: None, peer_pd: None });
        any = true;
    }
    any
}

/// Map one read-only font pack into every target domain, skipping domains that already hold it.
#[allow(clippy::too_many_arguments)]
pub fn exec_font_pack(
    ops: &mut impl BootMemOps,
    physical: u64,
    length: u64,
    targets: impl Iterator<Item = u32>,
    slot: u64,
    region_id: u32,
    slot_holds_font: impl Fn(u32) -> bool,
    mut on_slot_taken: impl FnMut(u32),
    mut on_ungranted: impl FnMut(u32),
) -> usize {
    let mut granted = 0;
    for target in targets {
        if target == 0 || !ops.has_pd(target) { continue; }
        if ops.has_cap(target, slot) {
            if !slot_holds_font(target) { on_slot_taken(target); }
            continue;
        }
        let va = ops.alias(target, physical, length, false, false);
        ops.grant_region(target, slot, RegionGrantSpec { region_id, virtual_base: va, length, rights: RO, dma_base: None, peer_pd: None });
        if !ops.has_cap(target, slot) { on_ungranted(target); continue; }
        granted += 1;
    }
    granted
}

/// Validate that all non-zero document clients are distinct from `files` and from each other.
pub fn validate_document_clients<const N: usize>(files: u32, clients: [u32; N]) -> Result<(), &'static str> {
    for (index, client_id) in clients.into_iter().enumerate() {
        if client_id == 0 { continue; }
        if client_id == files || clients[..index].contains(&client_id) {
            return Err("BOOT_DOCUMENT_PEER_ALIAS");
        }
    }
    Ok(())
}

/// Validate subjects/slots, reserve paired document buffers, and run the full document selftest.
pub fn exec_documents<const N: usize>(
    ops: &mut impl BootMemOps,
    files: u32,
    clients: [u32; N],
    provider_slots: [u64; N],
    client_slot: u64,
    region_id: impl Fn(usize) -> u32,
    bytes: u64,
) -> Result<usize, &'static str> {
    validate_document_clients(files, clients)?;
    if !ops.has_pd(files) { return Err("BOOT_DOCUMENT_PROVIDER_MISSING"); }
    for (index, client_id) in clients.into_iter().enumerate() {
        if client_id == 0 { continue; }
        if !ops.has_pd(client_id) { return Err("BOOT_DOCUMENT_CLIENT_MISSING"); }
        if ops.has_cap(files, provider_slots[index]) || ops.has_cap(client_id, client_slot) {
            return Err("BOOT_DOCUMENT_SLOT_OCCUPIED");
        }
    }
    for (index, client_id) in clients.into_iter().enumerate() {
        exec_pair(
            ops,
            PairSpec {
                first_id: files, second_id: client_id, first_slot: provider_slots[index],
                second_slot: client_slot, region_id: region_id(index), length: bytes,
                second_writable: false,
            },
        );
    }
    let mut views = [(0u64, 0u64); N];
    let mut pairs = 0;
    for (index, client_id) in clients.into_iter().enumerate() {
        if client_id == 0 { continue; }
        let client_pkey = ops.pkey(client_id).ok_or("DOCUMENT_TEST_CLIENT_MISSING")?;
        let slot = provider_slots[index];
        let id = region_id(index) as u64;
        if ops.query_region(files, QUERY_INFO_SYSCALL, slot, 0, 0, 0) != [0, bytes, RW as u64, client_id as u64, id] {
            return Err("DOCUMENT_TEST_PROVIDER_INFO");
        }
        if ops.query_region(client_id, QUERY_INFO_SYSCALL, client_slot, 0, 0, 0) != [0, bytes, RO as u64, files as u64, id] {
            return Err("DOCUMENT_TEST_CLIENT_INFO");
        }
        let writer = ops.query_region(files, QUERY_VIEW_SYSCALL, slot, 0, bytes, RW as u64);
        let reader = ops.query_region(client_id, QUERY_VIEW_SYSCALL, client_slot, 0, bytes, RO as u64);
        if [writer[0], writer[2], writer[3], writer[4]] != [0, bytes, 0, id] { return Err("DOCUMENT_TEST_PROVIDER_VIEW"); }
        if [reader[0], reader[2], reader[3], reader[4]] != [0, bytes, 0, id] { return Err("DOCUMENT_TEST_CLIENT_VIEW"); }
        if writer[1] == reader[1] { return Err("DOCUMENT_TEST_DOMAIN_ALIAS"); }
        for bad_rights in [QUERY_VIEW | WRITE, QUERY_VIEW | DMA_ADDRESS] {
            if ops.query_region(client_id, QUERY_VIEW_SYSCALL, client_slot, 0, bytes, bad_rights as u64) != DENIED_REPLY {
                return Err("DOCUMENT_TEST_CLIENT_RIGHTS");
            }
        }
        if ops.query_region(files, QUERY_VIEW_SYSCALL, slot, 0, bytes, (QUERY_VIEW | DMA_ADDRESS) as u64) != DENIED_REPLY {
            return Err("DOCUMENT_TEST_PROVIDER_DMA");
        }
        for wrong_slot in provider_slots.into_iter().filter(|s| *s != client_slot) {
            if ops.query_region(client_id, QUERY_INFO_SYSCALL, wrong_slot, 0, 0, 0) != DENIED_REPLY {
                return Err("DOCUMENT_TEST_WRONG_SLOT");
            }
        }
        if ops.query_region(client_id, QUERY_VIEW_SYSCALL, client_slot, bytes - 1, 2, RO as u64) != DENIED_REPLY {
            return Err("DOCUMENT_TEST_OOB");
        }
        for page in (0..bytes).step_by(PAGE_SIZE as usize) {
            let entry = ops.read_leaf(reader[1] + page).ok_or("DOCUMENT_TEST_LEAF_MISSING")?;
            if entry & 7 != 5 { return Err("DOCUMENT_TEST_CLIENT_LEAF_WRITABLE"); }
            if entry & (1u64 << 63) == 0 { return Err("DOCUMENT_TEST_CLIENT_LEAF_EXECUTABLE"); }
            if ((entry >> 59) & 15) != client_pkey as u64 { return Err("DOCUMENT_TEST_CLIENT_LEAF_KEY"); }
        }
        views[index] = (writer[1], reader[1]);
        ops.write_fill(writer[1], index as u8 + 1, bytes as usize);
        pairs += 1;
    }
    for (index, &(writer, reader)) in views.iter().enumerate() {
        if writer == 0 { continue; }
        for offset in 0..bytes {
            if ops.read_u8(reader + offset) != index as u8 + 1 { return Err("DOCUMENT_TEST_CROSS_INCARNATION_ALIAS"); }
        }
        ops.write_fill(writer, 0, bytes as usize);
    }
    for &(writer, reader) in &views {
        if writer == 0 { continue; }
        for offset in 0..bytes {
            if ops.read_u8(reader + offset) != 0 { return Err("DOCUMENT_TEST_SCRUB"); }
        }
    }
    Ok(pairs)
}

/// Verify display-frame dispatch, foreign-domain denial, leaf permissions, and zeroed backing.
#[allow(clippy::too_many_arguments)]
pub fn verify_display_frames(
    ops: &impl BootMemOps,
    display: u32,
    max_domains: u32,
    slot: u64,
    region_id: u32,
    virtual_base: u64,
    total_bytes: u64,
    pkey: u8,
) -> Result<(), &'static str> {
    if ops.query_region(display, QUERY_INFO_SYSCALL, slot, 0, 0, 0) != [0, total_bytes, RW as u64, 0, region_id as u64] {
        return Err("BOOT_DISPLAY_FRAME_INFO_DISPATCH");
    }
    if ops.query_region(display, QUERY_VIEW_SYSCALL, slot, 0, total_bytes, RW as u64) != [0, virtual_base, total_bytes, 0, region_id as u64] {
        return Err("BOOT_DISPLAY_FRAME_VIEW_DISPATCH");
    }
    for (s, offset, length, rights) in [
        ((1u64 << 32) | slot, 0, total_bytes, RW),
        (slot, total_bytes, 1, RO),
        (slot, 0, total_bytes, DMA_RW),
    ] {
        if ops.query_region(display, QUERY_VIEW_SYSCALL, s, offset, length, rights as u64) != DENIED_REPLY {
            return Err("BOOT_DISPLAY_FRAME_NEGATIVE_DISPATCH");
        }
    }
    for id in 1..max_domains {
        if id == display || !ops.has_pd(id) { continue; }
        if ops.query_region(id, QUERY_VIEW_SYSCALL, slot, 0, total_bytes, RW as u64) != DENIED_REPLY {
            return Err("BOOT_DISPLAY_FRAME_FOREIGN_DISPATCH");
        }
    }
    let mut offset = 0;
    while offset < total_bytes {
        let address = virtual_base.checked_add(offset).ok_or("BOOT_DISPLAY_FRAME_ADDRESS")?;
        let entry = ops.read_leaf(address).ok_or("BOOT_DISPLAY_FRAME_LEAF")?;
        if !leaf_valid_rw_nx_pkey(entry, pkey) { return Err("BOOT_DISPLAY_FRAME_PERMISSIONS"); }
        for word in 0..512 {
            if ops.read_u64(address + word * 8) != 0 { return Err("BOOT_DISPLAY_FRAME_NOT_ZERO"); }
        }
        offset += PAGE_SIZE;
    }
    Ok(())
}

/// Verify negative region query cases and 1024-iteration idempotency, returning the check count.
pub fn verify_negative_region_queries(
    ops: &impl BootMemOps,
    pd_id: u32,
    route_holder: u32,
    slot: u64,
    block_slot: u64,
) -> Result<usize, &'static str> {
    let qv = QUERY_VIEW as u64;
    let before = ops.query_region(pd_id, QUERY_INFO_SYSCALL, slot, 0, 0, 0);
    if before[0] != 0 { return Err("REGION_TEST_MISSING_DMA"); }
    let mut checked = 0;
    for number in [QUERY_VIEW_SYSCALL, QUERY_INFO_SYSCALL] {
        for bad_slot in [0, 1025, (1u64 << 32) | slot, u64::MAX] {
            if ops.query_region(pd_id, number, bad_slot, 0, PAGE_SIZE, qv) != DENIED_REPLY { return Err("REGION_TEST_BAD_SLOT"); }
            checked += 1;
        }
    }
    for number in [QUERY_VIEW_SYSCALL, QUERY_INFO_SYSCALL] {
        if ops.query_region(route_holder, number, block_slot, 0, PAGE_SIZE, qv) != DENIED_REPLY { return Err("REGION_TEST_WRONG_KIND"); }
        checked += 1;
    }
    for (offset, length, rights) in [
        (0, 0, qv), (before[1], 1, qv), (u64::MAX, 2, qv), (0, PAGE_SIZE, 0x81), (0, PAGE_SIZE, (1u64 << 32) | qv),
    ] {
        if ops.query_region(pd_id, QUERY_VIEW_SYSCALL, slot, offset, length, rights) != DENIED_REPLY { return Err("REGION_TEST_BAD_RANGE_OR_RIGHTS"); }
        checked += 1;
    }
    if ops.query_region(pd_id, QUERY_INFO_SYSCALL, slot, 0, 0, 0) != before { return Err("REGION_TEST_INFO_CHANGED"); }
    let first = ops.query_region(pd_id, QUERY_VIEW_SYSCALL, slot, 0, PAGE_SIZE, qv);
    if first[0] != 0 || first[3] != 0 { return Err("REGION_TEST_ORDINARY_VIEW"); }
    for _ in 0..1024 {
        if ops.query_region(pd_id, QUERY_VIEW_SYSCALL, slot, 0, PAGE_SIZE, qv) != first { return Err("REGION_TEST_IDEMPOTENT"); }
    }
    Ok(checked)
}

/// Verify PCI command negative cases on the NIC domain and optional foreign domain.
pub fn verify_pci_command_negative(
    nic_slot: u64,
    block_slot: u64,
    denied_code: u64,
    has_other: bool,
    mut invoke_self: impl FnMut(u64, u64, u64, u64, u64) -> [u64; 5],
    mut invoke_other: impl FnMut(u64, u64, u64, u64, u64) -> [u64; 5],
) -> Result<usize, &'static str> {
    let fail = [denied_code, 0, 0, 0, 0];
    let mut denied = 0;
    for (slot, set, clear, a, b) in [
        (0, 0, 0, 0, 0), ((1u64 << 32) | nic_slot, 0, 0, 0, 0), (nic_slot, 1, 0, 0, 0),
        (nic_slot, 1u64 << 32, 0, 0, 0), (nic_slot, 2, 2, 0, 0), (nic_slot, 0, 0, 1, 0), (nic_slot, 0, 0, 0, 1),
    ] {
        if invoke_self(slot, set, clear, a, b) != fail { return Err("PCI_COMMAND_NEGATIVE_SELF"); }
        denied += 1;
    }
    if has_other {
        for slot in [nic_slot, block_slot] {
            if invoke_other(slot, 0, 0, 0, 0) != fail { return Err("PCI_COMMAND_NEGATIVE_FOREIGN"); }
            denied += 1;
        }
    }
    Ok(denied)
}

/// Result of planning a page-granular PCI BAR lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BarLeasePlan {
    Direct { physical: u64, length: u64, window: (u32, u32) },
    SubPage { page: u64, window: (u32, u32) },
}

/// Plan a BAR lease given its physical base, actual length, minimum required `end`, and `max` cap.
pub fn plan_bar_lease(physical: u64, actual_length: u64, end: u64, max: u64) -> Option<BarLeasePlan> {
    if actual_length < end { return None; }
    if actual_length >= PAGE_SIZE {
        let length = actual_length.min(max);
        return Some(BarLeasePlan::Direct { physical, length, window: (0, length as u32) });
    }
    let page = physical & !0xfff;
    Some(BarLeasePlan::SubPage { page, window: ((physical - page) as u32, actual_length as u32) })
}

/// Resolve a BAR lease into `(physical, map_length, window)`, checking page exclusivity for sub-page BARs.
pub fn resolve_bar_lease(
    physical: u64,
    actual_length: u64,
    end: u64,
    max: u64,
    page_exclusive: impl FnOnce(u64) -> bool,
    on_shared_page: impl FnOnce(),
) -> Option<(u64, u64, (u32, u32))> {
    match plan_bar_lease(physical, actual_length, end, max)? {
        BarLeasePlan::Direct { physical, length, window } => Some((physical, length, window)),
        BarLeasePlan::SubPage { page, window } => {
            if !page_exclusive(page) {
                on_shared_page();
                return None;
            }
            Some((page, PAGE_SIZE, window))
        }
    }
}

/// Validate a leased device's register view before minting a PCI command grant.
#[allow(clippy::too_many_arguments)]
pub fn validate_lease_command_view(
    pd_id: u32, slot: u64, region_id: u32, rights: u8, has_dma: bool, has_peer: bool, fits: bool,
) -> Result<(), &'static str> {
    if !fits { return Err("BOOT_COMMAND_SUBJECT"); }
    if region_id != pci_region_id(pd_id, slot) { return Err("BOOT_COMMAND_VIEW_ID"); }
    if rights != RW || has_dma || has_peer { return Err("BOOT_COMMAND_VIEW"); }
    Ok(())
}

/// Check whether a NIC command grant fits its slot, device support, and register window bounds.
pub const fn nic_command_fits(
    slot: u64, nic_slot: u64, extra_base: u64, extra_slots: u64,
    supported: bool, view_length: u64, registers_end: u64,
) -> bool {
    let extra = slot >= extra_base && slot < extra_base + extra_slots;
    (slot == nic_slot || extra) && supported && view_length >= registers_end && view_length <= 65536
}

/// Pure GGTT mapping geometry for an Intel display scanout lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntelScanoutPlan {
    pub ggtt_bytes: u64,
    pub pages: u64,
    pub pte_page: u64,
    pub pte_map_bytes: u64,
    pub pte_offset: u64,
    pub flush_page: u64,
    pub flush_offset: u64,
}

/// Validate Intel GGC/GGTT sizing and compute the GGTT PTE and flush register addresses.
pub fn plan_intel_scanout(
    bar0: u64, bar0_len: u64, ggc_word: u32, ggtt_window: u64, total_bytes: u64,
) -> Result<IntelScanoutPlan, &'static str> {
    let ggms = (ggc_word >> 6) & 3;
    let ggtt_bytes = if ggms == 0 { 0 } else { ((1u64 << ggms) << 20) / 8 * PAGE_SIZE };
    if bar0_len < 16 << 20 || ggtt_window.saturating_add(total_bytes) > ggtt_bytes {
        return Err("ggtt_size");
    }
    let first = ggtt_window / PAGE_SIZE;
    let pages = total_bytes / PAGE_SIZE;
    let pte_at = bar0 + (8 << 20) + first * 8;
    let pte_page = pte_at & !4095;
    let pte_map_bytes = (pte_at + pages * 8 - pte_page).next_multiple_of(PAGE_SIZE);
    Ok(IntelScanoutPlan {
        ggtt_bytes, pages, pte_page, pte_map_bytes, pte_offset: pte_at - pte_page,
        flush_page: bar0 + 0x101000, flush_offset: 8,
    })
}

/// Encode one Intel GGTT PTE for `physical + page_index * 4096`.
pub const fn intel_ggtt_pte(physical: u64, page_index: u64) -> u64 {
    ((physical + page_index * PAGE_SIZE) & 0x7f_ffff_f000) | 1
}

/// Execute Intel scanout GGTT programming, flush, aliasing, and DMA region grant.
#[allow(clippy::too_many_arguments)]
pub fn exec_intel_scanout(
    ops: &mut impl BootMemOps,
    pd_id: u32,
    bar0: u64,
    bar0_len: u64,
    ggc_word: u32,
    ggtt_window: u64,
    total_bytes: u64,
    slot: u64,
    region_id: u32,
) -> Result<IntelScanoutPlan, &'static str> {
    let g = plan_intel_scanout(bar0, bar0_len, ggc_word, ggtt_window, total_bytes)?;
    let physical = ops.try_backing(total_bytes).ok_or("no_frames")?;
    let ptes = ops.kernel_mmio(g.pte_page, g.pte_map_bytes) + g.pte_offset;
    for i in 0..g.pages { ops.write_u64(ptes + i * 8, intel_ggtt_pte(physical, i)); }
    let flush = ops.kernel_mmio(g.flush_page, PAGE_SIZE) + g.flush_offset;
    ops.write_u32(flush, 1);
    let _ = ops.read_u32(flush);
    let virtual_base = ops.alias(pd_id, physical, total_bytes, true, false);
    ops.grant_region(
        pd_id,
        slot,
        RegionGrantSpec { region_id, virtual_base, length: total_bytes, rights: DMA_RW, dma_base: Some(physical), peer_pd: None },
    );
    Ok(g)
}

/// Read the 3 AMD FB aperture registers (`base`, `top`, `offset`) from BAR5 MMIO.
pub fn read_amd_fb_aperture(ops: &mut impl BootMemOps, bar5: u64, reg_base: u64, mask: u32, shift: u32) -> (u64, u64, u64) {
    let page = ops.kernel_mmio(bar5 + (reg_base & !4095), PAGE_SIZE) + (reg_base & 4095);
    let rd = |i: u64| ((ops.read_u32(page + i * 4) & mask) as u64) << shift;
    (rd(0), rd(1), rd(2))
}

/// Return true if `[physical, physical + total)` overlaps any Limine usable/reclaimable RAM entry.
pub fn overlaps_usable_ram(physical: u64, total: u64, memmap: impl Iterator<Item = (u64, u64, u64)>) -> bool {
    let end = physical.saturating_add(total);
    memmap.into_iter().any(|(kind, base, length)| {
        matches!(kind, 0 | 5 | 6) && physical < base.saturating_add(length) && end > base
    })
}

/// Validate AMD scanout against usable RAM, then alias and grant the DMA scanout region.
pub fn exec_amd_scanout_grant(
    ops: &mut impl BootMemOps,
    pd_id: u32,
    physical: u64,
    total: u64,
    memmap: Option<impl Iterator<Item = (u64, u64, u64)>>,
    slot: u64,
    region_id: u32,
) -> Result<(), &'static str> {
    if memmap.map_or(true, |entries| overlaps_usable_ram(physical, total, entries)) {
        return Err("usable_ram");
    }
    let virtual_base = ops.alias(pd_id, physical, total, true, false);
    ops.grant_region(
        pd_id,
        slot,
        RegionGrantSpec { region_id, virtual_base, length: total, rights: DMA_RW, dma_base: Some(physical), peer_pd: None },
    );
    Ok(())
}

/// Alias and build a `RegionGrantSpec` for one PCI MMIO register view.
pub fn exec_pci_view(
    ops: &mut impl BootMemOps,
    pd_id: u32,
    slot: u64,
    physical: u64,
    length: u64,
) -> RegionGrantSpec {
    let virtual_base = ops.alias(pd_id, physical, length, true, true);
    RegionGrantSpec {
        region_id: pci_region_id(pd_id, slot),
        virtual_base,
        length,
        rights: RW,
        dma_base: None,
        peer_pd: None,
    }
}

/// Plan a BAR lease, check page exclusivity for sub-page BARs, and alias its MMIO register view.
#[allow(clippy::too_many_arguments)]
pub fn exec_bar_lease(
    ops: &mut impl BootMemOps,
    pd_id: u32,
    slot: u64,
    physical: u64,
    actual_length: u64,
    end: u64,
    max: u64,
    page_exclusive: impl FnOnce(u64) -> bool,
    on_shared_page: impl FnOnce(),
) -> Option<(RegionGrantSpec, (u32, u32))> {
    let (map_phys, map_len, window) =
        resolve_bar_lease(physical, actual_length, end, max, page_exclusive, on_shared_page)?;
    Some((exec_pci_view(ops, pd_id, slot, map_phys, map_len), window))
}

/// Compute the 2 MiB span addresses covering `[va, va + length)` for `empty_view`.
pub fn for_each_empty_span(va: u64, length: u64, span: u64, mut f: impl FnMut(u64)) {
    for at in (va & !(span - 1)..va + length).step_by(span as usize) {
        f(at.max(va));
    }
}

/// Copy an AMD VBIOS image into backed frames and grant it read-only.
pub fn exec_amd_vbios(
    ops: &mut impl BootMemOps, pd_id: u32, image: &[u8], slot: u64, region_id: u32,
) -> Result<(), &'static str> {
    let length = (image.len() as u64).next_multiple_of(PAGE_SIZE);
    let physical = ops.try_backing(length).ok_or("no_memory")?;
    ops.write_frames(physical, image);
    let virtual_base = ops.alias(pd_id, physical, length, false, false);
    ops.grant_region(
        pd_id,
        slot,
        RegionGrantSpec { region_id, virtual_base, length, rights: RO, dma_base: None, peer_pd: None },
    );
    Ok(())
}

/// Validate Intel cAVS HDA DSP prerequisites before probing BAR4.
pub fn validate_hda_dsp_prereqs(is_cavs: bool, bar0_bytes: u64, hda_bytes: u64, slot_held: bool) -> Result<(), &'static str> {
    if !is_cavs { return Err("not_cavs"); }
    if bar0_bytes < hda_bytes { return Err("bar0_short"); }
    if slot_held { return Err("slot_held"); }
    Ok(())
}

/// Validate Intel cAVS HDA DSP prerequisites, probe BAR4, alias registers, and grant DSP DMA.
#[allow(clippy::too_many_arguments)]
pub fn exec_hda_dsp(
    ops: &mut impl BootMemOps,
    pd_id: u32,
    is_cavs: bool,
    bar0_bytes: u64,
    hda_bytes: u64,
    reg_slot: u64,
    reg_region: u32,
    reg_bytes: u64,
    dma_slot: u64,
    dma_region: u32,
    dma_bytes: u64,
    probe_bar4: impl FnOnce() -> Option<(u64, u64)>,
) -> Result<u64, &'static str> {
    validate_hda_dsp_prereqs(is_cavs, bar0_bytes, hda_bytes, ops.has_cap(pd_id, reg_slot))?;
    let (physical, actual) = probe_bar4().ok_or("bar4")?;
    if actual < reg_bytes { return Err("bar4_short"); }
    let virtual_base = ops.alias(pd_id, physical, reg_bytes, true, true);
    ops.grant_region(
        pd_id,
        reg_slot,
        RegionGrantSpec { region_id: reg_region, virtual_base, length: reg_bytes, rights: RW, dma_base: None, peer_pd: None },
    );
    exec_dma(ops, pd_id, dma_slot, dma_region, dma_bytes);
    Ok(physical)
}

/// Validate paging genesis domain IDs: non-zero, distinct pager and clients.
pub fn validate_paging_domains(pager_pd: u32, client_pds: [u32; CLIENTS]) -> Result<(), &'static str> {
    if pager_pd == 0 || client_pds[0] == client_pds[1] { return Err("PAGING_BOOT_DOMAINS"); }
    for client_pd in client_pds {
        if client_pd == 0 || client_pd == pager_pd { return Err("PAGING_BOOT_DOMAINS"); }
    }
    Ok(())
}

/// Validate paging genesis PKU keys: every client has a distinct key different from the pager.
pub fn validate_paging_pkeys(pager_pkey: u8, client_pkeys: [u8; CLIENTS]) -> Result<(), &'static str> {
    for (index, pkey) in client_pkeys.into_iter().enumerate() {
        if pkey == pager_pkey || client_pkeys[..index].contains(&pkey) { return Err("PAGING_BOOT_PKEY_ALIAS"); }
    }
    Ok(())
}

/// Output of `exec_paging_genesis` ready for Ring-0 capability grants and paging initialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagingGenesisPlan {
    pub physical: u64,
    pub pool: FramePoolGrant,
    pub mappings: [PagerMappingGrant; CLIENTS],
    pub regions: [DemandRegionGrant; CLIENTS],
    pub pkeys: [u8; CLIENTS],
    pub leaves: [[u64; PAGES]; CLIENTS],
}

/// Construct immutable paging genesis grants for the pager pool and client demand arenas.
pub fn build_paging_grants(
    pool_va: u64,
    target_vas: [u64; CLIENTS],
    client_pds: [u32; CLIENTS],
    rights: u8,
) -> (FramePoolGrant, [PagerMappingGrant; CLIENTS], [DemandRegionGrant; CLIENTS]) {
    let length = PAGE * PAGES as u64;
    let pool = FramePoolGrant { pool_id: 1, base_va: pool_va, length };
    let mut mappings = [PagerMappingGrant { range_id: 0, pool_id: 1, target_pd: 0, base_va: 0, length, rights, quota: 4 }; CLIENTS];
    let mut regions = [DemandRegionGrant { range_id: 0, base_va: 0, length, rights }; CLIENTS];
    for i in 0..CLIENTS {
        let range_id = i as u32 + 1;
        mappings[i] = PagerMappingGrant { range_id, pool_id: 1, target_pd: client_pds[i], base_va: target_vas[i], length, rights, quota: 4 };
        regions[i] = DemandRegionGrant { range_id, base_va: target_vas[i], length, rights };
    }
    (pool, mappings, regions)
}

/// Validate paging domains/keys, allocate pool backing, precreate and unmap client leaves,
/// check slot occupancy, and return the immutable grants for Ring-0 capability installation.
pub fn exec_paging_genesis(
    ops: &mut impl BootMemOps,
    pager_pd: u32,
    client_pds: [u32; CLIENTS],
    map_slots: [u64; CLIENTS],
    demand_slot: u64,
    pool_slot: u64,
    mut unmap_and_leaf: impl FnMut(u64) -> (u64, u64),
) -> Result<PagingGenesisPlan, &'static str> {
    validate_paging_domains(pager_pd, client_pds)?;
    let pager_pkey = ops.pkey(pager_pd).ok_or("PAGING_BOOT_PAGER_MISSING")?;
    let mut pkeys = [0u8; CLIENTS];
    for (index, client_pd) in client_pds.into_iter().enumerate() {
        pkeys[index] = ops.pkey(client_pd).ok_or("PAGING_BOOT_CLIENT_MISSING")?;
    }
    validate_paging_pkeys(pager_pkey, pkeys)?;
    let length = PAGE * PAGES as u64;
    let physical = ops.backing(length);
    let pool_va = ops.alias(pager_pd, physical, length, true, false);
    let mut target_vas = [0u64; CLIENTS];
    let mut leaves = [[0u64; PAGES]; CLIENTS];
    for (index, client_pd) in client_pds.into_iter().enumerate() {
        let target_va = ops.alias(client_pd, physical, length, true, false);
        target_vas[index] = target_va;
        for (page_index, leaf) in leaves[index].iter_mut().enumerate() {
            let (leaf_addr, leaf_val) = unmap_and_leaf(target_va + page_index as u64 * PAGE);
            if leaf_val != 0 { return Err("PAGING_BOOT_LEAF_PRESENT"); }
            *leaf = leaf_addr;
        }
        if ops.has_cap(pager_pd, map_slots[index]) || ops.has_cap(client_pd, demand_slot) {
            return Err("PAGING_BOOT_SLOT_OCCUPIED");
        }
    }
    if ops.has_cap(pager_pd, pool_slot) { return Err("PAGING_BOOT_SLOT_OCCUPIED"); }
    let (pool, mappings, regions) = build_paging_grants(pool_va, target_vas, client_pds, READ | WRITE);
    Ok(PagingGenesisPlan { physical, pool, mappings, regions, pkeys, leaves })
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::RefCell;
    use std::collections::BTreeMap;

    struct MockBootMem {
        pkeys: BTreeMap<u32, u8>,
        regions: BTreeMap<(u32, u64), RegionGrantSpec>,
        domains: BTreeMap<(u32, u64), u32>,
        next_phys: u64,
        next_va: u64,
        mem: BTreeMap<u64, Vec<u8>>,
        va_to_phys: BTreeMap<u64, (u64, bool, u8)>,
        mmio_u64: BTreeMap<u64, u64>,
        mmio_u32: BTreeMap<u64, u32>,
    }

    impl MockBootMem {
        fn new(pds: &[(u32, u8)]) -> Self {
            Self {
                pkeys: pds.iter().copied().collect(),
                regions: BTreeMap::new(),
                domains: BTreeMap::new(),
                next_phys: 0x1000_0000,
                next_va: 0x4000_0000,
                mem: BTreeMap::new(),
                va_to_phys: BTreeMap::new(),
                mmio_u64: BTreeMap::new(),
                mmio_u32: BTreeMap::new(),
            }
        }
    }

    impl BootMemOps for MockBootMem {
        fn has_pd(&self, pd_id: u32) -> bool { self.pkeys.contains_key(&pd_id) }
        fn pkey(&self, pd_id: u32) -> Option<u8> { self.pkeys.get(&pd_id).copied() }
        fn has_cap(&self, pd_id: u32, slot: u64) -> bool {
            self.regions.contains_key(&(pd_id, slot)) || self.domains.contains_key(&(pd_id, slot))
        }
        fn try_backing(&mut self, length: u64) -> Option<u64> {
            let p = self.next_phys;
            self.next_phys += length.next_multiple_of(PAGE_SIZE);
            self.mem.insert(p, vec![0u8; length as usize]);
            Some(p)
        }
        fn alias(&mut self, pd_id: u32, physical: u64, length: u64, writable: bool, _mmio: bool) -> u64 {
            let va = self.next_va;
            self.next_va += length.next_multiple_of(PAGE_SIZE);
            let pkey = self.pkeys[&pd_id];
            self.va_to_phys.insert(va, (physical, writable, pkey));
            va
        }
        fn empty_view(&mut self, pd_id: u32, length: u64) -> u64 { self.alias(pd_id, 0, length, false, false) }
        fn kernel_mmio(&mut self, physical: u64, _length: u64) -> u64 { physical }
        fn grant_region(&mut self, pd_id: u32, slot: u64, spec: RegionGrantSpec) { self.regions.insert((pd_id, slot), spec); }
        fn grant_domain(&mut self, pd_id: u32, slot: u64, target_pd: u32) { self.domains.insert((pd_id, slot), target_pd); }
        fn query_region(&self, pd_id: u32, num: u64, slot: u64, off: u64, len: u64, rights: u64) -> [u64; 5] {
            let Some(g) = self.regions.get(&(pd_id, slot)) else { return DENIED_REPLY };
            if num == QUERY_INFO_SYSCALL {
                return [0, g.length, g.rights as u64, g.peer_pd.unwrap_or(0) as u64, g.region_id as u64];
            }
            if num == QUERY_VIEW_SYSCALL {
                if len == 0 || off.checked_add(len).is_none_or(|e| e > g.length) || rights > u8::MAX as u64 || (rights as u8) & !g.rights != 0 {
                    return DENIED_REPLY;
                }
                return [0, g.virtual_base + off, len, 0, g.region_id as u64];
            }
            DENIED_REPLY
        }
        fn read_leaf(&self, va: u64) -> Option<u64> {
            let (&base, &(phys, writable, pkey)) = self.va_to_phys.range(..=va).next_back()?;
            let off = va - base;
            let bits = if writable { 7u64 } else { 5u64 };
            Some(((phys + off) & LEAF_FRAME_MASK) | bits | (1u64 << 63) | ((pkey as u64) << 59))
        }
        fn read_u64(&self, va: u64) -> u64 {
            let (&base, &(phys, _, _)) = self.va_to_phys.range(..=va).next_back().unwrap();
            let off = (va - base) as usize;
            u64::from_le_bytes(self.mem[&phys][off..off + 8].try_into().unwrap())
        }
        fn read_u32(&self, va: u64) -> u32 { self.mmio_u32.get(&va).copied().unwrap_or(0) }
        fn read_u8(&self, va: u64) -> u8 {
            let (&base, &(phys, _, _)) = self.va_to_phys.range(..=va).next_back().unwrap();
            self.mem[&phys][(va - base) as usize]
        }
        fn write_u64(&mut self, va: u64, val: u64) { self.mmio_u64.insert(va, val); }
        fn write_u32(&mut self, va: u64, val: u32) { self.mmio_u32.insert(va, val); }
        fn write_fill(&mut self, va: u64, val: u8, len: usize) {
            let (&base, &(phys, _, _)) = self.va_to_phys.range(..=va).next_back().unwrap();
            let off = (va - base) as usize;
            self.mem.get_mut(&phys).unwrap()[off..off + len].fill(val);
        }
        fn write_frames(&mut self, physical: u64, bytes: &[u8]) {
            self.mem.get_mut(&physical).unwrap()[..bytes.len()].copy_from_slice(bytes);
        }
    }

    #[test]
    fn backing_order_validates_alignment_and_rounds_up_power_of_two() {
        assert_eq!(backing_order_and_bytes(0), None);
        assert_eq!(backing_order_and_bytes(4095), None);
        assert_eq!(backing_order_and_bytes(4096), Some((0, 4096)));
        assert_eq!(backing_order_and_bytes(12 * 1024), Some((2, 16 * 1024)));
        assert_eq!(backing_order_and_bytes(3 * 1024 * 1024), Some((10, 4 * 1024 * 1024)));
    }

    #[test]
    fn halving_backing_falls_back_to_min_and_fails_below() {
        let mut tried = Vec::new();
        let res = plan_halving_backing(64 * 1024, 16 * 1024, |len| {
            tried.push(len);
            (len == 16 * 1024).then_some(0x2000_0000)
        });
        assert_eq!(res, Some((0x2000_0000, 16 * 1024)));
        assert_eq!(tried, vec![64 * 1024, 32 * 1024, 16 * 1024]);
        assert_eq!(plan_halving_backing(32 * 1024, 16 * 1024, |_| None), None);
    }

    #[test]
    fn module_span_rejects_unaligned_empty_or_underflow() {
        assert_eq!(module_span(0xffff_8000_0010_0000, 5000, 0xffff_8000_0000_0000), Some((0x10_0000, 8192)));
        assert_eq!(module_span(0xffff_8000_0010_0001, 5000, 0xffff_8000_0000_0000), None);
        assert_eq!(module_span(0xffff_8000_0010_0000, 0, 0xffff_8000_0000_0000), None);
        assert_eq!(module_span(0x1000, 4096, 0x2000), None);
    }

    #[test]
    fn gpt_guid_encodes_mixed_endian_fields() {
        let guid = encode_gpt_guid(0x11223344, 0x5566, 0x7788, [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(guid, [0x44, 0x33, 0x22, 0x11, 0x66, 0x55, 0x88, 0x77, 1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn arena_pages_and_region_va_alignment() {
        assert_eq!(arena_pages(65536, 8 << 30), 262_144);
        assert_eq!(arena_pages(65536, 512 << 20), 131_072);
        let span = 2 * 1024 * 1024;
        assert_eq!(align_up_span(0x1000, span), span);
        assert_eq!(region_va_request(4096, false, span), 4096);
        assert_eq!(region_va_request(4096, true, span), (2 * span) as usize);
        assert_eq!(align_region_va(0x1000, true, span), span);
        assert_eq!(align_region_va(0x1000, false, span), 0x1000);
    }

    #[test]
    fn leaf_helpers_and_walk_arena_tables() {
        let rw = 0x0000_0000_1234_5000 | 7 | (1u64 << 63) | (5u64 << 59);
        let ro = 0x0000_0000_1234_5000 | 5 | (1u64 << 63) | (5u64 << 59);
        assert!(leaf_valid_rw_nx_pkey(rw, 5));
        assert!(!leaf_valid_rw_nx_pkey(rw, 6));
        assert!(leaf_valid_ro_nx_pkey(ro, 5));
        assert_eq!(leaf_with_frame(rw, 0x9999_0000) & LEAF_FRAME_MASK, 0x9999_0000);
        assert_eq!(next_table_from_entry(0), None);
        assert_eq!(next_table_from_entry(0x5000 | 1 | (1 << 7)), None);
        assert_eq!(next_table_from_entry(0x5000 | 7), Some(0x5000));
        assert_eq!(usb_dma_bytes(1), 2 * 1024 * 1024);
        assert_eq!(usb_dma_bytes(5), 4 * 1024 * 1024);

        let tables: RefCell<BTreeMap<(u64, usize), u64>> = RefCell::new(BTreeMap::new());
        let mut next_frame = 0x2000u64;
        let mut mirrored = Vec::new();
        let ok = walk_arena_tables(
            0x0000_1234_5678_9000,
            true,
            0x1000,
            |t, i| tables.borrow().get(&(t, i)).copied().unwrap_or(0),
            |t, i, v| { tables.borrow_mut().insert((t, i), v); },
            || { let f = next_frame; next_frame += 0x1000; Some(f) },
            |t, i| mirrored.push((t, i)),
        );
        assert_eq!(ok, Some(()));
        assert_eq!(mirrored.len(), 3);
    }

    #[test]
    fn exec_documents_runs_full_genesis_and_selftest_on_mock() {
        let mut ops = MockBootMem::new(&[(1, 1), (2, 2), (3, 3)]);
        let pairs = exec_documents(&mut ops, 1, [2, 3, 0], [100, 101, 102], 50, |i| 200 + i as u32, 4096);
        assert_eq!(pairs, Ok(2));
        assert_eq!(validate_document_clients(1, [2, 2, 0]), Err("BOOT_DOCUMENT_PEER_ALIAS"));
    }

    #[test]
    fn verify_display_frames_and_negative_selftest_on_mock() {
        let mut ops = MockBootMem::new(&[(1, 1), (2, 2), (3, 3)]);
        let phys = ops.backing(8192);
        let va = ops.alias(1, phys, 8192, true, false);
        ops.grant_region(1, 42, RegionGrantSpec { region_id: 99, virtual_base: va, length: 8192, rights: RW, dma_base: None, peer_pd: None });
        assert_eq!(verify_display_frames(&ops, 1, 4, 42, 99, va, 8192, 1), Ok(()));

        exec_dma(&mut ops, 2, 10, 3, 65536);
        ops.grant_domain(3, 20, 2);
        assert_eq!(verify_negative_region_queries(&ops, 2, 3, 10, 20), Ok(15));
    }

    #[test]
    fn exec_sound_rings_bluetooth_uvc_screen_share_amd_fch_and_font_pack_on_mock() {
        let mut ops = MockBootMem::new(&[(1, 1), (2, 2), (3, 3), (4, 4)]);
        exec_sound_rings(&mut ops, 1, [(0, 2), (1, 3), (2, 0)].into_iter(), 3, 50, |k| 100 + k as u64, |k| 200 + k as u32, 4096, 8);
        assert!(ops.has_cap(2, 50) && ops.has_cap(1, 100));

        let mut fw_called = false;
        assert!(exec_bluetooth(
            &mut ops, 2,
            [(1, 1, 10, 4096), (3, 2, 11, 4096), (4, 3, 12, 4096)],
            [(1, 4, 2), (2, 5, 3), (2, 6, 4)],
            || { fw_called = true; },
        ));
        assert!(fw_called && ops.has_cap(1, 4) && ops.has_cap(2, 5) && ops.has_cap(2, 6));

        assert!(exec_usb_uvc(
            &mut ops, 1, 2, 10, 20, 4096, 11,
            BankSpec { writer_pd: 2, writer_slot: 60, client_slot: 61, region_id: 300, bytes: 4096, client_notify_slot: Some(62) },
            [3, 4].into_iter(),
        ));
        assert!(ops.has_cap(1, 11) && ops.has_cap(3, 61) && ops.has_cap(3, 62));

        assert_eq!(
            exec_screen_share(&mut ops, 1, BankSpec { writer_pd: 1, writer_slot: 65, client_slot: 66, region_id: 301, bytes: 4096, client_notify_slot: None }, [3].into_iter()),
            Some(true),
        );
        let mut skipped = Vec::new();
        assert!(exec_amd_fch(&mut ops, 4, &[0xfedc_2000, 0xfedc_3000], 80, |p| p == 0xfedc_2000, |p| skipped.push(p)));
        assert_eq!(skipped, vec![0xfedc_2000]);
        assert!(ops.has_cap(4, 81));

        let phys = ops.backing(4096);
        let n = exec_font_pack(&mut ops, phys, 4096, [1, 2, 2, 4].into_iter(), 70, 400, |_| true, |_| {}, |_| {});
        assert_eq!(n, 3);
    }

    #[test]
    fn exec_intel_scanout_amd_vbios_and_usable_ram_overlap() {
        let mut ops = MockBootMem::new(&[(1, 1)]);
        let plan = exec_intel_scanout(&mut ops, 1, 0xe000_0000, 16 << 20, 3 << 6, 0x0100_0000, 8192, 90, 91).unwrap();
        assert_eq!(plan.pages, 2);
        assert_eq!(ops.mmio_u32.get(&(0xe000_0000 + 0x101008)), Some(&1));
        assert!(ops.has_cap(1, 90));

        assert_eq!(exec_amd_vbios(&mut ops, 1, &[0x55, 0xaa, 1, 2], 92, 93), Ok(()));
        assert!(ops.has_cap(1, 92));

        let entries = [(0u64, 0x10_0000u64, 0x10_0000u64), (1, 0x20_0000, 0x10_0000)];
        assert!(overlaps_usable_ram(0x18_0000, 0x1000, entries.into_iter()));
        assert!(!overlaps_usable_ram(0x20_0000, 0x1000, entries.into_iter()));
    }

    #[test]
    fn exec_hda_dsp_and_bar_lease_and_lease_command_validators() {
        let mut ops = MockBootMem::new(&[(4, 4)]);
        assert_eq!(
            exec_hda_dsp(&mut ops, 4, true, 4096, 4096, 10, 11, 8192, 12, 13, 4096, || Some((0xf000_0000, 16384))),
            Ok(0xf000_0000),
        );
        assert!(ops.has_cap(4, 10) && ops.has_cap(4, 12));
        assert_eq!(
            exec_hda_dsp(&mut ops, 4, true, 4096, 4096, 10, 11, 8192, 12, 13, 4096, || Some((0xf000_0000, 16384))),
            Err("slot_held"),
        );
        let mut shared = false;
        assert_eq!(resolve_bar_lease(0xf000_1200, 256, 128, 65536, |_| false, || { shared = true; }), None);
        assert!(shared);
        assert_eq!(resolve_bar_lease(0xf000_1200, 256, 128, 65536, |_| true, || {}), Some((0xf000_1000, 4096, (0x200, 256))));
        let rid = pci_region_id(4, 9);
        assert_eq!(validate_lease_command_view(4, 9, rid, RW, false, false, true), Ok(()));
        assert_eq!(validate_lease_command_view(4, 9, rid, RW, false, false, false), Err("BOOT_COMMAND_SUBJECT"));
    }

    #[test]
    fn exec_paging_genesis_builds_grants_and_rejects_bad_domains_or_pkeys() {
        let mut ops = MockBootMem::new(&[(1, 1), (2, 2), (3, 3)]);
        let res = exec_paging_genesis(&mut ops, 1, [2, 3], [10, 11], 12, 13, |va| (va + 8, 0)).unwrap();
        assert_eq!(res.pkeys, [2, 3]);
        assert_eq!(res.mappings[0].target_pd, 2);
        assert_eq!(res.mappings[1].range_id, 2);
        assert_eq!(exec_paging_genesis(&mut ops, 1, [2, 3], [10, 11], 12, 13, |va| (va, 1)), Err("PAGING_BOOT_LEAF_PRESENT"));
    }

    #[test]
    fn pci_command_negative_and_copy_window_helpers() {
        let denied = verify_pci_command_negative(
            5, 6, 99, true,
            |_, _, _, _, _| [99, 0, 0, 0, 0],
            |_, _, _, _, _| [99, 0, 0, 0, 0],
        );
        assert_eq!(denied, Ok(9));

        let mut frames = Vec::new();
        let mut rewrites = Vec::new();
        let mut next = 0x5000u64;
        let res = exec_program_image_remap(
            0x8000_0000, 5000,
            || { let f = next; next += 0x1000; Some(f) },
            |f| frames.push(f),
            |va, f| rewrites.push((va, f)),
            |_| {},
        );
        assert_eq!(res, Some((2, 3192)));
        assert_eq!(frames, vec![0x5000, 0x6000]);
        let mut given = Vec::new();
        exec_copy_window_restore(0x8000_0000, 0x1000_0000, &frames, |_, _| {}, |_| {}, |f| given.push(f));
        assert_eq!(given, frames);
    }

    #[test]
    fn exec_boot_facts_core_init_uiir_and_display_frames_on_mock() {
        let mut ops = MockBootMem::new(&[(1, 1), (2, 2), (3, 3), (4, 4), (5, 5)]);
        exec_boot_facts(&mut ops, 5, 70, 71, Some(([0xab; 16], [0xcd; 80])));
        assert!(ops.has_cap(5, 70));

        let mut reserved = false;
        exec_core_init(
            &mut ops,
            &[(3, 1, 1, 8192), (4, 1, 2, 4096), (1, 1, 3, 4096)],
            &[PairSpec::same_slot(5, 1, 2, 4, 4096, true)],
            &[PairSpec::same_slot(1, 2, 3, 5, 4096, false)],
            || { reserved = true; },
        );
        assert!(reserved && ops.has_cap(3, 1) && ops.has_cap(2, 3));

        assert!(exec_uiir(&mut ops, 1, 2, 20, 21, 30, 31, 4096, 4096));
        assert!(ops.has_cap(1, 20) && ops.has_cap(2, 21));

        let mut checked_va = 0;
        assert_eq!(
            exec_display_frames(&mut ops, 2, 6, 40, 41, 8192, |va| { checked_va = va; }),
            Ok(()),
        );
        assert_ne!(checked_va, 0);
    }
}
