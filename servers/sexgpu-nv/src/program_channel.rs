// SPDX-License-Identifier: GPL-3.0-only
//! Per-program GPU address spaces and GR channels (NVK queue shape).
//!
//! Each program slot gets what Nouveau gives every VMM
//! (`r535_mmu_promote_vmm`): its own RM client tree, its own VAS from local
//! page tables, and its own C56F channel with the x17 R535 NVK queue
//! objects (C7B5, 902D, C797, A140, then C7C0). Every step is the one the
//! single fixture child proved on the x17 (graphics_fresh_vas.rs); only the
//! identities (client, CHID, USERD key) and backing come from the slot.
//!
//! Proof (feature `diagnostic-nvk-program-channels`): open programs 0 and 1,
//! run a fenced control on program 0, tear program 0 down completely (STOP,
//! object FREEs, channel, VAS, root) and return its slot, then run a 3D
//! (C797 report semaphore) control on program 1's channel, which must not
//! notice program 0 going away.

#[cfg_attr(not(feature = "diagnostic-nvk-program-channels"), allow(unused_imports))]
use sex_gpu_nv::{
    channel::{HostChannelReservation, HostCopyChannels},
    chip::Chip,
    fifo::GrRoute,
    gr_channel_context::ChannelContextOwner,
    gr_child_dma::{ChildDma, LANE_RING_PAGES},
    display_vram::GrVramReservation,
    gr_golden::GoldenContext,
    graphics_offscreen::GraphicsObjectReceipt,
    gr_vm::{self, MappedExtent, R535LocalImage},
    pte::Access,
    program_slot::{ProgramSlot, COUNT},
    r535_vas::{self, R535Vas},
    rm::{self, FreeReply, Session, StaticInfo},
    rm_tree::{self, RmTree},
    Dma, Error, Mmio,
};
use sex_pdx::serial_record as log;
#[cfg(feature = "diagnostic-nvk-program-wait")]
use sex_gpu_nv::pte::Aperture;

use super::{
    compute_child::{command_spans, log_allocation_reply, reserve_route_for, CONTEXT_VA},
    graphics_fresh_vas::{
        read, stage_pages, stop_fresh_gr_channel, GOLDEN_CHANNEL,
    },
    vtd_guard::{self, check_events, lane_events, GuardClock},
    Bar0,
};
#[cfg(feature = "diagnostic-nvk-program-channels")]
use super::graphics_fresh_vas::{stop, stop_control, wait_fresh_control};
#[cfg(feature = "diagnostic-nvk-program-channels")]
use super::{graphics_smoke, park};

const LABEL: &str = "[nvidia.nvk.program]";
/// Program slots served besides program 1 (slots 2..): one Vulkan program per slot.
#[cfg(all(feature = "diagnostic-nvk-program-channels", feature = "nvk-program-service"))]
const EXTRA_LANES: usize = 3;
/// VRAM each lane's programs may allocate (DEVICE_LOCAL heaps), in 64 KiB chunks:
/// 4 GiB on the first lane (Fernbank with ray tracing reached 1.5 GiB on x17 v617;
/// a model's weights for Zebra), 512 MiB on the rest. If the card can't spare 4 GiB
/// the first lane falls back to 2 GiB.
#[cfg(all(feature = "diagnostic-nvk-program-channels", feature = "nvk-program-service"))]
const LANE_VRAM_CHUNKS: [u64; 2] = [65536, 8192];
#[cfg(all(feature = "diagnostic-nvk-program-channels", feature = "nvk-program-service"))]
const LANE0_VRAM_FALLBACK_CHUNKS: u64 = 32768;
/// Page tables of one program lane, in 64 KiB chunks: 32 MiB name 16 GiB of addresses.
/// With 8 MiB Fernbank ran out at 3.7 GiB (x17 v644).
#[cfg(feature = "nvk-program-service")]
const LANE_TABLE_CHUNKS: u64 = 512;
/// Every engine the NVK queue objects on a program channel serve.
#[cfg(feature = "nvk-program-service")]
const PROGRAM_ENGINES: u64 = {
    use sex_pdx::nvidia_gpu::v3;
    v3::ENGINE_COPY | v3::ENGINE_2D | v3::ENGINE_3D | v3::ENGINE_M2MF | v3::ENGINE_COMPUTE
};
const PAGE: usize = 4096;
const IMAGE_BYTES: usize = gr_vm::TABLE_PAGES * PAGE;
const COMPUTE_OBJECT: u32 = 0xbeff_00c0;
/// Shared sync page, in the command pages' 2 MiB window, above them.
#[cfg_attr(not(feature = "diagnostic-nvk-program-wait"), allow(dead_code))]
const SYNC_VA: u64 = 0x0060_8000;

static mut ZERO_PAGE: [u8; PAGE] = [0; PAGE];

/// One open program: everything here stays pinned until `close` proves the
/// channel stopped and RM freed its whole tree.
#[cfg(feature = "diagnostic-nvk-program-channels")]
struct Program<'t, 'g, 'e> {
    slot: ProgramSlot,
    route: GrRoute,
    reservation: HostChannelReservation,
    image: R535LocalImage<'static>,
    vas: R535Vas<'t>,
    owner: ChannelContextOwner<'g, 'e, 'static>,
    object: rm::ComputeObjectReceipt,
    graphics: GraphicsObjectReceipt,
    token: u32,
}

#[cfg(feature = "diagnostic-nvk-program-channels")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind { Compute, Graphics }

#[cfg(feature = "diagnostic-nvk-program-channels")]
#[cfg_attr(any(feature = "diagnostic-nvk-program-wait", feature = "diagnostic-nvk-program-vram",
    feature = "diagnostic-nvk-program-irq", feature = "nvk-program-service"), allow(unreachable_code, unused_variables, unused_mut))]
pub(super) fn proof(
    session: &mut Session<'_, '_>, bar0: &mut Bar0, chip: Chip, info: &StaticInfo,
    golden: &GoldenContext<'_>, tail: Dma<'static>, channels: &mut HostCopyChannels,
) -> ! {
    let baseline = vtd_guard::establish_baseline(session, bar0, LABEL)
        .unwrap_or_else(|error| stop(LABEL, "baseline", error));
    if baseline.drained != 0 || baseline.page_zero_reads != 0
        || baseline.unit_overflows != Some(0)
    {
        stop(LABEL, "baseline", Error::Gsp("program channels require zero VT-d faults"));
    }
    let mut clock = GuardClock(baseline, LABEL);
    let slot_a = ProgramSlot::new(0).unwrap();
    let slot_b = ProgramSlot::new(1).unwrap();

    let tree_a = open_tree(slot_a, session, bar0, &mut clock);
    let tables_a = reserve_tables(slot_a, golden);
    // Step 3 (GPU waits): one coherent page both programs map at SYNC_VA,
    // read/write for program 0 (it releases), read-only for program 1.
    #[cfg(feature = "diagnostic-nvk-program-wait")]
    let (sync_page, tail) = {
        let (page, rest) = tail.cpu.split_at_mut(PAGE);
        page.fill(0);
        (Dma::new(page, tail.bus), Dma::new(rest, tail.bus + PAGE as u64))
    };
    #[cfg(feature = "diagnostic-nvk-program-wait")]
    let sync = |access| Some(MappedExtent { gpu_va: SYNC_VA,
        backing: sync_page.bus..sync_page.bus + PAGE as u64,
        aperture: Aperture::CoherentSystem, access, privileged: false });
    #[cfg(not(feature = "diagnostic-nvk-program-wait"))]
    let sync = |_: Access| None;
    let (mut a, tail) = open(slot_a, session, bar0, &mut clock, chip, info, golden,
        &tree_a, &tables_a, tail, channels, sync(Access::ReadWrite));
    let tree_b = open_tree(slot_b, session, bar0, &mut clock);
    let tables_b = reserve_tables(slot_b, golden);
    let (mut b, _tail) = open(slot_b, session, bar0, &mut clock, chip, info, golden,
        &tree_b, &tables_b, tail, channels, sync(Access::ReadOnly));
    log!("{} phase=both_open a_client={:#x} a_chid={} b_client={:#x} b_chid={} vas={:#x} roots={:#x},{:#x}",
        LABEL, slot_a.client(), slot_a.chid(), slot_b.client(), slot_b.chid(),
        r535_vas::VAS_HANDLE, a.image.levels()[0].physical, b.image.levels()[0].physical);

    #[cfg(feature = "diagnostic-nvk-program-wait")]
    wait_proof(&mut a, &mut b, &sync_page, session, bar0, &mut clock, chip);
    #[cfg(feature = "diagnostic-nvk-program-vram")]
    vram_proof(&mut a, &mut b, golden, session, bar0, &mut clock, chip);
    #[cfg(feature = "diagnostic-nvk-program-irq")]
    irq_proof(&mut a, session, bar0, &mut clock, chip, info);
    control(&mut a, session, bar0, &mut clock, chip, Kind::Compute);
    let freed = close(&mut a, session, bar0, &mut clock, chip);
    // RM freed the root and everything below it; nothing borrows tree_a now.
    let Program { image, vas, owner, reservation, .. } = a;
    drop(vas);
    let returned = tree_a.release_program(freed)
        .unwrap_or_else(|(_, error)| stop(LABEL, "release_a", error));
    log!("{} phase=closed slot={} returned=1 chid={} backing=retained",
        LABEL, returned.index(), returned.chid());
    // DMA, VRAM extents and the USERD key stay retained in this one-shot
    // proof; reuse waits for the allocator's verified free path.
    core::hint::black_box((&image, &owner, &reservation, &tables_a));

    let b_chram = b.route.ga104_channel_state(bar0, chip, slot_b.chid())
        .unwrap_or_else(|error| stop(LABEL, "b_chram", error));
    log!("{} phase=b_after_a_close chram={:#010x}", LABEL, b_chram);
    // Program 1's channel serves NVK v3 rings: `run nvkpin` (a program
    // row, routed by BOOT on SWEEP_SLOT) binds its own pinned page into
    // program 1's VAS and EXECs a host semaphore push and a 3D (C797)
    // report semaphore push from it on this channel.
    #[cfg(feature = "nvk-program-service")]
    {
        use sex_pdx::{device, nvidia_gpu as n};
        graphics_smoke::clean_vtd().unwrap_or_else(|error| stop(LABEL, "b_vtd", error));
        // More lanes: each Vulkan program gets a whole program slot of its own
        // (RM client tree, VAS, C56F channel with the NVK queue objects), the
        // same open as program 1. Program 1 is lane 0.
        let extra_slots: [ProgramSlot; EXTRA_LANES] =
            core::array::from_fn(|k| ProgramSlot::new(2 + k as u8).unwrap());
        let extra_trees: [RmTree; EXTRA_LANES] =
            core::array::from_fn(|k| open_tree(extra_slots[k], session, bar0, &mut clock));
        let extra_tables: [GrVramReservation; EXTRA_LANES] =
            core::array::from_fn(|k| reserve_tables(extra_slots[k], golden));
        let mut tail = _tail;
        let mut extras: [Program<'_, '_, '_>; EXTRA_LANES] = core::array::from_fn(|k| {
            let rest = core::mem::replace(&mut tail, Dma::new(&mut [], 0));
            let (p, rest) = open(extra_slots[k], session, bar0, &mut clock, chip, info, golden,
                &extra_trees[k], &extra_tables[k], rest, channels, None);
            tail = rest;
            p
        });
        // Arm the Graphics non-stall MSI vector (proved in irq-run1) for low-latency
        // WaitPoint wakes when the GPU lease provides an MSI vector. Lane 0 owns it;
        // the other lanes wait on their release words with the timer.
        let nonstall_irq = (|| -> Option<super::nvk_v3_fixture::NonstallIrq> {
            let lease = device::at_slot(n::SLOT)?;
            if lease.vectors == 0 {
                return None;
            }
            let table = session.interrupt_table(bar0, &mut clock, info).ok()?;
            let route = table.graphics_nonstall().ok()?;
            let stale = route.prepare(bar0).ok()?;
            let _ = device::irq_take();
            route.arm(bar0);
            if device::irq_unmask(n::SLOT, 0).is_err() {
                route.quiesce(bar0);
                return None;
            }
            log!(
                "{} phase=b_irq_armed vector={} group={:#x} stale={}",
                LABEL,
                route.vector(),
                route.group(),
                stale as u8
            );
            Some(super::nvk_v3_fixture::NonstallIrq { route, bits: lease.bits() })
        })();
        let epoch = sex_pdx::crash_log::self_epoch().unwrap_or(1);
        let (first, first_backing) = lane(&mut b, 0, bar0, chip, golden, nonstall_irq, epoch);
        // Boxed: one Service is ~145 KiB, so four of them (plus the moves that build
        // them) overflowed sexgpu-nv's 1 MiB stack (v480: page fault 1.1 MiB below the
        // stack top right after b_irq_armed).
        let mut all: [Option<alloc::boxed::Box<super::nvk_v3_fixture::Service<'_>>>; 1 + EXTRA_LANES] =
            core::array::from_fn(|_| None);
        let mut held: [Option<LaneBacking>; 1 + EXTRA_LANES] = core::array::from_fn(|_| None);
        all[0] = Some(first);
        held[0] = Some(first_backing);
        for (k, p) in extras.iter_mut().enumerate() {
            let (service, backing) = lane(p, 1 + k, bar0, chip, golden, None, epoch);
            all[1 + k] = Some(service);
            held[1 + k] = Some(backing);
        }
        log!("{} phase=lanes count={} first_chid={} last_chid={}", LABEL, 1 + EXTRA_LANES,
            slot_b.chid(), extra_slots[EXTRA_LANES - 1].chid());
        core::hint::black_box((&tree_b, &tables_b, &extra_trees, &extra_tables, &held, &tail));
        super::nvk_v3_fixture::serve_lanes(&mut all, session, bar0, &mut clock)
    }
    // The 3D engine on program 1's own channel (the queue's C797 object).
    control(&mut b, session, bar0, &mut clock, chip, Kind::Graphics);
    graphics_smoke::clean_vtd().unwrap_or_else(|error| stop(LABEL, "final_vtd", error));
    log!("{} complete programs=2 a=compute_then_closed b=3d_after_a_close faults=0 backing=retained", LABEL);
    core::hint::black_box((&b, &tree_b, &tables_b));
    park()
}

#[cfg(feature = "diagnostic-nvk-program-channels")]
fn open_tree(slot: ProgramSlot, session: &mut Session<'_, '_>, bar0: &mut Bar0,
    clock: &mut GuardClock) -> RmTree {
    check_events(session, bar0, clock)
        .unwrap_or_else(|error| stop(LABEL, "pre_tree_events", error));
    let mut tree = RmTree::claim_program(slot)
        .unwrap_or_else(|error| stop(LABEL, "claim_tree", error));
    tree.open(session, bar0, clock)
        .unwrap_or_else(|error| stop(LABEL, "rm_tree", error));
    log!("{} phase=rm_tree slot={} client={:#x} correlated=1", LABEL, slot.index(), tree.client());
    tree
}

#[cfg(feature = "diagnostic-nvk-program-channels")]
fn reserve_tables(slot: ProgramSlot, golden: &GoldenContext<'_>) -> GrVramReservation {
    let tables = golden.reserve_child_buffer(IMAGE_BYTES as u64, PAGE as u64)
        .unwrap_or_else(|error| stop(LABEL, "tables", error));
    log!("{} phase=tables slot={} vram={:#x} bytes={}", LABEL, slot.index(),
        tables.extent().addr, IMAGE_BYTES);
    tables
}

#[cfg(feature = "diagnostic-nvk-program-channels")]
#[allow(clippy::too_many_arguments)]
fn open<'t, 'g, 'e>(
    slot: ProgramSlot, session: &mut Session<'_, '_>, bar0: &mut Bar0,
    clock: &mut GuardClock, chip: Chip, info: &StaticInfo,
    golden: &'g GoldenContext<'e>, tree: &'t RmTree, tables: &'t GrVramReservation,
    tail: Dma<'static>, channels: &mut HostCopyChannels, sync: Option<MappedExtent>,
) -> (Program<'t, 'g, 'e>, Dma<'static>) {
    let chid = slot.chid();
    let (route, reservation) = reserve_route_for(session, bar0, clock, chip, info, channels, chid)
        .unwrap_or_else(|error| stop(LABEL, "route", error));
    let geometry = route.ga104_geometry(bar0, chip)
        .unwrap_or_else(|error| stop(LABEL, "geometry", error));
    let chram = geometry.channel_ram + u32::from(chid) * 4;
    let method_bytes = session.copy_fault_method_buffer_size(bar0, clock, info)
        .unwrap_or_else(|error| stop(LABEL, "method_bytes", error));
    let (dma, rest) = ChildDma::reserve(tail, method_bytes)
        .unwrap_or_else(|error| stop(LABEL, "dma", error));
    let commands = command_spans(&dma.command)
        .unwrap_or_else(|error| stop(LABEL, "command_spans", error));

    let requirements = golden.plan().requirements;
    let mut owner = ChannelContextOwner::reserve(golden, requirements, CONTEXT_VA)
        .unwrap_or_else(|error| stop(LABEL, "context", error));
    let scratch = unsafe { &mut *core::ptr::addr_of_mut!(ZERO_PAGE) };
    // Sole PRAMIN user; nothing maps these pages before the VAS is published.
    unsafe { owner.stage_private_memory(bar0, scratch) }
        .unwrap_or_else(|error| stop(LABEL, "private_zero", error));

    let extent = tables.extent();
    let context = &owner.plan().spans;
    let spans: [_; 17] = core::array::from_fn(|index| {
        if index < commands.len() { commands[index].clone() }
        else if index < commands.len() + context.len() { context[index - commands.len()].clone() }
        else { sync.clone().unwrap_or_else(|| commands[0].clone()) }
    });
    let count = if sync.is_some() { 17 } else { 16 };
    let image = gr_vm::stage_r535_local_image(dma.tables.cpu, extent.addr..extent.end(), &spans[..count])
        .unwrap_or_else(|error| stop(LABEL, "table_image", error));
    stage_pages(bar0, &image).unwrap_or_else(|error| stop(LABEL, "table_write", error));

    let mut vas = R535Vas::from_local_image(tree, tables, &image)
        .unwrap_or_else(|error| stop(LABEL, "vas_create", error));
    unsafe {
        vas.stage_with_pre_control(session, bar0, clock, |bar0| {
            image.verify_before_control(|address, page| read(bar0, &image, address, page))
        })
    }.unwrap_or_else(|error| stop(LABEL, "vas_stage", error));
    image.capture_after_control(|address, page| read(bar0, &image, address, page))
        .unwrap_or_else(|error| stop(LABEL, "vas_readback", error));
    check_events(session, bar0, clock)
        .unwrap_or_else(|error| stop(LABEL, "post_vas_events", error));

    unsafe { owner.accept_fresh_vas(tree, &vas, dma.command, dma.channel, &commands) }
        .unwrap_or_else(|error| stop(LABEL, "vas_admit", error));
    if bar0.read(chram) != 0 {
        stop(LABEL, "pre_c56f", Error::Gsp("program GR CHRAM slot changed"));
    }
    let mut reply = None;
    let allocated = unsafe {
        owner.allocate_channel_fresh(session, bar0, clock, &reservation, &route, &mut reply)
    };
    log_allocation_reply(LABEL, reply);
    allocated.unwrap_or_else(|error| stop(LABEL, "c56f_alloc", error));
    quiet(session, bar0, clock, "post_c56f");
    let bound = unsafe { owner.bind_channel_fresh(session, bar0, clock) }
        .unwrap_or_else(|error| stop(LABEL, "bind", error));
    quiet(session, bar0, clock, "post_bind");
    // SAFETY: the bind receipt is this retained owner's; backing stays pinned.
    let scheduled = unsafe { session.schedule_gr_channel(bar0, clock, bound) }
        .unwrap_or_else(|error| stop(LABEL, "schedule", error));
    quiet(session, bar0, clock, "post_schedule");
    unsafe { owner.promote(session, bar0, clock, rm_tree::FRESH_SUBDEVICE, scheduled) }
        .unwrap_or_else(|error| stop(LABEL, "promotion", error));
    quiet(session, bar0, clock, "post_promotion");
    let promoted = owner.promoted_identity()
        .unwrap_or_else(|| stop(LABEL, "promotion_identity", Error::Gsp("program promotion missing")));
    // SAFETY: scheduled and promoted name this live channel in this session.
    let (classes, graphics) = unsafe { session.alloc_queue_objects_with_3d(bar0, clock, scheduled, promoted) }
        .unwrap_or_else(|error| stop(LABEL, "queue_objects", error));
    let object = unsafe { session.alloc_compute_object(bar0, clock, scheduled, promoted, COMPUTE_OBJECT) }
        .unwrap_or_else(|error| stop(LABEL, "c7c0_alloc", error));
    quiet(session, bar0, clock, "post_objects");

    let (get, put) = owner.observe_fresh_compute_userd(&reservation, &route, object)
        .unwrap_or_else(|error| stop(LABEL, "userd", error));
    let before = bar0.read(chram);
    if route.runlist >= 128 || (get, put) != (0, 0)
        || !sex_gpu_nv::fifo::gr_channel_ready(before)
            .unwrap_or_else(|error| stop(LABEL, "pre_token_chram", error))
    {
        stop(LABEL, "pre_token_state", Error::Gsp("program channel not idle and empty"));
    }
    let candidate = (route.runlist << 16) | u32::from(chid);
    let mut trace = rm::WorkSubmitTokenTrace::new(object.client(), object.channel());
    let token = session.channel_work_submit_token_observed(bar0, clock, &mut trace)
        .unwrap_or_else(|error| stop(LABEL, "token", error));
    if token != 0 && token != candidate {
        stop(LABEL, "token_conflict", Error::Gsp("RM token differs from runlist/CHID"));
    }
    quiet(session, bar0, clock, "post_token");
    log!("{} phase=open slot={} client={:#x} vas={:#x} root={:#x} channel={:#x} runlist={} chid={} classes={:x?}+c7c0 token={:#010x} chram={:#010x}",
        LABEL, slot.index(), object.client(), r535_vas::VAS_HANDLE, image.levels()[0].physical,
        object.channel(), route.runlist, chid, classes, token, bar0.read(chram));
    (Program { slot, route, reservation, image, vas, owner, object, graphics, token }, rest)
}

#[cfg(feature = "diagnostic-nvk-program-channels")]
fn control(p: &mut Program<'_, '_, '_>, session: &mut Session<'_, '_>, bar0: &mut Bar0,
    clock: &mut GuardClock, chip: Chip, kind: Kind) {
    let label = if p.slot.index() == 0 { "[nvidia.nvk.program.0]" } else { "[nvidia.nvk.program.1]" };
    check_events(session, bar0, clock)
        .unwrap_or_else(|error| stop(label, "pre_control_events", error));
    // SAFETY: VAS, object, token and reservation all belong to this open
    // program and stay pinned until its verified close.
    let control = match kind {
        Kind::Compute => unsafe { p.owner.submit_fresh_compute_control(
            bar0, chip, &p.vas, &p.reservation, &p.route, p.object, p.token) },
        Kind::Graphics => unsafe { p.owner.submit_fresh_graphics_control(
            bar0, chip, &p.vas, &p.reservation, &p.route, p.graphics, p.token) },
    }.unwrap_or_else(|error| stop_control(label, "publication", error, false));
    let started = sex_pdx::get_ticks();
    wait_fresh_control(label, session, bar0, clock, &control, started, chip, &p.route, p.slot.chid());
    log!("{} complete slot={} chid={} engine={} submission=control_fenced", label, p.slot.index(),
        p.slot.chid(), if kind == Kind::Graphics { "c797" } else { "c7c0" });
}

/// STOP, then FREE compute object, queue peers, channel, VAS and root, each
/// reply correlated. Returns the root FREE reply that releases the slot.
#[cfg(feature = "diagnostic-nvk-program-channels")]
fn close(p: &mut Program<'_, '_, '_>, session: &mut Session<'_, '_>, bar0: &mut Bar0,
    clock: &mut GuardClock, chip: Chip) -> FreeReply {
    let (client, channel, chid) = (p.object.client(), p.object.channel(), p.slot.chid());
    check_events(session, bar0, clock)
        .unwrap_or_else(|error| stop(LABEL, "pre_stop_events", error));
    stop_fresh_gr_channel(session, bar0, clock, client, channel)
        .unwrap_or_else(|error| stop(LABEL, "stop_rpc", error));
    quiet(session, bar0, clock, "post_stop");
    let chram = p.route.ga104_channel_state(bar0, chip, chid)
        .unwrap_or_else(|error| stop(LABEL, "post_stop_chram", error));
    if chram != 0 {
        stop(LABEL, "post_stop_chram", Error::Gsp("program channel did not stop"));
    }
    // Nouveau frees engine objects before their channel. C7B5 has handle 0
    // in the capture, so it goes with the channel FREE (RM frees children
    // with their parent); this is our reading of RM, proven by the replies.
    free(session, bar0, clock, client, p.object.object(), "object_free");
    for handle in rm::QUEUE_PEER_HANDLES.iter().rev().copied().filter(|&h| h != 0) {
        free(session, bar0, clock, client, handle, "peer_free");
    }
    free(session, bar0, clock, client, channel, "channel_free");
    quiet(session, bar0, clock, "post_channel_free");
    if p.vas.attached_identity() != Some((client, r535_vas::VAS_HANDLE)) {
        stop(LABEL, "pre_vas_free", Error::Gsp("program VAS identity changed"));
    }
    free(session, bar0, clock, client, r535_vas::VAS_HANDLE, "vas_free");
    let root = free(session, bar0, clock, client, client, "root_free");
    quiet(session, bar0, clock, "post_root_free");
    let chram = p.route.ga104_channel_state(bar0, chip, chid)
        .unwrap_or_else(|error| stop(LABEL, "post_free_chram", error));
    if chram != 0 {
        stop(LABEL, "post_free_chram", Error::Gsp("program root FREE left the channel active"));
    }
    graphics_smoke::clean_vtd().unwrap_or_else(|error| stop(LABEL, "post_free_vtd", error));
    log!("{} phase=close slot={} client={:#x} channel={:#x} chram={:#010x} freed=object,peers,channel,vas,root",
        LABEL, p.slot.index(), client, channel, chram);
    root
}

#[cfg(feature = "diagnostic-nvk-program-channels")]
fn free(session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock,
    client: u32, object: u32, phase: &str) -> FreeReply {
    let reply = session.free_receipt(bar0, clock, client, object)
        .unwrap_or_else(|error| stop(LABEL, phase, error));
    if reply != (FreeReply::Object { client, object }) {
        stop(LABEL, phase, Error::Gsp("program FREE reply did not identify its handle"));
    }
    check_events(session, bar0, clock).unwrap_or_else(|error| stop(LABEL, phase, error));
    reply
}

#[cfg(feature = "diagnostic-nvk-program-channels")]
fn quiet(session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock, phase: &str) {
    super::graphics_fresh_vas::wait_child_quiet(session, bar0, clock).unwrap_or_else(|error| stop(LABEL, phase, error));
}

/// GPU waits: program 1's channel acquires (>= 1) a word that program 0's
/// channel releases. Program 1 must hold until program 0 runs, then finish.
#[cfg(feature = "diagnostic-nvk-program-wait")]
fn wait_proof(a: &mut Program<'_, '_, '_>, b: &mut Program<'_, '_, '_>, sync: &Dma<'_>,
    session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock, chip: Chip) -> ! {
    use sex_gpu_nv::nvk_queue::push;
    const WAIT: &str = "[nvidia.nvk.wait]";
    let word = || {
        let w = unsafe { core::ptr::read_volatile(sync.cpu.as_ptr().cast::<u32>()) };
        core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
        u32::from_le(w)
    };
    let mut cb = unsafe { b.owner.into_v3_channel(bar0, chip, &b.vas, &b.reservation, &b.route, b.object, b.token) }
        .unwrap_or_else(|error| stop(WAIT, "b_channel", error));
    let acquire = push::acquire(SYNC_VA, 1)
        .unwrap_or_else(|| stop(WAIT, "acquire_words", Error::Gsp("acquire")));
    let done_b = push::release(cb.release_va(), 1)
        .unwrap_or_else(|| stop(WAIT, "release_words", Error::Gsp("release")));
    cb.stage_service(bar0, &acquire).and_then(|()| cb.stage_service(bar0, &done_b))
        .unwrap_or_else(|error| stop(WAIT, "b_stage", error));
    unsafe { cb.publish(bar0) }.unwrap_or_else(|error| stop(WAIT, "b_publish", error));
    log!("{} phase=b_published acquire_va={:#x} point=1 sync={:#x} b_word={:#x}", WAIT, SYNC_VA, word(), cb.release_word());
    // Program 1 must stay blocked while nobody has released the sync word.
    let started = sex_pdx::get_ticks();
    while sex_pdx::get_ticks().wrapping_sub(started) < 300 {
        check_events(session, bar0, clock).unwrap_or_else(|error| stop(WAIT, "held_events", error));
        if cb.release_word() != 0 { stop(WAIT, "held", Error::Gsp("program 1 ran past its acquire")); }
        clock.pause().unwrap_or_else(|error| stop(WAIT, "held_pause", error));
    }
    let chram_b = b.route.ga104_channel_state(bar0, chip, b.slot.chid()).unwrap_or(u32::MAX);
    log!("{} phase=held ms=300 b_word={:#x} sync={:#x} b_chram={:#010x}", WAIT, cb.release_word(), word(), chram_b);

    let mut ca = unsafe { a.owner.into_v3_channel(bar0, chip, &a.vas, &a.reservation, &a.route, a.object, a.token) }
        .unwrap_or_else(|error| stop(WAIT, "a_channel", error));
    let signal = push::release(SYNC_VA, 1)
        .unwrap_or_else(|| stop(WAIT, "signal_words", Error::Gsp("release")));
    let done_a = push::release(ca.release_va(), 1)
        .unwrap_or_else(|| stop(WAIT, "release_words", Error::Gsp("release")));
    ca.stage_service(bar0, &signal).and_then(|()| ca.stage_service(bar0, &done_a))
        .unwrap_or_else(|error| stop(WAIT, "a_stage", error));
    let signalled = sex_pdx::get_ticks();
    unsafe { ca.publish(bar0) }.unwrap_or_else(|error| stop(WAIT, "a_publish", error));
    loop {
        check_events(session, bar0, clock).unwrap_or_else(|error| stop(WAIT, "run_events", error));
        let ms = sex_pdx::get_ticks().wrapping_sub(signalled);
        if cb.release_word() == 1 && ca.release_word() == 1 {
            log!("{} phase=released sync={:#x} a_word=1 b_word=1 ms={}", WAIT, word(), ms);
            break;
        }
        if ms >= 1_000 {
            log!("{} phase=timeout sync={:#x} a_word={:#x} b_word={:#x} a_chram={:#010x} b_chram={:#010x}", WAIT,
                word(), ca.release_word(), cb.release_word(),
                a.route.ga104_channel_state(bar0, chip, a.slot.chid()).unwrap_or(u32::MAX),
                b.route.ga104_channel_state(bar0, chip, b.slot.chid()).unwrap_or(u32::MAX));
            stop(WAIT, "released", Error::Gsp("program 1 did not finish after the release"));
        }
        clock.pause().unwrap_or_else(|error| stop(WAIT, "run_pause", error));
    }
    quiet(session, bar0, clock, "post_wait");
    graphics_smoke::clean_vtd().unwrap_or_else(|error| stop(WAIT, "vtd", error));
    log!("{} complete held_ms=300 b_after_a=1 faults=0 backing=retained", WAIT);
    core::hint::black_box((&ca, &cb));
    park()
}

/// VRAM for programs: a pool from the shared allocator, 64 KiB chunks that
/// are zeroed before a program maps them. Program 1 gets a chunk that holds
/// stale data, it is cleared, mapped at VRAM_VA, and program 1's channel
/// writes into it; then it is unmapped, returned, handed to program 0 and
/// cleared again, so program 1's word must be gone.
#[cfg(feature = "diagnostic-nvk-program-vram")]
fn vram_proof(a: &mut Program<'_, '_, '_>, b: &mut Program<'_, '_, '_>, golden: &GoldenContext<'_>,
    session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock, chip: Chip) -> ! {
    use sex_gpu_nv::{nvk_queue::push, pramin, program_vram::{ProgramVram, CHUNK}, tlb};
    const VRAM: &str = "[nvidia.nvk.vram]";
    const VRAM_VA: u64 = 0x0062_0000;
    const WINDOW: u64 = 1 << 21;
    const STALE: u32 = 0xdead_beef;
    const PAYLOAD: u32 = 0x7a3d_0001;
    let pool = golden.reserve_child_buffer(32 * CHUNK, CHUNK)
        .unwrap_or_else(|error| stop(VRAM, "pool", error));
    let extent = pool.extent();
    let mut vram = ProgramVram::boxed(extent.addr..extent.end())
        .unwrap_or_else(|error| stop(VRAM, "pool_shape", error));
    log!("{} phase=pool vram={:#x} bytes={:#x} chunks={}", VRAM, extent.addr, extent.size, vram.free_chunks());

    // Stale contents, as a previous owner would leave them.
    let dirty = vram.alloc(b.slot, CHUNK).unwrap_or_else(|error| stop(VRAM, "alloc_b", error));
    let stale = [STALE.to_le_bytes(); PAGE / 4].concat();
    let stale: &[u8; PAGE] = stale.as_slice().try_into().unwrap();
    for page in dirty.extent().step_by(PAGE) {
        unsafe { pramin::stage_page(bar0, dirty.extent(), page, stale) }
            .unwrap_or_else(|error| stop(VRAM, "stale", error));
    }
    let started = sex_pdx::get_ticks();
    let alloc = unsafe { dirty.clear(bar0) }.unwrap_or_else(|error| stop(VRAM, "clear_b", error));
    log!("{} phase=cleared slot={} vram={:#x} bytes={:#x} ms={} was={:#x}", VRAM, b.slot.index(),
        alloc.extent().start, CHUNK, sex_pdx::get_ticks().wrapping_sub(started), STALE);

    // Map into program 1's VAS: write the leaves, then invalidate its TLB.
    let local = b.image.local_extent();
    let root = b.image.levels()[0].physical;
    let entry = |va: u64| local.start + (va / WINDOW) * PAGE as u64 + (va % WINDOW) / PAGE as u64 * 8;
    for index in 0..alloc.pages() {
        let leaf = alloc.leaf(index).unwrap_or_else(|| stop(VRAM, "leaf", Error::Gsp("leaf")));
        let old = unsafe { pramin::replace_entry(bar0, local.clone(), entry(VRAM_VA + index * PAGE as u64), leaf) }
            .unwrap_or_else(|error| stop(VRAM, "map", error));
        if old != 0 { stop(VRAM, "map", Error::Gsp("VRAM_VA leaf already in use")); }
    }
    unsafe { tlb::invalidate_new(bar0, clock, root, tlb::Aperture::LocalVram) }
        .unwrap_or_else(|error| stop(VRAM, "tlb", error));
    log!("{} phase=mapped slot={} va={:#x} pages={} root={:#x}", VRAM, b.slot.index(), VRAM_VA, alloc.pages(), root);

    // Program 1's GPU work writes into its VRAM.
    let mut cb = unsafe { b.owner.into_v3_channel(bar0, chip, &b.vas, &b.reservation, &b.route, b.object, b.token) }
        .unwrap_or_else(|error| stop(VRAM, "b_channel", error));
    let write = push::release(VRAM_VA + 0x40, u64::from(PAYLOAD))
        .unwrap_or_else(|| stop(VRAM, "words", Error::Gsp("release")));
    let done = push::release(cb.release_va(), 1)
        .unwrap_or_else(|| stop(VRAM, "words", Error::Gsp("release")));
    cb.stage_service(bar0, &write).and_then(|()| cb.stage_service(bar0, &done))
        .unwrap_or_else(|error| stop(VRAM, "stage", error));
    let submitted = sex_pdx::get_ticks();
    unsafe { cb.publish(bar0) }.unwrap_or_else(|error| stop(VRAM, "publish", error));
    while cb.release_word() != 1 {
        check_events(session, bar0, clock).unwrap_or_else(|error| stop(VRAM, "events", error));
        if sex_pdx::get_ticks().wrapping_sub(submitted) >= 1_000 {
            stop(VRAM, "gpu_write", Error::Gsp("program 1's VRAM write did not finish"));
        }
        clock.pause().unwrap_or_else(|error| stop(VRAM, "pause", error));
    }
    let mut page = [0u8; PAGE];
    let mut check = |bar0: &mut Bar0, range: core::ops::Range<u64>, expect_payload: bool, phase: &str| {
        let mut nonzero = 0;
        let mut first = None;
        for (index, at) in range.clone().step_by(PAGE).enumerate() {
            unsafe { pramin::read_page(bar0, range.clone(), at, &mut page) }
                .unwrap_or_else(|error| stop(VRAM, "readback", error));
            for (w, word) in page.chunks_exact(4).enumerate() {
                let word = u32::from_le_bytes(word.try_into().unwrap());
                if index == 0 && w == 0x10 && expect_payload {
                    if word != PAYLOAD { stop(VRAM, phase, Error::Gsp("payload missing")); }
                } else if word != 0 {
                    nonzero += 1;
                    first.get_or_insert((index, w, word));
                }
            }
        }
        if nonzero != 0 {
            log!("{} phase={} nonzero={} first={:x?}", VRAM, phase, nonzero, first);
            stop(VRAM, phase, Error::Gsp("VRAM not clean"));
        }
    };
    check(bar0, alloc.extent(), true, "gpu_written");
    log!("{} phase=gpu_written va={:#x} word={:#x} rest_zero=1 ms={}", VRAM, VRAM_VA + 0x40, PAYLOAD,
        sex_pdx::get_ticks().wrapping_sub(submitted));

    // Unmap, invalidate, return; the next owner gets it cleared.
    for index in 0..alloc.pages() {
        unsafe { pramin::replace_entry(bar0, local.clone(), entry(VRAM_VA + index * PAGE as u64), 0) }
            .unwrap_or_else(|error| stop(VRAM, "unmap", error));
    }
    unsafe { tlb::invalidate_new(bar0, clock, root, tlb::Aperture::LocalVram) }
        .unwrap_or_else(|error| stop(VRAM, "tlb_unmap", error));
    let returned = vram.free_program(b.slot);
    let again = vram.alloc(a.slot, CHUNK).unwrap_or_else(|error| stop(VRAM, "alloc_a", error));
    let reused = again.extent() == alloc.extent();
    let alloc_a = unsafe { again.clear(bar0) }.unwrap_or_else(|error| stop(VRAM, "clear_a", error));
    check(bar0, alloc_a.extent(), false, "reused_clean");
    log!("{} phase=reused returned={} same_chunk={} slot={} clean=1", VRAM, returned, reused as u8, alloc_a.slot().index());
    quiet(session, bar0, clock, "post_vram");
    graphics_smoke::clean_vtd().unwrap_or_else(|error| stop(VRAM, "vtd", error));
    log!("{} complete clear=1 gpu_write=1 reuse_clean=1 faults=0 backing=retained", VRAM);
    core::hint::black_box((&cb, &pool));
    park()
}

/// Completion interrupts: program 0's channel releases its word and raises
/// the Graphics non-stall vector; sexgpu-nv sleeps until the MSI wakes it,
/// services the VFN leaf (Nouveau order, single-MSI rearm at 0x88704) and
/// sleeps again. PCI delivery stays unmasked across every round, so each
/// round after the first proves the rearm. A last round publishes four
/// releases at once; their interrupts may coalesce, the word may not.
#[cfg(feature = "diagnostic-nvk-program-irq")]
fn irq_proof(a: &mut Program<'_, '_, '_>, session: &mut Session<'_, '_>, bar0: &mut Bar0,
    clock: &mut GuardClock, chip: Chip, info: &StaticInfo) -> ! {
    use sex_gpu_nv::{interrupts::{EngineNonstall, NonstallService}, nvk_queue::push};
    use sex_pdx::{device, nvidia_gpu as n};
    const IRQ: &str = "[nvidia.nvk.irq]";
    const ROUNDS: u32 = 8;
    const BURST: u32 = 4;
    let route: EngineNonstall = session.interrupt_table(bar0, clock, info)
        .and_then(|table| table.graphics_nonstall())
        .unwrap_or_else(|error| stop(IRQ, "route", error));
    let lease = device::at_slot(n::SLOT).unwrap_or_else(|| stop(IRQ, "lease", Error::Gsp("no GPU lease")));
    if lease.vectors == 0 { stop(IRQ, "lease", Error::Gsp("GPU lease has no MSI vector (manifest vectors=0)")); }
    let bits = lease.bits();
    log!("{} phase=route engine=graphics vector={} group={:#x} pci={} vectors={} bits={:#x}", IRQ,
        route.vector(), route.group(), lease.mode.name(), lease.vectors, bits);

    let mut c = unsafe { a.owner.into_v3_channel(bar0, chip, &a.vas, &a.reservation, &a.route, a.object, a.token) }
        .unwrap_or_else(|error| stop(IRQ, "channel", error));
    let stale = route.prepare(bar0).unwrap_or_else(|error| stop(IRQ, "prepare", error));
    let _ = device::irq_take();
    route.arm(bar0);
    if let Err(code) = device::irq_unmask(n::SLOT, 0) {
        route.quiesce(bar0);
        log!("{} phase=unmask refused code={:#x}", IRQ, code);
        stop(IRQ, "unmask", Error::Gsp("cannot unmask the GPU MSI"));
    }
    let fail = |bar0: &mut Bar0, phase: &str, error: Error| -> ! {
        let _ = device::irq_mask(n::SLOT, 0);
        route.quiesce(bar0);
        stop(IRQ, phase, error)
    };
    log!("{} phase=armed stale_cleared={} pci_unmasked=1", IRQ, stale as u8);

    let per_us = super::TSC_PER_US.load(core::sync::atomic::Ordering::Relaxed).max(1);
    let (mut point, mut msis, mut spurious, mut idle_wakes, mut worst_us, mut total_us) = (0u32, 0u32, 0u32, 0u32, 0u64, 0u64);
    for round in 0..=ROUNDS {
        let count = if round == ROUNDS { BURST } else { 1 };
        for _ in 0..count {
            point += 1;
            let words = push::release(c.release_va(), u64::from(point))
                .unwrap_or_else(|| fail(bar0, "words", Error::Gsp("release")));
            c.stage_service(bar0, &words).unwrap_or_else(|error| fail(bar0, "stage", error));
        }
        let started = super::rdtsc();
        let started_ms = sex_pdx::get_ticks();
        unsafe { c.publish(bar0) }.unwrap_or_else(|error| fail(bar0, "publish", error));
        let mut round_msis = 0;
        loop {
            // A long sleep: only the MSI (or the bound) ends it early.
            if sex_pdx::sys_wait_self_ticks(250).is_err() { fail(bar0, "wait", Error::Gsp("timer")); }
            let woke = super::rdtsc();
            let taken = device::irq_take();
            if taken & bits == 0 {
                idle_wakes += 1;
                if sex_pdx::get_ticks().wrapping_sub(started_ms) >= 1_000 {
                    let top = bar0.read(0x00b8_1600);
                    let leaf0 = bar0.read(0x00b8_1000);
                    log!("{} phase=timeout round={} point={} word={:#x} top={:#x} leaf0={:#x} chram={:#010x}", IRQ,
                        round, point, c.release_word(), top, leaf0,
                        a.route.ga104_channel_state(bar0, chip, a.slot.chid()).unwrap_or(u32::MAX));
                    fail(bar0, "msi", Error::Gsp("no completion MSI within 1 s"));
                }
                check_events(session, bar0, clock).unwrap_or_else(|error| fail(bar0, "events", error));
                continue;
            }
            match route.service(bar0).unwrap_or_else(|error| fail(bar0, "service", error)) {
                NonstallService::Completed => { msis += 1; round_msis += 1; }
                NonstallService::Spurious => spurious += 1,
                NonstallService::Unexpected { top, leaves } => {
                    log!("{} phase=unexpected round={} top={:#x} leaves={:#x},{:#x}", IRQ, round, top, leaves[0], leaves[1]);
                    fail(bar0, "service", Error::Gsp("foreign source in the Graphics group"));
                }
            }
            // The interrupt is a hint; the semaphore word is the completion.
            if c.release_word() == point {
                let us = (woke - started) / per_us;
                worst_us = worst_us.max(us);
                total_us += us;
                if round == 0 || round == ROUNDS {
                    log!("{} phase=round n={} releases={} word={} msis={} wake_us={}", IRQ, round, count, point, round_msis, us);
                }
                break;
            }
        }
        check_events(session, bar0, clock).unwrap_or_else(|error| fail(bar0, "events", error));
    }
    let _ = device::irq_mask(n::SLOT, 0);
    route.quiesce(bar0);
    let after = device::irq_take() & bits;
    quiet(session, bar0, clock, "post_irq");
    graphics_smoke::clean_vtd().unwrap_or_else(|error| stop(IRQ, "vtd", error));
    log!("{} complete rounds={} word={} msis={} spurious={} idle_wakes={} wake_us_avg={} wake_us_max={} late_bits={:#x} faults=0",
        IRQ, ROUNDS + 1, c.release_word(), msis, spurious, idle_wakes,
        total_us / u64::from(ROUNDS + 1), worst_us, after);
    core::hint::black_box(&c);
    park()
}

/// VRAM a serving lane keeps reserved for as long as it serves.
#[cfg(all(feature = "diagnostic-nvk-program-channels", feature = "nvk-program-service"))]
struct LaneBacking {
    _page_tables: GrVramReservation,
    _program_vram: GrVramReservation,
}

/// Program `p`'s channel as an NVK v3 service lane: its own VAS page-table pool
/// (16 MiB on lane 0, else 8) and DEVICE_LOCAL pool (4 GiB on lane 0, else 512 MiB),
/// on its own C56F channel.
#[cfg(all(feature = "diagnostic-nvk-program-channels", feature = "nvk-program-service"))]
fn lane<'p>(
    p: &'p mut Program<'_, '_, '_>, index: usize, bar0: &mut Bar0, chip: Chip, golden: &GoldenContext<'_>,
    irq: Option<super::nvk_v3_fixture::NonstallIrq>, epoch: u64,
) -> (alloc::boxed::Box<super::nvk_v3_fixture::Service<'p>>, LaneBacking) {
    use sex_gpu_nv::{program_vram::{ProgramVram, CHUNK}, vas_map::PageTablePool};
    let slot = p.slot;
    let tables = super::nvk_v3_fixture::Tables {
        local: p.image.local_extent(),
        root: p.image.levels()[0].physical,
    };
    let pt_res = golden.reserve_child_buffer(if index == 0 { 256 } else { 128 } * CHUNK, CHUNK)
        .unwrap_or_else(|error| stop(LABEL, "lane_pt_pool", error));
    let pt_ext = pt_res.extent();
    let pt_pool = PageTablePool::boxed(pt_ext.addr..pt_ext.end(), slot)
        .unwrap_or_else(|error| stop(LABEL, "lane_pt_vram", error));
    let vram_res = golden.reserve_child_buffer(LANE_VRAM_CHUNKS[(index > 0) as usize] * CHUNK, CHUNK)
        .or_else(|error| {
            if index != 0 {
                return Err(error);
            }
            log!("{} phase=lane_vram_pool lane=0 wanted_mib={} reason={:?} fallback_mib={}", LABEL,
                LANE_VRAM_CHUNKS[0] * CHUNK >> 20, error, LANE0_VRAM_FALLBACK_CHUNKS * CHUNK >> 20);
            golden.reserve_child_buffer(LANE0_VRAM_FALLBACK_CHUNKS * CHUNK, CHUNK)
        })
        .unwrap_or_else(|error| stop(LABEL, "lane_vram_pool", error));
    log!("{} phase=lane_vram_pool lane={} mib={}", LABEL, index, vram_res.extent().size >> 20);
    let vram_ext = vram_res.extent();
    let vram = alloc::rc::Rc::new(core::cell::RefCell::new(ProgramVram::boxed(vram_ext.addr..vram_ext.end())
        .unwrap_or_else(|error| stop(LABEL, "lane_vram", error))));
    let msi = irq.is_some();
    let channel = unsafe {
        p.owner.into_v3_channel(bar0, chip, &p.vas, &p.reservation, &p.route, p.object, p.token)
    }.unwrap_or_else(|error| stop(LABEL, "lane_v3_channel", error));
    log!("{} phase=b_serving lane={} slot={} chid={} epoch={} engines={:#x} pt_vram={:#x}+{:#x} vram={:#x}+{:#x} msi={}",
        LABEL, index, slot.index(), slot.chid(), epoch, PROGRAM_ENGINES, pt_ext.addr, pt_ext.size,
        vram_ext.addr, vram_ext.size, msi as u8);
    let mut service = super::nvk_v3_fixture::Service::boxed(
        channel, epoch, tables, PROGRAM_ENGINES, Some(pt_pool), irq)
        .on_lane(index);
    service.attach_vram_pool(vram, slot);
    (service, LaneBacking { _page_tables: pt_res, _program_vram: vram_res })
}

/// Boot-once host state needed to open another program-lane generation.
///
/// `golden` is the fixed golden GR context, `info` is the static RM information,
/// and `channels` is the one epoch-wide USERD-key allocator. They are created
/// once by `try_open_v3_service`; per-generation objects are in `OpenedLane`.
#[cfg(feature = "nvk-program-service")]
pub(super) struct V3LaneHost {
    golden: &'static GoldenContext<'static>,
    info: &'static StaticInfo,
    channels: *mut HostCopyChannels,
    dma_tail: Option<Dma<'static>>,
    chip: Chip,
    /// The VRAM pool every lane's programs allocate from.
    vram: Option<super::nvk_v3_fixture::SharedVram>,
    /// Graphics non-stall completion MSI, armed once for all lanes (they share the engine).
    irq: Option<super::nvk_v3_fixture::NonstallIrq>,
    /// Where the lanes' runlist registers and channel states are, for `log_schedule`.
    schedule: Option<(u32, u32)>,
}

/// What the GPU's scheduler says: the runlist's submit, disable and preempt words, the
/// engine's status, and the state word of every lane's channel (bit 1 enabled, 4 and 5
/// faulted, 6 and 7 running, 8 work pending). One line per step of a repair, because on
/// x17 v625 another program's channel never ran again after one.
/// Offsets: Linux 6.13 `nvkm/engine/fifo/ga100.c`; bits: 535.113.01 `dev_runlist.h`.
#[cfg(feature = "nvk-program-service")]
fn log_schedule(schedule: Option<(u32, u32)>, bar0: &mut Bar0, at: &str) {
    let Some((runlist, channels)) = schedule else { return };
    let words = [0x08c, 0x094, 0x098, 0x200].map(|offset| bar0.read(runlist + offset));
    let states: [u32; COUNT as usize - 1] = core::array::from_fn(|k| {
        ProgramSlot::new(k as u8 + 1).map_or(0, |slot| bar0.read(channels + u32::from(slot.chid()) * 4))
    });
    log!("{} phase=schedule at={} submit={:#x} disable={:#x} preempt={:#x} engine={:#x} channels={:x?}",
        LABEL, at, words[0], words[1], words[2], words[3], states);
}

/// Program lanes opened by default: slots 1..=LANES, one channel and address space
/// each (slot 0 stays free). Every program gets one of its own; one more is told BUSY.
/// The last slot is the service's own lane, which clears free video memory. With the
/// desktop compositor (`organza-service`) the slot before it is the desktop's.
#[cfg(feature = "nvk-program-service")]
const LANES: usize = super::nvk_v3_fixture::MAX_LANES - 1 - cfg!(feature = "organza-service") as usize;
#[cfg(feature = "nvk-program-service")]
const WASHER: usize = super::nvk_v3_fixture::MAX_LANES - 1;
/// Events are watched this long after each step of opening or freeing one lane. The
/// first lane keeps the full QUIET_MS; the others repeat steps it has just proven.
#[cfg(feature = "nvk-program-service")]
const LANE_QUIET_MS: u64 = 5;
/// `NVA06F_CTRL_CMD_STOP_CHANNEL` (535.113.01 `ctrla06fgpfifo.h`).
#[cfg(feature = "nvk-program-service")]
const STOP_CHANNEL: u32 = 0xa06f_0112;
/// `NV906F_CTRL_CMD_RESET_CHANNEL` (535.113.01 `ctrl906f.h`): engine, subdevice, reason.
#[cfg(feature = "nvk-program-service")]
const RESET_CHANNEL: u32 = 0x906f_0102;
/// `NV2080_ENGINE_TYPE_GRAPHICS`.
#[cfg(feature = "nvk-program-service")]
const ENGINE_GRAPHICS: u32 = 1;

#[cfg(feature = "nvk-program-service")]
fn lane_quiet(session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock,
    slot: Option<ProgramSlot>, ms: u64)
    -> Result<(), Error> {
    let started = sex_pdx::get_ticks();
    loop {
        // Another lane's fault waits for the serve loop and fails nothing here.
        lane_events(session, bar0, clock, slot)?;
        if sex_pdx::get_ticks().wrapping_sub(started) >= ms {
            return Ok(());
        }
        clock.pause_for(1)?;
    }
}

/// Lets the GPU take this channel off the engine between two thread groups of a compute
/// dispatch (CTA) instead of only when the whole dispatch is done, the default. On x17 v627
/// and v628 GSP-RM's recovery from another channel's fault left the engine stuck on Fernbank,
/// whose ray tracing dispatches take tens of ms, while Doom's short ones went on 5 of 5
/// times. GUESS: the recovery does not get a long dispatch off the engine in time. A refusal
/// costs only that.
#[cfg(feature = "nvk-program-service")]
fn preempt_between_groups(session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock,
    client: u32, channel: u32, slot: ProgramSlot) {
    /// `NV2080_CTRL_CMD_GR_SET_CTXSW_PREEMPTION_MODE` (535.113.01 `ctrl2080gr.h`).
    const SET_PREEMPTION_MODE: u32 = 0x2080_1210;
    /// Only the compute mode is given (bit 0); graphics keeps its own.
    const COMPUTE_ONLY: u32 = 1;
    const COMPUTE_CTA: u32 = 1;
    // flags, hChannel, gfxpPreemptMode, cilpPreemptMode, then 16 bytes of route: none.
    let mut params = [0u8; 32];
    params[0..4].copy_from_slice(&COMPUTE_ONLY.to_le_bytes());
    params[4..8].copy_from_slice(&channel.to_le_bytes());
    params[12..16].copy_from_slice(&COMPUTE_CTA.to_le_bytes());
    let set = session.control(bar0, clock, client, rm_tree::FRESH_SUBDEVICE, SET_PREEMPTION_MODE, &params).map(|_| ());
    log!("{} phase=preempt_mode slot={} compute=cta result={:?}", LABEL, slot.index(), set);
}

/// What the graphics engine's context switcher is doing, for a lane that stands still.
/// Offsets: Linux 6.13 nouveau `gf100.c` and `ctxgf100.c` (PGRAPH and FECS), reads only.
#[cfg(feature = "nvk-program-service")]
fn log_engine(bar0: &mut Bar0, at: &str) {
    let engine = [0x40_0100u32, 0x40_0108, 0x40_0700].map(|register| bar0.read(register));
    let switcher = [0x40_9b00u32, 0x40_9b04, 0x40_9c18].map(|register| bar0.read(register));
    let mailboxes: [u32; 8] = core::array::from_fn(|k| bar0.read(0x40_9800 + k as u32 * 4));
    log!("{} phase=engine at={} intr_trap_status={:x?} fecs_now_next_intr={:x?} fecs_mailboxes={:x?}",
        LABEL, at, engine, switcher, mailboxes);
}

/// Waits until GSP-RM has finished its own recovery from a fault: the runlist is switched
/// on again and no preempt or submit is pending, for `CALM_MS` on end. It goes on after
/// `LIMIT_MS` all the same, since only freeing the channel is left to try.
#[cfg(feature = "nvk-program-service")]
fn wait_recovered(schedule: Option<(u32, u32)>, session: &mut Session<'_, '_>, bar0: &mut Bar0,
    clock: &mut GuardClock, slot: Option<ProgramSlot>) -> Result<(), Error> {
    const CALM_MS: u64 = 3;
    const LIMIT_MS: u64 = 2_000;
    let Some((runlist, _)) = schedule else { return Ok(()) };
    let started = sex_pdx::get_ticks();
    let mut calm_since = None;
    loop {
        lane_events(session, bar0, clock, slot)?;
        let now = sex_pdx::get_ticks();
        // Offsets and bits: Linux 6.13 `ga100.c` (0x8c bit 15, 0x94 bit 0, 0x98 bit 20). GUESS:
        // bit 21 is the pending preempt of a whole runlist; it was set in v627's bad case.
        let busy = bar0.read(runlist + 0x08c) & 1 << 15 != 0
            || bar0.read(runlist + 0x094) & 1 != 0
            || bar0.read(runlist + 0x098) & 3 << 20 != 0;
        let calm = if busy { calm_since = None; 0 } else { now.wrapping_sub(*calm_since.get_or_insert(now)) };
        let waited = now.wrapping_sub(started);
        if calm >= CALM_MS || waited >= LIMIT_MS {
            log!("{} phase=lane_recovery calm={} ms={}", LABEL, (calm >= CALM_MS) as u8, waited);
            return Ok(());
        }
        clock.pause_for(1)?;
    }
}

/// The GPU's L2 cache writes back what batches wrote to CPU memory, then forgets that memory.
/// Afterwards the pages can go to another program, or to a mapping that must not be cached.
/// `NV_UFLUSH_L2_FLUSH_DIRTY` and `NV_VIRTUAL_FUNCTION_PRIV_L2_SYSMEM_INVALIDATE`
/// (535.113.01 `kmemsysDoCacheOp_GM107`, `kmemsysWriteL2SysmemInvalidateReg_TU102`); bits 0
/// and 1 stay set until each is done.
#[cfg(feature = "nvk-program-service")]
pub(super) fn empty_l2(bar0: &mut Bar0, clock: &mut GuardClock) -> Result<(), Error> {
    const FLUSH_DIRTY: u32 = 0x07_0010;
    const SYSMEM_INVALIDATE: u32 = 0xb8_0f00;
    const LIMIT_MS: u64 = 100;
    /// Reads before the first pause: it is usually done within microseconds.
    const QUICK_READS: u32 = 256;
    for register in [FLUSH_DIRTY, SYSMEM_INVALIDATE] {
        bar0.write(register, 1);
        let started = sex_pdx::get_ticks();
        let mut reads = 0u32;
        while bar0.read(register) & 3 != 0 {
            reads += 1;
            if reads < QUICK_READS {
                continue;
            }
            if sex_pdx::get_ticks().wrapping_sub(started) > LIMIT_MS {
                return Err(Error::Gsp("the L2 cache did not empty"));
            }
            clock.pause_for(1)?;
        }
    }
    Ok(())
}

/// Why a lane's channel is taken down.
#[cfg(feature = "nvk-program-service")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Teardown {
    /// GSP-RM reported its fault and is taking the channel off the engine.
    Faulted,
    /// It runs: it must be stopped first.
    Running,
    /// It stands still without a fault: the engine is reset with it.
    Stuck,
}

#[cfg(feature = "nvk-program-service")]
type Owner = ChannelContextOwner<'static, 'static, 'static>;

/// What a lane reserves once and gives to every channel it opens, so that a rebuild
/// takes no more VRAM or DMA (x17: a build that did ran out after 44 rebuilds).
#[cfg(feature = "nvk-program-service")]
struct LaneMemory {
    tables: &'static GrVramReservation,
    page_tables: core::ops::Range<u64>,
    /// MAIN and PATCH; the open channel's owner holds them meanwhile.
    private: Option<[GrVramReservation; 2]>,
    dma: *mut [u8],
    dma_bus: u64,
    method_bytes: u32,
}

#[cfg(feature = "nvk-program-service")]
impl LaneMemory {
    fn reserve(host: &mut V3LaneHost, table_chunks: u64, session: &mut Session<'_, '_>, bar0: &mut Bar0,
        clock: &mut GuardClock) -> Result<Self, Error> {
        use sex_gpu_nv::program_vram::CHUNK;
        let golden = host.golden;
        let method_bytes = session.copy_fault_method_buffer_size(bar0, clock, host.info)?;
        let need = ChildDma::bytes_with_ring(method_bytes, LANE_RING_PAGES)?;
        let tail = host.dma_tail.take().ok_or(Error::Gsp("no DMA left for this lane"))?;
        let (have, bus) = (tail.len(), tail.bus);
        if need > have {
            host.dma_tail = Some(tail);
            return Err(Error::BufferTooSmall { need, have });
        }
        let (block, rest) = tail.cpu.split_at_mut(need);
        host.dma_tail = Some(Dma::new(rest, bus + need as u64));
        let tables = golden.reserve_child_buffer(IMAGE_BYTES as u64, PAGE as u64)?;
        let page_tables = golden.reserve_child_buffer(table_chunks * CHUNK, CHUNK)?.extent();
        Ok(Self {
            tables: alloc::boxed::Box::leak(alloc::boxed::Box::new(tables)),
            page_tables: page_tables.addr..page_tables.end(),
            private: Some(Owner::reserve_private(golden, golden.plan().requirements)?),
            dma: block,
            dma_bus: bus,
            method_bytes,
        })
    }
}

/// Everything opened for one program lane generation. `tree` is the owning
/// `RmTree` claim; the VAS no longer borrows it, so the same object can be
/// consumed by `release_program` after verified teardown.
#[cfg(feature = "nvk-program-service")]
struct OpenedLane {
    service: alloc::boxed::Box<super::nvk_v3_fixture::Service<'static>>,
    client: u32,
    channel: u32,
    object: u32,
    vas_attached: bool,
    tree: RmTree,
    reservation: HostChannelReservation,
    /// Borrowed by `service`, from `Box::into_raw`.
    owner: *mut Owner,
}

/// Live production NVK v3 runtime initialized inside `release_when_asked` /
/// `serve_until_release` when `nvk-program-service` is active.
#[cfg(feature = "nvk-program-service")]
pub(super) struct LiveNvkV3<'a> {
    lanes: alloc::vec::Vec<Lane<'a>>,
    /// Clears free video memory. None: allocations are cleared through PRAMIN.
    washer: Option<Lane<'a>>,
    /// The desktop compositor's own lane.
    #[cfg(feature = "organza-service")]
    desktop: Option<Lane<'a>>,
    #[cfg(feature = "organza-service")]
    shares: sex_gpu_nv::desktop_share::Shares,
    pub clock: GuardClock,
    host: V3LaneHost,
    /// A page fault was announced at this tick; the notice naming its lane is due.
    fault_due: Option<u64>,
    global_said: bool,
}

/// One program lane: a GPU channel with its own address space, ring, fences and client
/// table. A fault on it is its own programs' problem only.
#[cfg(feature = "nvk-program-service")]
struct Lane<'a> {
    service: alloc::boxed::Box<super::nvk_v3_fixture::Service<'a>>,
    client: u32,
    channel: u32,
    object: u32,
    vas_attached: bool,
    slot: ProgramSlot,
    generation: u64,
    tree: Option<RmTree>,
    reservation: HostChannelReservation,
    owner: *mut Owner,
    memory: LaneMemory,
    /// Interleave level its channel was last given; RM opens every channel at medium.
    level: u32,
    state: LaneState,
    stall_said: bool,
}

#[cfg(feature = "nvk-program-service")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LaneState {
    Live,
    /// Faulted, channel freed; opened again once its last program has left.
    Stopped,
    /// Its channel could not be freed or opened again. Not used until the GPU restarts.
    Retired,
}

#[cfg(feature = "nvk-program-service")]
fn free_lane_object(session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock,
    client: u32, handle: u32, what: &str) -> Result<(), Error> {
    let reply = session.free_receipt(bar0, clock, client, handle)?;
    if reply != (FreeReply::Object { client, object: handle }) {
        return Err(Error::Gsp("lane teardown FREE reply did not identify its handle"));
    }
    let _ = what;
    Ok(())
}

#[cfg(feature = "nvk-program-service")]
impl<'a> Lane<'a> {
    fn new(opened: OpenedLane, memory: LaneMemory, slot: ProgramSlot, generation: u64) -> Lane<'static> {
        Lane {
            service: opened.service,
            client: opened.client,
            channel: opened.channel,
            object: opened.object,
            vas_attached: opened.vas_attached,
            slot,
            generation,
            tree: Some(opened.tree),
            reservation: opened.reservation,
            owner: opened.owner,
            memory,
            level: rm::INTERLEAVE_MEDIUM,
            state: LaneState::Live,
            stall_said: false,
        }
    }

    /// Takes a stopped lane apart for its memory. Call only after a verified teardown.
    fn into_memory(self) -> LaneMemory {
        let Self { service, owner, mut memory, .. } = self;
        drop(service);
        // SAFETY: from `Box::into_raw` in `open_lane_generation`; `service` was its only borrower.
        memory.private = Some(unsafe { alloc::boxed::Box::from_raw(owner) }.into_private());
        memory
    }

    /// Stop the lane's channel, free its RM objects and tree in dependency order, and
    /// return its ProgramSlot claim only after every correlated FREE reply matched.
    /// The other lanes keep running; the shared completion interrupt is not touched.
    #[inline(never)]
    fn teardown(&mut self, host: &mut V3LaneHost, clock: &mut GuardClock,
        session: &mut Session<'_, '_>, bar0: &mut Bar0, why: Teardown) -> Result<(), Error>
    {
        let client = self.client;
        let lane = Some(self.slot);
        let schedule = host.schedule.filter(|_| self.state == LaneState::Stopped);
        log_schedule(schedule, bar0, "fault");
        if why == Teardown::Faulted {
            // GSP-RM takes a faulted channel down by itself, so it is only freed, as Linux
            // does. Its notice can come while it still has the runlist switched off for that:
            // on x17 v627 a STOP_CHANNEL sent then left the other program's channel stuck in
            // a context switch.
            wait_recovered(host.schedule, session, bar0, clock, lane)?;
        } else if why == Teardown::Stuck {
            // On x17 v627 and v628 GSP-RM never came back from a STOP_CHANNEL on an engine
            // that stood still, and the whole GPU was gone with it.
            let mut params = [0u8; 12];
            params[0..4].copy_from_slice(&ENGINE_GRAPHICS.to_le_bytes());
            let reset = session.control(bar0, clock, client, self.channel, RESET_CHANNEL, &params).map(|_| ());
            log!("{} phase=lane_reset slot={} result={:?}", LABEL, self.slot.index(), reset);
            log_engine(bar0, "reset");
            wait_recovered(host.schedule, session, bar0, clock, lane)?;
        } else {
            match session.control(bar0, clock, client, self.channel, STOP_CHANNEL, &[0]).map(|_| ()) {
                Ok(()) => {}
                Err(Error::Rm { status, .. }) if self.state == LaneState::Stopped =>
                    log!("{} phase=lane_stop_refused slot={} status={:#x}", LABEL, self.slot.index(), status),
                Err(error) => return Err(error),
            }
        }
        lane_quiet(session, bar0, clock, lane, LANE_QUIET_MS)?;
        log_schedule(schedule, bar0, "stopped");
        free_lane_object(session, bar0, clock, client, self.object, "object")?;
        for handle in rm::QUEUE_PEER_HANDLES.iter().rev().copied().filter(|&h| h != 0) {
            free_lane_object(session, bar0, clock, client, handle, "peer")?;
        }
        log_schedule(schedule, bar0, "objects_freed");
        free_lane_object(session, bar0, clock, client, self.channel, "channel")?;
        lane_quiet(session, bar0, clock, lane, LANE_QUIET_MS)?;
        log_schedule(schedule, bar0, "channel_freed");
        empty_l2(bar0, clock)?;
        if self.vas_attached {
            free_lane_object(session, bar0, clock, client, r535_vas::VAS_HANDLE, "vas")?;
        }
        let root = session.free_receipt(bar0, clock, client, client)?;
        if root != (FreeReply::Object { client, object: client }) {
            return Err(Error::Gsp("lane teardown root FREE did not identify the RM tree"));
        }
        lane_quiet(session, bar0, clock, lane, LANE_QUIET_MS)?;
        log_schedule(schedule, bar0, "root_freed");
        let tree = self.tree.take().ok_or(Error::Gsp("lane teardown has no RmTree claim"))?;
        let slot = match tree.release_program(root) {
            Ok(slot) => slot,
            Err((tree, error)) => {
                self.tree = Some(tree);
                return Err(error);
            }
        };
        if slot != self.slot {
            return Err(Error::Gsp("owned lane teardown returned a different ProgramSlot"));
        }
        let channels = unsafe { &mut *host.channels };
        channels.release_after_teardown(&self.reservation)?;
        self.vas_attached = false;
        log!(
            "{} phase=lane_teardown slot={} generation={} freed=object,peers,channel,vas,root userd_released=1 tree_claim_returned=1",
            LABEL, slot.index(), self.generation
        );
        Ok(())
    }
}

/// One of Display's frames in a program's address space.
#[cfg(feature = "organza-service")]
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FrameLoan {
    slot: ProgramSlot,
    generation: u64,
    object: u64,
}

#[cfg(feature = "nvk-program-service")]
impl LiveNvkV3<'static> {
    /// `bytes` (page multiple) from the END of the DMA tail, for PD53's own work
    /// (Organza). The front stays for lane rebuilds. None when the tail is short.
    #[cfg(feature = "organza-service")]
    pub(super) fn take_dma(&mut self, bytes: usize) -> Option<Dma<'static>> {
        const KEEP: usize = 4 << 20;
        let tail = self.host.dma_tail.take()?;
        if bytes % PAGE != 0 || tail.cpu.len() < bytes + KEEP {
            self.host.dma_tail = Some(tail);
            return None;
        }
        let Dma { cpu, bus } = tail;
        let cut = cpu.len() - bytes;
        let (rest, mine) = cpu.split_at_mut(cut);
        self.host.dma_tail = Some(Dma::new(rest, bus));
        Some(Dma::new(mine, bus + cut as u64))
    }

    pub(super) fn set_live(&mut self) {
        for lane in &mut self.lanes {
            lane.service.set_live();
        }
    }

    /// Publish `Status.awake = 1` (`SeqCst`) on every active, non-lost context
    /// across all live lanes (and `0` on any dead/lost context).
    pub(super) fn mark_awake(&mut self) {
        use super::nvk_v3_fixture::{dekker::{dekker_mark_awake, DekkerSlot}, MAX_LANES};
        use sex_gpu_nv::nvk_queue::MAX_CONTEXTS;
        let mut slots = [DekkerSlot::EMPTY; MAX_LANES * MAX_CONTEXTS];
        let mut n = 0;
        for lane in &mut self.lanes {
            lane.service.set_awake_flag(lane.state == LaneState::Live);
            n = lane.service.push_dekker_slots(&mut slots, n);
        }
        // SAFETY: every slot points to owned arena ring/status pages.
        unsafe { dekker_mark_awake(&slots[..n]) };
    }

    /// Clear `Status.awake = 0` (`SeqCst`) + `fence(SeqCst)` across all lanes
    /// before any blocking operation (Organza frames, control calls, `empty_l2`,
    /// lane teardown/reopen, or fatal `park()`).
    pub(super) fn disarm_awake(&mut self) {
        use super::nvk_v3_fixture::{dekker::{dekker_arm_sleep, DekkerSlot}, MAX_LANES};
        use sex_gpu_nv::nvk_queue::MAX_CONTEXTS;
        let mut slots = [DekkerSlot::EMPTY; MAX_LANES * MAX_CONTEXTS];
        let mut n = 0;
        for lane in &mut self.lanes {
            lane.service.set_awake_flag(false);
            n = lane.service.push_dekker_slots(&mut slots, n);
        }
        // SAFETY: every slot points to owned arena ring/status pages.
        unsafe { dekker_arm_sleep(&slots[..n]) };
    }

    /// Multi-lane two-sided `SeqCst` Dekker sleep handshake before entering
    /// `doze()` or `serve_until_release`'s long timed sleep.
    fn prepare_sleep(&mut self) -> super::nvk_v3_fixture::dekker::SleepDecision {
        use super::nvk_v3_fixture::{dekker::{dekker_prepare_sleep, DekkerSlot, SleepDecision}, MAX_LANES};
        use sex_gpu_nv::nvk_queue::MAX_CONTEXTS;
        let mut slots = [DekkerSlot::EMPTY; MAX_LANES * MAX_CONTEXTS];
        let mut n = 0;
        for lane in &self.lanes {
            n = lane.service.push_dekker_slots(&mut slots, n);
        }
        // SAFETY: every slot points to owned arena ring/status pages.
        let decision = unsafe { dekker_prepare_sleep(&slots[..n]) };
        let has_work = decision == SleepDecision::HasWork;
        for lane in &mut self.lanes {
            lane.service.set_awake_flag(has_work && lane.state == LaneState::Live);
        }
        decision
    }

    pub(super) fn set_irq_masked(&mut self, bar0: &mut Bar0, masked: bool) {
        // One interrupt, armed for all lanes: any lane's copy will do.
        if let Some(lane) = self.lanes.first_mut() {
            lane.service.set_irq_masked(bar0, masked);
        }
    }

    pub(super) fn active_client_count(&self) -> usize {
        self.lanes.iter().map(|lane| lane.service.active_client_count()).sum()
    }

    /// The desktop's lane while it works. The service stays at this address until then.
    #[cfg(feature = "organza-service")]
    pub(super) fn desktop(&mut self) -> Option<&mut super::nvk_v3_fixture::Service<'static>> {
        self.desktop.as_mut().filter(|lane| lane.state == LaneState::Live).map(|lane| &mut *lane.service)
    }

    /// Whether the desktop's channel is proven gone, so that memory lent to it can go back.
    #[cfg(feature = "organza-service")]
    pub(super) fn desktop_freed(&self) -> bool {
        self.desktop.as_ref().is_none_or(|lane| lane.state == LaneState::Stopped)
    }

    /// Takes the desktop's lane down. It is not opened again: Display draws with the CPU.
    #[cfg(feature = "organza-service")]
    fn stop_desktop(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, why: &str) {
        self.disarm_awake();
        let Self { desktop, host, clock, shares, .. } = self;
        let Some(lane) = desktop.as_mut().filter(|lane| lane.state == LaneState::Live) else { return };
        shares.clear();
        lane.service.mark_dead();
        lane.state = LaneState::Stopped;
        session.settle_slot(lane.slot, true);
        let how = if why == "fault" { Teardown::Faulted } else { Teardown::Running };
        let freed = lane.teardown(host, clock, session, bar0, how);
        if freed.is_err() {
            lane.state = LaneState::Retired;
        }
        log!("{} phase=desktop_stopped why={} freed={:?}", LABEL, why, freed);
    }

    /// Lets the desktop's lane read `bytes` of a program's memory at `va`: the object is the
    /// program's own answer from MEM_PIN or VRAM_ALLOC, so it can be system or video memory,
    /// `kind` its page kind (0 for linear). It ends before the program can take the memory
    /// back or is gone; [`Self::is_shared`] tells. Nothing may run on the desktop's lane now.
    #[cfg(feature = "organza-service")]
    #[allow(dead_code)] // Display's frames use it next.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn share(&mut self, bar0: &mut Bar0, pd: u32, object: u64, offset: u64, bytes: u64,
        va: u64, kind: u8) -> Result<u64, &'static str> {
        let owner = self.lanes.iter().find(|lane| lane.state == LaneState::Live && lane.service.serves(pd)).ok_or("no_program")?;
        let pin = owner.service.pin_of(pd, object).ok_or("not_its_object")?;
        let share = sex_gpu_nv::desktop_share::Share { pd, object, va, bytes };
        let memory = sex_gpu_nv::desktop_share::part_of(&pin, offset, bytes).ok_or("range")?;
        self.shares.room_for(&share)?;
        let clock = &mut self.clock;
        let desktop = self.desktop.as_mut().filter(|lane| lane.state == LaneState::Live).ok_or("no_desktop")?;
        desktop.service.map_shared(bar0, clock, va, memory, pin.is_vram, kind)?;
        Ok(self.shares.add(share))
    }

    /// Lets a program draw straight into `memory`, a loan PD53 holds (Display's frame spans),
    /// at `va`, an address in the program's own GPU range that it left free. One frame costs
    /// no copy then. Take it back with [`Self::frame_back`] when [`Self::rendered`] says the
    /// program is done with it.
    #[cfg(feature = "organza-service")]
    #[allow(dead_code)] // Display's full-screen frames use it next.
    pub(super) fn lend_frame(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, pd: u32, va: u64,
        memory: core::ops::Range<u64>) -> Result<FrameLoan, &'static str> {
        let clock = &mut self.clock;
        let index = self.lanes.iter().position(|lane| lane.state == LaneState::Live && lane.service.serves(pd))
            .ok_or("no_program")?;
        let lane = &mut self.lanes[index];
        let lent = lane.service.lend_frame(bar0, clock, pd, va, memory);
        let (slot, generation) = (lane.slot, lane.generation);
        if lent == Err(super::nvk_v3_fixture::FRAME_STUCK) {
            self.quarantine(session, bar0, index, Teardown::Running);
        }
        lent.map(|object| FrameLoan { slot, generation, object })
    }

    /// Ok: the program can't reach the frame any more, whatever became of it. Err: it still
    /// may, so its lane is taken down; ask [`Self::frame_lent`] before the memory is reused.
    #[cfg(feature = "organza-service")]
    #[allow(dead_code)]
    pub(super) fn frame_back(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, loan: FrameLoan)
        -> Result<(), &'static str> {
        if !self.frame_lent(loan) {
            return Ok(());
        }
        let clock = &mut self.clock;
        let Some(index) = self.lanes.iter().position(|lane| lane.slot == loan.slot) else { return Ok(()) };
        if self.lanes[index].state != LaneState::Live {
            return Err("lane_lost");
        }
        let back = self.lanes[index].service.frame_back(bar0, clock, loan.object);
        if let Err(error) = back {
            log!("{} phase=frame_stuck slot={} object={} reason={}", LABEL, loan.slot.index(), loan.object, error);
            self.quarantine(session, bar0, index, Teardown::Running);
        }
        back
    }

    /// Whether a program's GPU work may still reach this frame. A lane taken down for good
    /// or opened again has lost its old address space, so its frames are free.
    #[cfg(feature = "organza-service")]
    #[allow(dead_code)]
    pub(super) fn frame_lent(&self, loan: FrameLoan) -> bool {
        self.lanes.iter().any(|lane| lane.slot == loan.slot && lane.generation == loan.generation
            && lane.state != LaneState::Stopped && lane.service.frame_lent(loan.object))
    }

    /// Whether the GPU has finished `point` of this program's own context. None: the context
    /// is gone or lost, so the point may never come. A memory read, cheap on every pass: the
    /// serve loop is woken by the completion interrupt, so the desktop can draw a frame the
    /// moment it is ready without the program or Display being asked.
    #[cfg(feature = "organza-service")]
    #[allow(dead_code)] // Display's frames use it next.
    pub(super) fn rendered(&self, pd: u32, token: u64, point: u64) -> Option<bool> {
        self.lanes.iter().find(|lane| lane.state == LaneState::Live && lane.service.serves(pd))?
            .service.rendered(pd, token, point)
    }

    #[cfg(feature = "organza-service")]
    #[allow(dead_code)]
    pub(super) fn is_shared(&self, id: u64) -> bool {
        self.shares.has(id)
    }

    /// The desktop is done with a share.
    #[cfg(feature = "organza-service")]
    #[allow(dead_code)]
    pub(super) fn end_share(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, id: u64) {
        if let Some(share) = self.shares.take(id) {
            self.unmap_share(session, bar0, share);
        }
    }

    #[cfg(feature = "organza-service")]
    fn unshare(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, pd: u32, object: Option<u64>) {
        while let Some(share) = self.shares.take_of(pd, object) {
            self.unmap_share(session, bar0, share);
        }
    }

    #[cfg(feature = "organza-service")]
    fn unmap_share(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, share: sex_gpu_nv::desktop_share::Share) {
        let clock = &mut self.clock;
        let Some(lane) = self.desktop.as_mut().filter(|lane| lane.state == LaneState::Live) else { return };
        if let Err(error) = lane.service.unmap_shared(bar0, clock, share.va, share.bytes) {
            // The desktop must not keep a view of memory that goes to someone else.
            log!("{} phase=unshare_failed pd={} object={} reason={}", LABEL, share.pd, share.object, error);
            self.stop_desktop(session, bar0, "unshare");
        }
    }

    /// The caller's own lane; a new program's; or lane 0, which refuses strangers and
    /// answers telemetry. None: no lane is left for a new program.
    fn lane_of(&self, m: &sex_pdx::PdxMessage) -> Option<usize> {
        use sex_pdx::nvidia_gpu::v3;
        if let Some(index) = self.lanes.iter().position(|lane| lane.service.serves(m.caller_pd)) {
            return Some(index);
        }
        let call = v3::Call::decode(v3::Wire { opcode: m.type_id, args: [m.arg0, m.arg1, m.arg2] });
        if !matches!(call, Ok(v3::Call::Open)) {
            return (!self.lanes.is_empty()).then_some(0);
        }
        let mut loads = [None; LANES];
        for (load, lane) in loads.iter_mut().zip(&self.lanes) {
            *load = (lane.state == LaneState::Live).then(|| lane.service.active_client_count());
        }
        sex_gpu_nv::program_slot::lane_for_new(&loads)
    }

    pub(super) fn defer_wait(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, m: &sex_pdx::PdxMessage) -> bool {
        let Some(index) = self.lane_of(m) else { return false };
        if self.lanes[index].service.is_caching() && self.lanes[index].service.has_pending_ring() {
            self.disarm_awake();
        }
        self.lanes[index].service.defer_wait(session, bar0, &mut self.clock, m)
    }

    pub(super) fn handle(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0,
        m: sex_pdx::PdxMessage) -> u64 {
        use sex_pdx::nvidia_gpu::v3;
        let Some(index) = self.lane_of(&m) else {
            log!("{} phase=no_lane caller={}", LABEL, m.caller_pd);
            return v3::BUSY;
        };
        let call = v3::Call::decode(v3::Wire { opcode: m.type_id, args: [m.arg0, m.arg1, m.arg2] });
        if matches!(
            call,
            Ok(v3::Call::Close { .. }
                | v3::Call::CtxDestroy { .. }
                | v3::Call::WaitPoint { .. }
                | v3::Call::MemUnpin { .. }
                | v3::Call::VramFree { .. }
                | v3::Call::Reset { .. })
        ) || (matches!(call, Ok(v3::Call::Kick { .. })) && self.lanes[index].service.is_caching())
        {
            self.disarm_awake();
        }
        if let (Ok(v3::Call::VramAlloc { pages, .. }), Some(washer)) = (call, self.washer.as_mut()) {
            washer.service.wash_for(bar0, &mut self.clock, pages.saturating_mul(PAGE as u64));
        }
        // Memory the desktop reads leaves its address space before its owner takes it back.
        #[cfg(feature = "organza-service")]
        match call {
            Ok(v3::Call::MemUnpin { object, .. } | v3::Call::VramFree { object, .. }) =>
                self.unshare(session, bar0, m.caller_pd, Some(object)),
            Ok(v3::Call::Close { .. }) => self.unshare(session, bar0, m.caller_pd, None),
            _ => {}
        }
        let was = self.lanes[index].service.active_client_count();
        let value = self.lanes[index].service.handle(session, bar0, &mut self.clock, m);
        let now = self.lanes[index].service.active_client_count();
        if now > was {
            log!("{} phase=lane_joined caller={} lane={} slot={} programs_here={} programs={}", LABEL,
                m.caller_pd, index, self.lanes[index].slot.index(), now, self.active_client_count());
        }
        value
    }

    pub(super) fn owner_exit(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0,
        target: u32, task: u32) {
        self.disarm_awake();
        #[cfg(feature = "organza-service")]
        self.unshare(session, bar0, target, None);
        let index = self.lanes.iter().position(|lane| lane.service.serves(target)).unwrap_or(0);
        let Some(lane) = self.lanes.get_mut(index) else { return };
        lane.service.owner_exit(session, bar0, &mut self.clock, target, task);
    }

    /// Closes every program's session on every lane, for a release the system needs before
    /// power goes off or the machine restarts. Returns how many it closed.
    pub(super) fn close_all_clients(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0,
        why: &str) -> usize {
        self.disarm_awake();
        let mut closed = 0;
        for index in 0..self.lanes.len() {
            // Bounded: a session that would not go must not hold up the restart.
            for _ in 0..self.lanes[index].service.active_client_count() {
                let Some(pd) = self.lanes[index].service.any_client() else { break };
                #[cfg(feature = "organza-service")]
                self.unshare(session, bar0, pd, None);
                self.lanes[index].service.close_client(session, bar0, &mut self.clock, pd, why);
                closed += 1;
            }
        }
        closed
    }

    /// Once per serve pass: acknowledge the completion interrupt, act on a fault,
    /// open repaired lanes again and answer the waits that are due.
    pub(super) fn tend(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, taken: u64) {
        if let Some(lane) = self.lanes.first_mut() {
            lane.service.take_irq(bar0, taken);
        }
        self.settle_fault(session, bar0);
        self.watch_stalls(session, bar0);
        if self.lanes.iter().any(|lane| {
            lane.service.is_caching() && (lane.service.has_pending_ring() || lane.service.is_behind())
        }) {
            self.disarm_awake();
        }
        for lane in &mut self.lanes {
            lane.service.poll_rings(session, bar0, &mut self.clock);
            lane.service.resume_parked(session, bar0, &mut self.clock);
            lane.service.finish_waits(session, bar0, &mut self.clock);
        }
        self.favour_front(session, bar0);
        if let Some(washer) = &mut self.washer {
            washer.service.wash_pass(bar0, &mut self.clock);
        }
        if self.fault_due.is_none() && session.first_fault().is_none() {
            self.reopen_one(session, bar0);
        }
    }

    /// While work is in flight on any lane its status pages stay current for programs
    /// that only watch them. Runs the two-sided `SeqCst` Dekker sleep handshake before
    /// sleeping: if any active ring has new work after clearing `awake = 0` + `fence(SeqCst)`,
    /// sleep is aborted (`awake = 1` restored) and `true` is returned so the loop drains
    /// immediately. False: nothing in flight and all rings idle with `awake == 0`, so the
    /// serve loop may enter its long timed sleep.
    pub(super) fn idle(&mut self, bar0: &mut Bar0) -> bool {
        use super::nvk_v3_fixture::dekker::SleepDecision;
        let mut busy = self.washer.as_ref().is_some_and(|washer| washer.service.washing());
        for lane in &mut self.lanes {
            busy |= lane.service.count_gpu_time(bar0) | lane.service.has_waiters() | lane.service.is_behind();
        }
        if self.prepare_sleep() == SleepDecision::HasWork {
            for lane in &mut self.lanes {
                lane.service.set_slept_out(false);
            }
            return true;
        }
        let dozed = match self.lanes.first_mut() {
            Some(lane) if busy => lane.service.doze(bar0, &mut self.clock),
            _ => None,
        };
        for lane in &mut self.lanes {
            lane.service.set_slept_out(dozed == Some(true));
        }
        dozed.is_some()
    }

    /// Gives the front program's channel the high interleave level, so the GPU's own
    /// scheduler puts one of its turns between those of every other channel. The memory
    /// washer goes last.
    fn favour_front(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0) {
        if self.fault_due.is_some() || session.first_fault().is_some() {
            return;
        }
        let front = super::FRONT_PROGRAM.load(super::Ordering::Relaxed);
        let (front_level, other_level) = (rm::INTERLEAVE_HIGH, rm::INTERLEAVE_MEDIUM);
        // The desktop's lane is above every program, so that a busy game cannot delay it.
        #[cfg(feature = "organza-service")]
        let (front_level, other_level) = if self.desktop.as_ref().is_some_and(|lane| lane.state == LaneState::Live) {
            (rm::INTERLEAVE_MEDIUM, rm::INTERLEAVE_LOW)
        } else {
            (front_level, other_level)
        };
        let mut changed = false;
        let programs = self.lanes.iter_mut().map(|lane| {
            let level = if front != 0 && lane.service.serves(front) { front_level } else { other_level };
            (lane, level)
        });
        let washer = self.washer.iter_mut().map(|lane| (lane, rm::INTERLEAVE_LOW));
        // The desktop's work is short and every window waits for it.
        #[cfg(feature = "organza-service")]
        let washer = washer.chain(self.desktop.iter_mut().map(|lane| (lane, rm::INTERLEAVE_HIGH)));
        for (lane, level) in programs.chain(washer) {
            if lane.state != LaneState::Live || level == lane.level {
                continue;
            }
            // Asked once per change: a refusal costs speed, not correctness.
            lane.level = level;
            let started = sex_pdx::get_ticks();
            let set = session.set_interleave_level(bar0, &mut self.clock, lane.client, lane.channel, level);
            log!("{} phase=front slot={} level={} result={:?} ms={}", LABEL, lane.slot.index(), level, set,
                sex_pdx::get_ticks().wrapping_sub(started));
            changed = true;
        }
        // After a repair only: the other suspect for x17 v625's channel that stopped running.
        if changed && self.lanes.iter().any(|lane| lane.generation > 1) {
            log_schedule(self.host.schedule, bar0, "front");
        }
    }

    /// A lane whose GPU work stands still although no fault names it: said once with the
    /// scheduler's state, its doorbell rung again, and after `LOST_MS` its programs are told
    /// that it is lost, so that they end or start over instead of waiting for good.
    fn watch_stalls(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0) {
        const SAY_MS: u64 = 1_000;
        const LOST_MS: u64 = 10_000;
        for index in 0..self.lanes.len() {
            let lane = &mut self.lanes[index];
            if lane.state != LaneState::Live {
                continue;
            }
            let ms = lane.service.stuck_ms(bar0);
            if ms < SAY_MS {
                lane.stall_said = false;
            } else if !lane.stall_said {
                lane.stall_said = true;
                let rung = lane.service.ring_again(bar0);
                log!("{} phase=lane_stalled slot={} ms={} fifo={:?} rung={:?}", LABEL, lane.slot.index(), ms,
                    lane.service.fifo(bar0), rung);
                log_schedule(self.host.schedule, bar0, "stalled");
                log_engine(bar0, "stalled");
            } else if ms >= LOST_MS {
                log!("{} phase=lane_lost slot={} ms={}", LABEL, lane.slot.index(), ms);
                log_schedule(self.host.schedule, bar0, "lost");
                self.quarantine(session, bar0, index, Teardown::Stuck);
            }
        }
    }

    fn settle_fault(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0) {
        use sex_gpu_nv::rc_fault::{route, FaultRoute};
        /// How long after a page fault's announcement the notice with the channel may take.
        const NOTICE_MS: u64 = 1_000;
        let Some(notice) = session.first_fault() else {
            self.fault_due = None;
            return;
        };
        let slot = match route(&notice) {
            FaultRoute::Lane(slot) => slot,
            FaultRoute::Pending => {
                let now = sex_pdx::get_ticks();
                let since = *self.fault_due.get_or_insert(now);
                if now.wrapping_sub(since) < NOTICE_MS {
                    return;
                }
                // Nobody named. If just one lane still owes work, the fault is there.
                let mut owing = self.lanes.iter().filter(|lane| lane.service.refresh_status());
                match (owing.next().map(|lane| lane.slot), owing.next()) {
                    (Some(slot), None) => {
                        log!("{} phase=page_fault_inferred slot={}", LABEL, slot.index());
                        slot
                    }
                    (first, _) => {
                        log!("{} phase=page_fault_unclaimed lanes_owing={}", LABEL,
                            if first.is_some() { "several" } else { "none" });
                        let _ = session.take_first_fault();
                        self.fault_due = None;
                        return;
                    }
                }
            }
            FaultRoute::Global => {
                // Nothing on the GPU can be trusted now: everyone is told once, and new
                // programs get BUSY, until the GPU has been restarted.
                if !self.global_said {
                    self.global_said = true;
                    log!("{} phase=fault_names_no_lane notice={:?} xid={:?}", LABEL, notice, session.first_error_log());
                    for lane in &mut self.lanes {
                        lane.service.mark_dead();
                        lane.state = LaneState::Retired;
                    }
                    #[cfg(feature = "organza-service")]
                    if let Some(lane) = &mut self.desktop {
                        lane.service.mark_dead();
                        lane.state = LaneState::Retired;
                    }
                }
                return;
            }
        };
        self.fault_due = None;
        let text = session.take_first_error_log();
        let _ = session.take_first_fault();
        if self.washer.as_ref().is_some_and(|washer| washer.slot == slot && washer.state == LaneState::Live) {
            // Not opened again: from now on allocations are cleared through PRAMIN.
            self.disarm_awake();
            let Some(washer) = self.washer.as_mut() else { return };
            washer.service.mark_dead();
            washer.state = LaneState::Stopped;
            session.settle_slot(slot, true);
            let freed = washer.teardown(&mut self.host, &mut self.clock, session, bar0, Teardown::Faulted);
            log!("{} phase=wash_stopped reason=fault notice={:?} xid={:?} freed={:?}", LABEL, notice, text, freed);
            return;
        }
        #[cfg(feature = "organza-service")]
        if self.desktop.as_ref().is_some_and(|lane| lane.slot == slot && lane.state == LaneState::Live) {
            log!("{} phase=desktop_fault notice={:?} xid={:?}", LABEL, notice, text);
            self.stop_desktop(session, bar0, "fault");
            return;
        }
        let Some(index) = self.lanes.iter().position(|lane| lane.slot == slot) else {
            log!("{} phase=fault_on_unopened_lane slot={} notice={:?}", LABEL, slot.index(), notice);
            return;
        };
        if self.lanes[index].state != LaneState::Live {
            log!("{} phase=fault_again lane={} state={:?} notice={:?}", LABEL, index, self.lanes[index].state, notice);
            return;
        }
        log!("{} phase=lane_fault lane={} slot={} programs={} notice={:?}", LABEL, index, slot.index(),
            self.lanes[index].service.active_client_count(), notice);
        // On its own line: together they were cut off in the Xid's text (x17 v625).
        if let Some(text) = text {
            log!("{} phase=lane_xid xid={} chid={:#x} text={}", LABEL, text.exception, text.chid, text.text());
            if let Some(va) = sex_gpu_nv::rc_fault::address(text.text()) {
                self.lanes[index].service.say_address(va);
            }
        }
        self.quarantine(session, bar0, index, Teardown::Faulted);
    }

    /// Tells a lane's programs that it is lost and frees its channel.
    fn quarantine(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, index: usize, why: Teardown) {
        use sex_gpu_nv::rc_fault::{route, FaultRoute};
        self.disarm_awake();
        let started = sex_pdx::get_ticks();
        let Self { lanes, host, clock, .. } = self;
        let lane = &mut lanes[index];
        lane.service.mark_dead();
        lane.state = LaneState::Stopped;
        session.settle_slot(lane.slot, true);
        lane.state = match lane.teardown(host, clock, session, bar0, why) {
            Ok(()) => {
                lane.service.mark_stopped();
                LaneState::Stopped
            }
            Err(error) => {
                log!("{} phase=lane_retired lane={} step=teardown reason={:?}", LABEL, index, error);
                let (function, _, object, cmd) = sex_gpu_nv::rm::last_timeout();
                log!("{} phase=last_unanswered function={} object={:#x} cmd={:#x} why={:?}", LABEL, function,
                    object, cmd, sex_gpu_nv::rm::last_stall());
                LaneState::Retired
            }
        };
        // The calls above can poll one more announcement of the same page fault (x17 v594).
        // Left there, it would count as a new fault that nobody claims.
        if session.first_fault().is_some_and(|notice| route(&notice) == FaultRoute::Pending) {
            let _ = session.take_first_fault();
        }
        log!("{} phase=lane_quarantined lane={} state={:?} lanes_live={} ms={}", LABEL, index, lanes[index].state,
            lanes.iter().filter(|lane| lane.state == LaneState::Live).count(),
            sex_pdx::get_ticks().wrapping_sub(started));
    }

    /// A faulted lane whose programs have all left gets a fresh channel and address space.
    fn reopen_one(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0) {
        let Some(index) = self.lanes.iter().position(|lane| {
            lane.state == LaneState::Stopped && lane.service.active_client_count() == 0
        }) else { return };
        self.disarm_awake();
        let started = sex_pdx::get_ticks();
        // The old channel's last repeats are read before the new one's faults count.
        let slot = self.lanes[index].slot;
        if lane_quiet(session, bar0, &mut self.clock, Some(slot), LANE_QUIET_MS).is_err() {
            return;
        }
        session.settle_slot(slot, false);
        let lane = self.lanes.remove(index);
        let loans = lane.service.loans();
        let generation = lane.generation + 1;
        let mut memory = lane.into_memory();
        match open_lane_generation(&mut self.host, session, bar0, &mut self.clock, slot, generation,
            usize::from(slot.index()) - 1, &mut memory, LANE_QUIET_MS)
        {
            Ok(opened) => {
                let mut lane = Lane::new(opened, memory, slot, generation);
                lane.service.set_live();
                self.lanes.insert(index, lane);
                log_schedule(self.host.schedule, bar0, "reopened");
                log!("{} phase=lane_reopened slot={} generation={} loans_kept={} ms={}", LABEL,
                    slot.index(), generation, loans, sex_pdx::get_ticks().wrapping_sub(started));
            }
            Err(error) => log!("{} phase=lane_gone slot={} lanes={} step=reopen reason={:?}", LABEL,
                slot.index(), self.lanes.len(), error),
        }
    }

    /// Quiesce the MSI, stop every live lane and free its RM tree before `clean_release`.
    #[inline(never)]
    pub(super) fn close_for_release(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0) {
        self.disarm_awake();
        self.set_irq_masked(bar0, true);
        #[cfg(feature = "organza-service")]
        let desktop = self.desktop.as_mut();
        #[cfg(not(feature = "organza-service"))]
        let desktop = None;
        let Self { lanes, washer, host, clock, .. } = self;
        for lane in lanes.iter_mut().chain(washer.as_mut()).chain(desktop).filter(|lane| lane.state == LaneState::Live) {
            let slot = lane.slot.index();
            match lane.teardown(host, clock, session, bar0, Teardown::Running) {
                Ok(()) => log!("{} phase=release_teardown slot={} returned=1", LABEL, slot),
                Err(error) => log!("{} phase=release_teardown slot={} error={:?} claim=retained", LABEL, slot, error),
            }
        }
        // The golden GR channel (FRESH_CLIENT) was never torn down, and with it alive
        // the GSP unload RPC went unanswered (x17 v608). GUESS from that run: RM wants
        // every client's channel gone before UNLOADING_GUEST_DRIVER.
        let stop = stop_fresh_gr_channel(session, bar0, &mut self.clock, rm_tree::FRESH_CLIENT, GOLDEN_CHANNEL);
        let quiet = lane_quiet(session, bar0, &mut self.clock, None, vtd_guard::QUIET_MS);
        let root = session.free_receipt(bar0, &mut self.clock, rm_tree::FRESH_CLIENT, rm_tree::FRESH_CLIENT);
        let freed = root.as_ref().is_ok_and(|r| *r == FreeReply::Object {
            client: rm_tree::FRESH_CLIENT, object: rm_tree::FRESH_CLIENT });
        let after = lane_quiet(session, bar0, &mut self.clock, None, vtd_guard::QUIET_MS);
        log!("{} phase=release_golden client={:#x} stop={:?} quiet={:?} root={:?} freed={} quiet_after={:?}",
            LABEL, rm_tree::FRESH_CLIENT, stop, quiet.is_ok(), root, freed as u8, after.is_ok());
    }
}

/// Initialize the production NVK v3 channel, dynamic GA104 page-table pool,
/// GDDR6 VRAM allocator, and `nvk_v3_fixture::Service` on `ProgramSlot::new(1)`
/// without panicking or parking on unsupported hardware.
#[cfg(feature = "nvk-program-service")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_open_v3_service(
    session: &mut Session<'_, '_>,
    bar0: &mut Bar0,
    report: &sex_gpu_nv::boot::Report,
    chip: Chip,
    info: StaticInfo,
    vendor: u16,
    product: u16,
    bars: sex_pdx::nvidia_gpu::Bars,
    framebuffer_disjoint: Option<bool>,
    runtime_dma: Dma<'static>,
) -> Result<alloc::boxed::Box<LiveNvkV3<'static>>, Error> {
    use alloc::boxed::Box;
    use sex_gpu_nv::{
        display_vram::DisplayVram,
        gr_golden::GoldenContext,
    };

    let baseline = vtd_guard::establish_baseline(session, bar0, LABEL)?;
    if baseline.drained != 0 || baseline.page_zero_reads != 0 || baseline.unit_overflows != Some(0) {
        return Err(Error::Gsp("nvk v3 requires zero VT-d faults"));
    }
    let mut clock = GuardClock(baseline, LABEL);

    let owner: &'static mut DisplayVram = Box::leak(Box::new(DisplayVram::default()));
    let info_static: &'static StaticInfo = Box::leak(Box::new(info));
    let prep = super::graphics_fresh_vas::prepare(
        session,
        bar0,
        &mut super::Tsc,
        report,
        chip,
        info_static,
        vendor,
        product,
        bars,
        framebuffer_disjoint,
        owner,
    )?;

    let mut golden = Box::new(prep.golden);
    let tables_g: &'static GrVramReservation = Box::leak(Box::new(prep.tables));
    let image_g = Box::new(prep.image);
    let mut tree_g = Box::new(RmTree::claim()?);
    tree_g.open(session, bar0, &mut super::Tsc)?;
    let tree_g_ref: &'static RmTree = Box::leak(tree_g);
    let mut vas_g = Box::new(R535Vas::from_local_image(tree_g_ref, tables_g, &image_g)?);
    unsafe {
        vas_g.stage_with_pre_control(session, bar0, &mut super::Tsc, |bar0| {
            image_g.verify_before_control(|address, page| read(bar0, &image_g, address, page))
        })?;
    }
    image_g.capture_after_control(|address, page| read(bar0, &image_g, address, page))?;
    let channels: &'static mut HostCopyChannels = Box::leak(Box::new(unsafe { HostCopyChannels::new() }));
    let golden_res = Box::leak(Box::new(channels.reserve_gr(bar0, chip, &prep.route, 0)?));
    let g_ch = super::graphics_fresh_vas::allocate_fresh(
        &mut golden,
        tree_g_ref,
        &vas_g,
        session,
        bar0,
        &mut super::Tsc,
        golden_res,
    )?;
    super::graphics_fresh_vas::promote_fresh(
        &mut golden,
        tree_g_ref,
        session,
        bar0,
        &mut super::Tsc,
        g_ch,
    )?;
    let _ = Box::leak(vas_g);
    let _ = Box::leak(image_g);

    let golden_ref: &'static GoldenContext<'static> = Box::leak(golden);
    let mut host = V3LaneHost {
        golden: golden_ref,
        info: info_static,
        channels: channels as *mut HostCopyChannels,
        dma_tail: Some(runtime_dma),
        chip,
        vram: None,
        irq: None,
        schedule: None,
    };
    let mut lanes = alloc::vec::Vec::with_capacity(LANES);
    for index in 0..LANES {
        let started = sex_pdx::get_ticks();
        let slot = ProgramSlot::new(1 + index as u8).ok_or(Error::Gsp("program slot missing"))?;
        let quiet = if index == 0 { vtd_guard::QUIET_MS } else { LANE_QUIET_MS };
        let opened = LaneMemory::reserve(&mut host, LANE_TABLE_CHUNKS, session, bar0, &mut clock).and_then(|mut memory| {
            open_lane_generation(&mut host, session, bar0, &mut clock, slot, 1, index, &mut memory, quiet)
                .map(|opened| Lane::new(opened, memory, slot, 1))
        });
        match opened {
            Ok(lane) => lanes.push(lane),
            Err(error) if index == 0 => return Err(error),
            // Fewer lanes only means that fewer programs can use the GPU at once.
            Err(error) => {
                log!("{} phase=lane_skipped lane={} reason={:?}", LABEL, index, error);
                break;
            }
        }
        log!("{} phase=lane_open lane={} slot={} ms={}", LABEL, index, slot.index(),
            sex_pdx::get_ticks().wrapping_sub(started));
    }
    let washer = open_washer(&mut host, session, bar0, &mut clock);
    if let Err(error) = &washer {
        log!("{} phase=wash_skipped reason={:?}", LABEL, error);
    }
    let washer = washer.ok();
    #[cfg(feature = "organza-service")]
    let desktop = open_desktop(&mut host, session, bar0, &mut clock)
        .inspect_err(|error| log!("{} phase=desktop_skipped reason={:?}", LABEL, error)).ok();
    log_bar_sizes(bar0);
    vtd_guard::serve_programs();
    log!("{} phase=lanes count={}", LABEL, lanes.len());
    Ok(Box::new(LiveNvkV3 { lanes, washer,
        #[cfg(feature = "organza-service")]
        desktop,
        #[cfg(feature = "organza-service")]
        shares: sex_gpu_nv::desktop_share::Shares::new(),
        clock, host, fault_due: None, global_said: false }))
}

#[cfg(feature = "nvk-program-service")]
#[inline(never)]
fn open_washer(host: &mut V3LaneHost, session: &mut Session<'_, '_>, bar0: &mut Bar0,
    clock: &mut GuardClock) -> Result<Lane<'static>, Error> {
    let slot = ProgramSlot::new(1 + WASHER as u8).ok_or(Error::Gsp("no program slot for the washing lane"))?;
    // Page tables for all of a 6 GiB pool: 3072 leaves of 4 KiB, 192 pages of 64 KiB
    // tables and their directories.
    let mut memory = LaneMemory::reserve(host, 224, session, bar0, clock)?;
    let opened = open_lane_generation(host, session, bar0, clock, slot, 1, WASHER, &mut memory, LANE_QUIET_MS)?;
    let mut lane = Lane::new(opened, memory, slot, 1);
    lane.service.start_washing(bar0)?;
    Ok(lane)
}

/// The lane the desktop compositor draws on. No program is ever given it.
#[cfg(feature = "organza-service")]
#[inline(never)]
fn open_desktop(host: &mut V3LaneHost, session: &mut Session<'_, '_>, bar0: &mut Bar0,
    clock: &mut GuardClock) -> Result<Lane<'static>, Error> {
    let slot = ProgramSlot::new(1 + LANES as u8).ok_or(Error::Gsp("no program slot for the desktop lane"))?;
    let mut memory = LaneMemory::reserve(host, 128, session, bar0, clock)?;
    let opened = open_lane_generation(host, session, bar0, clock, slot, 1, LANES, &mut memory, LANE_QUIET_MS)?;
    Ok(Lane::new(opened, memory, slot, 1))
}

/// The BAR sizes in force, from the Resizable BAR capability (PCIe id 0x15) in the
/// GPU's config space as BAR0 mirrors it at 0x88000. Read only.
#[cfg(feature = "nvk-program-service")]
fn log_bar_sizes(bar0: &mut Bar0) {
    const CONFIG: u32 = 0x0008_8000;
    let mut at = 0x100;
    for _ in 0..48 {
        let header = bar0.read(CONFIG + at);
        if header == 0 || header == u32::MAX {
            break;
        }
        if header & 0xffff == 0x15 {
            let count = (bar0.read(CONFIG + at + 8) >> 5 & 7).min(6);
            for k in 0..count {
                let (able, control) = (bar0.read(CONFIG + at + 4 + 8 * k), bar0.read(CONFIG + at + 8 + 8 * k));
                log!("{} phase=bar_size bar={} mib={} sizes_offered={:#x}", LABEL, control & 7,
                    1u64 << (control >> 8 & 0x3f), able >> 4);
            }
            return;
        }
        at = header >> 20 & 0xffc;
        if at < 0x100 {
            break;
        }
    }
    log!("{} phase=bar_size resizable=0", LABEL);
}

#[cfg(feature = "nvk-program-service")]
fn open_lane_generation(
    host: &mut V3LaneHost,
    session: &mut Session<'_, '_>,
    bar0: &mut Bar0,
    clock: &mut GuardClock,
    slot_b: ProgramSlot,
    generation: u64,
    lane: usize,
    memory: &mut LaneMemory,
    quiet_ms: u64,
) -> Result<OpenedLane, Error> {
    let chip = host.chip;
    use alloc::boxed::Box;
    use sex_gpu_nv::{
        program_vram::{ProgramVram, CHUNK},
        vas_map::PageTablePool,
    };
    use sex_pdx::{device, nvidia_gpu as n};
    let golden_ref: &'static GoldenContext<'static> = host.golden;
    let info_static: &'static StaticInfo = host.info;
    let channels: &'static mut HostCopyChannels = unsafe { &mut *host.channels };
    lane_events(session, bar0, clock, Some(slot_b))?;
    let mut tree_b = RmTree::claim_program(slot_b)?;
    tree_b.open(session, bar0, clock)?;
    let tables_b_ref = memory.tables;
    let chid = slot_b.chid();
    let (route, reservation) =
        reserve_route_for(session, bar0, clock, chip, info_static, channels, chid)?;
    let geometry = route.ga104_geometry(bar0, chip)?;
    let chram = geometry.channel_ram + u32::from(chid) * 4;
    host.schedule = Some((route.runlist_base, geometry.channel_ram));
    let schedule = host.schedule.filter(|_| generation > 1);
    log_schedule(schedule, bar0, "tree");
    // Taken first: after a failure below the GPU may still reach the block, and the
    // missing reservation keeps this lane from ever being opened on it again.
    let private = memory.private.take().ok_or(Error::Gsp("lane context VRAM is not free"))?;
    // SAFETY: the lane owns this block and no channel borrows it: the last channel's
    // owner was dropped after its verified teardown (`Lane::into_memory`).
    let block = Dma::new(unsafe { &mut *memory.dma }, memory.dma_bus);
    let (dma, _) = ChildDma::reserve_with_ring(block, memory.method_bytes, LANE_RING_PAGES)?;
    let commands = command_spans(&dma.command)?;

    let mut owner_ctx = Box::new(ChannelContextOwner::with_private(
        golden_ref,
        golden_ref.plan().requirements,
        CONTEXT_VA,
        private,
    )?);
    let scratch = unsafe { &mut *core::ptr::addr_of_mut!(ZERO_PAGE) };
    unsafe { owner_ctx.stage_private_memory(bar0, scratch)? };

    let extent = tables_b_ref.extent();
    let context = &owner_ctx.plan().spans;
    let spans: [_; 16] = core::array::from_fn(|index| {
        if index < commands.len() {
            commands[index].clone()
        } else {
            context[index - commands.len()].clone()
        }
    });
    let image_b =
        gr_vm::stage_r535_local_image(dma.tables.cpu, extent.addr..extent.end(), &spans)?;
    stage_pages(bar0, &image_b)?;
    let mut vas_b = Box::new(R535Vas::from_local_image(&tree_b, tables_b_ref, &image_b)?);
    unsafe {
        vas_b.stage_with_pre_control(session, bar0, clock, |bar0| {
            image_b.verify_before_control(|address, page| read(bar0, &image_b, address, page))
        })?;
    }
    image_b.capture_after_control(|address, page| read(bar0, &image_b, address, page))?;
    lane_events(session, bar0, clock, Some(slot_b))?;
    log_schedule(schedule, bar0, "vas");

    unsafe { owner_ctx.accept_fresh_vas(&tree_b, &vas_b, dma.command, dma.channel, &commands)? };
    if bar0.read(chram) != 0 {
        return Err(Error::Gsp("program GR CHRAM slot occupied"));
    }
    let mut reply = None;
    unsafe {
        owner_ctx.allocate_channel_fresh(session, bar0, clock, &reservation, &route, &mut reply)?;
    }
    log_allocation_reply(LABEL, reply);
    lane_quiet(session, bar0, clock, Some(slot_b), quiet_ms)?;
    log_schedule(schedule, bar0, "allocated");
    let bound = unsafe { owner_ctx.bind_channel_fresh(session, bar0, clock)? };
    lane_quiet(session, bar0, clock, Some(slot_b), quiet_ms)?;
    log_schedule(schedule, bar0, "bound");
    let scheduled = unsafe { session.schedule_gr_channel(bar0, clock, bound)? };
    lane_quiet(session, bar0, clock, Some(slot_b), quiet_ms)?;
    log_schedule(schedule, bar0, "scheduled");
    unsafe { owner_ctx.promote(session, bar0, clock, rm_tree::FRESH_SUBDEVICE, scheduled)? };
    lane_quiet(session, bar0, clock, Some(slot_b), quiet_ms)?;
    log_schedule(schedule, bar0, "promoted");
    let promoted = owner_ctx
        .promoted_identity()
        .ok_or(Error::Gsp("program promotion missing"))?;
    let (_classes, _graphics) =
        unsafe { session.alloc_queue_objects_with_3d(bar0, clock, scheduled, promoted)? };
    let object = unsafe {
        session.alloc_compute_object(bar0, clock, scheduled, promoted, COMPUTE_OBJECT)?
    };
    lane_quiet(session, bar0, clock, Some(slot_b), quiet_ms)?;
    preempt_between_groups(session, bar0, clock, object.client(), object.channel(), slot_b);
    lane_quiet(session, bar0, clock, Some(slot_b), quiet_ms)?;

    log_schedule(schedule, bar0, "objects");
    let (get, put) = owner_ctx.observe_fresh_compute_userd(&reservation, &route, object)?;
    let before = bar0.read(chram);
    if route.runlist >= 128
        || (get, put) != (0, 0)
        || !sex_gpu_nv::fifo::gr_channel_ready(before)?
    {
        return Err(Error::Gsp("program channel not idle and empty"));
    }
    let candidate = (route.runlist << 16) | u32::from(chid);
    let mut trace = rm::WorkSubmitTokenTrace::new(object.client(), object.channel());
    let token = session.channel_work_submit_token_observed(bar0, clock, &mut trace)?;
    if token != 0 && token != candidate {
        return Err(Error::Gsp("RM token differs from runlist/CHID"));
    }
    lane_quiet(session, bar0, clock, Some(slot_b), quiet_ms)?;

    let page_tables = memory.page_tables.clone();
    let pt_pool = PageTablePool::boxed(page_tables.clone(), slot_b)?;

    // 6 GiB of the card's 8 (Fernbank asked for more than 2.4 GiB while it loaded on
    // x17 v644), else 4 GiB, 2 GiB or 256 MiB.
    // One pool for all lanes, so a program alone can still have all of it.
    if host.vram.is_none() {
        let pool = [98304u64, 65536, 32768, 4096]
            .iter()
            .find_map(|&chunks| match golden_ref.reserve_child_buffer(chunks * CHUNK, CHUNK) {
                Ok(r) => Some(r),
                Err(error) => {
                    log!("{} phase=lane_vram_pool wanted_mib={} reason={:?}", LABEL, chunks * CHUNK >> 20, error);
                    None
                }
            })
            .ok_or(sex_gpu_nv::Error::Gsp("no VRAM pool for the program lanes"))?;
        let extent = Box::leak(Box::new(pool)).extent();
        log!("{} phase=lane_vram_pool shared=1 mib={}", LABEL, extent.size >> 20);
        host.vram = Some(alloc::rc::Rc::new(core::cell::RefCell::new(
            ProgramVram::boxed(extent.addr..extent.end())?)));
    }
    let vram = host.vram.clone().ok_or(Error::Gsp("no VRAM pool for the program lanes"))?;

    if host.irq.is_none() {
        host.irq = (|| -> Option<super::nvk_v3_fixture::NonstallIrq> {
            let lease = device::at_slot(n::SLOT)?;
            if lease.vectors == 0 {
                return None;
            }
            let table = session.interrupt_table(bar0, clock, info_static).ok()?;
            let route = table.graphics_nonstall().ok()?;
            let _stale = route.prepare(bar0).ok()?;
            let _ = device::irq_take();
            route.arm(bar0);
            if device::irq_unmask(n::SLOT, 0).is_err() {
                route.quiesce(bar0);
                return None;
            }
            Some(super::nvk_v3_fixture::NonstallIrq {
                route,
                bits: lease.bits(),
            })
        })();
    }
    let nonstall_irq = host.irq;

    let owner = Box::into_raw(owner_ctx);
    // SAFETY: freed only by `Lane::into_memory`, after `service`, its one borrower.
    let channel = unsafe {
        (*owner).into_v3_channel(bar0, chip, &vas_b, &reservation, &route, object, token)?
    };
    let tables = super::nvk_v3_fixture::Tables {
        local: image_b.local_extent(),
        root: image_b.levels()[0].physical,
    };
    let epoch = sex_pdx::crash_log::self_epoch().unwrap_or(1);
    let service = super::nvk_v3_fixture::Service::boxed(
        channel,
        epoch,
        tables,
        PROGRAM_ENGINES,
        Some(pt_pool),
        nonstall_irq,
    );
    let mut service = service.on_lane(lane);
    service.attach_vram_pool(vram, slot_b);

    log!(
        "{} phase=service_ready lane={} slot={} chid={} generation={} epoch={} engines={:#x} pt_vram={:#x}+{:#x} msi={}",
        LABEL,
        lane,
        slot_b.index(),
        chid,
        generation,
        epoch,
        PROGRAM_ENGINES,
        page_tables.start,
        page_tables.end - page_tables.start,
        nonstall_irq.is_some() as u8
    );

    let client = object.client();
    let ch = object.channel();
    let obj = object.object();
    let vas_attached = vas_b.attached_identity() == Some((client, r535_vas::VAS_HANDLE));
    Ok(OpenedLane {
        service,
        client,
        channel: ch,
        object: obj,
        vas_attached,
        tree: tree_b,
        reservation,
        owner,
    })
}
