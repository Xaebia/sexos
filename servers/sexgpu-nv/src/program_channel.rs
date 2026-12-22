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
    gr_child_dma::ChildDma,
    display_vram::GrVramReservation,
    gr_golden::GoldenContext,
    graphics_offscreen::GraphicsObjectReceipt,
    gr_vm::{self, MappedExtent, R535LocalImage},
    pte::Access,
    program_slot::{pick_lane, ProgramSlot},
    rc_fault,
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
        read, stage_pages, stop_fresh_gr_channel, wait_child_quiet,
    },
    vtd_guard::{self, check_events, GuardClock},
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
/// 2 GiB on the first lane (a model's weights: Zebra on the RTX), 512 MiB on the rest.
#[cfg(feature = "nvk-program-service")]
const LANE_VRAM_CHUNKS: [u64; 2] = [32768, 8192];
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
    wait_child_quiet(session, bar0, clock).unwrap_or_else(|error| stop(LABEL, phase, error));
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
/// (16 MiB on lane 0, else 8) and DEVICE_LOCAL pool (2 GiB on lane 0, else 512 MiB),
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
        .unwrap_or_else(|error| stop(LABEL, "lane_vram_pool", error));
    let vram_ext = vram_res.extent();
    let vram = ProgramVram::boxed(vram_ext.addr..vram_ext.end())
        .unwrap_or_else(|error| stop(LABEL, "lane_vram", error));
    let msi = irq.is_some();
    let channel = unsafe {
        p.owner.into_v3_channel(bar0, chip, &p.vas, &p.reservation, &p.route, p.object, p.token)
    }.unwrap_or_else(|error| stop(LABEL, "lane_v3_channel", error));
    log!("{} phase=b_serving lane={} slot={} chid={} epoch={} engines={:#x} pt_vram={:#x}+{:#x} vram={:#x}+{:#x} msi={}",
        LABEL, index, slot.index(), slot.chid(), epoch, PROGRAM_ENGINES, pt_ext.addr, pt_ext.size,
        vram_ext.addr, vram_ext.size, msi as u8);
    let mut service = super::nvk_v3_fixture::Service::boxed(
        channel, epoch, tables, PROGRAM_ENGINES, Some(pt_pool), irq);
    service.set_lane(index);
    service.attach_vram_pool(vram, slot);
    (service, LaneBacking { _page_tables: pt_res, _program_vram: vram_res })
}

/// Lanes the v3 service runs. The second one is off until the x17 has proven it.
#[cfg(feature = "nvk-program-service")]
const V3_LANES: usize = 1 + cfg!(feature = "nvk-v3-multilane") as usize;

#[cfg(feature = "nvk-program-service")]
type Owner = ChannelContextOwner<'static, 'static, 'static>;

/// What every lane shares.
#[cfg(feature = "nvk-program-service")]
struct V3Host {
    golden: &'static GoldenContext<'static>,
    info: &'static StaticInfo,
    channels: alloc::boxed::Box<HostCopyChannels>,
    chip: Chip,
}

/// Memory a lane reserves once and reuses for every channel it opens, so a
/// rebuild never takes more VRAM or DMA.
#[cfg(feature = "nvk-program-service")]
struct LaneMemory {
    tables: GrVramReservation,
    page_tables: GrVramReservation,
    vram: GrVramReservation,
    /// MAIN and PATCH; the live channel's owner holds them meanwhile.
    private: Option<[GrVramReservation; 2]>,
    dma: *mut [u8],
    dma_bus: u64,
    method_bytes: u32,
}

/// One open channel and everything that must be freed with it.
#[cfg(feature = "nvk-program-service")]
struct LiveChannel {
    service: alloc::boxed::Box<super::nvk_v3_fixture::Service<'static>>,
    /// Borrowed by `service`; freed after it.
    owner: *mut Owner,
    client: u32,
    channel: u32,
    object: u32,
    vas_attached: bool,
    tree: RmTree,
    reservation: HostChannelReservation,
}

/// A production lane: its own RM tree, VAS, C56F channel and VRAM pools.
#[cfg(feature = "nvk-program-service")]
struct Lane {
    index: usize,
    slot: ProgramSlot,
    clock: GuardClock,
    memory: LaneMemory,
    generation: u32,
    next_context: u32,
    /// None once a teardown or rebuild failed: the lane then only answers LOST.
    live: Option<LiveChannel>,
}

/// The NVK v3 service inside `serve_until_release`.
#[cfg(feature = "nvk-program-service")]
pub(super) struct NvkV3Runtime {
    host: V3Host,
    lanes: [Option<Lane>; V3_LANES],
}

/// Stop the channel, free its RM objects in dependency order and take back its
/// slot and USERD key. Any reply that does not match keeps everything claimed.
#[cfg(feature = "nvk-program-service")]
#[inline(never)]
fn teardown(live: LiveChannel, host: &mut V3Host, session: &mut Session<'_, '_>, bar0: &mut Bar0,
    clock: &mut GuardClock) -> Result<(u32, [GrVramReservation; 2]), Error> {
    // Leaked on every early return: the GPU may still reach what it holds.
    let mut live = core::mem::ManuallyDrop::new(live);
    let client = live.client;
    let free = |session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock, object: u32| {
        match session.free_receipt(bar0, clock, client, object)? {
            reply if reply == (FreeReply::Object { client, object }) => Ok(reply),
            _ => Err(Error::Gsp("lane teardown FREE reply did not identify its handle")),
        }
    };
    live.service.set_irq_masked(bar0, true);
    stop_fresh_gr_channel(session, bar0, clock, client, live.channel)?;
    wait_child_quiet(session, bar0, clock)?;
    free(session, bar0, clock, live.object)?;
    for handle in rm::QUEUE_PEER_HANDLES.iter().rev().copied().filter(|&h| h != 0) {
        free(session, bar0, clock, handle)?;
    }
    free(session, bar0, clock, live.channel)?;
    wait_child_quiet(session, bar0, clock)?;
    if live.vas_attached {
        free(session, bar0, clock, r535_vas::VAS_HANDLE)?;
    }
    let root = free(session, bar0, clock, client)?;
    wait_child_quiet(session, bar0, clock)?;
    let LiveChannel { mut service, owner, tree, reservation, .. } =
        core::mem::ManuallyDrop::into_inner(live);
    tree.release_program(root).map_err(|(_, error)| error)?;
    host.channels.release_after_teardown(&reservation)?;
    let next_context = service.retire(session, bar0, clock);
    drop(service);
    // SAFETY: from Box::into_raw in `Lane::open`; its only borrower is gone.
    let owner = unsafe { alloc::boxed::Box::from_raw(owner) };
    Ok((next_context, owner.into_private()))
}

#[cfg(feature = "nvk-program-service")]
impl Lane {
    fn clients(&self) -> Option<usize> {
        self.live.as_ref().map(|live| live.service.active_client_count())
    }

    fn close(&mut self, host: &mut V3Host, session: &mut Session<'_, '_>, bar0: &mut Bar0)
        -> Result<(), Error> {
        let live = self.live.take().ok_or(Error::Gsp("lane has no channel"))?;
        let (next_context, private) = teardown(live, host, session, bar0, &mut self.clock)?;
        self.next_context = next_context;
        self.memory.private = Some(private);
        log!("{} phase=lane_teardown slot={} generation={}", LABEL, self.slot.index(), self.generation);
        Ok(())
    }

    /// If GSP-RM reported this lane's channel dead, replace the channel. Its
    /// clients lose their work and must open again. True if it had died.
    fn recover(&mut self, host: &mut V3Host, session: &mut Session<'_, '_>, bar0: &mut Bar0) -> bool {
        let died = |notice| rc_fault::route(&notice) == rc_fault::FaultRoute::Lane(self.slot);
        let (Some(live), true) = (&self.live, session.first_fault().is_some_and(died)) else {
            return false;
        };
        log!("{} phase=lane_fault slot={} notice={:?}", LABEL, self.slot.index(), session.first_fault());
        let (client, channel, chid) = (live.client, live.channel, u32::from(self.slot.chid()));
        let result = (|| {
            // The order the x17 proved: reset, clear, then the teardown.
            session.control(bar0, &mut self.clock, client, channel,
                rc_fault::CTRL_CHANNEL_RESET, &rc_fault::channel_reset_params(1, 0, 0))?;
            session.control(bar0, &mut self.clock, client, rm::SUBDEVICE,
                rc_fault::CTRL_FIFO_CLEAR_FAULTED_BIT,
                &rc_fault::clear_faulted_bit_params(1, chid, rc_fault::FIFO_FAULT_TYPE_ENGINE))?;
            session.take_fault(self.slot);
            self.close(host, session, bar0)?;
            self.open(host, session, bar0)
        })();
        if let Err(error) = result {
            log!("{} phase=lane_dead slot={} error={:?}", LABEL, self.slot.index(), error);
            core::mem::forget(self.live.take());
        }
        true
    }

    /// Reserve a lane's memory and open its first channel.
    fn new(index: usize, host: &mut V3Host, dma: &mut Option<Dma<'static>>,
        session: &mut Session<'_, '_>, bar0: &mut Bar0, mut clock: GuardClock) -> Result<Self, Error> {
        use sex_gpu_nv::program_vram::CHUNK;
        let slot = ProgramSlot::new(1 + index as u8).ok_or(Error::Gsp("no program slot for this lane"))?;
        let golden = host.golden;
        let method_bytes = session.copy_fault_method_buffer_size(bar0, &mut clock, host.info)?;
        let tail = dma.take().ok_or(Error::Gsp("no DMA left for this lane"))?;
        let (need, have) = (ChildDma::bytes(method_bytes)?, tail.len());
        let (block, rest) = tail.cpu.split_at_mut_checked(need).ok_or(Error::BufferTooSmall { need, have })?;
        *dma = Some(Dma::new(rest, tail.bus + need as u64));
        let mut lane = Self {
            index,
            slot,
            clock,
            memory: LaneMemory {
                tables: golden.reserve_child_buffer(IMAGE_BYTES as u64, PAGE as u64)?,
                private: Some(Owner::reserve_private(golden, golden.plan().requirements)?),
                page_tables: golden.reserve_child_buffer(128 * CHUNK, CHUNK)?,
                vram: golden.reserve_child_buffer(LANE_VRAM_CHUNKS[(index > 0) as usize] * CHUNK, CHUNK)
                    .or_else(|_| golden.reserve_child_buffer(4096 * CHUNK, CHUNK))?,
                dma: block,
                dma_bus: tail.bus,
                method_bytes,
            },
            generation: 0,
            next_context: 1,
            live: None,
        };
        lane.open(host, session, bar0)?;
        Ok(lane)
    }

    /// Open a fresh channel, VAS and service on this lane's slot and memory. A
    /// failure keeps the memory out of use: the GPU may still reach it.
    #[inline(never)]
    fn open(&mut self, host: &mut V3Host, session: &mut Session<'_, '_>, bar0: &mut Bar0)
        -> Result<(), Error> {
        use alloc::boxed::Box;
        use sex_gpu_nv::{program_vram::ProgramVram, vas_map::PageTablePool};
        use sex_pdx::{device, nvidia_gpu as n};
        let (golden_ref, info_static, chip, slot_b) = (host.golden, host.info, host.chip, self.slot);
        check_events(session, bar0, &mut self.clock)?;
        let mut tree_b = RmTree::claim_program(slot_b)?;
        tree_b.open(session, bar0, &mut self.clock)?;
        let chid = slot_b.chid();
        let (route, reservation) =
            reserve_route_for(session, bar0, &mut self.clock, chip, info_static, &mut host.channels, chid)?;
        let geometry = route.ga104_geometry(bar0, chip)?;
        let chram = geometry.channel_ram + u32::from(chid) * 4;
        // SAFETY: the lane owns this block, and no channel borrows it: the last one's
        // owner was dropped after its teardown, and a failed teardown never gets here.
        let block = Dma::new(unsafe { &mut *self.memory.dma }, self.memory.dma_bus);
        let (dma, _) = ChildDma::reserve(block, self.memory.method_bytes)?;
        let commands = command_spans(&dma.command)?;

        let mut owner_ctx = Box::new(ChannelContextOwner::with_private(
            golden_ref,
            golden_ref.plan().requirements,
            CONTEXT_VA,
            self.memory.private.take().ok_or(Error::Gsp("lane context VRAM is not free"))?,
        )?);
        let scratch = unsafe { &mut *core::ptr::addr_of_mut!(ZERO_PAGE) };
        unsafe { owner_ctx.stage_private_memory(bar0, scratch)? };

        let extent = self.memory.tables.extent();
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
        let mut vas_b = Box::new(R535Vas::from_local_image(&tree_b, &self.memory.tables, &image_b)?);
        unsafe {
            vas_b.stage_with_pre_control(session, bar0, &mut self.clock, |bar0| {
                image_b.verify_before_control(|address, page| read(bar0, &image_b, address, page))
            })?;
        }
        image_b.capture_after_control(|address, page| read(bar0, &image_b, address, page))?;
        check_events(session, bar0, &mut self.clock)?;
        unsafe { owner_ctx.accept_fresh_vas(&tree_b, &vas_b, dma.command, dma.channel, &commands)? };
        if bar0.read(chram) != 0 {
            return Err(Error::Gsp("program GR CHRAM slot occupied"));
        }
        let mut reply = None;
        unsafe {
            owner_ctx.allocate_channel_fresh(session, bar0, &mut self.clock, &reservation, &route, &mut reply)?;
        }
        log_allocation_reply(LABEL, reply);
        wait_child_quiet(session, bar0, &mut self.clock)?;
        let bound = unsafe { owner_ctx.bind_channel_fresh(session, bar0, &mut self.clock)? };
        wait_child_quiet(session, bar0, &mut self.clock)?;
        let scheduled = unsafe { session.schedule_gr_channel(bar0, &mut self.clock, bound)? };
        wait_child_quiet(session, bar0, &mut self.clock)?;
        unsafe { owner_ctx.promote(session, bar0, &mut self.clock, rm_tree::FRESH_SUBDEVICE, scheduled)? };
        wait_child_quiet(session, bar0, &mut self.clock)?;
        let promoted = owner_ctx
            .promoted_identity()
            .ok_or(Error::Gsp("program promotion missing"))?;
        let (_classes, _graphics) =
            unsafe { session.alloc_queue_objects_with_3d(bar0, &mut self.clock, scheduled, promoted)? };
        let object = unsafe {
            session.alloc_compute_object(bar0, &mut self.clock, scheduled, promoted, COMPUTE_OBJECT)?
        };
        wait_child_quiet(session, bar0, &mut self.clock)?;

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
        let token = session.channel_work_submit_token_observed(bar0, &mut self.clock, &mut trace)?;
        if token != 0 && token != candidate {
            return Err(Error::Gsp("RM token differs from runlist/CHID"));
        }
        wait_child_quiet(session, bar0, &mut self.clock)?;

        let pt_ext = self.memory.page_tables.extent();
        let pt_pool = PageTablePool::boxed(pt_ext.addr..pt_ext.end(), slot_b)?;
        let vram = self.memory.vram.extent();
        let prog_vram = ProgramVram::boxed(vram.addr..vram.end())?;

        // The GPU has one Graphics non-stall MSI vector, and lane 0 owns it. Other
        // lanes poll on the timer.
        let nonstall_irq = (|| -> Option<super::nvk_v3_fixture::NonstallIrq> {
            let lease = device::at_slot(n::SLOT)?;
            if self.index != 0 || lease.vectors == 0 {
                return None;
            }
            let table = session.interrupt_table(bar0, &mut self.clock, info_static).ok()?;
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

        let owner = Box::into_raw(owner_ctx);
        let channel = unsafe {
            (*owner).into_v3_channel(bar0, chip, &vas_b, &reservation, &route, object, token)?
        };
        let tables = super::nvk_v3_fixture::Tables {
            local: image_b.local_extent(),
            root: image_b.levels()[0].physical,
        };
        let epoch = sex_pdx::crash_log::self_epoch().unwrap_or(1);
        let mut service = super::nvk_v3_fixture::Service::boxed(
            channel,
            epoch,
            tables,
            PROGRAM_ENGINES,
            Some(pt_pool),
            nonstall_irq,
        );
        service.set_lane(self.index);
        service.set_next_context(self.next_context);
        service.attach_vram_pool(prog_vram, slot_b);
        self.generation += 1;

        log!(
            "{} phase=service_ready lane={} slot={} chid={} generation={} epoch={} engines={:#x} pt_vram={:#x}+{:#x} msi={}",
            LABEL,
            self.index,
            slot_b.index(),
            chid,
            self.generation,
            epoch,
            PROGRAM_ENGINES,
            pt_ext.addr,
            pt_ext.size,
            nonstall_irq.is_some() as u8
        );

        let client = object.client();
        self.live = Some(LiveChannel {
            service,
            owner,
            client,
            channel: object.channel(),
            object: object.object(),
            vas_attached: vas_b.attached_identity() == Some((client, r535_vas::VAS_HANDLE)),
            tree: tree_b,
            reservation,
        });
        Ok(())
    }
}

#[cfg(feature = "nvk-program-service")]
impl NvkV3Runtime {
    pub(super) fn active_client_count(&self) -> usize {
        self.lanes.iter().flatten().filter_map(Lane::clients).sum()
    }

    pub(super) fn set_irq_masked(&mut self, bar0: &mut Bar0, masked: bool) {
        for live in self.lanes.iter_mut().flatten().filter_map(|lane| lane.live.as_mut()) {
            live.service.set_irq_masked(bar0, masked);
        }
    }

    /// Run `call` on the lane that serves `caller`, seeing only that lane's
    /// faults, then replace the lane's channel if it died. None if no lane
    /// could answer or the answer died with the channel.
    fn on_lane<T>(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, caller: u32,
        call: impl FnOnce(&mut super::nvk_v3_fixture::Service<'static>, &mut Session<'_, '_>,
            &mut Bar0, &mut GuardClock) -> T) -> Option<T> {
        let own = self.lanes.iter().position(|lane| lane.as_ref().and_then(|lane| lane.live.as_ref())
            .is_some_and(|live| live.service.client_idx(caller).is_some()));
        let clients = self.lanes.each_ref().map(|lane| lane.as_ref().and_then(Lane::clients));
        let lane = self.lanes[pick_lane(&clients, own)?].as_mut()?;
        let service = &mut lane.live.as_mut()?.service;
        session.lane = Some(lane.slot);
        let value = call(service, session, bar0, &mut lane.clock);
        let died = lane.recover(&mut self.host, session, bar0);
        session.lane = None;
        (!died).then_some(value)
    }

    pub(super) fn handle(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0,
        m: sex_pdx::PdxMessage) -> u64 {
        self.on_lane(session, bar0, m.caller_pd, |service, session, bar0, clock|
            service.handle(session, bar0, clock, m)).unwrap_or(sex_pdx::nvidia_gpu::v3::LOST)
    }

    pub(super) fn owner_exit(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0,
        target: u32, task: u32) {
        self.on_lane(session, bar0, target, |service, session, bar0, clock|
            service.owner_exit(session, bar0, clock, target, task));
    }

    /// Free every lane before `clean_release`.
    #[inline(never)]
    pub(super) fn close_for_release(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0) {
        for lane in self.lanes.iter_mut().flatten() {
            let result = lane.close(&mut self.host, session, bar0);
            log!("{} phase=release_teardown slot={} result={:?}", LABEL, lane.slot.index(), result);
        }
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
) -> Result<alloc::boxed::Box<NvkV3Runtime>, Error> {
    use alloc::boxed::Box;
    use sex_gpu_nv::display_vram::DisplayVram;

    let baseline = vtd_guard::establish_baseline(session, bar0, LABEL)?;
    if baseline.drained != 0 || baseline.page_zero_reads != 0 || baseline.unit_overflows != Some(0) {
        return Err(Error::Gsp("nvk v3 requires zero VT-d faults"));
    }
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
    let mut channels = Box::new(unsafe { HostCopyChannels::new() });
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

    let mut host = V3Host { golden: Box::leak(golden), info: info_static, channels, chip };
    let mut dma = Some(runtime_dma);
    let mut lanes = [const { None }; V3_LANES];
    for (index, lane) in lanes.iter_mut().enumerate() {
        match Lane::new(index, &mut host, &mut dma, session, bar0, GuardClock(baseline, LABEL)) {
            Ok(opened) => *lane = Some(opened),
            Err(error) if index == 0 => return Err(error),
            Err(error) => log!("{} phase=lane_unavailable lane={} error={:?}", LABEL, index, error),
        }
    }
    Ok(Box::new(NvkV3Runtime { host, lanes }))
}
