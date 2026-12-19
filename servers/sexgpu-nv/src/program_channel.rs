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
    program_slot::ProgramSlot,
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
        use sex_gpu_nv::{
            program_vram::{ProgramVram, CHUNK},
            vas_map::PageTablePool,
        };
        use sex_pdx::{device, nvidia_gpu as n};
        graphics_smoke::clean_vtd().unwrap_or_else(|error| stop(LABEL, "b_vtd", error));
        let tables = super::nvk_v3_fixture::Tables {
            local: b.image.local_extent(),
            root: b.image.levels()[0].physical,
        };
        // Reserve an 8 MiB cleared-on-demand VRAM pool for dynamic GA104 page tables
        // covering Mesa NVK's VA_USABLE (0x1_2000_0000..1<<38) and VA_REPLAY ranges.
        let pt_pool_res = golden
            .reserve_child_buffer(128 * CHUNK, CHUNK)
            .unwrap_or_else(|error| stop(LABEL, "b_pt_pool", error));
        let pt_ext = pt_pool_res.extent();
        let pt_pool = PageTablePool::boxed(pt_ext.addr..pt_ext.end(), slot_b)
            .unwrap_or_else(|error| stop(LABEL, "b_pt_vram", error));
        // Reserve a 2 GiB (32768 * 64 KiB) GDDR6 DEVICE_LOCAL VRAM pool for program allocations.
        let prog_vram_res = golden
            .reserve_child_buffer(32768 * CHUNK, CHUNK)
            .unwrap_or_else(|error| stop(LABEL, "b_prog_vram_pool", error));
        let prog_vram_ext = prog_vram_res.extent();
        let prog_vram = ProgramVram::boxed(prog_vram_ext.addr..prog_vram_ext.end())
            .unwrap_or_else(|error| stop(LABEL, "b_prog_vram", error));
        // Arm the Graphics non-stall MSI vector (proved in irq-run1) for low-latency
        // WaitPoint wakes when the GPU lease provides an MSI vector.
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
        let channel = unsafe {
            b.owner.into_v3_channel(
                bar0, chip, &b.vas, &b.reservation, &b.route, b.object, b.token,
            )
        }
        .unwrap_or_else(|error| stop(LABEL, "b_v3_channel", error));
        let epoch = sex_pdx::crash_log::self_epoch().unwrap_or(1);
        log!(
            "{} phase=b_serving slot={} chid={} epoch={} engines={:#x} pt_vram={:#x}+{:#x} msi={}",
            LABEL,
            slot_b.index(),
            slot_b.chid(),
            epoch,
            PROGRAM_ENGINES,
            pt_ext.addr,
            pt_ext.size,
            nonstall_irq.is_some() as u8
        );
        let mut service = super::nvk_v3_fixture::Service::boxed(
            channel,
            epoch,
            tables,
            PROGRAM_ENGINES,
            Some(pt_pool),
            nonstall_irq,
        );
        service.attach_vram_pool(prog_vram, slot_b);
        core::hint::black_box((&tree_b, &tables_b, &pt_pool_res, &prog_vram_res));
        super::nvk_v3_fixture::serve(&mut service, session, bar0, &mut clock)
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

/// One NVK v3 lane: a whole program slot (RM client tree, VAS, C56F channel with the
/// NVK queue objects, page-table and VRAM pools) serving one Vulkan program.
#[cfg(feature = "nvk-program-service")]
pub(super) struct Lane<'a> {
    pub service: alloc::boxed::Box<super::nvk_v3_fixture::Service<'a>>,
    client: u32,
    channel: u32,
    object: u32,
    vas_attached: bool,
}

/// Lanes app programs may open: the last lane is kept for PD53's own clients
/// (the RTX desktop compositor), so app Opens never land on it.
#[cfg(feature = "nvk-program-service")]
pub(super) const APP_LANES: usize = 3;
/// Program slots opened as lanes (slot 1 + k is lane k).
#[cfg(feature = "nvk-program-service")]
const LANES: usize = super::nvk_v3_fixture::MAX_LANES;

/// Live production NVK v3 runtime initialized inside `release_when_asked` /
/// `serve_until_release` when `nvk-program-service` is active: one lane per
/// Vulkan program, so programs never share a GPU address space.
#[cfg(feature = "nvk-program-service")]
pub(super) struct LiveNvkV3<'a> {
    pub lanes: alloc::vec::Vec<Lane<'a>>,
    pub clock: GuardClock,
    /// Runtime DMA the lanes left over (Organza's pushbuffer and readback).
    pub spare_dma: Option<Dma<'static>>,
}

#[cfg(feature = "nvk-program-service")]
impl<'a> LiveNvkV3<'a> {
    /// The lane for a v3 call: the caller's own; an Open takes the first app lane
    /// with no client (None = all busy); anything else goes to lane 0.
    fn lane_for(&self, m: &sex_pdx::PdxMessage) -> Option<usize> {
        if let Some(i) = self.lanes.iter().position(|l| l.service.client_idx(m.caller_pd).is_some()) {
            return Some(i);
        }
        let call = sex_pdx::nvidia_gpu::v3::Call::decode(sex_pdx::nvidia_gpu::v3::Wire { opcode: m.type_id, args: [m.arg0, m.arg1, m.arg2] });
        if matches!(call, Ok(sex_pdx::nvidia_gpu::v3::Call::Open)) {
            return (0..self.lanes.len().min(APP_LANES)).find(|&i| self.lanes[i].service.active_client_count() == 0);
        }
        Some(0)
    }

    pub(super) fn handle(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, m: sex_pdx::PdxMessage) -> u64 {
        match self.lane_for(&m) {
            Some(i) => self.lanes[i].service.handle(session, bar0, &mut self.clock, m),
            None => {
                log!("{} phase=lanes_full caller={}", LABEL, m.caller_pd);
                sex_pdx::nvidia_gpu::v3::BUSY
            }
        }
    }

    pub(super) fn owner_exit(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, pd: u32, task: u32) {
        let i = self.lanes.iter().position(|l| l.service.client_idx(pd).is_some()).unwrap_or(0);
        self.lanes[i].service.owner_exit(session, bar0, &mut self.clock, pd, task);
    }

    /// App clients only: PD53's own lane (Organza) is not a client. It never keeps
    /// the GPU wanted or a release busy; Organza gives its loans back itself before
    /// close_for_release (x17 v530: every release was refused with holds=1).
    pub(super) fn active_client_count(&self) -> usize {
        self.lanes.iter().take(APP_LANES).map(|l| l.service.active_client_count()).sum()
    }

    /// Lane 0 owns the non-stall MSI.
    pub(super) fn set_irq_masked(&mut self, bar0: &mut Bar0, masked: bool) {
        self.lanes[0].service.set_irq_masked(bar0, masked);
    }

    /// PD53's own lane (the last one), when it was opened.
    #[allow(dead_code)]
    pub(super) fn internal_lane(&mut self) -> Option<&mut super::nvk_v3_fixture::Service<'a>> {
        self.lanes.get_mut(APP_LANES).map(|l| &mut *l.service)
    }

    /// Quiesce MSI, stop every lane's program channel, and free their RM trees before `clean_release`.
    #[inline(never)]
    pub(super) fn close_for_release(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0) {
        self.set_irq_masked(bar0, true);
        for lane in self.lanes.iter().rev() {
            let (client, channel, object) = (lane.client, lane.channel, lane.object);
            let _ = stop_fresh_gr_channel(session, bar0, &mut self.clock, client, channel);
            let _ = session.free_receipt(bar0, &mut self.clock, client, object);
            for handle in rm::QUEUE_PEER_HANDLES.iter().rev().copied().filter(|&h| h != 0) {
                let _ = session.free_receipt(bar0, &mut self.clock, client, handle);
            }
            let _ = session.free_receipt(bar0, &mut self.clock, client, channel);
            if lane.vas_attached {
                let _ = session.free_receipt(bar0, &mut self.clock, client, r535_vas::VAS_HANDLE);
            }
            let _ = session.free_receipt(bar0, &mut self.clock, client, client);
            let _ = wait_child_quiet(session, bar0, &mut self.clock);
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
) -> Result<alloc::boxed::Box<LiveNvkV3<'static>>, Error> {
    use alloc::boxed::Box;
    use sex_gpu_nv::display_vram::DisplayVram;
    use sex_pdx::{device, nvidia_gpu as n};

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

    let golden_ref: &'static sex_gpu_nv::gr_golden::GoldenContext<'static> = Box::leak(golden);
    // One lane per Vulkan program (slots 1..=LANES). Lane 0 must open; a later lane
    // that cannot (DMA, VRAM, RM) just leaves fewer lanes.
    let mut lanes = alloc::vec::Vec::new();
    let mut dma = runtime_dma;
    for index in 0..LANES {
        let chunks = if index == 0 { [32768, 4096] } else { [8192, 2048] };
        let this = core::mem::replace(&mut dma, Dma::new(&mut [], 0));
        match open_lane(index, session, bar0, &mut clock, chip, info_static, golden_ref, &mut channels, this, chunks) {
            Ok((lane, rest)) => {
                lanes.push(lane);
                dma = rest;
            }
            Err(error) if index > 0 => {
                log!("{} phase=lane_skipped lane={} reason={:?}", LABEL, index, error);
                break;
            }
            Err(error) => return Err(error),
        }
    }
    let _ = Box::leak(channels);

    // Lane 0's completions wake this service by MSI (Graphics non-stall vector);
    // the other lanes wait with the timer.
    let nonstall_irq = (|| -> Option<super::nvk_v3_fixture::NonstallIrq> {
        let lease = device::at_slot(n::SLOT)?;
        if lease.vectors == 0 {
            return None;
        }
        let table = session.interrupt_table(bar0, &mut clock, info_static).ok()?;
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
    let msi = nonstall_irq.is_some();
    lanes[0].service.attach_irq(nonstall_irq);
    log!("{} phase=lanes count={} app_lanes={} internal_lane={} msi={}", LABEL, lanes.len(),
        lanes.len().min(APP_LANES), (lanes.len() > APP_LANES) as u8, msi as u8);
    Ok(Box::new(LiveNvkV3 { lanes, clock, spare_dma: Some(dma) }))
}

/// Opens program slot `1 + index` as NVK v3 lane `index`: its own RM client tree,
/// VAS, C56F channel with the NVK queue objects, page-table pool and VRAM pool
/// (`vram_chunks` = wanted, fallback). Returns the DMA left for the next lane.
#[cfg(feature = "nvk-program-service")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn open_lane(
    index: usize,
    session: &mut Session<'_, '_>,
    bar0: &mut Bar0,
    clock: &mut GuardClock,
    chip: Chip,
    info_static: &'static StaticInfo,
    golden_ref: &'static sex_gpu_nv::gr_golden::GoldenContext<'static>,
    channels: &mut HostCopyChannels,
    runtime_dma: Dma<'static>,
    vram_chunks: [u64; 2],
) -> Result<(Lane<'static>, Dma<'static>), Error> {
    use alloc::boxed::Box;
    use sex_gpu_nv::{program_vram::{ProgramVram, CHUNK}, vas_map::PageTablePool};
    let slot_b = ProgramSlot::new(1 + index as u8).ok_or(Error::Gsp("program slot missing"))?;
    check_events(session, bar0, clock)?;
    let mut tree_b = Box::new(RmTree::claim_program(slot_b)?);
    tree_b.open(session, bar0, clock)?;
    let tree_b_ref: &'static RmTree = Box::leak(tree_b);
    let tables_b_ref: &'static GrVramReservation = Box::leak(Box::new(
        golden_ref.reserve_child_buffer(IMAGE_BYTES as u64, PAGE as u64)?,
    ));

    let chid = slot_b.chid();
    let (route, reservation) =
        reserve_route_for(session, bar0, clock, chip, info_static, channels, chid)?;
    let geometry = route.ga104_geometry(bar0, chip)?;
    let chram = geometry.channel_ram + u32::from(chid) * 4;
    let method_bytes = session.copy_fault_method_buffer_size(bar0, clock, info_static)?;
    let (dma, rest) = ChildDma::reserve(runtime_dma, method_bytes)?;
    let commands = command_spans(&dma.command)?;

    let mut owner_ctx = Box::new(ChannelContextOwner::reserve(
        golden_ref,
        golden_ref.plan().requirements,
        CONTEXT_VA,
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
    let mut vas_b = Box::new(R535Vas::from_local_image(tree_b_ref, tables_b_ref, &image_b)?);
    unsafe {
        vas_b.stage_with_pre_control(session, bar0, clock, |bar0| {
            image_b.verify_before_control(|address, page| read(bar0, &image_b, address, page))
        })?;
    }
    image_b.capture_after_control(|address, page| read(bar0, &image_b, address, page))?;
    check_events(session, bar0, clock)?;
    let vas_b_ref: &'static mut R535Vas<'static> = Box::leak(vas_b);

    unsafe { owner_ctx.accept_fresh_vas(tree_b_ref, vas_b_ref, dma.command, dma.channel, &commands)? };
    if bar0.read(chram) != 0 {
        return Err(Error::Gsp("program GR CHRAM slot occupied"));
    }
    let mut reply = None;
    unsafe {
        owner_ctx.allocate_channel_fresh(session, bar0, clock, &reservation, &route, &mut reply)?;
    }
    log_allocation_reply(LABEL, reply);
    wait_child_quiet(session, bar0, clock)?;
    let bound = unsafe { owner_ctx.bind_channel_fresh(session, bar0, clock)? };
    wait_child_quiet(session, bar0, clock)?;
    let scheduled = unsafe { session.schedule_gr_channel(bar0, clock, bound)? };
    wait_child_quiet(session, bar0, clock)?;
    unsafe { owner_ctx.promote(session, bar0, clock, rm_tree::FRESH_SUBDEVICE, scheduled)? };
    wait_child_quiet(session, bar0, clock)?;
    let promoted = owner_ctx
        .promoted_identity()
        .ok_or(Error::Gsp("program promotion missing"))?;
    let (_classes, _graphics) =
        unsafe { session.alloc_queue_objects_with_3d(bar0, clock, scheduled, promoted)? };
    let object = unsafe {
        session.alloc_compute_object(bar0, clock, scheduled, promoted, COMPUTE_OBJECT)?
    };
    wait_child_quiet(session, bar0, clock)?;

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
    wait_child_quiet(session, bar0, clock)?;

    let pt_pool_res = Box::leak(Box::new(golden_ref.reserve_child_buffer(if index == 0 { 256 } else { 128 } * CHUNK, CHUNK)?));
    let pt_ext = pt_pool_res.extent();
    let pt_pool = PageTablePool::boxed(pt_ext.addr..pt_ext.end(), slot_b)?;

    let prog_vram_res = match golden_ref.reserve_child_buffer(vram_chunks[0] * CHUNK, CHUNK) {
        Ok(r) => Box::leak(Box::new(r)),
        Err(_) => Box::leak(Box::new(golden_ref.reserve_child_buffer(vram_chunks[1] * CHUNK, CHUNK)?)),
    };
    let prog_vram_ext = prog_vram_res.extent();
    let prog_vram = ProgramVram::boxed(prog_vram_ext.addr..prog_vram_ext.end())?;


    let owner_ctx_ref = Box::leak(owner_ctx);
    let res_ref = Box::leak(Box::new(reservation));
    let route_ref = Box::leak(Box::new(route));
    let channel = unsafe {
        owner_ctx_ref.into_v3_channel(bar0, chip, vas_b_ref, res_ref, route_ref, object, token)?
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
        None,
    );
    service.attach_vram_pool(prog_vram, slot_b);
    service.set_lane(index);
    let _ = Box::leak(Box::new(image_b));

    log!(
        "{} phase=service_ready lane={} slot={} chid={} epoch={} engines={:#x} pt_vram={:#x}+{:#x} vram={:#x}+{:#x}",
        LABEL,
        index,
        slot_b.index(),
        chid,
        epoch,
        PROGRAM_ENGINES,
        pt_ext.addr,
        pt_ext.size,
        prog_vram_ext.addr,
        prog_vram_ext.size
    );

    let client = object.client();
    let ch = object.channel();
    let obj = object.object();
    let lane = Lane {
        service,
        client,
        channel: ch,
        object: obj,
        vas_attached: vas_b_ref.attached_identity() == Some((client, r535_vas::VAS_HANDLE)),
    };
    Ok((lane, rest))
}
