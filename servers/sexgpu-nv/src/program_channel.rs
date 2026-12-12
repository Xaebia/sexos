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
//! object FREEs, channel, VAS, root) and return its slot, then serve NVK v3
//! rings on program 1's channel (all five engines): `run nvkpin` EXECs its
//! own pushbuffers there, including a 3D report semaphore.

use sex_gpu_nv::{
    channel::{HostChannelReservation, HostCopyChannels},
    chip::Chip,
    fifo::GrRoute,
    gr_channel_context::ChannelContextOwner,
    gr_child_dma::ChildDma,
    display_vram::GrVramReservation,
    gr_golden::GoldenContext,
    gr_vm::{self, R535LocalImage},
    program_slot::ProgramSlot,
    r535_vas::{self, R535Vas},
    rm::{self, FreeReply, Session, StaticInfo},
    rm_tree::{self, RmTree},
    Dma, Error, Mmio,
};
use sex_pdx::serial_record as log;

use super::{
    compute_child::{command_spans, log_allocation_reply, reserve_route_for, CONTEXT_VA},
    graphics_fresh_vas::{
        read, stage_pages, stop, stop_control, stop_fresh_gr_channel, wait_child_quiet,
        wait_fresh_control,
    },
    graphics_smoke,
    vtd_guard::{self, check_events, GuardClock},
    Bar0,
};

const LABEL: &str = "[nvidia.nvk.program]";
const PAGE: usize = 4096;
const IMAGE_BYTES: usize = gr_vm::TABLE_PAGES * PAGE;
const COMPUTE_OBJECT: u32 = 0xbeff_00c0;

static mut ZERO_PAGE: [u8; PAGE] = [0; PAGE];

/// One open program: everything here stays pinned until `close` proves the
/// channel stopped and RM freed its whole tree.
struct Program<'t, 'g, 'e> {
    slot: ProgramSlot,
    route: GrRoute,
    reservation: HostChannelReservation,
    image: R535LocalImage<'static>,
    vas: R535Vas<'t>,
    owner: ChannelContextOwner<'g, 'e, 'static>,
    object: rm::ComputeObjectReceipt,
    token: u32,
}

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
    let (mut a, tail) = open(slot_a, session, bar0, &mut clock, chip, info, golden,
        &tree_a, &tables_a, tail, channels);
    let tree_b = open_tree(slot_b, session, bar0, &mut clock);
    let tables_b = reserve_tables(slot_b, golden);
    let (mut b, _tail) = open(slot_b, session, bar0, &mut clock, chip, info, golden,
        &tree_b, &tables_b, tail, channels);
    log!("{} phase=both_open a_client={:#x} a_chid={} b_client={:#x} b_chid={} vas={:#x} roots={:#x},{:#x}",
        LABEL, slot_a.client(), slot_a.chid(), slot_b.client(), slot_b.chid(),
        r535_vas::VAS_HANDLE, a.image.levels()[0].physical, b.image.levels()[0].physical);

    control(&mut a, session, bar0, &mut clock, chip);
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
    graphics_smoke::clean_vtd().unwrap_or_else(|error| stop(LABEL, "b_vtd", error));
    // Program 1's channel now serves NVK v3 rings: `run nvkpin` binds its
    // own page and EXECs a host-semaphore push and a 3D (C797) report
    // semaphore push from it on this channel.
    let tables = super::nvk_v3_fixture::Tables {
        local: b.image.local_extent(), root: b.image.levels()[0].physical,
    };
    let channel = unsafe { b.owner.into_v3_channel(
        bar0, chip, &b.vas, &b.reservation, &b.route, b.object, b.token) }
        .unwrap_or_else(|error| stop(LABEL, "b_v3_channel", error));
    log!("{} phase=b_serving slot={} chid={} engines={:#x} (copy,2d,3d,m2mf,compute)",
        LABEL, slot_b.index(), slot_b.chid(), PROGRAM_ENGINES);
    let service = super::nvk_v3_fixture::Service::new(channel, 1, tables, PROGRAM_ENGINES);
    core::hint::black_box((&tree_b, &tables_b));
    super::nvk_v3_fixture::serve(service, session, bar0, &mut clock)
}

/// Every engine the NVK queue objects on a program channel serve.
const PROGRAM_ENGINES: u64 = {
    use sex_pdx::nvidia_gpu::v3;
    v3::ENGINE_COPY | v3::ENGINE_2D | v3::ENGINE_3D | v3::ENGINE_M2MF | v3::ENGINE_COMPUTE
};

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

fn reserve_tables(slot: ProgramSlot, golden: &GoldenContext<'_>) -> GrVramReservation {
    let tables = golden.reserve_child_buffer(IMAGE_BYTES as u64, PAGE as u64)
        .unwrap_or_else(|error| stop(LABEL, "tables", error));
    log!("{} phase=tables slot={} vram={:#x} bytes={}", LABEL, slot.index(),
        tables.extent().addr, IMAGE_BYTES);
    tables
}

#[allow(clippy::too_many_arguments)]
fn open<'t, 'g, 'e>(
    slot: ProgramSlot, session: &mut Session<'_, '_>, bar0: &mut Bar0,
    clock: &mut GuardClock, chip: Chip, info: &StaticInfo,
    golden: &'g GoldenContext<'e>, tree: &'t RmTree, tables: &'t GrVramReservation,
    tail: Dma<'static>, channels: &mut HostCopyChannels,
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
    let spans: [_; 16] = core::array::from_fn(|index| {
        if index < commands.len() { commands[index].clone() }
        else { context[index - commands.len()].clone() }
    });
    let image = gr_vm::stage_r535_local_image(dma.tables.cpu, extent.addr..extent.end(), &spans)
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
    let classes = unsafe { session.alloc_queue_peer_objects(bar0, clock, scheduled, promoted) }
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
    (Program { slot, route, reservation, image, vas, owner, object, token }, rest)
}

fn control(p: &mut Program<'_, '_, '_>, session: &mut Session<'_, '_>, bar0: &mut Bar0,
    clock: &mut GuardClock, chip: Chip) {
    let label = if p.slot.index() == 0 { "[nvidia.nvk.program.0]" } else { "[nvidia.nvk.program.1]" };
    check_events(session, bar0, clock)
        .unwrap_or_else(|error| stop(label, "pre_control_events", error));
    // SAFETY: VAS, object, token and reservation all belong to this open
    // program and stay pinned until its verified close.
    let control = unsafe { p.owner.submit_fresh_compute_control(
        bar0, chip, &p.vas, &p.reservation, &p.route, p.object, p.token) }
        .unwrap_or_else(|error| stop_control(label, "publication", error, false));
    let started = sex_pdx::get_ticks();
    wait_fresh_control(label, session, bar0, clock, &control, started, chip, &p.route, p.slot.chid());
    log!("{} complete slot={} chid={} submission=control_fenced", label, p.slot.index(), p.slot.chid());
}

/// STOP, then FREE compute object, queue peers, channel, VAS and root, each
/// reply correlated. Returns the root FREE reply that releases the slot.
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

fn quiet(session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock, phase: &str) {
    wait_child_quiet(session, bar0, clock).unwrap_or_else(|error| stop(LABEL, phase, error));
}
