// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Owned, unpublished input/output/fence pages for one GA104 compute trial.
//!
//! The eight-page layout matches the child GR command span checked by
//! `ChannelContextOwner::stage_and_attach`: program, root, QMD, scratch,
//! output, push, fence and GPFIFO. One scalar input occupies otherwise unused
//! space after the 0x280-byte root constant table. No shader, QMD or GPFIFO
//! is installed here. The caller moves the returned DMA lease into the child
//! channel owner and retains it on timeout until verified teardown/reset.

use crate::{
    compute_probe::{Draft, Windows},
    copy_userd::CopyUserd,
    display_vram::{CopyVramReservation, GrVramReservation},
    gr_channel_context::ChannelContextOwner,
    gr_vm::{ExecutionResource, MappedExtent},
    pramin,
    pte::{Access, Aperture},
    rm::{ComputeObjectReceipt, GrScheduleReceipt},
    Dma, Error, Mmio,
};
use core::{
    ops::Range,
    sync::atomic::{fence, Ordering},
};
use sex_satin::{qmd, root::Root};

pub(crate) const PAGE: usize = 4096;
pub const COMMAND_BYTES: usize = 8 * PAGE;
pub const SLM_TPC_STRIDE: usize = 0x8000;
pub const MAX_DIAGNOSTIC_SLM_BYTES: usize = 16 * 1024 * 1024;
const SET0_OFFSET: usize = PAGE + 0x800;
const MESA_ROOT_SET0_ADDRESS: usize = 296;
pub(crate) const MESA_FIXTURE_VA: u64 = 0x0060_0000;

pub(crate) fn valid_command_va(base: u64) -> bool {
    base != 0 && base % (1 << 21) == 0 && base <= (1 << 40) - COMMAND_BYTES as u64
}
const INPUT_OFFSET: usize = PAGE + 0x300;
const OUTPUT_OFFSET: usize = 4 * PAGE;
pub(crate) const MESA_INPUT_OFFSET: usize = 4 * PAGE;
const MESA_OUTPUT_OFFSET: usize = MESA_INPUT_OFFSET + 4;
const MESA_GUARD_OFFSET: usize = MESA_OUTPUT_OFFSET + 4;
const MESA_GUARD: u32 = 0x513b_a710;
/// First page of the slot-15 resource window, below the GR context base.
pub const EXTERNAL_ADD_ONE_VA: u64 = 0x01e0_0000;
pub(crate) const PUSH_OFFSET: usize = 5 * PAGE;
pub(crate) const FENCE_OFFSET: usize = 6 * PAGE;
pub(crate) const RING_OFFSET: usize = 7 * PAGE;
// Match the pinned R535/NVK compute_add_one workload's scalar words. This
// aligns the application-level witness; its captured root/QMD/program bytes
// are still required before a SexOS dispatch may be published.
pub const R535_ORACLE_INPUT: u32 = 0xa5a5_5a59;
const OUTPUT_SENTINEL: u32 = 0xdeca_fbad;
pub const R535_ORACLE_OUTPUT: u32 = R535_ORACLE_INPUT.wrapping_add(1);

const MESA_PROGRAM: &[u8; 192] = include_bytes!(
    "../../../scripts/ga104_nak_sm86/fixture/compute_add_one.sm86.bin"
);
const MESA_ROOT: &[u8; 2048] = include_bytes!(
    "../../../scripts/ga104_nak_sm86/fixture/compute_add_one.nvk-root.bin"
);
const MESA_SET0: &[u8; 64] = include_bytes!(
    "../../../scripts/ga104_nak_sm86/fixture/compute_add_one.nvk-set0.bin"
);
const MESA_QMD: &[u8; 256] = include_bytes!(
    "../../../scripts/ga104_nak_sm86/fixture/compute_add_one.nak-qmd.bin"
);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    New,
    Prepared,
    Staged,
}

pub struct ComputePages<'a> {
    dma: Dma<'a>,
    base_va: u64,
    phase: Phase,
    token: u32,
    scratch_window: Option<Range<u64>>,
}

impl<'a> ComputePages<'a> {
    pub fn new(dma: Dma<'a>, base_va: u64) -> Result<Self, Error> {
        if dma.bus == 0
            || dma.bus % PAGE as u64 != 0
            || dma.len() != COMMAND_BYTES
            || dma.cpu.as_ptr().align_offset(core::mem::align_of::<u32>()) != 0
            || !dma
                .bus
                .checked_add(COMMAND_BYTES as u64)
                .is_some_and(|end| end <= 1 << 47)
            || !valid_command_va(base_va)
        {
            return Err(Error::Gsp("invalid owned compute command pages"));
        }
        Ok(Self {
            dma,
            base_va,
            phase: Phase::New,
            token: 0,
            scratch_window: None,
        })
    }

    /// Prepare the root ABI's input/output descriptors and distinct initial
    /// output/fence values. The intended tiny shader computes `input + 1`;
    /// hardware execution remains unavailable until its exact GA104 program,
    /// QMD and push bytes are validated against a dispatch oracle.
    pub fn prepare(&mut self, input: u32, token: u32) -> Result<PreparedPlan, Error> {
        if self.phase != Phase::New
            || token == 0
            || token == OUTPUT_SENTINEL
            || input.wrapping_add(1) == OUTPUT_SENTINEL
        {
            return Err(Error::Gsp(
                "compute pages already prepared or invalid fence",
            ));
        }
        let va = |offset| self.base_va + offset as u64;
        let page = |index| va(index * PAGE);
        let mut root = Root::default();
        root.set_groups([1, 1, 1]);
        root.set_buffer(0, page(1) + 0x300, 4)
            .map_err(|_| Error::Gsp("invalid compute input descriptor"))?;
        root.set_buffer(1, page(4), 4)
            .map_err(|_| Error::Gsp("invalid compute output descriptor"))?;
        self.phase = Phase::Prepared;
        self.token = token;
        self.dma.cpu.fill(0);
        for (index, word) in root.0.iter().enumerate() {
            self.dma.cpu[PAGE + index * 4..PAGE + index * 4 + 4]
                .copy_from_slice(&word.to_le_bytes());
        }
        self.dma.cpu[INPUT_OFFSET..INPUT_OFFSET + 4].copy_from_slice(&input.to_le_bytes());
        self.dma.cpu[OUTPUT_OFFSET..OUTPUT_OFFSET + 4]
            .copy_from_slice(&OUTPUT_SENTINEL.to_le_bytes());
        fence(Ordering::Release);
        let windows = Windows {
            program: page(0)..page(1),
            root: page(1)..page(2),
            qmd: page(2)..page(3),
            scratch: page(3)..page(4),
            output: page(4)..page(5),
            push: va(PUSH_OFFSET)..va(FENCE_OFFSET),
            fence: va(FENCE_OFFSET)..va(RING_OFFSET),
        };
        let spans = core::array::from_fn(|index| {
            let physical = self.dma.bus + (index * PAGE) as u64;
            MappedExtent {
                gpu_va: page(index),
                backing: physical..physical + PAGE as u64,
                aperture: Aperture::CoherentSystem,
                access: if matches!(index, 2 | 3 | 4 | 6 | 7) {
                    Access::ReadWrite
                } else {
                    Access::ReadOnly
                },
                privileged: false,
            }
        });
        Ok(PreparedPlan {
            bus: self.dma.bus,
            cpu_address: self.dma.cpu.as_ptr() as usize,
            windows,
            ring: va(RING_OFFSET)..va(COMMAND_BYTES),
            spans,
            input_va: page(1) + 0x300,
            input,
            expected: input.wrapping_add(1),
            token,
            scratch: None,
        })
    }

    /// Prepare the exact scalar input and output sentinel used by the pinned
    /// Linux R535 no-dispatch/dispatch pair. This does not install a shader.
    pub fn prepare_r535_oracle(&mut self, token: u32) -> Result<PreparedPlan, Error> {
        self.prepare(R535_ORACLE_INPUT, token)
    }

    /// Prepare the scalar witness with a separately owned NVK local-memory
    /// allocation. Mesa 25.0.3 accounts one 32 KiB-aligned stride per TPC;
    /// the caller keeps `scratch` alive beside the command DMA until reset or
    /// verified teardown.
    pub fn prepare_r535_oracle_with_scratch(
        &mut self,
        token: u32,
        scratch: &ScratchPages<'_>,
    ) -> Result<PreparedPlan, Error> {
        let mut plan = self.prepare_r535_oracle(token)?;
        plan.windows.scratch = scratch.window.clone();
        plan.scratch = Some(scratch.identity());
        self.scratch_window = Some(scratch.window.clone());
        Ok(plan)
    }

    /// Prepare the exact Mesa shader storage ABI: input at byte zero and
    /// output at byte four of one separately writable storage page.
    pub fn prepare_mesa_fixture_with_scratch(
        &mut self,
        token: u32,
        scratch: &ScratchPages<'_>,
    ) -> Result<PreparedPlan, Error> {
        self.prepare_mesa_input(R535_ORACLE_INPUT, token, scratch)
    }

    fn prepare_mesa_input(&mut self, input: u32, token: u32, scratch: &ScratchPages<'_>) -> Result<PreparedPlan, Error> {
        let plan = self.prepare_mesa_layout(input, token, scratch)?;
        self.dma.cpu[MESA_INPUT_OFFSET..MESA_INPUT_OFFSET + 4]
            .copy_from_slice(&input.to_le_bytes());
        self.dma.cpu[MESA_OUTPUT_OFFSET..MESA_OUTPUT_OFFSET + 4]
            .copy_from_slice(&mesa_sentinel(input).to_le_bytes());
        self.dma.cpu[MESA_GUARD_OFFSET..MESA_GUARD_OFFSET + 4]
            .copy_from_slice(&MESA_GUARD.to_le_bytes());
        fence(Ordering::Release);
        Ok(plan)
    }

    fn prepare_mesa_layout(&mut self, input: u32, token: u32, scratch: &ScratchPages<'_>) -> Result<PreparedPlan, Error> {
        let scratch_bus = scratch.dma.bus;
        if (self.base_va < scratch.window.end
            && scratch.window.start < self.base_va + COMMAND_BYTES as u64)
            || (self.dma.bus < scratch_bus + scratch.bytes() as u64
                && scratch_bus < self.dma.bus + COMMAND_BYTES as u64)
        {
            return Err(Error::Gsp("compute command and scratch overlap"));
        }
        let mut plan = self.prepare_r535_oracle_with_scratch(token, scratch)?;
        plan.input = input;
        plan.expected = input.wrapping_add(1);
        plan.input_va = self.base_va + MESA_INPUT_OFFSET as u64;
        Ok(plan)
    }

    /// Stage a source-produced program together with the already independently
    /// encoded QMD and C7C0 push. This remains unpublished: it deliberately
    /// cannot write the GPFIFO page, USERD, or a doorbell. The caller must bind
    /// the program bytes to pinned NAK source/version metadata before treating
    /// them as executable evidence.
    pub fn stage_unpublished(&mut self, draft: &Draft, program: &[u8]) -> Result<(), Error> {
        if self.phase != Phase::Prepared
            || program.is_empty()
            || program.len() > PAGE
            || program.len() % 16 != 0
            || draft.program_va() != self.base_va
            || draft.root_va() != self.base_va + PAGE as u64
            || draft.qmd_va() != self.base_va + (2 * PAGE) as u64
            || draft.push_va() != self.base_va + PUSH_OFFSET as u64
            || self.scratch_window.as_ref() != Some(draft.scratch())
            || draft.fence_token() != self.token
            || draft.packet().len() * 4 > PAGE
        {
            return Err(Error::Gsp(
                "compute fixture does not match owned command pages",
            ));
        }
        self.dma.cpu[..program.len()].copy_from_slice(program);
        let qmd = draft.qmd().bytes();
        self.dma.cpu[2 * PAGE..2 * PAGE + qmd.len()].copy_from_slice(&qmd);
        for (index, word) in draft.packet().iter().enumerate() {
            let offset = PUSH_OFFSET + index * 4;
            self.dma.cpu[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
        }
        fence(Ordering::Release);
        self.phase = Phase::Staged;
        Ok(())
    }

    /// Install the clean-rebuilt Mesa 25.0.3 fixture at the owned addresses.
    /// The generated Satin QMD must match the Mesa oracle with only the
    /// program and constant-buffer addresses relocated.
    pub fn stage_mesa_fixture(&mut self, draft: &Draft) -> Result<(), Error> {
        self.stage_mesa_storage(draft, self.base_va + MESA_INPUT_OFFSET as u64)
    }

    fn stage_mesa_storage(&mut self, draft: &Draft, storage: u64) -> Result<(), Error> {
        if draft.qmd().bytes() != mesa_qmd(self.base_va)? {
            return Err(Error::Gsp("Satin QMD differs from Mesa fixture"));
        }
        self.stage_unpublished(draft, MESA_PROGRAM)?;
        self.dma.cpu[PAGE..PAGE + MESA_ROOT.len()].copy_from_slice(&mesa_root(self.base_va));
        self.dma.cpu[SET0_OFFSET..SET0_OFFSET + MESA_SET0.len()]
            .copy_from_slice(&mesa_set0(storage));
        self.dma.cpu[RING_OFFSET..RING_OFFSET + 8]
            .copy_from_slice(&draft.gp_fifo_entry().to_le_bytes());
        fence(Ordering::SeqCst);
        Ok(())
    }

    /// Stage a scalar kernel from the pinned Mesa module in the caller's command lease.
    /// Supply actual device classes and the owned per-TPC scratch mapping.
    /// Transfer the eight spans and DMA to the fresh channel owner before submission.
    pub fn stage_add_one(&mut self, classes: &[u32], input: u32, token: u32,
        scratch: &ScratchPages<'_>) -> Result<PreparedPlan, Error> {
        let plan = self.prepare_mesa_input(input, token, scratch)?;
        let draft = plan.mesa_draft(classes, scratch)?;
        self.stage_mesa_fixture(&draft)?;
        Ok(plan)
    }

    /// Stage the pinned one-buffer kernel against page zero of a retained
    /// copy-batch reservation. The command, root, and QMD keep their oracle VAs.
    pub fn stage_external_add_one<'vram>(
        &mut self, classes: &[u32], input: u32, token: u32, scratch: &ScratchPages<'_>,
        lease: &'vram CopyVramReservation,
    ) -> Result<ExternalAddOne<'vram>, Error> {
        let backing = ExecutionResource::copy_vram(
            lease, 0..PAGE as u64, EXTERNAL_ADD_ONE_VA, Access::ReadWrite,
        )?;
        self.stage_external_page(classes, input, token, scratch, backing)
    }

    /// Stage the pinned kernel against one page within its GR VRAM lease.
    /// The byte range is relative to the reservation and must match the
    /// bound BO. The caller must keep this lease in the same execution epoch.
    ///
    /// ```compile_fail
    /// use sex_gpu_nv::{
    ///     compute_owned::{ComputePages, ExternalAddOne, ScratchPages},
    ///     display_vram::GrVramReservation,
    /// };
    /// fn detached(
    ///     pages: &mut ComputePages<'_>, scratch: &ScratchPages<'_>,
    ///     lease: GrVramReservation,
    /// ) -> ExternalAddOne<'static> {
    ///     pages.stage_external_add_one_gr_vram(
    ///         &[0xc56f, 0xc7c0], 19, 1, scratch, &lease, 0..4096,
    ///     ).unwrap()
    /// }
    /// ```
    pub fn stage_external_add_one_gr_vram<'vram>(
        &mut self, classes: &[u32], input: u32, token: u32, scratch: &ScratchPages<'_>,
        lease: &'vram GrVramReservation, bytes: Range<u64>,
    ) -> Result<ExternalAddOne<'vram>, Error> {
        if bytes.end.checked_sub(bytes.start) != Some(PAGE as u64) {
            return Err(Error::Gsp("external add-one requires exactly one GR VRAM page"));
        }
        let backing = ExecutionResource::vram(
            lease, bytes, EXTERNAL_ADD_ONE_VA, Access::ReadWrite,
        )?;
        self.stage_external_page(classes, input, token, scratch, backing)
    }

    fn stage_external_page<'vram>(
        &mut self, classes: &[u32], input: u32, token: u32, scratch: &ScratchPages<'_>,
        backing: ExecutionResource<'vram>,
    ) -> Result<ExternalAddOne<'vram>, Error> {
        if self.base_va != MESA_FIXTURE_VA
            || scratch.window.start < EXTERNAL_ADD_ONE_VA + PAGE as u64
                && EXTERNAL_ADD_ONE_VA < scratch.window.end
        {
            return Err(Error::Gsp("external add-one overlaps its fixed VA layout"));
        }

        let plan = self.prepare_mesa_layout(input, token, scratch)?;
        let draft = plan.mesa_draft(classes, scratch)?;
        self.stage_mesa_storage(&draft, EXTERNAL_ADD_ONE_VA)?;
        Ok(ExternalAddOne { plan, backing })
    }

    /// Transfer the prepared, pinned pages to the existing GR child owner.
    /// The plan alone is never a GPU capability and does not retire DMA.
    pub fn into_dma(self) -> Result<Dma<'a>, Error> {
        if !matches!(self.phase, Phase::Prepared | Phase::Staged) {
            return Err(Error::Gsp("compute command pages not prepared"));
        }
        Ok(self.dma)
    }
}

pub struct PreparedPlan {
    bus: u64,
    cpu_address: usize,
    windows: Windows,
    ring: Range<u64>,
    spans: [MappedExtent; 8],
    input_va: u64,
    input: u32,
    expected: u32,
    token: u32,
    scratch: Option<ScratchIdentity>,
}

impl PreparedPlan {
    pub(crate) fn matches_mesa_command(&self, dma: &Dma<'_>) -> bool {
        dma.bus == self.bus && dma.len() == COMMAND_BYTES
            && dma.cpu.as_ptr() as usize == self.cpu_address
            && self.input_va == self.windows.output.start
    }

    pub(crate) fn mesa_draft(&self, classes: &[u32], scratch: &ScratchPages<'_>) -> Result<Draft, Error> {
        if !self.retains_scratch(scratch) {
            return Err(Error::Gsp("native compute plan belongs to different scratch"));
        }
        let set0 = self.windows.program.start + SET0_OFFSET as u64;
        crate::compute_probe::draft_mesa_fixture(classes, &self.windows,
            crate::compute_probe::Grid {
                registers: 19, local_size: [1; 3], groups: [1; 3], shared_bytes: 0,
                barriers: 0, root_bytes: 2048, scratch_per_tpc: SLM_TPC_STRIDE as u64,
                tpc_count: scratch.tpc_count(), fence_token: self.token,
            }, set0..set0 + 16).map_err(|_| Error::Gsp("unsupported native add-one layout"))
    }

    pub fn windows(&self) -> &Windows {
        &self.windows
    }
    pub fn ring(&self) -> &Range<u64> {
        &self.ring
    }
    pub fn spans(&self) -> &[MappedExtent; 8] {
        &self.spans
    }
    pub fn input_va(&self) -> u64 {
        self.input_va
    }
    pub fn input_word(&self) -> u32 {
        self.input
    }
    pub fn expected_word(&self) -> u32 {
        self.expected
    }
    pub fn fence_token(&self) -> u32 {
        self.token
    }
    pub fn retains_scratch(&self, scratch: &ScratchPages<'_>) -> bool {
        self.scratch == Some(scratch.identity())
    }

    /// Observe a coherent DMA lease with the same bus identity. A matching
    /// fence is insufficient without the exact output word. Any mismatch or
    /// timeout leaves all channel and DMA ownership with the caller.
    pub fn observe(&self, dma: &Dma<'_>) -> Result<Observation, Error> {
        if self.input_va == self.windows.output.start {
            return Err(Error::Gsp("Mesa releases no semaphore; sample its shader launch"));
        }
        if dma.bus != self.bus
            || dma.len() != COMMAND_BYTES
            || dma.cpu.as_ptr() as usize != self.cpu_address
        {
            return Err(Error::Gsp("compute readback uses a different DMA lease"));
        }
        // `new` required an aligned CPU view, so each fence/output word is
        // observed with one volatile 32-bit load instead of four torn bytes.
        let read = |offset| unsafe {
            u32::from_le(core::ptr::read_volatile(
                dma.cpu.as_ptr().add(offset).cast::<u32>(),
            ))
        };
        let completed = read(FENCE_OFFSET);
        if completed == 0 {
            return Ok(Observation::Pending);
        }
        if completed != self.token {
            return Ok(Observation::Mismatch);
        }
        fence(Ordering::Acquire);
        let output = read(OUTPUT_OFFSET);
        Ok(if output == self.expected {
            Observation::Complete
        } else {
            Observation::Mismatch
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ScratchIdentity {
    bus: u64,
    cpu_address: usize,
    bytes: usize,
    gpu_va: u64,
    tpc_count: u32,
}

/// Separately owned local-memory backing for the NVK queue setup. This owner
/// contains no publication primitive; moving out its DMA is explicit.
pub struct ScratchPages<'a> {
    dma: Dma<'a>,
    window: Range<u64>,
    tpc_count: u32,
}

impl<'a> ScratchPages<'a> {
    pub fn new(dma: Dma<'a>, gpu_va: u64, tpc_count: u32) -> Result<Self, Error> {
        let bytes = (tpc_count as usize).checked_mul(SLM_TPC_STRIDE)
            .ok_or(Error::Gsp("compute SLM accounting overflow"))?;
        if tpc_count == 0 || bytes > MAX_DIAGNOSTIC_SLM_BYTES || dma.len() != bytes
            || dma.bus == 0 || dma.bus % PAGE as u64 != 0 || gpu_va == 0
            || gpu_va % SLM_TPC_STRIDE as u64 != 0
            || dma.bus.checked_add(bytes as u64).is_none_or(|end| end > 1 << 47)
            || gpu_va.checked_add(bytes as u64).is_none_or(|end| end > 1 << 40) {
            return Err(Error::Gsp("invalid owned compute SLM pages"));
        }
        Ok(Self { dma, window: gpu_va..gpu_va + bytes as u64, tpc_count })
    }

    pub(crate) fn new_zeroed(dma: Dma<'a>, gpu_va: u64, tpc_count: u32) -> Result<Self, Error> {
        let owner = Self::new(dma, gpu_va, tpc_count)?;
        owner.dma.cpu.fill(0);
        Ok(owner)
    }

    fn identity(&self) -> ScratchIdentity {
        ScratchIdentity { bus: self.dma.bus, cpu_address: self.dma.cpu.as_ptr() as usize,
            bytes: self.dma.len(), gpu_va: self.window.start, tpc_count: self.tpc_count }
    }

    pub fn extent(&self) -> MappedExtent {
        MappedExtent { gpu_va: self.window.start,
            backing: self.dma.bus..self.dma.bus + self.dma.len() as u64,
            aperture: Aperture::CoherentSystem, access: Access::ReadWrite, privileged: false }
    }

    pub fn tpc_count(&self) -> u32 { self.tpc_count }
    pub fn bytes(&self) -> usize { self.dma.len() }
    pub fn into_dma(self) -> Dma<'a> { self.dma }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Observation {
    Pending,
    Complete,
    Mismatch,
}

/// One published Mesa shader launch.  This borrows the retained command and
/// USERD leases; dropping it does not unmap or retire either allocation.
pub struct ShaderLaunch<'a> {
    command: Dma<'a>,
    userd: CopyUserd<'a>,
    input: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderLaunchSample {
    pub gp_get: u32,
    pub gp_put: u32,
    pub input: u32,
    pub output: u32,
    pub fence: u32,
    pub guard: u32,
    pub completed: bool,
}

impl<'a> ShaderLaunch<'a> {
    /// Publish the already staged slot zero exactly once.
    ///
    /// # Safety
    /// The caller authenticated the live admitted C7C0 channel and retains
    /// every program/root/set0/storage/fence/scratch mapping through verified
    /// retirement or reset, including after an error following GP_PUT.
    pub(crate) unsafe fn publish(
        mmio: &mut impl Mmio,
        command: &'a mut Dma<'_>,
        userd: CopyUserd<'a>,
        base: u64,
        input: u32,
        draft: Option<&Draft>,
    ) -> Result<Self, Error> {
        validate_mesa_command(command, base, base.checked_add(MESA_INPUT_OFFSET as u64)
            .ok_or(Error::Gsp("compute storage VA overflow"))?, draft)?;
        if read_owned_word(command, MESA_INPUT_OFFSET) != input
            || read_owned_word(command, MESA_OUTPUT_OFFSET) != mesa_sentinel(input)
            || read_owned_word(command, MESA_GUARD_OFFSET) != MESA_GUARD
        {
            return Err(Error::Gsp("compute shader fixture changed before publication"));
        }
        userd.require_fresh(mmio)?;
        let command = Dma::new(command.cpu, command.bus);
        let mut userd = userd;
        unsafe { userd.publish_and_notify(mmio, 1)? };
        Ok(Self { command, userd, input })
    }

    pub fn sample(&self, mmio: &mut impl Mmio) -> Result<ShaderLaunchSample, Error> {
        let (gp_get, gp_put) = self.userd.indices_at(mmio, 1)?;
        let input = read_owned_word(&self.command, MESA_INPUT_OFFSET);
        let output = read_owned_word(&self.command, MESA_OUTPUT_OFFSET);
        let fence_word = read_owned_word(&self.command, FENCE_OFFSET);
        let guard = read_owned_word(&self.command, MESA_GUARD_OFFSET);
        if guard != MESA_GUARD {
            return Err(Error::Gsp("Mesa compute output guard changed"));
        }
        let expected = self.input.wrapping_add(1);
        if input != self.input || fence_word != 0
            || (output != mesa_sentinel(input) && output != expected)
        {
            return Err(Error::Gsp("unexpected compute shader readback"));
        }
        let completed = gp_get == gp_put && output == expected;
        if completed { fence(Ordering::Acquire); }
        Ok(ShaderLaunchSample { gp_get, gp_put, input, output,
            fence: fence_word, guard, completed })
    }

    pub fn completed(&self, mmio: &mut impl Mmio) -> Result<bool, Error> {
        Ok(self.sample(mmio)?.completed)
    }
}

fn validate_mesa_command(
    command: &Dma<'_>, base: u64, storage: u64, draft: Option<&Draft>,
) -> Result<(), Error> {
    if !valid_command_va(base) || (draft.is_none() && base != MESA_FIXTURE_VA)
        || command.len() != COMMAND_BYTES
        || command.cpu.as_ptr().align_offset(8) != 0
        || command.cpu[..MESA_PROGRAM.len()] != MESA_PROGRAM[..]
        || command.cpu[PAGE..PAGE + MESA_ROOT.len()] != mesa_root(base)
        || command.cpu[SET0_OFFSET..SET0_OFFSET + MESA_SET0.len()] != mesa_set0(storage)
        || command.cpu[2 * PAGE..2 * PAGE + MESA_QMD.len()] != mesa_qmd(base)?
        || read_owned_word(command, FENCE_OFFSET) != 0
    {
        return Err(Error::Gsp("compute shader fixture changed before publication"));
    }
    let entry = u64::from(read_owned_word(command, RING_OFFSET))
        | (u64::from(read_owned_word(command, RING_OFFSET + 4)) << 32);
    if let Some(draft) = draft {
        if draft.program_va() != base || entry != draft.gp_fifo_entry()
            || draft.packet().iter().enumerate().any(|(index, &value)| {
                read_owned_word(command, PUSH_OFFSET + index * 4) != value
            })
        {
            return Err(Error::Gsp("native compute push or GPFIFO changed before publication"));
        }
    } else if entry == 0 || entry as u32 != (base + PUSH_OFFSET as u64) as u32 {
        return Err(Error::Gsp("compute shader GPFIFO entry is not staged"));
    }
    Ok(())
}

/// The external storage lease and the prepared command layout for one launch.
/// Both the seed and result live in the exact page selected from the lease.
pub struct ExternalAddOne<'vram> {
    pub(crate) plan: PreparedPlan,
    backing: ExecutionResource<'vram>,
}

impl<'vram> ExternalAddOne<'vram> {
    pub fn command_spans(&self) -> &[MappedExtent; 8] { self.plan.spans() }

    /// Build the shared R535 execution image using this exact command layout.
    pub fn plan(&self) -> &PreparedPlan { &self.plan }

    pub fn mapping(&self) -> Result<ExecutionResource<'vram>, Error> {
        Ok(self.backing.clone())
    }

    /// Initialize and verify the unpublished page through the owned aperture.
    ///
    /// # Safety
    /// Retain the original GPU epoch and hold exclusive qualified local-VRAM
    /// PRAMIN access. No engine may access the page during initialization.
    pub unsafe fn initialize(&self, mmio: &mut impl Mmio, bytes: &mut [u8; PAGE]) -> Result<(), Error> {
        bytes.fill(0);
        bytes[0..4].copy_from_slice(&self.plan.input.to_le_bytes());
        bytes[4..8].copy_from_slice(&mesa_sentinel(self.plan.input).to_le_bytes());
        bytes[8..12].copy_from_slice(&MESA_GUARD.to_le_bytes());
        let physical = self.backing.backing();
        unsafe { pramin::stage_page(mmio, physical.clone(), physical.start, bytes) }
    }

    unsafe fn read(
        &self, mmio: &mut impl Mmio, bytes: &mut [u8; PAGE], expected: u32,
    ) -> Result<(), Error> {
        let physical = self.backing.backing();
        unsafe { pramin::read_page(mmio, physical.clone(), physical.start, bytes)? };
        if bytes[0..4] != self.plan.input.to_le_bytes()
            || bytes[4..8] != expected.to_le_bytes()
            || bytes[8..12] != MESA_GUARD.to_le_bytes()
            || bytes[12..].iter().any(|&byte| byte != 0)
        {
            return Err(Error::Gsp("unexpected external Mesa add-one VRAM page"));
        }
        Ok(())
    }

    pub(crate) unsafe fn publish<'launch>(
        &'launch self, mmio: &mut impl Mmio, command: &'launch mut Dma<'_>,
        mut userd: CopyUserd<'launch>, draft: &Draft, bytes: &mut [u8; PAGE],
    ) -> Result<ExternalAddOneLaunch<'launch, 'vram>, Error> {
        validate_mesa_command(command, MESA_FIXTURE_VA, EXTERNAL_ADD_ONE_VA, Some(draft))?;
        userd.require_fresh(mmio)?;
        unsafe { self.read(mmio, bytes, mesa_sentinel(self.plan.input))? };
        let command = Dma::new(command.cpu, command.bus);
        unsafe { userd.publish_and_notify(mmio, 1)? };
        Ok(ExternalAddOneLaunch { storage: self, command, userd })
    }
}

/// A published launch retaining the command/USERD borrow and external page lease.
/// Completion is a CPU readback receipt. It grants no retirement authority.
pub struct ExternalAddOneLaunch<'launch, 'vram> {
    storage: &'launch ExternalAddOne<'vram>,
    command: Dma<'launch>,
    userd: CopyUserd<'launch>,
}

impl ExternalAddOneLaunch<'_, '_> {
    /// Sample the original external page only after queue consumption and
    /// independently verified GR idle. Repeat through the diagnostic quiet window.
    ///
    /// # Safety
    /// Hold exclusive qualified local-VRAM PRAMIN access. Set `gr_idle`
    /// only after authenticating idle CHRAM for the same channel and GPU
    /// epoch. Keep every live allocation retained even after a sample error.
    pub unsafe fn sample(
        &self, mmio: &mut impl Mmio, gr_idle: bool, bytes: &mut [u8; PAGE],
    ) -> Result<Option<ExternalAddOneSample>, Error> {
        let (gp_get, gp_put) = self.userd.indices_at(mmio, 1)?;
        if read_owned_word(&self.command, FENCE_OFFSET) != 0 {
            return Err(Error::Gsp("external Mesa add-one fence changed"));
        }
        if !gr_idle || gp_get != gp_put {
            return Ok(None);
        }

        fence(Ordering::Acquire);
        let output = self.storage.plan.expected;
        unsafe { self.storage.read(mmio, bytes, output)? };
        Ok(Some(ExternalAddOneSample { gp_get, gp_put, input: self.storage.plan.input, output }))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExternalAddOneSample {
    pub gp_get: u32,
    pub gp_put: u32,
    pub input: u32,
    pub output: u32,
}

// Mesa's exporter emits a direct-dispatch QMD with exactly these three
// address pairs. Use the independent fixture for all other fields.
fn mesa_qmd(base: u64) -> Result<[u8; 256], Error> {
    let mut expected = qmd::Qmd(core::array::from_fn(|index| {
        let start = index * 4;
        u32::from_le_bytes(MESA_QMD[start..start + 4].try_into().unwrap())
    }));
    for (lower, upper, address) in [
        (qmd::PROGRAM_ADDRESS_LOWER, qmd::PROGRAM_ADDRESS_UPPER, base),
        (qmd::cb_addr_lower(0), qmd::cb_addr_upper(0), base + PAGE as u64),
        (qmd::cb_addr_lower(1), qmd::cb_addr_upper(1), base + SET0_OFFSET as u64),
    ] {
        expected.set(lower, address & 0xffff_ffff)
            .and_then(|()| expected.set(upper, address >> 32))
            .map_err(|_| Error::Gsp("Mesa QMD relocation exceeds address field"))?;
    }
    Ok(expected.bytes())
}

fn mesa_root(base: u64) -> [u8; 2048] {
    let mut root = *MESA_ROOT;
    let set0 = base + SET0_OFFSET as u64;
    root[MESA_ROOT_SET0_ADDRESS..MESA_ROOT_SET0_ADDRESS + 8]
        .copy_from_slice(&set0.to_le_bytes());
    root
}

fn mesa_set0(storage: u64) -> [u8; 64] {
    let mut set0 = *MESA_SET0;
    set0[..8].copy_from_slice(&storage.to_le_bytes());
    set0
}

fn mesa_sentinel(input: u32) -> u32 {
    if input.wrapping_add(1) == OUTPUT_SENTINEL { !OUTPUT_SENTINEL } else { OUTPUT_SENTINEL }
}

impl<'a> ShaderLaunch<'a> {
    /// Reuse this channel, after its fixture launch completed, as the first
    /// NVK v3 context. Requires the verified completed sample (GET = PUT = 1).
    pub fn into_v3_fixture(self, mmio: &mut impl Mmio) -> Result<V3FixtureChannel<'a>, Error> {
        let sample = self.sample(mmio)?;
        if !sample.completed || (sample.gp_get, sample.gp_put) != (1, 1) {
            return Err(Error::Gsp("v3 fixture needs the completed first launch"));
        }
        let mut channel = V3FixtureChannel { command: self.command, userd: self.userd,
            base: MESA_FIXTURE_VA, put: 1, published: 1, fixture_push: true,
            entries: crate::copy_userd::RING_ENTRIES,
            svc_offset: V3_SLOT_OFFSET, svc_slots: V3_SLOTS, svc_next: 1,
            staged: 0, svc_entry: [0; V3_LANE_SLOTS] };
        for slot in 0..crate::nvk_queue::MAX_CONTEXTS {
            channel.reset_release_word(slot);
        }
        Ok(channel)
    }
}

/// The service's per-context release words: in the GPU read/write fence page,
/// clear of the fixture's own fence word, spaced 16 bytes apart for up to
/// `nvk_queue::MAX_CONTEXTS` contexts. Slot 0 keeps the historical offset.
const V3_RELEASE_OFFSET: usize = FENCE_OFFSET + 0x40;
const V3_RELEASE_STRIDE: usize = 0x10;
/// Service method slots: the second half of the push page (GPU read-only).
const V3_SLOT_OFFSET: usize = PUSH_OFFSET + PAGE / 2;
const V3_SLOT_BYTES: usize = 64;
const V3_SLOTS: usize = PAGE / 2 / V3_SLOT_BYTES;
/// A program channel uses none of the pages before the fence for anything else, so its
/// slots fill all six. A batch takes about three: Fernbank's frame has some 45 batches, and
/// 32 slots held ten.
const V3_LANE_SLOTS: usize = FENCE_OFFSET / V3_SLOT_BYTES;
/// The fixture's channel driven by NVK v3 rings: GPFIFO entries are
/// appended after the first launch, service methods go in slots in the push
/// page, and the release word lives in the fence page.
pub struct V3FixtureChannel<'a> {
    command: Dma<'a>,
    userd: CopyUserd<'a>,
    base: u64,
    /// Entries of the ring. At least one slot stays free so that GP_PUT never catches up
    /// with GP_GET.
    entries: u32,
    /// Next entry to stage.
    put: u32,
    /// GP_PUT as last published.
    published: u32,
    /// The fixture's own push words may be EXECed (a program channel has none).
    fixture_push: bool,
    /// Where the service method slots start, how many there are, and the next one to use.
    svc_offset: usize,
    svc_slots: usize,
    svc_next: usize,
    /// Entries staged since the channel was opened, and for each slot what that count was
    /// after its last entry (0: never used). A slot is free again once the GPU has fetched
    /// that entry.
    staged: u64,
    svc_entry: [u64; V3_LANE_SLOTS],
}

/// A v3 ring channel: the fixture's, or a program's own channel.
pub type V3Channel<'a> = V3FixtureChannel<'a>;

impl<'a> V3FixtureChannel<'a> {
    /// A program channel that has never been submitted to: empty ring, same
    /// command page layout (push page 5, fence page 6, ring from page 7 to the end).
    pub(crate) fn fresh(command: Dma<'a>, userd: CopyUserd<'a>, base: u64) -> Result<Self, Error> {
        let pages = crate::gr_child_dma::ring_pages(command.len())
            .ok_or(Error::Gsp("v3 program channel has no whole ring"))?;
        let entries = (pages * PAGE / 8) as u32;
        let userd = userd.with_entries(entries);
        if base % PAGE as u64 != 0
            || read_owned_word(&command, RING_OFFSET) != 0
            || read_owned_word(&command, RING_OFFSET + 4) != 0 {
            return Err(Error::Gsp("v3 program channel is not fresh"));
        }
        let mut channel = Self { command, userd, base, entries, put: 0, published: 0, fixture_push: false,
            svc_offset: 0, svc_slots: V3_LANE_SLOTS, svc_next: 0,
            staged: 0, svc_entry: [0; V3_LANE_SLOTS] };
        for slot in 0..crate::nvk_queue::MAX_CONTEXTS {
            channel.reset_release_word(slot);
        }
        Ok(channel)
    }
}

impl V3FixtureChannel<'_> {
    /// GPU addresses a program may EXEC in the channel's own pages: the
    /// fixture's push words, or none on a program channel.
    pub fn exec_span(&self) -> Option<(u64, u64)> {
        self.fixture_push.then(|| (self.base + PUSH_OFFSET as u64, self.base + V3_SLOT_OFFSET as u64))
    }

    pub fn release_va(&self) -> u64 { self.base + V3_RELEASE_OFFSET as u64 }

    /// GPU address of context `slot`'s 32-bit release word inside the fence page.
    pub fn release_va_for(&self, slot: usize) -> Option<u64> {
        (slot < crate::nvk_queue::MAX_CONTEXTS)
            .then(|| self.base + (V3_RELEASE_OFFSET + slot * V3_RELEASE_STRIDE) as u64)
    }

    pub fn release_word(&self) -> u32 {
        self.release_word_for(0).unwrap_or(0)
    }

    /// Read context `slot`'s 32-bit release word with Acquire ordering.
    pub fn release_word_for(&self, slot: usize) -> Option<u32> {
        if slot >= crate::nvk_queue::MAX_CONTEXTS { return None; }
        let word = read_owned_word(&self.command, V3_RELEASE_OFFSET + slot * V3_RELEASE_STRIDE);
        fence(Ordering::Acquire);
        Some(word)
    }

    /// Zero context `slot`'s release word (caller ensures no in-flight release to `slot`).
    pub fn reset_release_word(&mut self, slot: usize) {
        if slot < crate::nvk_queue::MAX_CONTEXTS {
            self.write_word(V3_RELEASE_OFFSET + slot * V3_RELEASE_STRIDE, 0);
        }
    }

    pub fn put(&self) -> u32 { self.put }

    /// Entries of the ring.
    pub fn entries(&self) -> u32 { self.entries }

    /// Entries are staged that the GPU has not been told of.
    pub fn has_staged(&self) -> bool { self.put != self.published }

    fn write_word(&mut self, offset: usize, value: u32) {
        let ptr = unsafe { self.command.cpu.as_mut_ptr().add(offset).cast::<u32>() };
        unsafe { ptr.write_volatile(value.to_le()) };
    }

    /// Entries staged or published that the GPU has not fetched yet.
    pub fn pending(&self, mmio: &mut impl Mmio) -> Result<u32, Error> {
        let (get, put) = self.userd.snapshot_indices(mmio)?;
        if put != self.published || get >= self.entries {
            return Err(Error::Gsp("unexpected v3 fixture FIFO indices"));
        }
        Ok((self.put + self.entries - get) % self.entries)
    }

    /// The GPU's fetch index, the published put, and the GPFIFO entry at the fetch
    /// index (what a stalled channel is stuck behind).
    pub fn fifo_state(&self, mmio: &mut impl Mmio) -> Result<(u32, u32, u64), Error> {
        let (get, put) = self.userd.snapshot_indices(mmio)?;
        let at = RING_OFFSET + (get % self.entries) as usize * 8;
        let entry = u64::from(read_owned_word(&self.command, at))
            | (u64::from(read_owned_word(&self.command, at + 4)) << 32);
        Ok((get, put, entry))
    }

    /// The GPFIFO entry written at ring index `index` (for diagnostics).
    pub fn entry_at(&self, index: u32) -> u64 {
        let at = RING_OFFSET + (index.wrapping_add(self.entries) % self.entries) as usize * 8;
        u64::from(read_owned_word(&self.command, at)) | (u64::from(read_owned_word(&self.command, at + 4)) << 32)
    }

    /// Room for `need` more entries now, one of them service methods (staged
    /// entries count until the GPU fetches them).
    pub fn has_room(&self, mmio: &mut impl Mmio, need: u32) -> Result<bool, Error> {
        let pending = self.pending(mmio)?;
        Ok(pending + need < self.entries - 1 && !self.slot_busy(pending, self.svc_next))
    }

    /// Whether the next service method must wait for the GPU to fetch an older one.
    pub fn lacks_slot(&self, mmio: &mut impl Mmio) -> bool {
        self.pending(mmio).is_ok_and(|pending| self.slot_busy(pending, self.svc_next))
    }

    /// The service slot's last entry is staged or published but not yet fetched.
    fn slot_busy(&self, pending: u32, slot: usize) -> bool {
        self.svc_entry[slot] > self.staged - u64::from(pending).min(self.staged)
    }

    /// Stage one GPFIFO entry (not yet published). At most two fewer than the ring
    /// has may be outstanding.
    pub fn stage_entry(&mut self, mmio: &mut impl Mmio, entry: u64) -> Result<(), Error> {
        if self.pending(mmio)? + 1 >= self.entries - 1 {
            return Err(Error::Gsp("v3 fixture ring full"));
        }
        let at = RING_OFFSET + self.put as usize * 8;
        self.write_word(at, entry as u32);
        self.write_word(at + 4, (entry >> 32) as u32);
        self.put = (self.put + 1) % self.entries;
        self.staged += 1;
        Ok(())
    }

    /// Stage service methods in the next free service slot and the entry that
    /// fetches them. A slot is reused only after the GPU fetched its last entry.
    pub fn stage_service(&mut self, mmio: &mut impl Mmio, words: &[u32]) -> Result<(), Error> {
        if words.is_empty() || words.len() * 4 > V3_SLOT_BYTES {
            return Err(Error::Gsp("v3 service methods do not fit a slot"));
        }
        let index = self.svc_next;
        let pending = self.pending(mmio)?;
        if self.slot_busy(pending, index) || pending + 1 >= self.entries - 1 {
            return Err(Error::Gsp("v3 fixture ring full"));
        }
        let slot = self.svc_offset + index * V3_SLOT_BYTES;
        for (i, &word) in words.iter().enumerate() {
            self.write_word(slot + i * 4, word);
        }
        let entry = sex_satin::push::try_gp_entry(self.base + slot as u64, words.len() as u32)
            .ok_or(Error::Gsp("v3 service entry"))?;
        self.stage_entry(mmio, entry)?;
        self.svc_entry[index] = self.staged;
        self.svc_next = (index + 1) % self.svc_slots;
        Ok(())
    }

    /// Ring the doorbell once more for what is already published.
    ///
    /// # Safety
    /// As [`Self::publish`].
    pub unsafe fn ring_again(&mut self, mmio: &mut impl Mmio) -> Result<(), Error> {
        unsafe { self.userd.publish_and_notify(mmio, self.published) }
    }

    /// Publish every staged entry and ring the doorbell.
    ///
    /// # Safety
    /// Every staged entry names memory mapped in this channel's VAS, and the
    /// caller retains all mappings until the channel is independently stopped.
    pub unsafe fn publish(&mut self, mmio: &mut impl Mmio) -> Result<(), Error> {
        fence(Ordering::SeqCst);
        unsafe { self.userd.publish_and_notify(mmio, self.put)? };
        self.published = self.put;
        Ok(())
    }
}

fn read_owned_word(command: &Dma<'_>, offset: usize) -> u32 {
    let ptr = unsafe { command.cpu.as_ptr().add(offset).cast::<u32>() };
    u32::from_le(unsafe { ptr.read_volatile() })
}

/// Borrow the full child context owner, which itself retains its initialized
/// golden lease and all context/command DMA. A `PromotedGrChannel` can only be
/// produced by golden admission after a correlated child promotion. This is
/// still only an admission receipt: it cannot publish a GPFIFO entry.
pub struct Admission<'a, 'golden, 'epoch, 'dma> {
    _owner: &'a ChannelContextOwner<'golden, 'epoch, 'dma>,
    channel: u32,
    object: u32,
}

impl<'a, 'golden, 'epoch, 'dma> Admission<'a, 'golden, 'epoch, 'dma> {
    pub fn new(
        owner: &'a ChannelContextOwner<'golden, 'epoch, 'dma>,
        scheduled: GrScheduleReceipt,
        object: ComputeObjectReceipt,
    ) -> Result<Self, Error> {
        let promoted = owner
            .promoted_identity()
            .ok_or(Error::Gsp("compute child lacks golden GR admission"))?;
        if owner.promotion_receipt().is_none()
            || owner.attached_vas_handle().is_none()
            || owner.channel_backing().is_none()
            || !scheduled.matches_promoted(promoted)
            || object.client() != promoted.client()
            || object.channel() != promoted.channel()
        {
            return Err(Error::Gsp("compute C7C0 object lacks admitted GR channel"));
        }
        Ok(Self {
            _owner: owner,
            channel: promoted.channel(),
            object: object.object(),
        })
    }

    pub fn channel(&self) -> u32 {
        self.channel
    }
    pub fn object(&self) -> u32 {
        self.object
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute_probe::{self, Grid};

    fn word(bytes: &[u8], offset: usize) -> u32 {
        u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
    }

    #[derive(Default)]
    struct Io { bell: Option<(u32, u32)> }

    impl Mmio for Io {
        fn read(&mut self, register: u32) -> u32 {
            assert_eq!(register, crate::regs::PMC_BOOT_0);
            0x1740_00a1
        }
        fn write(&mut self, register: u32, value: u32) {
            assert!(self.bell.replace((register, value)).is_none());
        }
    }

    #[test]
    fn external_add_one_checks_only_the_owned_vram_page_for_the_result() {
        let lease = CopyVramReservation::modeled(0x0500_0000, 8 * PAGE as u64);
        check_external_page(|pages, classes, seed, scratch| {
            pages.stage_external_add_one(classes, seed, 1, scratch, &lease)
        });
    }

    #[test]
    fn gr_external_add_one_uses_the_selected_page_for_staging_and_readback() {
        // Page one crosses the PRAMIN window boundary, so a read from
        // page zero would use a different selector and offset.
        let lease = GrVramReservation::modeled(0x04ff_f000, 3 * PAGE as u64);
        check_external_page(|pages, classes, seed, scratch| {
            pages.stage_external_add_one_gr_vram(
                classes, seed, 1, scratch, &lease, PAGE as u64..2 * PAGE as u64,
            )
        });
    }

    #[test]
    fn external_page_bounds_are_checked_before_command_staging() {
        const CLASSES: &[u32] = &[compute_probe::CHANNEL_CLASS, compute_probe::COMPUTE_CLASS];
        #[repr(align(8))]
        struct Command([u8; COMMAND_BYTES]);
        let mut command = Command([0xa5; COMMAND_BYTES]);
        let mut scratch_bytes = [0; SLM_TPC_STRIDE];
        let scratch = ScratchPages::new(
            Dma::new(&mut scratch_bytes, 0x5200_0000), 0x0080_0000, 1,
        ).unwrap();
        let lease = GrVramReservation::modeled(0x0500_0000, 3 * PAGE as u64);
        let overflow = GrVramReservation::modeled(u64::MAX - PAGE as u64 + 1, PAGE as u64);
        let copy_too_short = CopyVramReservation::modeled(0x0500_0000, 4);
        let page = PAGE as u64;
        let mut pages = ComputePages::new(Dma::new(&mut command.0, 0x5100_0000), MESA_FIXTURE_VA)
            .unwrap();

        assert!(pages.stage_external_add_one(CLASSES, 19, 1, &scratch, &copy_too_short).is_err());
        for (lease, span) in [
            (&lease, 0..0),
            (&lease, 0..page - 1),
            (&lease, 0..2 * page),
            (&lease, 1..page + 1),
            (&lease, 3 * page..4 * page),
            (&lease, u64::MAX..0),
            (&overflow, 0..page),
        ] {
            assert!(pages.stage_external_add_one_gr_vram(CLASSES, 19, 1, &scratch, lease, span).is_err());
        }
        assert!(pages.dma.cpu.iter().all(|&byte| byte == 0xa5));
        let selected = pages
            .stage_external_add_one_gr_vram(CLASSES, 19, 1, &scratch, &lease, 2 * page..3 * page)
            .unwrap();
        assert_eq!(selected.mapping().unwrap().backing(), 0x0500_2000..0x0500_3000);
    }

    fn check_external_page<'vram>(
        stage: impl FnOnce(
            &mut ComputePages<'_>, &[u32], u32, &ScratchPages<'_>,
        ) -> Result<ExternalAddOne<'vram>, Error>,
    ) {
        const CLASSES: &[u32] = &[compute_probe::CHANNEL_CLASS, compute_probe::COMPUTE_CLASS];
        const SEED: u32 = 19;
        const SELECTOR: u32 = 0x001700;
        const APERTURE: u32 = 0x700000;
        struct VramIo { io: Io, selector: u32, words: [u32; PAGE / 4], reads: usize }
        impl Mmio for VramIo {
            fn read(&mut self, register: u32) -> u32 {
                match register {
                    SELECTOR => self.selector,
                    APERTURE..0x701000 => {
                        assert_eq!(self.selector, 0x500);
                        self.reads += 1;
                        self.words[((register - APERTURE) / 4) as usize]
                    }
                    _ => self.io.read(register),
                }
            }
            fn write(&mut self, register: u32, value: u32) {
                match register {
                    SELECTOR => self.selector = value,
                    APERTURE..0x701000 => {
                        assert_eq!(self.selector, 0x500);
                        self.words[((register - APERTURE) / 4) as usize] = value;
                    }
                    _ => self.io.write(register, value),
                }
            }
        }

        #[repr(align(8))]
        struct Command([u8; COMMAND_BYTES]);
        let mut command = Command([0; COMMAND_BYTES]);
        let mut scratch_bytes = [0; SLM_TPC_STRIDE];
        let scratch = ScratchPages::new(
            Dma::new(&mut scratch_bytes, 0x5200_0000), 0x0080_0000, 1,
        ).unwrap();
        let mut pages = ComputePages::new(
            Dma::new(&mut command.0, 0x5100_0000), MESA_FIXTURE_VA,
        ).unwrap();
        let external = stage(&mut pages, CLASSES, SEED, &scratch).unwrap();
        assert_eq!(external.mapping().unwrap().backing(), 0x0500_0000..0x0500_1000);
        let draft = external.plan().mesa_draft(CLASSES, &scratch).unwrap();
        let mut command = pages.into_dma().unwrap();
        assert_eq!(&command.cpu[..MESA_PROGRAM.len()], MESA_PROGRAM);
        assert_eq!(&command.cpu[PAGE..PAGE + MESA_ROOT.len()], MESA_ROOT);
        assert_eq!(&command.cpu[2 * PAGE..2 * PAGE + MESA_QMD.len()], MESA_QMD);
        let descriptor = &command.cpu[SET0_OFFSET..SET0_OFFSET + MESA_SET0.len()];
        assert_eq!(&descriptor[..8], &EXTERNAL_ADD_ONE_VA.to_le_bytes());
        assert_eq!(&descriptor[8..], &MESA_SET0[8..]);
        assert_eq!(
            &command.cpu[RING_OFFSET..RING_OFFSET + 8],
            &draft.gp_fifo_entry().to_le_bytes(),
        );

        let mut io = VramIo { io: Io::default(), selector: 7, words: [u32::MAX; PAGE / 4], reads: 0 };
        let mut bytes = [0; PAGE];
        unsafe { external.initialize(&mut io, &mut bytes) }.unwrap();
        assert_eq!(&io.words[..3], &[SEED, OUTPUT_SENTINEL, MESA_GUARD]);
        assert_eq!(io.selector, 7);
        assert!(io.words[3..].iter().all(|&word| word == 0));
        let mut userd_bytes = [0; PAGE];
        let mut userd = Dma::new(&mut userd_bytes, 0x5300_0000);
        for offset in [0, PAGE, 2 * PAGE, SET0_OFFSET + 4, PUSH_OFFSET, RING_OFFSET + 4] {
            command.cpu[offset] ^= 1;
            let view = unsafe { CopyUserd::borrow_coherent(&mut userd, 8, 0x0001_0008) }.unwrap();
            assert!(unsafe { external.publish(&mut io, &mut command, view, &draft, &mut bytes) }.is_err());
            command.cpu[offset] ^= 1;
        }
        for index in [0, 1, 2, PAGE / 4 - 1] {
            io.words[index] ^= 1;
            let view = unsafe { CopyUserd::borrow_coherent(&mut userd, 8, 0x0001_0008) }.unwrap();
            assert!(unsafe { external.publish(&mut io, &mut command, view, &draft, &mut bytes) }.is_err());
            io.words[index] ^= 1;
        }
        assert!(io.io.bell.is_none());
        assert!(userd.cpu.iter().all(|&byte| byte == 0));

        let view = unsafe { CopyUserd::borrow_coherent(&mut userd, 8, 0x0001_0008) }.unwrap();
        let mut launch = unsafe { external.publish(&mut io, &mut command, view, &draft, &mut bytes) }.unwrap();
        let reads = io.reads;
        assert!(unsafe { launch.sample(&mut io, true, &mut bytes) }.unwrap().is_none());
        launch.userd.simulate_coherent_get(1);
        assert!(unsafe { launch.sample(&mut io, false, &mut bytes) }.unwrap().is_none());
        assert_eq!(io.reads, reads);
        assert!(unsafe { launch.sample(&mut io, true, &mut bytes) }.is_err());
        io.words[1] = SEED + 1;
        assert_eq!(
            unsafe { launch.sample(&mut io, true, &mut bytes) }.unwrap(),
            Some(ExternalAddOneSample { gp_get: 1, gp_put: 1, input: SEED, output: SEED + 1 }),
        );
        assert_eq!(word(launch.command.cpu, MESA_OUTPUT_OFFSET), 0);
        io.words[2] ^= 1;
        assert!(unsafe { launch.sample(&mut io, true, &mut bytes) }.is_err());
    }

    #[test]
    fn stages_exact_eight_page_child_layout_with_owned_io_and_fence() {
        let mut bytes = [0xa5u8; COMMAND_BYTES];
        let dma = Dma::new(&mut bytes, 0x5100_0000);
        let mut owner = ComputePages::new(dma, 0x0060_0000).unwrap();
        let plan = owner.prepare(7, 42).unwrap();
        assert_eq!(plan.input_va(), 0x0060_1300);
        assert_eq!(plan.input_word(), 7);
        assert_eq!(plan.expected_word(), 8);
        assert_eq!(plan.ring(), &(0x0060_7000..0x0060_8000));
        assert_eq!(plan.spans()[4].backing, 0x5100_4000..0x5100_5000);
        assert_eq!(plan.spans()[6].access, Access::ReadWrite);
        // The scheduler writes the QMD HW_ONLY words; Nouveau maps every page writable.
        assert_eq!(plan.spans()[2].access, Access::ReadWrite);
        assert_eq!(plan.spans()[1].access, Access::ReadOnly);
        assert!(owner.prepare(8, 43).is_err());
        let dma = owner.into_dma().unwrap();
        assert_eq!(word(dma.cpu, INPUT_OFFSET), 7);
        assert_eq!(word(dma.cpu, OUTPUT_OFFSET), OUTPUT_SENTINEL);
        assert_eq!(word(dma.cpu, FENCE_OFFSET), 0);
        assert_eq!(plan.observe(&dma), Ok(Observation::Pending));
        dma.cpu[OUTPUT_OFFSET..OUTPUT_OFFSET + 4].copy_from_slice(&8u32.to_le_bytes());
        dma.cpu[FENCE_OFFSET..FENCE_OFFSET + 4].copy_from_slice(&42u32.to_le_bytes());
        assert_eq!(plan.observe(&dma), Ok(Observation::Complete));
        dma.cpu[OUTPUT_OFFSET..OUTPUT_OFFSET + 4].copy_from_slice(&9u32.to_le_bytes());
        assert_eq!(plan.observe(&dma), Ok(Observation::Mismatch));
        let mut alias = [0u8; COMMAND_BYTES];
        assert!(plan.observe(&Dma::new(&mut alias, 0x5100_0000)).is_err());
    }

    #[test]
    fn rejects_short_or_unaligned_dma_before_writing() {
        let mut bytes = [0xa5u8; COMMAND_BYTES - 1];
        assert!(ComputePages::new(Dma::new(&mut bytes, 0x5100_0000), 0x0060_0000).is_err());
        assert!(bytes.iter().all(|&value| value == 0xa5));
        let mut bytes = [0xa5u8; COMMAND_BYTES];
        assert!(ComputePages::new(Dma::new(&mut bytes, 0x5100_0001), 0x0060_0000).is_err());
        assert!(bytes.iter().all(|&value| value == 0xa5));
        let mut owner = ComputePages::new(Dma::new(&mut bytes, 0x5100_0000), 0x0060_0000).unwrap();
        assert!(owner.prepare(OUTPUT_SENTINEL.wrapping_sub(1), 42).is_err());
        assert!(owner.dma.cpu.iter().all(|&value| value == 0xa5));
    }

    #[test]
    fn pinned_r535_scalar_witness_matches_control_and_dispatch() {
        let mut bytes = [0xa5u8; COMMAND_BYTES];
        let dma = Dma::new(&mut bytes, 0x5100_0000);
        let mut owner = ComputePages::new(dma, 0x0060_0000).unwrap();
        let plan = owner.prepare_r535_oracle(0xc7c0_0001).unwrap();
        assert_eq!(plan.input_word(), 0xa5a5_5a59);
        assert_eq!(plan.expected_word(), 0xa5a5_5a5a);
        let dma = owner.into_dma().unwrap();
        assert_eq!(word(dma.cpu, INPUT_OFFSET), 0xa5a5_5a59);
        assert_eq!(word(dma.cpu, OUTPUT_OFFSET), 0xdeca_fbad);
        assert_eq!(plan.observe(&dma), Ok(Observation::Pending));
        dma.cpu[FENCE_OFFSET..FENCE_OFFSET + 4].copy_from_slice(&0xc7c0_0001u32.to_le_bytes());
        assert_eq!(plan.observe(&dma), Ok(Observation::Mismatch));
        dma.cpu[OUTPUT_OFFSET..OUTPUT_OFFSET + 4]
            .copy_from_slice(&R535_ORACLE_OUTPUT.to_le_bytes());
        assert_eq!(plan.observe(&dma), Ok(Observation::Complete));
    }

    #[test]
    fn stages_bounded_unpublished_program_qmd_and_push_without_ring_publication() {
        let mut bytes = [0xa5u8; COMMAND_BYTES];
        let mut scratch_bytes = [0u8; SLM_TPC_STRIDE];
        let scratch = ScratchPages::new(
            Dma::new(&mut scratch_bytes, 0x5200_0000), 0x0080_0000, 1,
        ).unwrap();
        let dma = Dma::new(&mut bytes, 0x5100_0000);
        let mut owner = ComputePages::new(dma, 0x0060_0000).unwrap();
        let plan = owner.prepare_r535_oracle_with_scratch(0xc7c0_0001, &scratch).unwrap();
        let windows = plan.windows().clone();
        let draft = compute_probe::draft(
            &[0xc56f, 0xc7c0],
            &windows,
            Grid {
                registers: 8,
                local_size: [1, 1, 1],
                groups: [1, 1, 1],
                shared_bytes: 0,
                barriers: 0,
                root_bytes: 0x280,
                scratch_per_tpc: 0x8000,
                tpc_count: 1,
                fence_token: 0xc7c0_0001,
            },
        )
        .unwrap();
        let program = [0x5au8; 64];
        owner.stage_unpublished(&draft, &program).unwrap();
        assert!(owner.stage_unpublished(&draft, &program).is_err());
        let dma = owner.into_dma().unwrap();
        assert_eq!(&dma.cpu[..program.len()], &program);
        assert_eq!(&dma.cpu[2 * PAGE..2 * PAGE + 256], &draft.qmd().bytes());
        for (index, expected) in draft.packet().iter().enumerate() {
            assert_eq!(word(dma.cpu, PUSH_OFFSET + index * 4), *expected);
        }
        assert!(
            dma.cpu[PUSH_OFFSET + draft.packet().len() * 4..FENCE_OFFSET]
                .iter()
                .all(|&byte| byte == 0)
        );
        assert!(dma.cpu[RING_OFFSET..COMMAND_BYTES]
            .iter()
            .all(|&byte| byte == 0));
        assert_eq!(draft.gp_fifo_entry() as u32, windows.push.start as u32);
        assert_eq!((draft.gp_fifo_entry() >> 42) as usize, draft.packet().len());
        assert_eq!(plan.observe(&dma), Ok(Observation::Pending));
        assert!(plan.retains_scratch(&scratch));
        assert_eq!(scratch.extent().backing, 0x5200_0000..0x5200_8000);
    }

    #[test]
    fn exact_mesa_fixture_matches_independent_qmd_and_owned_descriptor_bytes() {
        let mut bytes = [0xa5u8; COMMAND_BYTES];
        let mut scratch_bytes = [0u8; SLM_TPC_STRIDE];
        let scratch = ScratchPages::new(
            Dma::new(&mut scratch_bytes, 0x5200_0000), 0x0080_0000, 1,
        ).unwrap();
        let mut owner = ComputePages::new(
            Dma::new(&mut bytes, 0x5100_0000), 0x0060_0000,
        ).unwrap();
        let plan = owner.prepare_mesa_fixture_with_scratch(0xc7c0_0001, &scratch).unwrap();
        let draft = compute_probe::draft_mesa_fixture(
            &[0xc56f, 0xc7c0], plan.windows(),
            Grid { registers: 19, local_size: [1, 1, 1], groups: [1, 1, 1],
                shared_bytes: 0, barriers: 0, root_bytes: 2048,
                scratch_per_tpc: 0x8000, tpc_count: 1, fence_token: 0xc7c0_0001 },
            0x0060_1800..0x0060_1810,
        ).unwrap();
        assert_eq!(draft.qmd().bytes(), *MESA_QMD);
        owner.stage_mesa_fixture(&draft).unwrap();
        let mut dma = owner.into_dma().unwrap();
        assert_eq!(&dma.cpu[..MESA_PROGRAM.len()], MESA_PROGRAM);
        assert_eq!(&dma.cpu[PAGE..PAGE + MESA_ROOT.len()], MESA_ROOT);
        assert_eq!(&dma.cpu[SET0_OFFSET..SET0_OFFSET + MESA_SET0.len()], MESA_SET0);
        assert_eq!(&dma.cpu[2 * PAGE..2 * PAGE + MESA_QMD.len()], MESA_QMD);
        assert_eq!(u64::from_le_bytes(dma.cpu[RING_OFFSET..RING_OFFSET + 8].try_into().unwrap()),
            draft.gp_fifo_entry());

        let mut userd_bytes = [0u8; PAGE];
        let mut userd_dma = Dma::new(&mut userd_bytes, 0x5300_0000);
        let userd = unsafe { CopyUserd::borrow_coherent(
            &mut userd_dma, 8, 0x0001_0008,
        ) }.unwrap();
        let mut io = Io::default();
        let mut launch = unsafe { ShaderLaunch::publish(
            &mut io, &mut dma, userd, 0x0060_0000, R535_ORACLE_INPUT, None,
        ) }.unwrap();
        assert!(!launch.completed(&mut io).unwrap());
        launch.command.cpu[MESA_OUTPUT_OFFSET..MESA_OUTPUT_OFFSET + 4]
            .copy_from_slice(&R535_ORACLE_OUTPUT.to_le_bytes());
        assert!(!launch.completed(&mut io).unwrap());
        launch.userd.simulate_coherent_get(1);
        let sample = launch.sample(&mut io).unwrap();
        assert!(sample.completed);
        assert_eq!(sample.fence, 0);
        assert_eq!(sample.guard, MESA_GUARD);

        launch.command.cpu[MESA_GUARD_OFFSET..MESA_GUARD_OFFSET + 4].fill(0);
        assert!(matches!(launch.sample(&mut io),
            Err(Error::Gsp("Mesa compute output guard changed"))));
        launch.command.cpu[MESA_GUARD_OFFSET..MESA_GUARD_OFFSET + 4]
            .copy_from_slice(&MESA_GUARD.to_le_bytes());
        launch.command.cpu[FENCE_OFFSET..FENCE_OFFSET + 4]
            .copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(launch.sample(&mut io),
            Err(Error::Gsp("unexpected compute shader readback"))));
        launch.command.cpu[FENCE_OFFSET..FENCE_OFFSET + 4].fill(0);
        launch.command.cpu[MESA_INPUT_OFFSET..MESA_INPUT_OFFSET + 4].fill(0);
        assert!(matches!(launch.sample(&mut io),
            Err(Error::Gsp("unexpected compute shader readback"))));
        launch.command.cpu[MESA_INPUT_OFFSET..MESA_INPUT_OFFSET + 4]
            .copy_from_slice(&R535_ORACLE_INPUT.to_le_bytes());

        // The completed channel becomes the first NVK v3 context.
        let mut v3 = launch.into_v3_fixture(&mut io).unwrap();
        assert_eq!(v3.exec_span(), Some((0x0060_5000, 0x0060_5800)));
        assert_eq!(v3.release_va(), 0x0060_6040);
        assert_eq!((v3.put(), v3.release_word(), v3.pending(&mut io).unwrap()), (1, 0, 0));
        let release = crate::nvk_queue::push::release(v3.release_va(), 1).unwrap();
        v3.stage_service(&mut io, &release).unwrap();
        let exec = crate::nvk_queue::push::exec_entry(0x0060_5000, 64, false).unwrap();
        v3.stage_entry(&mut io, exec).unwrap();
        assert_eq!(v3.put(), 3);
        let word = |at: usize| u32::from_le_bytes(v3.command.cpu[at..at + 4].try_into().unwrap());
        // Entry 1 fetches the 13 release words from slot 1 of the push page.
        assert_eq!((word(RING_OFFSET + 8), word(RING_OFFSET + 12)), (0x0060_5840, 13 << 10));
        assert_eq!(word(PUSH_OFFSET + PAGE / 2 + 64), release[0]);
        assert_eq!((word(RING_OFFSET + 16), word(RING_OFFSET + 20)), (0x0060_5000, 16 << 10));
        assert!(v3.stage_service(&mut io, &[0; 17]).is_err());
        let mut bell = Io::default();
        unsafe { v3.publish(&mut bell) }.unwrap();
        assert_eq!(bell.bell, Some((0xbb0090, 0x0001_0008)));
        assert_eq!(v3.pending(&mut bell).unwrap(), 2);
        v3.userd.simulate_coherent_get(3);
        assert_eq!(v3.pending(&mut bell).unwrap(), 0);
        v3.command.cpu[V3_RELEASE_OFFSET..V3_RELEASE_OFFSET + 4].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(v3.release_word(), 1);
        // Program entries may fill the ring; service methods are limited to
        // V3_SLOTS outstanding, each slot reused only once its entry is fetched.
        for _ in 0..V3_SLOTS { v3.stage_service(&mut bell, &release).unwrap(); }
        assert!(matches!(v3.stage_service(&mut bell, &release), Err(Error::Gsp("v3 fixture ring full"))));
        assert!(!v3.has_room(&mut bell, 2).unwrap());
        while v3.pending(&mut bell).unwrap() + 1 < v3.entries() - 1 { v3.stage_entry(&mut bell, exec).unwrap(); }
        assert!(matches!(v3.stage_entry(&mut bell, exec), Err(Error::Gsp("v3 fixture ring full"))));
    }

    #[test]
    fn program_channel_v3_starts_empty_without_fixture_push() {
        #[repr(align(8))]
        struct Page8([u8; 8 * PAGE]);
        let mut command = Page8([0; 8 * PAGE]);
        let mut userd_bytes = [0u8; PAGE];
        let mut userd_dma = Dma::new(&mut userd_bytes, 0x5300_0000);
        let userd = unsafe { CopyUserd::borrow_coherent(&mut userd_dma, 40, 0x0003_0028) }.unwrap();
        command.0[RING_OFFSET] = 1;
        let dirty = Dma::new(&mut command.0, 0x5200_0000);
        assert!(V3Channel::fresh(dirty, userd, 0x0060_0000).is_err());
        command.0[RING_OFFSET] = 0;
        command.0[V3_RELEASE_OFFSET] = 7;
        let userd = unsafe { CopyUserd::borrow_coherent(&mut userd_dma, 40, 0x0003_0028) }.unwrap();
        let mut v3 = V3Channel::fresh(Dma::new(&mut command.0, 0x5200_0000), userd, 0x0060_0000).unwrap();
        assert_eq!(v3.exec_span(), None);
        assert_eq!((v3.put(), v3.release_word(), v3.release_va()), (0, 0, 0x0060_6040));
        let release = crate::nvk_queue::push::release(v3.release_va(), 1).unwrap();
        let mut io = Io::default();
        v3.stage_service(&mut io, &release).unwrap();
        let word = |at: usize| u32::from_le_bytes(v3.command.cpu[at..at + 4].try_into().unwrap());
        // Entry 0 fetches slot 0, at the start of the channel's pages.
        assert_eq!((word(RING_OFFSET), word(RING_OFFSET + 4)), (0x0060_0000, 13 << 10));
    }

    #[test]
    fn a_longer_ring_takes_a_whole_frame_and_wraps_at_its_own_end() {
        const BYTES: usize = 11 * PAGE;
        #[repr(align(8))]
        struct Pages([u8; BYTES]);
        let mut command = Pages([0; BYTES]);
        let mut userd_bytes = [0u8; PAGE];
        let mut userd_dma = Dma::new(&mut userd_bytes, 0x5300_0000);
        let userd = unsafe { CopyUserd::borrow_coherent(&mut userd_dma, 40, 0x0003_0028) }.unwrap();
        let mut v3 = V3Channel::fresh(Dma::new(&mut command.0, 0x5200_0000), userd, 0x0060_0000).unwrap();
        let mut io = Io::default();
        assert_eq!(v3.entries(), 2048);
        let mut staged = 0;
        while v3.has_room(&mut io, 2).unwrap() {
            v3.stage_entry(&mut io, 0x1000 + staged * 4).unwrap();
            staged += 1;
        }
        assert_eq!(staged, 2045);
        assert_eq!((v3.entry_at(600), v3.has_staged()), (0x1000 + 600 * 4, true));
        unsafe { v3.publish(&mut io) }.unwrap();
        assert!(!v3.has_staged());
        io = Io::default(); // it takes one doorbell
        // The GPU fetches all of it: the next entries go on past the end of the ring.
        v3.userd.simulate_coherent_get(2045);
        for entry in 0..5 { v3.stage_entry(&mut io, 0x9000 + entry * 4).unwrap(); }
        assert_eq!((v3.put(), v3.entry_at(1), v3.pending(&mut io).unwrap()), (2, 0x9010, 5));
        unsafe { v3.publish(&mut io) }.unwrap();
        // Every slot can wait for the GPU at once; then the next one waits for the oldest.
        for _ in 0..V3_LANE_SLOTS { v3.stage_service(&mut io, &[0]).unwrap(); }
        assert!(v3.lacks_slot(&mut io) && !v3.has_room(&mut io, 2).unwrap());
        assert!(v3.stage_service(&mut io, &[0]).is_err());
        v3.userd.simulate_coherent_get(3);
        assert!(!v3.lacks_slot(&mut io) && v3.has_room(&mut io, 2).unwrap());
    }

    #[test]
    fn native_add_one_maps_input_and_requires_both_output_and_queue_consumption() {
        #[repr(align(8))]
        struct Aligned([u8; COMMAND_BYTES + SLM_TPC_STRIDE + 8]);
        let mut memory = Aligned([0x55; COMMAND_BYTES + SLM_TPC_STRIDE + 8]);
        for input in [u32::MAX, OUTPUT_SENTINEL - 1, 7] {
            let (mut buffer, tail) = crate::native_compute::AddOneBuffer::allocate(
                Dma::new(&mut memory.0, 0x5100_0000), 1,
            ).unwrap();
            assert_eq!(tail.cpu, &[0x55; 8]);
            *buffer.map_input() = input.to_le_bytes();
            let mut staged = buffer.stage(&[0xc56f, 0xc7c0], 7).unwrap();
            assert!(staged.plan.matches_mesa_command(&staged.command));
            assert!(staged.plan.retains_scratch(&staged.scratch));
            assert_eq!(staged.plan.expected_word(), input.wrapping_add(1));
            let mut userd_bytes = [0u8; PAGE];
            let mut userd_dma = Dma::new(&mut userd_bytes, 0x5300_0000);
            let userd = unsafe { CopyUserd::borrow_coherent(
                &mut userd_dma, 8, 0x0001_0008,
            ) }.unwrap();
            let mut io = Io::default();
            let draft = staged.plan.mesa_draft(&[0xc56f, 0xc7c0], &staged.scratch).unwrap();
            let mut launch = unsafe { ShaderLaunch::publish(
                &mut io, &mut staged.command, userd, MESA_FIXTURE_VA, input, Some(&draft),
            ) }.unwrap();
            launch.userd.simulate_coherent_get(1);
            assert!(!launch.completed(&mut io).unwrap());
            launch.command.cpu[MESA_OUTPUT_OFFSET..MESA_OUTPUT_OFFSET + 4]
                .copy_from_slice(&input.wrapping_add(1).to_le_bytes());
            assert!(launch.completed(&mut io).unwrap());
        }
    }

    #[test]
    fn independently_places_owned_launches_and_checks_complete_packet_before_publish() {
        const LEASE_BYTES: usize = COMMAND_BYTES + SLM_TPC_STRIDE;
        const CLASSES: &[u32] = &[compute_probe::CHANNEL_CLASS, compute_probe::COMPUTE_CLASS];
        #[repr(align(8))]
        struct Arena([u8; 2 * LEASE_BYTES]);
        let mut arena = Arena([0; 2 * LEASE_BYTES]);
        let (mut first, tail) = crate::native_compute::AddOneBuffer::allocate(
            Dma::new(&mut arena.0, 0x5100_0000), 1,
        ).unwrap();
        let base = 0x1_2060_0000;
        let scratch_va = 0x1_2080_0000;
        let (mut second, _) = crate::native_compute::AddOneBuffer::allocate_at(
            tail, 1, base, scratch_va,
        ).unwrap();
        *first.map_input() = 19u32.to_le_bytes();
        *second.map_input() = 41u32.to_le_bytes();

        let first = first.stage(CLASSES, 7).unwrap();
        let mut second = second.stage(CLASSES, 8).unwrap();
        assert!(!first.plan.matches_mesa_command(&second.command));
        assert!(!first.plan.retains_scratch(&second.scratch));
        assert_eq!(second.plan.input_va(), base + MESA_INPUT_OFFSET as u64);
        assert_eq!(second.scratch.extent().gpu_va, scratch_va);
        assert_eq!(word(second.command.cpu, PAGE + MESA_ROOT_SET0_ADDRESS + 4), 1);
        assert_eq!(word(second.command.cpu, SET0_OFFSET + 4), 1);
        assert_eq!(word(second.command.cpu, SET0_OFFSET + 8), PAGE as u32);
        assert_eq!(word(first.command.cpu, MESA_INPUT_OFFSET), 19);
        let draft = second.plan.mesa_draft(CLASSES, &second.scratch).unwrap();
        for field in [qmd::PROGRAM_ADDRESS_UPPER, qmd::cb_addr_upper(0), qmd::cb_addr_upper(1)] {
            assert_eq!(draft.qmd().get(field), 1);
        }

        let mut userd_bytes = [0u8; PAGE];
        let mut userd_dma = Dma::new(&mut userd_bytes, 0x5300_0000);
        let mut io = Io::default();
        for offset in [PUSH_OFFSET, RING_OFFSET + 4, SET0_OFFSET + 4, MESA_GUARD_OFFSET] {
            second.command.cpu[offset] ^= 1;
            let userd = unsafe {
                CopyUserd::borrow_coherent(&mut userd_dma, 8, 0x0001_0008)
            }.unwrap();
            assert!(unsafe {
                ShaderLaunch::publish(&mut io, &mut second.command, userd, base, 41, Some(&draft))
            }.is_err());
            assert!(io.bell.is_none());
            assert!(userd_dma.cpu.iter().all(|&byte| byte == 0));
            second.command.cpu[offset] ^= 1;
        }
        let userd = unsafe {
            CopyUserd::borrow_coherent(&mut userd_dma, 8, 0x0001_0008)
        }.unwrap();
        let mut launch = unsafe {
            ShaderLaunch::publish(&mut io, &mut second.command, userd, base, 41, Some(&draft))
        }.unwrap();
        launch.userd.simulate_coherent_get(1);
        assert!(!launch.completed(&mut io).unwrap());
        launch.command.cpu[MESA_OUTPUT_OFFSET..MESA_OUTPUT_OFFSET + 4]
            .copy_from_slice(&42u32.to_le_bytes());
        assert!(launch.completed(&mut io).unwrap());
        assert_eq!(word(first.command.cpu, MESA_OUTPUT_OFFSET), OUTPUT_SENTINEL);
    }

    #[test]
    fn rejects_overlapping_or_invalid_placement_without_touching_dma() {
        #[repr(align(8))]
        struct Arena([u8; COMMAND_BYTES + SLM_TPC_STRIDE]);
        let mut arena = Arena([0xa5; COMMAND_BYTES + SLM_TPC_STRIDE]);
        for (command, scratch) in [
            (0x0060_0000, 0x0060_0000),
            (0x0060_1000, 0x0080_0000),
            (0x0060_0000, u64::MAX),
            (0x0060_0000, 0x0080_0001),
        ] {
            let dma = Dma::new(&mut arena.0, 0x5100_0000);
            assert!(crate::native_compute::AddOneBuffer::allocate_at(dma, 1, command, scratch).is_err());
            assert!(arena.0.iter().all(|&byte| byte == 0xa5));
        }
    }

    #[test]
    fn unpublished_fixture_rejects_oversize_or_unaligned_programs() {
        let mut bytes = [0u8; COMMAND_BYTES];
        let mut scratch_bytes = [0u8; SLM_TPC_STRIDE];
        let scratch = ScratchPages::new(
            Dma::new(&mut scratch_bytes, 0x5200_0000), 0x0080_0000, 1,
        ).unwrap();
        let dma = Dma::new(&mut bytes, 0x5100_0000);
        let mut owner = ComputePages::new(dma, 0x0060_0000).unwrap();
        let plan = owner.prepare_r535_oracle_with_scratch(7, &scratch).unwrap();
        let windows = plan.windows().clone();
        let draft = compute_probe::draft(
            &[0xc56f, 0xc7c0],
            &windows,
            Grid {
                registers: 8,
                local_size: [1, 1, 1],
                groups: [1, 1, 1],
                shared_bytes: 0,
                barriers: 0,
                root_bytes: 0x280,
                scratch_per_tpc: 0x8000,
                tpc_count: 1,
                fence_token: 7,
            },
        )
        .unwrap();
        assert!(owner.stage_unpublished(&draft, &[0; PAGE + 16]).is_err());
        assert!(owner.stage_unpublished(&draft, &[0; 15]).is_err());
        assert_eq!(word(owner.dma.cpu, 0), 0);
        assert_eq!(word(owner.dma.cpu, 2 * PAGE), 0);
        assert_eq!(word(owner.dma.cpu, PUSH_OFFSET), 0);
    }

    #[test]
    fn scratch_owner_accounts_exact_nvk_stride_per_tpc_and_bounds_budget() {
        let mut bytes = [0u8; 2 * SLM_TPC_STRIDE];
        let scratch = ScratchPages::new(
            Dma::new(&mut bytes, 0x5200_0000), 0x0080_0000, 2,
        ).unwrap();
        assert_eq!(scratch.bytes(), 0x1_0000);
        assert_eq!(scratch.tpc_count(), 2);
        assert_eq!(scratch.extent().backing, 0x5200_0000..0x5201_0000);
        assert_eq!(scratch.extent().gpu_va, 0x0080_0000);

        let mut short = [0u8; SLM_TPC_STRIDE - PAGE];
        assert!(ScratchPages::new(
            Dma::new(&mut short, 0x5200_0000), 0x0080_0000, 1,
        ).is_err());
        let mut empty = [];
        assert!(ScratchPages::new(
            Dma::new(&mut empty, 0x5200_0000), 0x0080_0000, 0,
        ).is_err());
    }
}
