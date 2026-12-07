// SPDX-License-Identifier: GPL-3.0-only
//! PKU gates, kernel side (docs/handoff/PKU_GATES_STUDY_2026_11_18.md, P6.2; ABI in
//! `sex_pdx::gate`, syscall 111).
//!
//! A gate stub finds the running task's gate area with RDPID, which reads IA32_TSC_AUX.
//! `Scheduler::switch_to`, the one place a core starts running a task, loads TSC_AUX
//! from `TaskContext.gate_aux` once [`ON`] is set. Ring 3 cannot write TSC_AUX, and
//! Drag guests get neither RDTSCP nor the MSR, so a task's RDPID names its own area.
//!
//! The kernel owns everything a stub trusts: the stub pages (built by `sex_gate`, user
//! read+execute, key 0), the matrix page (one byte per stub, user read-only) and each
//! task's area: a frame page under [`FRAME_KEY`] (readable by every domain, writable
//! only under a stub's G value) and one slot page per domain the task enters, under
//! that domain's key, with the callee's stack top in it. The kernel writes all of them
//! through the HHDM alias, which PKU does not cover. Stubs live below the service code
//! (`loader::elf::pd_code_base`), so every entry is in rel32 reach.
//!
//! A Gate may also be exported under a number; a service holding a route (Domain
//! capability) to its owner binds it with OP_BIND_ROUTE.
//!
//! A callee runs on its caller's task, so three kernel paths know about gates (P6.2d):
//! a fault in the callee returns to the caller with `PEER_DIED` and is logged against
//! the callee ([`unwind`]); a system call from inside a gate is refused ([`inside`]),
//! so a callee can never act with its caller's capabilities; and a preempted task keeps
//! the PKRU it really had ([`keep_live_pkru`]), not its domain's.
//!
//! An unwind also resets the vector registers. Not yet: nested gate calls (a callee
//! calling a third service on the caller's task).
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use spin::Mutex;
use x86_64::structures::paging::PageTableFlags as F;
use x86_64::VirtAddr;

use crate::cap_gate_rules::{
    decode_gate_syscall, encode_gate_syscall_result, gate_area_va, gate_areas_alloc_bytes,
    gate_callee_stack_alloc_bytes, gate_callee_stack_top, gate_stub_page_offset,
    gate_stub_page_va, gate_stub_va, is_trusted_gate_domain, pt_walk_user_word,
    should_keep_live_pkru, unwind_gpr_writes, valid_gate_bind_pair, valid_gate_entry_pte,
    BoundStub, GateKeyConfig, GateRecord, GateState, GATE_CALLEE_STACK_PAGES, GATE_FRAME_KEY,
    GATE_MATRIX, GATE_MAX_AREAS, GATE_MAX_STUBS, GATE_PAGE, GATE_STUBS, GATE_STUB_BYTES,
    GATE_TSC_AUX,
};
use crate::capability::{CapabilityData, ProtectionDomain};
use crate::capability_table::{rights, ObjectCap, OBJECTS};
use sex_pdx::endpoint::{E_CLOSED, E_FULL, E_RIGHTS};
use sex_pdx::gate::*;

pub const TSC_AUX: u32 = GATE_TSC_AUX;
/// The gate frame key. Program rows gave it up for protection views; until they all
/// have, [`KEY_FREE`] keeps it closed to every domain and gates unavailable.
pub const FRAME_KEY: u8 = GATE_FRAME_KEY;
pub const KEY_FREE: bool = {
    use sex_pdx::organs::program_key as k;
    k(0) != FRAME_KEY && k(1) != FRAME_KEY && k(2) != FRAME_KEY
};

const _: () =
    assert!(sex_gate::template::LEN as u64 <= GATE_STUB_BYTES && GATE_MAX_STUBS < GATE_PAGE as usize);
const _: () = assert!(
    sex_gate::AREA_SHIFT == 18 && GATE_STUBS + GATE_MAX_STUBS as u64 * GATE_STUB_BYTES <= 0x4000_0000
);

/// Set by the first bind; from then on every switch loads TSC_AUX.
pub static ON: AtomicBool = AtomicBool::new(false);
static USABLE: AtomicBool = AtomicBool::new(false);
static AREAS: AtomicU64 = AtomicU64::new(0);
/// Frame page of each area, for the lock-free "is this task inside a call" check.
static FRAME_OF: [AtomicU64; GATE_MAX_AREAS as usize + 1] =
    [const { AtomicU64::new(0) }; GATE_MAX_AREAS as usize + 1];

static CLEAN_FPU: crate::fpu::FpuState = crate::fpu::FpuState::INIT;
static STATE: Mutex<GateState> = Mutex::new(GateState::new());

fn rdpid() -> u64 {
    let v: u64;
    unsafe { core::arch::asm!("rdpid {}", out(reg) v, options(nomem, nostack, preserves_flags)) };
    v
}

/// Boot check on the first core: RDPID exists and returns what was written to TSC_AUX.
pub fn init() -> bool {
    let has = core::arch::x86_64::__cpuid_count(7, 0).ecx & (1 << 22) != 0;
    let ok = has
        && crate::pku::PKU_ENABLED.load(Ordering::Acquire) != 0
        && unsafe {
            let mut m = x86_64::registers::model_specific::Msr::new(TSC_AUX);
            m.write(0x5A5);
            let seen = rdpid();
            m.write(0);
            seen == 0x5A5
        };
    USABLE.store(ok, Ordering::Release);
    crate::serial_println!(
        "[gate.rdpid] cpu={} usable={} frame_key_free={} gates=off",
        has as u8,
        ok as u8,
        KEY_FREE as u8
    );
    ok
}

fn hhdm() -> u64 {
    crate::HHDM_REQUEST.response().expect("GATE_NO_HHDM").offset
}

/// A fresh frame filled with `fill`, mapped user-mode at `va` under `key`.
fn page(va: u64, key: u8, flags: F, fill: u8) -> Result<u64, u64> {
    let frame = crate::memory::allocator::alloc_frame().ok_or(E_FULL)?;
    unsafe { core::ptr::write_bytes((frame + hhdm()) as *mut u8, fill, GATE_PAGE as usize) };
    let mut vas = crate::memory::manager::GLOBAL_VAS.lock();
    vas.as_mut()
        .ok_or(E_FULL)?
        .map_physical_range(
            VirtAddr::new(va),
            frame,
            GATE_PAGE,
            F::PRESENT | F::USER_ACCESSIBLE | flags,
            key,
        )
        .map_err(|_| E_FULL)?;
    Ok(frame)
}

fn put(frame: u64, offset: u64, value: u64) {
    unsafe { ((frame + hhdm() + offset) as *mut u64).write_volatile(value) }
}

fn get(frame: u64, offset: u64) -> u64 {
    unsafe { ((frame + hhdm() + offset) as *const u64).read_volatile() }
}

/// The word at user address `va`, read through the page tables (PKU does not apply).
fn peek(va: u64) -> Option<u64> {
    let cr3 = x86_64::registers::control::Cr3::read()
        .0
        .start_address()
        .as_u64();
    pt_walk_user_word(cr3, va, get)
}

fn me() -> &'static ProtectionDomain {
    crate::core_local::CoreLocal::get().current_pd_ref()
}

fn table(pd: &ProtectionDomain) -> &'static crate::capability_table::CapabilityTable {
    unsafe { &*pd.cap_table }
}

fn live(object: u32, generation: u32) -> bool {
    OBJECTS.live(&ObjectCap {
        object,
        generation,
        rights: 0,
        badge: 0,
    })
}

/// Gates join trusted services only: never a program row, a record or the browser.
fn trusted(pd: &ProtectionDomain) -> bool {
    use sex_pdx::organs::{program_key, RECORD_KEY, SHARED_PROGRAM_KEY};
    let cfg = GateKeyConfig {
        max_domain: sex_gate::MAX_DOMAIN,
        frame_key: FRAME_KEY,
        record_key: RECORD_KEY,
        shared_program_key: SHARED_PROGRAM_KEY,
        prog0_key: program_key(0),
        prog2_key: program_key(2),
        untrusted_key: crate::pku::UNTRUSTED,
    };
    is_trusted_gate_domain(pd.id, pd.pku_key, &cfg)
}

/// Stubs whose Gate died (destroyed, or its owner's incarnation ended) deny.
fn sweep(st: &mut GateState) {
    let matrix = st.matrix;
    st.sweep(live, |i| unsafe {
        ((matrix + hhdm() + i as u64 + 1) as *mut u8).write_volatile(0);
    });
}

/// OP_CREATE: a Gate into the caller's own code at `entry`, exported as `export`.
fn create(entry: u64, export: u64) -> Result<u64, u64> {
    let pd = me();
    if !trusted(pd) || export > 255 {
        return Err(E_RIGHTS);
    }
    let pte =
        crate::memory::manager::read_pte_flags(VirtAddr::try_new(entry).map_err(|_| E_RIGHTS)?)
            .map_err(|_| E_RIGHTS)?;
    if !valid_gate_entry_pte(pte, F::USER_ACCESSIBLE.bits(), F::NO_EXECUTE.bits(), pd.pku_key) {
        return Err(E_RIGHTS);
    }
    let cap = OBJECTS.create(pd.id).ok_or(E_FULL)?;
    let mut st = STATE.lock();
    sweep(&mut st);
    let gate = GateRecord {
        object: cap.object,
        generation: cap.generation,
        callee: pd.id,
        entry,
        export,
    };
    if st.register_gate(gate).is_err() {
        OBJECTS.destroy(cap.object);
        return Err(sex_pdx::endpoint::E_BUSY);
    }
    match table(pd).install(CapabilityData::Gate(cap)) {
        Ok(slot) => Ok(slot as u64),
        Err(_) => {
            OBJECTS.destroy(cap.object);
            st.gates.pop();
            Err(E_FULL)
        }
    }
}

/// OP_DESTROY: the owner ends a Gate; its stubs deny from now on.
fn destroy(slot: u32) -> Result<u64, u64> {
    let pd = me();
    let Some(CapabilityData::Gate(cap)) = table(pd).find(slot).map(|c| c.data) else {
        return Err(sex_pdx::ERR_CAP_INVALID);
    };
    if !OBJECTS.live(&cap) {
        return Err(E_CLOSED);
    }
    if OBJECTS.owner(cap.object) != Some(pd.id) {
        return Err(E_RIGHTS);
    }
    OBJECTS.destroy(cap.object);
    table(pd).revoke(slot);
    sweep(&mut STATE.lock());
    Ok(0)
}

/// OP_BIND: the Gate capability in `slot`. OP_BIND_ROUTE: the Gate the service behind
/// the route in `slot` exported as `export`; holding the route is the authority.
fn bind(slot: u32, route: Option<u64>) -> Result<u64, u64> {
    if !KEY_FREE || !USABLE.load(Ordering::Acquire) {
        return Err(UNAVAILABLE);
    }
    let caller = me();
    if !trusted(caller) {
        return Err(E_RIGHTS);
    }
    let mut st = STATE.lock();
    sweep(&mut st);
    let gate = match route {
        None => {
            let Some(CapabilityData::Gate(cap)) = table(caller).find(slot).map(|c| c.data) else {
                return Err(sex_pdx::ERR_CAP_INVALID);
            };
            if !OBJECTS.live(&cap) {
                return Err(E_CLOSED);
            }
            if !cap.allows(rights::CALL) {
                return Err(E_RIGHTS);
            }
            st.find_gate_by_cap(cap.object, cap.generation)
        }
        Some(export) => {
            let held = crate::capability_slot::decode_capability_slot(slot as u64)
                .and_then(|s| table(caller).find(s));
            let Some(CapabilityData::Domain(target)) = held.map(|c| c.data) else {
                return Err(sex_pdx::ERR_CAP_INVALID);
            };
            st.find_gate_by_export(target, export)
        }
    }
    .ok_or(E_CLOSED)?;
    let callee = crate::ipc::DOMAIN_REGISTRY
        .get(gate.callee)
        .ok_or(E_CLOSED)?;
    if !valid_gate_bind_pair(true, trusted(callee), caller.pku_key, callee.pku_key) {
        return Err(E_RIGHTS);
    }
    let areas = match AREAS.load(Ordering::Acquire) {
        0 => {
            let base =
                crate::memory::va_allocator::allocate_va(gate_areas_alloc_bytes(sex_gate::AREA_SHIFT))
                    .ok_or(E_FULL)?;
            AREAS.store(base, Ordering::Release);
            base
        }
        base => base,
    };
    if st.matrix == 0 {
        st.matrix = page(GATE_MATRIX, 0, F::NO_EXECUTE, 0)?;
    }
    let id = match st.find_stub(gate.object, gate.generation, caller.id) {
        Some(id) => id,
        None => {
            let (id, at, index) = st.next_stub_slot().ok_or(E_FULL)?;
            let code = sex_gate::build(&sex_gate::Stub {
                at,
                matrix: GATE_MATRIX + id as u64,
                id,
                frame_key: FRAME_KEY,
                caller_pkru: caller.base_pkru_mask,
                callee_pkru: callee.base_pkru_mask,
                caller: caller.id,
                callee: callee.id,
                entry: gate.entry,
                areas,
            })
            .map_err(|_| E_RIGHTS)?;
            while st.pages.len() <= index {
                let va = gate_stub_page_va(st.pages.len());
                let frame = page(va, 0, F::empty(), 0xCC)?; // int3 between stubs
                st.pages.push(frame);
            }
            unsafe {
                core::ptr::copy_nonoverlapping(
                    code.as_ptr(),
                    (st.pages[index] + hhdm() + gate_stub_page_offset(at)) as *mut u8,
                    code.len(),
                );
            }
            st.stubs.push(BoundStub {
                object: gate.object,
                generation: gate.generation,
                caller: caller.id,
                callee: callee.id,
            });
            id
        }
    };
    area(&mut st, areas, caller, callee)?;
    unsafe { ((st.matrix + hhdm() + id as u64) as *mut u8).write_volatile(1) };
    ON.store(true, Ordering::Release);
    Ok(gate_stub_va(id))
}

/// This task's gate area, with slot pages for `caller` and `callee` (and the callee's
/// stack for this task). The first bind also points this core's TSC_AUX at it.
fn area(
    st: &mut GateState,
    areas: u64,
    caller: &ProtectionDomain,
    callee: &ProtectionDomain,
) -> Result<(), u64> {
    let core = crate::core_local::CoreLocal::get().core_id as usize;
    let task = crate::scheduler::SCHEDULERS[core]
        .current_task
        .load(Ordering::Acquire);
    if task.is_null() {
        return Err(E_RIGHTS);
    }
    let ctx = unsafe { &mut (*task).context };
    if ctx.pd_id as u32 != caller.id {
        return Err(E_RIGHTS);
    }
    st.ensure_area_zero();
    if ctx.gate_aux == 0 {
        if let Some((index, frame)) = st.reuse_area(task as usize, |prev_task, i| {
            let prev_aux = unsafe { (*(prev_task as *const crate::scheduler::Task)).context.gate_aux };
            prev_aux != i as u64
        }) {
            put(frame, sex_gate::frame::DEPTH as u64, 0);
            put(frame, sex_gate::frame::CUR as u64, caller.base_pkru_mask as u64);
            put(frame, sex_gate::frame::ACTIVE as u64, 1 << caller.id);
            ctx.gate_aux = index;
            unsafe { x86_64::registers::model_specific::Msr::new(TSC_AUX).write(index) };
        }
    }
    if ctx.gate_aux == 0 {
        let index = st.next_area_index().ok_or(E_FULL)?;
        let frame = page(
            gate_area_va(areas, index, sex_gate::AREA_SHIFT),
            FRAME_KEY,
            F::WRITABLE | F::NO_EXECUTE,
            0,
        )?;
        put(frame, sex_gate::frame::CUR as u64, caller.base_pkru_mask as u64);
        put(frame, sex_gate::frame::ACTIVE as u64, 1 << caller.id);
        st.push_area(frame, task as usize);
        FRAME_OF[index as usize].store(frame, Ordering::Release);
        ctx.gate_aux = index;
        unsafe { x86_64::registers::model_specific::Msr::new(TSC_AUX).write(index) };
    }
    let index = ctx.gate_aux as usize;
    let base = gate_area_va(areas, index as u64, sex_gate::AREA_SHIFT);
    for (pd, stack) in [(caller, false), (callee, true)] {
        if st.area_has_slot(index, pd.id) {
            continue;
        }
        let slot = page(
            base + sex_gate::slot_offset(pd.id) as u64,
            pd.pku_key,
            F::WRITABLE | F::NO_EXECUTE,
            0,
        )?;
        if stack {
            // One unmapped guard page below the callee's stack.
            let va = crate::memory::va_allocator::allocate_va(gate_callee_stack_alloc_bytes())
                .ok_or(E_FULL)?;
            for p in 1..=GATE_CALLEE_STACK_PAGES {
                page(va + p * GATE_PAGE, pd.pku_key, F::WRITABLE | F::NO_EXECUTE, 0)?;
            }
            put(slot, sex_gate::slot::STACK as u64, gate_callee_stack_top(va));
        }
        st.record_area_slot(index, pd.id, slot);
    }
    Ok(())
}

/// Depth of the gate calls `ctx`'s task is in (0: none, or no area).
fn depth(ctx: &crate::scheduler::TaskContext) -> u64 {
    match FRAME_OF
        .get(ctx.gate_aux as usize)
        .map(|f| f.load(Ordering::Acquire))
    {
        Some(frame) if frame != 0 && ctx.gate_aux != 0 => get(frame, sex_gate::frame::DEPTH as u64),
        _ => 0,
    }
}

fn current_context() -> Option<&'static mut crate::scheduler::TaskContext> {
    let core = crate::core_local::CoreLocal::get().core_id as usize;
    let task = crate::scheduler::SCHEDULERS[core]
        .current_task
        .load(Ordering::Acquire);
    (!task.is_null()).then(|| unsafe { &mut (*task).context })
}

/// True when a system call comes from inside a gate call: only the callee runs then.
pub fn inside(_regs: &crate::interrupts::SyscallRegs) -> bool {
    ON.load(Ordering::Acquire) && current_context().is_some_and(|ctx| depth(ctx) != 0)
}

/// A preempted task resumes with the PKRU it had, which inside a gate is the callee's.
/// The switching stub saved it in the dummy error slot.
pub unsafe fn keep_live_pkru(
    ctx: &mut crate::scheduler::TaskContext,
    frame: &x86_64::structures::idt::InterruptStackFrame,
) {
    if !ON.load(Ordering::Acquire) || crate::pku::PKU_ENABLED.load(Ordering::Relaxed) == 0 {
        return;
    }
    // Inside a stub the depth can read 0 while its PKRU already opens the frame: from
    // the entry WRPKRU until the depth is raised, and on the way out once it is lowered
    // until the closing WRPKRU. A preempt there must keep that PKRU as well.
    let rip = frame.instruction_pointer.as_u64();
    if !should_keep_live_pkru(frame.code_segment.0, rip, depth(ctx)) {
        return;
    }
    ctx.pkru = unsafe { *(frame as *const _ as *const u64).offset(-1) } & 0xFFFF_FFFF;
}

/// A user fault on a task inside a gate call is the callee's: undo the top call and
/// return to the caller's stub call site with `PEER_DIED`, its stack, callee-saved
/// registers and keys taken from its own slot. The fault stubs push the 15 GPRs just
/// below the frame and return through IRETQ.
pub unsafe fn unwind(
    frame: &mut x86_64::structures::idt::InterruptStackFrame,
    vector: u64,
    error: u64,
    address: u64,
) -> bool {
    if !ON.load(Ordering::Acquire) || frame.code_segment.0 & 3 != 3 {
        return false;
    }
    let Some(ctx) = current_context() else {
        return false;
    };
    if depth(ctx) == 0 {
        return false;
    }
    let aux = ctx.gate_aux as usize;
    let st = STATE.lock();
    let Some(area) = st.areas.get(aux).filter(|_| aux != 0) else {
        return false;
    };
    let cur_depth = get(area.frame, sex_gate::frame::DEPTH as u64);
    let Some((area_frame, target)) = st.resolve_unwind(
        aux,
        cur_depth,
        sex_gate::MAX_DEPTH,
        sex_gate::frame::FRAMES as u64,
        get,
    ) else {
        return false;
    };
    let Some(caller) = crate::ipc::DOMAIN_REGISTRY.get(target.caller) else {
        return false;
    };
    let rsp = get(target.slot_frame, sex_gate::slot::RSP as u64);
    let Some(ret) = peek(rsp) else {
        return false;
    };
    put(area_frame, target.top_offset, 0);
    put(area_frame, sex_gate::frame::DEPTH as u64, cur_depth - 1);
    put(
        area_frame,
        sex_gate::frame::ACTIVE as u64,
        get(area_frame, sex_gate::frame::ACTIVE as u64) & !(1 << target.callee),
    );
    put(
        area_frame,
        sex_gate::frame::CUR as u64,
        caller.base_pkru_mask as u64,
    );
    put(target.slot_frame, sex_gate::slot::ID as u64, 0);
    let base = frame as *mut _ as *mut u64;
    let rip = unsafe { base.read() };
    let saved = core::array::from_fn(|i| get(target.slot_frame, sex_gate::slot::SAVED as u64 + 8 * i as u64));
    // Below the frame: -2 r15 -3 r14 -4 r13 -5 r12 -6..-9 r11..r8 -10 rdi -11 rsi
    // -12 rbp -13 rdx -14 rcx -15 rbx -16 rax.
    let regs = unwind_gpr_writes(saved, PEER_DIED);
    unsafe {
        for (at, value) in regs {
            base.offset(at).write(value);
        }
        base.write(ret); // RIP
        base.add(3).write(rsp + 8); // RSP
        // The callee's vector, x87 and AVX-512 state is still live (it is saved only on a
        // switch): reset all of it, so nothing of the callee's reaches the caller.
        crate::fpu::restore(&CLEAN_FPU);
        if crate::pku::PKU_ENABLED.load(Ordering::Relaxed) != 0 {
            core::arch::asm!(
                "wrpkru",
                in("eax") caller.base_pkru_mask,
                in("ecx") 0,
                in("edx") 0,
                options(nostack)
            );
        }
    }
    crate::serial_println!(
        "[gate.unwind] caller={} callee={} vector={} address={:#x}",
        target.caller,
        target.callee,
        vector,
        address
    );
    crate::crash_log::fault(target.callee, vector, rip, address, error, "gate callee");
    true
}

/// SYS_GATE (111): rdi = op | slot << 8, rsi = argument; rsi out = value.
pub fn syscall(regs: &mut crate::interrupts::SyscallRegs) -> u64 {
    let (op, slot) = decode_gate_syscall(regs.rdi);
    let result = match op {
        OP_CREATE => create(regs.rsi, regs.rdx),
        OP_BIND => bind(slot, None),
        OP_BIND_ROUTE => bind(slot, Some(regs.rsi)),
        OP_DESTROY => destroy(slot),
        _ => Err(sex_pdx::ERR_CAP_INVALID),
    };
    let (status, value) = encode_gate_syscall_result(result);
    regs.rsi = value;
    status
}
