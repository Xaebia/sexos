
use crate::interrupts::SyscallRegs;
use core::sync::atomic::Ordering;
use x86_64::VirtAddr;

const RAW_PRINT_MAX: usize = 4096;

/// Reject addresses whose high bits do not match bit 47 (x86_64 canonical form).
#[inline]
fn is_canonical_addr(addr: u64) -> bool {
    matches!((addr as i64) >> 47, 0 | -1)
}

/// Validate that every 4 KiB page touched by `[start, start + len)` is mapped,
/// user-accessible, and has the requested read/write permissions under the
/// current PD's user-mode PKRU mask.
///
/// Does NOT hold GLOBAL_VAS or any allocator lock; it only reads the existing
/// page tables via `read_pte_flags`.
/// The caller may read `[start, start + len)` (see `validate_user_bytes`).
pub fn user_bytes_readable(start: u64, len: usize) -> bool { validate_user_bytes(start, len, false) }
/// The caller may write `[start, start + len)`.
pub fn user_bytes_writable(start: u64, len: usize) -> bool { validate_user_bytes(start, len, true) }

/// Parks the caller until its own inbox or reply slot has something, unless it already
/// does. The pending-wake handshake covers publication after these observations. No
/// event is consumed. Returns only if nothing parked; otherwise the task resumes in user
/// mode with `regs` as they are now.
/// Only a domain's main task sleeps here: a reply or message wakes the main task, so a
/// worker (a program's thread) returns at once and polls as before.
unsafe fn wait_unless_pending(regs: &mut crate::interrupts::SyscallRegs) {
    let pd = crate::core_local::CoreLocal::get().current_pd_ref();
    let current = crate::scheduler::SCHEDULERS[crate::core_local::CoreLocal::get().core_id as usize].current_task.load(core::sync::atomic::Ordering::Acquire);
    if current != pd.main_task.load(core::sync::atomic::Ordering::Acquire) { return; }
    if pd.inbox.waiting() == 0 { crate::scheduler::wait_for_message(regs as *const _); }
}

pub(crate) fn validate_user_bytes(start: u64, len: usize, writable: bool) -> bool {
    if len == 0 { return true; }
    // Validate the inclusive end address independently before any page
    // alignment, masking, or translation. Reject arithmetic wraparound
    // and any range that touches a non-canonical byte.
    let Some(inclusive_end) = start.checked_add((len as u64) - 1) else { return false };
    if !is_canonical_addr(start) || !is_canonical_addr(inclusive_end) { return false; }

    let pd = current_pd();
    let pkru = pd.current_pkru_mask.load(Ordering::Acquire);
    let (mut va, last_page) = (start & !0xFFFu64, inclusive_end & !0xFFFu64);
    loop {
        match crate::memory::manager::read_pte_flags(VirtAddr::new(va)) {
            // A page committed on first touch that the caller has not touched yet is
            // committed now, as a touch would, then checked again: a program's stack
            // (#306), a service's stack (`service_stack`), a pixel page (`pixel_pages`),
            // or Files's program image region (`boot_memory::program_image_commit`).
            // The walk reports an absent leaf as an error, so both arms try.
            Err(_) if crate::app_resources::stack_fault(pd, va) == Some(true)
                || crate::service_stack::commit(pd, va) == Some(true)
                || crate::pixel_pages::commit(pd.id, va) == Some(true)
                || crate::boot_memory::program_image_commit(pd.id, va) == Some(true) => continue,
            Ok(pte) => {
                let shift = (((pte >> 59) & 0xF) as u32) * 2;
                if (pte & 0x1) == 0 || (pte & 0x4) == 0 || (writable && (pte & 0x2) == 0)
                    || ((pkru >> shift) & 1) != 0 || (writable && ((pkru >> (shift + 1)) & 1) != 0)
                {
                    return false;
                }
            }
            Err(_) => return false,
        }
        if va == last_page { return true; }
        let Some(next) = va.checked_add(4096) else { return false };
        va = next;
    }
}

/// Syscall 28's registers for one inbox event: rax type, rsi caller_pd, rdx r10 r8 the
/// words, rdi caller_task.
fn return_event(regs: &mut SyscallRegs, event: [u64; 6]) -> u64 {
    regs.rsi = event[1]; regs.rdx = event[2]; regs.r10 = event[3]; regs.r8 = event[4]; regs.rdi = event[5];
    event[0]
}

/// Exact runtime region ABI, also exercised by the boot negative selftest.
/// Failed replies expose no prior input or address register values.
pub(crate) fn region_query(pd: &crate::capability::ProtectionDomain, number: u64,
    slot: u64, offset: u64, length: u64, rights: u64) -> [u64; 5]
{
    use crate::capability::CapabilityData;
    use sex_pdx::memory_region::{resolve_info, resolve_register_view};
    let fail = [u64::MAX, 0, 0, 0, 0];
    let Some(slot) = crate::capability_slot::decode_capability_slot(slot) else { return fail };
    let grant = match pd.find_capability(slot).map(|cap| cap.data) {
        Some(CapabilityData::Region(grant)) => Some(grant),
        Some(CapabilityData::Pci(data)) => data.bar0_view,
        _ => None,
    };
    match number {
        54 => resolve_register_view(grant.as_ref(), offset, length, rights)
            .map_or(fail, |v| [0, v.virtual_address, v.length, v.dma_address.unwrap_or(0), v.region_id as u64]),
        55 => resolve_info(grant.as_ref())
            .map_or(fail, |i| [0, i.length, i.rights as u64, i.peer_pd.unwrap_or(0) as u64, i.region_id as u64]),
        _ => fail,
    }
}

pub fn dispatch(regs: &mut SyscallRegs) -> u64 {
    let (rax, rdi, rsi, rdx, r10, r8) = (regs.rax, regs.rdi, regs.rsi, regs.rdx, regs.r10, regs.r8);
    crate::cpu_account::count_syscall();

    // Reject full-width selector aliases before lookup, dequeue, allocation,
    // mapping, or reply insertion. Validated selector casts below are safe.
    if !crate::capability_slot::valid_syscall_selectors(rax, rdi, rdx) {
        let error = match rax {
            0 => { regs.rsi = 0; sex_pdx::ERR_CAP_INVALID }
            28 => {
                // Preserve the existing invalid-listen/empty result contract.
                (regs.rsi, regs.rdx, regs.r10, regs.r8) = (0, 0, 0, 0);
                regs.rdi = 0;
                0
            }
            29 => 1,
            68 | 69 | 71 => { (regs.rsi, regs.rdx, regs.r10, regs.r8) = (0, 0, 0, 0); sex_pdx::pci_command::DENIED }
            _ => u64::MAX,
        };
        regs.rax = error;
        return error;
    }

    // A domain asked to end (a desktop restart, or the crash probe in test builds)
    // ends here, as a fault would end it.
    {
        let pd = crate::core_local::CoreLocal::get().current_pd();
        crate::service_restart::ran(pd);
        if crate::service_restart::end_requested(pd) {
            regs.rdi = 0xfe;
            unsafe { crate::scheduler::finish_current_task(regs as *const _) }
        }
        if option_env!("SEXOS_CRASH_PROBE").is_some() {
            if crate::crash_log::probe_pending(pd) {
                crate::crash_log::fault(pd, 0xff, regs.rcx, 0, 0, "crash probe");
                regs.rdi = 0xff;
                unsafe { crate::scheduler::finish_current_task(regs as *const _) }
            }
            // The hang probe: this service is stuck mid-request until the hang watch ends
            // it. Each wake runs the same syscall instruction again (it is 2 bytes long).
            if crate::service_restart::frozen(pd) {
                // The user RIP a resume returns to is the entry stub's saved rcx (see
                // `scheduler::yield_and_switch`: SyscallRegs + 72 + 112).
                unsafe { *((regs as *mut _ as *mut u8).add(184) as *mut u64) -= 2; }
                loop { unsafe { crate::scheduler::park_current_unless(regs as *const _, || false); } }
            }
        }
    }

    let result = match rax {
        85 => crate::crash_log::syscall(regs),
        87 => crate::mesh_stats::syscall(regs).unwrap_or_else(|| crate::cpu_account::syscall(regs)), // SYS_STATS: CPU time and memory by domain, read-only.
        0 => { // SYSCALL_PDX_CALL
            let (slot, num, arg0, arg1, arg2) = (rdi as u32, rsi, rdx, r10, r8);
            let (status, value) = if slot == 0 {
                use crate::capability_slot::{decode_bridge_op, BridgeOp};
                match decode_bridge_op(num) {
                    Some(BridgeOp::BootDisplayQuery) => {
                        crate::boot_display::query(current_pd().id, arg0, arg1, arg2)
                            .map_or((sex_pdx::ERR_CAP_INVALID, 0), |v| (0, v))
                    }
                    Some(BridgeOp::SerialRecord) => {
                        let (ptr, len) = (arg0 as *const u8, arg1 as usize);
                        if len == 0 {
                            (0, 0)
                        } else if ptr.is_null() || len > RAW_PRINT_MAX || !validate_user_bytes(arg0, len, false) {
                            (sex_pdx::ERR_CAP_INVALID, 0)
                        } else {
                            let mut copy = [0u8; RAW_PRINT_MAX];
                            crate::smap::user(|| unsafe { core::ptr::copy_nonoverlapping(ptr, copy.as_mut_ptr(), len) });
                            let slice = &copy[..len];
                            // The kernel's own prints hold this lock, so whole lines stay whole.
                            let _line = crate::serial::SERIAL1.lock();
                            if crate::serial::is_serial_present() { crate::serial::write_string(slice); }
                            // Services' own records are in the log the stop screen shows.
                            crate::console::write(slice);
                            (0, 0)
                        }
                    }
                    Some(BridgeOp::InitArg) => bridge_init_arg(),
                    None => (sex_pdx::ERR_CAP_INVALID, 0),
                }
            } else {
                crate::ipc::call(slot, num, arg0, arg1, arg2).map_or_else(|e| (e, 0), |_| (0, 0))
            };
            regs.rsi = value;
            status
        },

        28 => { // SYSCALL_PDX_LISTEN: the caller's next event, type 0 when nothing waits.
            use crate::capability::CapabilityData;
            let pd = current_pd();
            // Slot 0 is the caller's own inbox: an answer ahead of any request.
            let event = if rdi == 0 { crate::ipc::recv::take_event(pd) } else {
                let event = match pd.find_capability(rdi as u32).map(|c| c.data) {
                    Some(CapabilityData::InputRing) => {
                        crate::interrupts::INPUT_LISTENER.store(pd.id, Ordering::Relaxed);
                        // The pending byte: IRQ1 never came for it (x17 first boot: no keys).
                        let ring = &crate::interrupts::INPUT_RING;
                        ring.dequeue().or_else(|| { crate::keyboard::take_pending(|b| ring.enqueue(b).is_ok()); ring.dequeue() })
                            .map(|scancode| [0x201, 1, scancode as u64, 0, 0, 0])
                    }
                    Some(CapabilityData::MessageQueue) => pd.inbox.take_message(),
                    _ => None,
                }.unwrap_or([0; 6]);
                crate::service_restart::inbox(pd.id, event[0] != 0);
                event
            };
            return_event(regs, event)
        },

        29 => if crate::ipc::reply(rdi as u32, rsi) { 0 } else { 1 }, // SYSCALL_PDX_REPLY

        // Ambient physical allocation/mapping and runtime capability minting
        // are unavailable. Boot regions are queried through 54/55 only.
        30 | 31 | 50 | 51 => u64::MAX,
        40 => 0, // historical shared-buffer failure convention

        32 => { // SYSCALL_YIELD — cooperative scheduling fallback
            // When the preemptive LAPIC timer does not fire (QEMU limitation),
            // perform a full context switch to the next runnable PD here.
            // yield_and_switch saves the current user context from the syscall
            // entry stub's saved registers, then calls tick()+switch_to().
            // This function never returns; the current PD resumes only when
            // the scheduler round-robins back to it.
            unsafe {
                crate::scheduler::yield_and_switch(regs as *const _);
            }
        },

        43 => { // Existing ABI, now an idempotent boot BAR0 view query.
            let grant = match current_pd().find_capability(rdi as u32).map(|c| c.data) {
                Some(crate::capability::CapabilityData::Pci(data)) => data.bar0_view,
                _ => None,
            };
            if rsi != 0 { u64::MAX } else {
                sex_pdx::memory_region::resolve_register_view(grant.as_ref(), 0, if rdx == 0 { 4096 } else { rdx },
                    (sex_pdx::memory_region::QUERY_VIEW | sex_pdx::memory_region::READ | sex_pdx::memory_region::WRITE) as u64)
                    .map_or(u64::MAX, |view| view.virtual_address)
            }
        },
        54 | 55 => {
            let pd = crate::core_local::CoreLocal::get().current_pd_ref();
            let reply = region_query(pd, rax, rdi, rsi, rdx, r10);
            reply5(regs, reply)
        },
        56 => crate::paging::commit(current_pd(), rdi, rsi, rdx, r10, r8),
        57 | 59 => reply5(regs, if rax == 57 { crate::paging::query(current_pd(), rdi, rsi) } else { crate::paging::info(current_pd(), rdi) }),
        58 => crate::paging::reject(current_pd(), rdi, rsi),
        60 => crate::paging::reclaim(current_pd(), rdi, rsi, rdx, r10),
        61 => { let r = crate::paging::cleanup(current_pd(), rdi, rsi); reply5(regs, [r[0], r[1], r[2], 0, 0]) },

        62 => unsafe { crate::scheduler::finish_current_task(regs as *const _) }, // Self-only task finish; never returns.
        63 => {
            let pd = current_pd();
            if rdi == sex_pdx::app_lifecycle::WATCHER {
                use sex_pdx::app_lifecycle as l;
                let reply = match rdx {
                    l::WATCH => crate::app_resources::watch(pd, rsi),
                    l::LEND | l::LEND_WRITE => crate::app_resources::lend(pd, rsi, r10, rdx == l::LEND_WRITE),
                    l::TAKE_BACK => [crate::app_resources::take_back(pd, rsi, r10), 0],
                    _ => [l::INVALID, 0],
                };
                regs.rdx = reply[1];
                return reply[0];
            }
            reply5(regs, crate::app_resources::status(pd, rdi, rsi, rdx))
        },
        64 => if rdi == sex_pdx::app_lifecycle::WATCHER { crate::app_resources::unwatch(current_pd(), rsi, rdx) } else { crate::app_resources::ack(current_pd(), rdi, rsi) },
        65 => { let r = crate::app_resources::retire(current_pd(), rdi); reply5(regs, [r[0], r[1], r[2], r[3], 0]) },

        80 => crate::app_resources::force_end(current_pd(), rdi),
        81 => { // SYS_PROGRAM_MEMORY: self-only, pages from the caller's own row window.
            let pd = current_pd();
            // A BOOT service with an arena grows there; a program row in its window.
            // The top byte names a call other than GROW: RESERVE, DECOMMIT (program rows only).
            let (op, pages) = (rdi >> 56, if rdi >> 56 == 1 { rdi << 8 >> 8 } else { rdx });
            let reply = if op != 0 {
                crate::app_resources::lazy(pd, op, rsi, pages).map_or_else(|e| [e, 0, 0], |base| [0, base, 0])
            } else {
                crate::service_memory::grow(pd.id, rdi).unwrap_or_else(|| crate::app_resources::grow(pd, rdi))
            };
            // Every caller learns the machine's memory pressure, whatever the status.
            regs.r10 = crate::program_frames::pressure();
            reply3(regs, reply)
        },

        83 => { // SYS_PROGRAM_THREAD: workers of the caller's own run.
            if rdi == sex_pdx::program_threads::SPAWN_ON { crate::program_workers::spawn_service(regs) }
            else { crate::program_workers::call(regs, rdi, rsi, rdx, r10) }
        },

        82 => { // SYS_PROGRAM_CODE: self-only, the run's own heap pages become code or data.
            let pd = current_pd();
            let mut reply = crate::app_resources::code(pd, rdi, rsi, rdx);
            if reply[0] == crate::app_resource_state::RECALL { crate::denim::recall(pd.id); reply[0] = sex_pdx::program_code::RETRY; }
            reply3(regs, reply)
        },
        88 => reply5(regs, crate::denim::call(current_pd().id, rdi, rsi, rdx, r10, r8)), // SYS_DENIM: compressed memory, Denim only (sex_pdx::denim).
        84 => reply5(regs, crate::hal::acpi::invoke(current_pd(), rdi, rsi, rdx, r10, r8)), // SYS_POWER: shut down, restart, Files' flush answer, power sensors.
        79 => reply3(regs, crate::program_records::call(current_pd(), rdi, rsi, rdx)),
        67 => reply5(regs, crate::history_recovery::query(current_pd(), rdi, rsi)),
        66 => reply5(regs, crate::app_resources::activation(current_pd(), rdi, rsi, rdx)),
        68 => { let pd = current_pd(); reply5(regs, crate::pci_command::invoke(pd,rdi,rsi,rdx,r10,r8)) },
        69 => reply5(regs, crate::pci_command::identity(current_pd(), rdi, rsi, rdx, r10, r8)),
        90 => reply5(regs, crate::iommu::call(current_pd(), rdi, rsi, rdx, r10, r8)), // SYS_DMA: IOMMU loans of the caller's own memory to its own devices.
        75 => reply5(regs, crate::pci_command::virtio_layout(current_pd(), rdi, rsi, rdx, r10, r8)),
        71 => reply5(regs, crate::pci_command::network_config(current_pd(), rdi, rsi, rdx, r10, r8)),
        74 => reply5(regs, crate::trust_source::invoke(current_pd(), rdi, rsi, rdx, r10, r8)),
        76 => { // civil time: ms since the Unix epoch, for any task (sex_pdx::clock_source::civil)
            let (st, ms) = if rdi == sex_pdx::clock_source::civil::SET {
                (crate::clock_source::set_civil(current_pd().id, rsi), 0)
            } else {
                crate::clock_source::civil_ms().map_or_else(|e| (e, 0), |ms| (0, ms))
            };
            regs.rsi = ms;
            st
        },
        73 => reply5(regs, crate::clock_source::invoke(current_pd(), rdi, rsi, rdx, r10, r8)),
        72 => reply5(regs, crate::entropy_source::invoke(current_pd(), rdi, rsi, rdx, r10, r8)),

        34 => crate::interrupts::TICKS.load(Ordering::Relaxed), // SYSCALL_GET_TICKS — exposes kernel TICKS counter
        42 => 0, // SYS_SET_STATE: nothing to record.

        52 => { // SYS_NET_DIAG
            match rdi {
                0 => {
                    let (status, bytes, source) = crate::hal::pci::get_net_diag();
                    crate::serial_println!("[net.diag.syscall.reply] status={} bytes={} source={}", status, bytes, source);
                    ((status as u64) << 32) | ((source as u64) << 16) | (core::cmp::min(bytes, 0xFFFF) as u64)
                }
                1 => {
                    let len = crate::hal::pci::get_net_diag_body_len();
                    crate::serial_println!("[net.diag.body.len.reply] len={}", len);
                    len as u64
                }
                2..=9 => {
                    let idx = (rdi - 2) as usize;
                    let chunk = crate::hal::pci::get_net_diag_body_chunk(idx);
                    crate::serial_println!("[net.diag.body.chunk.reply] idx={} ok=1", idx);
                    chunk
                }
                _ => u64::MAX,
            }
        },

        70 => { // PDX_WAIT_SELF_TICKS: bounded delay, current BOOT task only.
            if rsi != 0 || rdx != 0 || r10 != 0 || r8 != 0 { sex_pdx::ERR_CAP_INVALID }
            else {
                regs.rax = 0;
                if unsafe {crate::scheduler::wait_for_message_ticks(regs as *const _,rdi)} {0}
                else { sex_pdx::ERR_CAP_INVALID }
            }
        },

        86 => crate::device_irq::syscall(regs), // SYS_DEVICE: own leases, own vectors, own bits.
        110 => crate::vmx::syscall(regs), // SYS_VM: Drag virtual machines, Machine capability only.
        111 => crate::gate::syscall(regs), // SYS_GATE: PKU gates between trusted services.

        100 => { // PDX_CALL_WAIT: syscall 0 to a slot, then syscall 53, in one entry.
            // The callee runs next on this core if it lives here (a handoff).
            regs.rsi = 0;
            match with_handoff(|| crate::ipc::call(rdi as u32, rsi, rdx, r10, r8)) {
                Ok(_) => { regs.rax = 0; unsafe { wait_unless_pending(regs) }; 0 }
                Err(e) => e,
            }
        },

        101 => { // PDX_REPLY_WAIT: syscall 29, then syscall 53 if it was delivered.
            if with_handoff(|| crate::ipc::reply(rdi as u32, rsi)) {
                regs.rax = 0; unsafe { wait_unless_pending(regs) }; 0
            } else { 1 }
        },

        102 => unsafe { crate::ipc::recv::call_recv(regs) }, // PDX_CALL_RECV: 100, answer in registers.
        103 => unsafe { crate::ipc::recv::reply_recv(regs) }, // PDX_REPLY_RECV: 101, next request in registers.
        104 => crate::scheduler::sched_syscall(rdi, rsi), // SYS_SCHED: the caller's own deadline class.
        105 => unsafe { crate::ipc_v2::syscall::endpoint_syscall(regs) }, // SYS_ENDPOINT: IPC v2 endpoints.
        106 => unsafe { crate::ipc_v2::syscall::notify_syscall(regs) }, // SYS_NOTIFY: IPC v2 notifications.
        112 => unsafe { crate::world_snapshot::syscall(regs) }, // SYS_WORLD: L0 snapshot/restore of one program record.

        53 => { // PDX_WAIT_SELF: only this domain's own inbox/reply events.
            if rdi != 0 { sex_pdx::ERR_CAP_INVALID } else { regs.rax = 0; unsafe { wait_unless_pending(regs) }; 0 }
        },

        _ => u64::MAX,
    };

    regs.rax = result;
    result
}

#[inline(always)]
fn current_pd() -> &'static crate::capability::ProtectionDomain {
    crate::core_local::CoreLocal::get().current_pd_ref()
}

#[inline(always)]
fn reply5(regs: &mut SyscallRegs, r: [u64; 5]) -> u64 {
    (regs.rsi, regs.rdx, regs.r10, regs.r8) = (r[1], r[2], r[3], r[4]);
    r[0]
}

#[inline(always)]
fn reply3(regs: &mut SyscallRegs, r: [u64; 3]) -> u64 {
    (regs.rsi, regs.rdx) = (r[1], r[2]);
    r[0]
}

#[inline(always)]
fn with_handoff<T>(f: impl FnOnce() -> T) -> T {
    let sched = &crate::scheduler::SCHEDULERS[crate::core_local::CoreLocal::get().core_id as usize];
    sched.arm_handoff(true);
    let out = f();
    sched.arm_handoff(false);
    out
}

fn bridge_init_arg() -> (u64, u64) {
    let core_id = crate::core_local::CoreLocal::get().core_id as usize;
    let task_ptr = crate::scheduler::SCHEDULERS[core_id].current_task.load(Ordering::Acquire);
    // Phase 1.5: Pure structural ownership via move semantics. No identity/PD-ID checks here.
    let Some(init_arg) = (unsafe { task_ptr.as_mut() }).and_then(|t| t.ext_init.take()) else {
        return (sex_pdx::ERR_CAP_INVALID, 0);
    };
    let l = init_arg.display_lease;
    // Pack lease: [8:bus][8:dev][8:func][16:vendor][16:device]
    (0, (l.bus as u64) | ((l.dev as u64) << 8) | ((l.func as u64) << 16)
        | ((l.vendor_id as u64) << 24) | ((l.device_id as u64) << 40))
}
