use x86_64::structures::idt::{InterruptDescriptorTable, InterruptStackFrame};
use crate::serial_println;
use crate::gdt;
use crate::ipc_ring::RingBuffer;
use lazy_static::lazy_static;

use core::sync::atomic::{AtomicU64, Ordering};
use sex_kernel_rules::trap_elf_rules::traps;
static TIMER_LOGS: traps::TimerLogBudgets = traps::TimerLogBudgets::new();
static PS2_LOGS: traps::Ps2LogBudgets = traps::Ps2LogBudgets::new();

lazy_static! {
    /// Global Uptime Ticks (incremented by LAPIC timer).
    pub static ref TICKS: AtomicU64 = AtomicU64::new(0);

    /// Global lock-free input ring buffer for Ring-3 consumption
    pub static ref INPUT_RING: RingBuffer<u8, 512> = RingBuffer::new();
}

static IRQ_ROUTES: traps::IrqRouteTable = traps::IrqRouteTable::new();

pub fn register_irq_route(vector: u8, pd_id: u32) {
    IRQ_ROUTES.register(vector, pd_id);
    serial_println!("IRQ: Registered Vector {:#x} to PD {}", vector, pd_id);
}

lazy_static! {
    static ref IDT: InterruptDescriptorTable = {
        let mut idt = InterruptDescriptorTable::new();
        idt.breakpoint.set_handler_fn(breakpoint_handler);
        unsafe {
            // NMIs can land between SYSCALL and the stack switch, or between `pop rsp` and
            // SYSRET, when RSP is the caller's: they always take their own stack.
            idt.non_maskable_interrupt.set_handler_fn(nmi_handler).set_stack_index(gdt::NMI_IST_INDEX as u16 + 1);
            idt.double_fault.set_handler_fn(double_fault_handler)
                .set_stack_index(gdt::DOUBLE_FAULT_IST_INDEX as u16 + 1);
            
            // critical stubs (naked)
            idt.page_fault.set_handler_addr(x86_64::VirtAddr::new(page_fault_stub as *const () as u64));
            idt.general_protection_fault.set_handler_addr(x86_64::VirtAddr::new(general_protection_fault_stub as *const () as u64));
            // Faults a program can cause end only that program (see `end_user_fault`).
            idt.divide_error.set_handler_addr(x86_64::VirtAddr::new(divide_error_stub as *const () as u64));
            idt.overflow.set_handler_addr(x86_64::VirtAddr::new(overflow_stub as *const () as u64));
            idt.bound_range_exceeded.set_handler_addr(x86_64::VirtAddr::new(bound_range_stub as *const () as u64));
            idt.invalid_opcode.set_handler_addr(x86_64::VirtAddr::new(invalid_opcode_stub as *const () as u64));
            idt.x87_floating_point.set_handler_addr(x86_64::VirtAddr::new(x87_floating_point_stub as *const () as u64));
            idt.simd_floating_point.set_handler_addr(x86_64::VirtAddr::new(simd_floating_point_stub as *const () as u64));
            idt.alignment_check.set_handler_addr(x86_64::VirtAddr::new(alignment_check_stub as *const () as u64));
            idt[0x20].set_handler_addr(x86_64::VirtAddr::new(timer_interrupt_stub as *const () as u64));
            idt[crate::smp::PREEMPT_VECTOR].set_handler_addr(x86_64::VirtAddr::new(preempt_interrupt_stub as *const () as u64));
        }

        idt[0x40].set_handler_fn(revoke_key_handler);
        idt[0x21].set_handler_fn(keyboard_interrupt_handler);
        idt[0x22].set_handler_fn(generic_irq_handler); 
        for (i, handler) in crate::device_irq::HANDLERS.iter().enumerate() {
            idt[crate::device_irq::FIRST_VECTOR + i as u8].set_handler_fn(*handler);
        }
        idt[crate::hal::acpi::SCI_VECTOR].set_handler_fn(sci_handler);
        idt[crate::smp::tlb::VECTOR].set_handler_fn(tlb_shootdown_handler);
        idt[crate::smp::WAKE_VECTOR].set_handler_fn(wake_handler);
        idt
    };
}

use x86_64::registers::model_specific::{LStar, SFMask, Efer, EferFlags};
use x86_64::VirtAddr;

pub fn init_idt() {
    serial_println!("   → Loading IDTR...");
    IDT.load();
    serial_println!("   → IDTR loaded successfully");

    unsafe {
        serial_println!("   → Setting up LSTAR (Syscall Entry)...");
        LStar::write(VirtAddr::new(syscall_entry as *const () as u64));
        serial_println!("   → Setting up STAR...");
        let selectors = crate::gdt::get_selectors();

        use x86_64::registers::model_specific::Star;

        // Intel/AMD Contract: STAR[47:32] = SYSCALL CS/SS, STAR[63:48] = SYSRET CS/SS
        Star::write(
            selectors.user_cs,
            selectors.user_ss,
            selectors.kernel_cs,
            selectors.kernel_ss,
        ).expect("Failed to write STAR MSR");

        serial_println!("→ STAR MSR locked");
        // Enter Rust only after the GS/RSP transition is protected. The original
        // user flags remain in R11 and are restored by SYSRET/the forged IRET.
        use x86_64::registers::rflags::RFlags;
        // NT too: a caller's NT left set makes the kernel's next IRETQ (a task switch
        // inside the call) raise #GP in ring 0. IOPL is masked as Linux does.
        SFMask::write(RFlags::from_bits_truncate(traps::SYSCALL_RFLAGS_MASK));
        Efer::write(Efer::read() | EferFlags::SYSTEM_CALL_EXTENSIONS);
        serial_println!("   → Syscall setup COMPLETE (IF/DF/TF/AC/NT/IOPL masked at entry)");    }
}

pub use sex_kernel_rules::trap_elf_rules::traps::SyscallRegs;


#[no_mangle]
pub extern "C" fn syscall_stub_after_swapgs() {
    serial_println!("syscall.stub.enter.raw");
}

#[no_mangle]
pub extern "C" fn syscall_stub_after_kstack_switch() {
    serial_println!("syscall.stub.after.kstack.switch");
}

#[no_mangle]
pub extern "C" fn syscall_stub_before_dispatch() {
    serial_println!("syscall.stub.before.dispatch");
}

#[unsafe(naked)]
pub unsafe extern "C" fn syscall_entry() {
    core::arch::naked_asm!(
        "swapgs",
        "mov gs:[24], rsp", // Scratch: temporarily save user RSP
        "mov rsp, gs:[16]",  // Load Kernel RSP
        // Push user RSP onto the per-task kernel stack immediately.
        // gs:[24] is a shared per-core slot; if the timer preempts this task
        // mid-syscall and another task runs its own syscall, gs:[24] gets
        // overwritten. Saving user RSP on the kernel stack (per-task) prevents
        // that race. yield_and_switch reads user RSP from base+128, not gs:[24].
        "push qword ptr gs:[24]", // Save user RSP on per-task kernel stack

        // 1. SAVE ALL STATE BEFORE CLOBBERING
        "push r11",         // Save User RFLAGS
        "push rcx",         // Save User RIP
        "push rax",         // Save Syscall Number (rax)
        "push rdi",         // Save Arg 0 (rdi)
        "push rsi",         // Save Arg 1 (rsi)
        "push rdx",         // Save Arg 2 (rdx)
        "push r10",         // Save Arg 3 (r10)
        "push r8",          // Save Arg 4 (r8)
        "push r9",          // Save Arg 5 (r9)

        // 2. Read and Save User PKRU, then Enter God Mode (single PKU_ENABLED check)
        "cmp byte ptr [rip + {pku_enabled}], 0",
        "je 90f",
        "xor ecx, ecx",
        "rdpkru",
        "mov r10, rax",     // r10 is already saved above; stash user PKRU across wrpkru
        "xor eax, eax",
        "xor edx, edx",
        "wrpkru",
        "mov rax, r10",
        "jmp 91f",
        "90:",
        "xor eax, eax",
        "91:",
        "push rax",         // Save PKRU mask to stack

        // 5. Save Callee-Saved Registers
        "push rbp", "push rbx", "push r12", "push r13", "push r14", "push r15",
        "mov rbp, rsp",

        // 6. Build SyscallRegs (Volatiles + Args)
        // Stack at this point (top down):
        // [rbp+0..47]: r15-rbp (48)
        // [rbp+48]: PKRU mask (8)
        // [rbp+56]: r9 (8)
        // [rbp+64]: r8 (8)
        // [rbp+72]: r10 (8)
        // [rbp+80]: rdx (8)
        // [rbp+88]: rsi (8)
        // [rbp+96]: rdi (8)
        // [rbp+104]: rax (8)
        // [rbp+112]: rcx (8) - RIP
        // [rbp+120]: r11 (8) - RFLAGS
        // [rbp+128]: user RSP (8) - pushed first, popped last via `pop rsp`

        "push qword ptr [rbp + 120]", // r11
        "push qword ptr [rbp + 112]", // rcx
        "push qword ptr [rbp + 56]",  // r9
        "push qword ptr [rbp + 64]",  // r8
        "push qword ptr [rbp + 72]",  // r10
        "push qword ptr [rbp + 80]",  // rdx
        "push qword ptr [rbp + 88]",  // rsi
        "push qword ptr [rbp + 96]",  // rdi
        "push qword ptr [rbp + 104]", // rax

        // Call Handler
        "mov rdi, rsp",     // Pointer to SyscallRegs
        "call syscall_handler",
        // A wait inside the call may have left IF set (idle is STI;HLT). An interrupt
        // after `pop rsp` below would push onto the caller's stack with the user GS.
        "cli",

        // 6.5 Propagate modified regs back to original saved slots.
        // dispatch may set regs.rdi/rsi/rdx/r10/r8 (PDX receive task and payload).
        // Copy every output back to the saved slots used by the return path.
        "mov rcx, [rsp + 8]",  // SyscallRegs.rdi (offset 8)
        "mov [rbp + 96], rcx", // original saved RDI slot
        "mov rcx, [rsp + 16]", // SyscallRegs.rsi (offset 16 in struct)
        "mov [rbp + 88], rcx", // original saved RSI slot
        "mov rcx, [rsp + 24]", // SyscallRegs.rdx (offset 24)
        "mov [rbp + 80], rcx", // original saved RDX slot
        "mov rcx, [rsp + 32]", // SyscallRegs.r10 (offset 32)
        "mov [rbp + 72], rcx", // original saved R10 slot
        "mov rcx, [rsp + 40]", // SyscallRegs.r8 (offset 40)
        "mov [rbp + 64], rcx", // original saved R8 slot

        // 7. RESTORE C-ABI VOLATILES
        "add rsp, 72",      // Discard SyscallRegs

        // 8. Restore Callee-Saved Registers
        "pop r15", "pop r14", "pop r13", "pop r12", "pop rbx", "pop rbp",

        // 9. Restore PKRU Mask
        "pop rdi",          // Pop original PKRU mask into rdi
        "push rax",         // Stash return value
        "cmp byte ptr [rip + {pku_enabled}], 0",
        "je 93f",
        "mov rax, rdi",
        "xor ecx, ecx",
        "xor edx, edx",
        "wrpkru",
        "93:",
        "pop rax",
        // SYSRET to a non-canonical RCX faults in ring 0 on the caller's RSP (CVE-2012-0217).
        // A SYSCALL as the last bytes below the hole is the only way to get one: send it to
        // address 0, where it faults in ring 3 and ends only that task.
        "mov rdi, [rsp + 56]", // saved user RIP
        "shr rdi, 47",
        "jz 94f",
        "mov qword ptr [rsp + 56], 0",
        "94:",

        // 10. Restore Saved Volatiles
        "pop r9", "pop r8", "pop r10", "pop rdx", "pop rsi", "pop rdi",
        "add rsp, 8",       // Discard rax (return value already in rax)
        "pop rcx",          // RIP
        "pop r11",          // RFLAGS

        "pop rsp",          // Restore user RSP from per-task kernel stack (pushed at entry)
        "swapgs",
        "sysretq",
        pku_enabled = sym crate::pku::PKU_ENABLED,
    );
}

#[no_mangle]
pub extern "C" fn syscall_handler(regs: &mut SyscallRegs) -> u64 {
    // syscall_entry already opened every key; a second write only costs time.
    crate::scheduler::observe_user_entry();
    if crate::gate::inside(regs) { return sex_pdx::gate::IN_GATE; }
    crate::jitter::delay(crate::jitter::Site::Entry);
    crate::syscalls::dispatch(regs)
}

// ── Assembly Stubs ──────────────────────────────────────────────────────────

macro_rules! switching_stub { ($name:ident, $handler:ident) => {
#[unsafe(naked)]
pub unsafe extern "C" fn $name() {
    core::arch::naked_asm!(
        "cld", // the interrupted code may have DF set (a backward memmove); Rust code needs it clear
        "push 0", // DUMMY ERROR CODE
        "push r15", "push r14", "push r13", "push r12", "push r11", "push r10", "push r9", "push r8",
        "push rdi", "push rsi", "push rbp", "push rdx", "push rcx", "push rbx", "push rax",
        
        // CPU Frame = 40 bytes. GPRs = 120 bytes. Error Code = 8 bytes.
        // RIP is at 128. CS is at 136.
        "mov rax, [rsp + 136]", 
        "test al, 3", 
        "jz 1f", 
        "swapgs", 
        "1:",
        "lfence", // no speculative GS use down the unswapped path (CVE-2019-1125)

        "cmp byte ptr [rip + {pku_enabled}], 0",
        "je 3f",
        // Reuse the dummy error qword after all GPRs are saved. A returning
        // NoRunnable/kernel timer must restore entry PKRU, not leave it open.
        // The switch path still discards this slot; frame offsets do not move.
        "xor ecx, ecx",
        "rdpkru",
        "mov [rsp + 120], rax",
        "xor eax, eax",
        "xor ecx, ecx",
        "xor edx, edx",
        "wrpkru",
        "3:",

        "sub rsp, 8", // ALIGN STACK TO 16 BYTES
        "lea rdi, [rsp + 136]", // rdi points to InterruptStackFrame (RIP)
        "call {handler}",
        "add rsp, 8", // UNDO ALIGNMENT

        "cmp byte ptr [rip + {pku_enabled}], 0",
        "je 4f",
        "mov eax, [rsp + 120]",
        "xor ecx, ecx",
        "xor edx, edx",
        "wrpkru",
        "4:",

        "mov rax, [rsp + 136]", 
        "test al, 3", 
        "jz 2f", 
        "swapgs", 
        "2:",

        "pop rax", "pop rbx", "pop rcx", "pop rdx", "pop rbp", "pop rsi", "pop rdi",
        "pop r8", "pop r9", "pop r10", "pop r11", "pop r12", "pop r13", "pop r14", "pop r15",
        "add rsp, 8", // DISCARD DUMMY ERROR CODE
        "iretq",
        pku_enabled = sym crate::pku::PKU_ENABLED,
        handler = sym $handler,
    );
}
}}
// Interrupts that may switch tasks: the frame they push is the one switch_to resumes.
switching_stub!(timer_interrupt_stub, timer_interrupt_handler);
switching_stub!(preempt_interrupt_stub, preempt_interrupt_handler);

#[unsafe(naked)]
pub unsafe extern "C" fn page_fault_stub() {
    core::arch::naked_asm!(
        "cld", // the interrupted code may have DF set (a backward memmove); Rust code needs it clear
        // CPU already pushed Error Code (8 bytes). CPU frame = 48 bytes.
        "push r15", "push r14", "push r13", "push r12", "push r11", "push r10", "push r9", "push r8",
        "push rdi", "push rsi", "push rbp", "push rdx", "push rcx", "push rbx", "push rax",

        // GPRs = 120 bytes. Error Code is at 120. RIP is at 128. CS is at 136.
        "mov rax, [rsp + 136]", 
        "test al, 3", 
        "jz 1f", 
        "swapgs", 
        "lfence", // no speculative GS use down either path (CVE-2019-1125)

        // A user fault opens every key for the kernel. A kernel fault keeps PKRU: the
        // SMAP audit returns to the faulting code, which may run under a program's PKRU.
        "cmp byte ptr [rip + {pku_enabled}], 0",
        "je 4f",
        "xor eax, eax",
        "xor ecx, ecx",
        "xor edx, edx",
        "wrpkru",
        "jmp 4f",
        "1:",
        "lfence",
        "4:",

        "sub rsp, 8", // CRITICAL: Re-align stack to 16 bytes before C call!
        "lea rdi, [rsp + 136]", // rdi points to InterruptStackFrame (RIP)
        "mov rsi, [rsp + 128]", // rsi contains the Error Code
        "call page_fault_handler",
        "add rsp, 8", // UNDO ALIGNMENT

        "mov rax, [rsp + 136]", 
        "test al, 3", 
        "jz 2f", 
        "swapgs", 
        "2:",

        "pop rax", "pop rbx", "pop rcx", "pop rdx", "pop rbp", "pop rsi", "pop rdi",
        "pop r8", "pop r9", "pop r10", "pop r11", "pop r12", "pop r13", "pop r14", "pop r15",
        "add rsp, 8", // DISCARD ERROR CODE
        "iretq",
        pku_enabled = sym crate::pku::PKU_ENABLED,
    );
}

/// A stub for a CPU fault: saves the registers in the same layout as the page-fault
/// stub (a dummy error code when the CPU pushes none) and calls `cpu_fault_handler`
/// with the vector.
macro_rules! cpu_fault_stub {
    ($name:ident, $vector:literal, $push_error:literal) => {
        #[unsafe(naked)]
        pub unsafe extern "C" fn $name() {
            core::arch::naked_asm!(
                "cld", // the interrupted code may have DF set (a backward memmove); Rust code needs it clear
                $push_error,
                "push r15", "push r14", "push r13", "push r12", "push r11", "push r10", "push r9", "push r8",
                "push rdi", "push rsi", "push rbp", "push rdx", "push rcx", "push rbx", "push rax",
                "mov rax, [rsp + 136]",
                "test al, 3",
                "jz 1f",
                "swapgs",
                "1:",
                "lfence", // no speculative GS use down the unswapped path (CVE-2019-1125)
                "cmp byte ptr [rip + {pku_enabled}], 0",
                "je 3f",
                "xor eax, eax",
                "xor ecx, ecx",
                "xor edx, edx",
                "wrpkru",
                "3:",
                "sub rsp, 8",
                "lea rdi, [rsp + 136]",
                "mov rsi, [rsp + 128]",
                concat!("mov edx, ", $vector),
                "call cpu_fault_handler",
                "add rsp, 8",
                "mov rax, [rsp + 136]",
                "test al, 3",
                "jz 2f",
                "swapgs",
                "2:",
                "pop rax", "pop rbx", "pop rcx", "pop rdx", "pop rbp", "pop rsi", "pop rdi",
                "pop r8", "pop r9", "pop r10", "pop r11", "pop r12", "pop r13", "pop r14", "pop r15",
                "add rsp, 8",
                "iretq",
                pku_enabled = sym crate::pku::PKU_ENABLED,
            );
        }
    };
}
cpu_fault_stub!(divide_error_stub, "0", "push 0");
cpu_fault_stub!(overflow_stub, "4", "push 0");
cpu_fault_stub!(bound_range_stub, "5", "push 0");
cpu_fault_stub!(invalid_opcode_stub, "6", "push 0");
cpu_fault_stub!(general_protection_fault_stub, "13", "nop");
cpu_fault_stub!(x87_floating_point_stub, "16", "push 0");
cpu_fault_stub!(alignment_check_stub, "17", "nop");
cpu_fault_stub!(simd_floating_point_stub, "19", "push 0");

#[no_mangle]
pub extern "C" fn cpu_fault_handler(stack_frame: &mut InterruptStackFrame, error_code: u64, vector: u64) {
    if traps::is_user_cpl(stack_frame.code_segment.0) {
        if unsafe { crate::gate::unwind(stack_frame, vector, error_code, 0) } { return; }
        unsafe { end_user_fault(stack_frame, vector, error_code) }
    }
    if vector == 13 {
        general_protection_fault_handler(stack_frame, error_code);
    }
    let cur_pd = crate::core_local::CoreLocal::get().current_pd();
    panic!("EXCEPTION: {} in kernel pd={} err={:#x} rip={:#x} rsp={:#x}",
        traps::fault_name(vector), cur_pd, error_code,
        stack_frame.instruction_pointer.as_u64(), stack_frame.stack_pointer.as_u64());
}

unsafe fn terminate_faulted_task(
    current: *mut crate::scheduler::Task,
    cur_pd: u32,
    vector: u64,
    rip: u64,
    addr: u64,
    error_code: u64,
    kind: &'static str,
    notify_workers: bool,
) {
    (*current).state.exit();
    crate::scheduler::purge_handoff_for_task(current);
    crate::ipc_v2::syscall::teardown_task(current, sex_pdx::endpoint::E_RESTARTED);
    if notify_workers { crate::program_workers::faulted(current); }
    crate::crash_log::fault(cur_pd, vector, rip, addr, error_code, kind);
}

unsafe fn commit_switch(
    old_ctx: *mut crate::scheduler::TaskContext,
    next: *const crate::scheduler::TaskContext,
) -> ! {
    crate::gdt::update_tss_rsp0(x86_64::VirtAddr::new(
        traps::tss_rsp0_from_kstack_top((*next).kstack_top),
    ));
    crate::scheduler::Scheduler::switch_to(old_ctx, next);
}

unsafe fn switch_away_from_faulted(
    sched: &crate::scheduler::Scheduler,
    old_ctx: *mut crate::scheduler::TaskContext,
) -> ! {
    let next = match sched.tick() {
        crate::scheduler::ScheduleDecision::Switch { next, .. } => next,
        crate::scheduler::ScheduleDecision::NoRunnable => {
            crate::scheduler::wait_for_local_resume_or_switch(sched)
        }
    };
    commit_switch(old_ctx, next);
}

/// A program's own fault (a bad instruction, a divide by zero, a privileged
/// instruction) ends only the faulting task, and a program worker's fault ends its
/// whole run, as a page fault outside the pager's reach does. The machine keeps going.
unsafe fn end_user_fault(stack_frame: &mut InterruptStackFrame, vector: u64, error_code: u64) -> ! {
    let core_id = crate::core_local::CoreLocal::get().core_id;
    let sched = &crate::scheduler::SCHEDULERS[core_id as usize];
    let current = sched.current_task.load(Ordering::Acquire);
    let cur_pd = crate::core_local::CoreLocal::get().current_pd();
    let kind = traps::fault_name(vector);
    if current.is_null() { panic!("USER_FAULT_WITHOUT_TASK {}", kind); }
    let ctx = &mut (*current).context as *mut crate::scheduler::TaskContext;
    save_user_frame(&mut *ctx, stack_frame);
    let rip = stack_frame.instruction_pointer.as_u64();
    serial_println!("fault.kill [cpu.fault.terminal] pd={} kind={} rip={:#x} error={:#x}", cur_pd, kind, rip, error_code);
    terminate_faulted_task(current, cur_pd, vector, rip, 0, error_code, kind, true);
    switch_away_from_faulted(sched, ctx);
}

// ── Rust Handlers ───────────────────────────────────────────────────────────

#[no_mangle]
pub extern "C" fn timer_interrupt_handler(stack_frame: &mut InterruptStackFrame) {
    // Runtime reachability proof v1: unconditional unbudgeted marker.
    // Fires on every timer interrupt to prove LAPIC → IDT → handler path.
    if let Some(n) = TIMER_LOGS.on_fire() {
        serial_println!("timer.fire.count={}", n);
    }
    if TIMER_LOGS.consume_tick_log() {
        serial_println!("timer.tick.enter");
    }
    // One clock for the whole machine, kept by core 0.
    let timekeeper = crate::core_local::CoreLocal::get().core_id == 0;
    if timekeeper { TICKS.fetch_add(1, Ordering::Relaxed); }
    // Boot-phase guard: skip scheduler tick until SchedulerRunning.
    // Early LAPIC timer interrupts fire before userland PDs are spawned.
    // Accumulate TICKS harmlessly; defer sched.tick() until the boot
    // controller advances past SchedulerArmed.
    unsafe {
        if (crate::ipc::BOOT_CONTROLLER.phase() as u8)
            < (crate::ipc::BootPhase::SchedulerRunning as u8)
        {
            if TIMER_LOGS.consume_defer_log() {
                serial_println!(
                    "[timer.tick.defer] reason=scheduler_not_running phase={}",
                    crate::ipc::BOOT_CONTROLLER.phase() as u8
                );
            }
            send_eoi();
            return;
        }
    }
    let core_id = crate::core_local::CoreLocal::get().core_id;
    let ticks = TICKS.load(Ordering::Relaxed);
    if timekeeper {
        crate::scheduler::poll_paging_exit_notifications();
        crate::scheduler::poll_self_wait_deadlines(ticks);
        crate::program_workers::poll(ticks);
        crate::console::tick();
        if traps::TimerLogBudgets::latency_report_due(ticks) { crate::scheduler::report_latency(); }
    }
    if core_id == crate::smp::guest_core() { crate::program_records::poll(ticks); }
    reschedule(stack_frame);
}

/// An interactive task was woken for this core (see `scheduler::class_of`). If a
/// normal task is running user code here, it gives way now instead of at its tick.
#[no_mangle]
pub extern "C" fn preempt_interrupt_handler(stack_frame: &mut InterruptStackFrame) {
    unsafe {
        if (crate::ipc::BOOT_CONTROLLER.phase() as u8) < (crate::ipc::BootPhase::SchedulerRunning as u8) { send_eoi(); return; }
    }
    if !crate::scheduler::SCHEDULERS[crate::core_local::CoreLocal::get().core_id as usize].should_preempt() { unsafe { send_eoi(); } return; }
    crate::scheduler::PREEMPTIONS.fetch_add(1, Ordering::Relaxed);
    reschedule(stack_frame);
}

/// Saves the interrupted user task and runs the scheduler's choice.
fn reschedule(stack_frame: &mut InterruptStackFrame) {
    let core_id = crate::core_local::CoreLocal::get().core_id;
    let sched = &crate::scheduler::SCHEDULERS[core_id as usize];

    // Timer fired in kernel mode (CS.RPL=0) means a task is mid-syscall on the shared
    // CoreLocal kernel stack. Saving context there is unsafe: other tasks' syscalls reuse
    // the same stack and will corrupt the saved frame before this task is rescheduled.
    // Skip the context switch; the task finishes its syscall and yields cooperatively.
    if traps::is_kernel_cpl(stack_frame.code_segment.0) {
        crate::scheduler::proof_kernel_timer_wake();
        unsafe { send_eoi(); }
        return;
    }

    crate::scheduler::observe_user_entry();

    let (old_ctx_ptr, next_ctx_ptr) = match sched.tick_sliced() {
        crate::scheduler::ScheduleDecision::NoRunnable => {
            // A task told to end from another core (a program's worker when its run
            // ends) must not keep running user code just because nothing else is
            // ready: save its frame and leave it, as the page-fault path does.
            let current = sched.current_task.load(Ordering::Acquire);
            if current.is_null() || !unsafe { (*current).state.snapshot().exited } {
                unsafe { send_eoi(); }
                return;
            }
            unsafe {
                let ctx = &mut (*current).context;
                save_user_frame(ctx, stack_frame);
                send_eoi();
                let next = crate::scheduler::wait_for_local_resume_or_switch(sched);
                commit_switch(ctx as *mut _, next);
            }
        }
        crate::scheduler::ScheduleDecision::Switch { old, next } => (old, next),
    };

    unsafe {
        // Save old context from interrupt stub's GPR push level on the stack.
        // stack_frame points to RIP.  Stub pushed [rax..r15][dummy=0] above RIP.
        // Layout from RIP downward: [dummy][r15][r14]..[rbx][rax]
        if !old_ctx_ptr.is_null() {
            save_user_frame(&mut *old_ctx_ptr, stack_frame);
            crate::gate::keep_live_pkru(&mut *old_ctx_ptr, stack_frame);
        }

        let kstack_top = (*next_ctx_ptr).kstack_top;
        if TIMER_LOGS.tick_log_remaining() {
            serial_println!("scheduler.restore_context pd_id={} kstack_top={:#x} rip={:#x}",
                (*next_ctx_ptr).pd_id, kstack_top, (*next_ctx_ptr).rip);
        }

        // RSP0 must be empty kernel-stack top, not saved-context base.
        // kstack_top is where the context (GPRs+IRET) is saved. 
        // kstack_top + 168 (15 regs + dummy + 5 iret qwords) = kstack_alloc_top.
        send_eoi();
        commit_switch(old_ctx_ptr, next_ctx_ptr);
    }
}


/// Saves a user frame the timer stub pushed into `old_ctx`: the IRET frame, the
/// registers above it, and the domain's PKRU.
unsafe fn save_user_frame(old_ctx: &mut crate::scheduler::TaskContext, stack_frame: &InterruptStackFrame) {
    let base = stack_frame as *const _ as *const u64;
    let gprs = traps::SavedGprs::from_stub_stack_words(&*(base.offset(-16) as *const [u64; 15]));
    old_ctx.rip = stack_frame.instruction_pointer.as_u64();
    old_ctx.cs = stack_frame.code_segment.0 as u64;
    old_ctx.rflags = stack_frame.cpu_flags.bits();
    old_ctx.rsp = stack_frame.stack_pointer.as_u64();
    old_ctx.ss = stack_frame.stack_segment.0 as u64;
    old_ctx.rax = gprs.rax; old_ctx.rbx = gprs.rbx; old_ctx.rcx = gprs.rcx; old_ctx.rdx = gprs.rdx;
    old_ctx.rbp = gprs.rbp; old_ctx.rsi = gprs.rsi; old_ctx.rdi = gprs.rdi;
    old_ctx.r8  = gprs.r8;  old_ctx.r9  = gprs.r9;  old_ctx.r10 = gprs.r10; old_ctx.r11 = gprs.r11;
    old_ctx.r12 = gprs.r12; old_ctx.r13 = gprs.r13; old_ctx.r14 = gprs.r14; old_ctx.r15 = gprs.r15;
    // kstack_top = top of stub's GPR push (where rax sits).
    // Both forged (Task::new) and saved stacks have 16 qwords
    // above IRET frame (15 GPRs + 1 dummy).  switch_to loads
    // this and does add rsp, 128 before iretq.
    old_ctx.kstack_top = traps::kstack_top_from_iret_base(base as u64);
    // Read PKRU from the PD's stored mask (rdpkru would return 0
    // in God Mode inside this handler).
    // pp-2026-05-25: guard null pd_ptr to prevent cascading #PF on broken tasks
    let pd_mask = (!old_ctx.pd_ptr.is_null())
        .then(|| (*old_ctx.pd_ptr).current_pkru_mask.load(Ordering::Relaxed));
    old_ctx.pkru = traps::resolve_pkru(pd_mask);
}

/// Kernel-mode halt loop. Redirect faulted user tasks here so IRETQ
/// never returns to the faulting RIP (which causes immediate re-fault).
#[no_mangle]
pub extern "C" fn faulted_task_halt() -> ! {
    loop {
        x86_64::instructions::hlt();
    }
}

#[no_mangle]
pub extern "C" fn page_fault_handler(stack_frame: &mut InterruptStackFrame, error_code: u64) {
    use x86_64::registers::control::Cr2;
    let fault_addr = Cr2::read_raw();
    let fault_rip = stack_frame.instruction_pointer.as_u64();
    let fault_rsp = stack_frame.stack_pointer.as_u64();
    let fault_cs = stack_frame.code_segment.0 as u64;

    let cur_pd = crate::core_local::CoreLocal::get().current_pd();

    // Kernel faults never enter the user pager transaction. User protection,
    // PKU, reserved-bit, instruction-fetch and unknown faults fail closed too.
    if !traps::is_user_cpl(stack_frame.code_segment.0) {
        if unsafe { crate::smap::audit(stack_frame as *mut _ as *mut u64, fault_addr, error_code) } { return; }
        unsafe { crate::pku::wrpkru(0); }
        let halt = traps::KernelPageFaultHalt { fault_addr, fault_rip, fault_rsp, error_code, cur_pd };
        serial_println!("{}", halt);
        // The words around RSP name the caller of a jump to a bad address (a return
        // address just below RSP after `ret`), read only where the stack is mapped.
        let (low, high) = traps::PageFaultError::kernel_stack_dump_bounds(fault_rsp);
        if [low, high].iter().all(|&a| crate::boot_memory::existing_leaf_address(a).is_some_and(|l| unsafe { core::ptr::read_volatile(l as *const u64) } & 1 != 0)) {
            for r in (0..32u64).step_by(8) {
                let addr = low + r * 8;
                let words = core::array::from_fn(|j| unsafe { core::ptr::read_volatile((addr + (j as u64) * 8) as *const u64) });
                serial_println!("{}", traps::KernelStackRow { addr, words });
            }
        }
        let core = crate::core_local::CoreLocal::get().core_id as usize;
        let (task, custody, cur, out) = crate::scheduler::fault_report(core);
        serial_println!("KERNEL PAGE FAULT TASK: core={} task={} at={:p} custody={:?} pending_outgoing={:p}", core, task, cur, custody, out);
        crate::scheduler::print_switches(core);
        crate::console::stop(format_args!("{}", halt.stop_banner()));
    }
    // A service's stack grows on touch: a not-present user read or write in its stack
    // reserve gets a zeroed page and runs again (`service_stack`).
    if traps::PageFaultError::is_user_not_present_data_access(error_code) {
        match crate::service_stack::commit(crate::core_local::CoreLocal::get().current_pd_ref(), fault_addr) {
            Some(true) => return,
            Some(false) => { serial_println!("[service.stack.overflow] pd={} addr={:#x} rip={:#x}", cur_pd, fault_addr, fault_rip); }
            None => {}
        }
        // A program's pixel page, or Display's view of one, is made on first touch.
        if crate::pixel_pages::commit(cur_pd as u32, fault_addr) == Some(true) { return; }
    }
    // A fault inside a gate call is the callee's: the caller gets PEER_DIED.
    if unsafe { crate::gate::unwind(stack_frame, 14, error_code, fault_addr) } { return; }
    let recoverable = crate::scheduler::fault_transaction::eligible_user_fault(
        fault_addr, error_code, fault_cs);
    // A page Denim holds faults once on its way back: those are logged sparsely.
    if !crate::denim::holds(cur_pd as u32, fault_addr) || crate::denim::logged(0) {
        serial_println!("[paging.fault.trap] pd={} addr={:#x} rip={:#x} error={:#x} eligible={}",
            cur_pd, fault_addr, fault_rip, error_code, recoverable as u8);
    }

    let core_id = crate::core_local::CoreLocal::get().core_id;
    let sched = &crate::scheduler::SCHEDULERS[core_id as usize];
    let current_ptr = sched.current_task.load(Ordering::Acquire);
    unsafe {
        if current_ptr.is_null() { panic!("USER_PAGE_FAULT_WITHOUT_TASK"); }
        let current_ctx_ptr = &mut (*current_ptr).context as *mut crate::scheduler::TaskContext;
        save_user_frame(&mut *current_ctx_ptr, stack_frame);
        // This complete frame belongs exclusively to the current owner.
        // Publish nothing until every saved GPR and IRET field is final.
        let kill = if !recoverable {
            Some(traps::PageFaultKill::Ineligible { pd: cur_pd, error_code })
        } else if (*current_ptr).state.park_fault(core_id) != crate::scheduler::task_ownership::ParkResult::Blocked {
            Some(traps::PageFaultKill::OwnerNotParkable { pd: cur_pd })
        } else if let Err(status) = crate::ipc::pagefault::forward_page_fault(fault_addr, error_code, cur_pd as u64) {
            Some(traps::PageFaultKill::DispatchFailed { pd: cur_pd, status })
        } else {
            None
        };
        if let Some(kill) = kill {
            serial_println!("{}", kill);
            terminate_faulted_task(current_ptr, cur_pd, 14, fault_rip, fault_addr, error_code, "page fault", kill.notify_workers());
        }
        send_eoi();
        switch_away_from_faulted(sched, current_ctx_ptr);
    }
}

#[no_mangle]
pub extern "C" fn general_protection_fault_handler(
    stack_frame: &mut InterruptStackFrame,
    error_code: u64,
) {
    if traps::is_user_cpl(stack_frame.code_segment.0) {
        if unsafe { crate::gate::unwind(stack_frame, 13, error_code, 0) } { return; }
        unsafe { end_user_fault(stack_frame, 13, error_code) }
    }
    #[repr(C, packed)]
    struct Gdtr64 { limit: u16, base: u64 }
    let mut gdtr = Gdtr64 { limit: 0, base: 0 };
    let mut tr_sel: u16 = 0;
    unsafe {
        core::arch::asm!("sgdt [{}]", in(reg) &mut gdtr, options(nostack, preserves_flags));
        core::arch::asm!("str {0:x}", out(reg) tr_sel, options(nostack, preserves_flags));
    }
    let gdtr_base = unsafe { core::ptr::addr_of!(gdtr.base).read_unaligned() };
    let gdtr_limit = unsafe { core::ptr::addr_of!(gdtr.limit).read_unaligned() };
    let iret = crate::core_local::CoreLocal::try_get().map(|c| c.last_iret).unwrap_or([0; 6]);
    let diag = traps::IretDiagnostic::from_iret_frame(iret[0], iret[2], iret[5]);
    let gdt_base = gdtr_base as *const u64;
    let report = traps::GpfDiagnosticReport {
        iret,
        diag,
        gdtr_base,
        gdtr_limit,
        tr_sel,
        cs_raw: unsafe { *gdt_base.offset(diag.cs_gdt_index) },
        ss_raw: unsafe { *gdt_base.offset(diag.ss_gdt_index) },
        cur_pd: crate::core_local::CoreLocal::get().current_pd(),
        error_code,
        fault_rip: stack_frame.instruction_pointer.as_u64(),
        fault_rsp: stack_frame.stack_pointer.as_u64(),
    };
    serial_println!("{}", report);
    panic!(
        "EXCEPTION: GP FAULT\nError: {:#x}\nRSP (Stack Pointer): {:#x}\nRIP (Instruction Pointer): {:#x}",
        error_code, report.fault_rsp, report.fault_rip
    );
}


/// Only ends a halt: the idle loop looks at its queue when this returns, and a
/// running task reaches its queue at the next tick.
extern "x86-interrupt" fn wake_handler(_frame: InterruptStackFrame) {
    unsafe { send_eoi(); }
}

extern "x86-interrupt" fn tlb_shootdown_handler(_frame: InterruptStackFrame) {
    crate::smp::tlb::service();
    unsafe { send_eoi(); }
}

pub unsafe fn send_eoi() {
    let lapic_vaddr = crate::apic::LAPIC_ADDR.load(Ordering::Acquire);
    if lapic_vaddr != 0 {
        (lapic_vaddr as *mut u32).offset(0x0B0 / 4).write_volatile(0);
    } else {
        core::arch::asm!("mov al, 0x20", "out 0x20, al", "out 0xa0, al");
    }
}

/// Another core is stopping the machine: this one halts for good, so nothing draws over
/// the stop screen. Any other NMI is left alone.
extern "x86-interrupt" fn nmi_handler(_frame: InterruptStackFrame) {
    if crate::console::stopping() {
        loop { x86_64::instructions::interrupts::disable(); x86_64::instructions::hlt(); }
    }
}

extern "x86-interrupt" fn breakpoint_handler(stack_frame: InterruptStackFrame) {
    serial_println!("EXCEPTION: BREAKPOINT\n{:#?}", stack_frame);
}

extern "x86-interrupt" fn double_fault_handler(stack_frame: InterruptStackFrame, _error_code: u64) -> ! {
    serial_println!("EXCEPTION: DOUBLE FAULT\n{:#?}", stack_frame);
    panic!("DOUBLE FAULT");
}

extern "x86-interrupt" fn keyboard_interrupt_handler(_stack_frame: InterruptStackFrame) {
    if let Some(irq_n) = PS2_LOGS.on_irq1() {
        serial_println!("[ps2.irq1.entry] n={}", irq_n);
    }

    let scancode = match crate::keyboard::read_scancode() {
        Some(sc) => sc,
        None => {
            // Keyboard not initialized (i8042 absent on this machine).
            // Drop the spurious interrupt, but MUST drain port 0x60 AND EOI:
            // an unread byte keeps the i8042 output line asserted (no future
            // IRQ1 edges), and a missing EOI leaves vector 0x21 in-service.
            // Either alone kills all future IRQ1 delivery (root cause of
            // "QEMU sendkey no PS/2 IRQ1 delivery", 2026-07-02).
            // With the keyboard up, None means the byte is already gone (the stuck-byte
            // poller took it); reading the empty port then could swallow the next key.
            if !crate::keyboard::is_keyboard_ready() { let _ = crate::keyboard::read_scancode_raw(); }
            unsafe { send_eoi(); }
            return;
        }
    };
    let show_payload = cfg!(sexos_input_payload_proof);
    if let Some(read_n) = PS2_LOGS.on_port60() {
        serial_println!("{}", traps::Ps2LogLine::Port60 { n: read_n, scancode, show_payload });
    }

    // Push into lock-free global queue; discard if full (to prevent blocking Ring-0)
    if INPUT_RING.enqueue(scancode).is_ok() {
        wake_input_listener();
        if let Some(enq_n) = PS2_LOGS.on_enqueue() {
            serial_println!("{}", traps::Ps2LogLine::Enqueue { n: enq_n, scancode, show_payload });
        }
    } else if PS2_LOGS.on_drop().is_some() {
        serial_println!("{}", traps::Ps2LogLine::Drop { scancode, show_payload });
    }

    if let Some(eoi_n) = PS2_LOGS.on_eoi() {
        serial_println!("[ps2.eoi] n={}", eoi_n);
    }
    unsafe { send_eoi(); }
}
/// The domain that takes scancodes from the input ring, so a key wakes it at once
/// instead of waiting for its next poll.
pub static INPUT_LISTENER: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
fn wake_input_listener() {
    let pd = INPUT_LISTENER.load(Ordering::Relaxed);
    if pd == 0 { return; }
    if let Some(d) = crate::ipc::DOMAIN_REGISTRY.get(pd) { crate::scheduler::unpark_thread(d.main_task.load(Ordering::Acquire)); }
}
/// ACPI SCI: the power button. Status is cleared before EOI (the line is level triggered).
extern "x86-interrupt" fn sci_handler(_stack_frame: InterruptStackFrame) {
    crate::hal::acpi::sci();
    unsafe { send_eoi(); }
}
extern "x86-interrupt" fn generic_irq_handler(_stack_frame: InterruptStackFrame) { route_interrupt(0x22); }
extern "x86-interrupt" fn revoke_key_handler(_stack_frame: InterruptStackFrame) {
    crate::hal::tlb_flush_local();
    unsafe { send_eoi(); }
}

fn route_interrupt(vector: u8) {
    let Some(pd_id) = IRQ_ROUTES.owner(vector) else { unsafe { send_eoi(); } return; };
    if let Some(target_pd) = crate::ipc::DOMAIN_REGISTRY.get(pd_id) {
        // Kind 0xFF from domain 1, as listeners have always seen a routed vector.
        let _ = target_pd.inbox.post(traps::ROUTED_IRQ_MSG, 0, || true);
        crate::scheduler::unpark_thread(target_pd.main_task.load(Ordering::Acquire));
    }
    unsafe { send_eoi(); }
}
