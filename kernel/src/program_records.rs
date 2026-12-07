// SPDX-License-Identifier: GPL-3.0-only
//! Program records: many small programs that hold no routes, made once at BOOT from
//! one template. BOOT creates each domain and task, so no authority appears later;
//! a load only supplies memory from a pool and a fresh task identity.
//!
//! All records share one hardware key, and only the record about to run has its
//! pages present. A sleeping record costs no key, and a key change costs one write
//! per page of the two records involved. Only one core runs records, so their page
//! changes stay local to it, and `LOCK` covers what Shell does from another core.
use crate::capability::ProtectionDomain;
use crate::scheduler::Task;
use alloc::boxed::Box;
use core::sync::atomic::Ordering;
use sex_kernel_rules::program_lifecycle::records as r;
use sex_pdx::organs::RECORD_KEY;
use sex_pdx::program_store as store;

pub const BASE: u32 = r::BASE;
pub const CAPACITY: usize = r::CAPACITY;

struct Record { pd: *const ProtectionDomain, task: *mut Task, leaves: *mut u64 }

static mut RECORDS: *mut Record = core::ptr::null_mut();
static mut STATE: r::RecordTable = r::RecordTable::new();
static LOCK: r::RecordLock = r::RecordLock::new();
/// Interrupts must be off. Shell on core 0 and the guest core meet here. The holder may
/// be waiting for this core to answer a shootdown (`start` copies the program file).
fn lock() -> r::LockGuard<'static> { LOCK.lock(crate::smp::tlb::service) }
fn state_ref() -> &'static r::RecordTable { unsafe { &*core::ptr::addr_of!(STATE) } }
fn state_mut() -> &'static mut r::RecordTable { unsafe { &mut *core::ptr::addr_of_mut!(STATE) } }
fn record(index: usize) -> &'static mut Record { unsafe { &mut *RECORDS.add(index) } }
fn leaf(rec: &Record, page: usize) -> *mut u64 { unsafe { rec.leaves.add(page) } }

pub fn count() -> u32 { state_ref().count() }
pub fn is_record(pd: u64) -> bool { state_ref().is_record_id(pd) }

/// BOOT only: every domain, task and page table a record will ever use.
pub fn init(shell: u32) {
    assert_eq!(crate::ipc::BOOT_PHASE.load(Ordering::Acquire), crate::ipc::BootPhase::RegistryBuild as u8, "RECORDS_AFTER_BOOT");
    let free = crate::memory::allocator::debug_global_free_frames() * r::PAGE;
    let (count, pool_bytes, physical, blocks) = state_mut().init(free, crate::boot_memory::try_backing);
    let table = crate::capability::CapabilityTable::new_boxed();
    let inbox = Box::leak(Box::new(crate::ipc_v2::inbox::Inbox::new()));
    let mut records = alloc::vec::Vec::with_capacity(count);
    for index in 0..count {
        let id = BASE + index as u32;
        let pd = Box::into_raw(Box::new(ProtectionDomain::record(id, RECORD_KEY, table, inbox)));
        let task = Box::into_raw(Box::new(Task::with_kernel_stack(id, 0, 0, unsafe { &*pd }, true, r::KSTACK_BYTES)));
        unsafe { (*pd).main_task.store(task, Ordering::Release); }
        crate::ipc::DOMAIN_REGISTRY.insert(id, pd);
        let leaves = crate::boot_memory::reserve_table(r::virtual_page(index, 0), RECORD_KEY, physical);
        records.push(Record { pd, task, leaves });
    }
    unsafe { RECORDS = records.leak().as_mut_ptr(); }
    crate::ipc::DOMAIN_REGISTRY.get(shell).expect("RECORDS_NO_SHELL")
        .grant_capability(store::RECORD_SLOT_SHELL, crate::capability::CapabilityData::RecordPool);
    crate::serial_println!(
        "[boot.records] capacity={} pool_bytes={} blocks={} free_bytes={} kstack={} key={}",
        count, pool_bytes, blocks, free, r::KSTACK_BYTES, RECORD_KEY
    );
}

fn set_present(index: usize, image_pages: u32, present: bool) {
    let rec = record(index);
    r::for_each_page(image_pages, |page| unsafe {
        let entry = leaf(rec, page);
        if let Some(updated) = r::toggle_present_pte(core::ptr::read_volatile(entry), present) {
            core::ptr::write_volatile(entry, updated);
            // Under the current view now, and under this core's others when next entered.
            crate::views::invalidate(r::virtual_page(index, page));
        }
    });
}

/// Called before any task runs. Only the record about to run has pages present.
pub fn before_dispatch(pd: u64) {
    if !is_record(pd) { return; }
    let _held = lock();
    state_mut().dispatch(r::record_index(pd), || unsafe { core::arch::x86_64::_rdtsc() }, set_present);
}

/// Copy into a record's frames by its page table, as pages need not be contiguous.
fn free_pages(tbl: &mut r::RecordTable, index: usize) {
    let rec = record(index);
    tbl.free_pages(index, |page| unsafe {
        let entry = leaf(rec, page);
        let value = core::ptr::read_volatile(entry);
        if value != 0 { core::ptr::write_volatile(entry, 0); }
        value
    });
}

/// Lays out one record, or leaves it and the pool as they were.
fn start_one(tbl: &mut r::RecordTable, index: usize, elf: &[u8], image: &crate::program_image::Image) -> Result<(), u64> {
    let rec = record(index);
    let segs = image.segments[..image.count].iter().map(|s| r::SegmentSpan {
        window: s.window, memory: s.memory, writable: s.writable, executable: s.executable,
    });
    let last = tbl.allocate_pages(index, segs, RECORD_KEY, |page, frame, pte| {
        crate::boot_memory::zero_frame(frame);
        unsafe { core::ptr::write_volatile(leaf(rec, page), pte); }
    })?;
    let base = r::virtual_page(index, 0);
    let frame = |page: u64| unsafe { core::ptr::read_volatile(leaf(rec, page as usize)) } & r::PTE_FRAME;
    crate::program_image::fill(elf, image, base, |page, inside, bytes| {
        crate::boot_memory::write_frames(frame(page) + inside as u64, bytes);
        true
    }).map_err(|_| 3u64)?;
    // Records keep the programs' rule: no WRPKRU/XRSTOR/XRSTORS in code, on the relocated
    // bytes, scanned across each run of adjacent code pages (sex_pdx::program_code).
    let hhdm = crate::HHDM_REQUEST.response().ok_or(3u64)?.offset;
    let code = |page: u64| image.executable(page).then(|| unsafe {
        core::slice::from_raw_parts((frame(page) + hhdm) as *const u8, r::PAGE as usize)
    });
    if let Some((page, _)) = sex_pdx::program_code::scan_pages(last as u64, code) {
        crate::serial_println!("[record.rejected] index={} reason=key_instruction page={}", index, page);
        return Err(3);
    }
    let id = tbl.mark_started(index);
    unsafe { (*rec.task).rearm(id, base + image.entry, r::stack_top(index), &*rec.pd); }
    assert!(crate::scheduler::SCHEDULERS[0].activate_task(rec.task), "RECORD_ACTIVATE");
    Ok(())
}

fn start(len: u64, count: u64) -> [u64; 3] {
    let Some(copy) = crate::boot_memory::program_image(len as usize) else { return [1, 0, 0] };
    let elf: &[u8] = &copy;
    let image = match crate::program_image::parse(elf, r::WINDOW_PAGES as u64 * r::PAGE) {
        Ok(image) => image,
        Err(reason) => {
            crate::serial_println!("[records.rejected] bytes={} reason={:?}", len, reason);
            return [1, 0, 0];
        }
    };
    state_mut().start_batch(count, |tbl, c| start_one(tbl, c, elf, &image), free_pages)
}

/// End every live record. A record that ignores the request loses its pages and
/// faults the next time it runs, so no program can refuse.
fn stop(force: bool) -> [u64; 3] {
    state_mut().stop_all(force, |index| unsafe { crate::scheduler::wake_record(record(index).task); })
}

fn census() -> [u64; 3] {
    let c = state_ref().census();
    crate::serial_println!(
        "[records.census] live={} started={} ended={} capacity={} pool_free={} pool_total={} switches={} switch_cycles={} kstack_peak={} tlb_shootdowns={}",
        c.live, c.started, c.ended, c.capacity, c.pool_free, c.pool_total,
        c.switches, c.switch_cycles, c.kstack_peak, crate::smp::tlb::sent()
    );
    [0, c.live as u64, c.pool_free as u64]
}

pub fn call(pd: &ProtectionDomain, op: u64, a: u64, b: u64) -> [u64; 3] {
    if op == store::RECORD_STOP_REQUESTED {
        return [0, state_ref().is_stop_requested_for(pd.id as u64) as u64, 0];
    }
    if !matches!(pd.find_capability(store::RECORD_SLOT_SHELL as u32).map(|c| c.data), Some(crate::capability::CapabilityData::RecordPool)) {
        return [1, 0, 0];
    }
    x86_64::instructions::interrupts::without_interrupts(|| {
        let _held = lock();
        match op {
            store::RECORD_START => start(a, b),
            store::RECORD_STOP => stop(a != 0),
            store::RECORD_CENSUS => census(),
            _ => [1, 0, 0],
        }
    })
}

/// A record's own sleep deadline: wake it by bucket, never by scanning every record.
pub fn armed(pd: u64, at: u64) { state_ref().arm_sleep(pd, at); }

/// Timer path. Costs nothing while no record lives.
pub fn poll(now: u64) {
    if state_ref().live() == 0 {
        state_ref().wheel.sync_idle(now);
        return;
    }
    let Some(_held) = LOCK.try_lock() else { return };
    // A running record that was ended loses its pages now: it faults on return.
    state_mut().poll_tick(
        now,
        set_present,
        |index, now| unsafe { crate::scheduler::wake_record_if_due(record(index).task, now); },
        |cursor| {
            let s = unsafe { (*record(cursor).task).state.snapshot() };
            s.exited && s.phase == crate::scheduler::task_ownership::Phase::Dead && s.owner_core.is_none()
        },
        |tbl, cursor, _| {
            set_present(cursor, tbl.slots[cursor].image_pages, false);
            let rec = record(cursor);
            let low = unsafe { (*rec.task).kstack_top } - r::KSTACK_BYTES as u64;
            tbl.note_kstack(unsafe { core::slice::from_raw_parts(low as *const u8, r::KSTACK_BYTES) });
            free_pages(tbl, cursor);
            unsafe { (*rec.pd).inbox.clear(); }
        },
    );
}
