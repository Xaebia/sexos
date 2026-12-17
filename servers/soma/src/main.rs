// SPDX-License-Identifier: GPL-3.0-only
//! Native SexOS Ring-3 SOMA Daemon Entrypoint (`servers/soma`).
//!
//! Pure `#![no_std]` daemon binary entrypoint wiring `soma::SomaDaemon`
//! (`#![forbid(unsafe_code)]` library) to `SXP9` IPC dispatch, `X9MS` v1
//! cluster sync, and the `sexacpi` thermal-aware nightly Fnords/EGM loop.

#![cfg_attr(target_os = "none", no_std)]
#![cfg_attr(target_os = "none", no_main)]
#![deny(unsafe_code)]

#[cfg(target_os = "none")]
extern crate alloc;

#[cfg(target_os = "none")]
mod bare_metal {
    use alloc::string::String;
    use alloc::vec;
    use core::alloc::{GlobalAlloc, Layout};
    use core::cell::UnsafeCell;
    use core::sync::atomic::{AtomicUsize, Ordering};
    use soma::{
        AcpiPowerProfile, AcpiThermalTelemetry, BaseModelSlot, ClusterNode, CompartmentPolicy,
        HostProfile, NightlyThermalPolicy, SomaDaemon, SomaDaemonConfig,
    };

    const HEAP_BYTES: usize = 256 * 1024;

    #[repr(align(4096))]
    struct StaticHeap(UnsafeCell<[u8; HEAP_BYTES]>);

    #[allow(unsafe_code)]
    unsafe impl Sync for StaticHeap {}

    static STATIC_HEAP: StaticHeap = StaticHeap(UnsafeCell::new([0u8; HEAP_BYTES]));
    static HEAP_OFFSET: AtomicUsize = AtomicUsize::new(0);

    struct FreeListNode {
        size: usize,
        next: *mut FreeListNode,
    }

    struct FreeListAllocator;

    static FREE_HEAD: AtomicUsize = AtomicUsize::new(0);

    #[allow(unsafe_code)]
    unsafe impl GlobalAlloc for FreeListAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let align = layout.align().max(core::mem::align_of::<FreeListNode>()).max(1);
            let size = layout.size().max(core::mem::size_of::<FreeListNode>());
            let mut prev_ptr: *mut *mut FreeListNode = core::ptr::null_mut();
            let mut cur = FREE_HEAD.load(Ordering::Acquire) as *mut FreeListNode;
            while !cur.is_null() {
                let addr = cur as usize;
                let aligned = (addr + (align - 1)) & !(align - 1);
                if aligned == addr && (*cur).size >= size {
                    let next = (*cur).next as usize;
                    if prev_ptr.is_null() {
                        FREE_HEAD.store(next, Ordering::Release);
                    } else {
                        *prev_ptr = next as *mut FreeListNode;
                    }
                    return cur as *mut u8;
                }
                prev_ptr = &mut (*cur).next;
                cur = (*cur).next;
            }
            let mut cur_off = HEAP_OFFSET.load(Ordering::Relaxed);
            loop {
                let aligned = (cur_off + (align - 1)) & !(align - 1);
                let next = match aligned.checked_add(size) {
                    Some(n) if n <= HEAP_BYTES => n,
                    _ => return core::ptr::null_mut(),
                };
                if HEAP_OFFSET
                    .compare_exchange_weak(cur_off, next, Ordering::SeqCst, Ordering::Relaxed)
                    .is_ok()
                {
                    let base = STATIC_HEAP.0.get() as *mut u8;
                    return base.add(aligned);
                }
                cur_off = HEAP_OFFSET.load(Ordering::Relaxed);
            }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            if ptr.is_null() {
                return;
            }
            let size = layout.size().max(core::mem::size_of::<FreeListNode>());
            let node = ptr as *mut FreeListNode;
            let mut head = FREE_HEAD.load(Ordering::Acquire);
            loop {
                (*node).size = size;
                (*node).next = head as *mut FreeListNode;
                match FREE_HEAD.compare_exchange_weak(
                    head,
                    node as usize,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break,
                    Err(actual) => head = actual,
                }
            }
        }
    }

    #[global_allocator]
    static ALLOCATOR: FreeListAllocator = FreeListAllocator;

    #[panic_handler]
    fn panic(_info: &core::panic::PanicInfo<'_>) -> ! {
        loop {
            core::hint::spin_loop();
        }
    }

    /// Single bounded daemon event-loop step used by the Ring-3 SOMA service.
    pub fn daemon_step(
        daemon: &mut SomaDaemon,
        incoming_sxp9: Option<&[u8]>,
        telemetry: &AcpiThermalTelemetry,
    ) -> Option<alloc::vec::Vec<u8>> {
        let reply = incoming_sxp9.map(|frame| daemon.handle_sxp9_frame(frame));
        let _ = daemon.tick_nightly(telemetry);
        reply
    }

    /// Bare-metal SexOS Ring-3 entrypoint (`x86_64-unknown-none`).
    #[allow(unsafe_code)]
    #[no_mangle]
    pub extern "C" fn _start() -> ! {
        let cfg = SomaDaemonConfig {
            local_node: ClusterNode::AmdTufA14,
            session_id: 1,
            cluster_secret: vec![0xA5; 32],
            cap_id: 0x0001_0001,
            compartment_policy: CompartmentPolicy::default(),
            nightly_policy: NightlyThermalPolicy::default(),
        };
        if let Ok(base) = BaseModelSlot::seal_ro(
            String::from("soma-brain-32b-q4k"),
            String::from("Q4_K"),
            32,
            0x2000_0000,
            1,
            HostProfile::AmdTufA14Unified32G,
            vec![0u8; 4096],
        ) {
            if let Ok(mut daemon) = SomaDaemon::boot(cfg, base, 0) {
                let idle_telemetry = AcpiThermalTelemetry {
                    on_ac: true,
                    battery_percent: Some(100),
                    user_active: false,
                    idle_ms: 600_000,
                    hottest_temp_mc: 55_000,
                    thermal_critical: false,
                    sleeping: false,
                    power_profile: AcpiPowerProfile::Balanced,
                    thermal_budget_mw: 28_000,
                    current_package_mw: 12_000,
                };
                loop {
                    let _ = daemon_step(&mut daemon, None, &idle_telemetry);
                    core::hint::spin_loop();
                }
            }
        }
        loop {
            core::hint::spin_loop();
        }
    }
}

#[cfg(not(target_os = "none"))]
fn main() {
    // Host builds validate `servers/soma` via `cargo test --manifest-path servers/soma/Cargo.toml`.
}
