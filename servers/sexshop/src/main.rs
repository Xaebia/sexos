// SPDX-License-Identifier: GPL-3.0-only
//! Sexshop package-store PDX server (`0x31C..=0x31E`).
#![cfg_attr(all(target_arch = "x86_64", target_os = "none"), no_std)]
#![cfg_attr(all(target_arch = "x86_64", target_os = "none"), no_main)]
#![cfg_attr(all(target_arch = "x86_64", target_os = "none"), feature(alloc_error_handler))]

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
mod guest {
    extern crate alloc;
    use core::panic::PanicInfo;
    use linked_list_allocator::LockedHeap;
    use sex_pdx::{pdx_listen, pdx_reply, sys_yield};
    use sexshop::pdx::{authorize_op, caller_for_pd, dispatch, SexshopRequest};
    use sexshop::storage::MemoryStore;
    use sexshop::transactions::SexshopService;
    use sexshop::{OP_SEXSHOP_GRAFT, OP_SEXSHOP_PRUNE, OP_SEXSHOP_QUERY};

    const HEAP_BYTES: usize = 1024 * 1024;
    static mut HEAP: [u8; HEAP_BYTES] = [0; HEAP_BYTES];

    #[global_allocator]
    static ALLOCATOR: LockedHeap = LockedHeap::empty();

    #[alloc_error_handler]
    fn alloc_error_handler(_layout: core::alloc::Layout) -> ! {
        sex_pdx::task_finish(1);
    }

    #[panic_handler]
    fn panic(_info: &PanicInfo) -> ! {
        sex_pdx::task_finish(1);
    }

    #[no_mangle]
    pub extern "C" fn _start() -> ! {
        unsafe {
            let heap_ptr = core::ptr::addr_of_mut!(HEAP) as *mut u8;
            ALLOCATOR.lock().init(heap_ptr, HEAP_BYTES);
        }
        let mut service = SexshopService::new(MemoryStore::new());
        let recovered = service
            .recover_pending()
            .map(|r| r.recovered)
            .unwrap_or(0);
        // Fail closed until Spindle / system Sexshop domain IDs are explicitly handed over.
        let spindle_pd: u32 = 0;
        let sexshop_pd: u32 = 0;
        sex_pdx::serial_record!(
            "[sexshop.ready] ops={:#x}..={:#x} recovered={}",
            OP_SEXSHOP_GRAFT,
            OP_SEXSHOP_QUERY,
            recovered
        );
        loop {
            let msg = pdx_listen();
            if msg.type_id == 0 {
                sys_yield();
                continue;
            }
            let priv_tier = caller_for_pd(msg.caller_pd, spindle_pd, sexshop_pd);
            if authorize_op(msg.type_id, priv_tier).is_err() {
                service.record_denied();
                let _ = pdx_reply(msg.caller_pd, u64::MAX);
                continue;
            }
            let reply = match msg.type_id {
                OP_SEXSHOP_QUERY => {
                    let r = dispatch(&mut service, priv_tier, SexshopRequest::QueryStats);
                    if r.status == 0 { r.cas_bytes } else { u64::MAX }
                }
                OP_SEXSHOP_GRAFT | OP_SEXSHOP_PRUNE => u64::MAX,
                _ => u64::MAX,
            };
            let _ = pdx_reply(msg.caller_pd, reply);
        }
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
fn main() {
    println!(
        "sexshop-server: opcodes=0x{:x}..=0x{:x} (graft/prune/query)",
        sexshop::OP_SEXSHOP_GRAFT,
        sexshop::OP_SEXSHOP_QUERY
    );
}
