// SPDX-License-Identifier: GPL-3.0-only
//! Narrow sex-pdx-authorized leaf transition mechanism. Sext owns frame choice,
//! zeroing and policy. All backing/VA/page-table allocation happened at boot.
use crate::cap_gate_rules::{
    paging_info_demand_region, paging_info_frame_pool, paging_info_invalid, paging_info_mapping,
    PagingController, PagingHw, ReclaimOutcome,
};
use crate::capability::{CapabilityData, ProtectionDomain};
use crate::paging_state::*;
use spin::Mutex;

struct KernelPagingHw;
impl PagingHw for KernelPagingHw {
    fn read_u64(&self, addr: u64) -> u64 {
        unsafe { core::ptr::read_volatile(addr as *const u64) }
    }
    fn write_u64(&self, addr: u64, value: u64) {
        unsafe { core::ptr::write_volatile(addr as *mut u64, value) }
    }
    fn flush_tlb(&self, va: u64) {
        unsafe { crate::smp::tlb::flush(va) }
    }
}

static STATE: Mutex<Option<PagingController>> = Mutex::new(None);
/// Callers run with interrupts off, so a holder on another core finishes soon.
macro_rules! state_lock {
    () => {{
        let mut held = None;
        // Its holder may be waiting for this core to answer a shootdown.
        for _ in 0..(1u32 << 24) {
            held = STATE.try_lock();
            if held.is_some() {
                break;
            }
            crate::smp::tlb::service();
            core::hint::spin_loop();
        }
        held
    }};
}

pub(crate) fn initialize(
    pool: FramePoolGrant,
    mappings: [PagerMappingGrant; CLIENTS],
    pager_pd: u32,
    target_pkeys: [u8; CLIENTS],
    physical: u64,
    leaf_addresses: [[u64; PAGES]; CLIENTS],
) {
    assert_eq!(
        crate::ipc::BOOT_PHASE.load(core::sync::atomic::Ordering::Acquire),
        crate::ipc::BootPhase::RegistryBuild as u8
    );
    let mut state = STATE.lock();
    assert!(state.is_none(), "PAGING_GENESIS_REPEATED");
    *state = Some(PagingController::new(
        pool,
        mappings,
        pager_pd,
        target_pkeys,
        physical,
        crate::HHDM_REQUEST.response().unwrap().offset,
        leaf_addresses,
    ));
}

fn cap(pd: &ProtectionDomain, slot: u64) -> Option<CapabilityData> {
    let slot = crate::capability_slot::decode_capability_slot(slot)?;
    pd.find_capability(slot).map(|cap| cap.data)
}

fn mapping(pd: &ProtectionDomain, slot: u64) -> Result<PagerMappingGrant, u64> {
    match cap(pd, slot) {
        Some(CapabilityData::PagerMapping(map)) => Ok(map),
        _ => Err(INVALID),
    }
}

fn frame_pool(pd: &ProtectionDomain, slot: u64) -> Result<FramePoolGrant, u64> {
    match cap(pd, slot) {
        Some(CapabilityData::FramePool(pool)) => Ok(pool),
        _ => Err(INVALID),
    }
}

pub fn info(pd: &ProtectionDomain, slot: u64) -> [u64; 5] {
    match cap(pd, slot) {
        Some(CapabilityData::FramePool(pool)) => paging_info_frame_pool(pool),
        Some(CapabilityData::PagerMapping(map)) => paging_info_mapping(map),
        Some(CapabilityData::DemandRegion(region)) => {
            paging_info_demand_region(region.base_va, region.length, pd.id, region.rights)
        }
        _ => paging_info_invalid(),
    }
}

pub fn query(pd: &ProtectionDomain, slot: u64, token: u64) -> [u64; 5] {
    let result = (|| {
        let map = mapping(pd, slot)?;
        {
            let guard = state_lock!().ok_or(RETRY)?;
            guard.as_ref().ok_or(INVALID)?.check_query(&map, pd.id)?;
        }
        let fault = crate::ipc::pagefault::query_fault(map.target_pd, pd.id, token)?;
        // Expose authenticated pending metadata even outside this map extent:
        // sext must be able to reject its client's unsatisfiable fault. Commit
        // still enforces exact reserved bounds; query creates no mapping right.
        Ok([
            0,
            fault.page_addr,
            fault.error_code as u64,
            map.target_pd as u64,
            map.rights as u64,
        ])
    })();
    result.unwrap_or_else(|error| [error, 0, 0, 0, 0])
}

pub fn reject(pd: &ProtectionDomain, slot: u64, token: u64) -> u64 {
    match mapping(pd, slot)
        .and_then(|map| crate::ipc::pagefault::reject_fault(map.target_pd, pd.id, token))
    {
        Ok(()) => 0,
        Err(error) => error,
    }
}

fn finish(binding: Binding) -> u64 {
    // Mapping ownership survives task exit or temporary completion contention.
    // Exact retries resume this step without re-zeroing or replacing the PTE.
    if crate::ipc::pagefault::complete_fault(binding.target_pd, binding.pager_pd, binding.token)
        .is_err()
    {
        // A published frame remains owned until authorized finalized reclaim.
        // Every completion failure is
        // uncertain/retry, never a pre-publication rejection that could let sext
        // recycle or re-zero backing still visible to the client.
        return RETRY;
    }
    let mut state = STATE.lock();
    let state = state.as_mut().expect("PAGING_STATE_DISAPPEARED");
    state
        .ledger
        .finalize(binding)
        .expect("PAGING_FINALIZE_IDENTITY");
    0
}

pub fn commit(
    pd: &ProtectionDomain,
    map_slot: u64,
    pool_slot: u64,
    frame: u64,
    token: u64,
    rights: u64,
) -> u64 {
    let map = match mapping(pd, map_slot) {
        Ok(map) => map,
        Err(error) => return error,
    };
    let pool = match frame_pool(pd, pool_slot) {
        Ok(pool) => pool,
        Err(error) => return error,
    };
    let existing = {
        let Some(guard) = state_lock!() else {
            return RETRY;
        };
        let Some(state) = guard.as_ref() else {
            return INVALID;
        };
        match state.check_commit_preexisting(&map, &pool, pd.id, frame, token, rights) {
            Ok(record) => record,
            Err(error) => return error,
        }
    };
    if let Some(record) = existing {
        return if record.finalized {
            0
        } else {
            finish(record.binding)
        };
    }

    let fault = match crate::ipc::pagefault::claim_fault(map.target_pd, pd.id, token) {
        Ok(fault) => fault,
        Err(error) => return error,
    };
    let binding = validate(
        map,
        pool,
        pd.id,
        FaultView {
            task_id: fault.task_id,
            token: fault.token,
            target_pd: fault.target_pd,
            pager_pd: fault.pager_pd,
            page: fault.page_addr,
            error: fault.error_code as u64,
        },
        frame,
        rights,
    );
    let prepared = (|| {
        let binding = binding?;
        let Some(mut guard) = state_lock!() else {
            return Err(RETRY);
        };
        let state = guard.as_mut().ok_or(INVALID)?;
        // Sext must zero its selected frame before exposure. Verification here
        // changes no contents and confers no frame-selection policy.
        let pkey = state.publish_commit(&KernelPagingHw, map, binding, frame, fault.page_addr)?;
        crate::serial_println!(
            "[paging.leaf.commit] token={} target={} page={:#x} frame={} rights={} pkey={} zero=1 runtime_alloc=0",
            token,
            map.target_pd,
            fault.page_addr,
            frame,
            rights,
            pkey
        );
        Ok(binding)
    })();
    match prepared {
        Ok(binding) => finish(binding),
        Err(error) => {
            assert!(
                crate::ipc::pagefault::rollback_fault(map.target_pd, pd.id, token),
                "PAGING_CLAIM_ROLLBACK_FAILED"
            );
            error
        }
    }
}

/// BSP-only transition: syscall entry masks IF and APs remain parked. This is
/// local invalidation, not an SMP shootdown protocol. A successful detach is
/// irreversible; no fallible operation follows the clear/flush boundary.
pub fn reclaim(pd: &ProtectionDomain, map_slot: u64, pool_slot: u64, frame: u64, token: u64) -> u64 {
    let map = match mapping(pd, map_slot) {
        Ok(map) => map,
        Err(error) => return error,
    };
    let pool = match frame_pool(pd, pool_slot) {
        Ok(pool) => pool,
        Err(error) => return error,
    };
    let Some(mut guard) = state_lock!() else {
        return RETRY;
    };
    let Some(state) = guard.as_mut() else {
        return INVALID;
    };
    // Keep the last retired tuple even during subsequent occupancy. Its exact
    // replay succeeds without reading or changing the new owner's leaf. Once
    // replaced by a newer retirement, older requests fail closed.
    // Only processor-owned Accessed/Dirty bits may differ from the installed
    // exact physical/permissions/pkey identity.
    match state.reclaim(&KernelPagingHw, &map, &pool, pd.id, frame, token) {
        Ok(ReclaimOutcome::AlreadyRetired) => 0,
        Ok(ReclaimOutcome::Detached { page, .. }) => {
            crate::serial_println!(
                "[paging.leaf.reclaim] token={} target={} page={:#x} frame={} cleared=1 tlb=1 runtime_alloc=0",
                token,
                map.target_pd,
                page,
                frame
            );
            0
        }
        Err(error) => error,
    }
}

/// Tear down one permanently exited boot target. Sext chooses when to invoke
/// this capability operation; no allocator policy or new authority is created.
/// All preconditions are checked before any leaf changes. BSP/parked-AP scope
/// matches reclaim: all leaves are flushed before any frame becomes reusable.
pub fn cleanup(pd: &ProtectionDomain, map_slot: u64, pool_slot: u64) -> [u64; 3] {
    let result = (|| {
        let map = mapping(pd, map_slot)?;
        let pool = frame_pool(pd, pool_slot)?;
        let mut guard = state_lock!().ok_or(RETRY)?;
        let state = guard.as_mut().ok_or(INVALID)?;
        state.check_grants(&map, &pool, pd.id)?;
        if let Some(done) = state.ledger.cleanup_record(map.range_id) {
            return Ok([0, done.frames as u64, done.task_id as u64]);
        }
        let dead = crate::scheduler::validate_dead_target(map.target_pd, pd.id)?;
        let plan = state
            .ledger
            .cleanup_plan(map.range_id, map.target_pd, pd.id, dead.task_id)?;
        // Preflight every occupied leaf before changing any of them. Requiring
        // empty unowned leaves also prevents successful closure with an orphan.
        state.preflight_cleanup(&KernelPagingHw, map.range_id, &plan)?;
        // This can still fail/contend, so perform it before the first PTE write.
        // It accepts a published but unfinished Claimed fault of this exact task.
        crate::ipc::pagefault::retire_dead_fault(map.target_pd, pd.id, dead.task_id)?;
        let (done, count) =
            state.execute_cleanup(&KernelPagingHw, &map, pd.id, dead.task_id, plan, |b, page, fin| {
                crate::serial_println!(
                    "[paging.leaf.cleanup] target={} task={} token={} page={:#x} frame={} finalized={} cleared=1 tlb=1 runtime_alloc=0",
                    map.target_pd,
                    dead.task_id,
                    b.token,
                    page,
                    b.frame_index,
                    fin as u8
                );
            });
        assert!(
            crate::scheduler::acknowledge_dead_cleanup(map.target_pd, pd.id, dead.task_id),
            "PAGING_CLEANUP_ACK_IDENTITY"
        );
        crate::serial_println!(
            "[paging.target.cleanup] target={} task={} frames={:#x} leaves={} closed=1 detached=1 all_flushed=1 runtime_alloc=0",
            map.target_pd,
            dead.task_id,
            done.frames,
            count
        );
        Ok([0, done.frames as u64, done.task_id as u64])
    })();
    result.unwrap_or_else(|error| [error, 0, 0])
}

/// Private-image retirement must wait for every demand range of this boot app.
/// Apps with no demand grant have no paging cleanup obligation.
pub fn target_cleanup_complete(target: u32) -> Result<bool, u64> {
    let guard = state_lock!().ok_or(RETRY)?;
    let state = guard.as_ref().ok_or(INVALID)?;
    Ok(state.target_cleanup_complete(target))
}
