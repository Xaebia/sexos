// SPDX-License-Identifier: GPL-3.0-only
//! Caller fast path for SexDrive's production PKU call gate (`SYS_GATE` syscall 111,
//! export 2 over `SLOT_BLOCK`): answers read-only `BLOCK_CAPACITY` and `BLOCK_LAYOUT`
//! queries in Ring 3 (~54-173 TSC cycles) with transparent fallback to `pdx_call_recv`
//! whenever PKU/RDPID is unavailable, SexDrive is still booting/restarting, or any
//! gate sentinel error is observed.

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Must match `apps/sexdrive/src/gate_meta.rs::EXPORT_BLOCK_META`.
pub const EXPORT_BLOCK_META: u64 = 2;

/// Supported read-only block metadata opcodes.
pub const QUERY_CAPACITY: u64 = 4;
pub const QUERY_LAYOUT: u64 = 7;

/// Mirrors `sex_pdx::gate::{UNAVAILABLE, IN_GATE, PEER_DIED, DENIED}`.
pub const GATE_UNAVAILABLE: u64 = 0xFFFF_FFFF_FFFF_FFE0;
pub const GATE_IN_GATE: u64 = 0xFFFF_FFFF_FFFF_FFE1;
pub const GATE_PEER_DIED: u64 = 0xFFFF_FFFF_FFFF_FFE2;
pub const GATE_DENIED: u64 = u64::MAX;

/// Transient `OP_BIND_ROUTE` status codes (callee not yet exported / restarting, or table full).
pub const E_FULL: u64 = 0xFFFF_FFFF_FFFF_FFF2;
pub const E_CLOSED: u64 = 0xFFFF_FFFF_FFFF_FFF3;

/// Cached stub state: `0` = unbound, `1` = permanently unavailable on this CPU/boot.
pub const STUB_UNBOUND: usize = 0;
pub const STUB_UNAVAILABLE: usize = 1;

pub type GateStub = extern "C" fn(u64, u64, u64, u64) -> u64;

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
const _: () = {
    assert!(EXPORT_BLOCK_META != sex_pdx::gate::EXPORT_PING);
    assert!(EXPORT_BLOCK_META >= 2 && EXPORT_BLOCK_META <= 255);
    assert!(QUERY_CAPACITY == sex_pdx::BLOCK_CAPACITY);
    assert!(QUERY_LAYOUT == sex_pdx::BLOCK_LAYOUT);
    assert!(GATE_UNAVAILABLE == sex_pdx::gate::UNAVAILABLE);
    assert!(GATE_IN_GATE == sex_pdx::gate::IN_GATE);
    assert!(GATE_PEER_DIED == sex_pdx::gate::PEER_DIED);
    assert!(GATE_DENIED == sex_pdx::gate::DENIED);
    assert!(E_FULL == sex_pdx::endpoint::E_FULL);
    assert!(E_CLOSED == sex_pdx::endpoint::E_CLOSED);
};

/// True if `value` is a `SYS_GATE` sentinel error (`UNAVAILABLE..=DENIED`).
#[inline(always)]
pub const fn is_gate_sentinel(value: u64) -> bool {
    value >= GATE_UNAVAILABLE
}

/// Lock-free cached PKU gate stub state machine with transparent IPC fallback.
pub struct GateClient {
    /// `STUB_UNBOUND` (0), `STUB_UNAVAILABLE` (1), or a bound `GateStub` address (>= 2).
    stub: AtomicUsize,
    hits: AtomicU64,
    fallbacks: AtomicU64,
}

impl GateClient {
    pub const fn new() -> Self {
        Self {
            stub: AtomicUsize::new(STUB_UNBOUND),
            hits: AtomicU64::new(0),
            fallbacks: AtomicU64::new(0),
        }
    }

    #[allow(dead_code)]
    pub fn state_raw(&self) -> usize {
        self.stub.load(Ordering::Acquire)
    }

    #[allow(dead_code)]
    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    #[allow(dead_code)]
    pub fn fallbacks(&self) -> u64 {
        self.fallbacks.load(Ordering::Relaxed)
    }

    /// Attempts a lock-free Ring-3 gate query using `bind` on first use.
    ///
    /// Returns `Some(reply)` ONLY when the gate is bound and returns a non-sentinel
    /// value. Returns `None` on any unavailability, bind error, or sentinel response
    /// (`DENIED`, `PEER_DIED`, `IN_GATE`, `UNAVAILABLE`) so the caller falls back
    /// transparently to `pdx_call_recv`.
    pub fn try_query_with<F>(&self, op: u64, bind: F) -> Option<u64>
    where
        F: FnOnce() -> Result<GateStub, u64>,
    {
        if op != QUERY_CAPACITY && op != QUERY_LAYOUT {
            return None;
        }
        let (bound_addr, stub): (usize, GateStub) = match self.stub.load(Ordering::Acquire) {
            STUB_UNAVAILABLE => {
                self.fallbacks.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            STUB_UNBOUND => match bind() {
                Ok(f) => {
                    let addr = f as usize;
                    if addr <= STUB_UNAVAILABLE {
                        let _ = self.stub.compare_exchange(
                            STUB_UNBOUND,
                            STUB_UNAVAILABLE,
                            Ordering::Release,
                            Ordering::Acquire,
                        );
                        self.fallbacks.fetch_add(1, Ordering::Relaxed);
                        return None;
                    }
                    match self.stub.compare_exchange(
                        STUB_UNBOUND,
                        addr,
                        Ordering::Release,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => (addr, f),
                        Err(existing) if existing > STUB_UNAVAILABLE => {
                            // SAFETY: only validated function pointers returned by `bind` are stored.
                            (existing, unsafe { core::mem::transmute::<usize, GateStub>(existing) })
                        }
                        Err(_) => {
                            self.fallbacks.fetch_add(1, Ordering::Relaxed);
                            return None;
                        }
                    }
                }
                Err(status) => {
                    // Transient errors (callee not yet exported / restarting, table full,
                    // or called while already inside a gate) stay unbound so a later call
                    // can rebind. Permanent errors (UNAVAILABLE, E_RIGHTS, ERR_CAP_INVALID)
                    // latch STUB_UNAVAILABLE via CAS to avoid repeated syscalls.
                    if status != E_CLOSED && status != E_FULL && status != GATE_IN_GATE {
                        let _ = self.stub.compare_exchange(
                            STUB_UNBOUND,
                            STUB_UNAVAILABLE,
                            Ordering::Release,
                            Ordering::Acquire,
                        );
                    }
                    self.fallbacks.fetch_add(1, Ordering::Relaxed);
                    return None;
                }
            },
            // SAFETY: only non-sentinel function pointers returned by `bind` are stored.
            addr => (addr, unsafe { core::mem::transmute::<usize, GateStub>(addr) }),
        };

        let reply = stub(op, 0, 0, 0);
        if reply == GATE_DENIED || reply == GATE_PEER_DIED {
            // Destroyed gate (e.g., SexDrive restarted) or callee fault: CAS-unbind only if
            // the cache still holds the stub that failed, so a concurrent caller's freshly
            // rebound stub is never clobbered.
            let _ = self.stub.compare_exchange(
                bound_addr,
                STUB_UNBOUND,
                Ordering::Release,
                Ordering::Relaxed,
            );
            self.fallbacks.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        if reply == GATE_IN_GATE || reply == GATE_UNAVAILABLE || is_gate_sentinel(reply) {
            // SexDrive still probing (READY == 0), nested gate refusal, or sentinel range:
            // keep stub bound and transparently fall back to IPC for this call.
            self.fallbacks.fetch_add(1, Ordering::Relaxed);
            return None;
        }

        self.hits.fetch_add(1, Ordering::Relaxed);
        Some(reply)
    }
}

#[allow(dead_code)]
static BLOCK_META_GATE: GateClient = GateClient::new();

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
static FIRST_HIT_LOGGED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Queries SexDrive's exported PKU block-metadata gate over `SLOT_BLOCK`.
/// Returns `None` whenever the caller must fall back to Ring-0 `pdx_call_recv`.
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
pub fn try_query(op: u64) -> Option<u64> {
    let val = BLOCK_META_GATE.try_query_with(op, || {
        sex_pdx::gate::bind_route(sex_pdx::SLOT_BLOCK, EXPORT_BLOCK_META)
    })?;
    if !FIRST_HIT_LOGGED.swap(true, Ordering::Relaxed) {
        sex_pdx::serial_record!(
            "[sexfiles.gate.block_meta] bound=1 export={} op={} val={:#x}",
            EXPORT_BLOCK_META,
            op,
            val
        );
    }
    Some(val)
}

#[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
#[allow(dead_code)]
pub fn try_query(_op: u64) -> Option<u64> {
    None
}
