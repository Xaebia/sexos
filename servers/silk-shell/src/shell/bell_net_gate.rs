// SPDX-License-Identifier: GPL-3.0-only
//! Caller fast paths for SexBell (`SLOT_BELL`, export 3) and SexNet (`SLOT_NET`,
//! export 4) production PKU call gates (`SYS_GATE` syscall 111): reads
//! `sound_mixer::STATE` and `wifi_status::STATE` directly in Ring 3 (~54-173 TSC
//! cycles) without occupying Shell's single IPC reply slot.

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Must match `servers/sexbell/src/gate_state.rs`.
pub const EXPORT_BELL_STATE: u64 = 3;
pub const QUERY_MIXER_STATE: u64 = 1;
pub const MIXER_TAG: u64 = 0x4D << 56;
pub const MIXER_REFUSED: u64 = MIXER_TAG | (1 << 55);

/// Must match `servers/sexnet/src/gate_state.rs`.
pub const EXPORT_NET_WIFI_STATE: u64 = 4;
pub const QUERY_WIFI_STATE: u64 = 1;
pub const WIFI_TAG: u64 = 0x57 << 56;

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
    assert!(EXPORT_BELL_STATE == sex_pdx::gate::EXPORT_BELL_STATE);
    assert!(EXPORT_NET_WIFI_STATE == sex_pdx::gate::EXPORT_NET_WIFI_STATE);
    assert!(EXPORT_BELL_STATE != EXPORT_NET_WIFI_STATE);
    assert!(MIXER_TAG == sex_pdx::sound_mixer::TAG);
    assert!(MIXER_REFUSED == sex_pdx::sound_mixer::REFUSED);
    assert!(WIFI_TAG == sex_pdx::wifi_status::TAG);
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
    pub fn try_query_with<F>(&self, op: u64, bind: F) -> Option<u64>
    where
        F: FnOnce() -> Result<GateStub, u64>,
    {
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
                    // Transient errors stay unbound so a later call can rebind;
                    // permanent errors latch STUB_UNAVAILABLE via CAS.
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
            self.fallbacks.fetch_add(1, Ordering::Relaxed);
            return None;
        }

        self.hits.fetch_add(1, Ordering::Relaxed);
        Some(reply)
    }
}

#[allow(dead_code)]
static BELL_GATE: GateClient = GateClient::new();
#[allow(dead_code)]
static NET_GATE: GateClient = GateClient::new();

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
static BELL_LOGGED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
static NET_LOGGED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Queries SexBell's `sound_mixer::STATE` over `SLOT_BELL` export 3.
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
pub fn try_query_mixer() -> Option<u64> {
    let val = BELL_GATE.try_query_with(QUERY_MIXER_STATE, || {
        sex_pdx::gate::bind_route(sex_pdx::SLOT_BELL, EXPORT_BELL_STATE)
    })?;
    if (val >> 56) != (MIXER_TAG >> 56) || val == MIXER_REFUSED {
        return None;
    }
    if !BELL_LOGGED.swap(true, Ordering::Relaxed) {
        sex_pdx::serial_record!(
            "[shell.gate.bell_mixer] bound=1 export={} val={:#x}",
            EXPORT_BELL_STATE,
            val
        );
    }
    Some(val)
}

#[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
#[allow(dead_code)]
pub fn try_query_mixer() -> Option<u64> {
    None
}

/// Queries SexNet's `wifi_status::STATE` over `SLOT_NET` export 4.
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
pub fn try_query_wifi() -> Option<u64> {
    let val = NET_GATE.try_query_with(QUERY_WIFI_STATE, || {
        sex_pdx::gate::bind_route(sex_pdx::SLOT_NET, EXPORT_NET_WIFI_STATE)
    })?;
    if (val >> 56) != (WIFI_TAG >> 56) {
        return None;
    }
    if !NET_LOGGED.swap(true, Ordering::Relaxed) {
        sex_pdx::serial_record!(
            "[shell.gate.wifi_state] bound=1 export={} val={:#x}",
            EXPORT_NET_WIFI_STATE,
            val
        );
    }
    Some(val)
}

#[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
#[allow(dead_code)]
pub fn try_query_wifi() -> Option<u64> {
    None
}
