// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! PKU gates (syscall 111, `SYS_GATE`): calls between trusted services with no kernel
//! entry (docs/handoff/PKU_GATES_STUDY_2026_11_18.md).
//!
//! A service E makes a Gate for one of its own functions ([`OP_CREATE`]) and grants the
//! Gate capability like any IPC v2 object (`endpoint::OP_GRANT`). A service C holding it
//! binds it ([`OP_BIND`]) and gets back a stub address. E may also export the Gate under
//! a small number; then any service holding a route to E (a Domain capability, the same
//! authority that lets it send E requests) binds it with [`OP_BIND_ROUTE`]. Either way: calling the stub as
//! `extern "C" fn(u64, u64, u64, u64) -> u64` runs E's function under E's keys on a
//! stack of E's, then returns under C's keys. The kernel is not entered on a call.
//! Each task binds for itself (the bind also sets up that task's gate area); binding
//! again returns the same stub. A call the matrix denies returns [`DENIED`].
//! [`OP_DESTROY`] by E ends the Gate: every bound stub denies from then on.
//!
//! Registers: rax = 111, rdi = op | slot << 8, rsi = argument. Reply: rax = status,
//! rsi = value. Errors are the `endpoint` codes, plus [`UNAVAILABLE`].

use core::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

pub const SYS_GATE: u64 = 111;
/// rsi = E's entry (code of the caller's own domain), rdx = export number (0: none,
/// else 1..=255, unique in E). rsi out: the Gate's slot.
pub const OP_CREATE: u64 = 1;
/// slot = a Gate capability with CALL. rsi out: the stub to call.
pub const OP_BIND: u64 = 2;
/// slot = the owner's Gate capability. Every stub bound to it denies from then on.
pub const OP_DESTROY: u64 = 3;
/// slot = a route to E (Domain capability), rsi = export number. rsi out: the stub.
pub const OP_BIND_ROUTE: u64 = 4;
/// No gates on this machine: no PKU, no RDPID, or no free frame key yet.
pub const UNAVAILABLE: u64 = 0xFFFF_FFFF_FFFF_FFE0;
/// A system call made from inside a gate: refused, a callee never acts as its caller.
pub const IN_GATE: u64 = 0xFFFF_FFFF_FFFF_FFE1;
/// What a call returns when the callee faulted; the fault is logged against the callee.
pub const PEER_DIED: u64 = 0xFFFF_FFFF_FFFF_FFE2;
/// Strict lock-free zero-syscall gate return codes (S1 PKU gates).
pub const OK: u64 = 0;
/// Pushed item transitioned the callee queue from empty to non-empty; caller wakes peer.
pub const OK_WAKE: u64 = 1;
/// Cache/lookup miss, odd/changed seqlock generation, or unverified/non-public custody.
pub const E_MISS: u64 = 0xFFFF_FFFF_FFFF_FFE3;
/// Contention or bounded ring full — caller must never spin; fall back to IPC.
pub const E_BUSY: u64 = 0xFFFF_FFFF_FFFF_FFE4;
/// Out-of-bounds length, malformed packet, or invalid slice/offset arguments.
pub const E_INVALID: u64 = 0xFFFF_FFFF_FFFF_FFE5;
/// What a stub returns when its Gate was destroyed.
pub const DENIED: u64 = u64::MAX;

/// Export numbers in use. Each service picks from its own space.
pub const EXPORT_PING: u64 = 1;
/// Bulk UTF-8 text ring gate exported by `sexdisplay` (callee pushes into ring, no syscalls).
pub const EXPORT_DISPLAY_TEXT: u64 = 2;
/// Seqlock warm page-cache peek gate exported by `sexfiles` (zero syscalls, fail-closed).
pub const EXPORT_FILES_PEEK: u64 = 3;
/// In a build with `SEXOS_GATE_FAULT_PROBE=1`, SexDrive's ping faults on this argument,
/// so Files can show that a dying callee hands back [`PEER_DIED`] and leaves it running.
pub const PING_FAULT: u64 = 0xFA17_FA17;

pub type GateFn = extern "C" fn(u64, u64, u64, u64) -> u64;

#[inline]
pub const fn is_ok(status: u64) -> bool {
    status == OK || status == OK_WAKE
}

#[inline]
pub const fn needs_wake(status: u64) -> bool {
    status == OK_WAKE
}

#[inline]
pub const fn is_fatal(status: u64) -> bool {
    status == PEER_DIED || status == DENIED
}

#[inline]
fn gate(op: u64, slot: u64, a: u64, b: u64) -> Result<u64, u64> {
    #[cfg(target_arch = "x86_64")]
    {
        let (status, value): (u64, u64);
        unsafe {
            core::arch::asm!("syscall", inlateout("rax") SYS_GATE => status, in("rdi") op | slot << 8,
                inlateout("rsi") a => value, in("rdx") b, lateout("rcx") _, lateout("r11") _, options(nostack));
        }
        if status == 0 { Ok(value) } else { Err(status) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (op, slot, a, b);
        Err(UNAVAILABLE)
    }
}

/// Makes a Gate into `entry`, exported as `export` (0: not exported); returns its slot.
pub fn create(entry: GateFn, export: u64) -> Result<u64, u64> {
    gate(OP_CREATE, 0, entry as usize as u64, export)
}

/// Binds the Gate in `slot`; returns the stub.
pub fn bind(slot: u64) -> Result<GateFn, u64> {
    gate(OP_BIND, slot, 0, 0).map(|s| unsafe { core::mem::transmute::<usize, GateFn>(s as usize) })
}

/// Binds the Gate that the service behind route `slot` exported as `export`.
pub fn bind_route(slot: u64, export: u64) -> Result<GateFn, u64> {
    gate(OP_BIND_ROUTE, slot, export, 0).map(|s| unsafe { core::mem::transmute::<usize, GateFn>(s as usize) })
}

/// Ends the Gate in `slot` (its owner only).
pub fn destroy(slot: u64) -> Result<u64, u64> { gate(OP_DESTROY, slot, 0, 0) }

const STATE_UNBOUND: u8 = 0;
const STATE_BOUND: u8 = 1;
const STATE_UNAVAILABLE: u8 = 2;
const RETRY_COOLDOWN: u8 = 16;

/// Lock-free single-task cached binding for zero-trap PKU gate calls with transparent
/// `None` / IPC fallback on non-PKU/RDPID CPUs, pre-export peers, or peer restarts.
///
/// **Single-task-only contract:** kernel gate stubs are bound into the calling kernel
/// task's per-task gate area (`OP_BIND` / `OP_BIND_ROUTE`). A `GateCache` instance MUST
/// only be called from a single kernel task (standard single-task PD model) and must
/// never be shared across distinct tasks.
pub struct GateCache {
    slot: u64,
    export: u64,
    granted_slot: core::sync::atomic::AtomicU32,
    state: AtomicU8,
    cooldown: AtomicU8,
    fn_ptr: AtomicUsize,
}

impl GateCache {
    pub const fn new(slot: u64, export: u64) -> Self {
        Self {
            slot,
            export,
            granted_slot: core::sync::atomic::AtomicU32::new(0),
            state: AtomicU8::new(STATE_UNBOUND),
            cooldown: AtomicU8::new(0),
            fn_ptr: AtomicUsize::new(0),
        }
    }

    /// Creates a `GateCache` that binds ONLY a non-exported capability slot received
    /// via `endpoint::OP_GRANT` + `OP_BIND` (never `OP_BIND_ROUTE`).
    pub const fn new_granted() -> Self {
        Self::new(0, 0)
    }

    /// Records a capability slot granted via `endpoint::OP_GRANT` so subsequent calls bind
    /// it with `OP_BIND`.
    #[inline]
    pub fn set_granted_slot(&self, slot: u32) {
        if slot != 0 {
            self.granted_slot.store(slot, Ordering::Release);
            self.cooldown.store(0, Ordering::Release);
        }
    }

    #[inline]
    pub fn granted_slot(&self) -> u32 {
        self.granted_slot.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_unavailable(&self) -> bool {
        self.state.load(Ordering::Acquire) == STATE_UNAVAILABLE
    }

    #[inline]
    pub fn is_bound(&self) -> bool {
        self.state.load(Ordering::Acquire) == STATE_BOUND
            && self.fn_ptr.load(Ordering::Acquire) != 0
    }

    #[inline]
    pub fn invalidate(&self) {
        self.fn_ptr.store(0, Ordering::Release);
        self.granted_slot.store(0, Ordering::Release);
        if self.state.load(Ordering::Acquire) == STATE_BOUND {
            self.cooldown.store(RETRY_COOLDOWN, Ordering::Release);
            let _ = self.state.compare_exchange(
                STATE_BOUND,
                STATE_UNBOUND,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
    }

    #[inline]
    pub fn get_or_bind_with<B>(&self, bind_fn: B) -> Option<GateFn>
    where
        B: FnOnce(u64, u64) -> Result<GateFn, u64>,
    {
        match self.state.load(Ordering::Acquire) {
            STATE_BOUND => {
                let ptr = self.fn_ptr.load(Ordering::Acquire);
                if ptr != 0 {
                    return Some(unsafe { core::mem::transmute::<usize, GateFn>(ptr) });
                }
            }
            STATE_UNAVAILABLE => return None,
            _ => {}
        }

        let cd = self.cooldown.load(Ordering::Relaxed);
        if cd > 0 {
            self.cooldown.store(cd - 1, Ordering::Relaxed);
            return None;
        }

        match bind_fn(self.slot, self.export) {
            Ok(f) => {
                self.fn_ptr.store(f as usize, Ordering::Release);
                self.cooldown.store(0, Ordering::Release);
                self.state.store(STATE_BOUND, Ordering::Release);
                Some(f)
            }
            Err(UNAVAILABLE) | Err(crate::endpoint::E_RIGHTS) => {
                self.fn_ptr.store(0, Ordering::Release);
                self.state.store(STATE_UNAVAILABLE, Ordering::Release);
                None
            }
            Err(_) => {
                self.cooldown.store(RETRY_COOLDOWN, Ordering::Release);
                None
            }
        }
    }

    /// Binds a previously granted non-exported gate capability slot (`OP_BIND`) if recorded,
    /// returning `None` cleanly until `set_granted_slot` populates a valid slot.
    #[inline]
    pub fn get_or_bind_granted(&self) -> Option<GateFn> {
        let slot = self.granted_slot.load(Ordering::Acquire);
        if slot == 0 {
            return None;
        }
        self.get_or_bind_with(|_, _| bind(slot as u64))
    }

    #[inline]
    pub fn call_granted(&self, a0: u64, a1: u64, a2: u64, a3: u64) -> Option<u64> {
        let slot = self.granted_slot.load(Ordering::Acquire);
        if slot == 0 {
            return None;
        }
        self.call_with(|_, _| bind(slot as u64), a0, a1, a2, a3)
    }

    #[inline]
    pub fn get_or_bind(&self) -> Option<GateFn> {
        if self.slot != 0 && self.export != 0 {
            self.get_or_bind_with(bind_route)
        } else {
            self.get_or_bind_granted()
        }
    }

    #[inline]
    pub fn call_with<B>(&self, bind_fn: B, a0: u64, a1: u64, a2: u64, a3: u64) -> Option<u64>
    where
        B: FnOnce(u64, u64) -> Result<GateFn, u64>,
    {
        let f = self.get_or_bind_with(bind_fn)?;
        let ret = f(a0, a1, a2, a3);
        if is_fatal(ret) {
            self.invalidate();
        }
        Some(ret)
    }

    #[inline]
    pub fn call(&self, a0: u64, a1: u64, a2: u64, a3: u64) -> Option<u64> {
        if self.slot != 0 && self.export != 0 {
            self.call_with(bind_route, a0, a1, a2, a3)
        } else {
            self.call_granted(a0, a1, a2, a3)
        }
    }

    /// Attempts `fast` via the bound gate stub; on `None` or any gate failure
    /// (`E_MISS`, `E_BUSY`, `E_INVALID`, `PEER_DIED`, `DENIED`), runs `fallback`.
    #[inline]
    pub fn try_or_fallback<F, G, T>(&self, fast: F, fallback: G) -> T
    where
        F: FnOnce(GateFn) -> Result<T, u64>,
        G: FnOnce() -> T,
    {
        if let Some(f) = self.get_or_bind() {
            match fast(f) {
                Ok(v) => return v,
                Err(code) => {
                    if is_fatal(code) {
                        self.invalidate();
                    }
                }
            }
        }
        fallback()
    }
}
