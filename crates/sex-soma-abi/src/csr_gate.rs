// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Sub-microsecond integer-only Sparse CSR ReGLU ACL / Header Gate (`#![no_std]`, zero floats).
//!
//! Mirrors Soma's `SexOSMicrokernelRuntime` analytical gate: rejects bad frame headers,
//! unpermitted capability masks, oversized payloads, or invalid service IDs *before* spending
//! any neural spine or `.craft` compute.

/// Compact request descriptor checked by [`CsrRegluGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GateFrame {
    pub magic_ok: bool,
    pub version_ok: bool,
    pub service_id: u8,
    pub caller_caps: u8,
    pub required_caps: u8,
    pub payload_len: u32,
    pub max_payload_len: u32,
    pub anchor_mismatch: bool,
}

/// Decision returned by [`CsrRegluGate::evaluate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GateVerdict {
    pub accepted: bool,
    /// Bitmask of tripped fault bits (0 when accepted):
    /// - bit 0: bad magic
    /// - bit 1: bad version
    /// - bit 2: missing capability ACL bit
    /// - bit 3: payload exceeds bound
    /// - bit 4: unified-diff / anchor mismatch
    /// - bit 5: service not routed / disabled
    pub fault_bits: u8,
    pub route_port: u8,
}

pub const FAULT_MAGIC: u8 = 1 << 0;
pub const FAULT_VERSION: u8 = 1 << 1;
pub const FAULT_CAPS: u8 = 1 << 2;
pub const FAULT_PAYLOAD: u8 = 1 << 3;
pub const FAULT_ANCHOR: u8 = 1 << 4;
pub const FAULT_SERVICE: u8 = 1 << 5;

/// Fixed-size zero-alloc Sparse CSR gate table mapping up to 256 `service_id`s to route ports
/// and allowed capability masks (`257` bytes total — spans 5 cache lines!).
#[derive(Clone, Copy, Debug)]
pub struct CsrRegluGate {
    /// Route port per service (`0xFF` = disabled / rejected).
    routes: [u8; 256],
    /// Global hard-denied capability bits (e.g., forbidden in staging compartment).
    deny_mask: u8,
}

impl CsrRegluGate {
    /// Construct a gate with all services disabled.
    pub const fn new_closed(deny_mask: u8) -> Self {
        Self {
            routes: [0xFF; 256],
            deny_mask,
        }
    }

    /// Register a `service_id -> route_port` entry (`0xFF` disables it).
    #[inline]
    pub fn set_route(&mut self, service_id: u8, route_port: u8) {
        self.routes[service_id as usize] = route_port;
    }

    /// Evaluate a [`GateFrame`] in strictly bounded, branch-light integer arithmetic.
    ///
    /// Semantic equivalent of a 2-layer analytical ReGLU FFN whose hidden neurons fire `> 0`
    /// iff each invariant fails — guaranteed exact with zero floating-point rounding.
    #[inline]
    pub fn evaluate(&self, f: &GateFrame) -> GateVerdict {
        let mut faults = 0u8;
        if !f.magic_ok {
            faults |= FAULT_MAGIC;
        }
        if !f.version_ok {
            faults |= FAULT_VERSION;
        }
        let effective_caps = f.caller_caps & !self.deny_mask;
        if (effective_caps & f.required_caps) != f.required_caps {
            faults |= FAULT_CAPS;
        }
        if f.payload_len > f.max_payload_len {
            faults |= FAULT_PAYLOAD;
        }
        if f.anchor_mismatch {
            faults |= FAULT_ANCHOR;
        }
        let route_port = self.routes[f.service_id as usize];
        if route_port == 0xFF {
            faults |= FAULT_SERVICE;
        }
        GateVerdict {
            accepted: faults == 0,
            fault_bits: faults,
            route_port: if faults == 0 { route_port } else { 0xFF },
        }
    }
}
