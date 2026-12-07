// SPDX-License-Identifier: GPL-3.0-only
//! `sex-server-edge`: zero-dependency `#![no_std]` edge pod core for SexOS Server
//! (Headless and Sub-2 MiB Nano editions).
//!
//! Provides three memory-safe, integer-only (`+soft-float` safe) components:
//! - [`reverse_proxy`]: L7 host + longest-prefix reverse proxy router with
//!   round-robin healthy-backend selection and per-client token-bucket rate limiting.
//! - [`acme_tls`]: ACME TLS automatic certificate lifecycle state machine with
//!   30-day renewal scheduling and path-traversal-hardened HTTP-01 challenge serving.
//! - [`dns_cache`]: Authoritative local DNS zone + bounded TTL cache resolver with
//!   DNS rebinding protection and CNAME loop bounding (`<= 8` hops).

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod acme_tls;
pub mod dns_cache;
pub mod reverse_proxy;

pub use acme_tls::{
    AcmeCertManager, AcmeChallenge, AcmeError, CertState, DEFAULT_RENEWAL_WINDOW_SECS,
    HTTP01_WELL_KNOWN_PREFIX,
};
pub use dns_cache::{
    BlockedAddress, DnsEdgeResolver, DnsError, DnsRecord, DnsRecordData, DnsRecordType,
    MAX_CNAME_HOPS,
};
pub use reverse_proxy::{
    Backend, BackendHealth, RateLimitConfig, RateLimitDecision, ReverseProxyRouter, RouteDecision,
    RouteError, RouteRule, UpstreamPool,
};
