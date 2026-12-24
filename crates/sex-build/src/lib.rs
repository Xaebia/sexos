// SPDX-License-Identifier: GPL-3.0-only
//! Pure-Rust `#![no_std]` + `alloc` core for the SexOS Self-Build Orchestrator.
//!
//! Zero external crates, `#![forbid(unsafe_code)]`, and compatible with both
//! host toolchains (`x86_64`/`aarch64` macOS & Linux) and bare-metal targets
//! (`x86_64-unknown-none`, `x86_64-sex`, `x86_64-sex-std`).
//!
//! Modules:
//! - [`dag`]: Weighted critical-path DAG scheduler with `.rmeta` pipelining,
//!   `PCore`/`ECore` affinity pinning, cycle detection, and an 80-crate SexOS
//!   benchmark graph.
//! - [`cache`]: Content-addressed FIPS 180-4 SHA-256 Merkle build cache with
//!   `CoWReflink`/`Hardlink`/`DmaLend` restore policies, LRU eviction, and
//!   hit-rate / saved-CPU-ms telemetry.
//! - [`spec`]: Pure-Rust `sexos_build_spec.toml` parser and `SXSX` v1 live
//!   hotswap deploy descriptor for `<1s` Cranelift + `wild` dev rebuilds.
//! - [`scan`]: SWAR 64-bit `WRPKRU` (`0F 01 EF`), `XRSTOR` (`0F AE /5`), and
//!   `XRSTORS` (`0F C7 /3`) executable-segment safety scanner.
//! - [`neutralize`]: Fail-closed deterministic post-link byte-triple classifier,
//!   canonical-NOP padding neutralizer, and 1-pass `SECTION_ALIGN_SHIFT` planner.

#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod cache;
pub mod dag;
pub mod neutralize;
pub mod scan;
pub mod spec;
