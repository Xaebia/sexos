// SPDX-License-Identifier: GPL-3.0-only
//! Sexshop package-store service core (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`).
//!
//! Backs signed third-party catalogue verification (Ed25519 and dual-mandatory
//! `Ed25519 + ML-DSA-87` PQ hybrid via `sex-pkg`), atomic journaled
//! `graft -> upgrade -> rollback -> prune` with BLAKE3 CAS orphan collection,
//! and strict caller privilege enforcement on opcodes `0x31C..=0x31E`.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod cache;
pub mod pdx;
pub mod storage;
pub mod transactions;

/// PDX opcode: verify signed catalogue/package and atomically graft or upgrade (`0x31C`).
pub const OP_SEXSHOP_GRAFT: u64 = 0x31C;
/// PDX opcode: atomically prune a package and reclaim orphan CAS blobs (`0x31D`).
pub const OP_SEXSHOP_PRUNE: u64 = 0x31D;
/// PDX opcode: read-only query for installed metadata, catalogue state, and CAS usage (`0x31E`).
pub const OP_SEXSHOP_QUERY: u64 = 0x31E;
