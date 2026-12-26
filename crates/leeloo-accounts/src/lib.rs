// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Accounts on one device, the Leeloo Multipass way.
//!
//! An [`Account`] is a plain-text record (Files keeps it in `/system/accounts/`, readable
//! only by Files): name, a short handle, role, picture, the password hash (the existing
//! Argon2id text from `sex_config::secret`), phone passkeys (public keys only), the 2-step
//! secret, hashed recovery codes and an optional link to a Leeloo Passport.
//!
//! [`policy`] decides what a sign-in still needs: a password alone, a password and a
//! 6-digit code, or a phone (a passkey is two factors by itself: the phone, and Face ID or
//! a fingerprint on it). Failures slow down; they never lock the person out for good.
#![no_std]
extern crate alloc;

pub mod account;
pub mod policy;
pub mod recovery;
pub mod totp;

pub use account::{Account, Role};

use alloc::string::String;
use core::hint::black_box;
use core::ptr::write_volatile;
use core::sync::atomic::{compiler_fence, Ordering};

/// Volatile byte-by-byte zeroization resistant to dead-store elimination.
pub(crate) fn wipe_bytes(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        // SAFETY: `b` is a valid, aligned, mutable reference to an initialized `u8`.
        unsafe { write_volatile(b, 0) };
    }
    compiler_fence(Ordering::SeqCst);
}

/// Volatile zeroization of a `String`'s UTF-8 buffer in place (all-NUL is valid UTF-8).
pub(crate) fn wipe_string_in_place(s: &mut String) {
    // SAFETY: Writing `0u8` (`'\0'`) to every byte preserves valid UTF-8.
    let bytes = unsafe { s.as_bytes_mut() };
    wipe_bytes(bytes);
}

/// Volatile zeroization of a `String` followed by clearing its length.
pub(crate) fn wipe_string(s: &mut String) {
    wipe_string_in_place(s);
    s.clear();
}

/// Volatile zeroization of a `u64` scalar.
pub(crate) fn wipe_u64(v: &mut u64) {
    // SAFETY: `v` is a valid, aligned, mutable reference to an initialized `u64`.
    unsafe { write_volatile(v, 0) };
    compiler_fence(Ordering::SeqCst);
}

/// Constant-time equality on `u32`: returns `1` if `a == b`, else `0`.
#[inline(never)]
pub(crate) fn ct_eq_u32(a: u32, b: u32) -> u8 {
    let diff = black_box(a ^ b);
    let nz = ((diff | diff.wrapping_neg()) >> 31) as u8;
    black_box(1u8 ^ nz)
}

/// Constant-time equality on 32-byte digests: returns `1` if `a == b`, else `0`.
#[inline(never)]
pub(crate) fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> u8 {
    let mut diff: u8 = 0;
    for i in 0..32 {
        diff |= black_box(a[i] ^ b[i]);
    }
    let d = black_box(diff as u32);
    let nz = ((d | d.wrapping_neg()) >> 31) as u8;
    black_box(1u8 ^ nz)
}
