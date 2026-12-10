// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Realtek HD Audio codecs in laptops (the ALC2xx family: ALC245, ALC285, ALC287,
//! ALC289, ALC294, ALC236, ALC256 and friends), without the bus.
//!
//! What a laptop needs beyond the generic HDA walk that Bell already does:
//! - `chip`: which variant the codec is, the "EAPD by verb" coefficient fix every
//!   chip needs, and the headphone de-pop init sequences.
//! - `fixup`: Linux's per-laptop knowledge, as tables (`tables`, generated from
//!   Linux's alc269.c by scripts/gen_realtek_hda_tables.py): pick the fixup for a
//!   laptop by PCI or codec subsystem id (or by its pin configs), walk the fixup
//!   chain and turn it into a `Plan`: pin config overrides, coefficient verbs,
//!   pin controls, GPIOs, connection overrides, mute and mic-mute LEDs.
//! - `func`: which of Linux's fixup functions we carry out, and what each does.
//!
//! The values are facts from Linux (commit in `tables::LINUX_COMMIT`); the code is
//! our own. Bell drives a `Codec` (one verb at a time) and calls in here.
#![cfg_attr(not(test), no_std)]

pub mod chip;
pub mod coef;
pub mod fixup;
pub mod func;
#[rustfmt::skip]
pub mod tables;

pub use coef::Codec;
pub use fixup::{pick, Ids, Pick, Plan};

/// Realtek's HDA vendor id (upper 16 bits of the codec vendor/device id).
pub const VENDOR_REALTEK: u32 = 0x10ec;

/// Is this codec one this crate knows (the ALC269 family that alc269.c drives)?
pub fn is_alc269_family(vendor_id: u32) -> bool {
    chip::Variant::of(vendor_id, 0).is_some()
}
