// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Organ systems: a PKU hardware key belongs to a group of trusted services, not
//! to one program. Sharing costs those services isolation from each other, never
//! authority, which capabilities still decide. It leaves keys for what needs
//! isolating most: programs nobody has vetted.

/// Key for a BOOT service, by its fixed spawn position.
///
/// Key `5` stays reserved as `kernel::gate::FRAME_KEY` (opened read-only to all
/// domains while `program_key` uses `SHARED_PROGRAM_KEY`), so core Senses services
/// (`sexinput`, `sexusb`, `sexbell`) take reclaimed key `6` to isolate them from
/// optional Senses services pinned to key `4` (`sexacpi`, `cufflinks`, `saddle`, `sexuvc`).
pub const fn service_key(domain: u8) -> u8 {
    match domain {
        4 => 6,  // Senses (HID): sexinput, isolated onto reclaimed key 6.
        5 => 6,  // Senses (USB): sexusb with sexinput.
        6 => 1,  // Core: silkbar with sexdisplay.
        8 => 11, // Storage: sexstore with sexfiles.
        10 => 6, // Senses (Audio): sexbell with sexinput and sexusb.
        other => other,
    }
}

/// Program records all hold this key. Only the running record's pages are present,
/// so sharing it costs them nothing against each other.
pub const RECORD_KEY: u8 = 10;
/// Guests: every program row holds this one key, which no service holds. Rows keep
/// apart by protection views instead (kernel `views`): each row's memory is reachable
/// only in its own view. Of keys 5 and 6 (which rows 0 to 2 once held), key 5 serves
/// as `kernel::gate::FRAME_KEY` and key 6 isolates the core Senses organ.
pub const SHARED_PROGRAM_KEY: u8 = 8;
pub const fn program_key(_ordinal: u8) -> u8 { SHARED_PROGRAM_KEY }
