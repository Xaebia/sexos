// SPDX-License-Identifier: GPL-3.0-only
//! Card readers: a card that goes in or comes out while the reader stays plugged in.
//!
//! A USB card reader (the x17 R1's built-in microSD slot is Realtek `0bda:0328`, a
//! bulk-only mass storage device on the Tiger Lake xHCI) stays attached with or without
//! a card. The card itself is the SCSI "medium": the reader answers TEST UNIT READY with
//! CHECK CONDITION and sense NOT READY / MEDIUM NOT PRESENT (key 2, ASC 0x3A) while the
//! slot is empty, and UNIT ATTENTION / MEDIUM MAY HAVE CHANGED (key 6, ASC 0x28) once
//! after a card goes in. Linux finds both by polling removable disks (sd.c
//! `sd_check_events` with TEST UNIT READY, every two seconds by default); we do the same
//! for devices whose INQUIRY sets the removable bit, and only for those, so sticks and
//! disks cost nothing.
//!
//! Pure, dependency-free `no_std` logic: host tests run with
//! `rustc --edition=2021 --test servers/sexusb/src/media.rs`
//! (scripts/tests/test_sexusb_helper_modules.py).

#![cfg_attr(not(test), allow(dead_code))]

/// How often a removable device's medium is asked about, in milliseconds (ticks).
pub const POLL_MS: u64 = 1000;

/// What a TEST UNIT READY (and the REQUEST SENSE after a refusal) says about the medium.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Medium {
    /// Ready: a card is in and can be read.
    Ready,
    /// No card (NOT READY, MEDIUM NOT PRESENT; ASC 0x3A, any qualifier).
    Absent,
    /// A card went in or was swapped (UNIT ATTENTION, NOT READY TO READY CHANGE /
    /// MEDIUM MAY HAVE CHANGED, ASC 0x28), or the reader was reset (ASC 0x29). The next
    /// TEST UNIT READY tells which; anything mounted from before is stale.
    Changed,
    /// Becoming ready (NOT READY, LOGICAL UNIT IS IN PROCESS OF BECOMING READY,
    /// ASC 0x04 qualifier 0x01): ask again shortly.
    Spinning,
    /// Any other refusal; the poll keeps its last answer.
    Other,
}

/// Reads fixed-format sense data (REQUEST SENSE, 18 bytes) into a [`Medium`].
/// `sense` shorter than 14 bytes (no ASC/ASCQ) reads as [`Medium::Other`].
pub fn classify(sense: &[u8]) -> Medium {
    if sense.len() < 14 { return Medium::Other; }
    // Response code 0x70/0x71 (current/deferred, fixed format) or 0x72/0x73 (descriptor).
    let (key, asc, ascq) = match sense[0] & 0x7f {
        0x72 | 0x73 => (sense[1] & 0xf, sense[2], sense[3]),
        _ => (sense[2] & 0xf, sense[12], sense[13]),
    };
    match (key, asc, ascq) {
        (2, 0x3a, _) => Medium::Absent,
        (6, 0x28, _) | (6, 0x29, _) => Medium::Changed,
        (2, 0x04, 0x01) => Medium::Spinning,
        _ => Medium::Other,
    }
}

/// What the server should do after a poll answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Nothing changed.
    Keep,
    /// A card is ready and none is mounted: read its capacity and give it to Files.
    Mount,
    /// The mounted card is gone (or was swapped): take it away from Files.
    Unmount,
}

/// One removable device's medium state between polls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Poller {
    /// A card is mounted (given to Files as a disk).
    pub mounted: bool,
    /// When to ask next (ticks).
    pub next: u64,
    /// Polls so far (for the log).
    pub polls: u32,
    /// Cards that went in / came out since the device attached.
    pub inserted: u32,
    pub removed: u32,
}

impl Poller {
    pub const fn new() -> Self { Poller { mounted: false, next: 0, polls: 0, inserted: 0, removed: 0 } }

    /// Due for a poll at `now`.
    pub fn due(&self, now: u64) -> bool { now >= self.next }

    /// Feed one poll answer at `now`; returns what to do. A `Changed` answer on a
    /// mounted card unmounts it (the card may be another one); the next poll mounts
    /// whatever is in the slot then.
    pub fn answer(&mut self, now: u64, m: Medium) -> Action {
        self.polls = self.polls.wrapping_add(1);
        self.next = now + match m { Medium::Spinning | Medium::Changed => POLL_MS / 4, _ => POLL_MS };
        match (m, self.mounted) {
            (Medium::Ready, false) => Action::Mount,
            (Medium::Absent, true) | (Medium::Changed, true) => Action::Unmount,
            _ => Action::Keep,
        }
    }

    /// Record that a mount was done (or not, when the card could not be read).
    pub fn mounted_now(&mut self, ok: bool) {
        if ok && !self.mounted { self.inserted += 1; }
        self.mounted = ok;
    }

    /// Record an unmount.
    pub fn unmounted_now(&mut self) {
        if self.mounted { self.removed += 1; }
        self.mounted = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixed(key: u8, asc: u8, ascq: u8) -> [u8; 18] {
        let mut s = [0u8; 18];
        s[0] = 0x70; s[2] = key; s[7] = 10; s[12] = asc; s[13] = ascq;
        s
    }

    #[test]
    fn sense_reads() {
        assert_eq!(classify(&fixed(2, 0x3a, 0)), Medium::Absent);
        assert_eq!(classify(&fixed(2, 0x3a, 2)), Medium::Absent); // tray open
        assert_eq!(classify(&fixed(6, 0x28, 0)), Medium::Changed);
        assert_eq!(classify(&fixed(6, 0x29, 0)), Medium::Changed);
        assert_eq!(classify(&fixed(2, 0x04, 0x01)), Medium::Spinning);
        assert_eq!(classify(&fixed(5, 0x20, 0)), Medium::Other);
        assert_eq!(classify(&[0x70, 0, 2]), Medium::Other);
        // Descriptor format.
        let mut d = [0u8; 14];
        d[0] = 0x72; d[1] = 2; d[2] = 0x3a;
        assert_eq!(classify(&d), Medium::Absent);
        // Filemark/EOM bits in the key byte are ignored.
        assert_eq!(classify(&fixed(0x80 | 2, 0x3a, 0)), Medium::Absent);
    }

    #[test]
    fn card_in_out_in() {
        let mut p = Poller::new();
        assert!(p.due(0));
        // Empty slot at boot: nothing to do, ask again in a second.
        assert_eq!(p.answer(0, Medium::Absent), Action::Keep);
        assert!(!p.due(POLL_MS - 1) && p.due(POLL_MS));
        // A card goes in: the reader says it changed, then that it is ready.
        assert_eq!(p.answer(1000, Medium::Changed), Action::Keep);
        assert_eq!(p.next, 1000 + POLL_MS / 4);
        assert_eq!(p.answer(1250, Medium::Ready), Action::Mount);
        p.mounted_now(true);
        assert_eq!(p.answer(2250, Medium::Ready), Action::Keep);
        // Pulled out.
        assert_eq!(p.answer(3250, Medium::Absent), Action::Unmount);
        p.unmounted_now();
        assert_eq!(p.answer(4250, Medium::Absent), Action::Keep);
        // Back in.
        assert_eq!(p.answer(5250, Medium::Ready), Action::Mount);
        p.mounted_now(true);
        assert_eq!((p.inserted, p.removed, p.polls), (2, 1, 7));
    }

    #[test]
    fn swap_between_polls_unmounts_first() {
        let mut p = Poller::new();
        assert_eq!(p.answer(0, Medium::Ready), Action::Mount);
        p.mounted_now(true);
        // Another card went in between two polls: only UNIT ATTENTION shows it.
        assert_eq!(p.answer(1000, Medium::Changed), Action::Unmount);
        p.unmounted_now();
        assert_eq!(p.answer(1250, Medium::Ready), Action::Mount);
        p.mounted_now(true);
        assert_eq!((p.inserted, p.removed), (2, 1));
    }

    #[test]
    fn unreadable_card_is_retried_not_counted() {
        let mut p = Poller::new();
        assert_eq!(p.answer(0, Medium::Ready), Action::Mount);
        p.mounted_now(false);
        assert_eq!(p.inserted, 0);
        assert_eq!(p.answer(1000, Medium::Ready), Action::Mount);
        // Other refusals keep the state.
        p.mounted_now(true);
        assert_eq!(p.answer(2000, Medium::Other), Action::Keep);
        assert!(p.mounted);
    }
}
