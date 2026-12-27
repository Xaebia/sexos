// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Per-program GPU identities: one RM client tree, one VAS and one GR channel
//! per program slot. Nouveau gives every VMM its own client/device tree
//! (`r535_mmu_promote_vmm`); the CHID and handles below only need to be
//! distinct from the boot, golden and fixture child channels.

use crate::rm;

/// Boot client 0xc1d00001, golden 0xc1d00002, fixture child 0xc1d00003.
pub const CLIENT_BASE: u32 = 0xc1d0_0010;
/// HostCopyChannels reserves a whole USERD page key (CHID / 8) per channel,
/// and the fixture child owns key 4 (CHID 32). Programs take keys 5.. at the
/// first slot of each key, like sysmem_copy's `ordinal * 8`.
pub const CHID_BASE: u16 = 40;
/// DisplayVram keeps GR context extents in a fixed table; each program takes
/// three (MAIN, PATCH, local page tables).
pub const COUNT: u8 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramSlot(u8);

impl ProgramSlot {
    pub const fn new(index: u8) -> Option<Self> {
        if index < COUNT { Some(Self(index)) } else { None }
    }
    pub const fn index(self) -> u8 { self.0 }
    pub const fn client(self) -> u32 { CLIENT_BASE + self.0 as u32 }
    pub const fn chid(self) -> u16 { CHID_BASE + 8 * self.0 as u16 }
    /// The channel handle scheme every GR path already checks.
    pub const fn channel_handle(self) -> u32 { 0xf1f0_0000 | self.chid() as u32 }
    pub fn from_client(client: u32) -> Option<Self> {
        let index = client.checked_sub(CLIENT_BASE)?;
        u8::try_from(index).ok().and_then(Self::new)
    }
    /// Reverse the chid scheme (`CHID_BASE + 8 * index`). Only exactly these
    /// chids belong to a program slot: chids in between (41..47, ...) are not
    /// ours and must not be rounded down to a slot.
    pub const fn from_chid(chid: u32) -> Option<Self> {
        if chid < CHID_BASE as u32 {
            return None;
        }
        let index = chid - CHID_BASE as u32;
        if index % 8 != 0 || index / 8 >= COUNT as u32 {
            return None;
        }
        Self::new((index / 8) as u8)
    }
}

/// The lane a new program gets: the first one that serves nobody. Lanes are never
/// shared: every program lays out its own GPU addresses from the same start, so two in
/// one address space map over each other (x17 v621: Doom started beside Fernbank, page
/// fault every time). `loads[i]` is None for a lane that is dead or was never opened.
pub fn lane_for_new(loads: &[Option<usize>]) -> Option<usize> {
    loads.iter().position(|load| *load == Some(0))
}

/// Clients allowed to own an ordinary (non-golden) GR channel VAS.
pub fn is_ordinary_client(client: u32) -> bool {
    client == crate::rm_tree::CHILD_CLIENT || ProgramSlot::from_client(client).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_program_gets_an_empty_live_lane_and_never_shares() {
        assert_eq!(lane_for_new(&[Some(0), Some(0), Some(0)]), Some(0));
        assert_eq!(lane_for_new(&[Some(1), Some(0), Some(0)]), Some(1));
        assert_eq!(lane_for_new(&[Some(1), Some(1), Some(1)]), None);
        // A faulted lane is never handed out, however empty it is.
        assert_eq!(lane_for_new(&[Some(1), None, Some(0)]), Some(2));
        assert_eq!(lane_for_new(&[None, None]), None);
    }
    use crate::rm_tree::{CHILD_CLIENT, FRESH_CLIENT};

    #[test]
    fn program_identities_never_meet_boot_golden_or_fixture() {
        for i in 0..COUNT {
            let slot = ProgramSlot::new(i).unwrap();
            assert!(![rm::CLIENT, FRESH_CLIENT, CHILD_CLIENT].contains(&slot.client()));
            assert_eq!(slot.chid() % 8, 0);
            assert_ne!(slot.chid() / 8, 32 / 8);
            assert_eq!(ProgramSlot::from_client(slot.client()), Some(slot));
            assert_eq!(ProgramSlot::from_chid(slot.chid() as u32), Some(slot));
            assert!(is_ordinary_client(slot.client()));
            for j in 0..i {
                let other = ProgramSlot::new(j).unwrap();
                assert_ne!(slot.client(), other.client());
                assert_ne!(slot.chid() / 8, other.chid() / 8);
                assert_ne!(slot.channel_handle(), other.channel_handle());
            }
        }
        assert_eq!(ProgramSlot::new(COUNT), None);
        assert_eq!(ProgramSlot::from_client(CLIENT_BASE + COUNT as u32), None);
        assert_eq!(ProgramSlot::from_chid(40), Some(ProgramSlot::new(0).unwrap()));
        assert_eq!(ProgramSlot::from_chid(48), Some(ProgramSlot::new(1).unwrap()));
        assert_eq!(ProgramSlot::from_chid(96), Some(ProgramSlot::new(7).unwrap()));
        assert_eq!(ProgramSlot::from_chid(104), None);
        // Off-stride chids, the empty error-log chid and low boot chids are
        // not program slots and must fall through to the global path.
        for chid in [0u32, 32, 39, 41, 42, 47, 49, 97, 0xffff_ffff] {
            assert_eq!(ProgramSlot::from_chid(chid), None, "chid {chid}");
        }
        assert!(is_ordinary_client(CHILD_CLIENT));
        assert!(!is_ordinary_client(FRESH_CLIENT));
        assert!(!is_ordinary_client(rm::CLIENT));
    }
}
