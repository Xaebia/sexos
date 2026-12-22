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

/// Clients allowed to own an ordinary (non-golden) GR channel VAS.
pub fn is_ordinary_client(client: u32) -> bool {
    client == crate::rm_tree::CHILD_CLIENT || ProgramSlot::from_client(client).is_some()
}

/// The lane for one call. `clients[i]` is lane `i`'s client count, or None if it
/// cannot serve. A program stays on its own lane, an Open takes the live lane with
/// the fewest clients, and a stranger's other calls go to any live lane, which
/// answers STALE.
pub fn pick_lane(clients: &[Option<usize>], own: Option<usize>) -> Option<usize> {
    own.or_else(|| (0..clients.len()).filter(|&i| clients[i].is_some()).min_by_key(|&i| clients[i]))
}

#[cfg(test)]
mod tests {
    use super::*;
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

    #[test]
    fn programs_keep_their_lane_and_newcomers_take_the_emptiest_live_one() {
        assert_eq!(pick_lane(&[Some(0), Some(0)], None), Some(0));
        assert_eq!(pick_lane(&[Some(1), Some(0)], None), Some(1));
        assert_eq!(pick_lane(&[Some(1), Some(1)], Some(1)), Some(1));
        assert_eq!(pick_lane(&[None, Some(3)], None), Some(1));
        assert_eq!(pick_lane(&[None, None], None), None);
        // One lane serves several programs, as it always has.
        assert_eq!(pick_lane(&[Some(1), None], None), Some(0));
    }
}
