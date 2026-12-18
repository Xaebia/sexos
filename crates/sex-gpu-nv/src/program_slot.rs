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
}

/// Clients allowed to own an ordinary (non-golden) GR channel VAS.
pub fn is_ordinary_client(client: u32) -> bool {
    client == crate::rm_tree::CHILD_CLIENT || ProgramSlot::from_client(client).is_some()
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
        assert!(is_ordinary_client(CHILD_CLIENT));
        assert!(!is_ordinary_client(FRESH_CLIENT));
        assert!(!is_ordinary_client(rm::CLIENT));
    }
}
