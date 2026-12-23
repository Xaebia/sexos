// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Which programs' memory the desktop's lane can read, and where.
use core::ops::Range;
use crate::vas_map::Pin;

const PAGE: u64 = 4096;
/// A few swapchain images for each of a few windows.
const MAX: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Share {
    pub pd: u32,
    pub object: u64,
    pub va: u64,
    pub bytes: u64,
}

pub struct Shares {
    list: [Option<(u64, Share)>; MAX],
    last: u64,
}

/// The device or video memory addresses of `bytes` from `offset` on, whole pages only.
pub fn part_of(pin: &Pin, offset: u64, bytes: u64) -> Option<Range<u64>> {
    let end = offset.checked_add(bytes)?;
    (bytes != 0 && offset % PAGE == 0 && bytes % PAGE == 0 && end <= pin.pages.checked_mul(PAGE)?)
        .then(|| pin.device_address + offset..pin.device_address + end)
}

impl Shares {
    pub const fn new() -> Self {
        Self { list: [None; MAX], last: 0 }
    }

    /// Refuses a full list and an address range another share already uses.
    pub fn room_for(&self, new: &Share) -> Result<(), &'static str> {
        let end = new.va.checked_add(new.bytes).ok_or("range")?;
        if new.va % PAGE != 0 {
            return Err("range");
        }
        if self.list.iter().flatten().any(|(_, s)| new.va < s.va + s.bytes && s.va < end) {
            return Err("address_in_use");
        }
        if self.list.iter().all(Option::is_some) { Err("full") } else { Ok(()) }
    }

    /// Call after [`Self::room_for`]. A number is never used twice.
    pub fn add(&mut self, share: Share) -> u64 {
        self.last += 1;
        if let Some(free) = self.list.iter_mut().find(|s| s.is_none()) {
            *free = Some((self.last, share));
        }
        self.last
    }

    pub fn has(&self, id: u64) -> bool {
        self.list.iter().flatten().any(|(have, _)| *have == id)
    }

    pub fn take(&mut self, id: u64) -> Option<Share> {
        self.list.iter_mut().find_map(|s| s.take_if(|(have, _)| *have == id)).map(|(_, share)| share)
    }

    /// The next share of `pd`, of one object or of any.
    pub fn take_of(&mut self, pd: u32, object: Option<u64>) -> Option<Share> {
        self.list.iter_mut()
            .find_map(|s| s.take_if(|(_, share)| share.pd == pd && object.is_none_or(|o| o == share.object)))
            .map(|(_, share)| share)
    }

    pub fn clear(&mut self) {
        self.list = [None; MAX];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn share(pd: u32, object: u64, va: u64) -> Share {
        Share { pd, object, va, bytes: 2 * PAGE }
    }

    #[test]
    fn a_share_ends_with_its_object_or_its_program() {
        let mut shares = Shares::new();
        let a = shares.add(share(41, 1, 0x10000));
        let b = shares.add(share(41, 2, 0x20000));
        let c = shares.add(share(42, 1, 0x30000));
        assert_eq!(shares.take_of(41, Some(1)).unwrap().va, 0x10000);
        assert!(shares.take_of(41, Some(1)).is_none() && !shares.has(a) && shares.has(b) && shares.has(c));
        assert_eq!(shares.take_of(41, None).unwrap().object, 2);
        assert!(shares.take_of(41, None).is_none() && shares.has(c));
        assert!(shares.take(c).is_some() && shares.take(c).is_none());
        // Numbers are not used again.
        assert!(![a, b, c].contains(&shares.add(share(43, 1, 0x10000))));
    }

    #[test]
    fn addresses_do_not_overlap_and_the_list_has_an_end() {
        let mut shares = Shares::new();
        for k in 0..MAX as u64 {
            assert_eq!(shares.room_for(&share(41, k, k * 2 * PAGE)), Ok(()));
            shares.add(share(41, k, k * 2 * PAGE));
        }
        assert_eq!(shares.room_for(&share(41, 99, PAGE)), Err("address_in_use"));
        assert_eq!(shares.room_for(&share(41, 99, 1 << 30)), Err("full"));
        assert_eq!(shares.room_for(&share(41, 99, 1)), Err("range"));
    }

    #[test]
    fn only_whole_pages_inside_the_object() {
        let pin = Pin { caller: 41, object: 1, device_address: 0x5000_0000, pages: 4, bound_pages: 0, is_vram: true, address: 0 };
        assert_eq!(part_of(&pin, PAGE, 3 * PAGE), Some(0x5000_1000..0x5000_4000));
        for (offset, bytes) in [(PAGE, 4 * PAGE), (0, 0), (1, PAGE), (0, 5), (u64::MAX & !0xfff, 2 * PAGE)] {
            assert_eq!(part_of(&pin, offset, bytes), None);
        }
    }
}
