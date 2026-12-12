//! A disk written by a newer sexfs (a higher format number in a sound superblock) is
//! reported as `TooNew`: never mounted, repaired or formatted by this one.
use sexfs::{checksum, Device, Error, Fs, Memory, Slot, BLOCK, READS_UP_TO};
use std::cell::RefCell;
use std::rc::Rc;

#[derive(Clone)]
struct Disk(Rc<RefCell<Vec<[u8; BLOCK]>>>);
impl Device for Disk {
    fn blocks(&self) -> u64 { self.0.borrow().len() as u64 }
    fn read(&mut self, block: u64, out: &mut [u8; BLOCK]) -> Result<(), ()> { *out = self.0.borrow()[block as usize]; Ok(()) }
    fn write(&mut self, block: u64, data: &[u8; BLOCK]) -> Result<(), ()> { self.0.borrow_mut()[block as usize] = *data; Ok(()) }
    fn flush(&mut self) -> Result<(), ()> { Ok(()) }
}

/// Rewrites both superblocks as format `version`, checksums kept sound.
fn bump(disk: &Disk, version: u64) {
    for s in 0..2 {
        let mut d = disk.0.borrow_mut();
        let b = &mut d[s];
        if b[..8] == [0; 8] { continue; }
        b[8..16].copy_from_slice(&version.to_le_bytes());
        let c = checksum(&b[..56]);
        b[56..64].copy_from_slice(&c.to_le_bytes());
    }
}

#[test]
fn newer_format_is_too_new_and_left_alone() {
    let disk = Disk(Rc::new(RefCell::new(vec![[0; BLOCK]; 1024])));
    {
        let (mut cache, mut slots, mut used, mut pending, mut scratch) = ([[0; BLOCK]; 16], [Slot::EMPTY; 16], [0; 16], [0; 16], [0; BLOCK]);
        let memory = Memory { cache: &mut cache, slots: &mut slots, used: &mut used, pending: &mut pending, scratch: &mut scratch };
        let mut fs = Fs::format(disk.clone(), memory).unwrap();
        fs.mkdir(b"/data", 0).unwrap();
        fs.commit().unwrap();
    }
    bump(&disk, READS_UP_TO as u64 + 1);
    let before = disk.0.borrow().clone();

    let (mut cache, mut slots, mut used, mut pending, mut scratch) = ([[0; BLOCK]; 16], [Slot::EMPTY; 16], [0; 16], [0; 16], [0; BLOCK]);
    let memory = Memory { cache: &mut cache, slots: &mut slots, used: &mut used, pending: &mut pending, scratch: &mut scratch };
    assert_eq!(Fs::mount(disk.clone(), memory).err(), Some(Error::TooNew));

    #[cfg(feature = "repair")]
    {
        let (mut cache, mut slots, mut used, mut pending, mut scratch) = ([[0; BLOCK]; 16], [Slot::EMPTY; 16], [0; 16], [0; 16], [0; BLOCK]);
        let memory = Memory { cache: &mut cache, slots: &mut slots, used: &mut used, pending: &mut pending, scratch: &mut scratch };
        assert_eq!(sexfs::check::repair(disk.clone(), memory, false).err(), Some(Error::TooNew));
    }

    assert!(*disk.0.borrow() == before, "nothing may be written to a newer disk");
}
