//! Moonshot 4: object-backed read-only VAS mapping on the real SexFS object
//! layer (host model, RAM device).  The mapping policy lives in sexfs and can
//! be moved to a real page-table writer without changing its invariants.
use sexfs::object::{self, ObjectError};
use sexfs::object_map::{MapError, ObjectMapper, PAGE_BYTES};
use sexfs::{Device, Fs, Memory, Slot, BLOCK};
use std::cell::RefCell;
use std::rc::Rc;

#[derive(Clone)]
struct Disk(Rc<RefCell<Vec<[u8; BLOCK]>>>);
impl Device for Disk {
    fn blocks(&self) -> u64 {
        self.0.borrow().len() as u64
    }
    fn read(&mut self, block: u64, out: &mut [u8; BLOCK]) -> Result<(), ()> {
        *out = self.0.borrow()[block as usize];
        Ok(())
    }
    fn write(&mut self, block: u64, data: &[u8; BLOCK]) -> Result<(), ()> {
        self.0.borrow_mut()[block as usize] = *data;
        Ok(())
    }
    fn flush(&mut self) -> Result<(), ()> {
        Ok(())
    }
}

struct Mem {
    cache: Vec<[u8; BLOCK]>,
    slots: Vec<Slot>,
    used: Vec<u64>,
    pending: Vec<u64>,
    scratch: [u8; BLOCK],
}
impl Mem {
    fn new() -> Self {
        Self {
            cache: vec![[0; BLOCK]; 64],
            slots: vec![Slot::EMPTY; 64],
            used: vec![0; 128],
            pending: vec![0; 128],
            scratch: [0; BLOCK],
        }
    }
    fn get(&mut self) -> Memory<'_> {
        Memory {
            cache: &mut self.cache,
            slots: &mut self.slots,
            used: &mut self.used,
            pending: &mut self.pending,
            scratch: &mut self.scratch,
        }
    }
}
fn fresh<'a>(disk: &Disk, mem: &'a mut Mem) -> Fs<'a, Disk> {
    let mut fs = Fs::format(disk.clone(), mem.get()).unwrap();
    fs.mkdir(b"/Docs", 1).unwrap();
    fs.commit().unwrap();
    fs
}
fn pattern(len: usize, salt: u8) -> Vec<u8> {
    (0..len)
        .map(|i| (i * 37 + salt as usize * 11) as u8)
        .collect()
}
fn write_object(fs: &mut Fs<'_, Disk>, name: &[u8], data: &[u8]) -> (u64, u64) {
    let mut h = object::create(fs, name, 4, 1).unwrap();
    object::write(fs, &mut h, 0, data, 2).unwrap();
    let id = h.id;
    let gen = h.content_generation;
    (id, gen)
}
fn seal_object(fs: &mut Fs<'_, Disk>, id: u64) {
    let h = object::open(fs, id, object::RIGHT_READ | object::RIGHT_WRITE).unwrap();
    object::seal(fs, &h).unwrap();
}

#[test]
fn two_page_mapping_serves_verified_bytes_and_writes_fault() {
    let disk = Disk(Rc::new(RefCell::new(vec![[0; BLOCK]; 4096])));
    let mut mem = Mem::new();
    let mut fs = fresh(&disk, &mut mem);
    let data = pattern(2 * BLOCK, 3);
    let (id, gen) = write_object(&mut fs, b"/Docs/img", &data);
    seal_object(&mut fs, id);
    let h = object::open(&mut fs, id, object::RIGHT_READ).unwrap();
    assert_eq!(h.content_generation, gen);

    let base = 0x4000_0000u64;
    let mut maps = ObjectMapper::new();
    let m = maps.map_object(&mut fs, &h, base).unwrap();
    assert_eq!(
        (m.va, m.bytes, m.pages, m.content_generation),
        (base, 2 * PAGE_BYTES, 2, gen)
    );

    let mut got = vec![0u8; data.len()];
    assert_eq!(maps.read_va(base, &mut got), Ok(data.len()));
    assert_eq!(got, data);
    let mut part = [0u8; 13];
    assert_eq!(maps.read_map(m.id, 4090, &mut part), Ok(13));
    assert_eq!(&part[..6], &data[4090..4096]);
    assert_eq!(&part[6..], &data[4096..4103]);

    let pte = maps.pte(base).unwrap();
    assert!(pte.present && pte.user && !pte.writable && pte.nxe);
    assert_eq!(pte.valid_bytes as usize, BLOCK);
    assert_eq!(maps.pte(base + PAGE_BYTES).unwrap().frame, pte.frame + 1);
    assert_eq!(maps.write_va(base, b"x"), Err(MapError::ReadOnlyFault));
    let mut again = vec![0u8; data.len()];
    assert_eq!(maps.read_va(base, &mut again), Ok(data.len()));
    assert_eq!(
        again, data,
        "a faulting write must not alter the mapped page"
    );

    assert_eq!(maps.unmap(m.id), Ok(m));
    assert_eq!(maps.frames_in_use(), 0);
    assert_eq!(maps.pte(base), None);
    assert_eq!(maps.read_va(base, &mut again), Err(MapError::NotMapped));
    assert_eq!(maps.unmap(m.id), Err(MapError::NotMapped));
}

#[test]
fn two_mappings_share_frames_and_a_partial_tail_page_is_verified() {
    let disk = Disk(Rc::new(RefCell::new(vec![[0; BLOCK]; 4096])));
    let mut mem = Mem::new();
    let mut fs = fresh(&disk, &mut mem);
    let data = pattern(2 * BLOCK + 123, 7);
    let (id, _) = write_object(&mut fs, b"/Docs/tail", &data);
    seal_object(&mut fs, id);
    let h = object::open(&mut fs, id, object::RIGHT_READ).unwrap();

    let a = 0x4000_0000u64;
    let b = 0x5000_0000u64;
    let mut maps = ObjectMapper::new();
    let ma = maps.map_object(&mut fs, &h, a).unwrap();
    let tail_len = data.len() as u64 - PAGE_BYTES;
    let mb = maps
        .map_range(&mut fs, &h, PAGE_BYTES, tail_len, b)
        .unwrap();
    assert_eq!((ma.pages, ma.bytes), (3, data.len() as u64));
    assert_eq!((mb.pages, mb.bytes), (2, tail_len));
    assert_eq!(
        maps.pte(a + PAGE_BYTES).unwrap().frame,
        maps.pte(b).unwrap().frame
    );
    assert_eq!(
        maps.pte(a + 2 * PAGE_BYTES).unwrap().frame,
        maps.pte(b + PAGE_BYTES).unwrap().frame
    );
    assert_eq!(maps.pte(a + 2 * PAGE_BYTES).unwrap().valid_bytes, 123);
    assert_eq!(maps.frame_refs(maps.pte(a).unwrap().frame), Some(1));
    assert_eq!(
        maps.frame_refs(maps.pte(a + PAGE_BYTES).unwrap().frame),
        Some(2)
    );
    assert_eq!(maps.frames_in_use(), 3);

    let mut tail = vec![0u8; data.len() - BLOCK as usize];
    assert_eq!(maps.read_va(b, &mut tail), Ok(tail.len()));
    assert_eq!(tail, &data[BLOCK..]);
    // Padded bytes are not visible through a read: the PTE has a 123-byte
    // valid tail but the mapping's readable byte range ends at `tail_len`.
    let mut over = [0xAAu8; 1];
    assert_eq!(maps.read_va(b + 2 * PAGE_BYTES - 1, &mut over), Ok(0));
    assert_eq!(over[0], 0xAA);
    assert_eq!(
        maps.read_map(mb.id, 2 * PAGE_BYTES as u64, &mut over),
        Ok(0)
    );

    assert_eq!(maps.unmap(ma.id), Ok(ma));
    assert_eq!(
        maps.frames_in_use(),
        2,
        "B still holds the two shared pages"
    );
    assert_eq!(maps.frame_refs(maps.pte(b).unwrap().frame), Some(1));
    let mut after = vec![0u8; tail.len()];
    assert_eq!(maps.read_va(b, &mut after), Ok(after.len()));
    assert_eq!(after, tail);
    assert_eq!(maps.unmap(mb.id), Ok(mb));
    assert_eq!(maps.frames_in_use(), 0);
}

#[test]
fn generation_change_invalidates_the_mapping_until_explicit_remap() {
    let disk = Disk(Rc::new(RefCell::new(vec![[0; BLOCK]; 4096])));
    let mut mem = Mem::new();
    let mut fs = fresh(&disk, &mut mem);
    let first = pattern(2 * BLOCK, 1);
    let (id, _) = write_object(&mut fs, b"/Docs/changing", &first);
    let old = object::open(&mut fs, id, object::RIGHT_READ).unwrap();
    let base = 0x4000_0000u64;
    let mut maps = ObjectMapper::new();
    let m = maps.map_object(&mut fs, &old, base).unwrap();
    assert_eq!(maps.validate(&mut fs), 0);

    let mut h = object::open(&mut fs, id, object::RIGHT_READ | object::RIGHT_WRITE).unwrap();
    let second = pattern(2 * BLOCK, 9);
    object::write(&mut fs, &mut h, 0, &second, 3).unwrap();
    assert_eq!(maps.validate(&mut fs), 1);
    assert_eq!(maps.is_stale(m.id), Some(true));
    let mut buf = [0u8; 8];
    assert_eq!(maps.read_va(base, &mut buf), Err(MapError::Stale));
    assert_eq!(maps.pte(base), None);
    assert_eq!(maps.write_va(base, b"x"), Err(MapError::Stale));
    assert_eq!(maps.unmap(m.id), Ok(m));
    assert_eq!(maps.frames_in_use(), 0);

    // The old handle is Stale, so it cannot be used to map the new generation.
    assert_eq!(
        maps.map_object(&mut fs, &old, base),
        Err(MapError::Object(ObjectError::Stale))
    );
    let fresh_m = maps.map_object(&mut fs, &h, base).unwrap();
    let mut got = vec![0u8; second.len()];
    assert_eq!(maps.read_va(base, &mut got), Ok(got.len()));
    assert_eq!(got, second);
    assert_eq!(maps.unmap(fresh_m.id), Ok(fresh_m));
    assert_eq!(maps.frames_in_use(), 0);
}

#[test]
fn rights_epoch_stales_mapping_and_write_only_handle_cannot_map() {
    let disk = Disk(Rc::new(RefCell::new(vec![[0; BLOCK]; 4096])));
    let mut mem = Mem::new();
    let mut fs = fresh(&disk, &mut mem);
    let data = pattern(2 * BLOCK, 5);
    let (id, _) = write_object(&mut fs, b"/Docs/rights", &data);
    seal_object(&mut fs, id);
    let ro = object::open(&mut fs, id, object::RIGHT_READ).unwrap();
    let mut rw = object::open(&mut fs, id, object::RIGHT_READ | object::RIGHT_WRITE).unwrap();
    let base = 0x4000_0000u64;
    let mut maps = ObjectMapper::new();
    let m = maps.map_object(&mut fs, &ro, base).unwrap();
    object::bump_rights(&mut fs, &mut rw).unwrap();
    assert_eq!(maps.validate(&mut fs), 1);
    assert_eq!(maps.read_va(base, &mut [0u8; 1]), Err(MapError::Stale));
    assert_eq!(maps.unmap(m.id), Ok(m));

    let wo = object::open(&mut fs, id, object::RIGHT_WRITE).unwrap();
    assert_eq!(
        maps.map_object(&mut fs, &wo, base),
        Err(MapError::Object(ObjectError::Denied))
    );
    assert_eq!(maps.frames_in_use(), 0);
}

#[test]
fn alignment_bounds_overlap_and_absent_mapping_are_refused_without_allocating() {
    let disk = Disk(Rc::new(RefCell::new(vec![[0; BLOCK]; 4096])));
    let mut mem = Mem::new();
    let mut fs = fresh(&disk, &mut mem);
    let data = pattern(2 * BLOCK, 2);
    let (id, _) = write_object(&mut fs, b"/Docs/range", &data);
    seal_object(&mut fs, id);
    let h = object::open(&mut fs, id, object::RIGHT_READ).unwrap();
    let base = 0x4000_0000u64;
    let mut maps = ObjectMapper::new();
    assert_eq!(
        maps.map_range(&mut fs, &h, 1, PAGE_BYTES, base),
        Err(MapError::Unaligned)
    );
    assert_eq!(
        maps.map_range(&mut fs, &h, 0, 0, base),
        Err(MapError::EmptyRange)
    );
    assert_eq!(
        maps.map_range(&mut fs, &h, 0, 2 * PAGE_BYTES + 1, base),
        Err(MapError::OutOfRange)
    );
    assert_eq!(
        maps.map_range(&mut fs, &h, 0, PAGE_BYTES, base + 1),
        Err(MapError::Unaligned)
    );
    let m = maps.map_object(&mut fs, &h, base).unwrap();
    assert_eq!(
        maps.map_object(&mut fs, &h, base),
        Err(MapError::AddressOverlap)
    );
    assert_eq!(
        maps.map_range(&mut fs, &h, PAGE_BYTES, PAGE_BYTES, base + PAGE_BYTES),
        Err(MapError::AddressOverlap)
    );
    assert_eq!(maps.frame_refs(maps.pte(base).unwrap().frame), Some(1));
    assert_eq!(maps.frames_in_use(), 2);
    assert_eq!(
        maps.read_va(0x6000_0000, &mut [0u8; 1]),
        Err(MapError::NotMapped)
    );
    assert_eq!(maps.write_va(0x6000_0000, b"x"), Err(MapError::NotMapped));
    assert_eq!(maps.unmap(m.id), Ok(m));
    assert_eq!(maps.frames_in_use(), 0);
}

#[test]
fn a_digest_mismatch_aborts_without_pinning_any_frame() {
    let disk = Disk(Rc::new(RefCell::new(vec![[0; BLOCK]; 4096])));
    let mut mem = Mem::new();
    let mut fs = fresh(&disk, &mut mem);
    let data = pattern(2 * BLOCK, 4);
    let (id, _) = write_object(&mut fs, b"/Docs/bypass", &data);
    seal_object(&mut fs, id);
    let h = object::open(&mut fs, id, object::RIGHT_READ).unwrap();
    // Deliberate bypass: raw Fs::write changes bytes without updating the
    // typed object's page digest or generation.  Mapping must refuse.
    let changed = pattern(2 * BLOCK, 8);
    fs.write(id, 0, &changed, 5).unwrap();
    let mut maps = ObjectMapper::new();
    assert_eq!(
        maps.map_object(&mut fs, &h, 0x4000_0000),
        Err(MapError::DigestMismatch)
    );
    assert_eq!(maps.frames_in_use(), 0);
    assert_eq!(maps.pte(0x4000_0000), None);
}
