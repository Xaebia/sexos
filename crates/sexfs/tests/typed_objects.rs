//! Moonshot 3: typed persistent object records over the real COW SexFS.
//!
//! These are host tests on a RAM device.  They exercise the actual B+tree
//! record path, page digests and block sharing; no device/daemon is involved.
use sex_pkg::blake3_cas::Blake3Hasher;
use sexfs::object::{self, ObjectError, ObjectHandle, OBJECT_SCHEMA, RIGHT_READ, RIGHT_WRITE};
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

fn page_hash(kind: u16, page: u64, bytes: &[u8]) -> [u8; 32] {
    let mut h = Blake3Hasher::new();
    h.update(b"sexos.object.page.v1\0");
    h.update(&kind.to_le_bytes());
    h.update(&page.to_le_bytes());
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
    h.finalize().0
}

fn root_for(kind: u16, data: &[u8]) -> [u8; 32] {
    let pages = data.len().div_ceil(BLOCK);
    let mut h = Blake3Hasher::new();
    h.update(b"sexos.object.root.v1\0");
    h.update(&OBJECT_SCHEMA.to_le_bytes());
    h.update(&kind.to_le_bytes());
    h.update(&(data.len() as u64).to_le_bytes());
    h.update(&(pages as u64).to_le_bytes());
    for (page, chunk) in data.chunks(BLOCK).enumerate() {
        h.update(&page_hash(kind, page as u64, chunk));
    }
    h.finalize().0
}

fn read_all(fs: &mut Fs<'_, Disk>, h: &ObjectHandle) -> Vec<u8> {
    let rec = object::record(fs, h.id).unwrap().unwrap();
    let mut out = vec![0u8; rec.size as usize];
    assert_eq!(object::read(fs, h, 0, &mut out), Ok(out.len()));
    out
}

/// A record survives commit/remount and its BLAKE3 root/page digests match
/// the bytes it names.  Also exercises an extra byte (partial last page).
#[test]
fn record_roundtrip_digests_and_remount() {
    let disk = Disk(Rc::new(RefCell::new(vec![[0; BLOCK]; 4096])));
    let mut mem = Mem::new();
    let mut fs = fresh(&disk, &mut mem);
    let data: Vec<u8> = (0..3 * BLOCK + 123).map(|i| (i * 37 + 11) as u8).collect();
    let mut h = object::create(&mut fs, b"/Docs/note", 4, 2).unwrap();
    assert_eq!(h.content_generation, 1);
    assert_eq!(object::write(&mut fs, &mut h, 0, &data, 3), Ok(data.len()));

    let rec = object::record(&mut fs, h.id).unwrap().unwrap();
    assert_eq!(rec.schema, OBJECT_SCHEMA);
    assert_eq!(rec.kind, 4);
    assert_eq!(rec.content_generation, h.content_generation);
    assert_eq!(rec.content_generation, 2);
    assert_eq!(rec.rights_generation, 1);
    assert_eq!(rec.size, data.len() as u64);
    assert_eq!(rec.page_count, 4);
    assert_eq!(rec.root, root_for(4, &data));
    for page in 0..rec.page_count {
        let lo = page as usize * BLOCK;
        let hi = (lo + BLOCK).min(data.len());
        assert_eq!(
            object::page_digest(&mut fs, h.id, rec.content_generation, page).unwrap(),
            page_hash(4, page, &data[lo..hi])
        );
    }
    assert_eq!(read_all(&mut fs, &h), data);
    fs.commit().unwrap();
    fs.verify().unwrap();
    drop(fs);

    let mut fs = Fs::mount(disk, mem.get()).unwrap();
    fs.verify().unwrap();
    assert_eq!(object::record(&mut fs, h.id).unwrap().unwrap(), rec);
    assert_eq!(read_all(&mut fs, &h), data);
    assert_eq!(
        object::page_digest(&mut fs, h.id, 2, 3).unwrap(),
        page_hash(4, 3, &data[3 * BLOCK..])
    );
    // A path is just a name: rename moves the name, not the object or its generation.
    fs.rename(b"/Docs/note", b"/Docs/moved").unwrap();
    fs.commit().unwrap();
    let by_path = object::open_path(&mut fs, b"/Docs/moved", RIGHT_READ).unwrap();
    assert_eq!(
        (by_path.id, by_path.content_generation),
        (h.id, h.content_generation)
    );
}

/// A content write bumps the generation and makes every old handle copy stale
/// (both read and write).  A rights bump is a separate epoch and also stales
/// old handles.  Sealing refuses writes but allows reads.
#[test]
fn generation_bumps_stale_handles_rights_and_seal() {
    let disk = Disk(Rc::new(RefCell::new(vec![[0; BLOCK]; 4096])));
    let mut mem = Mem::new();
    let mut fs = fresh(&disk, &mut mem);
    let mut h = object::create(&mut fs, b"/Docs/g", 4, 1).unwrap();
    let first = vec![0xA5u8; 2 * BLOCK];
    object::write(&mut fs, &mut h, 0, &first, 2).unwrap();
    let stale = h;
    let mut changed = first.clone();
    changed[BLOCK + 7] = 0x5A;
    object::write(&mut fs, &mut h, 0, &changed, 3).unwrap();
    assert_eq!(h.content_generation, 3);
    assert_eq!(
        object::record(&mut fs, h.id)
            .unwrap()
            .unwrap()
            .content_generation,
        3
    );
    let mut buf = [0u8; 8];
    assert_eq!(
        object::read(&mut fs, &stale, 0, &mut buf),
        Err(ObjectError::Stale)
    );
    assert_eq!(
        object::write(&mut fs, &mut stale.clone(), 0, b"x", 4),
        Err(ObjectError::Stale)
    );
    assert_eq!(read_all(&mut fs, &h), changed);
    assert_eq!(
        object::page_digest(&mut fs, h.id, 2, 0),
        Err(ObjectError::Stale)
    );

    // Rights bump: the owner's handle advances; copies of the old epoch are stale.
    let old_rights = h;
    object::bump_rights(&mut fs, &mut h).unwrap();
    assert_eq!(h.rights_generation, 2);
    assert_eq!(
        object::read(&mut fs, &old_rights, 0, &mut buf),
        Err(ObjectError::Stale)
    );
    assert_eq!(object::read(&mut fs, &h, 0, &mut buf), Ok(8));

    // Narrow open cannot write; then seal: reads continue, writes are Sealed.
    let ro = object::open(&mut fs, h.id, RIGHT_READ).unwrap();
    assert_eq!(
        object::write(&mut fs, &mut ro.clone(), 0, b"no", 5),
        Err(ObjectError::Denied)
    );
    object::seal(&mut fs, &h).unwrap();
    let rec = object::record(&mut fs, h.id).unwrap().unwrap();
    assert!(rec.sealed());
    assert_eq!(
        object::write(&mut fs, &mut h.clone(), 0, b"no", 6),
        Err(ObjectError::Sealed)
    );
    assert_eq!(object::read(&mut fs, &h, 0, &mut buf), Ok(8));
    assert_eq!(
        object::open(&mut fs, h.id, RIGHT_WRITE | RIGHT_READ)
            .unwrap()
            .rights_generation,
        2
    );
}

/// Version save copies the old bytes to a sealed version inode, replaces the
/// original inode, shares unchanged blocks with the version, and bumps the
/// original object's generation.  Both snapshots survive remount.
#[test]
fn version_save_shares_unchanged_blocks_and_reads_back() {
    let disk = Disk(Rc::new(RefCell::new(vec![[0; BLOCK]; 4096])));
    let mut mem = Mem::new();
    let mut fs = fresh(&disk, &mut mem);
    let data: Vec<u8> = (0..64 * BLOCK).map(|i| (i * 29 + 3) as u8).collect();
    let mut h = object::create(&mut fs, b"/Docs/doc", 4, 10).unwrap();
    object::write(&mut fs, &mut h, 0, &data, 11).unwrap();
    let old_rec = object::record(&mut fs, h.id).unwrap().unwrap();
    let old_gen = h.content_generation;
    let mut next = data.clone();
    next[5 * BLOCK + 17] ^= 0xFF; // exactly one of 64 blocks changes
    let saved = object::save_version(&mut fs, &mut h, b"/Docs/version-1", &next, 12).unwrap();
    assert_eq!(
        saved.shared_blocks, 63,
        "only the changed block may fail to share"
    );
    assert_eq!(h.content_generation, old_gen + 1);
    assert_eq!(saved.version.content_generation, old_gen);
    let vrec = object::record(&mut fs, saved.version.id).unwrap().unwrap();
    assert!(vrec.sealed());
    assert_eq!(vrec.root, old_rec.root);
    assert_eq!(vrec.content_generation, old_gen);
    assert_eq!(read_all(&mut fs, &saved.version), data);
    assert_eq!(read_all(&mut fs, &h), next);
    let new_rec = object::record(&mut fs, h.id).unwrap().unwrap();
    assert_eq!(new_rec.root, root_for(4, &next));
    assert_ne!(new_rec.root, old_rec.root);
    assert_eq!(
        object::page_digest(&mut fs, h.id, h.content_generation, 5).unwrap(),
        page_hash(4, 5, &next[5 * BLOCK..6 * BLOCK])
    );
    fs.commit().unwrap();
    fs.verify().unwrap();
    drop(fs);

    let mut fs = Fs::mount(disk, mem.get()).unwrap();
    fs.verify().unwrap();
    assert_eq!(read_all(&mut fs, &h), next);
    assert_eq!(read_all(&mut fs, &saved.version), data);
    assert_eq!(
        object::record(&mut fs, saved.version.id).unwrap().unwrap(),
        vrec
    );

    // Removing the original typed file must drop its records too.
    fs.remove_path(b"/Docs/doc").unwrap();
    fs.commit().unwrap();
    assert_eq!(object::record(&mut fs, h.id).unwrap(), None);
}
