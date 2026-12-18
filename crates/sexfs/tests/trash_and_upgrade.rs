//! Rule 1 upgraded-machine /store + legacy Trash/.info + search.idx v1 fixture test,
//! and Trash empty space-reclamation test on real copy-on-write `sexfs::Fs`.

use loom_core::trash::{empty_trash, list_trash, move_to_trash, restore_from_trash, FsEntry, TrashError, TrashFs};
use sexfs::{Device, Fs, Kind, Memory, Slot, BLOCK, NAME_MAX};
use std::cell::RefCell;
use std::rc::Rc;
use voyeur::trigram::TrigramIndex;

#[derive(Clone)]
struct MemDisk(Rc<RefCell<Vec<[u8; BLOCK]>>>);
impl Device for MemDisk {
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

struct SexFsTrash<'a, 'm>(&'a mut Fs<'m, MemDisk>);

fn map_err(e: sexfs::Error) -> TrashError {
    match e {
        sexfs::Error::NotFound => TrashError::NotFound,
        sexfs::Error::Exists => TrashError::AlreadyExists,
        sexfs::Error::Name | sexfs::Error::IsDir | sexfs::Error::NotDir => TrashError::InvalidPath,
        sexfs::Error::NoSpace => TrashError::NoSpace,
        _ => TrashError::Io,
    }
}

impl TrashFs for SexFsTrash<'_, '_> {
    fn exists(&mut self, path: &[u8]) -> bool {
        self.0.open(path).is_ok()
    }
    fn stat_size_dir(&mut self, path: &[u8]) -> Result<(u64, bool), TrashError> {
        let st = self.0.open(path).map_err(map_err)?;
        Ok((st.size, st.kind == Kind::Dir))
    }
    fn list(&mut self, dir: &[u8]) -> Result<Vec<FsEntry>, TrashError> {
        let st = self.0.open(dir).map_err(map_err)?;
        if st.kind != Kind::Dir {
            return Err(TrashError::InvalidPath);
        }
        let mut out = Vec::new();
        let mut cursor = 0u64;
        let mut buf = [0u8; NAME_MAX];
        while let Some((len, kind, inode, next)) = self.0.read_dir(st.id, cursor, &mut buf).map_err(map_err)? {
            cursor = next;
            let name = buf[..len].to_vec();
            let size = if kind == Kind::File {
                let mut child_path = dir.to_vec();
                if child_path.last() != Some(&b'/') {
                    child_path.push(b'/');
                }
                child_path.extend_from_slice(&name);
                self.0.open(&child_path).map(|s| s.size).unwrap_or(0)
            } else {
                0
            };
            let _ = inode;
            out.push(FsEntry {
                name,
                dir: kind == Kind::Dir,
                size,
            });
        }
        Ok(out)
    }
    fn mkdir(&mut self, dir: &[u8]) -> Result<(), TrashError> {
        self.0.mkdir(dir, 0).map(|_| ()).map_err(map_err)
    }
    fn read_all(&mut self, path: &[u8], max_bytes: usize) -> Result<Vec<u8>, TrashError> {
        let st = self.0.open(path).map_err(map_err)?;
        let cap = (st.size as usize).min(max_bytes);
        let mut buf = vec![0u8; cap];
        let mut done = 0;
        while done < cap {
            let n = self.0.read(st.id, done as u64, &mut buf[done..]).map_err(map_err)?;
            if n == 0 {
                break;
            }
            done += n;
        }
        buf.truncate(done);
        Ok(buf)
    }
    fn write_all(&mut self, path: &[u8], data: &[u8]) -> Result<(), TrashError> {
        if let Ok(st) = self.0.open(path) {
            self.0.write(st.id, 0, data, 0).map_err(map_err)?;
        } else {
            let id = self.0.create(path, 0).map_err(map_err)?;
            self.0.write(id, 0, data, 0).map_err(map_err)?;
        }
        Ok(())
    }
    fn rename(&mut self, from: &[u8], to: &[u8]) -> Result<(), TrashError> {
        self.0.rename(from, to).map_err(map_err)
    }
    fn remove(&mut self, path: &[u8]) -> Result<(), TrashError> {
        self.0.remove_path(path).map_err(map_err)
    }
    fn sync(&mut self) -> Result<(), TrashError> {
        self.0.commit().map_err(map_err)
    }
}

fn read_file(fs: &mut Fs<'_, MemDisk>, path: &[u8]) -> Vec<u8> {
    let st = fs.open(path).expect("file exists");
    let mut b = vec![0u8; st.size as usize];
    let mut done = 0;
    while done < b.len() {
        let n = fs.read(st.id, done as u64, &mut b[done..]).unwrap();
        if n == 0 {
            break;
        }
        done += n;
    }
    b
}

#[test]
fn upgraded_store_legacy_trash_and_search_idx_open_cleanly_and_empty_reclaims_space() {
    let disk = MemDisk(Rc::new(RefCell::new(vec![[0u8; BLOCK]; 2048])));
    let (mut cache, mut slots, mut used, mut pending, mut scratch) =
        ([[0; BLOCK]; 32], [Slot::EMPTY; 32], [0; 32], [0; 32], [0; BLOCK]);

    // Phase 1: Simulate pre-MW5 upgraded machine state on disk.
    {
        let mem = Memory {
            cache: &mut cache,
            slots: &mut slots,
            used: &mut used,
            pending: &mut pending,
            scratch: &mut scratch,
        };
        let mut fs = Fs::format(disk.clone(), mem).unwrap();
        fs.mkdir(b"/store", 0).unwrap();
        let pkg = fs.create(b"/store/manifest.v1", 0).unwrap();
        fs.write(pkg, 0, b"installed=loom,vellum,gaze\n", 0).unwrap();

        fs.mkdir(b"/documents", 0).unwrap();
        let doc = fs.create(b"/documents/report.txt", 0).unwrap();
        fs.write(doc, 0, b"Quarterly storage audit note\n", 0).unwrap();

        // Legacy pre-MW5 Trash layout: `/.Trash/<item>` + `/.Trash/.info/<item>`
        fs.mkdir(b"/.Trash", 0).unwrap();
        fs.mkdir(b"/.Trash/.info", 0).unwrap();
        let old = fs.create(b"/.Trash/old-memo.txt", 0).unwrap();
        fs.write(old, 0, b"legacy trashed memo", 0).unwrap();
        let old_info = fs.create(b"/.Trash/.info/old-memo.txt", 0).unwrap();
        fs.write(old_info, 0, b"/documents/old-memo.txt", 0).unwrap();

        // Legacy pre-MW5 `search.idx` v1 format (`F\t<size>\t<mtime>\t<path>\nW word...\n`)
        let idx_v1 = b"F\t29\t1000\t/documents/report.txt\nW quarterly storage audit note\n";
        let idx_id = fs.create(b"/documents/.search.idx", 0).unwrap();
        fs.write(idx_id, 0, idx_v1, 0).unwrap();

        fs.commit().unwrap();
    }

    // Phase 2: Re-open as MW5 Loom on the upgraded machine.
    let (mut cache2, mut slots2, mut used2, mut pending2, mut scratch2) =
        ([[0; BLOCK]; 32], [Slot::EMPTY; 32], [0; 32], [0; 32], [0; BLOCK]);
    let mem2 = Memory {
        cache: &mut cache2,
        slots: &mut slots2,
        used: &mut used2,
        pending: &mut pending2,
        scratch: &mut scratch2,
    };
    let mut fs = Fs::mount(disk, mem2).unwrap();

    // Existing `/store` and user documents open intact with zero data loss.
    assert_eq!(read_file(&mut fs, b"/store/manifest.v1"), b"installed=loom,vellum,gaze\n");
    assert_eq!(read_file(&mut fs, b"/documents/report.txt"), b"Quarterly storage audit note\n");

    // Legacy `search.idx` v1 loads into the fast TrigramIndex without re-indexing failure.
    let raw_idx = read_file(&mut fs, b"/documents/.search.idx");
    let loaded = TrigramIndex::decode_any_for_home(&raw_idx, b"/documents");
    let hits = loaded.query(b"audit", 8);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].path, b"/documents/report.txt");

    // Legacy `.Trash/.info` item lists and restores cleanly.
    {
        let mut tfs = SexFsTrash(&mut fs);
        let listed = list_trash(&mut tfs, b"/");
        assert_eq!(listed.len(), 1);
        assert!(listed[0].legacy);
        assert_eq!(listed[0].id, b"old-memo.txt");
        let restored = restore_from_trash(&mut tfs, b"/", b"old-memo.txt", true).unwrap();
        assert_eq!(restored.restored_to, b"/documents/old-memo.txt");
    }
    assert_eq!(read_file(&mut fs, b"/documents/old-memo.txt"), b"legacy trashed memo");

    // Phase 3: Empty-Trash space reclamation test on CoW SexFs.
    let baseline_free = fs.statfs().free;
    let payload = vec![0x5Au8; 64 * 1024];
    for name in [b"/documents/blob1.bin", b"/documents/blob2.bin"] {
        let id = fs.create(name, 0).unwrap();
        fs.write(id, 0, &payload, 0).unwrap();
    }
    fs.commit().unwrap();
    let after_create_free = fs.statfs().free;
    assert!(after_create_free < baseline_free, "payloads must consume blocks");

    {
        let mut tfs = SexFsTrash(&mut fs);
        move_to_trash(&mut tfs, b"/", b"/documents/blob1.bin", 1_700_000_000).unwrap();
        move_to_trash(&mut tfs, b"/", b"/documents/blob2.bin", 1_700_000_001).unwrap();
        let receipt = empty_trash(&mut tfs, b"/").unwrap();
        assert_eq!(receipt.items_removed, 2);
        assert_eq!(receipt.bytes_reclaimed, 128 * 1024);
    }
    fs.commit().unwrap();
    let after_empty_free = fs.statfs().free;
    assert!(
        after_empty_free > after_create_free,
        "emptying trash must reclaim blocks: after_empty={} after_create={}",
        after_empty_free,
        after_create_free
    );
}
