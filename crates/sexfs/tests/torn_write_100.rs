// SPDX-License-Identifier: GPL-3.0-only
//! 100-cycle deterministic randomized mid-TXG torn-write fault-injection host test
//! for `sexfs` (`#1557` P5).
//!
//! Each cycle executes a committed checkpoint of random file operations (creates,
//! overwrites, appends, truncates, renames, removes, and shared-block clones),
//! starts an in-flight transaction (TXG), and injects randomized mid-TXG torn
//! writes — including partial 512B-sector superblock tears, CRC-corrupted new
//! superblock slots, and partially flushed tree/data blocks — then mounts cold
//! and verifies:
//!   1. Clean superblock fallback (`generation` is exact last committed or clean new TXG)
//!   2. `0` lost or corrupted committed files (byte-for-byte model equality)
//!   3. Zero corrupt B+tree metadata (`fs.verify()` passes every single cycle)

use sexfs::{Device, Fs, Memory, Result as FsResult, Slot, BLOCK, NAME_MAX};
use std::collections::BTreeMap;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

const DISK_BLOCKS: usize = 2048;

#[derive(Clone, Copy)]
enum TearKind {
    /// Cut mid-flush before superblock write starts (only subset of data/tree blocks survive).
    PreSuperblockPartial,
    /// Tear the active superblock slot (`next_gen % 2`) mid-512B sector so checksum fails.
    TornSuperblockSector,
    /// Flip bits in the newly written superblock slot's checksum, forcing fallback to older slot.
    CorruptNewSuperblockCrc,
    /// Tear a subset of volatile tree/data blocks while dropping the new superblock.
    TornDataAndDroppedSuperblock,
}

struct TornDisk {
    stable: Vec<[u8; BLOCK]>,
    volatile: Vec<(u64, [u8; BLOCK])>,
    writes_left: u64,
    dead: bool,
}

impl TornDisk {
    fn new(stable: Vec<[u8; BLOCK]>, writes_left: u64) -> Self {
        Self {
            stable,
            volatile: Vec::new(),
            writes_left,
            dead: false,
        }
    }

    fn apply_tear(
        mut self,
        tear: TearKind,
        target_sb_slot: u64,
        rng: &mut Rng,
    ) -> (Vec<[u8; BLOCK]>, bool) {
        let mut saw_target_sb = false;
        for (block, data) in self.volatile.drain(..) {
            let is_target_sb = block == target_sb_slot;
            if is_target_sb {
                saw_target_sb = true;
            }
            match tear {
                TearKind::PreSuperblockPartial => {
                    if !is_target_sb && rng.below(2) == 0 {
                        self.stable[block as usize] = data;
                    }
                }
                TearKind::TornSuperblockSector => {
                    if is_target_sb {
                        // Partial tear strictly inside the 64-byte superblock header ([24, 32, 48, 56]),
                        // crossing past `generation` ([16..24]) while leaving checksum [56..64] torn.
                        const PARTIALS: [usize; 4] = [24, 32, 48, 56];
                        let partial = PARTIALS[rng.below(PARTIALS.len() as u64) as usize];
                        self.stable[block as usize][..partial].copy_from_slice(&data[..partial]);
                    } else if rng.below(3) != 0 {
                        self.stable[block as usize] = data;
                    }
                }
                TearKind::CorruptNewSuperblockCrc => {
                    self.stable[block as usize] = data;
                    if is_target_sb {
                        // Corrupt checksum bytes [56..64] of the new superblock slot.
                        self.stable[block as usize][56] ^= 0xA5;
                        self.stable[block as usize][63] ^= 0x5A;
                    }
                }
                TearKind::TornDataAndDroppedSuperblock => {
                    if !is_target_sb {
                        match rng.below(3) {
                            0 => {}
                            1 => self.stable[block as usize] = data,
                            _ => {
                                let sector = (rng.below(7) as usize + 1) * 512;
                                self.stable[block as usize][..sector]
                                    .copy_from_slice(&data[..sector]);
                            }
                        }
                    }
                }
            }
        }
        (self.stable, saw_target_sb)
    }
}

impl Device for &mut TornDisk {
    fn blocks(&self) -> u64 {
        DISK_BLOCKS as u64
    }
    fn read(&mut self, block: u64, out: &mut [u8; BLOCK]) -> core::result::Result<(), ()> {
        if self.dead {
            return Err(());
        }
        *out = self
            .volatile
            .iter()
            .rev()
            .find(|(b, _)| *b == block)
            .map(|(_, d)| *d)
            .unwrap_or(self.stable[block as usize]);
        Ok(())
    }
    fn write(&mut self, block: u64, data: &[u8; BLOCK]) -> core::result::Result<(), ()> {
        if self.dead || self.writes_left == 0 {
            self.dead = true;
            return Err(());
        }
        self.writes_left -= 1;
        self.volatile.push((block, *data));
        Ok(())
    }
    fn flush(&mut self) -> core::result::Result<(), ()> {
        if self.dead || self.writes_left == 0 {
            self.dead = true;
            return Err(());
        }
        for (block, data) in self.volatile.drain(..) {
            self.stable[block as usize] = data;
        }
        Ok(())
    }
}

struct PlainDisk(Vec<[u8; BLOCK]>);
impl Device for &mut PlainDisk {
    fn blocks(&self) -> u64 {
        self.0.len() as u64
    }
    fn read(&mut self, b: u64, out: &mut [u8; BLOCK]) -> core::result::Result<(), ()> {
        *out = self.0[b as usize];
        Ok(())
    }
    fn write(&mut self, b: u64, d: &[u8; BLOCK]) -> core::result::Result<(), ()> {
        self.0[b as usize] = *d;
        Ok(())
    }
    fn flush(&mut self) -> core::result::Result<(), ()> {
        Ok(())
    }
}

struct MemStore {
    cache: Vec<[u8; BLOCK]>,
    slots: Vec<Slot>,
    used: Vec<u64>,
    pending: Vec<u64>,
    scratch: Box<[u8; BLOCK]>,
}
impl MemStore {
    fn new(slots_n: usize) -> Self {
        Self {
            cache: vec![[0; BLOCK]; slots_n],
            slots: vec![Slot::EMPTY; slots_n],
            used: vec![0; 64],
            pending: vec![0; 64],
            scratch: Box::new([0; BLOCK]),
        }
    }
    fn mem(&mut self) -> Memory<'_> {
        Memory {
            cache: &mut self.cache,
            slots: &mut self.slots,
            used: &mut self.used,
            pending: &mut self.pending,
            scratch: &mut self.scratch,
        }
    }
}

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

fn apply_random_txg(
    fs: &mut Fs<'_, &mut TornDisk>,
    model: &mut Model,
    tx_seed: u64,
    rng: &mut Rng,
) -> FsResult<()> {
    let ops = 1 + rng.below(4);
    for op_idx in 0..ops {
        let name = |i: u64| format!("/d/f{}", i % 10).into_bytes();
        let path = name(rng.below(10));
        let k = tx_seed * 13 + op_idx + 2;
        match rng.below(6) {
            0 | 1 => {
                let id = match fs.open(&path) {
                    Ok(st) => st.id,
                    Err(sexfs::Error::NotFound) => fs.create(&path, k)?,
                    Err(e) => return Err(e),
                };
                let len = rng.below(3 * BLOCK as u64) as usize + 17;
                let at = rng.below(2 * BLOCK as u64) as usize;
                let data: Vec<u8> = (0..len)
                    .map(|i| ((k as usize * 37 + i * 11) ^ 0x5A) as u8)
                    .collect();
                fs.write(id, at as u64, &data, k)?;
                let entry = model.entry(path).or_default();
                if entry.len() < at + len {
                    entry.resize(at + len, 0);
                }
                entry[at..at + len].copy_from_slice(&data);
            }
            2 => {
                if let Ok(st) = fs.open(&path) {
                    let new_size = rng.below(st.size + 1);
                    fs.truncate(st.id, new_size, k)?;
                    model.get_mut(&path).unwrap().resize(new_size as usize, 0);
                }
            }
            3 => {
                if model.contains_key(&path) {
                    let to = name(rng.below(10));
                    if to != path && !model.contains_key(&to) {
                        fs.rename(&path, &to)?;
                        let v = model.remove(&path).unwrap();
                        model.insert(to, v);
                    }
                }
            }
            4 => {
                if model.contains_key(&path) {
                    fs.remove_path(&path)?;
                    model.remove(&path);
                }
            }
            _ => {
                if let Some(data) = model.get(&path).cloned() {
                    let to = name(rng.below(10));
                    if to != path && !model.contains_key(&to) {
                        let src = fs.open(&path)?.id;
                        let id = fs.create(&to, k)?;
                        fs.write(id, 0, &data, k)?;
                        let mut buf = [0u8; 2 * BLOCK];
                        fs.share_unchanged(id, src, &mut buf)?;
                        model.insert(to, data);
                    }
                }
            }
        }
    }
    if !fs.has_changes() {
        let fallback_path = format!("/d/f{}", tx_seed % 10).into_bytes();
        let id = match fs.open(&fallback_path) {
            Ok(st) => st.id,
            Err(sexfs::Error::NotFound) => fs.create(&fallback_path, tx_seed + 1)?,
            Err(e) => return Err(e),
        };
        let data: Vec<u8> = (0..64)
            .map(|i| ((tx_seed as usize * 19 + i) ^ 0x3C) as u8)
            .collect();
        fs.write(id, 0, &data, tx_seed + 1)?;
        let entry = model.entry(fallback_path).or_default();
        if entry.len() < data.len() {
            entry.resize(data.len(), 0);
        }
        entry[..data.len()].copy_from_slice(&data);
    }
    fs.commit()
}

fn read_all_files(fs: &mut Fs<'_, &mut PlainDisk>) -> Model {
    let mut out = Model::new();
    let dir = fs.open(b"/d").unwrap().id;
    let mut cursor = 0u64;
    let mut name = [0u8; NAME_MAX];
    while let Some((len, _, id, next)) = fs.read_dir(dir, cursor, &mut name).unwrap() {
        let st = fs.stat(id).unwrap();
        let mut data = vec![0u8; st.size as usize];
        let mut off = 0usize;
        while off < data.len() {
            let n = fs.read(id, off as u64, &mut data[off..]).unwrap();
            assert!(n > 0);
            off += n;
        }
        let mut path = b"/d/".to_vec();
        path.extend_from_slice(&name[..len]);
        out.insert(path, data);
        cursor = next;
    }
    out
}

#[test]
fn randomized_mid_txg_torn_write_100_cycles_zero_lost_files() {
    let mut base = PlainDisk(vec![[0; BLOCK]; DISK_BLOCKS]);
    {
        let mut store = MemStore::new(24);
        let mut fs = Fs::format(&mut base, store.mem()).unwrap();
        fs.mkdir(b"/d", 1).unwrap();
        fs.commit().unwrap();
    }

    let mut image = base.0;
    let mut committed_model = Model::new();
    let mut rng = Rng(0x5E5F_5100_C7C1_E501);

    for cycle in 1u64..=100 {
        // 1. Commit a durable checkpoint before injecting mid-TXG fault.
        let pre_gen;
        {
            let mut commit_disk = TornDisk::new(image.clone(), u64::MAX);
            let mut store = MemStore::new(24);
            let mut fs = Fs::mount(&mut commit_disk, store.mem()).unwrap();
            let mut next_model = committed_model.clone();
            apply_random_txg(&mut fs, &mut next_model, cycle * 2, &mut rng).unwrap();
            pre_gen = fs.statfs().generation;
            committed_model = next_model;
            drop(fs);
            image = commit_disk.stable;
        }

        // 2. Measure writes of an in-flight TXG and tear mid-TXG.
        let txg_seed = rng.next() | 1;
        let total_writes = {
            let mut probe_rng = Rng(txg_seed);
            let mut probe_disk = TornDisk::new(image.clone(), u64::MAX);
            let mut store = MemStore::new(24);
            let mut fs = Fs::mount(&mut probe_disk, store.mem()).unwrap();
            let mut m = committed_model.clone();
            apply_random_txg(&mut fs, &mut m, cycle * 2 + 1, &mut probe_rng).unwrap();
            drop(fs);
            u64::MAX - probe_disk.writes_left
        };

        let tear = match cycle % 4 {
            0 => TearKind::PreSuperblockPartial,
            1 => TearKind::TornSuperblockSector,
            2 => TearKind::CorruptNewSuperblockCrc,
            _ => TearKind::TornDataAndDroppedSuperblock,
        };
        let budget = match tear {
            TearKind::TornSuperblockSector | TearKind::CorruptNewSuperblockCrc => total_writes,
            TearKind::PreSuperblockPartial | TearKind::TornDataAndDroppedSuperblock => {
                if total_writes > 2 {
                    1 + rng.below(total_writes - 1)
                } else {
                    1
                }
            }
        };
        let target_sb_slot = (pre_gen + 1) % 2;

        let mut fault_rng = Rng(txg_seed);
        let mut fault_disk = TornDisk::new(image.clone(), budget);
        let mut next_model = committed_model.clone();
        {
            let mut store = MemStore::new(24);
            let mut fs = Fs::mount(&mut fault_disk, store.mem()).unwrap();
            let _ = apply_random_txg(&mut fs, &mut next_model, cycle * 2 + 1, &mut fault_rng);
        }
        let (crashed_image, saw_target_sb) = fault_disk.apply_tear(tear, target_sb_slot, &mut rng);
        if matches!(
            tear,
            TearKind::TornSuperblockSector | TearKind::CorruptNewSuperblockCrc
        ) {
            assert!(
                saw_target_sb,
                "cycle {cycle}: superblock write was not intercepted in volatile queue"
            );
        }

        // 3. Remount cold, verify clean superblock fallback, 0 lost files, 0 corrupt metadata.
        let mut verify_disk = PlainDisk(crashed_image.clone());
        let mut cold_store = MemStore::new(12);
        let mut fs = Fs::mount(&mut verify_disk, cold_store.mem()).unwrap_or_else(|e| {
            panic!("cycle {cycle}: failed to mount after mid-TXG tear: {e:?}")
        });
        fs.verify().unwrap_or_else(|e| {
            panic!("cycle {cycle}: metadata verification failed after mid-TXG tear: {e:?}")
        });
        let recovered_gen = fs.statfs().generation;
        assert!(
            recovered_gen == pre_gen || recovered_gen == pre_gen + 1,
            "cycle {cycle}: unexpected superblock generation {recovered_gen} (expected {pre_gen} or {})",
            pre_gen + 1
        );
        // For CorruptNewSuperblockCrc and TornSuperblockSector, fallback MUST pick pre_gen.
        if matches!(
            tear,
            TearKind::CorruptNewSuperblockCrc
                | TearKind::TornSuperblockSector
                | TearKind::TornDataAndDroppedSuperblock
        ) {
            assert_eq!(
                recovered_gen, pre_gen,
                "cycle {cycle}: superblock fallback did not revert to pre_gen={pre_gen}"
            );
        }

        let got = read_all_files(&mut fs);
        if recovered_gen == pre_gen {
            assert_eq!(
                got, committed_model,
                "cycle {cycle}: committed files lost/altered on fallback to gen {pre_gen}"
            );
        } else {
            assert_eq!(
                got, next_model,
                "cycle {cycle}: files mismatch on completed gen {}",
                recovered_gen
            );
            committed_model = next_model;
        }
        drop(fs);

        #[cfg(feature = "repair")]
        {
            let report = sexfs::check::check(&mut &mut verify_disk, true)
                .unwrap_or_else(|e| panic!("cycle {cycle}: fsck failed: {e:?}"));
            let allowed_bad_sb = match tear {
                TearKind::TornSuperblockSector | TearKind::CorruptNewSuperblockCrc => 1,
                TearKind::PreSuperblockPartial | TearKind::TornDataAndDroppedSuperblock => 0,
            };
            assert!(
                report.bad_superblocks == allowed_bad_sb
                    && report.bad_nodes == 0
                    && report.from_older == 0
                    && report.bad_inodes == 0
                    && report.dangling_entries == 0
                    && report.duplicate_names == 0
                    && report.wrong_kinds == 0
                    && report.orphans == 0
                    && report.stray_blocks == 0
                    && report.shared_blocks == 0
                    && report.bad_data == 0
                    && report.misplaced == 0
                    && report.bad_counts == 0
                    && report.bad_map == 0,
                "cycle {cycle}: deep check reported metadata/data corruption: {report:?}"
            );
        }

        // Continue subsequent cycles from the recovered crashed image.
        image = verify_disk.0;
    }
}
