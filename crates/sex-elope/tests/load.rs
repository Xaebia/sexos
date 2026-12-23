// SPDX-License-Identifier: GPL-3.0-only
//! The real shaders on Satin's simulated GA104, fed by a made-up drive.
#[allow(dead_code, unused_imports, clippy::all)]
#[path = "../../sex-satin/tests/sim.rs"]
mod sim;

use sex_elope::{Elope, Error, Got, Source, BLOCK};
use sex_satin::device::{Buffer, Device, Queue};
use sex_satin::push::ComputeSetup;
use std::cell::RefCell;
use std::rc::Rc;

type Gpu = Rc<RefCell<Late>>;

/// A queue that runs work only when it is waited for, the latest a real GPU may: a slot
/// used again too early, or a result read too early, shows here.
struct Late {
    sim: sim::SimQueue,
    started: Vec<(u64, u32)>,
    done: u64,
    most_out: usize,
}

struct Shared(Gpu);
impl Queue for Shared {
    fn write(&mut self, va: u64, words: &[u32]) {
        self.0.borrow_mut().sim.write(va, words)
    }
    fn read(&mut self, va: u64, out: &mut [u32]) {
        self.0.borrow_mut().sim.read(va, out)
    }
    fn execute(&mut self, va: u64, words: u32) -> Result<(), &'static str> {
        let t = self.start(va, words)?;
        self.wait(t)
    }
    fn start(&mut self, va: u64, words: u32) -> Result<u64, &'static str> {
        let mut g = self.0.borrow_mut();
        g.started.push((va, words));
        g.most_out = g.most_out.max(g.started.len() - g.done as usize);
        Ok(g.started.len() as u64)
    }
    fn wait(&mut self, ticket: u64) -> Result<(), &'static str> {
        let mut g = self.0.borrow_mut();
        while g.done < ticket {
            let (va, words) = g.started[g.done as usize];
            g.sim.execute(va, words)?;
            g.done += 1;
        }
        Ok(())
    }
}

/// A file whose raw reads go wrong at `flips` (offset, how many reads show it).
struct Drive {
    gpu: Gpu,
    slots: Vec<Buffer>,
    file: Vec<u8>,
    flips: Vec<(u64, u32)>,
    /// The drive's own copy is bad here: a checked read refuses it.
    rotten: Option<u64>,
    most: u64,
    calls: Vec<(u64, u64, bool)>,
}

impl Source for Drive {
    fn read(&mut self, offset: u64, slot: usize, bytes: u64, raw: bool, sums: &mut [u8]) -> Result<Got, u64> {
        self.calls.push((offset, bytes, raw));
        let left = self.file.len() as u64 - offset.min(self.file.len() as u64);
        let mut n = bytes.min(left).min(self.most);
        if raw {
            n &= !(BLOCK - 1);
        }
        let mut data = self.file[offset as usize..(offset + n) as usize].to_vec();
        if raw {
            for (b, s) in data.chunks(BLOCK as usize).zip(sums.chunks_mut(8)) {
                s.copy_from_slice(&sex_pdx::fs::block_sum(b).to_le_bytes());
            }
            for (at, times) in &mut self.flips {
                if *times > 0 && (offset..offset + n).contains(at) {
                    data[(*at - offset) as usize] ^= 0x10;
                    *times -= 1;
                }
            }
        } else if self.rotten.is_some_and(|r| (offset..offset + n).contains(&r)) {
            return Err(77);
        }
        while data.len() % 4 != 0 {
            data.push(0xee);
        }
        let w: Vec<u32> = data.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        self.gpu.borrow_mut().sim.write(self.slots[slot].va, &w);
        Ok(if raw { Got::Raw(n) } else { Got::Checked(n) })
    }
}

const SLOT: u64 = 3 * BLOCK;
const TO: u64 = sim::VA + (4 << 20);

fn setup(len: usize, slots: u64) -> (Device<Shared>, Elope, Drive, Gpu) {
    let gpu = Rc::new(RefCell::new(Late { sim: sim::SimQueue(sim::Gpu::new()), started: vec![], done: 0, most_out: 0 }));
    let compute = ComputeSetup { local_memory: sim::VA + (6 << 20), local_memory_bytes: 1 << 20, local_per_tpc: 0, max_sm_count: 40 };
    let mut dev = Device::new(Shared(gpu.clone()), sim::VA, 1 << 20, compute).unwrap();
    let bufs: Vec<Buffer> = (0..slots).map(|i| Buffer { va: sim::VA + (2 << 20) + i * SLOT, bytes: SLOT }).collect();
    let e = Elope::new(&mut dev, &bufs).unwrap();
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let file = (0..len).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x >> 32) as u8 }).collect();
    let d = Drive { gpu: gpu.clone(), slots: bufs, file, flips: vec![], rotten: None, most: u64::MAX, calls: vec![] };
    (dev, e, d, gpu)
}

fn vram(gpu: &Gpu, bytes: usize) -> Vec<u8> {
    let mut w = vec![0u32; bytes.div_ceil(4)];
    gpu.borrow_mut().sim.read(TO, &mut w);
    w.iter().flat_map(|w| w.to_le_bytes()).collect()
}
fn to(len: usize) -> Buffer {
    Buffer { va: TO, bytes: (len as u64 + 3) & !3 }
}

#[test]
fn a_file_with_a_partial_block_arrives_whole() {
    let len = 7 * BLOCK as usize + 1234 + 1;
    let (mut dev, mut e, mut d, gpu) = setup(len, 2);
    let r = e.load(&mut dev, &mut d, 0, len as u64, to(len)).unwrap();
    let got = vram(&gpu, len);
    assert!(got[..len] == d.file[..]);
    assert!(got[len..].iter().all(|b| *b == 0), "the last word's spare bytes are zero");
    assert_eq!((r.bytes, r.sealed, r.pieces, r.again), (len as u64, 7 * BLOCK, 4, 0));
    // The partial block is the only checked read.
    assert_eq!(d.calls, [(0, SLOT, true), (SLOT, SLOT, true), (2 * SLOT, BLOCK, true), (7 * BLOCK, 1235, false)]);
    assert_eq!(gpu.borrow().most_out, 2, "the next piece is read while the GPU has the last one");
    // Nothing leaks: the same loader loads again.
    let used = dev.used();
    e.load(&mut dev, &mut d, 0, len as u64, to(len)).unwrap();
    assert_eq!(dev.used(), used);
}

#[test]
fn part_of_a_file_and_short_reads() {
    let (mut dev, mut e, mut d, gpu) = setup(9 * BLOCK as usize, 2);
    d.most = 2 * BLOCK;
    let r = e.load(&mut dev, &mut d, BLOCK, 5 * BLOCK, to(5 * BLOCK as usize)).unwrap();
    assert_eq!(r.pieces, 3);
    assert!(vram(&gpu, 5 * BLOCK as usize)[..] == d.file[BLOCK as usize..6 * BLOCK as usize]);
}

/// Every bit position of a word, in the first, middle and last word of a block.
#[test]
fn one_flipped_bit_is_seen_and_read_again() {
    for at in [0, 1, 2047, 2050, 4095, 3 * BLOCK + 5, 8 * BLOCK - 1] {
        let len = 8 * BLOCK as usize;
        let (mut dev, mut e, mut d, gpu) = setup(len, 2);
        d.flips = vec![(at, 1)];
        let r = e.load(&mut dev, &mut d, 0, len as u64, to(len)).unwrap();
        assert_eq!(r.again, 1, "at {at}");
        assert!(vram(&gpu, len) == d.file);
    }
}

#[test]
fn a_block_wrong_twice_comes_through_the_file_service() {
    let len = 8 * BLOCK as usize;
    let (mut dev, mut e, mut d, gpu) = setup(len, 3);
    d.flips = vec![(4 * BLOCK, 2)];
    let r = e.load(&mut dev, &mut d, 0, len as u64, to(len)).unwrap();
    assert_eq!((r.again, r.sealed), (2, 5 * BLOCK));
    assert!(vram(&gpu, len) == d.file);
}

#[test]
fn a_rotten_block_is_named() {
    let len = 8 * BLOCK as usize;
    let (mut dev, mut e, mut d, gpu) = setup(len, 2);
    d.flips = vec![(4 * BLOCK + 9, u32::MAX)];
    d.rotten = Some(4 * BLOCK + 9);
    assert_eq!(e.load(&mut dev, &mut d, 0, len as u64, to(len)), Err(Error::Corrupt { offset: 4 * BLOCK }));
    // Nothing is left out with the GPU, and the loader still works.
    assert_eq!(gpu.borrow().started.len() as u64, gpu.borrow().done);
    (d.flips, d.rotten) = (vec![], None);
    e.load(&mut dev, &mut d, 0, len as u64, to(len)).unwrap();
}

#[test]
fn a_file_that_ends_early_and_bad_requests() {
    let len = 4 * BLOCK as usize;
    let (mut dev, mut e, mut d, _) = setup(len, 2);
    assert_eq!(e.load(&mut dev, &mut d, 0, 6 * BLOCK, to(6 * BLOCK as usize)), Err(Error::Short { offset: 4 * BLOCK }));
    assert_eq!(e.load(&mut dev, &mut d, 12, 4, to(4)), Err(Error::Layout));
    assert_eq!(e.load(&mut dev, &mut d, 0, 8, to(4)), Err(Error::Layout));
    assert!(Elope::new(&mut dev, &[]).is_err());
    assert!(Elope::new(&mut dev, &[Buffer { va: sim::VA, bytes: 100 }]).is_err());
}
