// SPDX-License-Identifier: GPL-3.0-only
//! `run elopetest @/path/to/a/big/file`: loads a file into the RTX's memory the way
//! programs do it today and the way `sex-elope` does, and says how long each took. It
//! only reads the file and writes nothing to the disk. RTX entry only.
//!
//! Given a folder (`@/media/NAME`), it takes the largest file it finds below it and says
//! only its size, never its name.
//!
//! Before the GPU is opened, `drive` reads up to 64 MiB into the heap in one go and compares
//! them with the same bytes read in short pieces, which take the ordinary way. That part
//! runs on any entry.
//!
//! Every way loads the same bytes (at most 512 MiB) into the same video memory:
//! - `today`: a read into the heap with the checksums worked out by the CPU, a CPU copy
//!   into pinned memory, a GPU copy, one after another.
//! - `elope`: `sex_elope` with different slot sizes and counts.
//! - `seal`: one flipped bit on the way must be seen by the GPU and read again. Only for
//!   files with block checksums (SexOS's own filesystem).
//! Before each way the target is filled with a pattern, and after it the first, middle
//! and last MiB are copied back and compared with an ordinary read of the file.
//! Receipts: `[elopetest] ...`.
#![no_std]
#![no_main]

extern crate alloc;

use alloc::vec::Vec;
use sex_app::files::direct;
use sex_elope::sexos::{buffers, slots, File};
use sex_elope::{Elope, Got, Report, Source};
use sex_satin::device::{Buffer, Device, Pipeline};
use sex_satin::push::ComputeSetup;
use sex_satin_v3::{Gpu, Queue, Region};

const MIB: u64 = 1 << 20;
const MOST: u64 = 512 * MIB;
/// What Satin itself needs: shaders, checksums, verdicts, push buffers.
const ARENA: u64 = 4 * MIB;
/// RTX 3070 Laptop: 20 TPCs x 2 SMs (x17 device facts tpcs=20).
const MAX_SM_COUNT: u32 = 40;
const SLOTS: usize = 3;
const SLOT: u64 = 32 * MIB;

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    sex_pdx::serial_record!("[elopetest.fatal] {}", info);
    sex_pdx::task_finish(1);
}

fn stop(step: &str, why: &str) -> ! {
    sex_pdx::serial_record!("[elopetest] stopped step={} reason={}", step, why);
    sex_pdx::task_finish(2);
}

fn tsc() -> u64 {
    // SAFETY: reads the time stamp counter.
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// A `File` whose first raw read arrives with one bit flipped, as a bad transfer would.
struct Flipped<'a> {
    file: File<'a>,
    slots: &'a [Region],
    left: u32,
}
impl Source for Flipped<'_> {
    fn read(&mut self, offset: u64, slot: usize, bytes: u64, raw: bool, sums: &mut [u8]) -> Result<Got, u64> {
        let got = self.file.read(offset, slot, bytes, raw, sums)?;
        if let (Got::Raw(n), true) = (got, self.left != 0) {
            self.left -= 1;
            let at = (self.slots[slot].cpu + n / 2 + 77) as *mut u8;
            // SAFETY: inside the slot, which only the loader and this program touch now.
            unsafe { at.write_volatile(at.read_volatile() ^ 4) };
        }
        Ok(got)
    }
    fn now(&mut self) -> u64 {
        tsc()
    }
}

struct Bench<'a> {
    dev: Device<Queue>,
    copy: Pipeline,
    fill: Pipeline,
    path: &'a [u8],
    slots: &'a [Region],
    to: Buffer,
    bytes: u64,
    per_ms: u64,
    failed: u32,
    passed: u32,
    /// The file has checksums the GPU looked at.
    sealed: bool,
}

/// Reads in pieces too short for a direct read.
fn read_ordinary(path: &[u8], offset: u64, out: &mut [u8]) -> bool {
    let mut at = offset;
    out.chunks_mut(256 << 10).all(|c| {
        let ok = direct::read_at(path, at, c) == Ok(c.len());
        at += c.len() as u64;
        ok
    })
}

/// The largest file below `folder`, looking into at most 300 folders.
fn largest(folder: &[u8]) -> Option<(Vec<u8>, u64)> {
    let mut folders = alloc::vec![folder.to_vec()];
    let mut best: Option<(Vec<u8>, u64)> = None;
    let mut next = 0;
    while next < folders.len().min(300) {
        let here = folders[next].clone();
        next += 1;
        for e in direct::list(&here).unwrap_or_default() {
            let mut path = here.clone();
            path.push(b'/');
            path.extend_from_slice(&e.name);
            if e.dir {
                folders.push(path);
            } else if best.as_ref().is_none_or(|b| e.size > b.1) {
                best = Some((path, e.size));
            }
        }
    }
    best
}

/// One read as long as `bytes`, against the same bytes read the ordinary way.
fn drive(path: &[u8], bytes: u64) {
    let bytes = bytes.min(64 * MIB) as usize;
    let mut long: Vec<u8> = Vec::new();
    let mut short: Vec<u8> = Vec::new();
    if long.try_reserve_exact(bytes + 4096).is_err() || short.try_reserve_exact(bytes).is_err() {
        stop("drive", "memory");
    }
    long.resize(bytes + 4096, 0);
    short.resize(bytes, 0);
    let skip = long.as_ptr().align_offset(4096);
    let long = &mut long[skip..skip + bytes];
    let k0 = sex_pdx::get_ticks();
    let got = direct::read_at(path, 0, long);
    let k1 = sex_pdx::get_ticks();
    let ordinary = read_ordinary(path, 0, &mut short);
    let k2 = sex_pdx::get_ticks();
    let same = got == Ok(bytes) && ordinary && long == &short[..];
    sex_pdx::serial_record!("[elopetest] drive kib={} long_ms={} short_ms={} same={} result={}",
        bytes / 1024, k1 - k0, k2 - k1, same as u32, if same { "pass" } else { "fail" });
    if !same {
        sex_pdx::task_finish(1);
    }
}

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

impl Bench<'_> {
    fn gpu(&mut self, p: usize, d: Buffer, s: Buffer, n: u32) -> Result<(), &'static str> {
        let mut c = self.dev.commands();
        let pipe = if p == 0 { &self.copy } else { &self.fill };
        c.dispatch(&mut self.dev, pipe, &[&d, &s], &[n], [n.div_ceil(256), 1, 1]).map_err(|_| "record")?;
        self.dev.submit(c).map_err(|_| "submit")
    }

    /// Overwrites the target, so bytes an earlier way left there can't pass for new ones.
    fn wipe(&mut self) -> Result<(), &'static str> {
        let mut at = 0;
        while at < self.bytes {
            let n = (self.bytes - at).min(SLOT);
            let b = Buffer { va: self.to.va + at, bytes: n };
            self.gpu(1, b, b, (n / 4) as u32)?;
            at += n;
        }
        Ok(())
    }

    /// Three places of the target against an ordinary, checked read of the file.
    fn same(&mut self) -> Result<bool, &'static str> {
        let mut want: Vec<u8> = Vec::new();
        want.resize(MIB as usize, 0);
        for at in [0, self.bytes / 2 & !(MIB - 1), self.bytes - MIB] {
            if !read_ordinary(self.path, at, &mut want) {
                return Err("read back");
            }
            let s = self.slots[0];
            let back = Buffer { va: s.va, bytes: MIB };
            self.gpu(0, back, Buffer { va: self.to.va + at, bytes: MIB }, (MIB / 4) as u32)?;
            // SAFETY: a pinned slot of this program; the GPU finished writing it.
            let got = unsafe { core::slice::from_raw_parts(s.cpu as *const u8, MIB as usize) };
            if got != &want[..] {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// What Zebra's loader does: heap, CPU checksums, CPU copy, GPU copy, in turn.
    fn today(&mut self) -> Result<Report, &'static str> {
        let mut heap: Vec<u8> = Vec::new();
        heap.try_reserve_exact(SLOT as usize).map_err(|_| "memory")?;
        heap.resize(SLOT as usize, 0);
        let start = tsc();
        let mut r = Report { bytes: self.bytes, ..Report::default() };
        let mut at = 0;
        while at < self.bytes {
            let n = (self.bytes - at).min(SLOT);
            let t = tsc();
            if direct::read_at(self.path, at, &mut heap[..n as usize]).map_err(|_| "read")? as u64 != n {
                return Err("short");
            }
            r.reading += tsc() - t;
            // SAFETY: a pinned slot of this program that the GPU is not using.
            unsafe { core::ptr::copy_nonoverlapping(heap.as_ptr(), self.slots[0].cpu as *mut u8, n as usize) };
            let t = tsc();
            let (d, s) = (Buffer { va: self.to.va + at, bytes: n }, Buffer { va: self.slots[0].va, bytes: n });
            self.gpu(0, d, s, (n / 4) as u32)?;
            r.waiting += tsc() - t;
            r.pieces += 1;
            at += n;
        }
        r.total = tsc() - start;
        Ok(r)
    }

    fn elope(&mut self, count: usize, slot: u64, flips: u32) -> Result<Report, &'static str> {
        let cut: Vec<Region> = self.slots[..count].iter().map(|r| Region { bytes: slot, ..*r }).collect();
        let mut e = Elope::new(&mut self.dev, &buffers(&cut)).map_err(|_| "loader")?;
        let mut src = Flipped { file: File::new(self.path, &cut), slots: &cut, left: flips };
        let r = e.load(&mut self.dev, &mut src, 0, self.bytes, self.to);
        // The loader's shaders and tables go back to the arena for the next way.
        let freed = e.close(&mut self.dev);
        let r = r.map_err(|e| {
            sex_pdx::serial_record!("[elopetest] load error={:?}", e);
            "load"
        })?;
        freed.map_err(|_| "close")?;
        Ok(r)
    }

    fn way(&mut self, name: &str, slot: u64, count: usize, again: u32, run: impl FnOnce(&mut Self) -> Result<Report, &'static str>) {
        let got = self.wipe().and_then(|()| run(self)).and_then(|r| self.same().map(|ok| (r, ok)));
        match got {
            Ok((r, same)) => {
                let ms = |c: u64| c / self.per_ms.max(1);
                let ok = same && r.again == again;
                self.sealed |= r.sealed != 0;
                sex_pdx::serial_record!(
                    "[elopetest] way={} slot_mib={} slots={} ms={} mib_s={} read_ms={} gpu_wait_ms={} pieces={} sealed_mib={} again={} same={} result={}",
                    name, slot / MIB, count, ms(r.total), (r.bytes / MIB) * 1000 / ms(r.total).max(1), ms(r.reading), ms(r.waiting),
                    r.pieces, r.sealed / MIB, r.again, same as u32, if ok { "pass" } else { "fail" });
                if ok { self.passed += 1 } else { self.failed += 1 }
            }
            Err(why) => {
                sex_pdx::serial_record!("[elopetest] way={} slot_mib={} slots={} reason={} result=fail", name, slot / MIB, count, why);
                self.failed += 1;
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn _start() -> ! {
    let (t0, k0) = (tsc(), sex_pdx::get_ticks());
    let mut buf = [0u8; sex_pdx::fs::ARGS_MAX];
    let n = direct::args(&mut buf);
    let path = buf[..n].trim_ascii();
    if path.is_empty() {
        stop("args", "name a file of 8 MiB or more, as @/models/x.gguf");
    }
    let found;
    let (path, size) = match direct::stat(path) {
        Ok(s) if !s.dir => (path, s.size),
        Ok(_) => {
            found = largest(path).unwrap_or_else(|| stop("find", "no file in this folder"));
            (&found.0[..], found.1)
        }
        _ => stop("stat", "no such file"),
    };
    // Whole blocks; the loader's tests cover a partial last one.
    let bytes = size.min(MOST) & !4095;
    if bytes >= MIB {
        drive(path, bytes);
    }
    if bytes < 8 * MIB {
        stop("stat", "the file is smaller than 8 MiB");
    }
    let mut gpu = Gpu::open().unwrap_or_else(|e| stop("open", e));
    let arena = gpu.sysmem((ARENA + MIB) / 4096).unwrap_or_else(|e| stop("arena", e));
    let slots = slots(&mut gpu, SLOTS, SLOT).unwrap_or_else(|e| stop("slots", e));
    let k1 = sex_pdx::get_ticks();
    let to = gpu.vram(bytes / 4096).unwrap_or_else(|e| stop("vram", e));
    let vram_ms = sex_pdx::get_ticks() - k1;
    let setup = ComputeSetup { local_memory: arena.va + ARENA, local_memory_bytes: MIB, local_per_tpc: 0, max_sm_count: MAX_SM_COUNT };
    let mut dev = Device::new(Queue(gpu), arena.va, ARENA, setup).unwrap_or_else(|_| stop("device", "arena"));
    let copy = dev.create_pipeline(&words(include_bytes!("../../../crates/sex-elope/shaders/haul.spv"))).unwrap_or_else(|_| stop("compile", "haul"));
    let fill = dev.create_pipeline(&words(include_bytes!("../wipe.spv"))).unwrap_or_else(|_| stop("compile", "wipe"));
    let per_ms = (tsc() - t0) / (sex_pdx::get_ticks() - k0).max(1);
    sex_pdx::serial_record!("[elopetest] file_mib={} load_mib={} vram_ms={} cycles_per_ms={}", size / MIB, bytes / MIB, vram_ms, per_ms);
    let to = Buffer { va: to.va, bytes: to.bytes };
    let mut b = Bench { dev, copy, fill, path, slots: &slots, to, bytes, per_ms, failed: 0, passed: 0, sealed: false };
    // `today` first and last: the drive may keep some of the file in its own memory.
    b.way("today", SLOT, 1, 0, |b| b.today());
    for (count, slot) in [(2, 32 * MIB), (3, 32 * MIB), (2, 16 * MIB), (3, 8 * MIB), (1, 32 * MIB)] {
        b.way("elope", slot, count, 0, |b| b.elope(count, slot, 0));
    }
    if b.sealed {
        b.way("seal", 32 * MIB, 2, 1, |b| b.elope(2, 32 * MIB, 1));
    }
    b.way("today", SLOT, 1, 0, |b| b.today());
    sex_pdx::serial_record!("[elopetest] complete passed={} failed={}", b.passed, b.failed);
    sex_pdx::task_finish((b.failed != 0) as u64)
}
