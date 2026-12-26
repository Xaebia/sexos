// SPDX-License-Identifier: GPL-3.0-only
//! Background work in Files: copying, moving between disks, deleting forever and
//! checksumming, one piece at a time between keys, so the window stays usable, shows
//! progress, and Esc stops it.
//!
//! A file being copied is written under a hidden `.NAME.part` name and gets its real
//! name only when every byte is there, so a cancelled copy, a closed window or a power
//! cut never leaves a file that looks whole but is not. Cancelling removes everything
//! the job made.

use alloc::collections::VecDeque;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};
use loom_core::journal::TransferProgress;
use sex_app::files;
use sex_app::Window;
use sha2::{Digest, Sha256};

use crate::{at, base, human, join, parent, shown};

/// Transfer piece size: 1 MiB page-aligned so `sex_app::files::read_at` hits zero-copy
/// `READ_DIRECT` (`DIRECT_MIN = 1 MiB`) and `write_at` saturates `IO_MAX` (252 KiB).
const PIECE: usize = 1 << 20;
const PAGE_ALIGN: usize = 4096;
static TRANSFER_IDS: AtomicU64 = AtomicU64::new(1);

fn ensure_aligned_buf(buf: &mut Vec<u8>) -> usize {
    let need = PIECE + PAGE_ALIGN;
    if buf.len() != need {
        *buf = vec![0u8; need];
    }
    let addr = buf.as_ptr() as usize;
    (PAGE_ALIGN - (addr % PAGE_ALIGN)) % PAGE_ALIGN
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind { Copy, Move, Delete, Sum }

enum Step {
    MakeDir(Vec<u8>),
    /// Copies `from` into `part`, then renames `part` to `to`.
    CopyFile { from: Vec<u8>, part: Vec<u8>, to: Vec<u8>, size: u64, offset: u64, started: bool, hash: Option<Sha256> },
    /// Verifies committed destination size + SHA-256 readback before any move deletes source.
    VerifyFile { path: Vec<u8>, expected_size: u64, expected_sha256: [u8; 32], offset: u64, hash: Sha256 },
    Remove(Vec<u8>),
    Sum { path: Vec<u8>, size: u64, offset: u64 },
}

pub enum Outcome {
    Running,
    Done(Kind, String),
    Failed(Kind, String),
}

pub struct Job {
    pub kind: Kind,
    /// What it is about, as shown: the top file or folder.
    pub what: Vec<u8>,
    pub from: Vec<u8>,
    pub to: Vec<u8>,
    steps: VecDeque<Step>,
    /// Paths this job created, in order: removed in reverse on cancel.
    made: Vec<Vec<u8>>,
    /// The `.part` file being written now, if any.
    open_part: Option<Vec<u8>>,
    pub done: u64,
    pub total: u64,
    removed: u64,
    items_done: u32,
    started_at: u64,
    hash: Option<Sha256>,
    buf: Vec<u8>,
    /// Steps after this many remain only removing the source of a move: past the
    /// point where cancelling could keep both copies safe.
    pub committed: bool,
    pub transfer: TransferProgress,
}

fn ticks() -> u64 { sex_pdx::get_ticks() }

/// The hidden name a file is written under until it is whole.
fn part_name(to: &[u8]) -> Vec<u8> {
    let mut name = b".".to_vec();
    name.extend_from_slice(base(to));
    name.extend_from_slice(b".part");
    join(&parent(to), &name)
}

/// Every file and folder under `from`, in an order where folders come before their
/// contents (`pre`) or after them (`!pre`).
fn walk(window: &mut Window, from: &[u8], pre: bool, out: &mut Vec<(Vec<u8>, bool, u64)>) -> Result<(), u8> {
    let st = files::stat(window, &at(from))?;
    if st.dir {
        if pre { out.push((from.to_vec(), true, 0)); }
        for e in files::list(window, &at(from))? { walk(window, &join(from, &e.name), pre, out)?; }
        if !pre { out.push((from.to_vec(), true, 0)); }
    } else {
        out.push((from.to_vec(), false, st.size));
    }
    Ok(())
}

impl Job {
    fn new(kind: Kind, what: &[u8], from: &[u8], to: &[u8]) -> Self {
        let started_at = ticks();
        let tid = TRANSFER_IDS.fetch_add(1, Ordering::Relaxed);
        Job { kind, what: what.to_vec(), from: from.to_vec(), to: to.to_vec(), steps: VecDeque::new(), made: Vec::new(), open_part: None,
              done: 0, total: 0, removed: 0, items_done: 0, started_at, hash: None, buf: Vec::new(), committed: false,
              transfer: TransferProgress::new(tid, what, 0, 1, started_at) }
    }

    fn plan_copy(&mut self, window: &mut Window, from: &[u8], to: &[u8]) -> Result<(), u8> {
        let mut all = Vec::new();
        walk(window, from, true, &mut all)?;
        for (path, dir, size) in all {
            let dest = { let mut d = to.to_vec(); d.extend_from_slice(&path[from.len()..]); d };
            if dir { self.steps.push_back(Step::MakeDir(dest)); }
            else {
                let verify_hash = (self.kind == Kind::Move).then(Sha256::new);
                self.total += size;
                self.steps.push_back(Step::CopyFile { from: path, part: part_name(&dest), to: dest, size, offset: 0, started: false, hash: verify_hash });
            }
        }
        self.transfer.bytes_total = self.total;
        self.transfer.items_total = self.steps.len() as u32;
        Ok(())
    }
    fn plan_remove(&mut self, window: &mut Window, path: &[u8]) -> Result<(), u8> {
        let mut all = Vec::new();
        walk(window, path, false, &mut all)?;
        for (p, _, _) in all { self.steps.push_back(Step::Remove(p)); }
        Ok(())
    }

    /// Copies `from` (a file or folder) to `to`, which must not exist yet.
    pub fn copy(window: &mut Window, from: &[u8], to: &[u8]) -> Result<Self, u8> {
        let mut job = Job::new(Kind::Copy, base(to), from, to);
        job.plan_copy(window, from, to)?;
        Ok(job)
    }
    /// Moves between disks: copies, then removes the source once every copy is whole.
    pub fn move_across(window: &mut Window, from: &[u8], to: &[u8]) -> Result<Self, u8> {
        let mut job = Job::new(Kind::Move, base(to), from, to);
        job.plan_copy(window, from, to)?;
        job.plan_remove(window, from)?;
        job.transfer.items_total = job.steps.len() as u32;
        Ok(job)
    }
    /// Deletes each of `paths` and everything inside them, for good.
    pub fn delete(window: &mut Window, what: &[u8], paths: &[Vec<u8>]) -> Result<Self, u8> {
        let mut job = Job::new(Kind::Delete, what, b"", b"");
        for p in paths { job.plan_remove(window, p)?; }
        job.total = job.steps.len() as u64;
        job.transfer.bytes_total = job.total;
        job.transfer.items_total = job.steps.len() as u32;
        Ok(job)
    }
    /// Reads a file through and gives its SHA-256.
    pub fn checksum(window: &mut Window, path: &[u8]) -> Result<Self, u8> {
        let st = files::stat(window, &at(path))?;
        if st.dir { return Err(sex_pdx::fs::IS_DIR); }
        let mut job = Job::new(Kind::Sum, base(path), path, b"");
        job.total = st.size;
        job.transfer.bytes_total = st.size;
        job.transfer.items_total = 1;
        job.hash = Some(Sha256::new());
        job.steps.push_back(Step::Sum { path: path.to_vec(), size: st.size, offset: 0 });
        Ok(job)
    }

    /// Does one piece of work. Call again until it is not `Running`.
    pub fn step(&mut self, window: &mut Window) -> Outcome {
        match self.step_inner(window) {
            Ok(true) => {
                self.transfer.update(self.done, self.items_done, ticks());
                Outcome::Running
            }
            Ok(false) => {
                self.transfer.complete();
                Outcome::Done(self.kind, self.summary())
            }
            Err(e) => {
                let why = shown(files::message(e)).into();
                // A copy that failed is cleaned like a cancelled one; a move keeps
                // its source whenever the copy did not finish.
                if self.kind != Kind::Delete && self.kind != Kind::Sum && !self.committed { self.undo_made(window); }
                self.transfer.fail();
                Outcome::Failed(self.kind, why)
            }
        }
    }

    fn step_inner(&mut self, window: &mut Window) -> Result<bool, u8> {
        let Some(step) = self.steps.front_mut() else { return Ok(false) };
        match step {
            Step::MakeDir(path) => {
                let path = core::mem::take(path);
                files::mkdir(window, &at(&path))?;
                self.made.push(path);
                self.items_done = self.items_done.saturating_add(1);
                self.steps.pop_front();
            }
            Step::CopyFile { from, part, to, size, offset, started, hash } => {
                if !*started {
                    // Resume from an existing `.part` ONLY when its prefix bytes match `from`;
                    // otherwise remove and start cleanly from offset 0.
                    let mut resumed = 0u64;
                    if let Ok(pst) = files::stat(window, &at(part)) {
                        if !pst.dir && pst.size > 0 && pst.size <= *size {
                            if self.buf.len() != PIECE { self.buf = vec![0u8; PIECE]; }
                            let mut src_check = vec![0u8; PIECE];
                            let mut pos = 0u64;
                            let mut ok = true;
                            let mut h = hash.as_ref().map(|_| Sha256::new());
                            while pos < pst.size {
                                let want = ((pst.size - pos) as usize).min(PIECE);
                                let sn = files::read_at(window, &at(from), pos, &mut src_check[..want]).unwrap_or(0);
                                let pn = files::read_at(window, &at(part), pos, &mut self.buf[..want]).unwrap_or(0);
                                if sn == 0 || sn != pn || src_check[..sn] != self.buf[..pn] {
                                    ok = false;
                                    break;
                                }
                                if let Some(h) = h.as_mut() { h.update(&src_check[..sn]); }
                                pos += sn as u64;
                            }
                            if ok && pos == pst.size {
                                *hash = h;
                                resumed = pst.size;
                            }
                        }
                    }
                    if resumed == 0 {
                        let _ = files::remove(window, &at(part));
                        files::create(window, &at(part))?;
                    }
                    *offset = resumed;
                    self.done += resumed;
                    *started = true;
                    self.open_part = Some(part.clone());
                }
                if *offset < *size {
                    let align = ensure_aligned_buf(&mut self.buf);
                    let want = ((*size - *offset) as usize).min(PIECE);
                    let n = files::read_at(window, &at(from), *offset, &mut self.buf[align..align + want])?;
                    if n == 0 { return Err(sex_pdx::fs::IO); }
                    if let Some(h) = hash.as_mut() { h.update(&self.buf[align..align + n]); }
                    let wrote = files::write_at(window, &at(part), *offset, &self.buf[align..align + n])?;
                    if wrote < n { return Err(sex_pdx::fs::NO_SPACE); }
                    *offset += n as u64;
                    self.done += n as u64;
                }
                if *offset >= *size {
                    files::rename(window, &at(part), &at(to))?;
                    let final_to = core::mem::take(to);
                    self.made.push(final_to.clone());
                    self.open_part = None;
                    self.items_done = self.items_done.saturating_add(1);
                    let verify_step = if self.kind == Kind::Move {
                        hash.take().map(|h| {
                            let expected_sha256: [u8; 32] = h.finalize().into();
                            Step::VerifyFile { path: final_to, expected_size: *size, expected_sha256, offset: 0, hash: Sha256::new() }
                        })
                    } else {
                        None
                    };
                    self.steps.pop_front();
                    if let Some(vs) = verify_step {
                        self.steps.push_front(vs);
                    } else if self.kind == Kind::Move && !self.steps.iter().any(|s| matches!(s, Step::CopyFile { .. } | Step::VerifyFile { .. } | Step::MakeDir(_))) {
                        let _ = files::sync(window);
                        self.committed = true;
                    }
                }
            }
            Step::VerifyFile { path, expected_size, expected_sha256, offset, hash } => {
                if *offset == 0 {
                    let st = files::stat(window, &at(path))?;
                    if st.dir || st.size != *expected_size {
                        return Err(sex_pdx::fs::IO);
                    }
                }
                if *offset < *expected_size {
                    if self.buf.len() != PIECE { self.buf = vec![0u8; PIECE]; }
                    let want = ((*expected_size - *offset) as usize).min(PIECE);
                    let n = files::read_at(window, &at(path), *offset, &mut self.buf[..want])?;
                    if n == 0 { return Err(sex_pdx::fs::IO); }
                    hash.update(&self.buf[..n]);
                    *offset += n as u64;
                }
                if *offset >= *expected_size {
                    let got: [u8; 32] = hash.clone().finalize().into();
                    if &got != expected_sha256 {
                        return Err(sex_pdx::fs::IO);
                    }
                    self.steps.pop_front();
                    // Every moved file is now verified (size + SHA-256) before removing any source.
                    if self.kind == Kind::Move && !self.steps.iter().any(|s| matches!(s, Step::CopyFile { .. } | Step::VerifyFile { .. } | Step::MakeDir(_))) {
                        let _ = files::sync(window);
                        self.committed = true;
                    }
                }
            }
            Step::Remove(path) => {
                let path = core::mem::take(path);
                files::remove(window, &at(&path))?;
                self.removed += 1;
                self.items_done = self.items_done.saturating_add(1);
                if self.kind == Kind::Delete { self.done += 1; }
                self.steps.pop_front();
            }
            Step::Sum { path, size, offset } => {
                let align = ensure_aligned_buf(&mut self.buf);
                let want = ((*size - *offset) as usize).min(PIECE);
                if want > 0 {
                    let n = files::read_at(window, &at(path), *offset, &mut self.buf[align..align + want])?;
                    if n == 0 { return Err(sex_pdx::fs::IO); }
                    self.hash.as_mut().unwrap().update(&self.buf[align..align + n]);
                    *offset += n as u64;
                    self.done += n as u64;
                }
                if *offset >= *size {
                    self.items_done = self.items_done.saturating_add(1);
                    self.steps.pop_front();
                }
            }
        }
        if self.steps.is_empty() { let _ = files::sync(window); return Ok(false); }
        Ok(true)
    }

    /// Removes the half-written file and everything this job made, newest first.
    fn undo_made(&mut self, window: &mut Window) {
        if let Some(part) = self.open_part.take() { let _ = files::remove(window, &at(&part)); }
        while let Some(p) = self.made.pop() { let _ = files::remove(window, &at(&p)); }
        let _ = files::sync(window);
    }

    /// Stops the job. Returns what was kept, as shown to the person.
    pub fn cancel(&mut self, window: &mut Window) -> String {
        let label: String = shown(&self.what).into();
        let s = match self.kind {
            Kind::Copy => { self.undo_made(window); format!("Stopped copying {}: nothing half-copied was left.", label) }
            Kind::Move if !self.committed => { self.undo_made(window); format!("Stopped moving {}: it is still where it was.", label) }
            Kind::Move => return format!("Moving {}: almost done, finishing.", label),
            Kind::Delete => format!("Stopped deleting: {} items were already gone.", self.removed),
            Kind::Sum => format!("Stopped checking {}.", label),
        };
        self.transfer.cancel();
        self.steps.clear();
        let _ = files::sync(window);
        s
    }
    /// True when Esc can no longer stop it.
    pub fn finishing(&self) -> bool { self.kind == Kind::Move && self.committed }

    pub fn sha256(&self) -> Option<String> {
        let h = self.hash.clone()?.finalize();
        let mut s = String::with_capacity(64);
        for b in h.iter() { s.push_str(&format!("{:02x}", b)); }
        Some(s)
    }
    fn elapsed_ms(&self) -> u64 { ticks().saturating_sub(self.started_at).max(1) }
    fn rate(&self) -> String {
        let per_s = if self.transfer.throughput_bps > 0 {
            self.transfer.throughput_bps
        } else {
            self.done * 1000 / self.elapsed_ms()
        };
        format!("{}/s", human(per_s))
    }

    fn summary(&self) -> String {
        match self.kind {
            Kind::Copy => format!("Copied {} ({}).", shown(&self.what), human(self.total)),
            Kind::Move => format!("Moved {} ({}).", shown(&self.what), human(self.total)),
            Kind::Delete => format!("Deleted {} for good ({} items).", shown(&self.what), self.removed),
            Kind::Sum => format!("{}: {}  SHA-256 {}", shown(&self.what), human(self.total), self.sha256().unwrap_or_default()),
        }
    }

    /// What the job is doing, for the status bar: "Copying big.bin  12 MB of 40 MB, 9 MB/s ETA 3s".
    pub fn label(&self) -> String {
        let verb = match self.kind { Kind::Copy => "Copying", Kind::Move => "Moving", Kind::Delete => "Deleting", Kind::Sum => "Checking" };
        let amount = match self.kind {
            Kind::Delete => format!("{} of {} items", self.done, self.total),
            _ => {
                let eta = crate::actions::format_transfer_eta(&self.transfer);
                if eta.is_empty() { format!("{} of {}, {}", human(self.done), human(self.total), self.rate()) }
                else { format!("{} of {}, {} {}", human(self.done), human(self.total), self.rate(), eta) }
            }
        };
        let stop = if self.finishing() { "  (finishing)" } else { "" };
        format!("{} {}  {}{}", verb, shown(&self.what), amount, stop)
    }
    pub fn percent(&self) -> u64 { (self.transfer.fraction_permille() / 10) as u64 }
}
