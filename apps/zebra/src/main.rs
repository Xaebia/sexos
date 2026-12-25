// SPDX-License-Identifier: GPL-3.0-only
//! Zebra on SexOS: the same runner as on any other system (`zebra info|run|serve|bench`),
//! built on SexOS's standard library. `run +net zebra serve MODEL.gguf` answers the
//! OpenAI-compatible API on 127.0.0.1:8080 for Vegavis and other local programs.
use std::sync::Arc;

use sex_satin::device::Queue;
use sex_satin_v3::{Gpu, Queue as V3Queue};
use zebra_cli::{GpuBackend, ModelFile};
use zebra_satin::{Direct, Platform, Region, SatinModel};

/// The RTX 3070 through PD53's NVK v3 lanes.
struct V3(V3Queue);

// SAFETY: the session is only ever used by the one thread holding the back end's lock.
unsafe impl Send for V3 {}

impl Queue for V3 {
    fn write(&mut self, va: u64, words: &[u32]) {
        self.0.write(va, words)
    }
    fn read(&mut self, va: u64, out: &mut [u32]) {
        self.0.read(va, out)
    }
    fn execute(&mut self, va: u64, words: u32) -> Result<(), &'static str> {
        self.0.execute(va, words)
    }
    fn start(&mut self, va: u64, words: u32) -> Result<u64, &'static str> {
        self.0.start(va, words)
    }
    fn wait(&mut self, ticket: u64) -> Result<(), &'static str> {
        self.0.wait(ticket)
    }
}

/// One slot fills from the drive while the GPU takes the other (measured on the x17: more
/// or larger ones are no faster by more than 4%).
const SLOTS: usize = 2;
const SLOT_BYTES: u64 = 16 << 20;

/// The model file, read into pinned slots.
struct File {
    path: Vec<u8>,
    slots: Vec<sex_satin_v3::Region>,
}

impl sex_elope::Source for File {
    fn read(&mut self, offset: u64, slot: usize, bytes: u64, raw: bool, sums: &mut [u8]) -> Result<sex_elope::Got, u64> {
        sex_elope::sexos::File::new(&self.path, &self.slots).read(offset, slot, bytes, raw, sums)
    }
}

/// Address space for a model file of which only a part is read.
fn reserve(len: usize) -> Option<*mut u8> {
    let pages = (len as u64).div_ceil(sex_pdx::program_memory::PAGE);
    sex_pdx::program_memory::reserve(pages).ok().map(|at| at as *mut u8)
}

impl Platform for V3 {
    fn sysmem(&mut self, pages: u64) -> Result<Region, String> {
        let r = self.0 .0.sysmem(pages).map_err(String::from)?;
        Ok(Region { va: r.va, bytes: r.bytes })
    }
    fn vram(&mut self, pages: u64) -> Result<Region, String> {
        let r = self.0 .0.vram(pages).map_err(String::from)?;
        Ok(Region { va: r.va, bytes: r.bytes })
    }
    fn sizes(&self) -> (u64, u64) {
        (8192, 4096)
    }
    fn direct(&mut self, path: &str) -> Result<Option<Direct>, String> {
        // Files takes the path as std::fs would send it.
        let path = sex_std::path::resolve(path.as_bytes()).map_err(|_| "path")?;
        let slots = sex_elope::sexos::slots(&mut self.0 .0, SLOTS, SLOT_BYTES)?;
        let regions = slots.iter().map(|r| Region { va: r.va, bytes: r.bytes }).collect();
        Ok(Some(Direct { slots: regions, source: Box::new(File { path, slots }) }))
    }
    fn log(&self, line: &str) {
        eprintln!("{line}");
        sex_pdx::serial_record!("{}", line);
    }
    fn now_ms(&self) -> u64 {
        sex_pdx::get_ticks()
    }
    fn pieces(&self) -> usize {
        self.0 .0.pieces()
    }
}

fn rtx(m: &zebra::model::Model<'_>, file: &ModelFile<'_>) -> Result<Arc<dyn GpuBackend>, String> {
    let gpu = Gpu::open().map_err(|e| {
        sex_pdx::serial_record!("[zebra.gpu] fail step=open why={}", e);
        String::from(e)
    })?;
    SatinModel::from_file(m, file, V3(V3Queue(gpu)))
}

fn main() {
    sex_std::name_window(b"Zebra");
    // The GPU's replies and the network's share this program's one inbox: whichever
    // task takes the other's message keeps it in the mailbox for its owner.
    sex_satin_v3::share_inbox(sex_satin_v3::Inbox { take: |f| sex_app::mailbox::take(f), put: sex_app::mailbox::put });
    // `run` and `serve` on the RTX 3070 through Satin when the GPU service has a lane
    // free (--cpu keeps the CPU).
    if matches!(std::env::args().nth(1).as_deref(), Some("run" | "serve")) {
        zebra_cli::set_gpu_factory(rtx);
        zebra_cli::set_reserve(reserve);
    }
    zebra_cli::main()
}
