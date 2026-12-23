//! What the firmware says about clocks, P-state and temperature while Vulkan
//! programs run (`[nvidia.clock]`). Reads only; nothing here sets a clock or limit.

use crate::Bar0;
use sex_gpu_nv::rm::{ClockNow, Session, CLK_DOMAIN_GRAPHICS, CLK_DOMAIN_MEMORY};
use sex_gpu_nv::Clock;
use sex_pdx::serial_record as log;

const EVERY_MS: u64 = 2_000;
/// Half an hour of Vulkan use per start, then the readout ends.
const READS: u32 = 900;
/// Quiet reads between two log lines when nothing changed.
const REPEAT: u32 = 15;
const STEP_KHZ: u32 = 40_000;
/// Words of the per-limit counters worth logging (the rest stayed zero on the x17).
const LIMIT_WORDS: usize = 96;

pub(super) struct Readout { last: u64, reads: u32, quiet: u32, shown: Option<(u32, ClockNow)> }

impl Readout {
    pub(super) const fn new() -> Self { Self { last: 0, reads: 0, quiet: 0, shown: None } }

    /// Called after a program's call was answered; reads at most every two seconds.
    pub(super) fn tick(&mut self, s: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut impl Clock) {
        let now = sex_pdx::get_ticks();
        if self.reads >= READS || (self.reads != 0 && now.wrapping_sub(self.last) < EVERY_MS) { return; }
        self.last = now;
        self.reads += 1;
        let read = (|| {
            let pstate = s.pstate_now(bar0, clock)?;
            let gpu = s.clock_now(bar0, clock, CLK_DOMAIN_GRAPHICS)?;
            let mem = s.clock_now(bar0, clock, CLK_DOMAIN_MEMORY)?;
            Ok::<_, sex_gpu_nv::Error>((pstate, gpu, mem, s.temperature_now(bar0, clock)?))
        })();
        let (pstate, gpu, mem, celsius) = match read {
            Ok(r) => r,
            Err(e) => {
                log!("[nvidia.clock] unavailable reason={:?}", e);
                self.reads = READS;
                return;
            }
        };
        let changed = self.shown.is_none_or(|(p, g)| p != pstate
            || g.target.abs_diff(gpu.target) >= STEP_KHZ || g.measured.abs_diff(gpu.measured) >= STEP_KHZ);
        self.quiet += 1;
        if !changed && self.quiet < REPEAT { return; }
        self.quiet = 0;
        self.shown = Some((pstate, gpu));
        log!("[nvidia.clock] pstate_mask={:#x} gpu_mhz={}/{}/{} mem_mhz={}/{}/{} celsius={} order=target/effective/measured",
            pstate, gpu.target / 1000, gpu.effective / 1000, gpu.measured / 1000,
            mem.target / 1000, mem.effective / 1000, mem.measured / 1000, celsius);
        match s.limit_times::<LIMIT_WORDS>(bar0, clock) {
            Ok(words) => for (row, w) in words.chunks_exact(8).enumerate() {
                if w.iter().any(|&x| x != 0) { log!("[nvidia.clock.limits] word={} {:x?}", row * 8, w); }
            },
            Err(e) => log!("[nvidia.clock.limits] unavailable reason={:?}", e),
        }
    }
}
