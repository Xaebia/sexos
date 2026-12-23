// SPDX-License-Identifier: GPL-3.0-only
//! Shared classified VT-d and RM event guards for opt-in GPU diagnostics.

use sex_gpu_nv::{rm::Session, Clock, Error};
use sex_pdx::{dma_lend::{self, VtdFaultCounts}, serial_record as log};

use super::{park, reject_unimplemented_requests, Bar0, Tsc};

pub(super) const QUIET_MS: u64 = 250;
const PREFLIGHT_MS: u64 = 5_000;
const TIMER_SLICE_MS: u64 = 10;
const EVENT_BUDGET: u32 = 64;

pub(super) fn snapshot(label: &str) -> Result<VtdFaultCounts, Error> {
    drained_snapshot(label)?.ok_or(Error::Gsp("VT-d fault record pending during GPU diagnostic"))
}

fn drained_snapshot(label: &str) -> Result<Option<VtdFaultCounts>, Error> {
    let counters = match dma_lend::drained_vtd_fault_counts() {
        Ok(counters) => counters,
        Err(dma_lend::VTD_PENDING) => return Ok(None),
        Err(dma_lend::VTD_ACTIVE_LOANS) => return Err(Error::Gsp("VT-d DMA loans are active")),
        Err(_) => return Err(Error::Gsp("Intel VT-d drained fault classification unavailable")),
    };
    if counters.unit_overflows.is_none() {
        return Err(Error::Gsp("Intel VT-d unit overflow count unavailable"));
    }
    if counters.domain == 0 {
        return Err(Error::Gsp("invalid VT-d DMA domain"));
    }
    if counters.drained != counters.page_zero_reads {
        log!("{} vtd did={} drained={} classified_zero={}",
            label, counters.domain, counters.drained, counters.page_zero_reads);
        return Err(Error::Gsp("VT-d faults outside classified page-zero reads"));
    }
    Ok(Some(counters))
}

pub(super) struct GuardClock(pub(super) VtdFaultCounts, pub(super) &'static str);

/// Set once programs are being served. Before that every blocked access means a
/// driver bug and stops the diagnostic. Afterwards the GPU runs programs' work: an
/// access the IOMMU blocked (x17 v607: a program died while the GPU still read its
/// memory) hurt nobody, and must not stop every other program. It is logged; if the
/// GPU cannot go on with it, RM's robust-channel notice names the lane.
static SERVING: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

#[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
pub(super) fn serve_programs() {
    SERVING.store(true, core::sync::atomic::Ordering::Relaxed);
}

impl GuardClock {
    fn check_serving(&self) -> Result<(), Error> {
        use core::sync::atomic::{AtomicU64, Ordering};
        static SEEN: AtomicU64 = AtomicU64::new(0);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let counts = match dma_lend::drained_vtd_fault_counts() {
            Ok(counts) => counts,
            Err(dma_lend::VTD_PENDING) => return Ok(()),
            Err(_) => return Err(Error::Gsp("Intel VT-d drained fault classification unavailable")),
        };
        if counts.domain != self.0.domain {
            return Err(Error::Gsp("VT-d domain changed while serving programs"));
        }
        let new = counts.drained.wrapping_sub(self.0.drained);
        if new != SEEN.swap(new, Ordering::Relaxed) && SAID.fetch_add(1, Ordering::Relaxed) < 32 {
            log!("{} phase=blocked_access total={} page_zero={} overflows={:?} serving=1",
                self.1, new, counts.page_zero_reads, counts.unit_overflows);
        }
        Ok(())
    }

    pub(super) fn check(&self) -> Result<(), Error> {
        if SERVING.load(core::sync::atomic::Ordering::Relaxed) {
            return self.check_serving();
        }
        let current = snapshot(self.1)?;
        if current != self.0 {
            log!("{} vtd_changed did={}->{} drained={}->{} zero={}->{} pfo={:?}->{:?}",
                self.1, self.0.domain, current.domain, self.0.drained, current.drained,
                self.0.page_zero_reads, current.page_zero_reads,
                self.0.unit_overflows, current.unit_overflows);
            return Err(Error::Gsp("VT-d counters changed during GPU diagnostic"));
        }
        Ok(())
    }

    pub(super) fn pause(&self) -> Result<(), Error> {
        self.pause_for(TIMER_SLICE_MS)
    }

    pub(super) fn pause_for(&self, ticks: u64) -> Result<(), Error> {
        if !SERVING.load(core::sync::atomic::Ordering::Relaxed) {
            reject_unimplemented_requests();
            return self.wait_for(ticks);
        }
        // Programs' calls stay in the inbox for the serve loop. Refusing them here threw
        // away what a game submitted while another program's lane was repaired, and it
        // waited for that work for good (x17 v625, v627). A waiting call ends each sleep
        // at once, so the time is counted.
        let started = sex_pdx::get_ticks();
        loop {
            let spent = sex_pdx::get_ticks().wrapping_sub(started);
            if spent >= ticks {
                return self.check();
            }
            self.wait_for(ticks - spent)?;
            sex_pdx::sys_yield();
        }
    }

    /// The active NVK dispatcher owns PD53 while waiting for completion.
    #[cfg(any(feature = "nvk-submit-service", feature = "nvk-resource-v2-plan", feature = "nvk-program-service"))]
    pub(super) fn wait(&self) -> Result<(), Error> {
        self.wait_for(TIMER_SLICE_MS)
    }

    fn wait_for(&self, ticks: u64) -> Result<(), Error> {
        sex_pdx::sys_wait_self_ticks(ticks).map_err(|_| Error::Gsp("GPU diagnostic timer failed"))?;
        self.check()
    }
}

impl Clock for GuardClock {
    fn checkpoint(&mut self) -> Result<(), Error> { self.check() }

    fn delay_us(&mut self, us: u32) {
        if let Err(error) = self.check() {
            #[cfg(feature = "diagnostic-ce2-irq-msi")]
            let _ = sex_pdx::device::irq_mask(sex_pdx::nvidia_gpu::SLOT, 0);
            #[cfg(all(feature = "diagnostic-sysmem-sweep", not(feature = "diagnostic-gsp-reload")))]
            super::copy_status::stop(error);
            // An RM reply is outstanding. Park without issuing further RPCs.
            log!("{} stopped waiting_for_rm reason={:?} pool=retained", self.1, error);
            park();
        }
        #[cfg(all(feature = "diagnostic-sysmem-sweep", not(feature = "diagnostic-gsp-reload")))]
        super::copy_status::poll_waiting();
        Tsc.delay_us(us);
    }
}

pub(super) fn check_events(
    session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock,
) -> Result<(), Error> {
    if session.poll_events(bar0, clock, EVENT_BUDGET)? == EVENT_BUDGET || session.first_fault().is_some() {
        report_first_fault(session);
        return Err(Error::Gsp("RM fault or event backlog during GPU diagnostic"));
    }
    clock.check()
}

/// [`check_events`] for one program lane: a notice that names another lane, or
/// names nobody yet, is left for the serve loop and is not this lane's error.
#[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
pub(super) fn lane_events(
    session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock,
    slot: Option<sex_gpu_nv::program_slot::ProgramSlot>,
) -> Result<(), Error> {
    use sex_gpu_nv::rc_fault::{route, FaultRoute};
    let Some(slot) = slot else { return check_events(session, bar0, clock) };
    // A longer backlog (a fault brings a burst of log messages) goes on at the next call.
    session.poll_events(bar0, clock, EVENT_BUDGET)?;
    match session.first_fault().map(|notice| route(&notice)) {
        Some(FaultRoute::Lane(named)) if named == slot => Err(Error::Gsp("this lane's channel faulted")),
        Some(FaultRoute::Global) => {
            report_first_fault(session);
            Err(Error::Gsp("GPU fault that names no lane"))
        }
        _ => clock.check(),
    }
}

/// Once per boot: what GSP-RM said about the first fault (the robust-channel notice
/// and its Xid text, e.g. which SM exception a shader raised).
fn report_first_fault(session: &Session<'_, '_>) {
    use core::sync::atomic::{AtomicBool, Ordering};
    static SAID: AtomicBool = AtomicBool::new(false);
    if SAID.swap(true, Ordering::Relaxed) {
        return;
    }
    log!("[nvidia.rm.fault] first={:?}", session.first_fault());
    if let Some(e) = session.first_error_log() {
        let text = core::str::from_utf8(&e.text[..e.text_len as usize]).unwrap_or("?");
        log!("[nvidia.rm.xid] exception={} runlist={} chid={} text={}", e.exception, e.runlist, e.chid, text);
    }
}

pub(super) fn establish_baseline(session: &mut Session<'_, '_>, bar0: &mut Bar0, label: &str) -> Result<VtdFaultCounts, Error> {
    let started = sex_pdx::get_ticks();
    let mut candidate = None;
    loop {
        if session.poll_events(bar0, &mut Tsc, EVENT_BUDGET)? == EVENT_BUDGET || session.first_fault().is_some() {
            return Err(Error::Gsp("RM fault or event backlog before GPU diagnostic"));
        }
        let current = drained_snapshot(label)?;
        let now = sex_pdx::get_ticks();
        match (current, candidate) {
            (Some(current), Some((previous, since))) if current == previous => {
                if now.wrapping_sub(since) >= QUIET_MS {
                    return Ok(current);
                }
            }
            (current, _) => candidate = current.map(|counts| (counts, now)),
        }
        if now.wrapping_sub(started) >= PREFLIGHT_MS {
            return Err(Error::Gsp("VT-d did not reach a quiet preflight window"));
        }
        reject_unimplemented_requests();
        sex_pdx::sys_wait_self_ticks(TIMER_SLICE_MS).map_err(|_| Error::Gsp("GPU diagnostic timer failed"))?;
    }
}
