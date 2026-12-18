// SPDX-License-Identifier: GPL-3.0-only
//! AWCC & ACPI power/thermal/fan CLI commands (`power`, `profile [NAME]`, `fan`).
//!
//! Reads live sensors and CPU profile via `sex_pdx::power` (syscall 84, `SENSE|PROFILE`),
//! switches CPU + Alienware Command Center thermal profiles via `CTL_PROFILE` / `CTL_THERMAL_PROFILE`,
//! and surfaces AWCC fan RPMs, temperatures, and available profiles from `sexacpi`.

use crate::sweep_math::{decikelvin_to_celsius_tenths, parse_profile_name};
use crate::Scrollback;
use sex_pdx::power as p;

struct Text {
    buf: [u8; 160],
    len: usize,
}
impl core::fmt::Write for Text {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let take = s.len().min(self.buf.len() - self.len);
        self.buf[self.len..self.len + take].copy_from_slice(&s.as_bytes()[..take]);
        self.len += take;
        Ok(())
    }
}
macro_rules! say { ($sb:expr, $($arg:tt)*) => {{
    let mut t = Text { buf: [0; 160], len: 0 };
    let _ = core::fmt::Write::write_fmt(&mut t, format_args!($($arg)*));
    $sb.push(&t.buf[..t.len.min(110)]);
    sex_pdx::serial_record!("[spindle.power.line] {}", core::str::from_utf8(&t.buf[..t.len]).unwrap_or("?"));
}}}

fn cpu_profile_name(v: Option<u8>) -> &'static str {
    match v {
        Some(p::PROFILE_PERFORMANCE) => "performance",
        Some(p::PROFILE_BALANCED) => "balanced",
        Some(p::PROFILE_SAVER) => "saver",
        _ => "unknown",
    }
}

/// `power`: shows CPU profile, AC, battery, ACPI temps, and AWCC fans/temps/profile.
pub fn power_command(sb: &mut Scrollback) {
    match p::info() {
        Ok(info) => {
            let hwp = if info.flags & p::HWP != 0 { "hwp" } else if info.flags & p::CPPC != 0 { "cppc" } else { "fixed" };
            let mwait = if info.flags & p::MWAIT_IDLE != 0 { "mwait" } else { "hlt" };
            let aml = if info.flags & p::AML != 0 { "ok" } else if info.flags & p::AML_QUARANTINED != 0 { "quarantined" } else { "none" };
            say!(
                sb,
                "power: cpu={} idle=C{}({}us,{}) aml={} bat={} thermal={} lid={}",
                hwp,
                info.idle_state,
                info.idle_latency_us,
                mwait,
                aml,
                info.batteries,
                info.thermal_zones,
                info.lids
            );
        }
        Err(e) => {
            say!(sb, "power: info unavailable (status={:#x})", e);
        }
    }

    match p::sensors() {
        Ok(s) => {
            let ac = match s.on_ac {
                Some(true) => "AC online",
                Some(false) => "on battery",
                None => "AC unknown",
            };
            let lid = match s.lid_open {
                Some(true) => "open",
                Some(false) => "closed",
                None => "n/a",
            };
            say!(
                sb,
                "  profile: {}  power: {}  lid: {}",
                cpu_profile_name(s.profile),
                ac,
                lid
            );
            if let Some(pct) = s.battery_percent {
                let state = if s.charging { "charging" } else { "discharging" };
                match (s.battery_minutes, s.battery_health) {
                    (Some(min), Some(h)) => say!(sb, "  battery: {}% ({}, {} min, health {}%)", pct, state, min, h),
                    (Some(min), None) => say!(sb, "  battery: {}% ({}, {} min)", pct, state, min),
                    (None, Some(h)) => say!(sb, "  battery: {}% ({}, health {}%)", pct, state, h),
                    (None, None) => say!(sb, "  battery: {}% ({})", pct, state),
                }
            }
            if let Some(dk) = s.hottest_decikelvin {
                let (c, t) = decikelvin_to_celsius_tenths(dk);
                if let Some(crit) = s.critical_decikelvin {
                    let (cc, ct) = decikelvin_to_celsius_tenths(crit as u32);
                    say!(sb, "  thermal: hottest {}.{} C (critical {}.{} C)", c, t, cc, ct);
                } else {
                    say!(sb, "  thermal: hottest {}.{} C", c, t);
                }
            }
            if let Some(b) = s.brightness {
                say!(sb, "  panel:   brightness {}%", b);
            }
        }
        Err(e) => {
            say!(sb, "  sensors: unavailable (status={:#x})", e);
        }
    }

    // Surface latest C-state residency and AWCC fan/temp readings from the kernel/sexacpi log.
    crate::hw_command::newest(b"[acpi.idle.residency]", sb);
    crate::hw_command::newest(b"[acpi.idle.residency.delta]", sb);
    crate::hw_command::newest(b"[acpi.idle.residency.c7_0]", sb);
    crate::hw_command::newest(b"[acpi.idle.residency.c7_1]", sb);
    let before = sb.total_lines;
    crate::hw_command::newest(b"[sexacpi.awcc]", sb);
    crate::hw_command::newest(b"[sexacpi.awcc.reading]", sb);
    crate::hw_command::newest(b"[sexacpi.awcc.set]", sb);
    if sb.total_lines == before {
        sb.push(b"  awcc:    no Alienware Command Center readings in log yet");
    }
}

/// `profile [NAME]`: queries or switches CPU + AWCC thermal profile.
pub fn profile_command(args: &[u8], sb: &mut Scrollback) {
    let mut trimmed = args;
    while let [b' ' | b'\t', rest @ ..] = trimmed { trimmed = rest; }
    while let [rest @ .., b' ' | b'\t'] = trimmed { trimmed = rest; }

    if trimmed.is_empty() {
        let cur = p::sensors().ok().and_then(|s| s.profile);
        say!(sb, "profile: current cpu={}", cpu_profile_name(cur));
        crate::hw_command::newest(b"[sexacpi.awcc.reading]", sb);
        sb.push(b"Usage: profile quiet|balanced|balanced_performance|performance|cool|low_power|gmode");
        return;
    }

    let Some(spec) = parse_profile_name(trimmed) else {
        sb.push(b"Unknown profile. Valid: quiet, balanced, balanced_performance, performance, cool, low_power, gmode");
        return;
    };

    let cpu_res = p::control(p::CTL_PROFILE, spec.cpu_profile);
    let fw_res = p::control(p::CTL_THERMAL_PROFILE, spec.thermal_kind);
    sex_pdx::serial_record!(
        "[spindle.power.profile] name={} cpu={} cpu_ok={} thermal={} fw_ok={}",
        spec.name,
        spec.cpu_profile,
        cpu_res.is_ok() as u8,
        spec.thermal_kind,
        fw_res.is_ok() as u8
    );
    match (cpu_res, fw_res) {
        (Ok(()), Ok(())) => say!(sb, "profile: set {} (CPU + AWCC firmware queued)", spec.name),
        (Ok(()), Err(e)) => say!(sb, "profile: set CPU {} (AWCC firmware status={:#x})", spec.name, e),
        (Err(e), _) => say!(sb, "profile: failed (status={:#x})", e),
    }
}

/// `fan`: shows AWCC fan inventory and live RPM / temperature readings.
pub fn fan_command(sb: &mut Scrollback) {
    let before = sb.total_lines;
    crate::hw_command::newest(b"[sexacpi.awcc]", sb);
    crate::hw_command::newest(b"[sexacpi.awcc.reading]", sb);
    crate::hw_command::newest(b"[sexacpi.awcc.set]", sb);
    if sb.total_lines == before {
        sb.push(b"fan: no AWCC fan controller detected in boot log.");
    } else {
        sb.push(b"Tip: switch fan curves with `profile quiet|balanced|performance|gmode`");
    }
}

/// `gpu nvidia auto|on|off|status|aml`: hybrid graphics for the RTX 3070 the kernel
/// parked in D3cold at boot. `auto` (the default) powers it while something uses it and
/// parks it 10 s after the last use; `on` keeps it powered; `off` keeps it parked
/// (integrated graphics only). sexacpi runs the firmware's `_ON`/`_OFF`; the kernel
/// restores the saved PCI headers. `aml` logs the firmware's power methods. Logs
/// `[sexacpi.gpu]`.
pub fn gpu_command(args: &[u8], sb: &mut Scrollback) {
    let usage = b"Usage: gpu nvidia auto|on|off|status|aml [page]";
    let mut words = args.split(|b| *b == b' ').filter(|w| !w.is_empty());
    let (Some(b"nvidia"), what) = (words.next(), words.next()) else { sb.push(usage); return; };
    // `aml N`: page N of the firmware dump (in the index bits).
    let page = words.next().and_then(|w| core::str::from_utf8(w).ok()).and_then(|w| w.parse::<u8>().ok()).unwrap_or(0).min(63);
    let (mode, said) = match what {
        Some(b"auto") => (p::DGPU_AUTO, "Hybrid graphics: the NVIDIA GPU powers on when something uses it and off 10 s after."),
        Some(b"on") => (p::DGPU_ON, "Asked the firmware to keep the NVIDIA GPU on."),
        Some(b"off") => (p::DGPU_OFF, "Asked the firmware to keep the NVIDIA GPU off (Intel graphics only)."),
        Some(b"aml") => (p::DGPU_AML | page << 2, "Logged one page of the firmware's GPU power methods: `hw sexacpi.gpu.aml` (the last line says how many pages)."),
        Some(b"status") | None => {
            crate::hw_command::newest(b"[sexacpi.gpu.policy]", sb);
            crate::hw_command::newest(b"[sexacpi.gpu.on]", sb);
            crate::hw_command::newest(b"[sexacpi.gpu]", sb);
            crate::hw_command::newest(b"[gpu.power] ", sb);
            if let Some(t) = gpu_telemetry() {
                let boost = if t.boosted != 0 { "on" } else { "off" };
                say!(
                    sb,
                    "  RTX telemetry: temp={} C  vram={}/{} MiB  boost={}  nvdec={} nvenc={} ofa={}",
                    t.temp_c,
                    t.vram_used_mib,
                    t.vram_total_mib,
                    boost,
                    t.nvdec,
                    t.nvenc,
                    t.ofa,
                );
            }
            return;
        }
        _ => { sb.push(usage); return; }
    };
    // Index 0 (bits 2..): the first GPU the kernel parked (the x17 has one).
    match p::control(p::CTL_DGPU, mode) {
        Ok(()) => say!(sb, "{} `gpu nvidia status` shows the result.", said),
        Err(e) => say!(sb, "gpu: not changed (status={:#x})", e),
    }
}

/// (Kept here, not in sex_pdx::nvidia_gpu: that file is host-included by kernel gates.)
/// Query live read-only GPU telemetry from `sexgpu-nv` (`sex_pdx::nvidia_gpu::v3::TELEMETRY`, `epoch = 0`).
///
/// Returns `None` gracefully if `sexgpu-nv` is absent, dormant, restarts, times out,
/// or returns an NVK v3 error word (`>= sex_pdx::nvidia_gpu::v3::ERROR_FLOOR`).
fn gpu_telemetry() -> Option<sex_pdx::nvidia_gpu::v3::Telemetry> {
    let w = sex_pdx::nvidia_gpu::v3::Call::Telemetry { epoch: 0 }.wire();
    let deadline = sex_pdx::get_ticks().saturating_add(250);
    let mut cur = sex_pdx::ipc_recv::pdx_call_recv(
        sex_pdx::nvidia_gpu::SWEEP_SLOT,
        w.opcode,
        w.args[0],
        w.args[1],
        w.args[2],
    )
    .ok()?;
    loop {
        if let Some(m) = cur {
            if m.type_id == 1 && m.caller_pd == sex_pdx::nvidia_gpu::GPU_PD {
                if sex_pdx::ipc_recv::is_peer_restarted(&m, sex_pdx::nvidia_gpu::GPU_PD) {
                    return None;
                }
                return sex_pdx::nvidia_gpu::v3::Telemetry::unpack(m.arg0);
            }
        }
        if sex_pdx::get_ticks() > deadline {
            return None;
        }
        cur = sex_pdx::pdx_try_listen_raw(0);
        if cur.is_none() {
            sex_pdx::sys_yield();
        }
    }
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

#[derive(Clone, Copy, Default)]
struct FaultCounts([u32; sex_suspend::SOAK_DEVICE_COUNT]);

fn scan_hardware_present_and_faults() -> (sex_suspend::DeviceHealthMask, FaultCounts) {
    use sex_suspend::SoakDevice as D;
    let mut present = sex_suspend::DeviceHealthMask::new();
    let mut faults = FaultCounts::default();
    let _ = crate::hw_command::walk(|line| {
        if contains_bytes(line, b"[sexdrive.nvme.drive]") || contains_bytes(line, b"[kernel.pci.nvme.found]") {
            present.set(D::Nvme, true, true);
        }
        if contains_bytes(line, b"[wifi.chip]") || contains_bytes(line, b"[wifi.ready]") || contains_bytes(line, b"[sexnet.wifi.") {
            present.set(D::Wifi, true, true);
        }
        if contains_bytes(line, b"[bell.hda.ready]") || contains_bytes(line, b"[bell.hda.codec]") {
            present.set(D::Hda, true, true);
        }
        if contains_bytes(line, b"[display.intel") || contains_bytes(line, b"[display.amd") {
            present.set(D::Igpu, true, true);
        }
        if contains_bytes(line, b"[nvidia.gpu]") || contains_bytes(line, b"[nvidia.rm.ready]") {
            present.set(D::Rtx, true, true);
        }
        if contains_bytes(line, b"[sexusb.xhci.") || contains_bytes(line, b"[usb.host.controller.found]") || contains_bytes(line, b"[sexusb.controllers]") {
            present.set(D::Usb, true, true);
        }
        if contains_bytes(line, b"[sexdrive.nvme.reprovision.err]")
            || (contains_bytes(line, b"[sexdrive.sleep]") && contains_bytes(line, b"ok=0"))
            || (contains_bytes(line, b"[service.restarted]") && contains_bytes(line, b"pd=2 "))
        {
            faults.0[D::Nvme.index()] = faults.0[D::Nvme.index()].saturating_add(1);
        }
        if (contains_bytes(line, b"[sexnet.sleep]") && contains_bytes(line, b"ok=0"))
            || contains_bytes(line, b"[wifi.failed]")
            || (contains_bytes(line, b"[service.restarted]") && contains_bytes(line, b"pd=13 "))
        {
            faults.0[D::Wifi.index()] = faults.0[D::Wifi.index()].saturating_add(1);
        }
        if (contains_bytes(line, b"[bell.hda.sleep]") && contains_bytes(line, b"ok=0"))
            || (contains_bytes(line, b"[service.restarted]") && contains_bytes(line, b"pd=10 "))
        {
            faults.0[D::Hda.index()] = faults.0[D::Hda.index()].saturating_add(1);
        }
        if (contains_bytes(line, b"[display.intel.sleep]") && contains_bytes(line, b"ok=0"))
            || (contains_bytes(line, b"[display.amd.backlight.sleep]") && contains_bytes(line, b"ok=0"))
            || (contains_bytes(line, b"[service.restarted]") && contains_bytes(line, b"pd=1 "))
        {
            faults.0[D::Igpu.index()] = faults.0[D::Igpu.index()].saturating_add(1);
        }
        if contains_bytes(line, b"[nvidia.sleep] wake_fault=")
            || (contains_bytes(line, b"[service.restarted]") && contains_bytes(line, b"pd=53 "))
        {
            faults.0[D::Rtx.index()] = faults.0[D::Rtx.index()].saturating_add(1);
        }
        if (contains_bytes(line, b"[sexusb.xhci.crs]") && contains_bytes(line, b"running=0"))
            || (contains_bytes(line, b"[sexusb.sleep]") && contains_bytes(line, b"running=0"))
            || (contains_bytes(line, b"[service.restarted]") && contains_bytes(line, b"pd=5 "))
        {
            faults.0[D::Usb.index()] = faults.0[D::Usb.index()].saturating_add(1);
        }
    }, crate::hw_command::Pick::All);
    (present, faults)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SoakPhase {
    Idle,
    WaitingWake,
    Cooldown,
}

/// Non-blocking 100-cycle `s2idle` / `S3` suspend soak runner.
pub struct SleepSoakRunner {
    phase: SoakPhase,
    target_s3: bool,
    wake_secs: u8,
    tracker: sex_suspend::SleepSoakTracker,
    baseline: sex_suspend::DeviceHealthMask,
    prev_faults: FaultCounts,
    cycle_started_at: u64,
    next_action_at: u64,
    wake_seq_before: u8,
}

impl SleepSoakRunner {
    pub const fn new() -> Self {
        Self {
            phase: SoakPhase::Idle,
            target_s3: false,
            wake_secs: 1,
            tracker: sex_suspend::SleepSoakTracker::new(0, 0),
            baseline: sex_suspend::DeviceHealthMask::new(),
            prev_faults: FaultCounts([0; sex_suspend::SOAK_DEVICE_COUNT]),
            cycle_started_at: 0,
            next_action_at: 0,
            wake_seq_before: 0,
        }
    }

    pub fn busy(&self) -> bool { self.phase != SoakPhase::Idle }

    pub fn next_wait_ms(&self, now: u64) -> Option<u64> {
        if self.phase == SoakPhase::Idle { return None; }
        Some(self.next_action_at.saturating_sub(now).clamp(1, 50))
    }

    fn trigger_cycle(&mut self, now: u64, sb: &mut Scrollback) -> bool {
        let Ok(s) = p::sensors() else {
            say!(sb, "sleep soak: sensors unavailable.");
            self.finish(true, sb);
            return false;
        };
        let (_, faults) = scan_hardware_present_and_faults();
        self.prev_faults = faults;
        self.wake_seq_before = s.wake_count;
        self.cycle_started_at = now;
        self.next_action_at = now + (self.wake_secs as u64).saturating_mul(1000) + 10_000;
        let arg = (self.wake_secs.clamp(1, 30)) | ((self.target_s3 as u8) << 7);
        match p::control(p::CTL_SLEEP_SOAK, arg) {
            Ok(()) => {
                self.phase = SoakPhase::WaitingWake;
                true
            }
            Err(e) => {
                say!(sb, "sleep soak: CTL_SLEEP_SOAK failed (status={:#x})", e);
                self.finish(true, sb);
                false
            }
        }
    }

    fn finish(&mut self, aborted: bool, sb: &mut Scrollback) {
        self.phase = SoakPhase::Idle;
        say!(
            sb,
            "[sleep.soak.summary] completed={} target_cycles={} aborted={} failures={} max_wake_ms={} lost={}",
            self.tracker.completed,
            self.tracker.target_cycles,
            aborted as u8,
            self.tracker.failed_cycles,
            self.tracker.max_elapsed_ms,
            self.tracker.cumulative_lost,
        );
    }

    pub fn step(&mut self, now: u64, sb: &mut Scrollback) -> bool {
        match self.phase {
            SoakPhase::Idle => false,
            SoakPhase::WaitingWake => {
                let Ok(s) = p::sensors() else { return false };
                let woke = !s.sleeping && s.wake_count != self.wake_seq_before;
                let timed_out = now >= self.next_action_at;
                if !woke && !timed_out { return false; }

                let elapsed = now.saturating_sub(self.cycle_started_at);
                let (_, faults_now) = scan_hardware_present_and_faults();
                let mut health = sex_suspend::DeviceHealthMask::new();
                for d in sex_suspend::SoakDevice::ALL {
                    let present = self.baseline.is_present(d);
                    let faulted = timed_out || faults_now.0[d.index()] > self.prev_faults.0[d.index()];
                    health.set(d, present, present && !faulted);
                }
                let tgt_enum = if self.target_s3 { sex_suspend::SleepTarget::S3 } else { sex_suspend::SleepTarget::S0ix };
                let report = self.tracker.record_cycle(
                    tgt_enum,
                    Some(sex_suspend::WakeSource::Rtc),
                    elapsed,
                    health,
                    !timed_out,
                );
                let tgt = if self.target_s3 { "s3" } else { "s0ix" };
                let b = |d: sex_suspend::SoakDevice| -> u8 {
                    if !self.baseline.is_present(d) { 1 } else { report.health.is_alive(d) as u8 }
                };
                say!(
                    sb,
                    "[sleep.soak] cycle={} target={} wake={} elapsed_ms={} nvme={} wifi={} hda={} igpu={} rtx={} usb={} lost={}",
                    report.cycle, tgt, (!timed_out) as u8, report.elapsed_ms,
                    b(sex_suspend::SoakDevice::Nvme),
                    b(sex_suspend::SoakDevice::Wifi),
                    b(sex_suspend::SoakDevice::Hda),
                    b(sex_suspend::SoakDevice::Igpu),
                    b(sex_suspend::SoakDevice::Rtx),
                    b(sex_suspend::SoakDevice::Usb),
                    report.lost_this_cycle,
                );
                if self.tracker.completed >= self.tracker.target_cycles || timed_out {
                    self.finish(timed_out, sb);
                } else {
                    self.phase = SoakPhase::Cooldown;
                    self.next_action_at = now + 250;
                }
                true
            }
            SoakPhase::Cooldown => {
                if now < self.next_action_at { return false; }
                let _ = self.trigger_cycle(now, sb);
                true
            }
        }
    }
}

pub static mut SLEEP_SOAK: SleepSoakRunner = SleepSoakRunner::new();

/// `sleep [status | soak [cycles] [s0ix|s3] | soak stop]`: inspect sleep state or run
/// an automated RTC-armed `cycles` suspend/resume soak across NVMe, Wi-Fi, HDA, iGPU, RTX, and USB.
pub fn sleep_command(args: &[u8], sb: &mut Scrollback) {
    let mut words = args.split(|b| *b == b' ').filter(|w| !w.is_empty());
    match words.next() {
        None | Some(b"status") => {
            match p::sensors() {
                Ok(s) => {
                    let lid = match s.lid_open { Some(true) => "open", Some(false) => "closed", None => "n/a" };
                    say!(
                        sb,
                        "sleep: sleeping={} lid={} docked_display={} wakes={}",
                        s.sleeping as u8, lid, s.docked_display as u8, s.wake_count
                    );
                }
                Err(e) => say!(sb, "sleep: sensors unavailable (status={:#x})", e),
            }
            crate::hw_command::newest(b"[sexacpi.suspend.cycle]", sb);
        }
        Some(b"soak") => {
            let runner = unsafe { &mut *core::ptr::addr_of_mut!(SLEEP_SOAK) };
            let next = words.next();
            if next == Some(b"stop") {
                if runner.busy() {
                    runner.finish(true, sb);
                } else {
                    sb.push(b"sleep soak: not running.");
                }
                return;
            }
            if runner.busy() {
                sb.push(b"sleep soak: already running (`sleep soak stop` cancels).");
                return;
            }
            let mut cycles: u32 = 100;
            let mut target_s3 = false;
            for tok in next.into_iter().chain(words) {
                if tok.eq_ignore_ascii_case(b"s3") {
                    target_s3 = true;
                } else if tok.eq_ignore_ascii_case(b"s0ix") || tok.eq_ignore_ascii_case(b"s2idle") {
                    target_s3 = false;
                } else if let Some(n) = core::str::from_utf8(tok).ok().and_then(|s| s.parse::<u32>().ok()) {
                    cycles = n.clamp(1, 1000);
                } else {
                    sb.push(b"Usage: sleep [status | soak [cycles] [s0ix|s3] | soak stop]");
                    return;
                }
            }
            let (baseline, faults) = scan_hardware_present_and_faults();
            runner.baseline = baseline;
            runner.prev_faults = faults;
            runner.target_s3 = target_s3;
            runner.wake_secs = 1;
            runner.tracker = sex_suspend::SleepSoakTracker::new(cycles, baseline.present);
            say!(
                sb,
                "sleep soak: starting cycles={} target={} baseline={:#x} (Tether remains unblocked)",
                cycles, if target_s3 { "s3" } else { "s0ix" }, baseline.present
            );
            let _ = runner.trigger_cycle(sex_pdx::get_ticks(), sb);
        }
        _ => {
            sb.push(b"Usage: sleep [status | soak [cycles] [s0ix|s3] | soak stop]");
        }
    }
}
