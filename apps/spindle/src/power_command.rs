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

/// The clock this CPU core really runs at now, in MHz. Each `imul` of a chain waits
/// three cycles for the one before, on every CPU we support, so their number per
/// millisecond gives the clock. The best of five 8 ms windows: a window in which something else ran counts too few.
fn cpu_mhz() -> u64 {
    // 200 rounds of 16 `imul` of 3 cycles.
    const CYCLES: u64 = 200 * 16 * 3;
    let mut best = 0;
    for _ in 0..5 {
        let edge = sex_pdx::get_ticks();
        while sex_pdx::get_ticks() == edge { core::hint::spin_loop(); }
        let (start, mut cycles) = (sex_pdx::get_ticks(), 0u64);
        let ms = loop {
            // SAFETY: works in two registers only.
            unsafe { core::arch::asm!("2:", ".rept 16", "imul {x}, {x}", ".endr", "dec {n}", "jnz 2b",
                x = inout(reg) 3u64 => _, n = inout(reg) 200u64 => _, options(nomem, nostack)) };
            cycles += CYCLES;
            let ms = sex_pdx::get_ticks().saturating_sub(start);
            if ms >= 8 { break ms; }
        };
        best = best.max(cycles / ms / 1000);
    }
    best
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

    say!(sb, "  clock:   this core runs at {} MHz", cpu_mhz());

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
    crate::hw_command::newest(b"[acpi.cpu.limits]", sb);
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
        say!(sb, "profile: current cpu={} core_mhz={}", cpu_profile_name(cur), cpu_mhz());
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

/// `fan [MODE]`: shows AWCC fan inventory and live RPM / temperature readings, or sets how
/// hard the fans work beyond the firmware (`CTL_FANS`): `cool70` (aim for about 70 °C, the
/// default on Alienware gaming laptops), `high`, `medium`, `low` (never silent), `firmware`.
pub fn fan_command(args: &[u8], sb: &mut Scrollback) {
    const MODES: [(&[u8], u8); 5] = [(b"firmware", p::FANS_FIRMWARE), (b"low", p::FANS_LOW), (b"medium", p::FANS_MEDIUM), (b"high", p::FANS_HIGH), (b"cool70", p::FANS_COOL70)];
    let mut w = args;
    while let [b' ' | b'\t', rest @ ..] = w { w = rest; }
    while let [rest @ .., b' ' | b'\t'] = w { w = rest; }
    if !w.is_empty() {
        let Some(&(name, v)) = MODES.iter().find(|(n, _)| *n == w) else {
            sb.push(b"Usage: fan [cool70|high|medium|low|firmware]");
            return;
        };
        let r = p::control(p::CTL_FANS, v);
        sex_pdx::serial_record!("[spindle.fans] mode={} ok={}", core::str::from_utf8(name).unwrap_or("?"), r.is_ok() as u8);
        match r {
            Ok(()) => say!(sb, "fan: {} (queued; `hw sexacpi.awcc.fans` shows it taken)", core::str::from_utf8(name).unwrap_or("?")),
            Err(e) => say!(sb, "fan: failed (status={:#x})", e),
        }
        return;
    }
    let before = sb.total_lines;
    crate::hw_command::newest(b"[sexacpi.awcc]", sb);
    crate::hw_command::newest(b"[sexacpi.awcc.reading]", sb);
    crate::hw_command::newest(b"[sexacpi.awcc.fans]", sb);
    crate::hw_command::newest(b"[sexacpi.awcc.set]", sb);
    if sb.total_lines == before {
        sb.push(b"fan: no AWCC fan controller detected in boot log.");
    } else {
        sb.push(b"Tip: `fan cool70|high|medium|low|firmware`; fan curves also follow `profile quiet|balanced|performance|gmode`");
    }
}

/// `cpucap WATTS|off`: caps the CPU package power (PL1 and PL2) for measuring heat against
/// speed; `off` gives the firmware's limits back. Not saved: Settings > Power keeps a cap.
pub fn cpucap_command(args: &[u8], sb: &mut Scrollback) {
    let w = core::str::from_utf8(args).unwrap_or("").trim();
    let watts = if w == "off" { Some(0) } else { w.parse::<u8>().ok().filter(|v| (5..=165).contains(v)) };
    let Some(watts) = watts else { sb.push(b"Usage: cpucap WATTS (5-165) | off"); return; };
    let r = p::control(p::CTL_CPU_CAP, watts);
    sex_pdx::serial_record!("[spindle.cpucap] watts={} ok={}", watts, r.is_ok() as u8);
    match r {
        Ok(()) => { say!(sb, "cpucap: {} W", watts); crate::hw_command::newest(b"[acpi.cpu.cap]", sb); }
        Err(e) => say!(sb, "cpucap: refused (status={:#x})", e),
    }
}

/// `gpu nvidia auto|on|off|status|aml|reset`: hybrid graphics for the RTX 3070 the kernel
/// parked in D3cold at boot. `auto` (the default) powers it while something uses it and
/// parks it 10 s after the last use; `on` keeps it powered; `off` keeps it parked
/// (integrated graphics only). sexacpi runs the firmware's `_ON`/`_OFF`; the kernel
/// restores the saved PCI headers. `aml` logs the firmware's power methods. `reset` is
/// the forced-reset test: the GPU service ends as if it died holding the card, then the
/// broker cuts the power and wakes it at the next generation (only for a GPU booted
/// dormant, the broker's). Logs `[sexacpi.gpu]` and `[nvidia.reset]`.
pub fn gpu_command(args: &[u8], sb: &mut Scrollback) {
    let usage = b"Usage: gpu nvidia auto|on|off|status|aml [page]|reset";
    let mut words = args.split(|b| *b == b' ').filter(|w| !w.is_empty());
    let (Some(b"nvidia"), what) = (words.next(), words.next()) else { sb.push(usage); return; };
    // `aml N`: page N of the firmware dump (in the index bits).
    let page = words.next().and_then(|w| core::str::from_utf8(w).ok()).and_then(|w| w.parse::<u8>().ok()).unwrap_or(0).min(63);
    let (mode, said) = match what {
        Some(b"auto") => (p::DGPU_AUTO, "Hybrid graphics: the NVIDIA GPU powers on when something uses it and off 10 s after."),
        Some(b"on") => (p::DGPU_ON, "Asked the firmware to keep the NVIDIA GPU on."),
        Some(b"off") => (p::DGPU_OFF, "Asked the firmware to keep the NVIDIA GPU off (Intel graphics only)."),
        Some(b"aml") => (p::DGPU_AML | page << 2, "Logged one page of the firmware's GPU power methods: `hw sexacpi.gpu.aml` (the last line says how many pages)."),
        Some(b"reset") => { gpu_reset(sb); return; }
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

/// `gpu nvidia reset`: ask the GPU service to end holding the card, give the kernel a
/// moment to restart it (it waits dormant: its lease is dirty), then power-cycle it
/// through the broker: off (the restarted service answers that it holds nothing), on
/// (WAKE at the next generation: it claims and boots fresh), then back to auto.
fn gpu_reset(sb: &mut Scrollback) {
    use sex_pdx::nvidia_gpu::{v3, GPU_PD, SWEEP_SLOT};
    let began = sex_pdx::get_ticks();
    let w = v3::Call::Reset { magic: v3::RESET_FORCED }.wire();
    let deadline = began.saturating_add(1000);
    let mut answer = None;
    let mut cur = sex_pdx::ipc_recv::pdx_call_recv(SWEEP_SLOT, w.opcode, w.args[0], w.args[1], w.args[2]).ok().flatten();
    while sex_pdx::get_ticks() <= deadline {
        if let Some(m) = cur.filter(|m| m.type_id == 1 && m.caller_pd == GPU_PD) { answer = Some(m.arg0); break; }
        cur = sex_pdx::pdx_try_listen_raw(0);
        if cur.is_none() { sex_pdx::sys_yield(); }
    }
    match answer {
        Some(0) => say!(sb, "gpu reset: the GPU service ended holding the card ({} ms).", sex_pdx::get_ticks().saturating_sub(began)),
        Some(v) if v == v3::UNSUPPORTED => { sb.push(b"gpu reset: refused, the GPU is driver_held (only the dormant entry can power-cycle it); nothing changed."); return; }
        Some(v) => { say!(sb, "gpu reset: refused ({:#x}); nothing changed.", v); return; }
        None => { sb.push(b"gpu reset: the GPU service did not answer; nothing changed."); return; }
    }
    // The kernel restarts it; it reaches its dormant wait in well under a second.
    while sex_pdx::get_ticks().saturating_sub(began) < 2000 { let _ = sex_pdx::sys_wait_self_ticks(100); }
    for (mode, step) in [(p::DGPU_OFF, "off"), (p::DGPU_ON, "on"), (p::DGPU_AUTO, "auto")] {
        if let Err(e) = p::control(p::CTL_DGPU, mode) { say!(sb, "gpu reset: power {} not changed (status={:#x})", step, e); return; }
    }
    say!(sb, "gpu reset: power cycled ({} ms). `hw nvidia.reset` and `gpu nvidia status` show the recovery.", sex_pdx::get_ticks().saturating_sub(began));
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

fn scan_hw_log() -> sex_suspend::SoakLogScan {
    let mut scan = sex_suspend::SoakLogScan::new();
    let _ = crate::hw_command::walk(|line| scan.feed_line(line), crate::hw_command::Pick::All);
    scan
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
    prev_scan: sex_suspend::SoakLogScan,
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
            prev_scan: sex_suspend::SoakLogScan::new(),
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
        if self.target_s3 && !s.s3_ready {
            say!(sb, "sleep soak: S3 unavailable on this firmware (refusing downgrade to s0ix).");
            self.finish(true, sb);
            return false;
        }
        self.prev_scan = scan_hw_log();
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
                let scan_now = scan_hw_log();
                let refused = scan_now.acpi_refused > self.prev_scan.acpi_refused;
                let woke = !s.sleeping && s.wake_count != self.wake_seq_before;
                let timed_out = now >= self.next_action_at;
                if !woke && !timed_out && !refused { return false; }

                let elapsed = now.saturating_sub(self.cycle_started_at);
                let (health, _) = scan_now.health_delta(&self.prev_scan, self.baseline, timed_out);
                let tgt_enum = if self.target_s3 { sex_suspend::SleepTarget::S3 } else { sex_suspend::SleepTarget::S0ix };
                let wake_ok = woke && !timed_out && !refused;
                let report = self.tracker.record_cycle(
                    tgt_enum,
                    Some(sex_suspend::WakeSource::Rtc),
                    elapsed,
                    health,
                    wake_ok,
                );
                let tgt = if self.target_s3 { "s3" } else { "s0ix" };
                let b = |d: sex_suspend::SoakDevice| -> u8 {
                    if !self.baseline.is_present(d) { 1 } else { report.health.is_alive(d) as u8 }
                };
                say!(
                    sb,
                    "[sleep.soak] cycle={} target={} wake={} elapsed_ms={} nvme={} wifi={} hda={} igpu={} rtx={} usb={} lost={}",
                    report.cycle, tgt, wake_ok as u8, report.elapsed_ms,
                    b(sex_suspend::SoakDevice::Nvme),
                    b(sex_suspend::SoakDevice::Wifi),
                    b(sex_suspend::SoakDevice::Hda),
                    b(sex_suspend::SoakDevice::Igpu),
                    b(sex_suspend::SoakDevice::Rtx),
                    b(sex_suspend::SoakDevice::Usb),
                    report.lost_this_cycle,
                );
                if self.tracker.completed >= self.tracker.target_cycles || timed_out || refused {
                    self.finish(timed_out || refused, sb);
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
                        "sleep: sleeping={} lid={} docked_display={} s3_ready={} wakes={}",
                        s.sleeping as u8, lid, s.docked_display as u8, s.s3_ready as u8, s.wake_count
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
            if target_s3 && p::sensors().is_ok_and(|s| !s.s3_ready) {
                say!(sb, "sleep soak: S3 not supported/ready on this firmware (`_S3_`/FACS absent).");
                return;
            }
            let scan = scan_hw_log();
            runner.baseline = scan.present;
            runner.prev_scan = scan;
            runner.target_s3 = target_s3;
            runner.wake_secs = 1;
            runner.tracker = sex_suspend::SleepSoakTracker::new(cycles, scan.present.present);
            say!(
                sb,
                "sleep soak: starting cycles={} target={} baseline={:#x} (Tether remains unblocked)",
                cycles, if target_s3 { "s3" } else { "s0ix" }, scan.present.present
            );
            let _ = runner.trigger_cycle(sex_pdx::get_ticks(), sb);
        }
        _ => {
            sb.push(b"Usage: sleep [status | soak [cycles] [s0ix|s3] | soak stop]");
        }
    }
}
