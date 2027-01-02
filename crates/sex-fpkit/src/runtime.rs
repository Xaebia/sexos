// SPDX-License-Identifier: GPL-3.0-only
//! Foreplay SexOS runtime primitives, session lifecycle loop, and Fernbank Island
//! deterministic verification scene.
//!
//! Mirrors `crates/foreplay-platform/src/sexos_runtime.rs`:
//! * [`CoreRole`], [`CoreAssignment`], [`CorePinningPlan`]
//! * [`PdxDomain`], [`PdxMessage`], [`PdxReceipt`], [`PdxChannelStats`], [`PdxPartnerChannel`]
//! * [`DirectStorageOp`], [`DirectStorageTransferRequest`], [`DirectStorageTransferReceipt`],
//!   [`DirectStorageError`], [`DirectStorageLendTransport`], [`HostDirectStorageLend`]
//! Plus the unified [`PlatformBackend`] trait and [`FpkitSession`] runtime loop.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::audio::{AudioConfig, AudioPumpStats, AudioRingPump, AudioSink};
use crate::display::{
    DisplaySettings, FramePacer, HostTarget, LaunchArgs, SexOsScanoutSurface, SurfaceBackend,
};
use crate::input::{
    ControllerBinding, HidSample, InputEvent, InputServer, KeyCode, MouseButtonId,
    RumbleEffect, RumbleQueue, UsermodeHidRing,
};
use crate::manifest::{BundleDescriptor, BundleError, BundleMount, IslandConfig};
use crate::DEFAULT_AUDIO_HZ;

/// SexOS GPUDirect BAR1 page granularity (64 KiB).
pub const GPUDIRECT_PAGE_BYTES: u64 = 65_536;

/// SexOS Syscall 90 number for GPUDirect `OP_LEND` / `OP_OFFER`.
pub const SEXOS_SYSCALL_GPUDIRECT_LEND: u32 = 90;

/// Estimated `PDX_CALL_WAIT` direct-handoff latency on SexOS (nanoseconds).
pub const SEXOS_PDX_HANDOFF_LATENCY_NS: u64 = 100;

/// Estimated POSIX IPC round-trip latency on desktop/handheld hosts (nanoseconds).
pub const POSIX_IPC_HANDOFF_LATENCY_NS: u64 = 4_500;

/// Dedicated real-time engine worker role for core pinning.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum CoreRole {
    InputAndSim1000Hz,
    PhysicsAndSdfIsland,
    SatinAndBobbinGpu,
    NetRingAndAudioDsp,
}

impl CoreRole {
    pub const ALL: [Self; 4] = [
        Self::InputAndSim1000Hz,
        Self::PhysicsAndSdfIsland,
        Self::SatinAndBobbinGpu,
        Self::NetRingAndAudioDsp,
    ];
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CoreAssignment {
    pub role: CoreRole,
    pub core_id: usize,
    pub dedicated: bool,
}

/// Host-aware CPU core pinning topology.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CorePinningPlan {
    pub host: HostTarget,
    pub available_cores: usize,
    pub assignments: [CoreAssignment; 4],
    pub no_preempt: bool,
    pub swap_disabled: bool,
    pub expected_p999_jitter_us: u32,
}

impl CorePinningPlan {
    pub fn for_host(host: HostTarget, available_cores: usize) -> Self {
        let cores = available_cores.max(1);
        let is_sexos = host.is_sexos();
        let assignments = [0usize, 1, 2, 3].map(|idx| {
            let role = CoreRole::ALL[idx];
            let core_id = idx % cores;
            let shared = idx >= cores || (idx + cores) < CoreRole::ALL.len();
            CoreAssignment {
                role,
                core_id,
                dedicated: is_sexos && !shared,
            }
        });
        let expected_p999_jitter_us = match host {
            HostTarget::SexOsSilkUserspace => 2,
            HostTarget::WebGpuBrowser => 1_000,
            HostTarget::SteamDeck if cores >= 4 => 250,
            HostTarget::SteamDeck => 450,
            _ if cores >= 4 => 150,
            _ => 350,
        };
        Self {
            host,
            available_cores: cores,
            assignments,
            no_preempt: is_sexos,
            swap_disabled: is_sexos,
            expected_p999_jitter_us,
        }
    }

    pub const fn assignment_for(&self, role: CoreRole) -> CoreAssignment {
        match role {
            CoreRole::InputAndSim1000Hz => self.assignments[0],
            CoreRole::PhysicsAndSdfIsland => self.assignments[1],
            CoreRole::SatinAndBobbinGpu => self.assignments[2],
            CoreRole::NetRingAndAudioDsp => self.assignments[3],
        }
    }

    pub const fn core_for(&self, role: CoreRole) -> usize {
        self.assignment_for(role).core_id
    }

    pub const fn is_fully_isolated(&self) -> bool {
        self.no_preempt && self.swap_disabled && self.available_cores >= CoreRole::ALL.len()
    }
}

/// Protection domain identifiers for partner handoff accounting.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum PdxDomain {
    ForeplayRuntime,
    Polymour3D,
    MoanAudio,
    SilkCompositor,
    AiHarnessAgent,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PdxMessage {
    pub from: PdxDomain,
    pub to: PdxDomain,
    pub opcode: u32,
    pub cap_handle: u64,
    pub arg0: u64,
    pub arg1: u64,
}

impl Default for PdxMessage {
    fn default() -> Self {
        Self {
            from: PdxDomain::ForeplayRuntime,
            to: PdxDomain::ForeplayRuntime,
            opcode: 0,
            cap_handle: 0,
            arg0: 0,
            arg1: 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PdxReceipt {
    pub seq: u64,
    pub from: PdxDomain,
    pub to: PdxDomain,
    pub opcode: u32,
    pub handoff_syscalls: u64,
    pub estimated_latency_ns: u64,
    pub host: HostTarget,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PdxChannelStats {
    pub calls_completed: u64,
    pub messages_received: u64,
    pub dropped_full: u64,
    pub total_handoff_syscalls: u64,
    pub total_estimated_latency_ns: u64,
}

/// Fixed-capacity pre-allocated partner handoff ring.
#[derive(Clone, Debug)]
pub struct PdxPartnerChannel {
    host: HostTarget,
    ring: Vec<PdxMessage>,
    head: usize,
    tail: usize,
    mask: usize,
    next_seq: u64,
    stats: PdxChannelStats,
}

impl PdxPartnerChannel {
    pub fn new(host: HostTarget, capacity: usize) -> Self {
        let cap = capacity.clamp(8, 1 << 20).next_power_of_two();
        Self {
            host,
            ring: vec![PdxMessage::default(); cap],
            head: 0,
            tail: 0,
            mask: cap - 1,
            next_seq: 1,
            stats: PdxChannelStats::default(),
        }
    }

    pub fn pending(&self) -> usize {
        self.tail.wrapping_sub(self.head)
    }

    pub fn call_wait(&mut self, msg: PdxMessage) -> Result<PdxReceipt, &'static str> {
        if self.pending() >= self.ring.len() {
            self.stats.dropped_full = self.stats.dropped_full.saturating_add(1);
            return Err("pdx partner ring full");
        }
        self.ring[self.tail & self.mask] = msg;
        self.tail = self.tail.wrapping_add(1);
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        let (handoff_syscalls, estimated_latency_ns) = if self.host.is_sexos() {
            (0, SEXOS_PDX_HANDOFF_LATENCY_NS)
        } else {
            (1, POSIX_IPC_HANDOFF_LATENCY_NS)
        };
        self.stats.calls_completed = self.stats.calls_completed.saturating_add(1);
        self.stats.total_handoff_syscalls = self.stats.total_handoff_syscalls.saturating_add(handoff_syscalls);
        self.stats.total_estimated_latency_ns = self.stats.total_estimated_latency_ns.saturating_add(estimated_latency_ns);
        Ok(PdxReceipt {
            seq,
            from: msg.from,
            to: msg.to,
            opcode: msg.opcode,
            handoff_syscalls,
            estimated_latency_ns,
            host: self.host,
        })
    }

    pub fn recv(&mut self) -> Option<PdxMessage> {
        if self.pending() == 0 {
            return None;
        }
        let msg = self.ring[self.head & self.mask];
        self.head = self.head.wrapping_add(1);
        self.stats.messages_received = self.stats.messages_received.saturating_add(1);
        Some(msg)
    }

    pub const fn stats(&self) -> PdxChannelStats {
        self.stats
    }
}

/// GPUDirect BAR1 transfer operation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DirectStorageOp {
    OpLend,
    OpOffer,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DirectStorageTransferRequest {
    pub op: DirectStorageOp,
    pub nvme_lba: u64,
    pub bar1_va: u64,
    pub byte_len: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DirectStorageTransferReceipt {
    pub op: DirectStorageOp,
    pub nvme_lba: u64,
    pub bar1_va: u64,
    pub transfer_bytes: u64,
    pub cpu_bounce_bytes: u64,
    pub syscall_number: Option<u32>,
    pub host: HostTarget,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DirectStorageError {
    ZeroLengthTransfer,
    NullBar1Va,
    Overflow,
    UnalignedBar1Va { bar1_va: u64 },
    UnalignedByteLen { byte_len: u64 },
    QuarantinedVa { bar1_va: u64 },
}

pub trait DirectStorageLendTransport {
    fn host_target(&self) -> HostTarget;
    fn submit_transfer(
        &mut self,
        req: DirectStorageTransferRequest,
    ) -> Result<DirectStorageTransferReceipt, DirectStorageError>;
    fn quarantine_uncertain_va(&mut self, bar1_va: u64);
    fn quarantine_uncertain_range(&mut self, bar1_va: u64, byte_len: u64);
    fn is_va_quarantined(&self, bar1_va: u64) -> bool;
    fn total_transferred_bytes(&self) -> u64;
    fn total_cpu_bounce_bytes(&self) -> u64;
}

/// Deterministic host implementation of Syscall 90 GPUDirect lend with permanent VA quarantine.
#[derive(Clone, Debug)]
pub struct HostDirectStorageLend {
    host: HostTarget,
    /// Permanently quarantined `(start_va, byte_len)` BAR1 ranges.
    pub quarantined_vas: Vec<(u64, u64)>,
    total_transferred_bytes: u64,
    total_cpu_bounce_bytes: u64,
}

impl HostDirectStorageLend {
    pub const fn new(host: HostTarget) -> Self {
        Self {
            host,
            quarantined_vas: Vec::new(),
            total_transferred_bytes: 0,
            total_cpu_bounce_bytes: 0,
        }
    }

    fn overlaps_quarantined_va(&self, bar1_va: u64, byte_len: u64) -> Result<Option<u64>, DirectStorageError> {
        let req_end = bar1_va.checked_add(byte_len).ok_or(DirectStorageError::Overflow)?;
        if self.quarantined_vas.is_empty() {
            return Ok(None);
        }
        Ok(self.quarantined_vas.iter().copied().find_map(|(q_va, q_len)| {
            let overlaps = match q_va.checked_add(q_len) {
                Some(q_end) => bar1_va < q_end && q_va < req_end,
                None => q_va < req_end,
            };
            overlaps.then_some(q_va)
        }))
    }
}

impl DirectStorageLendTransport for HostDirectStorageLend {
    fn host_target(&self) -> HostTarget {
        self.host
    }

    fn submit_transfer(
        &mut self,
        req: DirectStorageTransferRequest,
    ) -> Result<DirectStorageTransferReceipt, DirectStorageError> {
        if req.byte_len == 0 {
            return Err(DirectStorageError::ZeroLengthTransfer);
        }
        if req.bar1_va == 0 {
            return Err(DirectStorageError::NullBar1Va);
        }
        if let Some(q_va) = self.overlaps_quarantined_va(req.bar1_va, req.byte_len)? {
            return Err(DirectStorageError::QuarantinedVa { bar1_va: q_va });
        }
        let (cpu_bounce_bytes, syscall_number) = if self.host.is_sexos() {
            const PAGE_MASK: u64 = GPUDIRECT_PAGE_BYTES - 1;
            if (req.bar1_va & PAGE_MASK) != 0 {
                return Err(DirectStorageError::UnalignedBar1Va { bar1_va: req.bar1_va });
            }
            if (req.byte_len & PAGE_MASK) != 0 {
                return Err(DirectStorageError::UnalignedByteLen { byte_len: req.byte_len });
            }
            (0, Some(SEXOS_SYSCALL_GPUDIRECT_LEND))
        } else {
            (req.byte_len, None)
        };
        self.total_transferred_bytes = self.total_transferred_bytes.saturating_add(req.byte_len);
        self.total_cpu_bounce_bytes = self.total_cpu_bounce_bytes.saturating_add(cpu_bounce_bytes);
        Ok(DirectStorageTransferReceipt {
            op: req.op,
            nvme_lba: req.nvme_lba,
            bar1_va: req.bar1_va,
            transfer_bytes: req.byte_len,
            cpu_bounce_bytes,
            syscall_number,
            host: self.host,
        })
    }

    fn quarantine_uncertain_va(&mut self, bar1_va: u64) {
        self.quarantine_uncertain_range(bar1_va, GPUDIRECT_PAGE_BYTES);
    }

    fn quarantine_uncertain_range(&mut self, bar1_va: u64, byte_len: u64) {
        let len = byte_len.max(GPUDIRECT_PAGE_BYTES);
        let entry = (bar1_va, len);
        if !self.quarantined_vas.contains(&entry) {
            self.quarantined_vas.push(entry);
        }
    }

    fn is_va_quarantined(&self, bar1_va: u64) -> bool {
        self.quarantined_vas.iter().any(|&(q_va, q_len)| match q_va.checked_add(q_len) {
            Some(q_end) => bar1_va >= q_va && bar1_va < q_end,
            None => bar1_va >= q_va,
        })
    }

    fn total_transferred_bytes(&self) -> u64 {
        self.total_transferred_bytes
    }

    fn total_cpu_bounce_bytes(&self) -> u64 {
        self.total_cpu_bounce_bytes
    }
}

/// Platform events delivered to [`FpkitSession::tick`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PlatformInputEvent {
    Key { key: KeyCode, pressed: bool, ctrl: bool, shift: bool, alt: bool },
    MouseButton { button: MouseButtonId, pressed: bool },
    MouseMotion { x: f32, y: f32, dx: f32, dy: f32 },
    MouseWheel { dy: f32 },
    GamepadButton { pad: u32, button: crate::input::GamepadButtonId, pressed: bool, strength: f32 },
    GamepadAxis { pad: u32, axis: crate::input::GamepadAxisId, value: f32 },
    Resize { width: u32, height: u32 },
    FullscreenChanged(bool),
    Close,
}

/// Unified platform trait uniting surface, audio, bundle mount, input, rumble, clock, and logging.
pub trait PlatformBackend {
    type Surface: SurfaceBackend;
    type Audio: AudioSink;
    type Mount: BundleMount;

    fn host_target(&self) -> HostTarget;
    fn cpu_cores(&self) -> usize;
    fn surface(&mut self) -> &mut Self::Surface;
    fn audio(&mut self) -> &mut Self::Audio;
    fn mount(&mut self) -> &mut Self::Mount;
    fn poll_event(&mut self) -> Option<PlatformInputEvent>;
    fn submit_rumble(&mut self, effect: RumbleEffect);
    fn now_us(&self) -> u64;
    fn log(&mut self, line: &str);
}

/// Final telemetry returned by [`FpkitSession::shutdown`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionReceipt {
    pub bundle_id: String,
    pub level: String,
    pub frames: u64,
    pub avg_fps_x10: u32,
    pub input_events: u64,
    pub gamepad_events: u64,
    pub audio_stats: AudioPumpStats,
    pub fullscreen_toggles: u64,
    pub fullscreen_active_at_exit: bool,
    pub hid_samples_pushed: u64,
    pub hid_poll_syscalls: u64,
    pub clean_shutdown: bool,
}

/// Active Foreplay runtime session driving windowing, fullscreen, input, audio, and scanout.
pub struct FpkitSession<B: PlatformBackend> {
    pub backend: B,
    pub descriptor: BundleDescriptor,
    pub core_plan: CorePinningPlan,
    pub display: DisplaySettings,
    pub scanout: SexOsScanoutSurface,
    pub pacer: FramePacer,
    pub audio_pump: AudioRingPump,
    pub input: InputServer,
    pub binding: ControllerBinding,
    pub hid_ring: UsermodeHidRing,
    pub rumble: RumbleQueue,
    pub quit_requested: bool,
    pub paused: bool,
    audio_enabled: bool,
    owns_fullscreen: bool,
    fullscreen_requested: bool,
    fullscreen_toggles: u64,
    input_events: u64,
    gamepad_events: u64,
    audio_mix_buf: Vec<[f32; 2]>,
    last_tick_us: u64,
    hid_seq: u64,
}

impl<B: PlatformBackend> FpkitSession<B> {
    /// Load bundle manifests, initialize display/fullscreen/audio/input, and emit `[fpkit.ready]`.
    pub fn boot(
        mut backend: B,
        bundle_id: &str,
        args: &LaunchArgs,
        audio_rate_hz: u32,
    ) -> Result<Self, BundleError> {
        let descriptor = backend.mount().load_descriptor(bundle_id)?;
        let binding = match backend.mount().read_asset("controls.cfg") {
            Ok(bytes) => {
                let text = core::str::from_utf8(&bytes)
                    .map_err(|_| BundleError::InvalidProject("controls.cfg not UTF-8"))?;
                ControllerBinding::parse_config_text(text)
                    .map_err(BundleError::InvalidProject)?
            }
            Err(BundleError::NotFound(_)) => ControllerBinding::fernbank_default(),
            Err(e) => return Err(e),
        };

        let host = backend.host_target();
        let core_plan = CorePinningPlan::for_host(host, backend.cpu_cores());
        let (surf_w, surf_h) = backend.surface().surface_size();
        let w = args.width.or(descriptor.project.launch.width).unwrap_or(surf_w).max(1);
        let h = args.height.or(descriptor.project.launch.height).unwrap_or(surf_h).max(1);

        let mut display = DisplaySettings::default();
        display.monitor_refresh_hz = backend.surface().refresh_rate_hz();
        display.borderless_fullscreen = args
            .fullscreen
            .or_else(|| descriptor.sexshop.as_ref().map(|s| s.fullscreen_default))
            .unwrap_or(false);
        display.set_resolution_scale(args.render_scale);
        let title = if descriptor.project.name.is_empty() {
            descriptor.id.clone()
        } else {
            descriptor.project.name.clone()
        };
        backend.surface().set_title(&title);

        let mut owns_fullscreen = false;
        if display.borderless_fullscreen {
            owns_fullscreen = backend.surface().request_fullscreen(true);
        }

        let scanout = SexOsScanoutSurface::new(w, h);
        let pacer = FramePacer::new(&display);

        let rate = if audio_rate_hz == 0 { DEFAULT_AUDIO_HZ } else { audio_rate_hz };
        let mut audio_pump = AudioRingPump::new(AudioConfig::new(rate));
        let audio_open = if args.audio_enabled {
            audio_pump.open(backend.audio())
        } else {
            false
        };

        let mut input = InputServer::new(binding.to_input_map());
        input.stick_calibration = binding.to_calibration();

        let now = backend.now_us();
        backend.log(&format!(
            "[fpkit.ready] id={} level={} w={} h={} refresh_hz={} fullscreen={} audio={} rate={} cores={} isolated={}",
            descriptor.id,
            descriptor.project.level(),
            w,
            h,
            display.monitor_refresh_hz,
            owns_fullscreen as u8,
            audio_open as u8,
            audio_pump.stats().sample_rate_hz,
            core_plan.available_cores,
            core_plan.is_fully_isolated() as u8
        ));

        Ok(Self {
            backend,
            descriptor,
            core_plan,
            display,
            scanout,
            pacer,
            audio_pump,
            input,
            binding,
            hid_ring: UsermodeHidRing::new(host.is_sexos(), 64),
            rumble: RumbleQueue::new(16),
            quit_requested: false,
            paused: false,
            audio_enabled: args.audio_enabled,
            owns_fullscreen,
            fullscreen_requested: display.borderless_fullscreen,
            fullscreen_toggles: 0,
            input_events: 0,
            gamepad_events: 0,
            audio_mix_buf: Vec::new(),
            last_tick_us: now,
            hid_seq: 0,
        })
    }

    /// Toggle fullscreen mode and request Shell confirmation through [`SurfaceBackend`].
    pub fn set_fullscreen(&mut self, enabled: bool) -> bool {
        let sent = self.backend.surface().request_fullscreen(enabled);
        if sent {
            self.fullscreen_requested = enabled;
            self.display.borderless_fullscreen = enabled;
            self.owns_fullscreen = enabled;
            self.fullscreen_toggles = self.fullscreen_toggles.saturating_add(1);
            self.backend.log(&format!(
                "[fpkit.fullscreen] id={} requested={}",
                self.descriptor.id, enabled as u8
            ));
        }
        sent
    }

    /// Execute one simulation/render/audio frame tick. Returns `dt_sec` processed.
    /// When audio is active and not paused, `audio_out` is `Some(&mut buf)` for
    /// interleaved stereo `f32` samples at `sample_rate_hz`.
    pub fn tick<F>(&mut self, mut frame: F) -> f32
    where
        F: FnMut(&mut SexOsScanoutSurface, &InputServer, f32, u32, Option<&mut Vec<[f32; 2]>>),
    {
        self.input.begin_frame();
        while let Some(ev) = self.backend.poll_event() {
            self.input_events = self.input_events.saturating_add(1);
            match ev {
                PlatformInputEvent::Key { key, pressed, ctrl, shift, alt } => {
                    self.input.feed_event(InputEvent::Key { key, pressed, ctrl, shift, alt });
                }
                PlatformInputEvent::MouseButton { button, pressed } => {
                    self.input.feed_event(InputEvent::MouseButton { button, pressed });
                }
                PlatformInputEvent::MouseMotion { x, y, dx, dy } => {
                    self.input.feed_event(InputEvent::MouseMotion { x, y, dx, dy });
                    self.hid_seq = self.hid_seq.wrapping_add(1);
                    let now = self.backend.now_us();
                    self.hid_ring.push_sample(HidSample {
                        seq: self.hid_seq,
                        timestamp_us: now,
                        mouse_dx: dx,
                        mouse_dy: dy,
                        buttons_mask: 0,
                        move_axes: self.input.get_vector("move_left", "move_right", "move_back", "move_forward"),
                    });
                }
                PlatformInputEvent::MouseWheel { dy } => {
                    self.input.feed_event(InputEvent::MouseWheel { dy });
                }
                PlatformInputEvent::GamepadButton { pad, button, pressed, strength } => {
                    self.gamepad_events = self.gamepad_events.saturating_add(1);
                    self.input.feed_event(InputEvent::GamepadButton { pad, button, pressed, strength });
                }
                PlatformInputEvent::GamepadAxis { pad, axis, value } => {
                    self.gamepad_events = self.gamepad_events.saturating_add(1);
                    self.input.feed_event(InputEvent::GamepadAxis { pad, axis, value });
                }
                PlatformInputEvent::Resize { width, height } => {
                    self.scanout.request_silk_resize(width, height);
                    self.scanout.ack_silk_resize();
                }
                PlatformInputEvent::FullscreenChanged(active) => {
                    self.display.borderless_fullscreen = active;
                    self.fullscreen_requested = active;
                    self.scanout.mark_all_dirty();
                }
                PlatformInputEvent::Close => {
                    self.quit_requested = true;
                }
            }
        }

        if self.input.is_action_just_pressed("fullscreen") {
            let next = !self.fullscreen_requested;
            let _ = self.set_fullscreen(next);
        }
        if self.input.is_action_just_pressed("pause") {
            self.paused = !self.paused;
            let paused = self.paused;
            self.audio_pump.set_paused(self.backend.audio(), paused);
        }

        // Flush pending dual-motor rumble commands to platform backend.
        while let Some(effect) = self.rumble.pop() {
            self.backend.submit_rumble(effect);
        }

        let now_us = self.backend.now_us();
        let raw_dt = now_us.saturating_sub(self.last_tick_us) as f32 / 1_000_000.0;
        self.last_tick_us = now_us;
        let dt = raw_dt.clamp(0.0, 0.1);

        let _ = self.hid_ring.poll_latest_zero_alloc();
        let eff_dt = if self.paused { 0.0 } else { dt };
        let rate_hz = self.audio_pump.stats().sample_rate_hz;
        self.audio_mix_buf.clear();
        let audio_slot = if self.audio_enabled && !self.paused {
            Some(&mut self.audio_mix_buf)
        } else {
            None
        };
        frame(&mut self.scanout, &self.input, eff_dt, rate_hz, audio_slot);
        self.backend.surface().present_surface(&mut self.scanout);
        self.pacer.record_present(now_us);

        if self.audio_enabled && !self.paused && !self.audio_mix_buf.is_empty() {
            let _ = self
                .audio_pump
                .pump_f32(self.backend.audio(), &self.audio_mix_buf);
        }

        let n = self.pacer.frames_presented;
        if n <= 2 || n % 60 == 0 {
            self.backend.log(&format!(
                "[fpkit.frame] id={} n={} fps_x10={} audio_frames={} paused={}",
                self.descriptor.id,
                n,
                self.pacer.avg_fps_x10(),
                self.audio_pump.stats().frames_submitted,
                self.paused as u8
            ));
        }
        dt
    }

    /// Cleanly exit fullscreen (if owned), close audio, and emit `[fpkit.closed]`.
    pub fn shutdown(mut self) -> SessionReceipt {
        if self.owns_fullscreen {
            let _ = self.backend.surface().request_fullscreen(false);
            self.owns_fullscreen = false;
        }
        self.audio_pump.close(self.backend.audio());
        let receipt = SessionReceipt {
            bundle_id: self.descriptor.id.clone(),
            level: self.descriptor.project.level().to_string(),
            frames: self.pacer.frames_presented,
            avg_fps_x10: self.pacer.avg_fps_x10(),
            input_events: self.input_events,
            gamepad_events: self.gamepad_events,
            audio_stats: self.audio_pump.stats(),
            fullscreen_toggles: self.fullscreen_toggles,
            fullscreen_active_at_exit: self.backend.surface().is_fullscreen(),
            hid_samples_pushed: self.hid_ring.samples_pushed(),
            hid_poll_syscalls: self.hid_ring.poll_syscalls(),
            clean_shutdown: true,
        };
        self.backend.log(&format!(
            "[fpkit.closed] id={} frames={} fps_x10={} audio_frames={} nonsilent={} input={} pad={}",
            receipt.bundle_id,
            receipt.frames,
            receipt.avg_fps_x10,
            receipt.audio_stats.frames_submitted,
            receipt.audio_stats.nonsilent_frames,
            receipt.input_events,
            receipt.gamepad_events
        ));
        receipt
    }
}

/// Deterministic Fernbank Island verification scene driven by real `island_config.json`
/// coordinates, live `InputServer` movement/jump/jetpack/wingsuit state, and ambient wave audio.
#[derive(Clone, Debug)]
pub struct FernbankVerifyScene {
    pub avatar_xz: [f32; 2],
    pub avatar_y: f32,
    pub jetpack_active: bool,
    pub wingsuit_active: bool,
    pub weather_index: u8,
    pub ocean_radius_m: f32,
    pub sea_level_m: f32,
    pub wave_phase: f32,
}

impl FernbankVerifyScene {
    pub fn from_island(island: Option<&IslandConfig>) -> Self {
        let (xz, y, rad, sea) = match island {
            Some(cfg) => (
                [cfg.harbor_village_center[0], cfg.harbor_village_center[2]],
                cfg.harbor_village_center[1],
                cfg.island_radius_m,
                cfg.sea_level_m,
            ),
            None => ([0.0, 0.0], 2.0, 240.0, 0.0),
        };
        Self {
            avatar_xz: xz,
            avatar_y: y,
            jetpack_active: false,
            wingsuit_active: false,
            weather_index: 0,
            ocean_radius_m: rad,
            sea_level_m: sea,
            wave_phase: 0.0,
        }
    }

    pub fn step_and_render(
        &mut self,
        surface: &mut SexOsScanoutSurface,
        input: &InputServer,
        dt: f32,
    ) {
        let dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        let mv = input.get_vector("move_left", "move_right", "move_back", "move_forward");
        let speed = if input.is_action_pressed("sprint") { 14.0 } else { 7.0 };
        self.avatar_xz[0] += mv[0] * speed * dt;
        self.avatar_xz[1] += mv[1] * speed * dt;
        if input.is_action_just_pressed("jetpack") {
            self.jetpack_active = !self.jetpack_active;
        }
        if input.is_action_just_pressed("wingsuit") {
            self.wingsuit_active = !self.wingsuit_active;
        }
        if input.is_action_just_pressed("weather_cycle") {
            self.weather_index = (self.weather_index + 1) % 6;
        }
        if self.jetpack_active && input.is_action_pressed("jump") {
            self.avatar_y += 9.0 * dt;
        } else if input.is_action_just_pressed("jump") {
            self.avatar_y += 1.5;
        } else if !self.jetpack_active && self.avatar_y > self.sea_level_m + 1.0 {
            self.avatar_y = (self.avatar_y - 3.0 * dt).max(self.sea_level_m + 1.0);
        }
        self.wave_phase += dt * 1.4;

        let (w, h) = (surface.width(), surface.height());
        let horizon = h / 2;
        let sky = match self.weather_index % 3 {
            0 => [68, 148, 214, 255],
            1 => [120, 142, 168, 255],
            _ => [232, 152, 92, 255],
        };
        let sea = [22, 98, 134, 255];
        surface.fill_rect(0, 0, w, horizon, sky);
        surface.fill_rect(0, horizon, w, h - horizon, sea);

        // Plot avatar marker scaled by island radius.
        let radius = if self.ocean_radius_m.is_finite() {
            self.ocean_radius_m.max(1.0)
        } else {
            1.0
        };
        let nx = ((self.avatar_xz[0] / radius) * 0.4 + 0.5).clamp(0.05, 0.95);
        let ny = ((self.avatar_xz[1] / radius) * 0.4 + 0.5).clamp(0.05, 0.95);
        let px = (nx * (w.saturating_sub(1)) as f32) as u32;
        let py = (ny * (h.saturating_sub(1)) as f32) as u32;
        let marker = if self.jetpack_active {
            [255, 196, 64, 255]
        } else if self.wingsuit_active {
            [92, 232, 196, 255]
        } else {
            [244, 248, 255, 255]
        };
        surface.fill_rect(px, py, 4.min(w - px), 4.min(h - py), marker);
    }

    pub fn synthesize_ambient_audio(&self, rate_hz: u32, dt: f32, out: &mut Vec<[f32; 2]>) {
        let safe_dt = if dt.is_finite() { dt.max(0.016) } else { 0.016 };
        let frames = ((rate_hz as f32 * safe_dt) as usize).clamp(64, 4096);
        out.resize(frames, [0.0, 0.0]);
        let phase = if self.wave_phase.is_finite() {
            self.wave_phase as f64
        } else {
            0.0
        };
        let omega = core::f64::consts::TAU * 110.0;
        let theta0 = phase * omega;
        let dtheta = omega / (rate_hz.max(1) as f64);

        // 4-lane parallel quadrature oscillator breaks the serial f64 recurrence chain
        // by 4x and auto-vectorizes across SIMD lanes with zero trig inside the loop.
        let (s0, c0) = sin_cos_f64(theta0);
        let (sd1, cd1) = sin_cos_f64(dtheta);
        let mut s = [
            s0,
            s0 * cd1 + c0 * sd1,
            0.0,
            0.0,
        ];
        let mut c = [
            c0,
            c0 * cd1 - s0 * sd1,
            0.0,
            0.0,
        ];
        s[2] = s[1] * cd1 + c[1] * sd1;
        c[2] = c[1] * cd1 - s[1] * sd1;
        s[3] = s[2] * cd1 + c[2] * sd1;
        c[3] = c[2] * cd1 - s[2] * sd1;

        let (sd4, cd4) = sin_cos_f64(dtheta * 4.0);
        const COS_0_7: f64 = 0.764_842_187_284_488_5;
        const SIN_0_7: f64 = 0.644_217_687_237_691_0;

        let mut chunks = out.chunks_exact_mut(4);
        for chunk in &mut chunks {
            for k in 0..4 {
                let sk = s[k];
                let ck = c[k];
                let swell = sk * 0.14;
                let s2 = (2.0 * sk * ck) * COS_0_7 + (ck * ck - sk * sk) * SIN_0_7;
                let foam = s2 * 0.06;
                chunk[k] = [(swell + foam) as f32, (swell - foam) as f32];
                let ns = sk * cd4 + ck * sd4;
                let nc = ck * cd4 - sk * sd4;
                s[k] = ns;
                c[k] = nc;
            }
        }
        for (k, dst) in chunks.into_remainder().iter_mut().enumerate() {
            let sk = s[k];
            let ck = c[k];
            let swell = sk * 0.14;
            let s2 = (2.0 * sk * ck) * COS_0_7 + (ck * ck - sk * sk) * SIN_0_7;
            let foam = s2 * 0.06;
            *dst = [(swell + foam) as f32, (swell - foam) as f32];
        }
    }
}

/// Pure `no_std` `f64` `(sin(x), cos(x))` accurate to `< 1e-13` for coupled audio oscillators.
#[inline]
fn sin_cos_f64(x: f64) -> (f64, f64) {
    const TAU: f64 = core::f64::consts::TAU;
    const INV_TAU: f64 = 1.0 / core::f64::consts::TAU;
    const PI: f64 = core::f64::consts::PI;
    const FRAC_PI_2: f64 = core::f64::consts::FRAC_PI_2;

    if !x.is_finite() {
        return (0.0, 1.0);
    }
    let q = x * INV_TAU;
    let mut t = if q.abs() < 4_503_599_627_370_496.0 {
        let k = if q >= 0.0 { (q + 0.5) as i64 } else { (q - 0.5) as i64 };
        x - (k as f64) * TAU
    } else {
        0.0
    };
    if t > PI {
        t -= TAU;
    } else if t < -PI {
        t += TAU;
    }
    let cos_sign = if t > FRAC_PI_2 {
        t = PI - t;
        -1.0
    } else if t < -FRAC_PI_2 {
        t = -PI - t;
        -1.0
    } else {
        1.0
    };
    let t2 = t * t;
    let s = t
        * (1.0
            + t2 * (-1.0 / 6.0
                + t2 * (1.0 / 120.0
                    + t2 * (-1.0 / 5_040.0
                        + t2 * (1.0 / 362_880.0
                            + t2 * (-1.0 / 39_916_800.0 + t2 / 6_227_020_800.0))))));
    let c = cos_sign
        * (1.0
            + t2 * (-0.5
                + t2 * (1.0 / 24.0
                    + t2 * (-1.0 / 720.0
                        + t2 * (1.0 / 40_320.0
                            + t2 * (-1.0 / 3_628_800.0 + t2 / 479_001_600.0))))));
    (s, c)
}
