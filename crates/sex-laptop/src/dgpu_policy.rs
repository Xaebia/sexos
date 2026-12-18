// SPDX-License-Identifier: GPL-3.0-only
//! Hybrid graphics: when a laptop's discrete GPU should have power.
//!
//! The Alienware x17's RTX 3070 sits in D3cold until something needs it, the way Windows
//! and Linux's runtime power management (NVIDIA "RTD3") run it. The ACPI service
//! (`servers/sexacpi`) owns the firmware half (`_ON`, `_OFF`) and runs this state machine;
//! the GPU driver, Bell (HDMI audio) and Crossdress (a VM given the GPU) report how much
//! of the GPU they use; Spindle's `gpu nvidia auto|on|off` picks the [`Mode`].
//!
//! Every change of owner goes through D3cold (docs/handoff/NVIDIA_GPU_HANDOFF_2026_11_29.md):
//!
//! ```text
//!  Parked --Wake--> Powered --Start--> (driver claims) Active
//!    ^                 |                                   |  unused for idle_ms
//!    |                 | unused for idle_ms                v
//!    +------Park-------+<----- (driver released) ----- Releasing --Revoke (timeout)
//! ```
//!
//! Nothing here touches hardware: [`Policy::next`] returns the [`Action`] to perform and
//! the caller reports the outcome ([`Policy::woke`], [`Policy::claimed`],
//! [`Policy::released`], [`Policy::parked`]). Times are milliseconds from any clock that
//! only moves forward.

/// How long the GPU stays powered after its last use (Linux's fine-grained mode waits a
/// few seconds too; a game restart or a second Vulkan program within this window does
/// not pay for another GSP boot).
pub const IDLE_MS: u64 = 10_000;
/// The same on the battery saver profile.
pub const IDLE_SAVER_MS: u64 = 3_000;
/// How long a driver may take to give the GPU back before its lease is revoked.
pub const RELEASE_TIMEOUT_MS: u64 = 5_000;
/// How long a powered GPU waits for a driver to claim it while something asks for it
/// (a GSP boot takes about two seconds).
pub const CLAIM_TIMEOUT_MS: u64 = 15_000;
/// How long a display hot-plug keeps the GPU wanted: a GSP boot (about 2 s), the
/// driver reading HPD and lighting the port, then its `Displays` report takes over.
/// Firmware sends the same notify for plug and unplug; an unplug of a parked GPU costs
/// one wake and this window plus `idle_ms`.
pub const PLUG_MS: u64 = 15_000;
/// After the holder answered a release busy (a lit display it does not report yet), how
/// long before it is asked again.
pub const KEPT_RETRY_MS: u64 = 60_000;
/// After a failed wake or claim, how long before demand may try again.
pub const RETRY_MS: u64 = 30_000;

/// What the person chose (Spindle `gpu nvidia auto|on|off`, later Tatami).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// Powered while something uses it (the default).
    Auto,
    /// Kept powered until the mode changes.
    On,
    /// Integrated graphics only: never woken; parked as soon as its users let go.
    Off,
}

/// What a use report counts. Each reporter sends an absolute count, so a lost or repeated
/// report never leaves a use behind.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Use {
    /// Open device contexts on the GPU driver (Vulkan, compute, a game).
    Clients = 0,
    /// Lit displays on ports wired to the GPU.
    Displays = 1,
    /// Open HDMI/DisplayPort audio streams on the GPU's audio function.
    Audio = 2,
    /// A virtual machine holding the GPU.
    Guest = 3,
    /// Programs started to run on the GPU (a Sexport game, a program set to "Use the
    /// RTX"), from launch to exit. Waking at launch hides the GSP boot behind the game's
    /// own loading; on the x17 the RTX then renders and the Intel GPU shows the frames on
    /// the panel (render offload), or the RTX drives HDMI itself.
    Launches = 4,
}
impl Use {
    pub const fn from_u8(v: u8) -> Option<Use> {
        match v { 0 => Some(Use::Clients), 1 => Some(Use::Displays), 2 => Some(Use::Audio), 3 => Some(Use::Guest), 4 => Some(Use::Launches), _ => None }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum State {
    /// D3cold (or D3hot where the firmware has no power resource).
    Parked,
    /// A wake failed or nobody claimed the GPU: parked, and demand waits for `RETRY_MS`.
    Failed { since: u64 },
    /// Powered; `Start` sent, no driver holds it yet.
    Powered { since: u64, started: bool },
    /// A driver (or VM) holds the GPU.
    Active,
    /// `Release` sent; waiting for the holder to give the GPU back.
    Releasing { since: u64, revoked: bool },
    /// Given back; `Park` is due.
    Free { failed: bool },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Action {
    /// Firmware `_ON` for the port and the GPU, then the kernel restores the headers.
    /// Report with [`Policy::woke`].
    Wake,
    /// Tell the driver the GPU has power and may be claimed. Report with [`Policy::claimed`].
    Start,
    /// Ask the holder to stop and give the lease back. Report with [`Policy::released`].
    Release,
    /// The holder did not answer: the kernel takes the lease (bus mastering off, DMA
    /// blocked), then report [`Policy::released`].
    Revoke,
    /// Headers saved, D3hot, then the firmware's `_PS3` and `_OFF`. Report with
    /// [`Policy::parked`].
    Park,
}

/// How many kinds of [`Use`].
pub const USES: usize = 5;

#[derive(Clone, Debug)]
pub struct Policy {
    pub mode: Mode,
    pub uses: [u8; USES],
    pub state: State,
    pub idle_ms: u64,
    /// When something last wanted the GPU.
    last_wanted: u64,
    /// A display hot-plug wants the GPU until this time (Auto only).
    plug_until: u64,
    /// `now < plug_until` as of the last [`Policy::next`].
    plugging: bool,
}

impl Default for Policy { fn default() -> Self { Self::new() } }

impl Policy {
    /// A GPU the kernel parked at boot.
    pub const fn new() -> Self {
        Policy { mode: Mode::Auto, uses: [0; USES], state: State::Parked, idle_ms: IDLE_MS, last_wanted: 0, plug_until: 0, plugging: false }
    }
    pub fn in_use(&self) -> bool { self.uses.iter().any(|u| *u != 0) }
    /// Whether the GPU should have power now.
    pub fn wanted(&self) -> bool {
        match self.mode { Mode::On => true, Mode::Off => false, Mode::Auto => self.in_use() || self.plugging }
    }
    /// Whether a driver or VM may be using the GPU's memory and DMA.
    pub fn held(&self) -> bool { matches!(self.state, State::Active | State::Releasing { .. }) }

    pub fn set_mode(&mut self, mode: Mode, now: u64) {
        // Leaving On counts as a last use now, so Auto waits its idle time before parking.
        if self.mode == Mode::On { self.last_wanted = now; }
        // A pinned GPU nobody claimed gets a fresh claim window.
        if let State::Powered { started, .. } = self.state { self.state = State::Powered { since: now, started }; }
        self.mode = mode;
    }
    pub fn report(&mut self, what: Use, count: u8, now: u64) {
        if self.uses[what as usize] != 0 && count == 0 { self.last_wanted = now; }
        self.uses[what as usize] = count;
    }
    /// The firmware said a display was plugged in or out on the GPU's ports (x17: `Notify
    /// (\_SB.PC00.PEG1.PEGP, 0x81)` from `\_GPE._L0F`). In Auto the GPU wakes so its driver
    /// can look; only Auto, since On is already powered and Off means integrated only.
    pub fn hotplug(&mut self, now: u64) {
        if self.mode == Mode::Auto { self.plug_until = now.saturating_add(PLUG_MS); }
    }
    /// The battery saver profile parks sooner.
    pub fn set_saver(&mut self, saver: bool) { self.idle_ms = if saver { IDLE_SAVER_MS } else { IDLE_MS }; }

    /// Unused long enough to give the power back (at once in `Off`).
    fn idle_over(&self, now: u64) -> bool {
        !self.wanted() && (self.mode == Mode::Off || now.saturating_sub(self.last_wanted) >= self.idle_ms)
    }

    /// The next step to perform, if any. Call after every report and on a timer.
    pub fn next(&mut self, now: u64) -> Option<Action> {
        self.plugging = self.mode == Mode::Auto && now < self.plug_until;
        if self.wanted() { self.last_wanted = now; }
        match self.state {
            State::Parked => self.wanted().then_some(Action::Wake),
            State::Failed { since } => (self.wanted() && now.saturating_sub(since) >= RETRY_MS).then_some(Action::Wake),
            State::Powered { since, started: false } => { self.state = State::Powered { since, started: true }; Some(Action::Start) }
            State::Powered { since, started: true } => {
                if self.idle_over(now) { self.state = State::Free { failed: false }; return Some(Action::Park); }
                // Demand but no driver: give up after a while, unless the person pinned it on.
                if self.mode == Mode::Auto && self.in_use() && now.saturating_sub(since) >= CLAIM_TIMEOUT_MS {
                    self.state = State::Free { failed: true };
                    return Some(Action::Park);
                }
                None
            }
            State::Active => {
                if !self.idle_over(now) { return None; }
                self.state = State::Releasing { since: now, revoked: false };
                Some(Action::Release)
            }
            State::Releasing { since, revoked: false } if now.saturating_sub(since) >= RELEASE_TIMEOUT_MS => {
                self.state = State::Releasing { since, revoked: true };
                Some(Action::Revoke)
            }
            State::Releasing { .. } => None,
            State::Free { .. } => Some(Action::Park),
        }
    }

    /// The outcome of [`Action::Wake`].
    pub fn woke(&mut self, ok: bool, now: u64) {
        self.state = if ok { State::Powered { since: now, started: false } } else { State::Failed { since: now } };
    }
    /// A driver (or VM) claimed the powered GPU.
    pub fn claimed(&mut self) -> bool {
        if !matches!(self.state, State::Powered { .. }) { return false; }
        self.state = State::Active;
        true
    }
    /// The holder refused to give the GPU back (still busy): it stays Active, and is asked
    /// again [`KEPT_RETRY_MS`] later (sooner if a use comes and goes).
    pub fn kept(&mut self, now: u64) {
        if !matches!(self.state, State::Releasing { .. }) { return; }
        self.last_wanted = now.saturating_add(KEPT_RETRY_MS.saturating_sub(self.idle_ms));
        self.state = State::Active;
    }
    /// The holder gave the GPU back (after `Release` or `Revoke`), or it died and the kernel
    /// took the lease back. Its uses go with it.
    pub fn released(&mut self, now: u64) {
        if !self.held() { return; }
        self.uses[Use::Clients as usize] = 0;
        self.uses[Use::Displays as usize] = 0;
        self.uses[Use::Guest as usize] = 0;
        self.last_wanted = now;
        self.state = State::Free { failed: false };
    }
    /// The outcome of [`Action::Park`]. A failed park leaves the GPU in D3hot, which every
    /// PCI function accepts; it still counts as parked.
    pub fn parked(&mut self, now: u64) {
        self.state = match self.state { State::Free { failed: true } => State::Failed { since: now }, _ => State::Parked };
    }
}

/// `sex_pdx::power::CTL_DGPU_USE` value: use kind in the low 3 bits, count above (0..31).
pub const fn use_value(what: Use, count: u8) -> u8 { (what as u8) | (if count > 31 { 31 } else { count }) << 3 }
/// None for a kind this version does not know.
pub fn decode_use(value: u8) -> Option<(Use, u8)> { Use::from_u8(value & 7).map(|u| (u, value >> 3)) }

/// Hybrid H3–H6 boot policy profile selected from firmware presence and power mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BootProfile {
    /// Default desktop boot: RTX compositor offload enabled when `NVGSP.PAK` is present.
    DesktopOffloadDefault,
    /// Dormant D3cold fallback: `NVGSP.PAK` missing, battery-saver, or `Mode::Off`.
    DormantD3Cold,
}

/// Resolve the Hybrid H3–H6 boot profile for `sexgpu-nv` and `sexdisplay`.
pub const fn resolve_boot_profile(
    nvgsp_pak_present: bool,
    battery_saver: bool,
    mode: Mode,
) -> BootProfile {
    if nvgsp_pak_present && !battery_saver && !matches!(mode, Mode::Off) {
        BootProfile::DesktopOffloadDefault
    } else {
        BootProfile::DormantD3Cold
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ClientHold {
    pd: u32,
    kind: Use,
    refs: u8,
}

/// Maximum distinct `(pd, kind)` active holds tracked simultaneously.
pub const MAX_HELD_CLIENTS: usize = 32;

/// Per-client `CTL_DGPU_USE` hold tracker for `sexgpu-nv` (Hybrid H3–H6).
#[derive(Clone, Copy, Debug)]
pub struct ClientHoldTracker {
    entries: [Option<ClientHold>; MAX_HELD_CLIENTS],
}

impl Default for ClientHoldTracker {
    fn default() -> Self { Self::new() }
}

impl ClientHoldTracker {
    pub const fn new() -> Self {
        Self { entries: [None; MAX_HELD_CLIENTS] }
    }

    pub fn acquire(&mut self, pd: u32, kind: Use) -> bool {
        if pd == 0 { return false; }
        let mut free_idx = None;
        for (i, slot) in self.entries.iter_mut().enumerate() {
            match slot {
                Some(h) if h.pd == pd && h.kind == kind => {
                    h.refs = h.refs.saturating_add(1);
                    return true;
                }
                None if free_idx.is_none() => free_idx = Some(i),
                _ => {}
            }
        }
        if let Some(i) = free_idx {
            self.entries[i] = Some(ClientHold { pd, kind, refs: 1 });
            true
        } else {
            false
        }
    }

    pub fn release(&mut self, pd: u32, kind: Use) -> bool {
        for slot in &mut self.entries {
            if let Some(h) = slot {
                if h.pd == pd && h.kind == kind {
                    if h.refs <= 1 {
                        *slot = None;
                    } else {
                        h.refs -= 1;
                    }
                    return true;
                }
            }
        }
        false
    }

    pub fn release_all_for_pd(&mut self, pd: u32) -> usize {
        let mut removed = 0usize;
        for slot in &mut self.entries {
            if slot.is_some_and(|h| h.pd == pd) {
                *slot = None;
                removed += 1;
            }
        }
        removed
    }

    pub fn clear_all(&mut self) {
        self.entries = [None; MAX_HELD_CLIENTS];
    }

    pub fn count(&self, kind: Use) -> u8 {
        let mut total = 0u16;
        for slot in self.entries.iter().flatten() {
            if slot.kind == kind {
                total = total.saturating_add(u16::from(slot.refs));
            }
        }
        total.min(31) as u8
    }

    pub fn has_hold(&self, pd: u32, kind: Use) -> bool {
        self.entries
            .iter()
            .flatten()
            .any(|h| h.pd == pd && h.kind == kind && h.refs > 0)
    }

    pub fn total_holds(&self) -> usize {
        self.entries.iter().flatten().map(|h| usize::from(h.refs)).sum()
    }

    pub fn encoded_use(&self, kind: Use) -> u8 {
        use_value(kind, self.count(kind))
    }

    pub fn should_enter_d3cold(&self, policy: &Policy) -> bool {
        self.total_holds() == 0
            && (matches!(policy.state, State::Parked | State::Free { .. } | State::Releasing { .. })
                || !policy.wanted())
    }
}

#[cfg(test)]
mod h3_h6_tests {
    use super::*;

    #[test]
    fn boot_profile_enables_offload_only_with_pack_and_non_saver() {
        assert_eq!(
            resolve_boot_profile(true, false, Mode::Auto),
            BootProfile::DesktopOffloadDefault
        );
        assert_eq!(
            resolve_boot_profile(false, false, Mode::Auto),
            BootProfile::DormantD3Cold
        );
        assert_eq!(
            resolve_boot_profile(true, true, Mode::Auto),
            BootProfile::DormantD3Cold
        );
        assert_eq!(
            resolve_boot_profile(true, false, Mode::Off),
            BootProfile::DormantD3Cold
        );
    }

    #[test]
    fn per_client_hold_tracker_aggregates_and_tears_down() {
        let mut tracker = ClientHoldTracker::new();
        assert!(tracker.acquire(1, Use::Clients));
        assert!(tracker.acquire(41, Use::Clients));
        assert!(tracker.acquire(53, Use::Displays));
        assert_eq!(tracker.count(Use::Clients), 2);
        assert_eq!(tracker.count(Use::Displays), 1);
        assert_eq!(decode_use(tracker.encoded_use(Use::Clients)), Some((Use::Clients, 2)));
        assert_eq!(tracker.release_all_for_pd(41), 1);
        assert_eq!(tracker.count(Use::Clients), 1);
        tracker.clear_all();
        assert_eq!(tracker.total_holds(), 0);
        let policy = Policy::new();
        assert!(tracker.should_enter_d3cold(&policy));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs the policy, performing actions with the given outcomes, until it settles.
    fn settle(p: &mut Policy, now: u64, driver_claims: bool) -> std::vec::Vec<Action> {
        let mut done = std::vec::Vec::new();
        for _ in 0..8 {
            let Some(a) = p.next(now) else { break };
            done.push(a);
            match a {
                Action::Wake => p.woke(true, now),
                Action::Start => { if driver_claims { p.claimed(); } }
                Action::Release | Action::Revoke => {}
                Action::Park => p.parked(now),
            }
        }
        done
    }

    #[test]
    fn a_hotplug_wakes_and_parks_again_if_no_display_lights() {
        let mut p = Policy::new();
        p.hotplug(1_000);
        assert_eq!(settle(&mut p, 1_000, true), [Action::Wake, Action::Start]);
        assert!(settle(&mut p, 15_999, true).is_empty(), "inside the plug window");
        assert!(settle(&mut p, 25_998, true).is_empty(), "then the idle window");
        assert_eq!(settle(&mut p, 26_000, true), [Action::Release]);
        p.released(26_100);
        assert_eq!(settle(&mut p, 26_100, true), [Action::Park]);
    }

    #[test]
    fn a_hotplug_then_a_lit_display_keeps_it_on() {
        let mut p = Policy::new();
        p.hotplug(0);
        settle(&mut p, 0, true);
        p.report(Use::Displays, 1, 3_000);
        assert!(settle(&mut p, 60_000, true).is_empty());
        assert_eq!(p.state, State::Active);
        // Unplugged: the driver reports no display, and the idle window parks it.
        p.report(Use::Displays, 0, 60_000);
        assert_eq!(settle(&mut p, 70_000, true), [Action::Release]);
    }

    #[test]
    fn a_hotplug_does_nothing_in_off() {
        let mut p = Policy::new();
        p.set_mode(Mode::Off, 0);
        p.hotplug(0);
        assert!(settle(&mut p, 0, true).is_empty());
        assert_eq!(p.state, State::Parked);
    }

    #[test]
    fn a_busy_holder_is_asked_again_a_minute_later() {
        let mut p = Policy::new();
        p.report(Use::Clients, 1, 0);
        settle(&mut p, 0, true);
        p.report(Use::Clients, 0, 0);
        assert_eq!(settle(&mut p, 10_000, true), [Action::Release]);
        p.kept(10_100);
        assert_eq!(p.state, State::Active);
        assert!(settle(&mut p, 70_099, true).is_empty());
        assert_eq!(settle(&mut p, 70_100, true), [Action::Release]);
    }

    #[test]
    fn stays_parked_with_no_use() {
        let mut p = Policy::new();
        assert!(settle(&mut p, 0, true).is_empty());
        assert_eq!(p.state, State::Parked);
    }

    #[test]
    fn a_client_wakes_and_idle_releases_then_parks() {
        let mut p = Policy::new();
        p.report(Use::Clients, 1, 100);
        assert_eq!(settle(&mut p, 100, true), [Action::Wake, Action::Start]);
        assert_eq!(p.state, State::Active);
        p.report(Use::Clients, 0, 5_000);
        assert!(settle(&mut p, 14_999, true).is_empty(), "still inside the idle window");
        assert_eq!(settle(&mut p, 15_000, true), [Action::Release]);
        p.released(15_200);
        assert_eq!(settle(&mut p, 15_200, true), [Action::Park]);
        assert_eq!(p.state, State::Parked);
    }

    #[test]
    fn use_returning_inside_the_window_keeps_it_on() {
        let mut p = Policy::new();
        p.report(Use::Clients, 1, 0);
        settle(&mut p, 0, true);
        p.report(Use::Clients, 0, 1_000);
        settle(&mut p, 9_000, true);
        p.report(Use::Clients, 2, 9_500);
        assert!(settle(&mut p, 30_000, true).is_empty());
        assert_eq!(p.state, State::Active);
    }

    #[test]
    fn a_silent_holder_is_revoked() {
        let mut p = Policy::new();
        p.report(Use::Displays, 1, 0);
        settle(&mut p, 0, true);
        p.report(Use::Displays, 0, 0);
        assert_eq!(settle(&mut p, IDLE_MS, true), [Action::Release]);
        assert!(settle(&mut p, IDLE_MS + RELEASE_TIMEOUT_MS - 1, true).is_empty());
        assert_eq!(settle(&mut p, IDLE_MS + RELEASE_TIMEOUT_MS, true), [Action::Revoke]);
        assert!(settle(&mut p, IDLE_MS + 60_000, true).is_empty(), "revoke is sent once");
        p.released(IDLE_MS + 60_000);
        assert_eq!(settle(&mut p, IDLE_MS + 60_000, true), [Action::Park]);
    }

    #[test]
    fn a_dead_driver_drops_its_uses() {
        let mut p = Policy::new();
        p.report(Use::Clients, 3, 0);
        settle(&mut p, 0, true);
        p.released(50);
        assert!(!p.in_use());
        assert_eq!(settle(&mut p, 50, true), [Action::Park]);
        assert_eq!(p.state, State::Parked);
    }

    #[test]
    fn manual_on_pins_power_without_a_driver() {
        let mut p = Policy::new();
        p.set_mode(Mode::On, 0);
        assert_eq!(settle(&mut p, 0, false), [Action::Wake, Action::Start]);
        assert!(settle(&mut p, 10 * CLAIM_TIMEOUT_MS, false).is_empty());
        assert!(matches!(p.state, State::Powered { .. }));
        p.set_mode(Mode::Auto, 100_000);
        assert!(settle(&mut p, 100_000 + IDLE_MS - 1, false).is_empty());
        assert_eq!(settle(&mut p, 100_000 + IDLE_MS, false), [Action::Park]);
    }

    #[test]
    fn off_parks_at_once_and_ignores_demand() {
        let mut p = Policy::new();
        p.set_mode(Mode::On, 0);
        settle(&mut p, 0, false);
        p.set_mode(Mode::Off, 10);
        assert_eq!(settle(&mut p, 10, false), [Action::Park]);
        p.report(Use::Clients, 1, 20);
        assert!(settle(&mut p, 20, true).is_empty());
        assert_eq!(p.state, State::Parked);
    }

    #[test]
    fn no_claimer_gives_up_and_backs_off() {
        let mut p = Policy::new();
        p.report(Use::Clients, 1, 0);
        assert_eq!(settle(&mut p, 0, false), [Action::Wake, Action::Start]);
        assert_eq!(settle(&mut p, CLAIM_TIMEOUT_MS, false), [Action::Park]);
        assert!(matches!(p.state, State::Failed { .. }));
        assert!(settle(&mut p, CLAIM_TIMEOUT_MS + RETRY_MS - 1, false).is_empty());
        assert_eq!(settle(&mut p, CLAIM_TIMEOUT_MS + RETRY_MS, true), [Action::Wake, Action::Start]);
        assert_eq!(p.state, State::Active);
    }

    #[test]
    fn a_failed_wake_backs_off() {
        let mut p = Policy::new();
        p.report(Use::Audio, 1, 0);
        assert_eq!(p.next(0), Some(Action::Wake));
        p.woke(false, 0);
        assert_eq!(p.next(1), None);
        assert_eq!(p.next(RETRY_MS), Some(Action::Wake));
    }

    #[test]
    fn a_game_launch_wakes_and_outlives_a_driver_restart() {
        let mut p = Policy::new();
        p.report(Use::Launches, 1, 0);
        assert_eq!(settle(&mut p, 0, true), [Action::Wake, Action::Start]);
        p.released(100);
        assert_eq!(p.uses[Use::Launches as usize], 1, "a dead driver does not end the game");
        assert_eq!(settle(&mut p, 100, true), [Action::Park, Action::Wake, Action::Start]);
        p.report(Use::Launches, 0, 200);
        assert_eq!(settle(&mut p, 200 + IDLE_MS, true), [Action::Release]);
    }

    #[test]
    fn saver_parks_sooner() {
        let mut p = Policy::new();
        p.set_saver(true);
        p.report(Use::Clients, 1, 0);
        settle(&mut p, 0, true);
        p.report(Use::Clients, 0, 0);
        assert_eq!(settle(&mut p, IDLE_SAVER_MS, true), [Action::Release]);
    }

    #[test]
    fn use_values_round_trip() {
        for what in [Use::Clients, Use::Displays, Use::Audio, Use::Guest, Use::Launches] {
            for n in [0u8, 1, 17, 31] { assert_eq!(decode_use(use_value(what, n)), Some((what, n))); }
        }
        assert_eq!(decode_use(use_value(Use::Clients, 200)), Some((Use::Clients, 31)));
        assert_eq!(decode_use(5), None);
    }
}
