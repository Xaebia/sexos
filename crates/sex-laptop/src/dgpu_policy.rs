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

/// How long the GPU stays powered after its last use (Linux's fine-grained RTD3 mode
/// waits a few seconds; 5 s keeps back-to-back launches warm without burning idle watts).
pub const IDLE_MS: u64 = 5_000;
/// The same on the battery saver profile.
pub const IDLE_SAVER_MS: u64 = 1_500;
/// How long a driver may take to give the GPU back before its lease is revoked.
pub const RELEASE_TIMEOUT_MS: u64 = 5_000;
/// How long a powered GPU waits for a driver to claim it while something asks for it
/// (a GSP boot takes about two seconds).
pub const CLAIM_TIMEOUT_MS: u64 = 8_000;
/// How long a display hot-plug keeps the GPU wanted: a GSP boot (about 2 s), the
/// driver reading HPD and lighting the port, then its `Displays` report takes over.
/// Firmware sends the same notify for plug and unplug; an unplug of a parked GPU costs
/// one wake and this window plus `idle_ms`.
pub const PLUG_MS: u64 = 6_000;
/// Cooldown after a hot-plug probe finishes with zero lit displays, debouncing repeated
/// spurious GPE/HPD wakes while parked.
pub const HOTPLUG_COOLDOWN_MS: u64 = 30_000;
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
    /// True if a `Displays > 0` report was seen during the current hot-plug window.
    plug_ever_lit: bool,
    /// Debounce deadline after a spurious hot-plug probe with zero displays.
    hotplug_cooldown_until: u64,
    /// True while any GPU memory or VT-d DMA loan/job is live (never cut power).
    pub loans_active: bool,
}

impl Default for Policy { fn default() -> Self { Self::new() } }

impl Policy {
    /// A GPU the kernel parked at boot.
    pub const fn new() -> Self {
        Policy {
            mode: Mode::Auto, uses: [0; USES], state: State::Parked, idle_ms: IDLE_MS,
            last_wanted: 0, plug_until: 0, plugging: false, plug_ever_lit: false, hotplug_cooldown_until: 0,
            loans_active: false,
        }
    }
    /// A GPU left powered at boot for a driver that already claimed its lease.
    pub const fn seeded_active(now: u64) -> Self {
        Policy {
            mode: Mode::Auto, uses: [0; USES], state: State::Active, idle_ms: IDLE_MS,
            last_wanted: now, plug_until: 0, plugging: false, plug_ever_lit: false, hotplug_cooldown_until: 0,
            loans_active: false,
        }
    }
    pub fn in_use(&self) -> bool { self.uses.iter().any(|u| *u != 0) }
    /// Whether the GPU should have power now.
    pub fn wanted(&self) -> bool {
        match self.mode { Mode::On => true, Mode::Off => self.loans_active, Mode::Auto => self.in_use() || self.plugging || self.loans_active }
    }
    /// Whether a driver or VM may be using the GPU's memory and DMA.
    pub fn held(&self) -> bool { matches!(self.state, State::Active | State::Releasing { .. }) }

    pub fn set_mode(&mut self, mode: Mode, now: u64) {
        // Leaving On counts as a last use now, so Auto waits its idle time before parking.
        if self.mode == Mode::On { self.last_wanted = now; }
        // A pinned GPU nobody claimed gets a fresh claim window.
        if let State::Powered { started, .. } = self.state { self.state = State::Powered { since: now, started }; }
        if mode == Mode::Auto { self.hotplug_cooldown_until = 0; }
        self.mode = mode;
    }
    pub fn report(&mut self, what: Use, count: u8, now: u64) {
        if self.uses[what as usize] != 0 && count == 0 { self.last_wanted = now; }
        if matches!(what, Use::Displays) && count != 0 {
            self.plug_ever_lit = true;
            self.hotplug_cooldown_until = 0;
        }
        self.uses[what as usize] = count;
    }
    /// The firmware said a display was plugged in or out on the GPU's ports (x17: `Notify
    /// (\_SB.PC00.PEG1.PEGP, 0x81)` from `\_GPE._L0F`). In Auto the GPU wakes so its driver
    /// can look; only Auto, since On is already powered and Off means integrated only.
    /// Spurious hot-plug events while parked are debounced for `HOTPLUG_COOLDOWN_MS`.
    pub fn hotplug(&mut self, now: u64) {
        if self.mode != Mode::Auto { return; }
        if self.state == State::Parked && now < self.hotplug_cooldown_until { return; }
        self.plug_until = now.saturating_add(PLUG_MS);
        self.plug_ever_lit = false;
    }
    /// The battery saver profile parks sooner.
    pub fn set_saver(&mut self, saver: bool) { self.idle_ms = if saver { IDLE_SAVER_MS } else { IDLE_MS }; }

    /// Synchronizes policy state when the kernel reports no lease is held anymore
    /// (clean release or driver exit) while nothing wants the GPU.
    pub fn sync_kernel_held(&mut self, kernel_held: bool, now: u64) {
        if self.held() && !kernel_held && !self.wanted() {
            self.released(now);
        }
    }

    /// Updates live GPU memory/DMA loan state; RTD3 never powers down while true.
    pub fn set_loans_active(&mut self, active: bool, now: u64) {
        if self.loans_active && !active {
            self.last_wanted = now;
        }
        self.loans_active = active;
    }

    /// Unused long enough to give the power back (at once in `Off`, never while loans live).
    fn idle_over(&self, now: u64) -> bool {
        !self.loans_active && !self.wanted() && (self.mode == Mode::Off || now.saturating_sub(self.last_wanted) >= self.idle_ms)
    }

    /// The next step to perform, if any. Call after every report and on a timer.
    pub fn next(&mut self, now: u64) -> Option<Action> {
        let was_plugging = self.plugging;
        self.plugging = self.mode == Mode::Auto && now < self.plug_until;
        if was_plugging && !self.plugging && !self.plug_ever_lit && self.uses[Use::Displays as usize] == 0 {
            self.hotplug_cooldown_until = now.saturating_add(HOTPLUG_COOLDOWN_MS);
        }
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
            State::Releasing { .. } if self.loans_active => {
                self.state = State::Active;
                None
            }
            State::Releasing { since, revoked: false } if now.saturating_sub(since) >= RELEASE_TIMEOUT_MS => {
                self.state = State::Releasing { since, revoked: true };
                Some(Action::Revoke)
            }
            State::Releasing { .. } => None,
            State::Free { .. } if self.loans_active => {
                self.state = State::Active;
                None
            }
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
        assert!(settle(&mut p, 1_000 + PLUG_MS - 1, true).is_empty(), "inside the plug window");
        assert!(settle(&mut p, 1_000 + PLUG_MS + IDLE_MS - 2, true).is_empty(), "then the idle window");
        assert_eq!(settle(&mut p, 1_000 + PLUG_MS + IDLE_MS, true), [Action::Release]);
        p.released(1_000 + PLUG_MS + IDLE_MS + 100);
        assert_eq!(settle(&mut p, 1_000 + PLUG_MS + IDLE_MS + 100, true), [Action::Park]);
    }

    #[test]
    fn spurious_hotplug_cooldown_debounces_repeated_wakes() {
        let mut p = Policy::new();
        p.hotplug(1_000);
        assert_eq!(settle(&mut p, 1_000, true), [Action::Wake, Action::Start]);
        let end_plug = 1_000 + PLUG_MS;
        assert!(settle(&mut p, end_plug - 1, true).is_empty());
        assert!(settle(&mut p, end_plug + IDLE_MS - 2, true).is_empty());
        assert_eq!(settle(&mut p, end_plug + IDLE_MS, true), [Action::Release]);
        p.released(end_plug + IDLE_MS);
        assert_eq!(settle(&mut p, end_plug + IDLE_MS, true), [Action::Park]);
        assert_eq!(p.state, State::Parked);
        // Repeated spurious hotplugs inside HOTPLUG_COOLDOWN_MS stay parked.
        p.hotplug(end_plug + IDLE_MS + 100);
        assert!(settle(&mut p, end_plug + IDLE_MS + 100, true).is_empty());
        assert_eq!(p.state, State::Parked);
        // After cooldown expires, a fresh hotplug wakes again.
        let after_cooldown = end_plug + IDLE_MS + HOTPLUG_COOLDOWN_MS;
        p.hotplug(after_cooldown);
        assert_eq!(settle(&mut p, after_cooldown, true), [Action::Wake, Action::Start]);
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
        assert_eq!(settle(&mut p, 60_000 + IDLE_MS, true), [Action::Release]);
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
        assert_eq!(settle(&mut p, IDLE_MS, true), [Action::Release]);
        p.kept(IDLE_MS + 100);
        assert_eq!(p.state, State::Active);
        assert!(settle(&mut p, IDLE_MS + 100 + KEPT_RETRY_MS - 1, true).is_empty());
        assert_eq!(settle(&mut p, IDLE_MS + 100 + KEPT_RETRY_MS, true), [Action::Release]);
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
        assert!(settle(&mut p, 5_000 + IDLE_MS - 1, true).is_empty(), "still inside the idle window");
        assert_eq!(settle(&mut p, 5_000 + IDLE_MS, true), [Action::Release]);
        p.released(5_000 + IDLE_MS + 200);
        assert_eq!(settle(&mut p, 5_000 + IDLE_MS + 200, true), [Action::Park]);
        assert_eq!(p.state, State::Parked);
    }

    #[test]
    fn sync_kernel_held_releases_and_parks_when_no_lease_held() {
        let mut p = Policy::seeded_active(0);
        p.sync_kernel_held(false, 100);
        assert_eq!(settle(&mut p, 100, true), [Action::Park]);
        assert_eq!(p.state, State::Parked);
    }

    #[test]
    fn use_returning_inside_the_window_keeps_it_on() {
        let mut p = Policy::new();
        p.report(Use::Clients, 1, 0);
        settle(&mut p, 0, true);
        p.report(Use::Clients, 0, 1_000);
        settle(&mut p, 1_000 + IDLE_MS - 1_000, true);
        p.report(Use::Clients, 2, 1_000 + IDLE_MS - 500);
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

    #[test]
    fn rtd3_never_parks_or_revokes_while_gpu_loans_active() {
        let mut p = Policy::seeded_active(0);
        p.set_loans_active(true, 0);
        // Active loans keep GPU powered in Auto and even override Mode::Off.
        assert_eq!(p.next(IDLE_MS * 10), None);
        p.set_mode(Mode::Off, IDLE_MS * 10);
        assert_eq!(p.next(IDLE_MS * 20), None);
        assert_eq!(p.state, State::Active);

        // If a loan appears while Releasing, policy reclaims to Active and never Revokes/Parks.
        p.set_mode(Mode::Auto, IDLE_MS * 20);
        p.set_loans_active(false, IDLE_MS * 20);
        assert_eq!(p.next(IDLE_MS * 21), Some(Action::Release));
        assert!(matches!(p.state, State::Releasing { .. }));
        p.set_loans_active(true, IDLE_MS * 21 + 100);
        assert_eq!(p.next(IDLE_MS * 21 + RELEASE_TIMEOUT_MS + 100), None);
        assert_eq!(p.state, State::Active);

        // Dropping loans starts a fresh idle window and releases cleanly after IDLE_MS.
        let t_done = IDLE_MS * 22;
        p.set_loans_active(false, t_done);
        assert_eq!(p.next(t_done + IDLE_MS - 1), None);
        assert_eq!(p.next(t_done + IDLE_MS), Some(Action::Release));
    }
}
