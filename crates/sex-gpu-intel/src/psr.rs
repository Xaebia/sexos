// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! eDP Panel Self-Refresh (PSR1) entry/exit and static-frame hysteresis (Gen12).
//!
//! Follows Intel PRM Vol 12 / Linux `intel_psr.c`:
//! - Never runs during the traced boot readout (`hw_replay.rs` stays exact).
//! - Only activates on an eDP SST pipe when the sink advertises PSR in DPCD `0x070`
//!   and firmware did not leave PSR2 selective update running.
//! - Uses `PSR_LINK_STANDBY` (`EDP_PSR_CTL` bit 27) and DPCD `0x170` `MAIN_LINK_ACTIVE`
//!   so exiting PSR on a flip or cursor move does not require full link retraining.

use crate::aux::{self, dpcd};
use crate::regs::*;
use crate::{wait_for, Error, Mmio};

/// Consecutive static milliseconds before entering PSR1.
pub const STATIC_ENTER_MS: u64 = 250;
/// Idle frames hardware waits before entering self-refresh after PSR_ENABLE is set.
pub const IDLE_FRAMES: u32 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Unsupported,
    Idle,
    Active,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PsrPolicy {
    pub enabled: bool,
    /// Require DPCD `0x070 >= DP_PSR2_WITH_Y_COORD_IS_SUPPORTED` (3 = PSR2 selective update)
    /// before enabling PSR on x17 panels; keeps PSR off on unvalidated PSR1-only panels.
    pub require_psr2_su: bool,
}

impl PsrPolicy {
    pub const DEFAULT: Self = Self { enabled: true, require_psr2_su: true };
    pub fn from_cmdline(cmdline: &str) -> Self {
        let mut p = Self::DEFAULT;
        for w in cmdline.split_ascii_whitespace() {
            if w == "psr=0" || w == "safe" { p.enabled = false; }
            else if w == "psr=1" { p.enabled = true; p.require_psr2_su = false; }
        }
        p
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Controller {
    pub pipe: u32,
    pub port: u32,
    pub link_standby: bool,
    pub dpcd_caps: [u8; 2],
    pub state: State,
    pub last_activity_ms: u64,
    pub entries: u64,
    pub exits: u64,
}

impl Controller {
    pub const fn unsupported() -> Self {
        Self {
            pipe: 0,
            port: 0,
            link_standby: true,
            dpcd_caps: [0; 2],
            state: State::Unsupported,
            last_activity_ms: 0,
            entries: 0,
            exits: 0,
        }
    }

    /// Probes DPCD PSR capability after display takeover with default safety policy
    /// (disabled on x17 unless DPCD confirms PSR2 selective update).
    pub fn probe_after_takeover(
        m: &mut impl Mmio,
        pipe: u32,
        port: u32,
        psr2_active: bool,
        now_ms: u64,
    ) -> Self {
        Self::probe_with_policy(m, pipe, port, psr2_active, PsrPolicy::DEFAULT, now_ms)
    }

    /// Probes DPCD `0x070..=0x071` under `policy` (`psr=0` boot switch disables unconditionally).
    pub fn probe_with_policy(
        m: &mut impl Mmio,
        pipe: u32,
        port: u32,
        psr2_active: bool,
        policy: PsrPolicy,
        now_ms: u64,
    ) -> Self {
        if !policy.enabled || psr2_active {
            return Self::unsupported();
        }
        let mut caps = [0u8; 2];
        if aux::dpcd_read(m, port, dpcd::PSR_SUPPORT, &mut caps).is_err() {
            return Self::unsupported();
        }
        let su_ok = if policy.require_psr2_su {
            caps[0] >= dpcd::DP_PSR2_WITH_Y_COORD_IS_SUPPORTED
        } else {
            caps[0] >= dpcd::DP_PSR_IS_SUPPORTED
        };
        if !su_ok {
            return Self { dpcd_caps: caps, ..Self::unsupported() };
        }
        // DPCD 0x071 bit 0 (`DP_PSR_NO_TRAIN_ON_EXIT`, Linux `intel_psr.c`): keep link in
        // standby only when sink supports fast exit without link retraining.
        let link_standby = (caps[1] & dpcd::DP_PSR_NO_TRAIN_ON_EXIT) != 0;
        let ctl_on = (m.read(trans(pipe, PSR_CTL)) & PSR_ENABLE) != 0;
        Self {
            pipe,
            port,
            link_standby,
            dpcd_caps: caps,
            state: if ctl_on { State::Active } else { State::Idle },
            last_activity_ms: now_ms,
            entries: 0,
            exits: 0,
        }
    }

    pub fn is_supported(&self) -> bool {
        self.state != State::Unsupported
    }

    pub fn is_active(&self) -> bool {
        self.state == State::Active
    }

    /// Remaining ms until PSR1 static entry if armed and idle (`None` once active or unsupported).
    pub fn pending_enter_ms(&self, now_ms: u64) -> Option<u64> {
        if self.state != State::Idle {
            return None;
        }
        Some(STATIC_ENTER_MS.saturating_sub(now_ms.saturating_sub(self.last_activity_ms)).max(1))
    }

    /// Records frame/cursor activity; exits PSR1 if currently active.
    pub fn note_activity(
        &mut self,
        m: &mut impl Mmio,
        now_ms: u64,
        wait_idle: bool,
        budget: u32,
    ) -> Result<bool, Error> {
        self.last_activity_ms = now_ms;
        if self.state != State::Active {
            return Ok(false);
        }
        exit_psr1(m, self.pipe, self.port, wait_idle, budget)?;
        self.state = State::Idle;
        self.exits = self.exits.saturating_add(1);
        Ok(true)
    }

    /// Checks whether the panel has been static long enough to enter PSR1.
    pub fn tick_idle(&mut self, m: &mut impl Mmio, now_ms: u64) -> Result<bool, Error> {
        if self.state != State::Idle {
            return Ok(false);
        }
        if now_ms.saturating_sub(self.last_activity_ms) < STATIC_ENTER_MS {
            return Ok(false);
        }
        enter_psr1(m, self.pipe, self.port, self.link_standby)?;
        self.state = State::Active;
        self.entries = self.entries.saturating_add(1);
        Ok(true)
    }

    /// Exits PSR1 before panel sleep (DPCD D3).
    pub fn suspend(&mut self, m: &mut impl Mmio, budget: u32) -> Result<bool, Error> {
        if self.state != State::Active {
            return Ok(false);
        }
        exit_psr1(m, self.pipe, self.port, true, budget)?;
        self.state = State::Idle;
        self.exits = self.exits.saturating_add(1);
        Ok(true)
    }
}

/// Configures sink DPCD `0x170` and enables `EDP_PSR_CTL` on `pipe`.
pub fn enter_psr1(m: &mut impl Mmio, pipe: u32, port: u32, link_standby: bool) -> Result<(), Error> {
    let mut cfg = dpcd::DP_PSR_ENABLE;
    if link_standby {
        cfg |= dpcd::DP_PSR_MAIN_LINK_ACTIVE;
    }
    aux::dpcd_write(m, port, dpcd::PSR_EN_CFG, &[cfg])?;
    // Linux `drivers/gpu/drm/i915/display/intel_psr.c::hsw_activate_psr1`:
    // enable PSR1 with max sleep time (0x1f << 20), 6 idle frames, and optional link standby.
    let mut ctl = PSR_ENABLE | PSR_MAX_SLEEP_TIME_MAX | (IDLE_FRAMES & PSR_IDLE_FRAMES_MASK);
    if link_standby {
        ctl |= PSR_LINK_STANDBY;
    }
    m.write(trans(pipe, PSR_CTL), ctl);
    let _ = m.read(trans(pipe, PSR_CTL));
    Ok(())
}

/// Disables `EDP_PSR_CTL`, optionally waits for `PSR_STATUS` to reach IDLE, and clears DPCD `0x170`.
pub fn exit_psr1(
    m: &mut impl Mmio,
    pipe: u32,
    port: u32,
    wait_idle: bool,
    budget: u32,
) -> Result<(), Error> {
    m.modify(trans(pipe, PSR_CTL), PSR_ENABLE, 0);
    if wait_idle {
        wait_for(m, trans(pipe, PSR_STATUS), PSR_STATUS_STATE_MASK, PSR_STATUS_IDLE, budget)?;
    }
    let _ = aux::dpcd_write(m, port, dpcd::PSR_EN_CFG, &[0]);
    Ok(())
}

/// True when `PSR_STATUS` reports a non-idle PSR state.
pub fn hw_active(m: &mut impl Mmio, pipe: u32) -> bool {
    (m.read(trans(pipe, PSR_STATUS)) & PSR_STATUS_STATE_MASK) != PSR_STATUS_IDLE
}
