// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! NVMe Autonomous Power State Transitions (APST): the table that lets an idle SSD drop
//! into its low-power states by itself, which on a laptop is most of the drive's
//! battery cost. Same policy as Linux's defaults: a non-operational state whose entry
//! plus exit latency is at most 15 ms is entered after 100 ms idle, one of at most
//! 100 ms after 2 s idle; states whose entry plus exit latency exceeds the 100 ms
//! ceiling are not used.

/// Identify Controller offsets.
pub const ID_RTD3R: usize = 92;
pub const ID_RTD3E: usize = 96;
pub const ID_NPSS: usize = 263;
pub const ID_APSTA: usize = 265;
pub const ID_PSD: usize = 2048;
pub const PSD_BYTES: usize = 32;
/// Set Features feature id for APST, and its 256-byte table.
pub const FID_APST: u32 = 0x0C;
/// Set Features feature id for Power Management (D3/suspend target power state).
pub const FID_POWER_MGMT: u32 = 0x02;
pub const ENTRIES: usize = 32;

/// Linux's default_ps_max_latency_us, on entry plus exit.
pub const MAX_EXIT_LATENCY_US: u64 = 100_000;
const LATENCY_TOLERANCE_US: [u64; 2] = [15_000, 100_000];
const IDLE_TIMEOUT_MS: [u64; 2] = [100, 2_000];
/// Aggressive laptop battery timeouts: enter <=15ms states in 50ms, <=100ms states in 500ms
/// so sub-second system ticks still allow PS4/RTD3 residency between bursts.
pub const BATTERY_IDLE_TIMEOUT_MS: [u64; 2] = [50, 500];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerState { pub non_operational: bool, pub entry_us: u32, pub exit_us: u32 }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub table: [u64; ENTRIES],
    /// Deepest state a transition may reach.
    pub deepest: u8,
    /// Worst entry + exit latency among the states used, in microseconds.
    pub worst_latency_us: u64,
}

fn u32_at(id: &[u8], at: usize) -> u32 { u32::from_le_bytes([id[at], id[at + 1], id[at + 2], id[at + 3]]) }

/// Whether the controller supports APST, and its power state descriptors.
pub fn parse(id: &[u8]) -> Option<([PowerState; ENTRIES], u8)> {
    if id.len() < ID_PSD + ENTRIES * PSD_BYTES || id[ID_APSTA] & 1 == 0 { return None; }
    let npss = id[ID_NPSS].min((ENTRIES - 1) as u8);
    let mut states = [PowerState { non_operational: false, entry_us: 0, exit_us: 0 }; ENTRIES];
    for (i, s) in states.iter_mut().enumerate().take(npss as usize + 1) {
        let d = ID_PSD + i * PSD_BYTES;
        *s = PowerState { non_operational: id[d + 3] & 0x02 != 0, entry_us: u32_at(id, d + 4), exit_us: u32_at(id, d + 8) };
    }
    Some((states, npss))
}

/// The APST table, or None when no state is worth using. `skip_deepest` is for
/// drives known to misbehave in their deepest state.
pub fn plan(states: &[PowerState; ENTRIES], npss: u8, skip_deepest: bool) -> Option<Plan> {
    plan_with_timeouts(states, npss, skip_deepest, IDLE_TIMEOUT_MS)
}

pub fn plan_battery(states: &[PowerState; ENTRIES], npss: u8, skip_deepest: bool) -> Option<Plan> {
    plan_with_timeouts(states, npss, skip_deepest, BATTERY_IDLE_TIMEOUT_MS)
}

pub fn plan_with_timeouts(
    states: &[PowerState; ENTRIES],
    npss: u8,
    skip_deepest: bool,
    timeouts_ms: [u64; 2],
) -> Option<Plan> {
    let mut table = [0u64; ENTRIES];
    let mut target = 0u64;
    let mut deepest = None;
    let mut worst = 0u64;
    for state in (0..=npss.min((ENTRIES - 1) as u8) as usize).rev() {
        if target != 0 { table[state] = target; }
        if state == npss as usize && skip_deepest { continue; }
        let s = states[state];
        let total = s.entry_us as u64 + s.exit_us as u64;
        // Like Linux, a state over the ceiling is passed over before the tier search,
        // so it cannot use up the tiers and hide shallower states.
        if !s.non_operational || total > MAX_EXIT_LATENCY_US { continue; }
        // Select tier independently per state (reverse loop means shallower PS3 often has
        // much lower latency than PS4; carrying tier monotonically gave PS3 a 2 s timeout!).
        let tier = match LATENCY_TOLERANCE_US.iter().position(|&tol| total <= tol) {
            Some(t) => t,
            None => continue,
        };
        target = ((state as u64) << 3) | (timeouts_ms[tier] << 8);
        deepest.get_or_insert(state as u8);
        worst = worst.max(total);
    }
    deepest.map(|deepest| Plan { table, deepest, worst_latency_us: worst })
}

/// RTD3 Resume (`RTD3R`) and Entry (`RTD3E`) latencies in microseconds from Identify Controller.
pub fn rtd3_latencies(id: &[u8]) -> Option<(u32, u32)> {
    if id.len() < ID_RTD3E + 4 {
        return None;
    }
    let rtd3r = u32::from_le_bytes(id[ID_RTD3R..ID_RTD3R + 4].try_into().ok()?);
    let rtd3e = u32::from_le_bytes(id[ID_RTD3E..ID_RTD3E + 4].try_into().ok()?);
    Some((rtd3r, rtd3e))
}

/// Drives whose deepest state is unreliable on some laptops (Linux's
/// NVME_QUIRK_NO_DEEPEST_PS list for laptop parts).
pub fn skip_deepest(vendor: u16, device: u16) -> bool {
    matches!((vendor, device), (0x144d, 0xa802) | (0x1c5c, 0x1504) | (0x1987, 0x5016))
}

/// Deepest non-operational power state suitable for system sleep (`FID_POWER_MGMT`),
/// respecting `MAX_EXIT_LATENCY_US` and the `skip_deepest` quirk.
pub fn sleep_power_state(states: &[PowerState; ENTRIES], npss: u8, skip: bool) -> Option<u8> {
    let top = npss.min((ENTRIES - 1) as u8) as usize;
    for s in (0..=top).rev() {
        if s == npss as usize && skip { continue; }
        let st = states[s];
        let total = st.entry_us as u64 + st.exit_us as u64;
        if st.non_operational && total <= MAX_EXIT_LATENCY_US {
            return Some(s as u8);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sleep_power_state_respects_quirk_and_latency() {
        let mut states = [PowerState { non_operational: false, entry_us: 0, exit_us: 0 }; ENTRIES];
        states[3] = PowerState { non_operational: true, entry_us: 2_000, exit_us: 8_000 };
        states[4] = PowerState { non_operational: true, entry_us: 10_000, exit_us: 20_000 };
        assert_eq!(sleep_power_state(&states, 4, false), Some(4));
        assert_eq!(sleep_power_state(&states, 4, true), Some(3));
    }
}
