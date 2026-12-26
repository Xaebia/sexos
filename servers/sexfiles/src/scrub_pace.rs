// SPDX-License-Identifier: GPL-3.0-only
//! When Files may do the next step of its own check of the file tree after a start.
//! A program that sends one request after another leaves a pause of microseconds between
//! them. A step in each such pause made 512 reads take 450 ms instead of 44 on the x17.
//! So a step runs at every look once requests have rested for `QUIET` ticks, and while
//! they keep coming only every `SHARE` ticks: with about 0.4 ms a step (4 leaves) that is
//! some 5 % of the time, and a system that never rests is still checked in minutes.

/// Leaves of the tree read in one step.
pub const LEAVES: usize = 4;
const QUIET: u64 = 5;
const SHARE: u64 = 8;

/// Steps so far: `quiet` once requests rested, `shared` while they kept coming.
pub struct Pace { request: u64, step: u64, pub first: u64, pub quiet: u64, pub shared: u64 }

impl Pace {
    pub const fn new() -> Self { Pace { request: 0, step: 0, first: 0, quiet: 0, shared: 0 } }
    /// A request was taken at tick `now`.
    pub fn request(&mut self, now: u64) { self.request = now; }
    /// Whether a step may run at tick `now`. True counts as the step.
    pub fn due(&mut self, now: u64) -> bool {
        let quiet = now.saturating_sub(self.request) >= QUIET;
        if !quiet && now.saturating_sub(self.step) < SHARE { return false; }
        if self.steps() == 0 { self.first = now; }
        if quiet { self.quiet += 1 } else { self.shared += 1 }
        self.step = now;
        true
    }
    pub fn steps(&self) -> u64 { self.quiet + self.shared }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pause_between_two_quick_requests_is_not_used() {
        let mut p = Pace::new();
        assert!(p.due(1000));
        // Many requests in one tick, and a look after each: not one step.
        for _ in 0..1000 { p.request(1001); assert!(!p.due(1001)); }
        // The 45 ms of the x17's 512 reads: a handful of steps, not 250.
        let steps = (1001..=1045).flat_map(|t| [t; 11]).filter(|t| { p.request(*t); p.due(*t) }).count();
        assert_eq!(steps, 5);
    }
    #[test]
    fn a_system_that_never_rests_is_checked_in_minutes() {
        // 72,000 leaves, about what the x17's disk had on 2026-12-25; a request every tick.
        let (mut p, mut now) = (Pace::new(), 1000);
        while p.steps() < 72_000 / LEAVES as u64 { p.request(now); p.due(now); now += 1; }
        assert_eq!(p.quiet, 0);
        assert!(now < 150_000, "{now}");
    }
    #[test]
    fn quiet_time_is_used_at_every_look() {
        let mut p = Pace::new();
        p.due(1000);
        p.request(1002);
        assert!((1002..1002 + QUIET).all(|now| !p.due(now)));
        assert!((0..100).all(|_| p.due(1002 + QUIET)));
    }
}
