// SPDX-License-Identifier: GPL-3.0-only
//! When Files may do the next step of its own check of the file tree after a start.
//! A step takes over a millisecond, and a program that sends one request after another
//! leaves a pause of microseconds between them. A step in each such pause made 512 reads
//! take 450 ms instead of 44 on the x17. So a step waits until requests have rested for
//! `QUIET` ticks, but never longer than `LONGEST` ticks after the step before it: a
//! system that is always busy still gets checked, at under a hundredth of its time.

const QUIET: u64 = 5;
const LONGEST: u64 = 250;

pub struct Pace { request: u64, step: u64 }

impl Pace {
    pub const fn new() -> Self { Pace { request: 0, step: 0 } }
    /// A request was taken at tick `now`.
    pub fn request(&mut self, now: u64) { self.request = now; }
    /// Whether a step may run at tick `now`. True counts as the step.
    pub fn due(&mut self, now: u64) -> bool {
        let due = now.saturating_sub(self.request) >= QUIET || now.saturating_sub(self.step) >= LONGEST;
        // Counted from the last step also in the quiet, so the first pause after it is free.
        if due { self.step = now; }
        due
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pause_between_two_requests_is_not_used() {
        let mut p = Pace::new();
        assert!(p.due(1000));
        // A request every tick, and a look in each pause: no step for LONGEST ticks.
        for now in 1001..1000 + LONGEST { p.request(now); assert!(!p.due(now), "{now}"); }
    }
    #[test]
    fn a_busy_system_still_gets_its_steps() {
        let mut p = Pace::new();
        p.due(1000);
        let steps = (1001..=11_000).filter(|now| { p.request(*now); p.due(*now) }).count() as u64;
        assert_eq!(steps, 10_000 / LONGEST);
    }
    #[test]
    fn quiet_time_is_used_at_every_look() {
        let mut p = Pace::new();
        p.due(1000);
        p.request(1010);
        assert!((1010..1010 + QUIET).all(|now| !p.due(now)));
        assert!((0..100).all(|_| p.due(1010 + QUIET)));
    }
}
