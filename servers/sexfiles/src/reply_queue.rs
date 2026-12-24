//! Answers Files owes and could not hand over at once, in the order they were made.
//! An answer belongs to the run that asked. Program rows are used again, and every run
//! numbers its requests from 1, so an answer kept past its run's end would be taken by
//! the row's next run as the answer to its own request: `forget` goes with the exit.
const PLACES: usize = 64;
/// Kept packed: the used places come first, oldest first. A caller of 0 is a free place.
pub struct Replies([(u32, u64); PLACES]);
impl Replies {
    pub const fn new() -> Self { Self([(0, 0); PLACES]) }
    /// Several may be owed to one caller at once (Shell's settings poll and a program
    /// load both answer as tagged replies), so a new one never replaces an older one:
    /// that lost the program load's answer and left a spawn waiting forever.
    /// False: no place left.
    pub fn push(&mut self, caller: u32, word: u64) -> bool {
        match self.0.iter_mut().find(|r| r.0 == 0) {
            Some(place) => { *place = (caller, word); true }
            None => false,
        }
    }
    pub fn is_empty(&self) -> bool { self.0[0].0 == 0 }
    /// How many are owed, and the callers of the two oldest (0 for none).
    pub fn owed(&self) -> (usize, u32, u32) { (self.0.iter().filter(|r| r.0 != 0).count(), self.0[0].0, self.0[1].0) }
    /// `caller`'s run ended: nothing it was owed may reach the row's next run.
    /// How many answers that dropped.
    pub fn forget(&mut self, caller: u32) -> usize {
        let mut gone = 0;
        for r in self.0.iter_mut().filter(|r| r.0 != 0 && r.0 == caller) { *r = (0, 0); gone += 1; }
        self.pack();
        gone
    }
    /// Offers each answer to `send`, which says whether it is done with. A caller's
    /// answers go in order: once one waits, its later ones wait too.
    pub fn poll(&mut self, mut send: impl FnMut(u32, u64) -> bool) {
        let mut waiting = [0u32; 8];
        let mut waits = 0;
        for r in self.0.iter_mut().filter(|r| r.0 != 0) {
            if waiting[..waits].contains(&r.0) { continue; }
            if send(r.0, r.1) { *r = (0, 0); }
            else if waits < waiting.len() { waiting[waits] = r.0; waits += 1; }
            else { break; }
        }
        self.pack();
    }
    fn pack(&mut self) {
        let mut kept = 0;
        for i in 0..PLACES {
            if self.0[i].0 != 0 { self.0.swap(kept, i); kept += 1; }
        }
    }
}
