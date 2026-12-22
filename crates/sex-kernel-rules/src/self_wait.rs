// SPDX-License-Identifier: GPL-3.0-only
//! Bounded own-task deadlines and an immutable BOOT task inventory.
//! No allocation, target lookup, task activation or authority creation.
use core::sync::atomic::{AtomicBool,AtomicPtr,AtomicU64,Ordering};
/// Fixed BOOT main-task slots, including dormant reserved incarnations.
/// GLOBAL_VAS addresses are retained exactly; this is not runtime task admission.
/// Timer polling visits at most this many slots, with no allocation or registry lock.
pub const BOOT_MAIN_CAPACITY:usize=128;
pub const MAX_TICKS:u64=64;
pub struct Deadline{at:AtomicU64}
impl Deadline{
 pub const fn new()->Self{Self{at:AtomicU64::new(0)}}
 pub fn arm(&self,now:u64,ticks:u64)->Option<u64>{
  if ticks==0||ticks>MAX_TICKS{return None;}
  let at=now.checked_add(ticks)?;
  self.at.compare_exchange(0,at,Ordering::AcqRel,Ordering::Acquire).ok().map(|_|at)
 }
 pub fn cancel(&self){self.at.store(0,Ordering::Release);}
 pub fn peek(&self)->Option<u64>{let d=self.at.load(Ordering::Acquire);(d!=0).then_some(d)}
 /// One claim only; competing IPC wake/cancellation can win instead. A timer
 /// wake may coalesce with another event and never means an inbox was consumed.
 pub fn take_due(&self,now:u64)->Option<u64>{
  let at=self.at.load(Ordering::Acquire);
  if at==0||now<at{return None;}
  self.at.compare_exchange(at,0,Ordering::AcqRel,Ordering::Acquire).ok().map(|_|at)
 }
}
pub struct BootInventory<T,const N:usize>{tasks:[AtomicPtr<T>;N],sealed:AtomicBool}
impl<T,const N:usize> BootInventory<T,N>{
 pub const fn new()->Self{Self{tasks:[const{AtomicPtr::new(core::ptr::null_mut())};N],sealed:AtomicBool::new(false)}}
 /// BOOT's single construction lane only, before seal and interrupt use.
 pub fn register(&self,index:usize,task:*mut T)->bool{
  if self.sealed.load(Ordering::Acquire)||index>=N||task.is_null()||self.tasks.iter().any(|s|s.load(Ordering::Acquire)==task){return false;}
  self.tasks[index].compare_exchange(core::ptr::null_mut(),task,Ordering::AcqRel,Ordering::Acquire).is_ok()
 }
 pub fn seal(&self)->bool{self.sealed.compare_exchange(false,true,Ordering::AcqRel,Ordering::Acquire).is_ok()}
 pub fn contains(&self,task:*mut T)->bool{!task.is_null()&&self.sealed.load(Ordering::Acquire)&&self.tasks.iter().any(|s|s.load(Ordering::Acquire)==task)}
 pub fn visit(&self,mut f:impl FnMut(*mut T)){
  if !self.sealed.load(Ordering::Acquire){return;}
  for slot in &self.tasks{let task=slot.load(Ordering::Acquire);if !task.is_null(){f(task);}}
 }
}

/// Maximum safe one-shot sleep (ms) on any core so no armed timed wait or local
/// deferred deadline fires more than 1 ms late.
pub fn tickless_sleep_ms(now: u64, earliest_wait: u64, local_deferred: u64, max_ms: u64) -> u64 {
 tickless_sleep_coalesced_ms(now, earliest_wait, local_deferred, max_ms, 0, 0)
}

/// Coalesced one-shot sleep (ms): honors `earliest_wait` and `local_deferred`, caps at `max_ms`,
/// and snaps deferred wakeups (`>= grid_ms`) onto `grid_ms` boundaries within `slack_ms`.
/// Never extends beyond `earliest_wait` when `slack_ms == 0`.
pub fn tickless_sleep_coalesced_ms(
 now: u64, earliest_wait: u64, local_deferred: u64, max_ms: u64, grid_ms: u64, slack_ms: u64,
) -> u64 {
 let cap = max_ms.max(1);
 let next = earliest_wait.min(local_deferred);
 if next <= now { return 1; }
 let raw = next.saturating_sub(now).clamp(1, cap);
 let hard_cap = earliest_wait.saturating_sub(now).clamp(1, cap);
 if grid_ms > 1 && slack_ms > 0 && raw >= grid_ms && raw < cap {
  let aligned = raw.div_ceil(grid_ms).saturating_mul(grid_ms);
  if aligned <= raw.saturating_add(slack_ms) && aligned <= hard_cap {
   return aligned;
  }
 }
 raw
}

#[cfg(test)]
mod tests {
 use super::*;

 #[test]
 fn tickless_sleep_caps_at_earliest_deadline_on_every_core() {
  assert_eq!(tickless_sleep_ms(1000, 1005, u64::MAX, 50), 5);
  assert_eq!(tickless_sleep_ms(1000, 1005, u64::MAX, 100), 5);
  // Local deferred deadline (worker/record poll) earlier than global wait wins.
  assert_eq!(tickless_sleep_ms(1000, 1020, 1003, 50), 3);
  assert_eq!(tickless_sleep_ms(1000, u64::MAX, 1007, 100), 7);
  // Due or overdue deadline wakes in 1 ms.
  assert_eq!(tickless_sleep_ms(1000, 990, u64::MAX, 100), 1);
  assert_eq!(tickless_sleep_ms(1000, u64::MAX, u64::MAX, 50), 50);
  assert_eq!(tickless_sleep_ms(1000, u64::MAX, u64::MAX, 100), 100);
  // Coalesced sleep snaps deferred deadline within slack and never delays exact waits.
  assert_eq!(tickless_sleep_coalesced_ms(1000, 1002, u64::MAX, 250, 16, 0), 2);
  assert_eq!(tickless_sleep_coalesced_ms(1000, u64::MAX, 1029, 1000, 16, 4), 32);
  assert_eq!(tickless_sleep_coalesced_ms(1000, u64::MAX, 1017, 1000, 16, 4), 17);
  assert_eq!(tickless_sleep_coalesced_ms(1000, u64::MAX, u64::MAX, 250, 16, 4), 250);
  assert_eq!(tickless_sleep_coalesced_ms(1000, u64::MAX, u64::MAX, 1000, 16, 4), 1000);
 }
}
