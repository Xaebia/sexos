//! SexNet's interrupt-armed sleep bookkeeping (servers/sexnet/src/irq_wait.rs).
#[path="../servers/sexnet/src/irq_wait.rs"]mod irq_wait;
use irq_wait::{NetIrq,QuietStats,Verdict,QUIET_TICKS,SILENT_LIMIT};
#[test]fn unarmed_service_never_acknowledges_or_gives_up(){
 let mut n=NetIrq::default();assert!(n.may_arm());assert!(!n.took(1));n.slept(0);
 for _ in 0..100{assert_eq!(n.received(),Verdict::Keep);}assert!(!n.gave_up);
}
#[test]fn taken_bits_acknowledge_and_a_working_interrupt_is_never_declared_silent(){
 let mut n=NetIrq::default();n.armed();assert!(!n.may_arm());assert!(n.took(1));assert!(!n.took(0));assert_eq!(n.wakes,1);
 for _ in 0..100{n.slept(0);assert_eq!(n.received(),Verdict::Keep);}assert!(n.armed&&!n.gave_up);
}
#[test]fn frames_after_timed_out_sleeps_with_no_interrupt_ever_fall_back_to_polling(){
 let mut n=NetIrq::default();n.armed();
 for i in 1..SILENT_LIMIT{n.slept(0);assert_eq!(n.received(),Verdict::Keep);assert_eq!(n.missed,i);
  // A second frame in the same turn is not another miss.
  assert_eq!(n.received(),Verdict::Keep);assert_eq!(n.missed,i);}
 n.slept(0);assert_eq!(n.received(),Verdict::Silent);assert!(!n.armed&&n.gave_up&&!n.may_arm());
 n.reset();assert!(n.gave_up&&!n.armed);
}
#[test]fn a_sleep_ended_by_the_interrupt_is_not_a_miss(){
 let mut n=NetIrq::default();n.armed();n.slept(1);assert_eq!(n.received(),Verdict::Keep);assert_eq!(n.missed,0);
}
#[test]fn quiet_stats_partition_the_four_observed_wake_classes(){
 let mut s=QuietStats::default();assert_eq!(s.classified(),0);assert_eq!(s.sleeps,0);
 let q=QUIET_TICKS;
 s.observe(1,3,q);assert_eq!((s.irq_before_deadline,s.irq_after_deadline,s.timer_deadline,s.early_other),(1,0,0,0));
 s.observe(2,q,q);
 s.observe(0,q,q);
 s.observe(0,2,q);
 s.observe(0,1,q);
 assert_eq!(s.sleeps,5);assert_eq!(s.classified(),5);
 assert_eq!((s.irq_before_deadline,s.irq_after_deadline,s.timer_deadline,s.early_other),(1,1,1,2));
 assert_eq!((s.ticks_sum,s.ticks_min,s.ticks_max),(26,1,10));
 assert_eq!((s.bits_or,s.last_bits),(3,0));
}
#[test]fn quiet_stats_deadline_boundary_and_early_irq_are_distinct(){
 let mut s=QuietStats::default();
 let q=QUIET_TICKS;
 s.observe(0,q,q);              // no bit at the deadline: timer
 s.observe(4,q-1,q);            // bit one tick early: IRQ before deadline
 s.observe(4,q,q);              // bit at the deadline: deadline already elapsed
 assert_eq!((s.irq_before_deadline,s.irq_after_deadline,s.timer_deadline,s.early_other),(1,1,1,0));
 assert_eq!(s.bits_or,4);assert_eq!(s.last_bits,4);assert_eq!(s.classified(),3);
}
