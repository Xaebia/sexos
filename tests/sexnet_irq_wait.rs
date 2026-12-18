//! SexNet's interrupt-armed sleep bookkeeping (servers/sexnet/src/irq_wait.rs).
#[path="../servers/sexnet/src/irq_wait.rs"]mod irq_wait;
use irq_wait::{NetIrq,Verdict,SILENT_LIMIT};
#[test]fn unarmed_service_never_acknowledges_or_gives_up(){
 let mut n=NetIrq::default();assert!(n.may_arm());assert!(!n.took(1));n.slept(0);
 for _ in 0..100{assert_eq!(n.received(),Verdict::Keep);}assert!(!n.gave_up);
}
#[test]fn taken_bits_acknowledge_and_a_working_interrupt_is_never_declared_silent(){
 let mut n=NetIrq::default();n.armed_bits(u64::MAX);assert!(!n.may_arm());assert!(n.took(1));assert!(!n.took(0));assert_eq!(n.wakes,1);
 for _ in 0..100{n.slept(0);assert_eq!(n.received(),Verdict::Keep);}assert!(n.armed&&!n.gave_up);
}
#[test]fn frames_after_timed_out_sleeps_with_no_interrupt_ever_fall_back_to_polling(){
 let mut n=NetIrq::default();n.armed_bits(u64::MAX);
 for i in 1..SILENT_LIMIT{n.slept(0);assert_eq!(n.received(),Verdict::Keep);assert_eq!(n.missed,i);
  // A second frame in the same turn is not another miss.
  assert_eq!(n.received(),Verdict::Keep);assert_eq!(n.missed,i);}
 n.slept(0);assert_eq!(n.received(),Verdict::Silent);assert!(!n.armed&&n.gave_up&&!n.may_arm());
 n.reset();assert!(n.gave_up&&!n.armed);
}
#[test]fn a_sleep_ended_by_the_interrupt_is_not_a_miss(){
 let mut n=NetIrq::default();n.armed_bits(u64::MAX);n.slept(1);assert_eq!(n.received(),Verdict::Keep);assert_eq!(n.missed,0);
}
#[test]fn a_device_armed_with_its_own_bits_ignores_the_other_devices_bits(){
 // Wired NIC and Wi-Fi share one pending word (#1324): each takes only its lease's bits.
 let mut wifi=NetIrq::default();wifi.armed_bits(0b1100);
 assert!(!wifi.took(0b0011));assert_eq!(wifi.wakes,0);
 assert!(wifi.took(0b0100));assert_eq!(wifi.wakes,1);
 // A sleep that ended on the other device's interrupt still timed out for this one.
 for _ in 1..SILENT_LIMIT{wifi.slept(0b0001);assert_eq!(wifi.received(),Verdict::Keep);}
 wifi.slept(0b1000);assert_eq!(wifi.received(),Verdict::Keep);assert!(wifi.armed);
 assert_eq!((irq_wait::QUIET_TICKS, irq_wait::WIFI_IDLE_TICKS), (10, 64));
}
