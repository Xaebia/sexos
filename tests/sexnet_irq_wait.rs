//! SexNet's interrupt-armed sleep bookkeeping (servers/sexnet/src/irq_wait.rs).
#[path="../servers/sexnet/src/irq_wait.rs"]mod irq_wait;
use irq_wait::{NetIrq,Verdict,SILENT_LIMIT};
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

#[test]
fn one_read_accounts_for_each_devices_wait_and_interrupt_bits() {
    let mut wired = NetIrq::default();
    let mut wifi = NetIrq::default();
    wired.armed_bits(1);
    wifi.armed_bits(2);
    wired.mark_wait_returned();
    wifi.mark_wait_returned();

    assert!(!wired.took(2));
    assert!(wifi.took(2));
    assert_eq!(wired.received(), Verdict::Keep);
    assert_eq!(wifi.received(), Verdict::Keep);
    assert_eq!((wired.missed, wifi.missed, wifi.wakes), (1, 0, 1));

    assert!(!wired.took(0));
    assert_eq!(wired.received(), Verdict::Keep);
    assert_eq!(wired.missed, 1);
}
