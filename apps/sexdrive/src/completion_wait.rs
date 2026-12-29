// SPDX-License-Identifier: GPL-3.0-only
//! Bounded observation of one already submitted NVMe command. This helper
//! neither submits, consumes a CQE, reclaims DMA nor receives another request.
pub const POLL_QUANTUM:u32=64;
/// Bounded adaptive CQ spin window before falling back to `sys_wait_self_ticks(1)`.
/// At ~3 GHz nominal TSC, 750_000 cycles is ~250 us (covering 128 KiB-1 MiB Gen3 x4
/// completions in Ring 3 without burning CPU on stalled or long-running commands).
pub const ADAPTIVE_SPIN_CYCLES:u64=750_000;
/// Iteration backstop for `adaptive_spin` when TSC stalls, is unavailable, or `PAUSE` is fast.
pub const ADAPTIVE_SPIN_ITERS:u32=16_384;
/// As long as Linux gives a command (30 s): a flush on a busy or slow disk can take seconds.
pub const MAX_TICKS:u64=30_000;
/// A backstop for a clock that never advances; the deadline above is what ends a wait.
/// (32,768 turns of a yield returned in ~70 ms on an idle core: a host flush that took
/// longer than that quarantined the disk and every later read failed.)
pub const MAX_TURNS:u32=1<<22;
pub const MAX_POLLS:u32=POLL_QUANTUM*MAX_TURNS;
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Failure{Deadline,ClockRollback,ClockOverflow,TurnLimit,WaitDenied(u64)}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct Completion{pub dw2:u32,pub dw3:u32}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct Report{pub result:Result<Completion,Failure>,pub polls:u32,pub turns:u32,pub elapsed:u64,pub last_dw3:u32}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct SpinOutcome{pub matched:bool,pub polls:u32,pub cycles:u64}
/// Bounded Ring-3 spin checking `ready()` until completion or either the TSC
/// or iteration ceiling is reached. Never spins forever even if TSC stalls.
#[inline]
pub fn adaptive_spin(max_cycles:u64,max_iters:u32,mut ready:impl FnMut()->bool,mut tsc:impl FnMut()->u64)->SpinOutcome{
    let start=tsc();
    let mut polls=0u32;
    while polls<max_iters{
        if ready(){
            return SpinOutcome{matched:true,polls:polls+1,cycles:tsc().wrapping_sub(start)};
        }
        polls+=1;
        let elapsed=tsc().wrapping_sub(start);
        if elapsed>=max_cycles{
            return SpinOutcome{matched:false,polls,cycles:elapsed};
        }
        core::hint::spin_loop();
    }
    SpinOutcome{matched:false,polls,cycles:tsc().wrapping_sub(start)}
}
/// The caller retains its submitted DMA guard throughout every pause. A pause
/// is only scheduling cooperation; only exact CID+phase proves completion.
pub fn wait(cid:u16,phase:u32,read:impl FnMut()->(u32,u32),ticks:impl FnMut()->u64,pause:impl FnMut()->Result<(),u64>)->Report{
    wait_for(MAX_TICKS,|seen|seen==cid,phase,read,ticks,pause)
}
/// As `wait`, for a slot whose CQE may answer any of several commands in flight:
/// the device finishes them in any order. `limit`: ticks until the wait gives up.
pub fn wait_for(limit:u64,accept:impl Fn(u16)->bool,phase:u32,mut read:impl FnMut()->(u32,u32),mut ticks:impl FnMut()->u64,mut pause:impl FnMut()->Result<(),u64>)->Report{
    let start=ticks();let mut last=start;
    let mut report=Report{result:Err(Failure::TurnLimit),polls:0,turns:0,elapsed:0,last_dw3:0};
    let Some(deadline)=start.checked_add(limit)else{report.result=Err(Failure::ClockOverflow);return report};
    while report.turns<MAX_TURNS{
        if report.turns!=0{
            let now=ticks();
            if now<last{report.result=Err(Failure::ClockRollback);return report}
            report.elapsed=now-start;last=now;
            if now>=deadline{report.result=Err(Failure::Deadline);return report}
        }
        for _ in 0..POLL_QUANTUM{
            let(dw2,dw3)=read();report.polls+=1;report.last_dw3=dw3;
            if accept((dw3&0xffff)as u16)&&(dw3>>16)&1==phase{
                report.result=Ok(Completion{dw2,dw3});return report;
            }
        }
        report.turns+=1;
        let now=ticks();
        if now<last{report.result=Err(Failure::ClockRollback);return report}
        report.elapsed=now-start;last=now;
        if now>=deadline{report.result=Err(Failure::Deadline);return report}
        if report.turns==MAX_TURNS{return report}
        if let Err(error)=pause(){report.result=Err(Failure::WaitDenied(error));return report}
    }
    report
}
