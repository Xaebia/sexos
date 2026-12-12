// SexOS: the CPU timer on std's Hermit target (SexOS's x86_64-sex-std.json).
//
// SexOS has no wait4 or rusage: a finished program's user and system time and its peak
// memory are not reported to the program that started it. The run is waited for with
// std's `Child::wait`; user and system time read 0 and the memory column stays empty,
// so the wall-clock time (measured around the run by WallClockTimer) is the number.
use std::process::{Child, ExitStatus};

use anyhow::Result;

use crate::quantity::{second, Information, Time};

pub struct CPUTimer {}

impl CPUTimer {
    pub fn start() -> Self {
        Self {}
    }

    pub fn stop(&self, mut child: Child) -> Result<(Time, Time, Option<Information>, ExitStatus)> {
        drop(child.stdin.take());
        let status = child.wait()?;
        Ok((Time::new::<second>(0.0), Time::new::<second>(0.0), None, status))
    }
}
