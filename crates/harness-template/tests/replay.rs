// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! How a driver crate uses hardware replay, end to end: record a session (here
//! against the model; on a real machine the service's `Recorder` sends the same
//! lines over Tether), file it, and play it back to the driver. Copy this file
//! next to your own driver's tests.
mod model;

use std::cell::RefCell;

use edu::*;
use harness::mock::{Lines, MockClock, ModelRegs};
use harness::replay::{traces_in, traces_root, Mode, Player, Trace};
use harness::trace::{Recorder, Tap};
use harness::NoIrq;
use model::EduModel;

/// The session: start, a factorial, as the service runs it.
fn session<R: harness::Regs, C: harness::Clock>(regs: R, clock: &mut C) -> (Result<u32, harness::Error>, Lines) {
    let mut out = Lines::new();
    let r = Edu::start(regs, clock, &mut out).and_then(|mut e| e.factorial(5, clock, Wait::<NoIrq>::Poll, &mut out));
    (r, out)
}

fn recorded() -> Trace {
    let cell = RefCell::new(Trace::default());
    let tap = Tap::new(&cell);
    tap.meta("dev", "1234:11e8");
    let regs = Recorder::new(ModelRegs::new(EduModel::new()), tap);
    let (r, _) = session(regs, &mut MockClock::new());
    assert_eq!(r, Ok(120));
    cell.into_inner()
}

#[test]
fn the_same_driver_replays_exactly() {
    let trace = recorded();
    let p = Player::new(&trace, Mode::Strict);
    let (r, out) = session(p.regs(), &mut p.clock());
    assert_eq!(r, Ok(120));
    assert!(out.find("edu.ready").is_some());
    let rep = p.report();
    assert!(rep.exact(), "{rep}");
}

#[test]
fn a_changed_driver_is_held_to_what_the_device_said() {
    let trace = recorded();
    // A change that also reads the status register first: strict replay names
    // the spot, loose replay still runs and lists the register the recording
    // cannot vouch for.
    let p = Player::new(&trace, Mode::Strict);
    let mut regs = p.regs();
    harness::Regs::read32(&mut regs, STATUS);
    let (r, _) = session(regs, &mut p.clock());
    assert_eq!(r, Ok(120), "answers still come from the recording after a divergence");
    let rep = p.report();
    assert!(rep.first_divergence.as_deref().is_some_and(|d| d.contains("read reg 0x20")), "{rep}");
}

/// Every edu trace filed from a real machine (QEMU counts as one here:
/// `-device edu` with the template in Saddle) plays back faithfully.
#[test]
fn filed_traces_play_back() {
    for path in traces_in(traces_root(env!("CARGO_MANIFEST_DIR")).join("qemu"), "edu-") {
        let trace = Trace::load(&path).unwrap();
        let p = Player::new(&trace, Mode::Loose);
        let (r, _) = session(p.regs(), &mut p.clock());
        let rep = p.report();
        println!("{}", rep.line(&path.display().to_string()));
        assert!(r.is_ok() && rep.faithful(), "{}: {r:?}\n{rep}", path.display());
    }
}
