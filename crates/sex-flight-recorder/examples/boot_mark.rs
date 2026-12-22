// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Host probe: record one modelled boot to two marks, write and read FRX1,
//! replay it, and show that a single changed input is caught at the first mark.
//!
//! This is a model, not a live SexOS boot. It exercises the format, ring, and
//! replay cursor only; nothing here talks to the kernel or to hardware.

use std::env;
use std::fs;
use std::process::ExitCode;

use sex_flight_recorder::{Error, Kind, Replay, Ring, Trace, HEADER_BYTES, RECORD_BYTES};

const BOOT_ID: u64 = 0x5EED_B007_0000_0001;
const SEED: u64 = 0x5EED_5EED_5EED_5EED;
const READY_STEP: u64 = 20;
const FAULT_STEP: u64 = 33;
const MARK_READY: u64 = 0x5245_4144_5900_0001;
const MARK_FAULTED: u64 = 0x4641_554C_5400_0002;
const RECORDER_SOURCE: u16 = 12;

struct Chaos(u64);

impl Chaos {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn source_of(kind: Kind) -> u16 {
    match kind {
        Kind::Entropy => 13,
        Kind::DeviceCompletion => 2,
        Kind::IpcDelivery => 12,
        Kind::Mark | Kind::Fault => RECORDER_SOURCE,
        Kind::ClockRead | Kind::TimerTick | Kind::Irq | Kind::Reschedule => 0,
    }
}

trait Oracle {
    fn sample(&mut self, anchor: u64, kind: Kind) -> Result<u64, Error>;
    fn note(&mut self, anchor: u64, kind: Kind, a: u64, b: u64) -> Result<(), Error>;
}

struct Recorder {
    ring: Ring<256>,
    chaos: Chaos,
}

impl Oracle for Recorder {
    fn sample(&mut self, anchor: u64, kind: Kind) -> Result<u64, Error> {
        let mut value = self.chaos.next();
        if kind == Kind::DeviceCompletion {
            // Deliberate fault at step 33; every earlier completion succeeds.
            if anchor == FAULT_STEP {
                value |= 1;
            } else {
                value &= !1;
            }
        }
        self.ring.push(anchor, kind, source_of(kind), value, 0, 0);
        Ok(value)
    }

    fn note(&mut self, anchor: u64, kind: Kind, a: u64, b: u64) -> Result<(), Error> {
        self.ring.push(anchor, kind, source_of(kind), a, b, 0);
        Ok(())
    }
}

struct Replayer<'a, 'b> {
    replay: &'b mut Replay<'a>,
}

impl Oracle for Replayer<'_, '_> {
    fn sample(&mut self, anchor: u64, kind: Kind) -> Result<u64, Error> {
        self.replay.take(anchor, kind, source_of(kind)).map(|record| record.a)
    }

    fn note(&mut self, anchor: u64, kind: Kind, a: u64, b: u64) -> Result<(), Error> {
        if kind == Kind::Mark {
            self.replay.mark(anchor, source_of(kind), a, b)
        } else {
            let index = self.replay.position();
            let record = self.replay.take(anchor, kind, source_of(kind))?;
            if record.a != a || record.b != b {
                return Err(Error::NoteMismatch { index, kind, recorded: record.a, expected: a });
            }
            Ok(())
        }
    }
}

fn mix(state: u64, value: u64) -> u64 {
    state.rotate_left(7) ^ value.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn boot<O: Oracle>(oracle: &mut O) -> Result<u64, Error> {
    let mut state: u64 = 0x0123_4567_89AB_CDEF;
    let mut step: u64 = 0;
    loop {
        let tick = oracle.sample(step, Kind::TimerTick)?;
        state = mix(state, tick) ^ step;
        if step % 2 == 0 {
            let value = oracle.sample(step, Kind::ClockRead)?;
            state = state.rotate_left(11).wrapping_add(value);
        }
        if step % 5 == 0 {
            let value = oracle.sample(step, Kind::Entropy)?;
            state ^= value.rotate_left(17);
        }
        if step % 7 == 0 {
            let value = oracle.sample(step, Kind::Irq)?;
            state = state.rotate_left(3) ^ value;
        }
        let mut fault = false;
        if step % 11 == 0 {
            let value = oracle.sample(step, Kind::DeviceCompletion)?;
            state = state.rotate_left(9).wrapping_add(value);
            if value & 1 == 1 {
                fault = true;
                oracle.note(step, Kind::Fault, value, state)?;
            }
        }
        if step == READY_STEP {
            oracle.note(step, Kind::Mark, MARK_READY, state)?;
        }
        if fault {
            oracle.note(step, Kind::Mark, MARK_FAULTED, state)?;
            return Ok(state);
        }
        step += 1;
    }
}

fn encode<const CAP: usize>(ring: &Ring<CAP>, boot_id: u64) -> Vec<u8> {
    let mut out = vec![0u8; HEADER_BYTES + ring.len() * RECORD_BYTES];
    let written = ring.encode_into(boot_id, &mut out).unwrap();
    assert_eq!(written, out.len());
    out
}

fn replay(bytes: &[u8]) -> Result<(u64, usize), Error> {
    let trace = Trace::parse(bytes)?;
    let mut replay = Replay::new(trace)?;
    let state = {
        let mut replayer = Replayer { replay: &mut replay };
        boot(&mut replayer)?
    };
    let consumed = replay.position();
    replay.finish()?;
    Ok((state, consumed))
}

fn main() -> ExitCode {
    let path = env::args().nth(1).map(Into::into).unwrap_or_else(|| {
        env::temp_dir().join(format!("sex-flight-recorder-boot-mark-{}.frx", std::process::id()))
    });

    let mut recorder = Recorder { ring: Ring::new(), chaos: Chaos(SEED) };
    let state = boot(&mut recorder).expect("recording oracle cannot fail");
    let bytes = encode(&recorder.ring, BOOT_ID);
    if let Err(error) = fs::write(&path, &bytes) {
        eprintln!("[flight_recorder.boot_mark] write failed: {error}");
        return ExitCode::FAILURE;
    }
    let reread = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("[flight_recorder.boot_mark] read failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    let trace = match Trace::parse(&reread) {
        Ok(trace) => trace,
        Err(error) => {
            eprintln!("[flight_recorder.boot_mark] parse failed: {error:?}");
            return ExitCode::FAILURE;
        }
    };
    let marks = (0..trace.len())
        .filter(|&index| trace.record(index).map(|r| r.kind == Kind::Mark).unwrap_or(false))
        .count();
    let (replayed, consumed) = match replay(&reread) {
        Ok(result) => result,
        Err(error) => {
            eprintln!("[flight_recorder.boot_mark] replay failed: {error:?}");
            return ExitCode::FAILURE;
        }
    };
    if replayed != state || consumed != trace.len() {
        eprintln!("[flight_recorder.boot_mark] replay_state={replayed:#x} state={state:#x}");
        return ExitCode::FAILURE;
    }
    println!(
        "[flight_recorder.boot_mark] trace={} records={} bytes={} boot_id={:#x} marks={} state={:#018x} replay=ok",
        path.display(),
        trace.len(),
        reread.len(),
        BOOT_ID,
        marks,
        state
    );

    // Falsifier: flip one recorded entropy value, fix the checksums by
    // rebuilding through the ring, and replay. The first mark must disagree.
    let entropy = (0..trace.len())
        .find(|&index| trace.record(index).map(|r| r.kind == Kind::Entropy).unwrap_or(false));
    let Some(entropy) = entropy else {
        eprintln!("[flight_recorder.boot_mark] no entropy record to flip");
        return ExitCode::FAILURE;
    };
    let mut edited_ring = Ring::<256>::new();
    for index in 0..trace.len() {
        let record = trace.record(index).unwrap();
        let a = if index == entropy { record.a ^ 1 } else { record.a };
        edited_ring.push(record.anchor, record.kind, record.source, a, record.b, record.c);
    }
    let edited = encode(&edited_ring, BOOT_ID);
    match replay(&edited) {
        Err(Error::MarkDigest { index, id, recorded, computed }) => {
            println!(
                "[flight_recorder.boot_mark] falsifier=changed_entropy caught=1 first_diverge=mark index={} id={:#x} recorded={:#018x} computed={:#018x}",
                index, id, recorded, computed
            );
        }
        other => {
            eprintln!("[flight_recorder.boot_mark] falsifier NOT caught: {other:?}");
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}
