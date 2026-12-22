// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Host-only model of one boot: record the values it consumes, write FRX1,
//! read it back, replay it, and fail positively when the journal is wrong.
//!
//! The model is a stand-in for a real boot, not evidence about one. Its
//! purpose is to pin the properties the format and replay cursor must have.

use sex_flight_recorder::{
    fnv64, Error, Kind, Record, Replay, Ring, Trace, FLAG_PREFIX_LOST, HEADER_BYTES, PAGE_RECORDS,
    RECORD_BYTES,
};

const BOOT_ID: u64 = 0x5EED_B007_0000_0001;
const CHAOS_SEED: u64 = 0x5EED_5EED_5EED_5EED;
const READY_STEP: u64 = 20;
const FAULT_STEP: u64 = 33;
const MARK_READY: u64 = 0x5245_4144_5900_0001; // "READY\0\1"
const MARK_FAULTED: u64 = 0x4641_554C_5400_0002; // "FAULT\0\2"
const RECORDER_SOURCE: u16 = 12;

struct Chaos(u64);

impl Chaos {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// SplitMix64: a convenient, reproducible stand-in for an outside value.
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
            // Deliberate, recorded device fault at one chosen step; all other
            // completions report success and let the boot continue.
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

/// The modelled boot: a deterministic state machine that only reads outside
/// values through `oracle`, so the same consumed sequence is the same state.
fn boot<O: Oracle>(oracle: &mut O) -> Result<u64, Error> {
    let mut state = 0x0123_4567_89AB_CDEFu64;
    let mut step = 0u64;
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

struct Recorded {
    ring: Ring<256>,
    state: u64,
}

fn record() -> Recorded {
    let mut recorder = Recorder { ring: Ring::new(), chaos: Chaos::new(CHAOS_SEED) };
    let state = boot(&mut recorder).expect("the recording oracle cannot fail");
    Recorded { ring: recorder.ring, state }
}

fn encode<const CAP: usize>(ring: &Ring<CAP>, boot_id: u64) -> Vec<u8> {
    let mut out = vec![0u8; HEADER_BYTES + ring.len() * RECORD_BYTES];
    let written = ring.encode_into(boot_id, &mut out).unwrap();
    assert_eq!(written, out.len());
    out
}

fn parse(bytes: &[u8]) -> Trace<'_> {
    Trace::parse(bytes).expect("valid FRX1 bytes")
}

/// Rebuild a trace from its records, letting `edit` replace the record at a
/// chosen index. The rebuilt trace is renumbered from zero and re-checksummed,
/// so it is a *valid* trace with a deliberately different journal.
fn rewrite(
    trace: &Trace<'_>,
    mut edit: impl FnMut(usize, &mut Record),
) -> Vec<u8> {
    let mut ring = Ring::<256>::new();
    for index in 0..trace.len() {
        let mut record = trace.record(index).unwrap();
        edit(index, &mut record);
        let ordinal = ring.push(record.anchor, record.kind, record.source, record.a, record.b, record.c);
        assert_eq!(ordinal, record.ordinal, "rebuild keeps ordinals contiguous from zero");
    }
    encode(&ring, trace.boot_id())
}

fn replay_to_end(trace: Trace<'_>) -> Result<(u64, usize), Error> {
    let mut replay = Replay::new(trace)?;
    let state = {
        let mut replayer = Replayer { replay: &mut replay };
        boot(&mut replayer)?
    };
    let consumed = replay.position();
    replay.finish()?;
    Ok((state, consumed))
}

#[test]
fn record_encode_parse_replay_one_boot_to_two_marks() {
    let recorded = record();
    let bytes = encode(&recorded.ring, BOOT_ID);
    let trace = parse(&bytes);

    assert_eq!(trace.boot_id(), BOOT_ID);
    assert_eq!(trace.header().first_ordinal, 0);
    assert!(!trace.header().prefix_lost());
    assert_eq!(trace.len(), recorded.ring.len());
    assert_eq!(trace.len(), 70, "the modelled boot consumes 70 values");

    let marks: Vec<(u64, u64)> = (0..trace.len())
        .map(|index| trace.record(index).unwrap())
        .filter(|record| record.kind == Kind::Mark)
        .map(|record| (record.a, record.b))
        .collect();
    assert_eq!(marks.len(), 2);
    assert_eq!(marks[0].0, MARK_READY);
    assert_eq!(marks[1].0, MARK_FAULTED);
    assert_eq!(marks[1].1, recorded.state);

    let (replayed, consumed) = replay_to_end(trace).expect("replay follows the recording");
    assert_eq!(replayed, recorded.state);
    assert_eq!(consumed, trace.len());

    // Replaying the same bytes again gives the same state, and recording the
    // same values again gives the same bytes.
    let (again, _) = replay_to_end(trace).unwrap();
    assert_eq!(again, replayed);
    assert_eq!(encode(&record().ring, BOOT_ID), bytes);
}

#[test]
fn corrupt_bytes_and_bad_lengths_are_rejected_before_replay() {
    let recorded = record();
    let bytes = encode(&recorded.ring, BOOT_ID);

    let mut bad_record = bytes.clone();
    bad_record[HEADER_BYTES + 24] ^= 0x01; // record 0, field a
    assert!(matches!(Trace::parse(&bad_record), Err(Error::RecordChecksum { index: 0 })));

    let mut bad_later = bytes.clone();
    bad_later[HEADER_BYTES + 3 * RECORD_BYTES + 30] ^= 0x80;
    assert!(matches!(Trace::parse(&bad_later), Err(Error::RecordChecksum { index: 3 })));

    let mut bad_magic = bytes.clone();
    bad_magic[0] ^= 1;
    assert!(matches!(Trace::parse(&bad_magic), Err(Error::BadMagic)));

    let mut bad_version = bytes.clone();
    bad_version[8] = 2;
    assert!(matches!(Trace::parse(&bad_version), Err(Error::BadVersion(2))));

    let mut bad_header = bytes.clone();
    bad_header[56] ^= 1; // the header checksum itself
    assert!(matches!(Trace::parse(&bad_header), Err(Error::HeaderChecksum)));

    let mut bad_body = bytes.clone();
    bad_body[48] ^= 1; // body checksum, with the header checksum fixed up
    let sum = fnv64(&bad_body[..56]);
    bad_body[56..64].copy_from_slice(&sum.to_le_bytes());
    assert!(matches!(Trace::parse(&bad_body), Err(Error::BodyChecksum)));

    assert!(matches!(Trace::parse(&bytes[..bytes.len() - 1]), Err(Error::LengthMismatch { .. })));
    assert!(matches!(Trace::parse(&bytes[..HEADER_BYTES - 1]), Err(Error::Truncated { .. })));

    let mut too_small = [0u8; 16];
    assert!(matches!(
        recorded.ring.encode_into(BOOT_ID, &mut too_small),
        Err(Error::BufferTooSmall { .. })
    ));
}

#[test]
fn a_changed_value_diverges_at_the_first_mark() {
    let recorded = record();
    let bytes = encode(&recorded.ring, BOOT_ID);
    let trace = parse(&bytes);
    let entropy = (0..trace.len())
        .find(|&index| trace.record(index).unwrap().kind == Kind::Entropy)
        .expect("the modelled boot consumes entropy");
    let first_mark = (0..trace.len())
        .find(|&index| trace.record(index).unwrap().kind == Kind::Mark)
        .expect("the modelled boot marks");

    let edited = rewrite(&trace, |index, record| {
        if index == entropy {
            record.a ^= 1;
        }
    });
    let edited_trace = parse(&edited);
    let mut replay = Replay::new(edited_trace).unwrap();
    let err = {
        let mut replayer = Replayer { replay: &mut replay };
        boot(&mut replayer).unwrap_err()
    };
    match err {
        Error::MarkDigest { index, id, recorded: _, computed: _ } => {
            assert_eq!(index, first_mark);
            assert_eq!(id, MARK_READY);
        }
        other => panic!("expected the first mark digest to differ, got {other:?}"),
    }
}

#[test]
fn dropping_a_record_stops_replay_at_that_record() {
    let recorded = record();
    let bytes = encode(&recorded.ring, BOOT_ID);
    let trace = parse(&bytes);
    let dropped = (0..trace.len())
        .find(|&index| trace.record(index).unwrap().kind == Kind::ClockRead)
        .unwrap();

    let mut ring = Ring::<256>::new();
    for index in 0..trace.len() {
        if index == dropped {
            continue;
        }
        let record = trace.record(index).unwrap();
        ring.push(record.anchor, record.kind, record.source, record.a, record.b, record.c);
    }
    let missing_bytes = encode(&ring, BOOT_ID);
    let missing = parse(&missing_bytes);
    let mut replay = Replay::new(missing).unwrap();
    let err = {
        let mut replayer = Replayer { replay: &mut replay };
        boot(&mut replayer).unwrap_err()
    };
    match err {
        Error::KindMismatch { index, recorded: got, requested } => {
            assert_eq!(index, dropped);
            assert_eq!(got, Kind::Entropy);
            assert_eq!(requested, Kind::ClockRead);
        }
        other => panic!("expected the missing record to change the next kind, got {other:?}"),
    }
}

#[test]
fn dropping_an_anchor_moves_the_first_divergence_to_the_anchor_check() {
    let recorded = record();
    let bytes = encode(&recorded.ring, BOOT_ID);
    let trace = parse(&bytes);
    let dropped = (0..trace.len())
        .find(|&index| trace.record(index).unwrap().anchor == 1)
        .unwrap();

    let mut ring = Ring::<256>::new();
    for index in 0..trace.len() {
        if index == dropped {
            continue;
        }
        let record = trace.record(index).unwrap();
        ring.push(record.anchor, record.kind, record.source, record.a, record.b, record.c);
    }
    let missing_bytes = encode(&ring, BOOT_ID);
    let missing = parse(&missing_bytes);
    let mut replay = Replay::new(missing).unwrap();
    let err = {
        let mut replayer = Replayer { replay: &mut replay };
        boot(&mut replayer).unwrap_err()
    };
    match err {
        Error::Anchor { index, recorded: got, requested } => {
            assert_eq!(index, dropped);
            assert_eq!(requested, 1);
            assert_eq!(got, 2);
        }
        other => panic!("expected an anchor mismatch, got {other:?}"),
    }
}

#[test]
fn a_truncated_valid_trace_is_missing_the_next_value() {
    let recorded = record();
    let bytes = encode(&recorded.ring, BOOT_ID);
    let trace = parse(&bytes);
    let count = trace.len();
    let mut ring = Ring::<256>::new();
    for index in 0..count - 1 {
        let record = trace.record(index).unwrap();
        ring.push(record.anchor, record.kind, record.source, record.a, record.b, record.c);
    }
    let short_bytes = encode(&ring, BOOT_ID);
    let short = parse(&short_bytes);
    let mut replay = Replay::new(short).unwrap();
    let err = {
        let mut replayer = Replayer { replay: &mut replay };
        boot(&mut replayer).unwrap_err()
    };
    match err {
        Error::Missing { index, anchor, kind } => {
            assert_eq!(index, count - 1);
            assert_eq!(anchor, FAULT_STEP);
            assert_eq!(kind, Kind::Mark);
        }
        other => panic!("expected a missing record, got {other:?}"),
    }
}

#[test]
fn an_extra_record_is_unconsumed_at_the_end() {
    let recorded = record();
    let bytes = encode(&recorded.ring, BOOT_ID);
    let trace = parse(&bytes);
    let count = trace.len();
    let mut ring = Ring::<256>::new();
    for index in 0..count {
        let record = trace.record(index).unwrap();
        ring.push(record.anchor, record.kind, record.source, record.a, record.b, record.c);
    }
    ring.push(FAULT_STEP + 1, Kind::TimerTick, 0, 0xAAAA, 0, 0);
    let longer_bytes = encode(&ring, BOOT_ID);
    let longer = parse(&longer_bytes);
    let mut replay = Replay::new(longer).unwrap();
    let state = {
        let mut replayer = Replayer { replay: &mut replay };
        boot(&mut replayer).unwrap()
    };
    assert_eq!(state, recorded.state);
    assert_eq!(replay.remaining(), 1);
    match replay.finish().unwrap_err() {
        Error::Unconsumed { index, anchor, kind } => {
            assert_eq!(index, count);
            assert_eq!(anchor, FAULT_STEP + 1);
            assert_eq!(kind, Kind::TimerTick);
        }
        other => panic!("expected one unconsumed record, got {other:?}"),
    }
}

#[test]
fn a_changed_source_is_a_divergence_at_record_zero() {
    let recorded = record();
    let bytes = encode(&recorded.ring, BOOT_ID);
    let trace = parse(&bytes);
    let edited = rewrite(&trace, |index, record| {
        if index == 0 {
            record.source = record.source.wrapping_add(1);
        }
    });
    let edited = parse(&edited);
    let mut replay = Replay::new(edited).unwrap();
    let err = replay.take(0, Kind::TimerTick, 0).unwrap_err();
    assert_eq!(err, Error::SourceMismatch { index: 0, recorded: 1, requested: 0 });
}

#[test]
fn a_changed_anchor_is_a_divergence_at_record_zero() {
    let recorded = record();
    let bytes = encode(&recorded.ring, BOOT_ID);
    let trace = parse(&bytes);
    let edited = rewrite(&trace, |index, record| {
        if index == 0 {
            record.anchor = 7;
        }
    });
    let edited = parse(&edited);
    let mut replay = Replay::new(edited).unwrap();
    let err = replay.take(0, Kind::TimerTick, 0).unwrap_err();
    assert_eq!(err, Error::Anchor { index: 0, recorded: 7, requested: 0 });
}

#[test]
fn the_ring_wraps_by_overwriting_and_replay_refuses_a_lost_prefix() {
    let mut ring = Ring::<8>::new();
    for step in 0..20u64 {
        ring.push(step, Kind::TimerTick, 0, step, 0, 0);
    }
    assert_eq!(ring.len(), 8);
    assert_eq!(ring.first_ordinal(), 12);
    assert_eq!(ring.omitted_prefix(), 12);
    assert_eq!(ring.next_ordinal(), 20);
    let ordinals: Vec<u64> = (0..ring.len()).map(|index| ring.get(index).unwrap().ordinal).collect();
    assert_eq!(ordinals, (12..20).collect::<Vec<_>>());

    let bytes = encode(&ring, BOOT_ID);
    let trace = parse(&bytes);
    assert!(trace.header().prefix_lost());
    assert_eq!(trace.header().flags & FLAG_PREFIX_LOST, FLAG_PREFIX_LOST);
    assert_eq!(trace.header().first_ordinal, 12);
    assert_eq!(trace.len(), 8);
    assert!(matches!(
        Replay::new(trace),
        Err(Error::PrefixLost { first_ordinal: 12 })
    ));
}

#[test]
fn empty_trace_and_page_sizing_hold() {
    let ring = Ring::<4>::new();
    let bytes = encode(&ring, BOOT_ID);
    assert_eq!(bytes.len(), HEADER_BYTES);
    let trace = parse(&bytes);
    assert_eq!(trace.len(), 0);
    assert_eq!(trace.header().first_ordinal, 0);
    let replay = Replay::new(trace).unwrap();
    assert_eq!(replay.remaining(), 0);
    replay.finish().unwrap();

    assert_eq!(HEADER_BYTES + PAGE_RECORDS * RECORD_BYTES, 4096);
    assert_eq!(PAGE_RECORDS, 72);
    // FNV-1a-64 test vector shared with sex_pdx::crash_log::fnv64.
    assert_eq!(fnv64(b"foobar"), 0x8594_4171_f739_67e8);
}

#[test]
fn header_flag_must_agree_with_the_first_ordinal_and_reserved_bytes_are_zero() {
    let recorded = record();
    let bytes = encode(&recorded.ring, BOOT_ID);

    let mut bad_flag = bytes.clone();
    bad_flag[14] = 1; // PREFIX_LOST while first_ordinal stays 0
    let sum = fnv64(&bad_flag[..56]);
    bad_flag[56..64].copy_from_slice(&sum.to_le_bytes());
    assert!(matches!(Trace::parse(&bad_flag), Err(Error::FlagInconsistent)));

    let mut reserved = bytes.clone();
    reserved[40] = 1; // header reserved field
    let sum = fnv64(&reserved[..56]);
    reserved[56..64].copy_from_slice(&sum.to_le_bytes());
    assert!(matches!(Trace::parse(&reserved), Err(Error::HeaderReserved)));

    let mut unknown_flag = bytes.clone();
    unknown_flag[14] = 2;
    let sum = fnv64(&unknown_flag[..56]);
    unknown_flag[56..64].copy_from_slice(&sum.to_le_bytes());
    assert!(matches!(Trace::parse(&unknown_flag), Err(Error::UnknownFlags(2))));
}
