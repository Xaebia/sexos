// SPDX-License-Identifier: GPL-3.0-only
//! Hardware replay of the NVMe bring-up (apps/sexdrive): every
//! `hw-reports/traces/<machine>/nvme-*.trace` (recorded by sexdrive at boot, see
//! apps/sexdrive/src/hw_trace.rs) is played back to the driver's pure parts,
//! built from the real sources:
//! - CAP goes to `identify::capabilities`;
//! - the CSTS answers between the `disable` / `enable` / `enabled` marks go to
//!   `controller_ready::wait`, which must stop on the same read the machine's
//!   driver stopped on (or run out, when the recording ended there);
//! - the Identify Controller / Namespace bytes go to `identify` and `apst`,
//!   which must reach the facts the machine's driver recorded (`@ mdts`, `@ nn`,
//!   `@ sectors` or `@ ns_refused`).
//! The bring-up itself still lives in main.rs; once it moves behind
//! `harness::Regs` the whole sequence replays like Bell's HDA does
//! (docs/sdk/HARDWARE_REPLAY.md).
#![allow(dead_code)]
#[path = "../../../apps/sexdrive/src/controller_ready.rs"] mod controller_ready;
#[path = "../../../apps/sexdrive/src/identify.rs"] mod identify;
#[path = "../../../apps/sexdrive/src/apst.rs"] mod apst;

use harness::replay::{traces_in, traces_root, Ev, Trace};
use harness::trace::Tap;
use std::cell::{Cell, RefCell};

const CSTS: u32 = 0x1C;

/// Events after mark `from` up to the next mark (and whether a next mark came).
fn segment<'t>(t: &'t Trace, from: &str) -> Option<(&'t [Ev], bool)> {
    let at = t.events.iter().position(|e| matches!(e, Ev::Mark(m) if m == from))? + 1;
    let rest = &t.events[at..];
    match rest.iter().position(|e| matches!(e, Ev::Mark(_))) {
        Some(end) => Some((&rest[..end], true)),
        None => Some((rest, false)),
    }
}

fn csts_reads(events: &[Ev]) -> Vec<u32> {
    events.iter().filter_map(|e| match e { Ev::Read(CSTS, v) => Some(*v), _ => None }).collect()
}

/// The 4 KiB page the `d` events of a segment rebuild (unrecorded bytes zero).
fn page(events: &[Ev]) -> Option<Vec<u8>> {
    let mut dmas = events.iter().filter_map(|e| if let Ev::Dma(off, b) = e { Some((*off, b)) } else { None });
    let (base, first) = dmas.next()?;
    let mut p = vec![0u8; 4096];
    p[..first.len()].copy_from_slice(first);
    for (off, b) in dmas {
        let at = off.checked_sub(base)? as usize;
        if at + b.len() <= p.len() { p[at..at + b.len()].copy_from_slice(b); }
    }
    Some(p)
}

/// One CSTS wait against its recorded answers: (outcome, polls).
fn wait(want: bool, cap_to: u32, answers: &[u32]) -> (controller_ready::Outcome, u32) {
    let at = Cell::new(0usize);
    let csts = || { let i = at.get(); at.set(i + 1); *answers.get(i).or(answers.last()).unwrap_or(&u32::MAX) };
    // The clock stands still while recorded answers remain, then jumps past any deadline.
    let ticks = || if at.get() < answers.len() { 0 } else { u64::MAX / 2 };
    let r = controller_ready::wait(want, cap_to, csts, ticks, || {});
    (r.outcome, r.polls)
}

fn play(name: &str, t: &Trace) -> Vec<String> {
    let mut out = Vec::new();
    let reads: Vec<(u32, u32)> = t.events.iter().filter_map(|e| if let Ev::Read(o, v) = e { Some((*o, *v)) } else { None }).collect();
    let lo = reads.iter().find(|r| r.0 == 0).map(|r| r.1 as u64);
    let hi = reads.iter().find(|r| r.0 == 4).map(|r| r.1 as u64);
    let Some(cap) = lo.zip(hi).map(|(l, h)| l | h << 32) else { return vec![format!("{name}: no CAP read")] };
    let cap_to = ((cap >> 24) & 0xFF) as u32;
    let marks = t.marks();
    if marks.contains(&"disable") && identify::capabilities(cap).is_err() {
        out.push(format!("{name}: capabilities({cap:#x}) refuses a controller the machine went on to reset"));
    }
    for (from, want) in [("disable", false), ("enable", true)] {
        let Some((events, ended)) = segment(t, from) else { continue };
        let answers = csts_reads(events);
        // The `enabled` segment's readback is not part of the wait.
        let (outcome, polls) = wait(want, cap_to, &answers);
        let ready = outcome == controller_ready::Outcome::Ready;
        if ended && !(ready && polls as usize == answers.len()) {
            out.push(format!("{name}: {from} wait ended {outcome:?} after {polls} of {} recorded CSTS reads", answers.len()));
        }
        if !ended && ready && (polls as usize) < answers.len() {
            out.push(format!("{name}: {from} wait now stops at read {polls}; the machine's driver read {}", answers.len()));
        }
        println!("[hw_replay.nvme] {name} {from} csts_reads={} outcome={outcome:?}", answers.len());
    }
    if let Some(id) = segment(t, "identify_controller").and_then(|(e, _)| page(e)) {
        match identify::controller(&id) {
            None => out.push(format!("{name}: identify::controller refused the recorded page")),
            Some(c) => {
                if t.meta_hex("mdts") != Some(c.mdts as u64) { out.push(format!("{name}: mdts {} vs recorded {:?}", c.mdts, t.meta("mdts"))); }
                if t.meta_hex("nn") != Some(c.namespaces as u64) { out.push(format!("{name}: namespaces {} vs recorded {:?}", c.namespaces, t.meta("nn"))); }
                let (mut model, mut fw) = ([0u8; 40], [0u8; 8]);
                let (m, f) = (identify::text(&c.model, &mut model), identify::text(&c.firmware, &mut fw));
                println!("[hw_replay.nvme] {name} vendor={:04x} model=\"{}\" firmware=\"{}\" mdts={} max_transfer={}",
                    c.vendor, String::from_utf8_lossy(&model[..m]), String::from_utf8_lossy(&fw[..f]), c.mdts,
                    identify::max_transfer(c.mdts, 1 << 20));
            }
        }
        if let Some((states, npss)) = apst::parse(&id) {
            let plan = apst::plan(&states, npss, false);
            println!("[hw_replay.nvme] {name} apst npss={npss} plan={}", plan.is_some());
        }
    }
    if let Some(ns) = segment(t, "identify_namespace").and_then(|(e, _)| page(e)) {
        match (identify::namespace(&ns), t.meta_hex("sectors"), t.meta("ns_refused")) {
            (Ok(s), Some(r), _) if s == r => println!("[hw_replay.nvme] {name} sectors={s}"),
            (Err(e), _, Some(r)) if e.reason == r => println!("[hw_replay.nvme] {name} namespace refused {r}"),
            (got, s, r) => out.push(format!("{name}: namespace {got:?} vs recorded sectors={s:?} refused={r:?}")),
        }
    }
    out
}

#[test]
fn recorded_nvme_bring_ups_replay() {
    let root = traces_root(env!("CARGO_MANIFEST_DIR"));
    let mut failures = Vec::new();
    let mut n = 0;
    for machine in std::fs::read_dir(&root).into_iter().flatten().flatten() {
        for path in traces_in(machine.path(), "nvme-") {
            let t = Trace::load(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            failures.extend(play(&path.display().to_string(), &t));
            n += 1;
        }
    }
    println!("[hw_replay.nvme] traces={n}");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A QEMU-shaped bring-up written through the recorder's own event path: the
/// replay must accept it, and must catch a parser that reads the page wrong.
#[test]
fn a_recorded_shape_replays() {
    let t = RefCell::new(Trace::default());
    let tap = Tap::new(&t);
    let cap: u64 = 0x0000_0020_1400_07ff; // CSS NVM, TO 20, MQES 2047
    tap.read(0, cap as u32); tap.read(4, (cap >> 32) as u32);
    tap.read(CSTS, 1);
    tap.mark("disable");
    for v in [1, 1, 1, 0] { tap.read(CSTS, v); }
    tap.mark("enable");
    for v in [0, 0, 1] { tap.read(CSTS, v); }
    tap.mark("enabled");
    tap.read(CSTS, 1);
    let mut id = vec![0u8; 4096];
    id[0..2].copy_from_slice(&0x144du16.to_le_bytes());
    id[24..28].copy_from_slice(b"Test");
    id[77] = 9;
    id[516] = 1;
    tap.mark("identify_controller");
    tap.dma(0x10_0000, &id[..528]);
    tap.dma(0x10_0000 + 2048, &id[2048..2080]);
    tap.meta_hex("mdts", 9);
    tap.meta_hex("nn", 1);
    let mut ns = vec![0u8; 384];
    ns[0..8].copy_from_slice(&1_000_000u64.to_le_bytes());
    ns[128 + 2] = 9;
    tap.mark("identify_namespace");
    tap.dma(0x20_0000, &ns);
    tap.meta_hex("sectors", 1_000_000);
    let t = t.into_inner();
    let failures = play("shape", &t);
    assert!(failures.is_empty(), "{failures:?}");

    // A wait that stopped one read early is caught.
    let mut early = t.clone();
    let at = early.events.iter().position(|e| matches!(e, Ev::Mark(m) if m == "enable")).unwrap();
    early.events.insert(at, Ev::Read(CSTS, 0));
    assert_eq!(play("early", &early).len(), 1, "{:?}", play("early", &early));

    // A namespace size the parser no longer reaches is caught.
    let mut wrong = t.clone();
    wrong.meta.insert("sectors".into(), "1".into());
    assert_eq!(play("wrong", &wrong).len(), 1);
}
