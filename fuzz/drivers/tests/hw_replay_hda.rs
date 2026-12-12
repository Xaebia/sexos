// SPDX-License-Identifier: GPL-3.0-only
//! Hardware replay of Bell's HDA bring-up (servers/sexbell/src/hda.rs): every
//! `hw-reports/traces/<machine>/hda-*.trace` (recorded by Bell at boot, see
//! servers/sexbell/src/hw_trace.rs) is played back to `Hda::open`. The driver must
//! reach the result it reached on the machine, on register answers the controller
//! really gave and codec answers the codec really sent, writing nothing new
//! (docs/sdk/HARDWARE_REPLAY.md). Built like drv_hda: the real sources under
//! cfg(device_model), with the device model replaced by the recording.
#![allow(dead_code)]
#[path = "../../../servers/sexbell/src/hda.rs"] mod hda;
#[path = "../../../servers/sexbell/src/mic.rs"] mod mic;
#[path = "../../../servers/sexbell/src/jack.rs"] mod jack;
#[path = "../../../servers/sexbell/src/hdmi.rs"] mod hdmi;

use harness::replay::{traces_in, traces_root, Mode, Player, ReplayRegs, Trace};
use harness::Regs;

mod device_model {
    use std::cell::RefCell;
    pub struct Replay { pub player: harness::replay::Player, pub regs: harness::replay::ReplayRegs, pub pool: (usize, usize) }
    thread_local! { pub static R: RefCell<Option<Replay>> = const { RefCell::new(None) }; }

    pub fn read(o: u32, width: u32) -> u32 {
        R.with(|r| {
            let mut g = r.borrow_mut();
            let r = g.as_mut().unwrap();
            let v = harness::Regs::read32(&mut r.regs, o);
            // Codec answers the controller wrote into the RIRB by now.
            for (off, bytes) in r.player.dma_due() {
                let (base, len) = r.pool;
                if off as usize + bytes.len() <= len {
                    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (base + off as usize) as *mut u8, bytes.len()) };
                }
            }
            if width == 4 { v } else { v & ((1u32 << (8 * width)) - 1) }
        })
    }
    pub fn write(o: u32, _width: u32, v: u32) {
        R.with(|r| harness::Regs::write32(&mut r.borrow_mut().as_mut().unwrap().regs, o, v))
    }
}

fn play(trace: &Trace) -> (Result<(), &'static str>, harness::replay::Report) {
    let mode = if std::env::var_os("HW_REPLAY_STRICT").is_some() { Mode::Strict } else { Mode::Loose };
    let player = Player::new(trace, mode);
    let mut pool = vec![0u8; 256 * 1024];
    let (base, len) = (pool.as_mut_ptr() as usize, pool.len());
    device_model::R.with(|r| *r.borrow_mut() = Some(device_model::Replay { player: player.clone(), regs: player.regs(), pool: (base, len) }));
    // The bus address the driver wrote into the controller is the machine's, so
    // the ring base writes match the recording.
    let bus = trace.meta_hex("bus").unwrap_or(base as u64);
    let view = sex_pdx::memory_region::RegionView { region_id: 1, virtual_address: 0x1000, length: 0x4000, dma_address: None };
    let dma = sex_pdx::memory_region::RegionView { region_id: 2, virtual_address: base as u64, length: len as u64, dma_address: Some(bus) };
    let irq = trace.meta_hex("irq").unwrap_or(0) != 0;
    let vendor = trace.meta_hex("vendor").unwrap_or(0x8086) as u16;
    let r = hda::Hda::open(view, dma, irq, vendor).map(|_| ());
    device_model::R.with(|r| *r.borrow_mut() = None);
    drop(pool);
    (r, player.report())
}

#[test]
fn recorded_hda_bring_ups_replay() {
    let root = traces_root(env!("CARGO_MANIFEST_DIR"));
    for machine in std::fs::read_dir(&root).into_iter().flatten().flatten() {
        for path in traces_in(machine.path(), "hda-") {
            let trace = Trace::load(&path).unwrap();
            let (r, rep) = play(&trace);
            println!("{} result={r:?}\n{rep}", rep.line(&path.display().to_string()));
            let want_ok = trace.meta("result") == Some("ok");
            assert_eq!(r.is_ok(), want_ok, "{}: the machine's bring-up ended {:?}", path.display(), trace.meta("result"));
            assert!(rep.faithful(), "{}: {rep}", path.display());
        }
    }
}

/// A controller with no codec, recorded on the host: the replay reaches the
/// same refusal, so this file runs before any machine trace is filed.
#[test]
fn a_controller_without_codecs_replays() {
    // GCAP, then STATESTS (no codec) after reset; every other register reads 0.
    let t = Trace::parse("@ result err\n").unwrap();
    let (r, rep) = play(&t);
    assert!(r.is_err());
    assert!(!rep.faithful(), "an empty recording vouches for nothing");
    let _: Option<ReplayRegs> = None;
    let _ = <ReplayRegs as Regs>::read32;
}
