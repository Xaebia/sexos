// SPDX-License-Identifier: GPL-3.0-only
//! Hardware replay: every Wi-Fi bring-up recorded on a real machine
//! (`hw-reports/traces/<machine>/wifi-*.trace`, filed by
//! `scripts/replay/extract.py`) is played back to this crate's bring-up. The
//! driver must take the same steps the chip took it through, and every register
//! answer it needs must be one the chip really gave (docs/sdk/HARDWARE_REPLAY.md).
//!
//! What the service records (servers/sexnet, `wifi trace`): `@ dev/sub/rev/rf`
//! (identity, hex), `@ bus/pool` (DMA bus address and length, hex), a `t` per
//! `advance` call (ms), an `m step NAME` per step change, every register access
//! and every DMA read. The firmware file comes from `SEXOS_WIFI_FIRMWARE_DIR`
//! (`scripts/fetch_wifi_firmware.sh`); without it the traces are skipped with
//! a note, as the real-firmware test in driver.rs is.
use std::cell::RefCell;

use harness::replay::{traces_in, traces_root, Mode, Player, ReplayRegs, Trace};
use harness::{Clock, Regs};
use sex_wifi::{bringup::Bringup, context, csr, devices, ucode::Firmware};

struct Bar(ReplayRegs);
impl csr::Registers for Bar {
    fn read(&mut self, offset: u32) -> u32 { self.0.read32(offset) }
    fn write(&mut self, offset: u32, value: u32) { self.0.write32(offset, value) }
}

/// DMA memory on the host; reads the chip answered on the machine come from the
/// recording, the rest from what the driver wrote.
struct Pool { mem: RefCell<Vec<u8>>, player: Player }
impl context::Dma for Pool {
    fn write(&mut self, offset: u64, bytes: &[u8]) {
        let mut m = self.mem.borrow_mut();
        if let Some(d) = m.get_mut(offset as usize..offset as usize + bytes.len()) { d.copy_from_slice(bytes) }
    }
    fn zero(&mut self, offset: u64, len: u64) {
        let mut m = self.mem.borrow_mut();
        if let Some(d) = m.get_mut(offset as usize..(offset + len) as usize) { d.fill(0) }
    }
}
impl context::DmaRead for Pool {
    fn read(&self, offset: u64, out: &mut [u8]) {
        let mut m = self.mem.borrow_mut();
        let Some(d) = m.get_mut(offset as usize..offset as usize + out.len()) else { out.fill(0); return };
        if let Some(b) = self.player.dma(offset).filter(|b| b.len() == out.len()) { d.copy_from_slice(&b) }
        out.copy_from_slice(d);
    }
}

fn meta(t: &Trace, k: &str) -> u64 { t.meta_hex(k).unwrap_or_else(|| panic!("trace has no @ {k}")) }

/// Plays one recorded bring-up; returns the steps the driver took and the report.
fn play(trace: &Trace, fw_dir: &std::path::Path) -> Option<(Vec<String>, harness::replay::Report)> {
    let chip = devices::identify(meta(trace, "dev") as u16, meta(trace, "sub") as u16, meta(trace, "rev") as u32, meta(trace, "rf") as u32)
        .expect("the recorded chip is one the driver knows");
    let Ok(file) = std::fs::read(fw_dir.join(chip.firmware)) else {
        println!("[replay] skipped=no_firmware file={}", chip.firmware);
        return None;
    };
    let fw = Firmware::parse(&file).unwrap();
    let player = Player::new(trace, Mode::Loose);
    let mut clock = player.clock();
    let mut pool = Pool { mem: RefCell::new(vec![0; meta(trace, "pool") as usize]), player: player.clone() };
    let mut bar = Bar(player.regs());
    let mut b = Bringup::prepare(chip, &fw, &mut pool, meta(trace, "bus"), meta(trace, "pool"), meta(trace, "rev") as u32, clock.now_ms() * 1000).unwrap();
    let mut steps = vec!["step Ready".to_string()];
    for _ in 0..100_000 {
        let more = b.advance(&mut bar, &mut pool, clock.now_ms() * 1000);
        let s = format!("step {:?}", b.boot.step);
        if steps.last() != Some(&s) { steps.push(s); }
        if !more { break; }
        clock.sleep_ms(1);
    }
    Some((steps, player.report()))
}

#[test]
fn recorded_bring_ups_replay() {
    let Some(fw_dir) = std::env::var_os("SEXOS_WIFI_FIRMWARE_DIR") else { return };
    let root = traces_root(env!("CARGO_MANIFEST_DIR"));
    for machine in std::fs::read_dir(&root).into_iter().flatten().flatten() {
        for path in traces_in(machine.path(), "wifi-") {
            let trace = Trace::load(&path).unwrap();
            let Some((steps, rep)) = play(&trace, std::path::Path::new(&fw_dir)) else { continue };
            println!("{}", rep.line(&path.display().to_string()));
            let recorded: Vec<&str> = trace.marks().into_iter().filter(|m| m.starts_with("step ")).collect();
            assert_eq!(steps, recorded, "{}: the driver took other steps than the chip took it through", path.display());
            assert!(rep.faithful(), "{}: {rep}", path.display());
        }
    }
}
