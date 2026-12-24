// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Host tests for the topological 2-wave parallel PCI power barrier (`sex_pcipm::pm::apply_barrier`).
use std::collections::{BTreeMap, BTreeSet};
use sex_pcipm::{pm, reg, Bdf, Config};

const PM_AT: u16 = 0x40;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Event {
    Write { bdf: Bdf, offset: u16, value: u32 },
    DelayUs(u32),
}

#[derive(Default)]
struct Sim {
    space: BTreeMap<Bdf, [u32; 64]>,
    stuck: BTreeSet<Bdf>,
    events: Vec<Event>,
}

impl Sim {
    fn add_device(&mut self, bdf: Bdf, id: u32, header_type: u8, has_pm: bool, init_pmcsr: u32) {
        let mut cfg = [0u32; 64];
        cfg[0] = id;
        cfg[1] = if has_pm { reg::STATUS_CAP_LIST } else { 0 };
        cfg[3] = (header_type as u32) << 16;
        if has_pm {
            cfg[(reg::CAP_PTR / 4) as usize] = PM_AT as u32;
            cfg[(PM_AT / 4) as usize] = reg::CAP_PM as u32;
            cfg[((PM_AT + 4) / 4) as usize] = init_pmcsr;
        }
        self.space.insert(bdf, cfg);
    }

    fn pm_state(&self, bdf: Bdf) -> u8 {
        (self.space[&bdf][((PM_AT + 4) / 4) as usize] & 3) as u8
    }

    fn delay_count(&self) -> usize {
        self.events.iter().filter(|e| matches!(e, Event::DelayUs(_))).count()
    }
}

impl Config for Sim {
    fn read(&mut self, f: Bdf, at: u16) -> u32 {
        self.space.get(&f).map_or(u32::MAX, |s| s.get((at / 4) as usize).copied().unwrap_or(u32::MAX))
    }

    fn write(&mut self, f: Bdf, at: u16, value: u32) {
        self.events.push(Event::Write { bdf: f, offset: at, value });
        let stuck = self.stuck.contains(&f);
        let Some(s) = self.space.get_mut(&f) else { return };
        let i = (at / 4) as usize;
        if at == PM_AT + 4 {
            if !stuck {
                s[i] = (s[i] & !3) | (value & 3);
            }
            return;
        }
        if i < s.len() { s[i] = value; }
    }

    fn delay_us(&mut self, us: u32) {
        self.events.push(Event::DelayUs(us));
    }
}

#[test]
fn five_d3_endpoints_write_back_to_back_with_one_shared_wait() {
    let mut sim = Sim::default();
    let eps = [
        Bdf::new(0, 0x15, 0), // SerialIo I2C0 (multi-function bit set)
        Bdf::new(0, 0x15, 1), // SerialIo I2C1
        Bdf::new(0, 0x1f, 3), // Intel HDA
        Bdf::new(0, 0x0d, 0), // Type-C xHCI
        Bdf::new(0x3b, 0, 0), // Intel Wi-Fi (PME_STATUS RW1C bit 15 set)
    ];
    for (idx, &bdf) in eps.iter().enumerate() {
        let hdr = if idx == 0 { 0x80 } else { 0x00 };
        let csr = pm::D3HOT as u32 | if idx == 4 { 1 << 15 } else { 0 };
        sim.add_device(bdf, 0x43e8_8086 + idx as u32, hdr, true, csr);
    }

    let mut entries: Vec<pm::Entry> = eps.iter().map(|&b| pm::Entry::new(b, pm::D0)).collect();
    let report = pm::apply_barrier(&mut sim, &mut entries);

    assert_eq!(report, pm::BarrierReport { endpoints: 5, bridges: 0, waits: 1 });
    assert_eq!(sim.delay_count(), 1, "5 D3 endpoints must execute exactly 1 shared 10 ms wait");
    // All 5 PMCSR writes occur strictly back-to-back before the single 10 ms delay.
    assert_eq!(sim.events.len(), 6);
    for (idx, &bdf) in eps.iter().enumerate() {
        match sim.events[idx] {
            Event::Write { bdf: got, offset, value } => {
                assert_eq!(got, bdf);
                assert_eq!(offset, PM_AT + 4);
                assert_eq!(value & 3, pm::D0 as u32);
                assert_eq!(value & (1 << 15), 0, "PME_STATUS RW1C bit must never be written as 1");
            }
            other => panic!("expected back-to-back PMCSR write at index {idx}, got {other:?}"),
        }
        assert_eq!(entries[idx].outcome, pm::Outcome::Changed(pm::D3HOT));
        assert!(entries[idx].changed());
        assert_eq!(sim.pm_state(bdf), pm::D0);
    }
    assert_eq!(sim.events[5], Event::DelayUs(pm::D3HOT_DELAY_US));
}

#[test]
fn mixed_endpoint_and_parent_bridge_strict_two_wave_order() {
    // Pass the bridge BEFORE the endpoints in the slice to prove Wave 1 always runs
    // endpoints first, waits once, then Wave 2 runs bridges and waits once.
    let bridge = Bdf::new(0, 0x1c, 0);
    let ep1 = Bdf::new(1, 0, 0);
    let ep2 = Bdf::new(1, 0, 1);

    // Direction A: D3hot -> D0 (multi-function bridge header 0x81 + endpoints 0x80 / 0x00)
    let mut sim = Sim::default();
    sim.add_device(bridge, 0x43b8_8086, 0x81, true, pm::D3HOT as u32);
    sim.add_device(ep1, 0x24dd_10de, 0x80, true, pm::D3HOT as u32);
    sim.add_device(ep2, 0x228b_10de, 0x00, true, pm::D3HOT as u32);

    let mut entries = [
        pm::Entry::new(bridge, pm::D0),
        pm::Entry::new(ep1, pm::D0),
        pm::Entry::new(ep2, pm::D0),
    ];
    let report = pm::apply_barrier(&mut sim, &mut entries);
    assert_eq!(report, pm::BarrierReport { endpoints: 2, bridges: 1, waits: 2 });
    assert_eq!(sim.events, vec![
        Event::Write { bdf: ep1, offset: PM_AT + 4, value: pm::D0 as u32 },
        Event::Write { bdf: ep2, offset: PM_AT + 4, value: pm::D0 as u32 },
        Event::DelayUs(pm::D3HOT_DELAY_US),
        Event::Write { bdf: bridge, offset: PM_AT + 4, value: pm::D0 as u32 },
        Event::DelayUs(pm::D3HOT_DELAY_US),
    ]);

    // Direction B: D0 -> D3hot (never power a bridge off before its child endpoints!)
    sim.events.clear();
    let mut down = [
        pm::Entry::new(bridge, pm::D3HOT),
        pm::Entry::new(ep1, pm::D3HOT),
        pm::Entry::new(ep2, pm::D3HOT),
    ];
    let report = pm::apply_barrier(&mut sim, &mut down);
    assert_eq!(report, pm::BarrierReport { endpoints: 2, bridges: 1, waits: 2 });
    assert_eq!(sim.events, vec![
        Event::Write { bdf: ep1, offset: PM_AT + 4, value: pm::D3HOT as u32 },
        Event::Write { bdf: ep2, offset: PM_AT + 4, value: pm::D3HOT as u32 },
        Event::DelayUs(pm::D3HOT_DELAY_US),
        Event::Write { bdf: bridge, offset: PM_AT + 4, value: pm::D3HOT as u32 },
        Event::DelayUs(pm::D3HOT_DELAY_US),
    ]);
}

#[test]
fn devices_already_in_d0_execute_zero_waits() {
    let mut sim = Sim::default();
    let bridge = Bdf::new(0, 0x1d, 0);
    let ep1 = Bdf::new(0, 0x14, 0);
    let ep2 = Bdf::new(2, 0, 0);
    sim.add_device(bridge, 0x43b0_8086, 0x01, true, pm::D0 as u32);
    sim.add_device(ep1, 0x43ed_8086, 0x00, true, pm::D0 as u32);
    sim.add_device(ep2, 0x2725_8086, 0x00, true, pm::D0 as u32);

    let mut entries = [
        pm::Entry::new(bridge, pm::D0),
        pm::Entry::new(ep1, pm::D0),
        pm::Entry::new(ep2, pm::D0),
    ];
    let report = pm::apply_barrier(&mut sim, &mut entries);

    assert_eq!(report, pm::BarrierReport { endpoints: 0, bridges: 0, waits: 0 });
    assert!(sim.events.is_empty(), "already-D0 devices must perform 0 writes and 0 waits");
    for e in entries {
        assert_eq!(e.outcome, pm::Outcome::Unchanged);
        assert!(!e.changed());
    }
}

#[test]
fn dgpu_park_and_devmgr_wakes_share_one_wave_one_wait() {
    // Mirrors an x17 normal boot: RTX 01:00.0 + 01:00.1 park into D3hot while SerialIo,
    // Intel HDA and Wi-Fi wake from D3hot -> D0; upstream bridge is already in D0.
    let mut sim = Sim::default();
    let rtx = Bdf::new(1, 0, 0);
    let rtx_hda = Bdf::new(1, 0, 1);
    let serial_io = Bdf::new(0, 0x15, 0);
    let hda = Bdf::new(0, 0x1f, 3);
    let wifi = Bdf::new(0x3b, 0, 0);
    let wifi_rp = Bdf::new(0, 0x1c, 5);

    sim.add_device(rtx, 0x24dd_10de, 0x80, true, pm::D0 as u32);
    sim.add_device(rtx_hda, 0x228b_10de, 0x00, true, pm::D0 as u32);
    sim.add_device(serial_io, 0x43e8_8086, 0x00, true, pm::D3HOT as u32);
    sim.add_device(hda, 0x43c8_8086, 0x00, true, pm::D3HOT as u32);
    sim.add_device(wifi, 0x2725_8086, 0x00, true, pm::D3HOT as u32);
    sim.add_device(wifi_rp, 0x43bd_8086, 0x01, true, pm::D0 as u32);

    let mut entries = [
        pm::Entry::new(rtx, pm::D3HOT),
        pm::Entry::new(rtx_hda, pm::D3HOT),
        pm::Entry::new(serial_io, pm::D0),
        pm::Entry::new(hda, pm::D0),
        pm::Entry::new(wifi, pm::D0),
        pm::Entry::new(wifi_rp, pm::D0),
    ];
    let report = pm::apply_barrier(&mut sim, &mut entries);

    assert_eq!(report, pm::BarrierReport { endpoints: 5, bridges: 0, waits: 1 });
    assert_eq!(sim.delay_count(), 1);
    assert_eq!(sim.pm_state(rtx), pm::D3HOT);
    assert_eq!(sim.pm_state(rtx_hda), pm::D3HOT);
    assert_eq!(sim.pm_state(serial_io), pm::D0);
    assert_eq!(sim.pm_state(hda), pm::D0);
    assert_eq!(sim.pm_state(wifi), pm::D0);
    assert_eq!(sim.pm_state(wifi_rp), pm::D0);
    assert_eq!(entries[5].outcome, pm::Outcome::Unchanged);
}

#[test]
fn dgpu_quirk_malformed_absent_duplicate_and_stuck_match_baseline() {
    let mut sim = Sim::default();
    let absent = Bdf::new(9, 0, 0);
    let malformed = Bdf::new(0, 1, 0);
    let cardbus = Bdf::new(0, 2, 0);
    let no_pm = Bdf::new(0, 3, 0);
    let bad_state = Bdf::new(0, 4, 0);
    let dgpu = Bdf::new(1, 0, 0);
    let stuck = Bdf::new(0, 5, 0);
    let healthy = Bdf::new(0, 6, 0);

    // Malformed header word = 0xFFFF_FFFF (header type 0x7F), even with a valid vendor ID.
    sim.add_device(malformed, 0x1234_8086, 0x7F, true, pm::D3HOT as u32);
    sim.space.get_mut(&malformed).unwrap()[3] = u32::MAX;
    // CardBus bridge header type 0x02 (unsupported).
    sim.add_device(cardbus, 0x5678_8086, 0x02, true, pm::D3HOT as u32);
    // Function with no PM capability.
    sim.add_device(no_pm, 0x1111_8086, 0x00, false, 0);
    // Valid function requested to invalid D2 state.
    sim.add_device(bad_state, 0x2222_8086, 0x00, true, pm::D3HOT as u32);
    // Parked dGPU requested to D3hot, followed by a duplicate conflicting D0 entry.
    sim.add_device(dgpu, 0x24dd_10de, 0x00, true, pm::D0 as u32);
    // Stuck endpoint ignores PMCSR write; sibling healthy endpoint still completes cleanly.
    sim.add_device(stuck, 0x3333_8086, 0x00, true, pm::D3HOT as u32);
    sim.stuck.insert(stuck);
    sim.add_device(healthy, 0x4444_8086, 0x00, true, pm::D3HOT as u32);

    let mut entries = [
        pm::Entry::new(absent, pm::D0),
        pm::Entry::new(malformed, pm::D0),
        pm::Entry::new(cardbus, pm::D0),
        pm::Entry::new(no_pm, pm::D0),
        pm::Entry::new(bad_state, 2),
        pm::Entry::new(dgpu, pm::D3HOT),
        pm::Entry::new(dgpu, pm::D0), // duplicate BDF: first (D3HOT) must win
        pm::Entry::new(stuck, pm::D0),
        pm::Entry::new(healthy, pm::D0),
    ];
    let report = pm::apply_barrier(&mut sim, &mut entries);

    // dgpu + healthy verified (2); stuck wrote and timed out; 1 shared wait for the wave.
    assert_eq!(report, pm::BarrierReport { endpoints: 2, bridges: 0, waits: 1 });
    assert_eq!(sim.delay_count(), 1);
    assert_eq!(entries[0].outcome, pm::Outcome::Skipped);
    assert_eq!(entries[1].outcome, pm::Outcome::Skipped);
    assert_eq!(entries[2].outcome, pm::Outcome::Skipped);
    assert_eq!(entries[3].outcome, pm::Outcome::Skipped);
    assert_eq!(entries[4].outcome, pm::Outcome::Skipped);
    assert_eq!(entries[5].outcome, pm::Outcome::Changed(pm::D0));
    assert_eq!(entries[6].outcome, pm::Outcome::Skipped);
    assert_eq!(entries[7].outcome, pm::Outcome::Stuck(pm::D3HOT));
    assert!(!entries[7].changed());
    assert_eq!(entries[8].outcome, pm::Outcome::Changed(pm::D3HOT));
    // Malformed, cardbus, no_pm, bad_state were never written.
    assert_eq!(sim.pm_state(malformed), pm::D3HOT);
    assert_eq!(sim.pm_state(cardbus), pm::D3HOT);
    assert_eq!(sim.pm_state(bad_state), pm::D3HOT);
    // dgpu stays parked in D3hot (duplicate D0 ignored).
    assert_eq!(sim.pm_state(dgpu), pm::D3HOT);
    assert_eq!(sim.pm_state(healthy), pm::D0);
}
