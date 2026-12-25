// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Host tests for the direction-aware, depth-ordered parallel PCI power barrier
//! (`sex_pcipm::pm::apply_barrier`), with realistic PCIe bridge D3hot isolation.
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
    /// Functions that stop answering (read `u32::MAX`) once written to D3hot.
    vanish_on_d3: BTreeSet<Bdf>,
    vanished: BTreeSet<Bdf>,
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

    fn add_bridge(&mut self, bdf: Bdf, id: u32, header_type: u8, sec: u8, sub: u8, init_pmcsr: u32) {
        self.add_device(bdf, id, header_type, true, init_pmcsr);
        self.space.get_mut(&bdf).unwrap()[(reg::SECONDARY_BUS / 4) as usize] =
            (bdf.bus as u32) | ((sec as u32) << 8) | ((sub as u32) << 16);
    }

    /// PCIe 5.3.1.4.1: a bridge in D3hot does not forward configuration transactions
    /// to any bus in its `[secondary_bus, subordinate_bus]` range (returns all-ones / drops writes).
    fn isolated_by_d3_bridge(&self, target: Bdf) -> bool {
        if target.bus == 0 { return false; }
        for (&b, cfg) in &self.space {
            if b == target { continue; }
            let hdr = ((cfg[(reg::HEADER / 4) as usize] >> 16) & 0x7F) as u8;
            if hdr != 1 { continue; }
            let pmcsr = cfg[((PM_AT + 4) / 4) as usize];
            if (pmcsr & 3) as u8 != pm::D3HOT { continue; }
            let buses = cfg[(reg::SECONDARY_BUS / 4) as usize];
            let (sec, sub) = ((buses >> 8) as u8, (buses >> 16) as u8);
            if sec != 0 && sec <= sub && (sec..=sub).contains(&target.bus) {
                return true;
            }
        }
        false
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
        if self.vanished.contains(&f) || self.isolated_by_d3_bridge(f) {
            return u32::MAX;
        }
        self.space.get(&f).map_or(u32::MAX, |s| s.get((at / 4) as usize).copied().unwrap_or(u32::MAX))
    }

    fn write(&mut self, f: Bdf, at: u16, value: u32) {
        if self.vanished.contains(&f) || self.isolated_by_d3_bridge(f) {
            return;
        }
        self.events.push(Event::Write { bdf: f, offset: at, value });
        let stuck = self.stuck.contains(&f);
        let vanish = self.vanish_on_d3.contains(&f);
        let Some(s) = self.space.get_mut(&f) else { return };
        let i = (at / 4) as usize;
        if at == PM_AT + 4 {
            if vanish && (value & 3) as u8 == pm::D3HOT {
                self.vanished.insert(f);
                return;
            }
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
fn mixed_endpoint_and_parent_bridge_direction_aware_order() {
    let bridge = Bdf::new(0, 0x1c, 0);
    let ep1 = Bdf::new(1, 0, 0);
    let ep2 = Bdf::new(1, 0, 1);

    // Direction A: D3hot -> D0 with real PCIe bridge D3hot isolation!
    // Pass endpoints BEFORE bridge in the slice to prove bridge MUST wake first, wait 10 ms,
    // then endpoints become reachable and wake back-to-back with 1 shared 10 ms wait.
    let mut sim = Sim::default();
    sim.add_bridge(bridge, 0x43b8_8086, 0x81, 1, 1, pm::D3HOT as u32);
    sim.add_device(ep1, 0x24dd_10de, 0x80, true, pm::D3HOT as u32);
    sim.add_device(ep2, 0x228b_10de, 0x00, true, pm::D3HOT as u32);

    let mut up = [
        pm::Entry::new(ep1, pm::D0),
        pm::Entry::new(ep2, pm::D0),
        pm::Entry::new(bridge, pm::D0),
    ];
    let report = pm::apply_barrier(&mut sim, &mut up);
    assert_eq!(report, pm::BarrierReport { endpoints: 2, bridges: 1, waits: 2 });
    assert_eq!(sim.events, vec![
        Event::Write { bdf: bridge, offset: PM_AT + 4, value: pm::D0 as u32 },
        Event::DelayUs(pm::D3HOT_DELAY_US),
        Event::Write { bdf: ep1, offset: PM_AT + 4, value: pm::D0 as u32 },
        Event::Write { bdf: ep2, offset: PM_AT + 4, value: pm::D0 as u32 },
        Event::DelayUs(pm::D3HOT_DELAY_US),
    ]);

    // Direction B: D0 -> D3hot (never power a bridge off before its child endpoints!)
    // Pass bridge BEFORE endpoints to prove endpoints MUST park first, wait 10 ms, then bridge.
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
fn three_level_bridge_chain_top_down_d0_and_bottom_up_d3hot() {
    // root (00:1c.0, 2..=5) -> switch_up (02:00.0, 3..=5)
    //   -> switch_down1 (03:01.0, 4..=4) -> ep1 (04:00.0)
    //   -> switch_down2 (03:02.0, 5..=5) -> ep2 (05:00.0)
    let root = Bdf::new(0, 0x1c, 0);
    let sw_up = Bdf::new(2, 0, 0);
    let sw_d1 = Bdf::new(3, 1, 0);
    let sw_d2 = Bdf::new(3, 2, 0);
    let ep1 = Bdf::new(4, 0, 0);
    let ep2 = Bdf::new(5, 0, 0);

    let mut sim = Sim::default();
    sim.add_bridge(root, 0x43b8_8086, 0x01, 2, 5, pm::D3HOT as u32);
    sim.add_bridge(sw_up, 0x1136_8086, 0x01, 3, 5, pm::D3HOT as u32);
    sim.add_bridge(sw_d1, 0x1136_8086, 0x01, 4, 4, pm::D3HOT as u32);
    sim.add_bridge(sw_d2, 0x1136_8086, 0x01, 5, 5, pm::D3HOT as u32);
    sim.add_device(ep1, 0xa809_144d, 0x00, true, pm::D3HOT as u32);
    sim.add_device(ep2, 0x2725_8086, 0x00, true, pm::D3HOT as u32);

    // D3hot -> D0: supplied bottom-up to verify strict top-down depth passes, with sibling
    // bridges (sw_d1, sw_d2) and sibling endpoints (ep1, ep2) sharing one wait per depth!
    let mut up = [
        pm::Entry::new(ep1, pm::D0),
        pm::Entry::new(ep2, pm::D0),
        pm::Entry::new(sw_d1, pm::D0),
        pm::Entry::new(sw_d2, pm::D0),
        pm::Entry::new(sw_up, pm::D0),
        pm::Entry::new(root, pm::D0),
    ];
    let r_up = pm::apply_barrier(&mut sim, &mut up);
    assert_eq!(r_up, pm::BarrierReport { endpoints: 2, bridges: 4, waits: 4 });
    assert_eq!(sim.events, vec![
        Event::Write { bdf: root, offset: PM_AT + 4, value: pm::D0 as u32 },
        Event::DelayUs(pm::D3HOT_DELAY_US),
        Event::Write { bdf: sw_up, offset: PM_AT + 4, value: pm::D0 as u32 },
        Event::DelayUs(pm::D3HOT_DELAY_US),
        Event::Write { bdf: sw_d1, offset: PM_AT + 4, value: pm::D0 as u32 },
        Event::Write { bdf: sw_d2, offset: PM_AT + 4, value: pm::D0 as u32 },
        Event::DelayUs(pm::D3HOT_DELAY_US),
        Event::Write { bdf: ep1, offset: PM_AT + 4, value: pm::D0 as u32 },
        Event::Write { bdf: ep2, offset: PM_AT + 4, value: pm::D0 as u32 },
        Event::DelayUs(pm::D3HOT_DELAY_US),
    ]);
    for b in [root, sw_up, sw_d1, sw_d2, ep1, ep2] { assert_eq!(sim.pm_state(b), pm::D0); }

    // D0 -> D3hot: supplied top-down to verify strict bottom-up passes (endpoints -> sw_d* -> sw_up -> root).
    sim.events.clear();
    let mut down = [
        pm::Entry::new(root, pm::D3HOT),
        pm::Entry::new(sw_up, pm::D3HOT),
        pm::Entry::new(sw_d1, pm::D3HOT),
        pm::Entry::new(sw_d2, pm::D3HOT),
        pm::Entry::new(ep1, pm::D3HOT),
        pm::Entry::new(ep2, pm::D3HOT),
    ];
    let r_down = pm::apply_barrier(&mut sim, &mut down);
    assert_eq!(r_down, pm::BarrierReport { endpoints: 2, bridges: 4, waits: 4 });
    assert_eq!(sim.events, vec![
        Event::Write { bdf: ep1, offset: PM_AT + 4, value: pm::D3HOT as u32 },
        Event::Write { bdf: ep2, offset: PM_AT + 4, value: pm::D3HOT as u32 },
        Event::DelayUs(pm::D3HOT_DELAY_US),
        Event::Write { bdf: sw_d1, offset: PM_AT + 4, value: pm::D3HOT as u32 },
        Event::Write { bdf: sw_d2, offset: PM_AT + 4, value: pm::D3HOT as u32 },
        Event::DelayUs(pm::D3HOT_DELAY_US),
        Event::Write { bdf: sw_up, offset: PM_AT + 4, value: pm::D3HOT as u32 },
        Event::DelayUs(pm::D3HOT_DELAY_US),
        Event::Write { bdf: root, offset: PM_AT + 4, value: pm::D3HOT as u32 },
        Event::DelayUs(pm::D3HOT_DELAY_US),
    ]);
    for b in [root, sw_up, sw_d1, sw_d2, ep1, ep2] { assert_eq!(sim.pm_state(b), pm::D3HOT); }
}

#[test]
fn devices_already_in_d0_execute_zero_waits() {
    let mut sim = Sim::default();
    let bridge = Bdf::new(0, 0x1d, 0);
    let ep1 = Bdf::new(0, 0x14, 0);
    let ep2 = Bdf::new(2, 0, 0);
    sim.add_bridge(bridge, 0x43b0_8086, 0x01, 2, 2, pm::D0 as u32);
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
    sim.add_bridge(wifi_rp, 0x43bd_8086, 0x01, 0x3b, 0x3b, pm::D0 as u32);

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
fn u32_max_post_wait_readback_on_d3hot_reports_stuck_0xff() {
    let mut sim = Sim::default();
    let flaky = Bdf::new(1, 0, 0);
    sim.add_device(flaky, 0x24dd_10de, 0x00, true, pm::D0 as u32);
    sim.vanish_on_d3.insert(flaky);

    let mut entries = [pm::Entry::new(flaky, pm::D3HOT)];
    let report = pm::apply_barrier(&mut sim, &mut entries);

    assert_eq!(report, pm::BarrierReport { endpoints: 0, bridges: 0, waits: 1 });
    assert_eq!(entries[0].outcome, pm::Outcome::Stuck(0xFF));
    assert!(!entries[0].changed());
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
    let bad_then_valid = Bdf::new(0, 7, 0);

    sim.add_device(malformed, 0x1234_8086, 0x7F, true, pm::D3HOT as u32);
    sim.space.get_mut(&malformed).unwrap()[3] = u32::MAX;
    sim.add_device(cardbus, 0x5678_8086, 0x02, true, pm::D3HOT as u32);
    sim.add_device(no_pm, 0x1111_8086, 0x00, false, 0);
    sim.add_device(bad_state, 0x2222_8086, 0x00, true, pm::D3HOT as u32);
    sim.add_device(dgpu, 0x24dd_10de, 0x00, true, pm::D0 as u32);
    sim.add_device(stuck, 0x3333_8086, 0x00, true, pm::D3HOT as u32);
    sim.stuck.insert(stuck);
    sim.add_device(healthy, 0x4444_8086, 0x00, true, pm::D3HOT as u32);
    sim.add_device(bad_then_valid, 0x5555_8086, 0x00, true, pm::D3HOT as u32);

    let mut entries = [
        pm::Entry::new(absent, pm::D0),
        pm::Entry::new(malformed, pm::D0),
        pm::Entry::new(cardbus, pm::D0),
        pm::Entry::new(no_pm, pm::D0),
        pm::Entry::new(bad_state, 2),
        pm::Entry::new(dgpu, pm::D3HOT),
        pm::Entry::new(dgpu, pm::D0), // valid duplicate: first (D3HOT) wins
        pm::Entry::new(stuck, pm::D0),
        pm::Entry::new(healthy, pm::D0),
        pm::Entry::new(bad_then_valid, 2), // invalid target must NOT suppress valid follow-up
        pm::Entry::new(bad_then_valid, pm::D0),
    ];
    let report = pm::apply_barrier(&mut sim, &mut entries);

    assert_eq!(report, pm::BarrierReport { endpoints: 3, bridges: 0, waits: 1 });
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
    assert_eq!(entries[9].outcome, pm::Outcome::Skipped);
    assert_eq!(entries[10].outcome, pm::Outcome::Changed(pm::D3HOT));
    assert_eq!(sim.pm_state(malformed), pm::D3HOT);
    assert_eq!(sim.pm_state(cardbus), pm::D3HOT);
    assert_eq!(sim.pm_state(bad_state), pm::D3HOT);
    assert_eq!(sim.pm_state(dgpu), pm::D3HOT);
    assert_eq!(sim.pm_state(healthy), pm::D0);
    assert_eq!(sim.pm_state(bad_then_valid), pm::D0);
}
