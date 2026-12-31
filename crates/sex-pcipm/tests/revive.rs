// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
extern crate std;
use std::collections::BTreeMap;
use std::vec::Vec;

use sex_pcipm::revive::{finish, free_window, place, start, Revived};
use sex_pcipm::{Bdf, Config};
use sex_hotplug::plan::Window;

const PORT: Bdf = Bdf::new(0, 6, 0);
const DRIVE: Bdf = Bdf::new(3, 0, 0);
const DRIVE_ID: u32 = 0xa810_144d;
const ACTIVE: u32 = 1 << 29;
const SEEN: u32 = 1 << 30;

/// The x17: a drive below 00:06.0 whose link trains only up to `works` (0: never), a
/// port that firmware left without windows, and a neighbour bridge with one.
struct X17 {
    space: BTreeMap<Bdf, [u32; 64]>,
    works: u32,
    /// Reads of the drive's id that still answer "busy" after a training.
    busy: u32,
    /// Requests to train that the port misses.
    misses: u32,
    writes_below: Vec<(u16, u32)>,
    waited_us: u64,
    /// Speeds asked for, in order.
    tried: Vec<u32>,
}

impl X17 {
    fn new(works: u32, link: u32) -> X17 {
        let mut port = [0u32; 64];
        port[0] = 0x9a0f_8086;
        port[1] = 1 << 20;
        port[2] = 0x0604_0000;
        port[3] = 1 << 16;
        port[6] = 0x0003_0300;
        port[0xD] = 0x40;
        port[0x10] = 0x0042_0010; // PCIe capability v2, root port
        port[0x13] = 1 << 20 | 4 << 4 | 4; // reports an active link, x4, 16 GT/s
        port[0x14] = link;
        port[0x1C] = 4;
        let mut other = [0u32; 64];
        other[0] = 0x9a05_8086;
        other[3] = 1 << 16;
        other[6] = 0x0002_0200;
        other[8] = 0x8440_8440; // 0x84400000-0x844fffff
        let mut drive = [0u32; 64];
        drive[0] = DRIVE_ID;
        drive[2] = 0x0108_0200;
        drive[4] = 4; // 64-bit BAR, no address
        X17 { space: [(PORT, port), (Bdf::new(0, 1, 1), other), (DRIVE, drive)].into(), works, busy: 3, misses: 0, writes_below: Vec::new(), waited_us: 0, tried: Vec::new() }
    }
    fn up(&self) -> bool { self.space[&PORT][0x14] & ACTIVE != 0 }
    fn get(&self, f: Bdf, at: u16) -> u32 { self.space[&f][at as usize / 4] }
}

impl Config for X17 {
    fn read(&mut self, f: Bdf, at: u16) -> u32 {
        if f == DRIVE {
            if !self.up() { return u32::MAX; }
            if at == 0 && self.busy != 0 { self.busy -= 1; return 0xffff_0001; }
        }
        self.space.get(&f).map_or(u32::MAX, |s| s[at as usize / 4])
    }
    fn write(&mut self, f: Bdf, at: u16, v: u32) {
        if f == DRIVE {
            assert!(self.up(), "a write to a device that is not there");
            self.writes_below.push((at, v));
        }
        let s = self.space.get_mut(&f).unwrap();
        let w = &mut s[at as usize / 4];
        match (f, at) {
            // 16 KiB, 64-bit, and no other BAR.
            (DRIVE, 0x10) => *w = v & !0x3fff | 4,
            (DRIVE, 0x18..=0x24) => {}
            (PORT, 0x50) => {
                *w &= !(v & 0xC000_0000);
                *w = *w & 0xFFFF_0000 | v & 0xFFDF;
                if v & 1 << 5 != 0 && self.misses != 0 { self.misses -= 1; }
                else if v & 1 << 5 != 0 {
                    let gen = s[0x1C] & 0xF;
                    self.tried.push(gen);
                    let up = gen <= self.works;
                    s[0x14] = s[0x14] & 0xFFFF | SEEN | if up { ACTIVE | (4 << 4 | gen) << 16 } else { 0 };
                }
            }
            _ => *w = v,
        }
    }
    fn delay_us(&mut self, us: u32) { self.waited_us += us as u64; }
}

fn revive(m: &mut X17, port: Bdf) -> Option<Revived> {
    let started = start(m, port)?;
    assert_eq!(m.waited_us, 0, "BOOT does other work while the link trains");
    finish(m, started)
}

#[test]
fn a_link_that_failed_comes_up_as_fast_as_it_can() {
    for (works, gen, failed, tried) in [(4, 3, 0, &[1, 3][..]), (3, 3, 0, &[1, 3]), (2, 1, 3, &[1, 3, 1]), (1, 1, 3, &[1, 3, 1])] {
        let mut m = X17::new(works, SEEN | 3 << 16);
        let r = revive(&mut m, PORT).unwrap();
        assert_eq!((r.child, r.gen, r.width, r.failed_gen), (DRIVE, gen, 4, failed), "works up to {works}");
        assert_eq!(m.tried, tried);
        assert!(m.up() && m.writes_below.is_empty());
    }
}

#[test]
fn a_port_too_busy_for_the_first_request_is_asked_again() {
    let mut m = X17::new(4, SEEN);
    m.misses = 1;
    let r = revive(&mut m, PORT).unwrap();
    assert_eq!((r.gen, m.tried), (3, [1, 3].to_vec()));
}

#[test]
fn a_dead_link_stays_as_it_was() {
    let mut m = X17::new(0, SEEN);
    assert_eq!(revive(&mut m, PORT), None);
    assert_eq!(m.get(PORT, 0x70), 4, "target speed put back");
    assert!(m.waited_us <= 750_000);
}

#[test]
fn healthy_and_empty_ports_are_not_touched() {
    // Up; empty (nothing ever trained); up after a speed change.
    for link in [ACTIVE | 0x43 << 16, 0, ACTIVE | SEEN | 0x43 << 16] {
        let mut m = X17::new(4, link);
        assert_eq!(revive(&mut m, PORT), None);
        assert!(m.tried.is_empty() && m.waited_us == 0 && m.get(PORT, 0x50) == link);
    }
    // A port without a bus of its own, and one that can't tell whether its link is up.
    for (word, value) in [(6, 0), (0x13, 4 << 4 | 4)] {
        let mut m = X17::new(4, SEEN);
        m.space.get_mut(&PORT).unwrap()[word] = value;
        assert_eq!(revive(&mut m, PORT), None);
        assert!(m.tried.is_empty());
    }
}

#[test]
fn a_silent_device_is_given_up() {
    let mut m = X17::new(4, SEEN);
    m.busy = u32::MAX;
    assert_eq!(revive(&mut m, PORT), None);
}

#[test]
fn the_window_avoids_neighbours_and_ram() {
    let mut m = X17::new(4, SEEN);
    let free = |m: &mut X17, claimed: fn(u64, u64) -> bool| free_window(m, 0, 1 << 20, claimed);
    assert_eq!(free(&mut m, |_, _| false), Some(Window { base: 0x8430_0000, size: 1 << 20 }));
    // An endpoint at 0x84300000 may be as large as 1 MiB; a 64-bit one far up is no matter.
    let mut end = [0u32; 64];
    end[0] = 0x43a3_8086;
    end[4] = 0x8430_0000;
    end[5] = 4;
    end[6] = 0x60;
    m.space.insert(Bdf::new(0, 0x1f, 4), end);
    assert_eq!(free(&mut m, |_, _| false).unwrap().base, 0x8420_0000);
    // The upper half of a 64-bit BAR is not an address.
    m.space.get_mut(&Bdf::new(0, 0x1f, 4)).unwrap()[6] = 0x8420_0000;
    m.space.get_mut(&Bdf::new(0, 0x1f, 4)).unwrap()[5] = 0x7000_0004;
    assert_eq!(free(&mut m, |_, _| false).unwrap().base, 0x8420_0000);
    assert_eq!(free(&mut m, |base, _| base < 0x8430_0000), None);
}

#[test]
fn the_drive_gets_its_address_and_stays_off() {
    let mut m = X17::new(1, SEEN);
    m.space.get_mut(&PORT).unwrap()[1] = 1 << 20;
    revive(&mut m, PORT).unwrap();
    assert!(place(&mut m, PORT, DRIVE, Some(Window { base: 0x8430_0000, size: 1 << 20 })));
    assert_eq!((m.get(DRIVE, 0x10), m.get(DRIVE, 0x14)), (0x8430_0004, 0));
    assert_eq!(m.get(DRIVE, 0x04) & 7, 0);
    assert_eq!(m.get(PORT, 0x04) & 0xFFFF, 6);
    assert_eq!((m.get(PORT, 0x20), m.get(PORT, 0x24)), (0x8430_8430, 0x0000_fff1));
}

#[test]
fn a_drive_without_room_is_let_go() {
    for window in [None, Some(Window { base: 0x8430_0000, size: 0x2000 })] {
        let mut m = X17::new(1, SEEN);
        revive(&mut m, PORT).unwrap();
        assert!(!place(&mut m, PORT, DRIVE, window));
        assert_ne!(m.get(PORT, 0x50) & 1 << 4, 0);
        assert_eq!(m.get(PORT, 0x04) & 7, 0);
    }
}

#[test]
fn free_window_rejects_zero_and_non_power_of_two_sizes() {
    let mut m = X17::new(4, SEEN);
    assert_eq!(free_window(&mut m, 0, 0, |_, _| false), None);
    assert_eq!(free_window(&mut m, 0, 3000, |_, _| false), None);
    assert_eq!(free_window(&mut m, 0, 1u64 << 33, |_, _| false), None);
}

#[test]
fn train_aborts_when_lnkctl2_reads_all_ones() {
    struct DeadCtl2(X17, bool, usize);
    impl Config for DeadCtl2 {
        fn read(&mut self, f: Bdf, at: u16) -> u32 {
            if self.1 && f == PORT && at == 0x70 { return u32::MAX; }
            self.0.read(f, at)
        }
        fn write(&mut self, f: Bdf, at: u16, v: u32) {
            if self.1 && f == PORT && (at == 0x50 || at == 0x70) { self.2 += 1; }
            self.0.write(f, at, v);
        }
        fn delay_us(&mut self, us: u32) { self.0.delay_us(us); }
    }
    let mut d = DeadCtl2(X17::new(4, SEEN), false, 0);
    let started = start(&mut d, PORT).unwrap();
    d.1 = true;
    assert_eq!(finish(&mut d, started), None);
    assert_eq!(d.2, 0, "train must not write when EXP_LNKCTL2 reads all ones");
}
