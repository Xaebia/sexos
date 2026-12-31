// SPDX-License-Identifier: GPL-3.0-only
//! Host device-model test for SexUSB's `Xhci::suspend_controller` and
//! `Xhci::resume_controller` across retained CSS/CRS wake and S3 cold power-loss
//! (`DCBAAP` wiped -> `HCRST` + full register re-init + PPC port power).
#![allow(dead_code, unused_imports)]

extern crate sex_pdx;

#[path = "../servers/sexusb/src/xhci.rs"]
mod xhci;

use std::cell::RefCell;

const REG_BANK_BYTES: usize = 0x2000;

struct SimXhci {
    regs: [u32; REG_BANK_BYTES / 4],
    cap_base: usize,
    op_base: usize,
    rt_base: usize,
    reset_count: u32,
    css_count: u32,
    crs_count: u32,
    fail_crs: bool,
}

impl SimXhci {
    fn new() -> Self {
        let mut s = Self {
            regs: [0; REG_BANK_BYTES / 4],
            cap_base: 0,
            op_base: 0x20,
            rt_base: 0x200,
            reset_count: 0,
            css_count: 0,
            crs_count: 0,
            fail_crs: false,
        };
        // CAPLENGTH=0x20, HCSPARAMS1 ports=2, slots=8, HCCPARAMS1.PPC=1, DBOFF=0x800, RTSOFF=0x200
        s.regs[0x00 / 4] = 0x0100_0020;
        s.regs[0x04 / 4] = (2 << 24) | 8;
        s.regs[0x10 / 4] = 1 << 3;
        s.regs[0x14 / 4] = 0x800;
        s.regs[0x18 / 4] = 0x200;
        s.regs[(0x20 + 0x04) / 4] = 1; // HCHalted initially before Xhci::start
        s
    }

    fn read32(&self, off: usize) -> u32 {
        self.regs[off / 4]
    }

    fn write32(&mut self, off: usize, v: u32) {
        if off == self.op_base {
            if v & (1 << 1) != 0 {
                // HCRST resets operational registers (wipes DCBAAP/CRCR/CONFIG/ports).
                self.reset_count += 1;
                for w in &mut self.regs[self.op_base / 4..(self.rt_base + 0x40) / 4] {
                    *w = 0;
                }
                self.regs[(self.op_base + 0x04) / 4] = 1; // HCHalted
                return;
            }
            if v & 1 == 0 {
                self.regs[(self.op_base + 0x04) / 4] |= 1; // HCHalted
            } else {
                self.regs[(self.op_base + 0x04) / 4] &= !1; // running
            }
            if v & (1 << 8) != 0 {
                self.css_count += 1;
                self.regs[(self.op_base + 0x04) / 4] &= !(1 << 8); // SSS=0 done
            }
            if v & (1 << 9) != 0 {
                self.crs_count += 1;
                if self.fail_crs {
                    self.regs[(self.op_base + 0x04) / 4] |= 1 << 10; // SRE
                }
                self.regs[(self.op_base + 0x04) / 4] &= !(1 << 9); // RSS=0 done
            }
            self.regs[off / 4] = v & !((1 << 8) | (1 << 9));
            return;
        }
        if off == self.op_base + 0x04 {
            // USBSTS W1C bits (EINT=bit3, PCD=bit4, SRE=bit10)
            self.regs[off / 4] &= !(v & ((1 << 3) | (1 << 4) | (1 << 10)));
            return;
        }
        if off == self.rt_base + 0x20 {
            let cur = self.regs[off / 4];
            let next = (v & !(1u32)) | (cur & !(v & 1));
            self.regs[off / 4] = next & !1;
            return;
        }
        self.regs[off / 4] = v;
    }

    fn simulate_s3_power_loss(&mut self) {
        for w in &mut self.regs[self.op_base / 4..(self.rt_base + 0x40) / 4] {
            *w = 0;
        }
        self.regs[(self.op_base + 0x04) / 4] = 1; // HCHalted, DCBAAP=0, CONFIG=0, PP=0
    }
}

thread_local! {
    static SIM: RefCell<Option<SimXhci>> = const { RefCell::new(None) };
    static BASE_ADDR: RefCell<u64> = const { RefCell::new(0) };
}

pub fn mmio_read32(base: u64, off: u64) -> u32 {
    let origin = BASE_ADDR.with(|b| *b.borrow());
    let rel = (base - origin + off) as usize;
    SIM.with(|s| s.borrow().as_ref().unwrap().read32(rel))
}

pub fn mmio_write32(base: u64, off: u64, v: u32) {
    let origin = BASE_ADDR.with(|b| *b.borrow());
    let rel = (base - origin + off) as usize;
    SIM.with(|s| s.borrow_mut().as_mut().unwrap().write32(rel, v))
}

pub fn trb_read_dword(va: u64, idx: u64, dword: u64) -> u32 {
    unsafe { core::ptr::read_volatile((va as *const u32).add((idx * 4 + dword) as usize)) }
}

pub fn trb_write_volatile(va: u64, idx: u64, d0: u32, d1: u32, d2: u32, d3: u32) {
    unsafe {
        let p = (va as *mut u32).add((idx * 4) as usize);
        for (i, &val) in [d0, d1, d2, d3].iter().enumerate() {
            core::ptr::write_volatile(p.add(i), val);
        }
    }
}

fn make_ctrl() -> (xhci::Xhci, Vec<u8>) {
    let origin = 0x1000_0000u64;
    BASE_ADDR.with(|b| *b.borrow_mut() = origin);
    SIM.with(|s| *s.borrow_mut() = Some(SimXhci::new()));
    let mut dma = vec![0u8; 4096 * 8];
    let va = dma.as_mut_ptr() as u64;
    let pool = sex_pdx::dma_pool::DmaRegionPool { base: va, phys: 0x40_0000 };
    let ctrl = xhci::Xhci::start(origin, 0x1000, pool).expect("Xhci::start");
    (ctrl, dma)
}

#[test]
fn retained_s2idle_uses_css_and_crs_without_reset() {
    let (mut ctrl, _dma) = make_ctrl();
    assert!(ctrl.suspend_controller());
    assert!(ctrl.resume_controller());
    SIM.with(|s| {
        let s = s.borrow();
        let sim = s.as_ref().unwrap();
        assert_eq!(sim.css_count, 1);
        assert_eq!(sim.crs_count, 1);
        assert_eq!(sim.reset_count, 1, "only initial Xhci::start reset");
        assert_eq!(sim.read32(sim.op_base + 0x00) & 5, 5, "USBCMD RUN|INTE restored");
        assert_eq!(sim.read32(sim.op_base + 0x04) & 1, 0, "USBSTS running");
        assert_ne!(sim.read32(sim.rt_base + 0x20) & 2, 0, "IMAN.IE restored");
    });
}

#[test]
fn s3_power_loss_reinitializes_dcbaap_erst_ports_and_restarts() {
    let (mut ctrl, _dma) = make_ctrl();
    assert!(ctrl.suspend_controller());
    SIM.with(|s| s.borrow_mut().as_mut().unwrap().simulate_s3_power_loss());
    assert!(ctrl.resume_controller());
    SIM.with(|s| {
        let s = s.borrow();
        let sim = s.as_ref().unwrap();
        assert_eq!(sim.reset_count, 2, "DCBAAP lost must trigger HCRST re-init");
        assert_eq!(sim.crs_count, 0, "CRS skipped when DCBAAP lost");
        assert_eq!(sim.read32(sim.op_base + 0x38), 8, "CONFIG restored");
        assert_eq!(sim.read32(sim.op_base + 0x30), 0x40_0000, "DCBAAP restored");
        assert_eq!(sim.read32(sim.op_base + 0x18), 0x40_1001, "CRCR restored");
        assert_eq!(sim.read32(sim.rt_base + 0x28), 1, "ERSTSZ restored");
        assert_eq!(sim.read32(sim.rt_base + 0x30), 0x40_3000, "ERSTBA restored");
        assert_ne!(sim.read32(sim.op_base + 0x400) & (1 << 9), 0, "port 1 PP restored");
        assert_ne!(sim.read32(sim.op_base + 0x410) & (1 << 9), 0, "port 2 PP restored");
        assert_eq!(sim.read32(sim.op_base + 0x00) & 5, 5, "USBCMD RUN|INTE active");
        assert_eq!(sim.read32(sim.op_base + 0x04) & 1, 0, "USBSTS running");
    });
}
