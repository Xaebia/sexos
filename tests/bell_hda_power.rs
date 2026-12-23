// SPDX-License-Identifier: GPL-3.0-only
//! Host device-model test for Bell's HDA `sleep_enter` and `sleep_resume`
//! across both S3 cold controller reset (`GCTL.CRST == 0` / lost CORB/RIRB)
//! and retained-MMIO D3hot->D0 wake recovery.
#![allow(dead_code, unused_imports)]

extern crate sex_hda_realtek;
extern crate sex_pdx;

#[path = "../servers/sexbell/src/hda.rs"]
mod hda;
#[path = "../servers/sexbell/src/hdmi.rs"]
mod hdmi;
#[path = "../servers/sexbell/src/jack.rs"]
mod jack;
#[path = "../servers/sexbell/src/mic.rs"]
mod mic;

pub mod device_model {
    use std::cell::RefCell;

    pub const CORB_OFF: usize = 0;
    pub const RIRB_OFF: usize = 1024;

    pub struct SimHda {
        pub regs: [u32; 0x200 / 4],
        pub dma_ptr: usize,
        pub dma_len: usize,
        pub afg_power: u32,
        pub speaker_pin_ctl: u32,
        pub mic_pin_ctl: u32,
    }

    impl SimHda {
        pub fn new(dma_ptr: usize, dma_len: usize) -> Self {
            let mut s = Self {
                regs: [0; 0x200 / 4],
                dma_ptr,
                dma_len,
                afg_power: 0,
                speaker_pin_ctl: 0,
                mic_pin_ctl: 0,
            };
            s.regs[0x00 / 4] = (1 << 8) | (1 << 12);
            s.regs[0x08 / 4] = 1;
            s.regs[0x4c / 4] = 0x02 | (0x40 << 16);
            s.regs[0x5c / 4] = 0x03 | (0x40 << 16);
            s
        }

        pub fn simulate_s3_reset(&mut self) {
            self.regs[0x08 / 4] = 0;
            self.regs[0x40 / 4] = 0;
            self.regs[0x4c / 4] &= !0xff;
            self.regs[0x5c / 4] &= !0xff;
            self.regs[0x80 / 4] = 0;
            self.regs[0x88 / 4] = 0;
            self.regs[0xa0 / 4] = 0;
            self.regs[0xa8 / 4] = 0;
            self.afg_power = 3;
            self.speaker_pin_ctl = 0;
            self.mic_pin_ctl = 0;
        }

        fn reg_read(&self, off: u32, width: u32) -> u32 {
            let word = self.regs[(off as usize) / 4];
            let shift = (off & 3) * 8;
            let mask = match width { 1 => 0xff, 2 => 0xffff, _ => u32::MAX };
            (word >> shift) & mask
        }

        fn reg_write(&mut self, off: u32, width: u32, val: u32) {
            let idx = (off as usize) / 4;
            let shift = (off & 3) * 8;
            match width {
                1 => { let m = !(0xffu32 << shift); self.regs[idx] = (self.regs[idx] & m) | ((val & 0xff) << shift); }
                2 => { let m = !(0xffffu32 << shift); self.regs[idx] = (self.regs[idx] & m) | ((val & 0xffff) << shift); }
                _ => self.regs[idx] = val,
            }
            match off {
                0x08 => {
                    if (val & 1) != 0 { self.reg_set_16(0x0e, 0x0001); }
                }
                0x0e => {
                    let cur = self.reg_read(0x0e, 2);
                    self.reg_set_16(0x0e, cur & !val);
                }
                0x4a => self.reg_set_16(0x4a, val & 0x8000),
                0x4e => self.reg_set_8(0x4e, 0x40 | (val & 0x03)),
                0x5e => self.reg_set_8(0x5e, 0x40 | (val & 0x03)),
                0x48 => {
                    let wp = (val & 0xff) as usize;
                    let cmd = unsafe { ((self.dma_ptr + CORB_OFF + wp * 4) as *const u32).read_volatile() };
                    let answer = self.handle_verb(cmd);
                    let next_rirb = ((self.reg_read(0x58, 2) + 1) & 0xff) as usize;
                    let rirb_at = self.dma_ptr + RIRB_OFF + next_rirb * 8;
                    unsafe {
                        (rirb_at as *mut u32).write_volatile(answer);
                        ((rirb_at + 4) as *mut u32).write_volatile(0);
                    }
                    self.reg_set_16(0x58, next_rirb as u32);
                }
                0xa0 if width == 4 && (val & (1 << 0)) != 0 => {
                    // SD_CTL_RESET self-clears once acknowledged in real HW; leave readable after first set
                }
                _ => {}
            }
        }

        fn reg_set_8(&mut self, off: u32, val: u32) {
            let idx = (off as usize) / 4;
            let shift = (off & 3) * 8;
            self.regs[idx] = (self.regs[idx] & !(0xffu32 << shift)) | ((val & 0xff) << shift);
        }

        fn reg_set_16(&mut self, off: u32, val: u32) {
            let idx = (off as usize) / 4;
            let shift = (off & 3) * 8;
            self.regs[idx] = (self.regs[idx] & !(0xffffu32 << shift)) | ((val & 0xffff) << shift);
        }

        fn handle_verb(&mut self, cmd: u32) -> u32 {
            let nid = (cmd >> 20) & 0x7f;
            let verb12 = (cmd >> 8) & 0xfff;
            let param = cmd & 0xff;
            if verb12 == 0xf00 {
                return match (nid, param) {
                    (0, 0x00) => 0x1af4_1600,
                    (0, 0x04) => (1 << 16) | 1,
                    (1, 0x05) => 1,
                    (1, 0x04) => (2 << 16) | 4,
                    (2, 0x09) => 0 << 20,
                    (3, 0x09) => 4 << 20,
                    (3, 0x0c) => 1 << 4,
                    (3, 0x0e) => 1,
                    (4, 0x09) => 1 << 20,
                    (4, 0x0e) => 1,
                    (5, 0x09) => 4 << 20,
                    (5, 0x0c) => (1 << 5) | (0x37 << 8),
                    _ => 0,
                };
            }
            if verb12 == 0xf02 { return match nid { 3 => 2, 4 => 5, _ => 0 }; }
            if verb12 == 0xf1c { return match nid { 3 => 0x9017_0110, 5 => 0x90a6_0130, _ => 0x4000_0000 }; }
            if verb12 == 0x705 && nid == 1 { self.afg_power = cmd & 0xff; return 0; }
            if verb12 == 0xf05 && nid == 1 { return (self.afg_power << 4) | (self.afg_power & 0xf); }
            if verb12 == 0x707 {
                if nid == 3 { self.speaker_pin_ctl = cmd & 0xff; }
                else if nid == 5 { self.mic_pin_ctl = cmd & 0xff; }
                return 0;
            }
            0
        }
    }

    thread_local! {
        pub static SIM: RefCell<Option<SimHda>> = const { RefCell::new(None) };
    }

    pub fn read(o: u32, width: u32) -> u32 {
        SIM.with(|s| s.borrow().as_ref().unwrap().reg_read(o, width))
    }

    pub fn write(o: u32, width: u32, v: u32) {
        SIM.with(|s| s.borrow_mut().as_mut().unwrap().reg_write(o, width, v))
    }
}

fn setup_hda() -> (hda::Hda, Vec<u8>) {
    let mut pool = vec![0u8; 256 * 1024];
    let base = pool.as_mut_ptr() as usize;
    device_model::SIM.with(|s| *s.borrow_mut() = Some(device_model::SimHda::new(base, pool.len())));
    let view = sex_pdx::memory_region::RegionView { region_id: 1, virtual_address: 0x1000, length: 0x4000, dma_address: None };
    let dma = sex_pdx::memory_region::RegionView { region_id: 2, virtual_address: base as u64, length: pool.len() as u64, dma_address: Some(0x2000_0000) };
    let h = hda::Hda::open(view, dma, false, 0x8086).expect("Hda::open succeeds");
    (h, pool)
}

#[test]
fn sleep_enter_and_resume_recover_cold_s3_reset_and_warm_d3hot() {
    let (mut h, _pool) = setup_hda();
    assert!(h.has_mic());
    assert!(h.mic_start(), "capture stream starts");

    // Case A: S3 cold controller reset (GCTL.CRST=0, CORB/RIRB lost, AFG=D3)
    let groups_down = h.sleep_enter();
    assert_eq!(groups_down, 1);
    device_model::SIM.with(|s| {
        let mut sim = s.borrow_mut();
        let sim = sim.as_mut().unwrap();
        assert_eq!(sim.afg_power, 3);
        assert_eq!(sim.regs[0x4c / 4] & 0x02, 0, "CORB stopped before sleep");
        assert_eq!(sim.regs[0x5c / 4] & 0x02, 0, "RIRB stopped before sleep");
        assert_eq!(sim.regs[0x80 / 4] & 0x02, 0, "mic SD0 stopped before sleep");
        assert_eq!(sim.regs[0xa0 / 4] & 0x02, 0, "out SD1 stopped before sleep");
        sim.simulate_s3_reset();
    });

    let (groups_up, was_reset) = h.sleep_resume();
    assert_eq!((groups_up, was_reset), (1, true));
    device_model::SIM.with(|s| {
        let sim = s.borrow();
        let sim = sim.as_ref().unwrap();
        assert_eq!(sim.regs[0x08 / 4] & 1, 1, "CRST restored");
        assert_ne!(sim.regs[0xa8 / 4], 0, "playback SD_CBL reprogrammed");
        assert_eq!(sim.regs[0x4c / 4] & 0x02, 0x02, "CORB running");
        assert_eq!(sim.regs[0x5c / 4] & 0x02, 0x02, "RIRB running");
        assert_eq!(sim.afg_power, 0, "AFG back in D0");
        assert!(sim.speaker_pin_ctl & 0x40 != 0, "speaker pin restored");
        assert_eq!(sim.regs[0x80 / 4] & 0x02, 0x02, "capture SD0 resumed");
        assert_eq!(sim.regs[0xa0 / 4] & 0x02, 0, "playback SD1 stays halted until playback starts (#1681)");
    });

    // Case B: warm D3hot->D0 with retained controller MMIO
    let _ = h.sleep_enter();
    let (groups_up2, was_reset2) = h.sleep_resume();
    assert_eq!((groups_up2, was_reset2), (1, false));
    device_model::SIM.with(|s| {
        let sim = s.borrow();
        let sim = sim.as_ref().unwrap();
        assert_eq!(sim.afg_power, 0);
        assert_eq!(sim.regs[0x4c / 4] & 0x02, 0x02);
        assert_eq!(sim.regs[0x5c / 4] & 0x02, 0x02);
        assert_eq!(sim.regs[0x80 / 4] & 0x02, 0x02);
        assert_eq!(sim.regs[0xa0 / 4] & 0x02, 0, "playback SD1 stays halted until playback starts (#1681)");
    });
    assert!(h.mic_stop());
}
