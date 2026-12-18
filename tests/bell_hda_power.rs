// SPDX-License-Identifier: GPL-3.0-only
//! Host device-model test for Bell's HDA reset ordering (f71b98dbd/51805ec90)
//! and D3hot <-> D0 wake restoration across both soft-reset and retained-MMIO
//! transitions (regression guard for sound_gate `live tone: []`).
#![allow(dead_code)]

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
        pub crst_dropped_with_active_dma: bool,
        pub width_writes: Vec<(u32, u32, u32)>,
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
                crst_dropped_with_active_dma: false,
                width_writes: Vec::new(),
            };
            // GCAP: 1 input stream (bits 11:8 = 1), 1 output stream (bits 15:12 = 1)
            s.regs[0x00 / 4] = ((1 << 8) | (1 << 12)) as u32;
            // Pre-warm active controller state as left by firmware / prior daemon
            s.regs[0x08 / 4] = 1; // GCTL.CRST = 1
            s.regs[0x4c / 4] = 0x02 | (0x40 << 16); // CORBCTL=RUN, CORBSIZE cap 256 (0x4e byte 2 = 0x40)
            s.regs[0x5c / 4] = 0x03 | (0x40 << 16); // RIRBCTL=RUN+RINTCTL, RIRBSIZE cap 256 (0x5e byte 2 = 0x40)
            s.regs[0x80 / 4] = 0x02; // SD0 (mic) RUN=1
            s.regs[0xa0 / 4] = 0x02; // SD1 (out) RUN=1
            s
        }

        pub fn simulate_d3_cold_reset(&mut self) {
            self.regs[0x08 / 4] = 0; // GCTL.CRST cleared by PCI D3hot->D0
            self.regs[0x40 / 4] = 0; // CORBLBASE lost
            self.regs[0x4c / 4] &= !0xff; // CORBCTL cleared
            self.regs[0x5c / 4] &= !0xff; // RIRBCTL cleared
            self.regs[0x80 / 4] = 0; // SD0 CTL
            self.regs[0x88 / 4] = 0; // SD0 CBL
            self.regs[0xa0 / 4] = 0; // SD1 CTL
            self.regs[0xa8 / 4] = 0; // SD1 CBL
            self.afg_power = 3;
            self.speaker_pin_ctl = 0;
            self.mic_pin_ctl = 0;
        }

        fn reg_read(&self, off: u32, width: u32) -> u32 {
            let word = self.regs[(off as usize) / 4];
            let shift = (off & 3) * 8;
            let mask = match width {
                1 => 0xff,
                2 => 0xffff,
                _ => u32::MAX,
            };
            (word >> shift) & mask
        }

        fn reg_write(&mut self, off: u32, width: u32, val: u32) {
            self.width_writes.push((off, width, val));
            let idx = (off as usize) / 4;
            let shift = (off & 3) * 8;
            match width {
                1 => {
                    let mask = !(0xffu32 << shift);
                    self.regs[idx] = (self.regs[idx] & mask) | ((val & 0xff) << shift);
                }
                2 => {
                    let mask = !(0xffffu32 << shift);
                    self.regs[idx] = (self.regs[idx] & mask) | ((val & 0xffff) << shift);
                }
                _ => self.regs[idx] = val,
            }

            match off {
                0x08 => {
                    // GCTL write: check if CRST dropped while streams or CORB/RIRB still RUN
                    if (val & 1) == 0 {
                        let corb_run = self.reg_read(0x4c, 1) & 0x02 != 0;
                        let rirb_run = self.reg_read(0x5c, 1) & 0x02 != 0;
                        let sd0_run = self.reg_read(0x80, 1) & 0x02 != 0;
                        let sd1_run = self.reg_read(0xa0, 1) & 0x02 != 0;
                        if corb_run || rirb_run || sd0_run || sd1_run {
                            self.crst_dropped_with_active_dma = true;
                        }
                    } else {
                        // Leaving reset: codec 0 announces presence in STATESTS (0x0e)
                        self.reg_set_16(0x0e, 0x0001);
                    }
                }
                0x0e => {
                    // RW1C on STATESTS
                    let cur = self.reg_read(0x0e, 2);
                    self.reg_set_16(0x0e, cur & !val);
                }
                0x4a => {
                    // CORBRP reset bit mirrors immediately
                    self.reg_set_16(0x4a, val & 0x8000);
                }
                0x4e => {
                    // CORBSIZE keep capability bits (0x40) in upper bits while setting low bits
                    self.reg_set_8(0x4e, 0x40 | (val & 0x03));
                }
                0x5e => {
                    self.reg_set_8(0x5e, 0x40 | (val & 0x03));
                }
                0x48 => {
                    // CORBWP written -> execute queued verb and post response to RIRB
                    let wp = (val & 0xff) as usize;
                    let cmd = unsafe {
                        ((self.dma_ptr + CORB_OFF + wp * 4) as *const u32).read_volatile()
                    };
                    let answer = self.handle_verb(cmd);
                    let next_rirb = ((self.reg_read(0x58, 2) + 1) & 0xff) as usize;
                    let rirb_at = self.dma_ptr + RIRB_OFF + next_rirb * 8;
                    unsafe {
                        (rirb_at as *mut u32).write_volatile(answer);
                        ((rirb_at + 4) as *mut u32).write_volatile(0);
                    }
                    self.reg_set_16(0x58, next_rirb as u32);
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
            let verb4 = (cmd >> 16) & 0xf;
            let param = cmd & 0xff;
            if verb12 == 0xf00 {
                // GET_PARAMETER
                return match (nid, param) {
                    (0, 0x00) => 0x1af4_1600,          // QEMU-style vendor id
                    (0, 0x04) => (1 << 16) | 1,        // root: 1 function group at nid 1
                    (1, 0x05) => 1,                    // AUDIO_FUNCTION
                    (1, 0x04) => (2 << 16) | 4,        // AFG: nids 2..=5
                    (2, 0x09) => 0 << 20,              // DAC output converter
                    (3, 0x09) => 4 << 20,              // Speaker Pin
                    (3, 0x0c) => 1 << 4,               // P_PIN output capable
                    (3, 0x0e) => 1,                    // 1 connection
                    (4, 0x09) => 1 << 20,              // ADC input converter
                    (4, 0x0e) => 1,                    // 1 connection
                    (5, 0x09) => 4 << 20,              // Internal Mic Pin
                    (5, 0x0c) => (1 << 5) | (0x37 << 8), // input capable + VRefs
                    _ => 0,
                };
            }
            if verb12 == 0xf02 {
                // GET_CONNECTION
                return match nid {
                    3 => 2,
                    4 => 5,
                    _ => 0,
                };
            }
            if verb12 == 0xf1c {
                // GET_CONFIG_DEFAULT
                return match nid {
                    3 => 0x9017_0110, // fixed internal speaker
                    5 => 0x90a6_0130, // fixed internal mic
                    _ => 0x4000_0000,
                };
            }
            if verb12 == 0x705 && nid == 1 {
                self.afg_power = cmd & 0xff;
                return 0;
            }
            if verb12 == 0xf05 && nid == 1 {
                return (self.afg_power << 4) | (self.afg_power & 0xf);
            }
            if verb12 == 0x707 {
                if nid == 3 {
                    self.speaker_pin_ctl = cmd & 0xff;
                } else if nid == 5 {
                    self.mic_pin_ctl = cmd & 0xff;
                }
                return 0;
            }
            let _ = verb4;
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
    let view = sex_pdx::memory_region::RegionView {
        region_id: 1,
        virtual_address: 0x1000,
        length: 0x4000,
        dma_address: None,
    };
    let dma = sex_pdx::memory_region::RegionView {
        region_id: 2,
        virtual_address: base as u64,
        length: pool.len() as u64,
        dma_address: Some(0x2000_0000),
    };
    let h = hda::Hda::open(view, dma, false, 0x8086).expect("Hda::open succeeds");
    (h, pool)
}

#[test]
fn reset_stops_streams_and_corb_rirb_before_crst_and_uses_8bit_sd_ctl() {
    let (mut h, _pool) = setup_hda();
    device_model::SIM.with(|s| {
        let sim = s.borrow();
        let sim = sim.as_ref().unwrap();
        assert!(
            !sim.crst_dropped_with_active_dma,
            "CRST must never drop while any SD or CORB/RIRB RUN bit is active"
        );
        assert_eq!(sim.afg_power, 0, "AFG must be in D0 after open");
        assert!(sim.speaker_pin_ctl & 0x40 != 0, "speaker pin output must be enabled");
    });

    assert!(h.set_running(true));
    assert!(h.is_running());
    device_model::SIM.with(|s| {
        let sim = s.borrow();
        let sim = sim.as_ref().unwrap();
        assert_eq!(sim.regs[0xa0 / 4] & 0x02, 0x02, "playback SD1 must be running");
        assert!(
            sim.width_writes.iter().any(|&(off, w, v)| off == 0xa0 && w == 1 && (v & 2) != 0),
            "playback SD_CTL must be started via 8-bit w8"
        );
    });

    assert!(h.stop_stream());
    assert!(!h.is_running());
    device_model::SIM.with(|s| {
        let sim = s.borrow();
        let sim = sim.as_ref().unwrap();
        assert_eq!(sim.regs[0xa0 / 4] & 0x02, 0, "stop_stream must clear SD1 RUN");
    });
}

#[test]
fn d3hot_and_wake_recover_both_cold_pci_reset_and_retained_mmio() {
    let (mut h, _pool) = setup_hda();
    assert!(h.has_mic());
    assert!(h.mic_start(), "capture stream must start on internal mic");
    assert!(h.set_running(true));

    // Case A: enter D3, then simulate PCI D3hot->D0 soft reset wiping controller + codec
    let afg = h.enter_d3();
    assert_eq!(afg, 1);
    device_model::SIM.with(|s| {
        let mut sim = s.borrow_mut();
        let sim = sim.as_mut().unwrap();
        assert_eq!(sim.afg_power, 3, "enter_d3 must move AFG to D3");
        assert_eq!(sim.regs[0x4c / 4] & 0x02, 0, "enter_d3 must stop CORB");
        assert_eq!(sim.regs[0x5c / 4] & 0x02, 0, "enter_d3 must stop RIRB");
        assert_eq!(sim.regs[0x80 / 4] & 0x02, 0, "enter_d3 must stop mic SD0");
        assert_eq!(sim.regs[0xa0 / 4] & 0x02, 0, "enter_d3 must stop playback SD1");
        sim.simulate_d3_cold_reset();
    });

    let (woke_afg, cold_reset) = h.wake_from_d3();
    assert_eq!((woke_afg, cold_reset), (1, true));
    device_model::SIM.with(|s| {
        let sim = s.borrow();
        let sim = sim.as_ref().unwrap();
        assert_eq!(sim.regs[0x08 / 4] & 1, 1, "CRST must be back up");
        assert_ne!(sim.regs[0xa8 / 4], 0, "playback SD_CBL must be reprogrammed");
        assert_eq!(sim.regs[0x4c / 4] & 0x02, 0x02, "CORB must be running");
        assert_eq!(sim.regs[0x5c / 4] & 0x02, 0x02, "RIRB must be running");
        assert_eq!(sim.afg_power, 0, "AFG must be back in D0");
        assert!(sim.speaker_pin_ctl & 0x40 != 0, "speaker pin must be restored");
        assert_eq!(sim.regs[0x80 / 4] & 0x02, 0x02, "capture SD0 must resume automatically");
    });
    assert!(h.set_running(true), "playback stream must start cleanly after D3hot cold wake");
    assert!(h.is_running());

    // Case B: enter D3 with controller MMIO retained across D3hot->D0
    let _ = h.enter_d3();
    let (woke_afg2, cold_reset2) = h.wake_from_d3();
    assert_eq!((woke_afg2, cold_reset2), (1, false));
    device_model::SIM.with(|s| {
        let sim = s.borrow();
        let sim = sim.as_ref().unwrap();
        assert_eq!(sim.afg_power, 0, "AFG must be back in D0");
        assert_eq!(sim.regs[0x4c / 4] & 0x02, 0x02, "CORB must resume");
        assert_eq!(sim.regs[0x5c / 4] & 0x02, 0x02, "RIRB must resume");
        assert_eq!(sim.regs[0x80 / 4] & 0x02, 0x02, "capture SD0 must resume");
    });
    assert!(h.set_running(true));
    assert!(h.mic_stop());
}
