// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Slice A6: the eDP backlight PWM and amdgpu's brightness curve. Register
//! offsets are literal (dcn_3_5_1_offset.h, segment 2 base 0x34C0); expected
//! numbers were worked out from the Linux formulas (`dcn301_panel_cntl.c`,
//! `dce_driver_set_backlight`, `amdgpu_dm_backlight.c`, `power_abm.c`) by hand
//! and a transcription in Python, not from this crate.
use std::collections::{BTreeMap, HashMap};
use sex_gpu_amd::backlight::{self, atif, Backlight, Caps, Lut, PanelCntl};
use sex_gpu_amd::{Error, Mmio};

const fn s2(x: u32) -> u32 { (0x34C0 + x) * 4 }
const CNTL: u32 = s2(0x2F14);
const STATE: u32 = s2(0x2F15);
const REF_DIV1: u32 = s2(0x2F18);
const PWM: u32 = s2(0x2F19);
const PWM2: u32 = s2(0x2F1A);
const PERIOD: u32 = s2(0x2F1B);
const LOCK: u32 = s2(0x2F1C);

/// A register file that logs writes; GRP1 UPDATE_PENDING (bit 8) reads set
/// for `pending_reads` reads after a held lock is released.
#[derive(Default)]
struct Regs { v: HashMap<u32, u32>, writes: Vec<(u32, u32)>, pending_reads: u32, pending_left: u32 }
impl Mmio for Regs {
    fn read(&mut self, off: u32) -> u32 {
        let v = *self.v.get(&off).unwrap_or(&0);
        if off == LOCK && self.pending_left > 0 { self.pending_left -= 1; return v | 1 << 8; }
        v
    }
    fn write(&mut self, off: u32, value: u32) {
        // UPDATE_PENDING is status: a write neither sets nor keeps it.
        // Releasing a held lock starts an update that stays pending a few reads.
        if off == LOCK { let held = self.v.get(&LOCK).map_or(false, |v| v & 1 != 0); self.pending_left = if held && value & 1 == 0 { self.pending_reads } else { 0 }; }
        self.v.insert(off, if off == LOCK { value & !(1 << 8) } else { value });
        self.writes.push((off, value));
    }
}
fn firmware() -> Regs {
    let mut r = Regs { pending_reads: 3, ..Default::default() };
    // GOP's PWM: enabled, fractional, duty 0x7D00 of a 12-bit period of 4000.
    r.v.insert(PWM, 0xC000_7D00);
    r.v.insert(PWM2, 0x0000_0010);
    r.v.insert(PERIOD, 0x000C_0FA0);
    r.v.insert(REF_DIV1, 0x0064_0002);
    r.v.insert(CNTL, 1 << 24 | 1 << 16 | 1);
    r.v.insert(STATE, 1);
    r
}

#[test]
fn pwrseq0_offsets_are_the_dcn351_ones() {
    assert_eq!(backlight::pwrseq(0, backlight::BL_PWM_CNTL), 0x18F64);
    assert_eq!(backlight::pwrseq(0, backlight::BL_PWM_GRP1_REG_LOCK), 0x18F70);
    // PWRSEQ1_BL_PWM_CNTL = 0x2F85.
    assert_eq!(backlight::pwrseq(1, backlight::BL_PWM_CNTL), s2(0x2F85));
}

#[test]
fn level_read_back_from_the_pwm() {
    let mut r = firmware();
    let p = PanelCntl::new(0);
    assert_eq!(p.current(&mut r), 32000);
    r.v.insert(PWM, 0xC000_FA00);
    assert_eq!(p.current(&mut r), 64000);
    // 16-bit period, fractional off: duty masked to the period's bits.
    r.v.insert(PERIOD, 0x0000_FFFF);
    r.v.insert(PWM, 0x8000_8000);
    assert_eq!(p.current(&mut r), 32768);
    assert!(r.writes.is_empty());
    assert!(p.is_backlight_on(&mut r));
    assert!(p.is_powered_on(&mut r));
}

#[test]
fn hw_init_keeps_firmware_pwm_enables_and_unlocks() {
    let mut r = firmware();
    r.v.insert(LOCK, 0x0000_0001);
    let mut p = PanelCntl::new(0);
    assert_eq!(p.hw_init(&mut r), 32000);
    assert_eq!(p.stored, backlight::Stored { cntl: 0xC000_7D00, cntl2: 0x10, period: 0x000C_0FA0, ref_div: 0x64 });
    assert_eq!(r.writes, vec![(PWM, 0xC000_7D00), (LOCK, 0)]);
}

#[test]
fn hw_init_defaults_when_vbios_left_no_pwm() {
    let mut r = Regs::default();
    let mut p = PanelCntl::new(0);
    p.hw_init(&mut r);
    assert_eq!(r.writes, vec![(PWM, 0xC000_FA00), (PERIOD, 0x000C_0FA0), (PWM, 0xC000_FA00), (LOCK, 0)]);
}

#[test]
fn hw_init_restores_stored_registers_after_a_reset_pwm() {
    let mut r = firmware();
    let mut p = PanelCntl::new(0);
    p.store(&mut r);
    // Wake: the PWM came back with a duty of 1 and the reference divider cleared.
    r.v.insert(PWM, 0x0000_0001);
    r.v.insert(PERIOD, 0);
    r.v.insert(REF_DIV1, 0x0000_0002);
    r.writes.clear();
    p.hw_init(&mut r);
    assert_eq!(r.writes, vec![(PWM, 0xC000_7D00), (PWM2, 0x10), (PERIOD, 0x000C_0FA0), (REF_DIV1, 0x0064_0002),
        (PWM, 0xC000_7D00), (LOCK, 0)]);
}

#[test]
fn driver_set_locks_writes_duty_unlocks_and_waits() {
    let mut r = firmware();
    let p = PanelCntl::new(0);
    // 0x8000 of a 4000 period with 12 bits: 0x7D00.
    assert_eq!(p.driver_set(&mut r, 0x8000, 10_000), Ok(0x7D00));
    assert_eq!(r.writes, vec![(LOCK, 0x8000_0001), (PWM, 0xC000_7D00), (LOCK, 0x8000_0000)]);
    r.writes.clear();
    assert_eq!(p.driver_set(&mut r, 34309, 10_000), Ok(33505));
    assert_eq!(r.writes, vec![(LOCK, 0x8000_0001), (PWM, 0xC000_0000 | 33505), (LOCK, 0x8000_0000)]);
}

#[test]
fn driver_set_times_out_when_the_update_stays_pending() {
    let mut r = firmware();
    r.pending_reads = u32::MAX;
    assert_eq!(PanelCntl::new(0).driver_set(&mut r, 0x8000, 50), Err(Error::Timeout(LOCK)));
}

#[test]
fn default_caps_curve() {
    let c = Caps::resolve(None);
    assert_eq!((c.min_input_signal, c.max_input_signal, c.ac_level, c.dc_level), (12, 255, 50, 50));
    assert_eq!(c.range(), (3084, 65535));
    let lut = Lut::new(&c);
    // dm_query_extended_brightness_caps always answers, so the "custom" branch
    // interpolates linearly between the ends.
    assert_eq!((lut.pwm[0], lut.pwm[1], lut.pwm[50], lut.pwm[99], lut.pwm[100]), (3084, 3708, 34309, 64910, 65535));
    for (percent, user, mp, pwm) in [(5, 3277, 5000, 6206), (50, 32768, 50000, 34309), (100, 65535, 100_000, 65535)] {
        assert_eq!(c.user_for_percent(percent), user);
        assert_eq!(c.to_millipercent(user), mp);
        assert_eq!(lut.pwm(mp), pwm);
        assert_eq!(c.percent_of(user), percent);
    }
    // Below the minimum signal clamps.
    assert_eq!(c.to_millipercent(0), 5000);
    assert_eq!(c.to_user(64000), 63924);
    assert_eq!(c.to_user(32000), 30344);
    assert_eq!(c.to_user(1000), 0);
}

fn atif_answer() -> Vec<u8> {
    // size 14, flags 0, error 0, AC 100 %, DC 70 %, signals 8..255, two points.
    vec![14, 0, 0, 0, 0, 100, 70, 8, 255, 2, 20, 40, 60, 150]
}

#[test]
fn atif_caps_and_custom_curve() {
    let c = Caps::from_atif(&atif_answer()).unwrap();
    assert!(c.valid());
    assert_eq!((c.min_input_signal, c.max_input_signal, c.ac_level, c.dc_level, c.data_points), (8, 255, 100, 70, 2));
    assert_eq!(&c.luminance_data[..3], &[(20, 40), (60, 150), (0, 0)]);
    let c = Caps::resolve(Some(c));
    assert!(c.from_firmware);
    let lut = Lut::new(&c);
    let at = |i: usize| lut.pwm[i];
    assert_eq!([at(0), at(1), at(19), at(20), at(21), at(59), at(60), at(61), at(99), at(100)],
        [2056, 2467, 9868, 10280, 10986, 37843, 38550, 39224, 64860, 65535]);
    for (percent, user, mp, pwm) in [(10, 6554, 13000, 7401), (30, 19661, 33000, 19467), (50, 32768, 52000, 32896), (90, 58982, 90000, 58788)] {
        assert_eq!(c.user_for_percent(percent), user);
        assert_eq!(c.to_millipercent(user), mp, "{percent}%");
        assert_eq!(lut.pwm(mp), pwm, "{percent}%");
    }
}

#[test]
fn atif_buffers_amdgpu_refuses_and_caps_it_replaces() {
    assert_eq!(Caps::from_atif(&[9, 0, 0, 0, 0, 0, 0, 0, 0]), None, "claims less than the header");
    assert_eq!(Caps::from_atif(&[20, 0, 0, 0, 0, 0, 0, 0, 0, 0]), None, "claims more than returned");
    assert_eq!(Caps::from_atif(&[1]), None);
    // Too narrow a spread (amdgpu_dm_validate_backlight_caps): defaults.
    let narrow = Caps::from_atif(&[10, 0, 0, 0, 0, 100, 70, 100, 200, 0]).unwrap();
    assert!(!narrow.valid());
    assert_eq!(Caps::resolve(Some(narrow)), Caps::DEFAULT);
    // More points claimed than ATIF allows: the first 99.
    let mut many = vec![0u8; 10 + 2 * 99];
    many[0] = many.len() as u8; many[7] = 0; many[8] = 255; many[9] = 120;
    assert_eq!(Caps::from_atif(&many).unwrap().data_points, 99);
}

#[test]
fn atif_verify_interface_and_qbtc_bit() {
    let b = [12, 0, 1, 0, 0x80, 0, 0, 0, 0x00, 0x80, 0, 0];
    let (version, notifications, functions) = atif::verify(&b).unwrap();
    assert_eq!((version, notifications, functions), (1, 0x80, 0x8000));
    assert!(functions & atif::QUERY_BACKLIGHT_TRANSFER_CHARACTERISTICS_SUPPORTED != 0);
    assert_eq!(atif::verify(&[11, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]), None);
    assert_eq!(atif::QBTC_ARGS, [3, 0, 0]);
}

#[test]
fn ext_curve_with_bad_points_falls_back_to_the_quadratic_default() {
    // Valid for amdgpu_dm (spread), invalid for the power module (luminance not ascending).
    let c = Caps::from_atif(&[14, 0, 0, 0, 0, 100, 70, 12, 255, 2, 60, 40, 20, 150]).unwrap();
    assert!(c.valid());
    let lut = Lut::new(&c);
    // F(i) = (62451 - 101) i^2 / 10201 + 101 i / 101 + 3084.
    assert_eq!((lut.pwm[0], lut.pwm[1], lut.pwm[50], lut.pwm[100]), (3084, 3091, 18414, 65535));
}

#[test]
fn oled_sinks_use_aux() {
    assert!(!backlight::aux_support(0));
    assert!(!backlight::aux_support(backlight::SINK_EXT_SDR_AUX | backlight::SINK_EXT_HDR_AUX));
    assert!(backlight::aux_support(backlight::SINK_EXT_OLED));
}

#[test]
fn step_policy() {
    assert_eq!(backlight::step_percent(50, true), 60);
    assert_eq!(backlight::step_percent(10, false), 5);
    assert_eq!(backlight::step_percent(5, false), 5);
    assert_eq!(backlight::step_percent(5, true), 10);
    assert_eq!(backlight::step_percent(95, true), 100);
    assert_eq!(backlight::step_percent(15, false), 5);
}

#[test]
fn a_key_from_firmware_level_to_registers() {
    let mut r = firmware();
    let mut b = Backlight::init(&mut r, 0, Caps::DEFAULT);
    // Firmware's 32000 is user level 30344, 46 %.
    assert_eq!((b.user, b.percent()), (30344, 46));
    r.writes.clear();
    let (from, to, a) = b.step(&mut r, true, 10_000).unwrap();
    assert_eq!((from, to), (46, 56));
    // 56 %: user 36700, signal 143, luminance 56 %, LUT[56] = 3084 + 62451 * 56 / 100.
    assert_eq!((a.user, a.millipercent, a.pwm), (36700, 56000, 38056));
    assert_eq!(a.duty, 37164);
    assert_eq!(r.writes, vec![(LOCK, 0x8000_0001), (PWM, 0xC000_0000 | 37164), (LOCK, 0x8000_0000)]);
    // Sleep then wake with a reset PWM: restore, enable, unlock, then the user level.
    b.sleep(&mut r);
    r.v.insert(PWM, 0);
    r.writes.clear();
    let a = b.wake(&mut r, 10_000).unwrap();
    assert_eq!(a.user, 36700);
    assert_eq!(r.writes[..3], [(PWM, 0xC000_0000 | 37164), (PWM2, 0x10), (PERIOD, 0x000C_0FA0)]);
    assert_eq!(*r.writes.last().unwrap(), (LOCK, 0x8000_0000));
}

#[derive(Default)]
struct FakeAux {
    dpcd: BTreeMap<u32, u8>,
}

impl backlight::AuxChannel for FakeAux {
    fn dpcd_read(&mut self, addr: u32, buf: &mut [u8]) -> Result<(), sex_gpu_amd::Error> {
        for (i, b) in buf.iter_mut().enumerate() {
            *b = *self.dpcd.get(&(addr + i as u32)).unwrap_or(&0);
        }
        Ok(())
    }
    fn dpcd_write(&mut self, addr: u32, data: &[u8]) -> Result<(), sex_gpu_amd::Error> {
        for (i, &b) in data.iter().enumerate() {
            self.dpcd.insert(addr + i as u32, b);
        }
        Ok(())
    }
}

#[test]
fn aux_backlight_oled_init_step_wake_and_caps_pack() {
    let mut aux = FakeAux::default();
    aux.dpcd.insert(backlight::DPCD_EDP_GENERAL_CAP_1,
        backlight::EDP_TCON_BACKLIGHT_ADJUSTMENT_CAP | backlight::EDP_BACKLIGHT_AUX_ENABLE_CAP);
    aux.dpcd.insert(backlight::DPCD_EDP_BACKLIGHT_ADJUSTMENT_CAP,
        backlight::EDP_BACKLIGHT_AUX_SET_CAP | backlight::EDP_BACKLIGHT_BRIGHTNESS_AUX_BYTE_COUNT);
    aux.dpcd.insert(backlight::DPCD_EDP_PWMGEN_BIT_COUNT, 12);
    // Initial 50% (0x8000 >> 4 = 0x800 => 0x8000 in MSB/LSB 12-bit left-aligned).
    aux.dpcd.insert(backlight::DPCD_EDP_BACKLIGHT_BRIGHTNESS_MSB, 0x80);
    aux.dpcd.insert(backlight::DPCD_EDP_BACKLIGHT_BRIGHTNESS_LSB, 0x00);

    let mut bl = backlight::AuxBacklight::init(&mut aux, Caps::DEFAULT).unwrap();
    assert_eq!(bl.bits, 12);
    assert!(bl.two_byte);
    assert!(bl.aux_enable);
    assert_eq!(aux.dpcd.get(&backlight::DPCD_EDP_BACKLIGHT_MODE_SET), Some(&backlight::EDP_BACKLIGHT_CONTROL_MODE_DPCD));
    assert_eq!(aux.dpcd.get(&backlight::DPCD_EDP_DISPLAY_CONTROL), Some(&backlight::EDP_BACKLIGHT_ENABLE));

    let (from, to, applied) = bl.step(&mut aux, true).unwrap();
    assert_eq!(to, backlight::step_percent(from, true));
    assert!(applied.duty > 0);
    assert!(aux.dpcd.contains_key(&backlight::DPCD_EDP_BACKLIGHT_BRIGHTNESS_MSB));

    // Reset mode and verify wake restores DPCD mode and brightness.
    aux.dpcd.insert(backlight::DPCD_EDP_BACKLIGHT_MODE_SET, 0);
    aux.dpcd.insert(backlight::DPCD_EDP_DISPLAY_CONTROL, 0);
    let w = bl.wake(&mut aux).unwrap();
    assert_eq!(w.user, applied.user);
    assert_eq!(aux.dpcd.get(&backlight::DPCD_EDP_BACKLIGHT_MODE_SET), Some(&backlight::EDP_BACKLIGHT_CONTROL_MODE_DPCD));
    assert_eq!(aux.dpcd.get(&backlight::DPCD_EDP_DISPLAY_CONTROL), Some(&backlight::EDP_BACKLIGHT_ENABLE));

    // Compact ATIF Caps pack/unpack round-trip.
    let atif_caps = Caps::from_atif(&atif_answer()).unwrap();
    let packed = atif_caps.pack_summary();
    let unpacked = Caps::unpack_summary(packed).unwrap();
    assert_eq!(unpacked.min_input_signal, atif_caps.min_input_signal);
    assert_eq!(unpacked.max_input_signal, atif_caps.max_input_signal);
    assert_eq!((unpacked.ac_level, unpacked.dc_level), (atif_caps.ac_level, atif_caps.dc_level));
}
