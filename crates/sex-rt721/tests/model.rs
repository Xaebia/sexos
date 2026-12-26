// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The RT721 driver against a modelled codec: byte registers, MBQ pairs, the
//! status and calibration registers Linux's sequences poll, and a write log.
use std::collections::HashMap;

use sex_rt721::regs::*;
use sex_rt721::*;

#[derive(Default)]
struct Codec {
    regs: HashMap<u32, u8>,
    log: Vec<(u32, u8)>,
    slept_us: u64,
    /// FUNCTION_STATUS of functions 1, 2, 4 as the part reports it.
    status: u8,
}

impl Codec {
    fn new(product: u16) -> Codec {
        let mut c = Codec { status: FUNCTION_NEEDS_INITIALIZATION, ..Default::default() };
        c.set16(index(VENDOR_REG, JD_PRODUCT_NUM), product);
        // Calibration results settle at once; the -U calibration is never busy.
        c.set16(0x0581003a, 0x0011);
        c.set16(0x0581003b, 0x1234);
        c
    }
    fn set16(&mut self, a: u32, v: u16) { self.regs.insert(a, v as u8); self.regs.insert(mbq(a), (v >> 8) as u8); }
    fn get16(&self, a: u32) -> Option<u16> {
        Some(*self.regs.get(&a)? as u16 | (*self.regs.get(&mbq(a)).unwrap_or(&0) as u16) << 8)
    }
    fn wrote(&self, a: u32) -> bool { self.log.iter().any(|w| w.0 == a) }
    fn writes_to(&self, a: u32) -> Vec<u8> { self.log.iter().filter(|w| w.0 == a).map(|w| w.1).collect() }
}

impl Bus for Codec {
    fn read(&mut self, addr: u32) -> Result<u8, Error> {
        for f in [FUNC_JACK, FUNC_MIC_ARRAY, FUNC_AMP] {
            if addr == ctl(f, ENT0, CTL_FUNC_STATUS, 0) { return Ok(self.status); }
        }
        Ok(*self.regs.get(&addr).unwrap_or(&0))
    }
    fn write(&mut self, addr: u32, value: u8) -> Result<(), Error> {
        self.log.push((addr, value));
        self.regs.insert(addr, value);
        Ok(())
    }
    fn delay_us(&mut self, us: u32) { self.slept_us += us as u64; }
}

fn attached(product: u16, jack: bool) -> Rt721<Codec> {
    let mut rt = Rt721::new(Codec::new(product), jack);
    rt.attach().unwrap();
    rt
}

#[test]
fn addresses_follow_the_sdca_layout() {
    assert_eq!(ctl(1, 0x05, 1, 1), 0x4040_0289);
    // Entity bit 6 and control bits 5:4 move to bits 21 and 20:19.
    assert_eq!(ctl(4, 0x42, 0x30, 0), 1 << 30 | 4 << 22 | 1 << 21 | 0x02 << 7 | 3 << 19);
    assert_eq!(index(HDA_SDCA_FLOAT, ENT_FLOAT_CTL9), 0x0610_005a);
    assert_eq!(mbq(0x0610_005a), 0x0610_205a);
}

#[test]
fn a_16_bit_value_sends_its_high_byte_first() {
    let rt = attached(0x00, false);
    let log = &rt.bus.log;
    let a = index(RC_CALIB_CTRL, RC_CALIB_CTRL0);
    let i = log.iter().position(|w| *w == (mbq(a), 0x0b)).unwrap();
    assert_eq!(log[i + 1], (a, 0x00));
}

#[test]
fn the_s_part_gets_linux_setup_on_first_attach() {
    let rt = attached(0x00, true);
    assert_eq!(rt.wf_id, Some(WF_S));
    let c = &rt.bus;
    // The jack interrupts are armed on attach, then the software reset comes
    // first (VD_HIDDEN_CTRL bit 14, HDA legacy reset bit 0).
    assert_eq!(&c.log[..2], &[(0x5c, 1), (0x5d, 1)]);
    assert_eq!(c.log[2], (mbq(index(VENDOR_REG, VD_HIDDEN_CTRL)), 0x40));
    assert_eq!(c.get16(index(HDA_SDCA_FLOAT, HDA_LEGACY_RESET_CTL)), Some(0x0001));
    // Mic, amp and jack functions set up and their NEEDS_INIT flags cleared.
    for f in [FUNC_MIC_ARRAY, FUNC_AMP, FUNC_JACK] {
        assert_eq!(c.writes_to(ctl(f, ENT0, CTL_FUNC_STATUS, 0)), vec![FUNCTION_NEEDS_INITIALIZATION]);
    }
    assert_eq!(c.regs[&0x2f5c], 0x25);
    assert_eq!(c.get16(index(HDA_SDCA_FLOAT, CH_FLOAT_CTL3)), Some(0x0304));
    assert_eq!(c.regs[&ctl(FUNC_AMP, ENT_OT23, CTL_VENDOR_DEF, 0)], 0x04);
    assert!(!c.wrote(0x2f54));
    // Read-modify-writes come from Linux's cache: CBJ_A0_GAT_CTRL1 cannot be read,
    // so its last write (0x2e05) is the base: 0x2e05 & !0xf | 3.
    assert_eq!(c.get16(index(CBJ_CTRL, CBJ_A0_GAT_CTRL1)), Some(0x2e03));
    // IMP_SEN_CTRL11 is cached too: 0x180f & !0x1c | 0x4.
    assert_eq!(c.get16(IMP_SEN_CTRL11), Some(0x1807));
    // MISC_CTL from its default 0x0007: bit 1 then bit 0 cleared.
    let misc = index(HDA_SDCA_FLOAT, MISC_CTL);
    assert_eq!(c.writes_to(misc), vec![0x05, 0x04]);
    // ADC_BIAS_CTRL3 bit 2 set by update; JD_1PIN_GAT_CTRL1 from default 0xe000.
    assert_eq!(c.get16(ADC_BIAS_CTRL3), Some(0x0004));
    assert_eq!(c.get16(index(JD_CTRL, JD_1PIN_GAT_CTRL1)), Some(0xe000));
    // The jack's interrupts and mode setup.
    assert_eq!(c.regs[&0x5c], 1);
    assert_eq!(c.regs[&0x5d], 1);
    assert_eq!(c.get16(index(HDA_SDCA_FLOAT, HDA_LEGACY_UAJ_CTL)), Some(0x036e));
    assert_eq!(c.get16(index(HDA_SDCA_FLOAT, GE_REL_CTRL1)) .unwrap() & 0x4000, 0x4000);
    // The jack preset ends with Linux's 500 ms settle.
    assert!(c.slept_us >= 500_000);
}

#[test]
fn ucm_boot_values_reach_the_mixer() {
    let rt = attached(0x00, true);
    let c = &rt.bus;
    // Mic routing: ADC 07 = DMIC1 (L rising, R falling edge), ADC 10 = DMIC2, ADC 09 = MIC2.
    assert_eq!(c.get16(index(HDA_SDCA_FLOAT, HDA_LEGACY_MUX_CTL0)), Some(0x00e4));
    // Full capture gain (+30 dB) on all four mic channels and the headset mic.
    for ch in 1..=4 { assert_eq!(c.get16(ctl(FUNC_MIC_ARRAY, ENT_USER_FU1E, CTL_FU_VOLUME, ch)), Some(0x1e00)); }
    assert_eq!(c.get16(ctl(FUNC_JACK, ENT_USER_FU0F, CTL_FU_VOLUME, CH_L)), Some(0x1e00));
    // Playback step 87 of 87 is 0 dB, already the default: not written.
    assert!(!c.wrote(ctl(FUNC_AMP, ENT_USER_FU06, CTL_FU_VOLUME, CH_L)));
    // Headset boost step 1 = 0 dB, from the default 0xfe00.
    assert_eq!(c.get16(ctl(FUNC_JACK, ENT_PLATFORM_FU44, CTL_FU_CH_GAIN, CH_R)), Some(0x0000));
    // Mic switches on, but the mics stay muted until their stream powers up.
    for ch in 1..=4 { assert_eq!(c.regs[&ctl(FUNC_MIC_ARRAY, ENT_USER_FU1E, CTL_FU_MUTE, ch)], 1); }
}

#[test]
fn the_u_part_takes_its_own_branches() {
    // wf_id 1, hardware version 3 (VD).
    let rt = attached(0x13, false);
    assert_eq!((rt.wf_id, rt.hw_vid), (Some(WF_U), 3));
    let c = &rt.bus;
    assert_eq!(c.regs[&0x2f5c], 0x01);
    assert_eq!(c.regs[&0x2f52], 0x00);
    assert_eq!(c.regs[&0x2f54], 0x00);
    assert_eq!(c.get16(index(HDA_SDCA_FLOAT, CH_FLOAT_CTL5)), Some(0x0304));
    assert_eq!(c.get16(index(VENDOR_ANA_CTL, 0x20)), Some(0xffb7));
    assert_eq!(c.get16(index(CBJ_CTRL, CBJ_A0_GAT_CTRL1)), Some(0x2e05));
    assert_eq!(c.get16(0x5810100), Some(0x8006));
    // The U part's playback range is 0x7b steps; UCM's step 87 is -27 dB there.
    assert_eq!(rt.playback_max(), 0x7b);
    assert_eq!(c.get16(ctl(FUNC_AMP, ENT_USER_FU06, CTL_FU_VOLUME, CH_L)), Some(0xe500));
    // Version VB uses another CBJ value.
    let rt = attached(0x11, false);
    assert_eq!(rt.bus.get16(index(CBJ_CTRL, CBJ_A0_GAT_CTRL1)), Some(0x2205));
}

#[test]
fn presets_rerun_only_when_the_part_asks() {
    let mut rt = attached(0x00, false);
    rt.detach();
    rt.bus.status = 0;
    rt.bus.log.clear();
    rt.attach().unwrap();
    assert!(!rt.bus.wrote(ctl(FUNC_AMP, ENT0, CTL_FUNC_STATUS, 0)));
    assert!(!rt.bus.wrote(mbq(index(VENDOR_REG, VD_HIDDEN_CTRL))), "no second reset");
    rt.detach();
    rt.bus.status = FUNCTION_NEEDS_INITIALIZATION;
    rt.attach().unwrap();
    assert_eq!(rt.bus.writes_to(ctl(FUNC_AMP, ENT0, CTL_FUNC_STATUS, 0)), vec![FUNCTION_NEEDS_INITIALIZATION]);
}

#[test]
fn paths_power_up_like_dapm() {
    let mut rt = attached(0x00, false);
    rt.set_rate(Path::Speakers, 48_000, 2).unwrap();
    rt.bus.log.clear();
    rt.power_up(Path::Speakers).unwrap();
    let pde = ctl(FUNC_AMP, ENT_PDE41, CTL_REQ_POWER_STATE, 0);
    assert_eq!(rt.bus.log[0], (pde, 0));
    assert_eq!(&rt.bus.log[1..], &[
        (ctl(FUNC_AMP, ENT_USER_FU06, CTL_FU_MUTE, 1), 0), (ctl(FUNC_AMP, ENT_USER_FU06, CTL_FU_MUTE, 2), 0),
        (ctl(FUNC_AMP, ENT_PDE23, CTL_FU_MUTE, 1), 0), (ctl(FUNC_AMP, ENT_PDE23, CTL_FU_MUTE, 2), 0),
    ]);
    rt.power_down(Path::Speakers).unwrap();
    assert_eq!(*rt.bus.log.last().unwrap(), (pde, 3));
    // Mics: PDE 2A on, then the four channels unmuted (switches on from UCM).
    rt.bus.log.clear();
    rt.power_up(Path::Mics).unwrap();
    assert_eq!(rt.bus.log[0], (ctl(FUNC_MIC_ARRAY, ENT_PDE2A, CTL_REQ_POWER_STATE, 0), 0));
    for ch in 1..=4 { assert_eq!(rt.bus.regs[&ctl(FUNC_MIC_ARRAY, ENT_USER_FU1E, CTL_FU_MUTE, ch)], 0); }
    // Headphones wait 100 ms between power and unmute.
    let before = rt.bus.slept_us;
    rt.power_up(Path::Headphones).unwrap();
    assert_eq!(rt.bus.slept_us - before, 100_000);
    // Rates the DAIs do not list, and too many channels, are refused.
    assert_eq!(rt.bus.regs[&ctl(FUNC_AMP, ENT_CS31, CTL_SAMPLE_FREQ_INDEX, 0)], 0x09);
    assert_eq!(rt.set_rate(Path::Speakers, 32_000, 2), Err(Error::Unsupported));
    assert_eq!(rt.set_rate(Path::Speakers, 48_000, 4), Err(Error::Unsupported));
    assert!(rt.set_rate(Path::Mics, 48_000, 4).is_ok());
}

#[test]
fn gains_match_linux_formulas() {
    assert_eq!(dac_gain(0x57, 0x57), 0);
    assert_eq!(dac_gain(0, 0x57), 0xbec0); // -65.25 dB
    assert_eq!(adc_gain(0x3f, 0x3f), 0x1e00); // +30 dB
    assert_eq!(adc_gain(0, 0x3f), 0xeec0); // -17.25 dB
    assert_eq!((headset_boost(0), headset_boost(1), headset_boost(0x15)), (0x8000, 0, 0x2800));
    assert_eq!(Path::Mics.port(), 6);
    assert_eq!(button_bits(&[0x04, 0x00]), JACK_BTN_0);
    assert_eq!(button_bits(&[0x10, 0x80]), JACK_BTN_2 | JACK_BTN_1);
}

#[test]
fn a_u_part_reports_a_headset_and_a_button() {
    let mut rt = attached(0x10, true);
    rt.bus.regs.insert(0x58, 1); // SDCA_0: jack
    assert_eq!(rt.interrupt(true).unwrap(), Some(280));
    // Cleared by writing the flag back.
    assert!(rt.bus.writes_to(0x58).contains(&1));
    rt.bus.regs.insert(ctl(FUNC_JACK, ENT_GE49, CTL_DETECTED_MODE, 0), 0x05);
    let r = rt.jack_detect().unwrap().unwrap();
    assert_eq!(r, JackReport { state: JACK_HEADSET, release: false, button_check_ms: None });
    assert_eq!(rt.bus.regs[&ctl(FUNC_JACK, ENT_GE49, CTL_SELECTED_MODE, 0)], 0x05);
    // A button: SDCA_8, host owns the message, report id 0x11, button nibble 4.
    rt.bus.regs.insert(0x58, 0);
    rt.bus.regs.insert(0x59, 1);
    rt.bus.regs.insert(ctl(FUNC_HID, ENT_HID01, CTL_HIDTX_CURRENT_OWNER, 0), 0);
    rt.bus.regs.insert(ctl(FUNC_HID, ENT_HID01, CTL_HIDTX_MESSAGE_OFFSET, 0), 0);
    for (i, b) in [0x11u8, 0x04, 0x00].iter().enumerate() { rt.bus.regs.insert(BUF_ADDR_HID1 + i as u32, *b); }
    rt.interrupt(true).unwrap();
    let r = rt.jack_detect().unwrap().unwrap();
    assert_eq!(r, JackReport { state: JACK_HEADSET | JACK_BTN_0, release: true, button_check_ms: Some(200) });
    // The message buffer went back to the part.
    assert_eq!(rt.bus.regs[&ctl(FUNC_HID, ENT_HID01, CTL_HIDTX_CURRENT_OWNER, 0)], 1);
    // Unplugged: the button check clears the jack.
    rt.bus.regs.insert(ctl(FUNC_JACK, ENT_GE49, CTL_DETECTED_MODE, 0), 0);
    assert_eq!(rt.button_check().unwrap().state, 0);
}

#[test]
fn an_s_part_senses_impedance_before_reporting() {
    let mut rt = attached(0x00, true);
    rt.bus.set16(index(JD_CTRL, JD_1PIN_GAT_STA1), 1); // plugged
    rt.bus.set16(IMP_SEN_CTRL13, 0x7000); // a speaker-like load
    rt.bus.regs.insert(0x58, 1);
    assert_eq!(rt.interrupt(true).unwrap(), Some(280));
    rt.bus.log.clear();
    // First pass: impedance sensing only, nothing reported yet.
    assert_eq!(rt.jack_detect().unwrap(), None);
    let cbj = mbq(index(CBJ_CTRL, CBJ_A0_GAT_CTRL1));
    // Speaker load: 0x8c00 set, then bit 15 cleared (from the cached 0x2e03).
    assert_eq!(rt.bus.writes_to(cbj), vec![0xae, 0x2e]);
    // The codec's next interrupt (int_cnt 1) reads the detected mode.
    rt.bus.regs.insert(ctl(FUNC_JACK, ENT_GE49, CTL_DETECTED_MODE, 0), 0x03);
    rt.interrupt(true).unwrap();
    let r = rt.jack_detect().unwrap().unwrap();
    assert_eq!(r.state, JACK_HEADPHONE);
    // Unplugged: state resets and the empty jack is reported.
    rt.bus.set16(index(JD_CTRL, JD_1PIN_GAT_STA1), 0);
    rt.bus.regs.insert(ctl(FUNC_JACK, ENT_GE49, CTL_DETECTED_MODE, 0), 0);
    rt.interrupt(true).unwrap();
    assert_eq!(rt.jack_detect().unwrap().unwrap().state, 0);
}

#[test]
fn suspend_masks_the_jack_and_resume_unmasks_it() {
    let mut rt = attached(0x00, true);
    rt.suspend().unwrap();
    assert_eq!((rt.bus.regs[&0x5c], rt.bus.regs[&0x5d]), (0, 0));
    rt.bus.regs.insert(0x58, 1);
    assert_eq!(rt.interrupt(true).unwrap(), None);
    rt.resume().unwrap();
    assert_eq!((rt.bus.regs[&0x5c], rt.bus.regs[&0x5d]), (1, 1));
}

#[test]
fn a_reset_part_gets_its_mixer_back() {
    let mut rt = attached(0x10, true);
    rt.set_mics_boost([2; 4]).unwrap();
    // The part resets: its registers go back to power-on values.
    rt.detach();
    rt.bus.regs.retain(|a, _| *a == index(VENDOR_REG, JD_PRODUCT_NUM) || *a == mbq(index(VENDOR_REG, JD_PRODUCT_NUM)));
    rt.attach().unwrap();
    let c = &rt.bus;
    // UCM's routing, gains and volume and the later boost are all written back.
    assert_eq!(c.get16(index(HDA_SDCA_FLOAT, HDA_LEGACY_MUX_CTL0)), Some(0x00e4));
    assert_eq!(c.get16(ctl(FUNC_MIC_ARRAY, ENT_USER_FU1E, CTL_FU_VOLUME, 3)), Some(0x1e00));
    assert_eq!(c.get16(ctl(FUNC_AMP, ENT_USER_FU06, CTL_FU_VOLUME, CH_L)), Some(0xe500));
    assert_eq!(c.get16(ctl(FUNC_MIC_ARRAY, ENT_FU15, CTL_FU_CH_GAIN, 4)), Some(0x1400));
    // A mute still at its default (muted until the stream starts) is the part's
    // power-on value, so like Linux it is not rewritten.
    assert_eq!(c.regs.get(&ctl(FUNC_MIC_ARRAY, ENT_USER_FU1E, CTL_FU_MUTE, 1)), None);
}

#[test]
fn ucm_moves_capture_from_the_mics_to_the_headset() {
    let mut rt = attached(0x10, true);
    // UCM's priorities: the headset mic only while the jack reports a microphone.
    assert_eq!((Capture::Headset.priority(), Capture::Mic.priority()), (200, 100));
    assert_eq!(Capture::preferred(JACK_HEADSET), Capture::Headset);
    assert_eq!(Capture::preferred(JACK_HEADPHONE), Capture::Mic);
    assert_eq!(Capture::preferred(0), Capture::Mic);
    assert_eq!((Capture::Headset.path(), Capture::Headset.path().port()), (Path::HeadsetMic, 2));
    // The headset capture path: AIF1's rate on CS01 and CS11, PDE 12 on, FU 0F unmuted.
    rt.set_rate(Path::HeadsetMic, 48_000, 2).unwrap();
    for cs in [ENT_CS01, ENT_CS11] { assert_eq!(rt.bus.regs[&ctl(FUNC_JACK, cs, CTL_SAMPLE_FREQ_INDEX, 0)], 0x09); }
    rt.bus.log.clear();
    rt.ucm_capture(Capture::Mic, false).unwrap();
    rt.ucm_capture(Capture::Headset, true).unwrap();
    rt.power_up(Path::HeadsetMic).unwrap();
    let fu0f = |ch| ctl(FUNC_JACK, ENT_USER_FU0F, CTL_FU_MUTE, ch);
    let fu1e = |ch| ctl(FUNC_MIC_ARRAY, ENT_USER_FU1E, CTL_FU_MUTE, ch);
    // Mic's DisableSequence writes the four FU 1E mutes (muted), Headset's
    // EnableSequence the two FU 0F mutes (still muted by DAPM), then DAPM: PDE 12, FU 0F.
    assert_eq!(rt.bus.log, vec![
        (fu1e(1), 1), (fu1e(2), 1), (fu1e(3), 1), (fu1e(4), 1),
        (fu0f(CH_L), 1), (fu0f(CH_R), 1),
        (ctl(FUNC_JACK, ENT_PDE12, CTL_REQ_POWER_STATE, 0), 0),
        (fu0f(CH_L), 0), (fu0f(CH_R), 0),
    ]);
    // With the Mic device disabled, its path powers up muted.
    rt.power_up(Path::Mics).unwrap();
    for ch in 1..=4 { assert_eq!(rt.bus.regs[&fu1e(ch)], 1); }
    // Back to the mics: the headset's switch off mutes FU 0F at once, DAPM takes PDE 12 down.
    rt.ucm_capture(Capture::Headset, false).unwrap();
    rt.ucm_capture(Capture::Mic, true).unwrap();
    rt.power_down(Path::HeadsetMic).unwrap();
    assert_eq!((rt.bus.regs[&fu0f(CH_L)], rt.bus.regs[&fu0f(CH_R)]), (1, 1));
    for ch in 1..=4 { assert_eq!(rt.bus.regs[&fu1e(ch)], 0); }
    assert_eq!(rt.bus.regs[&ctl(FUNC_JACK, ENT_PDE12, CTL_REQ_POWER_STATE, 0)], 3);
}

#[test]
fn buttons_are_the_machine_drivers_keys() {
    // rt_sdca_btn_type nibble bits 0..3 → BTN_2, BTN_3, BTN_0, BTN_1, and the
    // SoundWire machine driver's keys for them.
    assert_eq!(keys(button_bits(&[0x04, 0x00])).collect::<Vec<_>>(), vec![Key::PlayPause]);
    assert_eq!(keys(button_bits(&[0x08, 0x00])).collect::<Vec<_>>(), vec![Key::VoiceCommand]);
    assert_eq!(keys(button_bits(&[0x00, 0x01])).collect::<Vec<_>>(), vec![Key::VolumeUp]);
    assert_eq!(keys(button_bits(&[0x20, 0x00])).collect::<Vec<_>>(), vec![Key::VolumeDown]);
    assert_eq!(keys(JACK_HEADSET).count(), 0);
}

#[test]
fn asleep_writes_wait_in_the_cache_and_resume_syncs_them() {
    let mut rt = attached(0x10, true);
    // Clock-stop sleep, nothing changed meanwhile: resume re-arms the jack and
    // writes nothing else (regcache_sync on clean maps).
    rt.suspend().unwrap();
    assert!(rt.asleep());
    rt.bus.log.clear();
    rt.resume().unwrap();
    assert_eq!(rt.bus.log, vec![(0x5c, 1), (0x5d, 1)]);
    assert!(!rt.asleep());
    // A volume change while asleep reaches only the cache.
    rt.suspend().unwrap();
    rt.bus.log.clear();
    assert!(rt.set_playback_volume(Path::Speakers, [0x40, 0x40]).unwrap());
    assert!(rt.bus.log.is_empty());
    let vol = ctl(FUNC_AMP, ENT_USER_FU06, CTL_FU_VOLUME, CH_L);
    // Resume: the 16-bit map is dirty and syncs every cached value, defaults
    // included (no reset was seen); the 8-bit map is clean and writes nothing.
    rt.resume().unwrap();
    let wrote = &rt.bus.log[2..];
    assert!(wrote.contains(&(mbq(vol), (dac_gain(0x40, 0x7b) >> 8) as u8)));
    assert!(wrote.contains(&(vol, dac_gain(0x40, 0x7b) as u8)));
    // FU 1E volume 4 is still at UCM's value; FU 15 gain 1 still at its default 0: both rewritten.
    let fu15 = ctl(FUNC_MIC_ARRAY, ENT_FU15, CTL_FU_CH_GAIN, 1);
    assert!(wrote.contains(&(fu15, 0)) && wrote.contains(&(mbq(fu15), 0)));
    assert!(!wrote.iter().any(|w| w.0 == ctl(FUNC_AMP, ENT_CS31, CTL_SAMPLE_FREQ_INDEX, 0)), "8-bit map was clean");
    // In address order, high byte first for each 16-bit value.
    let lows: Vec<u32> = wrote.iter().map(|w| w.0).filter(|a| a & (1 << 13) == 0).collect();
    assert!(lows.windows(2).all(|w| w[0] < w[1]));
    // Synced once: a second resume finds the maps clean.
    rt.bus.log.clear();
    rt.resume().unwrap();
    assert!(rt.bus.log.is_empty());
}

#[test]
fn a_power_off_sleep_reattaches_and_resume_leaves_the_masks_to_attach() {
    let mut rt = attached(0x10, true);
    rt.set_mics_boost([2; 4]).unwrap();
    rt.suspend().unwrap();
    // The manager is reset: the part loses its registers and attaches again.
    rt.bus_reset();
    rt.bus.regs.retain(|a, _| *a == index(VENDOR_REG, JD_PRODUCT_NUM) || *a == mbq(index(VENDOR_REG, JD_PRODUCT_NUM)));
    rt.bus.log.clear();
    rt.attach().unwrap();
    assert!(!rt.asleep(), "io_init leaves cache-only");
    assert_eq!(rt.bus.log[..2], [(0x5c, 1), (0x5d, 1)]);
    assert_eq!(rt.bus.get16(ctl(FUNC_MIC_ARRAY, ENT_FU15, CTL_FU_CH_GAIN, 4)), Some(0x1400));
    // resume: unattach_request set, so no mask writes of its own; maps already synced.
    rt.bus.log.clear();
    rt.resume().unwrap();
    assert!(rt.bus.log.is_empty());
    // Resume before the part is back is an error.
    let mut rt = attached(0x10, true);
    rt.suspend().unwrap();
    rt.bus_reset();
    assert_eq!(rt.resume(), Err(Error::Bus));
}

#[test]
fn second_sleep_without_bus_reset_still_rearms_jack_interrupts() {
    let mut rt = attached(0x10, true);
    // Sleep 1: power-off reset + re-attach + resume.
    rt.suspend().unwrap();
    rt.bus_reset();
    rt.attach().unwrap();
    rt.resume().unwrap();
    // Sleep 2: clock-stop sleep (no bus_reset, no attach).
    rt.suspend().unwrap();
    assert_eq!((rt.bus.regs[&0x5c], rt.bus.regs[&0x5d]), (0, 0));
    rt.resume().unwrap();
    assert_eq!((rt.bus.regs[&0x5c], rt.bus.regs[&0x5d]), (1, 1),
        "unattach_request from sleep 1 must not suppress IRQ re-arm on sleep 2");
}

#[test]
fn arithmetic_and_hid_bounds_never_panic_or_overflow() {
    // Clamped gains/boosts & short button slices must not panic.
    assert_eq!(dac_gain(0x100, 0x57), 0);
    assert_eq!(adc_gain(0x100, 0x3f), 0x1e00);
    assert_eq!(headset_boost(0x100), 0x2800);
    assert_eq!(button_bits(&[]), 0);
    assert_eq!(button_bits(&[0x04]), 0);
    assert_eq!(index(0x61, 0x0010_0005), 0x0610_0005);

    // Out-of-bounds HID message offset must not read past BUF_ADDR_HID2.
    let mut rt = attached(0x10, true);
    rt.bus.regs.insert(0x58, 1);
    rt.interrupt(true).unwrap();
    rt.bus.regs.insert(ctl(FUNC_JACK, ENT_GE49, CTL_DETECTED_MODE, 0), 0x05);
    rt.jack_detect().unwrap();

    rt.bus.regs.insert(0x58, 0);
    rt.bus.regs.insert(0x59, 1);
    rt.bus.regs.insert(ctl(FUNC_HID, ENT_HID01, CTL_HIDTX_CURRENT_OWNER, 0), 0);
    rt.bus.regs.insert(ctl(FUNC_HID, ENT_HID01, CTL_HIDTX_MESSAGE_OFFSET, 0), 0x20);
    rt.interrupt(true).unwrap();
    let r = rt.jack_detect().unwrap().unwrap();
    assert_eq!(r.state, JACK_HEADSET);
    assert_eq!(rt.bus.regs[&ctl(FUNC_HID, ENT_HID01, CTL_HIDTX_CURRENT_OWNER, 0)], 1);
    assert_eq!(rt.button_check(), Err(Error::Unreadable(BUF_ADDR_HID1 + 0x20)));
}

#[test]
fn attach_failure_in_ucm_boot_does_not_return_false_ok_on_retry() {
    struct FailOnceBus {
        inner: Codec,
        fail_at: Option<u32>,
    }
    impl Bus for FailOnceBus {
        fn read(&mut self, addr: u32) -> Result<u8, Error> {
            if self.fail_at == Some(addr) { self.fail_at = None; return Err(Error::Bus); }
            self.inner.read(addr)
        }
        fn write(&mut self, addr: u32, value: u8) -> Result<(), Error> {
            if self.fail_at == Some(addr) { self.fail_at = None; return Err(Error::Bus); }
            self.inner.write(addr, value)
        }
        fn delay_us(&mut self, us: u32) { self.inner.delay_us(us); }
    }

    for fail_addr in [
        ctl(FUNC_JACK, ENT_PLATFORM_FU44, CTL_FU_CH_GAIN, CH_L),
        ctl(FUNC_JACK, ENT_PLATFORM_FU44, CTL_FU_CH_GAIN, CH_R),
    ] {
        let bus = FailOnceBus {
            inner: Codec::new(0x10),
            // Fail during ucm_boot (headset boost write on CH_L or CH_R).
            fail_at: Some(fail_addr),
        };
        let mut rt = Rt721::new(bus, true);
        assert_eq!(rt.attach(), Err(Error::Bus));
        // Retry must actually write hardware (cache must not be poisoned by the failed write).
        rt.attach().unwrap();
        assert_eq!(rt.bus.inner.get16(ctl(FUNC_JACK, ENT_PLATFORM_FU44, CTL_FU_CH_GAIN, CH_L)), Some(0x0000));
        assert_eq!(rt.bus.inner.get16(ctl(FUNC_JACK, ENT_PLATFORM_FU44, CTL_FU_CH_GAIN, CH_R)), Some(0x0000));
    }
}

#[test]
fn impedance_sensing_bus_error_does_not_wedge_jack_detect() {
    struct ImpFailBus {
        inner: Codec,
        fail_imp: bool,
    }
    impl Bus for ImpFailBus {
        fn read(&mut self, addr: u32) -> Result<u8, Error> {
            if self.fail_imp && addr == IMP_SEN_CTRL13 { return Err(Error::Bus); }
            self.inner.read(addr)
        }
        fn write(&mut self, addr: u32, value: u8) -> Result<(), Error> {
            self.inner.write(addr, value)
        }
        fn delay_us(&mut self, us: u32) { self.inner.delay_us(us); }
    }

    let mut rt = Rt721::new(ImpFailBus { inner: Codec::new(0x00), fail_imp: true }, true);
    rt.attach().unwrap();
    rt.bus.inner.set16(index(JD_CTRL, JD_1PIN_GAT_STA1), 1);
    rt.bus.inner.regs.insert(0x58, 1);
    rt.interrupt(true).unwrap();
    assert_eq!(rt.jack_detect(), Err(Error::Bus));
    // Bus recovers: jack_detect must not be wedged with imp_sensing_ongoing = true.
    rt.bus.fail_imp = false;
    rt.bus.inner.set16(IMP_SEN_CTRL13, 0x2000);
    rt.bus.inner.regs.insert(0x58, 1);
    assert_eq!(rt.interrupt(true).unwrap(), Some(280));
    assert_eq!(rt.jack_detect().unwrap(), None);
    rt.bus.inner.regs.insert(ctl(FUNC_JACK, ENT_GE49, CTL_DETECTED_MODE, 0), 0x03);
    rt.interrupt(true).unwrap();
    assert_eq!(rt.jack_detect().unwrap().unwrap().state, JACK_HEADPHONE);
}

#[test]
fn dead_bus_all_ones_returns_error_not_false_ok() {
    struct DeadFfBus;
    impl Bus for DeadFfBus {
        fn read(&mut self, _addr: u32) -> Result<u8, Error> { Ok(0xff) }
        fn write(&mut self, _addr: u32, _value: u8) -> Result<(), Error> { Ok(()) }
        fn delay_us(&mut self, _us: u32) {}
    }
    let mut rt = Rt721::new(DeadFfBus, true);
    assert_eq!(rt.attach(), Err(Error::Bus));
    assert_eq!(rt.wf_id, None);
}

#[test]
fn pending_jack_stat1_is_preserved_across_superseded_interrupt() {
    let mut rt = attached(0x10, true);
    // Interrupt 1: jack plug (SDCA_0), pending 280 ms.
    rt.bus.regs.insert(0x58, 1);
    assert_eq!(rt.interrupt(true).unwrap(), Some(280));
    // Interrupt 2 arrives before jack_detect runs: button press only (SDCA_8, SDCA_0=0).
    rt.bus.regs.insert(0x58, 0);
    rt.bus.regs.insert(0x59, 1);
    rt.bus.regs.insert(ctl(FUNC_JACK, ENT_GE49, CTL_DETECTED_MODE, 0), 0x05);
    rt.bus.regs.insert(ctl(FUNC_HID, ENT_HID01, CTL_HIDTX_CURRENT_OWNER, 0), 0);
    rt.bus.regs.insert(ctl(FUNC_HID, ENT_HID01, CTL_HIDTX_MESSAGE_OFFSET, 0), 0);
    for (i, b) in [0x11u8, 0x04, 0x00].iter().enumerate() { rt.bus.regs.insert(BUF_ADDR_HID1 + i as u32, *b); }
    assert_eq!(rt.interrupt(true).unwrap(), Some(280));
    let r = rt.jack_detect().unwrap().unwrap();
    assert_eq!(r.state, JACK_HEADSET | JACK_BTN_0);
}
