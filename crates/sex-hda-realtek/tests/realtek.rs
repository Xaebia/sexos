// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Host tests: tables, fixup picking and chains, plans, LEDs and chip init
//! against a small codec model.

use sex_hda_realtek::chip::{self, HpInit, Init, Variant, Wake};
use sex_hda_realtek::coef::{verb, Codec};
use sex_hda_realtek::fixup::{self, How, Kind, Led};
use sex_hda_realtek::tables::{self, FIXUPS};
use sex_hda_realtek::{pick, Ids, Plan};
use std::collections::HashMap;

/// A codec model: coefficient words per (node, index), pin sense, pin controls
/// and a log of every verb written.
#[derive(Default)]
struct Model {
    index: HashMap<u8, u32>,
    coefs: HashMap<(u8, u32), u32>,
    sense: HashMap<u8, bool>,
    pinctl: HashMap<u8, u32>,
    log: Vec<(u8, u32, u32)>,
    slept: u32,
    /// Coefficient (node 0x58, index 0) reads left before the de-pop bit clears.
    depop_busy: u32,
}

impl Codec for Model {
    fn verb(&mut self, nid: u8, v: u32, p: u32) -> Option<u32> {
        match v {
            verb::SET_COEF_INDEX => { self.index.insert(nid, p); }
            verb::SET_PROC_COEF => {
                let i = self.index[&nid];
                self.coefs.insert((nid, i), p);
            }
            verb::GET_PROC_COEF => {
                let i = self.index[&nid];
                let mut v = *self.coefs.get(&(nid, i)).unwrap_or(&0);
                if (nid, i) == (0x58, 0) && v & 0x8000 != 0 {
                    if self.depop_busy == 0 { v &= !0x8000; self.coefs.insert((nid, i), v); } else { self.depop_busy -= 1; }
                }
                return Some(v);
            }
            verb::GET_PIN_SENSE => return Some(if *self.sense.get(&nid).unwrap_or(&false) { 1 << 31 } else { 0 }),
            verb::GET_PIN_WIDGET_CONTROL => return Some(*self.pinctl.get(&nid).unwrap_or(&0)),
            verb::SET_PIN_WIDGET_CONTROL => { self.pinctl.insert(nid, p); }
            _ => {}
        }
        self.log.push((nid, v, p));
        Some(0)
    }
    fn delay_ms(&mut self, ms: u32) { self.slept += ms; }
}

fn fixup_id(name: &str) -> u16 { FIXUPS.iter().position(|f| f.name == name).expect(name) as u16 }

#[test]
fn tables_are_whole_and_consistent() {
    assert_eq!(tables::LINUX_COMMIT.len(), 40);
    assert_eq!(FIXUPS.len(), 387);
    assert_eq!(tables::QUIRKS.len(), 1280);
    assert_eq!(tables::VENDOR_QUIRKS.len(), 6);
    assert_eq!(tables::PIN_QUIRKS.len(), 91);
    assert_eq!(tables::FALLBACK_PIN_QUIRKS.len(), 8);
    for f in FIXUPS.iter() {
        if let Some(c) = f.chain { assert!((c as usize) < FIXUPS.len(), "{}", f.name); }
        if f.before { assert!(f.chain.is_some(), "{}", f.name); }
    }
    for q in tables::QUIRKS.iter().chain(tables::VENDOR_QUIRKS.iter()) {
        assert!((q.fixup as usize) < FIXUPS.len());
        assert!(q.subvendor != 0);
    }
    // Every chain ends (Linux stops at depth 10; none of the real chains needs it).
    for id in 0..FIXUPS.len() as u16 {
        let mut n = 0;
        fixup::walk(id, &mut |_| n += 1);
        assert!(n >= 1 && n <= 10, "{} walks {}", FIXUPS[id as usize].name, n);
    }
}

#[test]
fn hp_omen_gets_its_coefficient_mute_led() {
    // SND_PCI_QUIRK(0x103c, 0x878a, "HP OMEN 15t-ek000", ALC245_FIXUP_HP_MUTE_LED_COEFBIT)
    let ids = Ids { vendor_id: 0x10ec0245, pci_ssid: (0x103c, 0x878a), codec_ssid: 0x103c_878a };
    let p = pick(&ids, &[]).unwrap();
    assert_eq!(p.how, How::PciSsid);
    assert_eq!(p.fixup_name(), "ALC245_FIXUP_HP_MUTE_LED_COEFBIT");
    let plan = Plan::new(Some(p));
    assert_eq!(plan.mute_led, Some(Led::Coef { idx: 0x0b, mask: 3 << 2, on: 2 << 2, off: 1 << 2 }));
    assert!(!plan.mute_polarity);
    assert!(plan.not_carried.iter().all(|f| f.is_none()));

    let mut m = Model::default();
    m.coefs.insert((0x20, 0x0b), 0xffff);
    let mut gpio = 0;
    plan.set_mute_led(&mut m, 1, &mut gpio, true);
    assert_eq!(m.coefs[&(0x20, 0x0b)], 0xfffb); // bits 3:2 = 10
    plan.set_mute_led(&mut m, 1, &mut gpio, false);
    assert_eq!(m.coefs[&(0x20, 0x0b)], 0xfff7); // bits 3:2 = 01
}

#[test]
fn codec_only_rows_ignore_the_pci_id() {
    // HDA_CODEC_QUIRK(0x103c, 0x8486, "HP Pavilion x360", ...) matches the codec's
    // own subsystem id only.
    let row = tables::QUIRKS.iter().find(|q| q.subvendor == 0x103c && q.subdevice == 0x8486).unwrap();
    assert!(row.codec_ssid);
    let by_pci = Ids { vendor_id: 0x10ec0295, pci_ssid: (0x103c, 0x8486), codec_ssid: 0x1234_5678 };
    assert!(pick(&by_pci, &[]).map_or(true, |p| p.fixup != row.fixup || p.how == How::Vendor));
    let by_codec = Ids { vendor_id: 0x10ec0295, pci_ssid: (0x103c, 0x1111), codec_ssid: 0x103c_8486 };
    let p = pick(&by_codec, &[]).unwrap();
    assert_eq!((p.fixup, p.how), (row.fixup, How::CodecSsid));
}

#[test]
fn no_pci_id_falls_back_to_the_codec_id() {
    let ids = Ids { vendor_id: 0x10ec0245, pci_ssid: (0, 0), codec_ssid: 0x103c_878a };
    let p = pick(&ids, &[]).unwrap();
    assert_eq!((p.fixup_name(), p.how), ("ALC245_FIXUP_HP_MUTE_LED_COEFBIT", How::CodecSsid));
}

#[test]
fn dell_alc289_with_no_jack_mic_pins_takes_the_fallback() {
    // alc269_fallback_pin_fixup_tbl: ALC289 + Dell + pins 0x19 and 0x1b not connected.
    let ids = Ids { vendor_id: 0x10ec0289, pci_ssid: (0x1028, 0xffff), codec_ssid: 0x1028_ffff };
    let pins = [(0x12, 0x90a60130), (0x14, 0x90170110), (0x19, 0x411111f0), (0x1b, 0x411111f0), (0x21, 0x04211020)];
    let p = pick(&ids, &pins).unwrap();
    assert_eq!((p.fixup_name(), p.how), ("ALC269_FIXUP_DELL4_MIC_NO_PRESENCE", How::PinFallback));
    let plan = Plan::new(Some(p));
    assert_eq!(plan.pins(), &[(0x19, 0x01a1913c), (0x1b, 0x01a1913d)]);
    assert!(plan.headset_mode);
    let mut m = Model::default();
    plan.apply_pre_probe(&mut m);
    assert_eq!(&m.log[..4], &[(0x19, 0x71c, 0x3c), (0x19, 0x71d, 0x91), (0x19, 0x71e, 0xa1), (0x19, 0x71f, 0x01)]);
}

#[test]
fn alienware_m17_r3_routes_the_second_speaker_to_dac1() {
    let ids = Ids { vendor_id: 0x10ec0289, pci_ssid: (0x1028, 0x09d1), codec_ssid: 0x1028_09d1 };
    let p = pick(&ids, &[]).unwrap();
    assert_eq!(p.name, "Alienware m17 R3");
    let plan = Plan::new(Some(p));
    assert_eq!(plan.conn(0x17), Some(&[0x02u8][..]));
}

#[test]
fn unknown_hp_falls_back_to_the_vendor_row() {
    let ids = Ids { vendor_id: 0x10ec0236, pci_ssid: (0x103c, 0xfff0), codec_ssid: 0x103c_fff0 };
    // Pins no HP row lists. (With no pins at all every pin row matches, as in Linux.)
    let pins = [(0x12, 0x9aa60120), (0x14, 0x9a170110), (0x21, 0x0a21101f)];
    let p = pick(&ids, &pins).unwrap();
    assert_eq!((p.fixup_name(), p.how), ("ALC269_FIXUP_HP_MUTE_LED", How::Vendor));
    // alc269_fixup_hp_mute_led reads the BIOS's hint string; not carried, and named.
    let plan = Plan::new(Some(p));
    assert!(plan.not_carried.iter().flatten().any(|f| f.name() == "alc269_fixup_hp_mute_led"));
}

#[test]
fn tx300_row_is_dropped_on_alc294() {
    let ids = Ids { vendor_id: 0x10ec0294, pci_ssid: (0x1043, 0x103f), codec_ssid: 0x1043_103f };
    let p = pick(&ids, &[]);
    assert!(p.map_or(true, |p| p.fixup_name() != "ALC282_FIXUP_ASUS_TX300"));
    let other = Ids { vendor_id: 0x10ec0282, ..ids };
    assert_eq!(pick(&other, &[]).unwrap().fixup_name(), "ALC282_FIXUP_ASUS_TX300");
}

#[test]
fn chains_run_in_linux_order() {
    // ALC269_FIXUP_ASUS_N7601ZM (verbs) chains to ALC269_FIXUP_ASUS_N7601ZM_PINS.
    let mut seen = vec![];
    fixup::walk(fixup_id("ALC269_FIXUP_ASUS_N7601ZM"), &mut |f| seen.push(f.name));
    assert_eq!(seen, ["ALC269_FIXUP_ASUS_N7601ZM", "ALC269_FIXUP_ASUS_N7601ZM_PINS"]);
    // A chained_before fixup runs its chain first, then stops.
    if let Some((i, f)) = FIXUPS.iter().enumerate().find(|(_, f)| f.before) {
        let mut seen = vec![];
        fixup::walk(i as u16, &mut |x| seen.push(x.name));
        assert_eq!(seen.last(), Some(&f.name));
        assert_eq!(seen[0], FIXUPS[f.chain.unwrap() as usize].name);
    }
}

#[test]
fn verbs_and_pinctls_apply_at_probe() {
    let id = fixup_id("ALC269_FIXUP_ASUS_N7601ZM");
    let plan = Plan::new(Some(fixup::Pick { fixup: id, how: How::PciSsid, name: "test" }));
    assert_eq!(plan.pins().len(), 3);
    let mut m = Model::default();
    plan.apply_probe(&mut m);
    assert_eq!(m.coefs[&(0x20, 0x62)], 0xa007);
    assert_eq!(m.coefs[&(0x20, 0x10)], 0x8420);
    assert_eq!(m.coefs[&(0x20, 0x0f)], 0x7774);
    let sony = Plan::new(Some(fixup::Pick { fixup: fixup_id("ALC269_FIXUP_SONY_VAIO"), how: How::Vendor, name: "t" }));
    let mut m = Model::default();
    sony.apply_probe(&mut m);
    assert_eq!(m.pinctl[&0x19], 0x22); // PIN_VREFGRD
}

#[test]
fn gpio_leds_follow_linux_polarity() {
    // alc285_fixup_hp_gpio_led: mute 0x04, mic 0x01, both lit = GPIO high.
    let mut plan = Plan::empty();
    let f = FIXUPS.iter().find(|f| matches!(f.kind, Kind::Func(tables::Func::alc285_fixup_hp_gpio_led))).unwrap();
    plan = { let mut p = plan; p.pick = Some(fixup::Pick { fixup: fixup_id(f.name), how: How::PciSsid, name: "t" }); Plan::new(p.pick) };
    assert_eq!((plan.gpio_mask, plan.gpio_dir, plan.gpio_data), (0x05, 0x05, 0x05));
    let mut m = Model::default();
    let mut data = 0u8;
    plan.set_mute_led(&mut m, 1, &mut data, true);
    assert_eq!(data, 0x04);
    plan.set_mic_led(&mut m, 1, &mut data, true);
    assert_eq!(data, 0x05);
    plan.set_mute_led(&mut m, 1, &mut data, false);
    assert_eq!(data, 0x01);
    assert_eq!(m.log.last(), Some(&(1, verb::SET_GPIO_DATA, 0x01)));
    // alc245_fixup_hp_gpio_led: mic LED inverted (polarity 1): lit = GPIO low.
    let f = FIXUPS.iter().position(|f| matches!(f.kind, Kind::Func(tables::Func::alc245_fixup_hp_gpio_led))).unwrap();
    let p = Plan::new(Some(fixup::Pick { fixup: f as u16, how: How::PciSsid, name: "t" }));
    let mut data = 0x04u8;
    p.set_mic_led(&mut m, 1, &mut data, true);
    assert_eq!(data, 0x00);
}

#[test]
fn vref_led_keeps_the_pin_direction_bits() {
    let f = FIXUPS.iter().position(|f| matches!(f.kind, Kind::Func(tables::Func::alc269_fixup_hp_mute_led_mic1))).unwrap();
    let p = Plan::new(Some(fixup::Pick { fixup: f as u16, how: How::PciSsid, name: "t" }));
    let mut m = Model::default();
    m.pinctl.insert(0x18, 0x24);
    let mut d = 0;
    p.set_mute_led(&mut m, 1, &mut d, false);
    assert_eq!(m.pinctl[&0x18], 0x20);
    p.set_mute_led(&mut m, 1, &mut d, true);
    assert_eq!(m.pinctl[&0x18], 0x24);
}

#[test]
fn external_amp_laptops_are_named() {
    let ids = Ids { vendor_id: 0x10ec0245, pci_ssid: (0x103c, 0x898e), codec_ssid: 0x103c_898e };
    let plan = Plan::new(pick(&ids, &[]));
    assert_eq!(plan.external_amp, Some("CS35L41"));
}

#[test]
fn coverage_of_carried_functions() {
    // How many table rows end in a plan with nothing left out: a number to grow.
    let mut whole = 0;
    let rows = tables::QUIRKS.len();
    for q in tables::QUIRKS.iter() {
        let p = Plan::new(Some(fixup::Pick { fixup: q.fixup, how: How::PciSsid, name: q.name }));
        if p.not_carried.iter().all(|f| f.is_none()) && !p.overflow { whole += 1; }
    }
    println!("rows fully carried: {whole} of {rows}");
    assert!(whole * 2 > rows, "{whole} of {rows}");
}

#[test]
fn variants_and_init_hooks() {
    assert_eq!(Variant::of(0x10ec0245, 0x0010), Some(Variant::Alc245));
    assert_eq!(Variant::of(0x10ec0285, 0x0000), Some(Variant::Alc215));
    assert_eq!(Variant::of(0x10ec0287, 0), Some(Variant::Alc287));
    assert_eq!(Variant::of(0x10ec0294, 0), Some(Variant::Alc294));
    assert_eq!(Variant::of(0x10ec0662, 0), None);
    assert_eq!(Variant::Alc245.init(), Init::Alc225);
    assert_eq!(Variant::Alc294.init(), Init::Alc294);
    assert!(sex_hda_realtek::is_alc269_family(0x10ec0289));
}

#[test]
fn pre_init_matches_alc_fill_eapd_coef() {
    let mut m = Model::default();
    m.coefs.insert((0x20, 0x10), 0xffff);
    chip::pre_init(&mut m, 0x10ec0287, 0);
    assert_eq!(m.coefs[&(0x20, 0x10)], 0xfdff);
    assert_eq!(m.coefs[&(0x20, 0x08)], 0x4ab7);

    let mut m = Model::default();
    m.coefs.insert((0x20, 0x10), 0xffff);
    m.coefs.insert((0x20, 0x6b), 0x0000);
    chip::pre_init(&mut m, 0x10ec0294, 0);
    assert_eq!(m.coefs[&(0x20, 0x10)], 0x7fff);
    assert_eq!(m.coefs[&(0x20, 0x6b)], 0x0018);

    let mut m = Model::default();
    m.coefs.insert((0x20, 0x36), 0xffff);
    m.coefs.insert((0x20, 0x10), 0xffff);
    chip::pre_init(&mut m, 0x10ec0285, 0);
    assert_eq!(m.coefs[&(0x20, 0x36)], 0xdfff);
    assert_eq!(m.coefs[&(0x20, 0x10)], 0xfdff);
}

#[test]
fn alc285_hp_init_restores_what_it_saved() {
    let mut m = Model::default();
    m.coefs.insert((0x20, 0x38), 0x0013);
    m.coefs.insert((0x20, 0x0d), 0x0110);
    m.coefs.insert((0x20, 0x36), 0x6000);
    m.depop_busy = 3;
    let mut hp = HpInit::default();
    chip::init(&mut m, Variant::Alc215, 0x21, &mut hp, Wake::Boot);
    assert!(hp.done);
    assert_eq!(m.coefs[&(0x20, 0x38)], 0x0013);
    assert_eq!(m.coefs[&(0x20, 0x0d)], 0x0110);
    assert_eq!(m.coefs[&(0x20, 0x36)], 0x6000);
    assert_eq!(m.coefs[&(0x20, 0x4a)] & 1 << 15, 0);
    assert_eq!(m.coefs[&(0x20, 0x67)], 0x0000);
    assert!(m.slept >= 130 + 10 + 3 * 50 + 50 + 30);
    // A second init (not a resume) skips the de-pop procedure.
    let before = m.log.len();
    chip::init(&mut m, Variant::Alc215, 0x21, &mut hp, Wake::Again);
    assert!(m.log[before..].iter().all(|&(n, _, _)| n != 0x58));
}

#[test]
fn alc225_init_brings_up_a_plugged_headphone() {
    let mut m = Model::default();
    m.sense.insert(0x21, true);
    let mut hp = HpInit { done: true };
    chip::init(&mut m, Variant::Alc245, 0x21, &mut hp, Wake::Again);
    assert_eq!(m.pinctl[&0x21], 0x40);
    assert!(m.log.contains(&(0x21, verb::SET_AMP_GAIN_MUTE, 0xb000)));
    assert_eq!(m.coefs[&(0x57, 0x04)] & 7, 4);
}

#[test]
fn alc294_init_runs_depop_once() {
    let mut m = Model::default();
    let mut hp = HpInit::default();
    chip::init(&mut m, Variant::Alc294, 0x21, &mut hp, Wake::Boot);
    assert_eq!(m.coefs[&(0x20, 0x6f)] & 0xf, 0xb);
    assert!(hp.done);
}

/// Codec bus mock that simulates a dead/unresponsive codec (`None` or `u32::MAX`)
/// or selective verb failure on `SET_COEF_INDEX` / `SET_GPIO_DATA` / `GET_PIN_WIDGET_CONTROL`.
struct FaultCodec {
    dead_val: Option<u32>,
    fail_verb: Option<u32>,
    log: Vec<(u8, u32, u32)>,
    slept: u32,
}

impl FaultCodec {
    fn dead(val: Option<u32>) -> Self {
        Self { dead_val: val, fail_verb: None, log: vec![], slept: 0 }
    }
    fn failing(verb: u32) -> Self {
        Self { dead_val: Some(0), fail_verb: Some(verb), log: vec![], slept: 0 }
    }
}

impl Codec for FaultCodec {
    fn verb(&mut self, nid: u8, v: u32, p: u32) -> Option<u32> {
        self.log.push((nid, v, p));
        if self.fail_verb == Some(v) { return None; }
        self.dead_val
    }
    fn delay_ms(&mut self, ms: u32) { self.slept += ms; }
}

#[test]
fn dead_codec_u32_max_and_none_do_not_corrupt_or_hang() {
    // 1. u32::MAX must not count as jack present, valid coef, or valid SSID.
    for resp in [None, Some(u32::MAX)] {
        let mut c = FaultCodec::dead(resp);
        assert!(!c.jack_present(0x21));
        assert_eq!(c.coef(0x0b), None);
        assert_eq!(chip::codec_ssid(&mut c, 0x01), 0);

        let mut hp = HpInit::default();
        chip::init(&mut c, Variant::Alc215, 0x21, &mut hp, Wake::Boot);
        assert!(!hp.done, "dead codec must not mark hp_init done");
        assert!(c.slept <= 30, "dead codec must not sleep through depop delays, slept={}", c.slept);

        let mut c294 = FaultCodec::dead(resp);
        let mut hp294 = HpInit::default();
        chip::init(&mut c294, Variant::Alc294, 0x21, &mut hp294, Wake::Boot);
        assert!(!hp294.done);
        assert!(c294.slept <= 30);
    }

    // 2. Failed SET_COEF_INDEX must not write SET_PROC_COEF to a stale index.
    let mut c = FaultCodec::failing(verb::SET_COEF_INDEX);
    c.write_coef(0x10, 0x1234);
    assert_eq!(c.coef(0x10), None);
    assert!(!c.log.iter().any(|&(_, v, _)| v == verb::SET_PROC_COEF || v == verb::GET_PROC_COEF));

    // 3. Failed SET_PIN_WIDGET_CONTROL / GET_PIN_WIDGET_CONTROL must not clobber VREF or GPIO shadow state.
    let f_gpio = FIXUPS.iter().position(|f| matches!(f.kind, Kind::Func(tables::Func::alc285_fixup_hp_gpio_led))).unwrap();
    let plan_gpio = Plan::new(Some(fixup::Pick { fixup: f_gpio as u16, how: How::PciSsid, name: "t" }));
    let mut c_gpio = FaultCodec::failing(verb::SET_GPIO_DATA);
    let mut gpio_data = 0u8;
    plan_gpio.set_mute_led(&mut c_gpio, 1, &mut gpio_data, true);
    assert_eq!(gpio_data, 0, "gpio_data must stay unchanged when SET_GPIO_DATA fails");

    let f_vref = FIXUPS.iter().position(|f| matches!(f.kind, Kind::Func(tables::Func::alc269_fixup_hp_mute_led_mic1))).unwrap();
    let plan_vref = Plan::new(Some(fixup::Pick { fixup: f_vref as u16, how: How::PciSsid, name: "t" }));
    for resp in [None, Some(u32::MAX)] {
        let mut c_vref = FaultCodec::dead(resp);
        let mut d = 0;
        plan_vref.set_mute_led(&mut c_vref, 1, &mut d, true);
        assert!(!c_vref.log.iter().any(|&(_, v, _)| v == verb::SET_PIN_WIDGET_CONTROL),
            "VREF LED must not clobber pin direction when GET_PIN_WIDGET_CONTROL fails");
    }
}

#[test]
fn out_of_bounds_fixup_and_manual_plan_never_panic() {
    let bad = fixup::Pick { fixup: u16::MAX, how: How::PciSsid, name: "bad" };
    assert_eq!(bad.fixup_name(), "unknown");
    let mut walked = 0;
    fixup::walk(u16::MAX, &mut |_| walked += 1);
    assert_eq!(walked, 0);
    let plan = Plan::new(Some(bad));
    assert!(plan.overflow);

    // Manually over-sized counts must clamp cleanly instead of panicking.
    let mut manual = Plan::empty();
    manual.pin_count = 999;
    manual.verb_count = 999;
    manual.pinctl_count = 999;
    manual.conn_count = 999;
    manual.conns[0] = (0x17, [1, 2, 3, 4], 99);
    assert_eq!(manual.pins().len(), 24);
    assert_eq!(manual.verbs().len(), 64);
    assert_eq!(manual.pinctls().len(), 24);
    assert_eq!(manual.conn(0x17), Some(&[1u8, 2, 3, 4][..]));
}

#[test]
fn port_connectivity_not_connected_ignores_location_upper_bits() {
    // 0x5111_11f0 has Port Connectivity = 01 (not connected, bits 31:30) and
    // Location bits 29:28 = 01 (non-zero upper nibble). Must match 0x4000_0000.
    let ids = Ids { vendor_id: 0x10ec0289, pci_ssid: (0x1028, 0xffff), codec_ssid: 0x1028_ffff };
    let pins = [(0x12, 0x90a60130), (0x14, 0x90170110), (0x19, 0x511111f0), (0x1b, 0x511111f0), (0x21, 0x04211020)];
    let p = pick(&ids, &pins).unwrap();
    assert_eq!((p.fixup_name(), p.how), ("ALC269_FIXUP_DELL4_MIC_NO_PRESENCE", How::PinFallback));
}

#[test]
fn apply_probe_skips_proc_coef_when_set_coef_index_fails() {
    struct FailFirstIndex {
        inner: Model,
        failed_once: bool,
    }
    impl Codec for FailFirstIndex {
        fn verb(&mut self, nid: u8, v: u32, p: u32) -> Option<u32> {
            if v == verb::SET_COEF_INDEX && !self.failed_once {
                self.failed_once = true;
                self.inner.log.push((nid, v, p));
                return None;
            }
            self.inner.verb(nid, v, p)
        }
        fn delay_ms(&mut self, ms: u32) { self.inner.delay_ms(ms); }
    }

    let id = fixup_id("ALC269_FIXUP_ASUS_N7601ZM");
    let plan = Plan::new(Some(fixup::Pick { fixup: id, how: How::PciSsid, name: "test" }));
    let mut m = FailFirstIndex { inner: Model::default(), failed_once: false };
    m.inner.index.insert(0x20, 0x99);
    m.inner.coefs.insert((0x20, 0x99), 0xbeef);
    plan.apply_probe(&mut m);
    // First SET_COEF_INDEX (0x62) failed, so 0xa007 must NOT clobber stale index 0x99;
    // later SET_COEF_INDEX (0x10, 0x0f) succeeded, so their SET_PROC_COEF writes apply.
    assert_eq!(m.inner.coefs[&(0x20, 0x99)], 0xbeef);
    assert!(!m.inner.coefs.contains_key(&(0x20, 0x62)));
    assert_eq!(m.inner.coefs[&(0x20, 0x10)], 0x8420);
    assert_eq!(m.inner.coefs[&(0x20, 0x0f)], 0x7774);
}

#[test]
fn failed_resume_depop_clears_hp_done() {
    let mut hp225 = HpInit { done: true };
    let mut dead225 = FaultCodec::dead(None);
    chip::init(&mut dead225, Variant::Alc215, 0x21, &mut hp225, Wake::ResumeS3);
    assert!(!hp225.done, "failed S3 resume depop must clear hp.done for Alc225");

    let mut hp294 = HpInit { done: true };
    let mut dead294 = FaultCodec::dead(Some(u32::MAX));
    chip::init(&mut dead294, Variant::Alc294, 0x21, &mut hp294, Wake::ResumeS4);
    assert!(!hp294.done, "failed S4 resume depop must clear hp.done for Alc294");
}
