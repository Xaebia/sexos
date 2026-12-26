// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Chip variants, the probe-time coefficient fixes and the headphone init sequences.
//!
//! Sources (Linux, see `tables::LINUX_COMMIT`): alc269.c alc269_probe (variants and
//! init hooks), realtek.c alc_fill_eapd_coef, alc269.c alc285_hp_init,
//! alc294_hp_init, alc225_init, alc294_init, alc_default_init.

use crate::coef::{pinctl, verb, Codec};

/// The variants alc269.c tells apart (ALC269_TYPE_*). Only those whose init this
/// crate carries out get their own `Init`; the rest still get the EAPD fix and the
/// fixup tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    Alc269, Alc280, Alc282, Alc283, Alc284, Alc293, Alc286, Alc298, Alc255, Alc256,
    Alc257, Alc215, Alc225, Alc245, Alc287, Alc294, Alc300, Alc623, Alc700, Other,
}

/// What runs at every codec init (Linux's spec->init_hook).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Init {
    /// alc225_init: ALC215/225/245/285/287/289/295/299.
    Alc225,
    /// alc294_init: ALC234/274/294 and ALC700/701/703/711.
    Alc294,
    /// alc_default_init.
    Default,
    /// An init hook Linux has that we do not carry out yet (name for the log).
    NotCarried(&'static str),
}

impl Variant {
    /// The variant of codec `vendor_id`, given coefficient 0 (`coef0`, read once at
    /// probe). None: not an ALC269-family codec.
    pub fn of(vendor_id: u32, coef0: u32) -> Option<Variant> {
        use Variant::*;
        Some(match vendor_id {
            0x10ec0269 => Alc269,
            0x10ec0221 | 0x10ec0231 | 0x10ec0270 | 0x10ec0275 | 0x10ec0276 => Other,
            0x10ec0280 | 0x10ec0290 => Alc280,
            0x10ec0282 => Alc282,
            0x10ec0233 | 0x10ec0283 => Alc283,
            0x10ec0284 | 0x10ec0292 => Alc284,
            0x10ec0293 => Alc293,
            0x10ec0286 | 0x10ec0288 => Alc286,
            0x10ec0298 => Alc298,
            0x10ec0235 | 0x10ec0255 => Alc255,
            0x10ec0230 | 0x10ec0236 | 0x10ec0256 | 0x19e58326 => Alc256,
            0x10ec0257 => Alc257,
            // Coefficient 0 bit 4 tells ALC245 from ALC215 on these four ids.
            0x10ec0215 | 0x10ec0245 | 0x10ec0285 | 0x10ec0289 => {
                if coef0 & 0x0010 != 0 { Alc245 } else { Alc215 }
            }
            0x10ec0225 | 0x10ec0295 | 0x10ec0299 => Alc225,
            0x10ec0287 => Alc287,
            0x10ec0234 | 0x10ec0274 | 0x10ec0294 => Alc294,
            0x10ec0300 => Alc300,
            0x10ec0222 | 0x10ec0623 => Alc623,
            0x10ec0700 | 0x10ec0701 | 0x10ec0703 | 0x10ec0711 => Alc700,
            _ => return None,
        })
    }

    /// The init hook alc269_probe picks for this variant.
    pub fn init(self) -> Init {
        use Variant::*;
        match self {
            Alc215 | Alc245 | Alc225 | Alc287 => Init::Alc225,
            Alc294 | Alc700 => Init::Alc294,
            Alc269 => Init::NotCarried("alc269_fill_coef"),
            Alc282 => Init::NotCarried("alc282_init"),
            Alc283 => Init::NotCarried("alc283_init"),
            Alc255 | Alc256 | Alc257 => Init::NotCarried("alc256_init"),
            Alc623 => Init::NotCarried("alc222_init"),
            Alc280 | Alc284 | Alc293 | Alc286 | Alc298 | Alc300 | Other => Init::Default,
        }
    }
}

/// The chip name for logs: "ALC245" and so on, from the low 16 bits of the id.
pub fn name(vendor_id: u32) -> (&'static str, u32) {
    match vendor_id >> 16 {
        0x10ec => ("ALC", vendor_id & 0xffff),
        0x19e5 => ("HW", vendor_id & 0xffff),
        _ => ("codec", vendor_id),
    }
}

/// Probe-time coefficient writes: alc_fill_eapd_coef (EAPD under verb control,
/// so the EAPD verb Bell sends actually switches the speaker amp) plus the extra
/// writes alc269_probe makes for ALC2x4 and ALC700.
pub fn pre_init(c: &mut impl Codec, vendor_id: u32, coef0: u32) {
    match vendor_id {
        0x10ec0269 => match coef0 & 0x00f0 {
            0x0010 => c.update_coef(0xd, 0, 1 << 14),
            0x0020 => c.update_coef(0x4, 1 << 15, 0),
            0x0030 => c.update_coef(0x10, 1 << 9, 0),
            _ => {}
        },
        0x10ec0280 | 0x10ec0284 | 0x10ec0290 | 0x10ec0292 => c.update_coef(0x4, 1 << 15, 0),
        0x10ec0225 | 0x10ec0295 | 0x10ec0299 => {
            c.update_coef(0x67, 0xf000, 0x3000);
            c.update_coef(0x36, 1 << 13, 0);
            c.update_coef(0x10, 1 << 9, 0);
        }
        0x10ec0215 | 0x10ec0236 | 0x10ec0245 | 0x10ec0256 | 0x10ec0257 | 0x10ec0285 | 0x10ec0289 => {
            c.update_coef(0x36, 1 << 13, 0);
            c.update_coef(0x10, 1 << 9, 0);
        }
        0x10ec0230 | 0x10ec0233 | 0x10ec0235 | 0x10ec0255 | 0x19e58326 | 0x10ec0282 | 0x10ec0283
        | 0x10ec0286 | 0x10ec0288 | 0x10ec0298 | 0x10ec0300 => c.update_coef(0x10, 1 << 9, 0),
        0x10ec0275 => c.update_coef(0xe, 0, 1 << 0),
        0x10ec0287 => {
            c.update_coef(0x10, 1 << 9, 0);
            c.write_coef(0x8, 0x4ab7);
        }
        0x10ec0293 => c.update_coef(0xa, 1 << 13, 0),
        0x10ec0234 | 0x10ec0274 => {
            c.write_coef(0x6e, 0x0c25);
            c.update_coef(0x10, 1 << 15, 0);
        }
        0x10ec0294 | 0x10ec0700 | 0x10ec0701 | 0x10ec0703 | 0x10ec0711 => c.update_coef(0x10, 1 << 15, 0),
        0x10ec0222 | 0x10ec0623 => c.update_coef(0x19, 1 << 13, 0),
        _ => {}
    }
    // alc269_probe, after picking the variant (it runs before alc_pre_init).
    match vendor_id {
        // UAJ mic Vref control by verb.
        0x10ec0234 | 0x10ec0274 | 0x10ec0294 => c.update_coef(0x6b, 0x0018, (1 << 4) | (1 << 3)),
        // Combo jack auto trigger control.
        0x10ec0700 | 0x10ec0701 | 0x10ec0703 | 0x10ec0711 => c.update_coef(0x4a, 1 << 15, 0),
        _ => {}
    }
}

/// Whether the headphone de-pop init already ran (Linux spec->done_hp_init); it
/// runs at boot and after S3/S4 for ALC225-type chips, after S4 for ALC294-type.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HpInit { pub done: bool }

/// Why init runs: Linux reruns the de-pop sequences only at boot or resume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wake { Boot, ResumeS3, ResumeS4, Again }

/// The codec init hook for `variant`. `hp_pin`: the headphone pin Bell found
/// (Linux alc_get_hp_pin), 0 if none.
pub fn init(c: &mut impl Codec, variant: Variant, hp_pin: u8, hp: &mut HpInit, wake: Wake) -> Init {
    let how = variant.init();
    match how {
        Init::Alc225 => alc225_init(c, variant, hp_pin, hp, wake),
        Init::Alc294 => {
            if (!hp.done || wake == Wake::ResumeS4) && alc294_hp_init(c, hp_pin) {
                hp.done = true;
            }
            default_init(c, hp_pin);
        }
        Init::Default => default_init(c, hp_pin),
        Init::NotCarried(_) => {}
    }
    how
}

fn default_init(c: &mut impl Codec, hp_pin: u8) {
    if hp_pin == 0 { return; }
    c.delay_ms(30);
    if c.jack_present(hp_pin) {
        c.delay_ms(2);
        c.write(hp_pin, verb::SET_PIN_WIDGET_CONTROL, pinctl::OUT);
        c.delay_ms(75);
        c.write(hp_pin, verb::SET_AMP_GAIN_MUTE, pinctl::AMP_OUT_UNMUTE);
        c.delay_ms(75);
    }
}

fn alc225_init(c: &mut impl Codec, variant: Variant, hp_pin: u8, hp: &mut HpInit, wake: Wake) {
    // Linux's ultra_low_power branch is set only by fixups this crate does not
    // carry (none of the four target chips' common quirks); skipped.
    if variant != Variant::Alc287 && variant != Variant::Alc245
        && (!hp.done || matches!(wake, Wake::ResumeS3 | Wake::ResumeS4))
        && alc285_hp_init(c, hp_pin)
    {
        hp.done = true;
    }
    let hp_pin = if hp_pin == 0 { 0x21 } else { hp_pin };
    c.delay_ms(30);
    let hp1 = c.jack_present(hp_pin);
    let hp2 = c.jack_present(0x16);
    if hp1 || hp2 {
        c.delay_ms(2);
        c.update_coefex(0x57, 0x04, 0x0007, 0x1); // low power
        if hp1 { c.write(hp_pin, verb::SET_PIN_WIDGET_CONTROL, pinctl::OUT); }
        if hp2 { c.write(0x16, verb::SET_PIN_WIDGET_CONTROL, pinctl::OUT); }
        c.delay_ms(75);
        if hp1 { c.write(hp_pin, verb::SET_AMP_GAIN_MUTE, pinctl::AMP_OUT_UNMUTE); }
        if hp2 { c.write(0x16, verb::SET_AMP_GAIN_MUTE, pinctl::AMP_OUT_UNMUTE); }
        c.delay_ms(75);
        c.update_coef(0x4a, 3 << 10, 0);
        c.update_coefex(0x57, 0x04, 0x0007, 0x4); // high power
    }
}

/// alc285_hp_init: the headphone de-pop procedure (coefficient node 0x58).
/// Returns false if the codec failed to answer at the start (dead bus).
fn alc285_hp_init(c: &mut impl Codec, hp_pin: u8) -> bool {
    if !c.write_ok(0x58, verb::SET_COEF_INDEX, 0x00)
        || !c.write_ok(0x58, verb::SET_PROC_COEF, 0x1888)
    {
        return false;
    }
    c.update_coef(0x4a, 1 << 15, 1 << 15); // reset HP jack detect
    let coef38 = c.coef(0x38); // amp control
    let coef0d = c.coef(0x0d); // digital misc control
    let coef36 = c.coef(0x36); // passthrough control
    c.update_coef(0x38, 1 << 4, 0);
    c.update_coef(0x0d, 0x110, 0);
    c.update_coef(0x67, 0xf000, 0x3000);
    if hp_pin != 0 { c.write(hp_pin, verb::SET_AMP_GAIN_MUTE, pinctl::AMP_OUT_MUTE); }
    c.delay_ms(130);
    c.update_coef(0x36, 1 << 14, 1 << 14);
    c.update_coef(0x36, 1 << 13, 0);
    if hp_pin != 0 { c.write(hp_pin, verb::SET_PIN_WIDGET_CONTROL, 0); }
    c.delay_ms(10);
    c.write_coef(0x67, 0x0); // HP de-pop manual mode
    c.write_coefex(0x58, 0x00, 0x7880);
    c.write_coefex(0x58, 0x0f, 0xf049);
    c.update_coefex(0x58, 0x03, 0x00f0, 0x00c0);
    c.write_coefex(0x58, 0x00, 0xf888); // de-pop start
    let mut val = c.coefex(0x58, 0x00);
    let mut i = 0;
    while i < 20 && val.is_some_and(|v| v & 0x8000 != 0) {
        c.delay_ms(50);
        val = c.coefex(0x58, 0x00);
        i += 1;
    }
    // Linux ORs the whole saved word back in under the mask (update_coef with
    // bits = the saved value), which restores the saved word; done the same way.
    if let Some(v) = val { c.write_coefex(0x58, 0x00, v); }
    if let Some(v) = coef38 { c.update_coef(0x38, 1 << 4, v); }
    if let Some(v) = coef0d { c.update_coef(0x0d, 0x110, v); }
    if let Some(v) = coef36 { c.update_coef(0x36, 3 << 13, v); }
    c.delay_ms(50);
    c.update_coef(0x4a, 1 << 15, 0);
    true
}

/// alc294_hp_init. Returns false if hp_pin is 0 or the codec failed to answer.
fn alc294_hp_init(c: &mut impl Codec, hp_pin: u8) -> bool {
    if hp_pin == 0 { return false; }
    if !c.write_ok(hp_pin, verb::SET_AMP_GAIN_MUTE, pinctl::AMP_OUT_MUTE) {
        return false;
    }
    c.delay_ms(100);
    c.write(hp_pin, verb::SET_PIN_WIDGET_CONTROL, 0);
    c.update_coef(0x6f, 0x000f, 0); // HP de-pop manual mode
    c.update_coefex(0x58, 0x00, 0x8000, 0x8000); // de-pop start
    let mut val = c.coefex(0x58, 0x01);
    let mut i = 0;
    while i < 20 && val.is_some_and(|v| v & 0x0080 != 0) {
        c.delay_ms(50);
        val = c.coefex(0x58, 0x01);
        i += 1;
    }
    c.update_coef(0x6f, 0x000f, 0x000b); // de-pop auto mode
    c.delay_ms(50);
    true
}

/// Read the codec's own subsystem id (verb F20 on the audio function group).
pub fn codec_ssid(c: &mut impl Codec, afg: u8) -> u32 {
    match c.verb(afg, verb::GET_SUBSYSTEM_ID, 0) {
        Some(v) if v != u32::MAX => v,
        _ => 0,
    }
}
