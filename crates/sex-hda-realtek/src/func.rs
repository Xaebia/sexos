// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Linux's fixup functions, as what they set up.
//!
//! Each Linux fixup function (alc269.c / realtek.c) records state at PRE_PROBE:
//! an LED and how to drive it, GPIO bits, a pin's converter list. `effects` gives
//! that state for the functions we carry out; an empty slice means "not carried",
//! and the plan names the function in the log. Every value below is read from the
//! Linux function of the same name.

use crate::fixup::Led;
use crate::tables::Func;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effect {
    /// Linux does something we have no use for (named per function below).
    Nothing,
    MuteLed(Led),
    MicLed(Led),
    MutePolarity(bool),
    MicPolarity(bool),
    /// alc_setup_gpio: mask, direction and data bits ORed in.
    Gpio { mask: u8, dir: u8, data: u8 },
    /// snd_hda_override_conn_list(nid, converters).
    Conn(u8, &'static [u8]),
    LimitIntMicBoost,
    InvDmic,
    HeadsetMode,
    ExternalAmp(&'static str),
}

use Effect::*;

macro_rules! coef { ($i:expr, $m:expr, $on:expr, $off:expr) => { Led::Coef { idx: $i, mask: $m, on: $on, off: $off } }; }

/// alc_setup_gpio(mask): mask, direction and data all get the bits.
macro_rules! gpio { ($m:expr) => { Gpio { mask: $m, dir: $m, data: $m } }; }

// Coefficient LEDs (mute_led_coef / mic_led_coef). The *_coefbit helpers that only
// other functions call are folded into their callers below.
const ALC285_MUTE: Led = coef!(0x0b, 1 << 3, 1 << 3, 0); // alc285_fixup_hp_mute_led_coefbit
const ALC236_MUTE: Led = coef!(0x34, 1 << 5, 0, 1 << 5); // alc236_fixup_hp_mute_led_coefbit
const ALC236_MUTE2: Led = coef!(0x07, 1, 1, 0); // alc236_fixup_hp_mute_led_coefbit2
const ALC245_MUTE: Led = coef!(0x0b, 3 << 2, 2 << 2, 1 << 2); // alc245_fixup_hp_mute_led_coefbit
const ALC245_MUTE_V1: Led = coef!(0x0b, 3 << 2, 1 << 3, 0); // alc245_fixup_hp_mute_led_v1_coefbit
const ALC245_MUTE_V2: Led = coef!(0x0b, 1 << 3, 1 << 3, 0); // alc245_fixup_hp_mute_led_v2_coefbit
const ALC285_MIC: Led = coef!(0x19, 1 << 13, 1 << 13, 0); // alc285_fixup_hp_coef_micmute_led
const ALC236_MIC: Led = coef!(0x35, 3 << 2, 2 << 2, 1 << 2); // alc236_fixup_hp_coef_micmute_led

/// What `f` sets up; empty = not carried out (yet).
pub fn effects(f: Func) -> &'static [Effect] {
    use Func as F;
    match f {
        // Coefficient mute / mic-mute LEDs (HP laptops mostly).
        F::alc236_fixup_hp_mute_led_coefbit2 => &[MutePolarity(false), MuteLed(ALC236_MUTE2)],
        F::alc245_fixup_hp_mute_led_coefbit => &[MutePolarity(false), MuteLed(ALC245_MUTE)],
        F::alc245_fixup_hp_mute_led_v1_coefbit => &[MutePolarity(false), MuteLed(ALC245_MUTE_V1)],
        F::alc245_fixup_hp_mute_led_v2_coefbit => &[MutePolarity(false), MuteLed(ALC245_MUTE_V2)],
        F::alc285_fixup_hp_coef_micmute_led => &[MicLed(ALC285_MIC)],
        F::alc285_fixup_hp_mute_led => &[MutePolarity(false), MuteLed(ALC285_MUTE), MicLed(ALC285_MIC)],
        F::alc236_fixup_hp_mute_led => &[MutePolarity(false), MuteLed(ALC236_MUTE), MicLed(ALC236_MIC)],
        // alc285 coefbit + alc285_fixup_hp_gpio_micmute_led (polarity 1, GPIO 0x04).
        F::alc285_fixup_hp_spectre_x360_mute_led => &[MutePolarity(false), MuteLed(ALC285_MUTE),
            MicPolarity(true), gpio!(0x04), MicLed(Led::Gpio { mask: 0x04 })],
        // v1 coefbit + alc245_fixup_hp_gpio_led.
        F::alc245_fixup_hp_envy_x360_mute_led => &[MutePolarity(false), MuteLed(ALC245_MUTE_V1),
            MicPolarity(true), gpio!(0x04), MicLed(Led::Gpio { mask: 0x04 })],

        // GPIO LEDs: alc_fixup_hp_gpio_led(mute_mask, micmute_mask).
        F::alc236_fixup_hp_gpio_led => &[gpio!(0x03), MuteLed(Led::Gpio { mask: 0x02 }), MicLed(Led::Gpio { mask: 0x01 })],
        F::alc269_fixup_hp_gpio_led => &[gpio!(0x18), MuteLed(Led::Gpio { mask: 0x08 }), MicLed(Led::Gpio { mask: 0x10 })],
        F::alc285_fixup_hp_gpio_led => &[gpio!(0x05), MuteLed(Led::Gpio { mask: 0x04 }), MicLed(Led::Gpio { mask: 0x01 })],
        F::alc286_fixup_hp_gpio_led => &[gpio!(0x22), MuteLed(Led::Gpio { mask: 0x02 }), MicLed(Led::Gpio { mask: 0x20 })],
        F::alc287_fixup_hp_gpio_led => &[gpio!(0x10), MuteLed(Led::Gpio { mask: 0x10 })],
        F::alc245_fixup_hp_gpio_led => &[MicPolarity(true), gpio!(0x04), MicLed(Led::Gpio { mask: 0x04 })],
        F::alc236_fixup_hp_mute_led_micmute_gpio => &[MicPolarity(true), MutePolarity(false),
            MuteLed(ALC236_MUTE2), gpio!(0x01), MicLed(Led::Gpio { mask: 0x01 })],
        // GPIO 0x08 mute LED, GPIO 0x10 out-low (headphone amp), mic LED by VREF on 0x18.
        F::alc269_fixup_hp_gpio_mic1_led => &[gpio!(0x08), MuteLed(Led::Gpio { mask: 0x08 }),
            Gpio { mask: 0x10, dir: 0x10, data: 0 }, MicLed(Led::Vref { pin: 0x18 })],

        // VREF LEDs.
        F::alc269_fixup_hp_mute_led_mic1 => &[MutePolarity(false), MuteLed(Led::Vref { pin: 0x18 })],
        F::alc269_fixup_hp_mute_led_mic2 => &[MutePolarity(false), MuteLed(Led::Vref { pin: 0x19 })],
        F::alc269_fixup_hp_mute_led_mic3 => &[MutePolarity(false), MuteLed(Led::Vref { pin: 0x1b })],
        F::alc236_fixup_hp_mute_led_micmute_vref => &[MutePolarity(false), MuteLed(ALC236_MUTE), MicLed(Led::Vref { pin: 0x1a })],

        // Plain GPIO lines (amps or LEDs the BIOS leaves off).
        F::alc_fixup_gpio2 => &[gpio!(0x02)],
        F::alc_fixup_gpio4 => &[gpio!(0x04)],

        // Speaker routing.
        F::alc285_fixup_speaker2_to_dac1 => &[Conn(0x17, &[0x02])],
        F::alc294_fixup_bass_speaker_15 => &[Conn(0x15, &[0x02, 0x03])],

        // Mic handling Bell reads from the plan.
        F::alc269_fixup_limit_int_mic_boost => &[LimitIntMicBoost],
        F::alc_fixup_inv_dmic => &[InvDmic],
        F::alc_fixup_headset_mode | F::alc_fixup_headset_mode_no_hp_mic | F::alc_fixup_headset_jack
        | F::alc_fixup_headset_mic | F::alc2xx_fixup_headset_mic | F::alc_fixup_headset_mode_alc255
        | F::alc_fixup_headset_mode_alc255_no_hp_mic => &[HeadsetMode],

        // Linux-side bookkeeping with nothing to do here: aamix is a loopback mixer
        // Bell never opens; sku_ignore skips Linux's BIOS SKU parse, which Bell
        // never does; micmute_led with no callback hands the LED to the platform
        // driver (WMI/ACPI), which owns it here too; thinkpad_acpi does the same
        // for ThinkPads.
        F::alc_fixup_disable_aamix | F::alc_fixup_sku_ignore | F::alc_fixup_micmute_led
        | F::alc_fixup_thinkpad_acpi => &[Nothing],

        // Smart amplifiers on I2C or SPI: the codec alone leaves the speakers silent.
        F::cs35l41_fixup_i2c_two | F::cs35l41_fixup_i2c_four | F::cs35l41_fixup_spi_two
        | F::cs35l41_fixup_spi_four | F::cs35l41_fixup_spi_one => &[ExternalAmp("CS35L41")],
        F::tas2781_fixup_tias_i2c | F::tas2781_fixup_txnw_i2c | F::tas2781_fixup_spi => &[ExternalAmp("TAS2781")],
        F::aw88399_fixup_i2c_two => &[ExternalAmp("AW88399")],

        _ => &[],
    }
}
