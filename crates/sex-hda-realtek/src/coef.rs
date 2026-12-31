// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The codec bus as this crate sees it, and Realtek's processing coefficients.
//!
//! Realtek hides most chip controls behind "processing coefficients": write the
//! index with SET_COEF_INDEX (0x500), then read with GET_PROC_COEF (0xc00) or
//! write with SET_PROC_COEF (0x400). The vendor widget is node 0x20; a few
//! sequences use another node (0x57, 0x58) the same way.

/// HDA verbs used here (HDA 1.0a section 7.3; values as in Linux hda_verbs.h).
pub mod verb {
    pub const GET_PROC_COEF: u32 = 0xc00;
    pub const SET_PROC_COEF: u32 = 0x400;
    pub const SET_COEF_INDEX: u32 = 0x500;
    pub const GET_PIN_SENSE: u32 = 0xf09;
    pub const GET_PIN_WIDGET_CONTROL: u32 = 0xf07;
    pub const SET_PIN_WIDGET_CONTROL: u32 = 0x707;
    pub const SET_AMP_GAIN_MUTE: u32 = 0x3;
    pub const SET_EAPD_BTLENABLE: u32 = 0x70c;
    pub const SET_GPIO_DATA: u32 = 0x715;
    pub const SET_GPIO_MASK: u32 = 0x716;
    pub const SET_GPIO_DIRECTION: u32 = 0x717;
    /// SET_CONFIG_DEFAULT_BYTES_0..3 are 0x71c..0x71f.
    pub const SET_CONFIG_DEFAULT_BYTES_0: u32 = 0x71c;
    pub const GET_CONFIG_DEFAULT: u32 = 0xf1c;
    pub const GET_SUBSYSTEM_ID: u32 = 0xf20;
    pub const GET_PARAMETERS: u32 = 0xf00;
}

/// Pin control and amp values (Linux hda_verbs.h / hda_local.h).
pub mod pinctl {
    pub const OUT: u32 = 0x40;
    pub const VREFEN: u32 = 0x07;
    pub const VREF_HIZ: u32 = 0x00;
    pub const VREF_80: u32 = 0x04;
    pub const AMP_OUT_MUTE: u32 = 0xb080;
    pub const AMP_OUT_UNMUTE: u32 = 0xb000;
}

/// The vendor widget that holds the coefficients.
pub const COEF_NID: u8 = 0x20;

/// One codec on the link. `verb` sends one command and returns the response,
/// None when the codec did not answer. Verbs up to 0xf take a 16-bit payload,
/// longer ones an 8-bit payload (the bus encodes the word).
pub trait Codec {
    fn verb(&mut self, nid: u8, verb: u32, payload: u32) -> Option<u32>;
    fn delay_ms(&mut self, ms: u32);

    /// Send a verb and return true when the codec answered with a valid (non-`u32::MAX`) word.
    fn write_ok(&mut self, nid: u8, verb: u32, payload: u32) -> bool {
        matches!(self.verb(nid, verb, payload), Some(v) if v != u32::MAX)
    }

    fn write(&mut self, nid: u8, verb: u32, payload: u32) {
        let _ = self.verb(nid, verb, payload);
    }

    /// Coefficient `idx` of node `nid`; None when the codec did not answer
    /// (Linux's -1) or returned `u32::MAX` (dead bus).
    fn coefex(&mut self, nid: u8, idx: u32) -> Option<u32> {
        if !self.write_ok(nid, verb::SET_COEF_INDEX, idx) { return None; }
        match self.verb(nid, verb::GET_PROC_COEF, 0) {
            Some(v) if v != u32::MAX => Some(v),
            _ => None,
        }
    }
    fn write_coefex(&mut self, nid: u8, idx: u32, val: u32) {
        if self.write_ok(nid, verb::SET_COEF_INDEX, idx) {
            self.write(nid, verb::SET_PROC_COEF, val & 0xffff);
        }
    }
    /// Read, clear `mask`, set `bits`, write back; nothing when the read fails.
    fn update_coefex(&mut self, nid: u8, idx: u32, mask: u32, bits: u32) {
        if let Some(v) = self.coefex(nid, idx) {
            self.write_coefex(nid, idx, (v & !mask) | bits);
        }
    }
    fn coef(&mut self, idx: u32) -> Option<u32> { self.coefex(COEF_NID, idx) }
    fn write_coef(&mut self, idx: u32, val: u32) { self.write_coefex(COEF_NID, idx, val) }
    fn update_coef(&mut self, idx: u32, mask: u32, bits: u32) { self.update_coefex(COEF_NID, idx, mask, bits) }

    /// Jack presence (pin sense bit 31); false on no answer or `u32::MAX` (dead bus).
    fn jack_present(&mut self, pin: u8) -> bool {
        self.verb(pin, verb::GET_PIN_SENSE, 0)
            .is_some_and(|v| v != u32::MAX && (v & (1 << 31)) != 0)
    }
    /// Replace a pin's default configuration (what the BIOS wrote) with `cfg`.
    fn set_pin_config(&mut self, pin: u8, cfg: u32) {
        for b in 0..4 {
            if !self.write_ok(pin, verb::SET_CONFIG_DEFAULT_BYTES_0 + b, cfg >> (8 * b) & 0xff) {
                return;
            }
        }
    }
}
