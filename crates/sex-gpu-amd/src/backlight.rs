// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! eDP panel backlight (slice A6): the PWM of the panel power sequencer, and
//! amdgpu's brightness curve from user level to PWM duty.
//!
//! **Path.** On DCN 3.5 amdgpu builds `dcn31_panel_cntl` and `dmub_abm`: every
//! backlight register access is a DMUB command (`DMUB_CMD__PANEL_CNTL`,
//! `DMUB_CMD__ABM_SET_BACKLIGHT`), and the firmware writes the PWRSEQn BL_PWM
//! registers. SexOS has no DMUB. The register-level equivalent in the same tree
//! is the driver side of the older panel controls:
//! - `dcn301_panel_cntl.c` (Van Gogh, the APU whose PANEL_PWRSEQn / BL_PWMn
//!   per-instance block DCN 3.1+ kept as PWRSEQn): `hw_init`, the 16-bit level
//!   read back from the PWM, BLON and power-on state, `store_backlight_level`;
//! - `dce_panel_cntl.c`'s `dce_driver_set_backlight`, the one function that
//!   writes a level without firmware (`dce110_set_backlight_level` when the
//!   DMCU is not initialized).
//!
//! The DCN 3.5.0 and 3.5.1 headers give PWRSEQ0's registers and fields the same
//! layout those functions use (ledger G1: Linux itself never has the driver
//! write them on DCN 3.5).
//!
//! **Curve.** `amdgpu_dm_backlight_set_level` (PWM panels): user level →
//! `convert_brightness_to_millipercent` → `mod_power_set_backlight_percent` →
//! `backlight_millipercent_to_pwm` through the 101-entry LUT of
//! `initialize_backlight_caps`. Caps come from ATIF function 0x10 (query
//! brightness transfer characteristics) when firmware has it, else
//! AMDGPU_DM_DEFAULT_MIN/MAX_BACKLIGHT.
//!
//! AUX backlight (OLED, `DP_SOURCE_SINK_CAP` bit 4) is detected and refused:
//! on DCN 3.5 it runs through DMUB too, and the A14 panel is IPS.

use crate::{regs, wait_for, Error, Mmio};

// ---- PWRSEQ registers (dcn_3_5_1_offset.h, segment 2, dword offsets) --------

pub const PANEL_PWRSEQ_CNTL: u32 = 0x2F14;
pub const PANEL_PWRSEQ_STATE: u32 = 0x2F15;
pub const PANEL_PWRSEQ_REF_DIV1: u32 = 0x2F18;
pub const BL_PWM_CNTL: u32 = 0x2F19;
pub const BL_PWM_CNTL2: u32 = 0x2F1A;
pub const BL_PWM_PERIOD_CNTL: u32 = 0x2F1B;
pub const BL_PWM_GRP1_REG_LOCK: u32 = 0x2F1C;
/// PWRSEQ1 - PWRSEQ0 (0x2F80 - 0x2F14).
pub const PWRSEQ_STRIDE: u32 = 0x6C;
/// Byte offset of `reg` in power sequencer `inst`.
pub const fn pwrseq(inst: u32, reg: u32) -> u32 { regs::at(reg + inst * PWRSEQ_STRIDE) }

// Fields (dcn_3_5_1_sh_mask.h).
pub const PANEL_DIGON: u32 = 1 << 16;
pub const PANEL_DIGON_OVRD: u32 = 1 << 17;
pub const PANEL_BLON: u32 = 1 << 24;
pub const PANEL_PWRSEQ_TARGET_STATE_R: u32 = 1 << 0;
pub const BL_PWM_REF_DIV_SHIFT: u32 = 16;
pub const BL_PWM_REF_DIV_MASK: u32 = 0xFFFF_0000;
pub const BL_ACTIVE_INT_FRAC_CNT: u32 = 0xFFFF;
pub const BL_PWM_FRACTIONAL_EN: u32 = 1 << 30;
pub const BL_PWM_EN: u32 = 1 << 31;
pub const BL_PWM_PERIOD: u32 = 0xFFFF;
pub const BL_PWM_PERIOD_BITCNT_SHIFT: u32 = 16;
pub const BL_PWM_PERIOD_BITCNT_MASK: u32 = 0xF << 16;
/// The BL_PWM_GRP1_REG_LOCK field of the register of the same name.
pub const BL_PWM_GRP1_LOCK: u32 = 1 << 0;
pub const BL_PWM_GRP1_REG_UPDATE_PENDING: u32 = 1 << 8;
pub const BL_PWM_GRP1_IGNORE_MASTER_LOCK_EN: u32 = 1 << 31;

/// `dcn301_panel_cntl_hw_init`'s values when VBIOS left no PWM programmed.
pub const DEFAULT_BL_PWM_CNTL: u32 = 0xC000_FA00;
pub const DEFAULT_BL_PWM_PERIOD_CNTL: u32 = 0x000C_0FA0;
/// `REG_WAIT(BL_PWM_GRP1_REG_LOCK, UPDATE_PENDING, 0, 1, 10000)`: 10000 tries.
pub const PENDING_TRIES: u32 = 10_000;

/// `DP_SOURCE_SINK_CAP` (AMD dpcd_defs.h): `union dpcd_sink_ext_caps`.
pub const DPCD_SOURCE_SINK_CAP: u32 = 0x317;
pub const SINK_EXT_SDR_AUX: u8 = 1 << 0;
pub const SINK_EXT_HDR_AUX: u8 = 1 << 1;
pub const SINK_EXT_OLED: u8 = 1 << 4;

// VESA eDP DPCD backlight registers (drm_dp_helper.h, 0x700..0x72f).
pub const DPCD_EDP_GENERAL_CAP_1: u32 = 0x701;
pub const EDP_TCON_BACKLIGHT_ADJUSTMENT_CAP: u8 = 1 << 0;
pub const EDP_BACKLIGHT_PIN_ENABLE_CAP: u8 = 1 << 1;
pub const EDP_BACKLIGHT_AUX_ENABLE_CAP: u8 = 1 << 2;
pub const DPCD_EDP_BACKLIGHT_ADJUSTMENT_CAP: u32 = 0x702;
pub const EDP_BACKLIGHT_AUX_SET_CAP: u8 = 1 << 1;
pub const EDP_BACKLIGHT_BRIGHTNESS_AUX_BYTE_COUNT: u8 = 1 << 2;
pub const DPCD_EDP_DISPLAY_CONTROL: u32 = 0x720;
pub const EDP_BACKLIGHT_ENABLE: u8 = 1 << 0;
pub const DPCD_EDP_BACKLIGHT_MODE_SET: u32 = 0x721;
pub const EDP_BACKLIGHT_CONTROL_MODE_MASK: u8 = 0x3;
pub const EDP_BACKLIGHT_CONTROL_MODE_DPCD: u8 = 0x2;
pub const DPCD_EDP_BACKLIGHT_BRIGHTNESS_MSB: u32 = 0x722;
pub const DPCD_EDP_BACKLIGHT_BRIGHTNESS_LSB: u32 = 0x723;
pub const DPCD_EDP_PWMGEN_BIT_COUNT: u32 = 0x724;
pub const EDP_PWMGEN_BIT_COUNT_MASK: u8 = 0x1f;

/// `amdgpu_dm_update_connector_ext_caps` with the default `amdgpu_backlight=-1`:
/// AUX backlight only for an OLED sink (the SDR/HDR AUX bits are commented out there).
pub const fn aux_support(sink_ext_caps: u8) -> bool { sink_ext_caps & SINK_EXT_OLED != 0 }

/// DPCD AUX channel for eDP AUX backlight control.
pub trait AuxChannel {
    fn dpcd_read(&mut self, addr: u32, buf: &mut [u8]) -> Result<(), Error>;
    fn dpcd_write(&mut self, addr: u32, data: &[u8]) -> Result<(), Error>;
}

/// `panel_cntl->stored_backlight_registers` (the parts this path keeps).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stored { pub cntl: u32, pub cntl2: u32, pub period: u32, pub ref_div: u32 }

/// What the receipt prints: the PWM state firmware left, read only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct State {
    pub blon: bool,
    pub powered: bool,
    pub cntl: u32,
    pub period_cntl: u32,
    pub ref_div: u32,
    /// `get_current_backlight`, 0..=0xFFFF.
    pub level: u32,
}

pub fn read_state(m: &mut impl Mmio, inst: u32) -> State {
    let p = PanelCntl::new(inst);
    State { blon: p.is_backlight_on(m), powered: p.is_powered_on(m), cntl: m.read(pwrseq(inst, BL_PWM_CNTL)),
        period_cntl: m.read(pwrseq(inst, BL_PWM_PERIOD_CNTL)), ref_div: m.read(pwrseq(inst, PANEL_PWRSEQ_REF_DIV1)),
        level: p.current(m) }
}

/// One power sequencer's backlight (DC's `panel_cntl`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PanelCntl { pub inst: u32, pub stored: Stored }

impl PanelCntl {
    /// `dcn31_panel_cntl_construct` without `support_edp0_on_dp1` (a DMI quirk):
    /// pwrseq instance = panel instance, 0 for the first eDP.
    pub const fn new(inst: u32) -> Self { PanelCntl { inst, stored: Stored { cntl: 0, cntl2: 0, period: 0, ref_div: 0 } } }
    fn r(&self, reg: u32) -> u32 { pwrseq(self.inst, reg) }

    /// `dcn301_get_16_bit_backlight_from_pwm`.
    pub fn current(&self, m: &mut impl Mmio) -> u32 {
        let period_cntl = m.read(self.r(BL_PWM_PERIOD_CNTL));
        let cntl = m.read(self.r(BL_PWM_CNTL));
        let mut period = period_cntl & BL_PWM_PERIOD;
        let mut bits = (period_cntl & BL_PWM_PERIOD_BITCNT_MASK) >> BL_PWM_PERIOD_BITCNT_SHIFT;
        let mut pwm = cntl & BL_ACTIVE_INT_FRAC_CNT;
        if bits == 0 { bits = 16; }
        let period_mask = (1u32 << bits) - 1;
        period &= period_mask;
        let pwm_mask = period_mask << (16 - bits);
        if cntl & BL_PWM_FRACTIONAL_EN == 0 { pwm &= pwm_mask; } else { pwm &= 0xFFFF; }
        let mut level = (pwm as u64) << (1 + bits);
        if period == 0 { period = 0xFFFF; }
        level /= period as u64;
        level = (level + 1) >> 1;
        level *= period as u64;
        let round = ((level as u32) >> (bits - 1)) & 1;
        level >>= bits;
        level += round as u64;
        level as u32
    }

    /// `dcn301_is_panel_backlight_on`.
    pub fn is_backlight_on(&self, m: &mut impl Mmio) -> bool { m.read(self.r(PANEL_PWRSEQ_CNTL)) & PANEL_BLON != 0 }

    /// `dcn301_is_panel_powered_on`.
    pub fn is_powered_on(&self, m: &mut impl Mmio) -> bool {
        let state = m.read(self.r(PANEL_PWRSEQ_STATE)) & PANEL_PWRSEQ_TARGET_STATE_R;
        let cntl = m.read(self.r(PANEL_PWRSEQ_CNTL));
        state == 1 || (cntl & PANEL_DIGON != 0 && cntl & PANEL_DIGON_OVRD != 0)
    }

    /// `dcn301_store_backlight_level`.
    pub fn store(&mut self, m: &mut impl Mmio) {
        self.stored.cntl = m.read(self.r(BL_PWM_CNTL));
        self.stored.cntl2 = m.read(self.r(BL_PWM_CNTL2));
        self.stored.period = m.read(self.r(BL_PWM_PERIOD_CNTL));
        self.stored.ref_div = (m.read(self.r(PANEL_PWRSEQ_REF_DIV1)) & BL_PWM_REF_DIV_MASK) >> BL_PWM_REF_DIV_SHIFT;
    }

    /// `dcn301_panel_cntl_hw_init`: keep (or restore, or default) the PWM
    /// firmware programmed, enable its output, unlock it. Returns the level.
    pub fn hw_init(&mut self, m: &mut impl Mmio) -> u32 {
        let value = m.read(self.r(BL_PWM_CNTL)) & BL_ACTIVE_INT_FRAC_CNT;
        if value == 0 || value == 1 {
            if self.stored.cntl != 0 {
                m.write(self.r(BL_PWM_CNTL), self.stored.cntl);
                m.write(self.r(BL_PWM_CNTL2), self.stored.cntl2);
                m.write(self.r(BL_PWM_PERIOD_CNTL), self.stored.period);
                m.modify(self.r(PANEL_PWRSEQ_REF_DIV1), BL_PWM_REF_DIV_MASK, (self.stored.ref_div << BL_PWM_REF_DIV_SHIFT) & BL_PWM_REF_DIV_MASK);
            } else {
                m.write(self.r(BL_PWM_CNTL), DEFAULT_BL_PWM_CNTL);
                m.write(self.r(BL_PWM_PERIOD_CNTL), DEFAULT_BL_PWM_PERIOD_CNTL);
            }
        } else {
            self.store(m);
        }
        m.modify(self.r(BL_PWM_CNTL), BL_PWM_EN, BL_PWM_EN);
        m.modify(self.r(BL_PWM_GRP1_REG_LOCK), BL_PWM_GRP1_LOCK, 0);
        self.current(m)
    }

    /// `dce_driver_set_backlight`: `pwm` is DC's `backlight_pwm_u16_16`
    /// (0..=0xFFFF for full scale). Returns the duty count written.
    pub fn driver_set(&self, m: &mut impl Mmio, pwm: u32, tries: u32) -> Result<u32, Error> {
        let period_cntl = m.read(self.r(BL_PWM_PERIOD_CNTL));
        let bitcnt = (period_cntl & BL_PWM_PERIOD_BITCNT_MASK) >> BL_PWM_PERIOD_BITCNT_SHIFT;
        let bits = if bitcnt == 0 { 16 } else { bitcnt };
        let period = (period_cntl & BL_PWM_PERIOD) & ((1u32 << bits) - 1);
        let duty = pwm as u64 * period as u64;
        let mut level = ((duty >> bits) as u32) & 0xFFFF;
        level += ((duty >> (bits - 1)) & 1) as u32;
        let lock = self.r(BL_PWM_GRP1_REG_LOCK);
        m.modify(lock, BL_PWM_GRP1_IGNORE_MASTER_LOCK_EN | BL_PWM_GRP1_LOCK, BL_PWM_GRP1_IGNORE_MASTER_LOCK_EN | BL_PWM_GRP1_LOCK);
        // REG_UPDATE masks the value to the field.
        m.modify(self.r(BL_PWM_CNTL), BL_ACTIVE_INT_FRAC_CNT, level & BL_ACTIVE_INT_FRAC_CNT);
        m.modify(lock, BL_PWM_GRP1_LOCK, 0);
        wait_for(m, lock, BL_PWM_GRP1_REG_UPDATE_PENDING, 0, tries)?;
        Ok(level)
    }
}

// ---- brightness curve ------------------------------------------------------

pub const AMDGPU_DM_DEFAULT_MIN_BACKLIGHT: u32 = 12;
pub const AMDGPU_DM_DEFAULT_MAX_BACKLIGHT: u32 = 255;
pub const AMDGPU_DM_MIN_SPREAD: i32 = ((AMDGPU_DM_DEFAULT_MAX_BACKLIGHT - AMDGPU_DM_DEFAULT_MIN_BACKLIGHT) / 2) as i32;
pub const AMDGPU_MAX_BL_LEVEL: u32 = 0xFF;
/// ATIF_QBTC_MAX_DATA_POINTS = BL_DATA_POINTS.
pub const DATA_POINTS: usize = 99;
/// `num_backlight_levels` amdgpu_dm passes the power module.
pub const LEVELS: usize = 101;

pub mod atif {
    /// ATIF functions and bits (amd_acpi.h).
    pub const FN_VERIFY_INTERFACE: u64 = 0x0;
    pub const FN_QUERY_BRIGHTNESS_TRANSFER_CHARACTERISTICS: u64 = 0x10;
    pub const QUERY_BACKLIGHT_TRANSFER_CHARACTERISTICS_SUPPORTED: u32 = 1 << 15;
    pub const QBTC_REQUEST_LCD1: u8 = 0;
    /// `sizeof(struct atif_verify_interface)`.
    pub const VERIFY_SIZE: usize = 12;
    /// `offsetof(struct atif_qbtc_output, data_points)`.
    pub const QBTC_HEADER: usize = 10;
    /// `struct atif_qbtc_arguments` for LCD1: size 3, display 0.
    pub const QBTC_ARGS: [u8; 3] = [3, 0, QBTC_REQUEST_LCD1];

    /// `amdgpu_atif_call`'s checks on the returned buffer: room for the size
    /// word, no more claimed than returned, at least `min_size` claimed. The
    /// usable bytes are the claimed size.
    pub fn checked(buf: &[u8], min_size: usize) -> Option<&[u8]> {
        if buf.len() < 2 { return None; }
        let size = u16::from_le_bytes([buf[0], buf[1]]) as usize;
        if buf.len() < size || size < min_size { return None; }
        Some(&buf[..size])
    }

    /// `amdgpu_atif_verify_interface`: (version, notification mask, function bits),
    /// missing bytes read as 0 (the output struct is zeroed first).
    pub fn verify(buf: &[u8]) -> Option<(u16, u32, u32)> {
        let b = checked(buf, VERIFY_SIZE)?;
        let mut o = [0u8; VERIFY_SIZE];
        let n = b.len().min(VERIFY_SIZE);
        o[..n].copy_from_slice(&b[..n]);
        Some((u16::from_le_bytes([o[2], o[3]]), u32::from_le_bytes([o[4], o[5], o[6], o[7]]), u32::from_le_bytes([o[8], o[9], o[10], o[11]])))
    }
}

/// `struct amdgpu_dm_backlight_caps`, PWM part. Signals are 0..=255.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Caps {
    pub min_input_signal: i32,
    pub max_input_signal: i32,
    pub ac_level: u8,
    pub dc_level: u8,
    pub data_points: u8,
    /// (luminance percent, input signal).
    pub luminance_data: [(u8, u8); DATA_POINTS],
    /// From firmware (ATIF) rather than the defaults.
    pub from_firmware: bool,
}

impl Caps {
    /// `amdgpu_dm_update_backlight_caps` without valid firmware caps.
    pub const DEFAULT: Caps = Caps { min_input_signal: AMDGPU_DM_DEFAULT_MIN_BACKLIGHT as i32, max_input_signal: AMDGPU_DM_DEFAULT_MAX_BACKLIGHT as i32,
        ac_level: 50, dc_level: 50, data_points: 0, luminance_data: [(0, 0); DATA_POINTS], from_firmware: false };

    /// `amdgpu_atif_query_backlight_caps` on an ATIF 0x10 answer.
    pub fn from_atif(buf: &[u8]) -> Option<Caps> {
        let b = atif::checked(buf, atif::QBTC_HEADER)?;
        let mut o = [0u8; atif::QBTC_HEADER + 2 * DATA_POINTS];
        let n = b.len().min(o.len());
        o[..n].copy_from_slice(&b[..n]);
        let mut c = Caps { min_input_signal: o[7] as i32, max_input_signal: o[8] as i32, ac_level: o[5], dc_level: o[6],
            data_points: o[9].min(DATA_POINTS as u8), luminance_data: [(0, 0); DATA_POINTS], from_firmware: true };
        for (i, p) in c.luminance_data.iter_mut().enumerate() { *p = (o[10 + 2 * i], o[11 + 2 * i]); }
        Some(c)
    }

    /// `amdgpu_dm_validate_backlight_caps`.
    pub fn valid(&self) -> bool {
        let spread = self.max_input_signal - self.min_input_signal;
        !(self.max_input_signal > AMDGPU_DM_DEFAULT_MAX_BACKLIGHT as i32 || self.min_input_signal < 0
            || spread > AMDGPU_DM_DEFAULT_MAX_BACKLIGHT as i32 || spread < AMDGPU_DM_MIN_SPREAD)
    }

    /// `amdgpu_dm_update_backlight_caps`: firmware caps if they validate, else defaults.
    pub fn resolve(firmware: Option<Caps>) -> Caps {
        match firmware { Some(c) if c.valid() => c, _ => Caps::DEFAULT }
    }

    /// `get_brightness_range` (PWM): (min, max) of the 16-bit user range.
    pub fn range(&self) -> (u32, u32) { (0x101 * self.min_input_signal as u32, 0x101 * self.max_input_signal as u32) }

    /// `backlight_signal_to_luminance`, percent.
    pub fn signal_to_luminance(&self, signal: u32) -> u32 {
        let n = self.data_points as usize;
        if n == 0 { return (signal * 100 + AMDGPU_MAX_BL_LEVEL / 2) / AMDGPU_MAX_BL_LEVEL; }
        let d = &self.luminance_data;
        let (lower_signal, lower_lum, upper_signal, upper_lum);
        if signal < d[0].1 as u32 {
            lower_signal = 0; lower_lum = 0; upper_signal = d[0].1 as u32; upper_lum = d[0].0 as u32;
        } else if signal >= d[n - 1].1 as u32 {
            lower_signal = d[n - 1].1 as u32; lower_lum = d[n - 1].0 as u32;
            upper_signal = self.max_input_signal as u32; upper_lum = 100;
        } else {
            let mut i = 1;
            while i < n && signal > d[i].1 as u32 { i += 1; }
            lower_signal = d[i - 1].1 as u32; upper_signal = d[i].1 as u32;
            lower_lum = d[i - 1].0 as u32; upper_lum = d[i].0 as u32;
        }
        if upper_signal == lower_signal { return upper_lum; }
        let div = upper_signal.wrapping_sub(lower_signal);
        let num = upper_lum.wrapping_sub(lower_lum).wrapping_mul(signal.wrapping_sub(lower_signal));
        lower_lum.wrapping_add(num.wrapping_add(div / 2) / div)
    }

    /// `convert_brightness_to_millipercent` (custom curve on, amdgpu's default).
    pub fn to_millipercent(&self, user: u32) -> u32 {
        let (min, max) = self.range();
        let user = user.clamp(min, max);
        let signal = ((user as u64 * AMDGPU_MAX_BL_LEVEL as u64 + max as u64 / 2) / max as u64) as u32;
        (self.signal_to_luminance(signal) * 1000).min(100_000)
    }

    /// `convert_brightness_to_user`: a 16-bit PWM level back to the user range.
    pub fn to_user(&self, level: u32) -> u32 {
        let (min, max) = self.range();
        if level < min { return 0; }
        let span = (max - min) as u64;
        ((max as u64 * (level - min) as u64 + span / 2) / span) as u32
    }

    /// `amdgpu_dm_backlight_fill_props`: the user level for a percent (the
    /// formula amdgpu uses for the AC/DC default levels).
    pub fn user_for_percent(&self, percent: u32) -> u32 { (self.range().1 * percent + 50) / 100 }
    /// The inverse, rounded: what Display shows and steps.
    pub fn percent_of(&self, user: u32) -> u32 { let max = self.range().1; if max == 0 { 0 } else { (user * 100 + max / 2) / max } }

    /// Packs the scalar ATIF backlight parameters into 2 u64 words for IPC hand-off
    /// (preserving min/max signal, AC/DC levels, data point count, and firmware flag).
    pub fn pack_summary(&self) -> [u64; 2] {
        let w0 = (self.min_input_signal.clamp(0, 255) as u64)
            | ((self.max_input_signal.clamp(0, 255) as u64) << 8)
            | ((self.ac_level as u64) << 16)
            | ((self.dc_level as u64) << 24)
            | ((self.data_points.min(DATA_POINTS as u8) as u64) << 32)
            | ((self.from_firmware as u64) << 40);
        // Pack up to 4 representative curve points (quarter-steps) into w1 so a linear/simple
        // firmware curve survives compactly without heap or large shared regions.
        let mut w1 = 0u64;
        let n = (self.data_points as usize).min(DATA_POINTS);
        if n > 0 {
            for slot in 0..4usize {
                let idx = (slot * n / 4).min(n - 1);
                let (lum, sig) = self.luminance_data[idx];
                w1 |= ((lum as u64) | ((sig as u64) << 8)) << (slot * 16);
            }
        }
        [w0, w1]
    }

    /// Unpacks [`Caps::pack_summary`] back into a validated [`Caps`] structure.
    pub fn unpack_summary(w: [u64; 2]) -> Option<Caps> {
        let min_input_signal = (w[0] & 0xff) as i32;
        let max_input_signal = ((w[0] >> 8) & 0xff) as i32;
        let ac_level = ((w[0] >> 16) & 0xff) as u8;
        let dc_level = ((w[0] >> 24) & 0xff) as u8;
        let data_points = ((w[0] >> 32) & 0xff) as u8;
        let from_firmware = ((w[0] >> 40) & 1) != 0;
        if data_points as usize > DATA_POINTS { return None; }
        let mut luminance_data = [(0u8, 0u8); DATA_POINTS];
        let mut packed_pts = 0u8;
        if data_points > 0 && w[1] != 0 {
            let n = (data_points as usize).min(4);
            for slot in 0..n {
                let pair = ((w[1] >> (slot * 16)) & 0xffff) as u16;
                luminance_data[slot] = ((pair & 0xff) as u8, (pair >> 8) as u8);
            }
            packed_pts = n as u8;
        }
        let c = Caps {
            min_input_signal,
            max_input_signal,
            ac_level,
            dc_level,
            data_points: packed_pts,
            luminance_data,
            from_firmware,
        };
        c.valid().then_some(c)
    }
}

/// `struct dm_acpi_atif_backlight_caps` as `dm_query_extended_brightness_caps`
/// fills it from the DM caps (it always succeeds).
fn validate_ext(c: &Caps) -> bool {
    // validate_ext_backlight_caps
    let n = c.data_points as usize;
    if n > DATA_POINTS { return false; }
    if c.min_input_signal as u8 >= c.max_input_signal as u8 { return false; }
    let mut last_signal = c.min_input_signal as u8 as u32;
    let mut last_lum = 0u32;
    for &(lum, sig) in &c.luminance_data[..n] {
        let (lum, sig) = (lum as u32, sig as u32);
        if lum <= last_lum || lum > DATA_POINTS as u32 { return false; }
        if sig <= last_signal || sig >= c.max_input_signal as u8 as u32 { return false; }
        last_signal = sig;
        last_lum = lum;
    }
    true
}

/// The power module's translation table (`bl_prop.backlight_lut`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lut { pub pwm: [u32; LEVELS] }

impl Lut {
    /// `mod_power_create` + `initialize_backlight_caps` for one eDP.
    pub fn new(caps: &Caps) -> Lut {
        let mut lut = [0u32; LEVELS];
        let last = LEVELS - 1;
        // mod_power_create: ends from amdgpu_dm's min/max_backlight_pwm.
        lut[0] = caps.min_input_signal as u32 * 0x101;
        lut[last] = caps.max_input_signal as u32 * 0x101;
        // The ext caps carry the DM caps' u8 fields.
        let ext_min = caps.min_input_signal as u8 as u32;
        let ext_max = caps.max_input_signal as u8 as u32;
        let to16 = |v: u32| (v * 0x101) & 0xFFFF;
        if validate_ext(caps) {
            lut[0] = to16(ext_min);
            lut[last] = to16(ext_max);
            let mut index = 1usize;
            for &(lum, sig) in &caps.luminance_data[..caps.data_points as usize] {
                let luminance = (lum as usize * LEVELS) / 101;
                let signal = to16(sig as u32);
                if index < luminance {
                    let base = lut[index - 1];
                    let delta_signal = signal.wrapping_sub(base);
                    let delta_luma = (luminance - index + 1) as u32;
                    let mut step = delta_signal;
                    while index < luminance {
                        if let Some(v) = lut.get_mut(index) { *v = base.wrapping_add(step / delta_luma); }
                        step = step.wrapping_add(delta_signal);
                        index += 1;
                    }
                }
                if let Some(v) = lut.get_mut(index) { *v = signal; }
                index += 1;
            }
            if index < last {
                let base = lut[index - 1];
                let delta_signal = lut[last].wrapping_sub(base);
                let delta_luma = (LEVELS - index) as u32;
                let mut step = delta_signal;
                while index < last {
                    lut[index] = base.wrapping_add(step / delta_luma);
                    step = step.wrapping_add(delta_signal);
                    index += 1;
                }
            }
        } else {
            // The default curve F(x) = A x^2 + B x + C.
            let a_factor = (LEVELS * LEVELS) as u64;
            let b = LEVELS as u32;
            let delta = lut[last].wrapping_sub(lut[0]);
            let c = lut[0];
            let coeff_b = b.min(delta);
            let coeff_a = (delta - coeff_b) as u64;
            for (i, v) in lut.iter_mut().enumerate().take(last).skip(1) {
                let i = i as u64;
                *v = (coeff_a * i * i / a_factor + coeff_b as u64 * i / b as u64 + c as u64) as u32;
            }
        }
        Lut { pwm: lut }
    }

    /// `backlight_millipercent_to_pwm_legacy` (LUT, linear curve off).
    pub fn pwm(&self, millipercent: u32) -> u32 {
        if millipercent >= 100_000 { return self.pwm[LEVELS - 1]; }
        self.pwm[((LEVELS as u64 - 1) * millipercent as u64 / 100_000) as usize]
    }
}

// ---- the panel's backlight -------------------------------------------------

/// The one step a brightness key takes, in percent: SexOS's policy, the same
/// as Display's Intel path (5 % steps at the dark end, 10 % above, never below 5 %).
pub fn step_percent(current: u32, up: bool) -> u32 {
    let step = if current <= 10 && !up || current < 10 && up { 5 } else { 10 };
    if up { (current + step).min(100) } else { current.saturating_sub(step).max(5) }
}

/// One level applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Applied { pub user: u32, pub millipercent: u32, pub pwm: u32, pub duty: u32 }

/// An eDP panel's PWM backlight with amdgpu's curve (`dm->brightness[0]` is `user`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Backlight { pub panel: PanelCntl, pub caps: Caps, pub lut: Lut, pub user: u32 }

impl Backlight {
    /// `hw_init` (as `dcn35_init_hw` calls it), then the level firmware left as
    /// a user level (`amdgpu_dm_register_backlight_device` keeps the real one).
    pub fn init(m: &mut impl Mmio, inst: u32, caps: Caps) -> Backlight {
        let mut panel = PanelCntl::new(inst);
        let level = panel.hw_init(m);
        Backlight { panel, caps, lut: Lut::new(&caps), user: caps.to_user(level) }
    }

    pub fn percent(&self) -> u32 { self.caps.percent_of(self.user) }

    /// `amdgpu_dm_backlight_set_level` for a PWM panel, down to the registers.
    pub fn set_user(&mut self, m: &mut impl Mmio, user: u32, tries: u32) -> Result<Applied, Error> {
        self.user = user;
        let millipercent = self.caps.to_millipercent(user);
        let pwm = self.lut.pwm(millipercent);
        let duty = self.panel.driver_set(m, pwm, tries)?;
        Ok(Applied { user, millipercent, pwm, duty })
    }

    pub fn set_percent(&mut self, m: &mut impl Mmio, percent: u32, tries: u32) -> Result<Applied, Error> {
        let user = self.caps.user_for_percent(percent.min(100));
        self.set_user(m, user, tries)
    }

    /// A brightness key: (percent before, percent after, what was written).
    pub fn step(&mut self, m: &mut impl Mmio, up: bool, tries: u32) -> Result<(u32, u32, Applied), Error> {
        let from = self.percent();
        let to = step_percent(from, up);
        let a = self.set_percent(m, to, tries)?;
        Ok((from, to, a))
    }

    /// Before sleep: the PWM registers, for `hw_init`'s restore on wake.
    pub fn sleep(&mut self, m: &mut impl Mmio) { self.panel.store(m); }

    /// After wake: `hw_init` (restores the stored PWM if it came back as 0 or 1),
    /// then the user level again, which DMUB's `abm_init(backlight, user_level)`
    /// would reprogram.
    pub fn wake(&mut self, m: &mut impl Mmio, tries: u32) -> Result<Applied, Error> {
        self.panel.hw_init(m);
        let user = self.user;
        self.set_user(m, user, tries)
    }
}

/// An eDP panel's AUX (DPCD `0x720..`) backlight for OLED panels (`DP_SOURCE_SINK_CAP`
/// bit 4 / VESA eDP DPCD brightness).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuxBacklight {
    pub caps: Caps,
    pub lut: Lut,
    pub user: u32,
    pub bits: u8,
    pub two_byte: bool,
    pub aux_enable: bool,
}

impl AuxBacklight {
    /// Probes eDP DPCD `0x701..0x724`, switches the TCON to DPCD brightness mode
    /// (`0x721`), enables backlight via AUX if supported (`0x720`), and reads
    /// the current brightness level (`0x722..0x723`).
    pub fn init(aux: &mut impl AuxChannel, caps: Caps) -> Result<Self, Error> {
        let mut gcap = [0u8; 2];
        aux.dpcd_read(DPCD_EDP_GENERAL_CAP_1, &mut gcap)?;
        if gcap[0] & EDP_TCON_BACKLIGHT_ADJUSTMENT_CAP == 0 || gcap[1] & EDP_BACKLIGHT_AUX_SET_CAP == 0 {
            return Err(Error::NotSupported);
        }
        let aux_enable = gcap[0] & EDP_BACKLIGHT_AUX_ENABLE_CAP != 0;
        let byte_count_cap = gcap[1] & EDP_BACKLIGHT_BRIGHTNESS_AUX_BYTE_COUNT != 0;
        let mut bit_reg = [0u8; 1];
        let bits = match aux.dpcd_read(DPCD_EDP_PWMGEN_BIT_COUNT, &mut bit_reg) {
            Ok(()) => {
                let raw = bit_reg[0] & EDP_PWMGEN_BIT_COUNT_MASK;
                if raw == 0 { if byte_count_cap { 16 } else { 8 } } else { raw.clamp(8, 16) }
            }
            Err(_) => if byte_count_cap { 16 } else { 8 },
        };
        let two_byte = bits > 8 || byte_count_cap;

        let mut mode = [0u8; 1];
        aux.dpcd_read(DPCD_EDP_BACKLIGHT_MODE_SET, &mut mode)?;
        let new_mode = (mode[0] & !EDP_BACKLIGHT_CONTROL_MODE_MASK) | EDP_BACKLIGHT_CONTROL_MODE_DPCD;
        if new_mode != mode[0] {
            aux.dpcd_write(DPCD_EDP_BACKLIGHT_MODE_SET, &[new_mode])?;
        }
        if aux_enable {
            let mut disp = [0u8; 1];
            if aux.dpcd_read(DPCD_EDP_DISPLAY_CONTROL, &mut disp).is_ok() && disp[0] & EDP_BACKLIGHT_ENABLE == 0 {
                aux.dpcd_write(DPCD_EDP_DISPLAY_CONTROL, &[disp[0] | EDP_BACKLIGHT_ENABLE])?;
            }
        }
        let level16 = Self::read_level16(aux, bits, two_byte)?;
        let user = if level16 == 0 { caps.user_for_percent(caps.ac_level as u32) } else { caps.to_user(level16) };
        Ok(Self { caps, lut: Lut::new(&caps), user, bits, two_byte, aux_enable })
    }

    fn read_level16(aux: &mut impl AuxChannel, bits: u8, two_byte: bool) -> Result<u32, Error> {
        let max_raw = (1u32 << bits) - 1;
        let raw = if two_byte {
            let mut b = [0u8; 2];
            aux.dpcd_read(DPCD_EDP_BACKLIGHT_BRIGHTNESS_MSB, &mut b)?;
            (((b[0] as u32) << 8) | b[1] as u32) >> (16 - bits)
        } else {
            let mut b = [0u8; 1];
            aux.dpcd_read(DPCD_EDP_BACKLIGHT_BRIGHTNESS_MSB, &mut b)?;
            b[0] as u32
        };
        Ok(((raw.min(max_raw) as u64 * 0xFFFF + max_raw as u64 / 2) / max_raw as u64) as u32)
    }

    pub fn percent(&self) -> u32 { self.caps.percent_of(self.user) }

    pub fn set_user(&mut self, aux: &mut impl AuxChannel, user: u32) -> Result<Applied, Error> {
        self.user = user;
        let millipercent = self.caps.to_millipercent(user);
        let pwm = self.lut.pwm(millipercent);
        let max_raw = (1u32 << self.bits) - 1;
        let raw = ((pwm as u64 * max_raw as u64 + 0x7FFF) / 0xFFFF) as u32;
        if self.two_byte {
            let val16 = (raw << (16 - self.bits)) as u16;
            aux.dpcd_write(DPCD_EDP_BACKLIGHT_BRIGHTNESS_MSB, &[(val16 >> 8) as u8, val16 as u8])?;
        } else {
            aux.dpcd_write(DPCD_EDP_BACKLIGHT_BRIGHTNESS_MSB, &[raw.min(0xFF) as u8])?;
        }
        Ok(Applied { user, millipercent, pwm, duty: raw })
    }

    pub fn set_percent(&mut self, aux: &mut impl AuxChannel, percent: u32) -> Result<Applied, Error> {
        let user = self.caps.user_for_percent(percent.min(100));
        self.set_user(aux, user)
    }

    pub fn step(&mut self, aux: &mut impl AuxChannel, up: bool) -> Result<(u32, u32, Applied), Error> {
        let from = self.percent();
        let to = step_percent(from, up);
        let a = self.set_percent(aux, to)?;
        Ok((from, to, a))
    }

    pub fn wake(&mut self, aux: &mut impl AuxChannel) -> Result<Applied, Error> {
        let mut mode = [0u8; 1];
        if aux.dpcd_read(DPCD_EDP_BACKLIGHT_MODE_SET, &mut mode).is_ok() {
            let want = (mode[0] & !EDP_BACKLIGHT_CONTROL_MODE_MASK) | EDP_BACKLIGHT_CONTROL_MODE_DPCD;
            let _ = aux.dpcd_write(DPCD_EDP_BACKLIGHT_MODE_SET, &[want]);
        }
        if self.aux_enable {
            let mut disp = [0u8; 1];
            if aux.dpcd_read(DPCD_EDP_DISPLAY_CONTROL, &mut disp).is_ok() {
                let _ = aux.dpcd_write(DPCD_EDP_DISPLAY_CONTROL, &[disp[0] | EDP_BACKLIGHT_ENABLE]);
            }
        }
        let user = self.user;
        self.set_user(aux, user)
    }
}
