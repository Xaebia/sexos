// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The ACP's SoundWire managers: the two-wire bus that reaches codecs and
//! amplifiers on Ryzen laptops. On the ASUS TUF A14 manager 1 carries one Realtek
//! RT721 (speakers, headphone jack and microphones).
//!
//! This module brings a manager up and talks to peripherals on it:
//!
//! - [`Manager::start`]: pads, bus clock and frame shape, manager reset, interrupts.
//! - [`Manager::read`] / [`Manager::write`]: one register of one peripheral through
//!   the manager's immediate-command port, with SoundWire address paging for the
//!   32-bit SDCA control addresses.
//! - [`Manager::ping`]: every device number's attach status.
//! - [`Manager::enumerate`]: give each peripheral that attached as device 0 a
//!   device number of its own, reading its 48-bit id first.
//!
//! Register facts: AMD's SoundWire manager header (`amd_manager.h`, `sdw_amd.h`,
//! GPL-2.0 OR BSD-3-Clause) and the SoundWire register map
//! (`sdw_registers.h`, GPL-2.0 OR BSD-3-Clause). Behaviour read from
//! `drivers/soundwire/amd_manager.c` (GPL-2.0 OR BSD-3-Clause).
use crate::{poll, Error, Generation, Mmio};

// ── ACP-wide registers the managers use ───────────────────────────────
pub const PAD_PULLDOWN_CTRL: u32 = 0x1448;
pub const PAD_KEEPER_EN: u32 = 0x1454;
/// Manager power states, two bits per manager (D0 = 0, D3 = 3).
pub const DEVICE_STATE: u32 = 0x1430;

/// Manager `i`'s block starts here; offsets below are from it.
pub const fn manager_base(instance: u32) -> u32 { 0x3000 + instance * 0xc00 }
pub const EN: u32 = 0x000;
pub const EN_STATUS: u32 = 0x004;
pub const FRAMESIZE: u32 = 0x008;
pub const BUS_RESET_CTRL: u32 = 0x188;
pub const CLK_RESUME_CTRL: u32 = 0x180;
pub const IMM_CMD_UPPER_WORD: u32 = 0x230;
pub const IMM_CMD_LOWER_QWORD: u32 = 0x234;
pub const IMM_RESP_UPPER_WORD: u32 = 0x238;
pub const IMM_RESP_LOWER_QWORD: u32 = 0x23c;
pub const IMM_CMD_STS: u32 = 0x240;
pub const STATE_CHANGE_STATUS_0TO7: u32 = 0x25c;
pub const STATE_CHANGE_STATUS_8TO11: u32 = 0x260;
pub const STATE_CHANGE_STATUS_MASK_0TO7: u32 = 0x264;
pub const STATE_CHANGE_STATUS_MASK_8TO11: u32 = 0x268;
pub const CLK_FREQUENCY_CTRL: u32 = 0x26c;
pub const ERROR_INTR_MASK: u32 = 0x270;

pub const BUS_RESET_REQ: u32 = 1;
pub const BUS_RESET_DONE: u32 = 2;
/// `CLK_RESUME_CTRL` values (Linux uses them as masks): the clock stopped, ask
/// for it back, it came back.
pub const CLK_STOP_DONE: u32 = 1;
pub const CLK_RESUME_REQ: u32 = 2;
pub const CLK_RESUME_DONE: u32 = 3;
/// In `STATE_CHANGE_STATUS_MASK_8TO11`: a peripheral's wake.
pub const WAKE_INTR_MASK: u32 = 1 << 16;
/// Manager `i`'s wake enable (`ACP_SW_WAKE_EN(i)`, ACP-wide).
pub const fn wake_en_reg(instance: u32) -> u32 { 0x1458 + instance * 8 }
/// Manager `i`'s host wake interrupt in `EXTERNAL_INTR_CNTL1` (ACP 7.x).
pub const fn host_wake_mask(instance: u32) -> u32 { 1 << (22 + instance) }
pub const DEVICE_STATE_D0: u32 = 0;
pub const DEVICE_STATE_D3: u32 = 3;
pub const IMM_RES_VALID: u32 = 1;
pub const IMM_CMD_BUSY: u32 = 2;
pub const IRQ_MASK_0TO7: u32 = 0x7777_7777;
pub const IRQ_MASK_8TO11: u32 = 0x000c_7777;
pub const IRQ_ERROR_MASK: u32 = 0xff;
/// In `STATE_CHANGE_STATUS_8TO11`: a peripheral asked for attention, or woke the bus.
pub const PREQ_STAT: u32 = 1 << 19;
pub const WAKE_STAT: u32 = 1 << 16;

/// The manager clock (24 MHz).
pub const MCLK_HZ: u32 = 24_000_000;

// ── Peripheral registers (SoundWire control port, SCP) ────────────────
pub const SCP_DEVNUMBER: u32 = 0x46;
pub const SCP_ADDRPAGE1: u32 = 0x48;
pub const SCP_ADDRPAGE2: u32 = 0x49;
pub const SCP_DEVID_0: u32 = 0x50;
pub const DP0_INTMASK: u32 = 0x01;
/// `SDW_DP0_INT` (0x2 is DP0_PORTCTRL).
pub const DP0_INT: u32 = 0x00;
pub const DP0_INT_PORT_READY: u8 = 1 << 1;
pub const DP0_INT_BRA_FAILURE: u8 = 1 << 2;
pub const DP0_SDCA_CASCADE: u8 = 1 << 3;
pub const SCP_INT1: u32 = 0x40;
pub const SCP_INTMASK1: u32 = 0x41;
pub const SCP_INT1_PARITY: u8 = 1 << 0;
pub const SCP_INT1_BUS_CLASH: u8 = 1 << 1;
pub const SCP_INT1_IMPL_DEF: u8 = 1 << 2;
/// SCP_INT1 bits 6:3: data ports 0..=3 interrupt; bit 7: SCP_INTSTAT2 has more.
pub const SCP_INT1_PORT0_3: u8 = 0x78;
pub const SCP_INT1_SCP2_CASCADE: u8 = 1 << 7;
/// SCP_INTSTAT2 (ports 4..=10, bit 7: SCP_INTSTAT3 has more) and SCP_INTSTAT3 (11..=14).
pub const SCP_INTSTAT2: u32 = 0x42;
pub const SCP_INTSTAT2_PORT4_10: u8 = 0x7f;
pub const SCP_INTSTAT2_SCP3_CASCADE: u8 = 1 << 7;
pub const SCP_INTSTAT3_PORT11_14: u8 = 0x0f;
/// A data port's own interrupt flags that the bus clears (test fail, port ready,
/// three implementation-defined); DP0 also has BRA failure.
pub const DPN_INTERRUPTS: u8 = 1 << 0 | 1 << 1 | 1 << 5 | 1 << 6 | 1 << 7;
pub const DP0_INTERRUPTS: u8 = DPN_INTERRUPTS | 1 << 2;
/// Linux `SDW_READ_INTR_CLEAR_RETRY`.
pub const ALERT_RETRY: u32 = 10;
/// SCP_CTRL (write) and SCP_STAT (read) share 0x44.
pub const SCP_CTRL: u32 = 0x44;
pub const SCP_CTRL_CLK_STP_NOW: u8 = 1 << 1;
pub const SCP_STAT: u32 = 0x44;
/// Some peripheral has not finished preparing (or de-preparing) for clock stop.
pub const SCP_STAT_CLK_STP_NF: u8 = 1 << 0;
pub const SCP_SYSTEMCTRL: u32 = 0x45;
pub const SCP_SYSTEMCTRL_CLK_STP_PREP: u8 = 1 << 0;
pub const SCP_SYSTEMCTRL_CLK_STP_MODE1: u8 = 1 << 2;
pub const SCP_SYSTEMCTRL_WAKE_UP_EN: u8 = 1 << 3;
/// The device number every attached peripheral answers.
pub const BROADCAST: u8 = 15;
/// How often the bus asks whether every peripheral is ready for clock stop, and
/// how long it sleeps between (the AMD manager's `bus.clk_stop_timeout` of 200
/// tries, `usleep_range(1000, 1500)` each).
pub const CLK_STOP_TRIES: u32 = 200;
pub const CLK_STOP_WAIT_US: u32 = 1000;
pub const SCP_BUS_CLOCK_BASE: u32 = 0x4d;
pub const SCP_SDCA_INT1: u32 = 0x58;
pub const SCP_SDCA_INT2: u32 = 0x59;
pub const SCP_SDCA_INTMASK1: u32 = 0x5c;
pub const SCP_SDCA_INTMASK2: u32 = 0x5d;
pub const SCP_BUSCLOCK_SCALE_B0: u32 = 0x62;
pub const SCP_BUSCLOCK_SCALE_B1: u32 = 0x72;
/// Addresses at or above this need the two address-page registers.
pub const NO_PAGE_END: u32 = 0x8000;

/// What firmware asks the manager to do across a sleep (DisCo `amd-sdw-power-mode`
/// of the link): Linux tests the clock-stop bit first, then the power-off bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PowerMode {
    /// Neither bit: the manager only goes to D3 and back.
    Keep,
    /// `AMD_SDW_CLK_STOP_MODE` (1): peripherals prepared, the clock stopped; the
    /// bus keeps its state and peripherals stay numbered.
    ClockStop,
    /// `AMD_SDW_POWER_OFF_MODE` (2): the clock stopped, then the manager turned off;
    /// on resume it starts over and peripherals attach and are numbered again.
    PowerOff,
}

impl PowerMode {
    pub const fn from_mask(mask: u32) -> PowerMode {
        if mask & 1 != 0 { PowerMode::ClockStop } else if mask & 2 != 0 { PowerMode::PowerOff } else { PowerMode::Keep }
    }
    pub const fn mask(self) -> u32 {
        match self { PowerMode::Keep => 0, PowerMode::ClockStop => 1, PowerMode::PowerOff => 2 }
    }
}

/// ACPI `_DSD` Device Properties UUID (`daffd814-6eba-4d8c-8a91-bc9bbf4aa301`)
/// in ACPI little-endian byte order.
pub const DISCO_UUID: [u8; 16] = [
    0x14, 0xd8, 0xff, 0xda, 0xba, 0x6e, 0x8c, 0x4d, 0x8a, 0x91, 0xbc, 0x9b, 0xbf, 0x4a, 0xa3, 0x01,
];

/// SoundWire DisCo properties read from ACPI `_DSD` (`amd-sdw-power-mode`,
/// `amd-sdw-wakeup-enable`, and MIPI clock-stop / clock properties).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiscoProps {
    pub power_mode: PowerMode,
    pub wake_en: bool,
    pub clock_stop_mode1: bool,
    pub clock_stop_simple: bool,
    pub max_clock_hz: u32,
}

impl Default for DiscoProps {
    fn default() -> Self {
        Self {
            power_mode: PowerMode::PowerOff,
            wake_en: false,
            clock_stop_mode1: false,
            clock_stop_simple: false,
            max_clock_hz: 0,
        }
    }
}

impl DiscoProps {
    /// Applies one ACPI `_DSD` integer property `(key, value)` if recognized.
    pub fn apply(&mut self, key: &str, value: u64) -> bool {
        match key {
            "amd-sdw-power-mode" => self.power_mode = PowerMode::from_mask(value as u32),
            "amd-sdw-wakeup-enable" => self.wake_en = value != 0,
            "mipi-sdw-clock-stop-mode1-supported" => self.clock_stop_mode1 = value != 0,
            "mipi-sdw-simplified-clockstopprepare-sm-supported" => self.clock_stop_simple = value != 0,
            "mipi-sdw-max-clock-frequency" => self.max_clock_hz = value as u32,
            _ => return false,
        }
        true
    }

    pub const fn encode(&self) -> u64 {
        (self.power_mode.mask() as u64 & 0x3)
            | ((self.wake_en as u64) << 2)
            | ((self.clock_stop_mode1 as u64) << 3)
            | ((self.clock_stop_simple as u64) << 4)
            | ((self.max_clock_hz as u64) << 32)
    }

    pub const fn decode(word: u64) -> Self {
        Self {
            power_mode: PowerMode::from_mask((word & 0x3) as u32),
            wake_en: (word >> 2) & 1 != 0,
            clock_stop_mode1: (word >> 3) & 1 != 0,
            clock_stop_simple: (word >> 4) & 1 != 0,
            max_clock_hz: (word >> 32) as u32,
        }
    }
}

/// A peripheral on the bus as the clock-stop sequence sees it (its DisCo and driver
/// properties: `mipi-sdw-clock-stop-mode1-supported`,
/// `mipi-sdw-simplified-clockstopprepare-sm-supported`, `wake_capable`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClockStopPeer { pub device: u8, pub mode1: bool, pub simple: bool, pub wake: bool }

impl ClockStopPeer {
    /// What `sdw_slave_clk_stop_prepare` writes to SCP_SYSTEMCTRL to prepare.
    pub const fn prepare_value(&self) -> u8 {
        SCP_SYSTEMCTRL_CLK_STP_PREP | if self.mode1 { SCP_SYSTEMCTRL_CLK_STP_MODE1 } else { 0 }
            | if self.wake { SCP_SYSTEMCTRL_WAKE_UP_EN } else { 0 }
    }
}

/// What a peripheral needs from the bus once it is numbered (Linux
/// `sdw_initialize_slave`). The values come from the codec's driver and the
/// machine's DisCo properties.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeripheralSetup {
    /// The peripheral has the SoundWire 1.2 clock base/scale registers (every
    /// SDCA part, i.e. a nonzero class in its id).
    pub clock_scaling: bool,
    /// SCP_INTMASK1 bits to turn on (the RT721 driver: bus clash and parity).
    pub scp_int1_mask: u8,
    /// The part's parity flag is not valid at start (Linux
    /// `SDW_SLAVE_QUIRKS_INVALID_INITIAL_PARITY`): don't clear it before unmasking.
    pub invalid_initial_parity: bool,
    /// DP0's implementation-defined interrupts, when the part has a DP0 (DisCo
    /// `mipi-sdw-dp-0-subproperties`); `None` leaves DP0's mask alone.
    pub dp0_imp_def: Option<u8>,
}

/// The clock base code and scale index for the SCP clock registers, mapped
/// exactly as Linux `sdw_slave_get_scale_index` does (SoundWire 1.2 tables 89
/// and 90). The AMD manager clock is 24 MHz, which lands on the 96 MHz row
/// (base code 2, 24 MHz); at a 12 MHz bus clock the scale is 2 (index 2).
pub fn clock_scale(mclk_hz: u32, bus_clock_hz: u32) -> Option<(u8, u8)> {
    if mclk_hz == 0 || bus_clock_hz == 0 { return None; }
    let (base_hz, code) = if 19_200_000 % mclk_hz == 0 { (19_200_000, 1) }
        else if 22_579_200 % mclk_hz == 0 { (22_579_200, 4) }
        else if 24_576_000 % mclk_hz == 0 { (24_576_000, 3) }
        else if 32_000_000 % mclk_hz == 0 { (32_000_000, 5) }
        else if 96_000_000 % mclk_hz == 0 { (24_000_000, 2) }
        else { return None };
    if base_hz % bus_clock_hz != 0 { return None; }
    let scale = base_hz / bus_clock_hz;
    let index = scale.trailing_zeros();
    if 1u32 << index != scale || index > 6 { return None; }
    Some((code, index as u8 + 1))
}

/// Highest device number; 0 is where every unnumbered peripheral answers.
pub const MAX_DEVICES: u8 = 11;

/// Frame rows and columns the SoundWire spec defines, by index.
pub const ROWS: [u32; 24] = [48, 50, 60, 64, 75, 80, 125, 147, 96, 100, 120, 128, 150, 160, 250, 0, 192, 200, 240, 256, 72, 144, 90, 180];
pub const COLS: [u32; 8] = [2, 4, 6, 8, 10, 12, 14, 16];

/// How firmware sets a link up (from the ACP's ACPI `mipi-sdw-*` properties).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Link {
    /// Manager 0 or 1.
    pub instance: u32,
    /// `mipi-sdw-max-clock-frequency`; the bus carries data on both edges.
    pub max_clock_hz: u32,
    /// `mipi-sdw-default-frame-rate`.
    pub frame_rate: u32,
    /// `mipi-sdw-default-frame-row-size`.
    pub rows: u32,
}

impl Link {
    /// What AMD laptops' firmware states: 12 MHz, 48 kHz frames of 50 rows.
    pub const fn amd_default(instance: u32) -> Link { Link { instance, max_clock_hz: 12_000_000, frame_rate: 48_000, rows: 50 } }
    /// (clock divider, columns, FRAMESIZE value), or None when the spec has no such shape.
    pub fn shape(&self) -> Option<(u32, u32, u32)> {
        let data_rate = self.max_clock_hz.checked_mul(2)?;
        if self.frame_rate == 0 || self.rows == 0 || data_rate == 0 { return None; }
        if data_rate % (self.frame_rate.checked_mul(self.rows)?) != 0 || MCLK_HZ % data_rate != 0 { return None; }
        let cols = data_rate / self.frame_rate / self.rows;
        let r = ROWS.iter().position(|&r| r == self.rows)? as u32;
        let c = COLS.iter().position(|&c| c == cols)? as u32;
        Some((MCLK_HZ / data_rate, cols, r << 3 | c))
    }
}

/// What one command got back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reply {
    /// Acknowledged; for a read, the byte.
    Ack(u8),
    /// The peripheral refused it.
    Nak,
    /// Nobody answered (no such device number).
    Ignored,
}

/// A peripheral's attach status, as a ping reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status { Unattached, Attached, Alert, Reserved }

impl Status {
    fn from_bits(v: u64) -> Status {
        match v & 3 { 0 => Status::Unattached, 1 => Status::Attached, 2 => Status::Alert, _ => Status::Reserved }
    }
}

/// A peripheral's 48-bit id (SCP_DevId_0..5), the same fields as its ACPI `_ADR`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceId { pub version: u8, pub unique: u8, pub manufacturer: u16, pub part: u16, pub class: u8 }

impl DeviceId {
    pub fn from_bytes(b: [u8; 6]) -> DeviceId {
        DeviceId { version: b[0] >> 4, unique: b[0] & 0xf, manufacturer: u16::from_be_bytes([b[1], b[2]]),
            part: u16::from_be_bytes([b[3], b[4]]), class: b[5] }
    }
    /// From an ACPI `_ADR` (link id in bits 51:48 is not part of the device's id).
    pub fn from_adr(adr: u64) -> DeviceId {
        DeviceId { version: (adr >> 44 & 0xf) as u8, unique: (adr >> 40 & 0xf) as u8, manufacturer: (adr >> 24) as u16,
            part: (adr >> 8) as u16, class: adr as u8 }
    }
    pub fn link(adr: u64) -> u32 { (adr >> 48 & 0xf) as u32 }
}

/// One peripheral that took a device number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Peripheral { pub number: u8, pub id: DeviceId }

const TRIES: u32 = 1000;
const STEP_US: u32 = 10;

/// One SoundWire manager of the ACP.
pub struct Manager {
    pub instance: u32,
    pub generation: Generation,
    /// The bank the bus plays from (0 after reset).
    pub bank: u32,
    base: u32,
    /// Device numbers handed out (bit n = number n).
    numbers: u16,
    /// The bus clock is stopped (Linux `clk_stopped`).
    pub clock_stopped: bool,
}

impl Manager {
    pub fn new(generation: Generation, instance: u32) -> Result<Manager, Error> {
        // ACP 6.3 and 7.x both have two managers.
        if instance > 1 { return Err(Error::Unsupported(instance as u8)); }
        Ok(Manager { instance, generation, bank: 0, base: manager_base(instance), numbers: 0, clock_stopped: false })
    }

    fn r(&self, m: &mut impl Mmio, o: u32) -> u32 { m.read(self.base + o) }
    /// A register of this manager's block (offset from its base).
    pub fn read_reg(&self, m: &mut impl Mmio, o: u32) -> u32 { m.read(self.base + o) }
    pub fn write_reg(&self, m: &mut impl Mmio, o: u32, v: u32) { m.write(self.base + o, v) }
    fn w(&self, m: &mut impl Mmio, o: u32, v: u32) { m.write(self.base + o, v) }
    fn wait(&self, m: &mut impl Mmio, o: u32, done: impl Fn(u32) -> bool) -> Result<u32, Error> {
        poll(m, self.base + o, TRIES, STEP_US, done)
    }

    /// Pads on, the clock and frame shape set, the manager reset and enabled, its
    /// interrupts unmasked.
    pub fn start(&mut self, m: &mut impl Mmio, link: &Link) -> Result<(), Error> {
        let (divider, _cols, framesize) = link.shape().ok_or(Error::Unsupported(0))?;
        // Pads: keeper on, pull-downs off for this link's data and clock.
        let (keeper, pulldown) = if self.instance == 0 { (0x01, 0x60) } else { (0x10, 0x05) };
        let v = m.read(PAD_KEEPER_EN);
        m.write(PAD_KEEPER_EN, v | keeper);
        let v = m.read(PAD_PULLDOWN_CTRL);
        m.write(PAD_PULLDOWN_CTRL, v & !pulldown);
        // The manager in D0.
        let shift = self.instance * 2;
        let v = m.read(DEVICE_STATE);
        m.write(DEVICE_STATE, v & !(3 << shift));
        self.bring_up(m, divider, framesize)
    }

    /// Clock divider, manager reset, interrupts, enable, frame shape: Linux
    /// `amd_sdw_clk_init_ctrl`, `amd_init_sdw_manager`, `amd_enable_sdw_interrupts`,
    /// `amd_enable_sdw_manager`, `amd_sdw_set_frameshape`, in that order (start and
    /// resume from power-off alike).
    fn bring_up(&mut self, m: &mut impl Mmio, divider: u32, framesize: u32) -> Result<(), Error> {
        self.w(m, CLK_FREQUENCY_CTRL, divider);
        // Enable, reset the bus, then disable again: the reset needs the manager on.
        self.w(m, EN, 1);
        self.wait(m, EN_STATUS, |v| v != 0)?;
        self.w(m, BUS_RESET_CTRL, BUS_RESET_REQ);
        self.wait(m, BUS_RESET_CTRL, |v| v & BUS_RESET_DONE != 0)?;
        self.w(m, BUS_RESET_CTRL, 0);
        self.wait(m, BUS_RESET_CTRL, |v| v == 0)?;
        self.w(m, EN, 0);
        self.wait(m, EN_STATUS, |v| v == 0)?;
        // Interrupts: this manager's line into the ACP, then state changes and errors.
        let (cntl, bit) = if self.instance == 0 { (crate::regs::EXTERNAL_INTR_CNTL, 1 << 21) } else { (crate::regs::EXTERNAL_INTR_CNTL1, 1 << 2) };
        let v = m.read(cntl);
        m.write(cntl, v | bit);
        self.w(m, STATE_CHANGE_STATUS_MASK_0TO7, IRQ_MASK_0TO7);
        self.w(m, STATE_CHANGE_STATUS_MASK_8TO11, IRQ_MASK_8TO11);
        self.w(m, ERROR_INTR_MASK, IRQ_ERROR_MASK);
        self.w(m, EN, 1);
        self.wait(m, EN_STATUS, |v| v != 0)?;
        self.w(m, FRAMESIZE, framesize);
        self.bank = 0;
        Ok(())
    }

    /// Masks the interrupts and turns the manager off.
    pub fn stop(&mut self, m: &mut impl Mmio) -> Result<(), Error> {
        let (cntl, bit) = if self.instance == 0 { (crate::regs::EXTERNAL_INTR_CNTL, 1 << 21) } else { (crate::regs::EXTERNAL_INTR_CNTL1, 1 << 2) };
        let v = m.read(cntl);
        m.write(cntl, v & !bit);
        self.w(m, STATE_CHANGE_STATUS_MASK_0TO7, 0);
        self.w(m, STATE_CHANGE_STATUS_MASK_8TO11, 0);
        self.w(m, ERROR_INTR_MASK, 0);
        self.w(m, EN, 0);
        // A manager that stopped the clock skips the enable status.
        if self.r(m, CLK_RESUME_CTRL) != 0 { return Ok(()); }
        self.wait(m, EN_STATUS, |v| v == 0).map(|_| ())
    }

    // ── Sleep (Linux `amd_suspend` / `amd_resume_runtime`) ──

    /// `amd_sdw_set_device_state`: this manager's two bits of `DEVICE_STATE`.
    pub fn set_device_state(&self, m: &mut impl Mmio, state: u32) {
        let shift = self.instance * 2;
        let v = m.read(DEVICE_STATE);
        m.write(DEVICE_STATE, v & !(3 << shift) | (state & 3) << shift);
        let _ = m.read(DEVICE_STATE);
    }

    /// `amd_sdw_wake_enable`: the peripheral wake interrupt in the state-change mask.
    pub fn wake_enable(&self, m: &mut impl Mmio, on: bool) {
        let v = self.r(m, STATE_CHANGE_STATUS_MASK_8TO11);
        self.w(m, STATE_CHANGE_STATUS_MASK_8TO11, if on { v | WAKE_INTR_MASK } else { v & !WAKE_INTR_MASK });
    }

    /// `amd_sdw_host_wake_enable`: only when firmware enabled wake for the link
    /// (`amd-sdw-wakeup-enable`); both managers' bits live in `EXTERNAL_INTR_CNTL1`.
    pub fn host_wake_enable(&self, m: &mut impl Mmio, wake_en: bool, on: bool) {
        if !wake_en { return; }
        let bit = host_wake_mask(self.instance);
        let v = m.read(crate::regs::EXTERNAL_INTR_CNTL1);
        m.write(crate::regs::EXTERNAL_INTR_CNTL1, if on { v | bit } else { v & !bit });
    }

    /// Waits for every peripheral to finish (de)preparing for clock stop
    /// (`sdw_bus_wait_for_clk_prep_deprep`): a broadcast read of SCP_STAT until its
    /// not-finished bit is clear. No answer at all ends it like Linux's -ENODATA.
    fn wait_clock_stop_ready(&self, m: &mut impl Mmio) -> Result<(), Error> {
        for _ in 0..CLK_STOP_TRIES {
            match self.read(m, BROADCAST, SCP_STAT)? {
                Reply::Ack(v) if v & SCP_STAT_CLK_STP_NF == 0 => return Ok(()),
                Reply::Ack(_) => {}
                Reply::Ignored => return Ok(()),
                Reply::Nak => return Err(Error::Nak),
            }
            m.delay_us(CLK_STOP_WAIT_US);
        }
        Err(Error::Timeout(SCP_STAT))
    }

    /// `sdw_bus_prep_clk_stop`: each peripheral without the simplified clock-stop
    /// state machine gets SCP_SYSTEMCTRL = prepare (| mode 1) (| wake up), then the
    /// bus waits for all of them. A peripheral that does not answer is passed over.
    pub fn prepare_clock_stop(&self, m: &mut impl Mmio, peers: &[ClockStopPeer]) -> Result<(), Error> {
        if peers.is_empty() { return Ok(()); }
        let mut simple = true;
        for p in peers.iter().filter(|p| !p.simple) {
            simple = false;
            if self.write(m, p.device, SCP_SYSTEMCTRL, p.prepare_value())? == Reply::Nak { return Err(Error::Nak); }
        }
        if simple { Ok(()) } else { self.wait_clock_stop_ready(m) }
    }

    /// `amd_sdw_clock_stop`: peripherals prepared, ClockStopNow broadcast, then the
    /// manager reports the clock stopped; with wake enabled the link's wake goes on.
    /// Like Linux a failed step only logs: the sleep goes on with the clock running.
    /// Returns whether the clock stopped.
    pub fn clock_stop(&mut self, m: &mut impl Mmio, peers: &[ClockStopPeer], wake_en: bool) -> bool {
        // Nobody answering the broadcast (Linux -ENODATA) does not stop the sequence.
        let stopped = self.prepare_clock_stop(m, peers).is_ok()
            && matches!(self.write(m, BROADCAST, SCP_CTRL, SCP_CTRL_CLK_STP_NOW), Ok(Reply::Ack(_) | Reply::Ignored))
            && self.wait(m, CLK_RESUME_CTRL, |v| v & CLK_STOP_DONE != 0).is_ok();
        if !stopped { return false; }
        self.clock_stopped = true;
        if wake_en { m.write(wake_en_reg(self.instance), 1); }
        true
    }

    /// `sdw_bus_exit_clk_stop`: each peripheral without the simplified state machine
    /// has its prepare bit cleared (read, then written back), and the bus waits for
    /// them. Failures are only warnings in Linux.
    pub fn exit_clock_stop(&self, m: &mut impl Mmio, peers: &[ClockStopPeer]) -> Result<(), Error> {
        if peers.is_empty() { return Ok(()); }
        let mut simple = true;
        for p in peers.iter().filter(|p| !p.simple) {
            simple = false;
            if let Reply::Ack(v) = self.read(m, p.device, SCP_SYSTEMCTRL)? {
                self.write(m, p.device, SCP_SYSTEMCTRL, v & !SCP_SYSTEMCTRL_CLK_STP_PREP)?;
            }
        }
        if !simple { let _ = self.wait_clock_stop_ready(m); }
        Ok(())
    }

    /// Asks the manager to restart a stopped clock (the request on top of what
    /// `CLK_RESUME_CTRL` holds) and waits; when it is back the register is cleared.
    /// Returns whether it came back.
    fn clock_resume(&mut self, m: &mut impl Mmio) -> bool {
        let v = self.r(m, CLK_RESUME_CTRL) | CLK_RESUME_REQ;
        self.w(m, CLK_RESUME_CTRL, v);
        let back = self.wait(m, CLK_RESUME_CTRL, |v| v & CLK_RESUME_DONE != 0).is_ok();
        if back {
            self.w(m, CLK_RESUME_CTRL, 0);
            self.clock_stopped = false;
        }
        back
    }

    /// `amd_sdw_clock_stop_exit`.
    pub fn clock_stop_exit(&mut self, m: &mut impl Mmio, peers: &[ClockStopPeer]) -> Result<(), Error> {
        if self.clock_stopped && self.clock_resume(m) { self.exit_clock_stop(m, peers)?; }
        Ok(())
    }

    /// System suspend of the manager (`amd_suspend`), after its peripherals' own
    /// suspend: by `mode`, wake interrupts off and the clock stopped (and the
    /// manager turned off); on ACP 7.x the manager then goes to D3.
    pub fn suspend(&mut self, m: &mut impl Mmio, mode: PowerMode, wake_en: bool, peers: &[ClockStopPeer]) -> Result<(), Error> {
        let acp70 = self.generation == Generation::Acp70;
        if mode != PowerMode::Keep {
            self.wake_enable(m, false);
            if acp70 { self.host_wake_enable(m, wake_en, false); }
            self.clock_stop(m, peers, wake_en);
            if mode == PowerMode::PowerOff { self.stop(m)?; }
        }
        if acp70 { self.set_device_state(m, DEVICE_STATE_D3); }
        Ok(())
    }

    /// System resume of the manager (`amd_resume_runtime`), after the ACP's own:
    /// clock stop left (`ClockStop`), or the manager started over (`PowerOff`: wake
    /// off, a stopped clock restarted, every peripheral unattached and unnumbered,
    /// then clock, reset, interrupts, enable, frame shape); on ACP 7.x back to D0.
    /// Returns true when the bus was reset and peripherals must be numbered again.
    pub fn resume(&mut self, m: &mut impl Mmio, mode: PowerMode, wake_en: bool, link: &Link, peers: &[ClockStopPeer]) -> Result<bool, Error> {
        let acp70 = self.generation == Generation::Acp70;
        let reset = match mode {
            PowerMode::Keep => false,
            PowerMode::ClockStop => {
                self.clock_stop_exit(m, peers)?;
                if acp70 { self.host_wake_enable(m, wake_en, false); }
                false
            }
            PowerMode::PowerOff => {
                m.write(wake_en_reg(self.instance), 0);
                if acp70 { self.host_wake_enable(m, wake_en, false); }
                if self.r(m, CLK_RESUME_CTRL) != 0 { self.clock_resume(m); }
                // `sdw_clear_slave_status`: every peripheral counts as unattached.
                self.numbers = 0;
                let (divider, _cols, framesize) = link.shape().ok_or(Error::Unsupported(0))?;
                self.bring_up(m, divider, framesize)?;
                true
            }
        };
        if acp70 { self.set_device_state(m, DEVICE_STATE_D0); }
        Ok(reset)
    }

    /// One immediate command: the 64-bit response.
    fn command(&self, m: &mut impl Mmio, upper: u32, lower: u32) -> Result<u64, Error> {
        let sts = self.wait(m, IMM_CMD_STS, |v| v & IMM_CMD_BUSY == 0)?;
        // A response nobody collected: drop it.
        if sts & IMM_RES_VALID != 0 { self.w(m, IMM_CMD_STS, IMM_RES_VALID); }
        self.w(m, IMM_CMD_UPPER_WORD, upper);
        self.w(m, IMM_CMD_LOWER_QWORD, lower);
        self.wait(m, IMM_CMD_STS, |v| v & IMM_RES_VALID != 0)?;
        let hi = self.r(m, IMM_RESP_UPPER_WORD) as u64;
        let lo = self.r(m, IMM_RESP_LOWER_QWORD) as u64;
        self.w(m, IMM_CMD_STS, IMM_RES_VALID);
        self.wait(m, IMM_CMD_STS, |v| v & IMM_RES_VALID == 0)?;
        Ok(hi << 32 | lo)
    }

    /// The command words for one register: (upper, lower).
    pub fn words(device: u8, write: bool, addr: u16, data: u8) -> (u32, u32) {
        let upper = (device as u32 & 0xf) << 8 | (if write { 3 } else { 2 }) << 12 | (addr >> 8) as u32;
        let lower = ((addr & 0xff) as u32) << 24 | (data as u32) << 7;
        (upper, lower)
    }

    fn reply(response: u64) -> Reply {
        if response & 1 != 0 { Reply::Ack((response >> 7) as u8) }
        else if response & 2 != 0 { Reply::Nak }
        else { Reply::Ignored }
    }

    /// Points the peripheral's paging registers at `addr` and returns the 16-bit
    /// address to send, for addresses past the unpaged range.
    fn page(&self, m: &mut impl Mmio, device: u8, addr: u32) -> Result<Result<u16, Reply>, Error> {
        if addr < NO_PAGE_END { return Ok(Ok(addr as u16)); }
        for (reg, value) in [(SCP_ADDRPAGE1, (addr >> 23) as u8), (SCP_ADDRPAGE2, (addr >> 15) as u8)] {
            let (u, l) = Self::words(device, true, reg as u16, value);
            match Self::reply(self.command(m, u, l)?) {
                Reply::Ack(_) => {}
                other => return Ok(Err(other)),
            }
        }
        Ok(Ok((addr & 0x7fff) as u16 | 0x8000))
    }

    /// Reads one register of device `device` (32-bit addresses are paged).
    pub fn read(&self, m: &mut impl Mmio, device: u8, addr: u32) -> Result<Reply, Error> {
        let a = match self.page(m, device, addr)? { Ok(a) => a, Err(r) => return Ok(r) };
        let (u, l) = Self::words(device, false, a, 0);
        Ok(Self::reply(self.command(m, u, l)?))
    }

    /// Writes one register of device `device`.
    pub fn write(&self, m: &mut impl Mmio, device: u8, addr: u32, value: u8) -> Result<Reply, Error> {
        let a = match self.page(m, device, addr)? { Ok(a) => a, Err(r) => return Ok(r) };
        let (u, l) = Self::words(device, true, a, value);
        Ok(Self::reply(self.command(m, u, l)?))
    }

    /// Every device number's status (0 = unnumbered peripherals).
    pub fn ping(&self, m: &mut impl Mmio) -> Result<[Status; 12], Error> {
        let r = self.command(m, 0, 0)?;
        let bits = (r >> 7 & 0xff) | (r >> 24 & 0xffff) << 8;
        let mut out = [Status::Unattached; 12];
        for (i, s) in out.iter_mut().enumerate() { *s = Status::from_bits(bits >> (i * 2)); }
        Ok(out)
    }

    /// Numbers every peripheral waiting at device 0: reads its id, gives it the
    /// lowest free number. Returns how many were numbered into `out`.
    pub fn enumerate(&mut self, m: &mut impl Mmio, out: &mut [Peripheral]) -> Result<usize, Error> {
        let mut n = 0;
        // Each pass numbers one; a bus can hold at most MAX_DEVICES.
        for _ in 0..MAX_DEVICES {
            if self.ping(m)?[0] != Status::Attached { break; }
            let mut id = [0u8; 6];
            for (i, b) in id.iter_mut().enumerate() {
                match self.read(m, 0, SCP_DEVID_0 + i as u32)? { Reply::Ack(v) => *b = v, _ => return Ok(n) }
            }
            let Some(number) = (1..=MAX_DEVICES).find(|d| self.numbers & 1 << d == 0) else { break };
            // It answers the write as device 0, or has already moved to its number.
            let took = matches!(self.write(m, 0, SCP_DEVNUMBER, number)?, Reply::Ack(_));
            if !took && self.ping(m)?[number as usize] != Status::Attached {
                break;
            }
            self.numbers |= 1 << number;
            if n < out.len() { out[n] = Peripheral { number, id: DeviceId::from_bytes(id) }; }
            n += 1;
        }
        Ok(n)
    }

    /// Readies a numbered peripheral the way the bus core does on attach (Linux
    /// `sdw_initialize_slave`, with the AMD manager's quirks
    /// `CLEAR_INITIAL_CLASH | CLEAR_INITIAL_PARITY`): clock base and scale for
    /// both banks, stale clash/parity flags cleared, SCP and DP0 interrupts on.
    pub fn initialize(&self, m: &mut impl Mmio, device: u8, link: &Link, setup: &PeripheralSetup) -> Result<(), Error> {
        let ok = |r: Reply| match r { Reply::Ack(v) => Ok(v), _ => Err(Error::Nak) };
        if setup.clock_scaling {
            let (base, index) = clock_scale(MCLK_HZ, link.max_clock_hz).ok_or(Error::Unsupported(0))?;
            ok(self.write(m, device, SCP_BUS_CLOCK_BASE, base)?)?;
            ok(self.write(m, device, SCP_BUSCLOCK_SCALE_B0, index)?)?;
            ok(self.write(m, device, SCP_BUSCLOCK_SCALE_B1, index)?)?;
        }
        if ok(self.read(m, device, SCP_INT1)?)? & SCP_INT1_BUS_CLASH != 0 {
            ok(self.write(m, device, SCP_INT1, SCP_INT1_BUS_CLASH)?)?;
        }
        if !setup.invalid_initial_parity && ok(self.read(m, device, SCP_INT1)?)? & SCP_INT1_PARITY != 0 {
            ok(self.write(m, device, SCP_INT1, SCP_INT1_PARITY)?)?;
        }
        let mask = ok(self.read(m, device, SCP_INTMASK1)?)?;
        ok(self.write(m, device, SCP_INTMASK1, mask | setup.scp_int1_mask)?)?;
        if let Some(imp) = setup.dp0_imp_def {
            let want = imp | DP0_INT_PORT_READY | DP0_INT_BRA_FAILURE;
            let mask = ok(self.read(m, device, DP0_INTMASK)?)?;
            ok(self.write(m, device, DP0_INTMASK, mask | want)?)?;
        }
        Ok(())
    }

    /// A port's interrupt register cleared the way Linux's bus does
    /// (`sdw_handle_dp0_interrupt`, `sdw_handle_port_interrupt`): every flag it knows
    /// is written back, reserved bits and DP0's SDCA cascade are left alone, and it
    /// re-reads until the flags it first saw are gone (at most [`ALERT_RETRY`] times).
    fn port_interrupt(&self, m: &mut impl Mmio, device: u8, port: u32) -> Result<(), Error> {
        let ok = |r: Reply| match r { Reply::Ack(v) => Ok(v), _ => Err(Error::Nak) };
        let (addr, known) = if port == 0 { (DP0_INT, DP0_INTERRUPTS) } else { (0x100 * port, DPN_INTERRUPTS) };
        let keep = if port == 0 { DP0_INTERRUPTS | DP0_SDCA_CASCADE } else { DPN_INTERRUPTS };
        let mut status = ok(self.read(m, device, addr)?)?;
        for _ in 0..ALERT_RETRY {
            let clear = status & !keep | status & known;
            ok(self.write(m, device, addr, clear)?)?;
            status &= ok(self.read(m, device, addr)?)?;
            if status & known == 0 { break; }
        }
        Ok(())
    }

    /// A peripheral reported Alert: its interrupts handled the way Linux's
    /// `sdw_handle_slave_alerts` does. Reads SCP_INT1, SCP_INTSTAT2/3 and (an SDCA
    /// part, `class != 0`) DP0_INT; clears parity, bus clash and implementation-defined
    /// flags and every port's interrupts; calls `notify(m, sdca_cascade)` when the
    /// codec must look (an SDCA cascade, or an implementation-defined interrupt it
    /// unmasked in `scp_int1_mask`), before acknowledging SCP_INT1; and repeats while
    /// anything is still pending, at most [`ALERT_RETRY`] times. The codec clears its
    /// own SDCA flags in `notify`.
    pub fn alert<M: Mmio>(&self, m: &mut M, device: u8, class: u8, scp_int1_mask: u8,
        mut notify: impl FnMut(&mut M, bool) -> Result<(), Error>) -> Result<(), Error>
    {
        let ok = |r: Reply| match r { Reply::Ack(v) => Ok(v), _ => Err(Error::Nak) };
        let read = |s: &Self, m: &mut M| -> Result<(u8, [u8; 2], bool), Error> {
            let int1 = ok(s.read(m, device, SCP_INT1)?)?;
            let buf2 = [ok(s.read(m, device, SCP_INTSTAT2)?)?, ok(s.read(m, device, SCP_INTSTAT2 + 1)?)?];
            let cascade = class != 0 && ok(s.read(m, device, DP0_INT)?)? & DP0_SDCA_CASCADE != 0;
            Ok((int1, buf2, cascade))
        };
        let (mut int1, mut buf2, mut cascade) = read(self, m)?;
        let mut clear = 0u8;
        for _ in 0..ALERT_RETRY {
            let mut tell = cascade;
            clear |= int1 & (SCP_INT1_PARITY | SCP_INT1_BUS_CLASH | SCP_INT1_IMPL_DEF);
            if int1 & SCP_INT1_IMPL_DEF != 0 && scp_int1_mask & SCP_INT1_IMPL_DEF != 0 { tell = true; }
            for bit in 0..4 { if int1 >> 3 & 1 << bit != 0 { self.port_interrupt(m, device, bit)?; } }
            if int1 & SCP_INT1_SCP2_CASCADE != 0 {
                for bit in 0..7 { if buf2[0] & SCP_INTSTAT2_PORT4_10 & 1 << bit != 0 { self.port_interrupt(m, device, bit + 4)?; } }
            }
            if buf2[0] & SCP_INTSTAT2_SCP3_CASCADE != 0 {
                for bit in 0..4 { if buf2[1] & SCP_INTSTAT3_PORT11_14 & 1 << bit != 0 { self.port_interrupt(m, device, bit + 11)?; } }
            }
            if tell { notify(m, cascade)?; }
            ok(self.write(m, device, SCP_INT1, clear)?)?;
            (int1, buf2, cascade) = read(self, m)?;
            if int1 == 0 && buf2 == [0, 0] && !cascade { break; }
        }
        Ok(())
    }

    /// Takes and clears this manager's state-change interrupt: (0to7, 8to11).
    pub fn take_state_change(&self, m: &mut impl Mmio) -> (u32, u32) {
        let hi = self.r(m, STATE_CHANGE_STATUS_8TO11);
        let lo = self.r(m, STATE_CHANGE_STATUS_0TO7);
        self.w(m, STATE_CHANGE_STATUS_8TO11, 0);
        self.w(m, STATE_CHANGE_STATUS_0TO7, 0);
        (lo, hi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disco_props_apply_and_round_trip() {
        let mut d = DiscoProps::default();
        assert_eq!(d.power_mode, PowerMode::PowerOff);
        assert!(!d.wake_en);

        assert!(d.apply("amd-sdw-power-mode", 1));
        assert!(d.apply("amd-sdw-wakeup-enable", 1));
        assert!(d.apply("mipi-sdw-clock-stop-mode1-supported", 1));
        assert!(d.apply("mipi-sdw-simplified-clockstopprepare-sm-supported", 1));
        assert!(d.apply("mipi-sdw-max-clock-frequency", 12_000_000));
        assert!(!d.apply("unrelated-prop", 42));

        assert_eq!(d.power_mode, PowerMode::ClockStop);
        assert!(d.wake_en);
        assert!(d.clock_stop_mode1);
        assert!(d.clock_stop_simple);
        assert_eq!(d.max_clock_hz, 12_000_000);

        assert_eq!(DiscoProps::decode(d.encode()), d);

        d.apply("amd-sdw-power-mode", 0);
        assert_eq!(d.power_mode, PowerMode::Keep);
        assert_eq!(DiscoProps::decode(d.encode()), d);
    }
}
