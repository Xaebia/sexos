// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! I2C over a DDC line through DCN's own I2C engine (slice A5d): EDID and
//! SCDC for HDMI, where DP has AUX.
//!
//! The sequence is amdgpu's `dce_i2c_hw.c` as DCN 3.5.1 constructs it
//! (`dcn2_i2c_hw_construct`: setup limit 3, a 538-byte buffer, send-reset
//! length 9, the engine kept powered between commands) with the DCN 3.5.1
//! debug defaults (I2C memory low-power on, 100 kHz for both speeds):
//! `acquire_i2c_hw_engine` (engine free, `dal_ddc_open` putting both pins in
//! hardware mode and the pad in I2C mode, `setup_engine`),
//! `dce_i2c_submit_command_hw` (one hardware transaction per payload; the
//! engine runs when a payload ends a transfer), `release_engine` and
//! `dal_ddc_close`. The software (bit-bang) fallback DC uses when the engine
//! is busy is not written: a busy engine is [`Error::Busy`].

use crate::atom::Host;
use crate::dcn35::{dppclk, get, i2c, update};
use crate::Error;

/// Engine constants from `dcn2_i2c_hw_construct` and `dce_i2c_hw.h`.
pub const SETUP_LIMIT: u32 = 3;
pub const BUFFER_SIZE: u32 = 538;
pub const SEND_RESET_LENGTH: u32 = 9;
pub const TIMEOUT_IN_I2C_CLOCKS: u32 = 32;
/// `dc->caps.i2c_speed_in_khz` and `_hdcp` on DCN 3.5.1, and the speed
/// `amdgpu_dm_i2c_xfer` asks for.
pub const SPEED_KHZ: u32 = 100;
pub const EDID_ADDR: u8 = 0x50;
pub const SEGMENT_ADDR: u8 = 0x30;
pub const SCDC_ADDR: u8 = 0x54;

/// One I2C message: a write or a read at a 7-bit address.
pub enum Msg<'a> { Write(u8, &'a [u8]), Read(u8, &'a mut [u8]) }
impl Msg<'_> {
    fn addr(&self) -> u8 { match self { Msg::Write(a, _) | Msg::Read(a, _) => *a } }
    fn len(&self) -> u32 { match self { Msg::Write(_, d) => d.len() as u32, Msg::Read(_, d) => d.len() as u32 } }
    fn is_read(&self) -> bool { matches!(self, Msg::Read(..)) }
}

/// One DDC line (0-based, DDC1 = 0: the VBIOS path's `ddc`). `crystal_khz`
/// is the VBIOS crystal; it is only used when firmware left
/// MICROSECOND_TIME_BASE_DIV's divider at 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Line { pub line: u32, pub crystal_khz: u32 }

/// The pin state `store_registers` keeps for `restore_registers`.
#[derive(Clone, Copy, Default)]
struct Pin { mask: u32, a: u32, en: u32 }

struct Engine { line: Line, count: u32, used_bytes: u32, used_write: u32, data: Pin, clock: Pin }

/// DCE_I2C_TRANSACTION_ACTION values.
const WRITE: u8 = 0x00;
const READ: u8 = 0x10;
const WRITE_MOT: u8 = 0x40;
const READ_MOT: u8 = 0x50;

impl Engine {
    fn status<H: Host>(m: &mut H) -> u32 { get(m.read(i2c::SW_STATUS), i2c::STATUS) }

    /// `is_engine_available`.
    fn available<H: Host>(&self, m: &mut H) -> bool {
        if get(m.read(i2c::hw_status(self.line.line)), i2c::HW_STATUS) == i2c::USED_BY_HW { return false; }
        get(m.read(i2c::ARBITRATION), i2c::REG_RW_CNTL_STATUS) != i2c::DMCU_ONLY
    }
    /// `is_hw_busy`.
    fn busy<H: Host>(&self, m: &mut H) -> bool {
        if Self::status(m) == i2c::IDLE { return false; }
        !self.available(m)
    }

    /// `store_registers` and hardware mode for one pin (`dal_hw_gpio_open`).
    fn open_pin<H: Host>(m: &mut H, line: u32, bit: u32) -> Pin {
        let p = Pin {
            mask: get(m.read(i2c::gpio_mask(line)), bit),
            a: get(m.read(i2c::gpio_a(line)), bit),
            en: get(m.read(i2c::gpio_en(line)), bit),
        };
        update(m, i2c::gpio_mask(line), &[(bit, 0)]);
        p
    }
    fn close_pin<H: Host>(m: &mut H, line: u32, bit: u32, p: Pin) {
        update(m, i2c::gpio_mask(line), &[(bit, p.mask)]);
        update(m, i2c::gpio_a(line), &[(bit, p.a)]);
        update(m, i2c::gpio_en(line), &[(bit, p.en)]);
    }

    /// `dal_ddc_open(GPIO_MODE_HARDWARE, GPIO_DDC_CONFIG_TYPE_MODE_I2C)`.
    fn open<H: Host>(&mut self, m: &mut H) {
        let l = self.line.line;
        self.data = Self::open_pin(m, l, i2c::DATA_PIN);
        self.clock = Self::open_pin(m, l, i2c::CLK_PIN);
        // hw_ddc set_config, I2C mode, on the data pin's MASK register.
        let regval = m.read(i2c::gpio_mask(l));
        if regval & i2c::DATA_PD_EN == 0 || regval & i2c::CLK_PD_EN == 0 {
            m.write(i2c::gpio_mask(l), regval | i2c::DATA_PD_EN | i2c::CLK_PD_EN);
        }
        if regval & i2c::AUX_PAD_MODE != 0 {
            if self.data.en != 0 || self.clock.en != 0 { m.delay_us(2_000); }
            update(m, i2c::gpio_mask(l), &[(i2c::AUX_PAD_MODE, 0)]);
        }
        update(m, i2c::GPIO_AUX_CTRL_5, &[(i2c::ddc_pad_i2cmode(l), 1)]);
        update(m, i2c::PHY_AUX_CNTL, &[(i2c::aux_pad_rxsel(l), 1)]);
    }
    /// `dal_ddc_close`: clock pin, then data pin.
    fn close<H: Host>(&self, m: &mut H) {
        Self::close_pin(m, self.line.line, i2c::CLK_PIN, self.clock);
        Self::close_pin(m, self.line.line, i2c::DATA_PIN, self.data);
    }

    /// `set_speed`.
    fn set_speed<H: Host>(&self, m: &mut H, speed: u32) {
        if speed == 0 { return; }
        let v = m.read(dppclk::MICROSECOND_TIME_BASE_DIV);
        let base = get(v, dppclk::TIME_BASE_DIV);
        let xtal_div = match get(v, dppclk::XTAL_REF_DIV) { 0 => 2, d => d };
        let reference = if base == 0 { (self.line.crystal_khz >> 1) * 2 } else { base * 1000 };
        let prescale = (reference / xtal_div) / speed;
        update(m, i2c::speed(self.line.line), &[(i2c::PRESCALE, prescale), (i2c::THRESHOLD, 2),
            (i2c::START_STOP_TIMING_CNTL, if speed > 50 { 2 } else { 1 })]);
    }

    /// `acquire_engine` (arbitration with the DMCU/DMUB side).
    fn arbitrate<H: Host>(m: &mut H) -> bool {
        match get(m.read(i2c::ARBITRATION), i2c::REG_RW_CNTL_STATUS) {
            i2c::USED_BY_SW => return true,
            i2c::USED_BY_HW => return false,
            _ => {}
        }
        update(m, i2c::ARBITRATION, &[(i2c::SW_USE_I2C_REG_REQ, 1)]);
        get(m.read(i2c::ARBITRATION), i2c::REG_RW_CNTL_STATUS) == i2c::USED_BY_SW
    }

    /// `setup_engine`.
    fn setup<H: Host>(&mut self, m: &mut H) -> bool {
        let l = self.line.line;
        update(m, i2c::CONTROL, &[(i2c::SOFT_RESET, 0)]);
        update(m, i2c::DIO_MEM_PWR_CTRL, &[(i2c::I2C_LIGHT_SLEEP_FORCE, 0)]);
        for _ in 0..5 { if m.read(i2c::DIO_MEM_PWR_STATUS) & i2c::I2C_MEM_PWR_STATE == 0 { break; } }
        update(m, i2c::setup(l), &[(i2c::CLK_EN, 1)]);
        if !Self::arbitrate(m) { return false; }
        self.set_speed(m, SPEED_KHZ);
        update(m, i2c::CONTROL, &[(i2c::GO, 0), (i2c::SEND_RESET, 0), (i2c::SW_STATUS_RESET, 1), (i2c::TRANSACTION_COUNT, 0),
            (i2c::DDC_SELECT, l)]);
        update(m, i2c::setup(l), &[(i2c::TIME_LIMIT, SETUP_LIMIT), (i2c::SEND_RESET_LENGTH, SEND_RESET_LENGTH), (i2c::ENABLE, 1)]);
        update(m, i2c::ARBITRATION, &[(i2c::NO_QUEUED_SW_GO, 0)]);
        true
    }

    /// `release_engine` (the engine stays enabled: keep-power-up count 1).
    fn release<H: Host>(&self, m: &mut H) {
        if Self::status(m) == i2c::USED_BY_SW {
            update(m, i2c::CONTROL, &[(i2c::SOFT_RESET, 1), (i2c::SW_STATUS_RESET, 1)]);
        } else {
            update(m, i2c::CONTROL, &[(i2c::SW_STATUS_RESET, 1)]);
        }
        self.set_speed(m, SPEED_KHZ);
        update(m, i2c::ARBITRATION, &[(i2c::SW_DONE_USING_I2C_REG, 1)]);
        // cntl_stuck_hw_workaround
        if get(m.read(i2c::ARBITRATION), i2c::REG_RW_CNTL_STATUS) == i2c::USED_BY_SW {
            update(m, i2c::ARBITRATION, &[(i2c::SW_DONE_USING_I2C_REG, 1)]);
            let _ = m.read(i2c::ARBITRATION);
        }
        update(m, i2c::DIO_MEM_PWR_CTRL, &[(i2c::I2C_LIGHT_SLEEP_FORCE, 1)]);
    }

    /// `process_transaction`: queue one payload; true when it ends the transfer.
    fn queue<H: Host>(&mut self, m: &mut H, action: u8, address: u8, data: &[u8], len: u32) -> Result<bool, Error> {
        if self.busy(m) { return Err(Error::Busy); }
        let last = self.count == 3 || action == WRITE || action & READ != 0;
        update(m, i2c::transaction(self.count), &[(i2c::T_STOP_ON_NACK, 1), (i2c::T_START, 1),
            (i2c::T_RW, (action & READ != 0) as u32), (i2c::T_COUNT, len), (i2c::T_STOP, last as u32)]);
        let first = self.count == 0;
        let mut value = crate::dcn35::field(0, i2c::D_RW, 0);
        value = crate::dcn35::field(value, i2c::D_DATA, address as u32);
        if first {
            value = crate::dcn35::field(value, i2c::D_INDEX, 0);
            value = crate::dcn35::field(value, i2c::D_INDEX_WRITE, 1);
            self.used_write = 0;
        }
        m.write(i2c::DATA, value);
        self.used_write += 1;
        let mut remaining = len;
        if action & READ == 0 {
            for &b in data {
                let v = crate::dcn35::field(crate::dcn35::field(value, i2c::D_INDEX_WRITE, 0), i2c::D_DATA, b as u32);
                m.write(i2c::DATA, v);
                self.used_write += 1;
                remaining -= 1;
            }
        }
        self.count += 1;
        // amdgpu adds what is left of the length: 0 after a write, the length after a read.
        self.used_bytes += remaining + 1;
        Ok(last)
    }

    /// `execute_transaction`.
    fn execute<H: Host>(&mut self, m: &mut H) {
        update(m, i2c::setup(self.line.line), &[(i2c::DATA_DRIVE_EN, 0), (i2c::CLK_DRIVE_EN, 0), (i2c::DATA_DRIVE_SEL, 0),
            (i2c::INTRA_TRANSACTION_DELAY, 0), (i2c::INTRA_BYTE_DELAY, 0)]);
        update(m, i2c::CONTROL, &[(i2c::SOFT_RESET, 0), (i2c::SW_STATUS_RESET, 0), (i2c::SEND_RESET, 0), (i2c::GO, 0),
            (i2c::TRANSACTION_COUNT, self.count - 1)]);
        update(m, i2c::CONTROL, &[(i2c::GO, 1)]);
        self.count = 0;
        self.used_bytes = 0;
    }

    /// `get_channel_status`: `Ok(true)` while the engine runs.
    fn channel<H: Host>(m: &mut H) -> Result<bool, Error> {
        let v = m.read(i2c::SW_STATUS);
        if get(v, i2c::STATUS) == i2c::USED_BY_SW { Ok(true) }
        else if v & i2c::STOPPED_ON_NACK != 0 { Err(Error::Nak) }
        else if v & i2c::TIMEOUT != 0 { Err(Error::Timeout(i2c::SW_STATUS)) }
        else if v & i2c::ABORTED != 0 { Err(Error::Garbled) }
        else { Ok(false) }
    }

    /// `dce_i2c_hw_engine_submit_payload`.
    fn payload<H: Host>(&mut self, m: &mut H, msg: &mut Msg<'_>, mot: bool) -> Result<(), Error> {
        let len = msg.len();
        if len >= BUFFER_SIZE - self.used_bytes { return Err(Error::BadArgument); }
        let action = match (msg.is_read(), mot) { (true, true) => READ_MOT, (true, false) => READ, (false, true) => WRITE_MOT, (false, false) => WRITE };
        let address = (msg.addr() << 1) | msg.is_read() as u8;
        // get_transaction_timeout_hw(length + 1)
        let period = (1000 * TIMEOUT_IN_I2C_CLOCKS) / SPEED_KHZ;
        let stretches = 1 + ((len + 1) << 3) + 1 + (self.used_bytes << 3) + (self.count << 1);
        let timeout = period * stretches;
        // submit_channel_request_hw
        let data: &[u8] = match msg { Msg::Write(_, d) => d, Msg::Read(..) => &[] };
        if self.queue(m, action, address, data, len)? {
            if self.busy(m) { return Err(Error::Busy); }
            update(m, i2c::CONTROL, &[(i2c::SW_STATUS_RESET, 1)]);
            self.execute(m);
        }
        // dce_i2c_hw_engine_wait_on_operation_result(ENGINE_BUSY)
        let mut i = 0;
        loop {
            if !Self::channel(m)? { break; }
            m.delay_us(1);
            i += 1;
            if i >= timeout { return Err(Error::Timeout(i2c::SW_STATUS)); }
        }
        if let Msg::Read(_, buf) = msg {
            // process_channel_reply
            crate::dcn35::set(m, i2c::DATA, &[(i2c::D_INDEX, self.used_write), (i2c::D_RW, 1), (i2c::D_INDEX_WRITE, 1)]);
            for b in buf.iter_mut() { *b = get(m.read(i2c::DATA), i2c::D_DATA) as u8; }
        }
        Ok(())
    }
}

/// One I2C transfer (`dce_i2c_submit_command` on the hardware engine): every
/// message but the last continues the transfer (no stop).
pub fn transfer<H: Host>(m: &mut H, line: Line, msgs: &mut [Msg<'_>]) -> Result<(), Error> {
    let mut e = Engine { line, count: 0, used_bytes: 0, used_write: 0, data: Pin::default(), clock: Pin::default() };
    // acquire_i2c_hw_engine
    if !e.available(m) { return Err(Error::Busy); }
    e.open(m);
    if !e.setup(m) {
        e.release(m);
        return Err(Error::Busy);
    }
    // dce_i2c_submit_command_hw
    e.set_speed(m, SPEED_KHZ);
    let n = msgs.len();
    let mut r = Ok(());
    for (k, msg) in msgs.iter_mut().enumerate() {
        if let Err(err) = e.payload(m, msg, k + 1 != n) { r = Err(err); break; }
    }
    e.release(m);
    e.close(m);
    r
}

/// DRM's `drm_do_probe_ddc_edid` for one 128-byte block (segment pointer
/// first for blocks 2 and up), five tries.
pub fn read_edid_block<H: Host>(m: &mut H, line: Line, block: u8, out: &mut [u8]) -> Result<(), Error> {
    let start = [block.wrapping_mul(128)];
    let segment = [block >> 1];
    let mut last = Err(Error::Nak);
    for _ in 0..5 {
        last = if segment[0] != 0 {
            transfer(m, line, &mut [Msg::Write(SEGMENT_ADDR, &segment), Msg::Write(EDID_ADDR, &start), Msg::Read(EDID_ADDR, &mut out[..128])])
        } else {
            transfer(m, line, &mut [Msg::Write(EDID_ADDR, &start), Msg::Read(EDID_ADDR, &mut out[..128])])
        };
        if last.is_ok() { break; }
    }
    last
}

/// The EDID: base block, then as many extensions as it lists and `out` holds.
/// Returns the bytes read (a multiple of 128).
pub fn read_edid<H: Host>(m: &mut H, line: Line, out: &mut [u8]) -> Result<usize, Error> {
    if out.len() < 128 { return Err(Error::BadArgument); }
    read_edid_block(m, line, 0, &mut out[..128])?;
    let blocks = (1 + out[126] as usize).min(out.len() / 128);
    for b in 1..blocks {
        read_edid_block(m, line, b as u8, &mut out[b * 128..(b + 1) * 128])?;
    }
    Ok(blocks * 128)
}

/// `link_query_ddc_data` with a read: write the offset, read `buf`.
pub fn scdc_read<H: Host>(m: &mut H, line: Line, offset: u8, buf: &mut [u8]) -> Result<(), Error> {
    transfer(m, line, &mut [Msg::Write(SCDC_ADDR, &[offset]), Msg::Read(SCDC_ADDR, buf)])
}
/// `link_query_ddc_data` with nothing to read: one write of offset and value.
pub fn scdc_write<H: Host>(m: &mut H, line: Line, offset: u8, value: u8) -> Result<(), Error> {
    transfer(m, line, &mut [Msg::Write(SCDC_ADDR, &[offset, value])])
}

/// `write_scdc_data` (called from `enable_link_hdmi` before the TMDS PHY):
/// clear FRL, clear the update flag, announce source version 1 to a version-1
/// sink, and set TMDS_CONFIG (scrambling, and the 1/40 clock above 340 MHz).
pub fn write_scdc<H: Host>(m: &mut H, line: Line, pixel_khz: u32, lte_340_scramble: bool) -> Result<(), Error> {
    let mut b = [0u8];
    // hdmi_frl_LTS_clear_Link_Setting (SCDC 0x31: FRL_Rate in bits 3:0)
    scdc_read(m, line, 0x31, &mut b)?;
    if b[0] & 0x0F != 0 { scdc_write(m, line, 0x31, 0)?; }
    // hdmi_frl_clear_Update_flag (SCDC 0x10 bit 5: FLT_update)
    scdc_read(m, line, 0x10, &mut b)?;
    if b[0] & 0x20 != 0 { scdc_write(m, line, 0x10, 0x20)?; }
    // Sink version (0x01) and source version (0x02)
    scdc_read(m, line, 0x01, &mut b)?;
    if b[0] == 1 { scdc_write(m, line, 0x02, 1)?; }
    let tmds = if pixel_khz > 340_000 { 3 } else if lte_340_scramble { 1 } else { 0 };
    scdc_write(m, line, 0x20, tmds)
}

/// `read_scdc_data` after the TMDS output is on: TMDS_CONFIG, and when it
/// says scrambling, the scrambler status and the status flags.
pub fn read_scdc<H: Host>(m: &mut H, line: Line) -> Result<(u8, u8), Error> {
    let mut cfg = [0u8];
    scdc_read(m, line, 0x20, &mut cfg)?;
    let mut status = [0u8];
    if cfg[0] & 1 != 0 {
        scdc_read(m, line, 0x21, &mut status)?;
        let mut flags = [0u8];
        scdc_read(m, line, 0x40, &mut flags)?;
    }
    Ok((cfg[0], status[0]))
}
