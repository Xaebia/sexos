// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The ACP as a whole: which generation, power-up, reset, pins, interrupts.
use crate::{poll, regs as r, Mmio};

/// What went wrong talking to the block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Not an ACP generation this crate drives (the PCI revision).
    Unsupported(u8),
    /// A register never reached the expected value (its offset).
    Timeout(u32),
    /// Reads of all ones: the block is powered off or gone.
    Absent,
    /// The capture ring is not usable: empty, not whole pages, or too many pages.
    Ring,
    /// A SoundWire peripheral refused a command or did not answer.
    Nak,
}

/// The ACP generation, from the PCI revision of `1022:15e2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Generation {
    /// Rev 0x63: Pink Sardine (Phoenix, Hawk Point).
    Acp63,
    /// Rev 0x70: Strix Point, Strix Halo (the ASUS TUF A14). Rev 0x71 is the same
    /// for everything here.
    Acp70,
}

impl Generation {
    pub fn from_revision(revision: u8) -> Result<Self, Error> {
        match revision {
            0x63 => Ok(Generation::Acp63),
            0x70 | 0x71 => Ok(Generation::Acp70),
            other => Err(Error::Unsupported(other)),
        }
    }
    fn power_on(self) -> u32 { match self { Generation::Acp63 => r::PGFSM_POWER_ON_63, Generation::Acp70 => r::PGFSM_POWER_ON_70 } }
    fn status_mask(self) -> u32 { match self { Generation::Acp63 => r::PGFSM_STATUS_MASK_63, Generation::Acp70 => r::PGFSM_STATUS_MASK_70 } }
}

/// What firmware wired to the ACP's pins (its `PIN_CONFIG` value).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pins {
    pub config: u32,
    /// Digital microphones on the PDM inputs.
    pub pdm: bool,
    /// SoundWire links (codecs, amplifiers).
    pub soundwire: bool,
}

impl Pins {
    /// The configurations each generation documents; any other value carries
    /// neither (I2S-only boards, or the block unused).
    pub fn decode(generation: Generation, config: u32) -> Pins {
        let (pdm, soundwire) = match (generation, config) {
            (_, 4 | 5 | 10 | 11) => (true, false),
            (Generation::Acp70, 20) => (true, false),
            (_, 2 | 3) => (false, true),
            (Generation::Acp70, 16) => (false, true),
            (_, 6 | 7 | 8 | 12 | 13 | 14) => (true, true),
            (Generation::Acp70, 17 | 18 | 19) => (true, true),
            _ => (false, false),
        };
        Pins { config, pdm, soundwire }
    }
}

/// What the ACP kept across a system sleep (Linux `snd_acp70_suspend` on a
/// SoundWire machine).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sleep {
    /// `ACP_SW0_PAD_KEEPER_EN` and `ACP_PAD_PULLDOWN_CTRL` as they were, put back if
    /// the block comes back with the keepers off.
    pub pad_keeper: u32,
    pub pad_pulldown: u32,
    /// A SoundWire manager was still enabled: the block was left as it was (only
    /// the DSP clock gate went on), not reset.
    pub soundwire_on: bool,
}

/// Polls 5 µs apart, 2000 times (10 ms): ACP 7.0's longest documented wait.
const TRIES: u32 = 2000;
const STEP_US: u32 = 5;

/// The Audio Coprocessor, through its register BAR.
pub struct Acp<M: Mmio> {
    pub mmio: M,
    pub generation: Generation,
}

impl<M: Mmio> Acp<M> {
    pub fn new(mmio: M, revision: u8) -> Result<Self, Error> {
        Ok(Acp { mmio, generation: Generation::from_revision(revision)? })
    }

    /// Powers every tile on, selects host control, resets the block, takes the DSP's
    /// clock gate off and turns the host interrupt on (errors only; each user adds
    /// its own source). Returns the pins.
    pub fn init(&mut self) -> Result<Pins, Error> {
        if self.mmio.read(r::PGFSM_STATUS) == u32::MAX { return Err(Error::Absent); }
        self.power_on()?;
        self.mmio.write(r::CONTROL, 1);
        self.reset()?;
        self.mmio.write(r::ZSC_DSP_CTRL, 0);
        self.mmio.write(r::EXTERNAL_INTR_ENB, 1);
        self.mmio.write(r::EXTERNAL_INTR_CNTL, r::INTR_ERROR);
        if self.generation == Generation::Acp70
            && (self.mmio.read(r::SW0_WAKE_EN) != 0 || self.mmio.read(r::SW1_WAKE_EN) != 0)
        {
            let v = self.mmio.read(r::EXTERNAL_INTR_CNTL1);
            self.mmio.write(r::EXTERNAL_INTR_CNTL1, v | r::INTR1_SDW_HOST_WAKE_70);
        }
        self.mmio.write(r::PME_EN, 1);
        Ok(self.pins())
    }

    /// Interrupts off and the block reset; on ACP 7.x the DSP clock gate goes back on.
    pub fn deinit(&mut self) -> Result<(), Error> {
        self.disable_interrupts();
        self.reset()?;
        if self.generation == Generation::Acp70 { self.mmio.write(r::ZSC_DSP_CTRL, 1); }
        Ok(())
    }

    /// System suspend of the block (`snd_acp63_suspend` / `snd_acp70_suspend`), after
    /// its SoundWire managers' own: the pads are noted; a manager still enabled (clock
    /// stop) leaves the block alone with the DSP clock gate on, else it is turned off
    /// and reset ([`Acp::deinit`]).
    pub fn suspend(&mut self) -> Result<Sleep, Error> {
        let sleep = Sleep {
            pad_keeper: self.mmio.read(crate::sdw::PAD_KEEPER_EN),
            pad_pulldown: self.mmio.read(crate::sdw::PAD_PULLDOWN_CTRL),
            soundwire_on: self.mmio.read(r::SW0_EN) != 0 || self.mmio.read(r::SW1_EN) != 0,
        };
        if sleep.soundwire_on { self.mmio.write(r::ZSC_DSP_CTRL, 1); } else { self.deinit()?; }
        Ok(sleep)
    }

    /// System resume of the block (`snd_acp63_resume` / `snd_acp70_resume`), before its
    /// managers': a block left alone gets the DSP clock gate off (and on 7.x PME back
    /// on); a reset one is set up again ([`Acp::init`]) and gets its pads back if it
    /// came up with the keepers off.
    pub fn resume(&mut self, sleep: &Sleep) -> Result<(), Error> {
        if sleep.soundwire_on {
            self.mmio.write(r::ZSC_DSP_CTRL, 0);
            if self.generation == Generation::Acp70 { self.mmio.write(r::PME_EN, 1); }
            return Ok(());
        }
        let ok = self.init().map(|_| ());
        if self.mmio.read(crate::sdw::PAD_KEEPER_EN) == 0 {
            self.mmio.write(crate::sdw::PAD_KEEPER_EN, sleep.pad_keeper);
            self.mmio.write(crate::sdw::PAD_PULLDOWN_CTRL, sleep.pad_pulldown);
        }
        ok
    }

    pub fn pins(&mut self) -> Pins { Pins::decode(self.generation, self.mmio.read(r::PIN_CONFIG)) }

    fn power_on(&mut self) -> Result<(), Error> {
        let status = self.mmio.read(r::PGFSM_STATUS);
        if status == 0 { return Ok(()); }
        if status & self.generation.status_mask() != 0 {
            self.mmio.write(r::PGFSM_CONTROL, self.generation.power_on());
        }
        poll(&mut self.mmio, r::PGFSM_STATUS, TRIES, STEP_US, |v| v == 0).map(|_| ())
    }

    /// Soft reset: raise it, wait for the acknowledgement, drop it, wait for zero.
    pub fn reset(&mut self) -> Result<(), Error> {
        self.mmio.write(r::SOFT_RESET, 1);
        poll(&mut self.mmio, r::SOFT_RESET, TRIES, STEP_US, |v| v & r::SOFT_RESET_DONE != 0)?;
        self.mmio.write(r::SOFT_RESET, 0);
        poll(&mut self.mmio, r::SOFT_RESET, TRIES, STEP_US, |v| v == 0).map(|_| ())
    }

    pub fn disable_interrupts(&mut self) {
        self.mmio.write(r::EXTERNAL_INTR_STAT, u32::MAX);
        self.mmio.write(r::EXTERNAL_INTR_CNTL, 0);
        self.mmio.write(r::EXTERNAL_INTR_ENB, 0);
    }

    /// Arms (`on = true`) or masks (`on = false`) ACP host interrupt delivery.
    pub fn arm_interrupts(&mut self, on: bool) {
        if on {
            self.mmio.write(r::EXTERNAL_INTR_ENB, 1);
        } else {
            self.mmio.write(r::EXTERNAL_INTR_ENB, 0);
            let _ = self.take_interrupts();
        }
    }

    /// Takes and clears the pending host interrupts: (`EXTERNAL_INTR_STAT`,
    /// `EXTERNAL_INTR_STAT1`). An error also clears the error reasons.
    pub fn take_interrupts(&mut self) -> (u32, u32) {
        let stat = self.mmio.read(r::EXTERNAL_INTR_STAT);
        let stat1 = self.mmio.read(r::EXTERNAL_INTR_STAT1);
        if stat == u32::MAX { return (0, 0); }
        if stat != 0 { self.mmio.write(r::EXTERNAL_INTR_STAT, stat); }
        if stat1 != 0 { self.mmio.write(r::EXTERNAL_INTR_STAT1, stat1); }
        if stat & r::INTR_ERROR != 0 {
            self.mmio.write(r::SW0_I2S_ERROR_REASON, 0);
            self.mmio.write(r::SW1_I2S_ERROR_REASON, 0);
            self.mmio.write(r::ERROR_STATUS, 0);
        }
        (stat, stat1)
    }
}
