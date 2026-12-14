// SPDX-License-Identifier: GPL-3.0-only
//! Intel PCH GPIO pads (Tiger Lake and Alder Lake): where a `GpioInt` pin lives and
//! whether firmware already wired that pad straight to an I/O APIC line.
//!
//! A touchpad's `_CRS` names its interrupt as a pin on the GPIO controller
//! (`\_SB.GPI0`, `_HID` `INT34C6` on the Alienware x17 R1's Tiger Lake-H PCH). That pin
//! number is the controller's *GPIO number*, not a register index: each chip splits
//! its pads into communities (one `Memory32Fixed` each in the controller's `_CRS`, in
//! order) and pad groups, and each group's GPIO numbers start at a 32-aligned base.
//! The tables below map one to the other. Pad group boundaries are hardware facts,
//! read from Linux's `drivers/pinctrl/intel/pinctrl-{tigerlake,alderlake}.c` as a
//! reference (docs/BRIDGE_LEDGER.md table 2); no code came from there.
//!
//! Each pad has a configuration block (`PADCFG`, at the community's `PADBAR` offset,
//! 16 bytes a pad from revision 0x94, else 8). Firmware routes touchpad pads to the
//! I/O APIC on most boards (Intel's reference code sets `GpioIntApic` with input
//! inversion and writes the line into `INTSEL`). When it did, the pad's interrupt is a
//! plain I/O APIC line and needs no GPIO driver at all: [`Pad::apic_line`]. This module
//! only *reads* pads.

/// One pad group: first and last pad (chip-wide numbering) and its first GPIO number,
/// `None` for groups firmware never names (JTAG, SPI, HVCMOS).
type Group = (u16, u16, Option<u16>);

/// A PCH GPIO controller: its pad groups, community by community.
#[derive(Clone, Copy, Debug)]
pub struct Chip {
    pub name: &'static str,
    communities: &'static [&'static [Group]],
    pub regs: Regs,
}

/// A community's ownership, lock and interrupt registers (offsets from its base).
/// Linux `<SOC>_PAD_OWN`, `_PADCFGLOCK`, `_HOSTSW_OWN`, `_GPI_IS`, `_GPI_IE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Regs {
    pub pad_own: u32,
    pub padcfglock: u32,
    pub hostsw_own: u32,
    pub gpi_is: u32,
    pub gpi_ie: u32,
}

const TGL_LP_REGS: Regs = Regs { pad_own: 0x020, padcfglock: 0x080, hostsw_own: 0x0b0, gpi_is: 0x100, gpi_ie: 0x120 };
const TGL_H_REGS: Regs = Regs { pad_own: 0x020, padcfglock: 0x090, hostsw_own: 0x0c0, gpi_is: 0x100, gpi_ie: 0x120 };
const ADL_S_REGS: Regs = Regs { pad_own: 0x0a0, padcfglock: 0x110, hostsw_own: 0x150, gpi_is: 0x200, gpi_ie: 0x220 };
const ADL_N_REGS: Regs = Regs { pad_own: 0x020, padcfglock: 0x080, hostsw_own: 0x0b0, gpi_is: 0x100, gpi_ie: 0x120 };

/// Where one pad's interrupt, ownership and lock bits sit in its community.
/// Linux: `reg_num` is the group's index in its community, `padgroup_offset` the pad's
/// place in the group; `PAD_OWN` has 4 bits a pad, 8 pads a register, and each group
/// starts on a register of its own (`padown_num`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IrqBit {
    pub community: usize,
    /// The pad group's register index (`reg_num`).
    pub gpp: u8,
    /// The pad's bit in that group's `GPI_IS`/`GPI_IE`/`HOSTSW_OWN`/`PADCFGLOCK` words.
    pub bit: u8,
    /// Byte offset of the pad's `PAD_OWN` word from `Regs::pad_own`, and its nibble's shift.
    pub pad_own: u32,
    pub pad_own_shift: u8,
}

impl IrqBit {
    pub fn mask(&self) -> u32 { 1 << self.bit }
    pub fn gpi_is(&self, r: &Regs) -> u32 { r.gpi_is + self.gpp as u32 * 4 }
    pub fn gpi_ie(&self, r: &Regs) -> u32 { r.gpi_ie + self.gpp as u32 * 4 }
    pub fn hostsw_own(&self, r: &Regs) -> u32 { r.hostsw_own + self.gpp as u32 * 4 }
    /// `PADCFGLOCK` then `PADCFGLOCKTX` (Linux `intel_pad_locked`).
    pub fn padcfglock(&self, r: &Regs) -> (u32, u32) { let a = r.padcfglock + self.gpp as u32 * 8; (a, a + 4) }
    pub fn pad_own(&self, r: &Regs) -> u32 { r.pad_own + self.pad_own }
}

/// What the ownership and lock registers say about a pad, as Linux reads them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Owner {
    /// `PAD_OWN` nibble 0: the host owns the pad, not the CSME or ISH.
    pub host: bool,
    /// `HOSTSW_OWN` bit set: GPIO-driver mode, so `GPI_IS` follows the pad.
    /// Clear is ACPI mode, where Linux refuses the pad as an interrupt.
    pub driver_mode: bool,
    /// `PADCFGLOCK`: the pad's configuration (all but TX state) cannot be changed.
    pub locked: bool,
}

impl Owner {
    /// Read from the four words at [`IrqBit::pad_own`], [`IrqBit::hostsw_own`] and
    /// [`IrqBit::padcfglock`] (first word).
    pub fn read(bit: &IrqBit, pad_own: u32, hostsw_own: u32, padcfglock: u32) -> Owner {
        Owner {
            host: (pad_own >> bit.pad_own_shift) & 0xF == 0,
            driver_mode: hostsw_own & bit.mask() != 0,
            locked: padcfglock & bit.mask() != 0,
        }
    }

    /// Linux `intel_gpio_irq_type` + `intel_pad_usable`: whether a GPIO driver may
    /// take the pad as an interrupt.
    pub fn usable(&self) -> bool { self.host && self.driver_mode }
}

const TGL_LP: &[&[Group]] = &[
    &[(0, 25, Some(0)), (26, 41, Some(32)), (42, 66, Some(64))],
    &[(67, 74, Some(96)), (75, 98, Some(128)), (99, 119, Some(160)), (120, 143, Some(192)), (144, 170, Some(224))],
    &[(171, 194, Some(256)), (195, 219, Some(288)), (220, 225, None), (226, 250, Some(320)), (251, 259, None)],
    &[(260, 267, Some(352)), (268, 276, None)],
];

const TGL_H: &[&[Group]] = &[
    &[(0, 24, Some(0)), (25, 44, Some(32)), (45, 70, Some(64)), (71, 78, Some(96))],
    &[(79, 104, Some(128)), (105, 128, Some(160)), (129, 136, Some(192)), (137, 153, Some(224)), (154, 180, Some(256))],
    &[(181, 193, Some(288)), (194, 217, Some(320))],
    &[(218, 241, Some(352)), (242, 251, Some(384)), (252, 266, Some(416))],
    &[(267, 281, Some(448)), (282, 290, None)],
];

const ADL_S: &[&[Group]] = &[
    &[(0, 24, Some(0)), (25, 47, Some(32)), (48, 59, Some(64)), (60, 86, Some(96)), (87, 94, Some(128))],
    &[(95, 118, Some(160)), (119, 126, Some(192)), (127, 150, Some(224))],
    &[(151, 159, None), (160, 175, Some(256)), (176, 199, Some(288))],
    &[(200, 207, Some(320)), (208, 230, Some(352)), (231, 245, Some(384)), (246, 269, Some(416))],
    &[(270, 294, Some(448)), (295, 303, None)],
];

const ADL_N: &[&[Group]] = &[
    &[(0, 25, Some(0)), (26, 41, Some(32)), (42, 66, Some(64))],
    &[(67, 74, Some(96)), (75, 94, Some(128)), (95, 118, Some(160)), (119, 139, Some(192)), (140, 168, Some(224))],
    &[(169, 192, Some(256)), (193, 217, Some(288)), (218, 223, None), (224, 248, Some(320))],
    &[(249, 256, Some(352))],
];

impl Chip {
    /// The chip a GPIO controller's `_HID` names.
    pub fn from_hid(hid: &str) -> Option<Chip> {
        let (name, communities, regs) = match hid {
            // Tiger Lake-LP; INTC1055 is Alder Lake-P, which kept Tiger Lake-LP's pads.
            "INT34C5" | "INTC1055" => ("tgl-lp", TGL_LP, TGL_LP_REGS),
            // Tiger Lake-H (500-series PCH): the Alienware x17 R1.
            "INT34C6" => ("tgl-h", TGL_H, TGL_H_REGS),
            // Alder Lake-S and Raptor Lake-S desktop PCHs.
            "INTC1056" | "INTC1085" => ("adl-s", ADL_S, ADL_S_REGS),
            "INTC1057" => ("adl-n", ADL_N, ADL_N_REGS),
            _ => return None,
        };
        Some(Chip { name, communities, regs })
    }

    /// Community index (= which `Memory32Fixed`) and pad number within it for a
    /// `GpioInt` pin.
    pub fn locate(&self, pin: u16) -> Option<(usize, u16)> {
        for (index, groups) in self.communities.iter().enumerate() {
            let first = groups.first()?.0;
            for &(start, end, base) in groups.iter() {
                let Some(base) = base else { continue };
                if pin >= base && pin - base <= end - start {
                    return Some((index, start + (pin - base) - first));
                }
            }
        }
        None
    }

    pub fn communities(&self) -> usize { self.communities.len() }

    /// The pad's interrupt, ownership and lock bits for a `GpioInt` pin.
    pub fn irq_bit(&self, pin: u16) -> Option<IrqBit> {
        for (community, groups) in self.communities.iter().enumerate() {
            let mut padown_num = 0u32;
            for (gpp, &(start, end, base)) in groups.iter().enumerate() {
                let size = (end - start + 1) as u32;
                if let Some(base) = base {
                    if pin >= base && pin - base <= end - start {
                        let offset = (pin - base) as u32;
                        return Some(IrqBit {
                            community,
                            gpp: gpp as u8,
                            bit: offset as u8,
                            pad_own: padown_num * 4 + offset / 8 * 4,
                            pad_own_shift: (offset % 8 * 4) as u8,
                        });
                    }
                }
                padown_num += (size * 4).div_ceil(32);
            }
        }
        None
    }
}

/// Community register offsets.
pub const REVID: u32 = 0x000;
pub const PADBAR: u32 = 0x00C;

/// Byte offset of pad `pad`'s configuration (DW0; DW1 follows) in its community.
pub fn pad_offset(revid: u32, padbar: u32, pad: u16) -> u32 {
    let stride = if revid >> 16 >= 0x94 { 16 } else { 8 };
    padbar + pad as u32 * stride
}

const PMODE: u32 = 0xF << 10;
const RXDIS: u32 = 1 << 9;
const TXDIS: u32 = 1 << 8;
const ROUTE_IOXAPIC: u32 = 1 << 20;
const ROUTE_SCI: u32 = 1 << 19;
const ROUTE_SMI: u32 = 1 << 18;
const ROUTE_NMI: u32 = 1 << 17;
const RXINV: u32 = 1 << 23;
const RXEVCFG_SHIFT: u32 = 25;

/// An I/O APIC line as the kernel programs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Line {
    pub gsi: u16,
    pub edge: bool,
    pub active_low: bool,
}

/// Why a pad is not usable as an I/O APIC line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotRouted {
    /// The pad is a native function, not a GPIO, or its input buffer is off.
    NotGpioInput,
    /// Firmware left the pad to a GPIO driver (shared controller interrupt) or SCI.
    NotApicRouted,
    /// `INTSEL` names no PCH I/O APIC line above the legacy ones.
    NoLine,
}

/// One pad's configuration words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pad {
    pub dw0: u32,
    pub dw1: u32,
}

impl Pad {
    /// The I/O APIC line this pad drives, given the pin's electrical polarity from
    /// `GpioInt`. The I/O APIC sees the pad after `RXINV`, so an active-low pin that
    /// firmware inverted reaches it active-high. `RXEVCFG` 0 passes the level through;
    /// anything else becomes a pulse, which the I/O APIC must take as an edge.
    pub fn apic_line(&self, pin_active_low: bool) -> Result<Line, NotRouted> {
        if self.dw0 & PMODE != 0 || self.dw0 & RXDIS != 0 { return Err(NotRouted::NotGpioInput); }
        if self.dw0 & ROUTE_IOXAPIC == 0 { return Err(NotRouted::NotApicRouted); }
        let gsi = (self.dw1 & 0xFF) as u16;
        if gsi < 16 { return Err(NotRouted::NoLine); }
        let inverted = self.dw0 & RXINV != 0;
        Ok(Line { gsi, edge: (self.dw0 >> RXEVCFG_SHIFT) & 3 != 0, active_low: pin_active_low != inverted })
    }

    /// `PADCFG0` as Linux writes it when a driver takes the pad as an interrupt
    /// (`intel_gpio_irq_type`, which first runs `intel_gpio_set_gpio_mode`): GPIO mode,
    /// RX on, TX off, no I/O APIC/SCI/SMI/NMI route, `RXEVCFG` level or edge, `RXINV`
    /// for active-low levels and falling edges. Everything else is kept.
    pub fn linux_irq_dw0(&self, edge: bool, active_low: bool) -> u32 {
        let mut v = self.dw0 & !PMODE;
        v = (v & !RXDIS) | TXDIS;
        v &= !(ROUTE_IOXAPIC | ROUTE_SCI | ROUTE_SMI | ROUTE_NMI);
        v = (v & !(3 << RXEVCFG_SHIFT)) | ((edge as u32) << RXEVCFG_SHIFT);
        (v & !RXINV) | if active_low { RXINV } else { 0 }
    }

    /// The pad already is what [`Pad::linux_irq_dw0`] would write: a locked pad can
    /// then still serve the interrupt.
    pub fn is_linux_irq(&self, edge: bool, active_low: bool) -> bool { self.linux_irq_dw0(edge, active_low) == self.dw0 }
}

/// Pins with a pending, enabled interrupt in one group (Linux `intel_gpio_irq`).
pub fn pending(gpi_is: u32, gpi_ie: u32) -> u32 { gpi_is & gpi_ie }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_chips() {
        for (hid, name) in [("INT34C5", "tgl-lp"), ("INTC1055", "tgl-lp"), ("INT34C6", "tgl-h"), ("INTC1056", "adl-s"), ("INTC1085", "adl-s"), ("INTC1057", "adl-n")] {
            assert_eq!(Chip::from_hid(hid).map(|c| c.name), Some(name));
        }
        assert!(Chip::from_hid("INT344B").is_none());
        assert_eq!(Chip::from_hid("INT34C6").unwrap().communities(), 5);
    }

    #[test]
    fn tiger_lake_h_pins() {
        let c = Chip::from_hid("INT34C6").unwrap();
        // GPP_A0 and GPP_B0 sit in community 0.
        assert_eq!(c.locate(0), Some((0, 0)));
        assert_eq!(c.locate(64), Some((0, 45)));
        // GPP_C0..: community 1 starts at pad 79; GPP_C is GPIO 160.. = pads 105..
        assert_eq!(c.locate(160), Some((1, 105 - 79)));
        assert_eq!(c.locate(160 + 23), Some((1, 128 - 79)));
        // GPP_E7 (a common touchpad pin): community 2 (registers of PCH community 3).
        assert_eq!(c.locate(288 + 7), Some((2, 7)));
        // GPP_H/J/K in community 3, GPP_I in 4.
        assert_eq!(c.locate(416 + 14), Some((3, 266 - 218)));
        assert_eq!(c.locate(448), Some((4, 0)));
        // Gaps between a group's last pad and the next base, and past the end, are no pads.
        assert_eq!(c.locate(25), None);
        assert_eq!(c.locate(160 + 24), None);
        assert_eq!(c.locate(448 + 15), None);
        assert_eq!(c.locate(u16::MAX), None);
    }

    #[test]
    fn tiger_lake_lp_skips_unnamed_groups() {
        let c = Chip::from_hid("INT34C5").unwrap();
        // GPP_E0 = GPIO 320 follows the unnamed HVCMOS pads 220..225 in community 2 (pad base 171).
        assert_eq!(c.locate(320), Some((2, 226 - 171)));
        assert_eq!(c.locate(352 + 7), Some((3, 7)));
    }

    #[test]
    fn pad_offsets_follow_revision() {
        assert_eq!(pad_offset(0x0094_0000, 0x700, 7), 0x700 + 7 * 16);
        assert_eq!(pad_offset(0x0093_0000, 0x400, 7), 0x400 + 7 * 8);
    }

    #[test]
    fn apic_routed_pad() {
        // Intel reference touchpad pad: GPIO mode, TX off, RX inverted, level, I/O APIC route, INTSEL 0x5D.
        let pad = Pad { dw0: RXINV | ROUTE_IOXAPIC | 1 << 8, dw1: 0x5D };
        assert_eq!(pad.apic_line(true), Ok(Line { gsi: 0x5D, edge: false, active_low: false }));
        assert_eq!(pad.apic_line(false), Ok(Line { gsi: 0x5D, edge: false, active_low: true }));
        let edge = Pad { dw0: ROUTE_IOXAPIC | 1 << RXEVCFG_SHIFT, dw1: 30 };
        assert_eq!(edge.apic_line(true), Ok(Line { gsi: 30, edge: true, active_low: true }));
    }

    #[test]
    fn x17_touchpad_pad_bits() {
        // x17 R1: GpioInt pin 331 on INT34C6 = GPP_F11 (community 2, group 1, bit 11).
        let c = Chip::from_hid("INT34C6").unwrap();
        let b = c.irq_bit(331).unwrap();
        assert_eq!((b.community, b.gpp, b.bit), (2, 1, 11));
        assert_eq!(c.locate(331), Some((2, 24)));
        assert_eq!(b.gpi_is(&c.regs), 0x104);
        assert_eq!(b.gpi_ie(&c.regs), 0x124);
        assert_eq!(b.hostsw_own(&c.regs), 0x0c4);
        assert_eq!(b.padcfglock(&c.regs), (0x098, 0x09c));
        // GPP_E's 13 pads take two PAD_OWN words; GPP_F11 is in word 1 of GPP_F's.
        assert_eq!(b.pad_own(&c.regs), 0x020 + 2 * 4 + 4);
        assert_eq!(b.pad_own_shift, 12);
        // The x17's logged PADCFG0: GPIO, TX off, RX inverted, level, no route. That is
        // what Linux writes for a level-low GpioInt, so nothing would change.
        let pad = Pad { dw0: 0x4080_0100, dw1: 0x75 };
        assert!(pad.is_linux_irq(false, true));
        assert_eq!(pad.apic_line(true), Err(NotRouted::NotApicRouted));
    }

    #[test]
    fn linux_irq_mode_rewrites_route_and_trigger() {
        let pad = Pad { dw0: 1 << 30 | 2 << 10 | RXDIS | ROUTE_IOXAPIC | ROUTE_SCI, dw1: 0 };
        assert_eq!(pad.linux_irq_dw0(false, true), 1 << 30 | TXDIS | RXINV);
        assert_eq!(pad.linux_irq_dw0(true, false), 1 << 30 | TXDIS | 1 << RXEVCFG_SHIFT);
        assert!(!pad.is_linux_irq(false, true));
    }

    #[test]
    fn ownership_as_linux_reads_it() {
        let c = Chip::from_hid("INT34C6").unwrap();
        let b = c.irq_bit(331).unwrap();
        let o = Owner::read(&b, 0, 1 << 11, 0);
        assert_eq!(o, Owner { host: true, driver_mode: true, locked: false });
        assert!(o.usable());
        // ACPI mode (HOSTSW_OWN clear): GPI_IS never follows the pad.
        assert!(!Owner::read(&b, 0, 0, 0).usable());
        // CSME owns the pad.
        assert!(!Owner::read(&b, 1 << 12, 1 << 11, 0).usable());
        assert!(Owner::read(&b, 0, 1 << 11, 1 << 11).locked);
        assert_eq!(pending(0b1010, 0b0011), 0b0010);
    }

    #[test]
    fn alder_lake_s_registers_and_padown_groups() {
        let c = Chip::from_hid("INTC1056").unwrap();
        // GPP_E3 = GPIO 355: community 3, group 1 (after GPP_S's 8 pads = one PAD_OWN word).
        let b = c.irq_bit(355).unwrap();
        assert_eq!((b.community, b.gpp, b.bit), (3, 1, 3));
        assert_eq!(b.gpi_is(&c.regs), 0x204);
        assert_eq!(b.pad_own(&c.regs), 0x0a0 + 4);
        // Unnamed groups still count for PAD_OWN: GPP_A0 = GPIO 256 follows SPI0's 9 pads (2 words).
        let a = c.irq_bit(256).unwrap();
        assert_eq!((a.community, a.gpp, a.bit, a.pad_own), (2, 1, 0, 8));
        assert!(c.irq_bit(25 + 1000).is_none());
    }

    #[test]
    fn pads_that_are_not_lines() {
        assert_eq!(Pad { dw0: 1 << 10 | ROUTE_IOXAPIC, dw1: 40 }.apic_line(true), Err(NotRouted::NotGpioInput));
        assert_eq!(Pad { dw0: RXDIS | ROUTE_IOXAPIC, dw1: 40 }.apic_line(true), Err(NotRouted::NotGpioInput));
        // GPIO-driver mode: the shared controller interrupt, which needs a GPIO driver.
        assert_eq!(Pad { dw0: RXINV, dw1: 40 }.apic_line(true), Err(NotRouted::NotApicRouted));
        assert_eq!(Pad { dw0: ROUTE_IOXAPIC, dw1: 14 }.apic_line(true), Err(NotRouted::NoLine));
    }
}
