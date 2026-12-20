// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! ZimaBoard 2 (Twin Lake N150) and ZimaCube / ZimaCube Pro (Alder Lake-U) hardware census.
use sex_hwdb::{describe, manifest, Id, Service, Support};

fn id(vendor: u16, device: u16, class: u8, subclass: u8, prog_if: u8) -> Id {
    Id { vendor, device, class, subclass, prog_if, revision: 0 }
}

#[test]
fn zimaboard_2_parts_are_classified_and_claimed() {
    // Intel Twin Lake N150 UHD, dual I226-V 2.5GbE, SoC SATA AHCI, eMMC SDHCI, xHCI.
    let i226 = id(0x8086, 0x125c, 2, 0, 0);
    assert_eq!(describe(i226).support, Support::Driven);
    assert_eq!(manifest::claim(i226).map(|(m, e)| (m.service, e.lease)), Some((Service::Net, manifest::Lease::Nic)));

    let sata = id(0x8086, 0x54d3, 1, 6, 1);
    assert_eq!(describe(sata).support, Support::Driven);
    assert_eq!(manifest::claim(sata).map(|(m, e)| (m.service, e.lease)), Some((Service::Drive, manifest::Lease::Ahci)));

    let emmc = id(0x8086, 0x54c4, 8, 5, 1);
    assert_eq!(describe(emmc).support, Support::InProgress);

    let igpu = id(0x8086, 0x46d4, 3, 0, 0);
    assert_eq!(describe(igpu).support, Support::Firmware);
}

#[test]
fn zimacube_pro_parts_are_classified_and_claimed() {
    // ASM1166 6-port SATA AHCI, ASM2824 PCIe switch, NVMe SSD, dual I226-V, AQC113 10GbE, TB4 NHI.
    let asm1166 = id(0x1b21, 0x1166, 1, 6, 1);
    assert_eq!(describe(asm1166).support, Support::Driven);
    assert_eq!(manifest::claim(asm1166).map(|(m, e)| (m.service, e.lease)), Some((Service::Drive, manifest::Lease::Ahci)));

    let asm2824 = id(0x1b21, 0x2824, 6, 4, 0);
    assert_eq!(describe(asm2824).support, Support::Platform);

    let tb4 = id(0x8086, 0x463e, 0x0c, 3, 0x40);
    assert_eq!(describe(tb4).support, Support::InProgress);
    assert_eq!(manifest::claim(tb4).map(|(m, e)| (m.service, e.lease)), Some((Service::Usb, manifest::Lease::Thunderbolt)));

    let aqc113 = id(0x1d6a, 0x04c0, 2, 0, 0);
    assert_eq!(describe(aqc113).support, Support::Planned);
}
