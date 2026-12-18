// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The lease kind table BOOT applies: every kind is recognised again from the class
//! word its lease carries, and its register prefix fits the view it may be given.
use sex_pdx::lease_kind::{Kind, CLASS_AHCI, CLASS_HDA, GENERIC};
use sex_pdx::pci_command as c;

const ALL: [(Kind, u32); 10] = [
    (Kind::Hda, 0x04_03_00),
    (Kind::Ahci, 0x01_06_01),
    (Kind::Wifi, 0x02_80_00),
    (Kind::WifiRtw, 0x02_80_00),
    (Kind::WifiMt76, 0x02_80_00),
    (Kind::SerialIo, 0x0c_80_00),
    (Kind::Thunderbolt, 0x0c_03_40),
    (Kind::NvidiaGpu, 0x03_00_00),
    (Kind::Generic, 0x08_80_00),
    (Kind::Acp, 0x04_80_00),
];

#[test]
fn a_lease_names_its_own_kind() {
    for (kind, code) in ALL {
        let vendor = match kind { Kind::WifiRtw => 0x10ec, Kind::WifiMt76 => 0x14c3, _ => 0x8086 };
        assert_eq!(Kind::of_device(kind.class(code), vendor), Some(kind), "{kind:?}");
    }
    // The class word alone names Wi-Fi; the vendor picks Realtek's or MediaTek's shape.
    assert_eq!(Kind::of_class(Kind::WifiRtw.class(0x02_80_00)), Some(Kind::Wifi));
    assert_eq!((Kind::wifi(0x8086), Kind::wifi(0x10ec), Kind::wifi(0x14c3), Kind::wifi(0x0b48)),
        (Kind::Wifi, Kind::WifiRtw, Kind::WifiMt76, Kind::WifiMt76));
    // The programming interface survives where the driver reads it, and only there.
    assert_eq!(Kind::Hda.class(0x04_03_80), CLASS_HDA | 0x80);
    assert_eq!(Kind::Ahci.class(0x01_06_01), CLASS_AHCI);
    assert_eq!(Kind::Generic.class(0x02_00_00), GENERIC | 0x02_00_00);
    // IDE and RAID SATA are not AHCI; an ordinary NIC or NVMe is no class lease.
    for other in [0x01_06_00, 0x01_04_00, 0x02_00_00, 0x01_08_02, 0x0c_03_30] {
        assert_eq!(Kind::of_class(other), None, "{other:#x}");
    }
}

#[test]
fn every_kind_fits_its_view_and_names_its_pool() {
    for (kind, _) in ALL {
        assert!(kind.registers_end() <= kind.view_max(), "{kind:?}");
        assert!(kind.registers_end() >= 0x100, "{kind:?}");
        assert_eq!(kind.bar(), match kind { Kind::Ahci => 5, Kind::WifiRtw => 2, _ => 0 });
        let (region, bytes) = kind.dma();
        // Only Serial IO has no DMA, and so only it may not set bus mastering.
        assert_eq!(bytes == 0, kind == Kind::SerialIo, "{kind:?}");
        assert_eq!(region == 0, kind == Kind::SerialIo, "{kind:?}");
        assert_eq!(kind.command_bits(), if kind == Kind::SerialIo { c::MEMORY } else { c::NIC_BITS });
    }
    // Pools that share a service with another driver sit in their own slots.
    assert_eq!(Kind::Wifi.dma_slot(), c::SLOT_WIFI_DMA);
    assert_eq!(Kind::WifiRtw.dma_slot(), c::SLOT_WIFI_DMA);
    // Intel's lease is unchanged (x17); Realtek's is BAR2's AX register map and 8 MiB.
    assert_eq!((Kind::Wifi.bar(), Kind::Wifi.registers_end(), Kind::Wifi.view_max(), Kind::Wifi.dma()),
        (0, 0x2000, 64 * 1024, (0x4400, 4 * 1024 * 1024)));
    assert_eq!((Kind::WifiRtw.registers_end(), Kind::WifiRtw.view_max(), Kind::WifiRtw.dma()),
        (0x40020, 0x80000, (0x4400, 8 * 1024 * 1024)));
    assert_eq!((Kind::WifiMt76.bar(), Kind::WifiMt76.registers_end(), Kind::WifiMt76.view_max(), Kind::WifiMt76.dma(), Kind::WifiMt76.dma_slot()),
        (0, 0x10_0000, 0x20_0000, (0x4400, 8 * 1024 * 1024), c::SLOT_WIFI_DMA));
    assert_eq!(Kind::Thunderbolt.dma_slot(), c::SLOT_THUNDERBOLT_DMA);
    assert_eq!(Kind::Hda.dma_slot(), sex_pdx::SLOT_DMA_REGION);
    assert_eq!(Kind::Acp.dma_slot(), sex_pdx::amd_acp::SLOT_DMA);
    // The ACP's view is exactly its registers through the SoundWire page tables.
    assert_eq!((Kind::Acp.registers_end(), Kind::Acp.view_max()), (0x11000, 0x11000));
    // `sex_hwdb::manifest::ACP_SLOT` names the same slot (its tuf_a14 test checks 1021 too).
    assert_eq!(sex_pdx::amd_acp::SLOT, 1021);
    // Parts firmware may leave asleep; AHCI and Thunderbolt are woken by other means.
    let woken: Vec<_> = ALL.iter().filter(|(k, _)| k.wakes()).map(|(k, _)| *k).collect();
    assert_eq!(woken, [Kind::Hda, Kind::Wifi, Kind::WifiRtw, Kind::WifiMt76, Kind::SerialIo, Kind::NvidiaGpu, Kind::Acp]);
}
