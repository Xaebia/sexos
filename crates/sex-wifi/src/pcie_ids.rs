// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Unified PCIe Wi-Fi adapter probe & hardware capability registry across
//! Intel (`iwlwifi`), MediaTek (`mt7921`/`mt7925` for ASUS TUF A14 RZ717/MT7925),
//! and Realtek (`rtw8852ce` fallback SKU).
//!
//! Kept strictly separate from `rtw_agg.rs` / `rtw_sta.rs` so `#1463` RTL8852CE
//! link-state work remains conflict-free.
//!
//! Hardware register/BAR size assumptions (Rule 9):
//! - MT7925 (`0x14c3:0x7925` / `0x0717` RZ717) requires at least a 2 MiB BAR0
//!   MMIO window for L1+L2 connac3 remap windows (`mt7925/pci.c`).
//! - MT7921/MT7922 (`0x14c3:0x7961`, `0x7922`, `0x0616`) and RTL8852CE (`0x10ec:0xc852`)
//!   require at least a 1 MiB BAR0 window (`mt7921/pci.c`, `rtw89/pci.c`).

use crate::devices;

/// Which Wi-Fi hardware backend owns a matched PCIe adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriverBackend {
    IntelIwl,
    MediatekMt76,
    RealtekRtw89,
}

impl DriverBackend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IntelIwl => "iwl",
            Self::MediatekMt76 => "mt76",
            Self::RealtekRtw89 => "rtw89",
        }
    }
}

/// Static PCIe probe descriptor for `sexnet` hardware logging & validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PcieChipProbe {
    pub vendor: u16,
    pub device: u16,
    pub backend: DriverBackend,
    pub name: &'static str,
    pub wifi7: bool,
    pub bar0_min_bytes: u64,
    pub fw_hint: &'static str,
}

const MIB: u64 = 1024 * 1024;

pub const A14_MTK_AND_RTW_CHIPS: &[PcieChipProbe] = &[
    // ASUS TUF A14 Strix Point / Strix Halo primary Wi-Fi 7 card (MediaTek MT7925 / RZ717)
    PcieChipProbe {
        vendor: 0x14c3,
        device: 0x7925,
        backend: DriverBackend::MediatekMt76,
        name: "MediaTek MT7925 Wi-Fi 7",
        wifi7: true,
        bar0_min_bytes: 2 * MIB,
        fw_hint: "mediatek/mt7925/WIFI_RAM_CODE_MT7925_1_1.bin",
    },
    PcieChipProbe {
        vendor: 0x14c3,
        device: 0x0717,
        backend: DriverBackend::MediatekMt76,
        name: "MediaTek MT7925 (RZ717) Wi-Fi 7",
        wifi7: true,
        bar0_min_bytes: 2 * MIB,
        fw_hint: "mediatek/mt7925/WIFI_RAM_CODE_MT7925_1_1.bin",
    },
    // MediaTek connac2 cards (MT7921/MT7922/RZ608/RZ616/MT7920)
    PcieChipProbe {
        vendor: 0x14c3,
        device: 0x7922,
        backend: DriverBackend::MediatekMt76,
        name: "MediaTek MT7922 Wi-Fi 6E",
        wifi7: false,
        bar0_min_bytes: MIB,
        fw_hint: "mediatek/WIFI_RAM_CODE_MT7922_1.bin",
    },
    PcieChipProbe {
        vendor: 0x14c3,
        device: 0x0616,
        backend: DriverBackend::MediatekMt76,
        name: "MediaTek MT7922 (RZ616) Wi-Fi 6E",
        wifi7: false,
        bar0_min_bytes: MIB,
        fw_hint: "mediatek/WIFI_RAM_CODE_MT7922_1.bin",
    },
    PcieChipProbe {
        vendor: 0x0b48,
        device: 0x7922,
        backend: DriverBackend::MediatekMt76,
        name: "MediaTek MT7922 Wi-Fi 6E (ITTIM)",
        wifi7: false,
        bar0_min_bytes: MIB,
        fw_hint: "mediatek/WIFI_RAM_CODE_MT7922_1.bin",
    },
    PcieChipProbe {
        vendor: 0x14c3,
        device: 0x7961,
        backend: DriverBackend::MediatekMt76,
        name: "MediaTek MT7921 Wi-Fi 6",
        wifi7: false,
        bar0_min_bytes: MIB,
        fw_hint: "mediatek/WIFI_RAM_CODE_MT7961_1.bin",
    },
    PcieChipProbe {
        vendor: 0x14c3,
        device: 0x0608,
        backend: DriverBackend::MediatekMt76,
        name: "MediaTek MT7921K (RZ608) Wi-Fi 6E",
        wifi7: false,
        bar0_min_bytes: MIB,
        fw_hint: "mediatek/WIFI_RAM_CODE_MT7961_1.bin",
    },
    PcieChipProbe {
        vendor: 0x14c3,
        device: 0x7920,
        backend: DriverBackend::MediatekMt76,
        name: "MediaTek MT7920 Wi-Fi 6",
        wifi7: false,
        bar0_min_bytes: MIB,
        fw_hint: "mediatek/WIFI_RAM_CODE_MT7961_1a.bin",
    },
    // Realtek Wi-Fi 6/6E cards found in ASUS TUF A14 alternate SKUs
    PcieChipProbe {
        vendor: 0x10ec,
        device: 0xc852,
        backend: DriverBackend::RealtekRtw89,
        name: "Realtek RTL8852CE Wi-Fi 6E",
        wifi7: false,
        bar0_min_bytes: MIB,
        fw_hint: "rtw89/rtw8852c_fw.bin",
    },
    PcieChipProbe {
        vendor: 0x10ec,
        device: 0xb852,
        backend: DriverBackend::RealtekRtw89,
        name: "Realtek RTL8852BE Wi-Fi 6",
        wifi7: false,
        bar0_min_bytes: MIB,
        fw_hint: "rtw89/rtw8852b_fw-1.bin",
    },
    PcieChipProbe {
        vendor: 0x10ec,
        device: 0x8852,
        backend: DriverBackend::RealtekRtw89,
        name: "Realtek RTL8852AE Wi-Fi 6",
        wifi7: false,
        bar0_min_bytes: MIB,
        fw_hint: "rtw89/rtw8852a_fw.bin",
    },
];

/// Identifies any supported PCIe Wi-Fi adapter (Intel, MediaTek, or Realtek).
/// Returns `None` for unrelated PCI functions without touching hardware registers.
pub fn probe(vendor: u16, device: u16) -> Option<PcieChipProbe> {
    if let Some(hit) = A14_MTK_AND_RTW_CHIPS
        .iter()
        .copied()
        .find(|c| c.vendor == vendor && c.device == device)
    {
        return Some(hit);
    }
    if devices::claims(vendor, device) {
        return Some(PcieChipProbe {
            vendor,
            device,
            backend: DriverBackend::IntelIwl,
            name: "Intel Wi-Fi",
            wifi7: false,
            bar0_min_bytes: 0x4000,
            fw_hint: "iwlwifi-*.ucode",
        });
    }
    None
}

/// Returns true only for AMD/A14 non-Intel WLAN PCIe cards (`MediatekMt76` / `RealtekRtw89`),
/// never claiming Intel x17 Killer/AX210 cards (Rule 1).
pub fn is_amd_a14_wlan(vendor: u16, device: u16) -> bool {
    matches!(
        probe(vendor, device).map(|p| p.backend),
        Some(DriverBackend::MediatekMt76 | DriverBackend::RealtekRtw89)
    )
}
