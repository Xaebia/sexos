// SPDX-License-Identifier: GPL-3.0-only
//! The Wi-Fi lease's driver: Intel (`wifi`, unchanged), Realtek RTL8852CE
//! (`wifi_rtw`), or MediaTek MT7921/MT7922/MT7925 (`wifi_mt76`), chosen by
//! the leased device's vendor. Each call goes to the one that opened; the main
//! loop and the desktop status requests see one interface.

use crate::{wifi, wifi_mt76, wifi_rtw};

pub enum Wifi {
    Intel(wifi::Wifi),
    Realtek(wifi_rtw::Wifi),
    MediaTek(wifi_mt76::Wifi),
}

impl Wifi {
    /// Intel first: its `open` is exactly what it was for an Intel lease,
    /// then Realtek (0x10ec), then MediaTek (0x14c3 / 0x0b48).
    pub fn open(now_ticks: u64) -> Option<Wifi> {
        if let Ok(id) = sex_pdx::device_identity(sex_pdx::pci_command::SLOT_WIFI) {
            if let Some(p) = sex_wifi::pcie_ids::probe(id.vendor, id.product) {
                if sex_wifi::pcie_ids::is_amd_a14_wlan(id.vendor, id.product) {
                    sex_pdx::serial_record!(
                        "[wifi.a14.probe] backend={} vendor={:#06x} device={:#06x} name={} wifi7={} fw={}",
                        p.backend.as_str(), p.vendor, p.device, p.name, p.wifi7 as u8, p.fw_hint
                    );
                }
            }
        }
        if let Some(w) = wifi::Wifi::open(now_ticks) { return Some(Wifi::Intel(w)); }
        if let Some(w) = wifi_rtw::Wifi::open(now_ticks) { return Some(Wifi::Realtek(w)); }
        wifi_mt76::Wifi::open(now_ticks).map(Wifi::MediaTek)
    }
    pub fn pending(&self) -> bool {
        match self { Wifi::Intel(w) => w.pending(), Wifi::Realtek(w) => w.pending(), Wifi::MediaTek(w) => w.pending() }
    }
    pub fn advance(&mut self, now_ticks: u64) {
        match self { Wifi::Intel(w) => w.advance(now_ticks), Wifi::Realtek(w) => w.advance(now_ticks), Wifi::MediaTek(w) => w.advance(now_ticks) }
    }
    pub fn link_up(&self) -> bool {
        match self { Wifi::Intel(w) => w.link_up(), Wifi::Realtek(w) => w.link_up(), Wifi::MediaTek(w) => w.link_up() }
    }
    pub fn link_mac(&self) -> Option<[u8; 6]> {
        match self { Wifi::Intel(w) => w.link_mac(), Wifi::Realtek(w) => w.link_mac(), Wifi::MediaTek(w) => w.link_mac() }
    }
    pub fn link_ready(&self) -> bool {
        match self { Wifi::Intel(w) => w.link_ready(), Wifi::Realtek(w) => w.link_ready(), Wifi::MediaTek(w) => w.link_ready() }
    }
    pub fn has_rx_queued(&self) -> bool {
        match self { Wifi::Intel(w) => w.has_rx_queued(), Wifi::Realtek(w) => w.has_rx_queued(), Wifi::MediaTek(w) => w.has_rx_queued() }
    }
    pub fn arm_interrupts(&mut self, msix: bool) -> bool {
        match self { Wifi::Intel(w) => w.arm_interrupts(msix), Wifi::Realtek(w) => w.arm_interrupts(msix), Wifi::MediaTek(w) => w.arm_interrupts(msix) }
    }
    pub fn disarm_interrupts(&mut self) {
        match self { Wifi::Intel(w) => w.disarm_interrupts(), Wifi::Realtek(w) => w.disarm_interrupts(), Wifi::MediaTek(w) => w.disarm_interrupts() }
    }
    pub fn acknowledge_interrupts(&mut self) {
        match self { Wifi::Intel(w) => w.acknowledge_interrupts(), Wifi::Realtek(w) => w.acknowledge_interrupts(), Wifi::MediaTek(w) => w.acknowledge_interrupts() }
    }
    pub fn link_send(&mut self, ethernet: &[u8]) -> bool {
        match self { Wifi::Intel(w) => w.link_send(ethernet), Wifi::Realtek(w) => w.link_send(ethernet), Wifi::MediaTek(w) => w.link_send(ethernet) }
    }
    pub fn link_receive(&mut self, now_ticks: u64, submit: impl FnMut(&[u8]) -> bool) -> bool {
        match self { Wifi::Intel(w) => w.link_receive(now_ticks, submit), Wifi::Realtek(w) => w.link_receive(now_ticks, submit), Wifi::MediaTek(w) => w.link_receive(now_ticks, submit) }
    }
}

/// The desktop's status request (`sex_pdx::wifi_status::OP`) for whichever
/// chip there is; with none, Intel's answers (`wifi::request(None, ..)`).
pub fn request(wifi: Option<&mut Wifi>, caller: u32, action: u64, a: u64, b: u64, now_ticks: u64) -> u64 {
    match wifi {
        Some(Wifi::Realtek(w)) => wifi_rtw::request(w, caller, action, a, b, now_ticks),
        Some(Wifi::MediaTek(w)) => wifi_mt76::request(w, caller, action, a, b, now_ticks),
        Some(Wifi::Intel(w)) => wifi::request(Some(w), caller, action, a, b, now_ticks),
        None => wifi::request(None, caller, action, a, b, now_ticks),
    }
}
