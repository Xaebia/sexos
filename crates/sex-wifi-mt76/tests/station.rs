// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
use sex_wifi_mt76::devices::Family;
use sex_wifi_mt76::mcu;
use sex_wifi_mt76::station::{
    encode_bss_info_update, encode_scan_req, encode_sta_rec_update, encode_txd, parse_rxd, Band,
    BssConfig, ScanChannel, StaConfig, StationPhase, StationSeam, TxFrameMeta,
    MCU_UNI_CMD_BSS_INFO_UPDATE, MCU_UNI_CMD_SCAN_REQ, MCU_UNI_CMD_STA_REC_UPDATE, PKT_TYPE_NORMAL,
};

#[test]
fn scan_bss_and_sta_uni_commands_encode_headers_and_tlvs() {
    let own_mac = [0x02, 0x11, 0x22, 0x33, 0x44, 0x55];
    let bssid = [0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff];
    let chans = [
        ScanChannel { band: Band::G2, hw_value: 1, freq_mhz: 2412, passive: false },
        ScanChannel { band: Band::G5, hw_value: 36, freq_mhz: 5180, passive: false },
        ScanChannel { band: Band::G6, hw_value: 5, freq_mhz: 5975, passive: true },
    ];
    let mut buf = [0u8; 512];
    let n = encode_scan_req(Family::Mt7925, 1, 7, &own_mac, &chans, Some(b"Home6E"), &mut buf).unwrap();
    assert_eq!(buf[36], MCU_UNI_CMD_SCAN_REQ);
    assert_eq!(buf[39], 1);
    assert_eq!(buf[mcu::TXD_BYTES + 4], 7);
    assert_eq!(buf[mcu::TXD_BYTES + 6], 3);
    assert!(n > mcu::TXD_BYTES + 24);

    let bss = BssConfig {
        bss_idx: 0,
        own_mac_idx: 0,
        own_mac,
        bssid,
        channel: 36,
        band: Band::G5,
        beacon_interval: 100,
        dtim_period: 2,
        aid: 12,
        enable: true,
    };
    let bn = encode_bss_info_update(Family::Mt7921, 2, &bss, &mut buf).unwrap();
    assert_eq!(buf[36], MCU_UNI_CMD_BSS_INFO_UPDATE);
    assert_eq!(bn, mcu::TXD_BYTES + 4 + 32 + 4 + 16);
    assert_eq!(&buf[mcu::TXD_BYTES + 8..mcu::TXD_BYTES + 14], &bssid);

    let sta = StaConfig {
        bss_idx: 0,
        wlan_idx: 3,
        addr: bssid,
        aid: 12,
        qos: true,
        he: true,
        is_new: true,
        enable: true,
    };
    let sn = encode_sta_rec_update(Family::Mt7925, 3, &sta, &mut buf).unwrap();
    assert_eq!(buf[36], MCU_UNI_CMD_STA_REC_UPDATE);
    assert_eq!(sn, mcu::TXD_BYTES + 4 + 24);
}

#[test]
fn data_txd_rxd_and_station_seam_lifecycle() {
    let mut txd = [0u8; 64];
    let meta = TxFrameMeta {
        wlan_idx: 5,
        queue_idx: 0,
        tid: 3,
        hdr_len: 24,
        payload_len: 128,
        is_80211: true,
        no_ack: false,
        protect: true,
        fixed_rate: false,
    };
    assert_eq!(encode_txd(Family::Mt7925, &meta, &mut txd), Some(32));
    let w1 = u32::from_le_bytes(txd[4..8].try_into().unwrap());
    assert_eq!(w1 & 0xfff, 5);
    assert_eq!((w1 >> 24) & 0x7, 3);

    // Simulated normal RX packet (connac3 32-byte RXD + 64-byte frame).
    let mut rxd = [0u8; 96];
    let w0 = 96u32 | (PKT_TYPE_NORMAL << 27);
    let rxd_w1 = 5u32 | (3u32 << 16);
    let rxd_w2 = (1u32 << 11) | (1u32 << 16);
    rxd[0..4].copy_from_slice(&w0.to_le_bytes());
    rxd[4..8].copy_from_slice(&rxd_w1.to_le_bytes());
    rxd[8..12].copy_from_slice(&rxd_w2.to_le_bytes());
    let pkt = parse_rxd(Family::Mt7925, &rxd).unwrap();
    assert_eq!(pkt.wlan_idx, 5);
    assert_eq!(pkt.tid, 3);
    assert!(pkt.is_80211 && pkt.decrypted);
    assert_eq!(pkt.payload.len(), 64);

    // Seam state transitions.
    let mut seam = StationSeam::new(Family::Mt7925);
    assert_eq!(seam.phase, StationPhase::Off);
    assert!(!seam.can_tx_data());
    seam.set_ready();
    assert!(seam.begin_scan().is_ok());
    assert_eq!(seam.phase, StationPhase::Scanning);
    seam.finish_scan();
    assert_eq!(seam.phase, StationPhase::Idle);

    let bss = BssConfig {
        bss_idx: 0,
        own_mac_idx: 0,
        own_mac: [2; 6],
        bssid: [4; 6],
        channel: 36,
        band: Band::G5,
        beacon_interval: 100,
        dtim_period: 1,
        aid: 0,
        enable: false,
    };
    let sta = StaConfig {
        bss_idx: 0,
        wlan_idx: 1,
        addr: [4; 6],
        aid: 0,
        qos: true,
        he: true,
        is_new: true,
        enable: false,
    };
    assert!(seam.begin_join(bss, sta).is_ok());
    assert!(seam.complete_assoc(17).is_ok());
    assert!(seam.set_running().is_ok());
    assert!(seam.can_tx_data());
    assert_eq!(seam.next_tx_seq(), 0);
    assert_eq!(seam.next_tx_seq(), 1);
    seam.disconnect();
    assert!(!seam.can_tx_data());
    assert_eq!(seam.phase, StationPhase::Idle);
}

#[test]
fn tx_bare_ring_push_at_writes_descriptor_and_bounce_buffer() {
    use sex_wifi_mt76::dma::{self, Dma, Rings};
    use sex_wifi_mt76::Mmio;
    struct Mem { buf: Vec<u8>, last_kick: u32 }
    impl Dma for Mem {
        fn write(&mut self, offset: u64, bytes: &[u8]) {
            let off = offset as usize;
            self.buf[off..off + bytes.len()].copy_from_slice(bytes);
        }
        fn read(&mut self, offset: u64, out: &mut [u8]) {
            let off = offset as usize;
            out.copy_from_slice(&self.buf[off..off + out.len()]);
        }
    }
    impl Mmio for Mem {
        fn read32(&mut self, _offset: u32) -> u32 { 0 }
        fn write32(&mut self, offset: u32, value: u32) {
            if offset % 16 == 8 { self.last_kick = value; }
        }
    }

    let need = dma::region_bytes(Family::Mt7925);
    let mut mem = Mem { buf: vec![0u8; need as usize + 4096], last_kick: 0 };
    let bus_base = 0x1000_0000u64;
    let mut rings = Rings::place(Family::Mt7925, bus_base, need + 4096).unwrap();
    let tx = rings.get(dma::TX_DATA);
    assert!(tx.can_push_bare());
    let idx = tx.push_at(&mut mem, need, &[&[1u8; 32], &[0xaa; 64]]).unwrap();
    assert_eq!(idx, 0);
    assert_eq!(tx.queued, 1);
    tx.kick(&mut mem);
    assert_eq!(mem.last_kick, 1);
    let d = &mem.buf[tx.desc as usize..tx.desc as usize + 16];
    let buf0 = u32::from_le_bytes(d[0..4].try_into().unwrap());
    let ctrl = u32::from_le_bytes(d[4..8].try_into().unwrap());
    assert_eq!(buf0, (bus_base + need) as u32);
    assert_eq!((ctrl >> 16) & 0x3fff, 96);
    assert_eq!(&mem.buf[need as usize..need as usize + 32], &[1u8; 32]);
    assert_eq!(&mem.buf[need as usize + 32..need as usize + 96], &[0xaa; 64]);
}
