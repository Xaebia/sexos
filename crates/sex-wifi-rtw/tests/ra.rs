// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Rate adaptation (`ra`): the RA info derived from given peer
//! capabilities and the RA command byte for byte, against values worked out
//! by hand from Linux rtw89 at 007722b8211f (`rtw89_phy_ra_sta_update`,
//! `rtw89_phy_ra_mask_rssi`, `rtw89_phy_ra_assoc`, `rtw89_fw_h2c_ra`,
//! `struct rtw89_h2c_ra`), the RA report into a rate and bit rate (phy.c
//! `__rtw89_phy_c2h_ra_rpt_iter`, cfg80211 `cfg80211_calculate_bitrate`),
//! and the join's RA command and report on the simulated chip.
mod sim;
use sex_wifi_rtw::chan::Band;
use sex_wifi_rtw::ra::{self, Ctx, HeMcs, HtCap, Peer, Rate, RateBw, StaBw, VhtCap};

fn words(b: &[u8]) -> Vec<u32> { b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() }

fn ctx(band: Band) -> Ctx { Ctx { band, chan_width: 2, tx_nss: 2, macid: 0, er_cap: false, rssi: 0, phy_idx: 0 } }

fn he_ap() -> Peer {
    let mut p = Peer { has_he: true, rx_nss: 2, bandwidth: StaBw::Bw80, supp_rates: 0xff, ..Peer::default() };
    p.he_phy_cap[1] = 0x20; // LDPC in payload
    p.he_phy_cap[2] = 0x08; // STBC RX <= 80 MHz
    p.he_phy_cap[3] = 0x18 | 0x80; // DCM, SU beamformer
    p.he_mcs = HeMcs { rx_mcs_80: 0xfffa, rx_mcs_160: 0xfffe, rx_mcs_80p80: 0xffff };
    p
}

#[test]
fn mcs_maps() {
    // Two streams MCS 0-11, others none: bits 12..23 and 24..35.
    assert_eq!(ra::mcs_ra_mask(0xfffa, 11, 2), 0xf_ffff_f000);
    // Value 1 / 0 on stream 1: MCS 0-9 / 0-7.
    assert_eq!(ra::mcs_ra_mask(0xfff9, 11, 2), 0xf_ff3f_f000);
    assert_eq!(ra::mcs_ra_mask(0xfff8, 11, 2) & 0xfff000, 0xff000);
    // VHT, MCS 0-9 (map 2) at 20 MHz is capped at 8: bits 12..20.
    assert_eq!(ra::mcs_ra_mask(0xfffe, 8, 1), 0x1ff000);
    let p = Peer { bandwidth: StaBw::Bw160, he_mcs: HeMcs { rx_mcs_80: 0xfffa, rx_mcs_160: 0xfffe, rx_mcs_80p80: 0xffff }, ..he_ap() };
    assert_eq!(ra::he_ra_mask(&p), 0xfff000);
    let mut q = p;
    q.he_phy_cap[0] = 0x10; // 80+80: its map (none)
    assert_eq!(ra::he_ra_mask(&q), 0);
}

#[test]
fn rssi_floor_and_recover() {
    // Every level + 3 (ratr_state 0): 33, 47, 51, 55, 59, 63, 103 (dB above -110).
    assert_eq!(ra::ra_mask_rssi(65, 0), u64::MAX);              // 32 < 33
    assert_eq!(ra::ra_mask_rssi(66, 0), 0xffff_ffff_ffff_fff0); // 33
    assert_eq!(ra::ra_mask_rssi(100, 0), 0xffff_ffff_ffff_efe0);
    assert_eq!(ra::ra_mask_rssi(108, 0), 0xffff_ffff_ffff_cfc0);
    assert_eq!(ra::ra_mask_rssi(116, 0), 0xffff_ffff_ffff_8f80);
    assert_eq!(ra::ra_mask_rssi(204, 0), 0xffff_ffff_ffff_0f00);
    // At 103 and above no level matches: Linux's level stays 0, all rates.
    assert_eq!(ra::ra_mask_rssi(206, 0), u64::MAX);
    // Nothing above legacy left: the backup's high rates come back; nothing
    // at all: the backup's legacy rates.
    assert_eq!(ra::ra_mask_recover(0xff0, 0xf_f000_0ff0), 0xf_f000_0ff0);
    assert_eq!(ra::ra_mask_recover(0, 0xff0), 0xff0);
}

#[test]
fn he_ap_on_5ghz() {
    let p = he_ap();
    assert!(p.has_beamformer_cap());
    let ra = ra::sta_update(&p, &ctx(Band::G5), true).assoc(0);
    // HE + OFDM; two HE streams and the OFDM 6M "sub" rate; no RSSI yet.
    assert_eq!(ra.mode_ctrl, 0x12);
    assert_eq!(ra.ra_mask, 0xf_ffff_f010);
    assert_eq!((ra.bw_cap, ra.ss_num, ra.init_rate_lv), (2, 1, 0));
    assert!(ra.dcm_cap && ra.ldpc_cap && ra.stbc_cap && !ra.en_sgi && ra.upd_all);
    assert_eq!((ra.fix_giltf_en, ra.fix_giltf), (true, 3));
    let w = words(&ra::payload(&ra, true));
    assert_eq!(w, [0x01d1_00a4, 0xffff_f010, 0x8000_000f, 0x4305_3900]);
    // The packet: OUTSRC (2) / RA (1) / MACIDCFG (0), 8 + 16 bytes, no acks.
    let pk = ra::packet(&ra, true, 1);
    let (hd, len) = sex_wifi_rtw::h2c::Header::decode(pk[..8].try_into().unwrap());
    assert_eq!((hd.cat, hd.class, hd.func, hd.rec_ack, hd.done_ack, len), (2, 1, 0, false, false, 24));

    // RSSI 50 dB above the floor (raw 100): initial level 1, and the
    // rates below the third level are cut (6M sub rate, HE MCS 0).
    let c = Ctx { rssi: 100, ..ctx(Band::G5) };
    let ra = ra::sta_update(&p, &c, false).assoc(100);
    assert_eq!(ra.init_rate_lv, 1);
    assert_eq!(ra.ra_mask, 0xf_ffff_e000);
    assert_eq!(ra::sta_update(&p, &c, false).assoc(60).init_rate_lv, 2);
    assert_eq!(ra::sta_update(&p, &c, false).assoc(4).init_rate_lv, 3);
    // Without CSI the CSI word stays out.
    assert_eq!(words(&ra::payload(&ra, false))[3], 0x3800);
}

#[test]
fn ht_ap_on_2ghz_and_legacy() {
    // HT 2x2 at 40 MHz with SGI-40, STBC, LDPC, all 12 legacy rates.
    let p = Peer { ht: Some(HtCap { cap: 0x0040 | 0x0100 | 0x0001, rx_mask: [0xff, 0xff, 0, 0] }), supp_rates: 0xfff,
        bandwidth: StaBw::Bw40, rx_nss: 2, ..Peer::default() };
    let ra = ra::sta_update(&p, &ctx(Band::G2), false);
    assert_eq!(ra.mode_ctrl, 0x7);
    // HT MCS 0-15 and the CCK 1M/5.5M + OFDM 6M sub rates.
    assert_eq!(ra.ra_mask, 0xff0f_f015);
    assert!(ra.en_sgi && ra.stbc_cap && ra.ldpc_cap && !ra.fix_giltf_en);
    assert_eq!((ra.bw_cap, ra.ss_num, ra.band), (1, 1, 0));
    // One TX stream (hal->tx_nss 1): the second stream's rates go.
    let ra1 = ra::sta_update(&p, &Ctx { tx_nss: 1, ..ctx(Band::G2) }, false);
    assert_eq!((ra1.ra_mask, ra1.ss_num), (0xff015, 0));

    // A legacy OFDM AP on 5 GHz: OFDM mode only, the OFDM rates.
    let p = Peer { supp_rates: 0xff, ..Peer::default() };
    let ra = ra::sta_update(&p, &ctx(Band::G5), false);
    assert_eq!((ra.mode_ctrl, ra.ra_mask, ra.bw_cap), (2, 0xff0, 0));
    // CCK only on 2.4 GHz: no RSSI cut, the CCK rates.
    let p = Peer { supp_rates: 0xf, ..Peer::default() };
    let ra = ra::sta_update(&p, &Ctx { rssi: 200, ..ctx(Band::G2) }, false);
    assert_eq!((ra.mode_ctrl, ra.ra_mask), (1, 0xf));
}

#[test]
fn vht_160_and_8852c_gi_ltf() {
    // VHT at 20 MHz: MCS 0-8 only; SGI from the HT capability.
    let p = Peer { vht: Some(VhtCap { cap: 0x10 | 0x100, rx_mcs_map: 0xfffa }), ht: Some(HtCap { cap: 0x20, rx_mask: [0xff; 4] }),
        supp_rates: 0xff, rx_nss: 2, ..Peer::default() };
    let ra = ra::sta_update(&p, &ctx(Band::G5), false);
    assert_eq!(ra.mode_ctrl, 0xa);
    assert_eq!(ra.ra_mask, 0x1_ff1f_f010);
    assert!(ra.en_sgi && ra.ldpc_cap && ra.stbc_cap);
    // 160 MHz: SGI from VHT's SHORT_GI_160.
    let p160 = Peer { bandwidth: StaBw::Bw160, vht: Some(VhtCap { cap: 0x40, rx_mcs_map: 0xfffa }), ..p };
    let ra = ra::sta_update(&p160, &ctx(Band::G5), false);
    assert_eq!((ra.bw_cap, ra.en_sgi), (3, true));
    assert_eq!(ra.ra_mask, 0x3_ff3f_f010);

    // The 8852C on a 160 MHz channel with a peer doing SU/MU 4x LTF + 0.8:
    // fixed GI/LTF 4x 0.8 instead of 2x 0.8.
    let mut he = Peer { bandwidth: StaBw::Bw160, ..he_ap() };
    he.he_phy_cap[7] = 0x04;
    let c = Ctx { chan_width: 3, ..ctx(Band::G5) };
    assert_eq!(ra::sta_update(&he, &c, false).fix_giltf, 1);
    assert_eq!(ra::sta_update(&he, &ctx(Band::G5), false).fix_giltf, 3);
    // ER-SU: the BSS allows it, and 4x 0.8 for SU/MU needs it for ER-SU too.
    assert!(!he.can_er(true, false));
    he.he_phy_cap[8] = 0x01;
    assert!(he.can_er(true, false));
    assert!(!he.can_er(true, true) && !he.can_er(false, false));
    // Partial-bandwidth ER and the update flags.
    he.he_phy_cap[6] = 0x20;
    let ra = ra::sta_update(&he, &Ctx { er_cap: true, ..c }, false).update(ra::RC_SUPP_RATES_CHANGED | ra::RC_NSS_CHANGED);
    assert!(ra.partial_bw_er && ra.er_cap && ra.upd_mask && ra.upd_bw_nss_mask && !ra.upd_all);
    assert_eq!(words(&ra::payload(&ra, false))[0] >> 30, 3);
}

#[test]
fn reports_into_rates() {
    let rep = |mode, rate, giltf, bw| {
        let p = ra::report_packet(0, mode, rate, giltf, bw);
        let sex_wifi_rtw::c2h::Event::Other(h, body) = sex_wifi_rtw::c2h::parse(&p) else { panic!() };
        assert!(ra::is_report(&h));
        ra::parse_report(body)
    };
    // HE 2 streams MCS 11, 2x LTF 0.8 µs, 80 MHz: 1200.9 Mbps.
    let r = rep(3, 0x1b, 3, 2).unwrap();
    assert_eq!(r.rate, Rate::He { mcs: 11, nss: 2, he_gi: 0 });
    assert_eq!((r.bw, r.bit_rate, r.hw_rate, r.amsdu_len), (RateBw::Bw80, 12009, 0x19b, 8000));
    assert!(!r.might_fallback_legacy);
    assert_eq!(r.max_agg_wait(0), 4);
    assert_eq!(r.max_agg_wait(3), 2);
    // HT MCS 15, short GI, 40 MHz: 300 Mbps; A-MSDU 2600.
    let r = rep(1, 0x0f, 1, 1).unwrap();
    assert_eq!((r.rate, r.bit_rate, r.amsdu_len), (Rate::Ht { mcs: 15, sgi: true }, 3000, 2600));
    // VHT 2SS MCS 9, 80 MHz: 780 Mbps.
    let r = rep(2, 0x19, 0, 2).unwrap();
    assert_eq!((r.rate, r.bit_rate, r.amsdu_len), (Rate::Vht { mcs: 9, nss: 2, sgi: false }, 7800, 8000));
    // HE MCS 1 might fall back to legacy: no A-MSDU; 3.2 µs GI.
    let r = rep(3, 0x01, 0, 0).unwrap();
    assert_eq!((r.rate, r.might_fallback_legacy, r.amsdu_len), (Rate::He { mcs: 1, nss: 1, he_gi: 2 }, true, 1));
    assert_eq!(r.bit_rate, 146);
    // Legacy 54M; an index outside the table is dropped.
    let r = rep(0, 11, 0, 0).unwrap();
    assert_eq!((r.rate, r.bit_rate, r.amsdu_len, r.hw_rate), (Rate::Legacy(540), 540, 1, 11));
    assert!(rep(0, 12, 0, 0).is_none());
    assert!(ra::parse_report(&[0; 7]).is_none());
}

#[test]
fn ewma_rssi() {
    let mut e = ra::Ewma16::default();
    e.add(100);
    assert_eq!(e.read(), 100);
    e.add(116);
    // ((100 << 10) * 15 + (116 << 10)) >> 4 = 101 << 10.
    assert_eq!(e.read(), 101);
}
