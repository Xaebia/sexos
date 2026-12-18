// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! HT / VHT / HE for the 8852C station (`caps`): the association request's
//! elements byte for byte, and the connection mode, channel and agreed
//! capabilities for sample APs (HT-only on 2.4 GHz, VHT 80, HE 80, HE 160).
//! Expected values are worked out by hand from rtw89's `rtw89_init_*_cap`
//! and mac80211's rules (ht.c, vht.c, he.c, mlme.c at 007722b8211f).

use sex_wifi_rtw::caps::{self, ApElems, Chandef, Mode, Own};
use sex_wifi_rtw::chan::{Band, Bw};
use sex_wifi_rtw::ra::StaBw;

const AP: [u8; 6] = [0x02, 0xaa, 0xbb, 0xcc, 0xdd, 0x01];

fn el(out: &mut Vec<u8>, id: u8, body: &[u8]) { out.push(id); out.push(body.len() as u8); out.extend_from_slice(body); }
fn ext(out: &mut Vec<u8>, id: u8, body: &[u8]) { out.push(255); out.push(body.len() as u8 + 1); out.push(id); out.extend_from_slice(body); }

/// WMM parameter element: BE aifsn 3 cw 4/10, BK 7 4/10, VI 2 3/4 txop 94, VO 2 2/3 txop 47.
fn wmm_param() -> Vec<u8> {
    vec![0x00, 0x50, 0xf2, 2, 1, 1, 0x80, 0, 0x03, 0xa4, 0, 0, 0x27, 0xa4, 0, 0, 0x42, 0x43, 94, 0, 0x62, 0x32, 47, 0]
}

/// An AP's HT capabilities: 2 streams, 20/40, SGI 20/40, LDPC, RX STBC 1,
/// A-MPDU 64K / 16 us (density 7).
fn ht_cap_ap() -> [u8; 26] {
    let mut b = [0u8; 26];
    b[..2].copy_from_slice(&(0x0001u16 | 0x0002 | 0x0020 | 0x0040 | 0x0100 | 0x000c).to_le_bytes());
    b[2] = 0x03 | 7 << 2;
    b[3] = 0xff;
    b[4] = 0xff;
    b[15] = 0x01;
    b
}

fn ht_oper(primary: u8, param: u8) -> [u8; 22] { let mut b = [0u8; 22]; b[0] = primary; b[1] = param; b }

fn base(rates_2g: bool) -> Vec<u8> {
    let mut v = Vec::new();
    el(&mut v, 0, b"r10");
    if rates_2g {
        el(&mut v, 1, &[0x82, 0x84, 0x8b, 0x96, 0x0c, 0x12, 0x18, 0x24]);
        el(&mut v, 50, &[0x30, 0x48, 0x60, 0x6c]);
    } else {
        el(&mut v, 1, &[0x8c, 0x12, 0x98, 0x24, 0xb0, 0x48, 0x60, 0x6c]);
    }
    v
}

/// HT-only AP on 2.4 GHz channel 6, 40 MHz above.
fn ht_only() -> Vec<u8> {
    let mut v = base(true);
    el(&mut v, 45, &ht_cap_ap());
    el(&mut v, 61, &ht_oper(6, 0x05));
    el(&mut v, 221, &wmm_param());
    v
}

/// An AP's VHT capabilities: 11454, `width` bits, RX LDPC, SGI 80 (160),
/// SU beamformer, 2 streams MCS 0-9.
fn vht_cap_ap(width: u32, sgi160: bool) -> [u8; 12] {
    let mut b = [0u8; 12];
    let cap = 0x2 | width << 2 | 0x10 | 0x20 | if sgi160 { 0x40 } else { 0 } | 0x800 | 1 << 16;
    b[..4].copy_from_slice(&cap.to_le_bytes());
    b[4..6].copy_from_slice(&0xfffau16.to_le_bytes());
    b[8..10].copy_from_slice(&0xfffau16.to_le_bytes());
    b
}

/// VHT 80 on 5 GHz channel 36 (centre 42).
fn vht80() -> Vec<u8> {
    let mut v = base(false);
    el(&mut v, 45, &ht_cap_ap());
    el(&mut v, 61, &ht_oper(36, 0x05));
    el(&mut v, 191, &vht_cap_ap(0, false));
    el(&mut v, 192, &[1, 42, 0, 0xfc, 0xff]);
    el(&mut v, 221, &wmm_param());
    v
}

/// An AP's HE capabilities: `phy0` widths, 2 streams MCS 0-11 at 80 (and
/// 160 when set), no PPE thresholds.
fn he_cap_ap(phy0: u8) -> Vec<u8> {
    let mut b = vec![0x01, 0, 0, 0, 0, 0];
    let mut phy = [0u8; 11];
    phy[0] = phy0;
    phy[1] = 0x20;
    b.extend_from_slice(&phy);
    b.extend_from_slice(&0xfffau16.to_le_bytes());
    b.extend_from_slice(&0xfffau16.to_le_bytes());
    if phy0 & 0x08 != 0 {
        b.extend_from_slice(&0xfffau16.to_le_bytes());
        b.extend_from_slice(&0xfffau16.to_le_bytes());
    }
    b
}

/// HE operation: default PE duration 4, BSS colour 5, basic MCS 1 stream 0-7.
fn he_oper() -> Vec<u8> {
    let params: u32 = 4 | 5 << 24;
    let mut b = params.to_le_bytes()[..3].to_vec();
    b.push((params >> 24) as u8);
    b.extend_from_slice(&0xfffcu16.to_le_bytes());
    b
}

fn he80() -> Vec<u8> {
    let mut v = vht80();
    ext(&mut v, 35, &he_cap_ap(0x04));
    ext(&mut v, 36, &he_oper());
    v
}

/// HE 160 on 5 GHz channel 36: VHT operation 80 with CCFS1 50 (160 centre).
fn he160() -> Vec<u8> {
    let mut v = base(false);
    el(&mut v, 45, &ht_cap_ap());
    el(&mut v, 61, &ht_oper(36, 0x05));
    el(&mut v, 191, &vht_cap_ap(1, true));
    el(&mut v, 192, &[1, 42, 50, 0xfc, 0xff]);
    el(&mut v, 221, &wmm_param());
    ext(&mut v, 35, &he_cap_ap(0x0c));
    ext(&mut v, 36, &he_oper());
    v
}

fn ies(v: &[u8]) -> &[u8] {
    // Skip the SSID element.
    &v[2 + v[1] as usize..]
}

#[test]
fn our_capabilities_are_rtw89s() {
    let o = Own::rtl8852c(Band::G5, 2, 2);
    // SGI20 | MAX_AMSDU | TX_STBC | RX_STBC 1 | LDPC | 20/40 | DSSS/CCK 40 | SGI40.
    assert_eq!(o.ht.cap, 0x19e3);
    assert_eq!(o.ht.rx_mask, [0xff, 0xff, 0, 0, 0x01, 0, 0, 0, 0, 0]);
    assert_eq!(o.ht.rx_highest, 300);
    // 11454 | SGI80 | RXSTBC1 | HTC-VHT | max A-MPDU exp | TXSTBC | RXLDPC |
    // MU/SU beamformee | 3 STS | 160 | SGI160.
    assert_eq!(o.vht.cap, 0x03d0_71f6);
    assert_eq!((o.vht.rx_mcs_map, o.vht.tx_mcs_map), (0xfffa, 0xfffa));
    assert_eq!((o.vht.rx_highest, o.vht.tx_highest), (1733, 1733 | 1 << 13));
    assert_eq!(o.he.mac, [0x01, 0x08, 0x0a, 0x10, 0x60, 0x80]);
    assert_eq!(o.he.phy, [0x0c, 0x70, 0x1e, 0x1f, 0x6d, 0xc0, 0x27, 0x0e, 0x9d, 0xbd, 0x00]);
    assert_eq!(o.he.mcs, [0xfffa, 0xfffa, 0xfffa, 0xfffa, 0, 0]);
    let g = Own::rtl8852c(Band::G2, 2, 2);
    assert!(!g.vht.supported);
    assert_eq!(g.he.phy[0], 0x02);
}

#[test]
fn ht_only_ap_on_2ghz_is_ht40() {
    let e = ApElems::parse(ies(&ht_only()));
    assert!(e.wmm_used && e.wmm_param.is_some() && e.ht_cap.is_some() && e.vht_cap.is_none());
    let own = Own::rtl8852c(Band::G2, 2, 2);
    let (conn, ch) = caps::determine(&own, 6, &e).unwrap();
    assert_eq!(conn.mode, Mode::Ht);
    assert_eq!(conn.bw_limit, Bw::B40);
    assert_eq!(ch, Chandef { band: Band::G2, primary: 6, width: Bw::B40, center: 8 });
    // Rates (12 of 12), then HT; no WMM element content beyond the info.
    let mut out = [0u8; 128];
    let n = caps::assoc_elems(&mut out, &own, &conn, &e, &[]);
    let want: &[u8] = &[
        1, 8, 2, 4, 11, 22, 12, 18, 24, 36, 50, 4, 48, 72, 96, 108,
        45, 26, 0xef, 0x19, 0x03, 0xff, 0xff, 0, 0, 0x01, 0, 0, 0, 0, 0, 0x2c, 0x01, 0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        221, 7, 0x00, 0x50, 0xf2, 2, 0, 1, 0,
    ];
    assert_eq!(&out[..n], want);
    let a = caps::agree(&own, &conn, &ch, &e, &e);
    let s = a.sta_info(AP, caps::supp_rates(Band::G2, &e));
    // Peer cap & ours, our TX STBC lets its RX STBC stand; SM PS bits kept.
    assert_eq!(s.ht.unwrap().cap, 0x016f);
    assert_eq!(s.ht.unwrap().rx_mask, [0xff, 0xff, 0, 0]);
    assert_eq!((s.ampdu_factor, s.ampdu_density), (3, 7));
    assert!(s.vht.is_none() && !s.has_he && s.wme);
    assert_eq!(s.rx_nss, 2);
    assert_eq!(s.bandwidth, StaBw::Bw40);
    assert_eq!(s.supp_rates, 0xfff);
}

#[test]
fn vht80_ap() {
    let e = ApElems::parse(ies(&vht80()));
    let own = Own::rtl8852c(Band::G5, 2, 2);
    let (conn, ch) = caps::determine(&own, 36, &e).unwrap();
    assert_eq!((conn.mode, conn.bw_limit), (Mode::Vht, Bw::B160));
    assert_eq!(ch, Chandef { band: Band::G5, primary: 36, width: Bw::B80, center: 42 });
    let mut out = [0u8; 160];
    let _n = caps::assoc_elems(&mut out, &own, &conn, &e, &[48, 2, 1, 0]);
    let vht_at = 2 + 8 + 4 + 28;
    // RSN before HT; VHT: MU beamformee off (the AP is no MU beamformer),
    // beamformee STS cut to the AP's 0.
    assert_eq!(&out[10..14], &[48, 2, 1, 0]);
    assert_eq!(out[14], 45);
    assert_eq!(&out[vht_at..vht_at + 14], &[191, 12, 0xf6, 0x11, 0xc0, 0x03, 0xfa, 0xff, 0xc5, 0x06, 0xfa, 0xff, 0xc5, 0x26]);
    let a = caps::agree(&own, &conn, &ch, &e, &e);
    let s = a.sta_info(AP, caps::supp_rates(Band::G5, &e));
    let v = s.vht.unwrap();
    // 11454 | RXLDPC | SGI80 | its SU beamformer (we are beamformee) and sounding dims.
    assert_eq!(v.cap, 0x0001_0832);
    assert_eq!(v.rx_mcs_map, 0xfffa);
    assert_eq!(s.bandwidth, StaBw::Bw80);
    assert_eq!(s.rx_nss, 2);
    assert!(!s.has_he);
}

#[test]
fn he80_and_he160_aps() {
    let own = Own::rtl8852c(Band::G5, 2, 2);
    let e = ApElems::parse(ies(&he80()));
    let (conn, ch) = caps::determine(&own, 36, &e).unwrap();
    assert_eq!(conn.mode, Mode::He);
    assert_eq!((ch.width, ch.center), (Bw::B80, 42));
    let a = caps::agree(&own, &conn, &ch, &e, &e);
    let s = a.sta_info(AP, 0xff);
    assert!(s.has_he);
    assert_eq!(s.he_mcs.rx_mcs_80, 0xfffa);
    assert_eq!(s.bandwidth, StaBw::Bw80);
    assert_eq!(caps::he_bss(&a, &e), Some((5, false)));
    // HE capabilities as sent: bandwidth limit 160 keeps everything.
    let mut out = [0u8; 64];
    let n = caps::put_he_cap(&mut out, &own.he, &conn);
    assert_eq!(&out[..n], &[255, 26, 35, 0x01, 0x08, 0x0a, 0x10, 0x60, 0x80, 0x0c, 0x70, 0x1e, 0x1f, 0x6d, 0xc0, 0x27, 0x0e, 0x9d,
        0xbd, 0x00, 0xfa, 0xff, 0xfa, 0xff, 0xfa, 0xff, 0xfa, 0xff][..]);

    let e = ApElems::parse(ies(&he160()));
    let (conn, ch) = caps::determine(&own, 36, &e).unwrap();
    assert_eq!(conn.mode, Mode::He);
    assert_eq!(ch, Chandef { band: Band::G5, primary: 36, width: Bw::B160, center: 50 });
    assert_eq!(ch.chan().unwrap().bw, Bw::B160);
    let a = caps::agree(&own, &conn, &ch, &e, &e);
    let s = a.sta_info(AP, 0xff);
    assert_eq!((s.he_mcs.rx_mcs_80, s.he_mcs.rx_mcs_160), (0xfffa, 0xfffa));
    assert_eq!(s.bandwidth, StaBw::Bw160);
    assert_eq!(s.vht.unwrap().cap & 0xc, 0x4);
}

#[test]
fn an_80_mhz_limit_trims_he_and_vht() {
    let own = Own::rtl8852c(Band::G5, 2, 2);
    let conn = caps::Conn { mode: Mode::He, bw_limit: Bw::B80 };
    let (_, phy) = caps::adjusted_he(&own.he, &conn);
    // No 160 width bit, no STBC above 80, DCM max RU 996.
    assert_eq!(phy[0], 0x04);
    assert_eq!(phy[7] & 0xc0, 0);
    assert_eq!(phy[8] & 0xc0, 0x80);
    let mut out = [0u8; 64];
    let n = caps::put_he_cap(&mut out, &own.he, &conn);
    assert_eq!(n, 2 + 1 + 6 + 11 + 4);
    let n = caps::put_vht_cap(&mut out, &own.vht, &conn, 0x0000_0800 | 3 << 13);
    assert_eq!(n, 14);
    // 160 / SGI160 gone; beamformee kept (AP is SU beamformer), MU off.
    assert_eq!(u32::from_le_bytes(out[2..6].try_into().unwrap()), 0x03c0_71b2);
}

#[test]
fn six_ghz_and_no_wmm() {
    let e = ApElems::parse(ies(&he80()));
    assert_eq!(caps::determine(&Own::rtl8852c(Band::G6, 2, 2), 37, &e), Err(caps::CapError::SixGhz));
    // Without WMM mac80211 stays legacy at 20 MHz.
    let mut v = base(false);
    el(&mut v, 45, &ht_cap_ap());
    el(&mut v, 61, &ht_oper(36, 0x05));
    let e = ApElems::parse(ies(&v));
    let (conn, ch) = caps::determine(&Own::rtl8852c(Band::G5, 2, 2), 36, &e).unwrap();
    assert_eq!((conn.mode, ch.width), (Mode::Legacy, Bw::B20));
}
