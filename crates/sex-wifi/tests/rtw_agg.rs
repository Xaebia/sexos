//! WMM parameters, TID selection, block-ack action frames and reordering
//! (mac80211 mlme.c, wme.c, agg-tx.c, agg-rx.c, rx.c; cfg80211 util.c).

use sex_wifi::rtw_agg::*;
use sex_wifi_rtw::qos::{MuEdcaRec, AC_BE, AC_BK, AC_VI, AC_VO};

const AP: [u8; 6] = [0x02, 0x11, 0x22, 0x33, 0x44, 0x55];
const STA: [u8; 6] = [0x00, 0xe0, 0x4c, 0x88, 0x52, 0xc1];

/// A WMM parameter element body from the OUI on: BE, BK, VI, VO records.
fn wmm(recs: [[u8; 4]; 4]) -> Vec<u8> {
    let mut b = vec![0x00, 0x50, 0xf2, 2, 1, 1, 0, 0];
    for r in recs { b.extend(r); }
    b
}

const TYPICAL: [[u8; 4]; 4] = [[0x03, 0xa4, 0, 0], [0x27, 0xa4, 0, 0], [0x42, 0x43, 94, 0], [0x62, 0x32, 47, 0]];

#[test]
fn wmm_defaults() {
    let d = wmm_default(false, true);
    assert_eq!((d[AC_VO].cw_min, d[AC_VO].cw_max, d[AC_VO].aifs, d[AC_VO].txop), (3, 7, 2, 47));
    assert_eq!((d[AC_VI].cw_min, d[AC_VI].cw_max, d[AC_VI].aifs, d[AC_VI].txop), (7, 15, 2, 94));
    assert_eq!((d[AC_BE].cw_min, d[AC_BE].cw_max, d[AC_BE].aifs, d[AC_BE].txop), (15, 1023, 3, 0));
    assert_eq!((d[AC_BK].cw_min, d[AC_BK].cw_max, d[AC_BK].aifs, d[AC_BK].txop), (15, 1023, 7, 0));
    let b = wmm_default(true, true);
    assert_eq!((b[AC_VO].cw_min, b[AC_VO].cw_max, b[AC_VO].txop), (7, 15, 102));
    assert_eq!((b[AC_VI].txop, b[AC_BE].cw_min), (188, 31));
    assert!(wmm_default(false, false).iter().all(|p| (p.aifs, p.cw_min, p.cw_max, p.txop) == (2, 15, 1023, 0)));
}

#[test]
fn wmm_from_the_ap() {
    let (p, acm) = wmm_params(&wmm(TYPICAL), None).unwrap();
    assert_eq!(acm, 0);
    assert_eq!((p[AC_BE].aifs, p[AC_BE].cw_min, p[AC_BE].cw_max), (3, 15, 1023));
    assert_eq!((p[AC_BK].aifs, p[AC_VI].txop, p[AC_VO].cw_min, p[AC_VO].cw_max), (7, 94, 3, 7));
    assert!(p.iter().all(|q| q.mu_edca.is_none()));
    // ACM on VI and VO; AIFSN 1 becomes 2.
    let mut r = TYPICAL;
    r[2][0] |= 0x10;
    r[3][0] = 0x71;
    let (p, acm) = wmm_params(&wmm(r), None).unwrap();
    assert_eq!(acm, 0b1111_0000);
    assert!(p[AC_VO].acm && p[AC_VI].acm && !p[AC_BE].acm);
    assert_eq!(p[AC_VO].aifs, 2);
    // MU EDCA records follow the BE, BK, VI, VO order of the element.
    let mu = [0, 0x28, 0xa4, 0xff, 0x27, 0xa4, 0xff, 0x25, 0x43, 0xff, 0x25, 0x32, 0xff];
    let (p, _) = wmm_params(&wmm(TYPICAL), Some(&mu)).unwrap();
    assert_eq!(p[AC_BE].mu_edca, Some(MuEdcaRec { aifsn: 0x28, ecw_min_max: 0xa4, mu_edca_timer: 0xff }));
    assert_eq!(p[AC_VO].mu_edca.unwrap().ecw_min_max, 0x32);
    // Bad version, CWmin above CWmax, a missing AC: the defaults.
    let mut v = wmm(TYPICAL);
    v[5] = 2;
    assert!(wmm_params(&v, None).is_none());
    let mut r = TYPICAL;
    r[0][1] = 0x1a;
    assert!(wmm_params(&wmm(r), None).is_none());
    let mut r = TYPICAL;
    r[3][0] = 0x02;
    assert!(wmm_params(&wmm(r), None).is_none());
    assert!(wmm_params(&[0x00, 0x50, 0xf2, 2, 1], None).is_none());
}

fn ipv4(tos: u8) -> Vec<u8> {
    let mut e = AP.to_vec();
    e.extend(STA);
    e.extend([0x08, 0x00, 0x45, tos]);
    e
}

#[test]
fn tid_from_dscp() {
    assert_eq!(classify8021d(&ipv4(0)), 0);
    assert_eq!(classify8021d(&ipv4(46 << 2)), 6, "EF");
    assert_eq!(classify8021d(&ipv4(48 << 2)), 7, "CS6");
    assert_eq!(classify8021d(&ipv4(56 << 2)), 7, "CS7");
    assert_eq!(classify8021d(&ipv4(10 << 2)), 0, "AF11");
    assert_eq!(classify8021d(&ipv4(18 << 2)), 3, "AF21");
    assert_eq!(classify8021d(&ipv4(26 << 2)), 4, "AF31");
    assert_eq!(classify8021d(&ipv4(8 << 2)), 1, "CS1");
    assert_eq!(classify8021d(&ipv4(40 << 2)), 5, "CS5");
    let mut v6 = AP.to_vec();
    v6.extend(STA);
    v6.extend([0x86, 0xdd, 0x6b, 0x80]);
    assert_eq!(classify8021d(&v6), 6, "IPv6 traffic class 0xb8: DSCP 46");
    let mut arp = AP.to_vec();
    arp.extend(STA);
    arp.extend([0x08, 0x06]);
    assert_eq!(classify8021d(&arp), 0);
    // No WMM: TID 0; EAPOL: 7; ACM moves VO down to VI and VI to BE.
    assert_eq!(select_tid(false, true, &ipv4(46 << 2), 0), 0);
    assert_eq!(select_tid(true, true, &arp, 0), 7);
    assert_eq!(select_tid(true, false, &ipv4(46 << 2), 0b1100_0000), 5);
    assert_eq!(select_tid(true, false, &ipv4(46 << 2), 0b1111_0000), 3);
    assert_eq!(select_tid(true, false, &ipv4(0), 0b1111_1111), 2, "BK has nothing lower");
}

#[test]
fn block_ack_frames() {
    let mut f = [0u8; 40];
    let n = addba_request(&mut f, &AP, &STA, &AP, 9, 1, 0, 1, 64, 0, true);
    assert_eq!(&f[..2], &[0xd0, 0]);
    assert_eq!(&f[22..24], &(9u16 << 4).to_le_bytes());
    assert_eq!(&f[24..n], &[3, 0, 1, 0x03, 0x10, 0, 0, 0x10, 0, 159, 1, 0x01]);
    let n = addba_request(&mut f, &AP, &STA, &AP, 0, 2, 5, 0x123, 64, 0, false);
    assert_eq!(&f[24..n], &[3, 0, 2, 0x17, 0x10, 0, 0, 0x30, 0x12]);
    let n = addba_response(&mut f, &AP, &STA, &AP, 0, 7, 0, 0, 64, 0, true, 0);
    assert_eq!(&f[24..n], &[3, 1, 7, 0, 0, 0x03, 0x10, 0, 0, 159, 1, 0x01]);
    // The extension only keeps NO_FRAG when the request asked for it.
    let n = addba_response(&mut f, &AP, &STA, &AP, 0, 7, 37, 2, 64, 0, true, 0x02);
    assert_eq!(&f[24..n], &[3, 1, 7, 37, 0, 0x0b, 0x10, 0, 0, 159, 1, 0x00]);
    let n = delba(&mut f, &AP, &STA, &AP, 0, 6, 0, 39);
    assert_eq!(&f[24..n], &[3, 2, 0x00, 0x60, 39, 0]);
    let mut b = [0u8; 40];
    let n = delba(&mut b, &STA, &AP, &AP, 0, 3, 1, 1);
    assert_eq!(parse_back(&b[..n], true), Some(Back::Delba { tid: 3, initiator: 1, reason: 1 }));
    let n = addba_request(&mut b, &STA, &AP, &AP, 0, 4, 2, 100, 64, 500, true);
    assert_eq!(parse_back(&b[..n], true),
        Some(Back::AddbaReq { token: 4, policy: 1, tid: 2, buf_size: 64, timeout: 500, ssn: 100, ext: 0x01 }));
    assert_eq!(parse_back(&b[..n], false).map(|x| matches!(x, Back::AddbaReq { ext: 0, .. })), Some(true));
    let n = addba_response(&mut b, &STA, &AP, &AP, 0, 4, 0, 2, 32, 0, false, 0);
    assert_eq!(parse_back(&b[..n], false),
        Some(Back::AddbaResp { token: 4, status: 0, amsdu: true, tid: 2, buf_size: 32, timeout: 0 }));
    assert_eq!(parse_back(&b[..30], false), None);
}

#[test]
fn rx_admission() {
    assert_eq!(rx_admit(0, 1, 64, true, true), (WLAN_STATUS_SUCCESS, 64));
    assert_eq!(rx_admit(0, 1, 0, true, true), (WLAN_STATUS_SUCCESS, MAX_RX_AGG));
    assert_eq!(rx_admit(0, 1, 256, true, true), (WLAN_STATUS_SUCCESS, MAX_RX_AGG));
    assert_eq!(rx_admit(0, 1, 128, true, false).0, WLAN_STATUS_INVALID_QOS_PARAM);
    assert_eq!(rx_admit(0, 0, 64, true, true).0, WLAN_STATUS_INVALID_QOS_PARAM);
    assert_eq!(rx_admit(8, 1, 64, true, true).0, WLAN_STATUS_REQUEST_DECLINED);
    assert_eq!(rx_admit(0, 1, 64, false, false).0, WLAN_STATUS_REQUEST_DECLINED);
}

fn manage(r: &mut RxAgg, s: &mut ReorderStore, sn: u16, now: u64, out: &mut Vec<u16>) -> Reorder {
    let frame = sn.to_le_bytes();
    let res = r.manage(s, sn, true, &frame, now, &mut |_, f| out.push(u16::from_le_bytes([f[0], f[1]])));
    if res == Reorder::Now { out.push(sn); }
    res
}

#[test]
fn reordering() {
    let mut s = Box::new(ReorderStore::new());
    let a = s.alloc().unwrap();
    let b = s.alloc().unwrap();
    assert_eq!(s.alloc(), None, "two sessions at most");
    s.free(b);
    let mut r = RxAgg::new(0, 1, 0, 4090, 8, a, 0);
    let mut out = Vec::new();
    // Before the session starts, older frames pass straight through.
    assert_eq!(manage(&mut r, &mut s, 4000, 0, &mut out), Reorder::Now);
    assert_eq!(manage(&mut r, &mut s, 4090, 0, &mut out), Reorder::Now);
    // Now older frames and duplicates are dropped.
    assert_eq!(manage(&mut r, &mut s, 4000, 0, &mut out), Reorder::Held);
    assert_eq!(manage(&mut r, &mut s, 4092, 0, &mut out), Reorder::Held);
    assert_eq!(manage(&mut r, &mut s, 4092, 0, &mut out), Reorder::Held);
    assert_eq!(out, vec![4000, 4090]);
    // The hole filled: both in order, across the wrap.
    manage(&mut r, &mut s, 4091, 0, &mut out);
    assert_eq!(out[2..], [4091, 4092]);
    manage(&mut r, &mut s, 0, 0, &mut out);
    assert_eq!(out.len(), 4);
    // A frame past the window pushes the head: 4093..4095 released as gaps, 0 goes up.
    manage(&mut r, &mut s, 9, 1000, &mut out);
    assert_eq!(out[4..], [0]);
    assert_eq!(r.head, 2);
    // 1 never comes: the release timer lets 9 go after 100 ms.
    assert!(r.release_at.is_some());
    // time_after: not at exactly 100 ms, only after it.
    r.release(&mut s, 1000 + HT_RX_REORDER_BUF_TIMEOUT_US, &mut |_, f| out.push(u16::from_le_bytes([f[0], f[1]])));
    assert_eq!(out.len(), 5);
    assert_eq!(r.release_at, Some(1000 + HT_RX_REORDER_BUF_TIMEOUT_US + 1));
    r.release(&mut s, r.release_at.unwrap(), &mut |_, f| out.push(u16::from_le_bytes([f[0], f[1]])));
    assert_eq!(out[5..], [9]);
    assert_eq!((r.head, r.stored), (10, 0));
}

#[test]
fn sequence_arithmetic() {
    assert!(sn_less(4095, 0));
    assert!(!sn_less(0, 4095));
    assert!(sn_less(100, 101));
    assert_eq!(sn_inc(4095), 0);
    assert_eq!(sn_sub(3, 5), 4094);
}

#[test]
fn amsdu_subframes() {
    let mut body = Vec::new();
    // An 11-byte subframe body is padded by 3 to the next 4 bytes; the last is not.
    for (i, pad) in [(1u8, true), (2u8, false)] {
        body.extend(STA);
        body.extend(AP);
        body.extend(11u16.to_be_bytes());
        body.extend([0xaa, 0xaa, 3, 0, 0, 0, 0x08, 0x00, 0x45, i, 0x77]);
        if pad { body.extend([0, 0, 0]); }
    }
    let mut got = Vec::new();
    assert_eq!(amsdu_to_ethernet(&body, &mut |e| got.push(e.to_vec())), 2);
    assert_eq!(got[0], [&STA[..], &AP[..], &[0x08, 0x00, 0x45, 1, 0x77]].concat());
    assert_eq!(got[1][13..], [0x00, 0x45, 2, 0x77]);
}
