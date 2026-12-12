//! EDCA, MU EDCA, BA CAM and A-MPDU limit encodings (rtw89 mac80211.c,
//! fw.c, core.c, phy.c for the 8852C).

use sex_wifi_rtw::join_regs as j;
use sex_wifi_rtw::seq::Op;
use sex_wifi_rtw::qos::*;

fn w(b: &[u8], i: usize) -> u32 { u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()) }

/// The WMM default BE queue (mac80211 ieee80211_set_wmm_default).
fn be() -> TxQueueParams { TxQueueParams { txop: 0, cw_min: 15, cw_max: 1023, aifs: 3, ..Default::default() } }

#[test]
fn aifs_follows_slot_and_band() {
    assert_eq!(aifsn_to_aifs(3, false, true), 3 * 20 + 10);
    assert_eq!(aifsn_to_aifs(3, true, true), 3 * 9 + 10);
    assert_eq!(aifsn_to_aifs(2, true, false), 2 * 9 + 16);
}

#[test]
fn edca_word_and_payload() {
    let vo = TxQueueParams { txop: 47, cw_min: 3, cw_max: 7, aifs: 2, ..Default::default() };
    assert_eq!(edca_param(&vo, true, false), 47 << 16 | 3 << 12 | 2 << 8 | 34);
    assert_eq!(edca_param(&be(), false, true), 10 << 12 | 4 << 8 | 70);
    // VO is the firmware's AC 3; band 1 sets bit 3.
    let p = edca_payload(0, AC_TO_FW_IDX[AC_VO], 0x1234_5678);
    assert_eq!((w(&p, 0), w(&p, 1), w(&p, 2)), (3 << 5, 0x1234_5678, 0));
    assert_eq!(w(&edca_payload(1, AC_TO_FW_IDX[AC_BE], 0), 0), 1 << 3);
    // MAC category, FW_OFLD class, USR_EDCA function, 12 bytes, done ack.
    let pkt = edca_packet(0, 1, 0, 5);
    assert_eq!(pkt.len(), 8 + EDCA_LEN);
    let h0 = w(&pkt, 0);
    assert_eq!((h0 & 3, (h0 >> 2) & 0x3f, (h0 >> 8) & 0xff), (1, j::H2C_CL_MAC_FW_OFLD, j::H2C_FUNC_USR_EDCA));
}

#[test]
fn mu_edca_register() {
    assert_eq!(mu_edca_write(AC_BE, &be(), true, false), None);
    let mut p = be();
    p.mu_edca = Some(MuEdcaRec { aifsn: 0x28, ecw_min_max: 0xa4, mu_edca_timer: 0xff });
    // AIFSN is the low nibble; the timer goes in the upper half shifted by 8.
    assert_eq!(mu_edca_write(AC_BE, &p, true, false), Some(Op::Write(j::R_AX_MUEDCA_BE_PARAM_0, 0xff00_0000 | 0xa4 << 8 | (8 * 9 + 16))));
    p.mu_edca = Some(MuEdcaRec { aifsn: 0, ecw_min_max: 0x32, mu_edca_timer: 1 });
    assert_eq!(mu_edca_write(AC_VO, &p, false, true), Some(Op::Write(j::R_AX_MUEDCA_VO_PARAM_0, 0x0100_0000 | 0x32 << 8)));
}

#[test]
fn ba_cam_entries() {
    let mut c = BaCam::default();
    for t in 1..=4 { assert_eq!(c.acquire(t), Some(t - 1)); }
    assert_eq!(c.acquire(6), Some(4));
    assert_eq!(c.acquire(7), Some(5));
    assert_eq!(c.acquire(2), Some(6));
    assert_eq!(c.acquire(3), Some(7));
    // Full: only TID 0 and 5 may take over, the first entry not 0 or 5.
    assert_eq!(c.acquire(4), None);
    assert_eq!(c.acquire(0), Some(0));
    assert_eq!(c.acquire(5), Some(1));
    assert_eq!(c.acquire(0), Some(2));
    assert_eq!(c.tids().collect::<Vec<_>>(), vec![4, 6, 7, 2, 3, 0, 5, 0]);
    // Release finds the first listed entry with the TID.
    assert_eq!(c.release(0), Some(0));
    assert_eq!(c.release(0), Some(2));
    assert_eq!(c.release(1), None);
    assert_eq!(c.map, 0b1111_1010);
    assert_eq!(c.acquire(1), Some(0));
}

#[test]
fn ba_cam_payloads() {
    let p = ba_cam_payload(3, 2, true, 6, 0x123, 64, 0);
    assert_eq!(w(&p, 0), 1 | 1 << 1 | 6 << 4 | 3 << 8 | 0x123 << 20);
    assert_eq!(w(&p, 1), 2 << 28 | 1 << 8);
    // Above 64 frames: bitmap size 4; band 1.
    let p = ba_cam_payload(3, 0, true, 0, 0, 256, 1);
    assert_eq!((w(&p, 0) >> 16) & 0xf, 4);
    assert_eq!(w(&p, 1), 1 << 8 | 1 << 9);
    // Stop: only MAC id and entry.
    let p = ba_cam_payload(3, 7, false, 6, 0x123, 64, 1);
    assert_eq!((w(&p, 0), w(&p, 1)), (3 << 8, 7 << 28));
}

#[test]
fn agg_limit_is_smallest_session() {
    let mut n = [0u16; NUM_TIDS];
    assert_eq!(agg_limit(0, &n), 0x3f);
    n[0] = 64;
    n[3] = 32;
    assert_eq!(agg_limit(1, &n), 63);
    assert_eq!(agg_limit(1 | 1 << 3, &n), 31);
    n[5] = 0;
    assert_eq!(agg_limit(1 << 5, &n), 0);
    n[6] = 1024;
    assert_eq!(agg_limit(1 << 6, &n), 255);
    assert_eq!(agg_limit_write(1 << 3, &n), Op::Field(j::R_AX_AMPDU_AGG_LIMIT, 0x00ff_0000, 31 << 16));
}
