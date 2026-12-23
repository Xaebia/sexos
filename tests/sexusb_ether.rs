// SPDX-License-Identifier: GPL-3.0-only
//! Host unit tests for USB Ethernet / Phone Tethering (CDC-ECM, CDC-NCM NTB16, RNDIS).

#[path = "../servers/sexusb/src/ether_frame.rs"]
mod ether_frame;

use ether_frame::*;

#[test]
fn mac_string_decoding() {
    let s: Vec<u8> = [26u8, 3]
        .into_iter()
        .chain("525400AbCdEf".encode_utf16().flat_map(|c| c.to_le_bytes()))
        .collect();
    assert_eq!(mac_from_string(&s), Some([0x52, 0x54, 0, 0xab, 0xcd, 0xef]));
    assert_eq!(mac_from_string(&s[..20]), None);
}

#[test]
fn parses_ecm_ncm_rndis_and_clamps_mtu_and_mps() {
    // CDC-NCM descriptor with oversized MPS (2048 -> clamped 1024) and huge segment (9000 -> clamped 1514).
    let ncm_cfg: &[u8] = &[
        9, 2, 60, 0, 2, 1, 0, 0x80, 50,
        9, 4, 0, 0, 1, 2, 0x0D, 0, 0,
        13, 0x24, 0x0F, 3, 0, 0, 0, 0, 0x28, 0x23, 0, 0, 0, // seg = 9000
        9, 4, 1, 1, 2, 0x0A, 0, 0, 0,
        7, 5, 0x81, 2, 0x00, 0x08, 0, // IN mps 2048 -> 1024
        7, 5, 0x02, 2, 0x00, 0x00, 0, // OUT mps 0 -> 512
    ];
    let f = parse(ncm_cfg).expect("ncm");
    assert_eq!(f.proto, Proto::Ncm);
    assert_eq!(f.mtu, MAX_FRAME);
    assert_eq!(f.input.1, 1024);
    assert_eq!(f.output.1, 512);

    // RNDIS descriptor (wireless controller E0/01/03 + CDC data 0A).
    let rndis_cfg: &[u8] = &[
        9, 2, 46, 0, 2, 1, 0, 0x80, 50,
        9, 4, 0, 0, 1, 0xE0, 0x01, 0x03, 0,
        9, 4, 1, 0, 2, 0x0A, 0, 0, 0,
        7, 5, 0x82, 2, 0x00, 0x02, 0,
        7, 5, 0x03, 2, 0x00, 0x02, 0,
    ];
    let r = parse(rndis_cfg).expect("rndis");
    assert_eq!(r.proto, Proto::Rndis);
    assert_eq!(r.comm, 0);
    assert_eq!(r.data, 1);

    // CDC-ECM descriptor (class 2, subclass 6).
    let ecm_cfg: &[u8] = &[
        9, 2, 60, 0, 2, 1, 0, 0x80, 50,
        9, 4, 0, 0, 1, 2, 6, 0, 0,
        13, 0x24, 0x0F, 4, 0, 0, 0, 0, 0xEA, 0x05, 0, 0, 0, // seg = 1514
        9, 4, 1, 1, 2, 0x0A, 0, 0, 0,
        7, 5, 0x81, 2, 0x00, 0x02, 0,
        7, 5, 0x02, 2, 0x00, 0x02, 0,
    ];
    let e = parse(ecm_cfg).expect("ecm");
    assert_eq!(e.proto, Proto::Ecm);
    assert_eq!(e.mtu, 1514);
}

#[test]
fn ncm_ntb16_round_trip_and_rejects_malformed_offsets() {
    let frame = [0x11u8; 64];
    let mut wire = [0u8; 512];
    let n = encode_ntb16(7, &frame, &mut wire).unwrap();
    let mut got = Vec::new();
    assert_eq!(decode_ntb16(&wire[..n], MAX_FRAME, |f| got.push(f.to_vec())), Some(1));
    assert_eq!(got, vec![frame.to_vec()]);

    // Out-of-bounds datagram offset must be safely ignored without panic.
    wire[NTB16_HDR_LEN + 8..NTB16_HDR_LEN + 10].copy_from_slice(&0x7FFFu16.to_le_bytes());
    got.clear();
    assert_eq!(decode_ntb16(&wire[..n], MAX_FRAME, |f| got.push(f.to_vec())), Some(0));
    assert!(got.is_empty());
}

#[test]
fn rndis_packet_and_control_round_trip_and_bounds() {
    let frame = [0x22u8; 100];
    let mut wire = [0u8; 512];
    let n = encode_rndis_packet(&frame, &mut wire).unwrap();
    let mut got = Vec::new();
    assert_eq!(decode_rndis_packet(&wire[..n], MAX_FRAME, |f| got.push(f.to_vec())), Some(1));
    assert_eq!(got, vec![frame.to_vec()]);

    // Oversized data_len > MAX_FRAME must be rejected.
    wire[12..16].copy_from_slice(&2000u32.to_le_bytes());
    got.clear();
    assert_eq!(decode_rndis_packet(&wire[..n], MAX_FRAME, |f| got.push(f.to_vec())), None);

    // RNDIS init / query / set-filter control message encoders & completion parsers.
    let mut init_req = [0u8; 24];
    encode_rndis_init(1, BUFFER as u32, &mut init_req);
    assert_eq!(u32::from_le_bytes(init_req[0..4].try_into().unwrap()), RNDIS_MSG_INIT);
    let mut q_req = [0u8; 28];
    encode_rndis_query(2, OID_802_3_CURRENT_ADDRESS, &mut q_req);
    assert_eq!(u32::from_le_bytes(q_req[0..4].try_into().unwrap()), RNDIS_MSG_QUERY);
    let mut s_req = [0u8; 32];
    encode_rndis_set_filter(3, 0x0B, &mut s_req);
    assert_eq!(u32::from_le_bytes(s_req[0..4].try_into().unwrap()), RNDIS_MSG_SET);
    let _ = (RNDIS_MSG_HALT, RNDIS_MSG_SET_C);

    let mut init_c = [0u8; 52];
    init_c[0..4].copy_from_slice(&RNDIS_MSG_INIT_C.to_le_bytes());
    init_c[8..12].copy_from_slice(&1u32.to_le_bytes());
    init_c[28..32].copy_from_slice(&16384u32.to_le_bytes());
    assert_eq!(parse_rndis_init_c(&init_c, 1), Some(BUFFER as u32));

    // RNDIS MAC query completion extracts 6-byte MAC.
    let mut q_c = [0u8; 32];
    q_c[0..4].copy_from_slice(&RNDIS_MSG_QUERY_C.to_le_bytes());
    q_c[8..12].copy_from_slice(&2u32.to_le_bytes());
    q_c[16..20].copy_from_slice(&6u32.to_le_bytes());
    q_c[20..24].copy_from_slice(&16u32.to_le_bytes());
    q_c[24..30].copy_from_slice(&[0x02, 0x11, 0x22, 0x33, 0x44, 0x55]);
    assert_eq!(parse_rndis_mac_c(&q_c, 2), Some([0x02, 0x11, 0x22, 0x33, 0x44, 0x55]));
}

#[test]
fn rejects_ep0_endpoints_cyclic_ntb16_and_zero_rndis_msg_len() {
    // Bulk IN with endpoint 0x80 (EP0 IN!) must be ignored so parse() fails instead of using EP0.
    let ep0_in_cfg: &[u8] = &[
        9, 2, 46, 0, 2, 1, 0, 0x80, 50,
        9, 4, 0, 0, 1, 0xE0, 0x01, 0x03, 0,
        9, 4, 1, 0, 2, 0x0A, 0, 0, 0,
        7, 5, 0x80, 2, 0x00, 0x02, 0, // invalid EP0 IN!
        7, 5, 0x03, 2, 0x00, 0x02, 0,
    ];
    assert!(parse(ep0_in_cfg).is_none());

    // Bulk OUT with endpoint 0x00 must also be rejected.
    let ep0_out_cfg: &[u8] = &[
        9, 2, 46, 0, 2, 1, 0, 0x80, 50,
        9, 4, 0, 0, 1, 0xE0, 0x01, 0x03, 0,
        9, 4, 1, 0, 2, 0x0A, 0, 0, 0,
        7, 5, 0x81, 2, 0x00, 0x02, 0,
        7, 5, 0x00, 2, 0x00, 0x02, 0, // invalid EP0 OUT!
    ];
    assert!(parse(ep0_out_cfg).is_none());

    // Cyclic next_ndp pointing back to itself terminates cleanly (via MAX_NCM_DATAGRAMS / MAX_NDP_CHAIN).
    let frame = [0x33u8; 64];
    let mut wire = [0u8; 512];
    let n = encode_ntb16(1, &frame, &mut wire).unwrap();
    wire[NTB16_HDR_LEN + 6..NTB16_HDR_LEN + 8].copy_from_slice(&(NTB16_HDR_LEN as u16).to_le_bytes());
    let mut frames = 0usize;
    assert_eq!(decode_ntb16(&wire[..n], MAX_FRAME, |_| frames += 1), Some(MAX_NDP_CHAIN));
    assert_eq!(frames, MAX_NDP_CHAIN);

    // Cyclic next_ndp with empty datagram table still terminates via MAX_NDP_CHAIN.
    wire[NTB16_HDR_LEN + 8..NTB16_HDR_LEN + 12].fill(0);
    assert_eq!(decode_ntb16(&wire[..n], MAX_FRAME, |_| {}), Some(0));

    // Zero-length RNDIS msg_len terminates immediately without looping.
    let mut bad_rndis = [0u8; 64];
    bad_rndis[0..4].copy_from_slice(&RNDIS_MSG_PACKET.to_le_bytes());
    bad_rndis[4..8].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(decode_rndis_packet(&bad_rndis, MAX_FRAME, |_| {}), None);
}
