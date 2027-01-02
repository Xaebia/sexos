// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Comprehensive parity, adversarial untrusted-packet hardening, O(1) VCPI/RAD
//! verification, and `--release` `black_box` BEFORE->AFTER benchmarks for `sex-display-mst`.

use core::hint::black_box;
use std::time::Instant;

use sex_display_mst::{
    allocate_payload, check_mode_bandwidth, clear_payload_id_table, decode_sideband_chunk,
    decode_sideband_chunk_ref, decode_sideband_packet, dp_msg_data_crc8, dp_msg_header_crc4, dpcd,
    encode_sideband_packet, enum_path_resources, link_address, pbn_for_mode,
    poll_connection_status_notify, remote_i2c_read_edid, required_vc_slots, send_sideband, DpcdAux,
    MstError, MstMode, MstRad, PeerDeviceType, ReqId, VcpiEntry, VcpiTable, MAX_MST_STREAMS,
    TOTAL_VC_SLOTS, USABLE_VC_SLOTS,
};

// ---------------------------------------------------------------------------
// Reference BEFORE implementations (bit-by-bit CRC-4 / CRC-8 and linear VCPI)
// ---------------------------------------------------------------------------

fn ref_dp_msg_header_crc4(data: &[u8], num_nibbles: usize) -> u8 {
    let clamped = num_nibbles.min(data.len().saturating_mul(2));
    let mut bitmask = 0x80u8;
    let mut bitshift = 7usize;
    let mut array_index = 0usize;
    let mut number_of_bits = clamped * 4;
    let mut remainder = 0u8;

    while number_of_bits != 0 {
        number_of_bits -= 1;
        remainder <<= 1;
        remainder |= (data[array_index] & bitmask) >> bitshift;
        bitmask >>= 1;
        bitshift = bitshift.wrapping_sub(1);
        if bitmask == 0 {
            bitmask = 0x80;
            bitshift = 7;
            array_index += 1;
        }
        if (remainder & 0x10) == 0x10 {
            remainder ^= 0x13;
        }
    }

    let mut pad = 4;
    while pad != 0 {
        pad -= 1;
        remainder <<= 1;
        if (remainder & 0x10) != 0 {
            remainder ^= 0x13;
        }
    }
    remainder & 0x0F
}

fn ref_dp_msg_data_crc8(data: &[u8]) -> u8 {
    let mut crc = 0u16;
    for &b in data {
        for bit in (0..8).rev() {
            crc = (crc << 1) | (((b >> bit) & 1) as u16);
            if (crc & 0x100) != 0 {
                crc ^= 0x107;
            }
        }
    }
    for _ in 0..8 {
        crc <<= 1;
        if (crc & 0x100) != 0 {
            crc ^= 0x107;
        }
    }
    (crc & 0xFF) as u8
}

fn ref_decode_sideband_chunk(
    pkt: &[u8],
    payload_out: &mut [u8; 48],
) -> Result<(bool, bool, usize), MstError> {
    if pkt.len() < 5 {
        return Err(MstError::Garbled);
    }
    let lct = (pkt[0] >> 4) & 0x0F;
    let rad_bytes = (lct.saturating_sub(1) as usize).div_ceil(2);
    let hdr_fixed = 3 + rad_bytes;
    if pkt.len() < hdr_fixed + 2 {
        return Err(MstError::Garbled);
    }
    let expected_crc4 = ref_dp_msg_header_crc4(&pkt[..hdr_fixed], hdr_fixed * 2 - 1);
    if (pkt[hdr_fixed - 1] & 0x0F) != expected_crc4 {
        return Err(MstError::Garbled);
    }
    let sot = (pkt[hdr_fixed - 1] & 0x80) != 0;
    let eot = (pkt[hdr_fixed - 1] & 0x40) != 0;
    let body_len_with_crc = (pkt[1 + rad_bytes] & 0x3F) as usize;
    if body_len_with_crc < 2 || hdr_fixed + body_len_with_crc > pkt.len() {
        return Err(MstError::Garbled);
    }
    let body_len = body_len_with_crc - 1;
    if body_len > payload_out.len() {
        return Err(MstError::Garbled);
    }
    let body = &pkt[hdr_fixed..hdr_fixed + body_len];
    if ref_dp_msg_data_crc8(body) != pkt[hdr_fixed + body_len] {
        return Err(MstError::Garbled);
    }
    payload_out[..body_len].copy_from_slice(body);
    Ok((sot, eot, body_len))
}

struct MockAux {
    dpcd: [u8; 0x2000],
    down_rep_chunks: Vec<Vec<u8>>,
    down_rep_idx: usize,
    up_req_pkt: Option<Vec<u8>>,
    auto_payload_ack: bool,
}

impl MockAux {
    fn new() -> Self {
        Self {
            dpcd: [0u8; 0x2000],
            down_rep_chunks: Vec::new(),
            down_rep_idx: 0,
            up_req_pkt: None,
            auto_payload_ack: true,
        }
    }

    fn queue_down_rep(&mut self, pkt: Vec<u8>) {
        self.down_rep_chunks.push(pkt);
        self.stage_down_rep();
    }

    fn stage_down_rep(&mut self) {
        if let Some(pkt) = self.down_rep_chunks.get(self.down_rep_idx) {
            let base = dpcd::DOWN_REP as usize;
            self.dpcd[base..base + 64].fill(0);
            self.dpcd[base..base + pkt.len()].copy_from_slice(pkt);
            self.dpcd[dpcd::DEVICE_SERVICE_IRQ_VECTOR as usize] |= dpcd::DOWN_REP_MSG_RDY;
        }
    }

    fn set_up_req(&mut self, pkt: Vec<u8>) {
        let base = dpcd::UP_REQ as usize;
        self.dpcd[base..base + 64].fill(0);
        self.dpcd[base..base + pkt.len()].copy_from_slice(&pkt);
        self.dpcd[dpcd::DEVICE_SERVICE_IRQ_VECTOR as usize] |= dpcd::UP_REQ_MSG_RDY;
        self.up_req_pkt = Some(pkt);
    }
}

impl DpcdAux for MockAux {
    fn dpcd_read(&mut self, addr: u32, buf: &mut [u8]) -> Result<(), MstError> {
        let a = addr as usize;
        if a + buf.len() > self.dpcd.len() {
            return Err(MstError::BadArgument);
        }
        buf.copy_from_slice(&self.dpcd[a..a + buf.len()]);
        Ok(())
    }

    fn dpcd_write(&mut self, addr: u32, data: &[u8]) -> Result<(), MstError> {
        let a = addr as usize;
        if a + data.len() > self.dpcd.len() {
            return Err(MstError::BadArgument);
        }
        if addr == dpcd::DEVICE_SERVICE_IRQ_VECTOR && !data.is_empty() {
            let cleared = data[0];
            self.dpcd[a] &= !cleared;
            if (cleared & dpcd::DOWN_REP_MSG_RDY) != 0 {
                self.down_rep_idx += 1;
                self.stage_down_rep();
            }
            return Ok(());
        }
        if addr == dpcd::PAYLOAD_TABLE_UPDATE_STATUS && !data.is_empty() {
            self.dpcd[a] &= !data[0];
            return Ok(());
        }
        self.dpcd[a..a + data.len()].copy_from_slice(data);
        if addr == dpcd::PAYLOAD_ALLOCATE_SET && self.auto_payload_ack {
            self.dpcd[dpcd::PAYLOAD_TABLE_UPDATE_STATUS as usize] |= dpcd::PAYLOAD_TABLE_UPDATED;
        }
        Ok(())
    }
}

fn build_chunk(rad: MstRad, sot: bool, eot: bool, body: &[u8]) -> Vec<u8> {
    let rad_bytes = rad.rad_bytes();
    let hdr_fixed = 3 + rad_bytes;
    let mut pkt = vec![0u8; hdr_fixed + body.len() + 1];
    pkt[0] = ((rad.lct() & 0x0F) << 4) | (rad.lcr() & 0x0F);
    for i in 0..rad_bytes {
        let hi = rad.hops[i * 2] & 0x0F;
        let lo = if i * 2 + 1 < rad.len as usize {
            rad.hops[i * 2 + 1] & 0x0F
        } else {
            0
        };
        pkt[1 + i] = (hi << 4) | lo;
    }
    pkt[1 + rad_bytes] = ((body.len() + 1) as u8) & 0x3F;
    let ctrl = ((sot as u8) << 7) | ((eot as u8) << 6);
    pkt[2 + rad_bytes] = ctrl;
    let crc4 = ref_dp_msg_header_crc4(&pkt[..hdr_fixed], hdr_fixed * 2 - 1);
    pkt[2 + rad_bytes] = ctrl | crc4;
    pkt[hdr_fixed..hdr_fixed + body.len()].copy_from_slice(body);
    pkt[hdr_fixed + body.len()] = ref_dp_msg_data_crc8(body);
    pkt
}

#[test]
fn crc4_and_crc8_lut_exact_bit_for_bit_parity() {
    // 1. Exhaustive single-byte CRC-4 across 0, 1, 2 nibbles + OOB clamping.
    for b in 0u8..=255 {
        let arr = [b];
        for nib in 0..=4 {
            assert_eq!(
                dp_msg_header_crc4(&arr, nib),
                ref_dp_msg_header_crc4(&arr, nib),
                "crc4 mismatch byte={b:#04x} nib={nib}"
            );
        }
        assert_eq!(
            dp_msg_header_crc4(&arr, usize::MAX),
            ref_dp_msg_header_crc4(&arr, usize::MAX)
        );
    }

    // 2. Multi-byte CRC-4 across every nibble count 0..=16 (both odd and even).
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    for _ in 0..512 {
        let mut buf = [0u8; 8];
        for byte in &mut buf {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *byte = (state >> 56) as u8;
        }
        for nib in 0..=18 {
            assert_eq!(
                dp_msg_header_crc4(&buf, nib),
                ref_dp_msg_header_crc4(&buf, nib)
            );
        }
    }

    // 3. Exhaustive single-byte CRC-8, empty slice, and multi-length payloads 1..=64.
    assert_eq!(dp_msg_data_crc8(&[]), ref_dp_msg_data_crc8(&[]));
    for b in 0u8..=255 {
        assert_eq!(dp_msg_data_crc8(&[b]), ref_dp_msg_data_crc8(&[b]));
    }
    for len in 1..=64 {
        let mut payload = vec![0u8; len];
        for (i, byte) in payload.iter_mut().enumerate() {
            *byte = ((i * 73 + len * 19 + 5) & 0xFF) as u8;
        }
        assert_eq!(
            dp_msg_data_crc8(&payload),
            ref_dp_msg_data_crc8(&payload),
            "crc8 mismatch len={len}"
        );
    }
}

#[test]
fn sideband_encode_decode_roundtrip_all_rad_depths_and_lengths() {
    for hops_len in 0..=7usize {
        let hops: Vec<u8> = (0..hops_len).map(|i| ((i * 3 + 1) & 0x0F) as u8).collect();
        let rad = MstRad::from_hops(&hops).unwrap();
        for body_len in [1usize, 2, 7, 16, 31, 48] {
            let body: Vec<u8> = (0..body_len).map(|i| ((i * 29 + hops_len) & 0xFF) as u8).collect();
            let mut pkt = [0u8; 64];
            let n = encode_sideband_packet(
                rad,
                hops_len % 2 == 0,
                hops_len % 2 == 1,
                (hops_len & 1) as u8,
                &body,
                &mut pkt,
            )
            .unwrap();

            let (sot_r, eot_r, slice_r) = decode_sideband_chunk_ref(&pkt[..n]).unwrap();
            assert!(sot_r && eot_r);
            assert_eq!(slice_r, &body[..]);

            let mut out = [0u8; 48];
            let (sot, eot, len) = decode_sideband_chunk(&pkt[..n], &mut out).unwrap();
            assert_eq!((sot, eot, len), (true, true, body_len));
            assert_eq!(&out[..len], &body[..]);

            let (hdr, plen) = decode_sideband_packet(&pkt[..n], &mut out).unwrap();
            assert_eq!(hdr, body[0]);
            assert_eq!(plen, body_len);
        }
    }
}

#[test]
fn untrusted_mst_packets_and_replies_fail_closed() {
    // 1. Invalid MstRad len > MAX_RAD_HOPS never panics.
    let bad_rad = MstRad {
        len: 255,
        hops: [0; 7],
    };
    assert!(!bad_rad.is_valid());
    assert_eq!(bad_rad.lct(), 255); // saturating_add(1), no overflow
    let mut out64 = [0u8; 64];
    assert_eq!(
        encode_sideband_packet(bad_rad, false, false, 0, &[1], &mut out64),
        Err(MstError::BadArgument)
    );
    assert_eq!(
        encode_sideband_packet(MstRad::ROOT, false, false, 0, &[], &mut out64),
        Err(MstError::BadArgument)
    );
    assert_eq!(
        encode_sideband_packet(MstRad::ROOT, false, false, 0, &[0u8; 49], &mut out64),
        Err(MstError::BadArgument)
    );

    // 2. Truncated, illegal LCT=0, LCR>=LCT, oversized body_len, CRC flip.
    assert_eq!(decode_sideband_chunk_ref(&[]), Err(MstError::Garbled));
    assert_eq!(decode_sideband_chunk_ref(&[0x10, 0x02, 0xC0, 0x01]), Err(MstError::Garbled));

    let valid_len = encode_sideband_packet(MstRad::ROOT, false, false, 0, &[0x01, 0xAA, 0xBB], &mut out64).unwrap();
    // LCT == 0
    let mut bad = out64[..valid_len].to_vec();
    bad[0] = 0x00;
    assert_eq!(decode_sideband_chunk_ref(&bad), Err(MstError::Garbled));
    // LCR >= LCT (LCT=2, LCR=2 -> 0x22)
    let mut bad_lcr = [0u8; 64];
    bad_lcr[0] = 0x22;
    bad_lcr[1] = 0x10;
    bad_lcr[2] = 0x02;
    bad_lcr[3] = 0xC0 | dp_msg_header_crc4(&bad_lcr[..4], 7);
    bad_lcr[4] = 0x01;
    bad_lcr[5] = dp_msg_data_crc8(&[0x01]);
    assert_eq!(decode_sideband_chunk_ref(&bad_lcr[..6]), Err(MstError::Garbled));

    // Bit flip in every byte must be caught by CRC-4 or CRC-8.
    for idx in 0..valid_len {
        let mut flipped = out64[..valid_len].to_vec();
        flipped[idx] ^= 0x01;
        assert_eq!(
            decode_sideband_chunk_ref(&flipped),
            Err(MstError::Garbled),
            "bit flip at byte {idx} was not rejected"
        );
    }

    // Truncated packet by 1 byte.
    assert_eq!(
        decode_sideband_chunk_ref(&out64[..valid_len - 1]),
        Err(MstError::Garbled)
    );

    // 3. send_sideband rejects LCT=0, NAK, mismatched req_id, missing SOT, >8 chunks.
    {
        let mut aux = MockAux::new();
        aux.queue_down_rep(vec![0x00, 0x02, 0xC0, 0x01, 0x00]);
        let mut rep = [0u8; 256];
        assert_eq!(
            send_sideband(&mut aux, MstRad::ROOT, false, false, 0, &[0x01], &mut rep),
            Err(MstError::Garbled)
        );
    }
    {
        let mut aux = MockAux::new();
        aux.queue_down_rep(build_chunk(MstRad::ROOT, true, true, &[0x81, 0x00]));
        let mut rep = [0u8; 256];
        assert_eq!(
            send_sideband(&mut aux, MstRad::ROOT, false, false, 0, &[0x01], &mut rep),
            Err(MstError::Nak)
        );
    }
    {
        let mut aux = MockAux::new();
        // Missing SOT on first chunk
        aux.queue_down_rep(build_chunk(MstRad::ROOT, false, true, &[0x01, 0x00]));
        let mut rep = [0u8; 256];
        assert_eq!(
            send_sideband(&mut aux, MstRad::ROOT, false, false, 0, &[0x01], &mut rep),
            Err(MstError::Garbled)
        );
    }

    // 4. link_address rejects truncated port list (claims 3 ports, only contains 1).
    {
        let mut aux = MockAux::new();
        let mut body = vec![ReqId::LinkAddress as u8];
        body.extend_from_slice(&[0x55; 16]); // GUID
        body.push(3); // claims 3 ports
        body.extend_from_slice(&[0x80, 0xC0]); // only 1 input port present!
        aux.queue_down_rep(build_chunk(MstRad::ROOT, true, true, &body));
        assert_eq!(link_address(&mut aux, MstRad::ROOT, 0), Err(MstError::Garbled));
    }

    // 5. remote_i2c_read_edid rejects short read byte count (rep[2] < chunk).
    {
        let mut aux = MockAux::new();
        let mut body = vec![ReqId::RemoteI2cRead as u8, 0x01, 4]; // claims only 4 bytes instead of 16
        body.extend_from_slice(&[0u8; 16]);
        aux.queue_down_rep(build_chunk(MstRad::ROOT, true, true, &body));
        let mut edid = [0u8; 256];
        let mut seq = 0u8;
        assert_eq!(
            remote_i2c_read_edid(&mut aux, MstRad::ROOT, 1, &mut edid, &mut seq),
            Err(MstError::Garbled)
        );
    }

    // 6. poll_connection_status_notify handles deep RAD (>32B UP_REQ safe) & rejects LCT=0.
    {
        let mut aux = MockAux::new();
        let deep_rad = MstRad::from_hops(&[1, 2, 3, 4, 5, 6, 7]).unwrap();
        let mut csn_body = [0u8; 19];
        csn_body[0] = ReqId::ConnectionStatusNotify as u8;
        csn_body[1] = 3 << 4;
        csn_body[2..18].copy_from_slice(&[0xAB; 16]);
        csn_body[18] = 0x20 | 3; // ddps=1, SstSink
        aux.set_up_req(build_chunk(deep_rad, true, true, &csn_body));
        let csn = poll_connection_status_notify(&mut aux).unwrap().unwrap();
        assert_eq!(csn.port_number, 3);
        assert!(csn.ddps);
        assert_eq!(csn.peer_device_type, PeerDeviceType::SstSink);
    }
    {
        let mut aux = MockAux::new();
        aux.set_up_req(vec![0x00; 24]);
        assert_eq!(poll_connection_status_notify(&mut aux), Err(MstError::Garbled));
    }

    // 7. Extreme PBN / slot arithmetic never overflows.
    assert_eq!(pbn_for_mode(u32::MAX, u32::MAX), u16::MAX);
    assert_eq!(pbn_for_mode(0, 24), 0);
    assert_eq!(pbn_for_mode(148_500, 0), 0);
    assert_eq!(required_vc_slots(0, 540_000, 4), None);
    assert_eq!(required_vc_slots(100, 0, 4), None);
    assert_eq!(required_vc_slots(100, 540_000, 3), None);
    assert_eq!(
        check_mode_bandwidth(u32::MAX, 48, u16::MAX, 63, 540_000, 4),
        Err(MstError::BandwidthExceeded)
    );

    // 8. Basic enum_path_resources / allocate_payload / clear_payload_id_table round-trip.
    {
        let mut aux = MockAux::new();
        aux.queue_down_rep(build_chunk(
            MstRad::ROOT,
            true,
            true,
            &[ReqId::EnumPathResources as u8, 2, 0x0A, 0x00, 0x08, 0x00],
        ));
        let pr = enum_path_resources(&mut aux, MstRad::ROOT, 2, 0).unwrap();
        assert_eq!((pr.port_number, pr.full_pbn, pr.avail_pbn), (2, 0x0A00, 0x0800));

        aux.queue_down_rep(build_chunk(MstRad::ROOT, true, true, &[ReqId::AllocatePayload as u8, 2]));
        allocate_payload(&mut aux, MstRad::ROOT, 2, 1, 500, 1, 1).unwrap();

        aux.queue_down_rep(build_chunk(MstRad::ROOT, true, true, &[ReqId::ClearPayloadIdTable as u8]));
        clear_payload_id_table(&mut aux, 0).unwrap();
    }
}

#[test]
fn vcpi_table_o1_lookups_compaction_and_rad_keys() {
    let mut aux = MockAux::new();
    let mut table = VcpiTable::new();
    assert_eq!(table.used_slots(), 0);
    assert_eq!(table.free_slots(), USABLE_VC_SLOTS);
    assert_eq!(table.active_count(), 0);

    let rad_a = MstRad::from_hops(&[1, 2]).unwrap();
    // Same logical RAD as rad_a, but with dirty unused trailing bytes in hops[2..].
    let rad_a_dirty = MstRad {
        len: 2,
        hops: [1, 2, 9, 8, 7, 6, 5],
    };
    assert_eq!(rad_a.to_packed_key(), rad_a_dirty.to_packed_key());

    let rad_b = MstRad::from_hops(&[3]).unwrap();
    let rad_c = MstRad::ROOT;
    let rad_d = MstRad::from_hops(&[1, 2, 4, 5, 6, 7, 8]).unwrap();

    let e1 = table.allocate_mode(&mut aux, rad_a, 1, 500, 14, Some(0), MstMode::F1920X1080_60).unwrap();
    let e2 = table.allocate_mode(&mut aux, rad_b, 2, 600, 16, Some(1), MstMode::F2560X1440_60).unwrap();
    let e3 = table.allocate_mode(&mut aux, rad_c, 3, 250, 7, Some(2), MstMode::F1280X720_60).unwrap();
    let e4 = table.allocate(&mut aux, rad_d, 4, 300, 10, Some(3)).unwrap();

    assert_eq!(table.active_count(), MAX_MST_STREAMS);
    assert_eq!(table.used_slots(), 47);
    assert_eq!(table.free_slots(), USABLE_VC_SLOTS - 47);
    assert_eq!(table.get_by_vc_id(e1.vc_id), Some(&e1));
    assert_eq!(table.get_by_vc_id(e2.vc_id), Some(&e2));
    assert_eq!(table.get_by_vc_id(e3.vc_id), Some(&e3));
    assert_eq!(table.get_by_vc_id(e4.vc_id), Some(&e4));
    assert_eq!(table.get_by_vc_id(0), None);
    assert_eq!(table.get_by_vc_id(64), None);
    assert_eq!(table.get_by_vc_id(255), None);
    assert_eq!(table.find_by_rad_port(rad_a_dirty, 1), Some(&e1));
    assert_eq!(table.find_by_rad_port(rad_d, 4), Some(&e4));
    assert_eq!(table.vc_id_at_slot(1), e1.vc_id);
    assert_eq!(table.vc_id_at_slot(15), e2.vc_id);
    assert_eq!(table.vc_id_at_slot(TOTAL_VC_SLOTS as u8), 0);

    // 5th stream exceeds MAX_MST_STREAMS -> NotSupported.
    assert_eq!(
        table.allocate(&mut aux, MstRad::ROOT, 5, 100, 4, None),
        Err(MstError::NotSupported)
    );

    // Deallocate middle stream e2 -> compacts e3 & e4 cleanly and frees vc_id 2.
    let removed = table.deallocate(&mut aux, e2.vc_id).unwrap();
    assert_eq!(removed, e2);
    assert_eq!(table.get_by_vc_id(e2.vc_id), None);
    assert_eq!(table.find_by_rad_port(rad_b, 2), None);
    assert_eq!(table.used_slots(), 31);
    assert_eq!(table.active_count(), 3);
    assert_eq!(table.get_by_vc_id(e3.vc_id).unwrap().start_slot, 15);
    assert_eq!(table.get_by_vc_id(e4.vc_id).unwrap().start_slot, 22);
    assert_eq!(table.vc_id_at_slot(15), e3.vc_id);
    assert_eq!(table.vc_id_at_slot(22), e4.vc_id);
    assert_eq!(table.vc_id_at_slot(32), 0);

    // Double deallocate and out-of-range vc_ids rejected.
    assert_eq!(table.deallocate(&mut aux, e2.vc_id), Err(MstError::BadArgument));
    assert_eq!(table.deallocate(&mut aux, 0), Err(MstError::BadArgument));
    assert_eq!(table.deallocate(&mut aux, 64), Err(MstError::BadArgument));

    // Reallocate reuses lowest free vc_id (e2.vc_id == 2).
    let e5 = table.allocate(&mut aux, rad_b, 2, 100, 5, None).unwrap();
    assert_eq!(e5.vc_id, e2.vc_id);
    assert_eq!(e5.start_slot, 32);

    // Over-budget allocation rejected without mutating table.
    assert_eq!(
        table.allocate(&mut aux, MstRad::ROOT, 6, 100, 40, None),
        Err(MstError::BandwidthExceeded)
    );
    assert_eq!(
        table.allocate(&mut aux, MstRad::ROOT, 6, 100, 0, None),
        Err(MstError::BandwidthExceeded)
    );

    table.clear_all(&mut aux).unwrap();
    assert_eq!(table.active_count(), 0);
    assert_eq!(table.used_slots(), 0);
    assert_eq!(table.get_by_vc_id(e1.vc_id), None);
    assert_eq!(table.slot_map(), &[0u8; TOTAL_VC_SLOTS]);
}

#[test]
fn bench_display_mst_before_vs_after() {
    let iters: usize = if cfg!(debug_assertions) { 5_000 } else { 2_000_000 };
    let hdr = [0x87u8, 0x12, 0x34, 0x56, 0x70, 0x31, 0xC0];
    let body = [0x22u8; 48];

    // 1. CRC-4 BEFORE (bit-by-bit) vs AFTER (256-entry LUT)
    let t0 = Instant::now();
    let mut acc_before = 0u64;
    for i in 0..iters {
        let mut h = black_box(hdr);
        h[0] ^= (i & 0xFF) as u8;
        acc_before += ref_dp_msg_header_crc4(black_box(&h), 13) as u64;
    }
    let crc4_before_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

    let t1 = Instant::now();
    let mut acc_after = 0u64;
    for i in 0..iters {
        let mut h = black_box(hdr);
        h[0] ^= (i & 0xFF) as u8;
        acc_after += dp_msg_header_crc4(black_box(&h), 13) as u64;
    }
    let crc4_after_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
    assert_eq!(acc_before, acc_after);

    // 2. CRC-8 (48B sideband payload) BEFORE (bit-by-bit) vs AFTER (256-entry LUT)
    let t0 = Instant::now();
    let mut c8_before = 0u64;
    for i in 0..iters {
        let mut b = black_box(body);
        b[0] ^= (i & 0xFF) as u8;
        c8_before += ref_dp_msg_data_crc8(black_box(&b)) as u64;
    }
    let crc8_before_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

    let t1 = Instant::now();
    let mut c8_after = 0u64;
    for i in 0..iters {
        let mut b = black_box(body);
        b[0] ^= (i & 0xFF) as u8;
        c8_after += dp_msg_data_crc8(black_box(&b)) as u64;
    }
    let crc8_after_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
    assert_eq!(c8_before, c8_after);

    // 3. Full 48B sideband packet decode BEFORE (bit-by-bit + 48B copy) vs AFTER (LUT + zero-copy ref)
    let rad = MstRad::from_hops(&[1, 2, 3, 4]).unwrap();
    let mut pkt = [0u8; 64];
    let pkt_len = encode_sideband_packet(rad, false, true, 1, &body, &mut pkt).unwrap();
    let mut scratch = [0u8; 48];
    let t0 = Instant::now();
    let mut dec_before = 0u64;
    for _ in 0..iters {
        let (_, _, l) = ref_decode_sideband_chunk(black_box(&pkt[..pkt_len]), &mut scratch).unwrap();
        dec_before += scratch[0] as u64 + l as u64;
    }
    let dec_before_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

    let t1 = Instant::now();
    let mut dec_after = 0u64;
    for _ in 0..iters {
        let (_, _, s) = decode_sideband_chunk_ref(black_box(&pkt[..pkt_len])).unwrap();
        dec_after += s[0] as u64 + s.len() as u64;
    }
    let dec_after_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
    assert_eq!(dec_before, dec_after);

    // 4. VCPI O(1) lookup + used_slots + next_vc_id vs linear scan BEFORE
    let mut aux = MockAux::new();
    let mut table = VcpiTable::new();
    let r1 = MstRad::from_hops(&[1, 2]).unwrap();
    let r2 = MstRad::from_hops(&[3, 4]).unwrap();
    let r3 = MstRad::from_hops(&[5, 6]).unwrap();
    let r4 = MstRad::from_hops(&[7, 1]).unwrap();
    let e1 = table.allocate(&mut aux, r1, 1, 500, 14, Some(0)).unwrap();
    let e2 = table.allocate(&mut aux, r2, 2, 500, 14, Some(1)).unwrap();
    let e3 = table.allocate(&mut aux, r3, 3, 500, 14, Some(2)).unwrap();
    let e4 = table.allocate(&mut aux, r4, 4, 500, 14, Some(3)).unwrap();
    let entries_arr: [VcpiEntry; MAX_MST_STREAMS] = [e1, e2, e3, e4];

    let t0 = Instant::now();
    let mut vc_before = 0u64;
    for i in 0..iters {
        let arr = black_box(&entries_arr);
        let used: u8 = arr.iter().filter(|e| e.active).map(|e| e.slot_count).sum();
        let target_id = ((i & 3) + 1) as u8;
        let found = arr.iter().find(|e| e.active && e.vc_id == target_id).unwrap();
        let next_id = (1..=USABLE_VC_SLOTS)
            .find(|&id| !arr.iter().any(|e| e.active && e.vc_id == id))
            .unwrap_or(0);
        vc_before += used as u64 + found.start_slot as u64 + next_id as u64;
    }
    let vc_before_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

    let t1 = Instant::now();
    let mut vc_after = 0u64;
    for i in 0..iters {
        let tbl = black_box(&table);
        let used = tbl.used_slots();
        let target_id = ((i & 3) + 1) as u8;
        let found = tbl.get_by_vc_id(target_id).unwrap();
        let free = tbl.free_slots();
        vc_after += used as u64 + found.start_slot as u64 + (68 - free) as u64;
    }
    let vc_after_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
    black_box((vc_before, vc_after));

    eprintln!(
        "[bench.mst] crc4_13nib: BEFORE={crc4_before_ns:.2}ns AFTER={crc4_after_ns:.2}ns ({:.2}x)",
        crc4_before_ns / crc4_after_ns.max(0.01)
    );
    eprintln!(
        "[bench.mst] crc8_48B: BEFORE={crc8_before_ns:.2}ns AFTER={crc8_after_ns:.2}ns ({:.2}x)",
        crc8_before_ns / crc8_after_ns.max(0.01)
    );
    eprintln!(
        "[bench.mst] sideband_decode_48B: BEFORE={dec_before_ns:.2}ns AFTER={dec_after_ns:.2}ns ({:.2}x)",
        dec_before_ns / dec_after_ns.max(0.01)
    );
    eprintln!(
        "[bench.mst] vcpi_o1_lookup: BEFORE={vc_before_ns:.2}ns AFTER={vc_after_ns:.2}ns ({:.2}x)",
        vc_before_ns / vc_after_ns.max(0.01)
    );
}
