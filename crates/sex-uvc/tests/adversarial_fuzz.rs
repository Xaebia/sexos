// SPDX-License-Identifier: GPL-3.0-only
//! Adversarial fuzz, regression, and malformed packet tests for sex-uvc.

use sex_uvc::control::{ControlError, UsbSetupPacket, VideoProbeCommitControl};
use sex_uvc::descriptors::{
    parse_descriptors, DescriptorError, FormatKind, CC_VIDEO, DESC_CS_INTERFACE, DESC_ENDPOINT,
    DESC_INTERFACE, DESC_INTERFACE_ASSOCIATION, GUID_YUY2, ITT_CAMERA, SC_VIDEOCONTROL,
    SC_VIDEOSTREAMING, VC_EXTENSION_UNIT, VC_HEADER, VC_INPUT_TERMINAL, VC_OUTPUT_TERMINAL,
    VC_PROCESSING_UNIT, VC_SELECTOR_UNIT, VS_FORMAT_MJPEG, VS_FORMAT_UNCOMPRESSED, VS_FRAME_MJPEG,
    VS_FRAME_UNCOMPRESSED, VS_INPUT_HEADER, VS_STILL_IMAGE_FRAME,
};
use sex_uvc::fixture::{WireError, WireMessage, MSG_COMMIT_ACK, MSG_START_STREAM, WIRE_MAGIC};
use sex_uvc::isp_3a::{Isp3aConfig, Isp3aController};
use sex_uvc::photobooth::{
    apply_filter, compose_burst_contact_sheet, draw_text_8x8, render_effects_grid, Filter,
};
use sex_uvc::pixel::{decode_frame, mjpeg_to_argb, scale_argb_fit, PixelError};
use sex_uvc::stream::{
    StreamError, UvcPayloadHeader, UvcStreamAssembler, HEADER_INFO_EOF, HEADER_INFO_ERR,
    HEADER_INFO_FID, HEADER_INFO_PTS, HEADER_INFO_STI,
};
use sex_uvc::uvc15_pipeline::{
    UvcFrameAssembler, UvcPacketHeader, UvcPixelFormat, BFH_EOF, BFH_FID,
};
use sex_uvc::virtual_cam::{VirtualCamError, VirtualCamFormat, VirtualCamHeader};
use sex_uvc::SyntheticUvcDevice;

#[test]
fn test_descriptor_truncation_fuzz() {
    let dev = SyntheticUvcDevice::new(640, 480, 30);
    let valid_desc = dev.binary_descriptors();

    // Verify valid descriptors parse cleanly
    assert!(parse_descriptors(&valid_desc).is_ok());

    // Truncate at every single byte index from 0 to len - 1
    for i in 0..valid_desc.len() {
        let truncated = &valid_desc[..i];
        let res = parse_descriptors(truncated);
        // It must safely return an Err (never panic!)
        assert!(res.is_err(), "Truncated at index {} unexpectedly succeeded", i);
    }
}

#[test]
fn test_descriptor_corrupt_lengths() {
    let dev = SyntheticUvcDevice::new(320, 240, 15);
    let valid_desc = dev.binary_descriptors();

    let mut offset = 0;
    while offset < valid_desc.len() {
        let len = valid_desc[offset] as usize;

        let mut corrupt = valid_desc.clone();
        corrupt[offset] = 255; // Oversized length
        assert!(parse_descriptors(&corrupt).is_err());

        let mut corrupt_zero = valid_desc.clone();
        corrupt_zero[offset] = 0; // Illegal zero length
        assert!(parse_descriptors(&corrupt_zero).is_err());

        let mut corrupt_one = valid_desc.clone();
        corrupt_one[offset] = 1; // Illegal short length
        assert!(parse_descriptors(&corrupt_one).is_err());

        if len < 2 { break; }
        offset += len;
    }
}

#[test]
fn test_stream_assembler_header_fuzz() {
    let mut asm = UvcStreamAssembler::new(1024 * 1024);

    // Empty packet
    assert_eq!(asm.push_packet(&[]), Err(StreamError::PacketTooShort));

    // 1-byte packet
    assert_eq!(asm.push_packet(&[0x01]), Err(StreamError::PacketTooShort));

    // Header length 0 or 1
    assert_eq!(asm.push_packet(&[0x00, 0x00]), Err(StreamError::HeaderLengthInvalid));
    assert_eq!(asm.push_packet(&[0x01, 0x00]), Err(StreamError::HeaderLengthInvalid));

    // Header length greater than packet length
    assert_eq!(asm.push_packet(&[0x05, 0x00, 0x01]), Err(StreamError::HeaderLengthInvalid));

    // PTS flag set but header too short for PTS
    assert_eq!(asm.push_packet(&[0x04, 0x04, 0x01, 0x02]), Err(StreamError::HeaderLengthInvalid));

    // SCR flag set but header too short for SCR
    assert_eq!(asm.push_packet(&[0x06, 0x08, 0x01, 0x02, 0x03, 0x04]), Err(StreamError::HeaderLengthInvalid));
}

#[test]
fn test_stream_assembler_quota_exhaustion() {
    // 500 byte limit
    let mut asm = UvcStreamAssembler::new(500);

    // Send packet of 400 bytes payload
    let mut pkt1 = vec![0u8; 402];
    pkt1[0] = 2; // header len
    pkt1[1] = 0; // FID = 0, EOF = 0
    assert!(asm.push_packet(&pkt1).unwrap().is_none());

    // Send another 400 bytes payload (total 800 > 500)
    let mut pkt2 = vec![0u8; 402];
    pkt2[0] = 2;
    pkt2[1] = 0;
    assert_eq!(asm.push_packet(&pkt2), Err(StreamError::FrameTooLarge));
    assert_eq!(asm.frames_corrupted, 1);
}

#[test]
fn test_stream_assembler_err_bit_drops_frame() {
    let mut asm = UvcStreamAssembler::new(1024 * 1024);

    // Send valid first packet
    let mut pkt1 = vec![0u8; 100];
    pkt1[0] = 2;
    pkt1[1] = 0;
    assert!(asm.push_packet(&pkt1).unwrap().is_none());

    // Send second packet with ERR bit (0x40)
    let mut pkt2 = vec![0u8; 100];
    pkt2[0] = 2;
    pkt2[1] = 0x40;
    assert_eq!(asm.push_packet(&pkt2), Err(StreamError::CorruptFrame));
    assert_eq!(asm.frames_corrupted, 1);

    // New valid frame starts
    let mut pkt3 = vec![0u8; 100];
    pkt3[0] = 2;
    pkt3[1] = 0x03; // FID = 1, EOF = 1
    let completed = asm.push_packet(&pkt3).unwrap();
    assert!(completed.is_some());
    assert_eq!(completed.unwrap().data.len(), 98);
    assert_eq!(asm.frames_received, 1);
}

#[test]
fn test_stream_assembler_err_bit_drops_trailing_same_fid_packets() {
    let mut asm = UvcStreamAssembler::new(4096);

    // Frame 0 (FID=0): first packet OK, second has ERR, third is trailing EOF on SAME FID=0.
    let p1 = [2u8, 0x00, 0xAA, 0xBB];
    assert_eq!(asm.push_packet(&p1), Ok(None));

    let p2_err = [2u8, HEADER_INFO_ERR, 0xDE, 0xAD];
    assert_eq!(asm.push_packet(&p2_err), Err(StreamError::CorruptFrame));

    // Trailing packet of the SAME corrupted frame MUST NOT emit a partial frame!
    let p3_tail = [2u8, HEADER_INFO_EOF, 0xCC, 0xDD];
    assert_eq!(asm.push_packet(&p3_tail), Ok(None));
    assert_eq!(asm.frames_received, 0);
    assert_eq!(asm.frames_corrupted, 1);

    // Next clean frame on FID=1 recovers cleanly.
    let p4 = [2u8, HEADER_INFO_FID | HEADER_INFO_EOF, 0x11, 0x22];
    let frame = asm.push_packet(&p4).unwrap().expect("clean recovery frame");
    assert_eq!(frame.data, vec![0x11, 0x22]);
    assert!(frame.fid);
    assert_eq!(asm.frames_received, 1);
}

#[test]
fn test_stream_assembler_oversize_drops_trailing_and_fid_eof_preserves_both() {
    // 1. Oversize taint must drop trailing packets on the same FID without re-counting.
    let mut asm = UvcStreamAssembler::new(8);
    assert_eq!(asm.push_packet(&[2, 0, 1, 2, 3, 4, 5]), Ok(None));
    assert_eq!(
        asm.push_packet(&[2, 0, 6, 7, 8, 9]),
        Err(StreamError::FrameTooLarge)
    );
    assert_eq!(asm.frames_corrupted, 1);
    assert_eq!(asm.push_packet(&[2, HEADER_INFO_EOF, 10]), Ok(None));
    assert_eq!(asm.frames_corrupted, 1);
    assert_eq!(asm.frames_received, 0);

    // 2. FID toggle + EOF in one packet must preserve both frames without stale PTS/STI leaks.
    let mut p_a = vec![6u8, HEADER_INFO_PTS | HEADER_INFO_STI];
    p_a.extend_from_slice(&0x1234_5678u32.to_le_bytes());
    p_a.extend_from_slice(&[0xAA, 0xBB]);
    assert_eq!(asm.push_packet(&p_a), Ok(None));

    // Second packet of frame A drops STI bit; STI must stay latched for frame A.
    assert_eq!(asm.push_packet(&[2, 0x00, 0xCC]), Ok(None));

    // Frame B toggles FID and sets EOF immediately with no PTS and no STI.
    let p_b = [2u8, HEADER_INFO_FID | HEADER_INFO_EOF, 0x99];
    let frame_a = asm.push_packet(&p_b).unwrap().expect("frame A preserved");
    assert_eq!(frame_a.data, vec![0xAA, 0xBB, 0xCC]);
    assert_eq!(frame_a.pts, Some(0x1234_5678));
    assert!(frame_a.still_image);
    assert!(!frame_a.fid);

    let frame_b = asm.pop_frame().expect("frame B queued");
    assert_eq!(frame_b.data, vec![0x99]);
    assert_eq!(frame_b.pts, None, "stale PTS must not leak across frames");
    assert!(!frame_b.still_image, "stale STI must not leak across frames");
    assert!(frame_b.fid);
    assert_eq!(asm.pop_frame(), None);
}

#[test]
fn test_ready_queues_bounded_under_hostile_fid_eof_flood() {
    // Hostile stream toggles FID + EOF repeatedly while caller never calls pop_frame().
    let mut legacy = UvcStreamAssembler::new(64);
    let mut v15 = UvcFrameAssembler::new(UvcPixelFormat::Mjpeg, 64);

    for i in 0..200u32 {
        let fid_bit = if i & 1 == 0 { 0 } else { HEADER_INFO_FID };
        let _ = legacy.push_packet(&[2, fid_bit, 1, 2]);
        let _ = legacy.push_packet(&[2, (fid_bit ^ HEADER_INFO_FID) | HEADER_INFO_EOF, 3, 4]);

        let v15_fid = if i & 1 == 0 { 0 } else { BFH_FID };
        let _ = v15.push_packet(&[2, v15_fid, 1, 2]);
        let _ = v15.push_packet(&[2, (v15_fid ^ BFH_FID) | BFH_EOF, 3, 4]);
    }

    let mut drained_legacy = 0;
    while legacy.pop_frame().is_some() {
        drained_legacy += 1;
    }
    let mut drained_v15 = 0;
    while v15.pop_frame().is_some() {
        drained_v15 += 1;
    }
    assert!(drained_legacy <= 8, "legacy ready queue unbounded: {}", drained_legacy);
    assert!(drained_v15 <= 8, "uvc15 ready queue unbounded: {}", drained_v15);
}

#[test]
fn test_descriptor_hardening_rejects_malformed_frames_units_and_audio_hijack() {
    let dev = SyntheticUvcDevice::new(640, 480, 30);
    let base = dev.binary_descriptors();

    // 1. Composite USB AudioControl/AudioStreaming interfaces must NOT hijack VideoControl/Streaming.
    let mut with_audio = base.clone();
    // Audio IAD (class 0x01)
    with_audio.extend_from_slice(&[8, DESC_INTERFACE_ASSOCIATION, 2, 2, 0x01, 0x00, 0x00, 0]);
    // AudioControl interface (class 0x01, subclass 0x01 == SC_VIDEOCONTROL!)
    with_audio.extend_from_slice(&[9, DESC_INTERFACE, 2, 0, 0, 0x01, 0x01, 0, 0]);
    // Audio CS_INTERFACE subtype 0x01 (same byte as VC_HEADER, short 9-byte audio header)
    with_audio.extend_from_slice(&[9, DESC_CS_INTERFACE, 0x01, 0x00, 0x01, 0x09, 0x00, 0x01, 0x03]);
    // AudioStreaming interface (class 0x01, subclass 0x02 == SC_VIDEOSTREAMING!)
    with_audio.extend_from_slice(&[9, DESC_INTERFACE, 3, 0, 0, 0x01, 0x02, 0, 0]);
    let parsed = parse_descriptors(&with_audio).expect("composite audio+video must parse");
    assert_eq!(parsed.control.interface_number, 0);
    assert_eq!(parsed.streaming.len(), 1);
    assert_eq!(parsed.iad.unwrap().function_class, CC_VIDEO);

    // 2. Alternate setting of the same VideoStreaming interface attaches isoc endpoint cleanly.
    let mut with_alt = base.clone();
    with_alt.extend_from_slice(&[9, DESC_INTERFACE, 1, 1, 1, CC_VIDEO, SC_VIDEOSTREAMING, 0, 0]);
    with_alt.extend_from_slice(&[7, DESC_ENDPOINT, 0x82, 0x05, 0x00, 0x0C, 0x01]);
    let parsed_alt = parse_descriptors(&with_alt).expect("alt setting on VS must attach endpoints");
    assert_eq!(parsed_alt.streaming.len(), 1);
    assert_eq!(parsed_alt.streaming[0].endpoints.len(), 2);

    // 3. Zero width / zero height / zero interval / overflow width*height*bpp rejected.
    let make_single_frame_desc = |w: u16, h: u16, bpp: u8, def_iv: u32, iv_type: u8, extra_iv: &[u8]| {
        let mut d = Vec::new();
        d.extend_from_slice(&[9, DESC_INTERFACE, 0, 0, 0, CC_VIDEO, SC_VIDEOCONTROL, 0, 0]);
        d.extend_from_slice(&[13, DESC_CS_INTERFACE, VC_HEADER, 0x10, 0x01, 13, 0, 0, 0, 0, 0, 1, 1]);
        d.extend_from_slice(&[9, DESC_INTERFACE, 1, 0, 1, CC_VIDEO, SC_VIDEOSTREAMING, 0, 0]);
        d.extend_from_slice(&[14, DESC_CS_INTERFACE, VS_INPUT_HEADER, 1, 14, 0, 0x81, 0, 3, 0, 0, 0, 1, 0]);
        d.extend_from_slice(&[27, DESC_CS_INTERFACE, VS_FORMAT_UNCOMPRESSED, 1, 1]);
        d.extend_from_slice(&GUID_YUY2);
        d.extend_from_slice(&[bpp, 1, 4, 3, 0, 0]);
        let frame_len = (26 + extra_iv.len()) as u8;
        d.extend_from_slice(&[frame_len, DESC_CS_INTERFACE, VS_FRAME_UNCOMPRESSED, 1, 0]);
        d.extend_from_slice(&w.to_le_bytes());
        d.extend_from_slice(&h.to_le_bytes());
        d.extend_from_slice(&[0u8; 12]); // min/max bitrate + max_frame_buf
        d.extend_from_slice(&def_iv.to_le_bytes());
        d.push(iv_type);
        d.extend_from_slice(extra_iv);
        d.extend_from_slice(&[7, DESC_ENDPOINT, 0x81, 0x02, 0x00, 0x04, 0]);
        d
    };

    // Zero width
    assert_eq!(
        parse_descriptors(&make_single_frame_desc(0, 480, 16, 333_333, 1, &333_333u32.to_le_bytes())),
        Err(DescriptorError::MalformedFrame)
    );
    // Zero default interval
    assert_eq!(
        parse_descriptors(&make_single_frame_desc(640, 480, 16, 0, 1, &333_333u32.to_le_bytes())),
        Err(DescriptorError::MalformedFrame)
    );
    // Zero discrete interval
    assert_eq!(
        parse_descriptors(&make_single_frame_desc(640, 480, 16, 333_333, 1, &0u32.to_le_bytes())),
        Err(DescriptorError::MalformedFrame)
    );
    // Continuous interval with step == 0 (infinite loop trap!)
    let mut bad_cont = Vec::new();
    bad_cont.extend_from_slice(&100_000u32.to_le_bytes());
    bad_cont.extend_from_slice(&500_000u32.to_le_bytes());
    bad_cont.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        parse_descriptors(&make_single_frame_desc(640, 480, 16, 333_333, 0, &bad_cont)),
        Err(DescriptorError::MalformedFrame)
    );
    // Uncompressed width * height * bpp u32 overflow (65535 * 65535 * 16 / 8 > u32::MAX)
    assert_eq!(
        parse_descriptors(&make_single_frame_desc(65535, 65535, 16, 333_333, 1, &333_333u32.to_le_bytes())),
        Err(DescriptorError::MalformedFrame)
    );
    // Zero bpp on uncompressed format
    assert_eq!(
        parse_descriptors(&make_single_frame_desc(640, 480, 0, 333_333, 1, &333_333u32.to_le_bytes())),
        Err(DescriptorError::InvalidHeader)
    );

    // 4. Truncated VC_HEADER bInCollection / VC_EXTENSION_UNIT / VC_SELECTOR_UNIT / ITT_CAMERA / VS_STILL_IMAGE_FRAME
    let mut bad_xu = Vec::new();
    bad_xu.extend_from_slice(&[9, DESC_INTERFACE, 0, 0, 0, CC_VIDEO, SC_VIDEOCONTROL, 0, 0]);
    bad_xu.extend_from_slice(&[13, DESC_CS_INTERFACE, VC_HEADER, 0x10, 0x01, 13, 0, 0, 0, 0, 0, 1, 1]);
    // Extension unit claiming 5 input pins inside a 24-byte descriptor
    let mut xu = [0u8; 24];
    xu[0] = 24;
    xu[1] = DESC_CS_INTERFACE;
    xu[2] = VC_EXTENSION_UNIT;
    xu[21] = 5;
    bad_xu.extend_from_slice(&xu);
    assert_eq!(parse_descriptors(&bad_xu), Err(DescriptorError::Truncated));

    let mut bad_sel = Vec::new();
    bad_sel.extend_from_slice(&[9, DESC_INTERFACE, 0, 0, 0, CC_VIDEO, SC_VIDEOCONTROL, 0, 0]);
    bad_sel.extend_from_slice(&[13, DESC_CS_INTERFACE, VC_HEADER, 0x10, 0x01, 13, 0, 0, 0, 0, 0, 1, 1]);
    bad_sel.extend_from_slice(&[6, DESC_CS_INTERFACE, VC_SELECTOR_UNIT, 4, 2, 0]);
    assert_eq!(parse_descriptors(&bad_sel), Err(DescriptorError::Truncated));

    let mut bad_cam = Vec::new();
    bad_cam.extend_from_slice(&[9, DESC_INTERFACE, 0, 0, 0, CC_VIDEO, SC_VIDEOCONTROL, 0, 0]);
    bad_cam.extend_from_slice(&[13, DESC_CS_INTERFACE, VC_HEADER, 0x10, 0x01, 13, 0, 0, 0, 0, 0, 1, 1]);
    bad_cam.extend_from_slice(&[
        10,
        DESC_CS_INTERFACE,
        VC_INPUT_TERMINAL,
        1,
        (ITT_CAMERA & 0xFF) as u8,
        (ITT_CAMERA >> 8) as u8,
        0,
        0,
        0,
        0,
    ]);
    assert_eq!(parse_descriptors(&bad_cam), Err(DescriptorError::Truncated));

    // Mismatched MJPEG format with uncompressed frame rejected
    let mut mismatch = Vec::new();
    mismatch.extend_from_slice(&[9, DESC_INTERFACE, 0, 0, 0, CC_VIDEO, SC_VIDEOCONTROL, 0, 0]);
    mismatch.extend_from_slice(&[13, DESC_CS_INTERFACE, VC_HEADER, 0x10, 0x01, 13, 0, 0, 0, 0, 0, 1, 1]);
    mismatch.extend_from_slice(&[9, DESC_INTERFACE, 1, 0, 1, CC_VIDEO, SC_VIDEOSTREAMING, 0, 0]);
    mismatch.extend_from_slice(&[11, DESC_CS_INTERFACE, VS_FORMAT_MJPEG, 1, 1, 1, 1, 4, 3, 0, 0]);
    let mut fr = [0u8; 30];
    fr[0] = 30;
    fr[1] = DESC_CS_INTERFACE;
    fr[2] = VS_FRAME_UNCOMPRESSED;
    fr[5..7].copy_from_slice(&640u16.to_le_bytes());
    fr[7..9].copy_from_slice(&480u16.to_le_bytes());
    fr[21..25].copy_from_slice(&333_333u32.to_le_bytes());
    fr[25] = 1;
    fr[26..30].copy_from_slice(&333_333u32.to_le_bytes());
    mismatch.extend_from_slice(&fr);
    assert_eq!(parse_descriptors(&mismatch), Err(DescriptorError::MalformedFrame));

    // Valid MJPEG + still image descriptor with zero still dimension rejected
    let mut bad_still = Vec::new();
    bad_still.extend_from_slice(&[9, DESC_INTERFACE, 0, 0, 0, CC_VIDEO, SC_VIDEOCONTROL, 0, 0]);
    bad_still.extend_from_slice(&[13, DESC_CS_INTERFACE, VC_HEADER, 0x10, 0x01, 13, 0, 0, 0, 0, 0, 1, 1]);
    bad_still.extend_from_slice(&[9, DESC_INTERFACE, 1, 0, 1, CC_VIDEO, SC_VIDEOSTREAMING, 0, 0]);
    bad_still.extend_from_slice(&[11, DESC_CS_INTERFACE, VS_FORMAT_MJPEG, 1, 1, 1, 1, 4, 3, 0, 0]);
    fr[2] = VS_FRAME_MJPEG;
    bad_still.extend_from_slice(&fr);
    bad_still.extend_from_slice(&[10, DESC_CS_INTERFACE, VS_STILL_IMAGE_FRAME, 0, 1, 0, 0, 100, 0, 0]);
    assert_eq!(parse_descriptors(&bad_still), Err(DescriptorError::MalformedFrame));

    // Valid processing unit with 0 control bytes (9 bytes total) + output terminal accepted
    let mut pu_min = Vec::new();
    pu_min.extend_from_slice(&[9, DESC_INTERFACE, 0, 0, 0, CC_VIDEO, SC_VIDEOCONTROL, 0, 0]);
    pu_min.extend_from_slice(&[13, DESC_CS_INTERFACE, VC_HEADER, 0x10, 0x01, 13, 0, 0, 0, 0, 0, 1, 1]);
    pu_min.extend_from_slice(&[9, DESC_CS_INTERFACE, VC_PROCESSING_UNIT, 2, 1, 0, 0, 0, 0]);
    pu_min.extend_from_slice(&[9, DESC_CS_INTERFACE, VC_OUTPUT_TERMINAL, 3, 1, 1, 0, 2, 0]);
    pu_min.extend_from_slice(&[9, DESC_INTERFACE, 1, 0, 1, CC_VIDEO, SC_VIDEOSTREAMING, 0, 0]);
    pu_min.extend_from_slice(&[11, DESC_CS_INTERFACE, VS_FORMAT_MJPEG, 1, 1, 1, 1, 4, 3, 0, 0]);
    pu_min.extend_from_slice(&fr);
    pu_min.extend_from_slice(&[7, DESC_ENDPOINT, 0x81, 0x02, 0x00, 0x04, 0]);
    assert!(parse_descriptors(&pu_min).is_ok());
}

#[test]
fn test_control_and_wire_and_virtual_cam_hardening() {
    // Huge FPS never produces zero 100ns interval.
    assert_eq!(VideoProbeCommitControl::fps_to_interval_100ns(u32::MAX), 1);

    // Truncated UVC 1.1 buffer (27..33 bytes) rejected.
    assert_eq!(
        VideoProbeCommitControl::decode(&[0u8; 30]),
        Err(ControlError::BufferTooShort)
    );

    // UVC 1.1 fields preserved even when dw_clock_frequency is None.
    let mut ctrl = VideoProbeCommitControl::default();
    ctrl.bm_framing_info = Some(0x03);
    ctrl.b_prefered_version = Some(1);
    let mut buf34 = [0u8; 34];
    assert_eq!(ctrl.encode_to(&mut buf34), Ok(34));
    let decoded = VideoProbeCommitControl::decode(&buf34).unwrap();
    assert_eq!(decoded.bm_framing_info, Some(0x03));
    assert_eq!(decoded.b_prefered_version, Some(1));

    // Truncated 30-byte encode buffer rejected when UVC 1.1 fields are present.
    let mut buf30 = [0u8; 30];
    assert_eq!(ctrl.encode_to(&mut buf30), Err(ControlError::BufferTooShort));

    // validate_negotiated catches zero interval or zero transfer size.
    assert!(ctrl.validate_negotiated().is_ok());
    ctrl.dw_frame_interval = 0;
    assert_eq!(ctrl.validate_negotiated(), Err(ControlError::InvalidInterval));
    ctrl.dw_frame_interval = 333_333;
    ctrl.dw_max_payload_transfer_size = 0;
    assert_eq!(ctrl.validate_negotiated(), Err(ControlError::InvalidPayloadSize));

    // WireMessage rejects oversized payloads in try_encode and keeps length consistent in encode.
    let huge = WireMessage::UvcPacket(vec![0xAB; 70_000]);
    assert_eq!(huge.try_encode(), Err(WireError::PayloadLengthExceeded));
    let clamped = huge.encode();
    assert_eq!(clamped.len(), 8 + u16::MAX as usize);
    let (redecoded, consumed) = WireMessage::decode_one(&clamped).unwrap().unwrap();
    assert_eq!(consumed, clamped.len());
    assert!(matches!(redecoded, WireMessage::UvcPacket(v) if v.len() == u16::MAX as usize));

    // WireMessage rejects empty CommitAck (must not fabricate CommitAck(0) success!) and trailing bytes on StartStream.
    let mut empty_ack = Vec::new();
    empty_ack.extend_from_slice(&WIRE_MAGIC);
    empty_ack.extend_from_slice(&[MSG_COMMIT_ACK, 0, 0, 0]);
    assert_eq!(WireMessage::decode_one(&empty_ack), Err(WireError::BufferTooShort));

    let mut bad_start = Vec::new();
    bad_start.extend_from_slice(&WIRE_MAGIC);
    bad_start.extend_from_slice(&[MSG_START_STREAM, 0, 0, 1, 0xFF]);
    assert_eq!(WireMessage::decode_one(&bad_start), Err(WireError::PayloadLengthExceeded));

    // SyntheticUvcDevice 4K@60fps must not overflow u32 bitrates or high frame_num.
    let dev_4k60 = SyntheticUvcDevice::new(3840, 2160, 60);
    let desc_4k60 = dev_4k60.binary_descriptors();
    assert!(parse_descriptors(&desc_4k60).is_ok());
    let dev_tiny = SyntheticUvcDevice::new(4, 2, 30);
    let raw = dev_tiny.generate_raw_yuy2_frame(u64::MAX);
    assert_eq!(raw.len(), 16);

    // VirtualCamHeader rejects non-boolean active_tally byte (0x02).
    let hdr = VirtualCamHeader {
        epoch: 1,
        sequence: 1,
        width: 4,
        height: 4,
        fps: 30,
        format: VirtualCamFormat::Yuy2,
        active_tally: true,
    };
    let mut hdr_bytes = hdr.to_bytes();
    hdr_bytes[31] = 2;
    assert_eq!(
        VirtualCamHeader::from_bytes(&hdr_bytes),
        Err(VirtualCamError::InvalidHeader)
    );
}

#[test]
fn test_photobooth_pixel_and_isp_overflow_and_bounds_safety() {
    // 1. Filter::Noir and Filter::Bulge must not overflow i32 on wide 100_000x1 strips!
    let wide = vec![0x0080_8080u32; 100_000];
    let mut wide_out = vec![0u32; 100_000];
    apply_filter(Filter::Noir, &wide, &mut wide_out, 100_000, 1);
    apply_filter(Filter::Bulge, &wide, &mut wide_out, 100_000, 1);

    // 2. render_effects_grid, draw_text_8x8, compose_burst_contact_sheet must never panic on short/huge inputs.
    let small_src = [0u32; 4];
    let mut small_dst = [0u32; 4];
    render_effects_grid(&[], 320, 240, &mut small_dst, 640, 480);
    render_effects_grid(&small_src, 2, 2, &mut small_dst, 60, 60);
    draw_text_8x8(&mut small_dst, 640, 480, usize::MAX - 2, usize::MAX - 2, b"HI", 1, None);
    let (cw, ch, sheet) = compose_burst_contact_sheet([&small_src; 4], 160, 120);
    assert_eq!((cw, ch, sheet.len()), (0, 0, 0));
    let (cw2, ch2, sheet2) = compose_burst_contact_sheet([&small_src; 4], 1, 1);
    assert_eq!((cw2, ch2, sheet2.len()), (0, 0, 0));
    let (cw3, ch3, sheet3) = compose_burst_contact_sheet([&small_src; 4], usize::MAX, 2);
    assert_eq!((cw3, ch3, sheet3.len()), (0, 0, 0));

    // 3. scale_argb_fit rejects overflow dimensions cleanly.
    assert_eq!(
        scale_argb_fit(&small_src, usize::MAX, 2, &mut small_dst, 2, 2),
        (0, 0, 0, 0)
    );

    // 4. mjpeg_to_argb rejects non-JPEG (PNG magic) instead of routing into PNG decoder.
    let fake_png = [137u8, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 0];
    assert_eq!(
        mjpeg_to_argb(&fake_png, &mut small_dst),
        Err(PixelError::MjpegDecodeFailed)
    );

    // 5. Isp3aController normalizes inverted min > max config bounds instead of panicking in clamp().
    let mut bad_cfg = Isp3aConfig::default();
    bad_cfg.min_exposure_us = 50_000;
    bad_cfg.max_exposure_us = 100;
    bad_cfg.min_gain_q8 = 2048;
    bad_cfg.max_gain_q8 = 256;
    bad_cfg.awb_min_gain_q8 = 512;
    bad_cfg.awb_max_gain_q8 = 128;
    bad_cfg.ae_enter_hysteresis = 20;
    bad_cfg.ae_exit_hysteresis = 4;
    let mut isp = Isp3aController::new(bad_cfg);
    let mut rgba = vec![100u8; 4 * 4 * 4];
    assert!(isp.process_rgba8(&mut rgba, 4, 4).is_ok());
}

#[test]
fn test_deterministic_hostile_descriptor_and_payload_fuzz_sweep() {
    // Xorshift64* deterministic PRNG: 0 panics across thousands of hostile inputs.
    let mut state: u64 = 0x5E50_500C_CAFE_BABEu64;
    let mut next_u64 = || -> u64 {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_F491_4F6C_DD1Du64)
    };

    let mut legacy_asm = UvcStreamAssembler::new(4096);
    let mut v15_asm = UvcFrameAssembler::new(UvcPixelFormat::Mjpeg, 4096);
    let mut argb_out = vec![0u32; 64 * 64];

    for iter in 0..2000usize {
        let len = (next_u64() as usize) % 256;
        let mut buf = vec![0u8; len];
        for b in &mut buf {
            *b = (next_u64() & 0xFF) as u8;
        }

        // Occasionally inject real markers/headers to reach deeper parser paths.
        if iter % 4 == 0 && len >= 4 {
            buf[0] = 0xFF;
            buf[1] = 0xD8;
        }
        if iter % 5 == 0 && len >= 12 {
            buf[0] = (2 + (next_u64() % 11)) as u8;
        }

        let _ = parse_descriptors(&buf);
        let _ = VideoProbeCommitControl::decode(&buf);
        let _ = UsbSetupPacket::decode(&buf);
        let _ = UvcPayloadHeader::parse(&buf);
        let _ = UvcPacketHeader::parse(&buf);
        let _ = WireMessage::decode_one(&buf);
        let _ = VirtualCamHeader::from_bytes(&buf);

        if let Ok(Some(frame)) = legacy_asm.push_packet(&buf) {
            let _ = decode_frame(FormatKind::Mjpeg, &frame.data, 16, 16, &mut argb_out);
            let _ = decode_frame(FormatKind::Yuy2, &frame.data, 16, 16, &mut argb_out);
            let _ = decode_frame(FormatKind::Nv12, &frame.data, 16, 16, &mut argb_out);
        }
        let _ = v15_asm.push_packet(&buf);
        let _ = mjpeg_to_argb(&buf, &mut argb_out);
    }

    // Drain any queued frames cleanly.
    while legacy_asm.pop_frame().is_some() {}
    while v15_asm.pop_frame().is_some() {}
}
