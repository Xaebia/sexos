// SPDX-License-Identifier: GPL-3.0-only
//! Biometric USB Fingerprint Sensor Drivers, Enrollment & 1:N Match Engine.
//!
//! Pure-Rust `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`.
//! Supports Goodix (`27c6:53xx`/`55xx`), Synaptics (`06cb:00bd`/`00df`), and
//! Elan (`04f3:0c4b`/`0c58`) USB bulk/interrupt fingerprint sensors.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod enroll;
pub mod protocol;
pub mod template;

pub use enroll::{
    verify_image_1_to_n, verify_template_1_to_n, EnrollProgress, EnrolledPrint, EnrollmentSession,
    MatchResult, DEFAULT_MATCH_THRESHOLD, ENROLL_CONSISTENCY_THRESHOLD,
};
pub use protocol::{
    decode_goodix_frame, decode_synaptics_reply, encode_elan_cmd, encode_goodix_frame,
    encode_synaptics_cmd, identify, DriverState, FingerEvent, FingerprintDriver,
    FingerprintError, ImageQuality, MatchMode, RawImage, SensorCaps, SensorFamily, SensorModel,
    UsbTransfer,
};
pub use template::{extract_template, match_templates, FingerprintTemplate, Minutia, MinutiaKind};

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    fn synthetic_finger(w: u16, h: u16, seed: u8, dx: i32, dy: i32) -> RawImage {
        let mut pixels = vec![128u8; w as usize * h as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let rx = x as i32 + dx;
                let ry = y as i32 + dy;
                // Concentric whorl/arch ridge pattern parameterized by `seed`
                let cx = (w as i32) / 2 + ((seed & 3) as i32 - 1) * 4;
                let cy = (h as i32) / 2;
                let d2 = (rx - cx) * (rx - cx) + (ry - cy) * (ry - cy);
                let wave = if seed % 2 == 0 {
                    ((d2 / 14) + rx / 3) % 6
                } else {
                    ((rx * 2 + ry * 3) / 5 + (d2 / 31)) % 6
                };
                let val = match wave {
                    0 | 1 => 30u8,
                    2 | 3 => 135u8,
                    _ => 230u8,
                };
                pixels[y * w as usize + x] = val;
            }
        }
        RawImage { width: w, height: h, pixels }
    }

    #[test]
    fn identifies_goodix_synaptics_and_elan_models() {
        let g1 = identify(0x27c6, 0x538d).expect("goodix 538d");
        assert_eq!(g1.family, SensorFamily::Goodix);
        let g2 = identify(0x27c6, 0x55b4).expect("goodix 55b4");
        assert_eq!(g2.family, SensorFamily::Goodix);
        let s1 = identify(0x06cb, 0x00bd).expect("synaptics 00bd");
        assert_eq!(s1.family, SensorFamily::Synaptics);
        let s2 = identify(0x06cb, 0x00df).expect("synaptics 00df");
        assert_eq!(s2.family, SensorFamily::Synaptics);
        let e1 = identify(0x04f3, 0x0c4b).expect("elan 0c4b");
        assert_eq!(e1.family, SensorFamily::Elan);
        let e2 = identify(0x04f3, 0x0c58).expect("elan 0c58");
        assert_eq!(e2.family, SensorFamily::Elan);
        assert!(identify(0x1234, 0x5678).is_none());
        assert_eq!(FingerprintDriver::new(g1).caps().preferred_mode, MatchMode::HostTemplate);
        assert_eq!(FingerprintDriver::new(g2).caps().preferred_mode, MatchMode::MatchOnChip);
        assert_eq!(FingerprintDriver::new(s1).caps().preferred_mode, MatchMode::MatchOnChip);
        assert_eq!(FingerprintDriver::new(e1).caps().preferred_mode, MatchMode::MatchOnChip);
        let e_raw = identify(0x04f3, 0x0c00).unwrap();
        assert_eq!(FingerprintDriver::new(e_raw).caps().preferred_mode, MatchMode::HostTemplate);
    }

    #[test]
    fn moc_commands_and_template_sealed_payload_roundtrip() {
        let model = identify(0x06cb, 0x00bd).unwrap();
        let mut drv = FingerprintDriver::new(model);
        let _ = drv.start_init();
        let _ = drv.on_init_response(&[0x00, 0x00, 1, 2]).unwrap().unwrap();
        assert!(drv.on_init_response(&[0x00, 0x00]).unwrap().is_none());
        assert!(drv.prefers_match_on_chip());
        assert_eq!(drv.begin_moc_enroll(2).unwrap().len(), 2);
        assert_eq!(drv.begin_moc_verify().unwrap().len(), 2);
        assert_eq!(drv.on_moc_verify_reply(&[0x00, 0x00, 2]).unwrap(), Some(2));
        assert_eq!(drv.on_moc_verify_reply(&[0x01, 0x00]).unwrap(), None);

        let img = synthetic_finger(96, 96, 4, 0, 0);
        let tpl = extract_template(&img).unwrap();
        let blob = tpl.to_sealed_payload();
        assert!(blob.starts_with(b"SXFP1"));
        assert_eq!(FingerprintTemplate::from_sealed_payload(&blob).unwrap(), tpl);
        assert_eq!(
            FingerprintTemplate::from_sealed_payload(b"PLAIN"),
            Err(FingerprintError::MalformedPacket)
        );
    }

    #[test]
    fn goodix_init_wait_and_capture_lifecycle() {
        let model = identify(0x27c6, 0x538d).unwrap();
        let mut drv = FingerprintDriver::new(model);
        let xfer0 = drv.start_init();
        assert!(matches!(xfer0, UsbTransfer::BulkOut { .. }));

        let fw_reply = encode_goodix_frame(0xA8, b"GF538D_FW1");
        let xfer1 = drv.on_init_response(&fw_reply).unwrap().expect("step 2");
        assert!(matches!(xfer1, UsbTransfer::BulkOut { .. }));
        assert_eq!(drv.firmware_version(), b"GF538D_FW1");

        let pwr_reply = encode_goodix_frame(0xA0, &[0x00]);
        assert!(drv.on_init_response(&pwr_reply).unwrap().is_none());
        assert_eq!(drv.state(), DriverState::Ready);

        let wait = drv.begin_wait_finger().unwrap();
        assert_eq!(wait.len(), 2);
        assert_eq!(
            drv.on_finger_event(&encode_goodix_frame(0x20, &[0x01])).unwrap(),
            FingerEvent::Present
        );

        let cap = drv.begin_capture().unwrap();
        assert_eq!(cap.len(), 2);
        let total = model.width as usize * model.height as usize;
        let img_pkt = encode_goodix_frame(0x24, &vec![0xAA; total]);
        let img = drv.feed_image_chunk(&img_pkt).unwrap().expect("full image");
        assert_eq!((img.width, img.height, img.pixels.len()), (model.width, model.height, total));
        assert_eq!(drv.state(), DriverState::Ready);
    }

    #[test]
    fn synaptics_and_elan_protocols_drive_to_ready_and_capture() {
        for (vid, pid, fw, wait_pkt) in [
            (0x06cb, 0x00bd, vec![0x00, 0x00, 10, 1], vec![0x04]),
            (0x04f3, 0x0c4b, vec![0x01, 0x09], vec![0x55]),
        ] {
            let model = identify(vid, pid).unwrap();
            let mut drv = FingerprintDriver::new(model);
            let _ = drv.start_init();
            let _ = drv.on_init_response(&fw).unwrap().unwrap();
            let step2_reply: Vec<u8> = if vid == 0x06cb { vec![0x00, 0x00] } else { vec![96, 0, 96, 0] };
            assert!(drv.on_init_response(&step2_reply).unwrap().is_none());
            assert_eq!(drv.state(), DriverState::Ready);

            let _ = drv.begin_wait_finger().unwrap();
            assert_eq!(drv.on_finger_event(&wait_pkt).unwrap(), FingerEvent::Present);

            let _ = drv.begin_capture().unwrap();
            let total = drv.model().width as usize * drv.model().height as usize;
            let mut raw = if vid == 0x06cb { vec![0x00, 0x00] } else { Vec::new() };
            raw.extend(vec![0x77; total]);
            let img = drv.feed_image_chunk(&raw).unwrap().expect("captured");
            assert_eq!(img.pixels.len(), total);
        }
    }

    #[test]
    fn enrollment_and_one_to_n_match_verification() {
        let mut s1 = EnrollmentSession::new(1, "Right Index", 3);
        for shift in [(0, 0), (1, 1), (-1, 1)] {
            let img = synthetic_finger(88, 108, 0, shift.0, shift.1);
            let p = s1.add_sample(&img).unwrap();
            assert!(p.last_quality >= 40);
        }
        assert!(s1.is_complete());
        let right_index = s1.finish().unwrap();

        let mut s2 = EnrollmentSession::new(2, "Left Index", 3);
        for shift in [(0, 0), (1, 0), (0, 1)] {
            s2.add_sample(&synthetic_finger(88, 108, 1, shift.0, shift.1)).unwrap();
        }
        let left_index = s2.finish().unwrap();

        // Wrong finger during an enrollment session is rejected as conflict
        let mut s3 = EnrollmentSession::new(3, "Conflict Test", 2);
        s3.add_sample(&synthetic_finger(88, 108, 0, 0, 0)).unwrap();
        assert_eq!(
            s3.add_sample(&synthetic_finger(88, 108, 1, 0, 0)),
            Err(FingerprintError::EnrollmentConflict)
        );

        // Blank image is rejected as low quality
        let blank = RawImage { width: 88, height: 108, pixels: vec![128; 88 * 108] };
        assert_eq!(extract_template(&blank), Err(FingerprintError::LowQualityImage));

        let db = [right_index, left_index];
        let probe_right = synthetic_finger(88, 108, 0, 2, -1);
        let m1 = verify_image_1_to_n(&probe_right, &db, DEFAULT_MATCH_THRESHOLD)
            .unwrap()
            .expect("should match Right Index");
        assert_eq!(m1.finger_id, 1);
        assert_eq!(m1.label, "Right Index");

        let probe_left = synthetic_finger(88, 108, 1, -2, 2);
        let m2 = verify_image_1_to_n(&probe_left, &db, DEFAULT_MATCH_THRESHOLD)
            .unwrap()
            .expect("should match Left Index");
        assert_eq!(m2.finger_id, 2);
    }
}
