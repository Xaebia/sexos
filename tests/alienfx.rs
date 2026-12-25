// SPDX-License-Identifier: GPL-3.0-only
//! Host unit tests for AlienFX HID keyboard & chassis LED controller (`187c:0550`).
#[path = "../servers/sexusb/src/alienfx.rs"]
mod alienfx;

use alienfx::*;

#[test]
fn identifies_alienfx_elc_controllers() {
    assert!(is_alienfx(VENDOR_ALIENWARE, PRODUCT_X17_ELC));
    assert!(is_alienfx(0x187c, 0x0550));
    assert!(is_alienfx(0x187c, 0x0551));
    assert!(!is_alienfx(0x187c, 0x0999));
    assert!(!is_alienfx(0x8086, 0x0550));
}

#[test]
fn static_breathing_dim_and_apply_packets_serialize_cleanly() {
    let mut buf = [0xAAu8; PACKET_LEN + 4];
    assert_eq!(
        serialize_zone_effect(2, Effect::Static { color: Rgb::new(0x10, 0x80, 0xFF) }, &mut buf),
        Ok(PACKET_LEN)
    );
    assert_eq!(&buf[..7], &[REPORT_ID, CMD_SET_ZONE_EFFECT, MODE_STATIC, 2, 0x10, 0x80, 0xFF]);
    assert!(buf[7..PACKET_LEN].iter().all(|&b| b == 0));

    assert_eq!(
        serialize_zone_effect(
            5,
            Effect::Breathing {
                primary: Rgb::new(255, 0, 64),
                secondary: Rgb::new(0, 64, 255),
                tempo_ms: 1500,
            },
            &mut buf,
        ),
        Ok(PACKET_LEN)
    );
    assert_eq!(
        &buf[..12],
        &[REPORT_ID, CMD_SET_ZONE_EFFECT, MODE_BREATHING, 5, 255, 0, 64, 0, 64, 255, 0xDC, 0x05]
    );
    assert!(buf[12..PACKET_LEN].iter().all(|&b| b == 0));

    assert_eq!(serialize_dim(0x0F, 75, &mut buf), Ok(PACKET_LEN));
    assert_eq!(&buf[..4], &[REPORT_ID, CMD_SET_DIM, 0x0F, 75]);
    assert!(buf[4..PACKET_LEN].iter().all(|&b| b == 0));

    assert_eq!(serialize_apply(ZONE_ALL_MASK, &mut buf), Ok(PACKET_LEN));
    assert_eq!(&buf[..3], &[REPORT_ID, CMD_APPLY, ZONE_ALL_MASK]);
}

#[test]
fn rejects_out_of_bounds_zones_brightness_tempo_and_short_buffers() {
    let mut buf = [0u8; PACKET_LEN];
    assert_eq!(serialize_zone_effect(MAX_ZONES, Effect::Off, &mut buf), Err(AlienFxError::ZoneOutOfRange(MAX_ZONES)));
    assert_eq!(serialize_dim(0, 50, &mut buf), Err(AlienFxError::EmptyZoneMask));
    assert_eq!(serialize_dim(ZONE_ALL_MASK, 101, &mut buf), Err(AlienFxError::BrightnessOutOfRange(101)));
    assert_eq!(serialize_apply(0, &mut buf), Err(AlienFxError::EmptyZoneMask));
    assert_eq!(
        serialize_zone_effect(
            0,
            Effect::Breathing { primary: Rgb::new(1, 2, 3), secondary: Rgb::new(4, 5, 6), tempo_ms: 50 },
            &mut buf,
        ),
        Err(AlienFxError::TempoOutOfRange(50))
    );
    assert_eq!(
        serialize_zone_effect(
            0,
            Effect::Breathing { primary: Rgb::new(1, 2, 3), secondary: Rgb::new(4, 5, 6), tempo_ms: MAX_TEMPO_MS + 1 },
            &mut buf,
        ),
        Err(AlienFxError::TempoOutOfRange(MAX_TEMPO_MS + 1))
    );

    let mut short = [0u8; PACKET_LEN - 1];
    assert_eq!(
        serialize_reset(&mut short),
        Err(AlienFxError::BufferTooSmall { need: PACKET_LEN, have: PACKET_LEN - 1 })
    );
}

#[test]
fn controller_sleep_dim_preserves_user_brightness_and_usb_setup_words() {
    let mut ctrl = AlienFxController::new(4, 0);
    let zone_pkt = ctrl.set_zone(1, Effect::Static { color: Rgb::new(0, 200, 255) }).unwrap();
    assert_eq!(zone_pkt.bytes[1], CMD_SET_ZONE_EFFECT);
    assert_eq!(ctrl.active_mask, 1 << 1);
    let apply_pkt = ctrl.apply(ctrl.active_mask).unwrap();
    assert_eq!(apply_pkt.bytes[1], CMD_APPLY);

    let pkt = ctrl.set_brightness(ZONE_ALL_MASK, 60).unwrap();
    assert_eq!((pkt.bm_request_type(), pkt.b_request(), pkt.w_value()), (0x21, 0x09, 0x0203));
    assert_eq!(ctrl.brightness, 60);

    let dim = ctrl.sleep_dim().unwrap().unwrap();
    assert_eq!(dim.bytes[3], 0);
    assert_eq!(ctrl.brightness, 60);
    assert_eq!(ctrl.sleep_dim().unwrap(), None);

    let wake = ctrl.wake_restore().unwrap().unwrap();
    assert_eq!(wake.bytes[3], 60);
    assert_eq!(ctrl.wake_restore().unwrap(), None);

    let reset_pkt = ctrl.reset().unwrap();
    assert_eq!(reset_pkt.bytes[1], CMD_RESET);
    assert_eq!(ctrl.active_mask, 0);
}
