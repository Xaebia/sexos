// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! A two-sensor hub (ambient light + accelerometer) the way laptop hubs describe
//! themselves: one Sensor Collection, one physical collection and report id per
//! sensor, named-array power and reporting states, interval and sensitivity.
use sex_hid_sensor::report::{self, Kind};
use sex_hid_sensor::{parse, usage as u, Sensor};

fn common_features() -> Vec<u8> {
    vec![
        // Reporting state (named array: No events .. Wake on all events).
        0x0A, 0x16, 0x03, 0x15, 0x00, 0x25, 0x05, 0x75, 0x08, 0x95, 0x01, 0xA1, 0x02,
        0x0A, 0x40, 0x08, 0x0A, 0x41, 0x08, 0x0A, 0x42, 0x08, 0x0A, 0x43, 0x08, 0x0A, 0x44, 0x08, 0x0A, 0x45, 0x08,
        0xB1, 0x00, 0xC0,
        // Power state (named array: Undefined, D0 .. D4).
        0x0A, 0x19, 0x03, 0x15, 0x00, 0x25, 0x05, 0x75, 0x08, 0x95, 0x01, 0xA1, 0x02,
        0x0A, 0x50, 0x08, 0x0A, 0x51, 0x08, 0x0A, 0x52, 0x08, 0x0A, 0x53, 0x08, 0x0A, 0x54, 0x08, 0x0A, 0x55, 0x08,
        0xB1, 0x00, 0xC0,
        // Report interval, 32 bits, ms (unit not given).
        0x0A, 0x0E, 0x03, 0x15, 0x00, 0x27, 0xFF, 0xFF, 0xFF, 0x7F, 0x75, 0x20, 0x95, 0x01, 0x55, 0x00, 0xB1, 0x02,
    ]
}

fn hub_descriptor() -> Vec<u8> {
    let mut d = vec![0x05, 0x20, 0x09, 0x01, 0xA1, 0x01];
    // Ambient light, report 1.
    d.extend_from_slice(&[0x09, 0x41, 0xA1, 0x00, 0x85, 0x01]);
    d.extend(common_features());
    d.extend_from_slice(&[
        // Change sensitivity (absolute) of illuminance, 16 bits.
        0x0A, 0xD1, 0x14, 0x15, 0x00, 0x26, 0xFF, 0x7F, 0x75, 0x10, 0x95, 0x01, 0x55, 0x0F, 0xB1, 0x02,
        // Illuminance, 32 bits, exponent -1; colour temperature, 32 bits.
        0x0A, 0xD1, 0x04, 0x15, 0x00, 0x27, 0xFF, 0xFF, 0xFF, 0x7F, 0x75, 0x20, 0x95, 0x01, 0x55, 0x0F, 0x81, 0x02,
        0x0A, 0xD2, 0x04, 0x55, 0x00, 0x81, 0x02,
        0xC0,
    ]);
    // Accelerometer, report 2.
    d.extend_from_slice(&[0x09, 0x73, 0xA1, 0x00, 0x85, 0x02]);
    d.extend(common_features());
    d.extend_from_slice(&[
        // X, Y, Z: one item each (Linux matches a field by its first usage only),
        // 16-bit signed, exponent -2, unit not given (Linux: g).
        0x0A, 0x53, 0x04, 0x16, 0x01, 0x80, 0x26, 0xFF, 0x7F, 0x75, 0x10, 0x95, 0x01, 0x55, 0x0E, 0x81, 0x02,
        0x0A, 0x54, 0x04, 0x81, 0x02,
        0x0A, 0x55, 0x04, 0x81, 0x02,
        0xC0,
    ]);
    d.push(0xC0);
    d
}

#[test]
fn finds_both_sensors_and_their_fields() {
    let hub = parse(&hub_descriptor()).unwrap();
    assert!(!hub.overflow);
    let als = Sensor::find(&hub, u::ALS).unwrap();
    let acc = Sensor::find(&hub, u::ACCEL_3D).unwrap();
    assert_ne!(als.device, acc.device);
    let rs = als.report_state.unwrap();
    let ps = als.power_state.unwrap();
    assert_eq!((rs.report_id, rs.bit, ps.bit), (1, 0, 8));
    assert_eq!(als.interval.unwrap().bit, 16);
    assert_eq!(als.sensitivity.unwrap().bit, 48);
    let (_, illum) = als.channels[0].unwrap();
    assert_eq!((illum.kind, illum.bit, illum.size, illum.unit_exp), (Kind::Input, 0, 32, -1));
    assert_eq!(als.channels[1].unwrap().1.bit, 32);
    assert!(als.channels[2].is_none());
    // The accelerometer's fields are its own, not the light sensor's.
    assert_eq!(acc.power_state.unwrap().report_id, 2);
    let (_, z) = acc.channels[2].unwrap();
    assert_eq!((z.report_id, z.bit, z.size), (2, 32, 16));
}

#[test]
fn switches_on_and_off_with_linux_values() {
    let hub = parse(&hub_descriptor()).unwrap();
    let als = Sensor::find(&hub, u::ALS).unwrap();
    // On: D0 is selector 1 -> 2, all events is selector 1 -> 2 (logical minimum forced to 1).
    let (p, r) = als.power_values(true);
    assert_eq!((p.unwrap().1, r.unwrap().1), (2, 2));
    let (p, r) = als.power_values(false);
    assert_eq!((p.unwrap().1, r.unwrap().1), (6, 1));
    assert_eq!(als.switch_reports(), [Some(1), None]);
    let mut feature = vec![0u8; (hub.feature_bits[1] as usize + 7) / 8];
    assert!(als.switch(true, 1, &mut feature));
    assert!(als.set_interval_ms(100, 1, &mut feature));
    assert_eq!(&feature[..6], &[2, 2, 100, 0, 0, 0]);
}

#[test]
fn reads_lux_and_acceleration_in_si_units() {
    let hub = parse(&hub_descriptor()).unwrap();
    let als = Sensor::find(&hub, u::ALS).unwrap();
    let mut r = vec![0u8; 8];
    r[..4].copy_from_slice(&12345i32.to_le_bytes()); // 1234.5 lux
    r[4..8].copy_from_slice(&4000i32.to_le_bytes()); // 4000 K
    let v = als.read(1, &r).unwrap();
    assert_eq!(v.values[0], Some(1_234_500_000));
    assert_eq!(v.values[1], Some(4_000_000_000));
    assert_eq!(als.read(2, &r), None);

    let acc = Sensor::find(&hub, u::ACCEL_3D).unwrap();
    let mut a = vec![0u8; 6];
    a[0..2].copy_from_slice(&100i16.to_le_bytes()); // 1.00 g
    a[2..4].copy_from_slice(&(-50i16).to_le_bytes()); // -0.50 g
    a[4..6].copy_from_slice(&0i16.to_le_bytes());
    let v = acc.read(2, &a).unwrap();
    assert_eq!(v.values[0], Some(9_806_650));
    assert_eq!(v.values[1], Some(-4_903_325));
    assert_eq!(v.values[2], Some(0));
}

#[test]
fn a_field_is_found_by_its_first_usage_only() {
    // X, Y and Z in one item: Linux's lookup sees only X; so does this one.
    let d = hub_descriptor();
    let at = d.windows(3).position(|w| w == [0x0A, 0x53, 0x04]).unwrap();
    let mut joined = d[..at].to_vec();
    joined.extend_from_slice(&[0x0A, 0x53, 0x04, 0x0A, 0x54, 0x04, 0x0A, 0x55, 0x04,
        0x16, 0x01, 0x80, 0x26, 0xFF, 0x7F, 0x75, 0x10, 0x95, 0x03, 0x55, 0x0E, 0x81, 0x02, 0xC0, 0xC0]);
    let hub = parse(&joined).unwrap();
    let acc = Sensor::find(&hub, u::ACCEL_3D).unwrap();
    assert!(acc.channels[0].is_some() && acc.channels[1].is_none() && acc.channels[2].is_none());
}

#[test]
fn exponent_and_scale_follow_linux() {
    use sex_hid_sensor::scale;
    assert_eq!(scale::exponent(-2), -2);
    assert_eq!(scale::exponent(7), 7);
    assert_eq!(scale::exponent(0x0e), -2);
    let mut f = report::Field::default();
    f.unit = u::UNITS_DEGREES_PER_SECOND;
    assert_eq!(scale::scale_nano(u::GYRO_3D, &f), 17_453_293);
    f.unit_exp = -2;
    assert_eq!(scale::scale_nano(u::GYRO_3D, &f), 174_532);
    f.unit = 0x1234; // a unit Linux has no row for: scale 1
    assert_eq!(scale::scale_nano(u::GYRO_3D, &f), 1_000_000_000);
}

#[test]
fn garbage_does_not_parse_or_panic() {
    assert!(parse(&[0xC0]).is_none());
    assert!(parse(&[0xA1, 0x01]).is_none());
    let mut seed = 0x1234_5678u32;
    for _ in 0..2000 {
        let mut d = hub_descriptor();
        for _ in 0..4 {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            let at = (seed >> 8) as usize % d.len();
            d[at] = (seed >> 24) as u8;
        }
        if let Some(h) = parse(&d) {
            for s in [u::ALS, u::ACCEL_3D] {
                if let Some(x) = Sensor::find(&h, s) {
                    let _ = x.read(1, &[0xff; 16]);
                    let _ = x.switch(true, 1, &mut [0u8; 16]);
                }
            }
        }
    }
}
