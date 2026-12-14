// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Raw sensor values to SI units: Linux hid-sensor-attributes.c `unit_conversion`,
//! `hid_sensor_convert_exponent`, `adjust_exponent_nano`, `hid_sensor_format_scale`.

use crate::report::Field;
use crate::usage as u;

/// (sensor, unit, whole, nanos): one unit of the raw value is whole + nanos/1e9
/// of the SI unit Linux reports (m/s², rad/s, gauss, rad, lux, kPa, ns, milli°C...).
const UNIT_CONVERSION: &[(u32, u32, i64, i64)] = &[
    (u::ACCEL_3D, 0, 9, 806650000),
    (u::ACCEL_3D, u::UNITS_METERS_PER_SEC_SQRD, 1, 0),
    (u::ACCEL_3D, u::UNITS_G, 9, 806650000),
    (u::GRAVITY_VECTOR, 0, 9, 806650000),
    (u::GRAVITY_VECTOR, u::UNITS_METERS_PER_SEC_SQRD, 1, 0),
    (u::GRAVITY_VECTOR, u::UNITS_G, 9, 806650000),
    (u::GYRO_3D, 0, 0, 17453293),
    (u::GYRO_3D, u::UNITS_RADIANS_PER_SECOND, 1, 0),
    (u::GYRO_3D, u::UNITS_DEGREES_PER_SECOND, 0, 17453293),
    (u::COMPASS_3D, 0, 0, 1000000),
    (u::COMPASS_3D, u::UNITS_GAUSS, 1, 0),
    (u::INCLINOMETER_3D, 0, 0, 17453293),
    (u::INCLINOMETER_3D, u::UNITS_DEGREES, 0, 17453293),
    (u::INCLINOMETER_3D, u::UNITS_RADIANS, 1, 0),
    (u::ALS, 0, 1, 0),
    (u::ALS, u::UNITS_LUX, 1, 0),
    (u::PRESSURE, 0, 100, 0),
    (u::PRESSURE, u::UNITS_PASCAL, 0, 1000000),
    (u::TIMESTAMP, 0, 1000000000, 0),
    (u::TIMESTAMP, u::UNITS_MILLISECOND, 1000000, 0),
    (u::DEVICE_ORIENTATION, 0, 1, 0),
    (u::TEMPERATURE, 0, 1000, 0),
    (u::TEMPERATURE, u::UNITS_DEGREES, 1000, 0),
    (u::HUMIDITY, 0, 1000, 0),
    (u::HINGE, 0, 0, 17453293),
    (u::HINGE, u::UNITS_DEGREES, 0, 17453293),
    (u::HUMAN_PRESENCE, 0, 1, 0),
    (u::HUMAN_PROXIMITY, 0, 1, 0),
    (u::HUMAN_ATTENTION, 0, 1, 0),
];

/// hid_sensor_convert_exponent on the signed exponent hid-core stores.
pub fn exponent(unit_exp: i8) -> i32 {
    let e = unit_exp as i32;
    if e < 0x08 { e } else if e <= 0x0f { -(0x0f - e + 1) } else { 0 }
}

/// The scale of one raw unit, in nano-units (Linux returns it as whole + nanos;
/// one i64 of nanos holds it without loss for every row above). Linux's
/// adjust_exponent_nano drops digits past 1e-9 and gives 0 for |exp| > 9; the
/// same here.
pub fn scale_nano(sensor: u32, f: &Field) -> i64 {
    let Some(&(_, _, whole, nanos)) = UNIT_CONVERSION.iter().find(|r| r.0 == sensor && r.1 == f.unit) else {
        return 1_000_000_000; // Linux's default 1.0
    };
    let base = whole * 1_000_000_000 + nanos;
    let e = exponent(f.unit_exp);
    if e > 9 { return whole.saturating_mul(10i64.saturating_pow(e as u32)).saturating_mul(1_000_000_000); }
    if e < -9 { return 0; }
    if e >= 0 { base * 10i64.pow(e as u32) } else { base / 10i64.pow((-e) as u32) }
}

/// A raw reading in micro-units (µlux, µm/s², µrad/s, µrad).
pub fn micro(sensor: u32, f: &Field, raw: i32) -> i64 {
    (raw as i128 * scale_nano(sensor, f) as i128 / 1000) as i64
}
