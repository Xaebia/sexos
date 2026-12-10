// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! One sensor of a hub: its common properties and data channels, how to switch
//! it on and off, and how to read it.
//!
//! Linux: hid_sensor_parse_common_attributes (hid-sensor-attributes.c),
//! _hid_sensor_power_state (hid-sensor-trigger.c), hid_sensor_get_usage_index
//! (hid-sensor-hub.c), the channel lists of hid-sensor-als.c, hid-sensor-accel-3d.c,
//! hid-sensor-gyro-3d.c and hid-sensor-prox.c.

use crate::report::{self, Field, Hub, Kind};
use crate::scale;
use crate::usage as u;

pub const MAX_CHANNELS: usize = 4;

/// What Linux reads from each sensor type (in channel order).
pub fn channels(sensor: u32) -> &'static [u32] {
    match sensor {
        // hid-sensor-als: illuminance (twice in Linux: "intensity both" and "illuminance"), colour temperature, chromaticity.
        u::ALS => &[u::LIGHT_ILLUM, u::LIGHT_COLOR_TEMPERATURE, u::LIGHT_CHROMATICITY_X, u::LIGHT_CHROMATICITY_Y],
        u::ACCEL_3D | u::GRAVITY_VECTOR => &[u::ACCEL_X, u::ACCEL_Y, u::ACCEL_Z],
        u::GYRO_3D => &[u::ANGL_VELOCITY_X, u::ANGL_VELOCITY_Y, u::ANGL_VELOCITY_Z],
        // hid-sensor-prox: the presence/proximity value carries the sensor's own usage.
        u::PROX | u::HUMAN_PRESENCE | u::HUMAN_PROXIMITY | u::HUMAN_ATTENTION => &[u::HUMAN_PRESENCE, u::HUMAN_PROXIMITY, u::HUMAN_ATTENTION],
        _ => &[],
    }
}

/// Where Linux looks for a per-channel sensitivity when the sensor has no
/// general one (the `*_sensitivity_addresses` arrays).
fn sensitivity_addresses(sensor: u32) -> &'static [u32] {
    match sensor {
        u::ALS => &[u::DATA_LIGHT, u::LIGHT_ILLUM],
        u::ACCEL_3D | u::GRAVITY_VECTOR => &[u::DATA_ACCELERATION],
        u::GYRO_3D => &[u::DATA_ANGL_VELOCITY],
        _ => &[],
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sensor {
    pub usage: u32,
    pub device: u8,
    pub interval: Option<Field>,
    pub report_state: Option<Field>,
    pub power_state: Option<Field>,
    pub sensitivity: Option<Field>,
    /// (channel usage, its input field); unused slots are None.
    pub channels: [Option<(u32, Field)>; MAX_CHANNELS],
}

/// One decoded input report of a sensor: each channel in micro-units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reading {
    pub values: [Option<i64>; MAX_CHANNELS],
}

impl Sensor {
    /// The sensor of type `usage` on `hub` (the first one), with its fields.
    pub fn find(hub: &Hub, usage: u32) -> Option<Sensor> {
        let device = hub.sensor(usage)?;
        let attr = |kind, a| hub.attribute(kind, device, a).copied();
        let mut sensitivity = attr(Kind::Feature, u::PROP_SENSITIVITY_ABS);
        for &a in sensitivity_addresses(usage) {
            if sensitivity.is_none() { sensitivity = attr(Kind::Feature, u::MOD_CHANGE_SENSITIVITY_ABS | a); }
        }
        let mut chans = [None; MAX_CHANNELS];
        for (k, &c) in channels(usage).iter().enumerate().take(MAX_CHANNELS) {
            chans[k] = attr(Kind::Input, c).map(|f| (c, f));
        }
        Some(Sensor {
            usage, device,
            interval: attr(Kind::Feature, u::PROP_REPORT_INTERVAL),
            report_state: attr(Kind::Feature, u::PROP_REPORT_STATE),
            power_state: attr(Kind::Feature, u::PROP_POWER_STATE),
            sensitivity,
            channels: chans,
        })
    }

    /// The value Linux writes to switch the sensor on (D0, all events) or off
    /// (D4, no events): the selector's position in the field's usage list plus 1
    /// (Linux forces logical_minimum to 1 for both).
    pub fn power_values(&self, on: bool) -> (Option<(Field, i32)>, Option<(Field, i32)>) {
        let (p, r) = if on { (u::POWER_STATE_D0_FULL_POWER, u::REPORTING_STATE_ALL_EVENTS) }
                     else { (u::POWER_STATE_D4_POWER_OFF, u::REPORTING_STATE_NO_EVENTS) };
        let pick = |f: &Option<Field>, sel: u32| f.and_then(|f| f.usages().iter().position(|&x| x == sel).map(|i| (f, i as i32 + 1)));
        (pick(&self.power_state, p), pick(&self.report_state, r))
    }

    /// Switch on or off in a feature report payload the caller read with GET_REPORT
    /// (Linux sets the fields of the report it holds and sends it back). True when a
    /// field of `report_id` changed; `switch_reports` names the reports to do.
    pub fn switch(&self, on: bool, report_id: u8, payload: &mut [u8]) -> bool {
        let (p, r) = self.power_values(on);
        let mut changed = false;
        for (f, v) in [p, r].into_iter().flatten() {
            if f.report_id == report_id { changed |= report::set(&f, payload, 0, v); }
        }
        changed
    }

    /// Feature reports that `switch` touches.
    pub fn switch_reports(&self) -> [Option<u8>; 2] {
        let a = self.power_state.map(|f| f.report_id);
        let b = self.report_state.map(|f| f.report_id).filter(|&r| Some(r) != a);
        [a, b]
    }

    /// Set the report interval in milliseconds (Linux's default unit when the
    /// field names none). False when the field is missing or in another unit.
    pub fn set_interval_ms(&self, ms: u32, report_id: u8, payload: &mut [u8]) -> bool {
        let Some(f) = self.interval else { return false };
        if f.report_id != report_id || !(f.unit == 0 || f.unit == u::UNITS_MILLISECOND) { return false; }
        report::set(&f, payload, 0, ms as i32)
    }

    /// Decode an input report payload (report id byte removed) of `report_id`.
    pub fn read(&self, report_id: u8, payload: &[u8]) -> Option<Reading> {
        let mut r = Reading::default();
        let mut any = false;
        for (k, c) in self.channels.iter().enumerate() {
            let Some((_, f)) = c else { continue };
            if f.report_id != report_id { continue; }
            if let Some(raw) = report::get(f, payload, 0) {
                r.values[k] = Some(scale::micro(self.usage, f, raw));
                any = true;
            }
        }
        any.then_some(r)
    }
}
