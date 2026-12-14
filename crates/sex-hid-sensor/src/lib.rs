// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! HID sensor hubs, without the transport.
//!
//! Laptop sensors (ambient light, accelerometer, gyro, hinge angle, human
//! presence) sit behind a "sensor hub" that speaks HID (usage page 0x20, HID
//! Sensor Usage Tables 1.0): over I2C-HID, USB, Intel ISH or AMD SFH. This crate
//! does what Linux's hid-sensor-hub + hid-sensor-attributes + the IIO drivers do
//! with the HID part, as values:
//! - `report`: parse the report descriptor into fields that know their sensor
//!   (physical / application collection), their logical collection, units and
//!   unit exponent, and the selector usages of named arrays.
//! - `Hub::attribute`: Linux `sensor_hub_input_get_attribute_info`.
//! - `Sensor`: one sensor's power state, reporting state and report interval
//!   fields, and its data fields (Linux `hid_sensor_parse_common_attributes`,
//!   `als_parse_report`, `accel_3d_parse_report`); turning it on and off writes
//!   the values Linux writes (`_hid_sensor_power_state`).
//! - `scale`: raw values to micro-units (lux, m/s², rad/s, rad) with Linux's
//!   unit table (`unit_conversion`) and exponent rule.
//!
//! Values come from Linux (see each item); the code is our own.
#![cfg_attr(not(test), no_std)]

pub mod report;
pub mod scale;
pub mod sensor;
pub mod usage;

pub use report::{parse, Field, Hub, Kind};
pub use sensor::Sensor;
