// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Sensor usages (page 0x20), as Linux include/linux/hid-sensor-ids.h names them.

pub const COLLECTION: u32 = 0x200001;

// Sensor types.
pub const ACCEL_3D: u32 = 0x200073;
pub const GYRO_3D: u32 = 0x200076;
pub const COMPASS_3D: u32 = 0x200083;
pub const INCLINOMETER_3D: u32 = 0x200086;
pub const DEVICE_ORIENTATION: u32 = 0x20008A;
pub const GRAVITY_VECTOR: u32 = 0x20007B;
pub const ALS: u32 = 0x200041;
pub const PROX: u32 = 0x200011;
pub const HUMAN_PRESENCE: u32 = 0x2004b1;
pub const HUMAN_PROXIMITY: u32 = 0x2004b2;
pub const HUMAN_ATTENTION: u32 = 0x2004bd;
pub const HINGE: u32 = 0x20020B;
pub const TEMPERATURE: u32 = 0x200033;
pub const PRESSURE: u32 = 0x200031;
pub const HUMIDITY: u32 = 0x200032;
pub const TIMESTAMP: u32 = 0x200529;

// Data fields.
pub const DATA_ACCELERATION: u32 = 0x200452;
pub const ACCEL_X: u32 = 0x200453;
pub const ACCEL_Y: u32 = 0x200454;
pub const ACCEL_Z: u32 = 0x200455;
pub const DATA_ANGL_VELOCITY: u32 = 0x200456;
pub const ANGL_VELOCITY_X: u32 = 0x200457;
pub const ANGL_VELOCITY_Y: u32 = 0x200458;
pub const ANGL_VELOCITY_Z: u32 = 0x200459;
pub const DATA_LIGHT: u32 = 0x2004d0;
pub const LIGHT_ILLUM: u32 = 0x2004d1;
pub const LIGHT_COLOR_TEMPERATURE: u32 = 0x2004d2;
pub const LIGHT_CHROMATICITY_X: u32 = 0x2004d4;
pub const LIGHT_CHROMATICITY_Y: u32 = 0x2004d5;

// Properties.
pub const PROP_REPORT_INTERVAL: u32 = 0x20030E;
pub const PROP_SENSITIVITY_ABS: u32 = 0x20030F;
pub const PROP_SENSITIVITY_REL_PCT: u32 = 0x200311;
pub const PROP_REPORT_STATE: u32 = 0x200316;
/// Linux spells it PROY_POWER_STATE.
pub const PROP_POWER_STATE: u32 = 0x200319;
pub const PROP_REPORT_LATENCY: u32 = 0x20031B;
/// Per-field modifier: "change sensitivity absolute" | data field usage.
pub const MOD_CHANGE_SENSITIVITY_ABS: u32 = 0x1000;

// Named-array selectors.
pub const POWER_STATE_D0_FULL_POWER: u32 = 0x200851;
pub const POWER_STATE_D4_POWER_OFF: u32 = 0x200855;
pub const REPORTING_STATE_NO_EVENTS: u32 = 0x200840;
pub const REPORTING_STATE_ALL_EVENTS: u32 = 0x200841;

// Units (HID unit codes as the sensor tables use them).
pub const UNITS_NOT_SPECIFIED: u32 = 0x00;
pub const UNITS_LUX: u32 = 0x01;
pub const UNITS_METERS_PER_SEC_SQRD: u32 = 0x11E0;
pub const UNITS_G: u32 = 0x1A;
pub const UNITS_RADIANS: u32 = 0x12;
pub const UNITS_RADIANS_PER_SECOND: u32 = 0x12F0;
pub const UNITS_DEGREES: u32 = 0x14;
pub const UNITS_DEGREES_PER_SECOND: u32 = 0x15;
pub const UNITS_MILLISECOND: u32 = 0x19;
pub const UNITS_GAUSS: u32 = 0x01E1F000;
pub const UNITS_PASCAL: u32 = 0xF1E1;

