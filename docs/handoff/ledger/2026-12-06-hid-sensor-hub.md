# 2026-12-06 HID sensor hub crate (mega wave lane L17)

What: new crate `crates/sex-hid-sensor` (GPL-2.0-or-later OR MIT, no deps, no_std).
Laptop sensors (ambient light, accelerometer, gyro, compass, inclinometer) behind
a HID sensor hub, as values, without a transport:
- `report::parse`: report descriptor -> fields with sensor (physical/application
  collection), logical collection, unit, unit exponent and named-array selectors.
  Padding items without usages make no field (Linux `hid_add_field`).
- `Hub::attribute`: Linux `sensor_hub_input_get_attribute_info` (match by
  physical/application == sensor and logical == attr or first usage == attr,
  inside the sensor's collection range).
- `Sensor`: power state, reporting state, report interval; on/off write the
  selector index + 1 that Linux writes (`_hid_sensor_power_state`, logical
  minimum forced to 1).
- `scale`: Linux `unit_conversion` table, `hid_sensor_convert_exponent`,
  `adjust_exponent_nano`; readings in micro-units.

Sources: Linux include/linux/hid-sensor-ids.h, drivers/hid/hid-sensor-hub.c,
drivers/iio/common/hid-sensors/hid-sensor-attributes.c, drivers/iio/light/hid-sensor-als.c,
drivers/iio/accel/hid-sensor-accel-3d.c. Our own Rust.

Proof: P0 host tests (`cargo test -p sex-hid-sensor`, 6 tests), run by
scripts/laptop_parts_host_gate.sh in CI.

Gaps (named):
- No transport wired: sexinput I2C-HID hub (e.g. x17 has none known; Intel ISH,
  AMD SFH need their own drivers). Nothing in a service calls this crate yet.
- Lid switch: laptops report it through ACPI (_LID, sexacpi), not the sensor hub;
  hinge/custom (0x2000e1 custom usages, HID_USAGE_SENSOR_HINGE) not carried.
- Attribute lookup walks fields in document order (same as Linux's report list
  for one-report hubs; multi-report hubs with interleaved IDs untested).
- No sensitivity/hysteresis writes, no per-sensor quirks (Linux hid-sensor-hub
  quirk table: report-descriptor fixups for a few Lenovo/ITE hubs) yet.
