// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! ACPI `_CID` & `_DSM` helpers for I2C-HID Precision Touchpads
//! (`PNP0C50` / `ACPI0C50`, UUID `3cdff6f7-4267-4555-ad05-b30a3d8938de`),
//! following Microsoft HID-over-I2C 1.0 §5.1 and Linux `i2c-hid-acpi.c`.

/// HID-over-I2C `_DSM` UUID `3cdff6f7-4267-4555-ad05-b30a3d8938de` in ACPI buffer byte order.
pub const UUID_I2C_HID: [u8; 16] = [
    0xF7, 0xF6, 0xDF, 0x3C, 0x67, 0x42, 0x55, 0x45, 0xAD, 0x05, 0xB3, 0x0A, 0x3D, 0x89, 0x38, 0xDE,
];

/// `_DSM` function 0: query supported functions bitmask.
pub const DSM_FN_SUPPORTED: u64 = 0;
/// `_DSM` function 1: query HID Descriptor Register offset (16-bit LE).
pub const DSM_FN_HID_DESCRIPTOR_ADDR: u64 = 1;

/// Returns true if an ACPI `_HID` or `_CID` matches a HID-over-I2C device (`PNP0C50` / `ACPI0C50`).
pub fn is_i2c_hid_id(id: &str) -> bool {
    id.eq_ignore_ascii_case("PNP0C50") || id.eq_ignore_ascii_case("ACPI0C50")
}

/// Returns true if any ID in `_HID` + `_CID` matches `PNP0C50` or `ACPI0C50`.
pub fn matches_i2c_hid<'a>(ids: impl IntoIterator<Item = &'a str>) -> bool {
    ids.into_iter().any(is_i2c_hid_id)
}

/// Checks `_DSM` function 0's support bitmask (bit 1 must be set if a mask buffer was returned).
pub fn dsm_supports_hid_descriptor(func0_mask: &[u8]) -> bool {
    !func0_mask.is_empty() && (func0_mask[0] & (1 << DSM_FN_HID_DESCRIPTOR_ADDR)) != 0
}

/// Decodes the 16-bit HID descriptor register from a `_DSM` function 1 buffer or integer answer.
pub fn decode_hid_descriptor_register(bytes: &[u8]) -> Option<u16> {
    match bytes.len() {
        0 => None,
        1 => Some(bytes[0] as u16),
        _ => Some(u16::from_le_bytes([bytes[0], bytes[1]])),
    }
}
