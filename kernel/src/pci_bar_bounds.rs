// SPDX-License-Identifier: GPL-3.0-only
//! Decode a boot-only BAR probe without granting page padding or wrapped ranges.
fn decode(low: u32, high: u32, mask_low: u32, mask_high: u32, min_len: u64, align_floor: u64) -> Option<(u64, u64)> {
    if low & 1 != 0 { return None; }
    let (base, length) = match (low >> 1) & 3 {
        0 => ((low & !15) as u64, (!(mask_low & !15)).checked_add(1)? as u64),
        2 => (
            ((high as u64) << 32) | (low & !15) as u64,
            (!(((mask_high as u64) << 32) | (mask_low & !15) as u64)).checked_add(1)?,
        ),
        _ => return None,
    };
    if base == 0 || base % align_floor != 0 || length < min_len || length > 4096 && align_floor < 4096
        || !length.is_power_of_two() || base % length != 0
        || base.checked_add(length.max(4096))? > (1u64 << 52)
    { return None; }
    Some((base, length))
}

pub fn decode_bar0(low: u32, high: u32, mask_low: u32, mask_high: u32) -> Option<(u64, u64)> {
    decode(low, high, mask_low, mask_high, 4096, 4096)
}

/// A memory BAR smaller than a page (AHCI ABARs are often 2 KiB, old Realtek
/// windows 256 bytes). Naturally aligned and at least 16 bytes; BOOT still has to
/// prove nothing else decodes in the rest of its page before it leases that page.
pub fn decode_subpage(low: u32, high: u32, mask_low: u32, mask_high: u32) -> Option<(u64, u64)> {
    let (base, length) = decode(low, high, mask_low, mask_high, 16, 16)?;
    (length < 4096).then_some((base, length))
}
