// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! HID report descriptors (HID 1.11 section 6.2.2), as far as a touchpad needs: the input
//! fields of the Precision Touchpad application collection, with their usages, sizes and
//! the finger collection each belongs to.

pub const PAGE_DESKTOP: u16 = 0x01;
pub const PAGE_BUTTON: u16 = 0x09;
pub const PAGE_DIGITIZER: u16 = 0x0D;
pub const USAGE_MOUSE: u16 = 0x02;
pub const USAGE_X: u16 = 0x30;
pub const USAGE_Y: u16 = 0x31;
pub const USAGE_WHEEL: u16 = 0x38;
pub const USAGE_TOUCH_PAD: u16 = 0x05;
pub const USAGE_FINGER: u16 = 0x22;
pub const USAGE_TIP_SWITCH: u16 = 0x42;
pub const USAGE_CONFIDENCE: u16 = 0x47;
pub const USAGE_CONTACT_ID: u16 = 0x51;
pub const USAGE_CONTACT_COUNT: u16 = 0x54;
pub const USAGE_SCAN_TIME: u16 = 0x56;
pub const USAGE_INPUT_MODE: u16 = 0x52;

pub const MAX_FIELDS: usize = 160;
pub const MAX_FINGERS: usize = 5;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Field {
    pub report_id: u8,
    /// Bit offset within the report (after the report id byte, when there is one).
    pub bit: u16,
    pub size: u8,
    pub page: u16,
    pub usage: u16,
    pub logical_min: i32,
    pub logical_max: i32,
    pub physical_max: i32,
    /// Which finger collection (0-based) holds it, or None outside one.
    pub finger: Option<u8>,
    /// Constant (padding) fields carry no value.
    pub constant: bool,
}

/// The input fields of one touchpad, and the feature report that switches it into
/// touchpad mode.
#[derive(Clone, Debug)]
pub struct Layout {
    pub fields: [Field; MAX_FIELDS],
    pub count: usize,
    /// The input report the touchpad's contacts arrive in.
    pub touch_report: Option<u8>,
    /// Fallback mouse-collection input report (if firmware exposes one).
    pub mouse_report: Option<u8>,
    /// Feature report id carrying Input Mode (write 3 for touchpad mode).
    pub input_mode_report: Option<u8>,
    /// Total byte length of the Input Mode feature report payload (excluding report id).
    pub input_mode_bytes: u8,
    pub fingers: u8,
    pub uses_report_ids: bool,
}

impl Layout {
    pub fn fields(&self) -> &[Field] { &self.fields[..self.count.min(self.fields.len())] }
    /// The first field of a finger with a usage.
    pub fn finger_field(&self, finger: u8, page: u16, usage: u16) -> Option<&Field> {
        self.fields().iter().find(|f| f.finger == Some(finger) && f.page == page && f.usage == usage && f.report_id == self.touch_report.unwrap_or(0))
    }
    pub fn field(&self, page: u16, usage: u16) -> Option<&Field> {
        self.fields().iter().find(|f| f.page == page && f.usage == usage && f.report_id == self.touch_report.unwrap_or(0))
    }
    pub fn mouse_field(&self, page: u16, usage: u16) -> Option<&Field> {
        let id = self.mouse_report?;
        self.fields().iter().find(|f| f.finger.is_none() && f.page == page && f.usage == usage && f.report_id == id)
    }
}

fn signed(v: u32, bytes: usize) -> i32 {
    match bytes { 1 => v as u8 as i8 as i32, 2 => v as u16 as i16 as i32, _ => v as i32 }
}

const MAX_GLOBAL_STACK: usize = 16;
const MAX_COLLECTION_DEPTH: usize = 32;
const MAX_TOTAL_REPORT_BITS: u64 = 1 << 20;

#[derive(Clone, Copy, Default)]
struct Globals { page: u16, lmin: i32, lmax: i32, pmax: i32, size: u32, count: u32, id: u8 }

pub fn parse(desc: &[u8]) -> Option<Layout> {
    let mut out = Layout {
        fields: [Field::default(); MAX_FIELDS], count: 0, touch_report: None, mouse_report: None,
        input_mode_report: None, input_mode_bytes: 0, fingers: 0, uses_report_ids: false,
    };
    let mut g = Globals::default();
    let mut stack: [Globals; MAX_GLOBAL_STACK] = [Globals::default(); MAX_GLOBAL_STACK];
    let mut sp = 0;
    let mut usages: [(u16, u16); 16] = [(0, 0); 16];
    let mut n_usages = 0;
    let mut usage_range: Option<(u32, u32)> = None;
    // Collection nesting: (is_touchpad_app, is_mouse_app, finger index)
    let mut depth = 0usize;
    let mut touchpad_depth: Option<usize> = None;
    let mut mouse_depth: Option<usize> = None;
    let mut touchpad_done = false;
    let mut mouse_done = false;
    let mut finger_depth: Option<usize> = None;
    let mut finger: Option<u8> = None;
    let mut extra_finger = false;
    let mut bits = [0u32; 256]; // bit offset per input report id
    let mut feat_bits = [0u32; 256]; // bit offset per feature report id
    let mut i = 0;
    while i < desc.len() {
        let prefix = desc[i];
        if prefix == 0xFE { // long item: 0xFE, bDataSize, bLongItemTag, data[bDataSize]
            let len = *desc.get(i + 1)? as usize;
            let _tag = *desc.get(i + 2)?;
            let next = i.checked_add(3)?.checked_add(len)?;
            if next > desc.len() { return None; }
            i = next;
            continue;
        }
        let size = [0usize, 1, 2, 4][(prefix & 3) as usize];
        let data = desc.get(i + 1..i + 1 + size)?;
        let mut v = 0u32;
        for (k, b) in data.iter().enumerate() { v |= (*b as u32) << (8 * k); }
        let (kind, tag) = ((prefix >> 2) & 3, prefix >> 4);
        let usage_of = |v: u32, g: &Globals| -> (u16, u16) { if size == 4 { ((v >> 16) as u16, v as u16) } else { (g.page, v as u16) } };
        match (kind, tag) {
            // Main items
            (0, 0x8) | (0, 0xB) => { // Input / Feature
                let input = tag == 0x8;
                let constant = v & 1 != 0;
                let total_bits = (g.size as u64).checked_mul(g.count as u64)?;
                if input {
                    let base = &mut bits[g.id as usize];
                    let new_base = (*base as u64).checked_add(total_bits)?;
                    if new_base > MAX_TOTAL_REPORT_BITS { return None; }
                    let in_app = (touchpad_depth.is_some() || mouse_depth.is_some()) && !extra_finger;
                    if !constant && in_app && g.size > 0 && g.count > 0 {
                        if g.lmin > g.lmax { return None; }
                        if g.size <= 32 {
                            let emit_count = g.count.min((MAX_FIELDS - out.count) as u32);
                            for k in 0..emit_count {
                                let (page, usage) = if let Some((lo, hi)) = usage_range {
                                    let u = lo.saturating_add(k).min(hi);
                                    (if lo > 0xFFFF { (lo >> 16) as u16 } else { g.page }, u as u16)
                                } else if n_usages > 0 { usages[(k as usize).min(n_usages - 1)] } else { (g.page, 0) };
                                let bit = (*base as u64).checked_add((k as u64) * (g.size as u64))?;
                                let bit_u16 = u16::try_from(bit).ok()?;
                                let _end_u16 = u16::try_from(bit.checked_add(g.size as u64)?).ok()?;
                                out.fields[out.count] = Field {
                                    report_id: g.id, bit: bit_u16, size: g.size as u8, page, usage,
                                    logical_min: g.lmin, logical_max: g.lmax, physical_max: g.pmax, finger, constant: false,
                                };
                                out.count += 1;
                            }
                            if touchpad_depth.is_some() && out.touch_report.is_none() { out.touch_report = Some(g.id); }
                            if mouse_depth.is_some() && out.mouse_report.is_none() { out.mouse_report = Some(g.id); }
                        }
                    }
                    *base = new_base as u32;
                } else {
                    let fb = &mut feat_bits[g.id as usize];
                    let new_fb = (*fb as u64).checked_add(total_bits)?;
                    if new_fb > MAX_TOTAL_REPORT_BITS { return None; }
                    *fb = new_fb as u32;
                    if g.size > 0 && g.count > 0 && usages[..n_usages].iter().any(|&(p, u)| p == PAGE_DIGITIZER && u == USAGE_INPUT_MODE) {
                        out.input_mode_report = Some(g.id);
                    }
                }
                n_usages = 0; usage_range = None;
            }
            (0, 0x9) => { n_usages = 0; usage_range = None; } // Output
            (0, 0xA) => { // Collection
                if depth >= MAX_COLLECTION_DEPTH { return None; }
                depth += 1;
                let (page, usage) = if n_usages > 0 { usages[0] } else { (g.page, 0) };
                if page == PAGE_DIGITIZER && usage == USAGE_TOUCH_PAD && v == 1 && touchpad_depth.is_none() && mouse_depth.is_none() && !touchpad_done {
                    touchpad_depth = Some(depth);
                }
                if page == PAGE_DESKTOP && usage == USAGE_MOUSE && v == 1 && mouse_depth.is_none() && touchpad_depth.is_none() && !mouse_done {
                    mouse_depth = Some(depth);
                }
                if touchpad_depth.is_some() && page == PAGE_DIGITIZER && usage == USAGE_FINGER && finger_depth.is_none() {
                    finger_depth = Some(depth);
                    if (out.fingers as usize) < MAX_FINGERS {
                        finger = Some(out.fingers);
                        out.fingers += 1;
                    } else {
                        extra_finger = true;
                    }
                }
                n_usages = 0; usage_range = None;
            }
            (0, 0xC) => { // End Collection
                if depth == 0 { return None; }
                if finger_depth == Some(depth) { finger_depth = None; finger = None; extra_finger = false; }
                if touchpad_depth == Some(depth) { touchpad_depth = None; touchpad_done = true; }
                if mouse_depth == Some(depth) { mouse_depth = None; mouse_done = true; }
                depth -= 1;
                n_usages = 0; usage_range = None;
            }
            // Global items
            (1, 0x0) => g.page = v as u16,
            (1, 0x1) => g.lmin = signed(v, size),
            (1, 0x2) => g.lmax = if g.lmin < 0 { signed(v, size) } else { v.min(i32::MAX as u32) as i32 },
            (1, 0x4) => g.pmax = v.min(i32::MAX as u32) as i32,
            (1, 0x7) => g.size = v,
            (1, 0x8) => {
                if v == 0 || v > u8::MAX as u32 { return None; }
                g.id = v as u8;
                out.uses_report_ids = true;
            }
            (1, 0x9) => g.count = v,
            (1, 0xA) => { if sp >= stack.len() { return None; } stack[sp] = g; sp += 1; }
            (1, 0xB) => { if sp == 0 { return None; } sp -= 1; g = stack[sp]; }
            // Local items
            (2, 0x0) => { if n_usages < usages.len() { usages[n_usages] = usage_of(v, &g); n_usages += 1; } }
            (2, 0x1) => usage_range = Some((v, usage_range.map_or(v, |r| r.1))),
            (2, 0x2) => usage_range = Some((usage_range.map_or(0, |r| r.0), v)),
            _ => {}
        }
        i += 1 + size;
    }
    if !out.uses_report_ids && out.touch_report.is_some() && out.mouse_report.is_some() {
        return None;
    }
    if let Some(id) = out.input_mode_report {
        out.input_mode_bytes = feat_bits[id as usize].div_ceil(8).clamp(1, 8) as u8;
    }
    (out.touch_report.is_some() || out.mouse_report.is_some() || out.count > 0).then_some(out)
}

/// Reads a field's value from a report (report id byte stripped).
pub fn value(f: &Field, report: &[u8]) -> Option<i32> {
    let (start, size) = (f.bit as usize, f.size as usize);
    if size == 0 || size > 32 { return None; }
    let end_bit = start.checked_add(size)?;
    if end_bit.div_ceil(8) > report.len() { return None; }
    let byte_off = start / 8;
    let bit_off = start % 8;
    let span = (bit_off + size).div_ceil(8);
    let bytes = report.get(byte_off..byte_off + span)?;
    let mut v: u64 = 0;
    for (k, &b) in bytes.iter().enumerate() {
        v |= (b as u64) << (8 * k);
    }
    let mask = if size == 32 { u32::MAX as u64 } else { (1u64 << size) - 1 };
    let raw = ((v >> bit_off) & mask) as u32;
    Some(if f.logical_min < 0 && size < 32 && (raw & (1u32 << (size - 1))) != 0 {
        (raw | !((1u32 << size) - 1)) as i32
    } else {
        raw as i32
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A Precision Touchpad descriptor in the shape Microsoft's sample and most I2C pads use:
    /// report 1 = two fingers (tip, confidence, 3-bit contact id, 12-bit X 0..3000 and Y
    /// 0..2000), scan time, contact count, one button; feature report 3 = Input Mode.
    pub fn ptp_descriptor() -> Vec<u8> {
        let mut d = vec![
            0x05, 0x0D,       // Usage Page (Digitizer)
            0x09, 0x05,       // Usage (Touch Pad)
            0xA1, 0x01,       // Collection (Application)
            0x85, 0x01,       //   Report ID (1)
        ];
        for _ in 0..2 {
            d.extend_from_slice(&[
                0x05, 0x0D, 0x09, 0x22, 0xA1, 0x02,       // Finger, Logical collection
                0x15, 0x00, 0x25, 0x01, 0x75, 0x01, 0x95, 0x01,
                0x09, 0x47, 0x81, 0x02,                   // Confidence
                0x09, 0x42, 0x81, 0x02,                   // Tip switch
                0x95, 0x01, 0x75, 0x03, 0x25, 0x05, 0x09, 0x51, 0x81, 0x02, // Contact id (3 bits)
                0x75, 0x03, 0x95, 0x01, 0x81, 0x03,       // 3 bits padding
                0x05, 0x01, 0x15, 0x00, 0x26, 0xB8, 0x0B, 0x75, 0x0C, 0x95, 0x01, // X 0..3000, 12 bits
                0x46, 0x9C, 0x04, 0x09, 0x30, 0x81, 0x02,  //   physical max 1180 (0.1 mm)
                0x26, 0xD0, 0x07, 0x46, 0x16, 0x03, 0x09, 0x31, 0x81, 0x02, // Y 0..2000, physical 790
                0xC0,                                     // End finger
            ]);
        }
        d.extend_from_slice(&[
            0x05, 0x0D, 0x55, 0x0C, 0x66, 0x01, 0x10, 0x47, 0xFF, 0xFF, 0x00, 0x00, 0x27, 0xFF, 0xFF, 0x00, 0x00,
            0x75, 0x10, 0x95, 0x01, 0x09, 0x56, 0x81, 0x02, // Scan time
            0x09, 0x54, 0x25, 0x7F, 0x95, 0x01, 0x75, 0x08, 0x81, 0x02, // Contact count
            0x05, 0x09, 0x09, 0x01, 0x25, 0x01, 0x75, 0x01, 0x95, 0x01, 0x81, 0x02, // Button 1
            0x95, 0x07, 0x81, 0x03,                         // padding
            0xC0,                                           // End application
            0x05, 0x0D, 0x09, 0x0E, 0xA1, 0x01,             // Device configuration
            0x85, 0x03, 0x09, 0x22, 0xA1, 0x02,
            0x09, 0x52, 0x15, 0x00, 0x25, 0x0A, 0x75, 0x08, 0x95, 0x01, 0xB1, 0x02, // Input Mode feature
            0xC0, 0xC0,
        ]);
        d
    }

    #[test]
    fn finds_fingers_fields_and_input_mode() {
        let l = parse(&ptp_descriptor()).unwrap();
        assert_eq!(l.touch_report, Some(1));
        assert_eq!(l.input_mode_report, Some(3));
        assert_eq!(l.fingers, 2);
        let x1 = l.finger_field(1, PAGE_DESKTOP, USAGE_X).unwrap();
        // Finger 0 is 1+1+3+3+12+12 = 32 bits, so finger 1's X starts at 32 + 8.
        assert_eq!((x1.bit, x1.size, x1.logical_max, x1.physical_max), (40, 12, 3000, 1180));
        let y0 = l.finger_field(0, PAGE_DESKTOP, USAGE_Y).unwrap();
        assert_eq!((y0.bit, y0.logical_max), (20, 2000));
        let cc = l.field(PAGE_DIGITIZER, USAGE_CONTACT_COUNT).unwrap();
        assert_eq!((cc.bit, cc.size, cc.finger), (80, 8, None));
        assert_eq!(l.field(PAGE_BUTTON, 1).unwrap().bit, 88);
    }

    #[test]
    fn values_unpack_across_bytes_and_sign() {
        let f = Field { bit: 4, size: 12, logical_max: 4095, ..Default::default() };
        assert_eq!(value(&f, &[0xA0, 0xBC]), Some(0xBCA));
        let s = Field { bit: 0, size: 8, logical_min: -127, logical_max: 127, ..Default::default() };
        assert_eq!(value(&s, &[0xFE]), Some(-2));
        assert_eq!(value(&f, &[0xA0]), None);
    }

    #[test]
    fn hostile_descriptors_do_not_panic() {
        let d = ptp_descriptor();
        for cut in 0..d.len() { let _ = parse(&d[..cut]); }
        let _ = parse(&[0xFE, 0xFF]);
        let _ = parse(&[0xC0; 64]);
        let _ = parse(&[0xA1u8, 0x01].repeat(32));
        let mut many = vec![0x05, 0x0D, 0x09, 0x05, 0xA1, 0x01, 0x75, 0x20, 0x96, 0xFF, 0x00];
        for _ in 0..40 { many.extend_from_slice(&[0x81, 0x02]); }
        let l = parse(&many).unwrap();
        assert_eq!(l.count, MAX_FIELDS);
    }

    #[test]
    fn usage_range_near_u32_max_does_not_overflow() {
        // Touch Pad collection; 4-byte Usage Minimum 0xFFFF_FFFE, three 8-bit inputs.
        let d = [0x05, 0x0D, 0x09, 0x05, 0xA1, 0x01, 0x1B, 0xFE, 0xFF, 0xFF, 0xFF, 0x2B, 0xFF, 0xFF, 0xFF, 0xFF,
            0x75, 0x08, 0x95, 0x03, 0x81, 0x02, 0xC0];
        let _ = parse(&d);
    }

    #[test]
    fn rejects_feature_bit_overflow_long_item_truncation_and_stack_bombs() {
        // Feature bit accumulation > 65535 used to panic on `feat_bits[id] + 7`.
        let mut feat_overflow = vec![
            0x05, 0x0D, 0x09, 0x0E, 0xA1, 0x01, 0x85, 0x03,
            0x09, 0x52, 0x75, 0x20, 0x96, 0x00, 0x01, // size=32, count=256 (8192 bits)
        ];
        for _ in 0..9 { feat_overflow.extend_from_slice(&[0xB1, 0x02]); }
        feat_overflow.push(0xC0);
        assert!(parse(&feat_overflow).is_none());

        // Truncated long item (missing payload or missing tag) must fail.
        let mut long_trunc = ptp_descriptor();
        long_trunc.extend_from_slice(&[0xFE, 0x04, 0x01, 0xAA]);
        assert!(parse(&long_trunc).is_none());
        let mut long_no_tag = ptp_descriptor();
        long_no_tag.extend_from_slice(&[0xFE, 0x00]);
        assert!(parse(&long_no_tag).is_none());

        // Complete long item is skipped cleanly.
        let mut long_ok = ptp_descriptor();
        long_ok.extend_from_slice(&[0xFE, 0x02, 0x7F, 0x11, 0x22]);
        assert!(parse(&long_ok).is_some());

        // Global stack overflow (> 16 pushes) and underflow (pop on empty) must fail.
        let mut push_bomb = ptp_descriptor();
        push_bomb.extend(core::iter::repeat_n(0xA4u8, 17));
        assert!(parse(&push_bomb).is_none());
        let mut pop_underflow = ptp_descriptor();
        pop_underflow.push(0xB4);
        assert!(parse(&pop_underflow).is_none());

        // Unmatched End Collection and excessive collection nesting must fail.
        assert!(parse(&[0xC0]).is_none());
        assert!(parse(&[0xA1u8, 0x01].repeat(33)).is_none());

        // Huge report count * size must fail in O(1) without hanging or overflowing.
        let huge_count = [
            0x05, 0x0D, 0x09, 0x05, 0xA1, 0x01,
            0x75, 0xFF, 0x97, 0xFF, 0xFF, 0xFF, 0xFF, 0x81, 0x02, 0xC0,
        ];
        assert!(parse(&huge_count).is_none());
    }

    #[test]
    fn preserves_64bit_padding_bounds_extra_fingers_and_rejects_inverted_ranges() {
        // Report Size (64) padding before X must advance by 64 bits (not 32).
        let pad64 = [
            0x05, 0x0D, 0x09, 0x05, 0xA1, 0x01,
            0x09, 0x22, 0xA1, 0x02,
            0x75, 0x40, 0x95, 0x01, 0x81, 0x03, // 64-bit constant padding
            0x05, 0x01, 0x15, 0x00, 0x26, 0xB8, 0x0B, 0x75, 0x10, 0x95, 0x01,
            0x09, 0x30, 0x81, 0x02,
            0x09, 0x31, 0x81, 0x02,
            0xC0, 0xC0,
        ];
        let l = parse(&pad64).unwrap();
        assert_eq!(l.finger_field(0, PAGE_DESKTOP, USAGE_X).unwrap().bit, 64);
        assert_eq!(l.finger_field(0, PAGE_DESKTOP, USAGE_Y).unwrap().bit, 80);

        // 7-finger descriptor: fingers 0..5 stored, fingers 5..7 do not pollute finger: None,
        // and trailing Button 1 stays bit-aligned.
        let mut d7 = vec![0x05, 0x0D, 0x09, 0x05, 0xA1, 0x01, 0x85, 0x01];
        for _ in 0..7 {
            d7.extend_from_slice(&[
                0x05, 0x0D, 0x09, 0x22, 0xA1, 0x02,
                0x05, 0x01, 0x15, 0x00, 0x26, 0xE8, 0x03, 0x75, 0x10, 0x95, 0x01,
                0x09, 0x30, 0x81, 0x02, 0x09, 0x31, 0x81, 0x02, 0xC0,
            ]);
        }
        d7.extend_from_slice(&[0x05, 0x09, 0x09, 0x01, 0x25, 0x01, 0x75, 0x01, 0x95, 0x01, 0x81, 0x02, 0xC0]);
        let l7 = parse(&d7).unwrap();
        assert_eq!(l7.fingers as usize, MAX_FINGERS);
        assert_eq!(l7.field(PAGE_BUTTON, 1).unwrap().bit, 7 * 32);

        // Inverted logical_min > logical_max on non-constant Input field is rejected.
        let inverted = [
            0x05, 0x0D, 0x09, 0x05, 0xA1, 0x01,
            0x15, 0x64, 0x25, 0x0A, 0x75, 0x08, 0x95, 0x01, 0x09, 0x54, 0x81, 0x02,
            0xC0,
        ];
        assert!(parse(&inverted).is_none());

        // Report ID 0 or > 255 is rejected.
        assert!(parse(&[0x05, 0x0D, 0x09, 0x05, 0xA1, 0x01, 0x85, 0x00, 0xC0]).is_none());
        assert!(parse(&[0x05, 0x0D, 0x09, 0x05, 0xA1, 0x01, 0x86, 0x01, 0x01, 0xC0]).is_none());

        // Value extraction safety on edge sizes & max bit offsets.
        assert_eq!(value(&Field { bit: u16::MAX, size: 32, ..Default::default() }, &[0xFF; 8]), None);
        assert_eq!(value(&Field { bit: 0, size: 0, ..Default::default() }, &[0xFF; 4]), None);
        assert_eq!(value(&Field { bit: 0, size: 33, ..Default::default() }, &[0xFF; 8]), None);
        assert_eq!(value(&Field { bit: 0, size: 32, logical_min: -10, logical_max: 10, ..Default::default() }, &(-42i32).to_le_bytes()), Some(-42));

        // Layout::fields() with out-of-bounds count must never panic.
        let mut oob = l7;
        oob.count = MAX_FIELDS + 1;
        assert_eq!(oob.fields().len(), MAX_FIELDS);

        // Field whose bit + size exceeds u16::MAX must be rejected.
        let mut bit_end_overflow = vec![
            0x05, 0x0D, 0x09, 0x05, 0xA1, 0x01,
            0x75, 0x20, 0x96, 0xFC, 0x07, 0x81, 0x03, // 2044 * 32 = 65408 bits padding
            0x75, 0x10, 0x95, 0x08, 0x09, 0x30, 0x81, 0x02, // field at 65520 + 16 = 65536 > u16::MAX
            0xC0,
        ];
        assert!(parse(&bit_end_overflow).is_none());
        bit_end_overflow.clear();

        // 73,728 feature bits on valid ptp_descriptor() succeeds without u16 overflow,
        // while > MAX_TOTAL_REPORT_BITS (1_048_576) fails cleanly.
        let mut feat_73k = ptp_descriptor();
        feat_73k.extend_from_slice(&[0x05, 0x0D, 0x09, 0x0E, 0xA1, 0x01, 0x85, 0x03, 0x09, 0x52, 0x75, 0x20, 0x96, 0x00, 0x01]);
        for _ in 0..9 { feat_73k.extend_from_slice(&[0xB1, 0x02]); } // 9 * 8192 = 73,728 bits
        feat_73k.push(0xC0);
        let parsed_73k = parse(&feat_73k).expect("73,728 feature bits must succeed without u16 overflow");
        assert_eq!(parsed_73k.input_mode_bytes, 8);

        let mut feat_over_max = ptp_descriptor();
        feat_over_max.extend_from_slice(&[0x05, 0x0D, 0x09, 0x0E, 0xA1, 0x01, 0x85, 0x03, 0x09, 0x52, 0x75, 0x20, 0x96, 0x00, 0x01]);
        for _ in 0..129 { feat_over_max.extend_from_slice(&[0xB1, 0x02]); } // 1,056,768 > MAX_TOTAL_REPORT_BITS
        feat_over_max.push(0xC0);
        assert!(parse(&feat_over_max).is_none());
    }
}
