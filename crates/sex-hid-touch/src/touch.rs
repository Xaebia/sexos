// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! One input report as a frame of contacts.
use crate::descriptor::{self as d, Layout};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Contact {
    pub id: u8,
    pub x: i32,
    pub y: i32,
    /// Finger on the surface (tip switch), and not a palm (confidence, when reported).
    pub down: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Frame {
    pub contacts: [Contact; d::MAX_FINGERS],
    pub count: usize,
    /// The pad's own click (clickpads press the whole surface).
    pub button: bool,
}
impl Frame {
    pub fn down(&self) -> impl Iterator<Item = &Contact> {
        self.contacts[..self.count.min(self.contacts.len())].iter().filter(|c| c.down)
    }
    pub fn fingers(&self) -> usize { self.down().count() }
}

/// A relative pointer report from a touchpad's fallback Mouse collection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MouseReport {
    pub dx: i32,
    pub dy: i32,
    pub wheel: i32,
    pub buttons: u8,
}

/// Logical size of the surface (X, Y maxima) for scaling.
pub fn extent(l: &Layout) -> (i32, i32) {
    let x = l.finger_field(0, d::PAGE_DESKTOP, d::USAGE_X).map_or(4095, |f| f.logical_max.max(1));
    let y = l.finger_field(0, d::PAGE_DESKTOP, d::USAGE_Y).map_or(4095, |f| f.logical_max.max(1));
    (x, y)
}

fn clamp_field(v: i32, f: &d::Field) -> Option<i32> {
    if f.logical_min > f.logical_max {
        return None;
    }
    if f.logical_min == 0 && f.logical_max == 0 {
        return Some(v);
    }
    Some(v.clamp(f.logical_min, f.logical_max))
}

/// Decodes a report (as read, report id first when the layout uses ids). Hybrid pads
/// send one finger per report: then `count` is the slots this report carries.
pub fn decode(l: &Layout, raw: &[u8]) -> Option<Frame> {
    let report = if l.uses_report_ids {
        let first = *raw.first()?;
        if Some(first) != l.touch_report { return None; }
        &raw[1..]
    } else {
        if l.touch_report.is_none() { return None; }
        raw
    };
    if report.is_empty() { return None; }
    let mut f = Frame::default();
    let slots = (l.fingers as usize).min(d::MAX_FINGERS);
    let mut n = if let Some(cc) = l.field(d::PAGE_DIGITIZER, d::USAGE_CONTACT_COUNT) {
        let count = d::value(cc, report)?;
        if count < 0 { return None; }
        (count as usize).min(slots)
    } else {
        slots
    };
    // Hybrid single-slot pads send Contact Count = 0 on continuation packets while tip is down.
    if n == 0 && slots == 1 {
        let tip0 = l.finger_field(0, d::PAGE_DIGITIZER, d::USAGE_TIP_SWITCH)
            .and_then(|fd| d::value(fd, report)).unwrap_or(0) != 0;
        if tip0 { n = 1; }
    }
    for i in 0..n {
        let i8 = i as u8;
        let get = |page, usage| l.finger_field(i8, page, usage).and_then(|fd| d::value(fd, report));
        let tip = get(d::PAGE_DIGITIZER, d::USAGE_TIP_SWITCH).unwrap_or(0) != 0;
        let confident = get(d::PAGE_DIGITIZER, d::USAGE_CONFIDENCE).map_or(true, |v| v != 0);
        let fx = l.finger_field(i8, d::PAGE_DESKTOP, d::USAGE_X)?;
        let fy = l.finger_field(i8, d::PAGE_DESKTOP, d::USAGE_Y)?;
        let x = clamp_field(d::value(fx, report)?, fx)?;
        let y = clamp_field(d::value(fy, report)?, fy)?;
        f.contacts[i] = Contact {
            id: get(d::PAGE_DIGITIZER, d::USAGE_CONTACT_ID).unwrap_or(i as i32).clamp(0, u8::MAX as i32) as u8,
            x,
            y,
            down: tip && confident,
        };
    }
    f.count = n;
    f.button = l.field(d::PAGE_BUTTON, 1).and_then(|b| d::value(b, report)).unwrap_or(0) != 0;
    Some(f)
}

/// Decodes a Mouse-collection report when the touchpad is in mouse emulation mode.
pub fn decode_mouse(l: &Layout, raw: &[u8]) -> Option<MouseReport> {
    let report = if l.uses_report_ids {
        let first = *raw.first()?;
        if Some(first) != l.mouse_report { return None; }
        &raw[1..]
    } else {
        if l.mouse_report.is_none() { return None; }
        raw
    };
    if report.is_empty() { return None; }
    let read_opt = |usage| -> Option<i32> {
        let Some(fd) = l.mouse_field(d::PAGE_DESKTOP, usage) else { return Some(0); };
        clamp_field(d::value(fd, report)?, fd)
    };
    let dx = read_opt(d::USAGE_X)?;
    let dy = read_opt(d::USAGE_Y)?;
    let wheel = read_opt(d::USAGE_WHEEL)?;
    let mut buttons = 0u8;
    for b in 0..3u8 {
        if l.mouse_field(d::PAGE_BUTTON, (b + 1) as u16).and_then(|f| d::value(f, report)).unwrap_or(0) != 0 {
            buttons |= 1 << b;
        }
    }
    Some(MouseReport { dx, dy, wheel, buttons })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::descriptor::{parse, tests::ptp_descriptor};

    /// Builds report 1 of the test descriptor.
    pub fn report(fingers: &[(u8, bool, i32, i32)], button: bool) -> Vec<u8> {
        let mut bits = [0u8; 12];
        let mut put = |at: usize, size: usize, v: u32| for k in 0..size { if v >> k & 1 != 0 { bits[(at + k) / 8] |= 1 << ((at + k) % 8); } };
        for (i, &(id, tip, x, y)) in fingers.iter().enumerate().take(2) {
            let b = i * 32;
            put(b, 1, 1);
            put(b + 1, 1, tip as u32);
            put(b + 2, 3, id as u32);
            put(b + 8, 12, x as u32);
            put(b + 20, 12, y as u32);
        }
        put(80, 8, fingers.len() as u32);
        put(88, 1, button as u32);
        let mut r = vec![1u8];
        r.extend_from_slice(&bits);
        r
    }

    #[test]
    fn decodes_two_fingers_and_button() {
        let l = parse(&ptp_descriptor()).unwrap();
        let f = decode(&l, &report(&[(1, true, 1500, 1000), (2, true, 300, 1999)], true)).unwrap();
        assert_eq!(f.count, 2);
        assert_eq!(f.contacts[0], Contact { id: 1, x: 1500, y: 1000, down: true });
        assert_eq!(f.contacts[1], Contact { id: 2, x: 300, y: 1999, down: true });
        assert!(f.button);
        assert_eq!(f.fingers(), 2);
        let f = decode(&l, &report(&[(1, false, 1500, 1000)], false)).unwrap();
        assert_eq!((f.count, f.fingers(), f.button), (1, 0, false));
        assert_eq!(extent(&l), (3000, 2000));
        // Another report id is not ours.
        assert_eq!(decode(&l, &[2, 0, 0]), None);
    }

    #[test]
    fn empty_report_with_report_ids_is_ignored() {
        let l = parse(&ptp_descriptor()).unwrap();
        assert!(l.uses_report_ids);
        assert!(decode(&l, &[]).is_none());
    }

    #[test]
    fn out_of_range_xy_clamped_and_corrupt_counts_or_bounds_never_panic() {
        let l = parse(&ptp_descriptor()).unwrap();
        // X=4095 > 3000, Y=2500 > 2000 must clamp to logical bounds.
        let f = decode(&l, &report(&[(1, true, 4095, 2500)], false)).unwrap();
        assert_eq!((f.contacts[0].x, f.contacts[0].y), (3000, 2000));

        // Contact count exceeding MAX_FINGERS / slots clamps cleanly to available slots (2).
        let mut r = report(&[(1, true, 100, 200), (2, true, 300, 400)], false);
        r[1 + 10] = 99; // Contact count = 99
        let f = decode(&l, &r).unwrap();
        assert_eq!(f.count, 2);

        // Truncated report missing Contact Count must return None (not fabricate slots).
        assert!(decode(&l, &r[..10]).is_none());

        // Frame::down() with out-of-bounds count must never panic.
        let mut bad_frame = Frame::default();
        bad_frame.count = 100;
        assert_eq!(bad_frame.fingers(), 0);

        // Inverted Field logical_min > logical_max must not panic in clamp().
        let mut bad_layout = l.clone();
        for fld in &mut bad_layout.fields[..bad_layout.count] {
            if fld.page == d::PAGE_DESKTOP && fld.usage == d::USAGE_X {
                fld.logical_min = 500;
                fld.logical_max = 10;
            }
        }
        assert!(decode(&bad_layout, &report(&[(1, true, 100, 100)], false)).is_none());
    }
}
