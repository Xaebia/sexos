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
    /// Bitmask of contact IDs (`1 << (id & 31)`) that were flagged as a palm
    /// (Tip=1 with Confidence=0 or oversized Width/Height) in this report.
    pub palm_mask: u32,
}
impl Frame {
    pub fn down(&self) -> impl Iterator<Item = &Contact> { self.contacts[..self.count].iter().filter(|c| c.down) }
    pub fn fingers(&self) -> usize { self.down().count() }
    pub fn any_palm(&self) -> bool { self.palm_mask != 0 }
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
    let mut f = Frame::default();
    let reported = l.field(d::PAGE_DIGITIZER, d::USAGE_CONTACT_COUNT).and_then(|c| d::value(c, report)).map(|v| v.max(0) as usize);
    let slots = (l.fingers as usize).min(d::MAX_FINGERS);
    let mut n = reported.map_or(slots, |c| c.min(slots));
    // Hybrid single/multi-slot pads send Contact Count = 0 on continuation packets while tips are down.
    if n == 0 && slots >= 1 {
        let mut active = 0usize;
        for i in 0..slots {
            if l.finger_field(i as u8, d::PAGE_DIGITIZER, d::USAGE_TIP_SWITCH)
                .and_then(|fd| d::value(fd, report))
                .unwrap_or(0) != 0
            {
                active = i + 1;
            }
        }
        n = active;
    }
    let mut palm_mask = 0u32;
    for i in 0..n {
        let i8 = i as u8;
        let get = |page, usage| l.finger_field(i8, page, usage).and_then(|fd| d::value(fd, report));
        let tip = get(d::PAGE_DIGITIZER, d::USAGE_TIP_SWITCH).unwrap_or(0) != 0;
        let confident = get(d::PAGE_DIGITIZER, d::USAGE_CONFIDENCE).map_or(true, |v| v != 0);
        let oversized = l.finger_field(i8, d::PAGE_DIGITIZER, d::USAGE_WIDTH).is_some_and(|fw| {
            let max_w = fw.logical_max.max(1);
            d::value(fw, report).is_some_and(|w| w * 2 >= max_w)
        }) || l.finger_field(i8, d::PAGE_DIGITIZER, d::USAGE_HEIGHT).is_some_and(|fh| {
            let max_h = fh.logical_max.max(1);
            d::value(fh, report).is_some_and(|h| h * 2 >= max_h)
        });
        let id = get(d::PAGE_DIGITIZER, d::USAGE_CONTACT_ID).unwrap_or(i as i32) as u8;
        let is_palm = tip && (!confident || oversized);
        if is_palm {
            palm_mask |= 1u32 << (id & 31);
        }
        f.contacts[i] = Contact {
            id,
            x: get(d::PAGE_DESKTOP, d::USAGE_X)?,
            y: get(d::PAGE_DESKTOP, d::USAGE_Y)?,
            down: tip && confident && !oversized,
        };
    }
    f.count = n;
    f.button = l.field(d::PAGE_BUTTON, 1).and_then(|b| d::value(b, report)).unwrap_or(0) != 0;
    f.palm_mask = palm_mask;
    Some(f)
}

/// Stateful assembler for hybrid multi-packet Precision Touchpad reports (Synaptics/ELAN)
/// where a descriptor carries fewer finger slots than `Contact Count` (first packet has
/// `Contact Count = N > slots`, continuation packets carry `Contact Count = 0`).
#[derive(Clone, Debug, Default)]
pub struct FrameAssembler {
    pending: Frame,
    expected: usize,
}

impl FrameAssembler {
    pub const fn new() -> Self {
        Self {
            pending: Frame {
                contacts: [Contact { id: 0, x: 0, y: 0, down: false }; d::MAX_FINGERS],
                count: 0,
                button: false,
                palm_mask: 0,
            },
            expected: 0,
        }
    }

    /// Feeds one raw input report; returns `Some(Frame)` once all expected contacts for
    /// this scan are present (immediately for single-packet reports).
    pub fn push(&mut self, l: &Layout, raw: &[u8]) -> Option<Frame> {
        let report = if l.uses_report_ids {
            let first = *raw.first()?;
            if Some(first) != l.touch_report { return None; }
            &raw[1..]
        } else {
            if l.touch_report.is_none() { return None; }
            raw
        };
        let reported = l.field(d::PAGE_DIGITIZER, d::USAGE_CONTACT_COUNT)
            .and_then(|c| d::value(c, report))
            .map(|v| v.max(0) as usize);
        let slots = (l.fingers as usize).min(d::MAX_FINGERS);
        let part = decode(l, raw)?;

        if let Some(cnt) = reported {
            if cnt > slots && slots > 0 {
                // First packet of a multi-packet hybrid scan.
                self.pending = part;
                self.expected = cnt.min(d::MAX_FINGERS);
                return None;
            }
            if cnt == 0 && self.expected > 0 {
                // Continuation packet: append slot contacts until `expected` reached.
                for c in part.contacts[..part.count].iter().copied() {
                    if self.pending.count < self.expected && self.pending.count < d::MAX_FINGERS {
                        self.pending.contacts[self.pending.count] = c;
                        self.pending.count += 1;
                    }
                }
                self.pending.palm_mask |= part.palm_mask;
                self.pending.button |= part.button;
                if self.pending.count >= self.expected {
                    self.expected = 0;
                    return Some(self.pending);
                }
                return None;
            }
        }
        self.expected = 0;
        Some(part)
    }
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
    let dx = l.mouse_field(d::PAGE_DESKTOP, d::USAGE_X).and_then(|f| d::value(f, report)).unwrap_or(0);
    let dy = l.mouse_field(d::PAGE_DESKTOP, d::USAGE_Y).and_then(|f| d::value(f, report)).unwrap_or(0);
    let wheel = l.mouse_field(d::PAGE_DESKTOP, d::USAGE_WHEEL).and_then(|f| d::value(f, report)).unwrap_or(0);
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
}
