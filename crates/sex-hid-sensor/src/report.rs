// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Sensor hub report descriptors (HID 1.11 section 6.2.2), parsed the way Linux's
//! hid-core does for what the sensor drivers read: every Input and Feature main
//! item becomes a `Field` with its report id, bit offset, size, count, logical
//! minimum, unit and unit exponent, its usages (named-array selectors included),
//! and the usages of its innermost physical, application and logical
//! collections. Collections are numbered in document order, as Linux does.

use crate::usage;

pub const MAX_FIELDS: usize = 96;
pub const MAX_USAGES: usize = 12;
pub const MAX_SENSORS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Kind { #[default] Input, Feature }

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Field {
    pub kind: Kind,
    pub report_id: u8,
    /// Bit offset of element 0 in the report (after the report id byte).
    pub bit: u32,
    pub size: u8,
    pub count: u16,
    pub logical_min: i32,
    pub logical_max: i32,
    pub unit: u32,
    /// Unit exponent, a power of 10 (hid-core: a 4-bit two's-complement nibble, or
    /// the item's signed value when it does not fit one).
    pub unit_exp: i8,
    /// First usages of the field (full 32-bit); for a named array, its selectors.
    pub usages: [u32; MAX_USAGES],
    pub usage_count: u8,
    pub physical: u32,
    pub application: u32,
    pub logical: u32,
    /// Index of the innermost collection holding the field.
    pub collection: u16,
    /// Index into `Hub::sensors` of the device range the field falls in.
    pub owner: Option<u8>,
    /// Field index within its report (Linux `field->index`).
    pub index: u8,
    pub constant: bool,
}

impl Field {
    pub fn usages(&self) -> &[u32] { &self.usages[..self.usage_count as usize] }
    pub fn first_usage(&self) -> u32 { self.usages.first().copied().unwrap_or(0) }
}

/// One physical or application collection: a sensor device in Linux's terms
/// (`hid_sensor_hub_device`), with its collection index range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Device {
    pub usage: u32,
    pub start: u16,
    pub end: u16,
}

#[derive(Clone, Debug)]
pub struct Hub {
    pub fields: [Field; MAX_FIELDS],
    pub field_count: usize,
    pub sensors: [Device; MAX_SENSORS],
    pub sensor_count: usize,
    /// Payload bits of each report, by kind and id.
    pub input_bits: [u32; 256],
    pub feature_bits: [u32; 256],
    pub uses_report_ids: bool,
    /// The descriptor held more than the arrays above; the rest was dropped.
    pub overflow: bool,
}

#[derive(Clone, Copy, Default)]
struct Globals { page: u16, lmin: i32, lmax: i32, size: u8, count: u16, id: u8, unit: u32, unit_exp: i8 }

#[derive(Clone, Copy, Default)]
struct Open { kind: u8, usage: u32, index: u16 }

fn signed(v: u32, bytes: usize) -> i32 {
    match bytes { 1 => v as u8 as i8 as i32, 2 => v as u16 as i16 as i32, _ => v as i32 }
}

impl Hub {
    pub fn fields(&self) -> &[Field] { &self.fields[..self.field_count] }
    pub fn sensors(&self) -> &[Device] { &self.sensors[..self.sensor_count] }

    /// Linux `sensor_hub_input_get_attribute_info`: the field of `kind` whose
    /// physical or application collection is `sensor`'s usage, whose logical
    /// collection or first usage is `attr`, inside the sensor's collection range.
    /// Like Linux, a later report's match replaces an earlier one.
    pub fn attribute(&self, kind: Kind, sensor: u8, attr: u32) -> Option<&Field> {
        let dev = self.sensors().get(sensor as usize)?;
        let mut found = None;
        // Linux walks report by report and takes the first match in each; fields
        // here are in document order, which keeps a report's fields together on
        // every hub seen so far.
        let mut by_report: Option<u8> = None;
        for f in self.fields() {
            if f.kind != kind || f.usage_count == 0 { continue; }
            if by_report == Some(f.report_id) { continue; } // first match per report
            if (f.physical == dev.usage || f.application == dev.usage)
                && (f.logical == attr || f.first_usage() == attr)
                && f.collection >= dev.start && f.collection < dev.end {
                found = Some(f);
                by_report = Some(f.report_id);
            }
        }
        found
    }

    /// The first sensor device with this usage.
    pub fn sensor(&self, usage: u32) -> Option<u8> {
        self.sensors().iter().position(|d| d.usage == usage).map(|i| i as u8)
    }
}

/// Parse a sensor hub's report descriptor. None when it is malformed.
pub fn parse(desc: &[u8]) -> Option<Hub> {
    let mut hub = Hub {
        fields: [Field::default(); MAX_FIELDS], field_count: 0, sensors: [Device::default(); MAX_SENSORS],
        sensor_count: 0, input_bits: [0; 256], feature_bits: [0; 256], uses_report_ids: false, overflow: false,
    };
    let mut g = Globals::default();
    let mut stack = [Globals::default(); 8];
    let mut sp = 0;
    let mut usages = [0u32; 32];
    let mut nu = 0usize;
    let mut range: Option<(u32, u32)> = None;
    let mut open = [Open::default(); 16];
    let mut depth = 0usize;
    let mut collections: u16 = 0;
    let mut field_index = [0u8; 512]; // per (kind, id)
    let mut i = 0;
    while i < desc.len() {
        let prefix = desc[i];
        if prefix == 0xFE {
            let len = *desc.get(i + 1)? as usize;
            i += 3 + len;
            continue;
        }
        let size = [0usize, 1, 2, 4][(prefix & 3) as usize];
        let data = desc.get(i + 1..i + 1 + size)?;
        let mut v = 0u32;
        for (k, b) in data.iter().enumerate() { v |= (*b as u32) << (8 * k); }
        let (kind, tag) = ((prefix >> 2) & 3, prefix >> 4);
        let full = |v: u32, g: &Globals| if size == 4 { v } else { (g.page as u32) << 16 | (v & 0xffff) };
        match (kind, tag) {
            (0, 0x8) | (0, 0xB) => {
                let k = if tag == 0x8 { Kind::Input } else { Kind::Feature };
                let bits = if k == Kind::Input { &mut hub.input_bits[g.id as usize] } else { &mut hub.feature_bits[g.id as usize] };
                let start = *bits;
                *bits = bits.saturating_add(g.size as u32 * g.count as u32);
                let mut f = Field {
                    kind: k, report_id: g.id, bit: start, size: g.size, count: g.count, logical_min: g.lmin,
                    logical_max: g.lmax, unit: g.unit, unit_exp: g.unit_exp, constant: v & 1 != 0,
                    collection: if depth > 0 { open[depth - 1].index } else { 0 }, ..Field::default()
                };
                let mut n = 0;
                if let Some((lo, hi)) = range {
                    let mut u = lo;
                    while u <= hi && n < MAX_USAGES { f.usages[n] = u; n += 1; u += 1; }
                } else {
                    for &u in &usages[..nu] { if n < MAX_USAGES { f.usages[n] = u; n += 1; } }
                }
                f.usage_count = n as u8;
                for o in open[..depth].iter().rev() {
                    match o.kind {
                        0 if f.physical == 0 => f.physical = o.usage,
                        1 if f.application == 0 => f.application = o.usage,
                        2 if f.logical == 0 => f.logical = o.usage,
                        _ => {}
                    }
                }
                f.owner = hub.sensors().iter().rposition(|d| d.start <= f.collection).map(|x| x as u8);
                // hid_add_field: items without usages are padding and make no field;
                // everything else (constant or not) gets the next field index.
                if f.usage_count > 0 {
                    let slot = (k == Kind::Feature) as usize * 256 + g.id as usize;
                    f.index = field_index[slot];
                    field_index[slot] = field_index[slot].saturating_add(1);
                    if hub.field_count < MAX_FIELDS { hub.fields[hub.field_count] = f; hub.field_count += 1; }
                    else { hub.overflow = true; }
                }
                nu = 0; range = None;
            }
            (0, 0x9) => { nu = 0; range = None; }
            (0, 0xA) => {
                let u = if nu > 0 { usages[0] } else if let Some((lo, _)) = range { lo } else { 0 };
                if depth == open.len() { return None; }
                let index = collections;
                collections = collections.saturating_add(1);
                open[depth] = Open { kind: v as u8, usage: u, index };
                depth += 1;
                if v == 0 || v == 1 {
                    // A new device range starts here and ends the previous one.
                    if let Some(prev) = hub.sensors[..hub.sensor_count].last_mut() { if prev.end == u16::MAX { prev.end = index; } }
                    if hub.sensor_count < MAX_SENSORS {
                        hub.sensors[hub.sensor_count] = Device { usage: u, start: index, end: u16::MAX };
                        hub.sensor_count += 1;
                    } else { hub.overflow = true; }
                }
                nu = 0; range = None;
            }
            (0, 0xC) => { depth = depth.checked_sub(1)?; nu = 0; range = None; }
            (1, 0x0) => g.page = v as u16,
            (1, 0x1) => g.lmin = signed(v, size),
            (1, 0x2) => g.lmax = if g.lmin < 0 { signed(v, size) } else { v as i32 },
            (1, 0x5) => {
                let raw = signed(v, size);
                g.unit_exp = if raw as u32 & 0xffff_fff0 == 0 { ((raw << 28) >> 28) as i8 } else { raw.clamp(-128, 127) as i8 };
            }
            (1, 0x6) => g.unit = v,
            (1, 0x7) => g.size = v.min(32) as u8,
            (1, 0x8) => { g.id = v as u8; hub.uses_report_ids = true; }
            (1, 0x9) => g.count = v.min(1024) as u16,
            (1, 0xA) => { if sp < stack.len() { stack[sp] = g; sp += 1; } }
            (1, 0xB) => { if sp > 0 { sp -= 1; g = stack[sp]; } }
            (2, 0x0) => { if nu < usages.len() { usages[nu] = full(v, &g); nu += 1; } }
            (2, 0x1) => range = Some((full(v, &g), range.map_or(full(v, &g), |r| r.1))),
            (2, 0x2) => range = Some((range.map_or(0, |r| r.0), full(v, &g))),
            _ => {}
        }
        i += 1 + size;
    }
    if depth != 0 { return None; }
    let _ = usage::COLLECTION;
    Some(hub)
}

/// Reads element `index` of `f` from a report payload (report id byte removed),
/// sign-extended from the field size (Linux's IIO channels are signed, 's').
pub fn get(f: &Field, report: &[u8], index: u16) -> Option<i32> {
    if index >= f.count || f.size == 0 { return None; }
    let at = f.bit as usize + index as usize * f.size as usize;
    let mut v: u64 = 0;
    for k in 0..f.size as usize {
        let bit = at + k;
        let byte = *report.get(bit / 8)?;
        if byte >> (bit % 8) & 1 != 0 { v |= 1 << k; }
    }
    let sh = 64 - f.size as u32;
    Some(((v << sh) as i64 >> sh) as i32)
}

/// Writes element `index` of `f` into a report payload.
pub fn set(f: &Field, report: &mut [u8], index: u16, value: i32) -> bool {
    if index >= f.count { return false; }
    let at = f.bit as usize + index as usize * f.size as usize;
    if (at + f.size as usize + 7) / 8 > report.len() { return false; }
    for k in 0..f.size as usize {
        let bit = at + k;
        let b = &mut report[bit / 8];
        if (value as u32) >> k.min(31) & 1 != 0 && k < 32 { *b |= 1 << (bit % 8) } else { *b &= !(1 << (bit % 8)) }
    }
    true
}
