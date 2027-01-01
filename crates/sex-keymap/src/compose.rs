// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Dead-key accents and Compose sequences, from the generated tables in
//! `compose_data.rs` (scripts/gen_keymap_compose.py).
use crate::compose_data::{ACCENTED, SEQUENCES};

const MARK_BASE: u32 = 0x300;
const MARK_SPAN: usize = 0x29; // covers 0x300..=0x328
const NUM_MARKS: usize = 14;
const ASCII_BASE_LO: u32 = 0x41;
const ASCII_BASE_SPAN: usize = 58; // 0x41 ('A')..=0x7A ('z')

struct AccentIndex {
    mark_id: [u8; MARK_SPAN],
    ascii: [[u16; ASCII_BASE_SPAN]; NUM_MARKS],
    non_ascii_range: [(u16, u16); NUM_MARKS],
}

const fn build_accent_index() -> AccentIndex {
    let mut mark_id = [0xFFu8; MARK_SPAN];
    let mut ascii = [[0u16; ASCII_BASE_SPAN]; NUM_MARKS];
    let mut non_ascii_range = [(0u16, 0u16); NUM_MARKS];
    let mut next_id = 0usize;
    let mut i = 0usize;
    while i < ACCENTED.len() {
        let (mark, base, out) = ACCENTED[i];
        assert!(mark >= MARK_BASE && (mark - MARK_BASE) < MARK_SPAN as u32);
        let slot = (mark - MARK_BASE) as usize;
        let mid = if mark_id[slot] == 0xFF {
            assert!(next_id < NUM_MARKS);
            let id = next_id;
            mark_id[slot] = id as u8;
            next_id += 1;
            id
        } else {
            mark_id[slot] as usize
        };
        assert!(base >= ASCII_BASE_LO);
        let a = base - ASCII_BASE_LO;
        if a < ASCII_BASE_SPAN as u32 {
            assert!(out > 0 && out <= u16::MAX as u32);
            ascii[mid][a as usize] = out as u16;
        } else {
            let (lo, hi) = non_ascii_range[mid];
            if lo == hi {
                non_ascii_range[mid] = (i as u16, (i + 1) as u16);
            } else {
                assert!(hi as usize == i, "non-ASCII ACCENTED entries for a mark must be contiguous");
                non_ascii_range[mid] = (lo, (i + 1) as u16);
            }
        }
        i += 1;
    }
    AccentIndex { mark_id, ascii, non_ascii_range }
}

const ACCENT_INDEX: AccentIndex = build_accent_index();

const fn build_spacing_lut() -> [char; MARK_SPAN] {
    let mut lut = ['\0'; MARK_SPAN];
    lut[0x00] = '`';
    lut[0x01] = '´';
    lut[0x02] = '^';
    lut[0x03] = '~';
    lut[0x04] = '¯';
    lut[0x06] = '˘';
    lut[0x07] = '˙';
    lut[0x08] = '¨';
    lut[0x0A] = '˚';
    lut[0x0B] = '˝';
    lut[0x0C] = 'ˇ';
    lut[0x23] = '.';
    lut[0x27] = '¸';
    lut[0x28] = '˛';
    lut
}

const SPACING_LUT: [char; MARK_SPAN] = build_spacing_lut();

struct SeqIndex {
    ascii_range: [(u16, u16); 128],
    non_ascii_start: u16,
}

const fn build_seq_index() -> SeqIndex {
    let mut ascii_range = [(0u16, 0u16); 128];
    let mut i = 0usize;
    while i < SEQUENCES.len() {
        let k0 = SEQUENCES[i].0[0];
        if k0 >= 128 {
            break;
        }
        let start = i;
        while i < SEQUENCES.len() && SEQUENCES[i].0[0] == k0 {
            i += 1;
        }
        ascii_range[k0 as usize] = (start as u16, i as u16);
    }
    SeqIndex { ascii_range, non_ascii_start: i as u16 }
}

const SEQ_INDEX: SeqIndex = build_seq_index();

/// The letter `base` with the combining `mark`, if Unicode has it precomposed.
#[inline]
pub fn accent(mark: char, base: char) -> Option<char> {
    let m = (mark as u32).wrapping_sub(MARK_BASE);
    if m >= MARK_SPAN as u32 {
        return None;
    }
    let mid = ACCENT_INDEX.mark_id[m as usize];
    if mid == 0xFF {
        return None;
    }
    let b = base as u32;
    let a = b.wrapping_sub(ASCII_BASE_LO);
    if a < ASCII_BASE_SPAN as u32 {
        let out = ACCENT_INDEX.ascii[mid as usize][a as usize];
        return if out != 0 { char::from_u32(out as u32) } else { None };
    }
    if b < ASCII_BASE_LO {
        return None;
    }
    let (lo, hi) = ACCENT_INDEX.non_ascii_range[mid as usize];
    let slice = &ACCENTED[lo as usize..hi as usize];
    slice.binary_search_by_key(&b, |e| e.1).ok().and_then(|i| char::from_u32(slice[i].2))
}

/// What a dead key types on its own (followed by Space, or pressed twice).
#[inline]
pub fn spacing(mark: char) -> char {
    let m = (mark as u32).wrapping_sub(MARK_BASE);
    if m < MARK_SPAN as u32 {
        let c = SPACING_LUT[m as usize];
        if c != '\0' {
            return c;
        }
    }
    mark
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seq { Done(char), Prefix, Unknown }

/// Looks up a Compose sequence typed so far (one to three keys).
#[inline]
pub fn sequence(keys: &[char]) -> Seq {
    let len = keys.len();
    if len == 0 || len > 3 {
        return Seq::Unknown;
    }
    let k0 = keys[0] as u32;
    if k0 == 0 {
        return Seq::Unknown;
    }
    let (lo, hi) = if k0 < 128 {
        let r = SEQ_INDEX.ascii_range[k0 as usize];
        (r.0 as usize, r.1 as usize)
    } else {
        (SEQ_INDEX.non_ascii_start as usize, SEQUENCES.len())
    };
    if lo >= hi {
        return Seq::Unknown;
    }
    if len == 1 {
        if k0 < 128 {
            let e = SEQUENCES[lo];
            if e.0[1] == 0 && e.0[2] == 0 {
                return char::from_u32(e.1).map_or(Seq::Unknown, Seq::Done);
            }
            return Seq::Prefix;
        }
        let slice = &SEQUENCES[lo..hi];
        return match slice.binary_search_by(|e| e.0.cmp(&[k0, 0, 0])) {
            Ok(i) => char::from_u32(slice[i].1).map_or(Seq::Unknown, Seq::Done),
            Err(i) => match slice.get(i) {
                Some(e) if e.0[0] == k0 => Seq::Prefix,
                _ => Seq::Unknown,
            },
        };
    }
    let k1 = keys[1] as u32;
    if k1 == 0 {
        return Seq::Unknown;
    }
    let k2 = if len == 3 {
        let v = keys[2] as u32;
        if v == 0 {
            return Seq::Unknown;
        }
        v
    } else {
        0
    };
    let padded = [k0, k1, k2];
    let slice = &SEQUENCES[lo..hi];
    match slice.binary_search_by(|e| e.0.cmp(&padded)) {
        Ok(i) => char::from_u32(slice[i].1).map_or(Seq::Unknown, Seq::Done),
        // The first entry after the padded keys starts with them if any does.
        Err(i) => match slice.get(i) {
            Some(e) if e.0[..len] == padded[..len] => Seq::Prefix,
            _ => Seq::Unknown,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compose_tables_are_sorted_and_valid_unicode() {
        for w in ACCENTED.windows(2) {
            assert!((w[0].0, w[0].1) < (w[1].0, w[1].1), "ACCENTED unsorted: {:?}", w);
        }
        for &(m, b, c) in &ACCENTED {
            assert!(char::from_u32(m).is_some() && char::from_u32(b).is_some() && char::from_u32(c).is_some());
        }
        for w in SEQUENCES.windows(2) {
            assert!(w[0].0 < w[1].0, "SEQUENCES unsorted: {:?}", w);
        }
        for &(keys, out) in &SEQUENCES {
            assert!(char::from_u32(out).is_some());
            assert!(keys.iter().all(|&k| k == 0 || char::from_u32(k).is_some()));
        }
    }
}
